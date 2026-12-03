"""Observe the registered training update without replacing the objective or optimizer."""
from contextlib import ExitStack, contextmanager
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import platform
import sys
from time import perf_counter_ns

from shadow_contract import canonical, check, put, read, sha


def copy_cpu(x):
    return x.detach().to(device="cpu", copy=True).contiguous()


def fingerprint(x):
    import torch
    v=x.detach().contiguous().reshape(-1).view(torch.uint8).cpu()
    return hashlib.sha256(v.numpy().tobytes()).hexdigest()


def register_module(name, path, expected):
    check(sha(path)==expected,"candidate operator bytes changed: "+name)
    spec=importlib.util.spec_from_file_location(name,path)
    m=importlib.util.module_from_spec(spec)
    check(name not in sys.modules, "candidate already imported independently: "+name)
    sys.modules[name]=m
    spec.loader.exec_module(m)
    return m


@contextmanager
def replace(owner, name, callback):
    old=getattr(owner,name)
    setattr(owner,name,callback)
    try:
        yield
    finally:
        setattr(owner,name,old)


def snapshot(adapter, masters, opt, device):
    import bridge_fit
    import torch
    params=dict(adapter.named_parameters())
    check(set(params)==set(masters) and len(set(map(id,masters.values())))==len(params),"parameter ownership differs")
    order=[p for g in opt.param_groups for p in g["params"]]
    check(len(order)==len(masters) and set(map(id,order))==set(map(id,masters.values())),"Adam ownership differs")
    tensors={}
    for n,p in params.items():
        check(p.dtype==torch.bfloat16 and masters[n].dtype==torch.float32,"BF16 model/FP32 master required")
        tensors["adapter/"+n]=p
        tensors["master/"+n]=masters[n]
        for field,value in opt.state.get(masters[n],{}).items():
            check(isinstance(value,torch.Tensor) and (field=="step" or value.dtype==torch.float32),"invalid Adam state")
            tensors["adam/"+field+"/"+n]=value
    rng=bridge_fit.state_rng(device)
    tensors["rng/cpu"]=rng["cpu"]
    if rng["cuda"] is not None:
        tensors["rng/cuda"]=rng["cuda"]
    meta={"optimizer":type(opt).__name__, "groups":[{k:v for k,v in g.items() if k!="params"}
                                                  for g in opt.param_groups], "python_rng":canonical(rng["python"])}
    return tensors,meta


def state_identity(tensors, metadata):
    return {"metadata":metadata,"tensors":{k:{"shape":list(v.shape),"dtype":str(v.dtype),"sha256":fingerprint(v)}
                                         for k,v in tensors.items()}}


def environment(device):
    import transformers
    import torch
    b=torch.backends
    doc={"device_type":device.type,"python":platform.python_version(),"torch":str(torch.__version__),
         "cuda_build":torch.version.cuda,"transformers":transformers.__version__,"threads":torch.get_num_threads(),
         "interop_threads":torch.get_num_interop_threads(),"float32_matmul_precision":torch.get_float32_matmul_precision(),
         "deterministic_algorithms":torch.are_deterministic_algorithms_enabled(),
         "cublas_workspace_config":os.environ.get("CUBLAS_WORKSPACE_CONFIG"),"precision":{}}
    groups=((b.cuda.matmul,"matmul",("fp32_precision","allow_tf32","allow_bf16_reduced_precision_reduction",
                                   "allow_fp16_reduced_precision_reduction")),
            (b.cudnn,"cudnn",("allow_tf32","benchmark","deterministic")))
    for obj,key,names in groups:
        for name in names:
            try:
                value=getattr(obj,name)
                doc["precision"][key+"."+name]=value if isinstance(value,(str,int,bool,float)) else str(value)
            except (RuntimeError,AttributeError):
                doc["precision"][key+"."+name]=None
    doc["host_thread_settings"]={k:os.environ.get(k) for k in ("OMP_NUM_THREADS","MKL_NUM_THREADS","OPENBLAS_NUM_THREADS")}
    if hasattr(os,"sched_getaffinity"):
        cores=sorted(os.sched_getaffinity(0))
        doc.update(cpu_affinity_count=len(cores),cpu_affinity_sha256=canonical(cores))
    if device.type=="cuda":
        prop=torch.cuda.get_device_properties(device)
        uuid=getattr(prop,"uuid",None)
        check(uuid is not None and bool(str(uuid)),"physical device UUID unavailable")
        doc.update(uuid=str(uuid),name=prop.name,capability=[prop.major,prop.minor],
                   total_bytes=prop.total_memory,logical_index=torch.cuda.current_device(),
                   cudnn_version=b.cudnn.version(),visible_devices=os.environ.get("CUDA_VISIBLE_DEVICES"))
    else:
        doc.update(uuid=None, name=platform.machine(), logical_index=None)
    return doc


def cache_rows(cache,batch):
    rows=[]
    for kind,ids in (("pair",batch["pairs"]),("anchor",batch["anchors"])):
        for key in ids:
            roles=("source","receiver") if kind=="pair" else ("receiver",)
            rows.append({"kind":kind,"id":key,"inputs":{role:cache.parts[role][1]["items"][key]["sha256"] for role in roles}})
    return rows


class Meter:
    def __init__(self, contract, key, out):
        self.c=contract
        self.key=key
        self.out=out
        self.numeric=key["mode"]=="numeric"
        self.steps=[]
        self.initial=None
        self.initial_file=None
        self.env=None
        self.operator_counts=lambda: {}
        self.origin=contract["initial"][key["arm"]].get("step",0)

    def write_tensors(self, name, values):
        import torch
        target=self.out/name
        with target.open("xb") as stream:
            torch.save(values,stream)
        return {"file":name,"sha256":sha(target),"bytes":target.stat().st_size}

    def wrap(self,original):
        def counted(arm,adapter,view,device,cache,batch,scale,masters,opt,stage,observe):
            import torch
            import campaign_model
            from pilot_worker import tensor_sha
            step=self.origin+len(self.steps)+1
            check(arm==self.key["arm"],"ordinary arm differs")
            check(1<=step<=len(self.c["schedule"]) and self.c["schedule"][step-1]==batch
                  and ("local" if step<=self.c["local_steps"] else "behavior")==stage
                  and bool(observe)==(step in (1,2,self.c["local_steps"]+1)),
                  "step, stage, signed inputs or proof policy differs before training")
            if self.initial is None:
                before, metadata=snapshot(adapter,masters,opt,device)
                self.initial=state_identity(before,metadata)
                if self.numeric:
                    self.initial_file=self.write_tensors("initial.pt",{k:copy_cpu(v) for k,v in before.items()})
                self.env=environment(device)
            bound_cache=cache_rows(cache,batch)
            fields={}
            logits=[]
            counts={"clip":0,"adam":0}
            calls_before=self.operator_counts()
            native_forward=campaign_model.forward
            native_clip=torch.nn.utils.clip_grad_norm_

            def forward(*args,**kwargs):
                output=native_forward(*args,**kwargs)
                logits.append(copy_cpu(output[0]))
                return output

            def gradients(tag):
                for n,p in masters.items():
                    check(p.grad is not None and p.grad.dtype==torch.float32 and p.grad.shape==p.shape,
                          "missing or wrong master gradient: "+n)
                    fields[tag+n]=copy_cpu(p.grad)

            def clip(parameters,*args,**kwargs):
                ps=list(parameters)
                check(list(map(id,ps))==list(map(id,masters.values())),"clip targets differ")
                counts["clip"]+=1
                gradients("gradient/pre_clip/")
                return native_clip(ps,*args,**kwargs)

            def before_adam(optimizer,args,kwargs):
                check(optimizer is opt,"foreign optimizer")
                counts["adam"]+=1
                gradients("gradient/to_adam/")

            with ExitStack() as stack:
                if self.numeric:
                    stack.enter_context(replace(campaign_model,"forward",forward))
                    stack.enter_context(replace(torch.nn.utils,"clip_grad_norm_",clip))
                    stack.callback(opt.register_step_pre_hook(before_adam).remove)
                if device.type=="cuda":
                    torch.cuda.synchronize(device)
                    torch.cuda.reset_peak_memory_stats(device)
                start=perf_counter_ns()
                packet,proofs=original(arm,adapter,view,device,cache,batch,scale,masters,opt,stage,observe)
                if device.type=="cuda":
                    torch.cuda.synchronize(device)
                elapsed=perf_counter_ns()-start
                peak_alloc=torch.cuda.max_memory_allocated(device) if device.type=="cuda" else None
                peak_reserved=torch.cuda.max_memory_reserved(device) if device.type=="cuda" else None
            calls_after=self.operator_counts()
            measured_calls={k:calls_after[k]-calls_before[k] for k in calls_before}
            for required in ("route.forwards","route.active_expert_groups","route.weight_reloads","qdq.nonempty_dispatches"):
                if required in measured_calls and not (required=="route.weight_reloads" and
                    next(v["route"] for v in self.c["variants"] if v["id"]==self.key["variant"])!="stable-reload"):
                    check(measured_calls[required]>0,"selection did not execute in this full step: "+required)
            wt=self.numeric
            check(len(packet["pairs"])==len(batch["pairs"])==6 and len(packet["anchors"])==len(batch["anchors"])==4,
                  "ordinary update did not consume the signed batch")
            check([i["pair"] for i in packet["pairs"]]==batch["pairs"] and
                  [i["anchor"] for i in packet["anchors"]]==batch["anchors"],"ordinary update changed case order")
            if wt:
                check(counts=={"clip":1,"adam":1} and len(logits)==16,"incomplete forward/gradient/Adam observation")
                for i,item in enumerate(packet["pairs"]):
                    rows=logits[2*i:2*i+2]
                    check(tensor_sha(torch.stack(rows))==item["logits_sha256"],"observed paired rows differ")
                    for member,row in enumerate(rows):
                        fields[f"logits/pair/{item['pair']}/{member}"]=row
                for i,item in enumerate(packet["anchors"]):
                    row=logits[12+i]
                    check(tensor_sha(row)==item["logits_sha256"],"observed anchor output differs")
                    fields["logits/anchor/"+item["anchor"]]=row
            after,metadata=snapshot(adapter,masters,opt,device)
            post=state_identity(after,metadata)
            file=None
            if wt:
                fields.update({k:copy_cpu(v) for k,v in after.items()})
                file=self.write_tensors(f"step-{step:06d}.pt",fields)
            sign={"pairs":[{k:v for k,v in i.items() if k not in ("loss","candidate_logits","target_margins","logits_sha256")}
                           for i in packet["pairs"]],
                  "anchors":[{k:v for k,v in i.items() if k not in ("kl","logits_sha256")} for i in packet["anchors"]]}
            objective={"pair":[i["loss"] for i in packet["pairs"]], "anchor_kl":[i["kl"] for i in packet["anchors"]],
                       "terms":packet["terms"],"clip_norm_before":packet["master_gradient_norm_before_clip"],
                       "target_margins":[i["target_margins"] for i in packet["pairs"]],
                       "candidate_logits":[i["candidate_logits"] for i in packet["pairs"]]}
            objective["weighted_macro_from_reported_scalars"]=sum(objective["pair"])/6+.10*sum(objective["anchor_kl"])/4
            self.steps.append({"step":step,"stage":stage,"signed_batch":batch,"batch_sha256":canonical(batch),
                       "bound_cache":bound_cache,"physical_cases":sign,"proof_enabled":bool(observe),
                       "output_hashes":[i["logits_sha256"] for i in packet["pairs"]+packet["anchors"]],
                       "loss":objective,"post":post,"numeric_file":file,"wall_ns":elapsed,
                       "scope":"observed_update" if wt else "whole_update","synchronized_cuda":device.type=="cuda",
                       "actual_pairs":6,"actual_anchors":4,"operator_calls":measured_calls,"cuda_peak_allocated_bytes":peak_alloc,
                       "cuda_peak_reserved_bytes":peak_reserved})
            return packet,proofs
        return counted
