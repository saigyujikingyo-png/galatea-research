"""Fit the two parameter-matched Gemma receivers from one registered cache and batch schedule."""
import hashlib
import json
import os
import sys
from pathlib import Path
import random
from statistics import median
from time import perf_counter

import torch
from torch.nn import functional as F

import campaign_model
import packed_gemma
from packed_receiver import on_cpu
from paired_objective import paired_objective
from pilot_inputs import CHOICES, file_sha, require
from pilot_worker import same, tensor_sha
from shared_receiver import TextView, fresh_parameters

FORMAT = "dual-gemma-matched-receiver-fit-v1"


def digest(data):
    return hashlib.sha256(json.dumps(data, ensure_ascii=False, sort_keys=True, separators=(",",":"),
                                     allow_nan=False).encode("utf-8")).hexdigest()


def write_atomic(path, value, *, tensor=False, replace=False):
    """The output directory belongs solely to this invocation. Publish after a flush on the same volume."""
    pending = path.with_name(path.name + ".partial")
    require(replace or not path.exists(), f"output already exists: {path.name}")
    with pending.open("xb") as stream:
        if tensor:
            torch.save(on_cpu(value),stream)
        else:
            stream.write((json.dumps(value,ensure_ascii=False,indent=2,allow_nan=False)+"\n").encode("utf-8"))
        stream.flush()
        os.fsync(stream.fileno())
    os.replace(pending,path)
    if os.name == "posix":
        fd = os.open(path.parent,os.O_RDONLY)
        try:
            os.fsync(fd)
        finally:
            os.close(fd)


def cuda_memory(device):
    if device.type != "cuda":
        return {"device":"cpu"}
    torch.cuda.synchronize(device)
    free,total = torch.cuda.mem_get_info(device)
    return {"device":str(device),"free_bytes":free,"total_bytes":total,
            "allocated_bytes":torch.cuda.memory_allocated(device),"reserved_bytes":torch.cuda.memory_reserved(device),
            "max_allocated_bytes":torch.cuda.max_memory_allocated(device),
            "max_reserved_bytes":torch.cuda.max_memory_reserved(device)}


def source_files():
    names = ("campaign_model","channels","paired_objective","packed_gemma","shared_receiver",
             "transformers.models.gemma4.modeling_gemma4")
    return {"bridge_fit":file_sha(Path(__file__)),
            **{name:file_sha(Path(sys.modules[name].__file__)) for name in names}}


def cache_identity(cache):
    result = {k:getattr(cache,k) for k in ("manifest_sha256","source_sha256","receiver_sha256")}
    require(all(isinstance(s,str) and len(s)==64 and all(c in "0123456789abcdef" for c in s)
                for s in result.values()),"missing cache identity")
    return result


def train_plan(plan, fit_cache, cal_cache, fixture):
    batches, maximum = plan["batches"],plan["max_steps"]
    require(len(batches)==maximum and 0 < plan["local_steps"] < maximum,"incomplete two-stage plan")
    smoke = plan.get("scope")=="two-step-device-smoke"
    require(not smoke or (maximum==2 and plan["local_steps"]==1), "two-step smoke has a distinct schedule")
    require(fixture or smoke or (maximum==900 and plan["local_steps"]==50 and plan["check_at"]==[50,300]
                        and len(plan["calibration_pairs"])==72),"unexpected campaign schedule")
    fit_ids = set(fit_cache.pair_ids)
    anchor_ids = set(fit_cache.anchor_ids)
    used, used_anchors = set(), set()
    for b in batches:
        pairs, anchors = b["pairs"],b["anchors"]
        require(len(set(pairs))==len(pairs)==6 and set(pairs)<=fit_ids and
                len(set(anchors))==len(anchors)==4 and set(anchors)<=anchor_ids,"invalid six-pair, four-anchor step")
        used.update(pairs)
        used_anchors.update(anchors)
    require(fixture or smoke or (len(used)==5400 and len(used_anchors)==3600), "campaign reuses fit cases within the epoch")
    cal_ids = plan["calibration_pairs"]
    require((cal_ids or (smoke and not plan["check_at"])) and len(set(cal_ids))==len(cal_ids) and set(cal_ids)<=set(cal_cache.pair_ids)
            and not used.intersection(cal_ids),"invalid or overlapping training calibration")
    require(all(isinstance(x,int) and 1<=x<=maximum for x in plan["check_at"])
            and len(set(plan["check_at"]))==len(plan["check_at"]),"invalid calibration steps")


def sample(cache,key,width):
    d = cache.pair(key)
    require(d["pair"]==key and len(set(d["events"]))==2 and sorted(d["targets"])==[0,1]
            and d["wires"].shape==(2,8,width) and d["wires"].dtype==torch.bfloat16
            and d["teacher_h"].shape==(2,2,width) and torch.isfinite(d["teacher_h"]).all().item(),
            "invalid physical pair or teacher")
    return d


def pair_rows(arm,adapter,view,d,wires,condition,device):
    ids = d["ids"].to(device)
    scores,states,evidence = [],[],[]
    for m in range(2):
        j = 1-m if condition=="swapped" else m
        row,h,r = campaign_model.forward(arm,adapter,view,ids,d["boundary"],wires[j:j+1],condition)
        require(row.ndim==1 and h.shape==(2,view.config.hidden_size) and not r["stock"]
                and r["wire_sha256"]==tensor_sha(wires[j]),"mismatched bridge input or output")
        scores.append(row)
        states.append(h)
        evidence.append(r)
    return torch.stack(scores),torch.stack(states),evidence


def directions(scores,targets):
    oriented = scores[:,0]-scores[:,1]
    return [float(x) if t==0 else -float(x) for x,t in zip(oriented,targets,strict=True)]


@torch.no_grad()
def calibration(arm,adapter,view,cache,ids,device):
    rows = []
    for pid in ids:
        d = sample(cache,pid,view.config.hidden_size)
        wires = d.get("pair_wires", d["wires"]).to(device)
        raw, margins = {},{}
        for c in ("matched","swapped"):
            full,_,_ = pair_rows(arm,adapter,view,d,wires,c,device)
            scores = full[:,list(CHOICES)].float().cpu()
            require(torch.isfinite(scores).all().item(),"invalid calibration candidates")
            raw[c] = scores.tolist()
            margins[c] = directions(scores,d["targets"])
        m,s = margins["matched"],margins["swapped"]
        rows.append({"pair":pid,"kind":d["kind"],"events":list(d["events"]),"targets":list(d["targets"]),
                     "logits":raw,"target_margins":margins,
                     "matched_minus_swapped_half_margin":(sum(m)-sum(s))/4,
                     "strict_flip":all(v>0 for v in m) and all(v<0 for v in s),
                     "tied_member_cases":sum(v==0 for v in [*m,*s])})
    return {"pairs":len(rows),"strict_flips":sum(r["strict_flip"] for r in rows),
            "median_advantage":median(r["matched_minus_swapped_half_margin"] for r in rows),"rows":rows}


def smoke_panel(arm,adapter,view,cache,batch,device):
    d = sample(cache,batch["pairs"][0],view.config.hidden_size)
    wires = d.get("pair_wires", d["wires"]).to(device)
    panel = {"pair":d["pair"],"events":list(d["events"]),"targets":list(d["targets"]),
             "candidate_ids":list(CHOICES),"wires":wires}
    for c in ("off","matched","swapped","zero"):
        values,states,records = [],[],[]
        for m in range(2):
            j = 1-m if c=="swapped" else m
            z,h,r = campaign_model.forward(arm,adapter,view,d["ids"].to(device),d["boundary"],wires[j:j+1],c)
            values.append(z)
            states.append(h)
            records.append(r)
        panel[c] = {"logits":torch.stack(values),"hidden":torch.stack(states),"physical":records}
    a = cache.anchor(batch["anchors"][0])
    other = sample(cache,batch["pairs"][1],view.config.hidden_size)
    z,h,r = campaign_model.forward(arm,adapter,view,a["ids"].to(device),a["boundary"],other["wires"][:1].to(device),"unrelated")
    panel["unrelated"] = {"anchor":a["anchor"],"event":other["events"][0],"logits":z,"hidden":h,"physical":r}
    return panel


def accumulate(adapter, masters, weight, loss):
    (weight*loss).backward()
    for n,p in adapter.named_parameters():
        require(p.grad is not None, f"missing adapter gradient {n}")
        masters[n].grad.add_(p.grad.detach())
        p.grad = None


def update(arm,adapter,view,device,cache,batch,scale,masters,opt,stage,observe):
    width = view.config.hidden_size
    read_start = perf_counter()
    pairs = [sample(cache,k,width) for k in batch["pairs"]]
    require(len({d["kind"] for d in pairs})==6,"batch does not contain all six registered classes")
    anchors = [cache.anchor(k) for k in batch["anchors"]]
    require([a["anchor"] for a in anchors]==list(batch["anchors"]),"anchor order or identity")
    cache_seconds = perf_counter()-read_start
    opt.zero_grad(set_to_none=True)
    adapter.zero_grad(set_to_none=True)
    for p in masters.values():
        p.grad = torch.zeros_like(p)
    terms_sum = {}
    packet = {"stage":stage,"cache_read_seconds":cache_seconds,"pairs":[],"anchors":[]}
    proofs = {"pairs":[],"anchors":[]} if observe else None
    # This actual equal teacher/student anchor adds exactly zero KL here. The four active anchor
    # forwards below supply the independent KL part of this same macro-update.
    equal_anchor = anchors[0]["logits"].detach().to(device)
    for d in pairs:
        wires = d.get("pair_wires", d["wires"]).to(device).detach().requires_grad_(observe)
        full,h,evidence = pair_rows(arm,adapter,view,d,wires,"matched",device)
        target = torch.tensor([d["targets"]],device=device,dtype=torch.long)
        obj,terms = paired_objective(h[None,:,None],d["teacher_h"].to(device)[None,:,None],
                  torch.ones((1,1),device=device,dtype=torch.bool),scale,full[None],
                  torch.tensor([CHOICES],device=device),target,equal_anchor,equal_anchor,stage=stage)
        candidate = full[:,list(CHOICES)].float().detach().cpu()
        packet["pairs"].append({"pair":d["pair"],"kind":d["kind"],"family":d["family"],"events":list(d["events"]),
             "targets":list(d["targets"]),"candidate_logits":candidate.tolist(),"donor_scores":torch.as_tensor(d["donor_scores"]).tolist(),
             "target_margins":directions(candidate,d["targets"]),"physical":evidence,
             "logits_sha256":tensor_sha(full),"loss":float(obj.detach())})
        if observe:
            probe = {"pair":d["pair"],"logits":full,"last_hidden":h}
            if stage=="behavior":
                voc = terms["answer_ce"] + .25*terms["paired_margin_loss"]
                probe["vocabulary_wire_gradient"], = torch.autograd.grad(voc,wires,retain_graph=True)
            local = terms["difference"] + .10*terms["center"]
            probe["local_wire_gradient"], = torch.autograd.grad(local,wires,retain_graph=True)
            proofs["pairs"].append(on_cpu(probe))
        accumulate(adapter,masters,1/6,obj)
        for k,v in terms.items():
            if k!="anchor_kl":
                terms_sum[k] = terms_sum.get(k,0.) + float(v.detach())/6
    for i,a in enumerate(anchors):
        # A registered ordinary anchor has no event. Give it one foreign history from this
        # step in the same fixed order for both arms, then compare with its captured bare teacher.
        origin = pairs[(i+1) % len(pairs)]
        j = i % 2
        wire = origin["wires"][j:j+1].to(device).detach().requires_grad_(observe)
        z,_,r = campaign_model.forward(arm,adapter,view,a["ids"].to(device),a["boundary"],wire,"unrelated")
        teacher = a["logits"].to(device)
        require(not r["stock"] and r["wire_sha256"]==tensor_sha(wire) and teacher.shape==(1,z.numel()),
                "inactive or mismatched unrelated anchor")
        kl = F.kl_div(F.log_softmax(z[None].float(),-1),F.log_softmax(teacher.float(),-1),reduction="batchmean",log_target=True)
        require(torch.isfinite(kl).item(),"nonfinite anchor KL")
        packet["anchors"].append({"anchor":a["anchor"],"event":origin["events"][j],"source_pair":origin["pair"],
                                  "physical":r,"kl":float(kl.detach()),"logits_sha256":tensor_sha(z)})
        if observe:
            gw, = torch.autograd.grad(kl,wire,retain_graph=True)
            proofs["anchors"].append(on_cpu({"anchor":a["anchor"],"logits":z,"kl_wire_gradient":gw}))
        accumulate(adapter,masters,.10/4,kl)
        terms_sum["anchor_kl"] = terms_sum.get("anchor_kl",0.) + float(kl.detach())/4
    norm = torch.nn.utils.clip_grad_norm_(list(masters.values()),1.,error_if_nonfinite=True)
    opt.step()
    with torch.no_grad():
        for n,p in adapter.named_parameters():
            p.copy_(masters[n])
    packet.update(terms=terms_sum,master_gradient_norm_before_clip=float(norm))
    return packet,proofs


def state_rng(device):
    return {"python":random.getstate(),"cpu":torch.get_rng_state(),
            "cuda":torch.cuda.get_rng_state(device) if device.type=="cuda" else None}


def restore_rng(state,device):
    random.setstate(state["python"])
    torch.set_rng_state(state["cpu"])
    if device.type=="cuda":
        require(state["cuda"] is not None,"missing CUDA RNG")
        torch.cuda.set_rng_state(state["cuda"],device)
    else:
        require(state["cuda"] is None,"CUDA RNG in CPU checkpoint")


def load_file(checkpoint,expected_sha,arm,plan_sha):
    require(file_sha(checkpoint)==expected_sha,"checkpoint SHA differs")
    saved = torch.load(checkpoint,map_location="cpu",weights_only=True)
    require(saved["format"]==FORMAT and saved["binding"]["arm"]==arm and
            saved["binding"]["plan_sha256"]==plan_sha,"wrong arm or campaign")
    require(set(saved["adapter"])==set(saved["masters"]) and all(
        value.dtype==torch.bfloat16 and saved["masters"][n].dtype==torch.float32 and
        value.shape==saved["masters"][n].shape and same(value.reshape(-1),saved["masters"][n].reshape(-1).bfloat16()) for n,value in saved["adapter"].items()),
        "saved FP32 masters do not reproduce BF16 adapter")
    return saved


def load_adapter(arm,view,device,checkpoint,expected_sha,plan_sha):
    saved = load_file(checkpoint,expected_sha,arm,plan_sha)
    require(saved["binding"]["source_files"]==source_files(),"evaluation source differs from fitted receiver")
    adapter = campaign_model.build_arm(arm,view,device)
    adapter.load_state_dict(saved["adapter"],strict=True)
    return adapter.eval()


def fit(args,plan,network,device,fit_cache,cal_cache):
    """Write a terminal receipt and return its parsed value. Each explicit resume uses a fresh directory."""
    device = torch.device(device)
    out = Path(args.out)
    out.mkdir(parents=True,exist_ok=True)
    require(not any(out.iterdir()),"training output must be a fresh directory")
    train_plan(plan,fit_cache,cal_cache,args.cpu_fixture)
    require(all(not p.requires_grad for p in network.parameters()),"frozen base required")
    versions = [(p,p._version) for p in network.parameters()]
    scale = args.layer_scale_tensor.detach().cpu().float()
    require(scale.shape==(2,) and torch.isfinite(scale).all().item() and (scale>0).all().item(),"wrong sender layer scale")
    binding = {"source_files":source_files(),"torch":str(torch.__version__),"cuda":torch.version.cuda,
               "arm":args.arm,"run":args.run,"plan_sha256":args.plan_sha256,"plan_content_sha256":digest(plan),
               "fit_cache":cache_identity(fit_cache),"cal_cache":cache_identity(cal_cache),
               "layer_scale_sha256":tensor_sha(scale),"fixture":args.cpu_fixture}
    if hasattr(args,"runtime_identity"):
        binding["runtime_identity"] = args.runtime_identity
    for name in ("steps","checkpoints","proofs"):
        (out/name).mkdir()
    seed = int(plan.get("seed",20261129))
    torch.manual_seed(seed)
    random.seed(seed)
    view = TextView(network.eval())
    adapter = campaign_model.build_arm(args.arm,view,device)
    masters,opt = fresh_parameters(adapter)
    for group in opt.param_groups:
        group.update(lr=3e-4,weight_decay=0.)
    scale = scale.to(device)
    previous = 0
    calibration_history = {}
    scope = "tiny-cpu" if args.cpu_fixture else ("two-step-device-smoke" if plan.get("scope")=="two-step-device-smoke" else "registered-epoch")
    receipt = {"format":FORMAT,"scope":scope,"binding":binding,"reserve_mib":getattr(args,"reserve_mib",None),
               "expert_cache_mib":getattr(args,"expert_cache_mib",None),"optimizer":{"name":"AdamW","lr":3e-4,"weight_decay":0,
               "betas":[.9,.999],"eps":1e-8,"clip":1.0,"accumulation":"FP32 after each physical pair or anchor"},
               "trainable":{n:list(p.shape) for n,p in adapter.named_parameters()},"seed":seed,
               "last_checkpoint":None,"last_checkpoint_sha256":None,"actual_updates":0,"resume_sha256":args.resume_sha256}
    try:
        if args.resume is not None:
            s = load_file(args.resume,args.resume_sha256,args.arm,args.plan_sha256)
            require(s["binding"]==binding and s["terminal"] not in ("EARLY_STOP","TRAINING_COMPLETE"),
                    "resume identity or terminal status differs")
            adapter.load_state_dict(s["adapter"])
            with torch.no_grad():
                for n,p in masters.items():
                    p.copy_(s["masters"][n])
            opt.load_state_dict(s["optimizer"])
            previous = s["step"]
            require(all(int(opt.state[p]["step"])==previous for p in masters.values()),"Adam clocks differ")
            calibration_history = s["calibrations"]
            prior = Path(args.resume).resolve().parent
            if prior.name=="checkpoints":
                prior = prior.parent
            for number, old in calibration_history.items():
                name = f"calibration-{int(number):06d}.json"
                raw = (prior/name).read_bytes()
                require(hashlib.sha256(raw).hexdigest()==old["sha256"], "resumed calibration evidence changed")
                with (out/name).open("xb") as target:
                    target.write(raw)
                    target.flush()
                    os.fsync(target.fileno())
            restore_rng(s["rng"],device)
        maximum = plan["max_steps"]
        stop = maximum if args.stop_after is None else min(args.stop_after,maximum)
        require(previous < stop,"no unconsumed optimizer step in this segment")
        receipt.update(start_after=previous, last_step=previous, calibration=calibration_history)
        if device.type=="cuda":
            torch.cuda.reset_peak_memory_stats(device)
        receipt["memory_before"] = cuda_memory(device)
        for step in range(previous+1,stop+1):
            receipt["active_step"] = step
            start = perf_counter()
            stage = "local" if step <= plan["local_steps"] else "behavior"
            prove = step in (1,2,plan["local_steps"]+1)
            packet,proofs = update(args.arm,adapter,view,device,fit_cache,plan["batches"][step-1],
                                   scale,masters,opt,stage,prove)
            packet.update(step=step,memory=cuda_memory(device),seconds=perf_counter()-start)
            write_atomic(out/"steps"/f"{step:06d}.json",packet)
            if prove:
                write_atomic(out/"proofs"/f"{step:06d}.pt",proofs,tensor=True)
            receipt["last_step"] = step
            receipt["actual_updates"] = step-previous
            terminal = "TRAINING_COMPLETE" if step==maximum else "SEGMENT_COMPLETE"
            if step in plan["check_at"]:
                calibration_start = perf_counter()
                result = calibration(args.arm,adapter.eval(),view,cal_cache,plan["calibration_pairs"],device)
                result["memory"] = cuda_memory(device)
                result["elapsed_seconds"] = perf_counter()-calibration_start
                adapter.train()
                if not args.cpu_fixture and plan.get("scope")!="two-step-device-smoke":
                    categories = {}
                    for row in result["rows"]:
                        categories[row["kind"]] = categories.get(row["kind"],0) + 1
                    require(sorted(categories.values())==[12]*6,"incomplete six-class training calibration")
                write_atomic(out/f"calibration-{step:06d}.json",result)
                calibration_history[step] = {k:v for k,v in result.items() if k!="rows"}
                calibration_history[step]["sha256"] = file_sha(out/f"calibration-{step:06d}.json")
                if step==300 and all(k in calibration_history and calibration_history[k]["median_advantage"]<=0
                                     and calibration_history[k]["strict_flips"]==0 for k in (50,300)):
                    terminal = "EARLY_STOP"
            if step%50==0 or step in (1,2,stop) or step in plan["check_at"] or terminal=="EARLY_STOP":
                name = f"checkpoints/step-{step:06d}.pt"
                saved = {"format":FORMAT,"binding":binding,"step":step,"terminal":terminal,
                         "adapter":adapter.state_dict(),"masters":{n:p.detach() for n,p in masters.items()},
                         "optimizer":opt.state_dict(),"rng":state_rng(device),"calibrations":calibration_history}
                write_atomic(out/name,saved,tensor=True)
                receipt.update(last_checkpoint=name,last_checkpoint_sha256=file_sha(out/name))
                write_atomic(out/"latest.json",{"step":step,"file":name,"sha256":receipt["last_checkpoint_sha256"]},replace=True)
            del receipt["active_step"]
            if terminal=="EARLY_STOP":
                break
        require(all(p.grad is None and p._version==v for p,v in versions),"frozen Gemma weights changed")
        if receipt["last_step"]==2:
            with torch.no_grad():
                smoke = smoke_panel(args.arm,adapter,view,fit_cache,plan["batches"][1],device)
            write_atomic(out/"two-step-panel.pt",smoke,tensor=True)
            receipt["two_step_panel_sha256"] = file_sha(out/"two-step-panel.pt")
        receipt.update(status=terminal,calibration=calibration_history,memory_after=cuda_memory(device),
                       frozen_parameter_tensors=len(versions))
        write_atomic(out/"complete.json",receipt)
        return receipt
    except BaseException as exc:
        write_atomic(out/"failed.json",{**receipt,"status":"INCOMPLETE","error":repr(exc)})
        raise
