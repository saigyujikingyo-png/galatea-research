"""K20 engineering archive. Capture unmodified projection inputs and the two original vocabularies."""
import hashlib
import json
import os
from contextlib import ExitStack
from pathlib import Path

from duplex_contract import TAG, child, digest, fields, file_sha, fsdir, need, parse, put, raw, read_pin

IDENT = ("ticket","role","node","session","issue_sha256","package_sha256","row_sha256","lease_sha256")
DTYPES = {"torch.bfloat16":2,"torch.float16":2,"torch.float32":4}


def tensor_bytes(tensor):
    import torch
    return tensor.detach().to(device="cpu",copy=True).contiguous().view(torch.uint8).numpy().tobytes()


def write_bytes(path, data):
    with path.open("xb") as f:
        f.write(data)
        f.flush()
        os.fsync(f.fileno())
    return dict(file=path.name,bytes=len(data),sha256=digest(data))


class Recorder:
    def __init__(self,worker,*,synthetic=False):
        self.synthetic=synthetic
        self.worker=worker
        self.model=worker._pilot_capture.model
        self.active=None
        self.stack=ExitStack()
        original=self.model.compute_logits
        had_own="compute_logits" in self.model.__dict__
        try:
            layers=self.model.language_model.model.layers
            need(len(layers)==30,"K20 archive needs thirty actual O projections")
            for depth,block in enumerate(layers,1):
                handle=block.self_attn.o_proj.register_forward_hook(self.projection(depth),with_kwargs=True)
                self.stack.callback(handle.remove)
            handle=self.model.language_model.logits_processor.register_forward_hook(self.native,with_kwargs=True)
            self.stack.callback(handle.remove)
            def sampler(*args,**kwargs):
                out=original(*args,**kwargs)
                state=self.current()
                if state is not None:
                    need("sampler" not in state and tuple(out.shape)==(1,262144),"sampler return shape or duplicate")
                    state["sampler"]=out.detach().clone()
                return out
            self.model.compute_logits=sampler
            if had_own: self.stack.callback(setattr,self.model,"compute_logits",original)
            else: self.stack.callback(delattr,self.model,"compute_logits")
        except BaseException:
            self.close()
            raise

    def close(self):
        self.stack.close()
        self.active=None

    def current(self):
        pending=getattr(self.worker,"_public_pending",None)
        if pending is None: return None
        req=pending.req
        scheduled=list(self.worker.model_runner.input_batch.req_ids)
        uid=req["uid"]
        need(len(scheduled)==1 and (scheduled[0]==uid or scheduled[0].startswith(uid+"-")),
             "K20 archive observed another scheduled UID")
        if self.active is None:
            self.active=dict(uid=uid,worker_uid=scheduled[0],nonce=req["nonce"],session=req["session"],ids=list(req["ids"]),layers=[])
        fields(self.active,uid=uid,worker_uid=scheduled[0],nonce=req["nonce"],session=req["session"],ids=list(req["ids"]))
        return self.active

    def projection(self,depth):
        def observe(module,args,kwargs,output):
            state=self.current()
            if state is None: return
            x=args[0] if args else kwargs["input_"]
            need(len(state["layers"])+1==depth and x.ndim==2 and x.shape[0]==len(state["ids"]) and x.shape[1]>0,
                 "K20 archive missed physical O input or observed a second prefill")
            # A forward hook sees the exact input after all original ring pre-hooks have run.
            state["layers"].append(x.detach().clone())
        return observe

    def native(self,module,args,kwargs,output):
        state=self.current()
        if state is None: return
        hidden=kwargs["hidden_states"] if "hidden_states" in kwargs else args[1]
        need("native" not in state and tuple(hidden.shape)==(1,2816) and tuple(output.shape)==(1,262144),
             "K20 archive native head or hidden shape")
        state["native"]=output.detach().clone()
        state["hidden"]=hidden.detach().clone()

    def save(self,data):
        import torch
        from public_runner.donors import worker_booking
        role,issue,job=worker_booking()
        state=self.active
        need(state is not None and len(state["layers"])==30,"missing original K20 prefill")
        fields(state,**{k:data[k] for k in ("uid","worker_uid","nonce","session","ids")})
        need(all(t.is_cuda != self.synthetic for t in [state["native"],state["sampler"],state["hidden"],*state["layers"]]),
             "tensor evidence scope differs from actual placement")
        root=Path(job)
        engine=parse((root/"public-engine.json").read_bytes())
        ident={k:engine[k] for k in IDENT}
        fields(ident,ticket=TAG,role=role)
        fields(issue,ticket=TAG,k20_allocation_sha256=engine["allocation_sha256"])
        folder=child(root,TAG+"/"+role+"/physical-"+state["uid"])
        need(folder.is_dir() and not folder.is_symlink(),"missing station return directory")
        pre=parse(read_pin(folder/"client-return.json",data["client_return_sha256"]))
        fields(pre,**ident,uid=state["uid"])
        fields(pre["result"],uid=state["uid"],nonce=state["nonce"],worker_uid=state["worker_uid"])
        def tensor(name,t):
            body=tensor_bytes(t)
            needed=DTYPES[str(t.dtype)]
            need(len(body)==t.numel()*needed,"invalid tensor extent")
            return {**write_bytes(folder/(name+".bin"),body),"dtype":str(t.dtype),"shape":list(t.shape)}
        layers=[]
        offset=0
        lp=folder/"layers.bin"
        with lp.open("xb") as stream:
            h=hashlib.sha256()
            for d,t in enumerate(state["layers"],1):
                body=tensor_bytes(t)
                need(str(t.dtype) in DTYPES and len(body)==t.numel()*DTYPES[str(t.dtype)],"unexpected O projection dtype")
                stream.write(body);h.update(body)
                layers.append(dict(layer=d,offset=offset,bytes=len(body),sha256=digest(body),shape=list(t.shape),dtype=str(t.dtype)))
                offset+=len(body)
            stream.flush();os.fsync(stream.fileno())
        observation=dict(**ident,scope="synthetic" if self.synthetic else "target",uid=state["uid"],worker_uid=state["worker_uid"],nonce=state["nonce"],
             worker_session=state["session"],engine_sha256=file_sha(root/"public-engine.json"),prompt_token_ids=state["ids"],
             native=tensor("native",state["native"]),sampler=tensor("sampler",state["sampler"]),
             final_hidden=tensor("final-hidden",state["hidden"]),layers=layers,
             physical_layers=dict(file=lp.name,bytes=offset,sha256=h.hexdigest()),depths=list(range(1,31)),
             native_point="language_model.logits_processor.forward output",sampler_point="Gemma4ForConditionalGeneration.compute_logits return",
             layer_point="actual self_attn.o_proj input after pre-hooks",worker_pid=os.getpid())
        if data.get("native_sha256") is not None: fields(observation["native"],sha256=data["native_sha256"])
        if data.get("hidden_sha256") is not None: fields(observation["final_hidden"],sha256=data["hidden_sha256"])
        put(folder/"worker.json",observation)
        fsdir(folder)
        self.active=None
        return dict(uid=observation["uid"],worker_uid=observation["worker_uid"],nonce=observation["nonce"],
                    worker_sha256=file_sha(folder/"worker.json"))


def archive_return(port,data,result,guard):
    from public_runner.donors import worker_booking
    role,issue,job=worker_booking()
    fields(result,uid=data["uid"],nonce=data["nonce"],prompt_token_ids=data["ids"])
    engine=parse((Path(job)/"public-engine.json").read_bytes())
    ident={k:engine[k] for k in IDENT}
    fields(ident,role=role,ticket=TAG)
    folder=child(Path(job),TAG+"/"+role+"/physical-"+data["uid"])
    folder.mkdir(mode=0o700)
    fsdir(folder.parent)
    original={}
    for key,value in result.items():
        if isinstance(value,bytes):
            need(key in ("native_logits","payload"),"unknown binary worker return")
            original[key]=write_bytes(folder/("bohr-native.bin" if key=="native_logits" else "event30.bin"),value)
        else:
            original[key]=value
    # Preserve actual decoder/body before checking whether a further worker operation still fits the live fence.
    client=folder/"client-return.json"
    put(client,dict(**ident,uid=data["uid"],result=original))
    guard()
    native=result.get("vocabulary",{}).get("native_logits")
    req=dict(uid=data["uid"],nonce=data["nonce"],session=data["session"],worker_uid=result["worker_uid"],
             ids=data["ids"],native_sha256=native["sha256"] if native else None,
             hidden_sha256=result.get("readout",{}).get("final_hidden_sha256"),client_return_sha256=file_sha(client))
    bound=port.rpc("k20_save",req)
    fields(bound,uid=result["uid"],worker_uid=result["worker_uid"],nonce=result["nonce"])
    obs=parse(read_pin(folder/"worker.json",bound["worker_sha256"]))
    fields(obs,**ident,uid=req["uid"],worker_uid=req["worker_uid"],nonce=req["nonce"],worker_session=data["session"])
    put(folder/"return.json",dict(**ident,uid=req["uid"],worker_sha256=bound["worker_sha256"],client_return_sha256=req["client_return_sha256"]))
