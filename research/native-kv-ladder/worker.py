"""Pinned vLLM v0.32.0 eager TP1 worker extension for the public, one-token prefill ladder.

The physical launcher owns booking, model/kit identity, bound input books, nonces and package signing.
Keeps blind projections only in this worker's CPU memory until detach.
"""
from contextlib import ExitStack
import hashlib
import io

import torch

from native_attention import DEPTHS, GLOBAL, EventKV, enabled_depths, install_prefill


def signature(t):
    u=t.detach().cpu().contiguous()
    return hashlib.sha256(u.view(torch.uint8).numpy().tobytes()).hexdigest()


class NativeLadderWorker:
    def native_ladder(self, action, data):
        from pilot_worker import PilotWorker
        from pathlib import Path
        import pilot_worker
        if action=="attach":
            if hasattr(self,"_native_ladder"):
                raise ValueError("worker already attached")
            if hashlib.sha256(Path(pilot_worker.__file__).read_bytes()).hexdigest()!="908cc256c8d32277ba3b43f8b71df724db4e9b3ef5ef8d52889e4ec44bd14741":
                raise ValueError("different signed pilot observer")
            identity=PilotWorker.gemma_pilot(self,"attach",{})
            self._native_ladder={"events":{},"nonces":set(),"active":None}
            return identity
        state=self._native_ladder
        if action=="detach":
            active=state["active"]
            if active is not None: active["stack"].close()
            state["events"].clear()
            del self._native_ladder
            return PilotWorker.gemma_pilot(self,"detach",{})
        if action=="take":
            return self._native_take(state)
        if action!="arm" or state["active"] is not None:
            raise ValueError("invalid sequencing")
        probe=self._pilot_capture
        inner=probe.model.language_model.model
        arm=data["arm"]
        ids=data["ids"]
        start,end=data["start"],data["end"]
        nonce=data["nonce"]
        row_id=data["row_id"]
        if (not isinstance(nonce,str) or not nonce or nonce in state["nonces"]
            or not isinstance(row_id,str) or not row_id
            or (arm=="capture" and row_id!=data["event"])
            or (arm!="capture" and not row_id.startswith(data["event"]+"-"))
            or not 0<start<end<len(ids) or not all(type(i) is int for i in ids)):
            raise ValueError("invalid or consumed physical request")
        state["nonces"].add(nonce)
        stack=ExitStack()
        active={"arm":arm,"nonce":nonce,"ids":ids,"start":start,"end":end,"event":data["event"],
                "row_id":row_id,"kv_diffs":{},"stack":stack,"pairs":{},"complete_layers":lambda:True}
        state["active"]=active
        try:
            PilotWorker.gemma_pilot(self,"arm",{"nonce":nonce,"kind":"right" if arm=="capture" else "donor"})
            if arm=="capture":
                if data["event"] in state["events"]:
                    raise ValueError("immutable event already captured")
                # The reused PilotWorker checks five raw K==V hooks. Retain native post-RoPE pairs at sliding sites.
                for d in DEPTHS:
                    if d in GLOBAL: continue
                    host=inner.layers[d-1].self_attn
                    stack.callback(host.attn.register_forward_pre_hook(self._native_capture(active,d,host)).remove)
            elif arm not in ("stock","repeat"):
                if arm not in ("self_feed","C0","L0","L1","L2","L3-last","L3-mid","bare-mask","M"):
                    raise ValueError("this adapter accepts a single original event in its original positions")
                source=state["events"][data["event"]]
                if (source["start"],source["end"])!=(start,end):
                    raise ValueError("different original positions")
                equal=source["ids"][:end]==ids[:end]
                if equal==(arm=="M"):
                    raise ValueError("wrong same/different event for registered comparison")
                donor={} if arm=="self_feed" else {d:source["layers"][d] for d in enabled_depths(arm)}
                sub,active["complete_layers"]=install_prefill(inner,self.model_runner,ids=ids,nonce=nonce,
                                start=start,end=end,arm=arm,donors=donor,kv_diffs=active["kv_diffs"])
                stack.enter_context(sub)
            else:
                if data["event"] not in state["events"] or state["events"][data["event"]]["ids"][:end]!=ids[:end]:
                    raise ValueError("teacher does not share the registered blind prefix")
            original=probe.model.compute_logits
            def witness(hidden):
                final=original(hidden)
                if "final" in active or final.shape!=(1,262144):
                    raise ValueError("expected a single complete prefill vocabulary")
                active["final"]=final.detach().cpu().clone()
                return final
            stack.callback(setattr,probe.model,"compute_logits",original)
            probe.model.compute_logits=witness
            return True
        except BaseException:
            stack.close()
            probe.active=None
            state["active"]=None
            raise

    @staticmethod
    def _native_capture(active,depth,host):
        def capture(module,args):
            q,k,v=args
            if (depth in active["pairs"] or host.num_kv_heads!=8 or host.head_dim!=256 or not host.is_sliding
                or k.dtype!=torch.bfloat16 or v.dtype!=k.dtype or k.shape!=v.shape
                or k.shape!=(len(active["ids"]),2048)):
                raise ValueError("unexpected native sliding projection")
            sl=slice(active["start"],active["end"])
            def get(t): return t[sl].detach().reshape(-1,8,256).to(device="cpu",copy=True)
            active["pairs"][depth]=EventKV(get(k),get(v),torch.arange(sl.start,sl.stop))
        return capture

    def _native_take(self,state):
        active=state["active"]
        if active is None: raise ValueError("no active request")
        probe=self._pilot_capture
        try:
            fields=probe.active["fields"]
            active["stack"].close()
            ids=fields["embed_ids"].flatten().tolist()
            n=len(ids)
            if (ids!=active["ids"] or fields["position_ids"].flatten().tolist()!=list(range(n))
                or fields["batch"]["computed"]!=0 or fields["batch"]["bounds"]!=[0,n]
                or not active["complete_layers"]() or fields["sampler_argmax"]!=int(active["final"].argmax())):
                raise ValueError("native prompt, positions, observed layers or sampler differ")
            if (fields["pixels"]!={"sha256":"d25592c017453390dbf97d4ffbe353796ed1c292e373a3c5e8e02cddd1420b5a",
                                 "dtype":"torch.bfloat16","shape":[2520,768]}
                or signature(fields["patch_positions"].to(torch.int64))!="934c56f857c80d9b0b401aab88a02ba083e0260b922535150e9847071e3c74bc"
                or tuple(fields["encoded_image"].shape)!=(256,2816)):
                raise ValueError("actual vision input differs from original public pixels and patch layout")
            result={"arm":active["arm"],"row_id":active["row_id"],"kv_diffs":active["kv_diffs"],
                    "vision_embedding_sha256":signature(fields["encoded_image"]),"nonce":active["nonce"],"uid":fields["batch"]["uid"],
                    "argmax":fields["sampler_argmax"],"event":active["event"],
                    "input_ids_sha256":signature(fields["embed_ids"]),"last_position":n-1}
            if active["arm"]=="capture":
                s,e=active["start"],active["end"]
                layers=active["pairs"]
                for d in GLOBAL:
                    k=fields[f"raw_kv_{d}"]
                    if k.dtype!=torch.bfloat16 or k.shape!=(n,1024):
                        raise ValueError("unexpected shared global projection")
                    layers[d]=(k[s:e].clone(),torch.arange(s,e))
                if set(layers)!=set(DEPTHS): raise ValueError("missing blind layer")
                result["layer_sha256"]={d:([signature(z.key),signature(z.value)] if isinstance(z,EventKV)
                                              else [signature(z[0])]) for d,z in sorted(layers.items())}
                state["events"][active["event"]]={"ids":ids,"start":s,"end":e,"layers":layers}
            else:
                result["native_logits"]=fields["native_logits"]
                result["sampler_logits"]=active["final"]
            stream=io.BytesIO()
            torch.save(result,stream)
            return stream.getvalue()
        finally:
            active["stack"].close()
            probe.active=None
            state["active"]=None
