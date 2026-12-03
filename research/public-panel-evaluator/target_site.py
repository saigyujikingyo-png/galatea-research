"""Run the source in its registered native environment and the O300 reader in the original training runtime."""
import base64
from contextlib import contextmanager
import hashlib
import json
import os
from pathlib import Path
import subprocess
from types import SimpleNamespace
from uuid import uuid4

import torch

from native_source_child import physical_uid
from target_readout import O300, canonical, digest, require, tensor_hash
from target_runtime import config, training_environment, verify_checkout


class Site:
    def __init__(self, record, panel, checkpoint, pins, child):
        self.record,self.panel,self.checkpoint,self.pins,self.child=record,panel,checkpoint,pins,child
        require(record["panel"]==panel and record["checkpoint"]==checkpoint,"unregistered target artifact")
        self.training_bytes=Path(record["training"]).read_bytes()
        self.training_sha256=record["training_sha256"]
        self.cold_bytes=Path(record["cold"]).read_bytes()
        self.cold_sha256=record["cold_sha256"]
        self.prepared_bytes=Path(record["prepared"]).read_bytes()
        self.prepared_sha256=record["prepared_sha256"]
        locations=Path(record["locations"]).read_bytes()
        require(digest(locations)==record["locations_sha256"],"different operator locations")
        self.a=config(locations,record["research"],record["board"])
        self.a.run="external-evaluation-"+uuid4().hex
        self.plan_bytes=self.a.plan.read_bytes()
        self.images=None

    def native_env(self):
        env=dict(os.environ)
        # The receiver's temporary Transformers wheel must not leak into the vLLM native process.
        env.update(PYTHONPATH=os.pathsep.join(self.record.get("source_pythonpath",[])),
                   VLLM_USE_V2_MODEL_RUNNER="0", CUDA_VISIBLE_DEVICES=self.record["source_visible_device"],
                   PYTHONDONTWRITEBYTECODE="1",HF_HUB_OFFLINE="1",TRANSFORMERS_OFFLINE="1")
        return env

    def source_preflight(self):
        init={"op":"preflight","research":str(self.a.research),"model":str(self.a.model),
              "pins":self.pins,"source_uuid":self.record["source_uuid"]}
        p=subprocess.run([self.record["source_python"],"-B","-c",self.child.decode("utf-8")],
             input=json.dumps(init).encode("ascii")+b"\n",stdout=subprocess.PIPE,stderr=subprocess.DEVNULL,
             env=self.native_env(),cwd=self.a.research,creationflags=getattr(subprocess,"CREATE_NO_WINDOW",0),check=True)
        out=json.loads(p.stdout)
        require(out["status"]=="SOURCE_REGISTERED_NO_FORWARD" and out["model_forwards"]==0,"source preflight failed")
        return out

    @contextmanager
    def native_events(self,session):
        from pilot_inputs import REV
        env=self.native_env()
        flags=getattr(subprocess,"CREATE_NO_WINDOW",0)
        with subprocess.Popen([self.record["source_python"],"-B","-c",self.child.decode("utf-8")],
                     stdin=subprocess.PIPE,stdout=subprocess.PIPE,stderr=subprocess.DEVNULL,
                     env=env,creationflags=flags,cwd=self.a.research) as proc:
            def send(obj):
                proc.stdin.write(json.dumps(obj,ensure_ascii=True,allow_nan=False,separators=(",",":")).encode("utf-8")+b"\n")
                proc.stdin.flush()
            def take():
                line=proc.stdout.readline()
                require(bool(line),"native child returned no frame")
                return json.loads(line)
            try:
                send({"research":str(self.a.research),"pins":self.pins,"model":str(self.a.model),"session":session,
                      "source_uuid":self.record["source_uuid"]})
                require(take()=={"status":"READY","revision":REV,"backend":"vllm-modelopt"},"source engine not ready")
                def capture(pair,event,history,rgb,png):
                    prefix=session+"-right-"+uuid4().hex
                    rgb_sha=digest(rgb.tobytes())
                    send({"uid_prefix":prefix,"pair":pair,"event":event,"history":history,"png_sha256":png,
                          "png":self.images[png],"rgb_sha256":rgb_sha})
                    meta=take()
                    require(meta["session"]==session and meta["pair"]==pair and meta["event"]==event and
                            meta["uid_prefix"]==prefix and meta["uid"]==prefix+"-"+meta["nonce"] and
                            len(meta["nonce"])==32 and all(c in "0123456789abcdef" for c in meta["nonce"]) and
                            physical_uid(meta["uid"],meta["physical_uid"]) and meta["revision"]==REV and
                            meta["png_sha256"]==png and meta["rgb_sha256"]==rgb_sha,"wrong physical prefill")
                    n=meta["length"]
                    raw=bytearray(base64.b64decode(meta.pop("tensor"),validate=True))
                    require(type(n) is int and 0<n<1024 and len(raw)==n*2*2816*2, "incomplete native hidden")
                    h=torch.frombuffer(raw,dtype=torch.bfloat16).view(n,2,2816)
                    require(meta["layers"]==[tensor_hash(h[:,j]) for j in (0,1)] and torch.isfinite(h).all().item(),
                            "different returned per-token layers")
                    return h, meta
                yield capture
                send({"op":"finish"})
                require(take()=={"status":"RELEASED"},"source engine did not release")
            finally:
                proc.stdin.close()
            require(proc.wait()==0,"native source did not exit cleanly")

    @contextmanager
    def receiver(self):
        from paired_run import open_base, receiver
        from transformers import AutoProcessor
        base=open_base(self.a)
        # The paired receiver consumes a physical cache only as an arithmetic/lineage witness. The new prompt is rendered separately.
        proc=AutoProcessor.from_pretrained(str(self.a.model),local_files_only=True,trust_remote_code=False)
        with receiver(self.a,base,False) as ctx:
            yield SimpleNamespace(ctx=ctx,processor=proc,o_sha256=base.original["terminal"]["checkpoint_sha256"])


@contextmanager
def open_target(record,panel,checkpoint,pins,child,raw,images):
    from target_readout import MountedTarget
    site=Site(record,panel,checkpoint,pins,child)
    site.images=images
    with training_environment(site.a,pins):
        target=MountedTarget(site,raw,panel,checkpoint)
        yield target
