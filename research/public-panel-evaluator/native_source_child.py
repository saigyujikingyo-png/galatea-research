"""Registered V1 source worker on an already assigned local GPU. All input and tensor transport is in RAM."""
import asyncio
import base64
import hashlib
import io
import json
import os
from pathlib import Path
import sys
from types import SimpleNamespace


def physical_uid(uid, actual):
    if actual == uid:
        return True
    prefix=uid+"-"
    if not actual.startswith(prefix):
        return False
    suffix=actual[len(prefix):]
    return len(suffix)==8 and all(c in "0123456789abcdef" for c in suffix)


class RamFailureSink:
    # pilot_capture attempts to preserve a raw failed trace. The private panel allows RAM only.
    def __truediv__(self, _name):
        return self
    def open(self, mode):
        if mode != "xb":
            raise ValueError("unexpected failure sink mode")
        return io.BytesIO()


def main():
    # CUDA/vLLM may log to OS stdout or stderr. Only the duplicated descriptor carries the protocol.
    out=os.fdopen(os.dup(1),"wb")
    with open(os.devnull,"wb") as silent:
        os.dup2(silent.fileno(),1)
        os.dup2(silent.fileno(),2)
    def send(obj):
        out.write(json.dumps(obj,separators=(",",":"),allow_nan=False).encode("utf-8")+b"\n")
        out.flush()
    def receive():
        data=sys.stdin.buffer.readline()
        return json.loads(data) if data else None
    try:
        init=receive()
        research=Path(init["research"])
        pins=init["pins"]
        joined=json.dumps(pins,sort_keys=True,separators=(",",":")).encode()
        if hashlib.sha256(joined).hexdigest()!="984b6e4be3bf8b40fd2a6f7cadc36769051bfe549069899f16b805f22ab6113f":
            raise ValueError("different source manifest")
        for name,sha in pins.items():
            if name.startswith("dual-gemma-channels/"):
                if hashlib.sha256((research/name).read_bytes().replace(b"\r\n",b"\n")).hexdigest()!=sha:
                    raise ValueError("changed source")
        sys.path.insert(0,str(research/"dual-gemma-channels"))
        import torch
        from PIL import Image
        from transformers import AutoProcessor
        from campaign_cache import render
        from pilot_capture import native_session, describe_row
        from pilot_inputs import inputs_identity, REV, require
        from pilot_worker import tensor_sha
        model=Path(init["model"])
        require(torch.cuda.device_count()==1 and str(torch.cuda.get_device_properties(0).uuid).lower()
                .removeprefix("gpu-")==init["source_uuid"].lower().removeprefix("gpu-"), "different assigned source")
        model_files=inputs_identity(model,weights=True)
        if init.get("op")=="preflight":
            from importlib.metadata import version
            runtime=version("vllm")
            require(runtime.split("+")[0]=="0.32.0","wrong native source runtime")
            gpu=torch.cuda.get_device_properties(0)
            send({"status":"SOURCE_REGISTERED_NO_FORWARD","model_files_sha256":hashlib.sha256(
                 json.dumps(model_files,sort_keys=True,separators=(",",":")).encode()).hexdigest(),
                 "gpu_uuid_sha256":hashlib.sha256(str(gpu.uuid).lower().removeprefix("gpu-").encode()).hexdigest(),
                 "sm":[gpu.major,gpu.minor],"torch":str(torch.__version__),"vllm":runtime,
                 "transformers":version("transformers"),"model_forwards":0})
            return 0
        proc=AutoProcessor.from_pretrained(str(model),local_files_only=True,trust_remote_code=False)
        args=SimpleNamespace(model=model,run=init["session"],out=RamFailureSink())
        with asyncio.Runner() as runner:
            session=native_session(args,{})
            capture=runner.run(session.__aenter__())
            try:
                send({"status":"READY","revision":REV,"backend":"vllm-modelopt"})
                while (item:=receive()) is not None:
                    if item == {"op":"finish"}:
                        break
                    data=base64.b64decode(item["png"],validate=True)
                    require(hashlib.sha256(data).hexdigest()==item["png_sha256"], "different PNG")
                    with Image.open(io.BytesIO(data)) as image:
                        require(image.format=="PNG","wrong image")
                        rgb=image.convert("RGB")
                    try:
                        rgb_sha=hashlib.sha256(rgb.tobytes()).hexdigest()
                        require(rgb_sha==item["rgb_sha256"], "different RGB")
                        m={"event":item["event"],"target":None,"png_sha256":item["png_sha256"],"pixel_sha256":rgb_sha}
                        p=render(proc.tokenizer,"right",item["history"],item["event"],m,rgb,item["pair"])
                        def consume(fields,batch,nonce,emitted,uid):
                            row=describe_row(p,"vllm-modelopt",fields,batch,nonce,emitted)
                            require(fields["external_uid"]==uid and uid==item["uid_prefix"]+"-"+nonce and
                                    physical_uid(uid,row["physical_uid"]), "unbound physical UID")
                            xs=[fields["layer_24"],fields["layer_30"]]
                            raw=torch.stack(xs,dim=1).contiguous().view(torch.uint8).numpy().tobytes()
                            return {"session":init["session"],"pair":item["pair"],"event":item["event"],
                                "uid":uid,"uid_prefix":item["uid_prefix"],"nonce":nonce,"physical_uid":row["physical_uid"],
                                "revision":REV,"length":row["length"],"expanded_ids_sha256":row["expanded_ids_sha256"],
                                "png_sha256":row["png_sha256"],"rgb_sha256":row["rgb_sha256"],
                                "layers":[tensor_sha(x) for x in xs],"tensor":base64.b64encode(raw).decode("ascii")}
                        send(runner.run(capture(proc,p,item["uid_prefix"],consume)))
                    finally:
                        rgb.close()
            finally:
                runner.run(session.__aexit__(None,None,None))
        send({"status":"RELEASED"})
        return 0
    except BaseException:
        send({"status":"FAILED"})
        return 2
    finally:
        out.close()


if __name__=="__main__":
    raise SystemExit(main())
