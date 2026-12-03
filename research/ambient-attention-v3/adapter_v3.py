"""The existing external A12 format, with v3 source and model bindings."""
import hashlib,json
from pathlib import Path
import numpy as np
import torch
from config_v3 import CONTRACT_SHA,CLASSES,SR,WINDOW
from model_v3 import AmbientNet,AttentionRuntime

def binding():
    here=Path(__file__).resolve().parent
    h=hashlib.sha256()
    for name in ("config_v3.py","contract.json","frontend_v3.py"):
        h.update(name.encode());h.update((here/name).read_bytes())
    value={"classes":list(CLASSES),"sampleRate":SR,"windowSamples":WINDOW,"preprocessSha256":h.hexdigest()}
    value["classBindingSha256"]=hashlib.sha256(json.dumps(value,sort_keys=True,separators=(",",":")).encode()).hexdigest()
    return value

class AmbientFeatureAdapter:
    def __init__(self,checkpoint,producer_epoch,clock_domain="edge-audio-samples",device="cpu"):
        if not isinstance(producer_epoch,str) or not producer_epoch:raise ValueError("EPOCH")
        path=Path(checkpoint);package=torch.load(path,map_location="cpu",weights_only=True)
        expected=binding()
        if package.get("format")!="ambient-attention-research-v3" or package.get("contractSha256")!=CONTRACT_SHA or package.get("binding")!=expected:
            raise ValueError("MODEL_BINDING")
        model=AmbientNet(package["arm"]);model.load_state_dict(package["state"]);model.to(device)
        self.runtime=AttentionRuntime(model);self.epoch=producer_epoch;self.clock=clock_domain;self.next_sample=None
        self.binding={**expected,"modelSha256":hashlib.sha256(path.read_bytes()).hexdigest()}

    def push(self,pcm,*,sample_start,query=None,valid=True):
        if type(sample_start) is not int or sample_start<0:raise ValueError("SAMPLE_START")
        if self.next_sample is not None and sample_start!=self.next_sample:raise ValueError("SAMPLE_SEQUENCE")
        x=np.asarray(pcm,np.float32)
        if x.shape!=(WINDOW,) or not np.isfinite(x).all():raise ValueError("PCM_WINDOW")
        result=self.runtime.push(x,query,valid)
        self.next_sample=sample_start+WINDOW
        return {"seq":result["seq"],"producerEpoch":self.epoch,"sampleStart":sample_start,"sampleEnd":self.next_sample,
          "clock":{"domain":self.clock,"sampleRate":SR},"valid":bool(valid),
          "binding":{**{k:self.binding[k] for k in ("modelSha256","preprocessSha256","classBindingSha256")},"classes":list(CLASSES)},
          "values":result["backgroundPresence"]+result["activeAttention"]+result["passiveAttention"]}
