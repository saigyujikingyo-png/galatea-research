"""Small learned ambient scene state plus overlapping active/passive attention gates."""
from dataclasses import dataclass
import math
import numpy as np
import torch
from torch import nn
from data import BINS,C,CLASSES,DT,features,powers,STEP_SAMPLES

ARMS=("full","rms_only","no_query","reset_state")
class AmbientNet(nn.Module):
    def __init__(self,arm="full"):
        super().__init__()
        if arm not in ARMS:raise ValueError("ARM")
        self.arm=arm
        self.encoder=nn.Sequential(nn.Conv1d(1,8,5,padding=2),nn.SiLU(),
            nn.Conv1d(8,8,5,stride=2,padding=2),nn.SiLU(),nn.Flatten(),nn.Linear(8*(BINS//2),32),nn.Tanh())
        self.cell=nn.GRUCell(32,48)
        self.tau_raw=nn.Parameter(torch.zeros(48))
        self.presence=nn.Linear(32,C)
        self.mask=nn.Linear(32,(C+1)*BINS)
        self.routes=nn.Sequential(nn.Linear(32+48+C+C,48),nn.SiLU(),nn.Linear(48,2*C))
        self.future=nn.Linear(48,BINS)

    def initial(self,batch,device):
        return torch.zeros(batch,48,device=device)

    def step(self,x,q,h,valid,dt=DT,rms=None):
        if self.arm=="rms_only":
            # All dimensions carry the same true PCM RMS: same tensor shape, parameter count and compute.
            if rms is None:raise ValueError("RMS_OBSERVATION_REQUIRED")
            x=((rms[:,None]+70)/20).expand_as(x)
        if self.arm=="no_query":q=torch.zeros_like(q)
        if self.arm=="reset_state":h=torch.zeros_like(h)
        enc=self.encoder(x[:,None,:])
        candidate=self.cell(enc,h)
        tau=.05+torch.nn.functional.softplus(self.tau_raw)
        alpha=1-torch.exp(torch.as_tensor(dt,device=x.device)/-tau)
        updated=h+alpha*(candidate-h)
        # Invalid acquisition is not numerical silence and does not assimilate a fake zero observation.
        h=torch.where(valid[:,None].bool(),updated,h*math.exp(-float(dt)/30))
        p=torch.sigmoid(self.presence(enc))
        route=torch.sigmoid(self.routes(torch.cat((enc,h,p,q),dim=-1))).reshape(-1,2,C)
        route=route*p[:,None,:]*valid[:,None,None]
        mask=self.mask(enc).reshape(-1,C+1,BINS).softmax(dim=1)
        return {"presence":p*valid[:,None],"active":route[:,0],"passive":route[:,1],
                "masks":mask,"future":self.future(h)},h

    def forward(self,x,q,valid,h=None,rms=None):
        # Batch only independent per-window transforms. Recurrent state remains strictly causal.
        n,t,_=x.shape
        if h is None:h=self.initial(n,x.device)
        if self.arm=="rms_only":
            if rms is None:raise ValueError("RMS_OBSERVATION_REQUIRED")
            x=((rms[...,None]+70)/20).expand_as(x)
        if self.arm=="no_query":q=torch.zeros_like(q)
        enc=self.encoder(x.reshape(n*t,1,BINS)).reshape(n,t,32)
        tau=.05+torch.nn.functional.softplus(self.tau_raw)
        alpha=1-torch.exp(torch.as_tensor(DT,device=x.device)/-tau)
        states=[]
        for i in range(t):
            if self.arm=="reset_state":h=torch.zeros_like(h)
            candidate=self.cell(enc[:,i],h)
            updated=h+alpha*(candidate-h)
            h=torch.where(valid[:,i,None].bool(),updated,h*math.exp(-DT/30))
            states.append(h)
        history=torch.stack(states,dim=1)
        p=torch.sigmoid(self.presence(enc))
        route=torch.sigmoid(self.routes(torch.cat((enc,history,p,q),dim=-1))).reshape(n,t,2,C)
        route=route*p[:,:,None,:]*valid[:,:,None,None]
        return {"presence":p*valid[...,None],"active":route[:,:,0],"passive":route[:,:,1],
                "masks":self.mask(enc).reshape(n,t,C+1,BINS).softmax(dim=2),
                "future":self.future(history)},h


def loss(output,batch):
    v=batch["valid"]
    def bce(p,y):
        per=torch.nn.functional.binary_cross_entropy(p.clamp(1e-6,1-1e-6),y,reduction="none")
        weights=1+3*y
        return (per*weights*v[...,None]).sum()/(weights*v[...,None]).sum().clamp_min(1)
    presence=bce(output["presence"],batch["presence"])
    active=bce(output["active"],batch["active"])
    passive=bce(output["passive"],batch["passive"])
    # Ideal spectral-ratio teacher is generated from component tracks, never an inference feature.
    kl=-(batch["mask"]*output["masks"].clamp_min(1e-8).log()).sum(dim=2).mean(dim=-1)
    mask=(kl*v).sum()/v.sum().clamp_min(1)
    pair=v[:,:-1]*v[:,1:]
    pred=((output["future"][:,:-1]-batch["x"][:,1:])**2).mean(dim=-1)
    prediction=(pred*pair).sum()/pair.sum().clamp_min(1)
    return presence+active+passive+.25*mask+.05*prediction, {
        "presence":presence.detach(),"active":active.detach(),"passive":passive.detach(),
        "mask":mask.detach(),"prediction":prediction.detach()}

def binary(p,y,valid):
    select=valid[...,None].expand_as(y).bool()
    pred=p[select]>=.5;true=y[select].bool()
    tp=int((pred&true).sum());fp=int((pred&~true).sum());fn=int((~pred&true).sum());tn=int((~pred&~true).sum())
    return {"tp":tp,"fp":fp,"fn":fn,"tn":tn,"precision":tp/max(1,tp+fp),
            "recall":tp/max(1,tp+fn),"f1":2*tp/max(1,2*tp+fp+fn),
            "falsePositiveRate":fp/max(1,fp+tn)}

@torch.no_grad()
def metrics(output,batch):
    result={k:binary(output[k],batch[k],batch["valid"]) for k in ("presence","active","passive")}
    pred=output["masks"][:,:,:C]*batch["power"][:,:,None,:]
    truth=batch["sourcePower"]
    # A research target-spectrum readout, not reconstructed waveform/source-separation acceptance.
    err=((10*torch.log10(pred.clamp_min(1e-12))-10*torch.log10(truth.clamp_min(1e-12)))**2)
    known=batch["presence"]*batch["valid"][...,None]
    result["sourceSpectrumRmseDb"]=float(torch.sqrt((err*known[...,None]).sum()/(known.sum()*BINS).clamp_min(1)))
    return result

class AttentionRuntime:
    """Research consumer: a real learned gate selects target spectra and returns observed focus summaries."""
    def __init__(self,model):
        self.model=model.eval()
        self.device=next(model.parameters()).device
        self.h=model.initial(1,self.device)
        self.seq=0;self.time=0.0

    @torch.no_grad()
    def push(self,pcm,query=None,valid=True):
        if query is not None and query not in CLASSES:raise ValueError("TARGET")
        if valid and len(pcm)!=STEP_SAMPLES:raise ValueError("WINDOW")
        x=features(np.asarray(pcm,np.float32))[0] if valid else np.zeros(BINS,np.float32)
        raw=powers(np.asarray(pcm,np.float32))[0] if valid else np.zeros(BINS,np.float32)
        q=np.zeros(C,np.float32)
        if query is not None:q[CLASSES.index(query)]=1
        out,self.h=self.model.step(torch.from_numpy(x)[None].to(self.device),
            torch.from_numpy(q)[None].to(self.device),self.h,
            torch.tensor([float(valid)],device=self.device),rms=torch.tensor([float(10*np.log10(max(float(np.mean(np.asarray(pcm)**2)),1e-12))) if valid else -120.],device=self.device))
        result={k:v[0].cpu().numpy() for k,v in out.items()}
        focus=[]
        for c,name in enumerate(CLASSES):
            a,p=float(result["active"][c]),float(result["passive"][c])
            if max(a,p)<.5:continue
            selected=raw*result["masks"][c]
            focus.append({"source":name,"reason":"active+passive" if min(a,p)>=.5 else ("active" if a>=.5 else "passive"),
                "weight":max(a,p),"observedTargetBandPower":selected.tolist(),
                "observedTargetLevelDb":float(10*np.log10(max(float(selected.mean()),1e-12)))})
        self.seq+=1;self.time+=DT
        return {"seq":self.seq,"atSeconds":self.time,"valid":bool(valid),
                "backgroundPresence":result["presence"].tolist(),"activeAttention":result["active"].tolist(),
                "passiveAttention":result["passive"].tolist(),"focus":focus,
                "acceptance":"synthetic-research-feature-consumption"}
