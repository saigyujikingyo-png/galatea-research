"""Six factor-controlled models. Query never enters acoustic state or presence."""
import math
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from config_v3 import C,BINS,ARMS,DT,FRAMES,CLASSES
from frontend_v3 import FINE_BINS,Frontend

class AmbientNet(nn.Module):
    def __init__(self,arm="N0"):
        super().__init__()
        if arm not in ARMS:raise ValueError("ARM")
        self.arm=arm
        # Keep frozen v2 D names, order, dimensions and operations for N0 parity.
        self.encoder=nn.Sequential(nn.Conv1d(1,8,5,padding=2),nn.SiLU(),
            nn.Conv1d(8,8,5,stride=2,padding=2),nn.SiLU(),nn.Flatten(),nn.Linear(8*(BINS//2),32),nn.Tanh())
        self.cell=nn.GRUCell(32,48)
        self.tau_raw=nn.Parameter(torch.zeros(48))
        self.presence=nn.Linear(32+48,C)
        self.mask=nn.Linear(32,(C+1)*BINS)
        self.routes=nn.Sequential(nn.Linear(32+48+C+C,48),nn.SiLU(),nn.Linear(48,2*C))
        self.future=nn.Linear(48,BINS)
        if arm!="N0":
            self.time1=nn.Conv1d(32,32,3)
            self.time2=nn.Conv1d(32,32,3,dilation=2)
            self.ordered=nn.Sequential(nn.Linear(FRAMES*32,32),nn.Tanh())
        if arm not in ("N0","N1"):
            self.fine_encoder=nn.Sequential(nn.Linear(FINE_BINS,32),nn.SiLU(),nn.Linear(32,16),nn.Tanh())
            self.fuse=nn.Sequential(nn.Linear(49,32),nn.Tanh())

    def initial(self,n,device):
        return torch.zeros(n,48,device=device)

    def encode(self,b):
        n,t,_=b["x"].shape
        if self.arm=="N0":
            return self.encoder(b["x"].reshape(n*t,1,BINS)).reshape(n,t,32)
        short=self.encoder(b["short"].reshape(n*t*FRAMES,1,BINS)).reshape(n*t,FRAMES,32).transpose(1,2)
        ordered=F.silu(self.time1(F.pad(short,(2,0))))
        ordered=F.silu(self.time2(F.pad(ordered,(4,0))))
        enc=self.ordered(ordered.transpose(1,2).reshape(n*t,FRAMES*32)).reshape(n,t,32)
        if self.arm!="N1":
            valid=b["fine_valid"][...,None]
            fine=self.fine_encoder(b["fine"])*valid
            enc=self.fuse(torch.cat((enc,fine,valid),dim=-1))
        return enc

    def forward(self,b,h=None):
        enc=self.encode(b);n,t,_=enc.shape
        if h is None:h=self.initial(n,enc.device)
        valid=b["valid"];q=b["query"]
        tau=.05+F.softplus(self.tau_raw)
        alpha=1-torch.exp(torch.as_tensor(DT,device=enc.device)/-tau)
        states=[]
        for i in range(t):
            candidate=self.cell(enc[:,i],h);updated=h+alpha*(candidate-h)
            h=torch.where(valid[:,i,None].bool(),updated,h*math.exp(-DT/30))
            states.append(h)
        history=torch.stack(states,dim=1)
        presence=torch.sigmoid(self.presence(torch.cat((enc,history),dim=-1)))
        route_p=presence.detach()
        route=torch.sigmoid(self.routes(torch.cat((enc,history,route_p,q),dim=-1))).reshape(n,t,2,C)
        route=route*route_p[:,:,None,:]*valid[:,:,None,None]
        route=route*torch.stack((q,torch.ones_like(q)),dim=2)
        return {"presence":presence*valid[...,None],"active":route[:,:,0],"passive":route[:,:,1],
            "masks":self.mask(enc).reshape(n,t,C+1,BINS).softmax(dim=2),"future":self.future(history)},h

    def step(self,b,h=None):
        sequence={k:v[:,None] for k,v in b.items()}
        out,h=self(sequence,h)
        return {k:v[:,0] for k,v in out.items()},h

class AttentionRuntime:
    def __init__(self,model):
        self.model=model.eval();self.device=next(model.parameters()).device
        self.h=model.initial(1,self.device);self.frontend=Frontend();self.seq=0

    @torch.no_grad()
    def push(self,pcm,query=None,valid=True):
        if query is not None and query not in CLASSES:raise ValueError("TARGET")
        f=self.frontend.push(pcm,valid)
        q=np.zeros(C,np.float32)
        if query is not None:q[CLASSES.index(query)]=1
        b={k:torch.from_numpy(np.asarray(v)).reshape((1,)+np.asarray(v).shape).to(self.device) for k,v in f.items()}
        b["query"]=torch.from_numpy(q[None]).to(self.device)
        b["valid"]=torch.tensor([float(valid)],device=self.device)
        out,self.h=self.model.step(b,self.h)
        result={k:v[0].cpu().numpy() for k,v in out.items()}
        focus=[]
        for c,name in enumerate(CLASSES):
            active=float(result["active"][c]);passive=float(result["passive"][c])
            if max(active,passive)<.5:continue
            selected=f["power"]*result["masks"][c]
            focus.append({"source":name,"reason":"active+passive" if min(active,passive)>=.5 else ("active" if active>=.5 else "passive"),
                          "weight":max(active,passive),"observedTargetBandPower":selected.tolist()})
        self.seq+=1
        return {"seq":self.seq,"valid":valid,"backgroundPresence":result["presence"].tolist(),
                "activeAttention":result["active"].tolist(),"passiveAttention":result["passive"].tolist(),"focus":focus}

def tensor_batch(items,device="cpu"):
    return {k:torch.from_numpy(np.stack([item[k] for item in items])).to(device) for k in items[0]}
