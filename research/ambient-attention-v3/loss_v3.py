"""Base loss plus separable opportunity and transition mechanisms; explicit counts."""
import torch
from torch.nn import functional as F
from config_v3 import C,CONTRACT

def raw_bce(p,y):
    return F.binary_cross_entropy(p.clamp(1e-6,1-1e-6),y,reduction="none")

def base_loss(o,b):
    v=b["valid"];pv=b["passive_valid"]
    def bce(p,y,weight,available=None):
        weights=(1+3*y) if weight else torch.ones_like(y)
        mask=v[...,None]*weights
        if available is not None:mask=mask*available
        return (raw_bce(p,y)*mask).sum()/mask.sum().clamp_min(1)
    presence=bce(o["presence"],b["presence"],False)
    active=bce(o["active"],b["active"],True)
    passive=bce(o["passive"],b["passive"],True,pv)
    kl=-(b["mask"]*o["masks"].clamp_min(1e-8).log()).sum(dim=2).mean(dim=-1)
    mask=(kl*v).sum()/v.sum().clamp_min(1)
    pair=v[:,:-1]*v[:,1:]
    err=((o["future"][:,:-1]-b["x"][:,1:])**2).mean(dim=-1)
    prediction=(err*pair).sum()/pair.sum().clamp_min(1)
    return {"presence":presence,"active":active,"passive":passive,"mask":mask,"future":prediction}

def conditional_loss(o,b):
    per=.5*(raw_bce(o["presence"],b["presence"])+raw_bce(o["active"],b["active"]))
    available=b["valid"].bool();asked=b["query"].bool();hard=b["hard"].bool()
    parts=[];counts={}
    for c in range(C):
        for present in (False,True):
            for difficult in (False,True):
                take=available&asked[...,c]&(b["presence"][...,c].bool()==present)&(hard==difficult)
                count=int(take.sum());counts[f"{c}:{int(present)}:{int(difficult)}"]=count
                if count:parts.append(per[...,c][take].mean())
    result=torch.stack(parts).mean() if parts else o["presence"].sum()*0
    return result,counts

def transition_loss(o,b):
    terms=[];counts={};v=b["valid"].bool()
    for name in ("presence","active","passive"):
        y=b[name];available=v[...,None].expand_as(y)
        if name=="passive":available=available&b["passive_valid"].bool()
        change=torch.zeros_like(available)
        change[:,1:]=(y[:,1:]!=y[:,:-1])&available[:,1:]&available[:,:-1]
        if name=="active":
            change[:,1:]&=b["query"][:,1:].bool()&b["query"][:,:-1].bool()
        per=raw_bce(o[name],y);event_sum=torch.zeros_like(per);event_n=torch.zeros_like(per)
        for shift in range(CONTRACT["loss"]["boundaryWindows"]):
            length=y.shape[1]-shift
            take=change[:,:length].clone()
            for j in range(1,shift+1):
                take&=available[:,j:j+length]&(y[:,j:j+length]==y[:,:length])
            event_sum[:,:length]=event_sum[:,:length]+per[:,shift:shift+length]*take
            event_n[:,:length]=event_n[:,:length]+take
        event_mean=event_sum/event_n.clamp_min(1)
        for c in range(C):
            selected=change[...,c];count=int(selected.sum());counts[f"{name}:{c}"]=count
            if count:terms.append(event_mean[...,c][selected].mean())
    boundary=torch.stack(terms).mean() if terms else o["presence"].sum()*0
    k=CONTRACT["loss"]["persistenceWindows"]
    eligible=v[...,None]&b["query"].bool()&~b["presence"].bool()
    if eligible.shape[1]>=k:
        take=eligible.unfold(1,k,1).all(dim=-1)
        values=torch.maximum(o["active"],o["passive"]).unfold(1,k,1).prod(dim=-1)
        count=int(take.sum())
        persistent=values[take].mean() if count else values.sum()*0
    else:count=0;persistent=o["active"].sum()*0
    counts["persistentWindows"]=count
    return boundary,persistent,counts

def objective(o,b,arm):
    parts=base_loss(o,b)
    base=parts["presence"]+parts["active"]+parts["passive"]+.25*parts["mask"]+.05*parts["future"]
    total=base;parts["base"]=base;counts={}
    if arm in ("N3","N5"):
        cond,cc=conditional_loss(o,b);parts["conditional"]=cond;counts["conditional"]=cc
        total=total+CONTRACT["loss"]["conditionalWeight"]*cond
    if arm in ("N4","N5"):
        boundary,persist,tc=transition_loss(o,b);parts["boundary"]=boundary;parts["persistence"]=persist
        counts["transition"]=tc
        total=total+CONTRACT["loss"]["transitionWeight"]*(boundary+persist)
    return total,parts,counts
