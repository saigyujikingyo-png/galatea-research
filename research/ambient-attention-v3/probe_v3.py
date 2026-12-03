"""Finite untrained CPU train/dev probes; deliberately no optimizer."""
import argparse,hashlib,json,os,platform,time
from pathlib import Path
import numpy as np
import torch
from config_v3 import CONTRACT,CONTRACT_SHA,ARMS
from data_v3 import group
from model_v3 import AmbientNet,tensor_batch
from loss_v3 import base_loss,conditional_loss,transition_loss,objective
from evaluation_v3 import score

def digest_array(x):
    a=np.ascontiguousarray(x)
    h=hashlib.sha256(str(a.dtype).encode()+str(a.shape).encode());h.update(a.tobytes());return h.hexdigest()

def collect(split,n):
    items=[];episodes=[];prefix=[];queries=[]
    for index in range(n):
        g=group(split,index,True);c=g[2][1]["target"];events=g[2][1]["events"][c]
        if events and events[0]["start"]>0:
            upto=events[0]["start"]
            prefix.append(float(np.max(np.abs(g[0][2][:upto]-g[2][2][:upto]))))
        queries.append(bool(np.array_equal(g[0][2],g[1][2]) and np.array_equal(g[2][2],g[3][2])))
        for item,meta,_ in g:items.append(item);episodes.append(meta)
    data={k:np.stack([item[k] for item in items]) for k in items[0]}
    return data,episodes,{"groups":n,"scenes":len(items),"prefixChecks":len(prefix),
       "maxPrefixDifference":max(prefix,default=None),"allQueryPairsExact":all(queries),
       "unknownPassiveWindows":int((data["passive_valid"]==0).sum()),
       "arraySha256":{k:digest_array(a) for k,a in data.items()}}

def gradient_norm(model,value,names):
    params=[p for name,p in model.named_parameters() if any(name.startswith(n) for n in names)]
    grads=torch.autograd.grad(value,params,retain_graph=True,allow_unused=True)
    terms=[(g*g).sum() for g in grads if g is not None]
    return float(torch.sqrt(torch.stack(terms).sum())) if terms else 0.0

def run():
    if os.environ.get("CUDA_VISIBLE_DEVICES")!="-1":raise RuntimeError("CPU_PROBE_REQUIRES_CUDA_DISABLED")
    torch.set_num_threads(CONTRACT["currentCpu"]["maximumIntraopThreads"])
    t=time.perf_counter();train,tm,td=collect("train",CONTRACT["currentCpu"]["trainGroups"])
    dev,dm,dd=collect("dev",CONTRACT["currentCpu"]["devGroups"])
    for d in (td,dd):
        assert d["maxPrefixDifference"]==0 and d["allQueryPairsExact"]
    b={k:torch.from_numpy(v[:4*CONTRACT["currentCpu"]["gradientGroups"]]) for k,v in train.items()}
    db={k:torch.from_numpy(v) for k,v in dev.items()}
    arms={}
    for arm in ARMS:
        torch.manual_seed(73);model=AmbientNet(arm)
        with torch.no_grad():
            out,_=model(db)
            assert all(torch.isfinite(x).all() for x in out.values())
            metrics=score({k:v.numpy() for k,v in out.items()},dev,dm)
        output,_=model(b);total,parts,counts=objective(output,b,arm)
        base=base_loss(output,b);cond,cc=conditional_loss(output,b);boundary,persist,tc=transition_loss(output,b)
        gradient={}
        for key,val in (("presence",base["presence"]),("active",base["active"]),("conditional",cond),
                        ("boundary",boundary),("persistence",persist)):
            gradient[key]={label:gradient_norm(model,val,names) for label,names in
               (("presenceHead",["presence."]),("encoderAndState",["encoder.","cell."]),("route",["routes."]))}
        total.backward()
        assert all(p.grad is None or torch.isfinite(p.grad).all() for p in model.parameters())
        assert gradient["conditional"]["presenceHead"]>0
        arms[arm]={"parameters":sum(x.numel() for x in model.parameters()),
          "initialLoss":float(total.detach()),"lossParts":{k:float(v.detach()) for k,v in parts.items()},
          "counts":counts,"conditionCounts":cc,"transitionCounts":tc,"gradientNorms":gradient,
          "untrainedDevDiagnostic":metrics}
    return {"status":"CPU_MECHANISMS_ONLY","acceptance":"NOT_TRAINED_NO_QUALITY_ACCEPTANCE",
      "contractSha256":CONTRACT_SHA,"seed":73,"train":td,"dev":dd,"arms":arms,
      "optimizerUpdates":0,"newTestGenerated":False,"gpuUsed":False,"seconds":time.perf_counter()-t,
      "environment":{"python":platform.python_version(),"numpy":np.__version__,"torch":torch.__version__,"threads":torch.get_num_threads()},
      "source":{p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(Path(__file__).parent.glob("*")) if p.is_file()}}

if __name__=="__main__":
    parser=argparse.ArgumentParser();parser.add_argument("--out",required=True);args=parser.parse_args()
    path=Path(args.out)
    if path.exists():raise FileExistsError("NO_OVERWRITE")
    result=run()
    with path.open("x",encoding="utf8") as f:json.dump(result,f,indent=2,allow_nan=False)
    print(json.dumps({"status":result["status"],"seconds":result["seconds"],"optimizerUpdates":0}))
