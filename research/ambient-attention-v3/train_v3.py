"""Prepared finite edge-only fit. Not invoked by CPU checks; no heldout entry point."""
import argparse,hashlib,json,time,platform
from pathlib import Path
import numpy as np
import torch
from config_v3 import CONTRACT,CONTRACT_SHA,ARMS,SPLITS
from data_v3 import sha
from model_v3 import AmbientNet
from loss_v3 import objective
from adapter_v3 import binding

def source_hashes():
    return {p.name:sha(p) for p in sorted(Path(__file__).parent.glob("*")) if p.is_file()}

def batches(seed,updates,groups):
    if groups%4:raise ValueError("BALANCED_GROUP_COUNT")
    r=np.random.default_rng(seed+CONTRACT["training"]["batchSequenceSeedOffset"])
    for _ in range(updates):
        selected=[int(r.integers(groups//4))*4+c for c in range(4)]
        yield np.array([g*4+v for g in selected for v in range(4)])

def load_bound(path,split):
    if split not in SPLITS:raise ValueError("TRAIN_DEV_ONLY")
    start,count=SPLITS[split]
    path=Path(path);m=json.loads(path.with_suffix(".json").read_text(encoding="utf8"))
    if m.get("format")!="ambient-v3-train-dev" or m.get("contractSha256")!=CONTRACT_SHA:
        raise ValueError("CONTRACT_BINDING")
    if m.get("split")!=split or m.get("completeSplit") is not True or m.get("sha256")!=sha(path):
        raise ValueError("DATA_BINDING")
    if type(m.get("groups")) is not int or m["groups"]!=count:raise ValueError("GROUP_BINDING")
    with np.load(path,allow_pickle=False) as z:data={k:torch.from_numpy(z[k]) for k in z.files}
    if len(data["x"])!=count*4 or not isinstance(m.get("episodes"),list) or len(m["episodes"])!=count*4:
        raise ValueError("GROUP_BINDING")
    for i,meta in enumerate(m["episodes"]):
        if meta.get("split")!=split or type(meta.get("seed")) is not int or meta["seed"]!=start+i//4:
            raise ValueError("EPISODE_SOURCE")
        if meta["group"]!=i//4 or meta["target"]!=(i//4)%4 or meta["targetPresent"]!=(i%4>=2) or meta["queryOn"]!=bool(i%2):
            raise ValueError("VARIANT_ORDER")
    return data,m

@torch.no_grad()
def evaluate(model,data,limit=None):
    n=len(data["x"]) if limit is None else min(limit,len(data["x"]));sums={};den=0
    model.eval()
    for start in range(0,n,16):
        b={k:v[start:min(start+16,n)].to("cuda") for k,v in data.items()}
        out,_=model(b);loss,parts,_=objective(out,b,model.arm);size=len(b["x"]);den+=size
        for k,v in {"total":loss,**parts}.items():sums[k]=sums.get(k,0)+float(v)*size
    return {"scenes":n,"meanBatchLoss":{k:v/den for k,v in sums.items()}}

def fit(args):
    # Existing Root reservation/runner owns resource admission; this guard prevents laptop/CPU fallback.
    if not torch.cuda.is_available() or "RTX PRO 4000" not in torch.cuda.get_device_name(0):
        raise RuntimeError("EDGE_RTX_PRO_4000_REQUIRED")
    cfg=CONTRACT["training"]
    if args.seed not in cfg["seeds"] or args.arm not in ARMS:raise ValueError("FROZEN_ARM_SEED")
    train,manifest=load_bound(args.train,"train");dev,_=load_bound(args.dev,"dev")
    out=Path(args.out);out.mkdir(parents=True,exist_ok=False)
    def save(name,obj):
        with (out/name).open("x",encoding="utf8") as f:json.dump(obj,f,indent=2,allow_nan=False)
    torch.set_num_threads(2);torch.manual_seed(args.seed);torch.cuda.manual_seed_all(args.seed)
    torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
    model=AmbientNet(args.arm).to("cuda");opt=torch.optim.AdamW(model.parameters(),lr=cfg["learningRate"],weight_decay=cfg["weightDecay"])
    initial={"arm":args.arm,"seed":args.seed,"contractSha256":CONTRACT_SHA,"source":source_hashes(),
      "trainSha256":sha(args.train),"devSha256":sha(args.dev),"training":cfg,
      "parameters":sum(p.numel() for p in model.parameters()),"testOpened":False,
      "environment":{"python":platform.python_version(),"torch":torch.__version__,"numpy":np.__version__,"gpu":torch.cuda.get_device_name(0)}}
    save("freeze.json",initial)
    curves=[];checks=[];t=time.perf_counter();torch.cuda.reset_peak_memory_stats()
    for step,index in enumerate(batches(args.seed,cfg["updates"],manifest["groups"]),1):
        model.train();b={k:v[index].to("cuda") for k,v in train.items()}
        opt.zero_grad(set_to_none=True);y,_=model(b);loss,parts,counts=objective(y,b,args.arm)
        if not torch.isfinite(loss):raise RuntimeError("NONFINITE_LOSS")
        loss.backward();norm=torch.nn.utils.clip_grad_norm_(model.parameters(),cfg["gradientClip"])
        if not torch.isfinite(norm):raise RuntimeError("NONFINITE_GRADIENT")
        opt.step()
        if step==1 or step%50==0:
            row={"step":step,"loss":float(loss.detach()),"gradientNorm":float(norm),
                 "parts":{k:float(v.detach()) for k,v in parts.items()},"counts":counts,"seconds":time.perf_counter()-t}
            curves.append(row);print(json.dumps(row),flush=True)
        if step%200==0:
            checks.append({"step":step,"trainFirst16Groups":evaluate(model,train,64),"dev":evaluate(model,dev)})
    package={"format":"ambient-attention-research-v3","contractSha256":CONTRACT_SHA,"binding":binding(),
      "arm":args.arm,"seed":args.seed,"state":{k:v.detach().cpu() for k,v in model.state_dict().items()}}
    torch.save(package,out/"model.pt")
    loaded=torch.load(out/"model.pt",map_location="cpu",weights_only=True)
    exact=all(torch.equal(v,loaded["state"][k]) for k,v in package["state"].items())
    if not exact:raise RuntimeError("RELOAD_MISMATCH")
    save("result.json",{"status":"COMPLETE_TRAIN_DEV_ONLY","modelSha256":sha(out/"model.pt"),
      "source":initial["source"],"contractSha256":CONTRACT_SHA,"reloadExact":exact,"curves":curves,"checks":checks,
      "optimizerUpdates":cfg["updates"],"seconds":time.perf_counter()-t,"peakAllocatedBytes":torch.cuda.max_memory_allocated(),
      "testOpened":False,"qualityAcceptance":"NOT_EVALUATED"})

if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--train",required=True);p.add_argument("--dev",required=True)
    p.add_argument("--arm",choices=ARMS,required=True);p.add_argument("--seed",type=int,required=True);p.add_argument("--out",required=True)
    fit(p.parse_args())
