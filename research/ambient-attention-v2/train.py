"""Finite GPU training and held-out evaluation. Never silently falls back to the laptop or CPU."""
import argparse, hashlib, json, os, platform, random, time
from pathlib import Path
import numpy as np
import torch
from data import DT,C,BINS
from model import AmbientNet,ARMS,loss,metrics
from adapter import binding
from evaluation import score_arrays

def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def save_json(p,x):Path(p).write_text(json.dumps(x,indent=2,allow_nan=False)+"\n",encoding="utf-8")
def source_hashes():
    here=Path(__file__).resolve().parent
    return {p.name:sha(p) for p in sorted(here.glob("*.py"))}
def load(path,device):
    with np.load(path,allow_pickle=False) as a:
        return {k:torch.from_numpy(a[k]).to(device) for k in a.files}
def slice_batch(data,index):return {k:v[index] for k,v in data.items()}
def forward(model,b):
    return model(b["x"],b["query"],b["valid"],rms=b["rms"])
def process_birth():
    p=Path("/proc/self/stat")
    if p.exists():return p.read_text().rsplit(")",1)[1].split()[19]
    return None
def resource_info():
    return {"hostname":platform.node(),"pid":os.getpid(),"pidBirth":process_birth(),
      "python":platform.python_version(),"torch":torch.__version__,"numpy":np.__version__,
      "cuda":torch.version.cuda,"precision":{"matmulTF32":torch.backends.cuda.matmul.allow_tf32,"cudnnTF32":torch.backends.cudnn.allow_tf32},
      "device":torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU",
      "temp":{k:os.environ.get(k) for k in ("TEMP","TMP","TMPDIR")}}
@torch.no_grad()
def evaluate(model,data,chunk=16):
    model.eval();allout={}
    for start in range(0,len(data["x"]),chunk):
        b=slice_batch(data,slice(start,start+chunk))
        o,_=forward(model,b)
        for k,v in o.items():allout.setdefault(k,[]).append(v)
    out={k:torch.cat(v) for k,v in allout.items()}
    value=metrics(out,data)
    return value,out

def fit(args):
    if not torch.cuda.is_available():raise RuntimeError("EDGE_CUDA_REQUIRED_NO_CPU_FALLBACK")
    if "RTX PRO 4000" not in torch.cuda.get_device_name(0):raise RuntimeError("WRONG_TRAINING_GPU")
    if args.steps!=600 or args.seed not in (73,101,137):raise ValueError("FROZEN_BUDGET")
    for file,split in ((args.train,"train"),(args.dev,"dev")):
        manifest=json.loads(Path(file).with_suffix(".json").read_text(encoding="utf8"))
        if manifest["split"]!=split or not manifest["completeSplit"] or manifest["sha256"]!=sha(file):raise ValueError("DATA_BINDING")
        expected="ordinary" if split=="train" and args.arm=="A" else "hard"
        if manifest["variant"]!=expected:raise ValueError("ARM_DATA_VARIANT")
    out=Path(args.out);out.mkdir(parents=True,exist_ok=False)
    random.seed(args.seed);np.random.seed(args.seed);torch.manual_seed(args.seed);torch.cuda.manual_seed_all(args.seed)
    torch.set_num_threads(2)
    torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cudnn.allow_tf32=False
    data=load(args.train,"cuda");dev=load(args.dev,"cuda")
    model=AmbientNet(args.arm).cuda()
    opt=torch.optim.AdamW(model.parameters(),lr=.003,weight_decay=.0001)
    count=sum(x.numel() for x in model.parameters())
    gen=torch.Generator(device="cpu");gen.manual_seed(args.seed+80000)
    freeze={"arm":args.arm,"seed":args.seed,"steps":args.steps,"batch":16,"lr":.003,"parameterCount":count,
      "source":source_hashes(),"trainSha256":sha(args.train),"devSha256":sha(args.dev),
      "environment":resource_info(),"testOpened":False}
    save_json(out/"freeze.json",freeze)
    initial_dev,_=evaluate(model,dev)
    log=[];t0=time.perf_counter()
    torch.cuda.reset_peak_memory_stats()
    for step in range(args.steps):
        model.train();idx=torch.randint(len(data["x"]),(16,),generator=gen).cuda()
        b=slice_batch(data,idx)
        opt.zero_grad(set_to_none=True);y,_=forward(model,b);objective,parts=loss(y,b,args.arm)
        if not torch.isfinite(objective):raise RuntimeError("NONFINITE_LOSS")
        objective.backward();norm=torch.nn.utils.clip_grad_norm_(model.parameters(),1.0)
        if not torch.isfinite(norm):raise RuntimeError("NONFINITE_GRADIENT")
        opt.step()
        if step%100==0 or step==args.steps-1:
            record={"step":step+1,"loss":float(objective.detach()),"gradientNorm":float(norm),
                    "seconds":time.perf_counter()-t0}
            log.append(record);print(json.dumps(record),flush=True)
    dev_metrics,dev_outputs=evaluate(model,dev)
    np.savez_compressed(out/"reference-dev-first.npz",**{k:v[:1].cpu().numpy() for k,v in dev_outputs.items()})
    package={"format":"ambient-attention-research-v2","binding":binding(),"arm":args.arm,"seed":args.seed,
      "state":{k:v.detach().cpu() for k,v in model.state_dict().items()},"dt":DT}
    torch.save(package,out/"model.pt")
    saved=torch.load(out/"model.pt",map_location="cpu",weights_only=True)
    byte_equal=all(torch.equal(v,saved["state"][k]) for k,v in package["state"].items())
    assert byte_equal
    result={"status":"COMPLETE","source":source_hashes(),"modelSha256":sha(out/"model.pt"),
      "initialDev":initial_dev,"dev":dev_metrics,"reloadStateByteExact":byte_equal,
      "referenceDevSha256":sha(out/"reference-dev-first.npz"),"peakAllocatedBytes":torch.cuda.max_memory_allocated(),
      "wallSeconds":time.perf_counter()-t0,"log":log,"testOpened":False,"environment":resource_info()}
    save_json(out/"result.json",result);print(json.dumps({"status":"COMPLETE","dev":dev_metrics,"seconds":result["wallSeconds"]}),flush=True)

def score(args):
    out=Path(args.out);out.mkdir(parents=True,exist_ok=False)
    device="cuda" if args.gpu else "cpu"
    if args.gpu and (not torch.cuda.is_available() or "RTX PRO 4000" not in torch.cuda.get_device_name(0)):
        raise RuntimeError("WRONG_EVALUATION_GPU")
    torch.set_num_threads(2)
    torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cudnn.allow_tf32=False
    package=torch.load(args.model,map_location="cpu",weights_only=True)
    if package.get("binding")!=binding():raise ValueError("PREPROCESS_BINDING")
    manifest=json.loads(Path(args.data).with_suffix(".json").read_text(encoding="utf8"))
    if manifest["sha256"]!=sha(args.data) or manifest["split"]!="test" or not manifest["completeSplit"]:raise ValueError("TEST_BINDING")
    model=AmbientNet(package["arm"]);model.load_state_dict(package["state"]);model.to(device)
    data=load(args.data,device);t0=time.perf_counter()
    value,outputs=evaluate(model,data)
    # Actual gate -> selected target spectra -> observed consumer outputs, evaluated for all held-out frames.
    presence=data["presence"];valid=data["valid"];query=data["query"]
    absent=(query*(1-presence)*valid[...,None]).bool()
    absent_count=int(absent.sum())
    false_active=int((outputs["active"][absent]>=.5).sum()) if absent_count else 0
    attention=torch.maximum(outputs["active"],outputs["passive"])
    selected=outputs["masks"][:,:,:C]*data["power"][:,:,None,:]
    focused=(attention>=.5)&valid[...,None].bool()
    consumed_count=int(focused.sum())
    real_focus=int((focused&presence.bool()).sum())
    # Store numerical traces, not source PCM.
    np.savez_compressed(out/"traces.npz",active=outputs["active"].cpu().numpy(),
        passive=outputs["passive"].cpu().numpy(),presence=outputs["presence"].cpu().numpy(),
        targetLevelDb=(10*torch.log10(selected.mean(dim=-1).clamp_min(1e-12))).cpu().numpy())
    detailed=score_arrays({k:v.cpu().numpy() for k,v in outputs.items()}, {k:v.cpu().numpy() for k,v in data.items()},manifest["episodes"])
    result={"status":"COMPLETE","arm":package["arm"],"seed":package["seed"],"classwise":detailed,"modelSha256":sha(args.model),"dataSha256":sha(args.data),"manifestSha256":sha(Path(args.data).with_suffix(".json")),
      "metrics":value,"absentQuery":{"frames":absent_count,"falseFocus":false_active,
          "falseFocusRate":false_active/max(1,absent_count)},
      "consumer":{"actualFocusedTargetWindows":consumed_count,"presentSourceWindows":real_focus,
          "precision":real_focus/max(1,consumed_count),"output":"selected learned-mask target spectrum; not reconstructed waveform"},
      "wallSeconds":time.perf_counter()-t0,"environment":resource_info(),
      "source":source_hashes(),"traceSha256":sha(out/"traces.npz")}
    save_json(out/"result.json",result);print(json.dumps(result),flush=True)

if __name__=="__main__":
    p=argparse.ArgumentParser();sub=p.add_subparsers(dest="mode",required=True)
    f=sub.add_parser("fit");f.add_argument("--train",required=True);f.add_argument("--dev",required=True)
    f.add_argument("--arm",choices=ARMS,required=True);f.add_argument("--seed",type=int,required=True)
    f.add_argument("--steps",type=int,default=600);f.add_argument("--out",required=True)
    e=sub.add_parser("score");e.add_argument("--model",required=True);e.add_argument("--data",required=True)
    e.add_argument("--out",required=True);e.add_argument("--gpu",action="store_true")
    a=p.parse_args();fit(a) if a.mode=="fit" else score(a)
