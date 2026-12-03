"""Prepare a fixed tiny train set, or fit once on an independently admitted edge GPU."""
import argparse,hashlib,json,platform,time
from pathlib import Path
import numpy as np
import torch
from config_v3 import CONTRACT_SHA,SPLITS,ARMS
from data_v3 import group,sha
from model_v3 import AmbientNet,tensor_batch
from loss_v3 import objective
from evaluation_v3 import score
from adapter_v3 import binding

HERE=Path(__file__).resolve().parent
PLAN=json.loads((HERE/"small_plan.json").read_text(encoding="utf8"))
PLAN_SHA=sha(HERE/"small_plan.json")
DATA_SOURCE=("config_v3.py","contract.json","data_v3.py","frontend_v3.py")
MODEL_SOURCE=("config_v3.py","contract.json","frontend_v3.py","model_v3.py","loss_v3.py","evaluation_v3.py","adapter_v3.py")

def save_json(path,value):
    with Path(path).open("x",encoding="utf8",newline="\n") as f:json.dump(value,f,indent=2,allow_nan=False)

def state_sha(state,names=None):
    h=hashlib.sha256()
    for name in sorted(state if names is None else names):
        a=state[name].detach().cpu().contiguous().numpy()
        h.update(name.encode());h.update(str(a.dtype).encode());h.update(json.dumps(a.shape).encode());h.update(a.tobytes())
    return h.hexdigest()

def initial_states():
    states={}
    for arm in PLAN["arms"]:
        torch.manual_seed(PLAN["seed"]);model=AmbientNet(arm)
        states[arm]=model.state_dict()
    return states

def initialization(states=None):
    if states is None:states=initial_states()
    shared=sorted(set.intersection(*(set(s) for s in states.values())))
    hashes={arm:{"full":state_sha(s),"shared":state_sha(s,shared)} for arm,s in states.items()}
    if len({r["shared"] for r in hashes.values()})!=1:raise ValueError("SHARED_INITIALIZATION")
    if len({hashes[a]["full"] for a in ("N2","N3","N4","N5")})!=1:raise ValueError("LOSS_ARM_INITIALIZATION")
    return {"format":"ambient-v3-frozen-initialization-1","seed":PLAN["seed"],"sharedParameterNames":shared,"arms":hashes,
      "meaning":"All common parameters equal; only N2-N5 have identical complete architecture/state."}

def export_initialization(root):
    root=Path(root);states=initial_states();meta=initialization(states)
    arrays={arm+"::"+name:value.detach().cpu().numpy() for arm,state in states.items() for name,value in state.items()}
    with (root/"initial-states.npz").open("xb") as f:np.savez_compressed(f,**arrays)
    meta["stateArtifactSha256"]=sha(root/"initial-states.npz")
    save_json(root/"initialization.json",meta)
    return meta

def load_initial_model(root,arm,init):
    root=Path(root)
    if init.get("format")!="ambient-v3-frozen-initialization-1" or init.get("seed")!=PLAN["seed"]:
        raise ValueError("INITIALIZATION_BINDING")
    if sha(root/"initial-states.npz")!=init.get("stateArtifactSha256"):
        raise ValueError("INITIALIZATION_ARTIFACT_BINDING")
    model=AmbientNet(arm);expected=model.state_dict();prefix=arm+"::"
    with np.load(root/"initial-states.npz",allow_pickle=False) as z:
        names={n[len(prefix):] for n in z.files if n.startswith(prefix)}
        if names!=set(expected):raise ValueError("INITIALIZATION_KEYS")
        state={}
        for name,ref in expected.items():
            a=z[prefix+name]
            if a.shape!=tuple(ref.shape) or a.dtype!=ref.numpy().dtype or not np.isfinite(a).all():
                raise ValueError("INITIALIZATION_TENSOR")
            state[name]=torch.from_numpy(a.copy())
    model.load_state_dict(state,strict=True)
    loaded=model.state_dict()
    if state_sha(loaded)!=init["arms"][arm]["full"] or state_sha(loaded,init["sharedParameterNames"])!=init["arms"][arm]["shared"]:
        raise ValueError("INITIALIZATION_BINDING")
    return model

def verify_initialization(bundle,out):
    torch.set_num_threads(2)
    _,manifest,_,init=load_bundle(bundle);states={}
    # Deliberately different constructor seed: loaded values, not RNG recreation,
    # define the experiment's initial state.
    for arm in PLAN["arms"]:
        torch.manual_seed(PLAN["seed"]+1000)
        states[arm]=load_initial_model(bundle,arm,init).state_dict()
    actual=initialization(states)
    if actual["arms"]!=init["arms"]:raise ValueError("INITIALIZATION_BINDING")
    report={"status":"PASS_FROZEN_INITIALIZATION","manifestSha256":sha(Path(bundle)/"manifest.json"),
      "initialArtifactSha256":init["stateArtifactSha256"],"arms":actual["arms"],
      "python":platform.python_version(),"torch":torch.__version__,"numpy":np.__version__,
      "optimizerUpdates":0,"modelForward":False,"cudaInitialized":torch.cuda.is_initialized(),
      "source":{n:sha(HERE/n) for n in ("train_small_v3.py","model_v3.py","small_plan.json")}}
    save_json(out,report);return report

def batch_table():
    r=np.random.default_rng(PLAN["samplerSeed"]);rows=[]
    for _ in range(PLAN["updates"]):
        positions=2*np.arange(4)+r.integers(0,2,4)
        rows.append([int(pos)*4+variant for pos in positions for variant in range(4)])
    return np.array(rows,np.int64)

def read_selection():
    raw=(HERE/"RESULT.selection.json").read_bytes()
    if hashlib.sha256(raw).hexdigest()!=PLAN["selectionSha256"]:raise ValueError("SELECTION_BINDING")
    selection=json.loads(raw)
    if selection["status"]!="READY_FOR_TRAIN_SMALL_REVIEW" or selection["contractSha256"]!=CONTRACT_SHA:
        raise ValueError("SELECTION_NOT_READY")
    if [r["group"] for r in selection["selection"]]!=PLAN["groups"]:raise ValueError("SELECTION_ORDER")
    return selection

def prepare(out):
    torch.set_num_threads(2)
    read_selection()
    if PLAN["contractSha256"]!=CONTRACT_SHA:raise ValueError("CONTRACT_BINDING")
    root=Path(out);root.mkdir(parents=True,exist_ok=False)
    items=[];episodes=[]
    for gid in PLAN["groups"]:
        for data,meta in group("train",gid):items.append(data);episodes.append(meta)
    data={k:np.stack([x[k] for x in items]) for k in items[0]}
    with (root/"train-small.npz").open("xb") as f:np.savez_compressed(f,**data)
    with (root/"batches.npy").open("xb") as f:np.save(f,batch_table(),allow_pickle=False)
    export_initialization(root)
    manifest={"format":"ambient-v3-train-small","split":"train","completeSplit":False,
      "purpose":PLAN["purpose"],"contractSha256":CONTRACT_SHA,"smallPlanSha256":PLAN_SHA,
      "selectionSha256":PLAN["selectionSha256"],"groups":PLAN["groups"],"episodes":episodes,
      "dataSha256":sha(root/"train-small.npz"),"batchSha256":sha(root/"batches.npy"),
      "initializationSha256":sha(root/"initialization.json"),
      "dataSource":{n:sha(HERE/n) for n in DATA_SOURCE},"modelSource":{n:sha(HERE/n) for n in MODEL_SOURCE},
      "optimizerUpdates":0,"heldoutOpened":False}
    save_json(root/"manifest.json",manifest)
    # Verify assembly now, before any device reservation.
    load_bundle(root)
    return {"status":"PREPARED_TRAIN_ONLY","scenes":len(items),"dataSha256":manifest["dataSha256"],
            "batchSha256":manifest["batchSha256"],"manifestSha256":sha(root/"manifest.json"),"optimizerUpdates":0}

def load_bundle(root):
    root=Path(root);m=json.loads((root/"manifest.json").read_text(encoding="utf8"))
    if m.get("format")!="ambient-v3-train-small" or m.get("split")!="train" or m.get("completeSplit") is not False:
        raise ValueError("TRAIN_SMALL_BINDING")
    if m.get("contractSha256")!=CONTRACT_SHA or m.get("smallPlanSha256")!=PLAN_SHA or m.get("selectionSha256")!=PLAN["selectionSha256"]:
        raise ValueError("PLAN_BINDING")
    if m.get("groups")!=PLAN["groups"]:raise ValueError("GROUPS_BINDING")
    for key,name in (("dataSha256","train-small.npz"),("batchSha256","batches.npy"),("initializationSha256","initialization.json")):
        if m.get(key)!=sha(root/name):raise ValueError("ARTIFACT_BINDING")
    for section,names in (("dataSource",DATA_SOURCE),("modelSource",MODEL_SOURCE)):
        if m.get(section)!={n:sha(HERE/n) for n in names}:raise ValueError("SOURCE_BINDING")
    with np.load(root/"train-small.npz",allow_pickle=False) as z:data={k:torch.from_numpy(z[k]) for k in z.files}
    expected=len(PLAN["groups"])*4
    if len(m["episodes"])!=expected or any(len(v)!=expected for v in data.values()):raise ValueError("ROWS_BINDING")
    for i,meta in enumerate(m["episodes"]):
        gid=PLAN["groups"][i//4]
        if meta["group"]!=gid or meta["split"]!="train" or type(meta["seed"]) is not int or meta["seed"]!=SPLITS["train"][0]+gid:
            raise ValueError("EPISODE_SOURCE")
        if meta["target"]!=gid%4 or meta["targetPresent"]!=(i%4>=2) or meta["queryOn"]!=bool(i%2):
            raise ValueError("VARIANT_ORDER")
    table=np.load(root/"batches.npy",allow_pickle=False)
    if table.dtype!=np.int64 or not np.array_equal(table,batch_table()):raise ValueError("BATCH_BINDING")
    init=json.loads((root/"initialization.json").read_text(encoding="utf8"))
    if init.get("format")!="ambient-v3-frozen-initialization-1" or init.get("seed")!=PLAN["seed"]:raise ValueError("INITIALIZATION_BINDING")
    if sha(root/"initial-states.npz")!=init.get("stateArtifactSha256"):raise ValueError("INITIALIZATION_ARTIFACT_BINDING")
    return data,m,table,init

@torch.no_grad()
def measure(model,data,episodes,device):
    model.eval();batch={k:v.to(device) for k,v in data.items()}
    out,_=model(batch);loss,parts,counts=objective(out,batch,model.arm)
    arrays={k:v.cpu().numpy() for k,v in out.items()}
    result={"objective":float(loss),"parts":{k:float(v) for k,v in parts.items()},"counts":counts,
      "trainDiagnostic":score(arrays,{k:v.numpy() for k,v in data.items()},episodes)}
    return result,arrays

def fit(bundle,arm,out):
    if arm not in PLAN["arms"]:raise ValueError("ARM")
    if not torch.cuda.is_available() or "RTX PRO 4000" not in torch.cuda.get_device_name(0):
        raise RuntimeError("EDGE_RTX_PRO_4000_REQUIRED_NO_CPU_FIT")
    data,manifest,table,init=load_bundle(bundle)
    root=Path(out);root.mkdir(parents=True,exist_ok=False)
    torch.set_num_threads(2);torch.manual_seed(PLAN["seed"]);torch.cuda.manual_seed_all(PLAN["seed"])
    torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
    model=load_initial_model(bundle,arm,init)
    model.to("cuda");opt=torch.optim.AdamW(model.parameters(),lr=PLAN["learningRate"],weight_decay=PLAN["weightDecay"])
    freeze={"arm":arm,"seed":PLAN["seed"],"updates":PLAN["updates"],"smallPlanSha256":PLAN_SHA,
      "manifestSha256":sha(Path(bundle)/"manifest.json"),"initialState":init["arms"][arm],
      "initialArtifactSha256":init["stateArtifactSha256"],"batchSha256":manifest["batchSha256"],
      "source":{p.name:sha(p) for p in sorted(HERE.glob("*.py"))},
      "environment":{"python":platform.python_version(),"torch":torch.__version__,"numpy":np.__version__,
                     "gpu":torch.cuda.get_device_name(0),"tf32":False},
      "purpose":PLAN["purpose"],"heldoutOpened":False}
    save_json(root/"freeze.json",freeze)
    t=time.perf_counter();torch.cuda.reset_peak_memory_stats();curves=[];evaluations=[]
    value,reference=measure(model,data,manifest["episodes"],"cuda");evaluations.append({"step":0,**value})
    for step,index in enumerate(table,1):
        model.train();b={k:v[index].to("cuda") for k,v in data.items()}
        opt.zero_grad(set_to_none=True);o,_=model(b);loss,parts,counts=objective(o,b,arm)
        if not torch.isfinite(loss):raise RuntimeError("NONFINITE_LOSS")
        loss.backward();norm=torch.nn.utils.clip_grad_norm_(model.parameters(),PLAN["gradientClip"])
        if not torch.isfinite(norm):raise RuntimeError("NONFINITE_GRADIENT")
        opt.step()
        if step==1 or step%10==0:
            row={"step":step,"loss":float(loss.detach()),"gradientNorm":float(norm),
              "parts":{k:float(v.detach()) for k,v in parts.items()},"seconds":time.perf_counter()-t}
            curves.append(row);print(json.dumps(row),flush=True)
        if step in PLAN["evaluateAt"]:
            value,reference=measure(model,data,manifest["episodes"],"cuda")
            evaluations.append({"step":step,**value})
    state={k:v.detach().cpu() for k,v in model.state_dict().items()}
    package={"format":"ambient-attention-train-small-v3","purpose":PLAN["purpose"],"smallPlanSha256":PLAN_SHA,
      "arm":arm,"seed":PLAN["seed"],"state":state,"acceptedForActivation":False}
    torch.save(package,root/"train-small-model.pt")
    loaded=torch.load(root/"train-small-model.pt",map_location="cpu",weights_only=True)
    exact=all(torch.equal(v,loaded["state"][k]) for k,v in state.items())
    cpu=AmbientNet(arm);cpu.load_state_dict(loaded["state"])
    _,actual=measure(cpu,data,manifest["episodes"],"cpu")
    errors={k:float(np.max(np.abs(reference[k]-actual[k]))) for k in reference}
    parity=exact and all(v<=PLAN["parityAtol"] for v in errors.values())
    result={"status":"COMPLETE_TRAIN_SMALL" if parity else "COMPLETE_TRAIN_SMALL_PARITY_FAIL",
      "purpose":PLAN["purpose"],"arm":arm,"optimizerUpdates":len(table),"smallPlanSha256":PLAN_SHA,
      "manifestSha256":freeze["manifestSha256"],"batchSha256":freeze["batchSha256"],
      "modelSha256":sha(root/"train-small-model.pt"),"reloadExact":exact,"coldCpuMaxAbs":errors,
      "curves":curves,"evaluations":evaluations,"seconds":time.perf_counter()-t,
      "peakAllocatedBytes":torch.cuda.max_memory_allocated(),"formalBudgetChanged":False,
      "heldoutOpened":False,"activation":False,"source":freeze["source"]}
    save_json(root/"result.json",result)
    print(json.dumps({"status":result["status"],"updates":len(table),"parity":parity,"seconds":result["seconds"]}),flush=True)
    if not parity:raise RuntimeError("COLD_PARITY_FAILURE_NO_RETRY")

if __name__=="__main__":
    p=argparse.ArgumentParser();sub=p.add_subparsers(dest="mode",required=True)
    a=sub.add_parser("prepare");a.add_argument("--out",required=True)
    f=sub.add_parser("fit");f.add_argument("--bundle",required=True);f.add_argument("--arm",choices=ARMS,required=True);f.add_argument("--out",required=True)
    v=sub.add_parser("verify-init");v.add_argument("--bundle",required=True);v.add_argument("--out",required=True)
    args=p.parse_args()
    if args.mode=="verify-init":print(json.dumps(verify_initialization(args.bundle,args.out)))
    elif args.mode=="prepare":print(json.dumps(prepare(args.out)))
    else:fit(args.bundle,args.arm,args.out)
