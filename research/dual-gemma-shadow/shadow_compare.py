"""Compare every signed full step, within arm and against independently restarted original runs."""
from math import sqrt
from pathlib import Path

import torch

from shadow_contract import canonical, check, load_contract, put, read, sha
from shadow_measure import fingerprint


def tensor_difference(a,b):
    check(a.shape==b.shape and a.dtype==b.dtype, "shape/dtype changed")
    x=a.detach().contiguous().reshape(-1)
    y=b.detach().contiguous().reshape(-1)
    exact=torch.equal(x.view(torch.uint8),y.view(torch.uint8))
    na=int(torch.count_nonzero(x))
    nb=na if exact else int(torch.count_nonzero(y))
    if exact:
        check(torch.isfinite(x).all().item(),"nonfinite value in identical state")
        return {"bitwise":True,"elements":x.numel(),"base_nonzero":na,"other_nonzero":nb,"unequal_elements":0,
                "max_abs":0.0,"relative_l2":0.0 if na else None,"cosine":1.0 if na else None}
    squares=[0.0,0.0,0.0,0.0]
    unequal=0
    maximum=0.0
    for i in range(0,x.numel(),262144):
        u=x[i:i+262144].double()
        v=y[i:i+262144].double()
        check(torch.isfinite(u).all().item() and torch.isfinite(v).all().item(), "nonfinite actual arithmetic")
        diff=v-u
        unequal+=int(torch.count_nonzero(diff))
        maximum=max(maximum,float(diff.abs().max()))
        for j,term in enumerate((u@u,v@v,diff@diff,u@v)):
            squares[j]+=float(term)
    aa,bb,dd,ab=squares
    return {"bitwise":False,"elements":x.numel(),"base_nonzero":na,"other_nonzero":nb,"unequal_elements":unequal,
            "max_abs":maximum,"relative_l2":sqrt(dd/aa) if aa else None,
            "cosine":ab/sqrt(aa*bb) if aa and bb else None}


def flatten(value,prefix=""):
    if isinstance(value,dict):
        return {n:x for k,v in value.items() for n,x in flatten(v,prefix+"/"+str(k)).items()}
    if isinstance(value,list):
        return {n:x for i,v in enumerate(value) for n,x in flatten(v,prefix+"/"+str(i)).items()}
    return {prefix:float(value)}


def envelope(path,expected,cfg,contract_sha):
    check(sha(path)==expected,"unexpected run return SHA")
    r=read(path)
    check(r["status"]=="COMPLETE" and r["run"]==cfg["run"] and r["key"] in cfg["matrix"]
          and r["contract_sha256"]==contract_sha and r["harness_sha256"]==canonical(cfg["harness"]),
          "wrong run or matrix")
    k=r["key"]
    source=cfg["reference"] if k["variant"]=="original" else cfg["candidate"]
    check(r["source_commit"]==source["commit"] and r["source_tree"]==source["tree"]
          and r["source_manifest_sha256"]==canonical(source["files"]), "returned source identity differs")
    check(r["environment"]["device_type"]==("cpu" if cfg["cpu_fixture"] else "cuda"),"wrong processing device")
    if "expected_boards" in cfg:
        from uuid import UUID
        observed=str(r["environment"]["uuid"]).lower().removeprefix("gpu-")
        expected_uuid=cfg["expected_boards"][k["arm"]].lower().removeprefix("gpu-")
        check(UUID(observed)==UUID(expected_uuid),"returned physical board differs from the signed arm")
    base=path.parent/"training"
    t=r["training"]
    check(sha(base/"complete.json")==t["complete"] and sha(base/"device-summary.json")==t["device_summary"],
          "missing or changed production receipt")
    complete=read(base/"complete.json")
    check(complete["binding"]["plan_sha256"]==cfg["inputs"]["plan"] and complete["binding"]["arm"]==k["arm"]
          and complete["binding"]["run"]==cfg["run"],"wrong normal training identity")
    check(sha(base/"model.pt")==sha(base/complete["last_checkpoint"])==complete["last_checkpoint_sha256"]==t["checkpoint"],
          "checkpoint is missing or not the ordinary return")
    planned=list(range(cfg["initial"][k["arm"]].get("step",0)+1,cfg["stop_after"]+1))
    check([s["step"] for s in r["steps"]]==planned and complete["actual_updates"]==len(planned),
          "lost or repeated macro-update")
    names=set(complete["trainable"])
    for s in r["steps"]:
        number=s["step"]
        normal=base/"steps"/f"{number:06d}.json"
        check(sha(normal)==t["steps"][str(number)],"changed ordinary step")
        original=read(normal)
        batch=cfg["schedule"][number-1]
        local=number<=cfg["local_steps"]
        check(s["signed_batch"]==batch and s["batch_sha256"]==canonical(batch)
              and s["stage"]==original["stage"]==("local" if local else "behavior")
              and s["proof_enabled"]==(number in (1,2,cfg["local_steps"]+1))
              and [i["pair"] for i in original["pairs"]]==batch["pairs"]
              and [i["anchor"] for i in original["anchors"]]==batch["anchors"]
              and s["output_hashes"]==[i["logits_sha256"] for i in original["pairs"]+original["anchors"]],
              "wrong scientific step or physical logit attribution")
        choice=next(v for v in cfg["variants"] if v["id"]==k["variant"])
        consumed=s["operator_calls"]
        if choice["route"]!="stock":
            check(consumed.get("route.forwards",0)>0 and consumed.get("route.active_expert_groups",0)>0,
                  "missing actual per-step candidate routing")
            if choice["route"]=="batched-exact":
                check(consumed.get("route.batched_forwards",0)==consumed["route.forwards"]
                      and consumed.get("route.backward_calls",0)>0 and consumed.get("route.weight_reloads",0)>0
                      and consumed.get("route.duplicate_fallbacks")==0 and consumed.get("route.empty_routes")==0,
                      "registered step did not execute the batched path throughout")
            if choice["route"]=="stable-reload":
                check(consumed.get("route.weight_reloads",0)>0, "candidate did not reload weights")
        if choice["qdq"]:
            check(consumed.get("qdq.nonempty_dispatches",0)>0, "fused candidate did not run")
        check(s["loss"]["pair"]==[i["loss"] for i in original["pairs"]] and
              s["loss"]["anchor_kl"]==[i["kl"] for i in original["anchors"]] and s["loss"]["terms"]==original["terms"],
              "original losses differ")
        check(s["actual_pairs"]==6 and s["actual_anchors"]==4 and s["wall_ns"]>0
              and s["scope"]==("whole_update" if k["mode"]=="timing" else "observed_update")
              and s["synchronized_cuda"]==(r["environment"]["device_type"]=="cuda"), "invalid wall/role")
        for n in names:
            for cat in ("adapter","master","adam/step","adam/exp_avg","adam/exp_avg_sq"):
                check(cat+"/"+n in s["post"]["tensors"], "missing trained state "+cat+"/"+n)
    return path.parent,r


def numeric(run, item, step=None):
    parent,data=run
    m=data["initial_file"] if step is None else data["steps"][step]["numeric_file"]
    expected_name="initial.pt" if step is None else f"step-{data['steps'][step]['step']:06d}.pt"
    check(m["file"]==expected_name and sha(parent/expected_name)==m["sha256"],"unbound tensor archive")
    tensors=torch.load(parent/expected_name,map_location="cpu",weights_only=True)
    state=data["initial"]["tensors"] if step is None else data["steps"][step]["post"]["tensors"]
    for n,x in state.items():
        check(n in tensors and list(tensors[n].shape)==x["shape"] and str(tensors[n].dtype)==x["dtype"]
              and fingerprint(tensors[n])==x["sha256"],"actual state differs: "+n)
    expected=set(state)
    if step is not None:
        row=data["steps"][step]
        for n in (k.partition("/")[2] for k in state if k.startswith("master/")):
            for tag in ("gradient/pre_clip/","gradient/to_adam/"):
                expected.add(tag+n)
                check(tensors.get(tag+n) is not None and tensors[tag+n].dtype==torch.float32
                      and tensors[tag+n].shape==tensors["master/"+n].shape, "missing actual gradient: "+n)
        for i,pid in enumerate(row["signed_batch"]["pairs"]):
            keys=[f"logits/pair/{pid}/{j}" for j in range(2)]
            expected.update(keys)
            check(fingerprint(torch.stack([tensors[k] for k in keys]))==row["output_hashes"][i],"wrong pair logits")
        for i,key in enumerate(row["signed_batch"]["anchors"]):
            name="logits/anchor/"+key
            expected.add(name)
            check(fingerprint(tensors[name])==row["output_hashes"][6+i],"wrong anchor logits")
    check(set(tensors)==expected,"extra or missing actual tensors in "+item)
    return tensors


def paired(a,b):
    x,y=a[1],b[1]
    check(x["initial"]==y["initial"],"initial RNG, optimizer, adapter or FP32 masters differ")
    from shadow_reuse import same_environment
    check(same_environment(x,y) and x["runtime"]==y["runtime"]
          and x["process"]["host"]==y["process"]["host"],"board, software, threading or effective runtime differs")
    for u,v in zip(x["steps"],y["steps"],strict=True):
        check(all(u[k]==v[k] for k in ("step","stage","signed_batch","bound_cache","physical_cases","proof_enabled")),
              "batch or physical inputs differ")


def differential(a,b):
    paired(a,b)
    out=[]
    for i,(u,v) in enumerate(zip(a[1]["steps"],b[1]["steps"],strict=True)):
        x=numeric(a,"baseline",i)
        y=numeric(b,"compared",i)
        check(set(x)==set(y),"different observed tensor membership")
        block={n:tensor_difference(x[n],y[n]) for n in x}
        del x,y
        left=flatten(u["loss"])
        right=flatten(v["loss"])
        check(set(left)==set(right),"loss component coverage differs")
        losses={k:{"original":z,"compared":right[k],"abs_diff":abs(right[k]-z)} for k,z in left.items()}
        out.append({"step":u["step"],"stage":u["stage"],"tensors":block,"losses":losses,
                    "tensors_bitwise":sum(r["bitwise"] for r in block.values()),"tensor_count":len(block),
                    "all_bits_and_loss_values_equal":all(r["bitwise"] for r in block.values()) and left==right})
    return out


def wire_comparisons(runs,arm,names):
    from receiver_proofs import collect, comparison
    base=runs[arm,"original","numeric",1]
    result=[]
    for i,row in enumerate(base[1]["steps"]):
        if not row["proof_enabled"]:
            continue
        n=row["step"]
        def data(r):
            p,rc=r
            dig=rc["training"]["proofs"][str(n)]
            step=read(p/"training/steps"/f"{n:06d}.json")
            return collect(p/"training/proofs"/f"{n:06d}.pt",dig,n,step),dig
        orig,digest=data(base)
        repeat,other=data(runs[arm,"original","numeric",2])
        record={"step":n,"stage":row["stage"],"original_proof_sha256":digest,"repeat_proof_sha256":other,
                "original_repeat":comparison(orig,repeat),"candidate_vs_original":{},"timing_vs_observed":{}}
        for variant in names:
            trials=(1,2) if variant=="original" else (1,)
            tt=[]
            for trial in trials:
                if variant=="original":
                    x,d=(orig,digest) if trial==1 else (repeat,other)
                else:
                    x,d=data(runs[arm,variant,"numeric",trial])
                    record["candidate_vs_original"][variant]={"proof_sha256":d,**comparison(orig,x)}
                t,td=data(runs[arm,variant,"timing",trial])
                z=comparison(x,t)
                tt.append({"trial":trial,"numeric_proof_sha256":d,"timing_proof_sha256":td,
                           "types":z["types"],"total":z["total"],"all_bitwise":z["all_bitwise"]})
            record["timing_vs_observed"][variant]=tt
        result.append(record)
    return result


def compare(args):
    cfg=load_contract(args.contract,args.contract_sha256)
    torch.set_num_threads(1 if cfg["threads"]=="inherit" else cfg["threads"])
    all_names=[v["id"] for v in cfg["variants"]]
    arms=[args.only_arm] if args.only_arm else cfg["arms"]
    names=(["original",*args.only_variant] if args.only_variant else all_names)
    check(len(set(names))==len(names) and set(names)<=set(all_names),"unknown or repeated partial variant")
    selected=[k for k in cfg["matrix"] if k["arm"] in arms and k["variant"] in names]
    from shadow_reuse import PreviousReturns
    previous=PreviousReturns(cfg,args)
    runs={}
    origins={}
    procs=set()
    for path,digest in args.receipt:
        path=Path(path)
        active,source_sha=previous.source(path,digest,cfg,args.contract_sha256)
        obj=envelope(path,digest,active,source_sha)
        if active is not cfg:
            previous.bind(path,digest,obj[1])
        data=obj[1]
        k=data["key"]
        key=(k["arm"],k["variant"],k["mode"],k["trial"])
        proc=tuple(data["process"][f] for f in ("host","pid","start_unix_ns"))
        check(k in selected and key not in runs and proc not in procs,"extra or reused run or process identity")
        procs.add(proc)
        origins["/".join(map(str,key))]={"complete_sha256":digest,"contract_sha256":source_sha}
        runs[key]=obj
    check(len(runs)==len(selected),"missing registered original repeats or candidate runs")
    performance={}
    arithmetic={}
    boards={}
    sources={}
    for arm in arms:
        perf=performance[arm]={}
        result=arithmetic[arm]={}
        base=runs[arm,"original","numeric",1]
        numeric(base,"initial")
        boards[arm]=base[1]["environment"]
        result["original_repeat"]=differential(base,runs[arm,"original","numeric",2])
        result["candidate_vs_original"]={}
        result["timing_vs_observed"]={}
        sources[arm]={}
        result["source_wire_gradients"]=wire_comparisons(runs,arm,names)
        for variant in names:
            perf[variant]=[]
            sources[arm][variant]={}
            proof=result["timing_vs_observed"][variant]=[]
            if variant!="original":
                result["candidate_vs_original"][variant]=differential(base,runs[arm,variant,"numeric",1])
            for trial in (range(1,3) if variant=="original" else (1,)):
                n=runs[arm,variant,"numeric",trial]
                t=runs[arm,variant,"timing",trial]
                numeric(n,"initial")
                paired(base,t)
                paired(n,t)
                for mode,r in (("numeric",n),("timing",t)):
                    sources[arm][variant][f"{mode}-{trial}"]=sha(r[0]/"complete.json")
                for u,v in zip(n[1]["steps"],t[1]["steps"],strict=True):
                    proof.append({"step":u["step"],"trial":trial,"post_identical":u["post"]==v["post"],
                                  "logits_identical":u["output_hashes"]==v["output_hashes"],
                                  "loss_values_identical":u["loss"]==v["loss"]})
                    perf[variant].append(dict(trial=trial,**{k:v[k] for k in
                         ("step","stage","proof_enabled","scope","synchronized_cuda","wall_ns","actual_pairs",
                          "actual_anchors","cuda_peak_allocated_bytes","cuda_peak_reserved_bytes","batch_sha256","operator_calls")}))
    put(args.out,{"schema":cfg["schema"]+".compare","status":"RETURNED","scientific_acceptance":"NOT_ASSESSED",
        "matrix_scope":"FULL" if len(selected)==len(cfg["matrix"]) else "PARTIAL",
        "registered_processes":len(cfg["matrix"]),"returned_processes":len(runs),
        "run":cfg["run"],"contract_sha256":args.contract_sha256,"plan_sha256":cfg["inputs"]["plan"],
        "index_sha256":cfg["inputs"]["index"],"checkout":{"original":cfg["reference"]["commit"],"candidate":cfg["candidate"]["commit"]},
        "overlays":cfg["overlays"],"sources":sources,"receipt_contracts":origins,
        "previous_contract":previous.report(),"boards":boards,"performance":performance,"arithmetic":arithmetic})
    print("SHADOW_COMPARED",sha(args.out),flush=True)
