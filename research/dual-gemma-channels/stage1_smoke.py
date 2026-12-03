"""Run both registered receivers on one resident device, then reopen in a fresh process."""
import argparse
from argparse import Namespace
import json
from pathlib import Path
from time import perf_counter

import torch

import bridge_campaign as job
from bridge_fit import load_adapter, smoke_panel
from campaign_model import build_arm, forward
from campaign_plan import read
from packed_pilot import runtime, memory
from pilot_inputs import file_sha, require
from pilot_worker import same, tensor_sha
from shared_receiver import TextView


def cache_arguments(args, plan):
    require((args.index is None) == (args.index_sha256 is None), "supply the cache index and its digest together")
    if job.receiver_math(plan):
        require(args.index is not None, "the corrected receiver needs the signed native source and donor cache")


def prepare_legacy_cache(args, plan, phase):
    entries=[]
    for split in ("fit","calibration"):
        for role in ("source","receiver"):
            p,h = phase(split+"-"+role,"cache",role=role,split=split,data=args.train,resume_cache=False)
            entries.append((split+"/"+role,p/"complete.json",h))
    bound=args.out/"bound"
    bound.mkdir()
    br=job.bind(Namespace(out=bound,entry=entries,plan_sha256=args.plan_sha256),plan)
    job.write(bound/"complete.json",br)
    idx=bound/"cache-index.json"
    return idx, file_sha(idx)


def measure_zero_gate(args, plan, net, device, idx, ih, identity):
    c=job.indexed(idx,ih,plan,args.plan_sha256,"fit")
    job.check_cache_runtime(c,identity)
    case=c.pair(plan["batches"][0]["pairs"][0])
    view=TextView(net)
    torch.manual_seed(plan["seed"])
    adapter=build_arm("B",view,device).eval()
    originals=[]
    with torch.no_grad():
        for m in (0,1):
            ids=case["ids"].to(device)
            wire=case["wires"][m:m+1].to(device)
            stock,_,_=forward("B",adapter,view,ids,case["boundary"],None,"off",observe=True)
            opened,_,where=forward("B",adapter,view,ids,case["boundary"],wire,"matched",observe=True)
            originals.append({"event":case["events"][m],"stock":stock.cpu(),"zero_gate":opened.cpu(),
                              "physical":where,"equal":same(stock,opened)})
    torch.save(originals,args.out/"zero-gate.pt")
    zero={"file_sha256":file_sha(args.out/"zero-gate.pt"),"members_equal":[r["equal"] for r in originals],
          "vocabulary":[r["stock"].numel() for r in originals]}
    require(all(zero["members_equal"]) and zero["vocabulary"]==[262144,262144],"joint zero gate changed the native path")
    return zero


def run(args,plan,net,proc,device,env):
    def phase(name,action, **options):
        d = args.out/name
        d.mkdir()
        call = Namespace(**(vars(args)|options|{"out":d,"action":action}))
        evidence = dict(env)
        receipt = job.execute_loaded(call,plan,net,proc,device,evidence)
        if action!="train":
            job.write(d/"complete.json",receipt)
        return d,file_sha(d/"complete.json")

    if args.index is None:
        idx, ih = prepare_legacy_cache(args, plan, phase)
    else:
        idx, ih = args.index, args.index_sha256
    with job.receiver_context(args, plan, net, device, env) as identity:
        zero = measure_zero_gate(args, plan, net, device, idx, ih, identity)
    arms={}
    for arm in ("A","B"):
        p,h=phase("train-"+arm,"train",index=idx,index_sha256=ih,arm=arm,resume=None,resume_sha256=None,stop_after=None)
        tr=json.loads((p/"complete.json").read_bytes())
        require(tr["status"]=="TRAINING_COMPLETE" and tr["actual_updates"]==2,"wrong two-step outcome")
        arms[arm]={"complete_sha256":h,"checkpoint_sha256":tr["last_checkpoint_sha256"],
                   "panel_sha256":tr["two_step_panel_sha256"],"peak":tr["memory_after"],
                   "steps":[file_sha(p/"steps"/f"{s:06d}.json") for s in (1,2)]}
    return {"status":"TRAINED","run":args.run,"plan_sha256":args.plan_sha256,"scope":plan["scope"],
            "bound_sha256":ih,"zero_gate":zero,"arms":arms}


def reopen(args,plan,net,device,env):
    require(file_sha(args.prior/"complete.json")==args.prior_sha256,"wrong original two-step receipt")
    old=json.loads((args.prior/"complete.json").read_bytes())
    require(old["status"]=="TRAINED" and old["run"]==args.run and
            old["plan_sha256"]==args.plan_sha256 and old["scope"]==plan["scope"],"different initial run or scope")
    require(set(old["arms"]) == {"A", "B"}, "both original arms are required")
    idx = args.index if args.index is not None else args.prior/"bound"/"cache-index.json"
    if args.index is not None:
        require(args.index_sha256 == old["bound_sha256"], "reopen needs the original cache index")
    c=job.indexed(idx,old["bound_sha256"],plan,args.plan_sha256,"fit")
    cal=job.indexed(idx,old["bound_sha256"],plan,args.plan_sha256,"calibration")
    view=TextView(net)
    results={}
    with job.receiver_context(args, plan, net, device, env) as identity, torch.no_grad():
        job.check_cache_runtime(c, identity)
        job.check_cache_runtime(cal, identity)
        for arm,bound in old["arms"].items():
            d=args.prior/("train-"+arm)
            require(file_sha(d/"complete.json")==bound["complete_sha256"] and
                    file_sha(d/"two-step-panel.pt")==bound["panel_sha256"],"saved training run changed")
            terminal = json.loads((d/"complete.json").read_bytes())
            ck = Namespace(checkpoint=d/"model.pt", checkpoint_sha256=bound["checkpoint_sha256"],
                           arm=arm, plan_sha256=args.plan_sha256)
            point = job.registered_checkpoint(ck, plan, c, cal, identity)
            require(point["state"] == "TRAINING_COMPLETE" and point["run"] == args.run
                    and point["step"] == terminal["actual_updates"] == 2
                    and terminal["two_step_panel_sha256"] == bound["panel_sha256"],
                    "reopened checkpoint or original panel does not belong to this two-step run")
            orig=torch.load(d/"two-step-panel.pt",map_location="cpu",weights_only=True)
            adapter=load_adapter(arm,view,device,d/"model.pt",bound["checkpoint_sha256"],args.plan_sha256)
            live=smoke_panel(arm,adapter,view,c,plan["batches"][1],device)
            require(orig["pair"]==live["pair"] and orig["events"]==live["events"] and
                    orig["targets"]==live["targets"],"different reopened case")
            rows=[]
            for cond in ("off","matched","swapped","zero","unrelated"):
                require(orig[cond]["physical"]==live[cond]["physical"],"different reopened positions or inputs")
                aa=orig[cond]["logits"].reshape(-1,262144)
                bb=live[cond]["logits"].detach().cpu().reshape_as(aa)
                for a,b in zip(aa,bb,strict=True):
                    rows.append({"condition":cond,"old_sha256":tensor_sha(a),"new_sha256":tensor_sha(b),
                                 "byte_equal":same(a,b),"max_abs":float((a.float()-b.float()).abs().max())})
            results[arm]=rows
            require(len(rows)==9,"missing reopened full-vocabulary row")
    return {"status":"MEASURED","exact":all(row["byte_equal"] for rows in results.values() for row in rows),
            "scope":plan["scope"],"prior_sha256":args.prior_sha256,"arms":results}


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("action",choices=("run","reopen"))
    for k in ("plan","model","train","pilot","sender","out"):
        ap.add_argument("--"+k,type=Path,required=True)
    ap.add_argument("--plan-sha256",required=True)
    ap.add_argument("--decoder",type=Path)
    ap.add_argument("--run",required=True)
    ap.add_argument("--cpu-fixture",action="store_true")
    ap.add_argument("--reserve-mib",type=int,default=12288)
    ap.add_argument("--expert-cache-mib",type=int,default=512)
    ap.add_argument("--index",type=Path)
    ap.add_argument("--index-sha256")
    ap.add_argument("--prior",type=Path)
    ap.add_argument("--prior-sha256")
    args=ap.parse_args()
    plan=read(args.plan,args.plan_sha256)
    require(plan["scope"]==("tiny_cpu_fixture" if args.cpu_fixture else "two-step-device-smoke"),"wrong smoke plan")
    cache_arguments(args, plan)
    if args.action=="reopen":
        require(args.prior and args.prior_sha256,"bind the original two-step outcome")
    args.out.mkdir(parents=True,exist_ok=False)
    started=perf_counter()
    env={}
    try:
        with runtime(args,env) as (net,proc,device):
            result=(run(args,plan,net,proc,device,env) if args.action=="run" else reopen(args,plan,net,device,env))
            result.update(runtime=env,at_end=memory(device),wall_seconds=perf_counter()-started)
        job.write(args.out/"complete.json",result)
        print(result["status"],file_sha(args.out/"complete.json"),flush=True)
    except BaseException as exc:
        job.write(args.out/"failed.json",{"status":"INCOMPLETE","error":repr(exc),"plan_sha256":args.plan_sha256})
        raise


if __name__=="__main__":
    main()
