"""Forecast from completed units and sustained per-job wall time on a comparable stack."""
import math
from pathlib import Path

from cloud_common import check, digest, field, positive, read, within
from cloud_stage import sha


def work_count(work,business,root):
    if work["count_path"]=="@bound_donor_panels":
        index=within(root,"result/cache-index.json")
        check(sha(index)==business["cache_index_sha256"],"different bound donor index")
        donors=read(index)["donors"]
        check(set(donors)=={"calibration","dev"} and all(isinstance(v,dict) for v in donors.values()),
              "incomplete or unexpected donor panels")
        return sum(len(v) for v in donors.values())
    return field(business,work["count_path"])


def class_key(task,envkeys,plan):
    # Deterministic equivalence class for comparable work. A calibration fixture
    # and a production run also occupy different store namespaces.
    return digest({"work_class":task["work"]["class"],"environment":envkeys[task["env"]],
                   "scope":plan["scope"],"code":{k:v for k,v in plan["files"].items() if k.endswith(".py")},
                   "model":plan["model"],"rate_contract":plan["rate_contract"]})


def measured_rates(task, root, result):
    work=task["work"]
    wall=result["work_wall_seconds"]
    if not work.get("phase_profile"):
        return {"":wall/result["actual_units"]}
    # The two-update calibration uses one real local step and one real behavior step.
    # The residual includes the cold load, both checkpoints, raw writes and teardown.
    check(work["measure"] and result["actual_units"]==2,"two complete pilot updates required")
    contrib={}
    accounted=0.
    for index,phase in ((1,"local"),(2,"behavior")):
        step=read(root/"result"/"steps"/f"{index:06d}.json")
        cal=read(root/"result"/f"calibration-{index:06d}.json")
        check(step["stage"]==phase and step["step"]==index and positive(step["seconds"]),"bad original optimizer step clock")
        n=len(cal["rows"])
        check(n>0 and positive(cal["elapsed_seconds"]),"empty original calibration")
        contrib["/"+phase]=float(step["seconds"])
        contrib["/cal_pair"]=max(contrib.get("/cal_pair",0),cal["elapsed_seconds"]/n)
        accounted+=step["seconds"]+cal["elapsed_seconds"]
    check(wall>=accounted,"phase clocks overlap or exceed full job")
    contrib["/remainder"]=wall-accounted
    return contrib


def projection(waves, rates, envkeys, plan, elapsed, require_all=False):
    remaining=0.
    conservative=[]
    breakdown=[]
    for index,wave in enumerate(waves):
        spans=[]
        components={}
        for task in wave:
            w=task.get("work")
            if not w or w["measure"]:
                spans.append(float(task["timeout_seconds"]))
                continue
            key=class_key(task,envkeys,plan)
            weights=w.get("phase_profile")
            if weights:
                components[task["id"]]={factor:rates[key+"/"+factor]*count for factor,count in weights.items()
                                       if key+"/"+factor in rates}
                have=len(components[task["id"]])==len(weights)
                seconds=sum(components[task["id"]].values())
            else:
                have=key in rates
                seconds=rates.get(key,0)*w["units"]
            if not have:
                if index==0 or require_all: return {"status":"NEED_MEASUREMENT","missing_class":w["class"]}
                seconds=float(task["timeout_seconds"])
                conservative.append(task["id"])
            spans.append(seconds)
        remaining+=max(spans)
        breakdown.append({"tasks":[t["id"] for t in wave],"task_seconds":spans,"wall_seconds":max(spans),
                          "training_components_seconds":components})
    budget=plan["budget"]
    total=elapsed+remaining+budget["return_reserve_seconds"]
    price=budget.get("instance_hourly_price")
    status="WITHIN_LIMIT"
    cost=None
    if not positive(price) or not positive(budget.get("max_cost")) or not budget.get("currency"):
        status="NEED_QUOTE_OR_CAP"
    else:
        cost=total/3600*price
        if total>budget["max_wall_seconds"] or cost>budget["max_cost"]:
            status="EXCEEDS_LIMIT"
    return {"status":status,"elapsed_seconds":elapsed,"remaining_work_seconds":remaining,
            "reserve_seconds":budget["return_reserve_seconds"],"estimated_total_seconds":total,"future_time_caps":conservative,
            "currency":budget.get("currency"),"instance_hourly_price":price,"estimated_compute_cost":cost,"waves":breakdown}


def prior_rates(imports, plan):
    """Bind each accepted unit to the source launch's returns; never use a spreadsheet rate."""
    rates={}
    origins=[]
    for job_arg,expected in imports or []:
        root=Path(job_arg)
        check(sha(root/"return.json")==expected,"wrong original rate return")
        sealed=read(root/"return.json")
        def bound(name):
            path=within(root,name)
            check(sha(path)==sealed["files"][name]["sha256"],"altered rate evidence "+name)
            return read(path)
        old=bound("signed-plan.json")
        intent=bound("intent.json")
        check(sha(root/"signed-plan.json")==intent["plan_sha256"]==sealed["plan_sha256"],"rate plan mismatch")
        check(all(old[k]==plan[k] for k in ("schema","scope","topology","stack_id","model","rate_contract")),
              "rate was measured on a different scope, topology, stack or workload")
        term=bound("terminal.json")
        signed={t["id"]:t for w in old["waves"] for t in w}
        for rec in term.get("rate_observations",[]):
            name=rec["task"]; t=signed[name]; work=t["work"]
            prefix="tasks/"+name+"/"
            result=bound(prefix+"operator.json")
            dispatch=bound(prefix+"dispatch.json")
            guard=bound(prefix+"program-guard.json")
            business=bound(prefix+t["receipt"])
            if work["count_path"]=="@bound_donor_panels": bound(prefix+"result/cache-index.json")
            count=work_count(work,business,root/prefix)
            check(result["status"]=="COMPLETE" and guard["settled"] is True and guard["status"]=="EXIT"
                  and guard["exit_code"]==0 and work["measure"] and type(count) is int and count>0
                  and count==result["actual_units"]==rec["actual_units"]==work["units"],"rate producer incomplete")
            check(sha(root/prefix/t["receipt"])==result["receipt_sha256"],"rate business receipt mismatch")
            if plan["scope"]=="physical" and t["device"]!="cpu":
                probe=bound(prefix+"gpu.json")
                check(probe["uuid"].lower().removeprefix("gpu-")==dispatch["assigned_uuid"].lower().removeprefix("gpu-")
                      and probe["sm"]==[12,0] and probe["status"]=="COMPLETE","rate hardware mismatch")
            key=class_key(t,{t["env"]:dispatch["environment_key"]},old)
            check(key==rec["key"] and result["work_wall_seconds"]==rec["wall_seconds"]
                  and positive(rec["wall_seconds"]),"unmatched work clock")
            if work.get("phase_profile"):
                for i in (1,2):
                    bound(prefix+f"result/steps/{i:06d}.json")
                    bound(prefix+f"result/calibration-{i:06d}.json")
            for suffix,observed in measured_rates(t,root/prefix,result).items():
                rates[key+suffix]=max(rates.get(key+suffix,0),observed)
            origins.append({"return_sha256":expected,"run":intent["run"],"task":name,"work_class":work["class"],
                            "key":key,"env":t["env"],"environment_key":dispatch["environment_key"],"units":count,"wall_seconds":result["work_wall_seconds"],
                            "logical_return_bytes":sum(m["bytes"] for p,m in sealed["files"].items() if p.startswith(prefix))})
    return rates,origins



def offline_budget(plan, imports, setup):
    check(math.isfinite(setup) and setup>=0,"setup allowance must be nonnegative")
    rates,origins=prior_rates(imports,plan)
    names={t["env"] for wave in plan["waves"] for t in wave if t.get("work") and not t["work"]["measure"]}
    envkeys={}
    for name in names:
        observed={r["environment_key"] for r in origins if r["env"]==name}
        if len(observed)!=1:
            return {"status":"NEED_MEASUREMENT","environment":name,"available_stacks":len(observed)}
        envkeys[name]=observed.pop()
    report=projection(plan["waves"],rates,envkeys,plan,setup,require_all=True)
    report.update(rate_sources=origins,setup_allowance_seconds=setup,
                  admission_scope="offline forecast; physical process will recheck the installed software and hardware")
    return report
