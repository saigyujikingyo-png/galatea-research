"""Generate and hash the concrete dual-Gemma task graph from the delivered input files."""
import argparse
from pathlib import Path

from cloud_common import check, publish, read, within
from cloud_operator import OPERATOR_FILES, SCHEMA, build_plan
from cloud_stage import MODEL, REVISION, sha


TRAIN="inputs/train-raw.zip"
DEV="inputs/dev-raw.zip"
PILOT="inputs/pilot-01.json"
FOLDS="inputs/train-split-01.json"
SENDER="inputs/sender-update.pt"
DECODER="tools/reference_decoder.py"
REGISTRY="channels/pilot_inputs.py"
BUSINESS="channels/bridge_campaign.py"
REQUIREMENTS="operator/requirements-packed.txt"
NATIVE_REQUIREMENTS="operator/requirements-native.txt"
HF_WHEEL="operator/transformers-5.22.2-py3-none-any.whl"


def returned(task,member="complete.json"):
    return "{out}/tasks/"+task+"/result/"+member


def signature(task,member="complete.json"):
    return "{sha:"+task+":result/"+member+"}"


def work(label,n,path,measure,**extra):
    return {"class":label,"units":n,"count_path":path,"measure":measure,**extra}


def make(root, mode, policy):
    plan_file="plans/"+("device-smoke.json" if mode=="device-smoke" else "stage1.json")
    cp=read(within(root,plan_file))
    expect=["two-step-device-smoke",2,1] if mode=="device-smoke" else ["full_26b_research",900,50]
    check([cp["scope"],cp["max_steps"],cp["local_steps"]]==expect and cp["revision"]==REVISION,
          "campaign plan has the wrong scope or training schedule")
    check(cp["slots"]==8 and len(cp["batches"])==expect[1] and
          all(len(b["pairs"])==6 and len(b["anchors"])==4 for b in cp["batches"]),"wrong pair/anchor work per step")
    fixed={TRAIN:cp["train_sha256"],DEV:cp["dev_sha256"],PILOT:cp["pilot_sha256"],
           FOLDS:cp["folds_sha256"],SENDER:cp["sender_sha256"]}
    for f,h in fixed.items():
        if f!=SENDER or within(root,f).is_file(): check(sha(within(root,f))==h,"wrong frozen input "+f)
    capacity=policy.get("expert_cache_mib",512)
    check(type(capacity) is int and capacity>=0,"expert cache capacity is an integer MiB")
    measure=mode=="device-smoke"
    timeout=policy["task_timeout_seconds"]
    budget=policy["budget"].copy()
    corrected = "receiver_math" in cp
    requirements = NATIVE_REQUIREMENTS if corrected else REQUIREMENTS
    paths={plan_file,requirements,DECODER,*fixed.keys(),*(p.relative_to(root).as_posix() for p in (root/"channels").glob("*.py")),
           *("operator/"+s for s in OPERATOR_FILES),"operator/campaign_recipe.py"}
    if policy.get("bootstrap_pip"): paths.add(policy["bootstrap_pip"])
    constraints = policy.get("native_pip_constraints","operator/constraints-native-cu130-cp312.txt") if corrected else policy.get("pip_constraints")
    if constraints: paths.add(constraints)
    if corrected:
        check(sha(within(root,HF_WHEEL)) == "829c2820aff91730b8ec45a4b8ff4be07f586a140b68a9073998b36fa35297dc",
              "incorrect official training Transformers wheel")
        paths.add(HF_WHEEL)
    paths.update(policy.get("release_files",[]))
    rel=lambda f:"{bundle}/"+f
    base=["{python}","-B",rel(BUSINESS)]
    cp_sha=sha(root/plan_file)
    base_opts=["--plan",rel(plan_file),"--plan-sha256",cp_sha,"--out","{task}/result"]
    real=["--model","{model}","--train",rel(TRAIN),"--pilot",rel(PILOT),"--decoder",rel(DECODER),
          "--sender",rel(SENDER),"--reserve-mib","12288","--expert-cache-mib",str(capacity),"--run","{run}"]
    def task(name,device,action,extra,conditions,units=None,artifacts=()):
        item={"id":name,"device":device,"env":"packed","argv":base+[action]+base_opts+extra,
              "receipt":"result/complete.json","equals":conditions,"timeout_seconds":timeout[action],
              "artifacts":["result/"+a for a in artifacts]}
        if corrected and device != "cpu":
            # Source and receiver roles can share native kernels. Arm A/B differ in receiver topology.
            item["kernel_profile"] = ("native-vllm-tp1-eager" if action == "cache" else
                                      "packed-" + cp["receiver_math"]["language"] + "-" + name.split("-")[-1])
        if corrected and action != "cache":
            item["argv"] += ["--transformers-wheel", rel(HF_WHEEL)]
        if corrected and action == "cache":
            conditions["runtime_identity.backend"] = "vllm-modelopt"
        elif action in ("cache","eval"):
            conditions["runtime.budget_expert_cache_mib"] = capacity
        if action=="train": conditions["expert_cache_mib"]=capacity
        if units is not None: item["work"]=units
        return item
    waves=[]
    enter=[]
    for split in ("fit","calibration","dev"):
        src=cp["splits"][split]
        n,a=len(src["pairs"]),len(src["anchors"])
        check(n>0 and a>0,"empty registered panel")
        sides=[]
        for role in ("source","receiver"):
            case="cache-"+split+"-"+role
            count=n if role=="source" else n+a
            conditions={"status":"COMPLETE","scope":cp["scope"],"split":split,"role":role,"work_units":count}
            sides.append(task(case,role,"cache",[*real,"--role",role,"--split",split,"--data",rel(DEV if split=="dev" else TRAIN)],
                         conditions,work("cache-"+split+"-"+role,count,"work_units",measure)))
            enter+=["--entry",split+"/"+role,returned(case),signature(case)]
        waves.append(sides)
    donor_rows=sum(len(cp["splits"][k]["pairs"]) for k in ("calibration","dev"))
    waves.append([task("bind","cpu","bind",enter,{"status":"COMPLETE"},
                       work("bind-donor-panels",donor_rows,"@bound_donor_panels",measure),("cache-index.json",))])
    index=["--index",returned("bind","cache-index.json"),"--index-sha256",signature("bind","cache-index.json")]
    total=cp["max_steps"]; local=cp["local_steps"]
    cal_pairs=len(cp["calibration_pairs"])
    # Shutdown, cold model load and two checkpoint writes are included in the original measured residual.
    # Scale the unclassified I/O allowance by the ratio of scheduled checkpoint writes, conservatively.
    checkpoints=len({1,2,total,*range(50,total+1,50),*cp["check_at"]})
    profile={"local":local,"behavior":total-local,"cal_pair":cal_pairs*len(cp["check_at"]),
             "remainder":max(1,checkpoints/2)}
    fit=[]
    for arm,role in (("A","source"),("B","receiver")):
        name="train-"+arm.lower()
        target_scope="two-step-device-smoke" if measure else "registered-epoch"
        item=task(name,role,"train",[*real,*index,"--arm",arm],
                  {"scope":target_scope},work("optimizer-"+arm,total,"actual_updates",measure,phase_profile=profile),
                  ("model.pt","device-summary.json"))
        item["end_states"]=[{"equals":{"status":"TRAINING_COMPLETE","last_step":total,"actual_updates":total},"units":total}]
        if not measure:
            item["end_states"].append({"equals":{"status":"EARLY_STOP","last_step":300,"actual_updates":300},"units":300})
        fit.append(item)
    waves.append(fit)
    split="dev"
    n=len(cp["splits"][split]["pairs"]); a=len(cp["splits"][split]["anchors"])
    evaluation=[]; scoring=[]
    for arm,role in (("A","source"),("B","receiver")):
        fi="train-"+arm.lower(); ev="eval-"+arm.lower(); sc="score-"+arm.lower()
        ck=signature(fi,"model.pt")
        common=[*index,"--arm",arm,"--split",split,"--data",rel(DEV),"--checkpoint-sha256",ck]
        conditions={"status":"COMPLETE","scope":cp["scope"],"arm":arm,"split":split,"work_units":n}
        evaluation.append(task(ev,role,"eval",[*real,*common,"--checkpoint",returned(fi,"model.pt")],
                               {**conditions,"anchor_count":a,"actual_forwards":10*n+2*a},
                               work("eval-"+arm,10*n+2*a,"actual_forwards",measure)))
        scoring.append(task(sc,"cpu","score",[*common,"--eval-root",returned(ev).rsplit("/",1)[0],"--eval-sha256",signature(ev)],
                            {**conditions,"summary.all.pairs":n},work("score-"+arm,n,"work_units",measure)))
    waves.extend((evaluation,scoring))
    cmp_args=[]
    for arm in ("a","b"):
        cmp_args+=["--score-"+arm,returned("score-"+arm),"--sha-"+arm,signature("score-"+arm)]
    waves.append([task("compare","cpu","compare",cmp_args,{"status":"COMPLETE","scope":cp["scope"],"all.pairs":n},
                       work("compare-paired-dev",n,"all.pairs",measure))])
    lock=within(root,requirements).read_text().splitlines()
    versions=dict(l.strip().split("==",1) for l in lock if l.strip() and not l.startswith("#"))
    check(versions.get("transformers")==("5.19.0" if corrected else "5.22.2")
          and (not corrected or versions.get("vllm")=="0.32.0") and versions.get("torch")=="2.13.0+cu130",
          "wrong packed reference dependencies")
    # The control/CLI sources, frozen raw inputs and hardware identity determine measurement compatibility.
    recipe={"schema":SCHEMA,"scope":"physical","topology":"single-host-two-independent-gpus","model":MODEL+"@"+REVISION,
            "model_environment":"packed","model_registry":REGISTRY,"devices":policy.get("devices",{"source":0,"receiver":1}),
            "stack_id":policy["stack_id"],"rate_contract":f"gemma4-26b-packed-full-vocab-6-pairs-4-anchors-v1/expert-{capacity}MiB/reserve-12288MiB",
            "files":sorted(paths),"operator_files":{n:"operator/"+n for n in OPERATOR_FILES},
            "environments":{"packed":{"requirements":requirements,"versions":versions}},
            "python_paths":["channels"],"budget":budget,"waves":waves,"external_inputs":{SENDER:fixed[SENDER]}}
    if corrected:
        settings = cp["receiver_math"]
        check(settings == {"expert":"w4a4-ste", "cache":"vllm-modelopt", "language":settings.get("language")}
              and settings.get("language") in ("baseline","rope","router","combined"), "unknown receiver arithmetic")
        recipe["rate_contract"] += "/native-cache/w4a4-ste/" + settings["language"] + "/hf-wheel-5.22.2"
    if constraints: recipe["environments"]["packed"]["constraints"]=constraints
    if policy.get("expected_card"): recipe["expected_card"]=policy["expected_card"]
    if policy.get("bootstrap_pip"): recipe["bootstrap_pip"]=policy["bootstrap_pip"]
    if policy.get("minimum_free_bytes") is not None: recipe["minimum_free_bytes"]=policy["minimum_free_bytes"]
    return recipe


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--bundle",required=True,type=Path); p.add_argument("--policy",required=True,type=Path)
    p.add_argument("--mode",choices=("device-smoke","stage1"),required=True); p.add_argument("--out",required=True,type=Path)
    a=p.parse_args(); root=a.bundle.resolve(strict=True)
    a.out.mkdir(parents=True,exist_ok=False)
    a.recipe=a.out/"recipe.json"
    publish(a.recipe,make(root,a.mode,read(a.policy)))
    a.out=a.out/"job.json"
    build_plan(a)


if __name__=="__main__":
    main()
