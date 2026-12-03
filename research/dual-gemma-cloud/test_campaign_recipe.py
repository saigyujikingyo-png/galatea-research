"""Run both production-shaped waves through the operator with CPU business/download substitutes."""
import argparse
import copy
import json
import os
from pathlib import Path
import shutil
import tempfile

import campaign_recipe as recipe
import cloud_operator as op
from cloud_stage import REVISION, sha
from test_cloud_operator import case, prepare, run_cli, write, HERE


FAKE=r'''import argparse,hashlib,json,os,time
from pathlib import Path
def h(p): return hashlib.sha256(p.read_bytes()).hexdigest()
def put(p,x):
    p.parent.mkdir(parents=True,exist_ok=True)
    with p.open("x") as f: json.dump(x,f)
def read(p): return json.loads(p.read_bytes())
p=argparse.ArgumentParser()
p.add_argument("act",choices=("cache","bind","train","eval","score","compare"))
for k in ("plan","out","model","train","pilot","decoder","sender","data","index","checkpoint","eval-root","score-a","score-b"): p.add_argument("--"+k,type=Path)
for k in ("plan-sha256","run","arm","index-sha256","checkpoint-sha256","eval-sha256","sha-a","sha-b","role","split","reserve-mib","expert-cache-mib"): p.add_argument("--"+k)
p.add_argument("--entry",action="append",nargs=3)
a=p.parse_args()
assert h(a.plan)==a.plan_sha256 and os.environ["CUDA_VISIBLE_DEVICES"]=="-1"
a.out.mkdir(parents=True,exist_ok=False)
cp=read(a.plan); short=cp["max_steps"]==2
r={"status":"COMPLETE","scope":cp["scope"],"split":a.split,"arm":a.arm,"role":a.role}
if a.act in ("cache","train","eval"):
    assert all(x.exists() for x in (a.train,a.pilot,a.decoder,a.sender,a.model)) and a.reserve_mib=="12288" and int(a.expert_cache_mib) in (512,43560) and a.run
    capacity=int(a.expert_cache_mib)
    if "wrong-capacity" in a.run: capacity=0
    r["runtime"]={"budget_expert_cache_mib":capacity}
    r["expert_cache_mib"]=capacity
if a.act in ("train","eval","score"): assert h(a.index)==a.index_sha256
if a.act=="cache":
    part=cp["splits"][a.split]
    r["work_units"]=len(part["pairs"])+(len(part["anchors"]) if a.role=="receiver" else 0)
elif a.act=="bind":
    assert len(a.entry)==6 and all(h(Path(path))==sig for _,path,sig in a.entry)
    put(a.out/"cache-index.json",{"split_roles":[x[0] for x in a.entry],"donors":{k:{p:{} for p in cp["splits"][k]["pairs"]} for k in ("calibration","dev")}})
    r["cache_index_sha256"]=h(a.out/"cache-index.json")
elif a.act=="train":
    stop=short and 2 or (300 if a.arm=="A" else 900)
    state="EARLY_STOP" if stop==300 else "TRAINING_COMPLETE"
    if not short and a.arm=="A" and "segment" in a.run: state="SEGMENT_COMPLETE"
    if short:
        for ix,stage in ((1,"local"),(2,"behavior")):
            put(a.out/"steps"/f"{ix:06d}.json",{"stage":stage,"step":ix,"seconds":.002})
            put(a.out/f"calibration-{ix:06d}.json",{"rows":[{}]*len(cp["calibration_pairs"]),"elapsed_seconds":.002})
    orig="checkpoints/final.pt"
    (a.out/"checkpoints").mkdir()
    (a.out/orig).write_bytes((a.arm+str(stop)).encode())
    os.link(a.out/orig,a.out/"model.pt")
    put(a.out/"device-summary.json",{"fixture":True})
    r.update(status=state,last_step=stop,actual_updates=stop,last_checkpoint=orig,last_checkpoint_sha256=h(a.out/orig),
             scope="two-step-device-smoke" if short else "registered-epoch")
elif a.act=="eval":
    assert h(a.checkpoint)==a.checkpoint_sha256
    x=cp["splits"][a.split]; n=len(x["pairs"]); anc=len(x["anchors"])
    r.update(work_units=n,anchor_count=anc,actual_forwards=10*n+2*anc)
elif a.act=="score":
    assert h(a.eval_root/"complete.json")==a.eval_sha256
    n=len(cp["splits"][a.split]["pairs"])
    r.update(work_units=n,summary={"all":{"pairs":n}})
elif a.act=="compare":
    assert h(a.score_a)==a.sha_a and h(a.score_b)==a.sha_b
    r["all"]={"pairs":len(cp["splits"]["dev"]["pairs"])}
put(a.out/"complete.json",r)
'''


def demo(root, bootstrap=None):
    root.mkdir(parents=True,exist_ok=False)
    bundle,src,base=prepare(root,bootstrap)
    for name in (recipe.TRAIN,recipe.DEV,recipe.PILOT,recipe.FOLDS,recipe.SENDER,recipe.DECODER):
        write(bundle/name,("public-test:"+name).encode())
    write(bundle/recipe.REGISTRY,(bundle/"registry.py").read_bytes())
    write(bundle/recipe.BUSINESS,FAKE)
    write(bundle/recipe.REQUIREMENTS,(HERE/"requirements-packed.txt").read_bytes())
    write(bundle/"operator/campaign_recipe.py",(HERE/"campaign_recipe.py").read_bytes())
    policy={"stack_id":"offline-business-double","expert_cache_mib":43560,"budget":dict(base["budget"],max_wall_seconds=10000000,max_cost=1000000),
            "task_timeout_seconds":{k:20 for k in ("cache","bind","train","eval","score","compare")}}
    if bootstrap: policy["bootstrap_pip"]=base["bootstrap_pip"]
    write(root/"policy.json",policy)
    def scope(short):
        n=2 if short else 900
        def part(count,anchors): return {"pairs":list(range(count)),"anchors":list(range(anchors))}
        return dict(scope="two-step-device-smoke" if short else "full_26b_research",max_steps=n,
           local_steps=1 if short else 50,slots=8,revision=REVISION,check_at=[1,2] if short else [50,300],
           train_sha256=sha(bundle/recipe.TRAIN),dev_sha256=sha(bundle/recipe.DEV),pilot_sha256=sha(bundle/recipe.PILOT),
           folds_sha256=sha(bundle/recipe.FOLDS),sender_sha256=sha(bundle/recipe.SENDER),
           batches=[part(6,4) for _ in range(n)],calibration_pairs=list(range(6 if short else 72)),
           splits={"fit":part(6*n,4*n),"calibration":part(6 if short else 72,4 if short else 48),
                   "dev":part(6 if short else 216,4 if short else 144)})
    outputs={}; earlier=[]
    for short,mode in ((True,"device-smoke"),(False,"stage1")):
        cp=scope(short)
        write(bundle/"plans"/(mode+".json"),cp)
        cli=["--bundle",bundle,"--policy",root/"policy.json","--mode",mode,"--out",root/("physical-"+mode)]
        run_cli(root,"generate-"+mode,cli,executable=HERE/"campaign_recipe.py")
        physical=op.read(root/("physical-"+mode)/"job.json")
        assert len(physical["waves"])==8 and sum(map(len,physical["waves"]))==14
        gpu=[t for wave in physical["waves"] for t in wave if t["device"]!="cpu"]
        assert len(gpu)==10 and all(t["argv"][t["argv"].index("--expert-cache-mib")+1]=="43560" for t in gpu)
        assert physical["scope"]=="physical" and physical["external_inputs"][recipe.SENDER]==sha(bundle/recipe.SENDER)
        # Exercise the same argv, graph, SHA references and terminal thresholds on a CPU-only double.
        spec=recipe.make(bundle,mode,policy)
        spec.update(scope="cpu_fixture",model_registry=base["model_registry"],model_environment=base["model_environment"],
                    environments=base["environments"])
        spec["files"]=sorted(set(spec["files"]+["registry.py","requirements.txt"]))
        for wave in spec["waves"]:
            for task in wave: task["env"]=base["model_environment"]
        _,_,job,end=case(root,bundle,src,"sim-"+mode,spec,0,earlier)
        label=end["tasks"]
        assert end["status"]=="COMPLETE" and len(label)==14 and all(v["status"]=="COMPLETE" for v in label.values())
        assert label["train-a"]["business_status"]==("TRAINING_COMPLETE" if short else "EARLY_STOP")
        assert label["train-a"]["actual_units"]==(2 if short else 300) and label["train-b"]["actual_units"]==n_for(mode)
        sig=sha(job/"return.json"); archive=root/(mode+".tar")
        run_cli(root,"export-"+mode,["export","--job",job,"--return-sha256",sig,"--out",archive])
        run_cli(root,"read-"+mode,["verify-return","--archive",archive,"--return-sha256",sig])
        outputs[mode]={"issued_plan_sha256":sha(root/("physical-"+mode)/"job.json"),"tasks":14,
                       "actual_units":{k:v["actual_units"] for k,v in label.items()},"return_sha256":sig}
        if short: earlier=[(job,sig)]
    _,_,failed,neg=case(root,bundle,src,"sim-segment-terminal",spec,3,earlier)
    assert neg["tasks"]["train-a"]["status"]=="FAILED" and all(neg["tasks"][k]["status"]=="NOT_RUN" for k in ("eval-a","eval-b","score-a","score-b","compare"))
    outputs["unregistered_segment"]={"return_sha256":sha(failed/"return.json"),"downstream_not_run":5}
    _,_,wrong,blocked=case(root,bundle,src,"wrong-capacity",spec,3,earlier)
    assert blocked["tasks"]["cache-fit-source"]["status"]=="FAILED" and blocked["tasks"]["train-b"]["status"]=="NOT_RUN"
    legacy=recipe.make(bundle,"stage1",{k:v for k,v in policy.items() if k!="expert_cache_mib"})
    different=dict(spec,rate_contract=legacy["rate_contract"])
    try: op.prior_rates(earlier,different)
    except ValueError as exc: assert "different scope" in str(exc)
    else: raise AssertionError("reused rate from a different expert cache")
    outputs["capacity"]={"gpu_tasks_each":10,"issued_mib":43560,"legacy_mib":512,"prior_mismatch_rejected":True,"wrong_effective_value_sha256":sha(wrong/"return.json")}
    # A returned sender is allowed to be supplied by a separately verified read-only mount.
    # Test omission from the packing directory, without touching the original.
    late=root/"late-bind"
    shutil.copytree(bundle,late,ignore=lambda directory,names: {"sender-update.pt"} if "sender-update.pt" in names else set())
    cli=["--bundle",late,"--policy",root/"policy.json","--mode","stage1","--out",root/"late-plan"]
    run_cli(root,"late-registered",cli,executable=HERE/"campaign_recipe.py")
    frozen=op.read(root/"late-plan/job.json")
    assert frozen["files"][recipe.SENDER]==cp["sender_sha256"]
    outputs["registered_external_sender_sha256"]=cp["sender_sha256"]
    outputs["scope"]="CPU synthetic business and local install/download fixtures; uncharged."
    op.publish(root/"result.json",outputs)
    print(sha(root/"result.json"))


def n_for(mode): return 2 if mode=="device-smoke" else 900


if __name__=="__main__":
    p=argparse.ArgumentParser(); p.add_argument("--evidence",required=True,type=Path); p.add_argument("--bootstrap-wheel",type=Path)
    args=p.parse_args(); demo(args.evidence,args.bootstrap_wheel)
