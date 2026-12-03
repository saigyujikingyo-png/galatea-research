"""Prepare an independent shadow from the owner's actual immutable stage-50 returns, without opening CUDA."""
import argparse
import os
from pathlib import Path
import sys
from types import SimpleNamespace
from uuid import UUID

from shadow_contract import BASE, check, issue, put, read, sha, sources, verify_sources


def uuid_key(s):
    return UUID(str(s).lower().removeprefix("gpu-"))


def argument(argv,name):
    token="--"+name
    check(argv.count(token)==1,"missing or repeated dispatch option "+token)
    return argv[argv.index(token)+1]


def prepare(args):
    check(sha(args.template)==args.template_sha256,"unregistered target recipe")
    template=read(args.template)
    check(template["schema"]=="galatea.gemma.cloud-shadow.stage50.v1"
          and template["harness"]==sources(Path(__file__).parent),"release and target recipe differ")
    check(sha(args.job)==template["job_sha256"] and sha(args.bundle/"RELEASE.json")==template["bundle_release_sha256"],
          "different original cloud release or execution job")
    job=read(args.job)
    check(job["scope"]=="physical" and job["topology"]=="single-host-two-independent-gpus",
          "expected the registered physical single-host campaign")
    for name in job["operator_files"].values():
        check(sha(args.bundle/name)==job["files"][name], "original operator source differs: "+name)
    sys.path.insert(0,str(args.bundle/"operator"))
    import cloud_operator
    check(Path(cloud_operator.__file__).resolve()==(args.bundle/"operator/cloud_operator.py").resolve(),
          "wrong operator code")
    root=args.formal_run.resolve()
    out=args.out.resolve()
    check(not out.is_relative_to(root) and not root.is_relative_to(out) and not out.is_relative_to(args.bundle.resolve()),
          "shadow must use its own external output directory")
    check(root.name==template["run"],"different original run")
    out.mkdir(parents=True,exist_ok=False)
    p={"reference":Path(__file__).parent.parent/"channels",
       "route":Path(__file__).parent.parent/"ops/packed_expert_speed.py",
       "qdq":Path(__file__).parent.parent/"ops/activation_qdq_fast.py"}
    if "batched" in template["policy"]["overlays"]:
        p["batched"]=Path(__file__).parent.parent/"ops/packed_experts_batched.py"
    orig={}
    verify_sources(p["reference"],template["source"])
    cfg=dict(template["policy"])
    stage=cfg["initial"]["A"]["step"]
    common=None
    evidence={}
    for arm in cfg["arms"]:
        job_id="train-"+arm.lower()
        tdir=root/"tasks"/job_id
        record=read(tdir/"dispatch.json")
        gpu=read(tdir/"gpu.json")
        task=next(x for w in job["waves"] for x in w if x["id"]==job_id)
        argv=record["argv"]
        runvars=dict(python=argv[0],bundle=str(args.bundle.resolve()),task=str(tdir),out=str(root),
                     run=root.name,model=argument(argv,"model"))
        check(argv==[cloud_operator.render(x,runvars,root,job) for x in task["argv"]],
              "ordinary dispatch differs from the signed job and accepted bind")
        board=template["board"][arm]
        check(record["task"]==job_id and record["role"]==task["device"]==board["role"]
              and record["ordinal"]==job["devices"][record["role"]]==board["ordinal"]
              and gpu["status"]=="COMPLETE" and uuid_key(gpu["uuid"])==uuid_key(record["assigned_uuid"])==uuid_key(board["uuid"]),
              "wrong actual role or physical GPU")
        opts={k:argument(argv,k) for k in ("model","plan","train","pilot","decoder","sender","index","index-sha256",
                                          "plan-sha256","expert-cache-mib","reserve-mib","run","transformers-wheel")}
        check(common is None or common==opts,"arm enrollment inputs differ")
        common=opts
        check(opts["run"]==root.name and opts["plan-sha256"]==template["plan_sha256"]
              and int(opts["expert-cache-mib"])==cfg["expert_cache_mib"] and int(opts["reserve-mib"])==cfg["reserve_mib"],
              "unexpected original source or resource allowance")
        milestone=template["returned_50"][arm]
        check(milestone["step"]==stage and milestone["file"]==f"checkpoints/step-{stage:06d}.pt"
              and milestone["sha256"]==cfg["initial"][arm]["sha256"], "wrong numbered checkpoint commitment")
        point=tdir/"result"/milestone["file"]
        cal=tdir/"result"/f"calibration-{stage:06d}.json"
        check(sha(point)==milestone["sha256"] and sha(cal)==milestone["calibration_sha256"],"changed checkpoint or calibration")
        p["checkpoint_"+arm]=point
        evidence[arm]={"dispatch_sha256":sha(tdir/"dispatch.json"),"gpu_receipt_sha256":sha(tdir/"gpu.json"),
                       "uuid":record["assigned_uuid"],"checkpoint_sha256":sha(point),"calibration_sha256":sha(cal)}
        orig[arm]={"python":argv[0],"cuda_visible_devices":record["assigned_uuid"],"environment_key":record["environment_key"],
                   "kernel_cache_key":record.get("kernel_cache_key")}
    for k in ("model","plan","train","pilot","decoder","sender","index"):
        p[k]=Path(common[k])
    p["wheel"]=Path(common["transformers-wheel"])
    check(sha(p["index"])==common["index-sha256"] and sha(p["plan"])==template["plan_sha256"],"wrong actual plan/index")
    idx=read(p["index"])
    check(idx["plan_sha256"]==template["plan_sha256"],"cold parent was fitted to a different index plan")
    parts={}
    for split in ("fit","calibration"):
        for role in ("source","receiver"):
            entry=idx["parts"][split][role]
            path=(p["index"].parent/entry["receipt"]).resolve()
            task=root/"tasks"/("cache-"+split+"-"+role)
            check(path==task/"result/complete.json" and sha(path)==entry["sha256"],"wrong cache producer")
            ticket=read(task/"operator.json")
            meta=read(path)
            check(ticket["status"]=="COMPLETE" and ticket["receipt_sha256"]==entry["sha256"]
                  and meta["status"]=="COMPLETE" and meta["role"]==role and meta["split"]==split
                  and meta["plan_sha256"]==template["plan_sha256"] and meta["run"]==root.name,"wrong source/teacher cache")
            parts[split+"/"+role]=entry["sha256"]
    cfg.update(plan_sha256=template["plan_sha256"],index_sha256=common["index-sha256"],
               expected_boards={k:v["uuid"] for k,v in template["board"].items()})
    put(out/"paths.json",{k:str(v) for k,v in p.items()})
    put(out/"config.json",cfg)
    issue(SimpleNamespace(config=out/"config.json",paths=out/"paths.json",out=out/"contract.json"),
          enrolled_sources=(template["source"],template["source"]))
    rec={"status":"PREPARED_READ_ONLY","job_sha256":template["job_sha256"],"original_run":root.name,
         "original_run_root":str(root),"bundle":str(args.bundle.resolve()),"job":str(args.job.resolve()),
         "template_sha256":args.template_sha256,"contract_sha256":sha(out/"contract.json"),"cache_receipts":parts,
         "original":evidence,"workers":orig,"paths_sha256":sha(out/"paths.json"),"plan_sha256":cfg["plan_sha256"]}
    put(out/"prepared.json",rec)
    print("PREPARED_READ_ONLY",sha(out/"prepared.json"),flush=True)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for key in ("template","job","formal-run","bundle","out"):
        p.add_argument("--"+key,type=Path,required=True)
    p.add_argument("--template-sha256",required=True)
    args=p.parse_args()
    prepare(args)


if __name__=="__main__":
    main()
