"""Run the issued smoke, then price and optionally execute Stage 1 from its sealed returns."""
import argparse
import json
import math
import os
from pathlib import Path
import platform
import shutil
import subprocess
import sys
import time

from cloud_common import check, publish, read, safe_id
from cloud_stage import sha


def disk_forecast(smoke, stage, manifest):
    """Empirical future logical bytes including local TAR copy; full training schedule is reserved."""
    estimates = {}
    old = {t["id"]:t for wave in smoke["waves"] for t in wave}
    for t in (t for wave in stage["waves"] for t in wave):
        name=t["id"]
        prefix=f"tasks/{name}/result/"
        files={k[len(prefix):]:v["bytes"] for k,v in manifest["files"].items() if k.startswith(prefix)}
        check(files, "missing smoke output sizes: "+name)
        if name.startswith("train-"):
            # One proof each at the original observed steps and first behavior step in Stage 1.
            # Last stable alias is a full logical file in the uncompressed transport TAR.
            quotas={"steps/":t["work"]["units"],"checkpoints/":20,"proofs/":3}
            grouped=sum(max((v for k,v in files.items() if k.startswith(key)),default=0)*count
                        for key,count in quotas.items())
            # There are two calibration files; each has 72 pairs instead of the smoke's 6.
            ordinary=sum(v*(12 if k.startswith("calibration-") else 1)
                         for k,v in files.items() if not any(k.startswith(p) for p in quotas))
            estimates[name]=grouped+ordinary
        else:
            factor=max(1,t["work"]["units"]/old[name]["work"]["units"])
            estimates[name]=math.ceil(sum(files.values())*factor)
    return {"per_task_logical_bytes":estimates,"estimated_new_work_and_tar_bytes":2*sum(estimates.values()),
            "basis":"smoke logical files scaled to planned units and checkpoint count; variable lengths remain estimates"}


def card_prices(q):
    hourly=q["base_instance_hourly"]+q["root_gb"]*q["root_gb_hour"]+q["volume_gb"]*q["volume_gb_hour"]
    network=q["inbound_limit_gb"]*q["inbound_usd_gb"]+q["outbound_limit_gb"]*q["outbound_usd_gb"]
    tail=q["volume_hours_after_compute"]*q["volume_gb"]*q["volume_gb_hour"]
    return hourly, network, tail


def admit_quote(q, provision):
    keys=("provider_offer_id","machine_id","volume_offer_id","image","host_arch","root_gb","volume_gb",
          "base_instance_hourly","root_gb_hour","volume_gb_hour","inbound_usd_gb","outbound_usd_gb",
          "gpu_name","gpu_count","vram_mib","driver")
    for key in keys:
        check(provision.get(key)==q[key],"provisioned offer differs from issued quote: "+key)
    check(q["host_arch"]=="amd64" and q["gpu_count"]==2 and q["vram_mib"]>=94000,
          "unsupported placement")


def checked(path, expected):
    check(sha(path)==expected,"unsigned or changed input: "+path.name)
    return read(path)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--bundle",type=Path,required=True)
    p.add_argument("--release",type=Path,required=True); p.add_argument("--release-sha256",required=True)
    p.add_argument("--provision",type=Path,required=True); p.add_argument("--provision-sha256",required=True)
    p.add_argument("--persist",type=Path,required=True); p.add_argument("--run",required=True)
    p.add_argument("--authorization",type=Path); p.add_argument("--authorization-sha256")
    args=p.parse_args(); root=args.bundle.resolve(strict=True); safe_id(args.run)
    release=checked(args.release,args.release_sha256)
    for rel,expected in release["files"].items():
        path=(root/rel).resolve(strict=True)
        check(path.is_relative_to(root) and sha(path)==expected,"changed release member: "+rel)
    q=read(root/release["quote"]); policy=read(root/release["policy"]); smoke=read(root/release["job"])
    receipt=checked(args.provision,args.provision_sha256)
    admit_quote(q,receipt)
    hourly,network,tail=card_prices(q)
    check(math.isclose(policy["budget"]["instance_hourly_price"],hourly) and
          math.isclose(policy["budget"]["max_cost"],q["smoke_hard_hours"]*hourly) and
          math.isclose(policy["budget"]["max_wall_seconds"],q["smoke_hard_hours"]*3600),
          "policy differs from priced smoke")
    check(q["research_scope"]=="smoke_only_until_measured" and
          sys.platform=="linux" and platform.machine() in ("x86_64","amd64") and sys.version_info[:2]==(3,12),
          "paid execution requires the issued Linux amd64 CPython 3.12 environment")
    persist=args.persist.resolve(strict=True)
    check(os.path.ismount(persist),"supply the actual persistent volume mount point")
    billed_start=receipt["billing_start_unix"]
    check(isinstance(billed_start,(int,float)) and 0<=time.time()-billed_start<policy["budget"]["max_wall_seconds"],
          "billing start outside smoke allowance")
    authorized=None
    if args.authorization or args.authorization_sha256:
        check(args.authorization and args.authorization_sha256,"provide signed total authorization")
        authorized=checked(args.authorization,args.authorization_sha256)
        check(authorized["release_sha256"]==args.release_sha256 and authorized["currency"]=="USD" and
              all(isinstance(authorized[k],(int,float)) and math.isfinite(authorized[k]) and authorized[k]>0
                  for k in ("total_usd","total_hours")), "invalid total limit")
        check(max(q["smoke_hard_hours"]*hourly+network+tail,0)<=authorized["total_usd"] and
              authorized["total_hours"]>=q["smoke_hard_hours"],"authorization is below this issued smoke")
    out=persist/"campaigns"/args.run
    out.mkdir(parents=True,exist_ok=False)
    publish(out/"admission.json",dict(release_sha256=args.release_sha256,provision_sha256=args.provision_sha256,
            total_authorization_sha256=args.authorization_sha256,network_and_volume_reserve_usd=network+tail,
            hourly=hourly,billed_start=billed_start))
    operator=root/"operator/cloud_operator.py"
    def cli(script,*data):
        return subprocess.run([sys.executable,"-B",str(script),*map(str,data)],cwd=root).returncode
    def measured(which,job_file,prior=()):
        ident=args.run+"-"+which; returned=persist/"runs"/ident
        rc=cli(operator,"run","--bundle",root,"--plan",job_file,"--plan-sha256",sha(job_file),
               "--persist",persist,"--run",ident,"--elapsed-before-start",str(time.time()-billed_start),*prior)
        raw=returned/"return.json"
        if not raw.exists():
            publish(out/(which+"-unsealed.json"),{"exit":rc,"retained_directory":str(returned)})
            raise ValueError("unsealed job: "+which)
        sig=sha(raw); archive=out/(which+".tar")
        check(cli(operator,"export","--job",returned,"--return-sha256",sig,"--out",archive)==0 and
              cli(operator,"verify-return","--archive",archive,"--return-sha256",sig)==0,"return TAR rejected")
        term=read(raw)
        publish(out/(which+"-returned.json"),{"exit":rc,"status":term["logical_status"],"return_sha256":sig,
                "tar_sha256":sha(archive),"bytes":archive.stat().st_size})
        check(rc==0 and term["logical_status"]=="COMPLETE","business stopped: "+which)
        return returned,sig,term
    ran,sig,manifest=measured("smoke",root/release["job"])
    cap_usd=authorized["total_usd"]-network-tail if authorized else policy["budget"]["max_cost"]
    cap_seconds=authorized["total_hours"]*3600 if authorized else policy["budget"]["max_wall_seconds"]
    extended=dict(policy,budget=dict(policy["budget"],max_cost=cap_usd,max_wall_seconds=cap_seconds))
    # Formal workload has no smoke per-task limit; the total bound and progress deadline still apply.
    extended["task_timeout_seconds"]=dict.fromkeys(extended["task_timeout_seconds"],cap_seconds)
    extended["minimum_free_bytes"]=q["reporting_disk_reserve_bytes"]
    file=out/"measured-policy.json"; publish(file,extended); dest=out/"stage1"
    check(cli(root/"operator/campaign_recipe.py","--bundle",root,"--mode","stage1",
              "--policy",file,"--out",dest)==0,"cannot build measured Stage 1 job")
    job=dest/"job.json"; report=out/"measured-budget.json"; prior=("--rates-from",ran,sig)
    rc=cli(operator,"budget","--plan",job,"--plan-sha256",sha(job),*prior,
           "--setup-seconds",time.time()-billed_start,"--out",report)
    forecast=read(report); disk=disk_forecast(smoke,read(job),manifest)
    free=shutil.disk_usage(persist).free; floor=q["reporting_disk_reserve_bytes"]
    disk_ok=free>=disk["estimated_new_work_and_tar_bytes"]+floor
    # The instance owner exports over the registered metered link. Budget both uncompressed archives.
    smoke_tar_bytes=(out/"smoke.tar").stat().st_size
    estimated_exports=smoke_tar_bytes+sum(disk["per_task_logical_bytes"].values())
    egress_ok=estimated_exports<=q["outbound_limit_gb"]*1_000_000_000
    within=rc==0 and forecast["status"]=="WITHIN_LIMIT" and disk_ok and egress_ok
    outcome="ADMITTED_STAGE1" if authorized and within else "STOPPED_AFTER_SMOKE"
    publish(out/"decision.json",dict(status=outcome,physical_smoke_return_sha256=sig,
            stage1_job_sha256=sha(job),projection=forecast,disk=disk,free_bytes=free,reserve_bytes=floor,
            estimated_export_bytes=estimated_exports,network_export_allowance_bytes=q["outbound_limit_gb"]*1_000_000_000,
            preflight_disk_ok=disk_ok,preflight_egress_ok=egress_ok,
            estimated_total_usd=(forecast["estimated_compute_cost"]+network+tail
                                 if forecast.get("estimated_compute_cost") is not None else None),
            all_in_reserve_usd=network+tail,actual_provider_bill="external"))
    if outcome=="ADMITTED_STAGE1":
        measured("stage1",job,prior)
    print(out/"decision.json")
    return 0


if __name__=="__main__":
    raise SystemExit(main())
