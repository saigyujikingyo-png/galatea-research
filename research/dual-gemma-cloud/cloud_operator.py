"""Single user-owned dual-RTX job, run directly on a previously rented Linux host."""
import argparse
import concurrent.futures
import contextlib
import csv
import json
import shutil
import math
import os
from pathlib import Path
import platform
import re
import signal
import subprocess
import sys
import threading
import time
from uuid import uuid4

from cloud_stage import MODEL, REVISION, sha
from cloud_common import check, digest, field, locked, positive, publish, publish_bytes, read, safe_id, within
from cloud_budget import class_key, prior_rates, projection, measured_rates, offline_budget, work_count
from cloud_return import export_job, seal_locked, verify_archive

HERE = Path(__file__).resolve().parent
SCHEMA = "galatea.dual-gemma.cloud.v1"
ROLES = ("source", "receiver")
OPERATOR_FILES = ("cloud_operator.py","cloud_stage.py","cloud_guard.py","cloud_common.py","cloud_budget.py","cloud_return.py")


def validate(plan):
    check(plan["schema"]==SCHEMA and plan["topology"]=="single-host-two-independent-gpus","unsupported plan/topology")
    check(isinstance(plan.get("stack_id"),str) and plan["stack_id"].strip() and
          not plan["stack_id"].startswith("REPLACE"),"missing signed image or software stack identity")
    check(isinstance(plan.get("rate_contract"),str) and plan["rate_contract"].strip(),"missing work-rate identity")
    for filename in OPERATOR_FILES:
        relative=plan["operator_files"][filename]
        check(relative in plan["files"] and sha(HERE/filename)==plan["files"][relative],"different operator source "+filename)
    check(plan["model"]==MODEL+"@"+REVISION and plan["model_registry"] in plan["files"],"wrong model or registry")
    if plan.get("bootstrap_pip"):
        check(plan["bootstrap_pip"] in plan["files"] and plan["bootstrap_pip"].endswith(".whl"),"unsigned bootstrap pip wheel")
    envs=plan["environments"]
    for name,e in envs.items():
        safe_id(name)
        check(e["requirements"] in plan["files"] and isinstance(e["versions"],dict),"unsigned environment")
        if e.get("constraints"): check(e["constraints"] in plan["files"], "unsigned dependency constraints")
    check(plan["model_environment"] in envs,"unknown model environment")
    b=plan["budget"]
    for k in ("max_wall_seconds","return_reserve_seconds","pip_total_seconds","pip_command_seconds","download_total_seconds"):
        check(positive(b[k]),"bad budget "+k)
    check(b["return_reserve_seconds"] < b["max_wall_seconds"],"return reserve consumes entire job")
    if "no_progress_seconds" in b: check(positive(b["no_progress_seconds"]),"invalid no-progress time")
    check(set(plan["devices"])==set(ROLES) and len(set(plan["devices"].values()))==2 and
          all(type(i) is int and i>=0 for i in plan["devices"].values()),"physical roles overlap")
    check(isinstance(plan["waves"],list) and len(plan["waves"])>0,"empty waves")
    seen=set()
    earlier={}
    for wave in plan["waves"]:
        lanes=set()
        check(isinstance(wave,list) and len(wave)>0,"empty wave")
        for task in wave:
            name=safe_id(task["id"])
            check(name not in seen,"duplicate task")
            seen.add(name)
            device=task["device"]
            check(device in (*ROLES,"cpu") and (device=="cpu" or device not in lanes),"conflicting GPU lanes")
            lanes.add(device)
            check(task["env"] in envs and positive(task["timeout_seconds"]),"unknown env or timeout")
            argv=task["argv"]
            check(isinstance(argv,list) and len(argv)>2 and argv[0]=="{python}" and
                  all(isinstance(x,str) and x for x in argv),"use the selected interpreter and explicit argv")
            for arg in argv:
                if arg.startswith("{sha:"):
                    source,member=dependency(arg)
                    check(source in earlier and member in earlier[source],
                          "SHA reference must name a registered output of an earlier wave")
            check(isinstance(task["equals"],dict) and task["equals"],"task needs a durable receipt predicate")
            within(Path.cwd(),task["receipt"])
            for item in task.get("artifacts",[]): within(Path.cwd(),item)
            for variant in task.get("end_states", []):
                check(isinstance(variant.get("equals"),dict) and variant["equals"] and
                      type(variant.get("units")) is int and variant["units"]>0,"invalid alternative terminal")
            if "work" in task:
                w=task["work"]
                safe_id(w["class"])
                check(type(w["units"]) is int and w["units"]>0 and isinstance(w["count_path"],str) and
                      w["count_path"] and type(w["measure"]) is bool,"bad measured work definition")
        earlier.update({t["id"]:{t["receipt"],*t.get("artifacts",[])} for t in wave})
    return plan


def dependency(arg):
    match=re.fullmatch(r"\{sha:([A-Za-z0-9_.-]+):([^{}]+)\}",arg)
    check(match,"invalid individual SHA substitution")
    producer,member=match.groups()
    within(Path.cwd(),member)
    return producer,member


def render(arg,runvars,job,plan):
    if not arg.startswith("{sha:"):
        return arg.format_map(runvars)
    producer,member=dependency(arg)
    prod=next(t for w in plan["waves"] for t in w if t["id"]==producer)
    root=job/"tasks"/producer
    result=read(root/"operator.json")
    check(result["status"]=="COMPLETE","upstream task has no accepted return")
    expected=result["receipt_sha256"] if member==prod["receipt"] else result["artifacts"][member]
    actual=sha(within(root,member))
    check(expected==actual,"upstream file changed after its accepted return")
    return actual


def build_plan(args):
    value=read(args.recipe)
    names=value["files"]
    check(isinstance(names,list) and len(names)==len(set(names)),"recipe needs distinct input filenames")
    external=value.get("external_inputs",{})
    check(set(external)<=set(names) and all(re.fullmatch(r"[0-9a-f]{64}",v) for v in external.values()),
          "external release input lacks its registered digest")
    files={}
    for name in sorted(names):
        path=within(args.bundle,name)
        if name in external and not path.exists():
            files[name]=external[name]
        else:
            files[name]=sha(path)
            if name in external: check(external[name]==files[name],"wrong registered external input "+name)
    value["files"]=files
    validate(value)
    publish(args.out,value)
    print(sha(args.out))


def run_environment(base, cache):
    env=os.environ.copy()
    env.pop("PYTHONHOME", None)
    env.update(PYTHONNOUSERSITE="1",PYTHONPATH=os.pathsep.join(str(x) for x in base),PYTHONDONTWRITEBYTECODE="1",
               TORCHINDUCTOR_CACHE_DIR=str(cache/"inductor"),TRITON_CACHE_DIR=str(cache/"triton"),
               VLLM_CACHE_ROOT=str(cache/"vllm"),CUDA_CACHE_PATH=str(cache/"cuda"),
               FLASHINFER_WORKSPACE_BASE=str(cache/"flashinfer"))
    return env


def check_expected_card(card, expected):
    for key, value in expected.items():
        check(key in ("name", "sm", "driver", "capacity_mib") and card[key] == value, "quoted GPU differs: " + key)


def inventory(plan, fixture):
    if fixture:
        return {role:{"inventory_index":plan["devices"][role],"uuid":"cpu-fixture-"+role,"name":"CPU fixture",
                      "sm":"none","capacity_mib":0,"driver":"fixture"} for role in ROLES}
    check(sys.platform=="linux","paid run requires Linux")
    flags=["--format=csv,noheader,nounits"]
    def smi(query):
        reply=subprocess.run(["nvidia-smi",query,*flags],capture_output=True,text=True,check=True,timeout=20)
        return [[s.strip() for s in r] for r in csv.reader(reply.stdout.splitlines()) if r]
    devices={}
    for i,uid,name,cap,drv,sm in smi("--query-gpu=index,uuid,name,memory.total,driver_version,compute_cap"):
        devices[int(i)]=dict(inventory_index=int(i),uuid=uid,name=name,capacity_mib=int(cap),driver=drv,sm=sm)
    selected={r:devices[i] for r,i in plan["devices"].items()}
    check(len({x["uuid"] for x in selected.values()})==2,"same physical device in both roles")
    for d in selected.values():
        check("RTX PRO 6000 Blackwell" in d["name"] and d["sm"]=="12.0" and d["capacity_mib"]>=94000,
              "selected device is outside the dual RTX PRO 6000 96GB contract")
    expected=plan.get("expected_card",{})
    for d in selected.values():
        check_expected_card(d, expected)
    live={p[0] for p in smi("--query-compute-apps=gpu_uuid,pid")}
    check(not live.intersection(d["uuid"] for d in selected.values()),"selected GPU already has compute users")
    return selected


def guarded(argv, *, label, output, workdir, env, seconds, fixture, lockfd, stop, idle_seconds=None):
    check(seconds>0,"stage deadline already reached")
    g=output/(label+"-guard.json")
    log=output/(label+".log")
    cmd=[sys.executable,"-B",str(HERE/"cloud_guard.py"),"--seconds",str(seconds),"--receipt",str(g)]
    if fixture: cmd.append("--fixture")
    if idle_seconds:
        cmd+=["--idle-seconds",str(idle_seconds),"--progress",str(output/"result"),"--progress",str(log)]
    cmd+=["--",*[str(x) for x in argv]]
    with log.open("xb") as f:
        popts={"pass_fds":tuple(lockfd)} if os.name=="posix" else {"creationflags":getattr(subprocess,"CREATE_NO_WINDOW",0)}
        p=subprocess.Popen(cmd,cwd=workdir,env=env,stdin=subprocess.DEVNULL,stdout=f,stderr=subprocess.STDOUT,**popts)
        signal_sent=False
        while p.poll() is None:
            if stop.is_set() and not signal_sent:
                if os.name=="posix": p.send_signal(signal.SIGTERM)
                signal_sent=True
            time.sleep(.07)
    check(p.returncode==0 and g.exists(),"command failed: "+label+"; inspect its log and guard receipt")
    r=read(g)
    check(r["status"]=="EXIT" and r["settled"] is True and r["exit_code"]==0, "command did not settle: "+label)
    return r


def cache_identity(envspec, plan, hardware):
    return digest(dict(requirements=plan["files"][envspec["requirements"]],versions=envspec["versions"],
                       constraints=plan["files"].get(envspec.get("constraints")),
                       python=platform.python_version(),implementation=sys.implementation.cache_tag,
                       platform=platform.platform(),machine=platform.machine(),
                       bootstrap=str(Path(sys.executable).resolve()),bootstrap_pip=plan["files"].get(plan.get("bootstrap_pip")),stack=plan["stack_id"],
                       device=sorted({(d["name"],d["driver"],d["sm"]) for d in hardware.values()}),
                       model=plan["model"],settings=envspec))


def prepare(args, plan, job, obj, hardware, helper, stop, deadline):
    envs={}
    envkeys={}
    setup=job/"setup"
    setup.mkdir()
    scratch=obj/"scratch"/args.run
    scratch.mkdir(parents=True,exist_ok=True)
    def spawn(command,label,seconds,local=None):
        child_env=dict(local or os.environ)
        for key in ("TMPDIR","TMP","TEMP"): child_env[key]=str(scratch)
        return helper(command,label=label,output=setup,workdir=args.bundle,
                      env=child_env,seconds=min(seconds,deadline-time.monotonic()))
    pip_deadline=min(deadline,time.monotonic()+plan["budget"]["pip_total_seconds"])
    for name,spec in plan["environments"].items():
        key=cache_identity(spec,plan,hardware)
        envkeys[name]=key
        with locked(obj/"locks"/("env-"+key+".lock")):
            root=obj/"environments"/key
            root.mkdir(parents=True,exist_ok=True)
            cache=(obj/"wheel-cache"/key)
            cache.mkdir(parents=True,exist_ok=True)
            marker=root/"ready.json"
            interp=Path("Scripts/python.exe") if os.name=="nt" else Path("bin/python")
            if marker.exists():
                stamp=read(marker)
                check(stamp["key"]==key,"environment stamp mismatch")
                # bin/python ordinarily links to the bootstrap interpreter on Linux. Preserve
                # its venv path so site-packages continue to belong to this environment.
                venv=root/safe_id(stamp["venv_name"])
                python=venv/interp
                disposition="validated_existing"
            else:
                venv=root/("build-"+uuid4().hex)
                python=venv/interp
                cmd=[sys.executable,"-B","-m","venv"]
                if plan.get("bootstrap_pip"): cmd.append("--without-pip")
                spawn([*cmd,venv],name+"-venv",min(120,pip_deadline-time.monotonic()))
                if plan.get("bootstrap_pip"):
                    wheel=within(args.bundle,plan["bootstrap_pip"])
                    # An official, release-hashed universal wheel also bootstraps minimal
                    # Ubuntu images without requiring sudo or a system-level package install.
                    boot="import runpy,sys;sys.path.insert(0,sys.argv.pop(1));runpy.run_module('pip',run_name='__main__')"
                    spawn([python,"-B","-I","-c",boot,wheel,"--isolated","--disable-pip-version-check",
                           "install","--no-index","--no-deps",wheel],name+"-bootstrap-pip",
                          min(plan["budget"]["pip_command_seconds"],pip_deadline-time.monotonic()))
                command=[python,"-B","-m","pip","--isolated","--disable-pip-version-check","--timeout","15",
                         "--retries","1","--cache-dir",cache,"install"]
                if args.fixture_source:
                    command += ["--no-index","--find-links",args.fixture_source/"wheels"]
                else:
                    command += ["--index-url","https://pypi.org/simple","--extra-index-url","https://download.pytorch.org/whl/cu130"]
                if spec.get("constraints"):
                    command += ["--only-binary",":all:","-c",within(args.bundle,spec["constraints"])]
                command += ["-r",within(args.bundle,spec["requirements"])]
                spawn(command,name+"-pip",min(plan["budget"]["pip_command_seconds"],pip_deadline-time.monotonic()))
                disposition="fresh_install"
            spawn([python,"-B",HERE/"cloud_stage.py","installed","--wanted",json.dumps(spec["versions"]),
                   "--out",setup/(name+"-installed.json")],name+"-check",min(60,pip_deadline-time.monotonic()))
            packages=digest(read(setup/(name+"-installed.json"))["packages"])
            if marker.exists():
                check(stamp["packages_sha256"]==packages,"installed environment changed since admitted cache build")
            else:
                publish(marker,{"key":key,"venv_name":venv.name,"packages_sha256":packages})
            publish(setup/(name+"-environment.json"),{"kind":disposition,"key":key,"python":str(python),
                                                      "packages_sha256":packages})
            envkeys[name]=digest({"environment":key,"packages":packages})
            envs[name]=python
    mp=obj/"models"/REVISION/"model"
    with locked(obj/"locks"/("model-"+REVISION+".lock")):
        command=[envs[plan["model_environment"]],"-B",HERE/"cloud_stage.py","model",
                 "--registry",within(args.bundle,plan["model_registry"]),"--target",mp,
                 "--hf-cache",obj/"hf-hub","--out",setup/"model.json"]
        if args.fixture_source: command+=["--fixture-source",args.fixture_source]
        m_env=os.environ.copy()
        m_env.update(HF_ENDPOINT="https://huggingface.co",HF_HUB_ETAG_TIMEOUT="15",HF_HUB_DOWNLOAD_TIMEOUT="30",
                     HF_HUB_DISABLE_PROGRESS_BARS="1")
        spawn(command,"official-model",plan["budget"]["download_total_seconds"],m_env)
    return envs,envkeys,mp


def perform(task, *, job,args,plan,envs,keys,model,hw,helper,deadline,stop):
    name=task["id"]
    where=job/"tasks"/name
    where.mkdir(parents=True,exist_ok=False)
    envname=task["env"]
    device=task["device"]
    runvars=dict(python=str(envs[envname]),model=str(model),bundle=str(args.bundle),task=str(where),
                 out=str(job),run=args.run)
    argv=[render(x,runvars,job,plan) for x in task["argv"]]
    ck=keys[envname]
    if "kernel_profile" in task:
        math_files = {p:h for p,h in plan["files"].items()
                      if p.startswith("channels/") or p.endswith(".whl")}
        ck = digest({"environment":ck, "profile":task["kernel_profile"], "rate_contract":plan["rate_contract"],
                     "implementation":math_files})
    cache=args.persist/("fixture-objects" if args.fixture_source else "objects")/"kernels"/ck
    cache.mkdir(parents=True,exist_ok=True)
    env=run_environment([within(args.bundle,p) for p in plan.get("python_paths",[])],cache)
    env.update(CUDA_VISIBLE_DEVICES=("-1" if args.fixture_source or device=="cpu" else hw[device]["uuid"]),
               HF_HUB_OFFLINE="1",TRANSFORMERS_OFFLINE="1",PYTHONUNBUFFERED="1")
    scratch=args.persist/("fixture-objects" if args.fixture_source else "objects")/"scratch"/args.run
    scratch.mkdir(parents=True,exist_ok=True)
    for key in ("TMPDIR","TMP","TEMP"): env[key]=str(scratch)
    publish(where/"dispatch.json",{"task":name,"role":device,"environment_key":keys[envname],"argv":argv,
                                  **({"kernel_cache_key":ck} if "kernel_profile" in task else {}),
                                  "ordinal":None if device=="cpu" else hw[device]["inventory_index"],
                                  "assigned_uuid":None if device=="cpu" else hw[device]["uuid"],
                                  "clock_unix":time.time(),"model_revision":REVISION})
    start=time.monotonic()
    try:
        if device!="cpu" and not args.fixture_source:
            helper([envs[envname],"-B",HERE/"cloud_stage.py","gpu","--uuid",hw[device]["uuid"],"--out",where/"gpu.json"],
                   label="physical",output=where,workdir=args.bundle,env=env,seconds=min(60,deadline-time.monotonic()))
        work_start=time.monotonic()
        guard=helper(argv,label="program",output=where,workdir=args.bundle,env=env,
                     seconds=min(task["timeout_seconds"],deadline-time.monotonic()),idle_seconds=plan["budget"].get("no_progress_seconds"))
        receipt=within(where,task["receipt"])
        value=read(receipt)
        for k,v in task["equals"].items():
            observed=field(value,k)
            check(type(observed)==type(v) and observed==v,"receipt field mismatch "+name+"/"+k)
        end=None
        if task.get("end_states"):
            matches=[e for e in task["end_states"] if all(type(field(value,k))==type(v) and field(value,k)==v
                                                         for k,v in e["equals"].items())]
            check(len(matches)==1,"unregistered business terminal in "+name)
            end=matches[0]
        files={f:sha(within(where,f)) for f in task.get("artifacts",[])}
        if end and "result/model.pt" in files:
            check(files["result/model.pt"]==value["last_checkpoint_sha256"]==sha(within(receipt.parent,value["last_checkpoint"])),
                  "published last checkpoint does not match original business bytes")
        work=task.get("work")
        if work:
            actual=work_count(work,value,where)
            check(type(actual) is int and actual==(end["units"] if end else work["units"]),"wrong completed units for "+name)
        result={"status":"COMPLETE","receipt_sha256":sha(receipt),"exit_code":guard["exit_code"],
                "wall_seconds":time.monotonic()-start,"work_wall_seconds":time.monotonic()-work_start,
                "artifacts":files,"actual_units":actual if work else None,"business_status":value.get("status")}
    except Exception as exc:
        result={"status":"FAILED","error":str(exc),"wall_seconds":time.monotonic()-start}
    publish(where/"operator.json",result)
    return result


def run(args):
    started=time.monotonic()
    started_unix=time.time()
    args.bundle=args.bundle.resolve(strict=True)
    args.persist=args.persist.resolve(strict=True)
    check(args.persist.is_dir(),"persistent mount is not a directory")
    check(sha(args.plan)==args.plan_sha256,"job plan differs from external SHA")
    plan=validate(read(args.plan))
    safe_id(args.run)
    for f,h in plan["files"].items(): check(sha(within(args.bundle,f))==h,"wrong release member "+f)
    is_fixture=args.fixture_source is not None
    check(is_fixture==(plan.get("scope")=="cpu_fixture"),"fixture and paid workflows cannot mix")
    check(is_fixture or (plan.get("scope")=="physical" and sys.platform=="linux"),"physical path requires Linux")
    if not is_fixture:
        check(positive(plan["budget"].get("instance_hourly_price")) and positive(plan["budget"].get("max_cost"))
              and plan["budget"].get("currency"),"enter the actual dual-GPU instance quote and spend cap")
    elapsed_before=float(args.elapsed_before_start)
    check(math.isfinite(elapsed_before) and elapsed_before>=0,"invalid elapsed billing time")
    runs=args.persist/("fixture-runs" if is_fixture else "runs")
    job=runs/args.run
    job.mkdir(parents=True,exist_ok=False)
    obj=args.persist/("fixture-objects" if is_fixture else "objects")
    with locked(job/"lease.lock") as lease, contextlib.ExitStack() as device_locks:
        start=started
        budget=plan["budget"]
        limit=budget["max_wall_seconds"]
        if positive(budget.get("instance_hourly_price")) and positive(budget.get("max_cost")):
            limit=min(limit,budget["max_cost"]/budget["instance_hourly_price"]*3600)
        deadline=start+limit-elapsed_before-budget["return_reserve_seconds"]
        stop=threading.Event()
        old={sig:signal.signal(sig,lambda *_:stop.set()) for sig in (signal.SIGTERM,signal.SIGINT)}
        outcomes={}
        rates={}
        rate_observations=[]
        status="FAILED"
        why=None
        publish(job/"intent.json",{"schema":SCHEMA,"run":args.run,"plan_sha256":args.plan_sha256,"scope":plan["scope"],
                           "started_unix":started_unix,"input_check_seconds":time.monotonic()-started,"elapsed_billed_before_start":elapsed_before,"topology":plan["topology"]})
        publish_bytes(job/"signed-plan.json",args.plan.read_bytes())
        owned=[lease.fileno()]
        def helper(argv,**kw):
            check(not stop.is_set(),"operator was cancelled")
            return guarded(argv,fixture=is_fixture,lockfd=owned,stop=stop,**kw)
        try:
            check(deadline>time.monotonic(),"no wall or cost allowance for work")
            forecasts=[t for wave in plan["waves"] for t in wave if t.get("work") and not t["work"]["measure"]]
            inline=any(t.get("work",{}).get("measure") for wave in plan["waves"] for t in wave)
            if not is_fixture and forecasts and not inline:
                pre=offline_budget(plan,args.rates_from,elapsed_before)
                publish(job/"preflight-budget.json",pre)
                if pre["status"]!="WITHIN_LIMIT":
                    status="STOPPED_BUDGET"
                    raise ValueError(pre["status"]+" prior to installation or model download")
            rates,provenance=prior_rates(args.rates_from,plan)
            if provenance: publish(job/"imported-rates.json",provenance)
            disk=shutil.disk_usage(args.persist)
            floor=plan.get("minimum_free_bytes")
            if floor is not None:
                check(type(floor) is int and floor>0 and disk.free>=floor,"persistent storage below signed free-space requirement")
            publish(job/"storage.json",{"free_bytes_before":disk.free,"total_bytes":disk.total,"minimum_free_bytes":floor})
            hw=inventory(plan,is_fixture)
            lockroot=(obj/"locks"/"host") if is_fixture else Path("/tmp")/("galatea-dual-gemma-"+str(os.getuid()))
            lockroot.mkdir(mode=0o700,parents=True,exist_ok=True)
            if not is_fixture:
                check(lockroot.stat().st_uid==os.getuid() and (lockroot.stat().st_mode & 0o077)==0 and not lockroot.is_symlink(),
                      "private host allocation lock directory is not owned by this operator")
            for uid in sorted(v["uuid"] for v in hw.values()):
                held=device_locks.enter_context(locked(lockroot/(safe_id(uid)+".lock")))
                owned.append(held.fileno())
            if not is_fixture:
                check(inventory(plan,False)==hw,"GPU inventory changed while entering the allocation")
            publish(job/"inventory.json",{"gpus":hw,"platform":platform.platform(),"python":platform.python_version(),"scope":plan["scope"]})
            envs,keys,model=prepare(args,plan,job,obj,hw,helper,stop,deadline)
            for ix,wave in enumerate(plan["waves"]):
                check(not stop.is_set() and time.monotonic()<deadline,"wall limit or operator cancellation")
                if any("work" in t and not t["work"]["measure"] for t in wave):
                    forecast=projection(plan["waves"][ix:],rates,keys,plan,time.monotonic()-start+elapsed_before)
                    publish(job/f"budget-{ix:03}.json",forecast)
                    if forecast["status"]!="WITHIN_LIMIT":
                        status="STOPPED_BUDGET"; why=forecast["status"]; break
                with concurrent.futures.ThreadPoolExecutor(max_workers=len(wave)) as pool:
                    futures={t["id"]:pool.submit(perform,t,job=job,args=args,plan=plan,envs=envs,keys=keys,
                                 model=model,hw=hw,helper=helper,deadline=deadline,stop=stop) for t in wave}
                    results={k:v.result() for k,v in futures.items()}
                outcomes.update(results)
                if any(v["status"]!="COMPLETE" for v in results.values()):
                    why="at least one task failed"; break
                for t in wave:
                    w=t.get("work")
                    if w and w["measure"]:
                        key=class_key(t,keys,plan)
                        observation=measured_rates(t,job/"tasks"/t["id"],results[t["id"]])
                        for suffix,rate in observation.items():
                            k=key+suffix
                            rates[k]=max(rates.get(k,0),rate)
                        rate_observations.append({"key":key,"task":t["id"],"actual_units":results[t["id"]]["actual_units"],
                                                  "wall_seconds":results[t["id"]]["work_wall_seconds"]})
            else:
                status="COMPLETE"
        except Exception as exc:
            why=f"{type(exc).__name__}: {exc}"
        finally:
            for sig,handler in old.items(): signal.signal(sig,handler)
        if stop.is_set() and status!="COMPLETE": status="CANCELLED"
        cells={t["id"]:outcomes.get(t["id"],{"status":"NOT_RUN" if not (job/"tasks"/t["id"]/"dispatch.json").exists()
                   else "DISPATCHED_UNKNOWN"}) for wave in plan["waves"] for t in wave}
        term={"status":status,"reason":why,"tasks":cells,"timing_seconds_per_unit":rates,"rate_observations":rate_observations,
             "operator_wall_seconds_before_seal":time.monotonic()-start,"instance_hourly_price":budget.get("instance_hourly_price")}
        publish(job/"terminal.json",term)
        sealed=seal_locked(job)
    print(json.dumps({"run":args.run,"status":sealed["logical_status"],"return_sha256":sha(job/"return.json"),
                      "job":str(job)},ensure_ascii=False))
    return 0 if sealed["logical_status"]=="COMPLETE" else 3


def main():
    p=argparse.ArgumentParser(description=__doc__)
    subs=p.add_subparsers(dest="op",required=True)
    make=subs.add_parser("plan")
    for k in ("bundle","recipe","out"): make.add_argument("--"+k,type=Path,required=True)
    main=subs.add_parser("run")
    for k in ("bundle","plan","persist"): main.add_argument("--"+k,type=Path,required=True)
    main.add_argument("--run",required=True); main.add_argument("--plan-sha256",required=True)
    main.add_argument("--rates-from",action="append",nargs=2,metavar=("RETURNED_JOB","RETURN_SHA256"))
    main.add_argument("--elapsed-before-start",type=float,required=True,help="Already billed seconds since rental start")
    main.add_argument("--fixture-source",type=Path,help="Only for a signed CPU fixture")
    pre=subs.add_parser("budget",help="Offline estimate from a verified returned smoke job")
    pre.add_argument("--plan",type=Path,required=True); pre.add_argument("--plan-sha256",required=True)
    pre.add_argument("--rates-from",action="append",nargs=2,metavar=("RETURNED_JOB","RETURN_SHA256"))
    pre.add_argument("--setup-seconds",type=float,required=True,help="Paid setup/boot/download allowance, in addition to measured waves")
    pre.add_argument("--out",type=Path)
    seal=subs.add_parser("seal")
    seal.add_argument("--job",type=Path,required=True); seal.add_argument("--plan-sha256",required=True)
    export=subs.add_parser("export")
    export.add_argument("--job",type=Path,required=True); export.add_argument("--return-sha256",required=True)
    export.add_argument("--out",type=Path,required=True)
    verify=subs.add_parser("verify-return")
    verify.add_argument("--archive",type=Path,required=True); verify.add_argument("--return-sha256",required=True)
    a=p.parse_args()
    if a.op=="export": export_job(a); return 0
    if a.op=="verify-return":
        r=verify_archive(a.archive,a.return_sha256)
        print(json.dumps({"run":r["run"],"logical_status":r["logical_status"],"files":len(r["files"])}))
        return 0
    if a.op=="budget":
        check(sha(a.plan)==a.plan_sha256,"wrong target plan")
        value=offline_budget(validate(read(a.plan)),a.rates_from,a.setup_seconds)
        if a.out: publish(a.out,value)
        print(json.dumps(value,ensure_ascii=False)); return 0 if value["status"]=="WITHIN_LIMIT" else 3
    if a.op=="plan": build_plan(a); return 0
    if a.op=="run": return run(a)
    check(read(a.job/"intent.json")["plan_sha256"]==a.plan_sha256,"wrong job plan")
    with locked(a.job/"lease.lock"):
        r=seal_locked(a.job)
    print(json.dumps({"status":r["logical_status"],"return_sha256":sha(a.job/"return.json")}))
    return 0 if r["logical_status"]=="COMPLETE" else 3


if __name__=="__main__":
    raise SystemExit(main())
