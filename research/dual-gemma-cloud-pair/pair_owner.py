"""One local owner, one physical GPU, original bounded Stage 1 subprocesses."""
from contextlib import contextmanager, nullcontext
import csv
import hashlib
import os
from pathlib import Path
import shutil
import signal
import subprocess
import sys
import threading
import time
from types import SimpleNamespace

import cloud_operator as op
from cloud_budget import class_key, measured_rates, projection
from cloud_common import check, digest, locked, positive, publish, read, safe_id, sync_dir, within
from cloud_stage import sha
from pair_transfer import ROLES, local_tasks, attach, pack, receive


def inspect(index, idle=True):
    check(sys.platform=="linux","physical owner requires Linux")
    def rows(fields):
        p=subprocess.run(["nvidia-smi",fields,"--format=csv,noheader,nounits"],text=True,
                         capture_output=True,check=True,timeout=20)
        return [[s.strip() for s in r] for r in csv.reader(p.stdout.splitlines()) if r]
    found={int(i):(u,n,int(m),d,sm) for i,u,n,m,d,sm in
           rows("--query-gpu=index,uuid,name,memory.total,driver_version,compute_cap")}
    uid,name,capacity,driver,sm=found[index]
    check("RTX PRO 6000 Blackwell" in name and capacity>=94000 and sm=="12.0","wrong SKU, SM or capacity")
    if idle:
        check(uid not in {r[0] for r in rows("--query-compute-apps=gpu_uuid,pid")},"selected GPU is busy")
    def hardware_hash(path):
        value=Path(path).read_text().strip().lower()
        check(len(value)>=16 and len(set(value.replace("-","")))>1,"missing hardware identity")
        return hashlib.sha256(value.encode()).hexdigest()
    return {"host_sha256":hardware_hash("/sys/class/dmi/id/product_uuid"),"boot_sha256":hardware_hash("/proc/sys/kernel/random/boot_id"),
            "gpu":{"inventory_index":index,"uuid":uid,"name":name,"capacity_mib":capacity,"driver":driver,"sm":sm}}


def fixture_node(role):
    return {"host_sha256":digest(["fixture-host",role]),"boot_sha256":digest(["fixture-boot",role]),
            "gpu":{"inventory_index":0,"uuid":"cpu-fixture-"+role,"name":"CPU fixture",
                   "capacity_mib":0,"driver":"fixture","sm":"none"}}


def local_identity(plan,role):
    return fixture_node(role) if plan["scope"]=="cpu_fixture" else inspect(plan["nodes"][role]["identity"]["gpu"]["inventory_index"])


def selected(cloud,role,phase):
    requested=local_tasks(role,"cache") if phase in ("cache","preflight") else (["bind"] if phase=="bind" else local_tasks(role,"return")[1:])
    tasks={t["id"]:t for w in cloud["waves"] for t in w}
    return [tasks[n] for n in requested]


def host_dir(plan,role,persist):
    if plan["scope"]=="cpu_fixture":
        return persist/"fixture-ownership"
    root=Path("/tmp")/("galatea-dual-gemma-"+str(os.getuid()))
    root.mkdir(mode=0o700,exist_ok=True)
    check(root.stat().st_uid==os.getuid() and not root.stat().st_mode & 0o077 and not root.is_symlink(),
          "invalid shared operator host lock")
    return root


def locate(plan,role,persist):
    return persist/"pair-runs"/plan["run"]/role


def ceiling(node):
    return min(node["max_seconds"],node["max_cost"]/node["hourly_price"]*3600)


def remaining(claim,node):
    return ceiling(node)-claim["elapsed_before"]-(time.monotonic()-claim["start_monotonic"])-node["return_reserve_seconds"]


@contextmanager
def context(a,p,new=False,returning=False):
    role=a.role
    job=locate(p,role,a.persist)
    node=p["nodes"][role]
    gpu=node["identity"]["gpu"]
    locks=host_dir(p,role,a.persist)
    hostlock=locks/(safe_id(gpu["uuid"])+".lock")
    marker=locks/(safe_id(gpu["uuid"])+".pair-active.json")
    if new:
        check(not job.exists(),"signed node run already exists; settle its original outcome")
    elif not job.is_dir():
        raise ValueError("node did not claim this run")
    holder={"run":p["run"],"pair_sha256":p["_sha"],"role":role,"job":str(job)}
    with (nullcontext(a._device_lock) if getattr(a,"_device_lock",None) else locked(hostlock)) as device_lock:
        if new:
            identity=local_identity(p,role)
            check(identity==node["identity"],"different host, boot or GPU at claim")
            check(not marker.exists(),"another two-host run still owns the GPU")
            check(0<=a.elapsed_before<ceiling(node)-node["return_reserve_seconds"],"insufficient time or quoted allowance")
            stamp=locks/"pair-claims"/safe_id(gpu["uuid"])/(safe_id(p["run"])+".json")
            publish(stamp,holder)
            job.mkdir(parents=True,exist_ok=False)
            claim={"run":p["run"],"scope":p["scope"],"pair_sha256":p["_sha"],"role":role,
                   "node":identity,"start_unix":time.time(),"start_monotonic":time.monotonic(),"elapsed_before":a.elapsed_before,
                   "exchange_allowance_seconds":node["exchange_allowance_seconds"]}
            publish(job/"claim.json",claim)
            publish(marker,holder)
        else:
            claim=read(job/"claim.json")
            check(claim["pair_sha256"]==p["_sha"] and claim["node"]==node["identity"],"wrong earlier claim")
            if not (returning and (job/"terminal.json").exists()):
                check(marker.exists() and read(marker)==holder,"local reservation is absent or moved")
                check(local_identity(p,role)==node["identity"],"physical node changed or GPU still active")
        with locked(job/"lease.lock") as gate:
            left=remaining(claim,node)
            if not returning:
                check(left>0,"node work budget expired; keep its return reserve")
            deadline=time.monotonic()+left
            stop=threading.Event()
            restore={sig:signal.signal(sig,lambda *_:stop.set()) for sig in (signal.SIGTERM,signal.SIGINT)}
            try:
                def helper(argv,**kw):
                    check(not stop.is_set(),"owner cancelled")
                    if p["scope"]=="cpu_fixture" and a.fixture_imports:
                        env=kw["env"].copy()
                        env["PYTHONPATH"]=os.pathsep.join([str(a.fixture_imports),env.get("PYTHONPATH","")])
                        kw["env"]=env
                    return op.guarded(argv,fixture=p["scope"]=="cpu_fixture",
                                      lockfd=(device_lock.fileno(),gate.fileno()),stop=stop,**kw)
                yield job,claim,deadline,stop,helper,marker,holder
            finally:
                if stop.is_set() and getattr(a,"_cancel",None):a._cancel.set()
                for sig,old in restore.items():signal.signal(sig,old)


def environment(a,p,job,deadline,stop,helper):
    role=a.role
    cloud=p["cloud"]
    hw={role:p["nodes"][role]["identity"]["gpu"]}
    if p["scope"]=="cpu_fixture":
        check(a.fixture_model and a.fixture_model.is_dir(),"CPU fixture needs its original small-model assets")
        return {"packed":sys.executable},{"packed":digest(["cpu-fixture",sys.version])},a.fixture_model
    obj=a.persist/"objects"
    args=SimpleNamespace(persist=a.persist,bundle=a.bundle,fixture_source=None,run=p["run"])
    return op.prepare(args,cloud,job,obj,hw,helper,stop,deadline)


def run_tasks(a,p,job,role,tasks,runtime,deadline,stop,helper):
    cloud=p["cloud"]
    args=SimpleNamespace(bundle=a.bundle,persist=a.persist,run=p["run"],
                         fixture_source=a.persist if p["scope"]=="cpu_fixture" else None)
    hardware={role:p["nodes"][role]["identity"]["gpu"]}
    out={}
    for t in tasks:
        check(time.monotonic()<deadline and not stop.is_set(),"node deadline or cancellation")
        res=op.perform(t,job=job,args=args,plan=cloud,envs=runtime["envs"],keys=runtime["keys"],
                       model=runtime["model"],hw=hardware,helper=helper,deadline=deadline,stop=stop)
        check(res["status"]=="COMPLETE","task "+t["id"]+" failed; keep its physical receipt")
        out[t["id"]]=res
    return out


def budget(a,p,job,claim,runtime,phase):
    role=a.role; node=p["nodes"][role]; cloud=p["cloud"]
    tasks=selected(cloud,role,phase)
    future=[*tasks]
    if phase in ("cache","preflight"):
        future.extend(selected(cloud,role,"bind")+selected(cloud,role,"fit"))
    elif phase=="bind":
        future.extend(selected(cloud,role,"fit"))
    if all(t["work"]["measure"] for t in future):
        return
    previous=read(job/"rate-source.json")
    keys=runtime["keys"]
    original=previous["environment"]
    check(original==keys,"smoke and current packed environment differ")
    b={**cloud["budget"],"instance_hourly_price":node["hourly_price"],"max_cost":node["max_cost"],
       "max_wall_seconds":node["max_seconds"],"return_reserve_seconds":node["return_reserve_seconds"],
       "currency":p["currency"]}
    elapsed=claim["elapsed_before"]+time.monotonic()-claim["start_monotonic"]
    if phase in ("cache","preflight"):elapsed+=node["exchange_allowance_seconds"]
    report=projection([[t] for t in future],previous["measured"],keys,{**cloud,"budget":b},elapsed,True)
    publish(job/("budget-"+phase+".json"),report)
    check(report["status"]=="WITHIN_LIMIT","observed per-node forecast: "+report["status"])


def stage(a,p):
    role=a.role; peer=next(r for r in ROLES if r!=role)
    node=p["nodes"][role]
    with context(a,p,new=a.phase=="cache",returning=a.phase=="release") as (job,claim,deadline,stop,helper,marker,holder):
        if a.phase=="release":
            term=job/"terminal.json"
            if not term.exists():
                # Context checked the same observed node is idle while both local allocation locks are held.
                ok=(job/"fit-complete.json").is_file()
                elapsed=claim["elapsed_before"]+time.monotonic()-claim["start_monotonic"]
                measured={}
                rt=read(job/"runtime.json") if (job/"runtime.json").exists() else {}
                if ok:
                    tasks=selected(p["cloud"],role,"cache")+selected(p["cloud"],role,"bind")+selected(p["cloud"],role,"fit")
                    for t in tasks:
                        if t["work"]["measure"]:
                            root=job/"tasks"/t["id"]; result=read(root/"operator.json")
                            key=class_key(t,rt["keys"],p["cloud"])
                            for suffix,v in measured_rates(t,root,result).items():measured[key+suffix]=v
                publish(term,{"status":"COMPLETE" if ok else "INCOMPLETE","role":role,"node":claim["node"],
                    "gpu_idle":p["scope"]=="physical","released_unix":time.time(),"elapsed_to_local_release":elapsed,
                    "hourly_price":node["hourly_price"],"physical_host_ref":node["physical_host_ref"],"currency":p["currency"],"estimated_compute_cost":elapsed*node["hourly_price"]/3600,
                    "provider_final_bill":None,"rates":measured,"environment":rt.get("keys"),
                    "cache_packet":read(job/"cache-packet.json") if (job/"cache-packet.json").exists() else None,
                    "incoming":read(job/"incoming-receipt.json") if (job/"incoming-receipt.json").exists() else None,
                    "bind":read(job/"ready.json") if (job/"ready.json").exists() else None})
            if marker.exists() and read(marker)==holder:marker.unlink();sync_dir(marker.parent)
            if a.packet:
                return pack(job,"return",claim,a.packet)
            return read(term)
        phase=a.phase
        publish(job/(phase+"-intent.json"),{"phase":phase,"node":claim["node"],"at":time.time()})
        try:
            if phase=="cache":
                disk=shutil.disk_usage(a.persist)
                floor=p["cloud"].get("minimum_free_bytes")
                check(floor is None or (type(floor) is int and disk.free>=floor>0),"persistent store below signed reservation")
                publish(job/"storage.json",{"free_bytes":disk.free,"minimum_free_bytes":floor})
                if any(not t["work"]["measure"] for t in selected(p["cloud"],role,phase)):
                    check(a.rates is not None,"full 26B tasks require the original rate return for this host")
                    from pair import read_plan
                    old=read_plan(Path(a.rates[0]),a.rates[1])
                    check(old["scope"]==p["scope"]=="physical" and all(old["nodes"][role]["identity"]["gpu"][k]==node["identity"]["gpu"][k]
                          for k in ("name","sm","driver")), "smoke and current physical GPU class differ")
                    source,rr=receive(Path(a.rates[2]),a.rates[3],old,role,"return",None)
                    end=source["terminal"]
                    check(end["status"]=="COMPLETE" and end["rates"],"previous node did not finish a device smoke")
                    publish(job/"rate-source.json",{"packet":rr,"measured_node":end["node"],"environment":end["environment"],"measured":end["rates"]})
                    budget(a,p,job,claim,{"keys":end["environment"]},"preflight")
                envs,keys,model=environment(a,p,job,deadline,stop,helper)
                runtime={"envs":{k:str(v) for k,v in envs.items()},"keys":keys,"model":str(model)}
                publish(job/"runtime.json",runtime)
            else:runtime=read(job/"runtime.json")
            if phase=="bind":
                check(a.peer is not None,"supply the opposite cache packet and external digest")
                incoming=job/"incoming"/peer
                _,rr=receive(Path(a.peer[0]),a.peer[1],p,peer,"cache",incoming)
                attach(incoming,job,local_tasks(peer,"cache"))
                publish(job/"incoming-receipt.json",rr)
            if phase=="fit":
                check(a.peer is not None and sha(Path(a.peer[0]))==a.peer[1],"wrong peer ready file")
                ours=read(job/"ready.json");theirs=read(Path(a.peer[0]))
                check(theirs=={**ours,"role":peer,"node":p["nodes"][peer]["identity"]},"peer did not bind identical caches and donors")
            budget(a,p,job,claim,runtime,phase)
            out=run_tasks(a,p,job,role,selected(p["cloud"],role,phase),runtime,deadline,stop,helper)
            if phase=="cache":
                check(a.packet,"cache phase needs a new outgoing packet path")
                r=pack(job,"cache",claim,a.packet)
                publish(job/"cache-packet.json",r); return r
            if phase=="bind":
                cache={role:read(job/"cache-packet.json")["archive_sha256"],
                      peer:read(job/"incoming-receipt.json")["archive_sha256"]}
                v={"run":p["run"],"pair_sha256":p["_sha"],"role":role,"node":node["identity"],
                   "packets":cache,"index":out["bind"]["artifacts"]["result/cache-index.json"]}
                publish(job/"ready.json",v)
                return {"ready_sha256":sha(job/"ready.json"),"file":str(job/"ready.json")}
            publish(job/"fit-complete.json",out)
            return {"status":"EVALUATED","role":role,"tasks":list(out)}
        except BaseException as e:
            publish(job/(phase+"-failure.json"),{"error":repr(e),"at":time.time()})
            raise
