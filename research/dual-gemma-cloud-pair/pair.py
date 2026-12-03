"""Issue, run and read the two physical one-GPU topology without renting either host."""
import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import re
import signal
import sys
import threading
import time
from types import SimpleNamespace

HERE = Path(__file__).resolve().parent
OP = HERE.parent / "operator"
if not OP.is_dir():
    OP = HERE.parent / "dual-gemma-cloud"
sys.path.insert(0,str(OP))

import cloud_operator as original
from cloud_common import check, locked, positive, publish, read, safe_id, within
from cloud_stage import sha
from pair_owner import ceiling, fixture_node, inspect, locate, stage, host_dir, remaining
from pair_transfer import ROLES, attach, local_tasks, receive

FILES = ("pair.py","pair_owner.py","pair_transfer.py","pair_relay.py")
SCHEMA = "galatea.gemma.two-physical-hosts.v1"


def code():
    return {n:sha(HERE/n) for n in FILES}


def check_roles(nodes,scope,expected_card=None):
    check(set(nodes)==set(ROLES) and scope in ("physical","cpu_fixture"),"invalid scope or roles")
    for field in ("physical_host_ref",):
        check(len({safe_id(n[field]) for n in nodes.values()})==2,"two distinct owner-registered physical hosts required")
    for field in ("host_sha256","boot_sha256"):
        values=[n["identity"][field] for n in nodes.values()]
        check(len(set(values))==2 and all(re.fullmatch(r"[a-f0-9]{64}",v) for v in values),"host or boot is not independent")
    cards=[n["identity"]["gpu"] for n in nodes.values()]
    check(len({c["uuid"] for c in cards})==2 and len({(c["name"],c["sm"],c["driver"]) for c in cards})==1,
          "both machines need distinct GPUs of identical SKU and driver")
    for role,n in nodes.items():
        c=n["identity"]["gpu"]
        check(type(c["inventory_index"]) is int and c["inventory_index"]>=0 and
              all(positive(n[k]) for k in ("hourly_price","max_cost","max_seconds","return_reserve_seconds")) and
              type(n["exchange_allowance_seconds"]) in (int,float) and math.isfinite(n["exchange_allowance_seconds"]) and
              0<=n["exchange_allowance_seconds"]<ceiling(n)-n["return_reserve_seconds"],"invalid allocation or price")
        if scope=="physical":
            original.check_expected_card(c, expected_card or {})
            check("RTX PRO 6000 Blackwell" in c["name"] and c["sm"]=="12.0" and c["capacity_mib"]>=94000
                  and c["uuid"].lower().startswith("gpu-"),"expected registered 96GB RTX PRO 6000 Blackwell")
        else:
            check(n["identity"]==fixture_node(role),"wrong synthetic device")


def graph(cloud):
    original.validate(cloud)
    wanted={"bind":"cpu","score-a":"cpu","score-b":"cpu","compare":"cpu"}
    for role in ROLES:
        for t in local_tasks(role,"cache")+local_tasks(role,"return")[1:]:
            wanted[t]=role
    jobs=[t for w in cloud["waves"] for t in w]
    check({t["id"]:t["device"] for t in jobs}==wanted,"need the entire registered Stage 1 business graph")
    for t in jobs:
        check(t["argv"][:4]==["{python}","-B","{bundle}/channels/bridge_campaign.py",t["id"].split("-")[0]],
              "expected the registered campaign executable")


def read_plan(path,expected):
    raw=path.read_bytes()
    check(hashlib.sha256(raw).hexdigest()==expected,"pair plan external digest mismatch")
    p=json.loads(raw)
    check(p["schema"]==SCHEMA and p["tools"]==code(),"pair source or schema changed")
    cloud=p.pop("original_job_utf8").encode("utf-8")
    check(hashlib.sha256(cloud).hexdigest()==p["original_job_sha256"],"original job was changed")
    p["cloud"]=json.loads(cloud)
    names=p["reviewers"]
    check(len(names)==2 and len({safe_id(x) for x in names})==2,"two preregistered reviewer identities required")
    graph(p["cloud"])
    check(p["scope"]==p["cloud"]["scope"] and p["currency"].strip(),"wrong job scope or currency")
    safe_id(p["run"]);check_roles(p["nodes"],p["scope"],p["cloud"].get("expected_card"))
    p["_sha"]=expected
    return p


def issue(a):
    b=a.job.read_bytes()
    check(hashlib.sha256(b).hexdigest()==a.job_sha,"unexpected original signed job")
    c=json.loads(b);graph(c); n=read(a.nodes)
    check_roles(n["nodes"],c["scope"],c.get("expected_card"))
    names=n["reviewers"]
    check(isinstance(names,list) and len(names)==2 and len({safe_id(x) for x in names})==2,"two distinct registered reviewers required")
    check(isinstance(n["currency"],str) and bool(n["currency"].strip()),"missing currency")
    out={"schema":SCHEMA,"scope":c["scope"],"run":safe_id(a.run),"original_job_utf8":b.decode(),
         "original_job_sha256":a.job_sha,"tools":code(),"currency":n["currency"],"reviewers":names,"nodes":n["nodes"]}
    publish(a.out,out)
    return {"plan_sha256":sha(a.out),"file":str(a.out)}


def verify_bundle(bundle,plan):
    for name,h in plan["cloud"]["files"].items():
        check(sha(within(bundle,name))==h,"different business release member "+name)


def validate_task(root,t,p,role):
    name=t["id"]; d=root/"tasks"/name
    sig=read(d/"dispatch.json");o=read(d/"operator.json"); guard=read(d/"program-guard.json")
    uuid=p["nodes"][role]["identity"]["gpu"]["uuid"] if role else None
    check(sig["task"]==name and sig["role"]==t["device"] and sig["assigned_uuid"]==uuid and
          o["status"]=="COMPLETE" and o["exit_code"]==0 and guard["status"]=="EXIT" and
          guard["settled"] and guard["exit_code"]==0 and sha(d/t["receipt"])==o["receipt_sha256"],
          "unexpected dispatch, guard or task result "+name)
    for artifact in t.get("artifacts",[]):
        check(sha(d/artifact)==o["artifacts"][artifact],"changed physical artifact")
    if role and p["scope"]=="physical":
        g=read(d/"gpu.json")
        check(g["status"]=="COMPLETE" and g["uuid"].lower().removeprefix("gpu-")==uuid.lower().removeprefix("gpu-")
              and g["sm"]==[12,0] and g["probe_result"]==5 and g["logical_device"]==0,"physical GPU proof mismatch")


def grade(a,p):
    check(a.reader in p["reviewers"],"reader not in the trusted signed plan")
    out=a.out.resolve();out.mkdir(parents=True,exist_ok=False)
    tasks={t["id"]:t for w in p["cloud"]["waves"] for t in w}
    packets={}; ends={}; bound={}
    for role in ROLES:
        for kind in ("cache","return"):
            f,h=getattr(a,role+"_"+kind)
            target=out/"incoming"/(role+"-"+kind)
            m,rr=receive(Path(f),h,p,role,kind,target)
            packets[(role,kind)]=rr
            if kind=="return":
                end=m["terminal"]
                check(end==read(target/"terminal.json") and end["status"]=="COMPLETE" and
                      end["gpu_idle"]==(p["scope"]=="physical"),"unsettled node or incomplete business outcome")
                ends[role]=end
                validate_task(target,tasks["bind"],p,None)
                bound[role]=sha(target/"tasks/bind/result/cache-index.json")
                names=local_tasks(role,"return")[1:]
            else:names=local_tasks(role,"cache")
            for name in names: validate_task(target,tasks[name],p,role)
            attach(target,out,names)
    hashes={r:packets[(r,"cache")]["archive_sha256"] for r in ROLES}
    check(bound["source"]==bound["receiver"],"two nodes did not bind the same donor index")
    for role,peer in (ROLES,tuple(reversed(ROLES))):
        e=ends[role]
        check(e["cache_packet"]["archive_sha256"]==hashes[role] and e["incoming"]["archive_sha256"]==hashes[peer]
              and e["bind"]=={"role":role,"node":p["nodes"][role]["identity"],"run":p["run"],
                              "pair_sha256":p["_sha"],"index":bound[role],"packets":hashes},
              "returned exchange receipts do not match these four packets")
    args=SimpleNamespace(bundle=a.bundle,persist=out,run=p["run"],fixture_source=out)
    stop=threading.Event()
    def helper(argv,**kw):
        if a.fixture_imports:
            env=kw["env"].copy();env["PYTHONPATH"]=str(a.fixture_imports)+os.pathsep+env.get("PYTHONPATH","")
            kw["env"]=env
        return original.guarded(argv,fixture=True,lockfd=(),stop=stop,**kw)
    scores={}
    for name in ("bind","score-a","score-b","compare"):
        t=tasks[name]
        result=original.perform(t,job=out,args=args,plan=p["cloud"],envs={"packed":sys.executable},
            keys={"packed":"offline"},model=out,hw={},helper=helper,deadline=time.monotonic()+t["timeout_seconds"],stop=stop)
        check(result["status"]=="COMPLETE","offline "+name+" failed; inspect the retained business result")
        if name=="bind":
            check(result["artifacts"]["result/cache-index.json"]==bound["source"],"original donor index did not reproduce")
        else:scores[name]=result["receipt_sha256"]
    costs={r:{k:ends[r][k] for k in ("estimated_compute_cost","elapsed_to_local_release","hourly_price","provider_final_bill","physical_host_ref")} for r in ROLES}
    summary={"status":"SCORED","scope":p["scope"],"reviewers":p["reviewers"],"reader":safe_id(a.reader),"run":p["run"],"pair_sha256":p["_sha"],
             "cache_index_sha256":bound["source"],"scores":scores,"artifacts":{r:{k:packets[(r,k)] for k in ("cache","return")} for r in ROLES},
             "cache_exchange_archive_bytes":sum(packets[(r,"cache")]["archive_bytes"] for r in ROLES),
             "network_time_seconds":None,"currency":p["currency"],"costs":costs,
             "estimated_compute_total":sum(n["estimated_compute_cost"] for n in costs.values()),"provider_final_total":None}
    publish(out/"grade.json",summary)
    return {"grade_sha256":sha(out/"grade.json"),"scores":scores}


def run(a,p):
    """Keep the original per-GPU lock across transfer waits and both observed role receipts."""
    d=a.exchange.resolve()/p["run"]
    d.mkdir(parents=True,exist_ok=True)
    role=a.role;peer=next(r for r in ROLES if r!=role)
    node=p["nodes"][role]; job=locate(p,role,a.persist)
    lock=host_dir(p,role,a.persist)/(safe_id(node["identity"]["gpu"]["uuid"])+".lock")
    cancelled=threading.Event();a._cancel=cancelled
    def sent(kind,payload):
        notice={"run":p["run"],"plan_sha256":p["_sha"],"role":role,"kind":kind,"payload":payload}
        publish(d/(role+"-"+kind+".json"),notice)
    def wait(kind):
        claim=read(job/"claim.json")
        path=d/(peer+"-"+kind+".json")
        while not path.is_file():
            check(not cancelled.is_set(),"owner cancelled during exchange")
            check(not(d/(peer+"-failure.json")).is_file(),"peer reported failure; keep physical returns")
            left=remaining(claim,node)
            check(left>0,"peer exchange timed out within owner's signed allowance")
            time.sleep(min(.5,left))
        msg=read(path)
        check((msg["run"],msg["plan_sha256"],msg["role"],msg["kind"])==(p["run"],p["_sha"],peer,kind),"foreign notice")
        return msg["payload"]
    with locked(lock) as held:
        a._device_lock=held
        check(not job.exists(),"attempt already consumed; recover the original return")
        for kind in ("cache","ready","failure","return"):
            check(not(d/(role+"-"+kind+".json")).exists(),"own exchange names already consumed")
        a.phase="cache";a.packet=d/(role+"-cache.tar")
        old={sig:signal.signal(sig,lambda *_:cancelled.set()) for sig in (signal.SIGTERM,signal.SIGINT)}
        try:
            cache=stage(a,p);sent("cache",cache)
            got=wait("cache");check(not cancelled.is_set(),"owner cancelled");a.phase="bind";a.peer=[d/(peer+"-cache.tar"),got["archive_sha256"]]
            ready=stage(a,p)
            # The small original ready file travels separately from its transfer signal.
            from cloud_common import publish_bytes
            data=d/(role+"-ready-proof.json")
            publish_bytes(data,Path(ready["file"]).read_bytes())
            sent("ready",{"sha256":ready["ready_sha256"]})
            got=wait("ready");check(not cancelled.is_set(),"owner cancelled");a.phase="fit";a.peer=[d/(peer+"-ready-proof.json"),got["sha256"]]
            stage(a,p)
        except BaseException as exc:
            sent("failure",{"message":str(exc)})
            raise
        finally:
            if (job/"claim.json").is_file():
                a.phase="release";a.packet=d/(role+"-return.tar")
                r=stage(a,p);sent("return",r)
            for sig,handler in old.items():signal.signal(sig,handler)
        return r


def accounting(supplied,g):
    result={"currency":g["currency"],"quoted_costs_to_local_release":g["costs"],
            "provider_final_by_role":{r:None for r in ROLES},"provider_final_total":None,
            "public_egress_charge":None,"persistent_storage_charge":None,
            "cache_sent_bytes":{r:g["artifacts"][r]["cache"]["archive_bytes"] for r in ROLES},
            "cache_transfer_seconds":{r:None for r in ROLES}}
    if not supplied:return result
    path=Path(supplied[0])
    check(sha(path)==supplied[1],"wrong external accounting record")
    a=read(path)
    check((a["run"],a["pair_sha256"],a["currency"])==(g["run"],g["pair_sha256"],g["currency"]),"accounting from another run")
    result["external_accounting_sha256"]=supplied[1]
    for r,record in a.get("provider",{}).items():
        check(r in ROLES and record["physical_host_ref"]==g["costs"][r]["physical_host_ref"] and
              record["return_archive_sha256"]==g["artifacts"][r]["return"]["archive_sha256"] and
              positive(record["hourly_price"]) and record["hourly_price"]==g["costs"][r]["hourly_price"] and
              type(record["amount"]) in (float,int) and math.isfinite(record["amount"]) and record["amount"]>=0,
              "provider record has wrong priced allocation")
        result["provider_final_by_role"][r]=record["amount"]
    if all(v is not None for v in result["provider_final_by_role"].values()):
        result["provider_final_total"]=sum(result["provider_final_by_role"].values())
    for field in ("public_egress_charge","persistent_storage_charge"):
        if field in a:
            value=a[field]
            check(type(value) in (float,int) and math.isfinite(value) and value>=0,"invalid separate transport/storage charge")
            result[field]=value
    for r,record in a.get("cache_transfers",{}).items():
        check(r in ROLES and record["archive_sha256"]==g["artifacts"][r]["cache"]["archive_sha256"] and
              record["bytes"]==result["cache_sent_bytes"][r] and positive(record["seconds"]) and
              record["endpoint"]=="sender-start-to-recipient-ack-on-sender-clock","transfer measurement is unbound")
        result["cache_transfer_seconds"][r]=record["seconds"]
    return result

def parser():
    ap=argparse.ArgumentParser(description=__doc__)
    sub=ap.add_subparsers(dest="action",required=True)
    s=sub.add_parser("inspect");s.add_argument("--index",type=int,default=0);s.add_argument("--out",required=True,type=Path)
    s=sub.add_parser("issue")
    for k in ("job","nodes","out"):s.add_argument("--"+k,type=Path,required=True)
    for k in ("job-sha","run"):s.add_argument("--"+k,required=True)
    for action in ("node","run","grade"):
        s=sub.add_parser(action)
        for k in ("plan","bundle"):s.add_argument("--"+k,required=True,type=Path)
        s.add_argument("--plan-sha",required=True)
        s.add_argument("--fixture-imports",type=Path)
        if action in ("node","run"):
            s.add_argument("--role",choices=ROLES,required=True)
            if action=="node":s.add_argument("--phase",choices=("cache","bind","fit","release"),required=True)
            else:s.add_argument("--exchange",type=Path,required=True)
            s.add_argument("--persist",type=Path,required=True);s.add_argument("--elapsed-before",type=float)
            s.add_argument("--packet",type=Path);s.add_argument("--peer",nargs=2)
            s.add_argument("--rates",nargs=4);s.add_argument("--fixture-model",type=Path)
        else:
            s.add_argument("--reader",required=True);s.add_argument("--out",type=Path,required=True)
            for r in ROLES:
                for k in ("cache","return"):s.add_argument("--"+r+"-"+k,nargs=2,required=True)
    s=sub.add_parser("reconcile")
    s.add_argument("--grade",nargs=2,metavar=("FILE","SHA256"),action="append",required=True)
    s.add_argument("--accounting",nargs=2,metavar=("FILE","SHA256"))
    return ap


def main():
    a=parser().parse_args()
    if a.action=="inspect":
        publish(a.out,inspect(a.index));result={"file":str(a.out),"sha256":sha(a.out)}
    elif a.action=="issue":result=issue(a)
    elif a.action=="reconcile":
        check(len(a.grade)==2,"two independent reader packets required")
        g=[]
        for f,h in a.grade:
            check(sha(Path(f))==h,"wrong supplied grade");g.append(read(f))
        check(g[0]["reader"]!=g[1]["reader"] and all(x["status"]=="SCORED" for x in g),"two different readers required")
        for k in ("scope","run","pair_sha256","cache_index_sha256","scores","costs","currency","reviewers"):
            check(g[0][k]==g[1][k],"readers differ on "+k)
        check(set(g[0]["reviewers"])=={x["reader"] for x in g},"two registered readers must sign separately")
        for r in ROLES:
            for k in ("cache","return"):
                check(g[0]["artifacts"][r][k]["archive_sha256"]==g[1]["artifacts"][r][k]["archive_sha256"],"different original packets")
        result={"status":"AGREED","scope":g[0]["scope"],"readers":[x["reader"] for x in g],"scores":g[0]["scores"],"billing":accounting(a.accounting,g[0])}
    else:
        p=read_plan(a.plan,a.plan_sha);a.bundle=a.bundle.resolve(strict=True)
        if not(a.action=="node" and a.phase=="release"):verify_bundle(a.bundle,p)
        if a.fixture_imports:check(p["scope"]=="cpu_fixture","physical path cannot use fixture imports")
        if a.action=="grade":result=grade(a,p)
        else:
            a.persist=a.persist.resolve(strict=True)
            check(a.persist.is_dir() and (p["scope"]=="cpu_fixture" or not a.fixture_model),"invalid node root or fixture model")
            if a.action=="node" and p["scope"]=="physical":
                check(a.phase=="release","use run to hold the original device lock across all paid phases")
            if a.action=="run":
                check(a.elapsed_before is not None and math.isfinite(a.elapsed_before) and a.elapsed_before>=0,"supply actual elapsed billing seconds")
                result=run(a,p)
            elif a.phase=="cache":
                check(a.elapsed_before is not None and math.isfinite(a.elapsed_before) and a.elapsed_before>=0
                      and a.packet and not a.packet.exists(),"supply actual elapsed billing seconds and a fresh cache path")
                result=stage(a,p)
            else:result=stage(a,p)
    print(json.dumps(result,sort_keys=True,ensure_ascii=False))


if __name__=="__main__":
    main()
