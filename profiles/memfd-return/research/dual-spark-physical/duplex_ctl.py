"""Two-session control plane. A missing reply consumes its attempt and stops both peers."""
import argparse
import asyncio
import contextlib
import os
from pathlib import Path
import signal
import sys
from uuid import uuid4
if __name__ == "__main__":
    sys.path.insert(0,str(Path(__file__).resolve().parent))
from duplex_contract import (Fence, MAX_LINE, ROLES, TAG, certificate, envelope, fields, hexd, identity,
                             clock_bound, clock_interval, digest, leases, member, need, parse, put, raw, read_pin,
                             stamp, validate_physical_source)


class Client:
    def __init__(self,role,argv,root):
        self.role,self.argv,self.root=role,argv,root
        self.proc=None

    async def connect(self,verb):
        self.log=(self.root/(self.role+"-"+verb+".stderr")).open("xb")
        try:
            self.proc=await asyncio.create_subprocess_exec(*self.argv(self.role,verb),stdin=asyncio.subprocess.PIPE,
                stdout=asyncio.subprocess.PIPE,stderr=self.log,limit=MAX_LINE,start_new_session=True)
        finally:
            self.log.close()

    async def send(self,obj):
        data=raw({**obj,"role":self.role})
        need(self.proc is not None and len(data)<=MAX_LINE,"control transport or size")
        self.proc.stdin.write(data)
        await asyncio.wait_for(self.proc.stdin.drain(),3)

    async def receive(self):
        data=await self.proc.stdout.readline()
        need(data and data.endswith(b"\n") and len(data)<=MAX_LINE,"lost or incomplete "+self.role+" ACK")
        return parse(data)

    async def close(self,timeout=30):
        if self.proc is None: return {"spawned":False,"exit":None}
        if self.proc.stdin:
            self.proc.stdin.close()
        try:
            code=await asyncio.wait_for(self.proc.wait(),timeout)
            return {"spawned":True,"pid":self.proc.pid,"exit":code,"waited":True}
        except TimeoutError:
            # This terminates only the local Cedar client. Remote clearance remains a separate fact.
            with contextlib.suppress(ProcessLookupError): os.killpg(self.proc.pid,signal.SIGKILL)
            code=await self.proc.wait()
            return {"spawned":True,"pid":self.proc.pid,"exit":code,"waited":True,"forced_local_client":True}


async def concurrent(coros):
    jobs=[asyncio.create_task(coro) for coro in coros]
    try: return await asyncio.gather(*jobs)
    finally:
        for task in jobs:
            if not task.done(): task.cancel()
        await asyncio.gather(*jobs,return_exceptions=True)


def check_pair(stage,replies,scope,issue,authority=None):
    for r in ROLES: fields(replies[r],scope=scope)
    a,b=[replies[r]["data"] for r in ROLES]
    if stage=="ready":
        for role,data in zip(ROLES,(a,b)):
            fields(data,registered_host=role,source_verified=True)
        return
    if stage=="register":
        for role,data in zip(ROLES,(a,b)):
            fields(data,registration_sha256=issue["registration_sha256"],peer_role="B" if role=="A" else "A")
            hexd(data["evidence_sha256"])
        return
    if stage=="finish":
        for data in (a,b): fields(data,settled=True)
        return
    kind=next(s["kind"] for s in issue["stages"] if s["id"]==stage)
    for x in (a,b):
        fields(x,kind=kind)
        hexd(x["evidence_sha256"])
    if issue.get("stage_transport")=="sealed_memfd" and kind!="capture":
        from w02_evidence import EXPECTED
        n=EXPECTED[kind]
        fields(a,stage_events=n,sealed_fd_transfers=n)
        fields(b,stage_events=n,wire_event_pairs_sha256=hexd(a["wire_event_pairs_sha256"]))
        if kind in ("a4_small","a4_large"):
            overlaps=a["actual_overlap_ns"]
            need(len(overlaps)==2 and all(type(x) is int and x>=0 for x in overlaps.values()),"missing A clock intersections")
        if kind=="a4_large":
            fields(b,source_controls=a["source_controls"])
            for role_data in (a,b): hexd(role_data["source_journal_sha256"])
    if kind=="capture":
        from duplex_evidence import capture_authority
        capture_authority(replies,issue)
    elif kind=="mount30":
        ref=authority["catalogue"]["captures"][1]
        fields(a,payload_sha256=ref["sha256"],payload_bytes=ref["bytes"])
        for k in ("transfer_id","payload_sha256","payload_bytes","layer_map_sha256","event_version"):
            need(a[k] and a[k]==b[k],"mount cross-node discrepancy: "+k)
        hexd(a["payload_sha256"]); hexd(a["layer_map_sha256"])
        fields(a,layers=30,consumed=True,gpu_fenced=True)
        fields(b,layers=30,independently_encoded=True)
    elif kind=="focus_retract":
        for k in ("focus_id","event_transfer_id","retract_id","retract_ack"):
            need(a[k] and a[k]==b[k],"focus/retraction correlation: "+k)
        need(len({a[k] for k in ("focus_id","event_transfer_id","retract_id","retract_ack")})==4,"reused cue identity")
        fields(a,active_mount_revoked=True,late_return_rejected=True)
        fields(b,index_revoked=True,cue_registered_as_event=False)
    else:
        for k in ("completed_digest","payload_bytes","warm_completed","cold_completed"):
            need(a[k]==b[k],"A4 independent peer receipts differ: "+k)
        need(a["warm_completed"]>=100 and a["cold_completed"]>=1,"incomplete A4 thermal denominators")
        hexd(a["completed_digest"])
        if scope=="physical" or "a4" in issue:
            need(a["reverse_pair_digest"]==b["reverse_pair_digest"] and a["reverse_returned"]==b["reverse_returned"],
                 "reverse peer receipts differ")
            hexd(a["reverse_pair_digest"])
            need(a["reverse_solo_warm"]>=issue["a4"]["minimum_solo_warm_per_direction"],"short reverse warm population")
        cap=authority["catalogue"]["captures"][0 if kind=="a4_small" else 1]
        need(type(a["payload_bytes"]) is int and a["payload_bytes"]==cap["bytes"]>0,"physical payload size")


async def run_job(root,issue,binding,blobs,iq,argv,*,scope="physical",pulse_seconds=2):
    _,start,end=leases(issue,binding,blobs,iq)
    fence=Fence(start,end,issue["return_reserve_seconds"])
    need(fence.live()>=issue["minimum_start_seconds"],"insufficient start intersection")
    root.mkdir(mode=0o700,exist_ok=False)
    session=uuid4().hex
    env=envelope(binding,blobs,session)
    put(root/"once.json",{"session":session,"ticket":TAG,"scope":scope,"issue_sha256":iq,
                          "binding":binding,"common_utc":start.isoformat(),"common_until":end.isoformat(),**stamp()})
    clients={r:Client(r,argv,root) for r in ROLES}
    started=set()
    completed=[]
    error=None
    pulse=None
    previous={}
    authority=None
    partial={}
    outcome="interrupted"
    interrupted=asyncio.Event()
    loop=asyncio.get_running_loop()
    for sig in (signal.SIGTERM,signal.SIGINT): loop.add_signal_handler(sig,interrupted.set)

    async def hello(role):
        await clients[role].connect("serve")
        started.add(role)

    async def heartbeats():
        while True:
            await asyncio.sleep(pulse_seconds)
            try:
                await concurrent(clients[r].send({"action":"pulse","session":session}) for r in started)
            except Exception:
                interrupted.set()
                return

    async def clocks(phase):
        nonce=uuid4().hex
        async def sample(role):
            before=stamp()
            client=clients[role]
            await client.send({"session":session,"action":"clock","stage_nonce":nonce,"before_stage":phase})
            observation=await client.receive()
            after=stamp()
            put(root/("clock-"+phase+"-"+role+".json"),{"sent":before,"received":after,"observation":observation})
            fields(observation,**identity(role,binding,session,iq),scope=scope,action="clock",before_stage=phase,
                   stage_nonce=nonce)
            bare={k:v for k,v in observation.items() if k!="receipt_sha256"}
            fields(observation,receipt_sha256=digest(raw(bare)))
            return clock_interval(before,observation,after)
        bound=issue["max_clock_error_ms"]
        samples=await asyncio.wait_for(concurrent(sample(r) for r in ROLES),min(fence.live()-fence.reserve,bound/1000))
        report=clock_bound(dict(zip(ROLES,samples)),bound)
        put(root/("clock-bound-"+phase+".json"),report)
        need(report["pass"],"cross-host UTC or its observation interval exceeds bound")

    async def both(stage,limit,**payload):
        need(not os.path.lexists(root/"STOP"),"controller STOP")
        limit=min(limit,fence.live()-fence.reserve)
        stage_nonce=uuid4().hex
        request={"action":stage,"stage_nonce":stage_nonce,"session":session,**payload}
        put(root/("intent-"+stage+".json"),{**request,"scope":scope,**stamp()})
        async def one(r):
            await clients[r].send(request)
            receipt=await clients[r].receive()
            # Save negative, partial or misbound responses verbatim as evidence.
            put(root/(stage+"-"+r+".json"),receipt)
            fields(receipt,**identity(r,binding,session,iq),action=stage,stage_nonce=stage_nonce,scope=scope,ok=True)
            return receipt
        async def watch():
            while not interrupted.is_set() and not os.path.lexists(root/"STOP"):
                fence.live()
                await asyncio.sleep(.1)
            raise InterruptedError("control STOP or lost peer heartbeat")
        pair=asyncio.create_task(concurrent(one(r) for r in ROLES))
        monitor=asyncio.create_task(watch())
        try:
            done,_=await asyncio.wait((pair,monitor),timeout=limit,return_when=asyncio.FIRST_COMPLETED)
            if monitor in done: monitor.result()
            if pair not in done: raise TimeoutError("unacknowledged "+stage)
            replies=dict(zip(ROLES,pair.result()))
            certificate(replies,binding,session,iq,stage)
            check_pair(stage,replies,scope,issue,authority)
            return replies
        finally:
            for task in (pair,monitor):
                if not task.done(): task.cancel()
            await asyncio.gather(pair,monitor,return_exceptions=True)

    async def collect(role):
        client=Client(role,argv,root)
        try:
            await client.connect("readback")
            await client.send({"session":session,"action":"readback","envelope":env})
            result=await asyncio.wait_for(client.receive(),60)
            fields(result,**identity(role,binding,session,iq),scope=scope,action="readback")
            hexd(result["archive"]["sha256"])
            return result
        except Exception as e:
            return {"action":"readback","role":role,"state":"UNKNOWN","error":repr(e)}
        finally:
            await client.close(5)

    try:
        await asyncio.wait_for(concurrent(hello(r) for r in ROLES),min(20,fence.live()-fence.reserve))
        pulse=asyncio.create_task(heartbeats())
        previous=await both("ready",max(1,min(180,fence.live()-fence.reserve)),envelope=env)
        await clocks("register")
        previous=await both("register",issue["register_timeout_seconds"],previous=previous)
        for stage in issue["stages"]:
            if fence.live()<stage["min_remaining_seconds"]:
                outcome="boundary_stop"
                break
            await clocks(stage["id"])
            previous=await both(stage["id"],stage["timeout_seconds"],previous=previous,capture=authority)
            if stage["kind"]=="capture":
                from duplex_evidence import capture_authority
                authority=capture_authority(previous,issue)
                put(root/"capture-authority.json",authority)
            completed.append(stage["id"])
        else:
            outcome="complete"
        # Finishing commits a whole observed prefix; a missing final ACK remains unknown.
        await both("finish",max(1,min(120,fence.live()-fence.reserve)),outcome=outcome,completed=completed)
    except BaseException as exc:
        outcome="interrupted"
        error=repr(exc)
        put(root/"stop-intent.json",{"session":session,"completed":completed,"reason":error,**stamp()})
    finally:
        if pulse:
            pulse.cancel()
            await asyncio.gather(pulse,return_exceptions=True)
        if error:
            await asyncio.gather(*(clients[r].send({"action":"stop","session":session,"reason":error})
                                   for r in started),return_exceptions=True)
        waits=await asyncio.gather(*(clients[r].close(60) for r in ROLES),return_exceptions=True)
        for role,wait in zip(ROLES,waits):
            put(root/("client-wait-"+role+".json"),wait if isinstance(wait,dict) else {"error":repr(wait)})
        observations=await asyncio.gather(*(collect(r) for r in ROLES))
        for r,obs in zip(ROLES,observations):
            partial[r]=obs
            put(root/("readback-"+r+".json"),obs)
        for sig in (signal.SIGTERM,signal.SIGINT): loop.remove_signal_handler(sig)
    clear=all(o.get("clearance",{}).get("clear") is True for o in partial.values())
    consumed=None
    if scope=="physical" and "mount30" in completed:
        # A device may be idle even when an already acknowledged original is missing.
        try:
            receipt=parse((root/"mount30-A.json").read_bytes())
            fields(partial["A"]["consumer_readback"],verified=True,outer_sha256=digest(raw(receipt)),
                   files=receipt["data"]["consumer_originals"])
            consumed=True
        except (TypeError,KeyError,ValueError,OSError) as err:
            outcome="interrupted";consumed=False
            error=(error+"; " if error else "")+"A consumption readback: "+str(err)
    report={"ticket":TAG,"session":session,"scope":scope,"outcome":outcome,"completed_stages":completed,
            "error":error,"clear_observed_on_both":clear,"node_returns":partial,**stamp()}
    if scope=="physical": report["consumed"]=consumed
    put(root/"terminal.json",report)
    return report


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("mode",choices=("run",))
    p.add_argument("--ticket",choices=(TAG,),required=True)
    for k in ("issue","bindings","job-root"): p.add_argument("--"+k,type=Path,required=True)
    args=p.parse_args()
    iq=hexd(os.environ.get("DUPLEX_ISSUE_SHA256"))
    bq=hexd(os.environ.get("DUPLEX_BINDINGS_SHA256"))
    issue=parse(read_pin(args.issue,iq)); binding=parse(read_pin(args.bindings,bq))
    validate_physical_source(issue)
    for name in ("duplex_ctl.py","duplex_contract.py","duplex_evidence.py"):
        member(Path(__file__).resolve().parent,name,issue["files"]["physical/"+name])
    fields(binding,launcher="Cedar",launcher_thread=issue["launcher_thread"])
    client=Path(os.environ["DUPLEX_CEDAR_CLIENT"])
    need(client.is_absolute() and client.is_file() and not client.is_symlink() and os.access(client,os.X_OK),
         "Cedar transport executable required")
    read_pin(client,binding["cedar_client_sha256"])
    blob={r:read_pin(args.bindings.parent/binding["nodes"][r]["lease_file"],binding["nodes"][r]["lease_sha256"])
          for r in ROLES}
    argv=lambda r,v: [str(client),r,v,iq,bq]
    report=asyncio.run(run_job(args.job_root,issue,binding,blob,iq,argv))
    print(raw(report).decode(),end="")
    return 0 if report["outcome"] in ("complete","boundary_stop") and report["clear_observed_on_both"] else 1


if __name__=="__main__": sys.exit(main())

