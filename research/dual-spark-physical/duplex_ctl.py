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
            # This terminates only the local Codex client. Remote clearance remains a separate fact.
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
    from duplex_evidence import capture_authority, check_turn
    if kind == "live_capture":
        capture_authority(replies, issue)
    else:
        check_turn(replies, authority, issue)


async def run_job(root,issue,binding,blobs,iq,argv,*,scope="physical",pulse_seconds=2,edge_config=None,issue_path=None,bindings_path=None):
    need(scope == "local-cpu" or edge_config is not None,"physical run requires the original public edge")
    _,start,end=leases(issue,binding,blobs,iq)
    fence=Fence(start,end,issue["return_reserve_seconds"])
    need(fence.live()>=issue["minimum_start_seconds"],"insufficient start intersection")
    root.mkdir(mode=0o700,exist_ok=False)
    session=uuid4().hex
    env=envelope(binding,blobs,session)
    put(root/"once.json",{"session":session,"ticket":TAG,"scope":scope,"issue_sha256":iq,
                          "binding":binding,"common_utc":start.isoformat(),"common_until":end.isoformat(),**stamp()})
    clients={r:Client(r,argv,root) for r in ROLES}
    ids={r:identity(r,binding,session,iq) for r in ROLES}
    owner = None
    ingress = {}
    edge_exit = {"spawned":False}
    first_returns = {}
    edge_join = None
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

    finishing=False

    async def heartbeats():
        while True:
            await asyncio.sleep(pulse_seconds)
            try:
                await concurrent(clients[r].send({"action":"pulse","session":session}) for r in started)
            except Exception:
                if not finishing: interrupted.set()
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

    async def monitored(work, limit):
        async def watch():
            while not interrupted.is_set() and not os.path.lexists(root/"STOP"):
                fence.live()
                need(owner is None or owner.proc is None or owner.proc.returncode is None, "public edge producer exited")
                await asyncio.sleep(.05)
            raise InterruptedError("control STOP or lost peer heartbeat")
        task = asyncio.ensure_future(work)
        monitor = asyncio.create_task(watch())
        try:
            done,_ = await asyncio.wait((task,monitor),timeout=limit,return_when=asyncio.FIRST_COMPLETED)
            if monitor in done: monitor.result()
            if task not in done: raise TimeoutError("unacknowledged control operation")
            return task.result()
        finally:
            for job in (task,monitor):
                if not job.done(): job.cancel()
            await asyncio.gather(task,monitor,return_exceptions=True)

    async def both(stage,limit,**payload):
        need(not os.path.lexists(root/"STOP"),"controller STOP")
        limit=min(limit,fence.live()-fence.reserve)
        stage_nonce=uuid4().hex
        request={"action":stage,"stage_nonce":stage_nonce,"session":session,**payload}
        put(root/("intent-"+stage+".json"),{**request,"scope":scope,**stamp()})
        async def one(r):
            per_role = {**request, "edge":ingress[r]} if r in ingress and stage in ("live_capture","live_turn") else request
            await clients[r].send(per_role)
            receipt=await clients[r].receive()
            while receipt.get("action") == "edge_rpc":
                need(owner is not None and r in ingress and stage in ("live_capture","live_turn"), "source call outside business")
                await owner.answer(clients[r],receipt,ids[r],stage,stage_nonce,ingress[r])
                receipt=await clients[r].receive()
            # Save negative, partial or misbound responses verbatim as evidence.
            put(root/(stage+"-"+r+".json"),receipt)
            fields(receipt,**identity(r,binding,session,iq),action=stage,stage_nonce=stage_nonce,scope=scope,ok=True)
            return receipt
        replies = dict(zip(ROLES, await monitored(concurrent(one(r) for r in ROLES),limit)))
        certificate(replies,binding,session,iq,stage)
        check_pair(stage,replies,scope,issue,authority)
        return replies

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

    async def fetch_first(role):
        from duplex_return import receive
        from edge_return import first_witness
        first = partial[role]
        expected = {"archive_sha256":hexd(first["archive"]["sha256"]),
                    "first_clearance_sha256":hexd(first["first_clearance_sha256"])}
        out = root/"returns"/role
        out.mkdir(mode=0o700)
        c = Client(role,argv,out)
        try:
            await c.connect("fetch")
            await c.send({"session":session,"envelope":env,"action":"fetch",**expected})
            await receive(c.proc.stdout,out,ids[role],expected)
        finally:
            waited = await c.close(10)
            put(out/"fetch-client-wait.json",waited)
        fields(waited,waited=True,exit=0)
        facts,cap = first_witness(out,root,role,ids[role],first,scope)
        m = facts["delivery"]
        if m is not None:
            need(owner and owner.observed, "node has unbound edge input")
            fields(m, **parse((owner.root/"delivery"/(role+"-manifest.json")).read_bytes()))
        if role in ingress:
            need(m is not None and digest(raw(m)) == ingress[role]["sha256"], "first TAR lost confirmed role ingress")
        return facts,cap

    try:
        await asyncio.wait_for(concurrent(hello(r) for r in ROLES),min(20,fence.live()-fence.reserve))
        pulse=asyncio.create_task(heartbeats())
        previous=await both("ready",max(1,min(180,fence.live()-fence.reserve)),envelope=env)
        await clocks("register")
        previous=await both("register",issue["register_timeout_seconds"],previous=previous)
        if edge_config is not None and fence.live() >= issue["stages"][0]["min_remaining_seconds"]:
            from edge_owner import EdgeOwner
            owner = EdgeOwner(edge_config,root,issue,binding,iq,scope,issue_path,bindings_path)
            async def open_edge():
                await owner.start(session,previous)
                await owner.observe()
                return await owner.distribute(clients,previous,ids,concurrent)
            ingress = await monitored(open_edge(),fence.live()-fence.reserve)
        for stage in issue["stages"]:
            if fence.live()<stage["min_remaining_seconds"]:
                outcome="boundary_stop"
                break
            await clocks(stage["id"])
            if owner is not None:
                await monitored(owner.current(),fence.live()-fence.reserve)
            previous=await both(stage["id"],stage["timeout_seconds"],previous=previous,capture=authority)
            completed.append(stage["id"])
            if stage["kind"]=="live_capture":
                from duplex_evidence import capture_authority
                authority=capture_authority(previous,issue)
                put(root/"capture-authority.json",authority)
                if authority["control_sha256"] is None:
                    outcome="observed_no_event"
                    break
        else:
            outcome="complete"
        # Finishing commits a whole observed prefix; a missing final ACK remains unknown.
        finishing=True
        await both("finish",max(1,min(120,fence.live()-fence.reserve)),outcome=outcome,completed=completed)
    except BaseException as exc:
        outcome="interrupted"
        error=repr(exc)
        failure = {"session":session,"completed":completed,"reason":error,**stamp()}
        put(root/"stop-intent.json",failure)
        if edge_config is not None:
            with contextlib.suppress(FileExistsError): put(root/"STOP", failure)
    finally:
        if pulse:
            pulse.cancel()
            await asyncio.gather(pulse,return_exceptions=True)
        if error:
            await asyncio.gather(*(clients[r].send({"action":"stop","session":session,"reason":error})
                                   for r in started),return_exceptions=True)
        edge_closing = asyncio.create_task(owner.close()) if owner is not None else None
        waits=await asyncio.gather(*(clients[r].close(60) for r in ROLES),return_exceptions=True)
        for role,wait in zip(ROLES,waits):
            put(root/("client-wait-"+role+".json"),wait if isinstance(wait,dict) else {"error":repr(wait)})
        observations=await asyncio.gather(*(collect(r) for r in ROLES))
        for r,obs in zip(ROLES,observations):
            partial[r]=obs
            put(root/("readback-"+r+".json"),obs)
        if edge_closing is not None:
            try:
                edge_exit = await edge_closing
                need(edge_exit.get("exit") == 0 and edge_exit.get("known_core_exited") is True
                     and not edge_exit.get("forced") and not edge_exit.get("error"), "edge owner exit or Core clearance incomplete")
            except Exception as exc:
                if (owner.root/"exit.json").is_file():
                    edge_exit = parse((owner.root/"exit.json").read_bytes())
                    if (owner.seal_root/"EDGE-RETURN.json").is_file():
                        edge_exit["edge_return_sha256"] = digest((owner.seal_root/"EDGE-RETURN.json").read_bytes())
                elif owner.proc is not None:
                    edge_exit = {"spawned":True,"pid":owner.proc.pid,"exit":owner.proc.returncode}
                edge_exit["settlement_error"] = repr(exc)
                error = (error+"; " if error else "") + repr(exc)
                outcome = "interrupted"
        if edge_config is not None:
            (root/"returns").mkdir(mode=0o700)
            found = await asyncio.gather(*(fetch_first(r) for r in ROLES),return_exceptions=True)
            pair = {}
            for r, item in zip(ROLES,found):
                if isinstance(item,BaseException):
                    first_returns[r] = {"state":"UNKNOWN","error":repr(item)}
                    outcome = "interrupted"
                    error = (error+"; " if error else "") + r+" first TAR: "+repr(item)
                else:
                    first_returns[r], cap = item
                    if cap is not None: pair[r]=cap
            if edge_exit.get("edge_return_sha256"):
                try:
                    from edge_return import join
                    sealed_pin = edge_exit["edge_return_sha256"]
                    bound = parse((owner.run/"edge-binding.json").read_bytes())
                    fields(bound, ticket=TAG,scope="cpu" if scope=="local-cpu" else "physical")
                    if scope == "physical":
                        fields(bound,session=session,issue_sha256=iq,package_sha256=binding["package_sha256"],
                               register_sha256=owner.register)
                    else:
                        fields(bound,issue_sha256=None,package_sha256=None)
                    if set(pair)==set(ROLES): certificate(pair,binding,session,iq,"live_capture")
                    edge_join = join(owner.seal_root,sealed_pin,issue,bound["issue_sha256"],bound["session"],
                                     bound["package_sha256"],pair if set(pair)==set(ROLES) else None,owner.book,
                                     producer=owner.run)
                    edge_join.update(edge_scope=bound["scope"],edge_session=bound["session"],register_sha256=owner.register)
                except Exception as exc:
                    outcome = "interrupted"
                    error = (error+"; " if error else "") + "edge join: "+repr(exc)
            role_delivery = {}
            for role, fact in first_returns.items():
                audit = root/"edge-control"/"delivery"
                attempted = (audit/(role+"-0-intent.json")).is_file()
                ack = next((parse(p.read_bytes()) for p in audit.glob(role+"-*-return.json")
                            if parse(p.read_bytes()).get("kind") == "commit"), None)
                confirmed = False
                if ack and fact.get("delivery"):
                    original = fact["delivery"]
                    bare = {k:v for k,v in ack.items() if k != "receipt_sha256"}
                    confirmed = (ack.get("ok") is True and ack.get("role")==role and ack.get("session")==session
                                 and ack.get("receipt_sha256")==digest(raw(bare))
                                 and ack.get("pointer",{}).get("sha256")==digest(raw(original)))
                role_delivery[role] = {"attempted":attempted, "verified_commit_ack":confirmed,
                                      "local_commit_in_first_tar":None if fact.get("state")=="UNKNOWN" else bool(fact.get("delivery")),
                                      "state":"CONFIRMED" if confirmed else "UNKNOWN" if attempted else "NOT_ATTEMPTED"}
            put(root/"edge-pair.json",{"ticket":TAG,"session":session,"scope":scope,"exit":edge_exit,"edge":edge_join,
                "first_returns":first_returns,"role_delivery":role_delivery,"error":error})
        for sig in (signal.SIGTERM,signal.SIGINT): loop.remove_signal_handler(sig)
    clear=all(o.get("clearance",{}).get("clear") is True for o in partial.values())
    verified={}
    for role in ROLES:
        for phase in completed:
            try:
                ack=parse((root/(phase+"-"+role+".json")).read_bytes())
                witness=partial[role]["live_readback"][phase]
                fields(witness,outer_sha256=digest(raw(ack)),originals_sha256=ack["data"]["originals_sha256"])
                verified[role+"/"+phase]=True
            except (KeyError,ValueError,OSError,TypeError) as exc:
                verified[role+"/"+phase]=False
                error=(error+"; " if error else "")+role+"/"+phase+" readback: "+str(exc)
                outcome="interrupted"
    report={"ticket":TAG,"session":session,"scope":scope,"outcome":outcome,"completed_stages":completed,
            "error":error,"clear_observed_on_both":clear,"node_returns":partial,"local_originals_verified":verified,**stamp()}
    if edge_config is not None:
        report["edge_pair_sha256"] = digest((root/"edge-pair.json").read_bytes())
    put(root/"terminal.json",report)
    return report


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("mode",choices=("run",))
    p.add_argument("--ticket",choices=(TAG,),required=True)
    for k in ("issue","bindings","job-root","edge-config"): p.add_argument("--"+k,type=Path,required=True)
    args=p.parse_args()
    iq=hexd(os.environ.get("DUPLEX_ISSUE_SHA256"))
    bq=hexd(os.environ.get("DUPLEX_BINDINGS_SHA256"))
    issue=parse(read_pin(args.issue,iq)); binding=parse(read_pin(args.bindings,bq))
    validate_physical_source(issue)
    for name in ("duplex_ctl.py","duplex_contract.py","duplex_evidence.py","edge_owner.py","edge_channel.py","edge_return.py","duplex_return.py"):
        member(Path(__file__).resolve().parent,name,issue["files"]["physical/"+name])
    fields(binding,launcher="Codex",launcher_thread=issue["launcher_thread"])
    client=Path(os.environ["DUPLEX_CEDAR_CLIENT"])
    need(client.is_absolute() and client.is_file() and not client.is_symlink() and os.access(client,os.X_OK),
         "Codex transport executable required")
    read_pin(client,binding["cedar_client_sha256"])
    blob={r:read_pin(args.bindings.parent/binding["nodes"][r]["lease_file"],binding["nodes"][r]["lease_sha256"])
          for r in ROLES}
    argv=lambda r,v: [str(client),r,v,iq,bq]
    config = parse(read_pin(args.edge_config,hexd(os.environ.get("DUPLEX_EDGE_CONFIG_SHA256"))))
    config["bindings_sha256"] = bq
    report=asyncio.run(run_job(args.job_root,issue,binding,blob,iq,argv,edge_config=config,
                               issue_path=args.issue.resolve(),bindings_path=args.bindings.resolve()))
    print(raw(report).decode(),end="")
    return 0 if report["outcome"] in ("complete","boundary_stop","observed_no_event") and report["clear_observed_on_both"] else 1


if __name__=="__main__": sys.exit(main())

