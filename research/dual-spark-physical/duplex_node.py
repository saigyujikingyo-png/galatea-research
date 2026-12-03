"""The operator's one job agent. Its control stream accepts only this ticket's fixed operations."""
import argparse
import asyncio
import contextlib
import os
from pathlib import Path
import signal
import sys
import time
if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parent))
from duplex_contract import (JOB, PREP, TAG, ROLES, MAX_LINE, Fence, certificate, digest, fields,
                             identity, leases, need, parse, proc_birth, put, raw, read_pin, stamp,
                             unpack, now)


async def stdio():
    reader = asyncio.StreamReader(limit=MAX_LINE)
    loop = asyncio.get_running_loop()
    await loop.connect_read_pipe(lambda: asyncio.StreamReaderProtocol(reader), sys.stdin.buffer)
    return reader


def emit(msg):
    data = raw(msg)
    need(len(data) <= MAX_LINE, "control reply too large")
    sys.stdout.buffer.write(data)
    sys.stdout.buffer.flush()


async def serve(reader, emit_reply, ops, role, issue, binding, iq):
    first = parse(await asyncio.wait_for(reader.readline(), 15))
    fields(first, action="ready", role=role)
    env = first["envelope"]
    fields(env, binding=binding)
    blobs = unpack(env)
    documents, start, end = leases(issue, binding, blobs, iq)
    session = env["session"]
    ident = identity(role, binding, session, iq)
    fence = Fence(start, end, issue["return_reserve_seconds"])
    need(fence.live() >= issue["minimum_start_seconds"], "late ready")
    # A failed acquisition does not own the old session and must never clean up its process.
    ops.claim(ident, documents, blobs, fence)
    q = asyncio.Queue(maxsize=2)
    ingress = None
    station_authority = None
    stop = asyncio.Event()
    last_pulse = time.monotonic()
    reason = {"why": None}
    loop = asyncio.get_running_loop()

    def request_stop(label):
        if not stop.is_set():
            reason["why"] = label
            stop.set()

    async def receive():
        nonlocal last_pulse
        try:
            while line := await reader.readline():
                m = parse(line)
                fields(m, session=session, role=role)
                if m["action"] == "pulse":
                    last_pulse = time.monotonic()
                elif m["action"] == "clock":
                    phase=m["before_stage"]
                    need(phase in ("register",*(s["id"] for s in issue["stages"])),"unknown clock checkpoint")
                    ops.guard()
                    obs={**ident,"scope":ops.scope,"action":"clock","before_stage":phase,
                         "stage_nonce":m["stage_nonce"],**stamp()}
                    put(ops.job/("clock-"+phase+".json"),obs)
                    emit_reply({**obs,"receipt_sha256":digest(raw(obs))})
                elif m["action"] == "edge_rpc_reply":
                    need(station_authority is not None, "no current-source call in flight")
                    station_authority.receive(m)
                elif m["action"] == "stop":
                    request_stop("paired stop: " + str(m.get("reason",""))[:300])
                    return
                else:
                    q.put_nowait(m)
            request_stop("control channel EOF")
        except Exception as e:
            request_stop("control channel: " + repr(e))

    async def watchdog():
        while not stop.is_set():
            try:
                ops.guard()
                fence.live()
                need(time.monotonic() - last_pulse < 12, "controller heartbeat lost")
            except Exception as e:
                request_stop(str(e))
                return
            await asyncio.sleep(.35)

    async def protected(awaitable, limit):
        task = asyncio.create_task(awaitable)
        interrupt = asyncio.create_task(stop.wait())
        try:
            done, _ = await asyncio.wait((task, interrupt),timeout=min(limit, fence.live()-fence.reserve),
                                         return_when=asyncio.FIRST_COMPLETED)
            if interrupt in done:
                raise InterruptedError(reason["why"])
            if task not in done:
                raise TimeoutError("bounded node operation")
            return task.result()
        finally:
            for x in (task,interrupt):
                if not x.done(): x.cancel()
            await asyncio.gather(task,interrupt,return_exceptions=True)

    def reply(action, token, ok=True, **data):
        msg={**ident, "action":action,"stage_nonce":token,"ok":ok,"scope":ops.scope,**data}
        put(ops.job/("ack-"+action+".json"),msg)
        signed={**msg,"receipt_sha256":digest(raw(msg))}
        put(ops.job/("outer-"+action+".json"),signed)
        emit_reply(signed)
        return signed

    listeners=[asyncio.create_task(receive()),asyncio.create_task(watchdog())]
    for sig in (signal.SIGTERM,signal.SIGINT):
        loop.add_signal_handler(sig,request_stop,sig.name)
    acknowledged = {}
    completed = []
    action, stage_nonce = "ready", first["stage_nonce"]
    capture=None
    failed = None
    terminal_outcome = "interrupted"
    try:
        result=await protected(ops.prepare(), issue["register_timeout_seconds"])
        acknowledged[action]=reply(action,stage_nonce,data=result)
        for step in ("register",*[s["id"] for s in issue["stages"]],"finish"):
            m=await protected(q.get(),max(1,fence.live()-fence.reserve))
            if m["action"] == "edge_ingress":
                from edge_channel import accept
                need(step == "live_capture" and ingress is None, "unexpected or repeated edge delivery")
                action, stage_nonce = "edge_ingress", m["stage_nonce"]
                ingress = await protected(accept(m, q.get, emit_reply, ops.job, ident, ops.scope,
                    issue, binding, acknowledged["register"], ops.guard), fence.live()-fence.reserve)
                m = await protected(q.get(), fence.live()-fence.reserve)
            action, stage_nonce = m["action"],m["stage_nonce"]
            need(isinstance(stage_nonce,str) and len(stage_nonce)==32,"invalid call identity")
            if action=="finish":
                completion=m["outcome"]
                need((step=="finish" and completion=="complete") or
                     (step not in ("register","finish") and completion=="boundary_stop") or
                     (step=="live_turn" and completion=="observed_no_event" and
                      acknowledged["live_capture"]["data"]["counts"]["published_controls"]==0),"wrong finish boundary")
                fields(m,completed=completed)
                terminal_outcome=completion
                break
            need(action==step,"out-of-order, duplicated or unknown operation")
            previous="ready" if step=="register" else ("register" if not completed else completed[-1])
            cert=m["previous"]
            certificate(cert,binding,session,iq,previous)
            fields(cert[role],**acknowledged[previous])
            budget=({"min_remaining_seconds":issue["minimum_start_seconds"],
                     "timeout_seconds":issue["register_timeout_seconds"]} if step=="register"
                    else issue["stages"][len(completed)])
            need(fence.live() >= budget["min_remaining_seconds"],"insufficient remaining stage window")
            ops.guard()
            index=len(completed)
            if step!="register" and index>0:
                from duplex_evidence import capture_authority
                new=m["capture"]
                certificate(new["acks"],binding,session,iq,issue["stages"][0]["id"])
                need(new["acks"]==cert,"different paired capture barrier")
                actual=capture_authority(new["acks"],issue)
                need(raw(actual)==raw(new) and new["acks"][role]==acknowledged[issue["stages"][0]["id"]],
                     "different independent capture signature")
                need(capture is None or raw(actual)==raw(capture),"changed capture authority")
                need(actual["control_sha256"] is not None,"live_turn requires a published control")
                capture=actual
            else:
                need(m.get("capture") is None,"unexpected advance LOOK authority")
            # This intent consumes the operation even on cancellation between exec and ACK.
            request={**ident,"scope":ops.scope,"stage":step,"stage_nonce":stage_nonce,"previous":cert,
                     "until":end.isoformat(),"budget":budget,"capture":capture}
            if step != "register" and (ops.scope == "physical" or "edge_source_sha256" in issue):
                from edge_channel import POINTER, StationAuthority, contents
                need(ingress is not None and m.get("edge") == ingress, "missing role-local edge grant")
                manifest = parse(read_pin(ops.job/POINTER, ingress["sha256"]))
                contents(ops.job/"edge-input", manifest, issue)
                request["edge"] = ingress
                station_authority = StationAuthority(ops.job,request,emit_reply,ident)
            put(ops.job/("intent-"+step+".json"),request)
            async def operation():
                if station_authority is None:
                    return await ops.operation(step,request)
                task = asyncio.create_task(ops.operation(step,request))
                watch = asyncio.create_task(station_authority.serve())
                try:
                    done,_ = await asyncio.wait((task,watch),return_when=asyncio.FIRST_COMPLETED)
                    if watch in done:
                        watch.result()
                        raise InterruptedError("station source responder stopped")
                    result = task.result()
                    station_authority.settled(result)
                    return result
                finally:
                    for item in (task,watch):
                        if not item.done(): item.cancel()
                    await asyncio.gather(task,watch,return_exceptions=True)
            try:
                result=await protected(operation(),budget["timeout_seconds"])
            finally:
                station_authority = None
            ops.guard()
            fence.live()
            acknowledged[step]=reply(step,stage_nonce,data=result)
            if step!="register": completed.append(step)
    except BaseException as e:
        failed=repr(e)
        # Inform the partner through the coordinator before waiting for local cleanup.
        with contextlib.suppress(Exception):
            emit_reply({**ident,"action":action,"stage_nonce":stage_nonce,"scope":ops.scope,"ok":False,"error":failed})
    finally:
        for task in listeners: task.cancel()
        await asyncio.gather(*listeners,return_exceptions=True)
        for sig in (signal.SIGTERM,signal.SIGINT): loop.remove_signal_handler(sig)
        finish={"outcome":terminal_outcome,"completed":completed,"error":failed,**stamp()}
        try:
            settlement=await ops.settle(finish)
        except BaseException as e:
            settlement={"settled":False,"error":repr(e)}
        put(ops.job/"node-terminal.json",{**ident,**finish,"settlement":settlement})
        try:
            await ops.archive()
        except BaseException as e:
            settlement={**settlement,"settled":False,"archive_error":repr(e)}
        if failed is None and settlement.get("settled") is True:
            reply("finish",stage_nonce,data=settlement,outcome=terminal_outcome)
        else:
            if failed is None:
                with contextlib.suppress(Exception):
                    emit_reply({**ident,"action":"finish","stage_nonce":stage_nonce,"ok":False,"error":"cleanup incomplete"})
            return 1
    return 0


async def wait_agent(job, argv):
    """The OS parent waits for its own specific child. A refused claim never annotates an older ticket."""
    parent=os.getpid()
    parent_birth=proc_birth(parent)
    worker=await asyncio.create_subprocess_exec(*argv)
    birth=proc_birth(worker.pid)
    loop=asyncio.get_running_loop()
    def forward(sig):
        if worker.returncode is None:
            with contextlib.suppress(ProcessLookupError): worker.send_signal(sig)
    for sig in (signal.SIGINT,signal.SIGTERM,signal.SIGHUP):
        loop.add_signal_handler(sig,forward,sig)
    try:
        code=await worker.wait()
    finally:
        for sig in (signal.SIGINT,signal.SIGTERM,signal.SIGHUP): loop.remove_signal_handler(sig)
    path=job/"supervisor-once.json"
    if path.is_file():
        claim=parse(path.read_bytes())
        if (claim.get("pid"),claim.get("birth_ticks"),claim.get("parent_pid"),claim.get("parent_birth_ticks"))==(
                worker.pid,birth,parent,parent_birth):
            keys=("ticket","role","node","session","issue_sha256","package_sha256","row_sha256","lease_sha256")
            put(job/"supervisor-wait.json",{**{k:claim[k] for k in keys},"parent_pid":parent,
                "parent_birth_ticks":parent_birth,"child_pid":worker.pid,"child_birth_ticks":birth,
                "exit":code,"waited":True,**stamp()})
    return code if code>=0 else 128-code


async def main(args):
    # Independent pins arrive via The operator's fixed remote invocation. Read only the package on this node.
    from duplex_runtime import Physical
    issue=parse(read_pin(PREP/"ISSUE.json",args.issue_sha))
    binding=parse(read_pin(PREP/"bindings.json",args.bindings_sha))
    ops=Physical(args.role,issue,binding,args.issue_sha,args.bindings_sha)
    if args.verb=="serve":
        return await wait_agent(JOB,[sys.executable,"-I","-B",str(PREP/"physical/duplex_node.py"),
                                    args.role,"agent",args.issue_sha,args.bindings_sha])
    if args.verb=="watchdog":
        return await ops.watchdog()
    if args.verb=="readback":
        return await ops.readback(await stdio(),emit)
    return await serve(await stdio(),emit,ops,args.role,issue,binding,args.issue_sha)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("role",choices=ROLES)
    p.add_argument("verb",choices=("serve","readback","watchdog","agent"))
    p.add_argument("issue_sha")
    p.add_argument("bindings_sha")
    sys.exit(asyncio.run(main(p.parse_args())))

