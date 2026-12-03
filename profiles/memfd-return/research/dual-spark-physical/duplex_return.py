"""Read this ticket's original node returns, including its first TAR. Never starts a business process."""
import argparse
import asyncio
import hashlib
import os
from pathlib import Path
import shutil
import sys
import tarfile

sys.path.insert(0,str(Path(__file__).resolve().parent))
from duplex_contract import (JOB,MAX_LINE,PREP,ROLES,TAG,child,envelope,fields,file_sha,hexd,identity,
                             leases,member,need,parse,put,raw,read_pin,unpack,validate_physical_source)
from duplex_ctl import Client
from duplex_evidence import consumption_files

REQUIRED={"raw-return.tar","raw-files.json","raw-archive.json","clearance.json","lease.json"}
OPTIONAL={"supervisor-wait.json","process-exit.json","watchdog-stop.json","node-terminal.json","station-link-close.json"}
BLOCK=1024*1024


def metadata(job,ident,expected):
    archive=parse(child(job,"raw-archive.json").read_bytes())
    fields(archive,**ident,file="raw-return.tar",unscored=True,sha256=hexd(expected["archive_sha256"]))
    files={}
    for name in sorted(REQUIRED|OPTIONAL):
        path=child(job,name)
        if name in OPTIONAL and not path.exists(): continue
        need(path.is_file() and not path.is_symlink(),"missing regular first return")
        files[name]={"sha256":file_sha(path),"bytes":path.stat().st_size}
    fields(files["raw-return.tar"],sha256=archive["sha256"],bytes=archive["bytes"])
    fields(files["raw-files.json"],sha256=archive["member_index_sha256"])
    fields(files["clearance.json"],sha256=hexd(expected["first_clearance_sha256"]))
    fields(files["lease.json"],sha256=ident["lease_sha256"])
    return {**ident,"action":"fetch","files":files}


def target(args):
    from duplex_runtime import Physical
    issue=parse(read_pin(PREP/"ISSUE.json",args.issue_sha))
    binding=parse(read_pin(PREP/"bindings.json",args.bindings_sha))
    Physical(args.role,issue,binding,args.issue_sha,args.bindings_sha)
    member(PREP,"physical/duplex_return.py",issue["files"]["physical/duplex_return.py"])
    data=sys.stdin.buffer.readline(MAX_LINE+1)
    need(0<len(data)<=MAX_LINE and data.endswith(b"\n"),"invalid read-only request")
    req=parse(data);fields(req,action="fetch",role=args.role)
    env=req["envelope"];fields(env,binding=binding,session=req["session"])
    blobs=unpack(env);leases(issue,binding,blobs,args.issue_sha)
    ident=identity(args.role,binding,env["session"],args.issue_sha)
    need(read_pin(JOB/"lease.json",ident["lease_sha256"])==blobs[args.role],"local original lease differs")
    meta=metadata(JOB,ident,req)
    dest=sys.stdout.buffer
    dest.write(raw(meta));dest.flush()
    for name in sorted(meta["files"]):
        with child(JOB,name).open("rb") as src: shutil.copyfileobj(src,dest,BLOCK)
    dest.flush()


def verify_archive(out,ident,expected):
    doc=metadata(out,ident,expected)
    archive=parse((out/"raw-archive.json").read_bytes())
    index=parse((out/"raw-files.json").read_bytes())
    fields(index,**ident)
    inventory=dict(index["files"])
    need("raw-files.json" not in inventory,"recursive archive index")
    inventory["raw-files.json"]=doc["files"]["raw-files.json"]
    seen=set()
    with tarfile.open(out/"raw-return.tar","r|") as tar:
        for item in tar:
            need(item.isfile() and item.name in inventory and item.name not in seen,"unregistered first TAR member")
            child(out,item.name)
            spec=inventory[item.name]
            need(item.size==spec["bytes"],"different first TAR member size")
            with tar.extractfile(item) as body:
                need(hashlib.file_digest(body,"sha256").hexdigest()==spec["sha256"],"different first TAR member bytes")
            seen.add(item.name)
    need(seen==inventory.keys(),"missing first TAR member")
    fields(archive,members=len(seen),verified_members=len(seen))
    fields(parse((out/"clearance.json").read_bytes()),**ident)
    return {"archive_sha256":archive["sha256"],"verified_members":len(seen),"files":doc["files"]}


async def receive(reader,out,ident,expected):
    line=await asyncio.wait_for(reader.readline(),120)
    need(line.endswith(b"\n") and len(line)<=MAX_LINE,"missing bounded original-return header")
    meta=parse(line);fields(meta,**ident,action="fetch")
    files=meta["files"];need(REQUIRED<=set(files)<=REQUIRED|OPTIONAL,"unexpected transfer member")
    fields(files["raw-return.tar"],sha256=expected["archive_sha256"])
    fields(files["clearance.json"],sha256=expected["first_clearance_sha256"])
    fields(files["lease.json"],sha256=ident["lease_sha256"])
    for name,spec in sorted(files.items()):
        n=spec["bytes"];hexd(spec["sha256"])
        need(type(n) is int and n>0,"invalid transfer size")
        h=hashlib.sha256()
        with child(out,name).open("xb") as dst:
            while n:
                chunk=await asyncio.wait_for(reader.read(min(BLOCK,n)),120)
                need(bool(chunk),"truncated original return")
                dst.write(chunk);h.update(chunk);n-=len(chunk)
        need(h.hexdigest()==spec["sha256"],"transferred bytes differ from original")
    need(not await asyncio.wait_for(reader.read(1),30),"extra transport bytes")
    return verify_archive(out,ident,expected)


async def collect(args):
    iq=hexd(os.environ["DUPLEX_ISSUE_SHA256"]);bq=hexd(os.environ["DUPLEX_BINDINGS_SHA256"])
    issue=parse(read_pin(args.issue,iq));validate_physical_source(issue)
    binding=parse(read_pin(args.bindings,bq))
    blobs={r:read_pin(child(args.bindings.parent,binding["nodes"][r]["lease_file"]),binding["nodes"][r]["lease_sha256"]) for r in ROLES}
    leases(issue,binding,blobs,iq)
    once=parse((args.job_root/"once.json").read_bytes())
    fields(once,ticket=TAG,scope="physical",issue_sha256=iq,binding=binding)
    session=once["session"];env=envelope(binding,blobs,session);unpack(env)
    ident=identity(args.role,binding,session,iq)
    client_path=Path(os.environ["DUPLEX_CEDAR_CLIENT"])
    need(client_path.is_absolute() and client_path.is_file() and not client_path.is_symlink() and os.access(client_path,os.X_OK),
         "absolute Cedar transport executable required")
    fields(issue["files"]["physical/cedar_client.py"],sha256=binding["cedar_client_sha256"])
    read_pin(client_path,binding["cedar_client_sha256"])
    member(Path(__file__).resolve().parent,"duplex_return.py",issue["files"]["physical/duplex_return.py"])
    args.out.mkdir(mode=0o700,exist_ok=False)
    argv=lambda role,verb:[str(client_path),role,verb,iq,bq]
    common={"session":session,"envelope":env}
    async def transfer(verb):
        peer=Client(args.role,argv,args.out)
        try:
            await peer.connect(verb)
            if verb=="readback":
                await peer.send({**common,"action":verb})
                observed=await asyncio.wait_for(peer.receive(),180)
                fields(observed,**ident,scope="physical",action=verb)
                put(args.out/"readback.json",observed)
                return observed
            await peer.send({**common,"action":verb,**expected})
            return await receive(peer.proc.stdout,args.out,ident,expected)
        finally:
            waited=await peer.close(10)
            put(args.out/(verb+"-client-wait.json"),waited)
            fields(waited,waited=True,exit=0)
    first=await transfer("readback")
    expected={"archive_sha256":hexd(first["archive"]["sha256"]),"first_clearance_sha256":hexd(first["first_clearance_sha256"])}
    output=await transfer("fetch")
    consumer=None
    ack=args.job_root/"mount30-A.json"
    if args.role=="A" and ack.is_file():
        original=parse(ack.read_bytes())
        if original.get("ok") is True:
            fields(original,**ident,scope="physical")
            inventory=parse((args.out/"raw-files.json").read_bytes())["files"]
            originals=consumption_files(inventory,original)
            fields(inventory["outer-mount30.json"],sha256=file_sha(ack),bytes=ack.stat().st_size)
            fields(first["consumer_readback"],verified=True,outer_sha256=file_sha(ack),files=originals)
            consumer=originals
    captures=None
    capture_ack=args.job_root/"capture-B.json"
    if args.role=="B" and capture_ack.is_file():
        outer=parse(capture_ack.read_bytes())
        if outer.get("ok") is True:
            from w02_worker_receipts import archive_capture
            fields(outer,**ident,scope="physical")
            captures=archive_capture(args.out/"raw-return.tar",outer)
    result={**ident,**output,"capture_worker_originals":captures,"consumer_originals":consumer,"device_clear_at_readback":first["clearance"]["clear"]}
    put(args.out/"received.json",result)
    return result


def main():
    p=argparse.ArgumentParser(description=__doc__);s=p.add_subparsers(dest="verb",required=True)
    t=s.add_parser("target");t.add_argument("role",choices=ROLES);t.add_argument("issue_sha");t.add_argument("bindings_sha")
    c=s.add_parser("collect");c.add_argument("--role",choices=ROLES,required=True)
    for key in ("issue","bindings","job-root","out"): c.add_argument("--"+key,type=Path,required=True)
    args=p.parse_args()
    if args.verb=="target": target(args)
    else: print(raw(asyncio.run(collect(args))).decode(),end="")


if __name__=="__main__": main()
