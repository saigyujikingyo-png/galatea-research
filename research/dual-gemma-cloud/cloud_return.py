"""Durable, inspectable transport of complete, failed and interrupted work."""
import hashlib
import json
import os
from pathlib import Path
import time
from uuid import uuid4

from cloud_common import check, locked, publish, read, sync_dir, within
from cloud_stage import sha


def return_files(job):
    files={}
    for path in sorted(job.rglob("*")):
        if path.is_symlink(): raise ValueError("return contains a symbolic link: "+str(path.relative_to(job)))
        if path.is_file() and path!=job/"lease.lock" and path!=job/"return.json":
            files[path.relative_to(job).as_posix()]={"sha256":sha(path),"bytes":path.stat().st_size}
    return files


def seal_locked(job):
    existing=job/"return.json"
    if existing.exists():
        r=read(existing)
        check(r["files"]==return_files(job),"sealed bytes no longer match")
        return r
    p=read(job/"intent.json")
    check(sha(job/"signed-plan.json")==p["plan_sha256"],"preserved plan bytes differ")
    logical=read(job/"terminal.json") if (job/"terminal.json").exists() else {"status":"INTERRUPTED_UNKNOWN"}
    r={"run":p["run"],"plan_sha256":p["plan_sha256"],"logical_status":logical["status"],
       "files":return_files(job),"sealed_unix":time.time()}
    publish(existing,r)
    return r


def export_job(args):
    """Make an exact, transportable member set without changing the settled run."""
    import tarfile
    start=time.monotonic()
    job=args.job.resolve(strict=True)
    path=args.out.resolve()
    check(not path.is_relative_to(job) and not path.exists(),"archive needs a fresh path outside the job")
    with locked(job/"lease.lock"):
        r=seal_locked(job)
        check(sha(job/"return.json")==args.return_sha256,"unexpected external return identity")
        tmp=path.with_name(path.name+"."+uuid4().hex+".partial")
        # model.pt is a real hard link to the last checkpoint. Export each registered
        # name as regular bytes, so an offline receiver needs no link reconstruction.
        with tarfile.open(tmp,"w",dereference=True) as tar:
            for name in sorted(["return.json",*r["files"]]):
                tar.add(within(job,name),arcname=name,recursive=False)
        verify_archive(tmp,args.return_sha256)
        with tmp.open("r+b") as fd: os.fsync(fd.fileno())
        os.link(tmp,path)
        tmp.unlink()
        sync_dir(path.parent)
    digest=sha(path)
    print(json.dumps({"status":r["logical_status"],"bytes":path.stat().st_size,"sha256":digest,
                      "pack_verify_hash_seconds":time.monotonic()-start}))


def verify_archive(path,expected):
    import tarfile
    with tarfile.open(path,"r:*") as tar:
        names=tar.getnames()
        check(len(names)==len(set(names)) and all(x.isfile() for x in tar.getmembers()),"duplicate or non-file archive entry")
        raw=tar.extractfile("return.json").read()
        check(hashlib.sha256(raw).hexdigest()==expected,"return file differs from external identity")
        r=json.loads(raw)
        check(set(names)==set(r["files"])|{"return.json"},"archive membership differs")
        for name,entry in r["files"].items():
            member=tar.getmember(name)
            relative=Path(name)
            check(not relative.is_absolute() and ".." not in relative.parts and member.size==entry["bytes"],
                  "archive path/size mismatch")
            with tar.extractfile(member) as f:
                check(hashlib.file_digest(f,"sha256").hexdigest()==entry["sha256"],"wrong archive member "+name)
    return r
