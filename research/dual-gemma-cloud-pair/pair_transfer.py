"""Immutable cross-host packets for the registered Stage 1 jobs."""
import hashlib
import json
import os
from pathlib import Path
import shutil
import tarfile
import tempfile
import time

from cloud_common import check, digest, publish, read, sync_dir, within
from cloud_return import verify_archive
from cloud_stage import sha

ROLES = ("source", "receiver")
SPLITS = ("fit", "calibration", "dev")


def local_tasks(role, phase):
    arm = "a" if role == "source" else "b"
    if phase == "cache":
        return ["cache-"+s+"-"+role for s in SPLITS]
    return ["bind", "train-"+arm, "eval-"+arm]


def stage_files(job, role, phase):
    files = {}
    roots = [job/"tasks"/name for name in local_tasks(role, phase)]
    if phase == "return":
        # Include local setup, failed operations and substantive task records, even on interruption.
        roots.extend(job/name for name in ("setup","claim.json","runtime.json","terminal.json","rate-source.json",
                    "incoming-receipt.json","cache-packet.json","ready.json","storage.json","cache-intent.json","bind-intent.json",
                    "fit-intent.json","cache-failure.json","bind-failure.json","fit-failure.json","fit-complete.json",
                    "budget-preflight.json","budget-cache.json","budget-bind.json","budget-fit.json"))
        if (job/"cache-failure.json").exists() or not (job/"cache-packet.json").exists():
            roots.extend(job/"tasks"/name for name in local_tasks(role,"cache"))
    for root in roots:
        for p in ([root] if root.is_file() else sorted(root.rglob("*"))):
            check(not p.is_symlink(), "linked packet member")
            if p.is_file():
                rel = p.relative_to(job).as_posix()
                files[rel] = {"bytes":p.stat().st_size, "sha256":sha(p)}
    return files


def pack(job, kind, claim, out):
    manifest = {"schema":"galatea.gemma.pair.packet.v1", "kind":kind, "run":claim["run"],
                "pair_sha256":claim["pair_sha256"],"role":claim["role"],"node":claim["node"],
                "scope":claim["scope"],"files":stage_files(job,claim["role"],kind)}
    if kind == "cache":
        for task in local_tasks(claim["role"],"cache"):
            check(read(job/"tasks"/task/"operator.json")["status"]=="COMPLETE","unfinished cache task")
    else:
        manifest["terminal"] = read(job/"terminal.json")
    raw = json.dumps(manifest,ensure_ascii=False,sort_keys=True,separators=(",",":"),allow_nan=False).encode()
    inner = hashlib.sha256(raw).hexdigest()
    out = Path(out).resolve()
    check(not out.exists() and not out.is_relative_to(job.resolve()),"new packet outside node job required")
    out.parent.mkdir(parents=True,exist_ok=True)
    start=time.monotonic()
    with tempfile.NamedTemporaryFile(dir=out.parent,delete=False,prefix=".pair-packet-") as f:
        tmp=Path(f.name)
    try:
        import io
        with tarfile.open(tmp,"w",dereference=True) as tf:
            meta=tarfile.TarInfo("return.json")
            meta.size=len(raw)
            tf.addfile(meta,io.BytesIO(raw))
            for name in sorted(manifest["files"]):
                tf.add(within(job,name),arcname=name,recursive=False)
        verify_archive(tmp,inner)
        with tmp.open("r+b") as f: os.fsync(f.fileno())
        packet_hash=sha(tmp)
        os.link(tmp,out)
        sync_dir(out.parent)
    finally:
        tmp.unlink(missing_ok=True)
    return {"archive_sha256":packet_hash,"return_sha256":inner,"archive_bytes":out.stat().st_size,
            "payload_bytes":sum(v["bytes"] for v in manifest["files"].values()),
            "pack_verify_seconds":time.monotonic()-start}


def receive(path, expected, plan, role, kind, dest):
    path=Path(path)
    start=time.monotonic()
    check(sha(path)==expected,"wrong externally registered packet SHA")
    with tarfile.open(path,"r:*") as tf:
        data=tf.extractfile("return.json").read()
    inner=hashlib.sha256(data).hexdigest()
    m=verify_archive(path,inner)
    check(m["schema"]=="galatea.gemma.pair.packet.v1" and m["pair_sha256"]==plan["_sha"]
          and m["run"]==plan["run"] and m["role"]==role and m["kind"]==kind and m["scope"]==plan["scope"]
          and m["node"]==plan["nodes"][role]["identity"], "wrong run, node, role, topology or handoff")
    if dest is not None:
        dest=Path(dest)
        check(not dest.exists(),"incoming stage already present")
        dest.parent.mkdir(parents=True,exist_ok=True)
        with tempfile.TemporaryDirectory(dir=dest.parent,prefix=".pair-import-") as tmp:
            stage=Path(tmp)/"ready";stage.mkdir()
            with tarfile.open(path,"r:*") as tf:
                for name,rec in m["files"].items():
                    target=within(stage,name)
                    target.parent.mkdir(parents=True,exist_ok=True)
                    with tf.extractfile(name) as src, target.open("xb") as out:
                        shutil.copyfileobj(src,out,1024*1024)
                    check(target.stat().st_size==rec["bytes"] and sha(target)==rec["sha256"],"unsettled transfer member")
            os.rename(stage,dest)
            sync_dir(dest.parent)
    receipt={"archive_sha256":expected,"return_sha256":inner,"archive_bytes":path.stat().st_size,
             "payload_bytes":sum(v["bytes"] for v in m["files"].values()),"read_verify_seconds":time.monotonic()-start,
             "transport_seconds":None}
    return m,receipt


def attach(incoming, job, names):
    for n in names:
        task=within(incoming,"tasks/"+n)
        check(read(task/"operator.json")["status"]=="COMPLETE","upstream task did not settle: "+n)
        dest=job/"tasks"/n
        # With both paths in the same job filesystem this only shares immutable files.
        dest.parent.mkdir(parents=True,exist_ok=True)
        with tempfile.TemporaryDirectory(dir=dest.parent,prefix=".pair-attach-") as tmp:
            ready=Path(tmp)/"ready"
            shutil.copytree(task,ready,copy_function=os.link)
            os.rename(ready,dest)
            sync_dir(dest.parent)
