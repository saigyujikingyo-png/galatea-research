"""Restore the already verified Drive archive on a trusted machine without overwriting local data."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import sys
import tempfile
from urllib.parse import quote

from common import ReturnError, canonical, digest, file_sha, load_plan, read, relative, require, safe_file
from drive import Drive


def restore(plan, sha, receipt, dest):
    require(receipt["plan_sha256"] == sha and receipt["instance"] == plan["instance_id"], "wrong lease receipt")
    if plan["scope"] == "physical":
        require(not os.environ.get("CONTAINER_ID") and not os.environ.get("CONTAINER_API_KEY"),
                "restore from the trusted controller")
    proof = receipt["remote_verification"]
    folder = proof["folder"]
    drive = Drive(plan["scope"])
    drive.private(plan["drive_parent"])
    drive.private(folder)
    meta = drive.metadata(folder)
    require(meta["parents"] == [plan["drive_parent"]], "registered folder moved")
    seal = next(i for i in proof["files"] if i["id"] == proof["manifest_id"])
    index = dict(seal, name="return-manifest.json")
    require(drive.verify(index, folder), "archive index unavailable")
    data = json.loads(drive.receipt_bytes(index))
    m = receipt["manifest"]
    exported = {key:v for key,v in m.items() if key!="private_copies"}
    require(data["folder"] == folder and data["source"] == exported and
            data["source_sha256"] == digest(canonical(exported)) and
            data["lease_manifest_sha256"] == receipt["manifest_sha256"] == digest(canonical(m)),
            "wrong archive manifest")
    registered = {item["path"]:item for item in plan["members"]}
    seals = {i["id"]:(i["bytes"], i["sha256"]) for i in proof["files"]}
    original = {i["path"]:i for i in m["files"]}
    objects = data["objects"]
    require(len(objects)==len(original) and {x["path"] for x in objects}==set(original), "incomplete index")
    dest.mkdir(parents=True, exist_ok=True)
    for obj in objects:
        path = obj["path"]
        require(path in registered and registered[path]["kind"] == obj["kind"] and
                all(obj[k] == v for k,v in original[path].items()) and
                seals[obj["id"]] == (obj["bytes"],obj["sha256"]), "object differs from signed evidence")
        target = safe_file(dest, relative(path).as_posix())
        if target.exists():
            require(target.stat().st_size == obj["bytes"] and file_sha(target) == obj["sha256"],
                    "existing local file differs")
            continue
        drive.private(obj["id"])
        meta = drive.metadata(obj["id"])
        require(meta["parents"] == [folder] and meta["name"] == obj["name"], "archive object moved")
        target.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.NamedTemporaryFile(dir=target.parent, delete=False) as tmp:
            stage = Path(tmp.name)
        try:
            def write_checked(response):
                h, n = hashlib.sha256(), 0
                with stage.open("wb") as out:
                    for block in iter(lambda:response.read(1024*1024), b""):
                        n += len(block)
                        h.update(block)
                        out.write(block)
                    out.flush()
                    os.fsync(out.fileno())
                require(n==obj["bytes"] and h.hexdigest()==obj["sha256"], "restored object differs")
            drive.call("GET", "/drive/v3/files/"+quote(obj["id"],safe="")+"?alt=media", consume=write_checked)
            os.link(stage, target)  # Atomic install without replacing a concurrently created file.
        finally:
            stage.unlink(missing_ok=True)
    return {"restored_or_already_matching":len(objects), "folder":folder, "plan_sha256":sha,
            "lease_status":receipt["status"],"scientific_asset_registration":"pending_owner"}


if __name__ == "__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--plan",type=Path,required=True)
    p.add_argument("--sha256",required=True)
    p.add_argument("--journal",type=Path,required=True)
    p.add_argument("--dest",type=Path,required=True)
    a=p.parse_args()
    try:
        print(json.dumps(restore(load_plan(a.plan,a.sha256),a.sha256,read(a.journal),a.dest)))
    except (ReturnError,OSError,TypeError,KeyError,ValueError,ImportError,StopIteration) as e:
        print(str(e) if isinstance(e,ReturnError) else type(e).__name__,file=sys.stderr)
        sys.exit(4)
