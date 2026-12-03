"""Freeze the code that actually exists into a reproducible, offline development ZIP."""
import argparse
import hashlib
import json
from pathlib import Path, PurePosixPath
import zipfile


SOURCE = Path(__file__).resolve().parent
SUPERVISION = ("duplex_contract.py","duplex_ctl.py","duplex_node.py","duplex_runtime.py","duplex_evidence.py","cedar_client.py")
REQUIRED = {
    "station/header_entry.py","station/stage_entry.py","station/materials.py","station/business.py",
    "station/context.py","station/endpoint.py","station/ipc.py","index/bridge_index.py","index/event_index.py",
    "galatea_duplex/wave.py",
    "model/worker.py","model/engine.py","model/payload.py","model/registration.py","model/runtime.py",
    "native/roce_bridge.cpp","native/roce_bridge.h","native/roce_bridge.py","native/CMakeLists.txt",
    "science/wave-inputs.json","science/event.png","science/diag_plan.py","science/native_attention.py",
    "kit/channels/pilot_worker.py","kit/channels/pilot_inputs.py","reference/diagnostic_entry.py",
    "development/registration-model-mount.json",
}
SOURCE_DIRS = {"station","galatea_duplex","model","native"}


def check(ok, message):
    if not ok:
        raise ValueError(message)


def sha(data):
    return hashlib.sha256(data).hexdigest()


def canonical(value):
    return (json.dumps(value,sort_keys=True,separators=(",",":"),ensure_ascii=False)+"\n").encode()


def permitted(name):
    p=PurePosixPath(name)
    if not p.parts or p.is_absolute() or p.as_posix()!=name or ".." in p.parts or "\\" in name:
        return False
    if name in REQUIRED:
        return True
    return len(p.parts)==2 and p.parts[0] in SOURCE_DIRS and p.suffix==".py" and not p.name.startswith("test")


def build(manifest, dest, require_complete):
    selected={"physical/"+name:(SOURCE/name).read_bytes() for name in SUPERVISION}
    selected.update({"development/"+name:(SOURCE/name).read_bytes() for name in ("build_development.py","INTERFACE.md","STATION.md")})
    supplied=json.loads(manifest.read_bytes())
    for name,spec in supplied.items():
        check(permitted(name),"unregistered development member "+name)
        source=Path(spec["source"])
        check(source.is_absolute() and source.is_file() and not source.is_symlink(),"missing direct source "+name)
        data=source.read_bytes()
        check(len(data)==spec["bytes"] and sha(data)==spec["sha256"],"source changed after selection "+name)
        selected[name]=data
    missing=sorted(REQUIRED-set(selected))
    if require_complete:
        check(not missing,"missing development sources "+str(missing))
    members={n:{"bytes":len(d),"sha256":sha(d)} for n,d in sorted(selected.items())}
    selected["development/MANIFEST.json"]=canonical({
        "scope":"offline engineering sources","ticket":"native-kv-duplex-ab-w01-r01",
        "required_source_paths_missing":missing,"files":members})
    with zipfile.ZipFile(dest,"x",compression=zipfile.ZIP_STORED) as output:
        for name,data in sorted(selected.items()):
            info=zipfile.ZipInfo(name,(1980,1,1,0,0,0))
            info.create_system=3
            info.external_attr=(0o100755 if name=="physical/cedar_client.py" else 0o100644)<<16
            output.writestr(info,data)
    with zipfile.ZipFile(dest) as returned:
        check(returned.testzip() is None and returned.namelist()==sorted(selected),"ZIP readback")
        for name,original in selected.items():
            check(returned.read(name)==original,"ZIP member differs "+name)
    return {"archive_sha256":sha(dest.read_bytes()),"manifest_sha256":sha(selected["development/MANIFEST.json"]),
            "bytes":dest.stat().st_size,"members":len(selected),"required_source_paths_missing":missing}


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--map",required=True,type=Path,help="JSON map of destination to source/bytes/sha256")
    p.add_argument("--out",required=True,type=Path)
    p.add_argument("--require-complete",action="store_true")
    ns=p.parse_args()
    print(canonical(build(ns.map,ns.out,ns.require_complete)).decode(),end="")
