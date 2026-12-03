"""Rebuild the device-only ZIP and the externally pinned reader registration."""
import argparse
import hashlib
import json
from pathlib import Path
import zipfile

BASE = Path(__file__).resolve().parents[1]
DEVICE = ("INTERFACE.md","events.jsonl","probes.jsonl","protocol.py","questions.jsonl","runs.jsonl")


def info(data):
    return dict(bytes=len(data),sha256=hashlib.sha256(data).hexdigest())


def freeze(dest, registry):
    if set(p.name for p in (BASE/"device").iterdir() if p.is_file()) != set(DEVICE):
        raise ValueError("unexpected device member")
    with zipfile.ZipFile(dest,"x") as z:
        for name in DEVICE:
            member=zipfile.ZipInfo("device/"+name,(2026,12,2,0,0,0))
            member.compress_type=zipfile.ZIP_DEFLATED
            member.create_system=3
            member.external_attr=0o100644 << 16
            z.writestr(member,(BASE/"device"/name).read_bytes(),compresslevel=9)
    with zipfile.ZipFile(dest) as z:
        if z.testzip() is not None or z.namelist()!=["device/"+n for n in DEVICE]:
            raise ValueError("archive check failed")
        for n in DEVICE:
            if z.read("device/"+n)!=(BASE/"device"/n).read_bytes():
                raise ValueError("member differs")
    paths=sorted([BASE/"CONTRACT.md",BASE/"RETURN.md",*((BASE/"device").glob("*")), *[
        f for root in ["offline","tests"] for f in (BASE/root).glob("*") if f.is_file()]])
    files={str(p.relative_to(BASE)):info(p.read_bytes()) for p in paths if p.is_file()}
    data=dict(schema="dual-spark/public-acceptance/1",author="Bohr",source_type="new public synthetic",
              owner_comments=[7331596566,7332667619],enrolled=dict(families=12,contexts=60,questions=300,
              displays=600,direct_withdrawal=60,indirect_withdrawal=60,retained_questions=240),
              device_archive=info(dest.read_bytes()),device_members=list(DEVICE),files=files)
    with registry.open("x",encoding="utf8") as f:
        json.dump(data,f,ensure_ascii=False,indent=2,sort_keys=True); f.write("\n")
    return info(registry.read_bytes())


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("archive",type=Path)
    p.add_argument("registration",type=Path)
    a=p.parse_args()
    print(json.dumps(freeze(a.archive,a.registration)))
