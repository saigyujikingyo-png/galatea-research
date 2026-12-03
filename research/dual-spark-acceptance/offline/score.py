"""Run one independent reading of one owner-attested return using an external freeze digest."""
import argparse
import hashlib
import json
from pathlib import Path

from content import a2, a3
from drift import score as a5
from frame_attempts import score as a4
from trace_link import control_receipts, join

BASE = Path(__file__).resolve().parents[1]


def digest(data):
    return hashlib.sha256(data).hexdigest()


def verify(source, pin, reader_pin=None):
    base = (source / "REGISTRATION.json").read_bytes()
    registry = json.loads(base)
    revision = (source / "A4-READER-03.json").read_bytes()
    current = digest(revision)
    if pin not in (digest(base), current) or reader_pin not in (None, current):
        raise ValueError("external board or reader digest differs")
    update = json.loads(revision)
    if update["parent_registration_sha256"] != digest(base):
        raise ValueError("reader belongs to a different board")
    expected = dict(registry["files"])
    allowed = {"offline/latency.py", "offline/score.py", "offline/trace_link.py",
               "tests/regression.py", "tests/duplex_sources.py", "offline/frame_attempts.py",
               "tests/settlements.py"}
    if set(update["files"]) != allowed:
        raise ValueError("unexpected reader revision scope")
    expected.update(update["files"])
    for name, item in expected.items():
        raw = (source / name).read_bytes()
        if (len(raw), digest(raw)) != (item["bytes"], item["sha256"]):
            raise ValueError("registered file differs: "+name)
    return digest(base), current


def run(args):
    board, reader_pin = verify(BASE, args.registration, getattr(args, "reader_registration", None))
    data = args.packet.read_bytes()
    if digest(data) != args.packet_sha256:
        raise ValueError("return differs from supplied independent digest")
    payload=json.loads(data)
    if (payload.get("registration_sha256") not in (board, args.registration) or payload["origin"] not in ("target","synthetic")
        or not payload.get("ticket")):
        raise ValueError("return ticket, source or registration")
    lane=payload["lane"]
    readings=[]
    if args.reading:
        body=args.reading.read_bytes()
        if lane!="A3" or digest(body)!=args.reading_sha256:
            raise ValueError("offline readings need their separate digest and A3 return")
        readings=json.loads(body)
    if lane=="A2":
        result=a2(payload["rows"])
    elif lane=="A3":
        result=a3(payload["rows"],payload["traces"],readings)
    elif lane=="A4":
        if "link_records" in payload:
            r = join(payload["trials"], payload["link_records"])
        else:
            # Sidecars alone retain outcomes and time samples. They cannot establish A-clock overlap.
            r = [dict(row, overlap_source=None) for row in payload["rows"]]
        ids = payload["attempt_uids"]
        actual={row["uid"] for row in r}
        if len(set(ids))!=len(ids) or actual-set(ids):
            raise ValueError("extra attempt or duplicate roster item")
        records = payload.get("link_records", [])
        result = a4(r, control_receipts(payload["controls"],records), records)
        missing=sorted(set(ids)-actual)
        result["attempt_roster"]=dict(registered=len(ids),observed=len(actual),missing=missing)
        if missing and result["decision"]=="PASS":
            result["decision"]="INCONCLUSIVE"
    elif lane=="A5":
        result=a5(payload["rows"],args.artifacts or args.packet.parent,args.a5_bank)
    else:
        raise ValueError("unknown lane")
    return dict(lane=lane,source=payload["origin"],scope="target-return/offline" if payload["origin"]=="target" else
                "synthetic/software-only",ticket=payload["ticket"],reader=args.reader,registration_sha256=board,reader_registration_sha256=reader_pin,
                return_sha256=args.packet_sha256,reading_sha256=args.reading_sha256,result=result)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("packet",type=Path)
    parser.add_argument("--registration",required=True)
    parser.add_argument("--reader-registration",help="optional independent digest of the current reader release")
    parser.add_argument("--packet-sha256",required=True)
    parser.add_argument("--reader",required=True)
    parser.add_argument("--reading",type=Path)
    parser.add_argument("--reading-sha256")
    parser.add_argument("--artifacts",type=Path)
    parser.add_argument("--a5-bank",type=Path)
    print(json.dumps(run(parser.parse_args()),indent=2,ensure_ascii=False,allow_nan=False))
