"""Verify this pair's ordinary Windows RESERVED/RELEASED receipts using their actual predecessor."""
import argparse
import hashlib
import json
from pathlib import Path
import tarfile
import sys

from pack_expert import FLOOR, reservation_body
sys.path.insert(0, str(Path(__file__).resolve().parents[1]/"native-kv-physical"))
from ledger_readback import require_digest, verify_ledger_row


def verify(arm, observed, *, previous, state, body, clearance_sha256=None, current_book_sha256=None):
    if arm not in ("stock","repair"):
        raise ValueError("unknown expert arm")
    if (observed.get("state"), observed.get("ticket"), observed.get("ledger_writer")) != (
            state, f"native-kv-expert-{arm}-b-w01-r01", "Claude"):
        raise ValueError("wrong external actor, ticket or state")
    if state == "RELEASED":
        if observed.get("clearance_sha256") != clearance_sha256:
            raise ValueError("different clearance in Windows RELEASED")
        # The signed Windows release uses reserved_* for its predecessor.
        observed = dict(observed)
        for field, reserved in (("previous_number", "reserved_number"), ("previous_row_sha256", "reserved_row_sha256")):
            if reserved in observed:
                if field in observed and observed[field] != observed[reserved]:
                    raise ValueError("inconsistent Windows reservation reference")
                observed[field] = observed[reserved]
    if state == "RESERVED" and (previous["number"] < 2743 or
            (previous["number"] == 2743 and previous["row_sha256"] != FLOOR)):
        raise ValueError("wrong Spark B predecessor")
    return verify_ledger_row(observed,previous=previous,state=state,body=body,ticket=f"native-kv-expert-{arm}-b-w01-r01",
                             reservation_body=reservation_body(arm),window_minutes=30,
                             clearance_sha256=clearance_sha256,current_book_sha256=current_book_sha256)


def post_return(args):
    """Read the immutable first TAR and the later, separately pinned control receipts."""
    def checked(name):
        path = getattr(args,name)
        with path.open("rb") as f:
            digest = hashlib.file_digest(f,"sha256").hexdigest()
        if digest != require_digest(getattr(args,name+"_sha256")):
            raise ValueError(f"different {name} bytes")
        return json.loads(path.read_bytes()) if name != "tar" else None

    previous = checked("previous")
    booked = checked("booked")
    released = checked("released")
    clear = checked("clearance")
    checked("tar")
    if released.get("raw_archive_sha256") != args.tar_sha256 or released.get("node") != "compute-3188.example.invalid":
        raise ValueError("Windows release names a different first archive or node")
    b = verify(args.arm, booked, previous=previous, state="RESERVED", body=reservation_body(args.arm),
               current_book_sha256=args.at_reserve_book_sha256)
    pieces = released["row"].split(" | ")
    if len(pieces) != 4:
        raise ValueError("invalid release row")
    r = verify(args.arm, released, previous=b, state="RELEASED", body=pieces[1],
               clearance_sha256=args.clearance_sha256,current_book_sha256=args.at_release_book_sha256)
    if (clear["ticket"] != b["ticket"] or clear["row_sha256"] != b["row_sha256"] or clear["owner"] != "Cedar" or clear["ledger_writer"] != "Claude"
            or clear["owner_thread"] != "deployment-ebc25987700d" or clear["node"] != "compute-3188.example.invalid"
            or clear["physically_clear"] is not True or clear["compute"] != [] or clear["running_containers"] != []
            or clear["supervisor_alive_same_birth"] is not False or clear["worker_alive_same_birth"] is not False):
        raise ValueError("different or incomplete actual clearance")
    with tarfile.open(args.tar,"r:") as tar:
        members=tar.getmembers()
        if len(members)!=len({m.name for m in members}) or any(not m.isfile() for m in members):
            raise ValueError("unexpected first TAR members")
        raw=tar.extractfile("lease-pinned.json").read()
        lease=json.loads(raw)
        names={m.name for m in members}
        observed=clear["owned_stages"].get("wave")
        cid=None
        if "stages/wave/cid.json" in names:
            cid=json.load(tar.extractfile("stages/wave/cid.json"))["cid"]
            if observed is None or observed.get("cid")!=require_digest(cid) or observed.get("running") is not False:
                raise ValueError("external clearance concerns another first container")

    if (hashlib.sha256(raw).hexdigest()!=clear["lease_sha256"] or lease["ticket"]!=b["ticket"] or
            lease["owner"]!=clear["owner"] or lease["owner_thread"]!=clear["owner_thread"] or lease["ledger_writer"]!="Claude" or
            lease["node"]!=clear["node"] or lease["gpu_uuid"]!=clear["gpu_uuid"] or
            lease["row_sha256"]!=b["row_sha256"] or lease["row"]!=b["row"] or lease["number"]!=b["number"] or
            lease["utc"]!=b["utc"] or lease["until"]!=b["until"]):
        raise ValueError("first TAR original lease differs from the control receipts")
    return {"ticket":b["ticket"],"first_tar_cid":cid,"clearance_cid":observed.get("cid") if observed else None,
            "tar_sha256":args.tar_sha256,"lease_sha256":clear["lease_sha256"],
            "booked_sha256":args.booked_sha256,"reserved_row_sha256":b["row_sha256"],"reserved_number":b["number"],
            "released_sha256":args.released_sha256,"released_row_sha256":r["row_sha256"],"released_number":r["number"],
            "clearance_sha256":args.clearance_sha256,"spark_clearance_utc":clear["utc"],
            "actual_windows_release_utc":r["utc"],"reserved_until":b["until"]}


if __name__ == "__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--arm",choices=("stock","repair"),required=True)
    for key in ("tar","previous","booked","released","clearance"):
        parser.add_argument("--"+key,type=Path,required=True)
        parser.add_argument("--"+key+"-sha256",required=True)
    for key in ("at-reserve-book-sha256","at-release-book-sha256"):
        parser.add_argument("--"+key)
    print(json.dumps(post_return(parser.parse_args()),sort_keys=True))
