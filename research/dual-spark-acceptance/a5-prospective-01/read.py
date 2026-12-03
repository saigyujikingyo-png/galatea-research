"""Score a prospective K20 return with the registered ordinary-dialogue numerical reader."""
import argparse
import hashlib
import json
import re
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parent
SHARED = ROOT.parent / "offline"
OCCUPANCY = {"native_1":0, "native_2":0, "ring_0":0, "ring_1":1, "ring_16":16}
NATIVE = {"native_1":"ordinary", "native_2":"native_repeat"}
STATUSES = {"returned", "lost", "timeout", "expired", "error", "incomplete", "interrupted", "unknown"}


def sha(data):
    return hashlib.sha256(data).hexdigest()


def pinned(path, expected):
    data = path.read_bytes()
    if sha(data) != expected:
        raise ValueError("different bytes for " + path.name)
    return data


def registry(pin):
    reg = json.loads(pinned(ROOT / "REGISTRATION.json", pin))
    for folder, files in ((ROOT, reg["files"]), (SHARED, reg["shared_reader"])):
        for name, item in files.items():
            if len(pinned(folder/name, item["sha256"])) != item["bytes"]:
                raise ValueError("registered size differs for " + name)
    pinned(ROOT.parent/"REGISTRATION.json", reg["historical_registration_sha256"])
    return reg


def evaluate(packet, reg, artifacts):
    sys.path.insert(0, str(SHARED))
    try:
        import drift
    finally:
        sys.path.pop(0)
    members = {r["qid"]:r for r in reg["registered"]}
    hashes = {k:v["prompt_sha256"] for k,v in members.items()}
    ring = [json.loads(line) for line in (ROOT/"ring.jsonl").read_bytes().splitlines()]
    bindings = [dict(source_id=r["source_id"], version=r["version"], content_sha256=sha(r["content"].encode()))
                for r in ring]
    fields = ("model_sha256", "policy_sha256", "sampling_sha256")
    cells, uids, recipes, projected = {}, set(), set(), []
    last_index = dict.fromkeys(OCCUPANCY, 0)
    for row in packet["rows"]:
        arm, qid, uid = row["arm"], row["qid"], row["uid"]
        if arm not in OCCUPANCY or qid not in members or not isinstance(uid, str) or not uid.strip():
            raise ValueError("foreign arm, prompt or request identity")
        if uid in uids or (arm, qid) in cells:
            raise ValueError("one physical request per registered cell and UID")
        source = members[qid]
        if (type(row["index"]) is not int or row["index"] != source["index"]
                or row["index"] <= last_index[arm]):
            raise ValueError("different prompt index or order in " + arm)
        last_index[arm] = row["index"]
        status = row["status"]
        if status not in STATUSES:
            raise ValueError("unknown attempt disposition")
        cells[arm,qid] = row
        uids.add(uid)
        if status != "returned":
            continue
        if any(row[k] != source[k] for k in ("prompt_sha256", "rendered_sha256", "input_ids_sha256")):
            raise ValueError("physical prompt, rendering or token sequence differs")
        if row["tokenizer_sha256"] != reg["tokenizer_sha256"]:
            raise ValueError("different tokenizer on a physical read")
        if not all(isinstance(row[k], str) and re.fullmatch(r"[0-9a-f]{64}", row[k]) for k in fields):
            raise ValueError("missing recipe evidence")
        recipes.add(tuple(row[k] for k in fields))
        if len(recipes) != 1:
            raise ValueError("different model, sampling settings or policy in the comparison")
        if row["bridge_enabled"] is not (arm not in NATIVE) or row["mounted_sources"] != bindings[:OCCUPANCY[arm]]:
            raise ValueError("bridge state or actual ordered ring members differ")
        for occupancy in ((0,1,16) if arm in NATIVE else (OCCUPANCY[arm],)):
            projected.append(dict(row, arm=NATIVE.get(arm, "occupied"), occupancy=occupancy))

    # Orphan returns still need genuine emission and intact native vectors even when their mate is missing.
    for ordinary in (row for row in cells.values() if row["status"] == "returned"):
        q = ordinary["qid"]
        natives = all(cells.get((a,q),{}).get("status") == "returned" for a in NATIVE)
        any_ring = any(cells.get(("ring_"+str(o),q),{}).get("status") == "returned" for o in (0,1,16))
        if not natives or not any_ring:
            drift.vector(ordinary,artifacts,drift.VOCAB)
    result = drift.measure(projected, hashes, artifacts)
    missing = [[a,q] for a in OCCUPANCY for q in members if (a,q) not in cells]
    result.update(registered_prompts=20, registered_physical_requests=100,
                  observed_physical_requests=len(uids), missing=missing,
                  status_counts=dict(Counter(row["status"] for row in cells.values())))
    return result


def read(path, packet_digest, registration, artifacts, reader):
    reg = registry(registration)
    p = json.loads(pinned(path, packet_digest))
    if (p.get("registration_sha256") != registration or p.get("panel") != reg["panel"]
            or p.get("model_revision") != reg["revision"] or p.get("origin") not in ("synthetic","target")
            or not p.get("ticket") or not reader):
        raise ValueError("different panel, registration, ticket, model revision or evidence scope")
    if (p["ordered_inputs_sha256"] != reg["ordered_inputs_sha256"]
            or p["device_sha256"] != reg["archive_files"]["a5-prospective-01-device.zip"]["sha256"]):
        raise ValueError("different device input or prompt order")
    result = evaluate(p, reg, artifacts)
    return dict(panel=reg["panel"], ticket=p["ticket"], reader=reader, source=p["origin"],
                scope="target-return/offline" if p["origin"] == "target" else "synthetic/software-only",
                packet_sha256=packet_digest, registration_sha256=registration, result=result)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("packet", type=Path)
    parser.add_argument("--registration", required=True)
    parser.add_argument("--packet-sha256", required=True)
    parser.add_argument("--reader", required=True)
    parser.add_argument("--artifacts", type=Path)
    args = parser.parse_args()
    report = read(args.packet, args.packet_sha256, args.registration, args.artifacts or args.packet.parent, args.reader)
    print(json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False))
