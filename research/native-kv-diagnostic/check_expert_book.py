"""Replay the readers' sealed synthetic window cases with a complete CPU booking snapshot."""
import argparse
import hashlib
import json
from pathlib import Path
import tarfile
from tempfile import TemporaryDirectory

from expert_booking import TAGS, bind_booking, load_projection, project_bookings
from expert_evidence import utc_instant, verify_release
from score_expert_pair import compare_arms, read_arm, verified_reader


def sha(data):
    return hashlib.sha256(data).hexdigest()


def synthetic_book(root, source):
    # The examiners' neutral JSONL is not the Windows file. Recreate only this synthetic ledger,
    # preserving each UTF-8 original row and every physical line number. Blank fillers carry no data.
    raw = (root / source["ledger"]).read_bytes()
    assert sha(raw) == source["ledger_sha256"]
    previous = "0" * 64
    records = []
    for i, line in enumerate(raw.splitlines()):
        row = json.loads(line)
        assert row["seq"] == i and row["prev_chain_sha256"] == previous
        assert sha(row["row"].encode()) == row["row_sha256"]
        previous = sha((previous + row["row_sha256"]).encode())
        assert row["chain_sha256"] == previous
        records.append(row)
    assert records and 0 < max(r["number"] for r in records) < 100000
    lines = [""] * max(r["number"] for r in records)
    for row in records:
        n = row["number"]
        if type(n) is not int or n < 1 or lines[n - 1]:
            raise ValueError("two different records at one physical booking line")
        lines[n - 1] = row["row"]
    original = ("\r\n".join(lines) + "\r\n").encode()
    return project_bookings(original, sha(original))


def sources(root, arm):
    release = root / arm["release"]
    clear = root / arm["clearance"]
    archive = root / arm["tar_blob"]
    assert sha(clear.read_bytes()) == arm["clearance_sha256"]
    assert sha(release.read_bytes()) == arm["release_sha256"]
    assert sha(archive.read_bytes()) == arm["tar_sha256"]
    return archive, (clear, release, arm["release_sha256"])


def check_one(root, case, role):
    arm = case["arms"][role]
    archive, evidence = sources(root, arm)
    with tarfile.open(archive,"r:") as tar:
        lease_bytes = tar.extractfile("lease-pinned.json").read()
        lease = json.loads(lease_bytes)
        cid = json.load(tar.extractfile("stages/wave/cid.json"))["cid"] if "stages/wave/cid.json" in tar.getnames() else None
    release = verify_release(lease, sha(lease_bytes), cid, evidence, arm["tar_sha256"])
    host = {"ticket":lease["ticket"],"reservation_number":lease["number"],"row_sha256":lease["row_sha256"],"released":release}
    binding = bind_booking(synthetic_book(root,arm), host)
    return {"book_checked":binding,"spark_minus_windows_seconds":release["spark_minus_windows_seconds"]}


def check_pair(root, case, reader, device):
    arms = []
    for role in ("stock","repair"):
        arm = case["arms"][role]
        archive, evidence = sources(root, arm)
        arms.append(read_arm(archive, arm["tar_sha256"], "wave", role, reader, device, evidence=evidence))
    result = compare_arms(*arms, reader, bookings=synthetic_book(root,case))
    return {"disposition":result["window_disposition"],"book_checked":result["windows_book_checked"]}


def supplementary():
    tag = TAGS["stock"]
    start = f"2026-12-02T10:00:00Z RESERVED until 2026-12-02T10:30:00Z | fixture | Spark B | {tag}"
    end = f"2026-12-02T10:11:00.000000+00:00 RELEASED | fixture | Spark B | {tag}"
    data = ("header\r\n"+start+"\r\n\r\n"+end+"\r\n").encode("utf-8-sig")
    proof = project_bookings(data, sha(data))
    host = {"ticket":tag,"reservation_number":2,"row_sha256":sha(start.encode()),
            "released":{"number":4,"row_sha256":sha(end.encode())}}
    assert bind_booking(proof, host)["released"] == 4
    with TemporaryDirectory(prefix="expert-book-proof-") as td:
        path = Path(td)/"projection.json"
        blob = json.dumps(proof, sort_keys=True).encode()
        path.write_bytes(blob)
        assert load_projection(path, sha(blob), sha(data)) == proof
        for fn in (lambda:load_projection(path,"0"*64,sha(data)), lambda:load_projection(path,sha(blob),"0"*64),
                   lambda:project_bookings(data,"0"*64)):
            try: fn()
            except ValueError: pass
            else: raise AssertionError("accepted detached projection or snapshot")
    extra_rows = {}
    for state in ("RESERVED until 2026-12-02T10:30:00Z", "RELEASED", "UNKNOWN"):
        extra = f"2026-12-02T10:04:00Z {state} | fixture | Spark B | unrelated"
        mixed = ("header\n" + start + "\n" + extra + "\n" + end + "\n").encode()
        try:
            bind_booking(project_bookings(mixed, sha(mixed)), host)
        except ValueError as exc:
            assert "another Spark B ledger row" in str(exc)
            extra_rows[state] = str(exc)
        else:
            raise AssertionError("accepted another B ledger state in the closed interval")
        other_device = mixed.replace(b"Spark B | unrelated", b"Spark A | unrelated")
        assert bind_booking(project_bookings(other_device, sha(other_device)), host)["released"] == 4
    same = ("2026-12-02T00:00:00.123456789Z", "2026-12-01T19:00:00.123456789-05:00",
            "2026-12-02T05:30:00.123456789+05:30")
    assert len({utc_instant(stamp) for stamp in same}) == 1
    assert utc_instant("2026-12-02T00:00:00.123456788Z") < utc_instant(same[1])
    return {"BOM_CRLF_physical_rows":[2,4], "independent_pin_rejections":3,
            "intervening_other_B_row":extra_rows, "unrelated_A_rows_accepted":3,
            "equal_instants":list(same), "ordered_one_nanosecond":True}


def run(args):
    reader = verified_reader(args.reader, args.device)
    expected_path = args.bench/"expected.json"
    expected = json.loads(expected_path.read_bytes())["cases"]
    cases = {}
    for key, contract in expected.items():
        case = json.loads((args.bench/"cases"/key/"case.json").read_bytes())
        assert case["id"] == key
        observations = {}
        for role in (("pair",) if case["level"] == "C" else ("stock","repair")):
            try:
                reading = check_pair(args.bench,case,reader,args.device) if role == "pair" else check_one(args.bench,case,role)
            except ValueError as e:
                observations[role] = {"verdict":"reject","reason":str(e)}
            else:
                observations[role] = {"verdict":"accept","reading":reading}
        cases[key] = {"expect":contract["expect"],"arms":observations,
                      "matches":all(x["verdict"] == contract["expect"] for x in observations.values())}
    return {"scope":"examiner's sealed synthetic corpus; reconstructed Windows-format control bytes, CPU only",
            "expected_sha256":sha(expected_path.read_bytes()),"n":len(cases),"matches":sum(v["matches"] for v in cases.values()),
            "extra":supplementary(),"cases":cases}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("bench","reader","device","out"):
        parser.add_argument("--"+key,type=Path,required=True)
    args = parser.parse_args()
    result = run(args)
    with args.out.open("x") as f:
        json.dump(result,f,sort_keys=True,indent=2)
        f.write("\n")
    if result["matches"] != result["n"]:
        raise SystemExit(1)
