"""Exercise the two expert CLI routes on original-format, synthetic post-boundary leases."""
import argparse
import json
from pathlib import Path
import subprocess
import sys
import tarfile

from check_expert_pair import pack
from check_expert_prefix import gather, load_tool, save, score, sha, without


def prepare_arms(root, fixture):
    archives, numbers, prior = {}, {}, None
    for arm, target in (("stock", 2776), ("repair", 2782)):
        path = root / (arm + ".tar")
        _, (clearance, release, _), prior = pack(fixture, path, arm, prior=prior, reservation_number=target)
        archives[arm] = path, clearance, release
        with tarfile.open(path, "r:") as tar:
            reservation = json.load(tar.extractfile("lease-pinned.json"))
        for record in (reservation, json.loads(release.read_bytes())):
            numbers[record["number"]] = record["row"]
    return archives, numbers


def synthetic_book(business, case):
    rows = business.copy()

    def reserve(n, tag, stamp, device="Spark B"):
        rows[n] = f"{stamp} RESERVED until 2026-12-02T03:00:00Z | CPU prior | {device} | {tag}"

    def release(n, tag, stamp, device="Spark B"):
        rows[n] = f"{stamp} RELEASED | CPU return | {device} | {tag}"

    reserve(2765, "before-boundary", "2026-12-01T22:00:00Z")
    release(2771, "before-boundary", "2026-12-01T22:25:00Z")
    if case in ("carried", "returned_before_stock", "returned_after_stock", "unrelated_A"):
        reserve(2769, "spanning-ticket", "2026-12-01T22:20:00Z",
                "Spark A" if case == "unrelated_A" else "Spark B")
    if case == "returned_before_stock":
        release(2772, "spanning-ticket", "2026-12-01T22:27:00Z")
    if case == "returned_after_stock":
        release(2780, "spanning-ticket", "2026-12-02T00:27:00Z")
    if case in ("new_B", "new_joint"):
        device = "Spark A + Spark B" if case == "new_joint" else "Spark B"
        reserve(2772, "not-returned", "2026-12-01T22:28:00Z", device)
    reserve(2773, "new-and-closed", "2026-12-01T23:00:00Z")
    release(2774, "new-and-closed", "2026-12-01T23:05:00Z")
    if case == "new_before_repair":
        reserve(2779, "another-ticket", "2026-12-02T00:25:00Z")
        reserve(2780, "other-repair-holder", "2026-12-02T00:30:00Z")
        release(2781, "another-ticket", "2026-12-02T00:35:00Z")
    return b"".join((rows.get(n, "") + "\r\n").encode() for n in range(1, max(rows)+1))


def run(ctx):
    ctx.out.mkdir(mode=0o700)
    archives, business = prepare_arms(ctx.out, ctx.fixture)
    ctx.audit_tool = load_tool(ctx.custody.parent/"ledger_audit.py", "4f3ee43c387820abdcd1d122108505c111c52f753993a9db3ebb5eaa2bddcab5")
    ctx.witness_tool = load_tool(ctx.custody/"tool/ledger_prefix_witness.py", "fdb0da48dc4627ae2ef0486814928e4b8cdd370f885d5982c594f80691a0b1e0")
    expected_open = {"empty": ([], []), "unrelated_A": ([], []), "carried": ([2769], [2769]),
                     "returned_before_stock": ([], []), "returned_after_stock": ([2769], []),
                     "new_B": ([2772], [2772]), "new_joint": ([2772], [2772]), "new_before_repair": ([], [2780])}
    records = {}
    for name, opens in expected_open.items():
        case = ctx.out/name
        case.mkdir()
        data = synthetic_book(business, name)
        book, common, owner, witness, seen = gather(ctx, name, case, data, archives=archives)
        proof = case/"projection.json"
        subprocess.run([sys.executable, "-B", str(ctx.layout/"reader/expert_booking.py"), "--bookings", str(book),
                        "--book-sha256", sha(data), "--out", str(proof)], check=True)
        routes = {"book": ["--bookings", str(book), "--book-sha256", sha(data)],
                  "projection": ["--booking-proof", str(proof), "--booking-proof-sha256", sha(proof.read_bytes()), "--book-sha256", sha(data)],
                  "windows": owner}
        rows = {}
        for route, args in routes.items():
            variants = {"both": witness}
            if name == "empty":
                variants["missing_repair_witness_pin"] = without(witness, "--repair-open-before-sha256")
            for variant, flags in variants.items():
                label = route + "-" + variant
                result = score(ctx, case, label, common + args + flags)
                assert result["observed_rows"] == {"stock": 8, "repair": 8}
                assert "paired_support" not in result["disposition"], (name, label, result)
                for index, arm in enumerate(("stock", "repair")):
                    if arm == "repair" and variant == "missing_repair_witness_pin":
                        assert arm + "_open_before" in result["pending"] and arm not in result["prefix"]
                        continue
                    actual = result["prefix"][arm]
                    field = "related_open_at_target" if name == "new_joint" else "open_at_target"
                    assert actual[field] == opens[index], (name, label, arm, actual)
                    if any(n>2771 for n in opens[index]):
                        assert result["exit"]==2 and "post-boundary" in result["rejected"][arm+"_open_before"]
                    else:
                        reason = result["pending"][arm+"_open_before"]
                        assert ("[2769]" if opens[index] else "line 2771") in reason, (name, label, reason)
                rows[label] = result
        records[name] = {"input": seen, "routes": rows}
    save(ctx.out/"SUMMARY.json", records)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    for name in ("custody", "fixture", "layout", "device", "out"):
        parser.add_argument("--"+name,type=Path, required=True)
    run(parser.parse_args())
