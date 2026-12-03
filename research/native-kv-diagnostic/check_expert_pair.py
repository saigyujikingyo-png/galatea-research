"""Exercise the paired raw-archive reader with the eight-row CPU fixture and a planted change."""

import argparse
from copy import deepcopy
import hashlib
import io
import json
from pathlib import Path
import subprocess
import sys
import tarfile
from tempfile import TemporaryDirectory

import torch

from expert_repair import EXPERT_SOURCE_SHA256, PROFILES, QUANT_METHOD
from expert_pair_fixture import pack_host, processes
from expert_evidence import utc_time
from expert_booking import project_bookings
from score_expert_pair import __file__ as SCORE_SOURCE
from score_expert_pair import compare_arms, missing_arm, read_arm, verified_reader, verify_backend


def digest(data):
    return hashlib.sha256(data).hexdigest()


def pack(fixture, destination, arm, count=8, *, prior=None, variation="target", host_fault=None, reservation_number=None):
    from trace_plan import compare
    from native_gate import c0_row

    files = {p.name: p.read_bytes() for p in fixture.iterdir() if p.is_file()}
    original = [json.loads(line) for line in files["receipts.jsonl"].splitlines()]
    _, backend, _, mod, symbol, code = PROFILES[arm]
    _, proc = processes(arm)
    ledger = [
        {
            "model": {
                **original[0]["model"],
                "moe_backend": backend,
                "actual_expert_class": "vllm.model_executor.layers.fused_moe.experts."
                + mod
                + "."
                + symbol,
                "actual_expert_layers": 30,
                "expert_source_sha256": code,
                "observer_sha256": EXPERT_SOURCE_SHA256,
                "worker_process": dict(
                    proc, requests_before_attach=0, quant_methods=[QUANT_METHOD] * 30
                ),
            }
        }
    ]
    using = {}
    seen = []
    for index in range(count):
        req, ret = deepcopy(original[1 + 2 * index : 3 + 2 * index])
        result = torch.load(
            io.BytesIO(files[ret["returned"] + ".pt"]), map_location="cpu", weights_only=True
        )
        n = result["last_position"] + 1
        nonce = digest(f"cpu-pair-{arm}-{index}".encode())[:32]
        client = f"native-trace-{req['request']}-{nonce}"
        req.update(uid=client, nonce=nonce)
        result.update(uid=client + "-worker", nonce=nonce)
        trace = result["trace"]
        trace["observed_routing_selection"] = {
            name: {"dtype": dtype, "shape": [n, 8], "sha256": [digest(name.encode())] * n}
            for name, dtype in (("ids", "torch.int32"), ("weights", "torch.float32"))
        }
        width, dtype = (1408, "torch.uint8") if arm == "stock" else (2816, "torch.bfloat16")
        trace["moe_backend"] = {
            "arm": arm,
            "name": backend,
            "implementation_sha256": code,
            "ordinal": index,
            "observer_sha256": EXPERT_SOURCE_SHA256,
            "worker_process": dict(proc),
            "client_uid": client,
            "nonce": nonce,
            "token_rows_per_layer": [[n] for _ in range(30)],
            "hidden_width_dtype": [[[width, dtype]] for _ in range(30)],
        }
        if index == 3 and arm == "stock" and variation != "stable":
            # The other five ordinary rows keep identical inputs and routes. Both actual
            # downstream endpoints and both vocabularies report the planted perturbation.
            changed_stages = (
                "expert_output",
                "expert_normalized",
                "branches_merged",
                "post_ff_norm",
                "block_output",
                "next_block_input",
            )
            if variation == "vocabulary":
                changed_stages = ()
            if variation == "operand":
                changed_stages += ("expert_input", "experts_consume")
            if variation == "route-unknown":
                trace["observed_routing_selection"] = None
            if variation == "route-changed":
                trace["observed_routing_selection"]["weights"]["sha256"][42] = digest(
                    b"different route"
                )
            for stage in changed_stages:
                entry = deepcopy(trace["stages"][stage])
                entry["sha256"][42] = digest(b"planted CPU-only expert difference")
                trace["stages"][stage] = entry
            for name in ("native_logits", "sampler_logits"):
                result[name] = result[name].clone()
                result[name].view(-1)[236776] = 8
            result["argmax"] = 236776
        buf = io.BytesIO()
        torch.save(result, buf)
        raw = buf.getvalue()
        ret.update(
            uid=client,
            worker_uid=result["uid"],
            nonce=nonce,
            argmax=result["argmax"],
            sha256=digest(raw),
        )
        ledger.extend((req, ret))
        using[ret["returned"] + ".pt"] = raw
        seen.append(result)
    using["receipts.jsonl"] = b"".join(json.dumps(line).encode() + b"\n" for line in ledger)
    status = json.loads(files["wave-status.json"])
    if count == 8:

        def pair(a, b):
            detail = compare(a, b)
            for key in ("native_logits", "sampler_logits"):
                detail[key] = c0_row(
                    a[key].reshape(-1), b[key].reshape(-1), a["argmax"], b["argmax"]
                )
            return detail

        rows = seen[:6]
        ordinary = {
            "cold_against_warm": [pair(rows[0], r) for r in rows[1:]],
            "within_warm": [pair(rows[j], rows[k]) for j in range(1, 6) for k in range(j + 1, 6)],
            "emissions": [r["argmax"] for r in rows],
        }
        using["ordinary.json"] = json.dumps(ordinary).encode()
        for name in ("trace_self.json", "trace_marker.json"):
            using[name] = files[name]
    else:
        status.update(
            outcome="interrupted",
            intents=count,
            returned=count,
            arm=req["arm"],
            row_id=req["row_id"],
            completed_arms=["trace_plain_cold"],
            error="synthetic interruption after return",
        )
    using["wave-status.json"] = json.dumps(status).encode()
    return pack_host(destination, arm, using, ledger, prior=prior, fault=host_fault, reservation_number=reservation_number)


def rejected(f, message):
    try:
        f()
    except ValueError as e:
        if message not in str(e):
            raise
    else:
        raise AssertionError(f"accepted invalid input: {message}")


def check(args, root):
    reader = verified_reader(args.reader, args.device)
    sizes = (8, 8, 4)
    paths = [root / (name + ".tar") for name in ("stock", "repair", "interrupted")]
    roles = ("stock", "repair", "repair")
    packed = [pack(args.fixture, paths[0], "stock")]
    for p, n in zip(paths[1:], sizes[1:], strict=True):
        packed.append(pack(args.fixture, p, "repair", n, prior=packed[0][2]))
    hashes = [entry[0] for entry in packed]
    out = root / "score.json"
    cli = [
        sys.executable,
        "-B",
        str(Path(SCORE_SOURCE).resolve()),
        "--reader",
        str(args.reader),
        "--device",
        str(args.device),
        "--out",
        str(out),
    ]
    for role, path, (sha, (clear, release, final_sha), _) in zip(
        roles[:2], paths[:2], packed[:2], strict=True
    ):
        cli.extend(
            [
                "--" + role,
                str(path),
                "--" + role + "-sha256",
                sha,
                "--" + role + "-clearance",
                str(clear),
                "--" + role + "-release",
                str(release),
                "--" + role + "-release-sha256",
                final_sha,
            ]
        )
    ledger_lines = [""] * max(item[2]["number"] for item in packed[:2])
    for path, (_, (_, release, _), _) in zip(paths[:2], packed[:2], strict=True):
        with tarfile.open(path, "r:") as tar:
            booked = json.load(tar.extractfile("lease-pinned.json"))
        for row in (booked, json.loads(release.read_bytes())):
            ledger_lines[row["number"] - 1] = row["row"]
    ledger_path = root / "synthetic-bookings.md"
    ledger_bytes = ("\r\n".join(ledger_lines) + "\r\n").encode()
    ledger_path.write_bytes(ledger_bytes)
    ledger_sha = digest(ledger_bytes)
    booking_proof = project_bookings(ledger_bytes, ledger_sha)
    cli.extend(["--bookings", str(ledger_path), "--book-sha256", ledger_sha])
    subprocess.run(cli, check=True)
    both = json.loads(out.read_bytes())
    assert both["window_disposition"] == "pending_windows_book_prefix"
    for role in roles[:2]:
        counts = both[role]["ordinary"]
        for key, den, bad in (("cold_warm", 5, 1), ("warm_warm", 10, 4)):
            bad = bad if role == "stock" else 0
            g = counts[key]
            assert g["pairs_observed"] == g["same_inputs_and_route"] == den
            assert g["emitted_first_token_changed"] == bad
            for metric in (
                "both_tables_pass",
                "native_pass",
                "sampler_pass",
                "equal_expert_with_equal_operands",
                "equal_first_block",
            ):
                assert g[metric] == den - bad
            for r in g["pairs"]:
                if r["first_changed_stage"]:
                    assert r["first_changed_stage"] == "expert_output"
                    assert (
                        r["different_expert_positions"]
                        == r["different_block_output_positions"]
                        == [42]
                    )
    assert len(both["same_registered_row_across_backends"]) == 8
    assert both["same_registered_row_across_backends"][3]["emitted"] == [236776, 236799]
    stock = read_arm(
        paths[0], hashes[0], "wave", "stock", reader, args.device, evidence=packed[0][1]
    )
    repair = read_arm(
        paths[1], hashes[1], "wave", "repair", reader, args.device, evidence=packed[1][1]
    )
    partial = read_arm(
        paths[2], hashes[2], "wave", "repair", reader, args.device, evidence=packed[2][1]
    )
    short = compare_arms(stock, partial, reader)
    assert short["window_disposition"] == "incomplete_paired_comparison"
    assert short["repair"]["reproducible_in_this_window"] is None
    assert [
        short["repair"]["ordinary"][g]["pairs_observed"] for g in ("cold_warm", "warm_warm")
    ] == [3, 3]
    line = stock[0]["intents"][0]
    result = deepcopy(stock[1][0])
    result["trace"]["moe_backend"]["token_rows_per_layer"].pop()
    rejected(lambda: verify_backend(line, result, "stock"), "incomplete native expert layers")
    result = deepcopy(stock[1][0])
    result["trace"]["observed_routing_selection"]["ids"]["sha256"].pop()
    rejected(lambda: verify_backend(line, result, "stock"), "all eight selected")
    rejected(lambda: verify_backend(line, stock[1][0], "repair"), "wrong backend")
    rejected(
        lambda: verify_backend({**line, "uid": "other"}, stock[1][0], "stock"),
        "different physical request",
    )
    rejected(lambda: compare_arms(stock, stock, reader), "reused a physical identity")
    rejected(
        lambda: read_arm(paths[0], "0" * 64, "wave", "stock", reader, args.device),
        "archive hash differs",
    )

    expected_counts = {
        "operand": "different_input",
        "route-unknown": "route_unobserved",
        "route-changed": "different_observed_route",
        "vocabulary": "equal_expert_and_block_failed_native",
    }
    other_cases = {}
    for variation, field in expected_counts.items():
        path = root / (variation + ".tar")
        original, outer, _ = pack(args.fixture, path, "stock", variation=variation)
        arm = read_arm(path, original, "wave", "stock", reader, args.device, evidence=outer)
        verdict = compare_arms(arm, repair, reader, bookings=booking_proof)
        assert (
            verdict["window_disposition"]
            == "pending_windows_book_prefix"
        )
        groups = arm[0]["ordinary"]
        assert [groups[g][field] for g in ("cold_warm", "warm_warm")] == [1, 4]
        assert all(g["stock_signature"] == 0 for g in groups.values())
        other_cases[variation] = [groups[g][field] for g in ("cold_warm", "warm_warm")]
    missing_path = root / "started-missing-cid.tar"
    missing_sha, missing_ext, _ = pack(args.fixture, missing_path, "repair", prior=packed[0][2],
                                       host_fault="missing-original-cid")
    unbound = read_arm(missing_path, missing_sha, "wave", "repair", reader, args.device, evidence=missing_ext)
    unbound_pair = compare_arms(stock, unbound, reader)
    record = unbound_pair["repair"]
    assert record["host"]["container_status"] == "unknown_missing_original_cid" and record["host"]["generate_total"] is None
    assert record["host"]["unbound_science_intents"] == record["host"]["unbound_science_returns"] == len(record["rows"]) == 8
    assert record["reproducible_in_this_window"] is None and not unbound_pair["same_registered_row_across_backends"]
    missing = {}
    for label, tracked, closed, total in (
        ("no-wave", False, False, None),
        ("logger-open", True, False, None),
        ("closed-zero", True, True, 0),
    ):
        path = root / (label + ".tar")
        d, outer, _ = pack_host(
            path, "repair", {}, [], prior=packed[0][2], tracked=tracked, closed=closed
        )
        absent = read_arm(path, d, "wave", "repair", reader, args.device, evidence=outer)
        assert absent[0]["actual_generates"] == total
        verdict = compare_arms(stock, absent, reader)
        assert verdict["window_disposition"] == "incomplete_paired_comparison"
        assert verdict["stock"]["window_complete"] and len(verdict["stock"]["rows"]) == 8
        missing[label] = total
    standalone = compare_arms(missing_arm("stock"), repair, reader)
    assert (
        standalone["repair"]["reproducible_in_this_window"]
        and standalone["stock"]["actual_generates"] is None
    )
    assert compare_arms(stock, repair, reader)["window_disposition"] == "pending_windows_book_coverage"
    assert all(both["windows_book_checked"][arm]["book_sha256"] == ledger_sha for arm in ("stock","repair"))
    pending = read_arm(paths[0], hashes[0], "wave", "stock", reader, args.device)
    assert (
        compare_arms(pending, repair, reader)["window_disposition"]
        == "pending_physical_release_chain"
    )
    for fault, message in (
        ("wrong-worker-birth", "not in the actual CID"),
        ("prior-generate", "earlier or unregistered"),
        ("corrupt-member", "physical member bytes differ"),
    ):
        path = root / (fault + ".tar")
        d, outer, _ = pack(args.fixture, path, "stock", host_fault=fault)
        rejected(
            lambda: read_arm(path, d, "wave", "stock", reader, args.device, evidence=outer), message
        )
    for name in ("cid", "worker_birth", "executor_birth"):
        left = deepcopy(stock[0])
        left["host"][name] = repair[0]["host"][name]
        rejected(
            lambda: compare_arms((left, stock[1]), repair, reader),
            "same actual container or process",
        )
    switched = deepcopy(stock[0])
    switched["host"]["worker_birth"] = repair[0]["host"]["executor_birth"]
    rejected(
        lambda: compare_arms((switched, stock[1]), repair, reader),
        "same actual container or process",
    )
    clear, release, _ = packed[0][1]
    detached = json.loads(release.read_bytes())
    detached["raw_archive_sha256"] = "0" * 64
    damaged = root / "detached-release.json"
    damaged.write_text(json.dumps(detached))
    rejected(
        lambda: read_arm(
            paths[0],
            hashes[0],
            "wave",
            "stock",
            reader,
            args.device,
            evidence=(clear, damaged, digest(damaged.read_bytes())),
        ),
        "this reservation and first raw TAR",
    )
    for summary in (stock[0], repair[0]):
        release_proof = summary["host"]["released"]
        assert (utc_time(release_proof["spark_clearance_utc"]) - utc_time(release_proof["utc"])).total_seconds() == 12

    # Windows' own ledger must progress even when the device clock is ahead.
    early = json.loads(release.read_bytes())
    old_utc = early["utc"]
    early["utc"] = "2026-12-01T23:59:59+00:00"
    early["row"] = early["row"].replace(old_utc, early["utc"], 1)
    early["row_sha256"] = digest(early["row"].encode())
    early_path = root / "windows-release-before-reservation.json"
    early_path.write_text(json.dumps(early))
    rejected(lambda: read_arm(paths[0], hashes[0], "wave", "stock", reader, args.device,
                             evidence=(clear, early_path, digest(early_path.read_bytes()))),
             "invalid independent Windows release")
    overlapping = deepcopy(repair[0])
    overlapping["host"]["reserved_utc"] = stock[0]["host"]["reserved_utc"]
    rejected(lambda: compare_arms(stock, (overlapping, repair[1]), reader), "matching stock clearance")
    reversed_rows = deepcopy(repair[0])
    reversed_rows["host"]["reservation_number"] = stock[0]["host"]["released"]["number"]
    rejected(lambda: compare_arms(stock, (reversed_rows, repair[1]), reader), "matching stock clearance")
    altered = deepcopy(repair[0])
    altered["host"]["prior_stock_release"]["row_sha256"] = "0" * 64
    rejected(lambda: compare_arms(stock, (altered, repair[1]), reader), "matching stock clearance")
    for field, wrong, msg in (
        ("observer_sha256", "0" * 64, "wrong scientific observer"),
        ("ordinal", 1, "wrong scientific observer"),
    ):
        result = deepcopy(stock[1][0])
        result["trace"]["moe_backend"][field] = wrong
        rejected(lambda: verify_backend(line, result, "stock"), msg)
    for role, source in (("stock", stock), ("repair", repair)):
        for layout in ([2816, "torch.uint8"], [1408, "torch.bfloat16"]):
            result = deepcopy(source[1][0])
            result["trace"]["moe_backend"]["hidden_width_dtype"][0] = [layout]
            rejected(lambda: verify_backend(source[0]["intents"][0], result, role), "operand")
    assert (
        both["stock"]["host"]["cold_row_witnessed"] and both["repair"]["host"]["cold_row_witnessed"]
    )

    def counts(summary):
        return {
            k: {m: v for m, v in g.items() if m != "pairs"} for k, g in summary["ordinary"].items()
        }

    return {
        "scope": "CPU fixture with one planted change at row 3 position 42",
        "stock": counts(both["stock"]),
        "repair": counts(both["repair"]),
        "matched_inputs": len(both["same_registered_row_across_backends"]),
        "other_instabilities_cold_and_warm": other_cases,
        "incomplete_arm_verified_totals": missing,
        "started_missing_cid": {"intents": 8, "original_returns": 8, "bound_total": None,
                                "pair": unbound_pair["window_disposition"]},
        "release_bound_paired_disposition": both["window_disposition"],
        "full_book_checked": both["windows_book_checked"],
        "without_full_book": compare_arms(stock, repair, reader)["window_disposition"],
        "spark_clock_minus_windows_release_seconds": [12, 12],
        "rejected_ledger_reversals": ["within_arm_utc", "between_arm_utc", "between_arm_row"],
        "interrupted_actual_pairs": [3, 3],
        "interrupted_classification": short["window_disposition"],
        "rejected": [
            "missing_layer",
            "missing_route_position",
            "wrong_backend",
            "wrong_client",
            "reused_identity",
            "wrong_tar",
        ],
        "model_requests": 0,
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    for n in ("reader", "device", "fixture", "out"):
        p.add_argument("--" + n, type=Path, required=True)
    args = p.parse_args()
    with TemporaryDirectory(prefix="expert-pair-fixture-") as tmp:
        report = check(args, Path(tmp))
    with args.out.open("x") as f:
        json.dump(report, f, indent=2)
        f.write("\n")
