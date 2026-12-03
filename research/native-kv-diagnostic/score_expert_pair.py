"""Score two separately identified Spark expert-backend arms from their original TARs."""

import argparse
import hashlib
import importlib.util
import io
import json
import re
from pathlib import Path, PurePosixPath
import sys
import tarfile

import torch

from expert_evidence import TAGS, members_of, physical, utc_instant
from expert_booking import bind_booking, load_projection, project_bookings
from expert_prefix import BOUNDARY, MissingPrefix, pinned, read_native, require_early_witness, require_postcut_witness
from expert_windows_audit import read_ticket_audit, verify_pair_prefix

OBSERVER_SHA = "f1a327a07ac4402eeb0548c2131c6cc5dd163de737ad3c3e97a3b1d2cc2ce6e4"


def pin_observer():
    paths = [
        Path(__file__).with_name("expert_repair.py"),
        Path(__file__).resolve().parent.parent / "device/expert_repair.py",
    ]
    found = [p.resolve() for p in paths if p.is_file()]
    if len(found) != 1 or hashlib.sha256(found[0].read_bytes()).hexdigest() != OBSERVER_SHA:
        raise ValueError("different frozen expert_repair source")
    loaded = sys.modules.get("expert_repair")
    if loaded is not None and Path(loaded.__file__).resolve() != found[0]:
        raise ValueError("different already-imported scientific observer")
    sys.path.insert(0, str(found[0].parent))


READER_SHA = "8756c0cec6d9ce18cc34bf089f33de70af602982decda9545db8cec19e4bc918"
DEVICE_SHA = "36a64299184f01f34a8293adc476493b2d9a22496ea1fa9107cfb457569a5033"


def verified_reader(file, device):
    if not __debug__:
        raise RuntimeError("the original independent reader requires Python assertions")
    if hashlib.sha256(file.read_bytes()).hexdigest() != READER_SHA:
        raise ValueError("different original independent trace reader")
    manifest = (device / "DEVICE.json").read_bytes()
    if hashlib.sha256(manifest).hexdigest() != DEVICE_SHA:
        raise ValueError("different original eight-row science device")
    for name, expected in json.loads(manifest)["files"].items():
        data = (device / name).read_bytes()
        if len(data) != expected["bytes"] or hashlib.sha256(data).hexdigest() != expected["sha256"]:
            raise ValueError(f"changed original science file {name}")
    sys.path.insert(0, str(device))
    pin_observer()
    spec = importlib.util.spec_from_file_location("independent_first_block_reader", file)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def verify_backend(record, result, arm, model=None):
    from expert_repair import PROFILES, OPERAND

    entry = result["trace"]["moe_backend"]
    _, name, _, _, _, digest = PROFILES[arm]
    if (entry["arm"], entry["name"], entry["implementation_sha256"]) != (arm, name, digest):
        raise ValueError("wrong backend or implementation in the actual request")
    if (entry["client_uid"], entry["nonce"]) != (record["uid"], record["nonce"]):
        raise ValueError("expert evidence is attached to a different physical request")
    if entry["observer_sha256"] != OBSERVER_SHA or entry["ordinal"] != result["index"]:
        raise ValueError("wrong scientific observer source or physical ordinal")
    if model is not None:
        wanted = {k: model["worker_process"][k] for k in ("pid", "birth_ticks", "boot_id")}
        if entry["worker_process"] != wanted:
            raise ValueError("hot row from a different worker process")
    route = result["trace"]["observed_routing_selection"]
    if route is not None:
        if set(route) != {"ids", "weights"}:
            raise ValueError("partial observed route")
        positions = result["last_position"] + 1
        for key, digest_rows in route.items():
            valid = (
                ("torch.int32", "torch.int64")
                if key == "ids"
                else ("torch.float32", "torch.bfloat16", "torch.float16")
            )
            if (
                digest_rows["dtype"] not in valid
                or digest_rows["shape"] != [positions, 8]
                or len(digest_rows["sha256"]) != positions
                or any(re.fullmatch("[0-9a-f]{64}", d) is None for d in digest_rows["sha256"])
            ):
                raise ValueError(
                    "route did not observe all eight selected experts at every position"
                )
    rows = entry["token_rows_per_layer"]
    widths = entry["hidden_width_dtype"]
    if len(rows) != 30 or len(widths) != 30:
        raise ValueError("incomplete native expert layers")
    for chunks, shapes in zip(rows, widths, strict=True):
        if (
            any(type(n) is not int or n <= 0 for n in chunks)
            or sum(chunks) != result["last_position"] + 1
        ):
            raise ValueError("missing or extra expert row in registered request")
        if len(shapes) != len(chunks):
            raise ValueError("missing internal expert operand shape")
        for width, dtype in shapes:
            if (width, dtype) != OPERAND[arm]:
                raise ValueError("wrong expert operand layout")


def read_arm(archive, expected_sha, wave, arm, reader, device, *, evidence=None,
             reservation_writer="Claude", release_writer="Claude"):
    with archive.open("rb") as stream:
        if hashlib.file_digest(stream, "sha256").hexdigest() != expected_sha:
            raise ValueError(f"{arm} owner archive hash differs")
    prefix = PurePosixPath(wave)
    if prefix.is_absolute() or ".." in prefix.parts:
        raise ValueError("invalid wave prefix")
    rows, traces = [], {}
    with tarfile.open(archive, "r:*") as tar:
        all_members = members_of(tar, arm)

        def raw(name):
            return tar.extractfile(all_members[name]).read()

        members = {
            PurePosixPath(k).name: v
            for k, v in all_members.items()
            if PurePosixPath(k).parent == prefix
        }

        def read(name):
            return tar.extractfile(members[name]).read()

        if "wave-status.json" not in members:
            if members:
                raise ValueError("wave data exist without a settled science status")
            host = physical(
                raw, all_members, arm, [], [], None, False, evidence, OBSERVER_SHA, expected_sha,
                reservation_writer=reservation_writer, release_writer=release_writer,
            )
            return missing_arm(arm, host=host, archive_sha=expected_sha)
        original = reader.run(read, set(members), device)
        ledger = [json.loads(row) for row in read("receipts.jsonl").splitlines()]
        models = [line["model"] for line in ledger if "model" in line]
        intents = [
            {key: line[key] for key in ("index", "uid", "nonce")}
            for line in ledger
            if "request" in line
        ]
        for line in ledger:
            if "request" in line and (
                line["request"] != line["arm"] + "-" + line["row_id"]
                or line["uid"] != "native-trace-" + line["request"] + "-" + line["nonce"]
                or not re.fullmatch(r"[0-9a-f]{32}", line["nonce"])
            ):
                raise ValueError("invalid original generate UID or nonce")
        if len(models) > 1 or (intents and (not models or "model" not in ledger[0])):
            raise ValueError("no unambiguous attachment before the first request")
        model = models[0] if models else None
        from expert_repair import PROFILES

        _, backend, _, modname, symbol, code_sha = PROFILES[arm]
        if model is not None and (
            model.get("moe_backend"),
            model.get("actual_expert_class"),
            model.get("actual_expert_layers"),
            model.get("expert_source_sha256"),
        ) != (
            backend,
            "vllm.model_executor.layers.fused_moe.experts." + modname + "." + symbol,
            30,
            code_sha,
        ):
            raise ValueError("wrong loaded backend at attach")
        for line in ledger:
            if "returned" not in line:
                continue
            if model is None:
                raise ValueError("missing attach identity for a returned model request")
            result_bytes = read(line["returned"] + ".pt")
            result = torch.load(io.BytesIO(result_bytes), map_location="cpu", weights_only=True)
            verify_backend(line, result, arm, model)
            traces[result["index"]] = result
            rows.append(
                {
                    "row": result["index"],
                    "uid": result["uid"],
                    "nonce": result["nonce"],
                    "emitted": result["argmax"],
                }
            )
        host = physical(
            raw,
            all_members,
            arm,
            intents,
            [row for row in ledger if "returned" in row],
            model,
            original["status"]["outcome"] == "complete",
            evidence,
            OBSERVER_SHA,
            expected_sha,
            reservation_writer=reservation_writer,
            release_writer=release_writer,
        )
    summary = {
        "host": host,
        "archive_sha256": expected_sha,
        "wave": wave,
        "status": original["status"],
        "rows": rows,
        "intents": intents,
        "consumer_witnesses": original["passed_consumer_rows"],
        "ordinary": {},
    }
    successful = 0
    for name, group in original["ordinary"].items():
        pairs = [measure(pair) for pair in group["pairs"]]
        counts = {
            "pairs_observed": len(pairs),
            "different_input": sum(not r["same_expert_inputs"] for r in pairs),
            "route_unobserved": sum(not r["route_observed"] for r in pairs),
            "different_observed_route": sum(
                r["route_observed"] and not r["same_actual_route"] for r in pairs
            ),
            "stock_signature": sum(r["same_inputs_route_changed_expert"] for r in pairs),
            "equal_expert_changed_block": sum(
                r["equal_expert_with_equal_operands"]
                and bool(r["different_block_output_positions"])
                for r in pairs
            ),
            "equal_expert_and_block_failed_native": sum(
                r["equal_expert_with_equal_operands"]
                and not r["different_block_output_positions"]
                and not r["native_logits"]["passed"]
                for r in pairs
            ),
            "equal_expert_and_block_failed_sampler": sum(
                r["equal_expert_with_equal_operands"]
                and not r["different_block_output_positions"]
                and not r["sampler_logits"]["passed"]
                for r in pairs
            ),
            "same_inputs_and_route": sum(
                r["same_expert_inputs"] and r["same_actual_route"] for r in pairs
            ),
            "equal_expert_with_equal_operands": sum(
                r["equal_expert_with_equal_operands"] for r in pairs
            ),
            "equal_first_block": sum(not r["different_block_output_positions"] for r in pairs),
            "native_pass": sum(r["native_logits"]["passed"] for r in pairs),
            "sampler_pass": sum(r["sampler_logits"]["passed"] for r in pairs),
            "both_tables_pass": sum(
                r["native_logits"]["passed"] and r["sampler_logits"]["passed"] for r in pairs
            ),
            "emitted_first_token_changed": sum(r["emitted"][0] != r["emitted"][1] for r in pairs),
        }
        summary["ordinary"][name] = {**counts, "pairs": pairs}
        successful += sum(
            r["equal_expert_with_equal_operands"]
            and not r["different_block_output_positions"]
            and r["native_logits"]["passed"]
            and r["sampler_logits"]["passed"]
            for r in pairs
        )
    # A partial arm has eligible measurements, but no disposition on the full-window question.
    summary["window_complete"] = (
        original["status"]["outcome"] == "complete" and original["passed_consumer_rows"] == 8
        and host["cold_row_witnessed"]
    )
    summary["reproducible_in_this_window"] = (
        successful == 15 if summary["window_complete"] else None
    )
    # Within-arm raw deltas remain available. Cross-backend comparisons need two bound endpoints.
    return summary, {} if host.get("container_status") == "unknown_missing_original_cid" else traces


def measure(pair):
    changes = pair["changed_positions"]
    routes = pair["observed_route_changes"]
    inputs_equal = not changes.get("experts_consume") and not changes.get("experts_consume_logits")
    routes_equal = routes == {"ids": [], "weights": []}
    diff = changes.get("expert_output", [])
    return {
        "rows": pair["indices"],
        "same_expert_inputs": inputs_equal,
        "route_observed": routes is not None,
        "same_actual_route": routes_equal,
        "actual_route_different_positions": routes,
        "same_inputs_route_changed_expert": inputs_equal and routes_equal and bool(diff),
        "different_expert_positions": diff,
        "different_block_output_positions": changes.get("block_output", []),
        "equal_expert_with_equal_operands": inputs_equal and routes_equal and not diff,
        "first_changed_stage": pair["first_observed"],
        "emitted": pair["emitted"],
        "native_logits": pair["native_logits"],
        "sampler_logits": pair["sampler_logits"],
    }


def missing_arm(arm, *, host=None, archive_sha=None):
    # An absent return is unknown. A closed, authenticated logger is positive evidence of zero.
    return {
        "arm": arm,
        "host": host,
        "archive_sha256": archive_sha,
        "status": {"outcome": "wave_absent"},
        "intents": [],
        "rows": [],
        "consumer_witnesses": None,
        "ordinary": {},
        "window_complete": False,
        "reproducible_in_this_window": None,
        "actual_generates": host["generate_total"] if host else None,
    }, {}


def separate_workers(a, b):
    def observed_births(record):
        return {
            tuple(record[k]) for k in ("worker_birth", "executor_birth") if record[k] is not None
        }

    if (a["cid"] is not None and a["cid"] == b["cid"]) or observed_births(a) & observed_births(b):
        raise ValueError("same actual container or process reused between arms")
    if a["lease_sha256"] == b["lease_sha256"] or a["reservation_number"] >= b["reservation_number"]:
        raise ValueError("stock and repair must occupy distinct ordered windows")
    if a["released"] is None:
        return
    prior = b["prior_stock_release"]
    release = a["released"]
    if (
        not prior
        or prior["ticket"] != a["ticket"]
        or prior["state"] != "RELEASED"
        or any(prior[k] != release[k] for k in ("number", "row_sha256", "clearance_sha256", "utc"))
        or release["number"] >= b["reservation_number"]
        or utc_instant(release["utc"]) > utc_instant(b["reserved_utc"])
    ):
        raise ValueError("repair lease lacks the matching stock clearance and release")


def compare_arms(stock, repair, reader, *, bookings=None, owner_audits=None, owner_prefixes=None, pending=None, rejected=None):
    a, old = stock
    b, new = repair
    for field in ("uid", "nonce"):
        if {item[field] for item in a["intents"]} & {item[field] for item in b["intents"]}:
            raise ValueError("stock and repair reused a physical identity")
    if {row["uid"] for row in a["rows"]} & {row["uid"] for row in b["rows"]}:
        raise ValueError("stock and repair reused a worker UID")
    if a["host"] and b["host"]:
        separate_workers(a["host"], b["host"])
    paired = []
    for index in sorted(old.keys() & new.keys()):
        left, right = old[index], new[index]
        if any(
            left[key] != right[key]
            for key in ("row_id", "source_id", "ids_sha256", "embeddings_sha256", "last_position")
        ):
            raise ValueError("cross-arm data are not from the same registered input")
        paired.append(measure(reader.pair(left, right)))
    booking_checks = {}
    prefix_ok = None
    if owner_audits is not None:
        if bookings is not None:
            raise ValueError("use one independent Windows proof route")
        for name, record in (("stock", a), ("repair", b)):
            audit, host = owner_audits.get(name), record["host"]
            if audit is None or not host or not host["released"]:
                continue
            release = host["released"]
            for key, expected in (("ticket", host["ticket"]), ("reserved", host["reservation_number"]),
                                  ("reserved_row_sha256", host["row_sha256"]), ("reserved_utc", host["reserved_utc"]),
                                  ("released", release["number"]), ("released_row_sha256", release["row_sha256"]),
                                  ("released_utc", release["utc"]), ("clearance_sha256", release["clearance_sha256"]),
                                  ("first_tar_sha256", record["archive_sha256"]), ("release_sha256", release["release_sha256"])):
                if audit[key] != expected:
                    raise ValueError("Windows audit differs from physical arm: " + key)
            booking_checks[name] = {k: v for k, v in audit.items() if k != "prior_audit"}
        if set(booking_checks) == {"stock", "repair"}:
            try:
                prefix_ok = verify_pair_prefix(owner_audits["stock"], owner_audits["repair"])
            except (KeyError, TypeError, ValueError) as exc:
                if rejected is None:
                    raise
                rejected["stock_to_repair"] = str(exc)
    if bookings is not None:
        for record in (a, b):
            host = record["host"]
            if host and host["released"]:
                try:
                    booking_checks[host["arm"]] = bind_booking(bookings, host)
                except MissingPrefix as exc:
                    if pending is None:
                        raise
                    pending[host["arm"]] = str(exc)
                except ValueError as exc:
                    if rejected is None:
                        raise
                    rejected[host["arm"]] = str(exc)
    if rejected:
        disposition = "windows_evidence_rejected"
    elif not a["window_complete"] or not b["window_complete"]:
        disposition = "incomplete_paired_comparison"
    elif not (a["host"]["released"] and b["host"]["released"]):
        disposition = "pending_physical_release_chain"
    elif set(booking_checks) != {"stock", "repair"}:
        disposition = "pending_windows_book_coverage"
    elif pending or prefix_ok is False or not all((owner_prefixes or {}).get(k, {}).get("verified") for k in ("stock","repair")):
        disposition = "pending_windows_book_prefix"
    elif not b["reproducible_in_this_window"]:
        disposition = "candidate_did_not_reach_repeatability"
    elif a["reproducible_in_this_window"]:
        disposition = "both_arms_stable"
    elif any(g["stock_signature"] for g in a["ordinary"].values()):
        disposition = "paired_support_on_registered_question_in_separate_windows"
    else:
        disposition = "candidate_stable_stock_target_instability_not_reproduced"
    prefix_scopes = {record["verified"] for record in (owner_prefixes or {}).values() if record.get("verified")}
    if len(prefix_scopes) > 1:
        disposition = "windows_evidence_rejected"
        if rejected is not None:
            rejected["pair_scope"] = "one prefix is a fixture while the other is original"
    elif prefix_scopes == {"synthetic"} and disposition in (
        "candidate_did_not_reach_repeatability", "both_arms_stable",
        "paired_support_on_registered_question_in_separate_windows", "candidate_stable_stock_target_instability_not_reproduced",
    ):
        disposition = "synthetic_" + disposition
    return {
        "windows_open_before": owner_prefixes or {},
        "scope": "one registered question in two independent windows; the 5 and 10 within-arm pairs share rows",
        "stock": a,
        "repair": b,
        "window_disposition": disposition,
        "windows_book_checked": booking_checks,
        "windows_owner_prefix_verified": prefix_ok,
        "same_registered_row_across_backends": paired,
        "cross_arm_meaning": "backend shift on matched inputs; within-engine repeatability is scored separately",
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--reader", type=Path, required=True)
    parser.add_argument("--device", type=Path, required=True)
    for name in ("stock", "repair"):
        parser.add_argument("--" + name, type=Path)
        parser.add_argument("--" + name + "-sha256")
        parser.add_argument("--" + name + "-clearance", type=Path)
        parser.add_argument("--" + name + "-release", type=Path)
        parser.add_argument("--" + name + "-release-sha256")
        parser.add_argument("--" + name + "-booked", type=Path)
        parser.add_argument("--" + name + "-ledger-audit", type=Path)
        parser.add_argument("--" + name + "-ledger-audit-sha256")
        parser.add_argument("--" + name + "-open-before", type=Path)
        parser.add_argument("--" + name + "-open-before-sha256")
        parser.add_argument("--" + name + "-wave", default="wave")
    book = parser.add_mutually_exclusive_group()
    book.add_argument("--bookings", type=Path, help="owner-local, complete read-only Windows book")
    book.add_argument("--booking-proof", type=Path, help="independently pinned owner projection of the complete book")
    parser.add_argument("--book-sha256", help="independent Windows whole-book SHA at the cut")
    parser.add_argument("--booking-proof-sha256")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    pending, rejected, owner_prefixes = {}, {}, {}
    bookings = None
    snapshot_route = any((args.bookings, args.booking_proof, args.book_sha256, args.booking_proof_sha256))
    if snapshot_route:
        if bool(args.bookings or args.booking_proof) != bool(args.book_sha256) or bool(args.booking_proof) != bool(args.booking_proof_sha256):
            pending["snapshot"] = "missing booking snapshot, projection or independent SHA"
        else:
            try:
                bookings = (project_bookings(args.bookings.read_bytes(), args.book_sha256) if args.bookings
                            else load_projection(args.booking_proof, args.booking_proof_sha256, args.book_sha256))
            except FileNotFoundError:
                pending["snapshot"] = "booking snapshot or projection unavailable"
            except (KeyError, TypeError, ValueError) as exc:
                rejected["snapshot"] = str(exc)
    reader = verified_reader(args.reader, args.device)
    values = []
    owner_audits = {}
    if not args.stock and not args.repair:
        parser.error("supply at least one original archive")
    for arm in ("stock", "repair"):
        archive = getattr(args, arm)
        sha = getattr(args, arm + "_sha256")
        release = tuple(
            getattr(args, arm + x) for x in ("_clearance", "_release", "_release_sha256")
        )
        if archive is None or not sha or not archive.is_file():
            if any((archive, sha, *release)):
                pending[arm] = "missing original archive or its independent SHA"
            values.append(missing_arm(arm))
            continue
        if any(release) and (not all(release) or not all(path.is_file() for path in release[:2])):
            pending[arm] = "missing clearance, Windows release or independent release pin"
            release = (None,None,None)
        value = read_arm(archive, sha, getattr(args, arm + "_wave"), arm, reader, args.device,
                         evidence=release if all(release) else None)
        values.append(value)
        host = value[0]["host"]
        audit, pin, booked = (getattr(args, arm + suffix) for suffix in ("_ledger_audit", "_ledger_audit_sha256", "_booked"))
        binding = None
        interval = []
        if snapshot_route:
            if any((audit,pin,booked)):
                parser.error("use the whole-book route or the ledger owner's per-arm audits")
            if bookings:
                projection = bookings["tickets"][TAGS[arm]]
                binding = projection.get("reservation_write")
                interval = projection.get("interval_other_lines", [])
        elif all((audit,pin,booked,*release)):
            try:
                owner = pinned(audit,pin,"Windows owner audit")
                target = owner["reservation"]
                if (owner["ticket"],target["number"],target["row_sha256"]) != (TAGS[arm],host["reservation_number"],host["row_sha256"]):
                    raise ValueError("owner audit target differs from physical arm")
                binding = {"until":target["until"],
                           "before_candidates":[{"bytes":target["book_before_bytes"],"sha256":target["book_before_sha256"]}],
                           "through":{"bytes":target["book_after_bytes"],"sha256":target["book_after_sha256"]},
                           "snapshot":{"bytes":owner["current_book_bytes"],"sha256":owner["current_book_sha256"]}}
                interval = owner["interval_other_lines"]
                owner_audits[arm] = read_ticket_audit(audit,pin,booked,release[1],ticket=TAGS[arm],
                    first_tar_sha=sha,clearance_sha=hashlib.sha256(release[0].read_bytes()).hexdigest())
            except (FileNotFoundError,MissingPrefix) as exc:
                pending[arm+"_audit"] = str(exc)
            except (KeyError,TypeError,ValueError) as exc:
                rejected[arm+"_audit"] = str(exc)
        else:
            pending[arm+"_audit"] = "missing per-arm Windows audit, independent pin, BOOKED or physical release"
        try:
            witness, evidence = read_native(getattr(args,arm+"_open_before"),getattr(args,arm+"_open_before_sha256"),host,binding)
            owner_prefixes[arm] = evidence
            if witness["target"]["number"] <= BOUNDARY["line"]:
                scope = require_early_witness(witness, evidence)
                if any(row.get("classification") != "other" for row in interval):
                    raise MissingPrefix("independent explanations for other interval rows missing")
                evidence["verified"] = scope
            else:
                require_postcut_witness(witness, evidence)
        except MissingPrefix as exc:
            pending[arm+"_open_before"] = str(exc)
        except (KeyError,TypeError,ValueError) as exc:
            rejected[arm+"_open_before"] = str(exc)
    result = compare_arms(*values, reader, bookings=bookings, owner_audits=owner_audits or None,
                          owner_prefixes=owner_prefixes, pending=pending, rejected=rejected)
    result["windows_evidence_rejected"] = rejected
    result["pending_evidence"] = pending
    with args.out.open("x") as f:
        json.dump(result, f, ensure_ascii=False, allow_nan=False, indent=2)
        f.write("\n")
    if rejected:
        raise SystemExit(2)
