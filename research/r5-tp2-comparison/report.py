"""Offline joins of frozen collector records and original Core CLI projections."""
from __future__ import annotations

import argparse
from collections import Counter
import hashlib
import importlib.util
import json
import math
from pathlib import Path
import statistics
import uuid


def _module(name, filename):
    spec = importlib.util.spec_from_file_location(name, Path(__file__).with_name(filename))
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


analysis = _module("r5_report_statistics", "analysis.py")
bench = _module("r5_report_collector", "bench.py")  # Only its pure terminal/city helpers are called.
ARMS = ("B0", "MTP5")
CASES = tuple(f"case-{i:02d}" for i in range(16))
SEEDS = tuple(range(8))  # Actual frozen B block, not an earlier proposed seed list.
META = ("id", "case", "block", "seed", "runId", "arm", "transportEligible")
TERMINAL = {"status", "httpStatus", "error", "done", "finishReason", "content", "reasoning", "usage"}


def planned_rows():
    """Metadata only, matching bench.compile_jobs. No request generation or execution."""
    rows = []
    def add(block, key, case=None, wire=None, seed=None, fixed=False):
        rows.append(dict(id=block+"-"+key, block=block, case=case, wire=wire,
                         seed=seed, fixedLength=fixed))
    for i in range(2): add("W", str(i), CASES[i], 6, 1700+i)
    for repeat in range(2):
        for i, case in enumerate(CASES): add("A", f"{repeat}-{i}", case, 6, 5000+100*repeat+i)
    for case in CASES:
        for seed in SEEDS: add("B", f"{case}-{seed}", case, 6, seed)
    for block in ("C-xg", "C-gd"):
        for seed in range(500): add(block, str(seed), seed=seed)
    for repeat in range(4):
        for case in CASES: add("D", f"{repeat}-{case}", case, 6)
    for i in range(4):
        for repeat in range(3): add("E", f"{i}-{repeat}", seed=7000+repeat, fixed=True)
    add("F", "synthetic-colours", seed=1701)
    for case in CASES:
        for wire in (5, 6):
            for seed in (8000, 8001): add("G", f"{case}-{wire}-{seed}", case, wire, seed)
    for i in range(5): add("H", str(i), wire=6, seed=1701)
    return rows


PLAN = {row["id"]: row for row in planned_rows()}
assert Counter(row["block"] for row in PLAN.values()) == bench.BLOCK_COUNTS


def _same(a, b):
    # JSON type identity matters: Python False == 0 must not accept changed metadata.
    try:
        return json.dumps(a, sort_keys=True, allow_nan=False) == json.dumps(b, sort_keys=True, allow_nan=False)
    except (TypeError, ValueError):
        return False


def _lines(text):
    if not isinstance(text, str): raise ValueError("JSONL must be original UTF-8 text")
    lines = [] if text == "" else text.split("\n")
    if lines and lines[-1] == "": lines.pop()
    return lines  # Preserve CR, Unicode, whitespace and every other blank line, like requests.ts.


def _read_line(line):
    try:
        value = bench.probe.strict_json(line)
        return value if isinstance(value, dict) else None
    except (ValueError, TypeError):
        return None


def _finite(v):
    try:
        return type(v) in (int, float) and math.isfinite(v)
    except OverflowError:
        return False


def _numeric_summary(values):
    good = sorted(float(v) for v in values if _finite(v) and v >= 0)
    return {"observed": len(good), "unknown": len(values)-len(good),
            "median": statistics.median(good) if good else None,
            "p90_nearest_rank": good[math.ceil(.9*len(good))-1] if good else None}


def audit_arm(records, *, arm, run_id, runtime_binding_sha256, core_inputs, decoded):
    """Join all rows, including failures. Never decode raw model content in Python."""
    if arm not in ARMS or str(uuid.UUID(run_id)) != run_id:
        raise ValueError("expected fixed arm and canonical run UUID")
    if not isinstance(runtime_binding_sha256, str) or not bench.HEX64.fullmatch(runtime_binding_sha256):
        raise ValueError("expected independently frozen runtime binding SHA256")
    if not isinstance(records, list) or set(core_inputs) != {5, 6} or set(decoded) != {5, 6}:
        raise ValueError("expected records list and both original wire inputs/projections")
    rows = [row if isinstance(row, dict) else {} for row in records]
    issues, bad, forced = [], set(), set()
    reasons = {i: [] for i in range(len(rows))}
    def blocks(i):
        row = rows[i]
        key = row.get("id")
        expected = PLAN.get(key, {}) if isinstance(key, str) else {}
        return {v for v in (row.get("block"), expected.get("block"))
                if isinstance(v, str) and v in bench.BLOCK_COUNTS}
    def issue(code, i=None, *, scopes=(), wire=None, line=None, planned_id=None):
        selected = set(scopes) | (blocks(i) if i is not None else set())
        if not selected: selected = set(bench.BLOCK_COUNTS)
        item = {"reason": code, "recordIndex": i, "blocks": sorted(selected)}
        if wire is not None: item.update(wire=wire, line=line)
        if planned_id is not None: item["plannedId"] = planned_id
        issues.append(item)
        if i is None:
            if code != "MISSING_RECORD": forced.update(selected)
        else:
            forced.update(selected - blocks(i))
            bad.add(i)
            reasons[i].append(code)
    by_id = {}
    for i, row in enumerate(rows):
        key = row.get("id")
        expected = PLAN.get(key) if isinstance(key, str) else None
        if expected is None:
            issue("UNPLANNED_OR_INVALID_RECORD", i)
            continue
        by_id.setdefault(key, []).append(i)
        if any(k not in row or not _same(row[k], v) for k, v in expected.items()):
            issue("PLANNED_METADATA_MISMATCH", i)
        if (row.get("runId") != run_id or row.get("arm") != arm
                or row.get("runtimeBindingSha256") != runtime_binding_sha256):
            issue("ARM_RUN_OR_RUNTIME_BINDING_MISMATCH", i)
        if not isinstance(row.get("requestSha256"), str) or not bench.HEX64.fullmatch(row["requestSha256"]):
            issue("MISSING_REQUEST_HASH", i)
    for key, expected in PLAN.items():
        found = by_id.get(key, [])
        if not found: issue("MISSING_RECORD", scopes=(expected["block"],), planned_id=key)
        elif len(found) != 1:
            for i in found: issue("DUPLICATE_RECORD", i)
    eligible, counts = {}, {}
    for i, row in enumerate(rows):
        result = row.get("result")
        shape = (isinstance(result, dict) and TERMINAL <= set(result)
                 and isinstance(result.get("content"), str) and isinstance(result.get("reasoning"), str))
        eligible[i] = bool(shape and type(row.get("fixedLength")) is bool
                           and bench.response_eligible(row, result))
        counts[i] = bench.probe.usage_counts(result) if isinstance(result, dict) else None
        if type(row.get("transportEligible")) is not bool or row["transportEligible"] != eligible[i]:
            issue("TRANSPORT_ELIGIBILITY_MISMATCH", i)
        if not eligible[i]: reasons[i].append("TRANSPORT_INELIGIBLE")

    core, wire_audits = {}, {}
    for wire in (5, 6):
        positions = [i for i, row in enumerate(rows) if type(row.get("wire")) is int and row["wire"] == wire]
        inputs, outputs = _lines(core_inputs[wire]), _lines(decoded[wire])
        wire_scopes = {p["block"] for p in PLAN.values() if p["wire"] == wire}
        for j in range(max(len(positions), len(inputs), len(outputs))):
            i = positions[j] if j < len(positions) else None
            raw_line = inputs[j] if j < len(inputs) else None
            parsed = _read_line(raw_line) if raw_line is not None else None
            projected = _read_line(outputs[j]) if j < len(outputs) else None
            def fail(code):
                hint = parsed
                if hint is None and projected and isinstance(projected.get("rawLine"), str):
                    hint = _read_line(projected["rawLine"])
                hint_block = None
                if hint and isinstance(hint.get("id"), str):
                    hint_block = PLAN.get(hint["id"], {}).get("block")
                if hint_block is None and hint and isinstance(hint.get("block"), str):
                    hint_block = hint["block"] if hint["block"] in bench.BLOCK_COUNTS else None
                scopes = {hint_block} if hint_block is not None else (wire_scopes if i is None else ())
                issue(code, i, scopes=scopes, wire=wire, line=j+1)
            if i is None:
                fail("EXTRA_INPUT_OR_DECODED_LINE")
                continue
            if raw_line is None or projected is None:
                fail("MISSING_OR_INVALID_INPUT_OR_PROJECTION")
                continue
            row = rows[i]
            expected = {k: row.get(k) for k in META}
            expected["raw"] = row.get("result", {}).get("content") if isinstance(row.get("result"), dict) else None
            if parsed is None or set(parsed) != set(expected) or not _same(parsed, expected):
                fail("EXPORT_METADATA_OR_RAW_MISMATCH")
                continue
            if (set(projected) != {"line", "rawLine", "inputStatus", "core"}
                    or type(projected["line"]) is not int or projected["line"] != j+1
                    or projected["rawLine"] != raw_line or projected["inputStatus"] != "PARSED"):
                fail("DECODED_RAW_LINE_OR_POSITION_MISMATCH")
                continue
            value = projected["core"]
            if (not isinstance(value, dict) or set(value) != {"valid", "diagnostic", "z", "payloadKeys", "SPEAK"}
                    or type(value.get("valid")) is not bool or not isinstance(value.get("diagnostic"), dict)
                    or set(value["diagnostic"]) != {"stage", "reason", "field"}
                    or value["diagnostic"]["stage"] not in ("WIRE", "SCHEMA", "POLICY")
                    or not isinstance(value["diagnostic"]["reason"], str)
                    or (value["diagnostic"]["reason"] == "VALID") != value["valid"]
                    or not isinstance(value.get("payloadKeys"), list)
                    or not all(isinstance(k, str) for k in value["payloadKeys"])):
                fail("INVALID_CORE_PROJECTION_SHAPE")
                continue
            # Shape only. Original decoder provenance is supplied by Root; no score repair/range reinterpretation.
            z = value.get("z")
            if value["valid"] and (not isinstance(z, list) or len(z) != 7 or any(
                    not _finite(v) for v in z)):
                fail("INVALID_CORE_PROJECTION_SHAPE")
                continue
            core[i] = value
            if not value["valid"]: reasons[i].append("CORE_INVALID")
        wire_audits[str(wire)] = {"records": len(positions), "inputLines": len(inputs),
                                  "decodedLines": len(outputs)}

    qualified, city, v6 = {}, [], []
    for i, row in enumerate(rows):
        expected = PLAN.get(row.get("id")) if isinstance(row.get("id"), str) else None
        relevant = blocks(i)
        valid = i not in bad and eligible[i]
        if expected and expected["wire"] is not None:
            valid = valid and core.get(i, {}).get("valid") is True
            if i not in core: reasons[i].append("CORE_NOT_OBSERVED")
        if "B" in relevant:
            v6.append({"case": row.get("case"), "seed": row.get("seed"), "arm": arm,
                       "valid": valid, "z": core.get(i, {}).get("z")})
        for block in ("C-xg", "C-gd"):
            if block not in relevant: continue
            sentinel_row = {"sentinel": "S-"+block[2:], "arm": arm, "seed": row.get("seed"),
                            "valid": False, "category": None}
            if isinstance(row.get("result"), dict) and isinstance(row["result"].get("content"), str):
                candidate = dict(row, block=block, transportEligible=valid, seed=row.get("seed"))
                # Original helper assumes an object after JSON parsing. Other JSON types remain invalid.
                if _read_line(candidate["result"]["content"]) is not None:
                    sentinel_row = bench.sentinel_rows([candidate], arm)[0]
            city.append(sentinel_row)
            valid = valid and sentinel_row["valid"]
            if not sentinel_row["valid"]: reasons[i].append("SENTINEL_INVALID")
        qualified[i] = bool(valid and expected is not None)
    # An unassignable/extra projection invalidates its input set, never invents a request row.
    observed_city_counts = {s: {c: sum(r["sentinel"] == s and r["valid"] and r["category"] == c
        for r in city) for c in bench.CITIES} for s in ("S-xg", "S-gd")}
    if "B" in forced:
        for row in v6: row["valid"] = False
    for row in city:
        if "C-"+row["sentinel"][2:] in forced: row["valid"] = False
    summaries = {}
    for block, planned in bench.BLOCK_COUNTS.items():
        selected = [i for i in range(len(rows)) if block in blocks(i)]
        statuses = Counter()
        for i in selected:
            result = rows[i].get("result", {})
            if not isinstance(result, dict): result = {}
            finish = result.get("finishReason")
            statuses[finish if finish in ("stop", "length", "content_filter", "tool_calls") else "UNKNOWN_OR_OTHER"] += 1
        summaries[block] = {"planned": planned, "received": len(selected),
            "transportEligible": sum(eligible[i] for i in selected),
            "coreValid": sum(core.get(i, {}).get("valid") is True for i in selected),
            "qualified": sum(qualified[i] for i in selected), "finishReasons": dict(statuses),
            "http200": sum(isinstance(rows[i].get("result"), dict) and rows[i]["result"].get("httpStatus") == 200 for i in selected),
            "done": sum(isinstance(rows[i].get("result"), dict) and rows[i]["result"].get("done") is True for i in selected),
            "usageObserved": sum(counts[i] is not None for i in selected),
            "usageSums": {k: sum(counts[i][k] for i in selected if counts[i] is not None)
                          for k in ("prompt", "completion", "cached")},
            "timesMsAllRows": {k: _numeric_summary([
                rows[i].get("result", {}).get("times", {}).get(k) if isinstance(rows[i].get("result"), dict)
                and isinstance(rows[i]["result"].get("times"), dict) else None for i in selected])
                for k in ("firstDeltaMs", "firstContentMs", "totalMs")}}
    public = {"arm": arm, "runId": run_id, "runtimeBindingSha256": runtime_binding_sha256,
              "expectedRecords": 1308, "receivedRecords": len(rows),
              "qualifiedRecords": sum(qualified.values()), "blocks": summaries,
              "wireJoins": wire_audits, "issues": issues,
              "invalidInputSets": sorted(forced), "descriptiveCityCountsBeforeSetGate": observed_city_counts,
              "ineligibleRows": [{"recordIndex": i, "blocks": sorted(blocks(i)), "reasons": reasons[i]}
                                 for i in range(len(rows)) if not qualified[i]],
              "integrity": "MATCHED" if not issues else "NOT_EVALUABLE"}
    return {"summary": public, "v6Rows": v6, "sentinelRows": city}


def build_report(b0, mtp5, *, permutations=analysis.PERMUTATIONS):
    """Arm inputs are audit_arm keyword dictionaries without arm. No global PASS gate."""
    audited = [audit_arm(**value, arm=arm) for arm, value in zip(ARMS, (b0, mtp5))]
    cities = analysis.analyze_sentinels([r for a in audited for r in a["sentinelRows"]],
        categories_by_sentinel={"S-xg": bench.CITIES, "S-gd": bench.CITIES}, arms=ARMS)
    decisions = analysis.analyze_v6([r for a in audited for r in a["v6Rows"]],
        cases=CASES, seeds=SEEDS, arms=ARMS, permutations=permutations)
    summaries = [a["summary"] for a in audited]
    complete = all(s["integrity"] == "MATCHED" and s["qualifiedRecords"] == 1308 for s in summaries)
    return {"status": "COMPLETE_OFFLINE_SUMMARY" if complete else "NOT_EVALUABLE",
            "arms": summaries, "sentinels": cities, "B_v6": decisions,
            "r5QualityAcceptance": "NOT_ASSERTED", "serverPhysicalSettlement": "NOT_ASSESSED",
            "boundaries": ["No Core decoder or Host selection is implemented here; pinned Core CLI projections are inputs.",
                "E length256 is deliberate throughput termination, never complete decision acceptance.",
                "No detected shift is not equivalence; softmax(z/.7) is analysis only.",
                "B0 then MTP5 is sequential and performance can contain order drift; no randomized causal claim.",
                "This summary does not accept deployment, physical settlement, media or model quality."]}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    for arm in ARMS:
        prefix = arm.lower()
        for name in ("records", "v5-input", "v6-input", "v5-decoded", "v6-decoded", "run-id", "runtime-binding-sha256"):
            parser.add_argument("--"+prefix+"-"+name, required=True)
    parser.add_argument("--output", required=True)
    args = vars(parser.parse_args(argv))
    loaded, pins = [], []
    for arm in ARMS:
        prefix = arm.lower()
        def read(name):
            path = Path(args[prefix+"_"+name.replace("-", "_")])
            raw = path.read_bytes()
            pins.append({"arm": arm, "input": name, "path": str(path.resolve()),
                         "bytes": len(raw), "sha256": hashlib.sha256(raw).hexdigest()})
            return raw.decode("utf-8")  # No universal-newline or Unicode normalization.
        loaded.append({"records": bench.probe.strict_json(read("records")),
            "run_id": args[prefix+"_run_id"], "runtime_binding_sha256": args[prefix+"_runtime_binding_sha256"],
            "core_inputs": {w: read(f"v{w}-input") for w in (5, 6)},
            "decoded": {w: read(f"v{w}-decoded") for w in (5, 6)}})
    result = build_report(*loaded)  # Formal 9999 permutations; CLI exposes no relaxed threshold.
    for pin in pins:
        if hashlib.sha256(Path(pin["path"]).read_bytes()).hexdigest() != pin["sha256"]:
            raise ValueError("INPUT_CHANGED_DURING_ANALYSIS")
    result["inputs"] = pins
    with Path(args["output"]).open("x", encoding="utf-8", newline="\n") as stream:
        json.dump(result, stream, ensure_ascii=False, allow_nan=False, indent=2)
        stream.write("\n")
    return result


if __name__ == "__main__":
    main()
