"""Fit-only visible-text annotations; no Torch, generator, oracle or inference path."""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from datetime import date
import hashlib
import importlib.util
import json
from pathlib import Path
import re
import sys

VERSION = "TEMPORAL_TRAINING_PAIRS/1"
LABELS = ("entails", "neutral", "contradicts")
DATE = r"(\d{4}-\d{2}-\d{2})"
PREFIX = {"zh": r"^在" + DATE + r"，(.+)$", "en": r"^On " + DATE + r", (.+)$",
          "ja": r"^" + DATE + r"時点で、(.+)$"}
INTERVALS = (r"仅断言有效期\[" + DATE + "," + DATE + r"\]（含两端）",
             r"for the explicit validity interval " + DATE + " through " + DATE + r", inclusive, only\.",
             r"有効期間\[" + DATE + "," + DATE + r"\]（両端含む）だけの記録")


def require(condition, reason):
    if not condition:
        raise ValueError(reason)


def canonical(value):
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False)


def checksum(raw):
    return hashlib.sha256(raw).hexdigest()


def training_module():
    """Reuse the original admission loader without executing main or importing Torch."""
    path = Path(__file__).resolve().parents[1] / "temporal-lora" / "train.py"
    spec = importlib.util.spec_from_file_location("temporal_pairs_fit_loader", path)
    require(spec is not None and spec.loader is not None, "LOCAL_TRAIN_LOADER_REQUIRED")
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def _date(value):
    require(isinstance(value, str) and re.fullmatch(DATE, value) is not None, "VISIBLE_DATE_REQUIRED")
    date.fromisoformat(value)
    return value


def _query(item):
    require(item["lang"] in PREFIX and isinstance(item["claim"], str), "VISIBLE_CLAIM_REQUIRED")
    match = re.fullmatch(PREFIX[item["lang"]], item["claim"])
    return (_date(match[1]), match[2]) if match else (None, item["claim"])


def _owner(statement):
    match = re.fullmatch(r"([A-Za-z][A-Za-z0-9_-]*)(.*)", statement)
    return (match[1], match[2]) if match else (None, None)


def _interval(statement):
    matches = [match for pattern in INTERVALS for match in re.finditer(pattern, statement)]
    if len(matches) != 1:
        return None
    start, end = _date(matches[0][1]), _date(matches[0][2])
    return (start, end) if start <= end else None


def _evidence(item):
    return Counter((entry["recorded"], entry["statement"]) for entry in item["evidence"])


def _endpoint(record):
    return dict(itemId=record["itemId"], label=record["label"], inputSha256=record["inputSha256"])


def discover_pairs(records):
    """The same pure construction is used for index creation and training admission.

    IDs only address endpoints. Matching reads visible text/dates and label names;
    it never splits IDs or consults case/family metadata.
    """
    by_id, subject_groups = {}, defaultdict(list)
    for record in records:
        item = record["visible"]
        item_id = record["itemId"]
        require(isinstance(item_id, str) and item_id and item_id == item["itemId"] and item_id not in by_id,
                "VISIBLE_ID_BINDING")
        require(record["label"] in LABELS and re.fullmatch(r"[0-9a-f]{64}", record["inputSha256"]) is not None,
                "VISIBLE_LABEL_OR_INPUT_PIN")
        _date(item["asOf"])
        _query(item)
        for entry in item["evidence"]:
            require(_date(entry["recorded"]) <= item["asOf"] and isinstance(entry["statement"], str), "VISIBLE_RECORD")
        by_id[item_id] = record
        if len(item["evidence"]) >= 2 and record["label"] in ("entails", "neutral"):
            key = (item["lang"], item["claim"], item["asOf"], tuple(sorted(e["recorded"] for e in item["evidence"])))
            subject_groups[key].append(record)

    entries, used = [], set()

    def add(kind, a, b):
        require(a["itemId"] not in used and b["itemId"] not in used and a["itemId"] != b["itemId"], "PAIR_ENDPOINT_REUSED")
        used.update((a["itemId"], b["itemId"]))
        entries.append(dict(kind=kind, a=_endpoint(a), b=_endpoint(b)))

    for group in subject_groups.values():
        for a in (r for r in group if r["label"] == "entails"):
            ia = a["visible"]
            query_date, body = _query(ia)
            subject, _ = _owner(body)
            candidates = []
            for b in (r for r in group if r["label"] == "neutral"):
                left, right = _evidence(ia), _evidence(b["visible"])
                changed_a, changed_b = list((left - right).elements()), list((right - left).elements())
                if len(changed_a) != 1 or len(changed_b) != 1:
                    continue
                (recorded_a, statement_a), (recorded_b, statement_b) = changed_a[0], changed_b[0]
                owner_a, tail_a = _owner(statement_a)
                owner_b, tail_b = _owner(statement_b)
                interval = _interval(statement_a)
                if (query_date is not None and subject is not None and recorded_a == recorded_b
                        and owner_a == subject and owner_b is not None and owner_b != subject and tail_a == tail_b
                        and interval is not None and interval[0] <= query_date <= interval[1] <= recorded_a <= ia["asOf"]):
                    candidates.append(b)
            require(len(candidates) <= 1, "AMBIGUOUS_SUBJECT_PAIR")
            if candidates:
                add("subject", a, candidates[0])

    # The remaining neutral examples can be time candidates; already paired
    # wrong-subject examples cannot masquerade as a second time partner.
    neutral_by_body = defaultdict(list)
    for record in records:
        if record["label"] == "neutral" and record["itemId"] not in used:
            query_date, body = _query(record["visible"])
            if query_date is not None:
                neutral_by_body[(record["visible"]["lang"], body)].append(record)
    time_candidates, excluded_added = 0, 0
    for a in records:
        ia = a["visible"]
        query_a, body = _query(ia)
        if a["label"] != "contradicts" or query_a is not None or len(ia["evidence"]) != 1:
            continue
        old = ia["evidence"][0]
        interval = _interval(old["statement"])
        if interval != (ia["asOf"], ia["asOf"]) or old["recorded"] != ia["asOf"]:
            continue
        candidates = []
        evidence_a = _evidence(ia)
        for b in neutral_by_body[(ia["lang"], body)]:
            ib = b["visible"]
            query_b, _ = _query(ib)
            if ia["asOf"] < query_b <= ib["asOf"] and not (evidence_a - _evidence(ib)):
                candidates.append(b)
        require(len(candidates) <= 1, "AMBIGUOUS_TIME_PAIR")
        if not candidates:
            continue
        b = candidates[0]
        time_candidates += 1
        if evidence_a == _evidence(b["visible"]):
            add("time", a, b)
        else:
            require(sum((_evidence(b["visible"]) - evidence_a).values()) == 1, "TIME_ADDED_EVIDENCE_COUNT")
            excluded_added += 1
    entries.sort(key=lambda entry: (entry["kind"], entry["a"]["itemId"], entry["b"]["itemId"]))
    counts = Counter(entry["kind"] for entry in entries)
    languages = {kind: dict(Counter(by_id[e["a"]["itemId"]]["visible"]["lang"]
                                   for e in entries if e["kind"] == kind)) for kind in ("subject", "time")}
    stats = dict(subjectPairs=counts["subject"], timePairs=counts["time"], endpoints=len(used),
                 timeCandidates=time_candidates, excludedAddedEvidence=excluded_added, languages=languages)
    return entries, stats


def build_index(records, fit_pins):
    require(len(records) == 1080 and type(fit_pins) is list and len(fit_pins) == 6
            and all(isinstance(pin, str) and re.fullmatch(r"[0-9a-f]{64}", pin) for pin in fit_pins), "ORIGINAL_FIT_PINS_REQUIRED")
    entries, stats = discover_pairs(records)
    require((stats["subjectPairs"], stats["timePairs"], stats["endpoints"], stats["timeCandidates"], stats["excludedAddedEvidence"])
            == (180, 120, 600, 180, 60), "FROZEN_PAIR_COUNTS")
    require(stats["languages"] == {"subject": {"zh": 60, "en": 60, "ja": 60},
                                   "time": {"zh": 40, "en": 40, "ja": 40}}, "FROZEN_PAIR_LANGUAGES")
    return dict(version=VERSION, fitPins=list(fit_pins), pairs=entries), stats


def _unique_object(values):
    result = {}
    for key, value in values:
        require(key not in result, "DUPLICATE_PAIR_INDEX_KEY")
        result[key] = value
    return result


def verify_index(text, records, fit_pins):
    def reject_constant(_value):
        raise ValueError("NONFINITE_PAIR_INDEX")
    supplied = json.loads(text, object_pairs_hook=_unique_object, parse_constant=reject_constant)
    rebuilt, stats = build_index(records, fit_pins)
    require(canonical(supplied) == canonical(rebuilt), "PAIR_INDEX_RECONSTRUCTION_MISMATCH")
    return rebuilt, stats


def anchor_map(index):
    result = {}
    for entry in index["pairs"]:
        for side, other in (("a", "b"), ("b", "a")):
            item_id = entry[side]["itemId"]
            require(item_id not in result, "PAIR_ENDPOINT_REUSED")
            result[item_id] = dict(kind=entry["kind"], counterpartId=entry[other]["itemId"], anchorIsA=side == "a")
    return result


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("stage", choices=("build",))
    parser.add_argument("--prepared", nargs=2, action="append", required=True, metavar=("FILE", "SHA256"))
    parser.add_argument("--labels", required=True)
    parser.add_argument("--labels-sha256", required=True)
    parser.add_argument("--approved-root", required=True)
    parser.add_argument("--out", required=True)
    args = parser.parse_args(argv)
    loader = training_module()
    records = loader.load_fit(args.prepared, args.labels, args.labels_sha256, include_visible=True)
    fit_pins = [pin for _, pin in args.prepared] + [args.labels_sha256]
    index, stats = build_index(records, fit_pins)
    directory = loader.fresh_directory(args.approved_root, args.out)
    content = (canonical(index) + "\n").encode("utf-8")
    with (directory / "pair-index.json").open("xb") as stream:
        stream.write(content)
    report = dict(status="COMPLETE", pairIndexSha256=checksum(content), fitPins=fit_pins, **stats)
    with (directory / "pairs.json").open("x", encoding="utf-8", newline="\n") as stream:
        stream.write(canonical(report) + "\n")
    print(canonical(report))
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except Exception as error:
        print(canonical(dict(status="REFUSED", errorType=type(error).__name__, error=str(error)[:300])))
        raise SystemExit(1)
