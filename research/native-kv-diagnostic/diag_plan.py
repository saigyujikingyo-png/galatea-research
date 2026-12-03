"""The preregistered diagnostic views of the existing public physical token book."""

import hashlib
import json

BOOK_SHA = "d8fd3ce7002381de496333ddb8f39bf78258f52aa7e009ca54a227836278a995"
IMAGE_SHA = "25204c2e092ce3412394c5d1679ddc4a5c2618881b117239173d6acb0a9cd652"
MATCH = "dfa1ca16f19e2a366e180c3d-original"
WRONG = "88dca330928aa5febddba26e-swapped"
ANCHOR = MATCH + "-first-reversed"
CURRENT = MATCH + "-current-reversed"
DEPTHS = tuple(range(1, 31))
GLOBALS = (6, 12, 18, 24, 30)


def encoded(x):
    return (
        json.dumps(x, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False) + "\n"
    ).encode()


def plan(inputs):
    if hashlib.sha256(encoded(inputs)).hexdigest() != BOOK_SHA:
        raise ValueError("different physical input book")
    qs = {row["id"]: row for row in inputs["questions"]}
    a, c = qs[ANCHOR], qs[CURRENT]
    m, w = (inputs["capture"][key] for key in (MATCH, WRONG))
    if [len(row["ids"]) for row in (a, c, m, w)] != [443, 431, 391, 391]:
        raise ValueError("different physical lengths")
    if any((row["start"], row["end"]) != (4, 389) for row in (a, c, m, w)):
        raise ValueError("different event positions")
    if not (a["ids"][:389] == c["ids"][:389] == m["ids"][:389] != w["ids"][:389]):
        raise ValueError("incorrect matched or mismatched event")
    schedule = (
        [("plain", a)] * 6
        + [("capture_match", m)] * 2
        + [
            ("suffix_probe", c),
            ("capture_wrong", w),
            ("self_local", a),
            ("external_local", a),
            ("wrong_local", a),
            ("all_local", a),
        ]
    )
    return [
        {
            "arm": arm,
            "row_id": row.get("id", row["event"]) + f"-d{i:02d}",
            "source_id": row.get("id", row["event"]),
            "index": i,
            **{k: row[k] for k in ("ids", "lex", "event", "start", "end")},
        }
        for i, (arm, row) in enumerate(schedule)
    ]


def decision(arm, measured, calibration):
    # Same-engine BF16 calibration is capped in advance so an inaccurate reference cannot pass itself.
    math_rel, math_peak = 1 / 256, 1 / 64
    reports = {}
    for depth, row in measured.items():
        base = calibration[depth]
        valid = base["rel_l2"] is not None and base["max_relative"] is not None
        valid = valid and base["rel_l2"] <= 1 / 64 and base["max_relative"] <= 1 / 16
        thresholds = (
            (
                min(1 / 64, max(1 / 128, 2 * base["rel_l2"] + 1 / 512)),
                min(1 / 16, max(1 / 64, 2 * base["max_relative"] + 1 / 256)),
            )
            if valid
            else (0.0, 0.0)
        )

        def within(stats, limits):
            return (
                stats["rel_l2"] is not None
                and stats["max_relative"] is not None
                and stats["rel_l2"] <= limits[0]
                and stats["max_relative"] <= limits[1]
            )

        math_ok = within(row["same_donor_dense"], (math_rel, math_peak))
        native_ok = within(row["partition_vs_native"], thresholds) if arm == "self_local" else None
        replay_ok = (
            all(within(v, (1 / 64, 1 / 16)) for v in row["replay_vs_captured"].values())
            if arm != "self_local" and depth in GLOBALS
            else None
        )
        reports[depth] = {
            "passed": valid and math_ok and native_ok is not False and replay_ok is not False,
            "calibration_usable": valid,
            "dense_pass": math_ok,
            "self_native_pass": native_ok,
            "donor_transform_pass": replay_ok,
            "native_limits": list(thresholds),
        }
    return reports
