"""Compare all frozen visual pilot arms; never select or retrain a checkpoint."""
from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path

from experiment import PLAN
from corpus import SCENARIOS, SPLITS


def read(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def finite(value):
    return type(value) in (float, int) and math.isfinite(value)


def compare(fits, evaluations):
    if len(fits) != 4 or len(evaluations) != 4:
        raise ValueError("one backbone requires both arms of both frozen seeds")
    rows, shared = {}, None
    expected_cohort = {(f"group-{group:02}-{scenario}.npz", group)
                       for group in SPLITS["sealed"] for scenario in SCENARIOS}
    for fit_path, evaluation_path in zip(fits, evaluations):
        fit, evaluation = read(fit_path), read(evaluation_path)
        key = (fit["seed"], fit["arm"])
        if key in rows or key[0] not in (1701, 2701) or key[1] not in ("reset", "carry"):
            raise ValueError("duplicate or unexpected seed/arm")
        if evaluation["split"] != "sealed" or key != (evaluation["seed"], evaluation["arm"]):
            raise ValueError("evaluation must be this exact arm's sealed result")
        cohort = [(r["scene"], r["group"]) for r in evaluation["scenes"]]
        if len(cohort) != len(expected_cohort) or set(cohort) != expected_cohort:
            raise ValueError("evaluation must contain the complete unique sealed cohort")
        if fit["status"] != "FIT_COMPLETED_NOT_QUALITY_ACCEPTED":
            raise ValueError("fit did not complete")
        if evaluation["plan"] != fit["plan"] or fit["plan"] != PLAN:
            raise ValueError("fit/evaluation plan differs")
        if evaluation["checkpoint_sha256"] != fit["final_sha256"]:
            raise ValueError("evaluation checkpoint differs")
        if sha(Path(fit_path).parent/"final.pt") != fit["final_sha256"]:
            raise ValueError("checkpoint bytes differ")
        if evaluation["feature_manifest_sha256"] != fit["feature_manifest_sha256"]:
            raise ValueError("fit/evaluation features differ")
        identity = (fit["feature_version"], fit["feature_manifest_sha256"], fit["plan"])
        if shared is not None and shared != identity:
            raise ValueError("backbone, feature cache or plan differs across arms")
        shared = identity
        rows[key] = (fit, evaluation, {"fit_sha256": sha(fit_path),
                                     "evaluation_sha256": sha(evaluation_path)})
    seeds = []
    for seed in (1701, 2701):
        reset, carry = rows[seed, "reset"], rows[seed, "carry"]
        for field in ("initial_tensors_sha256", "batch_values_sha256"):
            if reset[0][field] != carry[0][field]:
                raise ValueError("paired initialization or sampled batches differ")
        r, c = reset[1]["scene_macro"], carry[1]["scene_macro"]
        both = lambda metric: all(finite(row.get(metric)) for row in (r, c))
        reduction = ((r["miss_rate"]-c["miss_rate"])/r["miss_rate"]
                     if both("miss_rate") and r["miss_rate"] > 0 else None)
        miss_gate = None if reduction is None else reduction >= .10-1e-12
        if both("miss_rate") and r["miss_rate"] == 0 and c["miss_rate"] > 0:
            miss_gate = False
        checks = {
            "relative_miss_reduction_at_least_10_percent": miss_gate,
            "false_focus_increase_at_most_0_1_per_minute": None if not both("false_focus_per_minute") else c["false_focus_per_minute"] <= r["false_focus_per_minute"]+.1+1e-12,
            "geometry_not_worse": None if not both("geometry_mse") else c["geometry_mse"] <= r["geometry_mse"]+1e-12,
            "active_acquisition_at_least_0_8": None if not finite(c.get("active_acquisition")) else c["active_acquisition"] >= .8,
            "unsupported_query_selection_at_most_0_05": None if not finite(c.get("unsupported_query_selection_rate")) else c["unsupported_query_selection_rate"] <= .05,
        }
        primary = list(checks.values())[:3]
        status = "FAIL" if False in primary else "INCONCLUSIVE" if None in primary else "PASS"
        seeds.append({"seed": seed, "primary": status, "checks": checks,
                      "relative_miss_reduction": reduction, "reset": r, "carry": c,
                      "receipts": {"reset": reset[2], "carry": carry[2]}})
    primary_statuses = [r["primary"] for r in seeds]
    primary = "FAIL" if "FAIL" in primary_statuses else "INCONCLUSIVE" if "INCONCLUSIVE" in primary_statuses else "PASS"
    return {"scope": "paired synthetic RGB pilot; no live affect or real-world acceptance",
            "feature_version": shared[0], "feature_manifest_sha256": shared[1],
            "plan": shared[2], "primary": primary, "seeds": seeds,
            "secondary_pass_both_seeds": all(r["checks"][k] is True for r in seeds for k in
                ("active_acquisition_at_least_0_8", "unsupported_query_selection_at_most_0_05")),
            "checkpoint_selection": "NONE_ALL_FIXED_FINAL_ARMS_REPORTED"}


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--fits", type=Path, nargs=4, required=True)
    parser.add_argument("--evaluations", type=Path, nargs=4, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    result = compare(args.fits, args.evaluations)
    with args.output.open("x", encoding="utf-8") as f:
        json.dump(result, f, indent=2, allow_nan=False)
        f.write("\n")
    print(json.dumps({"primary": result["primary"],
                      "secondary_pass_both_seeds": result["secondary_pass_both_seeds"]}))
