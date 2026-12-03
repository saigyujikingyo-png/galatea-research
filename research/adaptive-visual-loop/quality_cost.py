"""Pair held-out visual trajectories on the original source, then compare cost at quality."""

import argparse
from collections import defaultdict
from dataclasses import dataclass
import hashlib
import json
import math
from pathlib import Path
from statistics import fmean


NATIVE_SHA256 = "18a664732d19cd7163aeec8b095378345fc0c4a4f297d0ab72db60b36e5bf59d"
NATIVE_IMAGES = {"dev": (19924, 20247), "test": (23666, 27932)}
NATIVE_ARMS = {"fixed": (None,), **dict.fromkeys(("time", "space", "joint"), (31, 47, 73))}
CONTINUATION_SHA256 = "449fa8528792e1a7e960438daef6b3d870c5eb294c579c734aebe082f0d6d1e8"
CONTINUATION_IMAGES = {"train": (285, 6012, 7991, 12667, 13004, 15272, 15746, 19402), **NATIVE_IMAGES}
CONTINUATION_ARMS = {"fixed-baseline": (None,), **dict.fromkeys(("common-theta", "pi", "theta"), (31, 47, 73))}
GRID = tuple(i / 30 for i in range(90))
MEASURES = ("error", "unknown", "calls", "input_pixels")


@dataclass(frozen=True)
class Score:
    error: float
    unknown: float
    calls: float
    input_pixels: float


def average(scores):
    return Score(*(fmean(getattr(s, field) for s in scores) for field in MEASURES))


def is_number(x):
    return type(x) in (int, float) and math.isfinite(x)


def score(row, grid):
    if row["complete"] is not True or tuple(row["times"]) != grid:
        raise ValueError("incomplete trajectory or different time grid")
    # The design fixes uniform ticks starting at zero. The last tick has one
    # full interval before the common endpoint, as in the original evaluator.
    quality = []
    for key in ("errors", "unknown"):
        values = row[key]
        if len(values) != len(grid) or not all(is_number(x) and 0 <= x <= 1 for x in values):
            raise ValueError("missing or invalid labeled tick: " + key)
        quality.append(fmean(values))
    calls, pixels = row["calls"], row["preprocess_pixels"]
    if any(type(x) is not int or x < 0 for x in (calls, pixels)) or bool(calls) != bool(pixels):
        raise ValueError("invalid recognizer calls or input pixels")
    return Score(*quality, calls, pixels)


def compare(rows, *, images, variants, arms, reference, grid=GRID, margins=None):
    if reference not in arms or not grid or grid[0] != 0:
        raise ValueError("reference and uniform grid required")
    if len(grid) > 1 and (grid[1] <= 0 or any(
            not math.isclose(t, i * grid[1], rel_tol=1e-12, abs_tol=1e-12)
            for i, t in enumerate(grid))):
        raise ValueError("expected a uniform grid from zero")
    if margins is not None and (len(margins) != 2 or not all(
            is_number(x) and 0 <= x <= 1 for x in margins)):
        raise ValueError("specify both quality margins between zero and one")
    expected = {(image, variant, arm, seed) for image in images for variant in variants
                for arm, seeds in arms.items() for seed in seeds}
    by_source = defaultdict(list)
    for row in rows:
        key = (row["image_id"], row["variant"], row["arm"], row["seed"])
        if key not in expected:
            raise ValueError("extra or duplicate trajectory: " + str(key))
        expected.remove(key)
        by_source[row["arm"], row["image_id"]].append(score(row, grid))
    if expected:
        raise ValueError(f"missing {len(expected)} paired trajectories")

    # Replicate variants and optimizer seeds belong to their original image.
    sources = {arm: {image: average(by_source[arm, image]) for image in images} for arm in arms}
    output = {}
    for arm, cohort in sources.items():
        delta = []
        for image, candidate in cohort.items():
            baseline = sources[reference][image]
            delta.append(dict(source=image, error=candidate.error - baseline.error,
                              unknown=candidate.unknown - baseline.unknown,
                              calls_saved=baseline.calls - candidate.calls,
                              input_pixels_saved=baseline.input_pixels - candidate.input_pixels))
        candidate = average(list(cohort.values()))
        baseline = average(list(sources[reference].values()))
        worst_error = max(d["error"] for d in delta)
        worst_unknown = max(d["unknown"] for d in delta)
        cheaper_everywhere = all(d["calls_saved"] > 0 and d["input_pixels_saved"] > 0 for d in delta)
        cheaper = candidate.calls < baseline.calls and candidate.input_pixels < baseline.input_pixels
        output[arm] = dict(mean=vars(candidate), paired_sources=delta,
                           share_of_reference_calls_saved=(1 - candidate.calls / baseline.calls
                                                           if baseline.calls else None),
                           required_error_margin=max(0, worst_error),
                           required_unknown_margin=max(0, worst_unknown),
                           cheaper_on_every_source=cheaper_everywhere,
                           mean_quality_and_cost_within_margins=(
                               None if margins is None else cheaper and
                               candidate.error - baseline.error <= margins[0] and
                               candidate.unknown - baseline.unknown <= margins[1]),
                           every_source_quality_and_mean_cost_within_margins=(
                               None if margins is None else
                               cheaper and worst_error <= margins[0] and worst_unknown <= margins[1]))
    # The frontier contains observed operating points only; it does not
    # interpolate a fictitious policy between different recognizer schedules.
    vectors = {arm: tuple(v["mean"][metric] for metric in MEASURES) for arm, v in output.items()}
    frontier = [arm for arm, point in vectors.items()
                if not any(all(a <= b for a, b in zip(other, point)) and
                           any(a < b for a, b in zip(other, point)) for other in vectors.values())]
    return dict(reference=reference, original_source_count=len(images), supplied_margins=margins,
                observed_pareto_arms=frontier, arms=output)


def native_report(path, margins):
    payload = path.read_bytes()
    digest = hashlib.sha256(payload).hexdigest()
    if digest == NATIVE_SHA256:
        name, images, arms, reference = "November 15 original", NATIVE_IMAGES, NATIVE_ARMS, "fixed"
    elif digest == CONTINUATION_SHA256:
        name, images, arms, reference = ("November 16 continuation", CONTINUATION_IMAGES,
                                         CONTINUATION_ARMS, "fixed-baseline")
    else:
        raise ValueError("input differs from both frozen native evaluations")
    rows = json.loads(payload)
    return dict(dataset=name, sha256=digest,
                dense="NOT_MEASURED", hardware_cost_by_arm="NOT_MEASURED",
                splits={split: compare([r for r in rows if r["split"] == split], images=ids,
                                       variants=(0, 1), arms=arms, reference=reference, margins=margins)
                        for split, ids in images.items()})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--margins", nargs=2, type=float, metavar=("ERROR", "UNKNOWN"),
                        help="Optional descriptive ceilings; not a population noninferiority test")
    modes = parser.add_subparsers(dest="mode", required=True)
    modes.add_parser("native").add_argument("evaluation", type=Path)
    modes.add_parser("fixture")
    args = parser.parse_args()
    if args.mode == "native":
        report = native_report(args.evaluation, args.margins)
    else:
        from cost_fixture import fixture_report
        report = fixture_report(compare, args.margins)
    print(json.dumps(report, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
