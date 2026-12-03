"""Read-only paired DINOv2/DINOv3 comparison of the fixed readout-v2 benchmark.

No model is constructed or checkpoint deserialized. Original artifact bytes,
recorded initialization hashes, sampled table values and actual feature masks
are bound before comparing the common observable-space metrics.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import re

import numpy as np

from compare_v2 import SUM_FIELDS, finite, rates, verify_statistics
from corpus import FRAMES, SCENARIOS, SPLITS
from encoder import OFFICIAL, PROFILE
from experiment_v2 import PLAN, SOURCE_FILES, validate_manifest


SEEDS = (1701, 2701)
ARM = "matched-balanced-v2"
PARAMETERS = 410039
VERSIONS = {family: f"{repo}@{revision}/{weight}/{PROFILE}"
            for family, (repo, revision, weight) in OFFICIAL.items()}
COHORT = [(f"v2-group-{group:02}-{scenario}.npz", split, group, scenario)
          for split, groups in SPLITS.items() for group in groups
          for scenario in SCENARIOS]
SEALED = [(name, group) for name, split, group, _ in COHORT if split == "sealed"]
DENOMINATORS = ("meaningful_frames", "active_frames", "unsupported_query_frames",
                "query_unknown_frames", "query_unobserved_frames",
                "geometry_scored_frames", "seconds")
SECONDARY = ("active_acquisition_at_least_0_8",
             "unsupported_query_selection_at_most_0_05")


def sha(path):
    result = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            result.update(block)
    return result.hexdigest()


def hash_value(value):
    if not isinstance(value, str) or re.fullmatch(r"[0-9a-f]{64}", value) is None:
        raise ValueError("missing or invalid SHA256")
    return value


def remember(path, digest, pins):
    path = Path(path).resolve()
    if path in pins and pins[path] != digest:
        raise ValueError("input changed during comparison")
    pins[path] = digest
    return digest


def read(path, pins):
    raw = Path(path).read_bytes()
    remember(path, hashlib.sha256(raw).hexdigest(), pins)
    value = json.loads(raw)
    if not isinstance(value, dict):
        raise ValueError("expected a JSON object")
    return value


def bind(path, expected, pins):
    actual = sha(path)
    if actual != hash_value(expected):
        raise ValueError(f"artifact bytes differ: {Path(path).name}")
    return remember(path, actual, pins)


def status(checks):
    return "FAIL" if False in checks else "INCONCLUSIVE" if None in checks else "PASS"


def statistics(evaluation):
    rows = evaluation["scenes"]
    cohort = [(row["scene"], row["group"]) for row in rows]
    if (any(type(row["group"]) is not int for row in rows)
            or cohort != SEALED or evaluation.get("split") != "sealed"):
        raise ValueError("complete ordered unique sealed cohort required")
    macro, weighted, totals = verify_statistics(evaluation)
    return {"scene_macro": macro, "frame_weighted": weighted, "totals": totals,
            "scenes": [{"scene": row["scene"], "group": row["group"],
                        **{key: row[key] for key in SUM_FIELDS}, **rates(row)}
                       for row in rows]}


def compare_statistics(reference, candidate):
    """Pure JSON numerical comparison; this alone does NOT bind artifact files."""
    old, new = statistics(reference), statistics(candidate)
    for a, b in zip(old["scenes"], new["scenes"]):
        if any(a[key] != b[key] for key in DENOMINATORS):
            raise ValueError("paired scene denominators or query coverage differ")
    a, b = old["scene_macro"], new["scene_macro"]
    both = lambda metric: finite(a[metric]) and finite(b[metric])
    reduction = ((a["miss_rate"] - b["miss_rate"]) / a["miss_rate"]
                 if both("miss_rate") and a["miss_rate"] > 0 else None)
    miss_gate = None if reduction is None else reduction >= .10 - 1e-12
    if both("miss_rate") and a["miss_rate"] == 0 and b["miss_rate"] > 0:
        miss_gate = False
    checks = {
        "relative_miss_reduction_at_least_10_percent": miss_gate,
        "false_focus_increase_at_most_0_1_per_minute": (
            b["false_focus_per_minute"] <= a["false_focus_per_minute"] + .1 + 1e-12
            if both("false_focus_per_minute") else None),
        "geometry_not_worse": (b["geometry_mse"] <= a["geometry_mse"] + 1e-12
                               if both("geometry_mse") else None),
        "active_acquisition_at_least_0_8": (b["active_acquisition"] >= .8
                                          if finite(b["active_acquisition"]) else None),
        "unsupported_query_selection_at_most_0_05": (
            b["unsupported_query_selection_rate"] <= .05
            if finite(b["unsupported_query_selection_rate"]) else None),
    }
    return {"primary": status(list(checks.values())[:3]),
            "secondary": status([checks[key] for key in SECONDARY]),
            "acceptance": status(list(checks.values())), "checks": checks,
            "relative_miss_reduction": reduction, "dinov2": old, "dinov3": new}


def manifests(corpus_path, feature_paths, pins):
    corpus = read(corpus_path, pins)
    validate_manifest(corpus)
    if (corpus.get("frames") != FRAMES
            or [(r["file"], r["split"], r["group"], r["scenario"])
                for r in corpus["scenes"]] != COHORT
            or any(type(r["group"]) is not int for r in corpus["scenes"])):
        raise ValueError("frozen corpus frame count and ordering required")
    corpus_hash = pins[Path(corpus_path).resolve()]
    for row in corpus["scenes"]:
        bind(Path(corpus_path).parent / row["file"], row["sha256"], pins)
    features = {}
    for family, path in feature_paths.items():
        metadata = read(path, pins)
        if (metadata.get("corpus_sha256") != corpus_hash
                or metadata.get("feature_version") != VERSIONS[family]
                or metadata.get("dtype") != "float32"):
            raise ValueError("official backbone identity, shared corpus and float32 features required")
        rows = metadata["scenes"]
        if len(rows) != len(COHORT):
            raise ValueError("complete feature cohort required")
        for row, source in zip(rows, corpus["scenes"]):
            if (any(row.get(key) != source[key] for key in ("file", "split", "group", "scenario"))
                    or type(row.get("group")) is not int
                    or row.get("source_sha256") != source["sha256"]):
                raise ValueError("feature ordering, split or source scene differs")
            bind(Path(path).parent / row["file"], row["sha256"], pins)
        features[family] = metadata
    for old, new in zip(features["dinov2"]["scenes"], features["dinov3_vit"]["scenes"]):
        masks = []
        for family, row in (("dinov2", old), ("dinov3_vit", new)):
            path = Path(feature_paths[family]).parent / row["file"]
            with np.load(path, allow_pickle=False) as archive:
                if set(archive.files) != {"global_values", "region_values", "region_known", "query"}:
                    raise ValueError("original feature archive fields required")
                mask = archive["region_known"]
                if mask.dtype != np.dtype(bool) or mask.shape != (FRAMES, 2):
                    raise ValueError("feature region_known must be the original boolean frame/slot mask")
                masks.append(mask)
        if masks[0].tobytes() != masks[1].tobytes():
            raise ValueError("backbone feature region_known masks differ")
    return corpus_hash, features


def batch_values(path):
    with np.load(path, allow_pickle=False) as archive:
        if set(archive.files) != {"choices", "starts"}:
            raise ValueError("original sampled table fields required")
        choices, starts = archive["choices"], archive["starts"]
    shape = (PLAN["steps"], PLAN["batch"])
    train_count = len(SPLITS["train"]) * len(SCENARIOS)
    length = PLAN["burn"] + PLAN["scored"] + 1
    if (any(x.dtype != np.dtype("int64") or x.shape != shape for x in (choices, starts))
            or np.any(choices < 0) or np.any(choices >= train_count)
            or np.any(starts < 0) or np.any(starts > FRAMES - length)):
        raise ValueError("sampled table violates frozen train-only window budget")
    return hashlib.sha256(choices.tobytes() + starts.tobytes()).hexdigest()


def compare(dinov2_fits, dinov2_evaluations, dinov3_fits, dinov3_evaluations, *,
            dinov2_manifest, dinov3_manifest, corpus_manifest):
    """Read existing files and return a report; never mutate inputs or select a fit."""
    pins = {}
    current_sources = {name: remember(Path(__file__).with_name(name),
                                    sha(Path(__file__).with_name(name)), pins)
                       for name in SOURCE_FILES}
    comparison_sha = remember(__file__, sha(__file__), pins)
    feature_paths = {"dinov2": dinov2_manifest, "dinov3_vit": dinov3_manifest}
    corpus_hash, features = manifests(corpus_manifest, feature_paths, pins)
    records, runtime = {}, None
    for family, fit_paths, evaluation_paths in (
            ("dinov2", dinov2_fits, dinov2_evaluations),
            ("dinov3_vit", dinov3_fits, dinov3_evaluations)):
        if len(fit_paths) != 2 or len(evaluation_paths) != 2:
            raise ValueError("both fixed seeds are required for each backbone")
        feature_hash = pins[Path(feature_paths[family]).resolve()]
        for fit_path, evaluation_path in zip(fit_paths, evaluation_paths):
            fit, evaluation = read(fit_path, pins), read(evaluation_path, pins)
            seed = fit.get("seed")
            if type(seed) is not int or seed not in SEEDS or (family, seed) in records:
                raise ValueError("duplicate or unexpected seed")
            if (fit.get("arm") != ARM or evaluation.get("arm") != ARM
                    or evaluation.get("seed") != seed or fit.get("plan") != PLAN
                    or evaluation.get("plan") != PLAN
                    or fit.get("status") != "FIT_COMPLETED_NOT_QUALITY_ACCEPTED"
                    or evaluation.get("quality") != "REPORT_ALL_FIXED_FINALS"
                    or fit.get("parameter_count") != PARAMETERS):
                raise ValueError("fixed completed matched-balanced-v2 plan and parameter count required")
            if (fit.get("source_pins") != current_sources
                    or evaluation.get("source_pins") != current_sources):
                raise ValueError("fit/evaluation algorithm source differs from the unchanged SOURCE_FILES")
            if (fit.get("feature_version") != VERSIONS[family]
                    or fit.get("feature_manifest_sha256") != feature_hash
                    or evaluation.get("feature_manifest_sha256") != feature_hash):
                raise ValueError("fit/evaluation feature manifest binding differs")
            if evaluation.get("checkpoint_sha256") != fit.get("final_sha256"):
                raise ValueError("evaluation checkpoint differs from fixed final")
            artifact_hashes = {}
            for name, field in (("final.pt", "final_sha256"), ("initial.pt", "initial_sha256"),
                                ("batch-table.npz", "batch_table_sha256")):
                artifact_hashes[name] = bind(Path(fit_path).parent / name, fit[field], pins)
            table_hash = batch_values(Path(fit_path).parent / "batch-table.npz")
            if table_hash != hash_value(fit.get("batch_values_sha256")):
                raise ValueError("sampled batch values differ from fit receipt")
            hash_value(fit.get("initial_tensors_sha256"))
            balance = fit.get("balance")
            if (not isinstance(balance, dict) or set(balance) != {"positive", "negative"}
                    or any(not finite(x) or x <= 0 for x in balance.values())):
                raise ValueError("invalid original train-only class balance")
            this_runtime = {key: fit.get(key) for key in ("torch", "device")}
            if (any(not isinstance(v, str) or not v for v in this_runtime.values())
                    or any(features[family].get(k) != v for k, v in this_runtime.items())
                    or runtime is not None and this_runtime != runtime):
                raise ValueError("recorded Torch/device runtime differs or is missing")
            runtime = this_runtime
            if any(not finite(v) or v < 0 for v in (fit.get("seconds"), evaluation.get("evaluation_seconds"))):
                raise ValueError("missing finite measured fit/evaluation duration")
            records[family, seed] = (fit, evaluation,
                {"fit_sha256": pins[Path(fit_path).resolve()],
                 "evaluation_sha256": pins[Path(evaluation_path).resolve()], **artifact_hashes})
    seeds = []
    for seed in SEEDS:
        old, new = records["dinov2", seed], records["dinov3_vit", seed]
        for field in ("initial_tensors_sha256", "batch_values_sha256", "balance", "parameter_count"):
            if old[0][field] != new[0][field]:
                raise ValueError("paired initialization, sampled batches or train balance differs")
        result = compare_statistics(old[1], new[1])
        if seeds and any(a[key] != b[key]
                         for a, b in zip(seeds[0]["dinov2"]["scenes"], result["dinov2"]["scenes"])
                         for key in DENOMINATORS):
            raise ValueError("evaluation coverage differs across frozen seeds")
        seeds.append({"seed": seed, **result,
            "paired_initial_tensors_sha256": old[0]["initial_tensors_sha256"],
            "paired_batch_values_sha256": old[0]["batch_values_sha256"],
            "balance": old[0]["balance"],
            "seconds": {name: {"fit": row[0]["seconds"], "evaluation": row[1]["evaluation_seconds"]}
                        for name, row in (("dinov2", old), ("dinov3", new))},
            "receipts": {"dinov2": old[2], "dinov3": new[2]}})
    if any(sha(path) != value for path, value in pins.items()):
        raise ValueError("input or algorithm source changed during comparison")
    combine = lambda key: status([False if row[key] == "FAIL" else None if row[key] == "INCONCLUSIVE"
                                 else True for row in seeds])
    return {"scope": "fixed already-opened synthetic benchmark extension; not a new holdout or OOD test",
        "baseline": "dinov2", "candidate": "dinov3", "arm": ARM, "plan": PLAN,
        "parameter_count": PARAMETERS, "primary": combine("primary"),
        "secondary": combine("secondary"), "acceptance": combine("acceptance"), "seeds": seeds,
        "corpus_manifest_sha256": corpus_hash,
        "features": {family: {"feature_version": data["feature_version"],
                              "manifest_sha256": pins[Path(feature_paths[family]).resolve()]}
                     for family, data in features.items()},
        "binding": {"input_files_unchanged": True, "source_pins": current_sources,
                    "comparison_source_sha256": comparison_sha,
                    "shared_source_scenes": len(COHORT), "equal_region_known_masks": len(COHORT),
                    "initial_tensors": "equal recorded tensor digests; initial.pt bytes verified, not deserialized",
                    "batch_values": "recomputed from original choices/starts arrays"},
        "runtime": {"checked_equal": {**runtime, "feature_dtype": "float32"},
                    "not_proven": "complete environment/dependency lock, encoder FLOPs and equal wall time"},
        "excluded_cross_encoder_metrics": ["global_feature_mse", "fusion_feature_mse"],
        "checkpoint_selection": "NONE_BOTH_FIXED_FINAL_SEEDS_REPORTED",
        "default_switch": "NONE"}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for family in ("dinov2", "dinov3"):
        parser.add_argument(f"--{family}-fits", type=Path, nargs=2, required=True)
        parser.add_argument(f"--{family}-evaluations", type=Path, nargs=2, required=True)
        parser.add_argument(f"--{family}-manifest", type=Path, required=True)
    parser.add_argument("--corpus-manifest", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = vars(parser.parse_args())
    output = args.pop("output")
    result = compare(**args)
    with output.open("x", encoding="utf-8") as stream:
        json.dump(result, stream, indent=2, sort_keys=True, allow_nan=False)
        stream.write("\n")
    print(json.dumps({key: result[key] for key in ("primary", "secondary", "acceptance")}))
