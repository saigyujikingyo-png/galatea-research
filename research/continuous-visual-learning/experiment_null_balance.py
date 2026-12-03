"""One explicit matching-loss intervention over the frozen DINOv3 benchmark.

The original model, eight source files, data and completed baseline remain intact.
Only sampled-train present/null weighting changes; no automatic activation.
"""
from __future__ import annotations

import argparse
from dataclasses import asdict
import hashlib
import json
from pathlib import Path
import time

import numpy as np
import torch

import compare_backbones as binding
from compare_v2 import METRICS, SUM_FIELDS, rates
import experiment_v2 as original
from temporal import Config
from temporal_v2 import ReadoutVision, matching_loss

PROFILE = "sampled-train-null-balance-v1"
PLAN = {"schema": PROFILE, "base_plan": original.PLAN,
        "model_arm": binding.ARM, "matching_coefficient": 1.25,
        "weighting": "sampled-scored-eligible-present-null-equal-mass",
        "baseline": "completed-dinov3-matched-balanced-v2"}
EXTRA_FILES = ("experiment_null_balance.py", "compare_backbones.py")
CANDIDATE_FIELDS = ("plan", "candidate_profile", "source_pins", "extra_source_pins", "seed", "arm",
                    "baseline_fit_sha256", "baseline_final_sha256", "matching_counts_sha256", "matching_balance",
                    "corpus_manifest_sha256", "feature_manifest_sha256", "feature_version", "initial_sha256",
                    "initial_tensors_sha256", "batch_table_sha256", "batch_values_sha256", "balance", "parameter_count")


def extra_pins():
    return {name: binding.sha(Path(__file__).with_name(name)) for name in EXTRA_FILES}


def check_unchanged(pins):
    if any(binding.sha(path) != value for path, value in pins.items()):
        raise ValueError("input/source changed")


def source_binding(pins):
    for name in (*original.SOURCE_FILES, *EXTRA_FILES):
        path = Path(__file__).with_name(name)
        binding.remember(path, binding.sha(path), pins)
    return original.source_pins(), extra_pins()


def checkpoint_binding(saved, fit):
    if (any(saved.get(k) != fit[k] for k in CANDIDATE_FIELDS)
            or saved.get("config") != asdict(Config(fit["feature_version"]))
            or sum(v.numel() for v in saved["training_state"].values()) != binding.PARAMETERS):
        raise ValueError("candidate checkpoint metadata/configuration mismatch")


def count_matching_classes(scenes, choices, starts):
    """Count occurrences, including repeats, in the actual scored train windows."""
    if (choices.dtype != np.dtype("int64") or starts.dtype != np.dtype("int64")
            or choices.ndim != 2 or choices.shape != starts.shape):
        raise ValueError("integer choices/starts arrays required")
    present = absent = ignored = 0
    for i, start in zip(choices.flat, starts.flat):
        if i < 0 or i >= len(scenes) or start < 0:
            raise ValueError("sample index outside train scenes")
        scene = scenes[i]
        end = int(start) + original.PLAN["burn"] + original.PLAN["scored"]
        if end >= len(scene["dt"]):
            raise ValueError("window lacks original future target frame")
        sl = slice(int(start) + original.PLAN["burn"], end)
        eligible = scene["query_label_known"][sl]
        positive = ((scene["active_target"][sl] > .5) & scene["known"][sl]
                    & scene["region_known"][sl]).any(-1)
        null = scene["query_absent"][sl]
        expected = scene["query_known"][sl] & scene["observed"][sl] & (positive | null)
        if (eligible.dtype != np.dtype(bool) or null.dtype != np.dtype(bool)
                or not np.array_equal(eligible, expected)
                or np.any(eligible & positive & null)):
            raise ValueError("original eligibility or matching labels differ")
        present += int(np.sum(eligible & positive))
        absent += int(np.sum(eligible & null))
        ignored += int(np.sum(~eligible))
    if min(present, absent) <= 0:
        raise ValueError("sampled train windows must contain both matching classes")
    total = present + absent
    return {"present": present, "null": absent, "ignored": ignored,
            "eligible": total, "scored_occurrences": total + ignored,
            "present_weight": total / (2 * present), "null_weight": total / (2 * absent)}


def weighted_matching_loss(logits, targets, explicit_absence, eligible, counts):
    base = matching_loss(logits, targets, explicit_absence, eligible)
    present = (targets & torch.isfinite(logits[:, :-1])).any(-1)
    weight = torch.where(present, base.new_tensor(counts["present_weight"]),
                         base.new_tensor(counts["null_weight"]))
    return base * weight


def validate_counts(counts):
    fields = ("present", "null", "ignored", "eligible", "scored_occurrences")
    if (not isinstance(counts, dict) or any(type(counts.get(k)) is not int or counts[k] < 0 for k in fields)
            or min(counts["present"], counts["null"]) <= 0
            or counts["eligible"] != counts["present"] + counts["null"]
            or counts["scored_occurrences"] != counts["eligible"] + counts["ignored"]
            or counts.get("present_weight") != counts["eligible"] / (2 * counts["present"])
            or counts.get("null_weight") != counts["eligible"] / (2 * counts["null"])):
        raise ValueError("matching count/weight arithmetic mismatch")


def candidate_loss(output, batch, t, passive_balance, matching_balance):
    base = original.loss_v2(output, batch, t, binding.ARM, passive_balance)
    targets = ((batch["active_target"][:, t] > .5) & batch["known"][:, t]
               & batch["region_known"][:, t])
    args = (output["matching_logits"], targets, batch["query_absent"][:, t],
            batch["query_label_known"][:, t])
    return base + 1.25 * (weighted_matching_loss(*args, matching_balance) - matching_loss(*args))


def input_binding(corpus, features, pins, *, split=None):
    corpus_path, feature_path = Path(corpus) / "manifest.json", Path(features) / "manifest.json"
    cm, fm = binding.read(corpus_path, pins), binding.read(feature_path, pins)
    original.validate_manifest(cm)
    if (cm.get("frames") != 80 or [(r["file"], r["split"], r["group"], r["scenario"])
            for r in cm["scenes"]] != binding.COHORT
            or fm.get("feature_version") != binding.VERSIONS["dinov3_vit"]
            or fm.get("dtype") != "float32" or fm.get("corpus_sha256") != binding.sha(corpus_path)
            or len(fm["scenes"]) != len(cm["scenes"])):
        raise ValueError("original complete corpus and same DINOv3 float32 cache required")
    for source, feature in zip(cm["scenes"], fm["scenes"]):
        if (any(source[k] != feature.get(k) for k in ("file", "split", "group", "scenario"))
                or source["sha256"] != feature.get("source_sha256")):
            raise ValueError("feature/source cohort mismatch")
        if split is None or source["split"] == split:
            binding.bind(Path(corpus) / source["file"], source["sha256"], pins)
            binding.bind(Path(features) / feature["file"], feature["sha256"], pins)
    return fm


def fit_binding(path, pins, *, candidate=False):
    path = Path(path)
    fit = binding.read(path, pins)
    if (type(fit.get("seed")) is not int or fit["seed"] not in binding.SEEDS
            or fit.get("arm") != binding.ARM or fit.get("parameter_count") != binding.PARAMETERS
            or fit.get("plan") != (PLAN if candidate else original.PLAN)
            or fit.get("source_pins") != original.source_pins()
            or fit.get("feature_version") != binding.VERSIONS["dinov3_vit"]
            or fit.get("status") != "FIT_COMPLETED_NOT_QUALITY_ACCEPTED"):
        raise ValueError("fit plan/source/model identity mismatch")
    if candidate and (fit.get("candidate_profile") != PROFILE or fit.get("extra_source_pins") != extra_pins()):
        raise ValueError("candidate profile/extra source mismatch")
    if not candidate and ("candidate_profile" in fit or "extra_source_pins" in fit):
        raise ValueError("baseline must be the original algorithm")
    for name, field in (("initial.pt", "initial_sha256"), ("final.pt", "final_sha256"),
                        ("batch-table.npz", "batch_table_sha256")):
        binding.bind(path.parent / name, fit[field], pins)
    if binding.batch_values(path.parent / "batch-table.npz") != fit.get("batch_values_sha256"):
        raise ValueError("actual sampled batch values mismatch")
    binding.hash_value(fit.get("initial_tensors_sha256"))
    if (set(fit.get("balance", {})) != {"positive", "negative"}
            or any(not binding.finite(v) or v <= 0 for v in fit["balance"].values())
            or any(not isinstance(fit.get(k), str) or not fit[k] for k in ("torch", "device"))
            or not binding.finite(fit.get("seconds")) or fit["seconds"] < 0):
        raise ValueError("original balance/runtime/duration missing")
    if candidate:
        validate_counts(fit.get("matching_balance"))
        counts_path = path.parent / "matching-counts.json"
        binding.bind(counts_path, fit["matching_counts_sha256"], pins)
        counts = binding.read(counts_path, pins)
        if (counts.get("profile") != PROFILE or counts.get("counts") != fit.get("matching_balance")
                or counts.get("source_pins") != fit["source_pins"]
                or counts.get("extra_source_pins") != fit["extra_source_pins"]
                or any(counts.get(k) != fit.get(k) for k in
                       ("baseline_fit_sha256", "corpus_manifest_sha256", "feature_manifest_sha256",
                        "batch_values_sha256", "batch_table_sha256"))):
            raise ValueError("matching count provenance mismatch")
        checkpoint_binding(torch.load(path.parent / "final.pt", map_location="cpu", weights_only=True), fit)
    return fit


def tensor_digest(state):
    h = hashlib.sha256()
    for name, value in state.items():
        h.update(name.encode()); h.update(value.detach().cpu().contiguous().numpy().tobytes())
    return h.hexdigest()


def sampled_inputs(corpus, features, baseline_path, baseline):
    version, scenes = original.new_scenes(Path(corpus), Path(features), "train")
    with np.load(Path(baseline_path).parent / "batch-table.npz", allow_pickle=False) as table:
        choices, starts = table["choices"], table["starts"]
    generated_choices, generated_starts, balance = original.batch_table(scenes, baseline["seed"])
    if (not np.array_equal(choices, generated_choices) or not np.array_equal(starts, generated_starts)
            or balance != baseline["balance"]):
        raise ValueError("original seeded batch/labels/passive balance differ")
    return version, scenes, choices, starts, count_matching_classes(scenes, choices, starts)


def fit(corpus, features, baseline_fit, output):
    pins = {}; sources, extras = source_binding(pins)
    metadata = input_binding(corpus, features, pins, split="train")
    baseline = fit_binding(baseline_fit, pins)
    if baseline["feature_manifest_sha256"] != binding.sha(Path(features) / "manifest.json"):
        raise ValueError("baseline uses a different feature cache")
    version, scenes, choices, starts, counts = sampled_inputs(corpus, features, baseline_fit, baseline)
    device = original.edge_device()
    runtime = {"torch": torch.__version__, "device": torch.cuda.get_device_name(0)}
    if any(baseline[k] != v or metadata.get(k) != v for k, v in runtime.items()):
        raise ValueError("recorded Torch/device differs")
    seed = baseline["seed"]
    torch.manual_seed(seed); torch.cuda.manual_seed_all(seed)
    model = original.ReadoutTraining(version, binding.ARM).to(device)
    state = torch.load(Path(baseline_fit).parent / "initial.pt", map_location="cpu", weights_only=True)
    if tensor_digest(state) != baseline["initial_tensors_sha256"]:
        raise ValueError("baseline initial tensor digest differs")
    model.load_state_dict(state, strict=True)
    if (tensor_digest(model.state_dict()) != baseline["initial_tensors_sha256"]
            or sum(p.numel() for p in model.parameters()) != binding.PARAMETERS):
        raise ValueError("initial model identity differs")
    initial = {n: p.detach().cpu().clone() for n, p in model.named_parameters()}
    output = Path(output); output.mkdir(exist_ok=False)
    for name in ("initial.pt", "batch-table.npz"):
        (output / name).write_bytes((Path(baseline_fit).parent / name).read_bytes())
    common = {"plan": PLAN, "candidate_profile": PROFILE, "source_pins": sources,
              "extra_source_pins": extras, "seed": seed, "arm": binding.ARM,
              "baseline_fit_sha256": binding.sha(baseline_fit), "baseline_final_sha256": baseline["final_sha256"],
              "corpus_manifest_sha256": binding.sha(Path(corpus) / "manifest.json"),
              "feature_manifest_sha256": baseline["feature_manifest_sha256"], "feature_version": version,
              "initial_sha256": baseline["initial_sha256"], "initial_tensors_sha256": baseline["initial_tensors_sha256"],
              "batch_table_sha256": baseline["batch_table_sha256"], "batch_values_sha256": baseline["batch_values_sha256"],
              "balance": baseline["balance"], "matching_balance": counts, "parameter_count": binding.PARAMETERS}
    original.write_json(output / "matching-counts.json", {"profile": PROFILE, "counts": counts,
        **{k: common[k] for k in ("source_pins", "extra_source_pins", "baseline_fit_sha256", "corpus_manifest_sha256",
                                 "feature_manifest_sha256", "batch_table_sha256", "batch_values_sha256")}})
    common["matching_counts_sha256"] = binding.sha(output / "matching-counts.json")
    optimizer = torch.optim.AdamW(model.parameters(), lr=original.PLAN["lr"], weight_decay=original.PLAN["weight_decay"])
    length = original.PLAN["burn"] + original.PLAN["scored"] + 1
    tick = time.perf_counter(); gradient_names = set()
    with (output / "train.jsonl").open("x", encoding="utf-8") as log:
        for step in range(original.PLAN["steps"]):
            batch = original.batch_v2(scenes, choices[step], starts[step], length, device)
            optimizer.zero_grad(set_to_none=True); carried = None; total = 0.
            for t in range(length - 1):
                if t < original.PLAN["burn"]:
                    with torch.no_grad(): _, carried = model(original.event_at(batch, t, version), carried)
                else:
                    out, carried = model(original.event_at(batch, t, version), carried)
                    total = total + candidate_loss(out, batch, t, baseline["balance"], counts).mean() / original.PLAN["scored"]
            if not bool(torch.isfinite(total)): raise ValueError("nonfinite loss")
            total.backward()
            gradient_names.update(n for n, p in model.named_parameters() if p.grad is not None)
            norm = torch.nn.utils.clip_grad_norm_(model.parameters(), original.PLAN["clip"], error_if_nonfinite=True)
            optimizer.step()
            log.write(json.dumps({"step": step, "loss": total.item(), "gradient_norm": norm.item()}) + "\n")
    check_unchanged(pins)
    torch.save({**common, "config": asdict(model.core.config), "state_dict": model.core.state_dict(),
                "training_state": model.state_dict()}, output / "final.pt")
    receipt = {**common, **runtime, "seconds": time.perf_counter() - tick,
               "final_sha256": binding.sha(output / "final.pt"), "status": "FIT_COMPLETED_NOT_QUALITY_ACCEPTED",
               "parameters_with_grad": sorted(gradient_names),
               "changed_parameters": {n: not torch.equal(p.detach().cpu(), initial[n]) for n, p in model.named_parameters()}}
    original.write_json(output / "fit.json", receipt)
    return receipt


def freeze_finals(candidate_fits):
    pins = {}; sources, extras = source_binding(pins); rows = []
    for path in candidate_fits:
        value = fit_binding(path, pins, candidate=True)
        rows.append({"seed": value["seed"], "fit_path": str(Path(path).resolve()),
                     "fit_sha256": binding.sha(path), "final_sha256": value["final_sha256"]})
    if sorted(r["seed"] for r in rows) != list(binding.SEEDS):
        raise ValueError("freeze requires exactly both fixed final seeds")
    check_unchanged(pins)
    return {"profile": PROFILE, "plan": PLAN, "source_pins": sources, "extra_source_pins": extras,
            "fits": sorted(rows, key=lambda r: r["seed"]), "selection": "NONE_BOTH_BEFORE_EVALUATION"}


def frozen_binding(path, fit_path, fit, pins):
    frozen = binding.read(path, pins)
    if (frozen.get("profile") != PROFILE or frozen.get("plan") != PLAN
            or frozen.get("source_pins") != original.source_pins() or frozen.get("extra_source_pins") != extra_pins()
            or frozen.get("selection") != "NONE_BOTH_BEFORE_EVALUATION"
            or [r["seed"] for r in frozen.get("fits", [])] != list(binding.SEEDS)):
        raise ValueError("both-final freeze identity mismatch")
    # Both real artifacts must already exist, including when evaluating the first seed.
    for row in frozen["fits"]:
        actual = fit_binding(row["fit_path"], pins, candidate=True)
        if (actual["seed"] != row["seed"] or actual["final_sha256"] != row["final_sha256"]
                or binding.sha(row["fit_path"]) != row["fit_sha256"]):
            raise ValueError("frozen pair artifact differs")
    expected = {"seed": fit["seed"], "fit_path": str(Path(fit_path).resolve()),
                "fit_sha256": binding.sha(fit_path), "final_sha256": fit["final_sha256"]}
    if expected not in frozen["fits"]: raise ValueError("fit is not a frozen final")
    return binding.sha(path)


def matching_diagnostic(event, output, model, scene, t):
    known = event.visual.known[0]
    values = torch.where(known, event.visual.values[0], torch.zeros_like(event.visual.values[0]))
    query = torch.where(known & event.query_known[0], event.query[0][None], torch.zeros_like(values))
    cosine = (torch.nn.functional.normalize(values, dim=-1) * torch.nn.functional.normalize(query, dim=-1)).sum(-1)
    logits = output["matching_logits"][0]; probabilities = logits.softmax(-1)
    available = output["matching_available"][0]
    temperature = model.log_temperature.exp().clamp(1., 100.)
    active = output["active_relevance"][0].cpu().numpy()
    mask = scene["known"][t] & scene["region_known"][t]
    scores = np.where(mask, active, -1)
    selected = int(scores.argmax()) if scores.max() >= original.PLAN["threshold"] else -1
    eligible = bool(scene["query_label_known"][t])
    targets = (scene["active_target"][t] > .5) & mask
    outcome = ("UNKNOWN" if not eligible else "REJECTED" if selected < 0 else
               "CORRECT" if targets[selected] else "WRONG")
    return {"scene": scene["name"], "group": scene["group"], "frame": t,
            "observed": bool(scene["observed"][t]), "query_label_known": eligible,
            "explicit_absence": bool(scene["query_absent"][t]), "targets": targets.tolist(),
            "cosine": [float(cosine[k]) if available[k] else None for k in range(len(mask))],
            "residual": [float(logits[k] - temperature * cosine[k]) if available[k] else None for k in range(len(mask))],
            "null_logit": float(logits[-1]), "probabilities": probabilities.cpu().tolist(),
            "selected": selected if eligible else None, "outcome": outcome}


@torch.inference_mode()
def evaluate(corpus, features, fit_receipt, frozen_finals, output, *, split):
    if split not in ("dev", "sealed"): raise ValueError("evaluation split required")
    pins = {}; source_binding(pins); metadata = input_binding(corpus, features, pins, split=split)
    fit = fit_binding(fit_receipt, pins, candidate=True)
    frozen_sha = frozen_binding(frozen_finals, fit_receipt, fit, pins)
    if fit["feature_manifest_sha256"] != binding.sha(Path(features) / "manifest.json"):
        raise ValueError("evaluation feature cache differs")
    device = original.edge_device()
    if (fit["torch"] != torch.__version__ or fit["device"] != torch.cuda.get_device_name(0)
            or any(fit[k] != metadata.get(k) for k in ("torch", "device"))):
        raise ValueError("evaluation runtime differs")
    checkpoint = Path(fit_receipt).parent / "final.pt"
    saved = torch.load(checkpoint, map_location=device, weights_only=True)
    checkpoint_binding(saved, fit)
    version, scenes = original.new_scenes(Path(corpus), Path(features), split)
    if saved["config"] != asdict(Config(version)): raise ValueError("checkpoint configuration mismatch")
    model = ReadoutVision(Config(**saved["config"]), arm=saved["arm"]).to(device).eval()
    model.load_state_dict(saved["state_dict"], strict=True)
    output = Path(output); output.mkdir(exist_ok=False)
    rows = []; diagnostic_count = 0; outcomes = {k: 0 for k in ("CORRECT", "WRONG", "REJECTED", "UNKNOWN")}; tick = time.perf_counter()
    with (output / "matching-diagnostics.jsonl").open("x", encoding="utf-8") as diagnostic:
        for i, scene in enumerate(scenes):
            batch = original.batch_v2(scenes, [i], [0], len(scene["dt"]), device); state = None; records = []
            paired = split == "sealed" and scene["name"].endswith(("-active_present.npz", "-active_absent.npz"))
            for t in range(len(scene["dt"]) - 1):
                event = original.event_at(batch, t, version); out, state = model(event, state)
                if t < original.PLAN["burn"]: continue
                known = scene["known"][t] & scene["region_known"][t]
                future = known & scene["known"][t+1] & scene["region_known"][t+1]
                pred = out["prediction_mean"][0].cpu().numpy()
                error = None if not future.any() else float(((pred[future] - scene["geometry"][t+1, future]) ** 2).mean())
                records.append({"dt": float(scene["dt"][t]), "observed": bool(scene["observed"][t]), "known": known,
                    "passive": out["passive_salience"][0].cpu().numpy(), "active": out["active_relevance"][0].cpu().numpy(),
                    "passive_target": scene["passive_target"][t], "active_target": scene["active_target"][t],
                    "query_known": bool(scene["query_label_known"][t]), "geometry_mse": error})
                if paired:
                    record = matching_diagnostic(event, out, model, scene, t)
                    diagnostic.write(json.dumps(record, allow_nan=False) + "\n")
                    outcomes[record["outcome"]] += 1
                    diagnostic_count += 1
            rows.append({"scene": scene["name"], "group": scene["group"], **original.summarize_v2(records),
                         **original.query_visibility_counts(scene, original.PLAN["burn"])})
    totals = {key: sum(row[key] for row in rows) for key in SUM_FIELDS}
    result = {k: fit[k] for k in ("plan", "candidate_profile", "source_pins", "extra_source_pins", "seed", "arm",
                                  "baseline_fit_sha256", "matching_counts_sha256", "feature_manifest_sha256")}
    result.update(split=split, checkpoint_sha256=fit["final_sha256"], fit_sha256=binding.sha(fit_receipt),
                  frozen_finals_sha256=frozen_sha, scenes=rows, totals=totals, frame_weighted=rates(totals),
                  scene_macro={k: float(np.mean(v)) if v else None for k in METRICS
                               for v in [[r[k] for r in rows if r[k] is not None]]},
                  evaluation_seconds=time.perf_counter() - tick, quality="REPORT_ALL_FIXED_FINALS",
                  diagnostics={"records": diagnostic_count, "outcomes": outcomes, "sha256": binding.sha(output / "matching-diagnostics.jsonl"),
                               "scope": "candidate same-forward sealed active_present/active_absent; baseline unavailable"})
    check_unchanged(pins)
    original.write_json(output / "metrics.json", result)
    return result


def compare(baseline_fits, baseline_evaluations, candidate_fits, candidate_evaluations, *,
            corpus_manifest, feature_manifest, frozen_finals):
    pins = {}; sources, extras = source_binding(pins)
    corpus, features = Path(corpus_manifest).parent, Path(feature_manifest).parent
    metadata = input_binding(corpus, features, pins)
    if any(len(x) != 2 for x in (baseline_fits, baseline_evaluations, candidate_fits, candidate_evaluations)):
        raise ValueError("exactly both seeds in both arms required")
    records = {}
    for candidate, paths, evaluations in ((False, baseline_fits, baseline_evaluations), (True, candidate_fits, candidate_evaluations)):
        for path, evaluation_path in zip(paths, evaluations):
            fit = fit_binding(path, pins, candidate=candidate); metric = binding.read(evaluation_path, pins)
            key = (candidate, fit["seed"])
            if key in records: raise ValueError("duplicate seed")
            if (any(metric.get(k) != fit[k] for k in ("plan", "seed", "arm", "source_pins", "feature_manifest_sha256"))
                    or metric.get("checkpoint_sha256") != fit["final_sha256"]
                    or metric.get("quality") != "REPORT_ALL_FIXED_FINALS"
                    or fit["feature_manifest_sha256"] != binding.sha(feature_manifest)
                    or any(fit[k] != metadata.get(k) for k in ("torch", "device"))
                    or not binding.finite(metric.get("evaluation_seconds")) or metric["evaluation_seconds"] < 0):
                raise ValueError("evaluation/fit/cache/runtime mismatch")
            if candidate:
                frozen_sha = frozen_binding(frozen_finals, path, fit, pins)
                if (any(metric.get(k) != fit[k] for k in ("candidate_profile", "extra_source_pins", "baseline_fit_sha256", "matching_counts_sha256"))
                        or metric.get("fit_sha256") != binding.sha(path) or metric.get("frozen_finals_sha256") != frozen_sha):
                    raise ValueError("candidate evaluation identity mismatch")
                binding.bind(Path(evaluation_path).parent / "matching-diagnostics.jsonl", metric["diagnostics"]["sha256"], pins)
            elif "candidate_profile" in metric or "extra_source_pins" in metric:
                raise ValueError("baseline evaluation is not original")
            records[key] = fit, metric, path, evaluation_path
    seeds = []
    for seed in binding.SEEDS:
        old, new = records[False, seed], records[True, seed]
        if (new[0]["baseline_fit_sha256"] != binding.sha(old[2]) or new[0]["baseline_final_sha256"] != old[0]["final_sha256"]
                or new[0]["corpus_manifest_sha256"] != binding.sha(corpus_manifest)
                or any(old[0][k] != new[0][k] for k in ("initial_sha256", "initial_tensors_sha256", "batch_table_sha256",
                                                      "batch_values_sha256", "balance", "parameter_count"))):
            raise ValueError("paired initial/batches/baseline differ")
        *_, counts = sampled_inputs(corpus, features, old[2], old[0])
        if counts != new[0]["matching_balance"]: raise ValueError("sampled matching counts differ")
        result = binding.compare_statistics(old[1], new[1])
        result["baseline"] = result.pop("dinov2"); result["candidate"] = result.pop("dinov3")
        if seeds and any(a[k] != b[k] for a, b in zip(seeds[0]["baseline"]["scenes"], result["baseline"]["scenes"])
                         for k in binding.DENOMINATORS):
            raise ValueError("cross-seed coverage differs")
        seeds.append({"seed": seed, **result, "matching_balance": counts,
                      "receipts": {label: {"fit_sha256": binding.sha(row[2]), "metrics_sha256": binding.sha(row[3])}
                                   for label, row in (("baseline", old), ("candidate", new))}})
    check_unchanged(pins)
    combine = lambda key: binding.status([False if x[key] == "FAIL" else None if x[key] == "INCONCLUSIVE" else True for x in seeds])
    return {"profile": PROFILE, "plan": PLAN, "source_pins": sources, "extra_source_pins": extras,
            "primary": combine("primary"), "secondary": combine("secondary"), "acceptance": combine("acceptance"),
            "seeds": seeds, "corpus_manifest_sha256": binding.sha(corpus_manifest), "feature_manifest_sha256": binding.sha(feature_manifest),
            "frozen_finals_sha256": binding.sha(frozen_finals), "default_switch": "NONE",
            "scope": "fixed already-opened synthetic benchmark; only matching-loss weights differ",
            "runtime": {"checked_equal": {k: metadata[k] for k in ("torch", "device", "dtype")},
                        "not_proven": "complete environment lock/equal wall time; global clipping couples other heads"}}


def main():
    torch.set_num_threads(1)
    parser = argparse.ArgumentParser(description=__doc__); subs = parser.add_subparsers(dest="command", required=True)
    for name in ("fit", "freeze", "evaluate", "compare"):
        p = subs.add_parser(name); p.add_argument("--output", type=Path, required=True)
        if name in ("fit", "evaluate"):
            p.add_argument("--corpus", type=Path, required=True); p.add_argument("--features", type=Path, required=True)
        if name == "fit": p.add_argument("--baseline-fit", type=Path, required=True)
        if name == "freeze": p.add_argument("--candidate-fits", type=Path, nargs=2, required=True)
        if name == "evaluate":
            p.add_argument("--fit-receipt", type=Path, required=True); p.add_argument("--split", choices=("dev", "sealed"), required=True)
        if name in ("evaluate", "compare"): p.add_argument("--frozen-finals", type=Path, required=True)
        if name == "compare":
            for label in ("baseline", "candidate"):
                p.add_argument(f"--{label}-fits", type=Path, nargs=2, required=True)
                p.add_argument(f"--{label}-evaluations", type=Path, nargs=2, required=True)
            p.add_argument("--corpus-manifest", type=Path, required=True); p.add_argument("--feature-manifest", type=Path, required=True)
    args = vars(parser.parse_args()); command = args.pop("command")
    if command in ("freeze", "compare"):
        output = args.pop("output"); result = freeze_finals(**args) if command == "freeze" else compare(**args)
        original.write_json(output, result)
    else: result = fit(**args) if command == "fit" else evaluate(**args)
    print(json.dumps({k: result[k] for k in ("profile", "status", "acceptance") if k in result}))


if __name__ == "__main__": main()
