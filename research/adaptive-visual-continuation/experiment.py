"""One fresh paired iteration: common-theta roll-in, pi versus theta continuation.

Load under a distinct module name, e.g. visual_continuation_experiment.
No old controls are replayed or reused. Native resource windows remain external.
"""
from __future__ import annotations
import copy
from dataclasses import asdict
import hashlib
import importlib.util
import io
import json
from pathlib import Path
import sys
import time

HERE = Path(__file__).resolve().parent
_RUNTIME_NAME = "visual_continuation_runtime"
rt = sys.modules.get(_RUNTIME_NAME)
if rt is None:
    _spec = importlib.util.spec_from_file_location(_RUNTIME_NAME, HERE / "runtime.py")
    rt = importlib.util.module_from_spec(_spec)
    sys.modules[_RUNTIME_NAME] = rt
    try:
        _spec.loader.exec_module(rt)
    except BaseException:
        del sys.modules[_RUNTIME_NAME]
        raise
elif Path(rt.__file__).resolve() != HERE / "runtime.py":
    raise ImportError("continuation runtime already bound elsewhere")

import numpy as np
import torch
from belief_policy import BeliefValues
from experiment_belief import tensor_sha256

prior, rollin = rt.prior, rt.rollin
check_cpu_policy, coverage = rt.check_cpu_policy, rt.coverage
FixedArrivalConsumer, label_pair = rt.FixedArrivalConsumer, rt.label_pair
load_theta, train = rollin.load_theta, rollin.train
label_composition = rollin.label_composition
integrated_error = rt.legacy.integrated_error
SEEDS, ARMS = prior.SEEDS, ("pi", "theta")
PROFILE = "visual-common-prefix-continuation-v1"
DELAY_HEX = "0x1.cb69180666670p-7"
PLAN = dict(rollin.PLAN, profile=PROFILE, mode="fresh-paired-six",
    rollin="same per-seed frozen policy-R1 theta, one shared prefix per row",
    continuation="old pi versus same common theta; each rebuilt from the SAME cut",
    theta_live_match="all 144 cuts; per-slot exact bytes AND torch.equal",
    initialization="same per-seed policy-R1 theta; fresh Adam in both arms",
    original_control_reuse=False, label_cost_diagnostic_only=True)


def source_pins():
    return {**rollin.source_pins(), **{
        "adaptive-visual-continuation/"+name: hashlib.sha256((HERE/name).read_bytes()).hexdigest()
        for name in ("runtime.py", "experiment.py")}}


def finite_bound():
    prefixes = len(SEEDS)*16
    shared_cuts = prefixes*3
    labels = shared_cuts*len(ARMS)
    actions = 8+16*8
    evaluations = 24*(1+len(SEEDS)*(1+len(ARMS)))
    return dict(prefix_rollouts=prefixes, shared_cuts=shared_cuts, cut_labels=labels,
        actions_per_cut_max=actions, theta_live_match_checks=shared_cuts,
        consumer_calls_max=(prefixes+labels*actions+evaluations)*6,
        counterfactual_ticks_max=labels*actions*60, prefix_ticks=prefixes*31,
        evaluation_trajectories=evaluations, evaluation_ticks=evaluations*90,
        warmup_included=False, separate_warmup_max=1, fits=6, optimizer_updates=720)


def contrast_report(measurements):
    """Family-first comparisons, retaining every seed and missing value.

    These descriptive criteria were frozen before this comparison. They neither
    create independent families nor authorize activation of either candidate.
    """
    keys = ("mean_error", "mean_unknown", "calls", "preprocess_pixels")
    lookup = {(m["split"], m["image_id"], m["variant"], m["arm"], m["seed"]): m
              for m in measurements}
    if len(lookup) != len(measurements) or len(measurements) != 240:
        raise ValueError("all 240 unique prescribed evaluations required")
    rows, splits = [], []
    for split, count in (("train", 8), ("dev", 2), ("test", 2)):
        families = sorted({m["image_id"] for m in measurements if m["split"] == split})
        if len(families) != count:
            raise ValueError("original family denominator changed")
        for image in families:
            for seed in SEEDS:
                for arm in ARMS:
                    comparisons = {}
                    for reference, ref_seed in (("common-theta", seed), ("fixed-baseline", None), ("pi", seed)):
                        pairs = [(lookup[split, image, v, arm, seed],
                                  lookup[split, image, v, reference, ref_seed]) for v in (0, 1)]
                        comparisons[reference] = {key: (sum(a[key]-b[key] for a, b in pairs)/2
                            if all(a["complete"] and b["complete"] and a[key] is not None and b[key] is not None
                                   for a, b in pairs) else None) for key in keys}
                    rows.append(dict(split=split, image_id=image, seed=seed, arm=arm,
                                     variants=2, comparisons=comparisons))
        by_seed = []
        for seed in SEEDS:
            group = [r["comparisons"]["pi"] for r in rows
                     if r["split"] == split and r["seed"] == seed and r["arm"] == "theta"]
            delta = {k: sum(r[k] for r in group)/count if all(r[k] is not None for r in group) else None
                     for k in keys}
            by_seed.append(dict(seed=seed, source_families=count, **delta))
        means = {k: sum(r[k] for r in by_seed)/len(SEEDS)
                 if all(r[k] is not None for r in by_seed) else None for k in keys}
        splits.append(dict(split=split, source_families=count, variants_per_family=2,
                           by_seed=by_seed, theta_minus_pi=means))
    held = [r for r in splits if r["split"] in ("dev", "test")]
    complete = all(v is not None for r in held for v in r["theta_minus_pi"].values())
    gain = complete and all(r["theta_minus_pi"]["mean_error"] < 0
        and r["theta_minus_pi"]["mean_unknown"] <= 0
        and all(s["mean_error"] <= 0 for s in r["by_seed"])
        and sum(s["mean_error"] < 0 for s in r["by_seed"]) >= 2 for r in held)
    if not complete:
        classification = "INCOMPLETE_EVALUATION"
    elif gain:
        classification = "DIRECTIONALLY_CONSISTENT_DIAGNOSTIC_GAIN"
    elif all(r["theta_minus_pi"][k] == 0 for r in held for k in ("mean_error", "mean_unknown")):
        classification = "NO_QUALITY_GAIN"
    elif (all(r["theta_minus_pi"][k] >= 0 for r in held for k in ("mean_error", "mean_unknown"))
          and any(r["theta_minus_pi"][k] > 0 for r in held for k in ("mean_error", "mean_unknown"))):
        classification = "DEGRADATION"
    else:
        classification = "MIXED_OR_NO_STABLE_GAIN"
    more_cost = complete and any(r["theta_minus_pi"][k] > 0 for r in held
                                for k in ("calls", "preprocess_pixels"))
    return dict(rows=rows, splits=splits, classification=classification,
                quality_cost_tradeoff=bool(gain and more_cost), no_significance_claim=True,
                no_activation=True, family_denominators=dict(train=8, dev=2, test=2))


def run_comparison(dataset, consumer, encoder_key, output_root, *,
                   pi_checkpoints, theta_checkpoints, delay_manifest, device, assets=None):
    """48 shared prefixes, 288 labels, six fresh fits, then all 240 evaluations."""
    prior.reference.validate_dataset(dataset)
    if torch.get_num_threads() != 1:
        raise ValueError("original single-thread CPU policy path required")
    if set(pi_checkpoints) != set(SEEDS) or set(theta_checkpoints) != set(SEEDS):
        raise ValueError("all three original pi and common theta checkpoints")
    if (delay_manifest["encoder_key"] != encoder_key or delay_manifest["resize"] != [640, 640]
            or float(delay_manifest["delta"]).hex() != delay_manifest["delta_hex"]
            or delay_manifest["delta_hex"] != DELAY_HEX):
        raise ValueError("frozen common delay mismatch")
    originals = {}
    for seed in SEEDS:
        pi, pin = prior.load_checkpoint(pi_checkpoints[seed], seed=seed, expected_sha=prior.INITIAL_SHA256[seed])
        theta, tin = load_theta(theta_checkpoints[seed], seed)
        check_cpu_policy(pi); check_cpu_policy(theta)
        originals[seed] = pi, theta, pin, tin
    out = Path(output_root)
    out.mkdir(parents=True, exist_ok=False)
    pins = source_pins()
    plan = dict(PLAN, source_pins=pins, assets=assets or {}, delay=delay_manifest,
        training_device=device, policy_device="cpu", policy_dtype="float32",
        runtime=dict(torch=torch.__version__, numpy=np.__version__, threads=torch.get_num_threads(),
                     interop_threads=torch.get_num_interop_threads()),
        original_pins=[dict(pi=pin, theta=tin) for pi,theta,pin,tin in originals.values()],
        finite_bound=finite_bound(),
        train_rows=[dict(row=i, image_id=image, variant=v)
                    for i,(image,v,_) in enumerate(dataset["train"])])
    prior._write(out/"plan.json", plan)
    fixed = FixedArrivalConsumer(consumer, delta=delay_manifest["delta"], encoder_key=encoder_key)
    meter = prior.reference.MeterConsumer(fixed)
    start_calls, start_physical = meter.invocations, meter.model_calls
    examples, collection, target_pins = {}, [], {}
    theta_checks = 0
    started = time.perf_counter()
    for seed, (pi, theta, pin, tin) in originals.items():
        for arm in ARMS:
            examples[seed, arm] = {}
        for row, (image, variant, records) in enumerate(dataset["train"]):
            entry = dict(seed=seed, row=row, image_id=image, variant=variant, arms=[])
            collection.append(entry)
            try:
                cuts, receipt = prior.capture_prefixes(records, meter, encoder_key, theta,
                                                       distribution="policy", reconsider=True)
                entry.update(prefix=receipt, coverage=coverage(receipt["trace"]))
                current = {arm: dict(arm=arm, labels=[]) for arm in ARMS}
                entry["arms"] = list(current.values())
                for slot in range(3):
                    pair, rebuilt = label_pair(records, cuts[slot], pi, theta)
                    if rebuilt["theta"]["same_path_match"] is not True:
                        raise ValueError("every common theta cut requires exact live hidden match")
                    theta_checks += 1
                    for arm in ARMS:
                        example, label = pair[arm]
                        examples[seed, arm][row, slot] = example
                        current[arm]["labels"].append(dict(slot=slot, rebuild=rebuilt[arm],
                            composition=label_composition(label), **label))
            except (prior.IncompleteCohort, ValueError) as error:
                entry["failure"] = str(error)
                prior._write(out/"collection.json", collection)
                prior._write(out/"stopped-before-fit.json", dict(reason=str(error), fits=0))
                raise
            prior._write(out/"collection.json", collection)
        if tensor_sha256(pi) != pin["tensors_sha256"] or tensor_sha256(theta) != tin["tensors_sha256"]:
            raise ValueError("frozen collector changed")
        for arm in ARMS:
            path = out/f"targets-{seed}-{arm}.npz"
            np.savez_compressed(path, **{f"{r}_{s}_{k}":v
                for (r,s),ex in examples[seed,arm].items() for k,v in ex.items()})
            target_pins[seed, arm] = hashlib.sha256(path.read_bytes()).hexdigest()
    collection_work = dict(seconds=time.perf_counter()-started,
                           logical_calls=meter.invocations-start_calls,
                           physical_forwards=meter.model_calls-start_physical)
    if theta_checks != 144:
        raise prior.IncompleteCohort("all 144 theta hidden checks required before fitting")
    finals = []
    for seed, (pi, theta, pin, tin) in originals.items():
        for arm in ARMS:
            model = copy.deepcopy(theta)
            if tensor_sha256(model) != tin["tensors_sha256"]:
                raise ValueError("both arms must start from full common theta")
            started = time.perf_counter()
            history = train(model, examples[seed, arm], seed=seed, device=device)
            model.cpu().eval().requires_grad_(False)
            check_cpu_policy(model)
            metadata = dict(profile=PROFILE, seed=seed, arm=arm, initial=tin, rollin=tin,
                continuation=pin if arm == "pi" else tin, source_pins=pins, mode="fresh-paired-six",
                training_targets_sha256=target_pins[seed, arm], parameter_count=7752,
                training_work=prior.training_work(examples[seed, arm]), training_seconds=time.perf_counter()-started)
            path = out/f"final-{seed}-{arm}.pt"
            torch.save(dict(**metadata, state_dict=model.state_dict()), path)
            loss_path = out/f"loss-{seed}-{arm}.json"
            prior._write(loss_path, history)
            finals.append(dict(**metadata, path=path.name, sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
                tensors_sha256=tensor_sha256(model), losses=loss_path.name))
        if tensor_sha256(theta) != tin["tensors_sha256"] or tensor_sha256(pi) != pin["tensors_sha256"]:
            raise ValueError("optimizer mutated frozen original")
    prior._write(out/"frozen-finals.json", finals)
    # No evaluation or diagnostic run until all six artifacts are frozen.
    measurements = []
    eval_calls, eval_physical = meter.invocations, meter.model_calls
    with (out/"decision-traces.jsonl").open("x", encoding="utf-8", newline="\n") as trace_file:
        for split in ("train", "dev", "test"):
            for image, variant, records in dataset[split]:
                candidates = [("fixed-baseline", None, None)]
                candidates += [("common-theta", seed, originals[seed][1]) for seed in SEEDS]
                for fit in finals:
                    raw = (out/fit["path"]).read_bytes()
                    if hashlib.sha256(raw).hexdigest() != fit["sha256"]:
                        raise ValueError("frozen final changed")
                    saved = torch.load(io.BytesIO(raw), map_location="cpu", weights_only=True)
                    model = BeliefValues(mode="observed")
                    model.load_state_dict(saved["state_dict"], strict=True)
                    model.eval().requires_grad_(False)
                    if tensor_sha256(model) != fit["tensors_sha256"]:
                        raise ValueError("final tensor mismatch")
                    candidates.append((fit["arm"], fit["seed"], model))
                for arm, seed, model in candidates:
                    if model is not None:
                        check_cpu_policy(model)
                    result, trace = prior.evaluate_traced(records, meter, encoder_key, model, reconsider=True)
                    trial = dict(split=split, image_id=image, variant=variant, seed=seed, arm=arm)
                    for tick in trace:
                        trace_file.write(json.dumps(dict(trial=trial, **tick), allow_nan=False)+"\n")
                    trace_file.flush()
                    measurements.append(dict(**trial, **asdict(result),
                        mean_error=integrated_error(result, 3.),
                        mean_unknown=float(np.mean(result.unknown)) if all(x is not None for x in result.unknown) else None,
                        coverage=coverage(trace) if model is not None else None))
    prior._write(out/"evaluation.json", measurements)
    prior._write(out/"paired.json", rollin.paired_results(measurements))
    contrasts = contrast_report(measurements)
    prior._write(out/"contrasts.json", contrasts)
    if source_pins() != pins:
        raise ValueError("source changed")
    summary = dict(status="DIAGNOSTIC_ONLY", mode="fresh-paired-six", fits=len(finals), optimizer_updates=720,
        theta_live_match_checks=theta_checks, classification=contrasts["classification"],
        evaluation_trajectories=len(measurements), collection_work=collection_work,
        evaluation_work=dict(logical_calls=meter.invocations-eval_calls,
                             physical_forwards=meter.model_calls-eval_physical),
        logical_calls=meter.invocations-start_calls, physical_forwards=meter.model_calls-start_physical,
        no_activation=True, old_results_untouched_by_driver=True, simulated_arrival_not_native_speed=True,
        no_new_holdout=True, updates_are_not_equal_compute=True, original_control_reuse=False)
    prior._write(out/"summary.json", summary)
    return summary
