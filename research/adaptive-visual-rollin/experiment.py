"""One diagnostic iteration: frozen pi vs common frozen theta roll-in.

Inject the original finite dataset and bounded recognizer. No downloads,
resource admission, services, production activation or automatic retry.
"""
from __future__ import annotations
import copy
from dataclasses import asdict
import hashlib
import io
import json
import math
from pathlib import Path
import time

# Import this FIRST: it initializes the original research imports. This file
# is loaded as rollin_experiment (not the legacy module named experiment).
from runtime import (prior, FixedArrivalConsumer, check_cpu_policy, continuation_cut,
                     coverage, freeze_delay)
from belief_policy import BeliefValues, CONTEXT_FEATURES
from experiment_belief import tensor_sha256
from policy import FEATURES, value_loss
from experiment import evaluate, integrated_error
import numpy as np
import torch
from torch.nn import functional as F

SEEDS = prior.SEEDS
ARMS = ("pi", "theta")
PROFILE = "visual-rollin-state-coverage-v1"
THETA_SHA256 = {
    31: "2a547c8f9a7c631ea35f798b06ed8c3ccada20b845dc9e446c39f5f9b484ecf9",
    47: "361907bf675c512f858c1b173482046bb271a75e4990f5202f39b106909e9ca4",
    73: "a7aec69a301ca1a728d006893d1374c267d08c6a1b700af6b9848024e5ee3dfc",
}
THETA_TENSORS = {
    31: "737cd15f2773f5b47bdf6ca423c16cb4f8ebb00d31656ba6ae45f119693f17c3",
    47: "b6b8e4df21e3effeaf8c23ec51817e02dadb086d1fe8b5b317b59605a06dcd8f",
    73: "331bff4f0ea8cdff46fa2a1720a8bb2db96420af5915ef08bc60da84b177da9c",
}
PLAN = dict(profile=PROFILE, seeds=list(SEEDS), arms=list(ARMS), steps=120,
    optimizer="Adam", learning_rate=.001, gradient_clip=1., parameters=7752,
    horizon_seconds=2., cost_weight=.02, reconsider=True, rollout_calls=6,
    pixels_per_call=640*640, row_rule="step % 16", slot_rule="step % 3",
    anchor_slots=["seq0", "first-arrival-strictly-between-0-and-30", "seq30"],
    policy_inference="CPU FP32, per-slot batch1", continuation="same frozen pi rebuilt from prefix",
    initialization="same per-seed policy-R1 theta; fresh Adam for each arm",
    evaluation_splits=["train-diagnostic", "dev", "test"], iterations=1,
    benchmark="previously opened diagnostic; no new generalization claim")


def source_pins():
    return {**prior.source_pins(), **{
        "adaptive-visual-rollin/"+name: hashlib.sha256(Path(__file__).with_name(name).read_bytes()).hexdigest()
        for name in ("runtime.py", "experiment.py")}}


def load_theta(path, seed):
    raw = Path(path).read_bytes()
    digest = hashlib.sha256(raw).hexdigest()
    if digest != THETA_SHA256[seed]:
        raise ValueError("exact common policy-R1 theta bytes required")
    saved = torch.load(io.BytesIO(raw), map_location="cpu", weights_only=True)
    expected = dict(profile=prior.PROFILE, distribution="policy", reconsider=True,
                    seed=seed, parameter_count=7752)
    if any(saved.get(key) != value for key, value in expected.items()):
        raise ValueError("common theta metadata")
    network = BeliefValues(mode="observed")
    network.load_state_dict(saved["state_dict"], strict=True)
    network.eval().requires_grad_(False)
    check_cpu_policy(network)
    if tensor_sha256(network) != THETA_TENSORS[seed]:
        raise ValueError("common theta tensors")
    return network, dict(seed=seed, checkpoint_sha256=digest, tensors_sha256=tensor_sha256(network))


def label_composition(label):
    groups = {name: dict(candidates=0, valid_labels=0, excluded_busy_or_exhausted=0)
              for name in ("scene", "object")}
    for item in label["action_labels"]:
        group = groups["scene" if item["action"]["slot"] is None else "object"]
        group["candidates"] += 1
        group["valid_labels"] += int(item["valid"])
        group["excluded_busy_or_exhausted"] += int(item.get("reason") == "busy_or_exhausted")
    return groups


def sequence_loss_with_parts(network, example, device="cpu"):
    """Original loss, plus detached numerators from this same network forward."""
    x, m, y, valid = [torch.as_tensor(example[k], device=device)
                     for k in ("values", "known", "targets", "valid")]
    c, cm = [torch.as_tensor(example[k], device=device)
             for k in ("context_values", "context_known")]
    reset = torch.as_tensor(example["resets"], device=device)
    if (x.ndim != 3 or x.shape != m.shape or x.shape[-1] != len(FEATURES)
            or y.shape != valid.shape or y.shape != (*x.shape[:2], 8)
            or c.shape != (x.shape[0], len(CONTEXT_FEATURES)) or c.shape != cm.shape
            or reset.shape != x.shape[:2] or any(a.dtype != torch.bool for a in (m, valid, cm, reset))
            or not valid.any() or not 0 <= example["scene_slot"] < x.shape[1]):
        raise ValueError("original sequence/mask and scene slot required")
    state = torch.zeros(x.shape[1], network.hidden, device=device)
    scores = []
    for t in range(x.shape[0]):
        state = torch.where(reset[t, :, None], torch.zeros_like(state), state)
        score, state = network(x[t].float(), m[t], state, c[t].float(), cm[t])
        scores.append(score)
    predicted = torch.stack(scores)
    loss = value_loss(predicted.reshape(-1, 8), y.float().reshape(-1, 8), valid.reshape(-1, 8))
    # Metrics have no gradient and never run the network a second time.
    with torch.no_grad():
        p = predicted.detach()
        clean = torch.where(valid, y.float(), torch.zeros_like(y, dtype=torch.float32))
        huber = F.smooth_l1_loss(p, clean, reduction="none")
        report = {}
        for name in ("scene", "object"):
            slots = torch.arange(x.shape[1], device=device) == example["scene_slot"]
            if name == "object":
                slots = ~slots
            mask = valid & slots[None, :, None]
            rows = mask.any(-1)
            rp, ry, rm = p[rows], clean[rows], mask[rows]
            if len(rp):
                maximum = ry.masked_fill(~rm, -torch.inf).max(-1, keepdim=True).values
                optimal = rm & (ry >= maximum - 1e-6)
                logp = F.log_softmax(rp.masked_fill(~rm, -torch.inf), dim=-1)
                terms = -logp.masked_fill(~optimal, 0).sum(-1) / optimal.sum(-1)
                ranking_sum = float(terms.sum().cpu())
                ties = optimal.sum(-1).cpu().tolist()
            else:
                ranking_sum, ties = 0., []
            report[name] = dict(huber_numerator=float(huber[mask].sum().cpu()),
                huber_denominator=int(mask.sum().cpu()), ranking_numerator=ranking_sum,
                ranking_denominator=int(rows.sum().cpu()), tied_best_counts=ties)
        report["loss"] = float(loss.detach().cpu())
    return loss, report


def train(network, examples, *, seed, device):
    if seed not in SEEDS or any(k not in examples for k in prior.sample_schedule()):
        raise prior.IncompleteCohort("complete fixed 16 x 3 cohort required")
    torch.manual_seed(seed)
    network.to(device).train().requires_grad_(True)
    optimizer = torch.optim.Adam(network.parameters(), lr=.001)
    history = []
    for step, (row, slot) in enumerate(prior.sample_schedule()):
        loss, parts = sequence_loss_with_parts(network, examples[row, slot], device)
        if not torch.isfinite(loss):
            raise ValueError("non-finite original loss")
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        norm = torch.nn.utils.clip_grad_norm_(network.parameters(), 1.)
        if not torch.isfinite(norm):
            raise ValueError("non-finite gradient")
        optimizer.step()
        history.append(dict(step=step, row=row, slot=slot, **parts))
    if any(not torch.isfinite(p).all() for p in network.parameters()):
        raise ValueError("non-finite final weights")
    return history


def finite_bound():
    prefixes = len(SEEDS)*len(ARMS)*16
    cuts = prefixes*3
    actions = 8+16*8
    # All 24 original variants: train coverage + dev/test, fixed + 3 theta + 6 finals.
    evaluations = 24*(1+len(SEEDS)*(1+len(ARMS)))
    return dict(prefix_rollouts=prefixes, cut_labels=cuts, actions_per_cut_max=actions,
        evaluation_trajectories=evaluations,
        consumer_calls_max=(prefixes+cuts*actions+evaluations)*6,
        counterfactual_ticks_max=cuts*actions*60, warmup_included=False,
        fits=6, optimizer_updates=720)


def paired_results(measurements):
    """Pair within seed/source, then average the two variants; frames are not samples."""
    lookup = {(m["split"], m["image_id"], m["variant"], m["arm"], m["seed"]): m
              for m in measurements}
    if len(lookup) != len(measurements):
        raise ValueError("duplicate evaluation identity")
    output = []
    for split in ("train", "dev", "test"):
        images = sorted({m["image_id"] for m in measurements if m["split"] == split})
        for image in images:
            for seed in SEEDS:
                for arm in ARMS:
                    pairs = [(lookup[split, image, v, arm, seed],
                              lookup[split, image, v, "common-theta", seed]) for v in (0, 1)]
                    item = dict(split=split, image_id=image, seed=seed, arm=arm, variant_count=2)
                    for key in ("mean_error", "mean_unknown", "calls"):
                        values = [a[key]-b[key] if a[key] is not None and b[key] is not None
                                  else None for a, b in pairs]
                        item[key+"_minus_common_theta"] = (
                            sum(values)/2 if all(v is not None for v in values) else None)
                    item["coverage"] = {}
                    for slot in ("seq30", "first_arrival"):
                        rows = [(a["coverage"][slot], b["coverage"][slot]) for a, b in pairs]
                        present = sum(a["present"] and b["present"] for a, b in rows)
                        entry = dict(paired_present=present, total_variants=2)
                        for key in ("remaining_calls", "exhausted", "pending_before_selection",
                                    "pending_after_tick"):
                            entry[key+"_minus_common_theta"] = (
                                sum(float(a[key])-float(b[key]) for a, b in rows)/2
                                if present == 2 else None)
                        known = sum(a.get("last_full_arrival_age_known", False)
                                    and b.get("last_full_arrival_age_known", False) for a, b in rows)
                        entry["age_paired_known"] = known
                        entry["age_minus_common_theta"] = (
                            sum(a["last_full_arrival_age"]-b["last_full_arrival_age"] for a,b in rows)/2
                            if present == 2 and known == 2 else None)
                        item["coverage"][slot] = entry
                    output.append(item)
    return output


def run_comparison(dataset, consumer, encoder_key, output_root, *,
                   pi_checkpoints, theta_checkpoints, delay_manifest, device, assets=None):
    """All collection first, then six fits, freeze all weights before any evaluation."""
    prior.reference.validate_dataset(dataset)
    if set(pi_checkpoints) != set(SEEDS) or set(theta_checkpoints) != set(SEEDS):
        raise ValueError("all three original pi and common theta checkpoints")
    if (delay_manifest["encoder_key"] != encoder_key or delay_manifest["resize"] != [640, 640]
            or float(delay_manifest["delta"]).hex() != delay_manifest["delta_hex"]):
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
    started = time.perf_counter()
    for seed, (pi, theta, pin, tin) in originals.items():
        for arm in ARMS:
            examples[seed, arm] = {}
        for row, (image, variant, records) in enumerate(dataset["train"]):
            entry = dict(seed=seed, row=row, image_id=image, variant=variant, arms=[])
            collection.append(entry)
            try:
                for arm, rollin in (("pi", pi), ("theta", theta)):
                    cuts, receipt = prior.capture_prefixes(records, meter, encoder_key, rollin,
                                                         distribution="policy", reconsider=True)
                    current = dict(arm=arm, prefix=receipt, coverage=coverage(receipt["trace"]), labels=[])
                    entry["arms"].append(current)
                    for slot in range(3):
                        cut, rebuilt = continuation_cut(cuts[slot], pi, require_live_match=arm == "pi")
                        example, label = prior.label_prefix(records, cut, reconsider=True)
                        examples[seed, arm][row, slot] = example
                        current["labels"].append(dict(slot=slot, rebuild=rebuilt,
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
            metadata = dict(profile=PROFILE, seed=seed, arm=arm, initial=tin,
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
    prior._write(out/"paired.json", paired_results(measurements))
    if source_pins() != pins:
        raise ValueError("source changed")
    summary = dict(status="DIAGNOSTIC_ONLY", fits=len(finals), optimizer_updates=720,
        evaluation_trajectories=len(measurements), collection_work=collection_work,
        evaluation_work=dict(logical_calls=meter.invocations-eval_calls,
                             physical_forwards=meter.model_calls-eval_physical),
        logical_calls=meter.invocations-start_calls, physical_forwards=meter.model_calls-start_physical,
        no_activation=True, old_results_unchanged=True, simulated_arrival_not_native_speed=True,
        no_new_holdout=True, updates_are_not_equal_compute=True)
    prior._write(out/"summary.json", summary)
    return summary
