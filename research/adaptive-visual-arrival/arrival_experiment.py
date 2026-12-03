"""One frozen-policy iteration: receipt redecision x roll-in distribution.

The caller injects the bounded recognizer and three exact prior single-fixed4
checkpoints. No downloads, device selection, services or production activation.
"""
from __future__ import annotations
import copy
from dataclasses import asdict
import hashlib
import importlib.util
import io
import json
import math
from pathlib import Path
import numpy as np
import torch
from arrival_runtime import ArrivalPolicy, ArrivalLoop, clone_loop, budget_state
from belief_policy import BeliefValues, CONTEXT_FEATURES
from experiment_belief import sequence_loss, tensor_sha256, source_pins as belief_pins
from policy import FEATURES
from experiment import evaluate, temporal_targets, integrated_error, MissingCrop

# Reuse the original fixed baseline and cohort checks, without confusing this
# repository's coverage.py with the unrelated installed code-coverage package.
_REFERENCE_PATH = Path(__file__).resolve().parents[1] / "adaptive-visual-coverage" / "coverage.py"
_spec = importlib.util.spec_from_file_location("arrival_original_coverage", _REFERENCE_PATH)
reference = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(reference)

SEEDS = (31, 47, 73)
CELLS = tuple((d, r) for d in ("fixed", "policy") for r in (False, True))
PROFILE = "arrival-frozen-policy-2x2-v1"
INITIAL_SHA256 = {
    31: "234087ab834a4b010ded04b4b022c00db66c1c9c3595752c9cd9e1455ac6c16c",
    47: "a4aee14e128f86681a76b23ea7190f05480503bb8af1c77f3168493233839da1",
    73: "07b3c856aaf0f84048ce5b939b7d4183d3221232a7c45f9e909ccaddc8440e4e",
}
PLAN = dict(profile=PROFILE, seeds=list(SEEDS), cells=[dict(distribution=d, reconsider=r) for d,r in CELLS],
    steps=120, optimizer="Adam", learning_rate=.001, gradient_clip=1., parameters=7752,
    horizon_seconds=2., cost_weight=.02, rollout_calls=6, pixels_per_call=640*640,
    rgb_size=[160,96], anchor_slots=["seq0","first-delivery-strictly-between-0-and-30","seq30"],
    row_rule="step % 16", slot_rule="step % 3", continuation="same frozen pi; R follows cell",
    fixed_prefix="same original fixed0.5 prefix for R- and R+",
    initialization="full corresponding single-fixed4 pi state; fresh Adam for each cell",
    benchmark="previously-opened-fixed-benchmark-diagnostic", policy_iterations=1)


class IncompleteCohort(ValueError):
    pass


def source_pins():
    return {**belief_pins(), "adaptive-visual-coverage/coverage.py":
            hashlib.sha256(_REFERENCE_PATH.read_bytes()).hexdigest(),
            **{"adaptive-visual-arrival/"+name: hashlib.sha256(Path(__file__).with_name(name).read_bytes()).hexdigest()
               for name in ("arrival_runtime.py", "arrival_experiment.py")}}


def _write(path, value):
    Path(path).write_bytes((json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False)+"\n").encode("utf-8"))


def load_checkpoint(path, *, seed, expected_sha):
    """One byte snapshot binds the checkpoint hash to exactly the state loaded."""
    raw = Path(path).read_bytes()
    digest = hashlib.sha256(raw).hexdigest()
    if digest != expected_sha:
        raise ValueError("frozen pi checkpoint bytes changed")
    saved = torch.load(io.BytesIO(raw), map_location="cpu", weights_only=True)
    expected = dict(profile="observed-anchor-budget-2x2-v1", coverage="single", cap_mode="fixed4",
                    mode="observed", arm="joint", seed=seed, parameter_count=7752)
    if any(saved.get(k) != v for k,v in expected.items()):
        raise ValueError("corresponding single-fixed4 checkpoint required")
    network = BeliefValues(mode="observed")
    network.load_state_dict(saved["state_dict"], strict=True)
    if sum(p.numel() for p in network.parameters()) != 7752 or any(not torch.isfinite(p).all() for p in network.parameters()):
        raise ValueError("finite original 7752 parameter state")
    network.eval().requires_grad_(False)
    return network, dict(seed=seed, checkpoint_sha256=digest, tensors_sha256=tensor_sha256(network))


def _check_pi(network):
    if (network.mode != "observed" or network.training or any(p.requires_grad for p in network.parameters())
            or sum(p.numel() for p in network.parameters()) != 7752):
        raise ValueError("frozen observed pi required")


def make_loop(network, consumer, encoder_key, *, reconsider=False, arm="joint"):
    return ArrivalLoop(ArrivalPolicy(network, reconsider=reconsider, arm=arm), consumer, encoder_key)


def _tick(loop, row):
    return loop.tick(row.frame, row.rgb, aligned=row.aligned, relevance=row.relevance, features=row.features)


def capture_prefixes(rows, consumer, encoder_key, pi, *, distribution, reconsider):
    """Save the whole loop before each intervention tick, never after its application.

    Fixed roll-in ignores R by design; both R cells later use this SAME cut.
    Policy roll-in uses the corresponding R. Only causal inputs are retained.
    """
    reference.validate_rows(rows)
    _check_pi(pi)
    if distribution not in ("fixed", "policy") or type(reconsider) is not bool:
        raise ValueError("frozen R x D cell")
    loop = make_loop(pi, consumer, encoder_key, reconsider=reconsider if distribution == "policy" else False,
                     arm="joint" if distribution == "policy" else "fixed")
    policy = loop.arrival_policy
    cuts, delivery = {}, None
    for index, row in enumerate(rows[:31]):
        possible = index in (0, 30) or (delivery is None and policy.confirmed_application is not None)
        before = clone_loop(loop) if possible else None
        try:
            _tick(loop, row)
        except MissingCrop as error:
            raise IncompleteCohort("roll-in crop unmeasured; no substituted trajectory") from error
        slot = 0 if index == 0 else 2 if index == 30 else None
        if delivery is None and policy.last_delivery is not None:
            delivery = index
            if not 0 < index < 30:
                raise IncompleteCohort("first delivery must be strictly 0 < seq < 30")
            slot = 1
        if slot is not None:
            if before is None:
                raise AssertionError("tick-before cut missing")
            cuts[slot] = dict(loop=before, anchor=index,
                histories=copy.deepcopy(policy.histories), contexts=copy.deepcopy(policy.contexts),
                actions=copy.deepcopy(policy.decision_actions), detail_busy=policy.decision_busy,
                budget_before=copy.deepcopy(policy.trace[-1]["budget_before"]),
                selected=copy.deepcopy(policy.last_action))
    if delivery is None or set(cuts) != {0,1,2}:
        raise IncompleteCohort("missing prescribed arrival slot; no moving, resampling or duplicate weighting")
    return cuts, dict(distribution=distribution, prefix_reconsider=policy.reconsider,
        anchors=[cuts[i]["anchor"] for i in range(3)], budget=budget_state(loop.budget),
        prefix_frames=31, trace=policy.trace)


def rollout(rows, cut, action, *, reconsider):
    """All causal RAM is cloned before the first tick; continuation uses frozen pi."""
    loop = clone_loop(cut["loop"])
    policy = loop.arrival_policy
    policy.arm = "joint"
    policy.reconsider = reconsider
    policy.force_once(action)
    trace_start = len(policy.trace)
    anchor = cut["anchor"]
    suffix = rows[anchor:anchor+60]
    if len(suffix) != 60:
        raise ValueError("original complete H2 support required")
    result = evaluate(loop, suffix)
    return result, policy.trace[trace_start:], loop


def _example(cut, targets, valid):
    histories, contexts = cut["histories"], cut["contexts"]
    slots = list(histories)
    length = cut["anchor"]+1
    if None not in histories or len(histories[None]) != length or len(contexts) != length:
        raise ValueError("complete causal training prefix")
    values = np.zeros((length,len(slots),len(FEATURES)), np.float32)
    known = np.zeros_like(values, bool)
    resets = np.zeros((length,len(slots)), bool)
    y = np.full((length,len(slots),8), np.nan, np.float32)
    mask = np.zeros_like(y, bool)
    for slot,key in enumerate(slots):
        history=histories[key]; offset=length-len(history); resets[offset,slot]=True
        for t,(v,m) in enumerate(history,offset): values[t,slot],known[t,slot]=v,m
    for action,value,ok in zip(cut["actions"],targets,valid):
        slot=slots.index(action["slot"])
        y[-1,slot,action["head"]],mask[-1,slot,action["head"]]=value,ok
    return dict(values=values, known=known, targets=y, valid=mask, resets=resets,
        scene_slot=slots.index(None), context_values=np.stack([v for v,m in contexts]),
        context_known=np.stack([m for v,m in contexts]))


def label_prefix(rows, cut, *, reconsider):
    """The original scalar loss/target; actual cumulative budgets are never reset."""
    reference.validate_rows(rows)
    anchor = cut["anchor"]
    before = cut["budget_before"]
    if (before["call_cap"] != 6 or not 0 <= before["calls"] <= 6
            or before["pixels"] != before["calls"]*640*640
            or before["pixel_cap"] != 6*640*640):
        raise ValueError("original actual pre-intervention budget")
    actions = cut["actions"]
    defer = next(a for a in actions if a["kind"] == "defer" and a["delay"] == .5)
    baseline,_,_ = rollout(rows, cut, defer, reconsider=reconsider)
    values = np.full(len(actions), np.nan, np.float32)
    valid = np.zeros(len(actions), bool)
    measured, indices, receipts = [], [], []
    calls, pixels = baseline.calls, baseline.preprocess_pixels
    for index, action in enumerate(actions):
        blocked = action["kind"] != "defer" and (cut["detail_busy"] or before["calls"] == 6)
        if blocked:
            receipts.append(dict(action=action, valid=False, value=None, reason="busy_or_exhausted"))
            continue
        if action == defer:
            result = baseline  # exact same intervention; no duplicate consumer calls
        else:
            result,_,_ = rollout(rows, cut, action, reconsider=reconsider)
            calls += result.calls; pixels += result.preprocess_pixels
        measured.append(result); indices.append(index)
        receipts.append(dict(action=action, valid=False, value=None,
                             calls=result.calls, preprocess_pixels=result.preprocess_pixels,
                             complete=result.complete))
    ys,oks = temporal_targets(baseline, measured, horizon_end=anchor/30+2., cost_weight=.02)
    for index,y,ok in zip(indices,ys,oks):
        values[index],valid[index] = y,ok
        receipts[index].update(valid=bool(ok), value=float(y) if ok else None)
    example = _example(cut,values,valid)
    if not example["valid"][-1,example["scene_slot"],:4].any():
        raise IncompleteCohort("no measured scene defer at prescribed slot; no replacement")
    return example, dict(anchor=anchor, budget_before=before, remaining_calls=6-before["calls"],
        detail_busy=cut["detail_busy"], reconsider=reconsider, label_start=anchor/30, label_end=anchor/30+2.,
        actions=len(actions), supervised=int(valid.sum()), counterfactual_calls=calls,
        counterfactual_pixels=pixels, action_labels=receipts)


def sample_schedule():
    return tuple((step%16,step%3) for step in range(120))


def train_fixed(network, examples, *, seed, device="cpu"):
    if seed not in SEEDS or any(key not in examples for key in sample_schedule()):
        raise IncompleteCohort("complete prescribed 16 x 3 cohort required before fit")
    torch.manual_seed(seed)
    network.to(device).train().requires_grad_(True)
    optimizer = torch.optim.Adam(network.parameters(),lr=.001)
    losses = []
    for key in sample_schedule():
        loss = sequence_loss(network, examples[key], device)
        if not torch.isfinite(loss):
            raise ValueError("non-finite loss; preserve this failed run")
        optimizer.zero_grad(set_to_none=True); loss.backward()
        norm = torch.nn.utils.clip_grad_norm_(network.parameters(),1.)
        if not torch.isfinite(norm):
            raise ValueError("non-finite gradient; preserve this failed run")
        optimizer.step(); losses.append(float(loss.detach().cpu()))
    if any(not torch.isfinite(p).all() for p in network.parameters()):
        raise ValueError("non-finite final state")
    return losses


def training_work(examples):
    schedule = sample_schedule()
    return dict(updates=120,
        index_table=[dict(step=i,row=r,slot=s,anchor=examples[r,s]["values"].shape[0]-1)
                     for i,(r,s) in enumerate(schedule)],
        prefix_frames=sum(examples[k]["values"].shape[0] for k in schedule),
        recurrent_slot_ticks=sum(int(np.prod(examples[k]["values"].shape[:2])) for k in schedule),
        supervised_label_uses=sum(int(examples[k]["valid"].sum()) for k in schedule))


def finite_bound():
    """Worst case before any cache reuse; one consumer call may be one native forward.

    16 retained objects, 8 scene + 8 per-object actions; the defer0.5 reference
    is one of these actions and reused, not a 137th rollout. Warmup is external.
    """
    prefixes = len(SEEDS)*16*3  # fixed shared R pair, policy R-, policy R+
    cuts = len(SEEDS)*len(CELLS)*16*3
    max_actions = 8+16*8
    evaluations = 8*(1+len(SEEDS)*len(CELLS))
    return dict(prefix_rollouts=prefixes, cut_labels=cuts, actions_per_cut_max=max_actions,
        prefix_consumer_calls_max=prefixes*6, label_consumer_calls_max=cuts*max_actions*6,
        evaluation_trajectories=evaluations, evaluation_consumer_calls_max=evaluations*6,
        consumer_calls_max=(prefixes+cuts*max_actions+evaluations)*6,
        counterfactual_ticks_max=cuts*max_actions*60, warmup_included=False)


def evaluate_traced(rows, consumer, encoder_key, network=None, *, reconsider=False):
    if network is None:
        # Original reference implementation: no ArrivalLoop, no R or new policy.
        return reference.evaluate_traced(rows, consumer, encoder_key)
    loop = make_loop(network, consumer, encoder_key, reconsider=reconsider)
    result = evaluate(loop, rows)
    return result,loop.arrival_policy.trace


def run_factorial(dataset, consumer, encoder_key, output_root, *, checkpoints, device="cpu", assets=None):
    """12 new fits, all frozen before dev/test; one iteration, not final on-policy training."""
    reference.validate_dataset(dataset)
    if set(checkpoints) != set(SEEDS):
        raise ValueError("three frozen pi checkpoints required")
    initials = {seed:load_checkpoint(checkpoints[seed],seed=seed,expected_sha=INITIAL_SHA256[seed]) for seed in SEEDS}
    out = Path(output_root); out.mkdir(parents=True,exist_ok=False)
    pins = source_pins()
    plan = dict(PLAN, source_pins=pins, assets=assets or {}, encoder_key=encoder_key,
        initial_pins=[receipt for pi,receipt in initials.values()], finite_bound=finite_bound(),
        train_rows=[dict(row=i,image_id=image,variant=v) for i,(image,v,_) in enumerate(dataset["train"])],
        schedule=[dict(step=i,row=r,slot=s) for i,(r,s) in enumerate(sample_schedule())])
    _write(out/"plan.json",plan)
    meter = reference.MeterConsumer(consumer)
    start_calls,start_physical = meter.invocations,meter.model_calls
    examples,collection,target_hashes = {},[],{}
    # Collect every prescribed cell before the first fit. No partial-cohort fits.
    for seed,(pi,initial) in initials.items():
        for d,r in CELLS: examples[seed,d,r]={}
        for row,(image,variant,records) in enumerate(dataset["train"]):
            entry = dict(seed=seed,row=row,image_id=image,variant=variant,prefixes=[],labels=[])
            collection.append(entry)
            try:
                fixed,receipt = capture_prefixes(records,meter,encoder_key,pi,distribution="fixed",reconsider=False)
                entry["prefixes"].append(receipt)
                for d,r in CELLS:
                    if d == "fixed": cuts = fixed
                    else:
                        cuts,receipt = capture_prefixes(records,meter,encoder_key,pi,distribution=d,reconsider=r)
                        entry["prefixes"].append(receipt)
                    for slot in range(3):
                        example,label = label_prefix(records,cuts[slot],reconsider=r)
                        examples[seed,d,r][row,slot] = example
                        entry["labels"].append(dict(distribution=d,slot=slot,**label))
            except IncompleteCohort as error:
                entry["failure"]=str(error)
                _write(out/"collection.json",collection)
                _write(out/"incomplete-cohort.json",dict(status="INCOMPLETE_TRAINING_COHORT",seed=seed,row=row,reason=str(error),fits=0))
                raise
            _write(out/"collection.json",collection)
        if tensor_sha256(pi) != initial["tensors_sha256"]:
            raise ValueError("frozen pi changed during collection")
        for d,r in CELLS:
            file = out/f"training-targets-{seed}-{d}-R{int(r)}.npz"
            np.savez_compressed(file, **{f"{row}_{slot}_{k}":v for (row,slot),e in examples[seed,d,r].items() for k,v in e.items()})
            target_hashes[seed,d,r] = hashlib.sha256(file.read_bytes()).hexdigest()
    collection_work=dict(consumer_invocations=meter.invocations-start_calls,physical_model_calls=meter.model_calls-start_physical)
    finals=[]
    for seed,(pi,initial) in initials.items():
        for d,r in CELLS:
            network=copy.deepcopy(pi)
            if tensor_sha256(network) != initial["tensors_sha256"]:
                raise ValueError("all four cells must start from full same pi weights")
            losses=train_fixed(network,examples[seed,d,r],seed=seed,device=device)
            if len(losses)!=120 or not all(math.isfinite(v) for v in losses):
                raise ValueError("actual finite 120-update fit required")
            metadata=dict(profile=PROFILE,distribution=d,reconsider=r,seed=seed,plan=plan,
                initial=initial,training_targets_sha256=target_hashes[seed,d,r],parameter_count=7752,
                training_work=training_work(examples[seed,d,r]),losses=losses)
            file=out/f"{d}-R{int(r)}-{seed}.pt"
            torch.save(dict(**metadata,state_dict=network.cpu().state_dict()),file)
            finals.append(dict(**metadata,path=file.name,sha256=hashlib.sha256(file.read_bytes()).hexdigest(),
                               tensors_sha256=tensor_sha256(network)))
        if tensor_sha256(pi) != initial["tensors_sha256"]:
            raise ValueError("candidate optimizer mutated frozen pi")
    _write(out/"frozen-finals.json",finals)
    measurements=[]
    with (out/"decision-traces.jsonl").open("x",encoding="utf-8",newline="\n") as trace_file:
        for split in ("dev","test"):
            for image,variant,records in dataset[split]:
                for fit in [None,*finals]:
                    if fit is None:
                        network=None; identity=dict(distribution="fixed-baseline",reconsider=False,seed=None)
                    else:
                        raw=(out/fit["path"]).read_bytes()
                        if hashlib.sha256(raw).hexdigest()!=fit["sha256"]:
                            raise ValueError("final checkpoint bytes changed")
                        saved=torch.load(io.BytesIO(raw),map_location=device,weights_only=True)
                        network=BeliefValues(mode="observed").to(device)
                        network.load_state_dict(saved["state_dict"],strict=True)
                        network.eval().requires_grad_(False)
                        if tensor_sha256(network)!=fit["tensors_sha256"]:
                            raise ValueError("frozen final tensors changed")
                        identity={k:fit[k] for k in ("distribution","reconsider","seed")}
                    result,trace=evaluate_traced(records,meter,encoder_key,network,reconsider=identity["reconsider"])
                    trial=dict(split=split,image_id=image,variant=variant,**identity)
                    for tick in trace: trace_file.write(json.dumps(dict(trial=trial,**tick),allow_nan=False)+"\n")
                    trace_file.flush()
                    measurements.append(dict(**trial,**asdict(result),mean_error=integrated_error(result,3.)))
    _write(out/"evaluation.json",measurements)
    rows=[]
    for split in ("dev","test"):
        for d,r,seed in [("fixed-baseline",False,None),*((f["distribution"],f["reconsider"],f["seed"]) for f in finals)]:
            cohort=[m for m in measurements if (m["split"],m["distribution"],m["reconsider"],m["seed"])==(split,d,r,seed)]
            complete=len(cohort)==4 and all(m["complete"] and m["mean_error"] is not None and all(u is not None for u in m["unknown"]) for m in cohort)
            rows.append(dict(split=split,distribution=d,reconsider=r,seed=seed,complete=complete,
                trajectories=len(cohort),macro_error=float(np.mean([m["mean_error"] for m in cohort])) if complete else None,
                macro_unknown=float(np.mean([np.mean(m["unknown"]) for m in cohort])) if complete else None,
                actual_calls=[m["calls"] for m in cohort],preprocess_pixels=[m["preprocess_pixels"] for m in cohort]))
    if source_pins()!=pins:
        raise ValueError("research source changed")
    summary=dict(status="DIAGNOSTIC_ONLY",rows=rows,fits=len(finals),optimizer_updates=1440,
        evaluation_trajectories=len(measurements),collection_work=collection_work,
        consumer_invocations=meter.invocations-start_calls,physical_model_calls=meter.model_calls-start_physical,
        source_unchanged=True,no_new_holdout=True,no_quality_acceptance_or_activation=True,
        policy_iteration_count=1,compute_note="Equal updates are not equal prefix FLOPs, label counts or native calls.")
    _write(out/"summary.json",summary)
    return summary
