"""Fresh, same-cut continuation comparison; no product runtime or old replay."""
from __future__ import annotations
import hashlib
import importlib.util
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
RESEARCH = HERE.parent
ROLLIN = RESEARCH / "adaptive-visual-rollin"
LEGACY = RESEARCH / "adaptive-visual-loop"


def load_file(name, path):
    """Bind the existing research files by path, avoiding their repeated names."""
    path = Path(path).resolve()
    existing = sys.modules.get(name)
    if existing is not None:
        if Path(existing.__file__).resolve() != path:
            raise ImportError(f"{name} already bound to another research file")
        return existing
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    try:
        spec.loader.exec_module(module)
    except BaseException:
        del sys.modules[name]
        raise
    return module


# The original arrival/belief modules import the legacy name "experiment".
# Bind it BEFORE loading rollin, never to this directory's experiment.py.
if str(LEGACY) not in sys.path:
    sys.path.insert(0, str(LEGACY))
legacy = load_file("experiment", LEGACY / "experiment.py")
rollin_runtime = load_file("visual_continuation_original_runtime", ROLLIN / "runtime.py")
_previous_runtime = sys.modules.get("runtime")
sys.modules["runtime"] = rollin_runtime
try:
    rollin = load_file("visual_continuation_original_experiment", ROLLIN / "experiment.py")
finally:
    if _previous_runtime is None:
        del sys.modules["runtime"]
    else:
        sys.modules["runtime"] = _previous_runtime

import numpy as np
import torch

prior = rollin_runtime.prior
check_cpu_policy = rollin_runtime.check_cpu_policy
coverage = rollin_runtime.coverage
FixedArrivalConsumer = rollin_runtime.FixedArrivalConsumer


def theta_live_match(live, rebuilt):
    """Exact same-path evidence, including signed-zero bits; no approximate norm."""
    if set(live) != set(rebuilt):
        raise ValueError("theta live/rebuilt slot lifetimes differ")
    receipts = []
    for slot, before in live.items():
        after = rebuilt[slot]
        same_shape = before.shape == after.shape
        same_dtype = before.dtype == after.dtype == torch.float32
        on_cpu = before.device.type == after.device.type == "cpu"
        if not (same_shape and same_dtype and on_cpu):
            raise ValueError("theta same-path hidden shape/dtype/device")
        a = before.detach().contiguous().numpy().tobytes()
        b = after.detach().contiguous().numpy().tobytes()
        equal = torch.equal(before, after)
        if not equal or a != b:
            raise ValueError("theta same-path hidden bytes/torch.equal mismatch")
        receipts.append(dict(slot=slot, shape=list(before.shape), dtype=str(before.dtype),
                             torch_equal=True, bytes_equal=True,
                             live_sha256=hashlib.sha256(a).hexdigest(),
                             rebuilt_sha256=hashlib.sha256(b).hexdigest()))
    return receipts


def paired_cuts(cut, pi, theta):
    """Two whole-graph clones of ONE theta cut; change only network and hidden."""
    check_cpu_policy(pi)
    check_cpu_policy(theta)
    if cut["loop"].arrival_policy.network is not theta:
        raise ValueError("common theta roll-in cut required")
    if len(cut["loop"].arrival_policy.contexts) != cut["anchor"]:
        raise ValueError("pre-intervention cut required")
    # Check theta first, before any candidate rollout can touch the shared consumer.
    theta_cut, tr = rollin_runtime.continuation_cut(cut, theta, require_live_match=True)
    slots = theta_live_match(cut["loop"].arrival_policy.states,
                             theta_cut["loop"].arrival_policy.states)
    pi_cut, pr = rollin_runtime.continuation_cut(cut, pi, require_live_match=False)
    checks = {arm: {k: v for k, v in receipt.items() if k != "live_pi_match"}
              for arm, receipt in (("pi", pr), ("theta", tr))}
    checks["theta"].update(same_path_match=True, hidden_slots=slots)
    checks["pi"].update(same_path_match=None)
    return {"pi": pi_cut, "theta": theta_cut}, checks


def label_prefix(rows, cut):
    """Original H2 rollouts/targets, retaining error and cost from the SAME calls.

    This mirrors the original small label loop only to expose its cost terms.
    The original rollout, target formula and BPTT example builder remain reused.
    No extra baseline rollout, new terminal value or new horizon endpoint.
    """
    prior.reference.validate_rows(rows)
    anchor, before, actions = cut["anchor"], cut["budget_before"], cut["actions"]
    if (before["call_cap"] != 6 or not 0 <= before["calls"] <= 6
            or before["pixels"] != before["calls"]*640*640
            or before["pixel_cap"] != 6*640*640):
        raise ValueError("original actual pre-intervention budget")
    defer = next(a for a in actions if a["kind"] == "defer" and a["delay"] == .5)
    baseline, _, _ = prior.rollout(rows, cut, defer, reconsider=True)
    end = anchor/30 + 2.
    base_error = legacy.integrated_error(baseline, end)
    values = np.full(len(actions), np.nan, np.float32)
    valid = np.zeros(len(actions), bool)
    measured, indices, receipts = [], [], []
    calls, pixels = baseline.calls, baseline.preprocess_pixels
    for index, action in enumerate(actions):
        blocked = action["kind"] != "defer" and (cut["detail_busy"] or before["calls"] == 6)
        if blocked:
            receipts.append(dict(action=action, eligible=False, valid=False, value=None,
                                 reason="busy_or_exhausted"))
            continue
        if action == defer:
            result = baseline
        else:
            result, _, _ = prior.rollout(rows, cut, action, reconsider=True)
            calls += result.calls
            pixels += result.preprocess_pixels
        error = legacy.integrated_error(result, end)
        measured.append(result)
        indices.append(index)
        receipts.append(dict(action=action, eligible=True, valid=False, value=None,
            calls=result.calls, preprocess_pixels=result.preprocess_pixels,
            complete=result.complete, integrated_error=error,
            error_gain=None if base_error is None or error is None else base_error-error,
            charged_cost=.02*result.preprocess_pixels/(640*640)))
    ys, oks = legacy.temporal_targets(baseline, measured, horizon_end=end, cost_weight=.02)
    for index, y, ok in zip(indices, ys, oks):
        values[index], valid[index] = y, ok
        receipts[index].update(valid=bool(ok), value=float(y) if ok else None)
    example = prior._example(cut, values, valid)
    if not example["valid"][-1, example["scene_slot"], :4].any():
        raise prior.IncompleteCohort("no measured scene defer at prescribed slot; no replacement")
    base_index = actions.index(defer)
    base_value = float(values[base_index]) if valid[base_index] else None
    for item in receipts:
        item["value_minus_baseline"] = (item["value"]-base_value
            if item["valid"] and base_value is not None else None)
    ranked = sorted((float(v) for v, ok in zip(values, valid) if ok), reverse=True)
    return example, dict(anchor=anchor, budget_before=before, remaining_calls=6-before["calls"],
        detail_busy=cut["detail_busy"], reconsider=True, label_start=anchor/30, label_end=end,
        actions=len(actions), supervised=int(valid.sum()), counterfactual_calls=calls,
        counterfactual_pixels=pixels, action_labels=receipts,
        baseline=dict(action=defer, integrated_error=base_error, calls=baseline.calls,
            preprocess_pixels=baseline.preprocess_pixels, complete=baseline.complete, value=base_value),
        exact_co_best=[i for i, (v, ok) in enumerate(zip(values, valid)) if ok and float(v) == ranked[0]],
        best_margin=ranked[0]-ranked[1] if len(ranked) > 1 else None)


def label_pair(rows, cut, pi, theta):
    branches, checks = paired_cuts(cut, pi, theta)
    outputs = {arm: label_prefix(rows, branches[arm]) for arm in ("pi", "theta")}
    left, right = (outputs[arm][0] for arm in ("pi", "theta"))
    # Full pre/post-observation inputs and eligibility are shared. Missing measured
    # labels in only one suffix are not silently given another cohort/denominator.
    for key in ("values", "known", "resets", "scene_slot", "context_values", "context_known", "valid"):
        if not np.array_equal(left[key], right[key]):
            raise prior.IncompleteCohort("paired inputs/valid labels differ: " + key)
    a, b = (outputs[arm][1]["action_labels"] for arm in ("pi", "theta"))
    if [(x["action"], x["eligible"]) for x in a] != [(x["action"], x["eligible"]) for x in b]:
        raise prior.IncompleteCohort("paired initial candidates/eligibility differ")
    return outputs, checks
