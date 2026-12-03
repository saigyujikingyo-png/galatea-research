"""Finite CPU mechanics checks for Root. No old experiment or holdout is run."""
from __future__ import annotations

import argparse
import importlib.util
import json
from pathlib import Path
import sys
import time

sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent
_spec = importlib.util.spec_from_file_location("aff_fastslow_check_experiment", HERE / "experiment.py")
x = importlib.util.module_from_spec(_spec)
sys.modules[_spec.name] = x
_spec.loader.exec_module(x)
k, torch, e = x.k, x.torch, x.e


def check(condition, message):
    if not condition:
        raise AssertionError(message)


def raises(code, operation):
    try:
        operation()
    except ValueError as error:
        check(code in str(error), "wrong rejection: " + str(error))
    else:
        raise AssertionError("expected rejection " + code)


def observed(batch=2):
    values = torch.linspace(.1, .9, 16).repeat(batch, 1)
    values[:, 5], values[:, 11] = -.3, .2
    return torch.cat((values, torch.ones_like(values), torch.zeros_like(values)), 1)


def counts_and_initialization(work):
    record = x.initialization()
    for arm, capacity in record["capacity"].items():
        check(capacity["parameterCount"] == 588616, "registered parameter count")
        check(capacity["stateBytesPerRow"] == 7201, "1800 f32 and one bool")
        check(all(v["trainable"] for v in capacity["parameters"].values()), "frozen padding")
    check(k.CONTINUOUS == (0, 1, 4, 5, 6, 7, 8, 9, 11, 12, 13, 14, 15), "J coordinates")
    return record


def sparse_reference(work):
    results = {}
    for arm in k.ARMS:
        model = k.build_kernel(arm)
        expected = [[(i // 300) * 300 + j if arm == "split" else (i + j) % 600
                     for j in range(300)] for i in range(600)]
        check(torch.equal(model.routing, torch.tensor(expected)), "routing")
        check(all(len(set(row)) == 300 for row in expected), "duplicate stored edge")
        if arm == "connected":
            # Every node connects to its successor, a 600-node cycle.
            check(all((i + 1) % 600 in expected[i] for i in range(600)), "disconnected control")
        layer = k.RowSparseLinear().double()
        values = torch.linspace(-.7, .8, 1200, dtype=torch.float64).reshape(2, 600).requires_grad_()
        selected = [0, 299, 300, 599]
        actual = layer(values, model.routing)[:, selected]
        # Explicit dot-products are independent of the scatter-to-dense operation.
        reference = torch.stack([(values[:, expected[i]] * layer.weight[i]).sum(-1)
                                 + layer.bias[i] for i in selected], 1)
        error = float((actual - reference).detach().abs().max())
        weights = actual.new_tensor([[1., -2., 3., -4.], [-.5, .3, -.2, .7]])
        ga = torch.autograd.grad((actual * weights).sum(), (values, layer.weight, layer.bias),
                                 retain_graph=True)
        gr = torch.autograd.grad((reference * weights).sum(), (values, layer.weight, layer.bias))
        derivative = max(float((a - b).abs().max()) for a, b in zip(ga, gr))
        check(error < 1e-11 and derivative < 1e-11, "sparse forward/backward reference")
        results[arm] = {"maxAbs": error, "gradientMaxAbs": derivative}
    return results


def state_and_forecast(work):
    results = {}
    for arm in k.ARMS:
        m = k.build_kernel(arm)
        inputs = observed()
        initial = m.initial(2)
        original = tuple(v.clone() for v in initial)
        _, cold = m.step(torch.zeros_like(inputs), initial, torch.zeros(2))
        check(not bool(cold.initialized.any()), "missing initialized")
        output, state = m.step(inputs, initial, torch.zeros(2))
        encoded = torch.tanh(m.input(inputs))
        check(torch.equal(state.h, encoded) and bool(state.initialized.all()), "first observation")
        check(all(torch.equal(a, b) for a, b in zip(initial, original)), "caller state mutation")
        future = state.h + (state.mu - state.h) * (-torch.expm1(-15000. / state.tau))
        expected = k.decoded(m.head(future))
        check(torch.allclose(output, expected, atol=2e-6, rtol=0), "separate forecast")
        zero = torch.zeros_like(inputs)
        full, end = m.step(zero, state, torch.full((2,), 12345.), event=False)
        split = state.clone()
        for _ in range(4):
            small, split = m.step(zero, split, torch.full((2,), 12345. / 4), event=False)
        error = max(float((end.h - split.h).detach().abs().max()),
                    float((full - small).detach().abs().max()))
        check(error <= 2e-6, "quiet flow composition")
        check(torch.equal(end.mu, state.mu) and torch.equal(end.tau, state.tau), "held coefficients")
        reset = state.reset(torch.tensor([True, False]))
        check(not bool(reset.initialized[0]) and bool(reset.initialized[1]), "row reset")
        check(torch.equal(reset.h[1], state.h[1]) and not bool(reset.h[0].any()), "reset state")
        check(bool(((state.tau >= m.tau_lower) &
                    (state.tau <= m.tau_lower + m.tau_width)).all()), "rate range")
        results[arm] = {"compositionMaxAbs": error, "stateBytes": k.capacity_record(m)["stateBytesPerRow"]}
    return results


def innovation_semantics(work):
    for arm in k.ARMS:
        model = k.build_kernel(arm)
        inputs = observed()
        _, state = model.step(inputs, model.initial(2), torch.zeros(2))
        with torch.no_grad():
            model.innovation_K.fill_(.01)
        changed = inputs.clone()
        changed[:, 2], changed[:, 3], changed[:, 10] = 1., 0., 1.
        _, left, current = model.step(inputs, state, torch.zeros(2), return_current=True)
        _, right = model.step(changed, state, torch.zeros(2))
        check(torch.equal(left.h, right.h), "binary residual leaked into direct innovation")
        expected_current = k.normalized(k.decoded(model.head(state.h)))
        check(torch.allclose(current["prediction"], expected_current, atol=1e-7, rtol=0),
              "pre-correction current readout")
        residual = (inputs[:, 16:32] *
                    (k.normalized(inputs[:, :16]) - expected_current))[:, k.CONTINUOUS]
        expected = state.h + (1 - state.h.abs()) * torch.tanh(
            torch.nn.functional.linear(residual, model.innovation_K))
        check(torch.allclose(left.h, expected, atol=2e-6, rtol=0), "J innovation equation")
    return {"binaryCoordinatesExcludedOnlyFromDirectCorrection": True}


def gradients_and_adam(work):
    results = {}
    for arm in k.ARMS:
        model = k.build_kernel(arm)
        optimizer = e.optimizer_for(model, "F", {"lr": 1e-4, "tauLr": .005})
        state, inputs, loss = model.initial(2), observed(), 0.
        for elapsed in (0., 1500., 2900.):
            prediction, state = model.step(inputs, state, torch.full((2,), elapsed))
            loss = loss + k.normalized(prediction).square().mean()
        loss.backward()
        values = {}
        for name, parameter in model.named_parameters():
            check(parameter.grad is not None and bool(torch.isfinite(parameter.grad).all()),
                  "missing/nonfinite gradient " + name)
            values[name] = int((parameter.grad != 0).sum())
            check(values[name] > 0, "inactive tensor group " + name)
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1., error_if_nonfinite=True)
        optimizer.step()
        record = k.capacity_record(model, optimizer)
        check(all(row["updates"] == 1 for row in record["adam"].values()), "actual Adam step")
        check(record["adamBytes"] == 2 * 588616 * 4 + len(k.SHAPES) * 4, "Adam storage")
        results[arm] = {"nonzeroGradientElements": values, "adamBytes": record["adamBytes"],
                        "syntheticCheckUpdates": 1, "formalUpdates": 0}
    return results


def artifact_roundtrip(work):
    results = {}
    for arm in k.ARMS:
        model = k.build_kernel(arm)
        target = work / ("weights-" + arm)
        receipt = k.export_model(target, model, k.snapshot(model))
        loaded, _ = k.load_model(target, receipt["weightsSha256"], arm)
        check(all(torch.equal(a, b) for a, b in
                  zip(model.parameters(), loaded.parameters())), "cold weight byte equivalence")
        raises("FASTSLOW_MANIFEST", lambda: k.load_model(target, "0" * 64, arm))
        other = "split" if arm == "connected" else "connected"
        raises("FASTSLOW_MANIFEST", lambda: k.load_model(target, receipt["weightsSha256"], other))
        bad = work / ("truncated-" + arm)
        bad.mkdir()
        x.write_json(bad / "manifest.json", receipt)
        with (bad / "weights.f32le").open("xb") as handle:
            handle.write((target / "weights.f32le").read_bytes()[:-4])
        raises("FASTSLOW_WEIGHT_SIZE", lambda: k.load_model(bad, receipt["weightsSha256"], arm))
        results[arm] = receipt
    return results


def malformed_and_deadline(work):
    model = k.build_kernel("split")
    inputs, state = observed(), model.initial(2)
    raises("ELAPSED", lambda: model.step(inputs, state, torch.tensor([-1., 0.])))
    invalid = inputs.clone()
    invalid[0, 0] = float("nan")
    raises("HELD_NONFINITE_F32", lambda: model.step(invalid, state, torch.zeros(2)))
    bad = inputs.clone()
    bad[:, 16] = .5
    raises("HELD_ENCODED_INPUT", lambda: model.step(bad, state, torch.zeros(2)))
    raises("FASTSLOW_ARM", lambda: k.build_kernel("other"))
    model.execution_deadline = time.monotonic() - 1
    raises("RUN_TIME_BUDGET", lambda: model.step(inputs, state, torch.zeros(2)))
    return {"invalidInputsRefused": True}


def selection_and_blind_order(work):
    check(x.select_best(None, 24, 1.), "first selection")
    check(not x.select_best({"metrics": {"level": 1.}}, 48, 1.), "tie changed epoch")
    check(x.select_best({"metrics": {"level": 1.}}, 72, .99), "lower objective rejected")
    raises("SELECTION_POINT", lambda: x.select_best(None, 12, .1))
    raises("SELECTION_POINT", lambda: x.select_best(None, 24, float("nan")))
    # A nonexistent adapter/manifest cannot even be touched before both selections.
    raises("BOTH_SELECTIONS_REQUIRED", lambda: x.open_holdout(work, {}, {}, {}))
    return {"preSelectionHoldoutRefused": True, "earliestExactTie": True}


def coverage_and_effect(work):
    empty = e.response_context([])
    check(not empty["pass"] and empty["coverage"]["expectedCount"] == 48,
          "missing old response coverage hidden")
    families = list(range(9000, 9012))
    results = {}
    for arm, value in (("connected", 1.), ("split", .8)):
        dev = {c: {"objective": {"level": value, "quiet": value, "event": value},
                   "raw7NoiseTwinMse": value, "eventScalarCount": 67584,
                   "quietScalarCount": 11520, "raw7NoiseTwinScalarCount": 7392}
               for c in ("A", "B")}
        records = [{"family": f, "scale": scale, "direction": direction,
                    "integralAbsoluteError": value}
                   for f in families for scale in ("fast", "slow") for direction in (1, -1)]
        by_family = {str(f): {"slowIae": [value, value], **{
            c: {"level": value, "quiet": value, "event": value, "raw7NoiseTwinMse": value}
            for c in ("A", "B")}} for f in families}
        results[arm] = {"dev": dev, "probabilityMean": records,
                        "response": {"coverage": {"pass": True}, "pass": True}, "byFamily": by_family}
    check(x.holdout_comparison(results, families)["pass"], "registered benefit")
    results["split"]["dev"]["A"]["eventScalarCount"] -= 1
    check(not x.holdout_comparison(results, families)["pass"], "missing scalar denominator hidden")
    results["split"]["dev"]["A"]["eventScalarCount"] += 1
    results["split"]["probabilityMean"] = results["split"]["probabilityMean"][:-1]
    check(not x.holdout_comparison(results, families)["pass"], "missing slow record hidden")
    return {"syntheticMetricFixturesOnly": True, "oldOrHoldoutRowsRead": 0}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    x.check_temp_binding()
    output = x.external_path(args.output)
    check(output.parent.is_dir() and not output.exists(), "new external output required")
    work = output.parent / (output.stem + "-artifacts")
    work.mkdir()
    x.write_json(work / "INDEX.json", {"scope": "AFF-FASTSLOW-1-CPU-CHECK",
                 "createdUnixNs": time.time_ns(), "formalTraining": "NOT_RUN",
                 "holdout": "NOT_READ", "retainedOnFailure": True})
    e.configure("cpu", k.SEED)
    cases = (counts_and_initialization, sparse_reference, state_and_forecast,
             innovation_semantics, gradients_and_adam, artifact_roundtrip,
             malformed_and_deadline, selection_and_blind_order, coverage_and_effect)
    results = []
    for case in cases:
        try:
            evidence = case(work)
            results.append({"name": case.__name__, "pass": True, "evidence": evidence})
        except Exception as error:
            results.append({"name": case.__name__, "pass": False, "type": type(error).__name__,
                            "message": str(error)[:1024]})
    report = {"scope": "AFF-FASTSLOW-1-CPU-CHECK", "pass": all(r["pass"] for r in results),
              "cases": results, "formalTraining": "NOT_RUN", "quality": "NOT_EVALUATED",
              "oldTestsRun": 0, "holdoutRowsRead": 0}
    x.write_json(output, report)
    print(x.canonical({"pass": report["pass"], "cases": len(results), "output": str(output)}).decode())
    return 0 if report["pass"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
