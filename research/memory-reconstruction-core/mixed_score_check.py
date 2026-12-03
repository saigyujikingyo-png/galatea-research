"""One bounded author mechanism attempt; no old suite, fit rows, or checkpoint."""
from __future__ import annotations

import argparse
import os
from pathlib import Path
import time
import traceback

PROCESS_STARTED = time.monotonic()

import numpy as np
import reconstruct as base
import joint_conditional as joint
import joint_conditional_check as infra
import joint_marginal_score as mixed
import mixed_score_experiment as experiment

Y = [[0, 0, 0, 0, 0, 0], [1, 3, 1, 1, 7, 1],
     [1, 1, 0, 1, 3, 0], [0, 2, 1, 0, 5, 1]]
KNOWN = [[0, 0, 1, 1, 0, 1], [0, 1, 1, 0, 0, 0],
         [1, 0, 1, 0, 1, 0], [1, 1, 1, 1, 1, 1]]
FD = [(0, 0), (0, 2), (0, 64), (0, 256), (0, 1),
      (1, 511), (1, 224), (1, 480), (1, 0),
      (2, 342), (2, 262), (2, 326), (2, 0), (3, 171), (3, 0), (3, 511)]


def specification():
    return {"targets": Y, "known": KNOWN, "cues": {"zone": "z0", "season": "s0", "beacon": "b3"},
            "fd_coordinates": [list(pair) for pair in FD], "fd_epsilon": 1e-5,
            "score_requests": 43, "fd_losses": 32, "nonnetwork_gradient_evaluations": 8,
            "network_forwards": 4, "network_backwards": 4, "updates": 4,
            "row_exposures": 16, "missing_targets": 40, "seed": 1706,
            "seconds": 120, "ordinary_seconds": 100, "cleanup_seconds": 20}


def handwritten(schema, known=None):
    y = np.asarray(Y, dtype=np.int64)
    known = np.asarray(KNOWN if known is None else known, dtype=bool)
    rows = []
    for truth, mask in zip(y, known):
        values = {v.key: v.categories[int(t)] for v, t in zip(schema.fields, truth)}
        visible = {v.key: bool(k) for v, k in zip(schema.fields, mask)}
        rows.append(base.encode(values, visible, specification()["cues"], schema))
    return np.stack(rows), y, ~known


def numpy_reference(logits, y, missing, schema):
    """Independent probability-domain score and derivative for moderate logits."""
    states = joint.state_table(schema)
    total, marginal = 0., 0.
    gradient = np.zeros_like(logits, dtype=np.float64)
    divisor = int(missing.sum())
    for row in range(len(y)):
        compatible = np.all((states == y[row]) | missing[row], axis=1)
        weights = np.where(compatible, np.exp(logits[row] - np.max(logits[row, compatible])), 0.)
        q = weights/weights.sum()
        index = np.ravel_multi_index(y[row], joint.CARDS)
        total -= np.log(q[index])
        gj = q.copy()
        gj[index] -= 1
        gm = np.zeros(512)
        for j in np.flatnonzero(missing[row]):
            selected = states[:, j] == y[row, j]
            probability = q[selected].sum()
            marginal -= np.log(probability)
            conditional = np.where(selected, q/probability, 0.)
            gm += q-conditional
        gradient[row] = .5*(gj+gm)/divisor
    return (total/divisor, marginal/divisor, .5*(total+marginal)/divisor), gradient


def check_worker(args):
    root = Path(args.evidence_dir).resolve()
    attempt = experiment.read_json(root/"TINY-ATTEMPT.json")
    if attempt["source_pins"] != experiment.source_pins() or attempt["specification"] != specification():
        raise ValueError("author worker source/case mismatch")
    if args.parent_pid != attempt["pid"]:
        raise ValueError("author worker owner differs from its frozen attempt")
    owner = experiment.verify_worker_owner(attempt["pid"], attempt["owner_created"])
    infra.write_json(root/"worker.ownership.json", owner)
    torch = infra.configure_cpu(root)
    counts = {"score_requests": 0, "fd_losses": 0, "nonnetwork_gradient_evaluations": 0}
    checks, model = [], None
    result = {"state": "RUNNING", "worker_pid": os.getpid(), "source_pins": experiment.source_pins(),
              "torch_version": torch.__version__, "numpy_version": np.__version__}
    started = time.monotonic()
    schema = base.synthetic_schema()
    x, y, missing = handwritten(schema)

    def guard():
        if time.monotonic() >= args.deadline:
            raise TimeoutError("author ordinary deadline exhausted")

    def score(logits, *, fd=False, inputs=None):
        guard()
        counts["score_requests"] += 1
        counts["fd_losses"] += int(fd)
        if counts["score_requests"] > 39 or counts["fd_losses"] > 32:
            raise ValueError("nontraining mechanism budget exceeded")
        infra.append_event(root, "score_pending", {"counts": dict(counts)})
        return mixed.score_terms(logits, *(inputs if inputs is not None else (x, y, missing)), schema)

    def gradient(loss, inputs, *, retain_graph=False):
        guard()
        counts["nonnetwork_gradient_evaluations"] += 1
        if counts["nonnetwork_gradient_evaluations"] > 8:
            raise ValueError("analytic gradient budget exceeded")
        return torch.autograd.grad(loss, inputs, retain_graph=retain_graph)[0]

    def close(actual, expected, tolerance):
        if not np.allclose(actual, expected, atol=tolerance, rtol=0):
            raise AssertionError(f"new mixed mechanism error exceeds {tolerance}")

    try:
        if int(missing.sum()) != 10:
            raise AssertionError("handwritten target count changed")
        values = ((np.arange(2048) % 17)-8).reshape(4, 512)/8
        logits = torch.tensor(values, dtype=torch.float64, requires_grad=True)
        terms = score(logits)
        analytic = gradient(terms[2], logits).detach().numpy()
        reference, derivative = numpy_reference(values, y, missing, schema)
        close([float(v.detach()) for v in terms], reference, 1e-10)
        close(analytic, derivative, 1e-10)
        max_fd = 0.
        for row, column in FD:
            pair = []
            for sign in (1, -1):
                trial = values.copy()
                trial[row, column] += sign*1e-5
                pair.append(float(score(torch.tensor(trial, dtype=torch.float64), fd=True)[2]))
            error = abs((pair[0]-pair[1])/(2e-5)-analytic[row, column])
            max_fd = max(max_fd, error)
            if error > 2e-7:
                raise AssertionError("mixed finite-difference gradient mismatch")
        checks.append({"name": "nonuniform_numpy_and_16_central_differences", "max_fd_error": max_fd})

        states = joint.state_table(schema)
        potentials = torch.tensor([((j+1)*(k-(card-1)/2)/8) for j, card in enumerate(joint.CARDS)
                                   for k in range(card)], dtype=torch.float64, requires_grad=True)
        offsets = np.cumsum((0, *joint.CARDS[:-1]))
        indices = torch.tensor(states+offsets, dtype=torch.long)
        factorized = potentials[indices].sum(1)[None, :].expand(4, -1)
        terms = score(factorized)
        derivatives = [gradient(term, potentials, retain_graph=i < 2).detach().numpy()
                       for i, term in enumerate(terms)]
        close([float(v.detach()) for v in terms], [float(terms[0].detach())]*3, 1e-10)
        close(derivatives[0], derivatives[1], 1e-10)
        close(derivatives[0], derivatives[2], 1e-10)
        checks.append({"name": "conditional_independent_value_and_potential_gradient_scale"})

        reference, derivative = numpy_reference(np.zeros((4, 512)), y, missing, schema)
        compatible = np.all((states[None] == y[:, None]) | missing[:, None], axis=2)
        for shift in (0, 2**25, -(2**25)):
            logits = torch.full((4, 512), float(shift), dtype=torch.float32, requires_grad=True)
            terms = score(logits)
            actual = gradient(terms[2], logits).detach().numpy()
            close([float(v.detach()) for v in terms], reference, 2e-6)
            close(actual, derivative, 2e-6)
            if np.any(actual[~compatible]) or np.any(actual[3]):
                raise AssertionError("impossible states or fully observed row has a gradient")
        checks.append({"name": "float32_zero_and_plus_minus_2pow25_shifts"})

        extreme = np.tile(np.where(np.arange(512) % 2, 10000., -10000.), (4, 1))
        logits = torch.tensor(extreme, dtype=torch.float32, requires_grad=True)
        terms = score(logits)
        actual = gradient(terms[2], logits).detach().numpy()
        if not np.isfinite(actual).all() or not all(np.isfinite(float(t.detach())) for t in terms):
            raise AssertionError("finite extreme mixed score/gradient failed")
        if np.any(actual[~compatible]) or np.any(actual[3]):
            raise AssertionError("extreme loss propagated into impossible/observed states")
        checks.append({"name": "finite_extreme_logits"})

        observed = handwritten(schema, np.ones((4, 6), dtype=bool))
        try:
            score(torch.zeros((4, 512), dtype=torch.float64), inputs=observed)
        except ValueError:
            checks.append({"name": "entirely_observed_no_target_rejected"})
        else:
            raise AssertionError("zero-target batch was accepted")

        guard()
        model = joint.JointConditional(schema, 1706)
        initial = joint.model_identity(model)
        def observer(stage, cost):
            guard()
            if stage == "loss_pending":
                counts["score_requests"] += 1
                if counts["score_requests"] > 43:
                    raise ValueError("total tiny score budget exceeded")
            infra.append_event(root, stage, {"counts": dict(counts), "cost": cost})
        mixed.fit_mixed(model, iter([(x, y, missing)]*4), updates=4, batch_size=4,
                        max_seconds=min(120., args.deadline-time.monotonic()), observer=observer)
        wanted = {"forward_calls": 4, "forward_completed_calls": 4, "backward_calls": 4,
                  "backward_completed_calls": 4, "optimizer_attempted_calls": 4,
                  "optimizer_calls": 4, "optimizer_pending": False, "sample_exposures": 16,
                  "missing_target_exposures": 40, "loss_calls": 4, "loss_completed_calls": 4}
        if any(model.cost.get(k) != v for k, v in wanted.items()) or joint.model_identity(model) == initial:
            raise AssertionError("four-update mixed mechanism did not match frozen counters")
        if counts != {"score_requests": 43, "fd_losses": 32, "nonnetwork_gradient_evaluations": 8}:
            raise AssertionError("mechanism call ledger differs from protocol")
        if experiment.source_pins() != attempt["source_pins"]:
            raise ValueError("source changed during author attempt")
        guard()
        checks.append({"name": "four_new_mixed_updates", "initial_model_id": initial, "model_id": model.model_id})
        result["state"] = "PASS_NEW_LOSS_MECHANISM_ONLY"
    except BaseException as error:
        result.update(state="UNKNOWN" if model is not None and model.cost["optimizer_pending"] else "FAILED",
                      error=f"{type(error).__name__}: {error}")
        raise
    finally:
        result.update(counts=counts, checks=checks, elapsed_seconds=time.monotonic()-started,
                      model_cost=dict(model.cost) if model is not None else None,
                      formal="NOT_RUN", old_checkpoint_model_loads=0, old_fit_stream_exposures=0)
        infra.write_json(root/"tiny-worker-result.json", result)


def run(args):
    import psutil
    root = experiment.external_root(args.evidence_dir)
    infra.write_json(root/"TINY-ATTEMPT.json", {"state": "CONSUMED_NO_AUTOMATIC_RETRY", "pid": os.getpid(),
                     "owner_created": psutil.Process(os.getpid()).create_time(),
                     "source_pins": experiment.source_pins(), "specification": specification()})
    result = {"state": "INCOMPLETE"}
    try:
        receipt = experiment.launch(__file__, ["worker", "--evidence-dir", str(root),
                                    "--parent-pid", str(os.getpid()), "--deadline", str(PROCESS_STARTED+100)],
                                    root, PROCESS_STARTED+100, PROCESS_STARTED+120)
        result["supervisor"] = receipt
        if receipt["state"] != "PASS":
            result["state"] = receipt["state"]
            raise RuntimeError("tiny consumed attempt failed or has UNKNOWN settlement")
        worker_result = experiment.read_json(root/"tiny-worker-result.json")
        if worker_result["state"] != "PASS_NEW_LOSS_MECHANISM_ONLY":
            raise RuntimeError("tiny worker did not pass")
        result.update(state=worker_result["state"], counts=worker_result["counts"],
                      model_cost=worker_result["model_cost"], source_pins=experiment.source_pins())
    except BaseException as error:
        result["error"] = f"{type(error).__name__}: {error}"
        raise
    finally:
        result["elapsed_seconds"] = time.monotonic()-PROCESS_STARTED
        if result["elapsed_seconds"] > 120:
            result["state"] = "INCOMPLETE_TOTAL_ENVELOPE_EXCEEDED"
        infra.write_json(root/"TINY-RESULT.json", result)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    for name in ("run", "worker"):
        command = commands.add_parser(name)
        command.add_argument("--evidence-dir", required=True)
        if name == "worker":
            command.add_argument("--parent-pid", type=int, required=True)
            command.add_argument("--deadline", type=float, required=True)
    args = parser.parse_args()
    {"run": run, "worker": check_worker}[args.command](args)


if __name__ == "__main__":
    try:
        main()
    except BaseException:
        traceback.print_exc()
        raise
