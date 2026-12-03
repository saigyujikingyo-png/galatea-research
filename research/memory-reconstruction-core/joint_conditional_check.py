"""Explicit bounded author micro, fixed-checkpoint CPU worker, and formal entry."""
from __future__ import annotations

import argparse
import hashlib
import io
import json
import os
from pathlib import Path
import subprocess
import sys
import time
import traceback
import unittest

import numpy as np
import reconstruct as base
import joint_conditional as joint

ROOT_BYTES = 2 * 1024**3


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def write_json(path, value):
    data = json.dumps(value, ensure_ascii=False, allow_nan=False, sort_keys=True,
                      separators=(",", ":")).encode()
    with Path(path).open("xb") as handle:
        handle.write(data)
    return hashlib.sha256(data).hexdigest()


def pins():
    directory = Path(__file__).resolve().parent
    return {name: sha(directory/name) for name in
            ("joint_conditional.py", "joint_conditional_check.py", "test_joint_conditional.py",
             "JOINT-CONDITIONAL-PROTOCOL.md", "reconstruct.py")}


def environment(root):
    root = Path(root).resolve()
    if not (root/"INDEX.md").is_file() or not (root/"tmp").is_dir():
        raise ValueError("create an independent evidence INDEX and tmp before execution")
    env = os.environ.copy()
    env.update(TEMP=str(root/"tmp"), TMP=str(root/"tmp"), TMPDIR=str(root/"tmp"),
               PYTHONDONTWRITEBYTECODE="1", CUDA_VISIBLE_DEVICES="",
               OMP_NUM_THREADS="2", MKL_NUM_THREADS="2", OPENBLAS_NUM_THREADS="2",
               NUMEXPR_NUM_THREADS="2", VECLIB_MAXIMUM_THREADS="2")
    return env


def configure_cpu(root):
    expected = environment(root)
    for key in ("TEMP", "TMP", "TMPDIR"):
        if Path(os.environ.get(key, "")).resolve() != Path(expected[key]).resolve():
            raise ValueError("child temporary root differs from admitted evidence root")
    torch = base._torch()
    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    return torch


def append_event(root, event, data):
    with (Path(root)/"progress.jsonl").open("a", encoding="utf-8") as handle:
        handle.write(json.dumps({"event": event, "monotonic": time.monotonic(),
                                 "pid": os.getpid(), **data}, allow_nan=False, sort_keys=True)+"\n")
        handle.flush()
        os.fsync(handle.fileno())


def stop_owned(process, observed):
    """Terminate only this Popen's still-owned process tree; report settlement."""
    import psutil
    owned = dict(observed)
    try:
        parent = psutil.Process(process.pid)
        for member in [parent, *parent.children(recursive=True)]:
            owned.setdefault(member.pid, member)
    except psutil.NoSuchProcess:
        pass
    owned = [member for member in owned.values() if member.is_running()]
    for child in owned:
        try:
            child.terminate()
        except psutil.NoSuchProcess:
            pass
    _, alive = psutil.wait_procs(owned, timeout=3)
    for child in alive:
        try:
            child.kill()
        except psutil.NoSuchProcess:
            pass
    _, alive = psutil.wait_procs(alive, timeout=3)
    try:
        process.wait(timeout=2)
    except subprocess.TimeoutExpired:
        return False
    return not alive


def child(args, root, stem, deadline):
    """Launch without a visible window; monitor owned RSS and an absolute deadline."""
    import psutil
    root = Path(root)
    env = environment(root)
    started = time.monotonic()
    if deadline <= started:
        raise TimeoutError("no remaining child budget")
    with (root/f"{stem}.stdout.log").open("xb") as out, (root/f"{stem}.stderr.log").open("xb") as err:
        process = subprocess.Popen([sys.executable, "-B", str(Path(__file__).resolve()), *args],
                                   stdout=out, stderr=err, env=env,
                                   creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
        peak, failure, settled = 0, None, False
        owned_processes = {}
        try:
            while process.poll() is None:
                try:
                    owner = psutil.Process(process.pid)
                    tree = [owner, *owner.children(recursive=True)]
                    rss = 0
                    for member in tree:
                        try:
                            rss += member.memory_info().rss
                            owned_processes.setdefault(member.pid, member)
                        except psutil.NoSuchProcess:
                            pass
                    peak = max(peak, rss)
                except psutil.NoSuchProcess:
                    pass
                if peak > ROOT_BYTES:
                    failure = "RSS_BUDGET_EXCEEDED"
                    break
                if time.monotonic() >= deadline:
                    failure = "DEADLINE_EXCEEDED"
                    break
                time.sleep(.05)
            if failure is not None:
                settled = stop_owned(process, owned_processes)
            else:
                process.wait(timeout=1)
                _, alive = psutil.wait_procs(list(owned_processes.values()), timeout=2)
                if alive:
                    failure = "OWNED_DESCENDANTS_REMAINED_AFTER_LAUNCHER_EXIT"
                    settled = stop_owned(process, owned_processes)
                else:
                    settled = True
        except BaseException:
            settled = stop_owned(process, owned_processes)
            raise
        result = {"launcher_pid": process.pid, "observed_tree_pids": sorted(owned_processes),
                  "returncode": process.returncode, "peak_tree_rss_bytes": peak,
                  "elapsed_seconds": time.monotonic()-started,
                  "failure": failure, "settled": settled}
        write_json(root/f"{stem}.supervisor.json", result)
        if not settled:
            raise RuntimeError("UNKNOWN owned-process settlement; do not dispatch later work")
        if failure or process.returncode:
            raise RuntimeError(f"child failed: {result}")
        return result


def prediction_payload(model, x):
    prediction = model.predict_batch(x)
    logp = prediction.joint_log_probabilities
    return {"format": "if14-raw-joint-prediction/v1", "model_id": model.model_id,
            "state_order_sha256": prediction.state_order_sha256, "temperature": 1,
            "semantics": "CONDITIONAL_INFERENCE_NOT_FACT",
            "probabilities": prediction.probabilities.tolist(),
            "supported": prediction.supported.tolist(),
            "joint_log_probabilities": [[float(v) if np.isfinite(v) else None for v in row] for row in logp],
            "null_log_probability_semantics": "NEGATIVE_INFINITY_STRUCTURAL_ZERO",
            "log_normalizers": prediction.log_normalizers.tolist()}


def requests():
    schema = base.synthetic_schema()
    values = {"shape": "round", "tone": "t0", "region": "r0", "phase": "p0",
              "inscription": "i2", "badge": "ordinary"}
    cues = {"switch_a": "off", "switch_b": "off", "zone": "z0", "season": "s0", "beacon": "b1"}
    masks = [{v.key: v.key in fields for v in schema.fields} for fields in
             (("region", "phase", "badge"), ("shape", "region", "phase", "badge"),
              (), tuple(values))]
    return np.stack([base.encode(values, mask, cues, schema) for mask in masks])


def cold_worker(args):
    started = time.monotonic()
    root = Path(args.evidence_dir).resolve()
    torch = configure_cpu(root)
    if sha(args.request) != args.request_sha:
        raise ValueError("request SHA mismatch")
    with np.load(args.request, allow_pickle=False) as data:
        if set(data.files) != {"x"}:
            raise ValueError("cold request must contain visible x only")
        x = data["x"]
    model = joint.load_checkpoint(args.checkpoint, args.checkpoint_sha)
    before = joint.model_identity(model)
    output_sha = write_json(root/"cold-output.json", prediction_payload(model, x))
    if joint.model_identity(model) != before or model.cost["optimizer_calls"] != 0:
        raise AssertionError("cold inference mutated weights or updated an optimizer")
    write_json(root/"cold-process.json", {"state": "COLD_INFERENCE_COMPLETE_NOT_SOURCE_AUTHENTICATION",
               "worker_pid": os.getpid(), "parent_pid": os.getppid(), "optimizer_calls": 0,
               "model_id": model.model_id, "checkpoint_sha256": args.checkpoint_sha,
               "request_sha256": args.request_sha, "output_sha256": output_sha,
               "source_pins": pins(), "cost": model.cost, "torch_version": torch.__version__,
               "elapsed_seconds": time.monotonic()-started})


def gradient_checks(model, fixture, root, deadline):
    torch = base._torch()
    x, y, missing = fixture
    # Vary the denominator per row, so a per-row mean cannot masquerade as the
    # required batch total-missing normalization.
    x, missing = x.copy(), missing.copy()
    for row, field in ((1, 0), (2, 1)):
        sl, present = list(base._layout(model.schema))[field]
        x[row, sl.start+y[row, field]] = 1
        x[row, present] = 1
        missing[row, field] = False
    counters = {"finite_difference_loss_evaluations": 0, "finite_difference_completed_losses": 0,
                "diagnostic_backward_calls": 0,
                "diagnostic_network_forward_calls": 0, "diagnostic_network_sample_forwards": 0}

    def loss(tensor, network=False):
        if time.monotonic() >= deadline:
            raise TimeoutError("gradient deadline exhausted")
        counters["finite_difference_loss_evaluations"] += 1
        if counters["finite_difference_loss_evaluations"] > 32:
            raise RuntimeError("finite-difference budget exhausted")
        append_event(root, "finite_difference_loss_pending", dict(counters))
        if network:
            counters["diagnostic_network_forward_calls"] += 1
            counters["diagnostic_network_sample_forwards"] += len(x)
            tensor = model.network(tensor)
        result = float(joint.joint_nll(tensor, x, y, missing, model.schema).detach())
        counters["finite_difference_completed_losses"] += 1
        append_event(root, "finite_difference_loss_completed", dict(counters))
        return result

    logits = torch.tensor(np.random.default_rng(910).normal(size=(4, 512)), dtype=torch.float64,
                          requires_grad=True)
    analytic_loss = joint.joint_nll(logits, x, y, missing, model.schema)
    analytic_loss.backward()
    counters["diagnostic_backward_calls"] += 1
    _, observed, known, _ = joint.visible_arrays(x, model.schema)
    distribution = joint.condition_logits(logits.detach().numpy(), observed, known, model.schema)
    expected = np.exp(distribution.joint_log_probabilities)
    expected[np.arange(4), np.ravel_multi_index(y.T, joint.CARDS)] -= 1
    expected /= int(missing.sum())
    np.testing.assert_allclose(logits.grad.numpy(), expected, atol=2e-15, rtol=1e-12)
    errors = []
    for row, state in ((0, 0), (0, 2), (0, 64), (0, 320), (1, 322), (2, 1), (2, 256), (3, 4)):
        plus, minus = logits.detach().clone(), logits.detach().clone()
        plus[row, state] += 1e-5
        minus[row, state] -= 1e-5
        numerical = (loss(plus)-loss(minus))/(2e-5)
        analytic = float(logits.grad[row, state])
        errors.append(abs(numerical-analytic))
        np.testing.assert_allclose(numerical, analytic, atol=1e-9, rtol=1e-6)

    before = joint.model_identity(model)
    cues = torch.tensor(x[:, 26:].copy(), dtype=torch.float32)
    model.network.zero_grad(set_to_none=True)
    network_loss = joint.joint_nll(model.network(cues), x, y, missing, model.schema)
    counters["diagnostic_network_forward_calls"] += 1
    counters["diagnostic_network_sample_forwards"] += len(x)
    network_loss.backward()
    counters["diagnostic_backward_calls"] += 1
    network_errors = []
    parameters = dict(model.network.named_parameters())
    for name in ("0.weight", "0.bias", "2.weight", "4.weight"):
        parameter = parameters[name]
        index = int(parameter.grad.abs().argmax())
        analytic = float(parameter.grad.reshape(-1)[index])
        original = parameter.detach().reshape(-1)[index].clone()
        try:
            with torch.no_grad():
                parameter.reshape(-1)[index] = original+.002
            plus = loss(cues, True)
            with torch.no_grad():
                parameter.reshape(-1)[index] = original-.002
            minus = loss(cues, True)
        finally:
            with torch.no_grad():
                parameter.reshape(-1)[index] = original
        numerical = (plus-minus)/.004
        network_errors.append({"parameter": name, "index": index, "analytic": analytic,
                               "finite_difference": numerical, "absolute_error": abs(analytic-numerical)})
        np.testing.assert_allclose(numerical, analytic, rtol=.06, atol=2e-4)
    if joint.model_identity(model) != before:
        raise AssertionError("finite differences failed to restore exact initial weights")
    model.network.zero_grad(set_to_none=True)
    report = {**counters, "logit_max_absolute_error": max(errors), "network_checks": network_errors,
              "initial_weights_restored": True}
    write_json(root/"gradient-result.json", report)
    return report


def micro_worker(args):
    started = time.monotonic()
    root = Path(args.evidence_dir).resolve()
    torch = configure_cpu(root)
    import test_joint_conditional as checks
    attempt = json.loads((root/"ATTEMPT.json").read_text())
    if attempt.get("state") != "CONSUMED_NO_AUTOMATIC_RETRY" or attempt.get("source_pins") != pins():
        raise ValueError("micro worker must belong to the frozen consumed parent attempt")
    def forbidden(*unused, **kwargs):
        raise AssertionError("author micro cannot read original examples/train old arms/checkpoints")
    base.make_examples = base.training_stream = base.load_artifact = base.train_torch = forbidden
    model = None
    result = {"state": "RUNNING", "worker_pid": os.getpid(), "parent_pid": os.getppid(),
              "source_pins": pins(), "torch_version": torch.__version__, "numpy_version": np.__version__,
              "data_scope": "HANDCRAFTED_ARRAYS_NO_ORIGINAL_FIT_OR_CHECKPOINT"}
    try:
        text_stream = io.StringIO()
        suite = unittest.defaultTestLoader.loadTestsFromTestCase(checks.JointMechanisms)
        outcome = unittest.TextTestRunner(stream=text_stream, verbosity=2).run(suite)
        with (root/"mechanism-tests.log").open("x", encoding="utf-8") as handle:
            handle.write(text_stream.getvalue())
        result["pure_tests"] = {"run": outcome.testsRun, "failures": len(outcome.failures),
                                "errors": len(outcome.errors)}
        if not outcome.wasSuccessful():
            raise AssertionError("pure mechanism tests failed")
        torch.set_default_dtype(torch.float64)
        model = joint.JointConditional(base.synthetic_schema(), 61106)
        if any(parameter.dtype != torch.float32 for parameter in model.network.parameters()):
            raise AssertionError("global default dtype changed the frozen float32 architecture")
        initial_id = joint.model_identity(model)
        result["gradients"] = gradient_checks(model, checks.synthetic_batch(), root, args.deadline)
        def observer(stage, cost):
            append_event(root, stage, {"cost": cost})
            if time.monotonic() >= args.deadline:
                raise TimeoutError("author micro absolute deadline exhausted")
        joint.fit_batches(model, (checks.synthetic_batch(step) for step in range(4)), updates=4, batch_size=4,
                          max_seconds=min(120., args.deadline-time.monotonic()), observer=observer)
        if model.model_id == initial_id or model.cost["optimizer_calls"] != 4:
            raise AssertionError("four actual optimizer updates did not change state")
        result["initial_model_id"] = initial_id
        result["trained_model_id"] = model.model_id
        x = requests()
        count = model.cost["forward_calls"]
        zero = model.predict_batch(x[2:3])
        if model.cost["forward_calls"] != count or zero.supported.any():
            raise AssertionError("zero observations must skip the network")
        before = joint.model_identity(model)
        warm_sha = write_json(root/"warm-output.json", prediction_payload(model, x))
        if joint.model_identity(model) != before:
            raise AssertionError("inference changed weights")
        artifact = joint.save_checkpoint(root/"micro-checkpoint.npz", model)
        same_process = joint.load_checkpoint(artifact["path"], artifact["sha256"])
        if same_process.model_id != model.model_id or same_process.cost["optimizer_calls"] != 0:
            raise AssertionError("same-process import failed identity/zero-update check")
        try:
            joint.load_checkpoint(artifact["path"], "0"*64)
        except ValueError:
            pass
        else:
            raise AssertionError("mismatched checkpoint SHA was accepted")
        request_path = root/"visible-requests.npz"
        with request_path.open("xb") as handle:
            np.savez(handle, x=x)
        cold = child(["cold-worker", "--evidence-dir", str(root), "--checkpoint", artifact["path"],
                      "--checkpoint-sha", artifact["sha256"], "--request", str(request_path),
                      "--request-sha", sha(request_path)], root, "cold", args.deadline)
        cold_receipt = json.loads((root/"cold-process.json").read_text())
        if cold_receipt["worker_pid"] == os.getpid() or cold_receipt["optimizer_calls"] != 0:
            raise AssertionError("cold process identity/update contract failed")
        if sha(root/"cold-output.json") != warm_sha:
            raise AssertionError("fresh CPU cold payload differs from warm payload")
        result.update(state="MICRO_MECHANISMS_PASS_NOT_QUALITY_ACCEPTANCE", checkpoint=artifact,
                      warm_output_sha256=warm_sha, cold_output_sha256=sha(root/"cold-output.json"),
                      cold_supervisor=cold, cold_worker_pid=cold_receipt["worker_pid"],
                      formal_training="NOT_RUN", quality="NOT_EVALUATED")
    except BaseException as error:
        result.update(state="FAILED", error_type=type(error).__name__, error=str(error))
        raise
    finally:
        if model is not None:
            result["cost"] = dict(model.cost)
        result["elapsed_seconds"] = time.monotonic()-started
        write_json(root/"worker-result.json", result)


def micro(args):
    started = time.monotonic()
    root = Path(args.evidence_dir).resolve()
    environment(root)
    write_json(root/"ATTEMPT.json", {"state": "CONSUMED_NO_AUTOMATIC_RETRY", "pid": os.getpid(),
               "source_pins": pins(), "budget": {"seconds": 120, "optimizer_calls": 4,
               "finite_difference_loss_evaluations": 32, "cpu_threads": 2, "rss_bytes": ROOT_BYTES}})
    result = {"state": "UNKNOWN", "source_pins": pins(), "parent_pid": os.getpid()}
    try:
        result["supervisor"] = child(["micro-worker", "--evidence-dir", str(root), "--deadline",
                                      str(started+100)], root, "micro", started+100)
        worker = json.loads((root/"worker-result.json").read_text())
        if worker["state"] != "MICRO_MECHANISMS_PASS_NOT_QUALITY_ACCEPTANCE":
            raise AssertionError("worker did not report completed scoped mechanisms")
        result.update(state="MICRO_PASS_NOT_FORMAL_OR_QUALITY", worker=worker)
    except BaseException as error:
        result.update(state="FAILED_OR_UNKNOWN_SEE_PRESERVED_WORKER_AND_PROGRESS", error=str(error))
        raise
    finally:
        result["elapsed_seconds"] = time.monotonic()-started
        write_json(root/"ROOT-RESULT.json", result)


def formal_worker(args):
    """Implemented future entry, never called by the author micro."""
    root = Path(args.evidence_dir).resolve()
    configure_cpu(root)
    schema = base.synthetic_schema()
    examples = [ex for ex in base.make_examples() if ex.split == "train"]
    def observer(stage, cost):
        append_event(root, stage, {"cost": cost})
        if time.monotonic() >= args.deadline:
            raise TimeoutError("formal absolute deadline exhausted")
    model = joint.train_joint(examples, schema, args.seed, observer=observer)
    artifact = joint.save_checkpoint(root/"formal-checkpoint.npz", model)
    write_json(root/"formal-result.json", {"state": "TRAINING_COMPLETE_NOT_QUALITY_ACCEPTANCE",
               "checkpoint": artifact, "cost": model.cost, "source_pins": pins(),
               "worker_pid": os.getpid(), "parent_pid": os.getppid(), "seed": args.seed})


def formal(args):
    started = time.monotonic()
    root = Path(args.evidence_dir).resolve()
    environment(root)
    write_json(root/"ATTEMPT.json", {"state": "CONSUMED_FORMAL_TRAINING", "seed": args.seed,
               "source_pins": pins(), "updates": 1000, "exposures": 64000})
    return child(["formal-worker", "--evidence-dir", str(root), "--seed", str(args.seed),
                  "--deadline", str(started+195)], root, "formal", started+195)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_subparsers(dest="mode", required=True)
    for name in ("micro", "micro-worker", "cold-worker", "formal-train", "formal-worker"):
        sub = modes.add_parser(name)
        sub.add_argument("--evidence-dir", required=True)
        if name in ("micro-worker", "formal-worker"):
            sub.add_argument("--deadline", type=float, required=True)
        if name.startswith("formal"):
            sub.add_argument("--seed", type=int, choices=joint.FORMAL_SEEDS, required=True)
        if name == "cold-worker":
            for flag in ("checkpoint", "checkpoint-sha", "request", "request-sha"):
                sub.add_argument(f"--{flag}", required=True)
    args = parser.parse_args()
    {"micro": micro, "micro-worker": micro_worker, "cold-worker": cold_worker,
     "formal-train": formal, "formal-worker": formal_worker}[args.mode](args)


if __name__ == "__main__":
    try:
        main()
    except BaseException:
        traceback.print_exc()
        raise
