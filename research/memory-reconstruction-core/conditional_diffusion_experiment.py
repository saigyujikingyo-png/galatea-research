"""Bounded CPU runner. Formal runs are explicitly scheduled by the project owner.

All outputs are exclusive new files. No downloads, installs, GPU, old-run resume,
source authentication, or implicit training on import.
"""
from __future__ import annotations

import argparse
from dataclasses import asdict, replace
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time
import traceback

# Before numpy/torch imports, including in a fresh per-arm child.
for _name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_name] = "2"
sys.dont_write_bytecode = True

import numpy as np
import reconstruct as base
import conditional_diffusion as core

ARMS = ("nearest", "mlp", "hopfield", "diffusion")
BUDGET = dict(arm_seconds=225., training_seconds=120., seed_seconds=1000.,
              finalization_seconds=100., rss_bytes=2*1024**3, cpu_threads=2,
              state_bytes=4_000_000, updates=1000, batch_size=64, reservoir=4096)
CLEANUP_RESERVE_SECONDS = 30.


def write_json(path, value):
    with Path(path).open("x", encoding="utf-8", newline="\n") as handle:
        json.dump(value, handle, ensure_ascii=False, sort_keys=True, indent=2, allow_nan=False)
        handle.write("\n")


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def source_pins():
    here = Path(__file__).resolve().parent
    return {name: sha(here/name) for name in ("reconstruct.py", "conditional_diffusion.py",
            "conditional_diffusion_experiment.py", "test_conditional_diffusion.py", "DIFFUSION-PROTOCOL.md")}


def prepared(directory):
    directory = Path(directory).resolve(strict=True)
    if not directory.is_dir() or not (directory/"INDEX.md").is_file():
        raise ValueError("prepare a new external directory and INDEX.md first")
    for name in ("TEMP", "TMP", "TMPDIR"):
        value = os.environ.get(name)
        if not value or not Path(value).resolve().is_relative_to(directory):
            raise ValueError("TEMP/TMP/TMPDIR must all be bound within the prepared directory")
    return directory


def peak_rss():
    if os.name == "nt":
        import ctypes
        from ctypes import wintypes
        class Counters(ctypes.Structure):
            _fields_ = [("cb", wintypes.DWORD), ("PageFaultCount", wintypes.DWORD)] + [
                (n, ctypes.c_size_t) for n in ("PeakWorkingSetSize", "WorkingSetSize", "QuotaPeakPagedPoolUsage",
                "QuotaPagedPoolUsage", "QuotaPeakNonPagedPoolUsage", "QuotaNonPagedPoolUsage",
                "PagefileUsage", "PeakPagefileUsage")]
        kernel = ctypes.WinDLL("kernel32", use_last_error=True)
        psapi = ctypes.WinDLL("psapi", use_last_error=True)
        kernel.GetCurrentProcess.restype = wintypes.HANDLE
        psapi.GetProcessMemoryInfo.argtypes = [wintypes.HANDLE, ctypes.c_void_p, wintypes.DWORD]
        counters = Counters()
        counters.cb = ctypes.sizeof(counters)
        if not psapi.GetProcessMemoryInfo(kernel.GetCurrentProcess(), ctypes.byref(counters), counters.cb):
            raise OSError(ctypes.get_last_error(), "GetProcessMemoryInfo failed")
        return int(counters.PeakWorkingSetSize)
    import resource
    usage = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return int(usage if sys.platform == "darwin" else usage*1024)


class OwnedProcessStopUnknown(RuntimeError):
    pass


def stop_owned_child(child, deadline):
    """Settle only this launched process tree, including Windows venv redirectors."""
    if child.poll() is not None:
        return
    try:
        left = deadline-time.perf_counter()
        if left <= 0:
            raise OwnedProcessStopUnknown("OWNED_PROCESS_TREE_STOP_UNKNOWN")
        if os.name == "nt":
            completed = subprocess.run(["taskkill", "/PID", str(child.pid), "/T", "/F"],
                                       capture_output=True, text=True, timeout=min(15., left))
            if completed.returncode != 0 and child.poll() is None:
                raise OwnedProcessStopUnknown("OWNED_PROCESS_TREE_STOP_UNKNOWN")
        else:
            child.kill()
        left = deadline-time.perf_counter()
        if left <= 0:
            raise OwnedProcessStopUnknown("OWNED_PROCESS_TREE_STOP_UNKNOWN")
        child.wait(timeout=left)
    except (subprocess.TimeoutExpired, OSError) as exc:
        raise OwnedProcessStopUnknown("OWNED_PROCESS_TREE_STOP_UNKNOWN") from exc


class Guard:
    def __init__(self, directory):
        self.started = time.perf_counter()
        self.training_started = None
        self.directory = directory
        self.cost = dict(training_steps=0, sample_exposures=0)
        self.peak = 0
        self.sequence = 0
        self.phase = "initialization"
        self.pending = None

    def __call__(self, phase, cost=None):
        self.phase = phase
        if cost is not None:
            self.cost = dict(cost)
        now = time.perf_counter()
        if phase == "training" and self.training_started is None:
            self.training_started = now
        self.peak = max(self.peak, peak_rss())
        if self.peak > BUDGET["rss_bytes"]:
            raise RuntimeError("RSS_BUDGET_EXCEEDED")
        if now-self.started > BUDGET["arm_seconds"]:
            raise TimeoutError("ARM_TIME_BUDGET_EXCEEDED")
        if phase == "training" and now-self.training_started > BUDGET["training_seconds"]:
            raise TimeoutError("TRAINING_TIME_BUDGET_EXCEEDED")
        self.sequence += 1
        with (self.directory/"progress.jsonl").open("a", encoding="utf-8", newline="\n") as handle:
            handle.write(json.dumps(dict(seq=self.sequence, worker_pid=os.getpid(), phase=phase,
                elapsed=now-self.started, peak_rss=self.peak, cost=self.cost, pending=self.pending),
                allow_nan=False, sort_keys=True)+"\n")


def fit_reservoir(examples, schema, seed, guard):
    xs = np.empty((4096, schema.input_width), dtype=np.float32)
    ys = np.empty((4096, len(schema.fields)), dtype=np.int64)
    rng, seen, batches = np.random.default_rng(seed+100003), 0, 0
    digest = hashlib.sha256()
    started = time.perf_counter()
    for x, y, mask in base.training_stream(examples, schema, seed):
        guard("training", dict(training_steps=0, sample_exposures=seen, stream_batches=batches))
        for array in (x, y, mask):
            digest.update(array.tobytes())
        for xi, yi in zip(x, y):
            index = seen if seen < 4096 else int(rng.integers(seen+1))
            if index < 4096:
                xs[index], ys[index] = xi, yi
            seen += 1
        batches += 1
    cost = dict(training_steps=0, sample_exposures=seen, stream_batches=batches,
                training_seconds=time.perf_counter()-started, stream_sha256=digest.hexdigest())
    guard("training", cost)
    return xs, ys, cost


def count_dense_forwards(model):
    """Count actual returned module forwards, including training and evaluation."""
    model.cost.update(forward_calls=0, forward_sample_calls=0)
    def counted(module, inputs, output):
        model.cost["forward_calls"] += 1
        model.cost["forward_sample_calls"] += len(inputs[0])
    return model.network.register_forward_hook(counted)


def train_mlp(examples, schema, seed, guard):
    torch = base._torch()
    model = base.TorchPredictor(schema, "mlp", seed, "cpu")
    count_dense_forwards(model)
    optimizer = torch.optim.AdamW(model.network.parameters(), lr=base.FROZEN_RECIPE.learning_rate,
                                 weight_decay=base.FROZEN_RECIPE.weight_decay)
    started = time.perf_counter()
    digest = hashlib.sha256()
    for x, y, missing in base.training_stream(examples, schema, seed):
        guard("training", model.cost)
        for array in (x, y, missing):
            digest.update(array.tobytes())
        guard.pending = dict(optimizer_step=model.cost["training_steps"]+1, sample_exposures=len(x))
        guard("training", model.cost)
        optimizer.zero_grad(set_to_none=True)
        logits = model.network(torch.from_numpy(x))
        targets, mask = torch.from_numpy(y), torch.from_numpy(missing)
        terms = torch.stack([torch.nn.functional.cross_entropy(logits[:, sl], targets[:, j], reduction="none")
                             for j, sl in enumerate(base._heads(schema))], 1)
        loss = (terms*mask).sum()/mask.sum()
        if not bool(torch.isfinite(loss)):
            raise ValueError("nonfinite MLP loss")
        loss.backward()
        optimizer.step()
        model.cost["training_steps"] += 1
        model.cost["sample_exposures"] += len(x)
        guard.pending = None
    model.cost.update(training_seconds=time.perf_counter()-started, stream_sha256=digest.hexdigest(),
                      final_masked_ce=float(loss.detach()), backward_calls=model.cost["training_steps"],
                      forward_macs_per_sample=schema.input_width*384+384*384+384*schema.output_width,
                      inference_forward_sample_calls_per_query=1, inference_steps=1)
    model.trained, model.model_id = True, base._model_id(model)
    guard("training", model.cost)
    return model


def fit_arm(kind, examples, schema, seed, guard):
    if kind == "diffusion":
        return core.train_diffusion(examples, schema, seed, guard=guard)
    if kind == "mlp":
        return train_mlp(examples, schema, seed, guard)
    x, y, cost = fit_reservoir(examples, schema, seed, guard)
    model = (base.NearestExemplar(schema).fit_arrays(x, y) if kind == "nearest"
             else core.HopfieldPredictor(schema, x, y))
    model.cost.update(cost)
    if kind == "nearest":
        original_predict = model.predict_batch
        model.cost.update(retrieval_queries=0, eligibility_rows_scanned=0, neural_forward_calls=0)
        flags = [flag for _, flag in list(base._layout(schema))[:len(schema.fields)]]
        def counted_nearest(x):
            result = original_predict(x)
            active = int(np.count_nonzero(x[:, flags].any(1)))
            model.cost["retrieval_queries"] += active
            model.cost["eligibility_rows_scanned"] += active*len(model.x)
            return result
        model.predict_batch = counted_nearest
    return model


def arm(directory, kind, seed):
    directory = Path(directory)
    guard = Guard(directory)
    result = dict(kind=kind, seed=seed, state="RUNNING", worker_pid=os.getpid(), budget=BUDGET,
                  source_pins=source_pins(), updates_completed=0)
    write_json(directory/"worker-ready.json", dict(worker_pid=os.getpid(), parent_pid=os.getppid()))
    try:
        plan = json.loads((directory.parent/"plan.json").read_text(encoding="utf-8"))
        if (plan["seed"] != seed or kind not in plan["arms"] or plan["budget"] != BUDGET
                or plan["source_pins"] != result["source_pins"]):
            raise ValueError("frozen parent plan/source mismatch")
        torch = base._torch()
        torch.set_num_threads(2)
        torch.set_num_interop_threads(1)
        result["environment"] = dict(python=sys.version, torch=str(torch.__version__), numpy=np.__version__,
                                     device="cpu", torch_threads=torch.get_num_threads())
        schema, examples = base.synthetic_schema(), base.make_examples()
        train = [e for e in examples if e.split == "train"]
        rare = base.freeze_rare(train, schema)
        dev = base.make_cases(examples, schema, "dev")
        validation = base.make_cases(examples, schema, "validation")
        guard("prepared")
        model = fit_arm(kind, train, schema, seed, guard)
        result["updates_completed"] = model.cost["training_steps"]
        expected_steps = 1000 if kind in ("mlp", "diffusion") else 0
        if model.cost["training_steps"] != expected_steps or model.cost["sample_exposures"] != 64000:
            raise RuntimeError("INCOMPLETE_EXPOSURE_COMPARISON")
        guard("calibration", model.cost)
        profile, candidates = base.calibrate(model, dev, schema)
        write_json(directory/"calibration.json", dict(profile=asdict(profile), candidates=candidates))
        guard("save", model.cost)
        artifact_path = directory/("checkpoint.pt" if kind == "mlp" else "checkpoint.npz")
        save = core.save_artifact if kind in ("diffusion", "hopfield") else base.save_artifact
        artifact = save(artifact_path, model, profile)
        result["artifact"] = dict(filename=artifact_path.name, **artifact)
        guard("evaluation", model.cost)
        report = base.evaluate(model, validation, schema, profile, rare, measure_cpu_latency=True)
        write_json(directory/"validation.json", report)
        guard("evaluation-complete", model.cost)
        # A separately launched cold process is scheduled by the parent; never
        # impersonate fresh-process acceptance with a same-process reload.
        request = request_for_case(next(c for c in validation if c.language == "en"
                                       and any(c.observed_mask.values())), model, profile)
        if kind in ("diffusion", "hopfield"):
            probe = core.reconstruct_request(request, model, profile)
        else:
            probe = base.reconstruct(request["observed_values"], request["observed_mask"], request["cue_values"],
                                     schema, model, request["evidence_refs"], profile=profile)
        write_json(directory/"cold-request.json", request)
        write_json(directory/"warm-probe.json", probe)
        result.update(state="DEVELOPER_COMPLETE", cost=model.cost, profile=asdict(profile),
                      elapsed_seconds=time.perf_counter()-guard.started, peak_rss_bytes=guard.peak,
                      prediction_digest=report["prediction_digest"], cold_reload="NOT_RUN",
                      quality="COMPARISON_REQUIRED_NOT_FORMAL_ACCEPTANCE")
        if kind in ("mlp", "diffusion"):
            model.cost["actual_dense_forward_macs"] = model.cost["forward_sample_calls"]*model.cost["forward_macs_per_sample"]
            model.cost["forward_count_scope"] = "TRAINING_CALIBRATION_VALIDATION_LATENCY_WARM_PROBE_EXCLUDES_COLD"
        guard("finished", model.cost)
        if source_pins() != result["source_pins"]:
            raise ValueError("source changed during arm")
        write_json(directory/"result.json", result)
        return 0
    except Exception as exc:
        result.update(state="FAILED", failure_type=type(exc).__name__, failure=str(exc),
                      cost=guard.cost, pending=guard.pending,
                      updates_completed=guard.cost.get("training_steps", 0),
                      elapsed_seconds=time.perf_counter()-guard.started, peak_rss_bytes=guard.peak,
                      training_completion="FAILED_OR_UNKNOWN_SEE_PROGRESS_NOT_REPLAYABLE")
        write_json(directory/"failure.json", result)
        traceback.print_exc()
        return 1


def request_for_case(case, model, profile):
    return dict(format=core.REQUEST_FORMAT, query_id="synthetic-query", observed_values=case.observed_values,
                observed_mask=case.observed_mask, cue_values=case.cue_values, evidence_refs=list(case.evidence_refs),
                expected_model_id=model.model_id, expected_profile_id=profile.profile_id)


def infer(artifact, request_path, output, expected_sha, old=False):
    began = time.perf_counter()
    if old:
        if sha(artifact) != expected_sha:
            raise ValueError("artifact SHA256 mismatch")
        model, profile = base.load_artifact(artifact)
    else:
        model, profile = core.load_artifact(artifact, expected_sha)
    torch = base._torch()
    torch.set_num_threads(2)
    request_bytes = Path(request_path).read_bytes()
    request = json.loads(request_bytes, object_pairs_hook=base._unique_json_object)
    if old:
        if request["expected_model_id"] != model.model_id or request["expected_profile_id"] != profile.profile_id:
            raise ValueError("cold probe model/profile mismatch")
        result = base.reconstruct(request["observed_values"], request["observed_mask"], request["cue_values"],
                                  model.schema, model, request["evidence_refs"], profile=profile)
    else:
        result = core.reconstruct_request(request, model, profile)
    write_json(output, result)
    write_json(str(output)+".process.json", dict(worker_pid=os.getpid(), parent_pid=os.getppid(),
        optimizer_calls=0, checkpoint_sha256=expected_sha, output_sha256=sha(output),
        request_sha256=hashlib.sha256(request_bytes).hexdigest(), source_pins=source_pins(),
        state="INFERENCE_COMPLETE_NOT_SOURCE_AUTHENTICATION", model_id=model.model_id,
        profile_id=profile.profile_id, elapsed_seconds=time.perf_counter()-began, peak_rss_bytes=peak_rss()))
    return 0


def experiment(directory, seed):
    directory = prepared(directory)
    started = time.perf_counter()
    schema, examples = base.synthetic_schema(), base.make_examples()
    plan = dict(format="if14-developer-comparison/v1", seed=seed, recipe=asdict(base.FROZEN_RECIPE),
                sampler=asdict(core.FROZEN_DIFFUSION), budget=BUDGET, arms=ARMS, source_pins=source_pins(),
                data_sha256=base.digest([asdict(e) for e in examples]),
                splits={s: sorted({e.family for e in examples if e.split == s}) for s in ("train", "dev", "validation")},
                scope="EXISTING_SYNTHETIC_DEVELOPER_SPLITS_NOT_NEW_HOLDOUT", formal_sealed="NOT_RUN")
    write_json(directory/"plan.json", plan)
    receipts = []
    arm_phase_deadline = min(time.perf_counter()+900., started+1000.)
    unsettled = False
    for kind in ARMS:
        if arm_phase_deadline-time.perf_counter() < BUDGET["arm_seconds"]:
            receipts.append(dict(kind=kind, result="NOT_RUN_INSUFFICIENT_FULL_ARM_ENVELOPE"))
            continue
        arm_dir = directory/kind
        arm_dir.mkdir(exist_ok=False)
        command = [sys.executable, "-B", str(Path(__file__).resolve()), "_arm", "--directory", str(arm_dir),
                   "--arm", kind, "--seed", str(seed)]
        begin = time.perf_counter()
        deadline = min(begin+BUDGET["arm_seconds"], arm_phase_deadline, started+1000.)
        with (arm_dir/"stdout.txt").open("x", encoding="utf-8") as stdout, (arm_dir/"stderr.txt").open("x", encoding="utf-8") as stderr:
            child = subprocess.Popen(command, stdout=stdout, stderr=stderr, env=os.environ.copy())
            timed_out = False
            try:
                child.wait(timeout=max(.001, deadline-time.perf_counter()-CLEANUP_RESERVE_SECONDS))
            except subprocess.TimeoutExpired:
                timed_out = True
                try:
                    stop_owned_child(child, deadline)
                except OwnedProcessStopUnknown:
                    unsettled = True
        identity_path = arm_dir/"worker-ready.json"
        try:
            worker_pid = json.loads(identity_path.read_text(encoding="utf-8"))["worker_pid"]
        except (OSError, ValueError, KeyError):
            worker_pid = None
        receipt = dict(kind=kind, launcher_pid=child.pid, worker_pid=worker_pid,
                       returncode=child.returncode, timed_out=timed_out,
                       settlement="UNKNOWN" if unsettled else "PROCESS_TREE_SETTLED",
                       elapsed_seconds=time.perf_counter()-begin, result="NOT_COMPLETED")
        if not timed_out and child.returncode == 0:
            receipt["result"] = "DEVELOPER_COMPLETE"
        write_json(arm_dir/"process.json", receipt)
        receipts.append(receipt)
        if unsettled:
            for later in ARMS[len(receipts):]:
                receipts.append(dict(kind=later, result="NOT_RUN_PRIOR_PROCESS_UNSETTLED"))
            break
    # Cold reads share only the explicitly separate 100s finalization allowance.
    finalize_start = time.perf_counter()
    finalize_deadline = min(finalize_start+100., started+1000.)
    for receipt in receipts:
        if receipt["result"] != "DEVELOPER_COMPLETE":
            continue
        if unsettled:
            receipt["cold_reload"] = "NOT_RUN_PRIOR_PROCESS_UNSETTLED"
            continue
        arm_dir = directory/receipt["kind"]
        result = json.loads((arm_dir/"result.json").read_text(encoding="utf-8"))
        command = [sys.executable, "-B", str(Path(__file__).resolve()), "infer", "--artifact",
                   str(arm_dir/result["artifact"]["filename"]), "--expected-sha256", result["artifact"]["sha256"],
                   "--request", str(arm_dir/"cold-request.json"), "--output", str(arm_dir/"cold-probe.json")]
        if receipt["kind"] in ("nearest", "mlp"):
            command.append("--baseline")
        left = finalize_deadline-time.perf_counter()-CLEANUP_RESERVE_SECONDS
        if left <= 0:
            receipt["cold_reload"] = "NOT_RUN_FINALIZATION_BUDGET"
            continue
        try:
            with (arm_dir/"cold-stdout.txt").open("x") as stdout, (arm_dir/"cold-stderr.txt").open("x") as stderr:
                child = subprocess.Popen(command, stdout=stdout, stderr=stderr, env=os.environ.copy())
                receipt["cold_launcher_pid"] = child.pid
                try:
                    remaining_wait = finalize_deadline-time.perf_counter()-CLEANUP_RESERVE_SECONDS
                    if remaining_wait <= 0:
                        raise subprocess.TimeoutExpired(command, 0.)
                    child.wait(timeout=remaining_wait)
                except subprocess.TimeoutExpired:
                    stop_owned_child(child, finalize_deadline)
                    raise
            cold_identity = arm_dir/"cold-probe.json.process.json"
            if cold_identity.exists():
                receipt["cold_process"] = json.loads(cold_identity.read_text(encoding="utf-8"))
            receipt["cold_reload"] = ("EXACT_ZERO_NEW_UPDATES" if child.returncode == 0 and
                receipt.get("cold_process", {}).get("worker_pid") != receipt["worker_pid"] and
                receipt.get("cold_process", {}).get("optimizer_calls") == 0 and
                receipt.get("cold_process", {}).get("peak_rss_bytes", 2*1024**3+1) <= 2*1024**3 and
                json.loads((arm_dir/"warm-probe.json").read_text(encoding="utf-8")) ==
                json.loads((arm_dir/"cold-probe.json").read_text(encoding="utf-8")) else "FAILED")
        except subprocess.TimeoutExpired:
            receipt["cold_reload"] = "FAILED_TIMEOUT"
        except OwnedProcessStopUnknown:
            receipt["cold_reload"] = "UNKNOWN_PROCESS_SETTLEMENT"
            receipt["cold_launcher_pid"] = child.pid
            unsettled = True
        receipt["cold_returncode"] = child.returncode
        receipt["cold_settlement"] = "UNKNOWN" if unsettled else "SETTLED"
        receipt["cold_worker_pid"] = receipt.get("cold_process", {}).get("worker_pid")
        write_json(arm_dir/"cold-process.json", receipt)
    exposure_complete = len(receipts) == 4 and all(r["result"] == "DEVELOPER_COMPLETE" for r in receipts)
    metrics, streams = {}, set()
    for receipt in receipts:
        if receipt["result"] == "DEVELOPER_COMPLETE":
            arm_dir = directory/receipt["kind"]
            measured = json.loads((arm_dir/"validation.json").read_text(encoding="utf-8"))
            costs = json.loads((arm_dir/"result.json").read_text(encoding="utf-8"))["cost"]
            streams.add(costs["stream_sha256"])
            metrics[receipt["kind"]] = dict(total=measured["metrics"]["total"]["all"],
                by_field=measured["metrics"]["field"], cost=measured["cost"])
    exposure_complete = exposure_complete and len(streams) == 1
    complete = exposure_complete and all(r.get("cold_reload") == "EXACT_ZERO_NEW_UPDATES" for r in receipts)
    complete = complete and time.perf_counter()-started <= 1000 and source_pins() == plan["source_pins"]
    write_json(directory/"summary.json", dict(state="COMPLETE" if complete else "INCOMPLETE",
        receipts=receipts, elapsed_seconds=time.perf_counter()-started, all_equal_exposure_completed=exposure_complete,
        process_settlement="UNKNOWN_STOP_NO_MORE_DISPATCH" if unsettled else "SETTLED",
        matched_stream_sha256=list(streams), comparison=metrics, preferred_method=None,
        quality="READ_ALL_METRICS_NO_PREFERRED_METHOD_PRESET", energy_joules=None,
        energy_status="NOT_MEASURED", formal_sealed="NOT_RUN"))
    return 0 if complete else 1


def micro(directory):
    """Exactly four optimizer calls. No automatic retry or full-data evaluation."""
    directory = prepared(directory)
    write_json(directory/"micro-plan.json", dict(source_pins=source_pins(), optimizer_calls=4,
        batch_size=4, seed=17, device="cpu", config=asdict(core.FROZEN_DIFFUSION)))
    torch = base._torch()
    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    schema = base.synthetic_schema()
    examples = [e for e in base.make_examples() if e.split == "train"]
    model = core.train_diffusion(examples, schema, 17, replace(base.FROZEN_RECIPE, updates=4, batch_size=4),
                                 guard=Guard(directory))
    if model.cost["training_steps"] != 4:
        raise RuntimeError("micro update count mismatch")
    profile = base.CalibrationProfile(model.model_id, schema.fingerprint)
    artifact = core.save_artifact(directory/"micro-checkpoint.npz", model, profile)
    case = next(c for c in base.make_cases(examples, schema, "train") if any(c.observed_mask.values()))
    request = request_for_case(case, model, profile)
    output = core.reconstruct_request(request, model, profile)
    write_json(directory/"micro-request.json", request)
    write_json(directory/"micro-warm.json", output)
    write_json(directory/"micro-result.json", dict(state="MECHANISM_ONLY_QUALITY_NOT_EVALUATED",
        worker_pid=os.getpid(), artifact=artifact, cost=model.cost, source_pins=source_pins(),
        cold_reload="NOT_RUN", optimizer_calls=4))
    return 0


def verify_checkpoint(artifact, expected_sha, output):
    """Zero-update neural mechanisms against one already consumed checkpoint."""
    torch = base._torch()
    torch.set_num_threads(2)
    original_dtype = torch.get_default_dtype()
    try:
        torch.set_default_dtype(torch.float64)
        model, _ = core.load_artifact(artifact, expected_sha)
    finally:
        torch.set_default_dtype(original_dtype)
    if any(p.dtype != torch.float32 for p in model.network.parameters()):
        raise AssertionError("frozen float32 network depends on global default dtype")
    if not isinstance(model, core.ConditionalDiffusion):
        raise ValueError("diffusion checkpoint required")
    before = core.model_identity(model)
    schema = model.schema
    example = base.make_examples()[0]
    mask = {v.key: v.key in ("shape", "region") for v in schema.fields}
    x = base.encode(example.values, mask, example.cues, schema)
    x2 = base.encode({**example.values, "shape": "square"}, mask, example.cues, schema)
    seen = []
    hook = model.network.register_forward_hook(lambda module, args, result: seen.append(len(args[0])))
    single = model.predict_batch(x[None])
    hook.remove()
    if seen != [8]*16:
        raise AssertionError("sampler did not execute exactly 16 forwards on 8 chains")
    pair = model.predict_batch(np.stack([x2, x]))
    np.testing.assert_allclose(single.probabilities[0], pair.probabilities[1], rtol=0, atol=1e-6)
    np.testing.assert_array_equal(single.joint_samples[0], pair.joint_samples[1])
    original, known = core._field_observations(x[None], schema)
    for j in np.flatnonzero(known[0]):
        np.testing.assert_array_equal(single.joint_samples[0, :, j], np.full(8, original[0, j]))
    with torch.inference_mode():
        noisy = torch.zeros((1, len(schema.fields)), dtype=torch.long)
        common = (torch.from_numpy(x[None]), core._onehot(noisy, schema, torch))
        low = model.network(torch.cat((*common, core._sincos(torch.tensor([1]), model.config, torch)), 1))
        high = model.network(torch.cat((*common, core._sincos(torch.tensor([16]), model.config, torch)), 1))
        if torch.equal(low, high):
            raise AssertionError("time input has no numerical effect")
    if before != core.model_identity(model):
        raise AssertionError("zero-update verification changed weights")
    write_json(output, dict(state="ZERO_UPDATE_MECHANISMS_PASS", worker_pid=os.getpid(),
        optimizer_calls=0, model_id=before, checkpoint_sha256=expected_sha,
        forward_batch_sizes=seen, chain_count=8, reverse_steps=16,
        batch_probability_tolerance=1e-6, exact_joint_sample_invariance=True,
        known_field_clamp=True, time_condition_effect=float(torch.max(torch.abs(low-high))),
        source_pins=source_pins(), quality="NOT_EVALUATED"))
    return 0


def main(argv=None):
    parser = argparse.ArgumentParser()
    sub = parser.add_subparsers(dest="command", required=True)
    for name in ("experiment", "micro", "_arm"):
        child = sub.add_parser(name)
        child.add_argument("--directory", required=True)
        if name != "micro":
            child.add_argument("--seed", type=int, choices=(17, 29, 43), required=True)
        if name == "_arm":
            child.add_argument("--arm", choices=ARMS, required=True)
    child = sub.add_parser("infer")
    for name in ("artifact", "request", "output", "expected-sha256"):
        child.add_argument("--"+name, required=True)
    child.add_argument("--baseline", action="store_true")
    child = sub.add_parser("verify-checkpoint")
    for name in ("artifact", "expected-sha256", "output"):
        child.add_argument("--"+name, required=True)
    args = parser.parse_args(argv)
    if args.command == "experiment":
        return experiment(args.directory, args.seed)
    if args.command == "micro":
        return micro(args.directory)
    if args.command == "_arm":
        return arm(args.directory, args.arm, args.seed)
    if args.command == "verify-checkpoint":
        return verify_checkpoint(args.artifact, args.expected_sha256, args.output)
    return infer(args.artifact, args.request, args.output, args.expected_sha256, args.baseline)


if __name__ == "__main__":
    raise SystemExit(main())
