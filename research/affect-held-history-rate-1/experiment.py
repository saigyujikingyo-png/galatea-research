"""One new history-rate arm against pinned, previously evaluated F/O/E references."""
from __future__ import annotations

import time
PROCESS_STARTED = time.monotonic()

import argparse
import importlib.util
import json
import math
import os
from pathlib import Path
import subprocess
import sys

sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
_spec = importlib.util.spec_from_file_location("held_history_existing", HERE.parent / "affect-held-flow-learning-1/experiment.py")
e = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(e)
from model import HeldHistoryObservationFlow, HeldObservationFlow, export_model, load_model, snapshot, delta_report, save_checkpoint, write_checkpoint
from protocol import canonical, digest, file_digest, write_json, read_json, require, external_path, check_temp_binding, HELD_HISTORY_INIT_SEED

torch, data = e.torch, e.data
SCOPE, ARM = "AFF-HELD-HISTORY-RATE-1", "H"
BASE = "307f4c564114a483a9d2749ef1a03544b2b574ea"
MAX_SECONDS, TOLERANCE = 600, 2e-6
INPUT_MANIFEST_SHA = "ef045adbffcc69dbf11b1eb4310bf4b013cff96dda06abc60b36529870e4f877"
INPUTS = {
    "train-B": (96, "b80649e47408af37a46d4321cee361112a82b80da0d56f68da383c84dd227df6"),
    "dev-A": (48, "c26f3d1ce31cde2a6594f6c44f2826410e56307682b0f63c2305b9a74f2e1323"),
    "dev-B": (48, "db0a34a8578788aea69434229057e05112f2b39f523e53cff963889045242560"),
    "probabilityMean": (24, "adfeabfa202e207585ea9b42c34c3dd5ec6317e892eb06369dd3763e69c1895f"),
    "bernoulli": (192, "0627e3bbd791f35cddbc30d15202df4dca82621fa7655ef4bf208fd9a563c9d5"),
    "history": (24, "8e734bca341bde93a05e863e6185f5fb6d3a28cb4b59c6765cbd6c9f0ed22536"),
    "sparse": (24, "6ad1a76a637839808a3e958194a986947e90ae9d665a3b12b71416f62af3daa5"),
}
REFERENCES = {
    "ROOT-RESULT.json": "2a6f23e89805fc835fcc926c6de3d5fd4ad9e2117e815da4da96e0e6f2c1c394",
    "analysis/checkpoint-analysis.json": "9217fec4e323fd7ede3432353308fe522bd94e7c367b14c0326ef1fc0440f1b1",
    "analysis/metrics.json": "8b189bc6dd375568afc4d701ab84e26cc78d92a3c29723f60d507fe50b2f3391",
}


def source_hashes():
    result = e.source_hashes()
    for path in (HERE / "PROTOCOL.md", Path(__file__), ROOT / "test/test-affect-held-history-rate.py",
                 ROOT / "test/affect-held-history-rate.test.ts", ROOT / "scripts/affect-network-check.ts"):
        result[path.relative_to(ROOT).as_posix()] = file_digest(path)
    return result


def plan(device):
    old = e.plan(device)
    return {**old, "format": SCOPE, "base": BASE, "arms": [ARM], "hiddenSizes": {ARM: 600},
        "parameterCounts": {ARM: 1130432}, "totalUpdates": 432, "maxSeconds": MAX_SECONDS,
        "historyRank": 8, "historyInitializationSeed": HELD_HISTORY_INIT_SEED,
        "historyLearningRate": 1e-4, "tauLrParameters": {ARM: "rate.bias"},
        "sourceSha256": source_hashes(), "fixedInputs": {k: list(v) for k, v in INPUTS.items()}, "fixedReferences": REFERENCES,
        "baselineProvenance": "FROZEN_SELECTED72_REPORTS_NO_OLD_MODEL_LOAD_OR_UPDATE",
        "qualityCandidateRole": "H_SUBSTITUTES_F_AGAINST_PINNED_O_E", "oldFComparison": "SEPARATE_DIAGNOSTIC",
        "initialization": "FRESH_BASE_F_PLUS_ZERO_U_RANK8_RESIDUAL_NO_ARTIFACT"}


def remaining(deadline):
    require(math.isfinite(deadline) and time.monotonic() < deadline, "RUN_TIME_BUDGET")


def pinned_bytes(path, expected):
    path = Path(path)
    require(not path.is_symlink() and path.is_file(), "PINNED_FILE_REQUIRED")
    raw = path.read_bytes()
    require(digest(raw) == expected, "PINNED_BYTES_CHANGED")
    return raw


def pinned_json(path, expected):
    # Existing bounded JSON helper also rejects duplicate keys and nonfinite literals.
    raw = pinned_bytes(path, expected)
    value = read_json(path)
    require(file_digest(path) == expected, "PINNED_JSON_CHANGED")
    return value, raw


def independent_roots(output, *inputs):
    output = output.resolve()
    for path in inputs:
        path = path.resolve()
        require(output != path and output not in path.parents and path not in output.parents, "ROOTS_NOT_DISJOINT")


def prepare_inputs(run, original, reference_root, deadline):
    remaining(deadline)
    old_manifest, _ = pinned_json(original / "input-manifest.json", INPUT_MANIFEST_SHA)
    references = {}
    (run / "references").mkdir()
    for name, expected in REFERENCES.items():
        value, raw = pinned_json(reference_root / name, expected)
        references[name] = value
        with (run / "references" / Path(name).name).open("xb") as handle:
            handle.write(raw); handle.flush(); os.fsync(handle.fileno())
    report = references["analysis/checkpoint-analysis.json"]
    require(report["coveragePass"] and report["numericalPass"] and report["budgetPass"] and
            report["originalFilesUnchanged"] and report["checkpointEpoch"] == 72 and report["newOptimizerUpdates"] == 0,
            "FROZEN_REFERENCE_EVIDENCE")
    rows = {}
    for name, (count, sha) in INPUTS.items():
        remaining(deadline)
        require(old_manifest["files"][name]["sha256"] == sha and old_manifest["files"][name]["rowCount"] == count,
                "ORIGINAL_INPUT_MANIFEST")
        raw = pinned_bytes(original / (name+".jsonl"), sha)
        rows[name] = [json.loads(line) for line in raw.splitlines()]
        require(len(rows[name]) == count, "INPUT_ROW_COUNT")
    pins = e.freeze_inputs(run, rows)
    require(all(pins[n]["sha256"] == sha for n, (_, sha) in INPUTS.items()), "EXACT_INPUT_BYTES")
    require(file_digest(run / "shuffles.json") == old_manifest["shufflesSha256"], "ORIGINAL_SHUFFLES")
    write_json(run / "reference-binding.json", {"files": REFERENCES, "inputManifestSha256": INPUT_MANIFEST_SHA,
        "inputFiles": INPUTS, "oldModelsLoaded": 0, "oldOptimizerUpdates": 0})
    return rows, references["analysis/metrics.json"]["metrics"]


def fresh_model(hidden_size):
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(data.SEED)
        model = HeldHistoryObservationFlow(hidden_size)
    require(all(p.requires_grad for p in model.parameters()), "NATIVE_TRAINABLE_PARAMETERS")
    return model.train()


def train_candidate(run, frozen, device, train, dev, deadline, budget):
    """The existing finite arm loop, with only the new native factory and H label.

    No old module globals are patched. Optimizer, loss, forward, selection,
    export and checkpoint primitives remain the existing implementations.
    """
    model = fresh_model(frozen["hiddenSizes"][ARM]).to(device)
    first = snapshot(model)
    initial_manifest = export_model(run / (ARM+"-initial"), model, first)
    optimizer = e.optimizer_for(model, "F", frozen)
    shuffle, manifest = read_json(run / "shuffles.json"), read_json(run / "input-manifest.json")
    require(file_digest(run / "shuffles.json") == manifest["shufflesSha256"] and
            shuffle["rowCount"] == len(train["x"]) and len(shuffle["epochs"]) == frozen["epochs"], "FROZEN_SHUFFLES")
    gradients = {n: {"nonzero": False, "maxAbs": 0.} for n, _ in model.named_parameters()}
    best, updates, exposures, supervised, curves = None, 0, 0, 0, []
    started = time.monotonic()
    try:
        with (run / (ARM+"-updates.jsonl")).open("xb") as stream:
            def log(value):
                stream.write(canonical(value)+b"\n"); stream.flush(); os.fsync(stream.fileno())
            for epoch in range(1, frozen["epochs"]+1):
                order = shuffle["epochs"][epoch-1]["order"]
                require(sorted(order) == list(range(len(train["x"]))), "SHUFFLE_PERMUTATION")
                order_hash, losses = digest(canonical(order)), []
                for start in range(0, len(order), frozen["batchSize"]):
                    remaining(deadline)
                    batch = e.batch_from(train, order[start:start+frozen["batchSize"]])
                    optimizer.zero_grad(set_to_none=True)
                    loss = e.level_loss(*e.forward(model, batch), batch)["level"]
                    require(bool(torch.isfinite(loss)), "NONFINITE_LOSS")
                    loss.backward()
                    current_gradients = {}
                    for name, parameter in model.named_parameters():
                        require(parameter.grad is not None and bool(torch.isfinite(parameter.grad).all()), "INVALID_GRADIENT")
                        magnitude = float(parameter.grad.detach().abs().max())
                        current_gradients[name] = magnitude
                        gradients[name]["nonzero"] |= magnitude > 0
                        gradients[name]["maxAbs"] = max(gradients[name]["maxAbs"], magnitude)
                    torch.nn.utils.clip_grad_norm_(model.parameters(), 1., error_if_nonfinite=True)
                    require(budget["inflight"] is None and budget["attempted"] < budget["cap"], "OPTIMIZER_CAP_OR_UNKNOWN")
                    budget["attempted"] += 1
                    budget["inflight"] = {"arm": ARM, "nextArmUpdate": updates+1}
                    log({"phase": "BEFORE_OPTIMIZER", "updates": updates, "budget": budget, "epoch": epoch,
                         "shuffleSha256": order_hash, "gradientMaxAbs": current_gradients})
                    optimizer.step()
                    updates += 1; budget["completed"] += 1; budget["inflight"] = None
                    exposures += batch["x"].shape[0]*batch["x"].shape[1]
                    supervised += batch["x"].shape[0]*(batch["x"].shape[1]-batch["burnIn"])
                    log({"phase": "AFTER_OPTIMIZER", "updates": updates, "budget": budget, "epoch": epoch,
                         "eventExposures": exposures, "supervisedEventExposures": supervised})
                    losses.append(float(loss.detach()))
                    require(all(bool(torch.isfinite(p).all()) for p in model.parameters()), "NONFINITE_PARAMETER")
                entry = {"epoch": epoch, "updates": updates, "shuffleSha256": order_hash, "onlineObjective": sum(losses)/len(losses)}
                if epoch in frozen["selectionEpochs"]:
                    predicted = e.rollout(model, dev, deadline=deadline)
                    entry["devA"] = e.level_metrics(*predicted, dev)
                    if best is None or entry["devA"]["level"] < best["metrics"]["level"]:
                        best = {"epoch": epoch, "metrics": entry["devA"], "weights": snapshot(model),
                            "predictions": tuple(v.cpu() for v in predicted),
                            "checkpoint": save_checkpoint(run, model, optimizer, epoch, digest(canonical(frozen)))}
                curves.append(entry)
                print(canonical({"arm": ARM, **entry}).decode(), flush=True)
    except BaseException as error:
        write_json(run / (ARM+"-failure.json"), {"updates": updates, "budget": budget, "eventExposures": exposures,
            "supervisedEventExposures": supervised, "gradients": gradients, "curve": curves,
            "status": "UNKNOWN_INFLIGHT" if budget["inflight"] else "FAILED_NO_RETRY",
            "type": type(error).__name__, "message": str(error)[:512]})
        try:
            partial = run / (ARM+"-partial")
            pm = export_model(partial, model, snapshot(model))
            write_checkpoint(partial, save_checkpoint(run, model, optimizer, len(curves), digest(canonical(frozen))), pm["weightsSha256"])
        except Exception as save_error:
            write_json(run / (ARM+"-partial-save-failure.json"), {"type": type(save_error).__name__, "message": str(save_error)[:512]})
        raise
    require(best is not None and updates == frozen["updatesPerArm"], "UPDATE_COUNT")
    require(exposures == frozen["eventExposuresPerArm"] and supervised == frozen["supervisedEventExposuresPerArm"], "EXPOSURE_COUNT")
    final = snapshot(model)
    final_manifest = export_model(run / (ARM+"-final"), model, final)
    write_checkpoint(run / (ARM+"-final"), save_checkpoint(run, model, optimizer, frozen["epochs"], digest(canonical(frozen))), final_manifest["weightsSha256"])
    selected_manifest = export_model(run / ARM, model, best["weights"])
    write_checkpoint(run / ARM, best["checkpoint"], selected_manifest["weightsSha256"])
    # Release GPU training/Adam allocations before the separate selected model.
    model.cpu(); del optimizer, model
    selected, _ = load_model(run / ARM, selected_manifest["weightsSha256"])
    predictions = e.rollout(selected, e.cpu_batch(dev), deadline=deadline)
    parity = max(float((a-b).abs().max()) for a, b in zip(predictions, best["predictions"]))
    for label, values in (("selected-device", best["predictions"]), ("cpu", predictions)):
        write_json(run / ARM / (label+"-reference.json"), {"weightsSha256": selected_manifest["weightsSha256"],
            "eventPredictions": values[0].tolist(), "quietPredictions": values[1].tolist()})
    changes, final_changes = delta_report(first, best["weights"]), delta_report(first, final)
    result = {"weightsSha256": selected_manifest["weightsSha256"], "initialWeightsSha256": initial_manifest["weightsSha256"],
        "finalWeightsSha256": final_manifest["weightsSha256"], "selectedEpoch": best["epoch"], "updates": updates,
        "eventExposures": exposures, "supervisedEventExposures": supervised, "gradients": gradients,
        "delta": changes, "finalDelta": final_changes, "allTrainableGroupsHadGradient": all(v["nonzero"] for v in gradients.values()),
        "updateScopeValid": all(v["changedElements"] > 0 for d in (changes, final_changes) for v in d.values()),
        "parameterCount": sum(v.numel() for v in first.values()), "selectedDeviceCpuMaxAbs": parity,
        "parityPassed": parity <= TOLERANCE, "selectedDevA": best["metrics"], "trainingCurve": curves,
        "selectionInput": "dev-A", "elapsedSeconds": time.monotonic()-started, "gpu": e.gpu_stats(device)}
    write_json(run / (ARM+"-report.json"), result)
    return result, selected


def progress(handle, value):
    handle.write(canonical(value)+b"\n"); handle.flush(); os.fsync(handle.fileno())


def persist_rollout(model, batch, rows, run, split, weight_hash, deadline, stream):
    directory = run / "predictions" / split
    directory.mkdir(parents=True)
    chunks, receipts = [], []
    for start in range(0, len(rows), 16):
        remaining(deadline)
        stop = min(start+16, len(rows))
        item = {"arm": ARM, "split": split, "start": start, "stop": stop, "provenance": "NEW_FORWARD"}
        progress(stream, {**item, "status": "INFLIGHT"})
        counter = dict(eventCalls=0, eventRows=0, quietCalls=0, quietRows=0)
        predicted = tuple(v.cpu() for v in e.rollout(model, e.batch_from(batch, list(range(start, stop))),
                          counter=counter, deadline=deadline))
        require(all(bool(torch.isfinite(v).all()) for v in predicted), "NONFINITE_PREDICTION")
        path = directory / ("batch-%04d.json" % start)
        write_json(path, {**item, "weightsSha256": weight_hash, "inputSha256": INPUTS[split][1],
            "identities": [[r["family"], r["replicate"], r.get("noiseReplica")] for r in rows[start:stop]],
            "eventPredictions": predicted[0].tolist(), "quietPredictions": predicted[1].tolist(), "counter": counter})
        receipt = {**item, "path": path.relative_to(run).as_posix(), "sha256": file_digest(path),
                   "scalarCount": sum(v.numel() for v in predicted), "counter": counter}
        progress(stream, {**receipt, "status": "COMMITTED"})
        receipts.append(receipt); chunks.append(predicted)
    return tuple(torch.cat([v[i] for v in chunks]) for i in (0, 1)), receipts


def quality(candidate, baselines):
    decision = e.quality_decision({"F": candidate, "O": baselines["O"], "E": baselines["E"]})
    comparisons = {}
    for cadence in ("A", "B"):
        comparisons[cadence] = {}
        for name in ("level", "quiet", "event", "raw7NoiseTwinMse"):
            def value(m):
                d = m["dev"][cadence]
                return d[name] if name == "raw7NoiseTwinMse" else d["objective"][name]
            new, old = value(candidate), value(baselines["F"])
            comparisons[cadence][name] = {"newH": new, "frozenF": old, "difference": new-old}
    return {**decision, "candidate": ARM, "candidateRoleInExistingFunction": "F",
        "baselineArms": ["O", "E"], "baselineProvenance": "PINNED_SELECTED72_REPORTS",
        "oldFComparisonDiagnosticOnly": comparisons,
        "oldFResponseContext": baselines["F"]["originalResponseContext"],
        "frozenOResponseContext": baselines["O"]["originalResponseContext"],
        "frozenEResponseContext": baselines["E"]["originalResponseContext"]}


@torch.no_grad()
def evaluate_candidate(run, model, report, rows, baselines, device, deadline):
    outputs, receipts, quiet = {}, {}, {}
    names = tuple(name for name in INPUTS if name != "train-B")
    batches = {name: e.pack(rows[name], device) for name in names}
    model.to(device)
    with (run / "evaluation-progress.jsonl").open("xb") as stream:
        for name in names:
            outputs[name], receipts[name] = persist_rollout(model, batches[name], rows[name], run, name,
                report["weightsSha256"], deadline, stream)
        for cadence in ("A", "B"):
            remaining(deadline)
            progress(stream, {"operation": "quiet-"+cadence, "status": "INFLIGHT"})
            counter = dict(eventCalls=0, eventRows=0, quietCalls=0, quietRows=0)
            result = e.quiet_insertion(model, batches["dev-"+cadence], counter)
            path = run / ("quiet-"+cadence+".json")
            write_json(path, {"weightsSha256": report["weightsSha256"], "inputSha256": INPUTS["dev-"+cadence][1],
                "result": result, "counter": counter, "provenance": "NEW_FORWARD"})
            quiet[cadence] = {**result, "sha256": file_digest(path), "counter": counter}
            progress(stream, {"operation": "quiet-"+cadence, "status": "COMMITTED", **quiet[cadence]})
    model.cpu()
    remaining(deadline)
    metrics = e.summarize({ARM: outputs}, rows, {n: e.cpu_batch(b) for n, b in batches.items()})[ARM]
    decision = quality(metrics, baselines)
    write_json(run / "metrics.json", e.json_safe({"scope": SCOPE, "candidate": metrics, "qualityDecision": decision,
        "baselineMetricsSha256": REFERENCES["analysis/metrics.json"]}))
    write_json(run / "evaluation-evidence.json", {"splits": receipts, "quietInsertion": quiet,
        "metricsSha256": file_digest(run / "metrics.json"), "oldModelForwards": 0, "newModel": ARM})
    return decision, quiet


def load_run(run):
    frozen = read_json(run / "run-plan.json")
    require(frozen == plan(frozen["device"]), "PLAN_OR_SOURCE_CHANGED")
    return frozen


def load_frozen_rows(run):
    result = {}
    for name, (count, sha) in INPUTS.items():
        raw = pinned_bytes(run / (name+".jsonl"), sha)
        result[name] = [json.loads(line) for line in raw.splitlines()]
        require(len(result[name]) == count, "INPUT_ROW_COUNT")
    return result


def worker(run, deadline):
    frozen, index = load_run(run), read_json(run / "INDEX.json")
    write_json(run / "worker-start.json", {"pid": os.getpid(), "beforeOptimizerUpdates": 0})
    device = e.configure(frozen["device"], data.SEED)
    write_json(run / "allocator-limit.json", e.gpu_allocator_limit(device))
    rows, baselines = prepare_inputs(run, Path(index["originalRun"]), Path(index["referenceRoot"]), deadline)
    budget = e.begin_updates(run, frozen["totalUpdates"])
    report, model = train_candidate(run, frozen, device, e.pack(rows["train-B"], device),
                                    e.pack(rows["dev-A"], device), deadline, budget)
    require(report["parameterCount"] == frozen["parameterCounts"][ARM] and
            budget["attempted"] == budget["completed"] == 432 and budget["inflight"] is None, "TRAINING_COUNTS")
    write_json(run / "training-evidence.json", {"scope": SCOPE, "arm": report, "budget": budget,
        "inputManifestSha256": file_digest(run / "input-manifest.json"), "quality": "NOT_YET_EVALUATED"})
    decision, quiet = evaluate_candidate(run, model, report, rows, baselines, device, deadline)
    write_json(run / "training-report.json", e.json_safe({"scope": SCOPE, "arm": report, "budget": budget,
        "planSha256": digest(canonical(frozen)), "qualityDecision": decision, "quietInsertion": quiet,
        "gpu": e.gpu_stats(device), "elapsedSeconds": time.monotonic()-PROCESS_STARTED,
        "oldExperimentStatus": "UNCHANGED_FAILED_OR_UNKNOWN", "formalSealed": "NOT_RUN", "typescriptParity": "NOT_RUN"}))


@torch.no_grad()
def cold_reload(run, frozen, info, rows, deadline, launcher_pid):
    require(os.getpid() != launcher_pid, "FRESH_PROCESS_REQUIRED")
    result = e.reload_arm(run, ARM, info, e.pack(rows, torch.device("cpu")), frozen, deadline)
    remaining(deadline)
    model, _ = load_model(run / ARM, info["weightsSha256"])
    frames = e.golden(model, info["weightsSha256"], rows[0])
    write_json(run / ARM / "golden.json", frames)
    receipt = {**result, "freshProcess": True, "pid": os.getpid(), "launcherPid": launcher_pid,
        "goldenFrames": len(frames["frames"]), "goldenSha256": file_digest(run / ARM / "golden.json"),
        "device": "cpu", "optimizerUpdates": 0, "typescriptParity": "NOT_RUN"}
    write_json(run / "reload-report.json", receipt)
    return receipt


def completion(report, cpu, elapsed):
    info, budget = report["arm"], report["budget"]
    numeric = (cpu.get("pass") is True and cpu.get("freshProcess") is True and cpu.get("goldenFrames") == 16 and
        cpu.get("pid") != cpu.get("launcherPid") and info["parityPassed"] and
        set(report["quietInsertion"]) == {"A", "B"} and all(v["pass"] for v in report["quietInsertion"].values()))
    updates = (info["allTrainableGroupsHadGradient"] and info["updateScopeValid"] and info["updates"] == 432 and
        budget["attempted"] == budget["completed"] == 432 and budget["inflight"] is None)
    budget_ok = e.finite(elapsed) and 0 <= elapsed <= MAX_SECONDS
    quality_ok = report["qualityDecision"]["qualityPass"]
    return {"scope": SCOPE, "status": "COMPLETED", "numericalPass": numeric, "updateScopePass": updates,
        "budgetPass": budget_ok, "qualityPass": quality_ok, "developerPass": numeric and updates and budget_ok and quality_ok,
        "elapsedSeconds": elapsed, "oldExperimentStatus": "UNCHANGED_FAILED_OR_UNKNOWN",
        "formalSealed": "NOT_RUN", "typescriptParity": "NOT_RUN"}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    train = sub.add_parser("train")
    train.add_argument("--run-dir", required=True); train.add_argument("--device", required=True)
    train.add_argument("--original-run", required=True); train.add_argument("--reference-root", required=True)
    for name in ("_worker", "_reload"):
        child = sub.add_parser(name)
        child.add_argument("--run-dir", required=True); child.add_argument("--deadline-monotonic", type=float, required=True)
    args = parser.parse_args(); check_temp_binding()
    run = external_path(args.run_dir)
    if args.command != "train":
        remaining(args.deadline_monotonic)
        # Each internal phase is exclusive; stale/unknown work is never resumed.
        with (run / (args.command+".once")).open("xb") as marker:
            marker.write(canonical({"pid": os.getpid(), "retry": "NONE"}))
        if args.command == "_worker":
            return worker(run, args.deadline_monotonic)
        frozen = load_run(run); e.configure("cpu", data.SEED)
        report, index = read_json(run / "training-report.json"), read_json(run / "INDEX.json")
        require(report["planSha256"] == digest(canonical(frozen)), "REPORT_BINDING")
        raw = pinned_bytes(run / "dev-A.jsonl", INPUTS["dev-A"][1])
        return cold_reload(run, frozen, report["arm"], [json.loads(line) for line in raw.splitlines()],
                           args.deadline_monotonic, index["launcherPid"])
    original, references = external_path(args.original_run), external_path(args.reference_root)
    independent_roots(run, original, references)
    frozen = plan(args.device)
    run.mkdir()
    deadline = PROCESS_STARTED+MAX_SECONDS
    write_json(run / "INDEX.json", {"scope": SCOPE, "launcherPid": os.getpid(), "startedMonotonic": PROCESS_STARTED,
        "deadlineMonotonic": deadline, "originalRun": str(original), "referenceRoot": str(references),
        "planSha256": digest(canonical(frozen)), "newOptimizerCap": 432, "oldOptimizerUpdates": 0})
    write_json(run / "run-plan.json", frozen); (run / "temp").mkdir()
    environment = {**os.environ, **{k: str(run / "temp") for k in ("TEMP", "TMP", "TMPDIR")},
        "PYTHONDONTWRITEBYTECODE": "1", "OMP_NUM_THREADS": "1", "MKL_NUM_THREADS": "1"}
    try:
        for phase in ("_worker", "_reload"):
            remaining(deadline-5)
            child_env = dict(environment)
            if phase == "_reload" or args.device == "cpu":
                child_env["CUDA_VISIBLE_DEVICES"] = "-1"
            with (run / (phase+".stdout.log")).open("xb") as out, (run / (phase+".stderr.log")).open("xb") as err:
                child = subprocess.run([sys.executable, "-I", "-B", str(Path(__file__)), phase,
                    "--run-dir", str(run), "--deadline-monotonic", str(deadline-5)], env=child_env,
                    stdin=subprocess.DEVNULL, stdout=out, stderr=err, timeout=deadline-time.monotonic(), check=False)
            require(child.returncode == 0, phase.upper()+"_FAILED")
        report, cpu = read_json(run / "training-report.json"), read_json(run / "reload-report.json")
        result = completion(report, cpu, time.monotonic()-PROCESS_STARTED)
        write_json(run / "stage-result.json", result)
        require(result["numericalPass"] and result["updateScopePass"] and result["budgetPass"], "NUMERIC_UPDATE_OR_BUDGET_FAILED")
    except BaseException as error:
        write_json(run / "failure.json", {"status": "FAILED_OR_UNKNOWN", "type": type(error).__name__,
            "message": str(error)[:512], "elapsedSeconds": time.monotonic()-PROCESS_STARTED, "retry": "NONE"})
        raise


if __name__ == "__main__":
    main()
