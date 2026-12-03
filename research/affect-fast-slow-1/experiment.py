"""Root-owned AFF-FASTSLOW-1 execution. Importing this file never starts a run."""
from __future__ import annotations

import time
PROCESS_STARTED = time.monotonic()

import argparse
import ctypes
import gc
import importlib.util
import json
import math
import os
from pathlib import Path
import random
import re
import subprocess
import sys

sys.dont_write_bytecode = True
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
BASE = "68ceee77c07cb7c0146d32572f91bef2ae0f27e6"
SCOPE, MAX_SECONDS, TOLERANCE = "AFF-FASTSLOW-1", 1800, 2e-6


def module(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    value = importlib.util.module_from_spec(spec)
    sys.modules[name] = value
    spec.loader.exec_module(value)
    return value


# The old experiment imports its sibling as "kernel"; never alias our new kernel
# to that name or modify the old module's factories/family constants.
old_path = HERE.parent / "affect-held-innovation-1"
if "kernel" in sys.modules:
    if Path(sys.modules["kernel"].__file__).resolve() != old_path / "kernel.py":
        raise ValueError("REFERENCE_KERNEL_IMPORT_COLLISION")
old = module("aff_fastslow_reference", old_path / "experiment.py")
k = module("aff_fastslow_kernel", HERE / "kernel.py")
e, torch, data = old.e, old.torch, old.data
from protocol import (canonical, digest, file_digest, write_json, read_json, require,
                      external_path, check_temp_binding, environment_record)


def remaining(deadline):
    require(math.isfinite(deadline) and time.monotonic() < deadline, "RUN_TIME_BUDGET")


def append(stream, value):
    stream.write(canonical(value) + b"\n")
    stream.flush()
    os.fsync(stream.fileno())


def sha(value):
    return isinstance(value, str) and re.fullmatch(r"[0-9a-f]{64}", value) is not None


def git(*arguments):
    return subprocess.check_output(["git", "-C", str(ROOT), *arguments])


def sources():
    result = old.source_hashes()
    for name in ("CONTINUOUS-INNOVATION-PROTOCOL.md", "CURRENT-OBSERVATION-LOSS-PROTOCOL.md"):
        path = old_path / name
        result[path.relative_to(ROOT).as_posix()] = file_digest(path)
    for name in ("PROTOCOL.md", "kernel.py", "experiment.py", "check.py"):
        path = HERE / name
        result[path.relative_to(ROOT).as_posix()] = file_digest(path)
    return result


def frozen_source(protocol_commit):
    require(re.fullmatch(r"[0-9a-f]{40}", protocol_commit or "") is not None,
            "PROTOCOL_COMMIT")
    relative = "research/affect-fast-slow-1/PROTOCOL.md"
    protocol_bytes = (HERE / "PROTOCOL.md").read_bytes().replace(b"\r\n", b"\n")
    require(git("show", protocol_commit + ":" + relative) == protocol_bytes,
            "PROTOCOL_NOT_COMMITTED_EXACT")
    subprocess.check_call(["git", "-C", str(ROOT), "merge-base", "--is-ancestor",
                           protocol_commit, "HEAD"], stdout=subprocess.DEVNULL)
    subprocess.check_call(["git", "-C", str(ROOT), "merge-base", "--is-ancestor",
                           BASE, protocol_commit], stdout=subprocess.DEVNULL)
    require(not git("status", "--porcelain=v1").strip(), "SOURCE_NOT_CLEAN")
    pins = sources()
    for name in pins:
        if not name.startswith("research/affect-fast-slow-1/"):
            require(git("show", BASE + ":" + name).replace(b"\r\n", b"\n")
                    == (ROOT / name).read_bytes().replace(b"\r\n", b"\n"),
                    "FROZEN_REFERENCE_SOURCE_CHANGED")
    return {"sourceCommit": git("rev-parse", "HEAD").decode().strip(),
            "protocolCommit": protocol_commit, "protocolSha256": digest(protocol_bytes),
            "sourceSha256": pins}


def manifest_metadata(path, expected):
    require(sha(expected), "HOLDOUT_MANIFEST_HASH")
    value, _ = old.pinned_json(path, expected)
    require(value.get("format") == "AFF-FASTSLOW-HOLDOUT/1"
            and value.get("base") == BASE and type(value.get("seed")) is int
            and isinstance(value.get("namespace"), str) and value["namespace"],
            "HOLDOUT_MANIFEST_SCHEMA")
    families = value.get("families")
    require(isinstance(families, list) and len(families) == 12
            and all(type(f) is int for f in families) and len(set(families)) == 12
            and not set(families) & set((*data.TRAIN_FAMILIES, *data.DEV_FAMILIES)),
            "HOLDOUT_FAMILIES")
    require(set(value.get("files", {})) == {"A", "B", "probabilityMean"}, "HOLDOUT_SPLITS")
    for name, count in (("A", 48), ("B", 48), ("probabilityMean", 24)):
        item = value["files"][name]
        filename = item.get("file")
        require(isinstance(filename, str) and Path(filename).name == filename
                and "/" not in filename and "\\" not in filename and ":" not in filename
                and filename.endswith(".jsonl") and item.get("rowCount") == count
                and sha(item.get("sha256")), "HOLDOUT_FILE_DESCRIPTOR")
    return value


def make_plan(device, provenance, holdout_hash, adapter_hash):
    require(device.startswith("cuda:") and device[5:].isdigit(), "FORMAL_GPU_DEVICE")
    original = e.plan(device)
    return {**original, "format": SCOPE, "base": BASE, **provenance,
            "arms": list(k.ARMS), "hiddenSizes": {a: k.WIDTH for a in k.ARMS},
            "parameterCounts": {a: k.PARAMETERS for a in k.ARMS},
            "fanIn": k.FAN_IN, "totalUpdates": 864, "maxSeconds": MAX_SECONDS,
            "tauLrParameters": {a: "rate.bias" for a in k.ARMS},
            "initialization": "COMMON_RNG_SHARED_TENSORS_COMMON_PHYSICAL_RATE",
            "combinedHypothesis": "COEFFICIENT_TOPOLOGY_AND_TAU_RANGES",
            "holdoutManifestSha256": holdout_hash, "holdoutAdapterSha256": adapter_hash,
            "holdoutAccess": "ONLY_AFTER_BOTH_SELECTIONS_COMMITTED",
            "sourceSha256": provenance["sourceSha256"], "formalSealed": "NOT_RUN"}


def select_best(best, epoch, score):
    require(epoch in (24, 48, 72) and e.finite(score), "SELECTION_POINT")
    return best is None or score < best["metrics"]["level"]


def counters():
    return dict(eventCalls=0, eventRows=0, quietCalls=0, quietRows=0)


def initialization():
    models = [k.build_kernel(a) for a in k.ARMS]
    tensors = [k.snapshot(m) for m in models]
    common = {n: torch.equal(tensors[0][n], tensors[1][n]) for n in tensors[0]
              if n != "rate.bias"}
    taus = [m.tau_lower + m.tau_width * torch.sigmoid(m.rate.bias.detach()) for m in models]
    wanted = torch.cat((torch.full((300,), 20000.), torch.full((300,), 300000.)))
    error = max(float((t - wanted).abs().max()) for t in taus)
    counts = [k.capacity_record(m) for m in models]
    require(all(common.values()) and error <= .125
            and all(c["parameterCount"] == k.PARAMETERS and c["stateBytesPerRow"] == 7201
                    for c in counts), "CAPACITY_OR_INITIALIZATION_MISMATCH")
    return {"commonTensorByteEquality": common, "physicalTauMaxAbsMs": error,
            "capacity": dict(zip(k.ARMS, counts)),
            "extraModelForwards": 0, "optimizerUpdates": 0}


def gradient_stats(model, ever, previous):
    rows, names = [], []
    for name, parameter in model.named_parameters():
        require(parameter.grad is not None, "MISSING_PARAMETER_GRADIENT")
        grad = parameter.grad.detach()
        ever[name] |= grad != 0
        names.append(name)
        rows.append(torch.stack((torch.isfinite(grad).all().float(),
                                 grad.abs().max(), (grad != 0).sum().float())))
    values = torch.stack(rows).cpu().tolist()
    result = {}
    for name, (finite, maximum, count) in zip(names, values):
        require(finite == 1. and math.isfinite(maximum), "INVALID_GRADIENT")
        previous[name]["maxAbs"] = max(previous[name]["maxAbs"], maximum)
        previous[name]["stepsWithNonzero"] += int(count > 0)
        result[name] = {"maxAbs": maximum, "nonzeroElements": int(count)}
    return result


def partial_save(directory, model, optimizer, position, plan_hash):
    manifest = k.export_model(directory, model, k.snapshot(model))
    cp = k.save_checkpoint(directory, model, optimizer, position["completed"], plan_hash)
    descriptors = k.write_tensor_file(directory / "checkpoint.f32le", cp["tensors"])
    write_json(directory / "checkpoint.json", {
        "format": "affect-fast-slow-partial-adam-v1", **position,
        "weightsSha256": manifest["weightsSha256"],
        "checkpointSha256": file_digest(directory / "checkpoint.f32le"),
        "tensors": descriptors, "planSha256": plan_hash, "restorable": False,
        "dataPosition": "PARTIAL_OR_INFLIGHT_NOT_EPOCH_BOUNDARY",
        "cpuRngHex": cp["cpuRngHex"], "cudaRngHex": cp["cudaRngHex"]})


def train_arm(run, arm, frozen, train, dev, deadline, budget):
    directory = run / arm
    directory.mkdir()
    torch.cuda.reset_peak_memory_stats(torch.device(frozen["device"]))
    model = k.build_kernel(arm).to(frozen["device"])
    model.execution_deadline = deadline
    first = k.snapshot(model)
    initial = k.export_model(directory / "initial", model, first)
    optimizer = e.optimizer_for(model, "F", frozen)
    shuffle, input_manifest = read_json(run / "shuffles.json"), read_json(run / "input-manifest.json")
    require(file_digest(run / "shuffles.json") == input_manifest["shufflesSha256"]
            and shuffle["rowCount"] == 96 and len(shuffle["epochs"]) == 72, "FROZEN_SHUFFLES")
    ever = {n: torch.zeros_like(p, dtype=torch.bool) for n, p in model.named_parameters()}
    gradients = {n: {"maxAbs": 0., "stepsWithNonzero": 0} for n in ever}
    train_count, selection_count = counters(), counters()
    best, curves, completed, exposures, supervised, backwards = None, [], 0, 0, 0, 0
    plan_hash = digest(canonical(frozen))
    try:
        with (directory / "updates.jsonl").open("xb") as stream:
            for epoch in range(1, 73):
                order = shuffle["epochs"][epoch - 1]["order"]
                require(sorted(order) == list(range(96)), "SHUFFLE_PERMUTATION")
                order_hash, losses = digest(canonical(order)), []
                for offset in range(0, 96, 16):
                    remaining(deadline)
                    batch = e.batch_from(train, order[offset:offset + 16])
                    optimizer.zero_grad(set_to_none=True)
                    loss = e.level_loss(*e.forward(model, batch, train_count), batch)["level"]
                    require(bool(torch.isfinite(loss)), "NONFINITE_LOSS")
                    loss.backward()
                    backwards += 1
                    current = gradient_stats(model, ever, gradients)
                    torch.nn.utils.clip_grad_norm_(model.parameters(), 1., error_if_nonfinite=True)
                    remaining(deadline)
                    require(budget["inflight"] is None and budget["attempted"] < 864,
                            "OPTIMIZER_CAP_OR_UNKNOWN")
                    budget["attempted"] += 1
                    budget["inflight"] = {"arm": arm, "update": completed + 1,
                                          "epoch": epoch, "batchOffset": offset}
                    append(stream, {"phase": "BEFORE_OPTIMIZER", "completed": completed,
                                    "budget": budget, "shuffleSha256": order_hash, "gradients": current})
                    optimizer.step()
                    completed += 1
                    budget["completed"] += 1
                    budget["inflight"] = None
                    exposures += 16 * 96
                    supervised += 16 * 88
                    append(stream, {"phase": "AFTER_OPTIMIZER", "completed": completed,
                                    "budget": budget, "epoch": epoch, "batchOffset": offset,
                                    "eventExposures": exposures, "supervisedEventExposures": supervised})
                    losses.append(float(loss.detach()))
                    require(bool(torch.stack([torch.isfinite(p).all()
                                              for p in model.parameters()]).all()), "NONFINITE_PARAMETER")
                entry = {"epoch": epoch, "updates": completed, "shuffleSha256": order_hash,
                         "onlineLP": sum(losses) / len(losses)}
                if epoch in (24, 48, 72):
                    prediction = e.rollout(model, dev, deadline=deadline, counter=selection_count)
                    entry["devA"] = e.level_metrics(*prediction, dev)
                    if select_best(best, epoch, entry["devA"]["level"]):
                        best = {"epoch": epoch, "metrics": entry["devA"], "weights": k.snapshot(model),
                                "predictions": tuple(v.cpu() for v in prediction),
                                "checkpoint": k.save_checkpoint(directory, model, optimizer, epoch, plan_hash)}
                curves.append(entry)
                print(canonical({"arm": arm, **entry}).decode(), flush=True)
    except BaseException as error:
        position = {"completed": completed, "attemptedTotal": budget["attempted"],
                    "inflight": budget["inflight"]}
        write_json(directory / "failure.json", {
            **position, "status": "UNKNOWN_INFLIGHT" if budget["inflight"] else "FAILED_NO_RETRY",
            "errorType": type(error).__name__, "message": str(error)[:512], "curve": curves,
            "eventExposures": exposures, "supervisedEventExposures": supervised,
            "backwardCalls": backwards, "trainForward": train_count})
        try:
            partial_save(directory / "partial", model, optimizer, position, plan_hash)
        except Exception as secondary:
            write_json(directory / "partial-save-failure.json",
                       {"type": type(secondary).__name__, "message": str(secondary)[:512]})
        raise
    require(completed == 432 and exposures == 663552 and supervised == 608256
            and best is not None and backwards == 432, "TRAINING_COUNTS")
    capacity = k.capacity_record(model, optimizer)
    require(all(v["updates"] == 432 for v in capacity["adam"].values()), "ADAM_UPDATE_COUNTS")
    for name in gradients:
        gradients[name]["everNonzeroElements"] = int(ever[name].sum().item())
        gradients[name]["elements"] = ever[name].numel()
    active = all(v["everNonzeroElements"] == v["elements"] for v in gradients.values())
    final = k.snapshot(model)
    final_manifest = k.export_model(directory / "final", model, final)
    k.write_checkpoint(directory / "final", k.save_checkpoint(
        directory, model, optimizer, 72, plan_hash), final_manifest["weightsSha256"])
    selected_manifest = k.export_model(directory / "selected", model, best["weights"])
    k.write_checkpoint(directory / "selected", best["checkpoint"], selected_manifest["weightsSha256"])
    gpu = e.gpu_stats(torch.device(frozen["device"]))
    model.cpu()
    del optimizer, model, ever
    gc.collect()
    torch.cuda.empty_cache()
    selected, _ = k.load_model(directory / "selected", selected_manifest["weightsSha256"], arm)
    selected.execution_deadline = deadline
    parity_count = counters()
    cpu_prediction = e.rollout(selected, e.cpu_batch(dev), deadline=deadline, counter=parity_count)
    parity = max(float((a - b).abs().max()) for a, b in zip(cpu_prediction, best["predictions"]))
    for name, values in (("selected-device", best["predictions"]), ("cpu", cpu_prediction)):
        write_json(directory / (name + "-reference.json"), {
            "weightsSha256": selected_manifest["weightsSha256"],
            "eventPredictions": values[0].tolist(), "quietPredictions": values[1].tolist()})
    report = {"arm": arm, "updates": completed, "selectedEpoch": best["epoch"],
              "selectedDevA": best["metrics"], "weightsSha256": selected_manifest["weightsSha256"],
              "initialWeightsSha256": initial["weightsSha256"],
              "finalWeightsSha256": final_manifest["weightsSha256"],
              "eventExposures": exposures, "supervisedEventExposures": supervised,
              "backwardCalls": backwards, "forwardCounters": {
                  "train": train_count, "selection": selection_count, "cpuParity": parity_count},
              "capacity": capacity, "gradients": gradients, "allCoordinatesHadGradient": active,
              "allTensorGroupsHadGradient": all(v["stepsWithNonzero"] > 0 for v in gradients.values()),
              "observedGradientCoordinates": sum(v["everNonzeroElements"] for v in gradients.values()),
              "delta": k.delta_report(first, best["weights"]), "finalDelta": k.delta_report(first, final),
              "parityMaxAbs": parity, "parityPass": parity <= TOLERANCE, "gpu": gpu,
              "curve": curves, "holdoutOpened": False}
    write_json(directory / "training-report.json", report)
    require(report["parityPass"], "TRAINING_PARITY_FAILED")
    require(report["allTensorGroupsHadGradient"], "TRAINING_GRADIENT_GROUP_FAILED")
    return report, selected


@torch.no_grad()
def persist_predictions(directory, arm, name, model, rows, batch, weight_hash,
                        input_hash, deadline, stream):
    output = directory / "predictions" / name
    output.mkdir(parents=True)
    chunks, receipts = [], []
    for start in range(0, len(rows), 16):
        remaining(deadline)
        stop = min(start + 16, len(rows))
        record = {"arm": arm, "split": name, "start": start, "stop": stop}
        append(stream, {**record, "status": "INFLIGHT"})
        counter = counters()
        values = tuple(v.cpu() for v in e.rollout(
            model, e.batch_from(batch, list(range(start, stop))), counter=counter, deadline=deadline))
        require(all(bool(torch.isfinite(v).all()) for v in values), "NONFINITE_PREDICTION")
        path = output / ("batch-%04d.json" % start)
        write_json(path, {**record, "weightsSha256": weight_hash, "inputSha256": input_hash,
                         "identities": [[r["family"], r["replicate"], r.get("noiseReplica")]
                                        for r in rows[start:stop]],
                         "eventPredictions": values[0].tolist(), "quietPredictions": values[1].tolist(),
                         "counter": counter})
        receipt = {**record, "sha256": file_digest(path), "path": path.relative_to(directory).as_posix(),
                   "scalarCount": sum(v.numel() for v in values), "counter": counter}
        append(stream, {**receipt, "status": "COMMITTED"})
        receipts.append(receipt)
        chunks.append(values)
    return tuple(torch.cat([v[i] for v in chunks]) for i in (0, 1)), receipts


@torch.no_grad()
def evaluate_original(run, arm, model, report, rows, baselines, device, deadline):
    directory = run / arm / "original"
    directory.mkdir()
    outputs, quiet, receipts = {}, {}, {}
    names = tuple(n for n in old.INPUTS if n != "train-B")
    batches = {n: e.pack(rows[n], device) for n in names}
    model.to(device)
    with (directory / "progress.jsonl").open("xb") as stream:
        for name in names:
            outputs[name], receipts[name] = persist_predictions(
                directory, arm, name, model, rows[name], batches[name],
                report["weightsSha256"], old.INPUTS[name][1], deadline, stream)
        for cadence in ("A", "B"):
            remaining(deadline)
            count = counters()
            quiet[cadence] = {**e.quiet_insertion(model, batches["dev-" + cadence], count),
                              "counter": count}
    model.cpu()
    cpu_batches = {n: e.cpu_batch(b) for n, b in batches.items()}
    metrics = e.summarize({arm: outputs}, rows, cpu_batches)[arm]
    metrics["horizonVisibility"] = {c: old.horizon_visibility(
        *outputs["dev-" + c], cpu_batches["dev-" + c]) for c in ("A", "B")}
    decision = e.quality_decision({"F": metrics, "O": baselines["O"], "E": baselines["E"]})
    effect = old.minimum_effect(metrics, baselines["H"])
    result = {"arm": arm, "metrics": metrics, "originalQuality": decision,
              "hMinimumEffect": effect, "quietInsertion": quiet, "receipts": receipts,
              "oldModelForwards": 0, "oldOptimizerUpdates": 0}
    write_json(directory / "metrics.json", e.json_safe(result))
    return result


def selected_gate(run, reports):
    require(set(reports) == set(k.ARMS) and all(
        reports[a]["updates"] == 432 and reports[a]["selectedEpoch"] in (24, 48, 72)
        and reports[a]["selectedDevA"] is not None for a in k.ARMS), "BOTH_SELECTIONS_REQUIRED")
    selection = read_json(run / "selections.json")
    require(selection["arms"] == {a: {"epoch": reports[a]["selectedEpoch"],
            "weightsSha256": reports[a]["weightsSha256"]} for a in k.ARMS},
            "SELECTION_RECEIPT_CHANGED")
    for arm in k.ARMS:
        require(file_digest(run / arm / "selected/weights.f32le") == reports[arm]["weightsSha256"],
                "SELECTED_WEIGHTS_CHANGED")
    return selection


def open_holdout(run, reports, index, frozen):
    # This is the sole holdout row loader, unreachable from training/selection.
    selection = selected_gate(run, reports)
    adapter_path = Path(index["holdoutAdapter"])
    require(file_digest(adapter_path) == frozen["holdoutAdapterSha256"], "HOLDOUT_ADAPTER_CHANGED")
    adapter = module("aff_fastslow_independent_holdout", adapter_path)
    manifest, rows = adapter.load_frozen(
        Path(index["holdoutManifest"]), frozen["holdoutManifestSha256"])
    require(manifest == manifest_metadata(Path(index["holdoutManifest"]),
                                         frozen["holdoutManifestSha256"]), "HOLDOUT_MANIFEST_CHANGED")
    require(set(rows) == {"A", "B", "probabilityMean"}, "HOLDOUT_ROW_KEYS")
    families = set(manifest["families"])
    for name, count in (("A", 48), ("B", 48), ("probabilityMean", 24)):
        require(len(rows[name]) == count, "HOLDOUT_ROW_COUNT")
        expected = {(f, r) for f in families
                    for r in ((1, -1) if name == "probabilityMean" else range(4))}
        actual = [(r["family"], r["replicate"]) for r in rows[name]]
        require(len(actual) == len(set(actual)) and set(actual) == expected, "HOLDOUT_IDENTITIES")
    write_json(run / "holdout-access.json", {
        "afterSelectionsSha256": file_digest(run / "selections.json"),
        "optimizerUpdatesBeforeAccess": 864, "selectedArms": selection["arms"],
        "manifestSha256": frozen["holdoutManifestSha256"], "adapterSha256": frozen["holdoutAdapterSha256"],
        "openedOnlyAfterSelections": True})
    return adapter, manifest, rows


@torch.no_grad()
def evaluate_holdout(run, arm, model, report, adapter, manifest, rows, device, deadline):
    directory = run / arm / "holdout"
    directory.mkdir()
    batches = {n: e.pack(rows[n], device) for n in rows}
    outputs, receipts = {}, {}
    model.to(device)
    with (directory / "progress.jsonl").open("xb") as stream:
        for name in ("A", "B", "probabilityMean"):
            outputs[name], receipts[name] = persist_predictions(
                directory, arm, name, model, rows[name], batches[name],
                report["weightsSha256"], manifest["files"][name]["sha256"], deadline, stream)
    model.cpu()
    dev = {c: adapter.score_dev(*outputs[c], e.cpu_batch(batches[c]), rows[c], e) for c in ("A", "B")}
    records = e.response_records(outputs["probabilityMean"][0], rows["probabilityMean"])
    context = adapter.response_context(records, e)
    require(context["coverage"]["expectedCount"] == 48, "HOLDOUT_RESPONSE_DENOMINATOR")
    result = {"dev": dev, "probabilityMean": records, "response": context,
              "receipts": receipts, "optimizerUpdates": 0}
    # Paired raw differences keep family units for intervals rather than treating
    # replicas/frames as independent experimental units.
    family_metrics = {}
    for family in manifest["families"]:
        row = {"slowIae": [r["integralAbsoluteError"] for r in records
                          if r["family"] == family and r["scale"] == "slow"]}
        for cadence in ("A", "B"):
            indices = [i for i, r in enumerate(rows[cadence]) if r["family"] == family]
            p, q = (v[indices] for v in outputs[cadence])
            batch = e.cpu_batch(e.batch_from(batches[cadence], indices))
            subset = [rows[cadence][i] for i in indices]
            p7, _ = e.reference.mapped(p, q, subset)
            by_replica = {r["replicate"]: i for i, r in enumerate(subset)}
            metrics = e.level_metrics(p, q, batch)
            metrics["raw7NoiseTwinMse"] = float(
                (p7[by_replica[2], 8:] - p7[by_replica[3], 8:]).square().mean())
            row[cadence] = metrics
        family_metrics[str(family)] = row
    result["byFamily"] = family_metrics
    write_json(directory / "metrics.json", e.json_safe(result))
    return result


def paired_interval(values):
    require(len(values) == 12 and all(e.finite(v) for v in values), "PAIRED_FAMILY_COVERAGE")
    rng = random.Random(2026110901)
    draws = sorted(sum(values[rng.randrange(12)] for _ in range(12)) / 12 for _ in range(2000))
    return {"meanDifference": sum(values) / 12, "interval95": [draws[49], draws[1949]],
            "unit": "FAMILY", "families": 12, "resamples": 2000, "seed": 2026110901,
            "scope": "SINGLE_TRAINING_SEED_DESCRIPTIVE"}


def holdout_comparison(results, families):
    a, b = results["split"], results["connected"]
    gates, comparisons, intervals = {}, {}, {}
    for arm in k.ARMS:
        m = results[arm]
        gates[arm + "/responseCoverage"] = m["response"]["coverage"]["pass"]
        for c in ("A", "B"):
            row = m["dev"][c]
            gates[arm + "/" + c + "/coverage"] = (
                row["eventScalarCount"] == 67584 and row["quietScalarCount"] == 11520
                and row["raw7NoiseTwinScalarCount"] == 7392)
    for c in ("A", "B"):
        for key in ("level", "quiet", "event", "raw7NoiseTwinMse"):
            def metric(m):
                return m["dev"][c][key] if key == "raw7NoiseTwinMse" else m["dev"][c]["objective"][key]
            new, control = metric(a), metric(b)
            valid = all(e.finite(v) and v >= 0 for v in (new, control))
            name = c + "/" + key
            gates[name] = valid and new <= 1.05 * control
            comparisons[name] = {"split": new, "connected": control, "maximumRatio": 1.05}
            values = [a["byFamily"][str(f)][c][key] - b["byFamily"][str(f)][c][key] for f in families]
            intervals[name] = paired_interval(values) if all(e.finite(v) for v in values) else None
    slow = []
    for arm in ("split", "connected"):
        values = [r["integralAbsoluteError"] for r in results[arm]["probabilityMean"] if r["scale"] == "slow"]
        slow.append(sum(values) / 24 if len(values) == 24 and all(e.finite(v) for v in values) else None)
    gates["slowIae10Percent"] = all(e.finite(v) for v in slow) and slow[0] <= .9 * slow[1]
    gates["splitAll48Responses"] = a["response"]["pass"]
    differences = []
    for f in families:
        pair = [results[arm]["byFamily"][str(f)]["slowIae"] for arm in ("split", "connected")]
        if all(len(v) == 2 and all(e.finite(x) for x in v) for v in pair):
            differences.append(sum(pair[0]) / 2 - sum(pair[1]) / 2)
    intervals["slowIae"] = paired_interval(differences) if len(differences) == 12 else None
    return {"pass": all(gates.values()), "gates": gates, "slowIaeMeansSplitConnected": slow,
            "comparisons": comparisons, "pairedFamilyIntervals": intervals, "newHoldout": True}


def child_identity(process):
    identity = {"pid": process.pid, "parentPid": os.getpid(), "ownedPopenHandle": True}
    if os.name == "nt":
        from ctypes import wintypes
        creation, exit_time, kernel_time, user_time = (wintypes.FILETIME() for _ in range(4))
        fn = ctypes.windll.kernel32.GetProcessTimes
        fn.argtypes = [wintypes.HANDLE] + [ctypes.POINTER(wintypes.FILETIME)] * 4
        fn.restype = wintypes.BOOL
        require(bool(fn(wintypes.HANDLE(int(process._handle)), ctypes.byref(creation),
                        ctypes.byref(exit_time), ctypes.byref(kernel_time), ctypes.byref(user_time))),
                "CHILD_BIRTH_QUERY")
        identity["creationFiletime100ns"] = (creation.dwHighDateTime << 32) | creation.dwLowDateTime
    else:
        stat_path = Path("/proc") / str(process.pid) / "stat"
        require(stat_path.is_file(), "CHILD_BIRTH_QUERY_UNAVAILABLE")
        identity["procStartTicks"] = stat_path.read_text().rsplit(")", 1)[1].split()[19]
    return identity


@torch.no_grad()
def cold_worker(run, deadline, parent_pid):
    observed_start = time.time_ns()
    require(os.getppid() == parent_pid and os.getpid() != parent_pid, "DIRECT_CHILD_REQUIRED")
    check_temp_binding()
    index, frozen = read_json(run / "INDEX.json"), read_json(run / "plan.json")
    require(sources() == frozen["sourceSha256"], "COLD_SOURCE_CHANGED")
    e.configure("cpu", k.SEED)
    rows = [json.loads(line) for line in old.pinned_bytes(
        run / "dev-A.jsonl", old.INPUTS["dev-A"][1]).splitlines()]
    reports, result = {}, {}
    for arm in k.ARMS:
        remaining(deadline)
        info = read_json(run / arm / "training-report.json")
        reports[arm] = info
        model, _ = k.load_model(run / arm / "selected", info["weightsSha256"], arm)
        model.execution_deadline = deadline
        initial, _ = k.load_model(run / arm / "initial", info["initialWeightsSha256"], arm)
        final, _ = k.load_model(run / arm / "final", info["finalWeightsSha256"], arm)
        ref = read_json(run / arm / "cpu-reference.json")
        require(ref["weightsSha256"] == info["weightsSha256"], "COLD_REFERENCE_BINDING")
        count = counters()
        values = e.rollout(model, e.pack(rows, "cpu"), deadline=deadline, counter=count)
        error = max(float((v - torch.tensor(ref[name])).abs().max())
                    for v, name in zip(values, ("eventPredictions", "quietPredictions")))
        plan_hash = digest(canonical(frozen))
        bindings = [
            e.prior.checkpoint_binding(run / arm / "selected", info["weightsSha256"],
                                       plan_hash, info["selectedEpoch"], info["selectedEpoch"] * 6),
            e.prior.checkpoint_binding(run / arm / "final", info["finalWeightsSha256"],
                                       plan_hash, 72, 432)]
        deltas = (k.delta_report(k.snapshot(initial), k.snapshot(model)) == info["delta"]
                  and k.delta_report(k.snapshot(initial), k.snapshot(final)) == info["finalDelta"])
        result[arm] = {"pass": error <= TOLERANCE and all(bindings) and deltas,
                       "maxAbs": error, "checkpointBindings": bindings, "deltaEqual": deltas,
                       "counter": count, "optimizerUpdates": 0}
    selected_gate(run, reports)
    remaining(deadline)
    write_json(run / "cold-report.json", {"pid": os.getpid(), "parentPid": parent_pid,
               "processObservedStartUnixNs": observed_start, "arms": result,
               "pass": all(v["pass"] for v in result.values()), "optimizerUpdates": 0})


def cold_read(run, deadline):
    remaining(deadline)
    executable, child_env = sys.executable, os.environ.copy()
    if os.name == "nt" and sys.prefix != sys.base_prefix:
        executable = sys._base_executable
        child_env["__PYVENV_LAUNCHER__"] = sys.executable
    command = [executable, "-X", "utf8", "-I", "-B", str(HERE / "experiment.py"), "cold", "--run-root", str(run),
               "--deadline", repr(deadline), "--parent-pid", str(os.getpid())]
    creationflags = subprocess.CREATE_NO_WINDOW if os.name == "nt" else 0
    with (run / "cold-stdout.log").open("xb") as stdout, (run / "cold-stderr.log").open("xb") as stderr:
        process = subprocess.Popen(command, cwd=ROOT, env=child_env,
                                   stdout=stdout, stderr=stderr, creationflags=creationflags)
        identity = None
        try:
            identity = child_identity(process)
            write_json(run / "cold-process-start.json", identity)
            code = process.wait(timeout=max(.001, deadline - time.monotonic()))
        except BaseException:
            if process.poll() is None and identity is not None:
                process.terminate()  # This exact owned handle, never PID/name enumeration.
                try:
                    process.wait(timeout=5)
                except subprocess.TimeoutExpired:
                    pass
            write_json(run / "cold-process-failure.json", {
                "identity": identity, "returncode": process.poll(),
                "cleanupIdentityProven": identity is not None,
                "physicalExitObserved": process.poll() is not None})
            raise
    write_json(run / "cold-process-exit.json", {**identity, "returncode": code,
               "physicalExitObserved": process.poll() is not None})
    require(code == 0 and process.poll() is not None, "COLD_CHILD_FAILED")
    report = read_json(run / "cold-report.json")
    require(report["pid"] == process.pid and report["parentPid"] == os.getpid(), "COLD_IDENTITY")
    remaining(deadline)
    return report


def execute(args):
    deadline = PROCESS_STARTED + MAX_SECONDS
    check_temp_binding()
    run = external_path(args.run_root)
    require(run.is_dir() and not (run / "INDEX.json").exists()
            and not any(run.iterdir()), "FRESH_EMPTY_RUN_DIRECTORY")
    paths = {n: Path(v).resolve() for n, v in {
        "originalRun": args.original_inputs, "referenceRoot": args.reference_root,
        "historyRun": args.history_run, "holdoutManifest": args.holdout_manifest,
        "holdoutAdapter": args.holdout_adapter}.items()}
    old.independent_roots(run, paths["originalRun"], paths["referenceRoot"],
                          paths["historyRun"], paths["holdoutManifest"].parent)
    require(sha(args.holdout_adapter_sha256)
            and file_digest(paths["holdoutAdapter"]) == args.holdout_adapter_sha256,
            "HOLDOUT_ADAPTER_PIN")
    metadata = manifest_metadata(paths["holdoutManifest"], args.holdout_sha256)
    provenance = frozen_source(args.protocol_commit)
    frozen = make_plan(args.device, provenance, args.holdout_sha256, args.holdout_adapter_sha256)
    index = {"format": SCOPE, "pid": os.getpid(), "processObservedStartUnixNs": time.time_ns(),
             "createdUnixNs": time.time_ns(), "paths": "EXPLICIT_EXTERNAL_INPUTS",
             **{n: str(p) for n, p in paths.items()}, "tempRoot": os.environ["TMPDIR"]}
    write_json(run / "INDEX.json", index)
    write_json(run / "plan.json", frozen)
    budget = {"cap": 864, "attempted": 0, "completed": 0, "inflight": None}
    try:
        remaining(deadline)
        device = e.configure(args.device, k.SEED)
        write_json(run / "allocator-limit.json", e.gpu_allocator_limit(device))
        write_json(run / "environment.json", environment_record(torch, device))
        write_json(run / "initialization.json", initialization())
        rows, baselines = old.prepare_inputs(run, paths["originalRun"], paths["referenceRoot"],
                                            paths["historyRun"], deadline)
        train, dev = e.pack(rows["train-B"], device), e.pack(rows["dev-A"], device)
        reports, models = {}, {}
        for arm in k.ARMS:
            reports[arm], models[arm] = train_arm(run, arm, frozen, train, dev, deadline, budget)
        require(budget["attempted"] == budget["completed"] == 864 and budget["inflight"] is None,
                "TOTAL_UPDATE_BUDGET")
        write_json(run / "selections.json", {
            "sourceCommit": frozen["sourceCommit"], "protocolCommit": frozen["protocolCommit"],
            "planSha256": digest(canonical(frozen)),
            "inputManifestSha256": file_digest(run / "input-manifest.json"),
            "holdoutOpened": False, "arms": {a: {"epoch": reports[a]["selectedEpoch"],
                "weightsSha256": reports[a]["weightsSha256"]} for a in k.ARMS}})
        del train, dev
        original = {a: evaluate_original(run, a, models[a], reports[a], rows, baselines,
                                         device, deadline) for a in k.ARMS}
        adapter, held_manifest, held_rows = open_holdout(run, reports, index, frozen)
        require(metadata == held_manifest, "HOLDOUT_MANIFEST_CHANGED")
        held = {a: evaluate_holdout(run, a, models[a], reports[a], adapter, held_manifest,
                                    held_rows, device, deadline) for a in k.ARMS}
        new_effect = holdout_comparison(held, held_manifest["families"])
        cpu = cold_read(run, deadline)
        mechanics = {a: reports[a]["allTensorGroupsHadGradient"] and reports[a]["parityPass"]
                     and all(q["pass"] for q in original[a]["quietInsertion"].values())
                     and cpu["arms"][a]["pass"] for a in k.ARMS}
        original_pass = original["split"]["originalQuality"]["qualityPass"]
        h_effect = original["split"]["hMinimumEffect"]["effectMet"]
        remaining(deadline)
        require(sources() == frozen["sourceSha256"], "SOURCE_CHANGED_DURING_RUN")
        write_json(run / "result.json", e.json_safe({
            "format": SCOPE, "status": "NUMERICAL_RESULT_PENDING_ROOT_PHYSICAL_EXIT",
            "budget": budget, "mechanics": mechanics,
            "originalQualityByArm": {a: original[a]["originalQuality"] for a in k.ARMS},
            "hMinimumEffectByArm": {a: original[a]["hMinimumEffect"] for a in k.ARMS},
            "holdoutComparison": new_effect,
            "candidateQuality": "PASS" if all(mechanics.values()) and original_pass and h_effect
                                and new_effect["pass"] else "FAIL",
            "coldRead": cpu, "gpu": e.gpu_stats(device),
            "elapsedSecondsBeforeFinalWrite": time.monotonic() - PROCESS_STARTED,
            "parentPhysicalExit": "NOT_OBSERVABLE_BY_SELF_ROOT_SUPERVISOR_REQUIRED",
            "formalSealed": "NOT_RUN", "oldExperiments": "UNCHANGED",
            "oldModelForwards": 0, "oldOptimizerUpdates": 0}))
    except BaseException as error:
        write_json(run / "run-failure.json", {
            "status": "UNKNOWN_INFLIGHT" if budget["inflight"] else "FAILED_NO_RETRY",
            "type": type(error).__name__, "message": str(error)[:1024],
            "budget": budget, "elapsedSeconds": time.monotonic() - PROCESS_STARTED,
            "parentPhysicalExit": "NOT_OBSERVABLE_BY_SELF_ROOT_SUPERVISOR_REQUIRED",
            "holdoutOpened": (run / "holdout-access.json").exists()})
        raise


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    run = commands.add_parser("run")
    for name in ("run-root", "original-inputs", "reference-root", "history-run",
                 "holdout-manifest", "holdout-sha256", "holdout-adapter",
                 "holdout-adapter-sha256", "protocol-commit", "device"):
        run.add_argument("--" + name, required=True)
    cold = commands.add_parser("cold")
    cold.add_argument("--run-root", required=True)
    cold.add_argument("--deadline", type=float, required=True)
    cold.add_argument("--parent-pid", type=int, required=True)
    args = parser.parse_args()
    if args.command == "run":
        execute(args)
    else:
        cold_worker(external_path(args.run_root), args.deadline, args.parent_pid)


if __name__ == "__main__":
    main()
