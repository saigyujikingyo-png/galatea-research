"""AFF-CADENCE-1: finite paired developer mechanism; no sealed or host activation."""
from __future__ import annotations

import argparse
import importlib.util
import math
import os
from pathlib import Path
import subprocess
import sys
import time

PROCESS_STARTED = time.monotonic()
sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(HERE.parent / "affect-core"))
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
import torch
from model import (LeakyGRU, ObservationEquilibriumGRU, delta_report, export_model, install,
                   load_model, normalized, save_checkpoint, snapshot, write_checkpoint)
from protocol import (TENSOR_ORDER, canonical, check_temp_binding, digest, environment_record,
                      event_input, external_path, file_digest, read_json, require, write_json)
from train_worker import configure, golden, gpu_allocator_limit, gpu_stats


def module(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    result = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(result)
    return result


data = module("cadence_data", HERE / "data.py")
prior = module("cadence_prior_helpers", HERE.parent / "affect-observation-readout-1/experiment.py")
reference = prior.reference
level_loss, level_metrics = prior.level_loss, prior.level_metrics
ARMS = ("A", "B")
BASE = "263e50fcbbfed89a53c3d81c3afba0b65ab9e267"
ORIGINAL = "0c3b334597318a4428ccaba18d97e0b9cbf7a4353e4b62051fb5cadbfcf3c0c2"
MAX_SECONDS, PARITY_TOLERANCE, TS_TOLERANCE = 600, 2e-6, 2e-5


def source_hashes():
    paths = [HERE / n for n in ("PROTOCOL.md", "data.py", "experiment.py")]
    paths += [ROOT / "test/test-affect-cadence.py"]
    paths += [HERE.parent / "affect-observation-readout-1" / n for n in ("data.py", "experiment.py")]
    paths += [HERE.parent / "affect-core" / n for n in ("model.py", "protocol.py", "train_worker.py", "synthetic.py")]
    paths += [HERE.parent / "affect-dynamics-2" / n for n in ("data.py", "experiment.py")]
    paths += [HERE.parent / "affect-dynamics-20261105/data.py"]
    paths += [ROOT / "src" / n for n in ("affect-network.ts", "affect-output-dynamics.ts", "validation.ts")]
    return {p.relative_to(ROOT).as_posix(): file_digest(p) for p in paths}


def plan(device, learned_dir):
    require(device == "cpu" or (device.startswith("cuda:") and device[5:].isdigit()), "EXPLICIT_DEVICE")
    require(digest((ROOT / "src/affect-output-dynamics.ts").read_bytes().replace(b"\r\n", b"\n")) == reference.MAPPING_SHA256,
            "RAW7_MAPPING_CHANGED")
    return {"format": data.NAMESPACE, "base": BASE, "namespace": data.NAMESPACE, "seed": data.SEED,
            "arms": list(ARMS), "parameterCounts": {"A": 1121104, "B": 1121104}, "hiddenSize": 576,
            "families": {"train": list(data.TRAIN_FAMILIES), "dev": list(data.DEV_FAMILIES)},
            "eventsPerRow": 96, "replicas": 4, "burnIn": 8, "spanSeconds": [0, 1439],
            "quietPhysicalAnchors": list(data.ANCHORS), "burstLengths": list(data.BURST_LENGTHS),
            "epochs": 72, "selectionEpochs": [24, 48, 72], "batchSize": 16, "updatesPerArm": 432,
            "eventExposuresPerArm": 663552, "supervisedEventExposuresPerArm": 608256,
            "lr": 1e-4, "tauLr": .005, "loss": "0.75_EVENT_PLUS_0.25_QUIET",
            "selection": "COMMON_ORIGINAL_A_DEV_MIN_LP_EARLIEST_TIE", "device": device, "dtype": "float32",
            "threads": 1, "maxSeconds": MAX_SECONDS, "maxGpuAllocatorBytes": 2*1024**3,
            "learnedDir": learned_dir, "originalSha256": ORIGINAL, "sourceSha256": source_hashes(),
            "mechanismPrimary": {"distanceRatio": .8, "integralRatio": .8, "amplitudeErrorRatio": 1.},
            "primaryVersions": ["probabilityMean", "bernoulli"], "noiseReplicas": list(data.NOISE_REPLICAS),
            "pairwiseContextOnly": {"eventRatio": 1.05, "noiseTwinRatio": 1.05},
            "parityTolerance": PARITY_TOLERANCE, "typescriptTolerance": TS_TOLERANCE,
            "devUsedForSelection": True, "formalSealed": "NOT_RUN_NO_READER"}


def row_pairs(row):
    result = []
    for hi, horizon in enumerate(data.HORIZONS):
        pairs = data.event_pairs(row, horizon)
        pairs += [(anchor, len(row["events"])+q*len(data.HORIZONS)+hi) for q, anchor in enumerate(row["quietIndices"])
                  if anchor >= row["burnIn"] and not row["events"][anchor].get("reset", False)]
        result.append(pairs)
    return result


def batch_from(packed, indices):
    result = {k: packed[k][indices] for k in ("x", "dt", "reset", "y", "qy", "quietIndex")}
    result.update(burnIn=packed["burnIn"], rowPairs=[packed["rowPairs"][i] for i in indices],
                  quietIndexRows=[packed["quietIndexRows"][i] for i in indices])
    result["captureAt"] = {i: [q for q in range(result["quietIndex"].shape[1]) if any(row[q] == i for row in result["quietIndexRows"])]
                           for i in sorted({v for row in result["quietIndexRows"] for v in row})}
    result["pairs"] = [torch.tensor([(r, a, b) for r, ps in enumerate(result["rowPairs"]) for a, b in ps[h]],
                                    dtype=torch.long, device=result["x"].device).reshape(-1, 3) for h in range(len(data.HORIZONS))]
    return result


def pack(rows, device):
    require(rows and len({len(r["events"]) for r in rows}) == 1 and len({len(r["quietIndices"]) for r in rows}) == 1 and
            len({r["burnIn"] for r in rows}) == 1, "BATCH_SHAPES")
    for row in rows:
        require(row["quietIndices"] == sorted(set(row["quietIndices"])) and
                all(0 <= i < len(row["events"]) for i in row["quietIndices"]), "ROW_QUIET_INDICES")
    result = {"x": torch.tensor([[event_input(e) for e in r["events"]] for r in rows], dtype=torch.float32, device=device),
              "dt": torch.tensor([[e["elapsedMs"] for e in r["events"]] for r in rows], dtype=torch.float32, device=device),
              "reset": torch.tensor([[e.get("reset", False) for e in r["events"]] for r in rows], dtype=torch.bool, device=device),
              "y": torch.tensor([r["targets"] for r in rows], dtype=torch.float32, device=device),
              "qy": torch.tensor([r["quietTargets"] for r in rows], dtype=torch.float32, device=device),
              "quietIndex": torch.tensor([r["quietIndices"] for r in rows], dtype=torch.long, device=device),
              "quietIndexRows": [r["quietIndices"] for r in rows], "rowPairs": [row_pairs(r) for r in rows], "burnIn": rows[0]["burnIn"]}
    return batch_from(result, list(range(len(rows))))


def cpu_batch(batch):
    result = {**batch, **{k: batch[k].cpu() for k in ("x", "dt", "reset", "y", "qy", "quietIndex")}}
    return batch_from(result, list(range(len(result["x"]))))


def count(counter, kind, rows):
    if counter is not None:
        counter[kind+"Calls"] += 1
        counter[kind+"Rows"] += rows


def capture(mask, current, previous):
    if isinstance(current, torch.Tensor):
        return torch.where(mask[:, None], current, previous)
    return type(current)(*(torch.where(mask[:, None], a, b) for a, b in zip(current, previous)))


def event_forward(model, batch, counter=None):
    state = model.initial(len(batch["x"]))
    anchors = [state.clone() for _ in range(batch["quietIndex"].shape[1])]
    predictions = []
    for i in range(batch["x"].shape[1]):
        state = prior.reset_state(state, batch["reset"][:, i])
        predicted, state = model.step(batch["x"][:, i], state, batch["dt"][:, i])
        predictions.append(normalized(predicted))
        count(counter, "event", len(predicted))
        for q in batch["captureAt"].get(i, ()):
            anchors[q] = capture(batch["quietIndex"][:, q] == i, state, anchors[q])
    return torch.stack(predictions, 1), anchors


def forward(model, batch, counter=None):
    prediction, anchors = event_forward(model, batch, counter)
    quiet, zero = [], torch.zeros_like(batch["x"][:, 0])
    for state in anchors:
        branches = []
        for seconds in data.HORIZONS:
            value, _ = model.step(zero, state.clone(), batch["dt"].new_full((len(zero),), seconds*1000), event=False)
            branches.append(normalized(value)); count(counter, "quiet", len(value))
        quiet.append(torch.stack(branches, 1))
    return prediction, torch.stack(quiet, 1)


@torch.no_grad()
def rollout(model, packed, batch_size=16, counter=None, deadline=None):
    values = []
    for start in range(0, len(packed["x"]), batch_size):
        require(deadline is None or time.monotonic() < deadline, "RUN_TIME_BUDGET")
        values.append(forward(model, batch_from(packed, list(range(start, min(start+batch_size, len(packed["x"]))))), counter))
    return tuple(torch.cat([v[j] for v in values]) for j in (0, 1))


def training_start(original):
    require(tuple(original) == TENSOR_ORDER, "ORIGINAL_ZERO_EQUILIBRIUM_ONLY")
    size, rng = original["tau_ms"].numel(), torch.get_rng_state()
    try:
        torch.random.default_generator.manual_seed(data.SEED+size)
        model = ObservationEquilibriumGRU(size)
    finally:
        torch.set_rng_state(rng)
    tensors = {**snapshot(model), **{k: v.clone() for k, v in original.items()}}
    install(model, tensors)
    with torch.no_grad():
        model.log_tau_offset.copy_(torch.log(tensors["tau_ms"]/model.base_tau_ms))
        model.imported_tau_ms = model.base_tau_ms.new_empty(0)
        model.project_tau()
    return model.requires_grad_(True).train()


def train_arm(run, frozen, device, arm, initial, train, dev, deadline):
    require(arm in ARMS, "TRAINED_ARM")
    model = training_start(initial).to(device)
    first = snapshot(model)
    initial_manifest = export_model(run / (arm+"-initial"), model, first)
    optimizer = torch.optim.Adam([
        {"params": [p for n, p in model.named_parameters() if n != "log_tau_offset"], "lr": frozen["lr"]},
        {"params": [model.log_tau_offset], "lr": frozen["tauLr"]}], betas=(.9, .999), eps=1e-8,
        weight_decay=0, foreach=False, fused=False)
    gradients = {n: {"nonzero": False, "maxAbs": 0.} for n, _ in model.named_parameters()}
    best, updates, exposures, supervised, curves = None, 0, 0, 0, []
    started = time.monotonic()
    try:
        with (run / (arm+"-updates.jsonl")).open("xb") as stream:
            for epoch in range(1, frozen["epochs"]+1):
                order = torch.randperm(len(train["x"]), generator=torch.Generator().manual_seed(data.SEED+epoch)).tolist()
                order_hash, losses = digest(canonical(order)), []
                for start in range(0, len(order), frozen["batchSize"]):
                    require(time.monotonic() < deadline, "RUN_TIME_BUDGET")
                    batch = batch_from(train, order[start:start+frozen["batchSize"]])
                    optimizer.zero_grad(set_to_none=True)
                    loss = level_loss(*forward(model, batch), batch)["level"]
                    require(bool(torch.isfinite(loss)), "NONFINITE_LOSS")
                    loss.backward()
                    for name, parameter in model.named_parameters():
                        require(parameter.grad is not None and bool(torch.isfinite(parameter.grad).all()), "INVALID_GRADIENT")
                        magnitude = float(parameter.grad.abs().max())
                        gradients[name]["nonzero"] |= magnitude > 0
                        gradients[name]["maxAbs"] = max(gradients[name]["maxAbs"], magnitude)
                    torch.nn.utils.clip_grad_norm_(model.parameters(), 1., error_if_nonfinite=True)
                    optimizer.step()
                    updates += 1
                    model.project_tau()
                    exposures += batch["x"].shape[0]*batch["x"].shape[1]
                    supervised += batch["x"].shape[0]*(batch["x"].shape[1]-batch["burnIn"])
                    losses.append(float(loss.detach()))
                    finite = all(bool(torch.isfinite(p).all()) for p in model.parameters())
                    stream.write(canonical({"epoch": epoch, "updates": updates, "shuffleSha256": order_hash,
                        "preUpdateLoss": losses[-1], "parametersFinite": finite, "eventExposures": exposures,
                        "supervisedEventExposures": supervised, "gradients": gradients})+b"\n")
                    stream.flush()
                    require(finite, "NONFINITE_PARAMETER")
                entry = {"epoch": epoch, "updates": updates, "shuffleSha256": order_hash, "onlineObjective": sum(losses)/len(losses)}
                if epoch in frozen["selectionEpochs"]:
                    predicted = rollout(model, dev, deadline=deadline)
                    entry["dev"] = level_metrics(*predicted, dev)
                    if best is None or entry["dev"]["level"] < best["metrics"]["level"]:
                        best = {"epoch": epoch, "metrics": entry["dev"], "weights": snapshot(model),
                                "predictions": tuple(v.cpu() for v in predicted),
                                "checkpoint": save_checkpoint(run, model, optimizer, epoch, digest(canonical(frozen)))}
                curves.append(entry)
                print(canonical({"arm": arm, **entry}).decode(), flush=True)
    except BaseException as error:
        write_json(run / (arm+"-failure.json"), {"updates": updates, "eventExposures": exposures,
            "supervisedEventExposures": supervised, "gradients": gradients, "curve": curves,
            "type": type(error).__name__, "message": str(error)[:512]})
        try:
            partial = run / (arm+"-partial")
            manifest = export_model(partial, model, snapshot(model))
            write_checkpoint(partial, save_checkpoint(run, model, optimizer, len(curves), digest(canonical(frozen))), manifest["weightsSha256"])
        except Exception as save_error:
            write_json(run / (arm+"-partial-save-failure.json"), {"type": type(save_error).__name__, "message": str(save_error)[:512]})
        raise
    require(best is not None and updates == frozen["updatesPerArm"], "UPDATE_COUNT")
    require(exposures == frozen["eventExposuresPerArm"] and supervised == frozen["supervisedEventExposuresPerArm"], "EXPOSURE_COUNT")
    final = snapshot(model)
    final_manifest = export_model(run / (arm+"-final"), model, final)
    write_checkpoint(run / (arm+"-final"), save_checkpoint(run, model, optimizer, frozen["epochs"], digest(canonical(frozen))), final_manifest["weightsSha256"])
    selected_manifest = export_model(run / arm, model, best["weights"])
    write_checkpoint(run / arm, best["checkpoint"], selected_manifest["weightsSha256"])
    selected, _ = load_model(run / arm, selected_manifest["weightsSha256"])
    predictions = rollout(selected, cpu_batch(dev), deadline=deadline)
    parity = max(float((a-b).abs().max()) for a, b in zip(predictions, best["predictions"]))
    for label, values in (("selected-device", best["predictions"]), ("cpu", predictions)):
        write_json(run / arm / (label+"-reference.json"), {"weightsSha256": selected_manifest["weightsSha256"],
                   "eventPredictions": values[0].tolist(), "quietPredictions": values[1].tolist()})
    changes, final_changes = delta_report(first, best["weights"]), delta_report(first, final)
    result = {"weightsSha256": selected_manifest["weightsSha256"], "initialWeightsSha256": initial_manifest["weightsSha256"],
        "finalWeightsSha256": final_manifest["weightsSha256"], "selectedEpoch": best["epoch"], "updates": updates,
        "eventExposures": exposures, "supervisedEventExposures": supervised, "gradients": gradients,
        "delta": changes, "finalDelta": final_changes, "allTrainableGroupsHadGradient": all(v["nonzero"] for v in gradients.values()),
        "updateScopeValid": all(v["changedElements"] > 0 for d in (changes, final_changes) for v in d.values()),
        "parameterCount": sum(p.numel() for p in model.parameters()), "selectedDeviceCpuMaxAbs": parity,
        "parityPassed": parity <= PARITY_TOLERANCE, "selectedDev": best["metrics"], "trainingCurve": curves,
        "selectionInput": "COMMON_ORIGINAL_A_DEV", "elapsedSeconds": time.monotonic()-started, "gpu": gpu_stats(device)}
    write_json(run / (arm+"-report.json"), result)
    return result, selected


def finite(value):
    return type(value) in (int, float) and math.isfinite(value)


def absolute_crossing_distance(record):
    predicted, oracle = record.get("t50SampleBracket"), record.get("oracleT50SampleBracket")
    if not isinstance(predicted, dict) or not isinstance(oracle, dict):
        return None
    values = [b.get(k) for b in (predicted, oracle) for k in ("lowerSeconds", "upperSeconds")]
    if not all(finite(v) for v in values):
        return None
    pl, pu, ol, ou = values
    if min(values) < 0 or pl > pu or ol > ou:
        return None
    return max(ol-pu, pl-ou, 0.)


def response_identity(record, bernoulli):
    key = (record.get("family"), record.get("direction"))
    return key+(record.get("noiseReplica"),) if bernoulli else key


def complete_stat(values, expected, coverage):
    good = [v for v in values if finite(v)]
    numerator = sum(good)
    complete = coverage and len(values) == expected and len(good) == expected
    return {"numerator": numerator, "expectedCount": expected, "actualCount": len(values), "finiteCount": len(good),
            "missingCount": sum(v is None for v in values)+max(0, expected-len(values)),
            "nonfiniteCount": sum(v is not None and not finite(v) for v in values),
            "mean": numerator/expected if complete else None, "complete": complete}


def mechanism_decision(metrics):
    versions, gates, coverage_gates = {}, {}, {}
    for version, bernoulli in (("probabilityMean", False), ("bernoulli", True)):
        expected = [(f, d, n) if bernoulli else (f, d) for f in data.DEV_FAMILIES for d in (1, -1)
                    for n in (data.NOISE_REPLICAS if bernoulli else (None,))]
        arms, keyed = {}, {}
        for arm in ARMS:
            rows = [r for r in metrics[arm][version] if r.get("scale") == "slow"]
            identities = [response_identity(r, bernoulli) for r in rows]
            unique = len(identities) == len(expected) and set(identities) == set(expected)
            values = [{"distance": absolute_crossing_distance(r), "integral": r.get("integralAbsoluteError"),
                       "amplitudeError": abs(r["amplitudeRatio"]-1) if finite(r.get("amplitudeRatio")) else r.get("amplitudeRatio")}
                      for r in rows]
            valid = unique and all(all(finite(v) and v >= 0 for v in row.values()) for row in values)
            arms[arm] = {"coveragePass": valid, "uniqueIdentityCoverage": unique, "expectedCount": len(expected),
                         "actualCount": len(rows), "missingCrossingCount": sum(v["distance"] is None for v in values),
                         "invalidRecordIndices": [i for i, v in enumerate(values) if not all(finite(x) and x >= 0 for x in v.values())],
                         "statistics": {key: complete_stat([v[key] for v in values], len(expected), valid)
                                        for key in ("distance", "integral", "amplitudeError")}}
            keyed[arm] = {identity: [v for k, v in zip(identities, values) if k == identity] for identity in expected}
        coverage_gates[version] = all(arms[a]["coveragePass"] for a in ARMS)
        comparisons = {}
        for key, ratio in (("distance", .8), ("integral", .8), ("amplitudeError", 1.)):
            a, b = (arms[arm]["statistics"][key]["mean"] for arm in ARMS)
            passed = finite(a) and finite(b) and b <= ratio*a
            gates[version+"_"+key] = passed
            comparisons[key] = {"A": a, "B": b, "ratio": ratio, "threshold": ratio*a if finite(a) else None, "pass": passed}
        paired = []
        for key in expected:
            a, b = (keyed[arm][key][0] if len(keyed[arm][key]) == 1 else None for arm in ARMS)
            def safe(value):
                return None if value is None else {k: v if finite(v) else None for k, v in value.items()}
            paired.append({"family": key[0], "direction": key[1], "noiseReplica": key[2] if bernoulli else None,
                           "A": safe(a), "B": safe(b), "BminusA": {name: b[name]-a[name] if a is not None and b is not None and
                           finite(a[name]) and finite(b[name]) else None for name in ("distance", "integral", "amplitudeError")}})
        versions[version] = {"arms": arms, "comparisons": comparisons, "paired": paired}
    return {"mechanismPass": all(gates.values()) and all(coverage_gates.values()), "numericGates": gates,
            "coverageGates": coverage_gates, "versions": versions, "devUsedForSelection": True,
            "meaning": "DEVELOPER_CADENCE_MECHANISM_NOT_EZO_QUALITY_OR_FORMAL_ACCEPTANCE"}


def response_records(predictions, rows, bernoulli=False):
    require(len(predictions) == len(rows), "RESPONSE_ROW_COUNT")
    records = reference.response_metrics(predictions, rows)
    require(len(records) == 2*len(rows), "RESPONSE_SCALE_COUNT")
    if bernoulli:
        for i, record in enumerate(records):
            record.update(noiseReplica=rows[i//2]["noiseReplica"], noiseSeedSha256=rows[i//2]["noiseSeedSha256"])
    return records


def response_context(records):
    expected = {(f, d, s) for f in data.DEV_FAMILIES for d in (1, -1) for s in ("fast", "slow")}
    keys = [(r["family"], r["direction"], r["scale"]) for r in records]
    checks = [{**r, **prior.response_bounds(r)} for r in records]
    return {"scope": "ORIGINAL_48_GROUP_DIAGNOSTIC_NOT_MECHANISM_PRIMARY", "groups": checks,
            "pass": len(keys) == len(expected) and set(keys) == expected and all(r["pass"] for r in checks)}


def noise_dispersion(records):
    groups = []
    for family in data.DEV_FAMILIES:
        for direction in (1, -1):
            for scale in ("fast", "slow"):
                rows = [r for r in records if (r["family"], r["direction"], r["scale"]) == (family, direction, scale)]
                groups.append({"family": family, "direction": direction, "scale": scale, "count": len(rows),
                    "noiseReplicas": [r["noiseReplica"] for r in rows],
                    "missingCrossingCount": sum(r["t50SampleBracket"] is None or r["oracleT50SampleBracket"] is None for r in rows),
                    "statistics": {k: prior.dispersion([prior.metric_value(r, k) for r in rows]) for k in prior.RESPONSE_NUMERIC_FIELDS}})
    return groups


@torch.no_grad()
def quiet_insertion(model, batch, counter):
    _, anchors = event_forward(model, batch, counter)
    zero, output_error, parts, endpoints = torch.zeros_like(batch["x"][:, 0]), 0., {"h": 0., "mu": 0., "s": 0.}, 0
    for state in anchors:
        for seconds in data.HORIZONS:
            dt = batch["dt"].new_full((len(zero),), seconds*1000)
            once, whole = model.step(zero, state.clone(), dt, event=False); count(counter, "quiet", len(zero))
            split_state = state.clone()
            for _ in range(4):
                split, split_state = model.step(zero, split_state, dt/4, event=False); count(counter, "quiet", len(zero))
            output_error = max(output_error, float((normalized(once)-normalized(split)).abs().max()))
            for name in parts:
                parts[name] = max(parts[name], float((getattr(whole, name)-getattr(split_state, name)).abs().max()))
            endpoints += len(zero)
    return {"pass": max(output_error, *parts.values()) <= PARITY_TOLERANCE, "endpoints": endpoints,
            "maxNormalizedOutputError": output_error, "maxErrorByStatePart": parts, "tolerance": PARITY_TOLERANCE}


def all_rows():
    return {"train-A": data.dataset("train", "A"), "train-B": data.dataset("train", "B"), "dev": data.dataset("dev", "A"),
            "probabilityMean": data.response_rows(), "bernoulli": data.bernoulli_response_rows(),
            "history": data.history_rows(), "sparse": data.sparse_response_rows()}


def freeze_inputs(run, rows):
    ids = [[(r["family"], r["replicate"]) for r in rows["train-"+arm]] for arm in ARMS]
    require(ids[0] == ids[1], "PAIRED_TRAIN_IDENTITIES")
    require(all(a["quietTargets"] == b["quietTargets"] for a, b in zip(rows["train-A"], rows["train-B"])), "SHARED_QUIET_TRUTH")
    pins = {}
    for name, values in rows.items():
        path = run / (name+".jsonl")
        with path.open("xb") as handle:
            for row in values:
                handle.write(canonical(row)+b"\n")
        pins[name] = {"sha256": file_digest(path), "rowCount": len(values),
                      "rowSha256": [digest(canonical(row)) for row in values]}
    write_json(run / "input-manifest.json", {"beforeOptimizerUpdates": 0, "namespace": data.NAMESPACE, "seed": data.SEED,
               "sameTrainIdentities": True, "sharedOriginalDev": True, "sharedEvaluationInputs": True, "files": pins})
    return pins


def summarize(outputs, rows, batches):
    metrics = {}
    for arm, splits in outputs.items():
        p, q = splits["dev"]
        p7, q7 = reference.mapped(p, q, rows["dev"])
        y7, qy7 = reference.mapped(batches["dev"]["y"], batches["dev"]["qy"], rows["dev"])
        twins = [(p7[i+2, data.BURN_IN:]-p7[i+3, data.BURN_IN:]).square() for i in range(0, len(rows["dev"]), 4)]
        response = response_records(splits["probabilityMean"][0], rows["probabilityMean"])
        noisy = response_records(splits["bernoulli"][0], rows["bernoulli"], True)
        density = []
        for i, row in enumerate(rows["sparse"]):
            by_time = {t: k for k, t in enumerate(rows["probabilityMean"][i]["timesSeconds"])}
            density.append(splits["sparse"][0][i]-splits["probabilityMean"][0][i, [by_time[t] for t in row["timesSeconds"]]])
        differences = torch.cat(density)
        metrics[arm] = {"objective": level_metrics(p, q, batches["dev"]), "visibility": prior.strata(p, q, batches["dev"], rows["dev"]),
            "raw16Normalized": reference.curve_stats(p, batches["dev"]["y"], rows["dev"]), "raw7": reference.curve_stats(p7, y7, rows["dev"]),
            "raw16DeltaByHorizon": reference.physical_errors(p.double(), q.double(), batches["dev"]["y"].double(), batches["dev"]["qy"].double(), batches["dev"]),
            "raw7DeltaByHorizon": reference.physical_errors(p7, q7, y7, qy7, batches["dev"]),
            "raw7NoiseTwinMse": float(torch.stack(twins).mean()), "raw7NoiseTwinScalarCount": sum(v.numel() for v in twins),
            "raw7NoiseTwinScope": "SHARED_DEV_REPLICAS_2_3_POST_PREFIX_ONLY", "probabilityMean": response, "bernoulli": noisy,
            "originalResponseContext": response_context(response), "bernoulliDispersion": noise_dispersion(noisy),
            "history": reference.history_metrics(splits["history"][0], rows["history"]),
            "observationDensity": {"commonScalarCount": differences.numel(), "mse": float(differences.double().square().mean()),
                "maxAbs": float(differences.abs().max()), "equalInformation": False, "equalityGate": "NONE"}}
    return metrics


def pairwise_context(metrics):
    result = {"scope": "DIAGNOSTICS_ONLY_NOT_MECHANISM_PRIMARY"}
    for name in ("event", "raw7NoiseTwinMse"):
        values = {a: metrics[a]["objective"]["event"] if name == "event" else metrics[a][name] for a in ARMS}
        result[name] = {**values, "ratio": 1.05, "threshold": 1.05*values["A"], "pass": values["B"] <= 1.05*values["A"]}
    return result


def evaluate(run, models, rows, device, deadline):
    evaluation_rows = {k: rows[k] for k in ("dev", "probabilityMean", "bernoulli", "history", "sparse")}
    batches = {name: pack(value, device) for name, value in evaluation_rows.items()}
    outputs, counters, insertion = {}, {}, {}
    with (run / "evaluation-progress.jsonl").open("xb") as progress:
        for arm, model in models.items():
            model.to(device)
            outputs[arm], counters[arm] = {}, {}
            for name, batch in batches.items():
                counter = dict(eventCalls=0, eventRows=0, quietCalls=0, quietRows=0)
                outputs[arm][name] = tuple(v.cpu() for v in rollout(model, batch, counter=counter, deadline=deadline))
                counters[arm][name] = counter
                progress.write(canonical({"arm": arm, "completedSplit": name, **counter})+b"\n"); progress.flush()
            require(time.monotonic() < deadline, "RUN_TIME_BUDGET")
            counter = dict(eventCalls=0, eventRows=0, quietCalls=0, quietRows=0)
            insertion[arm] = quiet_insertion(model, batches["dev"], counter)
            counters[arm]["quietInsertion"] = counter
            model.cpu()
    write_json(run / "evaluation-counts.json", {"scope": "COMPLETED_EVALUATION_ONLY_EXCLUDES_SELECTION_RELOAD_GOLDEN", "device": str(device), "arms": counters})
    write_json(run / "quiet-insertion.json", insertion)
    with (run / "evaluation-traces.jsonl").open("xb") as handle:
        for arm, splits in outputs.items():
            for name, (p, q) in splits.items():
                p7, q7 = reference.mapped(p, q, evaluation_rows[name])
                for i, row in enumerate(evaluation_rows[name]):
                    require(time.monotonic() < deadline, "RUN_TIME_BUDGET")
                    handle.write(canonical({"arm": arm, "split": name, "family": row["family"], "replicate": row["replicate"],
                        "noiseReplica": row.get("noiseReplica"), "normalized16": p[i].tolist(), "quietNormalized16": q[i].tolist(),
                        "raw7": p7[i].tolist(), "quietRaw7": q7[i].tolist()})+b"\n")
    return summarize(outputs, evaluation_rows, {k: cpu_batch(v) for k, v in batches.items()}), insertion


def reload_arm(run, arm, info, batch, frozen, deadline):
    selected, _ = load_model(run / arm, info["weightsSha256"])
    first, _ = load_model(run / (arm+"-initial"), info["initialWeightsSha256"])
    final, _ = load_model(run / (arm+"-final"), info["finalWeightsSha256"])
    reference_values = read_json(run / arm / "cpu-reference.json")
    require(reference_values["weightsSha256"] == info["weightsSha256"], "REFERENCE_BINDING")
    errors = [float((v-torch.tensor(reference_values[k])).abs().max()) for v, k in
              zip(rollout(selected, batch, deadline=deadline), ("eventPredictions", "quietPredictions"))]
    selected_updates = info["updates"]*info["selectedEpoch"]//frozen["epochs"]
    ph = digest(canonical(frozen))
    selected_binding = prior.checkpoint_binding(run / arm, info["weightsSha256"], ph, info["selectedEpoch"], selected_updates)
    final_binding = prior.checkpoint_binding(run / (arm+"-final"), info["finalWeightsSha256"], ph, frozen["epochs"], info["updates"])
    deltas = delta_report(snapshot(first), snapshot(selected)) == info["delta"] and delta_report(snapshot(first), snapshot(final)) == info["finalDelta"]
    return {"pass": max(errors) <= PARITY_TOLERANCE and selected_binding and final_binding and deltas,
            "maxAbs": max(errors), "selectedCheckpointBinding": selected_binding, "finalCheckpointBinding": final_binding,
            "actualDeltasMatch": deltas, "selectedOptimizerUpdates": selected_updates, "finalOptimizerUpdates": info["updates"]}


def load_run(run):
    frozen = read_json(run / "run-plan.json")
    require(frozen == plan(frozen["device"], frozen["learnedDir"]), "PLAN_OR_SOURCE_CHANGED")
    return frozen


def worker(run, deadline):
    frozen = load_run(run)
    write_json(run / "worker-start.json", {"pid": os.getpid(), "status": "STARTED"})
    device = configure(frozen["device"], data.SEED)
    write_json(run / "allocator-limit.json", gpu_allocator_limit(device))
    original, _ = load_model(frozen["learnedDir"], ORIGINAL)
    require(type(original) is LeakyGRU and original.hidden_size == 576, "ORIGINAL_H576_ZERO_EQUILIBRIUM_ONLY")
    rows = all_rows()
    pins = freeze_inputs(run, rows)
    initial = snapshot(original)
    cpu_probe = pack(rows["dev"][:4], torch.device("cpu"))
    reference_predictions = rollout(original, cpu_probe, deadline=deadline-5)
    warm = {arm: max(float((a-b).abs().max()) for a, b in zip(reference_predictions,
            rollout(training_start(initial), cpu_probe, deadline=deadline-5))) for arm in ARMS}
    write_json(run / "warmstart.json", {"beforeOptimizerUpdates": 0, "maxAbs": warm, "tolerance": PARITY_TOLERANCE})
    require(all(v <= PARITY_TOLERANCE for v in warm.values()), "WARMSTART_MISMATCH_NO_UPDATES")
    dev, reports, models = pack(rows["dev"], device), {}, {}
    for arm in ARMS:
        reports[arm], models[arm] = train_arm(run, frozen, device, arm, initial, pack(rows["train-"+arm], device), dev, deadline-5)
        require(reports[arm]["parameterCount"] == frozen["parameterCounts"][arm], "PARAMETER_COUNT")
    require(reports["A"]["initialWeightsSha256"] == reports["B"]["initialWeightsSha256"], "PAIRED_INITIAL_TENSORS")
    require([r["shuffleSha256"] for r in reports["A"]["trainingCurve"]] == [r["shuffleSha256"] for r in reports["B"]["trainingCurve"]], "PAIRED_SHUFFLES")
    write_json(run / "training-evidence.json", {"arms": reports, "datasets": pins, "warmstart": warm,
               "mechanismStatus": "NOT_YET_EVALUATED", "gpu": gpu_stats(device)})
    metrics, insertion = evaluate(run, models, rows, device, deadline-5)
    for arm, model in models.items():
        write_json(run / arm / "golden.json", golden(model, reports[arm]["weightsSha256"], rows["dev"][0]))
    write_json(run / "training-report.json", {"format": data.NAMESPACE, "planSha256": digest(canonical(frozen)),
        "environment": environment_record(torch, device), "arms": reports, "datasets": pins, "warmstart": warm,
        "metrics": metrics, "mechanismDecision": mechanism_decision(metrics), "pairwiseContext": pairwise_context(metrics),
        "quietInsertion": insertion, "gpu": gpu_stats(device), "allocatorLimit": gpu_allocator_limit(device),
        "inputManifestSha256": file_digest(run / "input-manifest.json"), "countsSha256": file_digest(run / "evaluation-counts.json"),
        "tracesSha256": file_digest(run / "evaluation-traces.jsonl"), "devUsedForSelection": True,
        "priorEZOQualityFailures": "UNCHANGED", "formalSealed": "NOT_RUN", "typescriptParity": "NOT_RUN",
        "elapsedSeconds": time.monotonic()-PROCESS_STARTED})


def reload(run, deadline):
    frozen = load_run(run)
    configure("cpu", data.SEED)
    report = read_json(run / "training-report.json")
    require(report["planSha256"] == digest(canonical(frozen)), "REPORT_BINDING")
    for name, info in report["datasets"].items():
        require(file_digest(run / (name+".jsonl")) == info["sha256"], "INPUT_FILE_DRIFT")
    rows = data.dataset("dev", "A")
    require(digest(b"".join(canonical(r)+b"\n" for r in rows)) == report["datasets"]["dev"]["sha256"], "DEV_GENERATOR_DRIFT")
    batch = pack(rows, torch.device("cpu"))
    results = {arm: reload_arm(run, arm, report["arms"][arm], batch, frozen, deadline) for arm in ARMS}
    write_json(run / "reload-report.json", {"freshProcess": True, "pid": os.getpid(), "device": "cpu", "arms": results,
               "pass": all(v["pass"] for v in results.values()), "tolerance": PARITY_TOLERANCE})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    train = sub.add_parser("train")
    train.add_argument("--run-dir", required=True); train.add_argument("--device", required=True); train.add_argument("--learned-dir", required=True)
    for name in ("_worker", "reload"):
        phase = sub.add_parser(name); phase.add_argument("--run-dir", required=True); phase.add_argument("--deadline-monotonic", type=float, required=True)
    args = parser.parse_args(); check_temp_binding()
    run = external_path(args.run_dir)
    if args.command != "train":
        require(math.isfinite(args.deadline_monotonic), "FINITE_DEADLINE")
        return worker(run, args.deadline_monotonic) if args.command == "_worker" else reload(run, args.deadline_monotonic)
    frozen = plan(args.device, str(Path(args.learned_dir).resolve()))
    run.mkdir(); write_json(run / "INDEX.json", {"scope": data.NAMESPACE, "planSha256": digest(canonical(frozen))})
    write_json(run / "run-plan.json", frozen); (run / "temp").mkdir()
    environment = {**os.environ, **{key: str(run / "temp") for key in ("TEMP", "TMP", "TMPDIR")},
                   "PYTHONDONTWRITEBYTECODE": "1", "OMP_NUM_THREADS": "1", "MKL_NUM_THREADS": "1"}
    deadline = PROCESS_STARTED+MAX_SECONDS
    try:
        for phase in ("_worker", "reload"):
            remaining = deadline-time.monotonic(); require(remaining > 0, "RUN_TIME_BUDGET")
            child_env = dict(environment)
            if phase == "reload" or args.device == "cpu":
                child_env["CUDA_VISIBLE_DEVICES"] = "-1"
            with (run / (phase+".stdout.log")).open("xb") as out, (run / (phase+".stderr.log")).open("xb") as err:
                child = subprocess.run([sys.executable, "-I", "-B", str(Path(__file__)), phase, "--run-dir", str(run),
                                       "--deadline-monotonic", str(deadline)], env=child_env, stdin=subprocess.DEVNULL,
                                       stdout=out, stderr=err, timeout=remaining, check=False)
            require(child.returncode == 0, phase.upper()+"_FAILED")
        report, cpu = read_json(run / "training-report.json"), read_json(run / "reload-report.json")
        numeric = cpu["pass"] and all(v["parityPassed"] for v in report["arms"].values()) and all(v["pass"] for v in report["quietInsertion"].values())
        updates = all(v["allTrainableGroupsHadGradient"] and v["updateScopeValid"] for v in report["arms"].values())
        write_json(run / "stage-result.json", {"status": "COMPLETED" if numeric and updates else "REJECTED_NUMERICS_OR_UPDATES",
                   "numericalPass": numeric, "updateScopePass": updates, "mechanismPass": report["mechanismDecision"]["mechanismPass"],
                   "formalSealed": "NOT_RUN", "typescriptParity": "NOT_RUN", "elapsedSeconds": time.monotonic()-PROCESS_STARTED})
        require(numeric and updates, "NUMERIC_OR_UPDATE_REJECTION_METRICS_RETAINED")
    except BaseException as error:
        write_json(run / "failure.json", {"status": "FAILED_OR_UNKNOWN", "type": type(error).__name__, "message": str(error)[:512],
                   "elapsedSeconds": time.monotonic()-PROCESS_STARTED, "retry": "NONE"})
        raise


if __name__ == "__main__":
    main()
