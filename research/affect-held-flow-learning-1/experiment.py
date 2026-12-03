"""Fresh held-flow versus equilibrium learning; developer evidence, no sealed reader."""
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
from model import (EquilibriumGRU, HeldObservationFlow, ObservationEquilibriumGRU,
                   delta_report, export_model, load_model, normalized, save_checkpoint,
                   snapshot, write_checkpoint)
from protocol import (canonical, check_temp_binding, digest, environment_record, event_input,
                      external_path, file_digest, read_json, require, write_json)
from train_worker import configure, golden, gpu_allocator_limit, gpu_stats


def module(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    result = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(result)
    return result


data = module("held_learning_data", HERE / "data.py")
prior = module("held_learning_metrics", HERE.parent / "affect-observation-readout-1/experiment.py")
reference = prior.reference
level_loss, level_metrics = prior.level_loss, prior.level_metrics
ARMS = ("F", "O", "E")
BASE = "2a266401b4eec0f5b5c94ec7dea5b658e9f7ae5a"
MAX_SECONDS, PARITY_TOLERANCE, TS_TOLERANCE = 900, 2e-6, 2e-5


def source_hashes():
    paths = [HERE / n for n in ("PROTOCOL.md", "data.py", "experiment.py")]
    paths += [ROOT / "test/test-affect-held-flow-learning.py"]
    paths += [HERE.parent / "affect-observation-readout-1" / n for n in ("data.py", "experiment.py")]
    paths += [HERE.parent / "affect-core" / n for n in ("model.py", "protocol.py", "train_worker.py", "synthetic.py")]
    paths += [HERE.parent / "affect-dynamics-2" / n for n in ("data.py", "experiment.py")]
    paths += [HERE.parent / "affect-dynamics-20261105/data.py"]
    paths += [ROOT / "src" / n for n in ("affect-network.ts", "affect-output-dynamics.ts", "validation.ts")]
    return {p.relative_to(ROOT).as_posix(): file_digest(p) for p in paths}


def plan(device):
    require(device == "cpu" or (device.startswith("cuda:") and device[5:].isdigit()), "EXPLICIT_DEVICE")
    require(digest((ROOT / "src/affect-output-dynamics.ts").read_bytes().replace(b"\r\n", b"\n")) == reference.MAPPING_SHA256,
            "RAW7_MAPPING_CHANGED")
    return {"format": data.NAMESPACE, "base": BASE, "seed": data.SEED, "familyOrigin": data.FAMILY_ORIGIN,
        "arms": list(ARMS), "hiddenSizes": {"F": 600, "O": 576, "E": 576},
        "parameterCounts": {"F": 1120816, "O": 1121104, "E": 1120336},
        "initialization": "ISOLATED_CPU_RNG_SEED_EACH_NATIVE_CONSTRUCTOR_NO_ARTIFACT",
        "families": {"train": list(data.TRAIN_FAMILIES), "dev": list(data.DEV_FAMILIES)},
        "trainInput": "train-B", "selectionInput": "dev-A", "diagnosticDev": "dev-B",
        "eventsPerRow": 96, "replicas": 4, "burnIn": 8, "spanSeconds": [0, 1439],
        "quietPhysicalAnchors": list(data.ANCHORS), "quietHorizons": list(data.HORIZONS),
        "epochs": 72, "selectionEpochs": [24, 48, 72], "batchSize": 16, "updatesPerArm": 432,
        "totalUpdates": 1296, "eventExposuresPerArm": 663552, "supervisedEventExposuresPerArm": 608256,
        "lr": 1e-4, "tauLr": .005, "adam": {"betas": [.9, .999], "eps": 1e-8, "weightDecay": 0, "foreach": False, "fused": False},
        "tauLrParameters": {"F": "rate.bias", "O": "log_tau_offset", "E": "log_tau_offset"},
        "loss": "0.75_EVENT_PLUS_0.25_QUIET", "selection": "DEV_A_MIN_LP_EARLIEST_EXACT_TIE",
        "shuffle": "PRE_FROZEN_CPU_RANDPERM_SEED_PLUS_EPOCH", "device": device, "dtype": "float32", "threads": 1,
        "maxSeconds": MAX_SECONDS, "maxGpuAllocatorBytes": 2*1024**3, "sourceSha256": source_hashes(),
        "qualityRatios": {"level": .95, "quiet": .95, "event": 1.05, "raw7NoiseTwinMse": 1.05},
        "noiseReplicas": list(data.NOISE_REPLICAS), "bernoulliUse": "DIAGNOSTIC_ONLY_NULL_CROSSINGS_ALLOWED",
        "parityTolerance": PARITY_TOLERANCE, "typescriptTolerance": TS_TOLERANCE,
        "devUsedForSelection": True, "formalSealed": "NOT_RUN"}


def row_pairs(row):
    return [data.event_pairs(row, horizon) +
        [(anchor, len(row["events"])+q*len(data.HORIZONS)+hi) for q, anchor in enumerate(row["quietIndices"])
         if anchor >= row["burnIn"] and not row["events"][anchor].get("reset", False)]
        for hi, horizon in enumerate(data.HORIZONS)]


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
    require(rows and len({len(r["events"]) for r in rows}) == 1 and len({len(r["quietIndices"]) for r in rows}) == 1
            and len({r["burnIn"] for r in rows}) == 1, "BATCH_SHAPES")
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
    require(current._fields == previous._fields, "STATE_FIELDS")
    return type(current)(*(torch.where(mask.reshape((len(mask),)+(1,)*(a.ndim-1)), a, b)
                           for a, b in zip(current, previous)))


def event_forward(model, batch, counter=None):
    state = model.initial(len(batch["x"]))
    anchors = [state.clone() for _ in range(batch["quietIndex"].shape[1])]
    predictions = []
    for i in range(batch["x"].shape[1]):
        state = state.reset(batch["reset"][:, i])
        predicted, state = model.step(batch["x"][:, i], state, batch["dt"][:, i])
        predictions.append(normalized(predicted)); count(counter, "event", len(predicted))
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


def fresh_model(arm, hidden_size):
    require(arm in ARMS, "TRAINED_ARM")
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(data.SEED)
        model = {"F": HeldObservationFlow, "O": ObservationEquilibriumGRU, "E": EquilibriumGRU}[arm](hidden_size)
    require(all(p.requires_grad for p in model.parameters()), "NATIVE_TRAINABLE_PARAMETERS")
    return model.train()


def initialization_evidence(sizes):
    e, o, f = (fresh_model(a, sizes[a]) for a in ("E", "O", "F"))
    es, osnap = snapshot(e), snapshot(o)
    common = {name: torch.equal(value, osnap[name]) for name, value in es.items()}
    zero = {a: all(bool((getattr(m, n) == 0).all()) for n in
                  (("weight_mu", "state_mu", "bias_mu", "log_tau_offset", "weight_observation") if a == "O"
                   else ("weight_mu", "state_mu", "bias_mu", "log_tau_offset"))) for a, m in (("E", e), ("O", o))}
    empty = all(m.imported_tau_ms.numel() == 0 for m in (e, o))
    rate_zero = bool((f.rate.weight == 0).all())
    result = {"commonEOTensorsEqual": common, "zeroEOAdditions": zero, "emptyImportedTaus": empty,
        "FRateWeightZero": rate_zero, "FInitialTauSeconds": (1.+3599.*torch.sigmoid(f.rate.bias.detach())).tolist(),
        "EOInitialTauSeconds": (e.tau_ms().detach()/1000).tolist(), "beforeOptimizerUpdates": 0,
        "parameterCounts": {a: sum(p.numel() for p in m.parameters()) for a, m in (("F", f), ("O", o), ("E", e))}}
    result["pass"] = all(common.values()) and all(zero.values()) and empty and rate_zero
    return result


def optimizer_for(model, arm, frozen):
    special = "rate.bias" if arm == "F" else "log_tau_offset"
    parameters = dict(model.named_parameters())
    return torch.optim.Adam([{"params": [p for n, p in parameters.items() if n != special], "lr": frozen["lr"]},
        {"params": [parameters[special]], "lr": frozen["tauLr"]}], betas=(.9, .999), eps=1e-8,
        weight_decay=0, foreach=False, fused=False)


def begin_updates(run, cap):
    # Exclusive marker lives at the shared run root, not a fresh per-test directory.
    with (run / "optimizer-attempt.once").open("xb") as handle:
        handle.write(canonical({"hardCap": cap, "pid": os.getpid(), "automaticRetry": False}))
        handle.flush(); os.fsync(handle.fileno())
    return {"cap": cap, "attempted": 0, "completed": 0, "inflight": None}


def train_arm(run, frozen, device, arm, train, dev, deadline, budget):
    model = fresh_model(arm, frozen["hiddenSizes"][arm]).to(device)
    first = snapshot(model)
    initial_manifest = export_model(run / (arm+"-initial"), model, first)
    optimizer = optimizer_for(model, arm, frozen)
    shuffle = read_json(run / "shuffles.json")
    manifest = read_json(run / "input-manifest.json")
    require(file_digest(run / "shuffles.json") == manifest["shufflesSha256"] and
            shuffle["rowCount"] == len(train["x"]) and len(shuffle["epochs"]) == frozen["epochs"], "FROZEN_SHUFFLES")
    gradients = {n: {"nonzero": False, "maxAbs": 0.} for n, _ in model.named_parameters()}
    best, updates, exposures, supervised, curves = None, 0, 0, 0, []
    started = time.monotonic()
    try:
        with (run / (arm+"-updates.jsonl")).open("xb") as stream:
            def log(value):
                stream.write(canonical(value)+b"\n"); stream.flush(); os.fsync(stream.fileno())
            for epoch in range(1, frozen["epochs"]+1):
                order = shuffle["epochs"][epoch-1]["order"]
                require(sorted(order) == list(range(len(train["x"]))), "SHUFFLE_PERMUTATION")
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
                        magnitude = float(parameter.grad.detach().abs().max())
                        gradients[name]["nonzero"] |= magnitude > 0
                        gradients[name]["maxAbs"] = max(gradients[name]["maxAbs"], magnitude)
                    torch.nn.utils.clip_grad_norm_(model.parameters(), 1., error_if_nonfinite=True)
                    require(budget["inflight"] is None and budget["attempted"] < budget["cap"], "OPTIMIZER_CAP_OR_UNKNOWN")
                    budget["attempted"] += 1
                    budget["inflight"] = {"arm": arm, "nextArmUpdate": updates+1}
                    log({"phase": "BEFORE_OPTIMIZER", "updates": updates, "budget": budget, "epoch": epoch,
                         "shuffleSha256": order_hash})
                    optimizer.step()
                    updates += 1; budget["completed"] += 1; budget["inflight"] = None
                    exposures += batch["x"].shape[0]*batch["x"].shape[1]
                    supervised += batch["x"].shape[0]*(batch["x"].shape[1]-batch["burnIn"])
                    log({"phase": "AFTER_OPTIMIZER", "updates": updates, "budget": budget, "epoch": epoch,
                         "eventExposures": exposures, "supervisedEventExposures": supervised})
                    if arm != "F":
                        model.project_tau()
                    losses.append(float(loss.detach()))
                    require(all(bool(torch.isfinite(p).all()) for p in model.parameters()), "NONFINITE_PARAMETER")
                    log({"phase": "STEP_EVIDENCE", "updates": updates, "epoch": epoch, "preUpdateLoss": losses[-1],
                         "shuffleSha256": order_hash, "parametersFinite": True, "gradients": gradients})
                entry = {"epoch": epoch, "updates": updates, "shuffleSha256": order_hash, "onlineObjective": sum(losses)/len(losses)}
                if epoch in frozen["selectionEpochs"]:
                    predicted = rollout(model, dev, deadline=deadline)
                    entry["devA"] = level_metrics(*predicted, dev)
                    if best is None or entry["devA"]["level"] < best["metrics"]["level"]:
                        best = {"epoch": epoch, "metrics": entry["devA"], "weights": snapshot(model),
                            "predictions": tuple(v.cpu() for v in predicted),
                            "checkpoint": save_checkpoint(run, model, optimizer, epoch, digest(canonical(frozen)))}
                curves.append(entry)
                print(canonical({"arm": arm, **entry}).decode(), flush=True)
    except BaseException as error:
        write_json(run / (arm+"-failure.json"), {"updates": updates, "budget": budget, "eventExposures": exposures,
            "supervisedEventExposures": supervised, "gradients": gradients, "curve": curves,
            "status": "UNKNOWN_INFLIGHT" if budget["inflight"] else "FAILED_NO_RETRY",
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
        "parityPassed": parity <= PARITY_TOLERANCE, "selectedDevA": best["metrics"], "trainingCurve": curves,
        "selectionInput": "dev-A", "elapsedSeconds": time.monotonic()-started, "gpu": gpu_stats(device)}
    write_json(run / (arm+"-report.json"), result)
    model.cpu()
    return result, selected


def finite(value):
    return type(value) in (int, float) and math.isfinite(value)


def json_safe(value):
    if isinstance(value, dict):
        return {k: json_safe(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [json_safe(v) for v in value]
    return {"nonfinite": str(value)} if isinstance(value, float) and not math.isfinite(value) else value


def has_nonfinite(value):
    if isinstance(value, dict):
        return any(has_nonfinite(v) for v in value.values())
    if isinstance(value, (list, tuple)):
        return any(has_nonfinite(v) for v in value)
    return isinstance(value, float) and not math.isfinite(value)


def absolute_crossing_distance(record):
    predicted, oracle = record.get("t50SampleBracket"), record.get("oracleT50SampleBracket")
    if not isinstance(predicted, dict) or not isinstance(oracle, dict):
        return None
    values = [b.get(k) for b in (predicted, oracle) for k in ("lowerSeconds", "upperSeconds")]
    if not all(finite(v) for v in values):
        return None
    pl, pu, ol, ou = values
    return max(ol-pu, pl-ou, 0.) if min(values) >= 0 and pl <= pu and ol <= ou else None


def complete_stat(values, expected, coverage=True):
    valid = [v for v in values if finite(v)]
    complete = coverage and len(values) == expected and len(valid) == expected
    mean = sum(valid)/expected if complete else None
    return {"numerator": sum(valid), "expectedCount": expected, "actualCount": len(values), "finiteCount": len(valid),
        "nullCount": sum(v is None for v in values), "missingCount": max(0, expected-len(values)),
        "nonfiniteCount": sum(v is not None and not finite(v) for v in values), "complete": complete, "mean": mean,
        "populationStd": math.sqrt(sum((v-mean)**2 for v in valid)/expected) if complete else None,
        "min": min(valid) if complete else None, "max": max(valid) if complete else None}


def response_records(predictions, rows, bernoulli=False):
    require(len(predictions) == len(rows), "RESPONSE_ROW_COUNT")
    records = reference.response_metrics(predictions, rows)
    require(len(records) == 2*len(rows), "RESPONSE_SCALE_COUNT")
    for i, record in enumerate(records):
        distance = absolute_crossing_distance(record)
        predicted, oracle = record["t50SampleBracket"], record["oracleT50SampleBracket"]
        direction = ("MISSING" if distance is None else "EARLY" if predicted["upperSeconds"] < oracle["lowerSeconds"]
                     else "LATE" if predicted["lowerSeconds"] > oracle["upperSeconds"] else "OVERLAP")
        record.update(absoluteBracketDistance=distance, crossingDirection=direction,
            absoluteAmplitudeError=abs(record["amplitudeRatio"]-1) if finite(record["amplitudeRatio"]) else None)
        if bernoulli:
            record.update(noiseReplica=rows[i//2]["noiseReplica"], noiseSeedSha256=rows[i//2]["noiseSeedSha256"])
    return records


def response_coverage(records, bernoulli=False):
    expected = {(f, d, s, n) if bernoulli else (f, d, s) for f in data.DEV_FAMILIES for d in (1, -1)
                for s in ("fast", "slow") for n in (data.NOISE_REPLICAS if bernoulli else (None,))}
    keys = [(r.get("family"), r.get("direction"), r.get("scale"))+
            ((r.get("noiseReplica"),) if bernoulli else ()) for r in records]
    required = {"amplitudeRatio", "integralAbsoluteError", "t50SampleBracket", "oracleT50SampleBracket", "latencyUpperBoundSeconds"}
    invalid = [i for i, r in enumerate(records) if not required <= r.keys() or has_nonfinite(r) or
               not finite(r.get("amplitudeRatio")) or not finite(r.get("integralAbsoluteError")) or
               any(r.get(k) is not None and absolute_crossing_distance({"t50SampleBracket": r[k],
                   "oracleT50SampleBracket": r[k]}) is None for k in ("t50SampleBracket", "oracleT50SampleBracket"))]
    unique = len(keys) == len(expected) and set(keys) == expected
    return {"pass": unique and not invalid, "uniqueIdentities": unique, "expectedCount": len(expected), "actualCount": len(keys),
        "missingIdentities": [list(k) for k in sorted(expected-set(keys))],
        "unexpectedIdentities": [list(k) for k in set(keys)-expected], "duplicateCount": len(keys)-len(set(keys)),
        "invalidRecordIndices": invalid, "missingCrossingCount": sum(absolute_crossing_distance(r) is None for r in records),
        "missingCrossingsAreQualityGate": not bernoulli}


def response_bounds(record):
    legacy = prior.response_bounds(record)
    valid = absolute_crossing_distance(record) is not None
    # Worst possible early lead uses opposite outer endpoints, not nearest distance.
    early = max(0., record["oracleT50SampleBracket"]["upperSeconds"] -
                record["t50SampleBracket"]["lowerSeconds"]) if valid else None
    limit = legacy["latencyLimitSeconds"]
    early_ok = early is not None and finite(limit) and early <= limit
    return {**legacy, "legacyOneSided": legacy, "crossingBracketsValid": valid,
            "earlyLatencyUpperBoundSeconds": early, "earlyLatencyWithinBound": early_ok,
            "pass": legacy["pass"] and valid and early_ok}


def response_context(records):
    coverage = response_coverage(records)
    checks = [{**r, **response_bounds(r)} for r in records]
    return {"scope": "F_PRIMARY_EO_DIAGNOSTIC_ORIGINAL_48", "coverage": coverage, "groups": checks,
            "pass": coverage["pass"] and all(r["pass"] for r in checks)}


def noise_dispersion(records):
    groups = []
    fields = (*prior.RESPONSE_NUMERIC_FIELDS, "absoluteBracketDistance", "absoluteAmplitudeError")
    for family in data.DEV_FAMILIES:
        for direction in (1, -1):
            for scale in ("fast", "slow"):
                rows = [r for r in records if (r["family"], r["direction"], r["scale"]) == (family, direction, scale)]
                replicas = [r["noiseReplica"] for r in rows]
                unique = len(replicas) == 8 and set(replicas) == set(data.NOISE_REPLICAS)
                groups.append({"family": family, "direction": direction, "scale": scale, "count": len(rows),
                    "noiseReplicas": replicas, "uniqueIdentityCoverage": unique,
                    "missingCrossingCount": sum(absolute_crossing_distance(r) is None for r in rows),
                    "statistics": {k: complete_stat([prior.metric_value(r, k) for r in rows], 8, unique) for k in fields}})
    return groups


@torch.no_grad()
def quiet_insertion(model, batch, counter):
    _, anchors = event_forward(model, batch, counter)
    zero, output_error, endpoints = torch.zeros_like(batch["x"][:, 0]), 0., 0
    parts, boolean_equal = {}, {}
    for state in anchors:
        for seconds in data.HORIZONS:
            dt = batch["dt"].new_full((len(zero),), seconds*1000)
            once, whole = model.step(zero, state.clone(), dt, event=False); count(counter, "quiet", len(zero))
            split_state = state.clone()
            for _ in range(4):
                split, split_state = model.step(zero, split_state, dt/4, event=False); count(counter, "quiet", len(zero))
            output_error = max(output_error, float((normalized(once)-normalized(split)).abs().max()))
            for name in state._fields:
                a, b = getattr(whole, name), getattr(split_state, name)
                if a.dtype == torch.bool:
                    boolean_equal[name] = boolean_equal.get(name, True) and torch.equal(a, b)
                else:
                    parts[name] = max(parts.get(name, 0.), float((a-b).abs().max()))
            endpoints += len(zero)
    return {"pass": max(output_error, *parts.values()) <= PARITY_TOLERANCE and all(boolean_equal.values()), "endpoints": endpoints,
        "maxNormalizedOutputError": output_error, "maxErrorByStatePart": parts, "booleanStateExact": boolean_equal, "tolerance": PARITY_TOLERANCE}


def all_rows():
    return {"train-B": data.dataset("train", "B"), "dev-A": data.dataset("dev", "A"), "dev-B": data.dataset("dev", "B"),
            "probabilityMean": data.response_rows(), "bernoulli": data.bernoulli_response_rows(),
            "history": data.history_rows(), "sparse": data.sparse_response_rows()}


def input_coverage(rows):
    result = {}
    for name, values in rows.items():
        bernoulli = name == "bernoulli"
        families = data.TRAIN_FAMILIES if name == "train-B" else data.DEV_FAMILIES
        replicas = range(4) if name in ("train-B", "dev-A", "dev-B") else (1, -1)
        expected = {(f, r, n) for f in families for r in replicas for n in (data.NOISE_REPLICAS if bernoulli else (None,))}
        actual = [(r["family"], r["replicate"], r.get("noiseReplica")) for r in values]
        result[name] = len(actual) == len(expected) and set(actual) == expected
    return result


def freeze_inputs(run, rows, epochs=72, tiny=False):
    ids = [[(r["family"], r["replicate"]) for r in rows["dev-"+c]] for c in ("A", "B")]
    require(ids[0] == ids[1] and all(a["quietTargets"] == b["quietTargets"] for a, b in zip(rows["dev-A"], rows["dev-B"])),
            "PAIRED_DEV_IDENTITIES_AND_QUIET_TRUTH")
    coverage = input_coverage(rows)
    require(tiny or (set(rows) == set(all_split_names()) and all(coverage.values())), "REGISTERED_INPUT_COVERAGE")
    pins = {}
    for name, values in rows.items():
        path = run / (name+".jsonl")
        with path.open("xb") as handle:
            for row in values:
                handle.write(canonical(row)+b"\n")
        pins[name] = {"sha256": file_digest(path), "rowCount": len(values),
            "identities": [[r["family"], r["replicate"], r.get("noiseReplica")] for r in values],
            "rowSha256": [digest(canonical(row)) for row in values]}
    shuffles = []
    for epoch in range(1, epochs+1):
        order = torch.randperm(len(rows["train-B"]), generator=torch.Generator().manual_seed(data.SEED+epoch)).tolist()
        shuffles.append({"epoch": epoch, "seed": data.SEED+epoch, "order": order, "sha256": digest(canonical(order)),
                         "identities": [pins["train-B"]["identities"][i] for i in order]})
    write_json(run / "shuffles.json", {"rowCount": len(rows["train-B"]), "epochs": shuffles})
    write_json(run / "input-manifest.json", {"beforeOptimizerUpdates": 0, "namespace": data.NAMESPACE, "seed": data.SEED,
        "allArmsSameTrainB": True, "selectionOnlyDevA": True, "sharedEvaluationInputs": True,
        "shufflesSha256": file_digest(run / "shuffles.json"), "files": pins, "coverage": coverage, "authorTiny": tiny})
    return pins


def dev_metrics(p, q, batch, rows):
    p7, q7 = reference.mapped(p, q, rows)
    y7, qy7 = reference.mapped(batch["y"], batch["qy"], rows)
    by_id = {(r["family"], r["replicate"]): i for i, r in enumerate(rows)}
    twins = [(p7[by_id[f, 2], data.BURN_IN:]-p7[by_id[f, 3], data.BURN_IN:]).square() for f in data.DEV_FAMILIES]
    return {"objective": level_metrics(p, q, batch), "visibility": prior.strata(p, q, batch, rows),
        "eventScalarCount": p[:, data.BURN_IN:].numel(), "quietScalarCount": q.numel(),
        "raw16Normalized": reference.curve_stats(p, batch["y"], rows), "raw7": reference.curve_stats(p7, y7, rows),
        "raw16DeltaByHorizon": reference.physical_errors(p.double(), q.double(), batch["y"].double(), batch["qy"].double(), batch),
        "raw7DeltaByHorizon": reference.physical_errors(p7, q7, y7, qy7, batch),
        "raw7NoiseTwinMse": float(torch.stack(twins).mean()), "raw7NoiseTwinScalarCount": sum(v.numel() for v in twins),
        "raw7NoiseTwinScope": "REPLICAS_2_3_POST_PREFIX_ONLY"}


def summarize(outputs, rows, batches):
    metrics = {}
    for arm, splits in outputs.items():
        response = response_records(splits["probabilityMean"][0], rows["probabilityMean"])
        noisy = response_records(splits["bernoulli"][0], rows["bernoulli"], True)
        density = []
        for i, row in enumerate(rows["sparse"]):
            by_time = {t: k for k, t in enumerate(rows["probabilityMean"][i]["timesSeconds"])}
            density.append(splits["sparse"][0][i]-splits["probabilityMean"][0][i, [by_time[t] for t in row["timesSeconds"]]])
        differences = torch.cat(density)
        metrics[arm] = {"dev": {c: dev_metrics(*splits["dev-"+c], batches["dev-"+c], rows["dev-"+c]) for c in ("A", "B")},
            "probabilityMean": response, "bernoulli": noisy, "originalResponseContext": response_context(response),
            "bernoulliCoverage": response_coverage(noisy, True), "bernoulliDispersion": noise_dispersion(noisy),
            "history": reference.history_metrics(splits["history"][0], rows["history"]),
            "teacherSlow15SecondResponse": [{"family": f, "tauSeconds": data.family_parameters(f)[1],
                "fractionOfHeldGap": -math.expm1(-15/data.family_parameters(f)[1])} for f in data.DEV_FAMILIES],
            "observationDensity": {"commonScalarCount": differences.numel(), "mse": float(differences.double().square().mean()),
                "maxAbs": float(differences.abs().max()), "equalInformation": False, "equalityGate": "NONE"}}
    return metrics


def quality_decision(metrics):
    comparisons, numeric, coverage = {}, {}, {}
    for cadence in ("A", "B"):
        for name, ratio in (("level", .95), ("quiet", .95), ("event", 1.05), ("raw7NoiseTwinMse", 1.05)):
            values = {a: (metrics[a]["dev"][cadence][name] if name == "raw7NoiseTwinMse"
                          else metrics[a]["dev"][cadence]["objective"][name]) for a in ARMS}
            valid = all(finite(v) and v >= 0 for v in values.values())
            best = min(values["E"], values["O"]) if valid else None
            key = cadence+"_"+name
            numeric[key] = valid and values["F"] <= ratio*best
            comparisons[key] = {"values": json_safe(values), "baselineBest": best, "ratio": ratio,
                "threshold": ratio*best if valid else None, "pass": numeric[key]}
        coverage["dev-"+cadence] = all(metrics[a]["dev"][cadence]["eventScalarCount"] == 67584 and
            metrics[a]["dev"][cadence]["quietScalarCount"] == 11520 and
            metrics[a]["dev"][cadence]["raw7NoiseTwinScalarCount"] == 7392 for a in ARMS)
    for arm in ARMS:
        coverage[arm+"_probabilityMean"] = response_coverage(metrics[arm]["probabilityMean"])["pass"]
        coverage[arm+"_bernoulli"] = response_coverage(metrics[arm]["bernoulli"], True)["pass"]
    primary = response_context(metrics["F"]["probabilityMean"])["pass"]
    return {"numericGates": numeric, "comparisons": comparisons, "coverageGates": coverage,
        "FOriginalResponsePass": primary, "qualityPass": all(numeric.values()) and all(coverage.values()) and primary,
        "bernoulliUse": "DIAGNOSTIC_ONLY_NULL_CROSSINGS_DO_NOT_FAIL_QUALITY", "formalSealed": "NOT_RUN"}


def evaluate(run, models, rows, device, deadline):
    evaluation_rows = {k: rows[k] for k in ("dev-A", "dev-B", "probabilityMean", "bernoulli", "history", "sparse")}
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
            insertion[arm] = {}
            for cadence in ("A", "B"):
                require(time.monotonic() < deadline, "RUN_TIME_BUDGET")
                counter = dict(eventCalls=0, eventRows=0, quietCalls=0, quietRows=0)
                insertion[arm][cadence] = quiet_insertion(model, batches["dev-"+cadence], counter)
                counters[arm]["quietInsertion-"+cadence] = counter
            model.cpu()
    write_json(run / "evaluation-counts.json", {"scope": "COMPLETED_EVALUATION_ONLY_EXCLUDES_SELECTION_RELOAD_GOLDEN", "arms": counters})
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


def all_split_names():
    return ("train-B", "dev-A", "dev-B", "probabilityMean", "bernoulli", "history", "sparse")


def reload_arm(run, arm, info, batch, frozen, deadline):
    selected, _ = load_model(run / arm, info["weightsSha256"])
    first, _ = load_model(run / (arm+"-initial"), info["initialWeightsSha256"])
    final, _ = load_model(run / (arm+"-final"), info["finalWeightsSha256"])
    values = read_json(run / arm / "cpu-reference.json")
    require(values["weightsSha256"] == info["weightsSha256"], "REFERENCE_BINDING")
    errors = [float((v-torch.tensor(values[k])).abs().max()) for v, k in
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
    require(frozen == plan(frozen["device"]), "PLAN_OR_SOURCE_CHANGED")
    return frozen


def worker(run, deadline):
    frozen = load_run(run)
    write_json(run / "worker-start.json", {"pid": os.getpid(), "status": "STARTED"})
    device = configure(frozen["device"], data.SEED)
    write_json(run / "allocator-limit.json", gpu_allocator_limit(device))
    rows = all_rows()
    pins = freeze_inputs(run, rows)
    initial = initialization_evidence(frozen["hiddenSizes"])
    write_json(run / "initialization.json", initial)
    require(initial["pass"] and initial["parameterCounts"] == frozen["parameterCounts"], "NATIVE_INITIALIZATION")
    dev, train = pack(rows["dev-A"], device), pack(rows["train-B"], device)
    reports, models = {}, {}
    budget = begin_updates(run, frozen["totalUpdates"])
    for arm in ARMS:
        reports[arm], models[arm] = train_arm(run, frozen, device, arm, train, dev, deadline-5, budget)
        require(reports[arm]["parameterCount"] == frozen["parameterCounts"][arm], "PARAMETER_COUNT")
    require(budget["completed"] == budget["attempted"] == frozen["totalUpdates"] and budget["inflight"] is None, "TOTAL_UPDATES")
    orders = [[r["shuffleSha256"] for r in reports[a]["trainingCurve"]] for a in ARMS]
    require(all(order == orders[0] for order in orders), "SHARED_SHUFFLES")
    write_json(run / "training-evidence.json", {"arms": reports, "datasets": pins, "initialization": initial,
        "budget": budget, "qualityStatus": "NOT_YET_EVALUATED", "gpu": gpu_stats(device)})
    metrics, insertion = evaluate(run, models, rows, device, deadline-5)
    for arm, model in models.items():
        require(time.monotonic() < deadline-5, "RUN_TIME_BUDGET")
        write_json(run / arm / "golden.json", golden(model, reports[arm]["weightsSha256"], rows["dev-A"][0]))
    write_json(run / "training-report.json", json_safe({"format": data.NAMESPACE, "planSha256": digest(canonical(frozen)),
        "environment": environment_record(torch, device), "arms": reports, "datasets": pins, "initialization": initial,
        "optimizerBudget": budget, "metrics": metrics, "qualityDecision": quality_decision(metrics),
        "quietInsertion": insertion, "gpu": gpu_stats(device), "allocatorLimit": gpu_allocator_limit(device),
        "inputManifestSha256": file_digest(run / "input-manifest.json"), "countsSha256": file_digest(run / "evaluation-counts.json"),
        "tracesSha256": file_digest(run / "evaluation-traces.jsonl"), "devUsedForSelection": True,
        "priorEZOAndCadenceFailures": "UNCHANGED", "formalSealed": "NOT_RUN", "typescriptParity": "NOT_RUN",
        "elapsedSeconds": time.monotonic()-PROCESS_STARTED}))


def reload(run, deadline):
    frozen = load_run(run)
    configure("cpu", data.SEED)
    report = read_json(run / "training-report.json")
    require(report["planSha256"] == digest(canonical(frozen)), "REPORT_BINDING")
    for name, info in report["datasets"].items():
        require(file_digest(run / (name+".jsonl")) == info["sha256"], "INPUT_FILE_DRIFT")
    rows = data.dataset("dev", "A")
    require(digest(b"".join(canonical(r)+b"\n" for r in rows)) == report["datasets"]["dev-A"]["sha256"], "DEV_GENERATOR_DRIFT")
    batch = pack(rows, torch.device("cpu"))
    results = {arm: reload_arm(run, arm, report["arms"][arm], batch, frozen, deadline) for arm in ARMS}
    write_json(run / "reload-report.json", {"freshProcess": True, "pid": os.getpid(), "device": "cpu", "arms": results,
        "pass": all(v["pass"] for v in results.values()), "tolerance": PARITY_TOLERANCE})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    train = sub.add_parser("train")
    train.add_argument("--run-dir", required=True); train.add_argument("--device", required=True)
    for name in ("_worker", "reload"):
        phase = sub.add_parser(name)
        phase.add_argument("--run-dir", required=True); phase.add_argument("--deadline-monotonic", type=float, required=True)
    args = parser.parse_args(); check_temp_binding()
    run = external_path(args.run_dir)
    if args.command != "train":
        require(math.isfinite(args.deadline_monotonic), "FINITE_DEADLINE")
        return worker(run, args.deadline_monotonic) if args.command == "_worker" else reload(run, args.deadline_monotonic)
    frozen = plan(args.device)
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
        numeric = cpu["pass"] and all(v["parityPassed"] for v in report["arms"].values()) and all(
            v["pass"] for arm in report["quietInsertion"].values() for v in arm.values())
        updates = all(v["allTrainableGroupsHadGradient"] and v["updateScopeValid"] and v["updates"] == 432
                      for v in report["arms"].values()) and report["optimizerBudget"]["completed"] == 1296
        elapsed = time.monotonic()-PROCESS_STARTED
        budget_pass = elapsed <= MAX_SECONDS
        quality = report["qualityDecision"]["qualityPass"]
        write_json(run / "stage-result.json", {"status": "COMPLETED", "developerPass": numeric and updates and budget_pass and quality,
            "numericalPass": numeric, "updateScopePass": updates, "budgetPass": budget_pass, "qualityPass": quality,
            "formalSealed": "NOT_RUN", "typescriptParity": "NOT_RUN", "elapsedSeconds": elapsed})
        require(numeric and updates and budget_pass, "NUMERIC_UPDATE_OR_BUDGET_REJECTION_METRICS_RETAINED")
    except BaseException as error:
        write_json(run / "failure.json", {"status": "FAILED_OR_UNKNOWN", "type": type(error).__name__, "message": str(error)[:512],
            "elapsedSeconds": time.monotonic()-PROCESS_STARTED, "retry": "NONE"})
        raise


if __name__ == "__main__":
    main()
