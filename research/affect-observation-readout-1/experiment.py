"""AFF-OBSERVATION-READOUT-1: finite developer experiment, never a production runner."""
from __future__ import annotations

import argparse
import importlib.util
import math
import os
from pathlib import Path
import struct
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
from model import (EquilibriumGRU, EquilibriumState, LeakyGRU,
                   ObservationEquilibriumGRU, ObservationEquilibriumState, delta_report,
                   export_model, install, load_model, normalized, save_checkpoint,
                   snapshot, write_checkpoint)
from protocol import (TENSOR_ORDER, canonical, check_temp_binding, digest, environment_record,
                      event_input, external_path, file_digest, read_json, require, write_json)
from train_worker import configure, golden, gpu_allocator_limit, gpu_stats


def module(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    value = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(value)
    return value


data = module("aff_observation_data", HERE / "data.py")
reference = module("aff_dyn2_metrics", HERE.parent / "affect-dynamics-2/experiment.py")
batch_from = reference.batch_from
ARMS = ("E576", "Z584", "O576")
BASE = "1328439701d49e3a1375cddaaf94e1add2b91786"
ORIGINAL = reference.ORIGINAL["learned"]
MAX_SECONDS = 600
PARITY_TOLERANCE = 2e-6
TS_TOLERANCE = 2e-5


def pack(rows, device):
    value = reference.pack(rows, device)
    # The shared generator stores integer milliseconds. E's tensor contract is
    # explicit floating point; this changes dtype, never interval or sampling.
    value["dt"] = value["dt"].to(dtype=value["x"].dtype)
    return value


def source_hashes():
    paths = [HERE / n for n in ("data.py", "experiment.py", "PROTOCOL.md")]
    paths += [ROOT / "test/affect-observation-readout-1.test.ts", ROOT / "src/affect-network.ts",
              ROOT / "src/affect-output-dynamics.ts", ROOT / "src/validation.ts"]
    paths += [HERE.parent / "affect-core" / n for n in ("model.py", "protocol.py", "train_worker.py", "synthetic.py")]
    paths += [HERE.parent / "affect-dynamics-2" / n for n in ("data.py", "experiment.py")]
    paths += [HERE.parent / "affect-dynamics-20261105/data.py"]
    return {p.relative_to(ROOT).as_posix(): file_digest(p) for p in paths}


def plan(device, learned_dir):
    require(device == "cpu" or (device.startswith("cuda:") and device[5:].isdigit()), "EXPLICIT_DEVICE")
    require(digest((ROOT / "src/affect-output-dynamics.ts").read_bytes().replace(b"\r\n", b"\n")) == reference.MAPPING_SHA256,
            "RAW7_MAPPING_CHANGED")
    return {"format": "AFF-OBSERVATION-READOUT-1", "base": BASE, "namespace": data.NAMESPACE, "seed": data.SEED,
            "arms": list(ARMS), "parameterCounts": {"E576": 1120336, "Z584": 1120712, "O576": 1121104},
            "families": {"train": list(data.TRAIN_FAMILIES), "dev": list(data.DEV_FAMILIES)},
            "trajectoriesPerFamily": 4, "eventsPerTrajectory": 96, "burnIn": data.BURN_IN,
            "epochs": 72, "selectionEpochs": [24, 48, 72], "batchSize": 16, "updatesPerArm": 432,
            "eventExposuresPerArm": 663552, "supervisedEventExposuresPerArm": 608256,
            "lr": 1e-4, "tauLr": .005, "loss": "0.75_EVENT_PLUS_0.25_QUIET",
            "device": device, "dtype": "float32", "threads": 1, "maxSeconds": MAX_SECONDS,
            "maxGpuAllocatorBytes": 2 * 1024**3, "learnedDir": learned_dir, "originalSha256": ORIGINAL,
            "sourceSha256": source_hashes(), "selection": "MIN_DEV_LEVEL_24_48_72_EARLIEST_TIE",
            "primary": {"totalRatio": .95, "quietRatio": .95, "eventRatio": 1.05, "noiseTwinRatio": 1.05},
            "responseGroups": 48, "bernoulliNoiseReplicas": list(data.NOISE_REPLICAS),
            "bernoulliDiagnosticSelectionOrAcceptance": False, "evaluationDevice": device,
            "parityTolerance": PARITY_TOLERANCE, "typescriptTolerance": TS_TOLERANCE,
            "formalSealed": "NOT_RUN_NO_READER", "devUsedForSelection": True}


def training_start(original, arm):
    require(arm in ARMS, "TRAINED_ARM")
    require(tuple(original) == TENSOR_ORDER, "ORIGINAL_ZERO_EQUILIBRIUM_TENSORS_ONLY")
    h = original["tau_ms"].numel()
    size = h + 8 if arm == "Z584" else h
    rng = torch.get_rng_state()
    try:
        torch.random.default_generator.manual_seed(data.SEED + size)
        model = (ObservationEquilibriumGRU(size) if arm == "O576" else EquilibriumGRU(size) if arm == "E576" else LeakyGRU(size))
    finally:
        torch.set_rng_state(rng)
    tensors = snapshot(model)
    if size == h:
        tensors.update({k: v.clone() for k, v in original.items()})
    else:
        for gate in range(3):
            old, new = slice(gate*h, (gate+1)*h), slice(gate*size, gate*size+h)
            tensors["weight_ih"][new] = original["weight_ih"][old]
            tensors["weight_hh"][new, :h] = original["weight_hh"][old]
            tensors["weight_hh"][new, h:] = 0
            for key in ("bias_ih", "bias_hh"):
                tensors[key][new] = original[key][old]
        tensors["tau_ms"][:h] = original["tau_ms"]
        tensors["weight_out"][:, :h] = original["weight_out"]
        tensors["weight_out"][:, h:] = 0
        tensors["bias_out"] = original["bias_out"].clone()
    install(model, tensors)
    with torch.no_grad():
        model.log_tau_offset.copy_(torch.log(tensors["tau_ms"] / model.base_tau_ms))
        model.imported_tau_ms = model.base_tau_ms.new_empty(0)
        model.project_tau()
    return model.requires_grad_(True).train()


def reset_state(state, mask):
    if isinstance(state, (EquilibriumState, ObservationEquilibriumState)):
        return state.reset(mask)
    return torch.where(mask[:, None], torch.zeros_like(state), state)


def state_parts(state):
    if isinstance(state, ObservationEquilibriumState):
        return {"h": state.h, "mu": state.mu, "s": state.s}
    if isinstance(state, EquilibriumState):
        return {"h": state.h, "mu": state.mu}
    return {"h": state}


def step(model, mode, x, state, dt, *, event=True):
    if mode == "O576-s0":
        require(isinstance(state, ObservationEquilibriumState), "OBSERVATION_ABLATION_STATE")
        state = ObservationEquilibriumState(state.h, state.mu, torch.zeros_like(state.s))
    prediction, state = model.step(x, state, dt, event=event)
    if mode == "O576-s0":
        state = ObservationEquilibriumState(state.h, state.mu, torch.zeros_like(state.s))
        # The event just replaced s with Vx. Merely clearing the returned state
        # would leave that term in this event's prediction. Recompute the
        # ORIGINAL head; sigmoid is already normalized16, including slots 5/11.
        return torch.sigmoid(model.head(state.h)), state
    return normalized(prediction), state


def forward(model, mode, batch, counter=None):
    state, events, quiet = model.initial(len(batch["x"])), [], []
    for i in range(batch["x"].shape[1]):
        state = reset_state(state, batch["reset"][:, i])
        value, state = step(model, mode, batch["x"][:, i], state, batch["dt"][:, i])
        events.append(value)
        if counter is not None:
            counter["eventRows"] += len(value)
            counter["eventCalls"] += 1
        if i in batch["quietIndices"]:
            branches = []
            for seconds in data.HORIZONS:
                value, _ = step(model, mode, torch.zeros_like(batch["x"][:, i]), state.clone(),
                                batch["dt"].new_full((len(value),), seconds*1000), event=False)
                branches.append(value)
                if counter is not None:
                    counter["quietRows"] += len(value)
                    counter["quietCalls"] += 1
            quiet.append(torch.stack(branches, 1))
    return torch.stack(events, 1), torch.stack(quiet, 1)


@torch.no_grad()
def rollout(model, mode, packed, batch_size=16, counter=None, deadline=None):
    values = []
    for i in range(0, len(packed["x"]), batch_size):
        require(deadline is None or time.monotonic() < deadline, "RUN_TIME_BUDGET")
        values.append(forward(model, mode, batch_from(packed, list(range(i, min(i+batch_size, len(packed["x"]))))), counter))
    return tuple(torch.cat([v[j] for v in values]) for j in (0, 1))


def level_loss(prediction, quiet, batch):
    event = (prediction[:, batch["burnIn"]:] - batch["y"][:, batch["burnIn"]:]).square().mean()
    qerror = (quiet - batch["qy"]).square()
    return {"level": .75*event + .25*qerror.mean(), "event": event, "quiet": qerror.mean(),
            "quietByHorizon": qerror.mean((0, 1, 3))}


def level_metrics(prediction, quiet, batch):
    values = level_loss(prediction.double(), quiet.double(), batch)
    return {k: v.tolist() for k, v in values.items()}


def cpu_batch(batch):
    value = {**batch, **{k: batch[k].cpu() for k in ("x", "dt", "reset", "y", "qy")}}
    return batch_from(value, list(range(len(value["x"]))))


def extension_delta(initial, final, old_h):
    size = final["tau_ms"].numel()
    if size == old_h:
        return None
    new_rows = torch.tensor([g*size+i for g in range(3) for i in range(old_h, size)])
    old_rows = torch.tensor([g*size+i for g in range(3) for i in range(old_h)])
    parts = {"newInputRows": ("weight_ih", (new_rows,)), "newRecurrentRows": ("weight_hh", (new_rows,)),
             "outgoingToOld": ("weight_hh", (old_rows, slice(old_h, None))),
             "readoutColumns": ("weight_out", (slice(None), slice(old_h, None)))}
    return {name: {"changedElements": int(torch.count_nonzero(final[key][index]-initial[key][index])),
                   "maxAbs": float((final[key][index]-initial[key][index]).abs().max())}
            for name, (key, index) in parts.items()}


def train_arm(run, frozen, device, arm, initial, train, dev, deadline):
    model = training_start(initial, arm).to(device)
    first = snapshot(model)
    initial_manifest = export_model(run / (arm+"-initial"), model, first)
    groups = [{"params": [p for n, p in model.named_parameters() if n != "log_tau_offset"], "lr": frozen["lr"]},
              {"params": [model.log_tau_offset], "lr": frozen["tauLr"]}]
    optimizer = torch.optim.Adam(groups, betas=(.9, .999), eps=1e-8, weight_decay=0, foreach=False, fused=False)
    gradients = {n: {"nonzero": False, "maxAbs": 0.} for n, _ in model.named_parameters()}
    wide_gradients = {n: {"nonzero": False, "maxAbs": 0.} for n in
                      ("newInputRows", "newRecurrentRows", "outgoingToOld", "readoutColumns")} if arm == "Z584" else None
    best, updates, exposures, supervised, curves = None, 0, 0, 0, []
    started = time.monotonic()
    try:
        with (run / (arm+"-updates.jsonl")).open("xb") as stream:
            for epoch in range(1, frozen["epochs"]+1):
                order = torch.randperm(len(train["x"]), generator=torch.Generator().manual_seed(data.SEED+epoch)).tolist()
                losses = []
                for start in range(0, len(order), frozen["batchSize"]):
                    require(time.monotonic() < deadline, "RUN_TIME_BUDGET")
                    batch = batch_from(train, order[start:start+frozen["batchSize"]])
                    optimizer.zero_grad(set_to_none=True)
                    loss = level_loss(*forward(model, arm, batch), batch)["level"]
                    require(bool(torch.isfinite(loss)), "NONFINITE_LOSS")
                    loss.backward()
                    for name, param in model.named_parameters():
                        require(param.grad is not None and bool(torch.isfinite(param.grad).all()), "INVALID_GRADIENT")
                        magnitude = float(param.grad.abs().max())
                        gradients[name]["nonzero"] |= magnitude > 0
                        gradients[name]["maxAbs"] = max(gradients[name]["maxAbs"], magnitude)
                    if wide_gradients is not None:
                        h, old_h = model.hidden_size, initial["tau_ms"].numel()
                        pieces = {"newInputRows": model.cell.weight_ih.grad.view(3, h, 48)[:, old_h:],
                                  "newRecurrentRows": model.cell.weight_hh.grad.view(3, h, h)[:, old_h:],
                                  "outgoingToOld": model.cell.weight_hh.grad.view(3, h, h)[:, :old_h, old_h:],
                                  "readoutColumns": model.head.weight.grad[:, old_h:]}
                        for name, values in pieces.items():
                            magnitude = float(values.abs().max())
                            wide_gradients[name]["nonzero"] |= magnitude > 0
                            wide_gradients[name]["maxAbs"] = max(wide_gradients[name]["maxAbs"], magnitude)
                    torch.nn.utils.clip_grad_norm_(model.parameters(), 1., error_if_nonfinite=True)
                    optimizer.step(); model.project_tau()
                    updates += 1
                    exposures += batch["x"].shape[0]*batch["x"].shape[1]
                    supervised += batch["x"].shape[0]*(batch["x"].shape[1]-batch["burnIn"])
                    losses.append(float(loss.detach()))
                    finite = all(bool(torch.isfinite(p).all()) for p in model.parameters())
                    stream.write(canonical({"epoch": epoch, "updates": updates, "preUpdateLoss": losses[-1],
                                           "parametersFinite": finite, "eventExposures": exposures,
                                           "supervisedEventExposures": supervised, "gradients": gradients,
                                           "wideExtensionGradients": wide_gradients})+b"\n")
                    stream.flush()
                    require(finite, "NONFINITE_PARAMETER")
                entry = {"epoch": epoch, "updates": updates, "onlineObjective": sum(losses)/len(losses)}
                if epoch in frozen["selectionEpochs"]:
                    predictions = rollout(model, arm, dev, deadline=deadline)
                    entry["dev"] = level_metrics(*predictions, dev)
                    if best is None or entry["dev"]["level"] < best["metrics"]["level"]:
                        best = {"epoch": epoch, "metrics": entry["dev"], "weights": snapshot(model),
                                "predictions": tuple(v.cpu() for v in predictions),
                                "checkpoint": save_checkpoint(run, model, optimizer, epoch, digest(canonical(frozen)))}
                curves.append(entry)
                print(canonical({"arm": arm, **entry}).decode(), flush=True)
    except BaseException as error:
        write_json(run / (arm+"-failure.json"), {"updates": updates, "eventExposures": exposures,
                   "supervisedEventExposures": supervised, "gradients": gradients,
                   "wideExtensionGradients": wide_gradients, "curve": curves,
                   "type": type(error).__name__, "message": str(error)[:512]})
        partial = run / (arm+"-partial")
        try:
            partial_manifest = export_model(partial, model, snapshot(model))
            write_checkpoint(partial, save_checkpoint(run, model, optimizer, len(curves), digest(canonical(frozen))), partial_manifest["weightsSha256"])
        except Exception as save_error:
            write_json(run / (arm+"-partial-save-failure.json"), {"type": type(save_error).__name__, "message": str(save_error)[:512]})
        raise
    require(best is not None and updates == frozen["updatesPerArm"], "UPDATE_COUNT")
    require(exposures == frozen["eventExposuresPerArm"] and supervised == frozen["supervisedEventExposuresPerArm"], "EXPOSURE_COUNT")
    final = snapshot(model)
    final_manifest = export_model(run / (arm+"-final"), model, final)
    write_checkpoint(run / (arm+"-final"), save_checkpoint(run, model, optimizer, frozen["epochs"], digest(canonical(frozen))), final_manifest["weightsSha256"])
    manifest = export_model(run / arm, model, best["weights"])
    write_checkpoint(run / arm, best["checkpoint"], manifest["weightsSha256"])
    selected, _ = load_model(run / arm, manifest["weightsSha256"])
    predicted = rollout(selected, arm, cpu_batch(dev), deadline=deadline)
    parity = max(float((a-b).abs().max()) for a, b in zip(predicted, best["predictions"]))
    for label, values in (("selected-device", best["predictions"]), ("cpu", predicted)):
        write_json(run / arm / (label+"-reference.json"), {"weightsSha256": manifest["weightsSha256"],
                   "eventPredictions": values[0].tolist(), "quietPredictions": values[1].tolist()})
    changes = delta_report(first, best["weights"])
    final_changes = delta_report(first, final)
    extension = extension_delta(first, best["weights"], initial["tau_ms"].numel())
    final_extension = extension_delta(first, final, initial["tau_ms"].numel())
    scope_ok = (all(v["changedElements"] > 0 for v in changes.values()) and
                all(v["changedElements"] > 0 for v in final_changes.values()) and
                (extension is None or all(v["changedElements"] > 0 for v in extension.values())) and
                (final_extension is None or all(v["changedElements"] > 0 for v in final_extension.values())) and
                (wide_gradients is None or all(v["nonzero"] for v in wide_gradients.values())))
    result = {"weightsSha256": manifest["weightsSha256"], "initialWeightsSha256": initial_manifest["weightsSha256"],
              "finalWeightsSha256": final_manifest["weightsSha256"], "delta": changes, "finalDelta": final_changes,
              "wideExtensionDelta": extension, "finalWideExtensionDelta": final_extension, "wideExtensionGradients": wide_gradients,
              "selectedEpoch": best["epoch"], "updates": updates,
              "eventExposures": exposures, "supervisedEventExposures": supervised, "gradients": gradients,
              "updateScopeValid": scope_ok, "allTrainableGroupsHadGradient": all(v["nonzero"] for v in gradients.values()),
              "parameterCount": sum(p.numel() for p in model.parameters()), "selectedDeviceCpuMaxAbs": parity,
              "parityPassed": parity <= PARITY_TOLERANCE, "selectedDev": best["metrics"], "trainingCurve": curves,
              "gpu": gpu_stats(device), "elapsedSeconds": time.monotonic()-started}
    write_json(run / (arm+"-report.json"), result)
    return result, selected


def strata(prediction, quiet, batch, rows):
    groups = {name: [] for name in ("event-visible", "event-body-missing", "event-hidden-proxies",
                                   "quiet-driver-observed", "quiet-driver-hidden")}
    for r, row in enumerate(rows):
        for i in range(row["burnIn"], len(row["events"])):
            mask = row["events"][i]["mask"]
            key = "event-visible" if all(mask) else "event-hidden-proxies" if not mask[9] else "event-body-missing"
            groups[key].append((prediction[r, i].double()-batch["y"][r, i].double()).square())
        for q, anchor in enumerate(row["quietIndices"]):
            key = "quiet-driver-observed" if row["events"][anchor]["mask"][9] else "quiet-driver-hidden"
            groups[key].append((quiet[r, q].double()-batch["qy"][r, q].double()).square().flatten())
    result = {}
    for key, values in groups.items():
        v = torch.cat([x.flatten() for x in values]) if values else torch.empty(0)
        result[key] = {"scalarCount": v.numel(), "numerator": float(v.sum()), "mse": float(v.mean()) if v.numel() else None}
    return result


@torch.no_grad()
def quiet_insertion(model, mode, packed, counter):
    maximum, endpoints = 0., 0
    state = model.initial(len(packed["x"]))
    part_errors = {name: 0. for name in state_parts(state)}
    for i in range(packed["x"].shape[1]):
        state = reset_state(state, packed["reset"][:, i])
        _, state = step(model, mode, packed["x"][:, i], state, packed["dt"][:, i])
        counter["eventCalls"] += 1; counter["eventRows"] += len(packed["x"])
        if i not in packed["quietIndices"]:
            continue
        for seconds in data.HORIZONS:
            zero, dt = torch.zeros_like(packed["x"][:, i]), packed["dt"].new_full((len(packed["x"]),), seconds*1000)
            once, one_state = step(model, mode, zero, state.clone(), dt, event=False)
            split_state = state.clone()
            for _ in range(4):
                split, split_state = step(model, mode, zero, split_state, dt/4, event=False)
            maximum = max(maximum, float((once-split).abs().max()))
            for name, value in state_parts(one_state).items():
                part_errors[name] = max(part_errors[name], float((value-state_parts(split_state)[name]).abs().max()))
            endpoints += len(packed["x"])
            counter["quietCalls"] += 5; counter["quietRows"] += 5*len(packed["x"])
    state_maximum = max(part_errors.values())
    return {"endpoints": endpoints, "maxNormalizedOutputError": maximum, "maxStateError": state_maximum,
            "maxErrorByStatePart": part_errors,
            "pass": max(maximum, state_maximum) <= PARITY_TOLERANCE, "tolerance": PARITY_TOLERANCE,
            "meaning": "QUIET_READS_ONLY_NO_ADDITIONAL_OBSERVATIONS"}


def summarize(outputs, rows, batches):
    result = {}
    for name, splits in outputs.items():
        p, q = splits["dev"]
        p7, q7 = reference.mapped(p, q, rows["dev"])
        y7, qy7 = reference.mapped(batches["dev"]["y"], batches["dev"]["qy"], rows["dev"])
        twins = [(p7[i+2, data.BURN_IN:]-p7[i+3, data.BURN_IN:]).square() for i in range(0, len(rows["dev"]), 4)]
        differences = []
        for i, row in enumerate(rows["sparse"]):
            by_time = {v: k for k, v in enumerate(rows["response"][i]["timesSeconds"])}
            differences.append(splits["sparse"][0][i]-splits["response"][0][i, [by_time[t] for t in row["timesSeconds"]]])
        density = torch.cat(differences)
        result[name] = {"objective": level_metrics(p, q, batches["dev"]),
                       "visibility": strata(p, q, batches["dev"], rows["dev"]),
                       "raw16Normalized": reference.curve_stats(p, batches["dev"]["y"], rows["dev"]),
                       "raw7": reference.curve_stats(p7, y7, rows["dev"]),
                       "raw16DeltaByHorizon": reference.physical_errors(p.double(), q.double(), batches["dev"]["y"].double(), batches["dev"]["qy"].double(), batches["dev"]),
                       "raw7DeltaByHorizon": reference.physical_errors(p7, q7, y7, qy7, batches["dev"]),
                       "raw7NoiseTwinMse": float(torch.stack(twins).mean()),
                       "raw7NoiseTwinScalarCount": sum(v.numel() for v in twins),
                       "raw7NoiseTwinScope": "DEV_REPLICAS_2_3_POST_PREFIX_ONLY_SHARED_MASKS",
                       "response": reference.response_metrics(splits["response"][0], rows["response"]),
                       "bernoulliResponse": bernoulli_response_metrics(splits["bernoulli"][0], rows["bernoulli"]),
                       "history": reference.history_metrics(splits["history"][0], rows["history"]),
                       "observationDensity": {"commonScalarCount": density.numel(), "mse": float(density.double().square().mean()),
                            "maxAbs": float(density.abs().max()), "sparseEventsPerRow": len(rows["sparse"][0]["events"]),
                            "denseEventsPerRow": len(rows["response"][0]["events"]), "equalInformation": False, "equalityGate": "NONE"}}
    return result


def finite_number(value):
    return type(value) in (int, float) and math.isfinite(value)


def response_bounds(row):
    amplitude, latency = row.get("amplitudeRatio"), row.get("latencyUpperBoundSeconds")
    limit = {"fast": 2., "slow": 15.}.get(row.get("scale"))
    amp_ok = finite_number(amplitude) and .85 <= amplitude <= 1.15
    delay_ok = (limit is not None and finite_number(latency) and latency <= limit and
                row.get("t50SampleBracket") is not None and row.get("oracleT50SampleBracket") is not None)
    return {"amplitudeWithinBounds": amp_ok, "latencyWithinBound": delay_ok,
            "amplitudeBounds": [.85, 1.15], "latencyLimitSeconds": limit,
            "pass": amp_ok and delay_ok}


def primary_response_gate(rows):
    expected = {(f, d, s) for f in data.DEV_FAMILIES for d in (1, -1) for s in ("fast", "slow")}
    keys = [(r.get("family"), r.get("direction"), r.get("scale")) for r in rows]
    complete = len(keys) == len(expected) and set(keys) == expected
    checks = [{"family": r.get("family"), "direction": r.get("direction"), "scale": r.get("scale"),
               "amplitudeRatio": r.get("amplitudeRatio"), "latencyUpperBoundSeconds": r.get("latencyUpperBoundSeconds"),
               **response_bounds(r)} for r in rows]
    return {"pass": complete and all(r["pass"] for r in checks), "completeUniqueGroups": complete,
            "expectedGroups": len(expected), "actualGroups": len(keys), "groups": checks,
            "observationProtocol": "ORIGINAL_PROBABILITY_MEAN_PRIMARY"}


def acceptance(metrics, frozen):
    candidate, comparisons, gates = metrics["O576"], {}, {}
    for key, ratio, gate in (("level", "totalRatio", "totalImprovesBoth"),
                             ("quiet", "quietRatio", "quietImprovesBoth"),
                             ("event", "eventRatio", "eventNoninferiorToBest"),
                             ("raw7NoiseTwinMse", "noiseTwinRatio", "raw7NoiseTwinNoninferiorToBest")):
        def value(arm):
            return metrics[arm][key] if key == "raw7NoiseTwinMse" else metrics[arm]["objective"][key]
        baselines = {arm: value(arm) for arm in ("E576", "Z584")}
        observed = value("O576")
        valid = all(finite_number(v) and v >= 0 for v in [observed, *baselines.values()])
        best = min(baselines.values()) if valid else None
        threshold = best * frozen["primary"][ratio] if valid else None
        gates[gate] = valid and observed <= threshold
        comparisons[key] = {"candidate": observed, "baselines": baselines, "bestBaseline": best,
                            "ratio": frozen["primary"][ratio], "threshold": threshold, "pass": gates[gate]}
    response = primary_response_gate(candidate["response"])
    gates["responseAmplitudeAndLatency"] = response["pass"]
    return {"developerPass": all(gates.values()), "gates": gates, "comparisons": comparisons,
            "bestBaselinePerMetric": {k: v["bestBaseline"] for k, v in comparisons.items()},
            "primaryResponse": response, "primaryThresholds": frozen["primary"], "devUsedForSelection": True,
            "bernoulliDiagnosticUsedForDecision": False, "meaning": "DEVELOPER_SYNTHETIC_NOT_FORMAL_OR_EMOTION"}


RESPONSE_NUMERIC_FIELDS = (
    "amplitudeRatio", "t50Seconds", "oracleT50Seconds", "latencyUpperBoundSeconds",
    "maxPostStepSamplingGapSeconds", "integralAbsoluteError", "estimatedTauSeconds", "trueTauSeconds",
    "tauRelativeError", "tauFitMse", "t50SampleBracket.lowerSeconds", "t50SampleBracket.upperSeconds",
    "oracleT50SampleBracket.lowerSeconds", "oracleT50SampleBracket.upperSeconds",
)


def metric_value(row, key):
    value = row
    for part in key.split("."):
        value = value.get(part) if isinstance(value, dict) else None
    return value


def dispersion(values):
    valid = [v for v in values if finite_number(v)]
    mean = sum(valid) / len(valid) if valid else None
    return {"finiteCount": len(valid), "nullCount": sum(v is None for v in values),
            "nonfiniteCount": sum(v is not None and not finite_number(v) for v in values),
            "mean": mean, "populationStd": math.sqrt(sum((v-mean)**2 for v in valid)/len(valid)) if valid else None,
            "min": min(valid) if valid else None, "max": max(valid) if valid else None}


def bernoulli_response_metrics(prediction, rows):
    require(len(prediction) == len(rows), "BERNOULLI_RESPONSE_ROW_COUNT")
    raw = reference.response_metrics(prediction, rows)
    require(len(raw) == 2*len(rows), "BERNOULLI_RESPONSE_SCALE_COUNT")
    for i, record in enumerate(raw):
        row = rows[i//2]
        record.update(noiseReplica=row["noiseReplica"], noiseSeedSha256=row["noiseSeedSha256"])
    groups = []
    for family in data.DEV_FAMILIES:
        for direction in (1, -1):
            for scale in ("fast", "slow"):
                selected = [v for v in raw if (v["family"], v["direction"], v["scale"]) == (family, direction, scale)]
                replicas = [v["noiseReplica"] for v in selected]
                groups.append({"family": family, "direction": direction, "scale": scale,
                    "count": len(selected), "noiseReplicas": replicas,
                    "completeUniqueReplicas": sorted(replicas) == list(data.NOISE_REPLICAS),
                    "predictedMissingCrossingCount": sum(v["t50SampleBracket"] is None for v in selected),
                    "oracleMissingCrossingCount": sum(v["oracleT50SampleBracket"] is None for v in selected),
                    "missingLatencyCount": sum(v["latencyUpperBoundSeconds"] is None for v in selected),
                    "originalBoundsPassCount": sum(response_bounds(v)["pass"] for v in selected),
                    "statistics": {key: dispersion([metric_value(v, key) for v in selected]) for key in RESPONSE_NUMERIC_FIELDS}})
    return {"scope": "EXTRA_DIAGNOSTIC_NEVER_SELECTION_OR_PRIMARY_REPLACEMENT", "raw": raw, "groups": groups,
            "expectedMetricRecords": 48*len(data.NOISE_REPLICAS), "actualMetricRecords": len(raw),
            "complete": len(raw) == 48*len(data.NOISE_REPLICAS) and all(g["completeUniqueReplicas"] for g in groups),
            "nullsRetained": True, "stdDefinition": "POPULATION_OVER_FINITE_VALUES_WITH_EXPLICIT_MISSING_COUNTS"}


def pin_evaluation_inputs(run, rows):
    pins = {}
    for split in ("response", "history", "sparse", "bernoulli"):
        path = run / (split+"-inputs.jsonl")
        with path.open("xb") as handle:
            for row in rows[split]:
                handle.write(canonical(row)+b"\n")
        pins[split] = {"sha256": file_digest(path), "rows": len(rows[split])}
    write_json(run / "evaluation-inputs.json", {
        "beforeInference": True, "sameRealizedInputsForAllArms": True, "namespace": data.NAMESPACE,
        "seed": data.SEED, "splits": pins, "binarySlots": list(data.BINARY),
        "bernoulli": [{"family": row["family"], "direction": row["replicate"],
                       "noiseReplica": row["noiseReplica"], "noiseSeedSha256": row["noiseSeedSha256"],
                       "rowSha256": digest(canonical(row))} for row in rows["bernoulli"]]})


def evaluate_all(run, models, dev_rows, mean, deadline, device=None):
    device = torch.device("cpu") if device is None else device
    rows = {"dev": dev_rows, "response": data.response_rows(), "history": data.history_rows(),
            "sparse": data.sparse_response_rows(), "bernoulli": data.bernoulli_response_rows()}
    pin_evaluation_inputs(run, rows)
    batches = {key: pack(value, device) for key, value in rows.items()}
    outputs, counts, insertion = {}, {}, {}
    with (run / "evaluation-progress.jsonl").open("xb") as progress:
        for name, model in models.items():
            model.to(device)
            outputs[name], counts[name] = {}, {}
            for split, batch in batches.items():
                require(time.monotonic() < deadline, "RUN_TIME_BUDGET")
                counter = dict(eventCalls=0, eventRows=0, quietCalls=0, quietRows=0)
                outputs[name][split] = tuple(v.cpu() for v in rollout(model, name, batch, counter=counter, deadline=deadline))
                counts[name][split] = counter
                progress.write(canonical({"arm": name, "completedSplit": split, **counter})+b"\n")
                progress.flush()
            if name in ARMS:
                require(time.monotonic() < deadline, "RUN_TIME_BUDGET")
                counter = dict(eventCalls=0, eventRows=0, quietCalls=0, quietRows=0)
                insertion[name] = quiet_insertion(model, name, batches["dev"], counter)
                counts[name]["quietInsertion"] = counter
                progress.write(canonical({"arm": name, "completedSplit": "quietInsertion", **counter})+b"\n")
                progress.flush()
            model.cpu()
    batches = {split: cpu_batch(batch) for split, batch in batches.items()}
    for name in ("train-mean", "half-amplitude"):
        outputs[name] = {split: reference.cheap_control(name, outputs["E576"][split], batch, mean) for split, batch in batches.items()}
    outputs["oracle"] = {split: (batch["y"], batch["qy"]) for split, batch in batches.items()}
    write_json(run / "evaluation-counts.json", {"scope": "COMPLETED_EVALUATION_ONLY_EXCLUDES_TRAIN_SELECTION_RELOAD_GOLDEN", "device": str(device),
               "models": counts, "derivedControls": "NO_MODEL_CALLS"})
    write_json(run / "quiet-insertion.json", insertion)
    with (run / "dev-traces.jsonl").open("xb") as handle:
        for name, splits in outputs.items():
            for split, (p, q) in splits.items():
                p7, q7 = reference.mapped(p, q, rows[split])
                for i, row in enumerate(rows[split]):
                    require(time.monotonic() < deadline, "RUN_TIME_BUDGET")
                    handle.write(canonical({"arm": name, "split": split, "family": row["family"], "replicate": row["replicate"],
                                            "noiseReplica": row.get("noiseReplica"), "noiseSeedSha256": row.get("noiseSeedSha256"),
                                            "normalized16": p[i].tolist(), "quietNormalized16": q[i].tolist(),
                                            "raw7": p7[i].tolist(), "quietRaw7": q7[i].tolist()})+b"\n")
    return summarize(outputs, rows, batches), insertion


def load_run(run):
    frozen = read_json(run / "run-plan.json")
    require(frozen == plan(frozen["device"], frozen["learnedDir"]), "PLAN_OR_SOURCE_CHANGED")
    return frozen


def worker(run, deadline):
    frozen = load_run(run)
    write_json(run / "worker-start.json", {"status": "STARTED", "pid": os.getpid()})
    device = configure(frozen["device"], data.SEED)
    write_json(run / "allocator-limit.json", gpu_allocator_limit(device))
    original, _ = load_model(frozen["learnedDir"], ORIGINAL)
    require(original.hidden_size == 576 and not isinstance(original, EquilibriumGRU), "ORIGINAL_ARCHITECTURE")
    train_rows, dev_rows = data.dataset("train"), data.dataset("dev")
    pins = {}
    for split, rows in (("train", train_rows), ("dev", dev_rows)):
        with (run / (split+".jsonl")).open("xb") as handle:
            for row in rows:
                handle.write(canonical(row)+b"\n")
        pins[split] = file_digest(run / (split+".jsonl"))
    initial = snapshot(original)
    cpu_probe = pack(dev_rows[:4], torch.device("cpu"))
    original_prediction = rollout(original, "original-zero-equilibrium", cpu_probe)
    warm = {arm: max(float((a-b).abs().max()) for a, b in zip(original_prediction, rollout(training_start(initial, arm), arm, cpu_probe))) for arm in ARMS}
    write_json(run / "warmstart.json", {"maxAbs": warm, "tolerance": PARITY_TOLERANCE, "beforeAnyUpdate": True})
    require(all(v <= PARITY_TOLERANCE for v in warm.values()), "WARMSTART_MISMATCH_NO_UPDATES")
    train, dev = pack(train_rows, device), pack(dev_rows, device)
    mean = train["y"][:, data.BURN_IN:].mean((0, 1)).cpu()
    results, selected = {}, {}
    for arm in ARMS:
        results[arm], selected[arm] = train_arm(run, frozen, device, arm, initial, train, dev, deadline-5)
        require(results[arm]["parameterCount"] == frozen["parameterCounts"][arm], "PARAMETER_COUNT")
    write_json(run / "training-evidence.json", {"arms": results, "warmStartMaxAbs": warm, "datasets": pins,
               "gpu": gpu_stats(device), "qualityStatus": "NOT_YET_EVALUATED"})
    metrics, insertion = evaluate_all(run, {**selected, "O576-s0": selected["O576"]}, dev_rows, mean, deadline-5, device)
    for arm, model in selected.items():
        write_json(run / arm / "golden.json", golden(model, results[arm]["weightsSha256"], dev_rows[0]))
    report = {"format": "AFF-OBSERVATION-READOUT-1-training", "scope": "NEW_DEVELOPER_SYNTHETIC_ONLY",
              "planSha256": digest(canonical(frozen)), "environment": environment_record(torch, device),
              "datasets": pins, "arms": results, "warmStartMaxAbs": warm, "trainMean": mean.tolist(),
              "trainMeanOrigin": "TRAIN_POST_PREFIX_TARGETS_ONLY", "metrics": metrics,
              "ablation": {"O576-s0": "TRAINED_O_INFERENCE_ABLATION_ZERO_EXTRA_UPDATES_NOT_INDEPENDENT_BASELINE"},
              "quietInsertion": insertion, "developerDecision": acceptance(metrics, frozen),
              "gpu": gpu_stats(device), "allocatorLimit": gpu_allocator_limit(device),
              "evaluationDevice": str(device), "evaluationInputsSha256": file_digest(run / "evaluation-inputs.json"),
              "countsSha256": file_digest(run / "evaluation-counts.json"), "tracesSha256": file_digest(run / "dev-traces.jsonl"),
              "formalSealed": "NOT_RUN", "typescriptParity": "NOT_RUN", "devUsedForSelection": True,
              "elapsedSeconds": time.monotonic()-PROCESS_STARTED}
    write_json(run / "training-report.json", report)


def checkpoint_binding(directory, weights_hash, plan_hash, epoch, updates):
    checkpoint = read_json(directory / "checkpoint.json")
    raw = (directory / "checkpoint.f32le").read_bytes()
    parameters = [d["name"][len("parameter/"):] for d in checkpoint["tensors"] if d["name"].startswith("parameter/")]
    steps = {d["name"][len("adam/"):-len("/step")]: struct.unpack_from("<f", raw, d["offset"])[0]
             for d in checkpoint["tensors"] if d["name"].startswith("adam/") and d["name"].endswith("/step") and d["bytes"] == 4}
    return (checkpoint["epoch"] == epoch and checkpoint["weightsSha256"] == weights_hash and
            checkpoint["planSha256"] == plan_hash and checkpoint["checkpointSha256"] == digest(raw) and
            bool(parameters) and set(steps) == set(parameters) and all(v == updates for v in steps.values()) and
            bool(checkpoint["cpuRngHex"]) and checkpoint["restorable"] is False)


def reload_arm(run, arm, info, batch, plan_hash, final_epoch, deadline):
    require(time.monotonic() < deadline, "RUN_TIME_BUDGET")
    model, _ = load_model(run / arm, info["weightsSha256"])
    first, _ = load_model(run / (arm+"-initial"), info["initialWeightsSha256"])
    final, _ = load_model(run / (arm+"-final"), info["finalWeightsSha256"])
    ref = read_json(run / arm / "cpu-reference.json")
    require(ref["weightsSha256"] == info["weightsSha256"], "REFERENCE_BINDING")
    errors = [float((v-torch.tensor(ref[key])).abs().max()) for v, key in
              zip(rollout(model, arm, batch, deadline=deadline), ("eventPredictions", "quietPredictions"))]
    selected_updates = info["updates"] * info["selectedEpoch"] // final_epoch
    selected_bound = checkpoint_binding(run / arm, info["weightsSha256"], plan_hash, info["selectedEpoch"], selected_updates)
    final_bound = checkpoint_binding(run / (arm+"-final"), info["finalWeightsSha256"], plan_hash, final_epoch, info["updates"])
    return {"maxAbs": max(errors), "parityPassed": max(errors) <= PARITY_TOLERANCE,
            "actualDeltasMatch": delta_report(snapshot(first), snapshot(model)) == info["delta"] and
                                 delta_report(snapshot(first), snapshot(final)) == info["finalDelta"],
            "selectedCheckpointBindingMatch": selected_bound, "finalCheckpointBindingMatch": final_bound,
            "checkpointBindingMatch": selected_bound and final_bound,
            "selectedOptimizerUpdates": selected_updates, "finalOptimizerUpdates": info["updates"]}


def reload(run, deadline):
    frozen = load_run(run)
    configure("cpu", data.SEED)
    report = read_json(run / "training-report.json")
    require(report["planSha256"] == digest(canonical(frozen)), "REPORT_BINDING")
    rows = data.dataset("dev")
    require(digest(b"".join(canonical(r)+b"\n" for r in rows)) == report["datasets"]["dev"], "DATA_DRIFT")
    batch, results = pack(rows, torch.device("cpu")), {}
    for arm in ARMS:
        results[arm] = reload_arm(run, arm, report["arms"][arm], batch, digest(canonical(frozen)), frozen["epochs"], deadline)
    write_json(run / "reload-report.json", {"freshProcess": True, "pid": os.getpid(), "device": "cpu", "arms": results,
               "parityTolerance": PARITY_TOLERANCE,
               "pass": all(v["parityPassed"] and v["actualDeltasMatch"] and v["checkpointBindingMatch"] for v in results.values())})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    train = sub.add_parser("train")
    train.add_argument("--run-dir", required=True); train.add_argument("--device", required=True)
    train.add_argument("--learned-dir", required=True)
    for phase in ("_worker", "reload"):
        command = sub.add_parser(phase)
        command.add_argument("--run-dir", required=True)
        command.add_argument("--deadline-monotonic", type=float, required=True)
    args = parser.parse_args()
    check_temp_binding()
    run = external_path(args.run_dir)
    if args.command != "train":
        require(math.isfinite(args.deadline_monotonic), "FINITE_DEADLINE")
        return worker(run, args.deadline_monotonic) if args.command == "_worker" else reload(run, args.deadline_monotonic)
    frozen = plan(args.device, str(Path(args.learned_dir).resolve()))
    run.mkdir()
    write_json(run / "INDEX.json", {"scope": "NEW_AFF_OBSERVATION_READOUT_1", "planSha256": digest(canonical(frozen))})
    write_json(run / "run-plan.json", frozen)
    (run / "temp").mkdir()
    environment = {**os.environ, **{key: str(run / "temp") for key in ("TEMP", "TMP", "TMPDIR")},
                   "PYTHONDONTWRITEBYTECODE": "1", "OMP_NUM_THREADS": "1", "MKL_NUM_THREADS": "1"}
    deadline = PROCESS_STARTED + MAX_SECONDS
    try:
        for phase in ("_worker", "reload"):
            remaining = deadline-time.monotonic()
            require(remaining > 0, "RUN_TIME_BUDGET")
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
        updates = all(v["updateScopeValid"] and v["allTrainableGroupsHadGradient"] for v in report["arms"].values())
        write_json(run / "stage-result.json", {"status": "COMPLETED" if numeric and updates else "REJECTED_NUMERICS_OR_UPDATES",
                   "numericalPass": numeric, "updateScopePass": updates, "developerPass": report["developerDecision"]["developerPass"],
                   "formalSealed": "NOT_RUN", "typescriptParity": "NOT_RUN", "elapsedSeconds": time.monotonic()-PROCESS_STARTED})
        require(numeric and updates, "NUMERICAL_OR_UPDATE_REJECTION_METRICS_RETAINED")
    except BaseException as error:
        write_json(run / "failure.json", {"status": "FAILED_OR_UNKNOWN", "type": type(error).__name__,
                   "message": str(error)[:512], "elapsedSeconds": time.monotonic()-PROCESS_STARTED, "retry": "NONE"})
        raise


if __name__ == "__main__":
    main()
