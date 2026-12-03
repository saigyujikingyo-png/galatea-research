"""AFF-DYN-2: finite, fresh developer training; no activation or sealed reader."""
from __future__ import annotations

import argparse
import math
import os
from pathlib import Path
import subprocess
import sys
import time

sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent / "affect-core"))
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
import torch
import data
from model import (CurrentMLP, LeakyGRU, delta_report, export_model, install, load_model,
                   normalized, save_checkpoint, snapshot, write_checkpoint)
from protocol import (canonical, check_temp_binding, digest, environment_record, event_input,
                      external_path, file_digest, read_json, require, write_json)
from train_worker import configure, golden, gpu_allocator_limit, gpu_stats

BASE = "f29554e77065700259afe2b8a9fdf868e7584f0f"
MAPPING_SHA256 = "2d4f84edac23d5d4eb43db82d0c20c5e4a8825cdb5fd123c20f69f8040986e18"
ORIGINAL = {"learned": "0c3b334597318a4428ccaba18d97e0b9cbf7a4353e4b62051fb5cadbfcf3c0c2",
            "mlp": "53cb514683292f3737ab3d1edd82681b43171cb2dbf8f2766092212376510d4b",
            "reset": "4e042520dbff16f59ad4d2c23bdceb5325c5ed8e8c14185a7ea8af5a10ed2121"}
ARMS = ("A", "B", "C")
MAX_SECONDS = 600
PARITY_TOLERANCE = 2e-6


def source_hashes():
    paths = [HERE / n for n in ("data.py", "experiment.py", "PROTOCOL.md")]
    paths += [HERE.parent / "affect-core" / n for n in ("model.py", "protocol.py", "train_worker.py", "synthetic.py")]
    paths += [HERE.parent / "affect-dynamics-20261105/data.py", ROOT / "src/affect-output-dynamics.ts"]
    return {str(p.relative_to(ROOT)).replace("\\", "/"): file_digest(p) for p in paths}


def plan(device, originals):
    require(device == "cpu" or (device.startswith("cuda:") and device[5:].isdigit()), "EXPLICIT_DEVICE")
    require(digest((ROOT / "src/affect-output-dynamics.ts").read_bytes().replace(b"\r\n", b"\n")) == MAPPING_SHA256,
            "RAW7_MAPPING_CHANGED")
    return {"format": "AFF-DYN-2", "base": BASE, "seed": data.SEED, "hiddenSize": 576,
            "epochs": 72, "selectionEpochs": [24, 48, 72], "batchSize": 16, "bptt": 96,
            "updatesPerArm": 432, "totalUpdates": 1296, "eventExposuresPerArm": 663552,
            "supervisedEventExposuresPerArm": 608256, "lr": 1e-4, "tauLr": .005, "msWeight": .01,
            "scaleFloorSquared": .0025, "horizonsSeconds": list(data.HORIZONS),
            "families": {"train": list(data.TRAIN_FAMILIES), "dev": list(data.DEV_FAMILIES)},
            "trajectoriesPerFamily": 4, "eventsPerTrajectory": 96, "burnIn": 8,
            "device": device, "dtype": "float32", "threads": 1, "maxSeconds": MAX_SECONDS,
            "maxGpuAllocatorBytes": 2 * 1024**3, "originals": originals, "originalWeightSha256": ORIGINAL,
            "sourceSha256": source_hashes(), "selection": "MIN_DEV_LEVEL_24_48_72_EARLIEST_TIE",
            "parityTolerance": PARITY_TOLERANCE, "formalSealed": "NOT_RUN_NO_READER"}


def row_pairs(row):
    n = len(row["events"])
    result = []
    for hi, horizon in enumerate(data.HORIZONS):
        pairs = data.event_pairs(row, horizon)
        for qi, anchor in enumerate(row["quietIndices"]):
            if anchor >= row["burnIn"] and not row["events"][anchor].get("reset", False):
                pairs.append((anchor, n + qi * len(data.HORIZONS) + hi))
        result.append(pairs)
    return result


def fit_scales(rows):
    """Only frozen train families may set the per-horizon/per-coordinate denominator."""
    require(rows and all(row["family"] in data.TRAIN_FAMILIES for row in rows), "TRAIN_ONLY_SCALES")
    sums, counts = [[0.] * 16 for _ in data.HORIZONS], [[0] * 16 for _ in data.HORIZONS]
    for row in rows:
        y = row["targets"] + [v for branch in row["quietTargets"] for v in branch]
        for hi, pairs in enumerate(row_pairs(row)):
            for a, b in pairs:
                for j in range(16):
                    sums[hi][j] += (y[b][j] - y[a][j]) ** 2
                    counts[hi][j] += 1
    require(all(c > 0 for group in counts for c in group), "EMPTY_TRAIN_HORIZON")
    scales = [[max(.0025, s / n) for s, n in zip(ss, nn)] for ss, nn in zip(sums, counts)]
    return {"format": "AFF-DYN-2-train-only-scales", "families": sorted({r["family"] for r in rows}),
            "rowsSha256": digest(canonical(rows)), "horizonsSeconds": list(data.HORIZONS),
            "sumSquaredTargetDelta": sums, "scalarPairCounts": counts, "scaleSquared": scales,
            "floorSquared": .0025, "usesDev": False}


def pack(rows, device):
    require(rows and len({len(r["events"]) for r in rows}) == 1 and
            all(r["quietIndices"] == rows[0]["quietIndices"] for r in rows), "UNIFORM_BATCH_LAYOUT")
    result = {"x": torch.tensor([[event_input(e) for e in r["events"]] for r in rows], device=device),
              "dt": torch.tensor([[e["elapsedMs"] for e in r["events"]] for r in rows], device=device),
              "reset": torch.tensor([[e.get("reset", False) for e in r["events"]] for r in rows], device=device),
              "y": torch.tensor([r["targets"] for r in rows], device=device),
              "qy": torch.tensor([r["quietTargets"] for r in rows], device=device),
              "quietIndices": rows[0]["quietIndices"], "burnIn": rows[0]["burnIn"],
              "rowPairs": [row_pairs(r) for r in rows]}
    return batch_from(result, list(range(len(rows))))


def batch_from(packed, indices):
    result = {k: packed[k][indices] for k in ("x", "dt", "reset", "y", "qy")}
    result.update(quietIndices=packed["quietIndices"], burnIn=packed["burnIn"],
                  rowPairs=[packed["rowPairs"][i] for i in indices])
    result["pairs"] = [torch.tensor([(r, a, b) for r, ps in enumerate(result["rowPairs"]) for a, b in ps[h]],
                                    dtype=torch.long, device=result["x"].device).reshape(-1, 3)
                       for h in range(len(data.HORIZONS))]
    return result


def training_start(tensors, arm):
    model = install(LeakyGRU(tensors["tau_ms"].numel()), tensors)
    with torch.no_grad():
        model.log_tau_offset.copy_(torch.log(tensors["tau_ms"] / model.base_tau_ms))
        model.imported_tau_ms = model.base_tau_ms.new_empty(0)
        model.project_tau()
    model.requires_grad_(arm != "C")
    model.head.requires_grad_(True)
    return model.train()


def forward(model, mode, packed, counter=None):
    x, dt = packed["x"], packed["dt"]
    hidden = None if isinstance(model, CurrentMLP) else model.initial(len(x))
    events, branches = [], []
    for i in range(x.shape[1]):
        if isinstance(model, CurrentMLP):
            prediction = model(x[:, i])
        else:
            hidden = torch.where(packed["reset"][:, i, None], torch.zeros_like(hidden), hidden)
            prediction, hidden = model.step(x[:, i], hidden, dt[:, i], reset=mode == "reset")
        events.append(normalized(prediction))
        if counter is not None:
            counter["eventCalls"] = counter.get("eventCalls", 0) + 1
            counter["eventRows"] = counter.get("eventRows", 0) + len(x)
        if i in packed["quietIndices"]:
            quiet = []
            for delay in data.HORIZONS:
                if isinstance(model, CurrentMLP):
                    quiet.append(events[-1])
                    if counter is not None:
                        counter["heldQuietRows"] = counter.get("heldQuietRows", 0) + len(x)
                else:
                    # Each branch gets the ORIGINAL endpoint state, never the previous branch.
                    value, _ = model.step(torch.zeros_like(x[:, i]), hidden.clone(),
                                          dt.new_full((len(x),), delay * 1000), event=False)
                    quiet.append(normalized(value))
                    if counter is not None:
                        counter["quietCalls"] = counter.get("quietCalls", 0) + 1
                        counter["quietRows"] = counter.get("quietRows", 0) + len(x)
            branches.append(torch.stack(quiet, 1))
    return torch.stack(events, 1), torch.stack(branches, 1)


def loss_terms(prediction, quiet, packed, scales):
    y, qy = packed["y"].to(prediction.dtype), packed["qy"].to(prediction.dtype)
    event = (prediction[:, packed["burnIn"]:] - y[:, packed["burnIn"]:]).square().mean()
    qerror = (quiet - qy).square()
    qloss = qerror.mean()
    p = torch.cat((prediction, quiet.flatten(1, 2)), 1)
    target = torch.cat((y, qy.flatten(1, 2)), 1)
    scale = prediction.new_tensor(scales["scaleSquared"])
    sums, counts = [], []
    for rows in packed["pairs"]:
        require(len(rows) > 0, "EMPTY_HORIZON_BATCH")
        r, a, b = rows.unbind(1)
        error = (p[r, b] - p[r, a]) - (target[r, b] - target[r, a])
        sums.append(error.square().sum(0))
        counts.append(len(rows))
    numerator = torch.stack(sums)
    denominator = prediction.new_tensor(counts)[:, None].expand(-1, 16)
    per_coordinate = numerator / denominator
    return {"level": .75 * event + .25 * qloss, "event": event, "quiet": qloss,
            "quietByHorizon": qerror.mean((0, 1, 3)), "ms": (per_coordinate / scale).mean(),
            "deltaMseByHorizonFeature": per_coordinate, "deltaNumerator": numerator,
            "scalarPairCounts": denominator}


@torch.no_grad()
def rollout(model, mode, packed, batch_size=16, counter=None):
    result = [forward(model, mode, batch_from(packed, list(range(i, min(i + batch_size, len(packed["x"]))))), counter)
              for i in range(0, len(packed["x"]), batch_size)]
    return tuple(torch.cat([r[j] for r in result]) for j in (0, 1))


def metrics(prediction, quiet, packed, scales):
    # Whole-population numerators/counts; never average unequal batch means.
    values = loss_terms(prediction.double(), quiet.double(), packed, scales)
    result = {k: float(values[k]) for k in ("level", "event", "quiet", "ms")}
    result.update({k: values[k].tolist() for k in ("quietByHorizon", "deltaMseByHorizonFeature", "deltaNumerator", "scalarPairCounts")})
    result["featureMse"] = (prediction[:, packed["burnIn"]:].double() - packed["y"][:, packed["burnIn"]:].double()).square().mean((0, 1)).tolist()
    return result


def train_arm(run, frozen, device, arm, initial, train, dev, scales, deadline):
    model = training_start(initial, arm).to(device)
    first = snapshot(model)
    initial_manifest = export_model(run / (arm + "-initial"), model, first)
    trainable = [p for p in model.parameters() if p.requires_grad]
    core = [p for name, p in model.named_parameters() if p.requires_grad and name != "log_tau_offset"]
    groups = [{"params": core, "lr": frozen["lr"]}]
    if model.log_tau_offset.requires_grad:
        groups.append({"params": [model.log_tau_offset], "lr": frozen["tauLr"]})
    optimizer = torch.optim.Adam(groups, betas=(.9, .999), eps=1e-8, weight_decay=0, foreach=False, fused=False)
    gradients = {n: {"trainable": p.requires_grad, "nonzero": False, "maxAbs": 0.} for n, p in model.named_parameters()}
    best, updates, exposures, supervised, log = None, 0, 0, 0, []
    started = time.monotonic()
    with (run / (arm + "-training.jsonl")).open("xb") as stream:
        for epoch in range(1, frozen["epochs"] + 1):
            order = torch.randperm(len(train["x"]), generator=torch.Generator().manual_seed(data.SEED + epoch)).tolist()
            objectives = []
            for start in range(0, len(order), frozen["batchSize"]):
                require(time.monotonic() < deadline, "RUN_TIME_BUDGET")
                batch = batch_from(train, order[start:start + frozen["batchSize"]])
                optimizer.zero_grad(set_to_none=True)
                p, q = forward(model, arm, batch)
                loss = loss_terms(p, q, batch, scales)
                objective = loss["level"] + (0 if arm == "A" else frozen["msWeight"]) * loss["ms"]
                require(bool(torch.isfinite(objective)), "NONFINITE_LOSS")
                objective.backward()
                for name, param in model.named_parameters():
                    if not param.requires_grad:
                        require(param.grad is None, "FROZEN_GRADIENT")
                        continue
                    require(param.grad is not None and bool(torch.isfinite(param.grad).all()), "INVALID_GRADIENT")
                    magnitude = float(param.grad.abs().max())
                    gradients[name]["nonzero"] |= magnitude > 0
                    gradients[name]["maxAbs"] = max(gradients[name]["maxAbs"], magnitude)
                torch.nn.utils.clip_grad_norm_(trainable, 1., error_if_nonfinite=True)
                optimizer.step(); model.project_tau()
                require(all(bool(torch.isfinite(p).all()) for p in model.parameters()), "NONFINITE_PARAMETER")
                objectives.append(float(objective.detach()))
                updates += 1
                exposures += batch["x"].shape[0] * batch["x"].shape[1]
                supervised += batch["x"].shape[0] * (batch["x"].shape[1] - batch["burnIn"])
            entry = {"epoch": epoch, "updates": updates, "eventExposures": exposures,
                     "supervisedEventExposures": supervised, "onlineObjective": sum(objectives) / len(objectives),
                     "gradients": {k: dict(v) for k, v in gradients.items()}, "gpu": gpu_stats(device)}
            if epoch in frozen["selectionEpochs"]:
                prediction = rollout(model, arm, dev)
                entry["dev"] = metrics(*prediction, dev, scales)
                if best is None or entry["dev"]["level"] < best["metrics"]["level"]:
                    best = {"epoch": epoch, "metrics": entry["dev"], "weights": snapshot(model),
                            "predictions": tuple(v.cpu() for v in prediction),
                            "checkpoint": save_checkpoint(run, model, optimizer, epoch, digest(canonical(frozen)))}
            log.append(entry)
            stream.write(canonical(entry) + b"\n"); stream.flush()
            print(canonical({"arm": arm, "epoch": epoch, "updates": updates, "onlineObjective": entry["onlineObjective"]}).decode(), flush=True)
    require(best is not None and updates == frozen["updatesPerArm"], "UPDATE_COUNT")
    require(exposures == frozen["eventExposuresPerArm"] and supervised == frozen["supervisedEventExposuresPerArm"], "EXPOSURE_COUNT")
    final = snapshot(model)
    final_manifest = export_model(run / (arm + "-final"), model, final)
    manifest = export_model(run / arm, model, best["weights"])
    write_checkpoint(run / arm, best["checkpoint"], manifest["weightsSha256"])
    selected = install(LeakyGRU(model.hidden_size), best["weights"])
    cpu_dev = {**dev, **{k: dev[k].cpu() for k in ("x", "dt", "reset", "y", "qy")}}
    cpu_dev = batch_from(cpu_dev, list(range(len(dev["x"]))))
    cpu_prediction = rollout(selected, arm, cpu_dev)
    parity = max(float((a - b).abs().max()) for a, b in zip(cpu_prediction, best["predictions"]))
    write_json(run / arm / "selected-device-reference.json", {"weightsSha256": manifest["weightsSha256"],
               "eventPredictions": best["predictions"][0].tolist(), "quietPredictions": best["predictions"][1].tolist()})
    write_json(run / arm / "cpu-reference.json", {"weightsSha256": manifest["weightsSha256"],
               "eventPredictions": cpu_prediction[0].tolist(), "quietPredictions": cpu_prediction[1].tolist()})
    changes = delta_report(first, best["weights"])
    scope_ok = all(v["changedElements"] > 0 if arm != "C" or n in ("weight_out", "bias_out") else v["changedElements"] == 0
                   for n, v in changes.items())
    result = {"weightsSha256": manifest["weightsSha256"], "initialWeightsSha256": initial_manifest["weightsSha256"],
              "finalWeightsSha256": final_manifest["weightsSha256"], "delta": changes, "finalDelta": delta_report(first, final),
              "selectedEpoch": best["epoch"], "updates": updates, "eventExposures": exposures,
              "supervisedEventExposures": supervised, "gradients": gradients, "updateScopeValid": scope_ok,
              "allTrainableGroupsHadGradient": all(v["nonzero"] for v in gradients.values() if v["trainable"]),
              "parameterCount": sum(p.numel() for p in model.parameters()),
              "trainableParameterCount": sum(p.numel() for p in trainable), "selectedDeviceCpuMaxAbs": parity,
              "parityPassed": parity <= PARITY_TOLERANCE, "parityTolerance": PARITY_TOLERANCE,
              "selectedDev": best["metrics"], "trainingCurve": log, "gpu": gpu_stats(device),
              "elapsedSeconds": time.monotonic() - started}
    write_json(run / (arm + "-report.json"), result)  # Persist even when numerical parity rejects the arm.
    return result, selected


def curve_stats(prediction, targets, rows):
    p, y = prediction.double(), targets.double()
    errors, jumps = [], {k: [] for k in ("same-mask", "body-mask-switch", "other-mask-switch")}
    for r, row in enumerate(rows):
        for i in range(row["burnIn"] + 1, len(row["events"])):
            a, b = row["events"][i - 1], row["events"][i]
            key = ("body-mask-switch" if a["mask"][:2] != b["mask"][:2] else
                   "same-mask" if a["mask"] == b["mask"] else "other-mask-switch")
            change = p[r, i] - p[r, i - 1]
            jumps[key].append(float(change.abs().max()))
            if key == "same-mask" and not b.get("reset", False):
                errors.append((change - y[r, i] + y[r, i - 1]).square())
    valid = p[:, rows[0]["burnIn"]:]
    target = y[:, rows[0]["burnIn"]:]
    endpoints = (valid < .02) | (valid > .98)
    return {"mse": float((valid - target).square().mean()),
            "sameMaskResidualDeltaMse": float(torch.stack(errors).mean()) if errors else None,
            "sameMaskScalarCount": len(errors) * p.shape[-1],
            "nearEndpointCount": int(endpoints.sum()), "coordinates": valid.numel(),
            "nearEndpointRate": float(endpoints.double().mean()),
            "interiorTargetEndpointCount": int((endpoints & (target >= .02) & (target <= .98)).sum()),
            "adjacent": {k: {"transitions": len(v), "max": max(v, default=None),
                              "abovePoint2": sum(x > .2 for x in v)} for k, v in jumps.items()}}


def mapped(curves, quiet, rows):
    p = [[data.raw7(v, e["mask"]) for v, e in zip(curve, row["events"])]
         for curve, row in zip(curves.tolist(), rows)]
    q = [[[data.raw7(v, row["events"][index]["mask"]) for v in branch]
          for index, branch in zip(row["quietIndices"], branches)] for row, branches in zip(rows, quiet.tolist())]
    return torch.tensor(p, dtype=torch.float64), torch.tensor(q, dtype=torch.float64)


def physical_errors(p, q, y, qy, packed):
    predicted, truth = torch.cat((p, q.flatten(1, 2)), 1), torch.cat((y, qy.flatten(1, 2)), 1)
    result = []
    for h, pairs in zip(data.HORIZONS, packed["pairs"]):
        r, a, b = pairs.cpu().unbind(1)
        squared = ((predicted[r, b] - predicted[r, a]) - (truth[r, b] - truth[r, a])).square()
        result.append({"seconds": h, "numerator": squared.sum(0).tolist(),
                       "scalarPairCounts": [len(pairs)] * p.shape[-1], "mse": float(squared.mean())})
    return result


def response_metrics(prediction, rows):
    result = []
    grid = [math.exp(math.log(600) * i / 64) for i in range(65)]
    for p, row in zip(prediction.tolist(), rows):
        times = row["timesSeconds"]
        before, onset = times.index(899), times.index(900)
        for slot, horizon, label in ((0, 60, "fast"), (1, 600, "slow")):
            end = times.index(900 + horizon)
            indices = list(range(onset, end + 1))
            start_y, end_y = row["targets"][before][slot], row["targets"][end][slot]
            amplitude = end_y - start_y
            direction = 1 if amplitude > 0 else -1
            threshold = (start_y + end_y) / 2
            def crossing(values):
                for position, i in enumerate(indices):
                    if direction * (values[i][slot] - threshold) >= 0:
                        upper = times[i] - 900
                        lower = times[indices[position - 1]] - 900 if position else 0
                        return {"lowerSeconds": lower, "upperSeconds": upper,
                                "lowerInclusive": position == 0}
                return None
            predicted_crossing, oracle_crossing = crossing(p), crossing(row["targets"])
            # The candidate's first observed crossing gives an upper bound even
            # if it crossed and returned between observations. The analytical
            # held-step oracle is monotone, so its previous below-threshold time
            # is a valid lower bound. No unbounded linear interpolation is used.
            latency_upper = (predicted_crossing["upperSeconds"] - oracle_crossing["lowerSeconds"]
                             if predicted_crossing is not None and oracle_crossing is not None else None)
            integral = sum((abs(p[a][slot] - row["targets"][a][slot]) + abs(p[b][slot] - row["targets"][b][slot]))
                           * (times[b] - times[a]) / 2 for a, b in zip(indices, indices[1:]))
            x0, equilibrium = row["stepState"][slot], row["stepControl"]
            # Fit the observable output response, not hidden-unit tau labels.
            def fit_error(tau):
                return sum((p[i][slot] - (equilibrium + (x0 - equilibrium) * math.exp(-(times[i] - 900 + 15) / tau))) ** 2
                           for i in indices) / len(indices)
            estimate = min(grid, key=lambda tau: (fit_error(tau), tau))
            result.append({"family": row["family"], "direction": row["replicate"], "scale": label,
                           "amplitudeRatio": (p[end][slot] - p[before][slot]) / amplitude,
                           "t50Seconds": predicted_crossing["upperSeconds"] if predicted_crossing else None,
                           "oracleT50Seconds": oracle_crossing["upperSeconds"] if oracle_crossing else None,
                           "crossingMeaning": "FIRST_OBSERVED_CROSSING_BRACKET_NO_INTERPOLATION",
                           "t50SampleBracket": predicted_crossing, "oracleT50SampleBracket": oracle_crossing,
                           "latencyUpperBoundSeconds": latency_upper,
                           "maxPostStepSamplingGapSeconds": max(times[b] - times[a] for a, b in zip(indices, indices[1:])),
                           "integralAbsoluteError": integral, "estimatedTauSeconds": estimate,
                           "trueTauSeconds": row["tauSeconds"][slot],
                           "tauRelativeError": abs(estimate / row["tauSeconds"][slot] - 1),
                           "tauFitMse": fit_error(estimate)})
    return result


def history_metrics(prediction, rows):
    result = []
    for i in range(0, len(rows), 2):
        gap = rows[i + 1]["targets"][-1][1] - rows[i]["targets"][-1][1]
        result.append({"family": rows[i]["family"], "identicalFinalInput":
                       event_input(rows[i]["events"][-1]) == event_input(rows[i + 1]["events"][-1]),
                       "targetSlowGap": gap,
                       "amplitudeRatio": float(prediction[i + 1, -1, 1] - prediction[i, -1, 1]) / gap})
    return result


def cheap_control(name, reference, packed, mean):
    p, q = reference
    if name in ("zero", "train-mean", "first-frame"):
        v = torch.zeros_like(mean) if name == "zero" else mean
        if name == "first-frame":
            return p[:, :1].expand_as(p).clone(), p[:, :1, None].expand_as(q).clone()
        return v.expand_as(p).clone(), v.expand_as(q).clone()
    if name == "half-amplitude":
        return .5 + .5 * (p - .5), .5 + .5 * (q - .5)
    require(name == "lowpass-60s", "CONTROL_NAME")
    smoothed = [p[:, 0]]
    for i in range(1, p.shape[1]):
        decay = torch.exp(-packed["dt"][:, i, None] / 60000)
        smoothed.append(decay * smoothed[-1] + (1 - decay) * p[:, i - 1])
    values = torch.stack(smoothed, 1)
    branches = [torch.stack([math.exp(-h / 60) * values[:, index] + (1 - math.exp(-h / 60)) * p[:, index]
                             for h in data.HORIZONS], 1) for index in packed["quietIndices"]]
    return values, torch.stack(branches, 1)


def summarize_outputs(outputs, rows, packed, scales):
    result = {}
    for name, splits in outputs.items():
        p, q = splits["dev"]
        p7, q7 = mapped(p, q, rows["dev"])
        y7, qy7 = mapped(packed["dev"]["y"], packed["dev"]["qy"], rows["dev"])
        twins = [(p7[i + 2, data.BURN_IN:] - p7[i + 3, data.BURN_IN:]).square()
                 for i in range(0, len(rows["dev"]), 4)]
        result[name] = {"objective": metrics(p, q, packed["dev"], scales),
                        "raw16Normalized": curve_stats(p, packed["dev"]["y"], rows["dev"]),
                        "raw7": curve_stats(p7, y7, rows["dev"]),
                        "raw16DeltaByHorizon": physical_errors(p.double(), q.double(), packed["dev"]["y"].double(), packed["dev"]["qy"].double(), packed["dev"]),
                        "raw7DeltaByHorizon": physical_errors(p7, q7, y7, qy7, packed["dev"]),
                        "raw7NoiseTwinMse": float(torch.stack(twins).mean()),
                        "noiseTwinScalarCount": sum(v.numel() for v in twins),
                        "response": response_metrics(splits["response"][0], rows["response"]),
                        "history": history_metrics(splits["history"][0], rows["history"])}
    return result


def response_ok(items):
    return all(v["latencyUpperBoundSeconds"] is not None and
               v["latencyUpperBoundSeconds"] <= (2 if v["scale"] == "fast" else 15) and
               .85 <= v["amplitudeRatio"] <= 1.15 for v in items)


def acceptance(metrics):
    a, b, c, mean = (metrics[k] for k in ("A", "B", "C", "train-mean"))
    aa, bb = a["objective"], b["objective"]
    tau_gates = {}
    for label in ("fast", "slow"):
        errors = sorted(v["tauRelativeError"] for v in b["response"] if v["scale"] == label)
        median = (errors[(len(errors) - 1) // 2] + errors[len(errors) // 2]) / 2
        tau_gates[label] = {"medianRelativeError": median, "maxRelativeError": max(errors),
                            "pass": median <= .25 and max(errors) <= .5}
    negative = {}
    for name in ("zero", "train-mean", "first-frame", "half-amplitude", "lowpass-60s"):
        v = metrics[name]
        predicts = v["objective"]["level"] <= .9 * mean["objective"]["level"]
        responds = response_ok(v["response"])
        negative[name] = {"predictionGate": predicts, "responseGate": responds, "rejected": not (predicts and responds)}
    gates = {"predictionNoninferiority": bb["level"] <= 1.02 * aa["level"] and
              all(y <= 1.1 * x for x, y in zip(aa["featureMse"], bb["featureMse"])),
             "beatsTrainMean": bb["level"] <= .9 * mean["objective"]["level"],
             "multiHorizonResidualImprovement": bb["ms"] <= .8 * aa["ms"],
             "sameMaskRaw16JitterImprovement": b["raw16Normalized"]["sameMaskResidualDeltaMse"] <= .8 * a["raw16Normalized"]["sameMaskResidualDeltaMse"],
             "raw7NoiseJitterImprovement": b["raw7NoiseTwinMse"] <= .8 * a["raw7NoiseTwinMse"],
             "noHorizonRegression": all(y["mse"] <= 1.1 * x["mse"] for key in ("raw16DeltaByHorizon", "raw7DeltaByHorizon")
                                        for x, y in zip(a[key], b[key])),
             "longQuietImprovement": all(bb["quietByHorizon"][h] <= .9 * v["objective"]["quietByHorizon"][h]
                                          for h in (3, 4) for v in (a, c)),
             "responseAmplitudeAndLatency": response_ok(b["response"]),
             "responseIntegralNoninferiority": all(y["integralAbsoluteError"] <= 1.1 * x["integralAbsoluteError"] for x, y in zip(a["response"], b["response"])),
             "effectiveFastSlowTimeScales": all(v["pass"] for v in tau_gates.values()),
             "historyPreserved": all(v["identicalFinalInput"] and .5 <= v["amplitudeRatio"] <= 1.5 for v in b["history"]),
             "negativeControlsRejected": all(v["rejected"] for v in negative.values())}
    return {"gates": gates, "developerPass": all(gates.values()), "tauFit": tau_gates,
            "negativeControls": negative, "meaning": "FRESH_SYNTHETIC_DEV_ONLY_NOT_FORMAL_OR_EMOTION"}


def evaluate_all(run, models, dev_rows, mean, scales):
    rows = {"dev": dev_rows, "response": data.response_rows(), "history": data.history_rows()}
    packed = {k: pack(v, torch.device("cpu")) for k, v in rows.items()}
    outputs, actual_counts = {}, {}
    for name, model in models.items():
        outputs[name], actual_counts[name] = {}, {}
        for split, batch in packed.items():
            counter = {key: 0 for key in ("eventCalls", "eventRows", "quietCalls", "quietRows", "heldQuietRows")}
            outputs[name][split] = rollout(model, name, batch, counter=counter)
            actual_counts[name][split] = counter
    write_json(run / "evaluation-prediction-counts.json", {
        "scope": "COMPLETED_EVALUATE_ALL_MODEL_CALLS_ONLY_EXCLUDES_TRAIN_SELECTION_RELOAD_GOLDEN",
        "counts": actual_counts, "derivedControls": "NO_MODEL_CALLS",
        "responseEventsPerRow": len(rows["response"][0]["events"]),
        "previousResponseEventsPerRow": 35,
        "responseEventRowsIncreasePerModel": len(rows["response"]) * (len(rows["response"][0]["events"]) - 35),
        "totalBudgetSecondsUnchanged": MAX_SECONDS})
    for name in ("zero", "train-mean", "first-frame", "half-amplitude", "lowpass-60s"):
        outputs[name] = {split: cheap_control(name, outputs["A"][split], batch, mean) for split, batch in packed.items()}
    outputs["oracle"] = {split: (batch["y"], batch["qy"]) for split, batch in packed.items()}
    with (run / "dev-traces.jsonl").open("xb") as handle:
        for name, splits in outputs.items():
            for split, (p, q) in splits.items():
                p7, q7 = mapped(p, q, rows[split])
                for i, row in enumerate(rows[split]):
                    handle.write(canonical({"arm": name, "split": split, "family": row["family"], "replicate": row["replicate"],
                                             "normalized16": p[i].tolist(), "quietNormalized16": q[i].tolist(),
                                             "raw7": p7[i].tolist(), "quietRaw7": q7[i].tolist()}) + b"\n")
    return summarize_outputs(outputs, rows, packed, scales)


def load_run(run):
    frozen = read_json(run / "run-plan.json")
    require(frozen == plan(frozen["device"], frozen["originals"]), "PLAN_OR_SOURCE_CHANGED")
    return frozen


def worker(run):
    frozen = load_run(run)
    write_json(run / "worker-start.json", {"status": "STARTED", "pid": os.getpid()})
    started = time.monotonic()
    device = configure(frozen["device"], data.SEED)
    originals = {name: load_model(frozen["originals"][name], pin)[0] for name, pin in ORIGINAL.items()}
    require(originals["learned"].hidden_size == originals["reset"].hidden_size == 576 and originals["mlp"].width == 1012,
            "ORIGINAL_ARCHITECTURES")
    train_rows, dev_rows = data.dataset("train"), data.dataset("dev")
    pins = {}
    for split, rows in (("train", train_rows), ("dev", dev_rows)):
        with (run / (split + ".jsonl")).open("xb") as handle:
            for row in rows:
                handle.write(canonical(row) + b"\n")
        pins[split] = file_digest(run / (split + ".jsonl"))
    scales = fit_scales(train_rows)
    write_json(run / "train-scales.json", scales)
    train, dev = pack(train_rows, device), pack(dev_rows, device)
    mean = train["y"][:, data.BURN_IN:].mean((0, 1)).cpu()
    initial = snapshot(originals["learned"])
    cpu = pack(dev_rows[:2], torch.device("cpu"))
    warm = max(float((a - b).abs().max()) for a, b in zip(rollout(originals["learned"], "learned", cpu),
                                                        rollout(training_start(initial, "A"), "A", cpu)))
    results, selected = {}, {}
    for arm in ARMS:
        results[arm], selected[arm] = train_arm(run, frozen, device, arm, initial, train, dev, scales, started + MAX_SECONDS)
        require(results[arm]["parameterCount"] == 1091536 and results[arm]["trainableParameterCount"] == (9232 if arm == "C" else 1091536), "PARAMETER_COUNT")
    metrics_result = evaluate_all(run, {**selected, **originals}, dev_rows, mean, scales)
    for arm, model in selected.items():
        write_json(run / arm / "golden.json", golden(model, results[arm]["weightsSha256"], dev_rows[0]))
    report = {"format": "AFF-DYN-2-training", "scope": "FRESH_DEVELOPER_SYNTHETIC_ONLY", "planSha256": digest(canonical(frozen)),
              "environment": environment_record(torch, device), "datasets": pins, "trainScalesSha256": file_digest(run / "train-scales.json"),
              "arms": results, "trainMean": mean.tolist(), "trainMeanOrigin": "TRAIN_POST_PREFIX_TARGETS_ONLY",
              "warmStartMaxAbs": warm, "warmStartParityPassed": warm <= PARITY_TOLERANCE,
              "originalAnchors": {n: {"weightsSha256": ORIGINAL[n], "newUpdates": 0, "exposureMatched": False} for n in originals},
              "metrics": metrics_result, "developerDecision": acceptance(metrics_result),
              "evaluationPredictionCountsSha256": file_digest(run / "evaluation-prediction-counts.json"),
              "gpu": gpu_stats(device), "allocatorLimit": gpu_allocator_limit(device),
              "gpuPeakScope": "CUMULATIVE_WORKER_ALLOCATOR_NOT_CONTEXT_OR_PROCESS_RSS", "elapsedSeconds": time.monotonic() - started,
              "tracesSha256": file_digest(run / "dev-traces.jsonl"), "formalSealed": "NOT_RUN", "typescriptParity": "NOT_RUN",
              "originalAFFDYN1Status": "ORIGINAL_RUN_REJECTED_CPU_PARITY_UNCHANGED"}
    # Quality, gradients and artifacts survive a numerical rejection.
    write_json(run / "training-report.json", report)


def reload(run):
    frozen = load_run(run)
    device = configure("cpu", data.SEED)
    report = read_json(run / "training-report.json")
    require(report["planSha256"] == digest(canonical(frozen)), "REPORT_BINDING")
    for split in ("train", "dev"):
        require(file_digest(run / (split + ".jsonl")) == report["datasets"][split], "DATA_DRIFT")
    require(file_digest(run / "train-scales.json") == report["trainScalesSha256"], "SCALE_DRIFT")
    require(file_digest(run / "evaluation-prediction-counts.json") == report["evaluationPredictionCountsSha256"], "EVALUATION_COUNTS_DRIFT")
    rows = data.dataset("dev")
    require(digest(b"".join(canonical(r) + b"\n" for r in rows)) == report["datasets"]["dev"], "REGENERATED_DEV_DRIFT")
    packed, result = pack(rows, device), {}
    for arm in ARMS:
        info = report["arms"][arm]
        model, _ = load_model(run / arm, info["weightsSha256"])
        initial, _ = load_model(run / (arm + "-initial"), info["initialWeightsSha256"])
        final, _ = load_model(run / (arm + "-final"), info["finalWeightsSha256"])
        actual = rollout(model, arm, packed)
        ref = read_json(run / arm / "cpu-reference.json")
        require(ref["weightsSha256"] == info["weightsSha256"], "REFERENCE_BINDING")
        errors = [float((x - torch.tensor(ref[k])).abs().max()) for x, k in zip(actual, ("eventPredictions", "quietPredictions"))]
        delta_ok = delta_report(snapshot(initial), snapshot(model)) == info["delta"] and delta_report(snapshot(initial), snapshot(final)) == info["finalDelta"]
        checkpoint = read_json(run / arm / "checkpoint.json")
        checkpoint_ok = (checkpoint["epoch"] == info["selectedEpoch"] and checkpoint["weightsSha256"] == info["weightsSha256"] and
                         checkpoint["planSha256"] == digest(canonical(frozen)) and checkpoint["checkpointSha256"] == file_digest(run / arm / "checkpoint.f32le"))
        result[arm] = {"maxAbs": max(errors), "parityPassed": max(errors) <= PARITY_TOLERANCE,
                       "actualDeltasMatch": delta_ok, "checkpointBindingMatch": checkpoint_ok}
    write_json(run / "reload-report.json", {"device": "cpu", "arms": result, "parityTolerance": PARITY_TOLERANCE,
               "pass": all(v["parityPassed"] and v["actualDeltasMatch"] and v["checkpointBindingMatch"] for v in result.values())})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    train = sub.add_parser("train")
    train.add_argument("--run-dir", required=True)
    train.add_argument("--device", required=True)
    for name in ORIGINAL:
        train.add_argument("--" + name + "-dir", required=True)
    for name in ("_worker", "reload"):
        sub.add_parser(name).add_argument("--run-dir", required=True)
    args = parser.parse_args()
    check_temp_binding()
    run = external_path(args.run_dir)
    if args.command != "train":
        return worker(run) if args.command == "_worker" else reload(run)
    frozen = plan(args.device, {n: str(Path(getattr(args, n + "_dir")).resolve()) for n in ORIGINAL})
    run.mkdir()
    write_json(run / "INDEX.json", {"scope": "AFF-DYN-2_NEW_DEVELOPER_EXPERIMENT", "planSha256": digest(canonical(frozen))})
    write_json(run / "run-plan.json", frozen)
    (run / "temp").mkdir()
    environment = {**os.environ, **{k: str(run / "temp") for k in ("TEMP", "TMP", "TMPDIR")},
                   "PYTHONDONTWRITEBYTECODE": "1", "OMP_NUM_THREADS": "1", "MKL_NUM_THREADS": "1"}
    started = time.monotonic()
    try:
        for phase in ("_worker", "reload"):
            remaining = MAX_SECONDS - (time.monotonic() - started)
            require(remaining > 0, "RUN_TIME_BUDGET")
            child_env = dict(environment)
            if phase == "reload" or args.device == "cpu":
                child_env["CUDA_VISIBLE_DEVICES"] = "-1"
            with (run / (phase + ".stdout.log")).open("xb") as out, (run / (phase + ".stderr.log")).open("xb") as err:
                child = subprocess.run([sys.executable, "-I", "-B", str(Path(__file__)), phase, "--run-dir", str(run)],
                                       env=child_env, stdin=subprocess.DEVNULL, stdout=out, stderr=err, timeout=remaining, check=False)
            require(child.returncode == 0, phase.upper() + "_FAILED")
        report, cpu = read_json(run / "training-report.json"), read_json(run / "reload-report.json")
        numerical = report["warmStartParityPassed"] and cpu["pass"] and all(v["parityPassed"] for v in report["arms"].values())
        updates = all(v["updateScopeValid"] and v["allTrainableGroupsHadGradient"] for v in report["arms"].values())
        write_json(run / "stage-result.json", {"status": "COMPLETED" if numerical and updates else "REJECTED_NUMERICS_OR_UPDATE_SCOPE",
                   "numericalPass": numerical, "updateScopePass": updates, "developerPass": report["developerDecision"]["developerPass"],
                   "elapsedSeconds": time.monotonic() - started, "formalSealed": "NOT_RUN", "typescriptParity": "NOT_RUN"})
        require(numerical and updates, "NUMERICAL_OR_UPDATE_REJECTION_METRICS_RETAINED")
    except BaseException as error:
        write_json(run / "failure.json", {"status": "FAILED_OR_UNKNOWN", "exception": type(error).__name__,
                   "message": str(error)[:512], "elapsedSeconds": time.monotonic() - started, "retry": "NONE"})
        raise


if __name__ == "__main__":
    main()
