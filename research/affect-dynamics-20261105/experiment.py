"""AFF-DYN-1 finite train/dev experiment. No production activation or sealed reader."""
from __future__ import annotations

import argparse
import gc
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

BASE = "4da680e8592891be62f698e13017ed1b92ec0f3a"
MAPPING_SHA256 = "2d4f84edac23d5d4eb43db82d0c20c5e4a8825cdb5fd123c20f69f8040986e18"
ORIGINAL = {
    "learned": "0c3b334597318a4428ccaba18d97e0b9cbf7a4353e4b62051fb5cadbfcf3c0c2",
    "mlp": "53cb514683292f3737ab3d1edd82681b43171cb2dbf8f2766092212376510d4b",
    "reset": "4e042520dbff16f59ad4d2c23bdceb5325c5ed8e8c14185a7ea8af5a10ed2121",
}
ARMS = ("A", "B", "C")
MAX_SECONDS = 600


def source_hashes():
    paths = [HERE / name for name in ("data.py", "experiment.py", "PROTOCOL.md")]
    paths += [HERE.parent / "affect-core" / name for name in ("model.py", "protocol.py", "train_worker.py", "synthetic.py")]
    paths += [ROOT / "src/affect-output-dynamics.ts"]
    return {str(path.relative_to(ROOT)).replace("\\", "/"): file_digest(path) for path in paths}


def plan(device, originals):
    require(device == "cpu" or (device.startswith("cuda:") and device[5:].isdigit()), "EXPLICIT_DEVICE")
    mapping = (ROOT / "src/affect-output-dynamics.ts").read_bytes().replace(b"\r\n", b"\n")
    require(digest(mapping) == MAPPING_SHA256, "RAW7_MAPPING_CHANGED")
    return {"format": "AFF-DYN-1", "base": BASE, "scope": "NEW_SYNTHETIC_DEVELOPER_EXPERIMENT_ONLY",
            "seed": data.SEED, "hiddenSize": 576, "epochs": 12, "selectionEpochs": [4, 8, 12],
            "batchSize": 16, "bptt": 32, "updatesPerArm": 216, "totalUpdates": 648,
            "lr": 1e-4, "deltaWeight": .25, "eventWeight": .75, "quietWeight": .25,
            "device": device, "dtype": "float32", "threads": 1, "maxSeconds": MAX_SECONDS,
            "maxGpuAllocatorBytes": 2 * 1024**3, "families": {"train": list(data.TRAIN_FAMILIES), "dev": list(data.DEV_FAMILIES)},
            "trajectoriesPerFamily": 4, "eventsPerTrajectory": 96, "horizonSeconds": 15,
            "quietSeconds": list(data.QUIET_SECONDS), "originals": originals,
            "originalWeightSha256": ORIGINAL, "sourceSha256": source_hashes(),
            "selection": "LOWEST_DEV_LEVEL_LOSS_AT_4_8_12_EARLIEST_TIE", "formalSealed": "NOT_RUN_NO_READER"}


def pack(rows, device):
    # This is the ONLY observation-to-model boundary: no labels, oracle states, family or tau.
    return {"x": torch.tensor([[event_input(e) for e in row["events"]] for row in rows], device=device),
            "dt": torch.tensor([[e["elapsedMs"] for e in row["events"]] for row in rows], device=device),
            "mask": torch.tensor([[e["mask"] for e in row["events"]] for row in rows], device=device),
            "y": torch.tensor([row["targets"] for row in rows], device=device),
            "qy": torch.tensor([row["quietTargets"] for row in rows], device=device)}


def training_start(tensors, arm):
    """Recover trainable tau explicitly; install/load_model deliberately remains inference-only."""
    model = LeakyGRU(tensors["tau_ms"].numel())
    install(model, tensors)
    with torch.no_grad():
        model.log_tau_offset.copy_(torch.log(tensors["tau_ms"] / model.base_tau_ms))
        model.imported_tau_ms = model.base_tau_ms.new_empty(0)
        model.project_tau()
    model.requires_grad_(arm != "C")
    model.head.requires_grad_(True)
    return model.train()


def forward_block(model, mode, x, dt, hidden):
    events = []
    for i in range(x.shape[1]):
        if isinstance(model, CurrentMLP):
            prediction = model(x[:, i])
        else:
            prediction, hidden = model.step(x[:, i], hidden, dt[:, i], reset=mode == "reset")
        events.append(normalized(prediction))
    event_values = torch.stack(events, 1)
    quiet = []
    for delay in data.QUIET_SECONDS:
        if isinstance(model, CurrentMLP):
            quiet.append(event_values[:, -1])  # No new observation: frozen MLP holds its last answer.
        else:
            p, _ = model.step(torch.zeros_like(x[:, -1]), hidden,
                              dt.new_full((x.shape[0],), delay * 1000), event=False)
            quiet.append(normalized(p))
    return event_values, torch.stack(quiet, 1), hidden


def losses(prediction, quiet, targets, quiet_targets, elapsed, mask, *, include_delta_totals=False):
    event_loss = (prediction - targets).square().mean()
    quiet_loss = (quiet - quiet_targets).square().mean()
    # Only adjacent same-mask events inside each BPTT block. No reset/mask-switch continuity claim.
    valid = (mask[:, 1:] == mask[:, :-1]).all(-1)
    scale = (elapsed[:, 1:] / 15000).clamp_min(1).unsqueeze(-1)
    event_error = ((prediction[:, 1:] - prediction[:, :-1] - targets[:, 1:] + targets[:, :-1]) / scale).square()
    pred_branch = torch.cat((prediction[:, -1:], quiet), 1)
    true_branch = torch.cat((targets[:, -1:], quiet_targets), 1)
    branch_scale = prediction.new_tensor([1., 14 / 15, 45 / 15]).clamp_min(1).reshape(1, 3, 1)
    branch_error = ((pred_branch[:, 1:] - pred_branch[:, :-1] - true_branch[:, 1:] + true_branch[:, :-1]) / branch_scale).square()
    count = valid.sum() * 16 + branch_error.numel()
    numerator = (event_error * valid.unsqueeze(-1)).sum() + branch_error.sum()
    result = {"level": .75 * event_loss + .25 * quiet_loss, "event": event_loss, "quiet": quiet_loss, "delta": numerator / count}
    if include_delta_totals:
        result.update(deltaNumerator=numerator, deltaCount=count)
    return result


@torch.no_grad()
def rollout(model, mode, packed, batch_size=16):
    event_batches, quiet_batches = [], []
    for start in range(0, packed["x"].shape[0], batch_size):
        x, dt = packed["x"][start:start + batch_size], packed["dt"][start:start + batch_size]
        hidden = None if isinstance(model, CurrentMLP) else model.initial(x.shape[0])
        events, quiets = [], []
        for offset in range(0, x.shape[1], 32):
            p, q, hidden = forward_block(model, mode, x[:, offset:offset + 32], dt[:, offset:offset + 32], hidden)
            events.append(p)
            quiets.append(q)
        event_batches.append(torch.cat(events, 1).cpu())
        quiet_batches.append(torch.stack(quiets, 1).cpu())
    return torch.cat(event_batches), torch.cat(quiet_batches)


def objective_metrics(prediction, quiet, packed):
    y, qy, dt, masks = (packed[k].cpu() for k in ("y", "qy", "dt", "mask"))
    sums = {key: 0. for key in ("level", "event", "quiet")}
    blocks, delta_count, delta_numerator = 0, 0, 0.
    for block, offset in enumerate(range(0, y.shape[1], 32)):
        end = offset + 32
        result = losses(prediction[:, offset:end], quiet[:, block], y[:, offset:end], qy[:, block],
                        dt[:, offset:end], masks[:, offset:end], include_delta_totals=True)
        for key in sums:
            sums[key] += float(result[key])
        # Different mask patterns admit different pair counts in each block.
        delta_numerator += float(result["deltaNumerator"])
        delta_count += int(result["deltaCount"])
        blocks += 1
    return {**{key: value / blocks for key, value in sums.items()},
            "delta": delta_numerator / delta_count,
            "featureMse": (prediction - y).double().square().mean((0, 1)).tolist()}


def train_arm(run, frozen, device, arm, initial, train, dev, deadline):
    started = time.monotonic()
    model = training_start(initial, arm).to(device)
    first = snapshot(model)
    initial_manifest = export_model(run / (arm + "-initial"), model, first)
    parameters = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.Adam(parameters, lr=frozen["lr"], betas=(.9, .999), eps=1e-8,
                                 weight_decay=0, foreach=False, fused=False)
    gradients = {name: {"trainable": p.requires_grad, "nonzero": False, "maxAbs": 0.}
                 for name, p in model.named_parameters()}
    best, log, updates = None, [], 0
    for epoch in range(1, frozen["epochs"] + 1):
        order = torch.randperm(train["x"].shape[0], generator=torch.Generator().manual_seed(data.SEED + epoch)).tolist()
        epoch_losses = []
        for start in range(0, len(order), frozen["batchSize"]):
            batch = {key: value[order[start:start + frozen["batchSize"]]] for key, value in train.items()}
            hidden = model.initial(batch["x"].shape[0])
            for block, offset in enumerate(range(0, batch["x"].shape[1], 32)):
                require(time.monotonic() < deadline, "RUN_TIME_BUDGET")
                end = offset + 32
                optimizer.zero_grad(set_to_none=True)
                p, q, hidden = forward_block(model, arm, batch["x"][:, offset:end], batch["dt"][:, offset:end], hidden)
                loss = losses(p, q, batch["y"][:, offset:end], batch["qy"][:, block],
                              batch["dt"][:, offset:end], batch["mask"][:, offset:end])
                objective = loss["level"] + (0 if arm == "A" else frozen["deltaWeight"]) * loss["delta"]
                require(bool(torch.isfinite(objective)), "NONFINITE_LOSS")
                objective.backward()
                for name, param in model.named_parameters():
                    if not param.requires_grad:
                        require(param.grad is None, "FROZEN_CORE_RECEIVED_GRADIENT")
                        continue
                    require(param.grad is not None and bool(torch.isfinite(param.grad).all()), "INVALID_GRADIENT")
                    magnitude = float(param.grad.abs().max())
                    gradients[name]["nonzero"] |= magnitude > 0
                    gradients[name]["maxAbs"] = max(gradients[name]["maxAbs"], magnitude)
                torch.nn.utils.clip_grad_norm_(parameters, 1., error_if_nonfinite=True)
                optimizer.step()
                model.project_tau()
                hidden = hidden.detach()
                require(all(bool(torch.isfinite(p).all()) for p in model.parameters()), "NONFINITE_PARAMETER")
                epoch_losses.append(float(objective.detach()))
                updates += 1
        entry = {"epoch": epoch, "updates": updates, "onlineObjective": sum(epoch_losses) / len(epoch_losses)}
        if epoch in frozen["selectionEpochs"]:
            dev_prediction = rollout(model, arm, dev)
            metrics = objective_metrics(*dev_prediction, dev)
            entry["dev"] = metrics
            if best is None or metrics["level"] < best["metrics"]["level"]:
                best = {"epoch": epoch, "metrics": metrics, "weights": snapshot(model), "predictions": dev_prediction,
                        "checkpoint": save_checkpoint(run, model, optimizer, epoch, digest(canonical(frozen)))}
        log.append(entry)
        print(canonical({"arm": arm, **entry}).decode("ascii"), flush=True)
    require(updates == frozen["updatesPerArm"] and best is not None, "UPDATE_OR_SELECTION_COUNT")
    final = snapshot(model)
    final_manifest = export_model(run / (arm + "-final"), model, final)
    manifest = export_model(run / arm, model, best["weights"])
    write_checkpoint(run / arm, best["checkpoint"], manifest["weightsSha256"])
    delta = delta_report(first, best["weights"])
    require(all(value["nonzero"] for value in gradients.values() if value["trainable"]), "NO_REAL_GRADIENT")
    require(all(value["changedElements"] > 0 if arm != "C" or name in ("weight_out", "bias_out")
                else value["changedElements"] == 0 for name, value in delta.items()), "TENSOR_UPDATE_SCOPE")
    selected = install(LeakyGRU(model.hidden_size), best["weights"])
    cpu_dev = {key: value.cpu() for key, value in dev.items()}
    p, q = rollout(selected, arm, cpu_dev)
    device_error = max(float((actual - expected).abs().max()) for actual, expected in zip((p, q), best["predictions"]))
    require(device_error <= 2e-6, "SELECTED_DEVICE_CPU_PARITY")
    write_json(run / arm / "reload-reference.json", {"weightsSha256": manifest["weightsSha256"],
               "eventPredictions": p.tolist(), "quietPredictions": q.tolist()})
    result = {"weightsSha256": manifest["weightsSha256"], "initialWeightsSha256": initial_manifest["weightsSha256"],
              "finalWeightsSha256": final_manifest["weightsSha256"], "selectedEpoch": best["epoch"],
              "updatesCompleted": updates, "selectedUpdates": best["epoch"] * updates // frozen["epochs"],
              "parameterCount": sum(p.numel() for p in model.parameters()),
              "trainableParameterCount": sum(p.numel() for p in parameters), "delta": delta,
              "finalDelta": delta_report(first, final), "gradients": gradients, "epochs": log,
              "selectedDev": best["metrics"], "selectedDeviceCpuMaxError": device_error,
              "elapsedSeconds": time.monotonic() - started, "gpu": gpu_stats(device)}
    del model, optimizer, parameters, best
    gc.collect()
    return result, selected


def quantile(values, probability):
    if not values:
        return None
    values = sorted(values)
    return values[max(0, math.ceil(probability * len(values)) - 1)]


def curve_metrics(curves, targets, rows):
    strata = {key: {"jump": [], "rate": []} for key in ("all", "same-mask", "body-mask-switch", "other-mask-switch")}
    endpoint = spurious = total = 0
    squared = [0.] * len(curves[0][0])
    points = 0
    for curve, truth, row in zip(curves, targets, rows):
        for predicted, actual in zip(curve, truth):
            points += 1
            for index, (p, y) in enumerate(zip(predicted, actual)):
                squared[index] += (p - y)**2
                endpoint += p < .02 or p > .98
                spurious += (p < .02 or p > .98) and .02 <= y <= .98
                total += 1
        for i in range(1, len(curve)):
            previous, current = row["events"][i - 1], row["events"][i]
            key = ("body-mask-switch" if previous["mask"][:2] != current["mask"][:2] else
                   "same-mask" if previous["mask"] == current["mask"] else "other-mask-switch")
            jump = max(abs(a - b) for a, b in zip(curve[i - 1], curve[i]))
            seconds = current["elapsedMs"] / 1000
            for category in ("all", key):
                strata[category]["jump"].append(jump)
                if seconds > 0:
                    strata[category]["rate"].append(jump / seconds)
    return {"mse": sum(squared) / total, "featureMse": [value / points for value in squared],
            "endpoint": {"coordinates": total, "nearEndpointCount": endpoint, "nearEndpointRate": endpoint / total,
                         "interiorTargetEndpointCount": spurious},
            "adjacent": {key: {"transitions": len(v["jump"]), "max": max(v["jump"], default=None),
                                "p95": quantile(v["jump"], .95), "p99": quantile(v["jump"], .99),
                                "abovePoint2": sum(x > .2 for x in v["jump"]),
                                "maxPerSecond": max(v["rate"], default=None)} for key, v in strata.items()}}


def response_metrics(predictions, rows):
    result = []
    for prediction, row in zip(predictions.tolist(), rows):
        times, current = [], 0.
        for event in row["events"]:
            current += event["elapsedMs"] / 1000
            times.append(current)
        before, onset = times.index(59), times.index(60)
        start, end = row["targets"][before][0], row["targets"][-1][0]
        amplitude, direction = end - start, 1 if end > start else -1
        threshold = (start + end) / 2
        crossed = [t - 60 for t, p in zip(times[onset:], prediction[onset:]) if direction * (p[0] - threshold) >= 0]
        integral = 0.
        for i in range(onset + 1, len(times)):
            errors = [abs(prediction[j][0] - row["targets"][j][0]) for j in (i - 1, i)]
            integral += sum(errors) / 2 * (times[i] - times[i - 1])
        result.append({"family": row["family"], "direction": direction, "t50Seconds": min(crossed) if crossed else None,
                       "amplitudeRatio": (prediction[-1][0] - prediction[before][0]) / amplitude,
                       "integralAbsoluteError": integral})
    return result


def history_metrics(predictions, rows):
    p = predictions.tolist()
    result = []
    for i in range(0, len(rows), 2):
        same = event_input(rows[i]["events"][-1]) == event_input(rows[i + 1]["events"][-1])
        expected = rows[i + 1]["targets"][-1][1] - rows[i]["targets"][-1][1]
        actual = p[i + 1][-1][1] - p[i][-1][1]
        result.append({"family": rows[i]["family"], "identicalFinalInput": same,
                       "targetSlowGap": expected, "predictedSlowGap": actual, "amplitudeRatio": actual / expected})
    return result


def cheap_control(name, reference, packed, mean):
    p, q = reference
    if name in ("zero", "center", "train-mean"):
        v = torch.zeros(16) if name == "zero" else torch.full((16,), .5) if name == "center" else mean
        return v.expand_as(p).clone(), v.expand_as(q).clone()
    if name == "first-frame":
        return p[:, :1].expand_as(p).clone(), p[:, :1, None].expand_as(q).clone()
    require(name == "lowpass-60s", "CONTROL_NAME")
    # Deliberately sluggish evaluation-only control; causal previous target, no future value.
    smooth = [p[:, 0]]
    for i in range(1, p.shape[1]):
        decay = torch.exp(-packed["dt"][:, i].cpu().unsqueeze(-1) / 60000)
        smooth.append(decay * smooth[-1] + (1 - decay) * p[:, i - 1])
    smoothed = torch.stack(smooth, 1)
    quiet = []
    for end in range(32, p.shape[1] + 32, 32):
        index = min(end, p.shape[1]) - 1
        quiet.append(torch.stack([math.exp(-delay / 60) * smoothed[:, index] +
                                 (1 - math.exp(-delay / 60)) * p[:, index] for delay in data.QUIET_SECONDS], 1))
    return smoothed, torch.stack(quiet, 1)


def acceptance(metrics):
    a, b, c, mean = (metrics[key] for key in ("A", "B", "C", "train-mean"))
    aa, bb = a["objective"], b["objective"]
    level_ok = bb["level"] <= 1.02 * aa["level"] and all(y <= 1.1 * x for x, y in zip(aa["featureMse"], bb["featureMse"]))
    response_ok = all(x["t50Seconds"] is not None and y["t50Seconds"] is not None and
                      y["t50Seconds"] <= x["t50Seconds"] + 5 and .85 <= y["amplitudeRatio"] <= 1.15 and
                      y["integralAbsoluteError"] <= 1.1 * x["integralAbsoluteError"]
                      for x, y in zip(a["response"], b["response"]))
    negative = {}
    for name in ("zero", "center", "train-mean", "first-frame", "lowpass-60s"):
        item = metrics[name]
        # A negative control must actually fail a prediction/response criterion, not be labelled bad by name.
        predicts = item["objective"]["level"] <= .9 * mean["objective"]["level"]
        responds = all(v["t50Seconds"] is not None and .85 <= v["amplitudeRatio"] <= 1.15
                       for v in item["response"])
        negative[name] = {"predictionGate": predicts, "responseGate": responds, "rejected": not (predicts and responds)}
    gates = {"predictionNoninferiority": level_ok, "beatsTrainMean": bb["level"] <= .9 * mean["objective"]["level"],
             "temporalDeltaImprovement": bb["delta"] <= .8 * aa["delta"],
             "quietImprovementOverA": bb["quiet"] <= .9 * aa["quiet"],
             "quietImprovementOverHeadOnlyC": bb["quiet"] <= .9 * c["objective"]["quiet"],
             "responseNotSluggish": response_ok,
             "historyPreserved": all(v["identicalFinalInput"] and .5 <= v["amplitudeRatio"] <= 1.5 for v in b["history"]),
             "negativeControlsRejected": all(item["rejected"] for item in negative.values())}
    return {"gates": gates, "developerPass": all(gates.values()), "negativeControls": negative,
            "meaning": "CONJUNCTIVE_SYNTHETIC_DEV_ONLY_NOT_FORMAL_OR_EMOTION", "formalSealed": "NOT_RUN"}


def evaluate_all(run, models, dev_rows, mean):
    rows = {"dev": dev_rows, "response": data.response_rows(), "history": data.history_rows(), "endpoint": data.endpoint_rows()}
    packed = {name: pack(value, torch.device("cpu")) for name, value in rows.items()}
    outputs = {name: {split: rollout(model, name, tensors) for split, tensors in packed.items()} for name, model in models.items()}
    for control in ("zero", "center", "train-mean", "first-frame", "lowpass-60s"):
        outputs[control] = {split: cheap_control(control, outputs["A"][split], tensors, mean) for split, tensors in packed.items()}
    outputs["oracle"] = {split: (tensors["y"], tensors["qy"]) for split, tensors in packed.items()}
    results = {}
    with (run / "dev-traces.jsonl").open("xb") as handle:
        for name, output in outputs.items():
            p, q = output["dev"]
            curves, targets = p.tolist(), packed["dev"]["y"].tolist()
            mapped = [[data.raw7(v, e["mask"]) for v, e in zip(curve, row["events"])] for curve, row in zip(curves, dev_rows)]
            mapped_targets = [[data.raw7(v, e["mask"]) for v, e in zip(curve, row["events"])] for curve, row in zip(targets, dev_rows)]
            branch_p, branch_y, branch_rows = [], [], []
            for i, row in enumerate(dev_rows):
                for block, end in enumerate(range(32, len(row["events"]) + 32, 32)):
                    index = min(end, len(row["events"])) - 1
                    branch_p.append([curves[i][index], *q[i, block].tolist()])
                    branch_y.append([targets[i][index], *packed["dev"]["qy"][i, block].tolist()])
                    branch_rows.append({"events": [{"mask": row["events"][index]["mask"], "elapsedMs": dt}
                                                    for dt in (0., 1000., 14000., 45000.)]})
            branch_mapped = [[data.raw7(v, event["mask"]) for v, event in zip(curve, row["events"])]
                             for curve, row in zip(branch_p, branch_rows)]
            branch_mapped_y = [[data.raw7(v, event["mask"]) for v, event in zip(curve, row["events"])]
                               for curve, row in zip(branch_y, branch_rows)]
            results[name] = {"objective": objective_metrics(p, q, packed["dev"]),
                             "raw16Normalized": curve_metrics(curves, targets, dev_rows),
                             "raw7": curve_metrics(mapped, mapped_targets, dev_rows),
                             "quietBranchRaw16Normalized": curve_metrics(branch_p, branch_y, branch_rows),
                             "quietBranchRaw7": curve_metrics(branch_mapped, branch_mapped_y, branch_rows),
                             "response": response_metrics(output["response"][0], rows["response"]),
                             "history": history_metrics(output["history"][0], rows["history"]),
                             "legitimateEndpointProbe": curve_metrics(output["endpoint"][0].tolist(),
                                                                      packed["endpoint"]["y"].tolist(), rows["endpoint"])}
            for split, (values, quiets) in output.items():
                for index, row in enumerate(rows[split]):
                    value = values[index].tolist()
                    handle.write(canonical({"arm": name, "split": split, "family": row["family"], "replicate": row["replicate"],
                        "raw16": [data.raw_values(v) for v in value], "quietNormalized16": quiets[index].tolist(),
                        "quietRaw7": [[data.raw7(v, row["events"][min((block + 1) * 32, len(value)) - 1]["mask"])
                                       for v in branch] for block, branch in enumerate(quiets[index].tolist())],
                        "raw7": [data.raw7(v, e["mask"]) for v, e in zip(value, row["events"])]}) + b"\n")
    return results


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
            "ORIGINAL_MODEL_ARCHITECTURE")
    initial = snapshot(originals["learned"])
    train_rows, dev_rows = data.dataset("train"), data.dataset("dev")
    dataset_pins = {}
    for split, rows in (("train", train_rows), ("dev", dev_rows)):
        with (run / (split + ".jsonl")).open("xb") as handle:
            for row in rows:
                handle.write(canonical(row) + b"\n")
        dataset_pins[split] = file_digest(run / (split + ".jsonl"))
    train, dev = pack(train_rows, device), pack(dev_rows, device)
    mean = train["y"].mean((0, 1)).cpu()
    # Before training, check that recovering tau has not materially changed the original function.
    cpu_dev = {key: value[:2].cpu() for key, value in dev.items()}
    recovered = training_start(initial, "A")
    warm_error = max(float((a - b).abs().max()) for a, b in
                     zip(rollout(originals["learned"], "learned", cpu_dev), rollout(recovered, "A", cpu_dev)))
    require(warm_error <= 2e-6, "WARM_START_PARITY")
    del recovered
    results, selected = {}, {}
    for arm in ARMS:
        results[arm], selected[arm] = train_arm(run, frozen, device, arm, initial, train, dev, started + MAX_SECONDS)
        require(results[arm]["parameterCount"] == 1091536 and
                results[arm]["trainableParameterCount"] == (9232 if arm == "C" else 1091536), "PARAMETER_COUNT")
    models = {**selected, **originals}
    metrics = evaluate_all(run, models, dev_rows, mean)
    for arm, model in selected.items():
        write_json(run / arm / "golden.json", golden(model, results[arm]["weightsSha256"], dev_rows[0]))
        results[arm]["goldenSha256"] = file_digest(run / arm / "golden.json")
        results[arm]["reloadReferenceSha256"] = file_digest(run / arm / "reload-reference.json")
    write_json(run / "training-report.json", {"format": "AFF-DYN-1-training", "planSha256": digest(canonical(frozen)),
        "environment": environment_record(torch, device), "allocatorLimit": gpu_allocator_limit(device),
        "datasets": dataset_pins, "arms": results, "warmStartMaxNormalizedError": warm_error,
        "originalAnchors": {name: {"weightsSha256": ORIGINAL[name], "parameterCount": sum(p.numel() for p in model.parameters()),
                                  "newUpdates": 0, "exposureMatchedToABC": False} for name, model in originals.items()},
        "trainMean": mean.tolist(), "metrics": metrics, "developerDecision": acceptance(metrics),
        "tracesSha256": file_digest(run / "dev-traces.jsonl"), "gpu": gpu_stats(device),
        "gpuPeakScope": "CUMULATIVE_SINGLE_WORKER_ALLOCATOR_CONTEXT_EXCLUDED",
        "elapsedSeconds": time.monotonic() - started, "formalSealed": "NOT_RUN", "typescriptParity": "NOT_RUN"})


def reload(run):
    frozen = load_run(run)
    write_json(run / "reload-start.json", {"status": "STARTED", "pid": os.getpid()})
    device = configure("cpu", data.SEED)
    report = read_json(run / "training-report.json")
    require(report["planSha256"] == digest(canonical(frozen)), "REPORT_BINDING")
    rows = data.dataset("dev")
    require(digest(b"".join(canonical(row) + b"\n" for row in rows)) == report["datasets"]["dev"], "DEV_DRIFT")
    for split in ("train", "dev"):
        require(file_digest(run / (split + ".jsonl")) == report["datasets"][split], "DATA_FILE_DRIFT")
    require(file_digest(run / "dev-traces.jsonl") == report["tracesSha256"], "TRACE_DRIFT")
    packed, result = pack(rows, device), {}
    for arm in ARMS:
        info = report["arms"][arm]
        require(file_digest(run / arm / "golden.json") == info["goldenSha256"] and
                file_digest(run / arm / "reload-reference.json") == info["reloadReferenceSha256"], "REFERENCE_FILE_DRIFT")
        model, _ = load_model(run / arm, info["weightsSha256"])
        reference = read_json(run / arm / "reload-reference.json")
        require(reference["weightsSha256"] == info["weightsSha256"], "REFERENCE_BINDING")
        expected = (torch.tensor(reference["eventPredictions"]), torch.tensor(reference["quietPredictions"]))
        actual = rollout(model, arm, packed)
        error = max(float((a - b).abs().max()) for a, b in zip(actual, expected))
        require(error <= 2e-6, "FRESH_CPU_RELOAD_MISMATCH")
        initial, _ = load_model(run / (arm + "-initial"), info["initialWeightsSha256"])
        final, _ = load_model(run / (arm + "-final"), info["finalWeightsSha256"])
        require(delta_report(snapshot(initial), snapshot(model)) == info["delta"] and
                delta_report(snapshot(initial), snapshot(final)) == info["finalDelta"], "ACTUAL_UPDATE_MISMATCH")
        checkpoint = read_json(run / arm / "checkpoint.json")
        require(checkpoint["epoch"] == info["selectedEpoch"] and checkpoint["weightsSha256"] == info["weightsSha256"] and
                checkpoint["planSha256"] == digest(canonical(frozen)) and
                checkpoint["checkpointSha256"] == file_digest(run / arm / "checkpoint.f32le"), "CHECKPOINT_BINDING")
        result[arm] = {"maxNormalizedError": error, "deltaVerified": True, "weightsSha256": info["weightsSha256"]}
    write_json(run / "reload-report.json", {"status": "PASS", "arms": result, "device": "cpu",
                                          "planSha256": digest(canonical(frozen)), "formalSealed": "NOT_RUN"})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    train = sub.add_parser("train")
    train.add_argument("--run-dir", required=True)
    train.add_argument("--device", required=True)
    for name in ORIGINAL:
        train.add_argument("--" + name + "-dir", required=True)
    for command in ("_worker", "reload"):
        sub.add_parser(command).add_argument("--run-dir", required=True)
    args = parser.parse_args()
    check_temp_binding()
    run = external_path(args.run_dir)
    if args.command != "train":
        return worker(run) if args.command == "_worker" else reload(run)
    originals = {name: str(Path(getattr(args, name + "_dir")).resolve()) for name in ORIGINAL}
    frozen = plan(args.device, originals)
    run.mkdir()  # A used/failed/unknown directory is never continued or overwritten.
    write_json(run / "INDEX.json", {"scope": "AFF-DYN-1_NEW_SYNTHETIC_DEVELOPER_ONLY", "planSha256": digest(canonical(frozen))})
    write_json(run / "run-plan.json", frozen)
    temp = run / "temp"
    temp.mkdir()
    environment = {**os.environ, "TEMP": str(temp), "TMP": str(temp), "TMPDIR": str(temp),
                   "PYTHONDONTWRITEBYTECODE": "1", "OMP_NUM_THREADS": "1", "MKL_NUM_THREADS": "1"}
    started = time.monotonic()
    try:
        for phase in ("_worker", "reload"):
            remaining = MAX_SECONDS - (time.monotonic() - started)
            require(remaining > 0, "RUN_TIME_BUDGET")
            child_environment = {**environment}
            if phase == "reload" or args.device == "cpu":
                child_environment["CUDA_VISIBLE_DEVICES"] = "-1"
            with (run / (phase + ".stdout.log")).open("xb") as stdout, (run / (phase + ".stderr.log")).open("xb") as stderr:
                process = subprocess.run([sys.executable, "-I", "-B", str(Path(__file__)), phase, "--run-dir", str(run)],
                    env=child_environment, stdin=subprocess.DEVNULL, stdout=stdout, stderr=stderr, timeout=remaining, check=False)
            require(process.returncode == 0, phase.upper() + "_FAILED")
        write_json(run / "stage-result.json", {"status": "TRAIN_EXPORT_FRESH_CPU_RELOAD_COMPLETE",
                   "elapsedSeconds": time.monotonic() - started, "formalSealed": "NOT_RUN", "typescriptParity": "NOT_RUN"})
    except BaseException as error:
        write_json(run / "failure.json", {"status": "FAILED_OR_UNKNOWN", "exception": type(error).__name__,
                   "message": str(error)[:512], "elapsedSeconds": time.monotonic() - started, "retry": "NONE"})
        raise


if __name__ == "__main__":
    main()
