"""Frozen numeric train/dev trainer for the canonical affect-live-n1 network.

This module never generates labels and has no test-set reader. Importing it does
not train. The CLI requires an explicit, pinned RTX PRO 4000 execution target.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
from pathlib import Path, PurePosixPath
import platform
import random
import socket
import struct
import subprocess
import sys
import time

import torch
from torch import nn

SCHEMA = "affect-live-n1-numeric-v1"
CONFIG_SCHEMA = "affect-live-n1-training-v1"
HEADS = ("p1", "p2", "p3", "p1_10")
KINDS = ("addressed", "partner_arousal", "startle", "interrupted", "failed", "not_found", "own_speech")
VALUES = ("arousal", "loud", "pitchMove", "rate", "overlap", "turnEnd")
STATUSES = ("known", "censored", "unexposed", "unknown")
TAU_MIN, TAU_MAX, EPS = 5000.0, 1800000.0, 1e-6
SOURCE_PATHS = ("research/affect-live-n1/train.py", "src/affect-live-network.ts", "src/affect-live-state.ts")


def require(ok, message):
    if not ok:
        raise ValueError(message)


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def digest(value):
    require(isinstance(value, str) and len(value) == 64 and all(c in "0123456789abcdef" for c in value), "SHA256")
    return value


def keys(value, required, optional=()):
    require(isinstance(value, dict) and set(required) <= value.keys()
            and value.keys() <= set(required) | set(optional), "FIELDS")


def number(value, low=None, high=None):
    require(type(value) in (int, float) and math.isfinite(value)
            and (low is None or value >= low) and (high is None or value <= high), "NUMBER")
    return value


def integer(value, low=0, high=2**53-1):
    require(type(value) is int and low <= value <= high, "INTEGER")
    return value


def identifier(value):
    require(isinstance(value, str) and 0 < len(value) <= 256
            and all(c.isalnum() or c in "_.:/-" for c in value), "IDENTIFIER")
    return value


def strict_json(path):
    def pairs(items):
        out = {}
        for key, value in items:
            require(key not in out, "DUPLICATE_JSON_KEY")
            out[key] = value
        return out
    def nonfinite(_):
        raise ValueError("NONFINITE_JSON")
    return json.loads(Path(path).read_text(encoding="utf-8"), object_pairs_hook=pairs, parse_constant=nonfinite)


def write_json(path, value):
    with Path(path).open("x", encoding="utf-8", newline="\n") as stream:
        json.dump(value, stream, ensure_ascii=False, allow_nan=False, indent=2)
        stream.write("\n")


def relative_path(value):
    require(isinstance(value, str) and "\\" not in value and ":" not in value, "RELATIVE_PATH")
    p = PurePosixPath(value)
    require(bool(p.parts) and str(p) == value and not p.is_absolute() and ".." not in p.parts, "RELATIVE_PATH")
    return value


def encode_event(event, gap_ms):
    x = [0.0] * 20
    x[KINDS.index(event["kind"])] = 0.1 if event["kind"] == "own_speech" else 1.0
    for i, name in enumerate(VALUES):
        if name not in event.get("values", {}):
            continue
        value = event["values"][name]
        if name in ("arousal", "turnEnd"):
            x[7+i] = value
        elif name == "overlap":
            x[7+i] = min(value, 5.0) / 5.0
        else:
            x[7+i] = max(-3.0, min(3.0, value)) / 3.0
        x[13+i] = 1.0
    x[19] = min(1.0, math.log1p(gap_ms / 1000.0) / math.log1p(3600.0))
    return x


def validate_scene(scene, entry):
    keys(scene, ("sceneId", "familyId", "startMs", "endMs", "events", "points"))
    require(scene["sceneId"] == entry["sceneId"] and scene["familyId"] == entry["familyId"], "SCENE_ID")
    start = number(scene["startMs"], 0)
    end = number(scene["endMs"], start)
    require(isinstance(scene["events"], list) and isinstance(scene["points"], list)
            and len(scene["points"]) > 0, "SCENE_SEQUENCE")
    seen_refs, event_times = set(), set()
    last = start
    per_time = {}
    for event in scene["events"]:
        keys(event, ("recordRef", "kind", "tMs"), ("values",))
        identifier(event["recordRef"])
        require(event["recordRef"] not in seen_refs, "DUPLICATE_EVENT")
        seen_refs.add(event["recordRef"])
        require(event["kind"] in KINDS, "EVENT_KIND")
        last = number(event["tMs"], last, end)
        event_times.add(last)
        per_time[last] = per_time.get(last, 0) + 1
        # One point includes every same-time event; canonical read supports 256.
        require(per_time[last] <= 256, "SAME_TIME_EVENT_LIMIT")
        values = event.get("values", {})
        keys(values, (), VALUES)
        for name, value in values.items():
            number(value, 0 if name in ("arousal", "turnEnd", "overlap") else None,
                   1 if name in ("arousal", "turnEnd") else None)
        require(event["kind"] != "partner_arousal" or "arousal" in values, "AROUSAL_REQUIRED")
    point_times = set()
    last = None
    for point in scene["points"]:
        keys(point, ("asOfMs", "phase", "labels"))
        at = number(point["asOfMs"], start, end)
        require(last is None or at > last, "POINT_ORDER")
        last = at
        point_times.add(at)
        require(point["phase"] in ("original", "inserted_quiet"), "POINT_PHASE")
        require(point["phase"] != "inserted_quiet" or at not in event_times, "QUIET_HAS_EVENT")
        keys(point["labels"], HEADS)
        for head in HEADS:
            label = point["labels"][head]
            keys(label, ("y", "status", "targetRef"))
            require(label["status"] in STATUSES, "LABEL_STATUS")
            if label["targetRef"] is not None:
                identifier(label["targetRef"])
            if label["status"] == "known":
                require(type(label["y"]) is int and label["y"] in (0, 1), "LABEL_VALUE")
                require(not (head in ("p2", "p3") or label["y"] == 1)
                        or label["targetRef"] is not None, "TARGET_REF_REQUIRED")
            else:
                require(label["y"] is None, "MASKED_LABEL_MUST_BE_NULL")
    require(event_times <= point_times, "EVENT_POINT_MISSING")
    return scene


def load_numeric(manifest_path, expected_sha):
    require(sha256(manifest_path) == digest(expected_sha), "MANIFEST_HASH")
    manifest = strict_json(manifest_path)
    keys(manifest, ("schemaVersion", "clock", "nativeSourceSha256", "labelRuleSha256", "collectionPolicy", "scenes"))
    require(manifest["schemaVersion"] == SCHEMA and manifest["clock"] == "core-monotonic-ms"
            and manifest["collectionPolicy"] == "neutral", "MANIFEST_CONTRACT")
    digest(manifest["nativeSourceSha256"])
    digest(manifest["labelRuleSha256"])
    require(isinstance(manifest["scenes"], list) and len(manifest["scenes"]) > 0, "SCENES")
    families, ids, paths = {}, set(), set()
    # Validate ALL split metadata first. Never resolve/stat/open a test path.
    for entry in manifest["scenes"]:
        keys(entry, ("sceneId", "familyId", "split", "path", "sha256"))
        sid, fid = identifier(entry["sceneId"]), identifier(entry["familyId"])
        path = relative_path(entry["path"])
        digest(entry["sha256"])
        require(entry["split"] in ("train", "dev", "test"), "SPLIT")
        require(sid not in ids and path not in paths, "DUPLICATE_SCENE_OR_PATH")
        require(fid not in families or families[fid] == entry["split"], "FAMILY_LEAKAGE")
        ids.add(sid)
        paths.add(path)
        families[fid] = entry["split"]
    root = Path(manifest_path).resolve().parent
    splits = {"train": [], "dev": []}
    pins = {}
    for entry in manifest["scenes"]:
        if entry["split"] == "test":
            continue
        path = (root / entry["path"]).resolve()
        require(path.is_relative_to(root), "SCENE_PATH_ESCAPE")
        require(sha256(path) == entry["sha256"], "SCENE_HASH")
        splits[entry["split"]].append(validate_scene(strict_json(path), entry))
        pins[entry["path"]] = entry["sha256"]
    require(splits["train"] and splits["dev"], "TRAIN_DEV_REQUIRED")
    return manifest, splits, pins


def compile_scene(scene):
    steps, at, last_event, index = [], scene["startMs"], scene["startMs"], 0
    for point in scene["points"]:
        events = []
        while index < len(scene["events"]) and scene["events"][index]["tMs"] <= point["asOfMs"]:
            event = scene["events"][index]
            events.append((encode_event(event, event["tMs"] - last_event), event["tMs"] - at))
            at = last_event = event["tMs"]
            index += 1
        y, mask = [], []
        for head in HEADS:
            label = point["labels"][head]
            known = label["status"] == "known"
            y.append(float(label["y"]) if known else 0.0)
            mask.append(known)
        steps.append({"events": events, "dt": point["asOfMs"] - at, "y": y, "mask": mask})
        at = point["asOfMs"]
    return {"scene": scene, "steps": steps,
            "counts": [sum(step["mask"][h] for step in steps) for h in range(4)]}


def pack_batch(scenes, device, dtype=torch.float32):
    b, t = len(scenes), max(len(s["steps"]) for s in scenes)
    groups = max(1, max(len(step["events"]) for s in scenes for step in s["steps"]))
    x = torch.zeros((b, t, groups, 20), dtype=dtype)
    event_dt = torch.zeros((b, t, groups), dtype=dtype)
    event_valid = torch.zeros((b, t, groups), dtype=torch.bool)
    point_dt = torch.zeros((b, t), dtype=dtype)
    y = torch.zeros((b, t, 4), dtype=dtype)
    mask = torch.zeros((b, t, 4), dtype=torch.bool)
    event_counts = [[0] * groups for _ in range(t)]
    point_counts = [0] * t
    for i, scene in enumerate(scenes):
        for j, step in enumerate(scene["steps"]):
            point_counts[j] += 1
            point_dt[i, j] = step["dt"]
            y[i, j] = torch.tensor(step["y"], dtype=dtype)
            mask[i, j] = torch.tensor(step["mask"])
            for k, (values, elapsed) in enumerate(step["events"]):
                x[i, j, k] = torch.tensor(values, dtype=dtype)
                event_dt[i, j, k] = elapsed
                event_valid[i, j, k] = True
                event_counts[j][k] += 1
    tensors = {"x": x, "eventDt": event_dt, "eventValid": event_valid,
               "pointDt": point_dt, "y": y, "mask": mask}
    return {**{key: value.to(device) for key, value in tensors.items()},
            "scenes": scenes, "eventCounts": event_counts, "pointCounts": point_counts}


class LiveN1(nn.Module):
    def __init__(self, hidden, tau_init_ms):
        super().__init__()
        integer(hidden, 1, 64)
        require(TAU_MIN < tau_init_ms < TAU_MAX, "TAU_INIT")
        self.hidden = hidden
        self.cell = nn.GRUCell(20, hidden)
        ratio = (tau_init_ms - TAU_MIN) / (TAU_MAX - TAU_MIN)
        self.tau_raw = nn.Parameter(torch.full((hidden,), math.log(ratio / (1.0-ratio))))
        self.head = nn.Linear(hidden, 3)
        self.aux = nn.Linear(hidden, 1)

    def tau_ms(self):
        return TAU_MIN + (TAU_MAX-TAU_MIN) * torch.sigmoid(self.tau_raw)

    def chunks(self, batch, chunk_points, counters=None, budget=None):
        x = batch["x"]
        h = torch.zeros((x.shape[0], self.hidden), device=x.device, dtype=x.dtype)
        for begin in range(0, x.shape[1], chunk_points):
            tau, logits = self.tau_ms(), []
            for at in range(begin, min(begin+chunk_points, x.shape[1])):
                if budget:
                    budget()
                for group, count in enumerate(batch["eventCounts"][at]):
                    if count == 0:
                        continue
                    decayed = h * torch.exp(-batch["eventDt"][:, at, group, None] / tau)
                    changed = self.cell(x[:, at, group], decayed)
                    h = torch.where(batch["eventValid"][:, at, group, None], changed, h)
                    if counters is not None:
                        counters["eventExposures"] += count
                h = h * torch.exp(-batch["pointDt"][:, at, None] / tau)
                logits.append(torch.cat((self.head(h), self.aux(h)), dim=1))
                if counters is not None:
                    counters["pointExposures"] += batch["pointCounts"][at]
            yield begin, torch.stack(logits, dim=1)
            h = h.detach()


def loss_weights(scenes, aux_weight):
    counts = [s["counts"] for s in scenes]
    valid_scenes = [sum(c[h] > 0 for c in counts) for h in range(4)]
    main_heads = sum(n > 0 for n in valid_scenes[:3])
    result = []
    for c in counts:
        row = []
        for h in range(4):
            scale = aux_weight if h == 3 else (1.0/main_heads if main_heads else 0.0)
            row.append(scale / (c[h]*valid_scenes[h]) if c[h] and valid_scenes[h] else 0.0)
        result.append(row)
    return result


def nll_tensor(logits, y):
    p = torch.sigmoid(logits).clamp(EPS, 1.0-EPS)
    return -(y * torch.log(p) + (1-y) * torch.log1p(-p))


def batch_objective(logits, batch, weights, begin=0):
    end = begin + logits.shape[1]
    return (nll_tensor(logits, batch["y"][:, begin:end])
            * batch["mask"][:, begin:end] * weights[:, None, :]).sum()


def new_counters():
    return {"batchesStarted": 0, "batchesCompleted": 0, "emptyBatches": 0,
            "sceneExposures": 0, "eventExposures": 0, "pointExposures": 0,
            "optimizerAttempts": 0, "updates": 0, "optimizerInflight": False}


def train_batch(model, optimizer, batch, config, counters, budget):
    counters["batchesStarted"] += 1
    counters["sceneExposures"] += len(batch["scenes"])
    optimizer.zero_grad(set_to_none=True)
    weights = torch.tensor(loss_weights(batch["scenes"], config["auxWeight"]),
                           device=batch["x"].device, dtype=batch["x"].dtype)
    if not bool(weights.any()):
        counters["emptyBatches"] += 1
        counters["batchesCompleted"] += 1
        return None
    total = 0.0
    for begin, logits in model.chunks(batch, config["chunkPoints"], counters, budget):
        loss = batch_objective(logits, batch, weights, begin)
        require(bool(torch.isfinite(loss)), "NONFINITE_LOSS")
        loss.backward()
        total += float(loss.detach())
    gradients = [p.grad for p in model.parameters() if p.grad is not None]
    require(gradients and all(bool(torch.isfinite(g).all()) for g in gradients), "NONFINITE_GRADIENT")
    norm = nn.utils.clip_grad_norm_(model.parameters(), config["clipNorm"], error_if_nonfinite=True)
    budget()
    counters["optimizerAttempts"] += 1
    counters["optimizerInflight"] = True
    optimizer.step()
    counters["updates"] += 1
    counters["optimizerInflight"] = False
    require(all(bool(torch.isfinite(p).all()) for p in model.parameters()), "NONFINITE_PARAMETER")
    counters["batchesCompleted"] += 1
    return {"loss": total, "preClipGradientNorm": float(norm)}


def point_scores(p, y):
    q = min(1.0-EPS, max(EPS, p))
    return -(y*math.log(q)+(1-y)*math.log1p(-q)), (p-y)**2


def summarize(scenes, predictions):
    by_scene = []
    for scene, probs in zip(scenes, predictions, strict=True):
        row = {"sceneId": scene["sceneId"], "familyId": scene["familyId"], "heads": {}}
        for h, name in enumerate(HEADS[:3]):
            counts = {status: 0 for status in STATUSES}
            nll, brier, positive, negative = [], [], 0, 0
            strata = {"original": [], "inserted_quiet": []}
            for point, probability in zip(scene["points"], probs, strict=True):
                label = point["labels"][name]
                counts[label["status"]] += 1
                if label["status"] != "known":
                    continue
                y = label["y"]
                loss, score = point_scores(probability[h], y)
                nll.append(loss)
                brier.append(score)
                positive += y
                negative += 1-y
                strata[point["phase"]].append((loss, score))
            row["heads"][name] = {"statuses": counts, "positive": positive, "negative": negative,
                                  "nll": sum(nll)/len(nll) if nll else None,
                                  "brier": sum(brier)/len(brier) if brier else None,
                                  "strata": {k: {"valid": len(v), "nll": sum(a for a, _ in v)/len(v) if v else None,
                                                "brier": sum(b for _, b in v)/len(v) if v else None}
                                             for k, v in strata.items()}}
        by_scene.append(row)
    heads = {}
    for name in HEADS[:3]:
        valid = [row["heads"][name] for row in by_scene if row["heads"][name]["nll"] is not None]
        heads[name] = {"validScenes": len(valid),
                       "nll": sum(row["nll"] for row in valid)/len(valid) if valid else None,
                       "brier": sum(row["brier"] for row in valid)/len(valid) if valid else None,
                       "positive": sum(row["positive"] for row in valid),
                       "negative": sum(row["negative"] for row in valid)}
    present = [row["nll"] for row in heads.values() if row["nll"] is not None]
    return {"macroNll": sum(present)/len(present) if present else None, "heads": heads, "scenes": by_scene}


@torch.no_grad()
def evaluate(model, scenes, device, batch_size, chunk_points, budget):
    model.eval()
    predictions = []
    for begin in range(0, len(scenes), batch_size):
        rows = scenes[begin:begin+batch_size]
        batch = pack_batch(rows, device, next(model.parameters()).dtype)
        parts = [torch.sigmoid(logits[:, :, :3]).cpu()
                 for _, logits in model.chunks(batch, chunk_points, budget=budget)]
        probs = torch.cat(parts, dim=1).tolist()
        predictions.extend([p[:len(s["steps"])] for s, p in zip(rows, probs, strict=True)])
    metrics = summarize([s["scene"] for s in scenes], predictions)
    require(metrics["macroNll"] is not None and math.isfinite(metrics["macroNll"]), "DEV_WITHOUT_LABELS")
    return metrics, predictions


def constant_baseline(train_scenes, dev_scenes):
    probabilities = []
    for head in HEADS[:3]:
        scene_rates = []
        for scene in train_scenes:
            values = [p["labels"][head]["y"] for p in scene["points"] if p["labels"][head]["status"] == "known"]
            if values:
                scene_rates.append(sum(values)/len(values))
        probabilities.append(sum(scene_rates)/len(scene_rates) if scene_rates else None)
    # Absent train heads stay unavailable, not a made-up 0.5 baseline.
    usable = [p if p is not None else 0.5 for p in probabilities]
    metrics = summarize(dev_scenes, [[usable[:] for _ in s["points"]] for s in dev_scenes])
    for h, name in enumerate(HEADS[:3]):
        if probabilities[h] is None:
            metrics["heads"][name]["nll"] = metrics["heads"][name]["brier"] = None
            metrics["heads"][name]["available"] = False
            for scene in metrics["scenes"]:
                scene["heads"][name]["nll"] = scene["heads"][name]["brier"] = None
                for stratum in scene["heads"][name]["strata"].values():
                    stratum["nll"] = stratum["brier"] = None
    valid = [h["nll"] for h in metrics["heads"].values() if h["nll"] is not None]
    metrics["macroNll"] = sum(valid)/len(valid) if valid else None
    return {"trainProbabilities": probabilities, "dev": metrics}


def native_bytes(model, keep=(True, True, True)):
    require(len(keep) == 3 and all(type(v) is bool for v in keep), "KEEP_HEADS")
    output_weight = model.head.weight.detach().cpu().clone()
    for h, retained in enumerate(keep):
        if not retained:
            output_weight[h].zero_()
    tensors = (model.cell.weight_ih, model.cell.weight_hh, model.cell.bias_ih, model.cell.bias_hh,
               model.tau_ms(), output_weight, model.head.bias)
    values = [float(v) for tensor in tensors for v in tensor.detach().cpu().reshape(-1)]
    require(all(math.isfinite(v) for v in values), "EXPORT_NONFINITE")
    data = struct.pack("<"+"f"*len(values), *values)
    require(all(math.isfinite(v) for v in struct.unpack("<"+"f"*len(values), data)), "EXPORT_F32_OVERFLOW")
    return data


def export_native(directory, model, keep=(True, True, True)):
    directory = Path(directory)
    directory.mkdir(exist_ok=False)
    data = native_bytes(model, keep)
    digest_value = hashlib.sha256(data).hexdigest()
    (directory/"weights.f32").write_bytes(data)
    manifest = {"format": "affect-live-n1", "inputs": 20, "hidden": model.hidden, "weightsSha256": digest_value}
    write_json(directory/"manifest.json", manifest)
    return {"manifestSha256": sha256(directory/"manifest.json"), "weightsSha256": digest_value,
            "bytes": len(data), "hidden": model.hidden, "retainedHeads": list(keep)}


def clone_state(model):
    return {key: value.detach().cpu().clone() for key, value in model.state_dict().items()}


def fit(hidden, seed, train_scenes, dev_scenes, config, device, directory, receipt, budget):
    torch.manual_seed(seed)
    randomizer = random.Random(seed)
    model = LiveN1(hidden, config["grid"]["tauInitMs"]).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=config["optimizer"]["learningRate"],
                                 weight_decay=config["optimizer"]["weightDecay"])
    training = {**config["training"], "clipNorm": config["optimizer"]["clipNorm"]}
    counters = new_counters()
    receipt.update({"hidden": hidden, "seed": seed, "state": "RUNNING", "counters": counters,
                    "parameterCount": sum(p.numel() for p in model.parameters()),
                    "nativeFloatCount": 3*hidden*20 + 3*hidden*hidden + 10*hidden + 3, "history": []})
    best_loss, best_state, best_epoch, best_update = math.inf, None, None, None
    patience_loss, patience_update = math.inf, 0
    for epoch in range(1, training["maxEpochs"]+1):
        budget()
        order = list(range(len(train_scenes)))
        randomizer.shuffle(order)
        model.train()
        loss_sum, active_batches, gradient_max = 0.0, 0, 0.0
        for start in range(0, len(order), training["batchScenes"]):
            if counters["updates"] >= training["maxUpdatesPerFit"]:
                break
            rows = [train_scenes[i] for i in order[start:start+training["batchScenes"]]]
            batch = pack_batch(rows, device)
            result = train_batch(model, optimizer, batch, training, counters, budget)
            if result is not None:
                loss_sum += result["loss"]
                active_batches += 1
                gradient_max = max(gradient_max, result["preClipGradientNorm"])
        require(counters["updates"] > 0, "NO_TRAIN_UPDATES")
        dev, _ = evaluate(model, dev_scenes, device, training["batchScenes"], training["chunkPoints"], budget)
        metric = dev["macroNll"]
        if metric < best_loss:
            best_loss, best_state, best_epoch, best_update = metric, clone_state(model), epoch, counters["updates"]
        if not math.isfinite(patience_loss) or metric < patience_loss*(1-training["relativeMinImprovement"]):
            patience_loss, patience_update = metric, counters["updates"]
        receipt["history"].append({"epoch": epoch, "updates": counters["updates"], "devMacroNll": metric,
                                   "devHeadNll": {k: v["nll"] for k, v in dev["heads"].items()},
                                   "trainBatchLossMean": loss_sum/active_batches if active_batches else None,
                                   "preClipGradientNormMax": gradient_max})
        if counters["updates"] >= training["maxUpdatesPerFit"]:
            receipt["stopReason"] = "MAX_UPDATES"
            break
        if counters["updates"]-patience_update >= training["patienceUpdates"]:
            receipt["stopReason"] = "PATIENCE_UPDATES"
            break
    else:
        receipt["stopReason"] = "MAX_EPOCHS"
    budget()
    require(best_state is not None, "NO_BEST_STATE")
    model.load_state_dict(best_state)
    dev, probabilities = evaluate(model, dev_scenes, device, training["batchScenes"], training["chunkPoints"], budget)
    directory.mkdir(exist_ok=False)
    checkpoint = directory/"best-state.pt"
    torch.save(best_state, checkpoint)
    receipt.update({"state": "COMPLETE", "bestEpoch": best_epoch, "bestUpdate": best_update,
                    "bestDev": dev, "checkpointSha256": sha256(checkpoint),
                    "native": export_native(directory/"native-all-heads", model)
                        if hidden in config["grid"]["candidateHidden"] else None})
    write_json(directory/"dev-predictions.json", {"heads": list(HEADS[:3]),
               "scenes": [{"sceneId": s["scene"]["sceneId"], "probabilities": p}
                          for s, p in zip(dev_scenes, probabilities, strict=True)]})
    write_json(directory/"fit.json", receipt)
    return model


def choose_fit(fits, candidates, tolerance):
    medians = []
    for hidden in candidates:
        rows = sorted((f for f in fits if f["hidden"] == hidden),
                      key=lambda f: (f["bestDev"]["macroNll"], f["seed"]))
        require(len(rows) % 2 == 1 and all(r["state"] == "COMPLETE" for r in rows), "GRID_INCOMPLETE")
        medians.append(rows[len(rows)//2])
    best = min(medians, key=lambda f: (f["bestDev"]["macroNll"], f["hidden"]))
    # Use the preregistered relative tolerance against the best median NLL.
    eligible = [f for f in medians if (f["bestDev"]["macroNll"]-best["bestDev"]["macroNll"])
                / max(best["bestDev"]["macroNll"], EPS) < tolerance or f is best]
    return min(eligible, key=lambda f: f["hidden"]), medians


def retention_decision(metrics, baseline, settings, budget=lambda: None):
    result = {}
    for h, head in enumerate(HEADS[:3]):
        family_rows = {}
        positives, negatives = 0, 0
        positive_families, negative_families = set(), set()
        for row, base in zip(metrics["scenes"], baseline["scenes"], strict=True):
            require(row["sceneId"] == base["sceneId"], "BASELINE_PAIRING")
            actual, constant = row["heads"][head], base["heads"][head]
            if actual["nll"] is None or constant["nll"] is None:
                continue
            family_rows.setdefault(row["familyId"], []).append(actual["nll"]-constant["nll"])
            positives += actual["positive"]
            negatives += actual["negative"]
            if actual["positive"]:
                positive_families.add(row["familyId"])
            if actual["negative"]:
                negative_families.add(row["familyId"])
        groups = list(family_rows.values())
        samples = []
        if groups:
            rng = random.Random(settings["seed"]+h)
            for draw in range(settings["resamples"]):
                if draw % 100 == 0:
                    budget()
                drawn = [groups[rng.randrange(len(groups))] for _ in groups]
                samples.append(sum(sum(g) for g in drawn)/sum(len(g) for g in drawn))
            samples.sort()
        # Percentile interval, discrete order statistic, explicit convention.
        index = min(len(samples)-1, math.ceil((1+settings["confidence"])/2*len(samples))-1) if samples else None
        upper = samples[index] if samples else None
        enough = (positives >= settings["minPositive"] and negatives >= settings["minNegative"]
                  and len(positive_families) >= settings["minPositiveFamilies"]
                  and len(negative_families) >= settings["minNegativeFamilies"])
        result[head] = {"retained": enough and upper is not None and upper < 0,
                        "deltaNll": sum(sum(g) for g in groups)/sum(len(g) for g in groups) if groups else None,
                        "upper": upper, "positive": positives, "negative": negatives,
                        "positiveFamilies": len(positive_families), "negativeFamilies": len(negative_families),
                        "effectiveFamilies": len(groups), "enoughLabels": enough}
    return result


def validate_config(config):
    keys(config, ("schemaVersion", "purpose", "sourceSha256", "runtime", "execution", "grid", "optimizer",
                  "training", "selection", "baseline"))
    require(config["schemaVersion"] == CONFIG_SCHEMA and config["purpose"] in ("stage1", "synthetic-acceptance"), "CONFIG")
    keys(config["grid"], ("candidateHidden", "reportHidden", "seeds", "tauInitMs"))
    grid = config["grid"]
    for name in ("candidateHidden", "reportHidden", "seeds"):
        require(isinstance(grid[name], list), "GRID")
        require(len(grid[name]) == len(set(grid[name])), "GRID_DUPLICATE")
    require(grid["candidateHidden"] and grid["seeds"] and len(grid["seeds"]) % 2 == 1, "GRID_SIZE")
    require(not set(grid["candidateHidden"]) & set(grid["reportHidden"]), "REPORT_ONLY_OVERLAP")
    for h in grid["candidateHidden"] + grid["reportHidden"]:
        integer(h, 1, 64)
    for seed in grid["seeds"]:
        integer(seed, 0, 2**32-1)
    require(len(grid["seeds"]) * (len(grid["candidateHidden"])+len(grid["reportHidden"])) <= 30, "GRID_LIMIT")
    number(grid["tauInitMs"], TAU_MIN, TAU_MAX)
    require(TAU_MIN < grid["tauInitMs"] < TAU_MAX, "TAU_INIT")
    if config["purpose"] == "stage1":
        require(grid["candidateHidden"] == [8, 16] and grid["reportHidden"] == [64]
                and grid["seeds"] == [11, 22, 33, 44, 55], "STAGE1_GRID")
    keys(config["optimizer"], ("learningRate", "weightDecay", "clipNorm"))
    for k, value in config["optimizer"].items():
        number(value, 0)
        require(k == "weightDecay" or value > 0, "OPTIMIZER")
    if config["purpose"] == "stage1":
        require(config["optimizer"] == {"learningRate": 0.001, "weightDecay": 0.0001, "clipNorm": 1.0}, "STAGE1_OPTIMIZER")
    keys(config["training"], ("batchScenes", "chunkPoints", "maxEpochs", "maxUpdatesPerFit",
                             "patienceUpdates", "relativeMinImprovement", "auxWeight"))
    tr = config["training"]
    require(tr["batchScenes"] == 16 and tr["chunkPoints"] == 256 and tr["auxWeight"] == 0.3, "TRAINING_CONTRACT")
    for name in ("maxEpochs", "maxUpdatesPerFit", "patienceUpdates"):
        integer(tr[name], 1)
    number(tr["relativeMinImprovement"], 0, 1)
    keys(config["selection"], ("smallHiddenRelativeTolerance", "requiredHeads", "retention"))
    number(config["selection"]["smallHiddenRelativeTolerance"], 0, 1)
    require(config["selection"]["requiredHeads"] == ["p1"], "REQUIRED_HEADS")
    retention = config["selection"]["retention"]
    keys(retention, ("resamples", "seed", "confidence", "minPositive", "minNegative",
                     "minPositiveFamilies", "minNegativeFamilies"))
    integer(retention["resamples"], 1, 100000)
    integer(retention["seed"], 0, 2**32-1)
    number(retention["confidence"], 0.5, 0.9999)
    for name in ("minPositive", "minNegative", "minPositiveFamilies", "minNegativeFamilies"):
        integer(retention[name], 1)
    if config["purpose"] == "stage1":
        require(tr["relativeMinImprovement"] == 0.001
                and config["selection"]["smallHiddenRelativeTolerance"] == 0.01
                and retention["resamples"] == 10000 and retention["confidence"] == 0.95
                and retention["minPositive"] == 30 and retention["minNegative"] == 30
                and retention["minPositiveFamilies"] == 10 and retention["minNegativeFamilies"] == 10, "STAGE1_SELECTION")
    keys(config["baseline"], ("v0",))
    require(type(config["baseline"]["v0"]) is bool, "BASELINE")
    require(config["purpose"] != "stage1" or config["baseline"]["v0"], "STAGE1_V0_REQUIRED")
    keys(config["runtime"], ("python", "torch"), ("node",))
    keys(config["execution"], ("hostname", "device", "deviceName", "cpuThreads", "maxSeconds"))
    require(config["execution"]["cpuThreads"] == 1, "CPU_THREADS")
    number(config["execution"]["maxSeconds"], 1)
    require(isinstance(config["sourceSha256"], dict), "SOURCE_PINS")
    paths = set(SOURCE_PATHS)
    if config["baseline"]["v0"]:
        paths.add("research/affect-live-n1/baseline.mjs")
        require("node" in config["runtime"], "NODE_RUNTIME_PIN")
    require(set(config["sourceSha256"]) == paths, "SOURCE_PIN_CLOSURE")
    for value in config["sourceSha256"].values():
        digest(value)
    return config


def execution_device(config):
    execution = config["execution"]
    # Refuse a wrong host before any CUDA enumeration. No local GPU fallback.
    require(execution["hostname"] == socket.gethostname(), "EXECUTION_HOST")
    require(isinstance(execution["device"], str) and execution["device"].startswith("cuda:")
            and execution["device"][5:].isdigit(), "EXPLICIT_CUDA_DEVICE")
    require("RTX PRO 4000" in execution["deviceName"], "TRAINING_HARDWARE_CONTRACT")
    require(platform.python_version() == config["runtime"]["python"]
            and torch.__version__ == config["runtime"]["torch"], "RUNTIME_PIN")
    require(os.environ.get("CUBLAS_WORKSPACE_CONFIG") in (":4096:8", ":16:8"), "CUBLAS_WORKSPACE_CONFIG")
    device = torch.device(execution["device"])
    require(torch.cuda.is_available() and torch.cuda.get_device_name(device) == execution["deviceName"], "EXECUTION_DEVICE")
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    return device


def verify_sources(config, source_root):
    for relative, expected in config["sourceSha256"].items():
        require(sha256(Path(source_root)/relative) == expected, "SOURCE_HASH")


def run(manifest_path, manifest_sha, config_path, config_sha, output, source_root, node=None):
    started = time.monotonic()
    require(sha256(config_path) == digest(config_sha), "CONFIG_HASH")
    config = validate_config(strict_json(config_path))
    verify_sources(config, source_root)
    device = execution_device(config)
    output = Path(output)
    output.mkdir(parents=False, exist_ok=False)
    receipt = {"format": "affect-live-n1-run-v1", "status": "RUNNING", "pid": os.getpid(),
               "configSha256": config_sha, "manifestSha256": manifest_sha,
               "sourceSha256": config["sourceSha256"], "runtime": config["runtime"],
               "execution": config["execution"], "fits": [], "testOpened": False,
               "quality": "NOT_EVALUATED_ON_TEST"}
    def budget():
        if time.monotonic()-started > config["execution"]["maxSeconds"]:
            raise TimeoutError("RUN_DEADLINE")
    budget.remaining = lambda: max(0.0, config["execution"]["maxSeconds"] - (time.monotonic()-started))
    try:
        manifest, splits, scene_pins = load_numeric(manifest_path, manifest_sha)
        require(manifest["nativeSourceSha256"] == config["sourceSha256"]["src/affect-live-network.ts"], "NATIVE_DATA_PIN")
        receipt["sceneSha256"] = scene_pins
        receipt["labelRuleSha256"] = manifest["labelRuleSha256"]
        support = {"trainFamilies": len({s["familyId"] for s in splits["train"]}),
                   "trainEvents": sum(len(s["events"]) for s in splits["train"]),
                   "devFamilies": len({s["familyId"] for s in splits["dev"]}),
                   "sealedTestFamiliesMetadataOnly": len({e["familyId"] for e in manifest["scenes"] if e["split"] == "test"})}
        support["preregisteredMinimum"] = (support["trainFamilies"] >= 60 and support["trainEvents"] >= 3000
                                           and support["sealedTestFamiliesMetadataOnly"] >= 20)
        receipt["dataSupport"] = support
        write_json(output/"config.json", config)
        write_json(output/"data-manifest.json", manifest)
        train_scenes = [compile_scene(s) for s in splits["train"]]
        dev_scenes = [compile_scene(s) for s in splits["dev"]]
        receipt["constant"] = constant_baseline(splits["train"], splits["dev"])
        if config["baseline"]["v0"]:
            require(node is not None, "NODE_REQUIRED")
            budget()
            version = subprocess.run([node, "--version"], capture_output=True, text=True, check=True,
                                     timeout=min(10, budget.remaining())).stdout.strip()
            require(version == config["runtime"]["node"], "NODE_RUNTIME_PIN")
            receipt["nodeVersion"] = version
        models = {}
        for hidden in config["grid"]["candidateHidden"] + config["grid"]["reportHidden"]:
            for seed in config["grid"]["seeds"]:
                budget()
                entry = {"hidden": hidden, "seed": seed, "state": "STARTING"}
                receipt["fits"].append(entry)
                name = "h%d-seed%d" % (hidden, seed)
                model = fit(hidden, seed, train_scenes, dev_scenes, config, device, output/name, entry, budget)
                models[(hidden, seed)] = model.cpu()
                del model
        budget()
        expected = len(config["grid"]["seeds"])*(len(config["grid"]["candidateHidden"])+len(config["grid"]["reportHidden"]))
        require(len(receipt["fits"]) == expected and all(f["state"] == "COMPLETE" for f in receipt["fits"]), "GRID_INCOMPLETE")
        if config["baseline"]["v0"]:
            require(node is not None, "NODE_REQUIRED")
            receipt["v0"] = {"status": "RUNNING", "fits": []}
            run_v0(node, source_root, manifest_path, manifest_sha, config,
                   splits, train_scenes, device, output, receipt["v0"], budget)
        else:
            receipt["v0"] = {"status": "NOT_RUN"}
        chosen, medians = choose_fit(receipt["fits"], config["grid"]["candidateHidden"],
                                     config["selection"]["smallHiddenRelativeTolerance"])
        retained = retention_decision(chosen["bestDev"], receipt["constant"]["dev"], config["selection"]["retention"], budget)
        receipt["selection"] = {"hidden": chosen["hidden"], "seed": chosen["seed"],
                                 "candidateMedians": [{"hidden": m["hidden"], "seed": m["seed"],
                                                       "devMacroNll": m["bestDev"]["macroNll"]} for m in medians],
                                 "heads": retained,
                                 "devRetentionPassed": all(retained[h]["retained"] for h in config["selection"]["requiredHeads"]),
                                 "testEligible": config["purpose"] == "stage1" and support["preregisteredMinimum"]
                                     and all(retained[h]["retained"] for h in config["selection"]["requiredHeads"])}
        keep = tuple(retained[h]["retained"] for h in HEADS[:3])
        if receipt["selection"]["testEligible"]:
            receipt["selectedNative"] = export_native(output/"selected-native", models[(chosen["hidden"], chosen["seed"])], keep)
        else:
            receipt["selectedNative"] = None
        budget()
        receipt["status"] = "COMPLETE"
        return receipt
    except BaseException as error:
        receipt["status"] = "FAILED"
        receipt["error"] = {"type": type(error).__name__, "code": str(error) if isinstance(error, (ValueError, TimeoutError)) else "RUNTIME_FAILURE"}
        raise
    finally:
        receipt["elapsedSeconds"] = time.monotonic()-started
        write_json(output/"result.json", receipt)


def run_v0(node, source_root, manifest_path, manifest_sha, config, splits, train_scenes, device, output, result, budget):
    """Canonical TS states, then independent two-parameter per-head logistic fits."""
    budget()
    target = output/"v0-states.json"
    command = [node, str(Path(source_root)/"research/affect-live-n1/baseline.mjs"),
               str(Path(source_root)), str(manifest_path), manifest_sha, str(target)]
    budget()
    remaining = min(60, budget.remaining())
    child = subprocess.Popen(command, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
    result["child"] = {"pid": child.pid, "status": "RUNNING"}
    try:
        stdout, stderr = child.communicate(timeout=remaining)
    except BaseException:
        child.kill()
        child.communicate()
        result["child"].update({"status": "FAILED", "returncode": child.returncode})
        raise
    result["child"].update({"status": "EXITED", "returncode": child.returncode})
    require(child.returncode == 0, "V0_CHILD_FAILED")
    receipt = json.loads(stdout)
    require(receipt["pid"] == child.pid and sha256(target) == receipt["outputSha256"], "V0_CHILD_RECEIPT")
    states = strict_json(target)
    require(states["manifestSha256"] == manifest_sha and states["sourceSha256"] == {
        p: config["sourceSha256"][p] for p in ("src/affect-live-network.ts", "src/affect-live-state.ts")}, "V0_SOURCE")
    features = states["scenes"]
    fits = result["fits"]
    result["child"] = receipt
    # The comparator has one slope and one intercept for each head, no auxiliary
    # loss and no recurrence to train. Same scenes, masks, Adam settings and step cap.
    for seed in config["grid"]["seeds"]:
        torch.manual_seed(seed)
        slopes = nn.Parameter(torch.zeros(3, device=device))
        biases = nn.Parameter(torch.zeros(3, device=device))
        optimizer = torch.optim.Adam((slopes, biases), lr=config["optimizer"]["learningRate"], weight_decay=config["optimizer"]["weightDecay"])
        counters, history = new_counters(), []
        current = {"seed": seed, "status": "RUNNING", "counters": counters, "history": history}
        fits.append(current)
        best, patience_loss, patience_update = math.inf, math.inf, 0
        best_state = None
        randomizer = random.Random(seed)
        for epoch in range(1, config["training"]["maxEpochs"]+1):
            order = list(range(len(train_scenes)))
            randomizer.shuffle(order)
            for begin in range(0, len(order), 16):
                if counters["updates"] >= config["training"]["maxUpdatesPerFit"]:
                    break
                budget()
                rows = [train_scenes[i] for i in order[begin:begin+16]]
                counters["batchesStarted"] += 1
                counters["sceneExposures"] += len(rows)
                counters["pointExposures"] += sum(len(row["steps"]) for row in rows)
                weights = loss_weights(rows, 0.0)
                optimizer.zero_grad(set_to_none=True)
                loss = torch.zeros((), device=device)
                active = False
                for row, w in zip(rows, weights, strict=True):
                    s = row["scene"]
                    values = torch.tensor(features[s["sceneId"]], device=device)
                    require(values.shape == (len(s["points"]), 3), "V0_SHAPE")
                    y = torch.tensor([step["y"][:3] for step in row["steps"]], device=device)
                    mask = torch.tensor([step["mask"][:3] for step in row["steps"]], device=device)
                    loss = loss + (nll_tensor(values*slopes+biases, y)*mask*torch.tensor(w[:3], device=device)).sum()
                    active = active or any(w[:3])
                if not active:
                    counters["emptyBatches"] += 1
                    counters["batchesCompleted"] += 1
                    continue
                require(bool(torch.isfinite(loss)), "V0_NONFINITE_LOSS")
                loss.backward()
                nn.utils.clip_grad_norm_((slopes, biases), config["optimizer"]["clipNorm"], error_if_nonfinite=True)
                counters["optimizerAttempts"] += 1
                counters["optimizerInflight"] = True
                optimizer.step()
                counters["updates"] += 1
                counters["optimizerInflight"] = False
                require(bool(torch.isfinite(slopes).all() & torch.isfinite(biases).all()), "V0_NONFINITE_PARAMETER")
                counters["batchesCompleted"] += 1
            with torch.no_grad():
                predictions = [torch.sigmoid(torch.tensor(features[s["sceneId"]], device=device)*slopes+biases).cpu().tolist() for s in splits["dev"]]
            metrics = summarize(splits["dev"], predictions)
            value = metrics["macroNll"]
            require(value is not None and math.isfinite(value), "V0_DEV")
            if value < best:
                best, best_state = value, (slopes.detach().cpu().tolist(), biases.detach().cpu().tolist(), metrics)
            if not math.isfinite(patience_loss) or value < patience_loss*(1-config["training"]["relativeMinImprovement"]):
                patience_loss, patience_update = value, counters["updates"]
            history.append({"epoch": epoch, "updates": counters["updates"], "devMacroNll": value})
            if counters["updates"] >= config["training"]["maxUpdatesPerFit"] or counters["updates"]-patience_update >= config["training"]["patienceUpdates"]:
                break
        require(best_state is not None and counters["updates"] > 0, "V0_NO_FIT")
        current.update({"status": "COMPLETE", "parameters": {"slopes": best_state[0], "biases": best_state[1]},
                        "bestDev": best_state[2]})
    result.update({"status": "COMPLETE", "role": "REPORT_ONLY"})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", required=True)
    parser.add_argument("--manifest-sha256", required=True)
    parser.add_argument("--config", required=True)
    parser.add_argument("--config-sha256", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--source-root", required=True)
    parser.add_argument("--node")
    args = parser.parse_args()
    result = run(args.manifest, args.manifest_sha256, args.config, args.config_sha256,
                 args.output, args.source_root, args.node)
    print(json.dumps({"status": result["status"], "testOpened": False, "resultSha256": sha256(Path(args.output)/"result.json")}, allow_nan=False))


if __name__ == "__main__":
    main()
