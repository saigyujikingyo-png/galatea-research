"""File-only DINO extraction and paired edge training; no capture or playback.

Run extraction and training only in the controller's admitted edge window.
All output directories must be new. The sealed split is evaluated only by the
explicit evaluate command after the fixed final checkpoints have been frozen.
"""
from __future__ import annotations

import argparse
from dataclasses import asdict
import hashlib
import json
from pathlib import Path
import time

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from encoder import FrozenDino
from temporal import Config, Frame, Observation, TemporalVision, masked_gaussian_nll

PLAN = {"schema": "visual-paired-pilot-v1", "steps": 200, "batch": 4,
        "burn": 8, "scored": 32, "seeds": [1701, 2701], "lr": 0.001,
        "weight_decay": 0.0001, "clip": 1.0, "threshold": 0.5,
        "loss_weights": {"geometry": 1., "global": 1., "passive": 1.,
                         "active": 1., "search": .25, "scene": 1., "fusion_next": 1.},
        "scope": "RGB synthetic mechanism pilot; not real-world affect or deployment acceptance"}


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def write_json(path, value):
    with Path(path).open("x", encoding="utf-8") as f:
        json.dump(value, f, indent=2, sort_keys=True)
        f.write("\n")


def edge_device():
    if not torch.cuda.is_available():
        raise RuntimeError("this experiment requires the admitted edge GPU")
    name = torch.cuda.get_device_name(0)
    if "RTX PRO 4000" not in name:
        raise RuntimeError("training/extraction target must be edge RTX PRO 4000")
    return torch.device("cuda:0")


def read_manifest(corpus):
    return json.loads((corpus/"manifest.json").read_text(encoding="utf-8"))


def checked_archive(root, record):
    path = root/record["file"]
    if digest(path) != record["sha256"]:
        raise ValueError("dataset file changed")
    return np.load(path, allow_pickle=False)


def extract(corpus, model_dir, output):
    device = edge_device()
    output.mkdir(exist_ok=False)
    encoder = FrozenDino.local(model_dir, device=str(device), dtype=torch.float32)
    manifest = read_manifest(corpus)
    torch.cuda.reset_peak_memory_stats()
    started = time.perf_counter()
    encoded = {"feature_version": encoder.feature_version, "dtype": "float32",
               "device": torch.cuda.get_device_name(0), "torch": torch.__version__,
               "corpus_sha256": digest(corpus/"manifest.json"), "scenes": [],
               "profile": "one fixed frozen backbone; region boxes are synthetic ground truth"}
    latencies = []
    for record in manifest["scenes"]:
        with checked_archive(corpus, record) as scene:
            count = len(scene["dt"])
            global_values = np.full((count, 384), np.nan, np.float32)
            region_values = np.full((count, 2, 384), np.nan, np.float32)
            region_known = np.zeros((count, 2), bool)
            indices = np.flatnonzero(scene["observed"])
            for start in range(0, len(indices), 8):
                chosen = indices[start:start+8]
                torch.cuda.synchronize()
                tick = time.perf_counter()
                result = encoder.encode(list(scene["rgb"][chosen]), torch.from_numpy(scene["boxes"][chosen]))
                torch.cuda.synchronize()
                latencies.append({"images": len(chosen), "seconds": time.perf_counter()-tick})
                global_values[chosen] = result["global"].cpu().numpy()
                region_values[chosen] = result["regions"].cpu().numpy()
                region_known[chosen] = result["region_known"].cpu().numpy() & scene["visible"][chosen]
            result = encoder.encode([scene["query_rgb"]], torch.from_numpy(scene["query_box"][None, None]))
            name = record["file"]
            with (output/name).open("xb") as f:
                np.savez_compressed(f, global_values=global_values, region_values=region_values,
                                    region_known=region_known, query=result["regions"][0, 0].cpu().numpy())
            encoded["scenes"].append({**record, "source_sha256": record["sha256"],
                                      "sha256": digest(output/name)})
    encoded["seconds"] = time.perf_counter()-started
    encoded["peak_allocated_bytes"] = torch.cuda.max_memory_allocated()
    encoded["batch_latencies"] = latencies
    write_json(output/"manifest.json", encoded)
    return {k: encoded[k] for k in ("feature_version", "seconds", "peak_allocated_bytes")}


def load_scenes(corpus, features, split):
    manifest = json.loads((features/"manifest.json").read_text(encoding="utf-8"))
    if manifest["corpus_sha256"] != digest(corpus/"manifest.json"):
        raise ValueError("feature cache and corpus differ")
    scenes = []
    for record in manifest["scenes"]:
        if record["split"] != split:
            continue
        source_record = {**record, "sha256": record["source_sha256"]}
        with checked_archive(corpus, source_record) as source, checked_archive(features, record) as feature:
            data = {k: source[k] for k in ("dt", "geometry", "known", "observed", "query_known",
                                          "passive_target", "active_target", "search_target", "scene_target")}
            data.update({k: feature[k] for k in feature.files})
        data["name"], data["group"] = record["file"], record["group"]
        scenes.append(data)
    if not scenes:
        raise ValueError("empty split")
    return manifest["feature_version"], scenes


def batch_window(scenes, choices, starts, length, device):
    temporal_keys = ("dt", "geometry", "known", "observed", "query_known",
                     "passive_target", "active_target", "search_target", "scene_target",
                     "global_values", "region_values", "region_known")
    batch = {}
    for key in temporal_keys:
        batch[key] = torch.as_tensor(np.stack([scenes[i][key][s:s+length]
                                              for i, s in zip(choices, starts)]), device=device)
    batch["query"] = torch.as_tensor(np.stack([scenes[i]["query"] for i in choices]), device=device)
    return batch


def observation(values, known, fresh):
    return Observation(values, known, torch.zeros_like(fresh, dtype=values.dtype),
                       fresh.clone(), fresh)


def event_at(batch, t, version):
    visual = batch["region_values"][:, t]
    b, k, _ = visual.shape
    known = batch["region_known"][:, t] & batch["known"][:, t]
    global_known = batch["observed"][:, t]
    zeros = visual.new_zeros
    # Audio and physiology are absent in this image-only pilot, never fabricated.
    auditory = observation(zeros(b, 12), torch.zeros((b, 12), device=visual.device, dtype=torch.bool),
                           torch.zeros(b, device=visual.device, dtype=torch.bool))
    body = observation(zeros(b, 6), torch.zeros((b, 6), device=visual.device, dtype=torch.bool),
                       torch.zeros(b, device=visual.device, dtype=torch.bool))
    return Frame(version, tuple(("track-a", "track-b") for _ in range(b)), batch["dt"][:, t],
                 observation(visual, known[..., None].expand_as(visual), known),
                 observation(batch["global_values"][:, t],
                             global_known[:, None].expand(b, visual.shape[-1]), global_known),
                 observation(batch["geometry"][:, t], known[..., None].expand(b, k, 8), known),
                 auditory, body, batch["query"], batch["query_known"][:, t])


class TrainingModel(nn.Module):
    """Auxiliary decoder teaches the exported fusion head; decoder is training-only."""
    def __init__(self, version):
        super().__init__()
        self.core = TemporalVision(Config(version))
        self.fusion_decoder = nn.Linear(self.core.config.fused_dim, self.core.config.visual_dim)

    def forward(self, event, previous=None, *, carry_state=True):
        output, state = self.core(event, previous, carry_state=carry_state)
        output["fusion_next"] = self.fusion_decoder(output["fusion"])
        return output, state


def masked_bce(prob, target, known, positive_weight=1.):
    bounded = prob.clamp(1e-6, 1-1e-6)
    term = -(positive_weight*target*bounded.log()+(1-target)*(1-bounded).log())
    term = torch.where(known, term, torch.zeros_like(term)).reshape(prob.shape[0], -1)
    return term.sum(-1)/known.reshape(prob.shape[0], -1).sum(-1).clamp_min(1)


def losses(output, batch, t):
    current = batch["known"][:, t] & batch["region_known"][:, t]
    future = current & batch["known"][:, t+1] & batch["region_known"][:, t+1]
    global_future = batch["observed"][:, t] & batch["observed"][:, t+1]
    next_global = batch["global_values"][:, t+1]
    parts = {
        "geometry": masked_gaussian_nll(output["prediction_mean"], output["prediction_log_variance"],
                                       batch["geometry"][:, t+1], future[..., None].expand(-1, -1, 8)),
        "global": masked_gaussian_nll(output["global_prediction_mean"], output["global_prediction_log_variance"],
                                     next_global, global_future[:, None].expand_as(next_global)),
        "passive": masked_bce(output["passive_salience"], batch["passive_target"][:, t], current, 3.),
        "active": masked_bce(output["active_relevance"], batch["active_target"][:, t],
                             current & batch["query_known"][:, t, None]),
        "search": masked_bce(output["search_priority"], batch["search_target"][:, t],
                             batch["query_known"][:, t] & batch["observed"][:, t]),
        "scene": masked_bce(output["scene_salience"], batch["scene_target"][:, t],
                            batch["observed"][:, t], 3.),
    }
    safe_target = torch.where(global_future[:, None], next_global, torch.zeros_like(next_global))
    fusion_error = 1-F.cosine_similarity(output["fusion_next"], safe_target, dim=-1)
    parts["fusion_next"] = torch.where(global_future, fusion_error, torch.zeros_like(fusion_error))
    return sum(parts[name]*weight for name, weight in PLAN["loss_weights"].items())


def fit(corpus, features, output, *, seed, arm):
    device = edge_device()
    output.mkdir(exist_ok=False)
    version, scenes = load_scenes(corpus, features, "train")
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    model = TrainingModel(version).to(device)
    torch.save(model.state_dict(), output/"initial.pt")
    tensor_hash = hashlib.sha256()
    for name, value in model.state_dict().items():
        tensor_hash.update(name.encode())
        tensor_hash.update(value.detach().cpu().contiguous().numpy().tobytes())
    initial_tensor_hash = tensor_hash.hexdigest()
    optimizer = torch.optim.AdamW(model.parameters(), lr=PLAN["lr"], weight_decay=PLAN["weight_decay"])
    # One deterministic paired table: equal scene sampling, lengths and updates.
    rng = np.random.default_rng(seed+101)
    length = PLAN["burn"]+PLAN["scored"]+1
    choices = rng.integers(0, len(scenes), (PLAN["steps"], PLAN["batch"]))
    starts = np.empty_like(choices)
    for step, row in enumerate(choices):
        starts[step] = [rng.integers(0, len(scenes[i]["dt"])-length+1) for i in row]
    np.savez(output/"batch-table.npz", choices=choices, starts=starts)
    before = {name: value.detach().cpu().clone() for name, value in model.named_parameters()}
    gradient_names = set()
    started = time.perf_counter()
    with (output/"train.jsonl").open("x", encoding="utf-8") as log:
        for step in range(PLAN["steps"]):
            batch = batch_window(scenes, choices[step], starts[step], length, device)
            optimizer.zero_grad(set_to_none=True)
            state, total = None, 0.
            for t in range(length-1):
                if t < PLAN["burn"]:
                    with torch.no_grad():
                        _, state = model(event_at(batch, t, version), state, carry_state=arm == "carry")
                else:
                    out, state = model(event_at(batch, t, version), state, carry_state=arm == "carry")
                    total = total+losses(out, batch, t).mean()
            total = total/PLAN["scored"]
            if not bool(torch.isfinite(total)):
                raise FloatingPointError("nonfinite loss; preserve failed run")
            total.backward()
            gradient_names.update(name for name, value in model.named_parameters() if value.grad is not None)
            norm = nn.utils.clip_grad_norm_(model.parameters(), PLAN["clip"], error_if_nonfinite=True)
            optimizer.step()
            log.write(json.dumps({"step": step+1, "loss": total.item(), "grad_norm": norm.item()})+"\n")
            log.flush()
    torch.cuda.synchronize()
    changed = {name: bool(not torch.equal(before[name], value.detach().cpu()))
               for name, value in model.named_parameters()}
    torch.save({"config": asdict(model.core.config), "state_dict": model.core.state_dict(),
                "training_state": model.state_dict(), "seed": seed, "arm": arm, "plan": PLAN},
               output/"final.pt")
    receipt = {"plan": PLAN, "seed": seed, "arm": arm, "seconds": time.perf_counter()-started,
               "feature_version": version, "feature_manifest_sha256": digest(features/"manifest.json"),
               "initial_sha256": digest(output/"initial.pt"), "initial_tensors_sha256": initial_tensor_hash,
               "final_sha256": digest(output/"final.pt"),
               "batch_values_sha256": hashlib.sha256(choices.tobytes()+starts.tobytes()).hexdigest(),
               "parameters_with_grad": sorted(gradient_names),
               "parameter_count": sum(p.numel() for p in model.parameters()),
               "batch_table_sha256": digest(output/"batch-table.npz"), "changed_parameters": changed,
               "torch": torch.__version__, "device": torch.cuda.get_device_name(0),
               "status": "FIT_COMPLETED_NOT_QUALITY_ACCEPTED"}
    write_json(output/"fit.json", receipt)
    return {k: receipt[k] for k in ("status", "seconds", "final_sha256")}


def ratio(numerator, denominator):
    return None if denominator == 0 else numerator/denominator


def summarize_scene(records):
    active_ok = active_total = absent_false = absent_total = 0
    missed = meaningful = false_events = 0
    previous_choice = -1
    seconds = sum(r["dt"] for r in records if r["observed"])
    geom_errors = []
    for r in records:
        known = r["known"]
        if not r["observed"]:
            # Missing observation is neither lost focus nor confirmed target absence.
            continue
        passive = np.where(known, r["passive"], -1)
        choice = int(passive.argmax()) if passive.max() >= PLAN["threshold"] else -1
        if choice != previous_choice and choice >= 0 and not r["passive_target"][choice]:
            false_events += 1
        previous_choice = choice
        for k in range(len(known)):
            if known[k] and r["passive_target"][k]:
                meaningful += 1
                missed += int(choice != k)
        if r["query_known"]:
            relevance = np.where(known, r["active"], -1)
            selected = int(relevance.argmax()) if relevance.max() >= PLAN["threshold"] else -1
            targets = (r["active_target"] > .5) & known
            if targets.any():
                active_total += 1
                active_ok += int(selected >= 0 and targets[selected])
            else:
                absent_total += 1
                absent_false += int(selected >= 0)
        if r["geometry_mse"] is not None:
            geom_errors.append(r["geometry_mse"])
    return {"miss_rate": ratio(missed, meaningful), "false_focus_per_minute": ratio(60*false_events, seconds),
            "active_acquisition": ratio(active_ok, active_total),
            "unsupported_query_selection_rate": ratio(absent_false, absent_total),
            "geometry_mse": None if not geom_errors else float(np.mean(geom_errors)),
            "meaningful_frames": meaningful, "active_frames": active_total,
            "unsupported_query_frames": absent_total, "seconds": seconds}


@torch.inference_mode()
def evaluate(corpus, features, checkpoint, output, *, split):
    device = edge_device()
    output.mkdir(exist_ok=False)
    saved = torch.load(checkpoint, map_location=device, weights_only=True)
    version, scenes = load_scenes(corpus, features, split)
    if saved["config"]["feature_version"] != version or saved["plan"] != PLAN:
        raise ValueError("checkpoint/data/protocol mismatch")
    model = TemporalVision(Config(**saved["config"])).to(device).eval()
    model.load_state_dict(saved["state_dict"])
    rows = []
    for i, scene in enumerate(scenes):
        batch = batch_window(scenes, [i], [0], len(scene["dt"]), device)
        state, records = None, []
        for t in range(len(scene["dt"])-1):
            out, state = model(event_at(batch, t, version), state, carry_state=saved["arm"] == "carry")
            if t < PLAN["burn"]:
                continue
            known = scene["known"][t] & scene["region_known"][t]
            future = known & scene["known"][t+1] & scene["region_known"][t+1]
            prediction = out["prediction_mean"][0].cpu().numpy()
            error = None if not future.any() else float(((prediction[future]-scene["geometry"][t+1, future])**2).mean())
            records.append({"dt": float(scene["dt"][t]), "observed": bool(scene["observed"][t]), "known": known,
                            "passive": out["passive_salience"][0].cpu().numpy(),
                            "active": out["active_relevance"][0].cpu().numpy(),
                            "passive_target": scene["passive_target"][t],
                            "active_target": scene["active_target"][t],
                            "query_known": bool(scene["query_known"][t]), "geometry_mse": error})
        rows.append({"scene": scene["name"], "group": scene["group"], **summarize_scene(records)})
    keys = ("miss_rate", "false_focus_per_minute", "active_acquisition", "unsupported_query_selection_rate", "geometry_mse")
    macro = {key: float(np.mean([r[key] for r in rows if r[key] is not None]))
             if any(r[key] is not None for r in rows) else None for key in keys}
    result = {"split": split, "seed": saved["seed"], "arm": saved["arm"], "plan": PLAN,
              "checkpoint_sha256": digest(checkpoint), "feature_manifest_sha256": digest(features/"manifest.json"),
              "scenes": rows, "scene_macro": macro, "quality": "REPORT_ALL_ARMS_BEFORE_DECISION"}
    write_json(output/"metrics.json", result)
    return macro


def main():
    parser = argparse.ArgumentParser()
    sub = parser.add_subparsers(dest="command", required=True)
    p = sub.add_parser("extract")
    p.add_argument("--model-dir", type=Path, required=True)
    for name in ("extract", "fit", "evaluate"):
        q = p if name == "extract" else sub.add_parser(name)
        q.add_argument("--corpus", type=Path, required=True)
        q.add_argument("--output", type=Path, required=True)
        if name != "extract":
            q.add_argument("--features", type=Path, required=True)
        if name == "fit":
            q.add_argument("--seed", type=int, choices=PLAN["seeds"], required=True)
            q.add_argument("--arm", choices=("reset", "carry"), required=True)
        if name == "evaluate":
            q.add_argument("--checkpoint", type=Path, required=True)
            q.add_argument("--split", choices=("dev", "sealed"), required=True)
    args = vars(parser.parse_args())
    command = args.pop("command")
    print(json.dumps(globals()[command](**args)))


if __name__ == "__main__":
    torch.set_num_threads(1)
    main()
