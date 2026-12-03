"""Finite new same-budget readout comparison. GPU fits are edge-only."""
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
from experiment import (PLAN as ORIGINAL_PLAN, TrainingModel, batch_window, digest,
    edge_device, event_at, extract, load_scenes, checked_archive, losses as original_losses,
    masked_bce, ratio, write_json)
from temporal import Config
from temporal_v2 import ARMS, ReadoutVision, balanced_bce, matching_loss
from corpus_v2 import SEED_BASE, SEED_STRIDE
from corpus import SCENARIOS, SPLITS

PLAN = {**ORIGINAL_PLAN, "schema": "visual-attention-readout-v2", "arms": list(ARMS),
        "state": "carry-both", "corpus_seed_base": SEED_BASE, "corpus_seed_stride": SEED_STRIDE,
        "scope": "Combined readout/objective repair; new synthetic appearances, no individual-cause or live-consumer claim"}
SOURCE_FILES = ("temporal.py", "experiment.py", "encoder.py", "corpus.py", "temporal_v2.py", "experiment_v2.py", "corpus_v2.py", "compare_v2.py")


def source_pins():
    return {name: digest(Path(__file__).with_name(name)) for name in SOURCE_FILES}


def validate_manifest(metadata):
    if (metadata.get("schema"), metadata.get("seed_base"), metadata.get("seed_stride")) != (
            "synthetic-rgb-readout-v2", SEED_BASE, SEED_STRIDE):
        raise ValueError("new frozen appearance corpus required")
    expected = {(f"v2-group-{g:02}-{scenario}.npz", split, g, scenario)
                for split, groups in SPLITS.items() for g in groups for scenario in SCENARIOS}
    actual = [(x["file"], x["split"], x["group"], x["scenario"]) for x in metadata["scenes"]]
    if len(actual) != len(expected) or set(actual) != expected:
        raise ValueError("complete unique episode-isolated corpus required")


def new_scenes(corpus, features, split):
    metadata = json.loads((corpus/"manifest.json").read_text(encoding="utf-8"))
    validate_manifest(metadata)
    version, scenes = load_scenes(corpus, features, split)
    expected = {(x["file"],x["group"]) for x in metadata["scenes"] if x["split"] == split}
    actual = [(x["name"],x["group"]) for x in scenes]
    if len(actual) != len(expected) or set(actual) != expected:
        raise ValueError("complete unique feature cohort required")
    records = {r["file"]: r for r in metadata["scenes"]}
    for scene in scenes:
        with checked_archive(corpus, records[scene["name"]]) as source:
            scene["query_absent"] = source["query_absent"]
        visible_target = ((scene["active_target"]>.5) & scene["known"] & scene["region_known"]).any(-1)
        scene["query_label_known"] = scene["query_known"] & scene["observed"] & (visible_target | scene["query_absent"])
    return version, scenes


def batch_v2(scenes, choices, starts, length, device):
    batch = batch_window(scenes, choices, starts, length, device)
    for key in ("query_absent", "query_label_known"):
        batch[key] = torch.as_tensor(np.stack([scenes[i][key][s:s+length] for i,s in zip(choices,starts)]), device=device)
    return batch


class ReadoutTraining(TrainingModel):
    def __init__(self, version, arm):
        nn.Module.__init__(self)
        self.core = ReadoutVision(Config(version), arm=arm)
        self.fusion_decoder = nn.Linear(self.core.config.fused_dim, self.core.config.visual_dim)


def batch_table(scenes, seed):
    rng = np.random.default_rng(seed+101)
    length = PLAN["burn"]+PLAN["scored"]+1
    choices = rng.integers(0, len(scenes), (PLAN["steps"], PLAN["batch"]))
    starts = np.empty_like(choices)
    positive = negative = 0
    for row, selected in enumerate(choices):
        for col, i in enumerate(selected):
            start = int(rng.integers(0, len(scenes[i]["dt"])-length+1))
            starts[row, col] = start
            sl = slice(start+PLAN["burn"], start+PLAN["burn"]+PLAN["scored"])
            known = scenes[i]["known"][sl] & scenes[i]["region_known"][sl]
            target = scenes[i]["passive_target"][sl] > .5
            # Mirror per-stream loss denominators, not raw long-scene frequency.
            n = known.sum(-1).clip(1)
            positive += float(((known & target).sum(-1)/n).sum())
            negative += float(((known & ~target).sum(-1)/n).sum())
    if min(positive, negative) <= 0:
        raise ValueError("training windows lack a class")
    return choices, starts, {"positive": positive, "negative": negative}


def loss_v2(output, batch, t, arm, balance):
    label_batch = {**batch, "query_known": batch["query_label_known"]}
    value = original_losses(output, label_batch, t)
    if arm == "reference-v1":
        return value
    current = batch["known"][:, t] & batch["region_known"][:, t]
    old_passive = masked_bce(output["passive_salience"], batch["passive_target"][:, t], current, 3.)
    old_active = masked_bce(output["active_relevance"], batch["active_target"][:, t], current & batch["query_label_known"][:, t, None])
    old_search = masked_bce(output["search_priority"], batch["search_target"][:, t], batch["query_label_known"][:, t] & batch["observed"][:, t])
    passive = balanced_bce(output["passive_salience"], batch["passive_target"][:, t], current, **balance)
    active = matching_loss(output["matching_logits"], (batch["active_target"][:, t]>.5) & current,
                           batch["query_absent"][:, t], batch["query_label_known"][:, t])
    return value-old_passive-old_active-.25*old_search+passive+1.25*active


def fit(corpus, features, output, *, seed, arm):
    if seed not in PLAN["seeds"] or arm not in ARMS:
        raise ValueError("frozen arm/seed required")
    device = edge_device()
    output.mkdir(exist_ok=False)
    version, scenes = new_scenes(corpus, features, "train")
    torch.manual_seed(seed); torch.cuda.manual_seed_all(seed)
    model = ReadoutTraining(version, arm).to(device)
    torch.save(model.state_dict(), output/"initial.pt")
    initial = {n:p.detach().cpu().clone() for n,p in model.named_parameters()}
    tensor_hash = hashlib.sha256()
    for n,v in model.state_dict().items():
        tensor_hash.update(n.encode());tensor_hash.update(v.detach().cpu().contiguous().numpy().tobytes())
    choices, starts, balance = batch_table(scenes, seed)
    np.savez(output/"batch-table.npz", choices=choices, starts=starts)
    optimizer = torch.optim.AdamW(model.parameters(), lr=PLAN["lr"], weight_decay=PLAN["weight_decay"])
    length = PLAN["burn"]+PLAN["scored"]+1
    gradient_names = set();tick=time.perf_counter();pins=source_pins()
    with (output/"train.jsonl").open("x", encoding="utf-8") as log:
        for step in range(PLAN["steps"]):
            batch=batch_v2(scenes,choices[step],starts[step],length,device)
            optimizer.zero_grad(set_to_none=True); state=None;total=0.
            for t in range(length-1):
                if t < PLAN["burn"]:
                    with torch.no_grad(): _,state=model(event_at(batch,t,version),state)
                else:
                    out,state=model(event_at(batch,t,version),state)
                    total=total+loss_v2(out,batch,t,arm,balance).mean()/PLAN["scored"]
            if not bool(torch.isfinite(total)):
                raise ValueError("nonfinite training loss")
            total.backward()
            gradient_names.update(n for n,p in model.named_parameters() if p.grad is not None)
            norm=torch.nn.utils.clip_grad_norm_(model.parameters(),PLAN["clip"],error_if_nonfinite=True)
            optimizer.step()
            log.write(json.dumps({"step":step,"loss":total.item(),"gradient_norm":norm.item()})+"\n")
    if source_pins()!=pins:raise ValueError("source changed")
    torch.save({"config":asdict(model.core.config),"state_dict":model.core.state_dict(),
                "training_state":model.state_dict(),"seed":seed,"arm":arm,"plan":PLAN,"source_pins":pins},output/"final.pt")
    receipt={"plan":PLAN,"seed":seed,"arm":arm,"seconds":time.perf_counter()-tick,"source_pins":pins,
        "feature_version":version,"feature_manifest_sha256":digest(features/"manifest.json"),
        "initial_sha256":digest(output/"initial.pt"),"initial_tensors_sha256":tensor_hash.hexdigest(),
        "final_sha256":digest(output/"final.pt"),"batch_table_sha256":digest(output/"batch-table.npz"),
        "batch_values_sha256":hashlib.sha256(choices.tobytes()+starts.tobytes()).hexdigest(),"balance":balance,
        "parameter_count":sum(p.numel() for p in model.parameters()),"parameters_with_grad":sorted(gradient_names),
        "changed_parameters":{n:not torch.equal(p.detach().cpu(),initial[n]) for n,p in model.named_parameters()},
        "torch":torch.__version__,"device":torch.cuda.get_device_name(0),"status":"FIT_COMPLETED_NOT_QUALITY_ACCEPTED"}
    write_json(output/"fit.json",receipt)
    return {k:receipt[k] for k in ("status","seconds","final_sha256")}


def summarize_v2(records):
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
            "missed_frames": missed, "false_focus_events": false_events, "active_correct_frames": active_ok,
            "unsupported_selected_frames": absent_false, "geometry_scored_frames":len(geom_errors),
            "geometry_error_sum":sum(geom_errors), "meaningful_frames": meaningful, "active_frames": active_total,
            "unsupported_query_frames": absent_total, "seconds": seconds}


def query_visibility_counts(scene, burn):
    q=scene["query_known"][burn:-1];observed=scene["observed"][burn:-1]
    labelled=scene["query_label_known"][burn:-1]
    return {"query_unknown_frames":int(np.sum(q & observed & ~labelled)),
            "query_unobserved_frames":int(np.sum(q & ~observed))}


@torch.inference_mode()
def evaluate(corpus, features, checkpoint, output, *, split):
    device=edge_device();output.mkdir(exist_ok=False)
    saved=torch.load(checkpoint,map_location=device,weights_only=True)
    version,scenes=new_scenes(corpus,features,split)
    if saved["config"]["feature_version"]!=version or saved["plan"]!=PLAN or saved["source_pins"]!=source_pins():
        raise ValueError("checkpoint/data/protocol/source mismatch")
    model=ReadoutVision(Config(**saved["config"]),arm=saved["arm"]).to(device).eval()
    model.load_state_dict(saved["state_dict"])
    rows=[];tick=time.perf_counter()
    for i,scene in enumerate(scenes):
        batch=batch_v2(scenes,[i],[0],len(scene["dt"]),device);state=None;records=[]
        for t in range(len(scene["dt"])-1):
            out,state=model(event_at(batch,t,version),state)
            if t<PLAN["burn"]:continue
            known=scene["known"][t]&scene["region_known"][t]
            future=known&scene["known"][t+1]&scene["region_known"][t+1]
            pred=out["prediction_mean"][0].cpu().numpy()
            err=None if not future.any() else float(((pred[future]-scene["geometry"][t+1,future])**2).mean())
            records.append({"dt":float(scene["dt"][t]),"observed":bool(scene["observed"][t]),"known":known,
                "passive":out["passive_salience"][0].cpu().numpy(),"active":out["active_relevance"][0].cpu().numpy(),
                "passive_target":scene["passive_target"][t],"active_target":scene["active_target"][t],
                "query_known":bool(scene["query_label_known"][t]),"geometry_mse":err})
        rows.append({"scene":scene["name"],"group":scene["group"],**summarize_v2(records),
                     **query_visibility_counts(scene,PLAN["burn"])})
    keys=("miss_rate","false_focus_per_minute","active_acquisition","unsupported_query_selection_rate","geometry_mse")
    macro={k:float(np.mean([r[k] for r in rows if r[k] is not None])) if any(r[k] is not None for r in rows) else None for k in keys}
    totals={k:sum(r[k] for r in rows) for k in ("missed_frames","meaningful_frames","false_focus_events","seconds",
        "active_correct_frames","active_frames","unsupported_selected_frames","unsupported_query_frames","query_unknown_frames","query_unobserved_frames",
        "geometry_scored_frames","geometry_error_sum")}
    weighted={"miss_rate":ratio(totals["missed_frames"],totals["meaningful_frames"]),
        "false_focus_per_minute":ratio(60*totals["false_focus_events"],totals["seconds"]),
        "active_acquisition":ratio(totals["active_correct_frames"],totals["active_frames"]),
        "unsupported_query_selection_rate":ratio(totals["unsupported_selected_frames"],totals["unsupported_query_frames"]),
        "geometry_mse":ratio(totals["geometry_error_sum"],totals["geometry_scored_frames"])}
    result={"split":split,"seed":saved["seed"],"arm":saved["arm"],"plan":PLAN,"source_pins":source_pins(),
        "checkpoint_sha256":digest(checkpoint),"feature_manifest_sha256":digest(features/"manifest.json"),
        "scenes":rows,"scene_macro":macro,"frame_weighted":weighted,"totals":totals,
        "evaluation_seconds":time.perf_counter()-tick,"quality":"REPORT_ALL_FIXED_FINALS"}
    write_json(output/"metrics.json",result);return macro


if __name__=="__main__":
    torch.set_num_threads(1)
    parser=argparse.ArgumentParser();sub=parser.add_subparsers(dest="command",required=True)
    for command in ("extract","fit","evaluate"):
        p=sub.add_parser(command);p.add_argument("--corpus",type=Path,required=True);p.add_argument("--output",type=Path,required=True)
        if command=="extract":p.add_argument("--model-dir",type=Path,required=True)
        else:p.add_argument("--features",type=Path,required=True)
        if command=="fit":
            p.add_argument("--seed",type=int,choices=PLAN["seeds"],required=True);p.add_argument("--arm",choices=ARMS,required=True)
        if command=="evaluate":
            p.add_argument("--checkpoint",type=Path,required=True);p.add_argument("--split",choices=("dev","sealed"),required=True)
    args=vars(parser.parse_args());command=args.pop("command")
    print(json.dumps(globals()[command](**args)))
