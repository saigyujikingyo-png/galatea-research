"""Single-factor input ablation using the original finite labels and visual loop.

No model loading or download. Native callers inject the original crop consumer.
The CLI uses only exact logged crop results; missing actions remain unmeasured.
"""
from __future__ import annotations
import argparse
import copy
from dataclasses import asdict
import hashlib
import json
from pathlib import Path
import numpy as np
import torch
from belief_policy import (BeliefValues, BeliefPolicy, FeedbackConsumer, PROFILE,
                           CONTEXT_FEATURES, MODES, LEGACY)
from loop import AdaptiveLoop, DetailBudget, DetailResult, LocalView, Stamp
from policy import CausalValues, FocusPolicy, FEATURES, action_grid, value_loss
from experiment import (TaskInputs, ExactReplay, Evaluation, evaluate, counterfactual_rollout,
    temporal_targets, integrated_error, mask_training_arm, transformed_records, COCO_IDS)

PLAN = dict(profile=PROFILE, modes=list(MODES), seeds=[31,47,73], steps=120,
            optimizer="Adam", learning_rate=.001, gradient_clip=1., anchor_seq=15,
            prefix_frames=16, horizon_seconds=2., successor_period=.5, cost_weight=.02,
            label_calls=4, rollout_calls=6, pixels_per_call=640*640, rgb_size=[160,96],
            benchmark="previously-opened-fixed-benchmark-diagnostic")


def source_pins():
    paths = [LEGACY/n for n in ("loop.py", "policy.py", "experiment.py")]
    paths += [Path(__file__).with_name(n) for n in ("belief_policy.py", "experiment_belief.py")]
    return {str(p.relative_to(LEGACY.parent)).replace("\\", "/"):
            hashlib.sha256(p.read_bytes()).hexdigest() for p in paths}


def tensor_sha256(network):
    h = hashlib.sha256()
    for name, value in sorted(network.state_dict().items()):
        value = value.detach().cpu().contiguous()
        h.update(json.dumps([name, str(value.dtype), list(value.shape)]).encode())
        h.update(value.numpy().tobytes())
    return h.hexdigest()


def collect_example(rows, consumer, encoder_key):
    """Same original reference/anchor/targets, with a causal context prefix added."""
    class Recorder(BeliefPolicy):
        def __init__(self):
            super().__init__(BeliefValues(), arm="fixed")
            self.histories, self.contexts, self.captured = {}, [], None
        def step(self, views, stamp, relevance, features, budget, detail_busy=False):
            result = super().step(views, stamp, relevance, features, budget, detail_busy)
            self.histories = {key:self.histories.get(key,[])+[(v.copy(),m.copy())]
                              for key,(v,m) in self.last_features.items()}
            self.contexts.append(tuple(x.copy() for x in self.last_context))
            if stamp.seq == 15 and not detail_busy:
                self.captured = (copy.deepcopy(loop.scene), copy.deepcopy(loop.pending),
                    copy.deepcopy(self.histories), copy.deepcopy(self.contexts), action_grid(views,stamp))
            return result
    if (len(rows) != 90 or any(r.frame.stamp.seq != i or abs(r.frame.stamp.t-i/30)>1e-12
                              for i,r in enumerate(rows))):
        raise ValueError("original 90-frame, zero-based 30 Hz rendered trajectory required")
    recorder = Recorder()
    loop = AdaptiveLoop(TaskInputs(recorder), FeedbackConsumer(consumer,recorder.feedback),
                        encoder_key, DetailBudget(6,6*640*640))
    reference = evaluate(loop,rows)
    if recorder.captured is None:
        return None, dict(reason="anchor_consumer_busy",reference=reference)
    scene,pending,histories,contexts,actions = recorder.captured
    kwargs = dict(initial_scene=scene,pending=pending,call_cap=4,pixel_cap=4*640*640,mu_period=.5)
    suffix = rows[15:75]
    baseline = counterfactual_rollout(suffix,dict(kind="defer",delay=.5),consumer,encoder_key,**kwargs)
    candidates = [counterfactual_rollout(suffix,a,consumer,encoder_key,**kwargs) for a in actions]
    targets,valid = temporal_targets(baseline,candidates,horizon_end=2.5,cost_weight=.02)
    slots = list(histories)
    length = max(len(v) for v in histories.values())
    values = np.zeros((length,len(slots),len(FEATURES)),np.float32)
    known = np.zeros_like(values,bool)
    resets = np.zeros((length,len(slots)),bool)
    target = np.full((length,len(slots),8),np.nan,np.float32)
    mask = np.zeros_like(target,bool)
    for slot,key in enumerate(slots):
        history = histories[key]
        offset = length-len(history)
        resets[offset,slot] = True
        for t,(v,m) in enumerate(history,offset):
            values[t,slot],known[t,slot] = v,m
    for action,y,ok in zip(actions,targets,valid):
        slot = slots.index(action["slot"])
        target[-1,slot,action["head"]] = y
        mask[-1,slot,action["head"]] = ok
    scene_slot = slots.index(None)
    if not mask[-1,scene_slot,6]:
        return None, dict(reason="common_action_unmeasured",reference=reference)
    if length != 16 or len(contexts) != length:
        raise ValueError("original single prefix anchor changed")
    example = dict(values=values,known=known,targets=target,valid=mask,resets=resets,
        scene_slot=scene_slot,context_values=np.stack([x[0] for x in contexts]),
        context_known=np.stack([x[1] for x in contexts]))
    return example, dict(reason="collected",reference=reference,actions=len(actions),
                         supervised=int(valid.sum()))


def sequence_loss(network, example, device="cpu"):
    """Original birth resets, full-prefix BPTT and value_loss; no new target term."""
    x,m,y,v = [torch.as_tensor(example[k],device=device) for k in ("values","known","targets","valid")]
    c,cm = [torch.as_tensor(example[k],device=device) for k in ("context_values","context_known")]
    reset = torch.as_tensor(example["resets"],device=device)
    if (x.ndim != 3 or x.shape != m.shape or x.shape[-1] != len(FEATURES)
            or y.shape != v.shape or y.shape != (*x.shape[:2],8)
            or c.shape != (x.shape[0],len(CONTEXT_FEATURES)) or c.shape != cm.shape
            or reset.shape != x.shape[:2] or any(q.dtype != torch.bool for q in (m,v,cm,reset))
            or not v.any()):
        raise ValueError("explicit belief sequence/masks")
    state = torch.zeros(x.shape[1],network.hidden,device=device)
    scores = []
    for t in range(x.shape[0]):
        state = torch.where(reset[t,:,None],torch.zeros_like(state),state)
        score,state = network(x[t].float(),m[t],state,c[t].float(),cm[t])
        scores.append(score)
    return value_loss(torch.stack(scores).reshape(-1,8),y.float().reshape(-1,8),v.reshape(-1,8))


def train(network, examples, *, seed, device="cpu"):
    if not examples or seed not in PLAN["seeds"]:
        raise ValueError("fixed paired training plan")
    torch.manual_seed(seed)
    network.to(device)
    optimizer = torch.optim.Adam(network.parameters(),lr=.001)
    losses = []
    for step in range(120):
        loss = sequence_loss(network,examples[step%len(examples)],device)
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(network.parameters(),1.)
        optimizer.step()
        losses.append(float(loss.detach().cpu()))
    return losses


def evaluate_policy(rows, consumer, encoder_key, network, *, arm):
    policy = BeliefPolicy(network,arm=arm)
    loop = AdaptiveLoop(TaskInputs(policy),FeedbackConsumer(consumer,policy.feedback),
                        encoder_key,DetailBudget(6,6*640*640))
    return evaluate(loop,rows)


def load_dataset(data_root):
    """Reuse the original proposal/splits, image bytes and current explicit 160 renderer."""
    from PIL import Image
    root = Path(data_root)
    proposal = json.loads((root/"source-proposal.json").read_text(encoding="utf-8"))
    downloads = json.loads((root/"download-s3-result.json").read_text(encoding="utf-8"))
    pins = {x["image_id"]:x for x in downloads}
    sources = {x["image"]["id"]:x for x in proposal["sources"]}
    groups = proposal["split"]
    ids = sum([groups[s] for s in ("train","dev","test")],[])
    if (set(groups) != {"train","dev","test"} or len(ids) != len(set(ids))
            or set(ids) != set(sources) or [len(groups[s]) for s in ("train","dev","test")] != [8,2,2]
            or tuple(c["id"] for c in proposal["categories"]) != COCO_IDS):
        raise ValueError("original grouped photo plan")
    dataset = {split:[] for split in groups}
    assets = {n:hashlib.sha256((root/n).read_bytes()).hexdigest()
              for n in ("source-proposal.json","download-s3-result.json")}
    for split in ("train","dev","test"):
        for image_id in groups[split]:
            source = sources[image_id]
            name = source["image"]["file_name"]
            file = root/"images"/name
            if Path(name).name != name or hashlib.sha256(file.read_bytes()).hexdigest() != pins[image_id]["sha256"]:
                raise ValueError("original source image bytes")
            assets["images/"+name] = pins[image_id]["sha256"]
            with Image.open(file) as image:
                rgb = np.array(image.convert("RGB"))
            for variant in (0,1):
                dataset[split].append((image_id,variant,transformed_records(source,rgb,variant)))
    return dataset,assets


def exact_replay(log_path, expected_sha256, dataset, encoder_key):
    """Original ExactReplay populated only after every logged crop's input-byte match.

    This proves rendered input equality, not that old and new renderer source
    bytes match. Original run source/model provenance remains an external input.
    """
    raw = Path(log_path).read_bytes()
    if hashlib.sha256(raw).hexdigest() != expected_sha256:
        raise ValueError("original replay log changed")
    rows = {r.frame.stamp:r for group in dataset.values() for _,_,trajectory in group for r in trajectory}
    replay = ExactReplay()
    for line in raw.splitlines():
        item = json.loads(line)
        stamp = Stamp(**item["parent"])
        stamp.check()
        if stamp not in rows or item["encoder_key"] != encoder_key or item["resize"] != [640,640]:
            raise ValueError("original replay source/consumer profile")
        crop = tuple(item["crop"])
        if (len(crop) != 4 or any(type(x) is not int for x in crop)
                or min(crop[:2]) < 0 or min(crop[2:]) <= 0
                or crop[0]+crop[2] > stamp.width or crop[1]+crop[3] > stamp.height):
            raise ValueError("actual replay crop")
        x,y,w,h = crop
        rgb = np.array(rows[stamp].rgb[y:y+h,x:x+w],copy=True)
        if hashlib.sha256(rgb.tobytes()).hexdigest() != item["rgb_sha256"]:
            raise ValueError("rendered replay input bytes differ")
        rgb.flags.writeable = False
        view = LocalView(stamp,item["object_id"],crop,rgb,encoder_key)
        detections = tuple((tuple(box),category,score) for box,category,score in item["detections"])
        result = DetailResult(view,detections,item["available_at"],consumer_kind="rtdetr",model_calls=0)
        # Reuse the same validated actual-result metadata check as the online path.
        from belief_policy import ObservationFeedback
        feedback = ObservationFeedback()
        feedback.advance(stamp)
        feedback.register(result)
        replay.put(result)
    return replay


def _write(path, value):
    path.write_text(json.dumps(value,indent=2,allow_nan=False),encoding="utf-8")


def run_pair(dataset, consumer, encoder_key, output_root, *, arm="joint", device="cpu", assets=None):
    """Six fits: observed/masked x seeds31/47/73. Caller owns finite physical execution.

    Both modes share actual crops/labels and identical initial tensors. This
    function never loads a model, changes the old pipeline or opens new data.
    """
    if arm not in ("time","joint") or set(dataset) != {"train","dev","test"}:
        raise ValueError("explicit paired arm and grouped dataset")
    group_ids = [set(x[0] for x in dataset[s]) for s in ("train","dev","test")]
    if any(group_ids[i] & group_ids[j] for i in range(3) for j in range(i+1,3)):
        raise ValueError("image group leakage")
    for split,expected_images in (("train",8),("dev",2),("test",2)):
        group = dataset[split]
        identities = [(image,variant) for image,variant,_ in group]
        images = set(image for image,variant in identities)
        if (len(images) != expected_images or len(identities) != 2*expected_images
                or set(identities) != {(image,variant) for image in images for variant in (0,1)}):
            raise ValueError("original complete two-variant trajectory cohort required")
    out = Path(output_root)
    out.mkdir(parents=True,exist_ok=False)
    pins = source_pins()
    plan = dict(PLAN,arm=arm,context_features=list(CONTEXT_FEATURES),source_pins=pins,
                assets=assets or {},encoder_key=encoder_key)
    _write(out/"plan.json",plan)
    examples,collection = [],[]
    for image,variant,rows in dataset["train"]:
        example,receipt = collect_example(rows,consumer,encoder_key)
        collection.append(dict(image_id=image,variant=variant,
            **{k:asdict(v) if isinstance(v,Evaluation) else v for k,v in receipt.items()}))
        if example is not None:
            examples.append(mask_training_arm(example,arm))
    _write(out/"collection.json",collection)
    if not examples:
        raise RuntimeError("no original common measured training anchors")
    np.savez_compressed(out/"training-targets.npz",**{
        str(i)+"_"+k:v for i,e in enumerate(examples) for k,v in e.items()})
    targets_sha = hashlib.sha256((out/"training-targets.npz").read_bytes()).hexdigest()
    finals = []
    for seed in PLAN["seeds"]:
        torch.manual_seed(seed)
        initial = BeliefValues(CausalValues())
        initial_sha = tensor_sha256(initial)
        for mode in MODES:
            network = copy.deepcopy(initial)
            network.mode = mode
            losses = train(network,examples,seed=seed,device=device)
            metadata = dict(profile=PROFILE,mode=mode,arm=arm,seed=seed,plan=plan,
                initial_tensors_sha256=initial_sha,training_targets_sha256=targets_sha,
                parameter_count=sum(p.numel() for p in network.parameters()),losses=losses)
            file = out/(mode+"-"+str(seed)+".pt")
            torch.save(dict(**metadata,state_dict=network.cpu().state_dict()),file)
            finals.append(dict(**metadata,path=file.name,sha256=hashlib.sha256(file.read_bytes()).hexdigest()))
    # Exact six files are frozen before the first dev/test forward, then loaded
    # from those files. The selector cannot silently use a different in-RAM fit.
    _write(out/"frozen-finals.json",finals)
    measurements = []
    for split in ("dev","test"):
        for image,variant,rows in dataset[split]:
            fixed = AdaptiveLoop(TaskInputs(FocusPolicy(CausalValues(),arm="fixed")),consumer,
                                 encoder_key,DetailBudget(6,6*640*640))
            trials = [("fixed",None,evaluate(fixed,rows))]
            for fit in finals:
                file = out/fit["path"]
                if hashlib.sha256(file.read_bytes()).hexdigest() != fit["sha256"]:
                    raise ValueError("frozen checkpoint changed")
                saved = torch.load(file,map_location=device,weights_only=True)
                if any(saved[k] != fit[k] for k in ("profile","mode","arm","seed","plan","initial_tensors_sha256","training_targets_sha256")):
                    raise ValueError("checkpoint binding")
                network = BeliefValues(mode=fit["mode"]).to(device)
                network.load_state_dict(saved["state_dict"],strict=True)
                trials.append((fit["mode"],fit["seed"],evaluate_policy(rows,consumer,encoder_key,network,arm=arm)))
            for mode,seed,result in trials:
                measurements.append(dict(split=split,image_id=image,variant=variant,mode=mode,seed=seed,
                    **asdict(result),mean_error=integrated_error(result,3.)))
    _write(out/"evaluation.json",measurements)
    summary = []
    for split in ("dev","test"):
        for mode,seed in [("fixed",None),*((m,s) for s in PLAN["seeds"] for m in MODES)]:
            cohort = [x for x in measurements if x["split"] == split and x["mode"] == mode and x["seed"] == seed]
            complete = bool(cohort) and all(x["complete"] and x["mean_error"] is not None
                and all(v is not None for v in x["unknown"]) for x in cohort)
            summary.append(dict(split=split,mode=mode,seed=seed,trajectories=len(cohort),complete=complete,
                macro_error=float(np.mean([x["mean_error"] for x in cohort])) if complete else None,
                macro_unknown=float(np.mean([np.mean(x["unknown"]) for x in cohort])) if complete else None,
                actual_calls=[x["calls"] for x in cohort],preprocess_pixels=[x["preprocess_pixels"] for x in cohort]))
    if source_pins() != pins:
        raise ValueError("research source changed during run")
    _write(out/"summary.json",dict(status="DIAGNOSTIC_ONLY",rows=summary,
        source_unchanged=True,no_new_holdout=True,no_quality_acceptance_or_activation=True))
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root",required=True)
    parser.add_argument("--replay-log",required=True)
    parser.add_argument("--replay-sha256",required=True)
    parser.add_argument("--encoder-key",required=True)
    parser.add_argument("--output",required=True)
    parser.add_argument("--arm",choices=("joint","time"),default="joint")
    parser.add_argument("--device",choices=("cpu","cuda"),default="cpu")
    args = parser.parse_args()
    dataset,assets = load_dataset(args.data_root)
    replay = exact_replay(args.replay_log,args.replay_sha256,dataset,args.encoder_key)
    assets["original_replay_log_sha256"] = args.replay_sha256
    assets["replay_basis"] = "exact capture/crop/RGB/resize/encoder; not source-byte equivalence"
    run_pair(dataset,replay,args.encoder_key,args.output,arm=args.arm,device=args.device,assets=assets)


if __name__ == "__main__":
    main()
