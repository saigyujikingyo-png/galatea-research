"""Counterfactual short-horizon labels and closed-loop evaluation.

All training/evaluation truth stays here. It is never passed into ObjectState,
FocusPolicy or the actual crop recognizer. Hardware/data plans are separate from
this mechanism API and must be frozen before collecting a new run.
"""
from __future__ import annotations
from dataclasses import dataclass
import copy
import math
import time
import numpy as np
import torch
from loop import (AdaptiveLoop, DetailBudget, DetailResult, ObjectState,
                  local_view_key, _iou, match_boxes)
from policy import CausalValues, FEATURES, DELAYS, value_loss


class MissingCrop(LookupError):
    pass


class ExactReplay:
    """Only exact captured RGB, crop, preprocessing and consumer results may be reused."""
    def __init__(self):
        self.table = {}
        self.hits = 0
        self.misses = 0

    def put(self, result):
        key = local_view_key(result.view)
        if key in self.table:
            old = self.table[key]
            if old.detections != result.detections or old.available_at != result.available_at:
                raise ValueError("conflicting exact crop observation")
        self.table[key] = result

    def __call__(self, view):
        key = local_view_key(view)
        if key not in self.table:
            self.misses += 1
            raise MissingCrop("actual local result not collected")
        self.hits += 1
        # Replay makes no physical model call. Count logical calls separately.
        r = self.table[key]
        return DetailResult(view,r.detections,r.available_at,r.relations,r.consumer_kind,0)


class RTDetrConsumer:
    """Inject the already frozen processor/model; no downloads, device discovery or activation."""
    def __init__(self, processor, model, *, device, encoder_key, now, threshold=.5):
        self.processor, self.model = processor, model.eval()
        self.now = now
        self.device, self.encoder_key, self.threshold = device,encoder_key,threshold
        self.model_calls, self.consumer_seconds = 0,0.

    def __call__(self, view):
        from PIL import Image
        if view.encoder_key != self.encoder_key or view.resize != (640,640):
            raise ValueError("consumer profile")
        start = time.perf_counter()
        started_at = float(self.now())
        if not math.isfinite(started_at) or started_at < view.parent_stamp.t:
            raise ValueError("consumer source clock")
        inputs = self.processor(images=Image.fromarray(view.rgb),return_tensors="pt")
        if tuple(inputs["pixel_values"].shape[-2:]) != (640,640):
            raise ValueError("actual preprocess differs from budget")
        inputs = {k:v.to(self.device) for k,v in inputs.items()}
        self.model_calls += 1
        with torch.inference_mode():
            output = self.model(**inputs)
        height,width = view.rgb.shape[:2]
        result = self.processor.post_process_object_detection(
            output,threshold=self.threshold,
            target_sizes=torch.tensor([[height,width]],device=self.device))[0]
        boxes = result["boxes"].detach().cpu().tolist()
        labels = result["labels"].detach().cpu().tolist()
        scores = result["scores"].detach().cpu().tolist()
        elapsed = time.perf_counter()-start
        self.consumer_seconds += elapsed
        available_at = float(self.now())
        if not math.isfinite(available_at) or available_at < started_at:
            raise ValueError("consumer source clock regressed")
        detections = []
        for (x0,y0,x1,y1),label,score in zip(boxes,labels,scores):
            x0,x1 = max(0.,x0),min(float(width),x1)
            y0,y1 = max(0.,y0),min(float(height),y1)
            if x1>x0 and y1>y0:
                detections.append(((x0/width,y0/height,(x1-x0)/width,(y1-y0)/height),int(label),float(score)))
        detections.sort(key=lambda d:d[2],reverse=True)
        return DetailResult(view,tuple(detections[:16]),available_at,
                            consumer_kind="rtdetr",model_calls=1)


@dataclass(frozen=True)
class Truth:
    box: tuple
    category: int
    category_known: bool = True
    task_weight: float = 1.


@dataclass(frozen=True)
class FrameRecord:
    frame: object
    rgb: np.ndarray
    truth: tuple[Truth,...] | None
    aligned: tuple = ()
    relevance: dict | None = None
    features: dict | None = None


@dataclass(frozen=True)
class Evaluation:
    times: tuple[float,...]
    errors: tuple[float | None,...]
    unknown: tuple[float | None,...]
    calls: int
    preprocess_pixels: int
    crop_pixels: int
    model_calls: int
    elapsed: float
    complete: bool


def observation_error(views, truth, stamp, *, category_ttl=2.):
    """Fixed labeled-grid denominator; visible abstentions count as misses.

    Position and category errors have equal weight. No relations are scored
    without an independent relation annotation. Matching uses geometry, not class.
    """
    if truth is None:
        return None,None
    candidates = [v for v in views if v.visibility == "observed" and v.position
                  and v.position.stamp == stamp]
    pairs,_ = match_boxes([target.box for target in truth],
                          [view.position.value for view in candidates])
    matched = dict(pairs)
    used = {j for i,j in pairs}
    total,unknown,weight = 0.,0.,0.
    for index,target in enumerate(truth):
        if target.task_weight <= 0 or not math.isfinite(target.task_weight):
            raise ValueError("truth weight")
        w = target.task_weight
        weight += w
        if index not in matched:
            total += w
            unknown += w
            continue
        view = candidates[matched[index]]
        overlap = _iou(target.box,view.position.value)
        position_error = 1-overlap
        if not target.category_known:
            total += w*position_error
            continue
        known = view.category is not None and 0 <= stamp.t-view.category.stamp.t <= category_ttl
        category_error = float(not known or view.category.value[0] != target.category)
        unknown += w*float(not known)
        total += w*(position_error+category_error)/2
    # False positives on empty or nonempty labeled frames are not free.
    false_positive = len(candidates)-len(used)
    if not truth:
        return float(false_positive>0),0.
    return (total+false_positive)/(weight+false_positive),unknown/weight


def evaluate(loop, records, *, category_ttl=2.):
    start = time.perf_counter()
    before = (loop.budget.calls,loop.budget.pixels,loop.budget.input_pixels,loop.budget.model_calls)
    times,errors,unknown = [],[],[]
    complete = True
    for record in records:
        try:
            result = loop.tick(record.frame,record.rgb,aligned=record.aligned,
                               relevance=record.relevance,features=record.features)
            views = result["objects"]
        except MissingCrop:
            # A missing counterfactual is unmeasured; do not turn its score into a target.
            complete = False
            views = loop.scene.snapshot()
        error,cover = observation_error(views,record.truth,record.frame.stamp,category_ttl=category_ttl)
        times.append(record.frame.stamp.t)
        errors.append(error)
        unknown.append(cover)
    after = (loop.budget.calls,loop.budget.pixels,loop.budget.input_pixels,loop.budget.model_calls)
    return Evaluation(tuple(times),tuple(errors),tuple(unknown),
        *(a-b for a,b in zip(after,before)),time.perf_counter()-start,complete)


class FixedSuccessor:
    """One intervention, then the same causal full-frame policy mu for every action."""
    def __init__(self, first_action, period=.5):
        if period not in DELAYS:
            raise ValueError("mu period")
        self.first = copy.deepcopy(first_action)
        self.period,self.next_due = period,-math.inf

    def step(self, views, stamp, relevance, features, budget, detail_busy=False):
        if detail_busy or stamp.t+1e-9<self.next_due:
            return None
        if self.first is not None:
            action,self.first = self.first,None
        else:
            action = dict(kind="full",roi=(0.,0.,1.,1.),object_id=None,delay=self.period)
        self.next_due = stamp.t+action["delay"]
        if action["kind"] == "defer" or not budget.available():
            return None
        return action


def counterfactual_rollout(records, action, consumer, encoder_key, *, initial_scene=None,
                           pending=None, call_cap=4, pixel_cap=4*640*640, mu_period=.5):
    loop = AdaptiveLoop(FixedSuccessor(action,mu_period),consumer,encoder_key,
                        DetailBudget(call_cap,pixel_cap))
    if initial_scene is not None:
        loop.scene = copy.deepcopy(initial_scene)
    loop.pending = copy.deepcopy(pending)
    return evaluate(loop,records)


def integrated_error(evaluation, horizon_end):
    if (not evaluation.complete or not evaluation.times or
            any(v is None for v in evaluation.errors) or
            horizon_end<=evaluation.times[0]):
        return None
    total = 0.
    for i,(t,error) in enumerate(zip(evaluation.times,evaluation.errors)):
        end = evaluation.times[i+1] if i+1<len(evaluation.times) else horizon_end
        if end<=t or end>horizon_end+1e-9:
            raise ValueError("common evaluation time grid")
        total += error*(end-t)
    return total/(horizon_end-evaluation.times[0])


def temporal_targets(baseline, candidates, *, horizon_end, cost_weight=.02):
    """Fixed H mean error gain less cost; unavailable labels stay masked.

    All candidates must share the same complete, labeled evaluation grid.
    The initial defer baseline and every candidate use the same successor mu.
    """
    base = integrated_error(baseline,horizon_end)
    values = np.full(len(candidates),np.nan,dtype=np.float32)
    known = np.zeros(len(candidates),dtype=bool)
    for i,candidate in enumerate(candidates):
        if candidate.times != baseline.times:
            raise ValueError("counterfactual evaluation denominator")
        error = integrated_error(candidate,horizon_end)
        if base is not None and error is not None:
            values[i] = base-error-cost_weight*candidate.preprocess_pixels/(640*640)
            known[i] = True
    return values,known


def train_sequences(network, sequences, *, steps, learning_rate, seed, device="cpu"):
    """Train full prefix sequences; caller freezes grouped splits before invoking.

    Each sequence: values[T,S,F], known[T,S,F], targets[T,S,8], valid[T,S,8].
    S is a stable observed slot (scene plus track IDs) within this trajectory.
    A sequence cannot include future-derived input fields or cross a split.
    """
    if steps<=0 or not sequences:
        raise ValueError("training plan")
    torch.manual_seed(seed)
    network.to(device)
    optimizer = torch.optim.Adam(network.parameters(),lr=learning_rate)
    history = []
    for step in range(steps):
        sample = sequences[step%len(sequences)]
        values,known,target,valid = [
            torch.as_tensor(sample[k],device=device) for k in ("values","known","targets","valid")]
        values,target = values.float(),target.float()
        known,valid = known.bool(),valid.bool()
        if (values.ndim != 3 or values.shape != known.shape or
                values.shape[-1] != len(FEATURES) or
                target.shape != valid.shape or target.shape != (*values.shape[:2],8)):
            raise ValueError("training sequence shape")
        if not valid.any():
            raise ValueError("training example has no supervised action")
        resets = torch.as_tensor(sample.get("resets",np.zeros(values.shape[:2],bool)),
                                 device=device,dtype=torch.bool)
        if tuple(resets.shape) != tuple(values.shape[:2]):
            raise ValueError("track birth reset shape")
        state = torch.zeros(values.shape[1],network.hidden,device=device)
        logits = []
        for t in range(values.shape[0]):
            state = torch.where(resets[t,:,None],torch.zeros_like(state),state)
            score,state = network(values[t],known[t],state)
            logits.append(score)
        loss = value_loss(torch.stack(logits).reshape(-1,8),target.reshape(-1,8),valid.reshape(-1,8))
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(network.parameters(),1.)
        optimizer.step()
        history.append(float(loss.detach().cpu()))
    return history


# Official COCO sparse IDs, in the frozen 80-class detector index order.
COCO_IDS = (1,2,3,4,5,6,7,8,9,10,11,13,14,15,16,17,18,19,20,21,
            22,23,24,25,27,28,31,32,33,34,35,36,37,38,39,40,41,42,
            43,44,46,47,48,49,50,51,52,53,54,55,56,57,58,59,60,61,
            62,63,64,65,67,70,72,73,74,75,76,77,78,79,80,81,82,84,
            85,86,87,88,89,90)
COCO_TO_CLASS = {category:index for index,category in enumerate(COCO_IDS)}


def transformed_records(source, rgb, variant, *, count=90, fps=30, rgb_size=(160,96)):
    """Controlled rendered photos, not a recording or physical sensor-rate claim.

    The explicit 640x384 arm renders original source pixels at finer resolution.
    Both arms keep the original integer trajectory, labels and 80x48 analysis
    branch, isolating the RGB detail change. The analysis view is that common
    low-frequency rendering, not a claim of identical downsampling from each RGB
    raster. Enlarging a small source interpolates; it cannot invent source detail.
    """
    from PIL import Image
    from loop import Stamp, GrayFrame
    if variant not in (0,1) or count != 90 or fps != 30:
        raise ValueError("frozen transform plan")
    if (type(rgb_size) is not tuple or rgb_size not in ((160,96),(640,384))
            or any(type(n) is not int for n in rgb_size)):
        raise ValueError("explicit RGB resolution pair")
    image=source["image"]
    if rgb.shape != (image["height"],image["width"],3) or rgb.dtype!=np.uint8:
        raise ValueError("source image dimensions")
    photograph=Image.fromarray(rgb)
    width,height=160,96
    previous=None
    rows=[]
    for index in range(count):
        t=index/fps
        scale=.85 if variant==0 else .55+.4*index/(count-1)
        factor=min(width/image["width"],height/image["height"])*scale
        sw,sh=max(1,round(image["width"]*factor)),max(1,round(image["height"]*factor))
        left=round((width-sw)/2+.04*width*math.sin(2*math.pi*t/3))
        top=round((height-sh)/2+.03*height*math.sin(2*math.pi*t/3))
        canvas=Image.new("RGB",(width,height),(0,0,0))
        hidden=variant==1 and 40<=index<50
        if not hidden:
            canvas.paste(photograph.resize((sw,sh),Image.Resampling.BILINEAR),(left,top))
        pixels=np.array(canvas)
        if rgb_size==(640,384):
            # Scale the ORIGINAL integer placement, not independently rounded
            # high-resolution geometry, so annotation/trajectory coordinates agree.
            detail=Image.new("RGB",rgb_size,(0,0,0))
            if not hidden:
                detail.paste(photograph.resize((sw*4,sh*4),Image.Resampling.BILINEAR),
                             (left*4,top*4))
            pixels=np.array(detail)
        gray=np.array(canvas.convert("L").resize((80,48),Image.Resampling.BILINEAR))
        truth=[]
        if not hidden:
            for annotation in source["annotations"]:
                x,y,w,h=annotation["bbox"]
                x0=max(0.,left+x*sw/image["width"])
                y0=max(0.,top+y*sh/image["height"])
                x1=min(float(width),left+(x+w)*sw/image["width"])
                y1=min(float(height),top+(y+h)*sh/image["height"])
                if x1<=x0 or y1<=y0:
                    continue
                category=COCO_TO_CLASS[annotation["category_id"]]
                weight=2. if t>=.8 and category==0 else 1.
                truth.append(Truth((x0/width,y0/height,(x1-x0)/width,(y1-y0)/height),
                                   category,task_weight=weight))
        novelty=None if previous is None else float(np.abs(gray.astype(float)-previous).mean()/255)
        previous=gray.astype(float)
        # This declared task is the same for every photo: from .8s, attend to
        # any observed person. It does not copy an annotated active-target box.
        features={None:dict(novelty=novelty,urgency=float(.8<=t<1.3))}
        stamp=Stamp("research","photo-"+str(image["id"])+"-"+str(variant),"synthetic",
                    "transform-v1",index,t,"synthetic-seconds",*rgb_size)
        rows.append(FrameRecord(GrayFrame(stamp,gray),pixels,tuple(truth),features=features))
    return rows


class TaskInputs:
    """One explicit task; relevance comes from currently observed categories only."""
    def __init__(self,policy):
        self.policy=policy
    @property
    def last_stamp(self):
        return self.policy.last_stamp
    def begin_domain(self,stamp):
        self.policy.begin_domain(stamp)
    def step(self,views,stamp,relevance,features,budget,detail_busy=False):
        explicit={v.object_id:float(v.category is not None and v.category.value[0]==0)
                  for v in views} if stamp.t>=getattr(self,"task_at",.8) else {}
        current=dict(features.get(None,{}),load=budget.calls/max(1,budget.call_cap))
        features={None:current,**{v.object_id:dict(current) for v in views}}
        return self.policy.step(views,stamp,explicit,features,budget,detail_busy)


class NativeCache:
    """Measured native misses, exact replay hits; finite physical forward budget.

    The source clock is virtual only because these are rendered trajectories.
    Each new crop starts at its capture time and advances by measured wall time.
    This collector is not the live concurrency benchmark.
    """
    def __init__(self,processor,model,*,device,encoder_key,call_cap,receipt):
        self.capture_time=0.
        self.started=0.
        self.native=RTDetrConsumer(processor,model,device=device,encoder_key=encoder_key,
                                  now=lambda:self.capture_time+time.perf_counter()-self.started)
        self.cache=ExactReplay()
        self.call_cap=call_cap
        self.receipt=receipt

    @property
    def model_calls(self):
        return self.native.model_calls

    def __call__(self,view):
        key=local_view_key(view)
        if key in self.cache.table:
            return self.cache(view)
        if self.model_calls>=self.call_cap:
            raise RuntimeError("native collection budget exhausted; no automatic replay")
        self.capture_time,self.started=view.parent_stamp.t,time.perf_counter()
        result=self.native(view)
        self.cache.put(result)
        import json,hashlib
        from dataclasses import asdict
        record=dict(parent=asdict(view.parent_stamp),object_id=view.object_id,
                    crop=view.crop,resize=view.resize,encoder_key=view.encoder_key,
                    rgb_sha256=hashlib.sha256(view.rgb.tobytes()).hexdigest(),
                    detections=result.detections,available_at=result.available_at,
                    model_call=self.model_calls)
        self.receipt.write(json.dumps(record)+"\n")
        self.receipt.flush()
        return result


def collect_training_examples(rows,consumer,encoder_key):
    """Reference trajectory with a single predeclared intervention at 0.5 seconds."""
    from policy import FocusPolicy, action_grid
    class Recorder(FocusPolicy):
        def __init__(self):
            super().__init__(CausalValues(),arm="fixed")
            self.histories={}
            self.captured=None
            self.scene_reader=None
            self.pending_reader=None
        def step(self,views,stamp,relevance,features,budget,detail_busy=False):
            result=super().step(views,stamp,relevance,features,budget,detail_busy)
            self.histories={key:self.histories.get(key,[])+[(v.copy(),m.copy())]
                            for key,(v,m) in self.last_features.items()}
            if stamp.seq==15 and not detail_busy:
                self.captured=(copy.deepcopy(self.scene_reader()),copy.deepcopy(self.pending_reader()),
                               copy.deepcopy(self.histories),action_grid(views,stamp))
            return result
    recorder=Recorder()
    loop=AdaptiveLoop(TaskInputs(recorder),consumer,encoder_key,DetailBudget(6,6*640*640))
    recorder.scene_reader=lambda:loop.scene
    recorder.pending_reader=lambda:loop.pending
    reference=evaluate(loop,rows)
    if recorder.captured is None:
        return None,dict(reason="anchor_consumer_busy",reference=reference)
    scene,pending,histories,actions=recorder.captured
    suffix=rows[15:75] # .5 <= t < 2.5, H=2.
    kwargs=dict(initial_scene=scene,pending=pending,call_cap=4,pixel_cap=4*640*640,mu_period=.5)
    baseline=counterfactual_rollout(suffix,dict(kind="defer",delay=.5),consumer,encoder_key,**kwargs)
    results=[counterfactual_rollout(suffix,a,consumer,encoder_key,**kwargs) for a in actions]
    targets,valid=temporal_targets(baseline,results,horizon_end=2.5,cost_weight=.02)
    slots=list(histories)
    length=max(len(v) for v in histories.values())
    values=np.zeros((length,len(slots),len(FEATURES)),np.float32)
    known=np.zeros_like(values,dtype=bool)
    resets=np.zeros((length,len(slots)),bool)
    target=np.full((length,len(slots),8),np.nan,np.float32)
    mask=np.zeros_like(target,bool)
    for slot,key in enumerate(slots):
        history=histories[key]
        offset=length-len(history)
        resets[offset,slot]=True
        for t,(v,m) in enumerate(history,offset):
            values[t,slot],known[t,slot]=v,m
    for action,y,ok in zip(actions,targets,valid):
        slot=slots.index(action["slot"])
        target[-1,slot,action["head"]]=y
        mask[-1,slot,action["head"]]=ok
    # All arms must have the common fixed full-frame action's label.
    global_slot=slots.index(None)
    if not mask[-1,global_slot,6]:
        return None,dict(reason="common_action_unmeasured",reference=reference)
    example=dict(values=values,known=known,targets=target,valid=mask,resets=resets,
                 scene_slot=global_slot)
    return example,dict(reason="collected",reference=reference,actions=len(actions),
                        supervised=int(valid.sum()))


def mask_training_arm(example,arm):
    result={key:value.copy() if isinstance(value,np.ndarray) else value for key,value in example.items()}
    valid=result["valid"]
    scene=result["scene_slot"]
    if arm=="time":
        keep=np.zeros_like(valid)
        keep[:,scene]=valid[:,scene]
        result["valid"]=keep
    elif arm=="space":
        keep=np.zeros_like(valid)
        keep[:,:,2]=valid[:,:,2]
        keep[:,:,6]=valid[:,:,6]
        keep[:,scene,2]=False # global head2 means defer, not a spatial detail.
        result["valid"]=keep
    elif arm!="joint":
        raise ValueError("learning arm")
    return result


def run_photo_comparison(data_root,consumer,encoder_key,output_root,*,device="cuda"):
    """Finite paired comparison. Caller owns source/runtime pins, timeout and booking."""
    import hashlib,json
    from pathlib import Path
    from PIL import Image
    from dataclasses import asdict
    from policy import FocusPolicy
    data_root,output_root=Path(data_root),Path(output_root)
    output_root.mkdir(parents=True,exist_ok=False)
    proposal=json.loads((data_root/"source-proposal.json").read_text(encoding="utf-8"))
    downloads=json.loads((data_root/"download-s3-result.json").read_text(encoding="utf-8"))
    pins={item["image_id"]:item for item in downloads}
    sources={item["image"]["id"]:item for item in proposal["sources"]}
    groups=proposal["split"]
    if len(set(sum(groups.values(),[])))!=sum(map(len,groups.values())):
        raise ValueError("original image split overlap")
    if tuple(x["id"] for x in proposal["categories"])!=COCO_IDS:
        raise ValueError("COCO sparse category mapping")
    for image_id,item in sources.items():
        file=data_root/"images"/item["image"]["file_name"]
        if hashlib.sha256(file.read_bytes()).hexdigest()!=pins[image_id]["sha256"]:
            raise ValueError("source pixels changed")
    def trajectories(ids):
        for image_id in ids:
            item=sources[image_id]
            with Image.open(data_root/"images"/item["image"]["file_name"]) as im:
                rgb=np.array(im.convert("RGB"))
            for variant in (0,1):
                yield image_id,variant,transformed_records(item,rgb,variant)
    examples,collection=[],[]
    for image_id,variant,rows in trajectories(groups["train"]):
        example,receipt=collect_training_examples(rows,consumer,encoder_key)
        collection.append(dict(image_id=image_id,variant=variant,
            **{k:asdict(v) if isinstance(v,Evaluation) else v for k,v in receipt.items()}))
        if example is not None:examples.append(example)
    (output_root/"collection.json").write_text(json.dumps(collection,indent=2),encoding="utf-8")
    if not examples:raise RuntimeError("no common supervised anchors")
    np.savez_compressed(output_root/"training-targets.npz",**{
        str(i)+"_"+k:v for i,e in enumerate(examples) for k,v in e.items()})
    trained,training=[],[]
    for seed in (31,47,73):
        torch.manual_seed(seed)
        initial=CausalValues()
        for arm in ("time","space","joint"):
            network=copy.deepcopy(initial)
            batches=[mask_training_arm(e,arm) for e in examples]
            losses=train_sequences(network,batches,steps=120,learning_rate=.001,seed=seed,device=device)
            checkpoint=output_root/(arm+"-"+str(seed)+".pt")
            torch.save(network.cpu().state_dict(),checkpoint)
            training.append(dict(arm=arm,seed=seed,steps=120,losses=losses,
                checkpoint_sha256=hashlib.sha256(checkpoint.read_bytes()).hexdigest()))
            trained.append((arm,seed,network.to(device)))
    # All checkpoints and losses are fixed before any dev/test trajectory is evaluated.
    (output_root/"training.json").write_text(json.dumps(training,indent=2),encoding="utf-8")
    measurements=[]
    for split in ("dev","test"):
        for image_id,variant,rows in trajectories(groups[split]):
            trials=[("fixed",None,CausalValues().to(device)),*trained]
            for arm,seed,network in trials:
                loop=AdaptiveLoop(TaskInputs(FocusPolicy(network,arm=arm)),consumer,encoder_key,
                                  DetailBudget(6,6*640*640))
                result=evaluate(loop,rows)
                measurements.append(dict(split=split,image_id=image_id,variant=variant,
                    arm=arm,seed=seed,**asdict(result),
                    mean_error=integrated_error(result,3.)))
    (output_root/"evaluation.json").write_text(json.dumps(measurements,indent=2),encoding="utf-8")
    summary=[]
    for split in ("dev","test"):
        for arm in ("fixed","time","space","joint"):
            selected=[m for m in measurements if m["split"]==split and m["arm"]==arm]
            errors=[m["mean_error"] for m in selected if m["mean_error"] is not None]
            summary.append(dict(split=split,arm=arm,macro_error=float(np.mean(errors)) if errors else None,
                                trajectories=len(selected),complete=all(m["complete"] for m in selected),
                                actual_calls=[m["calls"] for m in selected]))
    (output_root/"summary.json").write_text(json.dumps(summary,indent=2),encoding="utf-8")
    return summary


def run_visual_schedule(rows,network,consumer,encoder_key,*,start,stop,
                        clock=time.perf_counter,sleep=time.sleep):
    """Real-time prerecorded RGB load, paired with the original speech probe.

    This does not activate a sensor. It drops obsolete scheduled frames, records
    actual delivery/lateness and executes uncached crop recognitions. A new
    rendered 3s episode gets the same six-call budget as offline evaluation.
    Actual physical occupancy is synchronous and retained until the call returns.
    """
    from dataclasses import replace
    from loop import GrayFrame
    from policy import FocusPolicy
    if len(rows)!=90 or stop<=start or stop-start>60.000001:
        raise ValueError("finite visual load schedule")
    phase,last_index,loop=-1,-1,None
    timings=[]
    total_calls,total_pixels,total_updates=0,0,0
    duration=stop-start
    expected=max(1,math.ceil(duration*30-1e-6))
    while True:
        now=clock()
        if now>=stop:
            break
        if now<start:
            sleep(min(.02,start-now))
            continue
        index=min(expected-1,int((now-start)*30+1e-9))
        if index<=last_index:
            sleep(max(1e-6,min(.01,start+(last_index+1)/30-now)))
            continue
        current_phase=index//90
        if current_phase!=phase:
            if loop is not None:
                total_calls+=loop.budget.calls
                total_pixels+=loop.budget.pixels
                total_updates+=loop.policy.policy.updates
            phase=current_phase
            policy=TaskInputs(FocusPolicy(network,arm="joint"))
            policy.task_at=start+phase*3+.8
            loop=AdaptiveLoop(policy,consumer,encoder_key,DetailBudget(6,6*640*640))
        record=rows[index%90]
        stamp=replace(record.frame.stamp,session="scheduled-visual-replay",
                      epoch="episode-"+str(phase),seq=index%90,t=now,clock="perf_counter")
        current=GrayFrame(stamp,record.frame.gray)
        old_gray=loop.scene.frame.gray if loop.scene.frame is not None else None
        novelty=None if old_gray is None else float(np.abs(current.gray.astype(float)-old_gray).mean()/255)
        local_t=now-(start+phase*3)
        features={None:dict(novelty=novelty,urgency=float(.8<=local_t<1.3))}
        before=loop.budget.calls
        result=loop.tick(current,record.rgb,features=features)
        completed=clock()
        timings.append(dict(index=index,capture=now,returned=completed,
            lateness=now-(start+index/30),processing=completed-now,
            called=loop.budget.calls>before,observed=sum(v.visibility=="observed" for v in result["objects"])))
        last_index=index
    if loop is not None:
        total_calls+=loop.budget.calls
        total_pixels+=loop.budget.pixels
        total_updates+=loop.policy.policy.updates
    return dict(expected_frames=expected,processed_frames=len(timings),
                dropped_frames=expected-len(timings),policy_updates=total_updates,
                detail_calls=total_calls,preprocess_pixels=total_pixels,timings=timings,
                sensor_active=False,cache_used=False,finished_at=clock())
