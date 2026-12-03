"""Inactive 2x2 research contrast. The caller supplies the original bounded consumer."""
from __future__ import annotations
import copy
from dataclasses import asdict
import hashlib
import json
import math
from pathlib import Path
import sys

BELIEF = Path(__file__).resolve().parents[1] / "adaptive-visual-belief"
if str(BELIEF) not in sys.path:
    sys.path.insert(0, str(BELIEF))
import numpy as np
import torch
from belief_policy import BeliefValues, BeliefPolicy, FeedbackConsumer, CONTEXT_FEATURES
from experiment_belief import (sequence_loss, tensor_sha256, source_pins as belief_pins,
                              load_dataset, exact_replay)
from loop import AdaptiveLoop, DetailBudget
from policy import CausalValues, FocusPolicy, FEATURES, action_grid
from experiment import (TaskInputs, Evaluation, evaluate, counterfactual_rollout,
                        temporal_targets, integrated_error)

ANCHORS = {"single": (15,), "multi": (0, 15, 30)}
CAP_MODES = ("fixed4", "remaining")
CELLS = tuple((a, c) for a in ANCHORS for c in CAP_MODES)
PROFILE = "observed-anchor-budget-2x2-v1"
PLAN = dict(profile=PROFILE, anchors={k:list(v) for k,v in ANCHORS.items()},
            cap_modes=list(CAP_MODES), seeds=[31,47,73], steps=120,
            optimizer="Adam", learning_rate=.001, gradient_clip=1.,
            horizon_seconds=2., successor_period=.5, cost_weight=.02,
            rollout_calls=6, pixels_per_call=640*640, rgb_size=[160,96],
            row_rule="step % 16", anchor_rule="single:15; multi:[0,15,30][step % 3]",
            benchmark="previously-opened-fixed-benchmark-diagnostic")


def source_pins():
    return {**belief_pins(), "adaptive-visual-coverage/coverage.py":
            hashlib.sha256(Path(__file__).read_bytes()).hexdigest()}


def budget_state(budget):
    return dict(calls=budget.calls, call_cap=budget.call_cap, pixels=budget.pixels,
                pixel_cap=budget.pixel_cap, model_calls=budget.model_calls)


def validate_rows(rows):
    if (len(rows)!=90 or any(r.frame.stamp.seq!=i or abs(r.frame.stamp.t-i/30)>1e-12
                            for i,r in enumerate(rows))):
        raise ValueError("original 90 frames at 30Hz required; do not shorten H")


def capture_prefixes(rows, consumer, encoder_key, anchors=(0,15,30)):
    """Capture fixed-policy cuts before that capture's consumer dispatch."""
    validate_rows(rows)
    if not anchors or len(set(anchors))!=len(anchors) or any(a not in (0,15,30) for a in anchors):
        raise ValueError("frozen anchors with a complete two-second future")
    class Recorder(BeliefPolicy):
        def __init__(self):
            super().__init__(BeliefValues(), arm="fixed")
            self.histories, self.contexts, self.cuts = {}, [], {}
        def step(self, views, stamp, relevance, features, budget, detail_busy=False):
            before = budget_state(budget)
            requested = super().step(views,stamp,relevance,features,budget,detail_busy)
            self.histories = {k:self.histories.get(k,[])+[(v.copy(),m.copy())]
                              for k,(v,m) in self.last_features.items()}
            self.contexts.append(tuple(x.copy() for x in self.last_context))
            if stamp.seq in anchors:
                if detail_busy:
                    self.cuts[stamp.seq] = dict(reason="anchor_consumer_busy",budget=before)
                else:
                    self.cuts[stamp.seq] = dict(reason="captured",budget=before,
                        scene=copy.deepcopy(loop.scene),pending=copy.deepcopy(loop.pending),
                        histories=copy.deepcopy(self.histories),contexts=copy.deepcopy(self.contexts),
                        actions=copy.deepcopy(action_grid(views,stamp)))
            return requested
    recorder = Recorder()
    loop = AdaptiveLoop(TaskInputs(recorder),FeedbackConsumer(consumer,recorder.feedback),
                        encoder_key,DetailBudget(6,6*640*640))
    reference = evaluate(loop,rows)
    return recorder.cuts, reference


def label_prefix(rows, cut, anchor, cap_mode, consumer, encoder_key):
    validate_rows(rows)
    if anchor not in (0,15,30) or cap_mode not in CAP_MODES:
        raise ValueError("frozen anchor/cap cell")
    if cut["reason"]!="captured":
        return None,dict(reason=cut["reason"],anchor=anchor,cap_mode=cap_mode,
                         budget_before=cut["budget"])
    remaining = 6-cut["budget"]["calls"]
    if (cut["budget"]["call_cap"]!=6 or not 0<=remaining<=6
            or cut["budget"]["pixels"]!=cut["budget"]["calls"]*640*640):
        raise ValueError("original pre-dispatch budget")
    cap = 4 if cap_mode=="fixed4" else remaining
    kwargs = dict(initial_scene=cut["scene"],pending=cut["pending"],call_cap=cap,
                  pixel_cap=cap*640*640,mu_period=.5)
    suffix = rows[anchor:anchor+60]
    assert len(suffix)==60
    baseline = counterfactual_rollout(suffix,dict(kind="defer",delay=.5),consumer,encoder_key,**kwargs)
    actions = cut["actions"]
    candidates = [counterfactual_rollout(suffix,a,consumer,encoder_key,**kwargs) for a in actions]
    targets,valid = temporal_targets(baseline,candidates,horizon_end=anchor/30+2.,cost_weight=.02)
    histories,contexts = cut["histories"],cut["contexts"]
    slots = list(histories)
    length = max(len(v) for v in histories.values())
    if length!=anchor+1 or len(contexts)!=length:
        raise ValueError("causal complete prefix")
    values = np.zeros((length,len(slots),len(FEATURES)),np.float32)
    known = np.zeros_like(values,bool)
    resets = np.zeros((length,len(slots)),bool)
    y = np.full((length,len(slots),8),np.nan,np.float32)
    mask = np.zeros_like(y,bool)
    for s,key in enumerate(slots):
        history=histories[key];offset=length-len(history);resets[offset,s]=True
        for t,(v,m) in enumerate(history,offset):values[t,s],known[t,s]=v,m
    for action,value,ok in zip(actions,targets,valid):
        s=slots.index(action["slot"])
        y[-1,s,action["head"]],mask[-1,s,action["head"]]=value,ok
    receipt=dict(reason="collected",anchor=anchor,cap_mode=cap_mode,budget_before=cut["budget"],
        label_call_cap=cap,prefix_frames=length,recurrent_slot_ticks=int(length*len(slots)),
        actions=len(actions),supervised=int(valid.sum()),label_start=anchor/30,label_end=anchor/30+2.,
        counterfactual_calls=baseline.calls+sum(x.calls for x in candidates),
        counterfactual_pixels=baseline.preprocess_pixels+sum(x.preprocess_pixels for x in candidates),
        action_labels=[dict(action=a,valid=bool(ok),value=float(v) if ok else None)
                       for a,v,ok in zip(actions,targets,valid)])
    scene_slot=slots.index(None)
    if not mask[-1,scene_slot,6]:
        receipt["reason"]="common_action_unmeasured"
        return None,receipt
    return dict(values=values,known=known,targets=y,valid=mask,resets=resets,scene_slot=scene_slot,
        context_values=np.stack([x[0] for x in contexts]),context_known=np.stack([x[1] for x in contexts])),receipt


def collect_example(rows,consumer,encoder_key,*,anchor=15,cap_mode="fixed4"):
    cuts,reference=capture_prefixes(rows,consumer,encoder_key,(anchor,))
    example,receipt=label_prefix(rows,cuts[anchor],anchor,cap_mode,consumer,encoder_key)
    return example,dict(receipt,reference=reference)


def sample_schedule(coverage):
    if coverage not in ANCHORS:raise ValueError("coverage cell")
    anchors=ANCHORS[coverage]
    return tuple((step%16,anchors[step%len(anchors)]) for step in range(120))


def train_fixed(network,examples,coverage,*,seed,device="cpu"):
    if seed not in PLAN["seeds"]:raise ValueError("fixed seeds")
    schedule=sample_schedule(coverage)
    if any(key not in examples for key in schedule):raise ValueError("incomplete prescribed cohort")
    torch.manual_seed(seed);network.to(device)
    optimizer=torch.optim.Adam(network.parameters(),lr=.001)
    losses=[]
    for key in schedule:
        loss=sequence_loss(network,examples[key],device)
        optimizer.zero_grad(set_to_none=True);loss.backward()
        torch.nn.utils.clip_grad_norm_(network.parameters(),1.)
        optimizer.step();losses.append(float(loss.detach().cpu()))
    return losses


def _finite(value):
    return float(value) if math.isfinite(value) else None


class MeterConsumer:
    """Count actual calls to the existing consumer, including exact-cache hits."""
    def __init__(self,consumer):
        self.consumer=consumer;self.invocations=0;self.result_model_calls=0
    @property
    def model_calls(self):
        return getattr(self.consumer,"model_calls",self.result_model_calls)
    def __call__(self,view):
        self.invocations+=1
        result=self.consumer(view)
        if not hasattr(self.consumer,"model_calls"):self.result_model_calls+=result.model_calls
        return result


class _TraceMixin:
    def step(self,views,stamp,relevance,features,budget,detail_busy=False):
        before=budget_state(budget);due=self.next_due
        request=super().step(views,stamp,relevance,features,budget,detail_busy)
        context=getattr(self,"last_context",None)
        self.trace.append(dict(stamp=asdict(stamp),budget_before=before,detail_busy=bool(detail_busy),
            next_due_before=_finite(due),waiting_before=bool(stamp.t+1e-9<due),
            requested=copy.deepcopy(request),selected=copy.deepcopy(self.last_action),
            next_due_after=_finite(self.next_due),
            scores=[dict(slot=k,values=v.tolist()) for k,v in self.last_scores.items()],
            context=None if context is None else dict(values=context[0].tolist(),known=context[1].tolist())))
        return request


class _TraceBelief(_TraceMixin,BeliefPolicy):pass
class _TraceFixed(_TraceMixin,FocusPolicy):pass


class _TraceLoop(AdaptiveLoop):
    def __init__(self,policy,consumer,encoder_key,budget,meter):
        super().__init__(TaskInputs(policy),consumer,encoder_key,budget)
        self.recording_policy,self.meter=policy,meter
    def tick(self,*args,**kwargs):
        trace=self.recording_policy.trace;count=len(trace)
        calls,physical=self.meter.invocations,self.meter.model_calls
        try:
            return super().tick(*args,**kwargs)
        finally:
            if len(trace)>count:
                trace[-1].update(budget_after=budget_state(self.budget),
                    consumer_invocations=self.meter.invocations-calls,
                    physical_model_calls=self.meter.model_calls-physical,
                    detail_executed=bool(self.last_result.get("detail_executed",False)),
                    pending_after=self.pending is not None,error=self.last_result.get("error"))


def evaluate_traced(rows,consumer,encoder_key,network=None):
    policy=(_TraceFixed(CausalValues(),arm="fixed") if network is None
            else _TraceBelief(network,arm="joint"))
    policy.trace=[]
    meter=consumer if isinstance(consumer,MeterConsumer) else MeterConsumer(consumer)
    wrapped=meter if network is None else FeedbackConsumer(meter,policy.feedback)
    loop=_TraceLoop(policy,wrapped,encoder_key,DetailBudget(6,6*640*640),meter)
    result=evaluate(loop,rows)
    return result,policy.trace


def _write(path,value):
    Path(path).write_text(json.dumps(value,ensure_ascii=False,indent=2,allow_nan=False)+"\n",encoding="utf-8")


def validate_dataset(dataset):
    if set(dataset)!={"train","dev","test"}:raise ValueError("three original splits")
    groups=[]
    for split,count in (("train",8),("dev",2),("test",2)):
        ids=[(image,variant) for image,variant,_ in dataset[split]];images={i for i,v in ids}
        if len(images)!=count or len(ids)!=count*2 or set(ids)!={(i,v) for i in images for v in (0,1)}:
            raise ValueError("original image/variant cohort")
        for _,_,rows in dataset[split]:validate_rows(rows)
        groups.append(images)
    if any(groups[i]&groups[j] for i in range(3) for j in range(i+1,3)):
        raise ValueError("image group leakage")



def _training_work(examples,coverage):
    schedule=sample_schedule(coverage)
    return dict(updates=120,
        index_table=[dict(step=i,row=r,anchor=a) for i,(r,a) in enumerate(schedule)],
        prefix_frames=sum(examples[k]["values"].shape[0] for k in schedule),
        recurrent_slot_ticks=sum(int(np.prod(examples[k]["values"].shape[:2])) for k in schedule),
        supervised_label_uses=sum(int(examples[k]["valid"].sum()) for k in schedule))


def run_factorial(dataset,consumer,encoder_key,output_root,*,device="cpu",assets=None):
    """Twelve fits, all frozen before dev/test. No detector/device ownership here."""
    validate_dataset(dataset)
    out=Path(output_root);out.mkdir(parents=True,exist_ok=False)
    pins=source_pins()
    plan=dict(PLAN,source_pins=pins,assets=assets or {},encoder_key=encoder_key,
              context_features=list(CONTEXT_FEATURES),train_rows=[dict(row=i,image_id=image,variant=v)
                  for i,(image,v,_) in enumerate(dataset["train"])],
              schedules={k:[dict(step=i,row=r,anchor=a) for i,(r,a) in enumerate(sample_schedule(k))]
                         for k in ANCHORS})
    _write(out/"plan.json",plan)
    meter=consumer if isinstance(consumer,MeterConsumer) else MeterConsumer(consumer)
    start_calls,start_physical=meter.invocations,meter.model_calls
    examples={c:{} for c in CAP_MODES};collection=[];missing=[]
    for row,(image,variant,records) in enumerate(dataset["train"]):
        before=meter.invocations,meter.model_calls
        cuts,reference=capture_prefixes(records,meter,encoder_key)
        row_receipt=dict(row=row,image_id=image,variant=variant,reference=asdict(reference),labels=[])
        for cap in CAP_MODES:
            for anchor in ANCHORS["multi"]:
                example,receipt=label_prefix(records,cuts[anchor],anchor,cap,meter,encoder_key)
                row_receipt["labels"].append(receipt)
                if example is None:missing.append(dict(row=row,anchor=anchor,cap_mode=cap,reason=receipt["reason"]))
                else:examples[cap][row,anchor]=example
        row_receipt.update(consumer_invocations=meter.invocations-before[0],
                           physical_model_calls=meter.model_calls-before[1])
        collection.append(row_receipt);_write(out/"collection.json",collection)
    if missing:
        _write(out/"incomplete-cohort.json",dict(status="INCOMPLETE_TRAINING_COHORT",missing=missing))
        raise ValueError("prescribed anchors incomplete; no fits or substituted rows")
    target_hashes={}
    for cap in CAP_MODES:
        file=out/("training-targets-"+cap+".npz")
        np.savez_compressed(file,**{f"{r}_{a}_{k}":v for (r,a),example in examples[cap].items()
                                   for k,v in example.items()})
        target_hashes[cap]=hashlib.sha256(file.read_bytes()).hexdigest()
    collection_counts=dict(consumer_invocations=meter.invocations-start_calls,
                           physical_model_calls=meter.model_calls-start_physical)
    finals=[]
    for seed in PLAN["seeds"]:
        torch.manual_seed(seed);initial=BeliefValues(CausalValues(),mode="observed")
        initial_hash=tensor_sha256(initial)
        for coverage,cap in CELLS:
            network=copy.deepcopy(initial)
            losses=train_fixed(network,examples[cap],coverage,seed=seed,device=device)
            if len(losses)!=120 or not all(math.isfinite(x) for x in losses):
                raise ValueError("actual finite 120-update fit required")
            metadata=dict(profile=PROFILE,coverage=coverage,cap_mode=cap,mode="observed",arm="joint",
                seed=seed,plan=plan,initial_tensors_sha256=initial_hash,
                training_targets_sha256=target_hashes[cap],parameter_count=sum(p.numel() for p in network.parameters()),
                training_work=_training_work(examples[cap],coverage),losses=losses)
            if metadata["parameter_count"]!=7752:raise ValueError("original observed architecture")
            file=out/(coverage+"-"+cap+"-"+str(seed)+".pt")
            torch.save(dict(**metadata,state_dict=network.cpu().state_dict()),file)
            finals.append(dict(**metadata,path=file.name,sha256=hashlib.sha256(file.read_bytes()).hexdigest()))
    if len(finals)!=12:raise ValueError("twelve frozen fits")
    _write(out/"frozen-finals.json",finals)
    measurements=[]
    trace_path=out/"decision-traces.jsonl"
    with trace_path.open("x",encoding="utf-8") as trace_file:
        for split in ("dev","test"):
            for image,variant,records in dataset[split]:
                for fit in [None,*finals]:
                    if fit is None:
                        network=None;identity=dict(coverage="fixed",cap_mode=None,seed=None)
                    else:
                        file=out/fit["path"]
                        if hashlib.sha256(file.read_bytes()).hexdigest()!=fit["sha256"]:
                            raise ValueError("frozen checkpoint changed")
                        saved=torch.load(file,map_location=device,weights_only=True)
                        if any(saved[k]!=fit[k] for k in ("profile","coverage","cap_mode","seed","plan",
                                "initial_tensors_sha256","training_targets_sha256","training_work")):
                            raise ValueError("checkpoint provenance")
                        network=BeliefValues(mode="observed").to(device)
                        network.load_state_dict(saved["state_dict"],strict=True)
                        identity={k:fit[k] for k in ("coverage","cap_mode","seed")}
                    result,trace=evaluate_traced(records,meter,encoder_key,network)
                    trial=dict(split=split,image_id=image,variant=variant,**identity)
                    for tick in trace:trace_file.write(json.dumps(dict(trial=trial,**tick),allow_nan=False)+"\n")
                    trace_file.flush()
                    measurements.append(dict(**trial,**asdict(result),mean_error=integrated_error(result,3.)))
    _write(out/"evaluation.json",measurements)
    rows=[]
    for split in ("dev","test"):
        for coverage,cap,seed in [("fixed",None,None),*((f["coverage"],f["cap_mode"],f["seed"]) for f in finals)]:
            cohort=[r for r in measurements if r["split"]==split and r["coverage"]==coverage
                    and r["cap_mode"]==cap and r["seed"]==seed]
            complete=len(cohort)==4 and all(r["complete"] and r["mean_error"] is not None
                                           and all(x is not None for x in r["unknown"]) for r in cohort)
            rows.append(dict(split=split,coverage=coverage,cap_mode=cap,seed=seed,trajectories=len(cohort),
                complete=complete,macro_error=float(np.mean([r["mean_error"] for r in cohort])) if complete else None,
                macro_unknown=float(np.mean([np.mean(r["unknown"]) for r in cohort])) if complete else None,
                actual_calls=[r["calls"] for r in cohort],preprocess_pixels=[r["preprocess_pixels"] for r in cohort]))
    if source_pins()!=pins:raise ValueError("research source changed")
    summary=dict(status="DIAGNOSTIC_ONLY",rows=rows,fits=len(finals),optimizer_updates=1440,
        evaluation_trajectories=len(measurements),collection_work=collection_counts,
        consumer_invocations=meter.invocations-start_calls,physical_model_calls=meter.model_calls-start_physical,
        source_unchanged=True,no_new_holdout=True,no_quality_acceptance_or_activation=True,
        compute_note="Equal optimizer updates are not equal prefix FLOPs, labels or native calls.")
    _write(out/"summary.json",summary)
    return summary
