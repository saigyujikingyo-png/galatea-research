"""CPU synthetic mechanisms; no pretrained model, device or formal 12-fit run."""
import copy
from collections import Counter
from dataclasses import replace
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
import numpy as np
import torch
import coverage as cov
from experiment_belief import collect_example as old_collect
from loop import Stamp, GrayFrame, DetailResult, AdaptiveLoop, DetailBudget
from experiment import FrameRecord, Truth, Evaluation, TaskInputs, evaluate, MissingCrop
from policy import CausalValues
from belief_policy import BeliefValues, BeliefPolicy, FeedbackConsumer, CONTEXT_FEATURES

torch.set_num_threads(1)


def rows(session="fixture",objects=False):
    rng=np.random.default_rng(8)
    rgb=rng.integers(0,256,(32,32,3),dtype=np.uint8)
    result=[]
    for i in range(90):
        s=Stamp("body",session,"synthetic","epoch",i,i/30,"seconds",32,32)
        truth=(Truth((.25,.25,.25,.25),0),) if objects else ()
        result.append(FrameRecord(GrayFrame(s,rgb[:,:,0].copy()),rgb.copy(),truth,
                                  features={None:dict(urgency=float(.8<=i/30<1.3),novelty=0.)}))
    return result


class Consumer:
    def __init__(self,objects=False,latency=.02):
        self.calls=0;self.objects=objects;self.latency=latency
    def __call__(self,view):
        self.calls+=1
        detections=(((.25,.25,.25,.25),0,.9),) if self.objects else ()
        return DetailResult(view,detections,view.parent_stamp.t+self.latency)


def same_example(test,a,b):
    test.assertEqual(set(a),set(b))
    for k in a:
        if isinstance(a[k],np.ndarray):np.testing.assert_array_equal(a[k],b[k],err_msg=k)
        else:test.assertEqual(a[k],b[k],k)


def tiny_example(anchor):
    length=anchor+1
    e=dict(values=np.zeros((length,1,10),np.float32),known=np.ones((length,1,10),bool),
           targets=np.full((length,1,8),np.nan,np.float32),valid=np.zeros((length,1,8),bool),
           resets=np.zeros((length,1),bool),scene_slot=0,
           context_values=np.zeros((length,12),np.float32),context_known=np.ones((length,12),bool))
    e["targets"][-1,0,6]=.2;e["valid"][-1,0,6]=True;e["resets"][0]=True
    return e


def evaluation():
    return Evaluation(tuple(i/30 for i in range(90)),(0.,)*90,(0.,)*90,6,6*640*640,6*32*32,0,0.,True)


def dataset():
    return {s:[(i,v,rows(str(i)+"-"+str(v))) for i in ids for v in (0,1)]
            for s,ids in (("train",range(8)),("dev",range(8,10)),("test",range(10,12)))}


class CollectionTests(unittest.TestCase):
    def test_single15_fixed4_every_original_array_and_call_count_equal(self):
        for objects in (False,True):
            with self.subTest(objects=objects):
                records=rows(objects=objects);old_c=Consumer(objects);new_c=Consumer(objects)
                old,old_r=old_collect(records,old_c,"synthetic")
                new,new_r=cov.collect_example(records,new_c,"synthetic")
                same_example(self,old,new)
                self.assertEqual(old_c.calls,new_c.calls)
                self.assertEqual(old_r["actions"],new_r["actions"])
                self.assertEqual(old_r["supervised"],new_r["supervised"])
                self.assertEqual(new_r["prefix_frames"],16)

    def test_startup_pre_dispatch_budget_and_complete_future_support(self):
        records=rows();consumer=Consumer()
        cuts,_=cov.capture_prefixes(records,consumer,"synthetic")
        for anchor,calls in ((0,0),(15,1),(30,2)):
            example,receipt=cov.label_prefix(records,cuts[anchor],anchor,"remaining",consumer,"synthetic")
            self.assertEqual(receipt["budget_before"]["calls"],calls)
            self.assertEqual(receipt["budget_before"]["pixels"],calls*640*640)
            self.assertEqual(receipt["label_call_cap"],6-calls)
            self.assertEqual(example["values"].shape[0],anchor+1)
            self.assertFalse(example["valid"][:-1].any())
            self.assertEqual(receipt["label_end"]-receipt["label_start"],2.)
        e,_=cov.label_prefix(records,cuts[0],0,"remaining",consumer,"synthetic")
        self.assertFalse(e["context_known"][0,CONTEXT_FEATURES.index("last_full_source_age")])
        self.assertEqual(e["context_values"][0,CONTEXT_FEATURES.index("remaining_call_fraction")],1.)
        self.assertEqual(cuts[0]["budget"]["calls"],0)  # candidate work did not mutate cut

    def test_multi_has_activated_urgency_and_relevance_at30(self):
        records=rows(objects=True);consumer=Consumer(True)
        cuts,_=cov.capture_prefixes(records,consumer,"synthetic")
        early,_=cov.label_prefix(records,cuts[15],15,"fixed4",consumer,"synthetic")
        later,_=cov.label_prefix(records,cuts[30],30,"fixed4",consumer,"synthetic")
        self.assertEqual(float(early["values"][:,:,5].max()),0.)
        self.assertFalse(early["known"][:,:,6].any())
        self.assertEqual(float(later["values"][-1,:,5].max()),1.)
        self.assertTrue(later["known"][-1,:,6].any())
        self.assertEqual(float(later["values"][-1,:,6].max()),1.)

    def test_future_mutation_cannot_change_captured_prefix(self):
        original=rows(objects=True);changed=copy.deepcopy(original)
        for i in range(16,90):
            black=np.zeros_like(changed[i].rgb)
            changed[i]=replace(changed[i],rgb=black,frame=GrayFrame(changed[i].frame.stamp,black[:,:,0]),
                               truth=(),features={None:dict(urgency=9.,novelty=9.)})
        a,_=cov.capture_prefixes(original,Consumer(True),"synthetic",(15,))
        b,_=cov.capture_prefixes(changed,Consumer(True),"synthetic",(15,))
        self.assertEqual(a[15]["budget"],b[15]["budget"])
        for key in a[15]["histories"]:
            np.testing.assert_array_equal(a[15]["histories"][key],b[15]["histories"][key])
        np.testing.assert_array_equal(a[15]["contexts"],b[15]["contexts"])

    def test_busy_anchor_is_missing_and_horizon_is_not_silently_shortened(self):
        records=rows();consumer=Consumer(latency=1.1)
        cuts,_=cov.capture_prefixes(records,consumer,"synthetic")
        e,r=cov.label_prefix(records,cuts[15],15,"remaining",consumer,"synthetic")
        self.assertIsNone(e);self.assertEqual(r["reason"],"anchor_consumer_busy")
        with self.assertRaises(ValueError):cov.capture_prefixes(records,consumer,"synthetic",(31,))
        with self.assertRaises(ValueError):cov.capture_prefixes(records[:-1],consumer,"synthetic")

    def test_missing_action_target_stays_masked_not_negative(self):
        records=rows();consumer=Consumer();cuts,_=cov.capture_prefixes(records,consumer,"synthetic",(15,))
        def measured(suffix,action,*args,**kwargs):
            missing=action["kind"]=="full" and action["delay"]==1/30
            return Evaluation(tuple(r.frame.stamp.t for r in suffix),(0.,)*60,(0.,)*60,
                              1,640*640,32*32,0,0.,not missing)
        with patch.object(cov,"counterfactual_rollout",side_effect=measured):
            e,r=cov.label_prefix(records,cuts[15],15,"fixed4",consumer,"synthetic")
        self.assertFalse(e["valid"][-1,e["scene_slot"],4])
        self.assertTrue(np.isnan(e["targets"][-1,e["scene_slot"],4]))
        self.assertTrue(any(not x["valid"] and x["value"] is None for x in r["action_labels"]))


class TrainingTests(unittest.TestCase):
    def test_exact120_indices_preserve_original_row_exposure(self):
        single=cov.sample_schedule("single");multi=cov.sample_schedule("multi")
        self.assertEqual(len(single),120);self.assertEqual(len(multi),120)
        self.assertEqual([r for r,a in single],[r for r,a in multi])
        self.assertEqual(Counter(r for r,a in multi),Counter({i:8 if i<8 else 7 for i in range(16)}))
        self.assertEqual(Counter(a for r,a in multi),Counter({0:40,15:40,30:40}))
        self.assertEqual(set(Counter(multi).values()),{2,3})
        self.assertEqual(multi[16],(0,15));self.assertEqual(multi[48],(0,0))
        self.assertNotEqual(multi[:48],tuple((i//3,(0,15,30)[i%3]) for i in range(48)))

    def test_original_loss_gradient_on_startup_and_long_prefix(self):
        for anchor in (0,15,30):
            torch.manual_seed(31);net=BeliefValues(CausalValues(),mode="observed")
            loss=cov.sequence_loss(net,tiny_example(anchor))
            self.assertTrue(torch.isfinite(loss));loss.backward()
            self.assertGreater(sum(float(p.grad.abs().sum()) for p in net.parameters() if p.grad is not None),0.)
        self.assertEqual(sum(p.numel() for p in net.parameters()),7752)

    def test_train_uses_one_example_per_step_and_unchanged_adam_recipe(self):
        net=BeliefValues(CausalValues(),mode="observed")
        examples={(r,a):tiny_example(a) for r in range(16) for a in (0,15,30)}
        calls=[]
        def loss(network,example,device):
            calls.append(next(k for k,v in examples.items() if v is example))
            return (network.head.bias[0]-.1)**2
        with patch.object(cov,"sequence_loss",side_effect=loss):
            losses=cov.train_fixed(net,examples,"multi",seed=31)
        self.assertEqual(calls,list(cov.sample_schedule("multi")))
        self.assertEqual(len(losses),120)
        self.assertTrue(all(np.isfinite(losses)))


class TraceTests(unittest.TestCase):
    @staticmethod
    def biased(full_head=7,defer=False):
        network=BeliefValues(CausalValues(),mode="observed")
        with torch.no_grad():
            for p in network.parameters():p.zero_()
            network.head.bias[full_head]=9.
            if defer:network.head.bias[3]=10.
        return network

    def test_full_then_two_second_wait_is_not_defer(self):
        result,trace=cov.evaluate_traced(rows(),Consumer(),"synthetic",self.biased())
        self.assertEqual(result.calls,2)
        self.assertEqual(trace[0]["selected"]["kind"],"full")
        self.assertEqual(trace[0]["selected"]["delay"],2.)
        self.assertEqual(trace[0]["consumer_invocations"],1)
        self.assertEqual(trace[0]["budget_before"]["calls"],0)
        self.assertEqual(trace[1]["requested"],None)
        self.assertEqual(trace[1]["selected"],None)
        self.assertTrue(trace[1]["waiting_before"])
        self.assertEqual(trace[1]["consumer_invocations"],0)
        self.assertEqual(trace[60]["consumer_invocations"],1)

    def test_selected_defer_and_actual_consumer_calls_are_distinct(self):
        _,trace=cov.evaluate_traced(rows(),Consumer(),"synthetic",self.biased(6,True))
        self.assertEqual(trace[15]["selected"]["kind"],"defer")
        self.assertIsNone(trace[15]["requested"])
        self.assertEqual(trace[15]["consumer_invocations"],0)
        self.assertEqual(trace[15]["next_due_after"],2.5)
        self.assertEqual(trace[15]["budget_before"]["calls"],1)
        self.assertEqual(trace[15]["budget_after"]["calls"],1)

    def test_trace_preserves_original_quality_and_counts(self):
        net=self.biased(6);records=rows(objects=True)
        policy=BeliefPolicy(copy.deepcopy(net),arm="joint")
        original=AdaptiveLoop(TaskInputs(policy),FeedbackConsumer(Consumer(True),policy.feedback),
                              "synthetic",DetailBudget(6,6*640*640))
        a=evaluate(original,records);b,trace=cov.evaluate_traced(records,Consumer(True),"synthetic",net)
        for key in ("times","errors","unknown","calls","preprocess_pixels","crop_pixels","model_calls","complete"):
            self.assertEqual(getattr(a,key),getattr(b,key),key)
        self.assertEqual(len(trace),90)
        self.assertEqual(sum(x["consumer_invocations"] for x in trace),b.calls)
        self.assertEqual(sum(x["physical_model_calls"] for x in trace),0)
        json.dumps(trace,allow_nan=False)

    def test_failed_consumer_still_has_request_invocation_and_error(self):
        def missing(view):raise MissingCrop("synthetic unmeasured")
        result,trace=cov.evaluate_traced(rows(),missing,"synthetic",self.biased())
        self.assertFalse(result.complete)
        self.assertIsNotNone(trace[0]["requested"])
        self.assertEqual(trace[0]["consumer_invocations"],1)
        self.assertEqual(trace[0]["error"],"MissingCrop")


class DriverTests(unittest.TestCase):
    def fake_capture(self,*args,**kwargs):
        return {a:dict(reason="captured") for a in (0,15,30)},evaluation()
    def fake_label(self,records,cut,anchor,cap,*args,**kwargs):
        return tiny_example(anchor),dict(reason="collected",anchor=anchor,cap_mode=cap)

    def test_mock_fit_driver_freezes_all12_before_eval_and_keeps_indices(self):
        # No optimizer fits here: exercise serialization and driver ordering only.
        with tempfile.TemporaryDirectory() as tmp:
            out=Path(tmp)/"new"
            def inspected(*args,**kwargs):
                finals=json.loads((out/"frozen-finals.json").read_text())
                self.assertEqual(len(finals),12)
                self.assertTrue(all((out/f["path"]).is_file() for f in finals))
                return evaluation(),[]
            with patch.object(cov,"capture_prefixes",side_effect=self.fake_capture), \
                 patch.object(cov,"label_prefix",side_effect=self.fake_label), \
                 patch.object(cov,"train_fixed",return_value=[0.]*120) as train, \
                 patch.object(cov,"evaluate_traced",side_effect=inspected) as evaluate_mock:
                result=cov.run_factorial(dataset(),Consumer(),"synthetic",out)
            self.assertEqual(train.call_count,12);self.assertEqual(evaluate_mock.call_count,104)
            self.assertEqual(result["optimizer_updates"],1440)
            finals=json.loads((out/"frozen-finals.json").read_text())
            for seed in (31,47,73):
                pair=[f for f in finals if f["seed"]==seed]
                self.assertEqual(len({f["initial_tensors_sha256"] for f in pair}),1)
                self.assertEqual({(f["coverage"],f["cap_mode"]) for f in pair},set(cov.CELLS))
            for f in finals:
                self.assertEqual(len(f["training_work"]["index_table"]),120)
                expected=1920 if f["coverage"]=="single" else 40*(1+16+31)
                self.assertEqual(f["training_work"]["prefix_frames"],expected)

    def test_missing_prescribed_example_stops_before_fit_no_row_compression(self):
        def missing(records,cut,anchor,cap,*args,**kwargs):
            if anchor==30:return None,dict(reason="anchor_consumer_busy")
            return self.fake_label(records,cut,anchor,cap)
        with tempfile.TemporaryDirectory() as tmp:
            out=Path(tmp)/"new"
            with patch.object(cov,"capture_prefixes",side_effect=self.fake_capture), \
                 patch.object(cov,"label_prefix",side_effect=missing), \
                 patch.object(cov,"train_fixed") as fit:
                with self.assertRaisesRegex(ValueError,"incomplete"):
                    cov.run_factorial(dataset(),Consumer(),"synthetic",out)
            fit.assert_not_called()
            self.assertEqual(len(json.loads((out/"collection.json").read_text())),16)
            self.assertTrue((out/"incomplete-cohort.json").is_file())


if __name__=="__main__":unittest.main()
