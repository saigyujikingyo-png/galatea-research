"""CPU mechanisms/gradients only; no detector, files from users, device or fit."""
import copy
from dataclasses import asdict, replace
import hashlib
import json
from pathlib import Path
import tempfile
import unittest
import numpy as np
import torch
from belief_policy import (Arrival, ObservationFeedback, FeedbackConsumer, BeliefValues,
    BeliefPolicy, CONTEXT_FEATURES, global_context)
from loop import (Stamp, GrayFrame, Evidence, ObjectView, DetailResult, DetailBudget,
                  AdaptiveLoop, make_local_view)
from policy import CausalValues, FEATURES, observed_features
from experiment import (FrameRecord, MissingCrop, collect_training_examples, integrated_error)
from experiment_belief import collect_example, sequence_loss, tensor_sha256, exact_replay

torch.set_num_threads(1)


def stamp(seq=0, t=0., **changes):
    return replace(Stamp("body","session","synthetic","epoch",seq,t,"seconds",32,32),**changes)


def frame(seq=0, t=0., **changes):
    s = stamp(seq,t,**changes)
    rgb = np.zeros((32,32,3),np.uint8)
    return GrayFrame(s,rgb[:,:,0].copy()),rgb


def view(s, observed=True, category_time=None, score=.8, category=3):
    previous = s if observed else replace(s,seq=max(0,s.seq-1),t=max(0.,s.t-.1))
    cs = previous if category_time is None else replace(previous,t=category_time)
    return ObjectView("track", "observed" if observed else "unknown",
        Evidence((.25,.25,.25,.25),previous,"measured"),
        Evidence((category,score),cs,"detector"))


def fields(values, known):
    return {name:float(values[i]) if known[i] else None for i,name in enumerate(CONTEXT_FEATURES)}


def context(views, s, feedback=None, budget=None, **kwargs):
    return global_context(views,s,feedback or ObservationFeedback(),budget or DetailBudget(6,6*640*640),
                          detail_busy=kwargs.get("busy",False),previous_stamp=kwargs.get("previous"))


class EmptyConsumer:
    def __init__(self, latency=0.):
        self.latency,self.calls = latency,0
    def __call__(self, v):
        self.calls += 1
        return DetailResult(v,(),v.parent_stamp.t+self.latency)


class ObservationTests(unittest.TestCase):
    def test_old_global_alias_new_observed_vs_lost_distinction_without_class_id(self):
        s = stamp(3,.3)
        healthy,lost = view(s),view(s,False,category_time=.05)
        old1 = observed_features(None,s,{},dict(load=1/6))
        old2 = observed_features(None,s,{},dict(load=1/6))
        np.testing.assert_array_equal(old1,old2)
        a,am = context((healthy,),s)
        b,bm = context((lost,),s)
        self.assertEqual(fields(a,am)["observed_fraction"],1.)
        self.assertEqual(fields(b,bm)["unknown_fraction"],1.)
        self.assertFalse(np.array_equal(a,b))
        changed_id = replace(healthy,category=replace(healthy.category,value=(79,.8)))
        np.testing.assert_array_equal(a,context((changed_id,),s)[0])
        self.assertEqual(fields(a,am)["dt"],None)
        self.assertAlmostEqual(fields(a,am)["min_category_score"],.8)

    def test_available_at_never_refreshes_capture_age_or_leaks_future(self):
        f,rgb = frame()
        feedback = ObservationFeedback()
        feedback.advance(f.stamp)
        wrapped = FeedbackConsumer(EmptyConsumer(.2),feedback)
        wrapped(make_local_view(rgb,f.stamp,(0,0,1,1),encoder_key="synthetic-v1"))
        feedback.advance(stamp(1,.1))
        before = fields(*context((),stamp(1,.1),feedback,busy=True,previous=f.stamp))
        self.assertIsNone(before["last_full_detection_count"])
        self.assertEqual(before["detail_pending"],1.)
        feedback.advance(stamp(2,.3))
        after = fields(*context((),stamp(2,.3),feedback,previous=stamp(1,.1)))
        self.assertAlmostEqual(after["last_full_source_age"],.3)
        self.assertAlmostEqual(after["last_full_arrival_age"],.1)
        self.assertEqual(after["last_full_detection_count"],0.)
        self.assertAlmostEqual(after["dt"],.2)

    def test_empty_tracks_do_not_mean_absence_and_history_survives_local_result(self):
        feedback = ObservationFeedback()
        self.assertIsNone(fields(*context((),stamp(),feedback))["last_full_detection_count"])
        f,rgb = frame()
        feedback.advance(f.stamp)
        feedback.register(DetailResult(make_local_view(rgb,f.stamp,(0,0,1,1),encoder_key="x"),(),0.))
        feedback.advance(stamp(1,.1))
        first = feedback.last_full
        feedback.register(DetailResult(make_local_view(rgb,stamp(1,.1),(.1,.1,.3,.3),encoder_key="x"),(),.1))
        feedback.advance(stamp(2,.2))
        self.assertEqual(feedback.last_full,first)
        values = fields(*context((),stamp(2,.2),feedback))
        self.assertEqual(values["track_count"],0.)
        self.assertIsNone(values["observed_fraction"])
        self.assertIsNone(values["unknown_fraction"])
        self.assertEqual(values["last_full_detection_count"],0.)
        feedback.advance(stamp(90,3.))
        self.assertEqual(feedback.last_full,first)
        self.assertEqual(fields(*context((),stamp(90,3.),feedback))["last_full_source_age"],3.)

    def test_original_duplicate_once_and_explicit_domain_preserve_budget(self):
        consumer = EmptyConsumer()
        policy = BeliefPolicy(BeliefValues(),arm="fixed")
        budget = DetailBudget(6,6*640*640)
        loop = AdaptiveLoop(policy,FeedbackConsumer(consumer,policy.feedback),"x",budget)
        f,rgb = frame()
        result = loop.tick(f,rgb)
        state = policy.states[None].clone()
        self.assertIs(loop.tick(f,rgb),result)
        self.assertEqual((consumer.calls,budget.calls,policy.updates),(1,1,1))
        torch.testing.assert_close(state,policy.states[None],rtol=0,atol=0)
        next_frame,_ = frame(1,.1)
        loop.tick(next_frame,rgb)
        self.assertIsNotNone(policy.feedback.last_full)
        new = stamp(0,.2,epoch="new")
        with self.assertRaises(ValueError):
            loop.tick(GrayFrame(new,f.gray),rgb)
        self.assertIsNotNone(policy.feedback.last_full)
        loop.begin_domain(new)
        self.assertEqual(budget.calls,1)
        self.assertIsNone(policy.feedback.last_full)
        self.assertEqual(policy.states,{})
        loop.tick(GrayFrame(new,f.gray),rgb)
        self.assertEqual(budget.calls,2)
        self.assertIsNone(fields(*policy.last_context)["dt"])
        with self.assertRaises(ValueError):
            policy.feedback.register(DetailResult(make_local_view(rgb,f.stamp,(0,0,1,1),encoder_key="x"),(),0.))
        self.assertEqual(policy.feedback.current,new)

    def test_future_evidence_and_regression_fail_before_context_commit(self):
        policy = BeliefPolicy(BeliefValues(),arm="fixed")
        budget = DetailBudget(0,0)
        policy.step((),stamp(),{},{},budget)
        before = policy.feedback.current
        invalid = view(stamp(2,.2))
        with self.assertRaises(ValueError):
            policy.step((invalid,),stamp(1,.1),{},{},budget)
        self.assertEqual(policy.feedback.current,before)
        self.assertEqual(policy.updates,1)
        policy.step((),stamp(1,.1),{},{},budget)
        self.assertAlmostEqual(fields(*policy.last_context)["dt"],.1)
        with self.assertRaises(ValueError):
            policy.step((),stamp(0,.05),{},{},budget)
        self.assertEqual(policy.feedback.current,stamp(1,.1))

    def test_missing_real_crop_is_not_feedback_or_retry(self):
        calls = []
        def missing(v):
            calls.append(v)
            raise MissingCrop("not measured")
        policy = BeliefPolicy(BeliefValues(),arm="fixed")
        budget = DetailBudget(6,6*640*640)
        loop = AdaptiveLoop(policy,FeedbackConsumer(missing,policy.feedback),"x",budget)
        f,rgb = frame()
        with self.assertRaises(MissingCrop):
            loop.tick(f,rgb)
        self.assertIsNone(policy.feedback.pending)
        self.assertIsNone(policy.feedback.last_full)
        loop.tick(f,rgb)
        self.assertEqual((len(calls),budget.calls),(1,1))

    def test_invalid_result_not_registered_and_physical_counter_preserved(self):
        class Invalid:
            model_calls = 0
            def __call__(self,v):
                self.model_calls += 1
                return DetailResult(v,(),v.parent_stamp.t,consumer_kind="invented",model_calls=1)
        policy = BeliefPolicy(BeliefValues(),arm="fixed")
        budget = DetailBudget(6,6*640*640)
        loop = AdaptiveLoop(policy,FeedbackConsumer(Invalid(),policy.feedback),"x",budget)
        f,rgb = frame()
        with self.assertRaises(ValueError):
            loop.tick(f,rgb)
        self.assertEqual((budget.calls,budget.model_calls),(1,1))
        self.assertIsNone(policy.feedback.pending)


class NetworkTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(31)
        self.base = CausalValues()
        self.observed = BeliefValues(self.base,mode="observed")
        self.masked = copy.deepcopy(self.observed)
        self.masked.mode = "masked"
        self.x = torch.randn(1,len(FEATURES))
        self.m = torch.ones_like(self.x,dtype=torch.bool)
        self.h = torch.randn(1,32)
        self.c = torch.arange(len(CONTEXT_FEATURES),dtype=torch.float32)[None,:]/12
        self.cm = torch.ones_like(self.c,dtype=torch.bool)

    def test_matched_shape_initial_tensors_and_original_initial_path(self):
        self.assertEqual(tensor_sha256(self.observed),tensor_sha256(self.masked))
        self.assertEqual(sum(p.numel() for p in self.observed.parameters()),7752)
        original,hidden = self.base(self.x,self.m,self.h)
        for net in (self.observed,self.masked):
            output,state = net(self.x,self.m,self.h,self.c,self.cm)
            torch.testing.assert_close(output,original,rtol=1e-5,atol=1e-6)
            torch.testing.assert_close(state,hidden,rtol=1e-5,atol=1e-6)

    def test_observed_context_has_gradient_masked_does_not(self):
        f,c = len(FEATURES),len(CONTEXT_FEATURES)
        for net in (self.observed,self.masked):
            score,_ = net(self.x,self.m,self.h,self.c,self.cm)
            score.square().sum().backward()
            grad = net.cell.weight_ih.grad[:,f:f+c]
            self.assertTrue(torch.isfinite(grad).all())
            if net.mode == "observed":
                self.assertGreater(float(grad.abs().sum()),0.)
            else:
                self.assertEqual(float(grad.abs().sum()),0.)

    def test_actual_global_state_can_change_scores_without_truth_or_slot(self):
        s = stamp(3,.3)
        a,am = context((view(s),),s)
        b,bm = context((view(s,False,category_time=.05),),s)
        f = len(FEATURES)
        # A deterministic nonzero input column proves connectivity, not learning success.
        with torch.no_grad():
            self.observed.cell.weight_ih[:,f+CONTEXT_FEATURES.index("unknown_fraction")] = .2
        def output(values,mask):
            return self.observed(self.x,self.m,self.h,torch.tensor(values),torch.tensor(mask))[0]
        self.assertFalse(torch.allclose(output(a,am),output(b,bm)))
        self.masked.load_state_dict(self.observed.state_dict())
        torch.testing.assert_close(
            self.masked(self.x,self.m,self.h,torch.tensor(a),torch.tensor(am))[0],
            self.masked(self.x,self.m,self.h,torch.tensor(b),torch.tensor(bm))[0],rtol=0,atol=0)

    def test_unknown_values_ignored_and_no_future_prefix_gradient(self):
        c = self.c.clone()
        c[:,0] = float("nan")
        cm = self.cm.clone()
        cm[:,0] = False
        out,_ = self.observed(self.x,self.m,self.h,c,cm)
        c[:,0] = -99.
        torch.testing.assert_close(out,self.observed(self.x,self.m,self.h,c,cm)[0],rtol=0,atol=0)
        with torch.no_grad():
            self.observed.cell.weight_ih[:,len(FEATURES)] = .2
        history = torch.ones(3,len(CONTEXT_FEATURES),requires_grad=True)
        state = self.h
        prefix = []
        for t in range(3):
            score,state = self.observed(self.x,self.m,state,history[t],self.cm[0])
            prefix.append(score)
        prefix[1].sum().backward()
        self.assertGreater(float(history.grad[:2].abs().sum()),0.)
        self.assertEqual(float(history.grad[2].abs().sum()),0.)

    def test_original_single_anchor_loss_backpropagates_with_unknown_targets_masked(self):
        t,s = 3,2
        example = dict(values=np.zeros((t,s,10),np.float32),known=np.ones((t,s,10),bool),
            context_values=np.ones((t,12),np.float32),context_known=np.ones((t,12),bool),
            targets=np.full((t,s,8),np.nan,np.float32),valid=np.zeros((t,s,8),bool),
            resets=np.zeros((t,s),bool))
        example["resets"][0] = True
        example["targets"][-1,0,6] = .4
        example["valid"][-1,0,6] = True
        loss = sequence_loss(self.observed,example)
        self.assertTrue(torch.isfinite(loss))
        loss.backward()
        self.assertGreater(float(self.observed.cell.weight_ih.grad[:,10:22].abs().sum()),0.)
        self.assertTrue(all(p.grad is None or torch.isfinite(p.grad).all() for p in self.observed.parameters()))


class OriginalContractTests(unittest.TestCase):
    def test_same_original_targets_features_and_anchor_with_context_added(self):
        rows = []
        for i in range(90):
            f,rgb = frame(i,i/30)
            rows.append(FrameRecord(f,rgb,()))
        old_consumer,new_consumer = EmptyConsumer(.02),EmptyConsumer(.02)
        old,old_receipt = collect_training_examples(rows,old_consumer,"synthetic-v1")
        new,new_receipt = collect_example(rows,new_consumer,"synthetic-v1")
        self.assertIsNotNone(old)
        self.assertEqual(old_receipt["actions"],new_receipt["actions"])
        self.assertEqual(old_receipt["supervised"],new_receipt["supervised"])
        self.assertEqual(old_consumer.calls,new_consumer.calls)
        for key in old:
            if isinstance(old[key],np.ndarray):
                np.testing.assert_array_equal(old[key],new[key],err_msg=key)
            else:
                self.assertEqual(old[key],new[key])
        self.assertEqual(new["context_values"].shape,(16,12))
        self.assertFalse(new["context_known"][0,CONTEXT_FEATURES.index("last_full_detection_count")])
        latest = fields(new["context_values"][-1],new["context_known"][-1])
        # The just-requested .5 s result is not leaked into the pre-action anchor.
        self.assertAlmostEqual(latest["last_full_source_age"],.5)
        self.assertAlmostEqual(latest["last_full_arrival_age"],.48)

    def test_exact_logged_crop_input_and_unmeasured_mismatch(self):
        f,rgb = frame()
        row = FrameRecord(f,rgb,())
        dataset = {"train":[(1,0,[row])],"dev":[],"test":[]}
        entry = dict(parent=asdict(f.stamp),object_id=None,crop=[0,0,32,32],resize=[640,640],
            encoder_key="actual-frozen-profile",rgb_sha256=hashlib.sha256(rgb.tobytes()).hexdigest(),
            detections=[],available_at=.1,model_call=1)
        with tempfile.TemporaryDirectory() as directory:
            file = Path(directory)/"actual.jsonl"
            raw = (json.dumps(entry)+"\n").encode()
            file.write_bytes(raw)
            digest = hashlib.sha256(raw).hexdigest()
            replay = exact_replay(file,digest,dataset,"actual-frozen-profile")
            full = make_local_view(rgb,f.stamp,(0,0,1,1),encoder_key="actual-frozen-profile")
            result = replay(full)
            self.assertEqual(result.available_at,.1)
            self.assertEqual(result.model_calls,0)
            with self.assertRaises(MissingCrop):
                replay(make_local_view(rgb,f.stamp,(.1,.1,.2,.2),encoder_key="actual-frozen-profile"))
            changed = rgb.copy()
            changed[0,0,0] = 1
            with self.assertRaises(ValueError):
                exact_replay(file,digest,{"train":[(1,0,[FrameRecord(f,changed,())])]},"actual-frozen-profile")
            with self.assertRaises(ValueError):
                exact_replay(file,"0"*64,dataset,"actual-frozen-profile")
            with self.assertRaises(ValueError):
                exact_replay(file,digest,dataset,"other-profile")


if __name__ == "__main__":
    unittest.main()
