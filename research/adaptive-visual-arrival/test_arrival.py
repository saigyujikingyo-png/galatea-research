"""CPU-only synthetic contracts, real recurrent updates and bounded driver checks."""
import copy
from collections import Counter
from dataclasses import replace
import hashlib
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
import numpy as np
import torch
import arrival_experiment as exp
from arrival_runtime import ArrivalPolicy, ArrivalLoop, ConfirmingScene, clone_loop
from belief_policy import BeliefValues, BeliefPolicy, FeedbackConsumer
from loop import AdaptiveLoop, DetailBudget, DetailResult, GrayFrame, Stamp
from experiment import FrameRecord, Truth, TaskInputs, Evaluation, MissingCrop, evaluate
from experiment_belief import tensor_sha256, sequence_loss

torch.set_num_threads(1)


def rows(session="fixture", objects=False):
    rgb=np.random.default_rng(8).integers(0,256,(32,32,3),dtype=np.uint8)
    result=[]
    for seq in range(90):
        stamp=Stamp("body",session,"synthetic","epoch",seq,seq/30,"seconds",32,32)
        truth=(Truth((.25,.25,.25,.25),0),) if objects else ()
        result.append(FrameRecord(GrayFrame(stamp,rgb[:,:,0].copy()),rgb.copy(),truth,
            features={None:dict(urgency=float(.8<=seq/30<1.3),novelty=0.)}))
    return result


class Consumer:
    def __init__(self, latency=.02, objects=False):
        self.calls=0; self.latency=latency; self.objects=objects; self.inputs=[]
    def __call__(self,view):
        self.calls+=1; self.inputs.append((view.parent_stamp,view.crop,hashlib.sha256(view.rgb.tobytes()).hexdigest()))
        latency=self.latency(self.calls) if callable(self.latency) else self.latency
        detections=(((.25,.25,.25,.25),0,.9),) if self.objects else ()
        return DetailResult(view,detections,view.parent_stamp.t+latency)


def network(head=7, defer=False):
    net=BeliefValues(mode="observed")
    with torch.no_grad():
        for p in net.parameters(): p.zero_()
        net.head.bias[head]=9.
        if defer: net.head.bias[3]=10.
    return net.eval().requires_grad_(False)


def tick(loop,row):
    return exp._tick(loop,row)


def tiny_example(anchor):
    length=anchor+1
    e=dict(values=np.zeros((length,1,10),np.float32),known=np.ones((length,1,10),bool),
        targets=np.full((length,1,8),np.nan,np.float32),valid=np.zeros((length,1,8),bool),
        resets=np.zeros((length,1),bool),scene_slot=0,
        context_values=np.zeros((length,12),np.float32),context_known=np.ones((length,12),bool))
    e["targets"][-1,0,6]=.2; e["valid"][-1,0,6]=True; e["resets"][0]=True
    return e


def evaluation():
    return Evaluation(tuple(i/30 for i in range(90)),(0.,)*90,(0.,)*90,6,6*640*640,6*32*32,0,0.,True)


def dataset():
    return {s:[(i,v,rows(str(i)+"-"+str(v))) for i in ids for v in (0,1)]
            for s,ids in (("train",range(8)),("dev",range(8,10)),("test",range(10,12)))}


class RuntimeTests(unittest.TestCase):
    def test_default_off_matches_original_actions_states_and_actual_costs(self):
        net=network(); old=BeliefPolicy(copy.deepcopy(net))
        original=AdaptiveLoop(TaskInputs(old),FeedbackConsumer(Consumer(objects=True),old.feedback),
                              "fixture",DetailBudget(6,6*640*640))
        candidate=exp.make_loop(net,Consumer(objects=True),"fixture")
        for row in rows(objects=True):
            a,b=tick(original,row),tick(candidate,row)
            self.assertEqual(a,b)
            self.assertEqual(old.last_action,candidate.arrival_policy.last_action)
            self.assertEqual(old.next_due,candidate.arrival_policy.next_due)
            for key in old.states: self.assertTrue(torch.equal(old.states[key],candidate.arrival_policy.states[key]))
        self.assertEqual(original.budget.calls,candidate.budget.calls)
        self.assertEqual(original.budget.pixels,candidate.budget.pixels)
        self.assertEqual(old.updates,90)
        self.assertEqual(candidate.arrival_policy.updates,90)

    def test_immediate_and_delayed_local_or_empty_application_notify_next_fresh_only(self):
        for latency,applied,delivered in ((0.,0,1),(.02,1,2)):
            for objects in (False,True):
                with self.subTest(latency=latency,objects=objects):
                    loop=exp.make_loop(network(),Consumer(latency,objects),"fixture",reconsider=True)
                    rs=rows(objects=objects)
                    for row in rs[:delivered+1]: tick(loop,row)
                    trace=loop.arrival_policy.trace
                    self.assertTrue(trace[applied]["application_confirmed"])
                    self.assertFalse(trace[applied]["reconsidered"])
                    self.assertEqual(trace[delivered]["delivery_applied_at"]["seq"],applied)
                    self.assertTrue(trace[delivered]["reconsidered"])
                    self.assertEqual(loop.arrival_policy.updates,delivered+1)
        # A real local result counts too; force a valid object crop after full arrival.
        loop=exp.make_loop(network(),Consumer(0.,True),"fixture",reconsider=False); rs=rows(objects=True)
        tick(loop,rs[0]); tick(loop,rs[1])
        action=next(a for a in loop.arrival_policy.decision_actions if a["kind"]=="local")
        loop.arrival_policy.force_once(action); tick(loop,rs[2])
        self.assertEqual(loop.arrival_policy.confirmed_application.seq,2)
        loop.arrival_policy.reconsider=True; tick(loop,rs[3])
        self.assertEqual(loop.arrival_policy.last_delivery.seq,2)

    def test_defer_remains_possible_after_reconsideration_without_spending(self):
        loop=exp.make_loop(network(defer=True),Consumer(),"fixture",reconsider=True)
        for row in rows()[:40]: tick(loop,row)
        self.assertEqual(loop.budget.calls,1)
        self.assertEqual(loop.arrival_policy.trace[2]["selected"]["kind"],"defer")
        self.assertIsNone(loop.arrival_policy.trace[2]["requested"])
        self.assertTrue(loop.arrival_policy.trace[2]["reconsidered"])

    def test_duplicate_error_domain_and_spent_notice_are_not_replayed(self):
        loop=exp.make_loop(network(),Consumer(0.),"fixture",reconsider=True); rs=rows()
        first=tick(loop,rs[0]); notice=loop.arrival_policy.confirmed_application
        self.assertIs(first,tick(loop,rs[0])); self.assertIs(loop.arrival_policy.confirmed_application,notice)
        altered=replace(rs[0],rgb=np.zeros_like(rs[0].rgb))
        with self.assertRaisesRegex(ValueError,"duplicate"): tick(loop,altered)
        self.assertEqual(loop.budget.calls,1); self.assertEqual(loop.arrival_policy.updates,1)
        new=rows("new")[0]
        with self.assertRaises(ValueError): tick(loop,new)
        loop.begin_domain(new.frame.stamp)
        self.assertIsNone(loop.arrival_policy.confirmed_application)
        tick(loop,new)
        self.assertIsNone(loop.arrival_policy.trace[0]["delivery_applied_at"])
        # R- consumes the notice: switching on later cannot resurrect it.
        quiet=exp.make_loop(network(),Consumer(0.),"fixture",reconsider=False)
        tick(quiet,rs[0]); tick(quiet,rs[1]); quiet.arrival_policy.reconsider=True; tick(quiet,rs[2])
        self.assertIsNone(quiet.arrival_policy.last_delivery); self.assertEqual(quiet.budget.calls,1)

    def test_application_failure_after_metadata_arrival_does_not_confirm(self):
        loop=exp.make_loop(network(),Consumer(),"fixture",reconsider=True); rs=rows()
        tick(loop,rs[0])
        actual,source=loop.pending
        # Metadata is already registered, but application itself fails after pending is removed.
        bad=replace(actual,relations=(("wrong-object","bad-value"),))
        loop.pending=(bad,source)
        with self.assertRaises(ValueError): tick(loop,rs[1])
        self.assertIsNone(loop.pending); self.assertIsNone(loop.arrival_policy.confirmed_application)
        tick(loop,rs[1]); tick(loop,rs[2])
        self.assertIsNone(loop.arrival_policy.last_delivery); self.assertEqual(loop.budget.calls,1)
        self.assertIsNotNone(loop.arrival_policy.feedback.last_full)  # metadata alone is insufficient

    def test_successful_apply_followed_by_tick_failure_does_not_confirm(self):
        loop=exp.make_loop(network(),Consumer(),"fixture",reconsider=True); rs=rows()
        tick(loop,rs[0])
        with patch.object(loop.arrival_policy,"step",side_effect=RuntimeError("after apply")):
            with self.assertRaises(RuntimeError): tick(loop,rs[1])
        self.assertIsNone(loop.arrival_policy.confirmed_application)
        tick(loop,rs[1]); tick(loop,rs[2])
        self.assertIsNone(loop.arrival_policy.last_delivery)
        self.assertFalse(loop.arrival_policy.trace[-1]["reconsidered"])

    def test_busy_and_exhausted_consume_once_without_raising_budget(self):
        rs=rows()
        exhausted=ArrivalLoop(ArrivalPolicy(network(),reconsider=True),Consumer(0.),"fixture",DetailBudget(1,640*640))
        tick(exhausted,rs[0]); tick(exhausted,rs[1]); tick(exhausted,rs[2])
        self.assertIsNotNone(exhausted.arrival_policy.trace[1]["delivery_applied_at"])
        self.assertFalse(exhausted.arrival_policy.trace[1]["reconsidered"])
        self.assertIsNone(exhausted.arrival_policy.trace[2]["delivery_applied_at"])
        self.assertEqual(exhausted.budget.calls,1)
        busy=exp.make_loop(network(4),Consumer(lambda call:.02 if call==1 else 1.),"fixture",reconsider=True)
        for row in rs[:4]: tick(busy,row)
        self.assertTrue(busy.arrival_policy.trace[2]["detail_busy"])
        self.assertFalse(busy.arrival_policy.trace[2]["reconsidered"])
        self.assertIsNotNone(busy.arrival_policy.trace[2]["delivery_applied_at"])
        self.assertIsNone(busy.arrival_policy.trace[3]["delivery_applied_at"])
        self.assertEqual(busy.budget.calls,2)

    def test_whole_graph_clone_aliases_and_original_forced_action_reproduce(self):
        for landing in (False,True):
            with self.subTest(pending_lands_this_tick=landing):
                consumer=Consumer(1. if landing else .02,True)
                original=exp.make_loop(network(6),consumer,"fixture",reconsider=True); rs=rows(objects=True)
                anchor=30 if landing else 0
                for row in rs[:anchor]: tick(original,row)
                branch=clone_loop(original)
                self.assertIs(branch.policy.policy,branch.arrival_policy)
                self.assertIs(branch.consumer.feedback,branch.arrival_policy.feedback)
                self.assertIs(branch.external_consumer,consumer)
                self.assertIs(branch.arrival_policy.network,original.arrival_policy.network)
                self.assertIsNot(branch.scene,original.scene)
                a=tick(original,rs[anchor]); chosen=original.arrival_policy.last_action
                self.assertIsNotNone(chosen)
                branch.arrival_policy.force_once(chosen); b=tick(branch,rs[anchor])
                self.assertEqual(a,b)
                for row in rs[anchor+1:anchor+5]:
                    self.assertEqual(tick(original,row),tick(branch,row))
                self.assertEqual(original.arrival_policy.trace,branch.arrival_policy.trace)
                self.assertEqual(original.previous_rgb_digest,branch.previous_rgb_digest)
                self.assertEqual(original.budget.calls,branch.budget.calls)
                self.assertEqual(original.budget.pixels,branch.budget.pixels)
                for key in original.arrival_policy.states:
                    self.assertTrue(torch.equal(original.arrival_policy.states[key],branch.arrival_policy.states[key]))


class CollectionTests(unittest.TestCase):
    def test_fixed_prefix_is_shared_old_timing_and_policy_distribution_differs(self):
        rs=rows(); pi=network()
        fixed_a,ra=exp.capture_prefixes(rs,Consumer(),"fixture",pi,distribution="fixed",reconsider=False)
        fixed_b,rb=exp.capture_prefixes(rs,Consumer(),"fixture",pi,distribution="fixed",reconsider=True)
        policy,rc=exp.capture_prefixes(rs,Consumer(),"fixture",pi,distribution="policy",reconsider=False)
        self.assertEqual(ra,rb); self.assertEqual(ra["anchors"],[0,2,30])
        self.assertEqual([t["stamp"]["seq"] for t in ra["trace"] if t["detail_executed"]],[0,15,30])
        self.assertEqual([t["stamp"]["seq"] for t in rc["trace"] if t["detail_executed"]],[0])
        self.assertEqual(fixed_a[2]["budget_before"]["calls"],2)
        self.assertEqual(policy[2]["budget_before"]["calls"],1)
        for slot in range(3):
            for a,b in zip(fixed_a[slot]["contexts"],fixed_b[slot]["contexts"]):
                for x,y in zip(a,b): np.testing.assert_array_equal(x,y)

    def test_arrival_slot_not_moved_or_duplicated_when_missing_or_exactly30(self):
        for latency in (.95,2.):
            with self.subTest(latency=latency):
                with self.assertRaises(exp.IncompleteCohort):
                    exp.capture_prefixes(rows(),Consumer(latency),"fixture",network(),distribution="fixed",reconsider=False)
        cuts,_=exp.capture_prefixes(rows(),Consumer(0.),"fixture",network(),distribution="fixed",reconsider=False)
        self.assertEqual([cuts[i]["anchor"] for i in range(3)],[0,1,30])

    def test_first_cut_is_pre_tick_and_future_truth_cannot_enter_features(self):
        rs=rows(objects=True); changed=copy.deepcopy(rs)
        changed=[replace(row,truth=()) for row in changed]
        a,_=exp.capture_prefixes(rs,Consumer(objects=True),"fixture",network(),distribution="policy",reconsider=False)
        b,_=exp.capture_prefixes(changed,Consumer(objects=True),"fixture",network(),distribution="policy",reconsider=False)
        self.assertIsNone(a[0]["loop"].previous); self.assertEqual(a[0]["loop"].budget.calls,0)
        self.assertEqual(a[1]["loop"].previous.seq,a[1]["anchor"]-1)
        self.assertIsNotNone(a[1]["loop"].arrival_policy.confirmed_application)
        for slot in range(3):
            for key in a[slot]["histories"]:
                np.testing.assert_array_equal(a[slot]["histories"][key],b[slot]["histories"][key])
            np.testing.assert_array_equal(a[slot]["contexts"],b[slot]["contexts"])

    def test_same_receipt_interrupts_full_half_and_two_seconds_with_identical_successor_targets(self):
        rs=rows(objects=True)
        cuts,_=exp.capture_prefixes(rs,Consumer(objects=True),"fixture",network(defer=True),distribution="fixed",reconsider=False)
        cut=cuts[0]; a=next(a for a in cut["actions"] if a["kind"]=="full" and a["delay"]==.5)
        b=next(a for a in cut["actions"] if a["kind"]=="full" and a["delay"]==2.)
        ea,ta,la=exp.rollout(rs,cut,a,reconsider=True); eb,tb,lb=exp.rollout(rs,cut,b,reconsider=True)
        for key in ("times","errors","unknown","calls","preprocess_pixels","crop_pixels","complete"):
            self.assertEqual(getattr(ea,key),getattr(eb,key))
        # The receipt at seq1 delivers at seq2; schedules differ only until this interruption.
        for trace in (ta,tb): self.assertTrue(trace[2]["reconsidered"])
        self.assertEqual(ta[3:],tb[3:])
        example,receipt=exp.label_prefix(rs,cut,reconsider=True)
        self.assertEqual(float(example["targets"][-1,example["scene_slot"],6]),float(example["targets"][-1,example["scene_slot"],7]))
        self.assertEqual(receipt["remaining_calls"],6)
        self.assertEqual(cut["loop"].budget.calls,0)

    def test_busy_or_exhausted_targets_only_real_defer_not_free_full(self):
        rs=rows(); cuts,_=exp.capture_prefixes(rs,Consumer(),"fixture",network(),distribution="policy",reconsider=True)
        self.assertEqual(cuts[2]["budget_before"]["calls"],6)
        e,r=exp.label_prefix(rs,cuts[2],reconsider=True)
        self.assertTrue(e["valid"][-1,e["scene_slot"],:4].all())
        self.assertFalse(e["valid"][-1,e["scene_slot"],4:].any())
        self.assertEqual(r["remaining_calls"],0); self.assertEqual(r["counterfactual_calls"],0)
        # Pending exists at seq30, but first receipt was successfully delivered earlier.
        c=Consumer(lambda call:.02 if call==1 else 2.)
        cuts,_=exp.capture_prefixes(rs,c,"fixture",network(),distribution="fixed",reconsider=False)
        self.assertTrue(cuts[2]["detail_busy"])
        e,r=exp.label_prefix(rs,cuts[2],reconsider=True)
        self.assertFalse(e["valid"][-1,e["scene_slot"],4:].any())
        self.assertTrue(e["valid"][-1,e["scene_slot"],:4].all())

    def test_unmeasured_native_branch_stays_masked_without_invented_negative(self):
        rs=rows(); c=Consumer(); cuts,_=exp.capture_prefixes(rs,c,"fixture",network(defer=True),distribution="fixed",reconsider=False)
        class Missing:
            def __call__(self,view): raise MissingCrop("unmeasured")
        cut=cuts[0]; cut["loop"].external_consumer=Missing(); cut["loop"].consumer.consumer=cut["loop"].external_consumer
        # Defer continuation can itself become unmeasured; stop cohort, do not make missing labels negatives.
        with self.assertRaises(exp.IncompleteCohort): exp.label_prefix(rs,cut,reconsider=False)


class TrainingTests(unittest.TestCase):
    def test_schedule_and_true_full_prefix_bptt_with_fresh_adam(self):
        schedule=exp.sample_schedule()
        self.assertEqual(len(schedule),120)
        self.assertEqual(Counter(r for r,s in schedule),Counter({i:8 if i<8 else 7 for i in range(16)}))
        self.assertEqual(Counter(s for r,s in schedule),{0:40,1:40,2:40})
        examples={(r,s):tiny_example((0,2,30)[s]) for r in range(16) for s in range(3)}
        torch.manual_seed(31)
        pi=BeliefValues(mode="observed").eval().requires_grad_(False)
        net=copy.deepcopy(pi); before=tensor_sha256(pi)
        losses=exp.train_fixed(net,examples,seed=31)
        self.assertEqual(len(losses),120); self.assertTrue(all(np.isfinite(losses)))
        self.assertNotEqual(tensor_sha256(net),before); self.assertEqual(tensor_sha256(pi),before)
        self.assertEqual(sum(p.numel() for p in net.parameters()),7752)
        self.assertTrue(all(p.grad is None for p in pi.parameters()))
        # Existing sequence_loss starts hidden from zero and differentiates through prefix inputs.
        values=torch.zeros(3,1,10,requires_grad=True)
        e=tiny_example(2); e["values"]=values
        loss=sequence_loss(net,e); loss.backward()
        self.assertIsNotNone(values.grad)
        self.assertGreater(float(values.grad[0].abs().sum()),0.)

    def test_checkpoint_exact_bytes_and_full_state_loaded_not_old_random_hash(self):
        with tempfile.TemporaryDirectory() as tmp:
            path=Path(tmp)/"pi.pt"; net=network()
            saved=dict(profile="observed-anchor-budget-2x2-v1",coverage="single",cap_mode="fixed4",mode="observed",arm="joint",
                       seed=31,parameter_count=7752,initial_tensors_sha256="old-random-not-the-final-pi",state_dict=net.state_dict())
            torch.save(saved,path); sha=hashlib.sha256(path.read_bytes()).hexdigest()
            actual,pin=exp.load_checkpoint(path,seed=31,expected_sha=sha)
            self.assertEqual(tensor_sha256(actual),tensor_sha256(net))
            self.assertEqual(pin["tensors_sha256"],tensor_sha256(net))
            self.assertFalse(actual.training); self.assertTrue(all(not p.requires_grad for p in actual.parameters()))
            with self.assertRaises(ValueError): exp.load_checkpoint(path,seed=31,expected_sha="0"*64)
            with self.assertRaises(ValueError): exp.load_checkpoint(path,seed=47,expected_sha=sha)


class DriverTests(unittest.TestCase):
    @staticmethod
    def fake_initial(path,*,seed,expected_sha):
        net=network()
        with torch.no_grad(): net.head.bias[0]=seed/100
        return net,dict(seed=seed,checkpoint_sha256=expected_sha,tensors_sha256=tensor_sha256(net))
    @staticmethod
    def fake_capture(*args,**kwargs):
        return {s:dict(anchor=a) for s,a in enumerate((0,2,30))},dict(anchors=[0,2,30])
    @staticmethod
    def fake_label(records,cut,*,reconsider):
        return tiny_example(cut["anchor"]),dict(anchor=cut["anchor"],reconsider=reconsider)

    def test_driver_all12_same_pi_initials_before104_evals_and_shared_fixed_prefix(self):
        initial_checks=[]
        def fit(net,examples,*,seed,device):
            expected,_=self.fake_initial(None,seed=seed,expected_sha="fixture")
            self.assertEqual(tensor_sha256(net),tensor_sha256(expected))
            initial_checks.append(seed)
            with torch.no_grad(): net.head.bias[1]+=.1
            return [0.]*120
        with tempfile.TemporaryDirectory() as tmp:
            out=Path(tmp)/"run"
            def check_eval(*args,**kwargs):
                finals=json.loads((out/"frozen-finals.json").read_text())
                self.assertEqual(len(finals),12)
                self.assertTrue(all((out/f["path"]).is_file() for f in finals))
                return evaluation(),[]
            with patch.object(exp,"load_checkpoint",side_effect=self.fake_initial), \
                 patch.object(exp,"capture_prefixes",side_effect=self.fake_capture) as capture, \
                 patch.object(exp,"label_prefix",side_effect=self.fake_label) as label, \
                 patch.object(exp,"train_fixed",side_effect=fit), \
                 patch.object(exp,"evaluate_traced",side_effect=check_eval) as measured:
                result=exp.run_factorial(dataset(),Consumer(),"fixture",out,checkpoints={s:None for s in exp.SEEDS})
            self.assertEqual(Counter(initial_checks),{31:4,47:4,73:4})
            self.assertEqual(capture.call_count,144); self.assertEqual(label.call_count,576)
            self.assertEqual(measured.call_count,104); self.assertEqual(result["optimizer_updates"],1440)
            finals=json.loads((out/"frozen-finals.json").read_text())
            for seed in exp.SEEDS:
                self.assertEqual(len({f["initial"]["tensors_sha256"] for f in finals if f["seed"]==seed}),1)
            for f in finals: self.assertEqual(len(f["training_work"]["index_table"]),120)

    def test_incomplete_cohort_stops_before_any_fit_or_eval(self):
        with tempfile.TemporaryDirectory() as tmp:
            out=Path(tmp)/"run"
            with patch.object(exp,"load_checkpoint",side_effect=self.fake_initial), \
                 patch.object(exp,"capture_prefixes",side_effect=exp.IncompleteCohort("first delivery=30")), \
                 patch.object(exp,"train_fixed") as fit,patch.object(exp,"evaluate_traced") as measured:
                with self.assertRaises(exp.IncompleteCohort):
                    exp.run_factorial(dataset(),Consumer(),"fixture",out,checkpoints={s:None for s in exp.SEEDS})
            fit.assert_not_called(); measured.assert_not_called()
            self.assertEqual(json.loads((out/"incomplete-cohort.json").read_text())["fits"],0)
            self.assertFalse((out/"frozen-finals.json").exists())

    def test_finite_bound_uses_all_actions_no_assumed_defer_savings(self):
        b=exp.finite_bound()
        self.assertEqual(b["actions_per_cut_max"],136)
        self.assertEqual(b["prefix_rollouts"],144)
        self.assertEqual(b["cut_labels"],576)
        self.assertEqual(b["evaluation_trajectories"],104)
        self.assertEqual(b["consumer_calls_max"],471504)
        self.assertEqual(b["counterfactual_ticks_max"],4700160)
        self.assertFalse(b["warmup_included"])


if __name__ == "__main__": unittest.main()
