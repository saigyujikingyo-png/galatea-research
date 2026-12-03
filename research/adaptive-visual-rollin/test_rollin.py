"""CPU synthetic tests of state coverage and replay; no GPU or product activation."""
import copy
from dataclasses import replace
import hashlib
import importlib.util
import json
from pathlib import Path
import pickle
import tempfile
import unittest
from unittest.mock import patch
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import runtime as rt


def load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


exp = load("rollin_experiment_tests", HERE/"experiment.py")
fx = load("arrival_test_fixtures_only", rt.ARRIVAL/"test_arrival.py")
import numpy as np
import torch
from belief_policy import BeliefValues
from experiment_belief import tensor_sha256, sequence_loss
from loop import LocalView, DetailResult, ObjectView, Evidence

torch.set_num_threads(1)


def random_network(seed=8):
    torch.manual_seed(seed)
    return BeliefValues().eval().requires_grad_(False)


def non_neural(loop):
    p = loop.arrival_policy
    state = {k:v for k,v in vars(loop).items()
             if k not in ("policy", "consumer", "arrival_policy", "external_consumer")}
    policy = {k:v for k,v in vars(p).items() if k not in ("network", "states")}
    return pickle.dumps((state, policy))


class ClockTests(unittest.TestCase):
    def test_train_only_median_freeze_and_original_receipt_unchanged(self):
        entries = [dict(model_call=i, parent=dict(session="train", t=2.),
                        available_at=2.+d, resize=[640,640], encoder_key="encoder")
                   for i,d in enumerate((.1,.3,.2),1)]
        entries.append(dict(model_call=4, parent=dict(session="dev", t=2.),
                            available_at=999., resize=[128,128], encoder_key="other"))
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp)/"native.jsonl"
            raw = "".join(json.dumps(row)+"\n" for row in entries).encode()
            path.write_bytes(raw)
            sha = hashlib.sha256(raw).hexdigest()
            args = dict(expected_sha256=sha, training_sessions={"train"},
                        last_training_call=3, encoder_key="encoder")
            manifest = rt.freeze_delay(path, **args)
            self.assertEqual(manifest["sample_count"], 3)
            self.assertEqual(manifest["delta"], .20000000000000018)
            self.assertEqual(float.fromhex(manifest["delta_hex"]), manifest["delta"])
            self.assertEqual(path.read_bytes(), raw)
            with self.assertRaises(ValueError):
                rt.freeze_delay(path, **dict(args, last_training_call=4))
            with self.assertRaises(ValueError):
                rt.freeze_delay(path, **dict(args, expected_sha256="0"*64))

    def test_hit_and_miss_full_and_roi_use_same_delta_but_keep_physical_counts(self):
        class Consumer:
            model_calls = 0
            def __call__(self, view):
                if view.parent_stamp.seq == 0:
                    self.model_calls += 1
                return DetailResult(view, (), view.parent_stamp.t+7.,
                                    consumer_kind="rtdetr", model_calls=int(view.parent_stamp.seq==0))
        native = Consumer()
        c = rt.FixedArrivalConsumer(native, delta=.017, encoder_key="fixture")
        rows = fx.rows()
        for row, crop in zip(rows, ((0,0,32,32), (8,8,8,8))):
            view = LocalView(row.frame.stamp, None, crop, row.rgb, "fixture")
            actual = c(view)
            self.assertEqual(actual.available_at, row.frame.stamp.t+.017)
            self.assertEqual(actual.model_calls, int(row.frame.stamp.seq == 0))
            self.assertIs(actual.view, view)
        self.assertEqual(c.model_calls, 1)
        with self.assertRaises(ValueError):
            c(replace(view, encoder_key="unmeasured"))
        self.assertEqual(c.model_calls, 1)

    def test_shared_delay_controls_application_and_subsequent_notice(self):
        rs = fx.rows()
        native = fx.Consumer(latency=lambda n: .8 if n % 2 else .001)
        c = rt.FixedArrivalConsumer(native, delta=.05, encoder_key="fixture")
        loop = rt.prior.make_loop(fx.network(defer=True), c, "fixture", reconsider=True)
        for row in rs[:5]:
            rt.prior._tick(loop, row)
        trace = loop.arrival_policy.trace
        self.assertFalse(trace[1]["application_confirmed"])
        self.assertTrue(trace[2]["application_confirmed"])
        self.assertEqual(trace[3]["delivery_applied_at"]["seq"], 2)
        self.assertTrue(trace[3]["reconsidered"])
        self.assertEqual(loop.budget.calls, 1)


class RebuildTests(unittest.TestCase):
    def test_pi_controls_match_bitwise_and_only_two_neural_fields_change(self):
        pi = random_network()
        c = fx.Consumer(objects=True)
        cuts, _ = rt.prior.capture_prefixes(fx.rows(objects=True), c, "fixture", pi,
                                           distribution="policy", reconsider=True)
        for slot, cut in cuts.items():
            before = non_neural(cut["loop"])
            calls = c.calls
            actual, receipt = rt.continuation_cut(cut, pi, require_live_match=True)
            self.assertEqual(receipt["prefix_frames"], cut["anchor"])
            self.assertEqual(len(cut["contexts"]), cut["anchor"]+1)
            self.assertTrue(receipt["live_pi_match"])
            self.assertEqual(non_neural(actual["loop"]), before)
            self.assertEqual(c.calls, calls)
            self.assertIs(actual["loop"].policy.policy, actual["loop"].arrival_policy)
            self.assertIs(actual["loop"].consumer.feedback, actual["loop"].arrival_policy.feedback)
            self.assertIs(actual["loop"].external_consumer, c)
            self.assertIsNot(actual["loop"].scene, cut["loop"].scene)
            if slot == 1:
                self.assertIsNotNone(actual["loop"].arrival_policy.confirmed_application)

    def test_theta_hidden_is_not_transplanted_into_pi(self):
        theta, pi = random_network(3), random_network(19)
        cuts, _ = rt.prior.capture_prefixes(fx.rows(), fx.Consumer(), "fixture", theta,
                                           distribution="policy", reconsider=True)
        cut = cuts[2]
        with self.assertRaises(ValueError):
            rt.continuation_cut(cut, pi, require_live_match=True)
        actual, receipt = rt.continuation_cut(cut, pi)
        self.assertIs(actual["loop"].arrival_policy.network, pi)
        self.assertIsNone(receipt["live_pi_match"])
        self.assertFalse(torch.equal(actual["loop"].arrival_policy.states[None],
                                     cut["loop"].arrival_policy.states[None]))
        self.assertEqual(non_neural(actual["loop"]), non_neural(cut["loop"]))

    def test_including_intervention_frame_is_rejected_without_tick(self):
        pi = random_network()
        cuts,_ = rt.prior.capture_prefixes(fx.rows(), fx.Consumer(), "fixture", pi,
                                          distribution="policy", reconsider=True)
        loop = rt.clone_loop(cuts[1]["loop"])
        loop.arrival_policy.histories = copy.deepcopy(cuts[1]["histories"])
        loop.arrival_policy.contexts = copy.deepcopy(cuts[1]["contexts"])
        with self.assertRaisesRegex(ValueError, "pre-intervention"):
            rt.rebuild_pi(loop, pi)

    def test_pending_scheduler_budget_and_notice_survive_and_land_normally(self):
        pi = random_network()
        consumer = fx.Consumer(latency=1.)
        loop = rt.prior.make_loop(pi, consumer, "fixture", reconsider=True)
        records = fx.rows()
        for row in records[:30]:
            rt.prior._tick(loop, row)
        self.assertIsNotNone(loop.pending)
        before = non_neural(loop)
        branch = rt.clone_loop(loop)
        rt.rebuild_pi(branch, pi, require_live_match=True)
        self.assertEqual(non_neural(branch), before)
        for row in records[30:34]:
            a = rt.prior._tick(loop, row)
            b = rt.prior._tick(branch, row)
            self.assertEqual(a, b)
            self.assertEqual(loop.arrival_policy.trace, branch.arrival_policy.trace)
        self.assertTrue(loop.arrival_policy.trace[30]["application_confirmed"])

    def test_slot_birth_disappearance_rebirth_and_domain_reset(self):
        pi = random_network()
        loop = rt.prior.make_loop(pi, fx.Consumer(), "fixture", reconsider=True)
        p = loop.arrival_policy
        records = fx.rows()
        for index in range(5):
            stamp = records[index].frame.stamp
            views = [ObjectView("object", "observed", Evidence((.2,.2,.2,.2), stamp, "fixture"),
                                Evidence((0,.9), stamp, "fixture"))] if index in (1,2,4) else []
            p.step(views, stamp, {}, {}, loop.budget, detail_busy=False)
            self.assertTrue(rt.rebuild_pi(loop, pi, require_live_match=True)["live_pi_match"])
        self.assertEqual(len(p.histories["object"]), 1)
        next_stamp = replace(records[0].frame.stamp, session="new-domain", t=1.)
        loop.budget.calls = 2
        loop.budget.pixels = 2*640*640
        loop.begin_domain(next_stamp)
        self.assertEqual(rt.rebuild_pi(loop, pi, require_live_match=True)["prefix_frames"], 0)
        self.assertEqual(loop.budget.calls, 2)

    def test_cpu_dtype_is_frozen(self):
        bad = random_network().double()
        with self.assertRaisesRegex(ValueError, "CPU FP32"):
            rt.check_cpu_policy(bad)

    def test_rebuilt_cut_reproduces_original_pi_counterfactual_targets(self):
        pi = random_network()
        rs = fx.rows()
        cuts,_ = rt.prior.capture_prefixes(rs, fx.Consumer(), "fixture", pi,
                                          distribution="policy", reconsider=True)
        original, old = rt.prior.label_prefix(rs, cuts[1], reconsider=True)
        rebuilt,_ = rt.continuation_cut(cuts[1], pi, require_live_match=True)
        new, current = rt.prior.label_prefix(rs, rebuilt, reconsider=True)
        for key in original:
            np.testing.assert_equal(original[key], new[key])
        # Wall time is not a target field; original label receipt contains no wall timings.
        self.assertEqual(old, current)


class LossTests(unittest.TestCase):
    def test_same_loss_and_gradients_with_scene_object_denominators_and_ties(self):
        torch.manual_seed(5)
        net = BeliefValues().train().requires_grad_(True)
        other = copy.deepcopy(net)
        e = fx.tiny_example(3)
        for key in ("values", "known", "targets", "valid", "resets"):
            e[key] = np.repeat(e[key], 2, axis=1)
        e["values"] = np.random.default_rng(6).normal(size=e["values"].shape).astype(np.float32)
        e["valid"][-1, 0, 4:6] = True
        e["targets"][-1, 0, 4:6] = .2
        e["targets"][-1, 1, 6] = -.1
        expected = sequence_loss(other, e)
        calls = []
        hook = net.register_forward_hook(lambda *args: calls.append(1))
        actual, parts = exp.sequence_loss_with_parts(net, e)
        hook.remove()
        self.assertTrue(torch.equal(actual, expected))
        actual.backward(); expected.backward()
        for a,b in zip(net.parameters(), other.parameters()):
            self.assertTrue(torch.equal(a.grad, b.grad))
        self.assertEqual(len(calls), 4)
        self.assertEqual(parts["scene"]["huber_denominator"], 3)
        self.assertEqual(parts["object"]["huber_denominator"], 1)
        self.assertEqual(parts["scene"]["tied_best_counts"], [3])
        self.assertEqual(parts["object"]["tied_best_counts"], [1])
        groups = [parts["scene"], parts["object"]]
        rebuilt = sum(g["huber_numerator"] for g in groups)/sum(g["huber_denominator"] for g in groups)
        rebuilt += .2*sum(g["ranking_numerator"] for g in groups)/sum(g["ranking_denominator"] for g in groups)
        self.assertAlmostEqual(rebuilt, parts["loss"], places=6)

    def test_real_120_updates_preserve_frozen_initial_and_original_schedule(self):
        initial = random_network()
        model = copy.deepcopy(initial)
        examples = {(r,s):fx.tiny_example((0,2,3)[s]) for r in range(16) for s in range(3)}
        before = tensor_sha256(initial)
        history = exp.train(model, examples, seed=31, device="cpu")
        self.assertEqual(len(history), 120)
        self.assertNotEqual(tensor_sha256(model), before)
        self.assertEqual(tensor_sha256(initial), before)
        self.assertEqual([(r["row"],r["slot"]) for r in history], list(rt.prior.sample_schedule()))
        self.assertTrue(all(math_value == math_value for math_value in (r["loss"] for r in history)))
        self.assertTrue(all(p.grad is None for p in initial.parameters()))

    def test_common_theta_load_checks_full_final_state(self):
        net = random_network()
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp)/"theta.pt"
            payload = dict(profile=rt.prior.PROFILE, distribution="policy", reconsider=True,
                           seed=31, parameter_count=7752, state_dict=net.state_dict())
            torch.save(payload, path)
            sha = hashlib.sha256(path.read_bytes()).hexdigest()
            with patch.dict(exp.THETA_SHA256,{31:sha}), patch.dict(exp.THETA_TENSORS,{31:tensor_sha256(net)}):
                actual, pin = exp.load_theta(path,31)
                self.assertEqual(pin["tensors_sha256"], tensor_sha256(net))
                self.assertEqual(tensor_sha256(actual), tensor_sha256(net))
                with self.assertRaises(ValueError):
                    exp.load_theta(path,47)


class CoverageTests(unittest.TestCase):
    def test_missing_arrival_retained_and_budget_before_after_named(self):
        pi = fx.network(defer=True)
        loop = rt.prior.make_loop(pi, fx.Consumer(), "fixture", reconsider=True)
        for row in fx.rows()[:31]:
            rt.prior._tick(loop,row)
        cov = rt.coverage(loop.arrival_policy.trace)
        self.assertEqual(cov["first_arrival"]["seq"], 2)
        self.assertEqual(cov["seq30"]["remaining_calls"], 5)
        self.assertFalse(cov["seq30"]["exhausted"])
        self.assertTrue(cov["seq30"]["last_full_arrival_age_known"])
        self.assertEqual(rt.coverage([]), {"seq30":{"present":False}, "first_arrival":{"present":False}})

    def test_bound_accounts_for_all_train_diagnostic_and_seed_arms(self):
        b = exp.finite_bound()
        self.assertEqual(b["prefix_rollouts"], 96)
        self.assertEqual(b["cut_labels"], 288)
        self.assertEqual(b["evaluation_trajectories"], 240)
        self.assertEqual(b["consumer_calls_max"], 237024)
        self.assertEqual(b["counterfactual_ticks_max"], 2350080)
        self.assertEqual(b["optimizer_updates"], 720)


class DriverTests(unittest.TestCase):
    @staticmethod
    def pi(path, *, seed, expected_sha):
        net = random_network(seed)
        return net,dict(seed=seed, checkpoint_sha256=expected_sha, tensors_sha256=tensor_sha256(net))

    @staticmethod
    def theta(path, seed):
        net = random_network(seed+1)
        return net,dict(seed=seed, checkpoint_sha256="fixture", tensors_sha256=tensor_sha256(net))

    @staticmethod
    def capture(*args, **kwargs):
        return {s:dict(anchor=a) for s,a in enumerate((0,2,30))}, dict(trace=[])

    @staticmethod
    def label(rows, cut, **kwargs):
        return fx.tiny_example(cut["anchor"]), dict(action_labels=[])

    def test_six_common_theta_fits_before_240_evals_no_pi_initial_substitution(self):
        fits = []
        controls = []
        def fit(net, examples, *, seed, device):
            expected,_ = self.theta(None,seed)
            self.assertEqual(tensor_sha256(net), tensor_sha256(expected))
            fits.append(seed)
            with torch.no_grad(): net.head.bias[0] += .01
            return [{"loss":0.}]*120
        def rebuild(cut, pi, *, require_live_match):
            controls.append(require_live_match)
            return cut,dict(live_pi_match=True if require_live_match else None)
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp)/"new-run"
            def measure(*args,**kwargs):
                self.assertEqual(len(json.loads((out/"frozen-finals.json").read_text())),6)
                self.assertEqual(len(fits),6)
                return fx.evaluation(),[]
            delta = dict(delta=.02,delta_hex=(.02).hex(),encoder_key="fixture",resize=[640,640])
            with patch.object(rt.prior,"load_checkpoint",side_effect=self.pi), \
                 patch.object(exp,"load_theta",side_effect=self.theta), \
                 patch.object(rt.prior,"capture_prefixes",side_effect=self.capture) as capture, \
                 patch.object(exp,"continuation_cut",side_effect=rebuild), \
                 patch.object(rt.prior,"label_prefix",side_effect=self.label) as label, \
                 patch.object(exp,"train",side_effect=fit), \
                 patch.object(rt.prior,"evaluate_traced",side_effect=measure) as evaluate:
                summary = exp.run_comparison(fx.dataset(),fx.Consumer(),"fixture",out,
                    pi_checkpoints={s:None for s in exp.SEEDS},theta_checkpoints={s:None for s in exp.SEEDS},
                    delay_manifest=delta,device="cpu")
            self.assertEqual(capture.call_count,96)
            self.assertEqual(label.call_count,288)
            self.assertEqual(evaluate.call_count,240)
            self.assertEqual(controls.count(True),144)
            self.assertEqual(controls.count(False),144)
            self.assertEqual(summary["fits"],6)
            self.assertEqual(len(json.loads((out/"paired.json").read_text())),72)

    def test_missing_prescribed_slot_stops_before_any_fit(self):
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp)/"stopped"
            delta=dict(delta=.02,delta_hex=(.02).hex(),encoder_key="fixture",resize=[640,640])
            with patch.object(rt.prior,"load_checkpoint",side_effect=self.pi), \
                 patch.object(exp,"load_theta",side_effect=self.theta), \
                 patch.object(rt.prior,"capture_prefixes",side_effect=rt.prior.IncompleteCohort("missing")), \
                 patch.object(exp,"train") as fit:
                with self.assertRaises(rt.prior.IncompleteCohort):
                    exp.run_comparison(fx.dataset(),fx.Consumer(),"fixture",out,
                        pi_checkpoints={s:None for s in exp.SEEDS},theta_checkpoints={s:None for s in exp.SEEDS},
                        delay_manifest=delta,device="cpu")
            fit.assert_not_called()
            self.assertEqual(json.loads((out/"stopped-before-fit.json").read_text())["fits"],0)


if __name__ == "__main__":
    unittest.main()
