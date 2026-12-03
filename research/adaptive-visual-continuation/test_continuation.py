"""Synthetic CPU contracts; native fits, recognition and whole-system use are separate."""
import copy
from dataclasses import asdict, replace
import importlib.util
import json
from pathlib import Path
import pickle
import sys
import tempfile
import unittest
from unittest.mock import patch

HERE = Path(__file__).resolve().parent
PREVIOUS_RUNTIME = sys.modules.get("runtime")
_spec = importlib.util.spec_from_file_location("visual_continuation_experiment_tests", HERE/"experiment.py")
exp = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(exp)
rt = exp.rt
fx = rt.load_file("visual_continuation_arrival_fixtures", rt.RESEARCH/"adaptive-visual-arrival"/"test_arrival.py")
np, torch = rt.np, rt.torch
from belief_policy import BeliefValues
from loop import ObjectView, Evidence
from experiment_belief import tensor_sha256

torch.set_num_threads(1)


def random_network(seed):
    torch.manual_seed(seed)
    return BeliefValues().eval().requires_grad_(False)


def non_neural(loop):
    state = {k: v for k, v in vars(loop).items()
             if k not in ("policy", "consumer", "arrival_policy", "external_consumer")}
    policy = {k: v for k, v in vars(loop.arrival_policy).items() if k not in ("network", "states")}
    return pickle.dumps((state, policy))


def capture(rows, consumer, theta):
    return rt.prior.capture_prefixes(rows, consumer, "fixture", theta, distribution="policy", reconsider=True)[0]


def cut_before(loop, rows, index):
    before = rt.rollin_runtime.clone_loop(loop)
    rt.prior._tick(loop, rows[index])
    p = loop.arrival_policy
    return dict(loop=before, anchor=index, histories=copy.deepcopy(p.histories),
                contexts=copy.deepcopy(p.contexts), actions=copy.deepcopy(p.decision_actions),
                detail_busy=p.decision_busy, budget_before=copy.deepcopy(p.trace[-1]["budget_before"]))


class HiddenAndCutTests(unittest.TestCase):
    def test_imports_are_bound_to_original_files_without_leaking_runtime_alias(self):
        self.assertEqual(Path(rt.legacy.__file__).resolve(), rt.LEGACY/"experiment.py")
        self.assertEqual(Path(rt.rollin.__file__).resolve(), rt.ROLLIN/"experiment.py")
        self.assertIs(sys.modules.get("runtime"), PREVIOUS_RUNTIME)
        with self.assertRaises(ImportError):
            rt.load_file("experiment", HERE/"experiment.py")

    def test_same_theta_prefix_all_slots_bytes_and_whole_graph_preserved(self):
        theta, pi = random_network(3), random_network(19)
        c = fx.Consumer(objects=True)
        cuts = capture(fx.rows(objects=True), c, theta)
        for cut in cuts.values():
            before, calls = non_neural(cut["loop"]), c.calls
            branches, checks = rt.paired_cuts(cut, pi, theta)
            self.assertEqual(c.calls, calls)
            self.assertTrue(checks["theta"]["same_path_match"])
            self.assertEqual(len(checks["theta"]["hidden_slots"]), len(cut["loop"].arrival_policy.states))
            for item in checks["theta"]["hidden_slots"]:
                self.assertTrue(item["torch_equal"] and item["bytes_equal"])
                self.assertEqual(item["live_sha256"], item["rebuilt_sha256"])
            for arm, branch in branches.items():
                loop = branch["loop"]
                self.assertEqual(non_neural(loop), before)
                self.assertIs(loop.arrival_policy.network, pi if arm == "pi" else theta)
                self.assertIs(loop.policy.policy, loop.arrival_policy)
                self.assertIs(loop.consumer.feedback, loop.arrival_policy.feedback)
                self.assertIs(loop.consumer.consumer, loop.external_consumer)
                self.assertIs(loop.external_consumer, c)
                self.assertIsNot(loop.scene, cut["loop"].scene)
                self.assertEqual(branch["actions"], cut["actions"])
                self.assertEqual(checks[arm]["prefix_frames"], cut["anchor"])
            self.assertEqual(non_neural(cut["loop"]), before)
            if cut["anchor"]:
                self.assertFalse(torch.equal(branches["pi"]["loop"].arrival_policy.states[None],
                                             branches["theta"]["loop"].arrival_policy.states[None]))

    def test_pi_hidden_cannot_be_transplanted_into_theta_live_state(self):
        theta, pi = random_network(3), random_network(19)
        cut = capture(fx.rows(), fx.Consumer(), theta)[2]
        branches, _ = rt.paired_cuts(cut, pi, theta)
        cut["loop"].arrival_policy.states = copy.deepcopy(branches["pi"]["loop"].arrival_policy.states)
        with self.assertRaisesRegex(ValueError, "hidden mismatch"):
            rt.paired_cuts(cut, pi, theta)

    def test_byte_match_catches_signed_zero_despite_torch_equal(self):
        a, b = torch.zeros(1, 32), torch.zeros(1, 32)
        b[0, 0] = -0.
        self.assertTrue(torch.equal(a, b))
        with self.assertRaisesRegex(ValueError, "bytes"):
            rt.theta_live_match({None: a}, {None: b})

    def test_foreign_rollin_broken_alias_and_post_observation_history_are_rejected(self):
        theta, pi = random_network(3), random_network(19)
        cut = capture(fx.rows(), fx.Consumer(), theta)[1]
        with self.assertRaisesRegex(ValueError, "theta roll-in"):
            rt.paired_cuts(cut, pi, copy.deepcopy(theta))
        broken = dict(cut, loop=rt.rollin_runtime.clone_loop(cut["loop"]))
        broken["loop"].consumer.feedback = copy.deepcopy(broken["loop"].arrival_policy.feedback)
        with self.assertRaisesRegex(ValueError, "causal graph"):
            rt.paired_cuts(broken, pi, theta)
        late = dict(cut, loop=rt.rollin_runtime.clone_loop(cut["loop"]))
        late["loop"].arrival_policy.contexts = copy.deepcopy(cut["contexts"])
        with self.assertRaisesRegex(ValueError, "pre-intervention"):
            rt.paired_cuts(late, pi, theta)

    def test_slot_lifetimes_empty_prefix_and_domain_reset_rebuild_from_zero(self):
        theta, pi = random_network(3), random_network(19)
        loop = rt.prior.make_loop(theta, fx.Consumer(), "fixture", reconsider=True)
        rows = fx.rows()
        _, first = rt.paired_cuts(dict(loop=loop, anchor=0), pi, theta)
        self.assertEqual(first["theta"]["hidden_slots"], [])
        for index in range(5):
            stamp = rows[index].frame.stamp
            views = [ObjectView("object", "observed", Evidence((.2, .2, .2, .2), stamp, "fixture"),
                                Evidence((0, .9), stamp, "fixture"))] if index in (1, 2, 4) else []
            loop.arrival_policy.step(views, stamp, {}, {}, loop.budget, detail_busy=False)
            _, checks = rt.paired_cuts(dict(loop=loop, anchor=index+1), pi, theta)
            self.assertTrue(checks["theta"]["same_path_match"])
        self.assertEqual(len(loop.arrival_policy.histories["object"]), 1)
        loop.budget.calls, loop.budget.pixels = 2, 2*640*640
        loop.begin_domain(replace(rows[0].frame.stamp, session="new-domain", t=1.))
        branches, checks = rt.paired_cuts(dict(loop=loop, anchor=0), pi, theta)
        self.assertEqual(checks["theta"]["hidden_slots"], [])
        self.assertTrue(all(b["loop"].budget.calls == 2 for b in branches.values()))

    def test_five_of_six_calls_pending_result_and_one_notice_survive_both_branches(self):
        theta, pi = fx.network(4), fx.network(defer=True)
        consumer = fx.Consumer(latency=lambda call: .02 if call < 5 else .6)
        rows = fx.rows()
        loop = rt.prior.make_loop(theta, consumer, "fixture", reconsider=True)
        for row in rows[:11]:
            rt.prior._tick(loop, row)
        self.assertEqual(loop.budget.calls, 5)
        self.assertIsNotNone(loop.pending)
        cut = cut_before(loop, rows, 11)
        before = non_neural(cut["loop"])
        calls = consumer.calls
        branches, _ = rt.paired_cuts(cut, pi, theta)
        self.assertEqual(consumer.calls, calls)
        old_arrival = cut["loop"].pending[0].available_at
        arrival_stamp = next(r.frame.stamp for r in rows[11:] if r.frame.stamp.t >= old_arrival)
        for branch in branches.values():
            current = branch["loop"]
            self.assertEqual(non_neural(current), before)
            self.assertEqual(current.budget.calls, 5)
            self.assertEqual(current.pending[0].available_at, old_arrival)
            for row in rows[11:33]:
                rt.prior._tick(current, row)
            notices = [t["delivery_applied_at"] for t in current.arrival_policy.trace[11:]]
            self.assertEqual(notices.count(asdict(arrival_stamp)), 1)
            self.assertLessEqual(current.budget.calls, 6)
        paired, _ = rt.label_pair(rows, cut, pi, theta)
        for example, label in paired.values():
            self.assertEqual(label["remaining_calls"], 1)
            self.assertTrue(label["detail_busy"])
            self.assertTrue(all(not a["eligible"] and not a["valid"] for a in label["action_labels"]
                                if a["action"]["kind"] != "defer"))
        self.assertEqual(non_neural(cut["loop"]), before)


class LabelTests(unittest.TestCase):
    def setUp(self):
        self.theta, self.pi = fx.network(defer=True), fx.network(4)
        self.rows, self.consumer = fx.rows(), fx.Consumer()
        self.cuts = capture(self.rows, self.consumer, self.theta)

    def test_control_labels_exactly_match_original_formula_and_same_prefix_arrays(self):
        branches, _ = rt.paired_cuts(self.cuts[1], self.pi, self.theta)
        old, old_label = rt.prior.label_prefix(self.rows, branches["pi"], reconsider=True)
        new, label = rt.label_prefix(self.rows, branches["pi"])
        for key in old:
            np.testing.assert_equal(old[key], new[key])
        for key, value in old_label.items():
            if key != "action_labels":
                self.assertEqual(label[key], value)
        for old_item, item in zip(old_label["action_labels"], label["action_labels"]):
            self.assertEqual({k: item[k] for k in old_item}, old_item)

    def test_baseline_and_candidates_use_each_own_continuation_with_no_extra_rollout(self):
        original = rt.prior.rollout
        with patch.object(rt.prior, "rollout", wraps=original) as calls:
            outputs, _ = rt.label_pair(self.rows, self.cuts[1], self.pi, self.theta)
        for arm, network in (("pi", self.pi), ("theta", self.theta)):
            used = [c for c in calls.call_args_list if c.args[1]["loop"].arrival_policy.network is network]
            label = outputs[arm][1]
            self.assertEqual(len(used), sum(a["eligible"] for a in label["action_labels"]))
            self.assertEqual(used[0].args[2]["kind"], "defer")
            self.assertEqual(used[0].args[2]["delay"], .5)
            self.assertTrue(all(c.kwargs == {"reconsider": True} for c in used))
            for item in label["action_labels"]:
                if item["valid"]:
                    self.assertEqual(item["value"], float(np.float32(item["error_gain"]-item["charged_cost"])))
        for key in ("values", "known", "valid", "resets", "scene_slot", "context_values", "context_known"):
            np.testing.assert_equal(outputs["pi"][0][key], outputs["theta"][0][key])

    def test_same_immediate_observation_suffix_cost_really_changes_labels(self):
        outputs, _ = rt.label_pair(self.rows, self.cuts[1], self.pi, self.theta)
        a, b = outputs["pi"][1], outputs["theta"][1]
        chosen = lambda label: next(x for x in label["action_labels"]
                                   if x["action"]["kind"] == "full" and x["action"]["head"] == 4)
        pi_item, theta_item = chosen(a), chosen(b)
        self.assertEqual(pi_item["integrated_error"], theta_item["integrated_error"])
        self.assertEqual(pi_item["error_gain"], 0.)
        self.assertGreater(pi_item["calls"], theta_item["calls"])
        self.assertGreater(theta_item["value"], pi_item["value"])
        deltas = [y["value"]-x["value"] for x, y in zip(a["action_labels"], b["action_labels"]) if x["valid"]]
        self.assertGreater(max(deltas)-min(deltas), .01)
        # A common baseline constant cannot reproduce the changed relative values.
        original = np.array([x["value"] for x in a["action_labels"] if x["valid"]], dtype=np.float64)
        np.testing.assert_equal(np.argsort(original), np.argsort(original+.5))

    def test_h2_cannot_distinguish_worlds_diverging_after_right_endpoint(self):
        changed = [replace(r, truth=(rt.legacy.Truth((.1, .1, .3, .3), 0),))
                   if r.frame.stamp.seq >= 60 else r for r in self.rows]
        branches, _ = rt.paired_cuts(self.cuts[0], self.pi, self.theta)
        for branch in branches.values():
            old, _ = rt.label_prefix(self.rows, branch)
            new, _ = rt.label_prefix(changed, branch)
            np.testing.assert_equal(old["targets"], new["targets"])
            np.testing.assert_equal(old["valid"], new["valid"])
            defer2 = next(a for a in branch["actions"] if a["kind"] == "defer" and a["delay"] == 2.)
            result, trace, end = rt.prior.rollout(self.rows, branch, defer2, reconsider=True)
            self.assertEqual(len(result.times), 60)
            self.assertEqual(end.previous.seq, 59)
            self.assertEqual(trace[-1]["stamp"]["seq"], 59)
            self.assertEqual(result.calls, 0)
            self.assertEqual(end.arrival_policy.next_due, 2.)
            self.assertEqual(result.times[-1], 59/30)
            self.assertNotIn(2., result.times)
        # Future truth differs; it was not silently integrated as a terminal cost.
        self.assertNotEqual(rt.legacy.observation_error([], self.rows[60].truth, self.rows[60].frame.stamp),
                            rt.legacy.observation_error([], changed[60].truth, changed[60].frame.stamp))

    def test_mismatched_paired_masks_are_not_reweighted_or_filled(self):
        original = rt.label_prefix
        def altered(rows, cut):
            example, receipt = original(rows, cut)
            if cut["loop"].arrival_policy.network is self.theta:
                example["valid"][-1, example["scene_slot"], 0] = False
            return example, receipt
        with patch.object(rt, "label_prefix", side_effect=altered):
            with self.assertRaisesRegex(rt.prior.IncompleteCohort, "valid"):
                rt.label_pair(self.rows, self.cuts[1], self.pi, self.theta)


class DriverTests(unittest.TestCase):
    @staticmethod
    def pi(path, *, seed, expected_sha):
        net = random_network(seed)
        return net, dict(seed=seed, checkpoint_sha256=expected_sha, tensors_sha256=tensor_sha256(net))

    @staticmethod
    def theta(path, seed):
        net = random_network(seed+1)
        return net, dict(seed=seed, checkpoint_sha256="synthetic", tensors_sha256=tensor_sha256(net))

    @staticmethod
    def pair(rows, cut, pi, theta):
        result = {}
        for arm, target in (("pi", .2), ("theta", .3)):
            example = fx.tiny_example(cut["anchor"])
            example["targets"][-1, 0, 6] = target
            result[arm] = (example, dict(action_labels=[]))
        return result, {"pi": dict(same_path_match=None), "theta": dict(same_path_match=True, hidden_slots=[])}

    @staticmethod
    def delay():
        return dict(delta=float.fromhex(exp.DELAY_HEX), delta_hex=exp.DELAY_HEX,
                    encoder_key="fixture", resize=[640, 640])

    def test_one_common_prefix_per_row_six_fresh_fits_all_frozen_before_240_evaluations(self):
        fits, collected = [], []
        originals = {}
        def theta(path, seed):
            net, pin = self.theta(path, seed)
            originals[id(net)] = (net, pin)
            return net, pin
        def capture_rows(rows, consumer, encoder, network, **kwargs):
            self.assertIn(id(network), originals)
            self.assertEqual(kwargs, dict(distribution="policy", reconsider=True))
            collected.append(network)
            return {s: dict(anchor=a) for s, a in enumerate((0, 2, 30))}, dict(trace=[])
        def fit(net, examples, *, seed, device):
            self.assertEqual(len(collected), 48)
            expected, _ = self.theta(None, seed)
            self.assertEqual(tensor_sha256(net), tensor_sha256(expected))
            self.assertEqual(len(examples), 48)
            fits.append(seed)
            with torch.no_grad():
                net.head.bias[0] += .01
            return [dict(loss=0.)]*120
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp)/"fresh"
            def evaluate(*args, **kwargs):
                self.assertEqual(len(fits), 6)
                self.assertEqual(len(json.loads((out/"frozen-finals.json").read_text())), 6)
                return fx.evaluation(), []
            with patch.object(rt.prior, "load_checkpoint", side_effect=self.pi), \
                 patch.object(exp, "load_theta", side_effect=theta), \
                 patch.object(rt.prior, "capture_prefixes", side_effect=capture_rows) as captures, \
                 patch.object(exp, "label_pair", side_effect=self.pair) as pairs, \
                 patch.object(exp, "train", side_effect=fit), \
                 patch.object(rt.prior, "evaluate_traced", side_effect=evaluate) as evaluations:
                summary = exp.run_comparison(fx.dataset(), fx.Consumer(), "fixture", out,
                    pi_checkpoints={s: None for s in exp.SEEDS}, theta_checkpoints={s: None for s in exp.SEEDS},
                    delay_manifest=self.delay(), device="cpu")
            self.assertEqual(captures.call_count, 48)
            self.assertEqual(pairs.call_count, 144)
            self.assertEqual(evaluations.call_count, 240)
            self.assertEqual(summary["theta_live_match_checks"], 144)
            self.assertEqual(summary["fits"], 6)
            self.assertFalse(summary["original_control_reuse"])
            self.assertEqual(len(json.loads((out/"paired.json").read_text())), 72)
            self.assertEqual(len(json.loads((out/"contrasts.json").read_text())["rows"]), 72)
            for net, pin in originals.values():
                self.assertEqual(tensor_sha256(net), pin["tensors_sha256"])
            for metadata in json.loads((out/"frozen-finals.json").read_text()):
                self.assertEqual(metadata["profile"], exp.PROFILE)
                self.assertEqual(metadata["mode"], "fresh-paired-six")
                self.assertEqual(metadata["initial"], metadata["rollin"])
                self.assertIn("adaptive-visual-continuation/runtime.py", metadata["source_pins"])

    def test_incomplete_collection_stops_before_any_fit(self):
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp)/"incomplete"
            with patch.object(rt.prior, "load_checkpoint", side_effect=self.pi), \
                 patch.object(exp, "load_theta", side_effect=self.theta), \
                 patch.object(rt.prior, "capture_prefixes", side_effect=rt.prior.IncompleteCohort("missing")), \
                 patch.object(exp, "train") as fit:
                with self.assertRaises(rt.prior.IncompleteCohort):
                    exp.run_comparison(fx.dataset(), fx.Consumer(), "fixture", out,
                        pi_checkpoints={s: None for s in exp.SEEDS}, theta_checkpoints={s: None for s in exp.SEEDS},
                        delay_manifest=self.delay(), device="cpu")
            fit.assert_not_called()
            self.assertEqual(json.loads((out/"stopped-before-fit.json").read_text())["fits"], 0)

    def test_finite_work_counts_shared_prefixes_and_fresh_control(self):
        b = exp.finite_bound()
        self.assertEqual((b["prefix_rollouts"], b["shared_cuts"], b["cut_labels"]), (48, 144, 288))
        self.assertEqual(b["consumer_calls_max"], 236736)
        self.assertEqual(b["counterfactual_ticks_max"], 2350080)
        self.assertEqual((b["evaluation_trajectories"], b["evaluation_ticks"]), (240, 21600))
        self.assertEqual((b["fits"], b["optimizer_updates"], b["theta_live_match_checks"]), (6, 720, 144))
        self.assertFalse(b["warmup_included"])
        self.assertEqual(b["separate_warmup_max"], 1)


class ReportingTests(unittest.TestCase):
    @staticmethod
    def measurements():
        result = []
        for split, images in (("train", range(8)), ("dev", range(8, 10)), ("test", range(10, 12))):
            for image in images:
                for variant in (0, 1):
                    arms = [("fixed-baseline", None)] + [(a, s) for s in exp.SEEDS for a in ("common-theta", "pi", "theta")]
                    for arm, seed in arms:
                        result.append(dict(split=split, image_id=image, variant=variant, arm=arm, seed=seed,
                            complete=True, mean_error=.4 if arm == "theta" else .5, mean_unknown=.2,
                            calls=2 if arm == "theta" else 1, preprocess_pixels=(2 if arm == "theta" else 1)*640*640))
        return result

    def test_all_families_and_seeds_retained_with_cost_tradeoff(self):
        report = exp.contrast_report(self.measurements())
        self.assertEqual(report["classification"], "DIRECTIONALLY_CONSISTENT_DIAGNOSTIC_GAIN")
        self.assertTrue(report["quality_cost_tradeoff"])
        self.assertEqual(report["family_denominators"], dict(train=8, dev=2, test=2))
        self.assertEqual(len(report["rows"]), 72)
        self.assertEqual([len(r["by_seed"]) for r in report["splits"]], [3, 3, 3])

    def test_one_seed_improvement_is_not_cross_seed_gain_and_missing_is_not_zero(self):
        data = self.measurements()
        for r in data:
            if r["arm"] == "theta" and r["seed"] != 47:
                r["mean_error"] = .5
        self.assertEqual(exp.contrast_report(data)["classification"], "MIXED_OR_NO_STABLE_GAIN")
        next(r for r in data if r["split"] == "test" and r["arm"] == "theta")["complete"] = False
        report = exp.contrast_report(data)
        self.assertEqual(report["classification"], "INCOMPLETE_EVALUATION")
        self.assertEqual(report["splits"][-1]["source_families"], 2)
        self.assertIsNone(report["splits"][-1]["theta_minus_pi"]["mean_error"])


if __name__ == "__main__":
    unittest.main()
