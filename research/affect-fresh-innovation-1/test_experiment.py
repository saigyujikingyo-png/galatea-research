"""Small synthetic mechanics tests; never run the registered learning profile."""
from __future__ import annotations

import copy
import importlib.util
import math
from pathlib import Path
import tempfile
import types
import unittest
from unittest.mock import patch

_spec = importlib.util.spec_from_file_location("fresh_experiment_under_test", Path(__file__).with_name("experiment.py"))
exp = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(exp)
data = exp.data
FIXTURE_FAMILY = 99000  # Not a train, dev or sealed family.


def rows():
    return [data.trajectory(FIXTURE_FAMILY, v, 0, count=12) for v in ("cache", "delayed_new")]


def tiny_plan():
    result = exp.plan()
    result.update(hiddenSize=8, epochs=2, selectionEpochs=[1, 2], batchSize=2, updatesPerArm=2)
    return result


class DataTests(unittest.TestCase):
    def test_families_are_disjoint_without_opening_sealed_rows(self):
        groups = list(map(set, data.FAMILIES.values()))
        self.assertEqual([len(g) for g in groups], [12, 6, 12])
        self.assertEqual(len(set.union(*groups)), sum(map(len, groups)))
        self.assertFalse(any(FIXTURE_FAMILY in g for g in groups))

    def test_exact_pre_switch_state_and_actual_future_control(self):
        p = data.parameters(FIXTURE_FAMILY)
        means = data.truth(FIXTURE_FAMILY, 15)
        for slot in (0, 1):
            expected = .8 + (p["initial"][slot] - .8) * math.exp(-15 / p["tau"][slot])
            self.assertAlmostEqual(means[slot], expected, places=15)
        row = data.trajectory(FIXTURE_FAMILY + 1, "fresh", 0, count=12)
        # At t=35 the current driver is .8; at t+15=50 this step family is low.
        self.assertAlmostEqual(row["currentMeans"][7][7], .1 + .8 * .8)
        self.assertAlmostEqual(row["futureMeans"][7][7], .1 + .8 * data.parameters(FIXTURE_FAMILY + 1)["low"])
        self.assertNotEqual(row["futureMeans"][7][7], row["currentMeans"][7][7])

    def test_cache_reuses_draw_and_preserves_sampling_clock(self):
        row = data.trajectory(FIXTURE_FAMILY + 2, "cache", 1, count=24)
        a, b = row["events"][8:10]
        self.assertEqual(a["values"], b["values"])
        self.assertEqual(b["ageMs"], [5000] * 16)
        self.assertEqual(row["audit"][9]["firstArrival"], [False] * 16)
        self.assertEqual(row["audit"][8]["sampledAtSeconds"], row["audit"][9]["sampledAtSeconds"])

    def test_async_has_refresh_cache_and_missing_without_forged_age(self):
        row = data.trajectory(FIXTURE_FAMILY, "async_mixed", 0, count=32)
        fresh = stale = missing = False
        for e, audit in zip(row["events"][8:], row["audit"][8:]):
            for j in range(16):
                self.assertEqual(e["ageMs"][j], (audit["timeSeconds"] - audit["sampledAtSeconds"][j]) * 1000)
                fresh |= e["mask"][j] and e["ageMs"][j] == 0
                stale |= e["mask"][j] and e["ageMs"][j] > 0
                if not e["mask"][j]:
                    missing = True
                    self.assertEqual(e["values"][j], 0.)
                    self.assertFalse(audit["firstArrival"][j])
                    self.assertGreater(e["ageMs"][j], 0)
        self.assertTrue(fresh and stale and missing)

    def test_delayed_new_is_first_delivery_of_same_past_sample(self):
        late = data.trajectory(FIXTURE_FAMILY, "delayed_new", 1, count=24)
        fresh = data.trajectory(FIXTURE_FAMILY, "fresh", 1, count=24)
        for i in range(12, 24):
            for slot in range(16):
                stamp = late["audit"][i]["sampledAtSeconds"][slot]
                self.assertTrue(late["audit"][i]["firstArrival"][slot])
                self.assertGreater(late["events"][i]["ageMs"][slot], 0)
                self.assertEqual(late["events"][i]["values"][slot], fresh["events"][stamp // 5]["values"][slot])
                self.assertGreater(stamp, late["audit"][i - 1]["sampledAtSeconds"][slot])

    def test_views_and_noise_twins_share_truth_without_sharing_binary_draws(self):
        a = data.trajectory(FIXTURE_FAMILY, "fresh", 0, count=24)
        b = data.trajectory(FIXTURE_FAMILY, "fresh", 1, count=24)
        c = data.trajectory(FIXTURE_FAMILY, "delayed_new", 0, count=24)
        self.assertEqual(a["futureMeans"], b["futureMeans"])
        self.assertEqual(a["currentMeans"], c["currentMeans"])
        self.assertEqual(a["futureMeans"], c["futureMeans"])
        self.assertTrue(any(x["values"][2] != y["values"][2] for x, y in zip(a["events"], b["events"])))
        for x, y in zip(a["events"], b["events"]):
            self.assertEqual([x["values"][j] for j in data.CONTINUOUS],
                             [y["values"][j] for j in data.CONTINUOUS])

    def test_duplicate_or_cross_split_identity_is_rejected(self):
        fake = [{"namespace": data.NAMESPACE, "family": f, "view": v, "replica": r,
                 "burnIn": data.BURN_IN, "events": [None] * data.EVENTS,
                 "currentMeans": [None] * data.EVENTS, "futureMeans": [None] * data.EVENTS}
                for f in data.FAMILIES["train"] for v in data.VIEWS for r in data.REPLICAS]
        exp.validate_rows(fake, "train")
        fake[-1] = copy.deepcopy(fake[0])
        with self.assertRaisesRegex(ValueError, "EXACT_FAMILY"):
            exp.validate_rows(fake, "train")


class BoundaryTests(unittest.TestCase):
    def test_sealed_read_requires_all_four_frozen_artifacts(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            selections = []
            for seed in exp.SEEDS:
                for arm in exp.ARMS:
                    directory = f"{seed}-{arm}"
                    (root / directory).mkdir()
                    weights = root / directory / "weights.f32le"
                    weights.write_bytes(b"synthetic-weights")
                    selections.append({"seed": seed, "arm": arm, "directory": directory,
                                       "weightsSha256": exp.sha(weights)})
            for n, items in enumerate((selections[:3], selections, selections)):
                sp = root / f"selection-{n}.json"
                exp.write(sp, {"sourcePin": exp.source_pin(), "testOpened": False, "selections": items})
                if n == 2:
                    (root / selections[0]["directory"] / "weights.f32le").write_bytes(b"changed")
                with patch.object(exp, "open_split", return_value=["sealed"]) as reader:
                    if n == 1:
                        self.assertEqual(exp.open_test(None, None, sp, exp.sha(sp)), ["sealed"])
                        reader.assert_called_once_with(None, None, "test")
                    else:
                        with self.assertRaises(ValueError):
                            exp.open_test(None, None, sp, exp.sha(sp))
                        reader.assert_not_called()

    def test_direction_requires_both_seeds_and_tradeoff_is_retained(self):
        result = {}
        for seed in exp.SEEDS:
            for arm in exp.ARMS:
                value = 1. if arm == "oldJ" else .9
                result[f"{seed}-{arm}"] = {
                    "byView": {v: {m: value for m in exp.METRICS} for v in data.VIEWS},
                    "byFamily": [{"family": FIXTURE_FAMILY, "view": v, **{m: value for m in exp.METRICS}}
                                 for v in sorted(data.VIEWS)]}
        baseline = exp.compare(result)
        self.assertTrue(baseline["scopeDirectionalBenefit"] and baseline["overallCompatible"])
        result[f"{exp.SEEDS[1]}-freshOnly"]["byView"]["delayed_new"]["futureMse"] = 1.06
        changed = exp.compare(result)
        self.assertTrue(changed["scopeDirectionalBenefit"])
        self.assertEqual(changed["decision"], "TRADEOFF")
        self.assertEqual(changed["qualityAcceptance"], "NOT_ESTABLISHED")
        result[f"{exp.SEEDS[1]}-freshOnly"]["byView"]["cache"]["futureMse"] = 1.1
        self.assertFalse(exp.compare(result)["scopeDirectionalBenefit"])

    def test_zero_baseline_has_no_hidden_floor(self):
        result = {f"{s}-{a}": {"byView": {v: {m: 0. for m in exp.METRICS} for v in data.VIEWS},
                              "byFamily": []} for s in exp.SEEDS for a in exp.ARMS}
        result[f"{exp.SEEDS[0]}-freshOnly"]["byView"]["fresh"]["futureMse"] = 1e-12
        self.assertFalse(exp.compare(result)["overallCompatible"])

    def test_failed_run_writes_active_counters_and_never_opens_test(self):
        def fail(*args):
            progress = args[-1]
            progress.update(phase="optimizer", actual={"optimizerAttempts": 1, "updates": 0,
                                                       "optimizerInFlight": True, "eventExposures": 24})
            raise RuntimeError("synthetic active fit")
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            args = types.SimpleNamespace(source_pin=exp.source_pin(), output=str(root),
                                         manifest="unused", manifest_sha="synthetic")
            with patch.object(exp, "check_temp", return_value=temp), \
                 patch.object(exp, "new_output", return_value=root), \
                 patch.object(exp, "load_manifest", return_value=(None, {})), \
                 patch.object(exp, "open_split", return_value=rows()), \
                 patch.object(exp, "open_test") as sealed, \
                 patch.object(exp, "train_arm", side_effect=fail):
                with self.assertRaisesRegex(RuntimeError, "synthetic active fit"):
                    exp.run(args)
                sealed.assert_not_called()
            result = exp.read(root / "result.json")
            self.assertEqual(result["status"], "INCOMPLETE_NOT_ACCEPTED")
            self.assertEqual(result["activeFit"]["phase"], "optimizer")
            self.assertTrue(result["activeFit"]["actual"]["optimizerInFlight"])
            self.assertEqual(result["activeFit"]["actual"]["updates"], 0)
            self.assertEqual(result["activeFit"]["actual"]["eventExposures"], 24)
            self.assertEqual(result["completedFits"], [])

    def test_expired_budget_stops_without_shortened_success(self):
        with self.assertRaises(TimeoutError):
            exp.Deadline(0).check()


class TorchTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.k = exp.kernel()

    def test_labels_and_audit_do_not_enter_input(self):
        original = rows()
        changed = copy.deepcopy(original)
        for row in changed:
            row["currentMeans"] = [[.123] * 16 for _ in row["events"]]
            row["futureMeans"] = [[.987] * 16 for _ in row["events"]]
            row["audit"] = [{"notAnInput": True}]
        a, b = exp.pack(original), exp.pack(changed)
        self.assertTrue(self.k.torch.equal(a[0], b[0]) and self.k.torch.equal(a[1], b[1]))
        self.assertFalse(self.k.torch.equal(a[2], b[2]))

    def test_paired_tiny_updates_counts_gradients_selection_and_reload(self):
        self.k.torch.manual_seed(123)
        initial = self.k.snapshot(exp.make_model("oldJ", 8))
        sample = rows()
        counts = []
        with tempfile.TemporaryDirectory() as temp:
            for arm in exp.ARMS:
                progress = {}
                # Equal dev values exercise the predeclared earliest-tie rule.
                with patch.object(exp, "score", return_value={"futureMse": 1.}):
                    receipt = exp.train_arm(123, arm, initial, sample, sample, tiny_plan(),
                                            Path(temp), exp.Deadline(30), progress)
                counts.append(receipt["actual"])
                self.assertEqual(receipt["actual"], {"updates": 2, "optimizerAttempts": 2,
                    "optimizerInFlight": False, "trajectoryExposures": 4, "eventExposures": 48, "lossFrames": 16})
                self.assertEqual(receipt["selectedEpoch"], 1)
                self.assertEqual(receipt["initialTensorPin"], exp.tensor_pin(initial))
                self.assertNotEqual(receipt["finalTensorPin"], receipt["initialTensorPin"])
                self.assertIn("innovation_K", receipt["gradientNamesEverNonzero"])
                self.assertEqual(progress["phase"], "completed")
                loaded = exp.load_selected(Path(temp), receipt)
                self.assertEqual(exp.tensor_pin(loaded.export_tensors()), receipt["selectedTensorPin"])
            self.assertEqual(counts[0], counts[1])

    def test_optimizer_exception_preserves_attempt_and_exposure(self):
        self.k.torch.manual_seed(321)
        initial = self.k.snapshot(exp.make_model("oldJ", 8))
        progress = {}
        with tempfile.TemporaryDirectory() as temp, \
             patch.object(exp, "score", return_value={"futureMse": 1.}), \
             patch.object(self.k.torch.optim.Adam, "step", side_effect=RuntimeError("synthetic optimizer fault")):
            with self.assertRaisesRegex(RuntimeError, "synthetic optimizer fault"):
                exp.train_arm(321, "oldJ", initial, rows(), rows(), tiny_plan(),
                              Path(temp), exp.Deadline(30), progress)
        self.assertEqual(progress["phase"], "optimizer")
        self.assertEqual(progress["actual"]["updates"], 0)
        self.assertEqual(progress["actual"]["optimizerAttempts"], 1)
        self.assertTrue(progress["actual"]["optimizerInFlight"])
        self.assertEqual(progress["actual"]["eventExposures"], 24)
        self.assertEqual(progress["actual"]["lossFrames"], 8)


if __name__ == "__main__":
    unittest.main()
