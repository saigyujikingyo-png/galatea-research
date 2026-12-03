"""Small synthetic mechanics tests; never run the registered learning profile."""
from __future__ import annotations

import copy
import importlib.util
import math
import os
import subprocess
import sys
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
    return [data.trajectory(FIXTURE_FAMILY, v, 0, count=16) for v in ("noisy_async", "noisy_delayed")]


def tiny_plan():
    result = exp.plan()
    result.update(hiddenSize=8, epochs=2, selectionSteps=[1, 2], batchSize=2, updatesPerArm=2)
    return result


def comparison_fixture(overrides=None):
    overrides = overrides or {}
    values = {"oldJ": 1., "freshOnly": 1.1, "U_fixed": 1., "U_learn": .9, "A_fixed": .9, "A_learn": .8}
    result = {}
    for seed in exp.SEEDS:
        for arm in exp.ARMS:
            by_view = {v: {m: overrides.get((seed, arm, v), values[arm]) for m in exp.METRICS}
                       for v in data.VIEWS}
            result[f"{seed}-{arm}"] = {"byView": by_view,
                "byFamily": [{"family": FIXTURE_FAMILY, "view": v, **by_view[v]} for v in sorted(data.VIEWS)]}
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

    def test_delayed_new_is_first_delivery_and_reorders_without_collisions(self):
        late = data.trajectory(FIXTURE_FAMILY, "delayed_new", 1, count=24)
        fresh = data.trajectory(FIXTURE_FAMILY, "fresh", 1, count=24)
        seen = [set() for _ in range(16)]
        reordered = 0
        for i in range(24):
            for slot in range(16):
                stamp = late["audit"][i]["sampledAtSeconds"][slot]
                if late["audit"][i]["firstArrival"][slot]:
                    self.assertNotIn(stamp, seen[slot])
                    self.assertEqual(late["events"][i]["values"][slot], fresh["events"][stamp // 5]["values"][slot])
                    expected_reorder = bool(seen[slot]) and stamp < max(seen[slot])
                    self.assertEqual(late["audit"][i]["reorderedFirstArrival"][slot], expected_reorder)
                    reordered += int(expected_reorder)
                    seen[slot].add(stamp)
                else:
                    self.assertIn(stamp, seen[slot])
        self.assertGreater(reordered, 0)
        self.assertEqual(data.delayed_arrival(FIXTURE_FAMILY, 0, 11), 50)
        self.assertEqual(data.delayed_arrival(FIXTURE_FAMILY, 0, 12), 40)

    def test_continuous_noise_is_bounded_unclipped_and_cache_stable(self):
        for exact, noisy in (("async_mixed", "noisy_async"), ("delayed_new", "noisy_delayed")):
            a = data.trajectory(FIXTURE_FAMILY, exact, 0, count=32)
            b = data.trajectory(FIXTURE_FAMILY, noisy, 0, count=32)
            self.assertEqual(a["audit"], b["audit"])
            seen = {}
            for x, y, audit in zip(a["events"], b["events"], b["audit"]):
                for slot in range(16):
                    if not y["mask"][slot]:
                        self.assertEqual(y["values"][slot], 0)
                        continue
                    if slot in data.BINARY:
                        self.assertEqual(x["values"][slot], y["values"][slot])
                    else:
                        scale = .5 if slot in data.SIGNED else 1.
                        delta = (y["values"][slot] - x["values"][slot]) * scale
                        amplitude = (.02, .08)[(int(audit["sampledAtSeconds"][slot] // 80) + FIXTURE_FAMILY) % 2]
                        self.assertLessEqual(abs(delta), amplitude + 1e-15)
                        self.assertNotEqual(delta, 0.)
                    key = (slot, audit["sampledAtSeconds"][slot])
                    if key in seen:
                        self.assertEqual(seen[key], y["values"][slot])
                    seen[key] = y["values"][slot]
            self.assertEqual(a["currentMeans"], b["currentMeans"])
            self.assertEqual(a["futureMeans"], b["futureMeans"])

    def test_margin_failure_does_not_silently_clip(self):
        with patch.object(data, "truth", return_value=[.001] * 16):
            with self.assertRaisesRegex(ValueError, "NOISE_MARGIN"):
                data.observed_value(FIXTURE_FAMILY, 0, 0, 0, True)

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
    def test_sealed_read_requires_all_thirty_frozen_artifacts(self):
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
            for n, items in enumerate((selections[:-1], selections, selections)):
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

    def test_two_primary_contrasts_and_all_five_directions(self):
        result = comparison_fixture()
        answer = exp.compare(result)
        self.assertTrue(answer["scopeDirectionalBenefit"] and answer["overallCompatible"])
        self.assertEqual(answer["alignment"]["seedsImproved"], 5)
        # One seed loses alignment while gain still improves; no overall benefit.
        result = comparison_fixture({(exp.SEEDS[-1], "U_learn", v): .7
                                     for v in ("delayed_new", "noisy_delayed")})
        answer = exp.compare(result)
        self.assertFalse(answer["alignment"]["directionalBenefit"])
        self.assertTrue(answer["conditionalGain"]["directionalBenefit"])
        self.assertEqual(answer["decision"], "NO_BENEFIT")
        # Compatibility cannot be hidden by positive main contrasts.
        result = comparison_fixture({(exp.SEEDS[0], "A_learn", "fresh"): 1.06})
        answer = exp.compare(result)
        self.assertEqual(answer["decision"], "TRADEOFF")
        self.assertEqual(answer["qualityAcceptance"], "NOT_ESTABLISHED")

    def test_zero_baseline_has_no_hidden_floor(self):
        result = comparison_fixture({(s, "oldJ", "fresh"): 0. for s in exp.SEEDS})
        self.assertFalse(exp.compare(result)["overallCompatible"])

    def test_failed_run_writes_active_counters_and_never_opens_test(self):
        def fail(*args):
            progress = args[-1]
            progress.update(phase="optimizer", actual={"optimizerAttempts": 1, "updates": 0,
                                                       "optimizerInFlight": True, "eventExposures": 32})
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
            self.assertEqual(result["activeFit"]["actual"]["eventExposures"], 32)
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
            row["futureControlChanged"] = [True] * len(row["events"])
            row["quiet"] = []
        a, b = exp.pack(original), exp.pack(changed)
        self.assertTrue(all(self.k.torch.equal(a[i], b[i]) for i in (0, 1, 4)))
        self.assertFalse(self.k.torch.equal(a[2], b[2]))

    def test_six_paired_tiny_fits_counts_capacity_selection_and_reload(self):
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
                for key, expected in {"updates": 2, "optimizerAttempts": 2, "optimizerInFlight": False,
                                      "trajectoryExposures": 4, "eventExposures": 64, "lossFrames": 32}.items():
                    self.assertEqual(receipt["actual"][key], expected)
                self.assertEqual(receipt["parameters"], 1076 if arm.endswith("_learn") else 1024)
                self.assertEqual(receipt["selectedUpdate"], 1)
                self.assertEqual(receipt["initialCommonTensorPin"], exp.tensor_pin(initial))
                self.assertNotEqual(receipt["finalTensorPin"], receipt["initialFullTensorPin"])
                self.assertIn("innovation_K", receipt["gradientNamesEverNonzero"])
                self.assertEqual(progress["phase"], "completed")
                loaded = exp.load_selected(Path(temp), receipt)
                self.assertEqual(exp.tensor_pin(loaded.export_tensors()), receipt["selectedTensorPin"])
            self.assertEqual(counts[0], counts[1])
            self.assertTrue(all(c["diagnostics"] == counts[2]["diagnostics"] for c in counts[2:]))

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
        self.assertEqual(progress["actual"]["eventExposures"], 32)
        self.assertEqual(progress["actual"]["lossFrames"], 16)


    def test_observed_diagnostics_match_samples_and_quiet_clones_do_not_accumulate(self):
        sample = [data.trajectory(FIXTURE_FAMILY, v, 0, count=24) for v in data.VIEWS]
        expected = data.coverage(sample)
        k = self.k
        with k.torch.no_grad():
            for arm in exp.FACTOR_ARMS:
                model = exp.make_model(arm, 8)
                packed = exp.pack(sample)
                current, future, probes, diagnostics = exp.roll(model, packed, exp.Deadline(30), quiet=True)
                actual = dict(zip(exp.aligned_kernel().DIAGNOSTIC_NAMES, diagnostics.sum(0).tolist()))
                self.assertEqual(actual["new_samples"], sum(c["firstFresh"] + c["firstDelayed"] for c in expected.values()))
                self.assertEqual(actual["delayed_new_samples"], sum(c["firstDelayed"] for c in expected.values()))
                self.assertEqual(actual["reordered_new_samples"], sum(c["reorderedFirst"] for c in expected.values()))
                self.assertEqual(actual["duplicate_samples"], sum(c["repeatedKnown"] for c in expected.values()))
                self.assertEqual(actual["off_grid_samples"], 0)
                self.assertEqual(actual["out_of_window_samples"], 0)
                # A quiet +15s current head equals that anchor's +15s forecast.
                self.assertTrue(k.torch.allclose(probes[15][1], future[15], atol=1e-7, rtol=0))
                c2, f2, _, _ = exp.roll(model, packed, exp.Deadline(30))
                self.assertTrue(k.torch.equal(current, c2) and k.torch.equal(future, f2))


class ColdProcessTests(unittest.TestCase):
    def test_actual_owned_child_pid_and_settlement(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            env = os.environ.copy()
            executable = sys.executable
            if os.name == "nt":
                executable = sys._base_executable
                env["__PYVENV_LAUNCHER__"] = sys.executable
            code = "import os,pathlib,sys; pathlib.Path(sys.argv[1]).write_text(str(os.getpid()))"
            receipt = exp.run_cold_child([executable, "-B", "-c", code, str(root / "pid.txt")],
                                        env, root, exp.Deadline(15))
            self.assertEqual(receipt["pid"], int((root / "pid.txt").read_text()))
            self.assertEqual(receipt["returncode"], 0)
            self.assertTrue(receipt["settled"])
            self.assertFalse(receipt["ownedKillRequested"])

    def test_timeout_targets_only_the_owned_handle_and_retains_receipt(self):
        class Child:
            pid, returncode, kills = 12345, None, 0
            def wait(self, timeout):
                if self.returncode is None:
                    raise subprocess.TimeoutExpired("synthetic", timeout)
                return self.returncode
            def kill(self):
                self.kills += 1
                self.returncode = -9
            def poll(self):
                return self.returncode
        child = Child()
        with tempfile.TemporaryDirectory() as temp, patch.object(exp.subprocess, "Popen", return_value=child):
            with self.assertRaises(TimeoutError):
                exp.run_cold_child(["synthetic-owned-only"], {}, Path(temp), exp.Deadline(10))
            receipt = exp.read(Path(temp) / "cold-process.json")
            self.assertTrue(receipt["timeout"] and receipt["settled"])
            self.assertEqual(child.kills, 1)
            self.assertEqual(receipt["returncode"], -9)


if __name__ == "__main__":
    unittest.main()
