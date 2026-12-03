"""Deterministic numpy mechanisms; these tests never train or construct torch.

The separately explicit micro command owns the four authorized optimizer calls.
"""
from copy import deepcopy
from dataclasses import replace
import hashlib
import json
import os
from pathlib import Path
from types import SimpleNamespace
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import Mock, patch

import numpy as np
import reconstruct as base
import conditional_diffusion as core


class DiffusionMath(unittest.TestCase):
    def test_schedule_full_product_and_terminal_prior(self):
        abar, alpha = core.schedule()
        self.assertEqual(abar[0], 1)
        self.assertEqual(abar[-1], 0)
        self.assertTrue(np.all(np.diff(abar) < 0))
        for k in (2, 3, 8):
            product = np.eye(k)
            for t in range(1, 17):
                matrix = core.transition(k, t)
                np.testing.assert_allclose(matrix.sum(1), 1, atol=1e-15)
                self.assertTrue((matrix >= 0).all())
                product = product @ matrix
                np.testing.assert_allclose(product, abar[t]*np.eye(k)+(1-abar[t])/k, atol=1e-15)
            np.testing.assert_allclose(product, np.full((k, k), 1/k), atol=1e-15)

    def test_true_posterior_matches_enumerated_bayes(self):
        abar, _ = core.schedule()
        for k in (2, 4, 8):
            for t in (1, 4, 9, 16):
                qt = core.transition(k, t)
                prior = abar[t-1]*np.eye(k)+(1-abar[t-1])/k
                for truth in range(k):
                    for noisy in range(k):
                        p = core.reverse_probabilities(np.eye(k)[truth:truth+1], np.array([noisy]),
                                                        np.array([t]), exact_posterior=True)[0]
                        joint = np.array([prior[truth, previous]*qt[previous, noisy] for previous in range(k)])
                        np.testing.assert_allclose(p, joint/joint.sum(), atol=1e-14)

    def test_joint_mixture_is_not_posterior_mixture(self):
        p0, k, t, noisy = np.array([.1, .2, .7]), 3, 7, 1
        abar, _ = core.schedule()
        qt = core.transition(k, t)
        prev = abar[t-1]*np.eye(k)+(1-abar[t-1])/k
        joint = sum(p0[x0]*prev[x0]*qt[:, noisy] for x0 in range(k))
        actual = core.reverse_probabilities(p0[None], np.array([noisy]), np.array([t]))[0]
        np.testing.assert_allclose(actual, joint/joint.sum(), atol=1e-14)
        wrong = sum(p0[x0]*core.reverse_probabilities(np.eye(k)[x0:x0+1], np.array([noisy]),
                    np.array([t]), exact_posterior=True)[0] for x0 in range(k))
        self.assertGreater(float(np.abs(actual-wrong).max()), .001)
        np.testing.assert_array_equal(core.reverse_probabilities(p0[None], np.array([noisy]), np.array([1])), p0[None])

    def test_frozen_architecture_mac_and_state_arithmetic(self):
        schema = base.synthetic_schema()
        self.assertEqual(core.planned_parameters(schema), 177028)
        self.assertEqual(base.planned_parameters(schema, "mlp"), 177044)
        self.assertEqual(core.forward_macs(schema), 176272)
        self.assertLess(core.planned_parameters(schema)*4, base.MODEL_STATE_CAP_BYTES)
        with self.assertRaises(ValueError):
            core.DiffusionConfig(steps=8)

    def test_hidden_payload_never_enters_visible_encoding(self):
        schema = base.synthetic_schema()
        ex = base.make_examples()[0]
        mask = {v.key: v.key == "shape" for v in schema.fields}
        visible = base.encode(ex.values, mask, ex.cues, schema)
        class Poison:
            def __str__(self):
                raise AssertionError("hidden payload was touched")
        changed = {v.key: ex.values[v.key] if mask[v.key] else Poison() for v in schema.fields}
        np.testing.assert_array_equal(base.encode(changed, mask, ex.cues, schema), visible)
        observed, flags = core._field_observations(visible[None], schema)
        self.assertEqual(flags.tolist(), [[True, False, False, False, False, False]])

    def test_numpy_import_has_no_torch_construction(self):
        code = "import sys; import conditional_diffusion; assert 'torch' not in sys.modules"
        env = dict(os.environ, PYTHONDONTWRITEBYTECODE="1")
        proc = subprocess.run([sys.executable, "-B", "-c", code], cwd=Path(__file__).resolve().parent,
                              env=env, text=True, capture_output=True, timeout=30)
        self.assertEqual(proc.returncode, 0, proc.stderr)


def tiny():
    schema = base.Schema("hopfield-mechanism/v1", (base.Variable("a", ("x", "y")),
                         base.Variable("detail", ("d0", "d1"))), ())
    mask = {"a": True, "detail": False}
    x = base.encode({"a": "x"}, mask, {}, schema)
    return schema, x, mask


class HopfieldAndInterface(unittest.TestCase):
    def test_irreducible_detail_ties_and_clamps(self):
        schema, x, mask = tiny()
        model = core.HopfieldPredictor(schema, np.stack([x, x]), np.array([[0, 0], [0, 1]]))
        prediction = model.predict_batch(x[None])
        np.testing.assert_allclose(prediction.probabilities, [[1, 0, .5, .5]], atol=1e-15)
        self.assertEqual(model.cost["training_steps"], 0)
        self.assertEqual(model.cost["associative_sample_updates"], 8)
        selected = base.CalibrationProfile(model.model_id, schema.fingerprint, "DEV_SELECTED", 1, .5)
        output = base.reconstruct({"a": "x"}, mask, {}, schema, model, [{"id": "s", "revision": 2}], profile=selected)
        self.assertEqual(output["fields"][0]["value"], "x")
        self.assertIsNone(output["fields"][1]["value"])

    def test_hopfield_artifact_exact_identity_and_tampering(self):
        schema, x, _ = tiny()
        model = core.HopfieldPredictor(schema, np.stack([x, x]), np.array([[0, 0], [0, 1]]))
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory)/"bank.npz"
            evidence = core.save_artifact(path, model)
            loaded, _ = core.load_artifact(path, evidence["sha256"])
            np.testing.assert_array_equal(model.predict_batch(x[None]).probabilities,
                                          loaded.predict_batch(x[None]).probabilities)
            self.assertEqual(model.model_id, loaded.model_id)
            with self.assertRaises(ValueError):
                core.load_artifact(path, "0"*64)
            with self.assertRaises(FileExistsError):
                core.save_artifact(path, model)

    def test_request_rejects_extra_gold_and_binds_versions(self):
        schema, x, mask = tiny()
        model = core.HopfieldPredictor(schema, x[None], np.array([[0, 1]]))
        profile = base.CalibrationProfile(model.model_id, schema.fingerprint, "DEV_SELECTED", 1, .8)
        request = dict(format=core.REQUEST_FORMAT, query_id="q", observed_values={"a": "x"},
                       observed_mask=mask, cue_values={}, evidence_refs=[{"id": "s", "revision": 3}],
                       expected_model_id=model.model_id, expected_profile_id=profile.profile_id)
        output = core.reconstruct_request(request, model, profile)
        self.assertEqual(output["fields"][1]["basis"], "inference")
        self.assertEqual(output["semantics"], "CONDITIONAL_INFERENCE_NOT_FACT")
        self.assertEqual(output["source_refs"], request["evidence_refs"])
        for key, value in (("gold", {}), ("family", "family"), ("expected_model_id", "stale"),
                           ("expected_profile_id", "stale")):
            with self.assertRaises(ValueError):
                core.reconstruct_request({**request, key: value}, model, profile)
        unknown = core.reconstruct_request({**request, "evidence_refs": []}, model, profile)
        self.assertEqual(unknown["fields"][1]["reason"], "no_evidence_refs")
        empty = core.reconstruct_request({**request, "observed_mask": {"a": False, "detail": False}}, model, profile)
        self.assertTrue(all(f["reason"] == "no_original_observations" for f in empty["fields"]))

    def test_shared_dataset_splits_and_irreducible_replicas(self):
        examples = base.make_examples()
        families = {s: {e.family for e in examples if e.split == s} for s in ("train", "dev", "validation")}
        self.assertFalse(families["train"] & families["dev"])
        self.assertFalse(families["train"] & families["validation"])
        self.assertFalse(families["dev"] & families["validation"])
        for family in families["validation"]:
            rows = [e for e in examples if e.family == family]
            self.assertEqual({e.values["inscription"] for e in rows}, {f"i{i}" for i in range(8)})
            self.assertTrue(all(e.cues == rows[0].cues for e in rows))


class BudgetMechanisms(unittest.TestCase):
    def test_failure_receipt_retains_completed_and_pending_updates(self):
        import conditional_diffusion_experiment as runner
        def fail_after_seven(kind, examples, schema, seed, guard):
            guard.cost = {"training_steps": 7, "sample_exposures": 448}
            guard.pending = {"optimizer_step": 8, "sample_exposures": 64}
            raise TimeoutError("synthetic deadline")
        fake_torch = SimpleNamespace(set_num_threads=Mock(), set_num_interop_threads=Mock(),
                                     get_num_threads=lambda: 2, __version__="synthetic-no-neural-runtime")
        with tempfile.TemporaryDirectory() as directory:
            parent = Path(directory)
            (parent/"mlp").mkdir()
            runner.write_json(parent/"plan.json", dict(seed=17, arms=list(runner.ARMS), budget=runner.BUDGET,
                                                       source_pins={"fixture": "pin"}))
            with patch.object(runner, "source_pins", return_value={"fixture": "pin"}), patch.object(runner.base, "_torch", return_value=fake_torch), patch.object(runner.base, "make_cases", return_value=[]), patch.object(runner, "fit_arm", side_effect=fail_after_seven), patch.object(runner.traceback, "print_exc"):
                self.assertEqual(runner.arm(parent/"mlp", "mlp", 17), 1)
            failure = json.loads((parent/"mlp"/"failure.json").read_text())
            self.assertEqual(failure["updates_completed"], 7)
            self.assertEqual(failure["pending"]["optimizer_step"], 8)

    def test_dense_count_tracks_actual_batch_lengths(self):
        import conditional_diffusion_experiment as runner
        model = SimpleNamespace(cost={}, network=Mock())
        runner.count_dense_forwards(model)
        hook = model.network.register_forward_hook.call_args.args[0]
        hook(None, (np.zeros((64, 55)),), None)
        hook(None, (np.zeros((3, 55)),), None)
        hook(None, (np.zeros((1, 55)),), None)
        self.assertEqual(model.cost, {"forward_calls": 3, "forward_sample_calls": 68})

    def test_owned_timeout_settles_windows_process_tree(self):
        import conditional_diffusion_experiment as runner
        child = Mock(pid=12345)
        child.poll.return_value = None
        with patch.object(runner.os, "name", "nt"), patch.object(runner.time, "perf_counter", return_value=0.), patch.object(runner.subprocess, "run", return_value=Mock(returncode=0)) as stop:
            runner.stop_owned_child(child, 15.)
            self.assertEqual(stop.call_args.args[0], ["taskkill", "/PID", "12345", "/T", "/F"])
            child.wait.assert_called_once_with(timeout=15)
            child.kill.assert_not_called()
        child.reset_mock()
        child.poll.return_value = 0
        with patch.object(runner.subprocess, "run") as stop:
            runner.stop_owned_child(child, 15.)
            stop.assert_not_called()

    def test_unknown_stop_is_distinct_from_initial_timeout(self):
        import conditional_diffusion_experiment as runner
        child = Mock(pid=12345)
        child.poll.return_value = None
        child.wait.side_effect = subprocess.TimeoutExpired("synthetic-owned-child", 15)
        with patch.object(runner.os, "name", "nt"), patch.object(runner.time, "perf_counter", return_value=0.), patch.object(runner.subprocess, "run", return_value=Mock(returncode=0)):
            with self.assertRaises(runner.OwnedProcessStopUnknown):
                runner.stop_owned_child(child, 15.)

    def test_unknown_stop_prevents_later_arm_or_cold_dispatch(self):
        import conditional_diffusion_experiment as runner
        child = Mock(pid=12345, returncode=None)
        child.poll.return_value = None
        child.wait.side_effect = subprocess.TimeoutExpired("synthetic-owned-child", 15)
        with tempfile.TemporaryDirectory() as directory:
            with patch.object(runner, "prepared", return_value=Path(directory)), patch.object(runner, "source_pins", return_value={"fixture": "pin"}), patch.object(runner.time, "perf_counter", return_value=0.), patch.object(runner.subprocess, "Popen", return_value=child) as launch, patch.object(runner, "stop_owned_child", side_effect=runner.OwnedProcessStopUnknown("synthetic stop unknown")):
                self.assertEqual(runner.experiment(directory, 17), 1)
                self.assertEqual(launch.call_count, 1)
            summary = json.loads((Path(directory)/"summary.json").read_text())
            self.assertEqual(summary["process_settlement"], "UNKNOWN_STOP_NO_MORE_DISPATCH")
            self.assertEqual(summary["receipts"][1]["result"], "NOT_RUN_PRIOR_PROCESS_UNSETTLED")

    def test_parent_reserves_cleanup_inside_arm_envelope(self):
        import conditional_diffusion_experiment as runner
        child = Mock(pid=12345, returncode=1)
        with tempfile.TemporaryDirectory() as directory:
            with patch.object(runner, "prepared", return_value=Path(directory)), patch.object(runner, "source_pins", return_value={"fixture": "pin"}), patch.object(runner.time, "perf_counter", return_value=0.), patch.object(runner.subprocess, "Popen", return_value=child):
                self.assertEqual(runner.experiment(directory, 17), 1)
            self.assertEqual(child.wait.call_args.kwargs["timeout"], 195.)

    def test_cold_unknown_stop_prevents_next_cold_child(self):
        import conditional_diffusion_experiment as runner
        launched = []
        def fake_launch(command, **kwargs):
            launched.append(command)
            child = Mock(pid=12345+len(launched), returncode=0)
            if "_arm" in command:
                folder = Path(command[command.index("--directory")+1])
                runner.write_json(folder/"worker-ready.json", {"worker_pid": 20000+len(launched)})
                runner.write_json(folder/"result.json", {"artifact": {"filename": "fake.npz", "sha256": "fixture"},
                                                        "cost": {"stream_sha256": "same-fixture-stream"}})
                runner.write_json(folder/"validation.json", {"metrics": {"total": {"all": {}}, "field": {}}, "cost": {}})
                child.wait.return_value = 0
            else:
                child.returncode = None
                child.wait.side_effect = subprocess.TimeoutExpired("synthetic-cold", 70)
            return child
        with tempfile.TemporaryDirectory() as directory:
            with patch.object(runner, "prepared", return_value=Path(directory)), patch.object(runner, "source_pins", return_value={"fixture": "pin"}), patch.object(runner.time, "perf_counter", return_value=0.), patch.object(runner.subprocess, "Popen", side_effect=fake_launch), patch.object(runner, "stop_owned_child", side_effect=runner.OwnedProcessStopUnknown("synthetic cold stop unknown")):
                self.assertEqual(runner.experiment(directory, 17), 1)
            self.assertEqual(len(launched), 5)
            summary = json.loads((Path(directory)/"summary.json").read_text())
            self.assertEqual(summary["receipts"][0]["cold_reload"], "UNKNOWN_PROCESS_SETTLEMENT")
            self.assertEqual(summary["receipts"][1]["cold_reload"], "NOT_RUN_PRIOR_PROCESS_UNSETTLED")

    def test_cold_launch_time_reduces_wait_and_settled_timeout_keeps_pid(self):
        import conditional_diffusion_experiment as runner
        clock = [0.]
        cold_children = []
        def fake_launch(command, **kwargs):
            child = Mock(pid=12345+len(cold_children), returncode=0)
            if "_arm" in command:
                folder = Path(command[command.index("--directory")+1])
                runner.write_json(folder/"worker-ready.json", {"worker_pid": 21000})
                runner.write_json(folder/"result.json", {"artifact": {"filename": "fake.npz", "sha256": "fixture"},
                                                        "cost": {"stream_sha256": "same-fixture-stream"}})
                runner.write_json(folder/"validation.json", {"metrics": {"total": {"all": {}}, "field": {}}, "cost": {}})
                child.wait.return_value = 0
            else:
                cold_children.append(child)
                clock[0] += 31.
                child.wait.side_effect = subprocess.TimeoutExpired("synthetic-cold", 39)
            return child
        def settled(child, deadline):
            child.returncode = -1
        with tempfile.TemporaryDirectory() as directory:
            with patch.object(runner, "prepared", return_value=Path(directory)), patch.object(runner, "source_pins", return_value={"fixture": "pin"}), patch.object(runner.time, "perf_counter", side_effect=lambda: clock[0]), patch.object(runner.subprocess, "Popen", side_effect=fake_launch), patch.object(runner, "stop_owned_child", side_effect=settled):
                self.assertEqual(runner.experiment(directory, 17), 1)
            self.assertEqual(cold_children[0].wait.call_args.kwargs["timeout"], 39.)
            receipt = json.loads((Path(directory)/"nearest"/"cold-process.json").read_text())
            self.assertEqual(receipt["cold_reload"], "FAILED_TIMEOUT")
            self.assertEqual(receipt["cold_launcher_pid"], 12345)
            self.assertEqual(receipt["cold_returncode"], -1)
            self.assertEqual(receipt["cold_settlement"], "SETTLED")
            self.assertIsNone(receipt["cold_worker_pid"])

    def test_guard_training_cutoff_keeps_pending_operation(self):
        import conditional_diffusion_experiment as runner
        with tempfile.TemporaryDirectory() as directory:
            with patch.object(runner.time, "perf_counter", side_effect=[0., 0., 120.001]), patch.object(runner, "peak_rss", return_value=1024):
                guard = runner.Guard(Path(directory))
                guard("training", {"training_steps": 0, "sample_exposures": 0})
                guard.pending = {"optimizer_step": 1}
                with self.assertRaisesRegex(TimeoutError, "TRAINING"):
                    guard("training")
                self.assertEqual(guard.cost["training_steps"], 0)
                self.assertEqual(guard.pending, {"optimizer_step": 1})
            rows = (Path(directory)/"progress.jsonl").read_text().splitlines()
            self.assertEqual(len(rows), 1)

    def test_guard_rss_and_arm_cutoffs(self):
        import conditional_diffusion_experiment as runner
        with tempfile.TemporaryDirectory() as directory:
            with patch.object(runner.time, "perf_counter", side_effect=[0., 225.001]), patch.object(runner, "peak_rss", return_value=1024):
                guard = runner.Guard(Path(directory))
                with self.assertRaisesRegex(TimeoutError, "ARM"):
                    guard("evaluation")
            with patch.object(runner.time, "perf_counter", return_value=0.), patch.object(runner, "peak_rss", return_value=2*1024**3+1):
                guard = runner.Guard(Path(directory))
                with self.assertRaisesRegex(RuntimeError, "RSS"):
                    guard("prepared")


if __name__ == "__main__":
    unittest.main()
