"""Synthetic engineering checks; no real corpus or sealed test is opened.

Default checks do not call backward/optimizer. Optimizer acceptance is opt-in
with AFFECT_N1_EDGE_TEST_CONFIG + AFFECT_N1_EDGE_TEST_CONFIG_SHA256, and validates
the explicit RTX PRO 4000 target before running any training step.
"""
import copy
import hashlib
import importlib.util
import json
import math
import os
from pathlib import Path
import struct
import subprocess
import tempfile
import unittest
from unittest.mock import patch

import torch

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
spec = importlib.util.spec_from_file_location("n1_training", HERE/"train.py")
n1 = importlib.util.module_from_spec(spec)
spec.loader.exec_module(n1)


def label(y=None, status="unknown", target=None):
    return {"y": y, "status": status, "targetRef": target}


def fixture(scene_id="scene0", family_id="family0", points=3):
    events, readouts = [], []
    for i in range(points):
        events.append({"recordRef": "event%d" % i, "kind": "addressed", "tMs": i*1000,
                       "values": {"arousal": 0.25 + 0.25*(i % 2)}})
        readouts.append({"asOfMs": i*1000, "phase": "original",
                         "labels": {h: label(i % 2, "known", "future%d" % i) for h in n1.HEADS}})
    return {"sceneId": scene_id, "familyId": family_id, "startMs": 0,
            "endMs": (points-1)*1000, "events": events, "points": readouts}


def write(path, value):
    n1.write_json(path, value)
    return n1.sha256(path)


def pack_files(root, scenes, sealed=True):
    entries = []
    for split, scene in scenes:
        path = scene["sceneId"]+".json"
        entries.append({"sceneId": scene["sceneId"], "familyId": scene["familyId"],
                        "split": split, "path": path, "sha256": write(root/path, scene)})
    if sealed:
        entries.append({"sceneId": "sealed", "familyId": "sealed-family",
                        "split": "test", "path": "does-not-exist/sealed.json", "sha256": "a"*64})
    manifest = {"schemaVersion": n1.SCHEMA, "clock": "core-monotonic-ms",
                "nativeSourceSha256": n1.sha256(ROOT/"src/affect-live-network.ts"),
                "labelRuleSha256": "b"*64, "collectionPolicy": "neutral", "scenes": entries}
    return manifest, write(root/"manifest.json", manifest)


def small_config(execution=None, runtime=None):
    return {"schemaVersion": n1.CONFIG_SCHEMA, "purpose": "synthetic-acceptance",
            "sourceSha256": {p: n1.sha256(ROOT/p) for p in n1.SOURCE_PATHS},
            "runtime": runtime or {"python": "unmatched", "torch": "unmatched"},
            "execution": execution or {"hostname": "not-this-host", "device": "cuda:0",
              "deviceName": "NVIDIA RTX PRO 4000 Blackwell", "cpuThreads": 1, "maxSeconds": 60},
            "grid": {"candidateHidden": [1, 3], "reportHidden": [2], "seeds": [123],
                     "tauInitMs": 60000},
            "optimizer": {"learningRate": 0.001, "weightDecay": 0.0001, "clipNorm": 1.0},
            "training": {"batchScenes": 16, "chunkPoints": 256, "maxEpochs": 3,
                         "maxUpdatesPerFit": 3, "patienceUpdates": 3,
                         "relativeMinImprovement": 0.001, "auxWeight": 0.3},
            "selection": {"smallHiddenRelativeTolerance": 0.01, "requiredHeads": ["p1"],
                          "retention": {"resamples": 20, "seed": 321, "confidence": 0.95,
                                        "minPositive": 1, "minNegative": 1,
                                        "minPositiveFamilies": 1, "minNegativeFamilies": 1}},
            "baseline": {"v0": False}}


class NumericContractTests(unittest.TestCase):
    def test_sealed_nonexistent_file_is_never_opened(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            _, sha = pack_files(root, [("train", fixture("a", "train-family")), ("dev", fixture("b", "dev-family"))])
            _, splits, pins = n1.load_numeric(root/"manifest.json", sha)
            self.assertEqual([len(splits[k]) for k in ("train", "dev")], [1, 1])
            self.assertEqual(set(pins), {"a.json", "b.json"})
            self.assertFalse((root/"does-not-exist").exists())

    def test_family_overlap_fails_before_any_scene_is_read(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            manifest, _ = pack_files(root, [("train", fixture("a", "same")), ("dev", fixture("b", "same"))])
            (root/"a.json").write_text("not-json", encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "FAMILY_LEAKAGE"):
                n1.load_numeric(root/"manifest.json", n1.sha256(root/"manifest.json"))

    def test_unknown_first_target_stays_unknown_and_never_becomes_input(self):
        scene = fixture()
        scene["points"][0]["labels"]["p2"] = label(None, "unknown", "first-unsettled-playback")
        validated = n1.validate_scene(scene, {"sceneId": "scene0", "familyId": "family0"})
        compiled = n1.compile_scene(validated)
        self.assertFalse(compiled["steps"][0]["mask"][1])
        alternate = copy.deepcopy(scene)
        alternate["points"][0]["labels"]["p2"] = label(0, "known", "a-different-later-target")
        other = n1.compile_scene(alternate)
        self.assertEqual([s["events"] for s in compiled["steps"]], [s["events"] for s in other["steps"]])
        scene["points"][0]["labels"]["p2"]["y"] = 0
        with self.assertRaisesRegex(ValueError, "MASKED_LABEL_MUST_BE_NULL"):
            n1.validate_scene(scene, {"sceneId": "scene0", "familyId": "family0"})

    def test_numeric_contract_rejects_text_missing_head_and_targetless_exposure(self):
        for mutate in (
            lambda s: s["events"][0].update(text="not-an-input"),
            lambda s: s["points"][0]["labels"].pop("p3"),
            lambda s: s["points"][0]["labels"]["p2"].update(targetRef=None),
        ):
            scene = fixture()
            mutate(scene)
            with self.assertRaises(ValueError):
                n1.validate_scene(scene, {"sceneId": "scene0", "familyId": "family0"})

    def test_native_input_scales_own_and_missing_vs_zero(self):
        a = n1.encode_event({"kind": "own_speech"}, 0)
        b = n1.encode_event({"kind": "own_speech", "values": {"arousal": 0, "loud": 9,
                             "pitchMove": -9, "rate": 1.5, "overlap": 10, "turnEnd": 1}}, 3600000)
        self.assertEqual(a[6], 0.1)
        self.assertEqual(a[7:19], [0]*12)
        self.assertEqual(b[7:13], [0, 1, -1, 0.5, 1, 1])
        self.assertEqual(b[13:19], [1]*6)
        self.assertEqual(b[19], 1.0)


class ForwardAndObjectiveTests(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1)
        torch.manual_seed(91)

    @torch.no_grad()
    def test_real_gru_then_quiet_decay_without_extra_cell(self):
        model = n1.LiveN1(3, 60000).double()
        # Set the known tau in FP64; converting an FP32-initialized logit alone
        # would not make tau exactly 60000 to the precision of this oracle.
        model.tau_raw.fill_(math.log((60000-n1.TAU_MIN)/(n1.TAU_MAX-60000)))
        model.head.weight.copy_(torch.eye(3, dtype=torch.float64))
        model.head.bias.zero_()
        scene = fixture(points=1)
        scene["endMs"] = 60000
        scene["points"].append({"asOfMs": 60000, "phase": "inserted_quiet",
                                "labels": {h: label() for h in n1.HEADS}})
        compiled = n1.compile_scene(scene)
        batch = n1.pack_batch([compiled], "cpu", torch.float64)
        count = []
        hook = model.cell.register_forward_hook(lambda *args: count.append(1))
        outputs = torch.cat([x for _, x in model.chunks(batch, 256)], dim=1)
        hook.remove()
        direct = model.cell(torch.tensor([n1.encode_event(scene["events"][0], 0)], dtype=torch.float64),
                            torch.zeros((1, 3), dtype=torch.float64))
        self.assertEqual(len(count), 1)
        torch.testing.assert_close(outputs[0, 0, :3], direct[0], rtol=0, atol=0)
        torch.testing.assert_close(outputs[0, 1, :3], direct[0]*math.exp(-1), rtol=1e-13, atol=1e-13)

    def test_full_scene_denominator_survives_256_plus_one_split(self):
        first = fixture("a", "f1", 257)
        second = fixture("b", "f2", 1)
        for point in first["points"]:
            point["labels"]["p2"] = label()
            point["labels"]["p3"] = label()
            point["labels"]["p1_10"] = label()
        for point in second["points"]:
            for h in n1.HEADS[1:]:
                point["labels"][h] = label()
            point["labels"]["p1"]["y"] = 1
        compiled = [n1.compile_scene(s) for s in (first, second)]
        batch = n1.pack_batch(compiled, "cpu", torch.float64)
        logits = torch.zeros((2, 257, 4), dtype=torch.float64)
        logits[0, :, 0] = math.log(3)
        logits[1, 0, 0] = -math.log(3)
        weights = torch.tensor(n1.loss_weights(compiled, 0.3), dtype=torch.float64)
        full = n1.batch_objective(logits, batch, weights)
        sliced = n1.batch_objective(logits[:, :256], batch, weights) + n1.batch_objective(logits[:, 256:], batch, weights, 256)
        expected = (sum(n1.point_scores(0.75, p["labels"]["p1"]["y"])[0] for p in first["points"])/257
                    + n1.point_scores(0.25, 1)[0])/2
        self.assertAlmostEqual(float(full), expected, places=13)
        self.assertAlmostEqual(float(sliced), expected, places=13)
        self.assertEqual(weights[0, 0], 1/(257*2))
        self.assertEqual(weights[1, 0], 0.5)

    @torch.no_grad()
    def test_auxiliary_does_not_affect_dev_selection(self):
        model = n1.LiveN1(3, 60000)
        rows = [n1.compile_scene(fixture())]
        before, _ = n1.evaluate(model, rows, "cpu", 16, 256, lambda: None)
        model.aux.weight.fill_(123)
        model.aux.bias.fill_(-456)
        after, _ = n1.evaluate(model, rows, "cpu", 16, 256, lambda: None)
        self.assertEqual(before, after)

    @torch.no_grad()
    def test_native_f32_layout_and_dropped_head_are_exact(self):
        model = n1.LiveN1(3, 60000)
        model.head.bias.copy_(torch.tensor([40.0, -2.0, 0.25]))
        data = n1.native_bytes(model, (True, False, True))
        expected_count = 3*3*20 + 3*3*3 + 10*3 + 3
        self.assertEqual(len(data), expected_count*4)
        raw = struct.unpack("<"+"f"*expected_count, data)
        self.assertEqual(raw[-3:], (40.0, -2.0, 0.25))
        self.assertEqual(raw[-9:-6], (0.0, 0.0, 0.0))
        self.assertTrue(all(n1.TAU_MIN <= x <= n1.TAU_MAX for x in raw[-15:-12]))
        with tempfile.TemporaryDirectory() as temp:
            artifact = n1.export_native(Path(temp)/"out", model)
            manifest = n1.strict_json(Path(temp)/"out"/"manifest.json")
            self.assertEqual(set(manifest), {"format", "inputs", "hidden", "weightsSha256"})
            self.assertEqual(artifact["weightsSha256"], n1.sha256(Path(temp)/"out"/"weights.f32"))
            with self.assertRaises(FileExistsError):
                n1.export_native(Path(temp)/"out", model)
            self.assertEqual(artifact["weightsSha256"], n1.sha256(Path(temp)/"out"/"weights.f32"))

    def test_report_only_keeps_checkpoint_but_not_native_export(self):
        cfg = small_config()
        cfg["training"].update(maxEpochs=1, maxUpdatesPerFit=1)
        rows = [n1.compile_scene(fixture())]
        metrics = {"macroNll": 0.5, "heads": {h: {"nll": 0.5} for h in n1.HEADS[:3]}}
        predictions = [[[0.5]*3]*3]
        def fake_batch(model, optimizer, batch, training, counters, budget):
            # Branch oracle only: no backward, parameter change or optimizer.
            counters["updates"] += 1
            return {"loss": 0.0, "preClipGradientNorm": 0.0}
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            with patch.object(n1, "train_batch", side_effect=fake_batch), \
                 patch.object(n1, "evaluate", return_value=(metrics, predictions)):
                candidate, report = {}, {}
                n1.fit(1, 5, rows, rows, cfg, "cpu", root/"candidate", candidate, lambda: None)
                n1.fit(2, 5, rows, rows, cfg, "cpu", root/"report", report, lambda: None)
            self.assertIsNotNone(candidate["native"])
            self.assertTrue((root/"candidate"/"native-all-heads"/"weights.f32").is_file())
            self.assertIsNone(report["native"])
            self.assertFalse((root/"report"/"native-all-heads").exists())
            self.assertTrue((root/"report"/"best-state.pt").is_file())
            self.assertTrue((root/"report"/"dev-predictions.json").is_file())


class SelectionTests(unittest.TestCase):
    def test_constant_uses_scene_means_not_event_pool(self):
        a, b = fixture("a", "f1", 1), fixture("b", "f2", 9)
        for scene, y in ((a, 1), (b, 0)):
            for point in scene["points"]:
                for h in n1.HEADS:
                    point["labels"][h]["y"] = y
        result = n1.constant_baseline([a, b], [fixture("dev", "dev-f")])
        self.assertEqual(result["trainProbabilities"], [0.5]*3)

    def test_median_seed_smaller_h_tolerance_and_report_only_exclusion(self):
        rows = []
        for hidden, scores in ((8, [0.8, 0.504, 0.4]), (16, [0.7, 0.5, 0.3]), (64, [0.01, 0.02, 0.03])):
            for seed, loss in enumerate(scores):
                rows.append({"hidden": hidden, "seed": seed, "state": "COMPLETE", "bestDev": {"macroNll": loss}})
        chosen, medians = n1.choose_fit(rows, [8, 16], 0.01)
        self.assertEqual((chosen["hidden"], chosen["seed"]), (8, 1))
        self.assertEqual([r["hidden"] for r in medians], [8, 16])

    def test_family_cluster_interval_and_support_counts_are_separate(self):
        rows = []
        base = []
        for i in range(10):
            head = {"nll": 0.4, "positive": 3, "negative": 3}
            rows.append({"sceneId": str(i), "familyId": "f"+str(i), "heads": {h: dict(head) for h in n1.HEADS[:3]}})
            base.append({"sceneId": str(i), "familyId": "f"+str(i), "heads": {h: {**head, "nll": 0.6} for h in n1.HEADS[:3]}})
        settings = {"resamples": 50, "seed": 9, "confidence": 0.95,
                    "minPositive": 30, "minNegative": 30, "minPositiveFamilies": 10, "minNegativeFamilies": 10}
        decision = n1.retention_decision({"scenes": rows}, {"scenes": base}, settings)
        self.assertTrue(decision["p1"]["retained"])
        self.assertAlmostEqual(decision["p1"]["upper"], -0.2, places=13)
        for row in rows + base:
            row["familyId"] = "one-family"
        decision = n1.retention_decision({"scenes": rows}, {"scenes": base}, settings)
        self.assertFalse(decision["p1"]["retained"])
        self.assertEqual(decision["p1"]["positive"], 30)

    def test_wrong_host_refuses_before_cuda_access(self):
        cfg = small_config()
        with patch.object(n1.torch.cuda, "is_available", side_effect=AssertionError("CUDA touched")):
            with self.assertRaisesRegex(ValueError, "EXECUTION_HOST"):
                n1.execution_device(cfg)

    def test_formal_configuration_cannot_silently_omit_v0(self):
        cfg = small_config()
        cfg["purpose"] = "stage1"
        cfg["grid"].update(candidateHidden=[8, 16], reportHidden=[64], seeds=[11, 22, 33, 44, 55])
        cfg["selection"]["retention"].update(resamples=10000, minPositive=30, minNegative=30,
                                             minPositiveFamilies=10, minNegativeFamilies=10)
        with self.assertRaisesRegex(ValueError, "STAGE1_V0_REQUIRED"):
            n1.validate_config(cfg)


@unittest.skipUnless(os.environ.get("AFFECT_N1_NODE"), "explicit Node required for canonical v0 forward")
class CanonicalBaselineTests(unittest.TestCase):
    def test_actual_typescript_bridge_reads_only_train_dev(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            a = fixture("__proto__", "ftrain", 1)
            a["events"][0] = {"recordRef": "startle0", "kind": "startle", "tMs": 0}
            a["endMs"] = 1000
            a["events"].append({"recordRef": "own1", "kind": "own_speech", "tMs": 1000})
            a["points"].append({"asOfMs": 1000, "phase": "original", "labels": {h: label() for h in n1.HEADS}})
            _, sha = pack_files(root, [("train", a), ("dev", fixture("dev", "fdev"))])
            output = root/"states.json"
            command = [os.environ["AFFECT_N1_NODE"], str(HERE/"baseline.mjs"), str(ROOT), str(root/"manifest.json"), sha, str(output)]
            child = subprocess.Popen(command, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
            try:
                stdout, stderr = child.communicate(timeout=15)
            except BaseException:
                child.kill()
                child.communicate()
                raise
            self.assertEqual(child.returncode, 0, stderr)
            receipt = json.loads(stdout)
            self.assertEqual(receipt["pid"], child.pid)
            self.assertFalse(receipt["testOpened"])
            states = n1.strict_json(output)
            self.assertAlmostEqual(states["scenes"]["__proto__"][0][0], 0.6)
            self.assertAlmostEqual(states["scenes"]["__proto__"][1][0], 0.6*math.exp(-1000/60000))
            self.assertEqual(set(states["scenes"]), {"__proto__", "dev"})
            self.assertEqual(receipt["scenes"], 2)


@unittest.skipUnless(os.environ.get("AFFECT_N1_EDGE_TEST_CONFIG"), "optimizer checks require explicit RTX PRO 4000 target")
class EdgeOptimizerTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        path = Path(os.environ["AFFECT_N1_EDGE_TEST_CONFIG"])
        expected = os.environ["AFFECT_N1_EDGE_TEST_CONFIG_SHA256"]
        n1.require(n1.sha256(path) == n1.digest(expected), "EDGE_CONFIG_HASH")
        cls.config = n1.validate_config(n1.strict_json(path))
        n1.require(cls.config["purpose"] == "synthetic-acceptance", "EDGE_TEST_PURPOSE")
        n1.verify_sources(cls.config, ROOT)
        cls.device = n1.execution_device(cls.config)

    def test_two_chunks_still_one_optimizer_step(self):
        torch.manual_seed(7)
        model = n1.LiveN1(1, 60000).to(self.device)
        rows = [n1.compile_scene(fixture("a", "f1", 257)), n1.compile_scene(fixture("b", "f2", 1))]
        batch = n1.pack_batch(rows, self.device)
        optimizer = torch.optim.Adam(model.parameters(), lr=0.001)
        before = n1.native_bytes(model)
        counters = n1.new_counters()
        config = {**self.config["training"], "clipNorm": 1.0}
        n1.train_batch(model, optimizer, batch, config, counters, lambda: None)
        self.assertEqual(counters["updates"], 1)
        self.assertEqual(counters["optimizerAttempts"], 1)
        self.assertEqual(counters["eventExposures"], 258)
        self.assertEqual(counters["pointExposures"], 258)
        self.assertFalse(counters["optimizerInflight"])
        self.assertNotEqual(before, n1.native_bytes(model))

    def test_optimizer_failure_preserves_attempt_and_inflight(self):
        model = n1.LiveN1(1, 60000).to(self.device)
        optimizer = torch.optim.Adam(model.parameters(), lr=0.001)
        batch = n1.pack_batch([n1.compile_scene(fixture())], self.device)
        counters = n1.new_counters()
        with patch.object(optimizer, "step", side_effect=RuntimeError("synthetic-step-failure")):
            with self.assertRaisesRegex(RuntimeError, "synthetic-step-failure"):
                n1.train_batch(model, optimizer, batch, {**self.config["training"], "clipNorm": 1.0}, counters, lambda: None)
        self.assertEqual(counters["updates"], 0)
        self.assertEqual(counters["optimizerAttempts"], 1)
        self.assertTrue(counters["optimizerInflight"])
        self.assertEqual(counters["eventExposures"], 3)

    def test_best_dev_state_restored_and_aux_not_selection_metric(self):
        cfg = copy.deepcopy(self.config)
        cfg["training"].update(maxEpochs=3, maxUpdatesPerFit=3, patienceUpdates=3)
        rows = [n1.compile_scene(fixture())]
        losses, captured = iter([0.6, 0.4, 0.5, 0.4]), []
        def controlled_dev(model, *args):
            captured.append(n1.clone_state(model))
            score = next(losses)
            return {"macroNll": score, "heads": {h: {"nll": score} for h in n1.HEADS[:3]}}, [[[0.5]*3]*3]
        with tempfile.TemporaryDirectory() as temp:
            receipt = {}
            with patch.object(n1, "evaluate", side_effect=controlled_dev):
                model = n1.fit(1, 19, rows, rows, cfg, self.device, Path(temp)/"fit", receipt, lambda: None)
            self.assertEqual(receipt["bestUpdate"], 2)
            self.assertEqual(receipt["counters"]["updates"], 3)
            for name, value in model.state_dict().items():
                torch.testing.assert_close(value.cpu(), captured[1][name], rtol=0, atol=0)

    def test_full_finite_grid_exports_or_records_no_test_eligibility(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            _, manifest_sha = pack_files(root, [("train", fixture("train", "ftrain", 4)),
                                               ("dev", fixture("dev", "fdev", 4))])
            cfg = small_config(self.config["execution"], self.config["runtime"])
            cfg["training"].update(maxEpochs=1, maxUpdatesPerFit=1, patienceUpdates=1)
            config_sha = write(root/"config.json", cfg)
            result = n1.run(root/"manifest.json", manifest_sha, root/"config.json", config_sha, root/"output", ROOT)
            self.assertEqual(result["status"], "COMPLETE")
            self.assertFalse(result["testOpened"])
            self.assertEqual(len(result["fits"]), 3)
            self.assertEqual([f["counters"]["updates"] for f in result["fits"]], [1, 1, 1])
            self.assertIn(result["selection"]["hidden"], (1, 3))
            self.assertEqual(result["v0"]["status"], "NOT_RUN")
            self.assertIsNone(result["fits"][2]["native"])
            self.assertFalse((root/"output"/"h2-seed123"/"native-all-heads").exists())
            self.assertTrue((root/"output"/"h2-seed123"/"best-state.pt").is_file())
            self.assertTrue((root/"output"/"h2-seed123"/"dev-predictions.json").is_file())
            self.assertIsNotNone(result["fits"][0]["native"])
            self.assertEqual(n1.strict_json(root/"output"/"result.json")["status"], "COMPLETE")


if __name__ == "__main__":
    unittest.main()
