"""Synthetic CPU arithmetic and artifact tests; no optimizer, encoder or device."""
from copy import deepcopy
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import torch

import compare_backbones as binding
import experiment_null_balance as candidate
import experiment_v2 as original
from temporal_v2 import matching_loss
from test_compare_backbones import metrics, refresh, write_json

torch.set_num_threads(1)


def scene(name="v2-group-00-active_present.npz", group=0):
    absent = name.endswith("-active_absent.npz")
    observed = np.ones(80, bool); observed[11::17] = False
    known = np.repeat(observed[:, None], 2, axis=1)
    if name.endswith("-occlusion.npz"): known[26:40, 0] = False
    query_known = np.arange(80) >= 16
    active = np.zeros((80, 2), np.float32)
    if not absent: active[:, 0] = query_known & known[:, 0]
    passive = np.zeros_like(active)
    if name.endswith("-approach.npz"): passive[1:, 0] = 1
    if name.endswith("-occlusion.npz"): passive[40, 0] = 1
    absence = query_known & absent
    return {"name": name, "group": group, "dt": np.full(80, .2, np.float32),
            "known": known, "observed": observed, "query_known": query_known,
            "geometry": np.zeros((80, 2, 8), np.float32), "active_target": active,
            "passive_target": passive, "search_target": absence.astype(np.float32),
            "scene_target": np.zeros(80, np.float32), "query_absent": absence,
            "region_known": known.copy(), "global_values": np.ones((80, 384), np.float32),
            "region_values": np.ones((80, 2, 384), np.float32), "query": np.ones(384, np.float32),
            "query_label_known": query_known & observed & (active.any(-1) | absence)}


class ArithmeticTests(unittest.TestCase):
    def test_actual_repeated_windows_and_scored_only_equal_mass(self):
        scenes = [scene(), scene("v2-group-00-active_absent.npz")]
        choices = np.array([[0, 0, 0, 1]], dtype=np.int64); starts = np.zeros_like(choices)
        counts = candidate.count_matching_classes(scenes, choices, starts)
        # Only t=16..39 is eligible; original missing t=28 is excluded.
        self.assertEqual((counts["present"], counts["null"], counts["ignored"]), (69, 23, 36))
        self.assertEqual(counts["scored_occurrences"], 128)
        self.assertEqual(counts["present"] * counts["present_weight"], 46)
        self.assertEqual(counts["null"] * counts["null_weight"], 46)
        candidate.validate_counts(counts)

    def test_unknown_unobserved_and_outside_scored_window_do_not_count(self):
        scenes = [scene(), scene("v2-group-00-active_absent.npz")]
        choices = np.array([[0, 1]], dtype=np.int64); starts = np.zeros_like(choices)
        expected = candidate.count_matching_classes(scenes, choices, starts)
        for s in scenes:
            s["query_absent"][:8] = True; s["active_target"][:8] = 1
            s["query_absent"][50:] = True; s["active_target"][50:] = 1
            s["active_target"][28] = np.nan
        self.assertEqual(candidate.count_matching_classes(scenes, choices, starts), expected)

    def test_missing_class_contradiction_and_ineligible_claim_rejected(self):
        choices = np.array([[0, 1]], dtype=np.int64); starts = np.zeros_like(choices)
        with self.assertRaisesRegex(ValueError, "both"):
            candidate.count_matching_classes([scene(), scene()], choices, starts)
        for mode in ("contradiction", "unobserved"):
            scenes = [scene(), scene("v2-group-00-active_absent.npz")]
            if mode == "contradiction": scenes[0]["query_absent"][20] = True
            else: scenes[0]["query_label_known"][28] = True
            with self.assertRaisesRegex(ValueError, "eligibility"):
                candidate.count_matching_classes(scenes, choices, starts)

    def test_weighted_matching_gradient_and_unknown_zero(self):
        logits = torch.tensor([[2., 0., 1.], [2., 0., 1.], [1., 2., 3.]], requires_grad=True)
        targets = torch.tensor([[True, False], [False, False], [False, False]])
        absence = torch.tensor([False, True, False]); eligible = torch.tensor([True, True, False])
        counts = {"present_weight": 2/3, "null_weight": 2.}
        old = matching_loss(logits, targets, absence, eligible)
        new = candidate.weighted_matching_loss(logits, targets, absence, eligible, counts)
        torch.testing.assert_close(new, old * torch.tensor([2/3, 2., 2.]))
        new.sum().backward()
        self.assertLess(logits.grad[0, 0], 0); self.assertLess(logits.grad[1, -1], 0)
        self.assertTrue(torch.equal(logits.grad[2], torch.zeros(3)))

    def test_candidate_loss_replaces_only_original_matching_term(self):
        scenes = [scene("v2-group-00-approach.npz"), scene("v2-group-00-active_absent.npz")]
        batch = original.batch_v2(scenes, [0, 1], [19, 19], 2, "cpu")
        model = original.ReadoutTraining(binding.VERSIONS["dinov3_vit"], binding.ARM)
        output, _ = model(original.event_at(batch, 0, binding.VERSIONS["dinov3_vit"]))
        balance = {"positive": 1., "negative": 2.}
        base = original.loss_v2(output, batch, 0, binding.ARM, balance)
        equal = candidate.candidate_loss(output, batch, 0, balance, {"present_weight": 1., "null_weight": 1.})
        torch.testing.assert_close(equal, base, rtol=0, atol=0)
        weights = {"present_weight": 2/3, "null_weight": 2.}
        result = candidate.candidate_loss(output, batch, 0, balance, weights)
        args = (output["matching_logits"], batch["active_target"][:, 0] > .5,
                batch["query_absent"][:, 0], batch["query_label_known"][:, 0])
        expected = 1.25 * (candidate.weighted_matching_loss(*args, weights) - matching_loss(*args))
        torch.testing.assert_close(result - base, expected)
        first = torch.autograd.grad(base.sum(), model.core.prediction.weight, retain_graph=True)[0]
        second = torch.autograd.grad(result.sum(), model.core.prediction.weight)[0]
        torch.testing.assert_close(first, second, rtol=0, atol=0)
        self.assertEqual(sum(p.numel() for p in model.parameters()), 410039)


class ArtifactTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory(); cls.root = Path(cls.tmp.name)
        cls.corpus = cls.root / "corpus"; cls.corpus.mkdir()
        cls.features = cls.root / "features"; cls.features.mkdir()
        corpus = {"schema": "synthetic-rgb-readout-v2", "seed_base": 815701, "seed_stride": 19997,
                  "frames": 80, "scenes": []}
        source_fields = ("dt", "known", "observed", "query_known", "geometry", "active_target", "passive_target",
                         "search_target", "scene_target", "query_absent")
        feature_fields = ("global_values", "region_values", "region_known", "query")
        cls.train_scenes = []
        for name, split, group, scenario in binding.COHORT:
            s = scene(name, group)
            np.savez_compressed(cls.corpus / name, **{k: s[k] for k in source_fields})
            np.savez_compressed(cls.features / name, **{k: s[k] for k in feature_fields})
            corpus["scenes"].append({"file": name, "split": split, "group": group,
                                      "scenario": scenario, "sha256": binding.sha(cls.corpus / name)})
            if split == "train": cls.train_scenes.append(s)
        write_json(cls.corpus / "manifest.json", corpus)
        feature = {"corpus_sha256": binding.sha(cls.corpus / "manifest.json"),
                   "feature_version": binding.VERSIONS["dinov3_vit"], "dtype": "float32",
                   "torch": torch.__version__, "device": "synthetic-cpu", "scenes": [
                       {**r, "source_sha256": r["sha256"], "sha256": binding.sha(cls.features / r["file"])} for r in corpus["scenes"]]}
        write_json(cls.features / "manifest.json", feature)
        cls.inputs = {"corpus_manifest": cls.corpus / "manifest.json", "feature_manifest": cls.features / "manifest.json",
                      "frozen_finals": cls.root / "frozen.json", "baseline_fits": [], "baseline_evaluations": [],
                      "candidate_fits": [], "candidate_evaluations": []}
        for seed in binding.SEEDS:
            old = cls.root / f"baseline-{seed}"; old.mkdir()
            new = cls.root / f"candidate-{seed}"; new.mkdir()
            torch.manual_seed(seed)
            model = original.ReadoutTraining(binding.VERSIONS["dinov3_vit"], binding.ARM)
            torch.save(model.state_dict(), old / "initial.pt")
            (old / "final.pt").write_bytes(f"synthetic-baseline-final:{seed}".encode())
            choices, starts, balance = original.batch_table(cls.train_scenes, seed)
            np.savez(old / "batch-table.npz", choices=choices, starts=starts)
            baseline = {"seed": seed, "arm": binding.ARM, "plan": original.PLAN, "source_pins": original.source_pins(),
                        "parameter_count": binding.PARAMETERS, "feature_version": feature["feature_version"],
                        "feature_manifest_sha256": binding.sha(cls.features / "manifest.json"),
                        "initial_sha256": binding.sha(old / "initial.pt"), "final_sha256": binding.sha(old / "final.pt"),
                        "initial_tensors_sha256": candidate.tensor_digest(model.state_dict()),
                        "batch_table_sha256": binding.sha(old / "batch-table.npz"), "batch_values_sha256": binding.batch_values(old / "batch-table.npz"),
                        "balance": balance, "torch": torch.__version__, "device": "synthetic-cpu", "seconds": 1.,
                        "status": "FIT_COMPLETED_NOT_QUALITY_ACCEPTED"}
            write_json(old / "fit.json", baseline)
            base_metric = metrics(seed=seed)
            base_metric.update(source_pins=baseline["source_pins"], checkpoint_sha256=baseline["final_sha256"],
                               feature_manifest_sha256=baseline["feature_manifest_sha256"])
            write_json(old / "metrics.json", base_metric)
            counts = candidate.count_matching_classes(cls.train_scenes, choices, starts)
            fit = {**baseline, "candidate_profile": candidate.PROFILE, "plan": candidate.PLAN,
                   "extra_source_pins": candidate.extra_pins(), "matching_balance": counts,
                   "baseline_fit_sha256": binding.sha(old / "fit.json"), "baseline_final_sha256": baseline["final_sha256"],
                   "corpus_manifest_sha256": binding.sha(cls.corpus / "manifest.json")}
            for name in ("initial.pt", "batch-table.npz"): (new / name).write_bytes((old / name).read_bytes())
            count_receipt = {"profile": candidate.PROFILE, "counts": counts, **{k: fit[k] for k in
                ("source_pins", "extra_source_pins", "baseline_fit_sha256", "corpus_manifest_sha256",
                 "feature_manifest_sha256", "batch_table_sha256", "batch_values_sha256")}}
            write_json(new / "matching-counts.json", count_receipt)
            fit["matching_counts_sha256"] = binding.sha(new / "matching-counts.json")
            from dataclasses import asdict
            torch.save({**{k: fit[k] for k in candidate.CANDIDATE_FIELDS},
                        "config": asdict(model.core.config), "state_dict": model.core.state_dict(),
                        "training_state": model.state_dict()}, new / "final.pt")
            fit["final_sha256"] = binding.sha(new / "final.pt")
            write_json(new / "fit.json", fit)
            cls.inputs["baseline_fits"].append(old / "fit.json"); cls.inputs["baseline_evaluations"].append(old / "metrics.json")
            cls.inputs["candidate_fits"].append(new / "fit.json"); cls.inputs["candidate_evaluations"].append(new / "metrics.json")
        write_json(cls.inputs["frozen_finals"], candidate.freeze_finals(cls.inputs["candidate_fits"]))
        for path, metric_path in zip(cls.inputs["candidate_fits"], cls.inputs["candidate_evaluations"]):
            fit = json.loads(path.read_text()); result = metrics(seed=fit["seed"], missed=4)
            result.update({k: fit[k] for k in ("plan", "seed", "arm", "source_pins", "extra_source_pins", "candidate_profile",
                                             "feature_manifest_sha256", "baseline_fit_sha256", "matching_counts_sha256")})
            (path.parent / "matching-diagnostics.jsonl").write_text("", encoding="utf-8")
            result.update(checkpoint_sha256=fit["final_sha256"], fit_sha256=binding.sha(path),
                          frozen_finals_sha256=binding.sha(cls.inputs["frozen_finals"]),
                          diagnostics={"records": 0, "sha256": binding.sha(path.parent / "matching-diagnostics.jsonl")})
            write_json(metric_path, result)
        cls.original_json = {p: p.read_bytes() for p in cls.root.rglob("*.json")}

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def tearDown(self):
        for p, value in self.original_json.items(): p.write_bytes(value)

    def test_complete_explicit_loss_source_difference_accepted(self):
        result = candidate.compare(**self.inputs)
        self.assertEqual(result["acceptance"], "PASS")
        self.assertEqual(result["profile"], candidate.PROFILE)
        self.assertEqual(len(result["seeds"]), 2)
        self.assertEqual(len(result["seeds"][0]["checks"]), 5)
        self.assertEqual(result["source_pins"], original.source_pins())
        self.assertEqual(result["extra_source_pins"], candidate.extra_pins())

    def test_all_five_gates_and_zero_denominator_remain_effective(self):
        for field, value in (("missed_frames", 6), ("false_focus_events", 3), ("geometry_error_sum", 1.1),
                             ("active_correct_frames", 15), ("unsupported_selected_frames", 6)):
            with self.subTest(field=field):
                path = self.inputs["candidate_evaluations"][0]
                m = json.loads(self.original_json[path]);
                for row in m["scenes"]: row[field] = value
                write_json(path, refresh(m))
                self.assertEqual(candidate.compare(**self.inputs)["acceptance"], "FAIL")
        for key in ("baseline_evaluations", "candidate_evaluations"):
            for path in self.inputs[key]:
                m = json.loads(self.original_json[path])
                for row in m["scenes"]: row.update(active_frames=0, active_correct_frames=0)
                write_json(path, refresh(m))
        self.assertEqual(candidate.compare(**self.inputs)["acceptance"], "INCONCLUSIVE")

    def test_wrong_algorithm_extra_source_checkpoint_and_init_rejected(self):
        cases = (("plan", original.PLAN), ("candidate_profile", "unknown"),
                 ("extra_source_pins", {}), ("source_pins", {}),
                 ("baseline_fit_sha256", "0" * 64), ("initial_tensors_sha256", "0" * 64))
        for key, value in cases:
            with self.subTest(key=key):
                path = self.inputs["candidate_fits"][0]; data = json.loads(self.original_json[path]); data[key] = value
                write_json(path, data)
                with self.assertRaises(ValueError): candidate.compare(**self.inputs)
                path.write_bytes(self.original_json[path])

    def test_old_backbone_comparator_does_not_accept_new_plan(self):
        # Exercise its real fixed-plan gate without constructing a second backbone.
        def manifests(corpus, paths, pins):
            for path in (corpus, *paths.values()): binding.remember(path, binding.sha(path), pins)
            return "0" * 64, {
                "dinov2": {"torch": torch.__version__, "device": "synthetic-cpu"},
                "dinov3_vit": {"torch": torch.__version__, "device": "synthetic-cpu"}}
        with patch.object(binding, "manifests", side_effect=manifests):
            with self.assertRaisesRegex(ValueError, "plan"):
                binding.compare(self.inputs["candidate_fits"], self.inputs["candidate_evaluations"],
                                self.inputs["candidate_fits"], self.inputs["candidate_evaluations"],
                                dinov2_manifest=self.inputs["feature_manifest"], dinov3_manifest=self.inputs["feature_manifest"],
                                corpus_manifest=self.inputs["corpus_manifest"])

    def test_actual_byte_change_and_unfrozen_other_seed_rejected(self):
        path = self.inputs["candidate_fits"][1].parent / "final.pt"; old = path.read_bytes()
        try:
            path.write_bytes(old + b"changed")
            first = candidate.fit_binding(self.inputs["candidate_fits"][0], {}, candidate=True)
            with self.assertRaisesRegex(ValueError, "bytes"):
                candidate.frozen_binding(self.inputs["frozen_finals"], self.inputs["candidate_fits"][0], first, {})
        finally: path.write_bytes(old)
        with self.assertRaisesRegex(ValueError, "both"):
            candidate.freeze_finals(self.inputs["candidate_fits"][:1])

    def test_recorded_matching_weights_cannot_lie_about_counts(self):
        path = self.inputs["candidate_fits"][0]; fit = json.loads(path.read_text())
        fit["matching_balance"]["null_weight"] *= 2; write_json(path, fit)
        with self.assertRaisesRegex(ValueError, "arithmetic"):
            candidate.compare(**self.inputs)

    def test_training_inputs_never_open_dev_or_sealed_archives(self):
        paths = []
        load = np.load
        allowed = {name for name, split, _, _ in binding.COHORT if split == "train"}
        def guarded(path, *args, **kwargs):
            path = Path(path); paths.append(path)
            self.assertTrue(path.name in allowed or path.name == "batch-table.npz")
            return load(path, *args, **kwargs)
        baseline = json.loads(self.inputs["baseline_fits"][0].read_text())
        pins = {}
        with patch.object(np, "load", side_effect=guarded):
            candidate.input_binding(self.corpus, self.features, pins, split="train")
            *_, counts = candidate.sampled_inputs(self.corpus, self.features, self.inputs["baseline_fits"][0], baseline)
        self.assertTrue(paths)
        self.assertEqual(counts, json.loads(self.inputs["candidate_fits"][0].read_text())["matching_balance"])
        self.assertEqual({p.name for p in pins if p.suffix == ".npz"}, allowed)

    def test_fit_loads_original_initial_before_new_optimizer(self):
        path = self.inputs["baseline_fits"][0]
        baseline = json.loads(path.read_text()); output = self.root / "fit-initial-only"
        expected = torch.load(path.parent / "initial.pt", map_location="cpu", weights_only=True)
        class StopBeforeOptimizer(Exception): pass
        def inspect(parameters, **kwargs):
            actual = list(parameters)
            self.assertEqual(len(actual), len(expected))
            self.assertTrue(all(torch.equal(a.detach(), b) for a, b in zip(actual, expected.values())))
            self.assertEqual(kwargs, {"lr": original.PLAN["lr"], "weight_decay": original.PLAN["weight_decay"]})
            raise StopBeforeOptimizer
        # Stop at optimizer construction: no optimizer exists and no fit step runs.
        with patch.object(original, "edge_device", return_value=torch.device("cpu")), \
             patch.object(torch.cuda, "get_device_name", return_value="synthetic-cpu"), \
             patch.object(torch.optim, "AdamW", side_effect=inspect) as optimizer:
            with self.assertRaises(StopBeforeOptimizer):
                candidate.fit(self.corpus, self.features, path, output)
        optimizer.assert_called_once()
        self.assertEqual(binding.sha(output / "initial.pt"), baseline["initial_sha256"])
        self.assertEqual(binding.sha(output / "batch-table.npz"), baseline["batch_table_sha256"])
        self.assertFalse((output / "final.pt").exists())

    def test_evaluate_actual_cpu_forward_uses_existing_pair_without_extra_forward(self):
        path = self.inputs["candidate_fits"][0]; output = self.root / "actual-cpu-evaluation"
        calls = []
        forward = candidate.ReadoutVision.forward
        def counted(model, *args, **kwargs):
            calls.append(1)
            return forward(model, *args, **kwargs)
        # Device identity seams are explicit synthetic fixtures; real GPU acceptance is NOT_RUN.
        with patch.object(original, "edge_device", return_value=torch.device("cpu")), \
             patch.object(torch.cuda, "get_device_name", return_value="synthetic-cpu"), \
             patch.object(candidate.ReadoutVision, "forward", counted):
            result = candidate.evaluate(self.corpus, self.features, path, self.inputs["frozen_finals"], output, split="sealed")
        self.assertEqual(len(calls), 32 * 79)
        self.assertEqual(len(result["scenes"]), 32)
        self.assertEqual(result["diagnostics"]["records"], 8 * 71)
        rows = [json.loads(line) for line in (output / "matching-diagnostics.jsonl").read_text().splitlines()]
        self.assertEqual(len({(r["scene"], r["frame"]) for r in rows}), 568)
        self.assertTrue(all(r["scene"].endswith(("-active_present.npz", "-active_absent.npz")) for r in rows))
        self.assertTrue(any(r["outcome"] == "UNKNOWN" and r["selected"] is None for r in rows))
        self.assertTrue(all(abs(sum(r["probabilities"]) - 1) < 1e-6 for r in rows))
        self.assertEqual(result["extra_source_pins"], candidate.extra_pins())


if __name__ == "__main__": unittest.main()
