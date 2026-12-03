"""Synthetic file/JSON counterexamples; no learned checkpoint or model execution."""
from copy import deepcopy
from io import BytesIO
import hashlib
import json
from pathlib import Path
import tempfile
import unittest

import numpy as np

from compare_backbones import (ARM, COHORT, PARAMETERS, PLAN, SEALED, SEEDS,
                               SOURCE_FILES, VERSIONS, compare, compare_statistics, sha)
from compare_v2 import METRICS, SUM_FIELDS, rates


def refresh(evaluation):
    for row in evaluation["scenes"]:
        row.update(rates(row))
    totals = {key: sum(row[key] for row in evaluation["scenes"]) for key in SUM_FIELDS}
    evaluation["totals"] = totals
    evaluation["frame_weighted"] = rates(totals)
    evaluation["scene_macro"] = {
        key: sum(values) / len(values) if values else None
        for key in METRICS
        for values in [[row[key] for row in evaluation["scenes"] if row[key] is not None]]}
    return evaluation


def metrics(seed=1701, missed=5):
    rows = [{"scene": name, "group": group, "meaningful_frames": 10,
             "missed_frames": missed, "false_focus_events": 1, "seconds": 600.,
             "active_frames": 20, "active_correct_frames": 17,
             "unsupported_query_frames": 100, "unsupported_selected_frames": 2,
             "query_unknown_frames": 4, "query_unobserved_frames": 3,
             "geometry_scored_frames": 10, "geometry_error_sum": 1.}
            for name, group in SEALED]
    return refresh({"split": "sealed", "seed": seed, "arm": ARM, "plan": PLAN,
                    "quality": "REPORT_ALL_FIXED_FINALS", "evaluation_seconds": 1., "scenes": rows})


def write_json(path, value):
    path.write_text(json.dumps(value, sort_keys=True) + "\n", encoding="utf-8")


def archive_bytes(**values):
    output = BytesIO()
    np.savez_compressed(output, **values)
    return output.getvalue()


def feature_bytes(mask):
    # Only mask payloads are consumed by the comparator, but keep real layouts.
    return archive_bytes(region_known=mask, global_values=np.zeros((80, 384), np.float32),
                         region_values=np.zeros((80, 2, 384), np.float32),
                         query=np.zeros(384, np.float32))


class NumericalTests(unittest.TestCase):
    def setUp(self):
        self.old, self.new = metrics(), metrics(missed=4)

    def change_rows(self, evaluation, **values):
        for row in evaluation["scenes"]:
            row.update(values)
        refresh(evaluation)

    def test_scene_macro_is_primary_and_pooled_regression_is_reported(self):
        for value in (self.old, self.new):
            value["scenes"][0]["meaningful_frames"] = 100000
        self.old["scenes"][0]["missed_frames"] = 0
        self.new["scenes"][0]["missed_frames"] = 20000
        refresh(self.old); refresh(self.new)
        result = compare_statistics(self.old, self.new)
        self.assertEqual(result["acceptance"], "PASS")
        self.assertGreater(result["dinov3"]["frame_weighted"]["miss_rate"],
                           result["dinov2"]["frame_weighted"]["miss_rate"])
        self.assertEqual(len(result["dinov3"]["scenes"]), 32)
        self.assertEqual(result["dinov3"]["totals"]["missed_frames"], 20124)

    def test_absolute_active_gate_is_part_of_acceptance(self):
        self.change_rows(self.new, active_correct_frames=15)
        result = compare_statistics(self.old, self.new)
        self.assertEqual(result["primary"], "PASS")
        self.assertEqual(result["secondary"], "FAIL")
        self.assertEqual(result["acceptance"], "FAIL")

    def test_absence_gate_and_exact_absolute_boundaries(self):
        self.change_rows(self.new, active_correct_frames=16, unsupported_selected_frames=5)
        self.assertEqual(compare_statistics(self.old, self.new)["acceptance"], "PASS")
        self.change_rows(self.new, unsupported_selected_frames=6)
        self.assertEqual(compare_statistics(self.old, self.new)["acceptance"], "FAIL")

    def test_zero_denominator_is_unknown_and_does_not_erase_known_failure(self):
        for value in (self.old, self.new):
            self.change_rows(value, active_frames=0, active_correct_frames=0)
        result = compare_statistics(self.old, self.new)
        self.assertEqual(result["acceptance"], "INCONCLUSIVE")
        self.assertIsNone(result["checks"]["active_acquisition_at_least_0_8"])
        self.change_rows(self.new, missed_frames=6)
        self.assertEqual(compare_statistics(self.old, self.new)["acceptance"], "FAIL")

    def test_zero_baseline_is_not_an_improvement(self):
        for value in (self.old, self.new):
            self.change_rows(value, missed_frames=0)
        self.assertEqual(compare_statistics(self.old, self.new)["primary"], "INCONCLUSIVE")
        self.change_rows(self.new, missed_frames=1)
        self.assertEqual(compare_statistics(self.old, self.new)["primary"], "FAIL")

    def test_geometry_and_false_focus_fail_independently(self):
        for values in ({"geometry_error_sum": 1.1}, {"false_focus_events": 3}):
            with self.subTest(values=values):
                candidate = deepcopy(self.new)
                self.change_rows(candidate, **values)
                self.assertEqual(compare_statistics(self.old, candidate)["primary"], "FAIL")

    def test_derived_counts_override_harmless_stored_rounding(self):
        for row in self.new["scenes"]:
            row["geometry_mse"] = .100000000009
        self.new["scene_macro"]["geometry_mse"] = .100000000009
        self.assertEqual(compare_statistics(self.old, self.new)["primary"], "PASS")
        self.change_rows(self.new, geometry_error_sum=1.00000000009)
        for row in self.new["scenes"]:
            row["geometry_mse"] = .1
        self.new["scene_macro"]["geometry_mse"] = .1
        self.assertEqual(compare_statistics(self.old, self.new)["primary"], "FAIL")

    def test_missing_duplicate_wrong_split_and_forged_aggregate_rejected(self):
        edits = [lambda x: x["scenes"].pop(),
                 lambda x: x["scenes"].__setitem__(-1, x["scenes"][0]),
                 lambda x: x.update(split="dev"),
                 lambda x: x["scene_macro"].update(miss_rate=.01),
                 lambda x: x["scenes"][0].pop("active_frames")]
        for edit in edits:
            with self.subTest(edit=edit):
                candidate = deepcopy(self.new); edit(candidate)
                with self.assertRaises(ValueError):
                    compare_statistics(self.old, candidate)

    def test_paired_denominators_cannot_be_changed_to_improve_a_rate(self):
        self.change_rows(self.new, meaningful_frames=20)
        with self.assertRaisesRegex(ValueError, "denominators"):
            compare_statistics(self.old, self.new)

    def test_unknown_is_not_zero_and_nonfinite_counts_rejected(self):
        for value in (self.old, self.new):
            self.change_rows(value, geometry_scored_frames=0, geometry_error_sum=0.)
        self.assertIsNone(compare_statistics(self.old, self.new)["checks"]["geometry_not_worse"])
        self.new["scenes"][0]["geometry_mse"] = 0.
        with self.assertRaisesRegex(ValueError, "zero denominators"):
            compare_statistics(self.old, self.new)
        self.new = metrics(missed=4)
        self.new["scenes"][0]["seconds"] = float("nan")
        with self.assertRaisesRegex(ValueError, "denominator"):
            compare_statistics(self.old, self.new)

    def test_cross_encoder_feature_errors_are_not_quality_gates(self):
        self.old["global_feature_mse"], self.new["global_feature_mse"] = 0., 1e30
        self.old["fusion_feature_mse"], self.new["fusion_feature_mse"] = 0., 1e30
        result = compare_statistics(self.old, self.new)
        self.assertEqual(result["acceptance"], "PASS")
        self.assertNotIn("global_feature_mse", result["checks"])


class FileBindingTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory()
        cls.root = Path(cls.tmp.name)
        cls.corpus = cls.root / "corpus"; cls.corpus.mkdir()
        cls.sources = {name: sha(Path(__file__).with_name(name)) for name in SOURCE_FILES}
        corpus = {"schema": "synthetic-rgb-readout-v2", "frames": 80,
                  "seed_base": 815701, "seed_stride": 19997, "scenes": []}
        for name, split, group, scenario in COHORT:
            # Opaque synthetic source bytes: binding test, not an RGB/model test.
            path = cls.corpus / name; path.write_bytes(f"synthetic-source:{name}".encode())
            corpus["scenes"].append({"file": name, "split": split, "group": group,
                                      "scenario": scenario, "sha256": sha(path)})
        write_json(cls.corpus / "manifest.json", corpus)
        cls.inputs = {"corpus_manifest": cls.corpus / "manifest.json"}
        cls.feature_paths = {}
        choices = np.arange(800, dtype=np.int64).reshape(200, 4) % 128
        starts = np.arange(800, dtype=np.int64).reshape(200, 4) % 40
        table_hash = hashlib.sha256(choices.tobytes() + starts.tobytes()).hexdigest()
        mask_bytes = feature_bytes(np.ones((80, 2), bool))
        for label, family in (("dinov2", "dinov2"), ("dinov3", "dinov3_vit")):
            features = cls.root / label; features.mkdir()
            cls.feature_paths[label] = features
            feature = {"feature_version": VERSIONS[family], "corpus_sha256": sha(cls.corpus / "manifest.json"),
                       "dtype": "float32", "torch": "synthetic-torch", "device": "synthetic-device", "scenes": []}
            for row in corpus["scenes"]:
                path = features / row["file"]; path.write_bytes(mask_bytes)
                feature["scenes"].append({**row, "source_sha256": row["sha256"], "sha256": sha(path)})
            write_json(features / "manifest.json", feature)
            cls.inputs[label + "_manifest"] = features / "manifest.json"
            cls.inputs[label + "_fits"], cls.inputs[label + "_evaluations"] = [], []
            for seed in SEEDS:
                root = cls.root / f"{label}-{seed}"; root.mkdir()
                (root / "final.pt").write_bytes(f"synthetic-final:{label}:{seed}".encode())
                (root / "initial.pt").write_bytes(f"synthetic-initial:{label}:{seed}".encode())
                (root / "batch-table.npz").write_bytes(archive_bytes(choices=choices, starts=starts))
                fit = {"arm": ARM, "seed": seed, "plan": PLAN, "source_pins": cls.sources,
                       "feature_version": VERSIONS[family], "feature_manifest_sha256": sha(features / "manifest.json"),
                       "initial_sha256": sha(root / "initial.pt"), "final_sha256": sha(root / "final.pt"),
                       "initial_tensors_sha256": hashlib.sha256(f"synthetic-tensors:{seed}".encode()).hexdigest(),
                       "batch_table_sha256": sha(root / "batch-table.npz"), "batch_values_sha256": table_hash,
                       "balance": {"positive": 1., "negative": 3.}, "parameter_count": PARAMETERS,
                       "torch": "synthetic-torch", "device": "synthetic-device", "seconds": 1.,
                       "status": "FIT_COMPLETED_NOT_QUALITY_ACCEPTED"}
                evaluation = metrics(seed, 5 if label == "dinov2" else 4)
                evaluation.update(source_pins=cls.sources, checkpoint_sha256=fit["final_sha256"],
                                  feature_manifest_sha256=fit["feature_manifest_sha256"])
                write_json(root / "fit.json", fit); write_json(root / "metrics.json", evaluation)
                cls.inputs[label + "_fits"].append(root / "fit.json")
                cls.inputs[label + "_evaluations"].append(root / "metrics.json")

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def setUp(self):
        self.originals = {}
        self.addCleanup(self.restore)

    def restore(self):
        for path, raw in self.originals.items():
            path.write_bytes(raw)
        self.originals.clear()

    def replace(self, path, raw):
        self.originals.setdefault(path, path.read_bytes())
        path.write_bytes(raw)

    def edit(self, path, change, recalculate=False):
        value = json.loads(path.read_text(encoding="utf-8")); change(value)
        if recalculate:
            refresh(value)
        self.replace(path, (json.dumps(value, sort_keys=True) + "\n").encode())

    def test_full_binding_and_two_seed_acceptance(self):
        result = compare(**self.inputs)
        self.assertEqual(result["acceptance"], "PASS")
        self.assertEqual([row["seed"] for row in result["seeds"]], [1701, 2701])
        self.assertEqual(result["binding"]["equal_region_known_masks"], 192)
        self.assertEqual(result["binding"]["source_pins"], self.sources)
        self.assertNotEqual(result["features"]["dinov2"]["feature_version"],
                            result["features"]["dinov3_vit"]["feature_version"])
        self.assertEqual(result["default_switch"], "NONE")
        self.assertIn("not deserialized", result["binding"]["initial_tensors"])

    def test_negative_seed_and_secondary_are_retained_in_overall_acceptance(self):
        path = self.inputs["dinov3_evaluations"][-1]
        self.edit(path, lambda x: [r.update(unsupported_selected_frames=10) for r in x["scenes"]], True)
        result = compare(**self.inputs)
        self.assertEqual(result["primary"], "PASS")
        self.assertEqual(result["acceptance"], "FAIL")
        self.assertEqual([r["acceptance"] for r in result["seeds"]], ["PASS", "FAIL"])

    def test_final_initial_and_batch_bytes_each_bound(self):
        root = self.inputs["dinov3_fits"][0].parent
        for name in ("final.pt", "initial.pt", "batch-table.npz"):
            with self.subTest(name=name):
                self.replace(root / name, b"changed")
                with self.assertRaisesRegex(ValueError, "artifact bytes"):
                    compare(**self.inputs)
                self.restore()

    def test_sampled_values_and_train_only_bounds_are_checked(self):
        path = self.inputs["dinov3_fits"][0]; table = path.parent / "batch-table.npz"
        with np.load(table, allow_pickle=False) as data:
            choices, starts = data["choices"], data["starts"]
        for value, expected in ((1, "batch values"), (128, "train-only")):
            with self.subTest(value=value):
                changed = choices.copy(); changed[0, 0] = value
                self.replace(table, archive_bytes(choices=changed, starts=starts))
                self.edit(path, lambda x: x.update(batch_table_sha256=sha(table)))
                with self.assertRaisesRegex(ValueError, expected):
                    compare(**self.inputs)
                self.restore()

    def test_original_tensor_digest_and_class_balance_must_pair(self):
        path = self.inputs["dinov3_fits"][-1]
        for change in (lambda x: x.update(initial_tensors_sha256="f" * 64),
                       lambda x: x.update(balance={"positive": 2., "negative": 3.})):
            with self.subTest(change=change):
                self.edit(path, change)
                with self.assertRaisesRegex(ValueError, "paired initialization"):
                    compare(**self.inputs)
                self.restore()

    def test_source_runtime_and_feature_binding_rejected(self):
        path = self.inputs["dinov3_fits"][0]
        edits = [(lambda x: x["source_pins"].update({"encoder.py": "0" * 64}), "algorithm source"),
                 (lambda x: x.update(torch="different-runtime"), "runtime"),
                 (lambda x: x.update(feature_manifest_sha256="0" * 64), "feature manifest")]
        for edit, expected in edits:
            with self.subTest(expected=expected):
                self.edit(path, edit)
                with self.assertRaisesRegex(ValueError, expected):
                    compare(**self.inputs)
                self.restore()

    def test_wrong_arm_budget_parameter_count_or_evaluation_checkpoint_rejected(self):
        path = self.inputs["dinov3_fits"][0]
        edits = [lambda x: x.update(arm="reference-v1"), lambda x: x["plan"].update(steps=201),
                 lambda x: x.update(parameter_count=410038)]
        for edit in edits:
            self.edit(path, edit)
            with self.assertRaisesRegex(ValueError, "fixed completed"):
                compare(**self.inputs)
            self.restore()
        self.edit(self.inputs["dinov3_evaluations"][0], lambda x: x.update(checkpoint_sha256="0" * 64))
        with self.assertRaisesRegex(ValueError, "checkpoint"):
            compare(**self.inputs)

    def test_corpus_and_feature_identity_order_source_binding(self):
        path = self.inputs["dinov3_manifest"]
        edits = [(lambda x: x.update(feature_version=VERSIONS["dinov2"]), "official backbone"),
                 (lambda x: x.update(corpus_sha256="0" * 64), "shared corpus"),
                 (lambda x: x["scenes"].reverse(), "ordering"),
                 (lambda x: x["scenes"][0].update(source_sha256="0" * 64), "source scene"),
                 (lambda x: x["scenes"].pop(), "complete feature")]
        for edit, expected in edits:
            self.edit(path, edit)
            with self.assertRaisesRegex(ValueError, expected):
                compare(**self.inputs)
            self.restore()
        self.replace(self.corpus / COHORT[0][0], b"changed-RGB-or-labels")
        with self.assertRaisesRegex(ValueError, "artifact bytes"):
            compare(**self.inputs)

    def test_equal_manifest_claims_cannot_hide_actual_mask_difference(self):
        path = self.feature_paths["dinov3"] / COHORT[0][0]
        mask = np.ones((80, 2), bool); mask[0, 0] = False
        self.replace(path, feature_bytes(mask))
        self.edit(self.inputs["dinov3_manifest"], lambda x: x["scenes"][0].update(sha256=sha(path)))
        with self.assertRaisesRegex(ValueError, "region_known masks differ"):
            compare(**self.inputs)

    def test_missing_seed_and_duplicate_seed_rejected(self):
        args = {**self.inputs, "dinov3_fits": self.inputs["dinov3_fits"][:1]}
        with self.assertRaisesRegex(ValueError, "both fixed seeds"):
            compare(**args)
        args = {**self.inputs, "dinov3_fits": [self.inputs["dinov3_fits"][0]] * 2}
        with self.assertRaisesRegex(ValueError, "duplicate"):
            compare(**args)

    def test_pairwise_equal_but_cross_seed_coverage_change_rejected(self):
        for label in ("dinov2", "dinov3"):
            self.edit(self.inputs[label + "_evaluations"][-1],
                      lambda x: [r.update(seconds=601.) for r in x["scenes"]], True)
        with self.assertRaisesRegex(ValueError, "across frozen seeds"):
            compare(**self.inputs)


if __name__ == "__main__":
    unittest.main()
