import hashlib
import json
from pathlib import Path
import tempfile
import unittest

from compare import compare, PLAN


class ComparisonTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.fits, self.evals = [], []
        for seed in (1701, 2701):
            for arm in ("reset", "carry"):
                root = Path(self.tmp.name)/f"{seed}-{arm}"
                root.mkdir()
                checkpoint = f"synthetic-checkpoint-{seed}-{arm}".encode()
                (root/"final.pt").write_bytes(checkpoint)
                fit = {"seed": seed, "arm": arm, "plan": PLAN,
                       "feature_version": "synthetic-v2", "feature_manifest_sha256": "features",
                       "initial_tensors_sha256": str(seed), "batch_values_sha256": str(seed),
                       "final_sha256": hashlib.sha256(checkpoint).hexdigest(),
                       "status": "FIT_COMPLETED_NOT_QUALITY_ACCEPTED"}
                evaluation = {"seed": seed, "arm": arm, "plan": PLAN, "split": "sealed",
                              "checkpoint_sha256": fit["final_sha256"],
                              "feature_manifest_sha256": "features",
                              "scenes": [{"scene": f"group-{g:02}-{s}.npz", "group": g}
                                         for g in (20, 21, 22, 23) for s in
                                         ("approach", "retreat", "flicker", "occlusion", "active_present",
                                          "active_absent", "view_shift", "background_change")],
                              "scene_macro": {"miss_rate": .5 if arm == "reset" else .4,
                                              "false_focus_per_minute": .1, "geometry_mse": .1,
                                              "active_acquisition": .85,
                                              "unsupported_query_selection_rate": .02}}
                self.fits.append(root/"fit.json")
                self.evals.append(root/"metrics.json")
                self.fits[-1].write_text(json.dumps(fit), encoding="utf-8")
                self.evals[-1].write_text(json.dumps(evaluation), encoding="utf-8")

    def change(self, path, edit):
        value = json.loads(path.read_text(encoding="utf-8"))
        edit(value)
        path.write_text(json.dumps(value), encoding="utf-8")

    def test_both_seeds_and_secondary_pass(self):
        result = compare(self.fits, self.evals)
        self.assertEqual(result["primary"], "PASS")
        self.assertTrue(result["secondary_pass_both_seeds"])
        self.assertEqual([r["seed"] for r in result["seeds"]], [1701, 2701])

    def test_one_negative_seed_is_retained_not_selected_away(self):
        self.change(self.evals[-1], lambda v: v["scene_macro"].update(miss_rate=.55))
        result = compare(self.fits, self.evals)
        self.assertEqual(result["primary"], "FAIL")
        self.assertEqual([r["primary"] for r in result["seeds"]], ["PASS", "FAIL"])

    def test_zero_baseline_cannot_demonstrate_relative_improvement(self):
        for p in self.evals:
            self.change(p, lambda v: v["scene_macro"].update(miss_rate=0.))
        result = compare(self.fits, self.evals)
        self.assertEqual(result["primary"], "INCONCLUSIVE")
        self.assertIsNone(result["seeds"][0]["relative_miss_reduction"])

    def test_missing_secondary_does_not_invent_pass_or_erase_primary(self):
        self.change(self.evals[-1], lambda v: v["scene_macro"].update(active_acquisition=None))
        result = compare(self.fits, self.evals)
        self.assertEqual(result["primary"], "PASS")
        self.assertFalse(result["secondary_pass_both_seeds"])

    def test_mismatched_initialization_and_omitted_seed_refused(self):
        self.change(self.fits[-1], lambda v: v.update(initial_tensors_sha256="different"))
        with self.assertRaisesRegex(ValueError, "initialization"):
            compare(self.fits, self.evals)
        with self.assertRaisesRegex(ValueError, "both arms"):
            compare(self.fits[:2], self.evals[:2])

    def test_checkpoint_change_refused(self):
        self.fits[-1].with_name("final.pt").write_bytes(b"changed")
        with self.assertRaisesRegex(ValueError, "checkpoint bytes"):
            compare(self.fits, self.evals)

    def test_wrong_split_and_changed_cohort_refused(self):
        self.change(self.evals[-1], lambda v: v.update(split="dev"))
        with self.assertRaisesRegex(ValueError, "sealed"):
            compare(self.fits, self.evals)
        self.change(self.evals[-1], lambda v: v.update(split="sealed", scenes=[]))
        with self.assertRaisesRegex(ValueError, "cohort"):
            compare(self.fits, self.evals)

    def test_common_omission_in_all_arms_is_not_a_complete_cohort(self):
        for p in self.evals:
            self.change(p, lambda v: v["scenes"].pop())
        with self.assertRaisesRegex(ValueError, "complete unique sealed cohort"):
            compare(self.fits, self.evals)

    def test_duplicate_scene_cannot_replace_a_missing_scene(self):
        for p in self.evals:
            self.change(p, lambda v: v["scenes"].__setitem__(-1, v["scenes"][0]))
        with self.assertRaisesRegex(ValueError, "complete unique sealed cohort"):
            compare(self.fits, self.evals)

    def test_each_seed_must_cover_full_cohort_not_its_own_subset(self):
        for p in self.evals[2:]:
            self.change(p, lambda v: v["scenes"].pop(0))
        with self.assertRaisesRegex(ValueError, "complete unique sealed cohort"):
            compare(self.fits, self.evals)

    def test_unknown_geometry_cannot_hide_known_miss_failure(self):
        self.change(self.evals[-1], lambda v: v["scene_macro"].update(miss_rate=.55, geometry_mse=None))
        result = compare(self.fits, self.evals)
        self.assertEqual(result["primary"], "FAIL")
        self.assertIsNone(result["seeds"][-1]["checks"]["geometry_not_worse"])
        self.assertFalse(result["seeds"][-1]["checks"]["relative_miss_reduction_at_least_10_percent"])

    def test_unknown_miss_cannot_hide_known_false_focus_failure(self):
        self.change(self.evals[-1], lambda v: v["scene_macro"].update(miss_rate=None, false_focus_per_minute=.5))
        result = compare(self.fits, self.evals)
        self.assertEqual(result["primary"], "FAIL")
        self.assertIsNone(result["seeds"][-1]["checks"]["relative_miss_reduction_at_least_10_percent"])

    def test_regressing_from_zero_miss_baseline_is_a_failure(self):
        self.change(self.evals[0], lambda v: v["scene_macro"].update(miss_rate=0.))
        self.assertEqual(compare(self.fits, self.evals)["primary"], "FAIL")


if __name__ == "__main__":
    unittest.main()
