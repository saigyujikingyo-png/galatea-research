"""Corpus arithmetic tests use fresh fixture seeds, not the evaluation split."""
import unittest
from unittest.mock import patch
from pathlib import Path
import tempfile
import hashlib
import numpy as np
from corpus import make_scene, write_corpus, SPLITS


class CorpusMechanisms(unittest.TestCase):
    def test_related_variants_share_split_and_groups_do_not_overlap(self):
        groups = [set(v) for v in SPLITS.values()]
        for i, group in enumerate(groups):
            for other in groups[i+1:]:
                self.assertFalse(group & other)


    def test_manifest_digest_matches_actual_file_bytes(self):
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp)/"fresh"
            with patch("corpus.SPLITS", {"train": range(1)}), patch("corpus.SCENARIOS", ("approach",)):
                result = write_corpus(out)
            self.assertEqual(result["manifestSha256"], hashlib.sha256((out/"manifest.json").read_bytes()).hexdigest())
            self.assertNotIn(b"\r\n", (out/"manifest.json").read_bytes())

    def test_repeatable_images_and_no_query_side_effect(self):
        a = make_scene(42, "active_present", frames=12)
        b = make_scene(42, "active_absent", frames=12)
        np.testing.assert_array_equal(a["rgb"], b["rgb"])
        np.testing.assert_array_equal(a["geometry"], b["geometry"])
        self.assertFalse(np.array_equal(a["query_rgb"], b["query_rgb"]))
        self.assertGreater(a["active_target"].sum(), 0)
        self.assertEqual(b["active_target"].sum(), 0)
        np.testing.assert_array_equal(a["rgb"], make_scene(42, "active_present", frames=12)["rgb"])

    def test_missingness_is_not_a_negative_presence_label(self):
        scene = make_scene(987, "occlusion", frames=24)
        self.assertFalse(scene["observed"][11])
        self.assertFalse(scene["known"][11].any())
        self.assertTrue(scene["visible"][11].any())
        self.assertTrue((scene["dt"] > 0).all())
        self.assertEqual(scene["known"].dtype, np.bool_)
        self.assertGreater(scene["passive_target"].sum(), 0)

    def test_nuisance_flicker_is_not_labelled_meaningful(self):
        scene = make_scene(82, "flicker", frames=12)
        self.assertEqual(scene["passive_target"].sum(), 0)
        self.assertEqual(scene["scene_target"].sum(), 0)
        self.assertFalse(np.array_equal(scene["rgb"][0, :48, 80:], scene["rgb"][1, :48, 80:]))

    def test_approach_and_retreat_have_distinct_future_motion(self):
        a, b = (make_scene(64, s, frames=12) for s in ("approach", "retreat"))
        self.assertGreater(a["passive_target"].sum(), 0)
        self.assertEqual(b["passive_target"].sum(), 0)
        self.assertTrue(np.any(a["geometry"][-1, :, 2] > a["geometry"][0, :, 2]+.1))
        self.assertTrue(np.any(b["geometry"][-1, :, 2] < b["geometry"][0, :, 2]-.1))


if __name__ == "__main__":
    unittest.main()
