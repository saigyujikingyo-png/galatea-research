"""The expansion plan reproduces the blueprint's totals exactly (DISTILL-CORPUS-BLUEPRINT sections 2.2, 2.3, 2.6, 3.3)."""
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import check_seed as cs  # noqa: E402
import expand_plan as ep  # noqa: E402


class Totals(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.units = ep.units()
        cls.s = ep.summary(cls.units)

    def test_categories(self):
        self.assertEqual(self.s["lines_per_category"], cs.PLAN_TOTAL)
        self.assertEqual(self.s["total_lines"], 7000)
        self.assertEqual(self.s["unique_texts"], 5560)

    def test_anchors(self):
        self.assertEqual(self.s["lines_per_anchor"], {"study_daily": 2660, "late_night_low": 1000, "curious_light": 1000,
                                                      "gentle_steady": 940, "tired_flat": 780, "mid": 620})

    def test_pairs(self):
        self.assertEqual(self.s["pair_exclusions"], {a: 120 for a in ep.NONDEFAULT})
        for c, g in cs.PLAN_PAIRED_GROUPS.items():
            self.assertEqual(sum(u["n"] for u in self.units if u["kind"] == "pair" and u["category"] == c), g)
        for u in self.units:
            if u["kind"] == "pair":
                self.assertEqual(len(u["anchors"]), 4)
                self.assertEqual(u["anchors"][0], "study_daily")
                if u["category"] == "emotional_steady":
                    self.assertNotIn("curious_light", u["anchors"])
                if u["category"] == "banter_curious":
                    self.assertNotIn("gentle_steady", u["anchors"])
        for c in cs.CATEGORIES:
            g = cs.PLAN_PAIRED_GROUPS[c]
            long_groups = sum(u["n"] for u in self.units if u["kind"] == "pair" and u["category"] == c and u["length"] == "L")
            self.assertLessEqual(long_groups, 0.15 * g + 1e-9)

    def test_duplex_and_zeros(self):
        self.assertEqual(self.s["duplex_subcat_lines"], ep.DUPLEX_SUBCAT_TOTAL)
        for u in self.units:
            if u["kind"] == "single" and u["category"] == "emotional_steady":
                self.assertNotEqual(u["anchor"], "curious_light")
            if u["kind"] == "single" and u["category"] == "banter_curious":
                self.assertNotEqual(u["anchor"], "gentle_steady")
            if u["subcat"] in ("backchannel", "think_opener"):
                self.assertEqual((u["length"], u["mix"]), ("XS", "M0"))

    def test_batches(self):
        bs = ep.batches(self.units)
        for b in bs:
            self.assertLessEqual(b["n_request"], ep.MAX_PAIR_BATCH if b["kind"] == "pair" else ep.MAX_SINGLE_BATCH)
        for ui, u in enumerate(self.units):
            got = sum(b["n_request"] for b in bs if b["unit"] == ui)
            self.assertGreaterEqual(got, u["n"] * ep.OVERGEN - 1e-9)


if __name__ == "__main__":
    unittest.main()
