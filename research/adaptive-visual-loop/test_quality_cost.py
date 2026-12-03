import copy
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

from cost_fixture import ARMS, FAMILIES, HEIGHT, WIDTH, errors, periphery, recognize, render, replay
from quality_cost import compare, native_report, score
from paced_detail import inspection_due


def row(arm, image, seed=None, variant=0, error=.2, unknown=0., calls=6):
    return dict(arm=arm, image_id=image, seed=seed, variant=variant, errors=[error] * 2,
                unknown=[unknown] * 2, calls=calls, preprocess_pixels=1024 * calls,
                times=[0., .5], complete=True)


class PairedCostTests(unittest.TestCase):
    def setUp(self):
        self.design = dict(images=(1, 2), variants=(0,), arms={"fixed": (None,), "adapt": (31, 47)},
                           reference="fixed", grid=(0., .5))
        self.rows = [row("fixed", i) for i in (1, 2)]
        self.rows += [row("adapt", 1, s, error=e, calls=2) for s, e in ((31, .3), (47, .5))]
        self.rows += [row("adapt", 2, s, error=.1, unknown=.25, calls=3) for s in (31, 47)]

    def test_break_even_is_source_paired_not_pooled_over_seeds(self):
        report = compare(self.rows, **self.design)
        arm = report["arms"]["adapt"]
        self.assertEqual(report["original_source_count"], 2)
        self.assertEqual(arm["mean"]["calls"], 2.5)
        self.assertAlmostEqual(arm["required_error_margin"], .2)
        self.assertAlmostEqual(arm["required_unknown_margin"], .25)
        self.assertAlmostEqual(arm["share_of_reference_calls_saved"], 3.5 / 6)
        self.assertIsNone(arm["every_source_quality_and_mean_cost_within_margins"])
        self.assertFalse(compare(self.rows, **self.design, margins=(.19, .26))["arms"]["adapt"]
                         ["every_source_quality_and_mean_cost_within_margins"])
        self.assertTrue(compare(self.rows, **self.design, margins=(.21, .26))["arms"]["adapt"]
                        ["every_source_quality_and_mean_cost_within_margins"])

    def test_mean_cost_can_improve_even_when_a_difficult_scene_uses_all_credits(self):
        rows = copy.deepcopy(self.rows)
        for item in rows:
            if item["arm"] == "adapt" and item["image_id"] == 2:
                item.update(calls=6, preprocess_pixels=6144)
        got = compare(rows, **self.design, margins=(1, 1))["arms"]["adapt"]
        self.assertGreater(got["share_of_reference_calls_saved"], 0)
        self.assertFalse(got["cheaper_on_every_source"])
        self.assertTrue(got["every_source_quality_and_mean_cost_within_margins"])
        self.assertTrue(got["mean_quality_and_cost_within_margins"])

    def test_frontier_requires_all_quality_and_cost_coordinates(self):
        design = dict(self.design, arms={"fixed": (None,), "extra": (31,), "cheap": (47,)})
        rows = [row("fixed", i) for i in (1, 2)]
        rows += [row("extra", i, 31, calls=7) for i in (1, 2)]
        rows += [row("cheap", i, 47, calls=3, unknown=.3) for i in (1, 2)]
        result = compare(rows, **design, margins=(0, .2))
        self.assertEqual(set(result["observed_pareto_arms"]), {"fixed", "cheap"})
        self.assertFalse(result["arms"]["cheap"]["mean_quality_and_cost_within_margins"])

    def test_incomplete_duplicate_or_missing_trajectories_cannot_shrink_denominator(self):
        for rows in (self.rows[:-1], self.rows + [self.rows[0]], [*self.rows[:-1], dict(self.rows[-1], complete=False)],
                     [*self.rows[:-1], dict(self.rows[-1], times=[0, .51])]):
            with self.subTest(rows=len(rows)), self.assertRaises(ValueError):
                compare(rows, **self.design)

    def test_unknown_and_last_labeled_tick_count(self):
        record = dict(self.rows[0], errors=[0, 1], unknown=[0, 1], crop_pixels=7, model_calls=0, mean_error=0)
        result = score(record, (0., .5))
        self.assertEqual((result.error, result.unknown, result.input_pixels), (.5, .5, 6144))
        self.assertEqual(result.calls, 6)
        for patch in (dict(errors=[0, None]), dict(unknown=[0, float("nan")]),
                      dict(calls=2, preprocess_pixels=0), dict(unknown=[0, 1.1])):
            with self.subTest(patch=patch), self.assertRaises(ValueError):
                score(dict(record, **patch), (0., .5))

    def test_archive_identity_checked_before_reporting(self):
        with TemporaryDirectory() as td:
            path = Path(td) / "evaluation.json"
            path.write_text("[]", encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "frozen"):
                native_report(path, None)

    def test_unit_and_time_grid(self):
        for kwargs in (dict(margins=(.1,)), dict(margins=(.1, -1)),
                       dict(grid=(0, .2, .55)), dict(grid=(.1, .2))):
            with self.subTest(kwargs=kwargs), self.assertRaises(ValueError):
                compare(self.rows, **dict(self.design, **kwargs))


class FixtureTests(unittest.TestCase):
    def test_changed_detail_can_be_invisible_to_periphery(self):
        for variant in (0, 1):
            before, first = render("quiet-swap", variant, 20)
            after, second = render("quiet-swap", variant, 60)
            self.assertNotEqual(first, second)
            self.assertNotEqual(recognize(before), recognize(after))
            self.assertEqual(periphery(before), periphery(after))

    def test_shared_frames_with_uncached_recognizer_counts(self):
        for family in FAMILIES:
            frames = [render(family, 1, t) for t in range(90)]
            for arm in ARMS:
                with self.subTest(family=family, arm=arm):
                    result = replay(frames, arm)
                    self.assertEqual(len(result["errors"]), 90)
                    self.assertEqual(result["preprocess_pixels"], WIDTH * HEIGHT * result["calls"])
                    if arm == "dense":
                        self.assertEqual(result["calls"], 90)
                        self.assertEqual(sum(result["errors"]), 0)
                    elif arm.startswith("fixed"):
                        self.assertEqual(result["calls"], 3 if arm == "fixed3" else 6)
                    else:
                        self.assertLessEqual(result["calls"], 6)
                        self.assertGreaterEqual(result["calls"], 3)

    def test_pacing_retains_brightness_alerts_without_spending_all_credits_on_flicker(self):
        frames = [render("flicker", 0, t) for t in range(90)]
        raw, paced = (replay(frames, arm) for arm in ("adaptive6", "paced6"))
        self.assertGreater(raw["brightness_alerts"], 0)
        self.assertEqual(raw["brightness_alerts"], paced["brightness_alerts"])
        self.assertLess(paced["calls"], raw["calls"])
        self.assertFalse(inspection_due(14 / 30, 1, 6, 14 / 30, (10, 0), (0, 10)))
        self.assertTrue(inspection_due(.5, 1, 6, .5, (10, 0), (0, 10)))

    def test_eight_bit_quantization_noise_cannot_trigger_a_semantic_scan(self):
        dark = (8.,) * 32
        ripple = (8., 9.) * 16
        self.assertFalse(inspection_due(.5, 1, 6, .5, ripple, dark))
        self.assertTrue(inspection_due(.7, 1, 6, .7, ripple, dark))

    def test_policy_does_not_see_the_evaluator_labels(self):
        frames = [render("moving", 0, t) for t in range(90)]
        changed = [(pixels, None) for pixels, _ in frames]
        original, relabeled = (replay(tape, "adaptive6") for tape in (frames, changed))
        self.assertEqual(original["calls"], relabeled["calls"])
        self.assertNotEqual(original["errors"], relabeled["errors"])
        self.assertEqual(errors((10, 0), None), (1., 1.))


if __name__ == "__main__":
    unittest.main()
