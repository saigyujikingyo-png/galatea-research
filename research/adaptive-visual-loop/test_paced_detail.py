"""Synthetic CPU integration with the existing finite visual scene and budget."""

import unittest

import numpy as np

from loop import AdaptiveLoop, DetailBudget, DetailResult, GrayFrame, Stamp
from paced_detail import PacedDetailPolicy, paced_features


def capture(seq, t, where=0, epoch="e1", bright=0):
    gray = np.full((16, 32), 20 + bright, dtype=np.uint8)
    gray[1:4, where:where + 4] = 180 + bright
    stamp = Stamp("body", "session", "synthetic", epoch, seq, t, "clock", 32, 16)
    return GrayFrame(stamp, gray), np.repeat(gray[:, :, None], 3, axis=2)


def send(loop, capture_pair):
    frame, rgb = capture_pair
    return loop.tick(frame, rgb, features=paced_features(frame.gray))


def consumer(delay=0.):
    def detect(view):
        y, x = np.where(view.rgb[:, :, 0] >= 150)
        detections = (((float(x.min()) / 32, float(y.min()) / 16,
                        float(x.max() - x.min() + 1) / 32, float(y.max() - y.min() + 1) / 16),
                       1, .9),)
        return DetailResult(view, detections, view.parent_stamp.t + delay)
    return detect


class PacedIntegrationTests(unittest.TestCase):
    def make_loop(self, budget=6, delay=0.):
        return AdaptiveLoop(PacedDetailPolicy(), consumer(delay), "fixture",
                            DetailBudget(budget, budget * 640 * 640))

    def test_full_analysis_grid_preserves_off_center_and_edge_pixels(self):
        gray = np.zeros((17, 33), dtype=np.uint8)
        gray[-1, -1] = 255
        luma = paced_features(gray)[None]["paced_luma"]
        self.assertEqual(len(luma), 32)
        self.assertEqual(sum(x > 0 for x in luma), 1)
        self.assertAlmostEqual(luma[-1], 255 / 25)

    def test_existing_loop_consumes_and_caches_actual_result(self):
        loop = self.make_loop()
        frame = capture(5, 101.)
        result = send(loop, frame)
        self.assertTrue(result["detail_executed"])
        self.assertTrue(result["objects"])
        self.assertIs(send(loop, frame), result)
        self.assertEqual(loop.budget.calls, 1)
        self.assertEqual(loop.budget.pixels, 640 * 640)

    def test_credits_follow_source_time_not_frame_count(self):
        loop = self.make_loop()
        send(loop, capture(0, 300.))
        self.assertFalse(send(loop, capture(21, 300.42))["detail_executed"])
        result = send(loop, capture(43, 300.75))
        self.assertTrue(result["detail_executed"])
        self.assertEqual(loop.budget.calls, 2)

    def test_pending_result_and_existing_budget_are_honored(self):
        loop = self.make_loop(budget=2, delay=1.)
        first = send(loop, capture(0, 100.))
        self.assertTrue(first["pending"])
        self.assertFalse(first["objects"])
        awaiting = send(loop, capture(1, 100.75))
        self.assertFalse(awaiting["detail_executed"])
        self.assertTrue(awaiting["pending"])
        self.assertTrue(send(loop, capture(2, 101.1))["detail_executed"])
        second_domain = capture(0, 200., epoch="e2")
        loop.begin_domain(second_domain[0].stamp)
        self.assertFalse(send(loop, second_domain)["detail_executed"])
        self.assertEqual(loop.budget.calls, 2)

    def test_failed_attempt_is_charged_and_identical_capture_does_not_replay(self):
        def broken(view):
            raise RuntimeError("injected recognizer failure")
        loop = AdaptiveLoop(PacedDetailPolicy(), broken, "fixture", DetailBudget(2, 2 * 640 * 640))
        frame = capture(0, 3.)
        with self.assertRaisesRegex(RuntimeError, "injected"):
            send(loop, frame)
        self.assertEqual(send(loop, frame)["error"], "RuntimeError")
        self.assertEqual(loop.budget.calls, 1)


if __name__ == "__main__":
    unittest.main()
