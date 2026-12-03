import unittest
from dataclasses import replace
from latest_frame import LatestFrame, Snapshot


class LatestMechanisms(unittest.TestCase):
    def setUp(self):
        self.channel = LatestFrame(max_bytes=64)
        self.channel.open_epoch("camera", "epoch1", "edge-mono", 10.)
        self.frame = Snapshot("camera", "epoch1", 0, 10.2, "edge-mono",
                              4, 4, "fixture", b"frame-zero")

    def test_slow_consumer_gets_only_latest_without_queuing(self):
        self.assertTrue(self.channel.publish(self.frame))
        held = self.channel.take_after(None)
        for i in range(1, 20):
            self.assertTrue(self.channel.publish(replace(self.frame, sample_seq=i,
                                                        captured_at=10.2+i*.01)))
        latest = self.channel.take_after(held.cursor)
        self.assertEqual(latest.sample_seq, 19)
        self.assertIsNone(self.channel.take_after(latest.cursor))
        self.assertTrue(self.channel.result_still_usable(held, now=10.5, max_age=.5))
        self.assertFalse(self.channel.result_still_usable(held, now=11., max_age=.5))

    def test_close_and_new_epoch_discard_inflight_result(self):
        self.channel.publish(self.frame)
        held = self.channel.take_after(None)
        self.channel.close()
        self.assertIsNone(self.channel.take_after(None))
        self.assertFalse(self.channel.publish(replace(self.frame, sample_seq=1)))
        self.assertFalse(self.channel.result_still_usable(held, now=10.3, max_age=1.))
        with self.assertRaises(ValueError):
            self.channel.open_epoch("camera", "epoch1", "edge-mono", 11.)
        self.channel.open_epoch("camera", "epoch2", "edge-mono", 11.)
        self.assertFalse(self.channel.result_still_usable(held, now=11.1, max_age=2.))
        self.assertTrue(self.channel.publish(replace(self.frame, source_epoch="epoch2", captured_at=11.1)))

    def test_duplicate_and_foreign_frames_do_not_replace_latest(self):
        self.channel.publish(self.frame)
        self.assertFalse(self.channel.publish(replace(self.frame, pixels=b"same-seq")))
        self.assertFalse(self.channel.publish(replace(self.frame, clock="wall", sample_seq=1)))
        self.assertFalse(self.channel.publish(replace(self.frame, captured_at=9., sample_seq=1)))
        self.assertIs(self.channel.take_after(None), self.frame)


    def test_consumer_cursor_survives_epoch_change_and_sequence_reset(self):
        prior = replace(self.frame, sample_seq=19)
        self.channel.publish(prior)
        cursor = self.channel.take_after(None).cursor
        self.channel.close()
        self.channel.open_epoch("camera", "epoch2", "edge-mono", 11.)
        new = replace(self.frame, source_epoch="epoch2", sample_seq=0, captured_at=11.1)
        self.channel.publish(new)
        self.assertIs(self.channel.take_after(cursor), new)
        self.assertIsNone(self.channel.take_after(new.cursor))

    def test_payload_is_bounded_and_immutable(self):
        for pixels in (b"x"*65, bytearray(b"mutable")):
            with self.assertRaises(ValueError):
                self.channel.publish(replace(self.frame, pixels=pixels))
        self.assertIsNone(self.channel.take_after(None))


if __name__ == "__main__":
    unittest.main()
