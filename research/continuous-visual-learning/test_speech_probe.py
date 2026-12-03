"""Sink accounting only; fake speakers are never performance evidence."""
import unittest
import numpy as np
from speech_probe import run_utterance, summarize_utterances


class Clock:
    def __init__(self):
        self.value = 0.
    def __call__(self):
        return self.value


class FakeSpeaker:
    def __init__(self, clock, *, first=.1, second=.3, ended=.4, internal_call=0., reason=None):
        self.clock = clock
        self.first, self.second, self.ended = first, second, ended
        self.internal_call, self.reason = internal_call, reason
    def say(self, text, lang, sink, cancelled, seed):
        self.clock.value = self.first
        sink(np.ones(4, dtype=np.float32), 0, 1)
        self.clock.value = self.second
        if not cancelled():
            sink(np.ones(5, dtype=np.float32), 1, 2)
            samples, reason = 9, self.reason or "eos"
        else:
            samples, reason = 4, "cancelled"
        self.clock.value = self.ended
        return {"t": {"call": self.internal_call}, "reason": reason, "frames": 2,
                "packets": [], "samples": samples}


class SpeechProbeAccounting(unittest.TestCase):
    def test_real_sink_contract_is_measured_without_audio_storage(self):
        clock = Clock()
        row = run_utterance(FakeSpeaker(clock), {"text": "fixture", "lang": "en", "seed": 1},
                            deadline=1., clock=clock)
        self.assertAlmostEqual(row["first_pcm_seconds"], .1)
        self.assertAlmostEqual(row["chunk_gaps_seconds"][0], .2)
        self.assertEqual(row["samples"], 9)
        self.assertTrue(row["returned_sample_count_matches"])
        self.assertNotIn("pcm", row)

    def test_cancel_and_global_deadline_reach_the_actual_predicate(self):
        for case, deadline, group in (({"cancel_after": .2}, 1., "cancel"), ({}, .2, "window")):
            clock = Clock()
            row = run_utterance(FakeSpeaker(clock),
                                {"text": "fixture", "lang": "en", "seed": 1, **case},
                                deadline=deadline, clock=clock)
            self.assertEqual(row["reason"], "cancelled")
            self.assertEqual(row["completion_group"], group)
            self.assertEqual(row["samples"], 4)
            self.assertEqual(row["samples_after_cancel"], 0)
            self.assertAlmostEqual(row["cancel_return_seconds"], .2)

    def test_entry_to_first_pcm_includes_internal_preparation(self):
        clock = Clock()
        speaker = FakeSpeaker(clock, first=2.1, second=2.3, ended=2.4, internal_call=2.)
        row = run_utterance(speaker, {"text": "fixture", "lang": "en", "seed": 1},
                            deadline=10., clock=clock)
        self.assertEqual(row["entry_at"], 0.)
        self.assertEqual(row["speaker_internal_call_at"], 2.)
        self.assertAlmostEqual(row["first_pcm_seconds"], 2.1)
        self.assertAlmostEqual(row["speaker_internal_first_pcm_seconds"], .1)

    def test_end_reasons_are_separate_cohorts_with_actual_denominators(self):
        specs = (
            ({}, {}, 1.),  # normal EOS
            ({"reason": "silence"}, {}, 1.),  # normal silence cut
            ({}, {"cancel_after": .2}, 1.),  # actual designated cancellation
            ({}, {}, .2),  # window cancellation
            ({"first": 2.1, "second": 2.3, "ended": 2.4, "reason": "cap"}, {}, 10.),
            ({"reason": "unexpected"}, {}, 1.),
            ({}, {"cancel_after": .6}, 1.),  # early EOS in a cancel-designated case
            ({}, {}, .35),  # normal EOS races beyond the window
        )
        rows = []
        for i, (speaker_args, case_args, deadline) in enumerate(specs):
            clock = Clock()
            row = run_utterance(FakeSpeaker(clock, **speaker_args),
                                {"text": "fixture", "lang": "en", "seed": i, **case_args},
                                deadline=deadline, clock=clock)
            row["index"] = i
            rows.append(row)
        groups = summarize_utterances(rows)
        self.assertEqual({key: value["utterances"] for key, value in groups.items()},
                         {"normal": 2, "cancel": 2, "window": 2, "cap": 1, "other": 1})
        self.assertEqual(sum(g["utterances"] for g in groups.values()), len(rows))
        self.assertEqual(groups["normal"]["row_indices"], [0, 1])
        self.assertEqual(groups["normal"]["first_pcm_count"], 2)
        self.assertEqual(groups["normal"]["gap_count"], 2)
        self.assertAlmostEqual(groups["normal"]["first_pcm_p95"], .1)
        self.assertAlmostEqual(groups["cap"]["first_pcm_p95"], 2.1)
        self.assertEqual(groups["cancel"]["reasons"], {"cancelled": 1, "eos": 1})
        self.assertEqual(groups["cancel"]["cancel_observed_count"], 1)
        self.assertEqual(groups["window"]["reasons"], {"cancelled": 1, "eos": 1})
        self.assertEqual(len(rows), 8)  # Every original row remains available.

    def test_cancel_before_pcm_keeps_empty_latency_denominators(self):
        clock = Clock()

        class SilentCancel:
            def say(self, text, lang, sink, cancelled, seed):
                clock.value = .3
                if not cancelled():
                    raise AssertionError("fixture should reach window cancellation")
                clock.value = .4
                return {"t": {"call": 0.}, "reason": "cancelled", "frames": 0,
                        "packets": [], "samples": 0}

        row = run_utterance(SilentCancel(), {"text": "fixture", "lang": "en", "seed": 1},
                            deadline=.2, clock=clock)
        groups = summarize_utterances([row])
        self.assertEqual(groups["window"]["utterances"], 1)
        self.assertEqual(groups["window"]["first_pcm_count"], 0)
        self.assertEqual(groups["window"]["gap_count"], 0)
        self.assertIsNone(groups["window"]["first_pcm_p95"])
        self.assertIsNone(groups["window"]["gap_p95"])
        self.assertEqual(groups["normal"]["utterances"], 0)


if __name__ == "__main__":
    unittest.main()
