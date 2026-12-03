"""CPU tests for emo_events.py: EVT-01 on synthetic signals, the EVT-02 window and grouping logic with a fake tagger,
extent refinement by word timestamps, the resumable detect run and the no-download guards (numpy, scipy, soundfile;
no model, no real audio).

python -B -m unittest test_emo_events -v
"""
import json
import math
import sys
import tempfile
import unittest
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
try:
    import numpy as np
    import scipy.signal  # noqa: F401
    import soundfile as sf
    MISSING = None
except ImportError as e:
    MISSING = f"{type(e).__name__}: {e}"
import emo_events as ee  # noqa: E402   (stdlib only at import time)

needs_dsp = unittest.skipIf(MISSING is not None, f"needs numpy, scipy and soundfile ({MISSING})")
SR = 44100


def voiced(seconds, rms_db=-20.0, f0=200.0, sr=SR):
    """Harmonic speech stand-in (1/k harmonics under a syllable envelope), scaled to rms_db."""
    t = np.arange(int(round(seconds * sr))) / sr
    y = sum(np.sin(2 * np.pi * k * f0 * t + 0.7 * k) / k for k in range(1, 13) if k * f0 < sr / 2 - 1000)
    y = y * (0.55 + 0.45 * np.sin(np.pi * 3.5 * t) ** 2)
    return y * 10 ** (rms_db / 20) / np.sqrt(np.mean(y ** 2))


def noise(seconds, rms_db, seed=1, sr=SR):
    y = np.random.default_rng(seed).standard_normal(int(round(seconds * sr)))
    return y * 10 ** (rms_db / 20) / np.sqrt(np.mean(y ** 2))


def silence(seconds, sr=SR):
    return np.zeros(int(round(seconds * sr)))


def asl(x, sr=SR):
    import pack_sft as ps
    return ps.integrated_loudness(x, sr)


@needs_dsp
class Evt01(unittest.TestCase):
    def test_breath_in_a_pause_is_found_with_its_duration_and_level(self):
        x = np.concatenate([silence(0.2), voiced(1.0), noise(0.3, -45.0), voiced(1.0), silence(0.2)])
        level = asl(x)
        segs = ee.evt01_segments(x, SR, level)
        self.assertEqual([s["position"] for s in segs], ["pause"], segs)
        s = segs[0]
        self.assertAlmostEqual(s["dur_ms"], 300, delta=40)
        self.assertAlmostEqual(s["t0"], 1.2, delta=0.04)
        self.assertAlmostEqual(s["level_db_re_asl"], -45.0 - level, delta=3.0)
        self.assertEqual((s["source"], s["extent"]), ("EVT-01", "frames"))

    def test_head_and_tail_positions(self):
        x = np.concatenate([noise(0.25, -42.0, 2), voiced(1.0), noise(0.25, -42.0, 3)])
        self.assertEqual([s["position"] for s in ee.evt01_segments(x, SR, asl(x))], ["head", "tail"])

    def test_short_quiet_or_inside_a_word_is_not_breath(self):
        short = np.concatenate([voiced(1.0), noise(0.05, -40.0), silence(0.2), voiced(1.0)])
        self.assertEqual(ee.evt01_segments(short, SR, asl(short)), [])                   # < 80 ms
        quiet = np.concatenate([voiced(1.0), noise(0.3, -75.0), voiced(1.0)])
        self.assertEqual(ee.evt01_segments(quiet, SR, asl(quiet)), [])                   # below ASL - 45 dB
        fricative = np.concatenate([voiced(1.0), noise(0.1, -30.0), voiced(1.0)])
        self.assertEqual(ee.evt01_segments(fricative, SR, asl(fricative)), [])           # gap < 150 ms: not a pause
        digital = np.concatenate([voiced(1.0), silence(0.4), voiced(1.0)])
        self.assertEqual(ee.evt01_segments(digital, SR, asl(digital)), [])

    def test_voicing_separates_harmonics_from_noise(self):
        ff = ee.frame_features(np.concatenate([voiced(0.5), noise(0.5, -20.0)]), SR)
        v = ff["voicing"]
        self.assertGreater(float(np.median(v[5:40])), 0.8)
        self.assertLess(float(np.median(v[60:90])), 0.3)
        self.assertGreater(float(np.median(ff["flatness"][60:90])), 0.3)


class Windows(unittest.TestCase):
    def test_window_starts_cover_the_clip(self):
        self.assertEqual(ee.window_starts(3.2), [0.0, 0.5, 1.0, 1.5, 2.0, 2.5])
        self.assertEqual(ee.window_starts(1.0), [0.0])
        self.assertEqual(ee.window_starts(0.4), [0.0])

    def test_fake_tagger_groups_and_merges_overlapping_windows(self):
        frames = ee.FakeTagger([(1.2, 2.0, "Laughter", 0.8)]).frames([0.0] * 32000, 10000)    # 3.2 s
        dets = ee.detections(frames)
        self.assertEqual(len(dets), 1)
        d = dets[0]
        self.assertEqual((d["kind"], d["group"], d["label"], d["t0"], d["t1"], d["peak"], d["extent"], d["dur_ms"]),
                         ("event", "laugh", "Laughter", 0.5, 2.5, 0.8, "windows", 2000))

    def test_separate_events_stay_separate(self):
        frames = ee.FakeTagger([(0.2, 0.6, "Chuckle, chortle", 0.6), (2.4, 2.8, "Belly laugh", 0.9)]).frames([0.0] * 32, 10)
        dets = ee.detections(frames)
        self.assertEqual([(d["group"], d["t0"], d["t1"], d["label"]) for d in dets],
                         [("laugh", 0.0, 1.0, "Chuckle, chortle"), ("laugh", 2.0, 3.2, "Belly laugh")])

    def test_threshold_edge_and_never_list(self):
        at = ee.detections(ee.FakeTagger([(1.0, 2.0, "Screaming", ee.THRESHOLD)]).frames([0.0] * 30, 10))
        self.assertEqual([(d["kind"], d["group"]) for d in at], [("never", "screaming")])
        below = ee.detections(ee.FakeTagger([(1.0, 2.0, "Screaming", ee.THRESHOLD - 1e-4)]).frames([0.0] * 30, 10))
        self.assertEqual(below, [])
        mixed = ee.detections(ee.FakeTagger([(0.0, 3.0, "Giggle", 0.7), (0.0, 3.0, "Sigh", 0.5),
                                             (0.0, 3.0, "Crying, sobbing", 0.5)]).frames([0.0] * 30, 10))
        self.assertEqual(sorted((d["kind"], d["group"]) for d in mixed),
                         [("event", "sob"), ("never", "giggle"), ("other", "sigh")])

    def test_missing_labels_are_reported(self):
        tagger = ee.FakeTagger(labels=[lab for lab in ee.CLASS_GROUPS if lab != "Yawn"])
        self.assertEqual(tagger.missing_labels(), ["Yawn"])
        self.assertNotIn("Yawn", tagger.frames([0.0] * 20, 10)[0][2])

    @needs_dsp
    def test_backend_frames_resample_and_pad(self):
        seen = {}

        class Const(ee.EventTagger):
            rate = 16000
            labels = ("Speech", "Laughter")

            def window_probs(self, batch):
                seen["shape"] = batch.shape
                return np.tile([0.9, 0.7], (len(batch), 1))
        frames = Const().frames(np.zeros(int(2.2 * SR)), SR)
        self.assertEqual(seen["shape"], (4, 16000))
        self.assertEqual([f[0] for f in frames], [0.0, 0.5, 1.0, 1.5])
        self.assertAlmostEqual(frames[-1][1], 2.2, places=6)
        self.assertEqual(frames[0][2], {"Laughter": 0.7})       # only watched labels


@needs_dsp
class Refine(unittest.TestCase):
    def test_words_narrow_a_window_detection(self):
        x = np.concatenate([voiced(1.0), noise(0.6, -26.0, 4), voiced(1.0)])
        level = asl(x)
        det = {"kind": "event", "group": "laugh", "t0": 0.5, "t1": 2.0, "extent": "windows", "dur_ms": 1500}
        ee.refine(det, x, SR, level, [(0.0, 1.0), (1.6, 2.6)])
        self.assertEqual(det["extent"], "words")
        self.assertAlmostEqual(det["t0"], 1.0, delta=0.03)
        self.assertAlmostEqual(det["t1"], 1.6, delta=0.03)
        self.assertAlmostEqual(det["dur_ms"], 600, delta=40)
        self.assertAlmostEqual(det["level_db_re_asl"], -26.0 - level, delta=2.0)
        self.assertEqual((det["window_t0"], det["window_t1"]), (0.5, 2.0))

    def test_nothing_outside_the_words_keeps_the_window(self):
        x = voiced(2.0)
        det = {"kind": "event", "group": "laugh", "t0": 0.5, "t1": 1.5, "extent": "windows", "dur_ms": 1000}
        ee.refine(det, x, SR, asl(x), [(0.0, 2.0)])
        self.assertEqual((det["extent"], det["t0"], det["t1"]), ("windows", 0.5, 1.5))


@needs_dsp
class Detect(unittest.TestCase):
    def test_run_detect_writes_rows_and_resumes(self):
        with tempfile.TemporaryDirectory() as d:
            d = Path(d)
            x = np.concatenate([voiced(1.0), noise(0.3, -45.0), voiced(1.0)])
            sf.write(str(d / "a.flac"), x, SR, subtype="PCM_24")
            items = [{"job_id": "a", "path": str(d / "a.flac")}, {"job_id": "b", "path": str(d / "missing.flac")}]
            tagger = ee.FakeTagger([(0.9, 1.4, "Gasp", 0.6)])
            out = d / "events.jsonl"
            n = ee.run_detect(items, tagger, out, run_info={"backend": "fake"},
                              words_by_job={"a": [(0.0, 1.0), (1.3, 2.3)]})
            self.assertEqual(n, 2)
            rows = {r["job_id"]: r for r in ee.read_jsonl(out)}
            a = rows["a"]
            self.assertEqual((a["backend"], a["threshold"], a["sample_rate"]), ("fake", ee.THRESHOLD, SR))
            self.assertEqual([s["position"] for s in a["evt01"]], ["pause"])
            gasp = [g for g in a["detections"] if g["group"] == "gasp"]
            self.assertEqual(len(gasp), 1)
            self.assertEqual(gasp[0]["extent"], "words")                         # narrowed to the pause
            self.assertLess(gasp[0]["dur_ms"], 400)
            self.assertTrue(all(set(f[2]) <= set(ee.CLASS_GROUPS) for f in a["frames"]))
            self.assertIn("error", rows["b"])
            self.assertEqual(ee.run_detect(items, tagger, out), 0)                # resumable
            self.assertEqual(len(ee.read_jsonl(out)), 2)

    def test_short_clip_is_measured_not_an_error(self):
        # under 400 ms (a short exclamation): pack_sft's one-block level, where it used to be an error row (EVT:error)
        with tempfile.TemporaryDirectory() as d:
            p, out = Path(d) / "short.flac", Path(d) / "events.jsonl"
            sf.write(str(p), voiced(0.25), SR, subtype="PCM_24")
            self.assertEqual(ee.run_detect([{"job_id": "s", "path": str(p)}], ee.FakeTagger([]), out), 1)
            row = ee.read_jsonl(out)[0]
        self.assertNotIn("error", row)
        self.assertAlmostEqual(row["asl_db"], -20.7, delta=1.0)

    def test_stub_backend_stops_the_run(self):
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "a.wav"
            sf.write(str(p), voiced(1.0), SR)
            with self.assertRaises(NotImplementedError):
                ee.run_detect([{"job_id": "a", "path": str(p)}], ee.BeatsTagger("beats.pt"), Path(d) / "o.jsonl")


class NoDownload(unittest.TestCase):
    def test_panns_refuses_missing_or_small_checkpoints_before_import(self):
        with self.assertRaises(SystemExit):
            ee.PannsCnn14Tagger("does-not-exist.pth")
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "tiny.pth"
            p.write_bytes(b"0" * 1024)
            with self.assertRaises(SystemExit) as cm:
                ee.PannsCnn14Tagger(p)
            self.assertIn("300 MB", str(cm.exception))
        self.assertNotIn("panns_inference", sys.modules)

    def test_words_from_asr(self):
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "asr.jsonl"
            p.write_text(json.dumps({"job_id": "a", "engine": "paraformer", "transcript": "好的",
                                     "timestamps": [["好", 0.1, 0.3], ["的", 0.3, 0.5], ["bad"]]}) + "\n", encoding="utf-8")
            self.assertEqual(ee.words_from_asr([p]), {"a": [(0.1, 0.3), (0.3, 0.5)]})


if __name__ == "__main__":
    unittest.main()
