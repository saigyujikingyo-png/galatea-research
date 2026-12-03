"""Tests for rl_reward.py (numpy + stdlib; Japanese cases need fugashi and are skipped without it) and the worker
protocol (a stand-in worker script, no models)."""
import json
import math
import os
import sys
import tempfile
import textwrap
import unittest
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import rl_reward as R  # noqa: E402

try:
    import numpy as np
except ImportError:  # pragma: no cover
    np = None


def tone(seconds, f0=180.0, sr=24000, amp=0.3, glide=0.0):
    t = np.arange(int(seconds * sr)) / sr
    f = f0 * (1 + glide * t / max(seconds, 1e-9))
    return (amp * np.sin(2 * np.pi * np.cumsum(f) / sr)).astype(np.float32)


@unittest.skipIf(np is None, "numpy")
class Audio(unittest.TestCase):
    def test_bounds_and_levels(self):
        sr = 24000
        y = np.concatenate([np.zeros(int(0.5 * sr), np.float32), tone(1.0), np.zeros(int(0.3 * sr), np.float32)])
        m = R.measure_audio(y, sr)
        self.assertAlmostEqual(m["seconds"], 1.8, places=2)
        self.assertAlmostEqual(m["head_s"], 0.5, delta=0.03)
        self.assertAlmostEqual(m["tail_s"], 0.3, delta=0.04)
        self.assertAlmostEqual(m["speech_s"], 1.0, delta=0.05)
        self.assertAlmostEqual(m["level_db"], 20 * math.log10(0.3 / math.sqrt(2)), delta=0.5)

    def test_pitch_range_flat_versus_glide(self):
        flat = R.measure_audio(tone(1.5, 200.0), 24000)
        glide = R.measure_audio(tone(1.5, 150.0, glide=1.0), 24000)
        self.assertLess(flat["f0_range_st"], 0.5)
        self.assertGreater(glide["f0_range_st"], 5.0)

    def test_pause_out_of_speech_time(self):
        sr = 24000
        y = np.concatenate([tone(0.5), np.zeros(int(0.4 * sr), np.float32), tone(0.5)])
        m = R.measure_audio(y, sr)
        self.assertAlmostEqual(m["speech_s"], 1.0, delta=0.06)

    def test_silence(self):
        m = R.measure_audio(np.zeros(24000, np.float32), 24000)
        self.assertEqual(m["speech_s"], 0.0)
        self.assertIsNone(m["level_db"])


class Content(unittest.TestCase):
    def test_engines_by_language(self):
        zh = R.content_errors("zh", "今天天气很好", {"paraformer": "今天天气很好", "whisper": "今天天汽很好"})
        self.assertEqual((zh["edits"], zh["engine"]), (0, "paraformer"))
        fallback = R.content_errors("zh", "今天天气很好", {"whisper": "今天天气很"})
        self.assertEqual((fallback["edits"], fallback["engine"]), (1, "whisper"))
        mix = R.content_errors("zh-en", "跑一下 tests 吧", {"paraformer": "跑一下特斯吧", "whisper": "跑一下 tests 吧"})
        self.assertEqual((mix["edits"], mix["engine"]), (0, "whisper"))
        en = R.content_errors("en", "Looks fine to me. Run it once more?", {"whisper": "Looks fine to me."})
        self.assertEqual(en["engine"], "whisper")
        self.assertGreater(en["ter"], 0.3)

    def test_cap(self):
        r = R.content_errors("zh", "好", {"paraformer": "好好好好好好"})
        self.assertEqual(r["ter"], 1.0)

    def test_no_transcript_refused(self):
        with self.assertRaises(ValueError):
            R.content_errors("en", "hello there", {"paraformer": "x"})


class Poly(unittest.TestCase):
    def test_decisions(self):
        self.assertEqual(R.poly_decision([-10.0], [-12.0])[1], 1)
        self.assertEqual(R.poly_decision([-12.0], [-10.0])[1], -1)
        self.assertEqual(R.poly_decision([-10.0, -9.0], [-9.5])[1], 1)            # best right vs best wrong
        self.assertEqual(R.poly_decision([-10.0], [-12.0], threshold=3.0)[1], -1)  # calibrated midpoint
        self.assertEqual(R.poly_decision([-10.0], [-10.4], margin=0.5)[1], 0)     # dead band
        with self.assertRaises(ValueError):
            R.poly_decision([], [-1.0])


class Guards(unittest.TestCase):
    meas = {"seconds": 2.0, "speech_s": 1.6, "head_s": 0.05, "tail_s": 0.1, "level_db": -20.0, "f0_range_st": 6.0}
    ref = {"rate": 10.0, "level_db": -20.0, "f0_range_st": 6.0}

    def test_pass_and_each_failure(self):
        units = 16                                        # 16 / 1.6 s = 10 per s: ratio 1.0
        self.assertEqual(R.guards(self.meas, units, self.ref, 0.85, False), [])
        self.assertIn("cap", R.guards(self.meas, units, self.ref, 0.85, True))
        self.assertIn("spk", R.guards(self.meas, units, self.ref, 0.65, False))
        self.assertIn("spk", R.guards(self.meas, units, self.ref, None, False))
        short = dict(self.meas, seconds=1.0)
        self.assertNotIn("spk", R.guards(short, units, self.ref, 0.65, False))   # R3.S1 only on >= 1.2 s
        self.assertIn("rate", R.guards(dict(self.meas, speech_s=2.2), units, self.ref, 0.85, False))   # slow
        self.assertIn("rate", R.guards(dict(self.meas, speech_s=1.2), units, self.ref, 0.85, False))   # fast or cut
        self.assertIn("flat", R.guards(dict(self.meas, f0_range_st=3.0), units, self.ref, 0.85, False))
        self.assertIn("energy", R.guards(dict(self.meas, level_db=-15.0), units, self.ref, 0.85, False))
        self.assertIn("edge_head", R.guards(dict(self.meas, head_s=0.5), units, self.ref, 0.85, False))
        self.assertEqual(R.guards(dict(self.meas, speech_s=0.1), units, self.ref, 0.85, False), ["no_speech"])
        self.assertEqual(R.guards(self.meas, units, None, 0.85, False), [])       # no reference: absolute guards

    def test_reward(self):
        self.assertEqual(R.reward(1, [1, -1], []), -0.2)
        self.assertEqual(R.reward(0, [1], []), 0.5)
        self.assertEqual(R.reward(9, [], []), -1.0)
        self.assertEqual(R.reward(0, [1], ["rate"]), R.R_FLOOR)
        self.assertLess(R.R_FLOOR, -R.W_EDIT * R.EDIT_CAP - R.W_POLY)

    def test_advantages(self):
        self.assertEqual(R.group_advantages([1.0, 0.0, -1.0]), [1.0, 0.0, -1.0])
        self.assertEqual(R.group_advantages([0.2, 0.2]), [0.0, 0.0])

    def test_reference_stats_good_takes_then_own_takes(self):
        rows = [{"prompt": "a", "edits": 0, "ter": 0.0, "speech_s": 2.0, "level_db": -20, "f0_range_st": 5},
                {"prompt": "a", "edits": 10, "ter": 0.5, "speech_s": 1.0, "level_db": -10, "f0_range_st": 1},
                {"prompt": "b", "edits": 4, "ter": 0.4, "speech_s": 1.0, "level_db": -10, "f0_range_st": 1},
                {"prompt": "c", "edits": 1, "ter": 0.11, "speech_s": 1.5, "level_db": -22, "f0_range_st": 4}]
        st = R.reference_stats(rows, {"a": "zh", "b": "zh", "c": "zh"}, {"a": 20, "b": 10, "c": 9})
        self.assertEqual((st["prompts"]["a"]["rate"], st["prompts"]["a"]["from"]), (10.0, "good takes"))
        self.assertEqual(st["prompts"]["c"]["from"], "good takes")     # one edit on a 9-unit line is noise
        b = st["prompts"]["b"]                                         # every take misread: own level and pitch,
        self.assertEqual((b["level_db"], b["f0_range_st"]), (-10, 1))  # but the language's pace (a take that drops
        self.assertEqual(b["rate"], st["langs"]["zh"]["rate"])        # text reads the line too fast)
        self.assertTrue(b["from"].startswith("all takes"))
        self.assertEqual(R.ref_for(st, "d", "zh")["n"], 2)             # no take at all: the language's stands in


class Thresholds(unittest.TestCase):
    def test_only_a_calibration_of_the_same_texts_applies(self):
        import rl_prompts

        def row(pid, text, right, wrong):
            return {"id": pid, "lang": "zh", "text": text, "split": "train", "kind": "poly", "units": 5,
                    "poly": [{"char": "x", "reading": "r", "right": [right], "wrong": [wrong], "threshold": None}]}
        with tempfile.TemporaryDirectory() as d:
            d = Path(d)
            old = [row("p0", "旧句", "R", "W"), row("p1", "同句", "R1", "W1")]
            new = [row("p0", "新句", "R", "W"), row("p1", "同句", "R1", "W1")]       # p0 replaced under its old id
            for name, rows in (("old.jsonl", old), ("new.jsonl", new)):
                (d / name).write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8")
            (d / "cal.json").write_text(json.dumps({"thresholds": {"p0": 1.5, "p1": -0.5}, "reliable": {"p0": True, "p1": True}}),
                                        encoding="utf-8")
            argv = ["thresholds", "--prompts", str(d / "new.jsonl"), "--calib", str(d / "cal.json"), "--scored", str(d / "old.jsonl")]
            with self.assertRaises(SystemExit):                     # p0's texts were never calibrated
                rl_prompts.main(argv + ["--out", str(d / "a.jsonl")])
            rl_prompts.main(argv + ["--out", str(d / "b.jsonl"), "--unmatched-unreliable"])
            got = {json.loads(l)["id"]: json.loads(l)["poly"][0] for l in (d / "b.jsonl").read_text(encoding="utf-8").splitlines()}
            self.assertEqual((got["p0"]["threshold"], got["p0"]["reliable"]), (None, False))
            self.assertEqual((got["p1"]["threshold"], got["p1"]["reliable"]), (-0.5, True))


class Worker(unittest.TestCase):
    def test_protocol_and_fail_closed(self):
        with tempfile.TemporaryDirectory() as d:
            script = Path(d) / "w.py"
            script.write_text(textwrap.dedent("""
                import json, sys
                print(json.dumps({"ready": True, "services": ["echo"], "info": {"v": 1}}), flush=True)
                for line in sys.stdin:
                    req = json.loads(line)
                    if req["service"] == "echo":
                        print(json.dumps({"id": req["id"], "results": {i["key"]: i["x"] * 2 for i in req["items"]}}), flush=True)
                    else:
                        print(json.dumps({"id": req["id"], "error": "boom"}), flush=True)
            """), encoding="utf-8")
            w = R.WorkerClient(sys.executable, ["echo"], [], script=str(script))
            self.assertEqual(w.info["info"], {"v": 1})
            r1 = w.send("echo", [{"key": "a", "x": 2}])
            r2 = w.send("echo", [{"key": "b", "x": 5}])
            self.assertEqual(w.receive(r1), {"a": 4})
            self.assertEqual(w.receive(r2), {"b": 10})
            with self.assertRaises(R.WorkerError):
                w.call("other", [])
            w.close()


if __name__ == "__main__":
    unittest.main()
