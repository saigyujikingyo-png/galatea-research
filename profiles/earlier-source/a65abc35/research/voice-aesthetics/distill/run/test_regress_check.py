"""CPU tests for regress_check (stdlib for the set and the checks; numpy for the speech span; torch for the
forced-choice scorer, skipped where missing). Synthetic measurements only: no models, no audio files."""
import contextlib
import importlib.util
import io
import json
import math
import shutil
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parent))
import regress_check as rc  # noqa: E402

SET_PATH = rc.HERE / "sft2_regress.json"
SET = rc.load_set(SET_PATH)
ITEMS = {it["id"]: it for it in SET["items"]}
JUDGED = [i for i, it in ITEMS.items() if it["check"]["method"] != "reference"]
HAS_NUMPY = importlib.util.find_spec("numpy") is not None
HAS_TORCH = importlib.util.find_spec("torch") is not None

FIXED = {"R01-tests-merge": {"transcript": "tests全都pass了,可以放心merge。"},
         "R02-readme": {"choice_logprob": {"right": [-10.0], "wrong": [-14.0, -15.0]}},
         "R03-mianqiang": {"transcript": "跑这个有点勉强,这台机器才十六G的RAM。"},
         "R04-binggan": {"transcript": "我数了一下,桌上有三本书,两个杯子,还有一包没拆的饼干,收拾起来应该挺快的。"},
         "R05-shide": {"choice_logprob": {"right": [-12.0], "wrong": [-15.5]}},
         "R06-en-drawn-out": {"transcript": "嗯", "voiced_seconds": 0.85},
         "R07-wu": {"choice_logprob": {"right": [-9.6, -9.0], "wrong": [-9.8]}},
         "R08-erhua": {"choice_logprob": {"right": [-5.1], "wrong": [-6.0]}},
         "R09-question": {"final_lift_st": 2.4},
         "R09b-statement-control": {"final_lift_st": 0.3},
         "R10-a-dengdeng": {"choice_logprob": {"right": [-7.0], "wrong": [-8.2]}},
         "R11-en-early-stop": {"transcript": "Looks fine to me. Run it once more?"},
         "R12-si-interjection": {"transcript": "有点难办。"}}
FIRST = {"R01-tests-merge": {"transcript": "Taste全都pass了,可以放心merch。"},
         "R02-readme": {"choice_logprob": {"right": [-16.0], "wrong": [-15.0, -12.0]}},
         "R03-mianqiang": {"transcript": "跑这个有点明抢,这台机器才十六G的RAM。"},
         "R04-binggan": {"transcript": "我数了一下,桌上有三本书,两个杯子,还有一包没拆的顶看,收拾起来应该挺快的。"},
         "R05-shide": {"choice_logprob": {"right": [-15.0], "wrong": [-12.0]}},
         "R06-en-drawn-out": {"transcript": "嗯", "voiced_seconds": 0.3},
         "R07-wu": {"choice_logprob": {"right": [-9.9, -9.7], "wrong": [-9.0]}},
         "R08-erhua": {"choice_logprob": {"right": [-7.0], "wrong": [-5.0]}},
         "R09-question": {"final_lift_st": 0.4},
         "R09b-statement-control": {"final_lift_st": 0.5},
         "R10-a-dengdeng": {"choice_logprob": {"right": [-9.0], "wrong": [-7.5]}},
         "R11-en-early-stop": {"transcript": "Looks fine to me."},
         "R12-si-interjection": {"transcript": "死 有点难办"}}
GATE = {"langs": ["zh", "en", "ja"], "candidates": {"sft2-e7": {"verdict": "PASS"}, "sft2-e3": {"verdict": "FAIL"}}}


def rows(arm, values, **override):
    """Measurement rows of one arm, bound to this set and the current TTS texts."""
    out = []
    for iid, v in {**values, **override}.items():
        if v is None:
            continue
        out.append({"item": iid, "arm": arm, "set_sha256": SET["_sha256"], "tts_text_sha256": rc.text_sha(ITEMS[iid]), **v})
    return out


def verdicts(report):
    return {x["id"]: x["verdict"] for x in report["items"] if x["verdict"] != "REFERENCE"}


class TheSet(unittest.TestCase):
    def test_the_set_loads_and_covers_the_reported_faults(self):
        self.assertEqual(len(SET["items"]), 14)
        self.assertEqual(len(JUDGED), 13)
        self.assertEqual({it["check"]["method"] for it in SET["items"]}, set(rc.REQUIRED) - {"frontend"})
        self.assertEqual(sorted(i for i, it in ITEMS.items() if "frontend" in it), ["R02-readme", "R12-si-interjection"])
        self.assertEqual(ITEMS["R09-question"]["check"]["versus"], "R09b-statement-control")
        self.assertEqual(rc.tts_text(ITEMS["R02-readme"]), ITEMS["R02-readme"]["frontend"])
        self.assertEqual(rc.tts_text(ITEMS["R12-si-interjection"]), "有点难办。")

    def test_a_bad_set_is_refused(self):
        base = json.loads(SET_PATH.read_text(encoding="utf-8"))
        cases = ((4, {"method": "forced_choice", "right": ["x"], "wrong": []}, "non-empty list"),
                 (4, {"method": "guess"}, "unknown check method"),
                 (8, {"method": "final_lift", "min_semitones": 1.0, "versus": "R01-tests-merge"}, "versus must name"))
        with tempfile.TemporaryDirectory() as d:
            for k, check, pattern in cases:
                bad = json.loads(json.dumps(base))
                bad["items"][k]["check"] = check
                p = Path(d) / "s.json"
                p.write_text(json.dumps(bad, ensure_ascii=False), encoding="utf-8")
                with self.assertRaisesRegex(ValueError, pattern):
                    rc.load_set(p)


class Checks(unittest.TestCase):
    def run_check(self, cand, teacher=FIXED, known_bad=FIRST, gate_cand="sft2-e7", **kw):
        return rc.run_check(SET, rows("cand", cand), rows("fish", teacher) if teacher is not None else None,
                            rows("first", known_bad) if known_bad is not None else None, GATE, gate_cand, **kw)

    def test_a_fixed_student_passes_every_item(self):
        rep = self.run_check(FIXED)
        self.assertEqual(rep["verdict"], "PASS", [x for x in rep["items"] if x["verdict"] not in ("PASS", "REFERENCE")])
        self.assertEqual(rep["counts"]["PASS"], 13)
        self.assertEqual(rep["arms"], {"candidate": "cand", "teacher": "fish", "known_bad": "first"})

    def test_the_first_students_faults_fail(self):
        rep = self.run_check(FIRST, gate_cand="sft2-e3")
        self.assertEqual(set(verdicts(rep).values()), {"FAIL"})
        by = {x["id"]: x for x in rep["items"]}
        self.assertEqual(by["R01-tests-merge"]["candidate"]["not_heard"], ["tests", "merge"])
        self.assertEqual(by["R11-en-early-stop"]["candidate"]["edits"], 4)
        self.assertEqual(by["R12-si-interjection"]["candidate"]["present"], ["死"])
        self.assertEqual(by["R09-question"]["candidate"]["difference_st"], -0.1)

    def test_a_check_the_first_student_passes_is_insensitive(self):
        blind = dict(FIRST, **{"R05-shide": FIXED["R05-shide"]})       # Whisper's prior hides sì de
        rep = self.run_check(FIXED, known_bad=blind)
        self.assertEqual(verdicts(rep)["R05-shide"], "INSENSITIVE")
        self.assertEqual(rep["listen"], ["R05-shide"])
        self.assertEqual(rep["verdict"], "FAIL")

    def test_a_check_the_teacher_fails_is_invalid(self):
        teacher = dict(FIXED, **{"R08-erhua": FIRST["R08-erhua"]})
        rep = self.run_check(FIXED, teacher=teacher)
        self.assertEqual(verdicts(rep)["R08-erhua"], "INVALID")
        rep = self.run_check(dict(FIXED, **{"R08-erhua": FIRST["R08-erhua"]}), teacher=teacher)
        self.assertEqual(verdicts(rep)["R08-erhua"], "INVALID")       # not FAIL: the check cannot judge

    def test_without_the_teacher_audio_items_are_uncalibrated(self):
        rep = self.run_check(FIXED, teacher=None)
        self.assertEqual({v for k, v in verdicts(rep).items() if k != "R13-japanese"}, {"UNCALIBRATED"})
        self.assertEqual(rep["verdict"], "FAIL")
        rep = self.run_check(FIXED, teacher=None, allow_uncalibrated=True)
        self.assertEqual(rep["verdict"], "PASS")
        self.assertEqual({x["id"]: x.get("control") for x in rep["items"]}["R01-tests-merge"], "uncalibrated (allowed)")

    def test_listening_settles_what_the_checks_cannot(self):
        teacher = dict(FIXED, **{"R08-erhua": FIRST["R08-erhua"]})
        listen = [{"item": "R08-erhua", "verdict": "PASS", "by": "user", "note": "儿化 clear"},
                  {"item": "R01-tests-merge", "verdict": "PASS", "by": "user"}]   # a PASS needs no override
        rep = self.run_check(FIXED, teacher=teacher, listen_rows=listen)
        by = {x["id"]: x for x in rep["items"]}
        self.assertEqual((by["R08-erhua"]["verdict"], by["R08-erhua"]["automatic"], by["R08-erhua"]["listened_by"]),
                         ("PASS", "INVALID", "user"))
        self.assertNotIn("verdict_by", by["R01-tests-merge"])
        self.assertEqual(rep["verdict"], "PASS")
        with self.assertRaisesRegex(ValueError, "listen rows need"):
            self.run_check(FIXED, listen_rows=[{"item": "R08-erhua", "verdict": "OK"}])

    def test_the_question_is_judged_against_its_statement(self):
        ok = self.run_check(dict(FIXED, **{"R09-question": {"final_lift_st": 1.0}, "R09b-statement-control": {"final_lift_st": -1.2}}))
        self.assertEqual(verdicts(ok)["R09-question"], "PASS")                  # a lift of 2.2 st over the statement
        flat = self.run_check(dict(FIXED, **{"R09-question": {"final_lift_st": 1.6}, "R09b-statement-control": {"final_lift_st": 1.4}}))
        self.assertEqual(verdicts(flat)["R09-question"], "FAIL")               # tones alone, no question lift
        gone = self.run_check(dict(FIXED, **{"R09b-statement-control": None}))
        self.assertEqual(verdicts(gone)["R09-question"], "MISSING")

    def test_a_held_hum_and_nothing_else(self):
        for tr, secs, want in (("嗯——", 0.9, "PASS"), ("嗯嗯", 0.7, "PASS"), ("Hmm.", 0.8, "PASS"),
                               ("嗯,我想想", 0.9, "FAIL"), ("嗯", 0.4, "FAIL")):
            rep = self.run_check(dict(FIXED, **{"R06-en-drawn-out": {"transcript": tr, "voiced_seconds": secs}}))
            self.assertEqual(verdicts(rep)["R06-en-drawn-out"], want, tr)

    def test_traditional_spellings_count(self):
        rep = self.run_check(dict(FIXED, **{"R03-mianqiang": {"transcript": "跑這個有點勉強,這台機器才十六G的RAM。"},
                                            "R04-binggan": {"transcript": "還有一包沒拆的餅乾"}}))
        self.assertEqual((verdicts(rep)["R03-mianqiang"], verdicts(rep)["R04-binggan"]), ("PASS", "PASS"))

    def test_the_closed_mouth_hum_may_be_written_either_way(self):
        for right in ([-9.0, -12.0], [-12.0, -9.0]):                         # 唔 or 嗯 scores best
            rep = self.run_check(dict(FIXED, **{"R07-wu": {"choice_logprob": {"right": right, "wrong": [-9.8]}}}))
            self.assertEqual(verdicts(rep)["R07-wu"], "PASS")

    def test_missing_measurements(self):
        rep = rc.run_check(SET, rows("cand", FIXED, **{"R09-question": None}), rows("fish", FIXED), rows("first", FIRST))
        self.assertEqual(verdicts(rep)["R09-question"], "MISSING")
        self.assertEqual(verdicts(rep)["R13-japanese"], "MISSING")

    def test_lang_gate_item(self):
        item = ITEMS["R13-japanese"]
        self.assertEqual(rc.check_item(item, {}, gate=GATE, gate_candidate="sft2-e7")["verdict"], "PASS")
        self.assertEqual(rc.check_item(item, {}, gate=GATE, gate_candidate="sft2-e3")["verdict"], "FAIL")
        zhen = dict(GATE, langs=["zh", "en"])
        self.assertEqual(rc.check_item(item, {}, gate=zhen, gate_candidate="sft2-e7")["why"], "the lang_gate report does not serve ja")

    def test_measurements_must_match_this_set_and_these_texts(self):
        stale = rows("cand", FIXED)
        stale[0]["set_sha256"] = "0" * 64
        with self.assertRaisesRegex(ValueError, "another version of the set"):
            rc.run_check(SET, stale)
        moved = rows("cand", FIXED)
        moved[1]["tts_text_sha256"] = "0" * 64
        with self.assertRaisesRegex(ValueError, "another TTS text"):
            rc.run_check(SET, moved)
        mixed = rows("cand", FIXED)
        mixed[2]["arm"] = "other"
        with self.assertRaisesRegex(ValueError, "more than one arm"):
            rc.run_check(SET, mixed)
        with self.assertRaisesRegex(ValueError, "different arms"):
            rc.run_check(SET, rows("cand", FIXED), rows("cand", FIXED))
        with self.assertRaisesRegex(ValueError, "occurs twice"):
            rc.run_check(SET, rows("cand", FIXED) + rows("cand", {"R06-en-drawn-out": FIXED["R06-en-drawn-out"]}))


class Pitch(unittest.TestCase):
    HOP = 0.01

    def track(self, before_hz, last_hz, gap=10, last_frames=30, tail=None):
        f0 = [before_hz] * 100 + [0.0] * gap + [last_hz] * last_frames
        if tail:
            f0 += [0.0] * 10 + [tail] * 3                       # a 30 ms voiced blip after the last word
        return f0, [f > 0 for f in f0]

    def test_a_lifted_end(self):
        f0, v = self.track(200.0, 200.0 * 2 ** (3 / 12))
        self.assertAlmostEqual(rc.final_lift_st(f0, v, self.HOP), 3.0, places=6)

    def test_a_falling_end(self):
        f0, v = self.track(220.0, 180.0)
        self.assertLess(rc.final_lift_st(f0, v, self.HOP), 0)

    def test_a_short_trailing_blip_is_not_the_last_stretch(self):
        f0, v = self.track(200.0, 200.0, tail=400.0)
        self.assertAlmostEqual(rc.final_lift_st(f0, v, self.HOP), 0.0, places=6)

    def test_nothing_to_compare(self):
        f0, v = self.track(200.0, 240.0, gap=3)              # 30 ms gap: one stretch, nothing before it
        self.assertIsNone(rc.final_lift_st(f0, v, self.HOP))
        self.assertIsNone(rc.final_lift_st([0.0] * 10, [False] * 10, self.HOP))

    def test_voiced_seconds(self):
        f0, v = self.track(200.0, 220.0)
        self.assertAlmostEqual(rc.voiced_seconds(f0, v, self.HOP), 1.3, places=6)


@unittest.skipUnless(HAS_NUMPY, "numpy")
class Span(unittest.TestCase):
    def test_speech_span(self):
        import numpy as np
        sr = 16000
        t = np.arange(int(0.8 * sr)) / sr
        y = np.concatenate([np.zeros(int(0.3 * sr)), 0.3 * np.sin(2 * math.pi * 220 * t), np.zeros(int(0.4 * sr))])
        self.assertAlmostEqual(rc.speech_seconds(y, sr), 0.8, delta=0.02)

    def test_silence_and_faint_noise_have_no_span(self):
        import numpy as np
        sr = 16000
        self.assertEqual(rc.speech_seconds(np.zeros(sr), sr), 0.0)
        noise = np.random.default_rng(17).normal(0, 10 ** (-70 / 20), sr)
        self.assertEqual(rc.speech_seconds(noise, sr), 0.0)
        self.assertEqual(rc.speech_seconds(np.zeros(10), sr), 0.0)


@unittest.skipUnless(HAS_TORCH, "torch")
class ForcedChoice(unittest.TestCase):
    def test_sequence_logprob_reads_the_right_positions(self):
        import torch

        class Tok:
            vocab = {"<|startoftranscript|>": 0, "<|zh|>": 1, "<|transcribe|>": 2, "<|notimestamps|>": 3,
                     "<|endoftext|>": 4, "a": 5, "b": 6}

            def convert_tokens_to_ids(self, t):
                return [self.vocab[x] for x in t] if isinstance(t, list) else self.vocab[t]

            def __call__(self, text, add_special_tokens=False):
                return type("Enc", (), {"input_ids": [self.vocab[c] for c in text]})()

        class Model:
            """Next-token logits: after the prefix 'a' is likely, after 'a' the end of text is likely."""
            def __call__(self, input_features, decoder_input_ids):
                seq = decoder_input_ids[0].tolist()
                logits = torch.zeros(1, len(seq), 7)
                for k, tok in enumerate(seq):
                    logits[0, k, 5 if tok == 3 else 4 if tok == 5 else 6] = 5.0
                return type("Out", (), {"logits": logits})()
        proc = type("Proc", (), {"tokenizer": Tok()})()
        feats = torch.zeros(1, 1)
        right = rc.sequence_logprob(proc, Model(), feats, "a", "zh")
        wrong = rc.sequence_logprob(proc, Model(), feats, "b", "zh")
        self.assertGreater(right, wrong)
        p = math.exp(5) / (math.exp(5) + 6)
        self.assertAlmostEqual(right, 2 * math.log(p), places=4)       # 'a', then the end of text

    def test_whisper_text(self):
        self.assertEqual(rc.whisper_text("Read me 写得"), " Read me 写得")
        self.assertEqual(rc.whisper_text("唔，让我想想。"), "唔，让我想想。")


class Cli(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp(prefix="regress-"))
        self.addCleanup(shutil.rmtree, self.tmp, True)
        for name, arm, values in (("cand", "cand", FIXED), ("teacher", "fish", FIXED), ("first", "first", FIRST)):
            (self.tmp / f"{name}.jsonl").write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows(arm, values)),
                                                    encoding="utf-8")
        (self.tmp / "gate.json").write_text(json.dumps(GATE), encoding="utf-8")

    def run_main(self, *argv):
        out, err = io.StringIO(), io.StringIO()
        with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
            code = rc.run_main(list(argv))
        return code, out.getvalue(), err.getvalue()

    def args(self, out="report.json", cand="cand.jsonl", gate=True):
        a = ["check", "--set", str(SET_PATH), "--measure", str(self.tmp / cand), "--teacher", str(self.tmp / "teacher.jsonl"),
             "--known-bad", str(self.tmp / "first.jsonl"), "--out", str(self.tmp / out)]
        return a + (["--gate", str(self.tmp / "gate.json"), "--gate-candidate", "sft2-e7"] if gate else [])

    def test_all_pass_exits_zero(self):
        code, out, _ = self.run_main(*self.args())
        self.assertEqual(code, 0)
        rep = json.loads((self.tmp / "report.json").read_text(encoding="utf-8"))
        self.assertEqual(rep["verdict"], "PASS")
        self.assertEqual(len(rep["inputs"]["known_bad_sha256"]), 64)
        self.assertIn("verdict: PASS", out)

    def test_exit_codes(self):
        code, out, _ = self.run_main(*self.args(gate=False))
        self.assertEqual(code, 1)
        self.assertIn("R13-japanese: MISSING", out)
        code, _, err = self.run_main(*self.args())                   # report.json exists now
        self.assertEqual((code, "exists" in err), (2, True))
        code, _, err = self.run_main(*self.args(out="r2.json", cand="nope.jsonl"))
        self.assertEqual((code, "FileNotFoundError" in err), (2, True))
        self.assertFalse((self.tmp / "r2.json").exists())
        with mock.patch.object(rc, "cmd_check", side_effect=RuntimeError("bug")):
            code, _, err = self.run_main(*self.args(out="r3.json"))
        self.assertEqual((code, "RuntimeError: bug" in err), (3, True))


if __name__ == "__main__":
    unittest.main()
