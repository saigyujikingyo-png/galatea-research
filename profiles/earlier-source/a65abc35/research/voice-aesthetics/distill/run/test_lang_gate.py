"""CPU tests for lang_gate (stdlib; synthetic lines and transcripts, a fake pron, no models, no fugashi)."""
import contextlib
import io
import json
import shutil
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parent))
import lang_gate as lg  # noqa: E402
import ja_reading  # noqa: E402

KANJI = {"雨": "アメ", "降": "フ"}


def fake_pron(text):
    """Two kanji from a dictionary; everything else through to_katakana (kana stay kana)."""
    return "".join(KANJI.get(ch, ja_reading.to_katakana(ch)) for ch in text)


TERMS = {"GPU": {"primary": "ジーピーユー", "readings": ["ジーピーユー"]}}
TERMS_OBJ = lg.qc_ja.Terms(TERMS)
ALL = ["zh", "en", "ja"]
ZH_CHARS = "天地人和春夏秋冬风花雪月山水云雨日星光影声音书画琴棋诗酒茶"
EN_TEST = [f"{s} {v} {o} {t}" for s, v, o, t in zip(
    ["I", "We", "You", "They"] * 6,
    ["checked", "fixed", "pushed", "reviewed", "merged", "tested"] * 4,
    ["the logs", "the branch", "the build", "the notes", "the patch", "the draft", "the plots", "the tables"] * 3,
    ["today", "again", "tonight", "this morning", "after lunch", "before dinner"] * 4)]
EN_PROBE = ["That is the last failure in a row. Run it once more?", "Okay, I will push the branch now.",
            "Could you read the abstract for me?", "Let me think about it for a while.", "The tests are green again."]
JA_TEST = [h + t for h in ("あめが", "ごはんが", "コーヒーが", "ほんが", "しごとが", "おちゃが", "ねこが", "かぜが", "そらが", "うみが")
           for t in ("すきだよ", "きれいだね", "まってるよ", "おわったね", "ふってきた")] + ["雨が降るみたい", "GPUがおちたみたい"]
JA_PROBE = ["さめちゃうよ", "あめふるみたい", "おやすみなさい", "またあしたね", "ゆっくりしてね"]
RUN_ON_JA = "ひとばんずつみたいだいおう、それからまたあしたもつづけましょう"


def zh_text(i):
    return "我们" + ZH_CHARS[i % len(ZH_CHARS)] + ZH_CHARS[(i * 7 + 3) % len(ZH_CHARS)] + "先看看这个结果吧"


def scenario(n_zh=300):
    lines = [{"id": f"zt{i:03d}", "lang": "zh-en" if i % 10 == 0 else "zh",
              "text": zh_text(i) + (" tests" if i % 10 == 0 else ""), "set": "test"} for i in range(n_zh)]
    lines += [{"id": f"et{i:02d}", "lang": "en", "text": t, "set": "test"} for i, t in enumerate(EN_TEST)]
    lines += [{"id": f"jt{i:02d}", "lang": "ja", "text": t, "set": "test"} for i, t in enumerate(JA_TEST)]
    lines.append({"id": "jt-filler", "lang": "ja", "text": "えっと", "set": "test"})
    lines += [{"id": f"zp{i}", "lang": "zh", "text": zh_text(1000 + i), "set": "probe"} for i in range(5)]
    lines += [{"id": f"ep{i}", "lang": "en", "text": t, "set": "probe"} for i, t in enumerate(EN_PROBE)]
    lines += [{"id": f"jp{i}", "lang": "ja", "text": t, "set": "probe"} for i, t in enumerate(JA_PROBE)]
    return lines


def same(line):
    return line["text"]


def ja_collapse(line):
    """SFT-1 at the edge acceptance: other words, then a run-on past the text, on every Japanese line."""
    return RUN_ON_JA if line["lang"] == "ja" else line["text"]


def edit(fn_by_id):
    """Transcripts equal to the text except for the lines in fn_by_id ({id: text -> transcript})."""
    return lambda ln: fn_by_id[ln["id"]](ln["text"]) if ln["id"] in fn_by_id else ln["text"]


def arm(lines, fn, only=None):
    out = {}
    for line in lines:
        if only and line["lang"] not in only:
            continue
        row = {"job_id": line["id"], "transcript": fn(line), "engine": "whisper"}
        if line["lang"] == "ja":
            row["language"] = "ja"
        out[line["id"]] = row
    return out


def rule(report, cand, name, s=None, groups=None):
    hits = [r for r in report["candidates"][cand]["rules"] if r["rule"] == name and (s is None or r["set"] == s)
            and (groups is None or r["groups"] == groups)]
    assert len(hits) == 1, hits
    return hits[0]


def failed(report, cand):
    """The gating rules a candidate failed."""
    return {(r["rule"], r["set"], tuple(r["groups"])) for r in report["candidates"][cand]["rules"]
            if not r["pass"] and r["gating"]}


class Units(unittest.TestCase):
    def test_zh_tokens(self):
        self.assertEqual(lg.line_errors("zh", "今天下雨了", "今天下雨了"), (0, 5))
        self.assertEqual(lg.line_errors("zh", "今天下雨了", "今天下了"), (1, 5))

    def test_zh_en_english_words_are_tokens(self):
        self.assertEqual(lg.line_errors("zh-en", "先跑跑 tests", "先跑跑 taste"), (1, 4))

    def test_zh_numbers_compare_after_zh_numnorm(self):
        self.assertEqual(lg.line_errors("zh", "等3分钟", "等三分钟")[0], 0)

    def test_zh_kana_in_a_transcript_counts(self):
        self.assertEqual(lg.line_errors("zh", "好呀", "好呀ですね"), (3, 2))

    def test_event_markers_are_ignored(self):
        self.assertEqual(lg.line_errors("zh", "[轻笑]好呀", "好呀"), (0, 2))

    def test_a_readings_table_word_and_its_reading_compare_equal(self):
        src = lg.textnorm.normalize("README 写得太简略了。", "zh-en")             # "Read me 写得太简略了。"
        for heard in ("README 写得太简略了", "read me写得太简略了", "Readme 写得太简略了"):
            self.assertEqual(lg.line_errors("zh-en", src, heard)[0], 0, heard)
        self.assertEqual(lg.line_errors("zh-en", src, "Rady V 写得太简略了")[0], 2)
        self.assertEqual(lg.line_errors("en", "Check the J son file.", "check the JSON file")[0], 0)
        self.assertEqual(lg.line_errors("en", "Check the J son file.", "check the J-son file")[0], 0)
        self.assertEqual(lg.line_errors("en", "Add it to the To do list.", "add it to the to-do list")[0], 0)
        self.assertEqual(lg.line_errors("en", "Check the J son file.", "check the Jason file")[0], 1)

    def test_en_words(self):
        self.assertEqual(lg.line_errors("en", "OK, run it once more?", "okay run it once more"), (0, 5))
        self.assertEqual(lg.en_units("Set lr to 1e-4 and train 3D models"), ["set", "lr", "to", "and", "train", "models"])
        self.assertEqual(lg.line_errors("en", "That’s fine", "that's fine"), (0, 2))         # curly apostrophe folded

    def test_en_dropped_sentence(self):
        # 'third' is a number word (Q-NUM's); the dropped second sentence is four words
        self.assertEqual(lg.line_errors("en", "That's the third failure. Run it once more?", "That's the third failure."),
                         (4, 7))

    def test_en_run_on_in_chinese_or_japanese_counts(self):
        self.assertEqual(lg.line_errors("en", "Run it once more?", "Run it once more? 然后我们继续"), (6, 4))
        self.assertEqual(lg.line_errors("en", "Run it once more?", "Run it once more? もう一回"), (4, 4))

    def test_ja_reading_kanji_and_kana_compare_equal(self):
        self.assertEqual(lg.line_errors("ja", "雨が降るみたい", "あめがふるみたい", TERMS_OBJ, fake_pron), (0, 8))
        self.assertEqual(lg.line_errors("ja", "GPUがおちたみたい", "ジーピーユーがおちたみたい", TERMS_OBJ, fake_pron)[0], 0)
        e, n = lg.line_errors("ja", "さめちゃうよ", RUN_ON_JA, TERMS_OBJ, fake_pron)
        self.assertTrue(lg.collapsed(e, n))

    def test_a_line_collapses_on_both_conditions(self):
        self.assertTrue(lg.collapsed(3, 10))
        self.assertTrue(lg.collapsed(4, 12))
        self.assertFalse(lg.collapsed(3, 12))        # >= 3 edits, under 0.3 of a long line
        self.assertFalse(lg.collapsed(2, 4))         # half of a short line, under 3 edits


class Bootstrap(unittest.TestCase):
    def test_constant_difference_has_a_point_interval(self):
        self.assertEqual(lg.paired_interval([(1, 0, 10)] * 50), (0.1, 0.1))

    def test_deterministic_and_covers_the_point(self):
        rows = [(i % 3, 1, 10) for i in range(60)]
        self.assertEqual(lg.paired_interval(rows), lg.paired_interval(rows))
        lo, hi = lg.paired_interval(rows)
        point = sum(c - r for c, r, _ in rows) / sum(n for *_, n in rows)
        self.assertLessEqual(lo, point)
        self.assertLessEqual(point, hi)
        self.assertLess(lo, hi)


class Gate(unittest.TestCase):
    def setUp(self):
        patch = mock.patch.object(lg, "BOOT_RESAMPLES", 400)
        patch.start()
        self.addCleanup(patch.stop)
        self.lines = scenario()
        self.arms = {"good": arm(self.lines, same), "base": arm(self.lines, same, only={"ja"}),
                     "sft1": arm(self.lines, ja_collapse), "collapse": arm(self.lines, ja_collapse)}

    def gate(self, cands, langs=ALL, margin=None, allow_unserved=False, inherited_ok=False, **roles):
        r = {"candidates": cands, "zhen_ref": "sft1", "base": "base", "ja_prior": "sft1"}
        r.update(roles)
        return lg.run_gate(self.lines, self.arms, r, langs, TERMS, fake_pron, margin, allow_unserved, inherited_ok)

    def ja_length(self, ids):
        texts = {ln["id"]: ln["text"] for ln in self.lines}
        return sum(lg.line_errors("ja", texts[i], texts[i], TERMS_OBJ, fake_pron)[1] for i in ids)

    def test_a_good_candidate_passes_and_is_selected(self):
        rep = self.gate(["good"])
        self.assertEqual(rep["candidates"]["good"]["verdict"], "PASS", failed(rep, "good"))
        self.assertEqual(rep["selected"], "good")
        self.assertEqual(rep["left_out_no_units"], ["jt-filler"])
        self.assertEqual(rep["lines"]["test"], {"zh": 300, "en": 24, "ja": 52})
        self.assertEqual(rep["lines"]["probe"], {"zh": 5, "en": 5, "ja": 5})
        ja_prior = rule(rep, "good", "JA-PRIOR")
        self.assertEqual(ja_prior["candidate_rate"], 0.0)
        self.assertEqual(ja_prior["reference_rate"], 1.0)                 # each run-on line counts up to its length
        self.assertEqual(rep["rates"]["base"]["probe"], {"ja": 0.0})     # a reference over its own group only
        self.assertIn("optimistic", rep["selection_note"])

    def test_sft1_like_japanese_collapse_fails(self):
        rep = self.gate(["collapse"])
        self.assertEqual(rep["candidates"]["collapse"]["verdict"], "FAIL")
        self.assertEqual(failed(rep, "collapse"), {("JA-BASE", "test", ("ja",)), ("JA-PRIOR", "test", ("ja",)),
                                                   ("REGRESSED", "test", ("ja",)), ("COLLAPSED", "probe", ("ja",))})
        self.assertEqual(rule(rep, "collapse", "COLLAPSED", "probe", ["ja"])["collapsed"], 5)
        self.assertEqual(rule(rep, "collapse", "REGRESSED", "test", ["ja"])["limit"], 0)     # 52 lines: 1% rounds to 0
        self.assertIsNone(rep["selected"])

    def test_worse_chinese_fails_noninferiority(self):
        self.arms["worse"] = arm(self.lines, lambda ln: ln["text"].replace("结果", "节果") if ln["lang"] != "ja" else ln["text"])
        rep = self.gate(["worse"])
        r = rule(rep, "worse", "ZHEN-NONINF")
        self.assertFalse(r["pass"])
        self.assertGreater(r["interval90"][1], lg.NONINF_MARGIN)
        self.assertEqual(rule(rep, "worse", "REGRESSED", "test", ["zh"])["regressed"], 0)   # one token per line

    def test_the_interval_not_the_point_decides(self):
        bad = {f"zt{i:03d}": (lambda t: t.replace("先看看这个结果吧", "先看看那边吧")) for i in (1, 2, 3)}   # +4 edits, 3 lines
        self.arms["lumpy"] = arm(self.lines, edit(bad))
        rep = self.gate(["lumpy"])
        r = rule(rep, "lumpy", "ZHEN-NONINF")
        self.assertLess(r["delta"], lg.NONINF_MARGIN)
        self.assertGreater(r["interval90"][1], lg.NONINF_MARGIN)
        self.assertFalse(r["pass"])
        self.assertEqual(failed(rep, "lumpy"), {("ZHEN-NONINF", "test", ("zh", "en"))})

    def test_being_better_than_the_reference_never_fails(self):
        self.arms["sft1"] = arm(self.lines, lambda ln: ln["text"].replace("结果", "节果") if ln["lang"] != "ja" else RUN_ON_JA)
        rep = self.gate(["good"])
        r = rule(rep, "good", "ZHEN-NONINF")
        self.assertTrue(r["pass"])
        self.assertLess(r["interval90"][1], -lg.NONINF_MARGIN)         # outside the plan's +-0.5 points, and passes

    def test_an_english_regression_the_pooled_rate_hides_is_reported(self):
        bad = {f"et{i:02d}": (lambda t: t.replace(" the ", " a ")) for i in range(6)}       # one word on six lines
        self.arms["en_worse"] = arm(self.lines, edit(bad))
        rep = self.gate(["en_worse"])
        self.assertTrue(rule(rep, "en_worse", "ZHEN-NONINF")["pass"])
        r = rule(rep, "en_worse", "EN-NONINF")
        self.assertFalse(r["pass"])
        self.assertFalse(r["gating"])                                     # report only until the noise floor is known
        self.assertGreater(r["interval90"][1], lg.EN_NONINF_MARGIN)
        self.assertEqual(failed(rep, "en_worse"), set())
        self.assertEqual(rep["candidates"]["en_worse"]["verdict"], "PASS")

    def test_en_noninf_reads_the_interval(self):
        self.assertEqual(EN_TEST[4], "I merged the patch after lunch")
        self.arms["en_lumpy"] = arm(self.lines, edit({"et04": lambda t: t.replace(" the ", " a ").replace(" after ", " at ")}))
        r = rule(self.gate(["en_lumpy"]), "en_lumpy", "EN-NONINF")
        self.assertLess(r["delta"], lg.EN_NONINF_MARGIN)                  # two words: about 1.5 points
        self.assertGreater(r["interval90"][1], lg.EN_NONINF_MARGIN)
        self.assertFalse(r["pass"])

    def test_a_dropped_english_sentence_on_a_probe_line_fails(self):
        self.arms["trunc"] = arm(self.lines, edit({"ep0": lambda t: "That is the last failure in a row."}))
        rep = self.gate(["trunc"])
        self.assertEqual(failed(rep, "trunc"), {("COLLAPSED", "probe", ("en",))})
        r = rule(rep, "trunc", "COLLAPSED", "probe", ["en"])
        self.assertEqual(r["collapsed_lines"], [{"id": "ep0", "length": 12, "candidate_edits": 4, "reference_edits": 0,
                                                 "reference_collapsed": False}])

    def test_an_inherited_collapse(self):
        cut = {"ep0": lambda t: "That is the last failure in a row.", "et00": lambda t: "I checked"}
        self.arms["sft1"] = arm(self.lines, lambda ln: edit(cut)(ln) if ln["lang"] != "ja" else RUN_ON_JA)
        self.arms["same_cut"] = arm(self.lines, edit(cut))
        strict = self.gate(["same_cut"])                                  # SFT-2 from Base: it learnt the cut anew
        probe = rule(strict, "same_cut", "COLLAPSED", "probe", ["en"])
        self.assertFalse(probe["pass"])
        self.assertTrue(probe["collapsed_lines"][0]["reference_collapsed"])
        rep = self.gate(["same_cut"], inherited_ok=True)                  # T3, continued from its reference
        probe = rule(rep, "same_cut", "COLLAPSED", "probe", ["en"])
        self.assertTrue(probe["pass"])
        self.assertEqual((probe["collapsed"], probe["inherited"]), (0, 1))
        self.assertTrue(probe["inherited_lines"][0]["reference_collapsed"])
        test = rule(rep, "same_cut", "REGRESSED", "test", ["en"])
        self.assertTrue(test["pass"])                                     # the same cut is no regression on test lines
        self.assertEqual(test["reference_collapsed_lines"], 1)            # but the masked line is counted
        self.assertEqual(rep["candidates"]["same_cut"]["verdict"], "PASS")
        self.assertTrue(rep["design_values"]["inherited_collapse_ok"])

    def test_the_test_set_tolerates_one_percent(self):
        def runon(k):
            return arm(self.lines, edit({f"zt{i:03d}": (lambda t: t + "然后再继续") for i in range(1, 1 + k)}))
        self.arms["r3"], self.arms["r4"] = runon(3), runon(4)
        rep = self.gate(["r3", "r4"])
        r3, r4 = rule(rep, "r3", "REGRESSED", "test", ["zh"]), rule(rep, "r4", "REGRESSED", "test", ["zh"])
        self.assertEqual((r3["regressed"], r3["limit"], r3["pass"]), (3, 3, True))
        self.assertEqual((r4["regressed"], r4["limit"], r4["pass"]), (4, 3, False))

    def test_three_edits_under_the_share_do_not_regress(self):
        self.arms["three"] = arm(self.lines, edit({f"zt{i:03d}": (lambda t: t.replace("先看看这个", "先看那")) for i in (1, 2, 3, 4)}))
        self.assertEqual(lg.line_errors("zh", self.lines[1]["text"], self.arms["three"]["zt001"]["transcript"]), (3, 12))
        self.assertEqual(rule(self.gate(["three"]), "three", "REGRESSED", "test", ["zh"])["regressed"], 0)

    def test_one_run_on_line_counts_up_to_its_length_and_a_hallucination_is_marked(self):
        hall = "ご視聴ありがとうございました" * 5
        self.arms["hall"] = arm(self.lines, edit({"jt00": lambda t: hall}))
        rep = self.gate(["hall"])
        ja_ids = [f"jt{i:02d}" for i in range(len(JA_TEST))]
        r = rule(rep, "hall", "JA-BASE")
        self.assertEqual(r["candidate_rate"], round(self.ja_length(["jt00"]) / self.ja_length(ja_ids), 4))
        self.assertEqual(rep["asr_hallucination_lines"], {"hall": ["jt00"]})
        regressed = rule(rep, "hall", "REGRESSED", "test", ["ja"])["regressed_lines"]
        self.assertEqual([(e["id"], e["asr_hallucination"]) for e in regressed], [("jt00", ["hall"])])

    def test_the_margin_option(self):
        ids = {f"zt{i:03d}" for i in range(1, 41, 2)}                      # 20 zh lines, one token each: +0.53 points
        self.arms["slightly"] = arm(self.lines, lambda ln: ln["text"].replace("结果", "节果") if ln["id"] in ids else ln["text"])
        default, loose = (rule(self.gate(["slightly"], margin=m), "slightly", "ZHEN-NONINF") for m in (None, 0.01))
        self.assertFalse(default["pass"])
        self.assertTrue(loose["pass"])
        self.assertEqual(loose["limit"], "upper end <= +0.01")
        with self.assertRaisesRegex(ValueError, "margin"):
            self.gate(["slightly"], margin=0.5)

    def test_selection_prefers_the_lower_japanese_rate_then_the_name(self):
        self.arms["good2"] = arm(self.lines, edit({"jt04": lambda t: t[:-1] + "ね"}))
        self.arms["good_b"] = arm(self.lines, same)
        rep = self.gate(["good2", "good_b", "good"])
        self.assertEqual({c: v["verdict"] for c, v in rep["candidates"].items()},
                         {"good2": "PASS", "good_b": "PASS", "good": "PASS"})
        self.assertLess(rule(rep, "good2", "JA-BASE")["candidate_rate"], 0.005)
        self.assertEqual(rep["selected"], "good")

    def test_t3_emotion_checkpoint_without_japanese(self):
        self.arms["emo"] = arm(self.lines, same, only={"zh", "zh-en", "en"})
        with self.assertRaisesRegex(ValueError, "groups not in --langs"):
            self.gate(["emo"], langs=["zh", "en"], base=None, ja_prior=None)
        rep = self.gate(["emo"], langs=["zh", "en"], allow_unserved=True, base=None, ja_prior=None)
        self.assertEqual(rep["candidates"]["emo"]["verdict"], "PASS")
        self.assertEqual(rep["unserved_lines_left_out"], len(JA_TEST) + 1 + len(JA_PROBE))
        self.assertFalse([r for r in rep["candidates"]["emo"]["rules"] if r["rule"].startswith("JA")])
        self.assertEqual(rep["selection_key"], "zh+en test token error rate")


class Refusals(unittest.TestCase):
    def setUp(self):
        self.lines = scenario(n_zh=120)
        self.arms = {"good": arm(self.lines, same), "base": arm(self.lines, same, only={"ja"}),
                     "sft1": arm(self.lines, ja_collapse)}
        self.roles = {"candidates": ["good"], "zhen_ref": "sft1", "base": "base", "ja_prior": "sft1"}

    def refused(self, pattern, lines=None, arms=None, roles=None, langs=ALL, pron=fake_pron):
        with self.assertRaisesRegex(ValueError, pattern):
            lg.run_gate(lines or self.lines, arms or self.arms, roles or self.roles, langs, TERMS, pron)

    def test_a_missing_candidate_transcript(self):
        del self.arms["good"]["jp1"]
        self.refused("jp1: no transcript from good")

    def test_a_japanese_line_not_in_japanese_mode(self):
        for a in self.arms.values():
            a["jt00"].pop("language", None)
        self.refused("jt00: a Japanese line not transcribed in Japanese mode")

    def test_different_recognisers_across_arms(self):
        self.arms["good"]["zt003"]["engine"] = "paraformer"
        self.refused("zt003: the arms used different recognisers")

    def test_a_row_without_an_engine_or_not_an_object(self):
        rows = list(arm(self.lines, same).values())
        del rows[0]["engine"]
        with self.assertRaisesRegex(ValueError, "names no engine"):
            lg.index_arm("good", rows)
        with self.assertRaisesRegex(ValueError, "not an object"):
            lg.index_arm("good", [["zt000", "x"]])
        self.refused("lines row 1: not an object", lines=[["zt000"]] + self.lines)

    def test_too_few_lines_in_a_served_group(self):
        self.refused("the probe set has 0 scorable lines", lines=[ln for ln in self.lines if not ln["id"].startswith("ep")])
        self.refused("the test set has 19 scorable lines",
                     lines=[ln for ln in self.lines if not (ln["id"].startswith("et") and int(ln["id"][2:]) >= 19)])

    def test_role_errors(self):
        self.refused("both a candidate and the zhen-ref", roles={**self.roles, "candidates": ["sft1"]})
        self.refused("--base is needed", roles={**self.roles, "base": None})
        self.refused("no --arm for nobody", roles={**self.roles, "candidates": ["nobody"]})
        self.refused("--langs names each group once", langs=["zh", "zh"])

    def test_line_errors(self):
        self.refused("occurs twice", lines=self.lines + [dict(self.lines[0])])
        self.refused("set 'dev'", lines=self.lines + [{"id": "x", "lang": "zh", "text": "好", "set": "dev"}])
        self.refused("lang 'ko'", lines=self.lines + [{"id": "x", "lang": "ko", "text": "네", "set": "test"}])

    def test_japanese_needs_the_analyzer(self):
        self.refused("ja needs the ja_terms table", pron=None)


class Cli(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp(prefix="lang-gate-"))
        self.addCleanup(shutil.rmtree, self.tmp, True)
        self.lines = scenario(n_zh=120)
        self.write("lines.jsonl", self.lines)
        for name, a in {"good": arm(self.lines, same), "base": arm(self.lines, same, only={"ja"}),
                        "sft1": arm(self.lines, ja_collapse), "collapse": arm(self.lines, ja_collapse)}.items():
            self.write(f"{name}.jsonl", list(a.values()))
        (self.tmp / "terms.json").write_text(json.dumps({"schema": lg.qc_ja.TERMS_SCHEMA, "terms": TERMS}), encoding="utf-8")
        self.out = self.tmp / "gate.json"

    def write(self, name, rows):
        (self.tmp / name).write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8")

    def main(self, *extra, cands=("good",), langs="zh,en,ja", arms=("good", "base", "sft1", "collapse")):
        argv = ["--lines", str(self.tmp / "lines.jsonl"), "--langs", langs, "--out", str(self.out), "--zhen-ref", "sft1"]
        for name in arms:
            argv += ["--arm", f"{name}={self.tmp / f'{name}.jsonl'}"]
        for c in cands:
            argv += ["--candidate", c]
        out, err = io.StringIO(), io.StringIO()
        with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err), mock.patch.object(lg, "BOOT_RESAMPLES", 300):
            code = lg.main(argv + list(extra))
        return code, out.getvalue(), err.getvalue()

    def ja(self, *extra, **kw):
        with mock.patch.object(lg.ja_reading, "analyzer_info", return_value={"fake": True}), \
                mock.patch.object(lg.ja_reading, "pron", fake_pron):
            return self.main("--base", "base", "--ja-prior", "sft1", "--terms", str(self.tmp / "terms.json"), *extra, **kw)

    def test_zh_en_only_selects(self):
        code, out, _ = self.main("--allow-unserved", langs="zh,en")
        self.assertEqual(code, 0)
        rep = json.loads(self.out.read_text(encoding="utf-8"))
        self.assertEqual(rep["selected"], "good")
        self.assertEqual(set(rep["inputs"]["arms_sha256"]), {"good", "base", "sft1", "collapse"})
        self.assertEqual(rep["inputs"]["arms_engines"]["good"], ["whisper"])
        self.assertIsNone(rep["inputs"]["terms_sha256"])
        self.assertIn("left out: ", out)
        self.assertIn("selected: good", out)

    def test_japanese_collapse_exits_one(self):
        code, out, _ = self.ja(cands=("collapse",))
        self.assertEqual(code, 1)
        rep = json.loads(self.out.read_text(encoding="utf-8"))
        self.assertEqual(rep["candidates"]["collapse"]["verdict"], "FAIL")
        self.assertEqual(len(rep["inputs"]["terms_sha256"]), 64)
        self.assertIn("collapse: FAIL (JA-BASE:test:ja", out)

    def test_refusals_exit_two_and_write_nothing(self):
        with mock.patch.object(lg.ja_reading, "analyzer_info", return_value=None):
            code, _, err = self.main("--base", "base", "--ja-prior", "sft1", "--terms", str(self.tmp / "terms.json"))
        self.assertEqual(code, 2)
        self.assertIn("fugashi", err)
        self.assertFalse(self.out.exists())
        (self.tmp / "bad-terms.json").write_text(json.dumps({"schema": "other", "terms": {}}), encoding="utf-8")
        with mock.patch.object(lg.ja_reading, "analyzer_info", return_value={"fake": True}):
            code, _, err = self.main("--base", "base", "--ja-prior", "sft1", "--terms", str(self.tmp / "bad-terms.json"))
        self.assertEqual(code, 2)
        self.assertIn("ja-terms", err)
        code, _, err = self.main("--allow-unserved", langs="zh,en", arms=("good", "sft1", "missing"))
        self.assertEqual(code, 2)
        self.assertIn("FileNotFoundError", err)
        self.assertFalse(self.out.exists())

    def test_an_existing_report_is_never_overwritten(self):
        self.out.write_text("earlier report", encoding="utf-8")
        code, _, err = self.main("--allow-unserved", langs="zh,en")
        self.assertEqual(code, 2)
        self.assertIn("exists", err)
        self.assertEqual(self.out.read_text(encoding="utf-8"), "earlier report")

    def test_an_unexpected_error_exits_three(self):
        err = io.StringIO()
        with contextlib.redirect_stderr(err), mock.patch.object(lg, "run_gate", side_effect=KeyError("bug")):
            code = lg.run_main(["--lines", str(self.tmp / "lines.jsonl"), "--langs", "zh,en", "--out", str(self.out),
                                "--zhen-ref", "sft1", "--arm", f"good={self.tmp / 'good.jsonl'}",
                                "--arm", f"sft1={self.tmp / 'sft1.jsonl'}", "--candidate", "good", "--allow-unserved"])
        self.assertEqual(code, 3)
        self.assertIn("KeyError", err.getvalue())
        self.assertFalse(self.out.exists())

    def test_a_malformed_arm_is_an_argument_error(self):
        with contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit) as cm:
            lg.main(["--lines", "x", "--arm", "noequals", "--candidate", "a", "--langs", "zh", "--out", "y"])
        self.assertEqual(cm.exception.code, 2)


if __name__ == "__main__":
    unittest.main()
