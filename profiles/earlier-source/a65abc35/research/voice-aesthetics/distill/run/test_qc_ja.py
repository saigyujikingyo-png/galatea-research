"""CPU tests for qc_ja (QC v1.2-ja) with synthetic rows and a fake pron (no models, no fugashi)."""
import contextlib
import hashlib
import io
import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parent))
import make_jobs  # noqa: E402
import qc_ja as qc  # noqa: E402
import ja_reading  # noqa: E402

KANJI = {"今日": "キョウ", "下": "サ", "見": "ミ", "足": "タ", "本": "ホン", "日": "ニチ", "出": "ダ", "残": "ノコ",
         "待": "マ", "変": "カ", "学習率": "ガクシュウリツ", "乗": "ジョウ", "成程": "ナルホド", "確": "タシ", "途中": "トチュウ",
         "急": "キュウ", "面白": "オモシロ", "作者": "サクシャ", "突然": "トツゼン", "登録": "トウロク", "人": "ニン"}
_KEYS = sorted(KANJI, key=len, reverse=True)


def fake_pron(text):
    """Longest match over a small kanji dictionary; everything else through to_katakana (kana stay kana)."""
    out, i = [], 0
    while i < len(text):
        k = next((k for k in _KEYS if text.startswith(k, i)), None)
        if k:
            out.append(KANJI[k])
            i += len(k)
        else:
            out.append(ja_reading.to_katakana(text[i]))
            i += 1
    return "".join(out)


TERMS = {"GPU": {"primary": "ジーピーユー", "readings": ["ジーピーユー"]},
         "loss": {"primary": "ロス", "readings": ["ロス"]},
         "checkpoint": {"primary": "チェックポイント", "readings": ["チェックポイント"]},
         "Docker": {"primary": "ドッカー", "readings": ["ドッカー", "ドッカ"]},
         "batch size": {"primary": "バッチサイズ", "readings": ["バッチサイズ"]}}
MASTER = qc.master_prompt_text()
GOOD = {"status": "GENERATED", "cap_hit": False, "clipped_samples": 0}
FE = {"ar_syl_s": 7.0, "head_silence_s": 0.1, "tail_silence_s": 0.2, "seconds": 3.0}


def job(jid="j1", content="ログ、もう見た？", **kw):
    j = {"job_id": jid, "row_id": jid, "lang": "ja", "content": content, "fish_control": content, "category": "daily_life",
         "subcat": None, "register": "plain", "teacher_ref": "d11-master", "seed": 17}
    j.update(kw)
    return j


def run(content, transcript, cos=0.86, seconds=3.0, receipt=GOOD, feats=FE, lid=None, scores=None, meter=None, **kw):
    jobs = {"j1": job(content=content, **kw)}
    asr = {} if transcript is None else {"j1": transcript}
    rows, summary, terms = qc.judge(jobs, {"j1": dict(receipt, job_id="j1")}, asr, {"j1": {"cos": cos, "seconds": seconds}},
                                    {"j1": dict(feats, job_id="j1")}, TERMS, fake_pron, MASTER, meter=meter,
                                    scores={"j1": scores} if scores else None, lid={"j1": lid} if lid else None)
    return rows[0], summary, terms


class V13(unittest.TestCase):
    """QC v1.3-ja after the Japanese pilot's listening (2026-11-27, one reviewer, relayed)."""

    def test_folds(self):
        self.assertEqual(qc.kana_fold_light("エポック"), qc.kana_fold_light("エポク"))
        self.assertEqual(qc.kana_fold_light("ログー"), "ログ")
        self.assertNotEqual(qc.kana_fold_light("サンボン"), qc.kana_fold_light("サンホン"))   # voicing still counts in Q2
        self.assertEqual(qc.kana_fold("パイトーチ"), qc.kana_fold("バイトーチ"))
        self.assertEqual(qc.kana_fold("ヂヅヴ"), "シスフ")

    def test_term_heard_by_sound(self):
        terms = qc.Terms({"PyTorch": {"primary": "パイトーチ", "readings": ["パイトーチ"]},
                          "PR": {"primary": "ピーアール", "readings": ["ピーアール"]}})
        pron = lambda t: {"配当値のロス": "ハイトウチノロス"}.get(t, ja_reading.to_katakana(t))   # noqa: E731
        self.assertEqual(qc.hear_ja("PyTorch", terms, "配当値のロス", "PyTorchのロス", pron), "sound")
        self.assertIsNone(qc.hear_ja("PyTorch", terms, "配当値のロス", "PyTorchのロス"))   # v1.2 path: no pron
        self.assertIsNone(qc.hear_ja("PR", terms, "ピアノの番号", "PRの番号", ja_reading.to_katakana))   # a true miss stays

    def test_reading_judge_flags(self):
        jobs = {"j1": job()}
        args = (jobs, {"j1": dict(GOOD, job_id="j1")}, {"j1": "ログもう見た"}, {"j1": {"cos": 0.86, "seconds": 3.0}},
                {"j1": dict(FE, job_id="j1")}, TERMS, fake_pron, MASTER)
        ans = {"chinese_reading": ["見"], "omitted": [], "misread": [], "verdict": "problem"}
        rows, _, _ = qc.judge(*args, reading_judge={"j1": ans})
        self.assertTrue(rows[0]["accept"])
        self.assertIn("JA-XTALK:見", rows[0]["flag"])
        rows, _, _ = qc.judge(*args, reading_judge={"j1": ans}, reading_judge_mode="gate")
        self.assertEqual(rows[0]["reject"], ["JA-XTALK:見"])
        rows, _, _ = qc.judge(*args, reading_judge={})
        self.assertIn("JA-JUDGE:no_result", rows[0]["flag"])
        with self.assertRaises(ValueError):
            qc.judge(*args, reading_judge={}, reading_judge_mode="loose")


class ReadingErrorRate(unittest.TestCase):
    def test_accept_clean(self):
        r, summary, _ = run("ログ、もう見た？", "ログもう見た")
        self.assertTrue(r["accept"], r)
        self.assertEqual(r["ter"], 0.0)
        self.assertEqual(r["flag"], [])
        self.assertEqual(summary["qc_version"], "1.3-ja")

    def test_threshold_edge(self):
        src = "かきくけこさしすせそたちつてとなにぬねの。"                       # 20 kana
        r, _, _ = run(src, "がきくけこざしすせぞたちつてとなにぬねの")           # 3 edits: 0.15 is not above the limit
        self.assertEqual(r["ter"], 0.15)
        self.assertTrue(r["accept"], r)
        r, _, _ = run(src, "がきくけこざしすせぞだちつてとなにぬねの")           # 4 edits: 0.2
        self.assertEqual(r["reject"], ["Q2:ter"])
        self.assertIn("reading", r)                                              # audit trail for the listener

    def test_kanji_and_kana_spellings_read_alike(self):
        r, _, _ = run("今日、見た？", "きょう見た")
        self.assertEqual(r["ter"], 0.0)

    def test_fillers_removed_on_both_sides(self):
        r, _, _ = run("えっと、ログ、もう見た？", "ログもう見た")
        self.assertEqual(r["ter"], 0.0)
        r, _, _ = run("ログ、もう見た？", "あの、ログもう見た")
        self.assertEqual(r["ter"], 0.0)
        self.assertEqual(qc.remove_fillers("へえー、そうなんだ"), "へえー、そうなんだ")   # not a filler inside a word
        self.assertEqual(qc.remove_fillers("まあ、えっと、いいか"), "、、いいか")

    def test_numbers_read_alike(self):
        # v1.3 with ja_numnorm v1: digits, kanji and kana numbers meet at the kana layer (spoken() on both sides)
        for src, asr in (("3本でいい？", "三本でいい"), ("3本でいい？", "さんぼんでいい"),
                         ("23時45分か、あと1本だけ。", "二十三時四十五分か、あといっぽんだけ"),
                         ("60%は終わった。", "六十パーセントは終わった"), ("2月3日に出す。", "にがつみっかに出す"),
                         ("1日に出す。", "ついたちに出す"), ("1日に出す。", "いちにちに出す"),       # 1日 stays in digits
                         ("先に食べよっか。", "先に食べよっか"), ("10分後に出る。", "十分後に出る")):
            r, _, _ = run(src, asr)
            self.assertTrue(r["accept"], (src, asr, r))
            self.assertEqual(r["ter"], 0.0, (src, asr, r))
        r, _, _ = run("3本でいい？", "さんほんでいい")                              # a voicing slip shows in Q2
        self.assertEqual(r["ter"], round(1 / 7, 3))                              # サンボンデイイ: 1 of 7
        self.assertEqual(qc.kanji_numerals_to_digits("一緒に三本、十分だよ、十分後に、一時停止、二十三時"),
                         "一緒に3本、十分だよ、10分後に、一時停止、23時")
        self.assertEqual(qc.strip_numerals("一緒に3本、十分だよ、十分後に"), "一緒に本、十分だよ、分後に")
        self.assertEqual(qc.strip_numerals("先に食べよっか、ついたち", qc.KANA_1DAY), "先に食べよっか、日")

    def test_numbers_left_to_q_num_v12(self):
        p = lambda s: "".join(qc.reading(s, qc.Terms(TERMS), fake_pron, version="1.2"))   # noqa: E731
        self.assertEqual(p("3本でいい？"), p("三本でいい"))
        self.assertEqual(p("1日に出す。"), p("ついたちに出す"))                    # a fixed counter in kana

    def test_width_folding(self):
        r, _, _ = run("GPUのメモリ、足りる？", "ＧＰＵのメモリ足りる")
        self.assertTrue(r["accept"], r)
        self.assertEqual(r["ter"], 0.0)


class LatinTerms(unittest.TestCase):
    def test_latin_and_katakana_compare_equal(self):
        for tr in ("ロスが下がらない", "lossが下がらない", "LOSSが下がらない"):
            r, _, terms = run("lossが下がらない。", tr, category="code_mix_work")
            self.assertTrue(r["accept"], (tr, r))
            self.assertEqual(r["ter"], 0.0, tr)
        r, _, terms = run("lossが下がらない。", "ロスが下がらない", category="code_mix_work")
        self.assertEqual(r["terms_reading"], ["loss"])
        self.assertEqual(terms["loss"]["heard_as_reading"], 1)
        r, _, _ = run("GPUのメモリ、足りる？", "ジーピーユーのメモリ足りる")
        self.assertTrue(r["accept"], r)
        r, _, _ = run("GPUのメモリ、足りる？", "G P Uのメモリ足りる")                 # spelled letters, qc_v1.hear
        self.assertTrue(r["accept"], r)

    def test_term_missed_rejects_and_is_retryable(self):
        r, _, terms = run("lossが下がらない。", "ボスが下がらない", category="code_mix_work")
        self.assertIn("Q-TERM", r["reject"])
        self.assertEqual(r["terms_missed"], ["loss"])
        self.assertEqual(terms["loss"]["missed"], 1)
        self.assertTrue(all(qc.retryable_ja(x) for x in r["reject"]), r["reject"])

    def test_reading_edit_distance_edge(self):
        for tr, heard in (("チェックポインを残して", True),       # 1 of 8 edits
                          ("チェックポンを残して", True),         # 2 of 8 = 0.25: still heard
                          ("チェクポンを残して", False)):         # 3 of 8
            r, _, _ = run("checkpointを残して。", tr, category="code_mix_work")
            self.assertEqual("Q-TERM" not in r["reject"], heard, (tr, r))
        r, _, _ = run("checkpointを残して。", "チェックポイントファイルを残して", category="code_mix_work")
        self.assertNotIn("Q-TERM", r["reject"])                                  # a reading inside a longer run

    def test_reading_the_source_already_has_needs_an_extra_copy(self):
        terms = dict(TERMS, merge={"primary": "マージ"})
        jobs = {"j1": job(content="mergeしてから、マージ結果を見る。", category="code_mix_work")}
        args = ({"j1": dict(GOOD, job_id="j1")},)
        spk, feats = {"j1": {"cos": 0.86, "seconds": 3.0}}, {"j1": dict(FE, job_id="j1")}
        rows, _, _ = qc.judge(jobs, *args, {"j1": "してから、マージ結果を見る"}, spk, feats, terms, fake_pron, MASTER)
        self.assertIn("Q-TERM", rows[0]["reject"])
        rows, _, _ = qc.judge(jobs, *args, {"j1": "マージしてから、マージ結果を見る"}, spk, feats, terms, fake_pron, MASTER)
        self.assertNotIn("Q-TERM", rows[0]["reject"])

    def test_forced_scores_only_flag(self):
        r, _, _ = run("lossが下がらない。", "ボスが下がらない", scores={"loss": -0.5}, category="code_mix_work")
        self.assertNotIn("Q-TERM", r["reject"])                                  # v1.3: soft line -3.5 (pilot G3 vs A9...)
        self.assertIn("Q-TERM-SOFT", r["flag"])
        self.assertEqual(r["term_min_logprob"], {"term": "loss", "logprob": -0.5})
        r, _, _ = run("lossが下がらない。", "ボスが下がらない", scores={"loss": -4.5}, category="code_mix_work")
        self.assertIn("Q-TERM", r["reject"])                                     # below the line: still a miss
        r, _, _ = run("lossが下がらない。", "ロスが下がらない", scores={"loss": -3.0}, category="code_mix_work")
        self.assertTrue(r["accept"], r)
        self.assertIn("Q-TERM-LOW", r["flag"])

    def test_multiword_and_case_insensitive_keys(self):
        t = qc.Terms(TERMS)
        self.assertEqual(t.spans("Dockerとbatch sizeとdockerとREADME"),
                         [(0, 6, "Docker", True), (7, 17, "batch size", True), (18, 24, "Docker", True),
                          (25, 31, "readme", False)])
        self.assertEqual(t.substitute("batch sizeを半分に"), "バッチサイズを半分に")
        r, _, _ = run("batch sizeを半分にした。", "バッチサイズを半分にした", category="code_mix_work")
        self.assertTrue(r["accept"], r)
        r, _, _ = run("dockerのログ見た？", "ドッカのログ見た", category="code_mix_work")   # a second accepted reading
        self.assertNotIn("Q-TERM", r["reject"])

    def test_latin_word_without_reading(self):
        r, _, _ = run("seedを変えた。", "seedを変えた", category="code_mix_work")
        self.assertTrue(r["accept"], r)
        self.assertIn("Q-TERM-NOREADING", r["flag"])
        self.assertEqual(r["terms_noreading"], ["seed"])
        r, _, _ = run("seedを変えた。", "シードを変えた", category="code_mix_work")
        self.assertIn("Q-TERM", r["reject"])                                     # Latin hearing only

    def test_bad_terms_entry_refused(self):
        with self.assertRaises(ValueError):
            qc.Terms({"GPU": {"primary": "GPU"}})
        with self.assertRaises(ValueError):                                        # a written-out word is not a reading
            qc.Terms({"train.py": {"primary": "トレイン.py"}})

    def test_silent_separators_in_readings(self):
        t = qc.Terms({"train.py": {"primary": "トレインドットパイ", "readings": ["トレイン．ピーワイ", "トレイン・ピー ワイ"]}})
        self.assertEqual(t.entries["train.py"]["readings"], ("トレインドットパイ", "トレインピーワイ"))


class Numbers(unittest.TestCase):
    def test_number_mismatch(self):
        r, _, _ = run("3本でいい？", "4本でいい")
        self.assertIn("Q-NUM", r["reject"])
        self.assertEqual(r["numbers"], {"source": ["3"], "asr": ["4"], "missing": ["3"]})

    def test_number_read_in_kanji_or_kana(self):
        r, _, _ = run("3本でいい？", "三本でいい")
        self.assertNotIn("Q-NUM", r["reject"])
        r, _, _ = run("10:30から会議。", "十時半から会議")
        self.assertNotIn("Q-NUM", r["reject"])

    def test_extra_number_in_fixed_words(self):
        r, _, _ = run("お腹いっぱい。", "お腹一杯")             # no digit in the source: nothing to cover
        self.assertNotIn("Q-NUM", r["reject"])
        r, _, _ = run("ほんとおかしい。", "ほんとおかしい")      # no kana counter inside a word
        self.assertNotIn("Q-NUM", r["reject"])

    def test_scientific_notation(self):
        r, _, _ = run("学習率は1e-4にしといた。", "学習率は10のマイナス4乗にしといた")
        self.assertTrue(r["accept"], r)
        r, _, _ = run("学習率は1e-4にしといた。", "学習率は10の4乗にしといた")
        self.assertIn("Q-NUM", r["reject"])                                      # the sign was lost


class Hallucination(unittest.TestCase):
    def test_known_phrase_is_no_transcript(self):
        r, _, _ = run("うん。", "ご視聴ありがとうございました", subcat="backchannel", category="duplex_short")
        self.assertEqual(r["reject"], ["Q2:hallucination"])
        self.assertEqual(r["hallucination"], ["ご視聴ありがとうございました"])
        self.assertTrue(qc.retryable_ja("Q2:hallucination"))
        r, _, _ = run("ログ、もう見た？", "ログもう見た。ご視聴ありがとうございました")
        self.assertEqual(r["reject"], ["Q2:hallucination"])                      # appended to a good transcript

    def test_phrase_in_the_source_is_content(self):
        r, _, _ = run("チャンネル登録、まだしてない。", "チャンネル登録まだしてない")
        self.assertTrue(r["accept"], r)

    def test_missing_transcript(self):
        r, _, _ = run("ログ、もう見た？", None)
        self.assertEqual(r["reject"], ["Q2:no_transcript"])


class Leak(unittest.TestCase):
    def test_master_text_from_the_lock(self):
        self.assertEqual(MASTER, "这本书前半本有点闷，可是到了中间，作者突然换了一种写法，我就停不下来了。")

    def test_trigram_of_the_master(self):
        r, _, _ = run("この本、途中から急に面白くなった。", "この本途中から急に面白くなった我就停不下来了")
        self.assertIn("Q-LEAK:trigram", r["reject"])
        self.assertIn("我就停", r["leak"]["trigrams"])
        self.assertTrue(qc.retryable_ja("Q-LEAK:trigram"))

    def test_simplified_character(self):
        r, _, _ = run("この本、途中から急に面白くなった。", "この本途中から急に面白くなった这")
        self.assertIn("Q-LEAK:hanzi", r["reject"])
        self.assertEqual(r["leak"]["hanzi"], ["这"])
        self.assertEqual([qc.simplified_only(c) for c in "们说写来書気"], [True, True, False, False, False, False])

    def test_trigram_written_in_the_source_is_not_a_leak(self):
        r, _, _ = run("作者突然いなくなった。", "作者突然いなくなった")
        self.assertTrue(r["accept"], r)


class LanguageId(unittest.TestCase):
    def test_flag_only_on_long_clips(self):
        r, _, _ = run("ログ、もう見た？", "ログもう見た", lid={"top": [["zh", 0.6], ["ja", 0.4]], "seconds": 2.5})
        self.assertTrue(r["accept"], r)
        self.assertIn("Q-LID", r["flag"])
        self.assertEqual(r["lid_top"], ["zh", 0.6])
        r, _, _ = run("ログ、もう見た？", "ログもう見た", lid={"top": [["zh", 0.6], ["ja", 0.4]], "seconds": 2.0})
        self.assertIn("Q-LID", r["flag"])                                        # 2 s is long enough
        r, _, _ = run("ログ、もう見た？", "ログもう見た", lid={"top": [["zh", 0.6], ["ja", 0.4]], "seconds": 1.9})
        self.assertNotIn("Q-LID", r["flag"])
        r, _, _ = run("ログ、もう見た？", "ログもう見た", lid={"top": [["ja", 0.9], ["zh", 0.1]], "seconds": 3.0})
        self.assertNotIn("Q-LID", r["flag"])

    def test_lid_top(self):
        top = qc.lid_top({"ja": 2.0, "zh": 1.0, "en": 0.0}, 2)
        self.assertEqual([c for c, _ in top], ["ja", "zh"])
        self.assertAlmostEqual(top[0][1], 0.6652, places=4)


class SpecialLines(unittest.TestCase):
    def test_think_opener_of_fillers_only(self):
        kw = dict(subcat="think_opener", category="duplex_short")
        for tr in ("ご視聴ありがとうございました", "嗯", None):
            r, _, _ = run("えっと……", tr, **kw)
            self.assertTrue(r["accept"], (tr, r))
            self.assertIn("skipped", r["text_checks"])
        r, _, _ = run("えっと……", None, cos=0.5, seconds=1.5, **kw)
        self.assertEqual(r["reject"], ["Q8:spk"])                                # Q1, EDGE-01 and SPK still apply
        r, _, _ = run("えっと……", None, feats=dict(FE, head_silence_s=0.5), **kw)
        self.assertEqual(r["reject"], ["EDGE-01:head"])
        r, _, _ = run("ちょっと待って。", "ちょっと待って", **kw)                # not only fillers: Q2 as usual
        self.assertEqual(r["ter"], 0.0)

    def test_backchannel_variants_keep_un_and_uun_apart(self):
        kw = dict(subcat="backchannel", category="duplex_short")
        cases = (("うん。", "ううん", False), ("うん。", "うん", True), ("うん。", "うんっ", True), ("うん。", "うーん", False),
                 ("ううん。", "うん", False), ("ううん。", "ううん", True), ("へえ。", "へー", True), ("そっか。", "そうか", True),
                 ("うんうん。", "うん うん", True), ("うんうん。", "うん", False), ("なるほど。", "成程", True),
                 ("うん。", "", False))
        for src, tr, ok in cases:
            r, summary, _ = run(src, tr, **kw)
            self.assertEqual(r["accept"], ok, (src, tr, r))
            self.assertEqual(r["q2_mode"], "backchannel")
            if not ok:
                self.assertEqual(r["reject"], ["Q2:backchannel"])
        self.assertEqual(summary["backchannel_variant_check"], {"judged": 1, "rejected": 1})

    def test_long_backchannel_uses_the_reading_error_rate(self):
        r, _, _ = run("そうなんだ。", "そうなんだ", subcat="backchannel", category="duplex_short")   # 5 morae
        self.assertNotIn("q2_mode", r)
        self.assertEqual(r["ter"], 0.0)


class AcousticAndSpeaker(unittest.TestCase):
    def test_rate_bounds_in_morae(self):
        for ar, ok in ((3.5, True), (3.49, False), (12.0, True), (12.01, False)):
            r, _, _ = run("ログ、もう見た？", "ログもう見た", feats=dict(FE, ar_syl_s=ar))
            self.assertEqual(r["accept"], ok, (ar, r))
            if not ok:
                self.assertEqual(r["reject"], ["Q1:rate"])

    def test_edge_silence_unchanged(self):
        r, _, _ = run("ログ、もう見た？", "ログもう見た", feats=dict(FE, head_silence_s=0.41))
        self.assertEqual(r["reject"], ["EDGE-01:head"])
        r, _, _ = run("ログ、もう見た？", "ログもう見た", feats=dict(FE, tail_silence_s=0.61))
        self.assertEqual(r["reject"], ["EDGE-01:tail"])
        r, _, _ = run("ログ、もう見た？", "ログもう見た", feats=dict(FE, head_silence_s=0.4, tail_silence_s=0.6))
        self.assertTrue(r["accept"], r)

    def test_speaker_red_line_and_validity(self):
        r, _, _ = run("ログ、もう見た？", "ログもう見た", cos=0.69, seconds=1.2)
        self.assertEqual(r["reject"], ["Q8:spk"])
        r, _, _ = run("ログ、もう見た？", "ログもう見た", cos=0.69, seconds=1.19)
        self.assertTrue(r["accept"], r)
        r, _, _ = run("ログ、もう見た？", "ログもう見た", receipt=dict(GOOD, cap_hit=True))
        self.assertIn("Q1:cap_hit", r["reject"])
        r, _, _ = run("ログ、もう見た？", "ログもう見た", receipt={"status": "ERROR"})
        self.assertEqual(r["reject"], ["Q1:ERROR"])
        jobs = {"j1": job()}
        rows, _, _ = qc.judge(jobs, {"j1": dict(GOOD, job_id="j1")}, {"j1": "ログもう見た"}, {}, {"j1": dict(FE)}, TERMS,
                              fake_pron, MASTER)
        self.assertEqual(rows[0]["reject"], ["Q8:no_spk"])

    def test_style_meter_pass2(self):
        meter_rows = {"a": {"status": "OK", "hard": ["HARD:RR"], "out_of_range": [], "flags": [], "coords": [0, 0, 0, 0.9]},
                      "b": {"status": "OK", "hard": [], "out_of_range": ["brightness"], "flags": ["LIMIT:AR_abs"],
                            "coords": [0, 0, 0, 1.0]},
                      "c": {"status": "NO_FEATURES"}}
        jobs = {k: job(k) for k in "abc"}
        rows, summary, _ = qc.judge(jobs, {k: dict(GOOD, job_id=k) for k in jobs}, {k: "ログもう見た" for k in jobs},
                                    {k: {"cos": 0.86, "seconds": 3.0} for k in jobs}, {k: dict(FE) for k in jobs}, TERMS,
                                    fake_pron, MASTER, meter=meter_rows)
        by = {r["job_id"]: r for r in rows}
        self.assertTrue(by["a"]["accept"])                                    # v1.3: acoustic hard limits flag
        self.assertIn("HARD:RR", by["a"]["flag"])
        old, qc.HARD_MODE = qc.HARD_MODE, "reject"                            # v1.2's rule on demand
        try:
            rows2, _, _ = qc.judge(jobs, {k: dict(GOOD, job_id=k) for k in jobs}, {k: "ログもう見た" for k in jobs},
                                   {k: {"cos": 0.86, "seconds": 3.0} for k in jobs}, {k: dict(FE) for k in jobs}, TERMS,
                                   fake_pron, MASTER, meter=meter_rows)
        finally:
            qc.HARD_MODE = old
        self.assertEqual({r["job_id"]: r for r in rows2}["a"]["reject"], ["HARD:RR"])
        self.assertTrue(by["b"]["accept"])
        self.assertEqual(by["b"]["flag"], ["STYLE:range:brightness", "LIMIT:AR_abs"])
        self.assertEqual(by["c"]["reject"], ["STYLE:no_features"])
        self.assertTrue(summary["pass"].startswith("2"))
        self.assertFalse(any(qc.retryable_ja(x) for x in ("HARD:RR", "STYLE:no_features", "Q8:no_spk")))


class Contract(unittest.TestCase):
    def test_retryable_extends_make_jobs(self):
        # make_jobs retries Q-LEAK too since the integration commit (it never occurs on zh or en rows)
        self.assertEqual(set(qc.RETRYABLE_JA), set(make_jobs.RETRYABLE_PREFIXES))
        self.assertIn("Q-LEAK", make_jobs.RETRYABLE_PREFIXES)

    def test_non_japanese_jobs_refused(self):
        with self.assertRaises(ValueError):
            qc.judge({"j1": job(lang="zh")}, {}, {}, {}, {}, TERMS, fake_pron, MASTER)
        with self.assertRaises(ValueError):
            qc.judge({"j1": job(lang=None)}, {}, {}, {}, {}, TERMS, fake_pron, MASTER)

    def test_empty_lists_for_japanese(self):
        self.assertEqual(qc.TERM_ASR_ALIASES, {})
        self.assertEqual(qc.TERM_ASR_ALLOWLIST, frozenset())
        self.assertEqual(qc.TERM_MISSED_SOFT, -3.5)                             # v1.3, from the pilot

    def test_asr_pure_parts(self):
        t = qc.Terms(TERMS)
        text = "GPUとlossを見る"
        spans = t.spans(text)
        new, sp = qc.substitute_spans(text, spans, t)
        self.assertEqual(new, "ジーピーユーとロスを見る")
        self.assertEqual([new[s:e] for s, e, _, _ in sp], ["ジーピーユー", "ロス"])
        offsets = [(0, 1), (1, 3), (3, 4), (4, 6), (6, 8)]                         # fake tokens over "GPUとlossを..."
        scores = qc.span_scores([-1.0, -3.0, -0.1, -2.0, -0.5], offsets, [(0, 3, "GPU", True), (4, 8, "loss", True)])
        self.assertEqual(scores, {"GPU": -2.0, "loss": -1.25})

    def test_forced_scores_take_the_better_spelling(self):
        def score(t):                          # one token per character: Latin letters -3, katakana -1, the rest -0.5
            lp = [-3.0 if c.isascii() and c.isalpha() else -1.0 if "ァ" <= c <= "ヺ" or c == "ー" else -0.5 for c in t]
            return lp, [(i, i + 1) for i in range(len(t))]
        t = qc.Terms(TERMS)
        sc, detail = qc.forced_term_scores("lossとseedを見る", t, score)
        self.assertEqual(sc, {"loss": -1.0, "seed": -3.0})             # loss: katakana wins; seed has no reading
        self.assertEqual(detail["loss"], {"latin": -3.0, "katakana": -1.0})
        self.assertEqual(detail["seed"], {"latin": -3.0})
        self.assertEqual(qc.forced_term_scores("ログを見る", t, score), ({}, {}))
        seen = []
        qc.forced_term_scores("GPUを見る", t, lambda s: (seen.append(s), score(s))[1])
        self.assertEqual(seen, [" GPUを見る", "ジーピーユーを見る"])      # the leading space only before a Latin start


class Summary(unittest.TestCase):
    def test_distributions_and_spk_diagnostics(self):
        jobs, asr, spk, rec, feats, lid = {}, {}, {}, {}, {}, {}
        lines = (("L1", "ログ、もう見た？", "plain"), ("L2", "今日、見ました？", "polite"), ("L3", "かきくけこ。", "plain"))
        trs = {"L1": "ログもう見た", "L2": "きょう見ました", "L3": "かきくけご"}
        embs = {("L1", 17): [1.0, 0.0, 0.0], ("L1", 29): [0.9, 0.1, 0.0], ("L2", 17): [1.0, 0.1, 0.0],
                ("L2", 29): [0.95, 0.0, 0.1], ("L3", 17): [0.0, 1.0, 0.0], ("L3", 29): [0.0, 0.9, 0.1]}
        for lid_, text, reg in lines:
            for seed in (17, 29):
                ref = "c1-curious_light" if lid_ == "L3" else "d11-master"
                jid = f"{lid_}-s{seed}"
                jobs[jid] = job(jid, text, row_id=lid_, seed=seed, register=reg, teacher_ref=ref,
                                category="code_mix_work" if lid_ == "L3" else "daily_life")
                asr[jid], rec[jid], feats[jid] = trs[lid_], dict(GOOD), dict(FE)
                spk[jid] = {"cos": 0.8 if ref == "d11-master" else 0.72, "seconds": 3.0, "emb": embs[(lid_, seed)]}
                lid[jid] = {"top": [["ja", 0.8], ["zh", 0.2]] if seed == 17 else [["zh", 0.7], ["ja", 0.3]], "seconds": 3.0}
        rows, summary, _ = qc.judge(jobs, rec, asr, spk, feats, TERMS, fake_pron, MASTER, lid=lid)
        ter = summary["reading_error_rate"]
        self.assertEqual(ter["all"]["n"], 6)
        self.assertEqual(ter["by_register"]["polite"]["n"], 2)
        self.assertEqual(ter["by_category"]["code_mix_work"]["median"], 0.2)          # かきくけご: 1 of 5
        self.assertEqual(ter["by_reference"]["d11-master"]["median"], 0.0)
        self.assertEqual(ter["by_category"]["code_mix_work"]["over_max"], 2)
        self.assertEqual(summary["accepted_by_reference"], {"d11-master": 4})
        sp = summary["spk"]
        self.assertEqual(sp["spk01_to_master"]["d11-master"]["n"], 4)
        self.assertEqual(sp["pilot_identity"]["d11_median"], 0.8)
        self.assertTrue(sp["pilot_identity"]["go_item_met"])
        self.assertFalse(sp["pilot_identity"]["no_go_candidate"])
        self.assertEqual(sp["cos_to_ja_d11_centre"]["centre_clips"], 4)
        self.assertEqual(sp["cos_to_ja_d11_centre"]["d11-master"]["n"], 4)
        self.assertGreater(sp["cos_to_ja_d11_centre"]["d11-master"]["min"], 0.95)
        self.assertEqual(sp["seed_pair_cos"]["d11-master"]["n"], 2)
        self.assertEqual(sp["seed_pair_cos"]["c1-curious_light"]["n"], 1)
        self.assertGreater(sp["seed_pair_cos"]["c1-curious_light"]["median"], 0.99)
        lsum = summary["lid"]
        self.assertEqual(lsum["clips_ge_2s"], 6)
        self.assertEqual(lsum["top_language_ge_min_seconds"], {"ja": 3, "zh": 3})
        self.assertEqual(lsum["flagged"], 3)
        self.assertEqual(summary["reasons"]["Q-LID"], 3)

    def test_asr_limit_candidates(self):
        texts = ["lossがまだ高い。", "lossのグラフを見て。", "lossだけ下がった。"]
        jobs = {f"j{i}": job(f"j{i}", texts[i % 3], category="code_mix_work") for i in range(6)}
        asr = {k: j["content"].replace("loss", "ボス").rstrip("。") for k, j in jobs.items()}
        rows, summary, terms = qc.judge(jobs, {k: dict(GOOD) for k in jobs}, asr, {k: {"cos": 0.86, "seconds": 3.0} for k in jobs},
                                        {k: dict(FE) for k in jobs}, TERMS, fake_pron, MASTER)
        self.assertTrue(all("Q-TERM" in r["reject"] for r in rows))               # never downgraded automatically
        self.assertEqual(list(summary["asr_limit_candidates"]), ["loss"])
        self.assertEqual(terms["loss"]["texts"], 3)
        self.assertEqual(terms["loss"]["miss_rate"], 1.0)


class JudgeFiles(unittest.TestCase):
    """The judge command on files, with the analyzer patched out (fugashi is not installed here)."""

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        d = self.d = Path(self.tmp.name)
        self.jobs = [job("a-s17", "lossが下がらない。", row_id="a", category="code_mix_work"),
                     job("a-s29", "lossが下がらない。", row_id="a", seed=29, category="code_mix_work")]
        (d / "receipts").mkdir()
        self.write("jobs.jsonl", self.jobs)
        self.write("receipts/worker-0.jsonl", [dict(GOOD, job_id=j["job_id"]) for j in self.jobs])
        self.write("asr.jsonl", [{"job_id": "a-s17", "engine": "whisper", "language": "ja", "transcript": "ロスが下がらない",
                                  "seconds": 2.4, "lid": [["ja", 0.9], ["zh", 0.1]], "term_scores": {"loss": -1.2}},
                                 {"job_id": "a-s29", "engine": "whisper", "language": "ja", "transcript": "ボスが下がらない",
                                  "seconds": 2.4, "lid": [["zh", 0.7], ["ja", 0.3]], "term_scores_error": "x"}])
        (d / "spk01.json").write_text(json.dumps({"items": {"render/a-s17.flac": {"cos": 0.85, "seconds": 2.4},
                                                            "render/a-s29.flac": {"cos": 0.83, "seconds": 2.4}}}), encoding="utf-8")
        self.write("spk-emb.jsonl", [{"job_id": "a-s17", "emb": [1.0, 0.0]}, {"job_id": "a-s29", "emb": [0.8, 0.6]}])
        self.write("feats.jsonl", [dict(FE, job_id=j["job_id"], morae_est=9) for j in self.jobs])
        (d / "ja_terms.json").write_text(json.dumps({"schema": qc.TERMS_SCHEMA, "terms": TERMS}, ensure_ascii=False),
                                         encoding="utf-8")

    def tearDown(self):
        self.tmp.cleanup()

    def write(self, name, rows):
        (self.d / name).write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8")

    def argv(self, **over):
        a = {"--jobs": "jobs.jsonl", "--receipts": "receipts", "--asr": "asr.jsonl", "--spk": "spk01.json",
             "--feats": "feats.jsonl", "--terms": "ja_terms.json", "--out": "qc1", "--spk-emb": "spk-emb.jsonl", **over}
        return ["judge"] + [x for k, v in a.items() for x in (k, str(self.d / v))]

    def judge(self, argv):
        with mock.patch.object(qc.ja_reading, "analyzer_info", return_value={"fugashi": "test"}), \
                mock.patch.object(qc.ja_reading, "pron", fake_pron), contextlib.redirect_stdout(io.StringIO()):
            qc.main(argv)

    def test_judge_command(self):
        self.judge(self.argv())
        rows = {r["job_id"]: r for r in qc.read_jsonl(self.d / "qc1" / "qc.jsonl")}
        self.assertTrue(rows["a-s17"]["accept"], rows["a-s17"])
        self.assertEqual(rows["a-s29"]["reject"], ["Q-TERM"])
        self.assertIn("Q-LID", rows["a-s29"]["flag"])
        out = json.loads((self.d / "qc1" / "qc-summary.json").read_text(encoding="utf-8"))
        s = out["summary"]
        self.assertEqual((s["items"], s["accepted"], s["term_score_errors"], s["clips_with_term_scores"]), (2, 1, 1, 1))
        self.assertEqual(s["inputs"]["master_text_sha256"], hashlib.sha256(MASTER.encode("utf-8")).hexdigest())
        self.assertEqual(s["inputs"]["analyzer"], {"fugashi": "test"})
        self.assertEqual(s["spk"]["seed_pair_cos"]["d11-master"]["median"], 0.8)
        self.assertEqual(out["terms"]["loss"]["clips"], 2)

    def test_refusals(self):
        with mock.patch.object(qc.ja_reading, "analyzer_info", return_value=None), self.assertRaises(SystemExit):
            qc.main(self.argv())                                                 # no analyzer: no judge at all
        self.write("asr-zh.jsonl", [{"job_id": "a-s17", "engine": "whisper", "transcript": "x"}])
        with self.assertRaises(SystemExit):
            self.judge(self.argv(**{"--asr": "asr-zh.jsonl"}))                    # not transcribed in Japanese mode
        self.write("jobs-zh.jsonl", [dict(self.jobs[0], lang="zh")])
        with self.assertRaises(SystemExit):
            self.judge(self.argv(**{"--jobs": "jobs-zh.jsonl"}))


if __name__ == "__main__":
    unittest.main()
