"""CPU tests for qc_v1.judge with synthetic inputs (no models)."""
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import qc_v1 as qc  # noqa: E402

GOOD = {"status": "GENERATED", "cap_hit": False, "clipped_samples": 0}
FE = {"f0_med_st": 15.0, "f0_range_st": 7.5, "hfr_db": -17.5, "ar_syl_s": 5.0}


def run(content, transcript, cos=0.86, receipt=GOOD, feats=FE, anchor="study_daily"):
    jobs = {"j1": {"job_id": "j1", "content": content, "anchor": anchor}}
    asr = transcript if isinstance(transcript, dict) else {"paraformer": {"j1": transcript}}
    rows, summary, terms = qc.judge(jobs, {"j1": dict(receipt, job_id="j1")}, asr,
                                    {"j1": {"cos": cos, "seconds": 5.0}}, {"j1": dict(feats, job_id="j1")})
    return rows[0], terms


class Judge(unittest.TestCase):
    def test_accept_clean(self):
        r, _ = run("这个 loss 从第三个 epoch 开始就不怎么降了。", "这个loss从第三个epoch开始就不怎么降了")
        self.assertTrue(r["accept"], r)
        self.assertEqual(r["flag"], [])

    def test_number_misread_is_rejected(self):
        r, _ = run("延迟大概 120 毫秒。", "延迟大概两毫秒")
        self.assertIn("Q-NUM", r["reject"])
        r2, _ = run("延迟大概 120 毫秒。", "延迟大概一百二十毫秒")
        self.assertNotIn("Q-NUM", r2["reject"])
        r3, _ = run("延迟大概 120 毫秒。", "延迟大概120毫秒")
        self.assertNotIn("Q-NUM", r3["reject"])

    def test_term_missing_is_rejected(self):
        r, terms = run("第三个 epoch 之后再看。", "第三个一波之后再看")
        self.assertIn("Q-TERM", r["reject"])
        self.assertEqual(r["terms_missed"], ["epoch"])
        self.assertEqual(terms["epoch"]["missed"], 1)
        self.assertEqual(terms["epoch"]["texts"], 1)

    def test_frequent_miss_never_downgraded_automatically(self):
        texts = ["这个 LoRA 先别动。", "LoRA 的秩改成八。", "再看一下 LoRA 的 loss。"]
        jobs = {f"j{i}": {"job_id": f"j{i}", "content": texts[i % 3], "anchor": "study_daily"} for i in range(6)}
        asr = {"paraformer": {f"j{i}": texts[i % 3].replace("LoRA", "劳拉") for i in range(6)}}
        rec = {k: dict(GOOD, job_id=k) for k in jobs}
        spk = {k: {"cos": 0.86, "seconds": 3.0} for k in jobs}
        rows, summary, terms = qc.judge(jobs, rec, asr, spk, {k: dict(FE, job_id=k) for k in jobs})
        self.assertTrue(all("Q-TERM" in r["reject"] for r in rows))            # the user asked for automatic removal
        self.assertEqual(list(summary["asr_limit_candidates"]), ["lora"])        # listed for the listener instead
        old = qc.TERM_ASR_ALLOWLIST
        try:
            qc.TERM_ASR_ALLOWLIST = frozenset({"lora"})                        # only an explicit allowlist downgrades
            rows2, _, _ = qc.judge(jobs, rec, asr, spk, {k: dict(FE, job_id=k) for k in jobs})
        finally:
            qc.TERM_ASR_ALLOWLIST = old
        self.assertTrue(all("Q-TERM" not in r["reject"] and "Q-TERM-ASR" in r["flag"] for r in rows2))

    def test_heard_normalisation(self):
        self.assertTrue(qc.heard("png", "导出成 P N G 就行"))
        self.assertTrue(qc.heard("checkpoint", "存一个 check point"))
        self.assertTrue(qc.heard("https", "走 H T T P S"))
        self.assertTrue(qc.heard("utf", "文件是 UTF-8 编码"))
        self.assertTrue(qc.heard("mp", "转成mp3"))
        self.assertTrue(qc.heard("gpt", "用GPT-4o看看"))
        self.assertTrue(qc.heard("okay", "ok 我知道了"))
        self.assertFalse(qc.heard("epoch", "第三个一波"))
        self.assertEqual(qc.term_words("UTF-8 和 GPT-4o 的 thirty 个 Dark-mode 截图"), ["utf", "gpt", "dark", "mode"])

    def test_pure_english_left_to_word_error_rate(self):
        r, _ = run("Okay, let me check the logs.", {"whisper": {"j1": "Ok, let me check the logs."},
                                                    "paraformer": {"j1": "ok let me check the logs"}})
        self.assertNotIn("Q-TERM", r["reject"])
        self.assertTrue(r["accept"], r)

    def test_readings_table_words_fold_in_q2(self):
        # 1.2.1: the teacher now reads README as "Read me"; a correct take is not a Q2 reject
        r, _ = run("Check the README first.", {"whisper": {"j1": "Check the Read me first."}})
        self.assertEqual(r.get("ter"), 0.0)
        self.assertTrue(r["accept"], r)
        r, _ = run("README 写得太简略了。", {"whisper": {"j1": "Read me写得太简略了"}})
        self.assertTrue(r["accept"], r)
        # a line without a table word is judged exactly as under 1.2 ("to do" is not folded there)
        r, _ = run("I have a lot to do.", {"whisper": {"j1": "I have a lot todo."}})
        self.assertGreater(r.get("ter"), 0.0)

    def test_term_scores_flag(self):
        jobs = {"j1": {"job_id": "j1", "content": "第三个 epoch 之后再看。", "anchor": "study_daily"}}
        rows, _, _ = qc.judge(jobs, {"j1": dict(GOOD, job_id="j1")}, {"whisper": {"j1": "第三个epoch之后再看"}}, {"j1": {"cos": 0.86, "seconds": 3.0}},
                              {"j1": dict(FE, job_id="j1")}, scores={"j1": {"epoch": -3.1}})
        self.assertIn("Q-TERM-LOW", rows[0]["flag"])
        self.assertEqual(rows[0]["term_min_logprob"], {"word": "epoch", "logprob": -3.1})
        self.assertTrue(rows[0]["accept"])

    def test_style_meter_pass2(self):
        jobs = {k: {"job_id": k, "content": "好的。", "anchor": "curious_light"} for k in ("a", "b", "c", "d")}
        rec = {k: dict(GOOD, job_id=k) for k in jobs}
        asr = {"paraformer": {k: "好的" for k in jobs}}
        meter = {"a": {"status": "OK", "hard": ["HARD:RR"], "out_of_range": [], "coords": [0, 0, 0, 0.9]},
                 "b": {"status": "OK", "hard": [], "out_of_range": ["brightness"], "coords": [0, 0, 0, 1.0]},
                 "c": {"status": "NO_FEATURES"},
                 "d": {"status": "OK", "hard": [], "out_of_range": [], "coords": [0.1, -0.2, 0.0, 0.4]}}
        spk = {k: {"cos": 0.86, "seconds": 3.0} for k in jobs}
        rows, summary, _ = qc.judge(jobs, rec, asr, spk, {k: dict(FE, job_id=k) for k in jobs}, meter)
        by = {r["job_id"]: r for r in rows}
        self.assertEqual(by["a"]["reject"], ["HARD:RR"])
        self.assertEqual(by["b"]["reject"], [])                                  # v1.2: an extreme alone is kept
        self.assertIn("STYLE:range:brightness", by["b"]["flag"])
        self.assertTrue(by["b"]["accept"])
        self.assertEqual(by["b"]["coords"], [0, 0, 0, 1.0])                      # the meter already clamps
        self.assertEqual(by["c"]["reject"], ["STYLE:no_features"])
        self.assertTrue(by["d"]["accept"])
        self.assertEqual(by["d"]["coords"], [0.1, -0.2, 0.0, 0.4])
        self.assertTrue(summary["pass"].startswith("2"))

    def test_style_range_with_hard_limit_still_rejected(self):
        jobs = {"a": {"job_id": "a", "content": "好的。", "anchor": "curious_light"}}
        meter = {"a": {"status": "OK", "hard": ["HARD:dHFR"], "out_of_range": ["energy"], "coords": [1.0, 0, 0, 0]}}
        rows, _, _ = qc.judge(jobs, {"a": dict(GOOD, job_id="a")}, {"paraformer": {"a": "好的"}},
                              {"a": {"cos": 0.86, "seconds": 3.0}}, {"a": dict(FE, job_id="a")}, meter)
        self.assertEqual(rows[0]["reject"], ["HARD:dHFR"])
        self.assertIn("STYLE:range:energy", rows[0]["flag"])

    def test_term_soft_line_from_pilot_listening(self):
        def judge_with(content, transcript, scores):
            jobs = {"j1": {"job_id": "j1", "content": content, "anchor": "study_daily"}}
            rows, _, _ = qc.judge(jobs, {"j1": dict(GOOD, job_id="j1")}, {"whisper": {"j1": transcript}},
                                  {"j1": {"cos": 0.86, "seconds": 3.0}}, {"j1": dict(FE, job_id="j1")}, scores={"j1": scores})
            return rows[0]
        r = judge_with("你现在才想起加 ablation？", "你现在才想起加阿布雷神", {"ablation": -1.7375})
        self.assertTrue(r["accept"], r)                                           # clear by ear, recogniser miss
        self.assertIn("Q-TERM-SOFT", r["flag"])
        self.assertEqual(r["terms_soft"], ["ablation"])
        r = judge_with("你 pull 下来看看。", "你push下来看看", {"pull": -3.6614})
        self.assertIn("Q-TERM", r["reject"])                                      # judged a true misreading
        r = judge_with("明天再看 eval 的结果。", "明天再看意外了结果", {"eval": -4.6325})
        self.assertIn("Q-TERM", r["reject"])
        r = judge_with("这个 config 改了。", "这个空飞格改了", {})
        self.assertIn("Q-TERM", r["reject"])                                      # no score: never softened
        r = judge_with("先存 checkpoint 再看 ablation。", "先存切口碰再看阿布雷神", {"checkpoint": -14.0, "ablation": -1.7})
        self.assertIn("Q-TERM", r["reject"])                                      # one hard miss rejects the clip
        self.assertEqual(r["terms_soft"], ["ablation"])

    def test_aliases_from_pilot_listening(self):
        self.assertTrue(qc.heard("bass", "这首歌的贝斯声压得有点低"))
        self.assertTrue(qc.heard("bass", "the base is low"))
        self.assertTrue(qc.heard("branch", "把这版推到brunch上就收工吧"))
        self.assertTrue(qc.heard("call", "我追到第三层扣就断了"))
        self.assertFalse(qc.heard("batch", "看来beach size得减半"))
        self.assertFalse(qc.heard("pull", "你扑下来看看"))
        self.assertFalse(qc.heard("dataset", "你那边地台set换了吗"))

    def test_alias_must_not_come_from_the_source_itself(self):
        def judge_with(content, transcript, scores):
            jobs = {"j1": {"job_id": "j1", "content": content, "anchor": "study_daily"}}
            rows, _, terms = qc.judge(jobs, {"j1": dict(GOOD, job_id="j1")}, {"whisper": {"j1": transcript}},
                                      {"j1": {"cos": 0.86, "seconds": 3.0}}, {"j1": dict(FE, job_id="j1")}, scores={"j1": scores})
            return rows[0], terms
        r, _ = judge_with("打完 call 记得把折扣码发我。", "打完记得把折扣码发我", {"call": -9.0})
        self.assertIn("Q-TERM", r["reject"])                                      # 扣 of 折扣 is not the word
        r, terms = judge_with("打完 call 记得把折扣码发我。", "打完扣记得把折扣码发我", {"call": -9.0})
        self.assertTrue(r["accept"], r)                                           # one more 扣 than the source has
        self.assertEqual(r["terms_alias"], ["call"])
        self.assertIn("Q-TERM-ALIAS", r["flag"])
        self.assertEqual(terms["call"]["alias_hits"], 1)
        r, _ = judge_with("这首 bass 和 base model 都要调。", "这首和base model都要调", {"bass": -8.0})
        self.assertIn("Q-TERM", r["reject"])                                      # base is already in the source
        r, _ = judge_with("这个 bug 的 log 我追到第三层 call 就断了。", "这个bug的log我追到第三层扣就断了", {"call": -3.54})
        self.assertTrue(r["accept"], r)
        self.assertEqual(r["terms_alias"], ["call"])

    def test_scientific_notation_lines(self):
        r, _ = run("学习率 1e-4 试试。", "学习率十的四次方试试")
        self.assertIn("Q-NUM", r["reject"])                                       # the sign was lost
        r, _ = run("学习率 1e-4 试试。", "学习率10的负4次方试试")
        self.assertTrue(r["accept"], r)
        self.assertEqual(r["ter"], 0.0)                                           # no free edits for the "e"
        r, _ = run("学习率 1e-4 试试。", "学习率一一负四试试")
        self.assertIn("Q-NUM", r["reject"])

    def test_edge_silence(self):
        r, _ = run("好的。", "好的", feats=dict(FE, head_silence_s=0.55, tail_silence_s=0.2))
        self.assertEqual(r["reject"], ["EDGE-01:head"])
        r2, _ = run("好的。", "好的", feats=dict(FE, head_silence_s=0.12, tail_silence_s=0.7))
        self.assertEqual(r2["reject"], ["EDGE-01:tail"])
        r3, _ = run("好的。", "好的", feats=dict(FE, head_silence_s=0.39, tail_silence_s=0.59))
        self.assertTrue(r3["accept"], r3)

    def test_speaker_and_validity(self):
        r, _ = run("好的。", "好的", cos=0.5)
        self.assertIn("Q8:spk", r["reject"])
        r2, _ = run("好的。", "好的", receipt=dict(GOOD, cap_hit=True))
        self.assertIn("Q1:cap_hit", r2["reject"])
        r3, _ = run("好的。", "好的", receipt={"status": "ERROR"})
        self.assertIn("Q1:ERROR", r3["reject"])

    def test_tags_ignored_in_text_check(self):
        r, _ = run("[好奇，语气轻快一点]这个结果有点意思。", "这个结果有点意思")
        self.assertTrue(r["accept"], r)

    def test_ter(self):
        r, _ = run("我们先把实验跑完再讨论下一步。", "我们先把实验跑完再说")
        self.assertIn("Q2:ter", r["reject"])


class DualEngine(unittest.TestCase):
    def test_number_needs_both_engines_wrong(self):
        r, _ = run("延迟大概 120 毫秒。", {"paraformer": {"j1": "延迟大概两毫秒"}, "whisper": {"j1": "延迟大概120毫秒"}})
        self.assertNotIn("Q-NUM", r["reject"])
        r2, _ = run("延迟大概 120 毫秒。", {"paraformer": {"j1": "延迟大概两毫秒"}, "whisper": {"j1": "延迟大概12毫秒"}})
        self.assertIn("Q-NUM", r2["reject"])

    def test_best_engine_per_component(self):
        r, terms = run("帮我看一下这个 config，现在连不上了。",
                       {"paraformer": {"j1": "帮我看一下这个康菲格现在连不上了"}, "whisper": {"j1": "幫我看一下這個config現在連不上了"}})
        self.assertNotIn("Q-TERM", r["flag"])
        self.assertEqual(terms["config"]["missed"], 0)
        self.assertEqual(r["ter_engine"], "paraformer")
        self.assertTrue(r["accept"], r)   # the transliterated "config" is not counted as Chinese errors


if __name__ == "__main__":
    unittest.main()
