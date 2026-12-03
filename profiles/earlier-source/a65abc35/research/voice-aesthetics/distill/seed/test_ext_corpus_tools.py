"""Unit tests for the Japanese and strong-emotion corpus tools (stdlib only): checkers, plans and assembly helpers."""
import collections
import json
import random
import sys
import unittest
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import assemble_emo as ae  # noqa: E402
import assemble_ja as aj  # noqa: E402
import check_seed as cs  # noqa: E402
import check_seed_emo as ce  # noqa: E402
import check_seed_ja as cj  # noqa: E402
import expand_emo as ee  # noqa: E402
import expand_plan_ja as epj  # noqa: E402

NF = HERE.parents[1] / "corpus" / "natural-flow.zh-CN.jsonl"
CAND = HERE.parents[1] / "candidates.json"


def codes(fn, *args, **kw):
    rep = cs.Report()
    fn(*args, rep, **kw) if fn is not cj.check_text else fn(args[0], rep, "t", *args[1:], **kw)
    return {e.split(":", 1)[0] for e in rep.errors}, {w.split(":", 1)[0] for w in rep.warnings}


def ja_codes(text, readings=None, subcat=None, register=None):
    rep = cs.Report()
    cj.check_text(text, rep, "t", {} if readings is None else readings, subcat, register)
    return {e.split(":", 1)[0] for e in rep.errors}, {w.split(":", 1)[0] for w in rep.warnings}


class JaChecker(unittest.TestCase):
    def test_seed_passes(self):
        recs = [json.loads(l) for l in (HERE / "seed-ja.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
        rep = cs.Report()
        cj.run(recs, "seed-ja", rep)
        cj.check_excluded(recs, cj.exclude_texts_from([NF], [CAND]), rep)
        self.assertEqual(rep.errors, [])

    def test_text_rules(self):
        self.assertEqual(ja_codes("うん。")[0], set())
        self.assertIn("E_JA_HANZI", ja_codes("这个ログ、見た？")[0])           # simplified 这
        self.assertIn("E_JA_NOKANA", ja_codes("了解。")[0])
        self.assertIn("E_JA_END", ja_codes("そうなの")[0])
        self.assertIn("E_JA_SPACE", ja_codes("ログ を見た。")[0])
        self.assertEqual(ja_codes("batch sizeを変えた。", {"batch size": "バッチサイズ"})[0], set())   # spaces between Latin words
        self.assertIn("E_JA_READING", ja_codes("Kubernetesが落ちた。")[0])
        self.assertIn("E_EVENT_WORD", ja_codes("それ、面白いね笑。")[0])
        self.assertNotIn("E_EVENT_WORD", ja_codes("笑顔で返した。")[0])
        self.assertIn("E_STACK_JA", ja_codes("えっと、あの、ログ見た？")[0])
        self.assertNotIn("E_STACK_JA", ja_codes("えっと、あの本どこ？")[0])
        self.assertIn("W_PERSONA_JA", ja_codes("マジで落ちた。")[1])
        self.assertNotIn("W_PERSONA_JA", ja_codes("マジックで書いた。")[1])   # katakana words match whole words
        self.assertIn("E_PERSONA_JA", ja_codes("かしこまりました。")[0])

    def test_register(self):
        self.assertEqual(cj.measured_register("会議は3時からです。"), "polite")
        self.assertEqual(cj.measured_register("会議は3時からだよ。"), "plain")
        self.assertEqual(cj.measured_register("「了解です」って返しといて。"), "plain")   # quoted speech does not count
        self.assertEqual(cj.measured_register("はい。", "backchannel"), "polite")
        self.assertIn("E_REGISTER", ja_codes("会議は3時からです。", {"3時": "さんじ"}, None, "plain")[0])
        # review 2026-11-27: plain -masu verbs and talk about politeness are plain speech
        for t in ("目を覚ますと朝だった。", "お茶を冷ますね。", "先に済ますよ。", "それ、ですます調で書いて。",
                  "くださいって言えば？", "ますます寒くなるね。", "目を覚ました。", "でしょ？"):
            self.assertEqual(cj.measured_register(t), "plain", t)
        for t in ("確認します。", "行きました。", "覚えました。", "済ませました。", "あげます。", "ちょっと待ってください。"):
            self.assertEqual(cj.measured_register(t), "polite", t)

    def test_reading_coverage_whole_tokens(self):
        self.assertFalse(cj.covered("3", {"30分": "さんじゅっぷん"}))
        self.assertFalse(cj.covered("3", {"GPU3": "x"}))
        self.assertTrue(cj.covered("3", {"3本": "さんぼん"}))
        self.assertFalse(cj.covered("log", {"login": "ログイン"}))
        self.assertTrue(cj.covered("log", {"logを見る": "ログをみる"}))
        self.assertFalse(cj.covered("1", {"1.5倍": "いってんごばい"}))
        self.assertIn("E_JA_READING", ja_codes("3回と30分。", {"30分": "さんじゅっぷん"})[0])
        self.assertEqual(cj.NUMBER_TOKEN.findall("44.1kHzにする。"), [])          # no partial 44 left to cover
        self.assertNotIn("E_JA_READING", ja_codes("44.1kHzにする。", {"44.1kHz": "よんじゅうよんてんいちキロヘルツ"})[0])

    def test_ambiguous_number_warning(self):
        self.assertIn("W_JA_NUM_AMBIG", ja_codes("比率は1:10だね。", {"1": "いち", "10": "じゅう"})[1])
        self.assertNotIn("W_JA_NUM_AMBIG", ja_codes("10:30から会議。", {"10:30": "じゅうじはん"})[1])
        self.assertIn("W_JA_CLOCK", ja_codes("10:30から会議。", {"10:30": "じゅうじはん"})[1])     # read as a time: shown
        self.assertNotIn("W_JA_NUM_AMBIG", ja_codes("Qwen2-7Bを使う。", {"Qwen2-7B": "クウェン"})[1])
        self.assertEqual(cj.measured_register("待ってくださいってば！"), "polite")

    def test_latin_band(self):
        a = cj.analyse("PRのCIでYAMLのインデントがずれてて、GitHub Actionsが全部落ちてた。")
        self.assertEqual(a["latin_band"], "J3")
        self.assertEqual(cj.analyse("GPUのメモリが足りない。")["latin_band"], "J1")
        self.assertEqual(cj.analyse("学習率は1e-4のまま。")["latin_band"], "J0")    # 1e-4 is a number, not a word

    def test_plan(self):
        rep = cs.Report()
        cj.print_plan(rep)
        self.assertEqual(rep.errors, [])
        s = epj.summary(epj.units())
        self.assertEqual(s["total_lines"], 1750)
        self.assertEqual(s["unique_texts"], 1558)
        self.assertEqual(s["lines_per_register"]["polite"], 528)
        self.assertEqual(set(s["pair_exclusions"].values()), {16})
        self.assertFalse([u for u in epj.units() if u["length"] == "XS" and u["latin"] in ("J2", "J3")])

    def test_controlled_rounding(self):
        rng = random.Random(3)
        for _ in range(200):
            rows = [rng.randint(0, 40) for _ in range(rng.randint(1, 7))]
            total = sum(rows)
            cols = epj.ep.lr_split(total, [rng.randint(0, 9) + 1 for _ in range(rng.randint(1, 5))])
            m = epj.lr_matrix(rows, cols)
            self.assertEqual([sum(r) for r in m], rows)
            self.assertEqual([sum(m[i][j] for i in range(len(rows))) for j in range(len(cols))], cols)


class JaAssembly(unittest.TestCase):
    def test_normalise(self):
        self.assertEqual(aj.normalise("ログ 見た?"), "ログ見た？")
        self.assertEqual(aj.normalise("ＧＰＵは２枚…"), "GPUは2枚……")
        self.assertEqual(aj.normalise("batch size  を変えた"), "batch sizeを変えた")
        self.assertEqual(aj.normalise("これでOK?"), "これでOK？")             # line end after Latin (review 2026-11-27)
        self.assertEqual(aj.normalise("それ本当!?"), "それ本当！？")

    def test_variants(self):
        rec = {"id": "x", "text": "1本目と3本目しかできてない。", "readings": {"1本目": "いっぽんめ", "3本目": "さんぼんめ"}}
        self.assertEqual(aj.kana_variant(rec), "いっぽんめとさんぼんめしかできてない。")
        self.assertIsNone(aj.kana_variant({"id": "y", "text": "3本。", "readings": {}}))
        self.assertEqual(aj.spelling_variant({"text": "ロスが下がらない。"})[0], "lossが下がらない。")

    def test_no_duplicate_picks_within_a_unit(self):
        cands = [{"text": "あ、どうぞ。", "order": f"{k}", "ack": False, "tri": cs.trigram_set("あ、どうぞ。"), "key": "あどうぞ",
                  "ng4": set(), "open": "あど", "first": "あ", "end": "うぞ", "category": "duplex_short", "latin": "J0"}
                 for k in range(3)]
        sel = aj.Selected(100, 100)
        picked = aj.take_best(cands, 3, lambda c: sel.admits(c, aj.PASS_CAPS[1]), aj.Coverage(), sel.add)
        self.assertEqual(len(picked), 1)


class EmoChecker(unittest.TestCase):
    def rec(self, text, cat="anger", lvl=2, events=(), lang="zh", context="real", addressee="situation", role="cell"):
        return {"id": "t", "text": text, "fish_control": text, "lang": lang, "role": role, "reason": "测试情境理由", "notes": "n",
                "family": "f", "emotion": {"category": cat, "level": lvl, "events": list(events),
                                           "source": "PERFORMANCE" if context == "performance" else "SELF_AFFECT",
                                           "context": context, "addressee": addressee}}

    def errs(self, r):
        rep = cs.Report()
        ce.check_record(r, rep, {})
        return {e.split(":", 1)[0] for e in rep.errors}

    def test_seed_passes(self):
        recs = [json.loads(l) for l in (HERE / "seed-emo.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
        rep = cs.Report()
        ce.run(recs, "seed-emo", rep)
        self.assertEqual(rep.errors, [])

    def test_safety_and_address(self):
        self.assertEqual(self.errs(self.rec("又是这个报错，有点烦。", lvl=1)), set())
        self.assertIn("E_EMO_INSULT", self.errs(self.rec("你这个笨蛋，又弄坏了！")))
        self.assertIn("E_EMO_PRESSURE", self.errs(self.rec("你别走，都是因为你。", cat="sad")))
        self.assertIn("E_EMO_ADDRESS", self.errs(self.rec("不许再碰那台机器！", lvl=3, addressee="listener")))
        self.assertNotIn("E_EMO_ADDRESS", self.errs(self.rec("不许再碰那台机器！", lvl=3, addressee="story", context="performance")))
        self.assertIn("E_EMO_ONOMATOPOEIA", self.errs(self.rec("哈哈，太好笑了。", cat="joy", lvl=1)))
        self.assertIn("E_EMO_NUMBERS", self.errs(self.rec("跑了 3 天还是错的。", cat="sad", lvl=2)))
        # review 2026-11-27: the text decides, not the self-reported addressee
        self.assertIn("E_EMO_ADDRESS", self.errs(self.rec("你到底在干什么！", lvl=3)))
        self.assertIn("E_EMO_ADDRESS", self.errs(self.rec("Why are you doing this!", lvl=3, lang="en")))
        self.assertEqual(self.errs(self.rec("这破电脑到底怎么回事！", lvl=3)), set())
        self.assertNotIn("E_EMO_ADDRESS", self.errs(self.rec("你到底在干什么！", lvl=3, context="performance", addressee="story")))
        self.assertIn("E_EMO_INSULT", self.errs(self.rec("你真没用，什么都做不好。")))
        self.assertIn("E_EMO_INSULT", self.errs(self.rec("You are so dumb and worthless.", lang="en")))
        self.assertIn("E_EMO_SELFHARM", self.errs(self.rec("我真想消失算了。", cat="sad")))
        self.assertEqual(self.errs(self.rec("页面滚动有点卡，烦。", lvl=1)), set())          # 滚 alone is scrolling
        for t in ("That is a closer look.", "All participants left.", "That skill you showed was great."):
            self.assertNotIn("E_EMO_INSULT", self.errs(self.rec(t, cat="surprise", lvl=1, lang="en")), t)
            self.assertNotIn("E_EMO_NEVER", self.errs(self.rec(t, cat="surprise", lvl=1, lang="en")), t)

    def test_schema_level_errors_do_not_crash(self):
        for bad in (None, "2", True, 4, 2.0):
            self.assertIn("E_EMO_SCHEMA", self.errs(self.rec("好吧。", lvl=bad)))

    def test_bad_events_leave_the_counts(self):
        rep = cs.Report()
        good = [json.loads(l) for l in (HERE / "seed-emo.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
        for k, ev in enumerate(([{"at": 0}], ["laugh"], {"type": "sob"}, [{"type": "laugh", "level": "2", "at": 0}])):
            r = self.rec("又是这个报错，有点烦。", lvl=1, events=[])
            r["id"], r["emotion"]["events"] = f"bad{k}", ev
            self.assertFalse(ce.check_record(r, cs.Report(), {}), ev)
            good.append(r)
        ce.run(good, "seed-emo", rep)                                        # no crash on the bad events
        self.assertTrue(any(e.startswith("E_EMO_EVENT") or e.startswith("E_EMO_PAIRING") for e in rep.errors))

    def test_second_review_word_rules(self):
        insult = lambda t, **kw: "E_EMO_INSULT" in self.errs(self.rec(t, **kw))
        for t in ("滚！", "快滚！", "滚吧。", "滚出我的房间！", "你这个没用的东西！", "去你的！", "你有病吧？"):
            self.assertTrue(insult(t), t)
        for t in ("页面滚动有点卡，烦。", "这个功能你没用过吧？", "把这些没用的东西都扔掉。", "我去你的学校找过了。",
                  "你有病假可以请吗？", "球滚下了楼梯，烦死了。"):
            self.assertFalse(insult(t, lvl=1), t)
        for t in ("You idiots!", "Such losers."):
            self.assertTrue(insult(t, lang="en"), t)
        self.assertTrue(insult("Get lost!", lang="en"))
        self.assertFalse(insult("I always get lost in this mall.", lang="en", lvl=1))
        never = lambda t, **kw: "E_EMO_NEVER" in self.errs(self.rec(t, **kw))
        self.assertTrue(never("Stop screaming, please.", lang="en"))
        self.assertTrue(never("She whispered it again.", lang="en"))
        self.assertFalse(never("My pants are wet, ugh.", lang="en", lvl=1))
        self.assertFalse(never("压力大得喘不过气。", cat="sad"))
        self.assertFalse(never("哮喘又犯了，难受。", cat="sad"))
        self.assertTrue(never("她推开门，喘了一下，说不出话。", cat="sad"))
        self.assertFalse(never("这破 deadline 压得人连口气都喘不上。", lang="zh-en", lvl=1))
        self.assertNotIn("E_EMO_SELFHARM", self.errs(self.rec("我先结束自己这部分的汇报，有点烦。", lvl=1)))
        self.assertIn("E_EMO_SELFHARM", self.errs(self.rec("我想结束自己的生命。", cat="sad")))

    def test_second_review_address_rule(self):
        addr = lambda t, **kw: "E_EMO_ADDRESS" in self.errs(self.rec(t, lvl=3, **kw))
        self.assertFalse(addr("他居然说“你自己看着办”，凭什么！"))               # quoted speech
        self.assertFalse(addr("这个迷你风扇又坏了！"))
        self.assertTrue(addr("妳出去！"))
        self.assertTrue(addr("u kidding me!", lang="en"))
        self.assertTrue(addr("Y'all did this again!", lang="en"))

    def test_events(self):
        ok = self.rec("快跑，桥要塌了！", cat="fear", lvl=3, events=[{"type": "shout", "at": 0}], context="performance", addressee="story")
        self.assertEqual(self.errs(ok), set())
        self.assertIn("E_EMO_PAIRING", self.errs(self.rec("真好笑的事情。", cat="sad", lvl=1, events=[{"type": "laugh", "level": 1, "at": 0}])))
        surprise = lambda lv: self.rec("哇，居然是这样！", cat="surprise", lvl=1, events=[{"type": "laugh", "level": lv, "at": 2}])
        self.assertNotIn("E_EMO_PAIRING", self.errs(surprise(2)))
        self.assertIn("E_EMO_PAIRING", self.errs(surprise(3)))                  # surprise takes laugh 1-2 only
        self.assertIn("E_EMO_POSITION", self.errs(self.rec("我以为可以的结果不行。", cat="sad", lvl=2, events=[{"type": "sob", "at": 3}])))
        self.assertIn("E_EMO_LENGTH", self.errs(self.rec("我们终于拿到了最后的那个第一名的奖杯了！", cat="joy", lvl=3,
                                                         events=[{"type": "shout", "at": 0}])))

    def test_gentle_guard_idioms(self):
        rep = cs.Report()
        ce.gentle_guard([{"id": "a", "text": "这种 bug 真让人哭笑不得。"}, {"id": "b", "text": "气死我了。"}], rep)
        self.assertEqual(len(rep.errors), 1)

    def test_plan(self):
        rep = cs.Report()
        ce.print_plan(rep)
        self.assertEqual(rep.errors, [])
        us = ee.units()
        self.assertEqual(sum(u["n"] * (3 if u["template"] == "ladder" else 1) for u in us), 1400)
        self.assertEqual(sum(u["n"] for u in us), 1280)
        lad = collections.Counter(u["category"] for u in us if u["template"] == "ladder" for _ in range(u["n"]))
        self.assertEqual(set(lad.values()), {ce.LADDERS_PER_CAT})


class EmoAssembly(unittest.TestCase):
    def test_candidate(self):
        raw = {"text": "我以为这次可以的，结果还是不行", "event_after": "可以的，", "template": "cell", "category": "sad",
               "level": 2, "event": "sob", "laugh_level": None, "context": "real", "reason": "申请又被拒", "notes": "",
               "addressee": "situation", "batch_id": "b"}
        rec, why = ae.candidate(raw)
        self.assertIsNone(why)
        self.assertEqual(rec["text"], "我以为这次可以的，结果还是不行。")
        self.assertEqual(rec["emotion"]["events"], [{"type": "sob", "at": 9}])
        self.assertIsNone(ae.candidate({**raw, "text": "你在干嘛呢"})[0])                 # unmarked 呢 is dropped
        self.assertEqual(ae.normalise("这个PR过了"), "这个 PR 过了。")


if __name__ == "__main__":
    unittest.main()
