"""Unit tests for the SFT-2 corpus addendum tools (stdlib only, synthetic texts and repo files, no network).
Run: python -I -B -m unittest test_sft2_add (from this dir)."""
import collections
import json
import math
import sys
import tempfile
import unittest
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import assemble_sft2 as asm  # noqa: E402
import check_seed as cs  # noqa: E402
import check_seed_sft2 as cks  # noqa: E402
import expand_sft2 as es  # noqa: E402

NF = HERE.parents[1] / "corpus" / "natural-flow.zh-CN.jsonl"
REGRESS = HERE.parents[1] / "distill" / "run" / "sft2_regress.json"
LOCK = HERE.parents[1] / "voice_profile.lock"


def rec(text, cls="spoken", sub=None, focus=None, anchor="study_daily"):
    r = {"id": "t1", "text": text, "anchor": anchor, "coords": [float(x) for x in cs.ANCHORS[anchor]], "pair_group": None,
         "category": cks.CLASS_CATEGORY.get(cls, "duplex_short"), "fish_control": text, "notes": "n", "family": "f",
         "sft2_class": cls, "focus": focus}
    if sub:
        r["subcat"] = sub
        if sub in cs.ACK_SUBCATS:
            r["coords"] = [max(lo, min(hi, x)) for x, (lo, hi) in zip(r["coords"], cs.ACK_LIMITS)]
    return r


def codes(r, grams=None):
    rep = cs.Report()
    old = cs.CONTROL_MODE
    cs.CONTROL_MODE = "none"
    try:
        cs.check_record(r, rep, {}, extra_subcats=cks.NEW_SUBCATS, extra_end=(cks.DASH_END,))
        cks.check_add_record(r, rep, {}, grams)
    finally:
        cs.CONTROL_MODE = old
    return {e.split(":", 1)[0] for e in rep.errors}, {w.split(":", 1)[0] for w in rep.warnings}


def errs(text, **kw):
    return codes(rec(text, **kw))[0]


class Plan(unittest.TestCase):
    def test_totals(self):
        us = cks.plan_units()
        self.assertEqual(sum(u["n"] for u in us), 1000)
        per = collections.Counter()
        for u in us:
            per[u["class"]] += u["n"]
            per[u["anchor"]] += u["n"]
        self.assertEqual((per["spoken"], per["misread"], per["en_multi"]), (600, 200, 200))
        self.assertEqual((per["study_daily"], per["curious_light"]), (612, 388))
        self.assertTrue(all(u["n"] > 0 and u["anchor"] in cks.ANCHORS for u in us))
        for sub in cks.SPOKEN_SUBCATS:      # every spoken subcat at both style levels
            self.assertEqual({u["anchor"] for u in us if u["subcat"] == sub}, set(cks.ANCHORS), sub)
        self.assertEqual(es.units(), us)
        self.assertEqual(es.plan_sha256(us), es.plan_sha256(cks.plan_units()))

    def test_batches_and_fill(self):
        us = es.units()
        bs = es.batches(us)
        self.assertTrue(all(b["n_request"] <= es.MAX_BATCH for b in bs))
        for ui, u in enumerate(us):
            self.assertGreaterEqual(sum(b["n_request"] for b in bs if b["unit"] == ui), u["n"] * es.overgen(u) - 1e-9)
        key = list(cks.unit_key(us[0]["class"], us[0]["subcat"], us[0]["focus"], us[0]["anchor"]))
        fb = es.fill_batches(us, [{"unit": 0, "need": 2, "key": key}], "t")
        self.assertTrue(fb and all(b["batch_id"].startswith("ft-000-") for b in fb))
        with self.assertRaises(SystemExit):
            es.fill_batches(us, [{"unit": 0, "need": 2, "key": key[:-1] + ["curious_light" if key[-1] != "curious_light" else "study_daily"]}], "t")

    def test_prompts_never_name_probe_texts(self):
        """The regression sentences stay out of the prompts: none of 4+ characters appears, and no example line is a
        near duplicate of one. (A bare 嗯…… is also the written form the filler prompt asks for, so it is not a
        sentence here.)"""
        import random
        probes = [t for t, _ in cks.load_exclusion_texts(REGRESS)]
        idx = cks.SimIndex()
        for t in probes:
            idx.add(t)
        us = es.units()
        pool = collections.defaultdict(list)
        for line in es.SEED_FILE.read_text(encoding="utf-8").splitlines():
            r = json.loads(line)
            pool[(r["sft2_class"], r.get("subcat"), r.get("focus"))].append(r)
        rng = random.Random(1)
        for b in es.batches(us):
            p = es.build_prompt(b, rng, pool, {}, {})
            for t in probes:
                if len(cks.text_key(t)) >= 4:
                    self.assertNotIn(t, p, b["batch_id"])
            for line in p.splitlines():
                if line.startswith("- ") and not line.startswith("- 只写") and len(cks.text_key(line)) >= 4:
                    self.assertFalse(idx.matches(line[2:], 0.5), (b["batch_id"], line))


class Hooks(unittest.TestCase):
    def test_defaults_keep_corpus_v1_rules(self):
        r = rec("等我先把这行——", sub="stop")
        rep = cs.Report()
        old = cs.CONTROL_MODE
        cs.CONTROL_MODE = "none"
        try:
            cs.check_record(r, rep, {})
            rep2 = cs.Report()
            cs.check_record(dict(r, subcat="startle", text="啊！吓我一跳。", fish_control="啊！吓我一跳。"), rep2, {})
        finally:
            cs.CONTROL_MODE = old
        self.assertIn("W_END_PUNCT", {w.split(":", 1)[0] for w in rep.warnings})
        self.assertIn("E_SUBCAT", {e.split(":", 1)[0] for e in rep2.errors})
        self.assertNotIn("startle", rep2.errors[0])            # the message still lists only the corpus v1 subcats
        e, w = codes(r)
        self.assertNotIn("W_END_PUNCT", w)
        self.assertNotIn("E_SUBCAT", e)


class AddRules(unittest.TestCase):
    def test_backchannel_is_one_to_five_characters(self):
        self.assertEqual(errs("可不是。", sub="backchannel"), set())
        self.assertIn("E_SHORT", errs("可不是这样呢。", sub="backchannel"))
        self.assertIn("E_SHORT", errs("OK 了。", sub="backchannel"))

    def test_think_opener(self):
        self.assertEqual(errs("那啥……", sub="think_opener"), set())
        self.assertEqual(errs("我理一理——", sub="think_opener"), set())
        self.assertIn("E_THINK", errs("我先保存。", sub="think_opener"))
        self.assertIn("E_THINK", errs("呃。", sub="think_opener"))
        self.assertIn("E_ADD_LENGTH", errs("让我好好琢磨琢磨……", sub="think_opener"))

    def test_questions(self):
        q = lambda t, f: errs(t, sub="question", focus=f)
        self.assertEqual(q("那就明天上午交？", "intonation"), set())
        self.assertEqual(q("所以问题出在数据上，不在模型？", "intonation"), set())
        self.assertIn("E_QUESTION", q("那就明天上午交。", "intonation"))
        self.assertIn("E_QUESTION_FORM", q("那就明天交吗？", "intonation"))
        self.assertIn("E_QUESTION_FORM", q("你把充电线放哪儿了？", "intonation"))
        self.assertEqual(q("这版快一点，是吧？", "tag"), set())
        self.assertIn("E_QUESTION_FORM", q("这版快一点？", "tag"))
        self.assertEqual(cks.question_form("你吃了吗？"), "other")
        self.assertEqual(cks.question_form("你也觉得太长了吧？"), "tag")
        self.assertEqual(cks.question_form("我写了几行，你先看？"), "intonation")   # question words count in the last clause only
        self.assertIsNone(cks.question_form("你先看。"))

    def test_erhua(self):
        self.assertEqual(errs("我出去一会儿。", sub="erhua", focus="儿化"), set())
        self.assertEqual(errs("得花点儿时间重新排。", sub="erhua", focus="儿化"), set())   # 点儿 + 时间, not 儿时
        self.assertIn("E_ERHUA", errs("我女儿来了。", sub="erhua", focus="儿化"))
        self.assertIn("E_ERHUA", errs("儿童节放假。", sub="erhua", focus="儿化"))
        self.assertIn("E_ERHUA", errs("我出去一会儿。", sub="erhua", focus="没事儿"))
        self.assertEqual(cks.erhua_words("没事儿，你坐这儿。"), ["事儿", "这儿"])

    def test_subcat_forms(self):
        self.assertEqual(errs("啊！吓我一跳。", sub="startle"), set())
        self.assertIn("E_STARTLE", errs("你起身轻点，吓我一跳。", sub="startle"))    # review r2: an interjection first
        self.assertIn("E_STARTLE", errs("门怎么自己开了？", sub="startle"))
        self.assertEqual(errs("不对，我是说——", sub="stop"), set())
        self.assertIn("E_STOP", errs("先撤回，我看看。", sub="stop"))
        self.assertEqual(errs("刚才说到哪儿了……哦，说到缓存。", sub="resume"), set())
        self.assertIn("E_RESUME", errs("这本书第五章我跳过没读。", sub="resume"))
        self.assertIn("E_RESUME", errs("这一页讲完我们歇十分钟。", sub="resume"))
        self.assertEqual(errs("行，八点前发你。", sub="confirm"), set())
        self.assertIn("E_CONFIRM", errs("六点前我把文件发过去。", sub="confirm"))

    def test_fillers(self):
        f = lambda t, x: errs(t, sub="filler", focus=x)
        self.assertEqual(f("嗯——这一步我得再确认一下。", "嗯"), set())
        self.assertIn("E_FILLER", f("嗯，这一步我得再确认一下。", "嗯"))     # not drawn out
        self.assertEqual(f("那个，就是说，先别急着重启。", "那个就是说"), set())
        self.assertEqual(f("行吧行吧，今天先到这儿。", "行吧行吧"), set())
        self.assertIn("E_DASH_END", f("嗯哼，那我先——", "嗯哼"))            # a cut-off line is a stop, not a filler

    def test_hygiene(self):
        self.assertIn("E_NONSPEECH", errs("嘶，有点难办。", sub="filler", focus="思考起头"))
        self.assertNotIn("E_NONSPEECH", errs("嗓子都嘶哑了，这个嘛，先喝水。", sub="filler", focus="思考起头"))
        self.assertIn("E_BRACKET", errs("（笑）这个嘛，算了。", sub="filler", focus="思考起头"))
        self.assertIn("E_EVENT_WORD", errs("哈哈，这个嘛，跑通了。", sub="filler", focus="思考起头"))
        self.assertIn("E_EVENT_WORD", errs("唉，又下雨了，没事儿。", sub="erhua", focus="没事儿"))

    def test_misread_focus_and_readings(self):
        m = lambda t, f: errs(t, cls="misread", focus=f)
        self.assertEqual(m("新加的三个 tests 都通过了。", "tests"), set())
        self.assertIn("E_FOCUS", m("新加的三个 test 都通过了。", "tests"))
        self.assertEqual(m("这图画得跟地图似的。", "似的"), set())
        self.assertIn("E_FOCUS", m("两个相似的结果放一起看。", "似的"))
        self.assertEqual(m("README 里少写了一步。", "README"), set())
        self.assertIn("E_RESPELLED", m("Readme 里少写了一步，README 也没更新。", "README"))
        self.assertIn("E_RESPELLED", m("Read me 那页少了一步，README 也没更新。", "README"))
        self.assertEqual(m("改一下 config.json 就行，JSON 本身没错。", "readings_other"), set())
        self.assertEqual(cks.respelled("I have a lot to do. Can it wait?"), [])    # English lines keep "to do"

    def test_english(self):
        e = lambda t, f: errs(t, cls="en_multi", focus=f)
        self.assertEqual(e("That run looks clean. Want me to start the next one?", "SQ"), set())
        self.assertIn("E_EN_MULTI", e("That run looks clean.", "SQ"))
        self.assertIn("E_EN_SHAPE", e("Did it pass? Good.", "SQ"))
        self.assertEqual(cks.en_shape("Did it pass? Good."), "QS")
        self.assertEqual(cks.en_shape("It works. The numbers match. Ship it."), "S3")
        self.assertEqual(cks.en_shape("It is 3.5 times faster. Nice."), "SS")    # a decimal point is no boundary
        self.assertIn("E_EN_ABBREV", e("Check the e.g. part. Then stop.", "SS"))

    def test_class_anchor_and_master_leak(self):
        self.assertIn("E_ADD_CLASS", errs("tests 都过了。", cls="misread", focus="tests") | errs("x", cls="nope"))
        self.assertIn("E_ADD_ANCHOR", errs("行，八点前发你。", sub="confirm", anchor="late_night_low"))
        _, grams = cks.master_grams_from_lock(LOCK)
        self.assertIn("E_MASTER_LEAK", codes(rec("嗯——我就停不下来了，再看一章。", sub="filler", focus="嗯"), grams)[0])
        self.assertEqual(codes(rec("嗯——我再看一章就睡。", sub="filler", focus="嗯"), grams)[0], set())



class ReviewR2Rules(unittest.TestCase):
    """The rules added after the non-author review of 9ca64c94 (items 1-9)."""

    def test_startle(self):
        self.assertIn("E_STARTLE", errs("哦，原来你没走。", sub="startle"))              # a realisation
        self.assertIn("E_STARTLE", errs("吓我一跳，你几时进来的？", sub="startle"))      # no interjection first
        self.assertIn("E_STARTLE_Q", errs("哎哟，这只猫怎么跳上桌了。", sub="startle"))
        self.assertIn("E_STARTLE_Q", errs("哎，你关门能不能轻点。", sub="startle"))
        self.assertEqual(errs("哎哟，这只猫怎么跳上桌了？", sub="startle"), set())
        self.assertEqual(errs("哎哟，这水壶声越来越大了。", sub="startle"), set())
        self.assertEqual(asm.normalise("哎哟，这只猫怎么跳上桌了。", "startle"), ("哎哟，这只猫怎么跳上桌了？", None))
        self.assertEqual(asm.startle_mark("这只猫怎么跳上桌了。", "stop"), "这只猫怎么跳上桌了。")

    def test_resume_opens_the_line(self):
        r = lambda t: errs(t, sub="resume")
        for t in ("刚才那段先跳过，杯子递我一下。", "继续啊，窗户关了两个小时。", "行，那你先说，我接着讲昨天那个。",
                  "楼下那车开走了，我接着说这页的时间轴。", "打断就打断吧，队列那边还排着。", "那事算完了吧，我去倒水。",
                  "还是说回那张表，第三列空了。"):
            self.assertIn("E_RESUME", r(t), t)
        for t in ("先让我把这段讲完，表头还没对齐。", "那我往下讲，第二组样本还没清洗。", "话说一半，我补一句：标签有两类混了。",
                  "我讲完这点就行，脚本的路径写死了。"):
            self.assertEqual(r(t), set(), t)
        for t in ("顺着刚才那条，日志里报的其实是权限问题。", "接着买书的事，那套书我下单了。", "好，你说完了，我接着讲刚才那个。",
                  "你刚打断的那段我还没讲完，图例要挪到右上角。", "说回预算，显卡的钱下周才批。"):
            self.assertEqual(r(t), set(), t)

    def test_confirm_stop_and_think(self):
        self.assertIn("E_CONFIRM", errs("好像不太对，我再看看。", sub="confirm"))       # 好像 is no 好，
        self.assertIn("E_CONFIRM", errs("行，八点前发你？", sub="confirm"))
        self.assertEqual(errs("那就按你列的单子来。", sub="confirm"), set())
        self.assertIn("E_STOP", errs("别说，还真行。", sub="stop"))
        self.assertIn("E_STOP", errs("别看它小，跑得挺快。", sub="stop"))
        self.assertEqual(errs("别动，那根线是电源。", sub="stop"), set())
        self.assertIn("E_THINK", errs("这个数……", sub="think_opener"))
        self.assertIn("E_THINK", errs("这个细节……", sub="think_opener"))
        self.assertEqual(errs("我瞧一眼——", sub="think_opener"), set())
        self.assertEqual(errs("嗯，缓缓……", sub="think_opener"), set())

    def test_shide_events_and_abbreviations(self):
        self.assertIn("E_FOCUS", errs("GPU 队列排到明天早上似的，前面卡了四十个任务。", cls="misread", focus="似的"))
        self.assertEqual(errs("这台旧电脑快得跟新的似的。", cls="misread", focus="似的"), set())
        self.assertIn("E_EVENT_WORD", errs("哈，这个嘛，你也这么想？", sub="filler", focus="思考起头"))
        self.assertIn("E_EVENT_WORD", errs("嘿，这个嘛，慢点说。", sub="filler", focus="思考起头"))
        e = lambda t, f: errs(t, cls="en_multi", focus=f)
        for t in ("Ha ha, that worked. Nice.", "Phew, it passed. Good.", "Ugh, the build broke. Again."):
            self.assertIn("E_EVENT_WORD", e(t, "SS"), t)
        self.assertNotIn("E_EVENT_WORD", e("Even though it passed, check it. Then merge.", "SS"))
        self.assertIn("E_EN_ABBREV", e("See Fig. 3 for the curve. It looks flat.", "SS"))
        self.assertIn("E_EN_ABBREV", e("No. 4 is the best run. Keep it.", "SS"))
        self.assertNotIn("E_EN_ABBREV", e("No. That run is wrong. Try again.", "S3"))

    def test_eval_clause_and_short_edit(self):
        # synthetic texts and labels (R09 is public): evaluation texts never go into the repository
        ev = cks.EvalTexts([("灯还没修好呢。", "fixture.jsonl:X01:test"), ("窗台很凉。", "fixture.jsonl:X02:dev"),
                            ("行吧行吧，听你的，那就先这样？", "sft2_regress.json:R09-question"), ("锅烧干了。", "probes.json:p1"),
                            ("这句是训练集里的话。", "fixture.jsonl:X03:train")])
        self.assertTrue(ev.contained("灯还没修好呢，我明天再找人。"))
        self.assertTrue(ev.contained("那就先这样吧，明天再说。"))
        self.assertFalse(ev.contained("行吧行吧，今天先到这儿。"))         # 4 characters: the filler this batch teaches
        self.assertFalse(ev.contained("这句是训练集里的话，我改一下。"))   # train rows are no evaluation texts
        self.assertTrue(ev.edited("窗台很冷。"))
        self.assertTrue(ev.edited("锅烧糊了？"))                          # a source without splits is all evaluation
        self.assertFalse(ev.edited("窗台很凉吧？"))                      # key of 5: not a short text
        self.assertFalse(cks.one_edit("对", "行"))                       # single characters compare by equality
        self.assertTrue(cks.is_eval_label("corpus-v1.1.jsonl:S1:test") and cks.is_eval_label("natural-flow.zh-CN.jsonl:a01"))
        self.assertFalse(cks.is_eval_label("corpus-v1.1.jsonl:S1:train"))
        self.assertEqual(cks.clause_keys("Looks fine to me. Run it once more?"), {"looksfinetome", "runitoncemore"})
        self.assertEqual(cks.clause_keys("Hang on, I'm still reading."), {"imstillreading"})

    def test_hardcoded_texts(self):
        idx = cks.hardcoded_index()
        self.assertTrue(cks.hardcoded_hits(idx, "那啥……"))                # the think-opener prompt's example
        self.assertTrue(cks.hardcoded_hits(idx, "我瞅瞅——"))
        # built at run time: a literal in this file would itself be a hard-coded text
        self.assertFalse(cks.hardcoded_hits(idx, "那" + "不行。"))         # the test literal 不行。 is no near copy
        self.assertFalse(cks.hardcoded_hits(idx, "这个" + "好。"))


def _pool_entry(text, unit, units, batch="b"):
    u = units[unit]
    raw = {"class": u["class"], "subcat": u["subcat"], "focus": u["focus"], "anchor": u["anchor"], "batch_id": batch}
    rec_ = asm.record(raw, text, u["focus"], "n")
    a = cs.analyse_text(text)
    return {"rec": rec_, "raw": raw, "key": cks.unit_key(u["class"], u["subcat"], u["focus"], u["anchor"]),
            "group": (u["class"], u["subcat"], u["focus"]), "open": "".join(a["units"][:2]), "ng4": asm.ngrams4_outside_focus(text),
            "order": asm.h("cand", text, batch)}


class StubGate:
    def __init__(self, bad=()):
        self.bad = set(bad)

    def reason(self, rec_, raw_text=None):
        return "bad" if rec_["text"] in self.bad else None


class Update(unittest.TestCase):
    def test_revision_keeps_ids_families_and_split_counts(self):
        units = cks.plan_units()
        ub = next(i for i, u in enumerate(units) if u["subcat"] == "backchannel" and u["anchor"] == "study_daily")
        us = next(i for i, u in enumerate(units) if u["subcat"] == "startle" and u["anchor"] == "curious_light")
        prev = []
        for k, (t, split, unit) in enumerate([("可不是。", "test", ub), ("还真是。", "dev", ub), ("这倒新鲜。", "train", ub),
                                             ("哎，这一列怎么全红了。", "train", us)], 1):
            e = _pool_entry(t, unit, units)
            prev.append(dict(e["rec"], id=f"SAS{k:04d}", family=f"SAF{k:04d}", split=split, fill="exact",
                             source={"unit": unit, "batch_id": "b"}))
        pool = [_pool_entry(t, ub, units, "c") for t in ("还真是。", "好说好说。", "说得在理。", "这倒新鲜呀。", "那也成。")]
        recs, dropped, added, changed, short = asm.update(units, prev, pool, StubGate({"可不是。"}), {"SAS0002": "review"})
        self.assertEqual({r["id"] for r, _ in dropped}, {"SAS0001", "SAS0002"})
        self.assertEqual(changed, ["SAS0004"])
        self.assertEqual(next(r for r in recs if r["id"] == "SAS0004")["text"], "哎，这一列怎么全红了？")
        self.assertEqual(sorted(r["split"] for r in added), ["dev", "test"])
        self.assertEqual([r["id"] for r in added], ["SAS0005", "SAS0006"])
        self.assertEqual({r["family"] for r in added}, {"SAF0005", "SAF0006"})
        texts = {r["text"] for r in added}
        self.assertNotIn("还真是。", texts)                  # a dropped line never returns as its own replacement
        self.assertNotIn("这倒新鲜呀。", texts)              # too close to a kept line: it would join that family
        self.assertEqual(short, [])
        self.assertEqual(asm.unit_split_counts(prev), asm.unit_split_counts(recs))
        kept = next(r for r in recs if r["id"] == "SAS0003")
        self.assertEqual((kept["family"], kept["split"]), ("SAF0003", "train"))

class Similarity(unittest.TestCase):
    def test_adaptive_ngrams(self):
        self.assertGreaterEqual(cks.similarity("我在听。", "在听。"), 0.5)
        self.assertGreaterEqual(cks.similarity("嗯嗯好。", "嗯嗯。"), 0.5)
        self.assertEqual(cks.similarity("不行。", "行。"), 0.0)       # one character: equality only
        self.assertEqual(cks.similarity("对对。", "对。"), 0.0)
        self.assertEqual(cks.similarity("嗯——", "嗯……"), 1.0)          # same text_key
        self.assertLess(cks.similarity("没事儿，你先去吃饭吧。", "没事儿。"), 0.5)
        self.assertGreaterEqual(cks.similarity("没事儿吧？", "没事儿。"), 0.5)
        a, b = "这个实验今天晚上应该能跑完结果。", "这个实验今天晚上应该能跑完结果吧。"
        self.assertEqual(cks.similarity(a, b), len(cs.trigram_set(a) & cs.trigram_set(b)) / len(cs.trigram_set(a) | cs.trigram_set(b)))

    def test_index(self):
        idx = cks.SimIndex()
        idx.add("在听。", "adv:b2")
        idx.add("这个实验今天晚上应该能跑完结果。", "x")
        self.assertEqual([h for _, h, _ in idx.matches("在听？", 0.5)], ["key"])
        self.assertEqual([h for _, h, _ in idx.matches("在听。", 0.5)], ["canon"])
        self.assertTrue(idx.matches("我在听。", 0.5))
        self.assertTrue(idx.matches("这个实验今天晚上应该能跑完结果吧。", 0.5))
        self.assertFalse(idx.matches("我在听你说，接着讲吧。", 0.5))


class Loaders(unittest.TestCase):
    def test_regress_adv_and_jsonl(self):
        texts = [t for t, _ in cks.load_exclusion_texts(REGRESS)]
        self.assertIn("嗯……", texts)
        self.assertIn("Read me 写得太简略了，换我第一次看也看不懂。", texts)     # front-end text too
        self.assertIn("没事。", texts)                                          # forced-choice alternative too
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "metrics.json"
            p.write_text(json.dumps([{"item": "t1", "clauses": ["你看你，", "算了。"]}, {"item": "b1", "clauses": ["嗯嗯。"]}],
                                    ensure_ascii=False), encoding="utf-8")
            got = cks.load_exclusion_texts(p)
            self.assertEqual([t for t, _ in got], ["你看你，", "算了。", "你看你，算了。", "嗯嗯。"])
            q = Path(d) / "c.jsonl"
            q.write_text(json.dumps({"id": "S1", "text": "好。", "split": "test", "source": {"unit": 1}}, ensure_ascii=False) + "\n"
                         + json.dumps({"text": "行。", "source": "corpus-v1.1.jsonl:S2:train"}, ensure_ascii=False) + "\n",
                         encoding="utf-8")
            self.assertEqual([l for _, l in cks.load_exclusion_texts(q)], ["c.jsonl:S1:test", "corpus-v1.1.jsonl:S2:train"])

    def test_eval_hashes(self):
        h = cks.load_eval_hashes(HERE / "corpus-v1.eval-text-sha256.json")
        self.assertEqual(len(h["canon"]), 296)
        self.assertEqual(h["textnorm"], set())
        e = cks.load_eval_hashes(HERE / "corpus-emo-v1.eval-text-sha256.json")
        self.assertTrue(e["textnorm"] and not e["canon"])


class Assembly(unittest.TestCase):
    def test_normalise(self):
        self.assertEqual(asm.normalise("那就明天交", "question"), (None, "question_unmarked"))
        self.assertEqual(asm.normalise("那就明天交?", "question"), ("那就明天交？", None))
        self.assertEqual(asm.normalise("不对，我是说——", "stop"), ("不对，我是说——", None))
        self.assertEqual(asm.normalise("这个loss又涨了", "filler"), ("这个 loss 又涨了。", None))
        self.assertEqual(asm.normalise("Did it pass", None), ("Did it pass.", None))
        self.assertEqual(asm.normalise("那缓存呢", "resume"), (None, "ne_unmarked"))

    def test_measured_focus(self):
        raw = lambda cls, sub, focus: {"class": cls, "subcat": sub, "focus": focus}
        self.assertEqual(asm.measured_focus(raw("en_multi", None, "SQ"), "Did it pass? Good."), "QS")
        self.assertEqual(asm.measured_focus(raw("en_multi", None, "SQ"), "It passed."), asm.MISSING)
        self.assertEqual(asm.measured_focus(raw("spoken", "question", "intonation"), "是这样吧？"), "tag")
        self.assertEqual(asm.measured_focus(raw("spoken", "question", "tag"), "你吃了吗？"), asm.MISSING)
        self.assertEqual(asm.measured_focus(raw("spoken", "erhua", "儿化"), "没事儿，我来。"), "没事儿")
        self.assertEqual(asm.measured_focus(raw("spoken", "filler", "唔"), "嗯——先这样。"), "嗯")
        self.assertEqual(asm.measured_focus(raw("misread", None, "merge"), "这块饼干给你。"), "饼干")
        self.assertIsNone(asm.measured_focus(raw("spoken", "startle", None), "啊！"))

    def test_families_splits_and_hashes(self):
        recs = [{"text": t, "sft2_class": "spoken", "subcat": "backchannel", "focus": None, "anchor": "study_daily"}
                for t in ("在听。", "我在听。", "好嘞。")]
        recs += [{"text": "".join(chr(0x4E00 + (i * 131 + j * 7) % 20000) for j in range(12)) + "。", "sft2_class": "misread",
                  "subcat": None, "focus": "饼干", "anchor": "curious_light"} for i in range(200)]
        asm.families(recs)
        self.assertEqual(recs[0]["family"], recs[1]["family"])
        self.assertNotEqual(recs[0]["family"], recs[2]["family"])
        asm.assign_splits(recs)
        fam_split = collections.defaultdict(set)
        for r in recs:
            fam_split[r["family"]].add(r["split"])
        self.assertTrue(all(len(v) == 1 for v in fam_split.values()))
        n = len({r["family"] for r in recs})
        for s in ("dev", "test"):
            k = len({r["family"] for r in recs if r["split"] == s})
            self.assertLessEqual(abs(k - n / asm.DEV_TEST_STEP), 1)
        h = asm.eval_hashes(recs, "0" * 64)
        self.assertEqual(len(h["test"]), len({r["text"] for r in recs if r["split"] == "test"}))
        self.assertEqual(h["test"], sorted(h["test"]))


class SeedFile(unittest.TestCase):
    def test_seed_examples_pass(self):
        recs = [json.loads(l) for l in es.SEED_FILE.read_text(encoding="utf-8").splitlines() if l.strip()]
        rep = cs.Report()
        old = cs.CONTROL_MODE
        cs.CONTROL_MODE = "none"
        try:
            _, grams = cks.master_grams_from_lock(LOCK)
            cks.run(recs, "seed", rep, grams)
            cks.check_excluded(recs, cks.load_exclusion_texts(NF) + cks.load_exclusion_texts(REGRESS), rep,
                               cks.load_eval_hashes(HERE / "corpus-v1.eval-text-sha256.json"))
        finally:
            cs.CONTROL_MODE = old
        self.assertEqual(rep.errors, [])
        self.assertEqual({r["sft2_class"] for r in recs}, set(cks.CLASS_CATEGORY))
        self.assertTrue(math.isclose(len(recs), 73))


if __name__ == "__main__":
    unittest.main()
