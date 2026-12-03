"""Unit tests for assemble_v1 (synthetic texts only). Run: python -I -B -m unittest test_assemble_v1 (from this dir)."""
import collections
import sys
import unittest
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import assemble_v1 as av  # noqa: E402
import check_seed as cs  # noqa: E402


def zh(i, n=12):
    """Synthetic Chinese text with (nearly) no character overlap between different i."""
    return "".join(chr(0x4E00 + (i * 131 + j * 7) % 20000) for j in range(n)) + "。"


def cand(text, ack=False):
    a = cs.analyse_text(text)
    return {"text": text, "ack": ack, "tri": cs.trigram_set(text), "key": av.text_key(text), "ng4": av.ngrams4(text),
            "open": "".join(a["units"][:2]), "first": a["units"][0], "end": "".join(a["units"][-2:])}


class Normalise(unittest.TestCase):
    def test_spacing_and_end_punctuation(self):
        self.assertEqual(av.normalise("这个loss怎么又涨了"), "这个 loss 怎么又涨了。")
        self.assertEqual(av.normalise("跑到第3个epoch了吗"), "跑到第 3 个 epoch 了吗？")
        self.assertEqual(av.normalise("50%的数据先别动，"), "50% 的数据先别动。")
        self.assertEqual(av.normalise("OK, let me check"), "OK, let me check.")
        self.assertEqual(av.normalise("Did the build pass"), "Did the build pass.")
        self.assertEqual(av.normalise("好，你先说。"), "好，你先说。")
        self.assertEqual(av.normalise("嗯……"), "嗯……")
        self.assertEqual(av.normalise("  a   b  "), "a b.")

    def test_question_mark_and_casing(self):
        self.assertEqual(av.normalise("你觉得这样改合适吗。"), "你觉得这样改合适吗？")
        self.assertEqual(av.normalise("docker 镜像在 overleaf 旁边的 gpu 上"), "Docker 镜像在 Overleaf 旁边的 GPU 上。")
        self.assertEqual(av.normalise("Docker 里的 dockerfile 先别动"), "Docker 里的 dockerfile 先别动。")
        self.assertEqual(av.normalise("这个 PR 我看了"), "这个 PR 我看了。")
        self.assertEqual(av.normalise("先改 config.json 和 docker-compose 再说"), "先改 config.json 和 docker-compose 再说。")
        self.assertEqual(av.normalise("记得看 readme."), "记得看 README.")
        self.assertEqual(av.normalise("Should be fine"), "Should be fine.")     # no guessing from English word order
        self.assertEqual(av.normalise("他说“先别动”"), "他说“先别动”。")
        self.assertEqual(av.normalise("他说“先别动。”"), "他说“先别动。”")      # left; the checker drops it
        self.assertEqual(av.normalise("我是说——"), "我是说——")

    def test_ne_takes_the_reviewed_mark_or_is_dropped(self):
        table = {"饭还热着呢": "。", "打断我干嘛呢": "？", "外面好像有人在搬东西，歇一会儿再听呢": "。"}
        self.assertEqual(av.normalise("饭还热着呢", table), "饭还热着呢。")
        self.assertEqual(av.normalise(" 打断我干嘛呢 ", table), "打断我干嘛呢？")
        self.assertEqual(av.normalise("外面好像有人在搬东西，歇一会儿再听呢，", table), "外面好像有人在搬东西，歇一会儿再听呢。")
        self.assertIsNone(av.normalise("那缓存呢", table))
        self.assertIsNone(av.normalise("还早呢"))
        self.assertEqual(av.normalise("那缓存呢？"), "那缓存呢？")                 # already terminated: untouched


class NearBand(unittest.TestCase):
    def test_priority_same_length_nearest_mix_first(self):
        self.assertEqual(av.near_band_alts("L", "M3")[:3], [("L", "M2"), ("L", "M1"), ("M", "M3")])
        self.assertEqual(av.near_band_alts("S", "M1")[:2], [("S", "M0"), ("S", "M2")])
        alts = av.near_band_alts("S", "M4")
        self.assertTrue(alts and all(m == "M4" for _, m in alts))
        self.assertNotIn(("L", "M4"), av.near_band_alts("L", "M3"))


class Coords(unittest.TestCase):
    def test_mid_ack_only_toward_gentle_fits_ack_limits(self):
        c = av.coords_for(cs.MID, "backchannel", "gentle_steady")
        for x, (lo, hi) in zip(c, cs.ACK_LIMITS):
            self.assertTrue(lo <= x <= hi)
        rec = {"id": "m1", "text": "嗯。", "anchor": cs.MID, "toward": "gentle_steady", "coords": c,
               "category": "duplex_short", "subcat": "backchannel", "fish_control": "嗯。", "notes": "t", "family": "F1"}
        rep = cs.Report()
        old = cs.CONTROL_MODE
        cs.CONTROL_MODE = "none"
        try:
            cs.check_record(rec, rep, {})
            bad = dict(rec, id="m2", text="今天先把这一段的实验结果整理完，明天再接着看另外两组。",
                       fish_control="[inhale] 今天先把这一段的实验结果整理完，明天再接着看另外两组。",
                       anchor="tired_flat", coords=list(cs.ANCHORS["tired_flat"]), category="daily_life", subcat=None)
            del bad["toward"]
            rep2 = cs.Report()
            cs.check_record(bad, rep2, {})
        finally:
            cs.CONTROL_MODE = old
        self.assertEqual(rep.errors, [])
        self.assertTrue(any(e.startswith("E_CONTROL_LAYER") for e in rep2.errors))

    def test_mid_is_half_the_anchor(self):
        self.assertEqual(av.coords_for(cs.MID, None, "late_night_low"), [-0.4, 0.3, 0.3, -0.15])


class SelectedCaps(unittest.TestCase):
    def test_ack_repeats_up_to_limit_and_never_mixed_with_non_ack(self):
        s = av.Selected(1000, 1000)
        caps = av.PASS_CAPS[2]
        c = cand("嗯。", ack=True)
        for _ in range(av.REPEAT_OK):
            self.assertTrue(s.admits(c, caps))
            s.add(c)
        self.assertFalse(s.admits(c, caps))
        s2 = av.Selected(1000, 1000)
        s2.add(cand("好的。", ack=False))
        self.assertFalse(s2.admits(cand("好的。", ack=True), caps))
        self.assertFalse(s2.admits(cand("好的？", ack=False), caps))   # same content, other punctuation
        self.assertTrue(s2.admits(cand("好的？", ack=True), caps))     # an ack may differ by punctuation

    def test_near_duplicate_rejected(self):
        s = av.Selected(1000, 1000)
        caps = av.PASS_CAPS[2]
        s.add(cand("这个实验今天晚上应该能跑完结果。"))
        self.assertFalse(s.admits(cand("这个实验今天晚上应该能跑完结果吧。"), caps))
        self.assertTrue(s.admits(cand(zh(7)), caps))


class FamiliesAndSplits(unittest.TestCase):
    def make(self):
        recs, k = [], 0
        for a in cs.ANCHORS:                      # 12 single lines per anchor, holdout-eligible
            for j in range(12):
                k += 1
                recs.append({"id": f"S{k:05d}", "text": zh(k), "anchor": a, "category": "daily_life", "pair_group": None})
        for g in range(60):                       # 60 pair groups
            k += 1
            t = zh(k, 30)
            for a in ("study_daily", "late_night_low", "curious_light", "tired_flat"):
                recs.append({"id": f"P{g:03d}-{a}", "text": t, "anchor": a, "category": "code_mix_work",
                             "pair_group": f"P{g:03d}"})
        for j in range(400):                      # plain train material
            k += 1
            recs.append({"id": f"S{k:05d}", "text": zh(k, 25), "anchor": "study_daily", "category": "explain_breath",
                         "pair_group": None})
        return recs

    def test_family_merge_threshold(self):
        recs = [{"text": "这个实验今天晚上应该能跑完结果。"}, {"text": "这个实验今天晚上应该能跑完结果吧。"}, {"text": zh(3)}]
        av.families(recs)
        self.assertEqual(recs[0]["family"], recs[1]["family"])
        self.assertNotEqual(recs[0]["family"], recs[2]["family"])

    def test_short_texts_with_same_content_share_a_family(self):
        recs = [{"text": "嗯。"}, {"text": "嗯？"}, {"text": "嗯……"}, {"text": "嗯对。"}, {"text": "嗯，对。"}, {"text": "好。"}]
        av.families(recs)
        f = [r["family"] for r in recs]
        self.assertEqual(len({f[0], f[1], f[2]}), 1)
        self.assertEqual(f[3], f[4])
        self.assertEqual(len(set(f)), 3)

    def test_mid_non_ack_can_go_toward_gentle(self):
        units = [{"kind": "single", "category": "duplex_short", "anchor": cs.MID, "subcat": s, "n": 8,
                  "length": "XS", "mix": "M0"} for s in ("backchannel", "reminder")]
        got = [[({"text": f"嗯{'。' * (k + 1)}", "notes": "t", "batch_id": "b", "order": f"{s}{k:02d}"}, "exact")
                for k in range(8)] for s in ("a", "b")]
        recs = av.build_records(units, got)
        tw = collections.Counter((r["subcat"], r["toward"]) for r in recs)
        self.assertEqual(tw[("backchannel", "gentle_steady")], 8)
        self.assertEqual(sorted(n for (s, _), n in tw.items() if s == "reminder"), [2, 2, 2, 2])

    def test_splits_keep_families_and_quotas(self):
        recs = self.make()
        av.families(recs)
        av.assign_splits(recs)
        fam_split = collections.defaultdict(set)
        for r in recs:
            fam_split[r["family"]].add(r["split"])
        self.assertTrue(all(len(v) == 1 for v in fam_split.values()))
        ho = collections.Counter(r["anchor"] for r in recs if r["split"] == "style_holdout")
        self.assertEqual(dict(ho), {a: 8 for a in cs.ANCHORS})
        roles = collections.Counter(r.get("holdout_role") for r in recs if r["split"] == "style_holdout")
        self.assertEqual(roles["teacher_preflight"], 10)
        for s in ("dev", "test"):
            groups = {r["pair_group"] for r in recs if r["split"] == s and r["pair_group"]}
            self.assertEqual(len(groups), cs.PROFILES["full"]["dev_test_pair_groups_min"])
        singles = [r for r in recs if not r["pair_group"] and r["split"] != "style_holdout"]
        dev_share = sum(r["split"] == "dev" for r in singles) / len(singles)
        self.assertAlmostEqual(dev_share, 0.05, delta=0.01)


if __name__ == "__main__":
    unittest.main()
