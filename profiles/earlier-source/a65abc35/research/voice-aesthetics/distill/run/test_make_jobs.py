"""Unit tests for make_jobs.py (stdlib only): python -m unittest test_make_jobs"""
import collections
import unittest

from make_jobs import build_jobs, build_retries, RETRY_SEED_STRIDE


def rows():
    out = []
    for ref, n in (("d11-master", 12), ("c1-curious_light", 4), ("c1-late_night_low", 4), ("c1-tired_flat", 2)):
        for i in range(n):
            out.append({"id": f"{ref}-{i}", "teacher_ref": ref, "text": "好的。", "fish_control": "好的。",
                        "anchor": "x", "category": "pure_en" if i == 0 else "daily_life"})
    return out


class Jobs(unittest.TestCase):
    def test_every_line_seed_once_and_prefix_balanced(self):
        jobs = build_jobs(rows(), [17, 29], 1)
        self.assertEqual(len(jobs), 44)
        self.assertEqual(len({j["job_id"] for j in jobs}), 44)
        total = collections.Counter(j["teacher_ref"] for j in jobs)
        for k in range(1, len(jobs) + 1):
            pre = collections.Counter(j["teacher_ref"] for j in jobs[:k])
            for ref, n in total.items():
                self.assertLessEqual(abs(pre[ref] - k * n / 44), 1.0, (k, ref))
        self.assertEqual({j["lang"] for j in jobs if j["row_id"].endswith("-0")}, {"en"})

    def test_same_text_same_reference_copies_get_distinct_seeds(self):
        rs = [{"id": f"P1-{a}", "teacher_ref": "d11-master", "text": "今天先到这吧。", "fish_control": "今天先到这吧。",
               "anchor": a, "category": "daily_life"} for a in ("daily", "gentle", "mid")]
        rs.append({"id": "P1-night", "teacher_ref": "c1-late_night_low", "text": "今天先到这吧。",
                   "fish_control": "今天先到这吧。", "anchor": "late_night_low", "category": "daily_life"})
        jobs = build_jobs(rs, [17, 29], 1)
        d11 = sorted((j["row_id"], j["seed"]) for j in jobs if j["teacher_ref"] == "d11-master")
        self.assertEqual(d11, [("P1-daily", 17), ("P1-daily", 29), ("P1-gentle", 1026), ("P1-gentle", 1038),
                               ("P1-mid", 2035), ("P1-mid", 2047)])
        self.assertEqual(sorted(j["seed"] for j in jobs if j["teacher_ref"] != "d11-master"), [17, 29])
        self.assertEqual(len({(j["content"], j["teacher_ref"], j["seed"]) for j in jobs}), len(jobs))

    def test_deterministic_and_needs_control_layer(self):
        self.assertEqual(build_jobs(rows(), [17], 5), build_jobs(rows(), [17], 5))
        r = rows()
        del r[0]["teacher_ref"]
        with self.assertRaises(ValueError):
            build_jobs(r, [17], 5)


class Languages(unittest.TestCase):
    """Review 2026-11-27: the row's own lang first, unknown langs refused here, Japanese fields kept."""

    def ja_row(self, **kw):
        r = {"id": "J0001", "teacher_ref": "d11-master", "text": "3本でいい？", "fish_control": "3本でいい？",
             "anchor": "x", "category": "code_mix_work", "lang": "ja", "register": "plain", "latin_band": "none",
             "morae": 7}
        r.update(kw)
        return r

    def test_row_lang_and_japanese_fields(self):
        j = build_jobs([self.ja_row()], [17], 1)[0]
        self.assertEqual((j["lang"], j["register"], j["latin_band"], j["morae"]), ("ja", "plain", "none", 7))
        z = build_jobs(rows(), [17], 1)
        self.assertFalse(any("register" in x for x in z))                 # absent on zh rows, not None
        self.assertEqual({x["lang"] for x in z}, {"zh", "en"})

    def test_unknown_lang_refused(self):
        for bad in ("jp", "JA", "zh_CN"):
            with self.assertRaises(ValueError):
                build_jobs([self.ja_row(lang=bad)], [17], 1)

    def test_emotion_row_refused(self):
        with self.assertRaises(ValueError):
            build_jobs([self.ja_row(lang="zh", emotion={"category": "joy", "level": 2})], [17], 1)

    def test_a_line_with_nothing_left_to_speak_is_refused(self):
        row = {"id": "N1", "teacher_ref": "d11-master", "text": "嘶……", "fish_control": "嘶……", "category": "daily_life"}
        with self.assertRaisesRegex(ValueError, "nothing left to speak"):
            build_jobs([row], [17], 1)
        ok = dict(row, id="N2", text="嘶，有点难办。", fish_control="嘶，有点难办。")
        self.assertEqual(build_jobs([ok], [17], 1)[0]["fish_control"], "嘶，有点难办。")   # textnorm drops 嘶 at render
        with self.assertRaisesRegex(ValueError, "no speech characters at all"):
            build_jobs([dict(row, id="N3", text="……", fish_control="……")], [17], 1)

    def test_job_lang_for_items(self):
        from make_jobs import job_lang
        self.assertEqual(job_lang({"job_id": "a", "lang": "ja"}), "ja")
        self.assertEqual(job_lang({"job_id": "b", "category": "pure_en"}), "en")   # jobs from before the lang field
        self.assertEqual(job_lang({"job_id": "c"}), "zh")
        with self.assertRaises(ValueError):
            job_lang({"job_id": "d", "lang": "jp"})


class Retries(unittest.TestCase):
    def setUp(self):
        self.jobs = [{"job_id": f"S{i}-s17", "row_id": f"S{i}", "seed": 17, "fish_control": "好的。", "content": "好的。",
                      "teacher_ref": "d11-master", "split": "train", "lang": "zh"} for i in range(6)]
        self.qc = [
            {"job_id": "S0-s17", "accept": True, "reject": []},
            {"job_id": "S1-s17", "accept": False, "reject": ["Q-TERM"]},
            {"job_id": "S2-s17", "accept": False, "reject": ["Q-TERM", "HARD:RR"]},
            {"job_id": "S3-s17", "accept": False, "reject": ["EDGE-01:head", "Q2:ter"]},
            {"job_id": "S4-s17", "accept": False, "reject": ["Q8:no_spk"]},
        ]                                                                    # S5 not judged yet

    def test_first_attempt_selects_only_fully_retryable(self):
        out, summary = build_retries(self.jobs, self.qc, 1)
        self.assertEqual([j["job_id"] for j in out], ["S1-s17-r1", "S3-s17-r1"])
        self.assertEqual(out[0]["seed"], 17 + RETRY_SEED_STRIDE)
        self.assertEqual(out[0]["retry_of"], "S1-s17")
        self.assertEqual(out[0]["attempt"], 1)
        self.assertEqual(out[0]["teacher_ref"], "d11-master")
        self.assertEqual(summary["lineage_accepted"], 1)
        self.assertEqual(summary["not_retryable"], 2)
        self.assertEqual(summary["latest_not_judged"], 1)

    def test_second_attempt_follows_the_latest_take(self):
        r1, _ = build_retries(self.jobs, self.qc, 1)
        qc2 = self.qc + [{"job_id": "S1-s17-r1", "accept": True, "reject": []},
                         {"job_id": "S3-s17-r1", "accept": False, "reject": ["Q-NUM"]}]
        r2, summary = build_retries(self.jobs + r1, qc2, 2)
        self.assertEqual([j["job_id"] for j in r2], ["S3-s17-r2"])
        self.assertEqual(r2[0]["seed"], 17 + 2 * RETRY_SEED_STRIDE)
        self.assertEqual(r2[0]["retry_of"], "S3-s17")

    def test_attempt_bounds(self):
        with self.assertRaises(ValueError):
            build_retries(self.jobs, self.qc, 5, max_attempts=4)
        with self.assertRaises(ValueError):
            build_retries(self.jobs, self.qc, 0)


if __name__ == "__main__":
    unittest.main()
