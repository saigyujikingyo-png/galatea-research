"""CPU tests for teacher_render.py: tag survival under zh_numnorm, sharding, resume and the dry-run receipts."""
import json
import sys
import tempfile
import unittest
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parents[1] / "tools"))
import teacher_render as tr  # noqa: E402
from zh_numnorm import normalize  # noqa: E402

TAGS = ["[soft and low voice, unhurried]", "[curious, lighthearted tone]", "[inhale]", "[chuckle]", "[sigh]",
        "[a bit tired, low energy, flat tone]", "[slightly more lively than usual]"]


class TagSurvival(unittest.TestCase):
    def test_tags_unchanged_numbers_spoken(self):
        for tag in TAGS:
            s = normalize(f"{tag} 延迟大概 120 毫秒，[inhale]我们再跑 3 次。")
            self.assertIn(tag, s)
            self.assertIn("[inhale]", s)
            self.assertIn("一百二十毫秒", s)
            self.assertNotIn("120", s)


def fake_master(d):
    m = d / "master.wav"
    m.write_bytes(b"RIFF-not-really-audio")
    meta = d / "master.json"
    meta.write_text(json.dumps({"master_wav_sha256": tr.sha_file(m), "text": "这本书前半本有点闷。"}), encoding="utf-8")
    return m, meta


class ReferenceTexts(unittest.TestCase):
    def test_own_prompt_text_or_the_master_text(self):
        cmap = {"references": {"d11-master": {"file": "m.wav"},
                               "ja-ref-fish": {"file": "j.wav", "prompt_text": "会議が終わってからメモを見返したら。"}}}
        plan = {"d11-master": Path("m.wav"), "ja-ref-fish": Path("j.wav")}
        texts = tr.reference_texts(plan, cmap, "延迟大概 120 毫秒。")
        self.assertEqual(texts["ja-ref-fish"], "会議が終わってからメモを見返したら。")    # used as written
        self.assertEqual(texts["d11-master"], normalize("延迟大概 120 毫秒。", "zh"))     # the default, unchanged
        self.assertEqual(tr.reference_texts({None: None}, None, "这本书。"), {None: normalize("这本书。", "zh")})
        with self.assertRaises(SystemExit):
            tr.reference_texts({"x": Path("x.wav")}, {"references": {"x": {"prompt_text": " "}}}, "这本书。")


class DryRun(unittest.TestCase):
    def test_control_map_references(self):
        with tempfile.TemporaryDirectory() as d:
            d = Path(d)
            m, meta = fake_master(d)
            refs = d / "refs"
            refs.mkdir()
            (refs / "m.wav").write_bytes(m.read_bytes())
            (refs / "c.wav").write_bytes(b"curious-reference")
            cmap = {"references": {"d11-master": {"file": "m.wav", "wav_sha256": tr.sha_file(m)},
                                   "c1-curious_light": {"file": "c.wav", "wav_sha256": tr.sha_file(refs / "c.wav")}}}
            (d / "map.json").write_text(json.dumps(cmap), encoding="utf-8")
            rows = [{"job_id": "a", "fish_control": "好的。", "seed": 17, "teacher_ref": "d11-master", "lang": "zh"},
                    {"job_id": "b", "fish_control": "真的吗？", "seed": 29, "teacher_ref": "c1-curious_light", "lang": "zh"}]
            jobs = d / "jobs.jsonl"
            jobs.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in rows) + "\n", encoding="utf-8")
            common = ["--jobs", str(jobs), "--deadline-utc", "2099-01-01T00:00:00Z", "--fish-weights", "x",
                      "--fish-source", "x", "--master", str(m), "--master-meta", str(meta), "--workers", "1", "--worker", "0",
                      "--control-map", str(d / "map.json"), "--refs-dir", str(refs), "--dry-run"]
            self.assertEqual(tr.main(common + ["--out", str(d / "o1")]), 0)
            got = [json.loads(l) for l in (d / "o1" / "receipts-dry" / "worker-00.jsonl").read_text(encoding="utf-8").splitlines()]
            self.assertEqual([g["teacher_ref"] for g in got], ["d11-master", "c1-curious_light"])
            self.assertFalse((d / "o1" / "receipts").exists())          # a dry run never marks real jobs as done
            header = json.loads((d / "o1" / "receipts-dry" / "worker-00.header.json").read_text(encoding="utf-8"))
            self.assertEqual(set(header["references_sha256"]), {"d11-master", "c1-curious_light"})
            no_map = [x for x in common if x not in ("--control-map", str(d / "map.json"), "--refs-dir", str(refs))]
            with self.assertRaises(SystemExit):                          # teacher_ref without a map: no fallback
                tr.main(no_map + ["--out", str(d / "o4")])
            (refs / "c.wav").write_bytes(b"changed")                    # a changed reference stops the worker
            with self.assertRaises(SystemExit):
                tr.main(common + ["--out", str(d / "o2")])
            rows[1]["teacher_ref"] = "c1-unknown"                       # so does an unknown reference
            jobs.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in rows) + "\n", encoding="utf-8")
            (refs / "c.wav").write_bytes(b"curious-reference")
            with self.assertRaises(SystemExit):
                tr.main(common + ["--out", str(d / "o3")])

    def test_composite_references(self):
        with tempfile.TemporaryDirectory() as d:
            d = Path(d)
            m, meta = fake_master(d)
            refs = d / "refs"
            refs.mkdir()
            (refs / "m.wav").write_bytes(m.read_bytes())
            (refs / "j.flac").write_bytes(b"japanese-clip")
            cmap = {"references": {
                "d11-master": {"file": "m.wav", "wav_sha256": tr.sha_file(m)},
                "ja-sel": {"file": "j.flac", "wav_sha256": tr.sha_file(refs / "j.flac"), "prompt_text": "会議のあとで。"},
                "ja-dual-sel": {"parts": ["d11-master", "ja-sel"]}}}
            (d / "map.json").write_text(json.dumps(cmap, ensure_ascii=False), encoding="utf-8")
            rows = [{"job_id": "a", "fish_control": "今日は寒いね。", "seed": 17, "teacher_ref": "ja-dual-sel", "lang": "ja"},
                    {"job_id": "b", "fish_control": "今日は寒いね。", "seed": 17, "teacher_ref": "ja-sel", "lang": "ja"}]
            jobs = d / "jobs.jsonl"
            jobs.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in rows) + "\n", encoding="utf-8")
            common = ["--jobs", str(jobs), "--deadline-utc", "2099-01-01T00:00:00Z", "--fish-weights", "x",
                      "--fish-source", "x", "--master", str(m), "--master-meta", str(meta), "--workers", "1", "--worker", "0",
                      "--control-map", str(d / "map.json"), "--refs-dir", str(refs), "--dry-run"]
            self.assertEqual(tr.main(common + ["--out", str(d / "o1")]), 0)
            header = json.loads((d / "o1" / "receipts-dry" / "worker-00.header.json").read_text(encoding="utf-8"))
            self.assertEqual(header["reference_parts"], {"ja-dual-sel": ["d11-master", "ja-sel"]})
            parts = header["reference_parts_sha256"]
            self.assertEqual(header["references_sha256"]["ja-dual-sel"],
                             tr.sha_text(parts["d11-master"] + "+" + parts["ja-sel"]))
            self.assertEqual(header["references_sha256"]["ja-sel"], parts["ja-sel"])
            self.assertEqual(tr.speaker0("会議のあとで。"), "<|speaker:0|>会議のあとで。")
            self.assertEqual(tr.speaker0("<|speaker:0|>x"), "<|speaker:0|>x")
            for bad in ({"parts": ["d11-master"]}, {"parts": ["d11-master", "nope"]}, {"parts": ["d11-master", "ja-dual-sel"]}):
                cmap["references"]["ja-dual-sel"] = bad                 # one part, an unknown part, nesting: refused
                (d / "map.json").write_text(json.dumps(cmap, ensure_ascii=False), encoding="utf-8")
                with self.assertRaises(SystemExit):
                    tr.main(common + ["--out", str(d / ("o-%d" % len(str(bad))))])

    def test_fish_ref_keeps_teacher_ref(self):
        """fish_ref picks the Fish reference; teacher_ref stays in the receipt for QC, the style meter and the packer."""
        with tempfile.TemporaryDirectory() as d:
            d = Path(d)
            m, meta = fake_master(d)
            refs = d / "refs"
            refs.mkdir()
            (refs / "m.wav").write_bytes(m.read_bytes())
            (refs / "t.wav").write_bytes(b"tired-flat")
            (refs / "j.flac").write_bytes(b"japanese-clip")
            cmap = {"references": {
                "d11-master": {"file": "m.wav", "wav_sha256": tr.sha_file(m)},
                "c1-tired_flat": {"file": "t.wav", "wav_sha256": tr.sha_file(refs / "t.wav")},
                "ja-sel": {"file": "j.flac", "wav_sha256": tr.sha_file(refs / "j.flac"), "prompt_text": "会議のあとで。"},
                "ja-dual-sel@c1-tired_flat": {"parts": ["c1-tired_flat", "ja-sel"]}}}
            (d / "map.json").write_text(json.dumps(cmap, ensure_ascii=False), encoding="utf-8")
            rows = [{"job_id": "a", "fish_control": "今日は寒いね。", "seed": 17, "teacher_ref": "d11-master",
                     "fish_ref": "ja-sel", "lang": "ja"},
                    {"job_id": "b", "fish_control": "今日は寒いね。", "seed": 17, "teacher_ref": "c1-tired_flat",
                     "fish_ref": "ja-dual-sel@c1-tired_flat", "lang": "ja"},
                    {"job_id": "c", "fish_control": "好的。", "seed": 17, "teacher_ref": "d11-master", "lang": "zh"}]
            jobs = d / "jobs.jsonl"
            jobs.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in rows) + "\n", encoding="utf-8")
            common = ["--jobs", str(jobs), "--deadline-utc", "2099-01-01T00:00:00Z", "--fish-weights", "x",
                      "--fish-source", "x", "--master", str(m), "--master-meta", str(meta), "--workers", "1", "--worker", "0",
                      "--control-map", str(d / "map.json"), "--refs-dir", str(refs), "--dry-run"]
            self.assertEqual(tr.main(common + ["--out", str(d / "o1")]), 0)
            header = json.loads((d / "o1" / "receipts-dry" / "worker-00.header.json").read_text(encoding="utf-8"))
            self.assertEqual(set(header["references_sha256"]), {"ja-sel", "ja-dual-sel@c1-tired_flat", "d11-master"})
            got = {json.loads(l)["job_id"]: json.loads(l) for l in
                   (d / "o1" / "receipts-dry" / "worker-00.jsonl").read_text(encoding="utf-8").splitlines()}
            self.assertEqual({k: (v["teacher_ref"], v.get("fish_ref")) for k, v in got.items()},
                             {"a": ("d11-master", "ja-sel"), "b": ("c1-tired_flat", "ja-dual-sel@c1-tired_flat"),
                              "c": ("d11-master", None)})
            self.assertEqual(tr.fish_ref_of(rows[2], cmap), "d11-master")
            self.assertIsNone(tr.fish_ref_of(rows[0], None))
            rows[0]["fish_ref"] = "nope"                                     # unknown fish_ref: refused
            jobs.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in rows) + "\n", encoding="utf-8")
            with self.assertRaises(SystemExit):
                tr.main(common + ["--out", str(d / "o2")])
            rows[0]["fish_ref"], rows[0]["teacher_ref"] = "ja-sel", "nope"    # unknown teacher_ref: refused too
            jobs.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in rows) + "\n", encoding="utf-8")
            with self.assertRaises(SystemExit):
                tr.main(common + ["--out", str(d / "o3")])

    def test_shard_resume_receipts(self):
        with tempfile.TemporaryDirectory() as d:
            d = Path(d)
            m, meta = fake_master(d)
            jobs = d / "jobs.jsonl"
            rows = [{"job_id": f"j{i:03d}", "fish_control": f"[curious] 第 {i} 句，延迟 {i * 10} 毫秒。", "seed": 17, "lang": "zh"}
                    for i in range(10)]
            jobs.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in rows) + "\n", encoding="utf-8")
            common = ["--jobs", str(jobs), "--out", str(d / "out"), "--deadline-utc", "2099-01-01T00:00:00Z",
                      "--fish-weights", "x", "--fish-source", "x", "--master", str(m), "--master-meta", str(meta),
                      "--workers", "3", "--dry-run"]
            for k in range(3):
                self.assertEqual(tr.main(common + ["--worker", str(k)]), 0)
            got = tr.done_ids(d / "out", "receipts-dry")
            self.assertEqual(got, {r["job_id"] for r in rows})
            shards = [[j["job_id"] for j in tr.my_jobs(jobs, k, 3)] for k in range(3)]
            self.assertEqual(sorted(sum(shards, [])), sorted(r["job_id"] for r in rows))   # a partition, file order kept
            self.assertTrue(all(s == sorted(s) for s in shards))
            before = sum(1 for p in (d / "out" / "receipts-dry").glob("worker-*.jsonl") for l in p.read_text(encoding="utf-8").splitlines() if l)
            tr.main(common + ["--worker", "0"])          # resume: nothing left to do
            after = sum(1 for p in (d / "out" / "receipts-dry").glob("worker-*.jsonl") for l in p.read_text(encoding="utf-8").splitlines() if l)
            self.assertEqual(before, after)


class LanguageRouting(unittest.TestCase):
    """Each job's text is normalised for its own language; English keeps digits, Japanese never meets zh_numnorm."""

    def _run(self, d, rows):
        m, meta = fake_master(d)
        jobs = d / "jobs.jsonl"
        jobs.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in rows) + "\n", encoding="utf-8")
        args = ["--jobs", str(jobs), "--out", str(d / "out"), "--deadline-utc", "2099-01-01T00:00:00Z", "--fish-weights",
                "x", "--fish-source", "x", "--master", str(m), "--master-meta", str(meta), "--workers", "1", "--worker",
                "0", "--dry-run"]
        return tr.main(args)

    def test_texts_by_language(self):
        rows = [{"job_id": "zh", "fish_control": "延迟大概 120 毫秒。", "seed": 17, "lang": "zh"},
                {"job_id": "en", "fish_control": "The server returned a 502 again.", "seed": 17, "lang": "en"},
                {"job_id": "ja", "fish_control": "学習率は1e-4にしといた。", "seed": 17, "lang": "ja"}]
        self.assertEqual(tr.job_text(rows[0]), "延迟大概一百二十毫秒。")
        self.assertEqual(tr.job_text(rows[1]), "The server returned a 502 again.")
        self.assertEqual(tr.job_text(rows[2]), "学習率はじゅうのマイナスよんじょうにしといた。")   # ja_numnorm v1
        with tempfile.TemporaryDirectory() as d:
            d = Path(d)
            self.assertEqual(self._run(d, rows), 0)
            got = {json.loads(l)["job_id"]: json.loads(l) for l in
                   (d / "out" / "receipts-dry" / "worker-00.jsonl").read_text(encoding="utf-8").splitlines()}
            self.assertEqual({k: v["lang"] for k, v in got.items()}, {"zh": "zh", "en": "en", "ja": "ja"})
            self.assertEqual(got["en"]["rendered_text_sha256"], tr.sha_text("The server returned a 502 again."))
            header = json.loads((d / "out" / "receipts-dry" / "worker-00.header.json").read_text(encoding="utf-8"))
            self.assertEqual(set(header["normalizers_sha256_lf"]),
                             {"textnorm.py", "zh_numnorm.py", "ja_numnorm.py", "tts_readings.json", "ja_terms.json"})
            self.assertEqual(header["langs"], {"en": 1, "ja": 1, "zh": 1})

    def test_missing_or_unknown_language_stops_before_rendering(self):
        for bad in ({}, {"lang": None}, {"lang": "jp"}):
            with tempfile.TemporaryDirectory() as d:
                row = {"job_id": "x", "fish_control": "好的。", "seed": 17, **bad}
                with self.assertRaises(SystemExit):
                    self._run(Path(d), [row])

    def test_nothing_to_say_stops_before_rendering(self):
        self.assertEqual(tr.job_text({"job_id": "a", "lang": "zh", "fish_control": "嘶，有点难办。"}), "有点难办。")
        for text, why in (("嘶……", "nothing left after textnorm"), ("[angry] 啧。", "nothing left after textnorm"),
                          ("……", "no speech characters at all")):
            with self.assertRaisesRegex(SystemExit, why):
                tr.job_text({"job_id": "b", "lang": "zh", "fish_control": text})


if __name__ == "__main__":
    unittest.main()
