"""Stdlib tests for chain_util.py: python -B -m unittest test_chain_util (run inside distill/cloud)."""
import json
import os
import tempfile
import unittest
from pathlib import Path

import chain_util as cu


def write_jsonl(p, rows):
    Path(p).write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8")


class ChainUtil(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.d = Path(self.tmp.name)

    def tearDown(self):
        self.tmp.cleanup()

    def test_shard_is_stable_and_complete(self):
        items = [{"job_id": f"S{i}-s17", "path": f"/a/S{i}.flac"} for i in range(50)]
        write_jsonl(self.d / "items.jsonl", items)
        cu.main(["shard", "--items", str(self.d / "items.jsonl"), "--out-dir", str(self.d / "q"), "--k", "4"])
        first = {i: cu.read_jsonl(self.d / "q" / f"items-{i}.jsonl") for i in range(4)}
        self.assertEqual(sum(len(v) for v in first.values()), 50)
        write_jsonl(self.d / "items.jsonl", items + [{"job_id": "S99-s17", "path": "/a/S99.flac"}])
        cu.main(["shard", "--items", str(self.d / "items.jsonl"), "--out-dir", str(self.d / "q"), "--k", "4"])
        for i in range(4):                       # earlier jobs stay in their shard when new ones arrive
            ids = {r["job_id"] for r in cu.read_jsonl(self.d / "q" / f"items-{i}.jsonl")}
            self.assertTrue({r["job_id"] for r in first[i]} <= ids)

    def test_cat_keeps_first_per_job(self):
        write_jsonl(self.d / "a.jsonl", [{"job_id": "x", "v": 1}, {"job_id": "y", "v": 1}])
        write_jsonl(self.d / "b.jsonl", [{"job_id": "x", "v": 2}, {"job_id": "z", "v": 2}])
        cu.main(["cat", "--out", str(self.d / "o.jsonl"), str(self.d / "a.jsonl"), str(self.d / "b.jsonl"),
                 str(self.d / "missing.jsonl")])
        rows = cu.read_jsonl(self.d / "o.jsonl")
        self.assertEqual([(r["job_id"], r["v"]) for r in rows], [("x", 1), ("y", 1), ("z", 2)])

    def test_spk_merge_rekeys_by_file_name(self):
        (self.d / "s1.json").write_text(json.dumps({"reference": "m", "items": {"audio/a.flac": {"cos": 0.8, "seconds": 2}}}))
        (self.d / "s2.json").write_text(json.dumps({"reference": "m", "items": {"spk-link-1/b.flac": {"cos": 0.7, "seconds": 3}}}))
        cu.main(["spk-merge", "--out", str(self.d / "spk.json"), str(self.d / "s1.json"), str(self.d / "s2.json")])
        items = json.loads((self.d / "spk.json").read_text())["items"]
        self.assertEqual(sorted(items), ["audio/a.flac", "audio/b.flac"])

    @unittest.skipIf(os.name == "nt", "symlinks need privileges on Windows")
    def test_spk_new_links_only_unscored_files(self):
        audio = self.d / "audio"; audio.mkdir()
        for n in ("a", "b"):
            (audio / f"{n}.flac").write_bytes(b"x")
        (self.d / "spk.json").write_text(json.dumps({"items": {"audio/a.flac": {"cos": 0.8, "seconds": 1}}}))
        cu.main(["spk-new", "--audio", str(audio), "--spk", str(self.d / "spk.json"), "--link-dir", str(self.d / "L")])
        self.assertEqual(sorted(p.name for p in (self.d / "L").iterdir()), ["b.flac"])

    def test_master24k_resamples_without_gain(self):
        try:
            import numpy as np
            import soundfile as sf
            import soxr  # noqa: F401
        except ImportError:
            self.skipTest("needs numpy, soundfile and soxr (DSP environment)")
        sr, n = 44100, 44100 * 2
        x = 0.5 * np.sin(2 * np.pi * 440 * np.arange(n) / sr)
        sf.write(str(self.d / "m.wav"), x, sr, subtype="PCM_16")
        cu.main(["master24k", "--in", str(self.d / "m.wav"), "--out", str(self.d / "m24.wav")])
        y, sr2 = sf.read(str(self.d / "m24.wav"))
        info = sf.info(str(self.d / "m24.wav"))
        self.assertEqual((sr2, info.subtype), (24000, "FLOAT"))
        self.assertAlmostEqual(len(y) / 24000, 2.0, places=3)
        self.assertAlmostEqual(float(np.max(np.abs(y[2400:-2400]))), 0.5, places=2)   # level unchanged
        with self.assertRaises(SystemExit):                                             # never overwritten
            cu.main(["master24k", "--in", str(self.d / "m.wav"), "--out", str(self.d / "m24.wav")])
        x24 = 0.5 * np.sin(2 * np.pi * 440 * np.arange(48000) / 24000)               # already 24 kHz: same bytes
        sf.write(str(self.d / "m24in.wav"), x24, 24000, subtype="PCM_16")
        cu.main(["master24k", "--in", str(self.d / "m24in.wav"), "--out", str(self.d / "m24copy.wav")])
        self.assertEqual((self.d / "m24copy.wav").read_bytes(), (self.d / "m24in.wav").read_bytes())
        sf.write(str(self.d / "st.wav"), np.stack([x, x], axis=1), sr, subtype="PCM_16")
        with self.assertRaises(SystemExit):                                             # no silent downmix
            cu.main(["master24k", "--in", str(self.d / "st.wav"), "--out", str(self.d / "st24.wav")])

    def test_guard_stops_ja_and_emotion_jobs(self):
        ok = [{"job_id": "a", "lang": "zh"}, {"job_id": "b", "lang": "en"}, {"job_id": "c", "lang": "zh-en"},
              {"job_id": "d", "category": "pure_en"}, {"job_id": "e"}]          # old jobs without lang: inferred
        write_jsonl(self.d / "jobs.jsonl", ok)
        cu.main(["guard", "--jobs", str(self.d / "jobs.jsonl")])
        self.assertEqual(cu.guard_problems(ok), {})
        bad = ok + [{"job_id": "J1", "lang": "ja"}, {"job_id": "J2", "lang": "jp"},
                    {"job_id": "E1", "lang": "zh", "category": "emotion", "emotion": {"category": "sad", "level": 2}}]
        self.assertEqual(cu.guard_problems(bad), {"J1": "lang 'ja'", "J2": "lang 'jp'", "E1": "emotion job"})
        write_jsonl(self.d / "jobs.jsonl", bad)
        with self.assertRaises(SystemExit):
            cu.main(["guard", "--jobs", str(self.d / "jobs.jsonl")])

    def test_jobs_add_refuses_duplicates(self):
        write_jsonl(self.d / "all.jsonl", [{"job_id": "x"}])
        write_jsonl(self.d / "new.jsonl", [{"job_id": "y"}])
        cu.main(["jobs-add", "--all", str(self.d / "all.jsonl"), "--new", str(self.d / "new.jsonl")])
        self.assertEqual([r["job_id"] for r in cu.read_jsonl(self.d / "all.jsonl")], ["x", "y"])
        with self.assertRaises(SystemExit):
            cu.main(["jobs-add", "--all", str(self.d / "all.jsonl"), "--new", str(self.d / "new.jsonl")])

    def test_split_by_language(self):
        rows = [{"job_id": "a", "lang": "zh"}, {"job_id": "b", "lang": "ja"}, {"job_id": "c", "category": "pure_en"},
                {"job_id": "d"}]
        write_jsonl(self.d / "items.jsonl", rows)
        cu.main(["split-lang", "--items", str(self.d / "items.jsonl"), "--zhen", str(self.d / "zh.jsonl"), "--ja", str(self.d / "ja.jsonl")])
        self.assertEqual([r["job_id"] for r in cu.read_jsonl(self.d / "zh.jsonl")], ["a", "c", "d"])
        self.assertEqual([r["job_id"] for r in cu.read_jsonl(self.d / "ja.jsonl")], ["b"])

    def test_frontend_changed_rows(self):
        rows = [{"id": "S1", "category": "code_mix_work", "text": "README 写好了。", "fish_control": "README 写好了。"},
                {"id": "S2", "category": "daily_life", "text": "延迟 120 毫秒。", "fish_control": "延迟 120 毫秒。"},
                {"id": "S3", "category": "pure_en", "text": "It took 120 ms.", "fish_control": "It took 120 ms."},
                {"id": "S4", "category": "daily_life", "text": "好的。", "fish_control": "好的。"},
                {"id": "J1", "lang": "ja", "text": "READMEを読んだ。", "fish_control": "READMEを読んだ。"}]
        self.assertEqual([r["id"] for r in cu.frontend_changed(rows)], ["S1", "S3"])

    def test_pack_jobs_drops_the_pilot_and_its_retries(self):
        write_jsonl(self.d / "all.jsonl", [{"job_id": "P1", "lang": "ja"}, {"job_id": "P1-r1", "lang": "ja", "retry_of": "P1"},
                                           {"job_id": "J1", "lang": "ja"}, {"job_id": "Z1", "lang": "zh"},
                                           {"job_id": "E1", "category": "pure_en"}])
        write_jsonl(self.d / "pilot.jsonl", [{"job_id": "P1"}])
        cu.main(["pack-jobs", "--jobs", str(self.d / "all.jsonl"), "--langs", "zh zh-en en", "--drop", str(self.d / "pilot.jsonl"),
                 "--out", str(self.d / "pack.jsonl")])
        self.assertEqual([r["job_id"] for r in cu.read_jsonl(self.d / "pack.jsonl")], ["Z1", "E1"])
        cu.main(["pack-jobs", "--jobs", str(self.d / "all.jsonl"), "--langs", "zh zh-en en ja", "--drop", str(self.d / "pilot.jsonl"),
                 "--out", str(self.d / "pack2.jsonl")])
        self.assertEqual([r["job_id"] for r in cu.read_jsonl(self.d / "pack2.jsonl")], ["J1", "Z1", "E1"])

    def test_base_items(self):
        (self.d / "base" / "receipts").mkdir(parents=True)
        (self.d / "base" / "audio").mkdir()
        (self.d / "base" / "audio" / "t-J1.flac").write_bytes(b"x")
        write_jsonl(self.d / "base" / "receipts" / "worker-00.jsonl",
                    [{"job_id": "t-J1", "status": "GENERATED", "file": "t-J1.flac"},
                     {"job_id": "t-J2", "status": "GENERATED", "file": "t-J2.flac"},       # its FLAC is gone
                     {"job_id": "t-J3", "status": "ERROR", "file": "t-J3.flac"}])
        write_jsonl(self.d / "jobs.jsonl", [{"job_id": f"t-J{i}", "text": "雨。", "lang": "ja"} for i in (1, 2, 3)])
        cu.main(["base-items", "--render", str(self.d / "base"), "--jobs", str(self.d / "jobs.jsonl"), "--out", str(self.d / "items.jsonl")])
        self.assertEqual([(r["job_id"], r["lang"]) for r in cu.read_jsonl(self.d / "items.jsonl")], [("t-J1", "ja")])


class JapaneseReference(unittest.TestCase):
    CMAP = {"id": "c1", "references": {
        "d11-master": {"file": "m.wav", "wav_sha256": "a" * 64},
        "c1-tired_flat": {"file": "t.wav", "wav_sha256": "b" * 64}}}
    JA = {"references": {
        "ja-sel": {"file": "s.flac", "wav_sha256": "c" * 64, "prompt_text": "まず。"},
        "ja-dual-sel": {"parts": ["d11-master", "ja-sel"]}}}
    JOBS = [{"job_id": "J1-s17", "lang": "ja", "teacher_ref": "d11-master"},
            {"job_id": "J2-s17", "lang": "ja", "teacher_ref": "c1-tired_flat"},
            {"job_id": "Z1-s17", "lang": "zh", "teacher_ref": "c1-tired_flat"}]

    def test_map_and_jobs(self):
        for ref, derived in (("ja-sel", ["c1-tired_flat", "ja-sel"]), ("ja-dual-sel", ["c1-tired_flat", "ja-sel"])):
            m = cu.ja_ref_map(self.CMAP, self.JA, ref)
            self.assertEqual(m["references"][f"{ref}@c1-tired_flat"]["parts"], derived)
            self.assertEqual(m["references"][f"{ref}@c1-tired_flat.last"]["parts"], derived[1:] + derived[:1])
            self.assertNotIn(f"{ref}@d11-master", m["references"])
            self.assertEqual(self.CMAP["references"].keys(), {"d11-master", "c1-tired_flat"})   # the layer is not edited
            fish = {c1: {j["job_id"]: j.get("fish_ref") for j in cu.ja_ref_jobs(self.JOBS, m, ref, c1)} for c1 in cu.C1_MODES}
            self.assertEqual(fish["composite"], {"J1-s17": ref, "J2-s17": f"{ref}@c1-tired_flat", "Z1-s17": None})
            self.assertEqual(fish["composite-last"], {"J1-s17": ref, "J2-s17": f"{ref}@c1-tired_flat.last", "Z1-s17": None})
            self.assertEqual(fish["ref"], {"J1-s17": ref, "J2-s17": ref, "Z1-s17": None})
            self.assertEqual(fish["keep"], {"J1-s17": ref, "J2-s17": None, "Z1-s17": None})
            self.assertTrue(all(j["teacher_ref"] == o["teacher_ref"] for j, o in zip(cu.ja_ref_jobs(self.JOBS, m, ref, "composite"), self.JOBS)))
        with self.assertRaises(SystemExit):                       # an entry that clashes with the control layer
            cu.ja_ref_map(self.CMAP, {"references": {"d11-master": {"file": "x.wav", "wav_sha256": "d" * 64}}}, "d11-master")
        with self.assertRaises(SystemExit):
            cu.ja_ref_map(self.CMAP, self.JA, "nope")
        m = cu.ja_ref_map(self.CMAP, self.JA, "ja-sel")
        with self.assertRaises(SystemExit):                       # a Japanese row without a known style reference
            cu.ja_ref_jobs([{"job_id": "J3", "lang": "ja", "teacher_ref": "c1-nope"}], m, "ja-sel", "composite")

    def test_next_round_moves_one_round_aside(self):
        with tempfile.TemporaryDirectory() as d:
            run = Path(d)
            (run / "stamps").mkdir()
            for n in ("inputs", "zh-add-jobs", "ja-jobs", "render-main", "judge-main", "judge-r1", "judge-r2", "labels-zh",
                      "labels"):
                (run / "stamps" / n).write_text("t", encoding="utf-8")
            for n in ("jobs.jsonl", "jobs_all.jsonl", "t0", "inputs.txt", "retry-1.jsonl", "retry-2.jsonl", "meter-zh-main.jsonl",
                      "meter-zh-r2.jsonl", "labels.jsonl", "labels-zh.jsonl", "meter-report-zh.json", "spk01.json",
                      "asr-whisper.jsonl", "items.jsonl", "jobs-ja-full.jsonl", "ja-ref-c1.txt", "ja-ref.txt", "control-run.json",
                      "meter-ja.json"):
                (run / n).write_text("x", encoding="utf-8")
            for n in ("qc2", "qc1-zh-main", "qc2-zh-r2", "render", "qcwork"):
                (run / n).mkdir()
                (run / n / "qc.jsonl").write_text("x", encoding="utf-8")
            cu.main(["next-round", "--run", str(run), "--tag", "1"])
            gone = {"jobs.jsonl", "t0", "inputs.txt", "retry-1.jsonl", "retry-2.jsonl", "meter-zh-main.jsonl", "meter-zh-r2.jsonl",
                    "labels.jsonl", "labels-zh.jsonl", "meter-report-zh.json", "qc2", "qc1-zh-main", "qc2-zh-r2",
                    "jobs-ja-full.jsonl", "ja-ref-c1.txt"}
            for n in gone:
                self.assertFalse((run / n).exists(), n)
                self.assertTrue((run / "round-1" / n).exists(), n)
            for n in ("jobs_all.jsonl", "spk01.json", "asr-whisper.jsonl", "items.jsonl", "render", "qcwork", "ja-ref.txt",
                      "control-run.json", "meter-ja.json"):                 # the run's: JA_REF and its map, the ja meter fit
                self.assertTrue((run / n).exists(), n)
            self.assertEqual(sorted(p.name for p in (run / "round-1" / "stamps").iterdir()),
                             ["inputs", "ja-jobs", "judge-main", "judge-r1", "judge-r2", "labels", "labels-zh", "render-main",
                              "zh-add-jobs"])
            self.assertEqual(len(json.loads((run / "round-1" / "MOVED.json").read_text(encoding="utf-8"))["moved"]), len(gone) + 9)
            with self.assertRaises(SystemExit):                   # nothing finished to move now
                cu.main(["next-round", "--run", str(run), "--tag", "2"])


class Subset(unittest.TestCase):
    def test_every_group_is_covered(self):
        rows = [{"id": f"L{i:03d}", "set": s, "lang": lang} for i, (s, lang) in
                enumerate([("test", "zh")] * 50 + [("test", "en")] * 5 + [("probe", "ja")] * 6 + [("probe", "zh")] * 30)]
        pick = cu.subset(rows, 8, lambda r: (r["set"], r["lang"]))
        self.assertEqual(len(pick), 8)
        self.assertEqual({(r["set"], r["lang"]) for r in pick}, {("test", "zh"), ("test", "en"), ("probe", "ja"), ("probe", "zh")})
        self.assertEqual(pick, cu.subset(rows, 8, lambda r: (r["set"], r["lang"])))


class VerifySkips(unittest.TestCase):
    def test_skip_prefix(self):
        import hashlib
        import verify_fetch as vf
        with tempfile.TemporaryDirectory() as d:
            d = Path(d)
            (d / "render" / "audio").mkdir(parents=True)
            (d / "a.json").write_text("{}", encoding="utf-8")
            h = hashlib.sha256(b"{}").hexdigest()
            (d / "SHA256SUMS").write_text(f"{h}  ./a.json\n{h}  ./render/audio/x.flac\n", encoding="utf-8")
            self.assertFalse(vf.check(d, 2)["ok"])                               # the FLAC was left behind
            res = vf.check(d, 2, ["render/audio"])
            self.assertTrue(res["ok"])
            self.assertEqual(res["skipped_by_prefix"], 1)


if __name__ == "__main__":
    unittest.main()
