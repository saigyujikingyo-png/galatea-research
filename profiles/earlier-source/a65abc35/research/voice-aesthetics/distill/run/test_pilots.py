"""CPU tests for the extension pilots: pilot_ja job counts, emo_pilot stages and tagging, the arm rule, and the
end-to-end dry run (dryrun_pilots.py) on synthetic Japanese pilot lines and the repo's emotion seed set."""
import collections
import json
import shutil
import sys
import tempfile
import unittest
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import dryrun_pilots  # noqa: E402
import emo_pilot  # noqa: E402
import pilot_ja  # noqa: E402

SEED = HERE.parent / "seed" / "seed-emo.jsonl"
TAGS = HERE.parent / "seed" / "emotion-tags-s2pro.draft.json"
CATS = {"code_mix_work": 10, "daily_life": 6, "explain_breath": 5, "emotional_steady": 4, "banter_curious": 4,
        "duplex_short": 5, "read_hard": 6}


def fake_pilot():
    rows, k = [], 0
    for cat, n in CATS.items():
        for i in range(n):
            k += 1
            text = "そろそろ休憩しようか、もう3時だし、お茶でも淹れる？" if i % 2 else f"このログ、{k}行目で止まってるみたい。"
            rows.append({"id": f"JS{k:05d}", "text": text, "category": cat, "subcat": "backchannel" if cat == "duplex_short" else None,
                         "register": "plain", "latin_band": "J0", "anchor": "study_daily", "family": f"F{k}", "split": "train",
                         "morae": 20 if i % 3 else 30})
    variants = [{"variant_of": rows[i]["id"], "id": rows[i]["id"] + "-numkana", "kind": "number_kana",
                 "text": rows[i]["text"].replace("3時", "さんじ")} for i in range(8)]
    variants += [{"variant_of": rows[i]["id"], "id": rows[i]["id"] + "-latin", "kind": "spelling_latin",
                  "text": rows[i]["text"].replace("ログ", "log")} for i in range(8, 12)]
    return rows, variants


def write_jsonl(p, rows):
    Path(p).write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8")


class PilotJa(unittest.TestCase):
    def test_job_counts(self):
        rows, variants = fake_pilot()
        fish, base, counts = pilot_ja.jobs_for(rows, variants)
        self.assertEqual((counts["R1"], counts["R2"], counts["R3"]), (104, 96, 40))
        self.assertEqual({j["lang"] for j in fish + base}, {"ja"})
        self.assertEqual(sum(1 for j in fish if j["teacher_ref"] == "d11-master"), 104)
        self.assertEqual(len({j["job_id"] for j in fish}), len(fish))
        self.assertTrue(all(j["mode"] == "x_vector" and j["seed"] == 17 for j in base))


class EmoPilot(unittest.TestCase):
    def setUp(self):
        self.rows = [json.loads(l) for l in SEED.read_text(encoding="utf-8").splitlines() if l.strip()]
        self.tags = json.loads(TAGS.read_text(encoding="utf-8"))

    def test_tagging(self):
        row = {"text": "快跑，桥要塌了！", "emotion": {"category": "fear", "level": 3, "events": [{"type": "shout", "at": 0}]}}
        self.assertEqual(emo_pilot.tagged(row, "a", self.tags), "[shouting][very scared] 快跑，桥要塌了！")
        row = {"text": "我以为可以的，结果还是不行。", "emotion": {"category": "sad", "level": 2, "events": [{"type": "sob", "at": 7}]}}
        self.assertEqual(emo_pilot.tagged(row, "b", self.tags), "[难过，带着哭腔] 我以为可以的，[抽泣]结果还是不行。")
        row = {"text": "好笑。", "emotion": {"category": "none", "level": 0, "events": [{"type": "laugh", "level": 1, "at": 3}]}}
        self.assertEqual(emo_pilot.tagged(row, "a", self.tags), "好笑。[chuckle]")

    def test_stage_counts_about_490(self):
        s1 = emo_pilot.stage1(self.rows, self.tags)
        self.assertEqual(len(s1), 420)
        self.assertEqual(sum(1 for j in s1 if j.get("negative_control")), 60)
        arms = {f"{c}{l}": {"arm": "a"} for c in emo_pilot.CATS for l in (1, 2, 3)}
        s2 = emo_pilot.stage2(self.rows, self.tags, arms)
        self.assertEqual(len(s2), 72)
        self.assertEqual({j["teacher_ref"] for j in s2}, {"c1-curious_light", "c1-tired_flat"})
        self.assertEqual(len(s1) + len(s2), 492)

    def test_arm_rule(self):
        jobs = [{"job_id": f"x{i}-{arm}", "arm": arm, "emotion": {"category": "joy", "level": 1}} for i in range(8) for arm in "ab"]
        qc = {j["job_id"]: {"accept": j["arm"] == "b" or j["job_id"].startswith("x0"), "reject": [] if j["arm"] == "b" else ["EMO:category"], "flag": []}
              for j in jobs}
        self.assertEqual(emo_pilot.choose_arms(jobs, qc)["joy1"]["arm"], "b")
        for j in jobs:                      # identity failures make arm b ineligible
            if j["arm"] == "b":
                qc[j["job_id"]] = {"accept": False, "reject": ["Q8:spk"], "flag": []}
        self.assertEqual(emo_pilot.choose_arms(jobs, qc)["joy1"]["arm"], "a")

    def test_arm_rule_reads_judge_flags(self):
        """with the judge in flag mode its verdicts arrive as flags; the arm rule still counts them"""
        jobs = [{"job_id": f"x{i}-{arm}", "arm": arm, "emotion": {"category": "joy", "level": 1}} for i in range(8) for arm in "ab"]
        qc = {j["job_id"]: {"accept": True, "reject": [], "flag": ["EMO:category"] if j["arm"] == "a" else []} for j in jobs}
        self.assertEqual(emo_pilot.choose_arms(jobs, qc)["joy1"]["arm"], "b")
        for j in jobs:                                                       # red flags as flags still bar an arm
            if j["arm"] == "b":
                qc[j["job_id"]]["flag"] = ["RED:demeaning"]
        out = emo_pilot.choose_arms(jobs, qc)["joy1"]
        self.assertEqual((out["arm"], out["eligible"]["b"]), ("a", False))

    def test_freeze_and_batch(self):
        choice = {f"{c}{l}": {"arm": "b" if c == "anger" else "a"} for c in emo_pilot.CATS for l in (1, 2, 3)}
        choice["fear3"]["arm"] = None                                    # a cell the pilot left without an eligible arm
        fr = emo_pilot.freeze(choice, {"joy": "c1-curious_light"}, "b", "test")
        self.assertEqual((fr["cells"]["joy2"]["arm"], fr["cells"]["joy2"]["teacher_ref"]), ("a", "c1-curious_light"))
        self.assertEqual(fr["cells"]["sad1"]["teacher_ref"], "d11-master")
        with self.assertRaises(SystemExit):
            emo_pilot.freeze(choice, {"joy": "c1-nowhere"})
        self.assertTrue(fr["status"].startswith("DRAFT"))
        with self.assertRaises(SystemExit):                                  # final needs whose decision it is
            emo_pilot.freeze(choice, final=True)
        fin = emo_pilot.freeze(choice, final=True, decided_by="test", overrides={"anger3": None, "joy1": "b"})
        self.assertEqual((fin["status"], fin["cells"]["anger3"]["arm"], fin["cells"]["joy1"]["arm"], fin["cells"]["joy1"]["auto_arm"]),
                         ("FROZEN after the E1 listening", None, "b", "a"))
        jobs, skipped = emo_pilot.batch(self.rows, self.tags, fr, seeds=(17,))
        rows = {r["id"]: r for r in self.rows}
        self.assertEqual(skipped, {"fear3": sum(1 for r in self.rows if r["emotion"]["category"] == "fear"
                                                and r["emotion"]["level"] == 3)})
        self.assertFalse(any(j["emotion"]["category"] == "fear" and j["emotion"]["level"] == 3 for j in jobs))
        for j in jobs:
            r, e = rows[j["row_id"]], j["emotion"]
            self.assertEqual(j["split"], r.get("split", "train"))                        # the row's own split, never forced to train
            if r.get("emotion_control") or r["role"] == "control":
                self.assertEqual((j["fish_control"], j["teacher_ref"], j["arm"]), (r["text"], "d11-master", None))
            elif e["category"] == "none":
                self.assertEqual(j["arm"], "b")                             # events_arm
            elif not j.get("negative_control"):
                cell = fr["cells"][f"{e['category']}{e['level']}"]
                self.assertEqual((j["arm"], j["teacher_ref"]), (cell["arm"], cell["teacher_ref"]))
                self.assertEqual(j["fish_control"], emo_pilot.tagged(r, cell["arm"], self.tags))
        imp = [j for j in jobs if j.get("negative_control")]
        plain = collections.Counter(f"{r['emotion']['category']}{r['emotion']['level']}" for r in self.rows
                                    if r["role"] in ("cell", "ladder") and r["emotion"]["category"] != "none"
                                    and not r["emotion"].get("events"))
        self.assertEqual(len(imp), sum(min(2, n) * 2 for c, n in plain.items() if c != "fear3"))   # 2 texts x 2 voices
        self.assertFalse(any(j["emotion"].get("events") for j in imp))
        self.assertEqual(len({j["job_id"] for j in jobs}), len(jobs))
        bad = dict(fr, cells={k: v for k, v in fr["cells"].items() if k != "joy1"})
        with self.assertRaises(SystemExit):                                  # every cell needs a decision
            emo_pilot.batch(self.rows, self.tags, bad)


class DryRun(unittest.TestCase):
    def test_end_to_end(self):
        d = Path(tempfile.mkdtemp(prefix="dryrun-pilots-"))
        try:
            rows, variants = fake_pilot()
            write_jsonl(d / "pilot.jsonl", rows)
            write_jsonl(d / "variants.jsonl", variants)
            args = type("A", (), {"ja_pilot": str(d / "pilot.jsonl"), "ja_variants": str(d / "variants.jsonl"),
                                  "emo_seed": str(SEED), "emo_tags": str(TAGS), "out": str(d / "out")})
            rep = dryrun_pilots.run(args)
            self.assertEqual(rep["ja"]["teacher_dry_receipts"], 200)
            self.assertEqual(rep["ja"]["langs"], {"ja": 200})
            self.assertEqual(rep["emotion"]["renders"], 492)
            self.assertEqual(rep["emotion"]["teacher_dry_receipts"], 492)
            self.assertLessEqual(rep["emotion"]["pack_total"], 60)
            key = json.loads((d / "out" / "emo" / "pack" / "key-sealed.json").read_text(encoding="utf-8"))
            sheet = (d / "out" / "emo" / "pack" / "tracks.zh-CN.txt").read_text(encoding="utf-8")
            self.assertNotIn("accept", sheet)                     # verdicts stay sealed
            self.assertTrue(key["tracks"])
            self.assertEqual(len(key["nonce"]), 32)
            # review 2026-11-27: nothing read before listening names a blind or E track's job
            eidx_text = (d / "out" / "emo" / "pack" / "pack-index.json").read_text(encoding="utf-8")
            reveal = json.loads((d / "out" / "emo" / "pack" / "e-reveal.json").read_text(encoding="utf-8"))
            hidden = [t["job_id"] for t in key["tracks"].values()] + [r["job_id"] for r in reveal.values()]
            for jid in hidden:
                self.assertNotIn(jid, eidx_text)
                self.assertNotIn(jid, sheet)
            eidx = json.loads(eidx_text)
            jobs_e = {j["job_id"]: j for p in ("jobs-e1-stage1.jsonl", "jobs-e1-stage2.jsonl")
                      for j in map(json.loads, (d / "out" / "emo" / p).read_text(encoding="utf-8").splitlines())}
            ladder_texts = {jobs_e[x]["content"] for x in eidx["C"]}
            for t in key["tracks"].values():                      # no blind take shares a text with a labelled ladder
                self.assertNotIn(jobs_e[t["job_id"]]["content"], ladder_texts)
            blind_texts = [jobs_e[t["job_id"]]["content"] for t in key["tracks"].values()]
            self.assertEqual(len(blind_texts), len(set(blind_texts)))   # every blind text heard once (second review)
            for r in reveal.values():
                self.assertNotIn(jobs_e[r["job_id"]]["content"], blind_texts)
            jp = d / "out" / "ja" / "pack"
            jidx = json.loads((jp / "pack-index.json").read_text(encoding="utf-8"))
            jkey = json.loads((jp / "key-sealed-C.json").read_text(encoding="utf-8"))
            jtext = (jp / "pack-index.json").read_text(encoding="utf-8") + (jp / "pack-index.zh-CN.txt").read_text(encoding="utf-8")
            self.assertEqual(len(jidx["C"]["tracks"]), 2 * len(jkey["C"]))
            for t in jidx["C"]["tracks"]:
                self.assertEqual(set(t), {"track", "pair", "text", "audio_sha256"})
            for pair in jkey["C"].values():
                self.assertEqual(sorted(e["source"] for e in pair), ["base", "fish"])
                for e in pair:
                    self.assertNotIn(e["job_id"], jtext)
            self.assertNotIn("accept", jtext)                      # verdicts only after listening
            self.assertNotIn("reject", jtext)
            after = json.loads((jp / "qc-after-listening.json").read_text(encoding="utf-8"))
            self.assertEqual(set(after), {k for k in jidx if isinstance(jidx[k], dict) and k != "C" and jidx[k].get("tracks")}
                             - {"C_normalisation"})
        finally:
            shutil.rmtree(d, ignore_errors=True)


class BaseProbeResume(unittest.TestCase):
    """Review 2026-11-27: a rerun into the same folder keeps the first run's setup or stops (no torch needed: the
    checks come before the model load, which stops here for want of --base)."""

    def test_rerun_same_setup_only(self):
        import base_ja_probe
        import hashlib
        d = Path(tempfile.mkdtemp(prefix="base-probe-"))
        try:
            (d / "m.wav").write_bytes(b"RIFF-fake-master")
            (d / "m.json").write_text(json.dumps({"master_wav_sha256": hashlib.sha256(b"RIFF-fake-master").hexdigest()}))
            rows, _ = fake_pilot()
            write_jsonl(d / "jobs.jsonl", pilot_ja.jobs_for(rows, [])[1][:3])
            argv = ["--jobs", str(d / "jobs.jsonl"), "--out", str(d / "out"), "--master", str(d / "m.wav"),
                    "--master-meta", str(d / "m.json")]
            for _ in range(2):
                with self.assertRaises(SystemExit) as cm:
                    base_ja_probe.main(argv)
                self.assertIn("--base and --download-receipt are required", str(cm.exception.code))
            runs = (d / "out" / "receipts" / "worker-00.runs.jsonl").read_text(encoding="utf-8").splitlines()
            self.assertEqual(len(runs), 2)
            # second review: a torn last line is set aside, an earlier bad line stops the run
            jobs3 = pilot_ja.jobs_for(rows, [])[1][:3]
            (d / "out" / "audio").mkdir()
            (d / "out" / "audio" / "a.flac").write_bytes(b"flac")
            good = {"job_id": jobs3[0]["job_id"], "status": "GENERATED", "file": "a.flac",
                    "sha256": hashlib.sha256(b"flac").hexdigest()}
            gone = {"job_id": jobs3[1]["job_id"], "status": "GENERATED", "file": "missing.flac", "sha256": "0" * 64}
            rec = d / "out" / "receipts" / "worker-00.jsonl"
            rec.write_text(json.dumps(good) + "\n" + json.dumps(gone) + "\n" + '{"job_id": "half', encoding="utf-8")
            with self.assertRaises(SystemExit):
                base_ja_probe.main(argv)
            self.assertEqual(rec.read_text(encoding="utf-8").splitlines(), [json.dumps(good), json.dumps(gone)])
            self.assertTrue((d / "out" / "receipts" / "worker-00.torn.txt").exists())
            last = json.loads((d / "out" / "receipts" / "worker-00.runs.jsonl").read_text(encoding="utf-8").splitlines()[-1])
            self.assertEqual((last["already_done"], last["invalid_receipts"], last["torn_last_line"]),
                             (1, [jobs3[1]["job_id"]], True))
            rec.write_text("not json\n" + json.dumps(good) + "\n", encoding="utf-8")
            with self.assertRaises(SystemExit) as cm:
                base_ja_probe.main(argv)
            self.assertIn("only a torn last line", str(cm.exception.code))
            write_jsonl(d / "jobs.jsonl", pilot_ja.jobs_for(rows, [])[1][:4])           # other jobs: refused
            with self.assertRaises(SystemExit) as cm:
                base_ja_probe.main(argv)
            self.assertIn("differs from the first one", str(cm.exception.code))
        finally:
            shutil.rmtree(d, ignore_errors=True)


class Blinding(unittest.TestCase):
    """Review 2026-11-27: E, F and C take rendered takes whatever QC said; G still takes rejects only."""

    def test_packs_ignore_qc_except_g(self):
        rows, variants = fake_pilot()
        fish, base, _ = pilot_ja.jobs_for(rows, variants)
        files = {j["job_id"]: Path("x") for j in fish}
        base_files = {j["job_id"]: Path("y") for j in base}
        qc = {j["job_id"]: {"accept": False, "reject": ["Q-NUM"]} for j in fish}      # every Fish take rejected
        zh = [{"job_id": f"p1-zh-{c}-{k}", "category": c, "seconds": 3 + k}
              for c in ("daily_life", "code_mix_work", "explain_breath", "emotional_steady") for k in range(2)]
        packs, key = pilot_ja.choose(fish, base, qc, files, base_files, zh, rng=__import__("random").Random(1))
        self.assertEqual(len(packs["A"]), 12)
        self.assertEqual(len(packs["C"]), 6)
        self.assertEqual(len(packs["E"]), 8)
        self.assertEqual(len(packs["F"]), 4)
        self.assertEqual(len(packs["G"]), 8)
        qc_ok = {j["job_id"]: {"accept": True, "reject": []} for j in fish}
        packs2, _ = pilot_ja.choose(fish, base, qc_ok, files, base_files, zh, rng=__import__("random").Random(1))
        self.assertEqual({k: v for k, v in packs2.items() if k != "G"}, {k: v for k, v in packs.items() if k != "G"})
        self.assertEqual(packs2["G"], [])
        # second review 2026-11-27: G never replays a take of A-F (its index would give away an E or F verdict)
        flat = lambda k: {x for it in packs[k] for x in (it if isinstance(it, (list, tuple)) else [it])}
        for k in "ABCDEF":
            self.assertFalse(set(packs["G"]) & flat(k), k)
        self.assertEqual(pilot_ja.shortfall(packs), {})
        some = dict(list(files.items())[:20])
        self.assertTrue(pilot_ja.shortfall(pilot_ja.choose(fish, base, qc, some, base_files, zh,
                                                           rng=__import__("random").Random(1))[0]))


try:
    import numpy as np
    import scipy.signal  # noqa: F401
    import soundfile as sf
    DSP_MISSING = None
except ImportError as e:
    DSP_MISSING = f"{type(e).__name__}: {e}"


@unittest.skipIf(DSP_MISSING is not None, f"needs numpy, scipy and soundfile ({DSP_MISSING})")
class BlindCopy(unittest.TestCase):
    def test_take_under_400_ms_is_normalised(self):
        # a 2-mora backchannel (corpus-ja-v1 has two) can render under 400 ms; pack_sft measures it as one block
        import pack_sft
        sr = 44100
        x = 0.05 * np.sin(2 * np.pi * 220 * np.arange(int(0.25 * sr)) / sr)
        with tempfile.TemporaryDirectory() as d:
            src, dst = Path(d) / "a.wav", Path(d) / "out" / "a.wav"
            sf.write(str(src), x, sr)
            pilot_ja.blind_copy(src, dst)
            y, rate = sf.read(str(dst), dtype="float64")
        self.assertEqual(rate, pilot_ja.BLIND_SR)
        self.assertAlmostEqual(pack_sft.integrated_loudness(y, rate), pilot_ja.BLIND_LUFS, delta=0.2)
        self.assertLessEqual(pack_sft.true_peak_dbtp(y), -1.9)


if __name__ == "__main__":
    unittest.main()
