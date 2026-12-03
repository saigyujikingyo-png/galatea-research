"""CPU tests for pack_sft.py: BS.1770 calibration and gating, edge trims, static gain, the 24 kHz WAV, and prep end to
end on synthetic renders (numpy, scipy, soundfile, soxr; no torch, no real audio). Skipped when one is missing.

python -B -m unittest test_pack_sft -v
"""
import contextlib
import hashlib
import io
import json
import math
import os
import sys
import tempfile
import unittest
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parents[1] / "tools"))
try:
    import numpy as np
    import scipy.signal
    import soundfile as sf
    import soxr
    MISSING = None
except ImportError as e:
    MISSING = f"{type(e).__name__}: {e}"
import pack_sft as ps  # noqa: E402   (stdlib only at import time)
from zh_numnorm import normalize  # noqa: E402

needs_dsp = unittest.skipIf(MISSING is not None, f"needs numpy, scipy, soundfile and soxr ({MISSING})")

# ITU-R BS.1770-4 Table 1 and 2 coefficients at 48 kHz
PUBLISHED_48K = [([1.53512485958697, -2.69169618940638, 1.19839281085285], [1.0, -1.69065929318241, 0.73248077421585]),
                 ([1.0, -2.0, 1.0], [1.0, -1.99004745483398, 0.99007225036621])]


def tone(seconds, sr, rms_db, f=997.0):
    t = np.arange(int(round(seconds * sr))) / sr
    return math.sqrt(2) * 10 ** (rms_db / 20) * np.sin(2 * np.pi * f * t)


def silence(seconds, sr):
    return np.zeros(int(round(seconds * sr)))


def speechlike(seconds, sr, rms_db, f0=200.0):
    """Voiced-speech stand-in: harmonics with 1/k amplitudes under a syllable envelope that stays above 0.55 inside,
    10 ms onset and offset ramps, scaled to rms_db (RMS dBFS)."""
    t = np.arange(int(round(seconds * sr))) / sr
    y = sum(np.sin(2 * np.pi * k * f0 * t + 0.7 * k) / k for k in range(1, 13) if k * f0 < sr / 2 - 1000)
    y = y * (0.55 + 0.45 * np.sin(np.pi * 3.5 * t) ** 2) * np.clip(np.minimum(t, t[-1] - t) / 0.010, 0.0, 1.0)
    return y * 10 ** (rms_db / 20) / np.sqrt(np.mean(y ** 2))


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


@needs_dsp
class Loudness(unittest.TestCase):
    def test_997hz_calibration(self):
        for sr in (48000, 44100):
            for level in (-23.0, -33.0):
                got = ps.integrated_loudness(tone(10, sr, level), sr)
                self.assertAlmostEqual(got, level, delta=0.1, msg=(sr, level))

    def test_ebu_tech3341_cases_3_and_5_as_mono(self):
        # one-channel versions of EBU Tech 3341 cases 3 and 5 (RMS levels, so the expected value stays -23.0)
        sr = 48000
        case3 = np.concatenate([tone(10, sr, -36), tone(60, sr, -23), tone(10, sr, -36)])
        case5 = np.concatenate([tone(20, sr, -26), tone(20.1, sr, -20), tone(20, sr, -26)])
        for x in (case3, case5):
            self.assertAlmostEqual(ps.integrated_loudness(x, sr), -23.0, delta=0.1)

    def test_gating_ignores_digital_silence(self):
        for sr in (48000, 44100):
            x = tone(10, sr, -23)
            padded = np.concatenate([x, silence(10, sr)])
            self.assertAlmostEqual(ps.integrated_loudness(padded, sr), ps.integrated_loudness(x, sr), delta=0.2)

    def test_k_weighting_close_to_the_published_48k_filter(self):
        f = np.geomspace(20, 20000, 300)
        ours = np.ones(len(f), dtype=complex)
        published = np.ones(len(f), dtype=complex)
        for (b, a), (pb, pa) in zip(ps.k_weighting(48000), PUBLISHED_48K):
            ours *= scipy.signal.freqz(b, a, worN=f, fs=48000)[1]
            published *= scipy.signal.freqz(pb, pa, worN=f, fs=48000)[1]
        diff = 20 * np.log10(np.abs(ours)) - 20 * np.log10(np.abs(published))
        self.assertLess(float(np.max(np.abs(diff))), 0.05)    # RBJ design: about 0.04 dB under the published filter

    def test_short_clip_is_one_block_spanning_it(self):
        # the full run had accepted replies of 0.186-0.372 s at 44.1 kHz ("嗯", "对", "懂了", "等等")
        for sr in (48000, 44100, 24000):
            for seconds in (0.186, 0.3, 0.399):
                got = ps.integrated_loudness(tone(seconds, sr, -20), sr)
                self.assertAlmostEqual(got, -20.0, delta=0.15, msg=(sr, seconds))
        # at the boundary the one-block rule and the 400 ms block agree
        sr = 48000
        self.assertAlmostEqual(ps.integrated_loudness(tone(0.3999, sr, -20), sr),
                               ps.integrated_loudness(tone(0.4, sr, -20), sr), delta=0.01)

    def test_silent_or_empty_is_an_error(self):
        for x in (silence(2, 48000), silence(0.3, 48000), np.zeros(0)):
            with self.assertRaises(ValueError):
                ps.integrated_loudness(x, 48000)

    def test_short_clip_normalised_and_flagged(self):
        for sr in (44100, 24000):
            pcm, rec = ps.process_clip(speechlike(0.25, sr, -30), sr)
            self.assertTrue(rec["short_block"])
            self.assertAlmostEqual(rec["level"]["after_lufs"], -26.0, delta=0.1)
            self.assertLessEqual(rec["level"]["true_peak_dbtp"], -2.0)
        pcm, rec = ps.process_clip(speechlike(1.5, 44100, -30), 44100)
        self.assertFalse(rec["short_block"])


@needs_dsp
class Trim(unittest.TestCase):
    def test_long_edges_cut_inside_silence(self):
        sr = 44100
        x = np.concatenate([silence(0.5, sr), tone(1.0, sr, -20), silence(0.6, sr)])
        t0, t1 = int(0.5 * sr), int(1.5 * sr)
        a, b, info = ps.speech_trim(x, sr, ps.integrated_loudness(x, sr))
        self.assertAlmostEqual(info["head_kept_s"], 0.12, delta=0.011)
        self.assertAlmostEqual(info["tail_kept_s"], 0.20, delta=0.011)
        self.assertAlmostEqual((t0 - a) / sr, 0.12, delta=0.011)        # silence really left before the tone
        self.assertAlmostEqual((b - t1) / sr, 0.20, delta=0.011)        # and after it
        self.assertEqual(info["head_removed_s"], a / sr)
        self.assertEqual(info["tail_removed_s"], (len(x) - b) / sr)
        np.testing.assert_array_equal(x[a:b][t0 - a:t1 - a], x[t0:t1])  # every tone sample intact
        self.assertFalse(np.any(x[:a]) or np.any(x[b:]))                # only silence removed

    def test_short_edges_kept_whole(self):
        sr = 44100
        x = np.concatenate([silence(0.05, sr), tone(1.0, sr, -20), silence(0.15, sr)])
        a, b, info = ps.speech_trim(x, sr, ps.integrated_loudness(x, sr))
        self.assertEqual((a, b), (0, len(x)))
        self.assertEqual((info["head_removed_s"], info["tail_removed_s"]), (0.0, 0.0))

    def test_noise_floor_and_off_grid_onset(self):
        sr = 48000
        t0 = int(round(0.4373 * sr))
        speech = speechlike(1.3, sr, -24)
        x = np.concatenate([silence(0.4373, sr), speech, silence(0.8111, sr)])
        x = x + np.random.default_rng(7).standard_normal(len(x)) * 10 ** (-85 / 20)
        a, b, info = ps.speech_trim(x, sr, ps.integrated_loudness(x, sr))
        self.assertLess(a, t0)
        self.assertGreater(b, t0 + len(speech))
        self.assertGreater(info["head_removed_s"], 0.25)
        self.assertGreater(info["tail_removed_s"], 0.55)
        self.assertAlmostEqual(info["head_kept_s"], 0.12, delta=0.5 / sr)
        self.assertAlmostEqual(info["tail_kept_s"], 0.20, delta=0.5 / sr)


@needs_dsp
class Gain(unittest.TestCase):
    def test_level_target_when_the_peak_allows(self):
        sr = 44100
        x = np.concatenate([silence(0.3, sr), tone(3.0, sr, -18), silence(0.3, sr)])
        pcm, rec = ps.process_clip(x, sr)
        lev = rec["level"]
        self.assertFalse(lev["tp_limited"])
        before = ps.integrated_loudness(x, sr)      # about -18.45: the partial edge blocks pass the relative gate
        self.assertAlmostEqual(lev["before_lufs"], before, places=4)
        a, b, _ = ps.speech_trim(x, sr, before)
        basis = ps.integrated_loudness(soxr.resample(x[a:b], sr, 24000, quality="VHQ"), 24000)
        self.assertAlmostEqual(lev["gain_db"], -26.0 - basis, delta=1e-3)
        self.assertAlmostEqual(lev["after_lufs"], -26.0, delta=0.1)
        self.assertAlmostEqual(ps.integrated_loudness(pcm / 32768.0, 24000), -26.0, delta=0.1)
        self.assertLessEqual(lev["true_peak_dbtp"], -2.0)
        self.assertEqual(lev["ref"], ps.LEVEL_REF)

    def test_click_train_is_peak_limited(self):
        sr = 44100
        x = silence(1.6, sr)
        x[int(0.3 * sr):int(1.3 * sr):int(0.05 * sr)] = 0.9           # 20 single-sample clicks
        pcm, rec = ps.process_clip(x, sr)
        lev = rec["level"]
        self.assertTrue(lev["tp_limited"])
        self.assertLessEqual(lev["true_peak_dbtp"], -2.0)
        self.assertLessEqual(ps.true_peak_dbtp(pcm / 32768.0), -2.0)
        self.assertLess(lev["after_lufs"], -26.0)


@needs_dsp
class Resample(unittest.TestCase):
    def test_wav_is_24k_16bit_with_the_trimmed_length(self):
        with tempfile.TemporaryDirectory() as d:
            d, sr = Path(d), 44100
            x = np.concatenate([silence(0.5, sr), speechlike(1.7, sr, -22), silence(0.7, sr)])
            flac = d / "c.flac"
            sf.write(flac, x, sr, format="FLAC", subtype="PCM_24")
            task = {"job_id": "c", "flac": str(flac), "flac_sha256": sha(flac), "sample_rate": sr, "wav": str(d / "c.wav")}
            r = ps._prep_one(task)
            self.assertNotIn("error", r)
            info = sf.info(str(d / "c.wav"))
            self.assertEqual((info.samplerate, info.subtype, info.channels), (24000, "PCM_16", 1))
            y, _ = sf.read(str(flac), dtype="float64")
            a, b, _ = ps.speech_trim(y, sr, ps.integrated_loudness(y, sr))
            self.assertAlmostEqual(info.frames / 24000, (b - a) / sr, delta=0.001)
            self.assertAlmostEqual(r["rec"]["seconds_24k"], info.frames / 24000, places=6)
            self.assertEqual(r["wav_sha256"], sha(d / "c.wav"))
            back, _ = sf.read(str(d / "c.wav"), dtype="float64")
            self.assertLess(float(np.max(np.abs(back))), 1.0)
            self.assertIn("error", ps._prep_one(dict(task, flac_sha256="0" * 64)))   # receipt hash must match
            self.assertIn("error", ps._prep_one(dict(task, sample_rate=48000)))      # and so must the rate


CLIPS = [  # job_id, split, accept, text, head s, speech s, tail s, RMS dB
    ("R001-s17", "train", True, "延迟大概 120 毫秒，基本听不出来。", 0.45, 1.3, 0.70, -21.0),
    ("R002-s17", "dev", True, "这版 config 里学习率调到 1e-4，你确认下有没有写错。", 0.30, 1.6, 0.35, -24.0),
    ("R003-s29", "test", True, "先喝 2 杯水，再看第 2 页。", 0.08, 1.1, 0.50, -19.0),
    ("R004-s29", "train", False, "这本书前半本有点闷。", 0.40, 1.0, 0.40, -22.0),
    ("R005-s17", "style_holdout", True, "好，陪你坐一会儿。", 0.60, 0.9, 0.90, -23.0),
]
LINE_KEYS = ["audio", "text", "ref_audio", "style", "job_id", "row_id", "teacher_ref", "split", "lang", "level", "trim",
             "seconds_24k"]


def write_jsonl(p, rows):
    Path(p).write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8")


def build(d):
    """Synthetic render directory (44.1 kHz PCM_24 FLAC, receipts in two worker files), jobs, QC, labels, master."""
    sr = 44100
    (d / "render" / "audio").mkdir(parents=True)
    (d / "render" / "receipts").mkdir()
    jobs, receipts, qc, labels = [], [], [], []
    for i, (jid, split, accept, text, head, speech, tail, level) in enumerate(CLIPS):
        x = np.concatenate([silence(head, sr), speechlike(speech, sr, level, f0=180.0 + 20 * i), silence(tail, sr)])
        x = x + np.random.default_rng(i).standard_normal(len(x)) * 10 ** (-80 / 20)
        p = d / "render" / "audio" / f"{jid}.flac"
        sf.write(p, x, sr, format="FLAC", subtype="PCM_24")
        ref, row, seed = ("d11-master" if i % 2 == 0 else "c1-curious_light"), jid.split("-")[0], int(jid.split("-s")[1])
        jobs.append({"job_id": jid, "row_id": row, "seed": seed, "fish_control": text, "content": text, "lang": "zh",
                     "teacher_ref": ref, "split": split})
        receipts.append({"job_id": jid, "seed": seed, "rendered_text_sha256": hashlib.sha256(normalize(text).encode("utf-8")).hexdigest(),
                         "teacher_ref": ref, "status": "GENERATED", "sample_rate": sr, "file": p.name, "sha256": sha(p)})
        qc.append({"job_id": jid, "accept": accept, "reject": [] if accept else ["Q2:ter"], "flag": []})
        if accept:
            labels.append({"job_id": jid, "row_id": row, "teacher_ref": ref, "imputed": [],
                           "style": [round(0.1 * i - 0.2, 4), -0.3462, 0.2686, 1.0 if i == 0 else -0.1303]})
    receipts.append({"job_id": "R009-s17", "status": "ERROR", "error": "RuntimeError: x"})   # not in QC: ignored
    write_jsonl(d / "render" / "receipts" / "worker-00.jsonl", receipts[0::2])
    write_jsonl(d / "render" / "receipts" / "worker-01.jsonl", receipts[1::2])
    write_jsonl(d / "jobs.jsonl", jobs)
    write_jsonl(d / "qc.jsonl", qc)
    write_jsonl(d / "labels.jsonl", labels)
    sf.write(d / "master.wav", np.concatenate([speechlike(2.0, 24000, -24), silence(0.1, 24000)]), 24000, subtype="PCM_16")
    return {"jobs": d / "jobs.jsonl", "qc": d / "qc.jsonl", "labels": d / "labels.jsonl", "render": d / "render",
            "master": d / "master.wav"}


def prep(paths, out, procs=1):
    argv = ["prep", "--out", str(out), "--procs", str(procs)]
    for k in ("jobs", "qc", "labels", "render", "master"):
        argv += [f"--{k}", str(paths[k])]
    so, se = io.StringIO(), io.StringIO()
    with contextlib.redirect_stdout(so), contextlib.redirect_stderr(se):
        rc = ps.main(argv)
    return rc, so.getvalue(), se.getvalue()


def read_lines(p):
    return [json.loads(l) for l in Path(p).read_text(encoding="utf-8").splitlines() if l.strip()]


@needs_dsp
class EndToEnd(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.d = Path(self._tmp.name)
        self.paths = build(self.d)

    def tearDown(self):
        self._tmp.cleanup()

    def refused(self, out, *needles):
        so, se = io.StringIO(), io.StringIO()
        with self.assertRaises(SystemExit) as cm, contextlib.redirect_stdout(so), contextlib.redirect_stderr(se):
            prep(self.paths, out)
        msg = str(cm.exception.code)
        for n in needles:
            self.assertIn(n, msg)
        for name in ps.PREP_FILES + (ps.MANIFEST,):
            self.assertFalse((Path(out) / name).exists(), name)
        return msg

    def test_routing_lines_and_manifest(self):
        out = self.d / "out"
        rc, stdout, stderr = prep(self.paths, out)
        self.assertEqual(rc, 0)
        self.assertIn("WARNING", stderr)                   # a synthetic master is not the lock's master
        files = {n: read_lines(out / n) for n in ps.PREP_FILES}
        self.assertEqual([l["job_id"] for l in files["train.prep.jsonl"]], ["R001-s17"])
        self.assertEqual([l["job_id"] for l in files["dev.prep.jsonl"]], ["R002-s17"])
        self.assertEqual([l["job_id"] for l in files["eval.prep.jsonl"]], ["R003-s29", "R005-s17"])   # QC order
        self.assertFalse((out / "wav24k" / "R004-s29.wav").exists())                                    # rejected
        jobs = {j["job_id"]: j for j in read_lines(self.paths["jobs"])}
        labels = {l["job_id"]: l for l in read_lines(self.paths["labels"])}
        for line in (l for ls in files.values() for l in ls):
            jid = line["job_id"]
            self.assertEqual(list(line), LINE_KEYS)       # no "language" (training uses Auto), no audio_codes yet
            self.assertEqual(line["text"], normalize(jobs[jid]["fish_control"]))
            self.assertEqual(line["style"], labels[jid]["style"])
            self.assertEqual(line["ref_audio"], os.path.abspath(self.paths["master"]))
            self.assertEqual((line["row_id"], line["teacher_ref"], line["split"], line["lang"]),
                             (jobs[jid]["row_id"], jobs[jid]["teacher_ref"], jobs[jid]["split"], "zh"))
            self.assertTrue(os.path.isabs(line["audio"]))
            info = sf.info(line["audio"])
            self.assertEqual((info.samplerate, info.subtype), (24000, "PCM_16"))
            self.assertAlmostEqual(line["seconds_24k"], info.frames / 24000, places=6)
            lev = line["level"]
            self.assertEqual(set(lev), {"ref", "before_lufs", "after_lufs", "true_peak_dbtp", "gain_db", "tp_limited"})
            self.assertLessEqual(lev["true_peak_dbtp"], -2.0)
            if not lev["tp_limited"]:
                self.assertAlmostEqual(lev["after_lufs"], -26.0, delta=0.1)
            self.assertEqual(set(line["trim"]), {"head_removed_s", "tail_removed_s", "head_kept_s", "tail_kept_s"})
            self.assertLessEqual(line["trim"]["head_kept_s"], 0.12 + 1e-9)
            self.assertLessEqual(line["trim"]["tail_kept_s"], 0.20 + 1e-9)
        self.assertEqual(files["train.prep.jsonl"][0]["text"], "延迟大概一百二十毫秒，基本听不出来。")
        self.assertGreater(files["train.prep.jsonl"][0]["trim"]["head_removed_s"], 0.2)
        self.assertEqual(files["eval.prep.jsonl"][0]["trim"]["head_removed_s"], 0.0)   # 0.08 s head kept whole

        m = json.loads((out / "pack-manifest.json").read_text(encoding="utf-8"))
        self.assertEqual(m["counts"]["per_file"], {"train.prep.jsonl": 1, "dev.prep.jsonl": 1, "eval.prep.jsonl": 2})
        self.assertEqual(m["counts"]["per_split"], {"dev": 1, "style_holdout": 1, "test": 1, "train": 1})
        self.assertEqual(m["counts"]["per_teacher_ref"], {"c1-curious_light": 1, "d11-master": 3})
        self.assertEqual((m["counts"]["qc_rows"], m["counts"]["qc_accepted"]), (5, 4))
        self.assertEqual(m["outputs_sha256"], {n: sha(out / n) for n in ps.PREP_FILES})
        self.assertEqual(m["inputs_sha256"]["jobs"], sha(self.paths["jobs"]))
        self.assertEqual(m["inputs_sha256"]["receipts"], {p.name: sha(p) for p in sorted((self.paths["render"] / "receipts").glob("*.jsonl"))})
        self.assertEqual(m["code_sha256"]["pack_sft.py"]["sha256"], sha(ps.__file__))
        self.assertFalse(m["master"]["matches_lock"])
        self.assertEqual(len(m["clip_hashes"]["lines"]), 4)
        for k in ("head_removed_s", "tail_removed_s", "gain_db"):
            self.assertEqual(set(m["distributions"][k]) >= {"median", "p95"}, True)
        self.assertEqual(m["tp_limited"], sum(l["level"]["tp_limited"] for ls in files.values() for l in ls))
        self.assertGreater(m["seconds"]["before"], m["seconds"]["after"])
        self.assertEqual(json.loads(stdout)["lines"], 4)

    def test_same_output_with_two_processes(self):
        o1, o2 = self.d / "o1", self.d / "o2"
        self.assertEqual(prep(self.paths, o1, procs=1)[0], 0)
        self.assertEqual(prep(self.paths, o2, procs=2)[0], 0)
        for n in ps.PREP_FILES:
            a, b = read_lines(o1 / n), read_lines(o2 / n)
            for x, y in zip(a, b):
                self.assertEqual(Path(x.pop("audio")).name, Path(y.pop("audio")).name)
            self.assertEqual(a, b)
        for w in (o1 / "wav24k").glob("*.wav"):
            self.assertEqual(w.read_bytes(), (o2 / "wav24k" / w.name).read_bytes())
        m1, m2 = (json.loads((o / "pack-manifest.json").read_text(encoding="utf-8")) for o in (o1, o2))
        self.assertEqual(m1["clip_hashes"], m2["clip_hashes"])

    def test_refuses_to_overwrite(self):
        out = self.d / "out"
        self.assertEqual(prep(self.paths, out)[0], 0)
        before = {n: sha(out / n) for n in ps.PREP_FILES}
        with self.assertRaises(SystemExit) as cm:
            prep(self.paths, out)
        self.assertIn("never overwritten", str(cm.exception.code))
        self.assertEqual(before, {n: sha(out / n) for n in ps.PREP_FILES})
        (out / "pack-manifest.json").unlink()
        (out / "dev.prep.jsonl").unlink()
        with self.assertRaises(SystemExit):                  # any single prep file is enough to refuse
            prep(self.paths, out)

    def test_missing_label_is_a_hard_error(self):
        labels = read_lines(self.paths["labels"])
        write_jsonl(self.paths["labels"], [l for l in labels if l["job_id"] != "R002-s17"])
        self.refused(self.d / "o", "no label line", "R002-s17")
        write_jsonl(self.paths["labels"], labels + [labels[0]])
        self.refused(self.d / "o", "more than one label line", "R001-s17")
        write_jsonl(self.paths["labels"], [dict(l, style=[1.2, 0, 0, 0]) if l["job_id"] == "R003-s29" else l for l in labels])
        self.refused(self.d / "o", "style outside [-1, 1]", "R003-s29")

    def test_text_hash_mismatch_is_a_hard_error(self):
        jobs = read_lines(self.paths["jobs"])
        write_jsonl(self.paths["jobs"], [dict(j, fish_control=j["fish_control"].replace("120", "150")) for j in jobs])
        msg = self.refused(self.d / "o", "normalised text hash differs from the receipt", "R001-s17")
        self.assertNotIn("R003-s29", msg)

    def test_missing_receipt_or_flac_is_a_hard_error(self):
        w0 = self.paths["render"] / "receipts" / "worker-00.jsonl"
        lines = read_lines(w0)
        write_jsonl(w0, [r for r in lines if r["job_id"] != "R003-s29"])
        self.refused(self.d / "o", "no GENERATED receipt", "R003-s29")
        write_jsonl(w0, lines)
        (self.paths["render"] / "audio" / "R005-s17.flac").rename(self.d / "moved.flac")
        self.refused(self.d / "o", "FLAC missing", "R005-s17")

    def test_changed_flac_fails_the_run(self):
        p = self.paths["render"] / "audio" / "R002-s17.flac"
        sf.write(p, speechlike(2.0, 44100, -20), 44100, format="FLAC", subtype="PCM_24")   # not what QC judged
        self.refused(self.d / "o", "FLAC sha256 differs from the receipt", "R002-s17")

    def test_rejected_rows_need_nothing(self):
        (self.paths["render"] / "audio" / "R004-s29.flac").unlink()
        self.assertEqual(prep(self.paths, self.d / "o")[0], 0)
        write_jsonl(self.paths["qc"], [dict(q, accept=False) for q in read_lines(self.paths["qc"])])
        self.refused(self.d / "o2", "no accepted clip")       # an empty pack is an error, not three empty files


class PlanLanguages(unittest.TestCase):
    """plan() alone (stdlib): text routing by job lang, the legacy English exclusion and the emotion refusal
    (review 2026-11-27). The FLACs are placeholders: plan() only checks that they exist."""

    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.render = Path(self._tmp.name) / "render"
        (self.render / "audio").mkdir(parents=True)

    def tearDown(self):
        self._tmp.cleanup()

    def case(self, jid, text, lang, rendered, **extra):
        (self.render / "audio" / f"{jid}.flac").write_bytes(b"x")
        job = {"job_id": jid, "row_id": jid.split("-")[0], "fish_control": text, "lang": lang, "teacher_ref": "d11-master",
               "split": "train", **extra}
        rec = {"job_id": jid, "status": "GENERATED", "teacher_ref": "d11-master", "file": f"{jid}.flac", "sample_rate": 44100,
               "sha256": "0" * 64, "rendered_text_sha256": ps.sha_text(rendered)}
        lab = {"job_id": jid, "row_id": job["row_id"], "teacher_ref": "d11-master", "style": [0.0, 0.0, 0.0, 0.0]}
        return job, rec, lab

    def run_plan(self, cases):
        jobs, recs, labs = zip(*cases)
        qc = [{"job_id": j["job_id"], "accept": True} for j in jobs]
        return ps.plan(list(jobs), qc, list(labs), {r["job_id"]: [r] for r in recs}, self.render)

    def test_routing_legacy_and_refusals(self):
        import textnorm
        en = "It took 120 ms."                    # the old rule read it as "It took 一百二十 ms."
        self.assertNotEqual(normalize(en), en)
        cases = [self.case("E1-s17", en, "en", en),                                   # English keeps its digits
                 self.case("E2-s17", en, "en", normalize(en)),                        # rendered under the old rule
                 self.case("J1-s17", "10:30から会議。", "ja", textnorm.normalize("10:30から会議。", "ja")),
                 self.case("Z1-s17", "延迟120毫秒。", "zh", normalize("延迟120毫秒。")),
                 self.case("X1-s17", "好。", "jp", "好。"),
                 self.case("M1-s17", "[sad] 好。", "zh", normalize("[sad] 好。"), category="emotion",
                           emotion={"category": "sad", "level": 2})]
        items, problems, unused, excluded = self.run_plan(cases)
        self.assertEqual([it["job_id"] for it in items], ["E1-s17", "J1-s17", "Z1-s17"])
        self.assertEqual(items[0]["text"], en)
        self.assertEqual(items[1]["text"], "じゅうじさんじゅっぷんから会議。")             # ja_numnorm v1
        self.assertEqual(excluded, {"legacy_en_digits": ["E2-s17"]})
        self.assertEqual(problems["unknown lang 'jp'"], ["X1-s17"])
        self.assertEqual([k for k, v in problems.items() if v == ["M1-s17"]],
                         ["emotion job (Fish tags would enter the student text; emotion clips get their own pack)"])
        self.assertNotIn("E2-s17", sum(problems.values(), []))

    def test_other_english_mismatch_is_still_a_problem(self):
        _, problems, _, excluded = self.run_plan([self.case("E3-s17", "Take 3 steps.", "en", "Take 4 steps.")])
        self.assertEqual(problems, {"normalised text hash differs from the receipt": ["E3-s17"]})
        self.assertEqual(excluded, {})

    def test_renders_before_the_readings_table_are_left_out(self):
        import textnorm
        zh = "README 写得太简略了。"                  # the readings table turns README into "Read me" (2026-11-27)
        en = "Check the README, it took 120 ms."
        self.assertEqual(textnorm.normalize(zh, "zh"), "Read me 写得太简略了。")
        cases = [self.case("Z2-s17", zh, "zh", normalize(zh)),                        # lock 1.3.0 front end
                 self.case("Z3-s17", zh, "zh", textnorm.numbers_only(zh, "zh")),      # number rules alone
                 self.case("Z4-s17", zh, "zh", textnorm.normalize(zh, "zh")),         # the current front end
                 self.case("E4-s17", en, "en", normalize(en)),                        # digits read as Chinese, 1.3.0
                 self.case("E5-s17", en, "en", textnorm.numbers_only(en, "en"))]      # digits kept, no readings yet
        items, problems, _, excluded = self.run_plan(cases)
        self.assertEqual([it["job_id"] for it in items], ["Z4-s17"])
        self.assertEqual(items[0]["text"], "Read me 写得太简略了。")
        self.assertEqual(excluded, {"legacy_frontend": ["Z2-s17", "Z3-s17", "E5-s17"], "legacy_en_digits": ["E4-s17"]})
        self.assertEqual(problems, {})
        jobs, recs, labs = zip(*cases)                 # --no-legacy: a render with the current front end only
        qc = [{"job_id": j["job_id"], "accept": True} for j in jobs]
        items, problems, _, excluded = ps.plan(list(jobs), qc, list(labs), {r["job_id"]: [r] for r in recs}, self.render,
                                               allow_legacy=False)
        self.assertEqual([it["job_id"] for it in items], ["Z4-s17"])
        self.assertEqual(excluded, {})
        self.assertEqual(sorted(sum(problems.values(), [])), ["E4-s17", "E5-s17", "Z2-s17", "Z3-s17"])


class Codes(unittest.TestCase):
    def test_checks_come_before_torch(self):
        with tempfile.TemporaryDirectory() as d:
            d = Path(d)
            (d / "out.jsonl").write_text("", encoding="utf-8")
            (d / "p.jsonl").write_text(json.dumps({"job_id": "a", "audio": str(d / "a.wav"), "audio_codes": [[1]]}) + "\n",
                                       encoding="utf-8")
            base = ["codes", "--prep", str(d / "p.jsonl"), "--tokenizer-model", str(d), "--device", "cpu"]
            with self.assertRaises(SystemExit) as cm:
                ps.main(base + ["--out", str(d / "out.jsonl")])
            self.assertIn("never overwritten", str(cm.exception.code))
            with self.assertRaises(SystemExit) as cm:
                ps.main(base + ["--out", str(d / "new.jsonl")])
            self.assertIn("already have audio_codes", str(cm.exception.code))
            self.assertFalse((d / "new.jsonl").exists())


if __name__ == "__main__":
    unittest.main()
