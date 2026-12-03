"""SFT pack for the student (Qwen3-TTS-12Hz-1.7B): accepted teacher clips -> training lines, then 12 Hz codes.

  prep   stdlib + numpy + scipy + soundfile + soxr, no torch. For every QC row with accept true, in QC file order:
           inputs  exactly one label line with a usable style (a list of 4 finite numbers in [-1, 1]; row_id and
                   teacher_ref as in the job), exactly one GENERATED receipt (file, sample_rate, sha256 and
                   rendered_text_sha256 present; teacher_ref as in the job), its FLAC with that sha256 and rate, a
                   known split, a known lang, no emotion request, and text = textnorm.normalize(job fish_control,
                   job lang) hashing to the receipt's rendered_text_sha256. Any gap is a hard error listing the job
                   ids (QC passed these clips, so nothing is skipped silently): file checks stop the run before any
                   audio is processed; the FLAC hash and rate are checked while processing. No prep file or manifest
                   is written unless every clip passes.
           legacy  the exceptions, left out on purpose, listed and counted in the manifest (excluded.<reason>) so the
                   lines can be rendered again: legacy_en_digits, an English clip whose receipt hash equals the text
                   of the rule before 2026-11-26 (zh_numnorm on every line, so its digits were read as Chinese numbers,
                   such as corpus v1.1 S04107 in the first H200 run; QC v1.2 passed it because both sides were
                   converted the same way); legacy_frontend, a clip rendered before textnorm's readings table and
                   non-speech rule (lock 1.3.0 or textnorm.numbers_only) whose text those two changed (README ->
                   Read me, 2026-11-27).
           emotion jobs (an emotion request or category emotion) are refused: their fish_control carries the Fish
                   tags, which never enter the student text (STYLE-SPACE draft 11.3); they get their own pack.
           level   ITU-R BS.1770-4 integrated loudness, own implementation (METRICS C3 substitute, level.ref):
                   K-weighting = RBJ-cookbook high shelf (+4 dB, Q 1/sqrt(2), 1500 Hz) then high pass (Q 0.5, 38 Hz),
                   coefficients computed for the file's rate, scipy lfilter; 400 ms blocks, 75 % overlap; gates
                   -70 LKFS and -10 LU; L = -0.691 + 10 log10(mean power of the gated blocks). Mono (channels averaged).
                   A clip shorter than one 400 ms block (BS.1770 defines no block there; short replies such as a
                   0.19 s "嗯" in the full run) is one block spanning the whole clip, gated like any block; the
                   manifest lists these clips under short_clips.
           span    METRICS C4 with L standing in for the P.56 level: RMS dBFS in 20 ms frames every 10 ms (the last
                   frame ends at the last sample); silent below L - 35 dB; the first and last non-silent frames bound
                   the speech.
           trim    lock post_processing.allowed only: cuts at sample indices inside the edge silence, no fades; at
                   most 0.120 s kept before the first speech frame, 0.200 s after the last (less is kept as it is).
           gain    one static gain = min(-26 - L', -2 - TP'), L' and TP' (20 log10 max|resample_poly(x, 4, 1)|)
                   measured on the trimmed clip after soxr VHQ resampling to 24 kHz, i.e. on the audio the student
                   gets (gain and resampling are both linear, so their order does not change the result). When 16-bit
                   rounding lifts the true peak above -2 dBTP, that one gain is lowered by the excess + QUANT_GUARD_DB.
           output  <out>/wav24k/<job_id>.wav (16-bit PCM, mono, 24 kHz); split train -> train.prep.jsonl, dev ->
                   dev.prep.jsonl, test and style_holdout -> eval.prep.jsonl (never train); pack-manifest.json.
                   A prep file or manifest already in --out is never overwritten. --procs worker processes; the
                   output does not depend on their number.
  codes  student environment (torch + qwen_tts): adds audio_codes to every prep line exactly as the upstream Qwen3-TTS
         finetuning/prepare_data.py at 022e286b does (Qwen3TTSTokenizer.encode on batches of 32 audio paths).

A prep line: {audio, text, ref_audio (the --master file, on every line), style, job_id, row_id, teacher_ref, split,
lang, level {ref, before_lufs, after_lufs, true_peak_dbtp, gain_db, tp_limited}, trim {head_removed_s,
tail_removed_s, head_kept_s, tail_kept_s}, seconds_24k}. There is no "language" key, so training uses the default
Auto, as inference does. before_lufs is L of the clip as rendered; after_lufs and true_peak_dbtp are measured on the
written 16-bit samples.

usage:
  python pack_sft.py prep  --jobs JOBS --qc QC_JSONL --labels LABELS --render DIR --master WAV --out DIR [--procs N] [--no-legacy]
  python pack_sft.py codes --prep PREP_JSONL --tokenizer-model DIR --device cuda:0 --out OUT_JSONL [--batch 32]
"""
import argparse
import collections
import hashlib
import io
import json
import math
import os
import platform
import re
import sys
import wave
from pathlib import Path

VA = Path(__file__).resolve().parents[2]          # research/voice-aesthetics
sys.path.insert(0, str(VA / "tools"))
import textnorm  # noqa: E402
import zh_numnorm  # noqa: E402   (the rule before 2026-11-26, for the legacy English check only)

SCHEMA = "galatea.voice-distill.sft-pack/1"
LEVEL_REF = "BS.1770-4 gated (own implementation; METRICS C3 substitute)"
K_SHELF = {"fc_hz": 1500.0, "gain_db": 4.0, "q": 1 / math.sqrt(2)}     # stage 1, RBJ high shelf
K_HIGHPASS = {"fc_hz": 38.0, "q": 0.5}                                 # stage 2, RBJ high pass
BLOCK_S, BLOCK_OVERLAP = 0.400, 0.75
ABS_GATE_LKFS, REL_GATE_LU, LOUDNESS_OFFSET_DB = -70.0, -10.0, -0.691
SHORT_CLIP_RULE = "a clip shorter than one 400 ms block is one block spanning the whole clip, gated like any block"
FRAME_S, HOP_S, SILENT_BELOW_DB = 0.020, 0.010, 35.0
HEAD_KEEP_S, TAIL_KEEP_S = 0.120, 0.200
TARGET_DB, TP_MAX_DBTP, TP_OVERSAMPLE = -26.0, -2.0, 4
QUANT_GUARD_DB = 0.001
OUT_SR, SOXR_QUALITY, PCM16_SCALE = 24000, "VHQ", 32768.0
SPLIT_FILE = {"train": "train.prep.jsonl", "dev": "dev.prep.jsonl", "test": "eval.prep.jsonl",
              "style_holdout": "eval.prep.jsonl"}
PREP_FILES = ("train.prep.jsonl", "dev.prep.jsonl", "eval.prep.jsonl")
MANIFEST, WAV_DIR = "pack-manifest.json", "wav24k"
STYLE_DIM = 4
SAFE_NAME = re.compile(r"[A-Za-z0-9][A-Za-z0-9._-]*")
RECEIPT_KEYS = ("file", "sample_rate", "sha256", "rendered_text_sha256")


def sha_bytes(b):
    return hashlib.sha256(b).hexdigest()


def sha_text(t):
    return sha_bytes(t.encode("utf-8"))


def sha_file(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def code_sha(p):
    raw = Path(p).read_bytes()
    return {"sha256": sha_bytes(raw), "sha256_lf": sha_bytes(raw.replace(b"\r\n", b"\n"))}


def read_jsonl(p):
    return [json.loads(l) for l in Path(p).read_text(encoding="utf-8").splitlines() if l.strip()]


def jsonl_bytes(rows):
    return "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows).encode("utf-8")


# ---------------------------------------------------------------- signal (numpy, scipy, soxr imported on use)
def k_weighting(sr):
    """BS.1770-4 K-weighting at rate sr as two normalised biquads [(b, a), (b, a)] from the RBJ cookbook formulas."""
    import numpy as np
    A = 10 ** (K_SHELF["gain_db"] / 40.0)
    w0 = 2 * math.pi * K_SHELF["fc_hz"] / sr
    cw, s2a = math.cos(w0), 2 * math.sqrt(A) * math.sin(w0) / (2 * K_SHELF["q"])
    b1 = (A * ((A + 1) + (A - 1) * cw + s2a), -2 * A * ((A - 1) + (A + 1) * cw), A * ((A + 1) + (A - 1) * cw - s2a))
    a1 = ((A + 1) - (A - 1) * cw + s2a, 2 * ((A - 1) - (A + 1) * cw), (A + 1) - (A - 1) * cw - s2a)
    w0 = 2 * math.pi * K_HIGHPASS["fc_hz"] / sr
    cw, alpha = math.cos(w0), math.sin(w0) / (2 * K_HIGHPASS["q"])
    b2 = ((1 + cw) / 2, -(1 + cw), (1 + cw) / 2)
    a2 = (1 + alpha, -2 * cw, 1 - alpha)
    return [(np.array(b) / a[0], np.array(a) / a[0]) for b, a in ((b1, a1), (b2, a2))]


def block_powers(x, sr):
    """Mean square of the K-weighted mono signal in 400 ms blocks every 100 ms (BS.1770-4 z_j). A clip shorter than one
    block gives one block spanning the whole clip (SHORT_CLIP_RULE); empty only for an empty clip."""
    import numpy as np
    from scipy.signal import lfilter
    y = np.asarray(x, dtype=np.float64)
    for b, a in k_weighting(sr):
        y = lfilter(b, a, y)
    block, step = int(round(BLOCK_S * sr)), int(round(BLOCK_S * (1 - BLOCK_OVERLAP) * sr))
    if len(y) < block:
        return np.array([float(np.mean(y * y))]) if len(y) else np.zeros(0)
    starts = np.arange(0, len(y) - block + 1, step)
    cs = np.concatenate(([0.0], np.cumsum(y * y)))
    return np.maximum(cs[starts + block] - cs[starts], 0.0) / block


def integrated_loudness(x, sr):
    """BS.1770-4 gated integrated loudness (LKFS) of a mono signal; raises when no block passes the absolute gate."""
    import numpy as np
    z = block_powers(x, sr)
    with np.errstate(divide="ignore"):
        lj = LOUDNESS_OFFSET_DB + 10 * np.log10(z)
    g_abs = lj > ABS_GATE_LKFS
    if not g_abs.any():
        raise ValueError("no block above the absolute gate (silent or empty clip)")
    rel = LOUDNESS_OFFSET_DB + 10 * math.log10(float(np.mean(z[g_abs]))) + REL_GATE_LU
    return LOUDNESS_OFFSET_DB + 10 * math.log10(float(np.mean(z[g_abs & (lj > rel)])))


def true_peak_dbtp(x):
    """20 log10 max|x| after 4x oversampling with scipy.signal.resample_poly(x, 4, 1)."""
    import numpy as np
    from scipy.signal import resample_poly
    peak = float(np.max(np.abs(resample_poly(np.asarray(x, dtype=np.float64), TP_OVERSAMPLE, 1)))) if len(x) else 0.0
    if not peak > 0:
        raise ValueError("no true peak: the signal is digital silence")
    return 20 * math.log10(peak)


def frame_levels_db(x, sr):
    """RMS level in dBFS (10 log10 mean square) of 20 ms frames starting every 10 ms; the last frame is cut at the
    last sample, so every sample lies in a frame. Returns (levels, starts, ends) with ends exclusive."""
    import numpy as np
    n, win, hop = len(x), int(round(FRAME_S * sr)), int(round(HOP_S * sr))
    count = 1 + max(0, -(-(n - win) // hop))
    starts = np.arange(count, dtype=np.int64) * hop
    ends = np.minimum(starts + win, n)
    cs = np.concatenate(([0.0], np.cumsum(np.square(np.asarray(x, dtype=np.float64)))))
    with np.errstate(divide="ignore"):
        return 10 * np.log10(np.maximum(cs[ends] - cs[starts], 0.0) / (ends - starts)), starts, ends


def speech_trim(x, sr, level_db):
    """Edge trims for a clip whose BS.1770 level is level_db: (a, b, info), keep x[a:b]. Cuts lie only inside the
    silence before the first and after the last non-silent frame (frame level >= level_db - 35 dB)."""
    import numpy as np
    lev, starts, ends = frame_levels_db(x, sr)
    speech = np.flatnonzero(lev >= level_db - SILENT_BELOW_DB)
    if speech.size == 0:
        raise ValueError("no frame within 35 dB of the clip level")
    n, s0, s1 = len(x), int(starts[speech[0]]), int(ends[speech[-1]])
    keep_head, keep_tail = int(round(HEAD_KEEP_S * sr)), int(round(TAIL_KEEP_S * sr))
    a = s0 - keep_head if s0 > keep_head else 0
    b = s1 + keep_tail if n - s1 > keep_tail else n
    return a, b, {"head_removed_s": a / sr, "tail_removed_s": (n - b) / sr,
                  "head_kept_s": (s0 - a) / sr, "tail_kept_s": (b - s1) / sr, "speech_start": s0, "speech_end": s1}


def process_clip(x, sr):
    """Mono float clip at rate sr -> (int16 samples at 24 kHz, {level, trim, seconds_24k, seconds_in}). No file IO."""
    import numpy as np
    import soxr
    x = np.asarray(x, dtype=np.float64)
    if x.ndim != 1 or x.size == 0 or not np.all(np.isfinite(x)):
        raise ValueError("expected a non-empty, finite mono signal")
    before = integrated_loudness(x, sr)
    a, b, trim = speech_trim(x, sr, before)
    y = soxr.resample(x[a:b], sr, OUT_SR, quality=SOXR_QUALITY) if sr != OUT_SR else x[a:b].copy()
    level_gain, tp_gain = TARGET_DB - integrated_loudness(y, OUT_SR), TP_MAX_DBTP - true_peak_dbtp(y)
    gain_db, tp_limited = min(level_gain, tp_gain), tp_gain < level_gain
    for _ in range(3):
        out = y * 10 ** (gain_db / 20)
        if np.max(np.abs(out)) >= 1.0:                      # cannot happen under a -2 dBTP ceiling; checked anyway
            raise ValueError("a sample reaches full scale after resampling and gain")
        pcm = np.round(out * PCM16_SCALE)
        if pcm.max() > 32767 or pcm.min() < -32768:
            raise ValueError("a sample is outside the 16-bit range")
        pcm = pcm.astype(np.int16)
        tp_after = true_peak_dbtp(pcm / PCM16_SCALE)
        if tp_after <= TP_MAX_DBTP:
            break
        gain_db -= tp_after - TP_MAX_DBTP + QUANT_GUARD_DB  # 16-bit rounding lifted the peak: lower the one gain
        tp_limited = True
    else:
        raise ValueError("16-bit rounding keeps the true peak above the ceiling")
    after = integrated_loudness(pcm / PCM16_SCALE, OUT_SR)
    rec = {"level": {"ref": LEVEL_REF, "before_lufs": round(before, 4), "after_lufs": round(after, 4),
                     "true_peak_dbtp": round(tp_after, 4), "gain_db": round(gain_db, 4), "tp_limited": bool(tp_limited)},
           "trim": {k: round(trim[k], 6) for k in ("head_removed_s", "tail_removed_s", "head_kept_s", "tail_kept_s")},
           "seconds_24k": round(len(pcm) / OUT_SR, 6), "seconds_in": len(x) / sr,
           "short_block": len(x) < int(round(BLOCK_S * sr)) or len(y) < int(round(BLOCK_S * OUT_SR))}
    return pcm, rec


def wav_bytes(pcm, sr):
    """16-bit PCM mono WAV through the stdlib writer: the bytes depend on the samples only."""
    buf = io.BytesIO()
    with wave.open(buf, "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(sr)
        w.writeframes(pcm.astype("<i2").tobytes())
    return buf.getvalue()


def _prep_one(task):
    """Worker: one FLAC -> its 24 kHz WAV. Returns a result or {"job_id", "error"}; never raises."""
    jid = task["job_id"]
    try:
        import soundfile as sf
        data = Path(task["flac"]).read_bytes()
        flac_sha = sha_bytes(data)
        if flac_sha != task["flac_sha256"]:
            return {"job_id": jid, "error": "FLAC sha256 differs from the receipt"}
        x, sr = sf.read(io.BytesIO(data), dtype="float64", always_2d=True)
        if sr != task["sample_rate"]:
            return {"job_id": jid, "error": f"FLAC rate {sr} differs from the receipt's {task['sample_rate']}"}
        pcm, rec = process_clip(x.mean(axis=1), sr)
        wav = wav_bytes(pcm, OUT_SR)
        Path(task["wav"]).write_bytes(wav)
        return {"job_id": jid, "rec": rec, "flac_sha256": flac_sha, "wav_sha256": sha_bytes(wav)}
    except Exception as e:  # reported with every other failed clip; nothing is written then
        return {"job_id": jid, "error": f"{type(e).__name__}: {e}"[:300]}


# ---------------------------------------------------------------- inputs
def style_problem(style):
    if not isinstance(style, list) or len(style) != STYLE_DIM:
        return "not a list of 4"
    if not all(isinstance(v, (int, float)) and not isinstance(v, bool) for v in style):
        return "not numeric"
    if not all(math.isfinite(v) for v in style):
        return "not finite"
    if not all(-1.0 <= v <= 1.0 for v in style):
        return "outside [-1, 1]"
    return None


def legacy_reason(fish_control, lang, rendered_sha):
    """Why a receipt holds an earlier front end's text (the clip is left out and listed for a new render), else None:
    legacy_en_digits for a pure English line rendered under lock 1.3.0 whose digits that rule read as Chinese;
    legacy_frontend for a line rendered under lock 1.3.0 or the number rules alone (textnorm.numbers_only), which the
    readings table or the non-speech rule has changed since."""
    old = zh_numnorm.normalize(fish_control) if lang in ("zh", "zh-en", "en") else None
    nums = textnorm.numbers_only(fish_control, lang)
    if lang == "en" and old is not None and old != nums and sha_text(old) == rendered_sha:
        return "legacy_en_digits"
    if rendered_sha in {sha_text(t) for t in (old, nums) if t is not None}:
        return "legacy_frontend"
    return None


def plan(jobs_rows, qc_rows, label_rows, receipts, render, allow_legacy=True):
    """Check every accepted QC row against jobs, labels, receipts and audio. Returns (items, problems, unused labels,
    excluded); items in QC order, problems and excluded {reason: [job_id, ...]}. receipts: {job_id: [receipt line, ...]}.
    allow_legacy False (prep --no-legacy, for a render made with the current front end) turns a legacy text into a
    problem instead of an exclusion, so a render from an outdated bundle stops the pack instead of being left out."""
    problems, excluded = collections.defaultdict(list), collections.defaultdict(list)
    jobs = {}
    for j in jobs_rows:
        if j.get("job_id") in jobs:
            problems["job_id twice in the jobs file"].append(j.get("job_id"))
        jobs[j.get("job_id")] = j
    labels = collections.defaultdict(list)
    for lab in label_rows:
        labels[lab.get("job_id")].append(lab)
    seen, items = set(), []
    for q in qc_rows:
        jid, acc = q.get("job_id"), q.get("accept")
        if jid in seen:
            problems["job_id twice in the QC file"].append(jid)
            continue
        seen.add(jid)
        if not isinstance(acc, bool):
            problems["QC accept is not true or false"].append(jid)
            continue
        if not acc:
            continue
        bad, legacy = [], None
        j = jobs.get(jid)
        if not isinstance(jid, str) or not SAFE_NAME.fullmatch(jid):
            bad.append("job_id not usable as a file name")
        if j is None:
            bad.append("no job line")
        labs = labels.get(jid, [])
        if not labs:
            bad.append("no label line")
        elif len(labs) > 1:
            bad.append("more than one label line")
        else:
            why = style_problem(labs[0].get("style"))
            if why:
                bad.append(f"style {why}")
            if j is not None and any(k in labs[0] and labs[0][k] != j.get(k) for k in ("row_id", "teacher_ref")):
                bad.append("label row_id or teacher_ref differs from the job")
        gens = [r for r in receipts.get(jid, []) if r.get("status") == "GENERATED"]
        rec, text = None, None
        if not gens:
            bad.append("no GENERATED receipt")
        elif len(gens) > 1:
            bad.append("more than one GENERATED receipt")
        elif any(gens[0].get(k) is None for k in RECEIPT_KEYS):
            bad.append("receipt lacks " + "/".join(RECEIPT_KEYS))
        else:
            rec = gens[0]
            name = str(rec["file"])
            if not SAFE_NAME.fullmatch(name):
                bad.append("receipt file is not a plain file name")
            elif not (Path(render) / "audio" / name).is_file():
                bad.append("FLAC missing")
            if j is not None and rec.get("teacher_ref") != j.get("teacher_ref"):
                bad.append("receipt teacher_ref differs from the job")
        if j is not None:
            if j.get("split") not in SPLIT_FILE:
                bad.append(f"unknown split {j.get('split')!r}")
            if "emotion" in j or j.get("category") == "emotion":
                bad.append("emotion job (Fish tags would enter the student text; emotion clips get their own pack)")
            if not isinstance(j.get("fish_control"), str):
                bad.append("job has no fish_control")
            elif j.get("lang") not in textnorm.LANGS:
                bad.append(f"unknown lang {j.get('lang')!r}")
            elif rec is not None:
                text = textnorm.normalize(j["fish_control"], j["lang"])
                if sha_text(text) != rec["rendered_text_sha256"]:
                    legacy = legacy_reason(j["fish_control"], j["lang"], rec["rendered_text_sha256"])
                    if legacy is None:
                        bad.append("normalised text hash differs from the receipt")
                    elif not allow_legacy:
                        bad.append(f"rendered under an earlier front end ({legacy}) but --no-legacy")
                        legacy = None
        for why in bad:
            problems[why].append(jid)
        if not bad and legacy:
            excluded[legacy].append(jid)
        elif not bad:
            items.append({"job_id": jid, "job": j, "label": labs[0], "receipt": rec, "text": text,
                          "flac": str(Path(render) / "audio" / str(rec["file"]))})
    used = {it["job_id"] for it in items}
    return items, dict(problems), sum(1 for k in labels if k not in used), dict(excluded)


def load_receipts(render):
    files = sorted((Path(render) / "receipts").glob("worker-*.jsonl"))
    by_job = collections.defaultdict(list)
    for p in files:
        for r in read_jsonl(p):
            by_job[r.get("job_id")].append(r)
    return by_job, files


def locked_master_sha256():
    """voice.clone_reference.master.clip_sha256 from voice_profile.lock, or None if the lock or key is missing."""
    try:
        text = (VA / "voice_profile.lock").read_text(encoding="utf-8")
    except OSError:
        return None
    m = re.search(r"^\s*clone_reference:.*?^\s*master:.*?^\s*clip_sha256:\s*([0-9a-f]{64})\b", text, re.S | re.M)
    return m.group(1) if m else None


def quant(xs, q):
    """Quantile with linear interpolation (METRICS C10)."""
    xs = sorted(xs)
    if not xs:
        return None
    i = (len(xs) - 1) * q
    lo, hi = int(math.floor(i)), int(math.ceil(i))
    return xs[lo] + (xs[hi] - xs[lo]) * (i - lo)


def summary(xs):
    r = lambda v: None if v is None else round(v, 6)  # noqa: E731
    return {"n": len(xs), "median": r(quant(xs, 0.5)), "p95": r(quant(xs, 0.95)),
            "min": r(min(xs)) if xs else None, "max": r(max(xs)) if xs else None}


def refuse(title, problems):
    lines = [title]
    for why, ids in sorted(problems.items()):
        lines.append(f"  {why} ({len(ids)}): {', '.join(str(i) for i in ids)}")
    raise SystemExit("\n".join(lines))


def versions():
    out = {"python": platform.python_version()}
    for name in ("numpy", "scipy", "soundfile", "soxr"):
        try:
            out[name] = getattr(__import__(name), "__version__", None)
        except ImportError:
            out[name] = None
    return out


def constants():
    return {"level_ref": LEVEL_REF,
            "bs1770": {"k_weighting": {"stage1_rbj_high_shelf": K_SHELF, "stage2_rbj_high_pass": K_HIGHPASS,
                                       "coefficients": "RBJ cookbook at the signal's own rate; scipy.signal.lfilter"},
                       "block_s": BLOCK_S, "overlap": BLOCK_OVERLAP, "absolute_gate_lkfs": ABS_GATE_LKFS,
                       "relative_gate_lu": REL_GATE_LU, "offset_db": LOUDNESS_OFFSET_DB, "channels": "mono, mean of channels",
                       "short_clip": SHORT_CLIP_RULE},
            "speech_span": {"detector": "METRICS C4 with the input's BS.1770 level in place of P.56",
                            "frame_s": FRAME_S, "hop_s": HOP_S, "frame_level": "RMS dBFS = 10 log10(mean square)",
                            "silent_below_level_db": SILENT_BELOW_DB, "last_frame": "cut at the last sample"},
            "trim": {"head_keep_max_s": HEAD_KEEP_S, "tail_keep_s": TAIL_KEEP_S, "cut": "sample index, no fade",
                     "lock": "post_processing.allowed head-silence and tail-silence trims"},
            "gain": {"target_db": TARGET_DB, "true_peak_max_dbtp": TP_MAX_DBTP, "true_peak_oversample": TP_OVERSAMPLE,
                     "true_peak": "20 log10 max|scipy.signal.resample_poly(x, 4, 1)|",
                     "rule": "gain_db = min(target - L, ceiling - TP), one static gain",
                     "measured_on": "the trimmed clip after resampling to 24 kHz, before the gain",
                     "quantisation_guard_db": QUANT_GUARD_DB},
            "output": {"sample_rate": OUT_SR, "resampler": f"soxr.resample quality {SOXR_QUALITY}",
                       "wav": "16-bit PCM mono, round(x * 32768), stdlib wave writer", "routing": SPLIT_FILE}}


# ---------------------------------------------------------------- subcommands
def cmd_prep(a):
    out = Path(a.out)
    clash = [n for n in (*PREP_FILES, MANIFEST) if (out / n).exists()]
    if clash:
        raise SystemExit(f"{out} already has {', '.join(clash)}; never overwritten")
    if a.procs < 1:
        raise SystemExit("--procs must be >= 1")
    import soundfile as sf
    master = Path(os.path.abspath(a.master))
    try:
        minfo = sf.info(str(master))
    except Exception as e:
        raise SystemExit(f"--master {master}: not readable audio ({type(e).__name__}: {e})")
    if minfo.samplerate != OUT_SR:   # dataset.py extract_mels asserts a 24 kHz ref_audio
        raise SystemExit(f"--master {master}: {minfo.samplerate} Hz; the student's ref_audio must be {OUT_SR} Hz")
    master_sha, lock_sha = sha_file(master), locked_master_sha256()
    if master_sha != lock_sha:
        print(f"WARNING: --master sha256 {master_sha[:12]}... is not the lock's master clip_sha256 "
              f"{(lock_sha or 'not found')[:12]}... (recorded in the manifest)", file=sys.stderr)
    receipts, receipt_files = load_receipts(a.render)
    qc_rows = read_jsonl(a.qc)
    items, problems, unused, excluded = plan(read_jsonl(a.jobs), qc_rows, read_jsonl(a.labels), receipts, a.render,
                                             allow_legacy=not a.no_legacy)
    if problems:
        refuse(f"prep refused: accepted clips fail the input checks; nothing written ({a.qc})", problems)
    for why, ids in excluded.items():
        print(f"left out on purpose: {len(ids)} accepted clips ({why}): {ids[:5]}", file=sys.stderr)
    if not items:
        raise SystemExit(f"{a.qc} has no accepted clip; nothing to pack")
    wav_dir = Path(os.path.abspath(out)) / WAV_DIR
    wav_dir.mkdir(parents=True, exist_ok=True)
    tasks = [{"job_id": it["job_id"], "flac": it["flac"], "flac_sha256": it["receipt"]["sha256"],
              "sample_rate": int(it["receipt"]["sample_rate"]), "wav": str(wav_dir / f"{it['job_id']}.wav")}
             for it in items]
    pool, results = None, []
    if a.procs > 1 and len(tasks) > 1:          # spawn: the same start method on Linux and Windows, no forked state
        import multiprocessing as mp
        pool = mp.get_context("spawn").Pool(min(a.procs, len(tasks)))
    try:
        for r in (pool.imap(_prep_one, tasks, chunksize=1) if pool else map(_prep_one, tasks)):   # QC order kept
            results.append(r)
            if len(results) % 250 == 0:
                print(f"prep {len(results)}/{len(tasks)}", file=sys.stderr, flush=True)
        if pool:
            pool.close()
            pool.join()
    finally:
        if pool:
            pool.terminate()
    failed = collections.defaultdict(list)
    for r in results:
        if "error" in r:
            failed[r["error"]].append(r["job_id"])
    if failed:
        refuse(f"prep failed on {sum(map(len, failed.values()))} clips; no prep file written "
               f"({wav_dir} may hold WAVs of this attempt)", failed)

    bodies = {n: [] for n in PREP_FILES}
    clip_hashes, seconds_in = [], 0.0
    for it, t, r in zip(items, tasks, results):
        j, rec = it["job"], r["rec"]
        bodies[SPLIT_FILE[j["split"]]].append({
            "audio": t["wav"], "text": it["text"], "ref_audio": str(master),
            "style": it["label"]["style"], "job_id": it["job_id"], "row_id": j.get("row_id"),
            "teacher_ref": j.get("teacher_ref"), "split": j["split"], "lang": j.get("lang"),
            "level": rec["level"], "trim": rec["trim"], "seconds_24k": rec["seconds_24k"]})
        clip_hashes.append(f"{it['job_id']} {r['flac_sha256']} {r['wav_sha256']}")
        seconds_in += rec["seconds_in"]
    blobs = {n: jsonl_bytes(rows) for n, rows in bodies.items()}
    for n, blob in blobs.items():
        with open(out / n, "xb") as f:
            f.write(blob)

    lines = [l for n in PREP_FILES for l in bodies[n]]
    manifest = {
        "schema": SCHEMA,
        "counts": {"qc_rows": len(qc_rows), "qc_accepted": len(lines),
                   "per_split": dict(sorted(collections.Counter(l["split"] for l in lines).items())),
                   "per_file": {n: len(bodies[n]) for n in PREP_FILES},
                   "per_teacher_ref": dict(sorted(collections.Counter(str(l["teacher_ref"]) for l in lines).items())),
                   "per_file_teacher_ref": {n: dict(sorted(collections.Counter(str(l["teacher_ref"]) for l in bodies[n]).items()))
                                            for n in PREP_FILES},
                   "label_lines_not_used": unused,
                   "excluded": {k: len(v) for k, v in sorted(excluded.items())}},
        "excluded_job_ids": {k: v for k, v in sorted(excluded.items())},
        "seconds": {"before": round(seconds_in, 3), "after": round(sum(l["seconds_24k"] for l in lines), 3),
                    "head_removed": round(sum(l["trim"]["head_removed_s"] for l in lines), 3),
                    "tail_removed": round(sum(l["trim"]["tail_removed_s"] for l in lines), 3)},
        "distributions": {"head_removed_s": summary([l["trim"]["head_removed_s"] for l in lines]),
                          "tail_removed_s": summary([l["trim"]["tail_removed_s"] for l in lines]),
                          "gain_db": summary([l["level"]["gain_db"] for l in lines]),
                          "after_lufs": summary([l["level"]["after_lufs"] for l in lines])},
        "tp_limited": sum(l["level"]["tp_limited"] for l in lines),
        "short_clips": {"rule": SHORT_CLIP_RULE,
                        "job_ids": [it["job_id"] for it, r in zip(items, results) if r["rec"]["short_block"]]},
        "constants": constants(),
        "master": {"path": str(master), "sha256": master_sha, "sample_rate": minfo.samplerate,
                   "seconds": round(minfo.frames / minfo.samplerate, 3), "lock_clip_sha256": lock_sha,
                   "matches_lock": master_sha == lock_sha},
        "inputs_sha256": {"jobs": sha_file(a.jobs), "qc": sha_file(a.qc), "labels": sha_file(a.labels),
                          "master": master_sha, "receipts": {p.name: sha_file(p) for p in receipt_files},
                          "render_audio_flac": {"files": len(clip_hashes), "verified_against_receipts": True,
                                                "set_sha256": sha_text("".join(f"{it['job_id']} {r['flac_sha256']}\n"
                                                                               for it, r in zip(items, results)))}},
        "code_sha256": {"pack_sft.py": code_sha(Path(__file__)),
                        **{n: code_sha(VA / "tools" / n) for n in textnorm.MODULES}},
        "lock_sha256": sha_file(VA / "voice_profile.lock") if (VA / "voice_profile.lock").is_file() else None,
        "versions": versions(),
        "outputs_sha256": {n: sha_bytes(b) for n, b in blobs.items()},
        "clip_hashes": {"format": "job_id flac_sha256 wav_sha256, QC order", "lines": clip_hashes},
    }
    with open(out / MANIFEST, "xb") as f:
        f.write(json.dumps(manifest, ensure_ascii=False, indent=1).encode("utf-8"))
    print(json.dumps({"lines": len(lines), "per_file": manifest["counts"]["per_file"], "seconds": manifest["seconds"],
                      "tp_limited": manifest["tp_limited"], "outputs_sha256": manifest["outputs_sha256"]}))
    return 0


def cmd_codes(a):
    out = Path(a.out)
    if out.exists():
        raise SystemExit(f"{out} exists; never overwritten")
    if a.batch < 1:
        raise SystemExit("--batch must be >= 1")
    lines = read_jsonl(a.prep)
    bad = [l.get("job_id") for l in lines if not isinstance(l.get("audio"), str) or "audio_codes" in l
           or not Path(l["audio"]).is_file()]
    if bad:
        raise SystemExit(f"{len(bad)} prep lines lack a readable audio file or already have audio_codes: "
                         + ", ".join(str(b) for b in bad))
    import torch
    from qwen_tts import Qwen3TTSTokenizer
    tok = Qwen3TTSTokenizer.from_pretrained(a.tokenizer_model, device_map=a.device)   # as upstream prepare_data.py
    frames = 0
    for i in range(0, len(lines), a.batch):
        batch_lines = lines[i:i + a.batch]
        enc = tok.encode([l["audio"] for l in batch_lines])
        codes = list(enc.audio_codes)
        if len(codes) != len(batch_lines):          # upstream zips; a short result would drop lines silently
            raise SystemExit(f"tokenizer returned {len(codes)} code sequences for {len(batch_lines)} files")
        for code, line in zip(codes, batch_lines):
            line["audio_codes"] = code.cpu().tolist()
            frames += len(line["audio_codes"])
    empty = [l.get("job_id") for l in lines if not l["audio_codes"]]
    if empty:
        raise SystemExit("no code frames for: " + ", ".join(str(e) for e in empty))
    blob = jsonl_bytes(lines)
    with open(out, "xb") as f:
        f.write(blob)
    cfg = Path(a.tokenizer_model) / "config.json"
    try:
        from importlib.metadata import version
        qwen_tts_version = version("qwen-tts")
    except Exception:
        qwen_tts_version = None
    print(json.dumps({"lines": len(lines), "code_frames": frames,
                      "tokenizer_config_sha256": sha_file(cfg) if cfg.is_file() else None,
                      "prep_sha256": sha_file(a.prep), "out_sha256": sha_bytes(blob),
                      "torch": torch.__version__, "qwen_tts": qwen_tts_version}))
    return 0


def main(argv=None):
    ap = argparse.ArgumentParser(description="SFT pack: accepted teacher clips -> student training lines")
    sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("prep", help="trim, level and resample accepted clips; write the prep JSONL files")
    for k in ("--jobs", "--qc", "--labels", "--render", "--master", "--out"):
        s.add_argument(k, required=True)
    s.add_argument("--procs", type=int, default=min(8, os.cpu_count() or 1))
    s.add_argument("--no-legacy", action="store_true", help="a legacy text is an error (renders made with the current front end)")
    s = sub.add_parser("codes", help="add audio_codes with the Qwen3-TTS 12 Hz tokenizer (torch + qwen_tts)")
    for k in ("--prep", "--tokenizer-model", "--device", "--out"):
        s.add_argument(k, required=True)
    s.add_argument("--batch", type=int, default=32)
    a = ap.parse_args(argv)
    return {"prep": cmd_prep, "codes": cmd_codes}[a.cmd](a)


if __name__ == "__main__":
    sys.exit(main())
