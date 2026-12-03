"""Rewards of the reading RL stage after SFT-2 (../RL-READING.zh-CN.md): one score per sampled take of a prompt.

What is scored (design values below; the calibration report is in RL-READING section 4):
  content  edit count of the take against the prompt's TTS text (a hint take: the fewer of hint and prompt text), in
           lang_gate.py's units, so the reward and the
           language gate measure the same thing (the gate pools edits over lines; one wrong word costs the same in a
           short line and a long one): zh lines Paraformer (an empty transcript of a silent take is all edits), zh-en lines the
           better of Paraformer and Whisper (each recogniser misses some English words), en lines Whisper, ja lines
           the kana reading of Whisper's Japanese transcript (qc_ja.reading through lang_gate.units, which needs
           fugashi: the dsp worker computes ja errors). Capped at EDIT_CAP per take. The error rate is kept for the
           reports and the hint acceptance. Calibration (RL-READING 4.1): on the Japanese pilot, a rate above 0.05
           caught all 21 takes the listener named (false calls 29% of the 35 passed ones); a wrong word moves a long
           line's rate by only ~0.05, hence edits.
  poly     a prompt's polyphone targets: Whisper teacher-forced log-probability of the whole text written with an
           unambiguous homophone of the right reading, minus the best wrong one (regress_check's forced choice).
           +1 when the margin is >= POLY_MARGIN, -1 when <= -POLY_MARGIN, 0 in between; the mean over targets.
  guards   hard limits; one failure gives the take R_FLOOR, below any reading score, so the policy never trades
           timbre, pacing or loudness for a lower error rate:
             cap       no end of speech within max_new_tokens
             no_speech under 0.15 s of speech
             edge_head / edge_tail  silence before the first / after the last speech frame > 0.4 / 0.6 s (EDGE-01)
             spk       SPK-01 cosine to the locked master < 0.70 on takes >= 1.2 s (lock red line R3.S1), or missing
             rate      units per speech second over the prompt's reference rate outside RATE_BAND (slow, careful
                       reading lowers the error rate: the classic reward hack; omissions read fast and fail too)
             flat      pitch range (P90-P10, semitones) below FLAT_MIN_RATIO of the reference's (monotone reading)
             energy    median speech level more than ENERGY_DB from the reference's (pressed or whispered reading)
  reward   R = -W_EDIT * min(edits, EDIT_CAP) + W_POLY * mean(poly decisions)   (no guard failed), else R_FLOOR.

The reference of a prompt (rate, pitch range, level) is the median over the SFT-2 reference model's takes of that
prompt whose error rate is <= REF_GOOD_TER; a prompt without such a take uses the language's median over all good
reference takes (RL-READING 3.3). Audio measures are numpy only (16 kHz, 10 ms hop), mirroring tools/tier_measure.feats
(P99 - 35 dB activity, pauses >= 150 ms out of the speech time) with an autocorrelation pitch track instead of pyin
(pyin takes seconds per clip; the RL loop scores ~130 takes per step).

Pure functions here; Whisper runs in the trainer's process (WhisperScorer), Paraformer and SPK-01 in the step
environment and Japanese readings in the dsp environment (rl_worker.py), reached through WorkerClient.
"""
from __future__ import annotations

import json
import math
import statistics
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
VA = HERE.parents[1]
for _p in (VA / "tools", VA, HERE):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

SCHEMA = "galatea.voice-distill.rl-reward/1"

# design values (RL-READING section 3; the calibration in section 4 may move POLY_MARGIN and the guard bands before
# the run, never during it)
W_EDIT = 0.2
EDIT_CAP = 5                  # -1.0 at most from content
W_POLY = 0.5
TER_CAP = 1.0                 # the reported rate only
POLY_MARGIN = 0.0
R_FLOOR = -2.0
SPK_FLOOR, SPK_MIN_SECONDS = 0.70, 1.2      # lock R3.S1, as QC Q8
EDGE_MAX_S = {"head": 0.4, "tail": 0.6}     # METRICS EDGE-01, as QC
MIN_SPEECH_S = 0.15
RATE_BAND = (0.85, 1.18)
FLAT_MIN_RATIO = 0.75
ENERGY_DB = 3.0
REF_GOOD_TER = 0.10
GUARDS = ("cap", "no_speech", "edge_head", "edge_tail", "spk", "rate", "flat", "energy")

SR = 16000
HOP = 160                     # 10 ms
RMS_FRAME = 400               # 25 ms, as tier_measure
ACTIVE_DB = 35.0
PAUSE_FRAMES = 15             # 150 ms
F0_FRAME = 640                # 40 ms
F0_RANGE_HZ = (70.0, 600.0)
VOICED_R = 0.5                # normalised autocorrelation peak


def design_values():
    return {"w_edit": W_EDIT, "edit_cap": EDIT_CAP, "w_poly": W_POLY, "ter_cap": TER_CAP, "poly_margin": POLY_MARGIN,
            "r_floor": R_FLOOR,
            "spk_floor": SPK_FLOOR, "spk_min_seconds": SPK_MIN_SECONDS, "edge_max_s": EDGE_MAX_S,
            "min_speech_s": MIN_SPEECH_S, "rate_band": list(RATE_BAND), "flat_min_ratio": FLAT_MIN_RATIO,
            "energy_db": ENERGY_DB, "ref_good_ter": REF_GOOD_TER}


# ---------------------------------------------------------------- content
def _lang_gate():
    import lang_gate
    return lang_gate


def unit_count(lang, text, terms=None, pron=None):
    return len(_lang_gate().units(lang, text, terms, pron))


def content_errors(lang, text, transcripts, terms=None, pron=None):
    """{edits, units, ter, engine} of one take. transcripts: {"paraformer": str, "whisper": str}, either may be missing
    (None = that engine did not run). ter is capped at TER_CAP; a text without units scores 0 errors."""
    lg = _lang_gate()
    group = lg.GROUP_OF[lang]
    if group == "ja" or group == "en":
        engines = ["whisper"]
    elif lang == "zh-en":
        engines = ["paraformer", "whisper"]
    else:
        engines = ["paraformer"] if transcripts.get("paraformer") is not None else ["whisper"]
    best = None
    for eng in engines:
        tr = transcripts.get(eng)
        if tr is None:
            continue
        edits, n = lg.line_errors(lang, text, tr, terms, pron)
        ter = min(TER_CAP, edits / n) if n else 0.0
        if best is None or ter < best["ter"]:
            best = {"edits": edits, "units": n, "ter": round(ter, 6), "engine": eng}
    if best is None:
        raise ValueError("no transcript for the engines of a %s line (%s)" % (lang, engines))
    return best


def poly_decision(right_lps, wrong_lps, margin=POLY_MARGIN, threshold=0.0):
    """(margin of the best right text over the best wrong one, decision +1 / 0 / -1). threshold: the target's
    calibrated midpoint (rl_calibrate.py: halfway between the margins of the teacher's renders of the right and the
    wrong homophone text), which cancels Whisper's text prior for odd or rare substitutes; 0 when uncalibrated."""
    if not right_lps or not wrong_lps:
        raise ValueError("a polyphone target needs right and wrong texts")
    m = max(right_lps) - max(wrong_lps)
    x = m - (threshold or 0.0)
    if margin <= 0:
        return m, (1 if x > 0 else (-1 if x < 0 else 0))
    return m, (1 if x >= margin else (-1 if x <= -margin else 0))


# ---------------------------------------------------------------- audio measures (numpy)
def to_16k(y, sr):
    import numpy as np
    y = np.asarray(y, dtype=np.float64).reshape(-1)
    if sr == SR:
        return y
    n = int(round(len(y) * SR / sr))
    if n <= 1 or len(y) <= 1:
        return np.zeros(max(n, 0))
    # linear interpolation after a crude low-pass (moving average over the decimation ratio): enough for levels,
    # activity and a 70-600 Hz pitch track; never used for recognition
    k = max(1, int(round(sr / SR)))
    if k > 1:
        y = np.convolve(y, np.ones(k) / k, mode="same")
    return np.interp(np.arange(n) * (sr / SR), np.arange(len(y)), y)


def frame_db(y16):
    import numpy as np
    if len(y16) < RMS_FRAME:
        return np.zeros(0)
    n = 1 + (len(y16) - RMS_FRAME) // HOP
    idx = np.arange(RMS_FRAME)[None, :] + HOP * np.arange(n)[:, None]
    rms = np.sqrt(np.mean(y16[idx] ** 2, axis=1))
    return 20 * np.log10(rms + 1e-9)


def pitch_track(y16):
    """(f0 Hz per 10 ms frame, voiced mask): normalised autocorrelation over F0_FRAME samples, peak in the 70-600 Hz
    lag range, voiced when the peak >= VOICED_R and the frame is active."""
    import numpy as np
    if len(y16) < F0_FRAME:
        return np.zeros(0), np.zeros(0, dtype=bool)
    n = 1 + (len(y16) - F0_FRAME) // HOP
    idx = np.arange(F0_FRAME)[None, :] + HOP * np.arange(n)[:, None]
    x = y16[idx]
    x = x - x.mean(axis=1, keepdims=True)
    spec = np.fft.rfft(x, n=2 * F0_FRAME, axis=1)
    ac = np.fft.irfft(np.abs(spec) ** 2, axis=1)[:, :F0_FRAME]
    lo, hi = int(SR / F0_RANGE_HZ[1]), int(SR / F0_RANGE_HZ[0])
    norm = ac / np.maximum(ac[:, :1], 1e-12)
    seg = norm[:, lo:hi + 1]
    lag = seg.argmax(axis=1) + lo
    peak = seg.max(axis=1)
    f0 = SR / lag
    return f0, peak >= VOICED_R


def measure_audio(y, sr):
    """Levels, activity and pitch of one take: seconds, speech_s (span minus pauses >= 150 ms), head_s, tail_s,
    level_db (median over active frames), f0_range_st (P90 - P10 semitones of voiced active frames) or None."""
    import numpy as np
    y16 = to_16k(y, sr)
    seconds = len(y16) / SR
    db = frame_db(y16)
    out = {"seconds": round(seconds, 3), "speech_s": 0.0, "head_s": round(seconds, 3), "tail_s": round(seconds, 3),
           "level_db": None, "f0_range_st": None, "voiced_frames": 0}
    if db.size == 0 or not np.isfinite(db).any():
        return out
    active = db >= max(np.percentile(db, 99) - ACTIVE_DB, -100.0)
    if float(np.percentile(db, 99)) < -60.0:              # digital silence or near it
        return out
    ids = np.flatnonzero(active)
    if ids.size == 0:
        return out
    span = ids[-1] - ids[0] + 1
    pause, run = 0, 0
    for v in active[ids[0]:ids[-1] + 1]:
        if not v:
            run += 1
        else:
            pause += run if run >= PAUSE_FRAMES else 0
            run = 0
    out["speech_s"] = round(max((span - pause) * HOP / SR, 1e-3), 3)
    out["head_s"] = round(ids[0] * HOP / SR, 3)
    out["tail_s"] = round(max(0.0, seconds - (ids[-1] * HOP + RMS_FRAME) / SR), 3)
    out["level_db"] = round(float(np.median(db[active])), 3)
    f0, voiced = pitch_track(y16)
    m = min(len(f0), len(active))
    sel = voiced[:m] & active[:m]
    out["voiced_frames"] = int(sel.sum())
    if sel.sum() >= 10:
        st = 12 * np.log2(f0[:m][sel] / 100.0)
        out["f0_range_st"] = round(float(np.percentile(st, 90) - np.percentile(st, 10)), 3)
    return out


# ---------------------------------------------------------------- references, guards, reward
def good_take(r, units):
    """A reference take whose reading is near-right: at most max(1, 10% of the line's units) edits (one edit on a short
    line is mostly recogniser noise; the edge smoke's 9-character polyphone lines failed a 0.10 rate on it), or a rate
    <= REF_GOOD_TER when no edit count is given."""
    if r.get("edits") is not None:
        return r["edits"] <= max(1, int(REF_GOOD_TER * units))
    return r.get("ter") is not None and r["ter"] <= REF_GOOD_TER


def reference_stats(rows, lang_of, units_of):
    """Per prompt and per language from the reference model's takes: rows [{prompt, edits, ter, speech_s, level_db,
    f0_range_st}]. Returns {"prompts": {id: stats}, "langs": {lang: stats}}, stats = {rate (units per speech second),
    level_db, f0_range_st, n, from} with medians. A prompt's stats come from its good takes (good_take); without one,
    its level and pitch range come from all its takes ("from": "all takes"), but its pace from the language's good
    takes: takes that all drop text (V1 stopped after an English line's first sentence) read the full line's units in
    a short time, and a pace reference made from them would fail the one take that reads it all; the language's stats
    stand in entirely for a prompt without any take."""
    good, every, by_lang = {}, {}, {}
    for r in rows:
        p = r["prompt"]
        units = units_of[p]
        if not units or not r.get("speech_s"):
            continue
        rec = {"rate": units / r["speech_s"], "level_db": r.get("level_db"), "f0_range_st": r.get("f0_range_st")}
        every.setdefault(p, []).append(rec)
        if good_take(r, units):
            good.setdefault(p, []).append(rec)
            by_lang.setdefault(lang_of[p], []).append(rec)

    def med(recs, source):
        def m(key):
            xs = [x[key] for x in recs if x.get(key) is not None]
            return round(statistics.median(xs), 4) if xs else None
        return {"rate": m("rate"), "level_db": m("level_db"), "f0_range_st": m("f0_range_st"), "n": len(recs),
                "from": source}
    langs = {g: med(v, "good takes") for g, v in sorted(by_lang.items())}
    prompts = {p: med(v, "good takes") for p, v in good.items()}
    for p, v in every.items():
        if p not in prompts:
            own = med(v, "all takes (pace from the language)")
            own["rate"] = (langs.get(lang_of[p]) or {}).get("rate")
            prompts[p] = own
    return {"prompts": dict(sorted(prompts.items())), "langs": langs}


def ref_for(stats, prompt_id, lang):
    return (stats.get("prompts") or {}).get(prompt_id) or (stats.get("langs") or {}).get(lang)


def guards(meas, units, ref, spk_cos, capped):
    """Names of the failed guards of one take (an empty list passes). ref may be None (no reference yet: only the
    absolute guards apply)."""
    failed = []
    if capped:
        failed.append("cap")
    if meas["speech_s"] < MIN_SPEECH_S:
        failed.append("no_speech")
        return failed
    if meas["head_s"] > EDGE_MAX_S["head"]:
        failed.append("edge_head")
    if meas["tail_s"] > EDGE_MAX_S["tail"]:
        failed.append("edge_tail")
    if spk_cos is None or (meas["seconds"] >= SPK_MIN_SECONDS and spk_cos < SPK_FLOOR):
        failed.append("spk")
    if ref:
        if ref.get("rate") and units:
            ratio = (units / meas["speech_s"]) / ref["rate"]
            if not (RATE_BAND[0] <= ratio <= RATE_BAND[1]):
                failed.append("rate")
        if ref.get("f0_range_st") and meas.get("f0_range_st") is not None:
            if meas["f0_range_st"] < FLAT_MIN_RATIO * ref["f0_range_st"]:
                failed.append("flat")
        if ref.get("level_db") is not None and meas.get("level_db") is not None:
            if abs(meas["level_db"] - ref["level_db"]) > ENERGY_DB:
                failed.append("energy")
    return failed


def reward(edits, poly_decisions, failed):
    if failed:
        return R_FLOOR
    r = -W_EDIT * min(int(edits), EDIT_CAP)
    if poly_decisions:
        r += W_POLY * sum(poly_decisions) / len(poly_decisions)
    return round(r, 6)


def group_advantages(rewards):
    """Dr. GRPO advantages of one group: reward minus the group mean (no division by the standard deviation, which
    over-weights groups that are nearly all right or all wrong)."""
    if not rewards:
        return []
    mean = sum(rewards) / len(rewards)
    return [r - mean for r in rewards]


# ---------------------------------------------------------------- Whisper in the trainer's process
class WhisperScorer:
    """Whisper-large-v3 (transformers): batched transcripts and teacher-forced log-probabilities of whole texts
    (regress_check.sequence_logprob, with the encoder run once per take)."""

    LANG = {"zh": "zh", "zh-en": "zh", "en": "en", "ja": "ja"}

    def __init__(self, model_dir, device="cuda", batch=16):
        import torch
        from transformers import WhisperForConditionalGeneration, WhisperProcessor
        self.torch = torch
        self.device = device if (device.startswith("cuda") and torch.cuda.is_available()) else "cpu"
        self.proc = WhisperProcessor.from_pretrained(model_dir, local_files_only=True)
        self.model = WhisperForConditionalGeneration.from_pretrained(
            model_dir, local_files_only=True,
            torch_dtype=torch.float16 if self.device != "cpu" else torch.float32).to(self.device).eval()
        self.batch = batch
        cfg = Path(model_dir) / "config.json"
        import hashlib
        self.model_id = {"name": Path(model_dir).name,
                         "config_sha256": hashlib.sha256(cfg.read_bytes()).hexdigest() if cfg.is_file() else None}

    def feats(self, y16_list):
        f = self.proc([y for y in y16_list], sampling_rate=SR, return_tensors="pt").input_features
        return f.to(self.device, self.model.dtype)

    def transcribe(self, y16_list, langs):
        """Transcripts in input order; one generate() per language and batch."""
        out = [None] * len(y16_list)
        for lang in sorted(set(langs)):
            idx = [i for i, g in enumerate(langs) if g == lang]
            for s in range(0, len(idx), self.batch):
                part = idx[s:s + self.batch]
                feats = self.feats([y16_list[i] for i in part])
                with self.torch.no_grad():
                    ids = self.model.generate(feats, language=self.LANG[lang], task="transcribe")
                for i, t in zip(part, self.proc.batch_decode(ids, skip_special_tokens=True)):
                    out[i] = t.strip()
        return out

    def text_logprobs(self, y16, lang, texts):
        """Teacher-forced log-probability of each whole text (end of text included) for one take."""
        torch = self.torch
        tok = self.proc.tokenizer
        prefix = tok.convert_tokens_to_ids(["<|startoftranscript|>", "<|%s|>" % self.LANG[lang], "<|transcribe|>",
                                            "<|notimestamps|>"])
        eot = tok.convert_tokens_to_ids("<|endoftext|>")
        feats = self.feats([y16])
        with torch.no_grad():
            enc = self.model.model.encoder(feats)
            out = []
            for text in texts:
                t = " " + text if text[:1].isascii() and text[:1].isalpha() else text
                seq = list(prefix) + list(tok(t, add_special_tokens=False).input_ids) + [eot]
                dec = torch.tensor([seq[:-1]], device=self.device)
                logits = self.model(encoder_outputs=enc, decoder_input_ids=dec).logits[0].float()
                lp = torch.log_softmax(logits, dim=-1)
                out.append(float(sum(lp[k - 1, seq[k]] for k in range(len(prefix), len(seq)))))
        return out


# ---------------------------------------------------------------- workers in the other environments
class WorkerError(RuntimeError):
    pass


class WorkerClient:
    """One rl_worker.py process (JSON lines over stdin/stdout). Fail-closed: any error or a dead worker raises."""

    def __init__(self, python, services, args, cwd=None, env=None, script=None):
        cmd = [python, "-B", script or str(HERE / "rl_worker.py"), "--services", ",".join(services), *args]
        self.proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE, cwd=cwd, env=env,
                                     text=True, encoding="utf-8", bufsize=1)
        self.n = 0
        ready = self._read()
        if not ready.get("ready"):
            raise WorkerError("worker %s did not start: %s" % (services, ready))
        self.info = ready

    def _read(self):
        line = self.proc.stdout.readline()
        if not line:
            raise WorkerError("worker exited (code %s)" % self.proc.poll())
        return json.loads(line)

    def send(self, service, items):
        self.n += 1
        self.proc.stdin.write(json.dumps({"id": self.n, "service": service, "items": items}, ensure_ascii=False) + "\n")
        self.proc.stdin.flush()
        return self.n

    def receive(self, rid):
        msg = self._read()
        if msg.get("id") != rid:
            raise WorkerError("worker answered request %s, expected %s" % (msg.get("id"), rid))
        if "error" in msg:
            raise WorkerError("worker error: %s" % msg["error"])
        return msg["results"]

    def call(self, service, items):
        return self.receive(self.send(service, items))

    def close(self):
        try:
            if self.proc.poll() is None:
                self.proc.stdin.close()
                self.proc.wait(timeout=30)
        except Exception:  # noqa: BLE001
            self.proc.kill()
        finally:
            if self.proc.stdout:
                self.proc.stdout.close()


# ---------------------------------------------------------------- the scorer the trainer uses
class RealScorer:
    """Scores rounds of takes: WAVs to a scratch folder, Paraformer and SPK-01 in the step worker, Japanese errors in
    the dsp worker, Whisper and the audio measures here. Rows carry everything the receipt and the reward need."""

    def __init__(self, args, workdir):
        self.workdir = Path(workdir)
        self.workdir.mkdir(parents=True, exist_ok=True)
        self.whisper = WhisperScorer(args.whisper, device="cuda")
        self.step = WorkerClient(args.step_python, ["paraformer", "spk"],
                                 ["--asr-model", args.paraformer, "--step-source", args.step_source,
                                  "--onnx", args.onnx, "--reference", args.reference, "--device", "cuda"])
        self.dsp = WorkerClient(args.dsp_python, ["ja", "ja_units"], ["--terms", args.ja_terms])
        self.calls = 0
        self.info = {"schema": SCHEMA, "design_values": design_values(), "whisper": self.whisper.model_id,
                     "step_worker": self.step.info, "dsp_worker": self.dsp.info}

    def close(self):
        for w in (self.step, self.dsp):
            w.close()

    def discard(self, tag):
        import shutil
        d = self.workdir / tag
        if d.is_dir():
            shutil.rmtree(d, ignore_errors=True)

    def score(self, items, ref_stats, tag=None):
        import librosa
        import numpy as np
        import soundfile as sf
        self.calls += 1
        tag = tag or "call-%06d" % self.calls
        d = self.workdir / tag
        d.mkdir(parents=True, exist_ok=True)
        keys, y16 = [], []
        for n, it in enumerate(items):
            key = "%s-%04d" % (tag, n)
            keys.append(key)
            wav = np.clip(np.asarray(it["wav"], dtype=np.float32).reshape(-1), -1.0, 1.0)
            sf.write(str(d / (key + ".wav")), wav, it["sr"], subtype="PCM_16")
            y16.append(librosa.resample(wav, orig_sr=it["sr"], target_sr=SR) if it["sr"] != SR else wav)
        path = {k: str(d / (k + ".wav")) for k in keys}
        langs = [it["prompt"]["lang"] for it in items]
        pf_items = [{"key": k, "path": path[k]} for k, g in zip(keys, langs) if g in ("zh", "zh-en")]
        rid_pf = self.step.send("paraformer", pf_items) if pf_items else None
        rid_spk = self.step.send("spk", [{"key": k, "path": path[k]} for k in keys])
        meas = [measure_audio(y, SR) for y in y16]
        wh_idx = [i for i, g in enumerate(langs) if g in ("zh-en", "en", "ja")]
        wh = self.whisper.transcribe([y16[i] for i in wh_idx], [langs[i] for i in wh_idx]) if wh_idx else []
        transcripts = [{} for _ in items]
        for i, t in zip(wh_idx, wh):
            transcripts[i]["whisper"] = t
        polys = []
        for i, it in enumerate(items):
            targets = it["prompt"].get("poly") or []
            res = []
            for tgt in targets:
                if tgt.get("reliable") is False:      # calibration could not separate its renders: not scored
                    continue
                lps = self.whisper.text_logprobs(y16[i], langs[i], list(tgt["right"]) + list(tgt["wrong"]))
                nr = len(tgt["right"])
                res.append(poly_decision(lps[:nr], lps[nr:], POLY_MARGIN, tgt.get("threshold") or 0.0))
            polys.append(res)
        pf = self.step.receive(rid_pf) if rid_pf is not None else {}
        spk = self.step.receive(rid_spk)
        for i, k in enumerate(keys):
            if k in pf:
                transcripts[i]["paraformer"] = pf[k]
        ref_text = [it["prompt"]["hint"] if it.get("hint") else it["prompt"]["text"] for it in items]
        ja_idx = [i for i, g in enumerate(langs) if g == "ja"]
        ja = self.dsp.call("ja", [{"key": keys[i], "text": ref_text[i], "transcript": transcripts[i].get("whisper", "")}
                                  for i in ja_idx]) if ja_idx else {}
        rows = []
        for i, it in enumerate(items):
            p = it["prompt"]
            if langs[i] == "ja":
                ce = ja[keys[i]]          # hint = the line's own kana reading: the same units as the original
            else:
                ce = content_errors(langs[i], ref_text[i], transcripts[i])
                if it.get("hint"):        # a recogniser may write the natural character (中) for a well-read 众
                    alt = content_errors(langs[i], p["text"], transcripts[i])
                    ce = alt if alt["edits"] < ce["edits"] else ce
            cos = (spk.get(keys[i]) or {}).get("cos")
            ref = ref_for(ref_stats, p["id"], langs[i]) if ref_stats else None
            failed = guards(meas[i], p["units"], ref, cos, it["capped"])
            dec = [d for _, d in polys[i]]
            rows.append({"prompt": p["id"], "lang": langs[i], "split": p.get("split"), "kind": p.get("kind"),
                         "hint": bool(it.get("hint")), "key": keys[i], "frames": int(it["codes"].shape[0]),
                         "ter": ce["ter"], "edits": ce["edits"], "units": ce["units"], "engine": ce["engine"],
                         "transcripts": transcripts[i], "poly_margins": [round(m, 4) for m, _ in polys[i]],
                         "poly_decisions": dec, "spk": cos, **meas[i], "failed": failed,
                         "reward": reward(ce["edits"], dec, failed)})
        return rows
