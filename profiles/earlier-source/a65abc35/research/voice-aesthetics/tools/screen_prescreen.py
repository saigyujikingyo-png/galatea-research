"""Rank prescreen arms by simple, alignment-free acoustic proxies and pick three finalists.

Proxies are screening aids only (no aligner, no ASR): they do not replace the user's blind listening.
Lower composite score = softer, steadier, less "announcer". Runs on CPU (numpy, soundfile, librosa).

usage: python screen_prescreen.py RUN_DIR CORPUS_JSONL OUT_JSON
"""
import json
import math
import re
import sys
from pathlib import Path

import librosa
import numpy as np
import soundfile as sf

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from render_candidates import text_units  # noqa: E402

NAME = re.compile(r"^A-(?P<arm>.+)-(?P<line>[a-z]\d+)-s(?P<seed>\d+)\.wav$")
HOP = 0.010      # s
WIN = 0.020      # s
VOICED_DB = 35.0  # frames within 35 dB of the loudest frame count as voiced
LONG_GAP = 0.40  # s, internal silence counted as long


def frame_db(x, sr):
    hop, win = int(sr * HOP), int(sr * WIN)
    if len(x) < win:
        return np.array([-120.0])
    frames = librosa.util.frame(np.pad(x, (0, win)), frame_length=win, hop_length=hop)
    rms = np.sqrt(np.mean(frames ** 2, axis=0) + 1e-12)
    return 20 * np.log10(rms + 1e-12)


def band_energy(spec, freqs, lo, hi):
    sel = (freqs >= lo) & (freqs < hi)
    return float(np.sum(spec[sel]))


def metrics(path, text):
    x, sr = sf.read(path, dtype="float32")
    if x.ndim > 1:
        x = x.mean(axis=1)
    db = frame_db(x, sr)
    voiced = db > db.max() - VOICED_DB
    idx = np.flatnonzero(voiced)
    if idx.size < 5:
        return None
    first, last = idx[0], idx[-1]
    inner = voiced[first:last + 1]
    # internal silent runs
    runs, run = [], 0
    for v in inner:
        if not v:
            run += 1
        elif run:
            runs.append(run)
            run = 0
    long_gaps = sum(1 for r in runs if r * HOP >= LONG_GAP)
    voiced_s = float(inner.sum() * HOP)
    deltas = np.diff(db[first:last + 1])
    attack_p95 = float(np.percentile(deltas[deltas > 0], 95)) if np.any(deltas > 0) else 0.0
    seg = x[int(first * HOP * sr): int((last + 1) * HOP * sr)]
    rms = float(np.sqrt(np.mean(seg ** 2) + 1e-12))
    crest = float(20 * math.log10((np.max(np.abs(seg)) + 1e-9) / rms))
    spec = np.abs(np.fft.rfft(seg * np.hanning(len(seg)))) ** 2
    freqs = np.fft.rfftfreq(len(seg), 1.0 / sr)
    tilt = 10 * math.log10((band_energy(spec, freqs, 50, 1000) + 1e-12) / (band_energy(spec, freqs, 2000, 6000) + 1e-12))
    centroid = float(np.sum(freqs * spec) / (np.sum(spec) + 1e-12))
    f0 = librosa.yin(seg, fmin=70, fmax=500, sr=sr, frame_length=1024, hop_length=int(sr * HOP))
    fdb = frame_db(seg, sr)[: len(f0)]
    f0 = f0[: len(fdb)][fdb > fdb.max() - 20]
    f0 = f0[(f0 > 75) & (f0 < 480)]
    if f0.size >= 10:
        st = 12 * np.log2(f0 / np.median(f0))
        st = st[np.abs(st) <= 10]  # drop octave errors (yin has no voicing decision)
    if f0.size >= 10 and st.size >= 10:
        f0_med, f0_range = float(np.median(f0)), float(np.percentile(st, 95) - np.percentile(st, 5))
    else:
        f0_med, f0_range = float("nan"), float("nan")
    syl = text_units(text)["syllables_est"]
    rate = syl / voiced_s if voiced_s > 0 else float("nan")
    return {"dur_s": round(len(x) / sr, 3), "voiced_s": round(voiced_s, 3), "rate_syl_s": round(rate, 3),
            "attack_p95_db": round(attack_p95, 3), "crest_db": round(crest, 3), "tilt_db": round(tilt, 3),
            "centroid_hz": round(centroid, 1), "f0_med_hz": round(f0_med, 1), "f0_range_st": round(f0_range, 3),
            "long_gaps": long_gaps}


def main():
    run_dir, corpus_path, out_path = Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3])
    rows = {json.loads(l)["id"]: json.loads(l) for l in corpus_path.read_text(encoding="utf-8").splitlines() if l.strip()}
    receipt = json.loads((run_dir / "receipt.json").read_text(encoding="utf-8"))
    caps = {j["job_id"]: bool(j.get("cap_hit_inferred")) for j in receipt.get("jobs", [])}
    per = {}
    for wav in sorted(run_dir.glob("*.wav")):
        m = NAME.match(wav.name)
        if not m or m["line"] not in rows:
            continue
        r = metrics(wav, rows[m["line"]]["text"])
        if r is None:
            continue
        r.update(line=m["line"], seed=int(m["seed"]), lang=rows[m["line"]]["lang"], cap=caps.get(wav.stem, False))
        per.setdefault(m["arm"], []).append(r)

    keys = ["attack_p95_db", "crest_db", "tilt_db", "centroid_hz", "f0_range_st", "rate_syl_s", "long_gaps"]
    arms = {}
    for arm, rs in per.items():
        med = {k: float(np.nanmedian([r[k] for r in rs])) for k in keys}
        med["n"] = len(rs)
        med["cap_hits"] = sum(r["cap"] for r in rs)
        med["long_gaps_total"] = int(sum(r["long_gaps"] for r in rs))
        # seed consistency: per line, |dur(s17)-dur(s29)| / mean
        by_line = {}
        for r in rs:
            by_line.setdefault(r["line"], []).append(r["dur_s"])
        diffs = [abs(a - b) / ((a + b) / 2) for v in by_line.values() if len(v) == 2 for a, b in [v]]
        med["seed_dur_spread"] = round(float(np.median(diffs)), 3) if diffs else None
        arms[arm] = med

    # composite: rank-sum of "softer/steadier" directions; f0 range and rate scored by distance to a calm target
    names = sorted(arms)
    def ranks(values, reverse=False):
        order = sorted(range(len(values)), key=lambda i: values[i], reverse=reverse)
        rk = [0] * len(values)
        for pos, i in enumerate(order):
            rk[i] = pos
        return rk
    cols = {
        "attack": ranks([arms[a]["attack_p95_db"] for a in names]),
        "crest": ranks([arms[a]["crest_db"] for a in names]),
        "tilt": ranks([arms[a]["tilt_db"] for a in names], reverse=True),
        "centroid": ranks([arms[a]["centroid_hz"] for a in names]),
        "f0": ranks([abs(arms[a]["f0_range_st"] - 7.0) for a in names]),
        "rate": ranks([abs(arms[a]["rate_syl_s"] - 4.2) for a in names]),
        "gaps": ranks([arms[a]["long_gaps_total"] + 5 * arms[a]["cap_hits"] for a in names]),
    }
    for i, a in enumerate(names):
        arms[a]["score"] = int(sum(c[i] for c in cols.values()))
    ordered = sorted(names, key=lambda a: arms[a]["score"])

    def speaker(a):
        return a.split("-")[1] if a.startswith("CV-") else "VD"
    cv = [a for a in ordered if a.startswith("CV-")]
    vd = [a for a in ordered if a.startswith("VD-")]
    picks = []
    if cv:
        picks.append(cv[0])
    if vd:
        picks.append(vd[0])
    for a in ordered:
        if len(picks) == 3:
            break
        if a not in picks and speaker(a) not in {speaker(p) for p in picks}:
            picks.append(a)
    for a in ordered:
        if len(picks) == 3:
            break
        if a not in picks:
            picks.append(a)

    out = {"schema": "galatea.voice-aesthetics.prescreen-screen/1", "run_dir": str(run_dir),
           "proxies_note": "alignment-free screening proxies; not quality judgements; the user's blind pick decides",
           "arms": arms, "order": ordered, "finalists": picks}
    out_path.write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
    print("finalists", picks)
    for a in ordered:
        m = arms[a]
        print(f"{a:10s} score={m['score']:3d} n={m['n']:3d} attack={m['attack_p95_db']:.2f} crest={m['crest_db']:.2f} "
              f"tilt={m['tilt_db']:.2f} cent={m['centroid_hz']:.0f} f0rng={m['f0_range_st']:.2f} rate={m['rate_syl_s']:.2f} "
              f"gaps={m['long_gaps_total']} caps={m['cap_hits']} spread={m['seed_dur_spread']}")


if __name__ == "__main__":
    main()
