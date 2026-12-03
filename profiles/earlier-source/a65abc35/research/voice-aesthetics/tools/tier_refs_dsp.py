"""Route C of the style-tier test (r3): tier references made from the d11 master by signal processing.

User 2026-11-22, approving route C after r2: treat d11 as the soft anchor; late-night only a very slight slow-down and
lower vocal effort, not pushed low or slow (no muffled or weak voice); put the main change into curious-light
(about +1.2 to +1.8 st with formants kept, slightly wider F0 excursion, 8-10 % faster, a little brighter); restrained
processing with no electronic or stretching artifacts; speaker and selection thresholds as in r2, not relaxed; one round.

Processing (Praat through parselmouth; PSOLA overlap-add, so the spectral envelope and the formants stay in place):
  1. To Manipulation (10 ms, 100-600 Hz); the pitch tier is rebuilt point by point as
       st' = med + shift_st + range_k * (st - med),  st = 12 log2(f / 100 Hz),  med = median of the tier in st,
     so the median moves by shift_st and the P90-P10 range scales by range_k;
  2. a constant duration factor 1 / (1 + rate), so rate +0.09 gives 9 % more syllables per second;
  3. Get resynthesis (overlap-add), with Praat's random generator seeded first (with a duration tier Praat places
     unvoiced pseudo-periods at random, so the output differed from run to run in the laptop dry run);
  4. a zero-phase spectral shelf, gain(f) = tilt_db / (1 + exp(-(f - 1200 Hz) / 250 Hz)), applied by one rFFT of the
     whole padded signal (smooth, no phase change);
  5. a constant gain (gain_db); the peak is held at or below -1 dBFS.
A null control runs steps 1-3 with nothing changed, so the processing itself can be heard and measured.

Artifact gate, fixed here before any output exists (candidate and null control against the unprocessed master; Praat
measures on 100-600 Hz pulses): the median HNR (cc) over voiced frames may drop by at most 2.0 dB; local jitter and
local shimmer may rise to at most 1.5 times the master's; clicks (2 ms frames whose 4-11 kHz level exceeds both 6 ms
neighbourhoods by >= 15 dB, within 45 dB of the clip's P99 frame) may exceed the master's count by at most 2.
If the null control fails, the processing itself is not clean and no candidate is passed on. A failing candidate is
listed under excluded_artifact; only passing candidates appear in jobs, which select_refs.py reads.

usage: python tier_refs_dsp.py --master WAV --master-meta JSON --out DIR
"""
import argparse
import hashlib
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent.parent

# Design values from the user's ranges (2026-11-22). One candidate per tier; nothing is chosen after the fact.
# Late-night: slight slow-down plus lower vocal effort (high-shelf cut, a small F0 drop, -3 dB level); curious-light:
# the main change, at the top of the user's pitch and rate ranges because it carries the tier contrast while late-night
# barely moves; tired-flat: restrained (lower, flatter, a little slower, a little darker).
# Laptop dry run before the edge run (references only, no Fish output seen): PSOLA raising the pitch by 1.5 st lost
# about 1.2 dB of HFR, so the curious shelf is +2 dB for a net brightening of under +1 dB; late-night at -8 % measured
# -5.9 to -6.1 % on the articulation-rate proxy (longer pauses count as pauses), on the -6 % edge, so it is -10 %.
PLAN = {
    "late_night_low": {"shift_st": -0.5, "range_k": 1.00, "rate": -0.10, "tilt_db": -2.0, "gain_db": -3.0},
    "curious_light": {"shift_st": 1.8, "range_k": 1.25, "rate": 0.10, "tilt_db": 2.0, "gain_db": 0.0},
    "tired_flat": {"shift_st": -1.0, "range_k": 0.75, "rate": -0.05, "tilt_db": -1.5, "gain_db": 0.0},
}
NULL = {"shift_st": 0.0, "range_k": 1.0, "rate": 0.0, "tilt_db": 0.0, "gain_db": 0.0}
PITCH_HZ = (100.0, 600.0)
PRAAT_SEED = 17
SHELF = {"fc_hz": 1200.0, "width_hz": 250.0}
PEAK_DBFS = -1.0
GATE = {"hnr_drop_db": 2.0, "jitter_ratio": 1.5, "shimmer_ratio": 1.5, "extra_clicks": 2}
CLICK = {"frame_ms": 2.0, "band_hz": (4000.0, 11000.0), "rise_db": 15.0, "floor_below_p99_db": 45.0, "neighbour_frames": 3}


def sha_file(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def shelf(y, sr, tilt_db):
    import numpy as np
    if tilt_db == 0:
        return y
    pad = int(0.25 * sr)
    z = np.concatenate([np.zeros(pad), y, np.zeros(pad)])
    n = 1 << int(np.ceil(np.log2(len(z))))
    f = np.fft.rfftfreq(n, 1 / sr)
    g = tilt_db / (1 + np.exp(-(f - SHELF["fc_hz"]) / SHELF["width_hz"]))
    z2 = np.fft.irfft(np.fft.rfft(z, n) * 10 ** (g / 20), n)[: len(z)]
    return z2[pad: pad + len(y)]


def process(x, sr, p):
    import numpy as np
    import parselmouth
    from parselmouth.praat import call, run
    snd = parselmouth.Sound(x.astype("float64"), sampling_frequency=sr)
    manip = call(snd, "To Manipulation", 0.01, PITCH_HZ[0], PITCH_HZ[1])
    pt = call(manip, "Extract pitch tier")
    n = int(call(pt, "Get number of points"))
    pts = [(call(pt, "Get time from index", i), call(pt, "Get value at index", i)) for i in range(1, n + 1)]
    st = np.array([12 * np.log2(f / 100.0) for _, f in pts])
    med = float(np.median(st))
    tier = call("Create PitchTier", "c", snd.xmin, snd.xmax)
    for (t, _), s in zip(pts, st):
        call(tier, "Add point", t, 100.0 * 2 ** ((med + p["shift_st"] + p["range_k"] * (s - med)) / 12))
    call([manip, tier], "Replace pitch tier")
    dur = call("Create DurationTier", "d", snd.xmin, snd.xmax)
    call(dur, "Add point", (snd.xmin + snd.xmax) / 2, 1.0 / (1.0 + p["rate"]))
    call([manip, dur], "Replace duration tier")
    run(f"random_initializeWithSeedUnsafelyButPredictably ({PRAAT_SEED})")
    y = np.asarray(call(manip, "Get resynthesis (overlap-add)").values[0], dtype="float64")
    y = shelf(y, sr, p["tilt_db"]) * 10 ** (p["gain_db"] / 20)
    peak = float(np.max(np.abs(y)))
    limit = 10 ** (PEAK_DBFS / 20)
    limited = 0.0
    if peak > limit:
        limited = 20 * np.log10(limit / peak)
        y = y * (limit / peak)
    return y, {"tier_points": n, "tier_median_st": round(med, 3), "seconds_in": round(len(x) / sr, 3),
               "seconds_out": round(len(y) / sr, 3), "peak_dbfs_before_limit": round(20 * np.log10(peak + 1e-12), 2),
               "peak_limit_db": round(float(limited), 2)}


def clicks(x, sr):
    import numpy as np
    f = np.fft.rfftfreq(len(x), 1 / sr)
    lo, hi = CLICK["band_hz"]
    hb = np.fft.irfft(np.fft.rfft(x) * ((f >= lo) & (f <= min(hi, sr / 2))), len(x))
    fl = int(sr * CLICK["frame_ms"] / 1000)
    m = len(hb) // fl
    e = 10 * np.log10((hb[: m * fl].reshape(m, fl) ** 2).mean(1) + 1e-12)
    floor = np.percentile(e, 99) - CLICK["floor_below_p99_db"]
    k = CLICK["neighbour_frames"]
    hits = [i for i in range(k, m - k) if e[i] >= floor and e[i] - e[i - k: i].mean() >= CLICK["rise_db"]
            and e[i] - e[i + 1: i + 1 + k].mean() >= CLICK["rise_db"]]
    return sum(1 for j, i in enumerate(hits) if j == 0 or i - hits[j - 1] > 1)


def voice(x, sr):
    import numpy as np
    import parselmouth
    from parselmouth.praat import call
    snd = parselmouth.Sound(x.astype("float64"), sampling_frequency=sr)
    h = np.asarray(call(snd, "To Harmonicity (cc)", 0.01, PITCH_HZ[0], 0.1, 1.0).values).reshape(-1)
    h = h[h > -100]
    pp = call(snd, "To PointProcess (periodic, cc)", PITCH_HZ[0], PITCH_HZ[1])
    return {"hnr_db": round(float(np.median(h)), 3) if h.size else None,
            "jitter_local": round(float(call(pp, "Get jitter (local)", 0, 0, 0.0001, 0.02, 1.3)), 6),
            "shimmer_local": round(float(call([snd, pp], "Get shimmer (local)", 0, 0, 0.0001, 0.02, 1.3, 1.6)), 6),
            "clicks": clicks(x, sr)}


def gate(m, base):
    r = {"hnr_drop_db": round(base["hnr_db"] - m["hnr_db"], 3), "jitter_ratio": round(m["jitter_local"] / base["jitter_local"], 3),
         "shimmer_ratio": round(m["shimmer_local"] / base["shimmer_local"], 3), "extra_clicks": m["clicks"] - base["clicks"]}
    r["pass"] = bool(r["hnr_drop_db"] <= GATE["hnr_drop_db"] and r["jitter_ratio"] <= GATE["jitter_ratio"]
                     and r["shimmer_ratio"] <= GATE["shimmer_ratio"] and r["extra_clicks"] <= GATE["extra_clicks"])
    return r


def main():
    ap = argparse.ArgumentParser()
    for k in ("--master", "--master-meta", "--out"):
        ap.add_argument(k, required=True)
    a = ap.parse_args()
    import numpy as np
    import parselmouth
    import soundfile as sf

    meta = json.loads(Path(a.master_meta).read_text(encoding="utf-8"))
    if sha_file(a.master) != meta["master_wav_sha256"]:
        raise SystemExit("master wav hash differs from its metadata")
    x, sr = sf.read(a.master, dtype="float64")
    if x.ndim > 1:
        x = x.mean(axis=1)
    out = Path(a.out)
    (out / "raw").mkdir(parents=True, exist_ok=False)
    base = voice(x, sr)
    receipt = {"schema": "galatea.voice-aesthetics.tier-refs-dsp/1", "route": "C", "lock_sha256": sha_file(HERE / "voice_profile.lock"),
               "script_sha256": sha_file(Path(__file__)), "master_line": meta["line"], "master_wav_sha256": meta["master_wav_sha256"],
               "text": meta["text"], "sample_rate": sr,
               "tools": {"praat-parselmouth": parselmouth.__version__, "praat": getattr(parselmouth, "PRAAT_VERSION", None),
                         "numpy": np.__version__, "soundfile": sf.__version__},
               "plan": PLAN, "null": NULL, "pitch_hz": PITCH_HZ, "praat_seed": PRAAT_SEED, "shelf": SHELF, "peak_dbfs": PEAK_DBFS, "gate": GATE, "click": CLICK,
               "master_voice": base, "controls": [], "jobs": [], "excluded_artifact": []}

    def make(name, p, subtype):
        y, info = process(x, sr, p)
        path = out / "raw" / f"{name}.wav"
        sf.write(path, y.astype("float32"), sr, subtype=subtype)
        m = voice(y, sr)
        # the float WAV header carries a PEAK timestamp, so audio_sha256 (float32 samples) is the run-independent identity
        return {"file": path.name, "wav_sha256": sha_file(path),
                "audio_sha256": hashlib.sha256(y.astype("float32").tobytes()).hexdigest(), "params": p, **info,
                "voice": m, "artifact": gate(m, base)}

    # the null control goes to Fish as written, so it is 16-bit PCM like the master and the selected references;
    # candidates stay float until select_refs.py trims and writes the chosen one as 16-bit PCM
    null = make("null-control", NULL, "PCM_16")
    receipt["controls"].append({"name": "null", **null})
    receipt["null_control_pass"] = null["artifact"]["pass"]
    for tier, p in PLAN.items():
        row = {"tier": tier, **make(f"{tier}-c1", p, "FLOAT")}
        (receipt["jobs"] if row["artifact"]["pass"] and receipt["null_control_pass"] else receipt["excluded_artifact"]).append(row)
    (out / "receipt.json").write_text(json.dumps(receipt, ensure_ascii=False, indent=1), encoding="utf-8")
    print(json.dumps({"master_voice": base, "null": null["artifact"],
                      **{r["tier"]: {"artifact": r["artifact"], "seconds_out": r["seconds_out"], "peak_limit_db": r["peak_limit_db"]}
                         for r in receipt["jobs"] + receipt["excluded_artifact"]},
                      "passed_on": [r["tier"] for r in receipt["jobs"]]}, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
