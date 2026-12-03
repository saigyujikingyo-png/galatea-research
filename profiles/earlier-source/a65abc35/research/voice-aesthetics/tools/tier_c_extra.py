"""Route C extras for the style-tier test r3: listening packs for the references and the null control, plus
voice-quality and carry-over measures of the Fish outputs. The tier pass rules stay in tier_measure.py; the reference
gates stay in tier_refs_dsp.py and select_refs.py.

Packs (loudness-normalised like every pack, so level differences such as the late-night -3 dB do not survive):
  refs-C.mp3  d11 master -> null control -> late-night -> curious -> tired, the clips Fish actually received;
  null-C.mp3  P01 and P02, seed 17: baseline (d11 master as reference) -> null control as reference.
Per Fish output: Praat HNR, jitter, shimmer and clicks (tier_refs_dsp.voice), each minus or over the baseline render
of the same text and seed; SPK-01 medians per variant from the output spk01.json.

Null-control carry-over flag, fixed here before the data exist: the null-control renders (processing with nothing
changed) count as indistinguishable from the baseline when, over the 16 same-text same-seed pairs, the medians stay
within |dF0| <= 0.3 st, |dHFR| <= 0.6 dB, |dAR| <= 0.03, |RR - 1| <= 0.08, dHNR >= -1.0 dB, jitter and shimmer
ratios <= 1.2, and the SPK-01 median is no more than 0.02 below the baseline's. Otherwise NULL_SHIFT: the
processing itself may carry into Fish output, and the user's ears decide.

usage: python tier_c_extra.py --dsp DIR --refs DIR --tiers DIR --spk JSON --master WAV --out DIR
"""
import argparse
import json
import shutil
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(HERE / "tools"))
sys.path.insert(0, str(HERE))

NULL_FLAG = {"dF0_abs_st": 0.3, "dHFR_abs_db": 0.6, "dAR_abs": 0.03, "RR_abs_dev": 0.08, "dHNR_min_db": -1.0,
             "jitter_ratio_max": 1.2, "shimmer_ratio_max": 1.2, "spk_drop_max": 0.02}
TIERS = ("late_night_low", "curious_light", "tired_flat")


def main():
    ap = argparse.ArgumentParser()
    for k in ("--dsp", "--refs", "--tiers", "--spk", "--master", "--out"):
        ap.add_argument(k, required=True)
    a = ap.parse_args()
    import numpy as np
    import soundfile as sf
    from render_candidates import text_units
    from tier_measure import feats, jsonable, playlist, sha_file
    from tier_refs_dsp import voice
    from zh_numnorm import normalize

    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=False)
    dsp_dir, ref_dir, tiers = Path(a.dsp), Path(a.refs), Path(a.tiers)
    dsp = json.loads((dsp_dir / "receipt.json").read_text(encoding="utf-8"))
    tr = json.loads((tiers / "receipt.json").read_text(encoding="utf-8"))
    spk = json.loads(Path(a.spk).read_text(encoding="utf-8"))["items"]
    raw = tiers / "raw"
    report = {"schema": "galatea.voice-aesthetics.tier-c-extra/1", "script_sha256": sha_file(Path(__file__)),
              "dsp_receipt_sha256": sha_file(dsp_dir / "receipt.json"), "tiers_receipt_sha256": sha_file(tiers / "receipt.json"),
              "select_report_sha256": sha_file(ref_dir / "select-report.json"), "output_spk01_sha256": sha_file(a.spk),
              "null_flag_rule": NULL_FLAG, "pack": {}}

    # ---- listening packs
    order = [("d11 master", Path(a.master)), ("null control", dsp_dir / "raw" / dsp["controls"][0]["file"])]
    for t in TIERS:
        w = ref_dir / f"ref-{t}.wav"
        if w.exists():
            order.append((f"{t} (selected, given to Fish)", w))
        else:
            c = next((j for j in dsp["jobs"] + dsp["excluded_artifact"] if j["tier"] == t), None)
            if c:
                order.append((f"{t} (not selected, not given to Fish)", dsp_dir / "raw" / c["file"]))
    report["pack"]["refs-C.mp3"] = playlist(out / "refs-C.mp3", [p for _, p in order], out / "wr", [1.2] * (len(order) - 1))
    report["pack"]["order_refs"] = [n for n, _ in order]
    nl = [raw / f"{g}-study_daily-{r}-s17.wav" for g in ("P01", "P02") for r in ("-", "N")]
    report["pack"]["null-C.mp3"] = playlist(out / "null-C.mp3", nl, out / "wn", [0.8, 1.6, 0.8])
    report["pack"]["order_null"] = [f"{g}:{'baseline' if r == '-' else 'null control'}" for g in ("P01", "P02") for r in ("-", "N")]
    for w in ("wr", "wn"):
        shutil.rmtree(out / w)

    # ---- voice quality of every output, paired with the baseline of the same text and seed
    V, S = {}, {}
    for j in tr["jobs"]:
        x, sr = sf.read(raw / j["wav"], dtype="float64")
        key = (j["group"], j["anchor"], j["cand"], j["seed"])
        V[key] = voice(x, sr)
        S[key] = spk.get(f"{tiers.name}/{j['wav']}", {}).get("cos")
    rows = []
    for (g, anc, cand, seed), v in V.items():
        if (anc, cand) == ("study_daily", "-"):
            continue
        b = V[(g, "study_daily", "-", seed)]
        rows.append({"group": g, "anchor": anc, "cand": cand, "seed": seed, "dHNR_db": v["hnr_db"] - b["hnr_db"],
                     "jitter_ratio": v["jitter_local"] / b["jitter_local"], "shimmer_ratio": v["shimmer_local"] / b["shimmer_local"],
                     "dclicks": v["clicks"] - b["clicks"]})
    report["voice_rows"] = rows
    variants = sorted({(k[1], k[2]) for k in V})
    report["voice_summary"] = {}
    for anc, cand in variants:
        keys = [k for k in V if (k[1], k[2]) == (anc, cand)]
        sub = [r for r in rows if (r["anchor"], r["cand"]) == (anc, cand)]
        cos = [S[k] for k in keys if S[k] is not None]
        report["voice_summary"][f"{anc}/{cand}"] = {
            "n": len(keys), "hnr_db_median": round(float(np.median([V[k]["hnr_db"] for k in keys])), 3),
            "jitter_median": round(float(np.median([V[k]["jitter_local"] for k in keys])), 5),
            "shimmer_median": round(float(np.median([V[k]["shimmer_local"] for k in keys])), 5),
            "clicks_total": int(sum(V[k]["clicks"] for k in keys)),
            "spk01_median": round(float(np.median(cos)), 4) if cos else None,
            **({"dHNR_db_median": round(float(np.median([r["dHNR_db"] for r in sub])), 3),
                "jitter_ratio_median": round(float(np.median([r["jitter_ratio"] for r in sub])), 3),
                "shimmer_ratio_median": round(float(np.median([r["shimmer_ratio"] for r in sub])), 3),
                "dclicks_total": int(sum(r["dclicks"] for r in sub))} if sub else {})}

    # ---- null-control carry-over (tier_measure feats, same pairing)
    syl = {g: text_units(normalize(t))["syllables_est"] for g, t in tr["groups"].items()}
    nrows = []
    for g in tr["groups"]:
        for seed in tr["seeds"]:
            fb = feats(raw / f"{g}-study_daily---s{seed}.wav", syl[g])
            fn = feats(raw / f"{g}-study_daily-N-s{seed}.wav", syl[g])
            nrows.append({"group": g, "seed": seed, "dF0": fn["f0_med_st"] - fb["f0_med_st"], "RR": fn["f0_range_st"] / fb["f0_range_st"],
                          "dHFR": fn["hfr_db"] - fb["hfr_db"], "dAR": fn["ar_syl_s"] / fb["ar_syl_s"] - 1,
                          "dH12": (fn["h12_db"] - fb["h12_db"]) if fn["h12_db"] is not None and fb["h12_db"] is not None else None})
    med = {k: round(float(np.median([r[k] for r in nrows if r[k] is not None])), 3) for k in ("dF0", "RR", "dHFR", "dAR", "dH12")}
    vs, bs = report["voice_summary"]["study_daily/N"], report["voice_summary"]["study_daily/-"]
    spk_drop = (bs["spk01_median"] - vs["spk01_median"]) if vs["spk01_median"] is not None and bs["spk01_median"] is not None else None
    checks = {"dF0": abs(med["dF0"]) <= NULL_FLAG["dF0_abs_st"], "dHFR": abs(med["dHFR"]) <= NULL_FLAG["dHFR_abs_db"],
              "dAR": abs(med["dAR"]) <= NULL_FLAG["dAR_abs"], "RR": abs(med["RR"] - 1) <= NULL_FLAG["RR_abs_dev"],
              "dHNR": vs["dHNR_db_median"] >= NULL_FLAG["dHNR_min_db"], "jitter": vs["jitter_ratio_median"] <= NULL_FLAG["jitter_ratio_max"],
              "shimmer": vs["shimmer_ratio_median"] <= NULL_FLAG["shimmer_ratio_max"],
              "spk": spk_drop is not None and spk_drop <= NULL_FLAG["spk_drop_max"]}
    report["null_control"] = {"pairs": len(nrows), "rows": nrows, "medians": med, "spk01_drop_vs_baseline": spk_drop,
                              "checks": checks, "flag": "CLEAN" if all(checks.values()) else "NULL_SHIFT"}
    (out / "extra-report.json").write_text(json.dumps(report, ensure_ascii=False, indent=1, default=jsonable), encoding="utf-8")
    print(json.dumps({"null_control": {k: report["null_control"][k] for k in ("medians", "spk01_drop_vs_baseline", "checks", "flag")},
                      "voice_summary": report["voice_summary"], "pack": report["pack"]}, ensure_ascii=False, indent=1, default=jsonable))


if __name__ == "__main__":
    main()
