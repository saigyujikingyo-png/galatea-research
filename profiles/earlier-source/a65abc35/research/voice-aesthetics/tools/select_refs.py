"""Select one route-B tier reference per tier from tier_refs.py candidates (rules fixed before the data exist).

A candidate qualifies when:
- SPK-01 (campplus, spk01.py) cosine to the d11 master >= 0.75 (same person; stricter than the 0.70 floor);
- it meets >= 3 of the 4 STYLE-SPACE 5.5 core criteria for its tier, measured against the master itself
  (tier_measure.CORE: dHFR, dAR, dF0, RR) and breaks no hard limit;
- 5.0-10.5 s long, no breath event before the first or after the last voiced frame, at most one inside.
Among qualifying candidates the highest cosine wins. If none qualifies the tier is reported as NO_REFERENCE
(route B then skips that tier); nothing is relaxed after seeing the data.
Processing of the chosen clip: head/tail trim to 120 ms around the voiced span (lock whitelist); nothing else.

--derived-from-master (route C, tier_refs_dsp.py): the candidates are the master itself after pitch, duration and
spectral-shelf processing, which cannot add a breath. The master carries two user-approved inhales (attenuated 10 dB),
so the inner-breath limit, written for newly generated route-B audio, would reject the master itself; for route C it
is therefore not applied. The onset and tail conditions and every other rule stay as above. The laptop dry run also
showed the detector reading loud fricatives at its -12 dB edge as breaths once the shelf lowers them.

usage: python select_refs.py --refs DIR --spk JSON --master WAV --master-meta JSON --out DIR [--derived-from-master]
"""
import argparse
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import soundfile as sf

HERE = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(HERE / "tools"))
sys.path.insert(0, str(HERE))
from pick_master import analyse  # noqa: E402
from render_candidates import text_units  # noqa: E402
from tier_measure import CORE, HARD, feats, inside  # noqa: E402
from zh_numnorm import normalize  # noqa: E402

COS_MIN = 0.75
DUR = (5.0, 10.5)


def sha_file(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def main():
    ap = argparse.ArgumentParser()
    for k in ("--refs", "--spk", "--master", "--master-meta", "--out"):
        ap.add_argument(k, required=True)
    ap.add_argument("--derived-from-master", action="store_true")
    a = ap.parse_args()
    refs = Path(a.refs)
    rec = json.loads((refs / "receipt.json").read_text(encoding="utf-8"))
    spk = json.loads(Path(a.spk).read_text(encoding="utf-8"))["items"]
    meta = json.loads(Path(a.master_meta).read_text(encoding="utf-8"))
    syl = text_units(normalize(meta["text"]))["syllables_est"]
    base = feats(a.master, syl)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=False)
    xm, srm = sf.read(a.master, dtype="float32")
    report = {"schema": "galatea.voice-aesthetics.select-refs/1", "script_sha256": sha_file(Path(__file__)),
              "rules": {"cos_min": COS_MIN, "duration_s": DUR, "core": "tier_measure.CORE vs the master", "min_core": 3,
                        "breath": ("route C: no breath before the first or after the last voiced frame; inner events not limited "
                                   "(derived from the master, whose inhales are user-approved)") if a.derived_from_master
                        else "no breath before the first or after the last voiced frame, at most one inside"},
              "master_feats": base, "master_breath_events": analyse(xm, srm)["events"], "candidates": [], "chosen": {}}
    for j in rec["jobs"]:
        p = refs / "raw" / j["file"]
        f = feats(p, syl)
        x, sr = sf.read(p, dtype="float32")
        br = analyse(x, sr)
        fv, lv = br["first_voiced_s"], br["last_voiced_s"]
        onset = [e for e in br["events"] if e["start_s"] < fv + 0.05]
        tail = [e for e in br["events"] if e["end_s"] > lv - 0.05]
        d = {"dF0": f["f0_med_st"] - base["f0_med_st"], "RR": f["f0_range_st"] / base["f0_range_st"],
             "dHFR": f["hfr_db"] - base["hfr_db"], "dAR": f["ar_syl_s"] / base["ar_syl_s"] - 1}
        core = {k: bool(inside(d[k], lo, hi)) for k, (lo, hi, _) in CORE[j["tier"]].items()}
        hard = [k for k, (lo, hi) in HARD.items() if not inside(d[k], lo, hi)]
        key = f"{refs.name}/{j['file']}"
        cos = spk.get(key, {}).get("cos")
        trimmed = (lv + 0.12) - max(0.0, fv - 0.12)
        inner_ok = a.derived_from_master or len(br["events"]) - len(onset) - len(tail) <= 1
        ok = (cos is not None and cos >= COS_MIN and sum(core.values()) >= 3 and not hard and not onset and not tail
              and inner_ok and DUR[0] <= trimmed <= DUR[1])
        report["candidates"].append({"tier": j["tier"], "file": j["file"], "cos": cos, "deltas": {k: round(float(v), 3) for k, v in d.items()},
                                     "core_met": core, "hard": hard, "breath_events": len(br["events"]), "onset": len(onset),
                                     "tail": len(tail), "inner_breath_ok": bool(inner_ok), "trimmed_s": round(trimmed, 2),
                                     "qualifies": bool(ok)})
    for tier in sorted({c["tier"] for c in report["candidates"]}):
        q = [c for c in report["candidates"] if c["tier"] == tier and c["qualifies"]]
        if not q:
            report["chosen"][tier] = {"status": "NO_REFERENCE"}
            continue
        best = max(q, key=lambda c: c["cos"])
        x, sr = sf.read(refs / "raw" / best["file"], dtype="float32")
        br = analyse(x, sr)
        head = max(0, int((br["first_voiced_s"] - 0.12) * sr))
        tailx = min(len(x), int((br["last_voiced_s"] + 0.12) * sr))
        y = x[head:tailx]
        w = out / f"ref-{tier}.wav"
        sf.write(w, y, sr, subtype="PCM_16")
        m = {"schema": "galatea.voice-aesthetics.reference-master/1", "tier": tier, "line": meta["line"], "text": meta["text"],
             "source_file": best["file"], "source_wav_sha256": sha_file(refs / "raw" / best["file"]),
             "master_wav_sha256": sha_file(w), "duration_s": round(len(y) / sr, 3), "sample_rate": sr,
             "spk01_cos_to_d11": best["cos"], "deltas_vs_d11": best["deltas"],
             "processing": [{"trim_to_ms": 120, "rule": "lock post-processing whitelist"}]}
        (out / f"ref-{tier}.json").write_text(json.dumps(m, ensure_ascii=False, indent=1), encoding="utf-8")
        report["chosen"][tier] = {"status": "OK", **{k: m[k] for k in ("source_file", "master_wav_sha256", "duration_s", "spk01_cos_to_d11", "deltas_vs_d11")}}
    (out / "select-report.json").write_text(json.dumps(report, ensure_ascii=False, indent=1, default=lambda o: o.item() if hasattr(o, "item") else str(o)), encoding="utf-8")
    print(json.dumps(report["chosen"], ensure_ascii=False, indent=1))
    by = {}
    for c in report["candidates"]:
        by.setdefault(c["tier"], []).append(c)
    for tier, cs in by.items():
        print(tier, "qualifying", sum(c["qualifies"] for c in cs), "of", len(cs), "cos", [c["cos"] for c in cs])


if __name__ == "__main__":
    main()
