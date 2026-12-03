"""Onset breath check: inhale-like events before the first voiced frame of each render, and at the master's head/tail.

Uses pick_master.analyse (unvoiced, -45 to -12 dB below the clip's speech peak, spectral flatness > 0.15, >= 80 ms).
An onset event is one that starts before the first voiced frame + 50 ms. A tail event ends after the last voiced
frame - 50 ms (relevant for prompt-continuation modes, which continue from the end of the reference).

usage: python onset_breath.py OUT_JSON LABEL=GLOB [LABEL=GLOB ...]
"""
import glob
import json
import sys
from pathlib import Path

import numpy as np
import soundfile as sf

sys.path.insert(0, str(Path(__file__).resolve().parent))
from pick_master import analyse  # noqa: E402


def onset(path):
    x, sr = sf.read(path, dtype="float32")
    x = x.mean(axis=1) if x.ndim > 1 else x
    a = analyse(x, sr)
    fv, lv = a["first_voiced_s"], a["last_voiced_s"]
    return {"dur_s": round(len(x) / sr, 3), "first_voiced_s": round(fv, 3), "last_voiced_s": round(lv, 3),
            "onset_events": [e for e in a["events"] if e["start_s"] < fv + 0.05],
            "tail_events": [e for e in a["events"] if e["end_s"] > lv - 0.05], "all_events": len(a["events"])}


def main():
    out = Path(sys.argv[1])
    report = {"schema": "galatea.voice-aesthetics.onset-breath/1", "groups": {}, "files": {}}
    for spec in sys.argv[2:]:
        label, pattern = spec.split("=", 1)
        files = sorted(glob.glob(pattern))
        rows = {Path(f).name: onset(f) for f in files}
        report["files"][label] = rows
        on = [r for r in rows.values() if r["onset_events"]]
        peaks = [e["peak_rel_db"] for r in on for e in r["onset_events"]]
        report["groups"][label] = {"n": len(rows), "with_onset_inhale": len(on),
                                   "onset_peak_rel_db_median": round(float(np.median(peaks)), 2) if peaks else None,
                                   "lead_s_median": round(float(np.median([r["first_voiced_s"] for r in rows.values()])), 3) if rows else None,
                                   "with_tail_breath": sum(1 for r in rows.values() if r["tail_events"])}
    out.write_text(json.dumps(report, ensure_ascii=False, indent=1), encoding="utf-8")
    print(json.dumps(report["groups"], ensure_ascii=False, indent=1))
    for label, rows in report["files"].items():
        if label in ("MASTER",):
            print(label, json.dumps(rows, ensure_ascii=False))


if __name__ == "__main__":
    main()
