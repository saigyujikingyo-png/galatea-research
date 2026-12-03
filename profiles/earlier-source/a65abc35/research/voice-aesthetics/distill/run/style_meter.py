"""Style meter v1: continuous 4-D style labels for accepted teacher clips (STYLE-SPACE section 4, r8).

Every accepted clip is labelled by what it sounds like, not by the anchor that chose its reference (user 2026-11-26).
The label is the clip's deviation from what the baseline voice (the d11 master as Fish reference) does with the same
text: a text effect such as a question's rising pitch must not count as style.

  baseline   per acoustic feature, the best estimate of the baseline voice reading this text:
               text model   ridge regression on text features over accepted baseline-reference clips whose measure
                            is reliable (lambda scaled by n, robust refit without |residual - median| > 3.5 MAD);
                            a clip of the fit set gets its leave-one-TEXT-out prediction (block closed form), so
                            neither the clip nor a sibling take of the same text shapes its own baseline
               same text    the other accepted baseline-reference takes of the same text with a reliable measure
                            (distinct seeds; never the clip itself or a same-seed twin), averaged
             combined by precision: w = m / (m + k), k = take variance / text-model misfit variance (estimated from
             texts with two or more reliable baseline takes), m = number of other takes; w = 0 without other takes.
             For a baseline-reference clip w is capped at 0.5, so two seeds of one d11 line never become each
             other's whole baseline (mirror-image labels)
  deltas     dF0 (st), RR = range ratio, dHFR, dH12, dCPPS, dHNR (dB), AR ratio
  coords     STYLE-SPACE section 3 mappings (design values), order [energy, pace_relax, breath_close, brightness]:
               e = dHFR/3 above 0, dHFR/4 below;  p = -ln(AR ratio)/ln(1.25)
               b = 0.5*dH12/4 + 0.5*(-dCPPS)/2.5;  v = 0.5*dF0/2 + 0.5*ln(RR)/ln(1.5)
  reliable   measures need enough material (RELIABLE): an axis whose inputs are unreliable on a short clip gets no
             measured value, raises no reject, and is filled from its reference's median in the labels step
  hard       limits relative to the baseline on reliable measures (STYLE-SPACE 3, METRICS F0-02 and 2.6); a
             reliable coordinate outside [-1, 1] is a reject as well (STYLE-SPACE section 1)

Subcommands (numpy; voice also needs praat-parselmouth):
  voice   per clip VQ-02 CPPS and VQ-01 HNR, voiced-frame medians (Praat parameters in VOICE)
  fit     text model and shrinkage constants from jobs, feats, voice and QC pass-1 verdicts -> meter JSON (frozen)
  apply   meter JSON + the same inputs -> per-clip baseline, deltas, coords, reliability, hard fails (JSONL)
  report  meter JSONL + final QC verdicts -> labels JSONL (reference-median fill for unreliable axes) and a report

usage:
  python style_meter.py voice  --items JSONL --out JSONL [--procs N]
  python style_meter.py fit    --jobs JSONL --feats JSONL --voice JSONL --qc QC.jsonl --out METER.json
  python style_meter.py apply  --meter METER.json --jobs JSONL --feats JSONL --voice JSONL --qc QC.jsonl --out JSONL
  python style_meter.py report --meter-out JSONL --jobs JSONL --qc QC.jsonl --out REPORT.json --labels LABELS.jsonl
"""
import argparse
import collections
import hashlib
import json
import math
import re
import sys
from pathlib import Path

AXES = ("energy", "pace_relax", "breath_close", "brightness")
BASELINE_REFS = ("d11-master",)
FEATS = ("f0", "lrng", "hfr", "h12", "cpps", "lar", "hnr")   # f0 st, ln range st, HFR dB, H1-H2 dB, CPPS dB, ln AR, HNR dB
CATEGORIES = ("code_mix_work", "daily_life", "explain_breath", "emotional_steady", "banter_curious", "duplex_short",
              "read_hard", "pure_en")
TEXT_FEATS = ("lsyl", "en_frac", "q", "ex", "ell", "inner_punct", "ack") + tuple(f"cat_{c}" for c in CATEGORIES[1:])
RIDGE_LAMBDA = 0.05            # times n: mild shrinkage in standardised units
TRIM_Z = 3.5
HARD = {"dF0": (-3.0, 3.0), "RR": (0.55, 1.6), "dHFR": (None, 4.0), "dH12": (None, 6.0), "dCPPS": (-3.0, None),
        "dHNR": (-6.0, None), "AR_ratio": (1 / 1.3, 1.2)}
FLAG_LIMITS = {"AR_abs": (3.2, 6.2)}   # STYLE-SPACE 3.2 absolute bound on an uncalibrated proxy: flag until the pilot
RELIABLE = {"voiced_frames_f0": 20, "voiced_frames_rr": 60, "syllables_ar": 4, "speech_s_ar": 0.6, "cpp_frames": 20}
MEASURE_NEEDS = {"dF0": "f0", "RR": "rr", "dHFR": "f0", "dH12": "voice", "dCPPS": "voice", "dHNR": "voice",
                 "AR_ratio": "ar", "AR_abs": "ar"}
FEATURE_NEEDS = {"f0": "f0", "lrng": "rr", "hfr": "f0", "h12": "f0", "cpps": "voice", "lar": "ar", "hnr": "voice"}
W_CAP_BASELINE = 0.5
AXIS_NEEDS = {"energy": ("f0",), "pace_relax": ("ar",), "breath_close": ("f0", "voice"), "brightness": ("f0", "rr")}
VOICE = {"cepstrogram": [60.0, 0.002, 5000.0, 50.0], "smooth": [0.02, 0.0005],
         "peak_prominence": [60.0, 600.0, "parabolic", 0.001, 0.0, "Straight", "Robust"],
         "pitch_cc": [0.01, 100.0, 15, "no", 0.03, 0.45, 0.01, 0.35, 0.14, 600.0],
         "harmonicity_cc": {"time_step": 0.01, "minimum_pitch": 75.0, "silence_threshold": 0.1, "periods_per_window": 1.0}}
TOKEN_RE = re.compile(r"[一-鿿]|[A-Za-z][A-Za-z'\-]*")


def read_jsonl(p):
    return [json.loads(l) for l in Path(p).read_text(encoding="utf-8").splitlines() if l.strip()]


def sha_lf(p):
    return hashlib.sha256(Path(p).read_bytes().replace(b"\r\n", b"\n")).hexdigest()


def sha_file(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


# ---------------------------------------------------------------- features
def text_features(text, category, subcat, syllables):
    toks = TOKEN_RE.findall(text)
    en = sum(1 for t in toks if t[0].isascii())
    end = text.rstrip()[-1:] if text.strip() else ""
    x = {"lsyl": math.log(max(1.0, float(syllables))), "en_frac": en / max(1, len(toks)),
         "q": float(end in "？?"), "ex": float(end in "！!"), "ell": float("……" in text or "..." in text),
         "inner_punct": float(len(re.findall(r"[，,、；;：:]", text))),
         "ack": float(subcat in ("backchannel", "think_opener"))}
    for c in CATEGORIES[1:]:
        x[f"cat_{c}"] = float(category == c)
    return [x[k] for k in TEXT_FEATS]


def acoustic(f, v):
    """Feature vector in FEATS order, or None when a measurement is missing."""
    try:
        vals = (f["f0_med_st"], math.log(f["f0_range_st"]), f["hfr_db"], f["h12_db"], v["cpps_db"],
                math.log(f["ar_syl_s"]), v["hnr_db"])
    except (KeyError, TypeError, ValueError):
        return None
    return list(vals) if all(x is not None and math.isfinite(x) for x in vals) else None


def reliability(f, v):
    vf = f.get("voiced_frames") or 0
    return {"f0": vf >= RELIABLE["voiced_frames_f0"], "rr": vf >= RELIABLE["voiced_frames_rr"],
            "ar": (f.get("syllables_est") or 0) >= RELIABLE["syllables_ar"] and (f.get("speech_s") or 0) >= RELIABLE["speech_s_ar"],
            "voice": (v.get("voiced_cpp_frames") or 0) >= RELIABLE["cpp_frames"]}


def text_key(t):
    return re.sub(r"\s+", " ", t.strip())


def text_hash(t):
    return hashlib.sha256(text_key(t).encode("utf-8")).hexdigest()[:16]


def load(jobs_p, feats_p, voice_p, qc_p):
    jobs = {j["job_id"]: j for j in read_jsonl(jobs_p)}
    feats = {r["job_id"]: r for r in read_jsonl(feats_p)}
    voice = {r["job_id"]: r for r in read_jsonl(voice_p)}
    accept = {r["job_id"]: bool(r["accept"]) for r in read_jsonl(qc_p)}
    rows = {}
    for jid, j in jobs.items():
        f, v = feats.get(jid, {}), voice.get(jid, {})
        syl = f.get("syllables_est")
        rows[jid] = {"job": j, "y": acoustic(f, v), "accept": accept.get(jid, False), "rel": reliability(f, v),
                     "ar_abs": f.get("ar_syl_s"),
                     "x": text_features(j["content"], j.get("category"), j.get("subcat"), syl) if syl else None}
    return rows


def is_base(r):
    return r["accept"] and r["y"] is not None and r["x"] is not None and r["job"].get("teacher_ref") in BASELINE_REFS


# ---------------------------------------------------------------- text model
def ridge(X, y, lam):
    """Ridge with an unpenalised intercept on standardised columns; returns the pieces the block LOO needs."""
    import numpy as np
    mu, sd = X.mean(0), X.std(0)
    sd[sd == 0] = 1.0
    Z = (X - mu) / sd
    b0 = y.mean()
    A = np.linalg.inv(Z.T @ Z + lam * len(y) * np.eye(Z.shape[1]))
    coef = A @ Z.T @ (y - b0)
    return mu, sd, coef, b0, A, Z


def fit(rows):
    """Per feature: robust ridge on the reliable accepted baseline clips; leave-one-text-out predictions for them.
    Block identity for linear smoothers: the residuals of group G fitted without G are (I - H_GG)^-1 e_G, with
    H = 1/n + Z A Z' (standardisation kept fixed)."""
    import numpy as np
    base_ids = sorted(jid for jid, r in rows.items() if is_base(r))
    model, loo = {}, collections.defaultdict(dict)
    for k, name in enumerate(FEATS):
        ids = [j for j in base_ids if rows[j]["rel"].get(FEATURE_NEEDS[name])]
        if len(ids) < 3 * len(TEXT_FEATS):
            raise SystemExit(f"{name}: only {len(ids)} reliable accepted baseline clips; need >= {3 * len(TEXT_FEATS)}")
        X = np.array([rows[j]["x"] for j in ids], dtype=float)
        y = np.array([rows[j]["y"][k] for j in ids], dtype=float)
        mu, sd, coef, b0, A, Z = ridge(X, y, RIDGE_LAMBDA)
        res = y - (b0 + Z @ coef)
        med = float(np.median(res))
        mad = float(np.median(np.abs(res - med))) * 1.4826 or float(res.std()) or 1.0
        keep = np.abs(res - med) <= TRIM_Z * mad
        idk = [j for j, kk in zip(ids, keep) if kk]
        yk = y[keep]
        mu, sd, coef, b0, A, Z = ridge(X[keep], yk, RIDGE_LAMBDA)
        e = yk - (b0 + Z @ coef)
        n = len(yk)
        groups = collections.defaultdict(list)
        for i, j in enumerate(idk):
            groups[text_key(rows[j]["job"]["content"])].append(i)
        loo_res, max_lev = np.empty(n), 0.0
        for ix in groups.values():
            ix = np.array(ix)
            hgg = 1.0 / n + Z[ix] @ A @ Z[ix].T
            max_lev = max(max_lev, float(np.max(np.diag(hgg))))
            try:
                loo_res[ix] = np.linalg.solve(np.eye(len(ix)) - hgg, e[ix])
            except np.linalg.LinAlgError:                              # whole-leverage group: no honest prediction
                loo_res[ix] = np.nan
        for i, j in enumerate(idk):
            if np.isfinite(loo_res[i]):
                loo[j][name] = float(yk[i] - loo_res[i])
                loo[j]["_text"] = text_hash(rows[j]["job"]["content"])
        ok = np.isfinite(loo_res)
        model[name] = {"mu": mu.tolist(), "sd": sd.tolist(), "coef": coef.tolist(), "intercept": float(b0),
                       "n_fit": n, "n_trimmed": int((~keep).sum()), "n_texts": len(groups),
                       "loo_text_resid_sd": float(loo_res[ok].std()) if ok.any() else None, "max_text_leverage": max_lev}
    return model, dict(loo)


def predict(model, x):
    out = []
    for name in FEATS:
        m = model[name]
        z = [(xi - mu) / sd for xi, mu, sd in zip(x, m["mu"], m["sd"])]
        out.append(m["intercept"] + sum(c * zi for c, zi in zip(m["coef"], z)))
    return out


def base_pred(meter, jid, r):
    """Text-model baseline: the leave-one-text-out prediction for a fit-set clip of this very text, else the model."""
    loo = meter.get("loo_pred", {}).get(jid)
    p = predict(meter["text_model"], r["x"])
    if not loo or loo.get("_text") != text_hash(r["job"]["content"]):   # another run reusing a job id: plain model
        return p
    return [loo.get(name, p[k]) for k, name in enumerate(FEATS)]


def shrinkage(meter, rows):
    """Per feature, over reliable accepted baseline takes: take variance (within text, distinct seeds) and text-model
    misfit variance (leave-one-text-out residual variance minus take variance) -> k = take / misfit."""
    out = {}
    for k, name in enumerate(FEATS):
        by_text = collections.defaultdict(dict)
        for jid, r in rows.items():
            if is_base(r) and r["rel"].get(FEATURE_NEEDS[name]):
                by_text[text_key(r["job"]["content"])].setdefault(r["job"].get("seed"), jid)
        ss, dof = 0.0, 0
        for takes in by_text.values():
            if len(takes) >= 2:
                ys = [rows[j]["y"][k] for j in takes.values()]
                m = sum(ys) / len(ys)
                ss += sum((v - m) ** 2 for v in ys)
                dof += len(ys) - 1
        res = [rows[j]["y"][k] - base_pred(meter, j, rows[j])[k] for t in by_text.values() for j in t.values()]
        total = sum(e * e for e in res) / max(1, len(res))
        if not dof:
            out[name] = {"take_var": None, "misfit_var": None, "k": None, "texts_with_2plus_takes": 0}
            continue
        take = ss / dof
        misfit = max(total - take, 0.05 * take, 1e-9)
        out[name] = {"take_var": round(take, 6), "misfit_var": round(misfit, 6), "k": round(take / misfit, 4),
                     "texts_with_2plus_takes": sum(1 for t in by_text.values() if len(t) >= 2)}
    return out


# ---------------------------------------------------------------- deltas and coordinates
def coords_from(d):
    e = d["dHFR"] / 3.0 if d["dHFR"] >= 0 else d["dHFR"] / 4.0
    p = -math.log(d["AR_ratio"]) / math.log(1.25)
    b = 0.5 * d["dH12"] / 4.0 + 0.5 * (-d["dCPPS"]) / 2.5
    v = 0.5 * d["dF0"] / 2.0 + 0.5 * math.log(d["RR"]) / math.log(1.5)
    return [e, p, b, v]


def hard_fails(d, rel, hard=HARD, prefix="HARD"):
    out = []
    for k, (lo, hi) in hard.items():
        if k not in d or d[k] is None or not rel.get(MEASURE_NEEDS[k], True):
            continue
        if (lo is not None and d[k] < lo) or (hi is not None and d[k] > hi):
            out.append(f"{prefix}:{k}")
    return out


def apply_rows(meter, rows):
    hard = {k: tuple(v) for k, v in meter.get("hard", HARD).items()}
    shrink = meter.get("shrinkage", {})
    takes = collections.defaultdict(list)
    for jid, r in rows.items():
        if is_base(r):
            takes[text_key(r["job"]["content"])].append(jid)
    out = []
    for jid, r in rows.items():
        rec = {"job_id": jid, "row_id": r["job"].get("row_id"), "teacher_ref": r["job"].get("teacher_ref"),
               "anchor": r["job"].get("anchor"), "seed": r["job"].get("seed")}
        if r["y"] is None or r["x"] is None:
            rec["status"] = "NO_FEATURES"
            out.append(rec)
            continue
        same_take = (r["job"].get("teacher_ref"), r["job"].get("seed"))
        others = {}
        for o in takes.get(text_key(r["job"]["content"]), []):
            oj = rows[o]["job"]
            if o != jid and (oj.get("teacher_ref"), oj.get("seed")) != same_take:
                others.setdefault(oj.get("seed"), o)              # one take per seed: twins count once
        pred = base_pred(meter, jid, r)
        m = len(others)
        is_baseline_ref = r["job"].get("teacher_ref") in BASELINE_REFS
        base, ws, ms = [], [], []
        for k, name in enumerate(FEATS):
            oth = [o for o in others.values() if rows[o]["rel"].get(FEATURE_NEEDS[name])]
            kk = (shrink.get(name) or {}).get("k")
            w = 0.0 if (not oth or kk is None) else len(oth) / (len(oth) + kk)
            if is_baseline_ref:
                w = min(w, W_CAP_BASELINE)
            group = sum(rows[o]["y"][k] for o in oth) / len(oth) if oth else 0.0
            base.append(w * group + (1 - w) * pred[k])
            ws.append(round(w, 3))
            ms.append(len(oth))
        rec["baseline"] = {"source": "same_text+text_model" if any(ws) else "text_model", "other_takes": m,
                           "w": dict(zip(FEATS, ws)), "m": dict(zip(FEATS, ms))}
        y = dict(zip(FEATS, r["y"]))
        b = dict(zip(FEATS, base))
        d = {"dF0": y["f0"] - b["f0"], "RR": math.exp(y["lrng"] - b["lrng"]), "dHFR": y["hfr"] - b["hfr"],
             "dH12": y["h12"] - b["h12"], "dCPPS": y["cpps"] - b["cpps"], "dHNR": y["hnr"] - b["hnr"],
             "AR_ratio": math.exp(y["lar"] - b["lar"]), "AR_abs": r["ar_abs"]}
        rel = r["rel"]
        raw = coords_from(d)
        ok_axis = [all(rel.get(n, False) for n in AXIS_NEEDS[a]) for a in AXES]
        d["dH12_adjF0"] = d["dH12"] - (meter.get("h12_f0") or {}).get("slope_db_per_st", 0.0) * d["dF0"]
        rec.update(status="OK", deltas={k: round(v, 4) for k, v in d.items()}, reliable=rel,
                   coords_raw=[round(c, 4) for c in raw],
                   coords=[round(min(1.0, max(-1.0, c)), 4) if ok else None for c, ok in zip(raw, ok_axis)],
                   out_of_range=[AXES[i] for i, c in enumerate(raw) if ok_axis[i] and abs(c) > 1.0],
                   unreliable_axes=[AXES[i] for i, ok in enumerate(ok_axis) if not ok],
                   hard=hard_fails(d, rel, hard),
                   flags=hard_fails(d, rel, {k: tuple(v) for k, v in meter.get("flag_limits", FLAG_LIMITS).items()}, "LIMIT"))
        out.append(rec)
    return out


def h12_f0_slope(meter, rows):
    """Uncorrected H1-H2 moves with F0 inside one voice (H2 slides along the F1 skirt). Slope of the baseline clips'
    leave-one-out residual H1-H2 on residual F0 (dB per st), reported and stored as dH12_adjF0 only."""
    import numpy as np
    pts = []
    for jid, r in rows.items():
        if is_base(r) and r["rel"]["f0"] and r["rel"]["voice"]:
            p = base_pred(meter, jid, r)
            pts.append((r["y"][0] - p[0], r["y"][3] - p[3]))
    if len(pts) < 20:
        return {"slope_db_per_st": 0.0, "n": len(pts), "note": "too few baseline clips; no adjustment"}
    x, y = np.array(pts).T
    if x.std() < 0.1:
        return {"slope_db_per_st": 0.0, "n": len(pts), "f0_resid_sd": float(x.std()), "note": "baseline F0 spread too small"}
    return {"slope_db_per_st": round(float(np.polyfit(x, y, 1)[0]), 4), "n": len(pts),
            "f0_resid_sd": round(float(x.std()), 4), "r": round(float(np.corrcoef(x, y)[0, 1]), 4)}


# ---------------------------------------------------------------- labels and report
def icc1(pairs):
    """One-way random ICC(1) for k=2 measurements per row."""
    n = len(pairs)
    if n < 3:
        return None
    grand = sum(a + b for a, b in pairs) / (2 * n)
    msb = 2 * sum(((a + b) / 2 - grand) ** 2 for a, b in pairs) / (n - 1)
    msw = sum((a - b) ** 2 / 2 for a, b in pairs) / n
    return (msb - msw) / (msb + msw) if msb + msw > 0 else None


def quant(xs, q):
    xs = sorted(xs)
    if not xs:
        return None
    i = (len(xs) - 1) * q
    lo, hi = int(math.floor(i)), int(math.ceil(i))
    return xs[lo] + (xs[hi] - xs[lo]) * (i - lo)


def labels(meter_rows, accept):
    """Accepted clips -> 4 floats each. An unreliable axis takes the median of its reference's reliable accepted
    clips (the reference is the main driver of style; recorded in imputed)."""
    ok = [r for r in meter_rows if r.get("status") == "OK" and accept.get(r["job_id"])]
    med = collections.defaultdict(dict)
    for ref in {r["teacher_ref"] for r in ok}:
        for i, a in enumerate(AXES):
            vals = [r["coords"][i] for r in ok if r["teacher_ref"] == ref and r["coords"][i] is not None]
            med[ref][a] = round(quant(vals, .5), 4) if vals else 0.0
    out = []
    for r in ok:
        c = [r["coords"][i] if r["coords"][i] is not None else med[r["teacher_ref"]][a] for i, a in enumerate(AXES)]
        out.append({"job_id": r["job_id"], "row_id": r["row_id"], "teacher_ref": r["teacher_ref"], "style": c,
                    "imputed": [a for i, a in enumerate(AXES) if r["coords"][i] is None]})
    return out, {k: dict(v) for k, v in med.items()}


def report(meter_rows, labs, medians):
    ok = {r["job_id"]: r for r in meter_rows if r.get("status") == "OK"}
    per_ref = collections.defaultdict(list)
    for l in labs:
        per_ref[l["teacher_ref"]].append(l)
    rep = {"labelled": len(labs), "imputed_axes": dict(collections.Counter(a for l in labs for a in l["imputed"])),
           "reference_medians_for_fill": medians, "per_reference": {}, "eta2_by_reference": {}, "seed_icc1": {},
           "axis_corr": {}, "baseline_sources": dict(collections.Counter(ok[l["job_id"]]["baseline"]["source"] for l in labs))}
    for ref, ls in sorted(per_ref.items()):
        rep["per_reference"][ref] = {"n": len(ls)}
        for i, a in enumerate(AXES):
            vals = [l["style"][i] for l in ls if a not in l["imputed"]]
            rep["per_reference"][ref][a] = {"measured": len(vals), "p10": round(quant(vals, .1), 3) if vals else None,
                                            "median": round(quant(vals, .5), 3) if vals else None,
                                            "p90": round(quant(vals, .9), 3) if vals else None}
    for i, a in enumerate(AXES):
        meas = [l for l in labs if a not in l["imputed"]]
        if len(meas) < 3:
            continue
        allv = [l["style"][i] for l in meas]
        m = sum(allv) / len(allv)
        sst = sum((x - m) ** 2 for x in allv)
        groups = collections.defaultdict(list)
        for l in meas:
            groups[l["teacher_ref"]].append(l["style"][i])
        ssb = sum(len(v) * (sum(v) / len(v) - m) ** 2 for v in groups.values())
        rep["eta2_by_reference"][a] = round(ssb / sst, 3) if sst > 0 else None
        rep["seed_icc1"][a] = {}
        for kind, refs in (("baseline_reference", BASELINE_REFS), ("other_references", None)):
            by_row = collections.defaultdict(list)
            for l in meas:
                if (l["teacher_ref"] in BASELINE_REFS) == (refs is not None):
                    by_row[l["row_id"]].append(l["style"][i])
            pairs = [(v[0], v[1]) for v in by_row.values() if len(v) == 2]
            icc = icc1(pairs)
            rep["seed_icc1"][a][kind] = {"rows": len(pairs), "icc1": round(icc, 3) if icc is not None else None}
        for j in range(i + 1, len(AXES)):
            both = [l for l in labs if a not in l["imputed"] and AXES[j] not in l["imputed"]]
            if len(both) < 3:
                continue
            xa, xb = [l["style"][i] for l in both], [l["style"][j] for l in both]
            ma, mb = sum(xa) / len(xa), sum(xb) / len(xb)
            cov = sum((p - ma) * (q - mb) for p, q in zip(xa, xb))
            den = math.sqrt(sum((p - ma) ** 2 for p in xa) * sum((q - mb) ** 2 for q in xb))
            rep["axis_corr"][f"{a}~{AXES[j]}"] = round(cov / den, 3) if den > 0 else None
    rep["note"] = ("seed ICC on baseline-reference rows is biased low: each take's baseline includes its sibling "
                   "take; read the other_references figure for reliability")
    return rep


# ---------------------------------------------------------------- voice measures (praat-parselmouth)
def voice_one(path):
    import numpy as np
    import parselmouth
    from parselmouth.praat import call
    s = parselmouth.Sound(str(path))
    pcg = call(s, "To PowerCepstrogram", *VOICE["cepstrogram"])
    sm = call(pcg, "Smooth", *VOICE["smooth"])
    pitch = call(s, "To Pitch (cc)", *VOICE["pitch_cc"])
    cpp = []
    for i in range(1, call(pitch, "Get number of frames") + 1):
        if np.isfinite(call(pitch, "Get value in frame", i, "Hertz")):
            pc = call(sm, "To PowerCepstrum (slice)", call(pitch, "Get time from frame number", i))
            cpp.append(call(pc, "Get peak prominence", *VOICE["peak_prominence"]))
    h = s.to_harmonicity_cc(**VOICE["harmonicity_cc"]).values[0]
    h = h[h > -200]
    return {"cpps_db": float(np.median(cpp)) if cpp else None, "hnr_db": float(np.median(h)) if h.size else None,
            "voiced_cpp_frames": len(cpp)}


def _voice_item(it):
    try:
        return {"job_id": it["job_id"], **voice_one(it["path"])}
    except Exception as e:  # recorded; the meter treats the clip as NO_FEATURES
        return {"job_id": it["job_id"], "error": f"{type(e).__name__}: {e}"[:200]}


def cmd_voice(a):
    out = Path(a.out)
    done = {r["job_id"] for r in read_jsonl(out)} if out.exists() else set()
    todo = [it for it in read_jsonl(a.items) if it["job_id"] not in done]
    if a.procs > 1:
        import multiprocessing as mp
        with mp.Pool(a.procs) as pool, open(out, "a", encoding="utf-8") as f:
            for r in pool.imap(_voice_item, todo, chunksize=4):
                f.write(json.dumps(r) + "\n")
    else:
        with open(out, "a", encoding="utf-8") as f:
            for it in todo:
                f.write(json.dumps(_voice_item(it)) + "\n")


def cmd_fit(a):
    rows = load(a.jobs, a.feats, a.voice, a.qc)
    model, loo = fit(rows)
    meter = {"schema": "galatea.voice-distill.style-meter/1", "version": "v1", "axes": list(AXES),
             "baseline_refs": list(BASELINE_REFS), "feats": list(FEATS), "text_feats": list(TEXT_FEATS),
             "ridge_lambda_times_n": RIDGE_LAMBDA, "trim_z": TRIM_Z, "hard": HARD, "flag_limits": FLAG_LIMITS,
             "reliable": RELIABLE,
             "voice_params": VOICE, "feature_needs": FEATURE_NEEDS, "w_cap_baseline": W_CAP_BASELINE,
             "mapping": "STYLE-SPACE r8 section 4 (see module docstring)",
             "inputs_sha256": {k: sha_file(getattr(a, k)) for k in ("jobs", "feats", "voice", "qc")},
             "script_sha256_lf": sha_lf(__file__), "text_model": model, "loo_pred": loo}
    meter["shrinkage"] = shrinkage(meter, rows)
    meter["h12_f0"] = h12_f0_slope(meter, rows)
    Path(a.out).write_text(json.dumps(meter, indent=1), encoding="utf-8")
    print(json.dumps({"text_model": {k: {kk: v[kk] for kk in ("n_fit", "n_trimmed", "n_texts", "loo_text_resid_sd",
                                                                "max_text_leverage")} for k, v in model.items()},
                      "shrinkage": meter["shrinkage"], "h12_f0": meter["h12_f0"]}, indent=1))


def cmd_apply(a):
    meter = json.loads(Path(a.meter).read_text(encoding="utf-8"))
    if meter.get("script_sha256_lf") != sha_lf(__file__):
        raise SystemExit("this script differs from the one that fitted the meter; refit or use the fitting script")
    rows = load(a.jobs, a.feats, a.voice, a.qc)
    out = apply_rows(meter, rows)
    Path(a.out).write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in out), encoding="utf-8")
    print(json.dumps({"clips": len(out), "status": dict(collections.Counter(r["status"] for r in out)),
                      "unreliable_axes": dict(collections.Counter(x for r in out for x in r.get("unreliable_axes", []))),
                      "hard": dict(collections.Counter(x for r in out for x in r.get("hard", [])))}, indent=1))


def cmd_report(a):
    rows = read_jsonl(a.meter_out)
    accept = {r["job_id"]: bool(r["accept"]) for r in read_jsonl(a.qc)}
    labs, medians = labels(rows, accept)
    Path(a.labels).write_text("".join(json.dumps(l, ensure_ascii=False) + "\n" for l in labs), encoding="utf-8")
    rep = report(rows, labs, medians)
    Path(a.out).write_text(json.dumps(rep, indent=1), encoding="utf-8")
    print(json.dumps(rep, indent=1))


def main(argv=None):
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("voice")
    s.add_argument("--items", required=True)
    s.add_argument("--out", required=True)
    s.add_argument("--procs", type=int, default=1)
    for name in ("fit", "apply"):
        s = sub.add_parser(name)
        for k in ("--jobs", "--feats", "--voice", "--qc", "--out"):
            s.add_argument(k, required=True)
        if name == "apply":
            s.add_argument("--meter", required=True)
    s = sub.add_parser("report")
    for k in ("--meter-out", "--jobs", "--qc", "--out", "--labels"):
        s.add_argument(k, required=True)
    a = ap.parse_args(argv)
    {"voice": cmd_voice, "fit": cmd_fit, "apply": cmd_apply, "report": cmd_report}[a.cmd](a)


if __name__ == "__main__":
    main()
