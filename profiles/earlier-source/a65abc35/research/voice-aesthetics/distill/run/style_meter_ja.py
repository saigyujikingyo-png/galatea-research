"""Style meter v1-ja: the STYLE-SPACE section 4 meter fitted once more, on Japanese d11 clips (JA-PLAN r1 4.6).

Why a refit: the frozen v1 text model has only seen Chinese and English. A systematic difference of Japanese in F0
movement or pace would read as style: every Japanese clip would lean one way on an axis, the student would learn
"Japanese = a style", and the Japanese origin would no longer be the d11 reading of the same text. Skipping the labels
would put route-C clips, which do move away from the origin, at the origin.

This file defines only what is Japanese: the text features, the mora-based reliability and absolute-rate flag, and the
language binding. The fit, the shrinkage, the baseline, deltas, coordinates and hard limits, the labels and the report
are style_meter.py's own functions, imported; their formulas live there only.

  text features  the v1 set with kana counted as tokens and morae instead of syllables, in TEXT_FEATS order:
                   lmor = ln(morae); latin_frac = Latin words / (kanji + kana + Latin words); q, ex, ell, inner_punct
                   and ack exactly as v1 computes them (style_meter.text_features); polite = register "polite"
                   (user 2026-11-26, plain about 70 / polite about 30); category one-hots against code_mix_work,
                   without pure_en (not in the Japanese batch)
  reliability    as v1, except that the articulation rate needs >= RELIABLE_MORAE_AR morae (v1: 4 syllables x 1.4)
  hard limits    the v1 values: they are relative to the same-text baseline, so they carry no language
  flag           absolute articulation rate outside FLAG_LIMITS AR_abs in morae/s (v1's 3.2-6.2 syllables/s x 1.4)
  binding        the meter records language "ja", version "v1-ja", this script's and style_meter.py's LF sha256;
                 apply refuses a meter of another language or version or from other scripts, and any job whose
                 lang is not ja

Subcommands (numpy):
  diag-v1  pilot step 1: the frozen v1 meter (refused unless its script hash is this style_meter.py's) on accepted
           Japanese d11 clips, text model only (no same-text takes, no fit-set predictions), v1's features measured
           the Japanese way (kana count as tokens; syllable equivalents = morae / MORA_PER_SYLLABLE, for the text
           and for the rate): the per-axis median residuals are the language offset. Writes no labels. The pace
           offset also reads against the unverified factor MORA_PER_SYLLABLE
  fit      v1-ja text model, shrinkage and H1-H2 slope from Japanese jobs, feats (qc_ja.py feats), voice
           (style_meter.py voice) and QC pass-1 verdicts (qc_ja.py judge) -> meter JSON, frozen: never refitted while
           the run generates
  apply    v1-ja meter + the same inputs -> per-clip rows in style_meter's format (for qc_ja.py judge --meter)
  report   labels JSONL and style_meter's report, plus the JA-PLAN 4.6 diagnostics: seed ICC(1) of route-C rows, eta^2
           of the reference on energy and brightness, and whether the fallback rule is indicated (reported, never
           decided here)

usage:
  python style_meter_ja.py diag-v1 --meter METER-v1.json --jobs JSONL --feats JSONL --voice JSONL --qc QC.jsonl --out REPORT.json
  python style_meter_ja.py fit     --jobs JSONL --feats JSONL --voice JSONL --qc QC.jsonl --out METER-ja.json
  python style_meter_ja.py apply   --meter METER-ja.json --jobs JSONL --feats JSONL --voice JSONL --qc QC.jsonl --out JSONL
  python style_meter_ja.py report  --meter-out JSONL --jobs JSONL --qc QC.jsonl --out REPORT.json --labels LABELS.jsonl
"""
import argparse
import collections
import json
import math
import re
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
VA = HERE.parents[1]                                  # research/voice-aesthetics
for _p in (VA / "tools", HERE):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))
import ja_reading  # noqa: E402
import style_meter as sm  # noqa: E402

VERSION = "v1-ja"
LANGUAGE = "ja"
CATEGORIES = tuple(c for c in sm.CATEGORIES if c != "pure_en")
REGISTERS = ("plain", "polite")
V1_SHARED = ("q", "ex", "ell", "inner_punct", "ack")
TEXT_FEATS = ("lmor", "latin_frac") + V1_SHARED + ("polite",) + tuple(f"cat_{c}" for c in CATEGORIES[1:])
# style_meter.fit checks its minimum fit set with len(style_meter.TEXT_FEATS); v1-ja has as many features (14), and
# fit_meter() checks its own minimum first
MORA_PER_SYLLABLE = 1.4               # JA-PLAN 1.4: about 7 morae/s / 5 syllables/s (unverified until the pilot)
RELIABLE_MORAE_AR = 6                 # v1's 4 syllables x 1.4, rounded up
RELIABLE = {**{k: v for k, v in sm.RELIABLE.items() if k != "syllables_ar"}, "morae_ar": RELIABLE_MORAE_AR}
FLAG_LIMITS = {"AR_abs": (4.5, 8.7)}  # morae/s: v1's 3.2-6.2 syllables/s x 1.4; uncalibrated proxy, flag only
FALLBACK = {"icc1_min": 0.3, "icc1_axes_min": 2, "eta2_min": 0.1, "eta2_axes": ("energy", "brightness")}   # JA-PLAN 4.6
TOKEN_RE = re.compile("|".join(p.pattern for p in (ja_reading.KANJI_RE, ja_reading.KANA_RE, ja_reading.LATIN_RE)))


# ---------------------------------------------------------------- features
def latin_frac(text):
    toks = TOKEN_RE.findall(text)
    return sum(1 for t in toks if t[0].isascii()) / max(1, len(toks))


def text_features(text, category, subcat, morae, register):
    if category not in CATEGORIES:
        raise ValueError(f"category {category!r} is not in the Japanese batch")
    if register not in REGISTERS:
        raise ValueError(f"register {register!r}: expected one of {REGISTERS}")
    v1 = dict(zip(sm.TEXT_FEATS, sm.text_features(text, category, subcat, morae)))
    x = {"lmor": math.log(max(1.0, float(morae))), "latin_frac": latin_frac(text), "polite": float(register == "polite"),
         **{k: v1[k] for k in V1_SHARED}}
    for c in CATEGORIES[1:]:
        x[f"cat_{c}"] = float(category == c)
    return [x[k] for k in TEXT_FEATS]


def v1_features(text, category, subcat, morae):
    """v1's text features in v1's order, measured the Japanese way: kana count as tokens (en_frac) and the syllable
    count is the syllable equivalent morae / MORA_PER_SYLLABLE (diag-v1 only)."""
    x = dict(zip(sm.TEXT_FEATS, sm.text_features(text, category, subcat, morae / MORA_PER_SYLLABLE)))
    x["en_frac"] = latin_frac(text)
    return [x[k] for k in sm.TEXT_FEATS]


def reliability(f, v):
    rel = sm.reliability(f, v)                        # f0, rr and voice exactly as v1
    rel["ar"] = (f.get("morae_est") or 0) >= RELIABLE_MORAE_AR and (f.get("speech_s") or 0) >= sm.RELIABLE["speech_s_ar"]
    return rel


def check_lang(jobs):
    bad = sorted(jid for jid, j in jobs.items() if j.get("lang") != LANGUAGE)
    if bad:
        raise SystemExit(f"{len(bad)} jobs are not lang ja (first: {bad[0]}); the v1-ja meter labels Japanese clips only")


def load(jobs_p, feats_p, voice_p, qc_p, features="ja"):
    """Rows in style_meter's format. features "ja": v1-ja; "v1": v1's features and a syllable-equivalent rate."""
    jobs = {j["job_id"]: j for j in sm.read_jsonl(jobs_p)}
    check_lang(jobs)
    feats = {r["job_id"]: r for r in sm.read_jsonl(feats_p)}
    voice = {r["job_id"]: r for r in sm.read_jsonl(voice_p)}
    accept = {r["job_id"]: bool(r["accept"]) for r in sm.read_jsonl(qc_p)}
    rows, bad = {}, []
    for jid, j in jobs.items():
        f, v = feats.get(jid, {}), voice.get(jid, {})
        mor = f.get("morae_est")
        if features == "v1":
            g = dict(f, syllables_est=mor / MORA_PER_SYLLABLE if mor else None,
                     ar_syl_s=f["ar_syl_s"] / MORA_PER_SYLLABLE if f.get("ar_syl_s") is not None else None)
            rows[jid] = {"job": j, "y": sm.acoustic(g, v), "accept": accept.get(jid, False), "rel": sm.reliability(g, v),
                         "ar_abs": g.get("ar_syl_s"),
                         "x": v1_features(j["content"], j.get("category"), j.get("subcat"), mor) if mor else None}
            continue
        try:
            x = text_features(j["content"], j.get("category"), j.get("subcat"), mor, j.get("register")) if mor else None
        except ValueError as e:
            bad.append(f"{jid}: {e}")
            continue
        rows[jid] = {"job": j, "y": sm.acoustic(f, v), "accept": accept.get(jid, False), "rel": reliability(f, v),
                     "ar_abs": f.get("ar_syl_s"), "x": x}
    if bad:
        raise SystemExit(f"{len(bad)} jobs without a Japanese category or register (first: {bad[0]})")
    return rows


# ---------------------------------------------------------------- meter
def fit_meter(rows):
    """The v1-ja meter from loaded rows through style_meter's fit, shrinkage and H1-H2 slope (cmd_fit adds the
    input hashes)."""
    need = 3 * len(TEXT_FEATS)
    for name in sm.FEATS:
        n = sum(1 for r in rows.values() if sm.is_base(r) and r["rel"].get(sm.FEATURE_NEEDS[name]))
        if n < need:
            raise SystemExit(f"{name}: only {n} reliable accepted d11 clips; v1-ja needs >= {need}")
    model, loo = sm.fit(rows)
    meter = {"schema": "galatea.voice-distill.style-meter/1", "version": VERSION, "language": LANGUAGE, "axes": list(sm.AXES),
             "baseline_refs": list(sm.BASELINE_REFS), "feats": list(sm.FEATS), "text_feats": list(TEXT_FEATS),
             "ridge_lambda_times_n": sm.RIDGE_LAMBDA, "trim_z": sm.TRIM_Z, "hard": sm.HARD, "flag_limits": FLAG_LIMITS,
             "reliable": RELIABLE, "mora_per_syllable": MORA_PER_SYLLABLE, "voice_params": sm.VOICE,
             "feature_needs": sm.FEATURE_NEEDS, "w_cap_baseline": sm.W_CAP_BASELINE,
             "mapping": "STYLE-SPACE r8 section 4 through style_meter.py (JA-PLAN r1 4.6)",
             "script_sha256_lf": sm.sha_lf(__file__), "style_meter_sha256_lf": sm.sha_lf(sm.__file__),
             "text_model": model, "loo_pred": loo}
    meter["shrinkage"] = sm.shrinkage(meter, rows)
    meter["h12_f0"] = sm.h12_f0_slope(meter, rows)
    return meter


def check_meter(meter):
    if meter.get("language") != LANGUAGE or meter.get("version") != VERSION:
        raise SystemExit(f"meter language {meter.get('language')!r}, version {meter.get('version')!r}: "
                         f"this takes a {VERSION} meter only (no cross-language use)")
    if meter.get("script_sha256_lf") != sm.sha_lf(__file__):
        raise SystemExit("style_meter_ja.py differs from the script that fitted the meter; refit or use the fitting script")
    if meter.get("style_meter_sha256_lf") != sm.sha_lf(sm.__file__):
        raise SystemExit("style_meter.py differs from the one that fitted the meter; refit or use the fitting scripts")
    if meter.get("text_feats") != list(TEXT_FEATS):
        raise SystemExit("the meter's text features are not v1-ja's")


def dist(xs):
    xs = [x for x in xs if x is not None]
    r = lambda v: round(v, 4) if v is not None else None   # noqa: E731
    return {"n": len(xs), "median": r(sm.quant(xs, .5)), "p10": r(sm.quant(xs, .1)), "p90": r(sm.quant(xs, .9))}


def diag_v1(meter, rows):
    """JA-PLAN 4.6 step 1: residuals of accepted Japanese d11 clips against the frozen v1 text model alone."""
    base = {jid: r for jid, r in rows.items() if sm.is_base(r)}
    out = [r for r in sm.apply_rows(dict(meter, loo_pred={}, shrinkage={}), base) if r.get("status") == "OK"]
    axes = {a: dist([r["coords_raw"][i] for r in out if a not in r["unreliable_axes"]]) for i, a in enumerate(sm.AXES)}
    deltas = {k: dist([r["deltas"][k] for r in out if r["reliable"].get(need)])
              for k, need in sm.MEASURE_NEEDS.items() if k != "AR_abs"}
    return {"schema": "galatea.voice-distill.style-meter-diag-v1-ja/1", "step": "JA-PLAN r1 4.6 step 1 (pilot)",
            "meter_version": meter.get("version"), "clips_language": LANGUAGE,
            "d11_clips": sum(1 for r in rows.values() if r["job"].get("teacher_ref") in sm.BASELINE_REFS),
            "d11_accepted_with_features": len(base), "measured": len(out),
            "median_residual_by_axis": {a: d["median"] for a, d in axes.items()}, "residual_by_axis": axes,
            "delta_by_measure": deltas,
            "baseline": "the v1 text model only: no same-text takes, no fit-set predictions",
            "features": f"v1's, with kana counted as tokens and syllables = morae / {MORA_PER_SYLLABLE} (text and rate)",
            "labels": "none (diagnostic only)"}


def ja_diagnostics(rep):
    """JA-PLAN 4.6: route-C seed ICC(1) >= 0.3 on at least two axes and reference eta^2 >= 0.1 on energy and
    brightness; otherwise the fallback is indicated. Reported, never decided here."""
    icc = {a: (((rep.get("seed_icc1") or {}).get(a) or {}).get("other_references") or {}) for a in sm.AXES}
    icc_v = {a: d.get("icc1") for a, d in icc.items()}
    eta = {a: (rep.get("eta2_by_reference") or {}).get(a) for a in FALLBACK["eta2_axes"]}
    icc_ok = [a for a, v in icc_v.items() if v is not None and v >= FALLBACK["icc1_min"]]
    eta_low = [a for a, v in eta.items() if v is None or v < FALLBACK["eta2_min"]]
    computable = any(v is not None for v in icc_v.values()) and all(v is not None for v in eta.values())
    met = len(icc_ok) >= FALLBACK["icc1_axes_min"] and not eta_low
    return {"rule": (f"route-C seed ICC(1) >= {FALLBACK['icc1_min']} on at least {FALLBACK['icc1_axes_min']} axes and "
                     f"reference eta^2 >= {FALLBACK['eta2_min']} on {' and '.join(FALLBACK['eta2_axes'])}; otherwise fallback"),
            "seed_icc1_route_c": {a: {"rows": icc[a].get("rows"), "icc1": icc_v[a]} for a in sm.AXES},
            "axes_icc1_at_least_min": icc_ok, "eta2_reference": eta, "eta2_below_min": eta_low,
            "fallback_indicated": (not met) if computable else None,
            "fallback": ("Japanese keeps only d11 renders; route-C Japanese renders stay out of training and the labels "
                         "count as missing (the trainer takes the origin and counts them, style_adapter.py)"),
            "decision": "reported only; the experimenter and the user decide (JA-PLAN 4.6)"}


# ---------------------------------------------------------------- commands
def write_jsonl(p, rows):
    Path(p).write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8")


def cmd_diag_v1(a):
    meter = json.loads(Path(a.meter).read_text(encoding="utf-8"))
    if meter.get("script_sha256_lf") != sm.sha_lf(sm.__file__):
        raise SystemExit("the meter's script hash is not this style_meter.py's; diag-v1 takes the frozen v1 meter")
    if meter.get("version") != "v1" or meter.get("language", "zh") == LANGUAGE or meter.get("text_feats") != list(sm.TEXT_FEATS):
        raise SystemExit("diag-v1 takes the frozen v1 meter (version v1, v1 text features), not a v1-ja meter")
    rep = diag_v1(meter, load(a.jobs, a.feats, a.voice, a.qc, features="v1"))
    rep["meter_sha256"] = sm.sha_file(a.meter)
    Path(a.out).write_text(json.dumps(rep, ensure_ascii=False, indent=1), encoding="utf-8")
    print(json.dumps({k: rep[k] for k in ("d11_accepted_with_features", "measured", "median_residual_by_axis")}, indent=1))


def cmd_fit(a):
    meter = fit_meter(load(a.jobs, a.feats, a.voice, a.qc))
    meter["inputs_sha256"] = {k: sm.sha_file(getattr(a, k)) for k in ("jobs", "feats", "voice", "qc")}
    Path(a.out).write_text(json.dumps(meter, indent=1), encoding="utf-8")
    print(json.dumps({"text_model": {k: {kk: v[kk] for kk in ("n_fit", "n_trimmed", "n_texts", "loo_text_resid_sd",
                                                                "max_text_leverage")} for k, v in meter["text_model"].items()},
                      "shrinkage": meter["shrinkage"], "h12_f0": meter["h12_f0"]}, indent=1))


def cmd_apply(a):
    meter = json.loads(Path(a.meter).read_text(encoding="utf-8"))
    check_meter(meter)
    out = sm.apply_rows(meter, load(a.jobs, a.feats, a.voice, a.qc))
    write_jsonl(a.out, out)
    print(json.dumps({"clips": len(out), "status": dict(collections.Counter(r["status"] for r in out)),
                      "unreliable_axes": dict(collections.Counter(x for r in out for x in r.get("unreliable_axes", []))),
                      "hard": dict(collections.Counter(x for r in out for x in r.get("hard", [])))}, indent=1))


def cmd_report(a):
    jobs = {j["job_id"]: j for j in sm.read_jsonl(a.jobs)}
    check_lang(jobs)
    rows = sm.read_jsonl(a.meter_out)
    unknown = [r["job_id"] for r in rows if r["job_id"] not in jobs]
    if unknown:
        raise SystemExit(f"{len(unknown)} meter rows are not Japanese jobs of {a.jobs} (first: {unknown[0]})")
    accept = {r["job_id"]: bool(r["accept"]) for r in sm.read_jsonl(a.qc)}
    labs, medians = sm.labels(rows, accept)
    write_jsonl(a.labels, labs)
    rep = sm.report(rows, labs, medians)
    rep.update(language=LANGUAGE, meter_version=VERSION, ja_diagnostics=ja_diagnostics(rep))
    Path(a.out).write_text(json.dumps(rep, indent=1), encoding="utf-8")
    print(json.dumps(rep, indent=1))


def main(argv=None):
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    for name in ("diag-v1", "fit", "apply"):
        s = sub.add_parser(name)
        for k in ("--jobs", "--feats", "--voice", "--qc", "--out"):
            s.add_argument(k, required=True)
        if name != "fit":
            s.add_argument("--meter", required=True)
    s = sub.add_parser("report")
    for k in ("--meter-out", "--jobs", "--qc", "--out", "--labels"):
        s.add_argument(k, required=True)
    a = ap.parse_args(argv)
    {"diag-v1": cmd_diag_v1, "fit": cmd_fit, "apply": cmd_apply, "report": cmd_report}[a.cmd](a)


if __name__ == "__main__":
    main()
