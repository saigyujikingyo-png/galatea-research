"""Language regression gate for a trained student: SFT-2 against SFT-1 and 1.7B-Base, or a checkpoint continued from a
student (the T3 emotion checkpoint) against that student. Stdlib; Japanese readings go through tools/ja_reading.pron,
which needs fugashi + unidic-lite.

Why. The first H200 student (SFT-1: zh/en teacher audio only, fine-tuned from Qwen3-TTS-12Hz-1.7B-Base) lost the Base
model's Japanese. At its edge acceptance (2026-11-27), on the six Japanese lines of the locked natural-flow corpus, its
Whisper character error rate was median 1.5 and max 2.0, with no line right (Fish 0.2 and 1.0, three right; the online
0.6B 0 and 1.0, five right). It read other words and ran on past the text; one English line stopped after its first
sentence. So SFT-2 retrains from 1.7B-Base with the Japanese teacher audio mixed in (JA-PLAN 1.7) instead of
continuing SFT-1 on Japanese alone, and passes this gate before it replaces SFT-1.

Inputs
  --lines  JSONL {"id", "lang": zh | zh-en | en | ja, "text", "set": test | probe}. "text" is what the student was
           given (after textnorm); square-bracket event markers are ignored. test: held-out lines of the training
           distribution (SFT-1's zh/en dev and test, corpus-ja-v1's test split). probe: lines no student trains on
           (the locked natural-flow corpus, whose six Japanese lines showed SFT-1's loss). Every line belongs to a
           served group unless --allow-unserved; each served group needs MIN_LINES scorable lines in each set.
  --arm    NAME=JSONL, one per model, rows {"job_id": line id, "transcript", "engine", "language"?} as qc_v1.py asr and
           qc_ja.py asr write them. Arms are bound to lines by id only, so build every arm's jobs from one lines file.
           All arms come from one recogniser setting: a line whose rows differ in engine or language between arms is
           refused, and Japanese lines need "language": "ja".
  roles    --candidate NAME (one or more: SFT-2's epochs); --zhen-ref NAME (SFT-1; for T3 the gentle student);
           --base NAME (1.7B-Base, x-vector clone, language Japanese: base_ja_probe.py); --ja-prior NAME (SFT-1).
  --langs  the groups the candidate serves: zh (zh and zh-en lines), en, ja. ja also needs --base, --ja-prior, --terms.

Units of a line, one scorer for every arm (event markers out, NFKC, curly apostrophes folded; a word of the textnorm
readings table and its reading count as one token, so README, Read me and read me compare equal):
  - zh and zh-en lines: qc_v1's tokens (CJK characters and English words, after zh_numnorm), kana counted too.
  - en lines: words (spelling variants folded; number words, digits and letters glued to digits left to Q-NUM), plus
    every CJK character and kana, so a run-on in Chinese or Japanese counts.
  - ja lines: QC v1.2-ja katakana readings (qc_ja.reading: ja_terms readings, numerals and fillers out).
Edits are the edit distance between source and transcript units. Pooled rates count a line's edits up to its own
length, so one run-on or hallucinated line cannot outweigh the rest; the line rules use raw edits. A line whose source
has no units (fillers only) is left out and counted.

Rules. A line collapses when its edits are >= 0.3 of its length and >= 3 (run-on past the text, a dropped sentence,
other words read). Design values, all waiting for Root and the user: JA-PLAN 1.7 for ZHEN-NONINF, JA-BASE, JA-PRIOR
and the selection; this gate's own for the rest, from the failure above.
  ZHEN-NONINF  zh and en test lines pooled: the candidate's rate minus the zh/en reference's. The 90% paired bootstrap
               interval over lines (2000 resamples, seed 17) must have its upper end <= +0.5 points (--noninf-margin;
               the T3 emotion checkpoint uses STYLE-SPACE 11.10's 1 point). JA-PLAN 1.7 writes "within +-0.5 points";
               for a no-regression check this gate reads that as non-inferiority, so being better never fails (the
               plan's owner confirms the reading). Reports say "not worse than", never "equal".
  EN-NONINF    en test lines alone, the same interval, upper end <= +3 points. Report only for now: the pooled rate
               is mostly Chinese, but the English test set is small (22 lines from SFT-1's dev and test), and on 22
               lines two words of recogniser noise can already cross 3 points. It gates once the noise floor is
               measured (below).
  JA-BASE      ja test lines: the candidate's pooled reading error rate <= Base's + 1 point.
  JA-PRIOR     ja test lines: the candidate's pooled reading error rate < the prior's (SFT-1).
  REGRESSED    test, each group: lines where the candidate's edits exceed its reference's by >= 0.3 of the line and by
               >= 3 (references: the zh/en reference for zh and en, Base for ja). At most 1% of the group's lines,
               rounded down, so none below 100 lines. A line its reference collapses on hides the candidate; such
               lines are counted.
  COLLAPSED    probe, each group: no line may collapse. A line its reference collapses on too is marked inherited.
               With --inherited-collapse-ok (a candidate continued from its reference, such as the T3 emotion
               checkpoint from the gentle student) inherited lines are listed and counted but not failed; without it
               (SFT-2, trained afresh from Base) they fail like any other. The first student's known defects are also
               checked on their own by the SFT-2 regression set (sft2_regress.json, regress_check.py).
A failed line rule names its lines. A Japanese transcript holding a known Whisper hallucination (qc_ja.HALLUCINATIONS)
is marked; re-transcribe or listen to such a line before dropping a checkpoint for it. The probe lines are rendered
once with sampling on, so a FAIL on a probe line is confirmed by a new render or by ear before it is acted on.
Calibration before the first real use: run the gate with two independent renders of SFT-1 as candidate and reference
(the noise floor; it sets the EN-NONINF bound), and with Base and SFT-1 as candidates on the probe set.
PASS when every gating rule passes. Selection (JA-PLAN 1.7): the passing candidate with the lowest pooled ja test rate (zh and
en pooled when ja is not served), ties by name. The test set picks the checkpoint, so its test rates are optimistic:
report the selected one on lines it was not picked on (the probe set or a style holdout).
Exit 0 with a selection, 1 when no candidate passes, 2 on refused input (nothing written; an existing --out is refused,
never overwritten), 3 on an unexpected error (traceback printed).
Not here (JA-PLAN 1.7 lists them too): SPK-01, the style dose-response, the user's blind listening, Q-NUM, pitch accent.

usage: python lang_gate.py --lines JSONL --arm NAME=JSONL [--arm ...] --candidate NAME [--candidate ...]
                           --langs zh,en,ja --zhen-ref NAME [--base NAME --ja-prior NAME --terms JSON]
                           [--noninf-margin FRACTION] [--allow-unserved] [--inherited-collapse-ok] --out JSON
"""
import argparse
import functools
import hashlib
import json
import math
import random
import re
import sys
import unicodedata
from pathlib import Path

HERE = Path(__file__).resolve().parent
VA = HERE.parents[1]                                  # research/voice-aesthetics
for _p in (VA / "tools", VA, HERE):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))
import ja_numnorm  # noqa: E402
import ja_reading  # noqa: E402
import qc_ja  # noqa: E402
import qc_v1  # noqa: E402
import textnorm  # noqa: E402

SCHEMA = "galatea.voice-distill.lang-gate/1"
GROUP_OF = {"zh": "zh", "zh-en": "zh", "en": "en", "ja": "ja"}
GROUPS = ("zh", "en", "ja")
SETS = ("test", "probe")
NONINF_MARGIN = 0.005          # JA-PLAN 1.7: 0.5 points
EN_NONINF_MARGIN = 0.03
JA_BASE_MARGIN = 0.01          # JA-PLAN 1.7: 1 point
COLLAPSE_SHARE = 0.3
COLLAPSE_EDITS = 3
REGRESSED_TEST_SHARE = 0.01
MIN_LINES = {"test": {"zh": 100, "en": 20, "ja": 50}, "probe": {"zh": 5, "en": 5, "ja": 5}}
BOOT_RESAMPLES = 2000
BOOT_SEED = 17
BOOT_LEVEL = 0.90
EPS = 1e-12
_CJK_KANA = "ぁ-ゖァ-ヺ㐀-䶿一-鿿"   # after NFKC, half-width katakana is full-width
ZH_TOKEN = re.compile(f"[{_CJK_KANA}]|[A-Za-z][A-Za-z'\\-]*")
EN_TOKEN = re.compile(f"(?<![0-9])[A-Za-z][A-Za-z'\\-]*|[{_CJK_KANA}]")


def design_values(noninf_margin=NONINF_MARGIN):
    return {"noninf_margin": noninf_margin, "en_noninf_margin": EN_NONINF_MARGIN, "en_noninf_gating": False,
            "ja_base_margin": JA_BASE_MARGIN,
            "collapse": {"share_of_line": COLLAPSE_SHARE, "edits": COLLAPSE_EDITS},
            "regressed_test_share": REGRESSED_TEST_SHARE, "probe_collapsed_max": 0, "min_lines": MIN_LINES,
            "pooled_edits_capped_at_line_length": True,
            "bootstrap": {"resamples": BOOT_RESAMPLES, "seed": BOOT_SEED, "level": BOOT_LEVEL}}


# ---------------------------------------------------------------- per-line units and errors
def _fold(text):
    return textnorm.fold_readings(unicodedata.normalize("NFKC", text).replace("’", "'"))


def zh_units(text):
    """qc_v1.tokens (zh_numnorm, NFKC, CJK characters and English words, lower case) with kana counted too."""
    t = _fold(qc_v1.normalize(qc_v1.TAG_RE.sub("", text or "")))
    return [m.group(0).lower() for m in ZH_TOKEN.finditer(t)]


def en_units(text):
    """Words of an English line (qc_v1's pure-English rule: spelling variants folded, number words out; letters glued
    to a digit belong to the number) and every CJK character or kana."""
    out = []
    for m in EN_TOKEN.finditer(_fold(qc_v1.TAG_RE.sub("", text or ""))):
        w = m.group(0)
        if w.isascii():
            w = w.lower().rstrip("-'")
            w = qc_v1.VARIANT_CANON.get(w, w)
            if not w or w in qc_v1.NUMBER_WORDS:
                continue
        out.append(w)
    return out


def units(lang, text, terms=None, pron=None):
    """The units one side of a line is compared in (module docstring)."""
    group = GROUP_OF[lang]
    if group == "ja":
        return qc_ja.reading(qc_v1.TAG_RE.sub("", text or ""), terms, pron)
    return en_units(text) if group == "en" else zh_units(text)


def line_errors(lang, source, transcript, terms=None, pron=None):
    """(edits, source length) of one transcript."""
    src = units(lang, source, terms, pron)
    return qc_v1.edit_distance(src, units(lang, transcript, terms, pron)), len(src)


def collapsed(edits, n):
    return edits >= COLLAPSE_EDITS and edits >= COLLAPSE_SHARE * n - EPS


# ---------------------------------------------------------------- statistics
def quantile(xs, q):
    """Linear interpolation between the order statistics of sorted xs."""
    pos = q * (len(xs) - 1)
    lo = math.floor(pos)
    hi = min(lo + 1, len(xs) - 1)
    return xs[lo] + (xs[hi] - xs[lo]) * (pos - lo)


def paired_interval(rows, resamples=None, seed=None, level=None):
    """rows [(edits_candidate, edits_reference, length)], every length >= 1: percentile interval of the pooled rate
    difference, resampling lines with replacement (BOOT_* unless given)."""
    resamples = BOOT_RESAMPLES if resamples is None else resamples
    level = BOOT_LEVEL if level is None else level
    rng = random.Random(BOOT_SEED if seed is None else seed)
    d = [c - r for c, r, _ in rows]
    n = [x for _, _, x in rows]
    idx = range(len(rows))
    stats = []
    for _ in range(resamples):
        pick = rng.choices(idx, k=len(rows))
        stats.append(sum(d[i] for i in pick) / sum(n[i] for i in pick))
    stats.sort()
    a = (1 - level) / 2
    return quantile(stats, a), quantile(stats, 1 - a)


def capped(errs, n_of, i):
    return min(errs[i], n_of[i])


def pooled(ids, errs, n_of):
    """Pooled rate over lines, each line's edits counted up to its length."""
    return sum(capped(errs, n_of, i) for i in ids) / sum(n_of[i] for i in ids)


def r4(x):
    return None if x is None else round(x, 4)


# ---------------------------------------------------------------- input checks
def check_lines(lines):
    seen = set()
    for k, line in enumerate(lines, 1):
        if not isinstance(line, dict):
            raise ValueError(f"lines row {k}: not an object")
        lid = line.get("id")
        if not isinstance(lid, str) or not lid:
            raise ValueError(f"lines row {k}: no id")
        if lid in seen:
            raise ValueError(f"line id {lid} occurs twice")
        seen.add(lid)
        if line.get("lang") not in GROUP_OF:
            raise ValueError(f"{lid}: lang {line.get('lang')!r} is not one of {sorted(GROUP_OF)}")
        if line.get("set") not in SETS:
            raise ValueError(f"{lid}: set {line.get('set')!r} is not one of {list(SETS)}")
        if not isinstance(line.get("text"), str) or not line["text"].strip():
            raise ValueError(f"{lid}: no text")


def reference_of(group, roles):
    return roles["base"] if group == "ja" else roles["zhen_ref"]


def check_roles(arms, roles, langs):
    if not langs or len(set(langs)) != len(langs) or any(g not in GROUPS for g in langs):
        raise ValueError(f"--langs names each group once, from {list(GROUPS)}")
    cands = list(roles["candidates"])
    if not cands or len(set(cands)) != len(cands):
        raise ValueError("name at least one candidate, each once")
    need = {}
    if {"zh", "en"} & set(langs):
        need["zhen_ref"] = roles.get("zhen_ref")
    if "ja" in langs:
        need["base"] = roles.get("base")
        need["ja_prior"] = roles.get("ja_prior")
    for role, name in need.items():
        if not name:
            raise ValueError(f"--{role.replace('_', '-')} is needed for --langs {','.join(langs)}")
        if name in cands:
            raise ValueError(f"{name} is both a candidate and the {role.replace('_', '-')}")
    for name in cands + list(need.values()):
        if name not in arms:
            raise ValueError(f"no --arm for {name}")


def needed_arms(line, roles):
    g = GROUP_OF[line["lang"]]
    names = list(roles["candidates"]) + [reference_of(g, roles)]
    if g == "ja" and line["set"] == "test":
        names.append(roles["ja_prior"])
    return names


def check_transcripts(lines, arms, roles, langs):
    """Each served line has a transcript from every arm it needs; one engine and language per line across all arms;
    Japanese lines transcribed in Japanese mode."""
    for line in lines:
        g = GROUP_OF[line["lang"]]
        if g not in langs:
            continue
        lid = line["id"]
        missing = [n for n in needed_arms(line, roles) if lid not in arms[n]]
        if missing:
            raise ValueError(f"{lid}: no transcript from {', '.join(missing)}")
        setups = {(arms[n][lid]["engine"], arms[n][lid].get("language")) for n in sorted(arms) if lid in arms[n]}
        if len(setups) > 1:
            raise ValueError(f"{lid}: the arms used different recognisers or languages: {sorted(map(str, setups))}")
        if g == "ja" and next(iter(setups))[1] != "ja":
            raise ValueError(f"{lid}: a Japanese line not transcribed in Japanese mode (qc_ja.py asr writes language ja)")


def index_arm(name, rows):
    out = {}
    for r in rows:
        if not isinstance(r, dict):
            raise ValueError(f"arm {name}: a row is not an object")
        jid = r.get("job_id")
        if not isinstance(jid, str) or not isinstance(r.get("transcript"), str):
            raise ValueError(f"arm {name}: every row needs a job_id and a transcript string")
        if not isinstance(r.get("engine"), str) or not r["engine"]:
            raise ValueError(f"arm {name}: {jid} names no engine (qc_v1.py and qc_ja.py asr write it)")
        if jid in out:
            raise ValueError(f"arm {name}: {jid} occurs twice")
        out[jid] = r
    return out


# ---------------------------------------------------------------- the gate
def score(lines, arms, langs, terms, pron):
    """({arm: {line id: edits}}, {line id: source length}, {arm: [Japanese line ids with a known Whisper
    hallucination]}) over the lines of the served groups."""
    pron = functools.lru_cache(maxsize=None)(pron) if pron is not None else None
    errs, n_of, hall = {name: {} for name in arms}, {}, {name: [] for name in arms}
    for line in lines:
        if GROUP_OF[line["lang"]] not in langs:
            continue
        src = units(line["lang"], line["text"], terms, pron)
        n_of[line["id"]] = len(src)
        if not src:
            continue
        for name, rows in arms.items():
            row = rows.get(line["id"])
            if row is None:
                continue
            errs[name][line["id"]] = qc_v1.edit_distance(src, units(line["lang"], row["transcript"], terms, pron))
            if line["lang"] == "ja" and qc_ja.hallucinations(row["transcript"], line["text"]):
                hall[name].append(line["id"])
    return errs, n_of, {k: v for k, v in hall.items() if v}


def run_gate(lines, arms, roles, langs, terms=None, pron=None, noninf_margin=None, allow_unserved=False,
             inherited_collapse_ok=False):
    """Pure function (pron injected so it can be unit-tested): the report dict. lines: the --lines rows; arms:
    {name: {line id: row}}; roles: {"candidates", "zhen_ref", "base", "ja_prior"}; langs: served groups;
    noninf_margin: ZHEN-NONINF's bound as a fraction (NONINF_MARGIN unless given; the T3 emotion checkpoint uses 0.01);
    allow_unserved: leave out lines of groups not in langs instead of refusing them."""
    margin = NONINF_MARGIN if noninf_margin is None else noninf_margin
    if not 0 < margin <= 0.05:
        raise ValueError("the non-inferiority margin is a fraction in (0, 0.05]")
    check_lines(lines)
    check_roles(arms, roles, langs)
    unserved = [ln["id"] for ln in lines if GROUP_OF[ln["lang"]] not in langs]
    if unserved and not allow_unserved:
        raise ValueError(f"{len(unserved)} lines belong to groups not in --langs (first: {unserved[0]}); "
                         "give --allow-unserved to leave them out")
    if "ja" in langs:
        if terms is None or pron is None:
            raise ValueError("ja needs the ja_terms table and the reading analyzer")
        terms = terms if isinstance(terms, qc_ja.Terms) else qc_ja.Terms(terms)
    check_transcripts(lines, arms, roles, langs)
    errs, n_of, hall = score(lines, arms, langs, terms, pron)

    def ids_of(s, groups):
        return [ln["id"] for ln in lines if ln["set"] == s and GROUP_OF[ln["lang"]] in groups and n_of.get(ln["id"], 0) > 0]
    counts = {s: {g: len(ids_of(s, [g])) for g in langs} for s in SETS}
    for s in SETS:
        for g in langs:
            if counts[s][g] < MIN_LINES[s][g]:
                raise ValueError(f"--langs lists {g}, but the {s} set has {counts[s][g]} scorable lines of it "
                                 f"(at least {MIN_LINES[s][g]})")
    zhen = [g for g in ("zh", "en") if g in langs]
    report = {"schema": SCHEMA, "design_values": design_values(margin), "langs": list(langs),
              "roles": {k: roles.get(k) for k in ("candidates", "zhen_ref", "base", "ja_prior")},
              "lines": counts, "left_out_no_units": sorted(i for i, n in n_of.items() if n == 0),
              "unserved_lines_left_out": len(unserved), "asr_hallucination_lines": hall, "rates": {}, "candidates": {}}
    report["design_values"]["inherited_collapse_ok"] = bool(inherited_collapse_ok)
    for name in sorted(arms):                         # each arm over the lines it has (references cover their groups)
        report["rates"][name] = {}
        for s in SETS:
            report["rates"][name][s] = {}
            for g in langs:
                ids = [i for i in ids_of(s, [g]) if i in errs[name]]
                if ids:
                    report["rates"][name][s][g] = r4(pooled(ids, errs[name], n_of))

    def compare(rule, ids, cand, ref, groups, limit, ok, gating=True):
        ec, er = errs[cand], errs[ref]
        rc, rr = pooled(ids, ec, n_of), pooled(ids, er, n_of)
        lo, hi = paired_interval([(capped(ec, n_of, i), capped(er, n_of, i), n_of[i]) for i in ids])
        return {"rule": rule, "set": "test", "groups": groups, "lines": len(ids), "reference": ref,
                "candidate_rate": r4(rc), "reference_rate": r4(rr), "delta": r4(rc - rr), "interval90": [r4(lo), r4(hi)],
                "limit": limit, "pass": ok(rc, rr, hi), "gating": gating}

    def line_entry(i, cand, ref):
        e = {"id": i, "length": n_of[i], "candidate_edits": errs[cand][i], "reference_edits": errs[ref][i],
             "reference_collapsed": collapsed(errs[ref][i], n_of[i])}
        marked = [a for a in (cand, ref) if i in hall.get(a, [])]
        if marked:
            e["asr_hallucination"] = marked
        return e
    for cand in roles["candidates"]:
        ec, rules = errs[cand], []
        if zhen:
            rules.append(compare("ZHEN-NONINF", ids_of("test", zhen), cand, roles["zhen_ref"], zhen,
                                 f"upper end <= +{margin}", lambda c, r, hi: hi <= margin + EPS))
        if "en" in langs:
            rules.append(compare("EN-NONINF", ids_of("test", ["en"]), cand, roles["zhen_ref"], ["en"],
                                 f"upper end <= +{EN_NONINF_MARGIN}", lambda c, r, hi: hi <= EN_NONINF_MARGIN + EPS,
                                 gating=False))                 # report only until the noise floor is measured
        if "ja" in langs:
            ids = ids_of("test", ["ja"])
            rules.append(compare("JA-BASE", ids, cand, roles["base"], ["ja"], f"<= reference + {JA_BASE_MARGIN}",
                                 lambda c, r, hi: c <= r + JA_BASE_MARGIN + EPS))
            rules.append(compare("JA-PRIOR", ids, cand, roles["ja_prior"], ["ja"], "< reference",
                                 lambda c, r, hi: c < r - EPS))
        for g in langs:
            ref = reference_of(g, roles)
            er = errs[ref]
            ids = ids_of("test", [g])
            bad = [i for i in ids if ec[i] - er[i] >= COLLAPSE_EDITS and ec[i] - er[i] >= COLLAPSE_SHARE * n_of[i] - EPS]
            limit = math.floor(REGRESSED_TEST_SHARE * len(ids) + 1e-9)
            rules.append({"rule": "REGRESSED", "set": "test", "groups": [g], "lines": len(ids), "reference": ref,
                          "regressed": len(bad), "limit": limit, "pass": len(bad) <= limit, "gating": True,
                          "reference_collapsed_lines": sum(collapsed(er[i], n_of[i]) for i in ids),
                          "regressed_lines": [line_entry(i, cand, ref) for i in bad]})
        for g in langs:
            ref = reference_of(g, roles)
            ids = ids_of("probe", [g])
            down = [i for i in ids if collapsed(ec[i], n_of[i])]
            new = [i for i in down if inherited_collapse_ok is False or not collapsed(errs[ref][i], n_of[i])]
            rules.append({"rule": "COLLAPSED", "set": "probe", "groups": [g], "lines": len(ids), "reference": ref,
                          "collapsed": len(new), "inherited": len(down) - len(new), "limit": 0, "pass": not new,
                          "gating": True, "collapsed_lines": [line_entry(i, cand, ref) for i in new],
                          "inherited_lines": [line_entry(i, cand, ref) for i in down if i not in new]})
        verdict = "PASS" if all(r["pass"] for r in rules if r["gating"]) else "FAIL"
        report["candidates"][cand] = {"verdict": verdict, "rules": rules}
    key = ids_of("test", ["ja"]) if "ja" in langs else ids_of("test", zhen)
    passing = [c for c in roles["candidates"] if report["candidates"][c]["verdict"] == "PASS"]
    report["selection_key"] = "ja test reading error rate" if "ja" in langs else "zh+en test token error rate"
    report["selected"] = min(passing, key=lambda c: (pooled(key, errs[c], n_of), c)) if passing else None
    report["selection_note"] = ("the test set picked the checkpoint, so its test rates are optimistic; report it on "
                                "lines it was not picked on (the probe set or a style holdout)")
    return report


# ---------------------------------------------------------------- command line
def read_jsonl(p):
    return [json.loads(x) for x in Path(p).read_text(encoding="utf-8").splitlines() if x.strip()]


def sha_file(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def sha_lf(p):
    return hashlib.sha256(Path(p).read_bytes().replace(b"\r\n", b"\n")).hexdigest()


def parse_arm(s):
    name, sep, path = s.partition("=")
    if not sep or not name or not path:
        raise argparse.ArgumentTypeError(f"{s!r}: expected NAME=JSONL")
    return name, path


def main(argv=None):
    ap = argparse.ArgumentParser(description="Language regression gate for a trained student (see the module docstring).")
    ap.add_argument("--lines", required=True)
    ap.add_argument("--arm", action="append", required=True, type=parse_arm, help="NAME=JSONL of transcripts")
    ap.add_argument("--candidate", action="append", required=True)
    ap.add_argument("--langs", required=True, help="served groups, comma separated: zh,en,ja")
    ap.add_argument("--zhen-ref")
    ap.add_argument("--base")
    ap.add_argument("--ja-prior")
    ap.add_argument("--terms", help="ja_terms.json (needed when ja is served)")
    ap.add_argument("--noninf-margin", type=float,
                    help=f"ZHEN-NONINF bound as a fraction (default {NONINF_MARGIN}; the T3 emotion checkpoint: 0.01)")
    ap.add_argument("--allow-unserved", action="store_true", help="leave out lines of groups not in --langs")
    ap.add_argument("--inherited-collapse-ok", action="store_true",
                    help="a probe collapse its reference shares is listed, not failed (a candidate continued from it)")
    ap.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    langs = [g.strip() for g in a.langs.split(",") if g.strip()]
    roles = {"candidates": a.candidate, "zhen_ref": a.zhen_ref, "base": a.base, "ja_prior": a.ja_prior}
    out = Path(a.out)
    terms_sha = analyzer = None
    try:
        if out.exists():
            raise ValueError(f"{out} exists; gate reports are kept, so give a new --out")
        names = [n for n, _ in a.arm]
        if len(set(names)) != len(names):
            raise ValueError("each --arm name once")
        arms = {n: index_arm(n, read_jsonl(p)) for n, p in a.arm}
        terms = pron = None
        if "ja" in langs:
            if not a.terms:
                raise ValueError("--terms (ja_terms.json) is needed when ja is served")
            analyzer = ja_reading.analyzer_info()
            if analyzer is None:
                raise ValueError("ja needs fugashi + unidic-lite for the readings (tools/ja_reading.pron); their download "
                                 "waits for the user's approval and pinned versions (JA-PLAN 6.3 question 7)")
            terms, terms_sha = qc_ja.load_terms(a.terms)
            pron = ja_reading.pron
        lines = read_jsonl(a.lines)
    except (ValueError, OSError) as e:                # reading the inputs; a programming error keeps its traceback
        print(f"lang_gate: refused: {type(e).__name__}: {e}", file=sys.stderr)
        return 2
    except SystemExit as e:                           # qc_ja.load_terms reports a bad terms file this way
        print(f"lang_gate: refused: {e}", file=sys.stderr)
        return 2
    try:
        report = run_gate(lines, arms, roles, langs, terms, pron, a.noninf_margin, a.allow_unserved,
                          a.inherited_collapse_ok)
    except ValueError as e:                           # run_gate's input checks
        print(f"lang_gate: refused: {e}", file=sys.stderr)
        return 2
    report["inputs"] = {"lines_sha256": sha_file(a.lines), "arms_sha256": {n: sha_file(p) for n, p in a.arm},
                        "arms_engines": {n: sorted({r["engine"] for r in arms[n].values()}) for n in sorted(arms)},
                        "terms_sha256": terms_sha, "analyzer": analyzer, "script_sha256_lf": sha_lf(__file__),
                        "qc_v1_sha256_lf": sha_lf(qc_v1.__file__), "qc_ja_sha256_lf": sha_lf(qc_ja.__file__),
                        "ja_numnorm_sha256_lf": sha_lf(ja_numnorm.__file__),
                        "ja_reading_sha256_lf": sha_lf(ja_reading.__file__)}
    out.write_text(json.dumps(report, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    for cand, res in report["candidates"].items():
        def names(gating):
            return [f"{r['rule']}:{r['set']}:{'+'.join(r['groups'])}" for r in res["rules"] if not r["pass"] and r["gating"] == gating]
        failed, noted = names(True), names(False)
        print(f"{cand}: {res['verdict']}" + (f" ({', '.join(failed)})" if failed else "")
              + (f" [report only, not met: {', '.join(noted)}]" if noted else ""))
    if report["unserved_lines_left_out"]:
        print(f"left out: {report['unserved_lines_left_out']} lines of groups not in --langs")
    print(f"selected: {report['selected']}")
    return 0 if report["selected"] else 1


def run_main(argv=None):
    """main() with exit code 3 and a traceback for an unexpected error, so it never looks like a FAIL (1)."""
    try:
        return main(argv)
    except Exception:                                 # noqa: BLE001
        import traceback
        traceback.print_exc()
        return 3


if __name__ == "__main__":
    sys.exit(run_main())
