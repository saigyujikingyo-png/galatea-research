"""Experiment analysis (not project code): R8 seed measurement from the two three-language register probe runs
(2026-11-02, Spark A). Run 1: base, base+persona prompt, exp5-d1992, d1992+prompt. Run 2: exp5-d248/d496/d992 without a
prompt; base and d1992 with the persona prompt plus "reply in the user's language". 96 synthetic probes: 24 casual
each in zh/ja/en and 24 zh common-ground items (none/brief/rich). Uses register_metrics.vector from PR #73 unchanged.
usage: python reg3l_r8.py <probes.json> <run_dir>... > summary.json
"""
import json
import math
import os
import statistics
import sys
from collections import defaultdict

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import register_metrics as rm  # noqa: E402

ORDER = ["base", "base_prompt", "base_promptlang", "d248", "d496", "d992", "d1992", "d1992_prompt", "d1992_promptlang"]


def wilson(k, n, z=1.96):
    if not n:
        return [None, None]
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return [round(max(0.0, c - h), 3), round(min(1.0, c + h), 3)]


def med(xs):
    xs = [x for x in xs if x is not None]
    return round(statistics.median(xs), 3) if xs else None


def mean(xs):
    xs = [x for x in xs if x is not None]
    return round(statistics.fmean(xs), 3) if xs else None


def main():
    probes = {p["id"]: p for p in json.load(open(sys.argv[1], encoding="utf-8"))["items"]}
    rows = []
    for run in sys.argv[2:]:
        for name in sorted(os.listdir(run)):
            if name.endswith(".jsonl"):
                for line in open(os.path.join(run, name), encoding="utf-8"):
                    r = json.loads(line)
                    user = [m["content"] for m in probes[r["id"]]["messages"] if m["role"] == "user"][-1]
                    v = rm.vector(r["content"] or "", partner=user)
                    rows.append((r, v))
    out = {"rows": len(rows), "casual": {}, "cg_units": {}, "finish_not_stop": {}}
    groups = defaultdict(list)
    for r, v in rows:
        groups[(r["cond"], r["set"], r["lang"], r.get("level"))].append((r, v))
        if r["finish"] != "stop":
            out["finish_not_stop"][r["cond"]] = out["finish_not_stop"].get(r["cond"], 0) + 1
    conds = ORDER + sorted({r['cond'] for r, _ in rows} - set(ORDER))  # later runs add conditions
    for cond in conds:
        for lang in ("zh", "ja", "en"):
            g = groups.get((cond, "casual", lang, None), [])
            if not g:
                continue
            vs = [v for _, v in g]
            same = sum(v["lang"] == lang for v in vs)
            vs_same = [v for v in vs if v["lang"] == lang]
            e = {
                "n": len(vs),
                "same_lang": same,
                "same_lang_ci": wilson(same, len(vs)),
                "reply_langs": dict(sorted({k: sum(v["lang"] == k for v in vs) for k in ("zh", "ja", "en")}.items())),
                "units_median": med([v["units"] for v in vs_same]),
                "len_ratio_median": med([v["len_ratio"] for v in vs_same]),
                "lists": sum(bool(v["lists"]) for v in vs),
                "markdown": sum(bool(v["markdown"]) for v in vs),
                "service": sum(bool(v["service"]) for v in vs_same),
                "question_back": sum(bool(v["question_back"]) for v in vs_same),
                "colloquial_per100_mean": mean([v["colloquial_per100"] for v in vs_same]),
                "written_per100_mean": mean([v["written_per100"] for v in vs_same]),
            }
            if lang == "ja":
                pol = [v["ja_polite_end_share"] for v in vs_same]
                e["ja_polite_end_share_mean"] = mean(pol)
                e["ja_all_polite"] = sum(p == 1.0 for p in pol if p is not None)
                e["ja_all_plain"] = sum(p == 0.0 for p in pol if p is not None)
                e["ja_contractions_per100_mean"] = mean([v["ja_contractions_per100"] for v in vs_same])
            elif lang == "en":
                e["en_contractions_per100w_mean"] = mean([v["en_contractions_per100w"] for v in vs_same])
            else:
                e["particles_per100_mean"] = mean([v["particles_per100"] for v in vs_same])
                e["f_score_median"] = med([v["f_score"] for v in vs_same])
            out["casual"].setdefault(cond, {})[lang] = e
        cg = {}
        for level in ("none", "brief", "rich"):
            g = groups.get((cond, "cg", "zh", level), [])
            if g:
                cg[level] = {"n": len(g), "units_median": med([v["units"] for _, v in g]),
                             "same_lang": sum(v["lang"] == "zh" for _, v in g)}
        if cg:
            out["cg_units"][cond] = cg
    json.dump(out, sys.stdout, ensure_ascii=False, indent=1)


if __name__ == "__main__":
    main()
