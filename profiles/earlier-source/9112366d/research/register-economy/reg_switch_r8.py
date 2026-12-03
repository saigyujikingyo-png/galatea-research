"""Experiment analysis (not project code): R8 register-switch probes (2026-11-02, Spark B). 12 openers x polite/casual x
zh/ja/en; conditions base, exp5-d248, exp5-d1992 without a prompt. For each condition, language and user register: reply
in the user's language, length, and register markers from register_metrics.vector (ja: share of polite utterance ends,
replies wholly polite/plain; zh: 您 and formal/colloquial markers; en: contractions, colloquial and formal markers).
Accommodation = the reply's marker under polite input minus under casual input, paired by opener.
usage: python reg_switch_r8.py <probes.json> <run_dir> > summary.json
"""
import json
import os
import statistics
import sys
from collections import defaultdict

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import register_metrics as rm  # noqa: E402


def mean(xs):
    xs = [x for x in xs if x is not None]
    return round(statistics.fmean(xs), 3) if xs else None


def main():
    probes = {p["id"]: p for p in json.load(open(sys.argv[1], encoding="utf-8"))["items"]}
    by = defaultdict(dict)
    for name in sorted(os.listdir(sys.argv[2])):
        if not name.endswith(".jsonl"):
            continue
        for line in open(os.path.join(sys.argv[2], name), encoding="utf-8"):
            r = json.loads(line)
            p = probes[r["id"]]
            v = rm.vector(r["content"] or "", partner=p["messages"][-1]["content"])
            by[(r["cond"], r["lang"])][(p["scenario"], p["level"])] = v
    out = {}
    for (cond, lang), cells in sorted(by.items()):
        e = {}
        for level in ("polite", "casual"):
            vs = [v for (k, lv), v in cells.items() if lv == level]
            same = [v for v in vs if v["lang"] == lang]
            row = {"n": len(vs), "same_lang": len(same), "units_mean": mean([v["units"] for v in same])}
            if lang == "ja":
                row["polite_end_share_mean"] = mean([v["ja_polite_end_share"] for v in same])
                row["all_polite"] = sum(v["ja_polite_end_share"] == 1.0 for v in same)
                row["all_plain"] = sum(v["ja_polite_end_share"] == 0.0 for v in same)
                row["keigo_per100_mean"] = mean([v["ja_keigo_per100"] for v in same])
            elif lang == "zh":
                row["uses_nin"] = sum((v["nin_per100"] or 0) > 0 for v in same)
                row["written_per100_mean"] = mean([v["written_per100"] for v in same])
                row["colloquial_per100_mean"] = mean([v["colloquial_per100"] for v in same])
                row["particles_per100_mean"] = mean([v["particles_per100"] for v in same])
            else:
                row["contractions_per100w_mean"] = mean([v["en_contractions_per100w"] for v in same])
                row["colloquial_per100_mean"] = mean([v["colloquial_per100"] for v in same])
                row["written_per100_mean"] = mean([v["written_per100"] for v in same])
            e[level] = row
        key = {"ja": "ja_polite_end_share", "zh": "nin_per100", "en": "en_contractions_per100w"}[lang]
        diffs = []
        for k in range(1, 13):
            a, b = cells.get((k, "polite")), cells.get((k, "casual"))
            if a and b and a["lang"] == lang and b["lang"] == lang and a.get(key) is not None and b.get(key) is not None:
                diffs.append(a[key] - b[key])
        e["paired_polite_minus_casual"] = {"marker": key, "pairs": len(diffs), "mean": mean(diffs),
                                           "positive": sum(d > 0 for d in diffs), "negative": sum(d < 0 for d in diffs)}
        out.setdefault(cond, {})[lang] = e
    json.dump(out, sys.stdout, ensure_ascii=False, indent=1)


if __name__ == "__main__":
    main()
