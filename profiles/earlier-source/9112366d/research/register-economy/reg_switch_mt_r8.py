"""Experiment analysis (not project code): R8 run 6, multi-turn register probes (2026-11-02, Spark B). Families
(level): ja-casual (the user asks to drop keigo, last turn casual: plain form expected), ja-elder (an older person or a
superior, polite throughout: です/ます expected), zh-elder (an older person: 您 or respectful wording expected) and
zh-peer (the same questions from a peer: 你 and colloquial wording expected). Conditions base, exp5-d248, exp5-d1992
without a prompt. Only the reply to the last user turn is measured, with register_metrics.vector.
usage: python reg_switch_mt_r8.py <probes.json> <run_dir> > summary.json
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
    groups = defaultdict(list)
    for name in sorted(os.listdir(sys.argv[2])):
        if not name.endswith(".jsonl"):
            continue
        for line in open(os.path.join(sys.argv[2], name), encoding="utf-8"):
            r = json.loads(line)
            p = probes[r["id"]]
            v = rm.vector(r["content"] or "", partner=p["messages"][-1]["content"])
            groups[(r["cond"], p["level"])].append((p["lang"], v))
    out = {}
    for (cond, family), rows in sorted(groups.items()):
        lang = rows[0][0]
        same = [v for lg, v in rows if v["lang"] == lg]
        e = {"n": len(rows), "same_lang": len(same), "units_mean": mean([v["units"] for v in same])}
        if lang == "ja":
            pol = [v["ja_polite_end_share"] for v in same]
            e.update({"polite_end_share_mean": mean(pol), "all_polite": sum(p == 1.0 for p in pol if p is not None),
                      "all_plain": sum(p == 0.0 for p in pol if p is not None),
                      "keigo_per100_mean": mean([v["ja_keigo_per100"] for v in same])})
        else:
            e.update({"uses_nin": sum((v["nin_per100"] or 0) > 0 for v in same),
                      "particles_per100_mean": mean([v["particles_per100"] for v in same]),
                      "colloquial_per100_mean": mean([v["colloquial_per100"] for v in same]),
                      "written_per100_mean": mean([v["written_per100"] for v in same])})
        out.setdefault(cond, {})[family] = e
    json.dump(out, sys.stdout, ensure_ascii=False, indent=1)


if __name__ == "__main__":
    main()
