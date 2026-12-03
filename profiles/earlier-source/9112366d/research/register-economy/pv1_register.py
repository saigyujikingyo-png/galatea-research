#!/usr/bin/env python3
"""Experiment harness (not project code): R2 of docs/REGISTER-ECONOMY.md on a PV1 run (2026-11-01).

1. Register vectors of the gated final replies (arm G) vs the first drafts (arm U), per unit and overall.
2. Does the Kimi quality gate push register toward written? Spearman between the gate score and length, length ratio,
   sentence length, particles, doublet formality (formal minus colloquial doublet hits) and question-back, per unit and
   overall; and the same vectors for gate >= gate_min vs below.
Reads the PV1 run folder only (candidates and gate scores); experiment-grade data, trainingReady=false.
usage: pv1_register.py RUN_DIR [GATE_MIN=4]
"""
import collections
import glob
import json
import os
import statistics as st
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import register_metrics as R  # noqa: E402

run, gate_min = sys.argv[1], int(sys.argv[2]) if len(sys.argv) > 2 else 4
cands = {}
for f in glob.glob(os.path.join(run, "unit-*", "shard-*", "candidates.jsonl")):
    for line in open(f, encoding="utf-8"):
        c = json.loads(line)
        if "scenario" in c and c.get("final"):
            cands[c["id"]] = c
gate = {}
for f in glob.glob(os.path.join(run, "gate", "*", "kimi.jsonl")):
    for line in open(f, encoding="utf-8"):
        g = json.loads(line)
        gate[g["candidate_id"]] = g["score"]


def partner(c):
    return next((m["content"] for m in reversed(c["scenario"]) if m.get("role") == "user"), None)


KEYS = ("units_median", "len_ratio_median", "mean_sentence_chars_median", "particles_per100_mean", "doublet_formality",
        "service_rate", "lists_rate", "question_back_rate", "f_score_mean", "ja_polite_end_share_mean", "lang_counts")


def summary(rows, field):
    vecs = [R.vector(c[field], partner(c)) for c in rows]
    full = R.summarise(vecs, [partner(c) for c in rows]) if vecs else {"n": 0}
    return {"n": full["n"], **{k: full.get(k) for k in KEYS if k in full}}


by_unit = collections.defaultdict(list)
for c in cands.values():
    by_unit[c["unit"]].append(c)
out = {"candidates": len(cands), "gate_scored": sum(i in gate for i in cands), "arms": {}, "gate_bias": {}}
for unit, rows in sorted(by_unit.items()) + [("ALL", list(cands.values()))]:
    out["arms"][unit] = {"U_first_draft": summary(rows, "first_draft"), "G_final": summary(rows, "final"),
                         "revised": sum(c.get("final") != c.get("first_draft") for c in rows)}
    scored = [c for c in rows if c["id"] in gate]
    if len(scored) >= 5:
        vecs = [R.vector(c["final"], partner(c)) for c in scored]
        ys = [gate[c["id"]] for c in scored]
        feats = {"units": [v["units"] for v in vecs], "len_ratio": [v["len_ratio"] or 0 for v in vecs],
                 "sentence_units": [v["mean_sentence_units"] for v in vecs],
                 "particles": [v["particles_per100"] or 0 for v in vecs],
                 "doublet_formal_minus_colloquial": [(v["doublet_formal"] or 0) - (v["doublet_colloquial"] or 0) for v in vecs],
                 "question_back": [int(bool(v["question_back"])) for v in vecs]}
        out["gate_bias"][unit] = {
            "n": len(scored), "score_mean": round(st.mean(ys), 3),
            "spearman_score_vs": {k: (round(r, 3) if (r := R.spearman(x, ys)) is not None else None) for k, x in feats.items()},
            "pass": summary([c for c in scored if gate[c["id"]] >= gate_min], "final"),
            "fail": summary([c for c in scored if gate[c["id"]] < gate_min], "final")}
print(json.dumps(out, ensure_ascii=False, indent=1))
