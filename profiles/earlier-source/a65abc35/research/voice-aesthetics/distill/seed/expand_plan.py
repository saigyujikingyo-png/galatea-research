"""Corpus v1 expansion plan: quota units and LLM batches from the blueprint constants in check_seed.py.

Deterministic, no LLM, no network. Produces the units of DISTILL-CORPUS-BLUEPRINT section 2 and EXPANSION-PROMPT
section 1: category x anchor (or pair rotation) x length band x mix band, duplex subcategories, read_hard and pure_en,
each with its target count (largest-remainder rounding), then batches of <= 25 lines (pairs <= 20 texts) at 1.3x.

Design choices made here (design values, recorded in the output):
- pair rotation: emotional_steady pairs always drop curious_light and banter_curious pairs always drop gentle_steady
  (the two intentional zeros of section 2.3); the other categories share the remaining exclusions so that every
  non-default anchor is excluded in exactly 120 of the 480 groups (section 3.3);
- pairs use the category length mix with L capped at 15% of the category's pairs (excess moves to M);
- duplex singles: subcat lines = section 2.6 minus the 20 duplex pair groups (10 resume, 10 reminder); fixed
  per-subcat length and mix profiles chosen so the category stays within the checker's 3% tolerances.

usage: python expand_plan.py OUT_DIR
"""
import json
import math
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import check_seed as cs  # noqa: E402

NONDEFAULT = ("late_night_low", "curious_light", "gentle_steady", "tired_flat")
LEN = [b[0] for b in cs.LENGTH_BANDS]          # XS S M L
MIX = list(cs.MIX_BANDS)                       # M0..M4
OVERGEN = 1.3
MAX_SINGLE_BATCH, MAX_PAIR_BATCH = 25, 20
# Pair exclusions per category: (late_night_low, curious_light, gentle_steady, tired_flat)
PAIR_EXCLUDE = {
    "code_mix_work": (48, 32, 32, 48), "daily_life": (30, 20, 20, 30), "explain_breath": (30, 20, 20, 30),
    "emotional_steady": (0, 40, 0, 0), "banter_curious": (0, 0, 40, 0), "duplex_short": (6, 4, 4, 6),
    "read_hard": (6, 4, 4, 6), "pure_en": (0, 0, 0, 0)}
DUPLEX_PAIR_SUBCATS = {"resume": 10, "reminder": 10}
DUPLEX_SUBCAT_TOTAL = {"backchannel": 330, "resume": 260, "self_repair": 250, "reminder": 160, "think_opener": 50}
DUPLEX_LEN = {"backchannel": (100, 0, 0, 0), "think_opener": (100, 0, 0, 0), "reminder": (60, 40, 0, 0),
              "resume": (40, 45, 15, 0), "self_repair": (0, 85, 15, 0)}
DUPLEX_MIX = {"backchannel": (100, 0, 0, 0, 0), "think_opener": (100, 0, 0, 0, 0),
              "reminder": (53, 34, 13, 0, 0), "resume": (53, 34, 13, 0, 0), "self_repair": (53, 34, 13, 0, 0)}
TEMPLATE = {"read_hard": "read_hard", "pure_en": "pure_en", "duplex_short": "duplex"}


def lr_split(total, weights):
    """Largest-remainder split of an integer total by non-negative weights."""
    s = sum(weights)
    if total == 0 or s == 0:
        return [0] * len(weights)
    raw = [total * w / s for w in weights]
    out = [math.floor(x) for x in raw]
    for i in sorted(range(len(raw)), key=lambda i: (-(raw[i] - out[i]), i))[: total - sum(out)]:
        out[i] += 1
    return out


def lr_matrix(rows, cols):
    """Controlled rounding of the proportional table rows x cols: row sums and column sums both exact."""
    total = sum(rows)
    if total != sum(cols):
        raise SystemExit("row and column totals differ")
    raw = [[r * c / total for c in cols] for r in rows]
    m = [[math.floor(x) for x in row] for row in raw]
    need_r = [r - sum(m[i]) for i, r in enumerate(rows)]
    need_c = [c - sum(m[i][j] for i in range(len(rows))) for j, c in enumerate(cols)]
    cells = sorted(((raw[i][j] - m[i][j], i, j) for i in range(len(rows)) for j in range(len(cols))), key=lambda t: (-t[0], t[1], t[2]))
    for _, i, j in cells:
        if need_r[i] > 0 and need_c[j] > 0:
            m[i][j] += 1
            need_r[i] -= 1
            need_c[j] -= 1
    if any(need_r) or any(need_c):
        raise SystemExit("controlled rounding failed")
    return m


def fix_xs_m1(out):
    """XS-M1 cannot exist: one English syllable in <= 6 syllables is already > 15 % (check_seed.analyse_text gives M2).
    Swap each XS-M1 count with S-M0 inside the same (kind, category, anchor(s), subcat), which keeps both the length and
    the mix marginals; if no S-M0 is available, the count becomes XS-M2 and is logged."""
    log = []
    key = lambda u: (u["kind"], u["category"], u.get("anchor"), tuple(u.get("anchors") or ()), u.get("dropped"), u["subcat"])
    by = {}
    for u in out:
        by.setdefault(key(u), []).append(u)
    for k, us in by.items():
        for u in [x for x in us if x["length"] == "XS" and x["mix"] == "M1"]:
            n = u["n"]
            s0 = next((x for x in us if x["length"] == "S" and x["mix"] == "M0" and x["n"] > 0), None)
            take = min(n, s0["n"]) if s0 else 0
            if take:
                s0["n"] -= take
                us.append({**u, "length": "S", "mix": "M1", "n": take})
                us.append({**u, "length": "XS", "mix": "M0", "n": take})
            if n - take:
                us.append({**u, "mix": "M2", "n": n - take})
                log.append((k, n - take))
            u["n"] = 0
    merged = {}
    for us in by.values():
        for u in us:
            if u["n"] <= 0:
                continue
            mk = key(u) + (u["length"], u["mix"])
            if mk in merged:
                merged[mk]["n"] += u["n"]
            else:
                merged[mk] = dict(u)
    return list(merged.values()), log


def units():
    out = []
    # ---- singles
    for c in cs.CATEGORIES:
        row = cs.PLAN_SINGLES[c]
        if c == "duplex_short":
            continue
        for ai, anchor in enumerate(cs.PLAN_ANCHOR_COLS):
            for L, nl in zip(LEN, lr_split(row[ai], cs.PLAN_LEN_PCT[c])):
                for M, nm in zip(MIX, lr_split(nl, cs.PLAN_MIX_PCT[c])):
                    if nm:
                        out.append({"kind": "single", "template": TEMPLATE.get(c, "single"), "category": c, "anchor": anchor,
                                    "length": L, "mix": M, "subcat": None, "n": nm})
    # ---- duplex singles: subcat x anchor (controlled rounding), then per-subcat length and mix profiles
    singles_sub = {s: n - 4 * DUPLEX_PAIR_SUBCATS.get(s, 0) for s, n in DUPLEX_SUBCAT_TOTAL.items()}
    subs = list(singles_sub)
    mat = lr_matrix([singles_sub[s] for s in subs], list(cs.PLAN_SINGLES["duplex_short"]))
    for si, s in enumerate(subs):
        for ai, anchor in enumerate(cs.PLAN_ANCHOR_COLS):
            for L, nl in zip(LEN, lr_split(mat[si][ai], DUPLEX_LEN[s])):
                for M, nm in zip(MIX, lr_split(nl, DUPLEX_MIX[s])):
                    if nm:
                        out.append({"kind": "single", "template": "duplex", "category": "duplex_short", "anchor": anchor,
                                    "length": L, "mix": M, "subcat": s, "n": nm})
    # ---- pairs: every group = study_daily + 3 non-default anchors; n counts texts (groups)
    for c in cs.CATEGORIES:
        g = cs.PLAN_PAIRED_GROUPS[c]
        if not g:
            continue
        excl = PAIR_EXCLUDE[c]
        if sum(excl) != g:
            raise SystemExit(f"{c}: pair exclusions {sum(excl)} != groups {g}")
        pct = list(cs.PLAN_LEN_PCT[c])
        lens = lr_split(g, pct)
        cap_l = math.floor(0.15 * g)
        if lens[3] > cap_l:
            lens[2] += lens[3] - cap_l
            lens[3] = cap_l
        lm = []                                     # one (length band, mix band) per group, exact per category
        for L, nl in zip(LEN, lens):
            for M, nm in zip(MIX, lr_split(nl, cs.PLAN_MIX_PCT[c])):
                lm += [(L, M)] * nm
        left_x = dict(zip(NONDEFAULT, excl))
        slots = []                                  # one entry per group: (dropped, length band, mix band)
        for L, M in lm:
            dropped = max(NONDEFAULT, key=lambda a: (left_x[a], -NONDEFAULT.index(a)))
            left_x[dropped] -= 1
            slots.append((dropped, L, M))
        if c == "duplex_short":                     # exact subcat counts, spread over the ordered group list
            left = dict(DUPLEX_PAIR_SUBCATS)
            if sum(left.values()) != len(slots):
                raise SystemExit("duplex pair subcats do not cover the duplex pair groups")
            names, seq = list(left), []
            for _ in slots:
                pick = max(names, key=lambda s: (left[s], -names.index(s)))
                seq.append(pick)
                left[pick] -= 1
        else:
            seq = [None] * len(slots)
        agg = {}
        for (dropped, L, M), s in zip(slots, seq):
            agg[(dropped, L, M, s)] = agg.get((dropped, L, M, s), 0) + 1
        for (dropped, L, M, s), k in agg.items():
            out.append({"kind": "pair", "template": "pair", "category": c,
                        "anchors": ["study_daily"] + [a for a in NONDEFAULT if a != dropped],
                        "dropped": dropped, "length": L, "mix": M, "subcat": s, "n": k})
    out, _ = fix_xs_m1(out)
    return out


def plan_sha256(us):
    """Identity of a unit list, so a unit index written by one tool is not read against another plan."""
    import hashlib
    return hashlib.sha256(json.dumps(us, sort_keys=True, ensure_ascii=False).encode("utf-8")).hexdigest()


def batches(us):
    out = []
    for ui, u in enumerate(us):
        req = math.ceil(u["n"] * OVERGEN)
        cap = MAX_PAIR_BATCH if u["kind"] == "pair" else MAX_SINGLE_BATCH
        for bi, k in enumerate(lr_split(req, [1] * math.ceil(req / cap))):
            out.append({"batch_id": f"u{ui:04d}-b{bi:02d}", "unit": ui, "n_request": k, **{x: u[x] for x in u if x != "n"}})
    return out


def summary(us):
    lines = {c: 0 for c in cs.CATEGORIES}
    anchors = {a: 0 for a in cs.PLAN_ANCHOR_COLS}
    excluded = {a: 0 for a in NONDEFAULT}
    subcat = {}
    for u in us:
        if u["kind"] == "single":
            lines[u["category"]] += u["n"]
            anchors[u["anchor"]] += u["n"]
        else:
            lines[u["category"]] += 4 * u["n"]
            for a in u["anchors"]:
                anchors[a] += u["n"]
            excluded[u["dropped"]] += u["n"]
        if u["subcat"]:
            subcat[u["subcat"]] = subcat.get(u["subcat"], 0) + (u["n"] if u["kind"] == "single" else 4 * u["n"])
    return {"lines_per_category": lines, "lines_per_anchor": anchors, "pair_exclusions": excluded,
            "duplex_subcat_lines": subcat, "total_lines": sum(lines.values()),
            "unique_texts": sum(u["n"] for u in us)}


def main(argv=None):
    argv = sys.argv[1:] if argv is None else argv
    out = Path(argv[0])
    out.mkdir(parents=True, exist_ok=True)
    us = units()
    bs = batches(us)
    s = summary(us)
    (out / "units.json").write_text(json.dumps({"summary": s, "units": us}, ensure_ascii=False, indent=1), encoding="utf-8")
    (out / "batches.jsonl").write_text("".join(json.dumps(b, ensure_ascii=False) + "\n" for b in bs), encoding="utf-8")
    print(json.dumps({**s, "units": len(us), "batches": len(bs), "requested_texts": sum(b["n_request"] for b in bs)}, ensure_ascii=False))


if __name__ == "__main__":
    main()
