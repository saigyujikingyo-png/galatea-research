"""Japanese extension batch plan: quota units and LLM batches from the constants in check_seed_ja.py (JA-PLAN r1 2.1).

Deterministic, no LLM, no network. A unit is category x anchor (or pair rotation) x register x length band x Latin
band, duplex subcategories apart; each has a target count. Controlled rounding (lr_matrix below) keeps the
per-category register, length and Latin marginals exact for the singles, so the corpus lands on the plan:
  singles   per category: anchor x register (register totals from PLAN_POLITE_SHARE), then x length band, then x
            Latin band; an XS line cannot carry two or more Latin words (2 words already exceed 8 morae), so XS-J2/J3
            counts are swapped with S-J0 of the same cell (both marginals kept)
  duplex    subcat x anchor (controlled rounding), register by cell, per-subcat length profiles (as the Chinese batch)
            and Latin profiles (backchannel and think_opener J0 only; resume, self repair and reminder 84/16)
  pairs     study_daily + 3 non-default anchors per group, exclusions of check_seed_ja.PAIR_EXCLUDE, L capped at 15 %
            of a category's groups (excess to M), register per group from the category share
Batches: at most 25 lines (pairs 20 texts) per call, 1.4x overgeneration (JA-PLAN 2.1).

usage: python expand_plan_ja.py OUT_DIR
"""
import json
import math
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import check_seed_ja as cj  # noqa: E402
import expand_plan as ep  # noqa: E402

NONDEFAULT = ep.NONDEFAULT
LEN = [b[0] for b in cj.LENGTH_BANDS]
LAT = list(cj.LATIN_BANDS)
REG = list(cj.REGISTERS)
OVERGEN = 1.4
MAX_SINGLE_BATCH, MAX_PAIR_BATCH = 25, 20
DUPLEX_LEN = {"backchannel": (100, 0, 0, 0), "think_opener": (100, 0, 0, 0), "reminder": (60, 40, 0, 0),
              "resume": (40, 45, 15, 0), "self_repair": (0, 85, 15, 0)}
DUPLEX_LAT = {"backchannel": (100, 0, 0, 0), "think_opener": (100, 0, 0, 0), "reminder": (84, 16, 0, 0),
              "resume": (84, 16, 0, 0), "self_repair": (84, 16, 0, 0)}
TEMPLATE = {"read_hard": "read_hard", "duplex_short": "duplex"}


def register_totals(n, polite_share):
    return ep.lr_split(n, [1 - polite_share, polite_share])


def lr_matrix(rows, cols):
    """Controlled rounding of rows x cols with exact row and column sums, every cell the floor or the ceiling of its
    proportional value. expand_plan.lr_matrix is greedy and can fail; this one completes the greedy pass with
    augmenting paths over cells with a fractional part (a solution always exists for a two-way table)."""
    total = sum(rows)
    if total != sum(cols):
        raise SystemExit("row and column totals differ")
    if total == 0:
        return [[0] * len(cols) for _ in rows]
    raw = [[r * c / total for c in cols] for r in rows]
    m = [[math.floor(x + 1e-12) for x in row] for row in raw]
    frac = [[raw[i][j] - m[i][j] for j in range(len(cols))] for i in range(len(rows))]
    need_r = [r - sum(m[i]) for i, r in enumerate(rows)]
    need_c = [c - sum(m[i][j] for i in range(len(rows))) for j, c in enumerate(cols)]
    up = set()
    for f, i, j in sorted(((frac[i][j], i, j) for i in range(len(rows)) for j in range(len(cols))), key=lambda t: (-t[0], t[1], t[2])):
        if f > 1e-12 and need_r[i] > 0 and need_c[j] > 0:
            up.add((i, j))
            need_r[i] -= 1
            need_c[j] -= 1
    while any(need_r):
        start = next(i for i, v in enumerate(need_r) if v > 0)
        prev, frontier, end = {("r", start): None}, [("r", start)], None
        while frontier and end is None:
            nxt = []
            for kind, k in frontier:
                if kind == "r":
                    for j in range(len(cols)):
                        if frac[k][j] > 1e-12 and (k, j) not in up and ("c", j) not in prev:
                            prev[("c", j)] = (kind, k)
                            if need_c[j] > 0:
                                end = ("c", j)
                                break
                            nxt.append(("c", j))
                else:
                    for i in range(len(rows)):
                        if (i, k) in up and ("r", i) not in prev:
                            prev[("r", i)] = (kind, k)
                            nxt.append(("r", i))
                if end:
                    break
            frontier = nxt
        if end is None:
            raise SystemExit("controlled rounding failed")
        node = end
        while prev[node] is not None:
            p = prev[node]
            if p[0] == "r":
                up.add((p[1], node[1]))
            else:
                up.discard((node[1], p[1]))
            node = p
        need_r[start] -= 1
        need_c[end[1]] -= 1
    for i, j in up:
        m[i][j] += 1
    return m


def fix_xs_latin(out):
    """XS lines hold at most one Latin word; move XS-J2/J3 counts to S and the same count of S-J0 to XS-J0."""
    key = lambda u: (u["kind"], u["category"], u.get("anchor"), tuple(u.get("anchors") or ()), u.get("dropped"),
                     u["subcat"], u["register"])
    by = {}
    for u in out:
        by.setdefault(key(u), []).append(u)
    log = []
    for k, us in by.items():
        for u in [x for x in us if x["length"] == "XS" and x["latin"] in ("J2", "J3") and x["n"] > 0]:
            n = u["n"]
            s0 = next((x for x in us if x["length"] == "S" and x["latin"] == "J0" and x["n"] > 0), None)
            take = min(n, s0["n"]) if s0 else 0
            if take:
                s0["n"] -= take
                us.append({**u, "length": "XS", "latin": "J0", "n": take})
            us.append({**u, "length": "S", "n": n})
            if n - take:
                log.append((k, n - take))
            u["n"] = 0
    merged = {}
    for us in by.values():
        for u in us:
            if u["n"] <= 0:
                continue
            mk = key(u) + (u["length"], u["latin"])
            if mk in merged:
                merged[mk]["n"] += u["n"]
            else:
                merged[mk] = dict(u)
    return list(merged.values()), log


def _cells_to_units(c, cells, template, subcat=None):
    """cells: [(anchor, register, n)] of one category -> units with exact length and Latin marginals."""
    total = sum(n for _, _, n in cells)
    len_tot = ep.lr_split(total, cj.PLAN_LEN_PCT[c])
    lm = lr_matrix([n for _, _, n in cells], len_tot)
    rows = [(a, r, L, lm[i][j]) for i, (a, r, _) in enumerate(cells) for j, L in enumerate(LEN) if lm[i][j]]
    lat_tot = ep.lr_split(total, cj.PLAN_LATIN_PCT[c])
    xm = lr_matrix([n for *_, n in rows], lat_tot)
    out = []
    for i, (a, r, L, _) in enumerate(rows):
        for j, X in enumerate(LAT):
            if xm[i][j]:
                out.append({"kind": "single", "template": template, "category": c, "anchor": a, "register": r,
                            "length": L, "latin": X, "subcat": subcat, "n": xm[i][j]})
    return out


def units():
    out = []
    for c in cj.CATEGORIES:
        if c == "duplex_short":
            continue
        row = cj.PLAN_SINGLES[c]
        regs = register_totals(sum(row), cj.PLAN_POLITE_SHARE[c])
        ar = lr_matrix(list(row), regs)
        cells = [(a, REG[k], ar[i][k]) for i, a in enumerate(cj.ANCHOR_COLS) for k in range(2) if ar[i][k]]
        out += _cells_to_units(c, cells, TEMPLATE.get(c, "single"))
    # duplex singles
    singles_sub = {s: n - 4 * cj.DUPLEX_PAIR_SUBCATS.get(s, 0) for s, n in cj.DUPLEX_SUBCAT_TOTAL.items()}
    subs = list(singles_sub)
    mat = lr_matrix([singles_sub[s] for s in subs], list(cj.PLAN_SINGLES["duplex_short"]))
    cells = [(s, a, mat[i][j]) for i, s in enumerate(subs) for j, a in enumerate(cj.ANCHOR_COLS) if mat[i][j]]
    regs = register_totals(sum(n for *_, n in cells), cj.PLAN_POLITE_SHARE["duplex_short"])
    rm = lr_matrix([n for *_, n in cells], regs)
    for i, (s, a, _) in enumerate(cells):
        for k, r in enumerate(REG):
            n_r = rm[i][k]
            for L, nl in zip(LEN, ep.lr_split(n_r, DUPLEX_LEN[s])):
                for X, nx in zip(LAT, ep.lr_split(nl, DUPLEX_LAT[s])):
                    if nx:
                        out.append({"kind": "single", "template": "duplex", "category": "duplex_short", "anchor": a,
                                    "register": r, "length": L, "latin": X, "subcat": s, "n": nx})
    # pairs
    for c in cj.CATEGORIES:
        g = cj.PLAN_PAIRED_GROUPS[c]
        excl = cj.PAIR_EXCLUDE[c]
        if sum(excl) != g:
            raise SystemExit(f"{c}: pair exclusions {sum(excl)} != groups {g}")
        lens = ep.lr_split(g, cj.PLAN_LEN_PCT[c])
        cap_l = math.floor(0.15 * g)
        if lens[3] > cap_l:
            lens[2] += lens[3] - cap_l
            lens[3] = cap_l
        slots = []
        for L, nl in zip(LEN, lens):
            for X, nx in zip(LAT, ep.lr_split(nl, cj.PLAN_LATIN_PCT[c])):
                slots += [(L, X)] * nx
        n_pol = register_totals(g, cj.PLAN_POLITE_SHARE[c])[1]
        polite_at = {round((k + 0.5) * g / n_pol - 0.5) for k in range(n_pol)} if n_pol else set()
        left_x = dict(zip(NONDEFAULT, excl))
        dup_left = dict(cj.DUPLEX_PAIR_SUBCATS) if c == "duplex_short" else None
        agg = {}
        for gi, (L, X) in enumerate(slots):
            dropped = max(NONDEFAULT, key=lambda a: (left_x[a], -NONDEFAULT.index(a)))
            left_x[dropped] -= 1
            sub = None
            if dup_left is not None:
                sub = max(dup_left, key=lambda s: (dup_left[s], -list(dup_left).index(s)))
                dup_left[sub] -= 1
            r = "polite" if gi in polite_at else "plain"
            agg[(dropped, L, X, sub, r)] = agg.get((dropped, L, X, sub, r), 0) + 1
        for (dropped, L, X, sub, r), k in agg.items():
            out.append({"kind": "pair", "template": "pair", "category": c,
                        "anchors": ["study_daily"] + [a for a in NONDEFAULT if a != dropped], "dropped": dropped,
                        "register": r, "length": L, "latin": X, "subcat": sub, "n": k})
    out, _ = fix_xs_latin(out)
    return out


def plan_sha256(us):
    import hashlib
    return hashlib.sha256(json.dumps(us, sort_keys=True, ensure_ascii=False).encode("utf-8")).hexdigest()


def batches(us, overgen=OVERGEN):
    out = []
    for ui, u in enumerate(us):
        req = math.ceil(u["n"] * overgen)
        cap = MAX_PAIR_BATCH if u["kind"] == "pair" else MAX_SINGLE_BATCH
        for bi, k in enumerate(ep.lr_split(req, [1] * math.ceil(req / cap))):
            out.append({"batch_id": f"j{ui:04d}-b{bi:02d}", "unit": ui, "n_request": k, **{x: u[x] for x in u if x != "n"}})
    return out


def summary(us):
    lines = {c: 0 for c in cj.CATEGORIES}
    anchors = {a: 0 for a in cj.ANCHOR_COLS}
    reg = {r: 0 for r in REG}
    length = {L: 0 for L in LEN}
    lat = {X: 0 for X in LAT}
    excluded = {a: 0 for a in NONDEFAULT}
    subcat = {}
    for u in us:
        k = u["n"] if u["kind"] == "single" else 4 * u["n"]
        lines[u["category"]] += k
        reg[u["register"]] += k
        length[u["length"]] += k
        lat[u["latin"]] += k
        if u["kind"] == "single":
            anchors[u["anchor"]] += u["n"]
        else:
            for a in u["anchors"]:
                anchors[a] += u["n"]
            excluded[u["dropped"]] += u["n"]
        if u["subcat"]:
            subcat[u["subcat"]] = subcat.get(u["subcat"], 0) + k
    return {"lines_per_category": lines, "lines_per_anchor": anchors, "lines_per_register": reg,
            "lines_per_length": length, "lines_per_latin": lat, "pair_exclusions": excluded,
            "duplex_subcat_lines": subcat, "total_lines": sum(lines.values()), "unique_texts": sum(u["n"] for u in us)}


def main(argv=None):
    argv = sys.argv[1:] if argv is None else argv
    out = Path(argv[0])
    out.mkdir(parents=True, exist_ok=True)
    us = units()
    bs = batches(us)
    s = summary(us)
    (out / "units-ja.json").write_text(json.dumps({"summary": s, "plan_sha256": plan_sha256(us), "units": us},
                                                  ensure_ascii=False, indent=1), encoding="utf-8")
    (out / "batches-ja.jsonl").write_text("".join(json.dumps(b, ensure_ascii=False) + "\n" for b in bs), encoding="utf-8")
    print(json.dumps({**s, "units": len(us), "batches": len(bs), "requested_texts": sum(b["n_request"] for b in bs)},
                     ensure_ascii=False))


if __name__ == "__main__":
    main()
