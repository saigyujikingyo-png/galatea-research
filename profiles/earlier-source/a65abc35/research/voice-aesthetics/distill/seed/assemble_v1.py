"""Corpus v1 assembly (text layer): quota texts from the expansion pool -> records, families, splits, pilot draw.

Route-neutral: fish_control = text (no style tags). The style control (Chinese tags or per-tier reference audio,
whichever the tier test r2 selects) is applied in a later step; check with check_seed.py --controls none.

Steps (DISTILL-CORPUS-BLUEPRINT sections 2, 5, 6, 7):
1. normalise every expanded line (half-width space between CJK and Latin/digits; sentence-final punctuation);
2. drop lines that fail the per-record checks, persona/rare-character/pure-English warnings, the lock-corpus
   exclusion (3-gram Jaccard >= 0.5), the expansion flags, or the experimenter's spot-check defects;
3. fill each quota unit of expand_plan from lines whose MEASURED bands match the unit (same rule as
   expand_run.tally), scarcest units first, under diversity caps (no near duplicate >= 0.5 of a selected text,
   CJK 4-gram, opener, first-unit and ending caps below the checker's warning thresholds); pass 2 relaxes the
   caps to just under the error thresholds; pass 3 fills a still-short unit from the adjacent length or mix
   band of the same kind/category/anchor/subcat (logged as near_band);
4. records: pairs -> 4 records (study_daily + 3 anchors); mid -> toward balanced over the allowed anchors,
   lambda 0.5 (acknowledgement subcats only toward gentle_steady, the one direction inside the ack limits);
5. families: union-find over selected texts with 3-gram Jaccard >= 0.35 (same candidate generation as the
   checker), so no cross-family pair reaches the checker's warning threshold;
6. splits by family: style_holdout 8 per anchor (2 per anchor marked teacher_preflight), dev and test 24 pair
   groups each (stratified by category) plus ~5 % of lines stratified by category x anchor x mix, rest train;
7. pilot: 350 train lines = 24 train pair groups + 254 singles stratified by category x anchor.

usage: python -I assemble_v1.py EXPANDED_RAW OUT_DIR --exclude NATURAL_FLOW [--spotcheck SAMPLE VERDICT]...
       [--ne-table NE_ENDINGS_REVIEWED]
"""
import argparse
import collections
import hashlib
import json
import math
import re
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import check_seed as cs  # noqa: E402
import expand_plan as ep  # noqa: E402

SEED = "20261122"
CJK = "㐀-䶿一-鿿"
NONDEFAULT = ep.NONDEFAULT
SHORT = {"study_daily": "daily", "late_night_low": "night", "curious_light": "curious",
         "gentle_steady": "gentle", "tired_flat": "tired"}
REPEAT_OK = 15                     # blueprint 2.6: identical acknowledgement texts at most 15 times
NEAR_DUP = 0.5                     # reject a candidate this close to a selected text (checker E_NEAR_DUP)
FAMILY_JACCARD = 0.35              # blueprint 6: same family at >= 0.35
INDEX_DF_CAP = 200                 # checker: trigrams in more than 200 texts do not generate candidate pairs
MID_LAMBDA = 0.5
# (category, toward) pairs that are design zeros (blueprint 2.3)
MID_FORBIDDEN = {("emotional_steady", "curious_light"), ("banter_curious", "gentle_steady")}
PASS_CAPS = {   # share of the planned unique texts (non-ack for openers/endings)
    1: {"ngram4": 0.0095, "opener": 0.019, "first": 0.145, "ending": 0.075},
    2: {"ngram4": 0.0190, "opener": 0.0195, "first": 0.150, "ending": 0.080},
}
DROP_WARNINGS = ("W_PERSONA", "W_RARE_CHAR", "W_MIX", "W_SPACING", "W_END_PUNCT")
HOLDOUT_CATS = ("code_mix_work", "daily_life", "explain_breath", "emotional_steady", "banter_curious")
DEV_TEST_SHARE = 0.05
PILOT_LINES, PILOT_PAIRS = 350, 24


def h(*parts):
    return hashlib.sha256(("|".join(map(str, (SEED,) + parts))).encode("utf-8")).hexdigest()


def sha_file(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def sha_source(p):
    """Source files: hash with LF line endings so the value matches the git blob whatever core.autocrlf does."""
    return hashlib.sha256(Path(p).read_bytes().replace(b"\r\n", b"\n")).hexdigest()


# Blueprint 5: conventional casing. Only an all-lowercase standalone word is rewritten; a token that is part of a
# file name, path, identifier or number (config.json, docker-compose, ci_test) is left as written.
CASING = {"docker": "Docker", "overleaf": "Overleaf", "github": "GitHub", "pytorch": "PyTorch", "readme": "README",
          "gpu": "GPU", "cpu": "CPU", "oom": "OOM", "ssh": "SSH", "api": "API", "json": "JSON", "pdf": "PDF",
          "ci": "CI", "pr": "PR"}
CASING_RE = re.compile(r"(?<![A-Za-z0-9_/\-.])(" + "|".join(CASING) + r")(?![A-Za-z0-9_/\-]|\.\w)")
CLOSERS = "”’」）)"


def ne_key(text):
    """Lookup key of an unterminated 呢 line in the reviewed table (--ne-table)."""
    return re.sub(r"\s+", " ", text.strip()).rstrip("，、：；,;: ")


def text_key(t):
    """Punctuation- and case-free content; texts too short for 3-grams still compare by it."""
    return re.sub(r"[^\w]", "", t.lower())


def normalise(text, ne_table=None):
    """Spacing, casing and the sentence-final mark. 呢 is a question particle in some lines and assertive in others
    (饭还热着呢), and no rule tells them apart reliably, so an unterminated 呢 line takes the mark the experimenter
    recorded for it in ne_table; without one the function returns None and the line is dropped."""
    t = re.sub(r"\s+", " ", text.strip())
    t = CASING_RE.sub(lambda m: CASING[m.group(1)], t)
    t = re.sub(rf"([{CJK}])([A-Za-z0-9])", r"\1 \2", t)
    t = re.sub(rf"([A-Za-z0-9%])([{CJK}])", r"\1 \2", t)
    t = re.sub(r"吗。$", "吗？", t)     # a 吗 question read with falling intonation otherwise
    if t and t[-1] not in cs.SENT_END + "…." and not t.endswith("……"):
        t = t.rstrip("，、：；,;: ")
        if t.endswith("——") or (t[-1] in CLOSERS and len(t) > 1 and t[-2] in cs.SENT_END + "…"):
            return t                  # left as written; the checker's end-punctuation warning drops it
        if not re.search(rf"[{CJK}]", t):
            t += "."
        elif t.endswith("吗"):
            t += "？"
        elif t.endswith("呢"):
            mark = (ne_table or {}).get(ne_key(text))
            if mark not in ("？", "。"):
                return None
            t += mark
        else:
            t += "。"
    return t


def coords_for(anchor, subcat, toward=None):
    if anchor == cs.MID:
        c = [round(MID_LAMBDA * x, 6) for x in cs.ANCHORS[toward]]
    else:
        c = list(cs.ANCHORS[anchor])
    if subcat in cs.ACK_SUBCATS and anchor != cs.MID:
        c = [max(lo, min(hi, x)) for x, (lo, hi) in zip(c, cs.ACK_LIMITS)]
    return [float(x) for x in c]


def unit_key(kind, category, anchor, anchors, subcat, length, mix):
    return (kind, category, anchor if kind == "single" else tuple(anchors), subcat, length, mix)


def record_problems(text, category, subcat):
    """Per-record checker errors and dropped warnings for a provisional study_daily record."""
    rec = {"id": "probe", "text": text, "anchor": "study_daily", "coords": coords_for("study_daily", subcat),
           "category": category, "fish_control": text, "notes": "probe", "family": "probe"}
    if subcat:
        rec["subcat"] = subcat
    rep = cs.Report()
    old = cs.CONTROL_MODE
    cs.CONTROL_MODE = "none"        # text layer; restored so nothing else in the process inherits it
    try:
        cs.check_record(rec, rep, {})
    finally:
        cs.CONTROL_MODE = old
    codes = [e.split(":", 1)[0] for e in rep.errors]
    codes += [w.split(":", 1)[0] for w in rep.warnings if w.split(":", 1)[0] in DROP_WARNINGS]
    return codes


def jaccard(a, b):
    return len(a & b) / len(a | b) if (a or b) else 0.0


def ngrams4(text):
    out = set()
    for run_ in cs.cjk_runs(text):
        out.update(run_[k:k + 4] for k in range(len(run_) - 3))
    return out


class Selected:
    """Selected unique texts with the incremental indexes the diversity caps need."""

    def __init__(self, planned_unique, planned_non_ack):
        self.texts, self.sets = [], []
        self.pos = {}
        self.index = collections.defaultdict(list)
        self.count = collections.Counter()          # uses per text (acks may repeat)
        self.ack_only = {}                          # repeats allowed only while every use is an ack subcat
        self.keys = collections.Counter()           # text_key of selected texts (short texts have no 3-grams)
        self.ng = collections.Counter()
        self.opener = collections.Counter()
        self.first = collections.Counter()
        self.ending = collections.Counter()
        self.pu, self.pn = planned_unique, planned_non_ack

    def near_dup(self, s):
        shared = collections.Counter(k for g in s for k in self.index.get(g, ()) if len(self.index[g]) <= INDEX_DF_CAP)
        return any(jaccard(s, self.sets[k]) >= NEAR_DUP for k in shared)

    def admits(self, c, caps):
        t = c["text"]
        if t in self.pos:
            return c["ack"] and self.ack_only[t] and self.count[t] < REPEAT_OK
        if self.near_dup(c["tri"]):
            return False
        if not c["ack"] and self.keys[c["key"]]:     # same content, other punctuation (e.g. 好。 / 好？)
            return False
        if any(self.ng[g] + 1 > caps["ngram4"] * self.pu for g in c["ng4"]):
            return False
        if not c["ack"]:
            if self.opener[c["open"]] + 1 > caps["opener"] * self.pn:
                return False
            if self.first[c["first"]] + 1 > caps["first"] * self.pn:
                return False
            if self.ending[c["end"]] + 1 > caps["ending"] * self.pn:
                return False
        return True

    def add(self, c):
        t = c["text"]
        self.count[t] += 1
        self.ack_only[t] = self.ack_only.get(t, True) and c["ack"]
        if t in self.pos:
            return
        k = len(self.texts)
        self.pos[t] = k
        self.texts.append(t)
        self.sets.append(c["tri"])
        self.keys[c["key"]] += 1
        for g in c["tri"]:
            self.index[g].append(k)
        self.ng.update(c["ng4"])
        if not c["ack"]:
            self.opener[c["open"]] += 1
            self.first[c["first"]] += 1
            self.ending[c["end"]] += 1


def load_pool(path, exclude_texts, drop_texts, ne_table=None):
    ex_sets = [cs.trigram_set(t) for t in exclude_texts]
    ex_canon = {cs.canon(t) for t in exclude_texts}
    ex_keys = {text_key(t) for t in exclude_texts}
    ex_index = collections.defaultdict(list)
    for k, s in enumerate(ex_sets):
        for g in s:
            ex_index[g].append(k)
    pool, drops = [], collections.Counter()
    probe_cache = {}
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        r = json.loads(line)
        if r.get("banned_hit") or r.get("has_brackets"):
            drops["expansion_flag"] += 1
            continue
        t = normalise(r["text"], ne_table)
        if t is None:
            drops["ne_unreviewed"] += 1
            continue
        if r["text"] in drop_texts or t in drop_texts:
            drops["spotcheck_defect"] += 1
            continue
        a = cs.analyse_text(t)
        if a["len"] is None:
            drops["length_out_of_range"] += 1
            continue
        pk = (t, r["category"], r["subcat"])
        if pk not in probe_cache:
            probe_cache[pk] = record_problems(t, r["category"], r["subcat"])
        if probe_cache[pk]:
            drops["record:" + probe_cache[pk][0]] += 1
            continue
        tri = cs.trigram_set(t)
        if cs.canon(t) in ex_canon or text_key(t) in ex_keys:
            drops["lock_corpus_overlap"] += 1
            continue
        shared = collections.Counter(k for g in tri for k in ex_index.get(g, ()))
        if any(c / len(tri | ex_sets[k]) >= 0.5 for k, c in shared.items()):
            drops["lock_corpus_overlap"] += 1
            continue
        units = [u for u in a["units"] if u != "<num>"] or a["units"]
        pool.append({
            "text": t, "raw": r["text"], "notes": str(r.get("notes") or "").strip(), "batch_id": r["batch_id"],
            "unit_src": r["unit"], "kind": r["kind"], "category": r["category"], "anchor": r.get("anchor"),
            "anchors": r.get("anchors"), "dropped": r.get("dropped"), "subcat": r.get("subcat"),
            "len": a["len"], "mix": a["mix"], "syl": a["syl"], "ack": r.get("subcat") in cs.ACK_SUBCATS,
            "tri": tri, "key": text_key(t), "ng4": ngrams4(t), "open": "".join(a["units"][:2]),
            "first": a["units"][0] if a["units"] else "",
            "end": "".join(a["units"][-2:]), "latin": a["latin"], "order": h("cand", t, r["batch_id"]),
        })
    return pool, drops


NEAR_BAND_STEPS = ((0, 1), (0, 2), (1, 0), (0, 3), (1, 1))   # (length-band distance, mix-band distance), in order


def near_band_alts(length, mix):
    """Substitute bands for a short unit in NEAR_BAND_STEPS order: same length one mix band away, same length two
    mix bands away, adjacent length with the same mix, same length three mix bands away, then adjacent length one
    mix band away. Length is kept first because the length marginal is the tighter one. Pure English (M4) only
    substitutes pure English."""
    li, mi = ep.LEN.index(length), ep.MIX.index(mix)
    out = []
    for dl, dm in NEAR_BAND_STEPS:
        for j in sorted({li - dl, li + dl}):
            for k in sorted({mi - dm, mi + dm}):
                if not (0 <= j < len(ep.LEN) and 0 <= k < len(ep.MIX)):
                    continue
                L, M = ep.LEN[j], ep.MIX[k]
                if (M == "M4") != (mix == "M4") or (L, M) == (length, mix) or (L, M) in out:
                    continue
                out.append((L, M))
    return out


def select(units, pool):
    by_key = collections.defaultdict(list)
    for c in pool:
        by_key[unit_key(c["kind"], c["category"], c["anchor"], c["anchors"], c["subcat"], c["len"], c["mix"])].append(c)
    for v in by_key.values():
        v.sort(key=lambda c: c["order"])
    planned_unique = sum(u["n"] for u in units)
    planned_non_ack = sum(u["n"] for u in units if u["subcat"] not in cs.ACK_SUBCATS)
    sel = Selected(planned_unique, planned_non_ack)
    keys = [unit_key(u["kind"], u["category"], u.get("anchor"), u.get("anchors"), u["subcat"], u["length"], u["mix"])
            for u in units]
    got = [[] for _ in units]
    # scarcest units first: fewest candidates per required text
    order = sorted(range(len(units)), key=lambda i: (len(by_key[keys[i]]) / max(1, units[i]["n"]), h("unit", i)))
    for p in (1, 2):
        caps = PASS_CAPS[p]
        for i in order:
            need = units[i]["n"] - len(got[i])
            if need <= 0:
                continue
            for c in by_key[keys[i]]:
                if need <= 0:
                    break
                if c.get("_used") or not sel.admits(c, caps):
                    continue
                c["_used"] = True
                sel.add(c)
                got[i].append((c, "exact" if p == 1 else "exact_relaxed"))
                need -= 1
    exact_short = [{"unit": i, "need": units[i]["n"] - len(got[i]), "key": list(keys[i])}
                   for i in range(len(units)) if len(got[i]) < units[i]["n"]]
    # pass 3: substitute bands of the same kind/category/anchor/subcat, in near_band_alts priority order
    caps = PASS_CAPS[2]
    for i in order:
        need = units[i]["n"] - len(got[i])
        if need <= 0:
            continue
        u = units[i]
        cands = [c for L, M in near_band_alts(u["length"], u["mix"])
                 for c in by_key[unit_key(u["kind"], u["category"], u.get("anchor"), u.get("anchors"), u["subcat"], L, M)]]
        for c in cands:
            if need <= 0:
                break
            if c.get("_used") or not sel.admits(c, caps):
                continue
            c["_used"] = True
            sel.add(c)
            got[i].append((c, "near_band"))
            need -= 1
    return got, sel, exact_short


def build_records(units, got):
    recs = []
    toward_count = collections.Counter()
    s_idx = p_idx = 0
    mid_items = []
    for i, u in enumerate(units):
        for c, how in sorted(got[i], key=lambda x: x[0]["order"]):
            base = {"text": c["text"], "category": u["category"], "fish_control": c["text"],
                    "notes": c["notes"] or f"扩写单元 u{i:04d}", "fill": how,
                    "source": {"unit": i, "batch_id": c["batch_id"]}}
            if u["subcat"]:
                base["subcat"] = u["subcat"]
            if u["kind"] == "pair":
                p_idx += 1
                gid = f"P{p_idx:03d}"
                for a in u["anchors"]:
                    recs.append({"id": f"{gid}-{SHORT[a]}", "anchor": a, "coords": coords_for(a, u["subcat"]),
                                 "pair_group": gid, **base})
            else:
                s_idx += 1
                r = {"id": f"S{s_idx:05d}", "anchor": u["anchor"], "pair_group": None, **base}
                if u["anchor"] == cs.MID:
                    mid_items.append(r)
                else:
                    r["coords"] = coords_for(u["anchor"], u["subcat"])
                recs.append(r)
    # mid: toward balanced per category and overall, inside the allowed directions. Acks can only go toward
    # gentle_steady, so acks and non-acks are balanced separately; otherwise the forced ack items would push every
    # non-ack item of the same category away from gentle_steady and confound toward with subcat.
    cat_tw = collections.Counter()
    for r in sorted(mid_items, key=lambda r: h("mid", r["id"])):
        ack = r.get("subcat") in cs.ACK_SUBCATS
        allowed = ["gentle_steady"] if ack else [a for a in NONDEFAULT if (r["category"], a) not in MID_FORBIDDEN]
        # the overall tie-break counts acks too, so other categories lean away from the forced ack direction
        tw = min(allowed, key=lambda a: (cat_tw[(r["category"], ack, a)], toward_count[a], NONDEFAULT.index(a)))
        cat_tw[(r["category"], ack, tw)] += 1
        toward_count[tw] += 1
        r["toward"] = tw
        r["coords"] = coords_for(cs.MID, r.get("subcat"), tw)
    return recs


def families(recs):
    texts = sorted({r["text"] for r in recs}, key=lambda t: h("fam", t))
    sets = [cs.trigram_set(t) for t in texts]
    parent = list(range(len(texts)))

    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    index = collections.defaultdict(list)
    for k, s in enumerate(sets):
        for g in s:
            index[g].append(k)
    cand = set()
    for g, ks in index.items():
        if len(ks) > INDEX_DF_CAP:
            continue
        for x in range(len(ks)):
            for y in range(x + 1, len(ks)):
                cand.add((ks[x], ks[y]))
    # texts with the same content apart from punctuation/case (嗯。/嗯？/嗯……) are one family: their 3-gram sets are
    # empty or equal, and the Jaccard pass alone would leave short ones apart
    first_with_key = {}
    for k, t in enumerate(texts):
        kk = text_key(t)
        if kk in first_with_key:
            cand.add((first_with_key[kk], k))
        else:
            first_with_key[kk] = k
    merges = 0
    for x, y in sorted(cand):
        if jaccard(sets[x], sets[y]) >= FAMILY_JACCARD or text_key(texts[x]) == text_key(texts[y]):
            rx, ry = find(x), find(y)
            if rx != ry:
                parent[ry] = rx
                merges += 1
    root_name = {}
    for k, t in enumerate(texts):
        root_name.setdefault(find(k), f"F{len(root_name) + 1:05d}")
    fam_of = {t: root_name[find(k)] for k, t in enumerate(texts)}
    for r in recs:
        r["family"] = fam_of[r["text"]]
    return merges


def assign_splits(recs):
    by_fam = collections.defaultdict(list)
    for r in recs:
        by_fam[r["family"]].append(r)
    split = {}
    # 1. style holdout: single-record families, non-duplex categories, S/M, M0-M2
    taken = collections.Counter()
    role_n = collections.Counter()
    for a in cs.ANCHORS:
        cands = [f for f, rs in by_fam.items() if len(rs) == 1 and rs[0]["anchor"] == a and rs[0]["category"] in HOLDOUT_CATS
                 and not rs[0].get("pair_group") and cs.analyse_text(rs[0]["text"])["len"] in ("S", "M")
                 and cs.analyse_text(rs[0]["text"])["mix"] in ("M0", "M1", "M2")]
        cands.sort(key=lambda f: h("holdout", f))
        per_cat = collections.Counter()
        picked = []
        while len(picked) < 8 and cands:
            f = min(cands, key=lambda f: (per_cat[by_fam[f][0]["category"]], h("holdout", f)))
            cands.remove(f)
            picked.append(f)
            per_cat[by_fam[f][0]["category"]] += 1
        # teacher preflight: the first two M-length picks (else the first two)
        pre = [f for f in picked if cs.analyse_text(by_fam[f][0]["text"])["len"] == "M"][:2]
        pre += [f for f in picked if f not in pre][: 2 - len(pre)]
        for f in picked:
            split[f] = "style_holdout"
            role = "teacher_preflight" if f in pre else "post_train_eval"
            by_fam[f][0]["holdout_role"] = role
            role_n[role] += 1
            taken[a] += 1
    # 2. dev/test pair groups, stratified by category
    pair_fams = collections.defaultdict(list)
    for f, rs in by_fam.items():
        if f in split:
            continue
        gids = {r["pair_group"] for r in rs if r.get("pair_group")}
        if len(gids) == 1 and all(r.get("pair_group") for r in rs):
            pair_fams[rs[0]["category"]].append(f)
    total_groups = sum(len(v) for v in pair_fams.values())
    quota = dict(zip(pair_fams, ep.lr_split(cs.PROFILES["full"]["dev_test_pair_groups_min"],
                                            [len(pair_fams[c]) for c in pair_fams])))
    for s in ("dev", "test"):
        for c, fs in pair_fams.items():
            free = sorted((f for f in fs if f not in split), key=lambda f: h(s, f))
            for f in free[: quota[c]]:
                split[f] = s
    # 3. dev/test single-line families: systematic 1-in-20 draws over the families sorted by
    #    (category, anchor, mix) stratum, so each stratum gives ~5 % to dev and ~5 % to test
    n_lines = len(recs)
    stratum = lambda r: (r["category"], r["anchor"], cs.analyse_text(r["text"])["mix"])
    step = round(1 / DEV_TEST_SHARE)
    rest = sorted((f for f in by_fam if f not in split and len(by_fam[f]) <= 6
                   and not any(r.get("pair_group") for r in by_fam[f])),
                  key=lambda f: (stratum(by_fam[f][0]), h("devtest", f)))
    for p, f in enumerate(rest):
        if p % step == 0:
            split[f] = "dev"
        elif p % step == step // 2:
            split[f] = "test"
    for f in by_fam:
        split.setdefault(f, "train")
    for f, rs in by_fam.items():
        for r in rs:
            r["split"] = split[f]
    return {"holdout_per_anchor": dict(taken), "holdout_roles": dict(role_n), "pair_groups_total": total_groups,
            "dev_test_pair_quota": quota, "lines": n_lines}


def draw_pilot(recs):
    train = [r for r in recs if r["split"] == "train"]
    groups = collections.defaultdict(list)
    for r in train:
        if r.get("pair_group"):
            groups[r["pair_group"]].append(r)
    by_cat = collections.defaultdict(list)
    for g, rs in groups.items():
        by_cat[rs[0]["category"]].append(g)
    q = dict(zip(by_cat, ep.lr_split(PILOT_PAIRS, [len(v) for v in by_cat.values()])))
    chosen = []
    for c, gs in by_cat.items():
        for g in sorted(gs, key=lambda g: h("pilot-pair", g))[: q[c]]:
            chosen += groups[g]
    singles = [r for r in train if not r.get("pair_group")]
    cells = collections.defaultdict(list)
    for r in singles:
        cells[(r["category"], r["anchor"])].append(r)
    keys = sorted(cells)
    want = PILOT_LINES - len(chosen)
    alloc = ep.lr_split(want, [len(cells[k]) for k in keys])
    for k, n in zip(keys, alloc):
        chosen += sorted(cells[k], key=lambda r: h("pilot", r["id"]))[:n]
    return sorted(chosen, key=lambda r: r["id"])


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("expanded", type=Path)
    ap.add_argument("out", type=Path)
    ap.add_argument("--exclude", type=Path, action="append", default=[])
    ap.add_argument("--spotcheck", nargs=2, type=Path, metavar=("SAMPLE", "VERDICT"), action="append", default=[],
                    help="a spot-check sample and its verdict; clear and mild defects are dropped (repeatable)")
    ap.add_argument("--ne-table", type=Path,
                    help="experimenter-reviewed marks (？ or 。) for unterminated lines ending in 呢; others are dropped")
    args = ap.parse_args(argv)
    ne_table = json.loads(args.ne_table.read_text(encoding="utf-8"))["decisions"] if args.ne_table else {}
    exclude_texts = []
    for p in args.exclude:
        for line in p.read_text(encoding="utf-8").splitlines():
            if line.strip():
                exclude_texts.append(json.loads(line)["text"])
    drop_texts = set()
    for sample_path, verdict_path in args.spotcheck:
        sample = [json.loads(l) for l in sample_path.read_text(encoding="utf-8").splitlines() if l.strip()]
        verdict = json.loads(verdict_path.read_text(encoding="utf-8"))
        bad = verdict["content_defects"]["clear"] + verdict["content_defects"]["mild"]
        drop_texts |= {sample[i]["text"] for i in bad}
        drop_texts |= {x for x in (normalise(sample[i]["text"], ne_table) for i in bad) if x}
    units = ep.units()
    pool, drops = load_pool(args.expanded, exclude_texts, drop_texts, ne_table)
    got, sel, exact_short = select(units, pool)
    recs = build_records(units, got)
    merges = families(recs)
    split_info = assign_splits(recs)
    recs.sort(key=lambda r: r["id"])
    pilot = draw_pilot(recs)

    fill = collections.Counter(how for g in got for _, how in g)
    short = [{"unit": i, "key": [u["kind"], u["category"], u.get("anchor") or u.get("anchors"), u["subcat"], u["length"], u["mix"]],
              "n": u["n"], "got": len(got[i])} for i, u in enumerate(units) if len(got[i]) < u["n"]]
    fam_sizes = collections.Counter(collections.Counter(r["family"] for r in recs).values())
    args.out.mkdir(parents=True, exist_ok=True)
    body = "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in recs)
    (args.out / "corpus-v1.jsonl").write_text(body, encoding="utf-8", newline="\n")
    (args.out / "exact-short.json").write_text(
        json.dumps({"schema": "galatea.voice-distill.exact-short/2", "plan_sha256": ep.plan_sha256(units),
                    "short": exact_short}, ensure_ascii=False) + "\n", encoding="utf-8", newline="\n")
    (args.out / "pilot-350.jsonl").write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in pilot),
                                              encoding="utf-8", newline="\n")
    manifest = {
        "schema": "galatea.voice-distill.corpus-v1/1",
        "layer": "text (route-neutral; fish_control = text; check with check_seed.py --controls none)",
        "seed": SEED,
        "inputs": {"expanded_raw_sha256": sha_file(args.expanded),
                   "exclude_sha256": {p.name: sha_file(p) for p in args.exclude},
                   "spotcheck_sha256": {p.name: sha_file(p) for pair in args.spotcheck for p in pair},
                   "spotcheck_dropped_texts": len(drop_texts),
                   "ne_table_sha256": sha_file(args.ne_table) if args.ne_table else None,
                   "source_sha256_lf": {"assemble_v1.py": sha_source(__file__), "check_seed.py": sha_source(cs.__file__),
                                        "expand_plan.py": sha_source(ep.__file__)}},
        "pool": {"usable_lines": len(pool), "drops": dict(sorted(drops.items()))},
        "selection": {"planned_unique_texts": sum(u["n"] for u in units), "selected_text_uses": sum(len(g) for g in got),
                      "fill": dict(fill), "units_short": len(short), "short_texts": sum(s["n"] - s["got"] for s in short),
                      "short_units": short},
        "records": {"lines": len(recs), "unique_texts": len({r['text'] for r in recs}),
                    "pair_groups": len({r['pair_group'] for r in recs if r.get('pair_group')}),
                    "per_split": dict(collections.Counter(r["split"] for r in recs)),
                    "per_category": dict(collections.Counter(r["category"] for r in recs)),
                    "per_anchor": dict(collections.Counter(r["anchor"] for r in recs)),
                    "mid_toward": dict(collections.Counter(r.get("toward") for r in recs if r["anchor"] == cs.MID))},
        "families": {"count": len({r['family'] for r in recs}), "union_merges": merges,
                     "size_histogram_lines": {str(k): v for k, v in sorted(fam_sizes.items())}},
        "splits": split_info,
        "pilot": {"lines": len(pilot), "pair_groups": len({r['pair_group'] for r in pilot if r.get('pair_group')}),
                  "sha256": hashlib.sha256("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in pilot).encode("utf-8")).hexdigest()},
        "corpus_sha256": hashlib.sha256(body.encode("utf-8")).hexdigest(),
    }
    (args.out / "corpus-v1.manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=1) + "\n",
                                                       encoding="utf-8", newline="\n")
    print(json.dumps({k: manifest[k] for k in ("pool", "records", "families", "corpus_sha256")}, ensure_ascii=False))
    print(json.dumps({k: v for k, v in manifest["selection"].items() if k != "short_units"}, ensure_ascii=False))


if __name__ == "__main__":
    main()
