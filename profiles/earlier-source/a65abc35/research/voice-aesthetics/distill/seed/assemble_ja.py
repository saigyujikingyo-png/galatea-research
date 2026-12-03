"""Japanese corpus v1 assembly (text layer): expansion pool -> records, families, splits, pilot draw, term draft.

Route-neutral like the Chinese corpus: fish_control = text, no tags (JA-PLAN r1: Japanese lines carry no style or event
tags). Steps (JA-PLAN sections 1, 2.3, 5.1):
1. normalise every line: full-width digits and letters folded, ～ -> 〜, ASCII ?! after Japanese or at the end of the
   line (これでOK? -> これでOK？, review 2026-11-27) -> ？！, ... or a
   single … -> ……, spaces next to Japanese characters removed, “” -> 「」; no punctuation is ever added (a Japanese
   line without 。？！ or …… is dropped: only the writer knows whether 〜の is a question);
2. measure: morae (the line's yomi when plausible, else the heuristic), Latin band, register (from the text);
3. drop lines with any check_seed_ja error, the dropped warnings (W_JA_RARE, W_JA_KANA, W_PERSONA_JA), an overlap
   with the exclusion set (lock natural-flow Japanese lines, candidates' Japanese reference; exact or 3-gram Jaccard
   >= 0.5) or a spot-check defect;
4. fill each unit of expand_plan_ja from lines whose MEASURED register, length and Latin band match, scarcest units
   first, under diversity caps below the checker's warning thresholds (pass 2: below the error thresholds); pass 3
   takes adjacent length or Latin bands of the same kind/category/anchor/subcat/register (logged near_band);
5. records (pairs -> 4 records; mid toward balanced, acks only toward gentle_steady), families (3-gram Jaccard >= 0.35),
   splits (style holdout 4 per anchor; dev and test >= 8 pair groups each plus ~5 % of lines; rest train);
6. pilot: 40 train lines stratified as JA-PLAN 5.1 (with at least 10 polite lines, user 2026-11-26) and 12 variants:
   8 number A/B (the line with each number written in its kana reading) and 4 spelling A/B (ロス, コミット, マージ,
   チェックポイント written in Latin letters);
7. ja_terms.draft.json from the readings (for the experimenter's review; QC Q-TERM-ja reads the reviewed file).

usage: python -I assemble_ja.py RAW.jsonl [RAW2.jsonl ...] --out DIR --exclude NATURAL_FLOW --exclude-candidates CANDIDATES
       [--spotcheck SAMPLE VERDICT]...
"""
import argparse
import collections
import hashlib
import json
import re
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parents[1] / "tools"))
import assemble_v1 as av  # noqa: E402
import check_seed as cs  # noqa: E402
import check_seed_ja as cj  # noqa: E402
import expand_plan_ja as epj  # noqa: E402
import expand_run_ja as erj  # noqa: E402
import ja_numnorm  # noqa: E402
import ja_reading as jr  # noqa: E402

SEED = "20261127"
SHORT = av.SHORT
NONDEFAULT = epj.NONDEFAULT
NEAR_DUP = 0.5
PLANNED_UNIQUE = sum(cj.PLAN_PAIRED_GROUPS.values()) + sum(sum(v) for v in cj.PLAN_SINGLES.values())
PASS_CAPS = {1: {"ngram4": 15, "opener": 0.019, "first": 0.145, "ending": 0.095},
             2: {"ngram4": 31, "opener": 0.0295, "first": 0.149, "ending": 0.099}}
HOLDOUT_CATS = ("code_mix_work", "daily_life", "explain_breath", "emotional_steady", "banter_curious")
DEV_TEST_STEP = 20                 # ~5 % of single-line families each to dev and test
PILOT_PLAN = {"code_mix_work": 10, "daily_life": 6, "explain_breath": 5, "emotional_steady": 4, "banter_curious": 4,
              "duplex_short": 5, "read_hard": 6}
PILOT_POLITE_MIN = 10
SPELLING_AB = {"ロス": "loss", "コミット": "commit", "マージ": "merge", "チェックポイント": "checkpoint"}
JA_CH = "ぁ-ゖァ-ヺー々一-鿿。、？！…「」『』（）〜・"


def h(*parts):
    return hashlib.sha256(("|".join(map(str, (SEED,) + parts))).encode("utf-8")).hexdigest()


# Spot check 2026-11-27: "Github" misspelt; polite code lines written as courier small talk (off category)
CASING = {"Github": "GitHub", "github": "GitHub", "Pytorch": "PyTorch", "pytorch": "PyTorch", "Javascript": "JavaScript",
          "Typescript": "TypeScript", "Numpy": "NumPy", "numpy": "NumPy", "Tensorflow": "TensorFlow", "Youtube": "YouTube"}
CASING_RE = re.compile(r"(?<![A-Za-z0-9_/.\-])(" + "|".join(CASING) + r")(?![A-Za-z0-9_])")
DELIVERY_RE = re.compile(r"宅配|お届け|荷物|配達|宅急便|置き配")


def normalise(text):
    t = ja_numnorm.fold_width(str(text).strip())
    t = CASING_RE.sub(lambda m: CASING[m.group(1)], t)
    t = t.replace("～", "〜").replace("“", "「").replace("”", "」")
    t = re.sub(rf"(?<=[{JA_CH}])\s+|\s+(?=[{JA_CH}])", "", t)
    t = re.sub(r"(?<![A-Za-z0-9])\?", "？", t)
    t = re.sub(r"(?<![A-Za-z0-9])!", "！", t)
    t = re.sub(r"[?!]+(?=[？！」』）]*$)", lambda m: m.group(0).replace("?", "？").replace("!", "！"), t)  # これでOK? -> OK？
    t = re.sub(r"\.\.\.+|…+", "……", t)
    return re.sub(r"\s{2,}", " ", t)


def probe_codes(text, readings, subcat, register, morae):
    rep = cs.Report()
    cj.check_text(text, rep, "probe", readings, subcat, register, {"morae": morae, "subcat": subcat})
    codes = [e.split(":", 1)[0] for e in rep.errors]
    codes += [w.split(":", 1)[0] for w in rep.warnings if w.split(":", 1)[0] in cj.DROP_WARNINGS]
    return codes


def load_pool(paths, exclude_texts, drop_texts):
    ex_sets = [cs.trigram_set(t) for t in exclude_texts]
    pool, drops = [], collections.Counter()
    for path in paths:
        for line in Path(path).read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            r = json.loads(line)
            if r.get("banned_hit") or r.get("has_brackets"):
                drops["expansion_flag"] += 1
                continue
            t = normalise(r["text"])
            if r["text"] in drop_texts or t in drop_texts:
                drops["spotcheck_defect"] += 1
                continue
            if r["category"] == "code_mix_work" and DELIVERY_RE.search(t):
                drops["category_drift_delivery"] += 1
                continue
            sub = r.get("subcat")
            m, src = jr.morae(t, r.get("yomi"))
            reg = cj.measured_register(t, sub)
            codes = probe_codes(t, r.get("readings") or {}, sub, reg, m)
            if codes:
                drops["record:" + codes[0]] += 1
                continue
            tri = cs.trigram_set(t)
            if t in exclude_texts or any(len(tri & s) / len(tri | s) >= 0.5 for s in ex_sets if tri | s):
                drops["exclusion_overlap"] += 1
                continue
            a = cj.analyse(t, {"morae": m, "subcat": sub})
            u = a["units"]
            pool.append({"text": t, "raw": r["text"], "notes": str(r.get("notes") or "").strip(), "readings": r.get("readings") or {},
                         "yomi": r.get("yomi"), "batch_id": r["batch_id"], "kind": r["kind"], "category": r["category"],
                         "anchor": r.get("anchor"), "anchors": r.get("anchors"), "dropped": r.get("dropped"), "subcat": sub,
                         "register": reg, "len": a["len"], "latin": a["latin_band"], "morae": m, "morae_source": src,
                         "ack": sub in cs.ACK_SUBCATS, "tri": tri, "key": av.text_key(t), "ng4": cj.ngrams4(t),
                         "open": "".join(u[:2]), "first": u[0] if u else "", "end": "".join(u[-2:]),
                         "order": h("cand", t, r["batch_id"])})
    return pool, drops


class Selected(av.Selected):
    """assemble_v1's diversity bookkeeping with Japanese caps: ngram4 as an absolute count, the rest as shares."""

    def admits(self, c, caps):
        t = c["text"]
        if t in self.pos:
            return c["ack"] and self.ack_only[t] and self.count[t] < cj.ACK_REPEAT_MAX
        if self.near_dup(c["tri"]):
            return False
        if not c["ack"] and self.keys[c["key"]]:
            return False
        if any(self.ng[g] + 1 > caps["ngram4"] for g in c["ng4"]):
            return False
        if not c["ack"]:
            if self.opener[c["open"]] + 1 > caps["opener"] * self.pn:
                return False
            if self.first[c["first"]] + 1 > caps["first"] * self.pn:
                return False
            if self.ending[c["end"]] + 1 > caps["ending"] * self.pn:
                return False
        return True


def ukey(kind, category, anchor, anchors, subcat, register, length, latin):
    return (kind, category, anchor if kind == "single" else tuple(anchors), subcat, register, length, latin)


def near_alts(length, latin):
    li, xi = epj.LEN.index(length), epj.LAT.index(latin)
    out = []
    for dl, dx in ((0, 1), (1, 0), (1, 1), (0, 2), (2, 0)):
        for j in sorted({li - dl, li + dl}):
            for k in sorted({xi - dx, xi + dx}):
                if 0 <= j < len(epj.LEN) and 0 <= k < len(epj.LAT) and (j, k) != (li, xi):
                    if not (epj.LEN[j] == "XS" and epj.LAT[k] in ("J2", "J3")) and (epj.LEN[j], epj.LAT[k]) not in out:
                        out.append((epj.LEN[j], epj.LAT[k]))
    return out


def coverage_ok(c):
    """Code lines without a Latin word must carry a katakana loanword (check_seed_ja E_COVERAGE: <= 10 % of the code
    lines may have neither)."""
    return not (c["category"] == "code_mix_work" and c["latin"] == "J0" and not cj.KATAKANA_WORD.search(c["text"]))


class Coverage:
    """Greedy preference inside a unit (2026-11-27 coverage fix): a Latin word not yet used scores 3, one used fewer
    than 4 times scores 1, a loanword + する verb scores 1, each earlier use of the line's Latin words costs 0.02."""

    def __init__(self):
        self.latin = collections.Counter()

    def score(self, c):
        words = set(jr.latin_words(c["text"]))
        s = sum(3 if self.latin[w] == 0 else (1 if self.latin[w] < 4 else 0) for w in words)
        s -= 0.02 * sum(self.latin[w] for w in words)
        return s + (1 if cj.SURU_RE.search(c["text"]) else 0)

    def add(self, c):
        self.latin.update(set(jr.latin_words(c["text"])))


def take_best(cands, need, admit, cov, on_pick):
    """Pick up to `need` admissible candidates, best coverage score first (ties: the fixed hash order)."""
    picked = []
    while len(picked) < need:
        best = None
        for c in cands:
            if c.get("_used") or not admit(c):
                continue
            key = (-cov.score(c), c["order"])
            if best is None or key < best[0]:
                best = (key, c)
        if best is None:
            break
        best[1]["_used"] = True
        picked.append(best[1])
        cov.add(best[1])
        on_pick(best[1])                    # the diversity state must see each pick before the next one
    return picked


def select(units, pool):
    by_key = collections.defaultdict(list)
    for c in pool:
        by_key[ukey(c["kind"], c["category"], c["anchor"], c["anchors"], c["subcat"], c["register"], c["len"], c["latin"])].append(c)
    for v in by_key.values():
        v.sort(key=lambda c: c["order"])
    planned_non_ack = sum(u["n"] for u in units if u["subcat"] not in cs.ACK_SUBCATS)
    sel = Selected(PLANNED_UNIQUE, planned_non_ack)
    cov = Coverage()
    keys = [ukey(u["kind"], u["category"], u.get("anchor"), u.get("anchors"), u["subcat"], u["register"], u["length"], u["latin"])
            for u in units]
    got = [[] for _ in units]
    order = sorted(range(len(units)), key=lambda i: (len(by_key[keys[i]]) / max(1, units[i]["n"]), h("unit", i)))
    for p in (1, 2):
        for i in order:
            need = units[i]["n"] - len(got[i])
            if need <= 0:
                continue
            for c in take_best(by_key[keys[i]], need, lambda c: coverage_ok(c) and sel.admits(c, PASS_CAPS[p]), cov, sel.add):
                got[i].append((c, "exact" if p == 1 else "exact_relaxed"))
    exact_short = [{"unit": i, "need": units[i]["n"] - len(got[i]), "key": list(keys[i])}
                   for i in range(len(units)) if len(got[i]) < units[i]["n"]]
    for i in order:
        need = units[i]["n"] - len(got[i])
        if need <= 0:
            continue
        u = units[i]
        cands = [c for L, X in near_alts(u["length"], u["latin"])
                 for c in by_key[ukey(u["kind"], u["category"], u.get("anchor"), u.get("anchors"), u["subcat"], u["register"], L, X)]]
        for c in take_best(cands, need, lambda c: coverage_ok(c) and sel.admits(c, PASS_CAPS[2]), cov, sel.add):
            got[i].append((c, "near_band"))
    return got, exact_short


def build_records(units, got):
    recs, mid_items = [], []
    s_idx = p_idx = 0
    for i, u in enumerate(units):
        for c, how in sorted(got[i], key=lambda x: x[0]["order"]):
            base = {"text": c["text"], "lang": "ja", "category": u["category"], "fish_control": c["text"],
                    "register": c["register"], "latin_band": c["latin"], "morae": c["morae"], "morae_source": c["morae_source"],
                    "readings": c["readings"], "yomi": c["yomi"], "notes": c["notes"] or f"扩写单元 j{i:04d}", "fill": how,
                    "source": {"unit": i, "batch_id": c["batch_id"]}}
            if u["subcat"]:
                base["subcat"] = u["subcat"]
            if u["kind"] == "pair":
                p_idx += 1
                gid = f"JP{p_idx:03d}"
                for a in u["anchors"]:
                    recs.append({"id": f"{gid}-{SHORT[a]}", "anchor": a, "coords": av.coords_for(a, u["subcat"]),
                                 "pair_group": gid, **base})
            else:
                s_idx += 1
                r = {"id": f"JS{s_idx:05d}", "anchor": u["anchor"], "pair_group": None, **base}
                if u["anchor"] == cs.MID:
                    mid_items.append(r)
                else:
                    r["coords"] = av.coords_for(u["anchor"], u["subcat"])
                recs.append(r)
    cat_tw, toward_count = collections.Counter(), collections.Counter()
    for r in sorted(mid_items, key=lambda r: h("mid", r["id"])):
        ack = r.get("subcat") in cs.ACK_SUBCATS
        allowed = ["gentle_steady"] if ack else [a for a in NONDEFAULT if (r["category"], a) not in av.MID_FORBIDDEN]
        tw = min(allowed, key=lambda a: (cat_tw[(r["category"], ack, a)], toward_count[a], NONDEFAULT.index(a)))
        cat_tw[(r["category"], ack, tw)] += 1
        toward_count[tw] += 1
        r["toward"] = tw
        r["coords"] = av.coords_for(cs.MID, r.get("subcat"), tw)
    return recs


def assign_splits(recs):
    by_fam = collections.defaultdict(list)
    for r in recs:
        by_fam[r["family"]].append(r)
    split, taken = {}, collections.Counter()
    for a in cs.ANCHORS:
        cands = sorted((f for f, rs in by_fam.items() if len(rs) == 1 and rs[0]["anchor"] == a and rs[0]["category"] in HOLDOUT_CATS
                        and rs[0]["morae"] and cj.length_band(rs[0]["morae"]) in ("S", "M") and rs[0]["latin_band"] in ("J0", "J1")),
                       key=lambda f: h("holdout", f))
        per_cat, picked = collections.Counter(), []
        while len(picked) < cj.HOLDOUT_PER_ANCHOR and cands:
            f = min(cands, key=lambda f: (per_cat[by_fam[f][0]["category"]], h("holdout", f)))
            cands.remove(f)
            picked.append(f)
            per_cat[by_fam[f][0]["category"]] += 1
        for f in picked:
            split[f] = "style_holdout"
            by_fam[f][0]["holdout_role"] = "post_train_eval"
            taken[a] += 1
    pair_fams = collections.defaultdict(list)
    for f, rs in by_fam.items():
        if f in split:
            continue
        gids = {r["pair_group"] for r in rs if r.get("pair_group")}
        if len(gids) == 1 and all(r.get("pair_group") for r in rs):
            pair_fams[rs[0]["category"]].append(f)
    quota = dict(zip(pair_fams, epj.ep.lr_split(cj.PROFILES["full-ja"]["dev_test_pair_groups_min"],
                                               [len(pair_fams[c]) for c in pair_fams])))
    for s in ("dev", "test"):
        for c, fs in pair_fams.items():
            for f in sorted((f for f in fs if f not in split), key=lambda f: h(s, f))[: quota[c]]:
                split[f] = s
    stratum = lambda r: (r["category"], r["anchor"], r["latin_band"])
    rest = sorted((f for f in by_fam if f not in split and len(by_fam[f]) <= 6 and not any(r.get("pair_group") for r in by_fam[f])),
                  key=lambda f: (stratum(by_fam[f][0]), h("devtest", f)))
    for p, f in enumerate(rest):
        if p % DEV_TEST_STEP == 0:
            split[f] = "dev"
        elif p % DEV_TEST_STEP == DEV_TEST_STEP // 2:
            split[f] = "test"
    for f in by_fam:
        split.setdefault(f, "train")
    for f, rs in by_fam.items():
        for r in rs:
            r["split"] = split[f]
    return {"holdout_per_anchor": dict(taken), "dev_test_pair_quota": quota}


NUMBER_TOKEN = re.compile(r"\d+(?:[.,:/]\d+)*(?:[%年月日時分秒本回個杯階歳人点枚件行目台箱]|時間|分間|週間|か月|ヶ月|ポイント|パーセント)*")


def number_tokens(text):
    return [m.group(0) for m in NUMBER_TOKEN.finditer(text)]


def kana_variant(rec):
    """The line with every number written in its reading (JA-PLAN 5.3 pack E), or None. A reading key is used only
    where it starts at a number token's start and ends at a token's end (a counter included), so a bare "1" read
    いっかい can never turn 1回 into いっかい回 (spot check 2026-11-27); a key may span several tokens (12月3日)."""
    t = rec["text"]
    spans = [(m.start(), m.end()) for m in NUMBER_TOKEN.finditer(t)]
    starts, ends = {s for s, _ in spans}, {e for _, e in spans}
    edits = []
    for k in sorted((k for k in rec["readings"] if re.search(r"\d", k)), key=len, reverse=True):
        v = str(rec["readings"][k]).split("／")[0].strip()
        if not (v and jr.yomi_ok(v)):
            continue
        for m in re.finditer(re.escape(k), t):
            s, e = m.start(), m.end()
            if s in starts and e in ends and not any(s < e2 and s2 < e for s2, e2, _ in edits):
                edits.append((s, e, v))
    for s, e, v in sorted(edits, reverse=True):
        t = t[:s] + v + t[e:]
    return t if not re.search(r"\d", t) and t != rec["text"] else None


def spelling_variant(rec):
    for kata, lat in SPELLING_AB.items():
        if cj.has_word(rec["text"], kata):
            return rec["text"].replace(kata, lat), kata, lat
    return None


def draw_pilot(recs):
    singles = [r for r in recs if r["split"] == "train" and not r.get("pair_group")]
    rnd = lambda r: h("pilot", r["id"])
    chosen, used = [], set()

    def take(pred, k, why):
        cands = sorted((r for r in singles if r["id"] not in used and pred(r)), key=rnd)
        for r in cands[:k]:
            used.add(r["id"])
            chosen.append({**r, "pilot_reason": why})
        return len(cands[:k])

    cat = lambda c: (lambda r: r["category"] == c)
    spell = lambda r: r["category"] == "code_mix_work" and spelling_variant(r) is not None
    take(lambda r: spell(r) and r["latin_band"] == "J0", 2, "code J0 spelling A/B")
    take(lambda r: spell(r) and r["latin_band"] == "J1", 2, "code J1 spelling A/B")
    take(lambda r: cat("code_mix_work")(r) and r["latin_band"] == "J0" and kana_variant(r), 1, "code J0 number A/B")
    take(lambda r: cat("code_mix_work")(r) and r["latin_band"] == "J1" and kana_variant(r), 1, "code J1 number A/B")
    take(lambda r: cat("code_mix_work")(r) and r["latin_band"] == "J1", 1, "code J1")
    take(lambda r: cat("code_mix_work")(r) and r["latin_band"] == "J2", 2, "code J2")
    take(lambda r: cat("code_mix_work")(r) and r["latin_band"] == "J3", 1, "code J3")
    take(lambda r: cat("daily_life")(r) and cj.length_band(r["morae"]) == "L", 1, "daily L")
    take(lambda r: cat("explain_breath")(r) and cj.length_band(r["morae"]) == "L", 2, "explain L")
    take(lambda r: cat("banter_curious")(r) and r["anchor"] == "curious_light" and r["text"].endswith("？"), 2, "curious question")
    for sub, k in (("backchannel", 2), ("self_repair", 1), ("reminder", 1), ("think_opener", 1)):
        take(lambda r, s=sub: r.get("subcat") == s, k, f"duplex {sub}")
    rh_need = ["本", "分", "回", "日", "時", "月", "人", "パーセント", ".", "v", "乗"]
    rh = sorted((r for r in singles if r["category"] == "read_hard" and kana_variant(r)), key=rnd)
    picked_rh = []
    for need in rh_need:
        if len(picked_rh) >= PILOT_PLAN["read_hard"]:
            break
        if any(need in ja_numnorm.normalize(r["text"]) for r in picked_rh):
            continue
        for r in rh:
            if r["id"] not in used and need in ja_numnorm.normalize(r["text"]):
                used.add(r["id"])
                picked_rh.append(r)
                break
    for r in rh:
        if len(picked_rh) >= PILOT_PLAN["read_hard"]:
            break
        if r["id"] not in used:
            used.add(r["id"])
            picked_rh.append(r)
    chosen += [{**r, "pilot_reason": "read_hard number A/B"} for r in picked_rh]
    for c, k in PILOT_PLAN.items():
        have = sum(1 for r in chosen if r["category"] == c)
        polite_short = max(0, PILOT_POLITE_MIN - sum(1 for r in chosen if r["register"] == "polite"))
        if k - have > 0 and polite_short:
            have += take(lambda r, c=c: r["category"] == c and r["register"] == "polite", min(k - have, polite_short), f"{c} polite")
        if k - have > 0:
            take(cat(c), k - have, c)
    variants = []
    for r in chosen:
        if "number A/B" in r["pilot_reason"]:
            variants.append({"variant_of": r["id"], "id": f"{r['id']}-numkana", "kind": "number_kana", "text": kana_variant(r)})
        if "spelling A/B" in r["pilot_reason"]:
            t, kata, lat = spelling_variant(r)
            variants.append({"variant_of": r["id"], "id": f"{r['id']}-latin", "kind": "spelling_latin", "text": t,
                             "replaced": {kata: lat}})
    return sorted(chosen, key=lambda r: r["id"]), variants


def terms_draft(recs):
    seen = collections.defaultdict(collections.Counter)
    for r in recs:
        for tok in cj.latin_tokens(r["text"]):
            for k, v in r["readings"].items():
                if k == tok or (tok in k and len(cj.latin_tokens(k)) == 1):
                    for alt in str(v).split("／"):
                        alt = jr.to_katakana(alt.strip())
                        if alt and jr.yomi_ok(alt):
                            seen[tok][alt] += 1
            if tok in cj.TERMS:
                seen[tok][cj.TERMS[tok]] += 0
    terms = {}
    for tok, cnt in sorted(seen.items()):
        if not cnt:
            continue
        primary = cj.TERMS.get(tok) or cnt.most_common(1)[0][0]
        terms[tok] = {"primary": primary, "readings": sorted(set(cnt) | {primary}), "lines": sum(1 for r in recs if tok in cj.latin_tokens(r["text"]))}
    missing = sorted({tok for r in recs for tok in cj.latin_tokens(r["text"])} - set(terms))
    return {"schema": "galatea.voice-distill.ja-terms/1", "status": "DRAFT_NEEDS_EXPERIMENTER_REVIEW",
            "note": "readings are the expansion model's; Latin words keep their English reading (user 2026-11-26), written in katakana for Q-TERM-ja matching",
            "terms": terms, "without_reading": missing}


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("expanded", nargs="+", type=Path)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--exclude", type=Path, action="append", default=[])
    ap.add_argument("--exclude-candidates", type=Path, action="append", default=[])
    ap.add_argument("--spotcheck", nargs=2, type=Path, metavar=("SAMPLE", "VERDICT"), action="append", default=[])
    a = ap.parse_args(argv)
    exclude = cj.exclude_texts_from(a.exclude, a.exclude_candidates)
    drop_texts = set()
    for sp, vp in a.spotcheck:
        sample = [json.loads(l) for l in sp.read_text(encoding="utf-8").splitlines() if l.strip()]
        verdict = json.loads(vp.read_text(encoding="utf-8"))
        bad = verdict["content_defects"]["clear"] + verdict["content_defects"]["mild"]
        drop_texts |= {sample[i]["text"] for i in bad} | {normalise(sample[i]["text"]) for i in bad}
    units = epj.units()
    pool, drops = load_pool(a.expanded, exclude, drop_texts)
    got, exact_short = select(units, pool)
    recs = build_records(units, got)
    merges = av.families(recs)
    for r in recs:
        r["family"] = "J" + r["family"]
    split_info = assign_splits(recs)
    recs.sort(key=lambda r: r["id"])
    pilot, variants = draw_pilot(recs)
    terms = terms_draft(recs)
    fill = collections.Counter(how for g in got for _, how in g)
    short = [{"unit": i, "key": [u["kind"], u["category"], u.get("anchor") or u.get("anchors"), u["subcat"], u["register"],
                                 u["length"], u["latin"]], "n": u["n"], "got": len(got[i])}
             for i, u in enumerate(units) if len(got[i]) < u["n"]]
    fam_sizes = collections.Counter(collections.Counter(r["family"] for r in recs).values())
    a.out.mkdir(parents=True, exist_ok=True)
    body = "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in recs)
    (a.out / "corpus-ja-v1.jsonl").write_text(body, encoding="utf-8", newline="\n")
    (a.out / "exact-short.json").write_text(json.dumps({"schema": "galatea.voice-distill.exact-short-ja/1",
                                                        "plan_sha256": epj.plan_sha256(units), "short": exact_short},
                                                       ensure_ascii=False) + "\n", encoding="utf-8", newline="\n")
    pbody = "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in pilot)
    vbody = "".join(json.dumps(v, ensure_ascii=False) + "\n" for v in variants)
    (a.out / "pilot-ja-40.jsonl").write_text(pbody, encoding="utf-8", newline="\n")
    (a.out / "pilot-ja-variants.jsonl").write_text(vbody, encoding="utf-8", newline="\n")
    (a.out / "ja_terms.draft.json").write_text(json.dumps(terms, ensure_ascii=False, indent=1) + "\n", encoding="utf-8", newline="\n")
    eval_hashes = {r["id"]: hashlib.sha256(ja_numnorm.normalize(r["text"]).encode("utf-8")).hexdigest()
                   for r in recs if r["split"] == "test"}
    (a.out / "corpus-ja-v1.eval-text-sha256.json").write_text(json.dumps(
        {"schema": "galatea.voice-distill.eval-text-sha256/1", "normaliser": "ja_numnorm v0", "split": "test",
         "sha256": eval_hashes}, ensure_ascii=False, indent=1) + "\n", encoding="utf-8", newline="\n")
    manifest = {
        "schema": "galatea.voice-distill.corpus-ja-v1/1",
        "layer": "text (route-neutral; fish_control = text; check with check_seed_ja.py --profile full-ja)",
        "seed": SEED,
        "inputs": {"expanded_raw_sha256": {p.name: av.sha_file(p) for p in a.expanded},
                   "exclude_sha256": {p.name: av.sha_file(p) for p in a.exclude + a.exclude_candidates},
                   "spotcheck_sha256": {p.name: av.sha_file(p) for pair in a.spotcheck for p in pair},
                   "spotcheck_dropped_texts": len(drop_texts),
                   "source_sha256_lf": {n: av.sha_source(HERE / n) for n in ("assemble_ja.py", "check_seed_ja.py",
                                                                            "expand_plan_ja.py", "expand_run_ja.py")}
                   | {n: av.sha_source(HERE.parents[1] / "tools" / n) for n in ("ja_numnorm.py", "ja_reading.py")}},
        "pool": {"usable_lines": len(pool), "drops": dict(sorted(drops.items()))},
        "selection": {"planned_unique_texts": PLANNED_UNIQUE, "selected_text_uses": sum(len(g) for g in got),
                      "fill": dict(fill), "units_short": len(short), "short_texts": sum(s["n"] - s["got"] for s in short),
                      "short_units": short},
        "records": {"lines": len(recs), "unique_texts": len({r["text"] for r in recs}),
                    "pair_groups": len({r["pair_group"] for r in recs if r.get("pair_group")}),
                    "per_split": dict(collections.Counter(r["split"] for r in recs)),
                    "per_category": dict(collections.Counter(r["category"] for r in recs)),
                    "per_register": dict(collections.Counter(r["register"] for r in recs)),
                    "per_latin": dict(collections.Counter(r["latin_band"] for r in recs)),
                    "morae_source": dict(collections.Counter(r["morae_source"] for r in recs))},
        "families": {"count": len({r["family"] for r in recs}), "union_merges": merges,
                     "size_histogram_lines": {str(k): v for k, v in sorted(fam_sizes.items())}},
        "splits": split_info,
        "pilot": {"lines": len(pilot), "variants": len(variants), "polite": sum(r["register"] == "polite" for r in pilot),
                  "sha256": hashlib.sha256(pbody.encode("utf-8")).hexdigest(),
                  "variants_sha256": hashlib.sha256(vbody.encode("utf-8")).hexdigest()},
        "terms": {"draft_terms": len(terms["terms"]), "without_reading": len(terms["without_reading"])},
        "corpus_sha256": hashlib.sha256(body.encode("utf-8")).hexdigest(),
    }
    (a.out / "corpus-ja-v1.manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=1) + "\n",
                                                       encoding="utf-8", newline="\n")
    print(json.dumps({k: manifest[k] for k in ("pool", "records", "families", "pilot", "terms", "corpus_sha256")}, ensure_ascii=False))
    print(json.dumps({k: v for k, v in manifest["selection"].items() if k != "short_units"}, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())
