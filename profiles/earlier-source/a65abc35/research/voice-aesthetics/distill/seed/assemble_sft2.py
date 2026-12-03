"""SFT-2 corpus addendum assembly (text layer): expansion pool -> records, families, splits, eval hashes and reports.

Route-neutral like corpus v1: fish_control = text, no tags. The control layer comes afterwards from apply_control.py
with control-c1.json (study_daily -> d11 master, curious_light -> c1-curious_light). Steps:
1. normalise (assemble_v1.normalise: spacing, casing, sentence marks); a question line must already end with ？ (a
   missing mark is never guessed as 。), a cut-off line keeps its dash;
2. per-record checks: check_seed.check_record with the addendum subcats, then check_seed_sft2.check_add_record with the
   master's prompt trigrams; the warnings assemble_v1 drops are dropped here too;
3. measured buckets: the English shape, the question form, the erhua focus and the filler or misread word come from the
   text itself, the request is only where it was asked;
4. exclusion (Gate): exact, same text_key or n-gram Jaccard >= 0.5 against every --exclude text and the
   --exclude-hashes; copies of the seed examples; strings written into the prompts or the tests; a whole evaluation
   clause inside the line; a one-character edit of a short evaluation text (review r2);
5. selection per unit, scarcest first: never a near duplicate (>= 0.5) of a selected text; pass 1 also caps openers
   within a unit group and CJK 4-grams within a class, pass 2 drops the caps;
6. ids SAS/SAW/SAE, families (similarity >= 0.35 or the same text_key), splits by family: systematic 1-in-20 dev and
   test draws over the families sorted by class x subcat x focus x anchor, the rest train;
7. outputs: the corpus, its manifest, the eval-text hashes (test, sha256 of check_seed.canon), exclusions.jsonl (every
   exclusion text with its source, for check_seed_sft2 --exclude), the dedup and leak report, exact-short.json.

With --update PREV (a revision of a released version) steps 5-6 are replaced by update(): the lines of PREV that still
pass every rule keep their ids, families and splits, the rest are replaced unit by unit and split by split with new
families, so the counts per unit and split do not move; update-report.json lists the dropped, added and re-marked lines.
A revision refuses to write over an existing version.

usage: python -I assemble_sft2.py RAW.jsonl [RAW2 ...] --out DIR --exclude SRC [--exclude SRC ...]
       [--exclude-hashes HASHES ...] [--lock voice_profile.lock] [--drop-texts DROPS.json]
       [--update PREV.jsonl [--drop-ids IDS.json]]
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
import assemble_v1 as av  # noqa: E402
import check_seed as cs  # noqa: E402
import check_seed_sft2 as cks  # noqa: E402
import expand_sft2 as es  # noqa: E402

SEED = "20261127-sft2"
NAME = "corpus-sft2-add-v1"
NEAR_DUP, FAMILY_SIM = 0.5, 0.35
DEV_TEST_STEP = 20
OPENER_CAP = (0.15, 2)          # share of the unit group's plan, minimum
NGRAM4_CAP = (0.04, 3)          # share of the class's plan, minimum
FREE_OPENER = ("filler", "think_opener", "backchannel", "startle", "stop")   # the opener is the point of these
CJK = cks.CJK


def h(*parts):
    return hashlib.sha256(("|".join(map(str, (SEED,) + parts))).encode("utf-8")).hexdigest()


def pre_normalise(text):
    """Whitespace, doubled marks, and in Chinese lines a final ASCII ? or ! as the full-width mark."""
    t = re.sub(r"\s+", " ", str(text).strip())
    t = re.sub(r"？{2,}", "？", re.sub(r"！{2,}", "！", t))
    if re.search(f"[{CJK}]", t):
        t = t.replace("...", "……")
        if t.endswith("?"):
            t = t[:-1] + "？"
        elif t.endswith("!"):
            t = t[:-1] + "！"
    return t


def startle_mark(text, subcat):
    """A startle whose last clause asks (怎么, 谁, 什么时候, 能不能 ...) ends with ？, not 。 (review r2)."""
    if subcat == "startle" and text.endswith("。") and cks.asks(text):
        return text[:-1] + "？"
    return text


def normalise(text, subcat):
    """The line as it enters the corpus, or (None, reason)."""
    t = pre_normalise(text)
    if not t:
        return None, "empty"
    if subcat == "question" and not t.endswith("？"):
        return None, "question_unmarked"
    t = av.normalise(t)
    if t is None:
        return None, "ne_unmarked"
    return startle_mark(t, subcat), None


MISSING = "<missing>"


def measured_focus(raw, text):
    """Bucket from the text: English shape, question form, erhua focus, else the requested filler or misread word if
    present, else another planned one that is present (plan order). MISSING drops the line; subcats without a focus
    keep None."""
    cls, sub, want = raw["class"], raw["subcat"], raw["focus"]
    if cls == "en_multi":
        return cks.en_shape(text) or MISSING
    if sub == "question":
        f = cks.question_form(text)
        return f if f in ("intonation", "tag") else MISSING
    if sub == "erhua":
        er = cks.erhua_words(text)
        return MISSING if not er else ("没事儿" if "没事儿" in text else "儿化")
    if sub == "filler":
        forms = cks.FILLER_FORMS
    elif cls == "misread":
        forms = cks.MISREAD_FORMS
    else:
        return want
    if forms[want].search(text):
        return want
    return next((f for f in forms if forms[f].search(text)), MISSING)


def record(raw, text, focus, notes=""):
    sub = raw["subcat"]
    r = {"id": "probe", "anchor": raw["anchor"], "coords": av.coords_for(raw["anchor"], sub), "pair_group": None,
         "text": text, "category": cks.CLASS_CATEGORY[raw["class"]]}
    if sub:
        r["subcat"] = sub
    r.update({"fish_control": text, "notes": notes or "probe", "sft2_class": raw["class"], "focus": focus, "family": "probe"})
    return r


def problems(rec, master_grams):
    """Error codes and dropped warning codes of one provisional record (text layer)."""
    rep = cs.Report()
    old = cs.CONTROL_MODE
    cs.CONTROL_MODE = "none"
    try:
        cs.check_record(rec, rep, {}, extra_subcats=cks.NEW_SUBCATS, extra_end=(cks.DASH_END,))
        cks.check_add_record(rec, rep, {}, master_grams)
    finally:
        cs.CONTROL_MODE = old
    codes = [e.split(":", 1)[0] for e in rep.errors]
    return codes + [w.split(":", 1)[0] for w in rep.warnings if w.split(":", 1)[0] in av.DROP_WARNINGS]


def ngrams4_outside_focus(text):
    """CJK 4-grams of the text that do not overlap a focus word (倒也是哦 is in every line of its unit by design)."""
    return {g for g in av.ngrams4(text) if not any(g in f or f in g for f in cks.FOCUS_WORDS)}


class Gate:
    """Every reason a line may not enter the corpus, for pool candidates and for the lines of a previous version."""

    def __init__(self, sources, hashes, seed_texts, master_grams, drop_texts=()):
        self.ex = cks.SimIndex()
        for t, label in sources:
            self.ex.add(t, label)
        self.hashes, self.master_grams, self.drop_texts = hashes, master_grams, set(drop_texts)
        self.seed = cks.SimIndex()
        for t in seed_texts:
            self.seed.add(t)
        self.hard = cks.hardcoded_index()
        self.eval = cks.EvalTexts(sources)

    def reason(self, rec, raw_text=None):
        """None if the record may enter, else why not: the review list, a checker rule (record:CODE), an exclusion
        source (exclusion:FILE), an eval hash, a seed copy, a string written into the prompts or the tests, a whole
        evaluation clause, or a one-character edit of a short evaluation text."""
        t = rec["text"]
        if t in self.drop_texts or (raw_text is not None and raw_text in self.drop_texts):
            return "review_defect"
        codes = problems(rec, self.master_grams)
        if codes:
            return "record:" + codes[0]
        hit = self.ex.matches(t, NEAR_DUP)
        if hit:
            return "exclusion:" + self.ex.labels[hit[0][0]].split(":")[0]
        canon, norm = cks.text_hashes(rec)
        if canon in self.hashes["canon"] or norm in self.hashes["textnorm"]:
            return "eval_hash"
        if self.seed.matches(t, NEAR_DUP):
            return "seed_copy"
        if cks.hardcoded_hits(self.hard, t):
            return "hardcoded_text"
        if self.eval.contained(t):
            return "eval_clause"
        if self.eval.edited(t):
            return "eval_short_edit"
        return None


def load_pool(paths, gate):
    pool, drops, seen = [], collections.Counter(), set()
    for p in paths:
        for line in Path(p).read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            raw = json.loads(line)
            if raw["got"].get("flags"):
                drops["expansion_flag:" + raw["got"]["flags"][0]] += 1
                continue
            t, why = normalise(raw["text"], raw["subcat"])
            if t is None:
                drops[why] += 1
                continue
            focus = measured_focus(raw, t)
            if focus == MISSING:
                drops["focus_missing"] += 1
                continue
            rec = record(raw, t, focus, str(raw.get("notes") or "").strip())
            if t in seen:
                drops["duplicate_in_pool"] += 1
                continue
            seen.add(t)
            why = gate.reason(rec, raw["text"])
            if why:
                drops[why] += 1
                continue
            a = cs.analyse_text(t)
            pool.append({"rec": rec, "raw": raw, "key": cks.unit_key(raw["class"], raw["subcat"], focus, raw["anchor"]),
                         "group": (raw["class"], raw["subcat"], focus), "open": "".join(a["units"][:2]),
                         "ng4": ngrams4_outside_focus(t), "order": h("cand", t, raw["batch_id"])})
    return pool, drops


def select(units, pool):
    by_key = collections.defaultdict(list)
    for c in pool:
        by_key[c["key"]].append(c)
    for v in by_key.values():
        v.sort(key=lambda c: c["order"])
    keys = [cks.unit_key(u["class"], u["subcat"], u["focus"], u["anchor"]) for u in units]
    group_plan = collections.Counter()
    class_plan = collections.Counter()
    for u in units:
        group_plan[(u["class"], u["subcat"], u["focus"])] += u["n"]
        class_plan[u["class"]] += u["n"]
    sel = cks.SimIndex()
    opener, ng4 = collections.Counter(), collections.Counter()
    got = [[] for _ in units]
    order = sorted(range(len(units)), key=lambda i: (len(by_key[keys[i]]) / max(1, units[i]["n"]), h("unit", i)))
    for p in (1, 2):
        for i in order:
            need = units[i]["n"] - len(got[i])
            for c in by_key[keys[i]]:
                if need <= 0:
                    break
                if c.get("_used") or sel.matches(c["rec"]["text"], NEAR_DUP):
                    continue
                g, cls = c["group"], c["raw"]["class"]
                if p == 1:
                    if g[1] not in FREE_OPENER and opener[(g, c["open"])] + 1 > max(OPENER_CAP[1], math.ceil(OPENER_CAP[0] * group_plan[g])):
                        continue
                    cap = max(NGRAM4_CAP[1], math.ceil(NGRAM4_CAP[0] * class_plan[cls]))
                    if any(ng4[(cls, x)] + 1 > cap for x in c["ng4"]):
                        continue
                c["_used"] = True
                sel.add(c["rec"]["text"])
                opener[(g, c["open"])] += 1
                ng4.update((cls, x) for x in c["ng4"])
                got[i].append((c, "exact" if p == 1 else "relaxed"))
                need -= 1
    short = [{"unit": i, "need": units[i]["n"] - len(got[i]), "key": list(keys[i])}
             for i in range(len(units)) if len(got[i]) < units[i]["n"]]
    return got, short


SPLIT_FILL_ORDER = ("test", "dev", "train")      # scarce candidates go to the evaluation splits first


def update(units, prev, pool, gate, drop_ids):
    """Revision of a released version. Every previous line that still passes the gate keeps its id, family and split
    (a startle question gets its ？ through startle_mark); a dropped line is replaced in the same unit and the same
    split by a new candidate that starts a new family: its similarity to every line kept or added stays below the
    family threshold, so no family crosses a split. New ids and family names continue after the highest ones in use.
    Returns (records, dropped [(rec, reason)], added [rec], changed [id], short [{unit, need, key, split}])."""
    keys = [cks.unit_key(u["class"], u["subcat"], u["focus"], u["anchor"]) for u in units]
    kept, dropped, changed = [], [], []
    for r in prev:
        t = startle_mark(r["text"], r.get("subcat"))
        rr = dict(r, text=t, fish_control=t)
        why = ("review: " + drop_ids[r["id"]]) if r["id"] in drop_ids else gate.reason(rr)
        if why:
            dropped.append((r, why))
            continue
        if t != r["text"]:
            changed.append(r["id"])
        kept.append(rr)
    need = collections.Counter((r["source"]["unit"], r["split"]) for r, _ in dropped)
    sel = cks.SimIndex()
    for r in kept:
        sel.add(r["text"])
    group_plan, class_plan = collections.Counter(), collections.Counter()
    for u in units:
        group_plan[(u["class"], u["subcat"], u["focus"])] += u["n"]
        class_plan[u["class"]] += u["n"]
    opener, ng4 = collections.Counter(), collections.Counter()
    for r in kept:
        g = (r["sft2_class"], r.get("subcat"), r["focus"])
        opener[(g, "".join(cs.analyse_text(r["text"])["units"][:2]))] += 1
        ng4.update((r["sft2_class"], x) for x in ngrams4_outside_focus(r["text"]))
    by_key = collections.defaultdict(list)
    have = {r["text"] for r in kept}
    gone = {cks.text_key(r["text"]) for r, _ in dropped}     # a dropped line never comes back as its own replacement
    for c in pool:
        if c["rec"]["text"] not in have and cks.text_key(c["rec"]["text"]) not in gone:
            by_key[c["key"]].append(c)
    for v in by_key.values():
        v.sort(key=lambda c: c["order"])
    ids = collections.Counter()
    for r in prev:                                   # retired ids are never reused
        cls = next(k for k, p in cks.CLASS_PREFIX.items() if r["id"].startswith(p))
        ids[cls] = max(ids[cls], int(r["id"][len(cks.CLASS_PREFIX[cls]):]))
    fam_no = max(int(r["family"][3:]) for r in prev)
    added = []
    todo = sorted({i for i, _ in need},
                  key=lambda i: (len(by_key[keys[i]]) / max(1, sum(need[(i, s)] for s in SPLIT_FILL_ORDER)), h("unit", i)))
    for p in (1, 2):
        for i in todo:
            for split in SPLIT_FILL_ORDER:
                for c in by_key[keys[i]]:
                    if need[(i, split)] <= 0:
                        break
                    if c.get("_used") or sel.matches(c["rec"]["text"], FAMILY_SIM):
                        continue
                    g, cls = c["group"], c["raw"]["class"]
                    if p == 1:
                        if g[1] not in FREE_OPENER and opener[(g, c["open"])] + 1 > max(OPENER_CAP[1], math.ceil(OPENER_CAP[0] * group_plan[g])):
                            continue
                        cap = max(NGRAM4_CAP[1], math.ceil(NGRAM4_CAP[0] * class_plan[cls]))
                        if any(ng4[(cls, x)] + 1 > cap for x in c["ng4"]):
                            continue
                    c["_used"] = True
                    sel.add(c["rec"]["text"])
                    opener[(g, c["open"])] += 1
                    ng4.update((cls, x) for x in c["ng4"])
                    ids[cls] += 1
                    fam_no += 1
                    r = dict(c["rec"])
                    r["id"] = f"{cks.CLASS_PREFIX[cls]}{ids[cls]:04d}"
                    if r["notes"] == "probe":
                        r["notes"] = f"补充批单元 x{i:03d}"
                    r.update({"fill": "update-exact" if p == 1 else "update-relaxed",
                              "source": {"unit": i, "batch_id": c["raw"]["batch_id"]},
                              "family": f"SAF{fam_no:04d}", "split": split})
                    added.append(r)
                    need[(i, split)] -= 1
    short = [{"unit": i, "need": n, "key": list(keys[i]), "split": s} for (i, s), n in sorted(need.items()) if n > 0]
    return kept + added, dropped, added, changed, short


def build_records(units, got):
    recs, counter = [], collections.Counter()
    for i, u in enumerate(units):
        for c, how in sorted(got[i], key=lambda x: x[0]["order"]):
            counter[u["class"]] += 1
            r = dict(c["rec"])
            r["id"] = f"{cks.CLASS_PREFIX[u['class']]}{counter[u['class']]:04d}"
            if r["notes"] == "probe":
                r["notes"] = f"补充批单元 x{i:03d}"
            r["fill"] = how
            r["source"] = {"unit": i, "batch_id": c["raw"]["batch_id"]}
            recs.append(r)
    return recs


def families(recs):
    """Union-find over the texts: similarity >= FAMILY_SIM (adaptive n-grams) or the same text_key."""
    texts = sorted({r["text"] for r in recs}, key=lambda t: h("fam", t))
    parent = list(range(len(texts)))

    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    idx = cks.SimIndex()
    merges = 0
    for k, t in enumerate(texts):
        for j, _, _ in idx.matches(t, FAMILY_SIM):
            rx, ry = find(j), find(k)
            if rx != ry:
                parent[ry] = rx
                merges += 1
        idx.add(t)
    names = {}
    for k in range(len(texts)):
        names.setdefault(find(k), f"SAF{len(names) + 1:04d}")
    fam = {t: names[find(k)] for k, t in enumerate(texts)}
    for r in recs:
        r["family"] = fam[r["text"]]
    return merges


def assign_splits(recs):
    by_fam = collections.defaultdict(list)
    for r in recs:
        by_fam[r["family"]].append(r)
    stratum = lambda f: (by_fam[f][0]["sft2_class"], str(by_fam[f][0].get("subcat")), str(by_fam[f][0]["focus"]),
                         by_fam[f][0]["anchor"])
    fams = sorted(by_fam, key=lambda f: (stratum(f), h("devtest", f)))
    split = {}
    for p, f in enumerate(fams):
        split[f] = "dev" if p % DEV_TEST_STEP == 0 else ("test" if p % DEV_TEST_STEP == DEV_TEST_STEP // 2 else "train")
    for f, rs in by_fam.items():
        for r in rs:
            r["split"] = split[f]


def eval_hashes(recs, body_sha):
    return {"schema": "galatea.voice-distill.eval-text-hashes/1", "corpus": f"{NAME}.jsonl", "corpus_sha256": body_sha,
            "hash": "sha256 of check_seed.canon(text), UTF-8; the texts themselves stay in the private data directory",
            "note": "unsalted: short texts can be recovered by dictionary search. This commits to the split; it is not a "
                    "sealed set.",
            "test": sorted({hashlib.sha256(cs.canon(r["text"]).encode("utf-8")).hexdigest() for r in recs if r["split"] == "test"})}


def leak_report(recs, ex_index, sources_meta, hashes, master_text, master_grams, drops_by_source, pool_drops):
    """Final overlap of the corpus with every exclusion source, the eval hashes and the master's prompt text."""
    per_src = {name: {"texts": n, "pool_drops": drops_by_source.get(name, 0), "final_hits": 0, "max_similarity": 0.0,
                      "lines_0.35_to_0.5": 0} for name, n in sources_meta.items()}
    closest = []
    for r in recs:
        best = {}
        for i, how, s in ex_index.matches(r["text"], 0.0001):
            name = ex_index.labels[i].split(":")[0]
            if s > best.get(name, (0.0, None))[0]:
                best[name] = (s, i)
        for name, (s, i) in best.items():
            d = per_src[name]
            d["max_similarity"] = round(max(d["max_similarity"], s), 3)
            d["final_hits"] += s >= NEAR_DUP
            d["lines_0.35_to_0.5"] += FAMILY_SIM <= s < NEAR_DUP
            closest.append((s, r["id"], r["text"], ex_index.labels[i], ex_index.texts[i]))
    closest.sort(key=lambda x: -x[0])
    h_hits = sum(1 for r in recs if any(x in hashes[k] for k, x in zip(("canon", "textnorm"), cks.text_hashes(r))))
    m_hits = sum(1 for r in recs if cks.master_hits(r["text"], master_grams))
    idx = cks.SimIndex()
    worst, cross = 0.0, 0
    fam = []
    for r in recs:
        for j, _, s in idx.matches(r["text"], FAMILY_SIM):
            if fam[j] != r["family"]:
                worst = max(worst, s)
                cross += 1
        idx.add(r["text"])
        fam.append(r["family"])
    return {"schema": "galatea.voice-distill.sft2-add-leak-report/1",
            "rule": "exact (check_seed.canon), same text_key, or character n-gram Jaccard >= 0.5 (n = 3, or 2 when one "
                    "side has two characters); 0.35-0.5 is allowed and counted",
            "sources": per_src,
            "eval_hashes": {"canon": len(hashes["canon"]), "textnorm": len(hashes["textnorm"]), "final_hits": h_hits},
            "master_prompt": {"text_sha256": hashlib.sha256(master_text.encode("utf-8")).hexdigest() if master_text else None,
                              "trigrams": len(master_grams or ()), "pool_drops": pool_drops.get("record:E_MASTER_LEAK", 0),
                              "final_hits": m_hits},
            "within_corpus": {"duplicate_texts": len(recs) - len({r["text"] for r in recs}),
                              "cross_family_pairs_ge_0.35": cross,
                              "cross_family_max_similarity_of_those": round(worst, 3) if cross else None},
            "closest_to_exclusions": [{"similarity": round(s, 3), "id": i, "text": t, "source": l, "excluded_text": e}
                                      for s, i, t, l, e in closest[:15]]}


def unit_split_counts(recs):
    return dict(sorted(collections.Counter(f"{r['source']['unit']:02d}/{r['split']}" for r in recs).items()))


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("expanded", nargs="+", type=Path)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--exclude", type=Path, action="append", default=[], help="see check_seed_sft2.load_exclusion_texts")
    ap.add_argument("--exclude-hashes", type=Path, action="append", default=[])
    ap.add_argument("--lock", type=Path, default=cks.VA / "voice_profile.lock")
    ap.add_argument("--seed-file", type=Path, default=es.SEED_FILE)
    ap.add_argument("--drop-texts", type=Path, help="JSON list of texts the review found defective")
    ap.add_argument("--update", type=Path, help="previous corpus version: keep its passing lines, replace the rest in "
                                                "the same unit and split (see update)")
    ap.add_argument("--drop-ids", type=Path, help="with --update: JSON {id: reason} of previous lines the review drops")
    a = ap.parse_args(argv)
    if a.drop_ids and not a.update:
        raise SystemExit("--drop-ids needs --update")
    sources = [x for p in a.exclude for x in cks.load_exclusion_texts(p)]
    master_text, master_grams = cks.master_grams_from_lock(a.lock)
    sources.append((master_text, f"{a.lock.name}:master"))
    hashes = {"canon": set(), "textnorm": set()}
    for p in a.exclude_hashes:
        x = cks.load_eval_hashes(p)
        hashes["canon"] |= x["canon"]
        hashes["textnorm"] |= x["textnorm"]
    seed_texts = [json.loads(l)["text"] for l in a.seed_file.read_text(encoding="utf-8").splitlines() if l.strip()]
    drop_texts = set(json.loads(a.drop_texts.read_text(encoding="utf-8"))) if a.drop_texts else set()
    gate = Gate(sources, hashes, seed_texts, master_grams, drop_texts)
    units = cks.plan_units()
    pool, drops = load_pool(a.expanded, gate)
    names = [f"{NAME}.jsonl", f"{NAME}.eval-text-sha256.json", "exclusions.jsonl", "exact-short.json",
             "dedup-leak-report.json", f"{NAME}.manifest.json", "update-report.json"]
    revision, fill, merges = None, None, None
    if a.update:
        existing = [n for n in names if (a.out / n).exists()]
        if existing:
            raise SystemExit(f"{a.out}: {existing} exist; a revision never overwrites a version (rename it first)")
        prev_bytes = a.update.read_bytes()
        prev = [json.loads(l) for l in prev_bytes.decode("utf-8").splitlines() if l.strip()]
        drop_ids = json.loads(a.drop_ids.read_text(encoding="utf-8")) if a.drop_ids else {}
        unknown = sorted(set(drop_ids) - {r["id"] for r in prev})
        if unknown:
            raise SystemExit(f"--drop-ids names ids the previous version lacks: {unknown[:5]}")
        recs, dropped, added, changed, short = update(units, prev, pool, gate, drop_ids)
        fill = collections.Counter(r["fill"] for r in added)
        revision = {"previous": {"file": a.update.name, "sha256": hashlib.sha256(prev_bytes).hexdigest(), "lines": len(prev)},
                    "drop_ids_sha256": av.sha_file(a.drop_ids) if a.drop_ids else None,
                    "dropped": [{"id": r["id"], "split": r["split"], "unit": r["source"]["unit"], "reason": why}
                                for r, why in dropped],
                    "added": [{"id": r["id"], "split": r["split"], "unit": r["source"]["unit"], "family": r["family"]}
                              for r in added],
                    "text_changed": changed,
                    "unit_split_counts_kept": unit_split_counts(prev) == unit_split_counts(recs)}
    else:
        got, short = select(units, pool)
        recs = build_records(units, got)
        merges = families(recs)
        assign_splits(recs)
        fill = collections.Counter(how for g in got for _, how in g)
    recs.sort(key=lambda r: r["id"])
    a.out.mkdir(parents=True, exist_ok=True)
    body = "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in recs)
    body_sha = hashlib.sha256(body.encode("utf-8")).hexdigest()
    (a.out / f"{NAME}.jsonl").write_text(body, encoding="utf-8", newline="\n")
    (a.out / f"{NAME}.eval-text-sha256.json").write_text(json.dumps(eval_hashes(recs, body_sha), ensure_ascii=False, indent=1) + "\n",
                                                         encoding="utf-8", newline="\n")
    (a.out / "exclusions.jsonl").write_text("".join(json.dumps({"text": t, "source": l}, ensure_ascii=False) + "\n"
                                                    for t, l in sources), encoding="utf-8", newline="\n")
    runner_short = collections.Counter()
    for s in short:
        runner_short[s["unit"]] += s["need"]
    keys = [cks.unit_key(u["class"], u["subcat"], u["focus"], u["anchor"]) for u in units]
    (a.out / "exact-short.json").write_text(json.dumps({"schema": "galatea.voice-distill.exact-short/2",
                                                        "plan_sha256": es.plan_sha256(units),
                                                        "short": [{"unit": i, "need": n, "key": list(keys[i])}
                                                                  for i, n in sorted(runner_short.items())],
                                                        "by_split": short},
                                                       ensure_ascii=False) + "\n", encoding="utf-8", newline="\n")
    by_source = collections.Counter({k.split(":", 1)[1]: v for k, v in drops.items() if k.startswith("exclusion:")})
    meta = collections.Counter(l.split(":")[0] for _, l in sources)
    report = leak_report(recs, gate.ex, dict(meta), hashes, master_text, master_grams, by_source, drops)
    (a.out / "dedup-leak-report.json").write_text(json.dumps(report, ensure_ascii=False, indent=1) + "\n", encoding="utf-8",
                                                  newline="\n")
    count = lambda f: dict(sorted(collections.Counter(f(r) for r in recs).items()))
    manifest = {
        "schema": "galatea.voice-distill.corpus-sft2-add/1",
        "layer": "text (route-neutral; fish_control = text; check with check_seed_sft2.py --profile add --controls none)",
        "seed": SEED,
        "inputs": {"expanded_raw_sha256": {p.name: av.sha_file(p) for p in a.expanded},
                   "exclude_sha256": {p.name: av.sha_file(p) for p in a.exclude},
                   "exclude_hashes_sha256": {p.name: av.sha_file(p) for p in a.exclude_hashes},
                   "lock_sha256": av.sha_file(a.lock), "seed_file_sha256_lf": av.sha_source(a.seed_file),
                   "drop_texts_sha256": av.sha_file(a.drop_texts) if a.drop_texts else None, "dropped_texts": len(drop_texts),
                   "source_sha256_lf": {n: av.sha_source(HERE / n) for n in
                                        ("assemble_sft2.py", "check_seed_sft2.py", "expand_sft2.py", "check_seed.py",
                                         "assemble_v1.py")}},
        "pool": {"usable_lines": len(pool), "drops": dict(sorted(drops.items())), "exclusion_drops_by_source": dict(by_source)},
        "selection": {"planned": sum(u["n"] for u in units), "selected": len(recs), "fill": dict(fill),
                      "units_short": len(short), "short_lines": sum(s["need"] for s in short), "short_units": short},
        "records": {"lines": len(recs), "unique_texts": len({r["text"] for r in recs}),
                    "per_class": count(lambda r: r["sft2_class"]),
                    "per_class_style": count(lambda r: f"{r['sft2_class']}/{r['anchor']}"),
                    "per_class_split": count(lambda r: f"{r['sft2_class']}/{r['split']}"),
                    "per_style_split": count(lambda r: f"{r['anchor']}/{r['split']}"),
                    "per_split": count(lambda r: r["split"]),
                    "per_unit": count(lambda r: f"{r['sft2_class']}/{r.get('subcat') or '-'}/{r['focus']}/{r['anchor']}"),
                    "per_unit_split": unit_split_counts(recs)},
        "families": {"count": len({r["family"] for r in recs}), "union_merges": merges},
        "corpus_sha256": body_sha,
    }
    if revision is not None:
        manifest["revision"] = {k: v for k, v in revision.items() if k not in ("dropped", "added")}
        manifest["revision"].update({"dropped": len(revision["dropped"]), "added": len(revision["added"])})
        (a.out / "update-report.json").write_text(json.dumps(revision, ensure_ascii=False, indent=1) + "\n", encoding="utf-8",
                                                  newline="\n")
    (a.out / f"{NAME}.manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=1) + "\n", encoding="utf-8",
                                                 newline="\n")
    print(json.dumps({k: manifest[k] for k in ("pool", "families", "corpus_sha256")}, ensure_ascii=False))
    print(json.dumps({k: v for k, v in manifest["selection"].items() if k != "short_units"}, ensure_ascii=False))
    print(json.dumps(manifest["records"]["per_class_split"], ensure_ascii=False))
    if revision is not None:
        print(json.dumps(manifest["revision"], ensure_ascii=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())
