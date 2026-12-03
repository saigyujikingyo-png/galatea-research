"""Strong-emotion corpus v1 assembly (text layer): expansion pool -> records, ladders, neutral controls, splits.

Text layer only: fish_control = text; the Fish tag arm of each cell is frozen after the emotion pilot (EMOTION-PLAN
3.4) and applied as a control layer later. Steps:
1. normalise (Chinese/English spacing, a missing sentence mark added: 吗 -> ？, else 。 or .; lines ending in 呢 without
   a mark are dropped, as in the Chinese batch); recompute the event offset from the model's `event_after`;
2. build each candidate as a check_seed_emo record and drop it on any error; drop overlaps with the lock corpus
   (exact or 3-gram Jaccard >= 0.5) and exact copies of the seed set (the seed texts are the E1 preflight texts);
3. fill each unit of expand_emo.units() from candidates whose measured language matches, under diversity caps
   (two-unit opener <= 2 % of the texts, CJK 4-gram <= 13 texts, no near duplicate >= 0.5 of a selected text);
4. records: a cell or laugh line -> one row; a ladder text -> levels 1, 2, 3 plus its none control (ladder_group);
   240 more neutral controls drawn from cell texts stratified by category x level (300 in all, EMOTION-PLAN 3.1);
5. families (3-gram Jaccard >= 0.35), then splits by family: emotion holdout = 6 ladder groups per category + 10 event
   texts (never in a prompt, never trained), about 5 % dev and 5 % test stratified by category x level, rest train.

usage: python -I assemble_emo.py RAW.jsonl [RAW2.jsonl ...] --out DIR --exclude NATURAL_FLOW [--seed-file seed-emo.jsonl]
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
import check_seed_emo as ce  # noqa: E402
import expand_emo as ee  # noqa: E402
import textnorm  # noqa: E402

SEED = "20261127-emo"
CONTROLS_FROM_CELLS = ce.PLAN_CONTROLS - 5 * ce.LADDERS_PER_CAT
OPENER_CAP, NGRAM4_CAP, NEAR_DUP = 0.02, 13, 0.5
DEV_TEST_STEP = 20
CJK = "㐀-䶿一-鿿"


def h(*parts):
    return hashlib.sha256(("|".join(map(str, (SEED,) + parts))).encode("utf-8")).hexdigest()


STRIP_EVENT = re.compile(r"(?P<w>" + ce.EVENT_WORDS.pattern + r")[，,。.…—–\-:：、\s]*", re.IGNORECASE)


def strip_event_words(text):
    """Remove an event written as words (倒吸一口气，抽泣，Gasp —); return (text, offset where it stood) or (text, None).
    Spot check 2026-11-27: the teacher would read these aloud; the event itself comes from its tag at that offset."""
    m = STRIP_EVENT.search(text)
    if not m:
        return text, None
    t = text[:m.start()] + text[m.end():]
    t = re.sub(r"^[，,。.…—–\-:：、\s]+", "", t)
    if m.start() == 0 and t[:1].isascii() and t[:1].isalpha():
        t = t[0].upper() + t[1:]
    return t, min(m.start(), len(t))


def normalise(text):
    t = re.sub(r"\s+", " ", str(text).strip())
    t = re.sub(r"[，,]{2,}", "，", t)
    t = re.sub(r"！{2,}", "！", re.sub(r"？{2,}", "？", t))
    t = re.sub(rf"([{CJK}])([A-Za-z0-9])", r"\1 \2", t)
    t = re.sub(rf"([A-Za-z0-9%])([{CJK}])", r"\1 \2", t)
    if t and t[-1] not in "。！？.!?…—":
        t = t.rstrip("，、：；,;: ")
        if not re.search(f"[{CJK}]", t):
            t += "."
        elif t.endswith("吗"):
            t += "？"
        elif t.endswith("呢"):
            return None
        else:
            t += "。"
    return t


def candidate(raw):
    t = normalise(raw["text"])
    if t is None:
        return None, "ne_unmarked"
    t, stripped_at = strip_event_words(t)
    t = normalise(t) if t else None
    if not t:
        return None, "event_words_only"
    lang = ee.measure({"event": None}, {"text": t})["lang"]
    events = []
    if raw["event"]:
        at = stripped_at if stripped_at is not None and raw["event"] in ("sob", "gasp") else ee.event_offset(t, raw.get("event_after"))
        if raw["event"] == "shout":
            at = 0
        if at is None:
            return None, "event_position"
        ev = {"type": raw["event"], "at": at}
        if raw["event"] == "laugh":
            ev["level"] = raw["laugh_level"]
        events.append(ev)
    ctx = raw["context"]
    addr = raw.get("addressee") if raw.get("addressee") in ce.ADDRESSEES else ("story" if ctx == "performance" else "situation")
    if ctx == "performance":
        addr = "story"
    cat = raw["category"] if raw["template"] != "ladder" else raw["category"]
    lvl = raw["level"] if raw["template"] != "ladder" else 3          # a ladder text must hold its strongest level
    emo = {"category": cat, "level": lvl if cat != "none" else 0, "events": events,
           "source": "PERFORMANCE" if ctx == "performance" else "SELF_AFFECT", "context": ctx, "addressee": addr}
    role = {"cell": "cell", "ladder": "ladder", "laugh": "laugh"}[raw["template"]]
    rec = {"id": "probe", "text": t, "fish_control": t, "lang": lang, "anchor": "study_daily", "coords": [0.0] * 4,
           "emotion": emo, "emotion_control": False, "role": role, "reason": raw.get("reason") or "",
           "notes": raw.get("notes") or "", "family": "probe"}
    rep = cs.Report()
    ce.check_record(rec, rep, {})
    if rep.errors:
        return None, "record:" + rep.errors[0].split(":", 1)[0]
    return rec, None


def load_pool(paths, exclude, seed_texts, drop_texts=frozenset()):
    ex_sets = [cs.trigram_set(t) for t in exclude]
    ex_index = collections.defaultdict(list)
    for k, s in enumerate(ex_sets):
        for g in s:
            ex_index[g].append(k)
    pool, drops, seen = [], collections.Counter(), set()
    for p in paths:
        for line in Path(p).read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            raw = json.loads(line)
            if raw.get("flags"):
                drops["expansion_flag:" + raw["flags"][0]] += 1
                continue
            if raw["text"] in drop_texts or (normalise(raw["text"]) or "") in drop_texts:
                drops["spotcheck_defect"] += 1
                continue
            rec, why = candidate(raw)
            if rec is None:
                drops[why] += 1
                continue
            t = rec["text"]
            if t in seen:
                drops["duplicate_in_pool"] += 1
                continue
            seen.add(t)
            if t in seed_texts:
                drops["seed_copy"] += 1
                continue
            tri = cs.trigram_set(t)
            shared = collections.Counter(k for g in tri for k in ex_index.get(g, ()))
            if t in exclude or any(c / len(tri | ex_sets[k]) >= 0.5 for k, c in shared.items()):
                drops["lock_corpus_overlap"] += 1
                continue
            a = cs.analyse_text(t)
            pool.append({"rec": rec, "raw": raw, "tri": tri, "open": "".join(a["units"][:2]), "ng4": av.ngrams4(t),
                         "key": (raw["template"], raw["category"], raw["level"], raw["event"], raw["laugh_level"], rec["lang"],
                                 raw["context"]), "order": h("cand", t, raw["batch_id"])})
    return pool, drops


def select(units, pool):
    by_key = collections.defaultdict(list)
    for c in pool:
        by_key[c["key"]].append(c)
    for v in by_key.values():
        v.sort(key=lambda c: c["order"])
    planned = sum(u["n"] for u in units)
    opener, ng = collections.Counter(), collections.Counter()
    sets, index = [], collections.defaultdict(list)
    got = [[] for _ in units]
    order = sorted(range(len(units)), key=lambda i: (len(by_key[ee.unit_key(units[i])]) / max(1, units[i]["n"]), h("u", i)))
    for i in order:
        need = units[i]["n"]
        for c in by_key[ee.unit_key(units[i])]:
            if need <= 0:
                break
            if opener[c["open"]] + 1 > OPENER_CAP * planned or any(ng[g] + 1 > NGRAM4_CAP for g in c["ng4"]):
                continue
            shared = collections.Counter(k for g in c["tri"] for k in index.get(g, ()) if len(index[g]) <= 200)
            if any(len(c["tri"] & sets[k]) / len(c["tri"] | sets[k]) >= NEAR_DUP for k in shared):
                continue
            k = len(sets)
            sets.append(c["tri"])
            for g in c["tri"]:
                index[g].append(k)
            opener[c["open"]] += 1
            ng.update(c["ng4"])
            got[i].append(c)
            need -= 1
    return got


def build_records(units, got):
    recs, cells = [], []
    n_cell = n_lad = n_laugh = 0
    for i, u in enumerate(units):
        for c in sorted(got[i], key=lambda c: c["order"]):
            r = dict(c["rec"])
            r["source_batch"] = c["raw"]["batch_id"]
            if u["template"] == "ladder":
                n_lad += 1
                g = f"EL{n_lad:03d}"
                for lvl in (1, 2, 3):
                    recs.append({**r, "id": f"{g}-{lvl}", "role": "ladder", "ladder_group": g,
                                 "emotion": {**r["emotion"], "level": lvl, "context": "real", "source": "SELF_AFFECT",
                                             "addressee": r["emotion"]["addressee"] if r["emotion"]["addressee"] != "story" else "situation"},
                                 "notes": f"阶梯 {g}：{r['emotion']['category']} {lvl} 级；{r['notes']}"})
                recs.append({**r, "id": f"{g}-0", "role": "control", "emotion_control": True, "ladder_group": g,
                             "control_of": f"{g}-1", "emotion": {**r["emotion"], "category": "none", "level": 0, "events": [],
                                                                 "context": "real", "source": "SELF_AFFECT"},
                             "notes": f"阶梯 {g} 的中性对照"})
            elif u["template"] == "laugh":
                n_laugh += 1
                recs.append({**r, "id": f"EH{n_laugh:04d}"})
            else:
                n_cell += 1
                rr = {**r, "id": f"EC{n_cell:04d}"}
                recs.append(rr)
                cells.append(rr)
    # 240 more neutral controls from cell texts, stratified by category x level
    strata = collections.defaultdict(list)
    for r in cells:
        strata[(r["emotion"]["category"], r["emotion"]["level"])].append(r)
    keys = sorted(strata)
    alloc = av.ep.lr_split(CONTROLS_FROM_CELLS, [len(strata[k]) for k in keys])
    n_ctl = 0
    for k, n in zip(keys, alloc):
        for src in sorted(strata[k], key=lambda r: h("control", r["id"]))[:n]:
            n_ctl += 1
            recs.append({**src, "id": f"EN{n_ctl:04d}", "role": "control", "emotion_control": True, "control_of": src["id"],
                         "emotion": {**src["emotion"], "category": "none", "level": 0, "events": []},
                         "notes": f"{src['id']} 的中性对照：同文按 none 说"})
    return recs


def assign_splits(recs):
    by_fam = collections.defaultdict(list)
    for r in recs:
        by_fam[r["family"]].append(r)
    split = {}
    lad_fams = collections.defaultdict(list)
    for f, rs in by_fam.items():
        groups = {r.get("ladder_group") for r in rs}
        if any(r.get("ladder_group") for r in rs) and all(r.get("ladder_group") for r in rs) and len(groups) == 1:
            lad_fams[next(r for r in rs if r["role"] == "ladder")["emotion"]["category"]].append(f)
    for cat in ce.CATS:
        for f in sorted(lad_fams[cat], key=lambda f: h("holdout-ladder", f))[: ce.HOLDOUT_LADDERS_PER_CAT]:
            split[f] = "emotion_holdout"
    ev_fams = sorted((f for f, rs in by_fam.items() if f not in split and len({r["text"] for r in rs}) == 1
                      and all(r["role"] in ("cell", "laugh", "control") for r in rs)
                      and any(r["emotion"].get("events") for r in rs)),
                     key=lambda f: h("holdout-event", f))
    per_type, picked = collections.Counter(), []
    for f in ev_fams:
        t = next(e["type"] for r in by_fam[f] for e in r["emotion"].get("events") or [])
        if len(picked) < ce.HOLDOUT_EVENT_TEXTS and per_type[t] < 3:
            picked.append(f)
            per_type[t] += 1
    for f in picked:
        split[f] = "emotion_holdout"
    rest = sorted((f for f in by_fam if f not in split),
                  key=lambda f: (by_fam[f][0]["emotion"]["category"], by_fam[f][0]["emotion"]["level"], h("devtest", f)))
    for p, f in enumerate(rest):
        split[f] = "dev" if p % DEV_TEST_STEP == 0 else ("test" if p % DEV_TEST_STEP == DEV_TEST_STEP // 2 else "train")
    for f, rs in by_fam.items():
        for r in rs:
            r["split"] = split[f]
    return {"holdout_ladders": {c: min(len(lad_fams[c]), ce.HOLDOUT_LADDERS_PER_CAT) for c in ce.CATS},
            "holdout_event_texts": len(picked)}


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("expanded", nargs="+", type=Path)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--exclude", type=Path, action="append", default=[])
    ap.add_argument("--seed-file", type=Path, default=HERE / "seed-emo.jsonl")
    ap.add_argument("--spotcheck", nargs=2, type=Path, metavar=("SAMPLE", "VERDICT"), action="append", default=[],
                    help="a spot-check sample and its verdict; clear and mild defects are dropped (repeatable)")
    ap.add_argument("--drop-texts", type=Path, help="JSON list of further texts to drop (defects found outside a sample)")
    a = ap.parse_args(argv)
    exclude = [json.loads(l)["text"] for p in a.exclude for l in p.read_text(encoding="utf-8").splitlines() if l.strip()]
    seed_texts = {json.loads(l)["text"] for l in a.seed_file.read_text(encoding="utf-8").splitlines() if l.strip()}
    drop_texts = set(json.loads(a.drop_texts.read_text(encoding="utf-8"))) if a.drop_texts else set()
    for sp, vp in a.spotcheck:
        sample = [json.loads(l) for l in sp.read_text(encoding="utf-8").splitlines() if l.strip()]
        verdict = json.loads(vp.read_text(encoding="utf-8"))
        drop_texts |= {sample[i]["text"] for i in verdict["content_defects"]["clear"] + verdict["content_defects"]["mild"]}
    units = ee.units()
    pool, drops = load_pool(a.expanded, exclude, seed_texts, frozenset(drop_texts))
    got = select(units, pool)
    recs = build_records(units, got)
    merges = av.families(recs)
    for r in recs:
        r["family"] = "E" + r["family"]
    split_info = assign_splits(recs)
    recs.sort(key=lambda r: r["id"])
    short = [{"unit": i, "key": list(ee.unit_key(u)), "n": u["n"], "got": len(got[i])} for i, u in enumerate(units) if len(got[i]) < u["n"]]
    a.out.mkdir(parents=True, exist_ok=True)
    body = "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in recs)
    (a.out / "corpus-emo-v1.jsonl").write_text(body, encoding="utf-8", newline="\n")
    tl = {"zh": "zh", "zh-en": "zh-en", "en": "en"}
    eval_hashes = {r["id"]: hashlib.sha256(textnorm.normalize(r["text"], tl[r["lang"]]).encode("utf-8")).hexdigest()
                   for r in recs if r["split"] == "test"}
    (a.out / "corpus-emo-v1.eval-text-sha256.json").write_text(json.dumps(
        {"schema": "galatea.voice-distill.eval-text-sha256/1", "normaliser": "textnorm", "split": "test", "sha256": eval_hashes},
        ensure_ascii=False, indent=1) + "\n", encoding="utf-8", newline="\n")
    manifest = {
        "schema": "galatea.voice-distill.corpus-emo-v1/1",
        "layer": "text (fish_control = text; the tag arm per cell is frozen after the emotion pilot)",
        "inputs": {"expanded_raw_sha256": {p.name: av.sha_file(p) for p in a.expanded},
                   "exclude_sha256": {p.name: av.sha_file(p) for p in a.exclude}, "seed_sha256": av.sha_file(a.seed_file),
                   "spotcheck_sha256": {str(p): av.sha_file(p) for pair in a.spotcheck for p in pair},
                   "drop_texts_sha256": av.sha_file(a.drop_texts) if a.drop_texts else None, "dropped_texts": len(drop_texts),
                   "source_sha256_lf": {n: av.sha_source(HERE / n) for n in ("assemble_emo.py", "check_seed_emo.py", "expand_emo.py")}},
        "pool": {"usable_lines": len(pool), "drops": dict(sorted(drops.items()))},
        "selection": {"planned_unique_texts": sum(u["n"] for u in units), "selected": sum(len(g) for g in got),
                      "units_short": len(short), "short_texts": sum(s["n"] - s["got"] for s in short), "short_units": short},
        "records": {"lines": len(recs), "unique_texts": len({r["text"] for r in recs}),
                    "per_role": dict(collections.Counter(r["role"] for r in recs)),
                    "per_split": dict(collections.Counter(r["split"] for r in recs)),
                    "per_lang": dict(collections.Counter(r["lang"] for r in recs))},
        "families": {"count": len({r["family"] for r in recs}), "union_merges": merges},
        "splits": split_info,
        "corpus_sha256": hashlib.sha256(body.encode("utf-8")).hexdigest(),
    }
    (a.out / "corpus-emo-v1.manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=1) + "\n",
                                                        encoding="utf-8", newline="\n")
    print(json.dumps({k: manifest[k] for k in ("pool", "records", "families", "splits", "corpus_sha256")}, ensure_ascii=False))
    print(json.dumps({k: v for k, v in manifest["selection"].items() if k != "short_units"}, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())
