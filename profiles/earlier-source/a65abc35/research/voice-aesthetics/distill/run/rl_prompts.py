"""Prompt set of the reading RL stage (../RL-READING.zh-CN.md section 3.4); needs fugashi for the Japanese units.

  build    prompts JSONL + manifest from the authored polyphone table and the corpora's TRAIN splits
  thresholds  copy a prompts file with each polyphone target's calibrated threshold (rl_calibrate.py poly-fit), taken
              only from a calibration of the same texts

Kinds (design values for the counts; --n-* moves them):
  poly    authored Chinese polyphone lines (../seed/rl-poly-zh.v1.json), with forced-choice texts and a hint (the line
          with the right homophone); one line per character to eval (seeded), the rest train
  misread SFT-2 addendum class misread (V1's misread words: tests, merge, 饼干 ...)
  en      SFT-2 addendum class en_multi (multi-sentence English: V1 stopped after the first sentence) and v1.1 pure_en
  zh      v1.1 general lines (code_mix_work, read_hard, daily_life, explain_breath), study_daily anchor
  ja      corpus-ja-v1, study_daily anchor; hint = the line's yomi (all kana) through the front end
Eval prompts of the corpus kinds are a seeded holdout from the TRAIN splits (ja: the dev split, which the language gate
does not use). Nothing comes from the language gate's lines (dev, test and style_holdout splits of every corpus, the
natural-flow probe) or the regression set: every text of those is excluded by its front-end form, so RL can neither
train nor select on what the gates measure.

Each row: {id, lang (zh | zh-en | en | ja), text (the TTS text: tools/textnorm.normalize), split (train | eval), kind,
units (lang_gate units of the text), hint (or null), poly ([{char, reading, right, wrong, threshold}] or absent),
source}.

usage:
  python rl_prompts.py build --poly rl-poly-zh.v1.json --corpus corpus-v1.1.jsonl --extra corpus-sft2-add-v1.jsonl
                             --ja corpus-ja-v1.jsonl --natural-flow natural-flow.zh-CN.jsonl --regress sft2_regress.json
                             --terms ja_terms.json --out rl-prompts.jsonl [--seed 17]
  python rl_prompts.py thresholds --prompts rl-prompts.jsonl --calib calib.json --scored SCORED.jsonl [...]
                                  --out rl-prompts.cal.jsonl
"""
import argparse
import hashlib
import json
import random
import re
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
VA = HERE.parents[1]
for _p in (VA / "tools", VA, HERE):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))
import textnorm  # noqa: E402

SCHEMA = "galatea.voice-distill.rl-prompts/1"
POLY_SCHEMA = "galatea.voice-distill.rl-poly/1"
HELD_OUT = ("dev", "test", "style_holdout")
ZH_CATEGORIES = ("code_mix_work", "read_hard", "daily_life", "explain_breath")
COUNTS = {"misread": (140, 30), "en_multi": (100, 30), "pure_en": (30, 10), "zh": (80, 20), "ja": (160, 40)}
MAX_RIGHT = 2
LATIN = re.compile(r"[A-Za-z]{2,}")


def read_jsonl(p):
    return [json.loads(x) for x in Path(p).read_text(encoding="utf-8").splitlines() if x.strip()]


def sha_file(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def zh_lang(row):
    if row.get("lang"):
        return row["lang"]
    if row.get("category") == "pure_en":
        return "en"
    return "zh-en" if LATIN.search(row.get("text") or "") else "zh"


def norm_key(text, lang):
    return re.sub(r"\s+", "", textnorm.normalize(text, lang))


def poly_rows(table, seed):
    """Prompt rows of the authored polyphone lines: forced-choice texts, hint, and the eval pick per character."""
    if table.get("schema") != POLY_SCHEMA:
        raise SystemExit("not a %s file" % POLY_SCHEMA)
    rng = random.Random(seed)
    out = []
    for c in table["chars"]:
        ch, readings = c["char"], c["readings"]
        lines = c["lines"]
        eval_i = rng.randrange(len(lines)) if len(lines) >= 3 else None
        for n, (marked, reading) in enumerate(lines):
            if marked.count("【") != 1 or reading not in readings:
                raise SystemExit("%s: one 【target】 and a known reading per line: %s" % (ch, marked))
            pos = marked.index("【")
            if marked[pos + 1] != ch or marked[pos + 2] != "】":
                raise SystemExit("%s: the marked target is not the character: %s" % (ch, marked))
            base = marked.replace("【", "").replace("】", "")

            def sub(h):
                return textnorm.normalize(base[:pos] + h + base[pos + 1:], "zh")
            right = [sub(h) for h in readings[reading][:MAX_RIGHT]]
            wrong = [sub(hs[0]) for r, hs in readings.items() if r != reading]
            out.append({"id": "rl-poly-%s-%d" % (ch, n), "lang": "zh", "text": textnorm.normalize(base, "zh"),
                        "split": "eval" if n == eval_i else "train", "kind": "poly", "hint": right[0],
                        "poly": [{"char": ch, "reading": reading, "right": right, "wrong": wrong, "threshold": None}],
                        "source": "rl-poly-zh.v1"})
    return out


def pick(rows, n_train, n_eval, rng, eval_rows=None):
    """Seeded train and eval picks; eval from eval_rows when given (a held-out split), else from the rest."""
    rows = rows[:]
    rng.shuffle(rows)
    train = rows[:n_train]
    if eval_rows is None:
        ev = rows[n_train:n_train + n_eval]
    else:
        ev = eval_rows[:]
        rng.shuffle(ev)
        ev = ev[:n_eval]
    return train, ev


def unique_texts(rows, lang_of):
    seen, out = set(), []
    for r in rows:
        k = norm_key(r["text"], lang_of(r))
        if k in seen:
            continue
        seen.add(k)
        out.append(r)
    return out


def cmd_build(a):
    import ja_reading
    import qc_ja
    import lang_gate
    if not ja_reading.analyzer_info():
        raise SystemExit("fugashi + unidic-lite are needed for the Japanese units")
    terms, terms_sha = qc_ja.load_terms(a.terms)
    out = Path(a.out)
    if out.exists():
        raise SystemExit("%s exists; give a new --out" % out)
    rng = random.Random(a.seed)
    corpus = read_jsonl(a.corpus)
    extra = [r for p in a.extra for r in read_jsonl(p)]
    ja = read_jsonl(a.ja)
    # every text the gates measure, in front-end form
    excluded = set()
    for r in corpus + extra:
        if r.get("split") in HELD_OUT:
            excluded.add(norm_key(r["text"], zh_lang(r)))
    for r in ja:
        if r.get("split") in ("test", "style_holdout"):
            excluded.add(norm_key(r["text"], "ja"))
    for r in read_jsonl(a.natural_flow):
        excluded.add(norm_key(r["text"], r.get("lang") or "zh"))
    reg = json.loads(Path(a.regress).read_text(encoding="utf-8"))
    for it in reg["items"]:
        if it.get("text"):
            excluded.add(norm_key(it["text"], it["lang"]))

    def ok(r, lang):
        return r.get("split") == "train" and norm_key(r["text"], lang) not in excluded and textnorm.has_speech(
            textnorm.normalize(r["text"], lang))

    rows = poly_rows(json.loads(Path(a.poly).read_text(encoding="utf-8")), a.seed)
    rows = [r for r in rows if re.sub(r"\s+", "", r["text"]) not in excluded]
    groups = {
        "misread": [r for r in extra if r.get("sft2_class") == "misread"],
        "en_multi": [r for r in extra if r.get("sft2_class") == "en_multi"],
        "pure_en": [r for r in corpus if r.get("category") == "pure_en"],
        "zh": [r for r in corpus if r.get("category") in ZH_CATEGORIES and r.get("anchor") == "study_daily"],
    }
    for kind, src in groups.items():
        cand = unique_texts([r for r in src if ok(r, zh_lang(r))], zh_lang)
        tr, ev = pick(cand, *COUNTS[kind], rng)
        for split, part in (("train", tr), ("eval", ev)):
            for r in part:
                lang = zh_lang(r)
                rows.append({"id": "rl-%s-%s" % (kind, r["id"]), "lang": lang, "text": textnorm.normalize(r["text"], lang),
                             "split": split, "kind": "en" if kind in ("en_multi", "pure_en") else kind, "hint": None,
                             "source": Path(a.corpus if r in corpus else a.extra[0]).name})
    ja_train = unique_texts([r for r in ja if r.get("anchor") == "study_daily" and ok(r, "ja")], lambda r: "ja")
    ja_dev = unique_texts([r for r in ja if r.get("anchor") == "study_daily" and r.get("split") == "dev"
                           and norm_key(r["text"], "ja") not in excluded], lambda r: "ja")
    tr, ev = pick(ja_train, *COUNTS["ja"], rng, eval_rows=ja_dev)
    for split, part in (("train", tr), ("eval", ev)):
        for r in part:
            hint = textnorm.normalize(r["yomi"], "ja") if r.get("yomi") else None
            rows.append({"id": "rl-ja-%s" % r["id"], "lang": "ja", "text": textnorm.normalize(r["text"], "ja"),
                         "split": split, "kind": "ja", "hint": hint, "source": Path(a.ja).name})
    ids = [r["id"] for r in rows]
    if len(set(ids)) != len(ids):
        raise SystemExit("duplicate prompt ids")
    for r in rows:
        r["units"] = len(lang_gate.units(r["lang"], r["text"], terms, ja_reading.pron))
    rows = [r for r in rows if r["units"] >= 1]
    out.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8")
    counts = {}
    for r in rows:
        counts.setdefault(r["split"], {}).setdefault(r["kind"], 0)
        counts[r["split"]][r["kind"]] += 1
    man = {"schema": SCHEMA, "outputs_sha256": {out.name: sha_file(out)}, "counts": counts, "seed": a.seed,
           "excluded_texts": len(excluded), "textnorm_sha256_lf": textnorm.module_sha256(), "terms_sha256": terms_sha,
           "inputs_sha256": {Path(p).name: sha_file(p) for p in [a.poly, a.corpus, *a.extra, a.ja, a.natural_flow,
                                                                  a.regress, a.terms]}}
    Path(str(out) + ".manifest.json").write_text(json.dumps(man, ensure_ascii=False, indent=1), encoding="utf-8")
    print(json.dumps(counts, ensure_ascii=False))
    return 0


def poly_key(r):
    return json.dumps([r["text"], [(t["right"], t["wrong"]) for t in r.get("poly") or []]], ensure_ascii=False)


def cmd_thresholds(a):
    """Thresholds from one or more calibrations, each with the prompts file its renders were scored against: a target
    takes a threshold only from a calibration whose scored prompt has the same id AND the same texts (a line replaced
    under its old id must be calibrated again, never inherit the old line's threshold)."""
    if len(a.calib) != len(a.scored):
        raise SystemExit("give one --scored prompts file per --calib")
    rows = read_jsonl(a.prompts)
    sources = []
    for c, s in zip(a.calib, a.scored):
        cal = json.loads(Path(c).read_text(encoding="utf-8"))
        scored = {r["id"]: poly_key(r) for r in read_jsonl(s) if r.get("poly")}
        sources.append((cal["thresholds"], cal.get("reliable", {}), scored, c, s))
    n, unmatched = 0, []
    for r in rows:
        if not r.get("poly"):
            continue
        hit = next((src for src in sources if r["id"] in src[0] and src[2].get(r["id"]) == poly_key(r)), None)
        if hit is None:
            unmatched.append(r["id"])
            if a.unmatched_unreliable:
                for t in r["poly"]:
                    t["threshold"], t["reliable"] = None, False
            continue
        th, rel = hit[0][r["id"]], hit[1]
        for t in r["poly"]:
            t["threshold"] = th
            t["reliable"] = bool(rel.get(r["id"], th is not None))
            n += 1
    if unmatched and not a.unmatched_unreliable:
        raise SystemExit("%d polyphone prompts have no calibration of their current texts: %s" % (len(unmatched), unmatched[:8]))
    out = Path(a.out)
    if out.exists():
        raise SystemExit("%s exists; give a new --out" % out)
    out.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8")
    src_man = Path(str(a.prompts) + ".manifest.json")
    carried = {}
    if src_man.is_file():
        m = json.loads(src_man.read_text(encoding="utf-8"))
        carried = {k: m[k] for k in ("terms_sha256", "textnorm_sha256_lf", "counts", "seed") if k in m}
    man = {"schema": SCHEMA, "outputs_sha256": {out.name: sha_file(out)}, "from_prompts_sha256": sha_file(a.prompts),
           "calibrations": [{"calib_sha256": sha_file(c), "scored_prompts_sha256": sha_file(s)} for _, _, _, c, s in sources],
           "thresholds_set": n, "unmatched_unreliable": unmatched, **carried}
    Path(str(out) + ".manifest.json").write_text(json.dumps(man, ensure_ascii=False, indent=1), encoding="utf-8")
    print("thresholds set on %d targets; %d unmatched" % (n, len(unmatched)))
    return 0


AB_PER_KIND = {"poly": 8, "misread": 4, "en": 4, "zh": 2, "ja": 6}


def cmd_ab_lines(a):
    """The blind A/B lines (RL-READING 6.3): a seeded pick of eval prompts per kind, as a student_render.py lines
    file. Japanese only when served."""
    langs = set(a.langs.split(","))
    rows = [r for r in read_jsonl(a.prompts) if r["split"] == "eval" and r["lang"] in langs]
    rng = random.Random(a.seed)
    out = []
    for kind, n in AB_PER_KIND.items():
        part = sorted((r for r in rows if r["kind"] == kind), key=lambda r: r["id"])
        rng.shuffle(part)
        out += [{"id": r["id"], "lang": r["lang"], "text": r["text"], "set": "test", "kind": kind} for r in part[:n]]
    Path(a.out).write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in out), encoding="utf-8")
    print("%d A/B lines -> %s" % (len(out), a.out))
    return 0


def main(argv=None):
    ap = argparse.ArgumentParser(description="RL prompt set (see the module docstring)")
    sub = ap.add_subparsers(dest="cmd", required=True)
    b = sub.add_parser("build")
    for k in ("--poly", "--corpus", "--ja", "--natural-flow", "--regress", "--terms", "--out"):
        b.add_argument(k, required=True)
    b.add_argument("--extra", action="append", default=[])
    b.add_argument("--seed", type=int, default=17)
    t = sub.add_parser("thresholds")
    for k in ("--prompts", "--out"):
        t.add_argument(k, required=True)
    t.add_argument("--calib", action="append", required=True, help="rl_calibrate.py poly-fit output (repeatable)")
    t.add_argument("--scored", action="append", required=True, help="the prompts file each --calib's renders were scored against")
    t.add_argument("--unmatched-unreliable", action="store_true", help="leave unmatched targets unscored instead of refusing")
    s = sub.add_parser("ab-lines")
    s.add_argument("--prompts", required=True)
    s.add_argument("--langs", default="zh,zh-en,en,ja")
    s.add_argument("--seed", type=int, default=17)
    s.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    return {"build": cmd_build, "thresholds": cmd_thresholds, "ab-lines": cmd_ab_lines}[a.cmd](a)


if __name__ == "__main__":
    sys.exit(main())
