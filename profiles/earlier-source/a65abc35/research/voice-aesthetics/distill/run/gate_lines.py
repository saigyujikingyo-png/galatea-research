"""Build the lines file of the language regression gate (lang_gate.py --lines) for SFT-2 (stdlib).

  test   held-out lines of the training distribution: the dev and test splits of the Chinese-batch corpus (v1.1, and
         the SFT-2 addendum with --extra), the test split of corpus-ja-v1. Neither SFT-1 nor SFT-2 trains on them.
  probe  the locked natural-flow corpus (all 180 lines), which no student trains on.
Each line's text is what the student is given: tools/textnorm.normalize(text, lang) (corpus rows: fish_control).
Chinese-batch rows carry no lang; it is inferred as make_jobs.row_lang does (pure_en -> en, else zh). --zh-max keeps a
seeded sample of the zh test lines (English and Japanese lines are all kept); lines with nothing to say are left out.
Ids: t-<row id> for test lines, p-<natural-flow id> for probe lines.

usage: python gate_lines.py --corpus corpus-v1.1.jsonl [--extra ADDENDUM.jsonl ...] --ja corpus-ja-v1.jsonl
                            --natural-flow natural-flow.zh-CN.jsonl [--zh-max 400] [--seed 17] --out LINES.jsonl
Writes LINES.jsonl and LINES.manifest.json (counts per set and lang, input sha256). An existing output is refused.
"""
import argparse
import collections
import hashlib
import json
import random
import sys
from pathlib import Path

VA = Path(__file__).resolve().parents[2]
for _p in (VA / "tools", Path(__file__).resolve().parent):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))
import textnorm  # noqa: E402
from make_jobs import row_lang  # noqa: E402

HELD_OUT = ("dev", "test")


def read_jsonl(p):
    return [json.loads(x) for x in Path(p).read_text(encoding="utf-8").splitlines() if x.strip()]


def sha_file(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def build(corpora, ja_rows, nf_rows, zh_max=None, seed=17):
    """corpora: Chinese-batch rows (v1.1 and addenda); returns (lines, left_out)."""
    test, left = [], []
    seen = set()
    for r in corpora:
        if r.get("split") not in HELD_OUT:
            continue
        if r["id"] in seen:
            raise ValueError(f"row id {r['id']} occurs twice across the corpora")
        seen.add(r["id"])
        lang = row_lang(r)
        text = textnorm.normalize(r.get("fish_control", r["text"]), lang)
        (test if textnorm.has_speech(text) else left).append({"id": f"t-{r['id']}", "lang": lang, "text": text,
                                                               "set": "test", "source": r.get("source", "corpus")})
    zh = [ln for ln in test if ln["lang"] != "en"]
    if zh_max is not None and len(zh) > zh_max:
        keep = set(ln["id"] for ln in random.Random(seed).sample(sorted(zh, key=lambda x: x["id"]), zh_max))
        test = [ln for ln in test if ln["lang"] == "en" or ln["id"] in keep]
    for r in ja_rows:
        if r.get("split") == "test":
            text = textnorm.normalize(r["text"], "ja")
            (test if textnorm.has_speech(text) else left).append({"id": f"t-{r['id']}", "lang": "ja", "text": text,
                                                                   "set": "test", "source": "corpus-ja"})
    probe = []
    for r in nf_rows:
        text = textnorm.normalize(r["text"], r["lang"])
        (probe if textnorm.has_speech(text) else left).append({"id": f"p-{r['id']}", "lang": r["lang"], "text": text,
                                                                "set": "probe", "source": "natural-flow"})
    lines = sorted(test, key=lambda x: x["id"]) + sorted(probe, key=lambda x: x["id"])
    ids = [ln["id"] for ln in lines]
    if len(set(ids)) != len(ids):
        raise ValueError("line ids collide between the sets")
    return lines, left


def main(argv=None):
    ap = argparse.ArgumentParser(description="Lines file of the language regression gate (see the module docstring).")
    ap.add_argument("--corpus", required=True)
    ap.add_argument("--extra", nargs="*", default=[])
    ap.add_argument("--ja", required=True)
    ap.add_argument("--natural-flow", required=True)
    ap.add_argument("--zh-max", type=int)
    ap.add_argument("--seed", type=int, default=17)
    ap.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    out = Path(a.out)
    man = out.with_name(out.stem + ".manifest.json")
    if out.exists() or man.exists():
        raise SystemExit(f"{out} or its manifest exists; give a new --out")
    corpora = read_jsonl(a.corpus) + [r for p in a.extra for r in read_jsonl(p)]
    lines, left = build(corpora, read_jsonl(a.ja), read_jsonl(a.natural_flow), a.zh_max, a.seed)
    out.write_text("".join(json.dumps(ln, ensure_ascii=False) + "\n" for ln in lines), encoding="utf-8")
    counts = collections.Counter((ln["set"], ln["lang"]) for ln in lines)
    manifest = {"schema": "galatea.voice-distill.gate-lines/1", "lines_sha256": sha_file(out),
                "counts": {f"{s}/{lang}": n for (s, lang), n in sorted(counts.items())}, "left_out": left,
                "zh_max": a.zh_max, "seed": a.seed, "textnorm_sha256_lf": textnorm.module_sha256(),
                "inputs": {p: sha_file(p) for p in [a.corpus, *a.extra, a.ja, a.natural_flow]}}
    man.write_text(json.dumps(manifest, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    print(json.dumps(manifest["counts"], ensure_ascii=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())
