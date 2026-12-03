"""Training lines of SFT-2 (stdlib): SFT-1's packed lines that still match today's front end, plus this run's packs.

  inputs  --old-train / --old-dev: SFT-1's sft-data train.jsonl / dev.jsonl (12 Hz codes included); --old-jobs: that
          run's jobs_all.jsonl (fish_control and lang of each clip); --new DIR ...: pack_sft.py outputs of this run after
          codes (train.jsonl and dev.jsonl in each)
  keep    an old line whose text equals tools/textnorm.normalize(job fish_control, job lang) today. Others are left out
          and listed: the readings table, the non-speech rule or the English digit rule changed their text, and this
          run renders those lines again.
  ratio   JA-PLAN 1.7: Japanese at its natural share. When the accepted Japanese train audio is under 2.5 hours, Japanese
          train lines are repeated toward a 15% share, at most x1.5 (whole copies first, then a seeded draw).
  ref     --ref-audio rewrites every line's ref_audio to this run's 24 kHz master (the speaker source of sft_12hz.py);
          the old lines must all have named one and the same file.
  checks  every line has audio_codes, lang, style and text; a job_id appears once (before the ratio copies); dev lines
          are never repeated.
Output: DIR/train.jsonl, DIR/dev.jsonl, DIR/mix-manifest.json (lines and hours per source and lang, left-out job ids,
the ratio decision, input sha256). An existing DIR/train.jsonl is refused.

usage: python sft2_mix.py --old-train T.jsonl --old-dev D.jsonl --old-jobs JOBS.jsonl --new DIR [DIR ...]
                          --ref-audio MASTER24K.wav --out DIR [--seed 17]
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
from make_jobs import job_lang  # noqa: E402

JA_MIN_HOURS = 2.5
JA_TARGET_SHARE = 0.15
JA_MAX_FACTOR = 1.5
NEEDED = ("audio_codes", "lang", "style", "text", "job_id", "seconds_24k", "ref_audio")


def read_jsonl(p):
    return [json.loads(x) for x in Path(p).read_text(encoding="utf-8").splitlines() if x.strip()]


def sha_file(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def check_rows(rows, where):
    for r in rows:
        missing = [k for k in NEEDED if k not in r]
        if missing:
            raise ValueError(f"{where}: {r.get('job_id')} lacks {missing}")


def keep_old(rows, jobs):
    """(kept, left out [{job_id, why}]) of SFT-1's lines against today's front end."""
    kept, left = [], []
    for r in rows:
        j = jobs.get(r["job_id"])
        if j is None:
            left.append({"job_id": r["job_id"], "why": "no job line"})
            continue
        now = textnorm.normalize(j["fish_control"], job_lang(j))
        if now == r["text"]:
            kept.append(r)
        else:
            left.append({"job_id": r["job_id"], "why": "front end changed the text", "now": now})
    return kept, left


def ja_factor(train):
    """(factor, decision) for the Japanese train lines (JA-PLAN 1.7)."""
    hours = collections.Counter()
    for r in train:
        hours["ja" if r["lang"] == "ja" else "other"] += r["seconds_24k"] / 3600
    ja, other = hours["ja"], hours["other"]
    if ja == 0:
        return 1.0, {"ja_hours": 0.0, "rule": "no Japanese"}
    if ja >= JA_MIN_HOURS:
        return 1.0, {"ja_hours": round(ja, 3), "share": round(ja / (ja + other), 4), "rule": "natural share"}
    factor = min(JA_MAX_FACTOR, max(1.0, JA_TARGET_SHARE * other / ((1 - JA_TARGET_SHARE) * ja)))
    return factor, {"ja_hours": round(ja, 3), "rule": f"under {JA_MIN_HOURS} h: repeated toward {JA_TARGET_SHARE}",
                    "factor": round(factor, 4), "share_after": round(ja * factor / (ja * factor + other), 4)}


def repeat(rows, factor, seed):
    """Whole copies, then a seeded draw for the fraction; a copy keeps its job_id plus ~copyK."""
    whole, frac = int(factor), factor - int(factor)
    out = []
    for k in range(whole):
        out += [dict(r) if k == 0 else dict(r, job_id=f"{r['job_id']}~copy{k}") for r in rows]
    if frac > 0:
        out += [dict(r, job_id=f"{r['job_id']}~copy{whole}") for r in random.Random(seed).sample(rows, round(frac * len(rows)))]
    return out


def mix(old_train, old_dev, old_jobs, new_packs, ref_audio, seed=17):
    """(train, dev, manifest) from SFT-1's lines and this run's packs [(name, train, dev)]."""
    check_rows(old_train + old_dev, "old")
    refs = {r["ref_audio"] for r in old_train + old_dev}
    if len(refs) > 1:
        raise ValueError(f"the old lines name more than one ref_audio: {sorted(refs)}")
    jobs = {j["job_id"]: j for j in old_jobs}
    kt, lt = keep_old(old_train, jobs)
    kd, ld = keep_old(old_dev, jobs)
    train, dev = [dict(r, source="sft1") for r in kt], [dict(r, source="sft1") for r in kd]
    for name, t, d in new_packs:
        check_rows(t + d, name)
        train += [dict(r, source=name) for r in t]
        dev += [dict(r, source=name) for r in d]
    for rows, where in ((train, "train"), (dev, "dev")):
        seen = collections.Counter(r["job_id"] for r in rows)
        twice = sorted(k for k, n in seen.items() if n > 1)
        if twice:
            raise ValueError(f"{where}: job_id twice ({twice[:3]}); give re-rendered lines new seeds")
    factor, decision = ja_factor(train)
    if factor > 1.0:
        ja = [r for r in train if r["lang"] == "ja"]
        train = [r for r in train if r["lang"] != "ja"] + repeat(ja, factor, seed)
    for r in train + dev:
        r["ref_audio"] = str(ref_audio)

    def tally(rows):
        c = collections.defaultdict(lambda: {"lines": 0, "hours": 0.0})
        for r in rows:
            k = f"{r['source']}/{r['lang']}"
            c[k]["lines"] += 1
            c[k]["hours"] = round(c[k]["hours"] + r["seconds_24k"] / 3600, 4)
        return dict(sorted(c.items()))
    manifest = {"schema": "galatea.voice-distill.sft2-mix/1", "train": tally(train), "dev": tally(dev),
                "left_out": {"train": lt, "dev": ld}, "ja_ratio": decision, "old_ref_audio": sorted(refs),
                "ref_audio": str(ref_audio), "seed": seed}
    return train, dev, manifest


def main(argv=None):
    ap = argparse.ArgumentParser(description="Training lines of SFT-2 (see the module docstring).")
    for k in ("--old-train", "--old-dev", "--old-jobs", "--ref-audio", "--out"):
        ap.add_argument(k, required=True)
    ap.add_argument("--new", nargs="+", default=[])
    ap.add_argument("--seed", type=int, default=17)
    a = ap.parse_args(argv)
    out = Path(a.out)
    if (out / "train.jsonl").exists():
        raise SystemExit(f"{out / 'train.jsonl'} exists; give a new --out")
    packs = [(Path(d).name, read_jsonl(Path(d) / "train.jsonl"), read_jsonl(Path(d) / "dev.jsonl")) for d in a.new]
    try:
        train, dev, manifest = mix(read_jsonl(a.old_train), read_jsonl(a.old_dev), read_jsonl(a.old_jobs), packs,
                                   a.ref_audio, a.seed)
    except ValueError as e:
        raise SystemExit(f"sft2_mix: refused: {e}")
    out.mkdir(parents=True, exist_ok=True)
    for name, rows in (("train", train), ("dev", dev)):
        (out / f"{name}.jsonl").write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8")
    manifest["inputs"] = {p: sha_file(p) for p in [a.old_train, a.old_dev, a.old_jobs, a.ref_audio]
                          + [str(Path(d) / f) for d in a.new for f in ("train.jsonl", "dev.jsonl")]}
    manifest["textnorm_sha256_lf"] = textnorm.module_sha256()
    (out / "mix-manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    print(json.dumps({"train": manifest["train"], "ja_ratio": manifest["ja_ratio"],
                      "left_out": {k: len(v) for k, v in manifest["left_out"].items()}}, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())
