"""Small stdlib helpers for chain-full.sh (CLOUD-RUN-PLAN 8.7). Every subcommand writes new files atomically.

  shard     split items.jsonl into K stable shards by a hash of job_id (the same job always lands in the same shard)
  spk-new   link the audio files that have no SPK-01 entry yet into an empty folder, for an incremental spk01.py run
  spk-merge merge spk01.py outputs (later files win on the same key) into one --spk file for the judge
  cat       concatenate JSONL files, keeping the first line per job_id
  jobs-add  append new job lines to jobs_all.jsonl (refuses duplicate job_ids)
  status    one-line progress summary of a run folder
  guard     stop the chain before rendering when a job is not a zh-batch job: its lang outside --allow (default zh,
            zh-en, en: the languages QC v1.2 judges) or an emotion job. qc_v1 judges every non-en item as Chinese, so
            a Japanese or emotion job would otherwise be judged by the wrong rules without an error (review 2026-11-27)
  master24k the student's ref_audio at 24 kHz: a mono master that is already 24 kHz is copied byte for byte (its sha256
            stays the lock's clip_sha256); any other rate goes through soxr VHQ (lock post_processing.allowed sample-
            rate conversion; no gain, no trim) into a 32-bit float WAV, so no sample is clipped or requantised
            (needs numpy, soundfile and soxr: run it with the DSP environment)
  split-lang / jobs-lang  (chain-sft2.sh) items or jobs into a zh/zh-en/en file and a ja file, for the two QC versions
  frontend-changed        (chain-sft2.sh) corpus rows whose TTS text today (tools/textnorm) differs from the lock 1.3.0
            front end (zh_numnorm on every line) the first run rendered with: README and the like, the English digit
            line; they are rendered again under new seeds
  pack-jobs (chain-sft2.sh) the jobs that may enter the SFT-2 pack: --langs only, without the jobs of --drop files (the
            pilot) or their retries
  base-items (chain-sft2.sh) QC items of base_ja_probe.py renders (its receipts and audio/), for qc_ja.py asr
  ja-ref-map / ja-ref-jobs (chain-sft2.sh, JA_REF) the run's control map with the Japanese teacher reference and the
            Japanese jobs with fish_ref (teacher_ref unchanged); see the functions
  next-round (chain-sft2.sh) move a finished render round's job list, retries, start time and stamps aside, so a
            second round (the Japanese lines after their reference is chosen) runs in the same folder

usage:
  python chain_util.py shard --items F --out-dir D --k K
  python chain_util.py spk-new --audio D --spk F --link-dir D
  python chain_util.py spk-merge --out F IN [IN ...]
  python chain_util.py cat --out F IN [IN ...]
  python chain_util.py jobs-add --all F --new F
  python chain_util.py status --run D
  python chain_util.py guard --jobs F [--allow zh zh-en en]
  python chain_util.py master24k --in WAV --out WAV
  python chain_util.py split-lang --items F --zhen F --ja F
  python chain_util.py jobs-lang --jobs F --zhen F --ja F
  python chain_util.py frontend-changed --corpus F --out F
  python chain_util.py pack-jobs --jobs F --langs "zh zh-en en [ja]" [--drop F ...] --out F
  python chain_util.py base-items --render D --jobs F --out F
  python chain_util.py subset --in F --out F --n N [--by split-ref|set-lang]   (edge smoke of chain-sft2.sh)
  python chain_util.py ja-ref-map --cmap F --ja-map F --ref NAME --out F
  python chain_util.py ja-ref-jobs --jobs F --cmap F --ref NAME --c1 composite|ref|keep --out F   (--cmap: ja-ref-map's)
  python chain_util.py next-round --run D --tag T
"""
import argparse
import hashlib
import json
import os
import sys
from pathlib import Path


def read_jsonl(p):
    p = Path(p)
    return [json.loads(l) for l in p.read_text(encoding="utf-8").splitlines() if l.strip()] if p.exists() else []


def write_atomic(path, text):
    path = Path(path)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(text, encoding="utf-8")
    os.replace(tmp, path)


def bucket(job_id, k):
    return int(hashlib.sha256(job_id.encode("utf-8")).hexdigest()[:12], 16) % k


def cmd_shard(a):
    out = Path(a.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    parts = [[] for _ in range(a.k)]
    for it in read_jsonl(a.items):
        parts[bucket(it["job_id"], a.k)].append(json.dumps(it, ensure_ascii=False) + "\n")
    for i, lines in enumerate(parts):
        write_atomic(out / f"items-{i}.jsonl", "".join(lines))
    print(json.dumps({"shards": a.k, "items": sum(map(len, parts))}))


def spk_keys(spk_path):
    p = Path(spk_path)
    return set(json.loads(p.read_text(encoding="utf-8"))["items"]) if p.exists() else set()


def cmd_spk_new(a):
    have = {Path(k).name for k in spk_keys(a.spk)}
    link = Path(a.link_dir)
    if link.exists() and any(link.iterdir()):
        raise SystemExit(f"{link} is not empty")
    link.mkdir(parents=True, exist_ok=True)
    n = 0
    for p in sorted(Path(a.audio).glob("*.flac")):
        if p.name not in have:
            os.symlink(p.resolve(), link / p.name)
            n += 1
    print(json.dumps({"new": n}))


def cmd_spk_merge(a):
    merged = None
    for f in a.inputs:
        p = Path(f)
        if not p.exists():
            continue
        d = json.loads(p.read_text(encoding="utf-8"))
        if merged is None:
            merged = {k: v for k, v in d.items() if k != "items"}
            merged["items"] = {}
        # the judge keys SPK-01 by file stem; drop the folder part so incremental link folders merge cleanly
        merged["items"].update({f"audio/{Path(k).name}": v for k, v in d["items"].items()})
    if merged is None:
        raise SystemExit("no SPK-01 input found")
    merged["merged_from"] = [str(f) for f in a.inputs if Path(f).exists()]
    write_atomic(a.out, json.dumps(merged, ensure_ascii=False, indent=1))
    print(json.dumps({"items": len(merged["items"])}))


def cmd_cat(a):
    seen, lines = set(), []
    for f in a.inputs:
        for r in read_jsonl(f):
            if r["job_id"] not in seen:
                seen.add(r["job_id"])
                lines.append(json.dumps(r, ensure_ascii=False) + "\n")
    write_atomic(a.out, "".join(lines))
    print(json.dumps({"lines": len(lines)}))


def cmd_jobs_add(a):
    have = {j["job_id"] for j in read_jsonl(a.all)}
    new = read_jsonl(a.new)
    dup = [j["job_id"] for j in new if j["job_id"] in have]
    if dup:
        raise SystemExit(f"duplicate job_ids: {dup[:5]}")
    with open(a.all, "a", encoding="utf-8") as f:
        for j in new:
            f.write(json.dumps(j, ensure_ascii=False) + "\n")
    print(json.dumps({"added": len(new), "total": len(have) + len(new)}))


def cmd_status(a):
    run = Path(a.run)
    jobs = read_jsonl(run / "jobs_all.jsonl")
    rec = []
    for p in (run / "render" / "receipts").glob("worker-*.jsonl"):
        rec += read_jsonl(p)
    gen = [r for r in rec if r.get("status") == "GENERATED"]
    audio_h = sum(r.get("audio_seconds", 0) for r in gen) / 3600
    asr = len(read_jsonl(run / "asr-whisper.jsonl"))
    qc = read_jsonl(run / "qc2" / "qc.jsonl")
    acc = sum(1 for r in qc if r.get("accept"))
    print(json.dumps({"jobs": len(jobs), "rendered": len(gen), "errors": len(rec) - len(gen), "audio_h": round(audio_h, 2),
                      "whisper_done": asr, "judged": len(qc), "accepted": acc}))


ZH_BATCH_LANGS = ("zh", "zh-en", "en")


def guard_problems(jobs, allow=ZH_BATCH_LANGS):
    """Job ids that chain-full.sh must not render: lang outside allow, or an emotion request. Jobs written before the
    lang field (dry runs of 2026-11-22) are zh-batch jobs, inferred as make_jobs did then (pure_en -> en, else zh)."""
    bad = {}
    for j in jobs:
        lang = j.get("lang") or ("en" if j.get("category") == "pure_en" else "zh")
        if lang not in allow:
            bad[j["job_id"]] = f"lang {lang!r}"
        elif "emotion" in j or j.get("category") == "emotion":
            bad[j["job_id"]] = "emotion job"
    return bad


def cmd_guard(a):
    bad = guard_problems(read_jsonl(a.jobs), tuple(a.allow))
    if bad:
        first = sorted(bad.items())[:5]
        raise SystemExit(f"{len(bad)} jobs are not for this chain (QC v1.2, zh/en): {first}")
    print(json.dumps({"guard": "ok", "allow": a.allow}))


def sha_file(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def cmd_master24k(a):
    import numpy as np
    import soundfile as sf
    import soxr
    out = Path(a.out)
    if out.exists():
        raise SystemExit(f"{out} exists; never overwritten")
    x, sr = sf.read(a.inp, dtype="float64", always_2d=True)
    if x.shape[1] != 1:
        raise SystemExit(f"{a.inp}: {x.shape[1]} channels; the master must be mono (no downmix is allowed here)")
    x = x[:, 0]
    tmp = out.with_name(out.name + ".tmp")
    if sr == 24000:                   # already the student's rate: the very same bytes, so the lock hash still matches
        tmp.write_bytes(Path(a.inp).read_bytes())
        y, how, subtype = x, "copied (already 24 kHz)", sf.info(a.inp).subtype
    else:
        y = soxr.resample(x, sr, 24000, quality="VHQ")
        if not np.all(np.isfinite(y)):
            raise SystemExit("resampled master has non-finite samples")
        sf.write(str(tmp), y.astype(np.float32), 24000, subtype="FLOAT", format="WAV")
        how, subtype = "soxr.resample quality VHQ", "FLOAT"
    os.replace(tmp, out)
    print(json.dumps({"in": str(a.inp), "in_sha256": sha_file(a.inp), "in_rate": sr, "in_seconds": round(len(x) / sr, 6),
                      "out": str(out), "out_sha256": sha_file(out), "out_rate": 24000,
                      "out_seconds": round(len(y) / 24000, 6), "out_peak": round(float(np.max(np.abs(y))), 6),
                      "method": how, "subtype": subtype,
                      "soxr": getattr(soxr, "__version__", None), "soundfile": sf.__version__}))


def row_lang(r):
    """A job's or a row's language as make_jobs infers it (no lang field: pure_en -> en, else zh)."""
    return r.get("lang") or ("en" if r.get("category") == "pure_en" else "zh")


def split_by_lang(rows):
    zhen, ja = [], []
    for r in rows:
        (ja if row_lang(r) == "ja" else zhen).append(r)
    return zhen, ja


def write_jsonl(path, rows):
    write_atomic(path, "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows))


def cmd_split_lang(a):
    zhen, ja = split_by_lang(read_jsonl(a.items))
    write_jsonl(a.zhen, zhen)
    write_jsonl(a.ja, ja)
    print(json.dumps({"zhen": len(zhen), "ja": len(ja)}))


def cmd_jobs_lang(a):
    zhen, ja = split_by_lang(read_jsonl(a.jobs))
    write_jsonl(a.zhen, zhen)
    write_jsonl(a.ja, ja)
    print(json.dumps({"zhen": len(zhen), "ja": len(ja)}))


def frontend_changed(rows):
    """Rows whose TTS text under tools/textnorm differs from the lock 1.3.0 front end (zh_numnorm, no lang)."""
    tools = Path(__file__).resolve().parents[2] / "tools"
    if str(tools) not in sys.path:
        sys.path.insert(0, str(tools))
    import textnorm
    import zh_numnorm
    out = []
    for r in rows:
        lang = row_lang(r)
        if lang == "ja":
            continue
        text = r.get("fish_control", r.get("text"))
        if textnorm.normalize(text, lang) != zh_numnorm.normalize(text):
            out.append(r)
    return out


def cmd_frontend_changed(a):
    if Path(a.out).exists():
        raise SystemExit(f"{a.out} exists; never overwritten")
    rows = frontend_changed(read_jsonl(a.corpus))
    write_jsonl(a.out, rows)
    print(json.dumps({"rows": len(rows), "ids": [r.get("id") for r in rows]}, ensure_ascii=False))


def cmd_pack_jobs(a):
    langs = set(a.langs.split())
    drop = {j["job_id"] for p in a.drop for j in read_jsonl(p)}
    keep, why = [], {"lang": 0, "dropped": 0}
    for j in read_jsonl(a.jobs):
        if j["job_id"] in drop or j.get("retry_of") in drop:
            why["dropped"] += 1
        elif row_lang(j) not in langs:
            why["lang"] += 1
        else:
            keep.append(j)
    write_jsonl(a.out, keep)
    print(json.dumps({"kept": len(keep), "left_out": why}))


def subset(rows, n, key):
    """Up to n rows, round robin over key(row) groups in sorted order, from the middle of each group (as chain-full.sh's
    edge-smoke subset), so every group is covered."""
    groups = {}
    for r in sorted(rows, key=lambda r: str(r.get("id") or r.get("job_id"))):
        groups.setdefault(key(r), []).append(r)
    keys, pick, i = sorted(groups), [], 0
    while len(pick) < n and any(groups.values()):
        g = groups[keys[i % len(keys)]]
        i += 1
        if g:
            pick.append(g.pop(len(g) // 2))
    return pick


def cmd_subset(a):
    rows = read_jsonl(a.inp)
    key = (lambda r: (r.get("set"), row_lang(r))) if a.by == "set-lang" else (lambda r: (r.get("split"), r.get("teacher_ref")))
    pick = subset(rows, a.n, key)
    write_jsonl(a.out, pick)
    print(json.dumps({"in": len(rows), "out": len(pick)}))


def cmd_base_items(a):
    """QC items of base_ja_probe.py renders: GENERATED receipts whose FLAC is there, the job's text and lang ja."""
    jobs = {j["job_id"]: j for j in read_jsonl(a.jobs)}
    items = []
    for r in read_jsonl(Path(a.render) / "receipts" / "worker-00.jsonl"):
        p = Path(a.render) / "audio" / str(r.get("file"))
        if r.get("status") == "GENERATED" and r.get("job_id") in jobs and p.is_file():
            items.append({"job_id": r["job_id"], "path": str(p), "text": jobs[r["job_id"]]["text"], "lang": "ja"})
    write_jsonl(a.out, items)
    print(json.dumps({"items": len(items), "jobs": len(jobs)}))


BASE_REF = "d11-master"
C1_MODES = ("composite", "composite-last", "ref", "keep")


def ja_clip_parts(refs, ref):
    """The Japanese part(s) of JA_REF: a single clip itself; a composite [d11-master, clip...] without the master."""
    parts = refs[ref].get("parts")
    if not parts:
        return [ref]
    return parts[1:] if parts[0] == BASE_REF else list(parts)


def ja_ref_map(cmap, ja_map, ref):
    """The run's control map for a Japanese teacher reference (2026-11-27): the control layer plus the entries of
    ja_map (single Japanese clips with their prompt_text, and composites), plus two derived composites per other single
    style reference R of the layer (the c1 tiers): "<ref>@<R>" = [R, the Japanese part(s) of ref] (style reference
    first; ja-ref-jobs --c1 composite) and "<ref>@<R>.last" = [the Japanese part(s), R] (style reference last, next to
    the text; --c1 composite-last). Entries the layer already has must be identical."""
    out = json.loads(json.dumps(cmap))
    refs = out["references"]
    for name, e in ja_map["references"].items():
        if name in refs and refs[name] != e:
            raise SystemExit(f"{name}: the Japanese map's entry differs from the control layer's")
        refs[name] = e
    if ref not in refs:
        raise SystemExit(f"JA_REF {ref!r} is not in the Japanese map")
    tail = ja_clip_parts(refs, ref)
    for r in sorted(n for n, e in cmap["references"].items() if "parts" not in e and n != BASE_REF):
        refs[f"{ref}@{r}"] = {"parts": [r] + tail, "derived_from": ref}
        refs[f"{ref}@{r}.last"] = {"parts": tail + [r], "derived_from": ref}
    out["id"] = f"{cmap.get('id', 'control')}+{ref}"
    return out


def ja_ref_jobs(jobs, cmap, ref, c1):
    """Japanese jobs with fish_ref, the reference(s) Fish gets (teacher_render.py); teacher_ref stays the control
    layer's style reference, which QC, the style meter and the packer read. A d11-master row gets ref. A styled row
    (another teacher_ref R) by c1: composite = "<ref>@<R>" (its style reference, then the Japanese clip),
    composite-last = "<ref>@<R>.last" (the Japanese clip, then its style reference), ref = ref as for d11 rows (the
    style reference dropped), keep = no fish_ref (its Chinese style reference alone, as before). Other languages pass
    unchanged."""
    if c1 not in C1_MODES:
        raise SystemExit(f"--c1 must be one of {C1_MODES}")
    refs = cmap["references"]
    out = []
    for j in jobs:
        j = dict(j)
        if j.get("lang") == "ja":
            tref = j.get("teacher_ref")
            if tref not in refs or "parts" in refs[tref]:
                raise SystemExit(f"{j['job_id']}: teacher_ref {tref!r} is not a single reference of the control layer")
            if tref == BASE_REF or c1 == "ref":
                j["fish_ref"] = ref
            elif c1 == "composite":
                j["fish_ref"] = f"{ref}@{tref}"
            elif c1 == "composite-last":
                j["fish_ref"] = f"{ref}@{tref}.last"
            if j.get("fish_ref") is not None and j["fish_ref"] not in refs:
                raise SystemExit(f"{j['job_id']}: fish_ref {j['fish_ref']!r} is not in the run's control map")
        out.append(j)
    return out


def cmd_ja_ref_map(a):
    cmap = json.loads(Path(a.cmap).read_text(encoding="utf-8"))
    ja = json.loads(Path(a.ja_map).read_text(encoding="utf-8"))
    write_atomic(a.out, json.dumps(ja_ref_map(cmap, ja, a.ref), ensure_ascii=False, indent=1))
    print(json.dumps({"ref": a.ref, "references": len(json.loads(Path(a.out).read_text(encoding="utf-8"))["references"])}))


def cmd_ja_ref_jobs(a):
    cmap = json.loads(Path(a.cmap).read_text(encoding="utf-8"))
    rows = ja_ref_jobs(read_jsonl(a.jobs), cmap, a.ref, a.c1)
    write_jsonl(a.out, rows)
    import collections
    print(json.dumps({"jobs": len(rows), "fish_ref": dict(collections.Counter(r.get("fish_ref") for r in rows))}))


ROUND_FILES = ("jobs.jsonl", "t0", "inputs.txt", "qc2", "labels.jsonl", "labels-zh.jsonl", "labels-ja.jsonl",
               "meter-report-zh.json", "meter-report-ja.json", "render.finished",
               # the job lists the round built, so the next round can build its own from another corpus file (the
               # Japanese c1 rows after the d11 rows, say); jobs-add still refuses a job id jobs_all.jsonl has
               "corpus-zh-rerender.jsonl", "jobs-zh-rerender.jsonl", "jobs-zh-add.jsonl", "jobs-ja-full.jsonl",
               "jobs-ja-ref.jsonl", "ja-ref-c1.txt")
ROUND_GLOBS = ("retry-*.jsonl", "qc1-*-*", "qc2-*-*", "meter-zh-*.jsonl", "meter-ja-*.jsonl")
ROUND_STAMPS = ("inputs", "render-main", "judge-main", "labels-zh", "labels-ja", "labels",
                "zh-rerender-rows", "zh-rerender-jobs", "zh-add-jobs", "ja-jobs", "ja-ref-jobs")


def round_paths(run):
    """The files and stamps of one render round, relative to the run folder (see cmd_next_round)."""
    names = [n for n in ROUND_FILES if (run / n).exists()]
    names += sorted({p.name for g in ROUND_GLOBS for p in run.glob(g)})
    stamps = [n for n in ROUND_STAMPS if (run / "stamps" / n).exists()]
    stamps += sorted(p.name for p in (run / "stamps").glob("judge-r*"))
    return names + ["stamps/" + n for n in stamps]


def cmd_next_round(a):
    """Move the finished render round aside into <run>/round-<tag>/ (nothing is deleted): its job list, retry lists,
    start time (a new render window), inputs record (the next round's inputs are checked and hashed again), the judge
    and meter outputs of every tag, qc2/, the labels and the stamps of those steps. The chain run again in the same
    folder (DO_ZH_RERENDER=0, DO_ZH_ADD=0, DO_JA=1, say) then builds a new jobs.jsonl from what is switched on (jobs-add
    appends it to jobs_all.jsonl and refuses job ids it already has), renders only those jobs, judges every language
    again from the same engine outputs (an earlier clip keeps its verdict), retries only lineages still at the previous
    attempt and refits the labels. jobs_all.jsonl, render/, qcwork/, items, the ASR, feature, voice and SPK-01 files
    and the meter-ja.json fit stay. The meter outputs (meter-zh-r2.jsonl, say) must go too: the labels step takes the
    last one by name, which could otherwise be the first round's."""
    run = Path(a.run)
    if not (run / "stamps" / "render-main").exists():
        raise SystemExit("no finished render round here (stamps/render-main missing)")
    if not (run / "stamps" / "labels").exists():
        raise SystemExit("the round has not reached its labels (stamps/labels missing); finish it first")
    dest = run / f"round-{a.tag}"
    if dest.exists():
        raise SystemExit(f"{dest} exists; give another --tag")
    moved = round_paths(run)
    (dest / "stamps").mkdir(parents=True)
    for rel in moved:
        os.replace(run / rel, dest / rel)
    write_atomic(dest / "MOVED.json", json.dumps({"tag": a.tag, "moved": moved}, indent=1))
    print(json.dumps({"round": a.tag, "moved": len(moved)}))


def main(argv=None):
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("ja-ref-map"); s.add_argument("--cmap", required=True); s.add_argument("--ja-map", required=True)
    s.add_argument("--ref", required=True); s.add_argument("--out", required=True)
    s = sub.add_parser("ja-ref-jobs"); s.add_argument("--jobs", required=True); s.add_argument("--cmap", required=True)
    s.add_argument("--ref", required=True); s.add_argument("--out", required=True)
    s.add_argument("--c1", required=True, choices=C1_MODES)
    s = sub.add_parser("next-round"); s.add_argument("--run", required=True); s.add_argument("--tag", required=True)
    s = sub.add_parser("shard"); s.add_argument("--items", required=True); s.add_argument("--out-dir", required=True)
    s.add_argument("--k", type=int, required=True)
    s = sub.add_parser("spk-new"); s.add_argument("--audio", required=True); s.add_argument("--spk", required=True)
    s.add_argument("--link-dir", required=True)
    s = sub.add_parser("spk-merge"); s.add_argument("--out", required=True); s.add_argument("inputs", nargs="+")
    s = sub.add_parser("cat"); s.add_argument("--out", required=True); s.add_argument("inputs", nargs="+")
    s = sub.add_parser("jobs-add"); s.add_argument("--all", required=True); s.add_argument("--new", required=True)
    s = sub.add_parser("status"); s.add_argument("--run", required=True)
    s = sub.add_parser("guard"); s.add_argument("--jobs", required=True)
    s.add_argument("--allow", nargs="+", default=list(ZH_BATCH_LANGS))
    s = sub.add_parser("master24k"); s.add_argument("--in", dest="inp", required=True); s.add_argument("--out", required=True)
    s = sub.add_parser("split-lang"); s.add_argument("--items", required=True); s.add_argument("--zhen", required=True)
    s.add_argument("--ja", required=True)
    s = sub.add_parser("jobs-lang"); s.add_argument("--jobs", required=True); s.add_argument("--zhen", required=True)
    s.add_argument("--ja", required=True)
    s = sub.add_parser("frontend-changed"); s.add_argument("--corpus", required=True); s.add_argument("--out", required=True)
    s = sub.add_parser("pack-jobs"); s.add_argument("--jobs", required=True); s.add_argument("--langs", required=True)
    s.add_argument("--drop", nargs="*", default=[]); s.add_argument("--out", required=True)
    s = sub.add_parser("base-items"); s.add_argument("--render", required=True); s.add_argument("--jobs", required=True)
    s.add_argument("--out", required=True)
    s = sub.add_parser("subset"); s.add_argument("--in", dest="inp", required=True); s.add_argument("--out", required=True)
    s.add_argument("--n", type=int, required=True); s.add_argument("--by", choices=("split-ref", "set-lang"), default="split-ref")
    a = ap.parse_args(argv)
    {"shard": cmd_shard, "spk-new": cmd_spk_new, "spk-merge": cmd_spk_merge, "cat": cmd_cat,
     "jobs-add": cmd_jobs_add, "status": cmd_status, "guard": cmd_guard, "master24k": cmd_master24k,
     "split-lang": cmd_split_lang, "jobs-lang": cmd_jobs_lang, "frontend-changed": cmd_frontend_changed,
     "pack-jobs": cmd_pack_jobs, "base-items": cmd_base_items, "subset": cmd_subset,
     "ja-ref-map": cmd_ja_ref_map, "ja-ref-jobs": cmd_ja_ref_jobs, "next-round": cmd_next_round}[a.cmd](a)
    return 0


if __name__ == "__main__":
    sys.exit(main())
