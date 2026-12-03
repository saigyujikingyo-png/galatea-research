"""Teacher jobs from a control-layer corpus file, and QC items from a finished render.

  jobs   one job per line x seed; job_id = <line id>-s<seed>. The order interleaves the teacher references
         (stride scheduling, lines shuffled within a reference with a fixed seed), so any prefix of the file keeps
         the reference mix of the whole file; teacher_render.py shards by a hash of job_id, so shards keep it too
         in expectation. Lines with the same text and the same reference (control layer c1 maps several anchors to
         d11, and short texts repeat) would be the same draw under the same seed; the k-th copy (k >= 1, ordered
         by line id) gets seeds shifted by 1009*k, so every copy is an independent take.
  items  QC items {job_id, path, text, lang} for every GENERATED receipt of a render output directory; the receipt's
         teacher_ref must equal the job's.
  retry  re-render jobs for takes QC rejected only for retryable reasons (CLOUD-RUN-PLAN 8.7, experimenter 2026-11-26):
         a take whose every reject reason is retryable (misreads, missed terms, numbers, edge silence, speaker drift,
         render validity) gets one new take with a new seed, at most --max-attempts times per original job; hard
         acoustic or style limits (HARD:*) and missing measures are never retried; a lineage with any accepted take
         is never retried. Retry k of job J is J-r<k> with seed + 7919*k.

usage:
  python make_jobs.py jobs  --corpus FILE.ctl-c1.jsonl --seeds 17 29 --out jobs.jsonl [--shuffle-seed 20261126]
  python make_jobs.py items --jobs jobs.jsonl --render DIR --out items.jsonl
  python make_jobs.py retry --jobs jobs_all.jsonl --qc qc.jsonl --attempt K --out retry-K.jsonl [--max-attempts 4]
"""
import argparse
import collections
import hashlib
import json
import random
import sys
from pathlib import Path

VA = Path(__file__).resolve().parents[2]          # research/voice-aesthetics
sys.path.insert(0, str(VA / "tools"))
import textnorm  # noqa: E402
from textnorm import LANGS  # noqa: E402

KEEP = ("anchor", "teacher_ref", "category", "subcat", "pair_group", "family", "split", "toward")
KEEP_IF_PRESENT = ("register", "latin_band", "morae")   # Japanese rows (QC v1.2-ja, style meter v1-ja); absent on zh rows
COPY_SEED_STRIDE = 1009
RETRY_SEED_STRIDE = 7919
RETRYABLE_PREFIXES = ("Q-TERM", "EDGE-01", "Q2:", "Q-NUM", "Q8:spk", "Q1:", "Q-LEAK")   # HARD:*, STYLE:*, Q8:no_spk are not;
# Q-LEAK (QC v1.2-ja: the master's Chinese text leaking into a Japanese take) never occurs on zh or en rows


def retryable(reason):
    return reason.startswith(RETRYABLE_PREFIXES)


def build_retries(jobs, qc_rows, attempt, max_attempts=4):
    """Retry jobs for attempt `attempt` (1-based), plus a summary. jobs: every job so far (originals and retries);
    qc_rows: the latest verdict per job_id. A lineage is retried when none of its takes was accepted and its latest
    judged take was rejected only for retryable reasons."""
    if not 1 <= attempt <= max_attempts:
        raise ValueError(f"attempt {attempt} outside 1..{max_attempts}")
    by_id = {j["job_id"]: j for j in jobs}
    verdict = {r["job_id"]: r for r in qc_rows}
    lineages = collections.defaultdict(list)
    for j in jobs:
        lineages[j.get("retry_of") or j["job_id"]].append(j)
    out, summary = [], collections.Counter()
    reasons = collections.Counter()
    for root_id, takes in lineages.items():
        root = by_id[root_id]
        if any(verdict.get(t["job_id"], {}).get("accept") for t in takes):
            summary["lineage_accepted"] += 1
            continue
        latest = max(takes, key=lambda t: int(t.get("attempt", 0)))
        if int(latest.get("attempt", 0)) != attempt - 1:
            summary["not_at_previous_attempt"] += 1
            continue
        row = verdict.get(latest["job_id"])
        if row is None:
            summary["latest_not_judged"] += 1
            continue
        rej = row.get("reject", [])
        if not rej or not all(retryable(x) for x in rej):
            summary["not_retryable"] += 1
            continue
        new = dict(root)
        new.update(job_id=f"{root_id}-r{attempt}", seed=int(root["seed"]) + RETRY_SEED_STRIDE * attempt,
                   retry_of=root_id, attempt=attempt)
        out.append(new)
        reasons.update(x.split(":")[0] if x.startswith(("Q1:", "EDGE-01:")) else x for x in rej)
        summary["retry"] += 1
    return out, {**summary, "reasons": dict(reasons)}


def read_jsonl(p):
    return [json.loads(l) for l in Path(p).read_text(encoding="utf-8").splitlines() if l.strip()]


def row_lang(r):
    """The row's own lang (Japanese and emotion rows carry one), else the zh-batch inference; anything outside
    textnorm.LANGS is refused here rather than at render time (review 2026-11-27)."""
    lang = r.get("lang") or ("en" if r.get("category") == "pure_en" else "zh")
    if lang not in LANGS:
        raise ValueError(f"{r.get('id')}: lang {lang!r} not in {LANGS}")
    return lang


def job_lang(j):
    """A job's lang for QC items. Jobs written before the lang field are zh-batch jobs; their lang is inferred the way
    build_jobs did then (pure_en -> en), never a silent zh for a ja or unknown value."""
    lang = j.get("lang") or ("en" if j.get("category") == "pure_en" else "zh")
    if lang not in LANGS:
        raise ValueError(f"{j.get('job_id')}: lang {lang!r} not in {LANGS}")
    return lang


def build_jobs(rows, seeds, shuffle_seed):
    by_ref = collections.defaultdict(list)
    copy_no, seen = {}, collections.Counter()
    for r in sorted(rows, key=lambda r: r["id"]):
        if "emotion" in r:
            raise ValueError(f"{r.get('id')}: an emotion row; its jobs come from emo_pilot.py (these jobs would drop "
                             "the emotion request and go through the gentle QC)")
        if "teacher_ref" not in r:
            raise ValueError(f"{r.get('id')}: no teacher_ref; apply a control layer first")
        if not textnorm.has_speech(textnorm.normalize(r["fish_control"], row_lang(r))):
            raise ValueError(f"{r.get('id')}: " + ("nothing left to speak after textnorm (a non-speech sound such as 嘶 "
                                                   "alone waits for a non-speech event marker)"
                                                   if textnorm.has_speech(r["fish_control"]) else "no speech characters at all"))
        key = (r["text"], r["teacher_ref"])
        copy_no[r["id"]] = seen[key]
        seen[key] += 1
        by_ref[r["teacher_ref"]].append(r)
    rnd = random.Random(shuffle_seed)
    queues = {}
    for ref in sorted(by_ref):
        lines = sorted(by_ref[ref], key=lambda r: r["id"])
        rnd.shuffle(lines)
        queues[ref] = collections.deque((r, s + COPY_SEED_STRIDE * copy_no[r["id"]]) for r in lines for s in seeds)
    n = {ref: len(q) for ref, q in queues.items()}
    done = {ref: 0 for ref in queues}
    jobs = []
    while len(jobs) < sum(n.values()):   # stride interleave: the reference furthest behind its share goes next
        ref = min((r for r in queues if queues[r]), key=lambda r: ((done[r] + 0.5) / n[r], r))
        done[ref] += 1
        r, s = queues[ref].popleft()
        lang = row_lang(r)
        jobs.append({"job_id": f"{r['id']}-s{s}", "row_id": r["id"], "seed": int(s), "fish_control": r["fish_control"],
                     "content": r["text"], "lang": lang, "copy_of_text_ref": copy_no[r["id"]], **{k: r.get(k) for k in KEEP},
                     **{k: r[k] for k in KEEP_IF_PRESENT if k in r}})
    return jobs


def main(argv=None):
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("jobs")
    s.add_argument("--corpus", required=True)
    s.add_argument("--seeds", type=int, nargs="+", required=True)
    s.add_argument("--shuffle-seed", type=int, default=20261126)
    s.add_argument("--out", required=True)
    s = sub.add_parser("items")
    for k in ("--jobs", "--render", "--out"):
        s.add_argument(k, required=True)
    s = sub.add_parser("retry")
    for k in ("--jobs", "--qc", "--out"):
        s.add_argument(k, required=True)
    s.add_argument("--attempt", type=int, required=True)
    s.add_argument("--max-attempts", type=int, default=4)
    a = ap.parse_args(argv)
    if a.cmd == "retry":
        if Path(a.out).exists():
            raise SystemExit(f"{a.out} exists; never overwritten")
        retries, summary = build_retries(read_jsonl(a.jobs), read_jsonl(a.qc), a.attempt, a.max_attempts)
        Path(a.out).write_text("".join(json.dumps(j, ensure_ascii=False) + "\n" for j in retries), encoding="utf-8")
        print(json.dumps(summary, ensure_ascii=False))
        return 0
    if a.cmd == "jobs":
        jobs = build_jobs(read_jsonl(a.corpus), a.seeds, a.shuffle_seed)
        body = "".join(json.dumps(j, ensure_ascii=False) + "\n" for j in jobs)
        if Path(a.out).exists():
            raise SystemExit(f"{a.out} exists; never overwritten")
        Path(a.out).write_text(body, encoding="utf-8")
        print(json.dumps({"jobs": len(jobs), "per_reference": dict(collections.Counter(j["teacher_ref"] for j in jobs)),
                          "corpus_sha256": hashlib.sha256(Path(a.corpus).read_bytes()).hexdigest(),
                          "jobs_sha256": hashlib.sha256(body.encode("utf-8")).hexdigest()}, indent=1))
    else:
        jobs = {j["job_id"]: j for j in read_jsonl(a.jobs)}
        render = Path(a.render)
        items = []
        for p in sorted((render / "receipts").glob("worker-*.jsonl")):
            for r in read_jsonl(p):
                if r.get("status") == "GENERATED":
                    j = jobs[r["job_id"]]
                    if j.get("teacher_ref") != r.get("teacher_ref"):
                        raise SystemExit(f"{r['job_id']}: rendered with {r.get('teacher_ref')!r}, job says {j.get('teacher_ref')!r}")
                    items.append({"job_id": r["job_id"], "path": str(render / "audio" / r["file"]), "text": j["content"],
                                  "lang": job_lang(j)})
        Path(a.out).write_text("".join(json.dumps(i, ensure_ascii=False) + "\n" for i in items), encoding="utf-8")
        print("items", len(items))
    return 0


if __name__ == "__main__":
    sys.exit(main())
