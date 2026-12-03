"""Listening packs for the edge pilot (G7 calibration): what QC kept, what it threw away, and whether the style meter's
labels match the ears. Deterministic choice (fixed seed); every pack has a track index with job, reference, text,
verdict and coordinates, so the listener can say which track sounds wrong.

  p1-refs     per teacher reference, 6 accepted clips (d11 -> late night -> curious -> tired)
  p2-pairs    up to 6 same-text groups, each played d11 -> late night -> curious -> tired (accepted clips, seed 17 first)
  p3-axes     per style axis, the 3 lowest then the 3 highest accepted clips
  p4-rejects  up to 16 rejected clips with audio, round robin over the first reject reason
  p5-terms    the 10 lowest teacher-forced English-word scores among generated clips, accepted or not
  p6-term-only  up to 12 clips rejected for nothing but Q-TERM, round robin over the missed word: mispronounced
              (keep rejecting) or a word the recognisers do not know (candidate for TERM_ASR_ALLOWLIST)?

usage: python pilot_pack.py --jobs JSONL --qc QC.jsonl --meter METER.jsonl --render DIR --out DIR [--seed 17]
"""
import argparse
import collections
import json
import random
import sys
from pathlib import Path

VA = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(VA / "tools"))
from tier_measure import playlist  # noqa: E402

REF_ORDER = ("d11-master", "c1-late_night_low", "c1-curious_light", "c1-tired_flat")
AXES = ("energy", "pace_relax", "breath_close", "brightness")
REF_ZH = {"d11-master": "日常 d11", "c1-late_night_low": "深夜 C", "c1-curious_light": "好奇 C", "c1-tired_flat": "倦怠 C"}


def read_jsonl(p):
    return [json.loads(l) for l in Path(p).read_text(encoding="utf-8").splitlines() if l.strip()]


def round_robin(groups, n, rnd):
    picked, queues = [], {g: rnd.sample(v, len(v)) for g, v in sorted(groups.items())}
    while len(picked) < n and any(queues.values()):
        for g in list(queues):
            if queues[g] and len(picked) < n:
                picked.append(queues[g].pop())
    return picked


def choose(jobs, qc, meter, seed, files):
    rnd = random.Random(seed)
    acc = [k for k, q in qc.items() if q["accept"] and meter.get(k, {}).get("status") == "OK" and k in files]
    packs = {}
    by_ref = collections.defaultdict(list)
    for k in sorted(acc):
        by_ref[jobs[k]["teacher_ref"]].append(k)
    packs["p1-refs"] = [k for ref in REF_ORDER for k in rnd.sample(by_ref[ref], min(6, len(by_ref[ref])))]
    groups = collections.defaultdict(dict)
    for k in sorted(acc, key=lambda k: (jobs[k]["seed"] != 17, k)):
        g = jobs[k].get("pair_group")
        if g:
            groups[g].setdefault(jobs[k]["teacher_ref"], k)
    full = sorted(g for g, d in groups.items() if REF_ORDER[0] in d and sum(r in d for r in REF_ORDER[1:]) >= 2)
    packs["p2-pairs"] = [groups[g][r] for g in rnd.sample(full, min(6, len(full))) for r in REF_ORDER if r in groups[g]]
    axes = []
    for i in range(len(AXES)):
        s = sorted((k for k in acc if meter[k]["coords"][i] is not None), key=lambda k: (meter[k]["coords"][i], k))
        axes += s[:3] + s[-3:][::-1] if len(s) >= 6 else s
    packs["p3-axes"] = axes
    rej = collections.defaultdict(list)
    for k, q in sorted(qc.items()):
        if not q["accept"] and q["reject"] and k in files:
            rej[q["reject"][0].split(":")[0] if q["reject"][0].startswith("HARD") else q["reject"][0]].append(k)
    packs["p4-rejects"] = round_robin(rej, 16, rnd)
    scored = [k for k, q in qc.items() if q.get("term_min_logprob") and k in files]
    packs["p5-terms"] = sorted(scored, key=lambda k: (qc[k]["term_min_logprob"]["logprob"], k))[:10]
    term_only = collections.defaultdict(list)
    for k, q in sorted(qc.items()):
        if q["reject"] == ["Q-TERM"] and k in files:
            term_only[q["terms_missed"][0]].append(k)
    packs["p6-term-only"] = round_robin(term_only, 12, rnd)
    return packs


def main(argv=None):
    ap = argparse.ArgumentParser()
    for k in ("--jobs", "--qc", "--meter", "--render", "--out"):
        ap.add_argument(k, required=True)
    ap.add_argument("--seed", type=int, default=17)
    ap.add_argument("--no-audio", action="store_true", help="index only (dry runs without ffmpeg)")
    a = ap.parse_args(argv)
    jobs = {j["job_id"]: j for j in read_jsonl(a.jobs)}
    qc = {q["job_id"]: q for q in read_jsonl(a.qc)}
    meter = {m["job_id"]: m for m in read_jsonl(a.meter)}
    files = {}
    for p in sorted((Path(a.render) / "receipts").glob("worker-*.jsonl")):
        for r in read_jsonl(p):
            if r.get("status") == "GENERATED":
                files[r["job_id"]] = Path(a.render) / "audio" / r["file"]
    packs = choose(jobs, qc, meter, a.seed, files)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=False)
    index, lines = {}, ["试点听评包（种子固定，不挑）。每轨：参考、文本、判定、坐标 [能量, 松弛, 近讲, 明亮]。", ""]
    for name, keys in packs.items():
        keys = [k for k in keys if k in files]
        tracks = []
        for i, k in enumerate(keys, 1):
            q, m = qc[k], meter.get(k, {})
            tracks.append({"track": i, "job_id": k, "teacher_ref": jobs[k]["teacher_ref"], "text": jobs[k]["content"],
                           "accept": q["accept"], "reject": q["reject"], "flag": q["flag"], "coords": m.get("coords"),
                           "term_min_logprob": q.get("term_min_logprob"), "terms_missed": q.get("terms_missed")})
        entry = {"tracks": tracks}
        if keys and not a.no_audio:
            group_of = [jobs[k].get("pair_group") if name == "p2-pairs" else jobs[k]["teacher_ref"] for k in keys]
            gaps = [2.0 if name in ("p1-refs", "p2-pairs") and group_of[i] != group_of[i + 1] else 1.0
                    for i in range(len(keys) - 1)]
            entry["mp3_sha256"] = playlist(out / f"{name}.mp3", [files[k] for k in keys], out / "work" / name, gaps)
        index[name] = entry
        lines.append(f"== {name}（{len(tracks)} 轨）")
        for t in tracks:
            verdict = "收" if t["accept"] else "拒 " + ",".join(t["reject"])
            co = "" if t["coords"] is None else " [" + ", ".join("  —  " if c is None else f"{c:+.2f}" for c in t["coords"]) + "]"
            tm = f" 词分 {t['term_min_logprob']['word']} {t['term_min_logprob']['logprob']}" if t["term_min_logprob"] else ""
            miss = f" 没听到 {','.join(t['terms_missed'])}" if t["terms_missed"] else ""
            lines.append(f"{t['track']:>2}. {REF_ZH.get(t['teacher_ref'], t['teacher_ref'])}｜{t['text']}｜{verdict}{co}{tm}{miss}")
        lines.append("")
    (out / "pack-index.json").write_text(json.dumps(index, ensure_ascii=False, indent=1), encoding="utf-8")
    (out / "pack-index.zh-CN.txt").write_text("\n".join(lines), encoding="utf-8")
    print(json.dumps({k: len(v["tracks"]) for k, v in index.items()}))
    return 0


if __name__ == "__main__":
    sys.exit(main())
