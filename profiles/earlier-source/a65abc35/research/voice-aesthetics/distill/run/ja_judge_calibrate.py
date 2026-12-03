"""Agreement of the Japanese QC instruments with the pilot listening (stdlib).

Maps the Japanese pilot pack's tracks (pack-index.json; the C group through key-sealed-C.json, opened after the
listening) to job ids, then compares, on the tracks the listening labelled (labels JSON: problem / ok / lenient_ok),
each instrument's call with the label:
  --judge NAME=JSONL   ja_judge.py output: problem = verdict "problem" (OK and CACHED rows only)
  --qc NAME=JSONL      a QC verdict file (qc_ja judge's qc.jsonl, any version): problem = not accepted
Reports per instrument: on the strict set (problem + ok) and the lenient one (plus lenient_ok) the true and false
calls, recall per error kind (xtalk, omit, misread, number), and the tracks missed or falsely called.

usage: python ja_judge_calibrate.py --pack DIR --labels JSON [--judge NAME=JSONL ...] [--qc NAME=JSONL ...] --out JSON
"""
import argparse
import collections
import json
from pathlib import Path


def read_jsonl(p):
    return [json.loads(l) for l in Path(p).read_text(encoding="utf-8").splitlines() if l.strip()]


def track_map(pack):
    """{track label: job_id}: A1..G8 from pack-index.json, C-fish-N / C-base-N from the C key (pair N)."""
    idx = json.loads((Path(pack) / "pack-index.json").read_text(encoding="utf-8"))
    out = {}
    for g, v in idx.items():
        if not isinstance(v, dict) or "tracks" not in v or g == "C":
            continue
        for t in v["tracks"]:
            if t.get("job_id"):
                out[f"{g}{t['track']}"] = t["job_id"]
    key = json.loads((Path(pack) / "key-sealed-C.json").read_text(encoding="utf-8"))
    for pair, takes in key["C"].items():
        for t in takes:
            out[f"C-{t['source']}-{pair}"] = t["job_id"]
    return out


def calls_from_judge(path):
    rows = {}
    for r in read_jsonl(path):
        if r.get("status") in ("OK", "CACHED") and isinstance(r.get("answer"), dict):
            rows[r["job_id"]] = r["answer"].get("verdict") == "problem"
    return rows


def calls_from_qc(path):
    return {r["job_id"]: not r.get("accept") for r in read_jsonl(path)}


def by_clip(labels, tracks):
    """One label per clip: the same audio can sit in two groups (A12 and F6 are one take); a problem named on any of
    its tracks holds for the clip, so its other tracks leave the ok sets (they were judged on something else)."""
    prob = {t: k for t, k in labels["problem"].items()}
    bad_jobs = {tracks.get(t) for t in prob} - {None}
    keep = lambda ts: [t for t in ts if tracks.get(t) not in bad_jobs]          # noqa: E731
    return dict(labels, problem=prob, ok=keep(labels["ok"]), lenient_ok=keep(labels.get("lenient_ok", [])),
                moved=sorted(t for t in labels["ok"] + labels.get("lenient_ok", []) if tracks.get(t) in bad_jobs))


def agreement(calls, labels, tracks):
    """Counts on the strict and lenient sets, recall by kind, and the disagreeing tracks."""
    labels = by_clip(labels, tracks)
    prob, ok, lenient = labels["problem"], set(labels["ok"]), set(labels.get("lenient_ok", []))
    out = {"ok_tracks_of_problem_clips": labels["moved"]}
    for name, okset in (("strict", ok), ("lenient", ok | lenient)):
        tp = fn = fp = tn = unk = 0
        missed, false_calls = [], []
        kind_hits = collections.Counter()
        kind_all = collections.Counter()
        for t in sorted(prob) + sorted(okset):
            jid = tracks.get(t)
            if jid is None or jid not in calls:
                unk += 1
                continue
            called = calls[jid]
            if t in prob:
                for k in prob[t]:
                    kind_all[k] += 1
                    kind_hits[k] += int(called)
                if called:
                    tp += 1
                else:
                    fn += 1
                    missed.append(t)
            else:
                if called:
                    fp += 1
                    false_calls.append(t)
                else:
                    tn += 1
        out[name] = {"problem_called": tp, "problem_missed": fn, "ok_called": fp, "ok_passed": tn, "no_call": unk,
                     "recall": round(tp / (tp + fn), 3) if tp + fn else None,
                     "false_call_rate": round(fp / (fp + tn), 3) if fp + tn else None,
                     "recall_by_kind": {k: f"{kind_hits[k]}/{kind_all[k]}" for k in sorted(kind_all)},
                     "missed": missed, "false_calls": false_calls}
    return out


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--pack", required=True)
    ap.add_argument("--labels", required=True)
    ap.add_argument("--judge", action="append", default=[])
    ap.add_argument("--qc", action="append", default=[])
    ap.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    tracks = track_map(a.pack)
    labels = json.loads(Path(a.labels).read_text(encoding="utf-8"))
    report = {"labels": a.labels, "tracks_mapped": len(tracks), "instruments": {}}
    for spec, loader in [(s, calls_from_judge) for s in a.judge] + [(s, calls_from_qc) for s in a.qc]:
        name, path = spec.split("=", 1)
        report["instruments"][name] = agreement(loader(path), labels, tracks)
    Path(a.out).write_text(json.dumps(report, ensure_ascii=False, indent=1), encoding="utf-8")
    for name, r in report["instruments"].items():
        s, l = r["strict"], r["lenient"]
        print(f"{name}: strict recall {s['recall']} false-call {s['false_call_rate']} | lenient false-call "
              f"{l['false_call_rate']} | by kind {s['recall_by_kind']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
