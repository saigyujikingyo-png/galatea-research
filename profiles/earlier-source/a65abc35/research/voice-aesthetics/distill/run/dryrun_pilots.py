"""Local dry run of the two extension pilots, end to end without any device or model (stdlib only).

Japanese pilot: pilot_ja jobs (R1 104 + R2 96, R3 40) -> teacher_render --dry-run on the Fish jobs with the c1 control
map layout -> base_ja_probe --dry-run -> synthetic receipts and QC verdicts -> pilot_ja pack --no-audio.
Emotion preflight: emo_pilot jobs (stage 1) -> synthetic stage-1 QC -> stage2 (arm choice, reference arm) ->
teacher_render --dry-run on both stages -> synthetic receipts and QC -> emo_pilot pack --no-audio (60 tracks).
Reference and master files are placeholders with matching hashes; QC verdicts are synthetic (a fixed hash decides
accept or reject), so only the plumbing, the counts and the pack rules are exercised, never audio or QC behaviour.

usage: python dryrun_pilots.py --ja-pilot pilot-ja-40.jsonl --ja-variants pilot-ja-variants.jsonl
                               --emo-seed ../seed/seed-emo.jsonl --emo-tags ../seed/emotion-tags-s2pro.draft.json --out DIR
"""
import argparse
import collections
import hashlib
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import base_ja_probe  # noqa: E402
import emo_pilot  # noqa: E402
import pilot_ja  # noqa: E402
import teacher_render  # noqa: E402

REFS = ("d11-master", "c1-late_night_low", "c1-curious_light", "c1-tired_flat", "n8e-CV-VIV-L3", "n8e-CV-SER-L2")


def read_jsonl(p):
    return [json.loads(l) for l in Path(p).read_text(encoding="utf-8").splitlines() if l.strip()]


def write_jsonl(p, rows):
    Path(p).write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8")


def fixtures(d):
    """Placeholder master, metadata and references with a control map whose hashes match them."""
    d.mkdir(parents=True, exist_ok=True)
    (d / "refs").mkdir(exist_ok=True)
    master = d / "refs" / "master.wav"
    master.write_bytes(b"placeholder-master")
    sha = teacher_render.sha_file(master)
    meta = d / "master.json"
    meta.write_text(json.dumps({"master_wav_sha256": sha, "text": "这本书前半本有点闷，可是到了中间，作者突然换了一种写法，我就停不下来了。"},
                               ensure_ascii=False), encoding="utf-8")
    refs = {"d11-master": {"file": "master.wav", "wav_sha256": sha}}
    for r in REFS[1:]:
        p = d / "refs" / f"{r}.wav"
        p.write_bytes(f"placeholder-{r}".encode())
        refs[r] = {"file": p.name, "wav_sha256": teacher_render.sha_file(p)}
    cmap = d / "control-map.json"
    cmap.write_text(json.dumps({"id": "dry", "references": refs}), encoding="utf-8")
    return master, meta, cmap, d / "refs"


def render_dry(jobs_path, out, master, meta, cmap, refs):
    args = ["--jobs", str(jobs_path), "--out", str(out), "--deadline-utc", "2099-01-01T00:00:00Z", "--fish-weights", "x",
            "--fish-source", "x", "--master", str(master), "--master-meta", str(meta), "--workers", "1", "--worker", "0",
            "--control-map", str(cmap), "--refs-dir", str(refs), "--dry-run"]
    if teacher_render.main(args) != 0:
        raise SystemExit("teacher_render dry run failed")
    return read_jsonl(out / "receipts-dry" / "worker-00.jsonl")


def synth(jobs, render, reject_share=0.2, reasons=("Q2:ter", "Q8:spk", "EVT-03", "EVT-05", "Q-LEAK")):
    """Synthetic GENERATED receipts (empty audio files) and QC verdicts decided by a fixed hash."""
    (render / "receipts").mkdir(parents=True, exist_ok=True)
    (render / "audio").mkdir(exist_ok=True)
    recs, qc = [], []
    for k, j in enumerate(sorted(jobs, key=lambda j: j["job_id"])):
        f = f"{j['job_id']}.flac"
        (render / "audio" / f).write_bytes(b"")
        recs.append({"job_id": j["job_id"], "status": "GENERATED", "file": f, "teacher_ref": j.get("teacher_ref")})
        x = int(hashlib.sha256(j["job_id"].encode()).hexdigest()[:8], 16) / 0xFFFFFFFF
        rej = [] if x >= reject_share else [reasons[k % len(reasons)]]
        row = {"job_id": j["job_id"], "accept": not rej, "reject": rej, "flag": []}
        if rej and rej[0].startswith("Q8"):
            row.update(spk_cos=0.68, spk_floor=0.70)
        if rej and rej[0].startswith("Q2"):
            row.update(ter=0.17, ter_max=0.15)
        qc.append(row)
    write_jsonl(render / "receipts" / "worker-00.jsonl", recs)
    return qc


def run(a):
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=False)
    master, meta, cmap, refs = fixtures(out / "fixtures")
    report = {}
    # ---------------- Japanese pilot
    jd = out / "ja"
    if pilot_ja.main(["jobs", "--pilot", a.ja_pilot, "--variants", a.ja_variants, "--out", str(jd)]) != 0:
        raise SystemExit("pilot_ja jobs failed")
    fish = read_jsonl(jd / "jobs-ja-pilot.jsonl")
    base = read_jsonl(jd / "base-ja-jobs.jsonl")
    dry = render_dry(jd / "jobs-ja-pilot.jsonl", jd / "render-dry", master, meta, cmap, refs)
    if base_ja_probe.main(["--jobs", str(jd / "base-ja-jobs.jsonl"), "--out", str(jd / "base-dry"), "--master", str(master),
                           "--master-meta", str(meta), "--dry-run"]) != 0:
        raise SystemExit("base_ja_probe dry run failed")
    qc = synth(fish, jd / "render") + synth(base, jd / "base-render", reject_share=0.0)
    write_jsonl(jd / "qc.jsonl", qc)
    zh = [{"job_id": f"p1-zh-{c}-{k}", "path": "unused", "category": c, "seconds": 3 + k}
          for c in ("daily_life", "code_mix_work", "explain_breath", "emotional_steady") for k in range(2)]
    write_jsonl(jd / "zh-items.jsonl", zh)
    if pilot_ja.main(["pack", "--jobs", str(jd / "jobs-ja-pilot.jsonl"), "--base-jobs", str(jd / "base-ja-jobs.jsonl"),
                      "--qc", str(jd / "qc.jsonl"), "--render", str(jd / "render"), "--base-render", str(jd / "base-render"),
                      "--zh-items", str(jd / "zh-items.jsonl"), "--out", str(jd / "pack"), "--no-audio"]) != 0:
        raise SystemExit("pilot_ja pack failed")
    idx = json.loads((jd / "pack" / "pack-index.json").read_text(encoding="utf-8"))
    report["ja"] = {"jobs": collections.Counter(j["pilot_group"] for j in fish) | {"R3": len(base)},
                    "teacher_dry_receipts": len(dry), "langs": dict(collections.Counter(r.get("lang") for r in dry)),
                    "pack_tracks": {k: len(v["tracks"]) for k, v in idx.items() if isinstance(v, dict) and "tracks" in v}}
    # ---------------- emotion preflight E1
    ed = out / "emo"
    if emo_pilot.main(["jobs", "--seed-file", a.emo_seed, "--tags", a.emo_tags, "--out", str(ed)]) != 0:
        raise SystemExit("emo_pilot jobs failed")
    s1 = read_jsonl(ed / "jobs-e1-stage1.jsonl")
    qc1 = synth(s1, ed / "render-s1", reject_share=0.15)
    write_jsonl(ed / "qc-stage1.jsonl", qc1)
    if emo_pilot.main(["stage2", "--seed-file", a.emo_seed, "--tags", a.emo_tags, "--jobs", str(ed / "jobs-e1-stage1.jsonl"),
                       "--qc", str(ed / "qc-stage1.jsonl"), "--out", str(ed)]) != 0:
        raise SystemExit("emo_pilot stage2 failed")
    s2 = read_jsonl(ed / "jobs-e1-stage2.jsonl")
    d1 = render_dry(ed / "jobs-e1-stage1.jsonl", ed / "dry-s1", master, meta, cmap, refs)
    d2 = render_dry(ed / "jobs-e1-stage2.jsonl", ed / "dry-s2", master, meta, cmap, refs)
    render = ed / "render"
    qc_all = synth(s1 + s2, render, reject_share=0.15)
    write_jsonl(ed / "qc.jsonl", qc_all)
    if emo_pilot.main(["pack", "--jobs", str(ed / "jobs-e1-stage1.jsonl"), str(ed / "jobs-e1-stage2.jsonl"), "--qc",
                       str(ed / "qc.jsonl"), "--arms", str(ed / "arm-choice.json"), "--render", str(render), "--out",
                       str(ed / "pack"), "--no-audio"]) != 0:
        raise SystemExit("emo_pilot pack failed")
    eidx = json.loads((ed / "pack" / "pack-index.json").read_text(encoding="utf-8"))
    report["emotion"] = {"stage1": len(s1), "stage2": len(s2), "renders": len(s1) + len(s2),
                         "teacher_dry_receipts": len(d1) + len(d2),
                         "negative_controls": sum(1 for j in s1 if j.get("negative_control")),
                         "pack": eidx["sizes"], "pack_total": sum(eidx["sizes"].values())}
    (out / "dryrun-report.json").write_text(json.dumps(report, ensure_ascii=False, indent=1), encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False))
    return report


def main(argv=None):
    ap = argparse.ArgumentParser()
    for k in ("--ja-pilot", "--ja-variants", "--emo-seed", "--emo-tags", "--out"):
        ap.add_argument(k, required=True)
    run(ap.parse_args(argv))
    return 0


if __name__ == "__main__":
    sys.exit(main())
