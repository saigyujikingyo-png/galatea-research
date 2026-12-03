"""Japanese pilot R3: render the pilot lines with Qwen3-TTS-12Hz-1.7B-Base through the locked x-vector clone path (her
current live path, language Japanese), so pack C can compare Fish's Japanese with the Base model's (JA-PLAN 5.2).

The clone call is the one tools/xvector_solidify.py used to freeze the x-vector: create_voice_clone_prompt on the
locked master with x_vector_only_mode=True, then generate_voice_clone(language="Japanese"). The text passes
textnorm.normalize(text, "ja"); seeds come from the job; the Base weights are checked against the download receipt.
Edge only, and only after the first H200 student has passed its edge acceptance (user decision 7, 2026-11-26).
--dry-run checks the jobs, the normalised texts and the caps without loading torch, and writes receipts-dry/ only.
A real run resumes (reviews 2026-11-27): a job with a GENERATED receipt whose FLAC still has the receipt's sha256 is not
rendered again; a rerun with other jobs, lock, normalisers, script, candidates.json (sampling and caps), Base weights
or master than the first run's header is refused, so one receipts folder never mixes two setups. A torn last receipt
line (killed while writing) is set aside in worker-00.torn.txt and the file rewritten without it; a take whose FLAC is
gone or changed is rendered again and its new receipt says replaces_invalid_receipt (pilot_ja reads the last one).
Each run's start, skip count and repairs go to worker-00.runs.jsonl.

usage: python base_ja_probe.py --jobs base-ja-jobs.jsonl --out DIR --master WAV --master-meta JSON
                               [--base DIR --download-receipt JSON] [--dry-run]
"""
import argparse
import datetime as dt
import hashlib
import json
import os
import random
import sys
from pathlib import Path

VA = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(VA / "tools"))
sys.path.insert(0, str(VA))
import textnorm  # noqa: E402
from render_candidates import frames_cap, text_units  # noqa: E402

QWEN_FRAME_SAMPLES = 1920
BASE_FILES = ("model.safetensors", "speech_tokenizer/model.safetensors")


def sha_file(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def sha_text(t):
    return hashlib.sha256(t.encode("utf-8")).hexdigest()


def main(argv=None):
    ap = argparse.ArgumentParser()
    for k in ("--jobs", "--out", "--master", "--master-meta"):
        ap.add_argument(k, required=True)
    ap.add_argument("--base")
    ap.add_argument("--download-receipt")
    ap.add_argument("--dry-run", action="store_true")
    a = ap.parse_args(argv)
    jobs = [json.loads(l) for l in Path(a.jobs).read_text(encoding="utf-8").splitlines() if l.strip()]
    if any(j.get("lang") != "ja" or j.get("mode") != "x_vector" for j in jobs):
        raise SystemExit("base_ja_probe renders Japanese x-vector jobs only")
    meta = json.loads(Path(a.master_meta).read_text(encoding="utf-8"))
    if sha_file(a.master) != meta["master_wav_sha256"]:
        raise SystemExit("master wav hash differs from its metadata")
    cand = json.loads((VA / "candidates.json").read_text(encoding="utf-8"))
    policy = cand["max_new_tokens_policy"]
    texts = {j["job_id"]: textnorm.normalize(j["text"], "ja") for j in jobs}
    out = Path(a.out)
    sub = "receipts-dry" if a.dry_run else "receipts"
    (out / sub).mkdir(parents=True, exist_ok=True)
    base_weights = None                               # from the download receipt: the files are hashed again below
    if a.base and a.download_receipt:
        drec = json.loads(Path(a.download_receipt).read_text(encoding="utf-8"))
        base_rec = next((m for m in drec["models"].values() if Path(m["dir"]).resolve() == Path(a.base).resolve()), None)
        if base_rec is None:
            raise SystemExit(f"{a.base} is not in {a.download_receipt}")
        base_weights = {n: base_rec["files"][n]["sha256"] for n in BASE_FILES}
    header = {"jobs_sha256": sha_file(a.jobs), "lock_sha256": sha_file(VA / "voice_profile.lock"),
              "normalizers_sha256_lf": textnorm.module_sha256(), "script_sha256": sha_file(Path(__file__)),
              "candidates_sha256": sha_file(VA / "candidates.json"), "base_weights_sha256": base_weights,
              "master_sha256": meta["master_wav_sha256"], "dry_run": a.dry_run,
              "started_utc": dt.datetime.now(dt.timezone.utc).isoformat()}
    hpath = out / sub / "worker-00.header.json"
    rec_path = out / sub / "worker-00.jsonl"          # the same layout as teacher_render, for the pack
    done, invalid, torn = set(), set(), None
    if not a.dry_run and hpath.exists():              # resume: same setup only, finished takes kept
        first = json.loads(hpath.read_text(encoding="utf-8"))
        diff = [k for k in header if k not in ("started_utc",) and first.get(k) != header[k]]
        if diff:
            raise SystemExit(f"{hpath}: this run differs from the first one in {diff}; use a new --out")
        lines = rec_path.read_text(encoding="utf-8").splitlines() if rec_path.exists() else []
        kept = []
        for i, line in enumerate(lines):
            try:
                r = json.loads(line)
            except json.JSONDecodeError:
                if i != len(lines) - 1:
                    raise SystemExit(f"{rec_path}: line {i + 1} is not JSON; only a torn last line is repaired")
                torn = line                           # killed while writing it: set aside, rewrite the file without it
                continue
            kept.append(line)
            p = out / "audio" / str(r.get("file"))
            if r.get("status") == "GENERATED" and p.is_file() and sha_file(p) == r.get("sha256"):
                done.add(r["job_id"])
            elif r.get("status") == "GENERATED":
                invalid.add(r["job_id"])              # FLAC gone or changed: rendered again, marked as a replacement
        invalid -= done
        if torn is not None:
            with open(out / sub / "worker-00.torn.txt", "a", encoding="utf-8") as f:
                f.write(torn + "\n")
            tmp = rec_path.with_name(rec_path.name + ".tmp")
            tmp.write_text("".join(l + "\n" for l in kept), encoding="utf-8")
            os.replace(tmp, rec_path)
    else:                                             # a first real run, or any dry run (receipts-dry is rewritten)
        hpath.write_text(json.dumps(header, indent=1), encoding="utf-8")
    if not a.dry_run:
        with open(out / sub / "worker-00.runs.jsonl", "a", encoding="utf-8") as f:
            f.write(json.dumps({"started_utc": header["started_utc"], "jobs": len(jobs), "already_done": len(done),
                                "invalid_receipts": sorted(invalid), "torn_last_line": torn is not None}) + "\n")
    if a.dry_run:
        with open(rec_path, "w", encoding="utf-8") as f:
            for j in jobs:
                cap, _ = frames_cap(text_units(texts[j["job_id"]]), policy)
                f.write(json.dumps({"job_id": j["job_id"], "dry_run": True, "rendered_text_sha256": sha_text(texts[j["job_id"]]),
                                    "cap": cap, "language": "Japanese"}, ensure_ascii=False) + "\n")
        print("DRY", len(jobs))
        return 0
    if not (a.base and a.download_receipt):
        raise SystemExit("--base and --download-receipt are required for a real render")
    import numpy as np
    import soundfile as sf
    import torch
    from qwen_tts import Qwen3TTSModel
    for name in BASE_FILES:
        if sha_file(Path(a.base) / name) != base_weights[name]:
            raise SystemExit(f"Base weights changed since download: {name}")
    sampling = {k: v for k, v in cand["sampling"]["qwen_default"].items() if k != "source"}
    model = Qwen3TTSModel.from_pretrained(a.base, device_map="cuda:0", dtype=torch.bfloat16, attn_implementation="sdpa",
                                          local_files_only=True)
    w, sr0 = sf.read(a.master, dtype="float32")
    prompt = model.create_voice_clone_prompt(ref_audio=(w, sr0), x_vector_only_mode=True)
    (out / "audio").mkdir(exist_ok=True)
    with open(rec_path, "a", encoding="utf-8") as f:
        for j in jobs:
            if j["job_id"] in done:
                continue
            text = texts[j["job_id"]]
            cap, _ = frames_cap(text_units(text), policy)
            s = int(j["seed"])
            random.seed(s); np.random.seed(s); torch.manual_seed(s); torch.cuda.manual_seed_all(s)
            wavs, sr = model.generate_voice_clone(text=text, language="Japanese", voice_clone_prompt=prompt,
                                                  max_new_tokens=cap, **sampling)
            wave = np.asarray(wavs[0], dtype="float32")
            p = out / "audio" / f"{j['job_id']}.flac"
            sf.write(p, np.clip(wave, -1, 1), sr, format="FLAC", subtype="PCM_24")
            frames = round(len(wave) / QWEN_FRAME_SAMPLES)
            f.write(json.dumps({"job_id": j["job_id"], "status": "GENERATED", "seed": s, "rendered_text_sha256": sha_text(text),
                                "cap": cap, "cap_hit": frames >= cap - 1, "file": p.name, "sha256": sha_file(p),
                                "sample_rate": sr, "audio_seconds": round(len(wave) / sr, 3), "teacher_ref": "base-xvector",
                                "clipped_samples": int(np.sum(np.abs(wave) > 1.0)),
                                **({"replaces_invalid_receipt": True} if j["job_id"] in invalid else {})},
                               ensure_ascii=False) + "\n")
            f.flush()
    print("BASE", len(jobs) - len(done), "rendered,", len(done), "already done; peak GiB",
          round(torch.cuda.max_memory_allocated() / 2**30, 2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
