"""Render the blind-listening pack for three finalist arms and assemble loudness-matched, label-blinded audio.

Phase A only (no event tags). One whole line per generate call (lock R1/R4). Each line uses the arm's own
speaker/instruct or description and the pinned sampling defaults, with seed_all(seed) before every call.
Lines: timbre preflight-10 (with the decisive e16) + the 16 blind_pick lines + the 8-line long listen.
Outputs: per-line WAVs, per-candidate playlists (MP3), an e16-only comparison, and a separate sealed key.

usage (edge, booked window): python blind_pack.py --arms ARM1 ARM2 ARM3 --weights KEY=DIR ... --out DIR [--seed 17]
"""
import argparse
import hashlib
import json
import os
import random
import secrets
import subprocess
import sys
import time
from pathlib import Path

os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TRANSFORMERS_OFFLINE"] = "1"

HERE = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(HERE))
from render_candidates import frames_cap, sha256_text, text_units  # noqa: E402

GAP_S = 0.8
TARGET_LUFS = -24.0
TRUE_PEAK = -2.0


def sha256_file(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def ffmpeg(*args):
    subprocess.run(["ffmpeg", "-hide_banner", "-loglevel", "error", "-y", *args], check=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--arms", nargs=3, required=True)
    ap.add_argument("--weights", nargs="+", required=True, help="model_key=dir")
    ap.add_argument("--out", required=True)
    ap.add_argument("--seed", type=int, default=17)
    a = ap.parse_args()

    import numpy as np
    import soundfile as sf
    import torch
    from qwen_tts import Qwen3TTSModel

    cand = json.loads((HERE / "candidates.json").read_text(encoding="utf-8"))
    rows = {json.loads(l)["id"]: json.loads(l) for l in (HERE / "corpus/natural-flow.zh-CN.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()}
    pre = [e["id"] for e in json.loads((HERE / "corpus/preflight-10.json").read_text(encoding="utf-8"))["entries"]]
    ls = json.loads((HERE / "corpus/listening-set.json").read_text(encoding="utf-8"))
    core = ["e16"] + [i for i in pre if i != "e16"] + ls["blind_pick"]["ids"]
    longl = ls["long_listen"]["ids"]
    lines = core + longl
    arms = {x["id"]: x for x in cand["arms"]}
    weights = dict(w.split("=", 1) for w in a.weights)
    sampling = {k: v for k, v in cand["sampling"]["qwen_default"].items() if k != "source"}
    policy = cand["max_new_tokens_policy"]
    lock_sha = sha256_file(HERE / "voice_profile.lock")

    out = Path(a.out)
    (out / "raw").mkdir(parents=True, exist_ok=False)
    receipt = {"schema": "galatea.voice-aesthetics.blind-pack/1", "event_phase": "A", "lock_sha256": lock_sha,
               "candidates_sha256": sha256_file(HERE / "candidates.json"), "seed": a.seed, "arms": a.arms,
               "lines": lines, "started": time.time(), "jobs": []}

    def seed_all(s):
        random.seed(s)
        np.random.seed(s)
        torch.manual_seed(s)
        torch.cuda.manual_seed_all(s)

    by_model = {}
    for arm_id in a.arms:
        by_model.setdefault(arms[arm_id]["model"], []).append(arm_id)
    for model_key, arm_ids in by_model.items():
        model = Qwen3TTSModel.from_pretrained(weights[model_key], device_map="cuda:0", dtype=torch.bfloat16,
                                              attn_implementation=cand["runtime"]["attn_implementation"], local_files_only=True)
        for arm_id in arm_ids:
            arm = arms[arm_id]
            table = "design_descriptions" if arm["call"] == "generate_voice_design" else "instruct_texts"
            instruct = cand[table][arm["instruct"]][arm["instruct_lang"]] if arm.get("instruct") else None
            for lid in lines:
                row = rows[lid]
                cap, _ = frames_cap(text_units(row["text"]), policy)
                kw = dict(text=row["text"], language=cand["language_param_map"][row["lang"]],
                          non_streaming_mode=arm["non_streaming_mode"], max_new_tokens=cap, **sampling)
                seed_all(a.seed)
                t0 = time.time()
                if arm["call"] == "generate_custom_voice":
                    wavs, sr = model.generate_custom_voice(speaker=arm["speaker"], instruct=instruct, **kw)
                else:
                    wavs, sr = model.generate_voice_design(instruct=instruct, **kw)
                dt = time.time() - t0
                p = out / "raw" / f"{arm_id}-{lid}.wav"
                sf.write(p, np.asarray(wavs[0], dtype="float32"), sr, subtype="FLOAT")
                frames = round(len(wavs[0]) / 1920)
                receipt["jobs"].append({"arm": arm_id, "line": lid, "seconds": round(dt, 3), "audio_seconds": round(len(wavs[0]) / sr, 3),
                                        "frames": frames, "cap": cap, "cap_hit": frames >= cap - 1,
                                        "instruct_sha256": sha256_text(instruct) if instruct else None, "wav_sha256": sha256_file(p)})
        del model
        torch.cuda.empty_cache()

    # loudness match every line, then build playlists with 0.8 s gaps (no other processing)
    norm = out / "norm"
    norm.mkdir()
    for p in sorted((out / "raw").glob("*.wav")):
        ffmpeg("-i", str(p), "-af", f"loudnorm=I={TARGET_LUFS}:TP={TRUE_PEAK}:LRA=11", "-ar", "24000", "-ac", "1",
               "-c:a", "pcm_s16le", str(norm / p.name))
    labels = ["A", "B", "C"]
    order = a.arms[:]
    random.Random(secrets.randbits(64)).shuffle(order)
    key = dict(zip(labels, order))
    sil = out / "gap.wav"
    ffmpeg("-f", "lavfi", "-i", f"anullsrc=r=24000:cl=mono", "-t", str(GAP_S), "-c:a", "pcm_s16le", str(sil))

    def playlist(name, items):
        lst = out / f"{name}.txt"
        parts = []
        for it in items:
            parts += [f"file '{it}'", f"file '{sil}'"]
        lst.write_text("\n".join(parts[:-1]) + "\n", encoding="utf-8")
        wav = out / f"{name}.wav"
        ffmpeg("-f", "concat", "-safe", "0", "-i", str(lst), "-c:a", "pcm_s16le", str(wav))
        ffmpeg("-i", str(wav), "-c:a", "libmp3lame", "-b:a", "192k", str(out / f"{name}.mp3"))
        lst.unlink()
        wav.unlink()

    pack = out / "pack"
    pack.mkdir()
    for lab in labels:
        arm_id = key[lab]
        playlist(f"pack/{lab}-core-26", [norm / f"{arm_id}-{lid}.wav" for lid in core])
        playlist(f"pack/{lab}-long-listen", [norm / f"{arm_id}-{lid}.wav" for lid in longl])
    playlist("pack/e16-ABC", [norm / f"{key[lab]}-e16.wav" for lab in labels])
    (out / "SEALED-KEY.json").write_text(json.dumps({"key": key, "note": "do not open before the user's pick"}, indent=1), encoding="utf-8")
    receipt["pack_files"] = {p.name: sha256_file(p) for p in sorted(pack.glob("*.mp3"))}
    receipt["sealed_key_sha256"] = sha256_file(out / "SEALED-KEY.json")
    receipt["finished"] = time.time()
    (out / "receipt.json").write_text(json.dumps(receipt, ensure_ascii=False, indent=1), encoding="utf-8")
    print("DONE", len(receipt["jobs"]), "renders;", "pack:", ", ".join(receipt["pack_files"]))


if __name__ == "__main__":
    main()
