"""Route B of the tier test r2: tier reference candidates derived from the locked VD-D1 voice.

User 2026-11-22: derive or pick short tier references from the same locked voice (late-night very soft, d11 daily,
curious slightly bright, low-energy tired); each must pass a speaker-encoder same-person check against d11.
Here: the d11 text rendered by Qwen3-TTS-12Hz-1.7B-VoiceDesign with the D1 description plus a tier modifier,
several seeds per tier, one call per render, text via zh_numnorm. Selection happens later (select_refs.py) after
the SPK-01 cosines are computed, so this script never decides which candidate wins.

usage (edge, booked window): python tier_refs.py --vd DIR --master-meta JSON --out DIR
"""
import argparse
import hashlib
import json
import os
import random
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(HERE / "tools"))
sys.path.insert(0, str(HERE))
from zh_numnorm import normalize  # noqa: E402
from render_candidates import frames_cap, text_units  # noqa: E402

MODIFIERS = {   # appended to the D1 description; none uses whisper, breathy or excited wording
    "late_night_low": "这一句说得更轻、更慢，声音压得很低，像怕吵醒别人，但仍是正常发声，不是耳语。",
    "curious_light": "这一句带一点好奇，语调稍微上扬、轻快一些，音色亮一点点，但不喊、不夸张。",
    "tired_flat": "这一句有点累，没什么力气，语调平、起伏小，说得慢一点。",
}
SEEDS = tuple(range(101, 109))


def sha_file(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def main():
    ap = argparse.ArgumentParser()
    for k in ("--vd", "--master-meta", "--out"):
        ap.add_argument(k, required=True)
    a = ap.parse_args()
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["TRANSFORMERS_OFFLINE"] = "1"
    import numpy as np
    import soundfile as sf
    import torch
    from qwen_tts import Qwen3TTSModel

    cand = json.loads((HERE / "candidates.json").read_text(encoding="utf-8"))
    m = cand["models"]["qwen3-tts-1.7b-voicedesign"]
    for name, info in m["weights"].items():
        if sha_file(Path(a.vd) / name) != info["sha256"]:
            raise SystemExit(f"VoiceDesign weights hash mismatch: {name}")
    lock_text = (HERE / "voice_profile.lock").read_text(encoding="utf-8")
    d1 = cand["design_descriptions"]["D1"]["zh"]
    if d1 not in lock_text:
        raise SystemExit("D1 description differs from the lock")
    meta = json.loads(Path(a.master_meta).read_text(encoding="utf-8"))
    text = normalize(meta["text"])
    cap, _ = frames_cap(text_units(text), cand["max_new_tokens_policy"])
    sampling = {k: v for k, v in cand["sampling"]["qwen_default"].items() if k != "source"}
    out = Path(a.out)
    (out / "raw").mkdir(parents=True, exist_ok=False)
    model = Qwen3TTSModel.from_pretrained(a.vd, device_map="cuda:0", dtype=torch.bfloat16, attn_implementation="sdpa",
                                          local_files_only=True)
    receipt = {"schema": "galatea.voice-aesthetics.tier-refs/1", "lock_sha256": sha_file(HERE / "voice_profile.lock"),
               "script_sha256": sha_file(Path(__file__)), "master_line": meta["line"], "text": text, "cap": cap,
               "sampling": sampling, "description_D1": d1, "modifiers": MODIFIERS, "seeds": list(SEEDS), "jobs": []}
    for tier, mod in MODIFIERS.items():
        instruct = d1 + mod
        for seed in SEEDS:
            random.seed(seed); np.random.seed(seed); torch.manual_seed(seed); torch.cuda.manual_seed_all(seed)
            t1 = time.time()
            wavs, sr = model.generate_voice_design(text=text, language="Chinese", instruct=instruct, non_streaming_mode=True,
                                                   max_new_tokens=cap, **sampling)
            wave = np.asarray(wavs[0], dtype="float32")
            p = out / "raw" / f"{tier}-s{seed}.wav"
            sf.write(p, wave, sr, subtype="FLOAT")
            frames = round(len(wave) / 1920)
            receipt["jobs"].append({"tier": tier, "seed": seed, "file": p.name, "wav_sha256": sha_file(p),
                                    "instruct_sha256": hashlib.sha256(instruct.encode("utf-8")).hexdigest(),
                                    "seconds": round(time.time() - t1, 2), "audio_seconds": round(len(wave) / sr, 2),
                                    "cap_hit_inferred": frames >= cap - 1})
    receipt["peak_allocated_gib"] = round(torch.cuda.max_memory_allocated() / 2**30, 2)
    (out / "receipt.json").write_text(json.dumps(receipt, ensure_ascii=False, indent=1), encoding="utf-8")
    print("DONE", len(receipt["jobs"]), "tier reference candidates")


if __name__ == "__main__":
    main()
