"""Freeze VD-D1's timbre as a fixed x-vector taken from the locked reference master, then check the Base clone path.

The user approved (2026-11-22) downloading Qwen3-TTS-12Hz-1.7B-Base to freeze the VoiceDesign D1 x-vector. VoiceDesign
re-designs the voice on every call; after this step her live and test speech uses the Base clone path from fixed bytes.

Runs on the edge in a booked window (tts-local venv, GPU):
1. verify the master bytes against its metadata, and the Base weights against the server hashes in the download receipt;
2. extract the speaker x-vector twice (determinism check) and save it as float32 .npy plus its sha256;
3. render the 10 timbre-preflight lines (e16 first) through the Base clone path, one call per line, seed 17, in two modes:
   XV = x-vector only (the solidified path) and ICL = master audio plus its normalised text;
4. embed every render, the VD-D1 blind-pack renders and the Fish preflight renders of the same lines with the same
   speaker encoder and report the cosine to the frozen x-vector. Proxy only: same model family, not METRICS SPK-01.

usage: python xvector_solidify.py --base DIR --download-receipt JSON --master WAV --master-meta JSON
                                  --vd-raw DIR --fish-raw DIR --out DIR [--seed 17]
"""
import argparse
import dataclasses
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

QWEN_FRAME_SAMPLES = 1920


def sha_file(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def sha_text(t):
    return hashlib.sha256(t.encode("utf-8")).hexdigest()


def main():
    ap = argparse.ArgumentParser()
    for k in ("--base", "--download-receipt", "--master", "--master-meta", "--vd-raw", "--fish-raw", "--out"):
        ap.add_argument(k, required=True)
    ap.add_argument("--seed", type=int, default=17)
    a = ap.parse_args()
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["TRANSFORMERS_OFFLINE"] = "1"

    import numpy as np
    import soundfile as sf
    import torch
    from qwen_tts import Qwen3TTSModel

    cand = json.loads((HERE / "candidates.json").read_text(encoding="utf-8"))
    meta = json.loads(Path(a.master_meta).read_text(encoding="utf-8"))
    if sha_file(a.master) != meta["master_wav_sha256"]:
        raise SystemExit("master wav hash differs from its metadata")
    rec = json.loads(Path(a.download_receipt).read_text(encoding="utf-8"))
    base_rec = next(m for m in rec["models"].values() if Path(m["dir"]).resolve() == Path(a.base).resolve())
    if not base_rec["server_hashes_ok"]:
        raise SystemExit("download receipt does not confirm the server hashes")
    for name in ("model.safetensors", "speech_tokenizer/model.safetensors"):
        if sha_file(Path(a.base) / name) != base_rec["files"][name]["sha256"]:
            raise SystemExit(f"Base weights changed since download: {name}")

    rows = {json.loads(l)["id"]: json.loads(l) for l in (HERE / "corpus/natural-flow.zh-CN.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()}
    ids = [e["id"] for e in json.loads((HERE / "corpus/preflight-10.json").read_text(encoding="utf-8"))["entries"]]
    ids = ["e16"] + [i for i in ids if i != "e16"]
    sampling = {k: v for k, v in cand["sampling"]["qwen_default"].items() if k != "source"}
    policy = cand["max_new_tokens_policy"]

    out = Path(a.out)
    (out / "raw").mkdir(parents=True, exist_ok=False)
    receipt = {"schema": "galatea.voice-aesthetics.xvector-solidify/1", "lock_sha256": sha_file(HERE / "voice_profile.lock"),
               "normalizer_sha256": sha_file(HERE / "tools/zh_numnorm.py"), "script_sha256": sha_file(Path(__file__)),
               "base": {"dir_name": Path(a.base).name, "revision": base_rec["revision"],
                        "weights_sha256": {n: base_rec["files"][n]["sha256"] for n in ("model.safetensors", "speech_tokenizer/model.safetensors")}},
               "master": meta, "seed": a.seed, "sampling": sampling, "lines": ids, "jobs": []}

    t0 = time.time()
    model = Qwen3TTSModel.from_pretrained(a.base, device_map="cuda:0", dtype=torch.bfloat16, attn_implementation="sdpa",
                                          local_files_only=True)
    receipt["model_type"] = [getattr(model.model, "tts_model_type", None), getattr(model.model, "tts_model_size", None)]
    receipt["load_seconds"] = round(time.time() - t0, 1)
    w, sr0 = sf.read(a.master, dtype="float32")

    def spk(item):
        for name in ("ref_spk_embedding", "spk_embedding", "speaker_embedding"):
            if getattr(item, name, None) is not None:
                return name, getattr(item, name)
        raise SystemExit(f"no speaker embedding field on {type(item).__name__}: {sorted(vars(item))}")

    def embed(wave, sr):
        item = model.create_voice_clone_prompt(ref_audio=(wave, sr), x_vector_only_mode=True)[0]
        return spk(item)[1].detach().float().cpu().numpy().reshape(-1)

    e1, e2 = embed(w, sr0), embed(w, sr0)
    xvec = e1.astype("<f4")
    np.save(out / "xvector-vd-d1.npy", xvec)
    item_xv = model.create_voice_clone_prompt(ref_audio=(w, sr0), x_vector_only_mode=True)
    ref_text = normalize(meta["text"])
    item_icl = model.create_voice_clone_prompt(ref_audio=(w, sr0), ref_text=ref_text, x_vector_only_mode=False)
    it = item_xv[0]
    fields = [f.name for f in dataclasses.fields(it)] if dataclasses.is_dataclass(it) else sorted(vars(it))
    receipt["xvector"] = {"file": "xvector-vd-d1.npy", "npy_sha256": sha_file(out / "xvector-vd-d1.npy"),
                          "raw_float32_le_sha256": hashlib.sha256(xvec.tobytes()).hexdigest(), "dim": int(xvec.size),
                          "l2_norm": round(float(np.linalg.norm(xvec)), 4), "repeat_max_abs_diff": float(np.max(np.abs(e1 - e2))),
                          "source": "master bytes above through the Base model's speaker encoder (create_voice_clone_prompt, x_vector_only_mode=True)",
                          "prompt_item_type": type(it).__module__ + "." + type(it).__name__, "prompt_item_fields": fields,
                          "embedding_field": spk(it)[0], "torch_dtype_of_embedding": str(spk(it)[1].dtype),
                          "shape_of_embedding": list(spk(it)[1].shape)}

    def cos(v):
        return float(np.dot(v, xvec) / (np.linalg.norm(v) * np.linalg.norm(xvec) + 1e-12))

    def seed_all(s):
        random.seed(s); np.random.seed(s); torch.manual_seed(s); torch.cuda.manual_seed_all(s)

    for mode, prompt in (("XV", item_xv), ("ICL", item_icl)):
        for lid in ids:
            row = rows[lid]
            text = normalize(row["text"])
            cap, _ = frames_cap(text_units(text), policy)
            seed_all(a.seed)
            t1 = time.time()
            wavs, sr = model.generate_voice_clone(text=text, language=cand["language_param_map"][row["lang"]],
                                                  voice_clone_prompt=prompt, max_new_tokens=cap, **sampling)
            dt = time.time() - t1
            wave = np.asarray(wavs[0], dtype="float32")
            p = out / "raw" / f"{mode}-{lid}.wav"
            sf.write(p, wave, sr, subtype="FLOAT")
            frames = round(len(wave) / QWEN_FRAME_SAMPLES)
            receipt["jobs"].append({"mode": mode, "line": lid, "lang": row["lang"], "normalized_text_sha256": sha_text(text),
                                    "cap": cap, "frames_inferred": frames, "cap_hit_inferred": frames >= cap - 1,
                                    "seconds": round(dt, 2), "audio_seconds": round(len(wave) / sr, 2),
                                    "wav_sha256": sha_file(p), "cos_to_xvector": round(cos(embed(wave, sr)), 4)})
    receipt["peak_allocated_gib"] = round(torch.cuda.max_memory_allocated() / 2**30, 2)

    refs = {"VD-D1": (Path(a.vd_raw), "VD-D1-{}.wav"), "FISH": (Path(a.fish_raw), "fish-{}.wav")}
    receipt["reference_cos"] = {}
    for name, (d, pat) in refs.items():
        vals = {}
        for lid in ids:
            p = d / pat.format(lid)
            if p.exists():
                x, s = sf.read(p, dtype="float32")
                vals[lid] = round(cos(embed(x, s)), 4)
        receipt["reference_cos"][name] = vals
    summary = {}
    for mode in ("XV", "ICL"):
        c = [j["cos_to_xvector"] for j in receipt["jobs"] if j["mode"] == mode]
        summary[mode] = {"median_cos": round(float(np.median(c)), 4), "min_cos": round(float(np.min(c)), 4),
                         "cap_hits": sum(j["cap_hit_inferred"] for j in receipt["jobs"] if j["mode"] == mode),
                         "rtf_median": round(float(np.median([j["seconds"] / max(j["audio_seconds"], 1e-3) for j in receipt["jobs"] if j["mode"] == mode])), 3)}
    for name, vals in receipt["reference_cos"].items():
        if vals:
            summary[name] = {"median_cos": round(float(np.median(list(vals.values()))), 4), "min_cos": round(float(np.min(list(vals.values()))), 4), "n": len(vals)}
    receipt["summary"] = summary
    (out / "receipt.json").write_text(json.dumps(receipt, ensure_ascii=False, indent=1), encoding="utf-8")
    print("DONE xvector dim", xvec.size, "sha", receipt["xvector"]["npy_sha256"][:12], json.dumps(summary))


if __name__ == "__main__":
    main()
