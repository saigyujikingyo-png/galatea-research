"""Teacher-style preflight r1 on Fish S2 Pro: the four triggered style tiers against the d11-master baseline.

Measures whether each style tag of distill/STYLE-SPACE.zh-CN.md section 5.3 actually moves the voice the way its anchor
asks, with the locked reference master (VD-D1, d11) as the only timbre source. Same text in every anchor (the eight
same-text groups P01-P08 of distill/seed/seed-100.zh-CN.jsonl), both candidate tags (a, b) per non-default anchor,
the untagged study_daily baseline, seeds 17 and 29, one generate_long call per render (one batch, asserted), tag at
the line start only (placement P1), no event tags. Text passes zh_numnorm.normalize; the tag is prepended after it.

usage (edge, booked window): python fish_tiers.py --fish-weights DIR --fish-source DIR --master WAV --master-meta JSON --out DIR
"""
import argparse
import hashlib
import json
import random
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(HERE / "tools"))
from zh_numnorm import normalize  # noqa: E402
from fish_preflight import cap, sha_file, sha_text  # noqa: E402

# Mirrors distill/STYLE-SPACE.zh-CN.md section 5.3 (candidate a short, candidate b full); the doc's sha256 goes in the receipt.
TAGS = {
    ("study_daily", "-"): None,
    ("late_night_low", "a"): "[low voice, unhurried]",
    ("late_night_low", "b"): "[soft and low voice, unhurried]",
    ("curious_light", "a"): "[curious]",
    ("curious_light", "b"): "[curious, lighthearted tone]",
    ("gentle_steady", "a"): "[calm and steady tone]",
    ("gentle_steady", "b"): "[gentle, calm and steady tone]",
    ("tired_flat", "a"): "[tired]",
    ("tired_flat", "b"): "[a bit tired, low energy, flat tone]",
}
SEEDS = (17, 29)


def main():
    ap = argparse.ArgumentParser()
    for k in ("--fish-weights", "--fish-source", "--master", "--master-meta", "--out"):
        ap.add_argument(k, required=True)
    a = ap.parse_args()

    import numpy as np
    import soundfile as sf
    import torch

    fish = json.loads((HERE / "fish-s2pro.json").read_text(encoding="utf-8"))
    for name, digest in fish["model"]["files_sha256"].items():
        if sha_file(Path(a.fish_weights) / name) != digest:
            raise SystemExit(f"Fish weights hash mismatch: {name}")
    meta = json.loads(Path(a.master_meta).read_text(encoding="utf-8"))
    if sha_file(a.master) != meta["master_wav_sha256"]:
        raise SystemExit("master wav hash differs from its metadata")
    seed_rows = [json.loads(l) for l in (HERE / "distill/seed/seed-100.zh-CN.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
    groups = {}
    for r in seed_rows:
        if r.get("pair_group"):
            groups.setdefault(r["pair_group"], set()).add(r["text"])
    if any(len(t) != 1 for t in groups.values()):
        raise SystemExit("a pair group has differing texts")
    groups = {g: next(iter(t)) for g, t in sorted(groups.items())}
    s, pol = fish["sampling"], fish["sampling"]["max_new_tokens_policy"]

    sys.path.insert(0, a.fish_source)
    from fish_speech.models.text2semantic.inference import decode_to_audio, encode_audio, generate_long, init_model, load_codec_model

    out = Path(a.out)
    (out / "raw").mkdir(parents=True, exist_ok=False)
    receipt = {"schema": "galatea.voice-aesthetics.fish-tiers/1", "event_phase": "B-style-only (no event tags)",
               "placement": "P1 (line start only)", "seeds": list(SEEDS),
               "lock_sha256": sha_file(HERE / "voice_profile.lock"), "fish_config_sha256": sha_file(HERE / "fish-s2pro.json"),
               "style_space_sha256": sha_file(HERE / "distill/STYLE-SPACE.zh-CN.md"),
               "seed_set_sha256": sha_file(HERE / "distill/seed/seed-100.zh-CN.jsonl"),
               "normalizer_sha256": sha_file(HERE / "tools/zh_numnorm.py"), "script_sha256": sha_file(Path(__file__)),
               "master": meta, "tags": {f"{k[0]}/{k[1]}": v for k, v in TAGS.items()}, "groups": groups, "jobs": []}
    t0 = time.time()
    old = torch.get_default_dtype()
    try:
        torch.set_default_dtype(torch.bfloat16)
        model, decode = init_model(Path(a.fish_weights), "cuda", torch.bfloat16, compile=False)
    finally:
        torch.set_default_dtype(old)
    model.config.max_seq_len = int(fish["runtime"]["max_seq_len_override"])
    with torch.device("cuda"):
        model.setup_caches(max_batch_size=1, max_seq_len=model.config.max_seq_len, dtype=torch.bfloat16)
    model._cache_setup_done = True
    codec = load_codec_model(Path(a.fish_weights) / "codec.pth", "cuda", torch.bfloat16)
    ref = encode_audio(a.master, codec, "cuda").cpu()
    ref_text = normalize(meta["text"])
    receipt["load_seconds"] = round(time.time() - t0, 1)

    def save():
        tmp = out / "receipt.tmp"
        tmp.write_text(json.dumps(receipt, ensure_ascii=False, indent=1), encoding="utf-8")
        tmp.replace(out / "receipt.json")

    with torch.inference_mode():
        for g, content in groups.items():
            body = normalize(content)
            for (anchor, cand), tag in TAGS.items():
                text = body if tag is None else f"{tag} {body}"
                for seed in SEEDS:
                    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed); torch.cuda.manual_seed_all(seed)
                    t1, chunks = time.time(), []
                    for r in generate_long(model=model, device="cuda", decode_one_token=decode, text=text, num_samples=1,
                                           max_new_tokens=cap(text, pol), top_p=s["top_p"], top_k=s["top_k"], temperature=s["temperature"],
                                           compile=False, iterative_prompt=False, chunk_length=s["chunk_length"],
                                           prompt_text=[ref_text], prompt_tokens=[ref]):
                        if r.action == "sample":
                            chunks.append(r.codes)
                        elif r.action != "next":
                            raise RuntimeError(f"unexpected Fish response {r.action}")
                    if len(chunks) != 1:
                        raise RuntimeError(f"{g}/{anchor}/{cand}: Fish split the line into {len(chunks)} batches")
                    wave = np.squeeze(decode_to_audio(chunks[0].to("cuda"), codec).cpu().float().numpy())
                    sr = codec.sample_rate
                    p = out / "raw" / f"{g}-{anchor}-{cand}-s{seed}.wav"
                    sf.write(p, wave.astype("float32"), sr, subtype="FLOAT")
                    receipt["jobs"].append({"group": g, "anchor": anchor, "cand": cand, "seed": seed, "tag": tag,
                                            "content_sha256": sha_text(body), "rendered_text_sha256": sha_text(text),
                                            "code_frames": int(chunks[0].shape[-1]), "cap": cap(text, pol),
                                            "seconds": round(time.time() - t1, 2), "audio_seconds": round(len(wave) / sr, 2),
                                            "wav": p.name, "wav_sha256": sha_file(p)})
            save()
    receipt["peak_allocated_gib"] = round(torch.cuda.max_memory_allocated() / 2**30, 2)
    receipt["finished_seconds"] = round(time.time() - t0, 1)
    save()
    print("DONE", len(receipt["jobs"]), "renders; load", receipt["load_seconds"], "s; peak", receipt["peak_allocated_gib"], "GiB")


if __name__ == "__main__":
    main()
