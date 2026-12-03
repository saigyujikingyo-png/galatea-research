"""Teacher-style preflight r2 on Fish S2 Pro: route A (d11 master + Chinese line-start tags) vs route B (tier references).

User 2026-11-22: r1's English tags did not separate the tiers; test two routes in one round and keep whichever really
separates them without changing the person or shouting. Route A keeps the d11 master as the only reference and adds a
Chinese tag at the line start. Route B uses a per-tier reference derived from VD-D1 (tier_refs.py + select_refs.py,
same-person checked) and no tag. Same 8 same-text groups and seeds as r1, untagged d11 baseline, no event tags.
File names: {group}-{anchor}-{route}-s{seed}.wav with route A, B or - (baseline); tier_measure.py reads them.

usage (edge, booked window): python fish_tiers2.py --fish-weights DIR --fish-source DIR --master WAV --master-meta JSON
                                                   --refs DIR --out DIR
"""
import argparse
import json
import random
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(HERE / "tools"))
from zh_numnorm import normalize  # noqa: E402
from fish_preflight import cap, sha_file, sha_text  # noqa: E402

ROUTE_A_TAGS = {   # the first two are the user's own examples (2026-11-22)
    "late_night_low": "[轻声，慢一点]",
    "curious_light": "[好奇，语气轻快一点]",
    "gentle_steady": "[平静，语气稳一点]",
    "tired_flat": "[有点累，没什么力气]",
}
ROUTE_B_TIERS = ("late_night_low", "curious_light", "tired_flat")   # the user's route-B list besides the d11 daily
SEEDS = (17, 29)


def main():
    ap = argparse.ArgumentParser()
    for k in ("--fish-weights", "--fish-source", "--master", "--master-meta", "--refs", "--out"):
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
    refs = {}
    for tier in ROUTE_B_TIERS:
        mp = Path(a.refs) / f"ref-{tier}.json"
        if mp.exists():
            rm = json.loads(mp.read_text(encoding="utf-8"))
            wav = Path(a.refs) / f"ref-{tier}.wav"
            if sha_file(wav) != rm["master_wav_sha256"]:
                raise SystemExit(f"tier reference changed: {tier}")
            refs[tier] = (wav, rm)
    seed_rows = [json.loads(l) for l in (HERE / "distill/seed/seed-100.zh-CN.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
    groups = {}
    for r in seed_rows:
        if r.get("pair_group"):
            groups.setdefault(r["pair_group"], set()).add(r["text"])
    groups = {g: next(iter(t)) for g, t in sorted(groups.items())}
    s, pol = fish["sampling"], fish["sampling"]["max_new_tokens_policy"]
    variants = [("study_daily", "-", None, "master")]
    variants += [(t, "A", tag, "master") for t, tag in ROUTE_A_TAGS.items()]
    variants += [(t, "B", None, t) for t in ROUTE_B_TIERS if t in refs]

    sys.path.insert(0, a.fish_source)
    from fish_speech.models.text2semantic.inference import decode_to_audio, encode_audio, generate_long, init_model, load_codec_model
    out = Path(a.out)
    (out / "raw").mkdir(parents=True, exist_ok=False)
    receipt = {"schema": "galatea.voice-aesthetics.fish-tiers/2", "event_phase": "B-style-only (no event tags)",
               "placement": "P1 (line start only)", "seeds": list(SEEDS), "lock_sha256": sha_file(HERE / "voice_profile.lock"),
               "fish_config_sha256": sha_file(HERE / "fish-s2pro.json"), "normalizer_sha256": sha_file(HERE / "tools/zh_numnorm.py"),
               "script_sha256": sha_file(Path(__file__)), "master": meta,
               "tags": {f"{t}/{c}": (tag if c != "B" else f"reference {t}") for t, c, tag, _ in variants},
               "route_b_refs": {t: rm for t, (_, rm) in refs.items()}, "route_b_missing": [t for t in ROUTE_B_TIERS if t not in refs],
               "groups": groups, "jobs": []}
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
    prompts = {"master": (encode_audio(a.master, codec, "cuda").cpu(), normalize(meta["text"]))}
    for t, (wav, rm) in refs.items():
        prompts[t] = (encode_audio(str(wav), codec, "cuda").cpu(), normalize(rm["text"]))
    receipt["load_seconds"] = round(time.time() - t0, 1)

    def save():
        tmp = out / "receipt.tmp"
        tmp.write_text(json.dumps(receipt, ensure_ascii=False, indent=1), encoding="utf-8")
        tmp.replace(out / "receipt.json")

    with torch.inference_mode():
        for g, content in groups.items():
            body = normalize(content)
            for anchor, route, tag, pkey in variants:
                text = body if tag is None else f"{tag}{body}"
                ref, ref_text = prompts[pkey]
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
                        raise RuntimeError(f"{g}/{anchor}/{route}: Fish split the line into {len(chunks)} batches")
                    wave = np.squeeze(decode_to_audio(chunks[0].to("cuda"), codec).cpu().float().numpy())
                    p = out / "raw" / f"{g}-{anchor}-{route}-s{seed}.wav"
                    sf.write(p, wave.astype("float32"), codec.sample_rate, subtype="FLOAT")
                    receipt["jobs"].append({"group": g, "anchor": anchor, "cand": route, "seed": seed, "tag": tag, "prompt": pkey,
                                            "content_sha256": sha_text(body), "rendered_text_sha256": sha_text(text),
                                            "code_frames": int(chunks[0].shape[-1]), "cap": cap(text, pol),
                                            "seconds": round(time.time() - t1, 2), "audio_seconds": round(len(wave) / codec.sample_rate, 2),
                                            "wav": p.name, "wav_sha256": sha_file(p)})
            save()
    receipt["peak_allocated_gib"] = round(torch.cuda.max_memory_allocated() / 2**30, 2)
    receipt["finished_seconds"] = round(time.time() - t0, 1)
    save()
    print("DONE", len(receipt["jobs"]), "renders; route B tiers", sorted(refs), "; load", receipt["load_seconds"], "s")


if __name__ == "__main__":
    main()
