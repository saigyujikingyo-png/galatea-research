"""Teacher render worker for the one-shot distillation: Fish S2 Pro, one call per job.

Several workers share one output directory. Worker k of n takes the jobs whose sha256(job_id) mod n == k, in file
order (the job file is interleaved by reference, so every worker's prefix stays balanced in expectation, whatever the
period of the interleave). A worker skips jobs that already have a receipt line (resume), stops cleanly at
--deadline-utc, and never retries a failed job by itself. --dry-run writes to receipts-dry/, never to receipts/, so a
dry run can not mark real jobs as done.

Job line fields used here: job_id, fish_control (the spoken text as the teacher reads it; any tags), seed, lang, and
with --control-map also teacher_ref. The text is passed through tools/textnorm.normalize(text, lang) (tags survive
unchanged): zh and zh-en through zh_numnorm, en unchanged (English lines keep their digits), ja through ja_numnorm.
A job without a known lang stops the worker before any render (no silent fallback; lock 1.5.0 draft). The receipt
header records the hashes of the three normalisation modules and every receipt line its lang.
References: without --control-map every job uses the locked master. With --control-map (control layer, e.g. c1) each
job uses the reference its teacher_ref names; every reference file in --refs-dir is checked against the map's sha256
before the model loads, and a job without a known teacher_ref stops the worker before any render (lock R3.P2: no
silent fallback). All references speak the master's text, which is the prompt text, unless the map gives an entry its
own prompt_text. A composite entry ({"parts": [a, b, ...]}) gives Fish several references at once, in that order, each
tagged <|speaker:0|> so they are one speaker (the master's Chinese with a Japanese clip, say); its receipt sha256 is
that of the parts' sha256 joined with "+".
A job may carry fish_ref (chain JA_REF, 2026-11-27): Fish then gets that reference instead of the teacher_ref's, while
teacher_ref stays the control layer's style reference that QC, the style meter and the packer read. Both must be in
the map; the receipt keeps teacher_ref, adds fish_ref, and its reference_sha256 is the fish_ref's.
Audio is written as 24-bit FLAC at the codec rate; the receipt line carries its sha256 and the reference used.

usage: python teacher_render.py --jobs JSONL --out DIR --worker K --workers N --deadline-utc ISO
                                --fish-weights DIR --fish-source DIR --master WAV --master-meta JSON
                                [--control-map JSON --refs-dir DIR] [--dry-run]
"""
import argparse
import collections
import datetime as dt
import hashlib
import json
import os
import random
import sys
import time
from pathlib import Path

VA = Path(__file__).resolve().parents[2]          # research/voice-aesthetics
sys.path.insert(0, str(VA / "tools"))
import textnorm  # noqa: E402
from fish_preflight import cap  # noqa: E402
from zh_numnorm import normalize as normalize_prompt_text  # noqa: E402  (the master's Chinese prompt text)


def job_text(j):
    """The teacher input of one job: its fish_control normalised for the job's language. A job with nothing to say
    (no letter or digit outside tags) stops the worker before any render, whatever built the job."""
    if j.get("lang") not in textnorm.LANGS:
        raise SystemExit(f"{j.get('job_id')}: lang {j.get('lang')!r} is not one of {textnorm.LANGS}; no silent fallback")
    text = textnorm.normalize(j["fish_control"], j["lang"])
    if not textnorm.has_speech(text):
        why = ("nothing left after textnorm (a non-speech sound such as 嘶 alone waits for an event marker)"
               if textnorm.has_speech(j["fish_control"]) else "no speech characters at all")
        raise SystemExit(f"{j.get('job_id')}: {why}")
    return text


def sha_file(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def sha_text(t):
    return hashlib.sha256(t.encode("utf-8")).hexdigest()


def done_ids(out, sub="receipts"):
    ids = set()
    for p in (out / sub).glob("worker-*.jsonl"):
        for line in p.read_text(encoding="utf-8").splitlines():
            if line.strip():
                ids.add(json.loads(line)["job_id"])
    return ids


def shard(job_id, workers):
    return int(hashlib.sha256(job_id.encode("utf-8")).hexdigest()[:12], 16) % workers


def my_jobs(jobs_path, worker, workers):
    jobs = [json.loads(l) for l in Path(jobs_path).read_text(encoding="utf-8").splitlines() if l.strip()]
    return [j for j in jobs if shard(j["job_id"], workers) == worker]


def sha_lf(p):
    return hashlib.sha256(Path(p).read_bytes().replace(b"\r\n", b"\n")).hexdigest()


def reference_plan(jobs, control_map, refs_dir, master_sha):
    """{teacher_ref: path} for the references these jobs use, verified against the control map; raises on any gap."""
    if control_map is None:
        return {None: None}
    refs, used = control_map["references"], {j.get("teacher_ref") for j in jobs}
    unknown = sorted(str(r) for r in used if r not in refs)
    if unknown:
        raise SystemExit(f"jobs name teacher references the control map does not have: {unknown}")
    plan = {}
    for name in sorted(used):
        p = Path(refs_dir) / refs[name]["file"]
        if sha_file(p) != refs[name]["wav_sha256"]:
            raise SystemExit(f"reference {name} ({p.name}) differs from the control map")
        plan[name] = p
    if "d11-master" in refs and refs["d11-master"]["wav_sha256"] != master_sha:
        raise SystemExit("the control map's d11-master is not the locked master")
    return plan


def composite_parts(control_map, used):
    """{teacher_ref: [part names]} for the composite references among `used` (a control-map entry with "parts": two or
    more single references Fish gets together, in that order, as one speaker; Japanese reference combinations,
    2026-11-27). A part must be a known single reference; nesting is refused."""
    if control_map is None:
        return {}
    refs = control_map["references"]
    out = {}
    for name in sorted(n for n in used if n in refs and "parts" in refs[n]):
        parts = refs[name]["parts"]
        if not isinstance(parts, list) or len(parts) < 2:
            raise SystemExit(f"composite reference {name}: needs a list of two or more parts")
        bad = [p for p in parts if p not in refs or "parts" in refs[p]]
        if bad:
            raise SystemExit(f"composite reference {name}: parts {bad} are not single references of the control map")
        out[name] = list(parts)
    return out


def fish_ref_of(j, control_map):
    """The control-map reference Fish gets for job j: its fish_ref when it has one, else its teacher_ref."""
    if control_map is None:
        return None
    return j.get("fish_ref") or j.get("teacher_ref")


def speaker0(text):
    """A composite's parts are one speaker: each prompt text carries <|speaker:0|> (Fish's generate_long would tag
    reference i as speaker i otherwise, i.e. as different speakers)."""
    return text if text.startswith("<|speaker:") else f"<|speaker:0|>{text}"


def reference_texts(ref_paths, control_map, master_text):
    """{teacher_ref: the text Fish gets as prompt_text for that reference}. By default every reference speaks the
    master's Chinese text (zh_numnorm applied); a control-map entry with "prompt_text" (a reference that speaks other
    words, e.g. a Japanese teacher reference, Japanese pilot 2026-11-27) gives its own text, used as written: whoever
    builds the map writes it exactly as the audio says it, in the front end's spelling."""
    out = {}
    for k in ref_paths:
        e = ((control_map or {}).get("references") or {}).get(k) or {}
        if "prompt_text" in e:
            if not isinstance(e["prompt_text"], str) or not e["prompt_text"].strip():
                raise SystemExit(f"reference {k}: empty prompt_text")
            out[k] = e["prompt_text"]
        else:
            out[k] = normalize_prompt_text(master_text, "zh")
    return out


def main(argv=None):
    ap = argparse.ArgumentParser()
    for k in ("--jobs", "--out", "--deadline-utc", "--fish-weights", "--fish-source", "--master", "--master-meta"):
        ap.add_argument(k, required=True)
    ap.add_argument("--worker", type=int, required=True)
    ap.add_argument("--workers", type=int, required=True)
    ap.add_argument("--control-map", help="control layer JSON; each job then uses its teacher_ref")
    ap.add_argument("--refs-dir", help="folder with the control map's reference files")
    ap.add_argument("--dry-run", action="store_true", help="no model: validate jobs, resume state and receipts only")
    ap.add_argument("--compile", action="store_true",
                    help="Fish torch.compile (CUDA graphs). The locked runtime is eager (fish-s2pro.json compile=false); "
                         "use only after the CLOUD-RUN-PLAN 20-line eager/compile comparison is signed off. Recorded in "
                         "the header and every receipt.")
    a = ap.parse_args(argv)
    if bool(a.control_map) != bool(a.refs_dir):
        raise SystemExit("--control-map and --refs-dir go together")
    cmap = json.loads(Path(a.control_map).read_text(encoding="utf-8")) if a.control_map else None
    deadline = dt.datetime.fromisoformat(a.deadline_utc.replace("Z", "+00:00")).timestamp()
    out = Path(a.out)
    sub = "receipts-dry" if a.dry_run else "receipts"
    if not a.dry_run:
        (out / "audio").mkdir(parents=True, exist_ok=True)
    (out / sub).mkdir(parents=True, exist_ok=True)
    fish = json.loads((VA / "fish-s2pro.json").read_text(encoding="utf-8"))
    s, pol = fish["sampling"], fish["sampling"]["max_new_tokens_policy"]
    mine = my_jobs(a.jobs, a.worker, a.workers)
    if cmap is None and any(j.get("teacher_ref") or j.get("fish_ref") for j in mine):
        raise SystemExit("jobs carry teacher_ref or fish_ref but no --control-map was given; refusing to fall back to the master (lock R3.P2)")
    todo = [j for j in mine if j["job_id"] not in done_ids(out, sub)]
    texts = {j["job_id"]: job_text(j) for j in todo}      # every language checked before the model loads
    meta = json.loads(Path(a.master_meta).read_text(encoding="utf-8"))
    if sha_file(a.master) != meta["master_wav_sha256"]:
        raise SystemExit("master wav hash differs from its metadata")
    used = {fish_ref_of(j, cmap) for j in todo} if cmap else {None}
    if cmap is not None:
        named = used | {j.get("teacher_ref") for j in todo}
        unknown = sorted(str(r) for r in named if r not in cmap["references"])
        if unknown:
            raise SystemExit(f"jobs name teacher references the control map does not have: {unknown}")
    comp = composite_parts(cmap, used)
    singles = sorted((used - set(comp)) | {p for ps in comp.values() for p in ps}, key=str)
    ref_paths = reference_plan([{"teacher_ref": n} for n in singles], cmap, a.refs_dir, meta["master_wav_sha256"])
    ref_texts = reference_texts(ref_paths, cmap, meta["text"])
    part_sha = {str(k): (sha_file(p) if p else meta["master_wav_sha256"]) for k, p in ref_paths.items()}
    refs_sha = {str(k): part_sha[str(k)] for k in used - set(comp)}
    refs_sha.update({k: sha_text("+".join(part_sha[p] for p in ps)) for k, ps in comp.items()})
    texts_of = {k: [ref_texts[k]] for k in used - set(comp)}
    texts_of.update({k: [speaker0(ref_texts[p]) for p in ps] for k, ps in comp.items()})
    rec_path = out / sub / f"worker-{a.worker:02d}.jsonl"
    header = {"worker": a.worker, "workers": a.workers, "jobs_sha256": sha_file(a.jobs), "todo": len(todo),
              "lock_sha256": sha_file(VA / "voice_profile.lock"), "fish_config_sha256": sha_file(VA / "fish-s2pro.json"),
              "normalizer_sha256": sha_file(VA / "tools/zh_numnorm.py"), "normalizers_sha256_lf": textnorm.module_sha256(),
              "langs": dict(sorted(collections.Counter(j["lang"] for j in todo).items())),
              "script_sha256": sha_file(Path(__file__)),
              "control_map_sha256_lf": sha_lf(a.control_map) if cmap else None,
              "references_sha256": refs_sha, "reference_parts": comp, "reference_parts_sha256": part_sha,
              "reference_texts_sha256": {str(k): sha_text("\n".join(t)) for k, t in texts_of.items()},
              "started_utc": dt.datetime.now(dt.timezone.utc).isoformat(), "dry_run": a.dry_run, "compile": a.compile}
    (out / sub / f"worker-{a.worker:02d}.header.json").write_text(json.dumps(header, indent=1), encoding="utf-8")

    if a.dry_run:
        for j in todo:
            text = texts[j["job_id"]]
            line = {"job_id": j["job_id"], "dry_run": True, "rendered_text_sha256": sha_text(text), "cap": cap(text, pol),
                    "teacher_ref": j.get("teacher_ref") if cmap else None, "lang": j["lang"]}
            if j.get("fish_ref"):
                line["fish_ref"] = j["fish_ref"]
            with open(rec_path, "a", encoding="utf-8") as f:
                f.write(json.dumps(line, ensure_ascii=False) + "\n")
        print("DRY", a.worker, len(todo))
        return 0

    import numpy as np
    import soundfile as sf
    import torch
    for name, digest in fish["model"]["files_sha256"].items():
        if sha_file(Path(a.fish_weights) / name) != digest:
            raise SystemExit(f"Fish weights hash mismatch: {name}")
    sys.path.insert(0, a.fish_source)
    from fish_speech.models.text2semantic.inference import decode_to_audio, encode_audio, generate_long, init_model, load_codec_model
    old = torch.get_default_dtype()
    try:
        torch.set_default_dtype(torch.bfloat16)
        model, decode = init_model(Path(a.fish_weights), "cuda", torch.bfloat16, compile=a.compile)
    finally:
        torch.set_default_dtype(old)
    model.config.max_seq_len = int(fish["runtime"]["max_seq_len_override"])
    with torch.device("cuda"):
        model.setup_caches(max_batch_size=1, max_seq_len=model.config.max_seq_len, dtype=torch.bfloat16)
    model._cache_setup_done = True
    codec = load_codec_model(Path(a.fish_weights) / "codec.pth", "cuda", torch.bfloat16)
    codes_of = {k: encode_audio(str(p) if p else a.master, codec, "cuda").cpu() for k, p in ref_paths.items()}
    prompts = {k: [codes_of[k]] for k in used - set(comp)}
    prompts.update({k: [codes_of[p] for p in ps] for k, ps in comp.items()})
    n_done = 0
    with torch.inference_mode():
        for j in todo:
            if time.time() >= deadline:
                break
            text = texts[j["job_id"]]
            seed = int(j["seed"])
            tref = j.get("teacher_ref") if cmap else None
            fref = fish_ref_of(j, cmap)
            ref = prompts[fref]
            random.seed(seed); np.random.seed(seed); torch.manual_seed(seed); torch.cuda.manual_seed_all(seed)
            t1, chunks, err = time.time(), [], None
            try:
                for r in generate_long(model=model, device="cuda", decode_one_token=decode, text=text, num_samples=1,
                                       max_new_tokens=cap(text, pol), top_p=s["top_p"], top_k=s["top_k"], temperature=s["temperature"],
                                       compile=a.compile, iterative_prompt=False, chunk_length=s["chunk_length"],
                                       prompt_text=list(texts_of[fref]), prompt_tokens=list(ref)):
                    if r.action == "sample":
                        chunks.append(r.codes)
                    elif r.action != "next":
                        raise RuntimeError(f"unexpected Fish response {r.action}")
                if len(chunks) != 1:
                    raise RuntimeError(f"Fish split the line into {len(chunks)} batches")
            except Exception as e:  # recorded, never retried here
                err = f"{type(e).__name__}: {e}"[:300]
            line = {"job_id": j["job_id"], "seed": seed, "rendered_text_sha256": sha_text(text), "cap": cap(text, pol),
                    "teacher_ref": tref, "reference_sha256": header["references_sha256"][str(fref)], "lang": j["lang"],
                    "worker": a.worker, "utc": dt.datetime.now(dt.timezone.utc).isoformat(), "compile": a.compile}
            if j.get("fish_ref"):
                line["fish_ref"] = j["fish_ref"]
            if err:
                line.update(status="ERROR", error=err, seconds=round(time.time() - t1, 2))
            else:
                wave = np.squeeze(decode_to_audio(chunks[0].to("cuda"), codec).cpu().float().numpy())
                p = out / "audio" / f"{j['job_id']}.flac"
                sf.write(p, np.clip(wave, -1.0, 1.0).astype("float32"), codec.sample_rate, format="FLAC", subtype="PCM_24")
                frames = int(chunks[0].shape[-1])
                line.update(status="GENERATED", code_frames=frames, cap_hit=frames >= cap(text, pol) - 1,
                            seconds=round(time.time() - t1, 2), audio_seconds=round(len(wave) / codec.sample_rate, 3),
                            sample_rate=codec.sample_rate, file=p.name, sha256=sha_file(p),
                            clipped_samples=int(np.sum(np.abs(wave) > 1.0)))
            with open(rec_path, "a", encoding="utf-8") as f:
                f.write(json.dumps(line, ensure_ascii=False) + "\n")
                f.flush()
                os.fsync(f.fileno())
            n_done += 1
    print("WORKER", a.worker, "rendered", n_done, "of", len(todo), "peak GiB", round(torch.cuda.max_memory_allocated() / 2**30, 2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
