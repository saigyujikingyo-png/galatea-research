"""Render each frozen Japanese item with Auto and Japanese on one offline 1.7B model.

Run once for --model base (with --master) and once for --model epoch8. Results are
published per utterance. Re-entry verifies the original receipts and WAVs before
generating the remainder. Keep ambiguous/torn output for investigation in its directory.
"""
import argparse
import contextlib
import inspect
import json
import os
import random
import sys
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path, PurePosixPath, PureWindowsPath
from unittest.mock import patch

VA = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(VA / "tools"), str(VA / "distill/student"), str(VA)]
import textnorm
from render_candidates import HEX64, ID_RE, canonical, frames_cap, sha256_bytes, sha256_file, sha256_text, text_units

LANGUAGES = ("Auto", "Japanese")
SPEAKER = "galatea_vd_d1"
RATE = 24000
SAMPLING = ("do_sample", "temperature", "top_k", "top_p", "repetition_penalty",
            "subtalker_dosample", "subtalker_temperature", "subtalker_top_k", "subtalker_top_p")


def require(condition, message):
    if not condition:
        raise ValueError(message)


def frozen_json(path, schema):
    raw = path.read_bytes()
    data = json.loads(raw)
    require(data.get("schema") == schema, f"{path}: expected {schema}")
    return data, sha256_bytes(raw)


def prepare_items(panel, policy):
    result, names = [], set()
    for item in panel["items"]:
        name, raw, seed = item["id"], item["text"], item["seed"]
        require(isinstance(name, str) and ID_RE.fullmatch(name) and not PureWindowsPath(name).is_reserved()
                and not name.endswith(".") and name.casefold() not in names, f"invalid or repeated panel id {name!r}")
        require(type(seed) is int and 0 <= seed < 2**32, f"{name}: seed must fit NumPy uint32")
        require(isinstance(raw, str) and raw.strip(), f"{name}: missing original text")
        normalized = textnorm.normalize(raw, "ja")
        require(textnorm.has_speech(normalized), f"{name}: no normalized speech")
        cap, _ = frames_cap(text_units(normalized), policy)
        names.add(name.casefold())
        result.append(dict(id=name, seed=seed, text=raw, text_sha256=sha256_text(raw),
                           normalized_text=normalized, normalized_text_sha256=sha256_text(normalized),
                           cap=cap, file=f"wav/{name}.wav"))
    require(result, "empty panel")
    return result


def check_assets(assets, model, directory, master):
    files = assets[model]["files"]
    required = {"model.safetensors", "config.json", "generation_config.json",
                "speech_tokenizer/model.safetensors", "speech_tokenizer/config.json"}
    if model == "epoch8":
        required.update(("style_adapter.safetensors", "style_adapter.json"))
    # A local tokenizer.json, for example, can take precedence over merges/vocab.
    for sub in ("", "speech_tokenizer"):
        for name in ("generation_config.json", "preprocessor_config.json", "processor_config.json", "tokenizer_config.json",
                     "special_tokens_map.json", "added_tokens.json", "vocab.json", "merges.txt", "tokenizer.json",
                     "model.safetensors.index.json", "adapter_config.json"):
            path = directory / sub / name
            if path.is_file():
                required.add(path.relative_to(directory).as_posix())
    require(required <= files.keys(), f"{model}: missing frozen files {sorted(required - files.keys())}")
    for rel, digest in files.items():
        p = PurePosixPath(rel)
        require(p.parts and p.as_posix() == rel and not p.is_absolute() and not PureWindowsPath(rel).drive
                and "\\" not in rel and ".." not in p.parts and HEX64.fullmatch(digest), f"invalid asset {rel!r}")
        require(sha256_file(directory / rel) == digest, f"{model}: hash mismatch for {rel}")
    if model == "base":
        require(master and sha256_file(master) == assets["master_sha256"], "missing or changed D1 master")
    return files


def reset_seed(seed):
    import numpy as np
    import torch

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def as_hash(tensor):
    import torch

    return sha256_bytes(tensor.detach().cpu().contiguous().view(torch.uint8).numpy().tobytes())


def prefill_ids(cfg, language):
    if language == "Auto":
        return [cfg.codec_nothink_id, cfg.codec_think_bos_id, cfg.codec_think_eos_id]
    return [cfg.codec_think_id, cfg.codec_think_bos_id, cfg.codec_language_id["japanese"], cfg.codec_think_eos_id]


def load_model(model, directory, master, files):
    os.environ["HF_HUB_OFFLINE"] = os.environ["TRANSFORMERS_OFFLINE"] = "1"
    import qwen_tts
    import soundfile as sf
    import torch
    from qwen_tts import Qwen3TTSModel

    tts = Qwen3TTSModel.from_pretrained(str(directory), device_map="cuda:0", dtype=torch.bfloat16,
                                        attn_implementation="sdpa", local_files_only=True, use_safetensors=True)
    inner = tts.model.eval()
    require(inner.tts_model_type == {"base": "base", "epoch8": "custom_voice"}[model]
            and inner.tts_model_size == "1b7", "wrong model family/size")
    talker = inner.talker
    for component in (talker, talker.code_predictor):
        require(component.config._attn_implementation == "sdpa" and component.dtype == torch.bfloat16
                and component.device == torch.device("cuda:0"), "talker/code predictor must use CUDA:0, BF16 and SDPA")

    if model == "base":
        audio, sr = sf.read(master, dtype="float32")
        prompt = tts.create_voice_clone_prompt(ref_audio=(audio, sr), x_vector_only_mode=True)
        require(len(prompt) == 1 and prompt[0].x_vector_only_mode is True and prompt[0].icl_mode is False
                and prompt[0].ref_code is None and not prompt[0].ref_text, "unexpected D1 clone prompt")
        embedding = prompt[0].ref_spk_embedding
        require(embedding.shape == (2048,) and torch.isfinite(embedding).all().item(), "invalid D1 x-vector")
        speaker = dict(mode="x_vector_only", master_sha256=sha256_file(master), master_sample_rate=sr,
                       master_channels=1 if audio.ndim == 1 else audio.shape[1], dimension=embedding.numel(),
                       xvector_dtype=str(embedding.dtype), xvector_sha256=as_hash(embedding))

        def public_call(**kw):
            return tts.generate_voice_clone(voice_clone_prompt=prompt, **kw)
    else:
        from style_adapter import ORIGIN, load_style_adapter
        from style_infer import codec_embedding_of, generate_with_style, styled_speaker_row, verify_speaker_row

        adapter, sidecar = load_style_adapter(str(directory), map_location="cuda:0")
        ck = sidecar["checkpoint"]
        require(ck["model_file"] == "model.safetensors" and files[ck["model_file"]] == ck["model_sha256"]
                and sidecar["weights_file"] == "style_adapter.safetensors"
                and files[sidecar["weights_file"]] == sidecar["weights_sha256"], "different adapter/checkpoint")
        require(talker.config.spk_id[SPEAKER] == sidecar["speaker_row"]["index"] == 3000
                and talker.config.spk_is_dialect[SPEAKER] is False, "speaker identity or Auto dialect mismatch")
        row = codec_embedding_of(tts).weight[3000]
        verify_speaker_row(row, sidecar)
        used_row = styled_speaker_row(row, adapter, ORIGIN)
        speaker = dict(mode="custom_voice", name=SPEAKER, row=3000, row_sha256=as_hash(row), style=list(ORIGIN),
                       effective_origin_sha256=as_hash(used_row))

        def public_call(**kw):
            return generate_with_style(tts, adapter, ORIGIN, tts.generate_custom_voice,
                                       sidecar=sidecar, speaker=SPEAKER, **kw)

    impl = {"wrapper": tts, "generator": inner, "codec": inner.speech_tokenizer, "processor": tts.processor}
    package = Path(qwen_tts.__file__).resolve().parent
    qwen_sources = {p.relative_to(package).as_posix(): sha256_file(p) for p in sorted(package.rglob("*.py"))}
    try:
        qwen_version = version("qwen-tts")
    except PackageNotFoundError:  # the offline source install can have no distribution metadata
        qwen_version = None
    info = dict(qwen_version=qwen_version, qwen_python_sources_sha256=sha256_bytes(canonical(qwen_sources)),
                model_type=inner.tts_model_type, model_size=inner.tts_model_size, speaker=speaker,
                codec_prefills={lang: prefill_ids(talker.config, lang) for lang in LANGUAGES},
                codec_decoder=dict(dtype=str(inner.speech_tokenizer.model.dtype),
                                   attention=inner.speech_tokenizer.model.config._attn_implementation),
                device=torch.cuda.get_device_name(0), cuda=torch.version.cuda, attention="sdpa", dtype="bfloat16",
                sdk_sources={key: sha256_file(inspect.getfile(type(obj))) for key, obj in impl.items()},
                versions={k: version(k) for k in ("torch", "transformers", "safetensors", "numpy", "soundfile")},
                generate_defaults=tts._merge_generate_kwargs(),
                sdk_non_streaming_defaults={f: inspect.signature(getattr(tts, f)).parameters["non_streaming_mode"].default
                                            for f in ("generate_voice_clone", "generate_custom_voice")})
    return info, lambda **kw: generate_observed(inner, model, public_call, **kw)

def generate_observed(inner, model, public_call, text, language, seed, cap, sampling):
    """Observe the public call, codec prompt, both HF generation boundaries and the actual codec result."""
    import numpy as np
    import torch

    talker = inner.talker
    sub = talker.code_predictor
    cfg = talker.config
    expected_prefill = prefill_ids(cfg, language)
    expected_sub = dict(do_sample=sampling["subtalker_dosample"], top_k=sampling["subtalker_top_k"],
                        top_p=sampling["subtalker_top_p"], temperature=sampling["subtalker_temperature"],
                        max_new_tokens=cfg.num_code_groups - 1)
    native_generate, talker_generate, sub_generate = inner.generate, talker.generate, sub.generate
    trace = {"subtalker_calls": 0}
    prefill = []

    def observe_embedding(module, args):
        if "talker" in trace:
            return
        values = args[0].detach().cpu().flatten().tolist()
        prefill.append(values)
        if model == "epoch8" and values == [3000]:
            trace["effective_speaker_sha256"] = as_hash(module.weight[3000])

    def hf_config(component, key, expected):
        prepare = component._prepare_generation_config

        def observed(*args, **kwargs):
            result = prepare(*args, **kwargs)
            config = result[0]
            for field, value in expected.items():
                require(getattr(config, field) == value, f"{key}: rejected active setting {field}")
            require(config.num_beams == config.num_return_sequences == 1, f"{key}: non-singleton decoding")
            if key not in trace:
                detail = config.to_dict()
                if detail.get("suppress_tokens") is not None:
                    detail["suppress_tokens_sha256"] = sha256_bytes(canonical(detail.pop("suppress_tokens")))
                trace[key] = detail
            return result
        return observed

    def observe_sub(**kw):
        applied = {k: kw[k] for k in expected_sub}
        require(applied == expected_sub, "code predictor's sampling settings differ")
        trace["subtalker"] = applied
        trace["subtalker_calls"] += 1
        return sub_generate(**kw)

    def observe_talker(**kw):
        require("talker" not in trace and prefill.count(expected_prefill) == 1,
                "missing or repeated talker / language codec prefix")
        require(kw["inputs_embeds"].shape[0] == 1 and (model == "base" or [3000] in prefill),
                "unexpected talker batch or speaker lookup")
        applied = {k: kw[k] for k in SAMPLING}
        require(applied == sampling and kw["max_new_tokens"] == cap and kw["min_new_tokens"] == 2
                and kw["eos_token_id"] == cfg.codec_eos_token_id, "talker's effective generation settings differ")
        trace["talker"] = dict(applied, max_new_tokens=cap, min_new_tokens=2, eos_token_id=kw["eos_token_id"],
                               suppress_tokens_sha256=sha256_bytes(canonical(kw["suppress_tokens"])))
        trace["codec_language_prefill"] = expected_prefill
        result = talker_generate(**kw)
        steps = len(result.hidden_states)  # one generation iteration per returned hidden-state tuple
        require(result.sequences.ndim == 2 and result.sequences.shape[0] == 1 and
                0 < steps <= cap and result.sequences.shape[1] >= steps, "invalid emitted talker sequence")
        first_codes = result.sequences[0, -steps:].detach().cpu()
        trace.update(talker_steps=steps, cap_hit=(steps == cap), final_codec_id=int(first_codes[-1]),
                     natural_eos=(int(first_codes[-1]) == cfg.codec_eos_token_id),
                     sampled_codec0_sha256=as_hash(first_codes))
        require(trace["natural_eos"] or trace["cap_hit"], "unknown stop before cap")
        return result

    def observe_native(**kw):
        require("input_ids_sha256" not in trace and kw["languages"] == [language] and
                kw["non_streaming_mode"] is True and len(kw["input_ids"]) == 1, "wrong model input")
        if model == "base":
            p = kw["voice_clone_prompt"]
            require(p["x_vector_only_mode"] == [True] and p["icl_mode"] == [False] and p["ref_code"] == [None]
                    and len(p["ref_spk_embedding"]) == 1 and not any(x is not None for x in kw["ref_ids"]),
                    "clone received text or codes from its reference")
            trace["effective_speaker_sha256"] = as_hash(p["ref_spk_embedding"][0])
        else:
            require(kw["speakers"] == [SPEAKER] and kw["instruct_ids"] == [None], "wrong CustomVoice input")
        trace["input_ids_sha256"] = as_hash(kw["input_ids"][0])
        result = native_generate(**kw)
        codes = result[0]
        require(len(codes) == 1 and codes[0].ndim == 2 and codes[0].shape[1] == cfg.num_code_groups,
                "unexpected codec shape")
        frames = int(codes[0].shape[0])
        require(0 < frames == trace["subtalker_calls"] == trace["talker_steps"] - 1,
                "emitted steps, sub-talker calls and decoded frames disagree")
        trace.update(codec_frames=frames, codec_groups=cfg.num_code_groups, codec_sha256=as_hash(codes[0]))
        return result

    main_hf = {k: v for k, v in sampling.items() if not k.startswith("subtalker_")}
    main_hf.update(max_new_tokens=cap, min_new_tokens=2, eos_token_id=cfg.codec_eos_token_id)
    with (torch.inference_mode(), patch.object(inner, "generate", observe_native),
          patch.object(talker, "_prepare_generation_config", hf_config(talker, "talker_hf", main_hf)),
          patch.object(sub, "_prepare_generation_config", hf_config(sub, "subtalker_hf", expected_sub)),
          patch.object(talker, "generate", observe_talker), patch.object(sub, "generate", observe_sub),
          talker.get_input_embeddings().register_forward_pre_hook(observe_embedding)):
        reset_seed(seed)
        wavs, sr = public_call(text=text, language=language, non_streaming_mode=True, max_new_tokens=cap, **sampling)
    require("codec_frames" in trace and len(wavs) == 1 and sr == RATE, "missing generation or wrong audio rate/batch")
    wave = np.asarray(wavs[0], dtype=np.float32)
    require(wave.ndim == 1 and wave.size and np.isfinite(wave).all(), "invalid generated waveform")
    return wave, trace


def write_atomic(path, data):
    tmp = path.with_suffix(path.suffix + ".tmp")
    with tmp.open("xb") as f:
        f.write(data)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)


def save_render(root, header, rows, complete=False):
    data = dict(header, rows=rows, complete=complete)
    write_atomic(root / "render.json", canonical(data) + b"\n")


def manifest(root, rows):
    return b"".join(canonical(dict(job_id=r["id"], text=r["normalized_text"], lang="ja",
                                  path=str(root / r["file"]), seconds=r["seconds"])) + b"\n" for r in rows)


def order_for(model, index):
    return LANGUAGES[::-1] if (index + (model == "epoch8")) % 2 else LANGUAGES


def check_trace(row, header):
    sampling = header["sampling"]
    cap, steps = row["cap"], row["talker_steps"]
    t = row["talker"]
    require(type(steps) is int and 1 < steps <= cap and row["codec_frames"] == row["subtalker_calls"] == steps - 1
            and row["codec_groups"] == 16 and row["cap_hit"] is (steps == cap)
            and row["natural_eos"] is (row["final_codec_id"] == t["eos_token_id"])
            and (row["natural_eos"] or row["cap_hit"]), "inconsistent generation length or stop reason")
    require(t["max_new_tokens"] == cap and t["min_new_tokens"] == 2 and {k: t[k] for k in SAMPLING} == sampling
            and row["subtalker"] == dict(do_sample=sampling["subtalker_dosample"], top_k=sampling["subtalker_top_k"],
                                        top_p=sampling["subtalker_top_p"], temperature=sampling["subtalker_temperature"],
                                        max_new_tokens=15), "inconsistent sampling receipt")
    for label in ("talker", "subtalker"):
        applied, hf = row[label], row[label + "_hf"]
        require(hf["num_beams"] == hf["num_return_sequences"] == 1 and
                all(hf[k] == v for k, v in applied.items() if not k.startswith("subtalker_")),
                f"{label}: active HF settings differ from the observed call")
    runtime = header["runtime"]
    require(row["codec_language_prefill"] == runtime["codec_prefills"][row["language"]], "changed language prefix")
    speaker = runtime["speaker"]
    key = "xvector_sha256" if header["model"] == "base" else "effective_origin_sha256"
    require(row["effective_speaker_sha256"] == speaker[key], "speaker differs from locked input")
    for k in ("codec_sha256", "sampled_codec0_sha256", "effective_speaker_sha256", "input_ids_sha256", "wav_sha256"):
        require(HEX64.fullmatch(row[k]), f"invalid {k}")


def reopen(root, header, expected):
    import soundfile as sf

    root.mkdir(parents=True, exist_ok=True)
    report = root / "render.json"
    if not report.exists():
        require(not any(root.iterdir()), f"{root}: files without initial render receipt")
        save_render(root, header, [])
    doc = json.loads(report.read_bytes())
    rows, complete = doc.pop("rows"), doc.pop("complete")
    require(doc == header and type(complete) is bool, f"{root}: changed source, settings, assets or runtime")
    require(len(rows) <= len(expected) and (not complete or len(rows) == len(expected)), f"{root}: invalid row count")
    for r, planned in zip(rows, expected):
        require(all(r[k] == v for k, v in planned.items()), f"{root}: changed panel row")
        check_trace(r, header)
        path = root / r["file"]
        require(path.is_file() and sha256_file(path) == r["wav_sha256"], f"missing or altered {path}")
        audio = sf.info(str(path))
        require(audio.format == "WAV" and audio.subtype == "PCM_16" and audio.channels == 1 and
                audio.samplerate == r["sample_rate"] == RATE and audio.frames == r["samples"] > 0 and
                r["seconds"] == r["samples"] / RATE, f"{path}: WAV header differs from render")
    wav_dir = root / "wav"
    wav_dir.mkdir(exist_ok=True)
    require({p.name for p in wav_dir.iterdir()} == {Path(r["file"]).name for r in rows}, f"{wav_dir}: orphan outputs")
    items = root / "items-ja.jsonl"
    require({p.name for p in root.iterdir()} <= {"wav", "render.json", "items-ja.jsonl"}, f"{root}: unclaimed files")
    if complete or items.exists():
        require(len(rows) == len(expected) and items.read_bytes() == manifest(root, rows), f"{items}: inconsistent")
    return rows, complete


@contextlib.contextmanager
def model_lock(out, model):
    """The OS releases the single-writer lock when a rendering process exits."""
    with (out / f".{model}.lock").open("a+b") as lock:
        if os.name == "nt":
            import msvcrt
            lock.seek(0)
            msvcrt.locking(lock.fileno(), msvcrt.LK_NBLCK, 1)
        else:
            import fcntl
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        yield


def render(panel_path, assets_path, model, model_dir, master, out, *, loader=load_model):
    import numpy as np
    import soundfile as sf

    panel, panel_sha = frozen_json(panel_path, "galatea.ja-language-panel.v1")
    assets, assets_sha = frozen_json(assets_path, "galatea.ja-language-assets.v1")
    files = check_assets(assets, model, model_dir, master)
    cand_path = VA / "candidates.json"
    cand = json.loads(cand_path.read_bytes())
    sampling = {k: cand["sampling"]["qwen_default"][k] for k in SAMPLING}
    require(sampling["do_sample"] is True and sampling["subtalker_dosample"] is True, "natural sampling required")
    items = prepare_items(panel, cand["max_new_tokens_policy"])
    sources = {p: sha256_file(VA / p) for p in ("render_candidates.py", "distill/student/style_infer.py",
                                                 "distill/student/style_adapter.py", "distill/run/ja_language_render.py")}
    out = out.resolve()
    out.mkdir(parents=True, exist_ok=True)
    with model_lock(out, model):
        runtime, generate = loader(model, model_dir, master, files)
        common = dict(schema="galatea.ja-language-render.v1", model=model, panel_sha256=panel_sha,
                      assets_sha256=assets_sha, runtime=runtime, sampling=sampling, non_streaming_mode=True,
                      candidates_sha256=sha256_file(cand_path), sources=sources, frontend_lf=textnorm.module_sha256(),
                      audio_format="WAV mono PCM_16 24000Hz", cap_rule="talker_steps == cap, including EOS on last step",
                      codec_frames_rule="actual rows of model.generate codes passed to decoder; final sampled token excluded")
        states = {}
        for lang in LANGUAGES:
            arm = model + "-" + lang.lower()
            root = out / arm
            header = dict(common, arm=arm, language=lang)
            expected = [dict(row, language=lang, execution_index=2*i + order_for(model, i).index(lang))
                        for i, row in enumerate(items)]
            rows, complete = reopen(root, header, expected)
            states[lang] = root, header, expected, rows, complete
        for i in range(len(items)):
            for lang in order_for(model, i):
                root, header, expected, rows, _ = states[lang]
                if i < len(rows):
                    continue
                row = dict(expected[i])
                wave, trace = generate(text=row["normalized_text"], language=lang, seed=row["seed"],
                                       cap=row["cap"], sampling=sampling)
                path = root / row["file"]
                tmp = path.with_suffix(".wav.tmp")
                require(not path.exists() and not tmp.exists(), f"{path}: unclaimed output")
                with tmp.open("xb") as f:
                    sf.write(f, np.clip(wave, -1, 1), RATE, format="WAV", subtype="PCM_16")
                    f.flush()
                    os.fsync(f.fileno())
                row.update(trace, samples=len(wave), seconds=len(wave)/RATE, sample_rate=RATE,
                           clipped_samples=int(np.count_nonzero(np.abs(wave) > 1.0)), wav_sha256=sha256_file(tmp))
                check_trace(row, header)
                os.replace(tmp, path)
                rows.append(row)
                save_render(root, header, rows)
        twins = [states[lang][3] for lang in LANGUAGES]
        for auto, japanese in zip(*twins, strict=True):
            for k in ("input_ids_sha256", "effective_speaker_sha256", "talker_hf", "subtalker_hf"):
                require(auto[k] == japanese[k], f"{auto['id']}: language arms differ in {k}")
        for root, header, expected, rows, complete in states.values():
            if not complete:
                items_path = root / "items-ja.jsonl"
                if not items_path.exists():
                    write_atomic(items_path, manifest(root, rows))
                save_render(root, header, rows, complete=True)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("panel", "assets", "model-dir", "out"):
        parser.add_argument("--" + name, required=True, type=Path)
    parser.add_argument("--model", choices=("base", "epoch8"), required=True)
    parser.add_argument("--master", type=Path)
    a = parser.parse_args(argv)
    render(a.panel, a.assets, a.model, a.model_dir, a.master, a.out)


if __name__ == "__main__":
    main()
