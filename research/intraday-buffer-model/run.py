"""Offline, bounded first-token experiment with unmodified Qwen generation."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import sys
import time
import traceback
import zlib

from panel import LETTERS, PHYSICAL_WIDTH, PLAIN_LIMIT, census_panel, controls, study_panel


REVISION = "70d244cc86ccca08cf5af4e1e306ecf908b1ad5e"
WEIGHTS = {"model-00001-of-00002.safetensors": "169ad53ec313c3a34b06c0809216e4fc072cce444a5d4ff2b59690d064130ed5",
           "model-00002-of-00002.safetensors": "912becff8d60672aa8628ef08c05898d9adf17c2ad4ae3caf99b065622fdeff9"}
CONFIGS = {"config.json": "1ddb5b89ebc90dcb417a45c213d818577e65976454d29385c8f6140771d95197",
           "generation_config.json": "2325da0f15bb848e018c5ae071b7943332e9f871d6b60e2ed22ca97d4cb993d2",
           "model.safetensors.index.json": "0d660e94b165eb912669a5249dff44b83188c4777a07ddb9611fb78d91b0578d",
           "tokenizer.json": "aeb13307a71acd8fe81861d94ad54ab689df773318809eed3cbe794b4492dae4",
           "tokenizer_config.json": "d5d09f07b48c3086c508b30d1c9114bd1189145b74e982a265350c923acd8101",
           "merges.txt": "8831e4f1a044471340f7c0a83d7bd71306a5b867e95fd870f74d0c5308a904d5",
           "vocab.json": "ca10d7e9fb3ed18575dd1e277a2579c16d108e32f27439684afa0e10b1440910"}


def file_sha(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def write_json(path, value):
    with path.open("x", encoding="utf8", newline="\n") as stream:
        json.dump(value, stream, ensure_ascii=False, allow_nan=False, indent=2)
        stream.write("\n")


def rows_for(args):
    if args.mode == "controls":
        return controls()
    if file_sha(args.input) != args.input_sha256:
        raise ValueError("study export SHA-256 mismatch")
    builder = census_panel if args.mode == "census" else study_panel
    return builder([json.loads(s) for s in args.input.read_text(encoding="utf8").splitlines()])


def check_model(path):
    manifest = json.loads((path / "MANIFEST.json").read_text(encoding="utf8"))
    if (manifest["repo"], manifest["revision"]) != ("Qwen/Qwen3-1.7B", REVISION):
        raise ValueError("unexpected model identity")
    result = {}
    for name, expected in (CONFIGS | WEIGHTS).items():
        actual = file_sha(path / name)
        if actual != expected:
            raise ValueError(f"local model input digest differs for {name}")
        result[name] = actual
    return result


def prepare(tokenizer, prompt, full_history=False):
    plain = tokenizer.encode(prompt, add_special_tokens=False)
    rendered = tokenizer.apply_chat_template([{"role": "user", "content": prompt}], tokenize=False,
                                             add_generation_prompt=True, enable_thinking=False)
    ids = tokenizer.encode(rendered, add_special_tokens=False)
    labels = []
    for letter in LETTERS:
        continued = tokenizer.encode(rendered + letter, add_special_tokens=False)
        if continued[:-1] != ids or tokenizer.decode([continued[-1]]) != letter:
            raise ValueError("option is not an exact single-token continuation of the actual prompt")
        labels.append(continued[-1])
    if len(set(labels)) != 4 or (not full_history and (len(plain) > PLAIN_LIMIT or len(ids) > PHYSICAL_WIDTH)):
        raise ValueError(f"token budget or candidate failure: {len(plain)} plain / {len(ids)} chat tokens")
    return plain, rendered, ids, labels


def observe(model, tokenizer, config, weights_dtype, row, folder, index):
    import numpy as np
    import torch

    full_history = row["arm"] == "full"
    plain, rendered, ids, labels = prepare(tokenizer, row["prompt"], full_history)
    real = len(ids)
    width = real if full_history and (len(plain) > PLAIN_LIMIT or real > PHYSICAL_WIDTH) else PHYSICAL_WIDTH
    if width + 1 > model.config.max_position_embeddings:
        raise ValueError("full history exceeds the model context")
    padding = width - real
    padded = [config.pad_token_id] * padding + ids
    input_ids = torch.tensor([padded], dtype=torch.long, device="cpu")
    mask = torch.tensor([[0] * padding + [1] * real], dtype=torch.long, device="cpu")
    started = time.monotonic()
    with torch.inference_mode():
        result = model.generate(input_ids=input_ids, attention_mask=mask, generation_config=config, use_model_defaults=False)
    elapsed = time.monotonic() - started
    if len(result.logits) != 1 or list(result.sequences.shape) != [1, width + 1]:
        raise ValueError("unexpected native generation shape")
    if not torch.equal(result.sequences[0, :-1], input_ids[0]):
        raise ValueError("generated prefix differs")
    tensor = result.logits[0][0]
    logits = tensor.detach().float().contiguous().cpu().numpy().astype("<f4", copy=False)
    if logits.shape != (model.config.vocab_size,) or not np.isfinite(logits).all():
        raise ValueError("full vocabulary shape or values differ")
    emitted = int(result.sequences[0, -1].item())
    if emitted != int(logits.argmax()):
        raise ValueError("native token differs from full-vocabulary greedy choice")
    raw = logits.tobytes()
    raw_path = folder / f"row-{index:03d}.f32.zlib"
    with raw_path.open("xb") as f:
        f.write(zlib.compress(raw, level=3))
    candidate = logits[labels]
    winners = np.flatnonzero(candidate == candidate.max()).tolist()
    return {**row, "source_dtype": str(tensor.dtype), "weight_dtype": weights_dtype,
            "plain_tokens": len(plain), "active_tokens": real, "physical_width": width,
            "input_ids": padded, "attention_start": padding, "rendered": rendered,
            "labels": labels, "candidate_logits": [float(x) for x in candidate],
            "strict_index": winners[0] if len(winners) == 1 else None,
            "global_id": emitted, "global_index": labels.index(emitted) if emitted in labels else None,
            "global_text": tokenizer.decode([emitted], skip_special_tokens=False),
            "global_top_count": int((logits == logits[emitted]).sum()),
            "vocab_size": logits.size, "row_path": raw_path.name, "raw_sha256": hashlib.sha256(raw).hexdigest(),
            "compressed_sha256": file_sha(raw_path), "forward_seconds": elapsed}


def run(args, *, build_panel=rows_for, additional_sources=()):
    root = args.out
    root.mkdir(parents=False, exist_ok=False)
    t0 = time.monotonic()
    panel, selection = build_panel(args)
    provenance = {"mode": args.mode, "input_sha256": args.input_sha256, "selection": selection,
                  "panel": panel, "threads": args.threads,
                  "files": {p: file_sha(Path(__file__).with_name(p)) for p in ("panel.py", "run.py", "PROTOCOL.md", "CENSUS.md") + additional_sources}}
    if args.reuse:
        if file_sha(args.reuse / "rows.jsonl") != args.reuse_sha256:
            raise ValueError("unexpected previous trace")
        old_plan = json.loads((args.reuse / "plan.json").read_text(encoding="utf8"))
        old_load = json.loads((args.reuse / "loaded.json").read_text(encoding="utf8"))
        first_error = json.loads((args.reuse / "failure.json").read_text(encoding="utf8"))
        if (old_plan["input_sha256"] != args.input_sha256 or old_plan["panel"] != panel
                or old_plan["files"]["run.py"] != "fd2265d581e7c55f7b5f87243c69617ade5e0fa71251c1cc4ad595f8b5a17ad6"
                or old_load["generation_mode"] != "greedy_search" or old_load["use_model_defaults"] is not False
                or "token budget or candidate failure: 1222 plain / 1234 chat tokens" not in first_error["traceback"]):
            raise ValueError("different predecessor or failure")
        origin = [json.loads(s) for s in (args.reuse / "rows.jsonl").read_text(encoding="utf8").splitlines()]
        if len(origin) != 3:
            raise ValueError("expected three already completed requests")
        provenance["reused"] = {"rows_sha256": args.reuse_sha256, "plan_sha256":file_sha(args.reuse / "plan.json"),
                                "loaded_sha256":file_sha(args.reuse / "loaded.json"), "failure_sha256":file_sha(args.reuse / "failure.json")}
    else:
        origin = []
    write_json(root / "plan.json", provenance)
    try:
        hashes = check_model(args.model)
        import torch
        import transformers
        import tokenizers
        from transformers import AutoModelForCausalLM, AutoTokenizer, GenerationConfig

        if torch.version.cuda is not None or transformers.__version__ != "4.52.4" or tokenizers.__version__ != "0.21.4":
            raise RuntimeError("unexpected build or tokenizer/Transformers version")
        torch.set_num_threads(args.threads)
        torch.set_num_interop_threads(1)
        torch.manual_seed(1129)
        tokenizer = AutoTokenizer.from_pretrained(args.model, local_files_only=True, trust_remote_code=False)
        t_load = time.monotonic()
        model = AutoModelForCausalLM.from_pretrained(args.model, torch_dtype=torch.bfloat16, attn_implementation="sdpa",
                                                      local_files_only=True, trust_remote_code=False, use_safetensors=True)
        model.eval()
        if {p.device.type for p in model.parameters()} != {"cpu"} or {p.dtype for p in model.parameters()} != {torch.bfloat16}:
            raise RuntimeError("expected CPU BF16 parameters")
        config = GenerationConfig(max_new_tokens=1, do_sample=False, num_beams=1, use_cache=False, output_logits=True,
                                  return_dict_in_generate=True, pad_token_id=tokenizer.pad_token_id,
                                  eos_token_id=model.generation_config.eos_token_id)
        effective, unused = model._prepare_generation_config(config, use_model_defaults=False)
        if unused or effective.get_generation_mode().value != "greedy_search" or effective.use_cache:
            raise RuntimeError("effective generation mode is not cache-free greedy")
        loaded = time.monotonic()
        write_json(root / "loaded.json", {"model": model.config._name_or_path, "model_class": type(model).__name__,
                   "revision": REVISION, "parameters": sum(p.numel() for p in model.parameters()), "identity": hashes,
                   "torch": torch.__version__, "transformers": transformers.__version__, "tokenizers": tokenizers.__version__,
                   "cuda_build": torch.version.cuda, "torch_capability": torch.backends.cpu.get_cpu_capability(),
                   "threads": torch.get_num_threads(), "interop_threads": torch.get_num_interop_threads(),
                   "generation": effective.to_dict(), "generation_mode": effective.get_generation_mode().value, "use_model_defaults": False,
                   "model_load_seconds": loaded - t_load, "startup_seconds": loaded - t0})
        limit = 900 if args.mode == "controls" else 1800
        completed, failures = 0, []
        with (root / "rows.jsonl").open("x", encoding="utf8", newline="\n") as log:
            for index, row in enumerate(panel):
                if time.monotonic() - loaded > limit:
                    break
                if index < len(origin):
                    receipt = origin[index]
                    if any(receipt[k] != v for k,v in row.items()) or receipt["row_path"] != f"row-{index:03d}.f32.zlib":
                        raise ValueError("old row identity mismatch")
                    blob = (args.reuse / receipt["row_path"]).read_bytes()
                    if (hashlib.sha256(blob).hexdigest() != receipt["compressed_sha256"]
                            or hashlib.sha256(zlib.decompress(blob)).hexdigest() != receipt["raw_sha256"]):
                        raise ValueError("old raw row identity mismatch")
                    with (root / receipt["row_path"]).open("xb") as f:
                        f.write(blob)
                    receipt["reuse_trace_sha256"] = args.reuse_sha256
                else:
                    try:
                        receipt = observe(model, tokenizer, config, "bfloat16", row, root, index)
                    except (ValueError, RuntimeError) as exc:
                        failures.append({"index":index, "case_id":row["case_id"], "arm":row["arm"], "error":repr(exc)})
                        write_json(root / f"failure-{index:03d}.json", failures[-1])
                        continue
                receipt["index"] = index
                log.write(json.dumps(receipt, ensure_ascii=False, allow_nan=False) + "\n")
                log.flush()
                completed += 1
        status = "COMPLETE" if completed == len(panel) else "PARTIAL"
        write_json(root / "terminal.json", {"status": status, "expected": len(panel), "completed": completed,
                   "failures": failures, "time_limit_unstarted": len(panel)-completed-len(failures), "reused":len(origin),
                   "elapsed_seconds": time.monotonic() - t0, "inference_seconds": time.monotonic() - loaded})
        return 0 if status == "COMPLETE" else 2
    except Exception:
        write_json(root / "failure.json", {"traceback": traceback.format_exc(), "elapsed_seconds": time.monotonic() - t0})
        raise
if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("controls", "study", "census"))
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--input", type=Path)
    parser.add_argument("--input-sha256")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--threads", type=int, default=8)
    parser.add_argument("--reuse", type=Path)
    parser.add_argument("--reuse-sha256")
    args = parser.parse_args()
    if args.reuse and (args.mode != "study" or not args.reuse_sha256):
        parser.error("recovery requires the primary mode and a signed prior raw trace")
    if args.mode != "controls" and (args.input is None or not args.input_sha256):
        parser.error("study requires exact input file and SHA-256")
    for key in ("HF_HUB_OFFLINE", "TRANSFORMERS_OFFLINE"):
        os.environ[key] = "1"
    sys.exit(run(args))
