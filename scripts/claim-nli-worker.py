"""Finite offline NLI producer. The CLI uses real HF models; helpers are CPU-testable."""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import re
import sys

MODEL_ID = "MoritzLaurer/mDeBERTa-v3-base-mnli-xnli"
MODEL_REVISION = "8adb042d524ecd5c26d3e3ba0e3fbcf7e2d0864c"
LABELS = ("entailment", "neutral", "contradiction")


def canonical(value):
    return json.dumps(value, ensure_ascii=False, separators=(",", ":"), allow_nan=False)


def pair_hash(premise: str, hypothesis: str) -> str:
    return hashlib.sha256(canonical([premise, hypothesis]).encode("utf-8")).hexdigest()


def file_hash(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def load_requests(path: Path, max_pairs: int = 4096):
    rows, seen = [], set()
    with path.open("r", encoding="utf-8", errors="strict") as stream:
        for line_number, line in enumerate(stream, 1):
            if not line.strip():
                raise ValueError("BLANK_INPUT_ROW:" + str(line_number))
            row = json.loads(line)
            if not isinstance(row, dict) or set(row) != {"id", "premise", "hypothesis"}:
                raise ValueError("INPUT_FIELDS_MUST_BE_ID_PREMISE_HYPOTHESIS")
            for key, limit in (("id", 128), ("premise", 32768), ("hypothesis", 4096)):
                value = row[key]
                if not isinstance(value, str) or not value.strip() or len(value.encode("utf-16-le", errors="strict")) // 2 > limit or "\0" in value:
                    raise ValueError("INVALID_INPUT_TEXT:" + key)
                value.encode("utf-8", errors="strict")
            if row["id"] in seen:
                raise ValueError("DUPLICATE_INPUT_ID")
            seen.add(row["id"])
            rows.append(row)
            if len(rows) > max_pairs:
                raise ValueError("INPUT_PAIR_LIMIT")
    if not rows:
        raise ValueError("EMPTY_INPUT")
    return rows


def load_manifest(path: Path):
    manifest = json.loads(path.read_text(encoding="utf-8"))
    if set(manifest) != {"version", "modelId", "revision", "localDirectory", "files"}:
        raise ValueError("INVALID_MODEL_MANIFEST_FIELDS")
    if manifest["version"] != 1 or manifest["modelId"] != MODEL_ID:
        raise ValueError("UNEXPECTED_MODEL")
    if manifest["revision"] != MODEL_REVISION:
        raise ValueError("IMMUTABLE_MODEL_REVISION_REQUIRED")
    directory = (path.parent / manifest["localDirectory"]).resolve(strict=True)
    files = manifest["files"]
    if not directory.is_dir() or not isinstance(files, dict) or not files:
        raise ValueError("INVALID_LOCAL_ASSETS")
    # HF local_dir metadata is not a model input. Every other visible asset must be pinned.
    actual = {p.relative_to(directory).as_posix() for p in directory.rglob("*")
              if p.is_file() and not any(part.startswith(".") for part in p.relative_to(directory).parts)}
    if set(files) != actual or not {"config.json", "tokenizer_config.json"}.issubset(files):
        raise ValueError("LOCAL_ASSET_SET_MISMATCH")
    for name, expected in sorted(files.items()):
        parts = Path(name).parts
        if Path(name).is_absolute() or ".." in parts or any(part.startswith(".") for part in parts):
            raise ValueError("INVALID_ASSET_PATH")
        if not isinstance(expected, str) or not re.fullmatch(r"[0-9a-f]{64}", expected):
            raise ValueError("INVALID_ASSET_DIGEST")
        if file_hash(directory / name) != expected:
            raise ValueError("LOCAL_ASSET_DIGEST_MISMATCH:" + name)
    weights = "safetensors" if "model.safetensors" in files or "model.safetensors.index.json" in files else "pytorch"
    if weights == "pytorch" and not ({"pytorch_model.bin", "pytorch_model.bin.index.json"} & set(files)):
        raise ValueError("MODEL_WEIGHTS_MISSING")
    asset_digest = hashlib.sha256(canonical(sorted(files.items())).encode("utf-8")).hexdigest()
    return manifest, directory, asset_digest, weights


def label_order(id2label):
    normalized = {int(key): value.lower() if isinstance(value, str) else value for key, value in id2label.items()}
    if set(normalized) != {0, 1, 2} or set(normalized.values()) != set(LABELS):
        raise ValueError("NLI_LABEL_MAPPING_MISMATCH")
    return [next(index for index, name in normalized.items() if name == label) for label in LABELS]


def ordered_logits(rows, order, expected_rows):
    if len(rows) != expected_rows:
        raise ValueError("MODEL_BATCH_SIZE_MISMATCH")
    result = []
    for row in rows:
        if len(row) != 3 or any(not isinstance(value, (int, float)) or isinstance(value, bool)
                                or not math.isfinite(value) or abs(value) > 1e6 for value in row):
            raise ValueError("INVALID_NLI_LOGITS")
        result.append([float(row[index]) for index in order])
    return result


def prepare_batch(tokenizer, rows, max_length):
    premises, hypotheses = [row["premise"] for row in rows], [row["hypothesis"] for row in rows]
    full = tokenizer(premises, hypotheses, add_special_tokens=True, padding=False, truncation=False,
                     return_attention_mask=False, return_token_type_ids=False)
    encoded = tokenizer(premises, hypotheses, add_special_tokens=True, padding=True,
                        truncation="longest_first", max_length=max_length, return_attention_mask=True)
    if len(full["input_ids"]) != len(rows) or len(encoded["input_ids"]) != len(rows):
        raise ValueError("TOKENIZER_BATCH_SIZE_MISMATCH")
    counts = []
    for original, ids, mask in zip(full["input_ids"], encoded["input_ids"], encoded["attention_mask"], strict=True):
        if len(ids) != len(mask) or not all(value in (0, 1) for value in mask):
            raise ValueError("INVALID_ATTENTION_MASK")
        used = sum(mask)
        if used <= 0 or used > max_length or used > len(original):
            raise ValueError("INVALID_TOKEN_COUNTS")
        removed = len(original) - used
        counts.append({"originalPairTokens": len(original), "inputTokens": used,
                       "removedTokens": removed, "truncated": removed > 0})
    return encoded, counts


def select_rows(encoded, indices):
    return {name: [values[index] for index in indices] for name, values in encoded.items()
            if name in {"input_ids", "attention_mask", "token_type_ids"}}


def score_batch(tokenizer, forward, rows, max_length, model_key, order, report):
    encoded, counts = prepare_batch(tokenizer, rows, max_length)
    report["tokenizedPairs"] += len(rows)
    report["truncatedPairs"] += sum(c["truncated"] for c in counts)
    report["removedTokens"] += sum(c["removedTokens"] for c in counts)
    indices = [index for index, count in enumerate(counts) if not count["truncated"]]
    predictions = {}
    if indices:
        report["forwardBatchesAttempted"] += 1
        values = ordered_logits(forward(select_rows(encoded, indices)), order, len(indices))
        report["forwardBatchesCompleted"] += 1
        predictions = dict(zip(indices, values, strict=True))
    result = []
    for index, (row, count) in enumerate(zip(rows, counts, strict=True)):
        value = predictions.get(index)
        result.append({"id": row["id"], "modelKey": model_key, "pairSha256": pair_hash(row["premise"], row["hypothesis"]),
                       "claimText": row["hypothesis"], "evidenceText": row["premise"], "logits": value,
                       "scoreBinding": {"nliModelKey": model_key, "claimText": row["hypothesis"], "evidenceText": row["premise"]},
                       "missing": {"nli": value is None}, "status": "TRUNCATED_NOT_SCORED" if value is None else "SCORED",
                       "tokenization": count})
    return result

def resolve_device(torch, requested):
    if requested not in ("cpu", "cuda"):
        raise ValueError("EXPLICIT_CPU_OR_CUDA_REQUIRED")
    if requested == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("REQUESTED_CUDA_UNAVAILABLE")
    return torch.device(requested)


def load_hf(directory, weights, device, max_length, cpu_threads, *, adapter_path=None,
            adapter_sha256=None, base_assets_sha256=None):
    # Set offline controls before importing HF. Neither a missing asset nor a device error is retried.
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["TRANSFORMERS_OFFLINE"] = "1"
    os.environ["HF_HUB_DISABLE_TELEMETRY"] = "1"
    os.environ["TOKENIZERS_PARALLELISM"] = "false"
    import torch
    import transformers
    from transformers import AutoTokenizer, AutoModelForSequenceClassification

    adapter_module, adapter_package = None, None
    if adapter_path is not None:
        import importlib.util
        location = Path(__file__).resolve().parents[1] / "research" / "core-claims" / "temporal-lora" / "adapter.py"
        spec = importlib.util.spec_from_file_location("claim_temporal_adapter", location)
        adapter_module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(adapter_module)
        adapter_package = adapter_module.read_package(adapter_path, adapter_sha256, base_assets_sha256)
    torch.set_num_threads(cpu_threads)
    target = resolve_device(torch, device)
    tokenizer = AutoTokenizer.from_pretrained(str(directory), local_files_only=True,
                                              trust_remote_code=False, use_fast=True)
    model = AutoModelForSequenceClassification.from_pretrained(
        str(directory), local_files_only=True, trust_remote_code=False, weights_only=True,
        use_safetensors=weights == "safetensors", dtype=torch.float32)
    if model.config.model_type != "deberta-v2" or model.config.num_labels != 3:
        raise ValueError("UNEXPECTED_MODEL_CONFIGURATION")
    order = label_order(model.config.id2label)
    if max_length > model.config.max_position_embeddings:
        raise ValueError("MAX_LENGTH_EXCEEDS_MODEL_CAPACITY")
    if adapter_module is not None:
        adapter_module.install(model)
        adapter_module.apply_state(model, adapter_package["state"])
    model.to(target)
    model.eval()
    if next(model.parameters()).device.type != device:
        raise RuntimeError("MODEL_DEVICE_MISMATCH")

    def forward(encoded):
        inputs = {name: torch.tensor(values, dtype=torch.long, device=target) for name, values in encoded.items()}
        with torch.inference_mode():
            values = model(**inputs).logits
        return values.float().cpu().tolist()

    return tokenizer, forward, order, {"torch": str(torch.__version__), "transformers": transformers.__version__,
                                       "tokenizerClass": type(tokenizer).__name__, "modelClass": type(model).__name__}


def make_model_key(manifest, asset_digest, device, max_length, tokenizer_class):
    return (manifest["modelId"] + "@" + manifest["revision"] + ";assets=" + asset_digest
            + ";fp32;device=" + device + ";max=" + str(max_length) + ";tokenizer=" + tokenizer_class)


def empty_report():
    return {"status": "STARTED", "inputPairs": 0, "tokenizedPairs": 0, "writtenPairs": 0,
            "scoredPairs": 0, "truncatedPairs": 0, "removedTokens": 0,
            "forwardBatchesAttempted": 0, "forwardBatchesCompleted": 0}


def run_job(args, loader=load_hf):
    """One invocation, fresh output files, no resumption. loader injection is for mechanism tests only."""
    output, report_path = Path(args.output), Path(args.report)
    if output.resolve() == report_path.resolve() or output.exists() or report_path.exists():
        raise FileExistsError("NEW_DISTINCT_OUTPUT_AND_REPORT_REQUIRED")
    report = empty_report()
    report.update({"device": args.device, "dtype": "float32", "maxLength": args.max_length,
                   "batchSize": args.batch_size, "labelOrder": list(LABELS), "stage": "input"})
    # Exclusive creation happens before any model loading; failed/partial artifacts are retained.
    with output.open("x", encoding="utf-8", newline="\n") as destination, report_path.open("x", encoding="utf-8", newline="\n") as summary:
        code = 0
        try:
            adapter_path, adapter_sha256 = getattr(args, "adapter", None), getattr(args, "adapter_sha256", None)
            if (adapter_path is None) != (adapter_sha256 is None):
                raise ValueError("ADAPTER_PATH_AND_SHA_REQUIRED_TOGETHER")
            if adapter_path is not None:
                if not isinstance(adapter_sha256, str) or not re.fullmatch(r"[0-9a-f]{64}", adapter_sha256):
                    raise ValueError("INVALID_ADAPTER_SHA256")
                if args.max_length != 512:
                    raise ValueError("ADAPTER_REQUIRES_MAX_LENGTH_512")
                report["adapterSha256"] = adapter_sha256
            rows = load_requests(Path(args.input), args.max_pairs)
            report["inputPairs"] = len(rows)
            report["stage"] = "assets"
            manifest, directory, asset_digest, weights = load_manifest(Path(args.manifest))
            report.update({"modelId": manifest["modelId"], "revision": manifest["revision"], "assetsSha256": asset_digest})
            report["stage"] = "model-load"
            if adapter_path is None:
                tokenizer, forward, order, runtime = loader(directory, weights, args.device, args.max_length, args.cpu_threads)
            else:
                tokenizer, forward, order, runtime = loader(directory, weights, args.device, args.max_length, args.cpu_threads,
                    adapter_path=adapter_path, adapter_sha256=adapter_sha256, base_assets_sha256=asset_digest)
            key = make_model_key(manifest, asset_digest, args.device, args.max_length, runtime["tokenizerClass"])
            if adapter_path is not None:
                key += ";adapter=" + adapter_sha256
            report.update({"modelKey": key, "runtime": runtime})
            report["stage"] = "inference"
            for start in range(0, len(rows), args.batch_size):
                batch = score_batch(tokenizer, forward, rows[start:start + args.batch_size], args.max_length, key, order, report)
                for row in batch:
                    destination.write(canonical(row) + "\n")
                    destination.flush()
                    report["writtenPairs"] += 1
                    report["scoredPairs"] += row["logits"] is not None
            report["status"], report["stage"] = "COMPLETE", "done"
        except Exception as error:
            code = 1
            report.update({"status": "FAILED", "errorType": type(error).__name__, "error": str(error)[:500]})
        report["unwrittenPairs"] = report["inputPairs"] - report["writtenPairs"]
        summary.write(canonical(report) + "\n")
        summary.flush()
    return code, report


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", required=True, help="Root-pinned local asset manifest")
    parser.add_argument("--input", required=True, help="Finite UTF-8 JSONL containing only id/premise/hypothesis")
    parser.add_argument("--output", required=True, help="New score JSONL; never overwritten")
    parser.add_argument("--report", required=True, help="New metadata JSON; partial failures are retained")
    parser.add_argument("--device", required=True, choices=("cpu", "cuda"))
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--max-length", type=int, default=512)
    parser.add_argument("--max-pairs", type=int, default=4096)
    parser.add_argument("--cpu-threads", type=int, default=1)
    parser.add_argument("--adapter", help="Explicit final temporal Q/V adapter file")
    parser.add_argument("--adapter-sha256", help="SHA256 of that exact adapter file; required with --adapter")
    args = parser.parse_args(argv)
    if not 1 <= args.batch_size <= 16 or not 8 <= args.max_length <= 512 or not 1 <= args.max_pairs <= 4096 or not 1 <= args.cpu_threads <= 8:
        parser.error("batch-size 1..16; max-length 8..512; max-pairs 1..4096; cpu-threads 1..8")
    try:
        code, report = run_job(args)
        print(canonical({key: report[key] for key in ("status", "inputPairs", "writtenPairs", "scoredPairs", "truncatedPairs", "removedTokens")}))
        return code
    except Exception as error:
        print(canonical({"status": "FAILED_BEFORE_LOAD", "errorType": type(error).__name__, "error": str(error)[:500]}), file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
