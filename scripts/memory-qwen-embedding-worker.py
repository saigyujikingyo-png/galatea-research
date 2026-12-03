#!/usr/bin/env python3
"""Finite pinned Qwen384 retrieval arm. No model fallback, retry, training or service loop."""
from __future__ import annotations

import argparse
import contextlib
import hashlib
import json
import logging
import math
import os
from pathlib import Path
import platform
import re
import stat
import sys
import time

MODEL_ID = "Qwen/Qwen3-Embedding-0.6B"
MODEL_REVISION = "97b0c614be4d77ee51c0cef4e5f07c00f9eb65b3"
ARTIFACT_NAMES = frozenset({"config.json", "tokenizer.json", "tokenizer_config.json",
                            "config_sentence_transformers.json", "model.safetensors"})
MAX_INPUT_BYTES = 16 * 1024 * 1024
MAX_ROWS = 2333
MAX_TEXT_BYTES = 32768
CUDA_ALLOCATOR_BYTES = 3 * 1024 ** 3
SOURCE_ROOT = Path(__file__).resolve().parent.parent
MAX_LENGTH = 512
BATCH_SIZE = 8
DEADLINE_SECONDS = 600
QUERY_PROMPT = "Instruct: Given a web search query, retrieve relevant passages that answer the query\nQuery:"
PINNED_ARTIFACTS = {
    "config.json": (727, "b5bf1f51fc45be473a54718cef92448d90a1be001bf9b9a44b8c7f10a19feaa9"),
    "config_sentence_transformers.json": (215, "10667c72ddb772627bf1780cb7f86af8e2ae0032b8c243c731172064105c6961"),
    "model.safetensors": (1191586416, "0437e45c94563b09e13cb7a64478fc406947a93cb34a7e05870fc8dcd48e23fd"),
    "tokenizer.json": (11423705, "def76fb086971c7867b829c23a26261e38d9d74e02139253b38aeb9df8b4b50a"),
    "tokenizer_config.json": (9706, "253153d0738ceb4c668d2eff957714dd2bea0b56de772a9fdccd96cbf517e6a0"),
}


class WorkerError(Exception):
    """Only these fixed codes, never underlying exception text, leave the worker."""


def require(condition: bool, code: str) -> None:
    if not condition:
        raise WorkerError(code)


def strict_json(data: bytes):
    def pairs(items):
        result = {}
        for key, value in items:
            require(key not in result, "JSON_INVALID")
            result[key] = value
        return result

    def constant(_):
        raise WorkerError("JSON_INVALID")

    try:
        return json.loads(data.decode("utf-8", errors="strict"), object_pairs_hook=pairs,
                          parse_constant=constant)
    except (UnicodeError, ValueError, RecursionError):
        raise WorkerError("JSON_INVALID") from None


def plain_path(value: str | Path, *, directory: bool = False) -> Path:
    path = Path(value)
    require(path.is_absolute(), "PATH_INVALID")
    # Includes Windows junction/reparse ancestors, not just the leaf symlink.
    for part in (path, *path.parents):
        info = part.lstat()
        require(not stat.S_ISLNK(info.st_mode)
                and not (getattr(info, "st_file_attributes", 0) & 0x400), "PATH_LINK_REFUSED")
    require(path.is_dir() if directory else path.is_file(), "PATH_INVALID")
    return path.resolve(strict=True)


def external(path: Path) -> None:
    require(path != SOURCE_ROOT and SOURCE_ROOT not in path.parents, "SOURCE_PATH_REFUSED")
    require(not any(re.match(r"onedrive(?:\s|$)", part, re.I) for part in path.parts), "ONEDRIVE_REFUSED")
    if os.name == "nt":
        require(path.drive.upper() == "D:", "EXTERNAL_D_REQUIRED")


def read_bounded(path: Path, maximum: int) -> bytes:
    require(path.stat().st_size <= maximum, "FILE_TOO_LARGE")
    with path.open("rb") as stream:
        data = stream.read(maximum + 1)
    require(len(data) <= maximum, "FILE_TOO_LARGE")
    return data


def read_rows(path: Path):
    data = read_bounded(path, MAX_INPUT_BYTES)
    lines = data.split(b"\n")
    if lines[-1] == b"":
        lines.pop()
    require(0 < len(lines) <= MAX_ROWS, "INPUT_ROW_LIMIT")
    rows, ids = [], set()
    for line in lines:
        require(0 < len(line) <= 262144, "INPUT_LINE_INVALID")
        row = strict_json(line)
        require(type(row) is dict and set(row) == {"rowid", "text", "kind"}, "INPUT_FIELDS_INVALID")
        identifier, text, kind = row["rowid"], row["text"], row["kind"]
        require(type(identifier) is str and re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._:-]{0,127}", identifier)
                is not None and identifier not in ids, "INPUT_ID_INVALID")
        require(type(text) is str and bool(text.strip()) and "\0" not in text, "INPUT_TEXT_INVALID")
        try:
            require(len(text.encode("utf-8", errors="strict")) <= MAX_TEXT_BYTES, "INPUT_TEXT_INVALID")
        except UnicodeError:
            raise WorkerError("INPUT_TEXT_INVALID") from None
        require(kind in ("query", "passage"), "INPUT_KIND_INVALID")
        ids.add(identifier)
        rows.append(row)
    return rows, {"sha256": hashlib.sha256(data).hexdigest(), "bytes": len(data), "rows": len(rows),
                  "queryRows": sum(row["kind"] == "query" for row in rows),
                  "passageRows": sum(row["kind"] == "passage" for row in rows)}



def file_digest(path: Path, maximum: int = 2 * 1024 ** 3):
    require(path.stat().st_size <= maximum, "ARTIFACT_TOO_LARGE")
    digest, size = hashlib.sha256(), 0
    with path.open("rb") as stream:
        while chunk := stream.read(1024 * 1024):
            size += len(chunk)
            require(size <= maximum, "ARTIFACT_TOO_LARGE")
            digest.update(chunk)
    return {"path": path.name, "bytes": size, "sha256": digest.hexdigest()}


def verify_artifacts(model_dir: Path, manifest_path: Path, expected_hash: str, observed=None):
    audit = observed if observed is not None else {}
    audit.clear()
    audit.update({"status": "INCOMPLETE", "expectedModelId": MODEL_ID, "expectedRevision": MODEL_REVISION,
                  "manifestSha256Expected": expected_hash, "manifestSha256Observed": None,
                  "manifestHashMatches": False, "files": []})
    require(re.fullmatch(r"[a-f0-9]{64}", expected_hash) is not None, "MANIFEST_PIN_INVALID")
    data = read_bounded(manifest_path, 65536)
    audit["manifestSha256Observed"] = hashlib.sha256(data).hexdigest()
    audit["manifestHashMatches"] = audit["manifestSha256Observed"] == expected_hash
    require(audit["manifestHashMatches"], "MANIFEST_HASH_MISMATCH")
    manifest = strict_json(data)
    require(type(manifest) is dict and set(manifest) == {"format", "modelId", "revision", "files"},
            "MANIFEST_INVALID")
    require(manifest["format"] == "memory-qwen-artifacts-v1" and manifest["modelId"] == MODEL_ID,
            "MANIFEST_INVALID")
    require(manifest["revision"] == MODEL_REVISION, "MANIFEST_REVISION_INVALID")
    files = manifest["files"]
    require(type(files) is list and len(files) == len(ARTIFACT_NAMES), "MANIFEST_FILES_INVALID")
    names = set()
    for entry in files:
        require(type(entry) is dict and set(entry) == {"path", "bytes", "sha256"}, "MANIFEST_FILES_INVALID")
        require(type(entry["path"]) is str and entry["path"] in ARTIFACT_NAMES
                and entry["path"] not in names, "MANIFEST_FILES_INVALID")
        require(type(entry["bytes"]) is int and 0 < entry["bytes"] <= 2 * 1024 ** 3, "MANIFEST_FILES_INVALID")
        require(type(entry["sha256"]) is str and re.fullmatch(r"[a-f0-9]{64}", entry["sha256"])
                is not None, "MANIFEST_FILES_INVALID")
        require((entry["bytes"], entry["sha256"]) == PINNED_ARTIFACTS[entry["path"]],
                "OFFICIAL_ARTIFACT_PIN_MISMATCH")
        names.add(entry["path"])
    require({path.name for path in model_dir.iterdir()} == ARTIFACT_NAMES, "MODEL_DIRECTORY_NOT_EXACT")
    actual = []
    for name in sorted(ARTIFACT_NAMES):
        observation = {"path": name, "status": "UNKNOWN"}
        audit["files"].append(observation)
        digest = file_digest(plain_path(model_dir / name))
        observation.update({**digest, "status": "OBSERVED"})
        actual.append(digest)
    require(actual == sorted(files, key=lambda item: item["path"]), "ARTIFACT_HASH_MISMATCH")
    config = strict_json(read_bounded(model_dir / "config.json", 1024 * 1024))
    tokenizer = strict_json(read_bounded(model_dir / "tokenizer_config.json", 1024 * 1024))
    require(type(config) is dict and config.get("model_type") == "qwen3"
            and config.get("architectures") == ["Qwen3ForCausalLM"] and config.get("hidden_size") == 1024
            and config.get("num_hidden_layers") == 28 and config.get("max_position_embeddings") == 32768,
            "MODEL_CONFIG_INVALID")
    require(type(tokenizer) is dict and tokenizer.get("tokenizer_class") == "Qwen2Tokenizer",
            "TOKENIZER_CONFIG_INVALID")
    prompts = strict_json(read_bounded(model_dir / "config_sentence_transformers.json", 65536))
    require(prompts.get("prompts") == {"query": QUERY_PROMPT, "document": ""}
            and prompts.get("similarity_fn_name") == "cosine", "QUERY_PROMPT_INVALID")
    require(not ({"auto_map", "quantization_config"} & set(config))
            and not ({"auto_map", "tokenizer_file", "vocab_file", "merges_file"} & set(tokenizer)),
            "MODEL_INDIRECTION_REFUSED")
    audit["status"] = "VERIFIED"
    return {"modelId": MODEL_ID, "revision": manifest["revision"], "manifestSha256": expected_hash,
            "revisionBinding": "LAUNCHER_PINNED_MANIFEST_WITH_VERIFIED_LOCAL_BYTES", "files": actual}


def runtime_paths(args):
    temp = [plain_path(os.environ.get(name, ""), directory=True) for name in ("TEMP", "TMP", "TMPDIR")]
    require(temp[0] == temp[1] == temp[2], "TEMP_BINDING_INVALID")
    model = plain_path(args.model_dir, directory=True)
    manifest, source = plain_path(args.manifest), plain_path(args.input)
    output = Path(args.output_dir)
    require(output.is_absolute() and output.name not in ("", ".", ".."), "OUTPUT_PATH_INVALID")
    parent = plain_path(output.parent, directory=True)
    output = parent / output.name
    require(not output.exists() and not output.is_symlink(), "OUTPUT_EXISTS")
    for path in (temp[0], model, manifest, source, output):
        external(path)
    require(model not in output.parents and model not in temp[0].parents and temp[0] != model,
            "MODEL_WRITE_OVERLAP")
    return model, manifest, source, output


def write_json(path: Path, value) -> None:
    with path.open("x", encoding="utf-8", newline="\n") as stream:
        json.dump(value, stream, ensure_ascii=True, allow_nan=False, sort_keys=True, indent=2)
        stream.write("\n")
        stream.flush()
        os.fsync(stream.fileno())


def index_state(output: Path, state: str, code: str | None = None) -> None:
    pending = output / "INDEX.next.json"
    write_json(pending, {"format": "memory-qwen-run-index-v1", "state": state, "code": code,
                         "report": "report.json", "embeddings": "embeddings.jsonl",
                         "scope": "FINITE_LOCAL_INFERENCE_NOT_RETRIEVAL_ACCEPTANCE"})
    os.replace(pending, output / "INDEX.json")


def offline_environment(output: Path) -> None:
    for key in ("HF_TOKEN", "HUGGING_FACE_HUB_TOKEN", "PYTORCH_NO_CUDA_MEMORY_CACHING", "PYTORCH_CUDA_ALLOC_CONF"):
        os.environ.pop(key, None)
    values = {"HF_HUB_OFFLINE": "1", "TRANSFORMERS_OFFLINE": "1", "HF_HUB_DISABLE_IMPLICIT_TOKEN": "1",
              "HF_HUB_DISABLE_TELEMETRY": "1", "DO_NOT_TRACK": "1", "TOKENIZERS_PARALLELISM": "false",
              "OMP_NUM_THREADS": "1", "MKL_NUM_THREADS": "1", "OPENBLAS_NUM_THREADS": "1",
              "NUMEXPR_NUM_THREADS": "1", "PYTORCH_ALLOC_CONF": "backend:native",
              "HF_HOME": str(output / "offline-hf"), "HF_TOKEN_PATH": str(output / "offline-hf" / "no-token"),
              "HF_HUB_CACHE": str(output / "offline-hf" / "hub"),
              "HUGGINGFACE_HUB_CACHE": str(output / "offline-hf" / "hub"),
              "TORCH_HOME": str(output / "offline-torch")}
    os.environ.update(values)
    logging.disable(logging.CRITICAL)


@contextlib.contextmanager
def quiet_libraries():
    # Dedicated CLI process: suppress Python and native library diagnostics, including exceptions with text.
    sys.stdout.flush()
    sys.stderr.flush()
    saved = [os.dup(1), os.dup(2)]
    try:
        with open(os.devnull, "w", encoding="utf-8") as sink:
            os.dup2(sink.fileno(), 1)
            os.dup2(sink.fileno(), 2)
            with contextlib.redirect_stdout(sink), contextlib.redirect_stderr(sink):
                yield
    finally:
        for target, descriptor in zip((1, 2), saved):
            os.dup2(descriptor, target)
            os.close(descriptor)


def check_deadline(deadline):
    require(time.perf_counter() < deadline, "DEADLINE_EXCEEDED")


def pool_and_normalize(hidden, mask):
    import torch
    import torch.nn.functional as functional

    require(hidden.ndim == 3 and mask.ndim == 2 and tuple(hidden.shape[:2]) == tuple(mask.shape)
            and hidden.shape[2] == 1024, "MODEL_SHAPE_INVALID")
    require(bool(((mask == 0) | (mask == 1)).all()) and bool((mask.sum(dim=1) > 0).all()),
            "ATTENTION_MASK_INVALID")
    positions = torch.arange(mask.shape[1], device=mask.device).expand_as(mask)
    last = positions.masked_fill(~mask.bool(), -1).amax(dim=1)
    selected = hidden[torch.arange(hidden.shape[0], device=hidden.device), last].float()
    require(bool(torch.isfinite(selected).all()), "EMBEDDING_NUMERIC_INVALID")
    projected = selected[:, :384]
    norms = projected.norm(p=2, dim=1)
    require(bool(torch.isfinite(norms).all()) and bool((norms > 0).all()), "EMBEDDING_NUMERIC_INVALID")
    return functional.normalize(projected, p=2, dim=1)


def prepare_batch(tokenizer, batch, query_prompt):
    texts = [query_prompt + row["text"] if row["kind"] == "query" else row["text"] for row in batch]
    full = tokenizer(texts, add_special_tokens=True, padding=False, truncation=False,
                     return_attention_mask=False, return_token_type_ids=False)
    encoded = tokenizer(texts, add_special_tokens=True, padding=True, truncation=True,
                        max_length=MAX_LENGTH, return_tensors="pt", return_token_type_ids=False)
    mask = encoded["attention_mask"]
    require(len(full["input_ids"]) == len(batch) and mask.ndim == 2 and mask.shape[0] == len(batch)
            and tuple(encoded["input_ids"].shape) == tuple(mask.shape), "TOKENIZER_SHAPE_INVALID")
    require(bool(((mask == 0) | (mask == 1)).all()), "ATTENTION_MASK_INVALID")
    counts = []
    for row, original, used in zip(batch, full["input_ids"], mask.sum(dim=1).tolist(), strict=True):
        require(type(used) is int and 0 < used <= min(MAX_LENGTH, len(original)), "TOKEN_COUNT_INVALID")
        counts.append({"rowid": row["rowid"], "kind": row["kind"], "originalTokens": len(original),
                       "inputTokens": used, "removedTokens": len(original) - used, "truncated": len(original) > used})
    return encoded, counts


def new_progress():
    return {"rowsWritten": 0, "tokenizedRows": 0, "truncatedRows": 0, "removedTokens": 0,
            "forwardBatchesAttempted": 0, "forwardBatchesCompleted": 0,
            "batchShapes": [], "tokenization": [], "cudaPeakAllocatedBytes": None,
            "cudaPeakReservedBytes": None, "cpuPeakAllocation": "NOT_MEASURED"}


def write_batches(rows, tokenizer, forward, query_prompt, destination, progress, deadline):
    # No admission probes or hidden retries: exactly one forward per finite batch.
    for start in range(0, len(rows), BATCH_SIZE):
        check_deadline(deadline)
        batch = rows[start:start + BATCH_SIZE]
        encoded, counts = prepare_batch(tokenizer, batch, query_prompt)
        progress["tokenizedRows"] += len(batch)
        progress["truncatedRows"] += sum(row["truncated"] for row in counts)
        progress["removedTokens"] += sum(row["removedTokens"] for row in counts)
        progress["tokenization"].extend(counts)
        check_deadline(deadline)
        progress["forwardBatchesAttempted"] += 1
        hidden, mask = forward(encoded)
        check_deadline(deadline)
        normalized = pool_and_normalize(hidden, mask)
        require(normalized.shape[0] == len(batch), "MODEL_SHAPE_INVALID")
        vectors = normalized.cpu().tolist()
        require(all(len(vector) == 384 and all(math.isfinite(value) for value in vector)
                    and abs(math.sqrt(sum(value * value for value in vector)) - 1) <= 1e-5
                    for vector in vectors), "EMBEDDING_NUMERIC_INVALID")
        progress["forwardBatchesCompleted"] += 1
        progress["batchShapes"].append({"input": list(mask.shape), "hidden": list(hidden.shape),
                                        "output": list(normalized.shape)})
        for row, vector in zip(batch, vectors, strict=True):
            destination.write(json.dumps({"rowid": row["rowid"], "embedding": vector},
                                         allow_nan=False, separators=(",", ":")) + "\n")
            progress["rowsWritten"] += 1
        destination.flush()
        del encoded, hidden, mask, normalized
    check_deadline(deadline)


def infer(rows, model_dir, output, device_name, progress, deadline):
    import torch
    import transformers
    import tokenizers
    import safetensors
    from transformers import AutoModel, AutoTokenizer

    check_deadline(deadline)
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    device = torch.device(device_name)
    gpu = device.type == "cuda"
    progress["environment"] = {"python": platform.python_version(), "system": platform.system(),
        "torch": str(torch.__version__), "transformers": transformers.__version__,
        "tokenizers": tokenizers.__version__, "safetensors": safetensors.__version__,
        "torchCuda": torch.version.cuda, "torchThreads": torch.get_num_threads(),
        "torchInteropThreads": torch.get_num_interop_threads()}
    progress["cudaAllocatorLimitBytes"] = CUDA_ALLOCATOR_BYTES if gpu else None
    if gpu:
        require(torch.cuda.is_available() and device.index < torch.cuda.device_count(), "CUDA_UNAVAILABLE")
        torch.cuda.set_device(device)
        total = torch.cuda.get_device_properties(device).total_memory
        require(total >= CUDA_ALLOCATOR_BYTES, "CUDA_CAPACITY_INVALID")
        require(torch.cuda.memory_allocated(device) == 0, "CUDA_PREALLOCATION_REFUSED")
        torch.cuda.set_per_process_memory_fraction(CUDA_ALLOCATOR_BYTES / total, device)
        require(torch.cuda.get_allocator_backend() == "native", "CUDA_ALLOCATOR_INVALID")
        torch.cuda.reset_peak_memory_stats(device)
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
        progress["gpuName"] = torch.cuda.get_device_name(device)
    loaded_at = time.perf_counter()
    try:
        tokenizer = AutoTokenizer.from_pretrained(str(model_dir), local_files_only=True, trust_remote_code=False,
            token=False, use_fast=True, padding_side="left", truncation_side="right")
        require(tokenizer.is_fast and tokenizer.padding_side == "left" and tokenizer.truncation_side == "right",
                "TOKENIZER_POLICY_INVALID")
        # AutoModel omits the LM head. FP16/eager is explicit; no precision/device/backend retry.
        model = AutoModel.from_pretrained(str(model_dir), local_files_only=True, trust_remote_code=False,
            token=False, use_safetensors=True, dtype=torch.float16, attn_implementation="eager", device_map=None)
        model.eval()
        model.requires_grad_(False)
        model.to(device=device, dtype=torch.float16)
        require(all(parameter.dtype == torch.float16 and parameter.device == device
                    for parameter in model.parameters()), "MODEL_PRECISION_OR_DEVICE_INVALID")
        check_deadline(deadline)
        if gpu:
            torch.cuda.synchronize(device)
        progress["loadSeconds"] = time.perf_counter() - loaded_at
        query_prompt = strict_json(read_bounded(model_dir / "config_sentence_transformers.json", 65536))["prompts"]["query"]
        require(query_prompt == QUERY_PROMPT, "QUERY_PROMPT_INVALID")

        def forward(encoded):
            inputs = {key: value.to(device) for key, value in encoded.items()}
            hidden = model(**inputs, use_cache=False, output_attentions=False, output_hidden_states=False).last_hidden_state
            require(hidden.dtype == torch.float16, "MODEL_PRECISION_OR_DEVICE_INVALID")
            return hidden, inputs["attention_mask"]

        started = time.perf_counter()
        with (output / "embeddings.partial.jsonl").open("x", encoding="utf-8", newline="\n") as stream, torch.inference_mode():
            write_batches(rows, tokenizer, forward, query_prompt, stream, progress, deadline)
            os.fsync(stream.fileno())
        if gpu:
            torch.cuda.synchronize(device)
        check_deadline(deadline)
        progress["inferenceSeconds"] = time.perf_counter() - started
    finally:
        if gpu:
            progress["cudaPeakAllocatedBytes"] = torch.cuda.max_memory_allocated(device)
            progress["cudaPeakReservedBytes"] = torch.cuda.max_memory_reserved(device)

class Arguments(argparse.ArgumentParser):
    def error(self, message):
        raise WorkerError("ARGUMENTS_INVALID")


def require_experiment_counts(input_report):
    require(input_report["rows"] == MAX_ROWS and input_report["passageRows"] == 2033
            and input_report["queryRows"] == 300, "EXPERIMENT_INPUT_COUNT_MISMATCH")


def frozen_policy(device):
    return {"device": device, "batchSize": BATCH_SIZE, "maxLength": MAX_LENGTH,
        "inferenceDtype": "float16", "pooling": "LAST_ATTENTION_MASK_ONE",
        "projection": "FIRST_384_OF_1024", "normalization": "FLOAT32_L2_AFTER_PROJECTION",
        "queryPromptSha256": hashlib.sha256(QUERY_PROMPT.encode("utf-8")).hexdigest(),
        "passagePrefix": "NONE", "paddingSide": "left", "truncationSide": "right",
        "specialTokens": "PINNED_FAST_TOKENIZER_ADD_SPECIAL_TOKENS_TRUE",
        "attention": "eager", "useCache": False, "training": False,
        "network": "LOCAL_FILES_ONLY_OFFLINE", "maxInputRows": MAX_ROWS,
        "expectedPassageRows": 2033, "expectedQueryRows": 300, "maxForwardBatches": 292,
        "allocatorLimitBytes": CUDA_ALLOCATOR_BYTES,
        "allocatorCapScope": "PYTORCH_CUDA_CACHING_ALLOCATOR_ONLY",
        "deadlineSeconds": DEADLINE_SECONDS, "deadlineScope": "COOPERATIVE_ROOT_ENFORCES_WALL_TIMEOUT",
        "automaticRetry": False, "probeForward": False}


def failure_output_identity(output):
    for name, status in (("embeddings.partial.jsonl", "PARTIAL"), ("embeddings.jsonl", "UNACCEPTED_FINAL")):
        path = output / name
        try:
            if path.exists() or path.is_symlink():
                return {"status": status, **file_digest(plain_path(path), 128 * 1024 ** 2)}
        except Exception:
            return {"status": "UNKNOWN", "path": name}
    return {"status": "NOT_CREATED"}

def main(argv=None) -> int:
    started, output = time.perf_counter(), None
    deadline = started + DEADLINE_SECONDS
    progress, input_report, model_report, worker, raw_input = new_progress(), None, None, None, None
    policy, stage = None, "arguments"
    asset_observation = {}
    try:
        parser = Arguments(description=__doc__, allow_abbrev=False)
        for name in ("model-dir", "manifest", "manifest-sha256", "input", "output-dir", "device"):
            parser.add_argument("--" + name, required=True)
        parser.add_argument("--batch-size", type=int, default=BATCH_SIZE)
        args = parser.parse_args(argv)
        require(re.fullmatch(r"cpu|cuda:(?:0|[1-9][0-9]?)", args.device) is not None, "DEVICE_INVALID")
        require(args.batch_size == BATCH_SIZE, "FROZEN_BATCH_SIZE_REQUIRED")
        policy = frozen_policy(args.device)
        model_dir, manifest_path, input_path, candidate = runtime_paths(args)
        candidate.mkdir()
        output = candidate
        index_state(output, "RUNNING")
        worker = file_digest(Path(__file__).resolve())
        stage = "input"
        raw_input = file_digest(input_path, MAX_INPUT_BYTES)
        rows, input_report = read_rows(input_path)
        require(raw_input["sha256"] == input_report["sha256"] and raw_input["bytes"] == input_report["bytes"],
                "INPUT_CHANGED_DURING_READ")
        input_report["rowOrderSha256"] = hashlib.sha256(json.dumps([row["rowid"] for row in rows],
            ensure_ascii=True, separators=(",", ":")).encode("utf-8")).hexdigest()
        require_experiment_counts(input_report)
        check_deadline(deadline)
        stage = "assets"
        model_report = verify_artifacts(model_dir, manifest_path, args.manifest_sha256, asset_observation)
        check_deadline(deadline)
        offline_environment(output)
        stage = "inference"
        with quiet_libraries():
            infer(rows, model_dir, output, args.device, progress, deadline)
        stage = "publication"
        require(verify_artifacts(model_dir, manifest_path, args.manifest_sha256, asset_observation) == model_report,
                "MODEL_CHANGED_DURING_RUN")
        require(file_digest(Path(__file__).resolve()) == worker, "WORKER_CHANGED_DURING_RUN")
        require(file_digest(input_path, MAX_INPUT_BYTES) == raw_input, "INPUT_CHANGED_DURING_RUN")
        require(progress["rowsWritten"] == MAX_ROWS and progress["forwardBatchesAttempted"] == 292
                and progress["forwardBatchesCompleted"] == 292, "OUTPUT_OR_FORWARD_COUNT_MISMATCH")
        partial = output / "embeddings.partial.jsonl"
        digest = file_digest(partial)
        check_deadline(deadline)
        os.rename(partial, output / "embeddings.jsonl")
        progress["unwrittenRows"] = 0
        report = {"format": "memory-qwen-report-v1", "status": "complete", "model": model_report,
            "assetObservation": asset_observation,
            "workerSha256": worker["sha256"], "input": input_report,
            "output": {**digest, "path": "embeddings.jsonl", "shape": [MAX_ROWS, 384], "dtype": "float32"},
            "policy": policy, "actual": progress, "durationSeconds": time.perf_counter() - started}
        write_json(output / "report.json", report)
        check_deadline(deadline)
        index_state(output, "COMPLETE")
        print(json.dumps({"status": "complete", "rows": MAX_ROWS, "dimension": 384}))
        return 0
    except Exception as error:
        code = str(error) if isinstance(error, WorkerError) else "WORKER_FAILED"
        progress["unwrittenRows"] = input_report["rows"] - progress["rowsWritten"] if input_report else None
        if output is not None:
            try:
                if not (output / "report.json").exists():
                    write_json(output / "report.json", {"format": "memory-qwen-report-v1", "status": "failed",
                        "code": code, "stage": stage, "model": model_report,
                        "assetObservation": asset_observation, "output": failure_output_identity(output),
                        "workerSha256": worker["sha256"] if worker else None, "input": input_report,
                        "rawInput": raw_input, "policy": policy, "actual": progress,
                        "durationSeconds": time.perf_counter() - started})
                index_state(output, "FAILED", code)
            except Exception:
                pass  # Preserve original evidence; never echo library exceptions or input text.
        print(json.dumps({"status": "failed", "code": code}))
        return 1


if __name__ == "__main__":
    sys.exit(main())