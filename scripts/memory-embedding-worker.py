#!/usr/bin/env python3
"""Finite, offline E5 inference. No retrieval authority, training, or service loop."""
from __future__ import annotations

import argparse
import contextlib
import hashlib
import io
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

MODEL_ID = "intfloat/multilingual-e5-small"
MODEL_REVISION = "614241f622f53c4eeff9890bdc4f31cfecc418b3"
ARTIFACT_NAMES = frozenset({"config.json", "tokenizer.json", "tokenizer_config.json",
                            "special_tokens_map.json", "model.safetensors"})
MAX_INPUT_BYTES = 16 * 1024 * 1024
MAX_ROWS = 4096
MAX_TEXT_BYTES = 32768
CUDA_ALLOCATOR_BYTES = 2 * 1024 ** 3
SOURCE_ROOT = Path(__file__).resolve().parent.parent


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


def read_rows(path: Path | None):
    if path is None:
        limit = 5 * 262145
        data = sys.stdin.buffer.read(limit + 1)
        require(len(data) <= limit, "FILE_TOO_LARGE")
    else:
        data = read_bounded(path, MAX_INPUT_BYTES)
    lines = data.split(b"\n")
    if lines[-1] == b"":
        lines.pop()
    require(0 < len(lines) <= (5 if path is None else MAX_ROWS), "INPUT_ROW_LIMIT")
    rows, ids = [], set()
    for line in lines:
        require(0 < len(line) <= 262144, "INPUT_LINE_INVALID")
        row = strict_json(line)
        require(type(row) is dict and set(row) == {"id", "text", "kind"}, "INPUT_FIELDS_INVALID")
        identifier, text, kind = row["id"], row["text"], row["kind"]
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
    if path is None:
        require(rows[0]["id"] == "query" and rows[0]["kind"] == "query"
                and all(row["id"] == f"candidate-{i}" and row["kind"] == "passage"
                        for i, row in enumerate(rows[1:])), "INPUT_FIELDS_INVALID")
    return rows, {"sha256": hashlib.sha256(data).hexdigest(), "bytes": len(data), "rows": len(rows),
                  "queryRows": sum(row["kind"] == "query" for row in rows),
                  "passageRows": sum(row["kind"] == "passage" for row in rows)}


def prefixed_text(row: dict) -> str:
    return row["kind"] + ": " + row["text"]


def file_digest(path: Path, maximum: int = 1024 ** 3):
    require(path.stat().st_size <= maximum, "ARTIFACT_TOO_LARGE")
    digest, size = hashlib.sha256(), 0
    with path.open("rb") as stream:
        while chunk := stream.read(1024 * 1024):
            size += len(chunk)
            require(size <= maximum, "ARTIFACT_TOO_LARGE")
            digest.update(chunk)
    return {"path": path.name, "bytes": size, "sha256": digest.hexdigest()}


def verify_artifacts(model_dir: Path, manifest_path: Path, expected_hash: str):
    require(re.fullmatch(r"[a-f0-9]{64}", expected_hash) is not None, "MANIFEST_PIN_INVALID")
    data = read_bounded(manifest_path, 65536)
    require(hashlib.sha256(data).hexdigest() == expected_hash, "MANIFEST_HASH_MISMATCH")
    manifest = strict_json(data)
    require(type(manifest) is dict and set(manifest) == {"format", "modelId", "revision", "files"},
            "MANIFEST_INVALID")
    require(manifest["format"] == "memory-e5-artifacts-v1" and manifest["modelId"] == MODEL_ID,
            "MANIFEST_INVALID")
    require(manifest["revision"] == MODEL_REVISION, "MANIFEST_REVISION_INVALID")
    files = manifest["files"]
    require(type(files) is list and len(files) == len(ARTIFACT_NAMES), "MANIFEST_FILES_INVALID")
    names = set()
    for entry in files:
        require(type(entry) is dict and set(entry) == {"path", "bytes", "sha256"}, "MANIFEST_FILES_INVALID")
        require(type(entry["path"]) is str and entry["path"] in ARTIFACT_NAMES
                and entry["path"] not in names, "MANIFEST_FILES_INVALID")
        require(type(entry["bytes"]) is int and 0 < entry["bytes"] <= 1024 ** 3, "MANIFEST_FILES_INVALID")
        require(type(entry["sha256"]) is str and re.fullmatch(r"[a-f0-9]{64}", entry["sha256"])
                is not None, "MANIFEST_FILES_INVALID")
        names.add(entry["path"])
    require({path.name for path in model_dir.iterdir()} == ARTIFACT_NAMES, "MODEL_DIRECTORY_NOT_EXACT")
    actual = [file_digest(plain_path(model_dir / name)) for name in sorted(ARTIFACT_NAMES)]
    require(actual == sorted(files, key=lambda item: item["path"]), "ARTIFACT_HASH_MISMATCH")
    config = strict_json(read_bounded(model_dir / "config.json", 1024 * 1024))
    tokenizer = strict_json(read_bounded(model_dir / "tokenizer_config.json", 1024 * 1024))
    require(type(config) is dict and config.get("model_type") == "bert"
            and config.get("architectures") == ["BertModel"] and config.get("hidden_size") == 384
            and config.get("num_hidden_layers") == 12 and config.get("max_position_embeddings") == 512,
            "MODEL_CONFIG_INVALID")
    require(type(tokenizer) is dict and tokenizer.get("tokenizer_class") in
            ("XLMRobertaTokenizer", "XLMRobertaTokenizerFast"), "TOKENIZER_CONFIG_INVALID")
    require(not ({"auto_map", "quantization_config"} & set(config))
            and not ({"auto_map", "tokenizer_file", "vocab_file", "merges_file"} & set(tokenizer)),
            "MODEL_INDIRECTION_REFUSED")
    return {"modelId": MODEL_ID, "revision": manifest["revision"], "manifestSha256": expected_hash,
            "revisionBinding": "LAUNCHER_PINNED_MANIFEST_WITH_VERIFIED_LOCAL_BYTES", "files": actual}


def runtime_paths(args):
    temp = [plain_path(os.environ.get(name, ""), directory=True) for name in ("TEMP", "TMP", "TMPDIR")]
    require(temp[0] == temp[1] == temp[2], "TEMP_BINDING_INVALID")
    model = plain_path(args.model_dir, directory=True)
    manifest = plain_path(args.manifest)
    source = None if args.input == "-" else plain_path(args.input)
    output = Path(args.output_dir)
    require(output.is_absolute() and output.name not in ("", ".", ".."), "OUTPUT_PATH_INVALID")
    parent = plain_path(output.parent, directory=True)
    output = parent / output.name
    require(not output.exists() and not output.is_symlink(), "OUTPUT_EXISTS")
    if source is not None:
        external(source)
    for path in (temp[0], model, manifest, output):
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


def index_state(output: Path, state: str, code: str | None = None, *, live: bool = False) -> None:
    pending = output / "INDEX.next.json"
    write_json(pending, {"format": "memory-e5-run-index-v1", "state": state, "code": code,
                         "report": "report.json", "embeddings": "stdout" if live else "embeddings.jsonl",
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


def pool_and_normalize(hidden, mask):
    import torch
    import torch.nn.functional as functional

    require(hidden.ndim == 3 and mask.ndim == 2 and tuple(hidden.shape[:2]) == tuple(mask.shape)
            and hidden.shape[2] == 384, "MODEL_SHAPE_INVALID")
    require(bool(((mask == 0) | (mask == 1)).all()) and bool((mask.sum(dim=1) > 0).all()),
            "ATTENTION_MASK_INVALID")
    pooled = hidden.masked_fill(~mask[..., None].bool(), 0.0).sum(dim=1) / mask.sum(dim=1)[..., None]
    require(bool(torch.isfinite(pooled).all()) and bool((pooled.norm(p=2, dim=1) > 0).all()),
            "EMBEDDING_NUMERIC_INVALID")
    return functional.normalize(pooled, p=2, dim=1)


def infer(rows, model_dir: Path, output: Path, device_name: str, batch_size: int, live_vectors: io.StringIO | None = None):
    # Imports occur only after finite input and exact local artifacts pass admission.
    import torch
    import transformers
    import tokenizers
    import safetensors
    from transformers import AutoModel, AutoTokenizer

    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    device = torch.device(device_name)
    gpu = device.type == "cuda"
    gpu_name, allocator_limit = None, None
    if gpu:
        require(torch.cuda.is_available() and device.index < torch.cuda.device_count(), "CUDA_UNAVAILABLE")
        torch.cuda.set_device(device)
        total = torch.cuda.get_device_properties(device).total_memory
        require(torch.cuda.memory_allocated(device) == 0, "CUDA_PREALLOCATION_REFUSED")
        allocator_limit = min(CUDA_ALLOCATOR_BYTES, total)
        torch.cuda.set_per_process_memory_fraction(allocator_limit / total, device)
        require(torch.cuda.get_allocator_backend() == "native", "CUDA_ALLOCATOR_INVALID")
        torch.cuda.reset_peak_memory_stats(device)
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
        gpu_name = torch.cuda.get_device_name(device)
    loaded_at = time.perf_counter()
    tokenizer = AutoTokenizer.from_pretrained(str(model_dir), local_files_only=True, trust_remote_code=False,
                                              token=False, use_fast=True)
    require(tokenizer.is_fast, "TOKENIZER_NOT_FAST")
    model = AutoModel.from_pretrained(str(model_dir), local_files_only=True, trust_remote_code=False,
                                     token=False, use_safetensors=True, dtype=torch.float32,
                                     attn_implementation="eager", device_map=None)
    model.eval()
    model.requires_grad_(False)
    model.to(device=device, dtype=torch.float32)
    if gpu:
        torch.cuda.synchronize(device)
    load_seconds = time.perf_counter() - loaded_at
    started = time.perf_counter()
    shapes, count = [], 0
    partial = output / "embeddings.partial.jsonl"
    destination = (contextlib.nullcontext(live_vectors) if live_vectors is not None
                   else partial.open("x", encoding="utf-8", newline="\n"))
    with destination as stream, torch.inference_mode():
        for start in range(0, len(rows), batch_size):
            batch = rows[start:start + batch_size]
            encoded = tokenizer([prefixed_text(row) for row in batch], max_length=512, padding=True,
                                truncation=True, return_tensors="pt")
            encoded = {key: value.to(device) for key, value in encoded.items()}
            mask = encoded["attention_mask"]
            hidden = model(**encoded).last_hidden_state
            require(hidden.shape[0] == len(batch), "MODEL_SHAPE_INVALID")
            normalized = pool_and_normalize(hidden, mask)
            vectors = normalized.cpu().tolist()
            shapes.append({"input": list(mask.shape), "hidden": list(hidden.shape), "output": list(normalized.shape)})
            for row, vector in zip(batch, vectors):
                require(len(vector) == 384 and all(math.isfinite(value) for value in vector)
                        and abs(math.sqrt(sum(value * value for value in vector)) - 1) <= 1e-5,
                        "EMBEDDING_NUMERIC_INVALID")
                stream.write(json.dumps({"id": row["id"], "embedding": vector}, allow_nan=False,
                                        separators=(",", ":")) + "\n")
                count += 1
            del encoded, mask, hidden, normalized
        stream.flush()
        if live_vectors is None:
            os.fsync(stream.fileno())
    if gpu:
        torch.cuda.synchronize(device)
    return {"rowsWritten": count, "batchShapes": shapes, "loadSeconds": load_seconds,
            "inferenceSeconds": time.perf_counter() - started,
            "cudaAllocatorLimitBytes": allocator_limit,
            "cudaPeakAllocatedBytes": torch.cuda.max_memory_allocated(device) if gpu else None,
            "cudaPeakReservedBytes": torch.cuda.max_memory_reserved(device) if gpu else None,
            "cpuPeakAllocation": "NOT_MEASURED", "gpuName": gpu_name,
            "environment": {"python": platform.python_version(), "system": platform.system(),
                            "machine": platform.machine(), "torch": str(torch.__version__),
                            "transformers": transformers.__version__, "tokenizers": tokenizers.__version__,
                            "safetensors": safetensors.__version__, "torchCuda": torch.version.cuda,
                            "torchThreads": torch.get_num_threads(), "torchInteropThreads": torch.get_num_interop_threads()}}


class Arguments(argparse.ArgumentParser):
    def error(self, message):
        raise WorkerError("ARGUMENTS_INVALID")


def main(argv=None) -> int:
    started, output, live = time.perf_counter(), None, False
    try:
        parser = Arguments(description=__doc__, allow_abbrev=False)
        for name in ("model-dir", "manifest", "manifest-sha256", "input", "output-dir", "device"):
            parser.add_argument("--" + name, required=True)
        parser.add_argument("--batch-size", type=int, default=16)
        args = parser.parse_args(argv)
        require(re.fullmatch(r"cpu|cuda:(?:0|[1-9][0-9]?)", args.device) is not None, "DEVICE_INVALID")
        require(1 <= args.batch_size <= 16, "BATCH_SIZE_INVALID")
        model_dir, manifest_path, input_path, candidate = runtime_paths(args)
        candidate.mkdir()
        output = candidate
        live = input_path is None
        index_state(output, "RUNNING", live=live)
        rows, input_report = read_rows(input_path)
        model_report = verify_artifacts(model_dir, manifest_path, args.manifest_sha256)
        offline_environment(output)
        live_vectors = io.StringIO() if live else None
        with quiet_libraries():
            actual = infer(rows, model_dir, output, args.device, args.batch_size, live_vectors)
        # A caller must keep the pinned directory immutable; also detect changed bytes before publication.
        require(verify_artifacts(model_dir, manifest_path, args.manifest_sha256) == model_report,
                "MODEL_CHANGED_DURING_RUN")
        require(actual["rowsWritten"] == len(rows), "OUTPUT_ROW_MISMATCH")
        if live_vectors is None:
            partial = output / "embeddings.partial.jsonl"
            digest = {**file_digest(partial), "path": "embeddings.jsonl"}
            os.rename(partial, output / "embeddings.jsonl")
        else:
            encoded = live_vectors.getvalue().encode("utf-8")
            live_vectors.close()
            require(len(encoded) <= 262144, "OUTPUT_TOO_LARGE")
            digest = {"path": "stdout", "bytes": len(encoded), "sha256": hashlib.sha256(encoded).hexdigest()}
        report = {"format": "memory-e5-report-v1", "status": "complete", "model": model_report,
                  "workerSha256": file_digest(Path(__file__).resolve())["sha256"], "input": input_report,
                  "output": {**digest, "shape": [len(rows), 384], "dtype": "float32"},
                  "policy": {"device": args.device, "batchSize": args.batch_size, "maxLength": 512,
                             "prefix": "KIND_COLON_SPACE_FOR_ALL_LANGUAGES", "pooling": "ATTENTION_MASK_MEAN",
                             "normalization": "L2", "attention": "eager", "training": False,
                             "network": "LOCAL_FILES_ONLY_OFFLINE", "allocatorCapScope": "PYTORCH_CUDA_CACHING_ALLOCATOR_ONLY"},
                  "actual": actual, "durationSeconds": time.perf_counter() - started}
        write_json(output / "report.json", report)
        index_state(output, "COMPLETE", live=live)
        if live:
            sys.stdout.buffer.write(encoded)
            sys.stdout.buffer.flush()
        else:
            print(json.dumps({"status": "complete", "rows": len(rows), "dimension": 384}))
        return 0
    except Exception as error:
        code = str(error) if isinstance(error, WorkerError) else "WORKER_FAILED"
        if output is not None:
            try:
                if not (output / "report.json").exists():
                    write_json(output / "report.json", {"format": "memory-e5-report-v1", "status": "failed",
                                                       "code": code, "durationSeconds": time.perf_counter() - started})
                index_state(output, "FAILED", code, live=live)
            except Exception:
                pass  # Preserve the original files and fixed failure code; never leak exception text.
        print(json.dumps({"status": "failed", "code": code}))
        return 1


if __name__ == "__main__":
    sys.exit(main())
