"""Frozen local BGE reranker. Importing this module uses only the standard library.

The caller owns process isolation, the existing once protocol and the real 1800s
process kill. Cooperative deadline checks cannot interrupt a blocked native call.
No download, retry, calibration, candidate ordering, or persistent state lives here.
"""

import time

WORKER_STARTED = time.monotonic()

import datetime
import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import re
import stat
import sys


MODEL_ID = "BAAI/bge-reranker-v2-m3"
REVISION = "953dc6f6f85a1b2dbfca4c34a2796e7dde08d41e"
MANIFEST_FORMAT = "memory-bge-reranker-artifacts-v1"
ARTIFACTS = {
    "config.json": (795, "13dcd6c31d9fec9d1d8e158702072f62d7fa7d312a64b9fe057bec9a08cfe41a"),
    "tokenizer_config.json": (1173, "7e4c1cc848840aeccdd763458c18dd525eb0f795c992e00ebe9c28554e7db2d4"),
    "special_tokens_map.json": (964, "8c785abebea9ae3257b61681b4e6fd8365ceafde980c21970d001e834cf10835"),
    "tokenizer.json": (17098273, "69564b696052886ed0ac63fa393e928384e0f8caada38c1f4864a9bfbf379c15"),
    "model.safetensors": (2271071852, "d9e3e081faff1eefb84019509b2f5558fd74c1a05a2c7db22f74174fcedb5286"),
}
BATCH_SIZE = 2
MAX_LENGTH = 1024
ALLOCATOR_BYTES = 3 * 1024**3
HARDWALL_SECONDS = 1800
HASH_CHUNK_BYTES = 1024 * 1024
MAX_MANIFEST_BYTES = 65536
PARAMETER_COUNT = 567755777
MISSING = object()
TEMPLATE_VERSION = "memory-bge-reranker-template-v1"
TEMPLATE_SHA256 = "eba8712559f9cb5d1a407c6411305733d9a4846315f23f7f9433990e5da0c968"
TEMPLATES = [
    TEMPLATE_VERSION, "{queryText}", "{bodyWindow}",
    "{queryText}\n\n[time_context]\nasOf={asOf}\nasOf is a reference time only. The event or time asked for in the query takes priority.\nnull means unspecified.\n[/time_context]",
    "[record_metadata]\nkind={kind}\ncreatedAt={createdAt}\nvalidFrom={validFrom}\nvalidTo={validTo}\ncreatedAt is record creation time, not event or measurement time.\nnull means unspecified, not latest or indefinitely valid.\n[/record_metadata]\n\n{bodyWindow}",
]
RECIPE = {
    "batchSize": 2, "maxLength": 1024, "dtype": "float16", "attnImplementation": "eager",
    "device": "cuda:0", "padding": "max_length", "paddingSide": "right", "truncation": False,
    "rawQueryMaxTokens": 384, "bodyMaxTokens": 384, "contextQueryMaxTokens": 464,
    "contextDocumentMaxTokens": 556, "specialTokens": 4, "allocatorLimitBytes": 3221225472,
    "hardTimeoutSeconds": 1800,
}
PAIR_FIELDS = ("pairId", "queryId", "memoryId", "revision", "queryText", "asOf",
               "statement", "kind", "createdAt", "validFrom", "validTo")
MAX_PAIRS = 13192
MAX_INPUT_BYTES = 256 * 1024 * 1024
MAX_LINE_BYTES = 65536
MEMORY_KINDS = ("episode", "fact", "preference", "plan", "inference", "self")


class WorkerFailure(Exception):
    def __init__(self, code):
        super().__init__(code)
        self.code = code


def require(condition, code):
    if not condition:
        raise WorkerFailure(code)


class Deadline:
    def __init__(self, started=WORKER_STARTED, clock=time.monotonic):
        self.started = started
        self.clock = clock

    def check(self):
        require(self.clock() - self.started < HARDWALL_SECONDS, "HARDWALL_EXCEEDED")


def _object(pairs):
    result = {}
    for key, value in pairs:
        require(key not in result, "DUPLICATE_JSON_KEY")
        result[key] = value
    return result


def _nonfinite(_value):
    raise WorkerFailure("NONFINITE_JSON_NUMBER")


def strict_json(data):
    try:
        return json.loads(data.decode("utf-8"), object_pairs_hook=_object,
                          parse_constant=_nonfinite)
    except (UnicodeError, ValueError, RecursionError) as exc:
        raise WorkerFailure("INVALID_JSON") from exc


def exact_keys(value, keys, code):
    require(type(value) is dict and set(value) == set(keys), code)


def sha256_bytes(value):
    return hashlib.sha256(value).hexdigest()


def validate_manifest_bytes(data, expected_sha256):
    """Pure manifest validation; this is not acceptance of any artifact payload."""
    require(type(data) is bytes and 0 < len(data) <= MAX_MANIFEST_BYTES,
            "MANIFEST_SIZE")
    require(type(expected_sha256) is str and
            re.fullmatch(r"[0-9a-f]{64}", expected_sha256) is not None,
            "MANIFEST_SHA256_REQUIRED")
    require(sha256_bytes(data) == expected_sha256, "MANIFEST_SHA256_MISMATCH")
    manifest = strict_json(data)
    exact_keys(manifest, ("format", "modelId", "revision", "files"), "MANIFEST_KEYS")
    require(manifest["format"] == MANIFEST_FORMAT and
            manifest["modelId"] == MODEL_ID and manifest["revision"] == REVISION,
            "MODEL_IDENTITY")
    rows = manifest["files"]
    require(type(rows) is list and len(rows) == 5, "ARTIFACT_LIST")
    seen = set()
    for row in rows:
        exact_keys(row, ("path", "bytes", "sha256"), "ARTIFACT_KEYS")
        name = row["path"]
        require(type(name) is str and name in ARTIFACTS, "ARTIFACT_PATH")
        require(name not in seen, "DUPLICATE_ARTIFACT")
        seen.add(name)
        size, digest = ARTIFACTS[name]
        require(type(row["bytes"]) is int and row["bytes"] == size and
                row["sha256"] == digest, "ARTIFACT_PIN")
    require(seen == set(ARTIFACTS), "ARTIFACT_LIST")
    return manifest


def _regular(path):
    info = path.lstat()
    require(stat.S_ISREG(info.st_mode) and
            not (getattr(info, "st_file_attributes", 0) & 0x400), "ARTIFACT_NOT_REGULAR")
    return info


def hash_stream(stream, expected_bytes, deadline):
    """Hash actual bytes with <=1MiB reads and at most expected_bytes+1 consumed.

    The 2,271,071,852-byte weight is valid; there is deliberately no 2GiB cap.
    This helper is separately testable on synthetic streams, without real assets.
    """
    require(type(expected_bytes) is int and expected_bytes >= 0, "ARTIFACT_SIZE")
    digest = hashlib.sha256()
    count = 0
    while True:
        deadline.check()
        chunk = stream.read(min(HASH_CHUNK_BYTES, expected_bytes - count + 1))
        require(type(chunk) is bytes, "ARTIFACT_READ")
        if not chunk:
            break
        count += len(chunk)
        require(count <= expected_bytes, "ARTIFACT_SIZE_MISMATCH")
        digest.update(chunk)
    require(count == expected_bytes, "ARTIFACT_SIZE_MISMATCH")
    deadline.check()
    return {"bytes": count, "sha256": digest.hexdigest()}


def verify_artifacts(asset_dir, manifest_path, manifest_sha256, deadline, progress):
    """Verify a private, caller-frozen directory before any third-party import.

    The caller must keep the directory immutable through loading/inference; hashes
    alone cannot prevent another process replacing files after verification.
    progress retains completed checks on failure, without claiming unchecked files.
    """
    deadline.check()
    base = Path(asset_dir)
    require(base.is_dir() and not base.is_symlink() and
            not (getattr(base.lstat(), "st_file_attributes", 0) & 0x400), "ASSET_DIRECTORY")
    base = base.resolve(strict=True)
    manifest_file = Path(manifest_path)
    _regular(manifest_file)
    with manifest_file.open("rb") as handle:
        data = handle.read(MAX_MANIFEST_BYTES + 1)
    manifest = validate_manifest_bytes(data, manifest_sha256)
    progress["manifest"] = "VERIFIED"
    allowed = set(ARTIFACTS)
    if manifest_file.resolve(strict=True).parent == base:
        require(manifest_file.name not in allowed, "MANIFEST_PATH")
        allowed.add(manifest_file.name)
    entries = set()
    for path in base.iterdir():
        require(path.name in allowed and len(entries) < len(allowed), "ASSET_DIRECTORY_CONTENTS")
        entries.add(path.name)
    require(entries == allowed, "ASSET_DIRECTORY_CONTENTS")
    progress["files"] = []
    for row in manifest["files"]:
        deadline.check()
        path = base / row["path"]
        before = _regular(path)
        require(path.resolve(strict=True).parent == base, "ARTIFACT_PATH")
        require(before.st_size == row["bytes"], "ARTIFACT_SIZE_MISMATCH")
        with path.open("rb") as handle:
            opened = os.fstat(handle.fileno())
            require((opened.st_dev, opened.st_ino, opened.st_size, opened.st_mtime_ns) ==
                    (before.st_dev, before.st_ino, before.st_size, before.st_mtime_ns),
                    "ARTIFACT_CHANGED")
            actual = hash_stream(handle, row["bytes"], deadline)
            after = os.fstat(handle.fileno())
        now = _regular(path)
        require(all((item.st_dev, item.st_ino, item.st_size, item.st_mtime_ns) ==
                    (before.st_dev, before.st_ino, before.st_size, before.st_mtime_ns)
                    for item in (after, now)), "ARTIFACT_CHANGED")
        require(actual["sha256"] == row["sha256"], "ARTIFACT_SHA256_MISMATCH")
        progress["files"].append({"path": row["path"], **actual})
    progress["status"] = "VERIFIED"
    deadline.check()
    return base


def utc_text(value):
    if value is None:
        return "null"
    require(type(value) is str, "INVALID_TIME")
    try:
        if re.fullmatch(r"\d{4}-\d{2}-\d{2}", value):
            date = datetime.date.fromisoformat(value)
            parsed = datetime.datetime.combine(date, datetime.time(), datetime.timezone.utc)
        else:
            require(re.fullmatch(r"\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}(?:\.\d{1,3})?(?:Z|[+-]\d{2}:\d{2})",
                                 value) is not None, "INVALID_TIME")
            parsed = datetime.datetime.fromisoformat(value.replace("Z", "+00:00"))
        result = parsed.astimezone(datetime.timezone.utc).isoformat(timespec="milliseconds")
        return result.replace("+00:00", "Z")
    except (ValueError, OverflowError) as exc:
        raise WorkerFailure("INVALID_TIME") from exc


def context_text(query, window, kind, as_of, created_at, valid_from, valid_to):
    require(type(kind) is str, "INVALID_KIND")
    def date_json(value):
        return "null" if value is None else json.dumps(utc_text(value), ensure_ascii=False)
    fields = {"queryText": query, "bodyWindow": window,
              "kind": json.dumps(kind, ensure_ascii=False, separators=(",", ":")),
              "asOf": date_json(as_of), "createdAt": date_json(created_at),
              "validFrom": date_json(valid_from), "validTo": date_json(valid_to)}
    # format_map does not reinterpret braces in substituted query/body/kind text.
    cq = TEMPLATES[3].format_map(fields)
    cd = TEMPLATES[4].format_map(fields)
    prefix = TEMPLATES[4].format_map({**fields, "bodyWindow": ""})
    return cq, cd, prefix


def count_state(state="NOT_COMPUTED", value=None):
    return {"state": state, "value": value}


def _text_observation(value):
    observation = {"state": "MISSING", "bytes": None, "sha256": None,
                   "characters": None, "tokens": count_state()}
    if value is MISSING:
        return observation
    if type(value) is not str:
        observation["state"] = "INVALID"
        return observation
    try:
        encoded = value.encode("utf-8", errors="strict")
    except UnicodeError:
        observation["state"] = "INVALID"
        return observation
    observation.update(state="EMPTY" if value == "" else "PRESENT",
                       bytes=len(encoded), sha256=sha256_bytes(encoded), characters=len(value))
    return observation


def _ids(encoding):
    require(isinstance(encoding, dict) or hasattr(encoding, "keys"), "TOKENIZER_OUTPUT")
    ids = encoding.get("input_ids")
    require(type(ids) is list and all(type(i) is int and i >= 0 for i in ids), "TOKENIZER_IDS")
    return ids


def _encode(tokenizer, text, deadline, offsets=False):
    deadline.check()
    value = tokenizer(text, add_special_tokens=False, padding=False, truncation=False,
                      return_offsets_mapping=offsets, return_attention_mask=False,
                      return_token_type_ids=False)
    deadline.check()
    return _ids(value), value.get("offset_mapping")


def prefix_window(text, ids, offsets):
    """Use original Python Unicode codepoint offsets; never decode token IDs.

    The first 384 offsets determine exactly one endpoint, even for overlapping or
    repeated spans from byte tokens/normalization. Re-encoding this original prefix
    may exceed 384: that is a rejection, never a search for a smaller window.
    """
    require(type(offsets) is list and len(offsets) == len(ids), "TOKENIZER_OFFSETS")
    previous_start = previous_end = 0
    for span in offsets:
        require(type(span) in (tuple, list) and len(span) == 2 and
                all(type(i) is int for i in span), "TOKENIZER_OFFSETS")
        start, end = span
        require(0 <= start <= end <= len(text) and start >= previous_start and
                end >= previous_end, "TOKENIZER_OFFSETS")
        previous_start, previous_end = start, end
    if len(ids) <= 384:
        return text, len(text), False
    boundary = offsets[383][1]
    return text[:boundary], boundary, True


def _pair_ids(tokenizer, query, document, deadline):
    deadline.check()
    value = tokenizer(query, document, add_special_tokens=True, padding=False,
                      truncation=False, return_attention_mask=False, return_token_type_ids=False)
    deadline.check()
    return _ids(value)


def prepare_text(tokenizer, query=MISSING, body=MISSING, *, kind, as_of,
                 created_at, valid_from, valid_to, deadline):
    """Protocol-independent preparation; report survives every failure.

    The adapter supplies query.asOf, never a snapshot/read clock. Both arms are
    validated together before any dispatch; the private texts are not a wire schema.
    """
    report = {"query": _text_observation(query), "body": _text_observation(body),
              "window": {"charStart": None, "charEnd": None, "byteStart": None,
                         "byteEnd": None, "sha256": None, "truncated": None,
                         "tokens": count_state()},
              "arms": {arm: {key: count_state() for key in
                       ("queryTokens", "documentTokens", "pairTokens", "specialTokens",
                        "queryMetadataTokens", "documentMetadataTokens")}
                       for arm in ("raw", "context")}}
    result = {"status": "FAILED", "reason": None, "report": report, "texts": {}}
    pending = None
    try:
        require(getattr(tokenizer, "is_fast", False) is True, "FAST_TOKENIZER_REQUIRED")
        for field in ("query", "body"):
            require(report[field]["state"] not in ("MISSING", "INVALID"), field.upper() + "_" + report[field]["state"])
        pending = report["query"]["tokens"]
        query_ids, _ = _encode(tokenizer, query, deadline)
        pending.update(state="COMPUTED", value=len(query_ids))
        report["arms"]["raw"]["queryTokens"].update(state="COMPUTED", value=len(query_ids))
        pending = report["body"]["tokens"]
        body_ids, offsets = _encode(tokenizer, body, deadline, offsets=True)
        pending.update(state="COMPUTED", value=len(body_ids))
        pending = None
        require(len(query_ids) <= 384, "RAW_QUERY_BUDGET")
        window, end, truncated = prefix_window(body, body_ids, offsets)
        window_bytes = window.encode("utf-8")
        report["window"].update(charStart=0, charEnd=end, byteStart=0,
                                byteEnd=len(window_bytes), sha256=sha256_bytes(window_bytes),
                                truncated=truncated)
        pending = report["window"]["tokens"]
        window_ids, _ = _encode(tokenizer, window, deadline)
        pending.update(state="COMPUTED", value=len(window_ids))
        pending = None
        require(len(window_ids) <= 384, "BODY_WINDOW_RETOKENIZATION_BUDGET")
        cq, cd, prefix = context_text(query, window, kind, as_of, created_at, valid_from, valid_to)
        for arm, q, d, qlimit, dlimit in (("raw", query, window, 384, 384),
                                        ("context", cq, cd, 464, 556)):
            counts = report["arms"][arm]
            pending = counts["queryTokens"]
            qids, _ = _encode(tokenizer, q, deadline)
            pending.update(state="COMPUTED", value=len(qids))
            pending = counts["documentTokens"]
            dids, _ = _encode(tokenizer, d, deadline)
            pending.update(state="COMPUTED", value=len(dids))
            for name, text in (("queryMetadataTokens", cq[len(query):]),
                               ("documentMetadataTokens", prefix)):
                pending = counts[name]
                metadata_ids = _encode(tokenizer, text, deadline)[0] if arm == "context" else []
                pending.update(state="COMPUTED", value=len(metadata_ids))
            pending = counts["pairTokens"]
            ids = _pair_ids(tokenizer, q, d, deadline)
            pending.update(state="COMPUTED", value=len(ids))
            pending = None
            counts["specialTokens"].update(state="COMPUTED", value=len(ids) - len(qids) - len(dids))
            require(len(qids) <= qlimit, arm.upper() + "_QUERY_BUDGET")
            require(len(dids) <= dlimit, arm.upper() + "_DOCUMENT_BUDGET")
            require(len(ids) <= MAX_LENGTH, arm.upper() + "_PAIR_BUDGET")
            require(ids == [0] + qids + [2, 2] + dids + [2], "PAIR_SPECIAL_TOKENS")
            result["texts"][arm] = {"query": q, "document": d, "ids": ids}
        result["status"] = "READY"
    except Exception as exc:
        if pending is not None and pending["state"] == "NOT_COMPUTED":
            pending.update(state="FAILED")
        result["reason"] = exc.code if isinstance(exc, WorkerFailure) else "PREPARATION_FAILED"
    return result


class NativeRuntime:
    def __init__(self, torch, tokenizer, model, deadline):
        self.torch, self.tokenizer, self.model, self.deadline = torch, tokenizer, model, deadline
        self.stats = {"forwardCalls": 0, "forwardReturns": 0, "batchSizes": [],
                      "scoredPairs": 0, "controlForwardCalls": 0}
        self.stopped = False
        self.last_padding = []

    def score(self, texts):
        self.last_padding = []
        require(not self.stopped, "WORKER_STOPPED")
        try:
            self.deadline.check()
            require(0 < len(texts) <= BATCH_SIZE, "BATCH_SIZE")
            encoded = self.tokenizer([x["query"] for x in texts], [x["document"] for x in texts],
                                     add_special_tokens=True, padding="max_length", max_length=MAX_LENGTH,
                                     truncation=False, return_tensors="pt", return_attention_mask=True,
                                     return_token_type_ids=False)
            self.deadline.check()
            ids, mask = encoded["input_ids"], encoded["attention_mask"]
            require(tuple(ids.shape) == (len(texts), MAX_LENGTH) and
                    tuple(mask.shape) == (len(texts), MAX_LENGTH), "BATCH_SHAPE")
            for expected, actual, attention in zip(texts, ids.tolist(), mask.tolist()):
                n = len(expected["ids"])
                require(n <= MAX_LENGTH and actual == expected["ids"] + [1] * (MAX_LENGTH - n)
                        and attention == [1] * n + [0] * (MAX_LENGTH - n), "BATCH_RIGHT_PADDING")
                self.last_padding.append(attention.count(0))
            inputs = {"input_ids": ids.to("cuda:0"), "attention_mask": mask.to("cuda:0")}
            self.deadline.check()
            with self.torch.inference_mode():
                self.deadline.check()
                self.stats["forwardCalls"] += 1
                self.stats["batchSizes"].append(len(texts))
                output = self.model(**inputs, return_dict=True)
                self.stats["forwardReturns"] += 1
                self.deadline.check()
                logits = output.logits
                require(tuple(logits.shape) == (len(texts), 1), "LOGIT_SHAPE")
                require(bool(self.torch.isfinite(logits).all().item()), "NONFINITE_LOGIT")
                scores = logits[:, 0].float().cpu().tolist()
            self.deadline.check()
            require(len(scores) == len(texts) and all(type(x) in (int, float) and math.isfinite(x)
                                                    for x in scores), "NONFINITE_LOGIT")
            self.stats["scoredPairs"] += len(scores)
            return scores
        except BaseException:
            # A failed/unknown invocation permanently closes this in-memory runtime.
            self.stopped = True
            raise


def load_native_model(asset_dir, deadline, progress):
    """The only real torch/transformers import site; never called by import itself.

    Only call after verify_artifacts. Tests install standard-library fake modules;
    they do not import or execute the installed torch, tokenizer, model or GPU.
    """
    deadline.check()
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["TRANSFORMERS_OFFLINE"] = "1"
    os.environ["HF_HUB_DISABLE_TELEMETRY"] = "1"
    import torch
    from transformers import AutoModelForSequenceClassification, AutoTokenizer

    deadline.check()
    require(torch.cuda.is_available(), "CUDA_UNAVAILABLE")
    total = torch.cuda.get_device_properties(0).total_memory
    require(type(total) is int and total >= ALLOCATOR_BYTES, "CUDA_ALLOCATOR_CAP")
    torch.cuda.set_per_process_memory_fraction(ALLOCATOR_BYTES / total, 0)
    torch.cuda.reset_peak_memory_stats(0)
    progress["allocatorBytes"] = ALLOCATOR_BYTES
    deadline.check()
    tokenizer = AutoTokenizer.from_pretrained(str(asset_dir), use_fast=True, from_slow=False,
                                               local_files_only=True, trust_remote_code=False, token=False)
    deadline.check()
    require(tokenizer.is_fast is True, "FAST_TOKENIZER_REQUIRED")
    tokenizer.padding_side = "right"
    require(tokenizer.num_special_tokens_to_add(pair=True) == 4 and
            (tokenizer.bos_token_id, tokenizer.eos_token_id, tokenizer.pad_token_id) == (0, 2, 1),
            "TOKENIZER_CONFIGURATION")
    progress["tokenizer"] = "LOADED"
    model, info = AutoModelForSequenceClassification.from_pretrained(
        str(asset_dir), dtype=torch.float16, use_safetensors=True, local_files_only=True,
        trust_remote_code=False, token=False, attn_implementation="eager", output_loading_info=True)
    deadline.check()
    # Transformers 4.57 uses lists; 5.8 uses sets for the three key diagnostics.
    # error_msgs remains an exact list in both versions.
    require(type(info) is dict and all(key in info and type(info[key]) in (list, set) and not info[key]
                                     for key in ("missing_keys", "unexpected_keys", "mismatched_keys"))
            and "error_msgs" in info and type(info["error_msgs"]) is list and not info["error_msgs"],
            "MODEL_LOADING_INFO")
    config = model.config
    require(config.model_type == "xlm-roberta" and config.num_labels == 1 and
            config.architectures == ["XLMRobertaForSequenceClassification"] and
            config.max_position_embeddings == 8194 and config.hidden_size == 1024 and
            config.num_hidden_layers == 24 and config._attn_implementation == "eager" and
            (config.bos_token_id, config.eos_token_id, config.pad_token_id) == (0, 2, 1),
            "MODEL_CONFIGURATION")
    # Upstream _name_or_path='BAAI/bge-m3' is expected and is not a model-ID pin.
    parameters = list(model.parameters())
    require(sum(p.numel() for p in parameters) == PARAMETER_COUNT and
            all(p.dtype == torch.float16 for p in parameters), "MODEL_PARAMETERS")
    deadline.check()
    model.to("cuda:0").eval()
    deadline.check()
    require(model.training is False and all(p.dtype == torch.float16 and
            p.device.type == "cuda" and p.device.index == 0 for p in model.parameters()),
            "MODEL_DEVICE_DTYPE")
    require(all(b.device.type == "cuda" and b.device.index == 0 and
                (not b.is_floating_point() or b.dtype == torch.float16) for b in model.buffers()),
            "MODEL_BUFFER_DEVICE_DTYPE")
    progress["model"] = "LOADED"
    return NativeRuntime(torch, tokenizer, model, deadline)


def _json_bytes(value):
    return json.dumps(value, ensure_ascii=False, separators=(",", ":"), allow_nan=False).encode("utf-8")


def validate_pair(row):
    exact_keys(row, PAIR_FIELDS, "PAIR_FIELDS")
    require(type(row["revision"]) is int and row["revision"] == 1, "PAIR_REVISION")
    for field in ("queryId", "memoryId"):
        require(type(row[field]) is str and
                re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._:-]{0,119}", row[field]) is not None,
                "PAIR_IDENTITY")
    expected = sha256_bytes(_json_bytes([row["queryId"], row["memoryId"], 1]))
    require(row["pairId"] == expected, "PAIR_ID_HASH")
    for field in ("queryText", "statement", "kind"):
        require(type(row[field]) is str, "PAIR_TEXT_TYPE")
        try:
            row[field].encode("utf-8", errors="strict")
        except UnicodeError as exc:
            raise WorkerFailure("PAIR_TEXT_UNICODE") from exc
    for field, limit in (("queryText", 256), ("statement", 4096)):
        require(len(row[field].encode("utf-16-le")) // 2 <= limit and "\0" not in row[field], "PAIR_TEXT_LIMIT")
    require(bool(row["queryText"].strip()), "PAIR_QUERY_EMPTY")
    require(row["kind"] in MEMORY_KINDS, "PAIR_KIND")
    for field in ("asOf", "validFrom", "validTo"):
        require(row[field] is None or (type(row[field]) is str and
                re.fullmatch(r"\d{4}-\d{2}-\d{2}", row[field]) is not None), "PAIR_DAY")
        utc_text(row[field])
    require(row["createdAt"] is None or (type(row["createdAt"]) is str and
            len(row["createdAt"]) <= 40 and "T" in row["createdAt"]), "PAIR_CREATED_AT")
    utc_text(row["createdAt"])
    require(row["validFrom"] is None or row["validTo"] is None or row["validFrom"] <= row["validTo"],
            "PAIR_VALIDITY")
    return row


def read_pairs(path, expected_sha256, deadline, measurement):
    require(type(expected_sha256) is str and re.fullmatch(r"[0-9a-f]{64}", expected_sha256) is not None,
            "INPUT_SHA256_REQUIRED")
    source = Path(path)
    require(_regular(source).st_size <= MAX_INPUT_BYTES, "INPUT_SIZE_LIMIT")
    # Hash even invalid wire in full, then parse the same open descriptor. The
    # second digest detects changes during parsing; no inferred byte counts.
    with source.open("rb") as handle:
        size = os.fstat(handle.fileno()).st_size
        require(size <= MAX_INPUT_BYTES, "INPUT_SIZE_LIMIT")
        actual = hash_stream(handle, size, deadline)
        measurement.update(sha256=actual["sha256"], bytes=actual["bytes"])
        require(actual["sha256"] == expected_sha256, "INPUT_SHA256_MISMATCH")
        handle.seek(0)
        rows, seen = [], set()
        second = hashlib.sha256()
        consumed = 0
        while True:
            deadline.check()
            line = handle.readline(MAX_LINE_BYTES + 1)
            if not line:
                break
            require(len(line) <= MAX_LINE_BYTES, "INPUT_LINE_LIMIT")
            consumed += len(line)
            require(consumed <= MAX_INPUT_BYTES, "INPUT_SIZE_LIMIT")
            second.update(line)
            require(len(rows) < MAX_PAIRS, "PAIR_LIMIT")
            row = validate_pair(strict_json(line))
            require(row["pairId"] not in seen, "DUPLICATE_PAIR")
            seen.add(row["pairId"])
            rows.append(row)
        require(second.hexdigest() == actual["sha256"], "INPUT_CHANGED")
    measurement["pairs"] = len(rows)
    return rows


TOKEN_NUMBERS = ("queryTokensOriginal", "bodyTokensOriginal", "bodyTokensUsed",
                 "bodyWindowEndCodePoints", "bodyWindowBytes", "queryTokens", "documentTokens",
                 "pairTokens", "paddingTokens", "queryMetadataTokens", "documentMetadataTokens")


def token_row(pair, arm):
    body = _text_observation(pair.get("statement", MISSING))
    return {"pairId": pair["pairId"], "queryId": pair["queryId"], "memoryId": pair["memoryId"],
            "revision": pair["revision"], "arm": arm, "status": "not_run", "reason": None,
            "bodyStatus": {"PRESENT": "present", "EMPTY": "empty", "MISSING": "missing"}.get(body["state"], "missing"),
            "bodyBytes": body["bytes"], "bodySha256": body["sha256"],
            **{key: None for key in TOKEN_NUMBERS}, "bodyWindowSha256": None, "bodyTruncated": None}


def update_token_row(row, prepared):
    report, arm = prepared["report"], row["arm"]
    counts, window = report["arms"][arm], report["window"]
    row.update(queryTokensOriginal=report["query"]["tokens"]["value"],
               bodyTokensOriginal=report["body"]["tokens"]["value"],
               bodyTokensUsed=window["tokens"]["value"], bodyWindowEndCodePoints=window["charEnd"],
               bodyWindowBytes=window["byteEnd"], bodyWindowSha256=window["sha256"],
               bodyTruncated=window["truncated"])
    for key in ("queryTokens", "documentTokens", "pairTokens", "queryMetadataTokens", "documentMetadataTokens"):
        row[key] = counts[key]["value"]


def initial_report(manifest_sha256):
    return {"format": "memory-bge-reranker-report-v1", "status": "failed", "error": None,
            "workerSha256": None, "template": {"version": TEMPLATE_VERSION, "sha256": TEMPLATE_SHA256},
            "recipe": dict(RECIPE), "model": {"modelId": MODEL_ID, "revision": REVISION,
            "manifestSha256": manifest_sha256, "files": None},
            "input": {"sha256": None, "bytes": None, "pairs": None},
            "output": {"sha256": None, "bytes": None, "rows": None},
            "execution": {"forwardCalls": 0, "batchSizes": [], "elapsedSeconds": None,
                          "peakAllocatedBytes": None, "peakReservedBytes": None}, "tokenization": []}


def run_job(args, deadline=None):
    """One job, one load, sequential B2 per arm. The outer caller owns once/kill."""
    deadline = deadline or Deadline()
    report = initial_report(args.manifest_sha256)
    output_dir = Path(args.output_dir)
    # Refuse an existing directory before opening or changing any file in it.
    output_dir.mkdir(parents=False, exist_ok=False)
    score_path = output_dir / "scores.jsonl"
    runtime, output_handle = None, None
    rows_written = 0
    budget_rejected = False
    failure = None
    try:
        deadline.check()
        report["workerSha256"] = sha256_bytes(Path(__file__).read_bytes())
        require(sha256_bytes(_json_bytes(TEMPLATES)) == TEMPLATE_SHA256, "TEMPLATE_SHA256_MISMATCH")
        pairs = read_pairs(args.input, args.input_sha256, deadline, report["input"])
        n = len(pairs)
        report["tokenization"] = [token_row(pair, arm) for arm in ("raw", "context") for pair in pairs]
        deadline.check()
        # Even early failures have an actual empty output when it could be created.
        output_handle = score_path.open("xb", buffering=0)
        progress = {}
        asset_dir = verify_artifacts(args.model_root, args.manifest, args.manifest_sha256, deadline, progress)
        report["model"]["files"] = [{"path": name, "bytes": pin[0], "sha256": pin[1]}
                                     for name, pin in ARTIFACTS.items()]
        runtime = load_native_model(asset_dir, deadline, progress)
        prepared_pairs = []
        for i, pair in enumerate(pairs):
            deadline.check()
            prepared = prepare_text(runtime.tokenizer, pair["queryText"], pair["statement"],
                                    kind=pair["kind"], as_of=pair["asOf"], created_at=pair["createdAt"],
                                    valid_from=pair["validFrom"], valid_to=pair["validTo"], deadline=deadline)
            prepared_pairs.append(prepared)
            for row in (report["tokenization"][i], report["tokenization"][n + i]):
                update_token_row(row, prepared)
                if prepared["status"] != "READY":
                    row["reason"] = prepared["reason"]
                    row["status"] = "rejected" if prepared["reason"].endswith("_BUDGET") else "not_run"
            if prepared["status"] != "READY":
                if prepared["reason"].endswith("_BUDGET"):
                    budget_rejected = True
                    if report["error"] is None:
                        report["error"] = prepared["reason"]
                else:
                    raise WorkerFailure(prepared["reason"])
        for arm_index, arm in enumerate(("raw", "context")):
            pending = [i for i, p in enumerate(prepared_pairs) if p["status"] == "READY"]
            for start in range(0, len(pending), BATCH_SIZE):
                indices = pending[start:start + BATCH_SIZE]
                deadline.check()
                token_rows = [report["tokenization"][arm_index * n + i] for i in indices]
                calls_before = runtime.stats["forwardCalls"]
                try:
                    scores = runtime.score([prepared_pairs[i]["texts"][arm] for i in indices])
                except BaseException as exc:
                    code = exc.code if isinstance(exc, WorkerFailure) else "MODEL_FORWARD_FAILED"
                    for row in token_rows:
                        row.update(status="failed" if runtime.stats["forwardCalls"] > calls_before else "not_run",
                                   reason=code)
                    raise
                finally:
                    for row, padding in zip(token_rows, runtime.last_padding):
                        row["paddingTokens"] = padding
                for i, row, score in zip(indices, token_rows, scores):
                    encoded = _json_bytes({"pairId": pairs[i]["pairId"], "arm": arm, "score": score}) + b"\n"
                    require(output_handle.write(encoded) == len(encoded), "OUTPUT_WRITE_FAILED")
                    rows_written += 1
                    row.update(status="scored", reason=None)
        deadline.check()
        report["status"] = "partial" if budget_rejected else "complete"
    except BaseException as exc:
        failure = exc.code if isinstance(exc, WorkerFailure) else type(exc).__name__
        report["error"] = failure
        report["status"] = "partial" if rows_written else "failed"
    finally:
        if runtime is not None:
            report["execution"].update(forwardCalls=runtime.stats["forwardCalls"],
                                       batchSizes=list(runtime.stats["batchSizes"]))
            for key, reader in (("peakAllocatedBytes", runtime.torch.cuda.max_memory_allocated),
                                ("peakReservedBytes", runtime.torch.cuda.max_memory_reserved)):
                try:
                    value = reader(0)
                    require(type(value) is int and value >= 0, "CUDA_PEAK_STATISTICS")
                    report["execution"][key] = value
                except Exception:
                    failure = failure or "CUDA_PEAK_STATISTICS"
        if output_handle is not None:
            try:
                output_handle.close()
                # Reporting remains possible after a cooperative deadline fired.
                # This bounded streaming hash makes no further model dispatch.
                digest, length = hashlib.sha256(), 0
                with score_path.open("rb") as handle:
                    while True:
                        chunk = handle.read(HASH_CHUNK_BYTES)
                        if not chunk:
                            break
                        digest.update(chunk)
                        length += len(chunk)
                report["output"].update(sha256=digest.hexdigest(), bytes=length, rows=rows_written)
            except Exception:
                failure = failure or "OUTPUT_FINALIZATION_FAILED"
        if failure is not None:
            report["error"] = failure
            report["status"] = "partial" if rows_written else "failed"
        for row in report["tokenization"]:
            if row["status"] == "not_run":
                row["reason"] = failure or "NOT_DISPATCHED"
        report["execution"]["elapsedSeconds"] = max(0.0, deadline.clock() - deadline.started)
        if report["execution"]["elapsedSeconds"] >= HARDWALL_SECONDS and report["status"] == "complete":
            report["status"], report["error"] = "partial", "HARDWALL_EXCEEDED"
        with (output_dir / "report.json").open("xb") as handle:
            handle.write(_json_bytes(report) + b"\n")
    return report


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    for name in ("model-root", "manifest", "manifest-sha256", "input", "input-sha256", "output-dir"):
        parser.add_argument("--" + name, required=True)
    args = parser.parse_args(argv)
    try:
        report = run_job(args)
    except BaseException as exc:
        # No raw request, path, or exception message is copied to diagnostics.
        code = exc.code if isinstance(exc, WorkerFailure) else type(exc).__name__
        print(_json_bytes({"status": "failed", "error": code}).decode("utf-8"), file=sys.stderr)
        return 1
    return 0 if report["status"] == "complete" else 1


if __name__ == "__main__":
    sys.exit(main())
