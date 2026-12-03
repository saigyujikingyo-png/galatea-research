"""Actual CPU PyTorch absorption and small, dtype-preserving tensor records.

No trainer, model loader, persistent owner, permission or activation lives here.
The reference worker is the consumer. This codec is for bounded small tensors,
not the real model's multi-billion-parameter payloads.
"""
from __future__ import annotations

import hashlib
import math
import re
import sys

import torch


DTYPES = {"torch.float32": (torch.float32, 4), "torch.bfloat16": (torch.bfloat16, 2),
          "torch.uint8": (torch.uint8, 1)}
MAX_ELEMENTS = 262144


def require(condition, message):
    if not condition:
        raise ValueError(message)


def finite_tensor(value, dtype, dimensions=None):
    require(isinstance(value, torch.Tensor) and value.device.type == "cpu"
            and value.dtype == dtype and value.numel() <= MAX_ELEMENTS
            and (dimensions is None or value.ndim == dimensions), "TENSOR_CONTRACT")
    require(bool(torch.isfinite(value).all()), "NONFINITE_TENSOR")
    return value


def tensor_record(tensor):
    require(sys.byteorder == "little" and isinstance(tensor, torch.Tensor)
            and str(tensor.dtype) in DTYPES, "TENSOR_DTYPE")
    finite_tensor(tensor, tensor.dtype)
    value = tensor.detach().contiguous()
    raw = bytes(value.reshape(-1).view(torch.uint8).tolist())
    return {"dtype": str(value.dtype), "shape": list(value.shape), "bytes": len(raw),
            "sha256": hashlib.sha256(raw).hexdigest(), "data": raw.hex()}


def restore_tensor(record):
    require(sys.byteorder == "little" and type(record) is dict and set(record) ==
            {"dtype", "shape", "bytes", "sha256", "data"}, "TENSOR_RECORD")
    require(type(record["dtype"]) is str and record["dtype"] in DTYPES, "TENSOR_DTYPE")
    shape = record["shape"]
    require(type(shape) is list and len(shape) <= 4 and
            all(type(size) is int and 0 < size <= MAX_ELEMENTS for size in shape), "TENSOR_SHAPE")
    elements = math.prod(shape)
    require(elements <= MAX_ELEMENTS, "TENSOR_SIZE")
    dtype, width = DTYPES[record["dtype"]]
    require(type(record["bytes"]) is int and record["bytes"] == elements * width
            and type(record["data"]) is str and len(record["data"]) == 2 * elements * width
            and re.fullmatch(r"[0-9a-f]*", record["data"]) is not None, "TENSOR_SIZE")
    raw = bytes.fromhex(record["data"])
    require(type(record["sha256"]) is str and
            hashlib.sha256(raw).hexdigest() == record["sha256"], "TENSOR_HASH")
    value = torch.tensor(list(raw), dtype=torch.uint8).view(dtype).reshape(shape).clone()
    return finite_tensor(value, dtype)


def adapter_delta(a, b, *, alpha_over_rank, scale):
    finite_tensor(a, torch.float32, 2)
    finite_tensor(b, torch.float32, 2)
    require(a.shape[0] > 0 and b.shape[1] == a.shape[0] and a.shape[1] > 0
            and b.shape[0] > 0 and b.shape[0] * a.shape[1] <= MAX_ELEMENTS, "ADAPTER_SHAPE")
    for value, positive in ((alpha_over_rank, True), (scale, False)):
        require(type(value) in (int, float) and math.isfinite(value)
                and (value > 0 if positive else value >= 0), "ADAPTER_SCALE")
    with torch.no_grad():
        # Separate operations freeze the scalar order; no autocast or BF16 master.
        delta = b @ a
        finite_tensor(delta, torch.float32, 2)
        delta = delta * alpha_over_rank
        finite_tensor(delta, torch.float32, 2)
        delta = delta * scale
        finite_tensor(delta, torch.float32, 2)
        return delta.detach().clone()


def absorb_fp32(master, delta):
    finite_tensor(master, torch.float32, 2)
    finite_tensor(delta, torch.float32, 2)
    require(master.shape == delta.shape, "ABSORPTION_SHAPE")
    with torch.no_grad():
        updated = master + delta
        finite_tensor(updated, torch.float32, 2)
        serving = updated.to(torch.bfloat16)
        finite_tensor(serving, torch.bfloat16, 2)
        return updated.detach().clone(), serving.detach().clone()


def accumulate_bf16(direct, delta):
    finite_tensor(direct, torch.bfloat16, 2)
    finite_tensor(delta, torch.float32, 2)
    require(direct.shape == delta.shape, "ABSORPTION_SHAPE")
    with torch.no_grad():
        quantized = delta.to(torch.bfloat16)
        finite_tensor(quantized, torch.bfloat16, 2)
        updated = direct + quantized
        finite_tensor(updated, torch.bfloat16, 2)
        return updated.detach().clone()


def error_metrics(actual, expected):
    require(actual.shape == expected.shape, "METRIC_SHAPE")
    a, e = actual.detach().double(), expected.detach().double()
    require(bool(torch.isfinite(a).all() and torch.isfinite(e).all()), "NONFINITE_METRIC")
    error, norm = a - e, float(torch.linalg.vector_norm(e))
    return {"maxAbs": float(error.abs().max()), "l2": float(torch.linalg.vector_norm(error)),
            "relativeL2": None if norm == 0 else float(torch.linalg.vector_norm(error)) / norm}


def increment_metrics(current, initial, delta, repetitions):
    require(type(repetitions) is int and repetitions >= 0 and
            current.shape == initial.shape == delta.shape, "INCREMENT_CONTRACT")
    actual = current.detach().double() - initial.detach().double()
    requested = delta.detach().double() * repetitions
    denominator = float(requested.square().sum())
    require(math.isfinite(denominator), "NONFINITE_METRIC")
    return {"status": "ZERO_REQUESTED_DELTA" if denominator == 0 else "COMPUTED",
            "realizedProjection": None if denominator == 0 else float((actual * requested).sum()) / denominator,
            "unchangedRequestedElements": int(torch.count_nonzero((requested != 0) & (actual == 0))),
            "requestedElements": int(torch.count_nonzero(requested)),
            "requestedL2": math.sqrt(denominator), "actualL2": float(torch.linalg.vector_norm(actual)),
            **error_metrics(actual, requested)}
