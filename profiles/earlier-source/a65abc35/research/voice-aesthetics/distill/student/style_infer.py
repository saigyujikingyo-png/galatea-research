# coding=utf-8
# Galatea G6: inference helper for the student-side style entry (STYLE-SPACE.zh-CN.md sections 6.2, 7).
"""Use a fine-tuned checkpoint (sft_12hz.py, G6 copy) together with its style adapter.

The checkpoint's codec-embedding row 3000 holds the plain speaker embedding.  For one utterance the row
is swapped to row3000 + style(clip(s)) and restored afterwards.  s is clipped to the target box here, and
only here (training uses its labels as given).  A missing or malformed s uses the origin, logged (lock
check R3.P2).  The adapter sidecar is required: before swapping, row 3000 is checked against the sha256
recorded for the dtype the model was loaded in, which binds the adapter to its checkpoint.

The swap edits the model in place: run one utterance at a time per model (not thread-safe), and let
generate_fn return finished outputs (a generator would run after the row is restored).  Synthesise with
language "Auto" and non_streaming_mode=True (generate_custom_voice defaults), the prompt layout the
fine-tune used: speaker embedding at codec position 6.

    adapter, sidecar = load_style_adapter(ckpt_dir, map_location="cuda:0")
    verify_checkpoint(ckpt_dir, sidecar)
    tts = Qwen3TTSModel.from_pretrained(ckpt_dir, device_map="cuda:0", dtype=torch.bfloat16)
    wavs, sr = generate_with_style(tts, adapter, [-0.8, 0.6, 0.6, -0.3], tts.generate_custom_voice,
                                   text="...", speaker="speaker_test", sidecar=sidecar)
"""
from __future__ import annotations

import collections.abc
import contextlib
import inspect
import logging
from typing import Any, Callable, Dict, Iterator, Optional, Tuple

import torch

from style_adapter import (
    NORM_BOUND_RATIO,
    OK,
    ORIGIN,
    SPEAKER_ROW,
    StyleAdapter,
    clip_to_target_box,
    coerce_style,
    tensor_sha256,
    verify_checkpoint,  # noqa: F401  (re-exported for callers)
)

LOG = logging.getLogger("g6.style")


def resolve_style(s: Any) -> Tuple[Tuple[float, ...], Dict[str, Any]]:
    """clip(s) to the target box; a missing or malformed s gives the origin, logged (R3.P2)."""
    values, status, detail = coerce_style(s)
    if status != OK:
        LOG.warning("[G6][R3.P2] style %s (%s) at inference: using origin [0, 0, 0, 0]", status, detail)
        return ORIGIN, {"status": status, "requested": None, "used": list(ORIGIN), "clipped": False}
    used = clip_to_target_box(values)
    clipped = used != values
    if clipped:
        LOG.info("[G6] style clipped to the target box: %s -> %s", list(values), list(used))
    return used, {"status": OK, "requested": list(values), "used": list(used), "clipped": clipped}


@torch.no_grad()
def styled_speaker_row(
    row3000: torch.Tensor,
    adapter: StyleAdapter,
    s: Any,
    *,
    norm_bound_ratio: float = NORM_BOUND_RATIO,
    return_info: bool = False,
):
    """Return row3000 + style(clip(s)) in row3000's dtype and device (sum formed in fp32)."""
    used, info = resolve_style(s)
    weight = adapter.fc1.weight
    offset = adapter(torch.tensor([used], dtype=weight.dtype, device=weight.device))[0]
    base = row3000.detach().float()
    offset = offset.to(device=base.device, dtype=torch.float32)
    out = (base + offset).to(row3000.dtype)
    ratio = float(torch.linalg.vector_norm(offset) / torch.linalg.vector_norm(base).clamp_min(1e-12))
    info["norm_ratio"] = ratio
    info["over_norm_bound"] = ratio > norm_bound_ratio
    if info["over_norm_bound"]:
        LOG.warning("[G6] ||style(s)|| / ||row3000|| = %.3f exceeds the trained bound %.2f", ratio, norm_bound_ratio)
    return (out, info) if return_info else out


def codec_embedding_of(model: Any) -> torch.nn.Embedding:
    """The talker codec embedding of a Qwen3TTSModel wrapper or of the inner model."""
    root = model
    if not hasattr(root, "talker") and hasattr(getattr(model, "model", None), "talker"):
        root = model.model
    return root.talker.model.codec_embedding


def verify_speaker_row(row: torch.Tensor, sidecar: Dict[str, Any]) -> None:
    """Raise unless row equals the saved row 3000 in the dtype it was actually loaded in."""
    hashes = ((sidecar or {}).get("speaker_row") or {}).get("sha256") or {}
    dtype_name = str(row.dtype).replace("torch.", "")
    expected = hashes.get(dtype_name)
    if expected is None:
        raise ValueError(
            "sidecar has no row-%d sha256 for the loaded dtype %s (has %s)" % (SPEAKER_ROW, dtype_name, sorted(hashes))
        )
    actual = tensor_sha256(row)
    if actual != expected:
        raise ValueError(
            "speaker row (%s) does not match the adapter's checkpoint: sha256 %s != %s" % (dtype_name, actual, expected)
        )


def _require_sidecar(sidecar: Optional[Dict[str, Any]], where: str) -> Dict[str, Any]:
    if sidecar is None:
        raise ValueError("%s needs the adapter sidecar (load_style_adapter returns it)" % where)
    return sidecar


_ALIGNMENT_WARNED = set()


def warn_if_not_inference_alignment(sidecar: Dict[str, Any]) -> None:
    """Warn (once per adapter) when it was trained with an alignment other than "inference"."""
    alignment = sidecar.get("alignment")
    if alignment == "inference":
        return
    key = (sidecar.get("weights_sha256"), alignment)
    if key in _ALIGNMENT_WARNED:
        return
    _ALIGNMENT_WARNED.add(key)
    LOG.warning(
        "[G6-ALIGN] WARNING: this adapter's checkpoint was trained with alignment %r, not 'inference': its "
        "objective did not train the targets generate() predicts", alignment
    )


@contextlib.contextmanager
def speaker_row_swapped(
    model: Any,
    adapter: StyleAdapter,
    s: Any,
    *,
    sidecar: Dict[str, Any],
    row_index: int = SPEAKER_ROW,
) -> Iterator[Dict[str, Any]]:
    """For one utterance: row_index <- row + style(clip(s)); restored exactly on exit, also on error."""
    sidecar = _require_sidecar(sidecar, "speaker_row_swapped")
    warn_if_not_inference_alignment(sidecar)
    weight = codec_embedding_of(model).weight
    original = weight.detach()[row_index].clone()
    verify_speaker_row(original, sidecar)
    ratio = float(sidecar.get("norm_bound_ratio", NORM_BOUND_RATIO))
    new_row, info = styled_speaker_row(original, adapter, s, norm_bound_ratio=ratio, return_info=True)
    with torch.no_grad():
        weight[row_index].copy_(new_row)
    try:
        yield info
    finally:
        with torch.no_grad():
            weight[row_index].copy_(original)


def _is_lazy(result: Any) -> bool:
    return (
        inspect.isgenerator(result)
        or inspect.isasyncgen(result)
        or inspect.isawaitable(result)
        or isinstance(result, collections.abc.Iterator)
    )


def generate_with_style(
    model: Any,
    adapter: StyleAdapter,
    s: Any,
    generate_fn: Callable[..., Any],
    *args: Any,
    sidecar: Dict[str, Any],
    **kwargs: Any,
) -> Any:
    """Run generate_fn(*args, **kwargs) for one utterance with the styled row 3000 swapped in.

    Raises TypeError if generate_fn returns a generator or another lazy iterator or awaitable: it would
    run after row 3000 has been restored, i.e. without the style."""
    sidecar = _require_sidecar(sidecar, "generate_with_style")
    with speaker_row_swapped(model, adapter, s, sidecar=sidecar):
        result = generate_fn(*args, **kwargs)
        if _is_lazy(result):
            close = getattr(result, "close", None)
            if callable(close) and not inspect.isasyncgen(result):
                close()
            raise TypeError(
                "generate_fn returned a lazy %s, which would run after row %d is restored; return finished "
                "outputs (e.g. wavs, sr)" % (type(result).__name__, SPEAKER_ROW)
            )
        return result
