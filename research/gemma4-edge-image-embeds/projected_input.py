"""Verify edge-projected Gemma4 images before passing them to the vLLM receiver."""

import hashlib
import json
import math
import re
from dataclasses import asdict, dataclass

import torch


@dataclass(frozen=True)
class ProjectionProfile:
    weights_sha256: str
    processor_sha256: str
    projection_sha256: str


@dataclass(frozen=True)
class Crop:
    source_sha256: str
    width: int
    height: int
    max_soft_tokens: int
    payload_sha256: str


def _digest(value: str) -> str:
    if not isinstance(value, str) or re.fullmatch(r"[0-9a-f]{64}", value) is None:
        raise ValueError("Expected a lowercase SHA-256")
    return value


def _expected_rows(crop: Crop) -> int:
    # Gemma4-26B: 16-pixel patches, 3x3 pooling. Match the v0.32 image processor.
    if any(type(size) is not int or size < 1 for size in (crop.width, crop.height)):
        raise ValueError("Invalid original crop dimensions")
    if type(crop.max_soft_tokens) is not int or crop.max_soft_tokens not in (
        70,
        140,
        280,
        560,
        1120,
    ):
        raise ValueError("Unsupported Gemma4 soft-token budget")
    pitch = 16
    kernel = 3
    unit = pitch * kernel
    scale = math.sqrt(
        crop.max_soft_tokens * kernel**2 / ((crop.width / pitch) * (crop.height / pitch))
    )
    cells_h = max(1, math.floor(crop.height * scale / unit))
    cells_w = max(1, math.floor(crop.width * scale / unit))
    return min(cells_h * cells_w, crop.max_soft_tokens)


def _verified_crops(
    *,
    expected: ProjectionProfile,
    received: ProjectionProfile,
    scope: str,
    event_version: str,
    crops: list[tuple[Crop, torch.Tensor]],
):
    """Build the multimodal portion of a token/text prompt for a trusted receiver.

    scope and event_version come from the receiver's authorised event, independent of
    the incoming transport. Inputs are CPU tensors decoded from the edge payload.
    """
    if expected != received or not isinstance(expected, ProjectionProfile):
        raise ValueError("Unexpected vision projection profile")
    for value in asdict(expected).values():
        _digest(value)
    if not scope or not event_version or not crops:
        raise ValueError("Missing receiver scope, event version or crop")
    tensors, ids = [], []
    for index, (meta, tensor) in enumerate(crops):
        _digest(meta.source_sha256)
        _digest(meta.payload_sha256)
        rows = _expected_rows(meta)
        if (
            not isinstance(tensor, torch.Tensor)
            or tensor.device.type != "cpu"
            or tensor.dtype != torch.bfloat16
            or tensor.shape != (rows, 2816)
        ):
            raise ValueError("Unexpected projected tensor dimensions, dtype or placement")
        # Own a copy so an incoming transport buffer can be reused after validation.
        image = tensor.detach().clone(memory_format=torch.contiguous_format)
        if not bool(torch.isfinite(image).all()):
            raise ValueError("Nonfinite image embedding")
        payload = hashlib.sha256(image.view(torch.uint8).numpy()).hexdigest()
        if payload != meta.payload_sha256:
            raise ValueError("Image payload hash differs from its receipt")
        binding = {
            "format": "galatea.gemma4.projected-image/1",
            "scope": scope,
            "event_version": event_version,
            "crop_index": index,
            "profile": asdict(expected),
            "crop": asdict(meta),
            "rows": rows,
        }
        canonical = json.dumps(binding, sort_keys=True, separators=(",", ":")).encode()
        ids.append(hashlib.sha256(canonical).hexdigest())
        tensors.append(image)
    return tensors, ids


@dataclass(frozen=True)
class ImagePlacement:
    boi_offset: int
    source_sha256: str


def rendered_image_request(
    *,
    prompt_token_ids: list[int],
    placements: list[ImagePlacement],
    expected: ProjectionProfile,
    received: ProjectionProfile,
    scope: str,
    event_version: str,
    crops: list[tuple[Crop, torch.Tensor]],
):
    """Make a trusted, image-only multimodal EngineInput for vLLM 0.32.0.

    The local renderer owns the already-expanded token IDs and ordered placements.
    All non-image positions, including BOI and EOI, go through the normal text lookup.
    """
    from vllm.inputs.engine import mm_input
    from vllm.multimodal.inputs import (
        MultiModalFieldElem,
        MultiModalKwargsItem,
        MultiModalKwargsItems,
        MultiModalSharedField,
        PlaceholderRange,
    )

    if len(placements) != len(crops):
        raise ValueError("Expected one ordered receipt per image placement")
    tensors, hashes = _verified_crops(
        expected=expected,
        received=received,
        scope=scope,
        event_version=event_version,
        crops=crops,
    )
    ids = list(prompt_token_ids)
    # Token IDs from this Gemma4-26B checkpoint's text and processor configs.
    boi, soft, eoi = 255999, 258880, 258882
    marked, items, spans = set(), [], []
    previous_end = 0
    for placement, (meta, _), tensor in zip(placements, crops, tensors, strict=True):
        start, n = placement.boi_offset, len(tensor)
        if placement.source_sha256 != meta.source_sha256:
            raise ValueError("Projected crop does not match the local image placement")
        if type(start) is not int or start < previous_end:
            raise ValueError("Invalid or overlapping image placements")
        stop = start + n + 2
        if ids[start:stop] != [boi] + [soft] * n + [eoi]:
            raise ValueError("Original image tokens do not match the projected rows")
        previous_end = stop
        marked.update(range(start, stop))
        mask = torch.ones(n + 2, dtype=torch.bool)
        mask[0] = mask[-1] = False
        spans.append(PlaceholderRange(offset=start, length=n + 2, is_embed=mask))
        items.append(
            MultiModalKwargsItem(
                {
                    "embedding": MultiModalFieldElem(
                        data=tensor, field=MultiModalSharedField(batch_size=1)
                    )
                }
            )
        )
    if any(i not in marked and token in (soft, boi, eoi) for i, token in enumerate(ids)):
        raise ValueError("Unbound image tokens in the rendered prompt")
    modality = "prompt_embeds"
    prefix_domain = hashlib.sha256(
        json.dumps([scope, event_version, asdict(expected)], sort_keys=True).encode()
    ).hexdigest()
    return mm_input(
        ids,
        MultiModalKwargsItems({modality: items}),
        {modality: hashes},
        {modality: spans},
        cache_salt=prefix_domain,
    )
