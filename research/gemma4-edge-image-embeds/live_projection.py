"""Project the two images in one admitted visual-glance/2 LOOK for B's capture owner."""

import base64
import hashlib
from copy import deepcopy
from dataclasses import asdict
from io import BytesIO

from PIL import Image

from projected_input import Crop


def _current(check):
    if check() is not True:
        raise PermissionError("LOOK permission expired or its source changed")


def _jpeg(part, source, remaining):
    prefix = "data:image/jpeg;base64,"
    if part.get("type") != "image_url" or not isinstance(part.get("image_url"), dict):
        raise ValueError("expected the admitted JPEG part")
    url = part["image_url"].get("url")
    if not isinstance(url, str) or not url.startswith(prefix):
        raise ValueError("expected inline JPEG bytes")
    # The original Core applies an 80,000 byte limit to the whole pair.
    size = source["bytes"]
    if type(size) is not int or not 0 < size <= remaining:
        raise ValueError("admitted JPEG exceeds the pair limit")
    if len(url) != len(prefix) + 4 * ((size + 2) // 3):
        raise ValueError("JPEG length differs from the admission")
    raw = base64.b64decode(url[len(prefix) :], validate=True)
    if len(raw) != size or hashlib.sha256(raw).hexdigest() != source["sha256"]:
        raise ValueError("JPEG differs from the admitted image in this position")
    return raw


def project_look(scope, ref, record, current, *, admitted_record, tower, budgets, capture):
    """Bind with partial() as LiveTurn.see's register(scope, ref, record, current).

    admitted_record(scope, ref) supplies the original pixel-free Core record bound
    to this event when Core admitted the LOOK. capture receives the original scope,
    ref, bound metadata, projection profile, ordered (Crop, tensor) pair and current.
    B owns its actual forward, capture signature and final guarded registration.
    This adapter owns no source store and never retries a handover.
    """
    _current(current)
    if (ref.source_id, ref.epoch) != (scope.source_id, scope.epoch) or (
        record.get("body_id"),
        record.get("session"),
    ) != (scope.body_id, scope.session):
        raise ValueError("LOOK identity differs from this turn")
    if (record.get("iface"), record.get("kind"), record.get("status")) != (
        "visual-glance/2",
        "look_result",
        "seen",
    ):
        raise ValueError("expected an admitted seen LOOK")
    approved = admitted_record(scope, ref)
    if not isinstance(approved, dict) or "imageInput" not in approved:
        raise ValueError("missing the admitted Core visual record")
    if {k: v for k, v in record.items() if k != "images"} != {
        k: v for k, v in approved.items() if k != "imageInput"
    }:
        raise ValueError("LOOK metadata differs from Core admission")
    approved = deepcopy(approved)
    sources = approved["imageInput"]["images"]
    if [s["role"] for s in sources] != ["coarse", "detail"] or len(record["images"]) != 2:
        raise ValueError("expected the admitted coarse and detail pair")
    if len(budgets) != 2 or any(
        type(n) is not int or n not in (70, 140, 280, 560, 1120) for n in budgets
    ):
        raise ValueError("expected two supported projection budgets")

    # Verify *both* byte strings before doing work on either view.
    remaining = 80_000
    images = []
    for part, source in zip(record["images"], sources, strict=True):
        raw = _jpeg(part, source, remaining)
        remaining -= len(raw)
        images.append(raw)

    crops = []
    for raw, source, budget in zip(images, sources, budgets, strict=True):
        _current(current)
        with Image.open(BytesIO(raw)) as image:
            if image.format != "JPEG" or image.size != (
                source["width"],
                source["height"],
            ):
                raise ValueError("JPEG dimensions differ from Core admission")
            rows, meta = tower.encode(image.convert("RGB"), budget)
        crop = Crop(
            source["sha256"],
            source["width"],
            source["height"],
            budget,
            meta["payload_sha256"],
        )
        crops.append((crop, rows))
    _current(current)
    return capture(scope, ref, approved, tower.profile, tuple(crops), current)


def encode_for_b(scope, ref, approved, profile, crops, current):
    """Serialize the two projected views using the existing B capture_look schema."""
    from model.live_look import look_identity
    from safetensors.torch import save

    _current(current)
    tensors = {str(i): tensor.contiguous() for i, (_, tensor) in enumerate(crops)}
    blob = save(tensors)
    receipt = {
        "look": look_identity(scope, ref, approved),
        "profile": asdict(profile),
        "crops": [asdict(crop) for crop, _ in crops],
        "bytes": len(blob),
        "sha256": hashlib.sha256(blob).hexdigest(),
    }
    _current(current)
    return receipt, blob


def edge_projection(scope, ref, record, current, *, admitted_record, tower, budgets):
    """Return (edge_receipt, safetensors_bytes) for B's independent control check."""
    return project_look(
        scope,
        ref,
        record,
        current,
        admitted_record=admitted_record,
        tower=tower,
        budgets=budgets,
        capture=encode_for_b,
    )
