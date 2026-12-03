"""CPU test for constructing and consuming the typed input against vLLM image sources."""

import argparse
import ast
import hashlib
import importlib
import importlib.util
import json
import sys
from dataclasses import replace
from pathlib import Path
from types import MethodType, SimpleNamespace

import torch

from projected_input import Crop, ImagePlacement, ProjectionProfile, rendered_image_request


def load_export(root, name, path=None):
    # Load the two complete input modules captured from the target image.
    importlib.import_module(name.rpartition(".")[0])
    path = path or root.joinpath(*name.split(".")).with_suffix(".py")
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def runner_from_source(root, mm):
    path = root / "vllm/v1/worker/gpu_model_runner.py"
    tree = ast.parse(path.read_text())
    runner = next(
        c for c in tree.body if isinstance(c, ast.ClassDef) and c.name == "GPUModelRunner"
    )
    methods = {"_batch_mm_inputs_from_scheduler", "_cache_encoder_output", "_execute_mm_encoder"}
    parts = [ast.unparse(f) for f in runner.body if getattr(f, "name", "") in methods]
    assert len(parts) == len(methods)
    env = {
        "torch": torch,
        "MultiModalKwargsItem": mm.MultiModalKwargsItem,
        "PlaceholderRange": mm.PlaceholderRange,
        "async_tensor_h2d": lambda t, device: t.to(device, copy=True),
    }
    exec("from __future__ import annotations\n" + "\n".join(parts), env)
    # Any attempt to call a model encoder fails because this fixture has no model.
    host = SimpleNamespace(
        device="cpu", encoder_cache={}, maybe_save_ec_to_connector=lambda *args: None
    )
    for name in methods:
        setattr(host, name, MethodType(env[name], host))
    return host


def digest(tensor):
    return hashlib.sha256(tensor.contiguous().view(torch.uint8).numpy()).hexdigest()


def must_reject(name, exercise, rejected):
    try:
        exercise()
    except ValueError:
        rejected.append(name)
    else:
        raise AssertionError(name)


def main():
    args = argparse.ArgumentParser()
    args.add_argument("--image-source", type=Path, required=True)
    args.add_argument("--book", type=Path, required=True)
    args.add_argument("--serial-source", type=Path, required=True)
    args = args.parse_args()
    mm = load_export(args.image_source, "vllm.multimodal.inputs")
    load_export(args.image_source, "vllm.inputs.engine")
    serial = load_export(args.image_source, "vllm.v1.serial_utils", args.serial_source)
    encoder = serial.MsgpackEncoder()
    decoder = serial.MsgpackDecoder(list[mm.MultiModalFeatureSpec])
    host = runner_from_source(args.image_source, mm)
    profile = ProjectionProfile("1" * 64, "2" * 64, "3" * 64)
    generator = torch.Generator().manual_seed(4245)
    book = json.loads(args.book.read_bytes())
    target = next(
        row
        for row in book["questions"]
        if row["id"] == "dfa1ca16f19e2a366e180c3d-original-first-reversed"
    )
    base_ids = target["ids"]
    assert len(base_ids) == 443 and base_ids[4:262] == [255999] + [258880] * 256 + [258882]

    def prepare(width, height, budget, n, marker):
        a = torch.randn(n, 2816, generator=generator, dtype=torch.bfloat16)
        crop = Crop(marker * 64, width, height, budget, digest(a))
        return crop, a

    a = prepare(192, 192, 280, 256, "a")
    b = prepare(1920, 1080, 140, 120, "b")

    def make(ids, placements, crops, **changes):
        values = dict(
            prompt_token_ids=ids,
            placements=placements,
            expected=profile,
            received=profile,
            event_version="example/1",
            scope="public-cpu",
            crops=crops,
        )
        return rendered_image_request(**{**values, **changes})

    pa = ImagePlacement(4, a[0].source_sha256)
    second = len(base_ids) + 1
    pb = ImagePlacement(second, b[0].source_sha256)
    extra = [107, 255999] + [258880] * 120 + [258882, 107]
    ids2 = base_ids + extra
    args2 = (ids2, [pa, pb], [a, b])
    reviewed = []
    for case, ids, placements, crops in (("one", base_ids, [pa], [a]), ("two", *args2)):
        request = make(ids, placements, crops)
        key = "prompt_embeds"
        assert request["type"] == "multimodal" and request["prompt_token_ids"] == ids
        fields, spans, keys = (
            request[k][key] for k in ("mm_kwargs", "mm_placeholders", "mm_hashes")
        )
        features = [
            mm.MultiModalFeatureSpec(data=f, modality=key, identifier=h, mm_position=p)
            for f, p, h in zip(fields, spans, keys, strict=True)
        ]
        # Materialise every out-of-band frame into separate, writable receive buffers.
        frames = [bytearray(frame) for frame in encoder.encode(features)]
        recovered = decoder.decode(frames)
        for original, item in zip(features, recovered, strict=True):
            assert item.modality == original.modality and item.identifier == original.identifier
            assert item.mm_position == original.mm_position
            assert torch.equal(item.data["embedding"].data, original.data["embedding"].data)
        host.requests = {case: SimpleNamespace(mm_features=recovered)}
        schedule = SimpleNamespace(
            scheduled_encoder_inputs={case: list(range(len(crops)))},
            ec_manager_metadata=None,
            free_encoder_mm_hashes=[],
        )
        assert host._execute_mm_encoder(schedule) == []
        ranges = []
        for span, h, (meta, v), placement, field in zip(
            spans, keys, crops, placements, fields, strict=True
        ):
            assert isinstance(field, mm.MultiModalKwargsItem)
            assert digest(host.encoder_cache[h]) == meta.payload_sha256
            assert span.get_num_embeds() == len(v) and span.offset == placement.boi_offset
            assert span.length == len(v) + 2 and span.is_embed.tolist() == [False] + [True] * len(
                v
            ) + [False]
            bounds = span.extract_embeds_range()
            assert bounds == [(span.offset + 1, span.offset + len(v))]
            ranges += bounds
        assert len(set(keys)) == len(crops)
        reviewed.append(
            dict(
                case=case,
                tokens=len(ids),
                soft_rows=[len(v) for _, v in crops],
                ranges_inclusive=ranges,
                actual_cached=len(keys),
                tower_calls=0,
                msgpack_frame_bytes=[len(frame) for frame in frames],
            )
        )

    def ids_for(c):
        return [255999] + [258880] * len(c[1]) + [258882]

    primary = make(*args2)
    assert primary["mm_hashes"] == make(*args2)["mm_hashes"]
    assert primary["mm_hashes"] != make(*args2, event_version="example/2")["mm_hashes"]
    assert primary["mm_hashes"] != make(*args2, scope="another-authorised-source")["mm_hashes"]
    assert (
        primary["mm_hashes"]
        != make(
            *args2,
            expected=replace(profile, projection_sha256="4" * 64),
            received=replace(profile, projection_sha256="4" * 64),
        )["mm_hashes"]
    )
    altered = a[1].clone()
    altered[0, 0] += 2
    d = (replace(a[0], payload_sha256=digest(altered)), altered)
    assert primary["mm_hashes"] != make(ids2, [pa, pb], [d, b])["mm_hashes"]
    own = primary["mm_kwargs"]["prompt_embeds"][0]["embedding"].data
    assert own.data_ptr() != a[1].data_ptr() and torch.equal(own, a[1])
    rejected = []

    def fail(name, fn):
        must_reject(name, fn, rejected)

    fail(
        "mismatched producer weights",
        lambda: make(*args2, received=replace(profile, weights_sha256="9" * 64)),
    )
    fail(
        "mismatched producer processor",
        lambda: make(*args2, received=replace(profile, processor_sha256="9" * 64)),
    )
    fail("stale digest", lambda: make(base_ids, [pa], [(a[0], altered)]))
    fail("wrong crop/order", lambda: make(ids2, [pa, pb], [b, a]))
    fail("sentinel changed", lambda: make(base_ids[:261] + [107] + base_ids[262:], [pa], [a]))
    fail("unbound crop", lambda: make(ids2, [pa], [a]))
    fail("overlapping ranges", lambda: make(ids2, [pa, replace(pb, boi_offset=4)], [a, b]))
    fail(
        "wrong geometry", lambda: make(base_ids, [pa], [(replace(a[0], max_soft_tokens=70), a[1])])
    )
    fail("wrong dtype", lambda: make(base_ids, [pa], [(a[0], a[1].float())]))
    fail("wrong hidden width", lambda: make(base_ids, [pa], [(a[0], a[1][:, :2])]))
    bad = a[1].clone()
    bad[0, 0] = float("nan")
    fail(
        "nonfinite",
        lambda: make(base_ids, [pa], [(replace(a[0], payload_sha256=digest(bad)), bad)]),
    )
    fail("missing placement", lambda: make(ids2, [pa], [a, b]))
    # Document the six geometry counts using complete, valid inputs.
    geometry = {}
    for w, h, label, counts in (
        (192, 192, "square", (64, 121, 256)),
        (1920, 1080, "panorama", (66, 120, 264)),
    ):
        for budget, n in zip((70, 140, 280), counts):
            crop = prepare(w, h, budget, n, "d")
            r = make(ids_for(crop), [ImagePlacement(0, crop[0].source_sha256)], [crop])
            assert r["mm_placeholders"]["prompt_embeds"][0].get_num_embeds() == n
            geometry[f"{label}-{budget}"] = dict(rows=n, bytes=crop[1].numel() * 2)
    print(
        json.dumps(
            dict(
                scope="two full image-exported input modules, pinned vLLM msgpack codec and three exported worker methods on CPU; synthetic projected tensors, H2D copied on CPU; no device inference",
                cases=reviewed,
                rejected=rejected,
                geometry=geometry,
                cache_scopes_tested=["payload", "profile", "scope", "event_version"],
            ),
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
