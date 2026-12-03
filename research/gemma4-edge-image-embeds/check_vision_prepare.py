"""Exercise each signed input up to its actual vLLM engine-input boundary, without an engine."""

import argparse
from hashlib import sha256
import importlib
from importlib.metadata import version
import json
from pathlib import Path
import sys
from types import SimpleNamespace

import torch
from vllm.config import ModelConfig
from vllm.renderers import renderer_from_config

# These files were read from the exited 0.32.0 worker. Do not fall back to a different parser.
SOURCES = {
    "vllm.renderers.inputs.preprocess": "7890fa28f8594107fb2ff2c61e07ea045912e423d47111254bbccd381034b813",
    "vllm.renderers.base": "ec2fe84538bb30ad7ed1e10833081c8c389e6a2f8fda1dcef50005b9db75a1a7",
    "vllm.renderers.hf": "da50b54985ba82cb261db3e1eda304e2e0c8f8fd484baacc35cf94eb2a783043",
    "vllm.model_executor.models.gemma4_mm": "21f216a93c2386ee37b983d5da788c685e8465d9c18356c48c3bda912087bdd4",
}


def file_sha(path):
    return sha256(path.read_bytes()).hexdigest()


def check(condition, message):
    if not condition:
        raise ValueError(message)


def dry_run(device, model):
    from vision_book import encoded, public_frames
    from vision_wave import bound_features, device_material, prepare
    from vision_worker import digest

    check(
        Path(sys.modules["vision_wave"].__file__).resolve().parent == device,
        "did not load the device source",
    )
    source_hashes = {}
    for module_name, expected in SOURCES.items():
        path = Path(importlib.import_module(module_name).__file__)
        source_hashes[module_name] = file_sha(path)
        check(source_hashes[module_name] == expected, f"different renderer installation at {path}")

    spec = json.loads((device / "VISION-DEVICE.json").read_bytes())
    for name, entry in spec["files"].items():
        check(file_sha(device / name) == entry["sha256"], f"different signed file {name}")
    book = json.loads((device / "vision-book.json").read_bytes())
    book_hash, profile, edge = device_material(book, device)
    frames = public_frames(device / "event.png")

    # Only the render-facing configuration is needed. No AsyncLLM, CUDA worker or model is constructed.
    mc = ModelConfig(
        model=str(model),
        tokenizer=str(model),
        max_model_len=1024,
        enable_prompt_embeds=True,
        dtype="bfloat16",
        limit_mm_per_prompt={"image": 2, "audio": 0, "video": 0},
        mm_processor_kwargs={"device": "cpu"},
        mm_processor_cache_gb=0,
    )
    config = SimpleNamespace(
        model_config=mc,
        parallel_config=SimpleNamespace(
            _api_process_rank=0, _api_process_count=1, data_parallel_size=1
        ),
        cache_config=SimpleNamespace(enable_prefix_caching=False),
        scheduler_config=SimpleNamespace(max_model_len=1024),
        observability_config=None,
    )
    renderer = renderer_from_config(config)
    try:
        check(
            type(renderer).__name__ == "HfRenderer"
            and type(renderer.mm_processor).__name__ == "Gemma4MultiModalProcessor",
            "expected the original Gemma4 processor",
        )
        engine = SimpleNamespace(model_config=mc, renderer=renderer)
        refs = {
            name: {"projections": edge[: len(view["crops"])]}
            for name, view in book["variants"].items()
        }
        rows = []
        for ordered in book["order"]:
            arm = ordered["arm"]
            view = book["variants"][ordered["variant"]]
            tag = f"cpu-prepare-{book['kind']}-{ordered['index']}"
            typed, vectors = prepare(engine, ordered, view, frames, profile, edge, refs, tag)
            features = bound_features(typed, view, arm)
            pixels, positions = [], []
            if arm == "pixel":
                for item, crop in zip(typed["mm_kwargs"]["image"], view["crops"], strict=True):
                    pv = item["pixel_values"].data
                    pp = item["pixel_position_ids"].data
                    pixels.append(digest(pv.to(torch.bfloat16)))
                    positions.append(digest(pp))
                    check(
                        pixels[-1] == crop["pixels_bf16_sha256"],
                        f"changed processed pixels in {tag}",
                    )
                    check(
                        positions[-1] == crop["positions_sha256"],
                        f"changed patch coordinates in {tag}",
                    )
            rows.append(
                dict(
                    row_id=ordered["row_id"],
                    arm=arm,
                    variant=ordered["variant"],
                    prompt_type=typed["type"],
                    ids_sha256=sha256(encoded(list(typed["prompt_token_ids"]))).hexdigest(),
                    soft_tokens=[x["count"] for x in features],
                    offsets=[x["offset"] for x in features],
                    pixels_bf16_sha256=pixels,
                    positions_sha256=positions,
                    vector_sha256=vectors,
                )
            )
        check(not torch.cuda.is_initialized(), "CPU renderer initialized CUDA")
        return dict(
            kind=book["kind"],
            version={n: version(n) for n in ("vllm", "torch", "transformers", "tokenizers")},
            renderer=type(renderer).__name__,
            processor=type(renderer.mm_processor).__name__,
            sources=source_hashes,
            book_sha256=book_hash,
            device_sha256=file_sha(device / "VISION-DEVICE.json"),
            local_arm_input="signed CPU projection used at the local-output boundary"
            if edge
            else None,
            prepared=len(rows),
            cuda_initialized=False,
            engine_submits=0,
            model_forwards=0,
            rows=rows,
        )
    finally:
        renderer.shutdown()


def main():
    parser = argparse.ArgumentParser()
    for name in ("device", "model", "out"):
        parser.add_argument("--" + name, required=True, type=Path)
    args = parser.parse_args()
    device = args.device.resolve(strict=True)
    sys.path.insert(0, str(device))
    report = dry_run(device, args.model.resolve(strict=True))
    with args.out.open("x", encoding="utf-8") as out:
        json.dump(report, out, sort_keys=True, ensure_ascii=False, indent=2)
        out.write("\n")


if __name__ == "__main__":
    main()
