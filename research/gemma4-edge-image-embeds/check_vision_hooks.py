"""Exercise the hooks on the deployed image routine and real frozen vision weights."""

import argparse
import ast
from contextlib import nullcontext
import hashlib
import json
from pathlib import Path
import sys
import time
from types import ModuleType, SimpleNamespace as NS
from unittest.mock import patch

import torch
from torch import nn

from edge_tower import EdgeTower, patches
from vision_book import public_frames
from vision_worker import RequestProbe, Stages, digest


def original_image_method(path):
    data = path.read_bytes()
    if (
        hashlib.sha256(data).hexdigest()
        != "21f216a93c2386ee37b983d5da788c685e8465d9c18356c48c3bda912087bdd4"
    ):
        raise ValueError("expected the physical Spark implementation")
    cls = next(
        c
        for c in ast.parse(data).body
        if getattr(c, "name", "") == "Gemma4ForConditionalGeneration"
    )
    method = next(f for f in cls.body if getattr(f, "name", "") == "_process_image_input")

    class CpuTorch:
        accelerator = NS(get_memory_info=lambda: (5 * 1024**3, 24 * 1024**3))

        def __getattr__(self, k):
            return getattr(torch, k)

    env = {"torch": CpuTorch(), "gpu_sync_allowed": nullcontext}
    exec("from __future__ import annotations\n" + ast.unparse(method), env)
    return env[method.name]


class SmallLanguage(nn.Module):
    def forward(self, input_ids, positions, *, inputs_embeds):
        return inputs_embeds[-1:]


class ProbeModel(nn.Module):
    def __init__(self, tower, image_method):
        super().__init__()
        self.vision_tower = tower.tower
        self.embed_vision = tower.project
        self.language_model = nn.Module()
        self.language_model.model = SmallLanguage()
        self.language_model.logits_processor = nn.Identity()
        self._enable_mm_lora = False
        self.model_dtype = torch.bfloat16
        self.config = NS(vision_config=self.vision_tower.config)
        self.image_method = image_method

    def _encoder_chunk(self, *args):
        return 1

    def embed_multimodal(self, **inputs):
        return self.image_method(self, inputs)

    def compute_logits(self, hidden):
        return self.language_model.logits_processor(torch.full((1, 262144), float(hidden[0, 0])))


class Runner:
    def __init__(self, model):
        self.model = model

    def get_model(self):
        return self.model

    def _execute_mm_encoder(self, **kwargs):
        return self.model.embed_multimodal(**kwargs)

    def _prepare_inputs(self):
        return True

    def _sample(self, x):
        return int(x.argmax())


def exercise(args):
    book = json.loads(args.book.read_bytes())
    v = book["variants"]["1x70"]
    source, image = public_frames(args.png)[0]
    assert source == v["crops"][0]["source"]
    edge = EdgeTower(args.weights, device="cpu")
    pv, pp = patches(edge.processor, [image], 70)
    model = ProbeModel(
        edge, original_image_method(args.image_source / "vllm/model_executor/models/gemma4_mm.py")
    )
    runner = Runner(model)
    uid, nonce = "probe-real-pixels", "cpu-nonce"
    ids = v["ids"]
    off = v["offsets"][0]
    n = v["crops"][0]["rows"]
    feat = NS(
        modality="image",
        identifier="cpu-observation",
        mm_position=NS(
            offset=off,
            length=n + 2,
            get_num_embeds=lambda: n,
            is_embed=torch.tensor([False] + [True] * n + [False]),
        ),
    )
    runner.requests = {
        uid: NS(
            sampling_params=NS(max_tokens=1, extra_args={"vision_nonce": nonce}),
            prompt_token_ids=ids,
            mm_features=[feat],
        )
    }
    runner.input_batch = NS(req_ids=[uid], num_computed_tokens_cpu=[0])
    runner.query_start_loc = NS(np=[0, len(ids)])
    scopes = {
        f"model.layers.{i}.self_attn": NS(
            mm_prefix_range=None if (i + 1) % 6 == 0 else {0: [(off + 1, off + n)]}
        )
        for i in range(30)
    }
    shims = {
        name: ModuleType(name)
        for name in (
            "vllm",
            "vllm.multimodal",
            "vllm.multimodal.inputs",
            "vllm.v1",
            "vllm.v1.worker",
            "vllm.v1.worker.gpu_model_runner",
            "vllm.forward_context",
        )
    }
    shims["vllm.multimodal"].inputs = shims["vllm.multimodal.inputs"]
    shims["vllm.multimodal.inputs"]._nested_tensors_h2d = lambda *a, **k: None
    shims["vllm.v1.worker"].gpu_model_runner = shims["vllm.v1.worker.gpu_model_runner"]
    shims["vllm.v1.worker.gpu_model_runner"].async_tensor_h2d = lambda *a, **k: None
    shims["vllm.forward_context"].get_forward_context = lambda: NS(attn_metadata=scopes)

    class Stamp:
        def elapsed_time(self, _):
            return 0.0

    row = {"arm": "pixel", "row_id": "edge-hooks-public-70", "variant": "1x70", "role": "reference"}
    with (
        patch.dict(sys.modules, shims),
        patch.object(Stages, "mark", lambda self: (time.monotonic_ns(), 0, Stamp())),
        patch.object(torch.cuda, "synchronize", lambda: None),
        torch.inference_mode(),
    ):
        probe = RequestProbe(runner, row, v, nonce, uid, True)
        try:
            runner._prepare_inputs()
            (vec,) = runner._execute_mm_encoder(pixel_values=pv, pixel_position_ids=pp)
            emb = torch.zeros((len(ids), 2816), dtype=torch.bfloat16)
            emb[off + 1 : off + 1 + n].copy_(vec)
            hidden = model.language_model.model(None, torch.arange(len(ids)), inputs_embeds=emb)
            runner._sample(model.compute_logits(hidden))
            result = probe.finish()
        finally:
            probe.stack.close()
    assert "forward" not in vars(model.vision_tower.encoder)
    assert "compute_logits" not in vars(model) and "_sample" not in vars(runner)
    expected = json.loads(args.reference.read_bytes())
    assert result["valid_patches"] == [576] and result["patch_capacity"] == [630]
    assert result["pixels_sha256"] == [expected["pixel_sha256"]]
    assert result["projected_sha256"] == result["mounted_sha256"] == [expected["payload_sha256"]]
    assert digest(result["projections"][0]) == result["projected_sha256"][0]
    assert result["sampler_logits"].shape == result["native_logits"].shape == (1, 262144)
    for stage in (
        "patch_embedding",
        "vision_encoder",
        "pooling",
        "projection",
        "sampling",
        "language_prefill",
    ):
        assert sum(x["stage"] == stage for x in result["stages"]) == 1
    print(
        json.dumps(
            {
                "scope": "Deployed Gemma4 image method and frozen vision tower on CPU; synthetic language stages and clocks.",
                "measured_vision_rows": n,
                "positions": result["last_position"] + 1,
                "projection_sha256": result["projected_sha256"][0],
                "actual_mounted_sha256": result["mounted_sha256"][0],
                "restored_hooks": True,
                "stages": [x["stage"] for x in result["stages"]],
            }
        )
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    for name in ("weights", "book", "image-source", "png", "reference"):
        parser.add_argument("--" + name, type=Path, required=True)
    exercise(parser.parse_args())
