"""Encode approved Gemma4 frames through the vision tower, pooling and language projection."""

import hashlib
import json
from pathlib import Path

import torch
from safetensors.torch import load_file
from transformers.models.gemma4.configuration_gemma4 import Gemma4Config
from transformers.models.gemma4.image_processing_gemma4 import Gemma4ImageProcessor
from transformers.models.gemma4.modeling_gemma4 import Gemma4MultimodalEmbedder, Gemma4VisionModel

from projected_input import ProjectionProfile


def tensor_digest(tensor):
    data = tensor.detach().contiguous().reshape(-1).view(torch.uint8).cpu().numpy()
    return hashlib.sha256(data).hexdigest()


def image_processor(config_raw):
    kwargs = json.loads(config_raw)["image_processor"].copy()
    kwargs.pop("image_processor_type")
    return Gemma4ImageProcessor(**kwargs)


def patches(processor, images, budget):
    features = processor(images=images, max_soft_tokens=budget, return_tensors="pt")
    pixels = features["pixel_values"].to(torch.bfloat16)
    positions = features["image_position_ids"]
    if pixels.ndim != 3 or pixels.shape[:2] != positions.shape[:2] or positions.shape[-1] != 2:
        raise ValueError("unexpected patch or position geometry")
    return pixels, positions


class EdgeTower:
    def __init__(self, model_dir, *, device, attention="sdpa"):
        # The caller owns the local accelerator and model placement.
        root = Path(model_dir)
        record = json.loads((root / "weight-selection.json").read_bytes())
        configs = {}
        for name in ("config.json", "processor_config.json"):
            raw = (root / name).read_bytes()
            if hashlib.sha256(raw).hexdigest() != record["source_model_files"][name]:
                raise ValueError("mismatched local vision configuration")
            configs[name] = raw
        self.processor = image_processor(configs["processor_config.json"])
        config = Gemma4Config.from_dict(json.loads(configs["config.json"]))
        config.vision_config._attn_implementation = attention
        self.device = torch.device(device)
        # Original unpersisted RoPE buffers retain the dtype requested by the model.
        before = torch.get_default_dtype()
        try:
            torch.set_default_dtype(torch.bfloat16)
            self.tower = Gemma4VisionModel(config.vision_config)
            self.project = Gemma4MultimodalEmbedder(config.vision_config, config.text_config)
        finally:
            torch.set_default_dtype(before)
        if {item["file"] for item in record["selected"]} != {
            "vision.safetensors",
            "projector.safetensors",
        }:
            raise ValueError("expected exactly the vision tower and language projection")
        for module, item in (
            (self.tower, "vision.safetensors"),
            (self.project, "projector.safetensors"),
        ):
            meta = next(s for s in record["selected"] if s["file"] == item)
            weight_path = root / item
            with weight_path.open("rb") as stream:
                header = int.from_bytes(stream.read(8), "little")
                stream.seek(8 + header)
                if hashlib.file_digest(stream, "sha256").hexdigest() != meta["payload_sha256"]:
                    raise ValueError("vision weights changed after selection")
            module.load_state_dict(load_file(weight_path, device="cpu"), strict=True, assign=True)
            module.requires_grad_(False).eval().to(self.device)
        shards = {
            k: v for k, v in record["source_model_files"].items() if k.endswith(".safetensors")
        }
        self.profile = ProjectionProfile(
            hashlib.sha256(
                json.dumps(shards, sort_keys=True, separators=(",", ":")).encode()
            ).hexdigest(),
            record["source_model_files"]["processor_config.json"],
            tensor_digest(self.project.embedding_projection.weight),
        )

    @torch.inference_mode()
    def encode(self, image, budget):
        """Mirror the deployed per-image vLLM pooling/standardization order and return CPU BF16 rows."""
        pv, pp = patches(self.processor, [image], budget)
        pixel_sha = tensor_digest(pv)
        pos_sha = tensor_digest(pp)
        pv, pp = pv.to(self.device), pp.to(self.device)
        pad = (pp == -1).all(dim=-1)
        vt = self.tower
        embedded = vt.patch_embedder(pv, pp, pad).to(torch.bfloat16)
        hidden = vt.encoder(inputs_embeds=embedded, attention_mask=~pad, pixel_position_ids=pp)
        pooled, valid = vt.pooler(
            hidden_states=hidden.last_hidden_state,
            pixel_position_ids=pp,
            padding_positions=pad,
            output_length=pv.shape[1] // vt.config.pooling_kernel_size**2,
        )
        states = pooled[valid]
        if vt.config.standardize:
            states = (states - vt.std_bias) * vt.std_scale
        result = self.project(inputs_embeds=states.to(torch.bfloat16).unsqueeze(0)).squeeze(0)
        result = result.detach().cpu().contiguous()
        if (
            result.ndim != 2
            or result.shape[1] != 2816
            or result.dtype != torch.bfloat16
            or not torch.isfinite(result).all()
        ):
            raise ValueError("invalid projected frame")
        return result, {
            "pixel_sha256": pixel_sha,
            "positions_sha256": pos_sha,
            "valid_patches": int((~pad).sum()),
            "capacity": pv.shape[1],
            "rows": result.shape[0],
            "payload_sha256": tensor_digest(result),
        }
