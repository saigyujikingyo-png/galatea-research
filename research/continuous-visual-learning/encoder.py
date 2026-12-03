"""Frozen, offline DINO encoder and source-coordinate region pooling.

The shared letterbox224 profile preserves peripheral image content. It is an
explicit experimental preprocessing choice, not the publishers' default crop.
No download, detector, camera or automatic device selection occurs here.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import hashlib
import json

import numpy as np
from PIL import Image
import torch
from torch import Tensor
from torch.nn import functional as F

PROFILE = "rgb-letterbox224-imagenet-l2-v1"
SIZE = 224
MEAN = (0.485, 0.456, 0.406)
STD = (0.229, 0.224, 0.225)
OFFICIAL = {
    "dinov2": ("facebook/dinov2-small",
               "ed25f3a31f01632728cabb09d1542f84ab7b0056",
               "ae1e99fcefd534ed978cdeb8326f08030c96e28b7a81ffcbc98a857c84d14be1"),
    "dinov3_vit": ("facebook/dinov3-vits16-pretrain-lvd1689m",
                   "114c1379950215c8b35dfcd4e90a5c251dde0d32",
                   "4610ad75edef83e75afdebf162d148dc628045ea6cbb83d67d4708c709c4f91d"),
}


CONFIG_BLOBS = {
    "dinov2": "5664b325e6258d3960fad8c4c1cff958f3cc2272",
    "dinov3_vit": "fdff48569812f3cbadf253762565c4ce9dacddac",
}


@dataclass(frozen=True)
class Letterbox:
    source_width: int
    source_height: int
    x: int
    y: int
    width: int
    height: int


def prepare_rgb(images: list[np.ndarray]) -> tuple[Tensor, list[Letterbox]]:
    if not images:
        raise ValueError("at least one image is required")
    prepared, transforms = [], []
    for image in images:
        if image.dtype != np.uint8 or image.ndim != 3 or image.shape[-1] != 3:
            raise ValueError("input must be HWC uint8 RGB")
        height, width = image.shape[:2]
        if min(height, width) < 1:
            raise ValueError("empty image")
        ratio = SIZE / max(width, height)
        out_w, out_h = max(1, round(width * ratio)), max(1, round(height * ratio))
        x, y = (SIZE-out_w)//2, (SIZE-out_h)//2
        resized = Image.fromarray(image).resize((out_w, out_h), Image.Resampling.BICUBIC)
        canvas = np.empty((SIZE, SIZE, 3), dtype=np.uint8)
        canvas[:] = np.rint(np.array(MEAN)*255).astype(np.uint8)
        canvas[y:y+out_h, x:x+out_w] = np.asarray(resized)
        prepared.append(torch.from_numpy(canvas.copy()).permute(2, 0, 1).float()/255)
        transforms.append(Letterbox(width, height, x, y, out_w, out_h))
    pixels = torch.stack(prepared)
    mean, std = pixels.new_tensor(MEAN)[None, :, None, None], pixels.new_tensor(STD)[None, :, None, None]
    return (pixels-mean)/std, transforms


def split_tokens(hidden: Tensor, patch_size: int, registers: int) -> tuple[Tensor, Tensor]:
    if SIZE % patch_size or registers < 0 or hidden.ndim != 3:
        raise ValueError("invalid patch or token layout")
    grid = SIZE // patch_size
    if hidden.shape[1] != 1+registers+grid*grid:
        raise ValueError("token count does not match the pinned DINO layout")
    return F.normalize(hidden[:, 0].float(), dim=-1), hidden[:, 1+registers:].float()


def region_features(patches: Tensor, boxes: Tensor, transforms: list[Letterbox],
                    patch_size: int) -> tuple[Tensor, Tensor]:
    """Area-weighted patch pooling over normalized original-image xyxy boxes.

    A zero-area box is unavailable, not a measured zero feature. Register tokens
    and letterbox-only patches are never included. A boundary patch can still
    have a receptive field that includes its neighbours and padding.
    """
    batch, count, width = patches.shape
    grid = SIZE//patch_size
    if count != grid*grid or boxes.ndim != 3 or boxes.shape[0] != batch or boxes.shape[-1] != 4:
        raise ValueError("patch/box shape mismatch")
    if len(transforms) != batch or not bool(torch.isfinite(boxes).all()):
        raise ValueError("finite boxes and one transform per image required")
    if bool(((boxes < 0) | (boxes > 1)).any()):
        raise ValueError("boxes are normalized source coordinates")
    if bool((boxes[..., 2:] < boxes[..., :2]).any()):
        raise ValueError("inverted box")
    device = patches.device
    boxes = boxes.to(device=device, dtype=torch.float32)
    origin = patches.new_tensor([[t.x, t.y, t.x, t.y] for t in transforms])
    scale = patches.new_tensor([[t.width, t.height, t.width, t.height] for t in transforms])
    mapped = origin[:, None]+boxes*scale[:, None]
    axis = torch.arange(grid, device=device, dtype=torch.float32)*patch_size
    yy, xx = torch.meshgrid(axis, axis, indexing="ij")
    lo = torch.stack((xx.flatten(), yy.flatten()), dim=-1)[None, None]
    hi = lo+patch_size
    extent = (torch.minimum(mapped[:, :, None, 2:], hi) -
              torch.maximum(mapped[:, :, None, :2], lo)).clamp_min(0)
    weights = extent.prod(-1)
    area = weights.sum(-1)
    pooled = torch.einsum("bkn,bnd->bkd", weights, patches)/area.clamp_min(1e-12)[..., None]
    known = area > 0
    pooled = torch.where(known[..., None], F.normalize(pooled, dim=-1), torch.zeros_like(pooled))
    return pooled, known


class FrozenDino:
    def __init__(self, model: torch.nn.Module, *, version: str, patch_size: int,
                 registers: int, device: str, dtype: torch.dtype):
        self.model = model.eval().to(device=device, dtype=dtype)
        self.model.requires_grad_(False)
        self.feature_version = version
        self.patch_size = patch_size
        self.registers = registers
        self.device = torch.device(device)
        self.dtype = dtype

    @classmethod
    def local(cls, directory: Path, *, device: str, dtype: torch.dtype):
        """Only the exact two admitted official checkpoints; no remote code."""
        pin = json.loads((directory/"PIN.json").read_text(encoding="utf-8"))
        config_bytes = (directory/"config.json").read_bytes()
        config = json.loads(config_bytes)
        family = config["model_type"]
        if family not in OFFICIAL:
            raise ValueError("checkpoint family is not in this paired comparison")
        config_blob = hashlib.sha1(b"blob "+str(len(config_bytes)).encode()+b"\0"+config_bytes).hexdigest()
        if config_blob != CONFIG_BLOBS[family]:
            raise ValueError("official configuration differs")
        repo, revision, weight_hash = OFFICIAL[family]
        if pin["repo"] != repo or pin["revision"] != revision:
            raise ValueError("model revision differs")
        for name in ("config.json", "model.safetensors"):
            actual = hashlib.sha256((directory/name).read_bytes()).hexdigest()
            if actual != pin["files"][name]["sha256"]:
                raise ValueError("local model file changed")
            if name == "model.safetensors" and actual != weight_hash:
                raise ValueError("official weight hash differs")
        if config["hidden_size"] != 384:
            raise ValueError("comparison requires the 384-dimensional Small model")
        from transformers import AutoModel
        model = AutoModel.from_pretrained(str(directory), local_files_only=True,
                                         trust_remote_code=False, attn_implementation="eager")
        registers = config.get("num_register_tokens", 0)
        version = f"{repo}@{revision}/{weight_hash}/{PROFILE}"
        return cls(model, version=version, patch_size=config["patch_size"],
                   registers=registers, device=device, dtype=dtype)

    @torch.inference_mode()
    def encode(self, images: list[np.ndarray], boxes: Tensor) -> dict[str, Tensor | str]:
        pixels, transforms = prepare_rgb(images)
        hidden = self.model(pixel_values=pixels.to(device=self.device, dtype=self.dtype)).last_hidden_state
        global_features, patches = split_tokens(hidden, self.patch_size, self.registers)
        regions, known = region_features(patches, boxes, transforms, self.patch_size)
        return {"feature_version": self.feature_version, "global": global_features,
                "regions": regions, "region_known": known}
