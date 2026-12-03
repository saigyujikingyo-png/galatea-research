"""Capture independent CPU encodes of twelve synthetic images using a pinned local DINOv2-small."""
import argparse
import hashlib
import json
from pathlib import Path

import torch
import transformers
from PIL import Image, ImageDraw
from transformers import AutoImageProcessor, AutoModel


def draw_scene(index):
    image = Image.new("RGB", (224, 224), (236, 235, 224))
    draw = ImageDraw.Draw(image)
    ink = [(174, 56, 46), (44, 107, 157), (60, 132, 78), (183, 125, 31)][index // 3]
    bounds = (48, 46, 175, 175)
    shape = index % 3
    if shape == 0:
        draw.ellipse(bounds, fill=ink)
    elif shape == 1:
        draw.rectangle(bounds, fill=ink)
    else:
        draw.polygon([(111, 34), (184, 176), (41, 176)], fill=ink)
    return image


def file_sha(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()
    if args.out.exists():
        parser.error("choose a new output file")
    expected = json.loads(Path(__file__).with_name("model-pins.json").read_text(encoding="utf-8"))
    sources = {name: file_sha(args.model / name) for name in expected}
    if sources != expected:
        raise ValueError("unexpected DINOv2 model files")
    # The same local snapshot and CPU batch shape are used for all three passes.
    processor = AutoImageProcessor.from_pretrained(args.model, local_files_only=True, use_fast=False)
    encoder = AutoModel.from_pretrained(args.model, local_files_only=True).eval()
    if encoder.config.model_type != "dinov2" or encoder.config.hidden_size != 384:
        raise ValueError("this study uses the small DINOv2 encoder")
    images = [draw_scene(i) for i in range(12)]
    pixels = processor(images=images, return_tensors="pt")["pixel_values"]
    passes = {}
    with torch.inference_mode():
        for view in ("morning", "afternoon", "query"):
            chunks = [encoder(pixel_values=batch).last_hidden_state[:, 0, :].float()
                      for batch in pixels.split(4)]
            features = torch.cat(chunks, dim=0)
            if features.shape != (12, 384) or not torch.isfinite(features).all():
                raise ValueError("invalid image features")
            passes[view] = features.tolist()
    payload = {"schema": 1, "source": sources, "torch": str(torch.__version__),
               "transformers": transformers.__version__, "device": "cpu",
               "rgb_sha256": [hashlib.sha256(im.tobytes()).hexdigest() for im in images],
               "features": passes}
    with args.out.open("x", encoding="utf-8") as stream:
        json.dump(payload, stream, allow_nan=False)


if __name__ == "__main__":
    main()
