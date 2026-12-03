"""Deterministic RGB mechanism scenes, not a real-world training corpus."""
from __future__ import annotations

import argparse
from pathlib import Path
import hashlib
import json

import numpy as np
from PIL import Image, ImageDraw

SCENARIOS = ("approach", "retreat", "flicker", "occlusion",
             "active_present", "active_absent", "view_shift", "background_change")
SPLITS = {"train": range(16), "dev": range(16, 20), "sealed": range(20, 24)}
FRAMES = 80


def draw_object(draw, box, color, style):
    xy = tuple(int(v) for v in box)
    if style == 0:
        draw.ellipse(xy, fill=tuple(color), outline=(245, 245, 245), width=2)
    else:
        draw.rectangle(xy, fill=tuple(color), outline=(245, 245, 245), width=2)
    x0, y0, x1, y1 = xy
    for y in range(y0+3, y1-2, 5):
        draw.line((x0+3, y, x1-3, y), fill=tuple(int(x)//2 for x in color), width=1)


def make_scene(seed: int, scenario: str, *, frames: int = FRAMES) -> dict[str, np.ndarray]:
    if scenario not in SCENARIOS or frames < 8:
        raise ValueError("unknown scene or too short")
    rng = np.random.default_rng(seed)
    width, height, objects = 160, 96, 2
    colors = rng.integers(45, 225, (3, 3), dtype=np.uint8)
    # Distinct query exemplars without scene IDs, labels or textual metadata.
    colors[2] = (colors[0].astype(int)+110) % 180+40
    target = int(rng.integers(0, objects))
    styles = rng.integers(0, 2, objects)
    background = rng.integers(20, 55, (height, width, 3), dtype=np.uint8)
    rgb = np.empty((frames, height, width, 3), dtype=np.uint8)
    boxes = np.zeros((frames, objects, 4), np.float32)
    geometry = np.zeros((frames, objects, 8), np.float32)
    visible = np.ones((frames, objects), bool)
    observed = np.ones(frames, bool)
    dt = rng.uniform(.18, .22, frames).astype(np.float32)
    times = np.cumsum(dt)
    passive = np.zeros((frames, objects), np.float32)
    active = np.zeros((frames, objects), np.float32)
    query_known = np.arange(frames) >= frames//5
    search = np.zeros(frames, np.float32)
    scene_event = np.zeros(frames, np.float32)
    start_size = float(rng.uniform(.10, .16))
    query_image = Image.fromarray(background.copy())
    query_draw = ImageDraw.Draw(query_image)
    query_box = np.array([.38, .30, .62, .70], np.float32)
    query_color = colors[2] if scenario == "active_absent" else colors[target]
    query_style = 1 if scenario == "active_absent" else styles[target]
    draw_object(query_draw, query_box*np.array([width, height, width, height]), query_color, query_style)
    for t in range(frames):
        phase = t/(frames-1)
        pixels = background.copy()
        if scenario == "flicker":
            pixels[:height//2, width//2:] = rng.integers(0, 256, (height//2, width//2, 3), dtype=np.uint8)
        if scenario == "background_change" and t >= frames//2:
            pixels = np.flip(pixels, axis=1).copy()
            pixels[:height//3] = (90, 70, 45)
            scene_event[t] = float(t == frames//2)
        canvas = Image.fromarray(pixels)
        draw = ImageDraw.Draw(canvas)
        for k in range(objects):
            size = start_size + .025*k
            if k == target and scenario in ("approach", "retreat"):
                size += .20*(phase if scenario == "approach" else 1-phase)
            cx = (.28 if k == 0 else .73)+.03*np.sin(phase*2*np.pi+k)
            cy = .62+.04*np.cos(phase*2*np.pi+k)
            if scenario == "view_shift":
                cx += .07*np.sin(phase*3*np.pi)
            w, h = size, min(.55, size*width/height)
            boxes[t, k] = (cx-w/2, cy-h/2, cx+w/2, cy+h/2)
            geometry[t, k] = (cx, cy, w, h, w*h, cx-w/2, cy-h/2, 1.)
            if scenario == "occlusion" and k == target and frames//3 <= t < frames//2:
                visible[t, k] = False
            if visible[t, k]:
                draw_object(draw, boxes[t, k]*np.array([width, height, width, height]),
                            colors[k], styles[k])
            if query_known[t] and scenario != "active_absent" and k == target and visible[t, k]:
                active[t, k] = 1.
            if k == target and scenario == "approach" and t > 0:
                passive[t, k] = 1.
            if k == target and scenario == "occlusion" and t == frames//2:
                passive[t, k] = 1.
        rgb[t] = np.asarray(canvas)
        search[t] = float(query_known[t] and not active[t].any())
    # Irregular missing observations: never encode stale frames as fresh zeros.
    observed[11::17] = False
    known = visible & observed[:, None]
    return {"rgb": rgb, "boxes": boxes, "geometry": geometry, "visible": visible,
            "observed": observed, "known": known, "dt": dt, "time": times,
            "query_rgb": np.asarray(query_image), "query_box": query_box,
            "query_known": query_known, "passive_target": passive,
            "active_target": active, "search_target": search, "scene_target": scene_event}


def write_corpus(directory: Path) -> dict:
    directory.mkdir(exist_ok=False)
    manifest = {"schema": "synthetic-rgb-scenes-v1", "frames": FRAMES,
                "scope": "Synthetic shapes and authored event labels; no human affect labels or real-world quality claim.",
                "scenes": []}
    for split, groups in SPLITS.items():
        for group in groups:
            # Same appearance variants remain in the same split.
            seed = 90311+group*1709
            for scenario in SCENARIOS:
                name = f"group-{group:02}-{scenario}.npz"
                data = make_scene(seed, scenario)
                with (directory/name).open("xb") as f:
                    np.savez_compressed(f, **data)
                manifest["scenes"].append({"file": name, "split": split,
                                          "group": group, "scenario": scenario,
                                          "sha256": hashlib.sha256((directory/name).read_bytes()).hexdigest()})
    raw = json.dumps(manifest, indent=2, sort_keys=True)+"\n"
    (directory/"manifest.json").write_text(raw, encoding="utf-8", newline="\n")
    return {"scenes": len(manifest["scenes"]),
            "manifestSha256": hashlib.sha256((directory/"manifest.json").read_bytes()).hexdigest()}


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    print(json.dumps(write_corpus(args.output)))
