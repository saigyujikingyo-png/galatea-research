"""Register the public image, a second crop, native token spans and balanced timing rows."""

import argparse
import hashlib
import json
from pathlib import Path

from PIL import Image

BOOK_SHA = "d8fd3ce7002381de496333ddb8f39bf78258f52aa7e009ca54a227836278a995"
PNG_SHA = "25204c2e092ce3412394c5d1679ddc4a5c2618881b117239173d6acb0a9cd652"
ANCHOR = "dfa1ca16f19e2a366e180c3d-original-first-reversed"
BOI, SOFT, EOI = 255999, 258880, 258882
ROI = (32, 32, 160, 128)


def encoded(obj):
    return (
        json.dumps(obj, sort_keys=True, ensure_ascii=False, separators=(",", ":"), allow_nan=False)
        + "\n"
    ).encode()


def public_frames(png_path):
    path = Path(png_path)
    if hashlib.sha256(path.read_bytes()).hexdigest() != PNG_SHA:
        raise ValueError("public image changed")
    with Image.open(path) as img:
        full = img.convert("RGB")
    if full.size != (192, 192):
        raise ValueError("unexpected source image size")
    crop = full.crop(ROI)
    crop_source = hashlib.sha256(encoded([PNG_SHA, ROI, "RGB"]) + crop.tobytes()).hexdigest()
    return [(PNG_SHA, full), (crop_source, crop)]


def variant(lex, measures, budget):
    ids, offsets, expanded_lex, text = [], [], [], []
    pos = lex.index(SOFT)
    ordinary = [i for i in lex[pos + 1 :] if 1000 <= i < BOI]
    if not ordinary or lex.count(SOFT) != 1:
        raise ValueError("expected one lexical image in the source question")
    ids.extend(lex[:pos])
    expanded_lex.extend(lex[:pos])
    text.extend(lex[:pos])
    for j, image in enumerate(measures):
        if j:
            ids.append(107)
            expanded_lex.append(107)
            text.append(107)
        offsets.append(len(ids))
        ids.extend([BOI, *([SOFT] * image["rows"]), EOI])
        expanded_lex.append(SOFT)
        text.extend(ordinary[k % len(ordinary)] for k in range(image["rows"] + 2))
    for out in (ids, expanded_lex, text):
        out.extend(lex[pos + 1 :])
    return {
        "budget": budget,
        "lex": expanded_lex,
        "ids": ids,
        "text": text,
        "offsets": offsets,
        "crops": measures,
    }


def make_book(base_book, png_path, proc_path, kind):
    from edge_tower import image_processor, patches, tensor_digest

    raw = Path(base_book).read_bytes()
    if hashlib.sha256(raw).hexdigest() != BOOK_SHA:
        raise ValueError("different original public book")
    anchor = next(x for x in json.loads(raw)["questions"] if x["id"] == ANCHOR)
    config = Path(proc_path).read_bytes()
    processor_sha = hashlib.sha256(config).hexdigest()
    if processor_sha != "32bdf45d2ad4cc29a0822ddd157a182de76644f0419a6228d151495256e9813c":
        raise ValueError("different processor")
    proc = image_processor(config)
    frames = public_frames(png_path)
    variants = {}
    for budget, n_images in (
        [(70, 1), (140, 1), (280, 1)] if kind == "refresh" else [(280, 1), (280, 2)]
    ):
        measures = []
        for source, img in frames[:n_images]:
            pv, pp = patches(proc, [img], budget)
            counts = int((pp[..., 0] >= 0).sum())
            if counts % 9:
                raise ValueError("unpooled padding geometry")
            measures.append(
                {
                    "source": source,
                    "width": img.width,
                    "height": img.height,
                    "valid_patches": counts,
                    "patch_capacity": int(pv.shape[1]),
                    "rows": counts // 9,
                    "pixels_bf16_sha256": tensor_digest(pv),
                    "positions_sha256": tensor_digest(pp),
                }
            )
        name = f"{n_images}x{budget}"
        variants[name] = variant(anchor["lex"], measures, budget)
    if variants["1x280"]["ids"] != anchor["ids"]:
        raise ValueError("280-token variant differs from the physical reference")
    order = []

    def add(arm, view, rep, role):
        idx = len(order)
        order.append(
            {
                "index": idx,
                "row_id": f"{kind}-{idx:02d}-{view}-{arm}",
                "arm": arm,
                "variant": view,
                "repeat": rep,
                "role": role,
            }
        )

    if kind == "refresh":
        budgets = (70, 140, 280)
        for rep in range(11):
            for j in range(3):
                b = budgets[(j + rep) % 3]
                arms = ("pixel", "text") if (j + rep) % 2 == 0 else ("text", "pixel")
                for arm in arms:
                    add(arm, f"1x{b}", rep, "warmup" if rep == 0 else "measure")
    elif kind == "parity":
        for view in variants:
            for rep, arm in enumerate(("pixel", "pixel", "pixel", "local", "local", "edge")):
                add(
                    arm,
                    view,
                    rep,
                    "reference"
                    if rep == 0
                    else ("ordinary_repeat" if arm == "pixel" else "transfer"),
                )
    else:
        raise ValueError("unknown ticket kind")
    return {
        "kind": kind,
        "source_book_sha256": BOOK_SHA,
        "png_sha256": PNG_SHA,
        "anchor": ANCHOR,
        "processor_sha256": processor_sha,
        "variants": variants,
        "order": order,
    }


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    for arg in ("base-book", "png", "processor", "out"):
        ap.add_argument("--" + arg, type=Path, required=True)
    ap.add_argument("--kind", choices=["refresh", "parity"], required=True)
    args = ap.parse_args()
    book = make_book(args.base_book, args.png, args.processor, args.kind)
    with args.out.open("xb") as f:
        f.write(encoded(book))
    print(hashlib.sha256(encoded(book)).hexdigest(), len(book["order"]))
