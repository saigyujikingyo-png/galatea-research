"""One custody child. The protocol contains only visible evidence and no labels."""
import argparse
import base64
import hashlib
import io
import json
import math
from pathlib import Path
import sys

from PIL import Image


REQUEST = "galatea.private-evaluation.requests.v1"
RESPONSE = "galatea.private-evaluation.returns.v1"


def require(ok, message):
    if not ok:
        raise ValueError(message)


def unique_object(items):
    result = {}
    for key, value in items:
        require(key not in result, "duplicate JSON key")
        result[key] = value
    return result


def load_requests(stream):
    doc = json.loads(stream.read().decode("utf-8"), object_pairs_hook=unique_object)
    require(set(doc) == {"schema", "panel", "checkpoint", "pairs", "anchors", "images"}
            and doc["schema"] == REQUEST, "request schema")
    require(all(isinstance(doc[k], str) and len(doc[k]) == 64 and
                all(c in "0123456789abcdef" for c in doc[k]) for k in ("panel", "checkpoint")),
            "artifact identity")
    require(isinstance(doc["pairs"], list) and len(doc["pairs"]) == 96 and
            isinstance(doc["anchors"], list) and len(doc["anchors"]) == 64 and
            isinstance(doc["images"], dict), "wrong panel size")
    pair_ids, events, anchors, images = set(), set(), set(), set()
    for pair in doc["pairs"]:
        require(set(pair) == {"pair", "left", "options", "members"} and
                all(isinstance(pair[k], str) and pair[k] for k in ("pair", "left")) and
                pair["pair"] not in pair_ids, "invalid pair")
        pair_ids.add(pair["pair"])
        opt = pair["options"]
        require(isinstance(opt, list) and len(opt) == 2 and opt[0] != opt[1]
                and all(isinstance(s, str) and s for s in opt), "invalid options")
        require(isinstance(pair["members"], list) and len(pair["members"]) == 2, "physical members")
        for member in pair["members"]:
            require(set(member) == {"event", "history", "png_sha256"} and
                    all(isinstance(v, str) and v for v in member.values())
                    and member["event"] not in events, "invalid event")
            events.add(member["event"])
            images.add(member["png_sha256"])
    for anchor in doc["anchors"]:
        require(set(anchor) == {"anchor", "prompt"} and all(isinstance(v, str) and v for v in anchor.values())
                and anchor["anchor"] not in anchors, "invalid anchor")
        anchors.add(anchor["anchor"])
    require(set(doc["images"]) == images, "unexpected or missing image")
    return doc


def image_rgb(encoded, expected):
    data = base64.b64decode(encoded, validate=True)
    require(hashlib.sha256(data).hexdigest() == expected, "PNG identity")
    with Image.open(io.BytesIO(data)) as image:
        require(image.format == "PNG", "image format")
        return image.convert("RGB")


def question(pair):
    a, b = pair["options"]
    return f"{pair['left']}\nA. {a}\nB. {b}\n请只答 A 或 B。"


def anchor_kl(off, opened):
    import torch

    p, q = off.double().log_softmax(-1), opened.double().log_softmax(-1)
    value = float((p.exp() * (p - q)).sum().item())
    require(math.isfinite(value) and value >= -1e-12, "invalid anchor divergence")
    return max(0.0, value)


def evaluate(req, backend):
    import torch

    events, anchors, donor_wires = [], [], []
    with torch.inference_mode():
        # Encode right inputs before loading the receiver. Only this process holds the wires.
        with backend.source() as encode:
            for pair in req["pairs"]:
                wires = []
                for member in pair["members"]:
                    digest = member["png_sha256"]
                    with image_rgb(req["images"][digest], digest) as rgb:
                        wires.append(encode(pair["pair"], member["event"], member["history"], rgb, digest))
                donor_wires.append(wires)
        with backend.receiver() as read:
            def row(text, condition, event_wire):
                logits = read(text, condition, event_wire)
                require(isinstance(logits, torch.Tensor) and logits.shape == (backend.vocab,) and
                        torch.isfinite(logits).all().item(), "invalid full vocabulary")
                return logits
            for pair, wires in zip(req["pairs"], donor_wires, strict=True):
                left = question(pair)
                for i, member in enumerate(pair["members"]):
                    record = {"pair": pair["pair"], "event": member["event"]}
                    for condition, selected in (("matched", i), ("swapped", 1 - i)):
                        logits = row(left, condition, wires[selected])
                        record[condition] = logits[list(backend.choices)].double().tolist()
                    events.append(record)
            for i, anchor in enumerate(req["anchors"]):
                source = donor_wires[i % len(donor_wires)][0]
                off = row(anchor["prompt"], "off", None)
                opened = row(anchor["prompt"], "unrelated", source)
                anchors.append({"anchor": anchor["anchor"], "kl": anchor_kl(off, opened)})
    return {"schema": RESPONSE, "panel": req["panel"], "checkpoint": req["checkpoint"],
            "events": events, "anchors": anchors}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--checkpoint", type=Path, required=True)
    args = p.parse_args()
    try:
        import torch
        from selected_backend import open_backend
        torch.set_num_threads(1)
        req = load_requests(sys.stdin.buffer)
        checkpoint = args.checkpoint.read_bytes()
        require(hashlib.sha256(checkpoint).hexdigest() == req["checkpoint"], "checkpoint identity")
        backend = open_backend(checkpoint, req["panel"], req["checkpoint"])
        result = evaluate(req, backend)
        encoded = json.dumps(result, ensure_ascii=False, allow_nan=False, separators=(",", ":")).encode("utf-8")
        sys.stdout.buffer.write(encoded)
        return 0
    except Exception:
        # Custodian receives failure without private strings, image data or partial rows.
        print("PANEL_EVALUATOR_FAILED", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
