"""Create two real, different small sender checkpoint files and a public, answer-free transport fixture."""
import argparse
import base64
import hashlib
import io
import json
from pathlib import Path
import sys

from PIL import Image
import torch


def make_weights(directory, channels):
    sys.path.insert(0, str(channels))
    from fixture_backend import FORMAT, VOCAB, WIDTH
    from sender_warmup import LocalReadout, SharedSender
    # Public deterministic engineering controls. These models have never been trained.
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(1707)
        sender = SharedSender(torch.zeros(WIDTH), key_dim=8)
        reader = LocalReadout(WIDTH, key_dim=8)
        checkpoint = {"format": FORMAT, "width": WIDTH, "reader": reader.state_dict(),
                      "byte_table": torch.randn(VOCAB, WIDTH), "head": torch.randn(VOCAB, WIDTH)}
        out = {}
        for variant in ("a", "b"):
            states = {k: v.detach().clone() for k, v in sender.state_dict().items()}
            if variant == "b":
                states["value_up.weight"] *= -5
            with (directory / f"checkpoint-{variant}.pt").open("xb") as f:
                torch.save({**checkpoint, "sender": states}, f)
            out[variant] = hashlib.sha256((directory/f"checkpoint-{variant}.pt").read_bytes()).hexdigest()
        return out


def image(n):
    png = Image.new("RGB", (4, 4))
    png.putdata([((n*17+i*3) % 256, (n*31+i*9) % 256, (n*57+i*11) % 256) for i in range(16)])
    stream = io.BytesIO()
    png.save(stream, format="PNG")
    raw = stream.getvalue()
    return hashlib.sha256(raw).hexdigest(), base64.b64encode(raw).decode("ascii")


def public_request(checkpoint):
    request = {"schema": "galatea.private-evaluation.requests.v1",
               "panel": hashlib.sha256(b"public-panel-evaluator-selftest-v1").hexdigest(),
               "checkpoint": checkpoint, "pairs": [], "anchors": [], "images": {}}
    for i in range(96):
        members = []
        for j in range(2):
            digest, encoded = image(2*i+j)
            request["images"][digest] = encoded
            members.append({"event": f"e-{i}-{j}", "history": f"public sample {i} {'ocean' if j else 'hill'}",
                            "png_sha256": digest})
        request["pairs"].append({"pair": f"pair-{i}", "left": f"Public exercise {i}?",
                                 "options": [f"circle-{i}", f"square-{i}"], "members": members})
    request["anchors"] = [{"anchor": f"anchor-{i}", "prompt": f"Public anchor {i}."} for i in range(64)]
    return request


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--source", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    a = p.parse_args()
    a.out.mkdir(parents=True, exist_ok=False)
    weights = make_weights(a.out, a.source)
    for k, v in weights.items():
        with (a.out / f"request-{k}.json").open("x", encoding="utf-8") as f:
            json.dump(public_request(v), f, ensure_ascii=False)
    print(json.dumps({"checkpoints": weights, "pairs": 96, "anchors":64}))


if __name__ == "__main__":
    main()
