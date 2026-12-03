"""Produce a narrow research payload from the physical source book and signed edge vectors."""

import argparse
import hashlib
import json
from pathlib import Path

from vision_book import PNG_SHA, encoded


PLAIN_GATE = "fd65a0b35d2df410d97eb4cd8033f4f89315179b42d9cfabac0840fbccd3f752"


def build(book_path, png_path, gate_path, edge_return, out):
    data = Path(book_path).read_bytes()
    book = json.loads(data)
    if data != encoded(book):
        raise ValueError("noncanonical physical input book")
    png = Path(png_path).read_bytes()
    gate = Path(gate_path).read_bytes()

    def sha(data):
        return hashlib.sha256(data).hexdigest()

    if sha(png) != PNG_SHA or sha(gate) != PLAIN_GATE:
        raise ValueError("changed public frame or vocabulary gate")
    src = Path(__file__).parent
    files = {"event.png": png, "vision-book.json": data, "native_gate.py": gate}
    for name in (
        "projected_input.py",
        "vision_book.py",
        "vision_wave.py",
        "vision_worker.py",
        "vision_verify.py",
    ):
        files[name] = (src / name).read_bytes()
    profile = {
        "weights_sha256": "c30411c2408b163b6261dc5314b38ac1d9103190ea7ed906019892db3d1d7143",
        "processor_sha256": book["processor_sha256"],
        "projection_sha256": "575a0d2ca52a365c7c26e46e9080d0e8e0bf5b7c44e33cc660a4cf29245dd81a",
    }
    edge = []
    receipt = None
    kind = book["kind"]
    if kind == "parity":
        if edge_return is None:
            raise ValueError("parity requires the edge projection return")
        gpu = Path(edge_return)
        receipt = (gpu / "result.json").read_bytes()
        result = json.loads(receipt)
        if result["outcome"] != "complete" or result["profile"] != profile:
            raise ValueError("different source checkpoint or projection")
        from safetensors.torch import load
        from vision_worker import digest

        measures = book["variants"]["2x280"]["crops"]
        for source, meta in zip(("full-280", "crop-280"), measures, strict=True):
            name = source + ".safetensors"
            blob = (gpu / name).read_bytes()
            vec = load(blob)["embedding"]
            row = next(r for r in result["rows"] if r["name"] == source)
            if (
                digest(vec) != row["payload_sha256"]
                or row["source"] != meta["source"]
                or list(vec.shape) != [meta["rows"], 2816]
                or row["pixel_sha256"] != meta["pixels_bf16_sha256"]
                or row["positions_sha256"] != meta["positions_sha256"]
            ):
                raise ValueError("different edge frame, pixel geometry or vector")
            files[name] = blob
            edge.append(
                {"file": name, "source": row["source"], "payload_sha256": row["payload_sha256"]}
            )
    spec = {
        "kind": kind,
        "worker": "vision_worker.VisionWorker",
        "rpc": "gemma_vision",
        "entry": "vision_wave.evaluate",
        "maximum_requests": len(book["order"]),
        "order": book["order"],
        "book_sha256": sha(data),
        "edge_receipt_sha256": sha(receipt) if edge else None,
        "profile": profile,
        "edge": edge,
        "files": {k: {"bytes": len(b), "sha256": sha(b)} for k, b in files.items()},
    }
    files["VISION-DEVICE.json"] = encoded(spec)
    out = Path(out)
    out.mkdir(exist_ok=False)
    for name, b in files.items():
        with (out / name).open("xb") as stream:
            stream.write(b)
    return {
        "kind": kind,
        "files": len(files),
        "device_sha256": sha(files["VISION-DEVICE.json"]),
        "book_sha256": sha(data),
        "rows": len(book["order"]),
    }


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    for k in ("book", "png", "gate", "out"):
        ap.add_argument("--" + k, type=Path, required=True)
    ap.add_argument("--edge-return", type=Path)
    args = ap.parse_args()
    print(json.dumps(build(args.book, args.png, args.gate, args.edge_return, args.out)))
