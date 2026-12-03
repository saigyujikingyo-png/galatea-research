"""Build the diagnostic payload using the immutable source image, token book and gate."""

import argparse
import hashlib
import json
from pathlib import Path
from diag_plan import BOOK_SHA, IMAGE_SHA, encoded, plan

R02_DEVICE = "472b2741df9a16668919185be58f74684e33357db289c48c9abca9aa70db3ba9"


def build(base, output, attention):
    old = base / "device"
    md = (old / "DEVICE.json").read_bytes()
    if hashlib.sha256(md).hexdigest() != R02_DEVICE:
        raise ValueError("different r02 device inventory")
    manifest = json.loads(md)
    inv = manifest["files"]
    local = Path(__file__).resolve().parent
    blobs = {
        name: (local / name).read_bytes()
        for name in ("diag_plan.py", "diag_reference.py", "diag_worker.py", "diagnose.py")
    }
    blobs["native_attention.py"] = attention.read_bytes()
    for name in ("native_gate.py", "event.png", "wave-inputs.json"):
        raw = (old / name).read_bytes()
        if hashlib.sha256(raw).hexdigest() != inv[name]["sha256"]:
            raise ValueError("source differs: " + name)
        blobs[name] = raw
    rows = plan(json.loads(blobs["wave-inputs.json"]))
    indexes = {n: {"sha256": hashlib.sha256(b).hexdigest(), "bytes": len(b)} for n, b in blobs.items()}
    device = {
        "ticket": "native-kv-diagnostic-01",
        "baseline_device_sha256": R02_DEVICE,
        "inputs_sha256": BOOK_SHA,
        "image_sha256": IMAGE_SHA,
        "worker": "diag_worker.DiagnosticWorker",
        "entry": "diagnose.evaluate",
        "maximum_requests": len(rows),
        "files": indexes,
        "order": [{k: r[k] for k in ("index", "arm", "row_id", "source_id")} for r in rows],
    }
    output.mkdir(mode=0o700, parents=False, exist_ok=False)
    for name, data in {**blobs, "DEVICE.json": encoded(device)}.items():
        with (output / name).open("xb") as out:
            out.write(data)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--base", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--attention", type=Path, required=True)
    a = p.parse_args()
    build(a.base, a.out, a.attention)
