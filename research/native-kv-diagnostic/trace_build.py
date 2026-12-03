"""Build diagnostic two without changing the original 443-token question or source PNG."""

import argparse
import hashlib
import json
from pathlib import Path

from diag_plan import encoded
from trace_plan import plan


def build(base, out):
    manifest = (base / "DEVICE.json").read_bytes()
    if (
        hashlib.sha256(manifest).hexdigest()
        != "79a4adeadd63a63bf2e1c7a33d609eb6d9a7d77e19d4f7acf1590b3a147fc7bd"
    ):
        raise ValueError("not the signed first diagnostic")
    old = json.loads(manifest)
    blobs = {}
    for name in (
        "diag_plan.py",
        "native_gate.py",
        "native_attention.py",
        "event.png",
        "wave-inputs.json",
    ):
        blob = (base / name).read_bytes()
        if hashlib.sha256(blob).hexdigest() != old["files"][name]["sha256"]:
            raise ValueError("changed base file " + name)
        blobs[name] = blob
    src = Path(__file__).parent
    for name in ("trace_plan.py", "trace_first_block.py", "trace_worker.py", "trace_wave.py"):
        blobs[name] = (src / name).read_bytes()
    rows = plan(json.loads(blobs["wave-inputs.json"]))
    order = [{k: row[k] for k in ("index", "arm", "row_id", "source_id", "event")} for row in rows]
    dev = {
        "ticket": "native-kv-diagnostic-02",
        "entry": "trace_wave.evaluate",
        "worker": "trace_worker.TraceWorker",
        "rpc": "native_trace",
        "maximum_requests": len(rows),
        "order": order,
        "inputs_sha256": old["inputs_sha256"],
        "image_sha256": old["image_sha256"],
        "files": {
            n: {"bytes": len(b), "sha256": hashlib.sha256(b).hexdigest()} for n, b in blobs.items()
        },
    }
    out.mkdir(exist_ok=False)
    for name, blob in {**blobs, "DEVICE.json": encoded(dev)}.items():
        with (out / name).open("xb") as f:
            f.write(blob)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    build(args.base, args.out)
