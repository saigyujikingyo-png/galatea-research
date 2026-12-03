"""Capture edge-projected public frames and compare the square 280 view to a Spark raw capture."""

import argparse
from dataclasses import asdict
from datetime import datetime, timezone
import hashlib
import io
import json
import os
from pathlib import Path
import socket
import subprocess
import tarfile
import time

from safetensors.torch import save_file
import torch
import transformers

from edge_tower import EdgeTower, tensor_digest
from vision_book import public_frames, encoded

REFERENCE_TAR = "e728ae2f4ea9c50aef76fb4cc6943f651eeb6e32021ee7874466bd25f0158336"


def stamped():
    return datetime.now(timezone.utc).isoformat()


def save(path, obj):
    with path.open("xb") as stream:
        stream.write(encoded(obj))


def archive_reference(path):
    with path.open("rb") as stream:
        if hashlib.file_digest(stream, "sha256").hexdigest() != REFERENCE_TAR:
            raise ValueError("wrong Spark reference return")
    with tarfile.open(path, "r:") as archive:
        blob = archive.extractfile("freeze/dfa1ca16f19e2a366e180c3d.pt").read()
    return torch.load(io.BytesIO(blob), map_location="cpu", weights_only=True)["native"]


def run(args):
    frames = public_frames(args.png)
    reference = archive_reference(args.reference_tar)
    args.out.mkdir(exist_ok=False)
    device = torch.device(args.device)
    admission = {
        "utc": stamped(),
        "host": socket.gethostname(),
        "pid": os.getpid(),
        "owner": "Galatea Ubuntu side",
        "device": str(device),
        "writes": str(args.out),
        "input": "one approved public PNG and one derived crop",
        "torch": str(torch.__version__),
        "transformers": transformers.__version__,
        "threads": torch.get_num_threads(),
        "weights_receipt_sha256": hashlib.sha256(
            (args.weights / "weight-selection.json").read_bytes()
        ).hexdigest(),
    }
    try:
        if device.type == "cuda":
            if (
                torch.cuda.device_count() != 1
                or torch.cuda.get_device_name(device) != args.expected_gpu
            ):
                raise ValueError("edge accelerator identity differs")
            free, total = torch.cuda.mem_get_info(device)
            cap = 5 * 1024**3
            admission.update(
                name=args.expected_gpu,
                free_bytes=free,
                total_bytes=total,
                allocator_cap_bytes=cap,
                compute_processes=subprocess.check_output(
                    ["nvidia-smi", "--query-compute-apps=pid,used_memory", "--format=csv,noheader"],
                    text=True,
                ).splitlines(),
            )
            if free < cap + 12 * 1024**3:
                raise ValueError("insufficient headroom for the edge vision run")
            torch.cuda.set_per_process_memory_fraction(cap / total, device)
        save(args.out / "admission.json", admission)
        t0 = time.monotonic_ns()
        tower = EdgeTower(args.weights, device=device, attention=args.attention)
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        loaded = time.monotonic_ns() - t0
        rows = []
        for i, (name, crop, budget) in enumerate(
            (("full-70", 0, 70), ("full-140", 0, 140), ("full-280", 0, 280), ("crop-280", 1, 280))
        ):
            if device.type == "cuda" and torch.cuda.mem_get_info(device)[0] < 12 * 1024**3:
                raise ValueError("edge headroom changed")
            source, image = frames[crop]
            started = time.monotonic_ns()
            result, info = tower.encode(image, budget)
            elapsed = time.monotonic_ns() - started
            # encode returns an owning, CPU-resident tensor after all dependencies have completed.
            row = {
                **info,
                "name": name,
                "source": source,
                "size": list(image.size),
                "budget": budget,
                "host_start_ns": started,
                "host_elapsed_ns": elapsed,
                "first_request": i == 0,
            }
            if crop == 0 and budget == 280:
                native = reference["encoded_image"]
                if result.shape != native.shape:
                    raise ValueError("Spark projected geometry differs")
                d = result.float() - native.float()
                row.update(
                    spark_projection_sha256=tensor_digest(native),
                    elements=native.numel(),
                    bits_different=int(
                        (result.view(torch.int16) != native.view(torch.int16)).sum()
                    ),
                    rel_l2=float(d.norm() / native.float().norm()),
                    max_abs=float(d.abs().max()),
                    pixel_match=info["pixel_sha256"] == tensor_digest(reference["pixels"]),
                    positions_match=info["positions_sha256"]
                    == tensor_digest(reference["patch_positions"]),
                )
            save_file({"embedding": result}, str(args.out / (name + ".safetensors")))
            save(args.out / (name + ".json"), row)
            rows.append(row)
        summary = {
            "utc": stamped(),
            "outcome": "complete",
            "admission": admission,
            "model_load_ns": loaded,
            "profile": asdict(tower.profile),
            "attention": args.attention,
            "rows": rows,
        }
        if device.type == "cuda":
            summary["allocated_peak_bytes"] = torch.cuda.max_memory_allocated(device)
        save(args.out / "result.json", summary)
        print(json.dumps(rows, ensure_ascii=False))
    except BaseException as exc:
        save(
            args.out / "failed.json", {"utc": stamped(), "error": repr(exc), "physical": admission}
        )
        raise


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    for name in ("weights", "png", "reference-tar", "out"):
        parser.add_argument("--" + name, required=True, type=Path)
    parser.add_argument("--device", choices=("cpu", "cuda:0"), required=True)
    parser.add_argument("--expected-gpu")
    parser.add_argument("--attention", default="sdpa", choices=("sdpa", "eager"))
    run(parser.parse_args())
