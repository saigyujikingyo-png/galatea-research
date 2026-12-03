"""Fetch just the public vision tower and connector from the two pinned model shards."""

import argparse
import hashlib
import json
import os
import struct
import time
from pathlib import Path
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen


REVISION = "a19cfe00be84568a6867111c9a68c9c44fdcffe6"
MODEL = "nvidia/Gemma-4-26B-A4B-NVFP4"
BASE = f"https://huggingface.co/{MODEL}/resolve/{REVISION}/"
CHUNK = 16 * 1024 * 1024
PROJECTOR = "575a0d2ca52a365c7c26e46e9080d0e8e0bf5b7c44e33cc660a4cf29245dd81a"


def digest(data):
    return hashlib.sha256(data).hexdigest()


def read_range(name, lo, stop):
    hi = stop - 1
    request = Request(
        f"{BASE}{name}?vision_range={lo}-{hi}",
        headers={"Range": f"bytes={lo}-{hi}", "Accept-Encoding": "identity"},
    )
    for attempt in range(3):
        try:
            with urlopen(request, timeout=75) as response:
                if response.status != 206 or not response.headers.get(
                    "Content-Range", ""
                ).startswith(f"bytes {lo}-{hi}/"):
                    raise ValueError("server returned a different range")
                data = response.read(stop - lo + 1)
                if len(data) != stop - lo:
                    raise EOFError("short range")
                return data
        except (HTTPError, URLError, TimeoutError, EOFError) as exc:
            if attempt == 2 or isinstance(exc, HTTPError) and exc.code in (401, 403, 404):
                raise
            time.sleep(2**attempt)


def config_files(root, hashes):
    for name in ("config.json", "processor_config.json", "model.safetensors.index.json"):
        path = root / name
        if not path.is_file():
            with urlopen(BASE + name, timeout=45) as response:
                blob = response.read(8_000_001)
            if digest(blob) != hashes[name]:
                raise ValueError("config differs from qualified model: " + name)
            with path.open("xb") as stream:
                stream.write(blob)
        if digest(path.read_bytes()) != hashes[name]:
            raise ValueError("changed local config: " + name)


def subset(root, shard, prefix, output, index):
    n = struct.unpack("<Q", read_range(shard, 0, 8))[0]
    if not 0 < n < 8_000_000:
        raise ValueError("invalid shard header size")
    raw_header = read_range(shard, 8, 8 + n)
    header = json.loads(raw_header)
    names = sorted(
        (k for k in index if k.startswith(prefix)),
        key=lambda k: header[k]["data_offsets"][0],
    )
    if not names or any(index[k] != shard or header[k]["dtype"] != "BF16" for k in names):
        raise ValueError("unexpected vision weight mapping")
    start = header[names[0]]["data_offsets"][0]
    end = start
    local = {}
    for name in names:
        item = header[name]
        lo, hi = item["data_offsets"]
        if end != lo:
            raise ValueError("vision weights ceased to be contiguous")
        local[name.removeprefix(prefix)] = {**item, "data_offsets": [lo - start, hi - start]}
        end = hi
    local_header = json.dumps(local, separators=(",", ":")).encode()
    local_header += b" " * (-len(local_header) % 8)
    prelude = struct.pack("<Q", len(local_header)) + local_header
    target = root / output
    partial = target.with_suffix(".partial")
    if not target.exists():
        if not partial.exists():
            with partial.open("xb") as stream:
                stream.write(prelude)
        with partial.open("r+b") as stream:
            if stream.read(len(prelude)) != prelude:
                raise ValueError("another weight selection used this partial file")
            done = stream.seek(0, os.SEEK_END) - len(prelude)
            if not 0 <= done <= end - start:
                raise ValueError("inconsistent download extent")
            while start + done < end:
                count = min(CHUNK, end - start - done)
                base = 8 + n + start + done
                blob = read_range(shard, base, base + count)
                stream.write(blob)
                stream.flush()
                done += count
        partial.rename(target)
    with target.open("rb") as stream:
        if (
            stream.read(len(prelude)) != prelude
            or target.stat().st_size != len(prelude) + end - start
        ):
            raise ValueError("inconsistent weight file")
        payload_digest = hashlib.file_digest(stream, "sha256").hexdigest()
    if prefix == "model.embed_vision." and payload_digest != PROJECTOR:
        raise ValueError("connector differs from the independently qualified projection")
    return {
        "shard": shard,
        "header_sha256": digest(raw_header),
        "range": [8 + n + start, 8 + n + end],
        "tensors": len(names),
        "bf16_bytes": end - start,
        "payload_sha256": payload_digest,
        "file": output,
    }


def fetch(issue_path, root):
    model = json.loads(issue_path.read_bytes())["model"]
    if model["revision"] != REVISION:
        raise ValueError("unexpected model revision")
    hashes = model["files"]
    root.mkdir(exist_ok=True)
    config_files(root, hashes)
    index = json.loads((root / "model.safetensors.index.json").read_bytes())["weight_map"]
    sets = [
        subset(
            root,
            "model-00001-of-00002.safetensors",
            "model.vision_tower.",
            "vision.safetensors",
            index,
        ),
        subset(
            root,
            "model-00002-of-00002.safetensors",
            "model.embed_vision.",
            "projector.safetensors",
            index,
        ),
    ]
    receipt = {"revision": REVISION, "source_model_files": hashes, "selected": sets}
    data = (json.dumps(receipt, sort_keys=True, indent=2) + "\n").encode()
    out = root / "weight-selection.json"
    if out.exists():
        if out.read_bytes() != data:
            raise ValueError("changed receipt for a completed selection")
    else:
        with out.open("xb") as stream:
            stream.write(data)
    print(json.dumps(sets))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--issue", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()
    fetch(args.issue, args.out)
