"""Small independently pinned registrations for native captures."""
from dataclasses import asdict
import json
from pathlib import Path
import re
from time import monotonic_ns

from galatea_duplex.contracts import EventRef
from .payload import Binding, encoded, require, sha

FILES_SHA256 = "b2099a4ebc145ba508a125c9eea2b58cf71c358d27f49ffea4a2dab83a772be5"
MAX_MANIFEST = 32768


def read_binding(record):
    return Binding(**{**record, "ref": EventRef(**record["ref"])})


def verify_model(root, pilot_inputs):
    started = monotonic_ns()
    files = pilot_inputs.inputs_identity(root, weights=True)
    require(sha(encoded(files)) == FILES_SHA256, "different executing model files")
    file_bytes = {name:(Path(root)/name).stat().st_size for name in files}
    return dict(revision=pilot_inputs.REV, files=files, files_sha256=FILES_SHA256,
                weight_shards={n:files[n] for n in pilot_inputs.SHARDS},
                file_bytes=file_bytes, read_bytes=sum(file_bytes.values()),
                elapsed_ns=monotonic_ns()-started)


def capture_manifest(captures, model_identity):
    """B verifies the captured packets. Deliver the small manifest digest independently."""
    require(sha(encoded(model_identity["files"])) == model_identity["files_sha256"] == FILES_SHA256, "model identity")
    rows = []
    for b, packet in captures:
        require(packet.ref == b.ref and sha(packet.payload) == packet.sha256, "B capture binding")
        rows.append(dict(binding=asdict(b), sha256=packet.sha256))
    raw = encoded(dict(version=1, model_files_sha256=FILES_SHA256, captures=rows))
    read_manifest(raw,sha(raw))
    return raw


def read_manifest(raw,expected):
    require(type(raw) is bytes and 0 < len(raw) <= MAX_MANIFEST and sha(raw) == expected, "capture manifest digest")
    data = json.loads(raw)
    require(set(data) == {"version","model_files_sha256","captures"} and data["model_files_sha256"] == FILES_SHA256
            and type(data["version"]) is int and data["version"] == 1 and encoded(data)==raw, "capture manifest schema")
    require(isinstance(data["captures"],list) and data["captures"], "empty capture manifest")
    rows = {}
    for item in data["captures"]:
        require(set(item) == {"binding","sha256"} and re.fullmatch("[0-9a-f]{64}",item["sha256"]), "capture digest")
        b = read_binding(item["binding"])
        key = (b.layout,b.ref)
        require(key not in rows, "duplicate capture layout/ref")
        rows[key] = (b,item["sha256"])
    return rows
