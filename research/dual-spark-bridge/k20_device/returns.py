"""Durable transport/vocabulary originals and the unscored frozen-reader projection."""
import hashlib
import json
import os
import re
from pathlib import Path

from duplex_contract import fsdir
from ring_inputs import canonical, digest
from .inputs import BOOK, DEVICE, REV, ids_sha, require, uid


def file_sha(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def blob(path, raw, expected):
    with path.open("xb") as f:
        f.write(raw)
        f.flush()
        os.fsync(f.fileno())
    fsdir(path.parent)
    require(file_sha(path) == expected, "persisted tensor differs")
    return dict(file=path.name, bytes=len(raw), sha256=expected)


def native_vector(out, result, physical_uid):
    v = result["vocabulary"]["native_logits"]
    data = result["native_logits"]
    dtypes = {"torch.bfloat16":("bf16le",2), "torch.float16":("f16le",2), "torch.float32":("f32le",4)}
    dtype, size = dtypes[v["dtype"]]
    require(isinstance(data, bytes) and v["byteorder"] == "little" and v["elements"] == 262144
            and list(v["shape"]) in ([262144], [1,262144])
            and v["nbytes"] == len(data) == 262144*size and digest(data) == v["sha256"],
            "missing actual native full vocabulary")
    saved = blob(out/(physical_uid+"-native.bin"), data, v["sha256"])
    return dict(dtype=dtype, vocab=262144, column="native_pre_sampler", vector_file=saved["file"],
                vector_sha256=saved["sha256"], vector_bytes=saved["bytes"], vector_shape=v["shape"])


def records(path):
    with path.open("rb") as stream:
        for line in stream:
            if not line.endswith(b"\n"):
                break
            yield json.loads(line)


def project(directory, panel, *, origin=None):
    """Read-only. An interrupted JSONL tail proves no terminal outcome."""
    root = Path(directory)
    allocation = json.loads((root/"allocation.json").read_bytes())
    require(allocation["registration_sha256"] == BOOK and allocation["device_sha256"] == DEVICE,
            "projection for another book")
    started, finished = {}, {}
    questions = {q["qid"]: q for q in panel.inputs}
    source_file = root / "original.jsonl"
    for item in records(source_file):
        if origin is None:
            origin = item["origin"]
        require(item["origin"] == origin and item["role"] == "A", "wrong evidence scope or role")
        if item["kind"] == "intent":
            cell = item["cell"]
            key = cell["uid"]
            q = questions[cell["qid"]]
            require(key == item["uid"] == uid(allocation["ticket"], cell["arm"], cell["qid"])
                    and key not in started and item["actual_inputs"] == q["input_ids"]
                    and item["input_ids_sha256"] == q["input_ids_sha256"] and item["rendered"] == q["rendered"],
                    "duplicate or foreign physical intent")
            started[key] = cell
        if item["kind"] == "emitted":
            row = item["row"]
            key = row["uid"]
            q = questions[row["qid"]]
            require(key in started and key not in finished and all(row[k] == v for k, v in started[key].items()),
                    "orphan or duplicate return")
            require(item["worker_input_ids"] == q["input_ids"] and ids_sha(item["worker_input_ids"]) == row["input_ids_sha256"]
                    and item["actual_token_ids"] == [row["first_token"]] and type(row["first_token"]) is int
                    and 0 <= row["first_token"] < 262144 and row["token_source"] == "emitted"
                    and row["latency_ms"] == (item["finished_ns"] - item["started_ns"]) / 1e6,
                    "projected input, emission or latency differs from original")
            if origin == "target" or item.get("readout") is not None:
                proof = item["readout"]
                count = int(row["arm"][5:]) if row["arm"].startswith("ring_") else None
                layout = panel.layout(q, count or 0)
                step, = item["steps"]
                require(proof["attention_path"] == ("native" if count is None else "mounted_prefill" if count else "empty_native")
                        and proof["raw_column"] == "language_model.logits_processor"
                        and proof["model_output"] == "Gemma4ForConditionalGeneration.forward"
                        and proof["final_hidden_shape"] == [1,2816] and re.fullmatch("[0-9a-f]{64}", proof["final_hidden_sha256"])
                        and step["physical_token_ids"] == q["input_ids"] and (step["start"],step["end"]) == (0,q["tokens"])
                        and step["depths"] == ([] if count is None else list(range(1,31)))
                        and (count is None or step["logical_positions"] == layout.local_positions().tolist()),
                        "foreign native read point, positions or O consumption")
            path = root / (key + "-native.bin")
            v = item["vocabulary"]
            require(row["column"] == "native_pre_sampler" and row["vector_file"] == path.name
                    and not path.is_symlink() and path.stat().st_size == row["vector_bytes"] == v["nbytes"]
                    and file_sha(path) == row["vector_sha256"] == v["sha256"], "raw vocabulary not intact")
            finished[key] = row
    require(origin in ("target", "synthetic"), "missing evidence scope")
    cells = {uid(allocation["ticket"],arm,q["qid"]):(arm,q["qid"],q["index"])
             for arm in panel.meta["arms"] for q in panel.inputs}
    require(all(cells.get(k)==(c["arm"],c["qid"],c["index"]) for k,c in started.items()), "unregistered request")
    rows = [finished.get(key, dict(cell,status="unknown")) for key,cell in started.items()]
    return dict(panel=panel.meta["panel"], ticket=allocation["ticket"], origin=origin,
                lane="A5", registration_sha256=BOOK, model_revision=REV, device_sha256=DEVICE,
                ordered_inputs_sha256=panel.meta["ordered_inputs_sha256"], original_sha256=file_sha(source_file),
                allocation_sha256=digest(canonical(allocation)), rows=rows,
                unstarted=sum(k not in started for k in cells))
