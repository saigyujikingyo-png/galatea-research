"""Frozen public teacher inputs and CPU-verifiable full request evidence."""
import hashlib
import json
import struct
from pathlib import Path

TAG = "native-kv-cutlass-teacher-a-w01-r02"
PAIR = "c971aab5c0bf5dc8b8d30754a16b91c31f654a0c10521c5c086dadbe3dfd972d"
INPUT = "94a0df60a36a682b2931372c5ea1112dfeefc0f14dfaedc8752022f19a6c3f9e"
REQUESTS = "ec842432d84f74d4f4284196939d2b2b22d8499895e2e171ba9b78430474d983"
CTX = "09c2b8be6a81475467b7"
GPU = "GPU-REPLACE-8AA1E9"
NODE = "compute-f2a5.example.invalid"
IMAGE = "sha256:4ceb6c60eed291c1d179c35674bd8ece7acfd4f9abe8b9be83a6a4dcc3c70ea2"
SOURCE = "d2228313c93fd4d87d3f89e44a218a697803bb29d1bc73018e71ee77deef5880"
BACKEND = "VLLM_CUTLASS"
CLASS = "vllm.model_executor.layers.fused_moe.experts.cutlass_moe.CutlassExpertsFp4"
GEN = dict(temperature=0., max_tokens=24, ignore_eos=False, stop_token_ids=[])
BODY = "Public A2 five paired displays. One cold native CUTLASS teacher. Ten separate requests, max 24 tokens each. Zero updates. Sole launcher Codex. Ledger writer Codex."


def need(ok, message):
    if not ok:
        raise ValueError(message)


def panel_digest(raw):
    return hashlib.sha256(raw).hexdigest()


def load_panel(root):
    def lines(name, pin):
        raw = (Path(root) / name).read_bytes()
        need(panel_digest(raw) == pin, name + " hash")
        return [json.loads(line) for line in raw.splitlines()]
    rows = lines("teacher-inputs.jsonl", INPUT)
    refs = lines("REQUESTS.jsonl", REQUESTS)
    refs = [r for r in refs if r["arm"] == "teacher"]
    need(len(refs) == len(rows) == 10, "teacher denominator")
    for r, ref in zip(rows, refs, strict=True):
        need(r["context"] == CTX and r["arm"] == "teacher" and r["lane"] == "A2"
             and all(ref[k] == r[k] for k in ("id","display","arm","context","lane")), "teacher alignment")
        need(panel_digest(r["rendered"].encode()) == ref["rendered_utf8_sha256"]
             and len(r["prompt_token_ids"]) == ref["prompt_tokens"] and
             ref["source_sequence_sha256"] == r["source_sequence_sha256"], "render or sources")
        for key, pin in (("prompt_token_ids","prompt_ids_i64le_sha256"),("focus_ids","focus_ids_i64le_sha256")):
            ids = r[key]
            need(panel_digest(struct.pack("<" + "q"*len(ids), *ids)) == ref[pin], "token digest")
    need(len({r["id"] for r in rows}) == 5 and
         {(r["id"],r["display"]) for r in rows} == {(r["id"],d) for r in rows for d in "uv"}, "display pairs")
    return rows


def check_result(r, intent, result, model):
    uid, nonce = intent["uid"], intent["nonce"]
    need((intent["id"], intent["display"]) == (r["id"], r["display"]) and
         result["uid"] == uid and result["nonce"] == nonce and result["process"] == model["process"]
         and (result["worker_uid"] == uid or result["worker_uid"].startswith(uid + "-")), "worker binding")
    need(model["classes"] == [CLASS]*30 and model["backends"] == [BACKEND]*30 and model["source"] == SOURCE,
         "loaded implementation")
    emitted = result["token_ids"]
    need(1 <= len(emitted) <= 24 and all(type(t) is int and 0 <= t < 262144 for t in emitted) and result["first_token_id"] == emitted[0] and
         isinstance(result["text"], str) and (result["finish_reason"] == "stop" or
         (result["finish_reason"] == "length" and len(emitted) == 24)), "terminal generation")
    steps = result["steps"]
    need(len(steps) == len(emitted), "native step count")
    start = 0
    for step, ids in zip(steps, [r["prompt_token_ids"], *([t] for t in emitted[:-1])], strict=True):
        need(step["ids"] == ids and step["start"] == start and step["positions"] == list(range(start,start+len(ids))),
             "physical input or position")
        layers = step["layers"]
        need(len(layers) == 30 and all(chunks and all(type(n) is int and n > 0 for n in chunks)
             and sum(chunks) == len(ids) for chunks in layers), "incomplete per-layer expert traversals")
        start += len(ids)
