"""The second diagnostic uses one public input and eight distinct physical request identities."""

import hashlib
import re

from diag_plan import plan as original_plan
from trace_first_block import STAGES

ARMS = ("trace_plain_cold",) + ("trace_plain_warm",) * 5 + ("trace_self", "trace_marker")
HEX = re.compile("[0-9a-f]{64}")
SHAPES = {
    "qkv_projection": 8192,
    "query": 4096,
    "key": 2048,
    "value": 2048,
    "native_attention": 4096,
    "hook_return": 4096,
    "o_input": 4096,
    "router_logits": 128,
    "experts_consume_logits": 128,
}


def plan(inputs):
    base = original_plan(inputs)[0]
    return [
        {**base, "arm": arm, "index": i, "row_id": base["source_id"] + f"-block1-{i:02d}"}
        for i, arm in enumerate(ARMS)
    ]


def check_result(result, row, nonce, uid, reply):
    import torch

    if (
        reply is None
        or not reply.finished
        or reply.request_id != uid
        or len(reply.outputs) != 1
        or [result["argmax"]] != list(reply.outputs[0].token_ids)
        or any(row[k] != result[k] for k in ("index", "arm", "source_id", "row_id", "event"))
        or result["nonce"] != nonce
        or not (result["uid"] == uid or result["uid"].startswith(uid + "-"))
        or result["last_position"] != len(row["ids"]) - 1
    ):
        raise ValueError("wrong physical identity, emitted token or registered position")
    for name in ("native_logits", "sampler_logits"):
        table = result[name].reshape(-1)
        if (
            table.numel() != 262144
            or torch.isnan(table).any()
            or torch.isposinf(table).any()
            or not torch.isfinite(table).any()
        ):
            raise ValueError("incomplete or invalid whole vocabulary")
    if int(result["sampler_logits"].argmax()) != result["argmax"]:
        raise ValueError("worker emission differs from sampler table")
    n = len(row["ids"])
    s = result["trace"]["stages"]
    if set(s) != set(STAGES):
        raise ValueError("missing observation")

    def check_rows(entry, width):
        if (
            entry["shape"] != [n, width]
            or len(entry["sha256"]) != n
            or not all(isinstance(v, str) and HEX.fullmatch(v) for v in entry["sha256"])
        ):
            raise ValueError("stage is missing actual token positions")

    for k in STAGES:
        check_rows(s[k], SHAPES.get(k, 2816))
        if s[k]["dtype"] not in ("torch.bfloat16", "torch.float32"):
            raise ValueError("unexpected first-block precision")
    select = result["trace"]["observed_routing_selection"]
    if select is not None:
        if set(select) != {"weights", "ids"} or select["ids"]["dtype"] not in (
            "torch.int32",
            "torch.int64",
        ):
            raise ValueError("invalid routed expert identity")
        for v in select.values():
            check_rows(v, 8)
    mismatches = {}
    for a, b in (
        ("hook_return", "o_input"),
        ("block_output", "next_block_input"),
        ("expert_input", "experts_consume"),
        ("router_logits", "experts_consume_logits"),
        ("attention_residual", "router_input"),
    ):
        if s[a] != s[b]:
            mismatches[b] = [
                i for i, (x, y) in enumerate(zip(s[a]["sha256"], s[b]["sha256"])) if x != y
            ]
    changed = [
        i
        for i, (a, b) in enumerate(zip(s["native_attention"]["sha256"], s["hook_return"]["sha256"]))
        if a != b
    ]
    valid = not (
        (row["arm"] == "trace_marker" and changed != [n - 1])
        or (row["arm"] == "trace_self" and any(i < row["end"] for i in changed))
        or (row["arm"].startswith("trace_plain") and changed)
    )
    if (
        changed != result["trace"]["modified_positions"]
        or mismatches != result["trace"]["downstream_mismatches"]
        or result["trace"]["intervention_ok"] is not valid
        or result["trace"]["downstream_checked"] is not (not mismatches and valid)
    ):
        raise ValueError("reported causal witness differs from observed tensors")
    expected = hashlib.sha256(
        torch.tensor(row["ids"], dtype=torch.int64).numpy().tobytes()
    ).hexdigest()
    if (
        result["ids_sha256"] != expected
        or result["embeddings_sha256"]
        != "ee18936a8687cd09c5467eef1860b3dd94513db15ef416eefd1bee4772379160"
    ):
        raise ValueError("wrong real input, including projected image")


def compare(a, b):
    """Report *all* differing positions. Ordered boundaries alone cannot isolate an opaque kernel."""
    changed = {}
    for name in STAGES:
        sa = a["trace"]["stages"][name]
        sb = b["trace"]["stages"][name]
        if (sa["shape"], sa["dtype"]) != (sb["shape"], sb["dtype"]):
            raise ValueError("incompatible compared tensors")
        diffs = [i for i, (x, y) in enumerate(zip(sa["sha256"], sb["sha256"])) if x != y]
        if diffs:
            changed[name] = diffs
    route_changes = None
    ar = a["trace"]["observed_routing_selection"]
    br = b["trace"]["observed_routing_selection"]
    if ar is not None and br is not None:
        route_changes = {
            k: [i for i, (x, y) in enumerate(zip(ar[k]["sha256"], br[k]["sha256"])) if x != y]
            for k in ("ids", "weights")
        }
    return {
        "reference": a["row_id"],
        "trial": b["row_id"],
        "first_observed": next(iter(changed), None),
        "changed_positions": changed,
        "observed_route_changes": route_changes,
    }
