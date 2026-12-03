"""Frozen O300 receive stage. The entry point owns the signed book, kit, wheel overlay and device lease."""
import hashlib
import json
import re
import sys
from contextlib import ExitStack

import torch

from cross_anchors import SITES, VOCAB, _capture
from fixed_o300 import forward_backend, loaded_receiver
from fixed_o300_records import prepare, require, sha
from receiver_order_score import LETTERS

CHECKPOINT = "7c62284724362a2482f07f81ce903d0cd6cfc52939035c0249ffbc3b414e04b3"
# Both are measured in the previous same-board O300 physical receive/complete.json
# (SHA-256 db2b0ae34d3a9d86f72bf47c9e5842227d33a3a162a6a4d32349fdb56d221fbe).
RECEIVER_RUNTIME = "390283aac3fe956f74e570fd00679cb10f6e0abd6f5a98b3b0a75b6384753aa5"
ADAPTER_PARAMETERS = "825daa87af4b29b3ada60776156424a01c7c2086fe27fc9e19385b806b514ba3"
FACES = ("current-original", "current-reversed", "first-original", "first-reversed")
AXES = ("swap_current", "swap_first")
WIRES = ("Z", "S")
CALLS = 100


def _bytes(tensor):
    return tensor.detach().cpu().contiguous().view(torch.uint8).numpy().tobytes()


def _panel(a, book, frozen_data):
    from twoq_inputs import load_events, neighbors

    require(sys.byteorder == "little", "expected little-endian tensor bytes")
    events = load_events(a.data)
    ids = sorted(events)
    require(len(ids) == 4 and set(ids) == set(frozen_data) == set(book["tokens"]["events"]),
            "different four-event panel")
    adjacent = neighbors(events)
    require(set(adjacent) == set(ids), "incomplete event neighbors")
    for event in ids:
        edges = adjacent[event]
        require(set(edges) == set(AXES) and len({event, *edges.values()}) == 3
                and all(n in events and adjacent[n][axis] == event for axis, n in edges.items()),
                "invalid single-axis swap graph")

    records = book["tokens"]["questions"]
    require(set(records) == set(FACES), "different question faces")
    prompts = {}
    for face in FACES:
        r = records[face]
        tokens = r["expanded_ids"]
        require(tokens and tokens == r["lexical_ids"] and all(type(t) is int and 0 <= t < VOCAB for t in tokens)
                and r["last_token"] == tokens[-1] and r["last_position"] == len(tokens)-1
                and type(r["boundary"]) is int and 0 <= r["boundary"] < len(tokens), "invalid signed bare question")
        question = torch.tensor([tokens], dtype=torch.long)
        prompts[face] = (question, r["boundary"], hashlib.sha256(_bytes(question)).hexdigest())
    require(len({digest for _, _, digest in prompts.values()}) == len(FACES), "duplicate signed question tokens")

    wires = {}
    for event in ids:
        artifact = frozen_data[event]
        require(artifact["event"] == event, "frozen tensor belongs to another event")
        for name in WIRES:
            tensor = artifact[name]
            require(tensor.shape == (8, 2816) and tensor.dtype == torch.bfloat16 and torch.isfinite(tensor).all().item(),
                    "invalid frozen event slots")
            wires[event, name] = (tensor.unsqueeze(0), hashlib.sha256(_bytes(tensor)).hexdigest())
    return prompts, wires, adjacent


def _cells(run, adjacent):
    for face in FACES:
        yield {"wire": "off", "condition": "off", "event": None, "source_event": None, "face": face,
               "call_id": f"{run}/receive/{face}/off"}
        for event in sorted(adjacent):
            for wire in WIRES:
                for condition in ("matched", *AXES):
                    source = event if condition == "matched" else adjacent[event][condition]
                    yield {"wire": wire, "condition": condition, "event": event, "source_event": source,
                           "face": face, "call_id": f"{run}/receive/{face}/{event}/{wire}/{condition}"}


def _physical_condition(condition):
    return "swapped" if condition in AXES else condition


def _check_call(row, cell, prompt, wire_sha):
    ids, boundary, input_sha = prompt
    physical = row["physical"]
    opened = cell["wire"] != "off"
    sites = SITES if opened else []
    require(row["input_ids_sha256"] == input_sha and physical["read_position"] == ids.shape[1]-1
            and physical["condition"] == _physical_condition(cell["condition"]), "wrong physical input, position or arm")
    require(row["source_wire_sha256"] == wire_sha == physical["wire_sha256"] and physical["stock"] is (not opened)
            and physical["sites"] == sites and physical["caps"] == [1.] * 5
            and physical["first_affected"] == (boundary if opened else None)
            and physical["external_rope_positions"] == ([max(0, boundary-1)] * 8 if opened else [])
            and [list(m) for m in physical["observed_maps"]] == [[site, wire_sha] for site in sites],
            "different frozen source or delivered slot maps")


def _mirrors(rows):
    # After the map checks, two swap reads must reproduce the source neighbor's own matched row.
    matched = {(r["event"], r["face"], r["wire"]): r for r in rows if r["condition"] == "matched"}
    for row in rows:
        if row["condition"] in AXES:
            source = matched[row["source_event"], row["face"], row["wire"]]
            require(all(row[k] == source[k] for k in ("source_wire_sha256", "input_ids_sha256", "candidate",
                                                       "logits_sha256")), "different physical mirror read")


def _check_endpoint(identity, parameters):
    from campaign_plan import canonical
    require(canonical(identity) == RECEIVER_RUNTIME and parameters == ADAPTER_PARAMETERS,
            "different measured O300 runtime or applied adapter parameters")


def _check_runtime(identity, same_original, audit, calls):
    require(isinstance(identity, dict) and identity.get("scope") == "full_26b_research"
            and identity.get("compute_capability") == [12, 1]
            and identity.get("receiver_math") == {"cache": "vllm-modelopt", "expert": "w4a4-ste", "language": "combined"}
            and same_original is False, "missing or different receiver runtime identity")
    layers = 30
    total = layers * calls
    require(isinstance(audit, dict) and audit.get("mode") == "batched-exact",
            "different receiver arithmetic mode")
    counts = audit.get("layer_forwards")
    require(isinstance(counts, list) and len(counts) == layers
            and all(type(n) is int and n == calls for n in counts), "different per-layer forward counts")
    # Each nonempty GB10 expert forward reads one route table and runs two fused QDQs.
    expected = {"layers": layers, "forwards": total, "batched_forwards": total, "route_table_reads": total,
                "route_host_reads": total, "nonempty_fused_qdq_calls": 2 * total, "backward_calls": 0,
                "empty_routes": 0, "duplicate_fallbacks": 0, "weight_reloads": 0}
    for key, value in expected.items():
        require(type(audit.get(key)) is int and audit[key] == value, "different receiver arithmetic: " + key)
    for key in ("active_expert_groups", "joint_builds", "joint_cache_hits"):
        require(type(audit.get(key)) is int and audit[key] >= 0, "invalid expert group count: " + key)
    require(audit["active_expert_groups"] >= total
            and audit["joint_builds"] + audit["joint_cache_hits"] == audit["active_expert_groups"],
            "expert groups disagree with joint weight reads")


def receive(a, book, frozen):
    """Run 100 distinct cold prefills. The caller seals the returned file digests in complete.json."""
    from campaign_plan import canonical
    from pilot_worker import tensor_sha
    from twoq_native import load_frozen

    require(not a.cpu_fixture and a.device_class == "gb10" and a.panel == "all", "wrong O300 receiver profile")
    prompts, wires, adjacent = _panel(a, book, load_frozen(a, book, frozen))
    plan, reg, roots, fit, cal, _, _ = prepare(a)
    checkpoint = roots["O"]["terminal"]["checkpoint_sha256"]
    require(checkpoint == CHECKPOINT, "wrong physical O300")
    rows_path, vocab_path = a.out / "rows.jsonl", a.out / "vocab.bf16"
    rows = []
    with ExitStack() as stack:
        lines = stack.enter_context(rows_path.open("x", encoding="utf-8", newline="\n"))
        vocab = stack.enter_context(vocab_path.open("xb"))
        net, _, device, view, adapter, board, identity, same_original = stack.enter_context(
            loaded_receiver(a, plan, reg, roots, fit, cal, {}))
        require(view.network is net and not any(p.requires_grad for p in adapter.parameters()), "unfrozen or different reader")
        stack.enter_context(torch.no_grad())
        audit = stack.enter_context(forward_backend(net, False))

        def adapter_hash():
            return canonical({n: tensor_sha(v.detach().reshape(-1)) for n, v in adapter.named_parameters()})

        before = adapter_hash()
        _check_endpoint(identity, before)
        for index, cell in enumerate(_cells(a.run, adjacent)):
            prompt = prompts[cell["face"]]
            ids, boundary, _ = prompt
            wire, digest = None, None
            if cell["wire"] != "off":
                tensor, digest = wires[cell["source_event"], cell["wire"]]
                wire = tensor.to(device)
            logits, call = _capture(net, view, adapter, device, ids, boundary, wire, _physical_condition(cell["condition"]))
            raw = _bytes(logits)
            row = {**cell, **call, "index": index, "candidate_ids": LETTERS, "candidate": logits[LETTERS].float().tolist(),
                   "source_wire_sha256": digest, "logits_sha256": hashlib.sha256(raw).hexdigest()}
            _check_call(row, cell, prompt, digest)
            vocab.write(raw)
            lines.write(json.dumps(row, allow_nan=False, separators=(",", ":")) + "\n")
            rows.append(row)
        after = adapter_hash()
        require(before == after and len(rows) == CALLS, "weights changed or incomplete physical reads")
        _mirrors(rows)
    _check_runtime(identity, same_original, audit, len(rows))
    return {"receiver_calls": len(rows), "rows_sha256": sha(rows_path), "vocab_sha256": sha(vocab_path),
            "actual_updates": 0, "adapter_before": before, "adapter_after": after,
            "checkpoint_sha256": checkpoint, "actual_device": board, "arithmetic": audit,
            "runtime_identity": identity, "same_original_runtime": same_original}


def load_receiver_rows(a, book, returned, frozen_data):
    """Validate the externally sealed receive return against the signed questions and frozen slot bytes."""
    require(returned["receiver_calls"] == CALLS and returned["actual_updates"] == 0
            and returned["checkpoint_sha256"] == CHECKPOINT and returned["adapter_before"] == returned["adapter_after"]
            and re.fullmatch("[0-9a-f]{64}", returned["adapter_before"]), "different receive endpoint")
    _check_endpoint(returned.get("runtime_identity"), returned["adapter_before"])
    _check_runtime(returned.get("runtime_identity"), returned.get("same_original_runtime"),
                   returned.get("arithmetic"), CALLS)
    prompts, wires, adjacent = _panel(a, book, frozen_data)
    root = a.job / "receive"
    lines = (root / "rows.jsonl").read_bytes()
    require(hashlib.sha256(lines).hexdigest() == returned["rows_sha256"], "different returned rows")
    rows = [json.loads(line) for line in lines.splitlines()]
    require(len(rows) == CALLS, "incomplete receiver matrix")
    full_sha = hashlib.sha256()
    with (root / "vocab.bf16").open("rb") as stream:
        for index, (row, cell) in enumerate(zip(rows, _cells(a.run, adjacent), strict=True)):
            require(type(row["index"]) is int and row["index"] == index and all(row[k] == v for k, v in cell.items()),
                    "wrong call identity, source neighbor or index")
            digest = None if cell["wire"] == "off" else wires[cell["source_event"], cell["wire"]][1]
            _check_call(row, cell, prompts[cell["face"]], digest)
            raw = stream.read(2 * VOCAB)
            require(len(raw) == 2 * VOCAB and hashlib.sha256(raw).hexdigest() == row["logits_sha256"],
                    "different BF16 row")
            full_sha.update(raw)
            logits = torch.frombuffer(bytearray(raw), dtype=torch.bfloat16)
            require(torch.isfinite(logits).all().item() and row["candidate_ids"] == LETTERS
                    and len(row["candidate"]) == 2 and all(type(v) in (int, float) for v in row["candidate"])
                    and row["candidate"] == logits[LETTERS].float().tolist(), "different vocabulary or A/B readout")
        require(not stream.read(1) and full_sha.hexdigest() == returned["vocab_sha256"], "different BF16 archive")
    _mirrors(rows)
    return rows
