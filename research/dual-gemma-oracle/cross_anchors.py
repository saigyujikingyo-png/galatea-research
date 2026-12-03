"""Eight public fit ordinary anchors. The caller owns the frozen O300 runtime and fit12 selection.

run_anchors writes once to a.out/anchors; sign the returned manifest_sha256 in the outer
receipt. score_anchors takes the same a.out and optionally a plan or ordered anchor IDs.
It needs only PyTorch and the Python standard library, and never loads a model.
"""
import hashlib
import json
import re
import struct
import sys
from pathlib import Path

import torch

from fixed_o300_records import REGISTRATIONS, require, sha, verified, write

TRAIN_SHA = "948668c09c4cf91d3b14fbf76ea20a81f61b1e09e4788526a61ae2833948c59f"
SOURCE_SHA = "3ea5698f14233923fa8381af639e0f1bf3ecc532d5af7768f8db306903f76e12"
RECEIVER_SHA = "e58f20ac0e5c2cc6d12c929d997082b6c57490d73bf016a944a960e7a9b91a12"
REG_SHA = "5209aad9663b4836241ea04c545260d05d203289825809cb210dfda9ae647beb"
SCHEMA = "galatea.o300.cross-anchors.v1"
SITES = [6, 12, 18, 24, 30]
VOCAB = 262144


def _ids(values, count):
    require(len(values) == len(set(values)) == count and
            all(isinstance(v, str) and v for v in values), "wrong registered ID count or duplicate")
    return list(values)


def _anchors(plan):
    batches = plan["batches"][:2]
    require(len(batches) == 2, "missing first two fit batches")
    keys = _ids([k for b in batches for k in _ids(b["anchors"], 4)], 8)
    require(set(keys) <= set(plan["splits"]["fit"]["anchors"]), "anchor outside fit")
    return keys


def _digest(raw):
    return hashlib.sha256(raw).hexdigest()


def _check_call(call, ids, boundary, condition, wire_sha):
    physical = call["physical"]
    token_sha = _digest(struct.pack(f"<{len(ids)}q", *ids))
    require(call["input_ids_sha256"] == token_sha and physical["condition"] == condition
            and physical["read_position"] == len(ids) - 1, "different actual tokens or hard read position")
    opened = condition == "unrelated"
    sites = SITES if opened else []
    require(physical["stock"] is (not opened) and physical["sites"] == sites
            and physical["caps"] == [1.] * 5 and physical["first_affected"] == (boundary if opened else None)
            and physical["wire_sha256"] == (wire_sha if opened else None)
            and [list(pair) for pair in physical["observed_maps"]] == [[s, wire_sha] for s in sites]
            and physical["external_rope_positions"] == ([max(0, boundary-1)] * 8 if opened else []),
            "incorrect open/closed physical slot delivery")


def _capture(net, view, adapter, device, ids, boundary, wire, condition):
    from campaign_model import forward
    from pilot_worker import tensor_sha

    seen = []

    def observe(_module, _args, kwargs):
        actual = kwargs["input_ids"]
        require(actual.dtype == torch.int64 and torch.equal(actual.detach().cpu(), ids)
                and kwargs.get("inputs_embeds") is None and kwargs.get("pixel_values") is None
                and kwargs.get("use_cache") is False and not kwargs["mm_token_type_ids"].any().item()
                and kwargs["attention_mask"].eq(1).all().item(), "network did not receive the bare anchor tokens")
        seen.append(tensor_sha(actual))

    with net.register_forward_pre_hook(observe, with_kwargs=True), torch.no_grad():
        logits, _, physical = forward("B", adapter, view, ids.to(device), boundary, wire, condition, observe=True)
    require(len(seen) == 1 and logits.shape == (VOCAB,) and logits.dtype == torch.bfloat16
            and torch.isfinite(logits).all().item(), "missing physical read or complete BF16 vocabulary")
    return logits.detach().cpu().contiguous(), {"input_ids_sha256": seen[0], "physical": physical}


def run_anchors(a, plan, fit, keys, net, processor, device, view, adapter):
    from campaign_cache import render
    from campaign_model import current_boundary
    from campaign_plan import REAL_SENDER, raw_index
    from pilot_inputs import ids_sha
    from pilot_worker import tensor_sha

    require(sys.byteorder == "little", "expected little-endian BF16 host")
    require(view.network is net, "input probe must be on the executing receiver")
    keys = _ids(keys, 12)
    reg = REGISTRATIONS["physical"]
    require(verified(Path(a.plan), reg["plan"]) == plan and plan["train_sha256"] == TRAIN_SHA
            and plan["sender_sha256"] == REAL_SENDER and plan["scope"] == "full_26b_research",
            "wrong public physical plan")
    design = verified(Path(a.registration), REG_SHA)
    require(design["pairs"] == keys and design["split"] == "fit" and design["plan_sha256"] == reg["plan"]
            and design["index_sha256"] == reg["index"], "different fit12 selection order or data group")
    selected = plan["splits"]["fit"]
    require(fit.pair_ids == selected["pairs"] and fit.anchor_ids == selected["anchors"]
            and set(keys) <= set(fit.pair_ids) and fit.source_sha256 == SOURCE_SHA
            and fit.receiver_sha256 == RECEIVER_SHA, "wrong fit cache or donor IDs")
    for role in ("source", "receiver"):
        meta = fit.parts[role][1]
        require(meta["split"] == "fit" and meta["role"] == role and meta["data_sha256"] == TRAIN_SHA
                and meta["plan_sha256"] == reg["plan"] and meta["sender_sha256"] == REAL_SENDER
                and meta["runtime_identity"]["backend"] == "vllm-modelopt", "different native fit data group")
    anchor_ids = _anchors(plan)
    pairs, anchors = raw_index(a.train, TRAIN_SHA)
    require(set(anchor_ids) <= anchors.keys() and set(keys) <= pairs.keys()
            and set(keys).isdisjoint(anchor_ids), "missing public anchor or fit donor")
    root = Path(a.out) / "anchors"
    root.mkdir(exist_ok=False)
    records = []
    for i, (aid, key) in enumerate(zip(anchor_ids, keys[:8], strict=True)):
        q, d = fit.anchor(aid), fit.pair(key)
        ids, trace = q["ids"], q["anchor_trace"]
        prompt = render(processor.tokenizer, "anchor", anchors[aid]["prompt"], aid)
        tokens = prompt.lexical
        boundary = current_boundary(processor.tokenizer, prompt.rendered, tokens)
        require(q["anchor"] == aid == trace["key"] and trace["kind"] == "anchor" and trace["event"] is None
                and ids.dtype == torch.long and ids.tolist() == [tokens] and q["boundary"] == boundary
                and trace["last_position"] == len(tokens)-1 and ids_sha(tokens) == trace["expanded_ids_sha256"]
                == trace["lexical_sha256"], "anchor differs from signed prompt or native read position")
        member = pairs[key]["members"][0]
        event = member["event"]
        source = d["source_trace"][0]
        wire = d["wires"][0:1].to(device)
        wire_sha = tensor_sha(wire)
        require(d["pair"] == key == source["pair"] and event == d["events"][0] == source["key"] == source["event"]
                and source["kind"] == "right" and source["uid"] and source["png_sha256"] == member["png_sha256"]
                and source["rgb_sha256"] == member["pixel_sha256"] and wire_sha == source["sender_wire_sha256"]
                and wire.dtype == torch.bfloat16 and wire.shape == (1, 8, 2816), "wrong original member-0 wire")
        record = {"anchor": aid, "anchor_uid": trace["uid"], "ids": tokens, "boundary": boundary,
                  "lexical_sha256": trace["lexical_sha256"], "donor_pair": key, "member": 0,
                  "prompt_sha256": _digest(anchors[aid]["prompt"].encode()),
                  "event": event, "source_uid": source["uid"], "layer_sha256": source["hidden_sha256"],
                  "source_pair_sha256": fit.parts["source"][1]["items"][key]["sha256"],
                  "anchor_file_sha256": fit.parts["receiver"][1]["items"][aid]["sha256"],
                  "wire_sha256": wire_sha, "calls": {}}
        for condition in ("off", "unrelated"):
            row, call = _capture(net, view, adapter, device, ids, boundary,
                                 None if condition == "off" else wire, condition)
            _check_call(call, tokens, boundary, condition, wire_sha)
            raw = row.view(torch.uint8).numpy().tobytes()
            with (root / f"{i}-{condition}.bf16").open("xb") as stream:
                stream.write(raw)
            record["calls"][condition] = dict(call, logits_sha256=_digest(raw))
        records.append(record)
    manifest = {"format": SCHEMA, "group": "fit", "train_sha256": TRAIN_SHA, "source_sha256": SOURCE_SHA,
                "receiver_sha256": RECEIVER_SHA, "plan_sha256": reg["plan"], "anchor_ids": anchor_ids,
                "registration_sha256": REG_SHA, "fit12": keys, "rows": records}
    for field in ("event", "source_uid", "anchor_uid"):
        _ids([row[field] for row in records], len(anchor_ids))
    manifest_path = root / "manifest.json"
    write(manifest_path, manifest)
    return {"manifest": "anchors/manifest.json", "manifest_sha256": sha(manifest_path),
            "anchors": len(records), "actual_forwards": sum(len(row["calls"]) for row in records)}


def score_anchors(out, plan_or_registered_ids_optional=None, registered_anchors=None, *,
                  manifest_sha256=None, source_references=None):
    """Recompute drift; source_references binds open reads to checked fit-wires.pt members in physical order."""
    expected = plan_or_registered_ids_optional
    if registered_anchors is not None:
        parent = expected
        require(isinstance(parent, dict) and parent["manifest"] == "anchors/manifest.json"
                and parent["anchors"] == 8 and parent["actual_forwards"] == 16,
                "incomplete receiver anchor return")
        require(isinstance(parent["manifest_sha256"], str) and
                (manifest_sha256 is None or manifest_sha256 == parent["manifest_sha256"]),
                "conflicting external anchor digest")
        manifest_sha256 = parent["manifest_sha256"]
        expected = registered_anchors
    require(sys.byteorder == "little", "expected little-endian BF16 host")
    root = Path(out) / "anchors"
    data = (root / "manifest.json").read_bytes()
    digest = _digest(data)
    require(manifest_sha256 is None or digest == manifest_sha256, "wrong external anchor manifest SHA")
    doc = json.loads(data)
    require(doc["format"] == SCHEMA and doc["group"] == "fit" and doc["train_sha256"] == TRAIN_SHA
            and doc["plan_sha256"] == REGISTRATIONS["physical"]["plan"] and doc["source_sha256"] == SOURCE_SHA
            and doc["receiver_sha256"] == RECEIVER_SHA and doc["registration_sha256"] == REG_SHA, "wrong public anchor registration")
    ids, keys = _ids(doc["anchor_ids"], 8), _ids(doc["fit12"], 12)
    if isinstance(expected, dict) and expected.get("format") == "galatea.o300.teacher-cross.input.v1":
        require(expected["split"] == "fit" and expected["fit12_sha256"] == REG_SHA
                and [p["pair"] for p in expected["pairs"]] == keys, "different issued fit12")
        expected = expected["anchors"]
    if isinstance(expected, dict):
        require(set(keys) <= set(expected["splits"]["fit"]["pairs"]), "foreign donor")
        expected = _anchors(expected)
    if expected is not None:
        expected = list(expected)
        if expected and isinstance(expected[0], dict):
            actual = [{"anchor": r["anchor"], "foreign_pair": r["donor_pair"], "member": r["member"],
                       "foreign_event": r["event"], "prompt_sha256": r["prompt_sha256"]} for r in doc["rows"]]
            require(actual == expected, "different issued anchor input or event")
        else:
            require(ids == expected, "different expected anchor IDs or order")
    require([r["anchor"] for r in doc["rows"]] == ids and set(ids).isdisjoint(keys), "wrong anchor rows")
    for field in ("event", "source_uid", "anchor_uid"):
        _ids([r[field] for r in doc["rows"]], 8)
    scores = []
    for i, r in enumerate(doc["rows"]):
        tokens, boundary = r["ids"], r["boundary"]
        require(tokens and 0 <= boundary < len(tokens) and all(type(t) is int and 0 <= t < VOCAB for t in tokens)
                and _digest(struct.pack(f"<{len(tokens)}I", *tokens)) == r["lexical_sha256"]
                and r["donor_pair"] == keys[i] and type(r["member"]) is int and r["member"] == 0
                and set(r["layer_sha256"]) == {"24", "30"}
                and set(r["calls"]) == {"off", "unrelated"}, "wrong anchor input, donor, or call pair")
        if source_references is not None:
            require(isinstance(source_references, dict), "expected fit sender references by pair")
            members = source_references.get(r["donor_pair"])
            require(isinstance(members, (list, tuple)) and members and isinstance(members[0], dict),
                    "missing fit sender member-0 reference for " + r["donor_pair"])
            source = members[0]
            require((source.get("event"), source.get("uid"), source.get("wire_sha256")) ==
                    (r["event"], r["source_uid"], r["wire_sha256"]),
                    "anchor differs from fit sender member-0 reference for " + r["donor_pair"])
        hashes = [r["prompt_sha256"], r["wire_sha256"], r["source_pair_sha256"], r["anchor_file_sha256"], *r["layer_sha256"].values()]
        require(all(re.fullmatch("[0-9a-f]{64}", h) for h in hashes), "missing signed source commitments")
        rows = []
        for condition in ("off", "unrelated"):
            call = r["calls"][condition]
            _check_call(call, tokens, boundary, condition, r["wire_sha256"])
            raw = (root / f"{i}-{condition}.bf16").read_bytes()
            require(len(raw) == VOCAB*2 and _digest(raw) == call["logits_sha256"], "wrong full BF16 row")
            values = torch.frombuffer(bytearray(raw), dtype=torch.bfloat16).double()
            require(torch.isfinite(values).all().item(), "nonfinite BF16 row")
            rows.append(values.log_softmax(-1))
        off, opened = rows
        p, q = off.exp(), opened.exp()
        kl = (p * (off-opened)).sum().item()
        require(kl >= -1e-12, "invalid anchor KL")
        scores.append({"anchor": ids[i], "kl_off_to_open": max(0., kl), "tv": (p-q).abs().sum().item()/2,
                       "argmax_off": int(off.argmax()), "argmax_open": int(opened.argmax())})
    return {"manifest": "anchors/manifest.json", "manifest_sha256": digest, "anchors": len(scores),
            "actual_forwards": 2 * len(scores), "rows": scores,
            "mean_kl_off_to_open": sum(r["kl_off_to_open"] for r in scores)/len(scores),
            "mean_tv": sum(r["tv"] for r in scores)/len(scores),
            "argmax_same": sum(r["argmax_off"] == r["argmax_open"] for r in scores)}
