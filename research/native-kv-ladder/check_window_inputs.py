"""Check public short-window inputs and source withdrawal against fresh CPU encodings."""
import argparse
from collections import Counter
from dataclasses import replace
import hashlib
import json
from pathlib import Path

import torch

from event_index import EventCacheKey, effective_weight_digest, journal_root_digest
from ring_inputs import PREFIX, REGISTRATION, PublicRingInputs, canonical, digest, ref_for
from window_inputs import PublicWindowInputs


def tensor_bytes(tensor):
    return tensor.contiguous().view(torch.uint8).numpy().tobytes()


class TinyCausalEncoder:
    """Second-layer K/V see earlier tokens through attention. No position term or trained weights."""
    def __init__(self):
        gen = torch.Generator(device="cpu").manual_seed(3160)
        self.weights = torch.randint(-6, 7, (6, 8, 8), generator=gen).float() / 16
        self.active = effective_weight_digest(hashlib.sha256(tensor_bytes(self.weights)).hexdigest())

    def __call__(self, ids):
        shifts = torch.arange(8)
        x = (((torch.tensor(ids)[:, None] >> shifts) & 7).float() - 3.5) / 4
        q, k, v = (x @ w for w in self.weights[:3])
        logits = q @ k.T / (8 ** 0.5)
        mask = torch.ones_like(logits, dtype=torch.bool).triu(1)
        second = x + ((logits.masked_fill(mask, -torch.inf).softmax(-1) @ v) @ self.weights[3])
        return torch.stack((k, v, second @ self.weights[4], second @ self.weights[5])).bfloat16()


def independent_windows(board, context, protocol, allowed):
    records = board.events[context]
    # Partition the complete original list before removing unavailable entries.
    cut = protocol.width - protocol.offset
    slices = [records[:cut]]
    slices.extend(records[i:i + protocol.width] for i in range(cut, len(records), protocol.width))
    result = {}
    for slot, group in enumerate(slices):
        group = [e for e in group if e["id"] in allowed]
        if not group:
            continue
        ids = board.render(board.protocol.event_text(group), False)
        edges = [len(PREFIX)]
        for i in range(len(group)):
            prefix = board.render(board.protocol.event_text(group[:i + 1]), False)
            edges.append(len(prefix) - 2)
        result[slot] = (ids, [(e["id"], edges[i], edges[i + 1]) for i, e in enumerate(group)])
    return result


def check_windows(windows, reference):
    assert len(windows) == len(reference)
    for w in windows:
        ids, spans = reference[w.slot]
        assert w.ids == ids
        assert [(ref.event_id, start, end) for ref, start, end in w.members] == spans


def check_context(board, context, width, offset, encoder, counts):
    protocol = PublicWindowInputs(board, events_per_window=width, offset=offset)
    target = board.runs[context]["revoke"]
    original = board.events[context]
    journal = journal_root_digest(context, "public-short-window-fixture")
    # Sparse synthetic committed sequences; original public ordinals only define grouping.
    keys = {ref_for(e["id"]): EventCacheKey(journal, e["id"], 1, 3 * e["ordinal"] + 1, encoder.active)
            for e in original}
    def bind(window):
        return window.binding(keys, journal_root=journal, weight_digest=encoder.active)

    dirty = {}
    snapshots = {}
    for state in ("before", "withdrawn_before_notice", "after"):
        plan = protocol.captures(context, state)
        if state == "before":
            allowed = set(board.history(context, "before"))
        elif state == "withdrawn_before_notice":
            allowed = set(board.history(context, "before")) - {target}
        else:
            allowed = {ref.event_id for action, ref in board.actions(context, clean=True) if action == "ingest"}
        reference = independent_windows(board, context, protocol, allowed)
        check_windows(plan, reference)
        previous = dirty
        dirty = {}
        saved = {}
        for window in plan:
            recipe = bind(window)
            if window.slot in previous and previous[window.slot][0] == recipe:
                tensor = previous[window.slot][1]
            else:
                tensor = encoder(window.ids)
            dirty[window.slot] = (recipe, tensor)
            for ref, start, end in window.members:
                saved[ref.event_id] = tensor[:, start:end]
            if state == "after":
                clean_input, _ = reference[window.slot]
                clean = encoder(clean_input)
                assert torch.equal(tensor, clean)
                counts["clean_kv_elements"] += clean.numel()
        if state != "before":
            retired = {slot for slot, (recipe, _) in previous.items()
                       if slot not in dirty or recipe != dirty[slot][0]}
            built = {slot for slot, (recipe, _) in dirty.items()
                     if slot not in previous or recipe != previous[slot][0]}
            if state == "withdrawn_before_notice":
                ordinal = board.records[target]["ordinal"]
                assert retired == {(ordinal - 1 + offset) // width}
                counts["retired_on_withdrawal"] += len(retired)
                counts["reencoded_on_withdrawal"] += len(built)
            else:
                counts["built_for_notice"] += len(built)
        snapshots[state] = saved
    assert target not in snapshots["withdrawn_before_notice"] and target not in snapshots["after"]
    before = snapshots["before"]
    remaining = snapshots["withdrawn_before_notice"]
    # The negative intentionally keeps the old encoded values of surviving events.
    # The first layer must still agree; only a later event in the same window can be affected.
    changed = set()
    differences = 0
    for eid, fresh in remaining.items():
        assert torch.equal(before[eid][:2], fresh[:2])
        different = int((before[eid][2:] != fresh[2:]).sum())
        if different:
            changed.add(eid)
            differences += different
    original_window, = [w for w in protocol.captures(context, "before")
                        if target in [m.ref.event_id for m in w.members]]
    ids_in_window = [m.ref.event_id for m in original_window.members]
    successors = set(ids_in_window[ids_in_window.index(target) + 1:])
    assert changed == successors
    counts["contexts"] += 1
    counts["with_exposed_survivor"] += bool(successors)
    counts["stale_second_layer_unequal"] += differences

    # Run the public receiver entry for every registered display and both original snapshots.
    workload = [(r["qid"], d["display"]) for r in board.questions.values() if r["context"] == context
                for d in r["displays"]]
    workload.extend((r["pid"], None) for r in board.probes.values() if r["context"] == context)
    for ident, display in workload:
        for state in ("before", "after"):
            ids, focus, layout, captures = protocol.receiver(ident, display, state=state)
            a, pure, baseline = board.receiver(ident, display, state=state)
            assert ids == a and focus == pure and torch.equal(layout.local_positions(), baseline.local_positions())
            rebuilt = list(ids[:layout.prefix])
            for w in captures:
                for _, start, end in w.members:
                    rebuilt.extend(w.ids[start:end])
            rebuilt.extend(ids[layout.prefix:])
            assert tuple(rebuilt) == board.teacher(ident, display, state=state)
            counts["question_state_displays"] += 1


def run(board):
    torch.set_num_threads(1)
    encoder = TinyCausalEncoder()
    protocols = {}
    for width, offset in ((1, 0), (2, 0), (2, 1)):
        counts = Counter()
        for context in sorted(board.events):
            check_context(board, context, width, offset, encoder, counts)
        assert counts["contexts"] == 60 and counts["question_state_displays"] == 1440
        protocols[f"width-{width}-offset-{offset}"] = dict(counts)

    context = next(iter(board.events))
    pair, *_ = PublicWindowInputs(board, events_per_window=2).captures(context, "before")
    journal = journal_root_digest(context, "public-short-window-fixture")
    keys = {m.ref: EventCacheKey(journal, m.ref.event_id, 1, i + 1, encoder.active)
            for i, m in enumerate(pair.members)}
    old = pair.binding(keys, journal_root=journal, weight_digest=encoder.active)
    other = effective_weight_digest(digest(b"different synthetic checkpoint"))
    try:
        pair.binding(keys, journal_root=journal, weight_digest=other)
    except ValueError:
        pass
    else:
        raise AssertionError("accepted old window under different active weights")
    rotated = {ref: replace(key, weight_digest=other) for ref, key in keys.items()}
    assert pair.binding(rotated, journal_root=journal, weight_digest=other) != old
    assert not torch.cuda.is_initialized()
    return dict(scope="CPU; public device input and synthetic two-layer causal self-attention",
                public_registration=REGISTRATION, real_model_calls=0, weight_updates=0,
                cpu_weight_digest=encoder.active, stale_weights_rejected=True, protocols=protocols)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    for field in ("acceptance", "tokenizer", "out"):
        parser.add_argument("--" + field, type=Path, required=True)
    args = parser.parse_args()
    with torch.inference_mode():
        report = run(PublicRingInputs(args.acceptance, args.tokenizer))
    with args.out.open("xb") as f:
        f.write(canonical(report))
    print(json.dumps(report, ensure_ascii=False, indent=2))
