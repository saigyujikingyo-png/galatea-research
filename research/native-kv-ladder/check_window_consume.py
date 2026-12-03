"""Read native short-window slices at A's actual coordinates after a public source withdrawal."""
import argparse
import math
from collections import Counter
from pathlib import Path

import torch

from check_recall import must_reject
from check_ring_attention import native_rotaries
from check_window_inputs import TinyCausalEncoder, independent_windows
from event_index import EventCacheKey, journal_root_digest
from native_attention import EventKV, GLOBAL
from ring_attention import attend_queries
from ring_inputs import PublicRingInputs, canonical, ref_for
from window_inputs import CaptureWindow, Member, PublicWindowInputs


def heads(features, count, width):
    gains = torch.linspace(0.75, 1.25, count).view(1, count, 1)
    return (features.float().unsqueeze(1).repeat(1, 1, width // 8) * gains).bfloat16()


def native_rows(features, depth, positions, rope, rotate, *, heads_count=None):
    count = (2 if depth in GLOBAL else 8) if heads_count is None else heads_count
    width = rope.head_size
    level = 0 if depth == 1 else 2
    key = heads(features[level] / math.sqrt(width), count, width)
    value = heads(features[level + 1], count, width)
    return EventKV(rotate(rope, key, positions), value, positions)


def fresh_context(board, context, layout, encoder):
    allowed = {r.event_id for action, r in board.actions(context, clean=True) if action == "ingest"}
    groups = independent_windows(board, context, layout, allowed)
    cold = []
    for slot, (ids, members) in groups.items():
        window = CaptureWindow(slot, ids, tuple(Member(ref_for(eid), lo, hi) for eid, lo, hi in members))
        cold.append((window, encoder(ids)))
    return cold


def selected_context(protocol, context, encoder, control):
    """Keep only matching encodings between before, withdrawal, and later notice."""
    live = {}
    old_values = {}
    for state in ("before", "withdrawn_before_notice", "after"):
        previous, live = live, {}
        for window in protocol.captures(context, state):
            binding = window.binding(**control)
            if window.slot in previous and previous[window.slot][0] == binding:
                features = previous[window.slot][2]
            else:
                features = encoder(window.ids)
            live[window.slot] = (binding, window, features)
            if state == "before":
                old_values.update({ref: features[:, lo:hi] for ref, lo, hi in window.members})
    return live, old_values


def dense_last(query, local, events, query_pos, window):
    """A separate one-row joint attention in physical token order."""
    sources = [local, *events]
    pos = torch.cat([part.positions for part in sources])
    order = pos.argsort()
    assert torch.equal(pos[order], torch.arange(len(pos)))
    visible = query_pos - pos[order] >= 0
    if window is not None:
        visible &= query_pos - pos[order] < window
    repeat = query.shape[1] // local.key.shape[1]

    def original(name):
        entries = torch.cat([getattr(part, name) for part in sources])
        return entries[order][visible].repeat_interleave(repeat, 1).float()

    scores = torch.einsum("hd,nhd->hn", query[0].float(), original("key"))
    return torch.einsum("hn,nhd->hd", scores.softmax(-1), original("value")).unsqueeze(0).bfloat16()


def read_depth(depth, cold, live, old_values, layout, receiver, ropes, rotate, control):
    rope = ropes[depth in GLOBAL]
    window = None if depth in GLOBAL else 1024
    fresh, rebuilt, stale, target_rows = {}, {}, {}, []
    spans = {s.ref: s for s in layout.events}
    for group, features in cold:
        for ref, lo, hi in group.members:
            part = features[:, lo:hi]
            fresh[ref] = native_rows(part, depth, torch.arange(lo, hi), rope, rotate)
            span = spans[ref]
            target = torch.arange(span.target_start, span.target_end)
            target_rows.append(native_rows(part, depth, target, rope, rotate))
    for binding, group, features in live.values():
        lo, hi = group.members[0].start, group.members[-1].end
        whole = native_rows(features[:, lo:hi], depth, torch.arange(lo, hi), rope, rotate)
        parts = group.split_layer(depth, whole, observed_binding=binding, **control)
        for ref, entry in parts.items():
            assert all(torch.equal(getattr(entry, name).view(torch.int16),
                                   getattr(fresh[ref], name).view(torch.int16)) for name in ("key", "value"))
            assert torch.equal(entry.positions, fresh[ref].positions)
            for child, parent in ((entry.key, whole.key), (entry.value, whole.value),
                                  (entry.positions, whole.positions)):
                assert child.untyped_storage().nbytes() == child.numel() * child.element_size()
                assert child.untyped_storage().data_ptr() != parent.untyped_storage().data_ptr()
            rebuilt[ref] = entry
            # Keep new K and coordinates. Isolate only the measurable preceding-event effect in old V.
            if ref in old_values:
                level = 1 if depth == 1 else 3
                old = heads(old_values[ref][level], entry.value.shape[1], entry.value.shape[2])
                stale[ref] = EventKV(entry.key, old, entry.positions)
            else:
                stale[ref] = entry

    pos = layout.local_positions()
    local = native_rows(receiver, depth, pos, rope, rotate)
    query = native_rows(receiver[:, -1:], depth, pos[-1:], rope, rotate, heads_count=16).key

    def read(captured):
        return attend_queries(depth, query, local, captured, layout, query_positions=pos[-1:],
                              rotary=rope, scale=1.0, window=window)

    actual = read(rebuilt)
    clean = read(fresh)
    assert torch.equal(actual.view(torch.int16), clean.view(torch.int16))
    wrong = read(stale)
    dense = dense_last(query, local, target_rows, int(pos[-1]), window)
    abs_delta = (actual.float() - dense.float()).abs()
    relative = float(torch.linalg.vector_norm(abs_delta) / torch.linalg.vector_norm(dense.float()))
    # Same native-source versus direct target-rotation tolerance as check_ring_attention.
    assert relative <= 1 / 64
    return {
        "elements": actual.numel(),
        "stale_v_changes_output": int((wrong.view(torch.int16) != clean.view(torch.int16)).sum()),
        "stale_v_max_abs": float((wrong.float() - clean.float()).abs().max()),
        "joint_dense_max_abs": float(abs_delta.max()),
        "joint_dense_rel_l2": relative,
    }


def check_controls(protocol, context, encoder, roots, ropes, rotate):
    old = protocol.captures(context, "before")
    target = protocol.board.runs[context]["revoke"]
    old_group, = [g for g in old if target in [m.ref.event_id for m in g.members]]
    new_group, = [g for g in protocol.captures(context, "withdrawn_before_notice") if g.slot == old_group.slot]
    assert len(old_group.members) == 2 and len(new_group.members) == 1
    before, child = [m.ref for m in old_group.members]
    assert old_group.parents_for(before) == () and old_group.parents_for(child) == (before,)
    assert new_group.parents_for(child) == ()
    lo, hi = new_group.members[0][1:]
    part = encoder(new_group.ids)[:, lo:hi]
    good = native_rows(part, 2, torch.arange(lo, hi), ropes[False], rotate)
    binding = new_group.binding(**roots)

    def split(layer, item, observed):
        return new_group.split_layer(layer, item, observed_binding=observed, **roots)

    must_reject(lambda: split(2, good, old_group.binding(**roots)))
    must_reject(lambda: split(2, EventKV(good.key, good.value, good.positions + 1), binding))
    must_reject(lambda: split(2, EventKV(good.key.float(), good.value.float(), good.positions), binding))
    must_reject(lambda: split(6, good, binding))
    assert list(split(2, good, binding)) == [child]


def run(board, ropes, rotate):
    encoder = TinyCausalEncoder()
    protocol = PublicWindowInputs(board, events_per_window=2, offset=1)
    n = Counter()
    sample_by_exposure = {}
    rows = []
    for context in sorted(board.events):
        target = board.runs[context]["revoke"]
        exposed = board.records[target]["ordinal"] == 10
        full = exposed not in sample_by_exposure
        if full:
            sample_by_exposure[exposed] = context
        query = min((r for r in board.questions.values() if r["context"] == context), key=lambda r: r["qid"])
        show = query["displays"][0]["display"]
        ids, _, layout, _ = protocol.receiver(query["qid"], show, state="after")
        receiver = encoder(ids)
        journal = journal_root_digest(context, "public-short-window-fixture")
        keys = {ref_for(e["id"]): EventCacheKey(journal, e["id"], 1, 3*e["ordinal"] + 1, encoder.active)
                for e in board.events[context]}
        control = dict(original_keys=keys, journal_root=journal, weight_digest=encoder.active)
        live, old = selected_context(protocol, context, encoder, control)
        cold = fresh_context(board, context, protocol, encoder)
        if exposed and full:
            check_controls(protocol, context, encoder, control, ropes, rotate)
        depths = range(1, 31) if full else (2, 6)
        outcomes = {}
        for depth in depths:
            d = read_depth(depth, cold, live, old, layout, receiver, ropes, rotate, control)
            outcomes[depth] = d
            if not exposed or depth == 1:
                assert d["stale_v_changes_output"] == 0
            n["clean_output_elements"] += d["elements"]
            n["layer_reads"] += 1
        if outcomes[2]["stale_v_changes_output"]:
            n["sliding_stale_v_contexts"] += 1
        if outcomes[6]["stale_v_changes_output"]:
            n["global_stale_v_contexts"] += 1
        rows.append(dict(context=context, qid=query["qid"], display=show,
                         exposed_survivor=exposed, outputs=outcomes))
    assert len(rows) == 60 and sum(r["exposed_survivor"] for r in rows) == 23
    assert n["sliding_stale_v_contexts"] > 0 and n["global_stale_v_contexts"] > 0
    assert not torch.cuda.is_initialized()
    return dict(scope="Public text, CPU two-layer fixture lifted into native geometry; one actual final A Q row per context",
                full_depth_contexts=sorted(sample_by_exposure.values()), counts=dict(n), rows=rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    for key in ("acceptance", "tokenizer", "image-base", "upstream", "out"):
        parser.add_argument("--" + key, type=Path, required=True)
    args = parser.parse_args()
    torch.set_num_threads(1)
    board = PublicRingInputs(args.acceptance, args.tokenizer)
    with torch.inference_mode():
        report = run(board, *native_rotaries(args.image_base, args.upstream))
    with args.out.open("xb") as f:
        f.write(canonical(report))
    print(report["counts"])
