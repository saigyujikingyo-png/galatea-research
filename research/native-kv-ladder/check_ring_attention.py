"""Check native multi-event normalization, coordinate relocation, and independent clean replay on CPU."""

import argparse
import hashlib
import json
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import torch

from check_recall import must_reject, source_method
from galatea_duplex.contracts import EventRef, SourceRevision
from native_attention import EventKV, GLOBAL
from relocate import relocate_event
from ring_attention import (
    Layout,
    attend_layer,
    attend_queries,
    receiver_positions,
    receiver_query_positions,
)
from ring_inputs import PublicRingInputs, canonical, ref_for


def native_rotaries(image_base, upstream):
    base = "c81804498f08f072356a26b41967f211475df2694dabf5da9f488c074d1fdef5"
    apply = source_method(
        upstream / "rotary-common.py",
        "af4825138c1d8ee3823bfad04dadd91f6657818f867756c676faeb9d14d64f02",
        "ApplyRotaryEmb",
        "forward_static",
    )
    forward = source_method(
        image_base,
        base,
        "RotaryEmbedding",
        "forward_static",
        {"ApplyRotaryEmb": SimpleNamespace(forward_static=apply)},
    )
    local_freq = source_method(
        image_base, base, "RotaryEmbeddingBase", "_compute_inv_freq"
    )
    full_freq = source_method(
        upstream / "gemma4_rope.py",
        "b181e6e49d76feb3c82cf5486deb869322a35062b7e0e96d6785e64b451ffd31",
        "Gemma4RotaryEmbedding",
        "_compute_inv_freq",
    )
    cache = source_method(
        image_base, base, "RotaryEmbeddingBase", "_compute_cos_sin_cache"
    )
    config = json.loads((upstream / "public-config.json").read_bytes())["text_config"]
    assert (
        config.get("attn_logit_softcapping") is None
        and config["sliding_window"] == 1024
    )
    by_type = {}
    for full in (True, False):
        params = config["rope_parameters"][
            "full_attention" if full else "sliding_attention"
        ]
        width = config["global_head_dim" if full else "head_dim"]
        angles = int(width * params.get("partial_rotary_factor", 1.0)) // 2
        rope = SimpleNamespace(
            rotary_dim=width,
            head_size=width,
            is_neox_style=True,
            max_position_embeddings=2048,
            base=params["rope_theta"],
            rope_angles=angles,
            nope_angles=width // 2 - angles,
        )
        freq = full_freq if full else local_freq
        rope._compute_inv_freq = lambda base, fn=freq, r=rope: fn(r, base)
        rope.cos_sin_cache = cache(rope).bfloat16()
        by_type[full] = rope

    def rotate(rope, before, positions):
        return forward(
            positions,
            before,
            None,
            rope.head_size,
            rope.rotary_dim,
            rope.cos_sin_cache,
            True,
        )[0]

    return by_type, rotate


def dense(query, local, parts, window):
    # A separate dense native GQA reference: concatenate in real token order and normalize only once.
    all_kv = [local, *parts]
    positions = torch.cat([e.positions for e in all_kv])
    order = torch.argsort(positions)
    groups = query.shape[1] // local.key.shape[1]

    def heads(field):
        x = torch.cat([getattr(e, field) for e in all_kv], 0)[order]
        return x.repeat_interleave(groups, 1).transpose(0, 1).float()

    age = local.positions[:, None] - positions[order][None, :]
    mask = age >= 0
    if window is not None:
        mask &= age < window
    logits = query.transpose(0, 1).float() @ heads("key").transpose(1, 2)
    weights = logits.masked_fill(~mask.unsqueeze(0), -torch.inf).softmax(-1)
    return (weights @ heads("value")).transpose(0, 1).to(query.dtype)


def error(actual, ref):
    diff = (actual.float() - ref.float()).abs()
    return {
        "rel_l2": float(
            torch.linalg.vector_norm(diff) / torch.linalg.vector_norm(ref.float())
        ),
        "max_abs": float(diff.max()),
        "mean_abs": float(diff.mean()),
    }


def fixture(shape, label, scale=1.0):
    seed = int.from_bytes(hashlib.sha256(label.encode()).digest()[:8], "little")
    return (
        torch.randn(shape, generator=torch.Generator().manual_seed(seed)) * scale
    ).bfloat16()


def exercise(board, rotaries, rotate):
    # Select the first public input with an interior withdrawal, so surviving events really move.
    qid = next(
        q
        for q in sorted(board.questions)
        if board.records[board.runs[board.questions[q]["context"]]["revoke"]]["ordinal"]
        < 12
    )
    record = board.questions[qid]
    context = record["context"]
    display = record["displays"][0]["display"]
    event_ids = [e["id"] for e in board.events[context]]
    before = board.receiver(qid, display, state="before")[2]
    ids, _, live = board.receiver(qid, display, state="after")
    clean = board.receiver(qid, display, state="clean")[2]
    off = board.receiver(qid, display, state="after", bridge=False)[2]
    target = board.runs[context]["revoke"]
    assert (
        live == clean
        and live != before
        and len(live.events) == len(before.events) == 12
    )
    assert {s.ref for s in before.events} - {s.ref for s in live.events} == {
        ref_for(target)
    }
    assert (
        sum(
            s.target_start != t.target_start
            for s in before.events
            for t in live.events
            if s.ref == t.ref
        )
        > 0
    )

    def replay(clean_start):
        read_order = []
        for action, identity in board.actions(context, clean=clean_start):
            if action == "before_withdraw":
                assert tuple(read_order) == tuple(s.ref for s in before.events)
            elif action == "withdraw_source":
                assert isinstance(identity, SourceRevision)
                read_order = [
                    ref
                    for ref in read_order
                    if (ref.source_id, ref.epoch)
                    != (identity.source_id, identity.revision)
                ]
            else:
                assert action == "ingest"
                read_order.append(identity)
        return read_order

    assert replay(False) == replay(True) == [s.ref for s in live.events]
    titles = {
        c["context"]: c["title"].partition("·")[0]
        for c in board.protocol.rows("events")
    }
    span, other_event = next(
        (s, e["id"])
        for s in reversed(live.events)
        for c, es in board.events.items()
        if c != context and titles[c] == titles[context]
        for e in es
        if board.donor(e["id"])[2] == (s.source_start, s.source_end)
    )
    p = live.local_positions()
    assert torch.equal(receiver_positions(torch.arange(len(ids)), live), p)
    must_reject(lambda: receiver_positions(p, live))
    must_reject(
        lambda: replace(
            live, events=(replace(live.events[0], target_start=0), *live.events[1:])
        )
    )
    must_reject(lambda: Layout.ordered(len(ids), [(ref_for(target), 3, 6)] * 2))
    rows = []
    for depth in range(1, 31):
        rope = rotaries[depth in GLOBAL]
        width = rope.head_size
        h = 2 if depth in GLOBAL else 8
        window = None if depth in GLOBAL else 1024
        context_shape = (len(ids), h, width)
        preq = fixture((len(ids), 16, width), f"local-Q-{depth}", width**-0.25)
        prek = fixture(context_shape, f"local-K-{depth}", width**-0.25)
        local_v = fixture(context_shape, f"local-V-{depth}")

        def local_qkv(layout):
            actual_pos = receiver_positions(torch.arange(len(ids)), layout)
            return rotate(rope, preq, actual_pos), EventKV(
                rotate(rope, prek, actual_pos), local_v, actual_pos
            )

        def material(ref):
            _, _, (left, right) = board.donor(ref.event_id)
            pos = torch.arange(left, right)
            k = fixture(
                (right - left, h, width), f"{ref.event_id}/K/{depth}", width**-0.25
            )
            v = fixture(k.shape, f"{ref.event_id}/V/{depth}")
            return k, EventKV(rotate(rope, k, pos), v, pos)

        captures = {ref_for(eid): material(ref_for(eid)) for eid in event_ids}
        query, local = local_qkv(live)

        def use(layout, inputs, q_and_kv=None):
            q, kv = local_qkv(layout) if q_and_kv is None else q_and_kv
            return attend_layer(
                depth, q, kv, inputs, layout, rotary=rope, scale=1.0, window=window
            )

        supplied = {}
        for action, value in board.actions(context, clean=False):
            if action == "ingest":
                supplied[value] = captures[value][1]
            elif action == "before_withdraw":
                before_output = use(before, supplied)
            else:
                assert action == "withdraw_source"
                supplied = {
                    ref: kv
                    for ref, kv in supplied.items()
                    if (ref.source_id, ref.epoch) != (value.source_id, value.revision)
                }
        assert list(supplied) == [s.ref for s in live.events]
        actual = use(live, supplied, (query, local))
        # Fresh store and fresh capture from deterministic original pre-RoPE tensors per independent event.
        clean_result = use(clean, {s.ref: material(s.ref)[1] for s in clean.events})
        assert torch.equal(actual.view(torch.int16), clean_result.view(torch.int16))
        exact = []
        relocated = []
        for s in live.events:
            raw, src = captures[s.ref]
            dst = torch.arange(s.target_start, s.target_end)
            known = EventKV(rotate(rope, raw, dst), src.value, dst)
            moved = relocate_event(src, dst, rope)
            assert moved.value is src.value
            exact.append(known)
            relocated.append(moved)
        scalar = error(actual, dense(query, local, relocated, window))
        replay_delta = error(actual, dense(query, local, exact, window))
        k_delta = error(
            torch.cat([e.key for e in relocated]), torch.cat([e.key for e in exact])
        )
        assert (
            scalar["rel_l2"] < 0.0005
            and k_delta["rel_l2"] <= 1 / 256
            and replay_delta["rel_l2"] <= 1 / 64
        )
        # Three genuinely incremental synthetic decode steps and two queries in one chunk.
        # The same independent Q/K/V rows are used again for the dense full-history calculation.
        q_history = query
        k_history = local.key
        v_history = local.value
        decode_errors = []
        for step in range(1, 4):
            extended = replace(live, local_tokens=len(ids) + step)
            physical = torch.tensor([len(ids) + step - 1], dtype=torch.int64)
            at = receiver_query_positions(physical, extended)
            assert int(at.item()) == int(p[-1]) + step

            def body(count, label):
                return fixture(
                    (1, count, width),
                    f"decode/{depth}/{step}/{label}",
                    1.0 if label == "V" else width**-0.25,
                )

            q_history = torch.cat([q_history, rotate(rope, body(16, "Q"), at)])
            k_history = torch.cat([k_history, rotate(rope, body(h, "K"), at)])
            v_history = torch.cat([v_history, body(h, "V")])
            history = EventKV(k_history, v_history, extended.local_positions())
            truth = dense(q_history, history, relocated, window)
            nq = 2 if step == 3 else 1
            qp = receiver_query_positions(
                torch.arange(extended.local_tokens - nq, extended.local_tokens),
                extended,
            )
            value = attend_queries(
                depth,
                q_history[-nq:],
                history,
                supplied,
                extended,
                query_positions=qp,
                rotary=rope,
                scale=1.0,
                window=window,
            )
            delta = error(value, truth[-nq:])
            assert delta["rel_l2"] < 0.00065
            decode_errors.append(delta["rel_l2"])
            if depth == 1 and step == 3:

                def bad(qpos):
                    return attend_queries(
                        depth,
                        q_history[-len(qpos) :],
                        history,
                        supplied,
                        extended,
                        query_positions=qpos,
                        rotary=rope,
                        scale=1.0,
                        window=window,
                    )

                for wrong_pos in (
                    torch.tensor([live.prefix]),
                    at + 1,
                    at.repeat(2),
                    at.float(),
                ):
                    must_reject(lambda: bad(wrong_pos))
                must_reject(lambda: receiver_query_positions(physical + 1, extended))
                must_reject(
                    lambda: receiver_query_positions(physical.repeat(2), extended)
                )
        qo, lo = local_qkv(off)
        stock_math = use(off, {}, (qo, lo))
        off_delta = error(stock_math, dense(qo, lo, [], window))
        assert off_delta["rel_l2"] < 0.0005
        assert torch.equal(actual[: live.prefix], stock_math[: live.prefix])
        # Exactly one same-shape donor with incorrect contents, at valid coordinates.
        src = supplied[span.ref]
        wrong = dict(supplied)
        wrong[span.ref] = material(ref_for(other_event))[1]
        wrong_delta = error(use(live, wrong, (query, local)), actual)
        assert wrong_delta["rel_l2"] > 0.05
        assert not torch.equal(before_output, actual)
        before_delta = error(before_output, actual)
        if depth == 1:
            must_reject(
                lambda: use(live, dict(supplied, unregistered=src), (query, local))
            )
            must_reject(
                lambda: use(
                    live,
                    supplied,
                    (query, EventKV(local.key, local.value, torch.arange(len(ids)))),
                )
            )
            must_reject(
                lambda: use(
                    live,
                    {
                        **supplied,
                        span.ref: EventKV(src.key, src.value, src.positions + 1),
                    },
                    (query, local),
                )
            )
        rows.append(
            {
                "layer": depth,
                "stream_vs_dense": scalar,
                "direct_clean_coordinate": replay_delta,
                "k_vs_native_clean": k_delta,
                "wrong_donor": wrong_delta,
                "off_vs_dense": off_delta,
                "before_vs_after": before_delta,
                "decode_vs_dense_rel_l2": decode_errors,
                "bit_equal_live_vs_fresh": True,
            }
        )
    return {
        "qid": qid,
        "display": display,
        "q_tokens": len(ids),
        "context": context,
        "events_per_read": len(live.events),
        "logical_last": int(p[-1]),
        "same_family_wrong_donor": other_event,
        "source_withdraw_and_fresh_order_match": True,
        "layers": rows,
    }


def age_edge(rotaries):
    ref = EventRef("age", "sentinel", 1, 1)
    plan = Layout.ordered(5, [(ref, 3, 1027)])
    rows = []
    for depth in (1, 6):
        global_layer = depth in GLOBAL
        h, d = (2, 512) if global_layer else (8, 256)
        q = torch.zeros(5, 16, d, dtype=torch.bfloat16)
        pos = plan.local_positions()
        k = torch.zeros(5, h, d, dtype=torch.bfloat16)
        donor = torch.zeros(1024, h, d, dtype=torch.bfloat16)
        v = donor.clone()
        v[0, :, 0] = 1024
        v[1, :, 1] = 1024
        actual = attend_layer(
            depth,
            q,
            EventKV(k, k, pos),
            {ref: EventKV(donor, v, torch.arange(3, 1027))},
            plan,
            rotary=rotaries[global_layer],
            scale=1.0,
            window=None if global_layer else 1024,
        )
        signals = actual[3:, 0, :2].float().tolist()
        if global_layer:
            assert all(0.99 < x <= 1 for row in signals for x in row)
        else:
            assert signals == [[0.0, 1.0], [0.0, 0.0]]
        rows.append(
            {
                "layer": depth,
                "receiver_positions": pos[3:].tolist(),
                "source_positions": [3, 4],
                "values": signals,
            }
        )
    return rows


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    for name in ("image-base", "upstream", "acceptance", "tokenizer"):
        ap.add_argument("--" + name, type=Path, required=True)
    args = ap.parse_args()
    board = PublicRingInputs(args.acceptance, args.tokenizer)
    rotations, rotate = native_rotaries(args.image_base, args.upstream)
    with torch.inference_mode():
        result = {
            "scope": "CPU synthetic layer tensors, original Gemma4 position arithmetic, registered public coordinates",
            "numeric": exercise(board, rotations, rotate),
            "sliding_boundary": age_edge(rotations),
        }
    print(canonical(result).decode(), end="")
