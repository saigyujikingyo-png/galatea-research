"""Time/lexical retrieval and weight changes through the original per-event select and mount API."""

from collections import Counter
from dataclasses import replace
import hashlib
import json
from pathlib import Path
import sys

import torch

from event_index import Event, EventCacheKey, EventIndex, SourceRevision
from event_index import (
    adapter_config_digest,
    effective_weight_digest,
    journal_root_digest,
    loaded_weight_digest,
)


def sha(b):
    return hashlib.sha256(b).hexdigest()


ORIGIN = SourceRevision("public-synthetic", 1)
JOURNAL = journal_root_digest("public-journal", "public-body")
BASE_CLOCK = 1796170000000
DAY = 86_400_000
HOUR = 3_600_000


def entry(name, seq, weights, t, *, cue=(), lexical=(), data=b"synthetic"):
    return Event(
        name,
        1,
        frozenset({ORIGIN}),
        frozenset(cue),
        sha(data),
        9000,
        journal_root=JOURNAL,
        journal_seq=seq,
        weight_digest=weights,
        occurred_at_ms=t,
        lexical_terms=frozenset(lexical),
    )


def bank(active):
    return EventIndex(
        "public-run",
        {ORIGIN}.__contains__,
        lambda: 100,
        active_weights=active,
        journal_root=JOURNAL,
    )


def rejected(f):
    try:
        f()
    except ValueError:
        return
    raise AssertionError("unexpectedly accepted")


def timeline():
    weights = effective_weight_digest("1" * 64)
    registry = bank(lambda: weights)
    attempts = []
    ordinal = 0

    def ask(kind, cues, expected_name, **terms):
        nonlocal ordinal
        ordinal += 1
        s = registry.select(
            f"public-{ordinal}",
            cues,
            {ORIGIN},
            800,
            receiver_weight_digest=terms.pop("weights", weights),
            **terms,
        )
        assert (s.name if s else None) == expected_name, (kind, expected_name, s)
        if s:
            registry.close(s)
        attempts.append({"case": kind, "selected": expected_name, "group": i})

    for i in range(12):
        day = BASE_CLOCK + i * DAY
        am = (day, day + 12 * HOUR)
        pm = (am[1], day + DAY)
        common = f"cup-{i:02d}"
        person = f"person-{i:02d}"
        number = f"{1000 + i}"
        morning = entry(
            f"morning-{i}",
            2 * i + 1,
            weights,
            am[0] + 8 * HOUR,
            cue=(common, f"unique-{i}"),
            lexical=(person, number),
        )
        afternoon = entry(
            f"afternoon-{i}",
            2 * i + 2,
            weights,
            pm[0] + 3 * HOUR,
            cue=(common,),
            lexical=(person, number),
        )
        # The stable journal sequence comes from the original even when acquisition is out of order.
        for event in (afternoon, morning):
            registry.register(event)
        ask("distinct", [f"unique-{i}"], morning.name)
        ask(
            "morning",
            [common],
            morning.name,
            lexical_terms=[person, number],
            occurred_range_ms=am,
        )
        ask(
            "afternoon",
            [],
            afternoon.name,
            lexical_terms=[person, number],
            occurred_range_ms=pm,
        )
        ask("ambiguous", [], None, lexical_terms=[person, number])
        ask(
            "wrong_weights",
            [common],
            None,
            weights="f" * 64,
            expected=(morning.name, 1),
        )
        registry.retract_event(morning.name, 1)
        ask("withdrawn_morning", [common], None, occurred_range_ms=am)
    assert len(attempts) == 72
    other = entry("undated", 26, weights, None, lexical=("欧阳岚", "０７"))
    registry.register(other)
    assert (
        registry.select(
            "undated-time",
            [],
            {ORIGIN},
            800,
            lexical_terms=("欧阳岚", "07"),
            receiver_weight_digest=weights,
            occurred_range_ms=(0, 2**53 - 1),
        )
        is None
    )
    assert (
        registry.select(
            "name-and-number",
            [],
            {ORIGIN},
            800,
            receiver_weight_digest=weights,
            lexical_terms=("欧阳岚", "07"),
        ).name
        == "undated"
    )
    assert registry.select(
        "id-alone",
        [],
        {ORIGIN},
        800,
        receiver_weight_digest=weights,
        expected=(other.name, None),
    ).cache_key == EventCacheKey(JOURNAL, "undated", 1, 26, weights)
    assert (
        registry.select(
            "number-identity",
            [],
            {ORIGIN},
            800,
            receiver_weight_digest=weights,
            lexical_terms=("7",),
        )
        is None
    )
    assert (
        registry.select(
            "bad-time-zone",
            [],
            {ORIGIN},
            800,
            receiver_weight_digest=weights,
            occurred_range_ms=(BASE_CLOCK + 12 * DAY, BASE_CLOCK + 13 * DAY),
        )
        is None
    )
    rejected(lambda: registry.register(replace(other, name="other", journal_seq=26)))
    rejected(
        lambda: registry.register(
            replace(other, name="foreign", journal_root="c" * 64, journal_seq=27)
        )
    )
    rejected(lambda: registry.register(replace(other, name="zero", journal_seq=0)))
    return {
        "protocol": "12 independent artificial situations, 6 decisions each",
        "count": len(attempts),
        "correct": dict(Counter(row["case"] for row in attempts)),
        "wrong_substitutions": 0,
        "separate_cases": [
            "unknown_occurrence",
            "lexical_person_and_exact_number",
            "id_only",
            "no_partial_digit",
            "wrong_day",
            "sequence_alias",
            "foreign_journal",
            "zero_sequence",
        ],
    }


def model_transition():
    # Real CPU arithmetic, tiny synthetic checkpoint. Modifying only O leaves first-layer K/V
    # unchanged but changes the next layer's K/V. A clean encoder starts from original bytes.
    gen = torch.Generator().manual_seed(31)
    weights = torch.randint(-3, 4, (3, 4, 8, 8), generator=gen).float() / 8
    delta = torch.randint(-3, 4, (8, 8), generator=gen).float() / 8
    checkpoint = sha(weights.numpy().tobytes())
    cfg = adapter_config_digest(sha(b"fixture-config"), 0.5, ["layers.0.o_proj"])
    old = effective_weight_digest(checkpoint)
    new = effective_weight_digest(checkpoint, [(sha(delta.numpy().tobytes()), cfg)])
    assert old != new and new != effective_weight_digest(
        checkpoint,
        [
            (
                sha(delta.numpy().tobytes()),
                adapter_config_digest(sha(b"fixture-config"), 1.0, ["layers.0.o_proj"]),
            )
        ],
    )

    def encode(raw, o_delta):
        x = torch.tensor(
            [[((v >> j) & 1) / 2 for j in range(8)] for v in raw], dtype=torch.float
        )
        blocks = []
        mask = torch.triu(torch.ones(len(x), len(x), dtype=torch.bool), diagonal=1)
        for depth, (wq, wk, wv, wo) in enumerate(weights):
            q, k, v = x @ wq, x @ wk, x @ wv
            blocks.append(
                torch.stack((k, v)).bfloat16().view(torch.int16).numpy().tobytes()
            )
            attn = (q @ k.T * 8**-0.5).masked_fill(mask, -torch.inf).softmax(-1)
            x = x + (attn @ v) @ (
                wo + 0.5 * o_delta if depth == 0 and o_delta is not None else wo
            )
        return blocks

    original = b"Public synthetic note 084"
    before = encode(original, None)
    upgraded = encode(original, delta)
    assert before[0] == upgraded[0] and before[1] != upgraded[1]
    seen = [old]
    idx = bank(lambda: seen[0])
    record = entry(
        "registered", 13, old, BASE_CLOCK, cue=("fact",), data=b"".join(before)
    )
    idx.register(record)
    sibling = replace(
        record, name="sibling", journal_seq=14, cues=frozenset({"sibling"})
    )
    idx.register(sibling)

    def ask(target, reg, name, weight):
        return reg.select(name, [target], {ORIGIN}, 500, receiver_weight_digest=weight)

    assert ask("fact", idx, "different-checkpoint", new) is None
    first = ask("fact", idx, "original", old)
    other = ask("sibling", idx, "other", old)
    assert first.cache_key == EventCacheKey(JOURNAL, record.name, 1, 13, old)
    rejected(
        lambda: idx.mount(
            first,
            record.digest,
            lambda: lambda: None,
            verified_cache_key=replace(first.cache_key, journal_seq=14),
        )
    )
    mounted = set()

    def install(key):
        mounted.add(key)
        return lambda: mounted.remove(key)

    for s in (first, other):
        idx.mount(
            s,
            record.digest,
            lambda s=s: install(s.name),
            verified_cache_key=s.cache_key,
        )
    assert len(mounted) == 2
    seen[0] = new
    rejected(lambda: idx.consume(first, lambda: None))
    assert not mounted
    assert ask("fact", idx, "rolled-over", old) is None
    seen[0] = old
    assert ask("fact", idx, "return-to-old-with-stale-handle", old) is None
    seen[0] = new
    cold = bank(lambda: seen[0])
    rejected(lambda: cold.register(record))
    fresh = replace(record, weight_digest=new, digest=sha(b"".join(upgraded)))
    cold.register(fresh)
    s = ask("fact", cold, "new-cold", new)
    rejected(
        lambda: cold.mount(
            s, record.digest, lambda: lambda: None, verified_cache_key=first.cache_key
        )
    )
    rejected(
        lambda: cold.mount(
            s, fresh.digest, lambda: lambda: None, verified_cache_key=first.cache_key
        )
    )
    cold.mount(s, fresh.digest, lambda: install(s.name), verified_cache_key=s.cache_key)
    clean = encode(bytes(original), delta.clone())
    assert cold.consume(s, lambda: upgraded) == clean
    cold.retire()
    assert not mounted
    return {
        "scope": "3-layer seeded CPU reference, O-only adapter; no model weights updated",
        "old": old,
        "new": new,
        "unchanged_original_sequence": 13,
        "same_first_layer": before[0] == upgraded[0],
        "changed_layers_after_adapter": [
            i + 1 for i, (a, b) in enumerate(zip(before, upgraded)) if a != b
        ],
        "clean_bf16_elements": sum(map(len, clean)) // 2,
        "clean_different_elements": 0,
        "old_mounts_after_swap": len(mounted),
        "stale_digest_even_with_matching_payload": "rejected",
        "old_generation_after_switch_back": "refused",
    }


def wire_and_archive():
    from bridge_index import ArchiveIndex
    from check_bridge_index import CpuReceiver, transfer
    from galatea_duplex.catalogue import Capture, CaptureAccess
    from galatea_duplex.contracts import EventRef, EventPacket, Focus, SourceRevision
    from galatea_duplex.peer import Peer

    clk = 20_000_000_000
    until = clk + 5_000_000_000
    grant = SourceRevision("capture-station", 3)
    checkpoint = "b2099a4ebc145ba508a125c9eea2b58cf71c358d27f49ffea4a2dab83a772be5"
    zero = loaded_weight_digest(checkpoint, [])
    a = dict(
        enabled=True,
        weights_sha256="8" * 64,
        config_file_sha256="a" * 64,
        scale=0.5,
        targets=["l0.o_proj"],
    )
    b = {**a, "weights_sha256": "9" * 64, "targets": ["l0.q_proj"]}
    ordered = loaded_weight_digest(checkpoint, [a, b])
    flipped = loaded_weight_digest(checkpoint, [b, a])
    assert zero == "ae54278cf8cc55f44594ee8480741bff5be93ae0ace87639928acf54ce4ff533"
    assert zero == loaded_weight_digest(checkpoint, [{**a, "enabled": False}])
    assert ordered != flipped and ordered != loaded_weight_digest(
        checkpoint, [{**a, "scale": 2.0}, b]
    )
    rejected(lambda: loaded_weight_digest(checkpoint, [{**a, "enabled": 1}]))
    active = [zero, zero]
    captures = []
    stored = {}
    for i in range(2):
        ref = EventRef(grant.source_id, ("am", "pm")[i], 1, grant.revision)
        key = EventCacheKey(JOURNAL, ref.event_id, 1, i + 1, zero)
        data = f"public-{i}".encode()
        cap = Capture(ref, sha(data), (grant,), cache_key=key)
        captures.append(cap)
        stored[(ref, key)] = EventPacket(
            ref, memoryview(data), cap.sha256, (grant,), until, cache_key=key
        )

    def access():
        return CaptureAccess(
            captures,
            allows_source=lambda s, e: (s, e) == (grant.source_id, grant.revision),
            allows_event=lambda r: True,
            allows_push=lambda r: False,
            allows_retraction=lambda r, p: p == "B",
            allows_source_withdrawal=lambda s, p: p == "B",
        )

    reads = []

    def read(ref, key):
        reads.append((ref, key))
        return stored.get((ref, key))

    idx = ArchiveIndex(
        "book",
        {grant}.__contains__,
        read,
        now_ns=lambda: clk,
        active_weights=lambda: active[1],
        journal_root=JOURNAL,
    )
    for i, c in enumerate(captures):
        idx.register_capture(
            c.ref,
            sha256=c.sha256,
            cues=(),
            sources=c.sources,
            expires_ns=until,
            cache_key=c.cache_key,
            occurred_at_ms=100 + 12 * i,
            lexical_terms=("岚", "008"),
        )
    common = dict(
        max_clock_error_ms=0,
        wall_ms=lambda: clk // 1_000_000,
        monotonic=lambda: clk / 1e9,
    )
    left = Peer(
        "A",
        "authenticated",
        access(),
        lambda: None,
        receiver=CpuReceiver(),
        active_weights=lambda: active[0],
        retire_weights=lambda: None,
        **common,
    )
    right = Peer(
        "B",
        "authenticated",
        access(),
        lambda: None,
        index=idx,
        active_weights=lambda: active[1],
        retire_weights=idx.retire,
        **common,
    )

    def query(f):
        request = transfer(left.focus(grant.source_id, grant.revision, f, ttl_ms=1500))
        assert request.header.receiver_weight_digest == zero
        answer = transfer(right.receive(request))
        ready = left.receive(answer)
        if answer.header.kind == "miss":
            assert ready is None
            return None
        assert (
            answer.header.cache_key is not None
            and right.receive(transfer(ready)) is None
        )
        observed = left.with_mount(
            answer.header.message_id, lambda mount: bytes(mount.bytes)
        )
        return answer.header.cache_key, observed

    lex = ("岚", "008")
    assert query(Focus("", lexical_terms=lex)) is None and not reads
    assert query(Focus("", lexical_terms=lex, occurred_range_ms=(100, 112))) == (
        captures[0].cache_key,
        b"public-0",
    )
    assert query(Focus("", event_id="pm")) == (captures[1].cache_key, b"public-1")
    c = captures[1]
    stored_key = (c.ref, c.cache_key)
    original = stored[stored_key]
    stored[stored_key] = replace(
        original, cache_key=replace(c.cache_key, weight_digest=flipped)
    )
    rejected(lambda: query(Focus("", event_id="pm")))
    stored[stored_key] = replace(
        original, sources=(*original.sources, SourceRevision("foreign", 1))
    )
    rejected(lambda: query(Focus("", event_id="pm")))
    stored[stored_key] = replace(original, expires_ns=clk)
    assert query(Focus("", event_id="pm")) is None
    stored[stored_key] = original
    withdrawal = transfer(right.retract(captures[0].ref, ttl_ms=500))
    assert right.receive(transfer(left.receive(withdrawal))) is None
    assert query(Focus("", lexical_terms=lex, occurred_range_ms=(100, 112))) is None
    assert query(Focus("", lexical_terms=lex, occurred_range_ms=(112, 124))) == (
        c.cache_key,
        b"public-1",
    )
    old_count = len(reads)
    assert (
        idx.select(
            grant.source_id,
            grant.revision,
            Focus("", event_id="pm"),
            request_id="wrong-weight",
            expires_ns=until,
            receiver_weight_digest=flipped,
        )
        is None
        and len(reads) == old_count
    )
    # Cold A with different effective weights cannot stage the authenticated, byte-identical packet.
    other = Peer(
        "A",
        "authenticated",
        access(),
        lambda: None,
        receiver=CpuReceiver(),
        active_weights=lambda: flipped,
        retire_weights=lambda: None,
        **common,
    )
    request = transfer(
        other.focus(
            grant.source_id, grant.revision, Focus("", event_id="pm"), ttl_ms=1300
        )
    )
    try:
        mismatch = right.receive(request)
    except ValueError:
        mismatch = None
    assert mismatch is None or mismatch.header.kind == "miss"
    assert len(reads) == old_count
    for peer in (left, right, other):
        peer.close()
    return {
        "bridge_git": "796a045e047cad06589e13dee548386a90493a3b",
        "actual_wire": True,
        "stamped_native_reads": len(reads),
        "wrong_weight_fetches": 0,
        "source_or_key_substitutions_refused": 2,
        "expired_packet_miss": True,
        "ambiguous_miss": True,
        "both_times_resolve": True,
        "withdrawn_morning_miss": True,
        "id_without_version": True,
        "canonical_unadapted": zero,
        "enabled_order_and_gain_checked": True,
    }


if __name__ == "__main__":
    report = {
        "time_lexical": timeline(),
        "bridge": wire_and_archive(),
        "activation": model_transition(),
        "physical_requests": 0,
    }
    with Path(sys.argv[1]).open("x") as f:
        json.dump(report, f, indent=2)
        f.write("\n")
