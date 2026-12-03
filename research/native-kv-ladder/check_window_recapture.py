"""Authenticate same-index recapture of the surviving original in a two-event window."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from pathlib import Path
from threading import Barrier

from bridge_index import ArchiveIndex
from check_window_inputs import TinyCausalEncoder, tensor_bytes
from event_index import EventCacheKey, journal_root_digest
from galatea_duplex.contracts import EventPacket, EventRef, Focus, SourceRevision
from galatea_duplex.wire import BridgeError
from ring_inputs import PublicRingInputs, canonical, digest, ref_for
from window_inputs import PublicWindowInputs


def grant(ref):
    return SourceRevision(ref.source_id, ref.epoch)


def packet(ref, data, sequence, root, weight, parents=()):
    sources = tuple(sorted({grant(r) for r in (ref, *parents)}))
    key = EventCacheKey(root, ref.event_id, ref.version, sequence, weight)
    return EventPacket(ref, memoryview(data), digest(data), sources, 1000, key)


class Bank:
    """Independent local archive control. Reads can finish while an original is withdrawn."""
    def __init__(self, originals):
        self.packets = {p.ref: p for p in originals}
        self.allowed = {s for p in originals for s in p.sources}
        self.now = 10
        self.weight = originals[0].cache_key.weight_digest
        self.on_read = None
        self.on_grant = None
        self.index = ArchiveIndex("public-same-session", self.allows, self.read, now_ns=lambda: self.now,
                                  active_weights=lambda: self.weight, journal_root=originals[0].cache_key.journal_root)

    def allows(self, source):
        if self.on_grant is not None:
            action, self.on_grant = self.on_grant, None
            action()
        return source in self.allowed

    def read(self, ref, key):
        original = self.packets.get(ref)
        if self.on_read is not None:
            action, self.on_read = self.on_read, None
            action()
        return original

    def register(self, p, *, parents=(), **fields):
        controls = dict(sha256=p.sha256, sources=p.sources, expires_ns=p.expires_ns, cache_key=p.cache_key,
                        cues=("public",), occurred_at_ms=37, lexical_terms=("morning",), parents=parents)
        self.index.register_capture(p.ref, **(controls | fields))

    def select(self, ref, uid, *extra):
        focus = Focus("", event_id=ref.event_id, version=ref.version, allowed_sources=tuple(extra))
        return self.index.select(ref.source_id, ref.epoch, focus, request_id=uid,
                                 expires_ns=999, receiver_weight_digest=self.weight)

    def prepare(self, p):
        return self.index.prepare_pair_rebuild(p.ref, previous_sha256=p.sha256)


def refused(fn):
    try:
        fn()
    except (BridgeError, ValueError) as exc:
        return str(exc)
    raise AssertionError("unexpectedly admitted")


def public_pair(board, ctx, encoder, window):
    parent, child = window.members
    clean, = [w for w in PublicWindowInputs(board, events_per_window=2, offset=1)
              .captures(ctx, "withdrawn_before_notice") if w.slot == window.slot]
    assert clean.members[0].ref == child.ref and not clean.parents_for(child.ref)
    root = journal_root_digest(ctx, "public-short-window-fixture")
    def original(m, data, parents=()):
        seq = 3 * board.records[m.ref.event_id]["ordinal"] + 1
        return packet(m.ref, tensor_bytes(data[:, m.start:m.end]), seq, root, encoder.active, parents)
    dirty = encoder(window.ids)
    first = original(parent, dirty)
    previous = original(child, dirty, (parent.ref,))
    fresh = original(clean.members[0], encoder(clean.ids))
    _, own_ids, (start, end) = board.donor(child.ref.event_id)
    assert fresh.sha256 == digest(tensor_bytes(encoder(own_ids)[:, start:end]))
    assert previous.cache_key == fresh.cache_key and previous.sha256 != fresh.sha256
    return first, previous, fresh


def each_withdrawal(first, previous, fresh, source_wide):
    ref = previous.ref
    sibling = packet(EventRef(first.ref.source_id, "same-source-sibling", 1, first.ref.epoch),
                     b"public independent sibling", 100, fresh.cache_key.journal_root, fresh.cache_key.weight_digest)
    bank = Bank([first, previous, sibling])
    bank.register(first)
    bank.register(previous, parents=(first.ref,))
    bank.register(sibling)
    permit = bank.prepare(previous)
    assert bank.select(ref, "old", grant(first.ref)).sha256 == previous.sha256
    if source_wide:
        bank.allowed.remove(grant(first.ref))
        bank.index.withdraw_source(grant(first.ref))
    else:
        bank.index.retract(first.ref)
    assert bank.select(ref, "invalidated") is None and bank.select(first.ref, "old-parent") is None
    seen_sibling = bank.select(sibling.ref, "sibling")
    assert (seen_sibling is None) == source_wide
    if seen_sibling:
        assert seen_sibling.sha256 == sibling.sha256
    assert "stale or conflicting" in refused(lambda: bank.register(fresh))
    bank.register(fresh, pair_rebuild=permit)
    assert "different capture" in refused(lambda: bank.select(ref, "stale-bank"))
    bank.packets[ref] = fresh
    result = bank.select(ref, "new")
    assert result.cache_key == previous.cache_key and result.sha256 == fresh.sha256
    assert result.sources == (grant(ref),) and bytes(result.payload) == bytes(fresh.payload)
    assert "consumed" in refused(lambda: bank.select(ref, "old"))
    assert "consumed" in refused(lambda: bank.register(fresh, pair_rebuild=permit))
    assert bank.select(first.ref, "late-parent") is None
    return result.sha256


def negative_cases(first, old, fresh):
    p, c = first.ref, old.ref
    def before():
        b = Bank([first, old])
        b.register(first)
        b.register(old, parents=(p,))
        return b, b.prepare(old)
    b, permit = before()
    other, foreign = before()
    reasons = {}
    reasons["wrong_old_pin"] = refused(lambda: b.index.prepare_pair_rebuild(c, previous_sha256=fresh.sha256))
    reasons["independent_original"] = refused(lambda: b.prepare(first))
    reasons["still_active"] = refused(lambda: b.register(fresh, pair_rebuild=permit))
    # A transient external grant failure can already have evicted the old reads.
    b.allowed.remove(grant(p))
    assert b.select(c, "evict", grant(p)) is None
    b.allowed.add(grant(p))
    reasons["no_explicit_withdrawal"] = refused(lambda: b.register(fresh, pair_rebuild=permit))
    b.index.retract(p)
    reasons["copied_receipt"] = refused(lambda: b.register(fresh, pair_rebuild=replace(permit)))
    reasons["other_index_receipt"] = refused(lambda: b.register(fresh, pair_rebuild=foreign))
    for name, fields in [
            ("lexical_change", {"lexical_terms": ("afternoon",)}), ("cue_change", {"cues": ("changed",)}),
            ("occurrence_change", {"occurred_at_ms": 38}), ("longer_lifetime", {"expires_ns": 1001}),
            ("old_bytes", {"sha256": old.sha256}), ("old_parents", {"parents": (p,)}),
            ("extra_source", {"sources": old.sources}), ("different_sequence", {"cache_key": replace(fresh.cache_key, journal_seq=99)}),
            ("different_root", {"cache_key": replace(fresh.cache_key, journal_root="a"*64)}),
            ("different_weights", {"cache_key": replace(fresh.cache_key, weight_digest="9"*64)})]:
        reasons[name] = refused(lambda: b.register(fresh, pair_rebuild=permit, **fields))
    # Both threads start with the same genuine receipt; the index commits at most once.
    barrier = Barrier(2)
    def compete():
        barrier.wait(timeout=5)
        try:
            b.register(fresh, pair_rebuild=permit)
            return "registered"
        except ValueError:
            return "rejected"
    with ThreadPoolExecutor(max_workers=2) as pool:
        victories = sorted(f.result() for f in [pool.submit(compete), pool.submit(compete)])
    assert victories == ["registered", "rejected"]
    b.packets[c] = fresh
    assert b.select(c, "won").sha256 == fresh.sha256
    b.index.retract(c)
    reasons["withdrawn_survivor"] = refused(lambda: b.register(fresh, pair_rebuild=permit))
    for label, action in [
            ("expired", lambda b: setattr(b, "now", 1000)),
            ("retired", lambda b: b.index.retire()),
            ("weights_switched", lambda b: setattr(b, "weight", "9"*64)),
            ("original_source_withdrawn", lambda b: b.index.withdraw_source(grant(c))),
            ("weight_changed_inside_grant", lambda b: setattr(b, "on_grant", lambda: setattr(b, "weight", "9"*64))),
            ("withdrawn_inside_grant", lambda b: setattr(b, "on_grant", lambda: b.index.retract(c)))]:
        b, permit = before()
        b.index.retract(p)
        action(b)
        reasons[label] = refused(lambda: b.register(fresh, pair_rebuild=permit))
        assert b.select(c, "blocked") is None
    b, permit = before()
    b.index.retract(p)
    newer_ref = replace(c, version=c.version+1)
    newer = packet(newer_ref, b"public later original", 98, fresh.cache_key.journal_root, fresh.cache_key.weight_digest)
    b.register(newer)
    reasons["later_original"] = refused(lambda: b.register(fresh, pair_rebuild=permit))
    b, permit = before()
    def replace_during_read():
        b.index.retract(p)
        b.packets[c] = fresh
        b.register(fresh, pair_rebuild=permit)
    b.on_read = replace_during_read
    reasons["old_open_completed_late"] = refused(lambda: b.select(c, "reading", grant(p)))
    assert b.select(c, "fresh-after-race").sha256 == fresh.sha256
    b, permit = before()
    b.index.retract(p)
    b.register(fresh, expires_ns=900, pair_rebuild=permit)
    b.packets[c] = fresh
    assert b.select(c, "shorter").expires_ns == 900
    b.now = 900
    assert b.select(c, "shorter-expired") is None

    third = SourceRevision("third-public-source", 1)
    extra = replace(old, sources=tuple(sorted((*old.sources, third))))
    broad = Bank([first, extra])
    broad.register(first)
    broad.register(extra, parents=(p,))
    reasons["additional_original_grant"] = refused(lambda: broad.prepare(extra))
    legacy = ArchiveIndex("unbound", lambda source: True, lambda ref: b"bytes", now_ns=lambda: 10)
    legacy.register_capture(first.ref, sha256=first.sha256, cues=(), sources=first.sources, expires_ns=1000)
    legacy.register_capture(old.ref, sha256=old.sha256, cues=(), sources=old.sources, expires_ns=1000, parents=(p,))
    reasons["legacy_index"] = refused(lambda: legacy.prepare_pair_rebuild(c, previous_sha256=old.sha256))

    # Two originals sharing one source can survive only a per-event withdrawal.
    same_ref = EventRef(p.source_id, c.event_id, c.version, p.epoch)
    same_old = replace(old, ref=same_ref, sources=first.sources)
    same_fresh = replace(fresh, ref=same_ref, sources=first.sources)
    same = Bank([first, same_old])
    same.register(first)
    same.register(same_old, parents=(p,))
    same_receipt = same.prepare(same_old)
    same.index.retract(p)
    same.register(same_fresh, pair_rebuild=same_receipt)
    same.packets[same_ref] = same_fresh
    assert same.select(same_ref, "same-source-still-live").sha256 == same_fresh.sha256
    same.index.withdraw_source(grant(p))
    assert same.select(same_ref, "same-source-closed") is None
    return {"refusals": reasons, "concurrent_registrations": victories, "late_read_returned": False,
            "same_source_pair_survives_exact_only": True}


def run(board):
    proto = PublicWindowInputs(board, events_per_window=2, offset=1)
    encoder = TinyCausalEncoder()
    rows = []
    negatives = None
    for ctx in sorted(board.events):
        parent = ref_for(board.runs[ctx]["revoke"])
        w, = [w for w in proto.captures(ctx, "before") if any(m.ref == parent for m in w.members)]
        if len(w.members) != 2 or w.members[0].ref != parent:
            continue
        first, old, fresh = public_pair(board, ctx, encoder, w)
        event_result = each_withdrawal(first, old, fresh, False)
        source_result = each_withdrawal(first, old, fresh, True)
        assert event_result == source_result
        rows.append({"context": ctx, "survivor": old.ref.event_id, "version": old.ref.version,
                     "journal_seq": old.cache_key.journal_seq, "previous": old.sha256, "recompiled": event_result})
        if negatives is None:
            negatives = negative_cases(first, old, fresh)
    assert len(rows) == 23
    return {"scope": "Same B ArchiveIndex within each withdrawal; two-layer public causal CPU fixture",
            "registered_contexts": len(board.events), "causally_affected": rows, "withdrawal_paths_per_pair": 2,
            "control_cases": negatives}


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    for name in ("acceptance", "tokenizer", "out"):
        ap.add_argument("--" + name, required=True, type=Path)
    opt = ap.parse_args()
    out = run(PublicRingInputs(opt.acceptance, opt.tokenizer))
    with opt.out.open("xb") as fp:
        fp.write(canonical(out))
    print(len(out["causally_affected"]), len(out["control_cases"]["refusals"]))
