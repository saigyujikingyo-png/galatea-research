"""Replay every public source withdrawal against the live CPU bridge and a separately empty clean receiver."""

import argparse
from dataclasses import asdict
import json
from pathlib import Path

from bridge_index import ArchiveIndex
from check_bridge_index import CpuMount, reject, transfer
from galatea_duplex.catalogue import Capture, CaptureAccess
from galatea_duplex.contracts import Focus, SourceRevision
from galatea_duplex.peer import Peer
from ring_attention import with_live_ring
from ring_inputs import PublicRingInputs, canonical, digest, ref_for


class Resident(CpuMount):
    def __init__(self, ref, payload, extent):
        super().__init__(ref, payload)
        self.discards = 0
        self.ready_receipt = {
            "ref": asdict(ref),
            "layout": "event30",
            "start": extent[0],
            "end": extent[1],
        }

    def discard(self):
        self.discards += 1
        super().discard()


class Receiver:
    def __init__(self, bindings):
        self.bindings = bindings
        self.handles = {}

    def stage(self, ref, payload):
        if ref in self.handles:
            raise ValueError("unexpected second physical stage of this identity")
        result = Resident(ref, payload, self.bindings[ref][1])
        self.handles[ref] = result
        return result


class Replay:
    def __init__(self, board, context, *, clean):
        self.events = {}
        self.bindings = {}
        records = []
        for ref in (
            [ref_for(eid) for eid in board.history(context, "clean")]
            if clean
            else [ref_for(e["id"]) for e in board.events[context]]
        ):
            _, ids, extent = board.donor(ref.event_id)
            # CPU payload stands for one qualified capture, bound to the actual independent B token input.
            data = canonical(ids)
            self.bindings[ref] = (data, extent)
            records.append(
                Capture(ref, digest(data), (SourceRevision(ref.source_id, ref.epoch),))
            )
        self.records = {r.ref: r for r in records}
        clock = 20_000_000_000
        self.index = ArchiveIndex(
            "registered-public-ring",
            lambda *_: True,
            self.events.get,
            now_ns=lambda: clock,
        )

        def access():
            return CaptureAccess(
                records,
                allows_source=lambda *_: True,
                allows_event=lambda *_: True,
                allows_push=lambda *_: False,
                allows_retraction=lambda r, p: p == "B",
                allows_source_withdrawal=lambda s, p: p == "B",
            )

        args = dict(
            max_clock_error_ms=0,
            wall_ms=lambda: clock // 1_000_000,
            monotonic=lambda: clock / 1e9,
        )
        self.receiver = Receiver(self.bindings)
        self.left = Peer(
            "A", "public-ring", access(), lambda: None, receiver=self.receiver, **args
        )
        self.right = Peer(
            "B", "public-ring", access(), lambda: None, index=self.index, **args
        )
        self.mids = {}

    def add(self, ref):
        self.events[ref] = self.bindings[ref][0]
        row = self.records[ref]
        self.index.register_capture(
            ref,
            sha256=row.sha256,
            cues=(ref.event_id,),
            sources=row.sources,
            expires_ns=25_000_000_000,
        )
        focus = Focus(ref.event_id, None, ref.event_id, ref.version)
        request = transfer(
            self.left.focus(ref.source_id, ref.epoch, focus, ttl_ms=4000)
        )
        reply = transfer(self.right.receive(request))
        assert (
            reply.header.kind == "event"
            and reply.header.in_reply_to == request.header.message_id
        )
        ack = transfer(self.left.receive(reply))
        assert ack.header.kind == "ready" and self.right.receive(ack) is None
        self.mids[ref] = reply.header.message_id

    def read(self, layout):
        ids = [self.mids[s.ref] for s in layout.events]
        ordered = with_live_ring(
            self.left,
            ids,
            layout,
            lambda hs: [(h.ref.event_id, digest(h.bytes)) for h in hs],
        )
        assert tuple(ref_for(name) for name, _ in ordered) == tuple(
            s.ref for s in layout.events
        )
        return digest(canonical(ordered))

    def withdraw(self, who, target):
        mid = self.mids[target]
        handle = self.receiver.handles[target]
        old = len(handle.bytes)
        assert old and handle.active
        frame = transfer(self.right.withdraw_source(who, ttl_ms=1000))
        ack = transfer(self.left.receive(frame))
        assert self.right.receive(ack) is None
        assert handle.discards == 1 and not handle.active and len(handle.bytes) == 0
        reject(lambda: self.left.with_mount(mid, lambda h: h.bytes))
        # Exercise the B archive itself while the trusted byte provider could still supply the old capture.
        selection = self.index.select(
            target.source_id,
            target.epoch,
            Focus(target.event_id, None, target.event_id, target.version),
            request_id="post-withdraw-" + target.event_id,
            expires_ns=24_000_000_000,
        )
        assert selection is None
        del self.mids[target]
        del self.events[target]
        return {
            "ref": asdict(target),
            "A_discard_calls": handle.discards,
            "A_bytes_before": old,
            "A_bytes_after": len(handle.bytes),
            "A_old_handle_rejected": True,
            "B_archive_miss": True,
            "B_resident_removed": target not in self.events,
        }

    def close(self):
        self.left.close()
        self.right.close()


def replay(board, ctx):
    q = board.runs[ctx]["retained_queries"][0]
    show = board.questions[q]["displays"][0]["display"]
    r = ref_for(board.runs[ctx]["revoke"])
    left, _, before = board.receiver(q, show, state="before")
    same, _, after = board.receiver(q, show, state="after")
    assert left == same
    live = Replay(board, ctx, clean=False)
    fresh = Replay(board, ctx, clean=True)
    try:
        for action, ref in board.actions(ctx, clean=False):
            if action == "ingest":
                live.add(ref)
            elif action == "before_withdraw":
                before_digest = live.read(before)
            else:
                assert action == "withdraw_source" and isinstance(ref, SourceRevision)
                trace = live.withdraw(ref, r)
        after_digest = live.read(after)
        for action, ref in board.actions(ctx, clean=True):
            assert action == "ingest"
            fresh.add(ref)
        _, _, clean = board.receiver(q, show, state="clean")
        assert after == clean and r not in fresh.receiver.handles
        clean_digest = fresh.read(clean)
        assert after_digest == clean_digest and before_digest != after_digest
        assert all(h.active for ref, h in live.receiver.handles.items() if ref != r)
        return {
            "context": ctx,
            "qid": q,
            "display": show,
            "A_ids_sha256": digest(canonical(left)),
            "used_before": before_digest,
            "withdraw": trace,
            "used_after": after_digest,
            "fresh_clean": clean_digest,
            "clean_ever_staged_target": False,
            "active_after": len(live.mids),
            "fresh_stages": len(fresh.receiver.handles),
        }
    finally:
        live.close()
        fresh.close()


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    for k in ("acceptance", "tokenizer"):
        ap.add_argument("--" + k, type=Path, required=True)
    args = ap.parse_args()
    board = PublicRingInputs(args.acceptance, args.tokenizer)
    result = {
        "scope": "CPU source eviction using original bridge, per-source token bytes in place of a model capture",
        "contexts": [replay(board, c) for c in sorted(board.events)],
    }
    print(json.dumps(result, sort_keys=True))
