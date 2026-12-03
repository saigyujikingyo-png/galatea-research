"""Exercise a multi-event read and final publication on the two actual bridge peers with CPU payloads."""

from dataclasses import asdict
import hashlib
import json

from bridge_index import ArchiveIndex
from check_bridge_index import CpuMount, reject, transfer
from galatea_duplex.catalogue import Capture, CaptureAccess
from galatea_duplex.contracts import EventRef, Focus, SourceRevision
from galatea_duplex.peer import Peer
from ring_attention import Layout, publish_live_ring, with_live_ring


CATALOGUE = SourceRevision("catalogue", 3)
OBSERVATION = SourceRevision("observation", 1)
A = EventRef("catalogue", "letter", 1, 3)
B = EventRef("catalogue", "sibling", 1, 3)
Z = EventRef("observation", "notice", 1, 1)
CHILD = EventRef("observation", "combined", 1, 1)
GRANDCHILD = EventRef("observation", "summary", 1, 1)
SOURCES = {
    A: (CATALOGUE,),
    B: (CATALOGUE,),
    Z: (OBSERVATION,),
    CHILD: (CATALOGUE, OBSERVATION),
    GRANDCHILD: (CATALOGUE, OBSERVATION),
}
PARENTS = {CHILD: (A, Z), GRANDCHILD: (CHILD,)}


class Receiver:
    def stage(self, ref, payload):
        mount = CpuMount(ref, payload)
        mount.ready_receipt = {
            "ref": asdict(ref),
            "layout": "event30",
            "start": 3,
            "end": 7,
        }
        return mount


class Port:
    def __init__(self, wait=lambda: None):
        self.wait = wait
        self.writes = 0

    def commit_when_ready(self, commit):
        self.wait()

        def put():
            self.writes += 1
            return self.writes

        return commit(put)


class Pair:
    def __init__(self, refs):
        self.raw = {r: (r.source_id + " " + r.event_id).encode() for r in refs}
        self.records = [
            Capture(
                r,
                hashlib.sha256(self.raw[r]).hexdigest(),
                SOURCES[r],
                PARENTS.get(r, ()),
            )
            for r in refs
        ]
        grants = {CATALOGUE, OBSERVATION}

        def access():
            return CaptureAccess(
                self.records,
                allows_source=lambda s, e: SourceRevision(s, e) in grants,
                allows_event=lambda r: True,
                allows_push=lambda r: False,
                allows_retraction=lambda ref, origin: origin == "B",
                allows_source_withdrawal=lambda ref, origin: origin == "B",
            )

        clock = 20_000_000_000
        index = ArchiveIndex(
            "cpu-ring", grants.__contains__, self.raw.get, now_ns=lambda: clock
        )
        for row in self.records:
            index.register_capture(
                row.ref,
                sha256=row.sha256,
                cues=(row.ref.event_id,),
                sources=row.sources,
                parents=row.parents,
                expires_ns=clock + 5_000_000_000,
            )
        args = dict(
            max_clock_error_ms=0,
            wall_ms=lambda: clock // 1_000_000,
            monotonic=lambda: clock / 1e9,
        )
        self.left = Peer(
            "A", "cpu-ring", access(), lambda: None, receiver=Receiver(), **args
        )
        self.right = Peer("B", "cpu-ring", access(), lambda: None, index=index, **args)
        self.ids = {r: self.attach(self.query(r)) for r in refs}

    def query(self, ref):
        extra = tuple(
            x for x in SOURCES[ref] if x != SourceRevision(ref.source_id, ref.epoch)
        )
        pin = Focus(ref.event_id, None, ref.event_id, ref.version, extra)
        request = transfer(self.left.focus(ref.source_id, ref.epoch, pin, ttl_ms=4000))
        answer = transfer(self.right.receive(request))
        assert answer.header.in_reply_to == request.header.message_id
        return answer

    def attach(self, answer):
        assert answer.header.kind == "event"
        ack = transfer(self.left.receive(answer))
        assert ack.header.kind == "ready" and self.right.receive(ack) is None
        return answer.header.message_id

    def revoke(self, target):
        start = (
            self.right.withdraw_source(target, ttl_ms=1000)
            if isinstance(target, SourceRevision)
            else self.right.retract(target, ttl_ms=1000)
        )
        assert self.right.receive(transfer(self.left.receive(transfer(start)))) is None

    def selection(self, refs):
        return tuple(self.ids[r] for r in refs), Layout.ordered(
            8, [(r, 3, 7) for r in refs]
        )

    def consume(self, refs, op=lambda handles: tuple(h.bytes for h in handles)):
        return with_live_ring(self.left, *self.selection(refs), op)

    def close(self):
        self.left.close()
        self.right.close()


def check():
    all_refs = tuple(SOURCES)
    live = Pair(all_refs)
    clean = Pair((B, Z))
    interrupted = Pair(all_refs)
    try:
        assert live.consume(all_refs) == tuple(live.raw[r] for r in all_refs)
        ids, layout = live.selection((B, Z))
        reject(lambda: with_live_ring(live.left, ids[::-1], layout, lambda h: True))
        good = Port()
        assert publish_live_ring(live.left, ids, good) == good.writes == 1
        stage_before_retract = live.query(GRANDCHILD)
        live.revoke(A)
        for r in (A, CHILD, GRANDCHILD):
            reject(lambda: live.consume((B, r)))
            reject(lambda: live.query(r))
        reject(lambda: live.attach(stage_before_retract))
        assert live.consume((B, Z)) == clean.consume((B, Z))
        # A new result can wait for capacity, then lose its second dependency before its one put.
        pending = Port(lambda: live.revoke(OBSERVATION))
        reject(lambda: publish_live_ring(live.left, ids, pending))
        assert pending.writes == 0 and live.consume((B,)) == clean.consume((B,))
        # Revoke during the synchronous read; the earlier outer handle must still be fenced on exit.
        reject(lambda: interrupted.consume((A, Z), lambda _: interrupted.revoke(A)))
        assert interrupted.consume((B, Z)) == clean.consume((B, Z))
        fresh = clean.raw[Z]
        clean.raw[Z] = b"synthetic different captured bytes"
        reject(lambda: clean.query(Z))
        clean.raw[Z] = fresh
        return {
            "two_real_peers": True,
            "distinct_authorized_sources": 2,
            "events": 5,
            "source_mismatch_rejected": True,
            "swapped_handles_rejected": True,
            "event_retraction_invalidated": ["letter", "combined", "summary"],
            "sibling_and_other_source_equal_fresh": True,
            "late_reply_rejected": True,
            "withdrew_during_two_handle_read": True,
            "ready_puts": good.writes,
            "withdrawn_while_queueing_puts": pending.writes,
        }
    finally:
        live.close()
        clean.close()
        interrupted.close()


if __name__ == "__main__":
    print(json.dumps(check(), sort_keys=True))
