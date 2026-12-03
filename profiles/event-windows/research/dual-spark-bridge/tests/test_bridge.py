import hashlib
import json
import multiprocessing
import socket
import threading
import time
import unittest
from dataclasses import replace

from galatea_duplex.catalogue import Capture, CaptureAccess
from galatea_duplex.contracts import EventPacket, EventRef, Focus, SourceRevision
from galatea_duplex.peer import Peer
from galatea_duplex.stream import SocketChannel
from galatea_duplex.wire import BridgeError, Frame, MAGIC, PREFIX, focus_bytes, parse_focus


S = SourceRevision("public-source", 3)
T = SourceRevision("other-source", 7)
A, B = (EventRef(S.source_id, name, 1, S.revision) for name in ("a", "b"))
C = EventRef(T.source_id, "c", 1, T.revision)
D = EventRef(T.source_id, "d", 1, T.revision)
GRANTS = tuple(sorted((S, T)))


class Bank:
    def __init__(self):
        self.blobs = {ref: (ref.event_id.encode() * 73) for ref in (A, B, C, D)}
        self.records = [Capture(ref, hashlib.sha256(self.blobs[ref]).hexdigest(), grants, parents)
                        for ref, grants, parents in [(A, (S,), ()), (B, (S,), ()),
                                                    (C, GRANTS, (A,)), (D, GRANTS, (C,))]]
        self.by_ref = {record.ref: record for record in self.records}
        self.allowed = {S, T}
        self.requests = []
        self.withdrawals = []
        self.receipts = []
        self.before_stage = None
        self.access = CaptureAccess(self.records, allows_source=lambda s, e: SourceRevision(s, e) in self.allowed,
                                    allows_event=lambda r: r in self.by_ref,
                                    allows_push=lambda r: r in self.by_ref,
                                    allows_retraction=lambda r, peer: peer in ("A", "B"),
                                    allows_source_withdrawal=lambda s, peer: peer in ("A", "B"))

    def packet(self, ref):
        meta = self.by_ref[ref]
        return EventPacket(ref, memoryview(self.blobs[ref]), meta.sha256, meta.sources)

    def select(self, source_id, epoch, focus, *, request_id, expires_ns):
        self.requests.append((request_id, expires_ns))
        for ref in self.by_ref:
            if (ref.source_id, ref.epoch, ref.event_id) == (source_id, epoch, focus.cue):
                return self.packet(ref)
        return None

    def retract(self, ref):
        self.withdrawals.append(ref)

    def withdraw_source(self, grant):
        self.withdrawals.append(grant)

    def stage(self, ref, data):
        if self.before_stage is not None:
            self.before_stage()
        if bytes(data) != self.blobs[ref]:
            raise AssertionError("wrong native bytes reached staging")
        handle = Mount(ref)
        self.receipts.append(handle)
        return handle


class Mount:
    def __init__(self, ref):
        self.ref, self.active, self.dropped = ref, False, False

    def activate(self):
        self.active = True

    def discard(self):
        self.active = False
        self.dropped = True


def peer(role, bank, **kwargs):
    return Peer(role, "book-one", bank.access, lambda: None, index=bank if role == "B" else None,
                receiver=bank if role == "A" else None, max_clock_error_ms=0, **kwargs)


def receive(peer_, frame):
    data = bytearray(sum(len(x) for x in frame.parts()))
    assert frame.write_into(data) == len(data)
    return peer_.receive(Frame.from_buffer(data))


def socket_b(sock, result):
    bank = Bank()
    endpoint = peer("B", bank)
    ch = SocketChannel(sock, timeout=3)
    try:
        ch.send(endpoint.publish(bank.packet(B), ttl_ms=5_000))
        # One focus and two ACKs; B sends the selected event as soon as focus arrives.
        got = []
        for _ in range(3):
            frame = ch.receive()
            got.append(frame.header.kind)
            reply = endpoint.receive(frame)
            if reply is not None:
                ch.send(reply)
        result.send((got, bank.requests))
    finally:
        endpoint.close()
        ch.close()
        result.close()


class BridgeTests(unittest.TestCase):
    def setUp(self):
        self.abank, self.bbank = Bank(), Bank()
        self.a, self.b = peer("A", self.abank), peer("B", self.bbank)

    def tearDown(self):
        self.a.close()
        self.b.close()

    def push(self, ref):
        event = self.b.publish(self.bbank.packet(ref), ttl_ms=4000)
        ack = receive(self.a, event)
        self.assertEqual(ack.header.in_reply_to, event.header.message_id)
        self.assertIsNone(receive(self.b, ack))
        return event.header.message_id

    def test_simultaneous_two_processes(self):
        # Both sides send before either receives. No model or hardware belongs to this CPU test.
        context = multiprocessing.get_context("spawn")
        left, right = socket.socketpair()
        first, second = context.Pipe(duplex=False)
        child = context.Process(target=socket_b, args=(right, second))
        child.start()
        right.close()
        second.close()
        ch = SocketChannel(left, timeout=3)
        try:
            ask = self.a.focus(S.source_id, S.revision, Focus("a"), ttl_ms=5000)
            ch.send(ask)
            seen = set()
            for _ in range(2):
                frame = ch.receive()
                seen.add(frame.header.event_id)
                ack = self.a.receive(frame)
                self.assertTrue(self.a.with_mount(frame.header.message_id, lambda h: h.active))
                ch.send(ack)
                self.a.release_mount(frame.header.message_id)
            self.assertEqual(seen, {"a", "b"})
            self.assertTrue(first.poll(5))
            got, requests = first.recv()
            self.assertCountEqual(got, ["focus", "ready", "ready"])
            self.assertEqual(requests[0][0], ask.header.message_id)
            child.join(5)
            self.assertEqual(child.exitcode, 0)
        finally:
            ch.close()
            first.close()
            if child.is_alive():
                child.terminate()
                child.join(5)

    def test_retract_only_one_event_and_its_descendants(self):
        ids = {ref:self.push(ref) for ref in (A, B, C, D)}
        late = self.b.publish(self.bbank.packet(D), ttl_ms=4000)
        lost = self.a.retract(A, ttl_ms=4000)
        self.assertIsNone(receive(self.a, receive(self.b, lost)))
        for ref in (A, C, D):
            with self.assertRaises(BridgeError):
                self.a.with_mount(ids[ref], lambda h: h.active)
        self.assertTrue(self.a.with_mount(ids[B], lambda h: h.active))
        with self.assertRaises(BridgeError):
            receive(self.a, late)
        self.assertEqual(sum(h.dropped for h in self.abank.receipts), 3)
        self.assertEqual(self.bbank.withdrawals, [A])
        self.assertIsNone(receive(self.b, receive(self.a, self.b.withdraw_source(S, ttl_ms=4000))))
        self.assertTrue(all(h.dropped for h in self.abank.receipts))

    def test_wrong_event_source_epoch_digest_and_replayed_ack(self):
        ask = self.a.focus(S.source_id, S.revision, Focus("a", event_id="a", version=1), ttl_ms=4000)
        event = receive(self.b, ask)
        for wrong in (replace(event.header, event_id="b"),
                      replace(event.header, session="another-booking"),
                      replace(event.header, direction="L2R"),
                      replace(event.header, epoch=2),
                      replace(event.header, in_reply_to="unknown")):
            with self.assertRaises(BridgeError):
                receive(self.a, Frame(replace(wrong, message_id=wrong.kind+str(id(wrong))), event.payload))
        with self.assertRaises(BridgeError):
            receive(self.a, replace(event, payload=memoryview(b"other")))
        ack = receive(self.a, event)
        self.assertIsNone(receive(self.b, ack))
        with self.assertRaises(BridgeError):
            receive(self.b, ack)

    def test_staging_and_publication_withdrawal(self):
        entered, resume = threading.Event(), threading.Event()
        self.abank.before_stage = lambda: (entered.set(), resume.wait(3))
        event = self.b.publish(self.bbank.packet(A), ttl_ms=4000)
        errors = []
        def run():
            try:
                receive(self.a, event)
            except BridgeError as exc:
                errors.append(exc)
        work = threading.Thread(target=run)
        work.start()
        self.assertTrue(entered.wait(3))
        self.a.retract(A, ttl_ms=4000)
        resume.set()
        work.join(3)
        self.assertEqual(len(errors), 1)
        self.assertTrue(self.abank.receipts[-1].dropped)
        self.abank.before_stage = None
        mid = self.push(B)
        def inference(_):
            self.a.retract(B, ttl_ms=3000)
            return "stale"
        with self.assertRaises(BridgeError):
            self.a.with_mount(mid, inference)
        with self.assertRaises(BridgeError):
            self.a.publish_if_current(mid, lambda: self.fail("stale result published"))

    def test_deadline_at_original_caller_and_permission_change(self):
        wall, clock = [100_000], [4.0]
        a = peer("A", self.abank, wall_ms=lambda:wall[0], monotonic=lambda:clock[0])
        b = peer("B", self.bbank, wall_ms=lambda:wall[0], monotonic=lambda:clock[0])
        f = a.focus(S.source_id, S.revision, Focus("a"), ttl_ms=1000)
        event = receive(b, f)
        wall[0] -= 60
        clock[0] += 1.1
        with self.assertRaises(BridgeError):
            receive(a, event)
        f = a.focus(S.source_id, S.revision, Focus("a"), ttl_ms=1000)
        event = receive(b, f)
        self.abank.allowed.clear()
        with self.assertRaises(BridgeError):
            receive(a, event)
        a.close()
        b.close()

    def test_ungranted_dependency_and_gaze_bounds(self):
        f = self.a.focus(T.source_id, T.revision, Focus("c"), ttl_ms=3000)
        with self.assertRaises(BridgeError):
            receive(self.b, f)
        f = self.a.focus(T.source_id, T.revision, Focus("c", (0, 1, 8), allowed_sources=(S,)), ttl_ms=3000)
        event = receive(self.b, f)
        self.assertIsNone(receive(self.b, receive(self.a, event)))
        with self.assertRaises(BridgeError):
            focus_bytes(Focus("c", (1.1, 0, 1)))
        with self.assertRaises(BridgeError):
            parse_focus(b'{"cue":"a","cue":"b"}')

    def test_registered_buffer_bounds_and_late_close(self):
        event = self.b.publish(self.bbank.packet(A), ttl_ms=4000)
        size = sum(map(len, event.parts()))
        with self.assertRaises(BridgeError):
            event.write_into(bytearray(size-1))
        for data in (PREFIX.pack(MAGIC, 1, 2**40), b"", b"wrong frame"):
            with self.assertRaises(BridgeError):
                Frame.from_buffer(data)
        self.a.close()
        with self.assertRaises(BridgeError):
            receive(self.a, event)


if __name__ == "__main__":
    unittest.main()
