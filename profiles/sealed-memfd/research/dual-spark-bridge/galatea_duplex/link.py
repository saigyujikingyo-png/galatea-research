"""One registered transmit/receive pair. Keep each RX lease through checked device staging."""
import threading
import time
from dataclasses import asdict, dataclass
from pathlib import Path

from .wire import BridgeError, Frame


@dataclass(frozen=True, slots=True)
class Inbound:
    header: object
    body_bytes: int
    frame_bytes: int
    arrived_ns: int
    accepted_ns: int
    reply: Frame | None
    native: dict


class RegisteredLink:
    def __init__(self, transport, *, timeout_ms=30000, clock_id=None):
        self.transport = transport
        self.timeout_ms = timeout_ms
        self.clock_id = clock_id or Path("/proc/sys/kernel/random/boot_id").read_text().strip()
        self._send_lock = threading.Lock()
        self._receive_lock = threading.Lock()
        self._used_routes = set()
        self.cold_samples = {}

    def thermal(self, route, mode):
        key = (route, mode)
        first = key not in self._used_routes
        self._used_routes.add(key)
        return "cold" if first and mode == "solo" else "warm"

    @staticmethod
    def describe(header):
        return asdict(header)

    def send(self, frame, *, peer, guard, record, with_posted_ns=False):
        h = frame.header
        with self._send_lock:
            guard()
            peer.check_outgoing(frame)
            with self.transport.tx_buffer() as slot:
                size = frame.write_into(slot.view)
                guard()
                peer.claim_submission(frame)
                # A journal or transport failure consumes the claimed UID.
                record("tx_intent", header=asdict(h), frame_bytes=size, body_bytes=frame.payload.nbytes)
                posted = False
                def post():
                    nonlocal posted
                    stamp = time.monotonic_ns()
                    posted = True
                    return stamp, slot.send(size, timeout_ms=self.timeout_ms)

                try:
                    guard()
                    stamp, stats = peer.submit_claimed(frame, post)
                except BaseException as exc:
                    record("tx_unsettled" if posted else "tx_rejected_before_post",
                           message_id=h.message_id, reason=type(exc).__name__)
                    raise
                record("tx_complete", message_id=h.message_id, posted_ns=stamp,
                       done_ns=time.monotonic_ns(), native=stats)
                return (stats, stamp) if with_posted_ns else stats

    def receive_deferred(self, *, peer, guard, record, expected_ref):
        """Take one booked event into owned CPU bytes. Authority is tested at later consumption."""
        guard()
        with self._receive_lock, self.transport.recv(timeout_ms=self.timeout_ms) as slot:
            arrived = time.monotonic_ns()
            frame = Frame.from_buffer(slot.view)
            try:
                h = frame.header
                if (h.kind != "event" or h.in_reply_to is not None or h.ref() != expected_ref
                        or h.session != peer.session or h.direction == peer.out_direction):
                    raise BridgeError("unexpected frame at delayed event receipt")
                frame.verify()
                payload = bytes(frame.payload)
                record("rx_deferred", header=asdict(h), frame_bytes=len(slot.view), body_bytes=len(payload),
                       arrived_ns=arrived, native=dict(slot.stats))
            finally:
                frame.payload.release()
        return Frame(h, memoryview(payload))

    def receive(self, *, peer, guard, record, expected=None):
        guard()
        with self._receive_lock, self.transport.recv(timeout_ms=self.timeout_ms) as slot:
            arrived = time.monotonic_ns()
            frame = Frame.from_buffer(slot.view)
            h = frame.header
            try:
                n = frame.payload.nbytes
                length = len(slot.view)
                record("rx_arrived", header=asdict(h), frame_bytes=length, body_bytes=n,
                       arrived_ns=arrived, native=slot.stats)
                if expected is not None and h.kind not in expected:
                    raise BridgeError("received a frame outside the registered stage order")
                guard()
                reply = peer.receive(frame)
                accepted = time.monotonic_ns()
                record("rx_accepted", message_id=h.message_id, accepted_ns=accepted,
                       reply_id=reply.header.message_id if reply else None,
                       device_readable=(h.kind == "event" and reply is not None and reply.header.kind == "ready"))
                return Inbound(h, n, length, arrived, accepted, reply, dict(slot.stats))
            except BaseException as exc:
                record("rx_rejected", message_id=h.message_id, reason=str(exc)[:240])
                raise
            finally:
                # The model staged its own verified copy; release our view before the C ABI recycles its MR.
                frame.payload.release()
