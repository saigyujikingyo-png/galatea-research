"""In-process handoff between a tensor producer and the Core-controlled receiver.

The Core caller owns grants and clocks. The two tensor slots and their borrowed references are local
to one receiver process. A consumer reports its successful read before publishing a result.
"""
from dataclasses import dataclass
from math import isfinite
from threading import Lock

import torch

from pilot_worker import tensor_sha


@dataclass(frozen=True)
class SlotHandle:
    session: str
    event: str
    version: int
    source: str
    encoder: str
    sender: str
    visible_ns: int
    expires_ns: int
    third_party: bool
    sha256: str


@dataclass(frozen=True)
class Grant:
    session: str
    allowed_sources: frozenset
    encoder: str
    sender: str
    third_party_allowed: bool = False
    caps: tuple = (1.0,) * 5
    max_rms: float | None = None
    min_variance: float | None = None

    def __post_init__(self):
        if len(self.caps) != 5 or any(type(x) not in (float,int) or not isfinite(x) or not 0 <= x <= 1 for x in self.caps):
            raise ValueError("invalid layer ceilings")
        for x in (self.max_rms, self.min_variance):
            if x is not None and (not isfinite(x) or x < 0):
                raise ValueError("invalid registered signal range")


@dataclass(frozen=True)
class SlotRead:
    exchange: object
    epoch: int
    handle: SlotHandle
    slot: int
    ticket: int


class SlotExchange:
    """A pair of owned buffers. With two live readers a write can be refused immediately."""
    def __init__(self, width):
        self.width = width
        self.identity = object()
        self.epoch = 0
        self.lock = Lock()
        self.buffers = [None, None]
        self.current = None
        self.sequence = 0
        self.next_ticket = 0
        self.readers = {}
        self.revoked = set()
        self.earliest = {}

    def publish(self, handle, payload):
        if (not handle.session or not handle.event or not handle.source or not handle.encoder or not handle.sender
                or type(handle.version) is not int or handle.version <= 0 or type(handle.third_party) is not bool
                or handle.visible_ns >= handle.expires_ns or payload.dtype != torch.bfloat16
                or payload.shape != (1, 8, self.width)):
            raise ValueError("invalid slot publication")
        # A producer can reuse its source buffer immediately after publication.
        x = payload.detach().clone()
        if not torch.isfinite(x).all().item() or tensor_sha(x) != handle.sha256:
            return self._quarantine(handle)
        values = x.float()
        rms = values.square().mean().sqrt().item()
        variance = values.var(unbiased=False).item()
        if not isfinite(rms) or not isfinite(variance):
            return self._quarantine(handle)
        with self.lock:
            if handle.version <= self.sequence or (handle.session,handle.event) in self.revoked:
                return "STALE_OR_REVOKED"
            busy = set(self.readers.values())
            target = next((i for i in sorted((0,1), key=lambda i: i == self.current) if i not in busy), None)
            if target is None:
                return "BUSY"
            self.buffers[target] = (handle, x, rms, variance)
            self.current, self.sequence = target, handle.version
            return "PUBLISHED"

    def _quarantine(self, handle):
        with self.lock:
            if handle.version > self.sequence:
                self.sequence = handle.version
                self.current = None
                self.epoch += 1
        return "INVALID_PAYLOAD"

    def disconnect(self):
        with self.lock:
            self.current = None
            self.epoch += 1

    def _reason(self, entry, grant, now_ns):
        h, _, rms, variance = entry
        if h.session != grant.session or h.source not in grant.allowed_sources or (h.third_party and not grant.third_party_allowed):
            return "DENIED"
        if h.encoder != grant.encoder or h.sender != grant.sender:
            return "WRONG_REVISION"
        if (h.session,h.event) in self.revoked or not h.visible_ns <= now_ns < h.expires_ns:
            return "REVOKED_OR_OUTSIDE_WINDOW"
        if not any(grant.caps):
            return "CLOSED"
        if (grant.max_rms is not None and rms > grant.max_rms) or (grant.min_variance is not None and variance < grant.min_variance):
            return "OUTSIDE_REGISTERED_RANGE"
        return "ALLOWED"

    def acquire(self, grant, now_ns):
        with self.lock:
            if self.current is None:
                return None, None, "EMPTY"
            entry = self.buffers[self.current]
            reason = self._reason(entry, grant, now_ns)
            if reason != "ALLOWED":
                return None, None, reason
            self.next_ticket += 1
            self.readers[self.next_ticket] = self.current
            return SlotRead(self.identity, self.epoch, entry[0], self.current, self.next_ticket), entry[1], reason

    def finish(self, read, grant, now_ns, uid, physical, *, completed):
        """Release a ticket once. A rejected staged result cannot be committed by the caller."""
        with self.lock:
            index = self.readers.get(read.ticket)
            if read.exchange is not self.identity or index != read.slot or self.buffers[index][0] != read.handle:
                raise ValueError("stale or foreign read ticket")
            del self.readers[read.ticket]
            if read.epoch != self.epoch:
                return {"commit":False, "reason":"LINK_OR_PAYLOAD_CHANGED"}
            if not completed:
                return {"commit":False, "reason":"ABORTED"}
            reason = self._reason(self.buffers[index], grant, now_ns)
            if reason != "ALLOWED" or tuple(physical["caps"]) != tuple(grant.caps):
                return {"commit":False, "reason":reason if reason != "ALLOWED" else "POLICY_CHANGED"}
            if physical["stock"]:
                return {"commit":True, "source":None, "reason":"STOCK"}
            if physical["wire_sha256"] != read.handle.sha256 or tensor_sha(self.buffers[index][1]) != read.handle.sha256:
                return {"commit":False, "reason":"WRONG_CONSUMED_PAYLOAD"}
            if not uid or type(physical["first_affected"]) is not int or not 0 <= physical["first_affected"] <= physical["read_position"]:
                raise ValueError("invalid consumption cursor")
            h = read.handle
            key = (h.session,h.event,uid)
            first = physical["first_affected"]
            self.earliest[key] = min(first, self.earliest.get(key, first))
            return {"commit":True,"source":h.source,"session":h.session,"event":h.event,"version":h.version,
                    "sender":h.sender,"encoder":h.encoder,"visible_ns":h.visible_ns,"expires_ns":h.expires_ns,
                    "third_party":h.third_party,"sha256":h.sha256,"uid":uid,"first_affected":first,
                    "last_read":physical["read_position"],"sites":physical["sites"],"caps":physical["caps"]}

    def read_at_boundary(self, grant_for, clock, uid, execute):
        """Run a staged full prefill over the committed text. Emit only the returned row.

        execute(payload_or_none, current_grant) returns (row, physical_read).
        grant_for is supplied by Core and is sampled again at commit.
        """
        grant = grant_for()
        read, data, reason = self.acquire(grant, clock())
        if read is not None:
            try:
                row, physical = execute(data, grant)
                current = grant_for()
            except BaseException:
                self.finish(read, grant, clock(), uid, {}, completed=False)
                raise
            use = self.finish(read, current, clock(), uid, physical, completed=True)
            if use["commit"]:
                return row, physical, use
            reason = use["reason"]
        row, physical = execute(None, grant_for())
        if not physical["stock"] or physical["wire_sha256"] is not None:
            raise ValueError("bare fallback used a foreign payload")
        return row, physical, {"commit":True,"source":None,"reason":reason}

    def revoke(self, session, event):
        with self.lock:
            self.revoked.add((session,event))
            return {uid:first for (s,e,uid),first in self.earliest.items() if (s,e) == (session,event)}
