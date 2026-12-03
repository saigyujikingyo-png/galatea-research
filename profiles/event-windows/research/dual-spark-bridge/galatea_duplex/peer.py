"""Request correlation and withdrawal at the two ends of one booked session."""
from __future__ import annotations

import hashlib
import threading
import time
import uuid
from contextlib import contextmanager
from dataclasses import dataclass
from typing import Callable, Protocol

from .contracts import EventIndex, EventPacket, EventRef, Focus, NativeReceiver, PreparedMount, SourceRevision
from .wire import SHA, BridgeError, Frame, Header, check_cache_key, check_ref, focus_bytes, parse_focus, source_set


_FROM_CATALOGUE = object()


class Access(Protocol):
    def may_read_source(self, source_id: str, epoch: int) -> bool: ...
    def may_read_event(self, ref: EventRef) -> bool: ...
    def ancestors(self, ref: EventRef) -> tuple[EventRef, ...]: ...
    def may_push(self, ref: EventRef) -> bool: ...
    def admits_packet(self, ref: EventRef, digest: str, sources: tuple[SourceRevision, ...]) -> bool: ...
    def may_withdraw_source(self, source: SourceRevision, originating_peer: str) -> bool: ...
    def may_retract(self, ref: EventRef, originating_peer: str) -> bool: ...


@dataclass(slots=True)
class Pending:
    header: Header
    until: float
    focus: Focus | None


@dataclass(slots=True)
class ActiveMount:
    ref: EventRef
    expires_ms: int
    until: float
    handle: PreparedMount
    digest: str
    sources: tuple[SourceRevision, ...]
    cache_key: object = None


class Peer:
    """One A or B endpoint. The control channel binds its peer and session externally."""

    def __init__(self, role: str, session: str, access: Access, assert_live: Callable[[], None],
                 *, index: EventIndex | None = None, receiver: NativeReceiver | None = None,
                 max_clock_error_ms: int, max_ttl_ms: int = 120_000, max_messages: int = 50_000,
                 wall_ms=lambda: time.time_ns() // 1_000_000, monotonic=time.monotonic,
                 active_weights=None, retire_weights=None):
        if role not in ("A", "B") or (role == "A" and receiver is None) or (role == "B" and index is None):
            raise BridgeError("role requires its receiver or event index")
        if not 0 <= max_clock_error_ms < max_ttl_ms or max_messages < 1:
            raise BridgeError("invalid session limits")
        self.role, self.session = role, session
        self.access, self.assert_live = access, assert_live
        self.index, self.receiver = index, receiver
        self.clock_error, self.max_ttl, self.max_messages = max_clock_error_ms, max_ttl_ms, max_messages
        self.wall_ms, self.now = wall_ms, monotonic
        self.out_direction = "L2R" if role == "A" else "R2L"
        self._lock = threading.RLock()
        self._closed = False
        self._pending: dict[str, Pending] = {}
        self._seen: set[str] = set()
        self._submitted: dict[str, Header | None] = {}
        self._active: dict[str, ActiveMount] = {}
        self._registering = {}
        self._withdrawn: dict[tuple[str, int, str], int] = {}
        self._source_floors: dict[str, int] = {}
        if (active_weights is None) != (retire_weights is None):
            raise BridgeError("a weight-bound peer needs its resident identity and retirement hook")
        self._active_weights = active_weights
        self._retire_weights = retire_weights
        self._weights_retired = False
        self._loaded_weight = None if active_weights is None else active_weights()
        if active_weights is not None and (not isinstance(self._loaded_weight, str) or not SHA.fullmatch(self._loaded_weight)):
            raise BridgeError("missing attested resident weight digest")

    def retire_weight_generation(self):
        """The weight owner invokes this before unloading or changing any effective adapter."""
        with self._lock:
            if self._weights_retired:
                return
            self._weights_retired = True
            try:
                self.close()
            finally:
                if self._retire_weights is not None:
                    self._retire_weights()

    def _current_weight(self):
        if self._active_weights is None:
            return None
        if self._weights_retired:
            raise BridgeError("weight generation has retired")
        try:
            observed = self._active_weights()
        except Exception:
            self.retire_weight_generation()
            raise
        if observed != self._loaded_weight:
            self.retire_weight_generation()
            raise BridgeError("local active weights changed")
        return observed

    def _deadline(self, expires_ms):
        # Conservative UTC bound across hosts; monotonic deadlines prevent a local clock step extending a request.
        remaining = expires_ms - self.wall_ms()
        if remaining <= self.clock_error or remaining > self.max_ttl + self.clock_error:
            raise BridgeError("expired or out-of-range deadline")
        return self.now() + (remaining - self.clock_error) / 1000

    def _check(self, expires_ms, until):
        self.assert_live()
        if self._closed or self.now() >= until or self.wall_ms() + self.clock_error >= expires_ms:
            raise BridgeError("closed session or expired operation")

    def _source(self, source, epoch):
        if epoch <= self._source_floors.get(source, -1) or not self.access.may_read_source(source, epoch):
            raise BridgeError("source grant or epoch changed")

    def _event(self, ref):
        check_ref(ref)
        self._source(ref.source_id, ref.epoch)
        for record in (ref, *self.access.ancestors(ref)):
            key = (record.source_id, record.epoch, record.event_id)
            self._source(record.source_id, record.epoch)
            if record.version <= self._withdrawn.get(key, -1) or not self.access.may_read_event(record):
                raise BridgeError("event or an ancestor withdrawn or unavailable")

    def _packet(self, ref, digest, sources, cache_key=_FROM_CATALOGUE):
        self._event(ref)
        for grant in sources:
            self._source(grant.source_id, grant.revision)
        generation = getattr(self.receiver, "admits_generation", None)
        if generation is not None and not generation(ref, digest):
            raise BridgeError("native capture is retired or its registration is unconfirmed")
        if not self.access.admits_packet(ref, digest, sources):
            raise BridgeError("event payload or provenance differs from the trusted capture")
        weight = self._current_weight()
        if weight is None:
            if cache_key is not _FROM_CATALOGUE and cache_key is not None:
                raise BridgeError("keyed capture requires a weight-bound peer")
            return
        record = self.access.records.get(ref)
        if record is None or record.cache_key is None:
            raise BridgeError("no independent journal key for this capture")
        check_cache_key(record.cache_key, ref)
        if (record.cache_key.weight_digest != weight
                or (cache_key is not _FROM_CATALOGUE and cache_key != record.cache_key)):
            raise BridgeError("capture differs from local journal or active weights")

    def _new(self, kind, source_id, epoch, expires_ms, *, ref=None, parent=None,
             digest=None, payload=b"", remember=False, focus=None, until=None, sources=(),
             cache_key=None, receiver_weight_digest=None):
        deadline = self._deadline(expires_ms)
        if until is not None:
            deadline = min(deadline, until)
        self._check(expires_ms, deadline)
        h = Header(kind, self.out_direction, self.session, uuid.uuid4().hex, parent, source_id, epoch,
                   ref.event_id if ref else None, ref.version if ref else None, expires_ms, digest, sources,
                   cache_key, receiver_weight_digest)
        body = memoryview(payload).cast("B").toreadonly()
        h.validate(len(body))
        if remember:
            if len(self._pending) >= self.max_messages:
                raise BridgeError("outstanding request limit")
            self._pending[h.message_id] = Pending(h, deadline, focus)
        return Frame(h, body)

    def _expires(self, ttl_ms):
        if type(ttl_ms) is not int or not self.clock_error < ttl_ms <= self.max_ttl:
            raise BridgeError("invalid requested TTL")
        return self.wall_ms() + ttl_ms

    def focus(self, source_id: str, epoch: int, focus: Focus, *, ttl_ms: int) -> Frame:
        if self.role != "A":
            raise BridgeError("focus originates on A")
        raw = focus_bytes(focus)
        with self._lock:
            self._source(source_id, epoch)
            for grant in focus.allowed_sources:
                self._source(grant.source_id, grant.revision)
            weight = self._current_weight()
            if weight is None and (focus.lexical_terms or focus.occurred_range_ms is not None
                                   or not focus.cue.strip() or (focus.event_id and focus.version is None)):
                raise BridgeError("structured recall requires a weight-bound peer")
            if focus.version is not None:
                self._event(EventRef(source_id, focus.event_id, focus.version, epoch))
            return self._new("focus", source_id, epoch, self._expires(ttl_ms), payload=raw,
                             digest=hashlib.sha256(raw).hexdigest(), remember=True, focus=focus,
                             receiver_weight_digest=weight)

    def _send_event(self, packet, expires_ms, until=None, parent=None):
        ref = packet.ref
        sources = source_set(packet.sources, SourceRevision(ref.source_id, ref.epoch))
        self._packet(ref, packet.sha256, sources, packet.cache_key)
        if packet.expires_ns is not None:
            remaining_ms = (packet.expires_ns - int(self.now() * 1_000_000_000)) // 1_000_000
            expires_ms = min(expires_ms, self.wall_ms() + remaining_ms)
        if parent is None and not self.access.may_push(ref):
            raise BridgeError("unsolicited event denied")
        return self._new("event", ref.source_id, ref.epoch, expires_ms, ref=ref, parent=parent,
                         digest=packet.sha256, payload=packet.payload, remember=True, until=until, sources=sources,
                         cache_key=packet.cache_key)

    def publish(self, packet: EventPacket, *, ttl_ms: int) -> Frame:
        """B publishes a locally authorized event independently of a focus request."""
        if self.role != "B":
            raise BridgeError("events originate on B")
        with self._lock:
            return self._send_event(packet, self._expires(ttl_ms))

    def _parent(self, h: Header, expected: str, until: float):
        p = self._pending.get(h.in_reply_to)
        if p is None or p.header.kind != expected:
            raise BridgeError("unknown or already consumed parent")
        old = p.header
        if (h.source_id, h.epoch) != (old.source_id, old.epoch) or h.expires_ms > old.expires_ms:
            raise BridgeError("reply changes source, epoch or deadline")
        if expected in ("event", "retract") and h.ref() != old.ref():
            raise BridgeError("reply changes event identity")
        if h.kind == "ready" and (h.sha256 != old.sha256 or h.sources != old.sources or h.cache_key != old.cache_key):
            raise BridgeError("ACK for a different payload")
        pin = p.focus
        if h.kind == "event" and pin:
            allowed = source_set(pin.allowed_sources, SourceRevision(old.source_id, old.epoch))
            if not set(h.sources).issubset(allowed):
                raise BridgeError("reply contains an unrequested source")
        if h.kind == "event" and pin and pin.event_id is not None:
            if h.event_id != pin.event_id or (pin.version is not None and h.version != pin.version):
                raise BridgeError("selected event differs from pinned focus")
        until = min(until, p.until)
        self._check(h.expires_ms, until)
        del self._pending[h.in_reply_to]
        return until

    def _answer_focus(self, h, focus, until):
        weight = self._current_weight()
        if (h.receiver_weight_digest is None) != (weight is None):
            raise BridgeError("different focus identity mode")
        if h.receiver_weight_digest != weight:
            # Two legitimate workers can be in different generations. Never search or return their K/V.
            return self._new("miss", h.source_id, h.epoch, h.expires_ms, parent=h.message_id, until=until)
        if weight is None and (focus.lexical_terms or focus.occurred_range_ms is not None or not focus.cue.strip()
                               or (focus.event_id and focus.version is None)):
            raise BridgeError("structured recall requires a weight-bound peer")
        if focus.version is not None:
            pinned = EventRef(h.source_id, focus.event_id, focus.version, h.epoch)
            with self._lock:
                self._event(pinned)
        allowed = source_set(focus.allowed_sources, SourceRevision(h.source_id, h.epoch))
        with self._lock:
            for grant in allowed:
                self._source(grant.source_id, grant.revision)
        query = dict(request_id=h.message_id, expires_ns=int(until * 1_000_000_000))
        if weight is not None:
            query.update(receiver_weight_digest=h.receiver_weight_digest,
                         lexical_terms=focus.lexical_terms, occurred_range_ms=focus.occurred_range_ms)
        packet = self.index.select(h.source_id, h.epoch, focus, **query)
        with self._lock:
            self._check(h.expires_ms, until)
            self._source(h.source_id, h.epoch)
            self._current_weight()
            if packet is None:
                return self._new("miss", h.source_id, h.epoch, h.expires_ms, parent=h.message_id, until=until)
            ref = packet.ref
            if ref.source_id != h.source_id or ref.epoch != h.epoch:
                raise BridgeError("index returned a different source or epoch")
            if (focus.event_id is not None and ref.event_id != focus.event_id
                    or focus.version is not None and ref.version != focus.version):
                raise BridgeError("index returned a different pinned event")
            sources = source_set(packet.sources, SourceRevision(ref.source_id, ref.epoch))
            if not set(sources).issubset(allowed):
                raise BridgeError("selected event needs an unrequested source")
            return self._send_event(packet, h.expires_ms, until, h.message_id)

    def _accept_event(self, frame, until):
        h = frame.header
        ref = h.ref()
        with self._lock:
            self._packet(ref, h.sha256, h.sources, h.cache_key)
            if h.in_reply_to is not None:
                until = self._parent(h, "focus", until)
            elif not self.access.may_push(ref):
                raise BridgeError("unsolicited event denied")
        # The allocation is private until the fence and the second authority/expiry check.
        handle = self.receiver.stage(ref, frame.payload)
        try:
            with self._lock:
                self._check(h.expires_ms, until)
                self._packet(ref, h.sha256, h.sources, h.cache_key)
                if h.in_reply_to is None and not self.access.may_push(ref):
                    raise BridgeError("push grant changed during staging")
                handle.activate()
                self._packet(ref, h.sha256, h.sources, h.cache_key)
                ack = self._new("ready", h.source_id, h.epoch, h.expires_ms, ref=ref,
                                parent=h.message_id, digest=h.sha256, until=until, sources=h.sources, cache_key=h.cache_key)
                self._active[h.message_id] = ActiveMount(ref, h.expires_ms, until, handle, h.sha256, h.sources, h.cache_key)
                return ack
        except BaseException:
            handle.discard()
            raise

    @contextmanager
    def watch_capture_registration(self, ref, notify):
        """Watch a Core-admitted A capture until its independently signed registration settles."""
        check_ref(ref)
        revoked = threading.Event()
        key = (ref.source_id, ref.epoch, ref.event_id)
        with self._lock:
            self.assert_live()
            self._source(ref.source_id, ref.epoch)
            if (self.role != "A" or self._closed or ref in self._registering
                    or ref.version <= self._withdrawn.get(key, -1)):
                raise BridgeError("capture registration unavailable")
            self._registering[ref] = (revoked, notify)
        try:
            yield revoked
        finally:
            with self._lock:
                self._registering.pop(ref, None)

    def _invalidate(self, ref, *, pending_only=False):
        key = (ref.source_id, ref.epoch, ref.event_id)
        self._withdrawn[key] = max(ref.version, self._withdrawn.get(key, -1))
        observers = [(revoked, notify) for pending, (revoked, notify) in self._registering.items()
                     if (pending.source_id, pending.epoch, pending.event_id) == key and pending.version <= ref.version]
        for revoked, _ in observers:
            revoked.set()
        registered = getattr(self.access, "records", None)
        def matches(r):
            parents = self.access.ancestors(r) if registered is None or r in registered else ()
            records = (r, *parents)
            return any((entry.source_id, entry.epoch, entry.event_id) == key and entry.version <= ref.version
                       for entry in records)
        affected = set() if pending_only else {ref}
        if registered is not None:
            affected.update(r for r in registered if matches(r))
        for mid, p in list(self._pending.items()):
            h = p.header
            if h.kind == "event" and matches(h.ref()):
                del self._pending[mid]
            elif h.kind == "focus" and p.focus.event_id is not None:
                if (p.focus.version is None and (h.source_id, h.epoch, p.focus.event_id) == key
                        or p.focus.version is not None and matches(EventRef(h.source_id, p.focus.event_id, p.focus.version, h.epoch))):
                    del self._pending[mid]
        try:
            if self.index is not None:
                self.index.retract(ref)
            self._discard_revoked(matches, affected, event=ref)
        finally:
            for _, notify in observers:
                notify(ref)

    def _discard_revoked(self, matches, refs, *, event=None, source=None):
        errors = []
        for mid, item in list(self._active.items()):
            if matches(item.ref):
                try:
                    item.handle.discard()
                except Exception as exc:
                    errors.append(exc)
                else:
                    del self._active[mid]
        invalidate = getattr(self.receiver, "invalidate_capture", None)
        revoke = getattr(self.receiver, "retract", None)
        if invalidate is not None or revoke is not None:
            for ref in sorted(refs, key=lambda r: (r.source_id, r.epoch, r.event_id, r.version)):
                try:
                    if invalidate is None:
                        revoke(ref)
                    else:
                        invalidate(ref, event=event, source=source)
                except Exception as exc:
                    errors.append(exc)
        if errors:
            raise ExceptionGroup("device revocation incomplete", errors)

    def _drop_source(self, grant):
        floor = max(self._source_floors.get(grant.source_id, -1), grant.revision)
        self._source_floors[grant.source_id] = floor
        def affected(sources):
            return any(s.source_id == grant.source_id and s.revision <= floor for s in sources)
        registered = getattr(self.access, "records", {})
        refs = {ref for ref, record in registered.items() if affected(record.sources)}
        refs.update(item.ref for item in self._active.values() if affected(item.sources))
        for mid, pend in list(self._pending.items()):
            h = pend.header
            if h.kind == "event" and affected(h.sources):
                del self._pending[mid]
            if h.kind == "focus" and h.source_id == grant.source_id and h.epoch <= floor:
                del self._pending[mid]
        if self.index is not None:
            self.index.withdraw_source(grant)
        self._discard_revoked(refs.__contains__, refs, source=grant)

    def withdraw_source(self, grant: SourceRevision, *, ttl_ms: int) -> Frame:
        with self._lock:
            if not self.access.may_withdraw_source(grant, self.role):
                raise BridgeError("source withdrawal denied")
            self._drop_source(grant)
            return self._new("withdraw", grant.source_id, grant.revision, self._expires(ttl_ms), remember=True)

    def retract(self, ref: EventRef, *, ttl_ms: int) -> Frame:
        check_ref(ref)
        with self._lock:
            if not self.access.may_retract(ref, self.role):
                raise BridgeError("withdrawal authority denied")
            self._invalidate(ref)
            return self._new("retract", ref.source_id, ref.epoch, self._expires(ttl_ms), ref=ref, remember=True)

    def receive(self, frame: Frame) -> Frame | None:
        h = frame.header
        if h.session != self.session or h.direction == self.out_direction:
            raise BridgeError("wrong peer direction or booking session")
        frame.verify()
        with self._lock:
            if h.message_id in self._seen or len(self._seen) >= self.max_messages:
                raise BridgeError("duplicate input or session limit")
            # A structurally valid, integrity-checked delivery consumes its UID even at expiry.
            self._seen.add(h.message_id)
            until = self._deadline(h.expires_ms)
            self._check(h.expires_ms, until)
            if h.kind == "retract":
                ref = h.ref()
                other = "B" if self.role == "A" else "A"
                known = self.access.may_retract(ref, other)
                if not known:
                    policy = getattr(self.access, "permits_pending_retraction", None)
                    if ref not in self._registering or policy is None or not policy(ref, other):
                        raise BridgeError("peer withdrawal authority denied")
                self._invalidate(ref, pending_only=not known)
                return self._new("retracted", h.source_id, h.epoch, h.expires_ms, ref=ref,
                                 parent=h.message_id, until=until)
            if h.kind == "withdraw":
                grant = SourceRevision(h.source_id, h.epoch)
                if not self.access.may_withdraw_source(grant, "B" if self.role == "A" else "A"):
                    raise BridgeError("peer source withdrawal denied")
                self._drop_source(grant)
                return self._new("withdrawn", h.source_id, h.epoch, h.expires_ms, parent=h.message_id, until=until)
            if h.kind == "withdrawn":
                self._parent(h, "withdraw", until)
                return None
            if h.kind == "retracted":
                self._parent(h, "retract", until)
                return None
            self._source(h.source_id, h.epoch)
            if h.kind in ("miss", "ready"):
                if h.kind == "ready":
                    self._packet(h.ref(), h.sha256, h.sources, h.cache_key)
                self._parent(h, "focus" if h.kind == "miss" else "event", until)
                return None
        if h.kind == "focus":
            return self._answer_focus(h, parse_focus(frame.payload), until)
        return self._accept_event(frame, until)

    def check_outgoing(self, frame):
        """Fence a queued datagram again at final transport submission."""
        h = frame.header
        with self._lock:
            if h.session != self.session or h.direction != self.out_direction:
                raise BridgeError("outgoing frame belongs to another endpoint")
            until = self._deadline(h.expires_ms)
            if h.kind in ("focus", "event", "retract", "withdraw"):
                pending = self._pending.get(h.message_id)
                if pending is None or pending.header != h:
                    raise BridgeError("outgoing frame no longer pending")
                until = min(until, pending.until)
            self._check(h.expires_ms, until)
            if h.kind == "retract" and not self.access.may_retract(h.ref(), self.role):
                raise BridgeError("event retraction permission changed before submission")
            if h.kind == "withdraw" and not self.access.may_withdraw_source(SourceRevision(h.source_id, h.epoch), self.role):
                raise BridgeError("source withdrawal permission changed before submission")
            if h.kind in ("event", "ready"):
                self._packet(h.ref(), h.sha256, h.sources, h.cache_key)
                if h.kind == "event" and h.in_reply_to is None and not self.access.may_push(h.ref()):
                    raise BridgeError("push grant changed before transfer")
                if h.kind == "ready" and h.in_reply_to not in self._active:
                    raise BridgeError("mount no longer active at ACK")
            if h.kind in ("focus", "miss"):
                self._source(h.source_id, h.epoch)
            if h.kind == "focus":
                if self._current_weight() != h.receiver_weight_digest:
                    raise BridgeError("queued focus belongs to another weight generation")
                for grant in pending.focus.allowed_sources:
                    self._source(grant.source_id, grant.revision)

    def claim_submission(self, frame):
        """Burn the message before the first durable intent, including an uncertain submission."""
        with self._lock:
            self.check_outgoing(frame)
            mid = frame.header.message_id
            if mid in self._submitted or len(self._submitted) >= self.max_messages:
                raise BridgeError("duplicate outgoing intent or session limit")
            self._submitted[mid] = frame.header

    def submit_claimed(self, frame, submit):
        """Order departure on this session against withdrawal, after slot and journal waits."""
        with self._lock:
            mid = frame.header.message_id
            if self._submitted.get(mid) != frame.header:
                raise BridgeError("unclaimed or consumed transport intent")
            self._submitted[mid] = None
            self.check_outgoing(frame)
            return submit()

    def with_mount(self, event_message_id: str, operation):
        """Fence inference and its result. Call again at actual publication if delivery is deferred."""
        with self._lock:
            item = self._active.get(event_message_id)
            if item is None:
                raise BridgeError("mount unavailable")
            self._check(item.expires_ms, item.until)
            self._packet(item.ref, item.digest, item.sources, item.cache_key)
        result = operation(item.handle)
        with self._lock:
            if self._active.get(event_message_id) is not item:
                raise BridgeError("mount invalidated during consumption")
            self._check(item.expires_ms, item.until)
            self._packet(item.ref, item.digest, item.sources, item.cache_key)
            return result

    def publish_if_current(self, event_message_id, port):
        """The port waits for capacity, then invokes the fence around its nonblocking commit."""
        def commit_now(put_nowait):
            with self._lock:
                item = self._active.get(event_message_id)
                if item is None:
                    raise BridgeError("mount unavailable at publication")
                self._check(item.expires_ms, item.until)
                self._packet(item.ref, item.digest, item.sources, item.cache_key)
                return put_nowait()

        offer = getattr(port, "commit_when_ready", None)
        if not callable(offer):
            raise BridgeError("publication requires a capacity-aware host port")
        return offer(commit_now)

    def release_mount(self, event_message_id):
        """Finish one read without retracting its source or future reads of this event."""
        with self._lock:
            item = self._active.get(event_message_id)
            if item is not None:
                item.handle.discard()
                del self._active[event_message_id]

    def expire(self):
        """Release expired, withdrawn or no-longer-authorized mounts in the owner loop."""
        with self._lock:
            now, wall = self.now(), self.wall_ms() + self.clock_error
            for mid, item in list(self._active.items()):
                try:
                    self._packet(item.ref, item.digest, item.sources, item.cache_key)
                    allowed = True
                except BridgeError:
                    allowed = False
                if self._active.get(mid) is not item:
                    continue  # Weight retirement may have discarded the entire generation.
                if now >= item.until or wall >= item.expires_ms or not allowed:
                    item.handle.discard()
                    del self._active[mid]
            for mid, p in list(self._pending.items()):
                if now >= p.until or wall >= p.header.expires_ms:
                    del self._pending[mid]

    def close(self):
        with self._lock:
            self._closed = True
            self._pending.clear()
            for mid, item in list(self._active.items()):
                item.handle.discard()
                del self._active[mid]
