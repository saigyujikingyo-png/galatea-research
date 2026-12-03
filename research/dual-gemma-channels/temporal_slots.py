"""An in-memory event ring for the optional fast/slow B receiver.

The fast horizon uses the Core's physical observation sequence (gaps stay gaps).
A preselected slow landmark can occupy each time bucket. Deleting one leaves a
hole. A later arrival never 'promotes' an unregistered event into that bucket.
"""
from dataclasses import dataclass

import torch

from campaign_slots import SlotExchange, SlotRead, prepare_publication
from pilot_worker import tensor_sha


@dataclass(frozen=True)
class _Member:
    ordinal: int
    slow_tick: int | None
    entry: tuple
    input_sha256: str | None

    @property
    def handle(self):
        return self.entry[0]


@dataclass(frozen=True)
class TemporalRead(SlotRead):
    sampled_ns: int


@dataclass(frozen=True)
class _Composite:
    version: int
    sha256: str
    lags: tuple
    groups: tuple
    rms: float
    variance: float

    @property
    def members(self):
        return tuple(h for _, handles in self.groups for h in handles)


class TemporalSlots(SlotExchange):
    """A single session, single clock, two read banks and Core-issued grants.

    One incoming event is an eight-slot wire. The newest eligible short-term
    event contributes its original eight rows. Each nonempty slow time band
    contributes eight rows averaged in fixed source order, rounded once.
    """
    def __init__(self, session, width, *, clock_domain, slots=16, horizon=16, fast_recent=None, tick_ns=10_000_000_000):
        if not session or not clock_domain or slots not in (16, 32):
            raise ValueError("expected one session, one clock domain and 16 or 32 output slots")
        if any(type(v) is not int or v <= 0 for v in (width, horizon, tick_ns)):
            raise ValueError("invalid ring geometry")
        fast_recent = horizon if fast_recent is None else fast_recent
        if type(fast_recent) is not int or not 1 <= fast_recent <= horizon:
            raise ValueError("fast window exceeds the registered total event budget")
        super().__init__(width, capacity=slots)
        self.session = session
        self.clock_domain = clock_domain
        self.horizon = horizon
        self.fast_recent = fast_recent
        self.landmark_ticks = horizon - fast_recent
        self.tick_ns = tick_ns
        self.slow_bands = slots // 8 - 1
        self.events = {}
        self.ordinal = -1
        self.clock_ns = -1
        self.generation = 0
        self.uses = {}
        self.superseded = set()
        self.poisoned = set()

    def _advance_locked(self, now, ordinal=None):
        if type(now) is not int or now < 0 or now < self.clock_ns:
            raise ValueError("time must advance within the registered Core clock")
        self.clock_ns = now
        if ordinal is not None:
            self.ordinal = max(self.ordinal, ordinal)
        cutoff = now // self.tick_ns - self.landmark_ticks + 1
        for event, member in tuple(self.events.items()):
            outside = member.ordinal <= self.ordinal - self.fast_recent
            if member.handle.expires_ns <= now or (outside and (member.slow_tick is None or member.slow_tick < cutoff)):
                del self.events[event]
        self._discard_invalid_banks()

    def advance(self, ordinal, now_ns, *, clock_domain):
        """Advance the physical observation horizon even when a sample is missing."""
        if clock_domain != self.clock_domain or type(ordinal) is not int or ordinal < 0:
            raise ValueError("invalid observation sequence or clock")
        with self.lock:
            self._advance_locked(now_ns, ordinal)

    def publish(self, handle, payload, *, ordinal, slow_landmark, grant, now_ns, clock_domain, input_sha256=None):
        if handle.request_uid is not None or handle.prompt_ids_sha256 is not None:
            return "REQUEST_SCOPED_SENDER"
        if input_sha256 is not None and (not isinstance(input_sha256, str) or len(input_sha256) != 64
                                         or any(c not in "0123456789abcdef" for c in input_sha256)):
            raise ValueError("invalid source digest")
        if handle.session != self.session or clock_domain != self.clock_domain:
            return "DENIED"
        if type(ordinal) is not int or ordinal < 0 or type(slow_landmark) is not bool:
            raise ValueError("invalid observation or preselected landmark")
        if any(type(t) is not int or t < 0 for t in (handle.visible_ns, handle.expires_ns, now_ns)):
            raise ValueError("invalid event time")
        if (grant.session != self.session or handle.source not in grant.allowed_sources
                or handle.encoder != grant.encoder or handle.sender != grant.sender
                or (handle.third_party and not grant.third_party_allowed) or not any(grant.caps)):
            return "DENIED"
        if not handle.visible_ns <= now_ns < handle.expires_ns:
            return "OUTSIDE_WINDOW"
        entry = prepare_publication(handle, payload, self.width, None)
        with self.lock:
            self._advance_locked(now_ns)
            if entry is None:
                if handle.version > self.sequence and (self.session, handle.event) not in self.revoked:
                    self._detach_locked()
                    self.sequence = handle.version
                return "INVALID_PAYLOAD"
            reason = self._reason(entry, grant, now_ns)
            if reason != "ALLOWED":
                return reason
            tick = handle.visible_ns // self.tick_ns if slow_landmark else None
            previous = self.events.get(handle.event)
            if previous is not None and previous.handle == handle:
                if (previous.ordinal, previous.slow_tick, previous.input_sha256) != (ordinal, tick, input_sha256):
                    raise ValueError("event replay changed its time placement")
                return "UNCHANGED"
            if handle.version <= self.sequence or (self.session, handle.event) in self.revoked:
                return "STALE_OR_REVOKED"
            if previous is not None and (previous.ordinal, previous.slow_tick) != (ordinal, tick):
                raise ValueError("a revision must keep its registered observation and landmark")
            if any(m.handle.event != handle.event and
                   (m.ordinal == ordinal or (tick is not None and m.slow_tick == tick)) for m in self.events.values()):
                raise ValueError("an observation or slow landmark already belongs to another event")
            if ordinal <= self.ordinal - self.fast_recent and (tick is None or tick <= now_ns // self.tick_ns - self.landmark_ticks):
                return "OUTSIDE_HORIZON"
            self._advance_locked(now_ns, ordinal)
            self.events[handle.event] = _Member(ordinal, tick, entry, input_sha256)
            self.superseded.update(h for h, _, _ in self.uses if h.event == handle.event and h != handle)
            self.sequence = handle.version
            self._discard_invalid_banks()
            return "PUBLISHED"

    def publish_sender(self, deployed, right, *, version, source, visible_ns, expires_ns, third_party, ordinal,
                       slow_landmark, grant, now_ns, clock_domain, uid=None, prompt=None, ids=None, embedding=None):
        """Receive a real sender publication under the same Core grant as the eventual B read."""
        if deployed.module.options.question_selector:
            return {"status":"REQUEST_SCOPED_SENDER"}
        if (clock_domain != self.clock_domain or grant.session != self.session or right.encoder != grant.encoder
                or source not in grant.allowed_sources or (third_party and not grant.third_party_allowed)
                or not any(grant.caps) or not visible_ns <= now_ns < expires_ns):
            return {"status": "DENIED"}
        if deployed.request_revision(uid, prompt, ids) != grant.sender:
            return {"status": "WRONG_REVISION"}
        handle, wire, evidence = deployed.build_publication(right, session=self.session, version=version,
            source=source, visible_ns=visible_ns, expires_ns=expires_ns, third_party=third_party,
            uid=uid, prompt=prompt, ids=ids, embedding=embedding)
        status = self.publish(handle, wire, ordinal=ordinal, slow_landmark=slow_landmark, grant=grant,
                              now_ns=now_ns, clock_domain=clock_domain, input_sha256=evidence["source_sha256"])
        return {"status":status, "handle":handle, **evidence}

    def publish_projected(self, origin, projector_source_sha256, handle, payload, *, ordinal, slow_landmark, grant, now_ns):
        """Join a trusted Edge projector's actual input receipt to its BF16 output before admission."""
        if (not isinstance(projector_source_sha256, str) or origin["coreClock"] != self.clock_domain or (origin["session"], origin["event"], origin["source"])
                != (handle.session, handle.event, handle.source) or origin["sourceSha256"] != projector_source_sha256
                or handle.visible_ns < int(origin["visibleNs"]) or handle.expires_ns > int(origin["expiresNs"])):
            raise ValueError("projector used another registered source, clock or lifetime")
        return self.publish(handle, payload, ordinal=ordinal, slow_landmark=slow_landmark, grant=grant,
                            now_ns=now_ns, clock_domain=origin["coreClock"], input_sha256=projector_source_sha256)

    def _groups(self, grant, now):
        return self.groups_at((m for m in self.events.values() if self._reason(m.entry, grant, now) == "ALLOWED"),
                              self.ordinal, now)

    def groups_at(self, members, ordinal, now_ns):
        """Pick bands from the candidates known at the original read boundary."""
        tick = now_ns // self.tick_ns
        members = sorted(members, key=lambda m: m.ordinal)
        fast = next((m for m in reversed(members) if m.ordinal > ordinal - self.fast_recent), None)
        groups = [(0, (fast,))] if fast is not None else []
        bands = [[] for _ in range(self.slow_bands)]
        for m in members:
            if m is fast or m.slow_tick is None:
                continue
            age = tick - m.slow_tick
            if 0 <= age < self.horizon:
                bands[age * self.slow_bands // self.horizon].append(m)
        for band in bands:
            if band:
                # Fast uses phase zero. Slow uses one plus average age in registered ticks.
                lag = 1 + sum(tick - m.slow_tick for m in band) // len(band)
                groups.append((lag, tuple(band)))
        return groups

    def acquire(self, grant, now_ns, *, uid=None, prompt_ids_sha256=None):
        if prompt_ids_sha256 is not None:
            return None, None, "REQUEST_SCOPED_SENDER"
        with self.lock:
            if grant.session != self.session:
                return None, None, "DENIED"
            self._advance_locked(now_ns)
            groups = self._groups(grant, now_ns)
            if not groups:
                return None, None, "NO_ELIGIBLE_EVENT"
            origin = tuple((lag, tuple(m.handle for m in members)) for lag, members in groups)
            cached = next((i for i, bank in enumerate(self.buffers)
                           if bank is not None and i not in self.poisoned and bank[0].groups == origin), None)
            if cached is None:
                busy = set(self.readers.values())
                target = next((i for i in sorted((0, 1), key=lambda i: i == self.current) if i not in busy), None)
                if target is None:
                    return None, None, "BUSY"
                parts = []
                for _, band in groups:
                    if len(band) == 1:
                        parts.append(band[0].entry[1])
                    else:
                        total = torch.zeros_like(band[0].entry[1], dtype=torch.float32)
                        for member in band:
                            total.add_(member.entry[1].float())
                        parts.append((total / len(band)).bfloat16())
                data = torch.cat(parts, dim=1)
                self.generation += 1
                lags = tuple(lag for lag, _ in groups for _ in range(8))
                values = data.float()
                composite = _Composite(self.generation, tensor_sha(data), lags, origin,
                                       values.square().mean().sqrt().item(), values.var(unbiased=False).item())
                self.buffers[target] = (composite, data)
                self.poisoned.discard(target)
                cached = target
            self.current = cached
            composite, data = self.buffers[cached]
            if self._outside_range(composite, grant):
                return None, None, "OUTSIDE_REGISTERED_RANGE"
            self.next_ticket += 1
            self.readers[self.next_ticket] = cached
            read = TemporalRead(self.identity, self.epoch, composite, cached, self.next_ticket, now_ns)
            return read, data, "ALLOWED"

    def finish(self, read, grant, now_ns, uid, physical, *, completed):
        with self.lock:
            if read.exchange is not self.identity:
                raise ValueError("foreign read ticket")
            if read.epoch != self.epoch:
                return {"commit": False, "reason": "ABORTED_OR_DISCONNECTED"}
            index = self._release_locked(read)
            if grant.session != self.session:
                self._discard_invalid_banks()
                return {"commit": False, "reason": "DENIED"}
            self._advance_locked(now_ns)
            if not completed:
                return {"commit": False, "reason": "ABORTED_OR_DISCONNECTED"}
            handles = tuple(read.handle.members)
            for handle in handles:
                member = self.events.get(handle.event)
                if member is None or member.handle != handle or self._reason(member.entry, grant, now_ns) != "ALLOWED":
                    return {"commit": False, "reason": "CONTRIBUTOR_CHANGED"}
            if self._outside_range(read.handle, grant):
                return {"commit": False, "reason": "OUTSIDE_REGISTERED_RANGE"}
            if tuple(physical["caps"]) != tuple(grant.caps) or tuple(physical.get("slot_lags", ())) != read.handle.lags:
                return {"commit": False, "reason": "POLICY_OR_AGE_CHANGED"}
            if (index in self.poisoned or physical["stock"] or physical["wire_sha256"] != read.handle.sha256
                    or self.buffers[index] is None or tensor_sha(self.buffers[index][1]) != read.handle.sha256):
                if self.buffers[index] is not None:
                    self.poisoned.add(index)
                self._discard_invalid_banks()
                return {"commit": False, "reason": "WRONG_CONSUMED_PAYLOAD"}
            first, last = physical["first_affected"], physical["read_position"]
            if not uid or type(first) is not int or type(last) is not int or not 0 <= first <= last:
                raise ValueError("invalid actual consumption cursor")
            for handle in handles:
                key = (self.session, handle.event, uid)
                self.earliest[key] = min(first, self.earliest.get(key, first))
                key = (handle, uid, tuple(grant.caps))
                _, _, rms, variance = self.events[handle.event].entry
                prior = self.uses.get(key)
                # Keep the most restrictive observed range for this request and source.
                value = (first, max(rms, read.handle.rms), min(variance, read.handle.variance))
                if prior is not None:
                    value = (min(first, prior[0]), max(value[1], prior[1]), min(value[2], prior[2]))
                self.uses[key] = value
            return {"commit": True, "uid": uid, "session": self.session, "version": read.handle.version,
                    "first_affected": first, "last_read": last, "sha256": read.handle.sha256,
                    "sites": physical["sites"], "caps": physical["caps"], "clock_domain": self.clock_domain,
                    "read_ns": read.sampled_ns, "commit_ns": now_ns,
                    "contributors": [{"event": h.event, "version": h.version, "encoder": h.encoder, "sender": h.sender,
                                      "source": h.source, "visible_ns": h.visible_ns, "expires_ns": h.expires_ns,
                                      "third_party": h.third_party, "input_sha256": self.events[h.event].input_sha256}
                                     for h in handles],
                    "groups": [{"age_code": lag, "events": [(h.event, h.version, h.source) for h in group]}
                               for lag, group in read.handle.groups]}

    @staticmethod
    def _outside_range(composite, grant):
        return ((grant.max_rms is not None and composite.rms > grant.max_rms)
                or (grant.min_variance is not None and composite.variance < grant.min_variance))

    def _discard_invalid_banks(self):
        busy = set(self.readers.values())
        for i, bank in enumerate(self.buffers):
            if bank is None or i in busy:
                continue
            if i in self.poisoned or any(h.event not in self.events or self.events[h.event].handle != h
                                         for h in bank[0].members):
                self.buffers[i] = None
                self.poisoned.discard(i)
                if self.current == i:
                    self.current = None

    def read_at_boundary(self, grant_for, clock, uid, execute):
        """The temporal callback receives (wire, grant, age_codes); verify actual device age codes on commit."""
        return super().read_at_boundary(grant_for, clock, uid, execute, include_lags=True)

    def abort(self, read):
        with self.lock:
            if read.exchange is not self.identity:
                raise ValueError("foreign read ticket")
            if read.epoch != self.epoch:
                return
            self._release_locked(read)
            self._discard_invalid_banks()

    def revoke(self, session, event):
        with self.lock:
            if session != self.session:
                return {}
            self.revoked.add((session, event))
            self.events.pop(event, None)
            self._discard_invalid_banks()
            return {uid: first for (s, e, uid), first in self.earliest.items() if s == session and e == event}

    def rebuild_from(self, grant, now_ns):
        """Return earliest committed positions invalidated by expiry, policy or replacement."""
        with self.lock:
            if grant.session != self.session:
                raise ValueError("a request can reconcile only its own Core session")
            self._advance_locked(now_ns)
            affected = {}
            for (handle, uid, old_caps), (first, rms, variance) in self.uses.items():
                reason = self._reason((handle, None, rms, variance), grant, now_ns)
                if (reason != "ALLOWED" or handle in self.superseded
                        or any(new < old for new, old in zip(grant.caps, old_caps, strict=True))):
                    affected[uid] = min(first, affected.get(uid, first))
            return affected

    def recover_clean_prefix(self, uid, start):
        """Core has discarded this UID's suffix from start. Forget that suffix's successful reads."""
        if not uid or type(start) is not int or start < 0:
            raise ValueError("invalid clean prefix")
        with self.lock:
            for key, value in tuple(self.uses.items()):
                if key[1] == uid and value[0] >= start:
                    del self.uses[key]
            for key in tuple(self.earliest):
                if key[2] == uid and self.earliest[key] >= start:
                    del self.earliest[key]
            self.superseded.intersection_update(h for h, _, _ in self.uses)

    def _detach_locked(self):
        self.superseded.update(h for h, _, _ in self.uses)
        self.events.clear()
        # In-flight callers independently own their tensor reference until they release it.
        # Allocate new banks; no new writer can alias an old reader's storage.
        self.buffers = [None, None]
        self.current = None
        self.readers.clear()
        self.poisoned.clear()
        self.epoch += 1

    def disconnect(self):
        with self.lock:
            self._detach_locked()
