"""B-side adapter from the authenticated Galatea bridge to the per-event archive."""
from dataclasses import replace
import hashlib
import json
from time import monotonic_ns

from galatea_duplex.contracts import EventPacket, EventRef, SourceRevision
from galatea_duplex.wire import BridgeError, MAX_BODY, check_ref, focus_bytes, source_set
from event_index import Event, EventCacheKey, EventIndex, SourceRevision as LocalSource


def _key(ref):
    # Event IDs are namespaced by origin and epoch; separator characters in legitimate
    # IDs cannot alias a record from another grant.
    check_ref(ref)
    return _name(ref.source_id, ref.epoch, ref.event_id)


def _name(source_id, epoch, event_id):
    return json.dumps([source_id, epoch, event_id], separators=(",", ":"))


def _local(grant):
    return LocalSource(grant.source_id, grant.revision)


class ArchiveIndex:
    """B registers only independently attested captures; network queries cannot create one.

    In a weight-bound session read_payload(ref, cache_key) returns the stored EventPacket
    with its own capture key. The original booked interface uses read_payload(ref) -> bytes.
    """
    def __init__(self, session, allows_source, read_payload, *, now_ns=monotonic_ns,
                 active_weights=None, journal_root=None):
        self._bound = active_weights is not None
        self._index = EventIndex(session, lambda r: allows_source(SourceRevision(r.source, r.revision)),
                                 now_ns, active_weights=active_weights, journal_root=journal_root)
        self._read_payload = read_payload
        self._now = now_ns

    def prepare_pair_rebuild(self, ref, *, previous_sha256):
        """Trusted capture owner only. Keep the receipt locally with the original pair binding."""
        return self._index.prepare_pair_rebuild(_key(ref), ref.version, previous_sha256=previous_sha256)

    def register_capture(self, ref, *, sha256, cues, sources, expires_ns, parents=(),
                         cache_key=None, occurred_at_ms=None, lexical_terms=(), pair_rebuild=None):
        """Trusted receiver of captured metadata. This entry is never called by a focus handler."""
        name = _key(ref)
        primary = SourceRevision(ref.source_id, ref.epoch)
        closure = frozenset(_local(g) for g in source_set(sources, primary))
        lineage = frozenset((_key(p), p.version) for p in parents)
        if self._bound:
            if (type(cache_key) is not EventCacheKey or cache_key.event_id != ref.event_id
                    or cache_key.version != ref.version):
                raise BridgeError("capture control needs the exact journal and weight key")
        elif cache_key is not None:
            raise BridgeError("a legacy session cannot register a version-bound capture")
        event = Event(name, ref.version, closure, frozenset(cues), sha256, expires_ns, lineage, _local(primary),
                      journal_root=cache_key.journal_root if self._bound else None,
                      journal_seq=cache_key.journal_seq if self._bound else None,
                      weight_digest=cache_key.weight_digest if self._bound else None,
                      occurred_at_ms=occurred_at_ms, lexical_terms=frozenset(lexical_terms))
        self._index.register(event, pair_rebuild=pair_rebuild)

    def select(self, source_id, epoch, focus, *, request_id, expires_ns,
               receiver_weight_digest=None, lexical_terms=None, occurred_range_ms=None):
        focus_bytes(focus)
        primary = SourceRevision(source_id, epoch)
        grants = source_set(focus.allowed_sources, primary)
        expected = None
        if focus.event_id is not None:
            expected = (_name(source_id, epoch, focus.event_id), focus.version)
        lexical = tuple(getattr(focus, "lexical_terms", ()))
        period = getattr(focus, "occurred_range_ms", None)
        if ((lexical_terms is not None and tuple(lexical_terms) != lexical)
                or (occurred_range_ms is not None and (period is None or tuple(occurred_range_ms) != tuple(period)))):
            raise BridgeError("query arguments differ from the authorized focus")
        selected = self._index.select(request_id, [focus.cue] if focus.cue.strip() else (), map(_local, grants),
                                      expires_ns, expected=expected, origin=_local(primary),
                                      lexical_terms=lexical, occurred_range_ms=period,
                                      receiver_weight_digest=receiver_weight_digest)
        if selected is None:
            return None
        source, event_epoch, name = json.loads(selected.name)
        ref = EventRef(source, name, selected.version, event_epoch)

        cache_key = replace(selected.cache_key, event_id=ref.event_id) if self._bound else None

        def read_verified():
            until = selected.expires_ns
            if self._bound:
                packet = self._read_payload(ref, cache_key)
                if packet is None:
                    return None
                if (not isinstance(packet, EventPacket) or packet.ref != ref
                        or packet.cache_key != cache_key or packet.sha256 != selected.digest):
                    raise BridgeError("bank returned a packet from a different capture")
                if frozenset(_local(s) for s in source_set(packet.sources, primary)) != selected.sources:
                    raise BridgeError("cached payload has a different source closure")
                if packet.expires_ns is not None:
                    if type(packet.expires_ns) is not int:
                        raise BridgeError("invalid native packet deadline")
                    until = min(until, packet.expires_ns)
                raw = packet.payload
            else:
                raw = self._read_payload(ref)
            if raw is None:
                return None
            if not isinstance(raw, (bytes, bytearray, memoryview)):
                raise BridgeError("archive payload must be a byte buffer")
            view = memoryview(raw)
            if not 0 < view.nbytes <= MAX_BODY:
                raise BridgeError("archive payload has invalid length")
            if not view.c_contiguous or not isinstance(view.obj, bytes):
                view = memoryview(bytes(view))
            view = view.cast("B").toreadonly()
            if hashlib.sha256(view).hexdigest() != selected.digest:
                raise BridgeError("archive bytes differ from trusted capture")
            return view, until

        opened = self._index.resolve(selected, read_verified)
        if opened is None:
            return None
        payload, until = opened
        if until <= self._now():
            return None
        closure = tuple(sorted(SourceRevision(r.source, r.revision) for r in selected.sources))
        if self._bound:
            return EventPacket(ref, payload, selected.digest, closure, until, cache_key=cache_key)
        return EventPacket(ref, payload, selected.digest, closure, until)

    def retire(self):
        self._index.retire()

    def retract(self, ref):
        self._index.retract_event(_key(ref), ref.version)

    def withdraw_source(self, source):
        self._index.withdraw(_local(source))
