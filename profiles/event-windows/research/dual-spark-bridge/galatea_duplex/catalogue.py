"""Read-only binding between booked capture identities and the live Core authority.

The caller supplies records from the qualified capture manifest. Wire messages cannot
add an entry, extend a grant or change the event dependency graph.
"""
from __future__ import annotations

from dataclasses import dataclass
from types import MappingProxyType
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from event_index import EventCacheKey

from .contracts import EventRef, SourceRevision
from .wire import BridgeError, SHA, check_cache_key, check_ref, source_set


@dataclass(frozen=True, slots=True)
class Capture:
    ref: EventRef
    sha256: str
    sources: tuple[SourceRevision, ...]
    parents: tuple[EventRef, ...] = ()
    cache_key: EventCacheKey | None = None


class CaptureAccess:
    def __init__(self, captures, *, allows_source, allows_event, allows_push,
                 allows_retraction, allows_source_withdrawal):
        records = {}
        for item in captures:
            check_ref(item.ref)
            if item.cache_key is not None:
                check_cache_key(item.cache_key, item.ref)
            primary = SourceRevision(item.ref.source_id, item.ref.epoch)
            if (item.ref in records or not SHA.fullmatch(item.sha256)
                    or item.sources != source_set(item.sources, primary)):
                raise BridgeError("duplicate or malformed qualified capture")
            records[item.ref] = item
        self.records = MappingProxyType(records)
        self._ancestors = {}
        visiting = set()
        def resolve(ref):
            if ref in self._ancestors:
                return self._ancestors[ref]
            if ref in visiting or ref not in records:
                raise BridgeError("cyclic or absent qualified parent")
            visiting.add(ref)
            record = records[ref]
            parents = set()
            for parent in record.parents:
                parents.update(resolve(parent))
                parents.add(parent)
                if not set(records[parent].sources).issubset(record.sources):
                    raise BridgeError("capture omits an ancestor source")
            visiting.remove(ref)
            result = tuple(sorted(parents, key=lambda r: (r.source_id, r.epoch, r.event_id, r.version)))
            self._ancestors[ref] = result
            return result
        for ref in records:
            resolve(ref)
        self.may_read_source = allows_source
        self._allows_event = allows_event
        self._allows_push = allows_push
        self._allows_retraction = allows_retraction
        self._allows_source_withdrawal = allows_source_withdrawal

    def ancestors(self, ref):
        try:
            return self._ancestors[ref]
        except KeyError as exc:
            raise BridgeError("unknown qualified event") from exc

    def may_read_event(self, ref):
        return ref in self.records and self._allows_event(ref)

    def admits_packet(self, ref, digest, sources):
        actual = self.records.get(ref)
        return actual is not None and actual.sha256 == digest and actual.sources == sources

    def may_push(self, ref):
        return ref in self.records and self._allows_push(ref)

    def permits_pending_retraction(self, ref, originating_peer):
        """Origin policy for a capture independently admitted on this receiver."""
        return self._allows_retraction(ref, originating_peer)

    def may_retract(self, ref, originating_peer):
        return ref in self.records and self._allows_retraction(ref, originating_peer)

    def may_withdraw_source(self, source, originating_peer):
        return self._allows_source_withdrawal(source, originating_peer)
