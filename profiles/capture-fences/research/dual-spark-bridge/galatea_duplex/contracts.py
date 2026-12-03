"""Interfaces shared by the event index, the Spark bridge, and the native model."""
from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Protocol

if TYPE_CHECKING:
    from event_index import EventCacheKey


@dataclass(frozen=True, order=True, slots=True)
class SourceRevision:
    source_id: str
    revision: int


@dataclass(frozen=True, slots=True)
class EventRef:
    source_id: str
    event_id: str
    version: int
    epoch: int


@dataclass(frozen=True, slots=True)
class Focus:
    cue: str
    gaze: tuple[float, float, float] | None = None
    event_id: str | None = None
    version: int | None = None
    allowed_sources: tuple[SourceRevision, ...] = ()
    lexical_terms: tuple[str, ...] = ()
    occurred_range_ms: tuple[int, int] | None = None


@dataclass(frozen=True, slots=True)
class EventPacket:
    """Immutable native bytes produced by B. Keep the backing allocation alive through send completion."""
    ref: EventRef
    payload: memoryview
    sha256: str
    sources: tuple[SourceRevision, ...] = ()
    expires_ns: int | None = None
    cache_key: EventCacheKey | None = None


class EventIndex(Protocol):
    def select(self, source_id: str, epoch: int, focus: Focus, *,
               request_id: str, expires_ns: int, receiver_weight_digest: str | None = None,
               lexical_terms: tuple[str, ...] = (), occurred_range_ms: tuple[int, int] | None = None) -> EventPacket | None:
        """Return an allowed, independently encoded event from this source, or a miss."""
        ...

    def retract(self, ref: EventRef) -> None:
        """Remove this event version and its dependent products. Repeated notices are harmless."""
        ...

    def withdraw_source(self, source: SourceRevision) -> None:
        """Remove every event dependent on this source revision or an earlier one."""
        ...


class PreparedMount(Protocol):
    def activate(self) -> None:
        """Publish an already GPU-ready mount at the consumer after the final authority check."""
        ...

    def discard(self) -> None:
        """Invalidate a staged or active mount and its derived views; release after outstanding readers."""
        ...


class NativeReceiver(Protocol):
    def stage(self, ref: EventRef, payload: memoryview) -> PreparedMount:
        """Validate the manifest and complete the device copy/fence before returning an unpublished mount."""
        ...
