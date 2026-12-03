"""One RAM snapshot for an existing capture owner; no capture or scheduling."""
from dataclasses import dataclass
from threading import Lock


@dataclass(frozen=True)
class Cursor:
    source: str
    source_epoch: str
    clock: str
    sample_seq: int


@dataclass(frozen=True)
class Snapshot:
    source: str
    source_epoch: str
    sample_seq: int
    captured_at: float
    clock: str
    width: int
    height: int
    encoding: str
    pixels: bytes

    @property
    def cursor(self) -> Cursor:
        return Cursor(self.source, self.source_epoch, self.clock, self.sample_seq)


class LatestFrame:
    """Publish swaps an immutable payload reference; decode/inference is external.

    Input identity/time and close events come from the existing single capture
    owner. This fixture does not establish camera consent or map clock domains.
    """
    def __init__(self, *, max_bytes: int):
        if max_bytes < 1:
            raise ValueError("positive RAM capacity required")
        self.max_bytes = max_bytes
        self._lock = Lock()
        self._identity = None
        self._last_identity = None
        self._opened_at = 0.0
        self._latest = None
        self._last_seq = -1

    def open_epoch(self, source: str, source_epoch: str, clock: str, opened_at: float):
        with self._lock:
            identity = (source, source_epoch, clock)
            if identity == self._last_identity:
                raise ValueError("a capture reopen must have a new epoch")
            self._identity = identity
            self._last_identity = identity
            self._opened_at = opened_at
            self._latest = None
            self._last_seq = -1

    def publish(self, snapshot: Snapshot) -> bool:
        if type(snapshot.pixels) is not bytes or len(snapshot.pixels) > self.max_bytes:
            raise ValueError("a bounded immutable byte payload is required")
        with self._lock:
            if (snapshot.source, snapshot.source_epoch, snapshot.clock) != self._identity:
                return False
            if snapshot.captured_at < self._opened_at or snapshot.sample_seq <= self._last_seq:
                return False
            self._latest = snapshot
            self._last_seq = snapshot.sample_seq
            return True

    def take_after(self, cursor: Cursor | None) -> Snapshot | None:
        with self._lock:
            result = self._latest
            if result is None:
                return None
            if cursor is None or (cursor.source, cursor.source_epoch, cursor.clock) != self._identity:
                return result
            return result if result.sample_seq > cursor.sample_seq else None

    def result_still_usable(self, snapshot: Snapshot, *, now: float, max_age: float) -> bool:
        with self._lock:
            return ((snapshot.source, snapshot.source_epoch, snapshot.clock) == self._identity
                    and snapshot.captured_at >= self._opened_at
                    and 0 <= now-snapshot.captured_at <= max_age)

    def close(self):
        with self._lock:
            self._identity = None
            self._latest = None
            self._last_seq = -1
