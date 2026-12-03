"""Per-event retrieval for one authenticated scope and model epoch on the right brain.

The host supplies Core's current source grant and a monotonic clock. Only local
capture or a verified archive can register an Event. A cue or network reply can
resolve an existing entry; neither operation registers evidence.
"""
from dataclasses import dataclass, replace
import hashlib
import json
import math
import struct
import re
from threading import RLock
from time import monotonic_ns
import unicodedata


@dataclass(frozen=True, order=True)
class SourceRevision:
    source: str
    revision: int


_SHA = re.compile(r"[0-9a-f]{64}")
_MAX_INT = 2**53 - 1


def _digest(value):
    return type(value) is str and _SHA.fullmatch(value) is not None


def _uint(value):
    return type(value) is int and 0 <= value <= _MAX_INT


def adapter_config_digest(config_file_sha256, scale, targets):
    """Digest the loaded adapter config, its effective external gain and expanded target paths."""
    if (not _digest(config_file_sha256) or type(scale) not in (int, float)
            or not math.isfinite(scale) or not isinstance(targets, (tuple, list)) or not targets
            or any(not isinstance(t, str) or not re.fullmatch(r"[A-Za-z0-9_.]+", t) for t in targets)
            or len(set(targets)) != len(targets)):
        raise ValueError("unattested adapter application settings")
    record = ["galatea-adapter-application-v1", config_file_sha256,
              struct.pack(">d", float(scale)).hex(), sorted(targets)]
    return hashlib.sha256(json.dumps(record, separators=(",", ":")).encode("ascii")).hexdigest()


def journal_root_digest(journal_id, body_id):
    """Use the same UTF-8 JSON bytes as PerceptualJournal.#rootDigest in Core."""
    if not all(isinstance(x, str) and x for x in (journal_id, body_id)):
        raise ValueError("journal and body identities are required")
    raw = json.dumps(["PERCEPTUAL_JOURNAL_V1", journal_id, body_id], ensure_ascii=False,
                     separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(raw).hexdigest()


def effective_weight_digest(checkpoint_sha256, adapters=()):
    """Bind the attested loaded checkpoint and ordered active adapter weights/configurations.

    The host verifies these digests at activation. Each config digest covers effective
    targets, scale and composition; neither a network header nor a model nickname attests them.
    """
    if not _digest(checkpoint_sha256) or not isinstance(adapters, (tuple, list)):
        raise ValueError("invalid loaded checkpoint or adapter list")
    for entry in adapters:
        if not isinstance(entry, (tuple, list)) or len(entry) != 2 or not all(_digest(v) for v in entry):
            raise ValueError("expected (adapter weights SHA-256, effective config SHA-256)")
    data = json.dumps(["galatea-runtime-weights-v1", checkpoint_sha256, adapters],
                      ensure_ascii=True, separators=(",", ":")).encode("ascii")
    return hashlib.sha256(data).hexdigest()


def loaded_weight_digest(checkpoint_sha256, adapters):
    """Take the worker's ordered activation receipt, including explicit enable states."""
    if not isinstance(adapters, (list, tuple)):
        raise ValueError("expected ordered adapter activation records")
    pairs = []
    for item in adapters:
        if not isinstance(item, dict) or set(item) != {"enabled", "weights_sha256", "config_file_sha256",
                                                       "scale", "targets"} or type(item["enabled"]) is not bool:
            raise ValueError("incomplete adapter activation receipt")
        if not _digest(item["weights_sha256"]):
            raise ValueError("invalid adapter weights digest")
        config = adapter_config_digest(item["config_file_sha256"], item["scale"], item["targets"])
        if item["enabled"]:
            pairs.append((item["weights_sha256"], config))
    return effective_weight_digest(checkpoint_sha256, pairs)


@dataclass(frozen=True)
class EventCacheKey:
    journal_root: str
    event_id: str
    version: int
    journal_seq: int
    weight_digest: str

    def __post_init__(self):
        if (not _digest(self.journal_root) or not isinstance(self.event_id, str) or not self.event_id
                or not _uint(self.version) or not _uint(self.journal_seq) or self.journal_seq == 0
                or not _digest(self.weight_digest)):
            raise ValueError("malformed event cache key")


@dataclass(frozen=True)
class Event:
    name: str
    version: int
    sources: frozenset[SourceRevision]
    cues: frozenset[str]
    digest: str
    expires_ns: int
    parents: frozenset[tuple[str, int]] = frozenset()
    origin: SourceRevision | None = None
    journal_root: str | None = None
    journal_seq: int | None = None
    weight_digest: str | None = None
    occurred_at_ms: int | None = None
    lexical_terms: frozenset[str] = frozenset()


@dataclass(frozen=True)
class Selection:
    epoch: str
    request_id: str
    name: str
    version: int
    digest: str
    expires_ns: int
    sources: frozenset[SourceRevision]
    parents: frozenset[tuple[str, int]]
    cache_key: EventCacheKey | None = None


def _terms(cues):
    if isinstance(cues, str):
        raise ValueError("expected a collection of structured cue fields")
    result = set()
    for cue in cues:
        if not isinstance(cue, str):
            raise ValueError("cue must be text")
        text = unicodedata.normalize("NFKC", cue).casefold().strip()
        if not text:
            raise ValueError("empty cue")
        result.add(text)
    return frozenset(result)


@dataclass(frozen=True, slots=True, eq=False)
class _PairRebuild:
    """Local receipt for one registered two-event capture. Contains no K/V or search text."""
    parent: tuple[str, int]
    parent_source: SourceRevision
    original_digest: str
    metadata_digest: bytes
    expires_ns: int


def _capture_metadata(event):
    origin = event.origin
    fields = [event.journal_root, event.name, event.version, event.journal_seq, event.weight_digest,
              origin.source, origin.revision, event.occurred_at_ms, sorted(event.cues), sorted(event.lexical_terms)]
    return hashlib.sha256(json.dumps(fields, separators=(",", ":")).encode("ascii")).digest()


class EventIndex:
    """Versioned index and revocable reads. K/V bytes stay in the host's bank."""
    def __init__(self, epoch, allows, now=monotonic_ns, *, active_weights=None, journal_root=None):
        if not isinstance(epoch, str) or not epoch:
            raise ValueError("a unique scope and model epoch is required")
        if active_weights is not None and not callable(active_weights):
            raise ValueError("the owner must attest the active checkpoint")
        if (active_weights is None and journal_root is not None) or (active_weights is not None and not _digest(journal_root)):
            raise ValueError("the version-bound index requires the original journal root")
        self._journal_root = journal_root
        self._active_weights = active_weights
        self._loaded = active_weights() if active_weights is not None else None
        if active_weights is not None and not _digest(self._loaded):
            raise ValueError("missing active checkpoint identity")
        self._sequences = {}
        self._retired = False
        self.epoch = epoch
        self.allows = allows
        self.now = now
        self._lock = RLock()
        self._events = {}
        self._heads = {}  # name -> (highest original version, optional trusted rebuild receipt)
        self._revoked = {}
        self._withdrawn_events = set()
        self._installing = set()
        self._reads = {}
        self._seen = set()

    def retire(self):
        """The owner calls this at weight activation. All existing mounts close together."""
        with self._lock:
            self._retired = True
            self._invalidate(set(self._events))

    def _generation_current(self):
        if not self._retired and self._active_weights is not None and self._active_weights() != self._loaded:
            self.retire()
        return not self._retired

    def _current(self, event):
        return (event.expires_ns > self.now()
                and all(ref.revision > self._revoked.get(ref.source, -1)
                        and self.allows(ref) for ref in event.sources))

    def _invalidate(self, names):
        # Remove every local handle before invoking host unmounts. A failing
        # unmount cannot make another now-revoked handle usable.
        drops = []
        for name in names:
            self._events.pop(name, None)
        for key, (selection, unmount) in list(self._reads.items()):
            if selection.name in names:
                del self._reads[key]
                if unmount is not None:
                    drops.append(unmount)
        errors = []
        for drop in drops:
            try:
                drop()
            except Exception as exc:
                errors.append(exc)
        if errors:
            raise ExceptionGroup("host unmount failed", errors)

    def _depending_on(self, name, version):
        ref = (name, version)
        return {e.name for e in self._events.values()
                if (e.name, e.version) == ref or ref in e.parents}

    def retract_event(self, name, version):
        """Invalidate one exact event and its descendants, including late arrivals."""
        if not isinstance(name, str) or not name or type(version) is not int or version < 0:
            raise ValueError("invalid event version")
        with self._lock:
            self._withdrawn_events.add((name, version))
            names = self._depending_on(name, version)
            self._invalidate(names)
            return len(names)

    def prepare_pair_rebuild(self, name, version, *, previous_sha256):
        """Bind a local receipt while both originals of a two-event window are still available."""
        if not isinstance(name, str) or not name or not _uint(version) or not _digest(previous_sha256):
            raise ValueError("expected an exact event revision and original capture digest")
        with self._lock:
            if self._active_weights is None or not self._generation_current():
                raise ValueError("pair rebuild requires a live weight-bound index")
            event = self._events.get(name)
            if (event is None or event.version != version or event.digest != previous_sha256
                    or event.origin is None or len(event.parents) != 1 or not self._current(event)):
                raise ValueError("expected the current, independently pinned two-event capture")
            parent_ref, = event.parents
            parent = self._events.get(parent_ref[0])
            if (parent is None or parent.version != parent_ref[1] or parent.parents or parent.origin is None
                    or parent.sources != {parent.origin} or event.sources != {event.origin, parent.origin}
                    or not self._current(parent) or self._events.get(name) is not event):
                raise ValueError("pair must have two independently authorized originals")
            old = self._heads[name][1]
            if old is None:
                old = _PairRebuild(parent_ref, parent.origin, event.digest, _capture_metadata(event), event.expires_ns)
                self._heads[name] = (version, old)
            return old

    def register(self, event, *, pair_rebuild=None):
        if (type(event) is not Event or not isinstance(event.name, str) or not event.name
                or type(event.version) is not int or event.version < 0
                or type(event.expires_ns) is not int
                or not isinstance(event.sources, frozenset) or not event.sources
                or any(type(r) is not SourceRevision or not isinstance(r.source, str) or not r.source or type(r.revision) is not int
                       or r.revision < 0 for r in event.sources)
                or not isinstance(event.cues, frozenset)
                or not isinstance(event.lexical_terms, frozenset)
                or (event.occurred_at_ms is not None and not _uint(event.occurred_at_ms))
                or (self._active_weights is None and (event.journal_root is not None or event.journal_seq is not None or event.weight_digest is not None))
                or (self._active_weights is not None and (event.journal_root != self._journal_root or
                    not _uint(event.journal_seq) or event.journal_seq == 0 or
                    event.weight_digest != self._loaded))
                or not isinstance(event.digest, str) or len(event.digest) != 64
                or any(c not in "0123456789abcdef" for c in event.digest)):
            raise ValueError("malformed captured event")
        with self._lock:
            if not self._generation_current():
                raise ValueError("retired model generation")
            ref = (event.name, event.version)
            if event.journal_seq is not None and self._sequences.get(event.journal_seq, ref) != ref:
                raise ValueError("journal sequence already identifies another event revision")
            if ref in self._withdrawn_events or not isinstance(event.parents, frozenset):
                raise ValueError("withdrawn event or malformed parents")
            parents = set(event.parents)
            sources = set(event.sources)
            deadline = event.expires_ns
            for name, version in event.parents:
                parent = self._events.get(name)
                if (name == event.name or parent is None or parent.version != version
                        or not self._current(parent)):
                    raise ValueError("unknown, cyclic or expired parent event")
                sources.update(parent.sources)
                parents.update(parent.parents)
                deadline = min(deadline, parent.expires_ns)
            if any(name == event.name for name, _ in parents):
                raise ValueError("an event cannot depend on its own lineage")
            origin = event.origin
            if origin is not None and origin not in event.sources:
                raise ValueError("origin is absent from this event's own source revisions")
            if origin is None and len(event.sources) == 1:
                origin = next(iter(event.sources))
            canonical = replace(event, sources=frozenset(sources), cues=_terms(event.cues),
                                expires_ns=deadline, parents=frozenset(parents), origin=origin,
                                lexical_terms=_terms(event.lexical_terms))
            if not self._current(canonical):
                raise ValueError("capture is expired or lacks its current source grant")
            if pair_rebuild is not None and not self._generation_current():
                raise ValueError("model changed during pair rebuild")
            previous = self._events.get(event.name)
            last_version, receipt = self._heads.get(event.name, (-1, None))
            if pair_rebuild is None:
                if previous == canonical:
                    return
                if event.version <= last_version:
                    raise ValueError("stale or conflicting event revision")
            else:
                if pair_rebuild is not receipt or previous is not None or event.version != last_version:
                    raise ValueError("unknown, consumed or still-live pair capture")
                retired_parent = (receipt.parent in self._withdrawn_events or
                                  receipt.parent_source.revision <= self._revoked.get(receipt.parent_source.source, -1))
                if not retired_parent:
                    raise ValueError("pair predecessor has no explicit withdrawal")
                if (canonical.origin is None or canonical.sources != {canonical.origin} or canonical.parents
                        or canonical.digest == receipt.original_digest or canonical.expires_ns > receipt.expires_ns
                        or _capture_metadata(canonical) != receipt.metadata_digest):
                    raise ValueError("rebuilt capture differs from its authorized surviving original")
                # A host grant callback above can synchronously withdraw the survivor.
                if (self._retired or ref in self._withdrawn_events or
                        canonical.origin.revision <= self._revoked.get(canonical.origin.source, -1)):
                    raise ValueError("surviving original was withdrawn during registration")
            if previous is not None and event.journal_seq is not None and event.journal_seq <= previous.journal_seq:
                raise ValueError("a new source revision requires a later journal sequence")
            if previous is not None:
                self._invalidate(self._depending_on(previous.name, previous.version))
            self._events[event.name] = canonical
            self._heads[event.name] = (event.version, None)
            if event.journal_seq is not None:
                self._sequences[event.journal_seq] = ref

    def withdraw(self, source):
        """Invalidate this source revision and every entry derived from it."""
        if type(source) is not SourceRevision or not source.source or type(source.revision) is not int or source.revision < 0:
            raise ValueError("invalid withdrawal")
        with self._lock:
            floor = max(source.revision, self._revoked.get(source.source, -1))
            self._revoked[source.source] = floor
            names = {e.name for e in self._events.values()
                     if any(r.source == source.source and r.revision <= floor for r in e.sources)}
            self._invalidate(names)
            return len(names)

    def select(self, request_id, cues, allowed_sources, expires_ns, *, expected=None, origin=None,
               lexical_terms=(), occurred_range_ms=None, receiver_weight_digest=None):
        """Select a unique event. Zero hits or an ambiguous clue yield no evidence."""
        terms = _terms(cues)
        lexical = _terms(lexical_terms)
        if occurred_range_ms is not None:
            if (not isinstance(occurred_range_ms, (tuple, list)) or len(occurred_range_ms) != 2 or
                    not all(_uint(x) for x in occurred_range_ms) or occurred_range_ms[0] >= occurred_range_ms[1]):
                raise ValueError("expected a nonempty half-open UTC millisecond interval")
            occurred_range_ms = tuple(occurred_range_ms)
        if expected is not None and (not isinstance(expected, tuple) or len(expected) != 2 or
                not isinstance(expected[0], str) or not expected[0] or
                (expected[1] is not None and not _uint(expected[1]))):
            raise ValueError("invalid event ID/version filter")
        allowed = frozenset(allowed_sources)
        if (not isinstance(request_id, str) or not request_id or not (terms or lexical or expected or occurred_range_ms)
                or type(expires_ns) is not int or any(type(r) is not SourceRevision for r in allowed)):
            raise ValueError("malformed event query")
        with self._lock:
            if request_id in self._seen:
                raise ValueError("consumed request identity")
            self._seen.add(request_id)
            if not self._generation_current():
                return None
            now = self.now()
            self._invalidate({e.name for e in self._events.values() if not self._current(e)})
            if expires_ns <= now or receiver_weight_digest != self._loaded:
                return None
            choices = [e for e in self._events.values()
                       if (origin is None or e.origin == origin) and terms <= e.cues
                       and lexical <= e.lexical_terms
                       and (expected is None or (e.name == expected[0] and expected[1] in (None, e.version)))
                       and (occurred_range_ms is None or (e.occurred_at_ms is not None and
                            occurred_range_ms[0] <= e.occurred_at_ms < occurred_range_ms[1]))
                       and e.sources <= allowed and self._current(e)]
            if len(choices) != 1:
                return None
            event = choices[0]
            cache_key = None if self._active_weights is None else EventCacheKey(
                event.journal_root, event.name, event.version, event.journal_seq, event.weight_digest)
            s = Selection(self.epoch, request_id, event.name, event.version, event.digest,
                          min(expires_ns, event.expires_ns), event.sources, event.parents, cache_key)
            self._reads[request_id] = s, None
            return s

    def _read(self, selection):
        if not self._generation_current():
            raise ValueError("model changed before using the cached event")
        entry = self._reads.get(selection.request_id)
        if entry is None or entry[0] != selection or selection.epoch != self.epoch:
            raise ValueError("unknown, replaced or withdrawn selection")
        event = self._events.get(selection.name)
        if event is None or not self._current(event):
            self._invalidate({selection.name})
            raise ValueError("source or event expired before use")
        if selection.expires_ns <= self.now():
            self.close(selection)
            raise ValueError("request expired before use")
        return event, entry[1]

    def resolve(self, selection, open_payload):
        """Revalidate the selection after a potentially slow archive read, then consume it once."""
        try:
            with self._lock:
                self._read(selection)
            payload = open_payload()
            with self._lock:
                self._read(selection)
                return payload
        finally:
            self.close(selection)

    def mount(self, selection, verified_digest, install, *, verified_cache_key=None):
        """Install a transport-verified payload once. install returns its host unmount."""
        with self._lock:
            event, mounted = self._read(selection)
            if (mounted is not None or selection.request_id in self._installing or verified_digest != event.digest
                    or verified_cache_key != selection.cache_key):
                raise ValueError("duplicate attachment or wrong verified payload")
            self._installing.add(selection.request_id)
            try:
                drop = install()
                if not callable(drop):
                    raise TypeError("install must return the host unmount operation")
                try:
                    self._read(selection)
                except BaseException:
                    drop()
                    raise
                self._reads[selection.request_id] = selection, drop
            except BaseException:
                self._reads.pop(selection.request_id, None)
                raise
            finally:
                self._installing.discard(selection.request_id)

    def consume(self, selection, use):
        """Fence dispatch to a model or an output with the same source revision."""
        with self._lock:
            _, mounted = self._read(selection)
            if mounted is None:
                raise ValueError("event has not arrived")
            return use()

    def close(self, selection):
        with self._lock:
            entry = self._reads.get(selection.request_id)
            if entry is not None and entry[0] == selection:
                del self._reads[selection.request_id]
                if entry[1] is not None:
                    entry[1]()
