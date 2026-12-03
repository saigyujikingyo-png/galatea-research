"""Length-delimited messages shared by the CPU and registered-buffer transports."""
from __future__ import annotations

import hashlib
import json
import math
import re
import struct
from dataclasses import asdict, dataclass, fields

from .contracts import EventRef, Focus, SourceRevision

PREFIX = struct.Struct("!4sIQ")
MAGIC = b"GDB1"
MAX_HEADER = 4096
MAX_FOCUS = 4096
MAX_BODY = 192 * 1024 * 1024
MAX_FRAME = PREFIX.size + MAX_HEADER + MAX_BODY
TOKEN = re.compile(r"[a-zA-Z0-9_.:@-]{1,160}\Z")
SHA = re.compile(r"[a-f0-9]{64}\Z")
ROLES = {"focus": "L2R", "event": "R2L", "miss": "R2L", "ready": "L2R"}


class BridgeError(ValueError):
    """The request cannot be accepted or published."""


def _object(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise BridgeError("duplicate JSON field")
        result[key] = value
    return result


def _json_object(raw):
    try:
        value = json.loads(bytes(raw).decode("utf-8"), object_pairs_hook=_object)
    except (ValueError, UnicodeError, RecursionError) as exc:
        raise BridgeError("invalid JSON object") from exc
    if not isinstance(value, dict):
        raise BridgeError("expected a JSON object")
    return value


def _dump(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False,
                      allow_nan=False).encode("utf-8")


def _token(value):
    return isinstance(value, str) and TOKEN.fullmatch(value) is not None


def _integer(value):
    return type(value) is int and 0 <= value <= 2**53 - 1


def check_ref(ref: EventRef):
    if (not _token(ref.source_id) or not _token(ref.event_id)
            or not _integer(ref.version) or not _integer(ref.epoch)):
        raise BridgeError("invalid event identity")


def sources_from_json(raw):
    if not isinstance(raw, list) or len(raw) > 32:
        raise BridgeError("invalid source list")
    result = []
    for item in raw:
        if not isinstance(item, dict) or set(item) != {"source_id", "revision"}:
            raise BridgeError("invalid source revision fields")
        ref = SourceRevision(**item)
        if not _token(ref.source_id) or not _integer(ref.revision):
            raise BridgeError("invalid source revision")
        result.append(ref)
    if result != sorted(set(result)):
        raise BridgeError("noncanonical or repeated source revision")
    return tuple(result)


def source_set(sources, primary):
    if not isinstance(sources, tuple) or len(sources) > 32:
        raise BridgeError("invalid source closure")
    for source in sources:
        if type(source) is not SourceRevision or not _token(source.source_id) or not _integer(source.revision):
            raise BridgeError("invalid source revision")
    result = tuple(sorted(set(sources) | {primary}))
    if len(result) > 32:
        raise BridgeError("source closure too large")
    return result


def focus_bytes(focus: Focus) -> bytes:
    if not isinstance(focus.cue, str) or not focus.cue.strip() or len(focus.cue) > 1024:
        raise BridgeError("invalid focus cue")
    if (focus.event_id is None) != (focus.version is None):
        raise BridgeError("a pinned focus needs an event and version")
    if focus.event_id is not None and (not _token(focus.event_id) or not _integer(focus.version)):
        raise BridgeError("invalid pinned focus")
    if focus.gaze is not None:
        if not isinstance(focus.gaze, (tuple, list)) or len(focus.gaze) != 3:
            raise BridgeError("invalid gaze")
        for value, (lo, hi) in zip(focus.gaze, ((0, 1), (0, 1), (1, 8))):
            if type(value) not in (int, float) or not math.isfinite(value) or not lo <= value <= hi:
                raise BridgeError("gaze outside registered bounds")
    record = asdict(focus)
    sources_from_json(list(record["allowed_sources"]))
    raw = _dump(record)
    if len(raw) > MAX_FOCUS:
        raise BridgeError("focus too large")
    return raw


def parse_focus(raw) -> Focus:
    if not 0 < len(raw) <= MAX_FOCUS:
        raise BridgeError("focus length out of range")
    obj = _json_object(raw)
    if set(obj) != {"cue", "gaze", "event_id", "version", "allowed_sources"}:
        raise BridgeError("unexpected focus fields")
    obj["allowed_sources"] = sources_from_json(obj["allowed_sources"])
    focus = Focus(**obj)
    focus_bytes(focus)
    if focus.gaze is not None:
        focus = Focus(focus.cue, tuple(focus.gaze), focus.event_id, focus.version, focus.allowed_sources)
    return focus


@dataclass(frozen=True, slots=True)
class Header:
    kind: str
    direction: str
    session: str
    message_id: str
    in_reply_to: str | None
    source_id: str
    epoch: int
    event_id: str | None
    version: int | None
    expires_ms: int
    sha256: str | None
    sources: tuple[SourceRevision, ...] = ()

    def ref(self):
        if self.event_id is None or self.version is None:
            raise BridgeError("missing event identity")
        return EventRef(self.source_id, self.event_id, self.version, self.epoch)

    def validate(self, length: int):
        if (self.kind not in (*ROLES, "retract", "retracted", "withdraw", "withdrawn")
                or self.direction not in ("L2R", "R2L")
                or ROLES.get(self.kind, self.direction) != self.direction):
            raise BridgeError("kind/direction mismatch")
        if not all(_token(s) for s in (self.session, self.message_id, self.source_id)):
            raise BridgeError("invalid session, request or source")
        if not _integer(self.epoch) or not _integer(self.expires_ms) or not self.expires_ms:
            raise BridgeError("invalid epoch or expiration")
        if self.in_reply_to is not None and (not _token(self.in_reply_to)
                                             or self.in_reply_to == self.message_id):
            raise BridgeError("invalid reply identity")
        if self.kind in ("miss", "ready", "retracted", "withdrawn") and self.in_reply_to is None:
            raise BridgeError("reply requires its parent")
        if self.kind in ("focus", "retract", "withdraw") and self.in_reply_to is not None:
            raise BridgeError("unexpected reply parent")
        if self.kind in ("event", "ready", "retract", "retracted"):
            check_ref(self.ref())
        elif self.event_id is not None or self.version is not None:
            raise BridgeError("unexpected event identity on control")
        if self.kind in ("event", "ready"):
            primary = SourceRevision(self.source_id, self.epoch)
            if self.sources != source_set(self.sources, primary):
                raise BridgeError("incomplete event source closure")
        elif self.sources:
            raise BridgeError("unexpected source closure")
        if self.kind in ("focus", "event", "ready"):
            if not isinstance(self.sha256, str) or not SHA.fullmatch(self.sha256):
                raise BridgeError("missing content digest")
        elif self.sha256 is not None:
            raise BridgeError("unexpected content digest")
        if self.kind == "focus" and not 0 < length <= MAX_FOCUS:
            raise BridgeError("invalid focus length")
        if self.kind == "event" and not 0 < length <= MAX_BODY:
            raise BridgeError("invalid event length")
        if self.kind not in ("focus", "event") and length:
            raise BridgeError("unexpected control payload")


_HEADER_FIELDS = {f.name for f in fields(Header)}


def frame_sizes(prefix):
    if len(prefix) != PREFIX.size:
        raise BridgeError("truncated prefix")
    magic, header_size, body_size = PREFIX.unpack(prefix)
    if magic != MAGIC or not 0 < header_size <= MAX_HEADER or body_size > MAX_BODY:
        raise BridgeError("invalid frame prefix")
    return header_size, body_size


@dataclass(frozen=True, slots=True)
class Frame:
    header: Header
    payload: memoryview = memoryview(b"")

    def parts(self):
        payload = memoryview(self.payload).cast("B")
        self.header.validate(len(payload))
        raw = _dump(asdict(self.header))
        if len(raw) > MAX_HEADER:
            raise BridgeError("header too large")
        return PREFIX.pack(MAGIC, len(raw), len(payload)), raw, payload

    def write_into(self, buffer) -> int:
        dest = memoryview(buffer).cast("B")
        parts = self.parts()
        size = sum(len(part) for part in parts)
        if dest.readonly or len(dest) < size:
            raise BridgeError("registered slot too small or read-only")
        offset = 0
        for part in parts:
            dest[offset:offset+len(part)] = part
            offset += len(part)
        return size

    def verify(self):
        self.header.validate(self.payload.nbytes)
        if self.header.kind in ("focus", "event") and hashlib.sha256(self.payload).hexdigest() != self.header.sha256:
            raise BridgeError("payload digest mismatch")

    @staticmethod
    def parse_header(header_bytes, body_length):
        if not 0 < len(header_bytes) <= MAX_HEADER:
            raise BridgeError("header length out of range")
        obj = _json_object(header_bytes)
        if set(obj) != _HEADER_FIELDS:
            raise BridgeError("unexpected envelope fields")
        obj["sources"] = sources_from_json(obj["sources"])
        header = Header(**obj)
        try:
            header.validate(body_length)
        except (TypeError, AttributeError) as exc:
            raise BridgeError("invalid envelope types") from exc
        return header

    @classmethod
    def from_parts(cls, header_bytes, payload):
        view = memoryview(payload).cast("B").toreadonly()
        return cls(cls.parse_header(header_bytes, len(view)), view)

    @classmethod
    def from_buffer(cls, buffer):
        data = memoryview(buffer).cast("B")
        hlen, blen = frame_sizes(data[:PREFIX.size])
        split = PREFIX.size + hlen
        if len(data) != split + blen:
            raise BridgeError("truncated frame or trailing data")
        return cls.from_parts(data[PREFIX.size:split], data[split:])
