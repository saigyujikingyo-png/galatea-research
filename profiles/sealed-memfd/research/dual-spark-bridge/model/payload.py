"""Canonical little-endian BF16 payload for one registered Gemma4 TP1 prefill."""
import hashlib
import json
import struct
import sys
from time import monotonic_ns
from dataclasses import asdict, dataclass

import torch
from galatea_duplex.contracts import EventPacket, EventRef
from galatea_duplex.wire import MAX_BODY

GLOBAL = (6, 12, 18, 24, 30)
ALL = tuple(range(1, 31))
HEADER_LIMIT = 32768
PREFILL_LIMIT = 1024


def require(condition, message):
    if not condition:
        raise ValueError(message)


def sha(raw):
    return hashlib.sha256(raw).hexdigest()


def encoded(obj):
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), allow_nan=False).encode("ascii")


@dataclass(frozen=True)
class Binding:
    """Independent event registration. A has a fresh prefill nonce on each read."""
    ref: EventRef
    donor_nonce: str
    layout: str
    start: int
    end: int

    def __post_init__(self):
        for s in (self.ref.source_id, self.ref.event_id, self.donor_nonce):
            require(type(s) is str and 0 < len(s) <= 256 and s.isascii() and s.isprintable(), "binding identifier")
        require(all(type(x) is int and 0 <= x < 2**63 for x in (self.ref.version, self.ref.epoch)), "version/epoch")
        require(self.layout in ("raw5", "event30"), "unregistered layout")
        require(type(self.start) is type(self.end) is int and 0 < self.start < self.end < PREFILL_LIMIT, "registered interval")

        # Reserve the maximum descriptor area before copying an event.
        body_bytes = (self.end-self.start) * (5*1024*2 if self.layout=="raw5" else (5*1024+25*2048)*4)
        require(body_bytes+4+HEADER_LIMIT <= MAX_BODY, "event exceeds transport limit")

    @property
    def depths(self):
        return GLOBAL if self.layout == "raw5" else ALL

    def segments(self):
        n = self.end - self.start
        for depth in self.depths:
            if self.layout == "raw5":
                yield depth, "raw", (n, 1024)
            else:
                shape = (n, 2, 512) if depth in GLOBAL else (n, 8, 256)
                yield depth, "K", shape
                yield depth, "V", shape


def descriptor(depth, field, shape, offset, digest):
    return dict(layer=depth, field=field, shape=list(shape), dtype="bf16-le", offset=offset,
                nbytes=2 * shape[0] * shape[1] * (shape[2] if len(shape) == 3 else 1), sha256=digest)


def header(binding, entries):
    return encoded(dict(version=1, binding=asdict(binding), segments=entries))


def pack(binding, tensors, costs=None):
    started = monotonic_ns()
    require(sys.byteorder == "little", "unsupported host byte order")
    entries, chunks, offset = [], [], 0
    for (depth, field, shape), (observed_depth, observed_field, tensor) in zip(binding.segments(), tensors, strict=True):
        require((depth, field) == (observed_depth, observed_field), "capture order")
        require(tensor.dtype == torch.bfloat16 and tensor.layout == torch.strided and tuple(tensor.shape) == shape, "capture geometry")
        raw = memoryview(tensor.detach().to("cpu").contiguous().view(torch.uint8).numpy()).cast("B")
        entries.append(descriptor(depth, field, shape, offset, sha(raw)))
        chunks.append(raw)
        offset += len(raw)
    h = header(binding, entries)
    require(len(h) <= HEADER_LIMIT, "header limit")
    before_join = monotonic_ns()
    raw = b"".join((struct.pack(">I", len(h)), h, *chunks))
    if costs is not None:
        costs.update(segment_hash_ns=before_join-started, segment_bytes=offset, join_ns=monotonic_ns()-before_join, joined_bytes=len(raw))
    return raw


def verify_segments(binding, payload, expected_sha256, costs):
    """Validate one stable buffer. Return offsets only; no exported views escape."""
    require(sys.byteorder == "little" and len(payload) >= 4, "payload byte order/length")
    hlen, = struct.unpack_from(">I", payload)
    entries = [descriptor(d, f, shape, 0, "") for d, f, shape in binding.segments()]
    size = sum(row["nbytes"] for row in entries)
    body = 4 + hlen
    require(0 < hlen <= HEADER_LIMIT and len(payload) == body + size, "payload extent")
    started = monotonic_ns()
    require(sha(payload) == expected_sha256, "payload SHA")
    hashed = monotonic_ns()
    offset = 0
    with memoryview(payload) as view:
        for row in entries:
            row["offset"] = offset
            end = offset + row["nbytes"]
            with view[body + offset:body + end] as segment:
                row["sha256"] = sha(segment)
            offset = end
        require(view[4:body] == header(binding, entries), "payload binding or segment manifest")
    costs.update(packet_hash_ns=hashed-started, segment_verify_ns=monotonic_ns()-hashed,
                 decoded_bytes=size, segments=entries)
    return body, entries


def unpack(binding, payload, expected_sha256, costs=None):
    """Original pickle decoder owns writable host copies of the segments."""
    require(type(payload) is bytes, "immutable bytes required")
    costs = {} if costs is None else costs
    body, entries = verify_segments(binding, payload, expected_sha256, costs)
    started = monotonic_ns()
    decoded = []
    with memoryview(payload) as buf:
        for row in entries:
            begin = body + row["offset"]
            owned = bytearray(buf[begin:begin + row["nbytes"]])
            tensor = torch.frombuffer(owned, dtype=torch.bfloat16).reshape(row["shape"])
            decoded.append((row["layer"], row["field"], tensor))
    costs["decoded_copy_ns"] = monotonic_ns() - started
    return decoded


def place_verified_body(mapping, body, entries, device):
    """One synchronous fresh copy, including on CPU. BF16 slices start on the aligned target."""
    size = entries[-1]["offset"] + entries[-1]["nbytes"]
    source = torch.frombuffer(mapping.buffer, dtype=torch.uint8, count=size, offset=body)
    try:
        target = source.to(device=device, copy=True, non_blocking=False)
    finally:
        del source
    return [(r["layer"], r["field"],
             target.narrow(0, r["offset"], r["nbytes"]).view(torch.bfloat16).reshape(r["shape"]))
            for r in entries]


def encode_packet(binding, tensors, costs=None):
    """Public event-index producer. Keep the immutable bytes alive via the packet view."""
    raw = pack(binding, tensors, costs)
    started = monotonic_ns()
    digest = sha(raw)
    if costs is not None:
        costs["packet_hash_ns"] = monotonic_ns()-started
    return EventPacket(binding.ref, memoryview(raw), digest)


def snapshot(payload):
    """Keep whole immutable bytes; copy mutable buffers and sliced transport views."""
    if type(payload.obj) is bytes and payload.nbytes == len(payload.obj):
        return payload.obj
    return payload.tobytes()


def decode_packet(binding, payload, expected_sha256, costs=None):
    """Public index/offline consumer. Snapshot external storage before verification."""
    require(isinstance(payload, memoryview) and payload.ndim == 1 and payload.itemsize == 1
            and payload.c_contiguous, "contiguous byte payload required")
    limit = sum(descriptor(d, f, s, 0, "")["nbytes"] for d, f, s in binding.segments())
    require(4 < payload.nbytes <= 4 + HEADER_LIMIT + limit, "bounded snapshot")
    started = monotonic_ns()
    raw = snapshot(payload)
    if costs is not None:
        costs.update(snapshot_ns=monotonic_ns()-started, snapshot_copy_bytes=0 if raw is payload.obj else len(raw))
    return unpack(binding, raw, expected_sha256,costs)
