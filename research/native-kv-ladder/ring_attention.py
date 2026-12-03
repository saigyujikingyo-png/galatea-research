"""One Gemma4 self-attention denominator for the local question and an ordered event ring."""

from dataclasses import asdict, dataclass
from math import isfinite

import torch
from galatea_duplex.contracts import EventRef
from galatea_duplex.wire import check_ref

from native_attention import EventKV, GLOBAL, _partition, validate_event
from relocate import relocate_event

ABI_VERSION = "galatea.native-ring/1"


@dataclass(frozen=True, slots=True)
class Span:
    ref: EventRef
    source_start: int
    source_end: int
    target_start: int

    @property
    def target_end(self):
        return self.target_start + self.source_end - self.source_start


@dataclass(frozen=True, slots=True)
class Layout:
    """Coordinates index self-attention; physical A inputs contain only its registered question."""

    prefix: int
    local_tokens: int
    events: tuple[Span, ...]

    def __post_init__(self):
        if (
            type(self.prefix) is not int
            or type(self.local_tokens) is not int
            or not 0 <= self.prefix < self.local_tokens
            or not isinstance(self.events, tuple)
            or len(self.events) > 16
        ):
            raise ValueError("invalid local question or ring length")
        cursor = self.prefix
        names = set()
        for span in self.events:
            if (
                not isinstance(span, Span)
                or not isinstance(span.ref, EventRef)
                or any(
                    type(x) is not int
                    for x in (span.source_start, span.source_end, span.target_start)
                )
                or not 0 <= span.source_start < span.source_end
                or span.target_start != cursor
            ):
                raise ValueError("invalid source or noncontiguous receiver coordinates")
            check_ref(span.ref)
            identity = span.ref.source_id, span.ref.event_id
            if identity in names:
                raise ValueError("multiple live copies or versions of one event")
            names.add(identity)
            cursor = span.target_end

    @classmethod
    def ordered(cls, local_tokens, sources, *, prefix=3):
        cursor = prefix
        spans = []
        for ref, start, end in sources:
            span = Span(ref, start, end, cursor)
            spans.append(span)
            cursor = span.target_end
        return cls(prefix, local_tokens, tuple(spans))

    @property
    def question_start(self):
        return self.events[-1].target_end if self.events else self.prefix

    def local_positions(self, device=None):
        return torch.cat(
            (
                torch.arange(self.prefix, device=device),
                torch.arange(
                    self.question_start,
                    self.question_start + self.local_tokens - self.prefix,
                    device=device,
                ),
            )
        ).long()


def receiver_positions(physical, layout):
    """Model-side adapter for the physical A prefill before Gemma rotates Q and local K."""
    ordinary = torch.arange(
        layout.local_tokens, dtype=torch.int64, device=physical.device
    )
    if physical.dtype != torch.int64 or not torch.equal(physical, ordinary):
        raise ValueError("expected a full uncached single-question prefill")
    return layout.local_positions(physical.device)


def receiver_query_positions(physical, layout: Layout):
    """Map the actual local indices of a decode step or chunk to this read's RoPE coordinates."""
    if (
        physical.dtype != torch.int64
        or physical.ndim != 1
        or not physical.numel()
        or physical[0] < 0
        or physical[-1] >= layout.local_tokens
        or not torch.all(physical[1:] > physical[:-1])
    ):
        raise ValueError(
            "query positions must be ordered actual indices in this receiver request"
        )
    return torch.where(
        physical < layout.prefix,
        physical,
        physical + layout.question_start - layout.prefix,
    )


def attend_layer(
    depth,
    query,
    local: EventKV,
    captured,
    layout: Layout,
    *,
    rotary,
    scale,
    window,
    cap=None,
):
    """Process every physical A token in one prefill with the same operator used for decode."""
    return attend_queries(
        depth,
        query,
        local,
        captured,
        layout,
        query_positions=local.positions,
        rotary=rotary,
        scale=scale,
        window=window,
        cap=cap,
    )


def attend_queries(
    depth,
    query,
    local: EventKV,
    captured,
    layout: Layout,
    *,
    query_positions,
    rotary,
    scale,
    window,
    cap=None,
):
    """Read one or more actually computed Q rows against all of this request's local K/V and live events.

    query_positions are the logical coordinates actually consumed by RoPE, sorted in request order.
    local.positions binds every accumulated A key to the same fixed event layout.
    """
    if type(depth) is not int or not 1 <= depth <= 30 or query.ndim != 3:
        raise ValueError("invalid Gemma layer or query")
    n, heads, width = query.shape
    kv_heads, dim = (2, 512) if depth in GLOBAL else (8, 256)
    if (
        not 0 < n <= layout.local_tokens
        or heads != 16
        or width != dim
        or query.dtype != torch.bfloat16
        or not isfinite(scale)
        or scale != 1.0
        or (cap is not None and not (isfinite(cap) and cap > 0))
        or window != (None if depth in GLOBAL else 1024)
    ):
        raise ValueError("unregistered Gemma4 TP1 query geometry, scale, cap or window")
    validate_event(local, kv_heads, width, query)
    if not torch.equal(local.positions, layout.local_positions(query.device)):
        raise ValueError("receiver used different actual RoPE positions")
    if (
        query_positions.shape != (n,)
        or query_positions.dtype != torch.int64
        or query_positions.device != query.device
        or not torch.all(query_positions[1:] > query_positions[:-1])
        or query_positions[0] < 0
        or query_positions[-1] > local.positions[-1]
        or torch.any(
            (query_positions >= layout.prefix)
            & (query_positions < layout.question_start)
        )
    ):
        raise ValueError("Q rows are not actual ordered receiver coordinates")
    if set(captured) != {s.ref for s in layout.events}:
        raise ValueError("source set or event version differs from this read")
    output, lse = _partition(query, local, query_positions, window, scale, cap)
    if not torch.isfinite(lse).all():
        raise ValueError("invalid local attention normalization")
    for span in layout.events:
        source = captured[span.ref]
        validate_event(source, kv_heads, width, query)
        original = torch.arange(span.source_start, span.source_end, device=query.device)
        if not torch.equal(source.positions, original):
            raise ValueError("wrong physical capture span at this layer")
        target = torch.arange(span.target_start, span.target_end, device=query.device)
        event = relocate_event(source, target, rotary)
        partial, event_lse = _partition(
            query, event, query_positions, window, scale, cap
        )
        total = torch.logaddexp(lse, event_lse)
        output = (
            output * torch.exp(lse - total)[..., None]
            + partial * torch.exp(event_lse - total)[..., None]
        )
        lse = total
    if not torch.isfinite(lse).all() or not torch.isfinite(output).all():
        raise ValueError("nonfinite result from admitted event ring")
    return output.reshape(n, heads, width).to(query.dtype)


def with_live_ring(peer, ordered_ids, layout, operation):
    """Run once with nested original Peer.with_mount fences, then recheck the full group before publishing."""
    ordered_ids = tuple(ordered_ids)
    if len(ordered_ids) != len(layout.events) or len(set(ordered_ids)) != len(
        ordered_ids
    ):
        raise ValueError("invalid active message set")

    def enter(i, handles):
        if i == len(ordered_ids):
            return operation(handles)

        def use(handle):
            span = layout.events[i]
            ready = handle.ready_receipt
            if (
                ready["ref"] != asdict(span.ref)
                or ready["layout"] != "event30"
                or (ready["start"], ready["end"])
                != (span.source_start, span.source_end)
            ):
                raise ValueError(
                    "registered mount differs from this event or source range"
                )
            return enter(i + 1, (*handles, handle))

        return peer.with_mount(ordered_ids[i], use)

    return enter(0, ())


def publish_live_ring(peer, ordered_ids, port):
    """Wait for host capacity once, then hold all original publication fences over the one commit.

    A single Peer owns the reentrant authority lock. Inner ports never wait for capacity.
    """
    ids = tuple(ordered_ids)
    if len(ids) > 16 or len(set(ids)) != len(ids):
        raise ValueError("invalid publication dependencies")

    def ready(put_nowait):
        def grant(i):
            if i == len(ids):
                return put_nowait()

            class Available:
                def commit_when_ready(self, commit):
                    return commit(lambda: grant(i + 1))

            return peer.publish_if_current(ids[i], Available())

        return grant(0)

    return port.commit_when_ready(ready)
