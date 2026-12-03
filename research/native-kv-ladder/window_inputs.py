"""Capture neighbouring public events in one B prefill and reuse the original A question."""
from dataclasses import asdict, dataclass
from itertools import groupby
from typing import NamedTuple

import torch

from event_index import EventCacheKey
from native_attention import EventKV, GLOBAL, validate_event
from galatea_duplex.contracts import EventRef
from ring_attention import Layout
from ring_inputs import PREFIX, canonical, digest


class Member(NamedTuple):
    ref: EventRef
    start: int
    end: int


@dataclass(frozen=True)
class CaptureWindow:
    slot: int
    ids: tuple[int, ...]
    members: tuple[Member, ...]

    def binding(self, original_keys, *, journal_root, weight_digest):
        """Identify one encoding inside this public comparison, alongside its original cache keys."""
        ordered = []
        previous_seq = 0
        for ref, start, end in self.members:
            key = original_keys[ref]
            if (type(key) is not EventCacheKey or key.event_id != ref.event_id
                    or key.version != ref.version or key.journal_root != journal_root
                    or key.weight_digest != weight_digest or key.journal_seq <= previous_seq):
                raise ValueError("capture window differs from the approved originals or active weights")
            previous_seq = key.journal_seq
            ordered.append([asdict(ref), asdict(key), start, end])
        return digest(canonical(["galatea.public-window-capture/1", self.ids, ordered]))

    def parents_for(self, ref):
        """Earlier public events visible while encoding this member's causal K/V."""
        for index, member in enumerate(self.members):
            if member.ref == ref:
                return tuple(earlier.ref for earlier in self.members[:index])
        raise KeyError(ref)

    def split_layer(self, depth, native, *, observed_binding, original_keys, journal_root, weight_digest):
        """Split a trusted native content-span capture into separately owned event buffers.

        The capture owner supplies observed_binding from the B forward's independent
        record. The receiver computes the expected binding from its approved originals.
        Positions stay in the actual B window until the original A operator relocates K.
        """
        expected = self.binding(original_keys, journal_root=journal_root, weight_digest=weight_digest)
        if observed_binding != expected:
            raise ValueError("native capture belongs to a different source window")
        if type(depth) is not int or not 1 <= depth <= 30 or not isinstance(native, EventKV):
            raise ValueError("expected one registered native K/V layer")
        heads, width = (2, 512) if depth in GLOBAL else (8, 256)
        if native.key.dtype != torch.bfloat16:
            raise ValueError("native capture must be BF16")
        validate_event(native, heads, width, native.key)
        start, stop = len(PREFIX), len(self.ids) - 2
        positions = torch.arange(start, stop, device=native.key.device)
        if not self.members or not torch.equal(native.positions, positions):
            raise ValueError("native capture must cover the actual window content span")

        captures = {}
        cursor = start
        for ref, left, right in self.members:
            if left != cursor or not left < right <= stop or ref in captures:
                raise ValueError("invalid member range in the captured window")
            rows = slice(left - start, right - start)
            # Each retained tensor owns only this member, even when the CPU source was contiguous.
            captures[ref] = EventKV(
                native.key[rows].detach().clone(memory_format=torch.contiguous_format),
                native.value[rows].detach().clone(memory_format=torch.contiguous_format),
                native.positions[rows].clone(),
            )
            cursor = right
        if cursor != stop:
            raise ValueError("window contains unassigned captured rows")
        return captures


class PublicWindowInputs:
    """Group by original ordinal so removing an event does not move later windows."""
    def __init__(self, board, *, events_per_window, offset=0):
        if (type(events_per_window) is not int or not 1 <= events_per_window <= 16
                or type(offset) is not int or not 0 <= offset < events_per_window):
            raise ValueError("invalid event window or starting offset")
        self.board = board
        self.width = events_per_window
        self.offset = offset

    def captures(self, context, state):
        board = self.board
        if state == "withdrawn_before_notice":
            target = board.runs[context]["revoke"]
            event_ids = tuple(e for e in board.history(context, "before") if e != target)
        else:
            event_ids = board.history(context, state)

        def slot(event_id):
            return (board.records[event_id]["ordinal"] - 1 + self.offset) // self.width

        result = []
        for number, group in groupby(event_ids, key=slot):
            records = [board.records[e] for e in group]
            ids = board.render(board.protocol.event_text(records), False)
            cursor = len(PREFIX)
            members = []
            for record in records:
                ref, original, (start, end) = board.donor(record["id"])
                next_cursor = cursor + end - start
                if ids[cursor:next_cursor] != original[start:end]:
                    raise ValueError("joint capture changes a registered event's token IDs")
                members.append(Member(ref, cursor, next_cursor))
                cursor = next_cursor
            if ids[:len(PREFIX)] != PREFIX or ids[cursor:] != (106, 107):
                raise ValueError("unexpected B prefix or turn terminator")
            result.append(CaptureWindow(number, ids, tuple(members)))
        return tuple(result)

    def receiver(self, ident, display, *, state):
        ids, focus, original = self.board.receiver(ident, display, state=state)
        context, _, _ = self.board.read_text(ident, display)
        windows = self.captures(context, state)
        sources = [member for window in windows for member in window.members]
        layout = Layout.ordered(len(ids), sources, prefix=original.prefix)
        original_spans = [(s.ref, s.target_start, s.target_end) for s in original.events]
        if [(s.ref, s.target_start, s.target_end) for s in layout.events] != original_spans:
            raise ValueError("short windows change event order or A's logical coordinates")
        return ids, focus, layout, windows
