"""B-side capture of one independently booked public short window.

The B worker's local schedule calls WindowDonor.capture for its single booked row.
The B host creates its own instance and calls read() on the existing ModelPort.
Only separately encoded members and their controls leave B.
"""
from dataclasses import asdict, replace
from threading import Lock
from time import monotonic_ns
from typing import NamedTuple

import torch

from galatea_duplex.catalogue import Capture
from galatea_duplex.contracts import EventPacket
from model.payload import ALL, Binding, decode_packet, encode_packet, require
from native_attention import EventKV
from ring_inputs import canonical, digest


class MemberCapture(NamedTuple):
    binding: Binding
    packet: EventPacket
    record: Capture
    control: bytes


class WindowDonor:
    def __init__(self, session, uid, window, *, window_sha256, originals, current_window,
                 journal_root, weight_receipt):
        self.session, self.uid, self.window = session, uid, window
        self.originals, self.current_window = originals, current_window
        self.weight_receipt = weight_receipt
        weights = weight_receipt()
        self.birth = canonical(weights)
        ticks = weights["worker_birth_ticks"]
        if type(ticks) is str:
            # The worker signs the decimal field from /proc; retain its original type in the receipt.
            valid_birth = ticks.isascii() and ticks.isdecimal() and not ticks.startswith("0")
        else:
            valid_birth = type(ticks) is int and ticks > 0
        require(type(weights["worker_pid"]) is int and weights["worker_pid"] > 0
                and valid_birth
                and bool(weights["weight_generation"]), "missing executing B worker generation")
        self.keys = {m.ref: originals.records[m.ref].cache_key for m in window.members}
        self.identity = dict(original_keys=self.keys, journal_root=journal_root,
                             weight_digest=weights["weight_digest"])
        self.tag = window_sha256
        self.nonce = digest(canonical([session, uid]))[:32]
        self.whole = Binding(window.members[0].ref, self.nonce, "event30",
                             window.members[0].start, window.members[-1].end)
        self.used = False
        self._lock = Lock()
        self._current()

    def _claim(self):
        with self._lock:
            require(not self.used, "window request already consumed")
            self.used = True

    def _current(self):
        require(self.current_window(self.window.slot) == self.window
                and self.window.binding(**self.identity) == self.tag, "different active B window")
        require(canonical(self.weight_receipt()) == self.birth, "different B worker or weights")
        for member in self.window.members:
            ref = member.ref
            require(self.originals.records[ref].cache_key == self.keys[ref], "different committed original")
            for parent in (ref, *self.originals.ancestors(ref)):
                require(self.originals.may_read_event(parent)
                        and all(self.originals.may_read_source(g.source_id, g.revision)
                                for g in self.originals.records[parent].sources),
                        "B original or its semantic source was withdrawn")

    def _registration(self):
        return dict(action="capture", session=self.session, ref=asdict(self.whole.ref),
                    uid=self.uid, nonce=self.nonce, window_sha256=self.tag,
                    source_ids_sha256=digest(canonical(self.window.ids)),
                    source_range=[self.whole.start, self.whole.end],
                    worker_weights_sha256=digest(self.birth))

    def capture(self, binding, ids, uid, nonce):
        """Worker-side DonorCursor.capture ABI. The worker also burns the prefill nonce."""
        self._current()
        require(binding == self.whole and uid == self.uid and nonce == self.nonce
                and type(ids) is list and all(type(i) is int for i in ids)
                and tuple(ids) == self.window.ids, "different booked text capture")
        self._claim()
        return self._registration()

    def read(self, port, *, expires_ns):
        """Consume exactly one ModelPort.capture result and build the eight A control fields."""
        def live():
            self._current()
            require(type(expires_ns) is int and monotonic_ns() < expires_ns, "B capture expired")

        live()
        require(port.session == self.session, "different B capture session")
        self._claim()
        ids = list(self.window.ids)
        binding, packet, take = port.capture(self.whole.ref, ids, (self.whole.start, self.whole.end), self.uid)
        live()
        require(binding == self.whole and packet.ref == binding.ref and packet.sha256 == take["sha256"]
                and canonical(take["text_registration"]) == canonical(self._registration()),
                "B take differs from independent window registration")
        uid = take["worker_uid"]
        steps = take["steps"]
        require(type(uid) is str and 0 < len(uid) <= 256 and uid.isascii() and uid.isprintable()
                and uid.strip() == uid and (uid == self.uid or uid.startswith(self.uid + "-"))
                and take["uid"] == self.uid and take["nonce"] == self.nonce, "B scheduler identity mismatch")
        require(take["prompt_token_ids"] == ids and len(steps) == 1
                and steps[0] == dict(phase="prefill", start=0, end=len(ids), physical_token_ids=ids,
                                     logical_positions=list(range(len(ids))), depths=list(ALL)),
                "expected the physical full-window prefill through all 30 layers")

        layers = decode_packet(binding, packet.payload, packet.sha256)
        members = {m.ref: [] for m in self.window.members}
        coords = torch.arange(binding.start, binding.end)
        for (depth, _, key), (_, _, value) in zip(layers[::2], layers[1::2], strict=True):
            parts = self.window.split_layer(depth, EventKV(key, value, coords),
                                            observed_binding=take["text_registration"]["window_sha256"],
                                            **self.identity)
            for ref, kv in parts.items():
                members[ref].extend(((depth, "K", kv.key), (depth, "V", kv.value)))

        result = {}
        for ref, start, end in self.window.members:
            origin = self.originals.records[ref]
            prefix = self.window.parents_for(ref)
            parents = tuple(dict.fromkeys((*origin.parents, *prefix)))
            sources = tuple(sorted({g for r in (ref, *prefix) for g in self.originals.records[r].sources}))
            child = Binding(ref, take["nonce"], "event30", start, end)
            local = replace(encode_packet(child, members[ref]), sources=sources,
                            cache_key=self.keys[ref], expires_ns=expires_ns)
            record = Capture(ref, local.sha256, sources, parents, self.keys[ref])
            control = canonical(dict(session=self.session, binding=asdict(child), cache_key=asdict(local.cache_key),
                                     window_sha256=self.tag, worker_uid=uid, sha256=local.sha256,
                                     parents=[asdict(r) for r in parents], sources=[asdict(g) for g in sources]))
            result[ref] = MemberCapture(child, local, record, control)
        live()
        return result, take
