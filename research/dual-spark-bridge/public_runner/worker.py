"""Pinned vLLM worker_extension_cls for the public device runner."""
import os

from galatea_duplex.contracts import EventRef
from model.worker import DuplexWorker
from model.registration import read_binding
from ring_attention import Layout, Span

from .book import require, verify_science
from .hooks import RequestHooks
from .donors import DonorCursor, worker_allocation


class PublicWorker(DuplexWorker):
    def native_public(self, action, data):
        base = self._duplex  # Original attach checked actual NVFP4 checkpoint, eager/TP1, no prefix cache.
        session = data["session"]
        if action == "open":
            verify_science()
            if not hasattr(self, "_public_spent"):
                self._public_spent = set()
            require(getattr(self, "_public_scope", None) is None and session not in self._public_spent
                    and not base.mounts and not base.registrations and base.pending is None, "unclean worker scope")
            if not hasattr(self, "_public_admission"):
                self._public_admission = worker_allocation()
            role, phases, metadata = self._public_admission
            require(session in phases and phases[session]["ordinal"] == len(self._public_spent)
                    and not getattr(self, "_public_stopped", False), "unbooked, skipped or interrupted worker scope")
            self._public_donors = DonorCursor(phases[session], metadata) if role == "B" else None
            self._public_spent.add(session)
            self._public_scope = session
            self._public_pending = None
            return True
        require(session == getattr(self, "_public_scope", None), "request belongs to another worker scope")
        if action == "close":
            complete = data.get("complete") is True
            settled = self._public_pending is None and (self._public_donors is None or
                      self._public_donors.offset == len(self._public_donors.ops))
            self._public_stopped = True
            try:
                if self._public_pending is not None:
                    self._public_pending.close()
                for mount in base.mounts.values():
                    mount.discard()
            finally:
                self._public_pending = self._public_scope = None
                base.registrations.clear()
                base.mounts.clear()
                base.withdrawn.clear()
            require(not complete or settled, "incomplete worker scope")
            self._public_stopped = not complete
            return True
        if action in ("register", "stage", "activate", "inspect", "discard", "retract"):
            return base.dispatch(action, data)
        if action == "withdraw_donor":
            require(self._public_donors is not None, "donor source owner")
            return self._public_donors.withdraw(data["source"])
        if action == "use":
            handle = data["handle"]
            mount = base.mounts[handle]
            donors = mount.borrow()
            samples = {}
            for depth, event in donors.items():
                # Observe actual mounted device data before the revocation. Payload identity
                # and every full segment were independently read back by RPCReceiver.stage.
                sample = [float(event.key.flatten()[0].item()), float(event.value.flatten()[0].item())]
                samples[str(depth)] = sample
            mount.check_live()
            require(set(donors) == set(range(1, 31)), "incomplete pre-withdraw read")
            return dict(uid=data["uid"], handle=handle, worker_pid=os.getpid(), samples=samples)
        if action == "arm":
            require(self._public_pending is None and data["nonce"] not in base.nonces, "overlap or reused nonce")
            base.nonces.add(data["nonce"])
            kind = data["kind"]
            require(kind in ("plain", "capture", "ring") and len(data["ids"]) + data["limit"] - 1 <= 1024,
                    "invalid registered generation extent")
            layout = None
            mounts = []
            if kind == "capture":
                binding = read_binding(data["binding"])
                require(binding.layout == "event30" and binding.donor_nonce == data["nonce"]
                        and data["limit"] == 1 and 0 < binding.start < binding.end < len(data["ids"]),
                        "public text donor interval")
                require(self._public_donors is not None, "only B captures public originals")
                evidence = self._public_donors.capture(binding, data["ids"], data["uid"], data["nonce"])
                data = {**data, "binding": binding, "text_registration": evidence}
            else:
                require(self._public_donors is None, "only A runs public receiver queries")
            if kind == "ring":
                spans = tuple(Span(ref=EventRef(**s["ref"]), source_start=s["source_start"],
                                   source_end=s["source_end"], target_start=s["target_start"]) for s in data["spans"])
                layout = Layout(3, len(data["ids"]), spans)
                mounts = [base.mounts[h] for h in data["handles"]]
                require(mounts and [m.binding.ref for m in mounts] == [s.ref for s in spans], "ring handles or order")
                for m, s in zip(mounts, spans, strict=True):
                    m.check_live()
                    require(m.binding.layout == "event30" and (m.binding.start, m.binding.end) ==
                            (s.source_start, s.source_end), "ring span differs from registered capture")
                require(layout.question_start + layout.local_tokens - layout.prefix + data["limit"] - 1 <= 1024,
                        "logical receiver positions exceed profile")
            hooks = self._public_pending = RequestHooks(self, data, mounts, layout)
            try:
                hooks.install()
            except BaseException:
                hooks.close()
                self._public_pending = None
                raise
            return True
        hooks = self._public_pending
        require(action in ("take", "abort") and hooks is not None and data["nonce"] == hooks.req["nonce"], "wrong take or abort")
        try:
            return hooks.take() if action == "take" else True
        finally:
            hooks.close()
            self._public_pending = None
