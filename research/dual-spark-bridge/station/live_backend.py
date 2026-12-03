"""Posterior dialogue port for the A owner loop and the already-authorized Core/CP1 hosts."""
import asyncio
from dataclasses import asdict, dataclass, field
from functools import partial
import math
from pathlib import Path
from queue import Full
from time import monotonic, monotonic_ns
from threading import Event
from uuid import uuid4

from duplex_contract import fsdir, hexd, put
from galatea_duplex.catalogue import CaptureAccess
from galatea_duplex.publication import QueuePublication
from model.engine import call_worker
from model.worker import RPCReceiver
from realtime_edge import Speech
from station.business import Business
from station.context import has_live_booking
from station.live_stream import generate
from station.materials import MODEL, REVISION, canonical, require, sha

EXTENSION = "station.live_worker.LiveWorker"


CLEANUP_SECONDS = 6.0
DISPOSAL_RPC_SECONDS = 3.0


class _LiveBusiness(Business):
    async def register_model(self, out):
        require(self.ctx.role == "A" and has_live_booking(self.ctx), "different live A booking")
        await self.bounded(partial(self.start_model, worker_extension=EXTENSION), out)

    def worker_rpc(self, action, data):
        """The owner must also regain control if the engine event loop stops servicing RPCs."""
        cleanup = action in ("discard", "retract")
        seconds = DISPOSAL_RPC_SECONDS if cleanup else self.ctx.guard()
        async def invoke():
            async with asyncio.timeout(seconds):
                if not cleanup:
                    self.ctx.guard()
                return await call_worker(self.engine, action, data)
        try:
            running = asyncio.get_running_loop()
        except RuntimeError:
            running = None
        require(running is not self.port.loop and self.port.loop.is_running(), "worker RPC on unavailable loop")
        task = asyncio.run_coroutine_threadsafe(invoke(), self.port.loop)
        try:
            return task.result(timeout=seconds)
        except TimeoutError:
            task.cancel()
            if hasattr(self, "live_turns"):
                self.live_turns.healthy = False
            raise


async def start_resident(context, bundle, engine_out):
    """On the engine loop, before the owner's independently signed B event registrations."""
    require(context.role == "A" and has_live_booking(context), "expected a fresh A booking")
    context.guard()
    business = _LiveBusiness(context, bundle, asyncio.get_running_loop())
    try:
        await business.register_model(engine_out)
    except BaseException:
        await business.shutdown()
        raise
    return business


@dataclass
class _ResidentTurns:
    """Admission and health belong to the TP1 resident even if its owner adapter is reattached."""
    out: Path
    peer: object
    owner: object = None
    active: tuple | None = None
    dispatched: object = None
    healthy: bool = True
    captures: dict = field(default_factory=dict)


def _snapshot(old, records, allows_event):
    return CaptureAccess(records, allows_source=old.may_read_source, allows_event=allows_event,
                         allows_push=old._allows_push, allows_retraction=old._allows_retraction,
                         allows_source_withdrawal=old._allows_source_withdrawal)


class LiveBackend:
    """One owner-loop dialogue at a time. The request directory also fences a cold restart."""
    def __init__(self, business, peer, out, *, max_tokens=96, timeout=60):
        ctx = business.ctx
        require(ctx.role == "A" and has_live_booking(ctx) and peer.role == "A"
                and isinstance(peer.receiver, RPCReceiver) and peer.receiver.layout == "event30"
                and peer.receiver.call == business.worker_rpc, "peer and engine do not own the same A mounts")
        require(business.port.engine is business.engine and business.attached
                and business.engine.vllm_config.parallel_config.worker_extension_cls == EXTENSION,
                "new A live worker is not attached")
        identity = business.model_identity
        require(identity["revision"] == REVISION
                and sha(canonical(dict(revision=identity["revision"], files=identity["files"]))) == MODEL,
                "different resident checkpoint")
        require(type(max_tokens) is int and 1 < max_tokens < 1024 and math.isfinite(timeout) and timeout > 0,
                "invalid generation budget")
        self.ctx, self.port, self.peer, self.out = ctx, business.port, peer, Path(out)
        self.link = business.link
        if not hasattr(business, "live_turns"):
            lane = _ResidentTurns(self.out.resolve(strict=True), peer)
            with peer._lock:
                original = peer.access
                require(isinstance(original, CaptureAccess) and not peer._closed, "missing qualified capture access")
                def live_capture(ref):
                    row = lane.captures.get(ref)
                    return original._allows_event(ref) and (row is None or
                            row["registered"] and monotonic_ns() < row["until_ns"])
                peer.access = _snapshot(original, original.records.values(), live_capture)
                business.live_turns = lane
        self.lane = business.live_turns
        require(self.out.resolve(strict=True) == self.lane.out and self.peer is self.lane.peer,
                "cannot replace the resident once directory or peer")
        self.captures = self.lane.captures
        self.max_tokens, self.timeout = max_tokens, timeout

    @property
    def healthy(self):
        return self.lane.healthy

    def extend_catalogue(self, capture):
        """Install one independently qualified Capture, including its parents, on the same booked Peer."""
        peer = self.peer
        self.ctx.guard()
        # Match receive, retract and the final publish check on the very same authority lock.
        with peer._lock:
            old = peer.access
            require(isinstance(old, CaptureAccess) and not peer._closed and capture.ref not in old.records,
                    "closed peer or existing capture")
            new = _snapshot(old, [*old.records.values(), capture], old._allows_event)
            peer.access = new
            try:
                peer.assert_live()
                peer._packet(capture.ref, capture.sha256, capture.sources)
            except BaseException:
                peer.access = old
                raise

    def register_capture(self, binding, payload_sha256, *, worker_uid, sources, authority_sha256, until_ns):
        """Owner only, from B's authenticated control receipt, before receiving any payload."""
        ref = binding.ref
        access = self.peer.access
        require(binding.layout == "event30" and ref not in self.captures and type(until_ns) is int
                and isinstance(worker_uid, str) and 0 < len(worker_uid) <= 256 and worker_uid.isascii()
                and worker_uid.isprintable() and worker_uid.strip() == worker_uid
                and access.admits_packet(ref, hexd(payload_sha256), sources)
                and access.may_read_event(ref) and all(access.may_read_source(g.source_id, g.revision) for g in sources),
                "duplicate or unqualified independent B capture")
        deadline = min(until_ns, monotonic_ns() + int(self.ctx.guard() * 1e9))
        require(deadline > monotonic_ns(), "B capture registration expired")
        row = dict(binding=asdict(binding), sha256=payload_sha256, worker_uid=worker_uid,
                   sources=[asdict(g) for g in sources], authority_sha256=hexd(authority_sha256), until_ns=deadline)
        require(all(r["worker_uid"] != worker_uid and r["binding"]["donor_nonce"] != binding.donor_nonce
                    for r in self.captures.values()), "B capture UID or donor nonce already consumed")
        with self.peer._lock:
            require(not self.peer._closed, "closed receiver")
            self.peer.assert_live()
            self.peer._packet(ref, payload_sha256, sources)
            self.captures[ref] = dict(row, registered=False)  # An unknown registration consumes its UID.
        require(self.peer.receiver.register(binding, payload_sha256, deadline) is True, "worker registration failed")
        try:
            self.ctx.guard()
            with self.peer._lock:
                require(not self.peer._closed and deadline > monotonic_ns(), "receiver closed or grant expired")
                self.peer.assert_live()
                self.captures[ref] = dict(row, registered=True)
                try:
                    self.peer._packet(ref, payload_sha256, sources)
                except BaseException:
                    self.captures[ref] = dict(row, registered=False)
                    raise
        except BaseException:
            self.peer.receiver.retract(ref, layout="event30")
            raise

    def directory(self, turn):
        return self.out / sha(canonical(turn.scope.request_id))

    def accept(self, turn, inbound, publication, *, record):
        """Receive loop handoff. None means unowned; an owned task reports publication separately."""
        loop = asyncio.get_running_loop()
        require(turn.left is self.peer and self.link is not None and self.lane.owner in (None, loop),
                "different event receiver or owner loop")
        def send_ready(frame):
            self.link.send(frame, peer=self.peer, guard=self.ctx.guard, record=record)
        owned = turn._expected(inbound.header)
        if not turn.accept_inbound(inbound, send_ready, clock_domain=self.link.clock_id):
            if not owned:
                return None
            refused = loop.create_future()
            refused.set_result(False)
            return refused
        pending = self.lane.dispatched
        if self.lane.active or pending is not None and not pending.done() or not self.healthy:
            turn.invalidate("resident_unavailable")
            refused = loop.create_future()
            refused.set_result(False)
            return refused
        task = loop.create_task(self.decide(turn, publication))
        self.lane.dispatched = task
        def completed(done):
            if self.lane.dispatched is done:
                self.lane.dispatched = None
        task.add_done_callback(completed)
        return task

    def interrupt(self, turn, reason):
        """Call on the same owner loop on a barge-in, supersession or ring change."""
        if self.lane.active and self.lane.active[0] is turn:
            self.lane.active[1].set()
        turn.invalidate(reason)

    async def _publish(self, turn, speech, publication, cancel):
        if speech is None:
            class QuietDecision:
                def commit_when_ready(self, checked):
                    return checked(lambda: not cancel.is_set() and turn.current_output())
            return self.peer.publish_if_current(turn.event_id, QuietDecision()) and turn.publish_selection(None, publication)
        port = publication(turn.scope, speech)
        require(isinstance(port, QueuePublication), "expected the existing bounded Core ingress queue")
        until = monotonic() + min(port.timeout, self.ctx.guard())
        # Wait on the owner loop so a barge-in or retract can be processed while Core is full.
        # A competing producer taking the last slot is an explicit, side-effect-free NOT_SENT.
        while port.target.full() and monotonic() < until:
            self.ctx.guard()
            if cancel.is_set() or not turn.current_output():
                turn.invalidate("withdrawn_before_core_publication")
                return False
            await asyncio.sleep(min(0.01, max(0, until - monotonic())))
        self.ctx.guard()
        if cancel.is_set() or not turn.current_output():
            turn.invalidate("withdrawn_before_core_publication")
            return False

        def put_current():
            self.ctx.guard()
            if cancel.is_set() or monotonic() >= until:
                raise Full
            return port.target.put_nowait(port.value)

        class CoreSlot:
            def commit_when_ready(self, checked):
                return checked(put_current)

        return turn.publish_selection(speech, lambda *_: CoreSlot())

    async def decide(self, turn, publication):
        owner = asyncio.get_running_loop()
        require(owner is not self.port.loop and self.port.loop.is_running() and self.lane.owner in (None, owner),
                "dialogue owner and resident engine need distinct running loops")
        self.lane.owner = owner
        scheduled = self.lane.dispatched
        require(turn.left is self.peer and self.healthy and self.lane.active is None
                and (scheduled is None or scheduled.done() or scheduled is asyncio.current_task()), "wrong peer or unavailable TP1 lane")
        if turn.phase != "READY":
            return False
        self.ctx.guard()
        bound = turn.consume(lambda scope, handle, heard: (handle, heard))
        if bound is None or not turn.current_output():
            turn.invalidate("missing_live_read")
            return False
        handle, heard = bound
        path = self.directory(turn)
        cancel = Event()
        self.lane.active = turn, cancel
        future = None
        audit = {}
        claimed = False
        try:
            ready = handle.ready_receipt
            require(ready["ref"] == asdict(turn.ref) and ready["layout"] == "event30"
                    and ready["cuda_event_complete"] is True and ready["cuda_event"] > 0
                    and 0 < ready["completed_monotonic_ns"] <= ready["verified_monotonic_ns"]
                    and len(ready["segments"]) == 60 and 0 <= ready["start"] < ready["end"],
                    "missing original event30 READY witness")
            capture = self.captures.get(turn.ref)
            require(capture is not None and capture["registered"] and capture["until_ns"] > monotonic_ns()
                    and (capture["sha256"], capture["binding"]["start"], capture["binding"]["end"])
                    == (ready["payload_sha256"], ready["start"], ready["end"])
                    and capture["binding"]["ref"] == ready["ref"], "unbound B capture or different READY")
            nonce = uuid4().hex
            request = dict(client_uid="live-A-" + nonce, nonce=nonce, request_id=turn.scope.request_id,
                           handle=handle.handle, ref=ready["ref"], payload_sha256=hexd(ready["payload_sha256"]),
                           span=ready["end"] - ready["start"], max_tokens=self.max_tokens)
            # A consumed or ambiguous request never gets a second model call, including across restarts.
            path.mkdir(mode=0o700, exist_ok=False)
            claimed = True
            fsdir(self.out)
            put(path / "intent.json",
                dict(**self.ctx.ident, scope=asdict(turn.scope), peer_session=self.peer.session,
                     request=request, capture=capture, checkpoint=MODEL, heard_seq=heard["seq"], heard_track=heard["track_id"],
                     heard_text_sha256=sha(heard["content"].encode()), heard_clock=heard["clock"],
                     heard_start=heard["t_start"], heard_end=heard["t_end"],
                     focus_id=turn.focus_frame.header.message_id, event_id=turn.event_id, ready_id=turn.ready_id,
                     ready_sha256=sha(canonical(ready)), ready_verified_ns=ready["verified_monotonic_ns"]))
            self.ctx.guard()
            if not turn.current_output():
                turn.invalidate("withdrawn_before_generation")
                return False
            timeout = min(self.timeout, self.ctx.guard())
            end_at = monotonic() + timeout
            def mounted(current):
                require(current is handle, "live read changed its activated worker handle")
                remaining = end_at - monotonic()
                require(not cancel.is_set() and remaining > 0, "expired before model admission")
                audit["engine_submitted"] = True
                work = generate(self.port.engine, request, heard, cancel, self.ctx.guard, remaining, audit)
                model = asyncio.run_coroutine_threadsafe(work, self.port.loop)
                try:
                    return model.result(timeout=remaining + CLEANUP_SECONDS)
                except TimeoutError:
                    cancel.set()
                    raise

            # Keep the full async model operation between the original Peer's before/after checks.
            # The owner loop remains available for source withdrawal, STOP and CP1 barge-in.
            future = asyncio.create_task(asyncio.to_thread(self.peer.with_mount, turn.event_id, mounted))
            while not future.done():
                remaining = end_at - monotonic()
                if remaining <= 0:
                    cancel.set()
                    raise TimeoutError("owner generation deadline")
                await asyncio.wait((future,), timeout=min(remaining, 0.025))
                if not turn.current_output():
                    cancel.set()
            result = future.result()
            self.ctx.guard()
            if cancel.is_set() or not turn.current_output():
                turn.invalidate("withdrawn_before_selection")
                return False
            decision = result["selection"]
            speech = Speech(decision["say"], result["language"]) if decision["choice"] == "SAY" else None
            selection = dict(request_id=turn.scope.request_id, client_uid=request["client_uid"], nonce=nonce,
                             worker_uid=result["worker"]["worker_uid"], event_id=turn.event_id, ready_id=turn.ready_id,
                             choice=decision["choice"], text_sha256=sha(speech.text.encode()) if speech else None,
                             language=result["language"], output_ids_sha256=sha(canonical(result["output_ids"])),
                             finish_reason=result["finish_reason"])
            selection_sha = sha(canonical(selection))
            put(path / "selection.json", selection)
            visible = await self._publish(turn, speech, publication, cancel)
            if visible:
                put(path / "model.json", dict(**result, request_id=turn.scope.request_id, clock="A-monotonic-ns",
                                                  boot_id=Path("/proc/sys/kernel/random/boot_id").read_text().strip()))
            put(path / "publication.json", dict(accepted=visible, phase=turn.phase, core_queue=turn.core_queue, selection_sha256=selection_sha))
            return visible
        except BaseException:
            cancel.set()
            if not turn.fenced:
                turn.lost("live_model_or_publication")
            raise
        finally:
            try:
                if future is not None and not future.done():
                    cancel.set()
                    done, _ = await asyncio.wait((future,), timeout=CLEANUP_SECONDS)
                    if not done:
                        self.lane.healthy = False
                        audit["cleanup_confirmed"] = False
                        future.add_done_callback(lambda f: None if f.cancelled() else f.exception())
                if future is not None and future.done() and not future.cancelled():
                    future.exception()
            finally:
                if audit.get("engine_submitted") and not audit.get("cleanup_confirmed"):
                    self.lane.healthy = False
                try:
                    if claimed:
                        put(path / "end.json", dict(phase=turn.phase, fenced=turn.fenced, engine_reusable=self.healthy,
                            output_count=audit.get("output_count", 0), output_ids_sha256=audit.get("output_ids_sha256"),
                            finish_reason=audit.get("finish_reason"), stop_reason=audit.get("stop_reason"),
                            abort_accepted=audit.get("abort_accepted"), retired=audit.get("retired"),
                            cleanup_confirmed=audit.get("cleanup_confirmed")))
                finally:
                    self.lane.active = None

    def playback(self, turn, native_turn, link):
        """Install at CP1's native start_say; remote owners supply the same committed request directory."""
        from station.live_playback import PlaybackReceipt
        return PlaybackReceipt(self.directory(turn), turn, native_turn, link)
