"""One admitted conversation turn on Root's booked dual-Spark connection.

Call on the host owner loop. Transport, sensor and device callbacks are marshalled
to that loop. This module opens no connection or device and stores no recordings.
"""
from __future__ import annotations

from asyncio import CancelledError, current_task, ensure_future, get_running_loop, shield
from dataclasses import asdict, dataclass
from inspect import isawaitable, iscoroutine
import math
import time
from typing import Callable, Literal

from galatea_duplex.contracts import EventRef, Focus, SourceRevision
from galatea_duplex.peer import Peer
from host_ports import ScopedPublication
from queue import Full
from galatea_duplex.wire import BridgeError, Frame, parse_focus


class DefinitelyNotSent(Exception):
    """Transport proves no bytes of this frame were handed over."""


@dataclass(frozen=True, slots=True)
class Scope:
    request_id: str
    body_id: str
    session: str             # CP1 conversational session, independent of the booking
    source_id: str
    epoch: int
    consent_revision: int
    hearing_source: SourceRevision | None = None


@dataclass(frozen=True, slots=True)
class VoiceEnd:
    """Independent last voiced sample marker on the admitted human track."""
    body_id: str
    session: str
    source_id: str
    seq: int
    track_id: str
    clock: str
    low_s: float
    high_s: float


@dataclass(frozen=True, slots=True)
class Speech:
    text: str
    lang: str
    option: Literal["SPEAK", "ASK"] = "SPEAK"


def seconds(value):
    return type(value) in (int, float) and math.isfinite(value) and value >= 0


class LiveTurn:
    """One use of a host-owned requestId. Never reconstruct from an audit row."""

    def __init__(self, scope: Scope, left: Peer, *, allowed: Callable, stop: Callable,
                 observe: Callable, clock=time.monotonic, clock_domain="adapter-mono"):
        if left.role != "A" or not all(isinstance(s, str) and s.strip() == s and s
                for s in (scope.request_id, scope.session, scope.body_id, scope.source_id, clock_domain)):
            raise ValueError("unbound conversation or wrong peer")
        if any(type(i) is not int or i < 0 for i in (scope.epoch, scope.consent_revision)):
            raise ValueError("unbound source or consent revision")
        self.scope, self.left = scope, left
        self.allowed, self.stop, self.observe = allowed, stop, observe
        self.clock, self.clock_domain = clock, clock_domain
        self.phase = "NEW"
        self.focus_frame = self.ref = self.event_id = self.ready_id = None
        self.hearing = self.voice_end = self.speech = None
        self.action = self.nonce = self.total = None
        self.first = self.acoustic = self.played = self.terminal_reason = None
        self.sources = (SourceRevision(scope.source_id, scope.epoch),)
        self.hearing_source = scope.hearing_source or self.sources[0]
        self.visual_ref = None
        self._look_registration = None
        self.heard_key = None
        self.confirmed_units = self.confirmed_chunks = self.tts_chunks = None
        self.cut_detected = self.device_stop = None
        self.core_queue = self.cp1_queue = "NOT_ATTEMPTED"
        self.focus_until = None
        self.attempt = 0
        self.fenced = self.stop_requested = False

    def _note(self, event, **fields):
        s = self.scope
        self.observe(dict(requestId=s.request_id, body=s.body_id, session=s.session, source=s.source_id,
                          transportRequestId=self.focus_frame.header.message_id if self.focus_frame else None,
                          epoch=s.epoch, consentRevision=s.consent_revision,
                          booking=self.left.session, event=event, clock=self.clock_domain,
                          mono_s=self.clock(), **fields))

    def _allowed(self, use, ref=None):
        try:
            return (not self.fenced and self.allowed(self.scope, use, ref) is True
                    and all(self.allowed(self.scope, "source", source) is True
                            for source in {*self.sources, self.hearing_source})
                    and not self.fenced)
        except Exception:
            return False

    def _gate(self, use, ref=None):
        if self._allowed(use, ref):
            return True
        self.invalidate("consent_or_source_changed")
        return False

    def _body(self, record):
        return (record.get("body_id"), record.get("session")) == (self.scope.body_id, self.scope.session)

    def permits(self, use, ref=None):
        """Trusted acquisition/retention owner checks before reading the registered input."""
        return use in ("hear", "vision") and self._allowed(use, ref)

    def hear(self, record, admit, *, origin: SourceRevision, voice_end: VoiceEnd | None = None):
        """Pass the original record to Core.receive once (or its already-bound admission)."""
        if self.phase != "NEW" or origin != self.hearing_source or not self._body(record) or not self._gate("hear"):
            return False
        if (record.get("iface"), record.get("kind"), record.get("sense")) != ("edge-perception/0.3", "observed", "mic"):
            return False
        self.phase = "ADMITTING"
        try:
            result = admit(record)
        except Exception:
            self.lost("core_ingress")
            raise
        if self.fenced or not self._gate("hear"):
            return False
        if (result.get("outcome"), result.get("salient"), result.get("code")) != ("ADMITTED", "heard", None) or (
                record.get("self_output") is not False or record.get("stage") != "final"
                or record.get("retain") != "text" or record.get("addressed", {}).get("value") != "to_her"
                or not isinstance(record.get("content"), str) or not record.get("content")):
            self.phase = "NO_CURRENT_HEARING"
            self._note("hearing_unavailable", ingress=result.get("outcome"))
            return False
        # Only the admitted words and source facts go to A. No raw_ref, samples or words go to B.
        self.hearing = {k: record[k] for k in ("seq", "track_id", "lang", "content", "clock", "t_start", "t_end")}
        self.heard_key = (record["seq"], record["track_id"], record["clock"])
        self.phase = "HEARD"
        self._note("heard", seq=record["seq"], track=record["track_id"], heardSource=asdict(origin), edgeClock=record["clock"],
                   segmentEnd=record["t_end"])
        if voice_end is not None:
            self.mark_voice_end(voice_end)
        return True

    def mark_voice_end(self, mark: VoiceEnd):
        # The physical estimate can arrive after ASR. It can straddle the VAD endpoint.
        if (self.heard_key != (mark.seq, mark.track_id, mark.clock) or not mark.track_id
                or (mark.body_id, mark.session, mark.source_id) != (
                    self.scope.body_id, self.scope.session, self.hearing_source.source_id)
                or not seconds(mark.low_s) or not seconds(mark.high_s) or mark.high_s < mark.low_s
                or self.voice_end is not None or not self._allowed("hear")):
            return False
        self.voice_end = mark
        self._note("last_voice_interval", edgeClock=mark.clock, low=mark.low_s, high=mark.high_s)
        return True

    def _admit_look(self, record, admit, ref):
        if (self.phase != "HEARD" or self.visual_ref is not None or not self._body(record)
                or (record.get("kind"), record.get("status")) != ("look_result", "seen")
                or (ref.source_id, ref.epoch) != (self.scope.source_id, self.scope.epoch)
                or not self._gate("vision", ref)):
            return False
        self.visual_ref = ref
        self.phase = "REGISTERING_LOOK"
        admission = admit(record)
        if self.fenced:
            return False
        if (admission.get("outcome"), admission.get("code")) != ("ADMITTED", None):
            self.phase = "HEARD"
            self._note("look_unavailable", ingress=admission.get("outcome"))
            return False
        return self._gate("vision", ref)

    def _finish_look(self, ref, seq):
        if self.phase != "REGISTERING_LOOK" or not self._gate("vision", ref):
            return False
        self.phase = "HEARD"
        self._note("visual_handover", ref=asdict(ref), seq=seq)
        return True

    def see(self, record, admit, ref: EventRef, register):
        """Register with a synchronous owner. Distributed registration uses see_async."""
        try:
            if not self._admit_look(record, admit, ref):
                return False
            seq = record["seq"]
            result = register(self.scope, ref, record, lambda: self._allowed("vision", ref))
            if isawaitable(result):
                if iscoroutine(result):
                    result.close()
                raise TypeError("asynchronous LOOK registration requires see_async")
            return self._finish_look(ref, seq)
        except Exception:
            if not self.fenced:
                self.lost("visual_handover")
            raise

    def _registration_settled(self, task):
        self._look_registration = None
        if not task.cancelled():
            task.exception()  # A late transport failure can arrive after the caller has left.

    async def see_async(self, record, admit, ref: EventRef, register):
        """Wait for A's receipt under the conversation task's own cancellation boundary."""
        registration = revoked = None
        try:
            if not self._admit_look(record, admit, ref):
                return False
            seq = record["seq"]
            owner = current_task()
            if owner.cancelling():
                raise CancelledError()

            loop = get_running_loop()
            def retracted(withdrawn):
                if not loop.is_closed():
                    loop.call_soon_threadsafe(self.on_retracted, withdrawn)

            with self.left.watch_capture_registration(ref, retracted) as revoked:
                def current():
                    return not owner.cancelling() and not revoked.is_set() and self._allowed("vision", ref)

                registration = ensure_future(register(self.scope, ref, record, current))
                self._look_registration = registration
                registration.add_done_callback(self._registration_settled)
                # A transport may finish an already committed registration during cancellation.
                installed = await shield(registration)
                if owner.cancelling():
                    raise CancelledError()
                if revoked.is_set():
                    self.on_retracted(ref)
                if self.fenced:
                    return False
                if installed != ref:
                    raise BridgeError("missing A registration for this visual event")
                return self._finish_look(ref, seq)
        except (Exception, CancelledError):
            try:
                if revoked is not None and revoked.is_set():
                    self.on_retracted(ref)
                if not self.fenced:
                    self.lost("visual_handover")
            finally:
                if registration is not None:
                    registration.cancel()
            raise

    def focus(self, focus: Focus, send, *, ttl_ms: int):
        if self.phase != "HEARD" or not self._gate("hear") or not self._gate("focus"):
            return False
        self.sources = tuple(sorted(set(self.sources).union(focus.allowed_sources)))
        if not self._gate("focus"):
            return False
        self.focus_until = self.left.now() + (ttl_ms - self.left.clock_error) / 1000
        self.focus_frame = self.left.focus(self.scope.source_id, self.scope.epoch, focus, ttl_ms=ttl_ms)
        self.phase = "UNSENT_FOCUS"
        return self.send_focus(send)

    def send_focus(self, send):
        """Only an original frame proved unsent can be handed over again."""
        if self.phase != "UNSENT_FOCUS" or not self._gate("hear") or not self._gate("focus"):
            return False
        frame = self.focus_frame
        if self.left.now() >= self.focus_until or self.left.wall_ms() + self.left.clock_error >= frame.header.expires_ms:
            self.invalidate("focus_expired")
            return False
        self.attempt += 1
        self.phase = "WAIT_EVENT"  # a local transport may call receive_event before returning
        self._note("focus_send", heardSeq=self.heard_key[0], track=self.heard_key[1], attempt=self.attempt)
        try:
            send(frame)
        except DefinitelyNotSent:
            if self.phase == "WAIT_EVENT":
                self.phase = "UNSENT_FOCUS"
                self._note("focus_not_sent", attempt=self.attempt)
            return False
        except Exception:
            self.lost("focus_handover")
            raise
        return not self.fenced

    def _expected(self, h):
        return (self.phase == "WAIT_EVENT" and not self.fenced and h.kind in ("miss", "event")
                and h.session == self.left.session and h.in_reply_to == self.focus_frame.header.message_id
                and (h.source_id, h.epoch) == (self.scope.source_id, self.scope.epoch))

    def receive_event(self, frame: Frame, send_ready):
        """SocketChannel path. RegisteredLink already performed this receive; use accept_inbound there."""
        h = frame.header
        if not self._expected(h):
            self._note("unrelated_frame")
            return False
        ref = h.ref() if h.kind == "event" else None
        if not set(h.sources).issubset(self.sources) or not self._gate("read", ref):
            return False
        try:
            ready = self.left.receive(frame)
        except Exception:
            self.lost("event_receive")
            raise
        return self._accept(h, ready, send_ready)

    def accept_inbound(self, inbound, send_ready, *, clock_domain):
        """Use the actual Inbound returned by RegisteredLink.receive, routed by the focus parent."""
        h = inbound.header
        if not self._expected(h):
            # A targeted late event may already have staged. Discard only this conversation's mount.
            if (h.kind == "event" and h.session == self.left.session and self.focus_frame
                    and h.in_reply_to == self.focus_frame.header.message_id and h.message_id != self.event_id):
                self.left.release_mount(h.message_id)
            return False
        self._note("registered_receive", peerClock=clock_domain, arrivedNs=inbound.arrived_ns,
                   acceptedNs=inbound.accepted_ns, eventMessage=h.message_id)
        return self._accept(h, inbound.reply, send_ready)

    def _accept(self, h, ready, send_ready):
        if h.kind == "miss" and ready is None:
            self.phase = "MISS"
            self._note("focus_miss", focusId=h.in_reply_to)
            return False
        self.ref, self.event_id = h.ref(), h.message_id
        try:
            if (self.fenced or not set(h.sources).issubset(self.sources)
                    or not self._gate("focus", self.ref) or not self._gate("read", self.ref)):
                self.left.release_mount(self.event_id)
                return False
            if (ready is None or ready.header.kind != "ready" or ready.header.session != h.session
                    or ready.header.in_reply_to != h.message_id or ready.header.ref() != self.ref
                    or ready.header.sha256 != h.sha256):
                raise BridgeError("missing bound device-readable ACK")
            self._note("event_mounted", focusId=h.in_reply_to, eventMessage=h.message_id, ref=asdict(self.ref))
            self.phase = "SENDING_READY"
            send_ready(ready)
            if self.fenced or not self._gate("read", self.ref):
                return False
            self.ready_id, self.phase = ready.header.message_id, "READY"
            self._note("ready_handover", eventMessage=h.message_id, readyId=ready.header.message_id)
            return True
        except Exception:
            self.lost("event_or_ready")
            raise

    def current_output(self):
        """Final guard for the Core journal and the local TTS queue."""
        if self.phase not in ("DECIDING", "CONSUMED", "WAIT_SAY", "OFFERING_SAY", "QUEUED") or not all((
                self._allowed("hear"), self._allowed("read", self.ref), self._allowed("say", self.ref))):
            return False
        try:
            return self.left.with_mount(self.event_id, lambda _: True) is True
        except BridgeError:
            return False

    def consume(self, operation):
        """Consume an activated A handle at its real port; the operation runs outside the peer lock."""
        if self.phase != "READY" or not self._gate("hear") or not self._gate("read", self.ref):
            return None
        self.phase = "DECIDING"
        try:
            self._note("a_read_started", eventMessage=self.event_id, aMono=self.left.now())
            value = self.left.with_mount(self.event_id,
                lambda handle: operation(self.scope, handle, dict(self.hearing)))
            if self.fenced or not self._gate("hear") or not self._gate("read", self.ref):
                return None
            self._note("a_read_returned", eventMessage=self.event_id, aMono=self.left.now())
            self.hearing, self.phase = None, "CONSUMED"
            return value
        except Exception:
            self.lost("a_consumption")
            raise

    def consume_station(self, business, out, *, client_uid, nonce):
        """Business.consume writes the booked A4 single-token native evidence. It does not select speech."""
        if business.ctx.role != "A" or business.peers.get("event30") is not self.left:
            raise BridgeError("consumer is not the registered A event30 peer for this turn")
        return self.consume(lambda _, handle, __:
            business.consume(out, handle, self.event_id, client_uid, nonce))

    def decide(self, infer, publication):
        selected = self.consume(infer)
        return self.phase == "CONSUMED" and self.publish_selection(selected, publication)

    def publish_selection(self, selected: Speech | None, publication):
        """Offer A's actual dialogue decision to the existing Core ingress queue."""
        if self.phase != "CONSUMED" or self.fenced:
            return False
        if selected is None:
            self.left.release_mount(self.event_id)
            self.phase = "SILENT"
            self._note("a_silent")
            return True
        if not isinstance(selected, Speech) or selected.option not in ("SPEAK", "ASK") or (
                selected.lang not in ("zh", "en", "ja") or not selected.text.strip()):
            raise ValueError("unsupported selection from A")
        if not self._gate("say", self.ref):
            return False
        self.speech, self.phase = selected, "WAIT_SAY"
        try:
            port = ScopedPublication(publication(self.scope, selected), self.current_output)
            try:
                self.left.publish_if_current(self.event_id, port)
            finally:
                self.core_queue = port.visibility
            self._note("core_decision_queued")
            return True
        except Full:
            self.dispatch_result("NOT_SENT")
            return False
        except Exception:
            if self.core_queue == "NOT_SENT":
                self.invalidate("withdrawn_before_core_publication")
            else:
                self.lost("a_publication")
            raise

    def dispatch_result(self, state):
        """Result of the original Core.port.commit, after its input queue was drained."""
        if state == "HANDED_OVER":
            self._note("core_say_handed_over")
        elif state == "NOT_SENT" and self.phase == "WAIT_SAY":
            self.left.release_mount(self.event_id)
            self.speech, self.phase = None, "NOT_SENT"
            self._note("core_say_not_sent")
        elif state != "NOT_SENT" or self.action:
            self.lost("core_dispatch")

    def queue_say(self, request_id, cmd, port):
        """The visible commit on CP1 is the original event queue's put_nowait."""
        if (request_id != self.scope.request_id or self.phase != "WAIT_SAY" or not self._body(cmd)
                or (cmd.get("iface"), cmd.get("kind")) != ("edge-perception/0.3", "say")
                or (cmd.get("text"), cmd.get("lang")) != (self.speech.text, self.speech.lang)
                or not cmd.get("action") or not cmd.get("nonce")):
            return False
        if not self.current_output():
            self.invalidate("stale_before_queue")
            return False
        self.action, self.nonce, self.total = cmd["action"], cmd["nonce"], len(cmd["text"])
        self.phase = "OFFERING_SAY"
        scoped = ScopedPublication(port, self.current_output)
        try:
            try:
                self.left.publish_if_current(self.event_id, scoped)
            finally:
                self.cp1_queue = scoped.visibility
        except Full:
            self.left.release_mount(self.event_id)
            self.speech, self.phase = None, "NOT_SENT"
            self._note("cp1_not_enqueued", action=self.action)
            return False
        except Exception:
            if self.cp1_queue == "NOT_SENT":
                self.invalidate("withdrawn_before_cp1_publication")
            else:
                self.lost("tts_handover")
            raise
        if self.phase == "OFFERING_SAY":
            self.phase = "QUEUED"
        self._note("cp1_command_queued", action=self.action)
        return True

    def _matches(self, record):
        return self.action is not None and self._body(record) and (
            record.get("action"), record.get("nonce")) == (self.action, self.nonce)

    def first_audio(self, identity, *, clock, at):
        """Only the original device's play_start (or CP1's t_first_audio) calls this."""
        if not self._matches(identity) or self.first is not None or not isinstance(clock, str) or not clock or not seconds(at):
            return False
        self.first = (clock, at)
        self._note("device_first_sample", action=self.action, deviceClock=clock, deviceSeconds=at)
        return True

    def progress(self, identity, units, chunks):
        """Device-confirmed lower bound; never guesses the words inside a cut chunk."""
        if (not self._matches(identity) or self.played is not None or type(units) is not int
                or not 0 < units <= self.total or type(chunks) is not int or chunks <= 0
                or self.confirmed_units is not None and units <= self.confirmed_units):
            return False
        self.confirmed_units, self.confirmed_chunks = units, chunks
        self._note("device_prefix", action=self.action, confirmedUnits=units, wholeChunks=chunks)
        return True

    def playback(self, record, admission):
        """Observe the existing Core ingress result for this one terminal cursor."""
        if (self.played is not None or not self._matches(record) or record.get("kind") != "playback"
                or record.get("iface") != "edge-perception/0.3" or admission.get("outcome") != "ADMITTED"
                or admission.get("code") is not None):
            return False
        count, reason = record.get("played_units"), record.get("interrupted_by")
        if (type(count) is not int or not 0 <= count <= self.total or record.get("total_units") != self.total
                or record.get("complete") is not (count == self.total)
                or (reason is None) != (count == self.total)
                or reason not in (None, "speech_to_her", "stopped", "voice_off", "fault")):
            return False
        if self.confirmed_units is not None and count < self.confirmed_units:
            self.lost("conflicting_device_cursors")
            return False
        self.left.release_mount(self.event_id)
        self.speech = None
        self.played, self.terminal_reason = count, reason
        self.phase = "COMPLETED" if reason is None else "UNKNOWN" if reason == "fault" else "INTERRUPTED"
        self._note("device_cursor", action=self.action, playedUnits=count, totalUnits=self.total,
                   interruptedBy=reason, deviceClock=record["clock"], deviceSeconds=record["t_end"])
        return True

    def _halt(self, reason):
        self.fenced = True
        self.hearing = self.speech = None
        try:
            self._stop_if_active(reason)
        finally:
            if self.event_id:
                self.left.release_mount(self.event_id)

    def _stop_if_active(self, reason):
        if self.action and self.cp1_queue != "NOT_SENT" and self.played is None and not self.stop_requested:
            self.stop_requested = True
            try:
                if self.stop(self.scope, self.action, self.nonce, reason) is False:
                    self._note("stop_target_unconfirmed", action=self.action)
            except Exception:
                self.phase = "UNKNOWN"
                self._note("stop_unconfirmed", action=self.action)
                raise

    def invalidate(self, reason):
        """Registered consent/source/supersession or human barge-in callback; cleanup is always permitted."""
        if self.fenced:
            return
        if self.played is None:
            self.phase = "AWAIT_STOP" if self.action and self.cp1_queue != "NOT_SENT" else "FENCED"
        try:
            self._halt(reason)
        finally:
            self._note("invalidated", reason=reason)

    def lost(self, stage):
        if self.played is None:
            self.phase = "UNKNOWN"
        try:
            self._halt(stage)
        finally:
            self._note("lost", stage=stage)

    def on_retracted(self, ref: EventRef):
        """Call after Root authenticates a retract and invalidates its handles."""
        match = self.ref
        if match is None and self.focus_frame is not None:
            f = parse_focus(self.focus_frame.payload)
            if f.event_id is not None:
                match = EventRef(self.scope.source_id, f.event_id, f.version, self.scope.epoch)
        pending = self.visual_ref if self.phase in ("REGISTERING_LOOK", "HEARD") else None
        candidates = [r for r in (pending, match) if r is not None]
        if match is not None and match in self.left.access.records:
            candidates.extend(self.left.access.ancestors(match))
        if any((r.source_id, r.epoch, r.event_id) == (ref.source_id, ref.epoch, ref.event_id)
               and r.version <= ref.version for r in candidates):
            self.invalidate("event_retracted")

    def on_source_withdrawn(self, source: SourceRevision):
        if any(s.source_id == source.source_id and s.revision <= source.revision for s in (*self.sources, self.hearing_source)):
            self.invalidate("source_withdrawn")

    def tick(self):
        """Called on lease/consent changes and while the device has queued work."""
        if self.phase in ("DECIDING", "CONSUMED", "WAIT_SAY", "OFFERING_SAY", "QUEUED") and not self.current_output():
            self.invalidate("output_authority_expired")
        elif self.phase == "REGISTERING_LOOK" and not self._allowed("vision", self.visual_ref):
            self.invalidate("visual_authority_expired")
        elif self.phase in ("HEARD", "REGISTERING_LOOK", "UNSENT_FOCUS", "WAIT_EVENT", "READY") and not self._allowed("hear"):
            self.invalidate("hearing_authority_expired")

    def acoustic_arrival(self, identity, *, clock, at, error_s):
        if (not self._matches(identity) or self.acoustic is not None or not isinstance(clock, str)
                or not clock or not seconds(at) or not seconds(error_s)):
            return False
        self.acoustic = (clock, at, error_s)
        self._note("matched_speaker_return", deviceClock=clock, deviceSeconds=at, errorSeconds=error_s)
        return True

    def result(self):
        latency = acoustic_latency = None
        if self.voice_end and self.first and self.voice_end.clock == self.first[0]:
            latency = [self.first[1] - self.voice_end.high_s, self.first[1] - self.voice_end.low_s]
        if self.voice_end and self.acoustic and self.voice_end.clock == self.acoustic[0]:
            _, at, error = self.acoustic
            acoustic_latency = [at - error - self.voice_end.high_s, at + error - self.voice_end.low_s]
        return dict(requestId=self.scope.request_id, phase=self.phase, fenced=self.fenced,
                    coreQueue=self.core_queue, cp1Queue=self.cp1_queue, ttsChunksQueued=self.tts_chunks,
                    stopRequested=self.stop_requested, cutDetected=self.cut_detected, deviceStop=self.device_stop,
                    focusId=self.focus_frame.header.message_id if self.focus_frame else None,
                    eventMessage=self.event_id, readyId=self.ready_id, action=self.action, firstDeviceSample=self.first,
                    lastVoiceToDeviceSeconds=latency, lastVoiceToAcousticSeconds=acoustic_latency,
                    playedUnits=self.played, totalUnits=self.total,
                    interruptedBy=self.terminal_reason, confirmedPrefixUnits=self.confirmed_units,
                    lastWholeChunk=self.confirmed_chunks)
