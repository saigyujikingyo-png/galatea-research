"""Field16 owner-loop bindings. Importing this module never opens its services."""
from __future__ import annotations

from galatea_duplex.contracts import Focus
from host_ports import CP1CommandPublication
from realtime_edge import VoiceEnd, seconds


def gaze_focus(cue, look, ref, *, allowed_sources=()):
    """Use the gaze on the actual admitted LOOK paired with LiveTurn.see."""
    from look_frame import check_gaze
    gaze = check_gaze(look.get("gaze"))
    if look.get("kind") != "look_result" or look.get("status") != "seen" or gaze is None:
        raise ValueError("missing original LOOK or gaze")
    return Focus(cue, (gaze["x"], gaze["y"], gaze["zoom"]), ref.event_id, ref.version, allowed_sources)


def mouth_end(turn, row):
    """field16 floor_mouth_end uses milliseconds on the same edge-mono clock as ASR."""
    key = turn.heard_key
    if (key is None or row.get("ev") != "floor_mouth_end" or row.get("status") != "mic_activity_interval"
            or key[2] != "edge-mono" or not seconds(row.get("end_low_ms"))
            or not seconds(row.get("end_high_ms"))):
        return False
    return turn.mark_voice_end(VoiceEnd(row.get("body_id"), row.get("session"), turn.hearing_source.source_id,
                                        row.get("seq"), key[1], key[2],
                                        row["end_low_ms"] / 1000, row["end_high_ms"] / 1000))


class CP1Output:
    """One registered CoreMode, on Dialog's single owner loop. CoreLink owns wire de-duplication."""

    def __init__(self, mode, *, timeout=1.0):
        self.mode, self.timeout = mode, timeout
        self.pending = {}
        self.current_turn = None
        self.closing = False
        self.original_start, self.original_command = mode.start_say, mode.command
        if isinstance(getattr(self.original_start, "__self__", None), CP1Output):
            raise ValueError("CP1 output already bound")
        mode.start_say, mode.command = self.start_say, self.command

    @staticmethod
    def _key(c):
        return (c.get("body_id"), c.get("session"), c.get("action"), c.get("nonce"))

    def _refuse(self, turn, c):
        turn.invalidate("stale_before_synthesis")
        if (self.mode.link.body_id, self.mode.link.session) == self._key(c)[:2]:
            self.mode.stop_receipt(c)

    def command(self, c, t=None):
        key = self._key(c)
        turn = self.pending.get(key)
        if turn and not turn.current_output():
            self.pending.pop(key)
            self._refuse(turn, c)
            self._detach_if_drained()
            return
        try:
            return self.original_command(c, t)
        finally:
            if turn and not any(self._key(item) == key for item in self.mode.queue):
                self.pending.pop(key, None)
            self._detach_if_drained()

    def start_say(self, command):
        turn = self.pending.pop(self._key(command), None)
        if turn is not None:
            if not turn.current_output():
                self._refuse(turn, command)
                return
            self.current_turn = turn
        return self.original_start(command)

    def _detach_if_drained(self):
        if self.closing and not self.pending and self.mode.start_say == self.start_say:
            self.mode.start_say, self.mode.command = self.original_start, self.original_command

    def close(self):
        self.closing = True
        for turn in tuple(self.pending.values()):
            turn.invalidate("output_binding_closed")
        if self.current_turn and self.current_turn.played is None:
            self.current_turn.lost("output_binding_closed")
        # Late events already visible in ev_q must still meet their original guard on drain.
        self._detach_if_drained()

    def queue(self, turn, request_id, command):
        key = self._key(command)
        if (self.closing or key in self.pending or request_id != turn.scope.request_id
                or (self.mode.link.body_id, self.mode.link.session) != key[:2]):
            return False
        self.pending[key] = turn
        port = CP1CommandPublication(self.mode.d.ev_q, command, self.timeout)
        try:
            accepted = turn.queue_say(request_id, command, port)
        except Exception:
            # Keep the fence for uncertain handovers. A proved refusal cannot arrive later.
            if turn.cp1_queue == "NOT_SENT":
                self.pending.pop(key, None)
            raise
        if not accepted:
            self.pending.pop(key, None)
        return accepted

    def stop(self, scope, action, nonce, reason):
        def matches(c):
            return (c.get("body_id"), c.get("session"), c.get("action"), c.get("nonce")) == (
                scope.body_id, scope.session, action, nonce)
        for i, c in enumerate(self.mode.queue):
            if matches(c):
                self.pending.pop(self._key(c), None)
                command = self.mode.queue.pop(i)
                if (self.mode.link.body_id, self.mode.link.session) == (scope.body_id, scope.session):
                    self.mode.stop_receipt(command)
                return True
        current = self.mode.d.cur
        if current and not current.closed and matches((getattr(current, "core", None) or {}).get("say") or {}):
            self.mode.d.interrupt("user_barge_in" if reason == "speech_to_her" else "source_stopped")
            return True
        return False


class CP1Playback:
    """Keep the native utterance/action binding when start_say creates the original turn."""

    def __init__(self, turn, native_turn, link):
        self.turn = turn
        cmd = native_turn.core["say"]
        self.identity = {key: cmd[key] for key in ("body_id", "session", "action", "nonce")}
        if not turn._matches(self.identity):
            raise ValueError("utterance does not belong to this turn")
        self.link, self.utt = link, native_turn.utt

    def device_event(self, link, row):
        if (link is not self.link or (link.body_id, link.session) != (self.turn.scope.body_id, self.turn.scope.session)
                or row.get("utt") != self.utt):
            return False
        if (row.get("ev") == "say_start" and row.get("action") == self.turn.action
                and type(row.get("chunks")) is int and row["chunks"] > 0 and self.turn.tts_chunks is None):
            self.turn.tts_chunks = row["chunks"]
            self.turn._note("tts_chunks_queued", action=self.turn.action, chunks=row["chunks"])
            return True
        if row.get("seq") != 0:
            return False
        if row.get("ev") == "play_start":
            return self.turn.first_audio(self.identity, clock="edge-mono", at=row.get("t"))
        if (row.get("ev") == "floor_acoustic" and row.get("status") == "matched"
                and seconds(row.get("arrival_ms")) and seconds(row.get("clock_and_bin_ms"))):
            return self.turn.acoustic_arrival(self.identity, clock="edge-mono",
                                             at=row["arrival_ms"] / 1000, error_s=row["clock_and_bin_ms"] / 1000)
        return False

    def progress(self, native_turn):
        """Call after Dialog consumed the audio callback and updated its actual chunk state."""
        from core_mode import confirmed_speech
        if (native_turn.utt != self.utt or not self.turn._matches(native_turn.core["say"])):
            return False
        units, _ = confirmed_speech(native_turn)
        chunks = sum(span["seq"] is not None and span["off1"] <= units for span in native_turn.core["spans"])
        return self.turn.progress(self.identity, units, chunks)

    def terminal(self, record, admission, measure=None):
        # One v0.3 playback has already gone through Core's ingress/nonce/effector ledger.
        if not self.turn.playback(record, admission):
            return False
        if measure and (measure.get("action"), measure.get("nonce")) == (
                self.identity["action"], self.identity["nonce"]):
            clock = measure.get("clock")
            self.turn.first_audio(self.identity, clock=clock, at=measure.get("t_first_audio"))
            cut = measure.get("cut")
            if isinstance(cut, dict) and clock == record["clock"]:
                if seconds(cut.get("t_detect")):
                    self.turn.cut_detected = (clock, cut["t_detect"])
                if seconds(cut.get("t_stop")):
                    self.turn.device_stop = (clock, cut["t_stop"])
        return True
