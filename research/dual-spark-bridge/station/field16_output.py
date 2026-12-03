"""Observe Field16's original wire and owner loop for scoped CP1 playback receipts."""
from dataclasses import dataclass
from pathlib import Path
from threading import Lock

from cp1_host import CP1Output
from duplex_contract import digest, put, raw
from station.live_playback import PlaybackReceipt, _generation


@dataclass
class _Pending:
    turn: object
    path: Path
    command: dict
    generation: dict
    native: object = None
    playback: PlaybackReceipt | None = None
    wire: dict | None = None
    ingress: dict | None = None
    ledger: dict | None = None


class Field16Output(CP1Output):
    """Use with queue_core_say on an already-open CoreMode. Dialog owns all settlements."""

    def __init__(self, mode, private_root, *, timeout=1.0):
        super().__init__(mode, timeout=timeout)
        self.root = Path(private_root)
        self.link = mode.link
        self.actions = {}
        self.lock = Lock()
        self.original_write = self.link._write
        self.original_note = self.link.on_note
        self.original_handle = mode.d.handle
        self.original_ledger = mode.led
        self.original_closed = mode.turn_closed
        self.link._write = self._write
        self.link.on_note = self._note
        mode.d.handle = self._handle
        mode.led = self._ledger
        mode.turn_closed = self._turn_closed

    def queue(self, turn, request_id, command):
        if self.closing or request_id != turn.scope.request_id or self.mode.link is not self.link:
            return False
        path = self.root / digest(raw(request_id))
        command = dict(command)
        generation = _generation(path, turn, command, (path / "core-command.json").read_bytes())
        action = command["action"]
        with self.lock:
            if action in self.actions:
                return False
            self.actions[action] = _Pending(turn, path, command, generation)
        try:
            accepted = super().queue(turn, request_id, command)
        except BaseException:
            if turn.cp1_queue == "NOT_SENT":
                self._forget(action)
            raise
        if not accepted:
            self._forget(action)
        return accepted

    def _forget(self, action):
        with self.lock:
            self.actions.pop(action, None)

    def _write(self, record):
        # CoreLink has assigned the final sequence under its own lock. Forward exactly once.
        accepted = self.original_write(record)
        if accepted and record.get("kind") == "playback" and self.link is self.mode.link:
            with self.lock:
                item = self.actions.get(record.get("action"))
                if item and item.wire is None and self._key(record) == self._key(item.command):
                    item.wire = dict(record)
        return accepted

    def _note(self, note):
        # This callback runs on CoreLink's reader thread after its ordered dequeue.
        # Keep the received note here. Only the Dialog thread may settle the LiveTurn.
        if (self.link is self.mode.link and note.get("ev") == "core_ingress"
                and note.get("kind") == "playback" and type(note.get("seq")) is int):
            with self.lock:
                item = self.actions.get(note.get("action"))
                if (item and item.ingress is None and item.wire and item.wire["seq"] == note["seq"]
                        and (self.link.body_id, self.link.session) == self._key(item.command)[:2]):
                    item.ingress = dict(note)
        if self.original_note is not None:
            return self.original_note(note)

    def _native(self, native):
        command = (getattr(native, "core", None) or {}).get("say")
        if command is None or self.link is not self.mode.link:
            return None
        item = self.actions.get(command.get("action"))
        if item is None or self._key(command) != self._key(item.command):
            return None
        if item.native is None:
            item.playback = PlaybackReceipt(item.path, item.turn, native, self.link)
            item.native = native
        return item.playback if item.native is native else None

    def _turn_closed(self, native):
        # A no-voice turn can close inside start_say, before any device event.
        self._native(native)
        return self.original_closed(native)

    def _ledger(self, row):
        result = self.original_ledger(row)
        if row.get("ev") == "say_start":
            recorder = self._native(self.mode.d.cur)
            if recorder is not None:
                recorder.device_event(self.link, row)
        elif row.get("ev") == "playback":
            item = self.actions.get(row.get("action"))
            if item and item.wire and all(row.get(k) == item.wire[k] for k in
                                         ("seq", "played_units", "total_units", "complete", "interrupted_by")):
                measure = row.get("measure")
                if measure is None or (measure.get("action"), measure.get("nonce")) == self._key(item.command)[2:]:
                    item.ledger = {"cut_why": row.get("cut_why"), "measure": measure}
                    self._settle(row["action"])
        return result

    def _handle(self, event):
        kind = event.get("ev")
        native = self.mode.d.cur
        recorder = self._native(native) if kind in ("play_start", "play_end", "floor_acoustic") else None
        result = self.original_handle(event)
        if recorder is not None and event.get("utt") == native.utt:
            if kind == "play_end":
                recorder.progress(native)
            else:
                recorder.device_event(self.link, event)
        elif kind == "core_note" and event.get("note") == "core_ingress" and event.get("kind") == "playback":
            self._settle(event.get("action"))
        return result

    def _settle(self, action):
        with self.lock:
            item = self.actions.get(action)
            if item is None or item.wire is None or item.ingress is None or item.ledger is None:
                return
            del self.actions[action]
        record, ingress, measure = item.wire, item.ingress, item.ledger["measure"]
        if self.mode.link is self.link and ingress.get("outcome") == "ADMITTED" and ingress.get("code") is None:
            if item.playback is not None:
                if item.playback.terminal(record, ingress, measure):
                    return
            elif (record["played_units"] == 0 and not record["complete"]
                  and item.ledger["cut_why"] in ("app_stop", "dropped_on_cut")
                  and item.turn.playback(record, ingress)):
                # Field16 emitted the stopped cursor without ever creating an utterance.
                put(item.path / "device-terminal.json", dict(generation=item.generation, utt=None,
                    original=record, ingress=ingress, device_measure=measure, result=item.turn.result()))
                return
        item.turn.lost("unsettled_playback_receipt")

    def close(self):
        """After CP1's native drain, receive any original ACK already observed by the reader."""
        if self.closing:
            return
        for action in tuple(self.actions):
            self._settle(action)
        super().close()
        for obj, name, ours, original in (
            (self.link, "_write", self._write, self.original_write),
            (self.link, "on_note", self._note, self.original_note),
            (self.mode.d, "handle", self._handle, self.original_handle),
            (self.mode, "led", self._ledger, self.original_ledger),
            (self.mode, "turn_closed", self._turn_closed, self.original_closed),
        ):
            if getattr(obj, name) == ours:
                setattr(obj, name, original)
        with self.lock:
            unresolved = list(self.actions.values())
            self.actions.clear()
        for item in unresolved:
            if item.turn is not self.current_turn and item.turn.played is None:
                item.turn.lost("missing_playback_receipt")
