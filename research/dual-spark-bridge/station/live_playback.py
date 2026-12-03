"""Field16 adapter for one model selection, its Core SAY command, and the original CP1 callbacks."""
from dataclasses import asdict
import os
from pathlib import Path

from cp1_host import CP1Playback
from duplex_contract import digest, fsdir, hexd, need, parse, put, raw


def _generation(path, turn, say, core_bytes):
    need(path.name == digest(raw(turn.scope.request_id)) and path.is_dir(), "wrong playback evidence directory")
    intent = parse((path / "intent.json").read_bytes())
    need(intent["scope"] == asdict(turn.scope) and intent["peer_session"] == turn.left.session
         and (intent["focus_id"], intent["event_id"], intent["ready_id"])
         == (turn.focus_frame.header.message_id, turn.event_id, turn.ready_id),
         "playback and model intent refer to different reads")
    generation = {k: intent["request"][k] for k in ("request_id", "client_uid", "nonce")}
    sealed = (path / "selection.json").read_bytes()
    selection = parse(sealed)
    need(all(selection[k] == v for k, v in generation.items()) and selection["choice"] == "SAY"
         and selection["finish_reason"] == "stop" and selection["text_sha256"] == digest(say["text"].encode())
         and selection["language"] == say["lang"] and (selection["event_id"], selection["ready_id"])
         == (turn.event_id, turn.ready_id), "device SAY differs from the sealed model sample")
    selection_sha = digest(sealed)
    core = parse(core_bytes)
    need(core == dict(request_id=turn.scope.request_id, client_uid=generation["client_uid"],
                      model_nonce=generation["nonce"], selection_sha256=selection_sha,
                      body_id=say["body_id"], session=say["session"], action=say["action"], nonce=say["nonce"],
                      text_sha256=selection["text_sha256"], lang=say["lang"]),
         "action or nonce differs from the actual Core forward")
    return dict(generation, selection_sha256=selection_sha, core_command_sha256=digest(core_bytes))


def queue_core_say(directory, turn, output, request_id, command, *, receipt, receipt_sha256):
    """Receive the private receipt from the authenticated Core forward, beside the unmodified v0.3 command."""
    path = Path(directory)
    if request_id != turn.scope.request_id:
        return False
    need(type(receipt) is bytes and 0 < len(receipt) <= 4096 and digest(receipt) == hexd(receipt_sha256),
         "unbound Core receipt")
    _generation(path, turn, command, receipt)
    command_path = path / "core-command.json"
    try:
        stream = command_path.open("xb")
    except FileExistsError:
        need(command_path.read_bytes() == receipt, "different or incomplete existing Core action")
    else:
        with stream:
            stream.write(receipt)
            stream.flush()
            os.fsync(stream.fileno())
        fsdir(path)
    return output.queue(turn, request_id, command)


class PlaybackReceipt:
    """Save only events accepted by the original CP1 playback and Core ingress."""
    def __init__(self, directory, turn, native_turn, link):
        self.port = CP1Playback(turn, native_turn, link)
        self.path = Path(directory)
        self.turn = turn
        self.generation = _generation(self.path, turn, native_turn.core["say"],
                                      (self.path / "core-command.json").read_bytes())

    def device_event(self, link, row):
        accepted = self.port.device_event(link, row)
        if accepted and row.get("ev") == "play_start":
            put(self.path / "first-device.json", dict(generation=self.generation,
                **self.port.identity, clock="edge-mono", original=row))
        return accepted

    def progress(self, native_turn):
        return self.port.progress(native_turn)

    def terminal(self, record, admission, measure=None):
        if not self.port.terminal(record, admission, measure):
            return False
        put(self.path / "device-terminal.json", dict(generation=self.generation, utt=self.port.utt,
            original=record, ingress=admission, device_measure=measure, result=self.turn.result()))
        return True
