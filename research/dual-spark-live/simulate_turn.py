"""CPU fixture for the registered CP1/Core/duplex interfaces; run from an external test root."""
from __future__ import annotations

from collections import Counter
from contextlib import contextmanager, nullcontext
from dataclasses import replace
from queue import Queue, Full
from threading import Event, Thread
import multiprocessing
import hashlib
import io
import json
import os
from pathlib import Path
import socket
import subprocess
import sys
from types import SimpleNamespace

from PIL import Image
import core_link
import core_mode
import look_frame
from bridge_index import ArchiveIndex
from galatea_duplex.publication import QueuePublication
from galatea_duplex.link import RegisteredLink
from galatea_duplex.wire import BridgeError
from galatea_duplex.catalogue import Capture, CaptureAccess
from galatea_duplex.contracts import EventRef, SourceRevision
from galatea_duplex.peer import Peer
from galatea_duplex.stream import SocketChannel
from cp1_host import CP1Output, CP1Playback, gaze_focus, mouth_end
from realtime_edge import DefinitelyNotSent, LiveTurn, Scope, Speech

BODY, SESSION, SOURCE = "fixture-body", "conversation-1", "public-fixture"
REF = EventRef(SOURCE, "drawn-square", 2, 7)
SOURCE_REV = SourceRevision(SOURCE, 7)
PAYLOAD = b"synthetic-visual-activation"
DIGEST = hashlib.sha256(PAYLOAD).hexdigest()
CLAUSES = ("第一句🛰。", "第二句。")
WORDS = "请看这个合成方块。"
SCOPE = Scope("edge-request-1", BODY, SESSION, SOURCE, 7, 3)


@contextmanager
def core():
    proc = subprocess.Popen([os.environ.get("GALATEA_NODE", "node"), Path(__file__).with_name("synthetic_core.mjs")],
                            stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True)
    def call(op, **fields):
        proc.stdin.write(json.dumps(dict(op=op, **fields), ensure_ascii=False) + "\n")
        proc.stdin.flush()
        answer = json.loads(proc.stdout.readline())
        if "error" in answer:
            raise RuntimeError(answer["error"])
        return answer["ok"]
    try:
        assert call("open")["outcome"] == "ADMITTED"
        yield call
    finally:
        proc.stdin.close()
        proc.stdout.close()
        assert proc.wait(timeout=10) == 0


def synthetic_look(call):
    gaze = dict(x=0.5, y=0.25, zoom=2)
    command = call("look", id="synthetic-look", gaze=gaze)
    image = Image.new("RGB", (192, 192), "white")
    image.paste("blue", (72, 32, 110, 80))
    buf = io.BytesIO()
    image.save(buf, "JPEG")
    pair = look_frame.look_pair(buf.getvalue(), gaze)
    values, known = look_frame.features(pair, gaze)
    reply = dict(ok=True, t=100, clock="edge-mono", frame=dict(source="synthetic", sourceEpoch="fixture-frame",
                 sampleSeq=1, t=100, clock="edge-mono", width=192, height=192), crop=pair["crop"],
                 features=dict(sourceVersion="edge-visual-features/1", sourceEpoch="fixture-frame",
                               sampleSeq=1, values=values, known=known), lightReference=None,
                 images=[look_frame.data_url(pair[k]) for k in ("coarse", "detail")])
    env = look_frame.look_envelope(reply, {}, command["action"], command["nonce"], gaze, 100)
    return dict(env, body_id=BODY, session=SESSION, seq=4)


class WatchedQueue(Queue):
    def __init__(self):
        super().__init__(maxsize=1)
        self.waiting = Event()

    def put_nowait(self, item):
        try:
            return super().put_nowait(item)
        except Full:
            self.waiting.set()
            raise


def withdraw_while_full(target, offer, withdraw):
    target.put_nowait("already-present")
    def revoke():
        assert target.waiting.wait(2), "producer did not reach actual full queue"
        withdraw()
        assert target.get(timeout=2) == "already-present"
    worker = Thread(target=revoke)
    worker.start()
    try:
        try:
            offer()
        except BridgeError:
            pass
        else:
            raise AssertionError("publication survived withdrawal")
    finally:
        worker.join(3)
    assert not worker.is_alive() and target.empty()


class SimMount:
    active = False
    revoked = None
    def retract(self, ref):
        self.revoked = ref
    def stage(self, ref, payload):
        assert ref == REF and bytes(payload) == PAYLOAD
        return self
    def activate(self):
        self.active = True
    def discard(self):
        self.active = False


class SimMode:
    """The device owner exposes the same command, current utterance and stop-receipt interfaces as CoreMode."""
    def __init__(self):
        self.link = SimpleNamespace(body_id=BODY, session=SESSION, cmd_opp={})
        self.arrived, self.stats = {}, Counter()
        self.last_heard = self.body_controls = self.cut_seq = self.cut_pending = self.first_reply = None
        self.tts_presynth = self.stopping = False
        self.led = lambda _: None
        self.d = SimpleNamespace(cur=None, interrupt=self.interrupt, ev_q=multiprocessing.Queue(maxsize=2))
        self.queue, self.stops = [], []
        self.starts = 0

    command = core_mode.CoreMode.command

    def start_say(self, c):
        assert not self.d.cur and c["text"] == "".join(CLAUSES)
        spans = [dict(seq=i, off0=sum(map(len, CLAUSES[:i])), off1=sum(map(len, CLAUSES[:i+1])), exact=True)
                 for i in range(len(CLAUSES))]
        self.d.cur = SimpleNamespace(utt=13, core=dict(say=c, spans=spans), closed=False,
                                     chunks=[dict(state="queued", tts=dict(reason="eos")) for _ in spans])
        self.starts += 1

    def interrupt(self, why):
        self.stops.append(why)

    def stop_receipt(self, cmd):
        self.stops.append(cmd["action"])


def verify(case):
    trace, permissions = [], {"active": True}
    mount, mode = SimMount(), SimMode()
    mp_queue = mode.d.ev_q
    bank = {}
    index = ArchiveIndex("booked-link-xyz", lambda grant: grant == SOURCE_REV, bank.get,
                         now_ns=lambda: 37_000_000_000)
    def register(scope, ref, observation, current):
        assert scope == SCOPE and current() and observation["frame"]["source"] == "synthetic"
        assert len(observation["images"]) == 2 and not bank
        bank[ref] = PAYLOAD
        index.register_capture(ref, sha256=DIGEST, cues=["the square in view"], sources=(SOURCE_REV,),
                               expires_ns=90_000_000_000)
    access = CaptureAccess([Capture(REF, DIGEST, (SOURCE_REV,))],
                           allows_source=lambda s, e: (s, e) == (SOURCE, 7),
                           allows_event=lambda ref: ref == REF, allows_push=lambda _: False,
                           allows_retraction=lambda r, _: r == REF, allows_source_withdrawal=lambda r, _: r == SOURCE_REV)
    times = dict(A=10., B=37.)
    def peer(role, **config):
        return Peer(role, "booked-link-xyz", access, lambda: None, max_clock_error_ms=1,
                    wall_ms=lambda: 200_000, monotonic=lambda: times[role], **config)
    a, b = peer("A", receiver=mount), peer("B", index=index)
    pair = socket.socketpair()
    wire_a, wire_b = (SocketChannel(s, timeout=2) for s in pair)
    edge = CP1Output(mode)
    def allowed(scope, purpose, ref):
        return scope == SCOPE and permissions["active"] and (purpose != "source" or ref == SOURCE_REV)
    live = LiveTurn(SCOPE, a, allowed=allowed, stop=edge.stop, observe=trace.append)
    result = {}
    try:
        with core() as call:
            # CP1 produces the unmodified v0.3 heard record. The test Core assigns the original source sequence.
            bare = core_link.heard_record(dict(content=WORDS, t_start=99., t_end=100., lang="zh", seq=11,
                    track_id="synthetic-speaker", confidence=.9, addressed=dict(value="to_her", confidence=.95)), True)
            record = dict(bare, iface="edge-perception/0.3", body_id=BODY, session=SESSION, seq=2)
            def admit(r):
                got = call("hear", record=r)
                assert got["record"] == r
                return got["ingress"]
            assert not live.hear(dict(record, session="other-turn"), lambda _: 1/0, origin=SOURCE_REV)
            assert not live.hear(record, lambda _: 1/0, origin=SourceRevision("other-source", 7))
            if case == "denied":
                permissions["active"] = False
                assert not live.hear(record, lambda _: 1/0, origin=SOURCE_REV) and not mode.starts
                return live.result(), trace
            assert live.hear(record, admit, origin=SOURCE_REV)
            end = dict(ev="floor_mouth_end", body_id=BODY, session=SESSION, seq=record["seq"],
                       status="mic_activity_interval", end_low_ms=99950., end_high_ms=99960.)
            assert not mouth_end(live, dict(end, session="old-turn"))
            if case != "missing_clock":
                assert mouth_end(live, end)
            view = synthetic_look(call)
            def admit_look(r):
                got = call("seen", envelope=r)
                assert got["record"] == r and got["ingress"]["salient"] == "visual"
                return got["ingress"]
            assert not live.see(dict(view, status="gaze_set"), lambda _: 1/0, REF, register)
            assert live.see(view, admit_look, REF, register)
            focus = gaze_focus("the square in view", view, REF)
            if case == "lost_focus":
                def ambiguous(frame):
                    wire_a.send(frame)
                    raise TimeoutError("synthetic transport lost confirmation")
                try:
                    live.focus(focus, ambiguous, ttl_ms=10_000)
                except TimeoutError:
                    pass
                assert wire_b.receive().header.kind == "focus" and live.phase == "UNKNOWN"
                assert not live.send_focus(wire_a.send) and not mode.starts
                return live.result(), trace
            if case == "retry":
                def unsent(_):
                    raise DefinitelyNotSent()
                assert not live.focus(focus, unsent, ttl_ms=10_000)
                assert live.send_focus(wire_a.send)
            else:
                assert live.focus(focus, wire_a.send, ttl_ms=10_000)
            if case == "miss":
                bank.clear()
            from_a = wire_b.receive()
            event = b.receive(from_a)
            assert from_a.header.message_id == live.focus_frame.header.message_id
            wire_b.send(event)
            at_a = wire_a.receive()
            unrelated = replace(at_a, header=replace(at_a.header, in_reply_to="another-focus"))
            assert not live.receive_event(unrelated, lambda _: 1/0)
            if case == "lost_ready":
                def lose_ack(frame):
                    wire_a.send(frame)
                    raise TimeoutError("synthetic ready handover uncertain")
                try:
                    live.receive_event(at_a, lose_ack)
                except TimeoutError:
                    pass
                assert b.receive(wire_b.receive()) is None and live.phase == "UNKNOWN"
                assert not mount.active and not live.send_focus(wire_a.send)
                return live.result(), trace
            if case in ("registered_inbound", "late_inbound"):
                # The registered carrier stages once while its RX slot is leased. Only its slot is simulated.
                slot = SimpleNamespace(view=memoryview(b"".join(at_a.parts())), stats={"fixture": True})
                link = RegisteredLink(SimpleNamespace(recv=lambda **_: nullcontext(slot)), clock_id="fixture-A-boot")
                inbound = link.receive(peer=a, guard=lambda: None, record=lambda *_, **__: None, expected={"event"})
                assert mount.active and inbound.reply.header.in_reply_to == event.header.message_id
                if case == "late_inbound":
                    live.invalidate("turn_superseded")
                    assert not live.accept_inbound(inbound, lambda _: 1/0, clock_domain=link.clock_id)
                    assert not mount.active and not mode.starts
                    return live.result(), trace
                ready = live.accept_inbound(inbound, wire_a.send, clock_domain=link.clock_id)
            else:
                ready = live.receive_event(at_a, wire_a.send)
            if case == "miss":
                assert not ready and live.phase == "MISS" and not mount.active and not mode.starts
                return live.result(), trace
            assert ready and mount.active
            ack = wire_b.receive()
            assert ack.header.kind == "ready" and ack.header.in_reply_to == event.header.message_id
            assert b.receive(ack) is None
            assert not live.receive_event(event, lambda _: 1/0)
            assert not live.send_focus(wire_a.send)
            if case in ("revoked_ready", "source_withdrawn"):
                # Actual Root retraction invalidates the A mount; the scoped callback also closes edge data use.
                revoke = (b.retract(REF, ttl_ms=5_000) if case == "revoked_ready"
                          else b.withdraw_source(SOURCE_REV, ttl_ms=5_000))
                wire_b.send(revoke)
                wire_a.send(a.receive(wire_a.receive()))
                assert b.receive(wire_b.receive()) is None
                if case == "revoked_ready":
                    live.on_retracted(REF)
                else:
                    live.on_source_withdrawn(SOURCE_REV)
                assert mount.revoked == REF and not mount.active and not live.decide(lambda *_: 1/0, lambda *_: 1/0)
                return live.result(), trace

            selection = Speech("".join(CLAUSES), "zh")
            def infer(scope, handle, hearing):
                assert scope == SCOPE and handle.active and hearing["content"] == WORDS
                assert hearing["seq"] == record["seq"] and "raw_ref" not in hearing
                if case == "revoked_infer":
                    permissions["active"] = False
                return None if case == "silent" else selection

            js_scope = dict(requestId=SCOPE.request_id, session=SESSION, bodyId=BODY, sourceId=SOURCE,
                            epoch=SCOPE.epoch, consentRevision=SCOPE.consent_revision)
            core_queue = WatchedQueue()
            def publication(scope, selected):
                return QueuePublication(core_queue, (scope, selected), timeout=2)
            def withdraw():
                # Use the authenticated remote control path; this must acquire the same peer lock as the publisher.
                wire_b.send(b.retract(REF, ttl_ms=5000))
                wire_a.send(a.receive(wire_a.receive()))
                assert b.receive(wire_b.receive()) is None and mount.revoked == REF
            if case == "revoked_infer":
                assert not live.decide(infer, lambda *_: 1/0) and not mode.starts and not mount.active
                return live.result(), trace
            if case == "core_full_retract":
                withdraw_while_full(core_queue, lambda: live.decide(infer, publication), withdraw)
                assert not mode.starts and live.fenced and live.core_queue == "NOT_SENT"
                return live.result(), trace
            assert live.decide(infer, publication)
            if case == "silent":
                assert live.phase == "SILENT" and core_queue.empty() and mode.starts == 0
                return live.result(), trace
            scope, selected = core_queue.get_nowait()
            if case == "revoke_before_core_drain":
                live.invalidate("source_withdrawn")
            response = call("commit", scope=js_scope, selected=vars_speech(selected), allowed=live.current_output())
            live.dispatch_result(response["dispatch"])
            if case == "revoke_before_core_drain":
                assert not response["commands"] and not mode.starts
                return live.result(), trace
            assert len(response["commands"]) == 1
            item = response["commands"][0]
            assert item["requestId"] == scope.request_id
            cmd = item["command"]
            assert not edge.queue(live, "other-request", cmd)
            if case == "cp1_full_retract":
                mode.d.ev_q = WatchedQueue()
                withdraw_while_full(mode.d.ev_q, lambda: edge.queue(live, item["requestId"], cmd), withdraw)
                assert not mode.starts and live.played is None and live.cp1_queue == "NOT_SENT"
                return live.result(), trace
            assert edge.queue(live, item["requestId"], cmd)
            assert not edge.queue(live, item["requestId"], cmd)
            assert mode.starts == 0 and live.first is None and live.played is None
            if case == "revoke_before_cp1_drain":
                live.invalidate("source_withdrawn")
            delivery = mode.d.ev_q.get(timeout=2)
            assert delivery["ev"] == "core_cmd" and delivery["command"] == cmd
            if case == "revoked_waiting_tts":
                mode.cut_pending = {"why": "fixture-busy"}
            mode.command(delivery["command"], delivery["t"])
            if case == "revoke_before_cp1_drain":
                assert not mode.starts and mode.stops == [cmd["action"]]
                return live.result(), trace
            if case == "revoked_waiting_tts":
                assert len(mode.queue) == 1 and mode.starts == 0
                # Change permission between enqueue and original start_say, without waiting for the next tick.
                permissions["active"] = False
                mode.start_say(mode.queue.pop(0))
                assert mode.starts == 0 and len(mode.stops) == 1
                return live.result(), trace
            assert mode.starts == 1 and live.played is None and live.first is None
            native = mode.d.cur
            cmd = native.core["say"]
            pb = CP1Playback(live, native, mode.link)
            queued = dict(ev="say_start", utt=native.utt, action=cmd["action"], chunks=len(native.chunks))
            assert not pb.device_event(SimpleNamespace(body_id=BODY, session=SESSION), queued)
            assert pb.device_event(mode.link, queued) and live.first is None
            assert not pb.device_event(mode.link, dict(ev="tts_packet", utt=native.utt, seq=0, t=100.150))
            assert not pb.device_event(mode.link, dict(ev="play_start", utt=99, seq=0, t=100.150))
            if case == "queued_lost":
                live.lost("playback_receipt")
                assert live.first is None and live.played is None and not live.send_focus(wire_a.send)
            else:
                if case == "cross_clock":
                    assert live.first_audio(pb.identity, clock="different-boot-mono", at=100.150)
                else:
                    assert pb.device_event(mode.link, dict(ev="play_start", utt=native.utt, seq=0, t=100.150))
                if case != "missing_clock":
                    assert pb.device_event(mode.link, dict(ev="floor_acoustic", status="matched", utt=native.utt, seq=0,
                                                arrival_ms=100175., clock_and_bin_ms=5.125))
                native.chunks[0]["state"] = "played"
                assert pb.progress(native)
                assert live.confirmed_units == len(CLAUSES[0]) and live.played is None
                if case == "cursor_lost":
                    live.lost("terminal_cursor")
                    assert live.phase == "UNKNOWN" and live.confirmed_chunks == 1
                else:
                    if case in ("barge", "revoked_playing", "expired_playing"):
                        if case == "revoked_playing":
                            permissions["active"] = False
                            live.tick()
                        elif case == "expired_playing":
                            times["A"] += 12
                            live.tick()
                        else:
                            live.invalidate("speech_to_her")
                        assert len(mode.stops) == 1
                        native.chunks[1]["state"] = "cut"
                    else:
                        native.chunks[1]["state"] = "played"
                        assert pb.progress(native)
                    units, whole = core_mode.confirmed_speech(native)
                    reason = None if whole else "speech_to_her" if case == "barge" else "stopped"
                    cursor = core_link.playback_record(cmd, units, whole, reason, 100.150, 100.45)
                    # Original nonce check; a rejected report must not terminate the action.
                    bad = call("playback", record=dict(cursor, nonce="f" * 32))
                    assert bad["ingress"]["outcome"] == "REFUSED" and not pb.terminal(bad["record"], bad["ingress"])
                    if case == "late_cursor":
                        live.lost("missing_terminal")
                        assert live.phase == "UNKNOWN" and live.played is None
                    original = call("playback", record=cursor)
                    measure = dict(clock="edge-mono", action=cmd["action"], nonce=cmd["nonce"],
                                   cut=dict(t_detect=100.42, t_stop=100.45) if reason else None)
                    assert pb.terminal(original["record"], original["ingress"], measure), original["ingress"]
                    if reason:
                        assert live.device_stop == ("edge-mono", 100.45)
                    assert not pb.terminal(original["record"], original["ingress"])
                    assert live.played == (len(selection.text) if whole else len(CLAUSES[0]))
                    snapshot = call("snapshot")
                    result["core_said"] = [x for x in snapshot["now"].get("your_output", []) if "you_said" in x]
                    assert any(x["you_said"] == cmd["text"][:units] for x in result["core_said"]), snapshot["now"]
            # Replay via the actual Core journal (same requestId, after process-local state was dropped).
            call("cold")
            duplicate = call("commit", scope=js_scope, selected=vars_speech(selection), allowed=True)
            assert duplicate["commands"] == [] and mode.starts == 1
            result.update(live.result(), physicalStarts=mode.starts)
            assert all(row["requestId"] == SCOPE.request_id and row["session"] == SESSION for row in trace)
            if case == "missing_clock":
                assert result["lastVoiceToDeviceSeconds"] is result["lastVoiceToAcousticSeconds"] is None
            if case == "cross_clock":
                assert result["lastVoiceToDeviceSeconds"] is None
            elif case == "barge":
                assert [round(x*1000, 3) for x in result["lastVoiceToDeviceSeconds"]] == [190., 200.]
                assert [round(x*1000, 3) for x in result["lastVoiceToAcousticSeconds"]] == [209.875, 230.125]
            assert not mount.active
            return result, trace
    finally:
        edge.close()
        mp_queue.close()
        mp_queue.join_thread()
        wire_a.close()
        wire_b.close()
        a.close()
        b.close()


def vars_speech(s):
    return dict(text=s.text, lang=s.lang, option=s.option)


if __name__ == "__main__":
    if not __debug__ or os.environ.get("CUDA_VISIBLE_DEVICES") != "" or not (
            os.environ.get("TEMP") == os.environ.get("TMP") == os.environ.get("TMPDIR") and os.environ.get("TMPDIR")):
        sys.exit("Use an indexed external CPU test root with TEMP/TMP/TMPDIR bound and CUDA hidden.")
    known = ("complete", "barge", "denied", "silent", "miss", "retry", "revoked_ready",
                             "lost_focus", "lost_ready", "cross_clock", "revoked_infer", "source_withdrawn",
                             "revoked_waiting_tts", "revoked_playing", "expired_playing", "queued_lost", "cursor_lost", "missing_clock",
                             "core_full_retract", "cp1_full_retract", "revoke_before_core_drain",
                             "revoke_before_cp1_drain", "late_cursor", "registered_inbound", "late_inbound")
    cases = sys.argv[1:] or known
    if not set(cases) <= set(known):
        sys.exit("Unknown synthetic case")
    for name in cases:
        facts, trace = verify(name)
        print(json.dumps(dict(case=name, fixture="synthetic", result=facts, trace=trace), ensure_ascii=False), flush=True)
