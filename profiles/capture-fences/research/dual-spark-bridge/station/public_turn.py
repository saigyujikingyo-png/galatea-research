"""A's public rehearsal uses an actual mounted dialogue request and a local decision queue."""
import asyncio
import base64
from dataclasses import asdict
from queue import Queue

from duplex_contract import fields, parse, put
from galatea_duplex.catalogue import CaptureAccess
from galatea_duplex.contracts import Focus
from galatea_duplex.publication import QueuePublication
from model.look_exchange import register_remote_look
from model.look_resident import bind_look_receiver
from realtime_edge import LiveTurn
from station.live_backend import LiveBackend
from station.materials import require


class RegisteredPublicTurn(LiveTurn):
    def admit_registered_look(self, station, backend):
        """The original Core owns the pixels and admission. A receives its authenticated identity."""
        ref, look = station.ref, station.expected_look
        binding = backend.captures.get(ref)
        if (self.phase != "HEARD" or self.visual_ref is not None or not binding or not binding["registered"]
                or binding["binding"]["ref"] != asdict(ref) or not self._gate("vision", ref)):
            return False
        fields(look, request_id=self.scope.request_id, body_id=self.scope.body_id, session=self.scope.session,
               ref=asdict(ref), consent_revision=self.scope.consent_revision)
        if station.read_committed(ref, look) is None:
            return False
        self.visual_ref = ref
        self.phase = "REGISTERING_LOOK"
        return self._finish_look(ref, look["seq"])


def left_turn(station, out, authority, record):
    b, c = station.business, station.ctx
    access = CaptureAccess((), allows_source=station.allows_source, allows_event=lambda r:r == station.ref,
                           allows_push=lambda r:False, allows_retraction=station.allows_retract,
                           allows_source_withdrawal=lambda grant,role:False)
    peer = b.port.run(bind_look_receiver, b, access)
    b.peers["event30"] = peer
    backend = LiveBackend(b, peer, out, max_tokens=c.issue["requests"]["A"]["max_tokens"], timeout=c.guard())
    b_ack = authority["acks"]["B"]
    ctl = base64.b64decode(b_ack["data"]["control_b64"], validate=True)
    ref = register_remote_look(backend, ctl, control_sha256=authority["control_sha256"], b_identity=b_ack,
                               expected_look=station.expected_look, edge_sha256=station.edge_sha256,
                               sources=(station.visual,), until_ns=station.deadline(), current=station.current,
                               committed_event=station.read_committed)
    require(ref == station.ref, "A registered a different public event")
    paths = {"registration":out / "registration.json", "link":out / "link.jsonl"}
    put(paths["registration"], backend.captures[ref])
    def allowed(scope,use,item):
        if scope != station.scope:
            return False
        c.guard()
        if use == "source":
            return item is not None and station.allows_source(item.source_id, item.revision)
        if use == "hear":
            return True
        return use in {"vision", "focus", "read", "say"} and item in (None, ref) and station.current()
    def observe(row):
        record("dialogue", dialogue=row)
    turn = RegisteredPublicTurn(station.scope, peer, allowed=allowed, observe=observe,
                                stop=lambda *args:False, clock_domain=b.link.clock_id)
    heard = parse((station.edge_root/"heard.json").read_bytes())
    fields(heard["record"], **station.book["hearing"])
    require(turn.hear(heard["record"], lambda entry:heard["ingress"], origin=station.scope.hearing_source)
            and turn.admit_registered_look(station, backend), "public HEARD or registered LOOK is unavailable")
    focus = Focus("", event_id=ref.event_id, version=ref.version, allowed_sources=(station.visual,))
    kwargs = dict(peer=peer, guard=c.guard, record=record)
    require(turn.focus(focus, lambda frame:b.link.send(frame, **kwargs), ttl_ms=station.ttl_ms(peer)),
            "public dialogue focus not submitted")
    inbound = b.link.receive(expected={"event","miss"}, **kwargs)
    require(inbound.header.kind == "event" and inbound.header.ref() == ref, "public LOOK was not retrieved")

    # Rehearse the actual queue admit and selection without sending speech to an audio device.
    queue = Queue(maxsize=1)
    def publication(scope, speech):
        require(scope == station.scope, "different dialogue publication")
        return QueuePublication(queue, speech, timeout=c.guard())
    async def decide():
        task = backend.accept(turn, inbound, publication, record=record)
        require(task is not None and turn.phase == "READY", "event not accepted by the live turn")
        ready = peer.with_mount(turn.event_id, lambda h:dict(h.ready_receipt))
        paths["ready"] = out / "ready.json"
        put(paths["ready"], ready)
        return await task

    accepted = asyncio.run(decide())
    model_dir = backend.directory(turn)
    for label in ("intent","model","end","selection","publication"):
        path = model_dir / (label+".json")
        if path.is_file():
            paths[label] = path
    require("end" in paths, "missing A terminal observation")
    end = parse(paths["end"].read_bytes())
    require(end["cleanup_confirmed"] is True, "generation termination unconfirmed")
    if "publication" in paths:
        fields(parse(paths["publication"].read_bytes()), accepted=accepted)
    spoken = 0
    if accepted:
        require("model" in paths and "selection" in paths and "publication" in paths, "unwitnessed A publication")
        selection = parse(paths["selection"].read_bytes())
        spoken = int(selection["choice"] == "SAY")
        require(queue.qsize() == spoken, "actual public queue differs from A selection")
        if spoken:
            require(queue.get_nowait() == turn.speech, "different speech in the rehearsal queue")
    else:
        require(queue.empty(), "unconfirmed selection entered the public queue")

    # Allow B to withdraw the original only after A has settled its one observed decision.
    station.settled_signal(authority, turn.ready_id, receive_on_b=False)
    retracted = b.link.receive(expected={"retract"}, **kwargs)
    require(retracted.header.ref() == ref and retracted.reply is not None, "different public withdrawal")
    turn.on_retracted(ref)
    b.link.send(retracted.reply, **kwargs)
    native = peer.receiver.inspect(ref)
    require(not native["registered"] and not native["handles"] and native["withdrawn_all"]
            and station.read_committed(ref,station.expected_look) is None, "A retained the withdrawn LOOK")
    paths["withdrawal"] = out/"withdrawal.json"
    put(paths["withdrawal"], {"role":"A","stage_nonce":station.request["stage_nonce"],"ref":asdict(ref),
                              "active_after":False,"message_id":retracted.header.message_id,
                              "ack_id":retracted.reply.header.message_id,"worker":native})
    count = dict(registrations=1, ready=1, turn_intents=int("intent" in paths), model_returns=int("model" in paths),
                 generated_tokens=end["output_count"], published_turns=int(accepted), spoken_publications=spoken,
                 withdrawals=1)
    return station.finish(out,"observed",count,paths,control_sha256=authority["control_sha256"],
                          observation={"publication_target":"public_rehearsal_queue"})
