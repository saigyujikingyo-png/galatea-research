"""The first-window wave is unchanged. Close its single public source only after the last timed stage."""
from dataclasses import asdict
import time
from uuid import uuid4

from duplex_contract import fields
from galatea_duplex.catalogue import CaptureAccess
from galatea_duplex.contracts import Focus, SourceRevision
from galatea_duplex.wave import Journal
from galatea_duplex.wire import BridgeError
from station.business import Business as FirstBusiness, job_file
from station.materials import LIMITS, SOURCE, require


def selected(peer, ref):
    return peer.index.select(ref.source_id, ref.epoch, Focus("target", event_id=ref.event_id, version=ref.version),
                             request_id=uuid4().hex, expires_ns=time.monotonic_ns() + 1_000_000_000)


def close_source(business, request, out):
    c = business.ctx
    fields(request, stage="a4_large")
    fields(c.issue["w02"], terminal_source_withdrawal="B", source_epoch=1)
    grant = SourceRevision(SOURCE, 1)
    ref = business.refs["target"]
    require((ref.source_id, ref.epoch) == (grant.source_id, grant.revision), "unregistered source revision")
    log = Journal(out/"source-withdrawal.jsonl", c.role, request["stage"], request["stage_nonce"], business.link.clock_id)
    pairs = {}
    try:
        if c.role == "A":
            before = business.peers["event30"].receiver.inspect(ref)
            require(set(before["registered"]) == {"raw5", "event30"} and not before["withdrawn_all"],
                    "missing retained target registrations before source close")
            log("before_close", ref=asdict(ref), worker=before)
        for layout in ("raw5", "event30"):
            c.guard()
            peer = business.peers[layout]
            previous = peer.access
            # All timed operations use the original grant. Temporarily authorize B's one source and revision here.
            peer.access = CaptureAccess(previous.records.values(), allows_source=previous.may_read_source,
                                        allows_event=previous.may_read_event, allows_push=previous.may_push,
                                        allows_retraction=previous.may_retract,
                                        allows_source_withdrawal=lambda g, origin: g == grant and origin == "B")
            try:
                kw = dict(peer=peer, guard=c.guard, record=log)
                if c.role == "B":
                    hit = selected(peer, ref)
                    expected = business.packets[layout, "target"]
                    require(hit is not None and hit.ref == ref and hit.sha256 == expected.sha256 and
                            hit.payload.nbytes == expected.payload.nbytes, "missing B index before source close")
                    log("index_before_close", layout=layout, ref=asdict(hit.ref), sha256=hit.sha256,
                        payload_bytes=hit.payload.nbytes)
                    frame = peer.withdraw_source(grant, ttl_ms=LIMITS["ttl_ms"])
                    business.link.send(frame, **kw)
                    reply = business.link.receive(expected=("withdrawn",), **kw)
                    require(selected(peer, ref) is None, "source remains selectable in donor index")
                    log("index_after_close", layout=layout, ref=asdict(ref), selected=False)
                    first, ack = frame.header, reply.header
                else:
                    incoming = business.link.receive(expected=("withdraw",), **kw)
                    first = incoming.header
                    ack = incoming.reply.header
                    for capture in previous.records:
                        after = peer.receiver.inspect(capture)
                        require(after["withdrawn_all"] and not after["registered"] and not after["handles"],
                                "source-derived registration or mount survived withdrawal")
                        log("worker_revoked", layout=layout, ref=asdict(capture), worker=after)
                    business.link.send(incoming.reply, **kw)
                require(first.session == ack.session == peer.session and first.source_id == ack.source_id == SOURCE and
                        first.epoch == ack.epoch == 1 and ack.in_reply_to == first.message_id, "source ACK identity")
                # Both local floors must now reject an ordinary action on the other retained event.
                try:
                    if c.role == "A":
                        peer.focus(SOURCE, 1, Focus("target",event_id=ref.event_id,version=ref.version),ttl_ms=LIMITS["ttl_ms"])
                    else:
                        peer.publish(business.packets[layout,"target"],ttl_ms=LIMITS["ttl_ms"])
                except BridgeError as exc:
                    require(str(exc) == "source grant or epoch changed", "unrelated source denial")
                    log("source_closed", layout=layout, grant=asdict(grant), request_id=first.message_id,
                        ack_id=ack.message_id, session=peer.session, denial=str(exc))
                else:
                    raise ValueError("source remained usable after its withdrawal")
                pairs[layout] = [peer.session, first.message_id, ack.message_id]
            finally:
                peer.access = previous
        c.guard()
    finally:
        log.file.close()
    return {"source_controls":pairs,"source_journal":job_file(c.job,out/"source-withdrawal.jsonl")}


class Business(FirstBusiness):
    def run(self, kind, request, out):
        result = super().run(kind, request, out)
        if kind == "capture" and self.ctx.role == "B":
            from station.materials import SLOTS
            result["worker_originals"] = {
                f"{layout}-{name}": {label: job_file(self.ctx.job, out / f"{layout}-{name}-{label}.json")
                                     for label in ("intent", "return")} for layout, name in SLOTS}
        if kind == "a4_large":
            result.update(close_source(self, request, out))
        return result
