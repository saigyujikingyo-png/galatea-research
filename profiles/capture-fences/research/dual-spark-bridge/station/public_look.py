"""Resident station for the signed public two-view LOOK and its single dialogue turn."""
from dataclasses import asdict
from functools import partial
from time import monotonic_ns

from duplex_contract import certificate, child, digest, fields, file_sha, live_book, put, raw, read_pin, parse
from duplex_evidence import capture_authority
from edge_channel import POINTER, contents, station_call
from galatea_duplex.contracts import EventRef, SourceRevision
from galatea_duplex.wave import Journal
from model.look_exchange import LiveLookArchive
from realtime_edge import Scope
from station.business import job_file
from station.ipc import receive, send
from station.materials import require


class PublicLook:
    def __init__(self, business):
        self.business = business
        self.ctx = business.ctx
        self.book = live_book(read_pin(business.bundle / "live/public-live-book.json",
                                       self.ctx.issue["public_live_book_sha256"]))
        self.ref = EventRef(**self.book["ref"])
        self.visual = SourceRevision(self.ref.source_id, self.ref.epoch)
        self.scope = Scope(self.book["request_id"], self.book["body_id"], self.book["conversation_session"],
                           self.ref.source_id, self.ref.epoch, self.book["consent_revision"],
                           SourceRevision(**self.book["hearing_source"]))
        self.pointer = self.request = self.archive = None
        self.edge_root = self.ctx.job / "edge-input"

    def bind(self, request):
        c = self.ctx
        pointer = request["edge"]
        fields(pointer, path=POINTER)
        manifest = parse(read_pin(child(c.job, POINTER), pointer["sha256"]))
        fields(manifest, role=c.role, session=c.session, issue_sha256=c.issue_sha,
               delivery_nonce=pointer["delivery_nonce"])
        source = contents(self.edge_root, manifest, c.issue)
        fields(source, ref=asdict(self.ref), scope=asdict(self.scope))
        look = source["expected_look"]
        fields(look, request_id=self.scope.request_id, session=self.scope.session, body_id=self.scope.body_id,
               consent_revision=self.scope.consent_revision, source=self.book["scene"]["source"],
               source_epoch=self.book["scene"]["source_epoch"], sample_seq=self.book["scene"]["sample_seq"])
        if self.pointer is None:
            require(request["stage"] == "live_capture" and request["capture"] is None, "capture stage required")
            fields(manifest, register_sha256=certificate(request["previous"], c.pair, c.session, c.issue_sha, "register"))
            self.pointer = dict(pointer)
            self.expected_look, self.committed = look, source["committed"]
            self.edge_sha256 = manifest["edge_receipt_sha256"]
        else:
            require(request["stage"] == "live_turn" and pointer == self.pointer, "edge delivery changed after capture")
        self.request = request

    def read_committed(self, ref, expected):
        if self.request is None or ref != self.ref or expected != self.expected_look:
            return None
        row = station_call(self.ctx.job, self.request, "lookup", asdict(ref), expected, timeout=min(10, self.ctx.guard()))
        require(row is None or row == self.committed, "changed committed origin for the current LOOK")
        return row

    def current(self):
        return self.read_committed(self.ref, self.expected_look) is not None

    def allows_source(self, source, revision):
        grant = SourceRevision(source, revision)
        return grant == self.visual or self.ctx.role == "A" and grant == self.scope.hearing_source

    def allows_retract(self, ref, role):
        return ref == self.ref and role == "B"

    def ttl_ms(self, peer):
        return min(peer.max_ttl, int(1000 * self.ctx.guard()))

    def deadline(self):
        return monotonic_ns() + int(1e9 * self.ctx.guard())

    def finish(self, out, outcome, counts, paths, *, observation=None, **extra):
        c, req = self.ctx, self.request
        path = out / "observation.json"
        put(path, dict(role=c.role, stage=req["stage"], stage_nonce=req["stage_nonce"], counts=counts,
                       **(observation or {})))
        originals = {key:job_file(c.job, value) for key,value in {**paths,"observation":path}.items()}
        return dict(outcome=outcome, counts=counts, originals=originals,
                    public_live_book_sha256=c.issue["public_live_book_sha256"], **extra)

    def capture(self, out):
        c, b = self.ctx, self.business
        counts = dict(capture_intents=0, worker_returns=0, published_controls=0)
        if c.role == "A":
            pin = out / "edge-pin.json"
            put(pin, parse((self.edge_root / pin.name).read_bytes()))
            return self.finish(out, "idle", counts, {"edge_pin":pin}, edge_receipt_sha256=self.edge_sha256)
        observed = self.read_committed(self.ref, self.expected_look)
        if observed is None:
            return self.finish(out, "no_event", counts, {}, observation={"settlement":"known","reason":"origin unavailable"})
        source, edge = out / "committed-source.json", out / "edge-receipt.json"
        put(source, observed)
        receipt = parse(read_pin(self.edge_root / edge.name, self.edge_sha256))
        put(edge, receipt)
        require(file_sha(edge) == self.edge_sha256, "different edge receipt encoding")
        self.archive = LiveLookArchive(b, allows_source=self.allows_source, allows_event=lambda ref:ref == self.ref,
                                       allows_push=lambda ref:False, allows_retraction=self.allows_retract,
                                       allows_source_withdrawal=lambda grant, role:False, committed_event=self.read_committed)
        b.peers["event30"] = self.archive.peer
        capture = partial(self.archive.ingest, cues=tuple(observed["lexical_terms"]), until_ns=self.deadline(), ref=self.ref,
                          expected_look=self.expected_look, edge_receipt=receipt, edge_sha256=self.edge_sha256,
                          blob=(self.edge_root/"projections.safetensors").read_bytes(), sources=(self.visual,),
                          current=self.current, out=out)
        async def run_capture():
            return await capture(b.engine.get_tokenizer())
        control = b.port.run(run_capture)
        base = out / digest(raw([c.ident["ticket"], c.session, asdict(self.ref)]))
        paths = {k:base/v for k,v in (("intent","intent.json"),("worker","worker-return.json"),
                 ("manifest","native-manifest.json"),("capture","capture.json"),("control","published-control.json"))}
        require(paths["control"].read_bytes() == control, "published B control differs from its first return")
        counts = dict(capture_intents=1, worker_returns=1, published_controls=1)
        return self.finish(out, "captured", counts, {**paths,"source":source,"edge":edge})

    def authority(self):
        c = self.ctx
        acks = self.request["previous"]
        certificate(acks, c.pair, c.session, c.issue_sha, "live_capture")
        for a in acks.values():
            fields(a, scope="physical", stage_nonce=c.nonces["live_capture"])
        local = parse((c.job/"outer-live_capture.json").read_bytes())
        require(acks[c.role] == local, "different station capture signature")
        fields(local["data"], result_sha256=file_sha(c.job/"stages/live_capture/result.json"))
        authority = capture_authority(acks, c.issue)
        require(authority == self.request["capture"] and authority["control_sha256"], "unsettled capture authority")
        return authority

    def right_turn(self, out, authority, record):
        c, b = self.ctx, self.business
        require(self.archive is not None and self.current(), "B is missing its original LOOK")
        peer = self.archive.peer
        kwargs = dict(peer=peer,guard=c.guard,record=record)
        focus = b.link.receive(expected={"focus"}, **kwargs)
        event = focus.reply
        require(event is not None and event.header.kind == "event" and event.header.ref() == self.ref,
                "public focus did not retrieve its registered event")
        b.link.send(event, **kwargs)
        event_path = out / "event-sent.json"
        put(event_path, {"request_id":event.header.message_id,"in_reply_to":focus.header.message_id,
                         "ref":asdict(self.ref),"sha256":event.header.sha256})
        ready = b.link.receive(expected={"ready"}, **kwargs)
        fields(asdict(ready.header), in_reply_to=event.header.message_id, sha256=event.header.sha256)
        ready_path = out / "ready-ack.json"
        put(ready_path, {"message_id":ready.header.message_id,"in_reply_to":ready.header.in_reply_to})
        self.settled_signal(authority, ready.header.message_id, receive_on_b=True)
        withdrawal = station_call(c.job,self.request,"withdraw",asdict(self.ref),self.expected_look,
                                  timeout=min(10,c.guard()))
        fields(withdrawal, available=False)
        require(self.read_committed(self.ref,self.expected_look) is None, "public LOOK still readable")
        retraction = peer.retract(self.ref, ttl_ms=self.ttl_ms(peer))
        b.link.send(retraction, **kwargs)
        ack = b.link.receive(expected={"retracted"}, **kwargs)
        fields(asdict(ack.header), in_reply_to=retraction.header.message_id)
        require(self.ref not in self.archive._packets, "B retains its withdrawn K/V")
        paths = {"link":out/"link.jsonl","event":event_path,"ready_ack":ready_path,"withdrawal":out/"withdrawal.json"}
        put(paths["withdrawal"], {"role":"B","ref":asdict(self.ref),"stage_nonce":self.request["stage_nonce"],
                                  "active_after":False,"core":withdrawal,"message_id":retraction.header.message_id,
                                  "ack_id":ack.header.message_id})
        return self.finish(out,"observed",dict(events_sent=1,ready_acks=1,withdrawals=1),paths,
                           control_sha256=authority["control_sha256"])

    def settled_signal(self, authority, ready_id, *, receive_on_b):
        # Both nodes already have this header socket and their independently verified capture ACK.
        # The barrier orders the test withdrawal after A finishes its public dialogue observation.
        ctrl = self.business.control_socket
        mark = dict(state="public-turn-settled",session=self.ctx.session,stage_nonce=self.request["stage_nonce"],
                    control_sha256=authority["control_sha256"],ready_id=ready_id)
        if receive_on_b:
            require(receive(ctrl, guard=self.ctx.guard) == mark, "different A public turn settlement")
        else:
            self.ctx.guard()
            send(ctrl, mark)

    def run(self, request, out):
        self.bind(request)
        try:
            if request["stage"] == "live_capture":
                return self.capture(out)
            authority = self.authority()
            journal = Journal(out/"link.jsonl",self.ctx.role,request["stage"],request["stage_nonce"],
                              self.business.link.clock_id)
            try:
                if self.ctx.role == "B":
                    return self.right_turn(out, authority, journal)
                from station.public_turn import left_turn
                return left_turn(self,out,authority,journal)
            finally:
                journal.file.close()
        finally:
            self.request = None
