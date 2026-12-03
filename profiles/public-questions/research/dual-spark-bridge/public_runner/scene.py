"""Run one registered scene on one resident A or B. All corpus, capture and answer UIDs are distinct."""
from dataclasses import asdict
import time

from bridge_index import ArchiveIndex
from galatea_duplex.catalogue import Capture, CaptureAccess
from galatea_duplex.contracts import Focus, SourceRevision
from galatea_duplex.peer import Peer
from galatea_duplex.wire import BridgeError
from model.payload import Binding
from ring_attention import publish_live_ring, with_live_ring
from ring_inputs import ref_for

from .book import canonical, digest, identity, originals, require


def rejected(call, reasons):
    try:
        call()
    except BridgeError as exc:
        require(str(exc) in reasons, "unexpected failure instead of withdrawal: " + str(exc))
        return str(exc)
    raise RuntimeError("revoked operation succeeded")


def render_input(board, text, ids, generation=True):
    rendered = board.template.render(messages=[{"role": "user", "content": [{"type": "text", "text": text}]}],
                                     bos_token="<bos>", enable_thinking=False, add_generation_prompt=generation)
    require(board.tokenizer.encode(rendered, add_special_tokens=False).ids == list(ids), "rendered input differs")
    return rendered


class Scene:
    def __init__(self, role, ctx, clean, board, allocation, model, link, control, journal, guard, clock_error_ms):
        self.role, self.ctx, self.clean = role, ctx, clean
        self.board, self.plan, self.model = board, allocation, model
        self.link, self.control, self.journal, self.guard = link, control, journal, guard
        self.session = identity(allocation["ticket"], ctx, "clean" if clean else "dirty")
        self.records, self.packets, self.mounted, self.grants = {}, {}, {}, set()
        self.ingested = []
        self.held = None
        self.surfaces = {}
        self.target = ref_for(board.runs[ctx]["revoke"])
        self.ttl = min(int(guard() * 1000), 3_600_000)
        require(self.ttl > clock_error_ms, "scene outside lease")
        self.index = (ArchiveIndex(self.session, self.grants.__contains__, self.packets.get) if role == "B" else None)
        self.rx = model.receiver() if role == "A" else None
        self.peer = Peer(role, self.session, self.access(), guard, index=self.index, receiver=self.rx,
                         max_clock_error_ms=clock_error_ms, max_ttl_ms=3_600_000)
        self.kw = dict(peer=self.peer, guard=guard, record=journal.record)

    def access(self):
        return CaptureAccess(self.records.values(),
                             allows_source=lambda s, e: SourceRevision(s, e) in self.grants,
                             allows_event=self.records.__contains__, allows_push=self.records.__contains__,
                             allows_retraction=lambda r, role: role == "B" and r == self.target,
                             allows_source_withdrawal=lambda s, role: role == "B" and s ==
                             SourceRevision(self.target.source_id, self.target.epoch))

    def recv(self, kind):
        return self.link.receive(**self.kw, expected={kind})

    def send(self, frame):
        self.link.send(frame, **self.kw)

    def select(self, ref, uid):
        cue = Focus(ref.event_id, event_id=ref.event_id, version=ref.version)
        return self.index.select(ref.source_id, ref.epoch, cue, request_id=uid,
                                 expires_ns=time.monotonic_ns()+self.ttl*1_000_000)

    def ingest(self, ref):
        supplied, ids, span = self.board.donor(ref.event_id)
        require(supplied == ref and ref not in self.records, "unexpected B donor")
        uid = identity(self.session, "capture", ref.event_id)
        nonce = digest(canonical([self.session, uid]))[:32]
        binding = Binding(ref, nonce, "event30", *span)
        grant = SourceRevision(ref.source_id, ref.epoch)
        if self.role == "B":
            original = self.board.protocol.event_text([self.board.records[ref.event_id]])
            self.journal.intent(uid, session=self.session, kind_of_request="capture", ref=asdict(ref),
                                prompt_token_ids=list(ids), rendered=render_input(self.board, original, ids, False))
            actual, packet, result = self.model.capture(ref, ids, span, uid)
            require(actual == binding and packet.ref == ref and result["nonce"] == nonce, "B binding mismatch")
            card = dict(binding=asdict(actual), uid=uid, worker_uid=result["worker_uid"], bytes=packet.payload.nbytes,
                        sha256=packet.sha256, ids_sha256=digest(canonical(ids)))
            self.journal.record("captured", session=self.session, card=card, result=result)
            self.control.tell("catalogue", self.session, **card)
            self.packets[ref] = packet.payload
        else:
            card = self.control.take("catalogue", self.session)
        require(card["binding"] == asdict(binding) and card["uid"] == uid and
                card["ids_sha256"] == digest(canonical(ids)) and
                (card["worker_uid"] == uid or card["worker_uid"].startswith(uid+"-")), "foreign capture catalogue")
        self.records[ref] = Capture(ref, card["sha256"], (grant,))
        self.grants.add(grant)
        self.peer.access = self.access()
        until = time.monotonic_ns() + self.ttl*1_000_000
        if self.role == "B":
            self.index.register_capture(ref, sha256=card["sha256"], sources=(grant,), cues=(ref.event_id,), expires_ns=until)
            selected = self.select(ref, identity(self.session, "select", ref.event_id))
            require(selected is not None, "registered B record unavailable")
            self.send(self.peer.publish(selected, ttl_ms=self.ttl))
            self.recv("ready")
        else:
            require(self.rx.register(binding, card["sha256"], until) is True, "remote registration failed")
            observed = self.recv("event")
            require(observed.header.ref() == ref and observed.header.sha256 == card["sha256"]
                    and observed.body_bytes == card["bytes"], "wire differs from independent capture")
            mid = observed.header.message_id
            ready = self.peer.with_mount(mid, lambda handle: handle.ready_receipt)
            self.journal.record("mounted", session=self.session, uid=mid, card=card, ready=ready)
            self.mounted[ref] = mid
            self.send(observed.reply)
        self.ingested.append(ref.event_id)

    def before(self, ref):
        require(ref == self.target and not self.clean, "unexpected dirty witness")
        uid = identity(self.session, "before", ref.event_id)
        if self.role == "B":
            selected = self.select(ref, uid)
            require(selected is not None, "B index missing before withdrawal")
            frame = self.peer.publish(selected, ttl_ms=self.ttl)
            self.send(frame)
            self.before_b = dict(index=[ref.event_id], inflight_uid=frame.header.message_id,
                                 request_id=uid, sha256=selected.sha256)
            self.control.tell("before", self.session, **self.before_b)
        else:
            self.held = self.link.receive_deferred(**self.kw, expected_ref=ref)
            self.before_b = self.control.take("before", self.session)
            require(self.before_b["inflight_uid"] == self.held.header.message_id and self.before_b["index"] ==
                    [ref.event_id] and self.before_b["request_id"] == uid, "foreign delayed event")
            mid = self.mounted[ref]
            used = self.peer.with_mount(mid, lambda h: self.model.inspect_read(h, uid))
            device = self.rx.inspect(ref)
            require(device["registered"] == ["event30"] and used["handle"] in device["handles"]
                    and device["handles"][used["handle"]]["state"] == "active", "registered mount not actually read")
            q = self.board.runs[self.ctx]["retained_queries"][0]
            stem = self.board.questions[q]["text"]
            self.prospective = self.peer.focus(ref.source_id, ref.epoch,
                                               Focus(stem, event_id=ref.event_id, version=ref.version), ttl_ms=self.ttl)
            self.peer.check_outgoing(self.prospective)
            self.journal.record("withdrawal_before", uid=uid, session=self.session, mounted=mid, device=device,
                                used=used, indexed=self.before_b, future_request=self.prospective.header.message_id)
            self.surfaces = {name: {"before": [ref.event_id]} for name in ("index", "inflight", "mounted", "future")}
            self.control.tell("held", self.session, uid=self.held.header.message_id)
        if self.role == "B":
            require(self.control.take("held", self.session)["uid"] == self.before_b["inflight_uid"], "wrong deferred UID")

    def withdraw(self, grant):
        ref = self.target
        require(grant in self.grants and not self.clean, "withdraw outside live history")
        if self.role == "B":
            retired = self.model.withdraw_donor(grant)
            require(retired == {"action":"withdraw_source","source":asdict(grant)}, "worker donor grant not revoked")
            withdrawal = self.peer.withdraw_source(grant, ttl_ms=self.ttl)
            self.journal.record("donor_withdrawn", session=self.session, uid=withdrawal.header.message_id,
                                action=retired)
            self.send(withdrawal)
            self.recv("withdrawn")
            # Probe the actual index while its byte provider can still supply the old payload.
            probe_uid = identity(self.session, "post-withdraw-index", ref.event_id)
            require(self.select(ref, probe_uid) is None, "revoked B event still selectable")
            self.packets.pop(ref)
            self.grants.remove(grant)
            self.control.tell("evicted", self.session, withdraw_uid=withdrawal.header.message_id,
                              index_probe=probe_uid, index=[], resident=ref in self.packets)
            return
        notice = self.recv("withdraw")
        require((notice.header.source_id, notice.header.epoch) == (grant.source_id, grant.revision),
                "unexpected revoked source")
        self.grants.remove(grant)
        self.send(notice.reply)
        b = self.control.take("evicted", self.session)
        require(b["withdraw_uid"] == notice.header.message_id and b["index"] == [] and b["resident"] is False,
                "B eviction evidence")
        late_uid = self.held.header.message_id
        late = rejected(lambda: self.peer.receive(self.held), {"source grant or epoch changed"})
        self.held.payload.release()
        self.held = None
        mid = self.mounted.pop(ref)
        stale = rejected(lambda: self.peer.with_mount(mid, lambda h: self.model.inspect_read(h, mid)), {"mount unavailable"})
        old = rejected(lambda: self.peer.check_outgoing(self.prospective), {"outgoing frame no longer pending"})
        fresh = rejected(lambda: self.peer.focus(ref.source_id, ref.epoch, Focus(ref.event_id), ttl_ms=self.ttl),
                         {"source grant or epoch changed"})
        device = self.rx.inspect(ref)
        require(device["withdrawn_all"] and not device["handles"] and not device["registered"], "incomplete device eviction")
        self.journal.record("withdrawal_after", session=self.session, uid=notice.header.message_id, indexed=b,
                            late_uid=late_uid, late_reason=late, consumed_uid=mid, consumed_reason=stale,
                            future_uid=self.prospective.header.message_id, queued_reason=old, fresh_reason=fresh, device=device)
        for surface in self.surfaces.values():
            surface["after"] = []
        derived = [r.event_id for r, capture in self.records.items() if capture.parents or len(capture.sources) != 1]
        require(not derived, "independent B encoding returned a contextual descendant")
        self.surfaces["derived"] = dict(enabled=False, created=derived)

    def focus(self, row, ids):
        # The entire admitted ring is already on A. The reverse cue is an observation only.
        # Keep display/order/options and the eventual output off the return control message.
        uid = row["uid"]
        expected = dict(uid=uid, token_ids=list(ids))
        if self.role == "A":
            self.control.tell("focus", self.session, **expected)
            ack = self.control.take("focus_seen", self.session)
            require(ack == dict(uid=uid, ids_sha256=digest(canonical(ids))), "wrong B cue receipt")
            self.journal.record("focus_ack", session=self.session, **ack)
        else:
            actual = self.control.take("focus", self.session)
            require(actual == expected, "reverse focus is not the signed pure stem")
            self.journal.record("focus_seen", session=self.session, **actual)
            self.control.tell("focus_seen", self.session, uid=uid, ids_sha256=digest(canonical(ids)))

    def read(self, row):
        board = self.board
        arm, uid = row["arm"], row["uid"]
        show = None if row["display"] == "open" else row["display"]
        ctx, _, text = board.read_text(row["id"], show)
        require(ctx == self.ctx, "out-of-scene read")
        state = "clean" if self.clean else "after"
        visible = board.history(ctx, state)
        ring = arm in ("bridge", "after", "clean", "withdrawn")
        ids, focus, layout = board.receiver(row["id"], show, state=state, bridge=ring)
        if ring:
            self.focus(row, focus)
        prompt = text
        if arm == "teacher":
            ids = board.teacher(row["id"], show, state=state)
            prompt = board.protocol.event_text(originals(board, visible)) + "\n" + text
        visible = () if arm == "off" else visible
        submitted = () if arm == "off" else (visible if arm in ("teacher", "clean") else self.ingested)
        source_docs = originals(board, submitted)
        question_sha = digest(text.encode())
        source_sha = digest(canonical(source_docs))
        receiver_input = "kv" if ring else ("originals" if arm == "teacher" else "none")
        mids = tuple(self.mounted[s.ref] for s in layout.events)
        require(not ring or tuple(s.ref.event_id for s in layout.events) == visible, "wrong receiver grants/order")
        self.journal.intent(uid, session=self.session, row=row, visible_sources=list(visible),
                            source_records=source_docs, input_mode=receiver_input, rendered=render_input(board, prompt, ids),
                            prompt_token_ids=list(ids), focus_ids=list(focus), actual_event_messages=mids,
                            spans=[asdict(s) for s in layout.events], question=text,
                            question_sha256=question_sha, source_sequence_sha256=source_sha)
        def forward(handles):
            kwargs = dict(handles=[h.handle for h in handles], spans=[asdict(s) for s in layout.events]) if ring else {}
            return self.model.run(self.plan["generation"], "ring" if ring else "plain", uid, ids, **kwargs)
        result = with_live_ring(self.peer, mids, layout, forward) if ring else forward(())
        published = dict(**row, question_sha256=question_sha, source_sequence_sha256=source_sha,
                         receiver_input=receiver_input, status="returned", emitted=result["emitted"])
        def commit():
            self.guard()
            self.journal.record("emitted", row=published, result=result, session=self.session)
        if ring:
            class Original:
                def commit_when_ready(self, fence):
                    return fence(commit)
            publish_live_ring(self.peer, mids, Original())
        else:
            commit()

    def run(self):
        self.model.open(self.session)
        complete = False
        try:
            self.journal.record("session_open", session=self.session, clean=self.clean, context=self.ctx)
            for action, ref in self.board.actions(self.ctx, clean=self.clean):
                self.guard()
                if action == "ingest":
                    self.ingest(ref)
                elif action == "before_withdraw":
                    self.before(ref)
                else:
                    require(action == "withdraw_source", "unknown book operation")
                    self.withdraw(ref)
            expected = (self.board.history(self.ctx, "clean") if self.clean
                        else tuple(e["id"] for e in self.board.events[self.ctx]))
            require(tuple(self.ingested) == expected, "input history differs from the book")
            for row in self.plan["rows"]:
                if row["context"] != self.ctx or (row["arm"] == "clean") != self.clean:
                    continue
                if self.role == "A":
                    self.read(row)
                elif row["arm"] not in ("teacher", "off"):
                    show = None if row["display"] == "open" else row["display"]
                    _, focus, _ = self.board.receiver(row["id"], show, state="clean" if self.clean else "after")
                    self.focus(row, focus)
            if self.role == "A":
                self.control.tell("read_complete", self.session, inputs=digest(canonical(self.ingested)))
            else:
                require(self.control.take("read_complete", self.session)["inputs"] == digest(canonical(self.ingested)),
                        "A observed another session history")
            complete = True
        finally:
            try:
                self.peer.close()
            finally:
                self.model.close(complete=complete)
            self.journal.record("session_closed", session=self.session, context=self.ctx)
