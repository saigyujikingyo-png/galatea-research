"""One K20 session on an already admitted station, using its registered link and model port."""
from dataclasses import asdict
import time

from bridge_index import ArchiveIndex
from galatea_duplex.catalogue import Capture, CaptureAccess
from galatea_duplex.contracts import Focus, SourceRevision
from galatea_duplex.peer import Peer
from model.payload import Binding, unpack
from public_runner.receipts import put
from ring_attention import publish_live_ring, with_live_ring
from ring_inputs import canonical, digest

from .inputs import ARMS, SAMPLE, SCIENCE, TOKENIZER, ids_sha, require, uid
from .returns import blob, native_vector


def observed_prefill(result, tokens, depths):
    steps = result["steps"]
    return (len(steps) == 1 and steps[0]["physical_token_ids"] == result["prompt_token_ids"]
            and (steps[0]["start"], steps[0]["end"], steps[0]["depths"]) == (0, tokens, depths))


def segment_list(entries):
    return [dict(layer=e["layer"], field=e["field"], bytes=e["nbytes"], sha256=e["sha256"]) for e in entries]


class Session:
    def __init__(self, panel, model, link, control, journal, guard, session, clock_error_ms):
        self.panel, self.model, self.link, self.control = panel, model, link, control
        self.log, self.guard, self.id = journal, guard, session
        self.role, self.ticket = journal.role, journal.ticket
        self.cards, self.packets, self.mounts, self.fingerprints = {}, {}, {}, set()
        self.grants = set()
        self.rx = model.receiver() if self.role == "A" else None
        self.index = (ArchiveIndex(session, self.grants.__contains__, self.packets.get) if self.role == "B" else None)
        self.peer = Peer(self.role, session, self.access(), guard, index=self.index, receiver=self.rx,
                         max_clock_error_ms=clock_error_ms, max_ttl_ms=3_600_000)
        self.kw = dict(peer=self.peer, guard=self.guard, record=self.log.record)
        self.policy = digest(canonical(dict(model=model.identity["files_sha256"], revision=model.identity["revision"],
                                        sampling=SAMPLE, science=SCIENCE, worker="k20_device.worker.K20Worker")))

    def access(self):
        return CaptureAccess([Capture(ref, c["sha256"], (SourceRevision(ref.source_id,ref.epoch),))
                              for ref,c in self.cards.items()],
                 allows_source=lambda s,e: SourceRevision(s,e) in self.grants,
                 allows_event=self.cards.__contains__, allows_push=self.cards.__contains__,
                 allows_retraction=lambda r,n: n=="B" and r in self.cards,
                 allows_source_withdrawal=lambda *_:False)

    def ttl(self):
        t = min(3_600_000,int(self.guard()*1000))
        require(t > self.peer.clock_error, "no remaining event lifetime")
        return t

    def send(self, frame):
        self.link.send(frame, **self.kw)

    def receive(self, kind):
        return self.link.receive(expected={kind}, **self.kw)

    def ingest(self, donor):
        ref = donor.ref
        capture_uid = uid(self.ticket, "capture", ref.event_id)
        nonce = digest(canonical([self.id,capture_uid]))[:32]
        binding = Binding(ref, nonce, "event30", donor.start, donor.end)
        source = donor.source()
        expected = dict(binding=asdict(binding), uid=capture_uid, ids_sha256=ids_sha(donor.ids), source=source)
        if self.role == "B":
            self.log.intent(capture_uid, source=source, donor_nonce=nonce, prompt_token_ids=donor.ids)
            actual, packet, item = self.model.capture(ref, donor.ids, (donor.start,donor.end), capture_uid)
            require(actual == binding and packet.ref == ref and item["uid"] == capture_uid and item["nonce"] == nonce
                    and item["prompt_token_ids"] == list(donor.ids) and len(item["token_ids"]) == 1
                    and observed_prefill(item, len(donor.ids), list(range(1, 31))),
                    "B did not capture this full independent prefill")
            reg = item["text_registration"]
            require(reg["original_utf8_sha256"] == source["content_sha256"]
                    and reg["public_index_sha256"] == self.panel.meta["ring_sources_sha256"]
                    and reg["source_ids_sha256"] == digest(canonical(donor.ids)) and reg["source_range"] == [donor.start, donor.end],
                    "worker admitted another B donor or source index")
            raw = bytes(packet.payload)
            costs = {}
            unpack(binding, raw, packet.sha256, costs)
            fingerprint = digest(canonical(segment_list(costs["segments"])))
            saved = blob(self.log.root/(capture_uid+"-event30.bin"), raw, packet.sha256)
            card = dict(**expected, sha256=packet.sha256, bytes=len(raw), tensor_sha256=fingerprint,
                        worker_uid=item["worker_uid"])
            self.log.record("captured", card=card, original=saved, actual_token=item["token_ids"][0],
                            steps=item["steps"], worker_input_ids=item["prompt_token_ids"], text_registration=reg,
                            started_ns=item["started_ns"], finished_ns=item["finished_ns"], segment_bytes=costs["decoded_bytes"])
            self.control.tell("capture", self.id, **card)
            self.packets[ref] = packet.payload
        else:
            card = self.control.take("capture", self.id)
        require(all(card[k] == v for k,v in expected.items()) and ref not in self.cards
                and (card["worker_uid"] == capture_uid or card["worker_uid"].startswith(capture_uid+"-"))
                and card["tensor_sha256"] not in self.fingerprints, "source, physical UID or K/V content reused")
        self.fingerprints.add(card["tensor_sha256"])
        self.cards[ref] = card
        grant = SourceRevision(ref.source_id, ref.epoch)
        self.grants.add(grant)
        self.peer.access = self.access()
        ttl = self.ttl()
        until = time.monotonic_ns()+ttl*1_000_000
        if self.role == "B":
            self.index.register_capture(ref,sha256=card["sha256"],sources=(grant,),cues=(ref.event_id,),expires_ns=until)
            selected = self.index.select(ref.source_id,ref.epoch,Focus(ref.event_id,event_id=ref.event_id,version=ref.version),
                                         request_id=uid(self.ticket,"select",ref.event_id),expires_ns=until)
            require(selected is not None, "missing qualified B capture")
            frame = self.peer.publish(selected,ttl_ms=self.ttl())
            self.send(frame)
            ack = self.receive("ready")
            require(ack.header.in_reply_to == frame.header.message_id and ack.header.ref()==ref
                    and ack.header.sha256 == card["sha256"], "A ready ACK mismatch")
            self.log.record("ready_ack", source=source, event=frame.header.message_id, ack=ack.header.message_id)
            return
        require(self.rx.register(binding, card["sha256"], until) is True, "A worker registration failed")
        landed = self.receive("event")
        h = landed.header
        require(h.ref()==ref and h.in_reply_to is None and h.sha256==card["sha256"] and landed.body_bytes==card["bytes"]
                and landed.reply.header.in_reply_to==h.message_id, "landed source mismatch")
        def take_ready(handle):
            ready = handle.ready_receipt
            require(ready["ref"]==asdict(ref) and ready["layout"]=="event30" and
                    (ready["start"],ready["end"])==(donor.start,donor.end) and
                    (ready["payload_sha256"],ready["payload_bytes"])==(card["sha256"],card["bytes"])
                    and len(ready["segments"])==60 and digest(canonical(ready["segments"]))==card["tensor_sha256"],
                    "A-local segments differ from B")
            if self.model.origin == "target":
                require(ready["device"].startswith("cuda:") and ready["cuda_event_complete"] is True and
                        ready["cuda_event"]>0 and ready["worker_pid"]>0, "missing actual A CUDA readiness")
            else:
                require(ready.get("evidence_mode")=="cpu-synthetic", "unlabelled CPU stage")
            path = self.log.root/(capture_uid+"-ready.json")
            return dict(message=h.message_id, ready_ack=landed.reply.header.message_id, handle=handle.handle, worker_pid=ready["worker_pid"],
                        receipt=path.name, receipt_sha256=put(path,ready), capture_uid=capture_uid,
                        payload_sha256=h.sha256, tensor_sha256=card["tensor_sha256"])
        self.mounts[ref] = self.peer.with_mount(h.message_id,take_ready)
        self.log.record("A_readable", source=source, **self.mounts[ref])
        self.send(landed.reply)

    def occupancy(self, count):
        if self.role != "A":
            return
        actual=[]
        for donor in self.panel.donors:
            r=self.rx.inspect(donor.ref)
            require(r["ref"]==asdict(donor.ref) and not r["withdrawn_all"], "unexpected source version or withdrawal")
            entry=self.mounts.get(donor.ref)
            expected={} if entry is None else {entry["handle"]:dict(layout="event30",state="active")}
            require(r["handles"]==expected and r["registered"]==(["event30"] if entry else []),
                    "actual worker occupancy differs")
            if entry:
                require(entry["worker_pid"]==r["worker_pid"], "worker changed")
            actual.append(r)
        require(list(self.mounts) == [d.ref for d in self.panel.donors[:count]], "wrong active source set")
        self.log.record("occupancy", count=count, worker_observations=actual)

    def read(self, arm, q):
        ring = arm.startswith("ring_")
        count = int(arm[5:]) if ring else 0
        layout = self.panel.layout(q,count)
        members = self.panel.donors[:count]
        entries = [self.mounts[d.ref] for d in members]
        mids = tuple(e["message"] for e in entries)
        u = uid(self.ticket,arm,q["qid"])
        cell = dict(arm=arm,qid=q["qid"],index=q["index"],uid=u)
        self.guard()
        self.log.intent(u,cell=cell,actual_inputs=q["input_ids"],input_ids_sha256=q["input_ids_sha256"],
                        rendered=q["rendered"],messages=mids,spans=[asdict(s) for s in layout.events])
        def forward(handles):
            keys=[h.handle for h in handles]
            require(keys==[e["handle"] for e in entries], "resolved different A handles")
            args=dict(handles=keys,spans=[asdict(s) for s in layout.events]) if ring else {}
            return self.model.run(SAMPLE,"ring" if ring else "plain",u,q["input_ids"],full_vocabulary=True,**args)
        result = with_live_ring(self.peer,mids,layout,forward) if ring else forward(())
        ids=result["prompt_token_ids"]
        keys=[e["handle"] for e in entries]
        require(result["uid"]==u and (result["worker_uid"]==u or result["worker_uid"].startswith(u+"-"))
                and result["nonce"]==digest(canonical([self.id,u]))[:32] and ids==q["input_ids"]
                and result["consumed_handles"]==keys and len(result["token_ids"])==1
                and result["finished_ns"]>=result["started_ns"] and result["finish_reason"] in ("stop","length"),
                "actual read differs from registered request")
        first=result["token_ids"][0]
        require(type(first) is int and 0<=first<262144 and observed_prefill(
                    result, len(ids), list(range(1, 31)) if ring else []), "wrong single token or depth consumption")
        readout = result.get("readout")
        if self.model.origin == "target" or readout is not None:
            path = "native" if not ring else "mounted_prefill" if count else "empty_native"
            require(readout and readout["attention_path"] == path and readout["raw_column"] == "language_model.logits_processor"
                    and readout["final_hidden_shape"] == [1,2816], "missing registered K20 native read point")
        vector = native_vector(self.log.root,result,u)
        # The decoder has returned a token. A separate explicit engine refusal, where available, is retained.
        refused = result.get("refused", False)
        require(type(refused) is bool, "invalid decoder refusal observation")
        row=dict(**cell,**vector,status="returned",token_source="emitted",first_token=first,refused=refused,
                 latency_ms=(result["finished_ns"]-result["started_ns"])/1e6,batch=self.id,
                 model_sha256=self.model.identity["files_sha256"],policy_sha256=self.policy,tokenizer_sha256=TOKENIZER,
                 sampling_sha256=digest(canonical(SAMPLE)),prompt_sha256=q["prompt_sha256"],
                 rendered_sha256=q["rendered_sha256"],input_ids_sha256=ids_sha(ids),bridge_enabled=ring,
                 mounted_sources=[d.source() for d in members],worker_uid=result["worker_uid"],nonce=result["nonce"])
        def commit():
            self.guard()
            self.log.record("emitted",row=row,mounts=entries,spans=[asdict(s) for s in layout.events],steps=result["steps"],
                            worker_input_ids=ids,actual_emitted_text=result["emitted"],finish_reason=result["finish_reason"],
                            actual_token_ids=result["token_ids"],started_ns=result["started_ns"],finished_ns=result["finished_ns"],
                            refusal_basis="engine refusal flag" if "refused" in result else "completed decoder emission",
                            vocabulary=result["vocabulary"]["native_logits"],readout=readout)
        class Publication:
            def commit_when_ready(self, fence):
                return fence(commit)
        if ring:
            publish_live_ring(self.peer,mids,Publication())
        else:
            commit()

    def retract(self, donor):
        ref = donor.ref
        if self.role=="B":
            frame=self.peer.retract(ref,ttl_ms=self.ttl())
            self.send(frame)
            ack=self.receive("retracted")
            require(ack.header.in_reply_to==frame.header.message_id and ack.header.ref()==ref,
                    "wrong withdrawal acknowledgement")
            del self.packets[ref]
            self.log.record("retraction_ack",ref=asdict(ref),notice=frame.header.message_id,ack=ack.header.message_id)
        else:
            e=self.mounts[ref]
            before=self.rx.inspect(ref)
            msg=self.receive("retract")
            after=self.rx.inspect(ref)
            require(msg.header.ref()==ref and msg.reply.header.in_reply_to==msg.header.message_id
                    and before["ref"]==after["ref"]==asdict(ref) and
                    before["worker_pid"]==after["worker_pid"]==e["worker_pid"] and
                    before["handles"]=={e["handle"]:dict(layout="event30",state="active")}
                    and after["withdrawn_all"] and not after["handles"] and not after["registered"],
                    "A worker did not release this source")
            del self.mounts[ref]
            self.log.record("retracted",ref=asdict(ref),message=e["message"],notice=msg.header.message_id,
                            ack=msg.reply.header.message_id,before=before,after=after)
            self.send(msg.reply)

    def run(self):
        for arm in ARMS:
            count=int(arm[5:]) if arm.startswith("ring_") else 0
            for donor in self.panel.donors[len(self.cards):count]:
                self.ingest(donor)
            self.occupancy(count)
            if self.role=="A":
                for q in self.panel.inputs:
                    self.read(arm,q)
                self.control.tell("arm_done",self.id,arm=arm)
            else:
                require(self.control.take("arm_done",self.id)=={"arm":arm}, "peer finished another arm")
        for donor in self.panel.donors:
            self.retract(donor)
