"""The booked A/B business stages over a single live, registered transport."""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, replace
from hashlib import sha256
from pathlib import Path
from threading import Lock
import json
import os
import struct
import time
import uuid

from .contracts import Focus
from .wire import BridgeError, Frame


def require(test, message):
    if not test:
        raise BridgeError(message)


def encoded(value):
    return (json.dumps(value, ensure_ascii=True, sort_keys=True, separators=(",", ":"),
                       allow_nan=False) + "\n").encode()


def evidence(path):
    with path.open("rb") as source:
        from hashlib import file_digest
        digest = file_digest(source, "sha256").hexdigest()
    return {"path": "stages/" + path.parent.name + "/" + path.name,
            "bytes": path.stat().st_size, "sha256": digest}


class Journal:
    def __init__(self, path, role, stage, nonce, clock):
        self.file = path.open("xb", buffering=0)
        self.identity = dict(role=role, node=role, stage=stage, stage_nonce=nonce, clock_id=clock)
        self.lock = Lock()

    def __call__(self, action, **values):
        with self.lock:
            self.file.write(encoded(dict(self.identity, action=action, record=action, monotonic_ns=time.monotonic_ns(),
                                         utc_ns=time.time_ns(), **values)))
            if action in ("tx_intent", "generate_intent", "interrupted", "complete"):
                os.fsync(self.file.fileno())


def segments_from_packet(packet):
    length, = struct.unpack_from(">I", packet.payload)
    require(0 < length <= 32768 and length + 4 < packet.payload.nbytes, "invalid capture descriptor")
    meta = json.loads(bytes(packet.payload[4:4 + length]))
    return [dict(layer=s["layer"], field=s["field"], bytes=s["nbytes"], sha256=s["sha256"])
            for s in meta["segments"]]


class Wave:
    def __init__(self, kind, role, link, peers, refs, packets, consume, guard, out, nonce, limits, journal):
        self.kind, self.role, self.link = kind, role, link
        self.peers, self.refs, self.packets = peers, refs, packets
        self.consume, self.guard, self.out, self.nonce = consume, guard, Path(out), nonce
        self.limits, self.journal = limits, journal
        self.physical = limits["evidence_mode"] == "spark-roce-gpu"
        self.layout = "raw5" if kind == "a4_small" else "event30"
        self.peer = peers[self.layout]
        self.ttl = limits["ttl_ms"]
        self.pending_trial = None
        self.reverse = []
        self.controls = []
        self.cold = link.cold_samples

    def tx(self, frame):
        _, posted_ns = self.link.send(frame, peer=self.peer, guard=self.guard, record=self.journal,
                                      with_posted_ns=True)
        return posted_ns

    def rx(self, kind):
        return self.link.receive(peer=self.peer, guard=self.guard, record=self.journal, expected=(kind,))

    def at_once(self, outgoing, incoming):
        # A large RC send can need new remote receive credits before it completes.
        with ThreadPoolExecutor(max_workers=1, thread_name_prefix="duplex-tx") as writer:
            sent = writer.submit(self.tx, outgoing)
            try:
                item = self.rx(incoming)
            except BaseException:
                self.link.transport.shutdown()
                raise
            return item, sent.result()

    def event(self, name="target"):
        return self.peer.publish(self.packets[self.layout, name], ttl_ms=self.ttl)

    def focus(self, name):
        ref = self.refs["withdraw" if name == "withdraw" else "target"]
        pin = {} if name == "absent" else dict(event_id=ref.event_id, version=ref.version)
        return self.peer.focus(ref.source_id, ref.epoch, Focus(name, **pin), ttl_ms=self.ttl)

    def ready(self, item):
        h = item.header
        require(item.reply is not None and item.reply.header.kind == "ready"
                and item.reply.header.in_reply_to == h.message_id, "missing local event ACK")
        ready = self.peer.with_mount(h.message_id, lambda handle: handle.ready_receipt)
        require(ready["layout"] == self.layout and ready["ref"] == asdict(h.ref())
                and ready["payload_sha256"] == h.sha256 and ready["payload_bytes"] == item.body_bytes,
                "ready signal belongs to a different capture")
        if self.physical:
            require(ready["cuda_event_complete"] is True and ready["cuda_event"] > 0
                    and ready["device"].startswith("cuda:") and ready["worker_pid"] > 0
                    and len(ready["segments"]) == (5 if self.layout == "raw5" else 60),
                    "target has no completed CUDA fence")
        else:
            require(ready.get("evidence_mode") == "cpu-synthetic", "unlabelled synthetic receiver")
        self.journal("target_ready", message_id=h.message_id, ack_id=item.reply.header.message_id,
                     observed_ns=time.monotonic_ns(), receipt=ready)
        return ready

    def observe(self, kind, source, reason, scope, operation=None, expect=None):
        row = dict(kind=kind, source_id=source, reason=reason, scope=scope, uid=uuid.uuid4().hex,
                   accepted=None, expected_reason_met=None, outcome="attempted")
        self.controls.append(row)
        if operation is None:
            row.update(accepted=False, expected_reason_met=True, outcome="observed_refusal")
            self.journal("negative", observation=row)
            return
        self.journal("negative_intent", observation=dict(row))
        try:
            operation()
        except BridgeError as exc:
            reason = str(exc)
            matched = expect in reason
            row.update(accepted=False, reason=reason, expected_reason_met=matched,
                       outcome="expected_refusal" if matched else "different_refusal")
            require(matched, "control rejected for an unrelated reason: " + reason)
        except BaseException as exc:
            row.update(reason=type(exc).__name__, outcome="interrupted")
            raise
        else:
            reason = "negative control accepted: " + kind
            row.update(accepted=True, reason=reason, expected_reason_met=False, outcome="accepted")
            raise BridgeError(reason)
        finally:
            self.journal("negative", observation=row)

    def begin(self, route, mode, uid, thermal, ref, *, duplex_id=None, peer_uid=None):
        start = time.monotonic_ns()
        require(self.pending_trial is None, "previous trial has no terminal observation")
        self.pending_trial = dict(route=route, uid=uid, request_id=None, frame_bound=False,
                                  start_ns=start, mode=mode, thermal=thermal, pair_id=self.nonce,
                                  source_id=ref.source_id, expires_id=None, event_version=str(ref.version),
                                  clock_id=self.link.clock_id, initiator=self.role,
                                  peer="B" if self.role == "A" else "A", planned_body_bytes=None,
                                  evidence_mode=self.limits["evidence_mode"])
        if mode == "duplex":
            require(duplex_id and peer_uid, "missing independently scheduled opposite UID")
            self.pending_trial.update(duplex_id=duplex_id, peer_uid=peer_uid)
        self.journal("trial_begin", begin_ns=start, **self.pending_trial)
        return start

    def bind_trial(self, frame):
        row = self.pending_trial
        require(row is not None and not row["frame_bound"] and row["source_id"] == frame.header.source_id,
                "frame does not belong to this trial")
        row.update(request_id=frame.header.message_id, frame_bound=True, expires_id=str(frame.header.expires_ms),
                   planned_body_bytes=frame.payload.nbytes)
        if row["route"] in ("kv5", "kv30"):
            self.journal("kv_ready", message_id=frame.header.message_id, ready_ns=row["start_ns"], uid=row["uid"],
                         source_sha256=frame.header.sha256, bytes=frame.payload.nbytes,
                         provenance="registered B capture already available")
        else:
            self.journal("cue_intent", message_id=frame.header.message_id, uid=row["uid"], start_ns=row["start_ns"])

    def kv_sample(self, h, ack, size, start, end, uid, mode, thermal, fence):
        require(ack.kind == "ready" and ack.in_reply_to == h.message_id and ack.sha256 == h.sha256
                and ack.ref() == h.ref(), "K/V ACK mismatch")
        route = "kv5" if self.layout == "raw5" else "kv30"
        row = dict(uid=uid, pair_id=self.nonce, measurement_stage_nonce=self.nonce,
                   request_id=h.message_id, event_message_id=h.message_id, ack_id=ack.message_id, ack_for=ack.in_reply_to,
                   route=route, mode=mode, thermal=thermal, status="ok", source_id=h.source_id,
                   event_version=str(h.version), expires_id=str(h.expires_ms), initiator="B", peer="A",
                   tx_bytes=size, rx_bytes=size, tx_sha256=h.sha256, rx_sha256=ack.sha256,
                   payload_tokens=self.limits["payload_tokens"],
                   payload_format="global_raw_bf16" if self.layout == "raw5" else "native_kv_bf16",
                   tensor_bytes=self.limits["payload_tokens"] * (10240 if self.layout == "raw5" else 225280),
                   gpu_ready_host="A", gpu_ready_fence=fence, clock_id=self.link.clock_id,
                   start_ns=start, end_ns=end, end_host=self.role, end_clock_id=self.link.clock_id,
                   start_event="kv_ready" if self.role == "B" else "rx_arrived",
                   end_event="peer_gpu_ack" if self.role == "B" else "local_ready",
                   actual_local_direction="tx" if self.role == "B" else "rx",
                   actual_local_bytes=size, actual_local_sha256=h.sha256,
                   peer_size_evidence="matching content digest and opposite endpoint original",
                   evidence_mode=self.limits["evidence_mode"])
        self.journal("trial_complete", sample=row)
        if self.role == "B":
            self.pending_trial = None
        if thermal == "cold":
            path = self.out / ("first-" + route + ".json")
            with path.open("xb") as sink:
                sink.write(encoded(row))
            self.cold[route] = (dict(row), evidence(path))
        return row

    def push(self, uid, *, generate=False):
        route = "kv5" if self.layout == "raw5" else "kv30"
        thermal = self.link.thermal(route, "solo")
        if self.role == "B":
            packet = self.packets[self.layout, "target"]
            start = self.begin(route, "solo", uid, thermal, self.refs["target"])
            frame = self.event()
            self.bind_trial(frame)
            self.tx(frame)
            item = self.rx("ready")
            row = self.kv_sample(frame.header, item.header, packet.payload.nbytes, start, item.accepted_ns,
                                 uid, "solo", thermal, "verified-ready:" + item.header.message_id)
            if not generate:
                return row
            segments = segments_from_packet(packet)
            extra = dict(independently_encoded=True)
        else:
            item = self.rx("event")
            h = item.header
            require(h.ref() == self.refs["target"] and h.in_reply_to is None, "wrong push")
            ready = self.ready(item)
            self.tx(item.reply)
            row = self.kv_sample(h, item.reply.header, item.body_bytes, item.arrived_ns, item.accepted_ns, uid, "solo", thermal,
                                 self.fence_id(ready))
            try:
                if not generate:
                    return row
                nonce, client = uuid.uuid4().hex, "duplex-consume-" + uuid.uuid4().hex
                self.guard()
                self.journal("generate_intent", message_id=h.message_id, client_uid=client, nonce=nonce)
                result = self.peer.with_mount(h.message_id, lambda handle: self.consume(handle, h.message_id, client, nonce))
                require(result["client_uid"] == client and result["nonce"] == nonce
                        and (result["worker_uid"] == client or result["worker_uid"].startswith(client + "-"))
                        and type(result["argmax"]) is int and 0 <= result["argmax"] < 262144,
                        "unbound A generation")
                require(sorted(map(int, result["layers"])) == list(range(1, 31)), "missing downstream layer")
                for name in ("native_logits", "sampler_logits"):
                    f, v = result["logit_files"][name], result["vocabulary"][name]
                    require(v["elements"] == 262144 and v["sha256"] == f["sha256"]
                            and v["nbytes"] == f["bytes"], "missing original vocabulary")
                segments = ready["segments"]
                extra = dict(consumed=True, gpu_fenced=self.physical, worker_uid=result["worker_uid"],
                             argmax=result["argmax"], vocab_files=result["logit_files"])
                if self.physical or "downstream" in result:
                    producer = result["downstream"]
                    require(producer["path"] == "stages/mount30/generation.json"
                            and type(producer["bytes"]) is int and producer["bytes"] > 0
                            and isinstance(producer["sha256"], str) and len(producer["sha256"]) == 64,
                            "missing first generation artifact from A's producer")
                    extra["downstream"] = dict(producer)
            finally:
                self.peer.release_mount(h.message_id)
        if generate:
            require(len(segments) == 60, "incomplete 30-layer K/V map")
            return dict(transfer_id=row["request_id"], event_version=row["event_version"], layers=30,
                        payload_sha256=row["tx_sha256"], payload_bytes=row["tx_bytes"],
                        layer_map_sha256=sha256(encoded(segments)).hexdigest(), **extra)
        return row

    def fence_id(self, ready):
        if not self.physical:
            return "cpu-synthetic:" + ready["payload_sha256"]
        return f'{self.link.clock_id}:{ready["worker_pid"]}:{ready["cuda_event"]}:{ready["completed_monotonic_ns"]}'

    def recalled(self, name, uid, *, keep=False):
        miss = name == "absent"
        route = "cue" if miss else "recall"
        # Distinguish the booked benchmark target from the independent retraction target in the originals.
        thermal = self.link.thermal(route if name != "withdraw" else "withdraw-recall", "solo")
        if self.role == "A":
            ref = self.refs["withdraw" if name == "withdraw" else "target"]
            self.begin(route, "solo", uid, thermal, ref)
            focus = self.focus(name)
            self.bind_trial(focus)
            posted_ns = self.tx(focus)
            item = self.rx("miss" if miss else "event")
            require(item.header.in_reply_to == focus.header.message_id, "different focus correlation")
            if miss:
                end = item.arrived_ns
                self.observe("no_match", focus.header.source_id, "trusted index returned miss", "remote_index")
                ready = None
            else:
                require(item.header.ref() == self.refs[name], "wrong recalled event")
                ready = self.ready(item)
                end = item.accepted_ns
                self.tx(item.reply)
                if not keep:
                    self.peer.release_mount(item.header.message_id)
            row = self.reverse_sample(focus.header, focus.payload.nbytes, item, ready, posted_ns, end, uid, "solo", thermal)
            self.reverse.append(row)
            return focus.header, item.header, item.reply, row
        item = self.rx("focus")
        require(item.reply is not None and item.reply.header.kind == ("miss" if miss else "event"),
                "different index selection than registered")
        self.tx(item.reply)
        if not miss:
            ack = self.rx("ready")
            require(ack.header.in_reply_to == item.reply.header.message_id, "different recalled event ACK")
        return item.header, item.reply.header, None, None

    def reverse_sample(self, focus, focus_size, item, ready, start, end, uid, mode, thermal):
        recall = ready is not None
        h = item.header
        # For recall, the event packet is the response to the cue. Its bytes are checked at A.
        row = dict(uid=uid, pair_id=self.nonce, measurement_stage_nonce=self.nonce, request_id=focus.message_id,
                   ack_id=h.message_id, ack_for=h.in_reply_to, source_id=focus.source_id,
                   event_version=str(h.version if recall else self.refs["target"].version),
                   expires_id=str(focus.expires_ms), route="recall" if recall else "cue", mode=mode, thermal=thermal,
                   status="ok", initiator="A", peer="B", clock_id=self.link.clock_id, start_ns=start, end_ns=end,
                   end_clock_id=self.link.clock_id, end_host="A", start_event="cue_sent",
                   end_event="local_old_kv_gpu_ready" if recall else "peer_cue_ack",
                   # Cue bytes for a miss, returned cached bytes for a hit. Originals on B retain independent TX/RX.
                   tx_bytes=item.body_bytes if recall else focus_size, rx_bytes=item.body_bytes if recall else focus_size,
                   tx_sha256=h.sha256 if recall else focus.sha256, rx_sha256=h.sha256 if recall else focus.sha256,
                   cue_tx_bytes=focus_size, registered_as_event=False, reencoded=False if recall else None,
                   cached_event_id=h.event_id, gpu_ready_host="A" if recall else None,
                   gpu_ready_fence=self.fence_id(ready) if recall else None, evidence_mode=self.limits["evidence_mode"])
        row.update(cue_message_id=focus.message_id, event_message_id=h.message_id if recall else None)
        self.pending_trial = None
        self.journal("reverse_complete", sample=row)
        return row

    def focus_retract(self):
        focus, event, _, _ = self.recalled("withdraw", self.nonce + "-withdraw", keep=True)
        ref = self.refs["withdraw"]
        if self.role == "B":
            bad = replace(self.packets[self.layout, "withdraw"], payload=self.packets[self.layout, "target"].payload,
                          sha256=self.packets[self.layout, "target"].sha256)
            self.observe("wrong_donor", ref.source_id, "", "before_post",
                         lambda: self.peer.publish(bad, ttl_ms=self.ttl), "differs from the trusted capture")
            delayed = self.event("withdraw")
            self.tx(delayed)
            revoke = self.peer.retract(ref, ttl_ms=self.ttl)
            self.tx(revoke)
            ans = self.rx("retracted")
            require(ans.header.in_reply_to == revoke.header.message_id, "wrong retraction ACK")
            self.observe("duplicate", ref.source_id, "", "local_repeat_control",
                         lambda: self.peer.receive(Frame(ans.header)), "duplicate")
            self.observe("echo", ref.source_id, "", "origin_loopback_control",
                         lambda: self.peer.receive(revoke), "wrong peer direction")
            self.observe("expired", ref.source_id, "", "local_expired_control",
                         lambda: self.peer.receive(Frame(replace(ans.header, message_id=uuid.uuid4().hex,
                                                                expires_ms=max(1, self.peer.wall_ms() - 1000)))),
                         "expired")
            # Exercise the backing index after it has removed the event.
            selected = self.peer.index.select(ref.source_id, ref.epoch, Focus("withdraw", event_id=ref.event_id,
                                               version=ref.version), request_id=uuid.uuid4().hex,
                                               expires_ns=time.monotonic_ns() + self.ttl * 1_000_000)
            require(selected is None, "withdrawn index row still selectable")
            extra = dict(index_revoked=True, cue_registered_as_event=False)
            req, ack = revoke.header, ans.header
        else:
            delayed = self.link.receive_deferred(peer=self.peer, guard=self.guard, record=self.journal, expected_ref=ref)
            inspect = self.peer.receiver.inspect
            before = inspect(ref)
            require(bool(before["handles"]) and self.layout in before["registered"], "withdrawal target never mounted")
            rev = self.rx("retract")
            require(rev.header.ref() == ref and rev.reply.header.in_reply_to == rev.header.message_id,
                    "wrong withdrawal target")
            after = inspect(ref)
            require(after["withdrawn_all"] and not after["registered"] and not after["handles"],
                    "withdrawn target remains live on model worker")
            self.journal("worker_withdrawal", before=before, after=after)
            self.tx(rev.reply)
            self.observe("late_withdrawn", ref.source_id, "", "retained_remote_frame",
                         lambda: self.peer.receive(delayed), "withdrawn")
            try:
                self.peer.with_mount(event.message_id, lambda _: True)
            except BridgeError as exc:
                require("mount unavailable" in str(exc), "existing mount failed for another reason")
                self.journal("retired_handle_checked", message_id=event.message_id, reason=str(exc))
            else:
                raise BridgeError("withdrawn handle remains usable")
            extra = dict(active_mount_revoked=True, late_return_rejected=True)
            req, ack = rev.header, rev.reply.header
        self.recalled("absent", self.nonce + "-miss")
        self.recalled("target", self.nonce + "-sibling")
        return dict(focus_id=focus.message_id, event_transfer_id=event.message_id,
                    retract_id=req.message_id, retract_ack=ack.message_id, **extra)

    def simultaneous(self, index):
        route = "kv5" if self.layout == "raw5" else "kv30"
        name = "absent" if self.layout == "raw5" else "target"
        hit = name == "target"
        opposite = "recall" if hit else "cue"
        group = f"{self.nonce}-duplex-{index}"
        kv_uid, cue_uid = group + "-kv", group + "-cue"
        if self.role == "B":
            packet = self.packets[self.layout, "target"]
            start = self.begin(route, "duplex", kv_uid, "warm", self.refs["target"], duplex_id=group, peer_uid=cue_uid)
            pushed = self.event()
            self.bind_trial(pushed)
            query, _ = self.at_once(pushed, "focus")
            require(query.reply.header.kind == ("event" if hit else "miss"), "bad overlapping recall")
            ack, _ = self.at_once(query.reply, "ready")
            row = self.kv_sample(pushed.header, ack.header, packet.payload.nbytes, start, ack.accepted_ns,
                                 kv_uid, "duplex", "warm", "verified-ready:" + ack.header.message_id)
            if hit:
                final = self.rx("ready")
                require(final.header.in_reply_to == query.reply.header.message_id, "wrong simultaneous recall ACK")
        else:
            self.begin(opposite, "duplex", cue_uid, "warm", self.refs["target"], duplex_id=group, peer_uid=kv_uid)
            focus = self.focus(name)
            self.bind_trial(focus)
            pushed, cue_posted_ns = self.at_once(focus, "event")
            require(pushed.header.in_reply_to is None and pushed.header.ref() == self.refs["target"],
                    "expected independent push")
            ready = self.ready(pushed)
            response, _ = self.at_once(pushed.reply, "event" if hit else "miss")
            require(response.header.in_reply_to == focus.header.message_id, "overlapping reply correlation")
            # TX completion of the push ACK is in our original journal under its unique message ID.
            # For the overlap use the actual interval occupied by the independent push at A.
            span_end = pushed.accepted_ns
            row = self.kv_sample(pushed.header, pushed.reply.header, pushed.body_bytes, pushed.arrived_ns,
                                 span_end, kv_uid, "duplex", "warm", self.fence_id(ready))
            self.peer.release_mount(pushed.header.message_id)
            recalled_ready = self.ready(response) if hit else None
            if hit:
                self.tx(response.reply)
                self.peer.release_mount(response.header.message_id)
            cue_end_ns = response.accepted_ns if hit else response.arrived_ns
            other = self.reverse_sample(focus.header, focus.payload.nbytes, response, recalled_ready, cue_posted_ns,
                                        cue_end_ns, cue_uid, "duplex", "warm")
            overlap = dict(host="A", clock_id=self.link.clock_id,
                           spans={kv_uid:[pushed.arrived_ns, span_end], cue_uid:[cue_posted_ns, cue_end_ns]})
            other.update(duplex_id=group, peer_uid=kv_uid, overlap=overlap)
            row["overlap"] = overlap
            self.reverse.append(other)
            self.journal("overlap_observed", duplex_id=group, overlap=overlap)
        row.update(duplex_id=group, peer_uid=cue_uid)
        return row

    def partial(self, exc):
        """A failed attempt remains in its denominator with the known byte counts and its first UID."""
        row = self.pending_trial
        if row is None:
            return
        request_id = row["request_id"]
        actions = set()
        if request_id is not None:
            with (self.out / "receipts.jsonl").open("rb") as source:
                for line in source:
                    r = json.loads(line)
                    if r.get("message_id", r.get("header", {}).get("message_id")) == request_id:
                        actions.add(r["record"])
        if not row["frame_bound"]:
            transport = "before_frame"
        elif "tx_complete" in actions:
            transport = "completed"
        elif "tx_rejected_before_post" in actions or not actions.intersection({"tx_intent", "tx_unsettled"}):
            transport = "refused"
        else:
            transport = "unsettled"
        if transport in ("before_frame", "refused") and isinstance(exc, BridgeError):
            state = "rejected"
        elif isinstance(exc, TimeoutError) or "timeout" in str(exc).lower():
            state = "timeout"
        else:
            state = "error"
        row.update(status=state, tx_bytes=row["planned_body_bytes"] if transport == "completed" else 0, rx_bytes=0,
                   transferred_bytes_uncertain=transport == "unsettled", error_type=type(exc).__name__,
                   local_transport=transport, received_bytes_basis="no matching return observed at initiator")
        if transport in ("before_frame", "refused"):
            self.pending_trial = None
        self.journal("trial_interrupted", sample=row)
        if self.role == "B" and self.kind in ("a4_small", "a4_large"):
            self.write_sample(self.out / "samples.jsonl", row)
        else:
            self.reverse.append(row)

    def write_sample(self, path, obj):
        with path.open("ab", buffering=0) as sink:
            sink.write(encoded(obj))

    def bench(self):
        route = "kv5" if self.layout == "raw5" else "kv30"
        path = self.out / "samples.jsonl"
        path.open("xb").close()
        counts = {"cold":0, "warm":0, "duplex":0}
        if route in self.cold:
            row, proof = self.cold[route]
            self.write_sample(path, dict(row, pair_id=self.nonce, first_observation=proof))
            counts["cold"] += 1
        while counts["warm"] < self.limits["warm_samples"]:
            index = counts["warm"] + counts["cold"]
            row = self.push(f"{self.nonce}-push-{index}")
            self.write_sample(path, row)
            counts[row["thermal"]] += 1
        # Time the reverse route independently of the large/small push populations.
        # The receiver stage never generates a model token in this measurement.
        for index in range(self.limits["warm_samples"]):
            self.recalled("absent" if self.layout == "raw5" else "target", f"{self.nonce}-focus-{index}")
        for index in range(self.limits["duplex_samples"]):
            row = self.simultaneous(index)
            self.write_sample(path, row)
            counts["duplex"] += 1
        return dict(samples=evidence(path), counts=counts)

    def execute(self):
        if self.kind == "mount30":
            return self.push(self.nonce + "-first-kv30", generate=True)
        if self.kind == "focus_retract":
            return self.focus_retract()
        return self.bench()


def run_stage(kind, *, role, link, peers, refs, packets, consume, guard, out, stage_nonce, limits):
    """Run one already reserved station stage. The resident link and peers span the whole window."""
    require(kind in ("mount30", "focus_retract", "a4_small", "a4_large") and role in ("A", "B"),
            "unexpected station stage or role")
    require(set(peers) == {"raw5", "event30"} and set(refs) == {"target", "withdraw"}
            and all(p.role == role for p in peers.values()), "unbound resident peers")
    require(type(stage_nonce) is str and len(stage_nonce) == 32
            and all(c in "0123456789abcdef" for c in stage_nonce), "invalid common stage nonce")
    require(set(limits) == {"ttl_ms", "warm_samples", "duplex_samples", "payload_tokens", "evidence_mode"}
            and all(type(limits[k]) is int and limits[k] > 0
                    for k in ("ttl_ms", "warm_samples", "duplex_samples", "payload_tokens")),
            "ambiguous stage limits")
    mode = limits["evidence_mode"]
    require(mode in ("spark-roce-gpu", "cpu-synthetic"), "unregistered evidence mode")
    if mode == "spark-roce-gpu":
        info = link.transport.info
        require(info["backend"] == 1 and info["registered_path"] == 1 and info["registered_bytes"] > 0,
                "physical observations require actual registered verbs buffers")
        require(limits["payload_tokens"] == 385 and limits["warm_samples"] == 100 and limits["duplex_samples"] == 2,
                "different physical denominators")
    out = Path(out)
    guard()
    journal = Journal(out / "receipts.jsonl", role, kind, stage_nonce, link.clock_id)
    wave = Wave(kind, role, link, peers, refs, packets, consume, guard, out, stage_nonce, limits, journal)
    try:
        journal("stage_start", transport=link.transport.info, limits=limits)
        result = wave.execute()
        guard()
        journal("complete", controls=len(wave.controls), measured_reverse=len(wave.reverse))
        return dict(result, journal=evidence(out / "receipts.jsonl"), evidence_mode=mode)
    except BaseException as err:
        try:
            wave.partial(err)
        except Exception as journal_error:
            err.add_note(f"could not write the partial trial: {journal_error!r}")
        journal("interrupted", reason=type(err).__name__, diagnostic=str(err)[:350],
                unsettled_trial=wave.pending_trial)
        raise
    finally:
        journal.file.close()
        for name, rows in (("control-results.jsonl", wave.controls), ("reverse-samples.jsonl", wave.reverse)):
            with (out / name).open("xb") as sink:
                for row in rows:
                    sink.write(encoded(row))
