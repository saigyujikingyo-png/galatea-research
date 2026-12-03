"""vLLM worker_extension_cls=model.worker.DuplexWorker, collective RPC native_duplex."""
from contextlib import ExitStack
from dataclasses import asdict
import os
from threading import Lock
import json
import struct
import re
import sys
import time
import torch
from uuid import uuid4
from threading import RLock

from galatea_duplex.contracts import EventPacket, EventRef
from .payload import require, sha, snapshot
from .prefill import PhysicalPrefill
from .registration import MAX_MANIFEST, read_binding, read_manifest, verify_model
from .runtime import (Capture, NativeReceiver, PILOT_SHA, INPUTS_SHA, attention, check_module,
                      mount_prefill, request_span, topology)


class DuplexWorker:
    def native_duplex(self, action, data):
        if action == "attach":
            require(not hasattr(self,"_duplex"), "worker already attached")
            import pilot_worker
            from vllm.model_executor.models import gemma4
            check_module(gemma4, "e3922b9373db89b1aec00b06f4128448056f324e36c9ce7b81927bda04da3a33")
            check_module(pilot_worker, PILOT_SHA)
            check_module(sys.modules["pilot_inputs"], INPUTS_SHA)
            attention()
            require(torch.device(self.model_runner.device) == torch.device("cuda:0"),
                    "physical TP1 worker requires the sole visible CUDA device")
            cfg = self.model_runner.vllm_config
            text = cfg.model_config.hf_text_config
            require(cfg.model_config.enforce_eager and cfg.parallel_config.tensor_parallel_size == 1
                    and cfg.scheduler_config.max_num_seqs == 1 and not cfg.cache_config.enable_prefix_caching
                    and str(cfg.model_config.dtype) == "torch.bfloat16" and cfg.model_config.quantization == "modelopt_fp4"
                    and cfg.cache_config.cache_dtype == "bfloat16" and cfg.speculative_config is None
                    and text.sliding_window == 1024 and getattr(text, "attn_logit_softcapping", None) in (None,0),
                    "requires the original eager TP1 single uncached prefill and native mask")
            identity = verify_model(cfg.model_config.model,sys.modules["pilot_inputs"])
            pilot = pilot_worker.PilotWorker.gemma_pilot
            ident = pilot(self, "attach", {})
            try:
                topology(self._pilot_capture.model.language_model.model)
                self._duplex = _Session(self,pilot)
            except BaseException:
                pilot(self,"detach",{})
                raise
            return dict(ident, model_identity=identity)
        s = self._duplex
        if action == "detach":
            try:
                s.close_channels()
                s.abort()
                for m in s.mounts.values():
                    m.discard()
            finally:
                del self._duplex
                s.pilot(self,"detach",{})
            return True
        return s.dispatch(action,data)


class _Session:
    def __init__(self,worker,pilot):
        self.worker, self.pilot = worker,pilot
        self.registrations, self.mounts = {}, {}
        self.control = RLock()
        self.nonces = set()
        self.client_uids = set()
        self.withdrawn = set()
        self.pending = None
        self.stage_channels = {}
        self.stage_inflight = {}
        self.channels_closing = False

    def channel_lost(self, channel):
        with self.control:
            self.stage_channels.pop(channel.id, None)
            for key, mount in list(self.mounts.items()):
                if getattr(mount, "stage_channel", None) is channel and mount.state == "staged":
                    mount.discard()
                    del self.mounts[key]

    def close_channels(self):
        with self.control:
            self.channels_closing = True
            channels = list(self.stage_channels.values())
        for channel in channels:
            channel.close()

    def add_registrations(self, rows, until):
        require(type(until) is int and time.monotonic_ns()<until,"expired local registration")
        for key in rows:
            layout,ref = key
            require(key not in self.registrations and key not in self.withdrawn and (None,ref) not in self.withdrawn,
                    "duplicate or withdrawn registration")
        self.registrations.update({k:(b,d,until) for k,(b,d) in rows.items()})

    def resolve(self,layout,ref):
        b,digest,until = self.registrations[layout,ref]
        require(time.monotonic_ns()<until,"expired local registration")
        return b,digest

    def abort(self, expected=None):
        p = self.pending
        if p is not None and (expected is None or p is expected):
            try:
                error = RuntimeError("prefill cancelled")
                p["stack"].__exit__(type(error), error, None)
            finally:
                probe = p.get("probe")
                if probe is not None and probe.active is p.get("pilot_state"):
                    probe.active = None
                if self.pending is p:
                    self.pending = None

    def dispatch(self,action,data):
        if action in ("register","register_manifest","inspect","retract","activate","discard","discard_stage",
                      "arm_capture","arm_receive","abort"):
            with self.control:
                return self._dispatch(action,data)
        return self._dispatch(action,data)

    def _dispatch(self,action,data):
        if action == "register":
            binding = read_binding(data["binding"])
            require(re.fullmatch(r"[0-9a-f]{64}",data["sha256"]),"invalid packet SHA")
            require(data.get("layout",binding.layout)==binding.layout,"contradictory registration layout")
            self.add_registrations({(binding.layout,binding.ref):(binding,data["sha256"])},data["until_ns"])
            return True
        if action == "register_manifest":
            rows = read_manifest(data["manifest"],data["manifest_sha256"])
            self.add_registrations(rows,data["until_ns"])
            return True
        if action == "inspect":
            ref = EventRef(**data["ref"])
            return dict(ref=asdict(ref),worker_pid=os.getpid(),observed_monotonic_ns=time.monotonic_ns(),
                        registered=sorted(layout for layout,r in self.registrations if r==ref),
                        handles={k:dict(layout=m.binding.layout,state=m.state) for k,m in self.mounts.items() if m.binding.ref==ref},
                        withdrawn_all=(None,ref) in self.withdrawn,
                        withdrawn_layouts=sorted(l for l,r in self.withdrawn if r==ref and l is not None))
        if action == "retract":
            ref = EventRef(**data["ref"])
            layout = data.get("layout")
            require(layout in (None,"raw5","event30"),"invalid withdrawn layout")
            self.withdrawn.add((layout,ref))
            for key in list(self.registrations):
                if key[1]==ref and layout in (None,key[0]):
                    del self.registrations[key]
            for handle,m in list(self.mounts.items()):
                if m.binding.ref==ref and layout in (None,m.binding.layout):
                    m.discard()
                    del self.mounts[handle]
            return True
        if action == "stage_channel_open":
            from .stage_ipc import WorkerChannel
            with self.control:
                key = data["channel"]
                require(not self.channels_closing and key not in self.stage_channels, "closing session or duplicate stage channel")
                channel = WorkerChannel(key, data["station_pid"], self.channel_lost)
                self.stage_channels[key] = channel
            return dict(channel=key, worker_pid=os.getpid())

        if action in ("stage", "stage_fd"):
            return self.stage(data, use_fd=action == "stage_fd")
        if action == "discard_stage":
            key = (data["channel"], data["transfer_id"])
            self.stage_inflight.pop(key, None)
            for handle, mount in list(self.mounts.items()):
                if getattr(mount, "stage_transfer", None) == key and mount.state == "staged":
                    mount.discard()
                    del self.mounts[handle]
            return True
        if action == "activate":
            self.mounts[data["handle"]].activate()
            return True
        if action == "discard":
            m = self.mounts.pop(data["handle"],None)
            if m is not None:
                m.discard()
            return True
        if action == "abort":
            if self.pending is not None:
                require(self.pending["nonce"] == data["nonce"],"abort for another request")
                self.abort()
            return True
        if action in ("arm_capture","arm_receive"):
            return self.arm(action,data)
        require(action == "take", "unknown worker action")
        require(isinstance(data.get("nonce"), str), "missing take nonce")
        return self.take(data.get("terminal"), nonce=data["nonce"])

    def stage(self, data, *, use_fd):
        ref, layout = EventRef(**data["ref"]), data.get("layout")
        channel = key = None
        claim = object()
        with self.control:
            if layout is None:
                candidates = [l for l, r in self.registrations if r == ref]
                require(len(candidates) == 1, "layout required for ambiguous registration")
                layout = candidates[0]
            expected = self.resolve(layout, ref)
            if use_fd:
                channel = self.stage_channels[data["channel"]]
                require(data["sha256"] == expected[1], "stage digest differs from registration")
                require(re.fullmatch(r"[0-9a-f]{32}", data["transfer_id"]), "invalid transfer ID")
                key = (channel.id, data["transfer_id"])
                require(key not in self.stage_inflight, "duplicate stage in progress")
                self.stage_inflight[key] = claim
        try:
            receiver = NativeReceiver(self.worker.model_runner.device, lambda ref: self.resolve(layout, ref))
            if channel is None:
                mount = receiver.stage(ref, memoryview(data["payload"]))
            else:
                with channel.mapping(data) as mapping:
                    mount = receiver.stage(ref, mapping)
            with self.control:
                try:
                    require(self.resolve(layout, ref) == expected, "registration changed before handle publication")
                    handle = uuid4().hex
                    if channel is not None:
                        require(not self.channels_closing and self.stage_channels.get(channel.id) is channel
                                and not channel.dead.is_set(), "stage station disconnected before publication")
                        require(self.stage_inflight.get(key) is claim, "stage cancelled before publication")
                        mount.stage_channel, mount.stage_transfer = channel, key
                        mount.ready_receipt.update(stage_request=dict(data), stage_handle=handle)
                    self.mounts[handle] = mount
                    return dict(handle=handle, ready_receipt=mount.ready_receipt)
                except BaseException:
                    mount.discard()
                    raise
        finally:
            if key is not None:
                with self.control:
                    if self.stage_inflight.get(key) is claim:
                        del self.stage_inflight[key]

    def arm(self,action,data):
        require(self.pending is None,"overlapping prefill")
        capture = action == "arm_capture"
        nonce = data["nonce"]
        ids = list(data["ids"])
        mount = None if capture else self.mounts[data["handle"]]
        binding = read_binding(data["binding"]) if capture else mount.binding
        require(isinstance(nonce,str) and nonce and nonce not in self.nonces, "reused prefill nonce")
        require(not capture or binding.donor_nonce == nonce,"incorrect producer nonce")
        require((None,binding.ref) not in self.withdrawn and (binding.layout,binding.ref) not in self.withdrawn,
                "event withdrawn before prefill")
        request_span(binding,ids)
        client = data.get("client_uid")
        require(isinstance(client, str) and client.strip() == client and client and client not in self.client_uids,
                "missing or reused client UID")
        self.client_uids.add(client)
        self.nonces.add(nonce)
        stack = ExitStack()
        self.pending = p = dict(stack=stack,ids=ids,binding=binding,nonce=nonce,capture=capture)
        try:
            probe = p["probe"] = self.worker._pilot_capture
            self.pilot(self.worker,"arm",dict(nonce=nonce,kind="right" if capture else "donor"))
            p["pilot_state"] = probe.active
            p["model"] = probe.model
            p["weights"] = getattr(self,"weights",None)
            p["weight_digest"] = p["weights"].current() if p["weights"] is not None else None
            gate = p["gate"] = PhysicalPrefill(self.worker.model_runner, probe, ids, nonce, client,
                                                lambda: self.check_request(p), mount)
            first = probe.model.language_model.model.layers[0].self_attn
            stack.callback(first.register_forward_pre_hook(gate.before_attention, prepend=True, with_kwargs=True).remove)
            stack.callback(first.qkv_proj.register_forward_pre_hook(gate.before_qkv, prepend=True).remove)
            if capture:
                p["encoder"] = Capture(probe, binding, ids, stack, gate.in_use)
            else:
                p["mount"] = mount
                original = probe.model.compute_logits
                def capture_logits(hidden):
                    out = original(hidden)
                    require("sampler_logits" not in p and out.shape==(1,262144),"receiver sampler shape/repeat")
                    p["sampler_logits"] = out.detach().to("cpu",copy=True).contiguous()
                    return out
                probe.model.compute_logits = capture_logits
                stack.callback(setattr,probe.model,"compute_logits",original)
                p["seen"] = stack.enter_context(mount_prefill(mount,probe.model.language_model.model,
                                              self.worker.model_runner,ids,nonce,gate.donors))
            return True
        except BaseException:
            self.abort()
            raise

    def check_request(self,p):
        probe = p["probe"]
        require(self.worker._duplex is self and self.pending is p and self.worker._pilot_capture is probe
                and probe.active is p["pilot_state"] and probe.active["nonce"] == p["nonce"]
                and probe.model is p["model"] and self.worker.model_runner is p["gate"].runner
                and self.worker.model_runner.get_model() is p["model"],
                "return from a retired worker, model or pilot request")
        weights = getattr(self,"weights",None)
        require(weights is p["weights"] and (weights is None or weights.current() == p["weight_digest"]),
                "return from a different weight generation")
        b = p["binding"]
        require((None,b.ref) not in self.withdrawn and (b.layout,b.ref) not in self.withdrawn,
                "event withdrawn before return")
        if not p["capture"]:
            p["mount"].check_live()
        return True

    def take(self,terminal=None,*,nonce=None):
        # Claim once before releasing the lock for potentially slow tensor copies.
        with self.control:
            p = self.pending
            require(p is not None and (nonce is None or nonce == p["nonce"]), "wrong take nonce")
            require(not p.get("taking"), "take already in progress")
            p["taking"] = True
        try:
            self.check_request(p)
            fields = p["pilot_state"]["fields"]
            n = len(p["ids"])
            require(fields["embed_ids"].flatten().tolist() == p["ids"] and fields["position_ids"].flatten().tolist() == list(range(n))
                    and fields["batch"]["bounds"] == [0,n] and fields["batch"]["computed"] == 0
                    and isinstance(fields["sampler_argmax"], int), "incomplete physical prefill/logits")
            uid = fields["batch"]["uid"]
            common = dict(uid=uid, nonce=p["nonce"], argmax=fields["sampler_argmax"],
                          physical_prefill=p["gate"].receipt(uid,terminal))
            if p["capture"]:
                packet = p["encoder"].finish(fields)
                result = dict(**common, ref=asdict(packet.ref), payload=snapshot(packet.payload), sha256=packet.sha256, costs=p["encoder"].costs)
                with self.control:
                    self.check_request(p)
                    return result
            # Removing hooks and restoring compute_logits must finish before an abort can rearm the worker.
            with self.control:
                self.check_request(p)
                p["stack"].close()  # checks that every installed hook reached the decoder
            result = dict(**common,layers=p["seen"],vocabulary={})
            for field,tensor in (("native_logits",fields["native_logits"]),("sampler_logits",p["sampler_logits"])):
                require(isinstance(tensor,torch.Tensor) and tensor.is_floating_point() and tensor.numel()==262144,
                        "incomplete receiver vocabulary")
                if field=="sampler_logits":
                    require(int(tensor.argmax())==common["argmax"],"emitted token differs from sampler")
                raw = tensor.detach().cpu().contiguous().view(torch.uint8).numpy().tobytes()
                result[field] = raw
                result["vocabulary"][field] = dict(dtype=str(tensor.dtype),shape=list(tensor.shape),
                    elements=tensor.numel(),nbytes=len(raw),byteorder=sys.byteorder,sha256=sha(raw))
            with self.control:
                self.check_request(p)
                return result
        finally:
            with self.control:
                self.abort(p)


def captured_packet(result):
    """Reconstruct the public EventPacket after collective RPC TP1 serialization."""
    raw = result["payload"]
    require(type(raw) is bytes and sha(raw)==result["sha256"], "capture RPC bytes changed")
    return EventPacket(EventRef(**result["ref"]),memoryview(raw),result["sha256"])


class RPCReceiver:
    """Root synchronous NativeReceiver over a TP1 sender returning its single worker result."""
    def __init__(self, call, *, layout=None, stage_transport="pickle"):
        require(layout in (None,"raw5","event30"),"invalid receiver layout")
        require(stage_transport in ("pickle", "sealed_memfd"), "unknown stage transport")
        self.call, self.layout = call, layout
        self.stage_transport = stage_transport
        self.stage_frame = self._stage_frame if stage_transport == "sealed_memfd" else None
        self._channel_lock = Lock()
        self._channel = None
        self._closed = False

    def close(self):
        with self._channel_lock:
            self._closed = True
            if self._channel is not None:
                self._channel.close()

    def _publisher(self):
        from .stage_ipc import Publisher
        with self._channel_lock:
            require(not self._closed, "stage receiver closed")
            if self._channel is None or self._channel.closed:
                self._channel = Publisher(self.call)
            return self._channel

    def _stage_frame(self, ref, frame):
        h = frame.header
        return self.stage(ref, frame.payload, request_id=h.message_id, session=h.session,
                          in_reply_to=h.in_reply_to, source_digest=h.sha256,
                          sources=[asdict(grant) for grant in h.sources])

    def register(self,binding,expected_sha256,until_ns):
        require(self.layout in (None,binding.layout),"receiver/registration layout mismatch")
        return self.call("register",dict(binding=asdict(binding),layout=binding.layout,sha256=expected_sha256,until_ns=until_ns))

    def register_manifest(self,manifest,manifest_sha256,until_ns):
        require(type(manifest) is bytes and len(manifest)<=MAX_MANIFEST,"manifest extent")
        return self.call("register_manifest",dict(manifest=manifest,manifest_sha256=manifest_sha256,until_ns=until_ns))

    def inspect(self,ref):
        return self.call("inspect",dict(ref=asdict(ref)))

    def retract(self,ref,*,layout=None):
        return self.call("retract",dict(ref=asdict(ref),layout=layout))

    def _discard_stage(self, channel, meta):
        # A lost or crossed reply cannot authorize a discard by the returned handle.
        try:
            require(self.call("discard_stage", dict(channel=channel.id, transfer_id=meta["transfer_id"])) is True,
                    "stage cancellation unconfirmed")
        except Exception:
            channel.close()

    def stage(self, ref, payload, *, request_id=None, session=None, in_reply_to=None, source_digest=None, sources=None):
        from galatea_duplex.wire import MAX_BODY
        require(isinstance(payload, memoryview) and payload.c_contiguous and
                0 < payload.nbytes <= MAX_BODY, "bounded stage RPC")
        start = time.monotonic_ns()
        if self.stage_transport == "sealed_memfd":
            from .stage_ipc import sealed_copy
            channel = self._publisher()
            snapshot_start = time.monotonic_ns()
            transfer = uuid4().hex
            meta = dict(channel=channel.id, transfer_id=transfer, request_id=request_id or transfer,
                        session=session, in_reply_to=in_reply_to, ref=asdict(ref), layout=self.layout,
                        sources=sources if sources is not None else [dict(source_id=ref.source_id, revision=ref.epoch)],
                        payload_bytes=payload.nbytes, sha256=source_digest if source_digest is not None else sha(payload))
            with sealed_copy(payload) as fd:
                prefix = os.pread(fd, 4, 0)
                hlen, = struct.unpack(">I", prefix)
                require(0 < hlen <= 32768 and 4+hlen < payload.nbytes, "receipt manifest length")
                header = os.pread(fd, hlen, 4)
                try:
                    with channel.offer(meta, fd):
                        sent = time.monotonic_ns()
                        result = self.call("stage_fd", meta)
                except BaseException:
                    self._discard_stage(channel, meta)
                    raise
                done = time.monotonic_ns()
            digest, size, copied = meta["sha256"], payload.nbytes, payload.nbytes
        else:
            snapshot_start = start
            raw = snapshot(payload)
            sent = time.monotonic_ns()
            result = self.call("stage", dict(ref=asdict(ref), layout=self.layout, payload=raw))
            done = time.monotonic_ns()
            meta = None
        try:
            require(isinstance(result,dict) and isinstance(result.get("handle"),str) and result["handle"],"missing worker handle")
            if meta is None:
                digest, size, copied = sha(raw), len(raw), 0 if raw is payload.obj else len(raw)
                hlen, = struct.unpack_from(">I", raw)
                require(0 < hlen <= 32768, "receipt manifest length")
                header = raw[4:4+hlen]
            ready = result["ready_receipt"]
            if meta is not None:
                require(ready["stage_request"] == meta and ready["stage_handle"] == result["handle"]
                        and ready["worker_pid"] == channel.worker_pid,
                        "different stage request or worker")
            require(ready["ref"]==asdict(ref) and ready["layout"] in ("raw5","event30") and self.layout in (None,ready["layout"])
                    and ready["payload_sha256"]==digest and ready["payload_bytes"]==size
                    and ready["cuda_event_complete"] is True and ready["cuda_event"]>0 and ready["worker_pid"]>0
                    and ready["device"].startswith("cuda:") and ready["completed_utc_ns"]>0
                    and 0<ready["completed_monotonic_ns"]<=ready["verified_monotonic_ns"]
                    and len(ready["segments"])==(5 if ready["layout"]=="raw5" else 60),"unverified CUDA stage")
            manifest = json.loads(header)
            expected = [dict(layer=x["layer"],field=x["field"],bytes=x["nbytes"],sha256=x["sha256"]) for x in manifest["segments"]]
            require(expected==ready["segments"] and manifest["binding"]["layout"]==ready["layout"]
                    and manifest["binding"]["ref"]==ready["ref"] and manifest["binding"]["start"]==ready["start"]
                    and manifest["binding"]["end"]==ready["end"],"CUDA readback differs from received manifest")
            ready = dict(ready, station_verify_ns=time.monotonic_ns()-done, station_rpc_ns=done-sent,
                         station_snapshot_ns=sent-snapshot_start, station_snapshot_copy_bytes=copied)
            if meta is not None:
                ready.update(stage_transport="sealed_memfd", station_channel_ns=snapshot_start-start, stage_rpc_payload_bytes=0,
                             stage_fd_payload_bytes=size)
            return _RemoteMount(self.call, result["handle"], ready)
        except BaseException:
            if meta is not None:
                self._discard_stage(channel, meta)
            elif isinstance(result, dict) and result.get("handle"):
                self.call("discard", dict(handle=result["handle"]))
            raise


class _RemoteMount:
    def __init__(self,call,handle,ready_receipt):
        self.call,self.handle,self.ready_receipt = call,handle,ready_receipt

    def activate(self):
        require(self.call("activate",dict(handle=self.handle)) is True,"activation failed")

    def discard(self):
        require(self.call("discard",dict(handle=self.handle)) is True,"discard failed")
