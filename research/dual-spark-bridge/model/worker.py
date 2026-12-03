"""vLLM worker_extension_cls=model.worker.DuplexWorker, collective RPC native_duplex."""
from contextlib import ExitStack
from dataclasses import asdict
import os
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
from .registration import MAX_MANIFEST, read_binding, read_manifest, verify_model
from .runtime import (Capture, NativeReceiver, PILOT_SHA, INPUTS_SHA, attention, check_module,
                      checked_prefill_uid, mount_prefill, request_span, topology)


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
            # Keep the exact native method before PilotObserver installs its pixel/tower observer.
            native_embed = self.model_runner.get_model().embed_input_ids
            ident = pilot(self, "attach", {})
            try:
                topology(self._pilot_capture.model.language_model.model)
                self._duplex = _Session(self,pilot,identity,native_embed=native_embed)
            except BaseException:
                pilot(self,"detach",{})
                raise
            return dict(ident, model_identity=identity)
        s = self._duplex
        if action == "detach":
            try:
                s.abort()
                for m in s.mounts.values():
                    m.discard()
            finally:
                try:
                    if s.weights is not None:
                        s.weights.close()
                finally:
                    del self._duplex
                    s.pilot(self,"detach",{})
            return True
        return s.dispatch(action,data)


class _Session:
    def __init__(self,worker,pilot,identity=None,*,native_embed=None):
        self.native_embed = native_embed
        self.worker, self.pilot = worker,pilot
        self.model_identity = identity
        self.weights = None
        self.registrations, self.mounts = {}, {}
        self.control = RLock()
        self.nonces = set()
        self.withdrawn = set()
        self.pending = None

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

    def check_weights(self):
        if self.weights is None:
            return
        try:
            self.weights.current()
        except BaseException:
            with self.control:
                self.abort()
                for mount in self.mounts.values():
                    mount.discard()
                self.mounts.clear()
                self.registrations.clear()
            raise

    def dispatch(self,action,data):
        if action == "bind_weight_generation":
            from .weight_generation import WeightGeneration
            with self.control:
                require(data == {} and self.weights is None and self.model_identity is not None
                        and not self.registrations and not self.mounts and not self.nonces and self.pending is None,
                        "weight generation must bind once on a fresh verified resident")
                # An adapter-capable loader provides its reader on this worker, never in RPC arguments.
                read_activation = getattr(self.worker, "read_active_duplex_weights", None)
                self.weights = WeightGeneration(self.worker, self.model_identity, read_activation,
                                                on_weight_change=getattr(self.worker, "before_duplex_weight_change", None))
                return self.weights.receipt()
        if action == "weight_state":
            with self.control:
                require(data == {} and self.weights is not None, "unbound worker weights")
                self.check_weights()
                return self.weights.receipt()
        if action in ("inspect","retract","discard","abort"):
            with self.control:
                return self._dispatch(action,data)
        self.check_weights()
        if action in ("register","register_manifest","activate","arm_capture","arm_receive"):
            with self.control:
                result = self._dispatch(action,data)
        else:
            result = self._dispatch(action,data)
        self.check_weights()
        return result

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
        if action == "stage":
            ref = EventRef(**data["ref"])
            layout = data.get("layout")
            with self.control:
                if layout is None:
                    candidates = [l for l,r in self.registrations if r==ref]
                    require(len(candidates)==1,"layout required for ambiguous registration")
                    layout = candidates[0]
                expected = self.resolve(layout,ref)
            receiver = NativeReceiver(self.worker.model_runner.device,lambda ref:self.resolve(layout,ref))
            mount = receiver.stage(ref,memoryview(data["payload"]))
            with self.control:
                try:
                    require(self.resolve(layout,ref)==expected,"registration changed before handle publication")
                    handle = uuid4().hex
                    self.mounts[handle] = mount
                    return dict(handle=handle,ready_receipt=mount.ready_receipt)
                except BaseException:
                    mount.discard()
                    raise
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
        return self.take(data["nonce"], data.get("terminal"))

    def arm(self,action,data):
        require(self.pending is None,"overlapping prefill")
        capture = action == "arm_capture"
        nonce = data["nonce"]
        ids = list(data["ids"])
        mount = None if capture else self.mounts[data["handle"]]
        binding = read_binding(data["binding"]) if capture else mount.binding
        require(isinstance(nonce,str) and nonce and nonce not in self.nonces, "reused prefill nonce")
        require(not capture or binding.donor_nonce == nonce,"incorrect producer nonce")
        require((None, binding.ref) not in self.withdrawn and (binding.layout, binding.ref) not in self.withdrawn,
                "event withdrawn before prefill")
        request_span(binding,ids)
        self.nonces.add(nonce)
        stack = ExitStack()
        client_uid = data.get("client_uid")
        self.pending = p = dict(stack=stack, ids=ids, binding=binding, nonce=nonce, capture=capture,
                                client_uid=client_uid, mount=mount, runner=self.worker.model_runner,
                                resident=getattr(self.worker, "_duplex", None), weights=self.weights)
        try:
            probe = p["probe"] = self.worker._pilot_capture
            p["model"] = probe.model
            require(p["resident"] is None or p["resident"] is self, "worker session changed before prefill")
            p["weight_digest"] = self.weights.current() if self.weights is not None else None
            self.pilot(self.worker,"arm",dict(nonce=nonce,kind="right" if capture else "donor"))
            p["pilot_state"] = probe.active
            if "projected_look" in data:
                from .projected_merge import install_projected
                install_projected(self,p,data["projected_look"])
                p["projected"] = True

            def current_request():
                self.check_request(p)
                uid = p.get("scheduled_uid")
                return uid is not None and list(p["runner"].input_batch.req_ids) == [uid]

            def verify_prefill(module, args, kwargs=None):
                if self.pending is not p:
                    return
                self.check_request(p)
                require("scheduled_uid" not in p, "nonexclusive or repeated prefill")
                p["scheduled_uid"] = checked_prefill_uid(self.worker.model_runner, ids, nonce, args, kwargs,
                                                         client_uid=client_uid, capture=capture)

            # vLLM's eager wrapper calls the inner model's forward directly. This attention
            # still goes through Module.__call__ with the positions actually used by Gemma.
            first = probe.model.language_model.model.layers[0].self_attn
            guard = first.register_forward_pre_hook(verify_prefill, prepend=True, with_kwargs=True)
            stack.callback(guard.remove)
            if capture:
                p["encoder"] = Capture(probe, binding, ids, stack, current_request=current_request)
            else:
                original = probe.model.compute_logits
                def capture_logits(hidden):
                    out = original(hidden)
                    require("sampler_logits" not in p and out.shape==(1,262144),"receiver sampler shape/repeat")
                    p["sampler_logits"] = out.detach().to("cpu",copy=True).contiguous()
                    return out
                probe.model.compute_logits = capture_logits
                stack.callback(setattr,probe.model,"compute_logits",original)
                runner = self.worker.model_runner

                p["seen"] = stack.enter_context(mount_prefill(mount, probe.model.language_model.model,
                                              runner, ids, nonce, current_request=current_request))
            return True
        except BaseException:
            self.abort()
            raise

    def check_request(self, p):
        probe = p["probe"]
        runner = p["runner"]
        require(self.pending is p and getattr(self.worker, "_duplex", None) is p["resident"]
                and self.worker._pilot_capture is probe and probe.active is p["pilot_state"]
                and probe.active["nonce"] == p["nonce"] and probe.model is p["model"]
                and self.worker.model_runner is runner, "retired prefill, pilot or worker")
        if self.model_identity is not None or hasattr(runner, "get_model"):
            require(runner.get_model() is p["model"], "loaded model changed during prefill")
        require(self.weights is p["weights"] and (self.weights is None or self.weights.current() == p["weight_digest"]),
                "weight generation changed during prefill")
        b = p["binding"]
        require((None, b.ref) not in self.withdrawn and (b.layout, b.ref) not in self.withdrawn,
                "event withdrawn during prefill")
        if p["mount"] is not None:
            p["mount"].check_live()

    def take(self, nonce, terminal):
        # Tensor copies can overlap a withdrawal. Keep the final check and return under the control lock.
        with self.control:
            p = self.pending
            require(p is not None and p["nonce"] == nonce, "wrong take nonce")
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
            require(p.get("scheduled_uid") == uid and uid is not None, "missing or different first-attention UID")
            if terminal is not None:
                require(type(terminal) is dict and set(terminal) == {"client_uid", "token_id"}
                        and p["client_uid"] is not None and terminal["client_uid"] == p["client_uid"]
                        and type(terminal["token_id"]) is int and terminal["token_id"] == fields["sampler_argmax"],
                        "terminal response differs from the worker's emission")
            scheduled = list(p["runner"].input_batch.req_ids)
            require(scheduled == [uid] or (not scheduled and terminal is not None and uid not in p["runner"].requests),
                    "request already replaced or missing its terminal response")
            common = dict(uid=uid, nonce=p["nonce"], argmax=fields["sampler_argmax"])
            if p.get("projected"):
                observed = fields["projected_merge"]
                require(observed["worker_uid"] == uid and "encoded_image" not in fields,
                        "different projected merge or unexpected local tower")
                common["projected_merge"] = observed
            if self.weights is not None:
                common["worker_weights"] = self.weights.receipt()
            if p["capture"]:
                packet = p["encoder"].finish(fields)
                result = dict(**common, ref=asdict(packet.ref), payload=snapshot(packet.payload), sha256=packet.sha256, costs=p["encoder"].costs)
                with self.control:
                    self.check_request(p)
                    return result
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
    def __init__(self,call,*,layout=None):
        require(layout in (None,"raw5","event30"),"invalid receiver layout")
        self.call,self.layout = call,layout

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

    def stage(self,ref,payload):
        from galatea_duplex.wire import MAX_BODY
        require(isinstance(payload,memoryview) and payload.c_contiguous and 0 < payload.nbytes <= MAX_BODY,"bounded stage RPC")
        start = time.monotonic_ns()
        raw = snapshot(payload)
        sent = time.monotonic_ns()
        result = self.call("stage",dict(ref=asdict(ref),layout=self.layout,payload=raw))
        done = time.monotonic_ns()
        require(isinstance(result,dict) and isinstance(result.get("handle"),str) and result["handle"],"missing worker handle")
        try:
            ready = result["ready_receipt"]
            require(ready["ref"]==asdict(ref) and ready["layout"] in ("raw5","event30") and self.layout in (None,ready["layout"])
                    and ready["payload_sha256"]==sha(raw) and ready["payload_bytes"]==len(raw)
                    and ready["cuda_event_complete"] is True and ready["cuda_event"]>0 and ready["worker_pid"]>0
                    and ready["device"].startswith("cuda:") and ready["completed_utc_ns"]>0
                    and 0<ready["completed_monotonic_ns"]<=ready["verified_monotonic_ns"]
                    and len(ready["segments"])==(5 if ready["layout"]=="raw5" else 60),"unverified CUDA stage")
            hlen, = struct.unpack_from(">I",raw)
            require(0<hlen<=32768,"receipt manifest length")
            header = json.loads(raw[4:4+hlen])
            expected = [dict(layer=x["layer"],field=x["field"],bytes=x["nbytes"],sha256=x["sha256"]) for x in header["segments"]]
            require(expected==ready["segments"] and header["binding"]["layout"]==ready["layout"]
                    and header["binding"]["ref"]==ready["ref"] and header["binding"]["start"]==ready["start"]
                    and header["binding"]["end"]==ready["end"],"CUDA readback differs from received manifest")
            ready=dict(ready,station_verify_ns=time.monotonic_ns()-done,station_rpc_ns=done-sent,station_snapshot_ns=sent-start,
                       station_snapshot_copy_bytes=0 if raw is payload.obj else len(raw))
            return _RemoteMount(self.call,result["handle"],ready)
        except BaseException:
            self.call("discard",dict(handle=result["handle"]))
            raise


class _RemoteMount:
    def __init__(self,call,handle,ready_receipt):
        self.call,self.handle,self.ready_receipt = call,handle,ready_receipt

    def activate(self):
        require(self.call("activate",dict(handle=self.handle)) is True,"activation failed")

    def discard(self):
        require(self.call("discard",dict(handle=self.handle)) is True,"discard failed")
