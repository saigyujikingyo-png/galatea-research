"""Worker-local event staging and hooks on eager, one-request Gemma4 prefill."""
from contextlib import ExitStack, contextmanager
from pathlib import Path
from threading import Lock
from dataclasses import asdict
from time import monotonic_ns, time_ns
import os

import torch

from .payload import ALL, GLOBAL, PREFILL_LIMIT, decode_packet, encode_packet, require, sha

ATTENTION_SHA = "ae3b955ac0ca2b853c0007de5f297a43faa6a92f92e1666ea637d965ccc64bac"
PILOT_SHA = "908cc256c8d32277ba3b43f8b71df724db4e9b3ef5ef8d52889e4ec44bd14741"
INPUTS_SHA = "4e0953dbb20b434374692c223b8d74c1c53c9e12979afb382e90a198e6a4953d"


def check_module(module, digest):
    require(sha(Path(module.__file__).read_bytes()) == digest, "wrong frozen module " + module.__name__)


def attention():
    import native_attention
    check_module(native_attention, ATTENTION_SHA)
    return native_attention


def topology(inner):
    require(len(inner.layers) == 30, "requires 30 physical layers")
    for d, layer in enumerate(inner.layers, 1):
        h = layer.self_attn
        sliding = d not in GLOBAL
        heads, width = (8, 256) if sliding else (2, 512)
        require((h.is_sliding, h.is_kv_shared_layer, h.num_heads, h.num_kv_heads, h.head_dim, h.scaling)
                == (sliding, False, 16, heads, width, 1.), "Gemma geometry at layer " + str(d))


def byte_digest(tensor):
    return sha(memoryview(tensor.detach().contiguous().view(torch.uint8).cpu().numpy()).cast("B"))


def request_span(binding, ids):
    require(isinstance(ids, list) and binding.end < len(ids) <= PREFILL_LIMIT
            and all(type(i) is int and 0 <= i < 262144 for i in ids), "registered prefill IDs")
    require(258882 in ids[binding.start:binding.end] and not {255999,258880,258882}.intersection(ids[binding.end:]),
            "event and text-only suffix")


class NativeReceiver:
    """resolve(ref) supplies the currently authorized (Binding, packet SHA) or raises."""
    def __init__(self, device, resolve):
        self.device = torch.device(device)
        require(self.device.type == "cuda" and self.device.index is not None, "explicit CUDA device required")
        self.resolve = resolve

    def stage(self, ref, payload):
        binding, digest = self.resolve(ref)
        require(binding.ref == ref, "wrong registered event")
        costs = {}
        decoded = decode_packet(binding, payload, digest, costs)
        with torch.cuda.device(self.device):
            stream = torch.cuda.current_stream(self.device)
            begin = monotonic_ns()
            allocated_before = torch.cuda.memory_allocated(self.device)
            placed = [(d, f, t.to(self.device, non_blocking=True)) for d, f, t in decoded]
            positions = torch.arange(binding.start,binding.end,device=self.device,dtype=torch.int64)
            require(all(t.is_cuda and t.device==self.device for _,_,t in placed) and positions.device==self.device,
                    "mount did not reach target CUDA device")
            fence = stream.record_event()
            wait_start = monotonic_ns()
            fence.synchronize()
            complete = monotonic_ns()
            wall = time_ns()
            require(fence.query() and int(fence.cuda_event) != 0, "missing completed CUDA event")
            # Compare target memory to the independently decoded segment descriptors.
            verified = []
            for (depth,field,t), source in zip(placed,costs.pop("segments"),strict=True):
                actual = byte_digest(t)
                require(actual==source["sha256"],"target CUDA segment differs")
                verified.append(dict(layer=depth,field=field,bytes=source["nbytes"],sha256=actual))
            require(positions.cpu().tolist()==list(range(binding.start,binding.end)),"target coordinates")
            coords_bytes = positions.numel()*positions.element_size()
            costs.update(cuda_enqueue_ns=wait_start-begin, cuda_fence_wait_ns=complete-wait_start,
                         cuda_readback_hash_ns=monotonic_ns()-complete,
                         cuda_placed_bytes=costs["decoded_bytes"]+coords_bytes,
                         cuda_allocator_before_bytes=allocated_before, cuda_allocator_after_bytes=torch.cuda.memory_allocated(self.device),
                         cuda_readback_bytes=costs["decoded_bytes"]+coords_bytes)
            ready = dict(ref=asdict(ref),layout=binding.layout,payload_sha256=digest,payload_bytes=payload.nbytes,
                         worker_pid=os.getpid(),device=str(self.device),device_name=torch.cuda.get_device_name(self.device),
                         cuda_event=int(fence.cuda_event),cuda_stream=int(stream.cuda_stream),cuda_event_complete=True,
                         completed_monotonic_ns=complete,completed_utc_ns=wall,segments=verified,
                         start=binding.start,end=binding.end,verified_monotonic_ns=monotonic_ns(),costs=costs)
        require(self.resolve(ref) == (binding,digest),"registration changed during staging")
        mount = PreparedMount(binding,digest,self.resolve,placed,positions)
        mount.ready_receipt = ready
        return mount


class PreparedMount:
    def __init__(self, binding, digest, resolve, placed, positions):
        self.binding, self.digest, self.resolve = binding, digest, resolve
        self.state = "staged"
        self.lock = Lock()
        native = attention()
        segments = {(d, field):tensor for d, field, tensor in placed}
        self.donors = {}
        for d in binding.depths:
            if binding.layout == "raw5":
                self.donors[d] = (segments[d, "raw"], positions)
            else:
                self.donors[d] = native.EventKV(segments[d, "K"], segments[d, "V"], positions)

    def check_live(self):
        require(self.resolve(self.binding.ref) == (self.binding, self.digest), "event registration expired")
        require(self.state == "active", "mount unavailable")

    def activate(self):
        with self.lock:
            require(self.state == "staged" and self.resolve(self.binding.ref) == (self.binding, self.digest),
                    "expired or already activated mount")
            self.state = "active"

    def discard(self):
        with self.lock:
            self.state = "discarded"
            self.donors = {}

    def borrow(self):
        with self.lock:
            self.check_live()
            return self.donors


class Capture:
    """Use inside the same PilotWorker 'right' request that produced the event."""
    def __init__(self, probe, binding, ids, stack, *, current_request=None):
        self.binding, self.ids = binding, list(ids)
        request_span(binding, self.ids)
        inner = probe.model.language_model.model
        topology(inner)
        self.layers = {}
        self.costs = {"capture_copy_ns":0,"capture_copy_bytes":0}

        def check_capture():
            if current_request is not None:
                require(current_request(), "capture no longer belongs to the scheduled prefill")

        def capture(d):
            def read(mod, args, out):
                check_capture()
                require(d == len(self.layers) + 1 and len(args) == 3, "capture depth/order")
                _, k, v = args
                h, w = (2,512) if d in GLOBAL else (8,256)
                require(k.dtype == v.dtype == torch.bfloat16 and k.shape == v.shape == (len(ids),h*w), "native capture shape")
                span = slice(binding.start, binding.end)
                before = monotonic_ns()
                self.layers[d] = tuple(t[span].reshape(-1,h,w).detach().to("cpu",copy=True).contiguous() for t in (k,v))
                self.costs["capture_copy_ns"] += monotonic_ns()-before
                self.costs["capture_copy_bytes"] += sum(t.numel()*t.element_size() for t in self.layers[d])
            return read
        if binding.layout == "raw5":
            def before(mod,args,out):
                check_capture()
                self.raw_begin = monotonic_ns()
            def after(mod,args,out):
                # PilotWorker.kv already holds the original CPU projection. Count
                # these stored bytes, not transient allocations inside PyTorch.
                self.costs["capture_copy_ns"] += monotonic_ns()-self.raw_begin
                self.costs["capture_copy_bytes"] += len(ids)*1024*2
            for d in GLOBAL:
                qkv = inner.layers[d-1].self_attn.qkv_proj
                stack.callback(qkv.register_forward_hook(before,prepend=True).remove)
                stack.callback(qkv.register_forward_hook(after).remove)
        else:
            for d, layer in enumerate(inner.layers, 1):
                stack.callback(layer.self_attn.attn.register_forward_hook(capture(d)).remove)

    def finish(self, fields):
        b = self.binding
        if b.layout == "raw5":
            require([key for key in fields if key.startswith("raw_kv_")] == [f"raw_kv_{d}" for d in GLOBAL],
                    "pilot projection execution order")
            tensors = []
            for d in GLOBAL:
                raw = fields[f"raw_kv_{d}"]
                require(raw.shape == (len(self.ids),1024) and raw.dtype == torch.bfloat16, "pilot shared projection")
                tensors.append((d, "raw", raw[b.start:b.end]))
        else:
            require(tuple(self.layers) == ALL, "missing native capture")
            tensors = [(d, f, t) for d in ALL for f,t in zip(("K","V"),self.layers[d],strict=True)]
        return encode_packet(b,tensors,self.costs)


def checked_prefill_uid(runner, ids, nonce, args, kwargs, *, client_uid=None, capture=False):
    scheduled = list(runner.input_batch.req_ids)
    require(len(scheduled) == 1, "nonexclusive or repeated prefill")
    uid = scheduled[0]
    require(client_uid is None or uid == client_uid or uid.startswith(client_uid + "-"),
            "prefill scheduled for a different client")
    request = runner.requests[uid]
    sampling = request.sampling_params
    tags = sampling.extra_args or {}
    # Older capture calls have only gemma_pilot. Receivers carry both tags.
    require(sampling.max_tokens == 1 and tags.get("gemma_pilot") == nonce
            and tags.get("native_kv_nonce", nonce if capture else None) == nonce,
            "different single-token request")
    require(list(request.prompt_token_ids) == ids
            and list(map(int, runner.query_start_loc.np[:2])) == [0, len(ids)]
            and int(runner.input_batch.num_computed_tokens_cpu[0]) == 0,
            "different, partial or reused prefill")
    positions = (kwargs or {}).get("positions")
    if positions is None and args:
        positions = args[0]
    require(isinstance(positions, torch.Tensor) and positions.shape == (len(ids),)
            and torch.equal(positions, torch.arange(len(ids), device=positions.device)),
            "different physical prefill positions")
    return uid


class _PrefillDonors:
    """Expose donor tensors to the frozen attention operator only during this prefill."""
    def __init__(self, mount, current_request):
        self.mount = mount
        self.by_depth = mount.borrow()
        self.current_request = current_request
        self.stream_recorded = False

    def __iter__(self):
        # The operator checks the registered layer numbers while installing its hooks.
        return iter(self.by_depth)

    def record_consumer_stream(self, module, args):
        with self.mount.lock:
            self.mount.check_live()
            require(self.current_request(), "consumer stream has no admitted first attention")
            for value in self.by_depth.values():
                tensors = value if isinstance(value, tuple) else (value.key, value.value, value.positions)
                for tensor in tensors:
                    if tensor.is_cuda:
                        tensor.record_stream(torch.cuda.current_stream(tensor.device))
            self.stream_recorded = True

    def get(self, depth):
        with self.mount.lock:
            self.mount.check_live()
            require(self.stream_recorded and self.current_request(),
                    "donor read before the admitted first attention and consumer stream")
            return self.by_depth.get(depth)


@contextmanager
def mount_prefill(mount, inner, runner, ids, nonce, *, current_request=None):
    """Witness the signed replacement, the o_proj argument and its actual consumer."""
    b = mount.binding
    request_span(b, ids)
    require(isinstance(nonce,str) and nonce and nonce != b.donor_nonce, "separate receiver request required")
    topology(inner)
    native = attention()
    seen = {}
    pending = {}
    def observe(d,host,q,joint,ext,original,suffix):
        mount.check_live()
        require(d == b.depths[len(seen)] and not pending, "mount depth/order")
        require(joint.key.dtype == joint.value.dtype == ext.key.dtype == ext.value.dtype == q.dtype == torch.bfloat16,
                "actual K/V dtype")
        pending["suffix"] = byte_digest(suffix)
        pending["witness_start"] = monotonic_ns()
        seen[d] = dict(layer=d, start=b.start, end=b.end, window=1024 if host.is_sliding else None,
                       suffix_sha256=pending["suffix"])
    with ExitStack() as stack:
        first = inner.layers[0].self_attn
        if current_request is None:
            admitted_uid = None

            def verify_prefill(module, args, kwargs=None):
                nonlocal admitted_uid
                require(admitted_uid is None, "nonexclusive or repeated prefill")
                admitted_uid = checked_prefill_uid(runner, ids, nonce, args, kwargs)

            def current_request():
                return admitted_uid is not None and list(runner.input_batch.req_ids) == [admitted_uid]

            guard = first.register_forward_pre_hook(verify_prefill, prepend=True, with_kwargs=True)
            stack.callback(guard.remove)
        donors = _PrefillDonors(mount, current_request)
        stack.callback(first.register_forward_pre_hook(donors.record_consumer_stream).remove)
        ctx, complete = native.install_prefill(inner, runner, ids=ids, nonce=nonce, start=b.start, end=b.end,
            arm="C0" if b.layout=="raw5" else "L0", donors=donors, observe=observe)
        stack.enter_context(ctx)
        for d in b.depths:
            layer = inner.layers[d-1]
            host = layer.self_attn
            def replaced(module,args,out,depth=d):
                require(depth in seen and byte_digest(out[b.end:]) == pending["suffix"], "hook result differs from mounted suffix")
                pending["result"] = out
            def consumed(module,args,depth=d):
                mount.check_live()
                require(len(args)==1 and args[0] is pending.pop("result") and byte_digest(args[0][b.end:]) == pending.pop("suffix"),
                        "output projection bypassed hook result")
                seen[depth]["projection_input_sha256"] = seen[depth]["suffix_sha256"]
            def projected(module,args,out):
                pending["projection"] = out[0]
            def downstream(module,args,depth=d):
                require(len(args)==1 and args[0] is pending.pop("projection"), "decoder bypassed output projection")
                seen[depth]["post_attention_input_sha256"] = byte_digest(args[0][-1])
                seen[depth]["output_to_normalizer_ns"] = monotonic_ns()-pending.pop("witness_start")
            stack.callback(host.attn.register_forward_hook(replaced).remove)
            stack.callback(host.o_proj.register_forward_pre_hook(consumed).remove)
            stack.callback(host.o_proj.register_forward_hook(projected).remove)
            stack.callback(layer.post_attention_layernorm.register_forward_pre_hook(downstream).remove)
        yield seen
        mount.check_live()
        require(complete() and not pending and tuple(seen) == b.depths and
                all("post_attention_input_sha256" in x for x in seen.values()), "incomplete downstream observations")
