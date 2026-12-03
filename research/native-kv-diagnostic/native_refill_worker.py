"""Spark-only paired first-layer refill inside one real Gemma4 prefill.

The six ordinary requests and the O-marker keep their original observations.
Only the seventh request uses a second, private BF16 paged cache on its
current CUDA stream. Both calls use the loaded Attention.forward and backend.
"""

from contextlib import ExitStack
from functools import wraps
from hashlib import sha256
from importlib import import_module
import inspect
import os
from pathlib import Path
from unittest.mock import patch

import torch

from expert_repair import RepairWorker, engine_options as expert_options, worker_process
from native_kernel_refill import _refill
from trace_first_block import position_hashes


BACKEND_PINS = {
    "vllm.model_executor.layers.attention.attention": "bde77677fd0e95ea09c6a580dfaf09b57741e8183e00cb106e2d1cc64d8e03f2",
    "vllm.v1.attention.backends.triton_attn": "8c886ae19377949ad98ad8fb492239f25d7f3168b30153c0dc1c1a120f4c44b9",
    "vllm.v1.attention.ops.triton_unified_attention": "a1d13e015969ce0b80a1024ba9e9703bfa50481cd9aa7d8f893f6cc955e657a1",
}
RESERVE_BYTES = 12288 * 2**20


def engine_options(options, *, arm="repair"):
    if arm != "repair":
        raise ValueError("the native refill uses the witnessed repair expert backend")
    original = dict(options)
    if original.get("worker_extension_cls") == "native_refill_worker.NativeRefillWorker":
        original["worker_extension_cls"] = "trace_worker.TraceWorker"
    selected = expert_options(original, arm="repair")
    return {**selected, "worker_extension_cls": "native_refill_worker.NativeRefillWorker"}


def tensor_sha(t):
    data = t.detach().contiguous().reshape(-1).view(torch.uint8).cpu().numpy()
    return sha256(data.tobytes()).hexdigest()


def check_loaded():
    if os.getenv("TRITON_INTERPRET", "0") != "0" or not torch.cuda.is_available():
        raise ValueError("the refill requires a real CUDA device and compiled Triton kernels")
    pins = {}
    for name, expected in BACKEND_PINS.items():
        actual = sha256(Path(import_module(name).__file__).read_bytes()).hexdigest()
        if actual != expected:
            raise ValueError("different installed attention source " + name)
        pins[name] = actual
    # Record the actual installed writer. Its offline reference was a matching wheel.
    writer = import_module("vllm.v1.attention.ops.triton_reshape_and_cache_flash")
    pins[writer.__name__] = sha256(Path(writer.__file__).read_bytes()).hexdigest()
    return pins


def _install_bound_observers(stack, impl, calls, expected_layer):
    for name in ("do_kv_cache_update", "forward"):
        original = getattr(impl, name)
        signature = inspect.signature(original)

        def wrapper(fn, sig, label):
            @wraps(fn)
            def observed(*args, **kwargs):
                b = sig.bind(*args, **kwargs).arguments
                if b["layer"] is not expected_layer:
                    raise ValueError("the backend received a different attention module")
                cache = b["kv_cache"]
                # Device addresses remain process-local. Only equality comparisons are exported.
                calls.append((label, cache, b.get("attn_metadata"), b.get("slot_mapping"),
                              torch.cuda.current_stream(cache.device).cuda_stream))
                return fn(*args, **kwargs)
            return observed

        stack.enter_context(patch.object(impl, name, wrapper(original, signature, name)))


def _same_refs(calls, live, shadow, meta, slots):
    if [entry[0] for entry in calls] != ["do_kv_cache_update", "forward"] * 2:
        raise ValueError("the two native cache writes and reads did not execute")
    for offset, cache in ((0, live), (2, shadow)):
        write, read = calls[offset:offset+2]
        if write[1] is not cache or read[1] is not cache or write[3] is not slots or read[2] is not meta:
            raise ValueError("cache, slots or attention metadata differed at dispatch")
    if len({entry[4] for entry in calls}) != 1:
        raise ValueError("the two attention calls used different CUDA streams")


def _shadow_shape(live, meta, slots, n):
    if (live.dtype != torch.bfloat16 or live.ndim != 4 or live.shape[1] != 8 or live.shape[3] != 512
            or not live.is_cuda or slots.shape != (n,) or slots.device != live.device):
        raise ValueError("expected the actual BF16 paged cache and one complete slot map")
    if (meta.num_actual_tokens != n or meta.max_query_len != n or meta.max_seq_len != n
            or meta.query_start_loc.tolist() != [0, n] or meta.seq_lens.tolist() != [n]):
        raise ValueError("the refill requires one unpadded full prefill")
    block_size = live.size(2)
    count = (n + block_size - 1) // block_size
    pages = meta.block_table[0, :count].long()
    if pages.numel() != count or len(set(pages.tolist())) != count:
        raise ValueError("incomplete or aliased live page table")
    physical_tokens = torch.arange(n, device=live.device)
    page_for = pages[physical_tokens // block_size]
    offsets = physical_tokens % block_size
    if (not torch.equal(slots, page_for * block_size + offsets) or int(pages.min()) < 0
            or int(pages.max()) >= live.size(0)):
        raise ValueError("slot mapping does not match the real sequence and page table")
    shape = (int(pages.max()) + 1, *live.shape[1:])
    strides = live.stride()
    storage_bytes = live.element_size() * (1 + sum((s - 1) * st for s, st in zip(shape, strides)))
    # Reserve room for same-position refills, the two outputs and diagnostic comparisons.
    scratch_bound = n * (16 * 256) * 32
    free, _ = torch.cuda.mem_get_info(live.device)
    if free < RESERVE_BYTES + storage_bytes + scratch_bound:
        raise RuntimeError("the private cache and comparisons would encroach on the signed CUDA reserve")
    return shape, storage_bytes, page_for, offsets


def observe_owned_rotary(stack, owner, observe):
    # get_rope reuses the very same module in other Gemma layers.
    # Only install the rotary observer while its owning first attention is executing.
    inside = ExitStack()
    stack.callback(inside.close)

    def enter(module, args):
        handle = owner.rotary_emb.register_forward_pre_hook(observe)
        inside.callback(handle.remove)

    def leave(module, args, result):
        inside.close()

    stack.callback(owner.register_forward_pre_hook(enter).remove)
    stack.callback(owner.register_forward_hook(leave, always_call=True).remove)


def install_refill(worker, active, pins):
    from vllm.model_executor.layers.attention.attention import Attention, get_attention_context
    from vllm.v1.attention.backends.triton_attn import TritonAttentionImpl

    probe = worker._pilot_capture
    gemma_att = probe.model.language_model.model.layers[0].self_attn
    att = gemma_att.attn
    if (type(att) is not Attention or type(att.impl) is not TritonAttentionImpl
            or att.attn_backend.get_name() != "TRITON_ATTN" or att.impl.sliding_window != (1023, 0)
            or att.query_quant is not None or att.kv_sharing_target_layer_name is not None):
        raise ValueError("expected the original ordinary Gemma4 layer-1 BF16 Triton attention")
    trace = active["trace"]
    row = active["row"]
    n, start, end = len(row["ids"]), row["start"], row["end"]
    stack = active["stack"]
    calls = []
    witness = {}
    _install_bound_observers(stack, att.impl, calls, att)

    def before_rotary(module, args):
        runner = worker.model_runner
        batch = list(runner.input_batch.req_ids)
        if len(batch) != 1:
            raise ValueError("expected exactly one scheduled request")
        uid = batch[0]
        req = runner.requests[uid]
        pos = args[0]
        if (witness or not (uid == active["uid"] or uid.startswith(active["uid"] + "-"))
                or req.sampling_params.max_tokens != 1
                or (req.sampling_params.extra_args or {}).get("gemma_pilot") != active["nonce"]
                or list(req.prompt_token_ids) != row["ids"] or int(runner.input_batch.num_computed_tokens_cpu[0]) != 0
                or not pos.is_cuda or pos.ndim != 1 or not torch.equal(pos, torch.arange(n, device=pos.device))):
            raise ValueError("the physical rotary input does not match the armed prefill")
        witness.update(worker_uid=uid, positions_sha256=tensor_sha(pos), position_first=0, position_last=n-1)

    observe_owned_rotary(stack, gemma_att, before_rotary)

    def paired(module, q, k, v, native):
        if (module is not att or "worker_uid" not in witness or "calls" in witness
                or not q.is_cuda or not all(t.dtype == torch.bfloat16 and t.device == q.device for t in (q,k,v,native))
                or q.shape != (n,4096) or k.shape != (n,2048) or v.shape != k.shape or native.shape != q.shape):
            raise ValueError("wrong post-RoPE inputs for the native pair")
        meta, observed_layer, live, slots = get_attention_context(att.layer_name)
        if observed_layer is not att or len(calls) != 2 or slots is None or meta is None:
            raise ValueError("the ordinary branch has no independently observed native cache and attention")
        shape, alloc_bytes, page, offsets = _shadow_shape(live, meta, slots, n)
        shadow = torch.empty_strided(shape, live.stride(), dtype=live.dtype, device=live.device)
        if live.untyped_storage().data_ptr() == shadow.untyped_storage().data_ptr():
            raise ValueError("private and live cache share storage")
        k2 = _refill(k, start, end, k[start:end].detach().clone())
        v2 = _refill(v, start, end, v[start:end].detach().clone())
        if (k2.stride() != k.stride() or v2.stride() != v.stride()
                or not torch.equal(k.view(torch.int16), k2.view(torch.int16))
                or not torch.equal(v.view(torch.int16), v2.view(torch.int16))):
            raise ValueError("refill changed original BF16 values or row layout")
        # Calling .forward directly bypasses only the outer observer on this module.
        # Both executions still take Attention.forward's normal custom-op selection.
        try:
            att.kv_cache = shadow
            alternate = att.forward(q,k2,v2)
        finally:
            att.kv_cache = live
        if (get_attention_context(att.layer_name)[2] is not live or alternate.stride() != native.stride()
                or alternate.untyped_storage().data_ptr() == native.untyped_storage().data_ptr()):
            raise ValueError("the original cache was not restored or the output layout is wrong")
        _same_refs(calls, live, shadow, meta, slots)
        # Only the active public request's rows are gathered from either cache.
        live_rows = live[page, :, offsets, :]
        other_rows = shadow[page, :, offsets, :]
        cache_diff = live_rows.view(torch.int16) != other_rows.view(torch.int16)
        out_diff = native.contiguous().view(torch.int16) != alternate.contiguous().view(torch.int16)
        numeric = alternate.float() - native.float()
        if not torch.isfinite(numeric).all():
            raise ValueError("nonfinite ordinary or private attention output")
        delivered = torch.cat((native[:end],alternate[end:]))
        witness.update(
            method="native-triton-bf16-same-position-v1", client_uid=active["uid"], nonce=active["nonce"],
            worker_process=worker_process(), source_sha256=pins, device=torch.cuda.get_device_name(q.device),
            capability=list(torch.cuda.get_device_capability(q.device)), dtype=str(q.dtype),
            calls=[x[0] for x in calls], same_stream=True, independent_cache=True, original_cache_restored=True,
            same_slot_map=True, same_attention_metadata=True, dispatch="direct" if att.use_direct_call else "registered_custom_ops",
            slot_sha256=tensor_sha(slots), active_pages=meta.block_table[0,:(n+live.size(2)-1)//live.size(2)].tolist(),
            live_cache_shape=list(live.shape), private_cache_shape=list(shadow.shape), cache_stride=list(live.stride()),
            image_ranges=None if meta.mm_prefix_range_tensor is None else meta.mm_prefix_range_tensor.tolist(),
            sliding_window=list(att.impl.sliding_window), image_clamps_window=att.mm_prefix_clamp_sliding_window,
            event_span=[start,end], local_suffix=[end,n], shadow_storage_bytes=alloc_bytes,
            qkv_strides=[list(x.stride()) for x in (q,k,v)], qkv_sha256=[tensor_sha(t) for t in (q,k,v)],
            cache_selected_sha256=[tensor_sha(live_rows),tensor_sha(other_rows)], cache_elements=cache_diff.numel(),
            cache_unequal=int(cache_diff.sum()), o_elements=out_diff.numel(), o_unequal=int(out_diff.sum()),
            o_unequal_rows=torch.where(out_diff.any(dim=1))[0].tolist(),
            o_rms=float(numeric.double().square().mean().sqrt()), o_abs_max=float(numeric.abs().max()),
            native_o=position_hashes(native,n), refilled_o=position_hashes(alternate,n), handed_to_o=position_hashes(delivered,n))
        calls.clear()
        return delivered

    trace.native_refill = paired
    stack.callback(delattr, trace, "native_refill")
    finish = trace.finish

    def finish_with_pair():
        result = finish()
        stages = result["stages"]
        if (witness.get("native_o") != stages["native_attention"] or witness.get("handed_to_o") != stages["o_input"]
                or stages["hook_return"] != stages["o_input"]):
            raise ValueError("the real O projection did not consume the measured pair")
        result["native_refill"] = witness
        return result

    trace.finish = finish_with_pair
    stack.callback(setattr, trace, "finish", finish)


class NativeRefillWorker(RepairWorker):
    def native_trace(self, action, data):
        if action == "attach":
            self._refill_sources = check_loaded()
        result = RepairWorker.native_trace(self, action, data)
        if action == "attach":
            return {**result, "refill_method":"native-triton-bf16-same-position-v1",
                    "attention_source_sha256":self._refill_sources}
        if action == "arm" and self._first_block_trace["active"]["row"]["arm"] == "trace_self":
            state = self._first_block_trace
            try:
                install_refill(self, state["active"], self._refill_sources)
            except BaseException:
                state["active"]["stack"].close()
                self._pilot_capture.active = None
                state["active"] = None
                raise
        if action == "detach":
            self.__dict__.pop("_refill_sources", None)
        return result
