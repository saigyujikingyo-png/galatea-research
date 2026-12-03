"""One registered geometry, synthetic projections, one native and one isolated shadow per trial."""

import argparse
import hashlib
import json
import math
import os
from pathlib import Path
from types import SimpleNamespace

import torch

from check_native_kernel_ops import ATTENTION, BACKEND, GEMMA, HELPERS, RESHAPE, UNIFIED, PinnedAttention
from check_recall import source_method
from check_ring_attention import native_rotaries
from check_ring_prefill import Host, Rotary
from native_kernel_refill import same_source_refill


def digest(tensor):
    return hashlib.sha256(tensor.contiguous().view(torch.uint8).numpy().tobytes()).hexdigest()


def delta_rows(a, b):
    changed = (a.contiguous().view(torch.uint8) != b.contiguous().view(torch.uint8)).reshape(len(a), -1).any(1)
    return torch.where(changed)[0].tolist()


def dense_anchor(q, k, v, result, image_range, selected):
    # Enumerate visible logical keys independently of either paged backend.
    errors = {}
    n = len(q)
    left, right = image_range
    for i in selected:
        visible = [j for j in range(n) if i-j < 1024 and (j <= i or left <= i <= right and left <= j <= right)]
        qs = q[i].reshape(16, 256).double()
        ks = k.reshape(n, 8, 256)[visible].repeat_interleave(2, 1).double()
        vs = v.reshape(n, 8, 256)[visible].repeat_interleave(2, 1).double()
        alpha = (ks * qs[None]).sum(-1).softmax(0)
        oracle = (alpha[..., None] * vs).sum(0).reshape(-1)
        errors[i] = (result[i].double() - oracle).abs().max().item()
    return errors


def fixture_meta(n, image_range):
    block_size = 16
    blocks = math.ceil(n / block_size)
    pages = torch.zeros((1, max(64, blocks+2)), dtype=torch.int32)
    pages[0, :blocks] = torch.arange(blocks, 0, -1)
    pos = torch.arange(n)
    slots = pages[0, pos // block_size].long() * block_size + pos % block_size
    meta = SimpleNamespace(num_actual_tokens=n, query_start_loc=torch.tensor([0, n], dtype=torch.int32),
                           seq_lens=torch.tensor([n], dtype=torch.int32), max_query_len=n, max_seq_len=n,
                           block_table=pages, mm_prefix_range_tensor=torch.tensor([[image_range]], dtype=torch.int32),
                           causal=True, rswa_prefix_lens=None, rswa_window=None, seq_threshold_3D=None,
                           num_par_softmax_segments=None, softmax_segm_output=None, softmax_segm_max=None,
                           softmax_segm_expsum=None)
    return meta, slots, (blocks+2, 8, block_size, 512)


def inspect_pages(layer, slots):
    q, k, v = layer.args
    cache = layer.kv_cache.transpose(1, 2)
    block, offset = slots // cache.shape[1], slots % cache.shape[1]
    actual_k, actual_v = cache[block, offset].split(256, dim=-1)
    assert not delta_rows(actual_k, k.reshape(len(q), 8, 256))
    assert not delta_rows(actual_v, v.reshape(len(q), 8, 256))
    spare = torch.ones(cache.shape[:2], dtype=torch.bool)
    spare[block, offset] = False
    assert torch.all(cache[spare] == -7)


def compare(args, row, core, rotary, forward, mode, image_range):
    n, start, end = len(row["ids"]), row["start"], row["end"]
    meta, slots, shape = fixture_meta(n, image_range)
    dtype = torch.bfloat16 if args.kernel == "cpu_bf16" else torch.float32
    live, shadow = (core.layer(meta, slots, torch.full(shape, -7, dtype=dtype)) for _ in range(2))
    assert live.kv_cache.data_ptr() != shadow.kv_cache.data_ptr()
    layer = Host(1, rotary, forward, n)
    layer.qkv_proj.qkv = layer.qkv_proj.qkv.to(dtype)
    layer.attn = live
    hidden = torch.zeros(n, 2816, dtype=dtype)
    stamp = []

    def edit(k, v):
        if mode == "key":
            k[-1].neg_()
        elif mode == "value":
            v[-1].add_(8)
        elif mode == "image_value":
            v[image_range[1]-start].add_(8)

    def shadow_step(q, k, v):
        assert live.args[0] is q
        assert all(a.stride() == b.stride() and a.untyped_storage().data_ptr() != b.untyped_storage().data_ptr()
                   for a, b in zip(live.args[1:], (k, v), strict=True))
        stamp.extend(digest(t) for t in live.args)
        return shadow(q, k, v)

    core.calls.clear()
    native, alt = same_source_refill(layer, torch.arange(n), hidden, start=start, end=end,
                                     shadow_forward=shadow_step, edit_event=edit if mode != "self" else None)
    assert core.calls == ["write", "attention", "write", "attention"]
    assert not delta_rows(layer.o_proj.seen, alt) and torch.isfinite(native).all() and torch.isfinite(alt).all()
    assert stamp == [digest(t) for t in live.args]
    assert not any(m._forward_pre_hooks or m._forward_hooks for m in layer.modules())
    for arm in (live, shadow):
        inspect_pages(arm, slots)
    differences = [delta_rows(a, b) for a, b in zip(live.args, shadow.args, strict=True)]
    changes = delta_rows(native, alt)
    target = image_range[1] if mode == "image_value" else end-1
    expected = [[], [target] if mode == "key" else [], [target] if mode in ("value", "image_value") else []]
    assert differences == expected
    if mode == "self":
        assert not changes and torch.equal(live.kv_cache, shadow.kv_cache)
    else:
        first = image_range[0] if mode == "image_value" else target
        assert changes[0] == first and any(i >= end for i in changes)
    picks = sorted({0, start-1, start, *image_range, image_range[1]+1, end-1, end, n-1})
    limit = 0.02 if dtype == torch.bfloat16 else 0.00005
    anchors = {key: dense_anchor(*arm.args, output, image_range, picks)
               for key, arm, output in (("native", live, native), ("shadow", shadow, alt))}
    assert max(max(err.values()) for err in anchors.values()) <= limit, anchors
    return dict(mode=mode, qkv_changed_positions=differences, output_changed_positions=changes,
                whole_native_sha256=digest(native), whole_shadow_sha256=digest(alt), o_input_sha256=digest(layer.o_proj.seen),
                synthetic_qkv_sha256=stamp, paged_cache_sha256=[digest(t.kv_cache) for t in (live,shadow)],
                independent_cache=True, unused_pages_intact=True, calls=list(core.calls), dense_fp64_max_abs=anchors,
                dense_limit=limit, input_shape=list(live.args[0].shape), qkv_strides=[list(t.stride()) for t in live.args])


def main():
    ap = argparse.ArgumentParser()
    for name in ("image", "wheel", "rotary-sources", "book", "out"):
        ap.add_argument("--"+name, type=Path, required=True)
    ap.add_argument("--kernel", choices=("cpu_bf16", "triton_fp32"), required=True)
    args = ap.parse_args()
    assert os.environ.get("CUDA_VISIBLE_DEVICES") == "" and os.environ.get("TRITON_INTERPRET") == "1"
    raw = args.book.read_bytes()
    book_sha = hashlib.sha256(raw).hexdigest()
    assert book_sha == "d8fd3ce7002381de496333ddb8f39bf78258f52aa7e009ca54a227836278a995"
    row, = (r for r in json.loads(raw)["questions"] if r["id"] == "dfa1ca16f19e2a366e180c3d-original-first-reversed")
    ids = torch.tensor(row["ids"])
    assert (len(ids), row["start"], row["end"]) == (443, 4, 389)
    embedded = torch.where(ids==258880)[0].tolist()
    assert embedded == list(range(5, 261))
    image_range = (embedded[0], embedded[-1])
    core = PinnedAttention(args.image, args.wheel, args.kernel)
    specs, rotate = native_rotaries(args.image / "model_executor/layers/rotary_embedding/base.py", args.rotary_sources)
    rotary = Rotary(specs[False], rotate)
    forward = source_method(args.image / "model_executor/models/gemma4.py", GEMMA, "Gemma4Attention", "forward")
    modes = ("self","key","value","image_value") if args.kernel=="cpu_bf16" else ("self","value")
    with torch.inference_mode():
        cases = [compare(args,row,core,rotary,forward,mode,image_range) for mode in modes]
    out = dict(kernel=args.kernel, triton_interpret=True, torch=torch.__version__, input_book_sha256=book_sha,
               geometry_row=row["id"], token_ids_sha256=digest(ids), event_half_open=[row["start"],row["end"]],
               image_inclusive=image_range, tokens=len(ids), q_heads=16, kv_heads=8, head_dim=256, window=1024,
               source_sha256=dict(gemma=GEMMA, attention=ATTENTION, triton_backend=BACKEND, kernel=UNIFIED,
                                  helpers=HELPERS, cache_writer_from_matching_wheel=RESHAPE),
               data="Synthetic projected Q/K/V and identity norms; original RoPE and source forward. No checkpoint or vocabulary rows.",
               dispatch="Isolated direct Python context. Interpreted original cache-write kernel in both lanes.",
               arithmetic=("aten::_scaled_dot_product_flash_attention_for_cpu" if args.kernel=="cpu_bf16"
                           else "Original vLLM Triton kernel_unified_attention in the CPU interpreter, FP32 scalar/tile math"),
               cases=cases)
    data=(json.dumps(out,ensure_ascii=False,sort_keys=True,indent=2)+"\n").encode()
    if args.out.exists():
        assert args.out.read_bytes() == data
    else:
        with args.out.open("xb") as f:
            f.write(data)
    for c in cases:
        print(c["mode"],len(c["output_changed_positions"]),max(c["dense_fp64_max_abs"]["shadow"].values()),flush=True)
    print(hashlib.sha256(data).hexdigest(),args.out)


if __name__ == "__main__":
    main()
