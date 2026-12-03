"""CPU-only harness for the pinned vLLM attention methods and Triton interpreter."""

import ast
from enum import IntEnum
import hashlib
import sys
from types import ModuleType, SimpleNamespace
from typing import Any

import torch
from torch import nn
import triton
import triton.language as tl

from check_recall import source_method

GEMMA = "e3922b9373db89b1aec00b06f4128448056f324e36c9ce7b81927bda04da3a33"
ATTENTION = "bde77677fd0e95ea09c6a580dfaf09b57741e8183e00cb106e2d1cc64d8e03f2"
BACKEND = "8c886ae19377949ad98ad8fb492239f25d7f3168b30153c0dc1c1a120f4c44b9"
UNIFIED = "a1d13e015969ce0b80a1024ba9e9703bfa50481cd9aa7d8f893f6cc955e657a1"
HELPERS = "d134f1919807183f54a3a57499703da44ab2127d033aff3c1509a3274f37a5f7"
RESHAPE = "6cac51475b8c656992a21b2d150acd3a16a95a7ab7d49aab151a3ef13c24b80d"


class Quant(IntEnum):
    NONE = 0
    FP8_PER_TENSOR = 1
    INT8_PER_TOKEN_HEAD = 2
    FP8_PER_TOKEN_HEAD = 3
    INT4_PER_TOKEN_HEAD = 4


def functions(path, pin, namespace, *, names=None, unwrap=False):
    raw = path.read_bytes()
    if hashlib.sha256(raw).hexdigest() != pin:
        raise ValueError(f"unexpected reference bytes in {path.name}")
    nodes = [node for node in ast.parse(raw).body if isinstance(node, ast.FunctionDef)
             and (names is None or node.name in names)]
    if names is not None and {node.name for node in nodes} != set(names):
        raise ValueError("missing reference function")
    if unwrap:
        for node in nodes:
            node.decorator_list = []
    module = ModuleType("cpu_pinned_" + path.stem)
    module.__file__ = str(path)
    sys.modules[module.__name__] = module
    module.__dict__.update(namespace)
    exec(compile(ast.Module(body=nodes, type_ignores=[]), str(path), "exec", dont_inherit=True), module.__dict__)
    return module


def cpu_flash(**kw):
    """Only the native prefill shape, with BF16, causal/window and bounded visual ranges."""
    q, k, v = kw["q"], kw["k"], kw["v"]
    n = int(kw["seqused_k"].item())
    assert q.device.type == "cpu" and q.dtype == torch.bfloat16 and kw["causal"]
    assert kw["kv_quant_mode"] == Quant.NONE and kw["softcap"] == 0 and kw["mm_prefix_clamp_sliding_window"]
    assert kw["window_size"] == (1023, 0) and list(kw["cu_seqlens_q"]) == [0, len(q)]
    p = torch.arange(n)
    s = p[n-len(q):, None]
    age = s - p
    allowed = (age >= 0) & (age < 1024)
    for left, right in kw["mm_prefix_range"][0].tolist():
        allowed |= (s >= left) & (s <= right) & (p >= left) & (p <= right) & (age < 1024)
    bias = torch.zeros(allowed.shape, dtype=torch.float32).masked_fill_(~allowed, -torch.inf)
    page = kw["block_table"][0][p // k.shape[1]].long()
    slot = p % k.shape[1]
    def heads(cache):
        return cache[page, slot].repeat_interleave(q.size(1) // k.size(2), 1).transpose(0, 1)[None]
    result, _ = torch.ops.aten._scaled_dot_product_flash_attention_for_cpu.default(
        q.transpose(0, 1)[None], heads(k), heads(v), 0.0, False, attn_mask=bias, scale=kw["softmax_scale"]
    )
    kw["out"].copy_(result[0].transpose(0, 1))


class PinnedAttention:
    def __init__(self, image, wheel, implementation):
        self.active = None
        self.calls = []
        # Use the published SM121 launch choices without opening a CUDA device.
        platform = SimpleNamespace(fp8_dtype=lambda: torch.float8_e4m3fn,
                                   is_device_capability_family=lambda cap: cap == 120,
                                   has_device_capability=lambda cap: cap <= 121,
                                   is_xpu=lambda: False, is_rocm=lambda: False)
        ctx = dict(torch=torch, triton=triton, tl=tl, KVQuantMode=Quant, current_platform=platform,
                   is_quantized_kv_cache=lambda name: name.startswith(("fp8", "nvfp4", "int")))
        op_path = image / "v1/attention/ops"
        helpers = functions(op_path / "triton_attention_helpers.py", HELPERS, ctx)
        kernel = functions(op_path / "triton_unified_attention.py", UNIFIED, {
            **ctx, **{k: v for k, v in vars(helpers).items() if not k.startswith("_")},
            "Any": Any, "float8_info": torch.finfo(torch.float8_e4m3fn), "is_batch_invariant": False,
        })
        self.interpreted = kernel.unified_attention
        reshape = functions(wheel / "v1/attention/ops/triton_reshape_and_cache_flash.py", RESHAPE, {
            **ctx, "torch": SimpleNamespace(Tensor=torch.Tensor, cuda=SimpleNamespace(get_device_capability=lambda device: (12, 1))),
            "_NATIVE_KV_CACHE_DTYPES": {"float32", "bfloat16"},
        }, names={"_is_supported_kv_cache_dtype", "reshape_and_cache_kernel_flash", "triton_reshape_and_cache_flash"})

        def store(*args):
            self.calls.append("write")
            reshape.triton_reshape_and_cache_flash(*args)

        def attend(**kwargs):
            self.calls.append("attention")
            (cpu_flash if implementation == "cpu_bf16" else self.interpreted)(**kwargs)

        methods = dict(**ctx, AttentionType=SimpleNamespace(ENCODER="encoder", ENCODER_ONLY="encoder_only"),
                       AttentionLayer=nn.Module, TritonAttentionMetadata=SimpleNamespace,
                       unified_attention=attend, triton_reshape_and_cache_flash=store)
        backend = image / "v1/attention/backends/triton_attn.py"
        impl = type("ImageTritonMethods", (), {
            name: source_method(backend, BACKEND, "TritonAttentionImpl", name, methods)
            for name in ("forward", "do_kv_cache_update")
        })()
        impl.__dict__.update(attn_type="decoder", head_size=256, _is_per_token_head_quant=False,
                             _kv_quant_mode=Quant.NONE, kv_cache_dtype="bfloat16" if implementation=="cpu_bf16" else "float32",
                             scale=1.0, sliding_window=(1023, 0), alibi_slopes=None, use_alibi_sqrt=False,
                             logits_soft_cap=0, sinks=None, chunk_lookback=-1, use_td=False)
        self.impl = impl
        path = image / "model_executor/layers/attention/attention.py"
        entries = functions(path, ATTENTION, {
            "torch": torch, "Any": Any, "LayerNameType": str, "_resolve_layer_name": lambda name: name,
            "get_forward_context": lambda: self.active,
        }, names={"get_attention_context", "unified_kv_cache_update", "unified_attention_with_output"}, unwrap=True)
        self.original = source_method(path, ATTENTION, "Attention", "forward", vars(entries))

    def layer(self, meta, slots, cache):
        core = self

        class CPUAttention(nn.Module):
            def forward(self, q, k, v):
                if core.active is not None:
                    raise ValueError("attention context is already occupied")
                core.active = SimpleNamespace(attn_metadata={self.layer_name: meta}, no_compile_layers={self.layer_name: self},
                                              slot_mapping={self.layer_name: slots})
                try:
                    self.args = (q, k, v)
                    return core.original(self, q, k, v)
                finally:
                    core.active = None

        layer = CPUAttention()
        layer.__dict__.update(query_quant=None, num_heads=16, num_kv_heads=8, head_size=256, head_size_v=256,
                              use_direct_call=True, attn_backend=SimpleNamespace(forward_includes_kv_cache_update=False),
                              kv_sharing_target_layer_name=None, layer_name="model.layers.0.self_attn.attn", impl=self.impl,
                              kv_cache=cache, mm_prefix_clamp_sliding_window=True)
        layer._q_scale = layer._k_scale = layer._v_scale = torch.ones(1)
        return layer
