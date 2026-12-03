"""QLoRA on the official ModelOpt NVFP4 checkpoint of NVIDIA-Nemotron-3.5-Super-VL-120B-A12B.

Transformers 5.8 has no ModelOpt quantizer, so the model is built on the meta device, every
quantized linear is swapped for a frozen module that keeps the checkpoint's packed tensors on the
GPU, and the safetensors shards are copied in directly:

* NVFP4 (routed + shared experts): ``weight`` uint8 [N, K/2] (two E2M1 codes per byte, low nibble
  first), ``weight_scale`` FP8-E4M3 [N, K/16], ``weight_scale_2`` FP32 scalar;
  W = e2m1 * weight_scale * weight_scale_2.
* FP8 (Mamba in/out_proj, attention q/k/v/o, lm_head): ``weight`` FP8-E4M3 [N, K] and an FP32
  ``weight_scale``; W = weight * weight_scale.

Weights are dequantized to BF16 right before each GEMM (and again in backward); activations stay
BF16 (the static ``input_scale`` values are only used by inference engines). Only LoRA adapters
train. Mamba-2 layers use the Triton SSD kernels from mamba_ssm.
"""
import json
import math
import os
import re
import sys
import time
import types
from concurrent.futures import ThreadPoolExecutor

import torch
import torch.nn as nn
import torch.nn.functional as F
import triton
import triton.language as tl
from safetensors.torch import load as load_safetensors
from safetensors.torch import save_file

# mamba_ssm is installed without its CUDA extensions (MAMBA_SKIP_CUDA_BUILD=TRUE); only the Triton
# SSD kernels are used, so stub the extension modules that its package __init__ imports eagerly.
for _ext in ("selective_scan_cuda", "causal_conv1d_cuda"):
    sys.modules.setdefault(_ext, types.ModuleType(_ext))
from mamba_ssm.ops.triton.ssd_combined import mamba_chunk_scan_combined  # noqa: E402

DEFAULT_LORA_TARGETS = (
    "in_proj", "out_proj",                      # Mamba-2 mixers (FP8)
    "q_proj", "k_proj", "v_proj", "o_proj",     # attention (FP8)
    "up_proj", "down_proj",                     # shared experts (NVFP4)
    "fc1_latent_proj", "fc2_latent_proj",       # LatentMoE projections (BF16)
)
_EXPERT_RE = re.compile(
    r"^language_model\.backbone\.layers\.(\d+)\.mixer\.experts\.(\d+)\.(up|down)_proj\."
    r"(weight|weight_scale|weight_scale_2|input_scale)$"
)
_EXPERT_BUFFER = {"weight": "weight", "weight_scale": "scale", "weight_scale_2": "scale_2"}
_E2M1 = (0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0)


# ----------------------------------------------------------------------------- dequant kernels
@triton.jit
def _e2m1(code):
    # code bits: sign | exp(2) | mantissa(1)
    m = (code & 1).to(tl.float32)
    e = ((code >> 1) & 3).to(tl.float32)
    mag = tl.where((code & 6) == 0, m * 0.5, (1.0 + 0.5 * m) * tl.exp2(e - 1.0))
    return tl.where((code & 8) != 0, -mag, mag)


@triton.jit
def _nvfp4_dequant_kernel(packed_ptr, scale_ptr, gscale_ptr, out_ptr, n_bytes, half_k, rows_per_group,
                          BLOCK: tl.constexpr):
    offs = tl.program_id(0).to(tl.int64) * BLOCK + tl.arange(0, BLOCK)
    mask = offs < n_bytes
    byte = tl.load(packed_ptr + offs, mask=mask, other=0).to(tl.int32)
    row = offs // half_k
    scale = tl.load(scale_ptr + row * (half_k // 8) + (offs % half_k) // 8, mask=mask, other=0.0)
    scale = scale.to(tl.float32) * tl.load(gscale_ptr + row // rows_per_group, mask=mask, other=0.0)
    tl.store(out_ptr + 2 * offs, (_e2m1(byte & 15) * scale).to(out_ptr.dtype.element_ty), mask=mask)
    tl.store(out_ptr + 2 * offs + 1, (_e2m1(byte >> 4) * scale).to(out_ptr.dtype.element_ty), mask=mask)


@triton.jit
def _fp8_dequant_kernel(w_ptr, scale_ptr, out_ptr, n, k_dim, per_row, BLOCK: tl.constexpr):
    offs = tl.program_id(0).to(tl.int64) * BLOCK + tl.arange(0, BLOCK)
    mask = offs < n
    w = tl.load(w_ptr + offs, mask=mask, other=0.0).to(tl.float32)
    s = tl.load(scale_ptr + (offs // k_dim) * per_row, mask=mask, other=0.0)
    tl.store(out_ptr + offs, (w * s).to(out_ptr.dtype.element_ty), mask=mask)


def dequant_nvfp4(packed, scale, gscale, dtype=torch.bfloat16):
    """[..., N, K/2] uint8 + [..., N, K/16] FP8 block scales + global scale(s) -> [..., N, K]."""
    assert packed.is_contiguous() and scale.is_contiguous()
    half_k = packed.shape[-1]
    gscale = gscale.reshape(-1).float().contiguous()
    rows = packed.numel() // half_k
    out = torch.empty(*packed.shape[:-1], 2 * half_k, dtype=dtype, device=packed.device)
    grid = (triton.cdiv(packed.numel(), 2048),)
    _nvfp4_dequant_kernel[grid](packed, scale, gscale, out, packed.numel(), half_k,
                                rows // gscale.numel(), BLOCK=2048)
    return out


def dequant_fp8(weight, scale, dtype=torch.bfloat16):
    """FP8-E4M3 [N, K] with a per-tensor or per-row FP32 scale -> [N, K]."""
    scale = scale.reshape(-1).float().contiguous()
    per_row = int(scale.numel() > 1)
    assert not per_row or scale.numel() == weight.shape[0]
    out = torch.empty(weight.shape, dtype=dtype, device=weight.device)
    grid = (triton.cdiv(weight.numel(), 2048),)
    _fp8_dequant_kernel[grid](weight, scale, out, weight.numel(), weight.shape[-1], per_row, BLOCK=2048)
    return out


def dequant_nvfp4_ref(packed, scale, gscale, dtype=torch.bfloat16):
    lut = torch.tensor(_E2M1, dtype=torch.float32, device=packed.device)
    w = torch.stack([lut[(packed & 15).long()], lut[(packed >> 4).long()]], dim=-1).flatten(-2)
    s = scale.float().repeat_interleave(16, dim=-1)
    g = gscale.float().reshape(*gscale.shape, *([1] * (w.dim() - gscale.dim())))
    return (w * s * g).to(dtype)


def dequant_fp8_ref(weight, scale, dtype=torch.bfloat16):
    s = scale.float().reshape(-1, 1) if scale.numel() > 1 else scale.float()
    return (weight.float() * s).to(dtype)


# ----------------------------------------------------------------------------- frozen modules
class _FrozenQuantMatmul(torch.autograd.Function):
    """y = x @ W^T with W dequantized on the fly; backward re-dequantizes instead of saving W."""

    @staticmethod
    def forward(ctx, x, mod):
        ctx.mod = mod
        return F.linear(x, mod.dequant(x.dtype))

    @staticmethod
    def backward(ctx, grad_out):
        return grad_out.matmul(ctx.mod.dequant(grad_out.dtype)), None


class _LoRAMixin:
    def _init_lora(self, r, alpha, dropout, device):
        self.lora_r = r
        if not r:
            return
        self.lora_A = nn.Parameter(torch.empty(r, self.in_features, device=device, dtype=torch.float32))
        self.lora_B = nn.Parameter(torch.zeros(self.out_features, r, device=device, dtype=torch.float32))
        nn.init.kaiming_uniform_(self.lora_A, a=math.sqrt(5))
        self.lora_scaling = alpha / r
        self.lora_dropout = nn.Dropout(dropout) if dropout else nn.Identity()

    def _lora(self, x, y):
        if not self.lora_r:
            return y
        h = F.linear(self.lora_dropout(x), self.lora_A.to(x.dtype))
        return y + F.linear(h, self.lora_B.to(x.dtype)) * self.lora_scaling


class QuantLinear(_LoRAMixin, nn.Module):
    """Frozen ModelOpt FP8 / NVFP4 linear (no bias) with an optional LoRA adapter."""

    def __init__(self, in_features, out_features, algo, device, lora_r=0, lora_alpha=32, lora_dropout=0.0):
        super().__init__()
        self.in_features, self.out_features, self.algo = in_features, out_features, algo
        if algo == "FP8":
            self.register_buffer("weight", torch.empty(out_features, in_features, dtype=torch.float8_e4m3fn, device=device))
            self.register_buffer("weight_scale", torch.ones((), dtype=torch.float32, device=device))
        elif algo == "NVFP4":
            assert in_features % 16 == 0, in_features
            self.register_buffer("weight", torch.empty(out_features, in_features // 2, dtype=torch.uint8, device=device))
            self.register_buffer("weight_scale", torch.empty(out_features, in_features // 16, dtype=torch.float8_e4m3fn, device=device))
            self.register_buffer("weight_scale_2", torch.ones((), dtype=torch.float32, device=device))
        else:
            raise ValueError(f"unsupported quant_algo {algo}")
        self._init_lora(lora_r, lora_alpha, lora_dropout, device)

    def dequant(self, dtype=torch.bfloat16):
        if self.algo == "FP8":
            return dequant_fp8(self.weight, self.weight_scale, dtype)
        return dequant_nvfp4(self.weight, self.weight_scale, self.weight_scale_2, dtype)

    def forward(self, x):
        return self._lora(x, _FrozenQuantMatmul.apply(x, self))

    def extra_repr(self):
        return f"{self.in_features}->{self.out_features}, {self.algo}, lora_r={self.lora_r}"


class LoRABF16Linear(_LoRAMixin, nn.Linear):
    """Frozen BF16 linear (the checkpoint's unquantized layers) with a LoRA adapter."""

    def __init__(self, in_features, out_features, bias, device, lora_r, lora_alpha=32, lora_dropout=0.0):
        nn.Linear.__init__(self, in_features, out_features, bias=bias, device=device, dtype=torch.bfloat16)
        self.weight.requires_grad_(False)
        self._init_lora(lora_r, lora_alpha, lora_dropout, device)

    def forward(self, x):
        return self._lora(x, F.linear(x, self.weight, self.bias))


class NVFP4Experts(nn.Module):
    """Routed experts (up -> relu2 -> down, no gate) kept as stacked NVFP4 tensors.

    Every expert hit by the batch is dequantized to BF16 for the duration of the layer and the
    token groups run through ``torch._grouped_mm``. Tiny batches (decode) only dequantize the
    experts they use.
    """

    def __init__(self, num_experts, in_dim, inter_dim, act_fn, device):
        super().__init__()
        self.num_experts, self.in_dim, self.inter_dim, self.act_fn = num_experts, in_dim, inter_dim, act_fn
        e = num_experts
        self.register_buffer("up_weight", torch.empty(e, inter_dim, in_dim // 2, dtype=torch.uint8, device=device))
        self.register_buffer("up_scale", torch.empty(e, inter_dim, in_dim // 16, dtype=torch.float8_e4m3fn, device=device))
        self.register_buffer("up_scale_2", torch.ones(e, dtype=torch.float32, device=device))
        self.register_buffer("down_weight", torch.empty(e, in_dim, inter_dim // 2, dtype=torch.uint8, device=device))
        self.register_buffer("down_scale", torch.empty(e, in_dim, inter_dim // 16, dtype=torch.float8_e4m3fn, device=device))
        self.register_buffer("down_scale_2", torch.ones(e, dtype=torch.float32, device=device))

    def _dequant(self, which, hit, dtype):
        w, s, g = (getattr(self, f"{which}_weight"), getattr(self, f"{which}_scale"), getattr(self, f"{which}_scale_2"))
        if hit is not None:
            w, s, g = w.index_select(0, hit), s.index_select(0, hit), g.index_select(0, hit)
        return dequant_nvfp4(w, s, g, dtype)

    def forward(self, hidden_states, top_k_index, top_k_weights):
        n_tok, k = top_k_index.shape
        flat = top_k_index.reshape(-1)
        counts = torch.bincount(flat, minlength=self.num_experts)
        hit = None
        if n_tok * k < self.num_experts // 2:
            hit = torch.nonzero(counts).squeeze(-1)
            remap = torch.full((self.num_experts,), -1, dtype=flat.dtype, device=flat.device)
            remap[hit] = torch.arange(hit.numel(), device=flat.device, dtype=flat.dtype)
            flat, counts = remap[flat], counts[hit]
        order = torch.argsort(flat, stable=True)
        offs = torch.cumsum(counts, 0).to(torch.int32)
        token_idx = order // k
        x = hidden_states.index_select(0, token_idx)
        h = torch._grouped_mm(x, self._dequant("up", hit, x.dtype).transpose(1, 2), offs=offs)
        h = self.act_fn(h)
        o = torch._grouped_mm(h, self._dequant("down", hit, x.dtype).transpose(1, 2), offs=offs)
        o = o.float() * top_k_weights.reshape(-1).index_select(0, order).unsqueeze(-1).float()
        out = torch.zeros(n_tok, self.in_dim, dtype=torch.float32, device=x.device).index_add_(0, token_idx, o)
        return out.to(hidden_states.dtype)

    def extra_repr(self):
        return f"experts={self.num_experts}, {self.in_dim}->{self.inter_dim}->{self.in_dim}, NVFP4"


# ----------------------------------------------------------------------------- Mamba-2 forward
def _mamba_forward(self, hidden_states, cache_params=None, attention_mask=None, **kwargs):
    """Triton SSD path for training/prefill (no causal-conv1d CUDA extension needed).

    Single-token decode with a warm cache falls back to the stock torch path, which is cheap.
    """
    if cache_params is not None and cache_params.has_previous_state(self.layer_idx):
        return self.torch_forward(hidden_states, cache_params, attention_mask)
    b, t, _ = hidden_states.shape
    if attention_mask is not None and not torch.all(attention_mask == 1):
        hidden_states = (hidden_states * attention_mask[:, :, None]).to(hidden_states.dtype)
    gsz = self.n_groups * self.ssm_state_size
    zxbcdt = self.in_proj(hidden_states)
    gate, xbc, dt = torch.split(zxbcdt, [self.intermediate_size, self.conv_dim, self.num_heads], dim=-1)
    if cache_params is not None:
        xbc_t = xbc.transpose(1, 2)
        cache_params.update_conv_state(F.pad(xbc_t, (self.conv_kernel_size - xbc_t.shape[-1], 0)), self.layer_idx)
    xbc = self.act(self.conv1d(xbc.transpose(1, 2))[..., :t].transpose(1, 2))
    x, B, C = torch.split(xbc, [self.intermediate_size, gsz, gsz], dim=-1)
    if attention_mask is not None and not torch.all(attention_mask == 1):
        x = (x * attention_mask[:, :, None]).to(x.dtype)
    dt_limit = tuple(self.time_step_limit) if self.time_step_limit is not None else (0.0, float("inf"))
    y, ssm_state = mamba_chunk_scan_combined(
        x.view(b, t, -1, self.head_dim), dt, -torch.exp(self.A_log.float()),
        B.view(b, t, self.n_groups, -1), C.view(b, t, self.n_groups, -1),
        chunk_size=self.chunk_size, D=self.D, z=None, dt_bias=self.dt_bias, dt_softplus=True,
        dt_limit=dt_limit, return_final_states=True,
    )
    if cache_params is not None:
        cache_params.update_recurrent_state(ssm_state, self.layer_idx)
    y = self.norm(y.view(b, t, -1), gate)
    return self.out_proj(y.to(hidden_states.dtype))


# ----------------------------------------------------------------------------- loading
_VISION_RENAMES = (
    ("vision_model.radio_model.model.patch_generator.video_embedder", "vision_model.embeddings.video_patch_projection"),
    ("vision_model.radio_model.model.patch_generator.embedder", "vision_model.embeddings.patch_projection"),
    ("vision_model.radio_model.model.patch_generator.pos_embed", "vision_model.embeddings.position_embedding"),
    ("vision_model.radio_model.model.patch_generator.cls_token.token", "vision_model.embeddings.cls_register_token"),
    ("vision_model.radio_model.model.blocks", "vision_model.encoder.layer"),
    ("vision_model.radio_model.summary_idxs", "vision_model.summary_idxs"),
)
_PROJECTOR_RENAMES = (("mlp1.0.", "vision_projector.mlp1.norm."), ("mlp1.1.", "vision_projector.mlp1.linear1."),
                      ("mlp1.3.", "vision_projector.mlp1.linear2."))


def _map_key(key):
    """Checkpoint key -> list of (module param path, tensor transform) or [] to skip."""
    if (key.startswith("language_model.mtp.") or key.endswith((".input_scale", ".k_scale", ".v_scale"))
            or key.startswith("vision_model.radio_model.input_conditioner.")):
        return []
    if key.startswith("language_model.backbone."):
        return [("language_model.model." + key[len("language_model.backbone."):], None)]
    for old, new in _PROJECTOR_RENAMES:
        if key.startswith(old):
            return [(new + key[len(old):], None)]
    if key.startswith("vision_model."):
        name = key
        for old, new in _VISION_RENAMES:
            if name.startswith(old):
                name = new + name[len(old):]
                break
        name = name.replace(".attn.proj.", ".attention.output.dense.")
        if ".attn.qkv." in name:
            return [(name.replace(".attn.qkv.", f".attention.attention.{p}."), i) for i, p in enumerate(("query", "key", "value"))]
        return [(name, None)]
    return [(key, None)]


def _read_shard(path):
    with open(path, "rb") as fh:
        data = fh.read()
    fd = os.open(path, os.O_RDONLY)   # keep the page cache from competing with unified GPU memory
    os.posix_fadvise(fd, 0, 0, os.POSIX_FADV_DONTNEED)
    os.close(fd)
    return data


def _set_tensor(model, path, value, device):
    mod_path, attr = path.rsplit(".", 1)
    mod = model.get_submodule(mod_path)
    if attr in mod._parameters:
        cur = mod._parameters[attr]
        if cur.is_meta:
            assert tuple(cur.shape) == tuple(value.shape), (path, tuple(cur.shape), tuple(value.shape))
            mod._parameters[attr] = nn.Parameter(value.to(device), requires_grad=False)
        else:
            assert cur.shape == value.shape, (path, tuple(cur.shape), tuple(value.shape))
            cur.data.copy_(value.to(cur.dtype))
    elif attr in mod._buffers:
        cur = mod._buffers[attr]
        if cur is None or cur.is_meta:
            mod._buffers[attr] = value.to(device)
        else:
            assert cur.numel() == value.numel(), (path, tuple(cur.shape), tuple(value.shape))
            assert cur.dtype == value.dtype, (path, cur.dtype, value.dtype)
            cur.copy_(value.reshape(cur.shape))
    else:
        raise KeyError(path)


def load_model(model_dir, device="cuda", lora_r=16, lora_alpha=32, lora_dropout=0.0,
               lora_targets=DEFAULT_LORA_TARGETS, attn_implementation="sdpa", log=print):
    """Build NemotronH_Omni_Reasoning_V3 with frozen packed NVFP4/FP8 weights + LoRA adapters."""
    from transformers import AutoConfig, AutoProcessor
    from transformers.activations import ACT2FN
    from transformers.dynamic_module_utils import get_class_from_dynamic_module
    from transformers.models.nemotron_h import modeling_nemotron_h as mnh

    t0 = time.time()
    config = AutoConfig.from_pretrained(model_dir, trust_remote_code=True)
    llm_cfg = config.llm_config
    llm_cfg.use_mamba_kernels = False          # skip hub kernel lookups; forward is patched below
    llm_cfg._attn_implementation = attn_implementation
    quantized = config.quantization_config["quantized_layers"]
    mnh.NemotronHMamba2Mixer.forward = _mamba_forward

    cls = get_class_from_dynamic_module("modeling_nemotron_h_omni.NemotronH_Omni_Reasoning_V3", model_dir)
    with torch.device("meta"):
        model = cls(config)

    n_q = {"FP8": 0, "NVFP4": 0}
    for qname, info in quantized.items():
        algo = info["quant_algo"]
        if qname.startswith("language_model.mtp.") or re.search(r"\.mixer\.experts\.\d+\.(up|down)_proj$", qname):
            assert qname.startswith("language_model.mtp.") or algo == "NVFP4", (qname, algo)
            continue
        path = _map_key(qname + ".weight")[0][0][: -len(".weight")]
        parent_path, attr = path.rsplit(".", 1)
        parent = model.get_submodule(parent_path)
        old = getattr(parent, attr)
        assert isinstance(old, nn.Linear) and old.bias is None, (path, type(old))
        r = lora_r if attr in lora_targets and path.startswith("language_model.model.") else 0
        setattr(parent, attr, QuantLinear(old.in_features, old.out_features, algo, device, r, lora_alpha, lora_dropout))
        n_q[algo] += 1

    n_bf16_lora = 0
    for name, mod in list(model.language_model.model.named_modules()):
        if type(mod).__name__ == "NemotronHMoE":
            mod.experts = NVFP4Experts(llm_cfg.n_routed_experts, llm_cfg.moe_latent_size or llm_cfg.hidden_size,
                                       llm_cfg.moe_intermediate_size, ACT2FN[llm_cfg.mlp_hidden_act], device)
        for attr, child in list(mod.named_children()):
            if type(child) is nn.Linear and attr in lora_targets and lora_r:
                setattr(mod, attr, LoRABF16Linear(child.in_features, child.out_features, child.bias is not None,
                                                  device, lora_r, lora_alpha, lora_dropout))
                n_bf16_lora += 1
    log(f"[load] replaced {n_q['FP8']} FP8 + {n_q['NVFP4']} NVFP4 linears, "
        f"{sum(1 for m in model.modules() if isinstance(m, NVFP4Experts))} NVFP4 expert blocks, "
        f"{n_bf16_lora} BF16 LoRA linears")

    index = json.load(open(os.path.join(model_dir, "model.safetensors.index.json")))["weight_map"]
    experts = {int(n.split(".")[1]): m for n, m in model.language_model.model.named_modules() if isinstance(m, NVFP4Experts)}
    # Copying straight from mmap-backed tensors runs at ~0.14 GB/s on GB10; reading each shard into
    # anonymous memory first (prefetched on a thread) is ~7x faster.
    shards = [os.path.join(model_dir, s) for s in sorted(set(index.values()))]
    unexpected, n_loaded, n_bytes = [], 0, 0
    with ThreadPoolExecutor(max_workers=2) as pool:
        pending = [pool.submit(_read_shard, p) for p in shards[:2]]
        for i in range(len(shards)):
            data = pending[i].result()
            pending[i] = None
            if i + 2 < len(shards):
                pending.append(pool.submit(_read_shard, shards[i + 2]))
            for key, t in load_safetensors(data).items():
                m = _EXPERT_RE.match(key)
                if m:
                    layer, e, proj, kind = int(m.group(1)), int(m.group(2)), m.group(3), m.group(4)
                    if kind == "input_scale":
                        continue
                    dst = getattr(experts[layer], f"{proj}_{_EXPERT_BUFFER[kind]}")
                    assert dst.dtype == t.dtype and dst[e].numel() == t.numel(), (key, dst.dtype, t.dtype, tuple(t.shape))
                    dst[e].copy_(t.reshape(dst[e].shape))
                    n_loaded += 1
                    n_bytes += t.numel() * t.element_size()
                    continue
                targets = _map_key(key)
                if not targets:
                    continue
                for tpath, chunk in targets:
                    v = t.chunk(3, dim=0)[chunk] if chunk is not None else t
                    try:
                        _set_tensor(model, tpath, v, device)
                    except (KeyError, AttributeError):
                        unexpected.append(key)
                n_loaded += 1
                n_bytes += t.numel() * t.element_size()
            del data

    # C-RADIO has no layer scale; the HF port keeps an identity LayerScale (layerscale_value=1.0)
    # that the checkpoint does not carry (RadioPreTrainedModel._keys_to_ignore_on_load_missing).
    for mod in model.vision_model.modules():
        if type(mod).__name__ == "RadioLayerScale" and mod.lambda1.is_meta:
            mod.lambda1 = nn.Parameter(torch.full(mod.lambda1.shape, config.vision_config.layerscale_value,
                                                  dtype=torch.bfloat16, device=device), requires_grad=False)
    missing = [n for n, t in list(model.named_parameters()) + list(model.named_buffers()) if t.is_meta]
    if unexpected:
        log(f"[load] WARNING {len(unexpected)} unexpected checkpoint keys, e.g. {unexpected[:5]}")
    if missing:
        raise RuntimeError(f"{len(missing)} tensors were not loaded, e.g. {missing[:10]}")
    for n, p in model.named_parameters():
        p.requires_grad_("lora_" in n)
    model.eval()
    torch.cuda.synchronize()
    log(f"[load] {n_loaded} tensors / {n_bytes / 1e9:.1f} GB in {time.time() - t0:.0f}s; "
        f"GPU allocated {torch.cuda.memory_allocated() / 1e9:.1f} GB")
    processor = AutoProcessor.from_pretrained(model_dir, trust_remote_code=True)
    return model, processor


# ----------------------------------------------------------------------------- train / infer helpers
def lora_parameters(model):
    return [(n, p) for n, p in model.named_parameters() if "lora_" in n]


def save_lora(model, out_dir, lora_r, lora_alpha, base_model, extra=None):
    os.makedirs(out_dir, exist_ok=True)
    tensors, modules = {}, set()
    for n, p in lora_parameters(model):
        mod, which = n.rsplit(".", 1)
        tensors[f"base_model.model.{mod}.{which}.weight"] = p.detach().to(torch.bfloat16).contiguous().cpu()
        modules.add(mod.rsplit(".", 1)[1])
    save_file(tensors, os.path.join(out_dir, "adapter_model.safetensors"))
    cfg = {"peft_type": "LORA", "r": lora_r, "lora_alpha": lora_alpha, "target_modules": sorted(modules),
           "base_model_name_or_path": base_model, "bias": "none", "task_type": "CAUSAL_LM", **(extra or {})}
    json.dump(cfg, open(os.path.join(out_dir, "adapter_config.json"), "w"), indent=2)


def embed_inputs(model, input_ids, pixel_values=None):
    """Token embeddings with the (frozen, no-grad) vision tower output scattered into <image> slots."""
    emb = model.language_model.model.embeddings(input_ids)
    if pixel_values is not None:
        with torch.no_grad():
            img = model.vision_projector(pixel_values, model.vision_model)
        img = img.reshape(-1, emb.shape[-1]).to(emb.dtype)
        mask = input_ids == model.img_context_token_id
        assert int(mask.sum()) == img.shape[0], (int(mask.sum()), img.shape)
        emb = emb.masked_scatter(mask.unsqueeze(-1).expand_as(emb), img)
    return emb


def forward_hidden(model, emb, checkpointing=True):
    h = emb
    for block in model.language_model.model.layers:
        if checkpointing and torch.is_grad_enabled():
            h = torch.utils.checkpoint.checkpoint(block, h, use_reentrant=False)
        else:
            h = block(h)
    return model.language_model.model.norm_f(h)


def lm_loss_sum(model, input_ids, labels, pixel_values=None, checkpointing=True):
    """Sum of next-token CE over supervised positions (lm_head only runs on those rows)."""
    h = forward_hidden(model, embed_inputs(model, input_ids, pixel_values), checkpointing)
    tgt = labels[:, 1:]
    sel = tgt != -100
    logits = model.language_model.lm_head(h[:, :-1][sel]).float()
    return F.cross_entropy(logits, tgt[sel], reduction="sum"), int(sel.sum())


@torch.no_grad()
def generate(model, input_ids, pixel_values=None, max_new_tokens=64, eos_token_ids=(2, 11)):
    """Greedy decoding with the HF hybrid (KV + Mamba state) cache. Batch size 1."""
    lm = model.language_model
    out = lm.model(inputs_embeds=embed_inputs(model, input_ids, pixel_values), use_cache=True)
    cache, tokens = out.past_key_values, []
    nxt = lm.lm_head(out.last_hidden_state[:, -1]).argmax(-1)
    for _ in range(max_new_tokens):
        tokens.append(int(nxt))
        if tokens[-1] in eos_token_ids:
            break
        out = lm.model(input_ids=nxt[:, None], past_key_values=cache, use_cache=True)
        cache = out.past_key_values
        nxt = lm.lm_head(out.last_hidden_state[:, -1]).argmax(-1)
    return tokens
