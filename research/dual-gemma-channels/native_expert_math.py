"""Controlled ModelOpt W13 scale and activation-rounding variants of the frozen BF16 Gemma reference."""
from contextlib import ExitStack, contextmanager
from functools import partial
from unittest.mock import patch

import torch
from torch.nn import functional as F

from packed_gemma import PackedExperts
from pilot_inputs import require


def block_qdq(x, scale):
    """E2M1(RNE) values, E4M3 block scales and checkpoint FP32 global dequant scale."""
    require(x.dtype == torch.bfloat16 and x.shape[-1] % 16 == 0, "NVFP4 activation rows need aligned BF16")
    require(scale.numel() == 1 and scale.dtype == torch.float32 and x.device == scale.device, "wrong activation global scale")
    groups = x.float().reshape(*x.shape[:-1], -1, 16)
    # Global is a dequant scale. The FP8 scale is rounded before the FP4 values.
    block = (groups.abs().amax(-1, keepdim=True) / (6.0 * scale)).clamp(max=448).to(torch.float8_e4m3fn).float()
    dequant = block * scale
    ratios = groups.abs() / torch.where(dequant > 0, dequant, torch.ones_like(dequant))
    thresholds = x.new_tensor([.25,.75,1.25,1.75,2.5,3.5,5.0],dtype=torch.float32)
    values = x.new_tensor([0,.5,1,1.5,2,3,4,6],dtype=torch.float32)
    code = torch.bucketize(ratios, thresholds)
    # At exact halfway, round to the even encoded magnitude (including 4 versus 6).
    code += ((code % 2 == 1) & (code < 7) & (ratios == thresholds[code.clamp(max=6)])).long()
    rounded = values[code] * groups.sign() * dequant
    return rounded.reshape_as(x).to(x.dtype)


class ActivationSTE(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, scale):
        return block_qdq(x, scale)

    @staticmethod
    def backward(ctx, grad):
        return grad, None


def up_with_gate_scale(reader, prefix):
    up = prefix + "up_proj"
    key = "w13-first-scale/" + up
    if key in reader.cache:
        reader.cache.move_to_end(key)
        return reader.cache[key]
    # Decode from original nibbles with the first gate scale, before any BF16 rounding.
    implementation = reader.expert_matrix.__func__.__globals__["dequant_nvfp4"]
    with torch.inference_mode(False), torch.no_grad():
        result = implementation(reader.raw(up + ".weight"), reader.raw(up + ".weight_scale"),
                                reader.raw(prefix + "gate_proj.weight_scale_2"))
    size = result.numel() * result.element_size()
    reader.decode_count += 1
    if size <= reader.capacity:
        while reader.cache and reader.cached_bytes + size > reader.capacity:
            _, gone = reader.cache.popitem(last=False)
            reader.cached_bytes -= gone.numel() * gone.element_size()
        reader.cache[key] = result
        reader.cached_bytes += size
    return result


def layer_scales(experts):
    # Actual TP1 ModelOpt import passes max(all W1/W3 input scales) and max(all W2)
    # for FlashInfer CUTLASS. Read only the scalar fields from the frozen CPU shards.
    reader = experts.reader
    def read(e, projection, field):
        key = f"{experts.prefix}.{e}.{projection}.{field}"
        src = reader.files[reader.index[key]].get_tensor(key).reshape(())
        require(src.dtype == torch.float32, "incorrect ModelOpt scalar dtype")
        return src
    gate, up, down = (torch.stack([read(e, p, "input_scale") for e in range(experts.count)])
                      for p in ("gate_proj","up_proj","down_proj"))
    g, u = (torch.stack([read(e, p, "weight_scale_2") for e in range(experts.count)])
            for p in ("gate_proj","up_proj"))
    all_scales = torch.cat((gate,up,down,g,u))
    require(torch.isfinite(all_scales).all().item() and all_scales.min().item() > 0, "nonpositive or nonfinite frozen scale")
    a1, a2 = torch.maximum(gate.max(),up.max()), down.max()
    return (a1.to(reader.device), a2.to(reader.device)), {
        "a13_global":a1.item(),"a2_global":a2.item(),"checked_experts":len(g),"different_w1_w3_globals":int((g != u).sum())}


def corrected_one(experts, scales, use_qdq, index, rows, weights):
    prefix = f"{experts.prefix}.{index}."
    reader = experts.reader
    gate_up = torch.cat((reader.expert_matrix(prefix + "gate_proj"), up_with_gate_scale(reader, prefix)), dim=0)
    src = ActivationSTE.apply(rows, scales[0]) if use_qdq else rows
    gate, up = F.linear(src, gate_up).chunk(2, dim=-1)
    intermediate = experts.activation(gate) * up
    if use_qdq:
        intermediate = ActivationSTE.apply(intermediate, scales[1])
    down = F.linear(intermediate, reader.expert_matrix(prefix + "down_proj"))
    return (down * weights[:,None]).to(rows.dtype)


@contextmanager
def correction(network, mode):
    """Keep every existing routing decision and differentiable checkpoint inside the block."""
    require(mode in ("baseline","shared-w13","w4a4-ste"),"unknown expert mode")
    audit = {}
    with ExitStack() as stack:
        if mode != "baseline":
            for idx, layer in enumerate(network.model.language_model.layers):
                experts = layer.experts
                require(isinstance(experts,PackedExperts), "expected checkpoint-backed Gemma PackedExperts")
                scales, audit[idx + 1] = layer_scales(experts)
                stack.enter_context(patch.object(experts,"one",partial(corrected_one,experts,scales,mode=="w4a4-ste")))
        yield audit
