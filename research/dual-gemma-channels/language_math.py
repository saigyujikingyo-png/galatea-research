"""Differentiable language RoPE and router alternatives for the Gemma4 W4A4 reference."""
from contextlib import ExitStack, contextmanager
from dataclasses import dataclass
from unittest.mock import patch

import torch

from pilot_inputs import require


MODES = ("baseline", "rope", "router", "combined")


def rotate_with_table(x, coefficients, *, transpose=False):
    """Neox half pairing. Accumulate in FP32, round the pair once at the output."""
    width = coefficients.shape[-1]
    require(width % 2 == 0 and 0 < width <= x.shape[-1], "invalid rotary width")
    c, s = coefficients.float().unsqueeze(-2).chunk(2, -1)
    first, second = x[..., :width].float().chunk(2, -1)
    if transpose:
        s = -s
    rotated = torch.cat((first * c - second * s, second * c + first * s), -1)
    return torch.cat((rotated.to(x.dtype), x[..., width:]), -1)


class NativeRotation(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, positions, op):
        shape = x.shape
        pos = positions.expand(shape[:-2]).reshape(-1).contiguous()
        table = op.cos_sin_cache.index_select(0, pos).reshape(*shape[:-2], -1)
        ctx.save_for_backward(table)
        q = x.reshape(pos.numel(), -1).contiguous().clone()
        actual, _ = op(pos, q, None)
        return actual.reshape(shape)

    @staticmethod
    def backward(ctx, grad):
        (table,) = ctx.saved_tensors
        return rotate_with_table(grad, table, transpose=True), None, None


def native_scale_rows(norm, scale):
    root = torch.as_tensor(norm.shape[-1] ** -0.5, device=norm.device, dtype=norm.dtype)
    return (norm * root) * scale.to(norm.dtype)


class GateProjection(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, weight, project):
        ctx.save_for_backward(x, weight)
        return project(x, weight)

    @staticmethod
    def backward(ctx, grad):
        x, weight = ctx.saved_tensors
        dx = (grad.float() @ weight.float()).to(x.dtype) if ctx.needs_input_grad[0] else None
        dw = (grad.float().T @ x.float()).to(weight.dtype) if ctx.needs_input_grad[1] else None
        return dx, dw, None


def torch_route(logits, count, scale):
    """CPU mirror of the Triton sortable FP32 key, including signed zeros and ties by expert ID."""
    bits = logits.contiguous().view(torch.int32)
    sort_key = torch.where(bits >= 0, ~bits, bits ^ -2147483648)
    ids = torch.argsort(sort_key, dim=-1, stable=True)[:, :count]
    values = logits.gather(1, ids)
    raw = torch.exp2((values - values.amax(-1, keepdim=True)) * 1.4426950408889634)
    weights = (raw * raw.sum(-1, keepdim=True).reciprocal()) * scale.float()[ids]
    return weights, ids


class SelectedWeights(torch.autograd.Function):
    @staticmethod
    def forward(ctx, logits, scale, count, route):
        require(logits.dtype == torch.float32, "router requires actual FP32 logits")
        weights, selected = route(logits, count, scale)
        ids = selected.long()
        ctx.save_for_backward(logits, scale, ids)
        ctx.mark_non_differentiable(ids)
        return weights, ids

    @staticmethod
    def backward(ctx, grad, _ids_grad):
        logits, scale, ids = ctx.saved_tensors
        probs = torch.softmax(logits.gather(1, ids), dim=-1)
        g = grad.float() * scale.float()[ids]
        dselected = probs * (g - (g * probs).sum(-1, keepdim=True))
        dlogits = torch.zeros_like(logits).scatter_(1, ids, dselected) if ctx.needs_input_grad[0] else None
        dscale = None
        if ctx.needs_input_grad[1]:
            dscale = torch.zeros_like(scale, dtype=torch.float32)
            dscale.index_add_(0, ids.flatten(), (grad.float() * probs).flatten())
            dscale = dscale.to(scale.dtype)
        return dlogits, dscale, None, None


def routed(router, hidden, project, route, observer=None):
    x = native_scale_rows(router.norm(hidden), router.scale)
    logits = GateProjection.apply(x, router.proj.weight, project)
    if observer is not None:
        observer(x, logits)
    weights, ids = SelectedWeights.apply(logits, router.per_expert_scale, router.config.top_k_experts, route)
    return torch.softmax(logits, dim=-1), weights, ids


@dataclass(frozen=True)
class PositionTable:
    op: object


@contextmanager
def language_correction(network, mode, arithmetic, observer=None):
    """Switch only the language operations; enclose the VJP as well as its forward."""
    require(mode in MODES, "unknown language math mode")
    if mode == "baseline":
        yield
        return
    from transformers.models.gemma4 import modeling_gemma4 as hf
    inner = network.model.language_model
    with ExitStack() as stack:
        if mode in ("rope", "combined"):
            ops = arithmetic.rotations(inner)
            previous = hf.apply_rotary_pos_emb
            def positions(x, position_ids, layer_type):
                require(position_ids is not None and position_ids.shape[-1] == x.shape[-2], "wrong language positions")
                op = ops[layer_type]
                if hasattr(op, "prepare"):
                    op.prepare(position_ids)
                return PositionTable(op), position_ids
            def apply_rotary(x, cos, sin, unsqueeze_dim=1):
                if not isinstance(cos, PositionTable):
                    return previous(x, cos, sin, unsqueeze_dim)
                require(unsqueeze_dim == 2 and x.ndim == 4, "unknown language rotary layout")
                return NativeRotation.apply(x, sin, cos.op)
            stack.enter_context(patch.object(inner.rotary_emb, "forward", positions))
            stack.enter_context(patch.object(hf, "apply_rotary_pos_emb", apply_rotary))
        if mode in ("router", "combined"):
            for depth, layer in enumerate(inner.layers, 1):
                router = layer.router
                project = arithmetic.projection(router)
                def route_forward(x, router=router, project=project, depth=depth):
                    note = None if observer is None else lambda rows, logits: observer(depth, rows, logits)
                    return routed(router, x, project, arithmetic.route, note)
                stack.enter_context(patch.object(router, "forward", route_forward))
        yield
