"""Batched row-wise W4A4 STE for the frozen Gemma packed expert receiver.

Matmuls and the router dot reduction retain each stock expert's original operand
shape. The first-order VJP supports repeated use of a retained graph inside the
same execution context. No decoded expert weight is saved in that graph.
"""
from contextlib import ExitStack, contextmanager
from functools import partial
from unittest.mock import patch

import torch
from torch.autograd.function import once_differentiable

import native_expert_math as w4a4
from packed_expert_speed import _joint_weight
from packed_gemma import PackedExperts
from pilot_inputs import require


def route_plan(ids, count):
    """Return choice-major groups and their positions in each token's ordered sum."""
    require(ids.ndim == 2 and ids.dtype in (torch.int32, torch.int64) and count > 0,
            "expected integer token-by-choice routes and a nonempty bank")
    tokens, choices = ids.shape
    require(tokens and choices, "empty routes use the registered PackedExperts path")
    flat = ids.detach().T.reshape(-1).long()
    bins = torch.where((flat >= 0) & (flat < count), flat, count)
    sizes = bins.new_zeros(count + 1)
    sizes.scatter_add_(0, bins, torch.ones_like(bins))
    order = torch.argsort(bins, stable=True)
    choice = order.div(tokens, rounding_mode="floor")
    token = order.remainder(tokens)
    position = torch.argsort(token, stable=True).reshape(tokens, choices)
    per_token = bins[order][position]
    duplicate = (per_token[:, 1:] == per_token[:, :-1]).any()
    counts = torch.cat((sizes, duplicate.reshape(1).long())).tolist()
    require(counts[-2] == 0, "invalid routed expert")
    groups = []
    start = 0
    for expert, size in enumerate(counts[:-2]):
        if size:
            groups.append((expert, start, start + size))
            start += size
    return choice, token, position, groups, bool(counts[-1])


def _project(rows, experts, groups, audit, *, joint, transpose):
    """Read one expert at a time, allowing the original byte-limited LRU to evict it."""
    result = None
    for expert, start, stop in groups:
        prefix = f"{experts.prefix}.{expert}."
        weight = (_joint_weight(experts.reader, prefix, audit) if joint else
                  experts.reader.expert_matrix(prefix + "down_proj"))
        if not transpose:
            audit["weight_reloads"] += 1
        operand = weight.t() if transpose else weight
        if result is None:
            result = rows.new_empty((rows.shape[0], operand.shape[1]))
        torch.mm(rows[start:stop], operand, out=result[start:stop])
        del operand, weight
    return result


def _ordered_sum(values, positions, template, reverse=False):
    result = torch.zeros_like(template)
    slots = range(positions.shape[1])
    for slot in reversed(slots) if reverse else slots:
        result = result + values[positions[:, slot]]
    return result


class _BatchedExperts(torch.autograd.Function):
    @staticmethod
    def forward(ctx, hidden, weights, experts, scales, audit, owner, plan):
        choice, token, position, groups, _ = plan
        src = w4a4.block_qdq(hidden[token], scales[0])
        gate_up = _project(src, experts, groups, audit, joint=True, transpose=True)
        gate, up = gate_up.chunk(2, -1)
        intermediate = w4a4.block_qdq(experts.activation(gate) * up, scales[1])
        down = _project(intermediate, experts, groups, audit, joint=False, transpose=True)
        route = weights[token, choice]
        result = _ordered_sum((down * route[:, None]).to(hidden.dtype), position, hidden)
        need_hidden, need_route = ctx.needs_input_grad[:2]
        ctx.save_for_backward(choice, token, position, gate_up if need_hidden else None,
                              down if need_route else None, route if need_hidden else None)
        ctx.experts, ctx.audit, ctx.owner, ctx.groups = experts, audit, owner, groups
        ctx.weight_shape, ctx.weight_dtype = weights.shape, weights.dtype
        return result

    @staticmethod
    @once_differentiable
    def backward(ctx, grad):
        require(ctx.owner[0], "batched expert VJP must run inside its active execution context")
        choice, token, position, gate_up, down, route = ctx.saved_tensors
        groups, experts, audit = ctx.groups, ctx.experts, ctx.audit
        audit["backward_calls"] += 1
        promoted = torch.promote_types(grad.dtype, ctx.weight_dtype)
        rows = grad[token].to(promoted)
        d_weights = None
        if down is not None:
            dots = torch.empty(token.shape, dtype=ctx.weight_dtype, device=grad.device)
            product = rows * down
            for _, start, stop in groups:
                # Preserve the reduction shape, accumulation and rounding of each stock mul VJP.
                torch.sum(product[start:stop], dim=1, out=dots[start:stop])
            d_weights = torch.zeros(ctx.weight_shape, dtype=ctx.weight_dtype, device=grad.device)
            d_weights[token, choice] = dots
            d_weights = d_weights + 0.0  # stock advanced-index backward scatters into +0
        d_hidden = None
        if gate_up is not None:
            gate, up = gate_up.chunk(2, -1)
            d_down = (rows * route[:, None]).to(grad.dtype)
            d_inter = _project(d_down, experts, groups, audit, joint=False, transpose=False)
            # Recreate the registered activation's native derivative for each retained VJP.
            with torch.enable_grad():
                leaf = gate.detach().requires_grad_()
                activation = experts.activation(leaf)
                d_gate, = torch.autograd.grad(activation, leaf, d_inter * up)
            d_joint = torch.cat((d_gate, d_inter * activation.detach()), dim=-1)
            d_src = _project(d_joint, experts, groups, audit, joint=True, transpose=False)
            d_hidden = _ordered_sum(d_src, position, grad, reverse=True)
        return d_hidden, d_weights, None, None, None, None, None


def _forward(experts, stock, layer, scales, audit, owner, hidden_states, top_k_index, top_k_weights):
    hidden, ids, weights = hidden_states, top_k_index, top_k_weights
    require(hidden.ndim == 2 and weights.ndim == ids.ndim == 2 and ids.shape == weights.shape
            and hidden.shape[0] == ids.shape[0] and hidden.device == ids.device == weights.device,
            "expert hidden rows, IDs and route weights differ")
    require(ids.dtype in (torch.int32, torch.int64), "expected integer expert IDs")
    audit["forwards"] += 1
    audit["layer_forwards"][layer] += 1
    experts.last_routes = ids.detach()
    if not ids.numel():
        audit["empty_routes"] += 1
        return stock(hidden, ids, weights)
    require(hidden.dtype == torch.bfloat16 and weights.dtype in (torch.bfloat16, torch.float32)
            and not torch.is_autocast_enabled(hidden.device.type),
            "batched experts require BF16 activations, BF16/FP32 routing and ordinary precision")
    audit["route_table_reads"] += 1
    audit["route_host_reads"] += int(ids.is_cuda)
    plan = route_plan(ids, experts.count)
    audit["active_expert_groups"] += len(plan[3])
    if plan[4]:
        # A repeated token within one expert uses stock index_add_ and its own backend ordering.
        audit["duplicate_fallbacks"] += 1
        return stock(hidden, ids, weights)
    audit["batched_forwards"] += 1
    return _BatchedExperts.apply(hidden, weights, experts, scales, audit, owner, plan)


@contextmanager
def batched_execution(network):
    """Install inside correction(network, 'w4a4-ste') through every retained VJP."""
    layers = network.model.language_model.layers
    audit = dict(mode="batched-exact", layers=len(layers), forwards=0, layer_forwards=[0] * len(layers),
                 batched_forwards=0, backward_calls=0, route_table_reads=0, route_host_reads=0,
                 active_expert_groups=0, joint_builds=0, joint_cache_hits=0, weight_reloads=0,
                 empty_routes=0, duplicate_fallbacks=0)
    owner = [True]
    with ExitStack() as stack:
        for i, layer in enumerate(layers):
            experts = layer.experts
            one, stock = experts.one, experts.forward
            require(isinstance(experts, PackedExperts) and isinstance(one, partial)
                    and one.func is w4a4.corrected_one and len(one.args) == 3
                    and one.args[0] is experts and one.args[2] is True
                    and getattr(stock, "__func__", None) is PackedExperts.forward,
                    "install only on the original PackedExperts forward with registered W4A4 STE")
            stack.enter_context(patch.object(experts, "forward", partial(
                _forward, experts, stock, i, one.args[1], audit, owner)))
        try:
            yield audit
        finally:
            owner[0] = False
