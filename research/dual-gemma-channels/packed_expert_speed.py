"""Optional W4A4 expert execution for the registered differentiable Gemma receiver."""
from contextlib import contextmanager, ExitStack
from functools import partial
from unittest.mock import patch

import torch
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint

import native_expert_math as w4a4
from packed_gemma import PackedExperts
from pilot_inputs import require


MODES = ("stock", "stable-route", "stable-reload")


def ordered_routes(indices, count):
    """Group by expert, retaining the stock where(indices.T == e) order within each group."""
    require(indices.ndim == 2 and indices.dtype in (torch.int32, torch.int64),
            "expected a token by choice table of integer expert IDs")
    tokens = indices.shape[0]
    if not indices.numel():
        return
    flat = indices.detach().T.reshape(-1).long()
    # A fixed overflow bin avoids a separate host check (or an out-of-range scatter).
    bins = torch.where((flat >= 0) & (flat < count), flat, count)
    counts = bins.new_zeros(count + 1)
    counts.scatter_add_(0, bins, torch.ones_like(bins))
    order = torch.argsort(bins, stable=True)
    choice, token = order.div(tokens, rounding_mode="floor"), order.remainder(tokens)
    sizes = counts.tolist()  # one explicit host read for every expert in this layer
    require(sizes[-1] == 0, "invalid routed expert")
    start = 0
    for index, size in enumerate(sizes[:-1]):
        if size:
            stop = start + size
            yield index, choice[start:stop], token[start:stop]
            start = stop


def _bytes(matrix):
    return matrix.numel() * matrix.element_size()


def _joint_weight(reader, prefix, audit):
    """Replace the two decoded pieces by their exact shared-scale W13 in the same LRU."""
    key = "stable-w13/" + prefix
    if key in reader.cache:
        audit["joint_cache_hits"] += 1
        reader.cache.move_to_end(key)
        return reader.cache[key]
    audit["joint_builds"] += 1
    with torch.inference_mode(False), torch.no_grad():
        gate = reader.expert_matrix(prefix + "gate_proj")
        up = w4a4.up_with_gate_scale(reader, prefix)
        joined = torch.cat((gate, up), dim=0)
    size = _bytes(joined)
    if size <= reader.capacity:
        for part in (prefix + "gate_proj", "w13-first-scale/" + prefix + "up_proj"):
            if part in reader.cache:
                reader.cached_bytes -= _bytes(reader.cache.pop(part))
        while reader.cached_bytes + size > reader.capacity:
            _, evicted = reader.cache.popitem(last=False)
            reader.cached_bytes -= _bytes(evicted)
        reader.cache[key] = joined
        reader.cached_bytes += size
    return joined


def _frozen_linear(rows, load, audit):
    """Run the original F.linear and let its native backward request the frozen view again."""
    weight = load()
    if not (torch.is_grad_enabled() and rows.requires_grad):
        return F.linear(rows, weight)
    require(not weight.requires_grad and rows.ndim == weight.ndim == 2, "expected a frozen matrix")
    # Do not capture weight in the saved hooks. An evicted matrix must be free before backward.
    pointer = weight.untyped_storage().data_ptr()
    offset = weight.storage_offset()
    layout = (weight.shape, weight.stride(), weight.dtype, weight.device)

    def pack(saved):
        require(saved.untyped_storage().data_ptr() == pointer,
                "this F.linear backend saved an unexpected tensor")
        return saved.shape, saved.stride(), saved.storage_offset() - offset

    def unpack(view):
        matrix = load()
        require((matrix.shape, matrix.stride(), matrix.dtype, matrix.device) == layout,
                "the reloaded frozen matrix changed layout")
        audit["weight_reloads"] += 1
        shape, strides, relative_offset = view
        return matrix.as_strided(shape, strides, matrix.storage_offset() + relative_offset)

    with torch.autograd.graph.saved_tensors_hooks(pack, unpack):
        return F.linear(rows, weight)


def _one_with_reload(experts, scales, audit, index, rows, weights):
    prefix = f"{experts.prefix}.{index}."
    source = w4a4.ActivationSTE.apply(rows, scales[0])
    gate, up = _frozen_linear(source, partial(_joint_weight, experts.reader, prefix, audit), audit).chunk(2, -1)
    intermediate = w4a4.ActivationSTE.apply(experts.activation(gate) * up, scales[1])
    down = _frozen_linear(intermediate, partial(experts.reader.expert_matrix, prefix + "down_proj"), audit)
    return (down * weights[:, None]).to(rows.dtype)


def _forward(experts, layer, mode, scales, audit, hidden_states, top_k_index, top_k_weights):
    result = torch.zeros_like(hidden_states)
    experts.last_routes = top_k_index.detach()
    audit["forwards"] += 1
    audit["layer_forwards"][layer] += 1
    if top_k_index.numel():
        audit["route_table_reads"] += 1
        audit["route_host_reads"] += int(top_k_index.is_cuda)
    for index, choice, token in ordered_routes(top_k_index, experts.count):
        audit["active_expert_groups"] += 1
        rows, weights = hidden_states[token], top_k_weights[token, choice]
        if mode == "stable-reload":
            value = _one_with_reload(experts, scales, audit, index, rows, weights)
        elif torch.is_grad_enabled() and (rows.requires_grad or weights.requires_grad):
            value = checkpoint(experts.one, index, rows, weights, use_reentrant=False, preserve_rng_state=False)
        else:
            value = experts.one(index, rows, weights)
        result.index_add_(0, token, value)
    return result


@contextmanager
def expert_execution(network, mode):
    """Enter inside the signed W4A4 receiver context and keep it open through backward."""
    require(mode in MODES, "unknown packed expert execution mode")
    layers = network.model.language_model.layers
    audit = {"mode": mode, "layers": len(layers), "forwards": 0, "layer_forwards": [0] * len(layers),
             "active_expert_groups": 0, "route_table_reads": 0, "route_host_reads": 0,
             "joint_builds": 0, "joint_cache_hits": 0, "weight_reloads": 0}
    with ExitStack() as stack:
        if mode != "stock":
            for i, layer in enumerate(layers):
                experts = layer.experts
                one = experts.one
                require(isinstance(experts, PackedExperts) and isinstance(one, partial)
                        and one.func is w4a4.corrected_one and len(one.args) == 3
                        and one.args[0] is experts and one.args[2] is True,
                        "install the registered W4A4 STE expert correction first")
                stack.enter_context(patch.object(experts, "forward", partial(
                    _forward, experts, i, mode, one.args[1], audit)))
        yield audit
