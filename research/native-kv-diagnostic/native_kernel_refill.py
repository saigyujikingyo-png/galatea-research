"""Compare a single native attention call with a same-position refill of its own event.

The caller supplies a second invocation of the same attention implementation with
an independent cache and matching metadata. This is a single-request diagnostic.
"""

from contextlib import ExitStack

import torch


def _refill(original, start, end, event):
    if original.ndim != 2 or original.stride(1) != 1 or original.stride(0) < original.size(1):
        raise ValueError("expected non-overlapping native rows")
    result = torch.empty_strided(original.shape, original.stride(), dtype=original.dtype, device=original.device)
    result[:start].copy_(original[:start])
    result[start:end].copy_(event)
    result[end:].copy_(original[end:])
    return result


def same_source_refill(layer, positions, hidden_states, *, start, end, shadow_forward, edit_event=None):
    """Run one full prefill, returning the native and refilled O actually compared.

    edit_event, if supplied, may perturb private event copies for sensitivity tests.
    No sender, foreign position, cached output or second projection enters the pair.
    """
    if positions.ndim != 1 or not 0 <= start < end < positions.numel():
        raise ValueError("expected an event with a nonempty suffix in a single prefill")
    expected = positions.detach().clone()
    if expected.dtype not in (torch.int32, torch.int64) or not torch.equal(expected, torch.arange(len(expected), device=expected.device, dtype=expected.dtype)):
        raise ValueError("diagnostic requires the original unshifted prefill coordinates")
    seen = {}

    def rotary_input(module, args):
        if "positions" in seen or not torch.equal(args[0], expected):
            raise ValueError("RoPE consumed unexpected coordinates or ran twice")
        seen["positions"] = True

    def native_result(module, args, result):
        if "positions" not in seen or "native" in seen:
            raise ValueError("unexpected native attention invocation")
        q, k, v = args
        if k is None or v is None or k.shape != v.shape or len(k) != len(expected) or q.shape != result.shape:
            raise ValueError("expected all Q/K/V of this ordinary non-shared layer")
        dk, dv = (x[start:end].detach().clone() for x in (k, v))
        if edit_event is not None:
            edit_event(dk, dv)
        seen["native"] = result.detach().clone()
        alternative = shadow_forward(q, _refill(k, start, end, dk), _refill(v, start, end, dv))
        if (alternative.shape != result.shape or alternative.dtype != result.dtype
                or alternative.device != result.device or alternative.stride() != result.stride()):
            raise ValueError("shadow attention returned a different layout or type")
        if alternative.untyped_storage().data_ptr() == result.untyped_storage().data_ptr():
            raise ValueError("shadow reused the observed output storage")
        seen["refilled"] = alternative
        seen["expected_bytes"] = alternative.detach().clone()
        return alternative

    def projection_input(module, args):
        if "consumed" in seen or "refilled" not in seen or args[0] is not seen["refilled"]:
            raise ValueError("O projection did not receive the refilled result once")
        actual = args[0].contiguous().view(torch.uint8)
        frozen = seen["expected_bytes"].contiguous().view(torch.uint8)
        if not torch.equal(actual, frozen):
            raise ValueError("O projection received altered attention bytes")
        seen["consumed"] = True

    with ExitStack() as hooks:
        hooks.callback(layer.rotary_emb.register_forward_pre_hook(rotary_input).remove)
        hooks.callback(layer.attn.register_forward_hook(native_result).remove)
        hooks.callback(layer.o_proj.register_forward_pre_hook(projection_input).remove)
        layer(positions=positions, hidden_states=hidden_states)
    if "consumed" not in seen:
        raise ValueError("incomplete attention comparison")
    return seen["native"], seen["expected_bytes"]
