"""CPU regression for the actual first-block hook topology, including a wrong downstream read."""

import argparse
import ast
import hashlib
import json
from pathlib import Path
from types import SimpleNamespace

import torch
from torch import nn
from trace_first_block import BlockTrace
from trace_plan import compare


class TupleProjection(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.width = width

    def forward(self, x):
        y = x.repeat(1, (self.width + x.shape[1] - 1) // x.shape[1])
        return y[:, : self.width].contiguous(), None


class AttentionOp(nn.Module):
    def forward(self, q, k, v):
        return (q + v.repeat(1, 2) * 0.25).contiguous()


class Attention(nn.Module):
    def __init__(self):
        super().__init__()
        self.is_sliding, self.is_kv_shared_layer, self.scaling = True, False, 1.0
        self.num_heads, self.num_kv_heads, self.head_dim = 16, 8, 256
        self.qkv_proj = TupleProjection(8192)
        self.o_proj = TupleProjection(2816)
        self.attn = AttentionOp()
        self.break_consumer = False

    def forward(self, positions, hidden_states, **kwargs):
        q, k, v = self.qkv_proj(hidden_states)[0].split((4096, 2048, 2048), -1)
        out = self.attn(q, k, v)
        if self.break_consumer:
            out = out.clone()
            out[-1, 1] += 2
        return self.o_proj(out)[0]


class SharedOrRoute(nn.Module):
    def __init__(self, router=False):
        super().__init__()
        self.router, self.fault = router, False

    def forward(self, x):
        y = x[:, :128].float() if self.router else x * 0.5
        if self.fault:
            y = y.clone()
            y[17, 0] += 4
        return y


def synthetic_route(logits, topk, scale=None):
    values, ids = logits.float().topk(topk, dim=-1)
    return torch.softmax(values, dim=-1), ids.to(torch.int32)


class Experts(nn.Module):
    def __init__(self, module):
        super().__init__()
        self.module = module
        self.fault = False

    def forward(self, x, gate):
        weight, ids = self.module.gemma4_fused_routing_kernel_triton(gate, 8)
        out = x * 0.25 + weight[:, 0:1].to(x.dtype)
        if self.fault:
            out = out.clone()
            out[17, 0] += 4
        return out


class Toy(nn.Module):
    def __init__(self, module):
        super().__init__()
        self.enable_moe_block = True
        self.self_attn = Attention()
        self.mlp = SharedOrRoute()
        self.router = SharedOrRoute(True)
        self.experts = Experts(module)
        for name in (
            "input_layernorm",
            "post_attention_layernorm",
            "pre_feedforward_layernorm",
            "pre_feedforward_layernorm_2",
            "post_feedforward_layernorm_1",
            "post_feedforward_layernorm_2",
            "post_feedforward_layernorm",
        ):
            setattr(self, name, nn.Identity())
        self.per_layer_input_gate = None
        self.layer_scalar = 1.0


class NextBlock(nn.Module):
    def forward(self, positions, hidden_states, residual=None):
        return hidden_states, None


def run(image_source):
    raw = image_source.read_bytes()
    if (
        hashlib.sha256(raw).hexdigest()
        != "e3922b9373db89b1aec00b06f4128448056f324e36c9ce7b81927bda04da3a33"
    ):
        raise ValueError("expected original image Gemma4")
    cls = next(
        x
        for x in ast.parse(raw).body
        if isinstance(x, ast.ClassDef) and x.name == "Gemma4DecoderLayer"
    )
    fn = next(x for x in cls.body if isinstance(x, ast.FunctionDef) and x.name == "forward")
    scope = {"torch": torch}
    exec(compile(ast.Module(body=[fn], type_ignores=[]), str(image_source), "exec"), scope)
    Toy.forward = scope["forward"]
    mod = SimpleNamespace(
        gemma4_fused_routing_kernel_triton=synthetic_route,
        gemma4_routing_function_torch=synthetic_route,
    )
    block = Toy(mod)
    next_block = NextBlock()
    # Real per-token head widths; shorten the synthetic prompt here for the repeated fault cases.
    n = 37
    x = torch.randn(n, 2816, generator=torch.Generator().manual_seed(20261202)).to(torch.bfloat16)
    pos = torch.arange(n)

    def observed(arm):
        trace = BlockTrace(n=n, start=2, end=22, arm=arm)
        with trace.install([block, next_block], mod):
            after, _ = block(pos, x, None)
            next_block(pos, after, None)
        assert mod.gemma4_fused_routing_kernel_triton is synthetic_route
        return {"row_id": arm, "trace": trace.finish()}

    base = observed("trace_plain_cold")
    assert (
        base["trace"]["downstream_checked"]
        and base["trace"]["observed_routing_selection"] is not None
    )
    assert not compare(base, observed("trace_plain_warm"))["changed_positions"]
    case = {}
    for op, stage in (
        (block.mlp, "shared_mlp"),
        (block.router, "router_logits"),
        (block.experts, "expert_output"),
    ):
        op.fault = True
        diffs = compare(base, observed("trace_plain_warm"))
        assert diffs["first_observed"] == stage and diffs["changed_positions"][stage] == [17]
        op.fault = False
        case[stage] = diffs["changed_positions"][stage]
    self_read = observed("trace_self")["trace"]
    assert self_read["downstream_checked"] and self_read["modified_positions"] == list(range(22, n))
    marked = observed("trace_marker")["trace"]
    assert marked["downstream_checked"] and marked["modified_positions"] == [n - 1]
    block.self_attn.break_consumer = True
    broken = observed("trace_marker")["trace"]
    assert not broken["downstream_checked"] and broken["downstream_mismatches"] == {
        "o_input": [n - 1]
    }
    return {
        "source": "frozen Gemma4DecoderLayer.forward with synthetic CPU operators",
        "positions": n,
        "stage_count": len(base["trace"]["stages"]),
        "planted_first_differences": case,
        "real_self_hook_read_by_next_op": True,
        "marked_position": n - 1,
        "stale_downstream_rejected": True,
        "trace_hooks_and_routing_function_restored": True,
    }


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--gemma-source", type=Path, required=True)
    print(json.dumps(run(ap.parse_args().gemma_source), sort_keys=True))
