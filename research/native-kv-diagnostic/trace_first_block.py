"""Read first-block operator boundaries in one real, eager, uncached Gemma4 prefill."""

import hashlib
from contextlib import ExitStack
from functools import wraps

import torch
from native_attention import EventKV, suffix_attention


STAGES = (
    "block_input",
    "input_norm",
    "qkv_projection",
    "query",
    "key",
    "value",
    "native_attention",
    "hook_return",
    "o_input",
    "o_projection",
    "post_attention_norm",
    "attention_residual",
    "shared_input",
    "shared_mlp",
    "shared_normalized",
    "expert_input",
    "router_input",
    "router_logits",
    "experts_consume",
    "experts_consume_logits",
    "expert_output",
    "expert_normalized",
    "branches_merged",
    "post_ff_norm",
    "block_output",
    "next_block_input",
)


def position_hashes(value, n):
    if not isinstance(value, torch.Tensor) or value.ndim < 2 or value.shape[0] != n:
        raise ValueError("trace tensor must have one row per real prompt position")
    rows = value.detach().contiguous().view(torch.uint8).reshape(n, -1).cpu().numpy()
    return {
        "shape": list(value.shape),
        "dtype": str(value.dtype),
        "sha256": [hashlib.sha256(row).hexdigest() for row in rows],
    }


def _hidden(args, kwargs):
    return kwargs["hidden_states"] if "hidden_states" in kwargs else args[1]


class BlockTrace:
    def __init__(self, *, n, start, end, arm):
        self.n, self.start, self.end, self.arm = n, start, end, arm
        self.rows = {}
        self.route = {}
        self.inside = False

    def record(self, name, value):
        if name in self.rows:
            raise ValueError(f"repeated stage {name}")
        self.rows[name] = position_hashes(value, self.n)

    def install(self, layers, routing_module=None):
        one, two = layers[0], layers[1]
        att = one.self_attn
        if not one.enable_moe_block or not att.is_sliding or att.is_kv_shared_layer:
            raise ValueError("expected the original first sliding Gemma4 MoE block")
        stack = ExitStack()

        def post(module, callback):
            stack.callback(module.register_forward_hook(callback).remove)

        def pre(module, callback):
            stack.callback(module.register_forward_pre_hook(callback).remove)

        def output(name, tuple_result=False):
            def inspect(module, args, result):
                self.record(name, result[0] if tuple_result else result)

            return inspect

        def input_at(name, index=0):
            def inspect(module, args):
                self.record(name, args[index])

            return inspect

        def begin(module, args, kwargs):
            self.inside = True
            self.record("block_input", _hidden(args, kwargs))

        def end(module, args, result):
            self.inside = False
            self.record("block_output", result[0])

        def next_input(module, args, kwargs):
            self.record("next_block_input", _hidden(args, kwargs))

        def inspect_attention(module, args, result):
            q, k, v = args
            for name, tensor in (
                ("query", q),
                ("key", k),
                ("value", v),
                ("native_attention", result),
            ):
                self.record(name, tensor)
            if self.arm == "trace_self" and hasattr(self, "native_refill"):
                sent = self.native_refill(module, q, k, v, result)
            elif self.arm == "trace_self":
                pos = torch.arange(self.n, device=q.device)
                joint = EventKV(
                    k.reshape(self.n, att.num_kv_heads, att.head_dim),
                    v.reshape(self.n, att.num_kv_heads, att.head_dim),
                    pos,
                )
                a, b = self.start, self.end
                ext = EventKV(joint.key[a:b], joint.value[a:b], pos[a:b])
                suffix = suffix_attention(
                    q.reshape(self.n, att.num_heads, att.head_dim),
                    joint,
                    ext,
                    a,
                    b,
                    window=1024,
                    scale=att.scaling,
                )
                sent = torch.cat((result[:b], suffix.reshape(self.n - b, -1)))
            elif self.arm == "trace_marker":
                sent = result.clone()
                sample = sent[-1, 0]
                if not torch.isfinite(sample):
                    raise ValueError("nonfinite intervention site")
                sent[-1, 0] = torch.where(sample == 0, 1.0, -sample.float()).to(result.dtype)
            else:
                sent = result
            self.record("hook_return", sent)
            return sent

        def observe_route(original):
            @wraps(original)
            def invoke(*args, **kwargs):
                outputs = original(*args, **kwargs)
                if self.inside:
                    weight, ids = outputs
                    if (
                        self.route
                        or ids.dtype not in (torch.int32, torch.int64)
                        or ids.shape != weight.shape
                    ):
                        raise ValueError("unexpected or repeated actual router selection")
                    self.route.update(
                        weights=position_hashes(weight, self.n), ids=position_hashes(ids, self.n)
                    )
                return outputs

            return invoke

        try:
            stack.callback(one.register_forward_pre_hook(begin, with_kwargs=True).remove)
            post(one.input_layernorm, output("input_norm"))
            post(att.qkv_proj, output("qkv_projection", True))
            post(att.attn, inspect_attention)
            pre(att.o_proj, input_at("o_input"))
            post(att.o_proj, output("o_projection", True))
            post(one.post_attention_layernorm, output("post_attention_norm"))
            pre(one.pre_feedforward_layernorm, input_at("attention_residual"))
            post(one.pre_feedforward_layernorm, output("shared_input"))
            post(one.mlp, output("shared_mlp"))
            post(one.post_feedforward_layernorm_1, output("shared_normalized"))
            post(one.pre_feedforward_layernorm_2, output("expert_input"))
            pre(one.router, input_at("router_input"))
            post(one.router, output("router_logits"))
            pre(one.experts, input_at("experts_consume"))
            pre(one.experts, input_at("experts_consume_logits", 1))
            post(one.experts, output("expert_output"))
            post(one.post_feedforward_layernorm_2, output("expert_normalized"))
            pre(one.post_feedforward_layernorm, input_at("branches_merged"))
            post(one.post_feedforward_layernorm, output("post_ff_norm"))
            post(one, end)
            stack.callback(two.register_forward_pre_hook(next_input, with_kwargs=True).remove)
            if routing_module is not None:
                for name in ("gemma4_fused_routing_kernel_triton", "gemma4_routing_function_torch"):
                    original = getattr(routing_module, name)
                    setattr(routing_module, name, observe_route(original))
                    stack.callback(setattr, routing_module, name, original)
            return stack
        except BaseException:
            stack.close()
            raise

    def finish(self):
        if set(self.rows) != set(STAGES):
            raise ValueError(f"missing first-block observations: {set(STAGES) - set(self.rows)}")
        mismatches = {}
        for producer, consumer in (
            ("hook_return", "o_input"),
            ("block_output", "next_block_input"),
            ("router_logits", "experts_consume_logits"),
            ("expert_input", "experts_consume"),
            ("attention_residual", "router_input"),
        ):
            upstream, actual = self.rows[producer], self.rows[consumer]
            if upstream != actual:
                mismatches[consumer] = [
                    i
                    for i, (x, y) in enumerate(zip(upstream["sha256"], actual["sha256"]))
                    if x != y
                ]
        native, sent = (self.rows[k]["sha256"] for k in ("native_attention", "hook_return"))
        changed = [i for i, (before, after) in enumerate(zip(native, sent)) if before != after]
        intervention_ok = not (
            (self.arm in ("trace_plain_cold", "trace_plain_warm") and changed)
            or (self.arm == "trace_marker" and changed != [self.n - 1])
            or (self.arm == "trace_self" and any(i < self.end for i in changed))
        )
        return {
            "stages": self.rows,
            "observed_routing_selection": self.route or None,
            "modified_positions": changed,
            "downstream_mismatches": mismatches,
            "intervention_ok": intervention_ok,
            "downstream_checked": not mismatches and intervention_ok,
        }
