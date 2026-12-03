"""Run the pinned Gemma4Attention.forward on CPU through all thirty hooked native call sites."""

import argparse
from contextlib import ExitStack
import json
from pathlib import Path
from types import SimpleNamespace

import torch
from torch import nn

from check_recall import must_reject, source_method
from check_ring_attention import dense, error, fixture, native_rotaries
from galatea_duplex.contracts import EventRef
from native_attention import EventKV, GLOBAL
from relocate import relocate_event
from ring_attention import Layout
from ring_prefill import ring_prefill


class Projection(nn.Module):
    def __init__(self, q, k, v):
        super().__init__()
        self.qkv = torch.cat([x.flatten(1) for x in (q, k, v)], 1)

    def forward(self, hidden):
        assert len(hidden) == len(self.qkv)
        return self.qkv, None


class Rotary(nn.Module):
    def __init__(self, spec, rotate):
        super().__init__()
        self.head_size = self.rotary_dim = spec.head_size
        self.is_neox_style = spec.is_neox_style
        self.cos_sin_cache = spec.cos_sin_cache
        self.rotate = rotate

    def forward(self, pos, q, k):
        def one(x):
            return self.rotate(
                self, x.reshape(len(pos), -1, self.head_size), pos
            ).flatten(1)

        return one(q), one(k)


class Stock(nn.Module):
    def forward(self, q, k, v):
        return torch.full_like(q, -3)


class Out(nn.Module):
    def forward(self, h):
        self.seen = h
        return h.new_zeros((len(h), 2816)), None


class Host(nn.Module):
    def __init__(self, depth, rotary, original, local_count):
        super().__init__()
        self.rotary_emb = rotary
        self.num_heads, self.head_dim = 16, rotary.head_size
        self.is_sliding = depth not in GLOBAL
        self.num_kv_heads = 8 if self.is_sliding else 2
        self.is_kv_shared_layer = False
        self.scaling = 1.0
        self.q_size = self.num_heads * self.head_dim
        self.kv_size = self.num_kv_heads * self.head_dim

        def data(h, k, s=1.0):
            return fixture((local_count, h, self.head_dim), f"hook-{depth}-{k}", s)

        self.q = data(self.num_heads, "q", self.head_dim**-0.25)
        self.k = data(self.num_kv_heads, "k", self.head_dim**-0.25)
        self.v = data(self.num_kv_heads, "v")
        self.qkv_proj = Projection(self.q, self.k, self.v)
        self.q_norm, self.k_norm, self.v_norm = (
            nn.Identity(),
            nn.Identity(),
            nn.Identity(),
        )
        self.attn = Stock()
        self.o_proj = Out()
        self.original = original

    def forward(self, positions, hidden_states):
        return self.original(self, positions, hidden_states)


class Inner(nn.Module):
    def __init__(self, hosts):
        super().__init__()
        self.layers = nn.ModuleList()
        for host in hosts:
            block = nn.Module()
            block.self_attn = host
            self.layers.append(block)

    def forward(self, ids, positions):
        hidden = torch.zeros(len(ids), 2816, dtype=torch.bfloat16)
        for i, block in enumerate(self.layers):
            host = block.self_attn
            hidden = (
                host(positions, hidden)
                if i % 2
                else host(positions=positions, hidden_states=hidden)
            )
        return hidden


def run(base, upstream, gemma):
    specs, rot = native_rotaries(base, upstream)
    shared = {k: Rotary(v, rot) for k, v in specs.items()}
    sha = "e3922b9373db89b1aec00b06f4128448056f324e36c9ce7b81927bda04da3a33"
    original = source_method(gemma, sha, "Gemma4Attention", "forward")
    refs = [EventRef("catalogue", "first", 1, 1), EventRef("warehouse", "second", 1, 1)]
    ids = (2, 105, 2364, 107, 3602, 106, 107, 105, 4368, 107)
    plan = Layout.ordered(len(ids), [(refs[0], 3, 8), (refs[1], 3, 7)])
    p = plan.local_positions()
    hosts = [Host(i, shared[i in GLOBAL], original, len(ids)) for i in range(1, 31)]
    inner = Inner(hosts)
    mounts = {r: {} for r in refs}
    expected = []
    for depth, host in enumerate(hosts, 1):
        rr = host.rotary_emb
        local = EventKV(rot(rr, host.k, p), host.v, p)
        parts = []
        for j, s in enumerate(plan.events):
            source = torch.arange(s.source_start, s.source_end)
            shape = (len(source), host.num_kv_heads, host.head_dim)
            raw = fixture(shape, f"B-key-{j}-{depth}", host.head_dim**-0.25)
            value = fixture(shape, f"B-value-{j}-{depth}")
            bank = EventKV(rot(rr, raw, source), value, source)
            mounts[s.ref][depth] = bank
            parts.append(
                relocate_event(bank, torch.arange(s.target_start, s.target_end), rr)
            )
        result = dense(
            rot(rr, host.q, p), local, parts, 1024 if host.is_sliding else None
        ).flatten(1)
        result[: plan.prefix] = -3
        expected.append(result)
    record = SimpleNamespace(
        prompt_token_ids=ids,
        sampling_params=SimpleNamespace(
            max_tokens=1, extra_args={"native_kv_nonce": "fixture"}
        ),
    )
    runner = SimpleNamespace(
        input_batch=SimpleNamespace(req_ids=["one"], num_computed_tokens_cpu=[0]),
        requests={"one": record},
        query_start_loc=SimpleNamespace(np=[0, len(ids)]),
    )

    def execute(fault=None):
        with (
            ring_prefill(
                inner,
                runner,
                ids=ids,
                nonce="bad" if fault == "request" else "fixture",
                layout=plan,
                captures=mounts,
            ),
            ExitStack() as tmp,
        ):
            if fault == "consume":
                h = hosts[2].attn.register_forward_hook(
                    lambda m, a, o: torch.full_like(o, -3)
                )
                tmp.callback(h.remove)
            elif fault == "positions":
                h = shared[False].register_forward_pre_hook(
                    lambda m, a: (torch.arange(len(ids)), *a[1:]), prepend=True
                )
                tmp.callback(h.remove)
            elif fault == "short":
                return
            inner(ids, torch.arange(len(ids)))

    execute()
    observed = [error(host.o_proj.seen, ref) for host, ref in zip(hosts, expected)]
    assert all(x["rel_l2"] < 0.0005 for x in observed)
    assert all(
        torch.equal(host.o_proj.seen[: plan.prefix], ref[: plan.prefix])
        for host, ref in zip(hosts, expected)
    )
    for case in ("consume", "positions", "request", "short"):
        must_reject(lambda: execute(case))
        assert not any(
            m._forward_pre_hooks or m._forward_hooks for m in inner.modules()
        )
    return {
        "scope": "pinned image Gemma4Attention.forward, CPU synthetic projections and native kernel stand-in",
        "original_gemma4": sha,
        "layers": len(hosts),
        "shared_rotary_objects": len(shared),
        "original_O_saw_returned_object": True,
        "preserved_stock_header": True,
        "max_rel_l2_vs_one_dense_denominator": max(x["rel_l2"] for x in observed),
        "reject": [
            "stale O input",
            "wrong consumed RoPE positions",
            "wrong nonce",
            "incomplete prefill",
        ],
        "all_hooks_restored": True,
    }


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    for k in ("image-base", "upstream", "gemma"):
        ap.add_argument("--" + k, type=Path, required=True)
    args = ap.parse_args()
    with torch.inference_mode():
        print(
            json.dumps(run(args.image_base, args.upstream, args.gemma), sort_keys=True)
        )
