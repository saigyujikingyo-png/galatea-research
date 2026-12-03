#!/usr/bin/env python3
"""Experiment harness (not project code): C0-a, decode latency of tiny dense transformers on GB10 (2026-11-02).

Question for the "cerebellum": does low precision make a very small model faster, and which paths exist on this
GPU? Byte vocabulary (256 + 4 specials). Configs about 3M, 25M and 85M parameters. For each: prefill of 256 tokens,
then 200 single-token decode steps with a static KV cache, batch 1:
  bf16 eager; bf16 with the decode step captured in a CUDA graph; FP8 (E4M3) linear layers through torch._scaled_mm
  (per-tensor scales, activations padded to 16 rows); FP4 (e2m1) through torch._scaled_mm if this torch/GPU accepts
  it (a probe: the error is recorded if not).
Reports p50/p99 decode-step latency, prefill latency, and the max |logit| difference of each path vs bf16 eager.
Random weights: latency and support only; accuracy of a trained tiny model under quantisation is measured in C0-b.
usage: c0a_latency.py --out RESULT.json
"""
import argparse
import json
import time

import torch
import torch.nn.functional as F

V, CTX, DECODE = 260, 512, 200
CONFIGS = [("3M", 256, 4, 4), ("25M", 512, 8, 8), ("85M", 768, 12, 12)]


class Model:
    def __init__(self, d, layers, heads, dev="cuda"):
        g = torch.Generator(device="cpu").manual_seed(0)
        r = lambda *s: (torch.randn(*s, generator=g) * 0.02).to(dev, torch.bfloat16)  # noqa: E731
        self.d, self.L, self.H, self.Dh = d, layers, heads, d // heads
        self.emb, self.head = r(V, d), r(V, d)
        self.blocks = [dict(qkv=r(3 * d, d), o=r(d, d), up=r(4 * d, d), down=r(d, 4 * d)) for _ in range(layers)]
        self.kc = torch.zeros(layers, 1, heads, CTX, self.Dh, device=dev, dtype=torch.bfloat16)
        self.vc = torch.zeros_like(self.kc)
        self.linear = lambda x, w, name=None: x @ w.t()

    def params(self):
        return sum(t.numel() for t in [self.emb, self.head] + [v for b in self.blocks for v in b.values()])

    def step(self, ids, pos, mask):
        """ids [1, T]; pos: LongTensor [T] of positions; mask [1, 1, T, CTX] additive."""
        x = self.emb[ids]
        T = ids.shape[1]
        for i, b in enumerate(self.blocks):
            h = F.rms_norm(x, (self.d,))
            q, k, v = self.linear(h, b["qkv"], ("qkv", i)).view(1, T, 3, self.H, self.Dh).permute(2, 0, 3, 1, 4)
            self.kc[i].index_copy_(2, pos, k)
            self.vc[i].index_copy_(2, pos, v)
            a = F.scaled_dot_product_attention(q, self.kc[i], self.vc[i], attn_mask=mask)
            x = x + self.linear(a.transpose(1, 2).reshape(1, T, self.d), b["o"], ("o", i))
            h = F.rms_norm(x, (self.d,))
            x = x + self.linear(F.gelu(self.linear(h, b["up"], ("up", i))), b["down"], ("down", i))
        return F.rms_norm(x, (self.d,)) @ self.head.t()


def masks(T, start):
    m = torch.full((1, 1, T, CTX), float("-inf"), device="cuda", dtype=torch.bfloat16)
    for t in range(T):
        m[..., t, : start + t + 1] = 0
    return m


def fp8_linear_factory(model):
    cache = {}

    def lin(x, w, name):
        if name not in cache:
            s = (w.abs().amax().float() / 448.0).clamp(min=1e-12)
            cache[name] = ((w.float() / s).to(torch.float8_e4m3fn), s)
        w8, ws = cache[name]
        shp = x.shape
        x2 = x.reshape(-1, shp[-1])
        m = x2.shape[0]
        pad = (-m) % 16
        if pad:
            x2 = F.pad(x2, (0, 0, 0, pad))
        xs = (x2.abs().amax().float() / 448.0).clamp(min=1e-12)
        y = torch._scaled_mm((x2.float() / xs).to(torch.float8_e4m3fn), w8.t(), scale_a=xs, scale_b=ws, out_dtype=torch.bfloat16)
        return y[:m].reshape(*shp[:-1], -1)
    return lin


def fp4_probe():
    """Tries one NVFP4-style scaled matmul; returns 'ok' or the error text."""
    try:
        dt = getattr(torch, "float4_e2m1fn_x2")
        a = torch.randint(0, 255, (128, 64), dtype=torch.uint8, device="cuda").view(dt)  # 128 x 128 fp4 values packed
        b = torch.randint(0, 255, (128, 64), dtype=torch.uint8, device="cuda").view(dt)
        sa = torch.ones(128, 8, device="cuda").to(torch.float8_e4m3fn)
        sb = torch.ones(128, 8, device="cuda").to(torch.float8_e4m3fn)
        torch._scaled_mm(a, b.t(), scale_a=sa, scale_b=sb, out_dtype=torch.bfloat16)
        torch.cuda.synchronize()
        return "ok"
    except Exception as e:  # noqa: BLE001
        return f"{type(e).__name__}: {str(e)[:300]}"


def timed_decode(model, steps, graph=False):
    start = 256
    lat = []
    ids = torch.zeros(1, 1, dtype=torch.long, device="cuda")
    pos = torch.zeros(1, dtype=torch.long, device="cuda")
    mask = masks(1, start)
    if graph:
        s = torch.cuda.Stream()
        s.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(s):
            for _ in range(3):
                model.step(ids, pos, mask)
        torch.cuda.current_stream().wait_stream(s)
        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g):
            out = model.step(ids, pos, mask)
    for k in range(steps):
        p = start + k
        pos.fill_(p)
        mask.fill_(float("-inf"))
        mask[..., : p + 1] = 0
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        if graph:
            g.replay()
        else:
            out = model.step(ids, pos, mask)
        torch.cuda.synchronize()
        lat.append((time.perf_counter() - t0) * 1e3)
    lat.sort()
    return {"p50_ms": round(lat[len(lat) // 2], 4), "p99_ms": round(lat[int(len(lat) * 0.99) - 1], 4)}, out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    res = {"gpu": torch.cuda.get_device_name(), "capability": torch.cuda.get_device_capability(), "torch": torch.__version__,
           "fp4_scaled_mm_probe": fp4_probe(), "configs": {}}
    for name, d, layers, heads in CONFIGS:
        m = Model(d, layers, heads)
        r = {"params": m.params()}
        ids = torch.randint(0, V, (1, 256), device="cuda")
        pos = torch.arange(256, device="cuda")
        mk = masks(256, 0)
        for _ in range(3):
            m.step(ids, pos, mk)
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        ref_prefill = m.step(ids, pos, mk)
        torch.cuda.synchronize()
        r["prefill256_ms_bf16"] = round((time.perf_counter() - t0) * 1e3, 3)
        r["bf16_eager"], ref = timed_decode(m, DECODE)
        try:
            r["bf16_cuda_graph"], outg = timed_decode(m, DECODE, graph=True)
            r["bf16_cuda_graph"]["max_abs_logit_diff"] = round(float((outg.float() - ref.float()).abs().max()), 5)
        except Exception as e:  # noqa: BLE001
            r["bf16_cuda_graph"] = {"error": f"{type(e).__name__}: {str(e)[:200]}"}
        try:
            m.linear = fp8_linear_factory(m)
            m.step(ids, pos, mk)
            r["fp8_scaled_mm_eager"], out8 = timed_decode(m, DECODE)
            r["fp8_scaled_mm_eager"]["max_abs_logit_diff"] = round(float((out8.float() - ref.float()).abs().max()), 5)
        except Exception as e:  # noqa: BLE001
            r["fp8_scaled_mm_eager"] = {"error": f"{type(e).__name__}: {str(e)[:200]}"}
        res["configs"][name] = r
        print(name, json.dumps(r), flush=True)
        del m
        torch.cuda.empty_cache()
    json.dump(res, open(a.out, "w"), indent=1)


if __name__ == "__main__":
    main()
