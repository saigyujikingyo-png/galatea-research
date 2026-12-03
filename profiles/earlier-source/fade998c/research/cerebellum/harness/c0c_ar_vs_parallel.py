#!/usr/bin/env python3
"""Experiment harness (not project code): C0-c v2, rolled (autoregressive) vs parallel (direct) prediction for the
cerebellum's body forward model (2026-11-02). Same data, split, input binning and byte-token (256-bin) design as C0-b v2.

  direct  one model per horizon, as in C0-b: one forward pass predicts the change at +60 s (or +300 s) of the four
          targets, given the last 5 min and the planned job class at that horizon (efference copy).
  joint   one model, one forward pass, predicts the change at +1, +2, +3, +4 and +5 min of the four targets at once.
  chunk   one forward pass predicts the next 1 min (six 10 s frames, all nine channels); the frames are appended to the
          history and the model is rolled 5 times to reach +5 min.
  ar      one forward pass predicts the next 10 s frame (all nine channels), rolled 30 times.
All are tiny byte-token transformers trained the same way (8 epochs; teacher forcing for the rolled arms), over several
seeds. Reports at +60 s and +300 s, on held-out time of node A and on node B: MAE relative to persistence; shrinkage =
mean |predicted change| / mean |true change| (below 1: the model says the body changes less than it does); forward
passes needed to reach +300 s; CPU time per prediction (batched; direct runs both horizon models).
v1 (one seed, joint vs ar only) is c0c_ar_vs_parallel.v1.py, result c0c.json.
usage: c0c_ar_vs_parallel.py --a-dir DIR --b-dir DIR --out RESULT.json [--seeds 0,1,2] [--threads 4]
"""
import argparse
import json
import os
import sys
import time

import numpy as np
import torch
import torch.nn as nn

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import c0b_forward_model as B  # noqa: E402

HZ = [6, 12, 18, 24, 30]  # +1..+5 min in 10 s steps
REPORT = (6, 30)  # +60 s and +300 s
CHUNK = 6  # 1 min
NC = len(B.CLASSES)
F = len(B.FEATS)


class Net(nn.Module):
    def __init__(self, f, out, plan_dim, d=64, layers=2, heads=4, bins=256):
        super().__init__()
        self.f, self.out, self.bins = f, out, bins
        self.inp = nn.Embedding(bins * f, d)
        self.plan = nn.Linear(plan_dim, d)
        self.pos = nn.Parameter(torch.zeros(B.LAGS + 1, d))
        enc = nn.TransformerEncoderLayer(d, heads, 4 * d, dropout=0.0, batch_first=True, norm_first=True)
        self.tf = nn.TransformerEncoder(enc, layers, enable_nested_tensor=False)
        self.head = nn.Linear(d, out * bins)

    def forward(self, xb, p):
        off = torch.arange(self.f, device=xb.device) * self.bins
        h = self.inp(xb + off).sum(dim=2)
        h = torch.cat([h, self.plan(p).unsqueeze(1)], dim=1) + self.pos
        return self.head(self.tf(h)[:, -1]).view(-1, self.out, self.bins)


def train(net, xb, p, yb, epochs=8, lr=2e-3):
    opt = torch.optim.AdamW(net.parameters(), lr=lr, weight_decay=1e-4)
    n = len(xb)
    for _ in range(epochs):
        perm = torch.randperm(n)
        for s in range(0, n, 256):
            i = perm[s:s + 256]
            out = net(xb[i], p[i])
            loss = nn.functional.cross_entropy(out.reshape(-1, net.bins), yb[i].reshape(-1))
            opt.zero_grad(); loss.backward(); opt.step()
    net.eval()
    return net


def binner(d):
    """Bins a change array [N, ...] into 256 levels per output; returns targets [N, outputs] and bin centres."""
    lo, hi = np.percentile(d, 0.5, axis=0), np.percentile(d, 99.5, axis=0) + 1e-6
    y = np.clip(((d - lo) / (hi - lo) * 255).round(), 0, 255).astype(np.int64).reshape(len(d), -1)
    lo_t, span = torch.tensor(lo.reshape(-1)), torch.tensor((hi - lo).reshape(-1))
    return y, (lo_t[:, None] + torch.arange(256)[None] / 255.0 * span[:, None]).float()


def decode(net, x, p, centres):
    """Expected value of each output's 256-way distribution."""
    with torch.no_grad():
        return (torch.softmax(net(x, p), dim=-1) * centres[None]).sum(-1).numpy()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--a-dir", required=True)
    ap.add_argument("--b-dir", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--seeds", default="0,1,2")
    ap.add_argument("--threads", type=int, default=4)
    a = ap.parse_args()
    torch.set_num_threads(a.threads)
    seeds = [int(s) for s in a.seeds.split(",")]
    _, XA, cA = B.build(a.a_dir, "spark-A")
    _, XB, cB = B.build(a.b_dir, "spark-B")
    split = int(0.7 * len(XA))
    lo, hi = np.percentile(XA[:split], 0.5, axis=0), np.percentile(XA[:split], 99.5, axis=0) + 1e-6
    tidx = [B.FEATS.index(k) for k in B.TARGETS]
    H = max(HZ)
    hz_idx = [h - 1 for h in HZ]

    def tob(x):
        return torch.tensor(np.clip(((x - lo) / (hi - lo) * 255).round(), 0, 255).astype(np.int64))

    def samples(X, cls):
        """history [N, LAGS, F]; current frame t [N, F]; frames t+1..t+H [N, H, F]; one-hot planned class at t+1..t+H."""
        xs, cur, fut, plan = [], [], [], []
        for i in range(B.LAGS, len(X) - H):
            xs.append(X[i - B.LAGS:i]); cur.append(X[i - 1]); fut.append(X[i:i + H]); plan.append(np.eye(NC)[cls[i:i + H]])
        return [np.asarray(v, np.float32) for v in (xs, cur, fut, plan)]

    tr, teA, teB = samples(XA[:split], cA[:split]), samples(XA[split:], cA[split:]), samples(XB, cB)
    xtr, cur_t = tob(tr[0]), tr[1][:, tidx]

    def plan(te, idx):
        return torch.tensor(te[3][:, idx, :].reshape(len(te[3]), -1))

    def fit(out, plan_dim, p, d):
        y, centres = binner(d)
        return train(Net(F, out, plan_dim), xtr, p, torch.tensor(y)), centres

    def direct():
        models = {h: fit(len(tidx), NC, plan(tr, [h - 1]), tr[2][:, h - 1, tidx] - cur_t) for h in REPORT}

        def pred(te):
            x = tob(te[0])
            return {h: te[1][:, tidx] + decode(m, x, plan(te, [h - 1]), c) for h, (m, c) in models.items()}
        return pred, list(models.values())

    def joint():
        m, c = fit(len(HZ) * len(tidx), NC * len(HZ), plan(tr, hz_idx), tr[2][:, hz_idx][:, :, tidx] - cur_t[:, None, :])

        def pred(te):
            d = decode(m, tob(te[0]), plan(te, hz_idx), c).reshape(len(te[0]), len(HZ), len(tidx))
            return {h: te[1][:, tidx] + d[:, HZ.index(h)] for h in REPORT}
        return pred, [(m, c)]

    def rolled(step):
        def build():
            m, c = fit(step * F, NC * step, plan(tr, list(range(step))), tr[2][:, :step, :] - tr[1][:, None, :])

            def pred(te):
                hist, frames = te[0].copy(), []
                for k in range(0, H, step):
                    d = decode(m, tob(hist), plan(te, list(range(k, k + step))), c).reshape(len(hist), step, F)
                    nxt = hist[:, -1:, :] + d
                    frames.append(nxt)
                    hist = np.concatenate([hist[:, step:, :], nxt], axis=1)
                frames = np.concatenate(frames, axis=1)
                return {h: frames[:, h - 1, tidx] for h in REPORT}
            return pred, [(m, c)]
        return build

    arms = {"direct": (direct, 1), "joint": (joint, 1), "chunk": (rolled(CHUNK), H // CHUNK), "ar": (rolled(1), H)}
    keys = [f"+{h * B.STEP}s" for h in REPORT]
    res = {"n": {"train": len(tr[0]), "test_A": len(teA[0]), "test_B": len(teB[0])}, "seeds": seeds,
           "per_seed": {}, "summary": {}}
    for seed in seeds:
        for name, (build, fwd) in arms.items():
            torch.manual_seed(seed)
            t0 = time.time()
            pred, models = build()
            r = {"train_s": round(time.time() - t0, 1), "forwards_to_300s": fwd,
                 "params": sum(p.numel() for m, _ in models for p in m.parameters())}
            for tname, te in (("A", teA), ("B", teB)):
                t0 = time.time()
                out = pred(te)
                r.setdefault("cpu_ms_per_prediction", {})[tname] = round((time.time() - t0) / len(te[0]) * 1e3, 4)
                cur = te[1][:, tidx]
                for h, key in zip(REPORT, keys):
                    truth = te[2][:, h - 1, tidx]
                    move = np.abs(truth - cur).mean(0)  # = persistence MAE
                    r.setdefault(f"rel_mae_{tname}", {})[key] = dict(zip(B.TARGETS, (np.abs(out[h] - truth).mean(0) / move).round(3).tolist()))
                    r.setdefault(f"shrink_{tname}", {})[key] = dict(zip(B.TARGETS, (np.abs(out[h] - cur).mean(0) / move).round(3).tolist()))
            res["per_seed"].setdefault(str(seed), {})[name] = r
            print(seed, name, json.dumps(r), flush=True)
    for name, (_, fwd) in arms.items():
        s = res["summary"][name] = {"forwards_to_300s": fwd}
        for metric in ("rel_mae_A", "rel_mae_B", "shrink_A", "shrink_B"):
            for key in keys:
                v = np.array([[res["per_seed"][str(sd)][name][metric][key][k] for k in B.TARGETS] for sd in seeds])
                s.setdefault(metric, {})[key] = {k: [round(float(m), 3), round(float(e), 3)] for k, m, e in zip(B.TARGETS, v.mean(0), v.std(0))}
        s["cpu_ms_per_prediction"] = {t: round(float(np.mean([res["per_seed"][str(sd)][name]["cpu_ms_per_prediction"][t] for sd in seeds])), 4)
                                      for t in ("A", "B")}
    json.dump(res, open(a.out, "w"), indent=1)
    print(json.dumps(res["summary"], indent=1))


if __name__ == "__main__":
    main()
