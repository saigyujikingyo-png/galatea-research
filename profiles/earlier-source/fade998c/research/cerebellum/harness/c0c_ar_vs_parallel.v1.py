#!/usr/bin/env python3
"""Experiment harness (not project code): C0-c, autoregressive rollout vs parallel multi-horizon prediction for the
cerebellum's body forward model (2026-11-02). Same data, split, scaling and byte-token (256-bin) design as C0-b v2.

  parallel  one forward pass predicts the change at +1, +2, +3, +4 and +5 min for all four targets at once, given the
            last 5 min and the planned job class at each of those horizons (efference copy).
  ar        one forward pass predicts the next 10 s frame (all nine channels); the prediction is appended to the
            history and the model is rolled 30 times to reach +5 min, with the planned class at each step.
Both are tiny byte-token transformers trained the same way (8 epochs). Reports MAE relative to persistence at +60 s and
+300 s on held-out time of node A and on node B, the forward passes per prediction, and the wall time per prediction.
usage: c0c_ar_vs_parallel.py --a-dir DIR --b-dir DIR --out RESULT.json [--threads 4]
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
NC = len(B.CLASSES)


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


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--a-dir", required=True)
    ap.add_argument("--b-dir", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--threads", type=int, default=4)
    a = ap.parse_args()
    torch.set_num_threads(a.threads)
    torch.manual_seed(0)
    gA, XA, cA = B.build(a.a_dir, "spark-A")
    gB, XB, cB = B.build(a.b_dir, "spark-B")
    split = int(0.7 * len(XA))
    lo, hi = np.percentile(XA[:split], 0.5, axis=0), np.percentile(XA[:split], 99.5, axis=0) + 1e-6
    tidx = [B.FEATS.index(k) for k in B.TARGETS]
    H = max(HZ)

    def tob(x):
        return np.clip(((x - lo) / (hi - lo) * 255).round(), 0, 255).astype(np.int64)

    def samples(X, cls):
        xs, cur, fut, plan_par, plan_seq = [], [], [], [], []
        for i in range(B.LAGS, len(X) - H):
            xs.append(X[i - B.LAGS:i]); cur.append(X[i - 1]); fut.append(X[i - 1 + 1:i + H])  # frames t+1..t+H
            plan_par.append(np.concatenate([np.eye(NC)[cls[i - 1 + h]] for h in HZ]))
            plan_seq.append(np.eye(NC)[cls[i:i + H]])
        return [np.asarray(v, np.float32) for v in (xs, cur, fut, plan_par, plan_seq)]

    trA = samples(XA[:split], cA[:split])
    teA = samples(XA[split:], cA[split:])
    teB = samples(XB, cB)
    res = {"n": {"train": len(trA[0]), "test_A": len(teA[0]), "test_B": len(teB[0])}, "models": {}}

    # parallel: change at each horizon for the 4 targets, binned
    dpar = np.stack([trA[2][:, h - 1, tidx] - trA[1][:, tidx] for h in HZ], axis=1)  # [N, len(HZ), 4]
    plo, phi = np.percentile(dpar, 0.5, axis=0), np.percentile(dpar, 99.5, axis=0) + 1e-6
    ypar = np.clip(((dpar - plo) / (phi - plo) * 255).round(), 0, 255).astype(np.int64).reshape(len(dpar), -1)
    t0 = time.time()
    par = train(Net(len(B.FEATS), len(HZ) * len(tidx), NC * len(HZ)), torch.tensor(tob(trA[0])), torch.tensor(trA[3]),
                torch.tensor(ypar))
    res["models"]["parallel"] = {"train_s": round(time.time() - t0, 1), "forwards_per_prediction": 1,
                                 "params": sum(p.numel() for p in par.parameters())}
    centers_par = torch.tensor(plo.reshape(-1))[:, None] + torch.arange(256)[None] / 255.0 * torch.tensor((phi - plo).reshape(-1))[:, None]

    # ar: next-frame change for all 9 channels, binned
    dar = trA[2][:, 0, :] - trA[1]
    alo, ahi = np.percentile(dar, 0.5, axis=0), np.percentile(dar, 99.5, axis=0) + 1e-6
    yar = np.clip(((dar - alo) / (ahi - alo) * 255).round(), 0, 255).astype(np.int64)
    t0 = time.time()
    ar = train(Net(len(B.FEATS), len(B.FEATS), NC), torch.tensor(tob(trA[0])), torch.tensor(trA[4][:, 0, :]), torch.tensor(yar))
    res["models"]["ar"] = {"train_s": round(time.time() - t0, 1), "forwards_per_prediction": H,
                           "params": sum(p.numel() for p in ar.parameters())}
    centers_ar = torch.tensor(alo)[:, None] + torch.arange(256)[None] / 255.0 * torch.tensor(ahi - alo)[:, None]

    for name, te in (("A", teA), ("B", teB)):
        truth = {h: te[2][:, h - 1, tidx] for h in HZ}
        persist = te[1][:, tidx]
        base = {h: np.abs(persist - truth[h]).mean(0) for h in HZ}
        with torch.no_grad():
            t0 = time.time()
            prob = torch.softmax(par(torch.tensor(tob(te[0])), torch.tensor(te[3])), dim=-1)
            dp = (prob * centers_par[None].float()).sum(-1).numpy().reshape(len(te[0]), len(HZ), len(tidx))
            t_par = (time.time() - t0) / len(te[0])
            t0 = time.time()
            hist = te[0].copy()
            frames = []
            for k in range(H):
                prob = torch.softmax(ar(torch.tensor(tob(hist)), torch.tensor(te[4][:, k, :])), dim=-1)
                step = (prob * centers_ar[None].float()).sum(-1).numpy()
                nxt = hist[:, -1, :] + step
                frames.append(nxt)
                hist = np.concatenate([hist[:, 1:, :], nxt[:, None, :]], axis=1)
            t_ar = (time.time() - t0) / len(te[0])
        for h_i, h in enumerate(HZ):
            if h * B.STEP not in (60, 300):
                continue
            pp = persist + dp[:, h_i, :]
            pa = frames[h - 1][:, tidx]
            for mname, pred in (("parallel", pp), ("ar", pa)):
                rel = np.abs(pred - truth[h]).mean(0) / base[h]
                res["models"][mname].setdefault(f"rel_mae_{name}", {})[f"+{h * B.STEP}s"] = \
                    {k: round(float(v), 3) for k, v in zip(B.TARGETS, rel)}
        res["models"]["parallel"].setdefault("cpu_ms_per_prediction", {})[name] = round(t_par * 1e3, 4)
        res["models"]["ar"].setdefault("cpu_ms_per_prediction", {})[name] = round(t_ar * 1e3, 4)
    json.dump(res, open(a.out, "w"), indent=1)
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
