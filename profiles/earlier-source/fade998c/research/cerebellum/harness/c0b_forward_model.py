#!/usr/bin/env python3
"""Experiment harness (not project code): C0-b, a forward model of her body (2026-11-02).

Her body is the two DGX Spark (architecture review: interoception = temperature, load, margin). Question: can a tiny
model predict the body's state 1 and 5 minutes ahead from its recent telemetry plus what she is about to do (the
scheduler's planned job class at t+h, an efference copy), better than simple baselines? And does a byte-token
"signal language" model (each channel binned into 256 levels) match continuous regression? Finally, how much does
simulated FP8 / NVFP4 weight quantisation degrade the trained model (the "accurate" half of the FP4 question)?

Data: 1 Hz telemetry already logged on each node (thermal zones, nvidia-smi temp/power/util/clock, MemAvailable, fans,
NIC temps) and scheduler markers, resampled to 10 s. Train: first 70% of node A; test: last 30% of A, and all of B
(cross-node). Targets: GPU temperature, max thermal zone, GPU power, MemAvailable at +60 s and +300 s.
v2 (after a first run where learned models lost to persistence): only the span where every channel has readings,
robust (median/IQR) scaling, and learned models predict the change from the current value. Models: persistence; ridge ARX; first-order RC (temperatures); tiny transformer (continuous); tiny transformer
(256-bin tokens, expected value of the predicted distribution). CPU only. Prints and writes JSON.
usage: c0b_forward_model.py --a-dir DIR --b-dir DIR --out RESULT.json [--threads 4]
"""
import argparse
import bisect
import json
import math
import os
import re
import time

import numpy as np
import torch
import torch.nn as nn

STEP, LAGS, HORIZONS = 10, 30, (6, 30)  # 10 s steps; 5 min of history; +60 s and +300 s
FEATS = ["gpu_temp", "gpu_power", "gpu_util", "gpu_clock", "therm_max", "therm_mean", "mem_avail", "fan", "nic_temp"]
TARGETS = ["gpu_temp", "therm_max", "gpu_power", "mem_avail"]
CLASSES = ["idle", "train", "serve", "memtest", "other"]


def read_series(d, host):
    """Returns {name: (t[], v[])} at native rate."""
    s = {}
    p = os.path.join(d, f"{host}.thermal.log")
    t, mx, mn = [], [], []
    for line in open(p, errors="replace"):
        f = line.split()
        if len(f) >= 3 and not line.startswith("#"):
            try:
                vals = [int(x) / 1000 for x in f[1:]]
                t.append(float(f[0])); mx.append(max(vals)); mn.append(sum(vals) / len(vals))
            except ValueError:
                pass
    s["therm_max"], s["therm_mean"] = (t, mx), (t, mn)
    p = os.path.join(d, f"{host}.gpu.csv")
    t, gt, gp, gu, gc = [], [], [], [], []
    for line in open(p, errors="replace"):
        f = [x.strip() for x in line.split(",")]
        if len(f) >= 5:
            try:
                ts = time.mktime(time.strptime(f[0].split(".")[0], "%Y/%m/%d %H:%M:%S")) - time.timezone
                t.append(ts); gt.append(float(f[1])); gp.append(float(f[2].split()[0])); gu.append(float(f[3].split()[0]))
                gc.append(float(f[4].split()[0]))
            except (ValueError, IndexError):
                pass
    s["gpu_temp"], s["gpu_power"], s["gpu_util"], s["gpu_clock"] = (t, gt), (t, gp), (t, gu), (t, gc)
    t, m = [], []
    for line in open(os.path.join(d, f"{host}.memavail.log"), errors="replace"):
        f = line.split()
        if len(f) == 2:
            try:
                t.append(float(f[0])); m.append(float(f[1]))
            except ValueError:
                pass
    s["mem_avail"] = (t, m)
    t, fan, nic = [], [], []
    p = os.path.join(d, f"{host}.fan.log")
    if os.path.exists(p):
        for line in open(p, errors="replace"):
            f = line.split()
            if len(f) >= 4 and not line.startswith("#"):
                try:
                    t.append(float(f[0])); fan.append((float(f[1]) + float(f[2])) / 2); nic.append(max(float(x) for x in f[3:]) / 1000)
                except ValueError:
                    pass
    s["fan"], s["nic_temp"] = (t, fan), (t, nic)
    return s


def job_classes(d, host):
    """Intervals of scheduler jobs from SCHED_start / SCHED_end markers -> [(t0, t1, class)]."""
    starts, out = {}, []
    for line in open(os.path.join(d, f"{host}.markers.log"), errors="replace"):
        f = line.split()
        if len(f) >= 3 and f[1] in ("SCHED_start", "SCHED_end", "SCHED_lost"):
            t, job = float(f[0]), f[2]
            if f[1] == "SCHED_start":
                starts[job] = t
            elif job in starts:
                j = job.lower()
                c = "train" if "train" in j else "memtest" if "memtest" in j else "serve" if re.search(r"eval|reg_|exp8|exp4b|think|anchor|serve|pilot", j) else "other"
                out.append((starts.pop(job), t, c))
    now = time.time()
    for job, t0 in starts.items():  # still running
        out.append((t0, now, "train" if "train" in job.lower() else "serve"))
    return sorted(out)


def resample(series, grid):
    t, v = series
    if not t:
        return np.full(len(grid), np.nan)
    order = np.argsort(t)
    t, v = np.asarray(t)[order], np.asarray(v)[order]
    idx = np.searchsorted(t, grid, side="right") - 1
    out = np.where(idx >= 0, v[np.clip(idx, 0, len(v) - 1)], np.nan)
    stale = np.where(idx >= 0, grid - t[np.clip(idx, 0, len(t) - 1)], np.inf)
    out[stale > 60] = np.nan  # no reading within the last minute
    return out


def build(d, host):
    s = read_series(d, host)
    keys = [k for k in FEATS if s[k][0]]
    t0 = max(min(s[k][0]) for k in keys)  # v2: only the span where every logged channel has readings
    t1 = min(max(s[k][0]) for k in keys)
    grid = np.arange(math.ceil(t0), math.floor(t1), STEP, dtype=float)
    X = np.stack([resample(s[k], grid) for k in FEATS], axis=1)
    for j, k in enumerate(FEATS):  # channels without data at all (fan log starts later) -> fill with the median
        col = X[:, j]
        if np.isnan(col).all():
            col[:] = 0.0
        else:
            col[np.isnan(col)] = np.nanmedian(col)
    jobs = job_classes(d, host)
    cls = np.zeros(len(grid), dtype=int)
    starts = [a for a, _, _ in jobs]
    for i, g in enumerate(grid):
        k = bisect.bisect_right(starts, g) - 1
        while k >= 0:
            a, b, c = jobs[k]
            if a <= g <= b:
                cls[i] = CLASSES.index(c)
                break
            k -= 1
            if k >= 0 and g - jobs[k][1] > 86400:
                break
    return grid, X, cls


def windows(X, cls, h):
    """Inputs: LAGS x F history + one-hot planned class at t+h; targets at t+h."""
    tidx = [FEATS.index(k) for k in TARGETS]
    xs, ps, ys, cur = [], [], [], []
    for i in range(LAGS, len(X) - h):
        xs.append(X[i - LAGS:i]); ps.append(np.eye(len(CLASSES))[cls[i + h - 1]]); ys.append(X[i + h - 1, tidx]); cur.append(X[i - 1, tidx])
    return np.asarray(xs, np.float32), np.asarray(ps, np.float32), np.asarray(ys, np.float32), np.asarray(cur, np.float32)


class TinyTF(nn.Module):
    def __init__(self, f, out, d=64, layers=2, heads=4, binned=False, bins=256):
        super().__init__()
        self.binned, self.f, self.out, self.bins = binned, f, out, bins
        self.inp = nn.Embedding(bins * f, d) if binned else nn.Linear(f, d)
        self.plan = nn.Linear(len(CLASSES), d)
        self.pos = nn.Parameter(torch.zeros(LAGS + 1, d))
        enc = nn.TransformerEncoderLayer(d, heads, 4 * d, dropout=0.0, batch_first=True, norm_first=True)
        self.tf = nn.TransformerEncoder(enc, layers)
        self.head = nn.Linear(d, out * bins if binned else out)

    def forward(self, x, p):
        if self.binned:  # x: [B, LAGS, F] int bins -> sum of per-channel embeddings
            off = torch.arange(self.f, device=x.device) * self.bins
            h = self.inp(x + off).sum(dim=2)
        else:
            h = self.inp(x)
        h = torch.cat([h, self.plan(p).unsqueeze(1)], dim=1) + self.pos
        h = self.tf(h)[:, -1]
        y = self.head(h)
        return y.view(-1, self.out, self.bins) if self.binned else y


def fit_torch(model, data, epochs, lr, binned, ybins=None):
    xs, ps, ys = data
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    n = len(xs)
    for ep in range(epochs):
        perm = torch.randperm(n)
        for b in range(0, n, 256):
            idx = perm[b:b + 256]
            out = model(xs[idx], ps[idx])
            loss = nn.functional.cross_entropy(out.reshape(-1, out.shape[-1]), ybins[idx].reshape(-1)) if binned \
                else nn.functional.smooth_l1_loss(out, ys[idx])
            opt.zero_grad(); loss.backward(); opt.step()
    return model


def fake_quant_(model, kind):
    """Simulated weight quantisation of every Linear/Embedding weight (activations untouched)."""
    with torch.no_grad():
        for _, w in model.named_parameters():  # every 2-D weight, attention in_proj included
            if w.dim() != 2:
                continue
            if True:
                if kind == "fp8":
                    s = w.abs().max() / 448.0 + 1e-12
                    w.copy_((w / s).to(torch.float8_e4m3fn).to(torch.float32) * s)
                elif kind == "nvfp4":  # e2m1 values with one FP8(e4m3) scale per block of 16 along the input dim
                    grid = torch.tensor([0, 0.5, 1, 1.5, 2, 3, 4, 6], dtype=torch.float32)
                    rows, cols = w.shape
                    pad = (-cols) % 16
                    ww = torch.nn.functional.pad(w, (0, pad)).view(rows, -1, 16)
                    amax = ww.abs().amax(dim=-1, keepdim=True)
                    scale = (amax / 6.0).clamp(min=1e-12).to(torch.float8_e4m3fn).to(torch.float32)
                    q = ww / scale
                    mag = q.abs().unsqueeze(-1)
                    nearest = grid[(mag - grid).abs().argmin(dim=-1)]
                    deq = (torch.sign(q) * nearest * scale).view(rows, -1)[:, :cols]
                    w.copy_(deq)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--a-dir", required=True)
    ap.add_argument("--b-dir", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--threads", type=int, default=4)
    a = ap.parse_args()
    torch.set_num_threads(a.threads)
    torch.manual_seed(0)
    np.random.seed(0)
    gA, XA, cA = build(a.a_dir, "spark-A")
    gB, XB, cB = build(a.b_dir, "spark-B")
    res = {"steps": {"A": len(gA), "B": len(gB)}, "span_h": {"A": round((gA[-1] - gA[0]) / 3600, 1), "B": round((gB[-1] - gB[0]) / 3600, 1)},
           "class_share_A": {c: round(float((cA == i).mean()), 3) for i, c in enumerate(CLASSES)}, "horizons": {}}
    split = int(0.7 * len(XA))
    mu = np.median(XA[:split], axis=0)
    sd = np.maximum(np.percentile(XA[:split], 75, axis=0) - np.percentile(XA[:split], 25, axis=0), 0.05 * (np.abs(mu) + 1.0))
    lo, hi = np.percentile(XA[:split], 0.5, axis=0), np.percentile(XA[:split], 99.5, axis=0) + 1e-6
    tidx = [FEATS.index(k) for k in TARGETS]

    def tobins(x):
        return np.clip(((x - lo) / (hi - lo) * 255).round(), 0, 255).astype(np.int64)

    for h in HORIZONS:
        tr = windows(XA[:split], cA[:split], h)
        teA = windows(XA[split:], cA[split:], h)
        teB = windows(XB, cB, h)
        out = {"n_train": len(tr[0]), "n_test_A": len(teA[0]), "n_test_B": len(teB[0]), "mae": {}}

        def mae(pred, ys):
            return {k: round(float(np.abs(pred[:, j] - ys[:, j]).mean()), 3) for j, k in enumerate(TARGETS)}

        for name, te in (("A", teA), ("B", teB)):
            out["mae"].setdefault("persistence", {})[name] = mae(te[3], te[2])
        # ridge ARX on normalised lags + planned class
        def feat(w):
            return np.concatenate([((w[0] - mu) / sd).reshape(len(w[0]), -1), w[1]], axis=1)
        Ftr = feat(tr)
        lam = 10.0
        W = np.linalg.solve(Ftr.T @ Ftr + lam * np.eye(Ftr.shape[1]), Ftr.T @ ((tr[2] - tr[3]) / sd[tidx]))
        for name, te in (("A", teA), ("B", teB)):  # v2: residual target (change from the current value)
            out["mae"].setdefault("ridge_arx", {})[name] = mae(te[3] + feat(te) @ W * sd[tidx], te[2])
        # first-order RC for the two temperatures, driven by current power: T' = T_inf + (T - T_inf) e^(-h dt / tau)
        rc = {}
        for k in ("gpu_temp", "therm_max"):
            j, jp = FEATS.index(k), FEATS.index("gpu_power")
            T, P = XA[:split, j], XA[:split, jp]
            best = None
            for tau in (30, 60, 120, 180, 300, 600):
                a_ = math.exp(-h * STEP / tau)
                Tn = T[h:]
                A_ = np.stack([np.ones_like(Tn), P[:-h]], 1) * (1 - a_)
                c, *_ = np.linalg.lstsq(A_, Tn - a_ * T[:-h], rcond=None)
                err = np.abs(A_ @ c + a_ * T[:-h] - Tn).mean()
                if best is None or err < best[0]:
                    best = (err, tau, c)
            rc[k] = {"tau_s": best[1], "T_amb": round(float(best[2][0]), 2), "K_C_per_W": round(float(best[2][1]), 4)}
            for name, te in (("A", teA), ("B", teB)):
                a_ = math.exp(-h * STEP / best[1])
                pred = a_ * te[3][:, TARGETS.index(k)] + (1 - a_) * (best[2][0] + best[2][1] * te[0][:, -1, jp])
                out["mae"].setdefault("rc_first_order", {}).setdefault(name, {})[k] = round(float(np.abs(pred - te[2][:, TARGETS.index(k)]).mean()), 3)
        out["rc_params"] = rc
        # tiny transformers
        tt = lambda w: (torch.tensor(np.clip((w[0] - mu) / sd, -20, 20).astype(np.float32)), torch.tensor(w[1]),  # noqa: E731
                        torch.tensor(((w[2] - w[3]) / sd[tidx]).astype(np.float32)))  # v2: residual target
        Xt, Pt, Yt = tt(tr)
        t0 = time.time()
        cont = fit_torch(TinyTF(len(FEATS), len(TARGETS)), (Xt, Pt, Yt), epochs=8, lr=2e-3, binned=False)
        out["train_s_continuous"] = round(time.time() - t0, 1)
        cont.eval()
        for name, te in (("A", teA), ("B", teB)):
            x, p, _ = tt(te)
            with torch.no_grad():
                pred = te[3] + cont(x, p).numpy() * sd[tidx]
            out["mae"].setdefault("tiny_tf_continuous", {})[name] = mae(pred, te[2])
        dlo = np.percentile(tr[2] - tr[3], 0.5, axis=0)
        dhi = np.percentile(tr[2] - tr[3], 99.5, axis=0) + 1e-6
        yb = torch.tensor(np.clip(((tr[2] - tr[3] - dlo) / (dhi - dlo) * 255).round(), 0, 255).astype(np.int64))  # v2: binned change
        Xb = torch.tensor(tobins(tr[0]))
        t0 = time.time()
        byte = fit_torch(TinyTF(len(FEATS), len(TARGETS), binned=True), (Xb, torch.tensor(tr[1]), None), epochs=8, lr=2e-3,
                         binned=True, ybins=yb)
        out["train_s_bytes"] = round(time.time() - t0, 1)
        out["params"] = {"continuous": sum(p.numel() for p in cont.parameters()), "bytes": sum(p.numel() for p in byte.parameters())}
        centers = torch.tensor(dlo).unsqueeze(1) + (torch.arange(256).unsqueeze(0) / 255.0) * torch.tensor(dhi - dlo).unsqueeze(1)

        def byte_pred(model, te):
            with torch.no_grad():
                prob = torch.softmax(model(torch.tensor(tobins(te[0])), torch.tensor(te[1])), dim=-1)
                return te[3] + (prob * centers.unsqueeze(0).float()).sum(-1).numpy()
        byte.eval()
        state = {k: v.clone() for k, v in byte.state_dict().items()}
        for q in ("bf16_reference", "fp8_e4m3", "nvfp4_emulated"):
            byte.load_state_dict(state)
            if q == "fp8_e4m3":
                fake_quant_(byte, "fp8")
            elif q == "nvfp4_emulated":
                fake_quant_(byte, "nvfp4")
            for name, te in (("A", teA), ("B", teB)):
                out["mae"].setdefault(f"tiny_tf_bytes[{q}]", {})[name] = mae(byte_pred(byte, te), te[2])
        cstate = {k: v.clone() for k, v in cont.state_dict().items()}
        for q in ("fp8", "nvfp4"):
            cont.load_state_dict(cstate)
            fake_quant_(cont, q)
            x, p, _ = tt(teA)
            with torch.no_grad():
                pred = teA[3] + cont(x, p).numpy() * sd[tidx]
            out["mae"].setdefault(f"tiny_tf_continuous[{q}]", {})["A"] = mae(pred, teA[2])
        res["horizons"][f"+{h * STEP}s"] = out
        print(f"+{h * STEP}s", json.dumps(out["mae"], ensure_ascii=False), flush=True)
    json.dump(res, open(a.out, "w"), indent=1)


if __name__ == "__main__":
    main()
