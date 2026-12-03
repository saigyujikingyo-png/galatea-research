"""Can a calibrated transition model recover action value where the direct three-head regressor failed?
Independent synthetic task families, hidden future releases and varying physical response per family.
"""

import argparse
import hashlib
import itertools
import json
import numpy as np
import torch
from torch import nn


class BodyTransitions(nn.Module):
    def __init__(self):
        super().__init__()
        self.effect = nn.Embedding(5, 2)
        self.correction = nn.Sequential(nn.Linear(7, 12), nn.Tanh(), nn.Linear(12, 2))
        nn.init.zeros_(self.effect.weight)
        nn.init.zeros_(self.correction[-1].weight)
        nn.init.zeros_(self.correction[-1].bias)

    def forward(self, body, action):
        one = torch.nn.functional.one_hot(action, 5).float()
        delta = self.effect(action) + 0.12 * self.correction(torch.cat([body, one], -1))
        return (body + delta).clamp(0, 1)


def physical(body, action, scale):
    d = body.new_tensor(
        [
            [0.125, 0.095],
            [0.095, 0.175],
            [-0.19, -0.25],
            [0.03, -0.035],
            [-0.145, -0.17],
        ]
    )[action]
    # Hidden per-family physical variation plus a mild, state-dependent recovery term.
    return (body + d * scale * (1 + 0.10 * (body - 0.5))).clamp(0, 1)


def outcomes(body, first, kind, arrival, deadlines, needs, advance, ceiling):
    n = len(first)
    dev = first.device
    remaining = needs.clone()
    refractory = torch.zeros_like(first)
    burden = torch.zeros(n, device=dev)
    rows = torch.arange(n, device=dev)
    for tick in range(13):
        live = (remaining > 0) & (arrival <= tick) & (tick <= deadlines)
        order = deadlines.masked_fill(~live, 10000).argmin(1)
        idle = torch.where((body >= 0.45).any(1), 2, 3)
        action = (
            first if tick == 0 else torch.where(live.any(1), kind[rows, order], idle)
        )
        action = torch.where(refractory > 0, 4, action)
        matches = live & (kind == action[:, None])
        target = deadlines.masked_fill(~matches, 10000).argmin(1)
        remaining[rows, target] -= matches.any(1).long()
        burden += body.mean(1)
        body = advance(body, action)
        refractory = torch.where(
            refractory > 0, refractory - 1, torch.where(body.amax(1) >= ceiling, 3, 0)
        )
    return torch.stack(
        [
            (remaining[:, 0] == 0).float(),
            (remaining[:, 1:] == 0).float().mean(1),
            burden / 13,
        ],
        -1,
    )


def main(output):
    device = "cuda"
    torch.manual_seed(73591)
    gpu_gen = torch.Generator(device=device).manual_seed(439)
    rng = np.random.default_rng(480011)
    net = BodyTransitions().to(device)
    body = torch.rand(12288, 2, device=device, generator=gpu_gen)
    act = torch.randint(5, (len(body),), device=device, generator=gpu_gen)
    scale = 0.90 + 0.2 * torch.rand(body.shape, device=device, generator=gpu_gen)
    observed = physical(body, act, scale)
    opt = torch.optim.Adam(net.parameters(), lr=0.015)
    for i in range(160):
        ind = torch.randint(len(body), (512,), device=device, generator=gpu_gen)
        pred = net(body[ind], act[ind])
        loss = (pred - observed[ind]).square().mean()
        opt.zero_grad()
        loss.backward()
        opt.step()
    np.savez(
        output / "transition-weights.npz",
        **{
            name: value.detach().cpu().numpy()
            for name, value in net.state_dict().items()
        },
    )
    with torch.no_grad():
        # These visible geometries are disjoint from both previous test and training sets.
        pool = [
            g
            for g in itertools.product(
                range(2), range(1, 9), range(1, 5), range(1, 9), range(1, 5)
            )
            if g[1] > 6 or g[2] > 3 or g[3] > 6 or g[4] > 3
        ]
        G = 256
        geom = np.asarray(pool)[rng.choice(len(pool), G, replace=False)]
        control = np.tile(
            np.array([[0.2, 0.2], [0.2, 0.81], [0.77, 0.2], [0.77, 0.81]]), (G, 1, 1)
        )
        control += rng.uniform(-0.04, 0.04, (G, 1, 2))
        real_scale = rng.uniform(0.9, 1.1, (G, 1, 2))
        critical = rng.uniform(0.976, 0.999, G)
        true_future = np.stack(
            [
                rng.integers(0, 2, G),
                rng.choice([3, 4, 5, 7], G),
                rng.integers(2, 5, G),
                rng.integers(1, 4, G),
            ],
            -1,
        )
        gpu = lambda a, dt: torch.tensor(a, device=device, dtype=dt)

        def batch(bodies, future, true):
            F = future.shape[1]
            shape = (G, F, 4, 4)
            # Axes are family, possible future, observed body and counterfactual first action.
            tile = lambda x: np.broadcast_to(x, shape).reshape(-1)
            ff = lambda i: tile(future[:, :, i, None, None])
            gg = lambda i: tile(geom[:, None, None, None, i])
            start = np.broadcast_to(bodies[:, None, :, None, :], shape + (2,)).reshape(
                -1, 2
            )
            a = np.broadcast_to(np.arange(4), shape).reshape(-1)
            zeros = np.zeros_like(a)
            long = lambda x: gpu(x, torch.long)
            kind = long(np.stack([gg(0), 1 - gg(0), ff(0)], 1))
            due = long(np.stack([gg(1), gg(3), ff(1) + ff(2)], 1))
            needs = long(np.stack([gg(2), gg(4), ff(3)], 1))
            arrival = long(np.stack([zeros, zeros, ff(1)], 1))
            s = gpu(
                np.broadcast_to(real_scale[:, None, :, None, :], shape + (2,)).reshape(
                    -1, 2
                ),
                torch.float,
            )
            limit = (
                gpu(tile(critical[:, None, None, None]), torch.float) if true else 0.988
            )
            advance = (lambda v, a: physical(v, a, s)) if true else net
            return (
                outcomes(
                    gpu(start, torch.float),
                    long(a),
                    kind,
                    arrival,
                    due,
                    needs,
                    advance,
                    limit,
                )
                .reshape(*shape, 3)
                .mean(1)
                .cpu()
                .numpy()
            )

        test = batch(control, true_future[:, None, :], True)
        # One common prospective distribution, sampled before seeing family-specific outcomes.
        bank = np.stack(
            [
                rng.integers(0, 2, 18),
                rng.choice([3, 4, 5, 7], 18),
                rng.integers(2, 5, 18),
                rng.integers(1, 4, 18),
            ],
            -1,
        )
        future = np.broadcast_to(bank[None, :, :], (G, 18, 4))
        shuffle = np.random.default_rng(294).permuted(
            np.tile(np.arange(4), (G, 1)), axis=1
        )
        shuffled = control[np.arange(G)[:, None], shuffle]
        bblind = control.mean(1, keepdims=True).repeat(4, axis=1)
        preds = {
            name: batch(x, future, False)
            for name, x in [
                ("state", control),
                ("blind", bblind),
                ("shuffled", shuffled),
            ]
        }
        # Body at its population mean is an unfair blind comparator for nonlinear exhaustion.
        # Integrate over the four population body states, then choose, with the same 4 x 18 rollouts per family.
        prior = np.broadcast_to(
            np.array([[0.2, 0.2], [0.2, 0.81], [0.77, 0.2], [0.77, 0.81]])[None, :, :],
            (G, 4, 2),
        )
        vals = batch(prior, future, False).mean(axis=1, keepdims=True)
        preds["marginalBody"] = np.repeat(vals, 4, axis=1)
        scores = {}
        gi = np.arange(G)[:, None]
        si = np.arange(4)[None, :]
        for w in [0.0, 0.25]:
            util = lambda x: x[..., 0] + x[..., 1] - w * x[..., 2]
            y = util(test)
            avg = {}
            report = {}
            for name, pred in preds.items():
                sel = util(pred).argmax(-1)
                got = y[gi, si, sel]
                avg[name] = got.mean(1)
                report[name] = {
                    "meanUtility": float(got.mean()),
                    "actions": np.bincount(sel.flatten(), minlength=4).tolist(),
                    "meansForSelectedOutcomes": test[gi, si, sel].mean((0, 1)).tolist(),
                }
            delta = avg["state"] - avg["blind"]
            boot = rng.integers(G, size=(2000, G))
            marginal = avg["state"] - avg["marginalBody"]
            scores[str(w)] = {
                "arms": report,
                "stateMinusMarginal": float(marginal.mean()),
                "stateMinusMarginal95": np.quantile(
                    marginal[boot].mean(1), [0.025, 0.975]
                ).tolist(),
                "stateMinusBlind95": np.quantile(
                    delta[boot].mean(1), [0.025, 0.975]
                ).tolist(),
                "difference": float(delta.mean()),
                "oracleAllInfo": float(y.max(-1).mean()),
                "futureKnownBodyHiddenOracle": float(y.mean(1).max(-1).mean()),
            }
        result = {
            "scope": "synthetic workload controller, learned transition plus explicit deadlines and scheduling",
            "unseenFamilies": G,
            "truthTrials": G * 16,
            "futureDrawsForAllArms": 18,
            "steps": 160,
            "stateObservations": len(body),
            "torch": torch.__version__,
            "gpu": torch.cuda.get_device_name(0),
            "sourceSha256": hashlib.sha256(
                __import__("pathlib").Path(__file__).read_bytes()
            ).hexdigest(),
            "scores": scores,
        }
        with (output / "transition-results.json").open("x") as f:
            json.dump(result, f, allow_nan=False)
        print(json.dumps(scores), flush=True)


if __name__ == "__main__":
    from pathlib import Path

    parser = argparse.ArgumentParser()
    parser.add_argument("output", type=Path)
    main(parser.parse_args().output)
