"""Factorized action outcomes at a competing-task fork. Synthetic workload, not field reward.
Four candidate counterfactuals share the scene, initial body and subsequent policy.
The released tasks are visible. The later task and all outcomes are hidden from the input.
"""

import hashlib
import itertools
import json
import math
import random
import statistics
import sys
from pathlib import Path

import numpy as np
import torch
from torch import nn


ACTIONS = ("SPEAK", "ACT", "REST", "SILENT")
LEVELS = ((0.18, 0.21), (0.18, 0.83), (0.79, 0.21), (0.79, 0.83))
DYNAMICS = (
    (0.125, 0.095),
    (0.095, 0.175),
    (-0.19, -0.25),
    (0.03, -0.035),
    (-0.145, -0.17),
)


def trajectory(tasks, p, f, first):
    remaining = [t[3] for t in tasks]
    forced = 0
    burden = 0.0
    for step in range(13):
        visible = sorted(
            (
                i
                for i, (_, start, end, _) in enumerate(tasks)
                if remaining[i] and start <= step <= end
            ),
            key=lambda i: (tasks[i][2], i),
        )
        action = (
            4
            if forced
            else first
            if step == 0
            else tasks[visible[0]][0]
            if visible
            else 2
            if p >= 0.45 or f >= 0.45
            else 3
        )
        if action < 2:
            i = next((i for i in visible if tasks[i][0] == action), None)
            if i is not None:
                remaining[i] -= 1
        burden += (p + f) / 2
        dp, df = DYNAMICS[action]
        p = float(np.clip(p + dp, 0, 1))
        f = float(np.clip(f + df, 0, 1))
        if forced:
            forced -= 1
        elif max(p, f) >= 0.99:
            forced = 3
    return [int(remaining[0] == 0), sum(v == 0 for v in remaining[1:]) / 2, burden / 13]


def dataset():
    # Exclude every old training-design case (both early deadlines <=5, third release 2/6).
    # Split on the visible competing-task geometry. Each split has independent future draws.
    rng = random.Random(431910)
    geometries = list(
        itertools.product(range(2), range(1, 7), range(1, 4), range(1, 7), range(1, 4))
    )
    rng.shuffle(geometries)
    X = []
    Y = []
    split = []
    for j, (first, due0, need0, due1, need1) in enumerate(geometries):
        s = 0 if j % 5 < 3 else 1 if j % 5 == 3 else 2
        later = (rng.randrange(2), rng.choice((3, 4, 5, 7)))
        tasks = [
            (first, 0, due0, need0),
            (1 - first, 0, due1, need1),
            (later[0], later[1], later[1] + rng.randrange(2, 5), rng.randrange(1, 4)),
        ]
        for p, f in LEVELS:
            # The future release/units and unique family ID never enter this matrix.
            X.append(
                [float(first), due0 / 6.0, need0 / 3.0, due1 / 6.0, need1 / 3.0, p, f]
            )
            Y.append([trajectory(tasks, p, f, a) for a in range(4)])
            split.append(s)
    return np.array(X, np.float32), np.array(Y, np.float32), np.array(split)


def run(X, Y, split):
    device = "cuda"
    target = torch.tensor(Y, device=device)
    x = torch.tensor(X, device=device)
    ix = torch.as_tensor(split == 0, device=device)
    perm = np.random.default_rng(95013).permuted(
        np.tile(np.arange(4), (len(X) // 4, 1)), axis=1
    )
    shuffled = x.clone()
    shuffled[:, 5:] = x[(np.arange(len(X) // 4)[:, None] * 4 + perm).flatten(), 5:]
    masked = x.clone()
    masked[:, 5:] = x[ix, 5:].mean(0)
    by_arm = {}
    for arm, features in [("current", x), ("masked", masked), ("shuffled", shuffled)]:
        train = features[ix]
        truth = target[ix]
        torch.manual_seed(7381)
        model = nn.Sequential(
            nn.Linear(7, 48), nn.Tanh(), nn.Linear(48, 32), nn.Tanh(), nn.Linear(32, 12)
        ).to(device)
        opt = torch.optim.AdamW(model.parameters(), lr=0.006, weight_decay=0.001)
        for _ in range(410):
            pred = model(train).reshape(-1, 4, 3)
            rank = (pred - pred.mean(1, keepdim=True)) - (
                truth - truth.mean(1, keepdim=True)
            )
            loss = (pred - truth).square().mean() + rank.square().mean()
            opt.zero_grad()
            loss.backward()
            opt.step()
        with torch.no_grad():
            pred = model(features).reshape(-1, 4, 3).cpu().numpy()
        by_arm[arm] = pred
    result = {}
    for part, num in [("development", 1), ("heldOut", 2)]:
        take = split == num
        truth = Y[take]
        groups = len(truth) // 4
        result[part] = {"families": groups, "firstActions": len(truth) * 4}
        for w in (0.0, 0.25):
            actual = truth[:, :, 0] + truth[:, :, 1] - w * truth[:, :, 2]
            oracle = actual.max(1)
            body_blind = actual.reshape(groups, 4, 4).mean(axis=1).max(axis=1)
            rows = {}
            scores = {}
            for name in by_arm:
                p = by_arm[name][take]
                actions = (p[:, :, 0] + p[:, :, 1] - w * p[:, :, 2]).argmax(1)
                rewards = actual[np.arange(len(truth)), actions]
                scores[name] = rewards.reshape(groups, 4).mean(1)
                rows[name] = {
                    "meanUtility": float(rewards.mean()),
                    "regret": float((oracle - rewards).mean()),
                    "meanHeads": truth[np.arange(len(truth)), actions].mean(0).tolist(),
                    "actions": dict(
                        zip(ACTIONS, np.bincount(actions, minlength=4).tolist())
                    ),
                }
            diff = scores["current"] - scores["masked"]
            r = np.random.default_rng(12311)
            bootstrap = diff[r.integers(0, groups, size=(1500, groups))].mean(1)
            result[part][str(w)] = {
                "arms": rows,
                "conditionalOracle": float(oracle.mean()),
                "hiddenBodyOracle": float(body_blind.mean()),
                "pairedCurrentMinusMasked95": np.quantile(
                    bootstrap, [0.025, 0.975]
                ).tolist(),
                "pairedCurrentMinusShuffled": float(
                    (scores["current"] - scores["shuffled"]).mean()
                ),
            }
    return result


def main():
    if not torch.cuda.is_available():
        raise RuntimeError("booked edge GPU required")
    torch.set_num_threads(1)
    X, Y, split = dataset()
    result = {
        "study": "synthetic competing workloads; task geometry is not an observed native field input",
        "sourceSha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        "torch": torch.__version__,
        "device": torch.cuda.get_device_name(0),
        "seeds": {"families": 431910, "fit": 7381, "shuffle": 95013},
        "trainFamilies": int((split == 0).sum() // 4),
        "stepsPerArm": 410,
        "actionCount": int(len(Y) * 4),
        "scores": run(X, Y, split),
    }
    with (Path(sys.argv[1]) / "value-results.json").open("x") as f:
        json.dump(result, f, allow_nan=False)
    print(json.dumps(result["scores"]["heldOut"]), flush=True)


if __name__ == "__main__":
    main()
