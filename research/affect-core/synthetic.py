"""Original bounded numerical trajectories. No text, corpus, API, or real records."""
from __future__ import annotations

import math
import random

from protocol import SCHEMA, SEED, canonical, digest, event_input, require, write_bytes


def rng_for(*parts):
    return random.Random(int(digest(canonical([SEED, *parts]))[:16], 16))


def clip(value, low=0.0, high=1.0):
    return max(low, min(high, value))


def trajectory(profile, family, replica, length):
    # One coefficient/phase family owns every window and replica, in one split only.
    family_rng = rng_for(profile, "family", family)
    rng = rng_for(profile, "trajectory", family, replica)
    phase = family_rng.uniform(-math.pi, math.pi)
    period = family_rng.uniform(10, 24)
    persistence = family_rng.uniform(0.72, 0.92)
    amplitude = family_rng.uniform(0.4, 0.85)
    mode = family % 6
    fast, slow, valence = 0.2, 0.2, amplitude * math.sin(phase)
    events = []
    root = f"{profile}/family-{family:03d}/trajectory-{replica:02d}"
    for step in range(length):
        elapsed = 0 if step == 0 else rng.choice((7600, 15000, 30000, 60000))
        if step > 0 and step % 17 == 0:
            elapsed = 3600000 if mode == 5 else 120000
        wave = math.sin(phase + 2 * math.pi * step / period)
        drive = (0.3 if mode == 0 else 0.6 if mode == 1 else
                 0.6 * float(step % 12 < 4) if mode == 2 else
                 0.35 + 0.3 * wave if mode == 3 else
                 0.6 * float(step % 2 == 0) if mode == 4 else 0.15)
        quiet = float(elapsed >= 120000)
        novelty = clip(0.25 + abs(wave) * 0.5 + rng.uniform(-0.08, 0.08))
        fast = clip(0.2 + (fast - 0.2) * math.exp(-elapsed / 20000) + 0.18 * drive)
        slow = clip(0.1 + (slow - 0.1) * math.exp(-elapsed / 300000) + 0.10 * drive)
        valence = clip(persistence * valence + (1 - persistence) * amplitude * wave, -1, 1)
        engaged = float(rng.random() < clip(0.5 + 0.3 * valence - 0.25 * slow))
        declined = float(not engaged and rng.random() < clip(0.15 + 0.3 * slow))
        coverage = float(step % 4 != 0)
        values = [fast, slow, engaged, declined, (step % 5) / 4, valence, coverage,
                  min(1.0, 7600 / max(7600, elapsed)), novelty, drive, quiet,
                  clip(0.6 * valence + rng.uniform(-0.1, 0.1), -1, 1),
                  clip(0.15 + 0.5 * novelty + 0.1 * (1 - coverage)),
                  clip(0.2 + 0.5 * drive), clip(0.8 - 0.4 * novelty), clip(0.15 + 0.4 * slow)]
        mask = [rng.random() > (0.35 if i in (1, 5, 11) else 0.12) for i in range(16)]
        # A repeated missing-current bridge forces historical prediction opportunities.
        if step % 16 in (13, 14):
            for index in (1, 5, 11):
                mask[index] = False
        for index in (7, 8, 9, 10):
            mask[index] = True
        ages = [rng.choice((0, 1000, 5000)) if known else 0 for known in mask]
        event = {"eventId": f"{root}/event-{step:03d}", "rootId": root, "channel": "synthetic",
                 "elapsedMs": elapsed, "values": [v if k else 0.0 for v, k in zip(values, mask)],
                 "mask": mask, "ageMs": ages}
        event_input(event)
        events.append(event)
    return {"featureSchema": SCHEMA, "origin": "ORIGINAL_SYNTHETIC", "familyId": f"{profile}/family-{family:03d}",
            "trajectoryId": root, "events": events}


def dataset(plan, split):
    require(split in ("train", "dev", "sealed"), "SPLIT_INVALID")
    families = plan["families"]
    flat = sum(families.values(), [])
    require(len(flat) == len(set(flat)), "FAMILY_OVERLAP")
    return [trajectory(plan["profile"], family, replica, plan["eventsPerTrajectory"])
            for family in families[split] for replica in range(plan["trajectoriesPerFamily"])]


def save_dataset(path, rows):
    raw = b"".join(canonical(row) + b"\n" for row in rows)
    write_bytes(path, raw)
    return {"sha256": digest(raw), "trajectories": len(rows),
            "events": sum(len(row["events"]) for row in rows),
            "families": sorted({row["familyId"] for row in rows})}


def history_pair():
    """A prespecified diagnostic family; never a sealed quality-training loop.

    Both ends have identical 48 inputs and elapsed. Only earlier signed history
    differs. The constructed next observation is memory.valence +/- 0.65.
    """
    pair = []
    for sign in (1, -1):
        events = []
        for step in range(9):
            values, mask = [0.0] * 16, [False] * 16
            for index, value in ((7, 0.5), (8, 0.2), (9, 0.3), (10, 0.0)):
                values[index], mask[index] = value, True
            if step < 8:
                values[5], mask[5] = sign * 0.65, True
            events.append({"elapsedMs": 7600, "values": values, "mask": mask, "ageMs": [0] * 16})
        pair.append(events)
    require(event_input(pair[0][-1]) == event_input(pair[1][-1]), "PAIR_CURRENT_LEAK")
    return pair
