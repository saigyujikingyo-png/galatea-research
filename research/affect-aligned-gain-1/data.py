"""Public analytical fixtures with real sample clocks, not arrival-clock ages."""
from __future__ import annotations

from functools import lru_cache
import hashlib
import importlib.util
from pathlib import Path
import random

NAMESPACE = "AFF-ALIGNED-GAIN-1"
VIEWS = ("fresh", "cache", "async_mixed", "delayed_new", "noisy_async", "noisy_delayed")
QUIET_ANCHORS = (15, 37, 59, 81, 95)
QUIET_HORIZONS = (5, 15, 30)
FAMILIES = {"train": tuple(range(13000, 13012)), "dev": tuple(range(13100, 13106)),
            "test": tuple(range(13200, 13212))}
REPLICAS = (0, 1)
EVENTS, BURN_IN, STEP_SECONDS = 96, 8, 5
BINARY, SIGNED = (2, 3, 10), (5, 11)
CONTINUOUS = tuple(i for i in range(16) if i not in BINARY)

_path = Path(__file__).resolve().parents[1] / "affect-dynamics-20261105/data.py"
_spec = importlib.util.spec_from_file_location("fresh_physical_equations", _path)
_eq = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_eq)


def rng(domain, *identity):
    raw = "|".join((NAMESPACE, domain, *(str(v) for v in identity)))
    return random.Random(int(hashlib.sha256(raw.encode("ascii")).hexdigest(), 16))


@lru_cache(maxsize=None)
def parameters(family):
    r = rng("physical-family", family)
    return {"tau": tuple(r.uniform(a, b) for a, b in ((4, 12), (90, 300), (30, 90), (10, 30))),
            "initial": tuple(r.uniform(.15, .35) for _ in range(4)),
            "low": r.uniform(.1, .25), "high": r.uniform(.75, .9),
            "phase": r.randrange(4), "archetype": family % 6}


def control(family, seconds):
    p = parameters(family)
    if seconds < 40:
        return (.8, .5, .8)
    t, kind = seconds - 40, p["archetype"]
    if kind == 0:
        d = p["high"] if t < 80 else p["low"]
    elif kind == 1:
        d = (p["low"], p["high"])[int(t // 80) % 2]
    elif kind == 2:
        d = (p["low"], p["high"])[int(t // 20) % 2]
    elif kind == 3:
        d = p["low"] + (p["high"] - p["low"]) * (int(t // 40) % 5) / 4
    elif kind == 4:
        d = p["high"] if t < 160 else p["low"]
    else:
        d = (p["low"], p["high"])[int(t // 120) % 2]
    return (d, (.2, .5, .8)[(int(t // 80) + p["phase"]) % 3],
            (.2, .8)[(int(t // 40) + p["phase"]) % 2])


@lru_cache(maxsize=None)
def truth(family, seconds):
    """Exact piecewise ODE; all control boundaries lie on the 20 second grid."""
    p = parameters(family)
    state, previous = p["initial"], 0
    while previous < seconds:
        end = min(seconds, (int(previous // 20) + 1) * 20)
        state = _eq.advance(state, control(family, previous), p["tau"], end - previous)
        previous = end
    return _eq.feature_means(state, control(family, seconds))


def control_changes(family, now, horizon):
    before = control(family, now)
    boundaries = range((int(now // 20) + 1) * 20, int(now + horizon) + 1, 20)
    return any(control(family, t) != before for t in boundaries)


def observed_value(family, replica, slot, sampled_at, noisy):
    mean = truth(family, sampled_at)[slot]
    if slot in BINARY:
        value = float(rng("sample", family, replica, slot, sampled_at).random() < mean)
    else:
        value = mean
        if noisy:
            amplitude = (.02, .08)[(int(sampled_at // 80) + family) % 2]
            # Exact zero-mean additive noise; never clip or rescale using truth.
            if not amplitude <= mean <= 1 - amplitude:
                raise ValueError("REGISTERED_NOISE_MARGIN_VIOLATED")
            value += rng("continuous-noise", family, replica, slot, sampled_at).uniform(-amplitude, amplitude)
    return 2 * value - 1 if slot in SIGNED else value


def delayed_arrival(family, slot, index):
    if (slot + family) % 2:
        delay = (1, 2, 4)[(slot + family) % 3]
        source = index - delay
        return source * STEP_SECONDS if source >= BURN_IN else None
    # Sources 8,10,12,14,... arrive at 12,11,16,15,... respectively.
    # Each sample is delivered exactly once; alternating 4/1-tick delay swaps
    # pairs without two arrivals in the same channel/event.
    sources = []
    for delay in (4, 1):
        source = index - delay
        if source >= BURN_IN and (source - BURN_IN) % 2 == 0:
            k = (source - BURN_IN) // 2
            if delay == (4 if k % 2 == 0 else 1):
                sources.append(source * STEP_SECONDS)
    if len(sources) > 1:
        raise ValueError("DELIVERY_COLLISION")
    return sources[0] if sources else None


def trajectory(family, view, replica, *, count=EVENTS):
    if view not in VIEWS or replica not in REPLICAS or not BURN_IN < count <= EVENTS:
        raise ValueError("REGISTERED_TRAJECTORY_REQUIRED")
    base_view = {"noisy_async": "async_mixed", "noisy_delayed": "delayed_new"}.get(view, view)
    noisy = view.startswith("noisy_")
    sampled, delivered = [None] * 16, [set() for _ in range(16)]
    events, audit, current, future, changed = [], [], [], [], []
    period = (2, 4, 8)[family % 3]
    for index in range(count):
        now = index * STEP_SECONDS
        arrivals, reordered = [False] * 16, [False] * 16
        mask = [True] * 16
        for slot in range(16):
            if index < BURN_IN or base_view == "fresh":
                new_time = now
            elif base_view == "cache":
                new_time = now if (index - BURN_IN) % period == 0 else None
            elif base_view == "async_mixed":
                p = (1, 2, 4, 8)[(slot + family) % 4]
                new_time = now if (index - BURN_IN + slot) % p == 0 else None
                mask[slot] = (index + slot + family) % 19 != 0
                if not mask[slot]:
                    new_time = None
            else:
                new_time = delayed_arrival(family, slot, index)
            if new_time is not None:
                if new_time in delivered[slot]:
                    raise ValueError("SAMPLE_DELIVERED_TWICE")
                reordered[slot] = bool(delivered[slot]) and new_time < max(delivered[slot])
                delivered[slot].add(new_time)
                sampled[slot], arrivals[slot] = new_time, True
        values = [observed_value(family, replica, j, sampled[j], noisy) if mask[j] else 0.
                  for j in range(16)]
        ages = [(now - stamp) * 1000 for stamp in sampled]
        events.append({"values": values, "mask": mask, "ageMs": ages,
                       "elapsedMs": 0 if index == 0 else STEP_SECONDS * 1000})
        audit.append({"timeSeconds": now, "sampledAtSeconds": list(sampled),
                      "firstArrival": arrivals, "reorderedFirstArrival": reordered})
        current.append(truth(family, now))
        future.append(truth(family, now + 15))
        changed.append(control_changes(family, now, 15))
    quiet = [{"index": i, "horizons": list(QUIET_HORIZONS),
              "means": [truth(family, i * STEP_SECONDS + q) for q in QUIET_HORIZONS],
              "controlChanged": [control_changes(family, i * STEP_SECONDS, q) for q in QUIET_HORIZONS]}
             for i in QUIET_ANCHORS if i < count]
    return {"namespace": NAMESPACE, "family": family, "view": view, "replica": replica,
            "burnIn": BURN_IN, "events": events, "audit": audit,
            "currentMeans": current, "futureMeans": future, "futureControlChanged": changed, "quiet": quiet}


def coverage(rows):
    counts = {v: {"firstFresh": 0, "firstDelayed": 0, "reorderedFirst": 0, "repeatedKnown": 0,
                  "missing": 0} for v in VIEWS}
    for row in rows:
        c = counts[row["view"]]
        for event, audit in zip(row["events"], row["audit"]):
            for slot in range(16):
                if not event["mask"][slot]:
                    c["missing"] += 1
                elif audit["firstArrival"][slot]:
                    c["firstFresh" if event["ageMs"][slot] == 0 else "firstDelayed"] += 1
                    c["reorderedFirst"] += int(audit["reorderedFirstArrival"][slot])
                else:
                    c["repeatedKnown"] += 1
    return counts


def dataset(split):
    if split not in FAMILIES:
        raise ValueError("REGISTERED_SPLIT_REQUIRED")
    return [trajectory(f, v, r) for f in FAMILIES[split] for v in VIEWS for r in REPLICAS]
