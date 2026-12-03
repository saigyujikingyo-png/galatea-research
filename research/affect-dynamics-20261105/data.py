"""AFF-DYN-1: original analytical dynamics and stochastic observations, no model imports."""
from __future__ import annotations

import math
import random

SEED = 2026110509
HORIZON_SECONDS = 15.0
QUIET_SECONDS = (1.0, 15.0, 60.0)
TRAIN_FAMILIES = tuple(range(1000, 1024))
DEV_FAMILIES = tuple(range(1024, 1030))
ARCHETYPES = ("steady-recovery", "steps", "pulses-reversals", "slow-staircase", "long-quiet", "history")
BINARY = (2, 3, 10)
SIGNED = (5, 11)


def family_parameters(family):
    rng = random.Random(SEED + 1009 * family)
    return tuple(rng.uniform(a, b) for a, b in ((4, 12), (90, 300), (30, 90), (10, 30)))


def advance(state, control, tau, seconds):
    """Exact first-order solution while the three controls are held constant."""
    demand, valence, novelty = control
    return tuple(u + (x - u) * math.exp(-seconds / t)
                 for x, u, t in zip(state, (demand, demand, valence, novelty), tau))


def feature_means(state, control):
    """All 16 means in [0,1]; signed slots are decoded only for model inputs."""
    fast, slow, valence, uncertainty = state
    demand, _, novelty = control
    engaged = .2 + .5 * valence - .15 * slow
    declined = (1 - engaged) * (.1 + .35 * slow)
    return [fast, slow, engaged, declined, .2 + .6 * novelty, valence, .8,
            .1 + .8 * demand, .1 + .8 * novelty, .1 + .8 * demand,
            .05 + .9 * (1 - demand), .1 + .8 * valence, .1 + .8 * uncertainty,
            .1 + .6 * fast + .2 * demand, .9 - .6 * novelty, .1 + .7 * slow + .1 * fast]


def target(state, control, tau, after_seconds=0.0):
    # A conditional mean with CURRENT control held, never the realized future control.
    return feature_means(advance(state, control, tau, after_seconds + HORIZON_SECONDS), control)


def raw_values(normalized):
    return [2 * v - 1 if i in SIGNED else v for i, v in enumerate(normalized)]


def observation(state, control, mask, ages, elapsed, rng, stochastic=True):
    values = feature_means(state, control)
    if stochastic:
        for i in BINARY:
            values[i] = float(rng.random() < values[i])
    values = raw_values(values)
    return {"values": [v if known else 0.0 for v, known in zip(values, mask)],
            "mask": list(mask), "ageMs": list(ages), "elapsedMs": elapsed * 1000}


def control_at(archetype, seconds, replicate):
    """Drivers change on fixed physical-time boundaries, independent of observation draws."""
    phase = int(seconds // 120)
    if archetype == 0:
        d = .8 if seconds < 120 else .2
    elif archetype == 1:
        d = (.15, .85)[phase % 2]
    elif archetype == 2:
        d = (.1, .9, .2, .8)[int(seconds // 30) % 4]
    elif archetype == 3:
        d = (.15, .3, .45, .6, .75, .6, .45, .3)[phase % 8]
    elif archetype == 4:
        d = .85 if seconds < 60 else .15
    else:
        d = (.2, .8)[replicate % 2] if seconds < 240 else .5
    return (d, .2 + .6 * ((phase + replicate) % 3) / 2,
            .2 + .6 * ((int(seconds // 60) + replicate) % 2))


def evolve_schedule(state, tau, start, end, archetype, replicate):
    # Every control switch lies on the 30s grid. Split exactly even over long gaps.
    while start < end:
        boundary = min(end, (math.floor(start / 30) + 1) * 30)
        state = advance(state, control_at(archetype, start, replicate), tau, boundary - start)
        start = boundary
    return state


def finish_row(family, replicate, archetype, events, targets, states, controls, tau):
    quiet = [[target(states[end - 1], controls[end - 1], tau, delay) for delay in QUIET_SECONDS]
             for end in range(32, len(events) + 32, 32) if end <= len(events)]
    if len(events) % 32:
        quiet.append([target(states[-1], controls[-1], tau, delay) for delay in QUIET_SECONDS])
    return {"family": family, "replicate": replicate, "archetype": archetype,
            "tauSeconds": list(tau), "events": events, "targets": targets, "quietTargets": quiet}


def trajectory(family, replicate, count=96):
    tau = family_parameters(family)
    archetype = (family - 1000) % 6
    schedule_rng = random.Random(SEED + family * 10007 + replicate * 19)
    observation_rng = random.Random(SEED + family * 100003 + replicate * 101)
    state = tuple(schedule_rng.uniform(.15, .85) for _ in range(4))
    events, targets, states, controls = [], [], [], []
    ages, time = [0.] * 16, 0.
    for i in range(count):
        elapsed = 0. if i == 0 else schedule_rng.choice((1., 5., 15., 30., 60.))
        if archetype == 4 and i in (32, 64):
            elapsed = 600.
        state = evolve_schedule(state, tau, time, time + elapsed, archetype, replicate)
        time += elapsed
        control = control_at(archetype, time, replicate)
        mask = [True] * 16
        # Both Body-present and Body-absent replicas, plus an explicit switching stratum.
        body = replicate in (0, 2) if replicate != 3 else (i // 16) % 2 == 0
        mask[0] = mask[1] = body
        if i % 24 in (8, 9, 10):
            mask[5] = mask[11] = mask[12] = False
        ages = [0. if known else old + elapsed * 1000 for known, old in zip(mask, ages)]
        events.append(observation(state, control, mask, ages, elapsed, observation_rng))
        targets.append(target(state, control, tau))
        states.append(state)
        controls.append(control)
    return finish_row(family, replicate, ARCHETYPES[archetype], events, targets, states, controls, tau)


def dataset(split):
    if split not in ("train", "dev"):
        raise ValueError("ONLY_NEW_TRAIN_AND_DEV_EXIST")
    families = TRAIN_FAMILIES if split == "train" else DEV_FAMILIES
    return [trajectory(family, replica) for family in families for replica in range(4)]


def response_rows():
    """Dev-only 1s-scale step probes; deterministic means here, not Bernoulli observations."""
    times = (0, 30, 59, 60, 61, 62, 63, 64, 65, 66, 68, 70, 75, 80, 90, 105, 120)
    result = []
    for family in DEV_FAMILIES:
        tau = family_parameters(family)
        for direction in (1, -1):
            low, high = (.15, .85) if direction == 1 else (.85, .15)
            state, previous = (low, low, .5, .5), 0.
            events, targets, states, controls = [], [], [], []
            for time in times:
                old_control = (low if previous < 60 else high, .5, .5)
                state = advance(state, old_control, tau, time - previous)
                control = (low if time < 60 else high, .5, .5)
                events.append(observation(state, control, [True] * 16, [0.] * 16,
                                          time - previous, random.Random(0), stochastic=False))
                targets.append(target(state, control, tau))
                states.append(state)
                controls.append(control)
                previous = time
            result.append(finish_row(family, direction, "response-step", events, targets, states, controls, tau))
    return result


def history_rows():
    """Pairs end with byte-identical model inputs, different latent labels, and equal ages."""
    result = []
    for family in DEV_FAMILIES:
        tau = family_parameters(family)
        for high in (False, True):
            demand = .85 if high else .15
            state = (demand, demand, .5, .5)
            events, targets, states, controls = [], [], [], []
            for i in range(32):
                elapsed = 0. if i == 0 else 5.
                state = advance(state, (demand, .5, .5), tau, elapsed)
                control = (.5, .5, .5) if i == 31 else (demand, .5, .5)
                mask = [True] * 16
                if i == 31:
                    for slot in (0, 1, 2, 3, 5, 11, 12, 13, 15):
                        mask[slot] = False
                ages = [0. if known else elapsed * 1000 for known in mask]
                events.append(observation(state, control, mask, ages, elapsed, random.Random(0), stochastic=False))
                targets.append(target(state, control, tau))
                states.append(state)
                controls.append(control)
            result.append(finish_row(family, int(high), "same-current-different-history",
                                     events, targets, states, controls, tau))
    return result


def endpoint_rows():
    """Dev diagnostic: legitimate exact Body endpoints are not mistaken for bad saturation."""
    result = []
    for family in DEV_FAMILIES:
        tau = family_parameters(family)
        for endpoint in (0., 1.):
            state, control = (endpoint, endpoint, .5, .5), (endpoint, .5, .5)
            events = [observation(state, control, [True] * 16, [0.] * 16, 0. if i == 0 else 15.,
                                  random.Random(0), stochastic=False) for i in range(32)]
            result.append(finish_row(family, int(endpoint), "legitimate-body-endpoint", events,
                                     [target(state, control, tau) for _ in events],
                                     [state for _ in events], [control for _ in events], tau))
    return result


def raw7(normalized, mask):
    """Exact numeric translation of pinned mapAffectOutputTarget v2, before any slew."""
    p = raw_values(normalized)
    slots = [i for i in (0, 1, 9, 13, 15) if i not in (0, 1) or mask[i]]
    pressure = sum(p[i] for i in slots) / len(slots)
    valence, uncertainty, engagement = (p[5] + p[11]) / 2, p[12], p[2] - p[3]
    clip = lambda x: max(0., min(1., x))
    return [clip(.5 + .25 * p[8] - .25 * pressure - .25 * uncertainty),
            clip(.5 + .25 * pressure + .25 * uncertainty - .125 * engagement), pressure,
            clip(.5 - .25 * pressure + .125 * valence), clip(.5 + .25 * uncertainty + .25 * pressure),
            clip(.5 + .25 * engagement + .25 * valence), clip(.5 + .25 * pressure - .25 * engagement)]
