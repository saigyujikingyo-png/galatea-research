"""AFF-HELD-FLOW-LEARNING-1: label-independent clocks and cadence-independent physical truth."""
from __future__ import annotations

import copy
from functools import lru_cache
import hashlib
import importlib.util
import math
from pathlib import Path
import random

_path = Path(__file__).resolve().parents[1] / "affect-observation-readout-1/data.py"
_spec = importlib.util.spec_from_file_location("held_learning_existing_equations", _path)
_old = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_old)
advance, feature_means, observation = _old.advance, _old.feature_means, _old.observation
raw7, event_pairs = _old.raw7, _old.event_pairs

NAMESPACE = "AFF-HELD-FLOW-LEARNING-1"
SEED = 2026110601
FAMILY_ORIGIN = 6000
TRAIN_FAMILIES = tuple(range(6000, 6024))
DEV_FAMILIES = tuple(range(6024, 6036))
PREFIX = (0, 1, 5, 15, 30, 60, 90, 119)
ANCHORS = (479, 959, 1439)
BURST_LENGTHS = (8, 16, 32, 64)
HORIZONS = (1, 15, 60, 300, 600)
BURN_IN = 8
BINARY = (2, 3, 10)
BRIDGE_SLOTS = tuple(i for i in range(16) if i != 6)
NOISE_REPLICAS = tuple(range(8))
ARCHETYPES = ("recovery", "steps", "pulses", "staircase", "long-hold", "history")


def seed_hash(domain, *integers):
    text = "|".join((NAMESPACE, str(SEED), domain, *(str(v) for v in integers)))
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def seeded(domain, *integers):
    return random.Random(int(seed_hash(domain, *integers), 16))


def cadence_times(family, replicate, cadence):
    if cadence not in ("A", "B") or type(replicate) is not int or replicate not in range(4):
        raise ValueError("REGISTERED_CADENCE_AND_REPLICA")
    if cadence == "A":
        return [120*b+offset for b in range(12) for offset in PREFIX], {"kind": "ORIGINAL"}
    group = replicate if replicate < 2 else 2
    length = BURST_LENGTHS[((family-FAMILY_ORIGIN)//6+group) % 4]
    start = seeded("burst-start", family, group, length).randint(120, 1440-length)
    mandatory = set(PREFIX) | set(ANCHORS) | set(range(start, start+length))
    available = sorted(set(range(120, 1440)) - mandatory)
    fill = seeded("burst-fill", family, group, length).sample(available, 96-len(mandatory))
    times = sorted(mandatory | set(fill))
    if len(times) != 96 or tuple(times[:8]) != PREFIX or times[-1] != 1439:
        raise ValueError("FIXED_EVENT_GEOMETRY")
    return times, {"kind": "FIXED_BUDGET_MULTIRATE", "cadenceGroup": group, "burstLength": length,
                   "burstStart": start, "mandatoryCount": len(mandatory),
                   "startSeedSha256": seed_hash("burst-start", family, group, length),
                   "fillSeedSha256": seed_hash("burst-fill", family, group, length)}


@lru_cache(maxsize=None)
def family_parameters(family):
    rng = random.Random(SEED+1009*family)
    return tuple(rng.uniform(a, b) for a, b in ((4, 12), (90, 300), (30, 90), (10, 30)))


def control_at(family, seconds):
    if seconds < 120:
        return (.8, .5, .8)
    t, archetype = seconds-120, (family-FAMILY_ORIGIN) % 6
    phase = int(t//120)
    if archetype == 0:
        demand = .8 if t < 120 else .2
    elif archetype == 1:
        demand = (.15, .85)[phase % 2]
    elif archetype == 2:
        demand = (.1, .9, .2, .8)[int(t//30) % 4]
    elif archetype == 3:
        demand = (.15, .3, .45, .6, .75, .6, .45, .3)[phase % 8]
    elif archetype == 4:
        demand = .85 if t < 240 else .15
    else:
        demand = (.2, .8)[int(t//240) % 2]
    return (demand, .5, (.2, .8)[(int(t//60)+family % 2) % 2])


def canonical_state(tau, seconds, control):
    state, previous = (.2, .2, .2, .2), 0
    while previous < seconds:
        endpoint = min(seconds, previous+30)
        state = advance(state, control(previous), tau, endpoint-previous)
        previous = endpoint
    return state


@lru_cache(maxsize=None)
def physical_state(family, seconds):
    return canonical_state(family_parameters(family), seconds, lambda t: control_at(family, t))


def target(state, control, tau, delay=0):
    return feature_means(advance(state, control, tau, delay+15), control)


def physical_mask(replicate, seconds):
    mask = [True]*16
    if seconds >= 120:
        mask[0] = mask[1] = replicate == 0 or (replicate in (2, 3) and int(seconds//240) % 2 == 0)
        if 210 <= seconds % 360 <= 240:
            for slot in BRIDGE_SLOTS:
                mask[slot] = False
    return mask


def binary_event(state, control, mask, ages, elapsed, rng):
    event = observation(state, control, mask, ages, elapsed, rng, stochastic=False)
    means = feature_means(state, control)
    for slot in BINARY:
        draw = float(rng.random() < means[slot])
        event["values"][slot] = draw if mask[slot] else 0.
    event["reset"] = False
    return event


def finish(family, replicate, kind, times, events, states, controls, quiet_indices, **extra):
    tau = family_parameters(family)
    return {"namespace": NAMESPACE, "family": family, "replicate": replicate, "archetype": kind,
            "tauSeconds": list(tau), "timesSeconds": times, "events": events,
            "physicalStates": [list(s) for s in states], "physicalControls": [list(c) for c in controls],
            "targets": [target(s, c, tau) for s, c in zip(states, controls)], "quietIndices": quiet_indices,
            "quietTimesSeconds": [times[i] for i in quiet_indices],
            "quietTargets": [[target(states[i], controls[i], tau, h) for h in HORIZONS] for i in quiet_indices],
            "burnIn": BURN_IN, **extra}


def trajectory(family, replicate, cadence):
    times, metadata = cadence_times(family, replicate, cadence)
    previous, ages = 0, [0.]*16
    events, states, controls, seeds = [], [], [], []
    for now in times:
        state, control, mask = physical_state(family, now), control_at(family, now), physical_mask(replicate, now)
        elapsed = now-previous
        ages = [0. if known else age+elapsed*1000 for known, age in zip(mask, ages)]
        seeds.append(seed_hash("observation", family, replicate, now))
        events.append(binary_event(state, control, mask, ages, elapsed, seeded("observation", family, replicate, now)))
        states.append(state); controls.append(control); previous = now
    return finish(family, replicate, ARCHETYPES[(family-FAMILY_ORIGIN) % 6], times, events, states, controls,
                  [times.index(t) for t in ANCHORS], cadence=cadence, cadenceSampling=metadata,
                  eventNoiseSeedSha256=seeds, teacherPath="CANONICAL_30_SECOND_BOUNDARIES")


def dataset(split, cadence="A"):
    if split not in ("train", "dev") or cadence not in ("A", "B"):
        raise ValueError("TRAIN_DEV_A_OR_B_ONLY_NO_SEALED")
    families = TRAIN_FAMILIES if split == "train" else DEV_FAMILIES
    return [trajectory(family, replica, cadence) for family in families for replica in range(4)]


def probe_control(direction, seconds):
    low, high = (.15, .85) if direction == 1 else (.85, .15)
    return (.8 if seconds < 120 else low if seconds < 900 else high, .5, .8 if seconds < 120 else .5)


@lru_cache(maxsize=None)
def probe_state(family, direction, seconds):
    return canonical_state(family_parameters(family), seconds, lambda t: probe_control(direction, t))


def probe(family, direction, kind):
    post = list(range(61))+list(range(65, 601, 5)) if kind == "primed-step" else [0, 1, 2, 5, 15, 30, 60, 90, 120, 180, 300, 450, 600]
    times = list(PREFIX)+list(range(120, 900, 60))+[899]+[900+t for t in post]
    events, states, controls, previous = [], [], [], 0
    for now in times:
        state, control, mask = probe_state(family, direction, now), probe_control(direction, now), [True]*16
        if kind == "history" and now == times[-1]:
            control = (.5, .5, .5)
            mask = [i == 6 for i in range(16)]
        event = observation(state, control, mask, [0 if known else (now-previous)*1000 for known in mask],
                            now-previous, random.Random(0), stochastic=False)
        event["reset"] = False
        events.append(event); states.append(state); controls.append(control); previous = now
    quiet_indices = sorted(set([i for i in (31, 63) if i < len(times)]+[len(times)-1]))
    return finish(family, direction, kind, times, events, states, controls, quiet_indices,
                  cadence="COMMON_PROBE", stepTime=900, stepState=list(states[times.index(900)]),
                  stepControl=probe_control(direction, 900)[0], teacherPath="CANONICAL_30_SECOND_BOUNDARIES")


def response_rows():
    return [probe(f, d, "primed-step") for f in DEV_FAMILIES for d in (1, -1)]


def history_rows():
    return [probe(f, d, "history") for f in DEV_FAMILIES for d in (1, -1)]


def sparse_response_rows():
    return [probe(f, d, "sparse-step") for f in DEV_FAMILIES for d in (1, -1)]


def bernoulli_response_rows():
    result = []
    for original in response_rows():
        for noise_replica in NOISE_REPLICAS:
            row = copy.deepcopy(original)
            family, direction = row["family"], row["replicate"]
            row.update(noiseReplica=noise_replica, noiseSeedSha256=seed_hash("response-replica", family, direction, noise_replica),
                       responseVersion="BERNOULLI_EIGHT_REPLICAS")
            seeds = []
            for now, event, means in zip(row["timesSeconds"], row["events"], original["events"]):
                seeds.append(seed_hash("response-observation", family, direction, noise_replica, now))
                rng = seeded("response-observation", family, direction, noise_replica, now)
                for slot in BINARY:
                    draw = float(rng.random() < means["values"][slot])
                    event["values"][slot] = draw if event["mask"][slot] else 0.
            row["eventNoiseSeedSha256"] = seeds
            result.append(row)
    return result
