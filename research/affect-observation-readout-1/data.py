"""AFF-OBSERVATION-READOUT-1 analytical developer data. No model, device or sealed reader."""
from __future__ import annotations

import copy
import hashlib
import importlib.util
import math
from pathlib import Path
import random

_path = Path(__file__).resolve().parents[1] / "affect-dynamics-20261105/data.py"
_spec = importlib.util.spec_from_file_location("aff_observation_equations", _path)
_equations = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_equations)
advance = _equations.advance
feature_means = _equations.feature_means
observation = _equations.observation
raw_values = _equations.raw_values
raw7 = _equations.raw7

NAMESPACE = "AFF-OBSERVATION-READOUT-1"
SEED = 2026110531
NOISE_REPLICAS = tuple(range(8))
TRAIN_FAMILIES = tuple(range(4000, 4024))
DEV_FAMILIES = tuple(range(4024, 4036))
HORIZONS = (1, 15, 60, 300, 600)
OFFSETS = (0, 1, 5, 15, 30, 60, 90, 119)
BURN_IN = 8
SIGNED = (5, 11)
BINARY = (2, 3, 10)
# Hide controls as well as direct/derived states. Slot 6 is constant confidence.
BRIDGE_SLOTS = tuple(i for i in range(16) if i != 6)
ARCHETYPES = ("recovery", "steps", "pulses", "staircase", "long-hold", "history")


def family_parameters(family):
    rng = random.Random(SEED + 1009 * family)
    return tuple(rng.uniform(a, b) for a, b in ((4, 12), (90, 300), (30, 90), (10, 30)))


def target(state, control, tau, delay=0):
    return feature_means(advance(state, control, tau, delay + 15), control)


def control_at(family, seconds):
    if seconds < 120:
        return (.8, .5, .8)
    t = seconds - 120
    phase = int(t // 120)
    archetype = (family - 4000) % 6
    if archetype == 0:
        demand = .8 if t < 120 else .2
    elif archetype == 1:
        demand = (.15, .85)[phase % 2]
    elif archetype == 2:
        demand = (.1, .9, .2, .8)[int(t // 30) % 4]
    elif archetype == 3:
        demand = (.15, .3, .45, .6, .75, .6, .45, .3)[phase % 8]
    elif archetype == 4:
        demand = .85 if t < 240 else .15
    else:
        demand = (.2, .8)[int(t // 240) % 2]
    novelty = (.2, .8)[(int(t // 60) + family % 2) % 2]
    return (demand, .5, novelty)


def evolve(state, tau, start, end, control):
    while start < end:
        boundary = min(end, (math.floor(start / 30) + 1) * 30)
        state = advance(state, control(start), tau, boundary - start)
        start = boundary
    return state


def finish(family, replicate, kind, events, targets, times, states, controls, tau, **extra):
    ends = sorted(set([i for i in (31, 63) if i < len(events)] + [len(events) - 1]))
    return {"namespace": NAMESPACE, "family": family, "replicate": replicate, "archetype": kind,
            "tauSeconds": list(tau), "timesSeconds": times, "events": events,
            "targets": targets, "quietIndices": ends,
            "quietTargets": [[target(states[i], controls[i], tau, h) for h in HORIZONS] for i in ends],
            "burnIn": BURN_IN, **extra}


def trajectory(family, replicate, count=96):
    if not 16 <= count <= 96:
        raise ValueError("16_TO_96_EVENTS_REQUIRED")
    tau = family_parameters(family)
    times = [120 * block + offset for block in range(12) for offset in OFFSETS][:count]
    rng = random.Random(SEED + family * 100003 + replicate * 101)
    state, previous, ages = (.2, .2, .2, .2), 0, [0.] * 16
    events, targets, states, controls, ambiguous = [], [], [], [], []
    for i, now in enumerate(times):
        state = evolve(state, tau, previous, now, lambda t: control_at(family, t))
        control = control_at(family, now)
        mask = [True] * 16
        if i >= BURN_IN:
            mask[0] = mask[1] = replicate == 0 or (replicate in (2, 3) and (i // 16) % 2 == 0)
            if i % 24 in (14, 15, 16):
                for j in BRIDGE_SLOTS:
                    mask[j] = False
                ambiguous.append(i)
        elapsed = now - previous
        ages = [0. if known else age + elapsed * 1000 for known, age in zip(mask, ages)]
        event = observation(state, control, mask, ages, elapsed, rng)
        event["reset"] = False
        events.append(event)
        targets.append(target(state, control, tau))
        states.append(state)
        controls.append(control)
        previous = now
    return finish(family, replicate, ARCHETYPES[(family - 4000) % 6], events, targets,
                  times, states, controls, tau,
                  identifiability={"coldPrefixIndices": list(range(BURN_IN)),
                    "hiddenControlAndStateIndices": ambiguous,
                    "claim": "Prefix gives excitation, not universal posterior identifiability. "
                             "Masked bridges may hide control changes; their oracle targets remain in loss. "
                             "Quiet labels condition on the actual held control, possibly unobserved."})


def dataset(split):
    if split not in ("train", "dev"):
        raise ValueError("ONLY_FRESH_DEVELOPER_TRAIN_DEV")
    families = TRAIN_FAMILIES if split == "train" else DEV_FAMILIES
    return [trajectory(family, replica) for family in families for replica in range(4)]


def event_pairs(row, horizon):
    """Exact physical lag; no endpoint-only mask check across a hidden switch/reset."""
    if horizon not in HORIZONS:
        raise ValueError("UNREGISTERED_HORIZON")
    times, events = row["timesSeconds"], row["events"]
    if len(times) != len(events) or any(b <= a for a, b in zip(times, times[1:])):
        raise ValueError("STRICT_PHYSICAL_TIME_REQUIRED")
    for i, event in enumerate(events):
        expected = 0 if i == 0 else (times[i] - times[i - 1]) * 1000
        if event["elapsedMs"] != expected:
            raise ValueError("ELAPSED_TIME_MISMATCH")
    by_time = {t: i for i, t in enumerate(times)}
    pairs = []
    for a in range(row["burnIn"], len(events)):
        b = by_time.get(times[a] + horizon)
        if b is None:
            continue
        if all(not events[i].get("reset", False) and events[i]["mask"] == events[a]["mask"]
               for i in range(a, b + 1)):
            pairs.append((a, b))
    return pairs


def probe(family, direction, kind):
    tau = family_parameters(family)
    low, high = (.15, .85) if direction == 1 else (.85, .15)
    times = list(OFFSETS) + list(range(120, 900, 60)) + [899]
    if kind == "primed-step":
        # Shared evaluation observations for every model/control, not interpolation.
        post_step = list(range(61)) + list(range(65, 601, 5))
    else:
        # The independent history probe and all training grids remain unchanged.
        post_step = [0, 1, 2, 5, 15, 30, 60, 90, 120, 180, 300, 450, 600]
    times += [900 + v for v in post_step]
    def control(t):
        return (.8 if t < 120 else low if t < 900 else high, .5, .8 if t < 120 else .5)
    state, previous = (.2, .2, .2, .2), 0
    events, targets, states, controls = [], [], [], []
    for now in times:
        state = evolve(state, tau, previous, now, control)
        c = control(now)
        mask = [True] * 16
        if kind == "history" and now == times[-1]:
            # Use a common explicit last input; only the past can carry state.
            c = (.5, .5, .5)
            for j in BRIDGE_SLOTS:
                mask[j] = False
        event = observation(state, c, mask, [0 if k else (now - previous) * 1000 for k in mask],
                            now - previous, random.Random(0), stochastic=False)
        event["reset"] = False
        events.append(event); targets.append(target(state, c, tau)); states.append(state); controls.append(c)
        previous = now
    return finish(family, direction, kind, events, targets, times, states, controls, tau,
                  stepTime=900, stepState=list(states[times.index(900)]), stepControl=high)


def response_rows():
    return [probe(f, d, "primed-step") for f in DEV_FAMILIES for d in (1, -1)]


def history_rows():
    return [probe(f, d, "history") for f in DEV_FAMILIES for d in (1, -1)]


def sparse_response_rows():
    # Same physical controls and exact observations, fewer actual observations.
    return [probe(f, d, "sparse-step") for f in DEV_FAMILIES for d in (1, -1)]


def unobservable_twins(family=4000):
    """Same observed prefix, different hidden endpoint controls; not fit rows."""
    import copy
    shared = trajectory(family, 0, 16)
    events = copy.deepcopy(shared["events"][:9])
    now = shared["timesSeconds"][8]
    tau = family_parameters(family)
    state = evolve((.2, .2, .2, .2), tau, 0, now, lambda _: (.8, .5, .8))
    mask = [i == 6 for i in range(16)]
    events[-1] = observation(state, (.2, .5, .2), mask,
                             [0 if known else 1000 for known in mask], 1,
                             random.Random(0), stochastic=False)
    events[-1]["reset"] = False
    twins = []
    for control in ((.2, .5, .2), (.8, .5, .8)):
        twins.append({"events": copy.deepcopy(events), "timesSeconds": shared["timesSeconds"][:9],
                      "target": target(state, control, tau),
                      "quietTargets": [target(state, control, tau, h) for h in HORIZONS],
                      "hiddenControl": list(control), "family": family})
    return twins
def response_noise_seed(family, direction, noise_replica):
    if family not in DEV_FAMILIES or direction not in (1, -1) or noise_replica not in NOISE_REPLICAS:
        raise ValueError("REGISTERED_RESPONSE_NOISE_IDENTITY_REQUIRED")
    text = f"{NAMESPACE}|{SEED}|bernoulli-response|{family}|{direction}|{noise_replica}"
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def bernoulli_response_rows():
    """Extra diagnostic only: exact continuous observations, independent binary draws.

    `replicate` remains the ORIGINAL direction. `noiseReplica` identifies a new
    independent observation stream; never overwrite direction to group replicas.
    All targets and physical metadata are copied, never regenerated from noise.
    """
    result = []
    for original in response_rows():
        for noise_replica in NOISE_REPLICAS:
            seed_hash = response_noise_seed(original["family"], original["replicate"], noise_replica)
            rng = random.Random(int(seed_hash, 16))
            row = copy.deepcopy(original)
            row.update(noiseReplica=noise_replica, noiseSeedSha256=seed_hash,
                       observationProtocol="BERNOULLI_EXTRA_DIAGNOSTIC_ONLY")
            for event, means in zip(row["events"], original["events"]):
                for slot in BINARY:
                    draw = float(rng.random() < means["values"][slot])
                    event["values"][slot] = draw if event["mask"][slot] else 0.
            result.append(row)
    return result
