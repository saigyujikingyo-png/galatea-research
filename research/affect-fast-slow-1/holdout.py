"""Independent synthetic holdout: data-only freeze; original model/scoring seams."""
from __future__ import annotations
import argparse
from functools import lru_cache
import hashlib
import importlib.util
import json
import math
import os
from pathlib import Path
import random
import sys

sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
BASE = "68ceee77c07cb7c0146d32572f91bef2ae0f27e6"
FORMAT = "AFF-FASTSLOW-HOLDOUT/1"
NAMESPACE, SEED = "AFF-FASTSLOW-HOLDOUT-1", 2026110907
FAMILIES = tuple(range(7000, 7012))
PREFIX = (0, 1, 5, 15, 30, 60, 90, 119)
ANCHORS, HORIZONS, BURN_IN = (479, 959, 1439), (1, 15, 60, 300, 600), 8
BINARY, SIGNED = (2, 3, 10), (5, 11)
TAUS = ((4.5,110,34,12), (5.75,155,42,15), (7,205,51,18), (8.25,260,63,21),
        (9.5,125,77,24), (11,185,88,27), (4.75,235,38,29), (6.25,285,47,11),
        (7.75,140,59,14), (9,170,69,17), (10.25,220,81,20), (11.5,275,55,23))
DEMANDS = ((5,0,4,1,3,2,0), (0,5,1,4,2,3,5), (3,1,5,0,4,2,1), (2,4,0,5,1,3,4),
           (5,2,0,3,1,4,2), (0,3,5,2,4,1,3), (4,0,2,5,3,1,0), (1,5,3,0,2,4,5),
           (3,5,0,2,4,1,2), (2,0,5,3,1,4,3), (4,2,1,5,0,3,1), (1,3,4,0,5,2,4))
LEVELS = (.17, .29, .43, .57, .71, .83)
RESPONSE_LEVELS = ((.17,.83), (.21,.79), (.26,.74), (.19,.81), (.23,.77), (.16,.84),
                   (.24,.76), (.18,.82), (.27,.73), (.22,.78), (.28,.72), (.29,.71))
OFFSETS = ((0,2,7,18,36,64,92,119), (0,3,9,22,44,68,99,119), (0,4,11,26,48,73,103,119))
BURSTS = ((8,24), (12,20), (16,32), (8,48))
OLD_DATA = ("affect-dynamics-20261105", "affect-dynamics-2", "affect-equilibrium-1",
            "affect-observation-readout-1", "affect-cadence-1", "affect-held-flow-learning-1")
OLD_PINS = {
    "train-B": "b80649e47408af37a46d4321cee361112a82b80da0d56f68da383c84dd227df6",
    "dev-A": "c26f3d1ce31cde2a6594f6c44f2826410e56307682b0f63c2305b9a74f2e1323",
    "dev-B": "db0a34a8578788aea69434229057e05112f2b39f523e53cff963889045242560",
    "probabilityMean": "adfeabfa202e207585ea9b42c34c3dd5ec6317e892eb06369dd3763e69c1895f",
}


def require(ok, message):
    if not ok:
        raise ValueError(message)


def canonical(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=True,
                      allow_nan=False).encode("ascii")


def sha(raw):
    return hashlib.sha256(raw).hexdigest()


def file_sha(path):
    return sha(Path(path).read_bytes())


def json_read(raw):
    def pairs(items):
        result = {}
        for key, value in items:
            require(key not in result, "DUPLICATE_JSON_KEY")
            result[key] = value
        return result
    return json.loads(raw, object_pairs_hook=pairs,
                      parse_constant=lambda _: (_ for _ in ()).throw(ValueError("NONFINITE_JSON")))


def write_new(path, raw):
    with Path(path).open("xb") as handle:
        handle.write(raw)
        handle.flush()
        os.fsync(handle.fileno())


def write_json(path, value):
    write_new(path, canonical(value) + b"\n")


@lru_cache(maxsize=None)
def data_module(name):
    require(name in OLD_DATA, "DATA_ONLY_IMPORT")
    spec = importlib.util.spec_from_file_location("fastslow_holdout_" + name.replace("-", "_"),
                                                HERE.parent / name / "data.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def equations():
    return data_module(OLD_DATA[0])


def family_index(family):
    require(type(family) is int and family in FAMILIES, "REGISTERED_HOLDOUT_FAMILY")
    return family - FAMILIES[0]


def family_parameters(family):
    return TAUS[family_index(family)]


def switch_times(family):
    k = family_index(family)
    return (120, 180+30*(k%3), 330+30*((k+1)%3), 510+30*((k+2)%3),
            750+30*(k%4), 990+30*((k+1)%4), 1230+30*(k%3))


def control_at(family, seconds):
    k = family_index(family)
    if seconds < 120:
        return (.8, .5, .8)
    j = sum(seconds >= t for t in switch_times(family)) - 1
    return (LEVELS[DEMANDS[k][j]], (.32,.47,.62,.41,.56)[(j+k)%5],
            (.24,.68,.38,.76)[(2*j+k)%4])


def response_control(family, direction, seconds):
    k = family_index(family)
    require(type(direction) is int and direction in (1, -1), "RESPONSE_DIRECTION")
    if seconds < 120:
        return (.8, .5, .8)
    low, high = RESPONSE_LEVELS[k]
    before, after = (low, high) if direction == 1 else (high, low)
    demand = (low+high)/2 if seconds < 300+30*(k%4) else before if seconds < 900 else after
    return (demand, .44+.02*(k%4), .32+.04*(k%5))


def seed_hash(domain, *integers):
    return sha("|".join((NAMESPACE, str(SEED), domain, *(str(v) for v in integers))).encode("ascii"))


def seeded(domain, *integers):
    return random.Random(int(seed_hash(domain, *integers), 16))


def cadence_times(family, replicate, cadence):
    k = family_index(family)
    require(type(replicate) is int and replicate in range(4) and cadence in ("A", "B"), "CADENCE_IDENTITY")
    if cadence == "A":
        return list(PREFIX) + [120*b+offset for b in range(1, 12) for offset in OFFSETS[(k+b)%3]], {
            "kind": "ROTATING_BLOCK_OFFSETS", "patterns": [list(v) for v in OFFSETS]}
    group = replicate if replicate < 2 else 2
    lengths = BURSTS[(k+group)%4]
    starts = (180+37*k+11*group, 990+((19*k+17*group)%250))
    mandatory = set(PREFIX) | set(ANCHORS)
    for start, length in zip(starts, lengths):
        mandatory.update(range(start, start+length))
    available = sorted(set(range(120, 1440)) - mandatory)
    fill = seeded("two-burst-fill", family, group).sample(available, 96-len(mandatory))
    return sorted(mandatory | set(fill)), {"kind": "TWO_SEPARATED_BURSTS", "cadenceGroup": group,
        "burstLengths": list(lengths), "burstStarts": list(starts), "mandatoryCount": len(mandatory),
        "fillSeedSha256": seed_hash("two-burst-fill", family, group)}


def physical_mask(family, replicate, seconds):
    k = family_index(family)
    mask = [True]*16
    if seconds >= 120:
        p = int((seconds-120+15*(k%5))//(90+60*(k%4)))%3
        mask[0] = replicate == 0 or (replicate in (2, 3) and p != 1)
        mask[1] = replicate == 0 or (replicate in (2, 3) and p != 2)
        start, width, cycle = 75+15*(k%5), 17+4*(k%3), 300+30*(k%4)
        if start <= seconds%cycle < start+width:
            mask = [i == 6 for i in range(16)]
    return mask


@lru_cache(maxsize=None)
def physical_state(family, seconds, direction=None):
    control = (lambda t: control_at(family, t)) if direction is None else (lambda t: response_control(family, direction, t))
    state, previous = (.2, .2, .2, .2), 0
    while previous < seconds:
        endpoint = min(seconds, previous+30)
        state = equations().advance(state, control(previous), family_parameters(family), endpoint-previous)
        previous = endpoint
    return state


def target(state, control, tau, delay=0):
    return equations().feature_means(equations().advance(state, control, tau, delay+15), control)


def finish(family, replicate, kind, times, events, states, controls, quiet_indices, **extra):
    tau = family_parameters(family)
    return {"namespace": NAMESPACE, "family": family, "replicate": replicate, "archetype": kind,
        "tauSeconds": list(tau), "timesSeconds": times, "events": events,
        "physicalStates": [list(s) for s in states], "physicalControls": [list(c) for c in controls],
        "targets": [target(s, c, tau) for s, c in zip(states, controls)], "quietIndices": quiet_indices,
        "quietTimesSeconds": [times[i] for i in quiet_indices],
        "quietTargets": [[target(states[i], controls[i], tau, q) for q in HORIZONS] for i in quiet_indices],
        "burnIn": BURN_IN, "teacherPath": "CANONICAL_30_SECOND_BOUNDARIES", **extra}


def trajectory(family, replicate, cadence):
    times, metadata = cadence_times(family, replicate, cadence)
    events, states, controls, seeds = [], [], [], []
    previous, ages = 0, [0.]*16
    for now in times:
        state, control, mask = physical_state(family, now), control_at(family, now), physical_mask(family, replicate, now)
        elapsed = now-previous
        ages = [0. if known else age+elapsed*1000 for known, age in zip(mask, ages)]
        rng = seeded("observation", family, replicate, now)
        event = equations().observation(state, control, mask, ages, elapsed, rng, stochastic=False)
        means = equations().feature_means(state, control)
        for slot in BINARY:
            draw = float(rng.random() < means[slot])
            event["values"][slot] = draw if mask[slot] else 0.
        event["reset"] = False
        events.append(event); states.append(state); controls.append(control)
        seeds.append(seed_hash("observation", family, replicate, now)); previous = now
    return finish(family, replicate, "fixed-seven-segment-"+str(family_index(family)), times, events, states,
                  controls, [times.index(t) for t in ANCHORS], cadence=cadence, cadenceSampling=metadata,
                  eventNoiseSeedSha256=seeds)


def response_row(family, direction):
    k = family_index(family)
    post = list(range(61)) + list(range(65, 601, 5))
    times = list(PREFIX) + [120] + [150+60*j+3*(k%5) for j in range(12)] + [899] + [900+t for t in post]
    previous, events, states, controls = 0, [], [], []
    for now in times:
        state, control = physical_state(family, now, direction), response_control(family, direction, now)
        event = equations().observation(state, control, [True]*16, [0.]*16, now-previous,
                                        random.Random(0), stochastic=False)
        event["reset"] = False
        events.append(event); states.append(state); controls.append(control); previous = now
    return finish(family, direction, "two-stage-primed-step", times, events, states, controls,
                  [31, 63, len(times)-1], cadence="COMMON_PROBE", stepTime=900,
                  stepState=list(states[times.index(900)]), stepControl=response_control(family, direction, 900)[0])


def dataset():
    return {"A": [trajectory(f, r, "A") for f in FAMILIES for r in range(4)],
            "B": [trajectory(f, r, "B") for f in FAMILIES for r in range(4)],
            "probabilityMean": [response_row(f, d) for f in FAMILIES for d in (1, -1)]}


def family_design(family):
    k = family_index(family)
    return {"family": family, "tauSeconds": list(TAUS[k]), "segmentStarts": list(switch_times(family)),
            "segmentControls": [list(control_at(family, t)) for t in switch_times(family)],
            "responseLevels": list(RESPONSE_LEVELS[k]), "responsePrimeEnd": 300+30*(k%4),
            "bodyPeriod": 90+60*(k%4), "bodyOffset": 15*(k%5),
            "bridgeCycle": 300+30*(k%4), "bridgeStart": 75+15*(k%5), "bridgeWidth": 17+4*(k%3)}


def times_of(row):
    if "timesSeconds" in row:
        return row["timesSeconds"]
    now, result = 0, []
    for event in row["events"]:
        now += event["elapsedMs"]/1000
        result.append(now)
    return result


def structural_row(row):
    return {"times": [float(t) for t in times_of(row)], "masks": [e["mask"] for e in row["events"]],
            "ages": [[float(v) for v in e["ageMs"]] for e in row["events"]]}


def content_sha(row):
    # IDs, names, RNG provenance and additional teacher metadata cannot disguise a duplicate.
    def numeric(value):
        if type(value) in (int, float):
            return float(value)
        if isinstance(value, (list, tuple)):
            return [numeric(v) for v in value]
        if isinstance(value, dict):
            return {k:numeric(v) for k,v in value.items()}
        return value
    return sha(canonical(numeric({"times": times_of(row), "events": [{k: e[k] for k in ("values", "mask", "ageMs", "elapsedMs")}
                         for e in row["events"]], "targets": row["targets"], "quietTargets": row["quietTargets"]})))


def novelty_audit(rows):
    legacy, schedules, all_content = [], {}, set()
    for module_name in OLD_DATA:
        module = data_module(module_name)
        for family in (*module.TRAIN_FAMILIES, *module.DEV_FAMILIES):
            controls, geometry, contents = [], {}, []
            for replica in range(4):
                control = (lambda t, r=replica: module.control_at((family-1000)%6, t, r)) if module_name == OLD_DATA[0] else (lambda t: module.control_at(family, t))
                schedule = tuple(tuple(control(t)) for t in range(1440))
                control_sha = sha(canonical(schedule))
                schedules.setdefault(control_sha, schedule); controls.append(control_sha)
                for cadence in (("A", "B") if hasattr(module, "cadence_times") else ("A",)):
                    row = module.trajectory(family, replica, cadence) if hasattr(module, "cadence_times") else module.trajectory(family, replica)
                    geometry[f"{cadence}/{replica}"] = sha(canonical(structural_row(row)))
                    contents.append(content_sha(row))
                    all_content.add(contents[-1])
            legacy.append({"module": module_name, "family": family,
                "tauSeconds": list(module.family_parameters(family)), "controlSha256ByReplica": controls,
                "geometrySha256": geometry, "strippedRowSha256": contents})
    require(len(legacy) == 210, "LEGACY_FAMILY_COVERAGE")
    old = data_module(OLD_DATA[-1])
    pinned = {"train-B": old.dataset("train", "B"), "dev-A": old.dataset("dev", "A"),
              "dev-B": old.dataset("dev", "B"), "probabilityMean": old.response_rows()}
    pin_checks = {}
    for name, old_rows in pinned.items():
        actual = sha(b"".join(canonical(row)+b"\n" for row in old_rows))
        pin_checks[name] = {"expected": OLD_PINS[name], "actual": actual, "pass": actual == OLD_PINS[name]}
        require(actual == OLD_PINS[name], "ORIGINAL_DATA_PIN_MISMATCH_"+name)
        all_content.update(content_sha(row) for row in old_rows)
    fresh = []
    for family in FAMILIES:
        schedule = tuple(tuple(control_at(family, t)) for t in range(1440))
        control_sha = sha(canonical(schedule))
        geometry = {f"{c}/{r}": sha(canonical(structural_row(next(row for row in rows[c]
                    if row["family"] == family and row["replicate"] == r)))) for c in ("A", "B") for r in range(4)}
        subset = [row for split in rows.values() for row in split if row["family"] == family]
        matches = {"tau": [r["family"] for r in legacy if list(family_parameters(family)) == r["tauSeconds"]],
            "control": [r["family"] for r in legacy if control_sha in r["controlSha256ByReplica"]],
            "allClockMaskReplicas": [r["family"] for r in legacy if all(geometry[k] == v for k,v in r["geometrySha256"].items())],
            "strippedRows": [content_sha(row) for row in subset if content_sha(row) in all_content]}
        nearest = min((math.sqrt(sum((a-b)**2 for x,y in zip(schedule, old_schedule) for a,b in zip(x,y))/(1440*3)), h)
                      for h, old_schedule in schedules.items())
        require(not any(matches.values()), "LEGACY_DUPLICATE")
        fresh.append({"family": family, "controlSha256": control_sha, "geometrySha256": geometry,
                      "oldMatches": matches, "minimumControlRms": nearest[0], "nearestOldControlSha256": nearest[1]})
    require(len({r["controlSha256"] for r in fresh}) == 12, "NEW_CONTROL_FAMILY_DUPLICATE")
    return {"pass": True, "oldFamilyCount": len(legacy), "oldUniqueControlScheduleCount": len(schedules),
        "oldFamilies": legacy, "freshFamilies": fresh, "archivedHeldDataPins": pin_checks,
        "comparison": "EXACT_PARAMETER_AND_CONTROL_AND_CLOCK_MASK_AND_STRIPPED_ROW_DEDUP",
        "novelty": "NEW_FIXED_COMBINATIONS_OF_OLD_PHYSICS_NOT_NEW_PHYSICAL_OR_SEMANTIC_CLASSES",
        "notCompared": "CORE_DISCRETE_TEACHER_AND_ANY_SEALED_OR_PRIVATE_DATA"}


def closed_form_state(family, seconds, direction=None):
    # Independent interval-sum solution, rather than recursive 30-second stepping.
    boundaries = [0, *switch_times(family)] if direction is None else [0, 120, 300+30*(family_index(family)%4), 900]
    points = sorted({t for t in boundaries if t < seconds} | {seconds})
    result = [.2*math.exp(-seconds/tau) for tau in family_parameters(family)]
    for left, right in zip(points, points[1:]):
        c = control_at(family, left) if direction is None else response_control(family, direction, left)
        for i, (u, tau) in enumerate(zip((c[0],c[0],c[1],c[2]), family_parameters(family))):
            result[i] += u*(math.exp(-(seconds-right)/tau)-math.exp(-(seconds-left)/tau))
    return result


def crossing(row, slot):
    times = row["timesSeconds"]
    before, onset, end = times.index(899), times.index(900), times.index(900+(60 if slot == 0 else 600))
    values = row["targets"]
    start, last = values[before][slot], values[end][slot]
    amplitude = last-start
    require(math.isfinite(amplitude) and amplitude*row["replicate"] > 0, "RESPONSE_ORACLE_AMPLITUDE")
    threshold, bracket = (start+last)/2, None
    for i in range(onset, end+1):
        if row["replicate"]*(values[i][slot]-threshold) >= 0:
            bracket = {"lowerSeconds": times[i-1]-900 if i > onset else 0,
                       "upperSeconds": times[i]-900, "lowerInclusive": i == onset}
            break
    require(bracket is not None, "RESPONSE_ORACLE_CROSSING")
    return {"family": row["family"], "direction": row["replicate"], "scale": "fast" if slot == 0 else "slow",
            "amplitude": amplitude, "threshold": threshold, "oracleT50SampleBracket": bracket,
            "trueTauSeconds": row["tauSeconds"][slot]}


def validate_rows(rows):
    require(set(rows) == {"A", "B", "probabilityMean"}, "SPLIT_KEYS")
    states_max, targets_max, event_count, bridge_count, staggered_count = 0., 0., 0, 0, 0
    for name, values in rows.items():
        expected = [(f,r) for f in FAMILIES for r in ((1,-1) if name == "probabilityMean" else range(4))]
        require([(r["family"],r["replicate"]) for r in values] == expected, "EXACT_ROW_IDENTITIES")
        require(len({content_sha(r) for r in values}) == len(values), "EXACT_ROW_DUPLICATE")
        for row in values:
            family, replica, times, events = row["family"], row["replicate"], row["timesSeconds"], row["events"]
            response = name == "probabilityMean"
            require(len(events) == len(times) == (191 if response else 96), "EVENT_COUNT")
            if not response:
                require(times == cadence_times(family,replica,name)[0], "DETERMINISTIC_CADENCE")
            else:
                require(row["stepTime"] == 900 and row["stepState"] == row["physicalStates"][times.index(900)]
                        and row["stepControl"] == response_control(family,replica,900)[0], "RESPONSE_STEP_METADATA")
            require(tuple(times[:8]) == PREFIX and times[0] == 0 and all(type(t) is int for t in times)
                    and all(a < b for a,b in zip(times,times[1:])), "EVENT_CLOCKS")
            require(row["tauSeconds"] == list(family_parameters(family)) and row["burnIn"] == 8, "ROW_CONSTANTS")
            require(row["quietIndices"] == ([31,63,190] if response else [times.index(t) for t in ANCHORS]), "QUIET_ANCHORS")
            require(len(row["targets"]) == len(events) and len(row["quietTargets"]) == 3, "TARGET_SHAPES")
            require(len(row["physicalStates"]) == len(events) == len(row["physicalControls"]), "PHYSICAL_SHAPES")
            previous, ages = 0, [0.]*16
            for i, (now, event, state, control, truth) in enumerate(zip(times, events, row["physicalStates"], row["physicalControls"], row["targets"])):
                expected_mask = [True]*16 if response else physical_mask(family, replica, now)
                ages = [0. if known else age+(now-previous)*1000 for known,age in zip(expected_mask,ages)]
                require(event["mask"] == expected_mask and all(type(v) is bool for v in event["mask"]), "EVENT_MASK")
                require(event["ageMs"] == ages and event["elapsedMs"] == (now-previous)*1000 and event["reset"] is False, "CLOCK_AGE_RESET")
                require(len(event["values"]) == len(state)+12 == len(truth) == 16 and len(control) == 3, "VECTOR_SHAPES")
                expected_control = response_control(family, replica, now) if response else control_at(family, now)
                require(control == list(expected_control), "PHYSICAL_CONTROL")
                expected_state = closed_form_state(family, now, replica if response else None)
                states_max = max(states_max, max(abs(a-b) for a,b in zip(state,expected_state)))
                labels = [(0,truth)]
                if i in row["quietIndices"]:
                    quiet_targets = row["quietTargets"][row["quietIndices"].index(i)]
                    require(len(quiet_targets) == 5, "QUIET_HORIZON_COUNT")
                    labels += list(zip(HORIZONS,quiet_targets))
                for delay, actual in labels:
                    held = [u+(x-u)*math.exp(-(delay+15)/tau) for x,u,tau in zip(expected_state,(control[0],control[0],control[1],control[2]),row["tauSeconds"])]
                    expected_target = equations().feature_means(held,control)
                    require(len(actual) == 16 and all(type(v) in (int,float) and math.isfinite(v) and 0 <= v <= 1 for v in actual), "FINITE_TARGET")
                    targets_max = max(targets_max,max(abs(a-b) for a,b in zip(actual,expected_target)))
                means = equations().raw_values(equations().feature_means(state,control))
                if not response:
                    rng = seeded("observation",family,replica,now)
                    draws = {j:float(rng.random() < means[j]) for j in BINARY}
                    require(row["eventNoiseSeedSha256"][i] == seed_hash("observation",family,replica,now), "NOISE_SEED_PIN")
                    require(all(event["values"][j] == (draws[j] if expected_mask[j] else 0.) for j in BINARY), "DETERMINISTIC_NOISE")
                for slot, (value,known) in enumerate(zip(event["values"],expected_mask)):
                    require(type(value) in (int,float) and math.isfinite(value) and (-1 if slot in SIGNED else 0) <= value <= 1, "FINITE_EVENT")
                    valid = value == 0 if not known else value == means[slot] if response or slot not in BINARY else value in (0.,1.)
                    require(valid, "OBSERVATION_VALUE")
                bridge_count += expected_mask == [j == 6 for j in range(16)]
                staggered_count += expected_mask[0] != expected_mask[1]
                previous = now; event_count += 1
    require(states_max <= 2e-12 and targets_max <= 2e-12, "ANALYTICAL_TEACHER_CLOSURE")
    common_count = 0
    for a,b in zip(rows["A"],rows["B"]):
        require(a["quietTargets"] == b["quietTargets"], "PAIRED_QUIET_TEACHER")
        lookup = {t:i for i,t in enumerate(b["timesSeconds"])}
        for i,t in enumerate(a["timesSeconds"]):
            if t not in lookup:
                continue
            j = lookup[t]; common_count += 1
            require(all(a[key][i] == b[key][j] for key in ("physicalStates","physicalControls","targets")), "COMMON_PHYSICAL_TRUTH")
            require(all(a["events"][i][key] == b["events"][j][key] for key in ("values","mask")), "COMMON_OBSERVATIONS")
    noise_differences = {}
    for name in ("A","B"):
        by_id = {(r["family"],r["replicate"]):r for r in rows[name]}
        for family in FAMILIES:
            a,b = by_id[family,2],by_id[family,3]
            require(structural_row(a) == structural_row(b) and a["targets"] == b["targets"] and a["quietTargets"] == b["quietTargets"], "NOISE_TWIN_STRUCTURE")
            differences = 0
            for ea,eb in zip(a["events"],b["events"]):
                require(all(ea["values"][j] == eb["values"][j] for j in range(16) if j not in BINARY), "NOISE_TWIN_CONTINUOUS")
                differences += sum(ea["values"][j] != eb["values"][j] for j in BINARY)
            require(differences > 0, "NONDEGENERATE_NOISE_TWIN")
            noise_differences[f"{name}/{family}"] = differences
    groups = [crossing(row,slot) for row in rows["probabilityMean"] for slot in (0,1)]
    require(len({(g["family"],g["direction"],g["scale"]) for g in groups}) == 48 and bridge_count > 0 and staggered_count > 0, "GROUP_AND_MISSINGNESS_COVERAGE")
    return {"pass": True, "rowCounts": {k:len(v) for k,v in rows.items()}, "events": event_count,
        "expectedEventScalarsPerCadence": 48*88*16, "expectedQuietScalarsPerCadence": 48*3*5*16,
        "expectedNoiseTwinScalarsPerCadence": 12*88*7, "commonPhysicalEvents": common_count,
        "confidenceOnlyEvents": bridge_count, "staggeredBodyEvents": staggered_count,
        "closedFormStateMaxAbs": states_max, "closedFormTargetMaxAbs": targets_max,
        "noiseTwinBinaryDifferenceCounts": noise_differences, "responseGroupCount": len(groups),
        "modelConstructors": 0, "modelForwards": 0, "optimizerUpdates": 0}, groups


def source_hashes():
    paths = [HERE/"holdout.py", HERE/"HOLDOUT-PROTOCOL.md"]
    paths += [HERE.parent/name/"data.py" for name in OLD_DATA]
    paths += [HERE.parent/"affect-core"/name for name in ("model.py","protocol.py")]
    paths += [HERE.parent/"affect-held-flow-learning-1"/name for name in ("PROTOCOL.md","experiment.py")]
    paths += [HERE.parent/"affect-dynamics-2/experiment.py", HERE.parent/"affect-observation-readout-1/experiment.py",
              HERE.parent/"affect-held-history-rate-1/PROTOCOL.md", ROOT/"src/affect-output-dynamics.ts"]
    paths += [HERE.parent/"affect-held-innovation-1"/name for name in
              ("PROTOCOL.md","CONTINUOUS-INNOVATION-PROTOCOL.md","CURRENT-OBSERVATION-LOSS-PROTOCOL.md","kernel.py","experiment.py")]
    return {p.relative_to(ROOT).as_posix():file_sha(p) for p in paths}


def score_dev(prediction, quiet, batch, rows, evaluator):
    """No model read: same old reductions with only the family set made explicit."""
    require([(r["family"],r["replicate"]) for r in rows] == [(f,r) for f in FAMILIES for r in range(4)], "SCORE_IDENTITIES")
    require(tuple(prediction.shape) == (48,96,16) and tuple(quiet.shape) == (48,3,5,16), "SCORE_SHAPES")
    ref, prior = evaluator.reference, evaluator.prior
    p7,q7 = ref.mapped(prediction,quiet,rows)
    y7,qy7 = ref.mapped(batch["y"],batch["qy"],rows)
    by_id = {(r["family"],r["replicate"]):i for i,r in enumerate(rows)}
    twins = [(p7[by_id[f,2],BURN_IN:]-p7[by_id[f,3],BURN_IN:]).square() for f in FAMILIES]
    return {"objective": evaluator.level_metrics(prediction,quiet,batch), "visibility": prior.strata(prediction,quiet,batch,rows),
        "eventScalarCount": prediction[:,BURN_IN:].numel(), "quietScalarCount": quiet.numel(),
        "raw16Normalized": ref.curve_stats(prediction,batch["y"],rows), "raw7": ref.curve_stats(p7,y7,rows),
        "raw16DeltaByHorizon": ref.physical_errors(prediction.double(),quiet.double(),batch["y"].double(),batch["qy"].double(),batch),
        "raw7DeltaByHorizon": ref.physical_errors(p7,q7,y7,qy7,batch),
        "raw7NoiseTwinMse": float(evaluator.torch.stack(twins).mean()), "raw7NoiseTwinScalarCount": sum(v.numel() for v in twins),
        "raw7NoiseTwinScope": "REPLICAS_2_3_POST_PREFIX_ONLY"}


def response_context(records, evaluator):
    expected = {(f,d,s) for f in FAMILIES for d in (1,-1) for s in ("fast","slow")}
    keys = [(r.get("family"),r.get("direction"),r.get("scale")) for r in records]
    required = {"amplitudeRatio","integralAbsoluteError","t50SampleBracket","oracleT50SampleBracket","latencyUpperBoundSeconds"}
    invalid = [i for i,r in enumerate(records) if not required <= r.keys() or evaluator.has_nonfinite(r)
        or not evaluator.finite(r.get("amplitudeRatio")) or not evaluator.finite(r.get("integralAbsoluteError"))
        or evaluator.absolute_crossing_distance(r) is None]
    checks = [{**r,**evaluator.response_bounds(r)} for r in records]
    unique = len(keys) == 48 and set(keys) == expected
    coverage = {"pass": unique and not invalid, "uniqueIdentities": unique, "expectedCount": 48,
        "actualCount": len(keys), "missingIdentities": [list(k) for k in sorted(expected-set(keys))],
        "unexpectedIdentities": [list(k) for k in set(keys)-expected], "duplicateCount": len(keys)-len(set(keys)),
        "invalidRecordIndices": invalid, "missingCrossingCount": sum(evaluator.absolute_crossing_distance(r) is None for r in records),
        "missingCrossingsAreQualityGate": True}
    return {"scope": "INDEPENDENT_FASTSLOW_HOLDOUT_48", "coverage": coverage, "groups": checks,
            "pass": coverage["pass"] and all(r["pass"] for r in checks)}


def relative_file(directory, name):
    require(isinstance(name,str) and Path(name).name == name and name not in ("", ".", ".."), "ARTIFACT_BASENAME")
    path = directory/name
    require(not path.is_symlink() and path.is_file() and path.resolve().parent == directory.resolve(), "ARTIFACT_PATH")
    return path


def load_frozen(manifest_path, expected_manifest_sha256):
    path = Path(manifest_path)
    require(not path.is_symlink() and path.is_file() and file_sha(path) == expected_manifest_sha256, "MANIFEST_PIN")
    manifest = json_read(path.read_bytes())
    require(manifest["format"] == FORMAT and manifest["base"] == BASE and manifest["families"] == list(FAMILIES)
            and manifest["namespace"] == NAMESPACE and manifest["seed"] == SEED, "MANIFEST_IDENTITY")
    require(manifest["sourceSha256"] == source_hashes(), "SOURCE_PINS")
    require(manifest["generatorSha256"] == file_sha(__file__) and
            manifest["protocolSha256"] == file_sha(HERE/"HOLDOUT-PROTOCOL.md"), "GENERATOR_PROTOCOL_PINS")
    require(set(manifest["files"]) == {"A","B","probabilityMean"}, "MANIFEST_FILES")
    rows = {}
    for name, pin in manifest["files"].items():
        source = relative_file(path.parent,pin["file"])
        require(file_sha(source) == pin["sha256"], "DATA_PIN_"+name)
        rows[name] = [json_read(line) for line in source.read_bytes().splitlines()]
        require(len(rows[name]) == pin["rowCount"] == (24 if name == "probabilityMean" else 48), "ROW_COUNT")
        require([sha(canonical(r)) for r in rows[name]] == pin["rowSha256"], "ROW_PINS")
    for pin in manifest["artifacts"].values():
        require(file_sha(relative_file(path.parent,pin["file"])) == pin["sha256"], "AUXILIARY_PIN")
    return manifest,rows


def freeze(output):
    output = Path(output).resolve()
    require(output.is_dir() and (output/"INDEX.md").is_file(), "PREEXISTING_EXTERNAL_INDEX")
    require(ROOT not in output.parents and "onedrive" not in str(output).lower()
            and (os.name != "nt" or output.drive.upper() != "C:"), "EXTERNAL_RUNTIME_ROOT")
    require(all(os.environ.get(k) and Path(os.environ[k]).resolve() == output/"tmp" for k in ("TEMP","TMP","TMPDIR")), "BOUND_TEMP")
    write_json(output/"once.json", {"scope":FORMAT,"status":"CLAIMED_NO_REPLAY","generatorSha256":file_sha(__file__)})
    source_before = source_hashes()
    rows = dataset()
    integrity,groups = validate_rows(rows)
    novelty = novelty_audit(rows)
    files = {}
    for name,values in rows.items():
        basename = "holdout-"+name+".jsonl"
        raw = b"".join(canonical(r)+b"\n" for r in values)
        write_new(output/basename,raw)
        files[name] = {"file":basename,"sha256":sha(raw),"rowCount":len(values),
            "rowSha256":[sha(canonical(r)) for r in values],
            "labelsSha256":sha(canonical([{k:r[k] for k in ("family","replicate","targets","quietTargets")} for r in values]))}
    frozen_labels = {"families":[family_design(f) for f in FAMILIES], "responseGroups":groups,
        "expectedGroups":[[f,d,s] for f in FAMILIES for d in (1,-1) for s in ("fast","slow")],
        "labelsSha256":{k:v["labelsSha256"] for k,v in files.items()}}
    artifacts = {}
    for name,value in (("labels-and-groups",frozen_labels),("novelty",novelty),("integrity",integrity)):
        basename = name+".json"
        write_json(output/basename,value)
        artifacts[name] = {"file":basename,"sha256":file_sha(output/basename)}
    require(source_hashes() == source_before, "SOURCE_CHANGED_DURING_FREEZE")
    manifest = {"format":FORMAT,"base":BASE,"namespace":NAMESPACE,"seed":SEED,"families":list(FAMILIES),
        "generatorSha256":file_sha(__file__),"protocolSha256":file_sha(HERE/"HOLDOUT-PROTOCOL.md"),
        "sourceSha256":source_before,"files":files,"artifacts":artifacts,
        "purpose":"EVALUATION_ONLY_AFTER_BOTH_OLD_DEV_SELECTIONS","candidateResultsConsulted":False,
        "modelExecution":"NOT_RUN","familyNovelty":"EXPLICIT_NEW_COMBINATIONS_UNDER_OLD_ANALYTICAL_PHYSICS"}
    write_json(output/"manifest.json",manifest)
    loaded,roundtrip = load_frozen(output/"manifest.json",file_sha(output/"manifest.json"))
    require(loaded == manifest and roundtrip == rows,"FROZEN_ROUNDTRIP")
    return {"status":"FROZEN_DATA_INTEGRITY_PASS","manifestSha256":file_sha(output/"manifest.json"),
        "files":{k:{s:v[s] for s in ("file","sha256","rowCount")} for k,v in files.items()},
        "integrity":integrity,"oldFamilyCount":novelty["oldFamilyCount"],"modelExecution":"NOT_RUN"}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command",required=True)
    commands.add_parser("freeze").add_argument("--output",required=True)
    verify = commands.add_parser("verify")
    verify.add_argument("--manifest",required=True); verify.add_argument("--sha256",required=True)
    args = parser.parse_args()
    if args.command == "freeze":
        result = freeze(args.output)
    else:
        _,rows = load_frozen(args.manifest,args.sha256)
        integrity,_ = validate_rows(rows)
        result = {"status":"VERIFIED_FROZEN_DATA","manifestSha256":args.sha256,"integrity":integrity,"modelExecution":"NOT_RUN"}
    require("torch" not in sys.modules, "DATA_ONLY_NO_TORCH_IMPORT")
    print(json.dumps(result,sort_keys=True,allow_nan=False))


if __name__ == "__main__":
    main()
