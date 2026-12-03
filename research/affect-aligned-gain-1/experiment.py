"""Finite CPU comparison. No profile, output, data pin or source pin is implicit."""
from __future__ import annotations

import argparse
import copy
import hashlib
import importlib.util
import json
import math
import os
from pathlib import Path
import random
import statistics
import struct
import subprocess
import sys
import time

sys.dont_write_bytecode = True
STARTED = time.monotonic()
HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
_spec = importlib.util.spec_from_file_location("fresh_experiment_data", HERE / "data.py")
data = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(data)
SEEDS = (2026111221, 2026111222, 2026111223, 2026111224, 2026111225)
ARMS = ("oldJ", "freshOnly", "U_fixed", "U_learn", "A_fixed", "A_learn")
FACTOR_ARMS = ("U_fixed", "U_learn", "A_fixed", "A_learn")
METRICS = ("filteredCurrentContinuousMse", "futureMse")
SOURCE_FILES = tuple("research/affect-aligned-gain-1/" + n for n in
                     ("PROTOCOL.md", "data.py", "experiment.py", "test_experiment.py", "kernel.py", "test_kernel.py")) + (
    "research/affect-held-innovation-1/kernel.py", "research/affect-core/model.py",
    "research/affect-core/protocol.py", "research/affect-dynamics-20261105/data.py")


def require(condition, message):
    if not condition:
        raise ValueError(message)


def canonical(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode("ascii")


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def write(path, value):
    with Path(path).open("xb") as handle:
        handle.write(canonical(value) + b"\n")
        handle.flush()
        os.fsync(handle.fileno())


def read(path):
    def pairs(items):
        result = {}
        for k, v in items:
            require(k not in result, "DUPLICATE_JSON_KEY")
            result[k] = v
        return result
    return json.loads(Path(path).read_bytes(), object_pairs_hook=pairs,
                      parse_constant=lambda _: (_ for _ in ()).throw(ValueError("NONFINITE_JSON")))


def sources():
    return {p: sha(ROOT / p) for p in SOURCE_FILES}


def source_pin():
    return hashlib.sha256(canonical(sources())).hexdigest()


def external(raw):
    p = Path(raw)
    require(p.is_absolute(), "ABSOLUTE_EXTERNAL_PATH_REQUIRED")
    p = p.resolve()
    require(p != ROOT and ROOT not in p.parents and p.drive.lower() != "c:" and
            not any("onedrive" in part.lower() for part in p.parts), "EXTERNAL_OUTPUT_REQUIRED")
    return p


def check_temp():
    paths = [external(os.environ.get(k, "")) for k in ("TEMP", "TMP", "TMPDIR")]
    require(len(set(paths)) == 1 and paths[0].is_dir(), "BOUND_TEMP3_REQUIRED")
    return str(paths[0])


def new_output(raw):
    p = external(raw)
    require(any((p.parent / name).is_file() for name in ("INDEX.md", "INDEX.json")), "PARENT_INDEX_REQUIRED")
    p.mkdir()  # Refuse existing outputs, including interrupted attempts.
    return p


class Deadline:
    def __init__(self, seconds, start=None):
        self.end = (time.monotonic() if start is None else start) + seconds

    def check(self):
        if time.monotonic() >= self.end:
            raise TimeoutError("FIXED_TIME_BUDGET_EXHAUSTED_NO_TRUNCATION")
        return self.end - time.monotonic()


def plan():
    return {"profile": "aligned-small-v1", "hiddenSize": 32, "seeds": list(SEEDS), "arms": list(ARMS),
            "epochs": 14, "selectionSteps": [42, 84, 126], "batchSize": 16, "updatesPerArm": 126,
            "events": data.EVENTS, "burnIn": data.BURN_IN, "threads": 1, "device": "cpu",
            "maxSeconds": 2400, "optimizer": {"lr": .001, "betas": [.9, .999], "eps": 1e-8,
            "weightDecay": 0., "clipGradNorm": 1.}, "compatibilityTolerance": .05}


def prepare(args):
    check_temp()
    require(args.source_pin == source_pin(), "SOURCE_PIN_MISMATCH")
    out = new_output(args.output)
    manifest = {"namespace": data.NAMESPACE, "plan": plan(), "sourceSha256": sources(),
                "sourcePin": source_pin(), "splits": {}}
    for split, families in data.FAMILIES.items():
        rows = data.dataset(split)
        write(out / (split + ".json"), rows)
        manifest["splits"][split] = {"families": list(families), "rows": len(rows),
            "file": split + ".json", "sha256": sha(out / (split + ".json")), "coverage": data.coverage(rows)}
    write(out / "manifest.json", manifest)
    return {"manifestSha256": sha(out / "manifest.json"), "sourcePin": source_pin(),
            "status": "DATA_PREPARED_TRAINING_NOT_RUN"}


def load_manifest(path, expected):
    p = external(path)
    require(sha(p) == expected, "DATA_MANIFEST_PIN_MISMATCH")
    m = read(p)
    require(m["namespace"] == data.NAMESPACE and m["plan"] == plan() and
            m["sourceSha256"] == sources() and m["sourcePin"] == source_pin(), "FROZEN_SOURCE_OR_PLAN_MISMATCH")
    require(set(m["splits"]) == set(data.FAMILIES), "SPLIT_SET")
    for split, families in data.FAMILIES.items():
        info = m["splits"][split]
        require(info["file"] == split + ".json" and info["families"] == list(families) and
                info["rows"] == len(families) * len(data.VIEWS) * len(data.REPLICAS), "SPLIT_IDENTITY")
    return p, m


def validate_rows(rows, split):
    expected = {(f, v, r) for f in data.FAMILIES[split] for v in data.VIEWS for r in data.REPLICAS}
    keys = [(r["family"], r["view"], r["replica"]) for r in rows]
    require(len(keys) == len(expected) and set(keys) == expected, "EXACT_FAMILY_VIEW_REPLICA_SET")
    require(all(r["namespace"] == data.NAMESPACE and r["burnIn"] == data.BURN_IN and
            len(r["events"]) == len(r["currentMeans"]) == len(r["futureMeans"]) == data.EVENTS
            for r in rows), "FIXED_ROW_GEOMETRY")


def open_split(manifest_path, manifest, split):
    path = manifest_path.parent / manifest["splits"][split]["file"]
    require(sha(path) == manifest["splits"][split]["sha256"], "DATA_BYTES_MISMATCH")
    rows = read(path)
    validate_rows(rows, split)
    return rows


def require_selections(selections):
    require({(r["seed"], r["arm"]) for r in selections} ==
            {(s, a) for s in SEEDS for a in ARMS} and len(selections) == len(SEEDS) * len(ARMS),
            "ALL_THIRTY_SELECTIONS_REQUIRED")


def open_test(manifest_path, manifest, selection_path, selection_sha):
    require(sha(selection_path) == selection_sha, "SELECTION_PIN_MISMATCH")
    frozen = read(selection_path)
    require(frozen["sourcePin"] == source_pin() and frozen["testOpened"] is False, "SEALED_BOUNDARY")
    require_selections(frozen["selections"])
    for item in frozen["selections"]:
        require(sha(Path(selection_path).parent / item["directory"] / "weights.f32le") ==
                item["weightsSha256"], "SELECTED_WEIGHT_PIN")
    return open_split(manifest_path, manifest, "test")


_KERNEL = None
_ALIGNED = None


def kernel():
    global _KERNEL
    if _KERNEL is None:
        spec = importlib.util.spec_from_file_location("fresh_experiment_kernel",
                    ROOT / "research/affect-held-innovation-1/kernel.py")
        _KERNEL = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(_KERNEL)
        _KERNEL.torch.set_num_threads(1)
        _KERNEL.torch.set_num_interop_threads(1)
        _KERNEL.torch.use_deterministic_algorithms(True)
    return _KERNEL


def aligned_kernel():
    global _ALIGNED
    if _ALIGNED is None:
        kernel()
        spec = importlib.util.spec_from_file_location("aligned_experiment_kernel", HERE / "kernel.py")
        _ALIGNED = importlib.util.module_from_spec(spec)
        sys.modules[spec.name] = _ALIGNED
        spec.loader.exec_module(_ALIGNED)
    return _ALIGNED


def flags(arm):
    return {"aligned": arm.startswith("A_"), "learned_gain": arm.endswith("_learn")}


def make_model(arm, hidden):
    require(arm in ARMS, "REGISTERED_ARM")
    if arm in FACTOR_ARMS:
        return aligned_kernel().AlignedGainObservationFlow(hidden, **flags(arm))
    return kernel().model_class(continuous_innovation=True, fresh_innovation=arm == "freshOnly",
                                coalesced_checks=True)(hidden)


def model_io(arm):
    return aligned_kernel() if arm in FACTOR_ARMS else kernel()


def step_model(model, inputs, state, elapsed, ages, *, event=True):
    if isinstance(model, aligned_kernel().AlignedGainObservationFlow):
        return model.step(inputs, state, elapsed, age_ms=ages, event=event)
    return model.step(inputs, state, elapsed, event=event)


def tensor_pin(tensors):
    h = hashlib.sha256()
    for name, value in tensors.items():
        flat = value.detach().cpu().reshape(-1).tolist()
        h.update(name.encode("ascii"))
        h.update(struct.pack("<" + str(len(flat)) + "f", *flat))
    return h.hexdigest()


def copy_weights(model, weights):
    k = kernel()
    tensors = model.export_tensors()
    require(set(weights) <= set(tensors), "COMMON_PARAMETER_LAYOUT")
    with k.torch.no_grad():
        for name, source in weights.items():
            require(tensors[name].shape == source.shape, "COMMON_PARAMETER_SHAPE")
            tensors[name].copy_(source)
        extra = [tensors[name] for name in tensors if name not in weights]
        require(sum(p.numel() for p in extra) in (0, 52) and
                all(bool((p == 0).all()) for p in extra), "ZERO_INITIAL_GAIN_ONLY")
    require(tensor_pin({name: tensors[name] for name in weights}) == tensor_pin(weights),
            "PAIRED_COMMON_INITIALIZATION")


def pack(rows):
    k = kernel()
    # event_input is the existing public encoding; audit/current/future never enter it.
    encode = sys.modules["protocol"].event_input
    return (k.torch.tensor([[encode(e) for e in r["events"]] for r in rows]).transpose(0, 1),
            k.torch.tensor([[e["elapsedMs"] for e in r["events"]] for r in rows],
                           dtype=k.torch.float64).transpose(0, 1),
            k.torch.tensor([r["currentMeans"] for r in rows]).transpose(0, 1),
            k.torch.tensor([r["futureMeans"] for r in rows]).transpose(0, 1),
            k.torch.tensor([[e["ageMs"] for e in r["events"]] for r in rows],
                           dtype=k.torch.float64).transpose(0, 1))


def roll(model, packed, deadline, exposure_counter=None, *, quiet=False):
    k = kernel()
    inputs, elapsed, _, _, ages = packed
    state = model.initial(inputs.shape[1])
    current, future, probes = [], [], {}
    diagnostics = k.torch.zeros((inputs.shape[1], 7), dtype=k.torch.int64)
    factor = isinstance(model, aligned_kernel().AlignedGainObservationFlow)
    for i in range(inputs.shape[0]):
        deadline.check()
        pred, state = step_model(model, inputs[i], state, elapsed[i], ages[i])
        if factor:
            diagnostics += state.diagnostics
        if exposure_counter is not None:
            exposure_counter["eventExposures"] += inputs.shape[1]
            if factor:
                for name, count in zip(aligned_kernel().DIAGNOSTIC_NAMES, state.diagnostics.sum(0).tolist()):
                    exposure_counter["diagnostics"][name] += count
        current.append(k.normalized(k.decoded(model.head(state.h))))
        future.append(k.normalized(pred))
        if quiet and i in data.QUIET_ANCHORS:
            predictions = []
            for q in data.QUIET_HORIZONS:
                deadline.check()
                # Independent clones prevent cumulative 5+15+30-second queries.
                quiet_ages = ages[i] + q * 1000
                quiet_input = inputs[i].clone()
                quiet_input[:, 32:] = k.torch.tensor([[min(1., math.log1p(v) / math.log1p(3600000))
                    for v in row] for row in quiet_ages.tolist()], dtype=inputs.dtype)
                _, silent = step_model(model, quiet_input, state.clone(),
                    elapsed.new_full((inputs.shape[1],), q * 1000), quiet_ages, event=False)
                predictions.append(k.normalized(k.decoded(model.head(silent.h))))
            probes[i] = k.torch.stack(predictions)
    return k.torch.stack(current), k.torch.stack(future), probes, diagnostics


def score(model, rows, deadline, *, trace=False):
    k = kernel()
    per_row, traces, noise_outputs, quiet_rows = [], [], {}, []
    diagnostic_totals = {name: 0 for name in aligned_kernel().DIAGNOSTIC_NAMES}
    factor = isinstance(model, aligned_kernel().AlignedGainObservationFlow)
    model.eval()
    with k.torch.no_grad():
        for start in range(0, len(rows), 16):
            block = rows[start:start + 16]
            batch = pack(block)
            current, future, probes, diagnostics = roll(model, batch, deadline, quiet=True)
            burn = block[0]["burnIn"]
            current_errors = ((current[burn:, :, data.CONTINUOUS] - batch[2][burn:, :, data.CONTINUOUS]) ** 2).mean(2)
            future_errors = ((future[burn:] - batch[3][burn:]) ** 2).mean(2)
            require(bool(k.torch.isfinite(current_errors).all() & k.torch.isfinite(future_errors).all()), "FINITE_SCORE")
            for name, count in zip(aligned_kernel().DIAGNOSTIC_NAMES, diagnostics.sum(0).tolist()):
                diagnostic_totals[name] += count
            for j, row in enumerate(block):
                noise_outputs[(row["family"], row["view"], row["replica"])] = future[burn:, j].detach().clone()
                record = {"family": row["family"], "view": row["view"], "replica": row["replica"],
                          METRICS[0]: current_errors[:, j].mean().item(),
                          METRICS[1]: future_errors[:, j].mean().item(), "futureByControlSwitch": {}}
                for changed in (False, True):
                    indices = [i - burn for i in range(burn, len(row["events"]))
                               if row["futureControlChanged"][i] == changed]
                    record["futureByControlSwitch"][str(changed).lower()] = {
                        "frames": len(indices), "mse": future_errors[indices, j].mean().item() if indices else None}
                per_row.append(record)
                for probe in row["quiet"]:
                    values = probes[probe["index"]][:, j, data.CONTINUOUS]
                    target = k.torch.tensor(probe["means"])[:, data.CONTINUOUS]
                    errors = ((values - target) ** 2).mean(1)
                    require(bool(k.torch.isfinite(errors).all()), "FINITE_QUIET_SCORE")
                    for q, changed, error in zip(probe["horizons"], probe["controlChanged"], errors.tolist()):
                        quiet_rows.append({"family": row["family"], "view": row["view"], "replica": row["replica"],
                            "anchor": probe["index"], "horizonSeconds": q, "controlChanged": changed, "mse": error})
            if trace:
                traces.extend(k.torch.cat((current[burn:, :, data.CONTINUOUS], future[burn:]), -1)
                              .transpose(0, 1).reshape(len(block), -1).tolist())
    family = []
    for f, v in sorted({(r["family"], r["view"]) for r in rows}):
        group = [r for r in per_row if r["family"] == f and r["view"] == v]
        family.append({"family": f, "view": v, **{m: statistics.mean(r[m] for r in group) for m in METRICS}})
    noise = [{"family": f, "view": v,
              "noiseTwinFutureMse": ((noise_outputs[(f, v, 0)] - noise_outputs[(f, v, 1)]) ** 2).mean().item()}
             for f, v in sorted({(r["family"], r["view"]) for r in rows})
             if (f, v, 0) in noise_outputs and (f, v, 1) in noise_outputs]
    return {"byFamily": family, "byView": {v: {m: statistics.mean(r[m] for r in family if r["view"] == v)
              for m in METRICS} for v in sorted({r["view"] for r in rows})},
            **{m: statistics.mean(r[m] for r in family) for m in METRICS},
            "noiseTwinByFamily": noise, "futureByControlSwitchRows": per_row,
            "quietRows": quiet_rows, "modelDiagnostics": diagnostic_totals if factor else None,
            **({"trace": traces} if trace else {})}


def train_arm(seed, arm, initial, train, dev, config, out, deadline, progress=None):
    k = kernel()
    model = make_model(arm, config["hiddenSize"])
    copy_weights(model, initial)
    full_initial_pin = tensor_pin(model.export_tensors())
    expected_parameters = 3 * config["hiddenSize"] ** 2 + 100 * config["hiddenSize"] + 32 + (52 if arm.endswith("_learn") else 0)
    require(sum(p.numel() for p in model.parameters()) == expected_parameters, "EXACT_PARAMETER_BUDGET")
    opt = config["optimizer"]
    optimizer = k.torch.optim.Adam(model.parameters(), lr=opt["lr"], betas=tuple(opt["betas"]),
                                    eps=opt["eps"], weight_decay=opt["weightDecay"], foreach=False, fused=False)
    history, nonzero = [], set()
    counters = {"updates": 0, "optimizerAttempts": 0, "optimizerInFlight": False,
                "trajectoryExposures": 0, "eventExposures": 0, "lossFrames": 0,
                "diagnostics": {name: 0 for name in aligned_kernel().DIAGNOSTIC_NAMES} if arm in FACTOR_ARMS else None}
    if progress is None:
        progress = {}
    progress.update(seed=seed, arm=arm, actual=counters, phase="initialDev")
    best, chosen, peak_grad = math.inf, None, 0.
    init_dev = score(model, dev, deadline)
    for epoch in range(1, config["epochs"] + 1):
        order = list(range(len(train)))
        random.Random(seed * 1000 + epoch).shuffle(order)
        for start in range(0, len(order), config["batchSize"]):
            deadline.check()
            rows = [train[i] for i in order[start:start + config["batchSize"]]]
            progress.update(epoch=epoch, batchStart=start, phase="forward", batchRows=len(rows))
            counters["trajectoryExposures"] += len(rows)
            batch = pack(rows)
            model.train()
            optimizer.zero_grad(set_to_none=True)
            _, future, _, _ = roll(model, batch, deadline, counters)
            burn = rows[0]["burnIn"]
            loss = ((future[burn:] - batch[3][burn:]) ** 2).mean()
            require(bool(k.torch.isfinite(loss)), "FINITE_TRAIN_LOSS")
            counters["lossFrames"] += len(rows) * (len(rows[0]["events"]) - burn)
            progress["phase"] = "backward"
            loss.backward()
            for name, parameter in model.named_parameters():
                require(parameter.grad is not None and bool(k.torch.isfinite(parameter.grad).all()), "FINITE_CONNECTED_GRADIENT")
                if bool((parameter.grad != 0).any()):
                    nonzero.add(name)
            norm = k.torch.nn.utils.clip_grad_norm_(model.parameters(), opt["clipGradNorm"], error_if_nonfinite=True)
            peak_grad = max(peak_grad, norm.item())
            deadline.check()
            progress["phase"] = "optimizer"
            counters["optimizerAttempts"] += 1
            counters["optimizerInFlight"] = True
            optimizer.step()
            counters["updates"] += 1
            counters["optimizerInFlight"] = False
            require(all(bool(k.torch.isfinite(p).all()) for p in model.parameters()), "FINITE_UPDATED_WEIGHTS")
            if counters["updates"] in config["selectionSteps"]:
                progress["phase"] = "devSelection"
                dev_score = score(model, dev, deadline)
                history.append({"epoch": epoch, "update": counters["updates"], "dev": dev_score})
                if dev_score["futureMse"] < best:
                    best, chosen = dev_score["futureMse"], (epoch, counters["updates"], k.snapshot(model))
    require(counters["updates"] == config["updatesPerArm"] and chosen is not None, "FIXED_UPDATE_BUDGET")
    progress["phase"] = "export"
    final_pin = tensor_pin(model.export_tensors())
    selected_epoch, selected_update, weights = chosen
    directory = f"{seed}-{arm}"
    manifest = model_io(arm).export_model(out / directory, model, weights)
    # Preserve the terminal weights as well as the dev-selected artifact.
    final_manifest = model_io(arm).export_model(out / (directory + "-final"), model, k.snapshot(model))
    progress["phase"] = "completed"
    return {"seed": seed, "arm": arm, "directory": directory, "selectedEpoch": selected_epoch,
            "selectedUpdate": selected_update, "weightsSha256": manifest["weightsSha256"], "format": manifest["format"],
            "finalWeightsSha256": final_manifest["weightsSha256"], "finalTensorPin": final_pin,
            "initialCommonTensorPin": tensor_pin(initial), "initialFullTensorPin": full_initial_pin,
            "selectedTensorPin": tensor_pin(weights),
            "parameters": sum(p.numel() for p in model.parameters()), "actual": counters,
            "gradientNamesEverNonzero": sorted(nonzero), "gradientNames": [n for n, _ in model.named_parameters()],
            "maxPreclipGradientNorm": peak_grad, "initialDev": init_dev, "selectionHistory": history}


def paired_difference(result, seed, candidate, baseline, views):
    a, b = (result[f"{seed}-{arm}"] for arm in (candidate, baseline))
    return statistics.mean(a["byView"][v]["futureMse"] - b["byView"][v]["futureMse"] for v in views)


def contrast(result, candidate, baseline, views):
    differences = [paired_difference(result, seed, candidate, baseline, views) for seed in SEEDS]
    return {"candidate": candidate, "baseline": baseline, "views": list(views),
            "pairedSeedDifferences": dict(zip(map(str, SEEDS), differences)),
            "meanDifference": statistics.mean(differences), "sdDifference": statistics.stdev(differences),
            "range": [min(differences), max(differences)], "seedsImproved": sum(d < 0 for d in differences),
            "directionalBenefit": all(d < 0 for d in differences)}


def compare(results):
    alignment = contrast(results, "A_learn", "U_learn", ("delayed_new", "noisy_delayed"))
    gain = contrast(results, "A_learn", "A_fixed", ("noisy_async", "noisy_delayed"))
    compatibility = []
    for seed in SEEDS:
        b, c = (results[f"{seed}-{a}"] for a in ("oldJ", "A_learn"))
        regressions = [{"view": v, "metric": m, "baseline": b["byView"][v][m], "candidate": c["byView"][v][m]}
                       for v in data.VIEWS for m in METRICS
                       if c["byView"][v][m] > 1.05 * b["byView"][v][m]]
        compatibility.append({"seed": seed, "regressionsOverFivePercent": regressions})
    contrasts = {f"{a}-{b}": contrast(results, a, b, data.VIEWS) for a, b in
                 (("U_learn", "U_fixed"), ("A_learn", "A_fixed"),
                  ("A_fixed", "U_fixed"), ("A_learn", "U_learn"),
                  ("U_fixed", "oldJ"), ("freshOnly", "oldJ"), ("A_learn", "oldJ"))}
    interactions = {str(seed): paired_difference(results, seed, "A_learn", "A_fixed", data.VIEWS) -
                    paired_difference(results, seed, "U_learn", "U_fixed", data.VIEWS) for seed in SEEDS}
    paired = []
    for seed in SEEDS:
        table = {a: {(r["family"], r["view"]): r for r in results[f"{seed}-{a}"]["byFamily"]} for a in ARMS}
        keys = set(table["oldJ"])
        require(all(set(t) == keys for t in table.values()), "PAIRED_FAMILY_KEYS")
        for identity in sorted(keys):
            paired.append({"seed": seed, "family": identity[0], "view": identity[1],
                "differences": {f"{a}-{b}": {m: table[a][identity][m] - table[b][identity][m] for m in METRICS}
                    for a, b in (("A_learn", "U_learn"), ("A_learn", "A_fixed"),
                                 ("A_fixed", "U_fixed"), ("U_learn", "U_fixed"),
                                 ("U_fixed", "oldJ"), ("freshOnly", "oldJ"), ("A_learn", "oldJ"))}})
    compatible = all(not r["regressionsOverFivePercent"] for r in compatibility)
    benefit = alignment["directionalBenefit"] and gain["directionalBenefit"]
    return {"alignment": alignment, "conditionalGain": gain, "overallCompatible": compatible,
            "scopeDirectionalBenefit": benefit, "compatibilityBySeed": compatibility,
            "allViewContrasts": contrasts, "factorialInteractionBySeed": interactions,
            "pairedFamilyDifferences": paired,
            "decision": "TRADEOFF" if not compatible else "SCOPE_DIRECTIONAL_BENEFIT" if benefit else "NO_BENEFIT",
            "qualityAcceptance": "NOT_ESTABLISHED"}


def load_selected(out, item):
    if item["arm"] in FACTOR_ARMS:
        return aligned_kernel().load_model(out / item["directory"], item["weightsSha256"], **flags(item["arm"]))[0]
    return kernel().load_model(out / item["directory"], item["weightsSha256"],
                               continuous_innovation=True, fresh_innovation=item["arm"] == "freshOnly",
                               coalesced_checks=True)[0]


def cold(args):
    check_temp()
    require(sha(args.job) == args.job_sha, "COLD_JOB_PIN")
    job = read(args.job)
    require(job["sourcePin"] == source_pin(), "COLD_SOURCE_PIN")
    deadline = Deadline(job["maxSeconds"], STARTED)
    mp, manifest = load_manifest(job["manifest"], job["manifestSha256"])
    rows = open_split(mp, manifest, "dev")
    rows = [rows[i] for i in (0, 2, 4, 6, 8, 10)]
    out = Path(args.job).parent
    result = {}
    for item in job["selections"]:
        deadline.check()
        result[item["directory"]] = score(load_selected(out, item), rows, deadline, trace=True)["trace"]
    write(out / "cold-actual.json", result)
    write(out / "cold-child.json", {"status": "COMPLETED", "pid": os.getpid(), "parentPid": os.getppid(),
          "sourcePin": source_pin(), "models": len(result), "python": sys.version,
          "torch": str(kernel().torch.__version__), "threads": kernel().torch.get_num_threads()})


def run_cold_child(command, env, out, deadline):
    """One owned interpreter handle; no PID search, shell or unrelated cleanup."""
    remaining = deadline.check()
    require(remaining > 8, "INSUFFICIENT_COLD_SETTLEMENT_BUDGET")
    process = None
    receipt = {"identity": "OWNED_POPEN_HANDLE", "startedUnixNs": time.time_ns(),
               "executable": command[0], "pid": None, "returncode": None,
               "timeout": False, "ownedKillRequested": False, "settled": False}
    with (out / "cold-stdout.txt").open("xb") as stdout, (out / "cold-stderr.txt").open("xb") as stderr:
        try:
            process = subprocess.Popen(command, env=env, stdin=subprocess.DEVNULL, stdout=stdout, stderr=stderr,
                creationflags=subprocess.CREATE_NO_WINDOW if os.name == "nt" else 0)
            receipt["pid"] = process.pid
            try:
                receipt["returncode"] = process.wait(timeout=remaining - 5)
            except subprocess.TimeoutExpired:
                receipt["timeout"] = True
                raise TimeoutError("OWNED_COLD_CHILD_TIMEOUT")
            require(receipt["returncode"] == 0, "COLD_CHILD_FAILED")
        finally:
            if process is not None:
                if process.poll() is None:
                    receipt["ownedKillRequested"] = True
                    try:
                        process.kill()
                        process.wait(timeout=2)
                    except BaseException as cleanup:
                        receipt["cleanupError"] = type(cleanup).__name__ + ": " + str(cleanup)
                receipt["settled"] = process.poll() is not None
                receipt["returncode"] = process.returncode
            receipt["endedUnixNs"] = time.time_ns()
            write(out / "cold-process.json", receipt)
    return receipt


def cold_check(out, manifest_path, manifest_sha, selections, dev, deadline):
    references = {item["directory"]: score(load_selected(out, item), [dev[i] for i in (0, 2, 4, 6, 8, 10)],
                                          deadline, trace=True)["trace"] for item in selections}
    write(out / "cold-reference.json", references)
    job = {"sourcePin": source_pin(), "manifest": str(manifest_path), "manifestSha256": manifest_sha,
           "selections": selections, "maxSeconds": deadline.check()}
    write(out / "cold-job.json", job)
    env = os.environ.copy()
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    executable = sys.executable
    if os.name == "nt":
        # Use the actual interpreter as the owned child, not a venv launcher proxy.
        executable = sys._base_executable
        env["__PYVENV_LAUNCHER__"] = sys.executable
    command = [executable, "-B", str(Path(__file__).resolve()), "cold",
               "--job", str(out / "cold-job.json"), "--job-sha", sha(out / "cold-job.json")]
    physical = run_cold_child(command, env, out, deadline)
    deadline.check()
    child = read(out / "cold-child.json")
    require(child["status"] == "COMPLETED" and child["pid"] == physical["pid"] and
            child["models"] == len(selections) and child["sourcePin"] == source_pin(), "COLD_CHILD_IDENTITY")
    actual = read(out / "cold-actual.json")
    require(set(actual) == set(references), "COLD_KEYS")
    maximum = 0.
    for key in references:
        require(len(actual[key]) == len(references[key]), "COLD_ROW_COUNT")
        for a, b in zip(actual[key], references[key]):
            require(len(a) == len(b), "COLD_TRACE_LENGTH")
            maximum = max(maximum, max(abs(x - y) for x, y in zip(a, b)))
    require(maximum <= 1e-7, "COLD_PARITY")
    return {"maxAbsDifference": maximum, "tolerance": 1e-7, "childReturncode": physical["returncode"], "physicalChild": physical,
            "childReceiptSha256": sha(out / "cold-child.json"),
            "actualSha256": sha(out / "cold-actual.json"), "referenceSha256": sha(out / "cold-reference.json")}


def run(args):
    temp = check_temp()
    require(args.source_pin == source_pin(), "SOURCE_PIN_MISMATCH")
    out = new_output(args.output)
    deadline = Deadline(plan()["maxSeconds"], STARTED)
    receipt = {"status": "STARTED", "sourcePin": source_pin(), "sourceSha256": sources(),
               "manifestSha256": args.manifest_sha, "plan": plan(), "tempRoot": temp}
    write(out / "run-plan.json", receipt)
    try:
        mp, manifest = load_manifest(args.manifest, args.manifest_sha)
        train = open_split(mp, manifest, "train")
        dev = open_split(mp, manifest, "dev")
        k = kernel()
        receipt["environment"] = {"python": sys.version, "torch": str(k.torch.__version__),
                                 "device": "cpu", "threads": k.torch.get_num_threads()}
        selections = []
        receipt["completedFits"] = []
        for si, seed in enumerate(SEEDS):
            deadline.check()
            k.torch.manual_seed(seed)
            initial = k.snapshot(make_model("oldJ", plan()["hiddenSize"]))
            for arm in ARMS[si % len(ARMS):] + ARMS[:si % len(ARMS)]:
                receipt["activeFit"] = {"seed": seed, "arm": arm, "phase": "construct"}
                item = train_arm(seed, arm, initial, train, dev, plan(), out, deadline, receipt["activeFit"])
                selections.append(item)
                write(out / (item["directory"] + "-training.json"), item)
                receipt["completedFits"].append({"directory": item["directory"], "actual": item["actual"],
                                                "trainingSha256": sha(out / (item["directory"] + "-training.json"))})
        require_selections(selections)
        # Availability/dedup decisions are weight-independent and shared by all four factorial arms.
        expected = [r["actual"]["diagnostics"] for r in selections if r["arm"] in FACTOR_ARMS]
        require(all(d == expected[0] for d in expected), "FACTORIAL_EXPOSURE_MISMATCH")
        write(out / "selections.json", {"sourcePin": source_pin(), "testOpened": False, "selections": selections})
        selection_sha = sha(out / "selections.json")
        deadline.check()
        test = open_test(mp, manifest, out / "selections.json", selection_sha)
        write(out / "test-opened.json", {"selectionSha256": selection_sha, "testSha256": manifest["splits"]["test"]["sha256"]})
        results = {}
        for item in selections:
            deadline.check()
            results[item["directory"]] = score(load_selected(out, item), test, deadline)
        write(out / "test-metrics.json", results)
        receipt.update({"comparison": compare(results), "selectionSha256": selection_sha,
                        "testMetricsSha256": sha(out / "test-metrics.json"),
                        "coldLoad": cold_check(out, mp, args.manifest_sha, selections, dev, deadline)})
        deadline.check()
        receipt["status"] = "COMPLETED"
    except BaseException as exc:
        receipt.update(status="INCOMPLETE_NOT_ACCEPTED", error=type(exc).__name__ + ": " + str(exc))
        raise
    finally:
        receipt["elapsedSeconds"] = time.monotonic() - STARTED
        write(out / "result.json", receipt)
    return receipt


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    subs = parser.add_subparsers(dest="command", required=True)
    for name in ("prepare", "run"):
        p = subs.add_parser(name)
        p.add_argument("--profile", choices=("aligned-small-v1",), required=True)
        p.add_argument("--output", required=True)
        p.add_argument("--source-pin", required=True)
        if name == "run":
            p.add_argument("--manifest", required=True)
            p.add_argument("--manifest-sha", required=True)
    p = subs.add_parser("cold")
    p.add_argument("--job", required=True)
    p.add_argument("--job-sha", required=True)
    subs.add_parser("pin")
    args = parser.parse_args()
    if args.command == "pin":
        print(source_pin())
    elif args.command == "cold":
        cold(args)
    else:
        print(json.dumps(prepare(args) if args.command == "prepare" else run(args), allow_nan=False))


if __name__ == "__main__":
    main()
