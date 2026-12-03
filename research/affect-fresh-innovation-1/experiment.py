"""Finite CPU comparison. No profile, output, data pin or source pin is implicit."""
from __future__ import annotations

import argparse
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
SEEDS = (2026111201, 2026111202)
ARMS = ("oldJ", "freshOnly")
METRICS = ("filteredCurrentContinuousMse", "futureMse")
SOURCE_FILES = tuple("research/affect-fresh-innovation-1/" + n for n in
                     ("PROTOCOL.md", "data.py", "experiment.py", "test_experiment.py")) + (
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
    return {"profile": "small-v1", "hiddenSize": 32, "seeds": list(SEEDS), "arms": list(ARMS),
            "epochs": 21, "selectionEpochs": [7, 14, 21], "batchSize": 16, "updatesPerArm": 126,
            "events": data.EVENTS, "burnIn": data.BURN_IN, "threads": 1, "device": "cpu",
            "maxSeconds": 600, "optimizer": {"lr": .001, "betas": [.9, .999], "eps": 1e-8,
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
            "file": split + ".json", "sha256": sha(out / (split + ".json"))}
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
            {(s, a) for s in SEEDS for a in ARMS} and len(selections) == 4, "ALL_FOUR_SELECTIONS_REQUIRED")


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


def make_model(arm, hidden):
    require(arm in ARMS, "REGISTERED_ARM")
    return kernel().model_class(continuous_innovation=True, fresh_innovation=arm == "freshOnly",
                                coalesced_checks=True)(hidden)


def tensor_pin(tensors):
    h = hashlib.sha256()
    for name, value in tensors.items():
        flat = value.detach().cpu().reshape(-1).tolist()
        h.update(name.encode("ascii"))
        h.update(struct.pack("<" + str(len(flat)) + "f", *flat))
    return h.hexdigest()


def copy_weights(model, weights):
    k = kernel()
    require(list(model.export_tensors()) == list(weights), "PARAMETER_LAYOUT")
    with k.torch.no_grad():
        for name, p in model.export_tensors().items():
            require(p.shape == weights[name].shape, "PARAMETER_SHAPE")
            p.copy_(weights[name])


def pack(rows):
    k = kernel()
    # event_input is the existing public encoding; audit/current/future never enter it.
    encode = sys.modules["protocol"].event_input
    return (k.torch.tensor([[encode(e) for e in r["events"]] for r in rows]).transpose(0, 1),
            k.torch.tensor([[e["elapsedMs"] for e in r["events"]] for r in rows],
                           dtype=k.torch.float64).transpose(0, 1),
            k.torch.tensor([r["currentMeans"] for r in rows]).transpose(0, 1),
            k.torch.tensor([r["futureMeans"] for r in rows]).transpose(0, 1))


def roll(model, packed, deadline, exposure_counter=None):
    k = kernel()
    inputs, elapsed, _, _ = packed
    state = model.initial(inputs.shape[1])
    current, future = [], []
    for i in range(inputs.shape[0]):
        deadline.check()
        pred, state = model.step(inputs[i], state, elapsed[i])
        if exposure_counter is not None:
            exposure_counter["eventExposures"] += inputs.shape[1]
        # Filtered/post-observation estimate, not step(return_current=True)'s prior.
        current.append(k.normalized(k.decoded(model.head(state.h))))
        future.append(k.normalized(pred))
    return k.torch.stack(current), k.torch.stack(future)


def score(model, rows, deadline, *, trace=False):
    k = kernel()
    per_row, traces, noise_outputs = [], [], {}
    model.eval()
    with k.torch.no_grad():
        for start in range(0, len(rows), 16):
            block = rows[start:start + 16]
            batch = pack(block)
            current, future = roll(model, batch, deadline)
            burn = block[0]["burnIn"]
            c = ((current[burn:, :, data.CONTINUOUS] - batch[2][burn:, :, data.CONTINUOUS]) ** 2).mean((0, 2))
            f = ((future[burn:] - batch[3][burn:]) ** 2).mean((0, 2))
            require(bool(k.torch.isfinite(c).all() & k.torch.isfinite(f).all()), "FINITE_SCORE")
            for j, row in enumerate(block):
                noise_outputs[(row["family"], row["view"], row["replica"])] = future[burn:, j].detach().clone()
                per_row.append({"family": row["family"], "view": row["view"], "replica": row["replica"],
                                METRICS[0]: c[j].item(), METRICS[1]: f[j].item()})
            if trace:
                traces.extend(k.torch.cat((current[burn:, :, data.CONTINUOUS], future[burn:]), -1)
                              .transpose(0, 1).reshape(len(block), -1).tolist())
    family = []
    for f, v in sorted({(r["family"], r["view"]) for r in rows}):
        group = [r for r in per_row if r["family"] == f and r["view"] == v]
        family.append({"family": f, "view": v, **{m: statistics.mean(r[m] for r in group) for m in METRICS}})
    result = {"byFamily": family, "byView": {v: {m: statistics.mean(r[m] for r in family if r["view"] == v)
              for m in METRICS} for v in sorted({r["view"] for r in rows})},
              **{m: statistics.mean(r[m] for r in family) for m in METRICS}}
    noise = [{"family": f, "view": v,
              "noiseTwinFutureMse": ((noise_outputs[(f, v, 0)] - noise_outputs[(f, v, 1)]) ** 2).mean().item()}
             for f, v in sorted({(r["family"], r["view"]) for r in rows})
             if (f, v, 0) in noise_outputs and (f, v, 1) in noise_outputs]
    result["noiseTwinByFamily"] = noise
    if trace:
        result["trace"] = traces
    return result


def train_arm(seed, arm, initial, train, dev, config, out, deadline, progress=None):
    k = kernel()
    model = make_model(arm, config["hiddenSize"])
    copy_weights(model, initial)
    require(tensor_pin(model.export_tensors()) == tensor_pin(initial), "PAIRED_INITIALIZATION")
    opt = config["optimizer"]
    optimizer = k.torch.optim.Adam(model.parameters(), lr=opt["lr"], betas=tuple(opt["betas"]),
                                    eps=opt["eps"], weight_decay=opt["weightDecay"], foreach=False, fused=False)
    history, nonzero = [], set()
    counters = {"updates": 0, "optimizerAttempts": 0, "optimizerInFlight": False,
                "trajectoryExposures": 0, "eventExposures": 0, "lossFrames": 0}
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
            _, future = roll(model, batch, deadline, counters)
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
        if epoch in config["selectionEpochs"]:
            progress["phase"] = "devSelection"
            dev_score = score(model, dev, deadline)
            history.append({"epoch": epoch, "dev": dev_score})
            if dev_score["futureMse"] < best:  # Exact ties retain the earlier checkpoint.
                best, chosen = dev_score["futureMse"], (epoch, k.snapshot(model))
    require(counters["updates"] == config["updatesPerArm"] and chosen is not None, "FIXED_UPDATE_BUDGET")
    progress["phase"] = "export"
    final_pin = tensor_pin(model.export_tensors())
    selected_epoch, weights = chosen
    directory = f"{seed}-{arm}"
    manifest = k.export_model(out / directory, model, weights)
    # Preserve the terminal weights as well as the dev-selected artifact.
    final_manifest = k.export_model(out / (directory + "-final"), model, k.snapshot(model))
    progress["phase"] = "completed"
    return {"seed": seed, "arm": arm, "directory": directory, "selectedEpoch": selected_epoch,
            "weightsSha256": manifest["weightsSha256"], "format": manifest["format"],
            "finalWeightsSha256": final_manifest["weightsSha256"], "finalTensorPin": final_pin,
            "initialTensorPin": tensor_pin(initial), "selectedTensorPin": tensor_pin(weights),
            "parameters": sum(p.numel() for p in model.parameters()), "actual": counters,
            "gradientNamesEverNonzero": sorted(nonzero), "gradientNames": [n for n, _ in model.named_parameters()],
            "maxPreclipGradientNorm": peak_grad, "initialDev": init_dev, "selectionHistory": history}


def compare(results):
    per_seed = []
    for seed in SEEDS:
        b, c = (results[f"{seed}-{a}"] for a in ARMS)
        target_b = statistics.mean(b["byView"][v]["futureMse"] for v in ("cache", "async_mixed"))
        target_c = statistics.mean(c["byView"][v]["futureMse"] for v in ("cache", "async_mixed"))
        regressions = [{"view": v, "metric": m, "baseline": b["byView"][v][m], "candidate": c["byView"][v][m]}
                       for v in data.VIEWS for m in METRICS
                       if c["byView"][v][m] > 1.05 * b["byView"][v][m]]
        paired = []
        for x, y in zip(b["byFamily"], c["byFamily"]):
            require((x["family"], x["view"]) == (y["family"], y["view"]), "PAIRED_FAMILY_KEYS")
            paired.append({"family": x["family"], "view": x["view"],
                           **{m + "Difference": y[m] - x[m] for m in METRICS}})
        per_seed.append({"seed": seed, "cacheMixedFutureDifference": target_c - target_b,
                         "directionalBenefit": target_c < target_b, "regressionsOverFivePercent": regressions,
                         "pairedFamilyDifferences": paired})
    directional = all(r["directionalBenefit"] for r in per_seed)
    compatible = all(not r["regressionsOverFivePercent"] for r in per_seed)
    return {"scopeDirectionalBenefit": directional, "overallCompatible": compatible,
            "decision": "TRADEOFF" if not compatible else "SCOPE_DIRECTIONAL_BENEFIT" if directional else "NO_BENEFIT",
            "qualityAcceptance": "NOT_ESTABLISHED", "bySeed": per_seed}


def load_selected(out, item):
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
    rows = [rows[i] for i in (0, 2, 4, 6)]
    out = Path(args.job).parent
    result = {}
    for item in job["selections"]:
        deadline.check()
        result[item["directory"]] = score(load_selected(out, item), rows, deadline, trace=True)["trace"]
    write(out / "cold-actual.json", result)


def cold_check(out, manifest_path, manifest_sha, selections, dev, deadline):
    references = {item["directory"]: score(load_selected(out, item), [dev[i] for i in (0, 2, 4, 6)],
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
    with (out / "cold-stdout.txt").open("xb") as stdout, (out / "cold-stderr.txt").open("xb") as stderr:
        done = subprocess.run(command, env=env, stdout=stdout, stderr=stderr, timeout=deadline.check())
    require(done.returncode == 0, "COLD_CHILD_FAILED")
    deadline.check()
    actual = read(out / "cold-actual.json")
    require(set(actual) == set(references), "COLD_KEYS")
    maximum = 0.
    for key in references:
        require(len(actual[key]) == len(references[key]), "COLD_ROW_COUNT")
        for a, b in zip(actual[key], references[key]):
            require(len(a) == len(b), "COLD_TRACE_LENGTH")
            maximum = max(maximum, max(abs(x - y) for x, y in zip(a, b)))
    require(maximum <= 1e-7, "COLD_PARITY")
    return {"maxAbsDifference": maximum, "tolerance": 1e-7, "childReturncode": done.returncode,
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
            for arm in ARMS if si == 0 else tuple(reversed(ARMS)):
                receipt["activeFit"] = {"seed": seed, "arm": arm, "phase": "construct"}
                item = train_arm(seed, arm, initial, train, dev, plan(), out, deadline, receipt["activeFit"])
                selections.append(item)
                write(out / (item["directory"] + "-training.json"), item)
                receipt["completedFits"].append({"directory": item["directory"], "actual": item["actual"],
                                                "trainingSha256": sha(out / (item["directory"] + "-training.json"))})
        require_selections(selections)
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
        p.add_argument("--profile", choices=("small-v1",), required=True)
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
