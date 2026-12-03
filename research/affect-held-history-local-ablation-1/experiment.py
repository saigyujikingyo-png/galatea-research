"""Fixed matched-state rate interventions; no training, counterfactual rollout or t50."""
from __future__ import annotations

import time
STARTED = time.monotonic()

import argparse
import ast
import hashlib
import json
import math
import os
from pathlib import Path
import subprocess
import sys

sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
SCOPE = "AFF-HELD-HISTORY-LOCAL-ABLATION-1"
WEIGHTS = "b6d9a333cd015e719560503a97f6056a57825177296df7c6121ecad9c0b8a40f"
MANIFEST = "b34fb5b7f34675c0b44456c7f566976e77c3e20a134f66035ed9592f62cd7679"
H_REPORT = "4654f0594368100a2ba042f5af7bf3a24817acced1dcd4ccdebf5f5dc60c3f0f"
CORE_PINS = {
    "research/affect-core/model.py": "a6566e03b25fdcd11cbd1d84d7ecc5bfaecc93302a193b2f1809085f6769afd1",
    "research/affect-core/protocol.py": "057e9e95633c80bc89930e38a05adf9127fe56f5f1e7c4f9fa735156002182ca",
}
INPUTS = {
    "probabilityMean": {"events": 191, "sha256": "adfeabfa202e207585ea9b42c34c3dd5ec6317e892eb06369dd3763e69c1895f",
        "references": ["488925b9ce753b1abdaa8211e57005aa267a71a3f6430b4f2a94bd73f927d737",
                       "8476a15fd0f8356b6e71158b26da6bed143a81a3b531bd32595ff43a6182c98d"]},
    "history": {"events": 35, "sha256": "8e734bca341bde93a05e863e6185f5fb6d3a28cb4b59c6765cbd6c9f0ed22536",
        "references": ["bf4005c0dae77c96cd3c1268520d8ac4488a416abe56355e39aba1311572d8ff",
                       "de2f667c0c2d1ef4a080855eac3121dc345229351c7f9d09966a2f8fca876188"]},
}
IDENTITIES = [(f, d) for f in range(6024, 6036) for d in (1, -1)]
CONDITIONS = ("11", "01", "10", "00", "Z")
CONTRASTS = ("11-01", "11-10", "11-10-01+00", "00-Z")
TOLERANCE, COOPERATIVE_SECONDS, TOTAL_SECONDS = 2e-6, 55, 60


def require(condition, code):
    if not condition:
        raise ValueError(code)


def canonical(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode("ascii")


def sha(raw):
    return hashlib.sha256(raw).hexdigest()


def file_sha(path):
    return sha(Path(path).read_bytes())


def write_json(path, value):
    with Path(path).open("xb") as handle:
        handle.write(canonical(value)+b"\n"); handle.flush(); os.fsync(handle.fileno())


def decode(raw):
    def pairs(items):
        result = {}
        for key, value in items:
            require(key not in result, "DUPLICATE_JSON_KEY")
            result[key] = value
        return result
    return json.loads(raw, object_pairs_hook=pairs,
                      parse_constant=lambda _: (_ for _ in ()).throw(ValueError("NONFINITE_JSON")))


def pinned(path, expected):
    path = Path(path)
    require(not path.is_symlink() and path.is_file() and path.stat().st_size <= 64*1024**2, "PINNED_FILE")
    raw = path.read_bytes()
    require(len(raw) <= 64*1024**2 and sha(raw) == expected, "PINNED_HASH")
    return raw


def external(raw):
    path = Path(raw)
    require(path.is_absolute(), "EXTERNAL_ABSOLUTE_PATH")
    resolved = path.resolve()
    for value in (path, resolved):
        require(not any("onedrive" in p.casefold() for p in value.parts) and
                value.drive.casefold() != "c:" and value != ROOT and ROOT not in value.parents, "EXTERNAL_PATH")
    return resolved


def temp_binding():
    paths = [external(os.environ.get(k, "")) for k in ("TEMP", "TMP", "TMPDIR")]
    require(len(set(paths)) == 1 and paths[0].is_dir(), "BOUND_TEMP_REQUIRED")
    require(os.environ.get("CUDA_VISIBLE_DEVICES") == "-1", "CPU_ONLY_ENVIRONMENT")


def source_pins():
    for name, expected in CORE_PINS.items():
        require(file_sha(ROOT / name) == expected, "CORE_SOURCE_CHANGED")
    return {**CORE_PINS, **{p.relative_to(ROOT).as_posix(): file_sha(p)
        for p in (HERE / "PROTOCOL.md", Path(__file__))}}


def remaining(deadline):
    require(math.isfinite(deadline) and time.monotonic() < deadline, "COOPERATIVE_DEADLINE")


def cpu_torch():
    # Kept lazy: the launcher is standard-library only; self-test imports no core or trainer.
    import torch
    torch.set_num_threads(1); torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    torch.backends.cuda.matmul.allow_tf32 = False; torch.backends.cudnn.allow_tf32 = False
    require(not torch.cuda.is_initialized(), "CUDA_NOT_ALLOWED")
    return torch


def local_values(torch, before, after, mu, clock_ms, base_logits, U, V, w, b, head, flow, decoded, normalized):
    """Read-only local tensor algebra. Never installs a state or mutates a parameter."""
    projection = torch.nn.functional.linear(before, V)
    interval = torch.log1p(clock_ms.to(before.dtype) / 1000.)
    timed = interval[:, None] * w
    # Keep the original r11 operation order and batch layout, including the two additions.
    activations = {"11": torch.tanh(projection + timed + b), "01": torch.tanh(timed + b),
                   "10": torch.tanh(projection + b), "00": torch.tanh(torch.zeros_like(projection) + b)}
    values = {}
    for condition in CONDITIONS:
        residual = (torch.zeros_like(base_logits) if condition == "Z" else
                    torch.nn.functional.linear(activations[condition], U))
        logits = base_logits + residual
        tau = 1000. + 3599000. * torch.sigmoid(logits)
        forecast = flow(after, mu, tau, after.new_full((len(after),), 15000))
        raw = decoded(head(forecast))
        values[condition] = {"rateLogits": logits, "tauMs": tau, "raw16": raw, "normalized16": normalized(raw)}
    return values


def contrasts(values):
    # Also applies to signed errors: the shared target cancels in every contrast.
    result = {}
    for name in CONTRASTS:
        result[name] = {}
        for field in values["11"]:
            a = {key: item[field] for key, item in values.items()}
            result[name][field] = (a["11"]-a["01"] if name == "11-01" else
                a["11"]-a["10"] if name == "11-10" else
                a["11"]-a["10"]-a["01"]+a["00"] if name == "11-10-01+00" else a["00"]-a["Z"])
    return result


def row_moments(torch, values):
    a = values.detach().double().reshape(len(values), -1)
    require(bool(torch.isfinite(a).all()), "NONFINITE_LOCAL_VALUE")
    n = a.shape[1]
    columns = [a.sum(1), a.square().sum(1), a.abs().amax(1), a.amin(1), a.amax(1),
               (a > 0).sum(1), (a < 0).sum(1), (a == 0).sum(1)]
    return [[n, *items] for items in zip(*(c.tolist() for c in columns))]


def add_moments(bucket, name, row):
    n, total, squares, maximum, low, high, positive, negative, zero = row
    if name not in bucket:
        bucket[name] = {"scalarCount": 0, "sum": 0., "sumSquares": 0., "maxAbs": 0.,
                        "min": low, "max": high, "positive": 0, "negative": 0, "exactZero": 0}
    v = bucket[name]
    v["scalarCount"] += n; v["sum"] += total; v["sumSquares"] += squares
    v["maxAbs"] = max(v["maxAbs"], maximum); v["min"] = min(v["min"], low); v["max"] = max(v["max"], high)
    v["positive"] += int(positive); v["negative"] += int(negative); v["exactZero"] += int(zero)


def finish_moments(buckets):
    for bucket in buckets.values():
        for value in bucket.values():
            value["mean"] = value["sum"]/value["scalarCount"]
            value["rms"] = math.sqrt(value["sumSquares"]/value["scalarCount"])
    return buckets


def load_split(torch, core_protocol, original, name):
    info = INPUTS[name]
    rows = [decode(line) for line in pinned(original / (name+".jsonl"), info["sha256"]).splitlines()]
    require([(r["family"], r["replicate"]) for r in rows] == IDENTITIES, "INPUT_IDENTITIES")
    for row in rows:
        require(row["burnIn"] == 8 and row["stepTime"] == 900 and len(row["events"]) == info["events"] and
                len(row["targets"]) == info["events"] and len(row["timesSeconds"]) == info["events"], "INPUT_LAYOUT")
        require(all(event["reset"] is False for event in row["events"]), "FROZEN_RESET_LAYOUT")
    inputs = torch.tensor([[core_protocol.event_input(ev) for ev in row["events"]] for row in rows], dtype=torch.float32)
    dt = torch.tensor([[ev["elapsedMs"] for ev in row["events"]] for row in rows], dtype=torch.float32)
    reset = torch.tensor([[ev["reset"] for ev in row["events"]] for row in rows], dtype=torch.bool)
    target = torch.tensor([row["targets"] for row in rows], dtype=torch.float32)
    require(target.shape == (24, info["events"], 16) and bool(torch.isfinite(target).all()) and
            bool(((target >= 0) & (target <= 1)).all()), "TARGET_LAYOUT")
    reference = []
    keys = {"arm", "counter", "eventPredictions", "identities", "inputSha256", "provenance",
            "quietPredictions", "split", "start", "stop", "weightsSha256"}
    for start, stop, expected in ((0, 16, info["references"][0]), (16, 24, info["references"][1])):
        value = decode(pinned(original / "predictions" / name / ("batch-%04d.json" % start), expected))
        require(set(value) == keys and value["arm"] == "H" and value["split"] == name and
                value["start"] == start and value["stop"] == stop and value["weightsSha256"] == WEIGHTS and
                value["inputSha256"] == info["sha256"] and value["provenance"] == "NEW_FORWARD" and
                value["identities"] == [[f, d, None] for f, d in IDENTITIES[start:stop]], "REFERENCE_BINDING")
        tensor = torch.tensor(value["eventPredictions"], dtype=torch.float32)
        require(tensor.shape == (stop-start, info["events"], 16) and bool(torch.isfinite(tensor).all()) and
                bool(((tensor >= 0) & (tensor <= 1)).all()), "REFERENCE_VALUES")
        reference.append(tensor)
    return rows, inputs, dt, reset, target, torch.cat(reference)


def evaluate_worker(run):
    index = decode((run / "INDEX.json").read_bytes())
    deadline = index["startedMonotonic"]+COOPERATIVE_SECONDS
    remaining(deadline)
    require(index["scope"] == SCOPE and index["sourceSha256"] == source_pins(), "INDEX_SOURCE_BINDING")
    with (run / "worker.once").open("xb") as marker:
        marker.write(canonical({"pid": os.getpid(), "retry": "NONE"})); marker.flush(); os.fsync(marker.fileno())
    counts = {"nativeBatchCalls": 0, "nativeRowCalls": 0, "localConditionPositions": 0, "persistedEventPositions": 0,
              "referenceScalars": 0, "nativeTauScalars": 0, "nativeRawScalars": 0, "nativeNormalizedScalars": 0}
    maxima = {"persistedNormalized": 0., "nativeTauMs": 0., "nativeRaw": 0., "nativeNormalized": 0.}
    buckets, split_counts, inflight = {}, {}, None
    try:
        original = external(index["originalRun"])
        manifest = decode(pinned(original / "H/manifest.json", MANIFEST))
        require(manifest == {"format": "affect-held-history-observation-flow-v1", "featureSchema": "affect-feature16-v1",
                "hiddenSize": 600, "weightsSha256": WEIGHTS}, "MODEL_MANIFEST")
        training = decode(pinned(original / "H-report.json", H_REPORT))
        require(training["selectedEpoch"] == 72 and training["updates"] == 432 and training["weightsSha256"] == WEIGHTS,
                "SELECTED72_BINDING")
        torch = cpu_torch()
        sys.path.insert(0, str(ROOT / "research/affect-core"))
        import model as core
        import protocol as core_protocol
        remaining(deadline)
        model, loaded_manifest = core.load_model(original / "H", WEIGHTS)
        require(loaded_manifest == manifest and isinstance(model, core.HeldHistoryObservationFlow), "LOADED_MODEL")
        model.eval()
        with torch.inference_mode(), (run / "events.jsonl").open("xb") as stream:
            for split in INPUTS:
                remaining(deadline)
                rows, inputs, dt, resets, target, reference = load_split(torch, core_protocol, original, split)
                state = model.initial(24)
                directions = inputs.new_tensor([d for _, d in IDENTITIES])[:, None]
                split_counts[split] = 0
                for i in range(INPUTS[split]["events"]):
                    remaining(deadline)
                    inflight = {"split": split, "eventIndex": i}
                    print(canonical({"inflight": inflight, "counts": counts}).decode(), flush=True)
                    state = state.reset(resets[:, i])
                    current = inputs[:, i]
                    before = core._held_flow(state.h, state.mu, state.tau, dt[:, i])
                    clock = state.elapsed_since_observation_ms + dt[:, i].double()
                    native_raw, natural_next = model.step(current, state, dt[:, i])
                    counts["nativeBatchCalls"] += 1; counts["nativeRowCalls"] += 24
                    native_normalized = core.normalized(native_raw)
                    error = float((native_normalized-reference[:, i]).abs().max())
                    maxima["persistedNormalized"] = max(maxima["persistedNormalized"], error)
                    counts["referenceScalars"] += native_normalized.numel()
                    require(error <= TOLERANCE, "PERSISTED_BASELINE_MISMATCH")
                    indices = torch.nonzero(current[:, 16:32].bool().any(dim=1), as_tuple=False).flatten()
                    require(torch.equal(indices, torch.arange(24)), "ALL_FIXED_EVENTS_EFFECTIVE")
                    # Match native indexed contiguous inputs and h exactly; never combine GEMMs.
                    encoded = torch.tanh(model.input(current[indices]))
                    context = torch.tanh(model.context(encoded))
                    values = local_values(torch, before[indices], natural_next.h, natural_next.mu, clock[indices],
                        model.rate(context), model.history_U, model.history_V, model.history_dt, model.history_bias,
                        model.head, core._held_flow, core.decoded, core.normalized)
                    counts["localConditionPositions"] += 24*len(CONDITIONS)
                    for key, actual, expected in (("nativeTauMs", values["11"]["tauMs"], natural_next.tau),
                            ("nativeRaw", values["11"]["raw16"], native_raw),
                            ("nativeNormalized", values["11"]["normalized16"], native_normalized)):
                        difference = float((actual-expected).abs().max())
                        maxima[key] = max(maxima[key], difference)
                        counts[{"nativeTauMs": "nativeTauScalars", "nativeRaw": "nativeRawScalars",
                                "nativeNormalized": "nativeNormalizedScalars"}[key]] += actual.numel()
                        require(math.isfinite(difference) and difference <= TOLERANCE, "LOCAL_R11_NATIVE_MISMATCH")
                    for item in values.values():
                        item["slowError"] = item["normalized16"][:, 1:2]-target[:, i, 1:2]
                        item["directionalSlowError"] = directions*item["slowError"]
                    all_values = {**values, **contrasts(values)}
                    for label, item in all_values.items():
                        for field, tensor in item.items():
                            for j, moment in enumerate(row_moments(torch, tensor)):
                                family, direction = IDENTITIES[j]
                                keys = ["global/all", split+"/all", f"{split}/{family}/{direction}/all"]
                                if rows[j]["timesSeconds"][i] >= 900:
                                    keys += ["global/postStep", split+"/postStep", f"{split}/{family}/{direction}/postStep"]
                                for key in keys:
                                    add_moments(buckets.setdefault(key, {}), label+"/"+field, moment)
                    slow = {label: item["normalized16"][:, 1].tolist() for label, item in values.items()}
                    errors = {label: item["slowError"][:, 0].tolist() for label, item in values.items()}
                    for j, (family, direction) in enumerate(IDENTITIES):
                        seconds = rows[j]["timesSeconds"][i]
                        record = {"split": split, "family": family, "direction": direction, "eventIndex": i,
                            "timeSeconds": seconds, "burnIn": i < 8, "relativeStepSeconds": seconds-900,
                            "phase": "postStep" if seconds >= 900 else "preStep",
                            "historyTerminal": split == "history" and i == INPUTS[split]["events"]-1,
                            "targetSlow": float(target[j, i, 1]), "local": {label: {"slow": slow[label][j],
                                "signedError": errors[label][j], "directionalError": direction*errors[label][j]}
                                for label in CONDITIONS}}
                        stream.write(canonical(record)+b"\n")
                    stream.flush(); os.fsync(stream.fileno())
                    counts["persistedEventPositions"] += 24; split_counts[split] += 24
                    # The only committed state is the unmodified native result.
                    state = natural_next
                    inflight = None
        remaining(deadline)
        require(counts == {"nativeBatchCalls": 226, "nativeRowCalls": 5424, "localConditionPositions": 27120,
            "persistedEventPositions": 5424, "referenceScalars": 86784, "nativeTauScalars": 3254400,
            "nativeRawScalars": 86784, "nativeNormalizedScalars": 86784}, "INCOMPLETE_DENOMINATOR")
        require(split_counts == {"probabilityMean": 4584, "history": 840}, "INCOMPLETE_SPLIT")
        require(not torch.cuda.is_initialized() and source_pins() == index["sourceSha256"], "CPU_SOURCE_FINAL")
        require(file_sha(original / "H/weights.f32le") == WEIGHTS, "ORIGINAL_WEIGHT_CHANGED")
        report = {"scope": SCOPE, "status": "COMPLETE", "qualification": "LOCAL_CAUSAL_DIAGNOSTIC_ONLY",
            "workerPid": os.getpid(), "launcherPid": index["launcherPid"], "counts": counts, "splitPositions": split_counts,
            "baselineMaxAbs": maxima, "tolerance": TOLERANCE, "moments": finish_moments(buckets),
            "momentMeaning": "LOCAL_VALUES_OR_PAIRED_LOCAL_EFFECTS_NOT_ROLLOUT_METRICS",
            "conditions": CONDITIONS, "contrasts": CONTRASTS, "weightsSha256": WEIGHTS,
            "eventStreamSha256": file_sha(run / "events.jsonl"), "optimizerUpdates": 0, "optimizerConstructed": False,
            "oldArmForwards": 0, "counterfactualStateWrites": 0, "device": "cpu", "dtype": "float32",
            "threads": 1, "qualityPass": "NOT_APPLICABLE", "formalSealed": "NOT_RUN", "oldFailures": "UNCHANGED",
            "elapsedSeconds": time.monotonic()-index["startedMonotonic"]}
        write_json(run / "report.json", report)
        remaining(deadline)
    except BaseException as error:
        write_json(run / "worker-incomplete.json", {"scope": SCOPE, "status": "INCOMPLETE", "type": type(error).__name__,
            "message": str(error)[:256], "counts": counts, "splitPositions": split_counts, "inflight": inflight,
            "baselineMaxAbs": maxima, "elapsedSeconds": time.monotonic()-index["startedMonotonic"], "retry": "NONE"})
        raise


def self_test(output):
    """Only literal tiny matrices; no core import, model object, file-loaded weights or optimizer."""
    torch = cpu_torch()
    require(time.monotonic()-STARTED < 10, "SELF_TEST_DEADLINE")
    ast.parse(Path(__file__).read_text(encoding="utf-8"))
    with torch.inference_mode():
        before = torch.tensor([[.2, -.4], [.7, .1]])
        after = torch.tensor([[.8, -.1], [-.2, .5]])  # first-event encoded h deliberately differs
        mu = torch.tensor([[.1, .6], [.3, -.2]])
        clock = torch.tensor([1500., 3000.], dtype=torch.float64)
        base = torch.tensor([[-2., -.5], [.2, -1.]])
        U, V = torch.tensor([[.7, -.2], [.1, .8]]), torch.tensor([[.3, .9], [-.6, .2]])
        w, b = torch.tensor([.4, -.3]), torch.tensor([.2, -.1])
        weight = torch.arange(32, dtype=torch.float32).reshape(16, 2)/40-.4
        head_bias = torch.arange(16, dtype=torch.float32)/50-.1
        frozen = [v.clone() for v in (before, after, mu, clock, base, U, V, w, b, weight, head_bias)]
        def flow(h, target, tau, elapsed):
            return h+(target-h)*(-torch.expm1(-elapsed[:, None]/tau))
        scale = torch.tensor([2 if i in (5,11) else 1 for i in range(16)])
        decode_values = lambda logits: torch.sigmoid(logits)*scale-(scale-1)
        normalize = lambda raw: (raw+scale-1)/scale
        head = lambda h: torch.nn.functional.linear(h, weight, head_bias)
        args = (torch, before, after, mu, clock, base, U, V, w, b, head, flow, decode_values, normalize)
        values = local_values(*args)
        ell = torch.log1p(clock.float()/1000.)
        expected_residuals = {"11": torch.tanh(before@V.T+ell[:,None]*w+b)@U.T,
            "01": torch.tanh(ell[:,None]*w+b)@U.T, "10": torch.tanh(before@V.T+b)@U.T,
            "00": torch.tanh(b.expand_as(before))@U.T, "Z": torch.zeros_like(base)}
        maximum = 0.
        for key, residual in expected_residuals.items():
            expected_tau = 1000+3599000*torch.sigmoid(base+residual)
            expected_raw = decode_values(head(flow(after, mu, expected_tau, after.new_full((2,),15000))))
            for actual, expected in ((values[key]["rateLogits"], base+residual), (values[key]["tauMs"], expected_tau),
                                     (values[key]["raw16"], expected_raw)):
                difference = float((actual-expected).abs().max()); maximum = max(maximum,difference)
                require(difference <= 2e-6, "ALGEBRA_FORMULA")
        effects = contrasts(values)
        require(float(effects["00-Z"]["rateLogits"].abs().max()) > 1e-4, "BIAS_IS_NOT_ZERO_REFERENCE")
        require(float(effects["11-10-01+00"]["rateLogits"].abs().max()) > 1e-4, "NONZERO_INTERACTION")
        wrong_history = torch.tanh(after@V.T+ell[:,None]*w+b)@U.T
        require(float((wrong_history-expected_residuals["11"]).abs().max()) > .01, "FIRST_EVENT_ORDER_WITNESS")
        wrong_readout = decode_values(head(flow(before,mu,values["11"]["tauMs"],after.new_full((2,),15000))))
        require(float((wrong_readout-values["11"]["raw16"]).abs().max()) > .01, "FORECAST_USES_NEXT_H")
        target = values["11"]["normalized16"][:,1:2]+torch.tensor([[.1],[-.1]])
        for item in values.values():
            item["slowError"] = item["normalized16"][:,1:2]-target
            item["directionalSlowError"] = item["slowError"]*torch.tensor([[1.],[-1.]])
        require(values["11"]["slowError"][0,0] < 0 and values["11"]["slowError"][1,0] > 0, "SIGNED_SLOW_ERROR")
        effects = contrasts(values)
        for name in CONTRASTS:
            require(torch.allclose(effects[name]["slowError"],effects[name]["normalized16"][:,1:2],atol=2e-7,rtol=0), "SIGNED_CONTRAST")
        for slot in (5,11):
            require(torch.allclose(values["11"]["normalized16"][:,slot],(values["11"]["raw16"][:,slot]+1)/2,
                                   atol=2e-7,rtol=0), "SIGNED_NORMALIZATION")
        again = local_values(*args)
        require(all(torch.equal(values[key]["raw16"],again[key]["raw16"]) for key in CONDITIONS), "NO_FEEDBACK")
        require(all(torch.equal(a,b0) for a,b0 in zip((before,after,mu,clock,base,U,V,w,b,weight,head_bias),frozen)), "NO_MUTATION")
        moments = row_moments(torch, torch.tensor([[1.,-2.,0.]])); bucket = {}
        add_moments(bucket,"witness",moments[0]); out = finish_moments({"group":bucket})["group"]["witness"]
        require(out["scalarCount"]==3 and out["positive"]==out["negative"]==out["exactZero"]==1 and out["maxAbs"]==2., "SIGNED_MOMENTS")
    elapsed = time.monotonic()-STARTED
    require(elapsed < 10 and not torch.cuda.is_initialized(), "SELF_TEST_BUDGET_CPU")
    write_json(output,{"scope":"TINY_MATRIX_ALGEBRA_ONLY","status":"PASS","elapsedSeconds":elapsed,
        "maxFormulaError":maximum,"checks":["five_formulae","constant_bias","interaction","first_event_two_states",
            "signed_slow_contrasts","signed_normalization","no_mutation_or_feedback","signed_moments","source_ast"],
        "modelObjects":0,"weightFilesRead":0,"modelForwards":0,"optimizerConstructed":False,"optimizerUpdates":0,
        "originalExperimentImports":0,"cudaInitialized":False,"realEvaluation":"NOT_RUN"})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command",required=True)
    run_parser = sub.add_parser("evaluate"); run_parser.add_argument("--original-run",required=True)
    run_parser.add_argument("--run-dir",required=True)
    worker_parser = sub.add_parser("_worker"); worker_parser.add_argument("--run-dir",required=True)
    test_parser = sub.add_parser("self-test"); test_parser.add_argument("--output",required=True)
    args = parser.parse_args(); temp_binding()
    if args.command == "self-test":
        output = external(args.output); require(output.parent.is_dir() and not output.exists(), "NEW_SELF_TEST_OUTPUT")
        return self_test(output)
    run = external(args.run_dir)
    if args.command == "_worker":
        return evaluate_worker(run)
    original = external(args.original_run)
    require(run != original and run not in original.parents and original not in run.parents, "DISJOINT_ROOTS")
    sources = source_pins(); run.mkdir()
    index = {"scope":SCOPE,"startedMonotonic":STARTED,"launcherPid":os.getpid(),"originalRun":str(original),
        "sourceSha256":sources,"weightsSha256":WEIGHTS,"inputs":INPUTS,"manifestSha256":MANIFEST,"HReportSha256":H_REPORT,
        "expectedEventPositions":5424,"expectedConditionPositions":27120,"totalSeconds":TOTAL_SECONDS,
        "cooperativeSeconds":COOPERATIVE_SECONDS,"retry":"NONE"}
    write_json(run / "INDEX.json",index); (run / "temp").mkdir()
    environment = {**os.environ,**{k:str(run / "temp") for k in ("TEMP","TMP","TMPDIR")},
        "CUDA_VISIBLE_DEVICES":"-1","OMP_NUM_THREADS":"1","MKL_NUM_THREADS":"1","PYTHONDONTWRITEBYTECODE":"1"}
    try:
        remaining(STARTED+COOPERATIVE_SECONDS)
        with (run / "worker.stdout.log").open("xb") as out,(run / "worker.stderr.log").open("xb") as err:
            child = subprocess.run([sys.executable,"-I","-B",str(Path(__file__)),"_worker","--run-dir",str(run)],
                env=environment,stdin=subprocess.DEVNULL,stdout=out,stderr=err,
                timeout=STARTED+TOTAL_SECONDS-time.monotonic(),check=False)
        require(child.returncode==0,"WORKER_INCOMPLETE")
        report = decode((run / "report.json").read_bytes())
        elapsed = time.monotonic()-STARTED
        require(report["status"]=="COMPLETE" and report["counts"]["persistedEventPositions"]==5424 and
                report["counts"]["localConditionPositions"]==27120 and elapsed < TOTAL_SECONDS,"FINAL_INCOMPLETE")
        write_json(run / "result.json",{"scope":SCOPE,"status":"COMPLETE","qualification":"LOCAL_CAUSAL_DIAGNOSTIC_ONLY",
            "reportSha256":file_sha(run / "report.json"),"eventStreamSha256":file_sha(run / "events.jsonl"),
            "elapsedSeconds":elapsed,"optimizerUpdates":0,"qualityPass":"NOT_APPLICABLE","formalSealed":"NOT_RUN"})
    except BaseException as error:
        write_json(run / "result.json",{"scope":SCOPE,"status":"INCOMPLETE","type":type(error).__name__,
            "message":str(error)[:256],"elapsedSeconds":time.monotonic()-STARTED,"retry":"NONE",
            "partialEvidence":"PRESERVED_NOT_COMPLETE","qualityPass":"NOT_APPLICABLE"})
        raise


if __name__ == "__main__":
    main()
