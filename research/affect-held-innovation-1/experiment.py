"""One fresh innovation arm; frozen F/O/E/H reports, unchanged loss and quality gates."""
from __future__ import annotations

import time
PROCESS_STARTED = time.monotonic()

import argparse
import importlib.util
import json
import math
import os
from pathlib import Path
import subprocess
import sys

sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
_spec = importlib.util.spec_from_file_location("held_history_existing", HERE.parent / "affect-held-flow-learning-1/experiment.py")
e = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(e)
sys.path.insert(0, str(HERE))
from kernel import (HeldInnovationObservationFlow, CoalescedHeldInnovationObservationFlow,
                    export_model, load_model, model_class, CONTINUOUS_FORMAT, snapshot, delta_report, save_checkpoint, write_checkpoint, write_tensor_file)
from protocol import canonical, digest, file_digest, write_json, read_json, require, external_path, check_temp_binding, HELD_HISTORY_INIT_SEED

torch, data = e.torch, e.data
SCOPE, ARM = "AFF-HELD-INNOVATION-1", "I"
BASE = "dcc73a18d79b419763aec5c9e05806fd86919cc0"
MAX_SECONDS, TOLERANCE = 600, 2e-6
INPUT_MANIFEST_SHA = "ef045adbffcc69dbf11b1eb4310bf4b013cff96dda06abc60b36529870e4f877"
INPUTS = {
    "train-B": (96, "b80649e47408af37a46d4321cee361112a82b80da0d56f68da383c84dd227df6"),
    "dev-A": (48, "c26f3d1ce31cde2a6594f6c44f2826410e56307682b0f63c2305b9a74f2e1323"),
    "dev-B": (48, "db0a34a8578788aea69434229057e05112f2b39f523e53cff963889045242560"),
    "probabilityMean": (24, "adfeabfa202e207585ea9b42c34c3dd5ec6317e892eb06369dd3763e69c1895f"),
    "bernoulli": (192, "0627e3bbd791f35cddbc30d15202df4dca82621fa7655ef4bf208fd9a563c9d5"),
    "history": (24, "8e734bca341bde93a05e863e6185f5fb6d3a28cb4b59c6765cbd6c9f0ed22536"),
    "sparse": (24, "6ad1a76a637839808a3e958194a986947e90ae9d665a3b12b71416f62af3daa5"),
}
REFERENCES = {
    "ROOT-RESULT.json": "2a6f23e89805fc835fcc926c6de3d5fd4ad9e2117e815da4da96e0e6f2c1c394",
    "analysis/checkpoint-analysis.json": "9217fec4e323fd7ede3432353308fe522bd94e7c367b14c0326ef1fc0440f1b1",
    "analysis/metrics.json": "8b189bc6dd375568afc4d701ab84e26cc78d92a3c29723f60d507fe50b2f3391",
}
H_REFERENCES = {"H-report.json": "4654f0594368100a2ba042f5af7bf3a24817acced1dcd4ccdebf5f5dc60c3f0f",
    "metrics.json": "bc635e299494ed3644894162a21d4aa84913f613a084a2da9fbc3b90ff37bbd1"}
J_SCOPE = "AFF-HELD-CONTINUOUS-INNOVATION-1"
K_SCOPE = "AFF-HELD-CURRENT-OBSERVATION-LOSS-1"
CURRENT_SLOTS = (0, 1, 5, 12)
CURRENT_LOSS_WEIGHT = .25
J_CURRENT_PINS = {
    "J-report.json": "1fda670f40094e673211cee3f657baa57a4eb698c727fa0e487a9f74e8267c73",
    "metrics.json": "ea15998f188f80f366755e050ac0deef299099c31abef68647f5c26d09a1a7bc",
    "J/manifest.json": "52b2e6a1cfd0b3f380337d0d0a83cc25094dea5abdf4cea7ea94bd615ded8ffa"}
J_CURRENT_WEIGHTS = "dc4cac4e51d4199565192e986c10040ca26f20d38e402e2f4b2a533dcf83bf88"
I_REFERENCES = {"I-report.json": "cf35da619bfd4b3a7d54bd0eb212c184445c2d804073d86892b7639fa7e385f1",
    "metrics.json": "be3338b683f21cde5bd4bf908ed6c7482e947b140c58b3004e6b4830f5420c38"}
H_WEIGHTS = "b6d9a333cd015e719560503a97f6056a57825177296df7c6121ecad9c0b8a40f"


def source_hashes():
    result = e.source_hashes()
    for path in (HERE / name for name in ("PROTOCOL.md", "kernel.py", "experiment.py", "test_kernel.py")):
        result[path.relative_to(ROOT).as_posix()] = file_digest(path)
    return result


def plan(device, *, coalesced_checks=False, continuous_innovation=False, current_observation_loss=False):
    require(type(current_observation_loss) is bool, "CURRENT_OBSERVATION_LOSS")
    require(not current_observation_loss or continuous_innovation is True, "CURRENT_LOSS_REQUIRES_J")
    model_class(coalesced_checks=coalesced_checks, continuous_innovation=continuous_innovation)
    old = e.plan(device)
    frozen = {**old, "format": SCOPE, "base": BASE, "arms": [ARM], "hiddenSizes": {ARM: 600},
        "parameterCounts": {ARM: 1140032}, "totalUpdates": 432, "maxSeconds": MAX_SECONDS,
        "historyRank": 8, "historyInitializationSeed": HELD_HISTORY_INIT_SEED,
        "historyLearningRate": 1e-4, "innovationLearningRate": 1e-4, "innovationShape": [600,16],
        "tauLrParameters": {ARM: "rate.bias"}, "fixedHReferences": H_REFERENCES,
        "sourceSha256": source_hashes(), "fixedInputs": {k: list(v) for k, v in INPUTS.items()}, "fixedReferences": REFERENCES,
        "baselineProvenance": "FROZEN_SELECTED72_REPORTS_NO_OLD_MODEL_LOAD_OR_UPDATE",
        "qualityCandidateRole": "I_SUBSTITUTES_F_AGAINST_PINNED_O_E", "oldFComparison": "SEPARATE_DIAGNOSTIC",
        "minimumEffect": {"slowIaeRatio": .9, "devRatio": 1.05, "noHPassingIdentityRegression": True},
        "initialization": "FRESH_H_PLUS_ZERO_K_NO_ARTIFACT", "typescriptParity": "NOT_RUN"}
    if coalesced_checks:
        frozen["coalescedChecks"] = True
    if continuous_innovation:
        protocol_path = HERE / "CONTINUOUS-INNOVATION-PROTOCOL.md"
        frozen.update({"format": J_SCOPE, "base": "89049cf0c5795cbbc90f777324aa904f330a524a",
            "arms": ["J"], "hiddenSizes": {"J": 600}, "parameterCounts": {"J": 1140032},
            "tauLrParameters": {"J": "rate.bias"}, "continuousInnovation": True,
            "artifactFormat": CONTINUOUS_FORMAT, "innovationZeroSlots": [2,3,10],
            "continuousProtocolSha256": file_digest(protocol_path), "fixedIReferences": I_REFERENCES,
            "qualityCandidateRole": "J_SUBSTITUTES_F_AGAINST_PINNED_O_E"})
        frozen["sourceSha256"][protocol_path.relative_to(ROOT).as_posix()] = file_digest(protocol_path)
    if current_observation_loss:
        protocol_path = HERE / "CURRENT-OBSERVATION-LOSS-PROTOCOL.md"
        frozen.update({"format": K_SCOPE, "base": "8b71dcf35b82047e4ca210aa36b18a4b86cd7758",
            "arms": ["K"], "hiddenSizes": {"K": 600}, "parameterCounts": {"K": 1140032},
            "tauLrParameters": {"K": "rate.bias"}, "currentObservationLoss": True,
            "currentObservationWeight": CURRENT_LOSS_WEIGHT, "currentObservationSlots": list(CURRENT_SLOTS),
            "currentObservationEligibility": "POST_PREFIX_PREINITIALIZED_VISIBLE_AGE_ZERO_AFTER_RESET",
            "currentObservationReduction": "SUM_SQUARED_ERROR_OVER_VALID_SCALARS",
            "loss": "ORIGINAL_L_P_PLUS_0.25_CURRENT_OBSERVATION_MSE", "originalLevelLoss": old["loss"],
            "currentObservationProtocolSha256": file_digest(protocol_path),
            "fixedJReportReferences": J_CURRENT_PINS, "selectionObjective": "ORIGINAL_DEV_A_L_P",
            "qualityCandidateRole": "K_SUBSTITUTES_F_AGAINST_PINNED_O_E"})
        frozen["sourceSha256"][protocol_path.relative_to(ROOT).as_posix()] = file_digest(protocol_path)
    return frozen


def candidate_identity(continuous_innovation, current_observation_loss):
    require(type(continuous_innovation) is bool, "CONTINUOUS_INNOVATION")
    require(type(current_observation_loss) is bool, "CURRENT_OBSERVATION_LOSS")
    require(not current_observation_loss or continuous_innovation, "CURRENT_LOSS_REQUIRES_J")
    return ("K", K_SCOPE) if current_observation_loss else ("J", J_SCOPE) if continuous_innovation else (ARM, SCOPE)


def remaining(deadline):
    require(math.isfinite(deadline) and time.monotonic() < deadline, "RUN_TIME_BUDGET")


def pinned_bytes(path, expected):
    path = Path(path)
    require(not path.is_symlink() and path.is_file(), "PINNED_FILE_REQUIRED")
    raw = path.read_bytes()
    require(digest(raw) == expected, "PINNED_BYTES_CHANGED")
    return raw


def pinned_json(path, expected):
    # Existing bounded JSON helper also rejects duplicate keys and nonfinite literals.
    raw = pinned_bytes(path, expected)
    value = read_json(path)
    require(file_digest(path) == expected, "PINNED_JSON_CHANGED")
    return value, raw


def independent_roots(output, *inputs):
    output = output.resolve()
    for path in inputs:
        path = path.resolve()
        require(output != path and output not in path.parents and path not in output.parents, "ROOTS_NOT_DISJOINT")


def prepare_inputs(run, original, reference_root, history_run, deadline, *, innovation_run=None):
    remaining(deadline)
    old_manifest, _ = pinned_json(original / "input-manifest.json", INPUT_MANIFEST_SHA)
    references = {}
    (run / "references").mkdir()
    for name, expected in REFERENCES.items():
        value, raw = pinned_json(reference_root / name, expected)
        references[name] = value
        with (run / "references" / Path(name).name).open("xb") as handle:
            handle.write(raw); handle.flush(); os.fsync(handle.fileno())
    report = references["analysis/checkpoint-analysis.json"]
    require(report["coveragePass"] and report["numericalPass"] and report["budgetPass"] and
            report["originalFilesUnchanged"] and report["checkpointEpoch"] == 72 and report["newOptimizerUpdates"] == 0,
            "FROZEN_REFERENCE_EVIDENCE")
    history = {}
    for name, expected in H_REFERENCES.items():
        value, raw = pinned_json(history_run / name, expected)
        history[name] = value
        with (run / "references" / ("H-"+name)).open("xb") as handle:
            handle.write(raw); handle.flush(); os.fsync(handle.fileno())
    require(history["H-report.json"]["selectedEpoch"] == 72 and history["H-report.json"]["updates"] == 432 and
            history["H-report.json"]["weightsSha256"] == H_WEIGHTS, "FROZEN_H_BINDING")
    innovation = {}
    if innovation_run is not None:
        for name, expected in I_REFERENCES.items():
            value, raw = pinned_json(innovation_run / name, expected)
            innovation[name] = value
            with (run / "references" / ("I-"+name)).open("xb") as handle:
                handle.write(raw); handle.flush(); os.fsync(handle.fileno())
        require(innovation["I-report.json"]["selectedEpoch"] == 72 and
                innovation["I-report.json"]["updates"] == 432, "FROZEN_I_BINDING")
    rows = {}
    for name, (count, sha) in INPUTS.items():
        remaining(deadline)
        require(old_manifest["files"][name]["sha256"] == sha and old_manifest["files"][name]["rowCount"] == count,
                "ORIGINAL_INPUT_MANIFEST")
        raw = pinned_bytes(original / (name+".jsonl"), sha)
        rows[name] = [json.loads(line) for line in raw.splitlines()]
        require(len(rows[name]) == count, "INPUT_ROW_COUNT")
        require(all(all(not known or age == 0 for known, age in zip(ev["mask"], ev["ageMs"]))
                    for row in rows[name] for ev in row["events"]), "FROZEN_FRESH_KNOWN_SCOPE")
    pins = e.freeze_inputs(run, rows)
    require(all(pins[n]["sha256"] == sha for n, (_, sha) in INPUTS.items()), "EXACT_INPUT_BYTES")
    require(file_digest(run / "shuffles.json") == old_manifest["shufflesSha256"], "ORIGINAL_SHUFFLES")
    binding = {"files": REFERENCES, "inputManifestSha256": INPUT_MANIFEST_SHA,
        "inputFiles": INPUTS, "historyReports": H_REFERENCES, "historyWeightsProvenanceOnly": H_WEIGHTS,
        "oldModelsLoaded": 0, "oldOptimizerUpdates": 0}
    baselines = {**references["analysis/metrics.json"]["metrics"], "H": history["metrics.json"]["candidate"]}
    if innovation:
        binding["innovationReports"] = I_REFERENCES
        baselines["I"] = innovation["metrics.json"]["candidate"]
    write_json(run / "reference-binding.json", binding)
    return rows, baselines


def fresh_model(hidden_size, *, coalesced_checks=False, continuous_innovation=False):
    selected_class = model_class(coalesced_checks=coalesced_checks, continuous_innovation=continuous_innovation)
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(data.SEED)
        model = selected_class(hidden_size)
    require(type(model) is selected_class, "COALESCED_MODEL_CLASS")
    require(all(p.requires_grad for p in model.parameters()), "NATIVE_TRAINABLE_PARAMETERS")
    return model.train()


def _partial_position(completed_updates, batches_per_epoch, inflight):
    if type(completed_updates) is not int or completed_updates < 0 or type(batches_per_epoch) is not int or batches_per_epoch < 1:
        raise ValueError("PARTIAL_UPDATE_POSITION")
    # An interrupted optimizer may have changed tensors beyond the confirmed count.
    if inflight is not None:
        return {"epoch": None, "dataPosition": "OPTIMIZER_INFLIGHT_UNKNOWN",
                "completedOptimizerUpdates": completed_updates}
    epochs, batches = divmod(completed_updates, batches_per_epoch)
    return {"epoch": epochs + bool(batches),
            "dataPosition": "BATCH_BOUNDARY" if batches else "EPOCH_BOUNDARY",
            "completedOptimizerUpdates": completed_updates, "completedEpochs": epochs,
            "completedBatchesInEpoch": batches}



def current_observation_terms(current, inputs, *, included=True, diagnostic=False):
    """Differentiable minibatch scalar sums; host conversion is deferred to the batch boundary."""
    dtype = torch.float64 if diagnostic else inputs.dtype
    zero = inputs.new_zeros((len(CURRENT_SLOTS),), dtype=dtype)
    count = torch.zeros(len(CURRENT_SLOTS), dtype=torch.int64, device=inputs.device)
    if not included or current is None:
        return zero, count
    rows = current["indices"]
    slots = list(CURRENT_SLOTS)
    eligible = (current["initialized"][:, None] & inputs[rows, 16:32][:, slots].bool()
                & (inputs[rows, 32:][:, slots] == 0))
    target = e.normalized(inputs[rows, :16])[:, slots]
    difference = torch.where(eligible, current["prediction"][:, slots]-target, torch.zeros_like(target))
    return difference.to(dtype).square().sum(dim=0), eligible.sum(dim=0)


def current_observation_loss_value(terms):
    numerator, counts = terms
    return numerator.sum() / counts.sum().clamp_min(1)


def current_observation_metrics(terms):
    sums, counts = (v.detach().cpu().tolist() for v in terms)
    total, count = sum(sums), sum(counts)
    require(all(e.finite(v) and v >= 0 for v in sums) and all(type(v) is int and v >= 0 for v in counts), "CURRENT_METRIC_FINITE")
    return {"sumSquaredError": total, "scalarCount": count, "mse": total/count if count else None,
        "slots": {str(slot): {"sumSquaredError": ss, "scalarCount": n, "mse": ss/n if n else None}
                  for slot, ss, n in zip(CURRENT_SLOTS, sums, counts)},
        "eligibility": "POST_PREFIX_PREINITIALIZED_VISIBLE_AGE_ZERO_AFTER_RESET"}


def merge_current_metrics(parts):
    """One global denominator; never an average of batch/step means."""
    slots = {str(s): {"sumSquaredError": 0., "scalarCount": 0} for s in CURRENT_SLOTS}
    for part in parts:
        for name, value in slots.items():
            value["sumSquaredError"] += part["slots"][name]["sumSquaredError"]
            value["scalarCount"] += part["slots"][name]["scalarCount"]
    for value in slots.values():
        value["mse"] = value["sumSquaredError"]/value["scalarCount"] if value["scalarCount"] else None
    total, count = sum(v["sumSquaredError"] for v in slots.values()), sum(v["scalarCount"] for v in slots.values())
    return {"sumSquaredError": total, "scalarCount": count, "mse": total/count if count else None,
        "slots": slots, "eligibility": "POST_PREFIX_PREINITIALIZED_VISIBLE_AGE_ZERO_AFTER_RESET"}


def event_forward_current(model, batch, counter=None, *, diagnostic=False, deadline=None):
    state = model.initial(len(batch["x"]))
    anchors = [state.clone() for _ in range(batch["quietIndex"].shape[1])]
    predictions = []
    terms = current_observation_terms(None, batch["x"][:, 0], diagnostic=diagnostic)
    for i in range(batch["x"].shape[1]):
        if deadline is not None:
            remaining(deadline)
        state = state.reset(batch["reset"][:, i])
        if counter is not None:
            counter["eventAttempts"] = counter.get("eventAttempts", 0)+1
            counter["inflightEvent"] = i
        predicted, state, current = model.step(batch["x"][:, i], state, batch["dt"][:, i], return_current=True)
        e.count(counter, "event", len(predicted))
        if counter is not None:
            counter["inflightEvent"] = None
        predictions.append(e.normalized(predicted))
        new = current_observation_terms(current, batch["x"][:, i], included=i >= batch["burnIn"], diagnostic=diagnostic)
        terms = tuple(a+b for a,b in zip(terms,new))
        for q in batch["captureAt"].get(i, ()):
            anchors[q] = e.capture(batch["quietIndex"][:, q] == i, state, anchors[q])
    return torch.stack(predictions, 1), anchors, terms


def forward_current(model, batch, counter=None, *, diagnostic=False, deadline=None):
    prediction, anchors, terms = event_forward_current(model, batch, counter, diagnostic=diagnostic, deadline=deadline)
    quiet, zero = [], torch.zeros_like(batch["x"][:, 0])
    for state in anchors:
        branches = []
        for seconds in data.HORIZONS:
            value, _ = model.step(zero, state.clone(), batch["dt"].new_full((len(zero),), seconds*1000), event=False)
            branches.append(e.normalized(value)); e.count(counter, "quiet", len(value))
        quiet.append(torch.stack(branches, 1))
    return prediction, torch.stack(quiet, 1), terms


def train_candidate(run, frozen, device, train, dev, deadline, budget):
    """The existing finite arm loop with the isolated I factory/serialization.

    No old module globals are patched. Optimizer, loss, forward, selection,
    export and checkpoint primitives remain the existing implementations.
    """
    arm = frozen["arms"][0]
    continuous_innovation = frozen.get("continuousInnovation", False)
    current_loss_enabled = frozen.get("currentObservationLoss", False)
    coalesced_checks = frozen.get("coalescedChecks", False)
    selected_class = model_class(coalesced_checks=coalesced_checks, continuous_innovation=continuous_innovation)
    require(arm == candidate_identity(continuous_innovation, current_loss_enabled)[0], "CANDIDATE_ARM")
    model = fresh_model(frozen["hiddenSizes"][arm], coalesced_checks=coalesced_checks, continuous_innovation=continuous_innovation).to(device)
    require(type(model) is selected_class,
            "COALESCED_MODEL_CLASS")
    first = snapshot(model)
    initial_manifest = export_model(run / (arm+"-initial"), model, first)
    optimizer = e.optimizer_for(model, "F", frozen)
    shuffle, manifest = read_json(run / "shuffles.json"), read_json(run / "input-manifest.json")
    require(file_digest(run / "shuffles.json") == manifest["shufflesSha256"] and
            shuffle["rowCount"] == len(train["x"]) and len(shuffle["epochs"]) == frozen["epochs"], "FROZEN_SHUFFLES")
    gradients = {n: {"nonzero": False, "maxAbs": 0.} for n, _ in model.named_parameters()}
    best, updates, exposures, supervised, curves = None, 0, 0, 0, []
    started = time.monotonic()
    try:
        with (run / (arm+"-updates.jsonl")).open("xb") as stream:
            def log(value):
                stream.write(canonical(value)+b"\n"); stream.flush(); os.fsync(stream.fileno())
            for epoch in range(1, frozen["epochs"]+1):
                order = shuffle["epochs"][epoch-1]["order"]
                require(sorted(order) == list(range(len(train["x"]))), "SHUFFLE_PERMUTATION")
                order_hash, losses = digest(canonical(order)), []
                current_parts, original_losses = [], []
                for start in range(0, len(order), frozen["batchSize"]):
                    remaining(deadline)
                    batch = e.batch_from(train, order[start:start+frozen["batchSize"]])
                    optimizer.zero_grad(set_to_none=True)
                    if current_loss_enabled:
                        prediction, quiet_prediction, current_terms = forward_current(model, batch)
                        original_loss = e.level_loss(prediction, quiet_prediction, batch)["level"]
                        loss = original_loss + CURRENT_LOSS_WEIGHT*current_observation_loss_value(current_terms)
                    else:
                        loss = e.level_loss(*e.forward(model, batch), batch)["level"]
                    require(bool(torch.isfinite(loss)), "NONFINITE_LOSS")
                    loss.backward()
                    current_gradients = {}
                    for name, parameter in model.named_parameters():
                        require(parameter.grad is not None and bool(torch.isfinite(parameter.grad).all()), "INVALID_GRADIENT")
                        magnitude = float(parameter.grad.detach().abs().max())
                        current_gradients[name] = magnitude
                        gradients[name]["nonzero"] |= magnitude > 0
                        gradients[name]["maxAbs"] = max(gradients[name]["maxAbs"], magnitude)
                    torch.nn.utils.clip_grad_norm_(model.parameters(), 1., error_if_nonfinite=True)
                    require(budget["inflight"] is None and budget["attempted"] < budget["cap"], "OPTIMIZER_CAP_OR_UNKNOWN")
                    budget["attempted"] += 1
                    budget["inflight"] = {"arm": arm, "nextArmUpdate": updates+1}
                    log({"phase": "BEFORE_OPTIMIZER", "updates": updates, "budget": budget, "epoch": epoch,
                         "shuffleSha256": order_hash, "gradientMaxAbs": current_gradients})
                    optimizer.step()
                    updates += 1; budget["completed"] += 1; budget["inflight"] = None
                    exposures += batch["x"].shape[0]*batch["x"].shape[1]
                    supervised += batch["x"].shape[0]*(batch["x"].shape[1]-batch["burnIn"])
                    log({"phase": "AFTER_OPTIMIZER", "updates": updates, "budget": budget, "epoch": epoch,
                         "eventExposures": exposures, "supervisedEventExposures": supervised})
                    losses.append(float(loss.detach()))
                    if current_loss_enabled:
                        current_parts.append(current_observation_metrics(current_terms))
                        original_losses.append(float(original_loss.detach()))
                    require(all(bool(torch.isfinite(p).all()) for p in model.parameters()), "NONFINITE_PARAMETER")
                entry = {"epoch": epoch, "updates": updates, "shuffleSha256": order_hash, "onlineObjective": sum(losses)/len(losses)}
                if current_loss_enabled:
                    entry.update({"onlineOriginalLP": sum(original_losses)/len(original_losses),
                        "onlineCurrentObservation": merge_current_metrics(current_parts), "currentObservationWeight": CURRENT_LOSS_WEIGHT})
                if epoch in frozen["selectionEpochs"]:
                    predicted = e.rollout(model, dev, deadline=deadline)
                    entry["devA"] = e.level_metrics(*predicted, dev)
                    if best is None or entry["devA"]["level"] < best["metrics"]["level"]:
                        best = {"epoch": epoch, "metrics": entry["devA"], "weights": snapshot(model),
                            "predictions": tuple(v.cpu() for v in predicted),
                            "checkpoint": save_checkpoint(run, model, optimizer, epoch, digest(canonical(frozen)))}
                curves.append(entry)
                print(canonical({"arm": arm, **entry}).decode(), flush=True)
    except BaseException as error:
        write_json(run / (arm+"-failure.json"), {"updates": updates, "budget": budget, "eventExposures": exposures,
            "supervisedEventExposures": supervised, "gradients": gradients, "curve": curves,
            "status": "UNKNOWN_INFLIGHT" if budget["inflight"] else "FAILED_NO_RETRY",
            "type": type(error).__name__, "message": str(error)[:512]})
        try:
            partial = run / (arm+"-partial")
            pm = export_model(partial, model, snapshot(model))
            position = _partial_position(updates, math.ceil(len(train["x"]) / frozen["batchSize"]), budget["inflight"])
            checkpoint = save_checkpoint(run, model, optimizer, position["epoch"], digest(canonical(frozen)))
            checkpoint_path = partial / "checkpoint.f32le"
            descriptors = write_tensor_file(checkpoint_path, checkpoint["tensors"])
            write_json(partial / "checkpoint.json", {
                "format": "affect-adam-diagnostic-checkpoint-v1", "dtype": "float32-le", **position,
                "planSha256": checkpoint["planSha256"], "weightsSha256": pm["weightsSha256"],
                "checkpointSha256": file_digest(checkpoint_path), "tensors": descriptors,
                "cpuRngHex": checkpoint["cpuRngHex"], "cudaRngHex": checkpoint["cudaRngHex"],
                "restorable": False})
        except Exception as save_error:
            write_json(run / (arm+"-partial-save-failure.json"), {"type": type(save_error).__name__, "message": str(save_error)[:512]})
        raise
    require(best is not None and updates == frozen["updatesPerArm"], "UPDATE_COUNT")
    require(exposures == frozen["eventExposuresPerArm"] and supervised == frozen["supervisedEventExposuresPerArm"], "EXPOSURE_COUNT")
    final = snapshot(model)
    final_manifest = export_model(run / (arm+"-final"), model, final)
    write_checkpoint(run / (arm+"-final"), save_checkpoint(run, model, optimizer, frozen["epochs"], digest(canonical(frozen))), final_manifest["weightsSha256"])
    selected_manifest = export_model(run / arm, model, best["weights"])
    write_checkpoint(run / arm, best["checkpoint"], selected_manifest["weightsSha256"])
    # Release GPU training/Adam allocations before the separate selected model.
    model.cpu(); del optimizer, model
    selected, _ = load_model(run / arm, selected_manifest["weightsSha256"], coalesced_checks=coalesced_checks, continuous_innovation=continuous_innovation)
    require(type(selected) is selected_class,
            "COALESCED_MODEL_CLASS")
    predictions = e.rollout(selected, e.cpu_batch(dev), deadline=deadline)
    parity = max(float((a-b).abs().max()) for a, b in zip(predictions, best["predictions"]))
    for label, values in (("selected-device", best["predictions"]), ("cpu", predictions)):
        write_json(run / arm / (label+"-reference.json"), {"weightsSha256": selected_manifest["weightsSha256"],
            "eventPredictions": values[0].tolist(), "quietPredictions": values[1].tolist()})
    changes, final_changes = delta_report(first, best["weights"]), delta_report(first, final)
    result = {"weightsSha256": selected_manifest["weightsSha256"], "initialWeightsSha256": initial_manifest["weightsSha256"],
        "finalWeightsSha256": final_manifest["weightsSha256"], "selectedEpoch": best["epoch"], "updates": updates,
        "eventExposures": exposures, "supervisedEventExposures": supervised, "gradients": gradients,
        "delta": changes, "finalDelta": final_changes, "allTrainableGroupsHadGradient": all(v["nonzero"] for v in gradients.values()),
        "updateScopeValid": all(v["changedElements"] > 0 for d in (changes, final_changes) for v in d.values()),
        "parameterCount": sum(v.numel() for v in first.values()), "selectedDeviceCpuMaxAbs": parity,
        "parityPassed": parity <= TOLERANCE, "selectedDevA": best["metrics"], "trainingCurve": curves,
        "selectionInput": "dev-A", "elapsedSeconds": time.monotonic()-started, "gpu": e.gpu_stats(device),
        "coalescedChecks": coalesced_checks, "modelClass": type(selected).__name__}
    if continuous_innovation:
        result.update({"continuousInnovation": True, "artifactFormat": CONTINUOUS_FORMAT, "candidate": arm})
    if current_loss_enabled:
        result.update({"currentObservationLoss": True, "currentObservationWeight": CURRENT_LOSS_WEIGHT,
            "currentObservationSlots": list(CURRENT_SLOTS), "selectionObjective": "ORIGINAL_DEV_A_L_P"})
    write_json(run / (arm+"-report.json"), result)
    return result, selected


def progress(handle, value):
    handle.write(canonical(value)+b"\n"); handle.flush(); os.fsync(handle.fileno())


def persist_rollout(model, batch, rows, run, split, weight_hash, deadline, stream, *, arm=ARM, current_observation=False):
    directory = run / "predictions" / split
    directory.mkdir(parents=True)
    chunks, receipts = [], []
    for start in range(0, len(rows), 16):
        remaining(deadline)
        stop = min(start+16, len(rows))
        item = {"arm": arm, "split": split, "start": start, "stop": stop, "provenance": "NEW_FORWARD"}
        progress(stream, {**item, "status": "INFLIGHT"})
        counter = dict(eventCalls=0, eventRows=0, quietCalls=0, quietRows=0)
        if current_observation:
            values = forward_current(model, e.batch_from(batch, list(range(start, stop))),
                                     counter, diagnostic=True, deadline=deadline)
            predicted, current_metrics = tuple(v.cpu() for v in values[:2]), current_observation_metrics(values[2])
        else:
            predicted = tuple(v.cpu() for v in e.rollout(model, e.batch_from(batch, list(range(start, stop))),
                              counter=counter, deadline=deadline))
        require(all(bool(torch.isfinite(v).all()) for v in predicted), "NONFINITE_PREDICTION")
        path = directory / ("batch-%04d.json" % start)
        write_json(path, {**item, "weightsSha256": weight_hash, "inputSha256": INPUTS[split][1],
            "identities": [[r["family"], r["replicate"], r.get("noiseReplica")] for r in rows[start:stop]],
            "eventPredictions": predicted[0].tolist(), "quietPredictions": predicted[1].tolist(), "counter": counter})
        receipt = {**item, "path": path.relative_to(run).as_posix(), "sha256": file_digest(path),
                   "scalarCount": sum(v.numel() for v in predicted), "counter": counter}
        if current_observation:
            receipt["currentObservation"] = current_metrics
        progress(stream, {**receipt, "status": "COMMITTED"})
        receipts.append(receipt); chunks.append(predicted)
    return tuple(torch.cat([v[i] for v in chunks]) for i in (0, 1)), receipts


def quality(candidate, baselines, *, continuous_innovation=False, current_observation_loss=False):
    arm, _ = candidate_identity(continuous_innovation, current_observation_loss)
    decision = e.quality_decision({"F": candidate, "O": baselines["O"], "E": baselines["E"]})
    comparisons = {}
    for cadence in ("A", "B"):
        comparisons[cadence] = {}
        for name in ("level", "quiet", "event", "raw7NoiseTwinMse"):
            def value(m):
                d = m["dev"][cadence]
                return d[name] if name == "raw7NoiseTwinMse" else d["objective"][name]
            new, old = value(candidate), value(baselines["F"])
            comparisons[cadence][name] = {"new"+arm: new, "frozenF": old, "difference": new-old}
    result = {**decision, "candidate": arm, "candidateRoleInExistingFunction": "F",
        "baselineArms": ["O", "E"], "baselineProvenance": "PINNED_SELECTED72_REPORTS",
        "oldFComparisonDiagnosticOnly": comparisons,
        "exploratoryMinimumEffect": minimum_effect(candidate, baselines["H"]),
        "frozenHResponseContext": baselines["H"]["originalResponseContext"],
        "oldFResponseContext": baselines["F"]["originalResponseContext"],
        "frozenOResponseContext": baselines["O"]["originalResponseContext"],
        "frozenEResponseContext": baselines["E"]["originalResponseContext"]}
    if continuous_innovation:
        result["frozenIComparisonDiagnosticOnly"] = innovation_comparison(candidate, baselines["I"], candidate_arm=arm)
    return result


def innovation_comparison(candidate, innovation, *, candidate_arm="J"):
    """Frozen I report-only differences; no threshold or new quality gate."""
    contexts = [e.response_context(m["probabilityMean"]) for m in (candidate, innovation)]
    identity = lambda r: (r["family"], r["direction"], r["scale"])
    passing = [{identity(r) for r in c["groups"] if r["pass"]} for c in contexts]
    slow = [[r["integralAbsoluteError"] for r in m["probabilityMean"] if r["scale"] == "slow"]
            for m in (candidate, innovation)]
    means = [sum(v)/24 if len(v) == 24 and all(e.finite(x) for x in v) else None for v in slow]
    differences = {}
    for cadence in ("A", "B"):
        for key in ("level", "quiet", "event", "raw7NoiseTwinMse"):
            values = [m["dev"][cadence][key] if key == "raw7NoiseTwinMse" else
                      m["dev"][cadence]["objective"][key] for m in (candidate, innovation)]
            differences[cadence+"/"+key] = {candidate_arm: values[0], "I": values[1], "difference": values[0]-values[1]}
    return {"role": "DIAGNOSTIC_ONLY_NO_ADDED_GATE", "metricsSha256": I_REFERENCES["metrics.json"],
        "coverage": [c["coverage"] for c in contexts], "passingCounts": [len(v) for v in passing],
        "newPassingIdentities": sorted(passing[0]-passing[1]), "regressedIdentities": sorted(passing[1]-passing[0]),
        "slowIaeMeans": means, "slowIaeDifference": means[0]-means[1] if all(v is not None for v in means) else None,
        "devDifferences": differences, "newHoldout": False}


def minimum_effect(candidate, history):
    contexts = [e.response_context(m["probabilityMean"]) for m in (candidate, history)]
    complete = all(c["coverage"]["pass"] and all(e.absolute_crossing_distance(r) is not None
                   for r in c["groups"]) for c in contexts)
    identity = lambda r: (r["family"], r["direction"], r["scale"])
    passing = [{identity(r) for r in c["groups"] if r["pass"]} for c in contexts]
    regressed = sorted(passing[1]-passing[0])
    means = []
    for metrics in (candidate, history):
        values = [r["integralAbsoluteError"] for r in metrics["probabilityMean"] if r["scale"] == "slow"]
        valid = len(values) == 24 and all(e.finite(v) for v in values)
        complete = complete and valid
        means.append(sum(values)/24 if valid else None)
    gates = {"complete": complete, "oldHPassingIdentitiesRetained": not regressed and len(passing[1]) == 27,
             "slowIaeReduction10Percent": complete and means[0] <= .9*means[1]}
    comparisons = {}
    for cadence in ("A", "B"):
        for field in ("level", "quiet", "raw7NoiseTwinMse"):
            values = [m["dev"][cadence][field] if field == "raw7NoiseTwinMse" else
                      m["dev"][cadence]["objective"][field] for m in (candidate, history)]
            name = cadence+"/"+field
            gates[name] = all(e.finite(v) for v in values) and values[0] <= 1.05*values[1]
            comparisons[name] = {"candidate": values[0], "frozenH": values[1], "maximumRatio": 1.05}
    return {"effectMet": all(gates.values()), "gates": gates, "slowIaeMeans": means,
        "slowGroupCount": 24, "oldHPassingCount": len(passing[1]), "regressedIdentities": regressed,
        "comparisons": comparisons, "role": "EXPLORATORY_ONLY_NOT_ORIGINAL_QUALITY_GATE", "newHoldout": False}


def horizon_visibility(prediction, quiet, batch):
    """Evaluation-only sums/counts; no additional forward, target, filtering or loss."""
    groups = ("ALL", "driverVisible", "confidenceOnly", "OTHER")
    def visibility(mask):
        return "driverVisible" if bool(mask[7]) else "confidenceOnly" if bool(mask[6]) and int(mask.sum()) == 1 else "OTHER"
    def empty():
        return {g: {k: {"sumSquaredError": 0., "scalarCount": 0} for k in ("slow", "all16")} for g in groups}
    def add(bucket, group, difference):
        for label in ("ALL", group):
            for key, value in (("slow", difference[1:2]), ("all16", difference)):
                bucket[label][key]["sumSquaredError"] += float(value.square().sum())
                bucket[label][key]["scalarCount"] += value.numel()
    event, horizons = empty(), {str(q): empty() for q in data.HORIZONS}
    p, q = prediction.double()-batch["y"].double(), quiet.double()-batch["qy"].double()
    require(bool(torch.isfinite(p).all()) and bool(torch.isfinite(q).all()), "STRATUM_NONFINITE")
    for row in range(len(p)):
        for i in range(batch["burnIn"], p.shape[1]):
            add(event, visibility(batch["x"][row,i,16:32]), p[row,i])
        for anchor, index in enumerate(batch["quietIndex"][row].tolist()):
            group = visibility(batch["x"][row,index,16:32])
            for horizon, seconds in enumerate(data.HORIZONS):
                add(horizons[str(seconds)], group, q[row,anchor,horizon])
    for bucket in (event, *horizons.values()):
        for fields in bucket.values():
            for stats in fields.values():
                stats["mse"] = stats["sumSquaredError"]/stats["scalarCount"] if stats["scalarCount"] else None
    return {"eventPostPrefix": event, "quietByHorizonSeconds": horizons,
        "forecastTotalSeconds": [q+15 for q in data.HORIZONS], "supervisionChanged": False,
        "visibilityDefinition": "driverVisible=mask7; confidenceOnly=only mask6; otherwise OTHER; ALL includes all"}


@torch.no_grad()
def evaluate_candidate(run, model, report, rows, baselines, device, deadline, *, coalesced_checks=False, continuous_innovation=False, current_observation_loss=False):
    selected_class = model_class(coalesced_checks=coalesced_checks, continuous_innovation=continuous_innovation)
    require(report.get("continuousInnovation", False) is continuous_innovation, "CONTINUOUS_INNOVATION")
    arm, scope = candidate_identity(continuous_innovation, current_observation_loss)
    require(report.get("currentObservationLoss", False) is current_observation_loss, "CURRENT_OBSERVATION_LOSS")
    require(type(coalesced_checks) is bool and report.get("coalescedChecks", False) is coalesced_checks, "COALESCED_CHECKS")
    require(type(model) is selected_class,
            "COALESCED_MODEL_CLASS")
    outputs, receipts, quiet = {}, {}, {}
    names = tuple(name for name in INPUTS if name != "train-B")
    batches = {name: e.pack(rows[name], device) for name in names}
    model.to(device)
    with (run / "evaluation-progress.jsonl").open("xb") as stream:
        for name in names:
            outputs[name], receipts[name] = persist_rollout(model, batches[name], rows[name], run, name,
                report["weightsSha256"], deadline, stream, arm=arm,
                current_observation=current_observation_loss and name in ("dev-A", "dev-B"))
        for cadence in ("A", "B"):
            remaining(deadline)
            progress(stream, {"operation": "quiet-"+cadence, "status": "INFLIGHT"})
            counter = dict(eventCalls=0, eventRows=0, quietCalls=0, quietRows=0)
            result = e.quiet_insertion(model, batches["dev-"+cadence], counter)
            path = run / ("quiet-"+cadence+".json")
            write_json(path, {"weightsSha256": report["weightsSha256"], "inputSha256": INPUTS["dev-"+cadence][1],
                "result": result, "counter": counter, "provenance": "NEW_FORWARD"})
            quiet[cadence] = {**result, "sha256": file_digest(path), "counter": counter}
            progress(stream, {"operation": "quiet-"+cadence, "status": "COMMITTED", **quiet[cadence]})
    model.cpu()
    remaining(deadline)
    metrics = e.summarize({arm: outputs}, rows, {n: e.cpu_batch(b) for n, b in batches.items()})[arm]
    metrics["horizonVisibility"] = {c: horizon_visibility(*outputs["dev-"+c], e.cpu_batch(batches["dev-"+c])) for c in ("A","B")}
    if current_observation_loss:
        metrics["currentObservation"] = {c: merge_current_metrics([r["currentObservation"] for r in receipts["dev-"+c]])
                                         for c in ("A", "B")}
        for c in ("A", "B"):
            expected = expected_current_counts(rows["dev-"+c])
            require([metrics["currentObservation"][c]["slots"][str(s)]["scalarCount"] for s in CURRENT_SLOTS] == expected,
                    "CURRENT_OBSERVATION_COUNT")
    decision = quality(metrics, baselines, continuous_innovation=continuous_innovation,
                       current_observation_loss=current_observation_loss)
    write_json(run / "metrics.json", e.json_safe({"scope": scope, "candidate": metrics, "qualityDecision": decision,
        "baselineMetricsSha256": REFERENCES["analysis/metrics.json"], "historyMetricsSha256": H_REFERENCES["metrics.json"]}))
    write_json(run / "evaluation-evidence.json", {"splits": receipts, "quietInsertion": quiet,
        "metricsSha256": file_digest(run / "metrics.json"), "oldModelForwards": 0, "newModel": arm})
    return decision, quiet


def load_run(run):
    frozen = read_json(run / "run-plan.json")
    require(frozen == plan(frozen["device"], coalesced_checks=frozen.get("coalescedChecks", False),
            continuous_innovation=frozen.get("continuousInnovation", False),
            current_observation_loss=frozen.get("currentObservationLoss", False)), "PLAN_OR_SOURCE_CHANGED")
    return frozen


def load_frozen_rows(run):
    result = {}
    for name, (count, sha) in INPUTS.items():
        raw = pinned_bytes(run / (name+".jsonl"), sha)
        result[name] = [json.loads(line) for line in raw.splitlines()]
        require(len(result[name]) == count, "INPUT_ROW_COUNT")
    return result


def worker(run, deadline):
    frozen, index = load_run(run), read_json(run / "INDEX.json")
    arm = frozen["arms"][0]
    write_json(run / "worker-start.json", {"pid": os.getpid(), "beforeOptimizerUpdates": 0})
    device = e.configure(frozen["device"], data.SEED)
    write_json(run / "allocator-limit.json", e.gpu_allocator_limit(device))
    rows, baselines = prepare_inputs(run, Path(index["originalRun"]), Path(index["referenceRoot"]), Path(index["historyRun"]), deadline,
        innovation_run=Path(index["innovationRun"]) if frozen.get("continuousInnovation", False) else None)
    budget = e.begin_updates(run, frozen["totalUpdates"])
    report, model = train_candidate(run, frozen, device, e.pack(rows["train-B"], device),
                                    e.pack(rows["dev-A"], device), deadline, budget)
    require(report["parameterCount"] == frozen["parameterCounts"][arm] and
            budget["attempted"] == budget["completed"] == 432 and budget["inflight"] is None, "TRAINING_COUNTS")
    write_json(run / "training-evidence.json", {"scope": frozen["format"], "arm": report, "budget": budget,
        "inputManifestSha256": file_digest(run / "input-manifest.json"), "quality": "NOT_YET_EVALUATED"})
    decision, quiet = evaluate_candidate(run, model, report, rows, baselines, device, deadline,
                                         coalesced_checks=frozen.get("coalescedChecks", False),
                                         continuous_innovation=frozen.get("continuousInnovation", False),
                                         current_observation_loss=frozen.get("currentObservationLoss", False))
    write_json(run / "training-report.json", e.json_safe({"scope": frozen["format"], "arm": report, "budget": budget,
        "planSha256": digest(canonical(frozen)), "qualityDecision": decision, "quietInsertion": quiet,
        "gpu": e.gpu_stats(device), "elapsedSeconds": time.monotonic()-PROCESS_STARTED,
        "oldExperimentStatus": "UNCHANGED_FAILED_OR_UNKNOWN", "formalSealed": "NOT_RUN", "typescriptParity": "NOT_RUN"}))


@torch.no_grad()
def cold_reload(run, frozen, info, rows, deadline, launcher_pid):
    require(os.getpid() != launcher_pid, "FRESH_PROCESS_REQUIRED")
    arm = frozen["arms"][0]
    continuous_innovation = frozen.get("continuousInnovation", False)
    current_loss_enabled = frozen.get("currentObservationLoss", False)
    coalesced_checks = frozen.get("coalescedChecks", False)
    selected_class = model_class(coalesced_checks=coalesced_checks, continuous_innovation=continuous_innovation)
    require(arm == candidate_identity(continuous_innovation, current_loss_enabled)[0], "CANDIDATE_ARM")
    selected, _ = load_model(run / arm, info["weightsSha256"], coalesced_checks=coalesced_checks, continuous_innovation=continuous_innovation)
    first, _ = load_model(run / (arm+"-initial"), info["initialWeightsSha256"], coalesced_checks=coalesced_checks, continuous_innovation=continuous_innovation)
    final, _ = load_model(run / (arm+"-final"), info["finalWeightsSha256"], coalesced_checks=coalesced_checks, continuous_innovation=continuous_innovation)
    require(all(type(model) is selected_class
                for model in (selected, first, final)), "COALESCED_MODEL_CLASS")
    reference = read_json(run / arm / "cpu-reference.json")
    require(reference["weightsSha256"] == info["weightsSha256"], "REFERENCE_BINDING")
    counter = dict(eventCalls=0, eventRows=0, quietCalls=0, quietRows=0)
    values = e.rollout(selected, e.pack(rows, torch.device("cpu")), deadline=deadline, counter=counter)
    error = max(float((v-torch.tensor(reference[k])).abs().max()) for v, k in
                zip(values, ("eventPredictions", "quietPredictions")))
    selected_updates = info["updates"]*info["selectedEpoch"]//frozen["epochs"]
    plan_hash = digest(canonical(frozen))
    sb = e.prior.checkpoint_binding(run / arm, info["weightsSha256"], plan_hash, info["selectedEpoch"], selected_updates)
    fb = e.prior.checkpoint_binding(run / (arm+"-final"), info["finalWeightsSha256"], plan_hash, frozen["epochs"], info["updates"])
    deltas = delta_report(snapshot(first), snapshot(selected)) == info["delta"] and delta_report(snapshot(first), snapshot(final)) == info["finalDelta"]
    result = {"pass": error <= TOLERANCE and sb and fb and deltas, "maxAbs": error,
        "selectedCheckpointBinding": sb, "finalCheckpointBinding": fb, "actualDeltasMatch": deltas,
        "selectedOptimizerUpdates": selected_updates, "finalOptimizerUpdates": info["updates"], "forwardCounters": counter}
    remaining(deadline)
    frames = e.golden(selected, info["weightsSha256"], rows[0])
    write_json(run / arm / "golden.json", frames)
    receipt = {**result, "freshProcess": True, "pid": os.getpid(), "launcherPid": launcher_pid,
        "goldenFrames": len(frames["frames"]), "goldenSha256": file_digest(run / arm / "golden.json"),
        "device": "cpu", "optimizerUpdates": 0, "typescriptParity": "NOT_RUN",
        "coalescedChecks": coalesced_checks, "modelClass": type(selected).__name__}
    if continuous_innovation:
        receipt.update({"continuousInnovation": True, "artifactFormat": CONTINUOUS_FORMAT, "candidate": arm})
    if current_loss_enabled:
        receipt["currentObservationLoss"] = True
    write_json(run / "reload-report.json", receipt)
    return receipt



def expected_current_counts(rows):
    """Independent metadata denominator; no prediction or teacher target is consulted."""
    counts = [0]*len(CURRENT_SLOTS)
    for row in rows:
        initialized = False
        for index, event in enumerate(row["events"]):
            if event.get("reset", False):
                initialized = False
            present = any(event["mask"])
            if index >= row["burnIn"] and initialized and present:
                for k, slot in enumerate(CURRENT_SLOTS):
                    counts[k] += int(bool(event["mask"][slot]) and event["ageMs"][slot] == 0)
            if present:
                initialized = True
    return counts


@torch.no_grad()
def diagnose_current(run, checkpoint_run):
    """Root-only once diagnostic: fixed completed J, current readout only, no old quality replay."""
    independent_roots(run, checkpoint_run)
    run.mkdir()
    deadline = PROCESS_STARTED+55
    sources = source_hashes()
    protocol_path = HERE / "CURRENT-OBSERVATION-LOSS-PROTOCOL.md"
    sources[protocol_path.relative_to(ROOT).as_posix()] = file_digest(protocol_path)
    write_json(run / "INDEX.json", {"scope": K_SCOPE+"_FIXED_J_CURRENT_DIAGNOSTIC", "pid": os.getpid(),
        "sourceSha256": sources, "fixedCheckpointRun": str(checkpoint_run), "fixedJReferences": J_CURRENT_PINS,
        "weightsSha256": J_CURRENT_WEIGHTS, "totalSecondsExternalCap": 60, "cooperativeSeconds": 55,
        "device": "cpu", "threads": 1, "loaderCap": 1, "eventStepCap": 576, "eventRowCap": 9216,
        "optimizerUpdates": 0, "backwardCalls": 0, "quietCalls": 0, "oldQualityRecomputed": False})
    with (run / "diagnostic.once").open("xb") as marker:
        marker.write(canonical({"pid": os.getpid(), "retry": "NONE"}))
    calls = {"loaderAttempts": 0, "modelConstructions": 0, "eventAttempts": 0, "eventCalls": 0,
             "eventRows": 0, "quietCalls": 0, "quietRows": 0, "inflightEvent": None}
    metrics, completed_batches, active = {}, [], None
    try:
        remaining(deadline)
        info, _ = pinned_json(checkpoint_run / "J-report.json", J_CURRENT_PINS["J-report.json"])
        manifest, _ = pinned_json(checkpoint_run / "J/manifest.json", J_CURRENT_PINS["J/manifest.json"])
        require(info["selectedEpoch"] == 72 and info["updates"] == 432 and
                info["weightsSha256"] == J_CURRENT_WEIGHTS and manifest["weightsSha256"] == J_CURRENT_WEIGHTS and
                manifest["hiddenSize"] == 600 and manifest["format"] == CONTINUOUS_FORMAT, "FIXED_J_SELECTED72")
        rows = {}
        expected = {}
        for name in ("dev-A", "dev-B"):
            remaining(deadline)
            raw = pinned_bytes(checkpoint_run / (name+".jsonl"), INPUTS[name][1])
            rows[name] = [json.loads(line) for line in raw.splitlines()]
            require(len(rows[name]) == 48 and all(len(r["events"]) == 96 and r["burnIn"] == 8 for r in rows[name]),
                    "FIXED_J_DIAGNOSTIC_ROWS")
            expected[name] = expected_current_counts(rows[name])
        write_json(run / "expected-counts.json", {"slots": list(CURRENT_SLOTS), "perSplit": expected,
            "inputSha256": {name: INPUTS[name][1] for name in rows}})
        e.configure("cpu", data.SEED)
        calls["loaderAttempts"] += 1
        model, loaded = load_model(checkpoint_run / "J", J_CURRENT_WEIGHTS,
                                   coalesced_checks=True, continuous_innovation=True)
        calls["modelConstructions"] += 1
        require(type(model) is model_class(coalesced_checks=True, continuous_innovation=True) and loaded == manifest,
                "FIXED_J_DIAGNOSTIC_CLASS")
        with (run / "progress.jsonl").open("xb") as stream:
            for name in ("dev-A", "dev-B"):
                parts = []
                for start in range(0, 48, 16):
                    remaining(deadline)
                    active = {"split": name, "start": start, "stop": start+16}
                    progress(stream, {**active, "status": "INFLIGHT", "calls": calls})
                    subset = rows[name][start:start+16]
                    # Only observation inputs/clock/reset are materialized for this diagnostic.
                    batch = {"x": torch.tensor([[e.event_input(ev) for ev in row["events"]] for row in subset], dtype=torch.float32),
                        "dt": torch.tensor([[ev["elapsedMs"] for ev in row["events"]] for row in subset], dtype=torch.float32),
                        "reset": torch.tensor([[ev.get("reset", False) for ev in row["events"]] for row in subset], dtype=torch.bool),
                        "quietIndex": torch.empty((16,0), dtype=torch.long), "captureAt": {}, "burnIn": 8}
                    _, _, terms = event_forward_current(model, batch, calls, diagnostic=True, deadline=deadline)
                    current = current_observation_metrics(terms)
                    path = run / (name+"-%04d.json" % start)
                    write_json(path, {**active, "currentObservation": current, "inputSha256": INPUTS[name][1],
                        "weightsSha256": J_CURRENT_WEIGHTS, "identities": [[r["family"],r["replicate"]] for r in subset],
                        "calls": dict(calls), "scope": "CURRENT_READOUT_ONLY"})
                    receipt = {**active, "path": path.name, "sha256": file_digest(path)}
                    completed_batches.append(receipt); parts.append(current)
                    progress(stream, {**receipt, "status": "COMMITTED", "calls": calls})
                    active = None
                metrics[name] = merge_current_metrics(parts)
                require([metrics[name]["slots"][str(s)]["scalarCount"] for s in CURRENT_SLOTS] == expected[name],
                        "CURRENT_OBSERVATION_COUNT")
        remaining(deadline)
        require(calls["loaderAttempts"] == calls["modelConstructions"] == 1 and
                calls["eventAttempts"] == calls["eventCalls"] == 576 and calls["eventRows"] == 9216 and
                calls["quietCalls"] == 0 and calls["inflightEvent"] is None and len(completed_batches) == 6,
                "CURRENT_DIAGNOSTIC_CALL_COUNT")
        write_json(run / "current-observation-report.json", {"status": "CALCULATIONS_COMPLETE", "pid": os.getpid(),
            "completionRequires": "EXIT_ZERO_NO_FAILURE_AND_ROOT_WHOLE_PROCESS_TREE_60S_PASS",
            "candidate": "FIXED_J_SELECTED72", "weightsSha256": J_CURRENT_WEIGHTS, "sourceSha256": sources,
            "inputSha256": {name: INPUTS[name][1] for name in rows}, "currentObservation": metrics,
            "expectedCounts": expected, "batches": completed_batches, "calls": calls,
            "optimizerUpdates": 0, "backwardCalls": 0, "oldQualityRecomputed": False,
            "elapsedSeconds": time.monotonic()-PROCESS_STARTED, "formalSealed": "NOT_RUN"})
        remaining(deadline)
    except BaseException as error:
        write_json(run / "failure.json", {"status": "INCOMPLETE_NO_RETRY", "type": type(error).__name__,
            "message": str(error)[:512], "calls": calls, "inflightBatch": active, "completedBatches": completed_batches,
            "elapsedSeconds": time.monotonic()-PROCESS_STARTED, "optimizerUpdates": 0, "backwardCalls": 0})
        raise


def completion(report, cpu, elapsed):
    info, budget = report["arm"], report["budget"]
    numeric = (cpu.get("pass") is True and cpu.get("freshProcess") is True and cpu.get("goldenFrames") == 16 and
        cpu.get("pid") != cpu.get("launcherPid") and info["parityPassed"] and
        set(report["quietInsertion"]) == {"A", "B"} and all(v["pass"] for v in report["quietInsertion"].values()))
    updates = (info["allTrainableGroupsHadGradient"] and info["updateScopeValid"] and info["updates"] == 432 and
        budget["attempted"] == budget["completed"] == 432 and budget["inflight"] is None)
    budget_ok = e.finite(elapsed) and 0 <= elapsed <= MAX_SECONDS
    quality_ok = report["qualityDecision"]["qualityPass"]
    return {"scope": report.get("scope", SCOPE), "status": "COMPLETED", "numericalPass": numeric, "updateScopePass": updates,
        "budgetPass": budget_ok, "qualityPass": quality_ok, "developerPass": numeric and updates and budget_ok and quality_ok,
        "elapsedSeconds": elapsed, "oldExperimentStatus": "UNCHANGED_FAILED_OR_UNKNOWN",
        "formalSealed": "NOT_RUN", "typescriptParity": "NOT_RUN"}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    train = sub.add_parser("train")
    train.add_argument("--run-dir", required=True); train.add_argument("--device", required=True)
    train.add_argument("--original-run", required=True); train.add_argument("--reference-root", required=True)
    train.add_argument("--history-run", required=True)
    train.add_argument("--coalesced-checks", action="store_true")
    train.add_argument("--continuous-innovation", action="store_true")
    train.add_argument("--current-observation-loss", action="store_true")
    train.add_argument("--innovation-run")
    diagnostic = sub.add_parser("diagnose-current")
    diagnostic.add_argument("--run-dir", required=True)
    diagnostic.add_argument("--checkpoint-run", required=True)
    for name in ("_worker", "_reload"):
        child = sub.add_parser(name)
        child.add_argument("--run-dir", required=True); child.add_argument("--deadline-monotonic", type=float, required=True)
    args = parser.parse_args(); check_temp_binding()
    run = external_path(args.run_dir)
    if args.command == "diagnose-current":
        return diagnose_current(run, external_path(args.checkpoint_run))
    if args.command != "train":
        remaining(args.deadline_monotonic)
        # Each internal phase is exclusive; stale/unknown work is never resumed.
        with (run / (args.command+".once")).open("xb") as marker:
            marker.write(canonical({"pid": os.getpid(), "retry": "NONE"}))
        if args.command == "_worker":
            return worker(run, args.deadline_monotonic)
        frozen = load_run(run); e.configure("cpu", data.SEED)
        report, index = read_json(run / "training-report.json"), read_json(run / "INDEX.json")
        require(report["planSha256"] == digest(canonical(frozen)), "REPORT_BINDING")
        raw = pinned_bytes(run / "dev-A.jsonl", INPUTS["dev-A"][1])
        return cold_reload(run, frozen, report["arm"], [json.loads(line) for line in raw.splitlines()],
                           args.deadline_monotonic, index["launcherPid"])
    original, references, history = external_path(args.original_run), external_path(args.reference_root), external_path(args.history_run)
    require(bool(args.innovation_run) == args.continuous_innovation, "J_REQUIRES_I_REPORT_ONLY_RUN")
    innovation = external_path(args.innovation_run) if args.continuous_innovation else None
    independent_roots(run, original, references, history, *([innovation] if innovation is not None else []))
    frozen = plan(args.device, coalesced_checks=args.coalesced_checks, continuous_innovation=args.continuous_innovation,
                  current_observation_loss=args.current_observation_loss)
    run.mkdir()
    deadline = PROCESS_STARTED+MAX_SECONDS
    index = {"scope": frozen["format"], "launcherPid": os.getpid(), "startedMonotonic": PROCESS_STARTED,
        "deadlineMonotonic": deadline, "originalRun": str(original), "referenceRoot": str(references), "historyRun": str(history),
        "planSha256": digest(canonical(frozen)), "newOptimizerCap": 432, "oldOptimizerUpdates": 0}
    if innovation is not None:
        index["innovationRun"] = str(innovation)
    write_json(run / "INDEX.json", index)
    write_json(run / "run-plan.json", frozen); (run / "temp").mkdir()
    environment = {**os.environ, **{k: str(run / "temp") for k in ("TEMP", "TMP", "TMPDIR")},
        "PYTHONDONTWRITEBYTECODE": "1", "OMP_NUM_THREADS": "1", "MKL_NUM_THREADS": "1"}
    try:
        for phase in ("_worker", "_reload"):
            remaining(deadline-5)
            child_env = dict(environment)
            if phase == "_reload" or args.device == "cpu":
                child_env["CUDA_VISIBLE_DEVICES"] = "-1"
            with (run / (phase+".stdout.log")).open("xb") as out, (run / (phase+".stderr.log")).open("xb") as err:
                child = subprocess.run([sys.executable, "-I", "-B", str(Path(__file__)), phase,
                    "--run-dir", str(run), "--deadline-monotonic", str(deadline-5)], env=child_env,
                    stdin=subprocess.DEVNULL, stdout=out, stderr=err, timeout=deadline-time.monotonic(), check=False)
            require(child.returncode == 0, phase.upper()+"_FAILED")
        report, cpu = read_json(run / "training-report.json"), read_json(run / "reload-report.json")
        result = completion(report, cpu, time.monotonic()-PROCESS_STARTED)
        write_json(run / "stage-result.json", result)
        require(result["numericalPass"] and result["updateScopePass"] and result["budgetPass"], "NUMERIC_UPDATE_OR_BUDGET_FAILED")
    except BaseException as error:
        write_json(run / "failure.json", {"status": "FAILED_OR_UNKNOWN", "type": type(error).__name__,
            "message": str(error)[:512], "elapsedSeconds": time.monotonic()-PROCESS_STARTED, "retry": "NONE"})
        raise


if __name__ == "__main__":
    main()
