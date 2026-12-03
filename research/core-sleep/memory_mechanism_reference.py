"""Bounded synthetic C0 grid. Formal execution is scheduled separately by Root."""
from __future__ import annotations

import argparse
import json
import math
import os
from pathlib import Path
import platform
import time

import torch
from torch import nn

from kl_anchor_reference import restore_tensor, state_records, tensor_record
import memory_mechanism_tasks as tasks


def configure_cpu():
    torch.set_default_dtype(torch.float64)
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    torch.random.default_generator.manual_seed(tasks.PLAN["seed"])


def write_json(path, value, replace=False):
    path = Path(path)
    raw = tasks.canonical(value)
    if replace:
        temporary = path.with_name(path.name + ".tmp")
        temporary.write_bytes(raw)
        os.replace(temporary, path)
    else:
        with path.open("xb") as stream:
            stream.write(raw)


class MemoryCell(nn.Module):
    def __init__(self, kind):
        super().__init__()
        if kind not in tasks.KINDS:
            raise ValueError("Unknown frozen cell kind")
        self.kind = kind
        generator = torch.Generator(device="cpu").manual_seed(tasks.PLAN["seed"])
        for name, shape, scale in (("embedding", (24, 8), .2), ("input_weight", (16, 8), .2),
                                   ("recurrent", (16, 16), .1), ("bias", (16,), .05),
                                   ("aux_input", (16, 8), .2), ("aux_recurrent", (16, 16), .1),
                                   ("aux_bias", (16,), .05), ("output_weight", (24, 16), .2),
                                   ("output_bias", (24,), .05)):
            setattr(self, name, nn.Parameter(torch.randn(shape, generator=generator,
                                                        dtype=torch.float64, device="cpu") * scale))

    def step(self, embedding, hidden, override=None):
        if override is not None and (self.training or self.kind != "learned_gate"):
            raise ValueError("Overrides are frozen-observer-only learned_gate operations")
        candidate = torch.tanh(self.input_weight @ embedding + self.recurrent @ hidden + self.bias)
        auxiliary = self.aux_input @ embedding + self.aux_recurrent @ hidden + self.aux_bias
        if self.kind == "learned_gate":
            native_gate = torch.sigmoid(auxiliary)
            gate = native_gate
            if isinstance(override, torch.Tensor):
                if (override.shape != (16,) or override.dtype != torch.float64 or override.device.type != "cpu"
                        or not bool(torch.isfinite(override).all()) or bool(((override < 0) | (override > 1)).any())):
                    raise ValueError("Invalid frozen gate mean")
                gate = override
            elif override is not None and override != "drop_carry_term":
                raise ValueError("Unknown intervention")
            carry = gate * hidden
            if isinstance(override, str):
                carry = torch.zeros_like(carry)
            updated = carry + (1 - gate) * candidate
        else:
            native_gate = None
            combined = (candidate + torch.tanh(auxiliary)) / 2
            updated = combined if self.kind == "dual_tanh" else .5 * hidden + .5 * combined
        return updated, dict(hidden=updated, candidate=candidate, nativeGate=native_gate)

    def forward(self, ids):
        hidden = torch.zeros(16, dtype=torch.float64, device="cpu")
        logits = []
        for token in ids:
            hidden, _ = self.step(self.embedding[token], hidden)
            logits.append(self.output_weight @ hidden + self.output_bias)
        return torch.stack(logits)


def load_cell(kind, records, trainable=False):
    model = MemoryCell(kind)
    model.load_state_dict({name: restore_tensor(value) for name, value in records.items()}, strict=True)
    model.train(trainable)
    for parameter in model.parameters():
        parameter.requires_grad_(trainable)
        parameter.grad = None
    return model


def optimizer_for(model):
    return torch.optim.SGD(model.parameters(), lr=tasks.PLAN["learningRate"], momentum=0,
                           weight_decay=0, foreach=False)


def training_loss(model, rows):
    terms = []
    for item in rows:
        all_logits = model(item["prefixIds"] + item["completionIds"][:-1])
        start = len(item["prefixIds"]) - 1
        logits = all_logits[start:start + len(item["completionIds"])]
        targets = torch.tensor(item["completionIds"], dtype=torch.long, device="cpu")
        terms.append(-torch.log_softmax(logits, -1).gather(1, targets[:, None]).sum())
    return sum(terms) / sum(len(item["completionIds"]) for item in rows)


def trajectory(model, item, override=None):
    """Observer intervention is confined to the suffix after the native h_x."""
    hidden = torch.zeros(16, dtype=torch.float64, device="cpu")
    records = []
    for position, token in enumerate(item["prefixIds"]):
        intervention = None
        if position >= 3 and override is not None:
            intervention = override[position - 3] if isinstance(override, list) else override
        hidden, record = model.step(model.embedding[token], hidden, intervention)
        records.append(record)
    return records


def stage_states(records):
    return dict(x=records[2]["hidden"], sep=records[-2]["hidden"], y=records[-1]["hidden"])


def prediction_from_hidden(model, hidden):
    answer_logits = model.output_weight @ hidden + model.output_bias
    answer = int(answer_logits.argmax())
    next_hidden, _ = model.step(model.embedding[answer], hidden)
    end_logits = model.output_weight @ next_hidden + model.output_bias
    return [answer, int(end_logits.argmax())], torch.stack((answer_logits, end_logits))


def evaluate(model, rows, override=None):
    predictions, states, logits = {}, {}, {}
    with torch.no_grad():
        for item in rows:
            trace = trajectory(model, item, override)
            stages = stage_states(trace)
            prediction, scores = prediction_from_hidden(model, stages["y"])
            key = item["sampleId"]
            predictions[key], states[key], logits[key] = prediction, stages, scores
    return tasks.score(rows, predictions), states, logits


def ridge_fit(states, labels, classes):
    features = torch.cat((states, torch.ones((len(states), 1), dtype=torch.float64)), dim=1)
    targets = torch.eye(classes, dtype=torch.float64)[labels]
    penalty = torch.eye(features.shape[1], dtype=torch.float64) * tasks.PLAN["ridgeLambda"]
    penalty[-1, -1] = 0
    coefficients = torch.linalg.solve(features.T @ features / len(states) + penalty,
                                      features.T @ targets / len(states))
    if not bool(torch.isfinite(coefficients).all()):
        raise RuntimeError("Nonfinite ridge coefficients")
    return coefficients


def ridge_score(coefficients, states, labels, classes):
    features = torch.cat((states, torch.ones((len(states), 1), dtype=torch.float64)), dim=1)
    predicted = (features @ coefficients).argmax(dim=1).tolist()
    by_class = {str(c): dict(count=labels.count(c),
                             correct=sum(p == y for p, y in zip(predicted, labels) if y == c))
                for c in range(classes)}
    if any(row["count"] == 0 for row in by_class.values()):
        raise ValueError("Readout evaluation requires every registered class")
    correct = sum(p == y for p, y in zip(predicted, labels))
    return dict(count=len(labels), correct=correct, predictions=predicted, byClass=by_class,
                macroAccuracy=sum(r["correct"] / r["count"] for r in by_class.values()) / classes,
                interpretation="LINEAR_READOUT_SUCCEEDED" if correct == len(labels) else "UNIDENTIFIED")


def fit_readouts(calibration, states):
    readouts = {}
    with torch.no_grad():
        for stage in ("x", "sep", "y"):
            features = torch.stack([states[r["sampleId"]][stage] for r in calibration])
            readouts[stage] = {}
            for label, classes in (("x", 8), ("parity", 2)):
                labels = [r["x"] if label == "x" else r["x"] % 2 for r in calibration]
                readouts[stage][label] = ridge_fit(features, labels, classes)
    return readouts


def score_readouts(readouts, rows, states):
    result = {}
    with torch.no_grad():
        for stage, heads in readouts.items():
            features = torch.stack([states[r["sampleId"]][stage] for r in rows])
            result[stage] = {label: ridge_score(head, features,
                                              [r["x"] if label == "x" else r["x"] % 2 for r in rows],
                                              8 if label == "x" else 2) for label, head in heads.items()}
    return result


def suffix_hidden(model, hidden, suffix):
    for token in suffix:
        hidden, _ = model.step(model.embedding[token], hidden)
    return hidden


def contrast_observations(model, rows, states):
    by_pair = {(r["x"], r["y"]): r for r in rows}
    output = []
    for lower, upper, y in tasks.DONORS:
        low, high = by_pair[lower, y], by_pair[upper, y]
        low_states, high_states = states[low["sampleId"]], states[high["sampleId"]]
        direction = (high_states["x"] - low_states["x"]).detach()
        with torch.no_grad():
            exchanged = suffix_hidden(model, high_states["x"], low["prefixIds"][3:])
            if not torch.equal(exchanged, high_states["y"]):
                raise RuntimeError("Full donor-state exchange implementation control failed")
        _, jvp = torch.autograd.functional.jvp(
            lambda h: suffix_hidden(model, h, low["prefixIds"][3:]),
            low_states["x"].detach(), direction, create_graph=False)
        source_norm = float(torch.linalg.vector_norm(direction))
        state_delta = high_states["y"] - low_states["y"]
        logits_delta = model.output_weight @ state_delta
        head_jvp = model.output_weight @ jvp
        output.append(dict(lower=low["sampleId"], upper=high["sampleId"],
                           stateDistances={stage: float(torch.linalg.vector_norm(high_states[stage] - low_states[stage]))
                                           for stage in ("x", "sep", "y")},
                           actualHeadDelta=tensor_record(logits_delta), suffixJvp=tensor_record(jvp),
                           jvpNorm=float(torch.linalg.vector_norm(jvp)),
                           normalizedRetention=float(torch.linalg.vector_norm(jvp)) / source_norm if source_norm else None,
                           sourceContrast="NONZERO" if source_norm else "ZERO_SOURCE_CONTRAST",
                           donorMarginJvp=float(head_jvp[14 + upper] - head_jvp[14 + lower]),
                           fullStateExchange="BITWISE_IMPLEMENTATION_CONTROL_ONLY"))
    return output


def observe(model, data, check_time=lambda: None, publish=lambda value: None):
    if model.training or any(p.requires_grad or p.grad is not None for p in model.parameters()):
        raise ValueError("Observers require frozen eval parameters without gradient buffers")
    before, rng_before = state_records(model), tensor_record(torch.get_rng_state())
    output = dict(status="PARTIAL", qualityGateUse="FORBIDDEN", interpretation="DIAGNOSTIC_ONLY", delays={})
    try:
        for delay in ("1", "3"):
            check_time()
            cal, rows = data["calibration"][delay], data["probe"][delay]
            _, calibration_states, _ = evaluate(model, cal)
            native, states, native_logits = evaluate(model, rows)
            readouts = fit_readouts(cal, calibration_states)
            metrics = dict(status="PARTIAL", native=native, readout=score_readouts(readouts, rows, states),
                           calibrationIds=[r["sampleId"] for r in cal],
                           coefficients={s: {k: tensor_record(v) for k, v in heads.items()}
                                         for s, heads in readouts.items()},
                           contrasts=contrast_observations(model, rows, states))
            output["delays"][delay] = metrics
            publish(output)
            if model.kind == "learned_gate":
                with torch.no_grad():
                    traces = [trajectory(model, r) for r in cal]
                    means = [torch.stack([trace[p]["nativeGate"] for trace in traces]).mean(0)
                             for p in range(3, len(cal[0]["prefixIds"]))]
                metrics["calibrationGateMeans"] = [tensor_record(x) for x in means]
                metrics["interventions"] = {}
                for name, override in (("sham", None), ("mean_gate", means), ("drop_carry_term", "drop_carry_term")):
                    check_time()
                    behavior, intervened, logits = evaluate(model, rows, override)
                    if name == "sham":
                        if tasks.canonical(behavior) != tasks.canonical(native) or any(
                            not torch.equal(logits[k], native_logits[k]) or any(
                                not torch.equal(intervened[k][s], states[k][s]) for s in states[k]) for k in states):
                            raise RuntimeError("Sham observation changed native results")
                    metrics["interventions"][name] = dict(behavior=behavior,
                        readout=score_readouts(readouts, rows, intervened))
                    publish(output)
            metrics["status"] = "COMPLETED"
            publish(output)
        check_time()
        output["ood7"] = dict(behavior=evaluate(model, data["probe"]["7"])[0],
                              interpretation="LENGTH_OOD_ONLY_NOT_A_GATE", fittedReadouts="NOT_RUN", interventions="NOT_RUN")
    finally:
        if state_records(model) != before or tensor_record(torch.get_rng_state()) != rng_before:
            raise RuntimeError("Observer mutated model or CPU RNG")
    output["status"] = "COMPLETED"
    publish(output)
    return output


def ensure_time(context):
    if time.monotonic() >= context["deadline"]:
        raise TimeoutError("MEMORY_MECHANISM_WALL_LIMIT")


def begin_stage(context, stage, cell_id=None):
    context.update(stage=stage, cellId=cell_id, completedUpdates=0, stepInFlight=False)
    context.pop("model", None)
    context.pop("optimizer", None)


def one_update(model, optimizer, rows, context):
    """An atomic accounting boundary, also exercised by bounded mechanism checks."""
    ensure_time(context)
    if not model.training or any(not p.requires_grad for p in model.parameters()):
        raise ValueError("Training requires the unfrozen model without overrides")
    optimizer.zero_grad(set_to_none=True)
    loss = training_loss(model, rows)
    if not bool(torch.isfinite(loss)):
        raise RuntimeError("Nonfinite loss before update")
    loss.backward()
    if any(p.grad is None or not bool(torch.isfinite(p.grad).all()) for p in model.parameters()):
        raise RuntimeError("Missing/nonfinite gradient before update")
    context["stepInFlight"] = True
    optimizer.step()
    context["stepInFlight"] = False
    context["completedUpdates"] += 1
    finite = all(bool(torch.isfinite(p).all()) for p in model.parameters())
    entry = dict(cellId=context["cellId"], stage=context["stage"],
                 completedUpdates=context["completedUpdates"], preUpdateLoss=float(loss.detach()),
                 parametersFinite=finite, elapsedSeconds=time.monotonic() - context["start"])
    context["trace"].write(tasks.canonical(entry).decode() + "\n")
    context["trace"].flush()
    write_json(context["output"] / "progress.json", entry, replace=True)
    if not finite:
        raise RuntimeError("Nonfinite parameter after completed update")
    return entry["preUpdateLoss"]


def checkpoint(model, optimizer, cursor, manifest_digest, initial_digest, history):
    return dict(namespace=tasks.NAMESPACE, kind=model.kind, model=state_records(model),
                optimizer=optimizer.state_dict(), cursor=cursor, lossTrace=history,
                manifestDigest=manifest_digest, initialStateDigest=initial_digest,
                rng=tensor_record(torch.get_rng_state()))


def reload_checkpoint(path, manifest_digest):
    saved = json.loads(Path(path).read_bytes())
    if saved["namespace"] != tasks.NAMESPACE or saved["manifestDigest"] != manifest_digest:
        raise ValueError("Checkpoint binding differs")
    model = load_cell(saved["kind"], saved["model"], trainable=True)
    optimizer = optimizer_for(model)
    optimizer.load_state_dict(saved["optimizer"])
    torch.set_rng_state(restore_tensor(saved["rng"]))
    recreated = checkpoint(model, optimizer, saved["cursor"], manifest_digest,
                           saved["initialStateDigest"], saved["lossTrace"])
    if tasks.canonical(saved) != tasks.canonical(recreated):
        raise RuntimeError("Same-process disk reconstruction mismatch")
    return model, optimizer, saved


def parameter_changes(before, model):
    after = state_records(model)
    result = {}
    for name, record in before.items():
        delta = restore_tensor(after[name]) - restore_tensor(record)
        result[name] = dict(beforeDigest=tasks.digest(record), afterDigest=tasks.digest(after[name]),
                            changedElements=int(torch.count_nonzero(delta)), totalElements=delta.numel(),
                            l2Change=float(torch.linalg.vector_norm(delta)))
    return result


def freeze(model):
    model.eval()
    for p in model.parameters():
        p.requires_grad_(False)
        p.grad = None


def record_failure(result, context, error):
    result["status"] = "TIME_LIMIT" if isinstance(error, TimeoutError) else "MECHANISM_FAILED"
    result["failure"] = dict(stage=context["stage"], cellId=context["cellId"],
                             completedUpdates=context["completedUpdates"],
                             inFlightUpdateUnknown=context["stepInFlight"],
                             type=type(error).__name__, message=str(error))
    if context["cellId"] is not None:
        cell = result["cells"][context["cellId"]]
        cell.update(status="PARTIAL_OR_FAILED" if context["completedUpdates"] or context["stepInFlight"]
                    else "NOT_RUN", updates=context["completedUpdates"])
        if cell["observations"] == "RUNNING":
            cell["observations"] = "PARTIAL_OR_FAILED"
    attempted = context["stepInFlight"] or any(c["updates"] for c in result["cells"].values())
    result["warmup"]["status"] = "PARTIAL_OR_FAILED" if attempted else "NOT_RUN"


def run(manifest, output, parent_deadline):
    tasks.validate_manifest(manifest)
    now = time.monotonic()
    if not math.isfinite(parent_deadline) or parent_deadline > now + tasks.PLAN["wallSeconds"]:
        raise ValueError("A finite parent deadline within the registered wall budget is required")
    output = Path(output)
    output.mkdir(exist_ok=False)
    context = dict(start=now, deadline=parent_deadline - tasks.PLAN["flushReserveSeconds"], output=output)
    begin_stage(context, "initial-state")
    result = dict(namespace=tasks.NAMESPACE, status="RUNNING", manifestDigest=manifest["manifestDigest"],
                  warmup=dict(status="NOT_RUN"), formalQualityDecision="NO_GLOBAL_PROMOTION",
                  cells={f"{kind}/{support}": dict(status="NOT_RUN", updates=0, observations="NOT_RUN")
                         for kind, support in tasks.cell_order()},
                  originalTrainAdapter="NOT_CONNECTED", H1="NOT_RUN", H2="NOT_RUN",
                  realModelAcceptance="NOT_RUN", targetSparkAcceptance="NOT_RUN")
    data = manifest["data"]
    with (output / "updates.jsonl").open("x", encoding="ascii") as trace:
        context["trace"] = trace
        try:
            ensure_time(context)
            initial = MemoryCell(tasks.KINDS[0])
            initial_records = state_records(initial)
            initial_digest = tasks.digest(initial_records)
            if sum(p.numel() for p in initial.parameters()) != tasks.PLAN["registeredParameters"]:
                raise RuntimeError("Registered parameter count differs")
            write_json(output / "initial-state.json", dict(model=initial_records, initialStateDigest=initial_digest,
                       manifestDigest=manifest["manifestDigest"], rng=tensor_record(torch.get_rng_state()),
                       registeredParameters=1400, unusedEmbeddingScalars=40))
            for kind, support in tasks.cell_order():
                cell_id = f"{kind}/{support}"
                begin_stage(context, "training", cell_id)
                ensure_time(context)
                model = load_cell(kind, initial_records, trainable=True)
                if state_records(model) != initial_records:
                    raise RuntimeError("Cell does not start from shared initial bytes")
                optimizer = optimizer_for(model)
                context.update(model=model, optimizer=optimizer)
                cell = result["cells"][cell_id]
                cell.update(status="RUNNING", initialStateDigest=initial_digest)
                cell_output = output / kind / support
                cell_output.mkdir(parents=True)
                history = []
                for step in range(tasks.PLAN["steps"]):
                    history.append(one_update(model, optimizer, data["fit"][support]["batches"][step % 4], context))
                    cell["updates"] = context["completedUpdates"]
                    if (step + 1) % 64 == 0:
                        print(tasks.canonical(dict(cell=cell_id, updates=step + 1, loss=history[-1])).decode(), flush=True)
                path = cell_output / "C0.json"
                write_json(path, checkpoint(model, optimizer, 512, manifest["manifestDigest"], initial_digest, history))
                before_probes = evaluate(model, data["fit"][support]["rows"])
                model, optimizer, saved = reload_checkpoint(path, manifest["manifestDigest"])
                after_probes = evaluate(model, data["fit"][support]["rows"])
                if (tasks.canonical(before_probes[0]) != tasks.canonical(after_probes[0]) or
                        any(not torch.equal(v, after_probes[2][k]) for k, v in before_probes[2].items())):
                    raise RuntimeError("Disk reconstruction changed predictions/logits")
                cell.update(updates=512, responseExposures=8192, inputPositions=28672,
                            checkpointDigest=tasks.digest(saved),
                            parameterChanges=parameter_changes(initial_records, model),
                            diskReload="BITWISE_SAME_PROCESS_FRESH_MODEL")
                context.update(stage="evaluation", model=model, optimizer=optimizer)
                ensure_time(context)
                freeze(model)
                fit = after_probes[0]
                development = {d: evaluate(model, rows)[0] for d, rows in data["gate"].items()}
                evaluation = dict(fit=fit, development=development,
                                  oldSkillGate="ESTABLISHED" if tasks.old_skill_gate(fit, development)
                                  else "OLD_SKILL_NOT_ESTABLISHED")
                cell["oldSkillGate"] = evaluation["oldSkillGate"]
                write_json(cell_output / "evaluation.json", evaluation)
                context["stage"] = "observations"
                cell["observations"] = "RUNNING"
                optimizer_before = tasks.canonical(optimizer.state_dict())
                observe(model, data, lambda: ensure_time(context),
                        lambda value: write_json(cell_output / "observations.json", value, replace=True))
                if tasks.canonical(optimizer.state_dict()) != optimizer_before:
                    raise RuntimeError("Observers mutated optimizer")
                cell.update(status="COMPLETED", observations="RECORDED_NOT_A_QUALITY_GATE")
                write_json(output / "result-progress.json", result, replace=True)
            result["status"] = "COMPLETED"
            result["warmup"]["status"] = "ALL_SIX_C0_CELLS_EXECUTED"
        except Exception as error:
            record_failure(result, context, error)
            if "model" in context:
                write_json(output / "partial-state.json", dict(model=state_records(context["model"]),
                           optimizer=context["optimizer"].state_dict(), stage=context["stage"],
                           cellId=context["cellId"], completedUpdates=context["completedUpdates"],
                           inFlightUpdateUnknown=context["stepInFlight"], rng=tensor_record(torch.get_rng_state())))
        result["completedUpdates"] = sum(c["updates"] for c in result["cells"].values())
        result["elapsedSeconds"] = time.monotonic() - now
        result["runtime"] = dict(python=platform.python_version(), torch=torch.__version__, system=platform.system(),
                                 device="cpu", dtype="float64", threads=torch.get_num_threads(),
                                 interopThreads=torch.get_num_interop_threads(), wallSeconds=600,
                                 parentDeadlineMonotonic=parent_deadline, acceleratorAPIs="NOT_EXPLICITLY_CALLED")
        write_json(output / "result.json", result)
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--deadline-monotonic", type=float, required=True)
    args = parser.parse_args()
    configure_cpu()
    result = run(json.loads(Path(args.input).read_bytes()), args.output, args.deadline_monotonic)
    print(tasks.canonical(dict(status=result["status"], updates=result["completedUpdates"],
                               elapsedSeconds=result["elapsedSeconds"])).decode())
