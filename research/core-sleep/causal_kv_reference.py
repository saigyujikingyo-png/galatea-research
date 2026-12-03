"""Frozen C0/conditional-C1 causal KV experiment; formal execution belongs to Root."""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import platform
import time

import torch

from causal_kv_core import CausalKV, DRAW_ORDER, MODEL
import memory_mechanism_reference as common
import memory_prefix_tasks as prior

NAMESPACE = "CAUSAL_KV_CORE_V1"
SUPPORTS = tuple(prior.original.SUPPORTS)
ARMS = ("NEW_ONLY", "NEW_PLUS_REPLAY")
NEW_SOURCES = ("causal_kv_core.py", "causal_kv_reference.py", "CAUSAL-KV-PROTOCOL.md", "test_causal_kv_reference.py")
PLAN = dict(seed=1337, dtype="float64", threads=1, learningRate=.1, momentum=0, weightDecay=0,
            c0Steps=512, c1Steps=256, batch=8, wallSeconds=600, flushReserveSeconds=5,
            maxUpdates=2048, maxResponseForward=49152, newTaskToken=23)
canonical, digest = prior.canonical, prior.digest


def new_task_row(row):
    changed = {**row, "sampleId": "N_LAST/" + row["sampleId"], "prefixIds": list(row["prefixIds"]),
               "completionIds": [14 + row["y"], 5]}
    changed["prefixIds"][1] = 23
    return changed


def new_task_data(data):
    fit = {}
    for support, value in data["fit"].items():
        batches = [[new_task_row(r) for r in batch] for batch in value["batches"]]
        fit[support] = dict(batches=batches, rows=sum(batches, []))
    return {"fit": fit, **{role: {d: [new_task_row(r) for r in rows] for d, rows in data[role].items()}
                             for role in ("gate", "calibration", "probe")}}


def make_manifest():
    previous = prior.make_manifest()
    root = Path(__file__).resolve().parent
    sources = {**previous["sources"], **{name: hashlib.sha256((root / name).read_bytes()).hexdigest()
                                        for name in NEW_SOURCES}}
    data, new_data = previous["data"], new_task_data(previous["data"])
    value = dict(namespace=NAMESPACE, version=1, syntheticOnly=True, plan=PLAN, model=MODEL,
                 drawOrder=DRAW_ORDER, baseline=prior.BASELINE, sources=sources,
                 data=data, dataDigest=previous["dataDigest"], newData=new_data, newDataDigest=digest(new_data),
                 scheduleDigests=previous["scheduleDigests"], c0Order=SUPPORTS,
                 c1Order=[(support, arm) for support in SUPPORTS for arm in ARMS])
    return {**value, "manifestDigest": digest(value)}


def validate_manifest(value):
    if canonical(value) != canonical(make_manifest()):
        raise ValueError("Frozen causal-KV sources, baseline, data or plan differ")


def load_model(records, trainable=True):
    model = CausalKV(common.restore_tensor(records["embedding"]))
    model.load_state_dict({name: common.restore_tensor(value) for name, value in records.items()}, strict=True)
    model.train(trainable)
    for parameter in model.parameters():
        parameter.requires_grad_(trainable)
        parameter.grad = None
    return model


def optimizer_for(model):
    return torch.optim.SGD(model.parameters(), lr=PLAN["learningRate"], momentum=0, weight_decay=0, foreach=False)


def response_sums(model, rows):
    """One rectangular forward: all registered rows in a batch have the same d."""
    if not rows or len({len(r["prefixIds"]) for r in rows}) != 1:
        raise ValueError("Response batches must be nonempty with a common prefix length")
    ids = [r["prefixIds"] + r["completionIds"][:-1] for r in rows]
    logits = model(ids)
    start = len(rows[0]["prefixIds"]) - 1
    targets = torch.tensor([r["completionIds"] for r in rows], dtype=torch.long, device="cpu")
    return -torch.log_softmax(logits[:, start:start + 2, :], dim=-1).gather(2, targets[:, :, None]).sum((1, 2))


def c0_loss(model, rows):
    return response_sums(model, rows).sum() / (2 * len(rows))


def c1_loss(model, new_rows, old_rows, arm):
    if arm not in ARMS or len(new_rows) != len(old_rows) or not new_rows:
        raise ValueError("C1 requires the two matched batches and a registered arm")
    for new, old in zip(new_rows, old_rows):
        if new != new_task_row(old):
            raise ValueError("C1 O/N_LAST rows are not the same family/orientation/delay")
    losses = response_sums(model, new_rows + old_rows)
    count, beta = len(new_rows), int(arm == "NEW_PLUS_REPLAY")
    return (losses[:count].sum() + beta * losses[count:].sum()) / (4 * count)


def complete_update(model, loss_value, context):
    """Called only after step returns; callable without SGD for fault accounting checks."""
    context["stepInFlight"] = False
    context["completedUpdates"] += 1
    finite = all(bool(torch.isfinite(p).all()) for p in model.parameters())
    entry = dict(cellId=context["cellId"], stage=context["stage"], completedUpdates=context["completedUpdates"],
                 preUpdateLoss=loss_value, parametersFinite=finite, elapsedSeconds=time.monotonic() - context["start"])
    context["trace"].write(canonical(entry).decode() + "\n")
    context["trace"].flush()
    common.write_json(context["output"] / "progress.json", entry, replace=True)
    if not finite:
        raise RuntimeError("Nonfinite parameters after completed update")
    return loss_value


def one_update(model, optimizer, old_rows, stage, context, new_rows=None):
    common.ensure_time(context)
    if not model.training or any(not p.requires_grad for p in model.parameters()):
        raise ValueError("Updates require the unfrozen new causal-KV model")
    optimizer.zero_grad(set_to_none=True)
    loss = c0_loss(model, old_rows) if stage == "C0" else c1_loss(model, new_rows, old_rows, stage)
    if not bool(torch.isfinite(loss)):
        raise RuntimeError("Nonfinite loss before update")
    loss.backward()
    if any(p.grad is None or not bool(torch.isfinite(p.grad).all()) for p in model.parameters()):
        raise RuntimeError("Missing/nonfinite gradient before update")
    context["stepInFlight"] = True
    optimizer.step()
    return complete_update(model, float(loss.detach()), context)


def evaluate(model, rows, task="O", mode="native"):
    predictions, logits = {}, {}
    max_cache = 0
    with torch.no_grad():
        for row in rows:
            cache = model.new_cache(mode=mode)
            for token in row["prefixIds"]:
                first = model.step([token], cache)[0]
            answer = int(first.argmax())
            second = model.step([answer], cache)[0]
            predictions[row["sampleId"]] = [answer, int(second.argmax())]
            logits[row["sampleId"]] = torch.stack((first, second))
            max_cache = max(max_cache, cache.scalars)
    scored = prior.original.score(rows, predictions)
    if task == "N_LAST":
        scored.pop("shortcutAgreement")
        for row in scored["rows"]:
            row.pop("shortcutAgreement")
        scored["shortcutInterpretation"] = "NOT_APPLICABLE_N_LAST"
    return scored, logits, max_cache


def evaluate_task(model, data, support, task="O"):
    fit = evaluate(model, data["fit"][support]["rows"], task)[0]
    development = {d: evaluate(model, rows, task)[0] for d, rows in data["gate"].items()}
    result = dict(task=task, fit=fit, development=development)
    if task == "O":
        result["oldSkillGate"] = "ESTABLISHED" if prior.original.old_skill_gate(fit, development) else "OLD_SKILL_NOT_ESTABLISHED"
    return result


def paired_eval(reference, candidate):
    if reference is None or candidate is None:
        return dict(status="UNAVAILABLE")
    return dict(status="RECORDED", fit=prior.paired_scores(reference["fit"], candidate["fit"]),
                development={d: prior.paired_scores(reference["development"][d], candidate["development"][d]) for d in ("1", "3")})


def new_quality(baseline, after):
    details = {d: dict(baselineAnswer=baseline["development"][d]["answerCorrect"],
                      answer=after["development"][d]["answerCorrect"], sequence=after["development"][d]["sequenceCorrect"])
               for d in ("1", "3")}
    if any(row["baselineAnswer"] > 6 for row in details.values()):
        status = "CEILING_LIMITED"
    elif all(row["answer"] >= 7 and row["sequence"] >= 7 and row["answer"] - row["baselineAnswer"] >= 2 for row in details.values()):
        status = "ESTABLISHED"
    else:
        status = "NEW_SKILL_NOT_ESTABLISHED"
    return dict(status=status, delays=details)


def continuation_outcome(parent_old, baseline_new, old, new):
    quality = new_quality(baseline_new, new)
    forgetting = paired_eval(parent_old, old)
    lost = {field: [key for d in ("1", "3") for key in forgetting["development"][d]["metrics"][field]["lost"]]
            for field in ("answerCorrect", "sequenceCorrect")}
    return dict(newQuality=quality, oldSkillGate=old["oldSkillGate"], forgetting=forgetting,
                oldGateLostIds=lost, oldGateSequenceLoss=len(lost["sequenceCorrect"]),
                newChange=paired_eval(baseline_new, new),
                simultaneouslyUsable=quality["status"] == "ESTABLISHED" and old["oldSkillGate"] == "ESTABLISHED")


def replay_comparison(no_replay, replay):
    if no_replay is None or replay is None:
        return dict(status="UNAVAILABLE")
    qualities = [value["newQuality"]["status"] for value in (no_replay, replay)]
    if "CEILING_LIMITED" in qualities:
        status = "CEILING_LIMITED"
    elif qualities != ["ESTABLISHED", "ESTABLISHED"]:
        status = "NEW_SKILL_NOT_ESTABLISHED"
    else:
        differences = [replay["newQuality"]["delays"][d][field] - no_replay["newQuality"]["delays"][d][field]
                       for d in ("1", "3") for field in ("answer", "sequence")]
        old_gain = no_replay["oldGateSequenceLoss"] - replay["oldGateSequenceLoss"]
        if old_gain >= 1 and min(differences) >= 0:
            status = "LOCAL_REPLAY_BENEFIT"
        elif (old_gain > 0 and min(differences) < 0) or (old_gain < 0 and max(differences) > 0) or (min(differences) < 0 < max(differences)):
            status = "TRADEOFF"
        else:
            status = "NO_OBSERVED_GAIN"
    return dict(status=status, metric="PARENT_CORRECT_GATE_SEQUENCE_IDS", noReplayLoss=no_replay["oldGateSequenceLoss"],
                replayLoss=replay["oldGateSequenceLoss"], newQuality=dict(noReplay=no_replay["newQuality"], replay=replay["newQuality"]))


def observe(model, optimizer, data, support, path, context, new_data=None):
    if model.training or any(p.requires_grad or p.grad is not None for p in model.parameters()):
        raise ValueError("Observations require frozen eval parameters")
    before, rng, opt = common.state_records(model), common.tensor_record(torch.get_rng_state()), canonical(optimizer.state_dict())
    output = dict(status="PARTIAL", interpretation="DIAGNOSTIC_ONLY", tasks={}, cacheCost="STRUCTURAL_COUNT", processPeakBytes="NOT_MEASURED")
    try:
        for task, dataset in (("O", data),) + ((("N_LAST", new_data),) if new_data is not None else ()):
            collections = {"fit": dataset["fit"][support]["rows"], **{"gate" + d: r for d, r in dataset["gate"].items()},
                           **{"probe" + d: dataset["probe"][d] for d in ("1", "3")}}
            output["tasks"][task] = {}
            native_logits = {}
            for mode in ("native", "sham", "self_only"):
                output["tasks"][task][mode] = {}
                for name, rows in collections.items():
                    common.ensure_time(context)
                    scores, logits, cache_scalars = evaluate(model, rows, task, mode)
                    if mode == "native":
                        native_logits[name] = logits
                    elif mode == "sham":
                        if (canonical(scores) != canonical(output["tasks"][task]["native"][name]["behavior"])
                                or any(not torch.equal(value, native_logits[name][key]) for key, value in logits.items())):
                            raise RuntimeError("Sham differs from native")
                    output["tasks"][task][mode][name] = dict(behavior=scores,
                        logits={key: common.tensor_record(value) for key, value in logits.items()},
                        maxLogicalCacheScalars=cache_scalars, maxLogicalCacheBytes=cache_scalars * 8,
                        distribution="SELF_POSITION_ONLY_CHANGED_DISTRIBUTION" if mode == "self_only" else "NATIVE")
                    common.write_json(path, output, replace=True)
        common.ensure_time(context)
        output["ood7"] = dict(behavior=evaluate(model, data["probe"]["7"])[0], interpretation="NATIVE_LENGTH_OOD_ONLY_NOT_A_GATE")
    finally:
        if (common.state_records(model) != before or common.tensor_record(torch.get_rng_state()) != rng
                or canonical(optimizer.state_dict()) != opt):
            raise RuntimeError("Observation changed parameters, optimizer or RNG")
    output["status"] = "COMPLETED"
    common.write_json(path, output, replace=True)
    return output


def checkpoint(model, optimizer, binding, cursor, history):
    return dict(namespace=NAMESPACE, binding=binding, model=common.state_records(model),
                optimizer=optimizer.state_dict(), rng=common.tensor_record(torch.get_rng_state()), cursor=cursor, lossTrace=history)


def reload_checkpoint(path, binding, expected_cursor=None):
    saved = json.loads(Path(path).read_bytes())
    if (saved["namespace"] != NAMESPACE or canonical(saved["binding"]) != canonical(binding)
            or saved["cursor"] != len(saved["lossTrace"])
            or not 0 <= saved["cursor"] <= (512 if binding["arm"] == "C0" else 256)
            or (expected_cursor is not None and saved["cursor"] != expected_cursor)):
        raise ValueError("Checkpoint parent/source/arm/support binding differs")
    model = load_model(saved["model"])
    optimizer = optimizer_for(model)
    optimizer.load_state_dict(saved["optimizer"])
    torch.set_rng_state(common.restore_tensor(saved["rng"]))
    if canonical(checkpoint(model, optimizer, binding, saved["cursor"], saved["lossTrace"])) != canonical(saved):
        raise RuntimeError("New-model disk reconstruction differs")
    return model, optimizer, saved


def exposures(stage, updates):
    if stage not in ("C0",) + ARMS or not 0 <= updates <= (512 if stage == "C0" else 256):
        raise ValueError("Invalid completed-update accounting")
    row_factor = 1 if stage == "C0" else 2
    cycle, remainder = divmod(updates, 4)
    inputs = row_factor * (cycle * 224 + sum((48, 48, 64, 64)[:remainder]))
    return dict(accounting="COMPLETED_UPDATES_ONLY", responseForwardPositions=16 * row_factor * updates,
                activeNewPositions=0 if stage == "C0" else 16 * updates,
                activeOldPositions=16 * updates if stage in ("C0", "NEW_PLUS_REPLAY") else 0,
                inputPositions=inputs)


def train_checkpoint(parent_records, binding, data, new_data, cell_id, context, result):
    common.begin_stage(context, "training", cell_id)
    context["binding"] = binding
    common.ensure_time(context)
    model = load_model(parent_records)
    optimizer = optimizer_for(model)
    context.update(model=model, optimizer=optimizer)
    if common.state_records(model) != parent_records:
        raise RuntimeError("New cell differs from its frozen parent records")
    cell = result["cells"][cell_id]
    cell.update(status="RUNNING", binding=binding, startedElapsedSeconds=time.monotonic() - context["start"])
    directory = context["output"] / cell_id
    directory.mkdir(parents=True)
    support, stage = binding["support"], binding["arm"]
    history = []
    for step in range(PLAN["c0Steps"] if stage == "C0" else PLAN["c1Steps"]):
        old_rows = data["fit"][support]["batches"][step % 4]
        new_rows = None if stage == "C0" else new_data["fit"][support]["batches"][step % 4]
        history.append(one_update(model, optimizer, old_rows, stage, context, new_rows))
        cell["updates"] = context["completedUpdates"]
        if (step + 1) % 64 == 0:
            print(canonical(dict(cell=cell_id, updates=step + 1, loss=history[-1])).decode(), flush=True)
    context["stage"] = "checkpoint-reload"
    common.ensure_time(context)
    path = directory / "checkpoint.json"
    common.write_json(path, checkpoint(model, optimizer, binding, len(history), history))
    common.freeze(model)
    before = evaluate(model, data["fit"][support]["rows"])
    model, optimizer, saved = reload_checkpoint(path, binding, len(history))
    context.update(model=model, optimizer=optimizer)
    common.freeze(model)
    after = evaluate(model, data["fit"][support]["rows"])
    if canonical(before[0]) != canonical(after[0]) or any(not torch.equal(value, after[1][key]) for key, value in before[1].items()):
        raise RuntimeError("Fresh new-model disk reload changed native logits/predictions")
    cell.update(checkpointDigest=digest(saved), diskReload="BITWISE_SAME_PROCESS_FRESH_NEW_MODEL",
                parameterChanges=common.parameter_changes(parent_records, model))
    return model, optimizer, saved, directory


def binding_for(manifest, initial_digest, parent_records, parent_checkpoint_digest, arm, support):
    return dict(namespace=NAMESPACE, manifestDigest=manifest["manifestDigest"], sourceDigest=digest(manifest["sources"]),
                initialStateDigest=initial_digest, parentStateDigest=digest(parent_records),
                parentCheckpointDigest=parent_checkpoint_digest, arm=arm, support=support)


def replay_summaries(result, outcomes):
    output = {}
    for support in SUPPORTS:
        statuses = {arm: result["cells"][f"C1/{support}/{arm}"]["status"] for arm in ARMS}
        complete = all(value == "COMPLETED" for value in statuses.values())
        output[support] = {**(replay_comparison(outcomes.get((support, ARMS[0])), outcomes.get((support, ARMS[1])))
                             if complete else dict(status="UNAVAILABLE", reason="INCOMPLETE_OR_INELIGIBLE_BRANCH")),
                           "cellStatuses": statuses}
    return output


def run(manifest, output, parent_deadline, baseline_root):
    validate_manifest(manifest)
    now = time.monotonic()
    if not math.isfinite(parent_deadline) or parent_deadline > now + PLAN["wallSeconds"]:
        raise ValueError("A finite parent deadline inside the registered budget is required")
    output = Path(output)
    output.mkdir(exist_ok=False)
    context = dict(output=output, start=now, deadline=parent_deadline - PLAN["flushReserveSeconds"])
    common.begin_stage(context, "baseline-validation")
    cells = {"C0/" + support: dict(status="NOT_RUN", updates=0, observations="NOT_RUN") for support in SUPPORTS}
    cells.update({f"C1/{support}/{arm}": dict(status="NOT_RUN", updates=0, observations="NOT_RUN", eligibility="AWAITING_PARENT_C0")
                  for support in SUPPORTS for arm in ARMS})
    result = dict(namespace=NAMESPACE, status="RUNNING", manifestDigest=manifest["manifestDigest"],
                  warmup=dict(status="NOT_RUN"), cells=cells, baseline=dict(status="NOT_RUN"), baselineComparisons={},
                  H1="NOT_RUN", H2="NOT_RUN", N2="NOT_RUN", originalTrainAdapter="NOT_CONNECTED",
                  storeAcceptance="NOT_CONNECTED", memformAcceptance="NOT_CONNECTED", realModelAcceptance="NOT_RUN",
                  cacheCosts=dict(interpretation="STRUCTURAL_COUNT", scalarsPerPosition=32, bytesPerPosition=256,
                                  maxPositions=16, fixedPositionScalars=128, parameterScalars=1386,
                                  processPeakBytes="NOT_MEASURED", torchNativePeakBytes="NOT_MEASURED"))
    data, new_data = manifest["data"], manifest["newData"]
    parents, outcomes = {}, {}
    with (output / "updates.jsonl").open("x", encoding="ascii") as trace:
        context["trace"] = trace
        try:
            common.ensure_time(context)
            if not baseline_root:
                raise ValueError("An explicit frozen baseline root is required")
            baseline = prior.load_baseline(baseline_root)
            result["baseline"] = {key: value for key, value in baseline.items() if key != "initial"}
            embedding = common.restore_tensor(baseline["initial"]["model"]["embedding"])
            initial_model = CausalKV(embedding)
            initial = common.state_records(initial_model)
            if sum(parameter.numel() for parameter in initial_model.parameters()) != MODEL["parameters"]:
                raise RuntimeError("Registered new-kernel parameter count differs")
            initial_digest = digest(initial)
            initial_file = dict(namespace=NAMESPACE, manifestDigest=manifest["manifestDigest"], sourceDigest=digest(manifest["sources"]),
                model=initial, initialStateDigest=initial_digest, rng=common.tensor_record(torch.get_rng_state()),
                embeddingSourceFileSha256=prior.BASELINE["files"]["matrix/initial-state.json"], drawOrder=DRAW_ORDER)
            common.write_json(output / "initial-state.json", initial_file)
            result["initialStateDigest"] = initial_digest
            common.write_json(output / "result-progress.json", result, replace=True)
            for support in SUPPORTS:
                cell_id = "C0/" + support
                binding = binding_for(manifest, initial_digest, initial, digest(initial_file), "C0", support)
                model, optimizer, saved, directory = train_checkpoint(initial, binding, data, new_data, cell_id, context, result)
                context["stage"] = "C0-evaluation"
                common.ensure_time(context)
                evaluation = evaluate_task(model, data, support)
                common.write_json(directory / "evaluation.json", evaluation)
                cell = cells[cell_id]
                cell["oldSkillGate"] = evaluation["oldSkillGate"]
                result["baselineComparisons"][support] = paired_eval(baseline["cells"][support]["evaluation"], evaluation)
                if evaluation["oldSkillGate"] == "ESTABLISHED":
                    context["stage"] = "N_LAST-baseline"
                    common.ensure_time(context)
                    before = common.state_records(model), canonical(optimizer.state_dict()), common.tensor_record(torch.get_rng_state())
                    new_baseline = evaluate_task(model, new_data, support, "N_LAST")
                    if before != (common.state_records(model), canonical(optimizer.state_dict()), common.tensor_record(torch.get_rng_state())):
                        raise RuntimeError("New-task baseline observation changed state")
                    common.write_json(directory / "N_LAST-baseline.json", new_baseline)
                    parents[support] = dict(records=saved["model"], checkpointDigest=digest(saved), old=evaluation, newBaseline=new_baseline)
                for arm in ARMS:
                    cells[f"C1/{support}/{arm}"]["eligibility"] = "ELIGIBLE_NOT_RUN" if support in parents else "PARENT_C0_NOT_ESTABLISHED"
                context["stage"], cell["observations"] = "observations", "RUNNING"
                observe(model, optimizer, data, support, directory / "observations.json", context)
                cell.update(status="COMPLETED", observations="RECORDED_NOT_A_QUALITY_GATE",
                            elapsedSeconds=time.monotonic() - now - cell["startedElapsedSeconds"])
                common.write_json(output / "result-progress.json", result, replace=True)
            for support in SUPPORTS:
                if support not in parents:
                    continue
                parent = parents[support]
                for arm in ARMS:
                    cell_id = f"C1/{support}/{arm}"
                    binding = binding_for(manifest, initial_digest, parent["records"], parent["checkpointDigest"], arm, support)
                    model, optimizer, saved, directory = train_checkpoint(parent["records"], binding, data, new_data, cell_id, context, result)
                    context["stage"] = "C1-evaluation"
                    common.ensure_time(context)
                    old, new = evaluate_task(model, data, support), evaluate_task(model, new_data, support, "N_LAST")
                    outcome = continuation_outcome(parent["old"], parent["newBaseline"], old, new)
                    common.write_json(directory / "evaluation.json", dict(O=old, N_LAST=new, outcome=outcome))
                    outcomes[support, arm] = outcome
                    cell = cells[cell_id]
                    cell.update(oldSkillGate=old["oldSkillGate"], newSkillGate=outcome["newQuality"]["status"],
                                simultaneouslyUsable=outcome["simultaneouslyUsable"])
                    context["stage"], cell["observations"] = "observations", "RUNNING"
                    observe(model, optimizer, data, support, directory / "observations.json", context, new_data)
                    cell.update(status="COMPLETED", observations="RECORDED_NOT_A_QUALITY_GATE",
                            elapsedSeconds=time.monotonic() - now - cell["startedElapsedSeconds"])
                    result["replayComparisons"] = replay_summaries(result, outcomes)
                    common.write_json(output / "result-progress.json", result, replace=True)
            result["status"] = "COMPLETED"
            result["warmup"]["status"] = "REGISTERED_ELIGIBLE_CELLS_EXECUTED"
        except Exception as error:
            common.record_failure(result, context, error)
            if "model" in context:
                common.write_json(output / "partial-state.json", dict(namespace=NAMESPACE, binding=context.get("binding"),
                    model=common.state_records(context["model"]), optimizer=context["optimizer"].state_dict(),
                    completedUpdates=context["completedUpdates"], inFlightUpdateUnknown=context["stepInFlight"],
                    stage=context["stage"], cellId=context["cellId"], rng=common.tensor_record(torch.get_rng_state())))
        for cell_id, cell in cells.items():
            stage = "C0" if cell_id.startswith("C0/") else cell_id.split("/")[-1]
            cell["exposures"] = exposures(stage, cell["updates"])
            if "startedElapsedSeconds" in cell and "elapsedSeconds" not in cell:
                cell["elapsedSeconds"] = time.monotonic() - now - cell["startedElapsedSeconds"]
        result["completedUpdates"] = sum(cell["updates"] for cell in cells.values())
        result["responseForwardPositions"] = sum(cell["exposures"]["responseForwardPositions"] for cell in cells.values())
        result["replayComparisons"] = replay_summaries(result, outcomes)
        result["elapsedSeconds"] = time.monotonic() - now
        result["runtime"] = dict(python=platform.python_version(), torch=torch.__version__, system=platform.system(),
            device="cpu", dtype="float64", threads=torch.get_num_threads(), interopThreads=torch.get_num_interop_threads(),
            wallSeconds=600, parentDeadlineMonotonic=parent_deadline, acceleratorAPIs="NOT_EXPLICITLY_CALLED")
        common.write_json(output / "result.json", result)
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prepare", action="store_true")
    parser.add_argument("--input")
    parser.add_argument("--output", required=True)
    parser.add_argument("--deadline-monotonic", type=float)
    parser.add_argument("--baseline-root", default=os.environ.get("CAUSAL_KV_BASELINE_ROOT"))
    args = parser.parse_args()
    if args.prepare:
        manifest = make_manifest()
        common.write_json(args.output, manifest)
        print(canonical(dict(status="FROZEN", manifestDigest=manifest["manifestDigest"])).decode())
    else:
        if args.input is None or args.deadline_monotonic is None:
            parser.error("--input and --deadline-monotonic are required for the separately authorized formal run")
        common.configure_cpu()
        result = run(json.loads(Path(args.input).read_bytes()), args.output, args.deadline_monotonic, args.baseline_root)
        print(canonical(dict(status=result["status"], updates=result["completedUpdates"], elapsedSeconds=result["elapsedSeconds"])).decode())
