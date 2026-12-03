"""Four new loss-supervision cells; frozen L0 is consumed as JSON evidence only."""
from __future__ import annotations

import argparse
import json
import math
import os
from pathlib import Path
import platform
import time

import torch

import memory_mechanism_reference as base
import memory_prefix_tasks as tasks


def loss_parts(logits, item, arm):
    if arm not in tasks.ARMS:
        raise ValueError("L0 is reused evidence, never a new training arm")
    delay = item["delay"]
    start = len(item["prefixIds"]) - 1
    if (delay not in tasks.PLAN["delays"] or start != delay + 3
            or logits.shape != (start + 2, tasks.PLAN["vocabulary"])
            or item["completionIds"] != [14 + item["x"], 5]):
        raise ValueError("Loss requires the frozen prefix and two-response alignment")
    negative_log_probs = -torch.log_softmax(logits, dim=-1)
    target = item["completionIds"][0]
    answer, end = negative_log_probs[start, target], negative_log_probs[start + 1, 5]
    response = (answer + end) / 2
    auxiliary = tasks.PLAN["auxiliaryWeight"] * (
        answer if arm == "FINAL_WEIGHT" else negative_log_probs[2:3 + delay, target].mean())
    return dict(response=response, auxiliary=auxiliary, total=response + auxiliary)


def training_loss(model, rows, arm):
    if arm not in tasks.ARMS or not rows:
        raise ValueError("Only a nonempty new-arm batch can be optimized")
    terms = []
    for item in rows:
        logits = model(item["prefixIds"] + item["completionIds"][:-1])
        terms.append(loss_parts(logits, item, arm)["total"])
    return sum(terms) / len(rows)


def one_update(model, optimizer, rows, arm, context):
    base.ensure_time(context)
    if model.kind != "learned_gate" or not model.training or any(not p.requires_grad for p in model.parameters()):
        raise ValueError("Training requires the unfrozen original learned_gate cell")
    optimizer.zero_grad(set_to_none=True)
    loss = training_loss(model, rows, arm)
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
    entry = dict(cellId=context["cellId"], stage=context["stage"], arm=arm,
                 completedUpdates=context["completedUpdates"], preUpdateLoss=float(loss.detach()),
                 parametersFinite=finite, elapsedSeconds=time.monotonic() - context["start"],
                 batchResponseExposures=sum(len(r["completionIds"]) for r in rows),
                 batchInputPositions=sum(len(r["prefixIds"]) + 1 for r in rows),
                 batchAdditionalLossTerms=sum(1 if arm == "FINAL_WEIGHT" else r["delay"] + 1 for r in rows))
    context["trace"].write(tasks.canonical(entry).decode() + "\n")
    context["trace"].flush()
    base.write_json(context["output"] / "progress.json", entry, replace=True)
    if not finite:
        raise RuntimeError("Nonfinite parameter after completed update")
    return entry["preUpdateLoss"]


def checkpoint(model, optimizer, cursor, manifest_digest, history, arm, support):
    if arm not in tasks.ARMS or support not in tasks.original.SUPPORTS or model.kind != "learned_gate":
        raise ValueError("Invalid new checkpoint identity")
    return dict(namespace=tasks.NAMESPACE, arm=arm, support=support,
                payload=base.checkpoint(model, optimizer, cursor, manifest_digest,
                                        tasks.BASELINE["initialStateDigest"], history))


def reload_checkpoint(path, manifest_digest, arm, support):
    saved = json.loads(Path(path).read_bytes())
    payload = saved["payload"]
    if (saved["namespace"] != tasks.NAMESPACE or saved["arm"] != arm or saved["support"] != support
            or payload["namespace"] != tasks.original.NAMESPACE or payload["kind"] != "learned_gate"
            or payload["manifestDigest"] != manifest_digest
            or payload["initialStateDigest"] != tasks.BASELINE["initialStateDigest"]
            or not 0 <= payload["cursor"] <= tasks.PLAN["steps"]
            or len(payload["lossTrace"]) != payload["cursor"]):
        raise ValueError("New checkpoint registration/arm/source binding differs")
    model = base.load_cell("learned_gate", payload["model"], trainable=True)
    optimizer = base.optimizer_for(model)
    optimizer.load_state_dict(payload["optimizer"])
    torch.set_rng_state(base.restore_tensor(payload["rng"]))
    recreated = checkpoint(model, optimizer, payload["cursor"], manifest_digest,
                           payload["lossTrace"], arm, support)
    if tasks.canonical(saved) != tasks.canonical(recreated):
        raise RuntimeError("New checkpoint same-process reconstruction differs")
    return model, optimizer, saved


def observe_cell(model, optimizer, data, path, context, cell, observer=None):
    """Reuse the unchanged observer, including atomic partial publication."""
    context["stage"] = "observations"
    cell["observations"] = "RUNNING"
    optimizer_before = tasks.canonical(optimizer.state_dict())
    try:
        observed = (base.observe if observer is None else observer)(
            model, data, lambda: base.ensure_time(context),
            lambda value: base.write_json(path, {**value, "status": "PARTIAL"}, replace=True))
        if observed["status"] != "COMPLETED":
            raise RuntimeError("Observer did not complete")
    finally:
        if tasks.canonical(optimizer.state_dict()) != optimizer_before:
            raise RuntimeError("Observers mutated optimizer")
    base.write_json(path, observed, replace=True)
    cell["observations"] = "RECORDED_NOT_A_QUALITY_GATE"


def comparisons(result, evaluations):
    prior_cells = result["baseline"].get("cells", {})
    output = {}
    for support in tasks.original.SUPPORTS:
        prior = prior_cells.get(support, {}).get("evaluation")
        final = evaluations.get("FINAL_WEIGHT/" + support)
        prefix = evaluations.get("PREFIX_CONTENT/" + support)
        output[support] = dict(
            primaryPrefixVsFinal=tasks.paired_comparison(final, prefix),
            finalVsL0=tasks.paired_comparison(prior, final),
            prefixVsL0=tasks.paired_comparison(prior, prefix),
            newCellStatuses={arm: result["cells"][arm + "/" + support]["status"] for arm in tasks.ARMS})
    return output


def run(manifest, output, parent_deadline, baseline_root):
    tasks.validate_manifest(manifest)
    now = time.monotonic()
    if not math.isfinite(parent_deadline) or parent_deadline > now + tasks.PLAN["wallSeconds"]:
        raise ValueError("A finite parent deadline within the frozen budget is required")
    output = Path(output)
    output.mkdir(exist_ok=False)
    context = dict(start=now, deadline=parent_deadline - tasks.PLAN["flushReserveSeconds"], output=output)
    base.begin_stage(context, "baseline-validation")
    result = dict(namespace=tasks.NAMESPACE, status="RUNNING", manifestDigest=manifest["manifestDigest"],
                  warmup=dict(status="NOT_RUN"), formalQualityDecision="NO_GLOBAL_PROMOTION",
                  baseline=dict(status="NOT_RUN", zeroNewUpdates=0, zeroNewInference=0),
                  cells={f"{arm}/{support}": dict(status="NOT_RUN", updates=0, observations="NOT_RUN")
                         for arm, support in tasks.cell_order()},
                  originalTrainAdapter="NOT_CONNECTED", H1="NOT_RUN", H2="NOT_RUN",
                  realModelAcceptance="NOT_RUN", targetSparkAcceptance="NOT_RUN")
    evaluations = {}
    data = manifest["data"]
    with (output / "updates.jsonl").open("x", encoding="ascii") as trace:
        context["trace"] = trace
        try:
            base.ensure_time(context)
            if not baseline_root:
                raise ValueError("An explicit baseline root is required")
            baseline = tasks.load_baseline(baseline_root)
            initial_records = baseline["initial"]["model"]
            result["baseline"] = {k: v for k, v in baseline.items() if k != "initial"}
            base.write_json(output / "initial-state.json", dict(namespace=tasks.NAMESPACE, model=initial_records,
                initialStateDigest=tasks.BASELINE["initialStateDigest"], manifestDigest=manifest["manifestDigest"],
                sourceInitialFileSha256=tasks.BASELINE["files"]["matrix/initial-state.json"],
                rng=base.tensor_record(torch.get_rng_state()), registeredParameters=1400, unusedEmbeddingScalars=40))
            base.write_json(output / "result-progress.json", result, replace=True)
            for arm, support in tasks.cell_order():
                cell_id = f"{arm}/{support}"
                base.begin_stage(context, "training", cell_id)
                base.ensure_time(context)
                model = base.load_cell("learned_gate", initial_records, trainable=True)
                if (base.state_records(model) != initial_records
                        or sum(p.numel() for p in model.parameters()) != tasks.PLAN["registeredParameters"]):
                    raise RuntimeError("New cell does not match the frozen initial model")
                optimizer = base.optimizer_for(model)
                context.update(model=model, optimizer=optimizer)
                cell = result["cells"][cell_id]
                cell.update(status="RUNNING", initialStateDigest=tasks.BASELINE["initialStateDigest"])
                cell_output = output / arm / support
                cell_output.mkdir(parents=True)
                history = []
                for step in range(tasks.PLAN["steps"]):
                    rows = data["fit"][support]["batches"][step % 4]
                    history.append(one_update(model, optimizer, rows, arm, context))
                    cell["updates"] = context["completedUpdates"]
                    if (step + 1) % 64 == 0:
                        print(tasks.canonical(dict(cell=cell_id, updates=step + 1, loss=history[-1])).decode(), flush=True)
                context["stage"] = "checkpoint-reload"
                base.ensure_time(context)
                path = cell_output / "C0.json"
                base.write_json(path, checkpoint(model, optimizer, 512, manifest["manifestDigest"], history, arm, support))
                before = base.evaluate(model, data["fit"][support]["rows"])
                model, optimizer, saved = reload_checkpoint(path, manifest["manifestDigest"], arm, support)
                context.update(model=model, optimizer=optimizer)
                after = base.evaluate(model, data["fit"][support]["rows"])
                if (tasks.canonical(before[0]) != tasks.canonical(after[0]) or
                        any(not torch.equal(v, after[2][key]) for key, v in before[2].items())):
                    raise RuntimeError("New checkpoint changed native predictions/logits")
                cell.update(checkpointDigest=tasks.digest(saved),
                            parameterChanges=base.parameter_changes(initial_records, model),
                            diskReload="BITWISE_SAME_PROCESS_FRESH_MODEL")
                context["stage"] = "evaluation"
                base.ensure_time(context)
                base.freeze(model)
                development = {d: base.evaluate(model, rows)[0] for d, rows in data["gate"].items()}
                evaluation = dict(fit=after[0], development=development,
                    oldSkillGate="ESTABLISHED" if tasks.original.old_skill_gate(after[0], development)
                    else "OLD_SKILL_NOT_ESTABLISHED")
                base.write_json(cell_output / "evaluation.json", evaluation)
                evaluations[cell_id] = evaluation
                cell["oldSkillGate"] = evaluation["oldSkillGate"]
                observe_cell(model, optimizer, data, cell_output / "observations.json", context, cell)
                cell["status"] = "COMPLETED"
                result["comparisons"] = comparisons(result, evaluations)
                base.write_json(output / "result-progress.json", result, replace=True)
            result["status"] = "COMPLETED"
            result["warmup"]["status"] = "ALL_FOUR_NEW_CELLS_EXECUTED"
        except Exception as error:
            base.record_failure(result, context, error)
            if "model" in context:
                base.write_json(output / "partial-state.json", dict(namespace=tasks.NAMESPACE,
                    model=base.state_records(context["model"]), optimizer=context["optimizer"].state_dict(),
                    stage=context["stage"], cellId=context["cellId"], completedUpdates=context["completedUpdates"],
                    inFlightUpdateUnknown=context["stepInFlight"], rng=base.tensor_record(torch.get_rng_state())))
        for arm, support in tasks.cell_order():
            cell = result["cells"][arm + "/" + support]
            cell.update(exposureAccounting="COMPLETED_UPDATES_ONLY", **tasks.exposure_counts(arm, support, cell["updates"]))
        result["comparisons"] = comparisons(result, evaluations)
        result["completedUpdates"] = sum(cell["updates"] for cell in result["cells"].values())
        result["elapsedSeconds"] = time.monotonic() - now
        result["runtime"] = dict(python=platform.python_version(), torch=torch.__version__, system=platform.system(),
            device="cpu", dtype="float64", threads=torch.get_num_threads(), interopThreads=torch.get_num_interop_threads(),
            wallSeconds=600, parentDeadlineMonotonic=parent_deadline, acceleratorAPIs="NOT_EXPLICITLY_CALLED")
        base.write_json(output / "result.json", result)
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--deadline-monotonic", type=float, required=True)
    parser.add_argument("--baseline-root", default=os.environ.get("MEMORY_PREFIX_BASELINE_ROOT"))
    args = parser.parse_args()
    base.configure_cpu()
    result = run(json.loads(Path(args.input).read_bytes()), args.output, args.deadline_monotonic, args.baseline_root)
    print(tasks.canonical(dict(status=result["status"], updates=result["completedUpdates"],
                               elapsedSeconds=result["elapsedSeconds"])).decode())
