"""One bounded CPU experiment; no production TrainAdapter or precision lifecycle."""
from __future__ import annotations

import argparse
import json
import math
import os
from pathlib import Path
import platform
import time

import torch

from kl_anchor_reference import (TinyCausal, completion_logits, forward_kl,
                                 load_model, restore_tensor, state_records, tensor_record)
import two_cycle_tasks as tasks

BASE_NAMES = ("embedding", "input_weight", "recurrent", "bias", "output_weight", "output_bias")
ADAPTER_NAMES = ("adapter_a", "adapter_b")


def configure_cpu():
    torch.set_default_dtype(torch.float64)
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    # Seed the CPU generator directly, without invoking accelerator seed APIs.
    torch.random.default_generator.manual_seed(tasks.PLAN["seed"])


def write_json(path, value, replace=False):
    path = Path(path)
    raw = tasks.canonical(value)
    if not replace:
        with path.open("xb") as stream:
            stream.write(raw)
    else:
        temporary = path.with_name(path.name + ".tmp")
        temporary.write_bytes(raw)
        os.replace(temporary, path)


def set_trainable(model, names):
    for name, value in model.named_parameters():
        value.requires_grad_(name in names)
        value.grad = None
    if any(p.device.type != "cpu" or p.dtype != torch.float64 for p in model.parameters()):
        raise ValueError("This experiment only accepts CPU float64 parameters")


def optimizer_for(model, names):
    parameters = dict(model.named_parameters())
    return torch.optim.SGD([parameters[name] for name in names], lr=tasks.PLAN["learningRate"],
                           momentum=0, weight_decay=0, foreach=False)


def initial_model():
    torch.random.default_generator.manual_seed(tasks.PLAN["seed"])
    model = TinyCausal()
    with torch.no_grad():
        model.old_plastic.zero_()
        model.adapter_b.zero_()
    set_trainable(model, BASE_NAMES)
    return model


def initial_state_evidence(model, manifest_digest):
    records = state_records(model)
    return dict(namespace=tasks.SUPPORT_NAMESPACE, manifestDigest=manifest_digest,
                model=records, initialStateDigest=tasks.digest(records),
                baseParameterDigests={name: tasks.digest(records[name]) for name in BASE_NAMES},
                rng=tensor_record(torch.get_rng_state()))


def base_update_evidence(initial, model):
    after = state_records(model)
    changes = {}
    for name in BASE_NAMES:
        before_record, after_record = initial["model"][name], after[name]
        difference = restore_tensor(after_record) - restore_tensor(before_record)
        changes[name] = dict(beforeDigest=tasks.digest(before_record), afterDigest=tasks.digest(after_record),
                             bytesChanged=before_record != after_record,
                             changedElements=int(torch.count_nonzero(difference)),
                             maxAbsChange=float(difference.abs().max()),
                             l2Change=float(torch.linalg.vector_norm(difference)))
    return dict(initialStateDigest=initial["initialStateDigest"], baseParameters=changes,
                anyBaseParameterChanged=any(item["bytesChanged"] for item in changes.values()),
                use="UPDATE_OBSERVATION_ONLY_NOT_A_LEARNING_GATE")


def reset_adapter(model, seed):
    generator = torch.Generator(device="cpu").manual_seed(seed)
    with torch.no_grad():
        model.adapter_a.copy_(torch.randn((2, 8), generator=generator, dtype=torch.float64) * .2)
        model.adapter_b.zero_()
    set_trainable(model, ADAPTER_NAMES)


def greedy(model, prefix):
    result = []
    with torch.no_grad():
        for _ in range(2):
            result.append(int(model(prefix + result)[-1].argmax()))
    return result


def evaluate(model, rows):
    predictions = {row["sampleId"]: greedy(model, row["prefixIds"]) for row in rows}
    return tasks.score_predictions(rows, predictions)


def evaluate_development(model, data):
    return {task: evaluate(model, data["development"][task]) for task in tasks.TASKS}


def probes(model, rows):
    with torch.no_grad():
        return {row["sampleId"]: dict(
            logits=tensor_record(completion_logits(model, row["prefixIds"], row["completionIds"])),
            greedy=greedy(model, row["prefixIds"])) for row in rows}


def base_digest(model):
    return tasks.digest({name: record for name, record in state_records(model).items() if name in BASE_NAMES})


def effective_digest(model):
    return tasks.digest({name: record for name, record in state_records(model).items() if name not in ADAPTER_NAMES})


def snapshot_teacher(model):
    teacher = load_model(state_records(model), False)
    if any(p.requires_grad for p in teacher.parameters()):
        raise ValueError("Teacher must be frozen")
    if any(a.data_ptr() == b.data_ptr() for a, b in zip(model.parameters(), teacher.parameters())):
        raise ValueError("Teacher shares writable storage")
    return teacher


def training_loss(model, rows, teacher=None, beta=0.):
    terms = []
    for row, ce_enabled in rows:
        q = completion_logits(model, row["prefixIds"], row["completionIds"])
        targets = torch.tensor(row["completionIds"], dtype=torch.long)
        ce = -torch.log_softmax(q, -1).gather(1, targets[:, None]).sum()
        kl = q.sum() * 0
        if teacher is not None:
            with torch.no_grad():
                p = completion_logits(teacher, row["prefixIds"], row["completionIds"], False)
            # Even beta=0 computes the same teacher/student work; only the weight differs.
            kl = forward_kl(p, q, tasks.PLAN["temperature"]).sum()
        terms.append(int(ce_enabled) * ce + beta * kl)
    positions = sum(len(row["completionIds"]) for row, _ in rows)
    return sum(terms) / positions


def fold(model, rows, next_seed=None):
    before = probes(model, rows)
    old_base = base_digest(model)
    old_plastic = model.old_plastic.detach().clone()
    delta = (model.adapter_b @ model.adapter_a).detach().clone()
    with torch.no_grad():
        model.old_plastic.add_(delta)
        model.adapter_b.zero_()
    if next_seed is not None:
        reset_adapter(model, next_seed)
    after = probes(model, rows)
    maximum = max(float((restore_tensor(before[key]["logits"]) -
                         restore_tensor(after[key]["logits"])).abs().max()) for key in before)
    checks = dict(logitTolerance=maximum <= tasks.PLAN["foldTolerance"],
                  greedyEqual=all(before[key]["greedy"] == after[key]["greedy"] for key in before),
                  baseUnchanged=base_digest(model) == old_base,
                  actualPlasticSum=torch.equal(model.old_plastic, old_plastic + delta),
                  effectiveAdapterZero=torch.count_nonzero(model.adapter_b).item() == 0)
    if not all(checks.values()):
        raise RuntimeError("Fold mechanism failed: " + str(checks))
    return dict(checks=checks, maxLogitError=maximum, deltaDigest=tasks.digest(tensor_record(delta)),
                nonzeroDeltaElements=int(torch.count_nonzero(delta)))


def checkpoint(model, optimizer, names, stage, cursor, manifest_digest, probe_rows, history):
    return dict(model=state_records(model), optimizer=optimizer.state_dict(), trainableNames=list(names),
                rng=tensor_record(torch.get_rng_state()), stage=stage, cursor=cursor,
                manifestDigest=manifest_digest, probes=probes(model, probe_rows), lossTrace=history)


def reload_checkpoint(path, probe_rows, manifest_digest):
    saved = json.loads(Path(path).read_bytes())
    if saved["manifestDigest"] != manifest_digest:
        raise ValueError("Checkpoint belongs to another frozen input")
    model = load_model(saved["model"], False)
    set_trainable(model, tuple(saved["trainableNames"]))
    optimizer = optimizer_for(model, saved["trainableNames"])
    optimizer.load_state_dict(saved["optimizer"])
    torch.set_rng_state(restore_tensor(saved["rng"]))
    restored = checkpoint(model, optimizer, saved["trainableNames"], saved["stage"], saved["cursor"],
                          manifest_digest, probe_rows, saved["lossTrace"])
    if tasks.canonical(saved) != tasks.canonical(restored):
        raise RuntimeError("Disk checkpoint/model reconstruction mismatch")
    return model, saved


def check_time(context):
    if time.monotonic() >= context["deadline"]:
        raise TimeoutError("MATRIX_WALL_LIMIT")


def enter_stage(context, stage, arm=None, cycle=None):
    context.update(activeStage=stage, activeArm=arm, activeCycle=cycle,
                   completedInStage=0, stepInFlight=False)
    context.pop("activeModel", None)
    context.pop("activeOptimizer", None)


def worker_deadline(parent_deadline):
    if not math.isfinite(parent_deadline):
        raise ValueError("A finite parent monotonic deadline is required")
    return parent_deadline - 5


def optimize(model, optimizer, rows, steps, teacher, beta, stage, context):
    history = []
    context.update(activeModel=model, activeOptimizer=optimizer, activeStage=stage, completedInStage=0)
    for step in range(steps):
        check_time(context)
        optimizer.zero_grad(set_to_none=True)
        loss = training_loss(model, rows, teacher, beta)
        if not torch.isfinite(loss):
            raise RuntimeError("Nonfinite loss: " + stage)
        number = float(loss.detach())
        loss.backward()
        if any(p.grad is not None and not torch.isfinite(p.grad).all() for p in model.parameters()):
            raise RuntimeError("Nonfinite gradient before step: " + stage)
        context["stepInFlight"] = True
        optimizer.step()
        context["stepInFlight"] = False
        history.append(number)
        context["completedInStage"] = step + 1
        finite_parameters = all(bool(torch.isfinite(p).all()) for p in model.parameters())
        record = dict(stage=stage, completedUpdates=step + 1, preUpdateLoss=number,
                      parametersFinite=finite_parameters, elapsedSeconds=time.monotonic() - context["start"])
        context["trace"].write(tasks.canonical(record).decode() + "\n")
        context["trace"].flush()
        write_json(context["output"] / "progress.json", record, replace=True)
        if not finite_parameters:
            raise RuntimeError("Nonfinite parameters after completed step: " + stage)
        if (step + 1) % 64 == 0:
            print(tasks.canonical(record).decode(), flush=True)
    check_time(context)
    return history


def audit(model, cycle_anchor, night_anchor, data, cycle):
    output = {}
    for group, rows in tasks.audit_rows(data, cycle).items():
        output[group] = {}
        for reference_name, reference in (("cycle", cycle_anchor), ("night", night_anchor)):
            values, languages = [], {language: [] for language in ("zh", "en", "ja")}
            with torch.no_grad():
                for row in rows:
                    q = torch.log_softmax(completion_logits(model, row["prefixIds"], row["completionIds"]), -1)
                    p = torch.log_softmax(completion_logits(reference, row["prefixIds"], row["completionIds"], False), -1)
                    divergence = (q.exp() * (q - p)).sum(-1).tolist()
                    values.extend(divergence)
                    if row["language"] is not None:
                        languages[row["language"]].extend(divergence)
            def aggregate(numbers):
                return dict(status="COMPUTED", tokenCount=len(numbers), sum=sum(numbers),
                            tokenMean=sum(numbers) / len(numbers)) if numbers else dict(status="UNKNOWN")
            metric = dict(**aggregate(values), sampleCount=len(rows), referenceDigest=effective_digest(reference),
                          contextDigest=tasks.digest(rows), direction="CANDIDATE_TO_ANCHOR", temperature=1,
                          distribution="FULL_VOCAB", qualityAcceptance="NOT_EVALUATED")
            if group == "multilingual":
                metric["languages"] = {key: aggregate(numbers) for key, numbers in languages.items()}
            output[group][reference_name] = metric
    return output


def run(manifest, output, parent_deadline):
    tasks.validate_manifest(manifest)
    output = Path(output)
    output.mkdir(exist_ok=False)
    data = manifest["data"]
    probe_rows = sum((data["fit"][task] for task in tasks.TASKS), [])
    result = dict(status="RUNNING", executionMode="LOCAL_SYNTHETIC_TWO_CYCLE_RESEARCH",
                  manifestDigest=manifest["manifestDigest"], originalTrainAdapterConnection="NOT_CONNECTED",
                  targetModelAcceptance="NOT_RUN", targetSparkAcceptance="NOT_RUN",
                  warmup=dict(status="NOT_RUN"),
                  arms={arm: dict(status="NOT_RUN", cycles={"1": dict(status="NOT_RUN"),
                                                           "2": dict(status="NOT_RUN")}) for arm in tasks.PLAN["arms"]})
    if manifest["version"] == 2:
        result["registrationNamespace"] = manifest["namespace"]
    start = time.monotonic()
    context = dict(start=start, deadline=worker_deadline(parent_deadline), output=output)
    enter_stage(context, "C0-warmup")
    with (output / "updates.jsonl").open("x", encoding="ascii") as trace:
        context["trace"] = trace
        try:
            check_time(context)
            model = initial_model()
            initial = None
            if manifest["version"] == 2:
                initial = initial_state_evidence(model, manifest["manifestDigest"])
                write_json(output / "initial-state.json", initial)
            optimizer = optimizer_for(model, BASE_NAMES)
            history = optimize(model, optimizer, [(row, True) for row in data["fit"]["O"]],
                               tasks.PLAN["warmupSteps"], None, 0., "C0-warmup", context)
            c0_path = output / "C0.json"
            write_json(c0_path, checkpoint(model, optimizer, BASE_NAMES, "C0", 512,
                                          manifest["manifestDigest"], probe_rows, history))
            model, c0 = reload_checkpoint(c0_path, probe_rows, manifest["manifestDigest"])
            fit = evaluate(model, data["fit"]["O"])
            development = evaluate_development(model, data)
            established = tasks.old_skill_gate(fit, development["O"])
            result["warmup"] = dict(status="ESTABLISHED" if established else "OLD_SKILL_NOT_ESTABLISHED",
                                    updates=512, responseTokenExposures=8192, fitOld=fit, development=development,
                                    checkpointDigest=tasks.digest(c0), effectiveDigest=effective_digest(model),
                                    diskReload="BITWISE_SAME_NEW_MODEL_INSTANCE", realTrainingPerformed=True)
            if initial is not None:
                result["warmup"]["initialStateDigest"] = initial["initialStateDigest"]
                result["warmup"]["baseUpdateEvidence"] = base_update_evidence(initial, model)
            write_json(output / "C0-evaluation.json", result["warmup"])
            check_time(context)
            if not established:
                result["status"] = "OLD_SKILL_NOT_ESTABLISHED"
            else:
                fixed_c1_bytes = None
                for arm in tasks.PLAN["arms"]:
                    enter_stage(context, f"{arm}-C1-prepare", arm, 1)
                    check_time(context)
                    student, _ = reload_checkpoint(c0_path, probe_rows, manifest["manifestDigest"])
                    night = load_model(c0["model"], False)
                    torch.set_rng_state(restore_tensor(c0["rng"]))
                    reset_adapter(student, tasks.PLAN["adapterSeeds"][0])
                    arm_output = output / arm
                    arm_output.mkdir()
                    result["arms"][arm]["status"] = "RUNNING"
                    previous_development = development
                    for cycle in (1, 2):
                        enter_stage(context, f"{arm}-C{cycle}-prepare", arm, cycle)
                        check_time(context)
                        cycle_anchor = snapshot_teacher(student)
                        teacher = snapshot_teacher(night if arm == "fixed-night" else student)
                        teacher_before = tasks.digest(state_records(teacher))
                        parent_digest = effective_digest(student)
                        frozen_base = base_digest(student)
                        optimizer = optimizer_for(student, ADAPTER_NAMES)
                        beta = 0. if arm == "noKL" else tasks.PLAN["klWeight"]
                        rows = tasks.batch_rows(data, cycle)
                        history = optimize(student, optimizer, rows, tasks.PLAN["cycleSteps"], teacher,
                                           beta, f"{arm}-C{cycle}", context)
                        if base_digest(student) != frozen_base or tasks.digest(state_records(teacher)) != teacher_before:
                            raise RuntimeError("Frozen base or teacher changed")
                        if any(p.grad is not None for p in teacher.parameters()):
                            raise RuntimeError("Teacher received a gradient")
                        fold_result = fold(student, probe_rows, tasks.PLAN["adapterSeeds"][1] if cycle == 1 else None)
                        optimizer = optimizer_for(student, ADAPTER_NAMES)
                        saved = checkpoint(student, optimizer, ADAPTER_NAMES, f"C{cycle}", 256,
                                           manifest["manifestDigest"], probe_rows, history)
                        saved_path = arm_output / f"C{cycle}.json"
                        write_json(saved_path, saved)
                        student, reloaded = reload_checkpoint(saved_path, probe_rows, manifest["manifestDigest"])
                        if cycle == 1 and arm == "fixed-night":
                            fixed_c1_bytes = tasks.canonical(reloaded)
                        if cycle == 1 and arm == "rolling":
                            if fixed_c1_bytes != tasks.canonical(reloaded):
                                raise RuntimeError("Fixed-night and rolling C1 checkpoints differ")
                            result["klArmsCycle1BitwiseEqual"] = True
                        current_development = evaluate_development(student, data)
                        new_task = "N1" if cycle == 1 else "N2"
                        cycle_result = dict(status="COMPLETED", updates=256, responseTokenExposures=12288,
                                            ceTokenExposures=4096, klEligibleTokenExposures=12288,
                                            activeKLTokenExposures=0 if beta == 0 else 12288,
                                            parentEffectiveDigest=parent_digest, lossTeacherDigest=effective_digest(teacher),
                                            cycleAnchorDigest=effective_digest(cycle_anchor), nightAnchorDigest=effective_digest(night),
                                            checkpointDigest=tasks.digest(reloaded), fold=fold_result,
                                            newSkill=tasks.learning_gate(previous_development[new_task], current_development[new_task]),
                                            development=current_development,
                                            oldForgetting=tasks.forgetting(development["O"], current_development["O"]),
                                            audit=audit(student, cycle_anchor, night, data, cycle),
                                            diskReload="BITWISE_SAME_NEW_MODEL_INSTANCE")
                        if cycle == 2:
                            cycle_result["previousNewForgetting"] = tasks.forgetting(previous_development["N1"], current_development["N1"])
                        result["arms"][arm]["cycles"][str(cycle)] = cycle_result
                        write_json(arm_output / f"C{cycle}-evaluation.json", cycle_result)
                        previous_development = current_development
                    result["arms"][arm]["status"] = "COMPLETED"
                enter_stage(context, "MATRIX-EVALUATION")
                check_time(context)
                result["hypotheses"] = tasks.compare_hypotheses(development, result["arms"])
                restored_c0, _ = reload_checkpoint(c0_path, probe_rows, manifest["manifestDigest"])
                result["c0RestorationBitwiseEqual"] = state_records(restored_c0) == c0["model"]
                result["status"] = "COMPLETED"
        except Exception as error:
            result["status"] = "TIME_LIMIT" if isinstance(error, TimeoutError) else "MECHANISM_FAILED"
            result["failure"] = dict(stage=context["activeStage"], completedUpdates=context["completedInStage"],
                                     inFlightUpdateUnknown=context.get("stepInFlight", False),
                                     type=type(error).__name__, message=str(error))
            if context.get("activeArm") is not None:
                arm, cycle = context["activeArm"], str(context["activeCycle"])
                any_completed = any(item["status"] == "COMPLETED" for item in result["arms"][arm]["cycles"].values())
                result["arms"][arm]["status"] = "PARTIAL" if any_completed or context["completedInStage"] or context.get("stepInFlight") else "NOT_RUN"
                if result["arms"][arm]["cycles"][cycle]["status"] == "NOT_RUN":
                    result["arms"][arm]["cycles"][cycle] = dict(
                        status="PARTIAL_OR_FAILED" if context["completedInStage"] or context.get("stepInFlight") else "NOT_RUN",
                        updates=context["completedInStage"], stopReason=type(error).__name__)
            elif result["warmup"]["status"] == "NOT_RUN":
                result["warmup"] = dict(status="PARTIAL_OR_FAILED" if context["completedInStage"] or context.get("stepInFlight") else "NOT_RUN",
                                        updates=context["completedInStage"], stopReason=type(error).__name__)
            if "activeModel" in context:
                write_json(output / "partial-state.json", dict(model=state_records(context["activeModel"]),
                           optimizer=context["activeOptimizer"].state_dict(), stage=context["activeStage"],
                           completedUpdates=context["completedInStage"], rng=tensor_record(torch.get_rng_state())))
        result["elapsedSeconds"] = time.monotonic() - start
        result["runtime"] = dict(python=platform.python_version(), torch=torch.__version__, system=platform.system(),
                                 device="cpu", dtype="float64", threads=torch.get_num_threads(),
                                 interopThreads=torch.get_num_interop_threads(), wallLimitSeconds=600,
                                 workerFlushReserveSeconds=5, parentDeadlineMonotonic=parent_deadline,
                                 acceleratorAPIs="NOT_EXPLICITLY_CALLED")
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
    print(tasks.canonical(dict(status=result["status"], elapsedSeconds=result["elapsedSeconds"],
                               warmup=result["warmup"]["status"], arms={key: value["status"] for key, value in result["arms"].items()})).decode())
