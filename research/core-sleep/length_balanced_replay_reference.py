"""Finite LB-REPLAY-1 CPU consumer; no production TrainAdapter or device backend."""
from __future__ import annotations

import argparse
import math
import os
from pathlib import Path
import statistics
import sys
import time

sys.path.insert(0, str(Path(__file__).resolve().parent))
import torch

import length_balanced_replay as core
import fp32_absorption_reference as previous
from fp32_absorption import (adapter_delta, absorb_fp32, finite_tensor, tensor_record,
                             restore_tensor, require)
from kl_anchor_reference import completion_logits


NAMESPACE = "LB_REPLAY_1"
SEEDS = (2026110611, 2026110612, 2026110613)
CAP = 32
SOURCE_FILES = ("length_balanced_replay.py", "length_balanced_replay_reference.py",
                "test_length_balanced_replay_reference.py", "LENGTH-BALANCED-REPLAY-PROTOCOL.md",
                "fp32_absorption.py", "fp32_absorption_reference.py", "kl_anchor_reference.py")


def sources():
    folder = Path(__file__).resolve().parent
    return {name: previous.sha((folder / name).read_bytes()) for name in SOURCE_FILES}


def profile(name):
    require(name in ("micro", "formal"), "PROFILE")
    return {"name": name, "seeds": list(SEEDS[:1] if name == "micro" else SEEDS),
            "arms": list(core.ARMS), "stepsPerArm": 1 if name == "micro" else 32,
            "optimizer": "SGD", "learningRate": .05, "momentum": 0, "weightDecay": 0,
            "rank": 2, "alpha": 2, "absorptionScale": .1, "absorptionsPerArm": 1,
            "temperature": 1., "beta": .15, "dtype": "torch.float32", "cpuThreads": 1,
            "outerWallSeconds": 600, "cooperativeSeconds": 540, "generationCap": CAP,
            "ceTargetMassPerCell": 1 / 9, "klTargetMassPerCell": 1 / 18}


def deadline_check(deadline):
    def check():
        require(time.monotonic() < deadline, "COOPERATIVE_DEADLINE")
    return check


def prepare(name, check):
    p = profile(name)
    train, dev = core.make_rows("train"), core.make_rows("dev")
    require(not {r["family"] for r in train} & {r["family"] for r in dev}, "FAMILY_OVERLAP")
    require(not {core.digest((r["prefixIds"], r["completionIds"])) for r in train}
            & {core.digest((r["prefixIds"], r["completionIds"])) for r in dev}, "ROW_OVERLAP")
    require(core.usage(train) == {"rows": 18, "attendedTokens": 222, "oldAttendedTokens": 111,
            "newAttendedTokens": 111, "oldAttendedFraction": .5, "responseTokens": 168,
            "ceTokens": 84, "klTokens": 168, "forwardPositionsPerModel": 204}, "TOKEN_BUDGET")
    initials = {}
    for seed in p["seeds"]:
        check()
        torch.manual_seed(seed)
        model = previous.DtypeTinyCausal().float().eval()
        cycle = previous.load_state(previous.state_records(model), trainable=False)
        night = previous.load_state(previous.state_records(model), trainable=False)
        with torch.no_grad():
            night.old_plastic.mul_(.5)
        initials[str(seed)] = {"student": previous.state_records(model), "cycle": previous.state_records(cycle),
                               "night": previous.state_records(night), "rng": tensor_record(torch.get_rng_state())}
    return {"namespace": NAMESPACE, "profile": p, "sources": sources(), "runtime": previous.runtime_identity(),
            "train": train, "dev": dev, "usage": core.usage(train), "initials": initials}


def generate(model, row, check):
    emitted = []
    with torch.no_grad():
        for _ in range(CAP):
            check()
            logits = model(row["prefixIds"] + emitted)[-1]
            require(bool(torch.isfinite(logits).all()), "NONFINITE_GENERATION")
            token = int(logits.argmax())
            emitted.append(token)
            if token == core.EOS:
                break
    eos = emitted[-1] == core.EOS
    return {"sampleId": row["sampleId"], "language": row["language"],
            "cell": ":".join(map(str, core.cell(row))), "bodyLength": len(emitted) - int(eos),
            "emittedTokens": len(emitted), "eos": eos, "capped": not eos,
            "tokens": emitted}


def distribution(items):
    lengths = sorted(item["bodyLength"] for item in items)
    require(bool(lengths), "EMPTY_LENGTHS")
    return {"prompts": len(items), "mean": math.fsum(lengths) / len(lengths),
            "median": statistics.median(lengths), "p90": lengths[math.ceil(.9 * len(lengths)) - 1],
            "eosCount": sum(item["eos"] for item in items), "capCount": sum(item["capped"] for item in items),
            "capRate": sum(item["capped"] for item in items) / len(items)}


def length_summary(items):
    return {"all": distribution(items),
            "languages": {lang: distribution([item for item in items if item["language"] == lang])
                          for lang in core.LANGUAGES},
            "cells": {key: distribution([item for item in items if item["cell"] == key])
                      for key in sorted({item["cell"] for item in items})}}


def length_comparison(actual, reference):
    require([r["sampleId"] for r in actual] == [r["sampleId"] for r in reference], "LENGTH_ALIGNMENT")
    def measure(pairs):
        a, b = zip(*pairs)
        x, y = sorted(r["bodyLength"] for r in a), sorted(r["bodyLength"] for r in b)
        w1 = math.fsum(abs(i - j) for i, j in zip(x, y)) / len(x)
        return {"prompts": len(x), "wasserstein1": w1, "normalizedWasserstein1": w1 / CAP,
                "pairedAbsLogLengthDrift": math.fsum(abs(math.log1p(i["bodyLength"]) - math.log1p(j["bodyLength"]))
                                                     for i, j in pairs) / len(x),
                "meanLengthChange": (math.fsum(x) - math.fsum(y)) / len(x)}
    pairs = list(zip(actual, reference))
    return {"all": measure(pairs),
            "languages": {lang: measure([pair for pair in pairs if pair[0]["language"] == lang]) for lang in core.LANGUAGES},
            "cells": {key: measure([pair for pair in pairs if pair[0]["cell"] == key])
                      for key in sorted({item["cell"] for item in actual})}}


def probe(model, cycle, night, rows, check):
    records, free = [], []
    with torch.no_grad():
        for row in rows:
            check()
            raw = completion_logits(model, row["prefixIds"], row["completionIds"])
            require(raw.dtype == model.embedding.dtype and bool(torch.isfinite(raw).all()), "FORWARD_DTYPE_OR_FINITE")
            q = raw.float()
            targets = torch.tensor(row["completionIds"], dtype=torch.long)
            mask = q.new_tensor(row["responseMask"])
            count = sum(row["responseMask"])
            ce = -torch.log_softmax(q, -1).gather(1, targets[:, None]).squeeze(1)
            values = {"ce": float((ce * mask).sum()) / count}
            for name, anchor in (("cycleKL", cycle), ("nightKL", night)):
                p = completion_logits(anchor, row["prefixIds"], row["completionIds"], False).float()
                values[name] = float((core.candidate_to_teacher_kl(q, p) * mask).sum()) / count
            require(all(math.isfinite(value) for value in values.values()), "NONFINITE_METRIC")
            records.append({"sampleId": row["sampleId"], "cell": ":".join(map(str, core.cell(row))),
                            "responseTokens": count, "trainingCETokens": sum(row["ceMask"]),
                            "logits": tensor_record(raw), **values})
            free.append(generate(model, row, check))
    def aggregate(selected):
        count = sum(row["responseTokens"] for row in selected)
        return {"samples": len(selected), "responseTokens": count,
                **{key: math.fsum(row[key] * row["responseTokens"] for row in selected) / count
                   for key in ("ce", "cycleKL", "nightKL")}}
    cells = {key: aggregate([row for row in records if row["cell"] == key])
             for key in sorted({row["cell"] for row in records})}
    return {"forwardDtype": str(model.embedding.dtype), "metricDtype": "torch.float32",
            "direction": "CANDIDATE_TO_ANCHOR", "all": aggregate(records), "cells": cells,
            "cellMacro": {key: math.fsum(row[key] for row in cells.values()) / len(cells)
                          for key in ("ce", "cycleKL", "nightKL")},
            "rows": records, "generation": free, "lengths": length_summary(free)}


def frozen_part(model):
    return {k: v for k, v in previous.state_records(model).items() if k not in ("adapter_a", "adapter_b")}


def run(name, output):
    started = time.monotonic()
    check = deadline_check(started + 540)
    previous.configure_cpu()
    previous.check_temp()
    folder = previous.external_path(output)
    folder.mkdir(parents=False, exist_ok=False)
    attempts = completed = 0
    in_flight = False
    files, arm_results = {}, []
    value = None
    # An exclusive run transcript, not a resumable journal or state authority.
    with (folder / "progress.jsonl").open("xb") as progress:
        def record(phase, **fields):
            progress.write(core.canonical({"phase": phase, "attemptedUpdates": attempts,
                                          "completedUpdates": completed, "optimizerInFlight": in_flight, **fields}) + b"\n")
            progress.flush()
            os.fsync(progress.fileno())
        try:
            value = prepare(name, check)
            files["input.json"] = previous.write_json(folder / "input.json", value)
            record("INPUT_FROZEN", inputSha256=files["input.json"])
            for seed in value["profile"]["seeds"]:
                initial = value["initials"][str(seed)]
                cycle = previous.load_state(initial["cycle"])
                night = previous.load_state(initial["night"])
                template = previous.load_state(initial["student"])
                master0 = (template.input_weight + template.old_plastic).detach().clone()
                baseline = {"fp32": probe(template, cycle, night, value["dev"], check),
                            "bf16": probe(previous.effective_model(template, master0.to(torch.bfloat16), torch.bfloat16),
                                          cycle, night, value["dev"], check)}
                baseline_name = f"baseline-{seed}.json"
                files[baseline_name] = previous.write_json(folder / baseline_name, baseline)
                for arm in core.ARMS:
                    check()
                    student = previous.load_state(initial["student"], trainable=True)
                    torch.set_rng_state(restore_tensor(initial["rng"]))
                    before = frozen_part(student)
                    plan = core.make_plan(value["train"], arm)
                    optimizer = torch.optim.SGD([student.adapter_a, student.adapter_b], lr=.05,
                                                momentum=0, weight_decay=0, foreach=False)
                    trace = []
                    for step in range(value["profile"]["stepsPerArm"]):
                        check()
                        optimizer.zero_grad(set_to_none=True)
                        loss, parts = core.objective(student, cycle, plan, check)
                        loss.backward()
                        gradients = [student.adapter_a.grad, student.adapter_b.grad]
                        require(all(g is not None for g in gradients), "MISSING_GRADIENT")
                        for gradient in gradients:
                            finite_tensor(gradient, torch.float32)
                        gradient_l1 = math.fsum(float(g.abs().sum()) for g in gradients)
                        attempts += 1
                        in_flight = True
                        record("BEFORE_OPTIMIZER", seed=seed, arm=arm, step=step + 1)
                        optimizer.step()
                        completed += 1
                        in_flight = False
                        record("AFTER_OPTIMIZER", seed=seed, arm=arm, step=step + 1)
                        trace.append({"step": step + 1, **parts, "gradientL1": gradient_l1})
                    require(frozen_part(student) == before and previous.state_records(cycle) == initial["cycle"]
                            and previous.state_records(night) == initial["night"]
                            and all(p.grad is None for anchor in (cycle, night) for p in anchor.parameters()), "FROZEN_STATE_CHANGED")
                    trained = previous.state_records(student)
                    require(trained["adapter_b"] != initial["student"]["adapter_b"]
                            and any(t["gradientL1"] > 0 for t in trace), "NO_LEARNED_DELTA")
                    delta = adapter_delta(student.adapter_a.detach(), student.adapter_b.detach(), alpha_over_rank=1., scale=.1)
                    master, serving = absorb_fp32(master0, delta)
                    probes = {"trainedAdapter": probe(student, cycle, night, value["dev"], check),
                              "master": probe(previous.effective_model(student, master, torch.float32), cycle, night, value["dev"], check),
                              "serving": probe(previous.effective_model(student, serving, torch.bfloat16), cycle, night, value["dev"], check)}
                    comparisons = {key: length_comparison(result["generation"], baseline["bf16" if key == "serving" else "fp32"]["generation"])
                                   for key, result in probes.items()}
                    checkpoint = {"namespace": NAMESPACE, "inputSha256": files["input.json"], "seed": seed, "arm": arm,
                                  "completedSteps": len(trace), "trained": trained, "optimizer": optimizer.state_dict(),
                                  "rng": tensor_record(torch.get_rng_state()), "delta": tensor_record(delta),
                                  "master": tensor_record(master), "serving": tensor_record(serving),
                                  "trace": trace, "probes": probes, "lengthComparisons": comparisons}
                    filename = f"checkpoint-{seed}-{arm}.json"
                    files[filename] = previous.write_json(folder / filename, checkpoint)
                    arm_results.append({"seed": seed, "arm": arm, "checkpoint": filename,
                                        "attemptedUpdates": len(trace), "completedUpdates": len(trace),
                                        "trainedStateDigest": core.digest(trained), "firstGradientL1": trace[0]["gradientL1"],
                                        "weightMass": trace[0]["weightMass"], "initialAllCapped": {
                                            key: data["lengths"]["all"]["capCount"] == len(value["dev"]) for key, data in baseline.items()},
                                        "metrics": {key: {"all": result["all"], "cellMacro": result["cellMacro"],
                                                          "lengths": result["lengths"], "lengthChange": comparisons[key]}
                                                    for key, result in probes.items()}})
                    require(previous.state_records(student) == trained, "ABSORPTION_MUTATED_ADAPTER")
            check()
            expected = len(value["profile"]["seeds"]) * 3 * value["profile"]["stepsPerArm"]
            require(attempts == completed == expected, "UPDATE_COUNT")
            report = {"namespace": NAMESPACE, "status": "SYNTHETIC_MECHANISM_COMPLETED", "profile": value["profile"],
                      "sources": value["sources"], "runtime": value["runtime"], "files": files,
                      "attemptedUpdates": attempts, "completedUpdates": completed, "optimizerInFlight": False,
                      "exposures": {key: completed * value["usage"][key] for key in
                                    ("attendedTokens", "responseTokens", "ceTokens", "klTokens", "forwardPositionsPerModel")},
                      "arms": arm_results, "seconds": time.monotonic() - started,
                      "quality": "QUALITY_NOT_EVALUATED", "languageSemantics": "NOT_EVALUATED",
                      "originalTrainAdapter": "NOT_CONNECTED", "realModel": "NOT_RUN", "GPU": "NOT_RUN",
                      "cudaInitialized": torch.cuda.is_initialized(), "retry": "NOT_PERFORMED"}
            record("COMPLETED")
            previous.write_json(folder / "receipt.json", report)
            return report
        except BaseException as error:
            previous.write_json(folder / "failure.json", {"namespace": NAMESPACE, "status": "FAILED_OR_INTERRUPTED",
                                "attemptedUpdates": attempts, "completedUpdates": completed, "optimizerInFlight": in_flight,
                                "error": type(error).__name__, "message": str(error), "retry": "NOT_PERFORMED"})
            raise


def reload_run(directory, receipt_sha256):
    check = deadline_check(time.monotonic() + 540)
    previous.configure_cpu()
    previous.check_temp()
    folder = previous.external_path(directory)
    receipt = previous.read_json(folder / "receipt.json", receipt_sha256)
    require(receipt["namespace"] == NAMESPACE and receipt["status"] == "SYNTHETIC_MECHANISM_COMPLETED", "RECEIPT")
    value = previous.read_json(folder / "input.json", receipt["files"]["input.json"])
    require(value["namespace"] == NAMESPACE and value["profile"] == profile(value["profile"]["name"])
            and value["profile"] == receipt["profile"] and value["sources"] == receipt["sources"] == sources()
            and value["runtime"] == receipt["runtime"] == previous.runtime_identity(), "INPUT_BINDING")
    require(value["train"] == core.make_rows("train") and value["dev"] == core.make_rows("dev")
            and value["usage"] == core.usage(value["train"]), "FROZEN_ROWS")
    names = {"input.json"} | {f"baseline-{seed}.json" for seed in value["profile"]["seeds"]} | {
        f"checkpoint-{seed}-{arm}.json" for seed in value["profile"]["seeds"] for arm in core.ARMS}
    require(set(receipt["files"]) == names, "CHECKPOINT_FILES")
    compared = 0
    for seed in value["profile"]["seeds"]:
        check()
        initial = value["initials"][str(seed)]
        template = previous.load_state(initial["student"])
        cycle, night = previous.load_state(initial["cycle"]), previous.load_state(initial["night"])
        master0 = (template.input_weight + template.old_plastic).detach().clone()
        baseline_name = f"baseline-{seed}.json"
        baseline = previous.read_json(folder / baseline_name, receipt["files"][baseline_name])
        expected_baseline = {"fp32": probe(template, cycle, night, value["dev"], check),
                             "bf16": probe(previous.effective_model(template, master0.to(torch.bfloat16), torch.bfloat16),
                                           cycle, night, value["dev"], check)}
        require(baseline == expected_baseline, "BASELINE_RELOAD")
        for arm in core.ARMS:
            filename = f"checkpoint-{seed}-{arm}.json"
            saved = previous.read_json(folder / filename, receipt["files"][filename])
            require(saved["namespace"] == NAMESPACE and saved["inputSha256"] == receipt["files"]["input.json"]
                    and saved["seed"] == seed and saved["arm"] == arm
                    and saved["completedSteps"] == len(saved["trace"]) == value["profile"]["stepsPerArm"], "CHECKPOINT_BINDING")
            student = previous.load_state(saved["trained"])
            require(frozen_part(student) == frozen_part(template), "BASE_CHANGED")
            delta = adapter_delta(student.adapter_a, student.adapter_b, alpha_over_rank=1., scale=.1)
            master, serving = absorb_fp32(master0, delta)
            require(saved["delta"] == tensor_record(delta) and saved["master"] == tensor_record(master)
                    and saved["serving"] == tensor_record(serving), "ABSORPTION_RELOAD")
            probes = {"trainedAdapter": probe(student, cycle, night, value["dev"], check),
                      "master": probe(previous.effective_model(student, restore_tensor(saved["master"]), torch.float32),
                                      cycle, night, value["dev"], check),
                      "serving": probe(previous.effective_model(student, restore_tensor(saved["serving"]), torch.bfloat16),
                                       cycle, night, value["dev"], check)}
            require(probes == saved["probes"], "FORWARD_RELOAD")
            require(saved["lengthComparisons"] == {key: length_comparison(result["generation"],
                    baseline["bf16" if key == "serving" else "fp32"]["generation"]) for key, result in probes.items()}, "LENGTH_RELOAD")
            compared += 1
    require(receipt["attemptedUpdates"] == receipt["completedUpdates"] == compared * value["profile"]["stepsPerArm"]
            and receipt["optimizerInFlight"] is False, "RECEIPT_UPDATES")
    return {"namespace": NAMESPACE, "status": "COLD_RELOAD_MATCH", "checkpoints": compared,
            "optimizerUpdates": 0, "sourceTrainingUpdates": receipt["completedUpdates"],
            "quality": "QUALITY_NOT_EVALUATED", "realModel": "NOT_RUN", "GPU": "NOT_RUN"}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    run_parser = sub.add_parser("run")
    run_parser.add_argument("--profile", choices=("micro", "formal"), required=True)
    run_parser.add_argument("--output", required=True)
    reload_parser = sub.add_parser("reload")
    reload_parser.add_argument("--run", required=True)
    reload_parser.add_argument("--receipt-sha256", required=True)
    reload_parser.add_argument("--output", required=True)
    args = parser.parse_args()
    if args.command == "run":
        result = run(args.profile, args.output)
    else:
        result = reload_run(args.run, args.receipt_sha256)
        previous.write_json(previous.external_path(args.output), result)
    print(core.canonical({key: result[key] for key in ("namespace", "status", "quality")}).decode("ascii"), flush=True)


if __name__ == "__main__":
    main()
