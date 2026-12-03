"""Fresh-process CPU reload; a separate, Root-gated, once-only sealed evaluation."""
from __future__ import annotations

import argparse
import sys
import time

sys.dont_write_bytecode = True

import torch

from model import CurrentMLP, LeakyGRU, delta_report, load_model, mlp_width, normalized, snapshot
from protocol import (THRESHOLDS, canonical, check_temp_binding, digest, environment_record, event_input,
                      external_path, file_digest, load_plan, read_json, require, write_json)
from synthetic import dataset, history_pair, save_dataset
from train_worker import configure, metrics, pack, predictions, score


def bound_receipt(run, plan):
    receipt = read_json(run / "training-receipt.json")
    require(receipt["format"] == "affect-training-receipt-v1" and
            receipt["planSha256"] == digest(canonical(plan)), "RECEIPT_PLAN_BINDING")
    require(set(receipt["arms"]) == set(plan["trainedArms"]), "ARM_SET")
    for split in ("train", "dev"):
        require(file_digest(run / (split + ".jsonl")) == receipt["datasets"][split]["sha256"], "DATA_FILE_CHANGED")
    require(file_digest(run / "golden.json") == receipt["goldenSha256"], "GOLDEN_FILE_CHANGED")
    return receipt


def load_arms(run, receipt, plan):
    models = {arm: load_model(run / arm, info["weightsSha256"])[0] for arm, info in receipt["arms"].items()}
    for arm, model in models.items():
        require((isinstance(model, CurrentMLP) and model.width == mlp_width(plan["hiddenSize"])) if arm == "mlp"
                else (isinstance(model, LeakyGRU) and model.hidden_size == plan["hiddenSize"]), "ARTIFACT_ARCHITECTURE_BINDING")
    return models


def check_checkpoint(directory, info, plan):
    checkpoint = read_json(directory / "checkpoint.json")
    require(checkpoint["format"] == "affect-adam-diagnostic-checkpoint-v1" and
            checkpoint["weightsSha256"] == info["weightsSha256"] and
            checkpoint["planSha256"] == digest(canonical(plan)) and
            checkpoint["epoch"] == info["selectedEpoch"], "CHECKPOINT_BINDING")
    require(file_digest(directory / "checkpoint.f32le") == checkpoint["checkpointSha256"], "CHECKPOINT_CHANGED")


@torch.no_grad()
def reload_evaluation(run, plan, receipt, models):
    # Recompute dev data from the frozen generator; no held-out generation here.
    dev_rows = dataset(plan, "dev")
    require(digest(b"".join(canonical(row) + b"\n" for row in dev_rows)) == receipt["datasets"]["dev"]["sha256"], "DEV_GENERATOR_DRIFT")
    dev_data = pack(dev_rows, torch.device("cpu"))
    arms = {}
    for arm, model in models.items():
        info = receipt["arms"][arm]
        reference = read_json(run / arm / "reload-reference.json")
        require(reference["weightsSha256"] == info["weightsSha256"], "REFERENCE_BINDING")
        x, _, _, dt = (item[:2] for item in dev_data)
        h = model.initial(x.shape[0]) if isinstance(model, LeakyGRU) else None
        prediction, _ = predictions(model, arm, x[:, :-1], dt[:, :-1], h)
        expected = torch.tensor(reference["predictions"], dtype=torch.float32)
        require(prediction.shape == expected.shape, "REFERENCE_SHAPE")
        error = float((prediction - expected).abs().max())
        require(error <= THRESHOLDS["reloadMaxAbs"], "RELOAD_PREDICTION_MISMATCH")
        initial, _ = load_model(run / (arm + "-initial"), info["initialWeightsSha256"])
        delta = delta_report(snapshot(initial), snapshot(model))
        require(delta == info["delta"], "ACTUAL_DELTA_MISMATCH")
        if arm == "learned":
            require(all(item["changedElements"] > 0 for item in delta.values()), "UNTRAINED_EXPORT")
        check_checkpoint(run / arm, info, plan)
        current_metrics = score(model, arm, dev_data, plan["batchSize"])
        require(abs(current_metrics["maskedNormalizedMse"] - reference["devMetrics"]["maskedNormalizedMse"]) <= 2e-6,
                "RELOAD_METRICS_MISMATCH")
        arms[arm] = {"weightsSha256": info["weightsSha256"], "cpuPredictionMaxAbs": error,
                     "actualDelta": delta, "dev": current_metrics}
    golden = read_json(run / "golden.json")
    require(set(golden) == {"format", "weightsSha256", "frames"} and golden["format"] == "affect-core-golden-v1" and
            golden["weightsSha256"] == receipt["arms"]["learned"]["weightsSha256"] and
            1 <= len(golden["frames"]) <= 256, "GOLDEN_FORMAT")
    hidden, maximum = models["learned"].initial(1), 0.
    for frame in golden["frames"]:
        item = frame["input"]
        event = {"values": item["values"], "mask": item["mask"], "ageMs": item["agesMs"], "elapsedMs": item["elapsedMs"]}
        prediction, hidden = models["learned"].step(torch.tensor([event_input(event)]), hidden,
                                                   torch.tensor([item["elapsedMs"]], dtype=torch.float32), event=item["event"])
        maximum = max(maximum, float((prediction[0] - torch.tensor(frame["predictions"])).abs().max()))
    require(maximum <= THRESHOLDS["reloadMaxAbs"], "CPU_GOLDEN_MISMATCH")
    diagnostics = stability(models)
    return {"format": "affect-reload-report-v1", "status": "PASS", "planSha256": digest(canonical(plan)),
            "arms": arms, "cpuGoldenMaxAbs": maximum, "goldenSha256": file_digest(run / "golden.json"),
            "diagnostics": diagnostics, "typescriptParity": "NOT_RUN", "sealed": "NOT_RUN"}


@torch.no_grad()
def stability(models):
    learned = models["learned"]
    inputs = torch.tensor([[0.3] * 16 + [1.] * 16 + [0.] * 16])
    _, hidden = learned.step(inputs, learned.initial(1), torch.tensor([7600.]))
    before = hidden.clone()
    _, split = learned.step(inputs, hidden, torch.tensor([700.]), event=False)
    _, split = learned.step(inputs, split, torch.tensor([1300.]), event=False)
    _, combined = learned.step(inputs, hidden, torch.tensor([2000.]), event=False)
    tick_error = float((split - combined).abs().max())
    require(tick_error <= THRESHOLDS["tickMaxAbs"], "TICK_PARTITION")
    _, unchanged = learned.step(inputs, hidden, torch.tensor([0.]), event=False)
    require(torch.equal(hidden, unchanged), "ZERO_TICK_REAPPLIED_EVENT")
    _, quiet = learned.step(inputs, hidden, torch.tensor([3600000.]), event=False)
    require(float(torch.linalg.vector_norm(quiet)) <= float(torch.linalg.vector_norm(hidden)) + 2e-6, "QUIET_GROWTH")
    _, long_gap = learned.step(inputs, hidden, torch.tensor([7200000.]), event=False)
    full_elapsed_error = float((long_gap - before * torch.exp(-7200000. / learned.tau_ms())).abs().max())
    require(full_elapsed_error <= 2e-6, "ELAPSED_CLIPPED")
    positive, negative = history_pair()
    histories = {}
    for arm, model in models.items():
        output = []
        for events in (positive, negative):
            x = torch.tensor([[event_input(event) for event in events]])
            dt = torch.tensor([[event["elapsedMs"] for event in events]], dtype=torch.float32)
            h = model.initial(1) if isinstance(model, LeakyGRU) else None
            prediction, _ = predictions(model, arm, x, dt, h)
            output.append(prediction[0, -1])
        gap = float(output[0][5] - output[1][5])
        difference = float((output[0] - output[1]).abs().max())
        if arm != "learned":
            require(difference <= 2e-6, "CURRENT_ONLY_HISTORY_LEAK")
        histories[arm] = {"terminalInputIdentical": True, "elapsedIdentical": True, "predictions": [p.tolist() for p in output],
                          "memoryValenceGap": gap, "maxAbsDifference": difference,
                          "constructedTargets": [0.65, -0.65],
                          "historyDirectionGate": "PASS" if gap >= THRESHOLDS["historySignedGap"] else "FAIL"}
    stress = []
    for elapsed in (7600, 15000, 30000, 60000):
        for demand in (0., 0.3, 0.6):
            h, previous, saturated, max_jump = learned.initial(1), None, 0, 0.
            for step in range(128):
                values = [0.3] * 16
                values[5] = values[11] = 0.9 if step % 2 == 0 else -0.9
                values[9] = demand
                prediction, h = learned.step(torch.tensor([values + [1.] * 16 + [0.] * 16]), h, torch.tensor([elapsed], dtype=torch.float32))
                unit = normalized(prediction)
                require(bool(torch.isfinite(h).all()) and bool(torch.isfinite(unit).all()) and
                        bool((h.abs() <= 1.000001).all()) and bool(((unit >= 0) & (unit <= 1)).all()), "STRESS_NOT_BOUNDED")
                saturated += int(((unit < 0.02) | (unit > 0.98)).sum())
                if previous is not None:
                    max_jump = max(max_jump, float((unit - previous).abs().max()))
                previous = unit
            stress.append({"elapsedMs": elapsed, "demand": demand, "events": 128,
                           "outputSaturationFraction": saturated / (128 * 16), "maxNormalizedJump": max_jump})
    return {"tickPartitionMaxAbs": tick_error, "fullElapsedMaxAbs": full_elapsed_error,
            "quietHiddenNormBefore": float(torch.linalg.vector_norm(before)), "quietHiddenNormAfterHour": float(torch.linalg.vector_norm(quiet)),
            "quietLimit": "LEARNED_ZERO_STATE_PRIOR_NOT_BACKGROUNDSTATE_NEUTRAL",
            "historyPairs": histories, "stress": stress,
            "runtimeRevocationSourcePrivacyRollback": "NOT_EVALUATED_BY_OFFLINE_MATH",
            "emotionalSemantics": "NOT_EVALUATED", "nonlinearSourceAttribution": "NOT_ESTIMATED"}


@torch.no_grad()
def cheap_scores(rows, mean):
    sums = {name: torch.zeros(16, dtype=torch.float64) for name in ("trainMean", "persistence", "filter")}
    counts = torch.zeros(16, dtype=torch.float64)
    prior = torch.tensor(mean, dtype=torch.float64)
    tau = torch.tensor([20000., 300000., 20000., 20000., 300000., 300000., 300000.,
                        20000., 20000., 300000., 20000., 300000., 20000., 300000., 300000., 300000.], dtype=torch.float64)
    for row in rows:
        persistence, filtered = prior.clone(), prior.clone()
        for event, target in zip(row["events"][:-1], row["events"][1:]):
            values = normalized(torch.tensor(event["values"], dtype=torch.float64))
            known = torch.tensor(event["mask"])
            filtered = prior + (filtered - prior) * torch.exp(-event["elapsedMs"] / tau)
            alpha = 0.45 * torch.exp(-torch.tensor(event["ageMs"], dtype=torch.float64) / 3600000.)
            filtered = torch.where(known, filtered + alpha * (values - filtered), filtered)
            persistence = torch.where(known, values, persistence)
            y = normalized(torch.tensor(target["values"], dtype=torch.float64))
            target_mask = torch.tensor(target["mask"])
            counts += target_mask
            for name, prediction in (("trainMean", prior), ("persistence", persistence), ("filter", filtered)):
                sums[name] += (prediction - y).square() * target_mask
    return {name: metrics(squared, counts) for name, squared in sums.items()}


def approve_sealed(run, plan, receipt, approval_path, parity_path):
    require(approval_path and parity_path, "ROOT_APPROVAL_AND_TS_EVIDENCE_REQUIRED")
    approval = read_json(external_path(approval_path), 8192)
    expected = {"format": "affect-sealed-approval-v1", "planSha256": digest(canonical(plan)),
                "weightsSha256": {arm: info["weightsSha256"] for arm, info in receipt["arms"].items()},
                "reloadReportSha256": file_digest(run / "reload-report.json"),
                "typescriptEvidenceSha256": file_digest(external_path(parity_path)),
                "sourceReview": "PASS", "typescriptParity": "PASS"}
    require(approval == expected, "ROOT_APPROVAL_BINDING")
    reload_report = read_json(run / "reload-report.json")
    require(reload_report["status"] == "PASS" and reload_report["planSha256"] == expected["planSha256"], "RELOAD_NOT_ACCEPTED")
    for arm, value in expected["weightsSha256"].items():
        require(reload_report["arms"][arm]["weightsSha256"] == value, "RELOAD_MODEL_BINDING")
    return {**expected, "authority": "LOCAL_ROOT_DECLARATION_NOT_AUTHENTICATED"}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", required=True)
    parser.add_argument("--phase", choices=("reload", "sealed"), required=True)
    parser.add_argument("--approval")
    parser.add_argument("--typescript-evidence")
    args = parser.parse_args()
    check_temp_binding()
    run, plan = load_plan(args.run_dir)
    receipt = bound_receipt(run, plan)
    binding = approve_sealed(run, plan, receipt, args.approval, args.typescript_evidence) if args.phase == "sealed" else {
        "planSha256": digest(canonical(plan)), "weightsSha256": {arm: item["weightsSha256"] for arm, item in receipt["arms"].items()}}
    # The durable exclusive marker precedes every model load or sealed generation.
    write_json(run / (args.phase + "-claim.json"), {"state": "CONSUMED", "binding": binding, "retry": "FORBIDDEN"})
    started = time.monotonic()
    try:
        device = configure("cpu", plan["seed"])
        models = load_arms(run, receipt, plan)
        if args.phase == "reload":
            report = reload_evaluation(run, plan, receipt, models)
        else:
            rows = dataset(plan, "sealed")
            data_manifest = save_dataset(run / "sealed.jsonl", rows)
            data = pack(rows, device)
            scores = {arm: score(model, arm, data, plan["batchSize"]) for arm, model in models.items()}
            scores.update(cheap_scores(rows, receipt["trainMean"]))
            best_name = min((name for name in scores if name != "learned"), key=lambda name: scores[name]["maskedNormalizedMse"])
            best = scores[best_name]["maskedNormalizedMse"]
            learned = scores["learned"]["maskedNormalizedMse"]
            improvement = (best - learned) / best if best > 0 else None
            gate = best > 0 and learned <= best * (1 - THRESHOLDS["predictionRelativeImprovement"])
            report = {"format": "affect-sealed-report-v1", "status": "EVALUATION_COMPLETED",
                      "profile": plan["profile"], "binding": binding, "dataset": data_manifest, "scores": scores,
                      "bestBaseline": best_name, "relativeImprovement": improvement,
                      "predictionGate": ("PASS" if gate else "FAIL") if plan["profile"] == "formal" else "SMOKE_NOT_FORMAL_EVIDENCE",
                      "negativeResultRetained": not gate, "tuningAfterSealed": "FORBIDDEN", "emotionalQuality": "NOT_EVALUATED"}
        report["environment"] = environment_record(torch, device)
        report["elapsedSeconds"] = time.monotonic() - started
        write_json(run / (args.phase + "-report.json"), report)
        print(canonical({"phase": args.phase, "status": report["status"], "elapsedSeconds": report["elapsedSeconds"]}).decode("ascii"))
    except BaseException as error:
        write_json(run / (args.phase + "-failure.json"), {"state": "FAILED_OR_UNKNOWN", "exception": type(error).__name__,
                                                       "code": str(error)[:512], "retry": "FORBIDDEN"})
        raise


if __name__ == "__main__":
    main()
