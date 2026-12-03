"""Private training worker. Only train/dev generation; all actual runs are Root-owned."""
from __future__ import annotations

import argparse
import gc
import math
import sys
import time

sys.dont_write_bytecode = True

import torch

from model import (CurrentMLP, LeakyGRU, delta_report, export_model, install, make_model,
                   normalized, save_checkpoint, snapshot, write_checkpoint)
from protocol import (MAX_GPU_BYTES, canonical, check_temp_binding, digest, environment_record,
                      event_input, file_digest, load_plan, require, write_json)
from synthetic import dataset, save_dataset

ALLOCATOR_ROUNDING_MARGIN_BYTES = 64 * 1024


def pack(rows, device):
    events = [row["events"] for row in rows]
    return (torch.tensor([[event_input(e) for e in row] for row in events], dtype=torch.float32, device=device),
            torch.tensor([[e["values"] for e in row] for row in events], dtype=torch.float32, device=device),
            torch.tensor([[e["mask"] for e in row] for row in events], dtype=torch.bool, device=device),
            torch.tensor([[e["elapsedMs"] for e in row] for row in events], dtype=torch.float32, device=device))


def configure(device_text, seed):
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    device = torch.device(device_text)
    require(device.type == "cpu" or (torch.cuda.is_available() and device.index < torch.cuda.device_count()), "DEVICE_UNAVAILABLE")
    if device.type == "cuda":
        torch.cuda.set_device(device)
        total = torch.cuda.get_device_properties(device).total_memory
        cap = min(MAX_GPU_BYTES, total) - ALLOCATOR_ROUNDING_MARGIN_BYTES
        require(cap > 0, "GPU_CAPACITY_TOO_SMALL")
        # Establish the allocator's hard ceiling BEFORE seeding, packing data,
        # model placement, forward/backward, or Adam allocations. The downward
        # nextafter plus 64KiB headroom prevents rounding above the 2GiB budget.
        fraction = math.nextafter(cap / total, 0.0)
        torch.cuda.set_per_process_memory_fraction(fraction, device)
        require(gpu_allocator_limit(device)["allocatorCapBytes"] <= cap, "GPU_ALLOCATOR_LIMIT_READBACK")
        torch.cuda.reset_peak_memory_stats(device)
    torch.manual_seed(seed)
    return device


def gpu_allocator_limit(device):
    if device.type != "cuda":
        return {"status": "NOT_APPLICABLE_CPU"}
    total = torch.cuda.get_device_properties(device).total_memory
    fraction = torch.cuda.get_per_process_memory_fraction(device)
    require(math.isfinite(fraction) and 0 < fraction <= 1, "GPU_ALLOCATOR_FRACTION_INVALID")
    cap = math.floor(total * fraction)
    require(0 < cap <= MAX_GPU_BYTES, "GPU_ALLOCATOR_LIMIT_NOT_APPLIED")
    return {"status": "APPLIED", "fraction": fraction, "totalMemoryBytes": total,
            "allocatorCapBytes": cap, "roundingMarginBytes": ALLOCATOR_ROUNDING_MARGIN_BYTES,
            "scope": "PYTORCH_ALLOCATOR_ONLY_CUDA_CONTEXT_EXCLUDED"}


def gpu_stats(device):
    if device.type != "cuda":
        return {"status": "NOT_APPLICABLE_CPU", "peakAllocatedBytes": 0, "peakReservedBytes": 0}
    torch.cuda.synchronize(device)
    allocated, reserved = torch.cuda.max_memory_allocated(device), torch.cuda.max_memory_reserved(device)
    require(max(allocated, reserved) <= MAX_GPU_BYTES, "GPU_ALLOCATOR_BUDGET_EXCEEDED")
    return {**gpu_allocator_limit(device), "peakAllocatedBytes": allocated, "peakReservedBytes": reserved}


def predictions(model, arm, inputs, elapsed, hidden):
    if arm in ("mlp", "reset"):
        flat = inputs.reshape(-1, 48)
        if arm == "mlp":
            prediction = model(flat)
        else:
            prediction, _ = model.step(flat, model.initial(flat.shape[0]), elapsed.reshape(-1), reset=True)
        return prediction.reshape(inputs.shape[0], inputs.shape[1], 16), hidden
    values = []
    for index in range(inputs.shape[1]):
        prediction, hidden = model.step(inputs[:, index], hidden, elapsed[:, index])
        values.append(prediction)
    return torch.stack(values, dim=1), hidden


def metrics(squared, counts):
    require(bool((counts > 0).all()), "NO_TARGETS_FOR_FEATURE")
    per_feature = squared / counts
    raw_scale = torch.tensor([4 if i in (5, 11) else 1 for i in range(16)], dtype=torch.float64)
    binary = [2, 3, 10]
    return {"maskedNormalizedMse": float(squared.sum() / counts.sum()),
            "featureNormalizedMse": per_feature.tolist(), "featureRawMse": (per_feature * raw_scale).tolist(),
            "syntheticBinaryBrier": float(squared[binary].sum() / counts[binary].sum()), "targetCounts": counts.tolist()}


@torch.no_grad()
def score(model, arm, data, batch_size):
    inputs, values, mask, elapsed = data
    squared, counts = torch.zeros(16, dtype=torch.float64), torch.zeros(16, dtype=torch.float64)
    for start in range(0, inputs.shape[0], batch_size):
        x, y, known, dt = (item[start:start+batch_size] for item in data)
        hidden = model.initial(x.shape[0]) if isinstance(model, LeakyGRU) else None
        prediction, _ = predictions(model, arm, x[:, :-1], dt[:, :-1], hidden)
        # Future mask is used ONLY here. No t+1 time/value/mask enters forward.
        error = (normalized(prediction) - normalized(y[:, 1:])).double().square()
        squared += (error * known[:, 1:]).sum(dim=(0, 1)).cpu()
        counts += known[:, 1:].sum(dim=(0, 1)).cpu()
    return metrics(squared, counts)


def golden(model, weight_hash, dev_row):
    """Root's TS consumer schema; only a deterministic prefix of dev data."""
    hidden, frames = model.initial(1), []
    for index, event in enumerate(dev_row["events"][:8]):
        item = {"values": event["values"], "mask": event["mask"], "agesMs": event["ageMs"],
                "elapsedMs": event["elapsedMs"], "event": True}
        prediction, hidden = model.step(torch.tensor([event_input(event)]), hidden, torch.tensor([event["elapsedMs"]], dtype=torch.float32))
        frames.append({"input": item, "predictions": prediction[0].tolist()})
        if index in (2, 5):
            for delay in (0, 700, 1300, 7200000):
                prediction, hidden = model.step(torch.zeros((1, 48)), hidden, torch.tensor([delay], dtype=torch.float32), event=False)
                frames.append({"input": {"values": [0.] * 16, "mask": [False] * 16, "agesMs": [0] * 16,
                                         "elapsedMs": delay, "event": False}, "predictions": prediction[0].tolist()})
    return {"format": "affect-core-golden-v1", "weightsSha256": weight_hash, "frames": frames}


def train_arm(run, plan, device, arm, train_data, dev_data, dev_rows):
    torch.manual_seed(plan["seed"])
    model = make_model(arm, plan["hiddenSize"]).to(device)
    initial = snapshot(model)
    # Immutable initial export is evidence for a fresh-process actual delta check.
    initial_manifest = export_model(run / (arm + "-initial"), model, initial)
    settings = plan["optimizer"]
    optimizer = torch.optim.Adam(model.parameters(), lr=settings["lr"], betas=tuple(settings["betas"]),
                                 eps=settings["eps"], weight_decay=0, foreach=False, fused=False)
    inputs, values, mask, elapsed = train_data
    log, best, gradients = [], None, {name: False for name, _ in model.named_parameters()}
    started, updates = time.monotonic(), 0
    for epoch in range(1, plan["epochs"] + 1):
        generator = torch.Generator(device="cpu").manual_seed(plan["seed"] + epoch)
        order = torch.randperm(inputs.shape[0], generator=generator).tolist()
        loss_sum, count_sum = 0., 0
        for start in range(0, len(order), plan["batchSize"]):
            ids = order[start:start+plan["batchSize"]]
            x, y, known, dt = (item[ids] for item in train_data)
            hidden = model.initial(len(ids)) if isinstance(model, LeakyGRU) else None
            for offset in range(0, x.shape[1] - 1, plan["bptt"]):
                end = min(x.shape[1] - 1, offset + plan["bptt"])
                optimizer.zero_grad(set_to_none=True)
                prediction, hidden = predictions(model, arm, x[:, offset:end], dt[:, offset:end], hidden)
                target_mask = known[:, offset+1:end+1]
                error = (normalized(prediction) - normalized(y[:, offset+1:end+1])).square()
                target_count = int(target_mask.sum())
                require(target_count > 0, "EMPTY_TARGET_BATCH")
                loss = (error * target_mask).sum() / target_count
                require(bool(torch.isfinite(loss)), "NONFINITE_LOSS")
                loss.backward()
                for name, parameter in model.named_parameters():
                    require(parameter.grad is not None and bool(torch.isfinite(parameter.grad).all()), "NONFINITE_OR_MISSING_GRADIENT")
                    gradients[name] = gradients[name] or bool(torch.count_nonzero(parameter.grad))
                torch.nn.utils.clip_grad_norm_(model.parameters(), settings["clipGradNorm"], error_if_nonfinite=True)
                optimizer.step()
                if isinstance(model, LeakyGRU):
                    model.project_tau()
                    hidden = hidden.detach()
                require(all(bool(torch.isfinite(p).all()) for p in model.parameters()), "NONFINITE_PARAMETER")
                updates += 1
                loss_sum += float(loss.detach()) * target_count
                count_sum += target_count
                gpu_stats(device)
        record = {"epoch": epoch, "updates": updates, "trainOnlineNormalizedMse": loss_sum / count_sum}
        if epoch in plan["selectionEpochs"]:
            metrics = score(model, arm, dev_data, plan["batchSize"])
            record["dev"] = metrics
            if best is None or metrics["maskedNormalizedMse"] < best["dev"]["maskedNormalizedMse"]:
                best = {"dev": metrics, "epoch": epoch, "weights": snapshot(model),
                        "checkpoint": save_checkpoint(run, model, optimizer, epoch, digest(canonical(plan)))}
        log.append(record)
        print(canonical({"arm": arm, **record}).decode("ascii"), flush=True)
    require(best is not None, "NO_PREDECLARED_SELECTION_EPOCH")
    manifest = export_model(run / arm, model, best["weights"])
    write_checkpoint(run / arm, best["checkpoint"], manifest["weightsSha256"])
    delta = delta_report(initial, best["weights"])
    if arm == "learned":
        require(all(value["changedElements"] > 0 for value in delta.values()), "UNTRAINED_TENSOR_GROUP")
        require(all(gradients.values()), "MISSING_LEARNED_GRADIENT_GROUP")
    reference = install(make_model(arm, plan["hiddenSize"]), best["weights"])
    reference_metrics = score(reference, arm, tuple(item.cpu() for item in dev_data), plan["batchSize"])
    # Per-event dev predictions pin fresh-process equivalence for all three arms.
    with torch.no_grad():
        x, _, _, dt = tuple(item[:2].cpu() for item in dev_data)
        h = reference.initial(x.shape[0]) if isinstance(reference, LeakyGRU) else None
        preview, _ = predictions(reference, arm, x[:, :-1], dt[:, :-1], h)
    write_json(run / arm / "reload-reference.json", {"weightsSha256": manifest["weightsSha256"],
                                                     "devMetrics": reference_metrics, "predictions": preview.tolist()})
    if arm == "learned":
        with torch.no_grad():
            write_json(run / "golden.json", golden(reference, manifest["weightsSha256"], dev_rows[0]))
    result = {"weightsSha256": manifest["weightsSha256"], "initialWeightsSha256": initial_manifest["weightsSha256"],
              "selectedEpoch": best["epoch"],
              "epochsCompleted": plan["epochs"], "updates": updates, "dev": best["dev"],
              "cpuReferenceDev": reference_metrics, "delta": delta, "nonzeroGradientObserved": gradients,
              "parameterCount": sum(p.numel() for p in model.parameters()),
              "structurallyInactiveParameters": (3*plan["hiddenSize"]**2 + plan["hiddenSize"]) if arm == "reset" else 0,
              "elapsedSeconds": time.monotonic() - started, "epochs": log, "gpu": gpu_stats(device)}
    del reference, model, optimizer, best
    gc.collect()
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", required=True)
    args = parser.parse_args()
    check_temp_binding()
    run, plan = load_plan(args.run_dir)
    # The worker also consumes a separate start marker; direct accidental replay refuses.
    write_json(run / "training-start.json", {"state": "CONSUMED", "planSha256": digest(canonical(plan))})
    device = configure(plan["device"], plan["seed"])
    allocator_limit = gpu_allocator_limit(device)
    write_json(run / "allocator-limit.json", allocator_limit)
    train_rows, dev_rows = dataset(plan, "train"), dataset(plan, "dev")
    manifests = {"train": save_dataset(run / "train.jsonl", train_rows), "dev": save_dataset(run / "dev.jsonl", dev_rows)}
    train_data, dev_data = pack(train_rows, device), pack(dev_rows, device)
    # Train-only known-target mean; no dev/sealed statistics fit this baseline.
    _, y, mask, _ = train_data
    mean = (normalized(y[:, 1:]) * mask[:, 1:]).sum(dim=(0, 1)) / mask[:, 1:].sum(dim=(0, 1))
    arms = {arm: train_arm(run, plan, device, arm, train_data, dev_data, dev_rows) for arm in plan["trainedArms"]}
    write_json(run / "training-receipt.json", {"format": "affect-training-receipt-v1", "scope": plan["scope"],
                                              "planSha256": digest(canonical(plan)), "environment": environment_record(torch, device),
                                              "allocatorLimit": allocator_limit,
                                              "datasets": manifests, "arms": arms, "trainMean": mean.cpu().tolist(),
                                              "goldenSha256": file_digest(run / "golden.json"), "sealed": "NOT_RUN"})


if __name__ == "__main__":
    main()
