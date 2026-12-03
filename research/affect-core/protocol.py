"""Frozen AFFECT/0.1 synthetic experiment and bounded, non-pickle file helpers."""
from __future__ import annotations

import hashlib
import json
import math
import os
from pathlib import Path
import sys

SCHEMA = "affect-feature16-v1"
FORMAT = "affect-leaky-gru-v1"
EQUILIBRIUM_FORMAT = "affect-equilibrium-gru-v1"
OBSERVATION_EQUILIBRIUM_FORMAT = "affect-observation-equilibrium-gru-v1"
HELD_FLOW_FORMAT = "affect-held-observation-flow-v1"
HELD_HISTORY_FLOW_FORMAT = "affect-held-history-observation-flow-v1"
SEED = 20261105
FEATURES = (
    "body.fast", "body.slow", "interaction.engaged", "interaction.declined",
    "memory.selectedCount", "memory.valence", "memory.valenceCoverage",
    "context.eventRate", "context.novelty", "context.demand", "context.quiet",
    "reasoning.valence", "reasoning.uncertainty", "reasoning.load",
    "cache.hitRate", "cache.pressure",
)
SIGNED = (5, 11)
TENSOR_ORDER = ("weight_ih", "weight_hh", "bias_ih", "bias_hh", "tau_ms", "weight_out", "bias_out")
EQUILIBRIUM_TENSOR_ORDER = TENSOR_ORDER + ("weight_mu", "state_mu", "bias_mu")
OBSERVATION_EQUILIBRIUM_TENSOR_ORDER = EQUILIBRIUM_TENSOR_ORDER + ("weight_observation",)
HELD_FLOW_TENSOR_ORDER = ("weight_input", "bias_input", "weight_context", "bias_context",
                          "weight_target", "bias_target", "weight_tau", "bias_tau", "weight_out", "bias_out")
HELD_HISTORY_FLOW_TENSOR_ORDER = HELD_FLOW_TENSOR_ORDER + ("history_U", "history_V", "history_dt", "history_bias")
HELD_HISTORY_RANK = 8
HELD_HISTORY_INIT_SEED = 2026110602
MAX_ARTIFACT = 64 * 1024 * 1024
MAX_GPU_BYTES = 2 * 1024**3
MAX_SECONDS = 600
SOURCE_ROOT = Path(__file__).resolve().parents[2]
SOURCE_FILES = ("protocol.py", "synthetic.py", "model.py", "train.py", "train_worker.py", "evaluate.py", "SPEC.md")
THRESHOLDS = {
    "reloadMaxAbs": 2e-6, "typescriptMaxAbs": 2e-5, "tickMaxAbs": 2e-6,
    "historySignedGap": 0.01, "predictionRelativeImprovement": 0.05,
}


def require(condition, code):
    if not condition:
        raise ValueError(code)


def canonical(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=True,
                      allow_nan=False).encode("ascii")


def digest(raw):
    return hashlib.sha256(raw).hexdigest()


def file_digest(path):
    hasher = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            hasher.update(block)
    return hasher.hexdigest()


def write_bytes(path, data, maximum=MAX_ARTIFACT):
    require(len(data) <= maximum, "OUTPUT_TOO_LARGE")
    with Path(path).open("xb") as handle:
        handle.write(data)
        handle.flush()
        os.fsync(handle.fileno())


def write_json(path, value):
    write_bytes(path, canonical(value) + b"\n")


def read_json(path, maximum=MAX_ARTIFACT):
    path = Path(path)
    require(not path.is_symlink() and path.is_file() and path.stat().st_size <= maximum, "INVALID_JSON_FILE")
    def pairs(items):
        result = {}
        for key, value in items:
            require(key not in result, "DUPLICATE_JSON_KEY")
            result[key] = value
        return result
    with path.open("rb") as handle:
        raw = handle.read(maximum + 1)
    require(len(raw) <= maximum, "JSON_TOO_LARGE")
    return json.loads(raw, object_pairs_hook=pairs,
                      parse_constant=lambda _: (_ for _ in ()).throw(ValueError("NONFINITE_JSON")))


def external_path(raw):
    """Run data must be explicit, off the source tree/OneDrive and off C: on Windows."""
    path = Path(raw)
    require(path.is_absolute(), "ABSOLUTE_EXTERNAL_PATH_REQUIRED")
    resolved = path.resolve()
    for candidate in (path, resolved):
        require(not any("onedrive" in part.casefold() for part in candidate.parts), "ONEDRIVE_OUTPUT_REFUSED")
        require(candidate != SOURCE_ROOT and SOURCE_ROOT not in candidate.parents, "SOURCE_OUTPUT_REFUSED")
        require(candidate.drive.casefold() != "c:", "C_DRIVE_OUTPUT_REFUSED")
    return resolved


def check_temp_binding():
    paths = [external_path(os.environ.get(key, "")) for key in ("TEMP", "TMP", "TMPDIR")]
    require(len(set(paths)) == 1 and paths[0].is_dir(), "ROOT_BOUND_TEMP_REQUIRED")


def source_hashes():
    return {name: file_digest(Path(__file__).with_name(name)) for name in SOURCE_FILES}


def frozen_plan(profile, device):
    require(profile in ("formal", "smoke"), "PROFILE_REQUIRED")
    require(device == "cpu" or (device.startswith("cuda:") and device[5:].isdigit()), "EXPLICIT_DEVICE_REQUIRED")
    formal = profile == "formal"
    return {
        "format": "affect-training-plan-v1", "profile": profile, "featureSchema": SCHEMA,
        "features": list(FEATURES), "seed": SEED, "hiddenSize": 576 if formal else 8,
        "epochs": 12 if formal else 1, "selectionEpochs": [4, 8, 12] if formal else [1],
        "families": {"train": list(range(24)) if formal else [100, 101],
                     "dev": list(range(24, 30)) if formal else [102],
                     "sealed": list(range(30, 36)) if formal else [103]},
        "trajectoriesPerFamily": 4 if formal else 2, "eventsPerTrajectory": 64 if formal else 8,
        "batchSize": 16 if formal else 2, "bptt": 32 if formal else 4,
        "optimizer": {"name": "Adam", "lr": 0.001, "betas": [0.9, 0.999], "eps": 1e-8,
                      "weightDecay": 0, "clipGradNorm": 1.0},
        "dtype": "float32", "device": device, "threads": 1,
        "trainedArms": ["learned", "mlp", "reset"],
        "cheapBaselines": ["trainMean", "persistence", "filter"],
        "qualityGate": "maskedNormalizedMse <= 0.95 * bestFrozenBaselineMse",
        "maxSeconds": MAX_SECONDS, "maxGpuAllocatorBytes": MAX_GPU_BYTES,
        "thresholds": THRESHOLDS, "sourceSha256": source_hashes(),
        "scope": "ORIGINAL_SYNTHETIC_PRIVATE_SHADOW_ONLY",
        "quality": "NOT_EVALUATED", "attribution": "NOT_ESTIMATED",
    }


def load_plan(run):
    run = external_path(run)
    plan = read_json(run / "run-plan.json", 64 * 1024)
    require(plan == frozen_plan(plan.get("profile"), plan.get("device", "")), "FROZEN_PLAN_OR_SOURCE_MISMATCH")
    return run, plan


def event_input(event):
    values, mask, ages = event["values"], event["mask"], event["ageMs"]
    require(len(values) == len(mask) == len(ages) == 16, "FEATURE_SHAPE")
    elapsed = event["elapsedMs"]
    require(type(elapsed) in (int, float) and math.isfinite(elapsed) and elapsed >= 0, "ELAPSED_RANGE")
    for i, (value, known, age) in enumerate(zip(values, mask, ages)):
        require(type(known) is bool and type(value) in (int, float) and math.isfinite(value), "FEATURE_TYPE")
        require((-1 if i in SIGNED else 0) <= value <= 1, "FEATURE_RANGE")
        require(known or value == 0, "MISSING_VALUE_MUST_BE_ZERO")
        require(type(age) in (int, float) and math.isfinite(age) and age >= 0, "AGE_RANGE")
    return list(values) + [float(v) for v in mask] + [min(1.0, math.log1p(v) / math.log1p(3600000)) for v in ages]


def environment_record(torch, device):
    record = {"python": sys.version, "torch": str(torch.__version__), "device": str(device),
              "cudaRuntime": torch.version.cuda, "threads": torch.get_num_threads(),
              "deterministicAlgorithms": torch.are_deterministic_algorithms_enabled(),
              "bitwiseCrossDevice": "NOT_ESTABLISHED"}
    if device.type == "cuda":
        record["deviceName"] = torch.cuda.get_device_name(device)
    return record
