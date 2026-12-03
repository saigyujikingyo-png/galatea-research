"""Synthetic checks only. Root executes in a fresh source-external directory."""
from __future__ import annotations

import copy
import hashlib
import importlib.util
import json
import math
from pathlib import Path
import subprocess
import sys

# Explicit sibling loading also works with python -I; no sys.path expansion.
MODULE_PATH = Path(__file__).resolve().with_name("bias.py")
SPEC = importlib.util.spec_from_file_location("temporal_bias_synthetic_subject", MODULE_PATH)
if SPEC is None or SPEC.loader is None:
    raise RuntimeError("SIBLING_MODULE_UNAVAILABLE")
bias = importlib.util.module_from_spec(SPEC)
sys.modules[SPEC.name] = bias
SPEC.loader.exec_module(bias)


def require(condition: bool, message: str) -> None:
    if not condition:
        raise AssertionError(message)


def close(actual: float, expected: float, tolerance: float = 1e-7) -> None:
    require(math.isfinite(actual) and abs(actual - expected) <= tolerance, f"MISMATCH: {actual} vs {expected}")


def refused(action) -> None:
    try:
        action()
    except bias.Refused:
        return
    raise AssertionError("EXPECTED_REFUSAL")


def row_bytes(rows: list[dict]) -> bytes:
    return "".join(json.dumps(row, allow_nan=False, separators=(",", ":")) + "\n" for row in rows).encode("utf-8")


def balanced(count: int, logits: list[float]) -> list[dict]:
    require(count % 3 == 0, "SYNTHETIC_COUNT")
    return [{"itemId": f"synthetic-{i}", "logits": logits.copy(), "label": bias.LABELS[i % 3]}
            for i in range(count)]


def derivatives() -> None:
    rows = [{"itemId": f"derivative-{i}", "logits": [0.2 * i - 0.7, 0.4 - 0.13 * i, -0.5 + 0.31 * i],
             "label": bias.LABELS[i % 3]} for i in range(7)]
    point, epsilon = (0.37, -0.29), 1e-5
    _, gradient, hessian = bias.objective(rows, point)
    matrix = ((hessian[0], hessian[1]), (hessian[1], hessian[2]))
    for axis in range(2):
        plus, minus = list(point), list(point)
        plus[axis] += epsilon
        minus[axis] -= epsilon
        lp, gp, _ = bias.objective(rows, tuple(plus))
        lm, gm, _ = bias.objective(rows, tuple(minus))
        close((lp - lm) / (2 * epsilon), gradient[axis])
        for component in range(2):
            close((gp[component] - gm[component]) / (2 * epsilon), matrix[component][axis])


def zero_and_known_offset() -> None:
    zero = bias.fit_bias(balanced(3, [0.0, 0.0, 0.0]))
    require(zero["updates"] == 0 and zero["bias"] == [0.0, 0.0, 0.0], "BALANCED_ZERO_NOT_OPTIMAL")
    close(zero["objectiveHistory"][0], math.log(3.0), 1e-14)
    rows = balanced(21, [0.4, -0.9, 1.1])
    before = copy.deepcopy(rows)
    result = bias.fit_bias(rows)
    require(rows == before, "FIT_MUTATED_INPUT")
    require(len(result["bias"]) == 3 and result["bias"][0] == 0.0, "NOT_TWO_FREE_PARAMETERS")
    # Without L2 the correction is [0,1.3,-0.7]; fixed L2 slightly shrinks it.
    close(result["bias"][1], 1.3, 0.003)
    close(result["bias"][2], -0.7, 0.003)
    require(0 < result["updates"] <= 100, "INVALID_UPDATES")
    history = result["objectiveHistory"]
    require(len(history) == result["updates"] + 1 and history[-1] < history[0], "NO_OBJECTIVE_DESCENT")
    require(all(after <= before for before, after in zip(history, history[1:])), "OBJECTIVE_INCREASE")
    require(result["gradientInfinityNorm"] <= 1e-9, "WRONG_STOPPING_RULE")
    _, gradient, _ = bias.objective(rows, tuple(result["bias"][1:]))
    require(max(abs(value) for value in gradient) <= 1e-9, "FALSE_CONVERGENCE_METADATA")


def shift_invariance() -> None:
    rows = balanced(12, [0.4, -0.9, 1.1])
    shifted = copy.deepcopy(rows)
    for index, row in enumerate(shifted):
        row["logits"] = [value + 8.0 + index * 0.25 for value in row["logits"]]
    left, right = bias.objective(rows, (0.3, -0.5)), bias.objective(shifted, (0.3, -0.5))
    for a, b in zip((left[0], *left[1], *left[2]), (right[0], *right[1], *right[2])):
        close(a, b, 1e-13)
    fit_left, fit_right = bias.fit_bias(rows), bias.fit_bias(shifted)
    for a, b in zip(fit_left["bias"], fit_right["bias"]):
        close(a, b)
    require(bias.apply_bias(rows, [0.0, 0.3, -0.5]) == bias.apply_bias(shifted, [0.0, 0.3, -0.5]),
            "ARGMAX_NOT_SHIFT_INVARIANT")


def argmax_and_refusals() -> None:
    rows = [{"itemId": name, "logits": logits} for name, logits in
            (("E", [2, 0, 0]), ("N", [0, 2, 0]), ("C", [0, 0, 2]),
             ("two", [2, 2, 0]), ("three", [0, 0, 0]))]
    before = copy.deepcopy(rows)
    predictions, missing = bias.apply_bias(rows, [0.0, 0.0, 0.0])
    require(predictions == [{"itemId": name, "label": label} for name, label in zip(("E", "N", "C"), bias.LABELS)],
            "WRONG_ARGMAX_ORDER")
    require(missing == ["two", "three"] and rows == before, "TIE_OR_INPUT_MUTATION")
    for token in ("NaN", "Infinity", "-Infinity", "1e999", "true"):
        payload = ('{"itemId":"bad","logits":[0,' + token + ',1]}\n').encode("utf-8")
        refused(lambda payload=payload: bias.parse_rows(payload, fit=False))
    refused(lambda: bias.parse_rows(b'{"itemId":"x","itemId":"y","logits":[0,1,2]}\n', fit=False))
    refused(lambda: bias.parse_rows(row_bytes([rows[0], rows[0]]), fit=False))
    refused(lambda: bias.parse_rows(row_bytes(balanced(3, [0, 0, 0])), fit=False))
    refused(lambda: bias.parse_rows(row_bytes(balanced(3, [0, 0, 0])), fit=True))
    refused(lambda: bias.apply_bias(rows, [0.0, math.inf, 0.0]))
    refused(lambda: bias.apply_bias(rows, [1.0, 0.0, 0.0]))
    try:
        bias.fit_bias(balanced(3, [0.0, 0.0, 0.0]), deadline=0.0)
    except bias.FitFailure as error:
        require(str(error) == "FIT_TIMEOUT", "WRONG_DEADLINE_FAILURE")
    else:
        raise AssertionError("EXPIRED_DEADLINE_ACCEPTED")
    # Finite inputs whose subtraction overflows fail explicitly during fitting.
    try:
        bias.fit_bias(balanced(3, [1e308, -1e308, 0.0]))
    except bias.FitFailure:
        pass
    else:
        raise AssertionError("UNREPRESENTABLE_ARITHMETIC_ACCEPTED")


def cold_serialization(directory: Path) -> None:
    rows_path = directory / "synthetic-fit.jsonl"
    fit_content = row_bytes(balanced(bias.FIT_ROWS, [0.4, -0.9, 1.1]))
    rows_sha = bias.write_bytes(directory, rows_path.name, fit_content)
    altered_sha = ("0" if rows_sha[0] != "0" else "1") + rows_sha[1:]
    refused(lambda: bias.read_pinned(str(rows_path), altered_sha))

    def child(arguments: list[str], expected_code: int) -> dict:
        result = subprocess.run([sys.executable, "-I", "-B", str(MODULE_PATH), *arguments], cwd=directory,
                                capture_output=True, text=True, encoding="utf-8", timeout=65, check=False)
        require(result.returncode == expected_code, f"COLD_PROCESS_EXIT_{result.returncode}")
        return json.loads(result.stdout)

    fit_directory = directory / "cold-fit"
    report = child(["fit", "--rows", str(rows_path), "--rows-sha256", rows_sha, "--out", str(fit_directory)], 0)
    artifact_path = fit_directory / "bias.json"
    artifact = bias.validate_artifact(bias.decode_json(bias.read_pinned(str(artifact_path), report["biasSha256"])))
    require(artifact["fitRowsSha256"] == rows_sha and artifact["fitRows"] == 1080, "LOST_FIT_BINDING")
    for field, value in (("bias", [0, 1, 2, 3]), ("bias", [1, 0, 0]), ("lambda", 0.1),
                         ("gradientInfinityNorm", 1e-5), ("labelOrder", ["entails", "contradicts", "neutral"])):
        invalid = {**artifact, field: value}
        refused(lambda invalid=invalid: bias.validate_artifact(invalid))
    b_n, b_c = artifact["bias"][1:]
    rows = [{"itemId": name, "logits": logits} for name, logits in
            (("cold-E", [10, 0, 0]), ("cold-N", [0, 10, 0]), ("cold-C", [0, 0, 10]),
             ("cold-tie", [0, -b_n, -b_c]))]
    apply_path = directory / "synthetic-apply.jsonl"
    apply_sha = bias.write_bytes(directory, apply_path.name, row_bytes(rows))
    apply_directory = directory / "cold-apply"
    applied = child(["apply", "--bias", str(artifact_path), "--bias-sha256", report["biasSha256"],
                     "--rows", str(apply_path), "--rows-sha256", apply_sha, "--out", str(apply_directory)], 2)
    require(applied["items"] == 4 and applied["scored"] == 3 and applied["missingIds"] == ["cold-tie"], "COLD_TIE")
    prediction_bytes = bias.read_pinned(str(apply_directory / "predictions.jsonl"), applied["predictionsSha256"])
    predictions = [json.loads(line) for line in prediction_bytes.decode("utf-8").splitlines()]
    require(predictions == [{"itemId": "cold-" + name, "label": label}
                            for name, label in zip(("E", "N", "C"), bias.LABELS)], "COLD_LABEL_ORDER")
    require(hashlib.sha256(rows_path.read_bytes()).hexdigest() == rows_sha, "FIT_FILE_MUTATED")
    require(hashlib.sha256(apply_path.read_bytes()).hexdigest() == apply_sha, "APPLY_FILE_MUTATED")
    require(hashlib.sha256(artifact_path.read_bytes()).hexdigest() == report["biasSha256"], "BIAS_FILE_MUTATED")


def main(argv: list[str]) -> int:
    if len(argv) != 2 or argv[0] != "--out":
        raise bias.Refused("INVALID_ARGUMENTS")
    directory = bias.fresh_directory(argv[1])
    completed: list[str] = []
    try:
        for operation in (derivatives, zero_and_known_offset, shift_invariance, argmax_and_refusals):
            operation()
            completed.append(operation.__name__)
        cold_serialization(directory)
        completed.append("cold_serialization")
    except Exception as error:
        report = {"status": "FAILED", "completed": completed, "errorType": type(error).__name__, "reason": str(error)}
        bias.write_bytes(directory, "check.json", bias.json_bytes(report))
        print(json.dumps(report))
        return 2
    report = {"status": "PASS", "completed": completed, "syntheticOnly": True}
    bias.write_bytes(directory, "check.json", bias.json_bytes(report))
    print(json.dumps(report))
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
