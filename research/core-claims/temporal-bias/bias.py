"""Frozen fit-only class offsets. Standard library only; no network/model imports."""
from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path
import re
import sys
import time

LABELS = ("entails", "neutral", "contradicts")
VERSION = "TEMPORAL_CLASS_BIAS/1"
LAMBDA = 1e-4
ARMIJO = 1e-4
GRADIENT_TOLERANCE = 1e-9
MAX_UPDATES = 100
MAX_TRIALS = 50
FIT_SECONDS = 60.0
FIT_ROWS = 1080
MAX_ROWS = 4096
MAX_BYTES = 16 * 1024 * 1024
SOURCE_ROOT = Path(__file__).resolve().parents[3]


class Refused(ValueError):
    pass


class FitFailure(ArithmeticError):
    pass


def digest(value: object) -> str:
    if not isinstance(value, str) or re.fullmatch(r"[a-f0-9]{64}", value) is None:
        raise Refused("INVALID_SHA256")
    return value


def local_path(value: str) -> Path:
    path = Path(value)
    if not path.is_absolute() or str(path).startswith(("\\\\", "//")):
        raise Refused("LOCAL_ABSOLUTE_PATH_REQUIRED")
    return path


def read_pinned(value: str, expected: str) -> bytes:
    digest(expected)
    path = local_path(value).resolve(strict=True)
    local_path(str(path))
    with path.open("rb") as stream:
        content = stream.read(MAX_BYTES + 1)
    if len(content) > MAX_BYTES:
        raise Refused("FILE_LIMIT")
    if hashlib.sha256(content).hexdigest() != expected:
        raise Refused("FILE_HASH_MISMATCH")
    return content


def unique_object(pairs: list[tuple[str, object]]) -> dict:
    result: dict = {}
    for key, value in pairs:
        if key in result:
            raise Refused("DUPLICATE_JSON_KEY")
        result[key] = value
    return result


def nonfinite_json(_value: str) -> None:
    raise Refused("NONFINITE_JSON")


def decode_json(content: bytes | str) -> object:
    text = content.decode("utf-8", errors="strict") if isinstance(content, bytes) else content
    try:
        return json.loads(text, object_pairs_hook=unique_object, parse_constant=nonfinite_json)
    except (json.JSONDecodeError, RecursionError) as error:
        raise Refused("INVALID_JSON") from error


def fields(value: object, names: tuple[str, ...]) -> dict:
    if not isinstance(value, dict) or set(value) != set(names):
        raise Refused("INVALID_FIELDS")
    return value


def number(value: object) -> float:
    if type(value) not in (int, float):
        raise Refused("INVALID_NUMBER")
    try:
        result = float(value)
    except OverflowError as error:
        raise Refused("NONFINITE_NUMBER") from error
    if not math.isfinite(result):
        raise Refused("NONFINITE_NUMBER")
    return result


def parse_rows(content: bytes, *, fit: bool) -> list[dict]:
    lines = content.decode("utf-8", errors="strict").split("\n")
    if lines[-1] == "":
        lines.pop()
    if not 1 <= len(lines) <= MAX_ROWS or (fit and len(lines) != FIT_ROWS):
        raise Refused("ROW_COUNT_MISMATCH")
    result: list[dict] = []
    seen: set[str] = set()
    for line in lines:
        if not line.strip():
            raise Refused("BLANK_JSONL_ROW")
        row = fields(decode_json(line), ("itemId", "logits", "label") if fit else ("itemId", "logits"))
        item_id = row["itemId"]
        if not isinstance(item_id, str) or not item_id.strip():
            raise Refused("INVALID_ITEM_ID")
        if len(item_id.encode("utf-16-le", errors="strict")) // 2 > 256:
            raise Refused("ITEM_ID_LIMIT")
        if item_id in seen:
            raise Refused("DUPLICATE_ITEM_ID")
        seen.add(item_id)
        logits = row["logits"]
        if not isinstance(logits, list) or len(logits) != 3:
            raise Refused("INVALID_LOGITS")
        captured = {"itemId": item_id, "logits": tuple(number(x) for x in logits)}
        if fit:
            if row["label"] not in LABELS:
                raise Refused("INVALID_LABEL")
            captured["label"] = row["label"]
        result.append(captured)
    return result


def deadline_check(deadline: float | None) -> None:
    if deadline is not None and time.monotonic() >= deadline:
        raise FitFailure("FIT_TIMEOUT")


def finite_math(values: tuple[float, ...]) -> None:
    if not all(math.isfinite(value) for value in values):
        raise FitFailure("NONFINITE_ARITHMETIC")


def objective(rows: list[dict], offsets: tuple[float, float], deadline: float | None = None
              ) -> tuple[float, tuple[float, float], tuple[float, float, float]]:
    """Return loss, (gN,gC), and symmetric Hessian (HNN,HNC,HCC)."""
    if not rows or len(offsets) != 2:
        raise Refused("INVALID_OBJECTIVE_INPUT")
    b_n, b_c = offsets
    finite_math((b_n, b_c))
    losses, gn, gc, hnn, hnc, hcc = [], [], [], [], [], []
    for index, row in enumerate(rows):
        if index % 128 == 0:
            deadline_check(deadline)
        z = row["logits"]
        adjusted = (z[0], z[1] + b_n, z[2] + b_c)
        finite_math(adjusted)
        maximum = max(adjusted)
        centered = tuple(value - maximum for value in adjusted)
        finite_math(centered)
        weights = tuple(math.exp(value) for value in centered)
        total = math.fsum(weights)
        p_n, p_c = weights[1] / total, weights[2] / total
        y = LABELS.index(row["label"])
        losses.append(math.log(total) - centered[y])
        gn.append(p_n - (y == 1))
        gc.append(p_c - (y == 2))
        hnn.append(p_n * (1.0 - p_n))
        hnc.append(-p_n * p_c)
        hcc.append(p_c * (1.0 - p_c))
    count = len(rows)
    try:
        loss = math.fsum(losses) / count + 0.5 * LAMBDA * (b_n * b_n + b_c * b_c)
        gradient = (math.fsum(gn) / count + LAMBDA * b_n, math.fsum(gc) / count + LAMBDA * b_c)
        hessian = (math.fsum(hnn) / count + LAMBDA, math.fsum(hnc) / count,
                   math.fsum(hcc) / count + LAMBDA)
    except OverflowError as error:
        raise FitFailure("NONFINITE_ARITHMETIC") from error
    finite_math((loss, *gradient, *hessian))
    deadline_check(deadline)
    return loss, gradient, hessian


def fit_bias(rows: list[dict], deadline: float | None = None) -> dict:
    """No input mutation, restarts, alternative solver or data access."""
    if deadline is None:
        deadline = time.monotonic() + FIT_SECONDS
    offsets = (0.0, 0.0)
    loss, gradient, hessian = objective(rows, offsets, deadline)
    history = [loss]
    for updates in range(MAX_UPDATES + 1):
        deadline_check(deadline)
        norm = max(abs(value) for value in gradient)
        if norm <= GRADIENT_TOLERANCE:
            return {"bias": [0.0, *offsets], "updates": updates, "objectiveHistory": history,
                    "gradientInfinityNorm": norm}
        if updates == MAX_UPDATES:
            raise FitFailure("UPDATE_LIMIT_NOT_CONVERGED")
        a, c, d = hessian
        determinant = a * d - c * c
        finite_math((determinant,))
        if a <= 0.0 or d <= 0.0 or determinant <= 0.0:
            raise FitFailure("INVALID_NEWTON_SYSTEM")
        direction = ((c * gradient[1] - d * gradient[0]) / determinant,
                     (c * gradient[0] - a * gradient[1]) / determinant)
        slope = math.fsum(gradient[i] * direction[i] for i in range(2))
        finite_math((*direction, slope))
        if slope >= 0.0:
            raise FitFailure("NON_DESCENT_DIRECTION")
        for trial in range(MAX_TRIALS):
            alpha = math.ldexp(1.0, -trial)
            candidate = (offsets[0] + alpha * direction[0], offsets[1] + alpha * direction[1])
            new_loss, new_gradient, new_hessian = objective(rows, candidate, deadline)
            bound = loss + ARMIJO * alpha * slope
            finite_math((bound,))
            if new_loss <= bound:
                offsets, loss, gradient, hessian = candidate, new_loss, new_gradient, new_hessian
                history.append(loss)
                break
        else:
            raise FitFailure("ARMIJO_TRIAL_LIMIT")
    raise AssertionError("unreachable")


def make_artifact(result: dict, rows_sha256: str, count: int) -> dict:
    return {"version": VERSION, "status": "CONVERGED", "labelOrder": list(LABELS),
            "bias": result["bias"], "fitRows": count, "fitRowsSha256": digest(rows_sha256),
            "lambda": LAMBDA, "updates": result["updates"],
            "objectiveInitial": result["objectiveHistory"][0],
            "objectiveFinal": result["objectiveHistory"][-1],
            "gradientInfinityNorm": result["gradientInfinityNorm"]}


def validate_artifact(value: object) -> dict:
    artifact = fields(value, ("version", "status", "labelOrder", "bias", "fitRows", "fitRowsSha256",
                              "lambda", "updates", "objectiveInitial", "objectiveFinal", "gradientInfinityNorm"))
    if artifact["version"] != VERSION or artifact["status"] != "CONVERGED" or artifact["labelOrder"] != list(LABELS):
        raise Refused("BIAS_POLICY_MISMATCH")
    if type(artifact["fitRows"]) is not int or artifact["fitRows"] != FIT_ROWS:
        raise Refused("BIAS_FIT_COUNT_MISMATCH")
    digest(artifact["fitRowsSha256"])
    if number(artifact["lambda"]) != LAMBDA:
        raise Refused("BIAS_LAMBDA_MISMATCH")
    updates = artifact["updates"]
    if type(updates) is not int or not 0 <= updates <= MAX_UPDATES:
        raise Refused("INVALID_UPDATE_COUNT")
    values = artifact["bias"]
    if not isinstance(values, list) or len(values) != 3:
        raise Refused("INVALID_BIAS")
    offsets = [number(value) for value in values]
    if offsets[0] != 0.0:
        raise Refused("E_BIAS_MUST_BE_ZERO")
    initial, final = number(artifact["objectiveInitial"]), number(artifact["objectiveFinal"])
    norm = number(artifact["gradientInfinityNorm"])
    if initial < 0.0 or final < 0.0 or final > initial or not 0.0 <= norm <= GRADIENT_TOLERANCE:
        raise Refused("BIAS_NOT_CONVERGED")
    return artifact


def apply_bias(rows: list[dict], offsets: list[float]) -> tuple[list[dict], list[str]]:
    if len(offsets) != 3 or number(offsets[0]) != 0.0:
        raise Refused("INVALID_BIAS")
    values = tuple(number(value) for value in offsets)
    predictions, missing = [], []
    for row in rows:
        adjusted = tuple(number(row["logits"][i] + values[i]) for i in range(3))
        maximum = max(adjusted)
        winners = [i for i in range(3) if adjusted[i] == maximum]
        if len(winners) == 1:
            predictions.append({"itemId": row["itemId"], "label": LABELS[winners[0]]})
        else:
            missing.append(row["itemId"])
    return predictions, missing


def fresh_directory(value: str) -> Path:
    requested = local_path(value)
    parent = requested.parent.resolve(strict=True)
    local_path(str(parent))
    actual = parent / requested.name
    if actual.is_relative_to(SOURCE_ROOT) or any(re.match(r"onedrive(?:\s|$)", part, re.I) for part in actual.parts):
        raise Refused("OUTPUT_MUST_BE_OUTSIDE_SOURCE_AND_ONEDRIVE")
    actual.mkdir(mode=0o700)  # No parents, overwrite, resume or cleanup.
    return actual


def json_bytes(value: object) -> bytes:
    return (json.dumps(value, ensure_ascii=False, allow_nan=False, sort_keys=True, indent=2) + "\n").encode("utf-8")


def write_bytes(directory: Path, name: str, content: bytes) -> str:
    with (directory / name).open("xb") as stream:
        stream.write(content)
    return hashlib.sha256(content).hexdigest()


def arguments(argv: list[str]) -> tuple[str, dict[str, str]]:
    required = {"fit": {"--rows", "--rows-sha256", "--out"},
                "apply": {"--bias", "--bias-sha256", "--rows", "--rows-sha256", "--out"}}
    if not argv or argv[0] not in required or len(argv) % 2 != 1:
        raise Refused("INVALID_ARGUMENTS")
    stage = argv[0]
    options: dict[str, str] = {}
    for index in range(1, len(argv), 2):
        key, value = argv[index:index + 2]
        if key not in required[stage] or key in options or not value:
            raise Refused("INVALID_ARGUMENTS")
        options[key] = value
    if set(options) != required[stage]:
        raise Refused("INVALID_ARGUMENTS")
    return stage, options


def run(argv: list[str]) -> tuple[int, dict]:
    stage, options = arguments(argv)
    started = time.monotonic()
    if stage == "fit":
        # Only this one pinned data file is opened by the fit process.
        rows_sha = digest(options["--rows-sha256"])
        rows = parse_rows(read_pinned(options["--rows"], rows_sha), fit=True)
        directory = fresh_directory(options["--out"])
        common = {"version": VERSION, "stage": "fit", "fitRowsSha256": rows_sha,
                  "fitRows": len(rows), "labelOrder": list(LABELS), "lambda": LAMBDA,
                  "maxUpdates": MAX_UPDATES, "maxTrials": MAX_TRIALS, "armijo": ARMIJO,
                  "gradientTolerance": GRADIENT_TOLERANCE, "limitSeconds": FIT_SECONDS}
        try:
            result = fit_bias(rows, started + FIT_SECONDS)
            artifact = validate_artifact(make_artifact(result, rows_sha, len(rows)))
            deadline_check(started + FIT_SECONDS)
        except FitFailure as error:
            report = {**common, "status": "FAILED", "reason": str(error), "wallSeconds": time.monotonic() - started}
            write_bytes(directory, "fit.json", json_bytes(report))
            return 2, report
        bias_sha = write_bytes(directory, "bias.json", json_bytes(artifact))
        report = {**common, "status": "CONVERGED", "biasSha256": bias_sha, **result,
                  "wallSeconds": time.monotonic() - started}
        write_bytes(directory, "fit.json", json_bytes(report))
        return 0, report

    # No fit-data path or label-bearing file is accepted/opened by apply.
    bias_sha, rows_sha = digest(options["--bias-sha256"]), digest(options["--rows-sha256"])
    artifact = validate_artifact(decode_json(read_pinned(options["--bias"], bias_sha)))
    rows = parse_rows(read_pinned(options["--rows"], rows_sha), fit=False)
    predictions, missing = apply_bias(rows, artifact["bias"])
    directory = fresh_directory(options["--out"])
    content = "".join(json.dumps(row, ensure_ascii=False, allow_nan=False, separators=(",", ":")) + "\n"
                      for row in predictions).encode("utf-8")
    prediction_sha = write_bytes(directory, "predictions.jsonl", content)
    report = {"version": VERSION, "stage": "apply", "status": "COMPLETE" if not missing else "MISSING_TIES",
              "rowsSha256": rows_sha, "biasSha256": bias_sha, "fitRowsSha256": artifact["fitRowsSha256"],
              "labelOrder": list(LABELS), "bias": artifact["bias"], "items": len(rows),
              "scored": len(predictions), "missing": len(missing), "missingIds": missing,
              "predictionsSha256": prediction_sha}
    write_bytes(directory, "apply.json", json_bytes(report))
    return (2 if missing else 0), report


if __name__ == "__main__":
    try:
        code, summary = run(sys.argv[1:])
    except (Refused, OSError, UnicodeError, ValueError, OverflowError, RecursionError) as error:
        code = 1
        summary = {"status": "REFUSED", "reason": str(error) if isinstance(error, Refused) else "IO_OR_INVALID_INPUT"}
    print(json.dumps(summary, ensure_ascii=True, allow_nan=False))
    raise SystemExit(code)
