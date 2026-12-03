"""Read a frozen 16-dimensional N2 hidden state with a fitted linear head."""
import argparse
import hashlib
import json
import math
import sys
from pathlib import Path

ARMS = ("aligned", "zero", "shift")
DEFAULT_HEADS = Path(__file__).resolve().parent / "artifacts" / "head.json"


def numeric(value):
    if type(value) not in (int, float) or not math.isfinite(value):
        raise ValueError("expected a finite JSON number")
    return float(value)


def vector(values):
    if not isinstance(values, list) or len(values) != 16:
        raise ValueError("expected a list of 16 finite numbers in frozen hidden-state order")
    return [numeric(value) for value in values]


def load_heads(path, expected_sha=None):
    raw = path.read_bytes()
    if expected_sha and hashlib.sha256(raw).hexdigest() != expected_sha.lower():
        raise ValueError("readout SHA-256 mismatch")
    data = json.loads(raw)
    if data.get("dtype") != "float64" or data.get("features") != "frozen-n2-last-hidden-16":
        raise ValueError("unsupported readout dtype or feature contract")
    heads = data["heads"]
    if set(heads) != set(ARMS):
        raise ValueError("expected fitted aligned, zero and shift heads")
    for head in heads.values():
        for name in ("mean", "std", "w"):
            vector(head[name])
        if any(scale <= 0 for scale in head["std"]):
            raise ValueError("normalization standard deviations must be positive")
        numeric(head["bias"])
        numeric(head["threshold"])
    return heads


def predict(state, head):
    x = vector(state)
    terms = ((value - center) / scale * weight
             for value, center, scale, weight in zip(x, head["mean"], head["std"], head["w"]))
    score = numeric(math.fsum(terms) + head["bias"])
    return [score, int(score > head["threshold"])]


def predict_row(row, heads):
    if not isinstance(row, dict) or not isinstance(row.get("id"), str) or not row["id"]:
        raise ValueError("state row requires a nonempty id")
    if type(row.get("slot")) is not int or row["slot"] < 0:
        raise ValueError("state row requires a nonnegative integer slot")
    states = row["x"]
    if not isinstance(states, dict) or set(states) != set(ARMS):
        raise ValueError("state row requires aligned, zero and shift vectors")
    return {
        "id": row["id"], "slot": row["slot"],
        "shared": {arm: predict(states[arm], heads["aligned"]) for arm in ARMS},
        "equalFit": {arm: predict(states[arm], heads[arm]) for arm in ARMS},
    }


def emit(value):
    print(json.dumps(value, allow_nan=False, separators=(",", ":")))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    inputs = parser.add_mutually_exclusive_group(required=True)
    inputs.add_argument("--state", metavar="JSON", help="one JSON array of 16 finite numbers")
    inputs.add_argument("--states", type=Path, help="input JSONL of {id,slot,x:{aligned,zero,shift}}")
    parser.add_argument("--heads", type=Path, default=DEFAULT_HEADS, help="frozen readout JSON")
    parser.add_argument("--sha256", help="optional expected hash of --heads")
    parser.add_argument("--head", choices=ARMS, help="single-state head (default aligned)")
    args = parser.parse_args()
    try:
        heads = load_heads(args.heads, args.sha256)
        if args.state is not None:
            name = args.head or "aligned"
            score, direction = predict(json.loads(args.state), heads[name])
            emit({"head": name, "logit": score, "threshold": heads[name]["threshold"], "up": direction})
        else:
            if args.head is not None:
                raise ValueError("--head applies only to --state")
            with args.states.open(encoding="utf-8") as source:
                for index, line in enumerate(source, 1):
                    try:
                        emit(predict_row(json.loads(line), heads))
                    except (TypeError, ValueError, KeyError, OverflowError) as exc:
                        raise ValueError("invalid state at line {}: {}".format(index, exc)) from exc
    except (TypeError, ValueError, KeyError, OverflowError, OSError) as exc:
        parser.exit(2, "readout error: {}\n".format(exc))


if __name__ == "__main__":
    main()
