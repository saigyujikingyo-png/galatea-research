"""Exact offline cost of synthetic decision JSON; no production decoder or model call."""
from __future__ import annotations
import argparse
from copy import deepcopy
import hashlib
import importlib.metadata
import json
from pathlib import Path

ORDER = ("THINK", "RECALL", "SPEAK", "ASK", "ACT", "REST", "SILENT")
TOKENIZER_SHA256 = "d0432ad8b1c2984a2e2dca82e1933e3fd5628df6e95c51fba4c3ee9950dce299"


def vector_form(original):
    return {"version": 6, "z": [original["z"][k] for k in ORDER],
            "payloads": deepcopy(original["payloads"])}


def named_form(candidate):
    return {"version": 5, "z": dict(zip(ORDER, candidate["z"], strict=True)),
            "payloads": deepcopy(candidate["payloads"])}


def fixtures():
    payloads = [
        ("speak-zh", "SPEAK", {"mode": "SAY", "say": "我看见桌上有一只蓝色杯子。"}),
        ("speak-en", "SPEAK", {"mode": "SAY", "say": "I can see a blue cup on the table."}),
        ("speak-ja", "SPEAK", {"mode": "SAY", "say": "机の上に青いカップが見えます。"}),
        ("write", "SPEAK", {"mode": "WRITE", "write": "Synthetic note: the marker moved left."}),
        ("both", "SPEAK", {"mode": "BOTH", "say": "I will write that down.", "write": "Synthetic observation."}),
        ("ask", "ASK", {"mode": "SAY", "say": "Which marker do you mean?", "purpose": "clarify_input"}),
        ("think", "THINK", {"note": "Compare the two synthetic observations before choosing."}),
        ("recall", "RECALL", {"query": "blue cup"}),
        ("read", "ACT", {"action": "READ", "item": "item-1"}),
        ("retain", "ACT", {"action": "RETAIN_COMMITMENT", "selectedId": "activity-1"}),
        ("rest", "REST", None), ("silent", "SILENT", None),
    ]
    result = []
    for profile, values in (("integer", [-1, 0, 1, 2, -2, 3, -3]),
                            ("fractional", [-.125, .25, 1.375, 2.125, -2.25, 3.125, -3.25])):
        for name, choice, payload in payloads:
            scores = dict(zip(ORDER, values, strict=True))
            scores[choice] = 4 if profile == "integer" else 3.875
            result.append({"case": f"{profile}/{name}", "decision": {
                "version": 5, "z": scores,
                "payloads": {} if payload is None else {choice: payload}}})
    return result


def json_text(value):
    return json.dumps(value, ensure_ascii=False, separators=(",", ":"), allow_nan=False)


def run(tokenizer_path, output):
    raw = tokenizer_path.read_bytes()
    actual = hashlib.sha256(raw).hexdigest()
    if actual != TOKENIZER_SHA256:
        raise ValueError("not the pinned official tokenizer")
    from tokenizers import Tokenizer
    tokenizer = Tokenizer.from_str(raw.decode("utf-8"))
    if tokenizer.truncation is not None or tokenizer.padding is not None:
        raise ValueError("tokenizer changes sequence length")
    samples, rows = fixtures(), []
    for sample in samples:
        original = sample["decision"]
        vector = vector_form(original)
        assert named_form(vector) == original
        a, b = json_text(original), json_text(vector)
        n, m = (len(tokenizer.encode(s, add_special_tokens=False).ids) for s in (a, b))
        rows.append({"case": sample["case"], "named_json": a, "vector_json": b,
                     "named_tokens": n, "vector_tokens": m, "tokens_saved": n-m,
                     "relative_reduction": (n-m)/n, "roundtrip_semantics_equal": True})
    report = {"scope": "serialized JSON token cost only; not sampled completion usage, latency or model behavior",
              "tokenizer_sha256": actual, "tokenizers_version": importlib.metadata.version("tokenizers"),
              "samples_sha256": hashlib.sha256(json_text(samples).encode()).hexdigest(),
              "vector_option_order": ORDER, "rows": rows,
              "named_total_tokens": sum(r["named_tokens"] for r in rows),
              "vector_total_tokens": sum(r["vector_tokens"] for r in rows),
              "enabled_in_host": False, "model_calls": 0,
              "remaining": ["strict proposed codec and schema", "actual model format adherence",
                            "same-model latency/behavior comparison", "explicit integration review"]}
    with output.open("x", encoding="utf-8") as f:
        json.dump(report, f, ensure_ascii=False, indent=2, allow_nan=False)
        f.write("\n")
    print(json.dumps({k: report[k] for k in ("scope", "named_total_tokens", "vector_total_tokens", "model_calls")}))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--tokenizer", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    run(args.tokenizer, args.output)
