"""Validate actual Spark image bindings and report vocabulary drift and timed denominators."""

from collections import Counter
from statistics import median
import re


from native_gate import c0_row


def check(row, view, raw, uid, nonce, reply, features, expected_mount):
    if not (raw["uid"] == uid or raw["uid"].startswith(uid + "-")) or raw["nonce"] != nonce:
        raise ValueError("unrelated physical response")
    if any(raw[k] != row[k] for k in ("arm", "row_id", "variant")):
        raise ValueError("returned row does not match the ordered input")
    ids = view["text"] if row["arm"] == "text" else view["ids"]
    if (
        reply is None
        or not reply.finished
        or reply.request_id != uid
        or len(reply.outputs) != 1
        or len(reply.outputs[0].token_ids) != 1
        or (reply.prompt_token_ids is not None and list(reply.prompt_token_ids) != ids)
        or raw["last_position"] != len(ids) - 1
    ):
        raise ValueError("incomplete or different actual prompt or generation")
    emitted = int(reply.outputs[0].token_ids[0])
    stages = Counter(x["stage"] for x in raw["stages"])
    failures = []

    def need(test, name):
        if not test:
            failures.append(name)

    for name in ("language_prefill", "vocab", "sampling"):
        need(stages[name] == 1, name + "_count")
    for t in raw["stages"]:
        need(t["host_end_ns"] >= t["host_start_ns"], "reversed_worker_clock")
    crops = view["crops"]
    is_pixel = row["arm"] == "pixel"
    is_text = row["arm"] == "text"
    for name in ("image_path", "vision_encoder", "patch_embedding", "pooling", "projection"):
        need(stages[name] > 0 if is_pixel else stages[name] == 0, name + "_execution")
    need(
        raw["valid_patches"] == ([c["valid_patches"] for c in crops] if is_pixel else []),
        "actual_valid_patches",
    )
    need(
        raw["patch_capacity"] == ([c["patch_capacity"] for c in crops] if is_pixel else []),
        "actual_patch_capacity",
    )
    expected_features = [] if is_text else features
    actual = raw["features"]
    need(len(actual) == len(expected_features), "feature_count")
    for got, source in zip(actual, expected_features):
        need(
            all(
                got[k] == source[k] for k in ("modality", "identifier", "length", "offset", "count")
            ),
            "feature_binding",
        )
        if "native_logits" in raw:
            need(got["mask"] == source["mask"], "worker_image_sentinels")
    evidence = {"emitted": emitted, "stage_counts": dict(stages), "failures": failures}
    if "native_logits" not in raw:
        return evidence
    for name in ("native_logits", "sampler_logits"):
        need(tuple(raw[name].shape) == (1, 262144), name + "_shape")
    need(int(raw["sampler_logits"].argmax()) == emitted, "sampled_first_token")
    if is_pixel:
        need(raw["pixels_sha256"] == [c["pixels_bf16_sha256"] for c in crops], "rendered_pixels")
        need(
            raw["patch_positions_sha256"] == [c["positions_sha256"] for c in crops],
            "pixel_coordinates",
        )
        need(raw["projected_sha256"] == raw["mounted_sha256"], "pixel_projection_consumed")
    else:
        need(stages["projected_h2d"] == len(crops), "projected_delivery_count")
        need(
            [t["bytes"] for t in raw["transfers"] if t["stage"] == "projected_h2d"]
            == [c["rows"] * 2816 * 2 for c in crops],
            "actual_projected_payload_bytes",
        )
        need(raw["mounted_sha256"] == expected_mount, "transferred_vector_consumed")
    wanted = [[s + 1, s + c["rows"]] for s, c in zip(view["offsets"], crops, strict=True)]
    actual_ranges = {}
    for scope in raw["attention_scopes"]:
        m = re.search(r"\.layers\.(\d+)\.", scope["name"])
        if not m:
            continue
        i = int(m.group(1))
        values = scope["ranges"]
        actual = None if values is None else [list(pair) for pair in values]
        exposed = scope["field_exposed"]
        for key in ("mm_prefix_range_tensor", "mm_prefix_query_range_tensor"):
            if key not in scope:
                continue
            tensor = scope[key]
            exposed = True
            if tensor is None:
                continue
            flat = tensor.reshape(-1, 2)
            if key == "mm_prefix_query_range_tensor":
                flat = flat[: len(ids)]
            pairs = sorted(set((int(a), int(b)) for a, b in flat.tolist() if b > a and a >= 0))
            tensor_ranges = [list(pair) for pair in pairs] or None
            if actual is not None and tensor_ranges != actual:
                need(False, "dictionary_and_kernel_ranges")
            actual = tensor_ranges
        info = (exposed, actual)
        if i in actual_ranges and actual_ranges[i] != info:
            need(False, "conflicting_attention_metadata")
        actual_ranges[i] = info
    evidence["attention_exposed_layers"] = sum(available for available, _ in actual_ranges.values())
    evidence["attention_unobserved_layers"] = []
    for i in range(30):
        available, ranges = actual_ranges.get(i, (False, None))
        if available:
            need(ranges == (None if (i + 1) % 6 == 0 else wanted), f"attention_layer_{i + 1}")
        else:
            evidence["attention_unobserved_layers"].append(i + 1)
    return evidence


def vocabulary(a, b):
    result = {}
    for name in ("native_logits", "sampler_logits"):
        try:
            result[name] = c0_row(a[name], b[name], a["emitted"], b["emitted"])
        except ValueError as exc:
            result[name] = {"passed": False, "error": str(exc)}
    return result


def parity_report(rows):
    regular = [r for r in rows if r["arm"] == "pixel"]
    baseline = [vocabulary(a, b) for j, a in enumerate(regular) for b in regular[j + 1 :]]
    transferred = []
    for row in rows:
        if row["arm"] != "pixel":
            transferred.append(
                {
                    "arm": row["arm"],
                    "row_id": row["row_id"],
                    "source_input_equal": row["embeddings_sha256"]
                    == regular[0]["embeddings_sha256"],
                    "against_ordinary": [vocabulary(x, row) for x in regular],
                }
            )
    return {
        "ordinary_pairs": baseline,
        "transfers": transferred,
        "bindings": [
            {
                "row_id": r["row_id"],
                "unobserved_layers": r["attention_unobserved_layers"],
                "failures": r["failures"],
            }
            for r in rows
        ],
    }


def refresh_summary(rows):
    groups = {}
    for row in rows:
        key = (row["variant"], row["arm"])
        groups.setdefault(key, []).append(row)

    def describe(values):
        return (
            {"n": len(values), "median_ms": median(values), "max_ms": max(values)}
            if values
            else {"n": 0}
        )

    report = []
    for (variant, arm), batch in sorted(groups.items()):
        samples = [r for r in batch if r["role"] == "measure"]
        stages = {
            "runner_prepare",
            "image_field_h2d",
            "projected_h2d",
            "patch_embedding",
            "vision_encoder",
            "pooling",
            "projection",
            "language_prefill",
            "vocab",
            "sampling",
            "image_path",
        }
        same_clock = []
        for r in samples:
            finished = [s["host_end_ns"] for s in r["stages"] if s["stage"] == "sampling"]
            if (
                len(finished) == 1
                and r.get("worker_clock") == r["client_clock"]
                and finished[0] <= r["reply_ns"]
            ):
                same_clock.append((r["reply_ns"] - finished[0]) / 1e6)
        stage_stats = {}
        for stage in sorted(stages):
            runs = [[s["gpu_ms"] for s in r["stages"] if s["stage"] == stage] for r in samples]
            # Keep missing or multi-stream measurements out of this denominator.
            usable = [
                sum(values) for values in runs if values and all(v is not None for v in values)
            ]
            stage_stats[stage] = describe(usable)
        report.append(
            {
                "variant": variant,
                "arm": arm,
                "warmup": sum(r["role"] == "warmup" for r in batch),
                "measured": len(samples),
                "source_to_reply": describe(
                    [(r["reply_ns"] - r["source_ns"]) / 1e6 for r in samples]
                ),
                "host_render": describe(
                    [(r["rendered_ns"] - r["source_ns"]) / 1e6 for r in samples]
                ),
                "engine_submit_to_reply": describe(
                    [(r["reply_ns"] - r["generate_ns"]) / 1e6 for r in samples]
                ),
                "host_sampler_return_to_reply": describe(same_clock),
                "transferred_bytes_per_request": [
                    sum(x["bytes"] for x in r["transfers"]) for r in samples
                ],
                "stage_gpu_ms": stage_stats,
            }
        )
    return report
