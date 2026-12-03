"""Read a complete public CPU or hardware return; independently decode real single-row Q/K/V witnesses."""

import argparse
import hashlib
import io
import json
from pathlib import Path
import numpy as np
import torch


def independent(w):
    # Deliberately use per-head NumPy softmax; all supplied native key positions are present.
    q = w["q"].float().numpy()[0]
    k, v = (w[key].float().numpy() for key in ("k", "v"))
    pos = w["positions"].numpy()
    last = int(w["query_pos"].item())
    mask = pos <= last
    if w["window"] is not None:
        mask &= last - pos < w["window"]
    rows = []
    for h, query in enumerate(q):
        source = h // (len(q) // k.shape[1])
        scores = (k[mask, source] @ query) * w["scale"]
        weights = np.exp(scores - scores.max())
        rows.append((weights / weights.sum()) @ v[mask, source])
    reference = np.stack(rows)
    actual = w["partition"][0].float().numpy()
    dif = actual - reference
    norm = np.linalg.norm(reference)
    peak = np.max(np.abs(reference))
    rel = float(np.linalg.norm(dif) / norm) if norm else (0.0 if not np.any(dif) else None)
    return {
        "elements": int(dif.size),
        "relative_l2": rel,
        "max_abs": float(np.max(np.abs(dif))),
        "max_relative": float(np.max(np.abs(dif)) / peak)
        if peak
        else (0.0 if not np.any(dif) else None),
    }


def check(wave):
    ledger = [json.loads(s) for s in (wave / "receipts.jsonl").read_bytes().splitlines()]
    requests = {}
    returned = {}
    seen = set()
    samples = {}
    comparison = []
    sample_failures = []
    for r in ledger:
        if "request" in r:
            key = r["request"]
            assert key not in requests and r["nonce"] not in seen
            requests[key] = r
            seen.add(r["nonce"])
        if "returned" not in r:
            continue
        key = r["returned"]
        req = requests[key]
        assert key not in returned and all(
            req[k] == r[k] for k in ("arm", "row_id", "uid", "index", "source_id", "nonce")
        )
        raw = (wave / (key + ".pt")).read_bytes()
        assert hashlib.sha256(raw).hexdigest() == r["sha256"]
        s = torch.load(io.BytesIO(raw), weights_only=True, map_location="cpu")
        assert s["uid"] == r["worker_uid"] and s["nonce"] == req["nonce"] and s["argmax"] == r["argmax"]
        assert s["native_logits"].numel() == s["sampler_logits"].numel() == 262144
        if s["arm"] == "plain":
            if s["index"] == 0:
                base = s
            else:
                assert all(
                    s[k] == base[k]
                    for k in ("input_ids_sha256", "vision_embedding_sha256", "embeddings_sha256")
                )
                x, y = (
                    base["native_logits"].float().flatten().numpy(),
                    s["native_logits"].float().flatten().numpy(),
                )
                finite = np.isfinite(x) & np.isfinite(y)
                diff = x[finite].astype(np.float64) - y[finite].astype(np.float64)
                comparison.append(
                    {
                        "row_id": r["row_id"],
                        "rms": float(np.sqrt(np.mean(diff * diff))),
                        "same_first": base["argmax"] == s["argmax"],
                    }
                )
        for d, w in s["witness"].items():
            z = independent(w)
            samples[f"{s['arm']}/L{d}"] = z
            if (
                z["relative_l2"] is None
                or z["max_relative"] is None
                or z["relative_l2"] > 1 / 256
                or z["max_relative"] > 1 / 64
            ):
                sample_failures.append(f"{s['arm']}/L{d}")
        returned[key] = r
    status = json.loads((wave / "wave-status.json").read_bytes())
    assert status["intents"] == len(requests) and status["returned"] == len(returned)
    return {
        "intents": len(requests),
        "returned": len(returned),
        "status": status["outcome"],
        "native_repeats": comparison,
        "unanswered": sorted(set(requests) - set(returned)),
        "witnesses": samples,
        "witness_math_failures": sample_failures,
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("wave", type=Path)
    a = p.parse_args()
    print(json.dumps(check(a.wave), sort_keys=True, ensure_ascii=False, allow_nan=False))
