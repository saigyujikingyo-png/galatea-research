"""Physical driver for the repeat-first, one-forward attention diagnostic."""

import hashlib
import io
from pathlib import Path
from uuid import uuid4

from PIL import Image
import torch
from diag_plan import DEPTHS, GLOBALS, IMAGE_SHA, decision, encoded, plan
from native_gate import c0_row


def checked_return(s, row, nonce, uid, response):
    if (
        response is None
        or not response.finished
        or response.request_id != uid
        or len(response.outputs) != 1
        or s["nonce"] != nonce
        or not (s["uid"] == uid or s["uid"].startswith(uid + "-"))
        or any(s[k] != row[k] for k in ("arm", "row_id", "source_id", "index", "event"))
        or list(response.outputs[0].token_ids) != [s["argmax"]]
        or s["last_position"] != len(row["ids"]) - 1
    ):
        raise ValueError("incorrect request identity, token, or return")
    for field in ("native_logits", "sampler_logits"):
        t = s[field].reshape(-1)
        if t.numel() != 262144 or torch.isnan(t).any() or torch.isposinf(t).any():
            raise ValueError("invalid complete vocabulary")
    if s["argmax"] != int(s["sampler_logits"].argmax()):
        raise ValueError("recorded token differs from sampler")
    local_layers = DEPTHS if row["arm"] == "all_local" else GLOBALS if row["index"] >= 10 else ()
    expected = {
        "kv_hash": DEPTHS,
        "block_hash": DEPTHS,
        "local": local_layers,
        "kv_diffs": local_layers,
        "witness": ((1, 6) if row["arm"] == "all_local" else (6,) if local_layers else ()),
        "calibration": DEPTHS if row["index"] in (0, 1) else (),
        "repeat_kv": GLOBALS if row["index"] in range(1, 6) else (),
    }
    if any(set(s[k]) != set(v) for k, v in expected.items()):
        raise ValueError("incomplete diagnostic layer record")
    for d in local_layers:
        n = (len(row["ids"]) - row["end"]) * 16 * (512 if d in GLOBALS else 256)
        metrics = s["local"][d]
        if any(metrics[k]["elements"] != n for k in ("same_donor_dense", "partition_vs_native")):
            raise ValueError("wrong local check denominator")
        if row["arm"] == "wrong_local" and metrics["wrong_vs_intended"]["elements"] != n:
            raise ValueError("wrong negative control denominator")
        for field in ("K", "V"):
            diff = s["kv_diffs"][d]
            if (
                (diff["start"], diff["end"]) != (row["start"], row["end"])
                or diff[field]["elements"]
                != (row["end"] - row["start"]) * (1024 if d in GLOBALS else 2048)
                or (row["arm"] == "self_local" and diff[field]["unequal"] != 0)
            ):
                raise ValueError("incorrect comparison range or self donor")
    for d, tensors in s["witness"].items():
        kv, width = (2, 512) if d in GLOBALS else (8, 256)
        n = len(row["ids"])
        if (
            any(tensors[k].shape != (1, 16, width) for k in ("q", "partition", "native"))
            or any(tensors[k].shape != (n, kv, width) for k in ("k", "v"))
            or any(tensors[k].dtype != torch.bfloat16 for k in ("q", "k", "v", "native", "partition"))
            or tensors["positions"].tolist() != list(range(n))
            or tensors["query_pos"].tolist() != [n - 1]
            or tensors["scale"] != 1.0
            or tensors["window"] != (None if d in GLOBALS else 1024)
        ):
            raise ValueError("wrong real Q/K/V witness")


def repeat_comparison(stock, trial):
    result = {}
    for field in ("native_logits", "sampler_logits"):
        a = stock[field].float().flatten()
        b = trial[field].float().flatten()
        try:
            v = c0_row(a, b, stock["argmax"], trial["argmax"])
        except ValueError as exc:
            v = {"passed": False, "error": str(exc), "same_emission": stock["argmax"] == trial["argmax"]}
        common = a.isfinite() & b.isfinite()
        delta = a[common] - b[common]
        v["shared_finite"] = int(common.sum())
        v["centered_rms"] = (
            float((delta - delta.mean()).square().mean().sqrt()) if delta.numel() else None
        )
        result[field] = v
    for field in ("kv_hash", "block_hash"):
        result["first_changed_" + field] = next(
            (d for d in DEPTHS if stock[field][d] != trial[field][d]), None
        )
    return result


async def evaluate(engine, inputs, png_path, out, *, reservation, assert_live, can_start_arm=None):
    from vllm import SamplingParams

    rows = plan(inputs)
    png = Path(png_path).read_bytes()
    if hashlib.sha256(png).hexdigest() != IMAGE_SHA:
        raise ValueError("different signed optical input")
    with Image.open(io.BytesIO(png)) as src:
        img = src.convert("RGB")
    out = Path(out)
    out.mkdir(exist_ok=False)
    status = {
        "outcome": None,
        "arm": None,
        "row_id": None,
        "intents": 0,
        "returned": 0,
        "repeat_stable": None,
        "local_pass": None,
        "all_local_pass": None,
        "completed_arms": [],
    }

    def save(name, obj):
        with (out / name).open("xb") as f:
            f.write(encoded(obj))

    async def rpc(action, obj):
        result = await engine.collective_rpc("native_diag", args=(action, obj))
        if len(result) != 1:
            raise ValueError("one TP1 worker required")
        return result[0]

    def guard(**kw):
        check = assert_live(reservation, **kw)
        if check is not None and check is not True:
            raise ValueError("guard must synchronously admit or raise")

    def write(f, record):
        f.write(encoded(record))
        f.flush()

    async def one(row, f):
        arm, rid = row["arm"], row["row_id"]
        guard(arm=arm, row_id=rid)
        nonce = uuid4().hex
        name = arm + "-" + rid
        uid = "native-diag-" + name + "-" + nonce
        rec = {k: row[k] for k in ("arm", "row_id", "source_id", "index", "event")}
        rec.update(uid=uid, nonce=nonce)
        write(f, {"request": name, **rec})
        status["intents"] += 1
        if await rpc("arm", rec) is not True:
            raise ValueError("worker did not arm")
        sp = SamplingParams(
            n=1,
            max_tokens=1,
            temperature=0,
            detokenize=False,
            extra_args={"gemma_pilot": nonce, "native_kv_nonce": nonce},
        )
        prompt = {
            "prompt_token_ids": row["lex"],
            "multi_modal_data": {"image": img},
            "multi_modal_uuids": {"image": nonce},
            "cache_salt": nonce,
        }
        response = None
        async for response in engine.generate(prompt, sp, uid):
            pass
        raw = await rpc("take", {})
        with (out / (name + ".pt")).open("xb") as target:
            target.write(raw)
        s = torch.load(io.BytesIO(raw), map_location="cpu", weights_only=True)
        checked_return(s, row, nonce, uid, response)
        write(
            f,
            {
                "returned": name,
                **rec,
                "worker_uid": s["uid"],
                "argmax": s["argmax"],
                "sha256": hashlib.sha256(raw).hexdigest(),
            },
        )
        status["returned"] += 1
        return s

    async def run(f):
        base = None
        calibration = {}
        repeats = []
        link = {}
        groups = {}
        checks = {}
        sensitivity = {}
        for row in rows:
            arm, idx = row["arm"], row["index"]
            status.update(arm=arm, row_id=row["row_id"])
            if idx in (6, 10, 13) and can_start_arm is not None:
                allowed = can_start_arm(arm)
                if type(allowed) is not bool:
                    raise ValueError("nonboolean stage admission")
                if not allowed:
                    return "boundary_stop"
            s = await one(row, f)
            if idx + 1 == len(rows) or rows[idx + 1]["arm"] != arm:
                status["completed_arms"].append(arm)
            if idx == 0:
                base = s
            if idx in (0, 1):
                for d, ref in s["calibration"].items():
                    old = calibration.get(d)
                    if old is None:
                        calibration[d] = dict(ref)
                    else:
                        for field in ("rel_l2", "max_relative"):
                            a, b = old[field], ref[field]
                            old[field] = None if a is None or b is None else max(a, b)
            if idx in range(1, 6):
                if any(
                    s[k] != base[k]
                    for k in (
                        "vision_embedding_sha256",
                        "input_ids_sha256",
                        "embeddings_sha256",
                        "last_position",
                    )
                ):
                    raise ValueError("ordinary repeat inputs differ from stock")
                repeats.append(repeat_comparison(base, s))
            if idx == 5:
                status["repeat_stable"] = all(
                    r[field]["passed"] for r in repeats for field in ("native_logits", "sampler_logits")
                )
                save(
                    "repeat.json",
                    {
                        "trials": 6,
                        "paired_to_first": 5,
                        "cross_request_gate_pass": status["repeat_stable"],
                        "rows": repeats,
                        "calibration": calibration,
                    },
                )
            if idx in (0, 6, 7, 8, 9):
                if arm in ("plain", "capture_match") and arm not in groups:
                    groups[arm] = s["kv_hash"]
                for group, h in groups.items():
                    link[f"{idx:02d}_vs_{group}"] = {d: h[d] == s["kv_hash"][d] for d in DEPTHS}
            if idx == 9:
                save("prefix.json", {"span": [4, 389], "paired_kv_hash_equal": link})
            if idx >= 10:
                checks[arm] = decision(arm, s["local"], calibration)
                if arm == "wrong_local":
                    for d, test in s["local"].items():
                        effect = test["wrong_vs_intended"]["rel_l2"]
                        noise = test["same_donor_dense"]["rel_l2"]
                        sensitivity[d] = (
                            effect is not None and noise is not None and effect > max(1 / 256, 4 * noise)
                        )
            if idx == 12:
                status["local_pass"] = all(
                    v["passed"] for levels in checks.values() for v in levels.values()
                )
                save(
                    "local.json",
                    {
                        "pass": status["local_pass"],
                        "layers": checks,
                        "wrong_detected": sensitivity,
                        "wrong_detected_any": any(sensitivity.values()),
                    },
                )
                if not status["local_pass"]:
                    return "numerical_stop"
            if idx == 13:
                status["all_local_pass"] = all(v["passed"] for v in checks[arm].values())
                save("all-local.json", {"pass": status["all_local_pass"], "layers": checks[arm]})
                if not status["all_local_pass"]:
                    return "numerical_stop"
        return "complete"

    attached = False
    try:
        guard()
        with (out / "receipts.jsonl").open("xb") as f:
            ident = await rpc("attach", {})
            attached = True
            if ident["model_class"] != "Gemma4ForConditionalGeneration" or list(
                ident["global_sites"]
            ) != list(GLOBALS):
                raise ValueError("different frozen model or global layers")
            write(f, {"model": ident})
            status["outcome"] = await run(f)
    except BaseException as exc:
        status["outcome"] = "interrupted"
        status["error"] = repr(exc)
        raise
    finally:
        try:
            if attached:
                await rpc("detach", {})
        except BaseException as exc:
            status["detach_error"] = repr(exc)
            if status["outcome"] != "interrupted":
                status["outcome"] = "interrupted"
                raise
        finally:
            save("wave-status.json", status)
    return status["outcome"] in ("complete", "boundary_stop")
