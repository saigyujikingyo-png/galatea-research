"""Frozen first-block diagnostic driver. Each written intent is consumed exactly once."""

import hashlib
import io
import json
from pathlib import Path
from uuid import uuid4

from PIL import Image
import torch

from diag_plan import GLOBALS, IMAGE_SHA, encoded
from native_gate import c0_row
from trace_plan import check_result, compare, plan


async def evaluate(engine, inputs, png_path, out, *, reservation, assert_live, can_start_arm=None):
    from vllm import SamplingParams

    rows = plan(inputs)
    pixels = Path(png_path).read_bytes()
    if hashlib.sha256(pixels).hexdigest() != IMAGE_SHA:
        raise ValueError("different public PNG")
    with Image.open(io.BytesIO(pixels)) as image:
        rgb = image.convert("RGB")
    out = Path(out)
    out.mkdir(exist_ok=False)
    status = {
        "outcome": None,
        "arm": None,
        "row_id": None,
        "intents": 0,
        "returned": 0,
        "completed_arms": [],
    }

    def save(name, data):
        with (out / name).open("xb") as f:
            f.write(encoded(data))

    def guard(**fields):
        result = assert_live(reservation, **fields)
        if result is not None and result is not True:
            raise ValueError("invalid synchronous admission")

    async def rpc(action, data):
        result = await engine.collective_rpc("native_trace", args=(action, data))
        if len(result) != 1:
            raise ValueError("requires exactly one physical worker")
        return result[0]

    def emit(stream, record):
        stream.write(encoded(record))
        stream.flush()

    async def one(row, stream):
        arm = row["arm"]
        rid = row["row_id"]
        guard(arm=arm, row_id=rid)
        nonce = uuid4().hex
        uid = f"native-trace-{arm}-{rid}-{nonce}"
        rec = {k: row[k] for k in ("index", "arm", "row_id", "source_id", "event")}
        rec.update(nonce=nonce, uid=uid)
        label = arm + "-" + rid
        emit(stream, {"request": label, **rec})
        status["intents"] += 1
        if await rpc("arm", rec) is not True:
            raise ValueError("worker refused requested input")
        sp = SamplingParams(
            n=1,
            max_tokens=1,
            temperature=0,
            detokenize=False,
            extra_args={"gemma_pilot": nonce, "native_kv_nonce": nonce},
        )
        prompt = {
            "prompt_token_ids": row["lex"],
            "multi_modal_data": {"image": rgb},
            "multi_modal_uuids": {"image": nonce},
            "cache_salt": nonce,
        }
        reply = None
        async for reply in engine.generate(prompt, sp, uid):
            pass
        raw = await rpc("take", {})
        with (out / (label + ".pt")).open("xb") as f:
            f.write(raw)
        result = torch.load(io.BytesIO(raw), map_location="cpu", weights_only=True)
        check_result(result, row, nonce, uid, reply)
        emit(
            stream,
            {
                "returned": label,
                **rec,
                "worker_uid": result["uid"],
                "argmax": result["argmax"],
                "sha256": hashlib.sha256(raw).hexdigest(),
            },
        )
        status["returned"] += 1
        return result

    def paired(a, b):
        info = compare(a, b)
        for name in ("native_logits", "sampler_logits"):
            try:
                info[name] = c0_row(a[name].flatten(), b[name].flatten(), a["argmax"], b["argmax"])
            except ValueError as exc:
                info[name] = {"passed": False, "error": str(exc)}
        return info

    attached = False
    try:
        guard()
        with (out / "receipts.jsonl").open("xb") as stream:
            model = await rpc("attach", {})
            attached = True
            if (
                model["model_class"] != "Gemma4ForConditionalGeneration"
                or tuple(model["global_sites"]) != GLOBALS
            ):
                raise ValueError("wrong engine identity")
            emit(stream, {"model": model})
            cold, warm = None, []
            for row in rows:
                i, arm = row["index"], row["arm"]
                status.update(arm=arm, row_id=row["row_id"])
                if i in (6, 7) and can_start_arm is not None:
                    go = can_start_arm(arm)
                    if type(go) is not bool:
                        raise ValueError("invalid stage admission")
                    if not go:
                        status["outcome"] = "boundary_stop"
                        break
                result = await one(row, stream)
                if i + 1 == len(rows) or rows[i + 1]["arm"] != arm:
                    status["completed_arms"].append(arm)
                if not result["trace"]["downstream_checked"]:
                    status["outcome"] = "numerical_stop"
                    save(
                        "downstream-failure.json",
                        {
                            "index": i,
                            "arm": arm,
                            "mismatches": result["trace"]["downstream_mismatches"],
                            "intervention_ok": result["trace"]["intervention_ok"],
                            "modified_positions": result["trace"]["modified_positions"],
                        },
                    )
                    break
                if i == 0:
                    cold = result
                if 0 < i <= 5:
                    warm.append(result)
                if i == 5:
                    save(
                        "ordinary.json",
                        {
                            "cold_against_warm": [paired(cold, x) for x in warm],
                            "within_warm": [
                                paired(a, b) for j, a in enumerate(warm) for b in warm[j + 1 :]
                            ],
                            "emissions": [cold["argmax"], *[x["argmax"] for x in warm]],
                        },
                    )
                if i >= 6:
                    save(
                        arm + ".json",
                        {
                            "downstream_checked": True,
                            "modified_positions": result["trace"]["modified_positions"],
                            "last_position": result["last_position"],
                        },
                    )
            else:
                status["outcome"] = "complete"
    except BaseException as exc:
        status.update(outcome="interrupted", error=repr(exc))
        raise
    finally:
        try:
            if attached:
                await rpc("detach", {})
        except BaseException as exc:
            status.update(outcome="interrupted", detach_error=repr(exc))
            raise
        finally:
            save("wave-status.json", status)
    return status["outcome"] in ("complete", "boundary_stop")
