"""Two separate device books share the same one-shot, TP1 image observation program."""

import hashlib
import io
import json
from pathlib import Path
import time
from uuid import uuid4

from safetensors.torch import load_file
import torch

from projected_input import Crop, ImagePlacement, ProjectionProfile, rendered_image_request
from vision_book import encoded, public_frames
from vision_verify import check, parity_report, refresh_summary
from vision_worker import clock_domain, digest


def device_material(inputs, root):
    spec = json.loads((root / "VISION-DEVICE.json").read_bytes())
    sign = hashlib.sha256(encoded(inputs)).hexdigest()
    if (
        sign != spec["book_sha256"]
        or inputs["kind"] != spec["kind"]
        or inputs["order"] != spec["order"]
    ):
        raise ValueError("different registered device book or request sequence")
    profile = ProjectionProfile(**spec["profile"])
    edge = []
    for item in spec.get("edge", []):
        path = root / item["file"]
        if hashlib.sha256(path.read_bytes()).hexdigest() != spec["files"][item["file"]]["sha256"]:
            raise ValueError("edge safetensors differs from frozen file")
        tensor = load_file(path, device="cpu")["embedding"]
        if digest(tensor) != item["payload_sha256"]:
            raise ValueError("edge frame differs from its original projection")
        edge.append(tensor)
    return sign, profile, edge


def prepare(engine, row, view, frames, profile, edge, refs, nonce):
    arm = row["arm"]
    crops = view["crops"]
    if arm in ("pixel", "text"):
        from vllm.renderers.inputs.preprocess import parse_model_prompt

        prompt = {
            "cache_salt": nonce,
            "prompt_token_ids": view["text"] if arm == "text" else view["lex"],
        }
        if arm == "pixel":
            prompt.update(
                multi_modal_data={"image": [img for _, img in frames[: len(crops)]]},
                multi_modal_uuids={"image": [f"{nonce}-{j}" for j in range(len(crops))]},
                mm_processor_kwargs={"max_soft_tokens": view["budget"]},
            )
        parsed = parse_model_prompt(engine.model_config, prompt)
        (typed,) = engine.renderer.render_cmpl(
            [parsed], engine.renderer.default_cmpl_tok_params, skip_mm_cache=True
        )
        return typed, []
    tensors = refs[row["variant"]]["projections"] if arm == "local" else edge[: len(crops)]
    ids = view["ids"]
    placements = []
    data = []
    actual = []
    for offset, meta, tensor, (source, img) in zip(
        view["offsets"], crops, tensors, frames[: len(crops)], strict=True
    ):
        if source != meta["source"] or img.size != (meta["width"], meta["height"]):
            raise ValueError("unregistered source image or crop order")
        checksum = digest(tensor)
        actual.append(checksum)
        data.append((Crop(source, img.width, img.height, view["budget"], checksum), tensor))
        placements.append(ImagePlacement(offset, source))
    typed = rendered_image_request(
        prompt_token_ids=ids,
        placements=placements,
        expected=profile,
        received=profile,
        scope="public-edge-vision/" + nonce,
        event_version="r02-public-frame/1",
        crops=data,
    )
    return typed, actual


def bound_features(prompt, view, arm):
    expected = view["text"] if arm == "text" else view["ids"]
    if list(prompt["prompt_token_ids"]) != expected:
        raise ValueError("renderer expanded a different registered input")
    if arm == "text":
        if prompt["type"] != "token":
            raise ValueError("text control entered a multimodal path")
        return []
    kind = "image" if arm == "pixel" else "prompt_embeds"
    hashes = prompt["mm_hashes"]
    if list(hashes) != [kind] or len(set(hashes[kind])) != len(view["crops"]):
        raise ValueError("unexpected number or modality of image cache keys")
    out = []
    for h, r, s, c in zip(
        hashes[kind], prompt["mm_placeholders"][kind], view["offsets"], view["crops"], strict=True
    ):
        mask = [False] + [True] * c["rows"] + [False]
        if (
            r.offset != s
            or r.length != len(mask)
            or r.is_embed is None
            or r.is_embed.tolist() != mask
        ):
            raise ValueError("renderer registered a different sentinel or image span")
        out.append(
            {
                "modality": kind,
                "identifier": h,
                "offset": s,
                "length": len(mask),
                "count": c["rows"],
                "mask": mask,
            }
        )
    return out


async def evaluate(engine, inputs, png_path, out, *, reservation, assert_live, can_start_arm=None):
    from vllm import SamplingParams

    root = Path(__file__).parent
    book_sha, profile, edge = device_material(inputs, root)
    frames = public_frames(png_path)
    kind = inputs["kind"]
    out = Path(out)
    out.mkdir(exist_ok=False)
    status = {
        "outcome": None,
        "kind": kind,
        "intents": 0,
        "submitted": 0,
        "engine_replies": 0,
        "received_blobs": 0,
        "returned": 0,
        "row_id": None,
    }
    refs, results = {}, []
    client_clock = clock_domain()

    def save(name, obj):
        with (out / name).open("xb") as stream:
            stream.write(encoded(obj))

    def emit(file, obj):
        file.write(encoded(obj))
        file.flush()

    def guard(**fields):
        accepted = assert_live(reservation, **fields)
        if accepted is not None and accepted is not True:
            raise ValueError("synchronous lease guard refused the request")

    async def rpc(action, data):
        xs = await engine.collective_rpc("gemma_vision", args=(action, data))
        if len(xs) != 1:
            raise ValueError("requires a single GPU worker")
        return xs[0]

    attached = False
    try:
        guard()
        with (out / "receipts.jsonl").open("xb") as notes:
            identity = await rpc("attach", {"kind": kind, "book_sha256": book_sha})
            attached = True
            if (
                identity["model"] != "Gemma4ForConditionalGeneration"
                or identity["book_sha256"] != book_sha
            ):
                raise ValueError("wrong model or book")
            emit(notes, {"worker": identity})
            for row in inputs["order"]:
                i, arm, rid = row["index"], row["arm"], row["row_id"]
                view = inputs["variants"][row["variant"]]
                status["row_id"] = rid
                if i and i % 6 == 0 and can_start_arm is not None:
                    go = can_start_arm(rid)
                    if type(go) is not bool:
                        raise ValueError("invalid whole-group admission")
                    if not go:
                        status["outcome"] = "boundary_stop"
                        break
                guard(arm=arm, row_id=rid)
                nonce = uuid4().hex
                uid = f"edge-vision-{rid}-{nonce}"
                ticket = {**row, "nonce": nonce, "uid": uid}
                emit(notes, {"intent": ticket})
                status["intents"] += 1
                if await rpc("arm", ticket) is not True:
                    raise ValueError("worker failed to arm")
                params = SamplingParams(
                    n=1,
                    max_tokens=1,
                    temperature=0,
                    detokenize=False,
                    extra_args={"vision_nonce": nonce},
                )
                source_ns = time.monotonic_ns()
                typed, expected_mount = prepare(
                    engine, row, view, frames, profile, edge, refs, nonce
                )
                rendered_ns = time.monotonic_ns()
                features = bound_features(typed, view, arm)
                emit(notes, {"submit": rid, "uid": uid, "nonce": nonce})
                status["submitted"] += 1
                generate_ns = time.monotonic_ns()
                reply = None
                async for reply in engine.generate(typed, params, uid):
                    pass
                reply_ns = time.monotonic_ns()
                if reply is not None:
                    status["engine_replies"] += 1
                    emit(
                        notes,
                        {
                            "reply": rid,
                            "external_request_id": reply.request_id,
                            "finished": reply.finished,
                            "tokens": [list(v.token_ids) for v in reply.outputs],
                            "ack_ns": reply_ns,
                        },
                    )
                blob = await rpc("take", {})
                with (out / (rid + ".pt")).open("xb") as file:
                    file.write(blob)
                blob_sha = hashlib.sha256(blob).hexdigest()
                status["received_blobs"] += 1
                emit(notes, {"raw": rid, "bytes": len(blob), "sha256": blob_sha})
                raw = torch.load(io.BytesIO(blob), map_location="cpu", weights_only=True)
                evidence = check(row, view, raw, uid, nonce, reply, features, expected_mount)
                if (
                    arm == "local"
                    and raw["embeddings_sha256"] != refs[row["variant"]]["embeddings_sha256"]
                ):
                    evidence["failures"].append("same_device_full_input")
                record = {
                    "returned": rid,
                    "worker_uid": raw["uid"],
                    "nonce": nonce,
                    "raw_sha256": blob_sha,
                    "source_ns": source_ns,
                    "client_clock": client_clock,
                    "rendered_ns": rendered_ns,
                    "generate_ns": generate_ns,
                    "reply_ns": reply_ns,
                    **evidence,
                }
                emit(notes, record)
                status["returned"] += 1
                completed = {**row, **raw, **record}
                results.append(completed)
                if evidence["failures"]:
                    status["outcome"] = "evidence_stop"
                    save("observed-failure.json", {"row_id": rid, "failures": evidence["failures"]})
                    break
                if row["role"] == "reference":
                    refs[row["variant"]] = completed
            else:
                status["outcome"] = "complete"
            if kind == "parity":
                summary = {
                    v: parity_report([x for x in results if x["variant"] == v]) for v in refs
                }
            else:
                summary = refresh_summary(results)
            save("measures.json", summary)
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
