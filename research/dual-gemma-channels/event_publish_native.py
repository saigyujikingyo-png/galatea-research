"""One pinned Gemma source engine for event-only, per-token L24/L30 shard capture."""
import asyncio
import os
import re
from contextlib import ExitStack, asynccontextmanager
from pathlib import Path
from types import SimpleNamespace
from uuid import uuid4

import torch

from campaign_cache import read_image, render
from campaign_native_cache import BACKEND, check_trace
from pilot_capture import GLOBAL, native_session, save_row, write_json
from pilot_inputs import IMAGE, REV, ids_sha, inputs_identity, require, sha
from pilot_worker import tensor_sha


def _right_prompt(tokenizer, raw_pair, member, archive, old, run):
    members, pair = raw_pair["members"], raw_pair["pair"]
    require(type(member) is int and member in (0, 1) and len(members) == 2
            and len({m["event"] for m in members}) == 2
            and sorted(m["target"] for m in members) == [0, 1], "invalid physical pair")
    source = members[member]
    event = source["event"]
    require(re.fullmatch(r"[0-9a-f]{24}", event) and re.fullmatch(r"[0-9a-f]{24}", pair),
            "invalid event or pair ID")
    origin, split, kind, key = old["logical_uid"].rsplit("/", 3)
    require(origin and origin != run and split in ("fit", "calibration", "dev")
            and (kind, key) == ("right", event), "wrong original logical request or reused run")
    check_trace(old, {"run": origin, "split": split}, "right", event, pair, event, source["target"])
    require(old["external_uid"].endswith(f"-right-{event}-{old['nonce']}")
            and old["applied_pixels"] and old["image_rows"]
            and (old["png_sha256"], old["rgb_sha256"]) == (source["png_sha256"], source["pixel_sha256"])
            and all(old["hidden_rows"][k] == [old["tokens"], 2816] for k in ("24", "30")),
            "wrong original source request, image or hidden shape")
    image = read_image(archive, source)
    prompt = render(tokenizer, "right", source["history"], event, source, image, pair)
    require(prompt.lexical.count(IMAGE) == 1 and ids_sha(prompt.lexical) == old["lexical_sha256"],
            "original event text or template differs")
    return prompt


def _check_prepared(batch, old):
    """Check the official processor output before the native session arms its request."""
    ids = batch["input_ids"][0]
    require(len(ids) == old["tokens"] and ids_sha(ids.tolist()) == old["expanded_ids_sha256"]
            and int(ids[-1]) == old["last_token"] and (ids == IMAGE).nonzero().flatten().tolist() == old["image_rows"],
            "original physical token IDs, image rows or endpoint differ")
    pixels = batch["pixel_values"].reshape(-1, batch["pixel_values"].shape[-1])
    expected = old["applied_pixels"]
    dtype = {"torch.float32": torch.float32, "torch.float16": torch.float16, "torch.bfloat16": torch.bfloat16}
    require(expected["dtype"] in dtype and list(pixels.shape) == expected["shape"]
            and tensor_sha(pixels.to(dtype[expected["dtype"]])) == expected["sha256"]
            and tensor_sha(batch["image_position_ids"].reshape(-1, 2)) == old["patch_positions_sha256"],
            "original processor pixels or patch positions differ")


def _check_returned(prompt, old, run, fields, nonce, external_uid):
    """Bind the on-worker data to the requested event before publishing its PT."""
    uid = fields["batch"]["uid"]
    require(re.fullmatch(r"[0-9a-f]{32}", nonce)
            and external_uid == f"{run}-source-right-{prompt.event}-{nonce}"
            and fields["external_uid"] == external_uid
            and (uid == external_uid or re.fullmatch(re.escape(external_uid) + r"-[0-9a-f]{8}", uid))
            and uid != old["uid"], "wrong physical return or reused UID")
    ids = fields["embed_ids"]
    require(ids.dtype in (torch.int32, torch.int64) and ids.shape == (old["tokens"],)
            and ids_sha(ids.tolist()) == old["expanded_ids_sha256"] and int(ids[-1]) == old["last_token"]
            and int(fields["position_ids"][-1]) == old["last_position"], "different physically consumed token stream")
    require(fields["position_ids"].dtype in (torch.int32, torch.int64)
            and fields["sampled_hidden"].shape == (1, 2816)
            and all(fields[f"raw_kv_{depth}"].shape == (len(ids), 1024) for depth in GLOBAL),
            "unsupported native row layout")
    require(fields["pixels"] == old["applied_pixels"]
            and tensor_sha(fields["patch_positions"]) == old["patch_positions_sha256"],
            "different physically consumed pixels or patch positions")


def _device(expected_uuid):
    def normalized(value):
        return str(value).lower().removeprefix("gpu-")
    require(re.fullmatch(r"[0-9a-f]{8}(?:-[0-9a-f]{4}){3}-[0-9a-f]{12}", normalized(expected_uuid))
            and torch.cuda.is_available() and torch.cuda.device_count() == 1,
            "a registered GPU UUID and exactly one visible CUDA device are required")
    prop = torch.cuda.get_device_properties(0)
    require(normalized(prop.uuid) == normalized(expected_uuid), "visible GPU UUID differs from registered hardware")
    return {"name": prop.name, "uuid": str(prop.uuid), "sm": [prop.major, prop.minor],
            "torch": str(torch.__version__), "total_bytes": prop.total_memory}


@asynccontextmanager
async def source_session(model: Path, run: str, out: Path, expected_uuid: str):
    """Yield (take, runtime). Each take returns (input_record, pilot row); out= selects a shard.

    Caller authenticates the raw split and original source-cache bytes, then passes
    the corresponding physical member's source_trace. It owns durable dispatch and
    recovery. The session root retains incomplete native returns and failure reports.
    """
    require(isinstance(run, str) and run == run.strip() and 0 < len(run) <= 128, "invalid run ID")
    session_root = Path(out)
    session_root.mkdir(parents=True, exist_ok=True)
    model = Path(model).resolve(strict=True)
    runtime = {"revision": REV, "role": "source", "backend": BACKEND,
               "run": run, "stage": "verify_local_source"}
    args = SimpleNamespace(model=model, run=run, role="source", out=session_root)
    seen = set()
    lock = asyncio.Lock()
    with ExitStack() as restore:
        for key, value in {"HF_HUB_OFFLINE": "1", "TRANSFORMERS_OFFLINE": "1", "VLLM_USE_V2_MODEL_RUNNER": "0"}.items():
            if key in os.environ:
                restore.callback(os.environ.__setitem__, key, os.environ[key])
            else:
                restore.callback(os.environ.pop, key, None)
            os.environ[key] = value
        try:
            from transformers import AutoProcessor, __version__ as transformers_version

            runtime["device"] = _device(expected_uuid)
            runtime["verified_model_files"] = inputs_identity(model, weights=True)
            proc = AutoProcessor.from_pretrained(str(model), local_files_only=True, trust_remote_code=False)
            runtime.update(processor=type(proc).__name__, transformers=transformers_version,
                           cuda_build=torch.version.cuda, stage="native_runtime_check")
            async with native_session(args, runtime) as capture:
                worker, device = runtime["worker"], runtime["device"]
                require(worker["model_class"] == "Gemma4ForConditionalGeneration" and worker["packed_methods"]
                        and worker["global_sites"] == list(GLOBAL) and worker["gpu"] == device["name"]
                        and worker["device_capability"] == device["sm"] and worker["torch"] == device["torch"],
                        "different native worker identity")
                active = True

                async def take(raw_pair, member, archive, old_trace, *, out=None):
                    async with lock:
                        require(active and "active_request" not in runtime, "closed or unresolved native session")
                        root = session_root if out is None else Path(out)
                        root.mkdir(parents=True, exist_ok=True)
                        prompt = _right_prompt(proc.tokenizer, raw_pair, member, archive, old_trace, run)
                        event = prompt.event
                        require(event not in seen and not (root / f"right-{event}.pt").exists(),
                                "event already attempted or output exists")
                        seen.add(event)

                        # native_session calls this once via cpu_prepare, before arm/generate.
                        def prepare(**kwargs):
                            batch = proc(**kwargs)
                            _check_prepared(batch, old_trace)
                            return batch

                        def consume(fields, batch, nonce, emitted, external_uid):
                            _check_returned(prompt, old_trace, run, fields, nonce, external_uid)
                            row = save_row(root, prompt, BACKEND, fields, batch, nonce, emitted)
                            record = {"pair": prompt.pair, "member": member, "event": event, "kind": "right",
                                      "original_uid": old_trace["uid"], "original_tokens": old_trace["tokens"],
                                      "rendered_tokens": row["length"], "lexical_ids_sha256": row["lexical_ids_sha256"],
                                      "expanded_ids_sha256": row["expanded_ids_sha256"], "png_sha256": row["png_sha256"],
                                      "pixel_sha256": row["rgb_sha256"],
                                      "history_utf8_sha256": sha(raw_pair["members"][member]["history"].encode("utf-8")),
                                      "rendered_sha256": sha(prompt.rendered.encode("utf-8"))}
                            return record, row

                        return await capture(prepare, prompt, f"{run}-source-right-{event}", consume)

                try:
                    yield take, runtime
                finally:
                    active = False
                    # A caller can leave its context while an already-dispatched take finishes.
                    async with lock:
                        pass
            runtime["stage"] = "returned"
        except BaseException as exc:
            write_json(session_root / f"native-incomplete-{uuid4().hex}.json",
                       {**runtime, "error": repr(exc), "attempted_events_in_session": len(seen)})
            raise
