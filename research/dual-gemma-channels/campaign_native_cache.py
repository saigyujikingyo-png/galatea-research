"""Build campaign Cache entries from live vLLM prefills on one GPU per role."""
import asyncio
import os
import re
from contextlib import AsyncExitStack, ExitStack
from importlib import import_module
from pathlib import Path
from time import perf_counter
from uuid import uuid4

import torch

from campaign_cache import collect, json_new
from campaign_plan import DEV, REAL_SENDER, TRAIN, read
from pilot_capture import describe_row, native_session
from pilot_inputs import CHOICES, PILOT, REV, file_sha, ids_sha, inputs_identity, require
from pilot_worker import tensor_sha


BACKEND = "vllm-modelopt"
COLLECTORS = ("campaign_native_cache", "campaign_cache", "campaign_model", "pilot_capture",
              "pilot_inputs", "pilot_worker", "sender_warmup")


def validate(args, plan):
    mode = plan.get("receiver_math", {})
    require(args.action == "cache" and not args.cpu_fixture
            and plan["scope"] in ("full_26b_research", "two-step-device-smoke"),
            "native campaign cache requires a registered device plan")
    require(mode.get("expert") == "w4a4-ste" and mode.get("cache") == BACKEND
            and mode.get("language") in ("baseline", "rope", "router", "combined"),
            "unsupported campaign receiver math")
    require(read(args.plan, args.plan_sha256) == plan and args.role in ("source", "receiver")
            and args.split in ("fit", "calibration", "dev") and args.run.strip()
            and len(args.run) <= 128, "wrong native cache plan or request")
    require(plan["sender_sha256"] == REAL_SENDER and file_sha(args.sender) == REAL_SENDER
            and plan["pilot_sha256"] == PILOT and file_sha(args.pilot) == PILOT
            and file_sha(args.train) == TRAIN, "wrong signed native cache inputs")
    panel = plan["splits"][args.split]
    work = list(panel["pairs"]) + (list(panel["anchors"]) if args.role == "receiver" else [])
    require(len(work) == len(set(work)) and all(re.fullmatch(r"[0-9a-f]{24}", k) for k in work),
            "invalid or duplicate signed cache case")
    # An outstanding case is never reissued, including when it follows an unissued case.
    for key in work:
        done, pending, target = (args.out / (key + suffix) for suffix in (".done.json", ".active", ".pt"))
        require(done.exists() or not (pending.exists() or target.exists()),
                f"unsettled capture {key}; do not repeat automatically")


def native_values(prompt, fields, batch, nonce, emitted, external_uid, logical_uid, *, width=2816):
    """Validate one actual take before any part reaches the frozen sender or teacher."""
    physical = fields["batch"]["uid"]
    require(re.fullmatch(r"[0-9a-f]{32}", nonce) and external_uid.endswith("-" + nonce)
            and fields["external_uid"] == external_uid and isinstance(physical, str)
            and (physical == external_uid or re.fullmatch(re.escape(external_uid) + r"-[0-9a-f]{8}", physical)),
            "different physical request, nonce or external UID")
    row = describe_row(prompt, BACKEND, fields, batch, nonce, emitted, width=width)
    ids, logits = fields["embed_ids"], fields["native_logits"]
    require(ids.ndim == 1 and ids.dtype in (torch.int32, torch.int64) and 0 <= emitted < logits.shape[-1],
            "invalid physical ID sequence or sampled token")
    peak = fields.get("encoded_image")
    if peak is not None:
        require(peak.dtype.is_floating_point and torch.isfinite(peak).all().item(), "invalid vision output")
    require(re.fullmatch(r"[0-9a-f]{64}", fields["embeddings_sha256"]) is not None,
            "missing physical embedding digest")
    trace = {
        "backend": BACKEND, "uid": physical, "external_uid": external_uid, "logical_uid": logical_uid,
        "nonce": nonce, "kind": prompt.kind, "key": prompt.key, "pair": prompt.pair, "event": prompt.event,
        "target": prompt.target, "tokens": row["length"], "expanded_ids_sha256": row["expanded_ids_sha256"],
        "last_position": row["last_position"], "last_token": row["last_token"], "lexical_sha256": ids_sha(prompt.lexical),
        "png_sha256": prompt.png_sha256, "rgb_sha256": prompt.rgb_sha256,
        "applied_pixels": fields.get("pixels"), "image_rows": row["image_rows"],
        "patch_positions_sha256": tensor_sha(fields["patch_positions"]) if peak is not None else None,
        "projected_image_sha256": tensor_sha(peak) if peak is not None else None,
        "embeddings_sha256": fields["embeddings_sha256"],
        "hidden_rows": {str(i): list(fields[f"layer_{i}"].shape) for i in (24, 30)},
        "hidden_sha256": {str(i): tensor_sha(fields[f"layer_{i}"]) for i in (24, 30)},
        "logits_sha256": row["logits_sha256"], "logits_dtype": row["logits_dtype"], "emitted": emitted,
        "candidate_ids": row.get("candidate_ids"), "candidate_logits": row.get("candidate_logits"),
    }
    return ids[None], torch.stack([fields["layer_24"], fields["layer_30"]], dim=1), logits, trace



def check_trace(t, meta, kind, key, pair, event, target):
    uid, nonce = t["external_uid"], t["nonce"]
    require(t["backend"] == BACKEND and t["logical_uid"] == f'{meta["run"]}/{meta["split"]}/{kind}/{key}'
            and (t["kind"], t["key"], t["pair"], t["event"], t["target"]) == (kind, key, pair, event, target)
            and re.fullmatch(r"[0-9a-f]{32}", nonce) and uid.endswith("-" + nonce)
            and (t["uid"] == uid or re.fullmatch(re.escape(uid) + r"-[0-9a-f]{8}", t["uid"]))
            and t["last_position"] == t["tokens"] - 1, "misattributed native cache trace")


def check_text(t, meta, kind, key, ids):
    check_trace(t, meta, kind, key, key if kind == "question" else None, None, None)
    require(not t["image_rows"] and all(t[f] is None for f in
            ("png_sha256", "rgb_sha256", "applied_pixels", "projected_image_sha256", "patch_positions_sha256"))
            and tuple(ids.shape) == (1, t["tokens"]) and int(ids[0, -1]) == t["last_token"]
            and ids_sha(ids[0].tolist()) == t["expanded_ids_sha256"], "wrong blind native tokens or visual input")


def check_pair(source, receiver, meta):
    pid = receiver["pair"]
    seen = set()
    for i, (event, target, right, donor) in enumerate(zip(source["events"], source["targets"],
            source["source_trace"], receiver["donor_trace"], strict=True)):
        for kind, t in (("right", right), ("donor", donor)):
            check_trace(t, meta, kind, event, pid, event, target)
            require(t["uid"] not in seen and t["image_rows"] and t["projected_image_sha256"],
                    "duplicate physical request or missing native image")
            seen.add(t["uid"])
        require(all(right[k] == donor[k] for k in ("png_sha256", "rgb_sha256", "applied_pixels",
                "patch_positions_sha256")), "native sender and teacher consumed different image pixels")
        require(right["sender_wire_sha256"] == tensor_sha(source["wires"][i])
                and donor["candidate_ids"] == list(CHOICES)
                and receiver["donor_scores"][i].float().tolist() == donor["candidate_logits"],
                "wrong sender output or native donor candidate row")
        for layer_index, layer in enumerate(("24", "30")):
            require(donor["hidden_sha256"][layer] == tensor_sha(receiver["teacher_h"][i, layer_index:layer_index+1])
                    and right["hidden_rows"][layer][0] == right["tokens"], "wrong corresponding native teacher row")
    check_text(receiver["question_trace"], meta, "question", pid, receiver["ids"])
    blind = receiver["question_trace"]
    require(blind["uid"] not in seen and blind["candidate_ids"] == list(CHOICES)
            and receiver["question_scores"].float().tolist() == blind["candidate_logits"], "wrong blind question output")


def run(args, plan):
    """Normal `cache` action. bridge_campaign owns the final complete.json and its signature."""
    started = perf_counter()
    validate(args, plan)
    # The registered FP32 common sender consumes captured CPU states with one intra-op thread.
    torch.set_num_threads(1)
    for name in ("HF_HUB_OFFLINE", "TRANSFORMERS_OFFLINE"):
        os.environ[name] = "1"
    os.environ["VLLM_USE_V2_MODEL_RUNNER"] = "0"
    from transformers import AutoProcessor, __version__ as transformers_version

    data_sha = DEV if args.split == "dev" else TRAIN
    require(file_sha(args.data) == data_sha, "wrong public dataset bytes")
    evidence = {"stage": "verify_local_source", "run": args.run, "role": args.role, "split": args.split,
                "plan_sha256": args.plan_sha256, "backend": BACKEND, "successful_prefills_this_call": 0}
    try:
        verified = inputs_identity(args.model, weights=True)
        processor = AutoProcessor.from_pretrained(str(args.model), local_files_only=True, trust_remote_code=False)
        collector = {name: file_sha(Path(import_module(name).__file__)) for name in COLLECTORS}
        with asyncio.Runner() as loop, ExitStack() as cleanup:
            stack = AsyncExitStack()
            cleanup.callback(lambda: loop.run(stack.aclose()))
            capture = loop.run(stack.enter_async_context(native_session(args, evidence)))
            worker = evidence["worker"]
            require(worker["model_class"] == "Gemma4ForConditionalGeneration" and worker["packed_methods"]
                    and worker["global_sites"] == [6, 12, 18, 24, 30], "wrong executing native worker")
            args.runtime_identity = {
                "backend": BACKEND, "verified_model_files": verified, "scope": plan["scope"],
                "revision": REV, "worker": worker, "vllm": evidence["engine_version"],
                "transformers": transformers_version, "cuda_build": torch.version.cuda,
                "processor": type(processor).__name__, "sender_cpu_threads": torch.get_num_threads(),
                "v2_model_runner": False,
                "tensor_parallel_size": 1, "prefix_caching": False,
            }
            # Device-specific facts are outside the shared two-role mathematical identity.
            prop = torch.cuda.get_device_properties(0)
            free, total = torch.cuda.mem_get_info(0)
            evidence["device"] = {"name": prop.name, "uuid": str(prop.uuid) if getattr(prop, "uuid", None) else None,
                                  "total_bytes": total, "post_attach_free_bytes": free,
                                  "reserve_mib": args.reserve_mib}
            require(args.reserve_mib >= 0 and free >= args.reserve_mib * 1024**2,
                    "insufficient real free device memory after native attach")

            def observe(_net, proc, prompt, _device, logical_uid):
                def consume(fields, batch, nonce, emitted, external_uid):
                    return native_values(prompt, fields, batch, nonce, emitted, external_uid, logical_uid)
                result = loop.run(capture(proc, prompt, f"{args.run}-{args.role}-{args.split}-{prompt.kind}-{prompt.key}", consume))
                result[3]["device_uuid"] = evidence["device"]["uuid"]
                evidence["successful_prefills_this_call"] += 1
                return result

            result = collect(args, plan, None, processor, None, observe=observe, collector=collector)
        evidence["stage"] = "returned"
        panel = plan["splits"][args.split]
        planned = 2*len(panel["pairs"]) if args.role == "source" else 3*len(panel["pairs"]) + len(panel["anchors"])
        return {**result, "status": "COMPLETE", "runtime": evidence, "registered_prefills": planned,
                "all_stages_wall_seconds": perf_counter() - started}
    except BaseException as exc:
        # An earlier failure is evidence. Re-entry can only reuse independently committed work.
        json_new(args.out / f"native-incomplete-{uuid4().hex}.json", {**evidence, "error": repr(exc)})
        raise
