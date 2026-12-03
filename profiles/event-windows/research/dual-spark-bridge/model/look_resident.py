"""Start the right-hand TP1 resident for two projections from a Core-admitted LOOK."""

import asyncio
from dataclasses import replace

from .live_look import canonical, digest
from .payload import require


def engine_options(base):
    """Derive only the two-crop input configuration from the qualified engine options."""
    require(base["tensor_parallel_size"] == 1 and base["max_model_len"] == 1024
            and base["worker_extension_cls"] == "model.worker.DuplexWorker", "unexpected B engine base")
    return dict(base, enable_prompt_embeds=True, mm_processor_device="cpu",
                limit_mm_per_prompt={"image":{"count":2,"width":224,"height":224}, "video":0, "audio":0})


def checked_profile(business):
    from station.context import valid_live_budgets

    task = business.ctx.issue["live_look"]
    options = business.materials.options
    require(digest(canonical(options)) == task["engine_options_sha256"] and options == engine_options(options),
            "live vision options differ from the booking")
    budgets = task["budgets"]
    require(valid_live_budgets(budgets, options["max_model_len"]), "two crops exceed the booked B context")
    config = business.engine.vllm_config
    mm = config.model_config.multimodal_config
    observation = dict(options_sha256=task["engine_options_sha256"],
                       prompt_embeds=config.model_config.enable_prompt_embeds,
                       images=mm.get_limit_per_prompt("image"),
                       processor=(mm.mm_processor_kwargs or {}).get("device"),
                       encoder_compute=config.scheduler_config.max_num_encoder_input_tokens,
                       encoder_cache=config.scheduler_config.encoder_cache_size)
    require(observation["prompt_embeds"] is True and observation["images"] == 2
            and observation["processor"] == "cpu"
            and min(observation["encoder_compute"], observation["encoder_cache"]) >= sum(budgets),
            "resident cannot consume both registered projections")
    return observation


async def prepare_look_model(business, out):
    from duplex_contract import put

    ctx = business.ctx
    options = engine_options(business.materials.options)
    require(digest(canonical(options)) == ctx.issue["live_look"]["engine_options_sha256"],
            "unregistered B engine options")
    business.materials = replace(business.materials, options=options)
    await business.bounded(business.start_model, out)
    observation = checked_profile(business)
    if "weight_digest" in ctx.issue:
        from .weight_generation import bind_resident_weights
        witness = await bind_resident_weights(business)
        observation["active_weights"] = witness.record
    ctx.guard()
    put(out / "live-look-profile.json", {**ctx.ident, **observation})


async def start_look_resident(ctx, bundle, out):
    from station.business import Business
    from station.context import has_live_booking

    require(ctx.role == "B" and has_live_booking(ctx) and "live_look" in ctx.issue,
            "expected a dedicated live LOOK booking")
    ctx.guard()
    business = Business(ctx, bundle, asyncio.get_running_loop())
    try:
        await business.register_model(out)
    except BaseException:
        await business.shutdown()
        raise
    return business


async def bind_look_receiver(business, access):
    """Attach the local worker witness before creating A's owner-side LiveBackend."""
    from galatea_duplex.catalogue import CaptureAccess
    from galatea_duplex.peer import Peer
    from .look_exchange import CommittedLookReads
    from .worker import RPCReceiver
    from .weight_generation import bind_resident_weights

    ctx = business.ctx
    require(ctx.role == "A" and business.attached and "weight_digest" in ctx.issue,
            "expected a fresh journal-bound A resident")
    witness = await bind_resident_weights(business)

    reads = CommittedLookReads()
    require(isinstance(access, CaptureAccess), "missing local LOOK catalogue")
    live_access = CaptureAccess(access.records.values(), allows_source=access.may_read_source,
                                allows_event=lambda ref: access._allows_event(ref) and reads.allows(ref),
                                allows_push=access._allows_push, allows_retraction=access._allows_retraction,
                                allows_source_withdrawal=access._allows_source_withdrawal)

    def retire():
        reads.clear()
        lane = getattr(business, "live_turns", None)
        if lane is not None:
            lane.healthy = False
            if lane.active:
                lane.active[1].set()

    peer = Peer("A", ctx.session, live_access, ctx.guard, receiver=RPCReceiver(business.worker_rpc, layout="event30"),
                max_clock_error_ms=ctx.issue["max_clock_error_ms"], active_weights=witness.current, retire_weights=retire)
    peer.resident_weights = witness
    peer.committed_look_reads = reads
    return peer
