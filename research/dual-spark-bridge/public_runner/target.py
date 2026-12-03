"""Cold-load one registered model on an already admitted station and run its predetermined scenes."""
import asyncio
from importlib import metadata
from pathlib import Path
import platform
import runpy
import sys
from types import SimpleNamespace

from duplex_contract import GPUS, fields, gpuh
from model.engine import EnginePort, call_worker
from station.materials import PINS

from .book import require, sha_file, verify_plan, verify_science
from .receipts import put
from .runner import run_station

EXTENSION = "public_runner.worker.PublicWorker"


async def run_booked(ctx, endpoint, link, board, allocation_raw, recipe):
    """Call once inside the current pair's lease, with its previously authenticated control socket/QP."""
    import torch
    from vllm.engine.arg_utils import AsyncEngineArgs
    from vllm.v1.engine.async_llm import AsyncLLM

    ctx.guard()
    verify_science()
    spec = verify_plan(board, allocation_raw, ctx.issue["public_allocation_sha256"])
    fields(ctx.issue, ticket=spec["ticket"], registration_sha256=spec["registration_sha256"],
           public_science_sha256=spec["science_manifest_sha256"])
    require(ctx.pair and ctx.ident["ticket"] == spec["ticket"] and ctx.session and
            ctx.ident["role"] == ctx.role and endpoint.bridge is link.transport and endpoint.control
            and link.transport.info["backend"] == link.transport.info["registered_path"] == 1,
            "missing station admission or registered path")
    # The dated RP/diagnostic inputs are unnecessary. Only the signed normal engine options are used here.
    require(sha_file(recipe) == PINS["reference/diagnostic_entry.py"], "physical engine recipe")
    options = runpy.run_path(str(recipe))["engine_options"]("/models/gemma", EXTENSION)
    require(sys.byteorder == "little" and platform.machine() == "aarch64", "Spark target required")
    versions = {k:metadata.version(k) for k in ("vllm", "torch", "transformers")}
    require(versions["vllm"].split("+")[0] == "0.32.0" and versions["torch"] == "2.13.0+cu130"
            and versions["transformers"] == "5.19.0", "incorrect image runtime")
    require(torch.cuda.device_count() == 1, "expected one booked device")
    gpu = torch.cuda.get_device_properties(0)
    require(gpuh(str(gpu.uuid)) == gpuh(GPUS[ctx.role]) and (gpu.major,gpu.minor) == (12,1)
            and "gb10" in gpu.name.lower(), "wrong target GPU")
    ctx.cuda = torch.cuda
    ctx.guard()
    # Consume a local physical cold-start identity before opening the model.
    put(Path(ctx.job)/"public-cold-once.json", dict(**ctx.ident, allocation_sha256=ctx.issue["public_allocation_sha256"],
                                                 options=options, versions=versions))
    put(Path(ctx.job)/"public-allocation.json", spec)
    engine = AsyncLLM.from_engine_args(AsyncEngineArgs(**options))
    attached = False
    try:
        ctx.guard()
        cfg = engine.vllm_config
        require(cfg.parallel_config.worker_extension_cls == EXTENSION and cfg.model_config.max_model_len == 1024
                and cfg.scheduler_config.max_num_batched_tokens == 1024, "wrong public engine profile")
        async with asyncio.timeout(ctx.guard()):
            attached_info = await call_worker(engine, "attach", {})
        attached = True
        fields(attached_info, model_class="Gemma4ForConditionalGeneration", global_sites=[6,12,18,24,30])
        require(any("expert" in k and "nvfp4" in v.lower() for k,v in attached_info["packed_methods"].items()),
                "unverified running experts")
        put(Path(ctx.job)/"public-engine.json", dict(**ctx.ident, model=attached_info, versions=versions))
        business = SimpleNamespace(ctx=ctx, port=EnginePort(engine, asyncio.get_running_loop()), link=link,
                                   model_identity=attached_info["model_identity"], attached=True)
        # The synchronous RegisteredLink handles run independently of the model event loop.
        await asyncio.to_thread(run_station, business, endpoint, board, allocation_raw)
    finally:
        try:
            if attached:
                async with asyncio.timeout(5):
                    await call_worker(engine, "detach", {})
        finally:
            engine.shutdown()
