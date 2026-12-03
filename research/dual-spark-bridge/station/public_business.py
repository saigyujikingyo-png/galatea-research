"""Run one registered public A2/A3 allocation on Cedar's already admitted Spark pair."""
import asyncio
import tempfile
from pathlib import Path

from duplex_contract import fields, file_sha, read_pin
from public_evidence import registration_fields, summarize_role


def job_file(job, path):
    return {"path": path.relative_to(job).as_posix(), "bytes": path.stat().st_size, "sha256": file_sha(path)}


def prepare_board(bundle, issue, work, *, tokenizer=Path("/models/gemma")):
    from public_runner.book import open_board, verify_plan

    board = open_board(bundle / "public/device.zip", bundle / "public/REGISTRATION.json",
                       tokenizer, work / "board")
    data = read_pin(bundle / "public/allocation.json", issue["public_allocation_sha256"])
    plan = verify_plan(board, data, issue["public_allocation_sha256"])
    fields(plan, ticket=issue["ticket"], contexts=issue["contexts"],
           registration_sha256=issue["registration_sha256"], science_manifest_sha256=issue["public_science_sha256"])
    captures = sorted(plan["donor_schedule"].values(), key=lambda phase: phase["ordinal"])
    proof = {"registration_sha256": plan["registration_sha256"], "allocation_sha256": file_sha(bundle / "public/allocation.json"),
             "contexts": plan["contexts"], "bound_inputs_sha256": plan["bound_inputs_sha256"],
             "requests_A": len(plan["rows"]),
             "captures_B": [sum(op["action"] == "capture" for op in phase["ops"]) for phase in captures]}
    fields(proof, **registration_fields(issue))
    return board, data, proof


def check_engine_imports(bundle):
    """Walk the installed worker's real imports on CPU before requesting either GPU."""
    import inspect
    import runpy
    import torch
    import pilot_inputs
    import pilot_worker
    from model.worker import DuplexWorker
    from public_runner.book import verify_science
    from public_runner.target import EXTENSION, run_booked
    from public_runner.worker import PublicWorker
    from station.materials import PINS, require
    from vllm.engine.arg_utils import AsyncEngineArgs
    from vllm.v1.engine.async_llm import AsyncLLM

    verify_science()
    for module in (pilot_worker, pilot_inputs):
        name = "kit/channels/" + module.__name__ + ".py"
        require(Path(module.__file__).resolve() == bundle / name, "foreign " + name)
        read_pin(bundle / name, PINS[name])
    recipe = bundle / "reference/diagnostic_entry.py"
    read_pin(recipe, PINS["reference/diagnostic_entry.py"])
    options = runpy.run_path(str(recipe))["engine_options"]("/models/gemma", EXTENSION)
    fields(options, tensor_parallel_size=1, dtype="bfloat16", kv_cache_dtype="bfloat16",
           enable_prefix_caching=False, enforce_eager=True, async_scheduling=False, max_num_seqs=1,
           max_model_len=1024, max_num_batched_tokens=1024, model="/models/gemma", tokenizer="/models/gemma")
    args = AsyncEngineArgs(**options)
    require(args.worker_extension_cls == EXTENSION and args.tensor_parallel_size == 1 and
            PublicWorker.native_duplex is DuplexWorker.native_duplex, "TP1 public worker extension")
    inspect.signature(PublicWorker.native_public).bind(None, "open", {})
    inspect.signature(PublicWorker.native_duplex).bind(None, "attach", {})
    inspect.signature(AsyncLLM.from_engine_args).bind(args)
    inspect.signature(AsyncLLM.collective_rpc).bind(None, "native_public", args=("open", {}))
    inspect.signature(AsyncLLM.generate).bind(None, {}, None, "uid")
    inspect.signature(AsyncLLM.shutdown).bind(None)
    inspect.signature(run_booked).bind(None, None, None, None, b"", recipe)
    require(inspect.iscoroutinefunction(run_booked) and not torch.cuda.is_initialized(), "CPU-only engine ABI")


class PublicBusiness:
    def __init__(self, ctx, bundle, loop, endpoint):
        self.ctx, self.bundle, self.loop, self.endpoint = ctx, bundle, loop, endpoint
        self.registration_sha = ctx.issue["registration_sha256"]
        self.link = self.board = self.data = self.operation = None
        self.scratch = tempfile.TemporaryDirectory(prefix="galatea-public-")

    def run(self, kind, request, out):
        ctx = self.ctx
        ctx.guard()
        if kind == "register":
            if self.board is not None or self.link is not None:
                raise ValueError("consumed public register")
            self.board, self.data, proof = prepare_board(self.bundle, ctx.issue, Path(self.scratch.name))
            return {**proof, "peer_role": ctx.other}
        if kind != "public_context" or self.board is None or self.link is None or self.operation is not None:
            raise ValueError("unregistered public stage or already used allocation")
        from public_runner.target import run_booked
        work = run_booked(ctx, self.endpoint, self.link, self.board, self.data,
                          self.bundle / "reference/diagnostic_entry.py")
        self.operation = asyncio.run_coroutine_threadsafe(work, self.loop)
        self.operation.result()
        ctx.guard()
        return summarize_role(ctx.job, ctx.role, ctx.issue, ctx.ident)

    def close_peers(self):
        # Each clean/withdrawn scene closes its own Peer in run_station. The header owns the endpoint.
        self.endpoint.interrupt()

    async def shutdown(self):
        try:
            if self.operation is not None:
                await asyncio.wrap_future(self.operation)
        finally:
            self.scratch.cleanup()
