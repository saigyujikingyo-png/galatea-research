"""K20's CPU registration, two-role station callback and role-local unscored handback."""
import asyncio
from collections import Counter
import json
import inspect
from pathlib import Path

from duplex_contract import fields, read_pin
from public_runner.target import engine_options, run_resident
from ring_inputs import digest

from .inputs import ARMS, BOOK, DEVICE, SCIENCE, Panel, require, uid
from .returns import file_sha, project, records
from .runner import run_station, verify


MODEL = Path("/models/gemma")
EXTENSION = "k20_device.worker.K20Worker"
DEVICE_FILE = "k20/a5-prospective-01-device.zip"
BOOK_FILE = "k20/allocation.json"
SCIENCE_FILE = "public_science/MANIFEST.json"


def prepare_board(bundle, issue, *, tokenizer=MODEL):
    """Both staged roles and the worker verify the exact same three signed bundle entries."""
    bundle = Path(bundle)
    fields(issue, k20_registration_sha256=BOOK, public_science_sha256=SCIENCE)
    for name, pin in ((DEVICE_FILE, DEVICE), (BOOK_FILE, issue["k20_allocation_sha256"]), (SCIENCE_FILE, SCIENCE)):
        path = bundle / name
        require(path.is_file() and not path.is_symlink(), "missing signed K20 input " + name)
        fields(issue["files"][name], bytes=path.stat().st_size, sha256=pin)
    raw = read_pin(bundle / BOOK_FILE, issue["k20_allocation_sha256"])
    panel = Panel(bundle / DEVICE_FILE, tokenizer, bundle / SCIENCE_FILE)
    plan = verify(panel, raw, issue["k20_allocation_sha256"])
    fields(plan, ticket=issue["ticket"], registration_sha256=BOOK, device_sha256=DEVICE, science_manifest_sha256=SCIENCE)
    return panel, raw, dict(registration_sha256=BOOK, device_sha256=DEVICE, allocation_sha256=digest(raw),
                            science_manifest_sha256=SCIENCE, worker_session=plan["worker_session"],
                            A_requests=100, B_captures=16, budget=plan["budget"])


def check_engine_imports(bundle):
    """Run at image CPU qualification, before either station begins its booked cold start."""
    import torch
    from model.worker import DuplexWorker
    from public_runner.book import verify_science
    from public_runner.worker import PublicWorker
    from station.materials import PINS
    from vllm.engine.arg_utils import AsyncEngineArgs
    from vllm.v1.engine.async_llm import AsyncLLM
    import pilot_inputs
    import pilot_worker
    from .worker import K20Worker

    verify_science()
    for module in (pilot_inputs, pilot_worker):
        name = "kit/channels/" + module.__name__ + ".py"
        require(Path(module.__file__).resolve() == Path(bundle).resolve()/name, "foreign pilot import")
        read_pin(Path(bundle)/name, PINS[name])
    options = engine_options(Path(bundle)/"reference/diagnostic_entry.py", EXTENSION)
    fields(options, model=str(MODEL), tokenizer=str(MODEL), tensor_parallel_size=1, enforce_eager=True,
           enable_prefix_caching=False, max_num_seqs=1, dtype="bfloat16", kv_cache_dtype="bfloat16")
    args = AsyncEngineArgs(**options)
    require(args.worker_extension_cls == EXTENSION and K20Worker.native_duplex is DuplexWorker.native_duplex
            and K20Worker.native_public is PublicWorker.native_public, "different K20 worker superclass or entry")
    inspect.signature(AsyncLLM.from_engine_args).bind(args)
    inspect.signature(AsyncLLM.collective_rpc).bind(None, "native_public", args=("open", {}))
    inspect.signature(AsyncLLM.generate).bind(None, {}, None, "uid")
    inspect.signature(AsyncLLM.shutdown).bind(None)
    require(not torch.cuda.is_initialized(), "CPU qualification entered CUDA")
    return dict(extension=EXTENSION, model=options["model"], tokenizer=options["tokenizer"], TP=1)


async def run_booked(ctx, endpoint, link, panel, allocation_raw, recipe):
    """The registered host calls this same coroutine on A and B, once per booked job."""
    ctx.guard()
    pin = ctx.issue["k20_allocation_sha256"]
    spec = verify(panel, allocation_raw, pin)
    fields(ctx.issue, ticket=spec["ticket"], k20_registration_sha256=BOOK, public_science_sha256=SCIENCE)
    return await run_resident(ctx, endpoint, link, panel, allocation_raw, recipe, spec=spec,
                              allocation_name="k20-allocation.json", pin=pin,
                              extension=EXTENSION, program=run_station)


def summarize_role(job, role, issue, ident, panel):
    """Summarize only persisted terminals. Raw files and their independent owner hashes remain authoritative."""
    require(role in ("A", "B"), "unknown role")
    fields(ident, role=role, ticket=issue["ticket"])
    fields(issue, k20_registration_sha256=BOOK, public_science_sha256=SCIENCE)
    job = Path(job)
    root = job / ident["ticket"] / role
    bound = read_pin(job / "k20-allocation.json", issue["k20_allocation_sha256"])
    plan = verify(panel, bound, issue["k20_allocation_sha256"])
    require((root / "allocation.json").read_bytes() == bound, "owner allocation differs")
    cold = job / "public-cold-once.json"
    engine = job / "public-engine.json"
    fields(json.loads(cold.read_bytes()), **ident, allocation_sha256=digest(bound))
    fields(json.loads(engine.read_bytes()), **ident, allocation_sha256=digest(bound), worker_extension=EXTENSION,
           model_mount=str(MODEL), tokenizer_mount=str(MODEL))
    items = list(records(root / "original.jsonl"))
    require(items and all(r["role"] == role and r["origin"] == "target" for r in items), "wrong owner evidence")
    admitted = items[0]
    fields(admitted, kind="admitted", session=plan["worker_session"], authority=ident["session"], allocation_sha256=digest(bound))
    fields(admitted["owner_binding"], **ident, engine_file_sha256=file_sha(engine))
    counts = _role_counts(root, role, plan, panel, items, "target")
    return dict(role=role, scope="physical", allocation_sha256=digest(bound), **counts,
                engine_sha256=file_sha(engine), cold_start_sha256=file_sha(cold),
                original_bytes=(root / "original.jsonl").stat().st_size,
                original_sha256=file_sha(root / "original.jsonl"))


def _role_counts(root, role, plan, panel, items, origin):
    full = items[-1]["kind"] == "complete"
    intended = [r["uid"] for r in items if r["kind"] == "intent"]
    if role == "A":
        packet = project(root, panel, origin=origin)
        require(json.loads((root / "return.json").read_bytes()) == packet, "different owner projection")
        expected = [uid(plan["ticket"], arm, q["qid"]) for arm in ARMS for q in panel.inputs]
        returned = [r["row"]["uid"] for r in items if r["kind"] == "emitted"]
        sources = sum(r["kind"] == "A_readable" for r in items)
        withdrawn = sum(r["kind"] == "retracted" for r in items)
        arms = dict(Counter(r["arm"] for r in packet["rows"] if r["status"] == "returned"))
    else:
        expected = [row["uid"] for row in plan["donor_schedule"][plan["worker_session"]]["ops"]]
        captured = [r for r in items if r["kind"] == "captured"]
        returned = [r["card"]["uid"] for r in captured]
        for r in captured:
            file = root / (r["card"]["uid"] + "-event30.bin")
            fields(r["original"], file=file.name, bytes=file.stat().st_size, sha256=file_sha(file))
            require(r["card"]["sha256"] == r["original"]["sha256"], "B capture bytes changed")
        sources = sum(r["kind"] == "ready_ack" for r in items)
        withdrawn = sum(r["kind"] == "retraction_ack" for r in items)
        arms = {}
    require(intended == expected[:len(intended)] and returned == intended[:len(returned)], "foreign or reordered attempts")
    require(not full or (returned == expected and sources == withdrawn == 16), "incomplete terminal role")
    return dict(complete=full, attempted=len(intended), returned=len(returned),
                unknown=len(intended) - len(returned), unstarted=len(expected) - len(intended),
                arms=arms, ready=sources, retracted=withdrawn)


class K20Business:
    """Original dual-station Business interface for register → k20_panel."""
    def __init__(self, ctx, bundle, loop, endpoint):
        self.ctx, self.bundle, self.loop, self.endpoint = ctx, Path(bundle), loop, endpoint
        self.registration_sha = ctx.issue["k20_registration_sha256"]
        self.link = self.panel = self.data = self.operation = None

    def run(self, kind, request, out):
        self.ctx.guard()
        if kind == "register":
            require(self.panel is None and self.link is None, "K20 registration already consumed")
            self.panel, self.data, proof = prepare_board(self.bundle, self.ctx.issue)
            return {**proof, "peer_role": self.ctx.other}
        require(kind == "k20_panel" and self.panel is not None and self.link is not None and self.operation is None,
                "unregistered or consumed K20 stage")
        work = run_booked(self.ctx, self.endpoint, self.link, self.panel, self.data,
                          self.bundle / "reference/diagnostic_entry.py")
        self.operation = asyncio.run_coroutine_threadsafe(work, self.loop)
        self.operation.result()
        self.ctx.guard()
        return summarize_role(self.ctx.job, self.ctx.role, self.ctx.issue, self.ctx.ident, self.panel)

    def close_peers(self):
        self.endpoint.interrupt()

    async def shutdown(self):
        if self.operation is not None:
            await asyncio.wrap_future(self.operation)
