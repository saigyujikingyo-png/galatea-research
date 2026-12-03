"""Cedar's one-shot public vision container entry. Only the run path imports CUDA/vLLM."""
import argparse
import ast
import asyncio
from contextlib import contextmanager
from datetime import datetime, timedelta, timezone
import hashlib
from importlib import import_module, metadata
from importlib.machinery import PathFinder
from importlib.util import module_from_spec, spec_from_file_location
import inspect
import json
import multiprocessing
import os
from pathlib import Path, PurePosixPath
import platform
import re
import signal
import socket
import sys
import time
from uuid import UUID


def load_support():
    # spawn re-executes this file before the target runs, with the parent's filtered sys.path.
    path = Path(__file__).resolve().with_name("vision_support.py")
    if path.is_symlink() or not path.is_file():
        raise ImportError(f"missing signed vision support: {path}")
    source = path.read_bytes()
    if hashlib.sha256(source).hexdigest() != "__VISION_SUPPORT_SHA256__":
        raise ImportError(f"wrong signed vision support: {path}")
    spec = spec_from_file_location("vision_support", path)
    module = module_from_spec(spec)
    exec(compile(source, str(path), "exec"), module.__dict__)
    sys.modules[spec.name] = module
    return module


support = load_support()
checked_book = support.checked_book
checked_issue = support.checked_issue
read_vision_journal = support.read_vision_journal
vision_terminal = support.vision_terminal

SPEC = __VISION_TICKET__
TAG = SPEC["tag"]
NODE = "compute-3188.example.invalid"
CEDAR = "deployment-ebc25987700d"
IMAGE = "sha256:4ceb6c60eed291c1d179c35674bd8ece7acfd4f9abe8b9be83a6a4dcc3c70ea2"
GPU = "cb4da630878ae4bd25f497f70a7db07ef39e1149be83f3fbcac9106a38460077"
REV = "a19cfe00be84568a6867111c9a68c9c44fdcffe6"
BASE = "site-data/project/"
MODEL_PATH = BASE + "dual-gemma-native-pair-decomp-r02/model-view"
PHYSICAL = BASE + TAG + "/physical-01"
STAGING = BASE + TAG + "-inputs/prepare-01"
MODEL_INDEX = "ac5e677ed9f8d9b689170bbae0c88ce163e284d02b09100e14afddaa9ec4a15c"
KIT = "25685c172607c86f4756c35268d53adf51e8bc29104204d37aa325b4966c9538"
PILOT = "4e0953dbb20b434374692c223b8d74c1c53c9e12979afb382e90a198e6a4953d"
PREVIOUS_RELEASE, PREVIOUS_ROW = SPEC["previous"], SPEC["previous_sha"]
BOOK = SPEC["book"]
EXTENSION = "vision_worker.VisionWorker"
PNG = "25204c2e092ce3412394c5d1679ddc4a5c2618881b117239173d6acb0a9cd652"
ENTRY = "operator/vision_entry.py"
FLOOR = 12288 * 1024**2
ROOT = Path("/")


def require(condition, detail):
    if not condition:
        raise ValueError(detail)


def utc_now():
    return datetime.now(timezone.utc)


def timestamp():
    return {"monotonic_ns": time.monotonic_ns(), "utc": utc_now().isoformat()}


def timing(job, event, **fields):
    mark = timestamp()
    append(job / "wave-timing.jsonl", {**mark, "event": event, "pid": os.getpid(), **fields})
    return mark


def digest(data):
    return hashlib.sha256(data).hexdigest()


def sha(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def parse(data):
    def unique(pairs):
        obj = dict(pairs)
        require(len(obj) == len(pairs), "duplicate JSON key")
        return obj
    return json.loads(data, object_pairs_hook=unique)


def pinned_json(path, expected):
    require(not path.is_symlink() and path.is_file(), f"missing regular file {path}")
    raw = path.read_bytes()
    require(digest(raw) == expected, f"external SHA mismatch {path.name}")
    return parse(raw)


def hash_field(value, field):
    require(isinstance(value, str) and re.fullmatch(r"[a-f0-9]{64}", value), f"invalid {field}")
    return value


def same(doc, **fields):
    for key, value in fields.items():
        require(key in doc and json.dumps(doc[key], sort_keys=True) == json.dumps(value, sort_keys=True),
                f"field mismatch: {key}")


def put(path, data):
    with path.open("x", encoding="utf-8") as stream:
        json.dump(data, stream, ensure_ascii=False, sort_keys=True, allow_nan=False)
        stream.write("\n")


def append(path, data):
    with path.open("a", encoding="utf-8") as stream:
        stream.write(json.dumps(data, sort_keys=True, allow_nan=False) + "\n")


def verify_member(root, key, record):
    rel = PurePosixPath(key)
    require(rel.parts and not rel.is_absolute() and ".." not in rel.parts and rel.as_posix() == key
            and "\\" not in key, f"invalid package member {key!r}")
    path = root
    for part in rel.parts:
        path /= part
        require(not path.is_symlink(), f"indirect package member {key}")
    require(path.is_file(), f"missing package member {key}")
    actual_sha = sha(path)
    same(record, bytes=path.stat().st_size, sha256=actual_sha)
    if key == "kit/source-manifest.json":
        require(actual_sha == KIT, "different packaged kit source manifest")


def engine_options(model, extension):
    # Mirrors signed content_native._engine(model). Use the frozen image renderer and reserve the largest registered prefill.
    return dict(
        model=str(model), tokenizer=str(model), trust_remote_code=False, tensor_parallel_size=1,
        dtype="bfloat16", kv_cache_dtype="bfloat16", load_format="safetensors",
        enable_prefix_caching=False, enforce_eager=True, async_scheduling=False, max_num_seqs=1,
        max_model_len=1024, max_num_batched_tokens=1024, kv_cache_memory_bytes=1 << 30,
        mm_processor_cache_gb=0, mm_processor_device="cpu",
        enable_prompt_embeds=SPEC["kind"] == "parity", seed=0,
        limit_mm_per_prompt={"image": {"count": SPEC["images"], "height": 224, "width": 224}, "video": 0, "audio": 0},
        worker_extension_cls=extension,
    )


def check_driver(path):
    tree = ast.parse(path.read_bytes(), filename=str(path))
    functions = [n for n in tree.body if isinstance(n, ast.AsyncFunctionDef) and n.name == "evaluate"]
    require(len(functions) == 1, "missing async vision_wave.evaluate")
    args = functions[0].args
    require([a.arg for a in args.args] == ["engine", "inputs", "png_path", "out"]
            and [a.arg for a in args.kwonlyargs] == ["reservation", "assert_live", "can_start_arm"]
            and not (args.vararg or args.kwarg or args.defaults or args.posonlyargs)
            and args.kw_defaults[:2] == [None, None] and isinstance(args.kw_defaults[2], ast.Constant)
            and args.kw_defaults[2].value is None, "wrong signed science ABI")


def check_issue(issue):
    checked_issue(issue,SPEC)
    same(issue, ticket=TAG,node=NODE,image=IMAGE,gpu_uuid_sha256=GPU,launcher="Cedar",launcher_thread=CEDAR,
         ledger_writer="Claude",kit_manifest_sha256=KIT)
    model = issue["model"]
    same(model, revision=REV, path=MODEL_PATH)
    require(len(model["files"]) == 10 and model["files"]["model.safetensors.index.json"] == MODEL_INDEX,
            "unexpected model inventory")


def registration(rows):
    return [dict(row) for row in rows]


def package(root, issue_sha):
    issue = pinned_json(root / "operator/ISSUE.json", issue_sha)
    check_issue(issue)
    files = issue["files"]
    required = {"kit/channels/pilot_inputs.py","reference/wave-inputs.json",ENTRY,"operator/vision_support.py","science/VISION-DEVICE.json"}
    require(required <= files.keys() and "operator/ISSUE.json" not in files, "incomplete or recursive ISSUE")
    for key, record in files.items():
        area, separator, name = key.partition("/")
        require(separator and name and area in {"science", "operator", "kit", "reference", "host"},
                "unknown package path")
        if area != "host":
            verify_member(root, key, record)
    same(files["kit/channels/pilot_inputs.py"],sha256=PILOT)
    same(files["reference/wave-inputs.json"],sha256=SPEC["source_book"])
    # Compare ten model pins on CPU. The image preflight verifies the files themselves.
    pilot_source = ast.parse((root / "kit/channels/pilot_inputs.py").read_bytes())
    model_files = {"model.safetensors.index.json": MODEL_INDEX}
    for node in pilot_source.body:
        if isinstance(node, ast.Assign) and isinstance(node.targets[0], ast.Name):
            if node.targets[0].id in ("ASSETS", "SHARDS"):
                model_files.update(ast.literal_eval(node.value))
    same(issue["model"], files=model_files)
    science = root / "science"
    device = pinned_json(science / "VISION-DEVICE.json", issue["science_device_sha256"])
    actual = set()
    for path in science.rglob("*"):
        require(not path.is_symlink(), "symlink in clean science payload")
        if not path.is_dir():
            actual.add(path.relative_to(science).as_posix())
    require(actual == {key[8:] for key in files if key.startswith("science/")}
            == {"VISION-DEVICE.json", *device["files"]}, "science tree differs from signed inventory")
    for name, record in device["files"].items():
        same(files["science/"+name],bytes=record["bytes"],sha256=record["sha256"])
    check_driver(science/"vision_wave.py")
    inputs=pinned_json(science/"vision-book.json",BOOK)
    rows=checked_book(inputs,device,SPEC)
    # Rebuild each layout from the original lexical question and the signed crop metadata.
    sys.path.insert(0,str(science))
    try:
        module=module_at("vision_book",science/"vision_book.py")
        original=pinned_json(root/"reference/wave-inputs.json",SPEC["source_book"])
        anchor=next(x for x in original["questions"] if x["id"]==module.ANCHOR)
        frames=module.public_frames(science/"event.png")
        for view in inputs["variants"].values():
            require(module.variant(anchor["lex"],view["crops"],view["budget"])==view,"base lexical source differs")
            for crop,(source,image) in zip(view["crops"],frames[:len(view["crops"])],strict=True):
                require((source,image.size)==(crop["source"],(crop["width"],crop["height"])),"crop source/order differs")
    finally:
        sys.path.remove(str(science))
    return issue, inputs, rows


def module_at(name, path):
    module = import_module(name)
    require(Path(module.__file__).resolve() == path.resolve(), f"wrong imported {name}")
    return module


def configure_runtime_paths(root):
    paths = [str(root / "science"), str(root / "kit/channels"), str(root / "operator")]
    reserved = {Path(path) for path in paths} | {root / "reference"}
    sys.path[:] = paths + [path for path in sys.path if path and Path(path).resolve() not in reserved]
    os.environ.update(PYTHONPATH=os.pathsep.join(paths), HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1",
                      VLLM_USE_V2_MODEL_RUNNER="0", VLLM_USAGE_STATS_NO_USAGE_STATS="1")


def runtime_inputs(root, issue, extension):
    # -02 loaded the in-image runtime. Neither a downloaded wheel nor a remote model is needed.
    versions = {k: metadata.version(k) for k in ("torch", "vllm", "transformers")}
    require(platform.machine() == "aarch64" and sys.byteorder == "little", "wrong target architecture")
    require(versions["vllm"].split("+")[0] == "0.32.0" and versions["torch"] == "2.13.0+cu130"
            and versions["transformers"] == "5.19.0", "different pinned image runtime")
    configure_runtime_paths(root)
    pilot = module_at("pilot_inputs", root / "kit/channels/pilot_inputs.py")
    files = pilot.inputs_identity(root / "models/gemma", weights=True)
    same(issue["model"], revision=pilot.REV, files=files)
    return {"versions": versions, "revision": pilot.REV, "verified_model_files": files,
            "engine_options": engine_options(root / "models/gemma", extension)}


def uuid_hash(value):
    return digest(str(UUID(value.lower().removeprefix("gpu-"))).encode("ascii"))


def utc(text):
    require(isinstance(text, str) and re.fullmatch(
        r"\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}(?:\.\d{1,6})?(?:Z|\+00:00)", text), "expected UTC instant")
    return datetime.fromisoformat(text)


def reservation(lease, qualified, issue, pins):
    same(lease, ticket=TAG, node=NODE, owner="Cedar", owner_thread=CEDAR, ledger_writer="Claude",
         physical_directory=PHYSICAL, issue_sha256=pins["ISSUE"], input_book_sha256=issue["input_book_sha256"],
         science_device_sha256=issue["science_device_sha256"], qualified_sha256=pins["QUALIFIED"],
         row_sha256=pins["ROW"])
    same(lease["validated_parameters"], MODEL=issue["model"])
    require(uuid_hash(lease["gpu_uuid"]) == GPU, "wrong reserved GPU")
    require(type(lease["number"]) is int and type(lease["previous_release_number"]) is int
            and PREVIOUS_RELEASE <= lease["previous_release_number"] < lease["number"]
            and (lease["previous_release_number"] != PREVIOUS_RELEASE or lease["previous_release_sha256"] == PREVIOUS_ROW), "wrong reservation predecessor")
    for key in ("previous_release_sha256", "book_before_sha256", "book_after_sha256", "package_sha256",
                "admission_sha256", "admission_receipt_sha256"):
        hash_field(lease[key], key)
    for env_key, key in (("PACKAGE", "package_sha256"), ("ADMISSION", "admission_sha256"),
                         ("ADMISSION_RECEIPT", "admission_receipt_sha256")):
        same(lease, **{key: pins[env_key]})
    start, end = utc(lease["utc"]), utc(lease["until"])
    require(end - start == timedelta(minutes=issue["window_minutes"]), "wrong reservation duration")
    row = f"{lease['utc']} RESERVED until {lease['until']} | {issue['reservation_text']} | Spark B | {TAG}"
    require(lease["row"] == row and digest(row.encode()) == pins["ROW"], "wrong exact ledger row")
    same(qualified, ticket=TAG, node=NODE, image=IMAGE, directory=STAGING, issue_sha256=pins["ISSUE"],
         package_sha256=lease["package_sha256"], input_book_sha256=issue["input_book_sha256"],
         science_device_sha256=issue["science_device_sha256"], cpu_exit=0, cpu_gpu_requests=0)
    support.checked_qualification(qualified, issue, ROOT / 'science')
    same(qualified["parameters"], MODEL=issue["model"])
    require(re.fullmatch(r"[a-f0-9]{64}", qualified["cpu_cid"]) and uuid_hash(qualified["gpu_uuid"]) == GPU,
            "wrong CPU qualification/container or GPU binding")
    return {**{k: lease[k] for k in ("ticket", "node", "number", "utc", "until", "row_sha256",
                                      "previous_release_number", "previous_release_sha256", "gpu_uuid",
                                      "issue_sha256", "package_sha256", "qualified_sha256", "input_book_sha256",
                                      "science_device_sha256", "admission_sha256", "admission_receipt_sha256")},
            "lease_sha256": pins["LEASE"]}


class BusinessFence:
    """Lease time is local UTC. A backward wall-clock step cannot renew the observed lease."""
    def __init__(self, root, bound):
        self.root = root
        self.bound = bound.copy()
        self.start, self.end = utc(bound["utc"]), utc(bound["until"])
        self.monotonic_end = time.monotonic() + (self.end - utc_now()).total_seconds()

    def remaining(self):
        now = utc_now()
        require(self.start <= now, "reservation has not begun")
        return min((self.end - now).total_seconds(), self.monotonic_end - time.monotonic())

    def live(self):
        require(not os.path.lexists(self.root / "job/STOP"), "operator STOP")
        for name in ("lease.json", "job/lease.json"):
            path = self.root / name
            require(not path.is_symlink() and path.is_file() and sha(path) == self.bound["lease_sha256"],
                    f"pinned/live lease changed: {name}")
        remaining = self.remaining()
        if remaining <= 90:
            raise TimeoutError("business cutoff reached; return reserve is 90 seconds")
        return remaining


@contextmanager
def business_timer(fence):
    # Wake the main thread during startup or an in-flight await. The independent host watchdog
    # owns container termination when native code is uninterruptible.
    def expired(signum, frame):
        raise TimeoutError("container business cutoff reached")

    old = signal.signal(signal.SIGALRM, expired)
    try:
        remaining = fence.live() - 90
        signal.setitimer(signal.ITIMER_REAL, remaining)
        yield
    finally:
        signal.setitimer(signal.ITIMER_REAL, 0)
        signal.signal(signal.SIGALRM, old)


def board(cuda, expected_uuid):
    require(cuda.is_available() and cuda.device_count() == 1, "expected exactly one CUDA device")
    prop = cuda.get_device_properties(0)
    uid = uuid_hash(str(prop.uuid))
    require(uid == uuid_hash(expected_uuid) == GPU and "gb10" in prop.name.lower()
            and (prop.major, prop.minor) == (12, 1), "wrong physical device")
    return {"name": prop.name, "sm": [prop.major, prop.minor], "uuid_sha256": uid}


def host_memory():
    result = {}
    for line in Path("/proc/meminfo").read_text().splitlines():
        key, _, value = line.partition(":")
        if key in ("MemFree", "MemAvailable", "Cached"):
            count, unit = value.split()
            require(unit == "kB", "unexpected /proc/meminfo units")
            result[key] = int(count)
    require(len(result) == 3, "missing host memory fields")
    return result


def memory_sample(cuda):
    free, total = cuda.mem_get_info(0)
    return {**timestamp(), "cuda_free_bytes": int(free), "cuda_total_bytes": int(total),
            "floor_bytes": FLOOR}


def sufficient(sample):
    require(sample["cuda_total_bytes"] >= sample["cuda_free_bytes"] >= FLOOR, "insufficient CUDA byte reserve")


class LiveGuard:
    """Grant exactly one plan row at a time. Mark hardware dispatch before calling generate."""
    def __init__(self, fence, cuda, rows):
        self.fence, self.cuda, self.rows = fence, cuda, rows
        self.job = fence.root / "job"
        self.entered = False
        self.gates = {}
        self.pending = None
        self.sent = []
        self.uids = set()
        self.nonces = set()
        self.taken = 0

    def can_start_arm(self, row_id):
        n=self.taken
        require(self.entered and self.pending is None and n==len(self.sent) and 0<n<len(self.rows) and n%6==0
                and row_id==self.rows[n]["row_id"] and row_id not in self.gates,"unregistered six-row boundary")
        arm=self.rows[n]["arm"]
        timing(self.job,"can_start_arm",arm=arm,row_id=row_id)
        remaining=self.fence.live()
        allow=remaining>=120
        self.gates[row_id]=allow
        append(self.job/"arm-admission.jsonl",{**timestamp(),"arm":arm,"row_id":row_id,"remaining_seconds":remaining,"allowed":allow})
        return allow

    def assert_live(self, reservation, *, arm=None, row_id=None):
        timing(self.job, "assert_live", arm=arm, row_id=row_id)
        require(reservation == self.fence.bound, "changed callback reservation")
        self.fence.live()
        if arm is None:
            require(row_id is None and not self.entered, "duplicate or malformed entry callback")
            self.measure("evaluate")
            self.entered = True
            return
        require(self.entered and self.pending is None and self.taken == len(self.sent) < len(self.rows),
                "request outside the plan or preceding request still pending")
        row = self.rows[self.taken]
        same(row, arm=arm, row_id=row_id)
        if self.taken and self.taken%6==0:
            require(self.gates.get(row_id) is True,"six-row group lacks admission")
        self.measure("admit", arm=arm, row_id=row_id)
        self.pending = {"row": row}

    def measure(self, point, **fields):
        self.fence.live()
        sample = memory_sample(self.cuda)
        append(self.job / "cuda-checks.jsonl", {**sample, "point": point, **fields})
        sufficient(sample)
        self.fence.live()


def engine_identity(engine, job):
    cfg = engine.vllm_config
    value = {
        "engine_class": type(engine).__module__ + "." + type(engine).__qualname__,
        "worker_extension_cls": cfg.parallel_config.worker_extension_cls,
        "tensor_parallel_size": cfg.parallel_config.tensor_parallel_size,
        "max_num_seqs": cfg.scheduler_config.max_num_seqs,
        "max_num_batched_tokens": cfg.scheduler_config.max_num_batched_tokens,
        "max_model_len": cfg.model_config.max_model_len, "quantization": cfg.model_config.quantization,
        "dtype": str(cfg.model_config.dtype), "eager": cfg.model_config.enforce_eager,
        "prefix_caching": cfg.cache_config.enable_prefix_caching, "kv_cache_dtype": cfg.cache_config.cache_dtype,
        "speculative": cfg.speculative_config is not None,
    }
    mm=cfg.model_config.multimodal_config
    value.update(prompt_embeds=cfg.model_config.enable_prompt_embeds,images=mm.get_limit_per_prompt("image"),
                 processor=(mm.mm_processor_kwargs or {}).get("device"),chunked=cfg.scheduler_config.enable_chunked_prefill,
                 encoder_compute=cfg.scheduler_config.max_num_encoder_input_tokens,encoder_cache=cfg.scheduler_config.encoder_cache_size)
    required=522 if SPEC["kind"]=="parity" else 256
    require(min(value["encoder_cache"],value["encoder_compute"])>=required,"encoder cache/compute below registered image rows")
    same(value,prompt_embeds=SPEC["kind"]=="parity",images=SPEC["images"],processor="cpu")
    put(job / "engine-config.json", {"effective": value, "utc": utc_now().isoformat(), "pid": os.getpid()})
    same(value, engine_class="vllm.v1.engine.async_llm.AsyncLLM", worker_extension_cls=EXTENSION,
         tensor_parallel_size=1, max_num_seqs=1, max_num_batched_tokens=1024, max_model_len=1024,
         quantization="modelopt_fp4", dtype="torch.bfloat16", eager=True, prefix_caching=False,
         kv_cache_dtype="bfloat16", speculative=False)
    return value


async def one_token_responses(stream, job, uid, arm, row_id, nonce):
    """Only a normal one-token terminal may reach the evaluator as a finished response."""
    terminal = False

    def fail(message, response=None):
        error = RuntimeError(message)
        try:
            outputs = [] if response is None else response.outputs
            append(job / "wave-rejected-responses.jsonl", {
                **timestamp(), "uid": uid, "row_id": row_id, "arm": arm, "nonce": nonce,
                "response_uid": getattr(response, "request_id", None),
                "finished": getattr(response, "finished", None), "detail": message,
                "outputs": [{"finish_reason": part.finish_reason, "token_ids": list(part.token_ids),
                             "stop_reason": getattr(part, "stop_reason", None)} for part in outputs],
            })
        except Exception as write_error:
            error.add_note(f"could not archive abnormal response: {write_error!r}")
        raise error

    try:
        async for response in stream:
            if terminal or response.request_id != uid:
                fail("unexpected response after terminal or different request ID", response)
            outputs = response.outputs
            for part in outputs:
                reason = part.finish_reason
                if reason not in (None, "length", "stop"):
                    fail(f"abnormal vLLM finish_reason={reason!r}", response)
            if response.finished:
                if (len(outputs) != 1 or outputs[0].finish_reason not in ("length", "stop")
                        or len(outputs[0].token_ids) != 1):
                    fail("missing normal one-token terminal", response)
                terminal = True
            yield response
        if not terminal:
            fail("vLLM stream exhausted without a normal terminal")
    finally:
        primary = sys.exception()
        try:
            await stream.aclose()
        except BaseException as close_error:
            if primary is None:
                raise
            primary.add_note(f"response stream cleanup also failed: {close_error!r}")


class CheckedEngine:
    """Bind the single client's RPC, real generate and return to the ordered physical plan."""
    def __init__(self, engine, guard, runtime, device):
        self.engine, self.guard = engine, guard
        self.runtime, self.device = runtime, device
        self.model_config, self.renderer = engine.model_config, engine.renderer
        self.book = None
        self.feature_keys = set()
        self.attached = False
        self.detached = False

    async def collective_rpc(self, method, *, args):
        action, data = args
        g = self.guard
        require(method == "gemma_vision" and action in {"attach", "arm", "take", "detach"},
                "unexpected diagnostic worker RPC")
        if action != "detach":
            g.fence.live()
        if action == "attach":
            require(not self.attached and not self.detached, "duplicate attach")
            same(data,kind=SPEC["kind"],book_sha256=BOOK)
        else:
            require(self.attached and not self.detached, "worker not attached")
        if action == "arm":
            p = g.pending
            require(p is not None and "nonce" not in p, "no unsent row admission")
            row = p["row"]
            same(data, **row)
            nonce = data["nonce"]
            require(isinstance(nonce, str) and re.fullmatch(r"[0-9a-f]{32}", nonce) and nonce not in g.nonces,
                    "invalid or previously consumed nonce")
            expected_uid = f"edge-vision-{row['row_id']}-{nonce}"
            same(data, uid=expected_uid)
            p["nonce"] = nonce
            g.nonces.add(nonce)
        if action == "take":
            require(g.pending and g.pending.get("terminal"), "take before one normal physical token")
        reply = await self.engine.collective_rpc(method, args=args)
        require(len(reply) == 1, "expected one physical worker")
        if action == "attach":
            self.attached = True
            put(g.job / "engine-identity.json", {**self.runtime, "worker": reply[0],
                "device": self.device, "executor_pid": os.getpid(), **timestamp()})
            same(reply[0],model="Gemma4ForConditionalGeneration",book_sha256=BOOK,gpu=self.device["name"])
        elif action == "take":
            require(isinstance(reply[0], bytes), "worker returned no physical payload")
            g.sent[-1]["worker_payload_sha256"] = digest(reply[0])
            g.pending = None
            g.taken += 1
        elif action == "detach":
            self.detached = True
        return reply

    def generate(self, prompt, sampling_params, request_id):
        g = self.guard
        p = g.pending
        require(self.attached and not self.detached and p and "nonce" in p and "uid" not in p,
                "unarmed or duplicate generate")
        row, nonce = p["row"], p["nonce"]
        require(request_id==f"edge-vision-{row['row_id']}-{nonce}" and request_id not in g.uids,"wrong request UID")
        view=self.book["variants"][row["variant"]]
        text = row["arm"]=="text"
        require(prompt["prompt_token_ids"]==(view["text"] if text else view["ids"]),"wrong rendered token sequence")
        modality="image" if row["arm"]=="pixel" else "prompt_embeds"
        keys=set() if text else set(prompt["mm_hashes"][modality])
        require(prompt["type"]==("token" if text else "multimodal") and
                len(keys)==(0 if text else len(view["crops"])),"wrong rendered image count")
        require(not self.feature_keys.intersection(keys),"reused physical image cache key")
        self.feature_keys.update(keys)
        require(sampling_params.n==1 and sampling_params.max_tokens==1 and sampling_params.temperature==0 and
                sampling_params.detokenize is False and sampling_params.extra_args=={"vision_nonce":nonce},"unexpected physical sampling")
        fields = {"arm": row["arm"], "row_id": row["row_id"], "uid": request_id, "nonce": nonce}
        g.measure("dispatch", **fields)
        p["uid"] = request_id
        g.uids.add(request_id)
        g.sent.append(fields)
        timing(g.job,"dispatch_enter",**fields)
        stream = self.engine.generate(prompt, sampling_params, request_id)

        async def observed():
            async for response in one_token_responses(stream, g.job, request_id, row["arm"], row["row_id"], nonce):
                if response.finished:
                    p["terminal"] = True
                    fields["token_id"] = int(response.outputs[0].token_ids[0])
                yield response

        return observed()


def wave_outcome(out, result, guard):
    require(guard.entered and guard.pending is None and guard.taken==len(guard.sent),"open hardware dispatch")
    summary=vision_terminal(out,SPEC,guard.rows,sent=guard.sent,scientific_return=result,gates=guard.gates)
    require(summary["engineering_complete"],f"physical evidence did not close: {summary['errors']}")
    # Inspect saved worker bytes after evaluate_return, outside the measured request intervals.
    import torch
    full_tables=0
    for row in guard.rows[:summary["returned"]]:
        raw=torch.load(out/(row["row_id"]+".pt"),map_location="cpu",weights_only=True)
        parity=SPEC["kind"]=="parity"
        tables=[k for k in ("native_logits","sampler_logits") if k in raw]
        if summary["outcome"]!="evidence_stop" or row["index"]<summary["returned"]-1:
            require(len(tables)==(2 if parity else 0),"raw vocabulary mode differs from ticket")
            require(all(list(raw[k].shape)==[1,262144] for k in tables),"truncated vocabulary")
        full_tables+=sum(list(raw[k].shape)==[1,262144] for k in tables)
        for stage in raw["stages"]:
            same_stream=stage["stream_start"]==stage["stream_end"]
            require((type(stage["gpu_ms"]) in (int,float) and stage["gpu_ms"]>=0) if same_stream
                    else stage["gpu_ms"] is None,"invalid synchronized CUDA timing")
    return {**summary,"full_vocabulary_tables":full_tables,"scientific_return":result,"science_status_sha256":sha(out/"wave-status.json"),
            "measures_sha256":sha(out/"measures.json")}


def image_sources(package):
    # Checked against source read back from the original Spark image.
    expected = {
        "renderers/inputs/preprocess.py":"7890fa28f8594107fb2ff2c61e07ea045912e423d47111254bbccd381034b813",
        "renderers/base.py":"ec2fe84538bb30ad7ed1e10833081c8c389e6a2f8fda1dcef50005b9db75a1a7",
        "renderers/hf.py":"da50b54985ba82cb261db3e1eda304e2e0c8f8fd484baacc35cf94eb2a783043",
        "multimodal/registry.py":"fb016cc5b326aaa62186a062872c5f5e23ceffd981cbf9e1c4d18e0334db705e",
        "v1/engine/input_processor.py":"97f66659814177d3f7b72b959f09201cbdd1794de21ec1542fe8970f18a1a2b6",
        "inputs/engine.py":"8897a856b6a91d6c9e1f3babdab07d5d755c0df78a9801a84ff5f915487728a8",
        "multimodal/inputs.py":"3ce5d3cc5bedf0343d75e1a7cfbca10a0061b960de56a9fb6465cde0f14bc8b9",
        "v1/engine/async_llm.py":"3491dde64ef226b9f65e4341c944615cf6ebd23de3210293dc66767c4c18365c",
        "engine/arg_utils.py":"c10281277fd9a90dc8b22670db4f1af53708c5caa2aefee7aa861fa579329219",
        "model_executor/models/gemma4_mm.py":"21f216a93c2386ee37b983d5da788c685e8465d9c18356c48c3bda912087bdd4",
        "v1/worker/gpu_model_runner.py":"4cf95efe4ea8caa3110dcd231ff95ceb97e8136f5056e6bdd388300a484c4a81",
    }
    actual = {name:sha(package/name) for name in expected}
    require(actual==expected,"deployed vision input, engine or worker ABI changed")
    return actual


def bindings(root, runtime):
    import vllm
    runtime["image_sources"]=image_sources(Path(vllm.__file__).resolve().parent)
    from vllm.engine.arg_utils import AsyncEngineArgs
    from vllm.v1.engine.async_llm import AsyncLLM

    driver=module_at("vision_wave",root/"science/vision_wave.py")
    worker=module_at("vision_worker",root/"science/vision_worker.py").VisionWorker
    require(worker.__module__+"."+worker.__qualname__==EXTENSION and callable(worker.gemma_vision),
            "wrong vision worker")
    inspect.signature(AsyncEngineArgs).bind(**runtime["engine_options"])
    inspect.signature(driver.evaluate).bind(None,None,None,None,reservation=None,assert_live=None,can_start_arm=None)
    runtime["worker_extension_sha256"]=sha(root/"science/vision_worker.py")
    inputs=pinned_json(root/"science/vision-book.json",BOOK)
    book_sha,_,edge=driver.device_material(inputs,root/"science")
    runtime["edge_payloads"]=[module_at("vision_worker",root/"science/vision_worker.py").digest(t) for t in edge]
    require(book_sha==BOOK,"different device book")
    return driver, AsyncEngineArgs, AsyncLLM


async def timed_evaluate(evaluate, engine, inputs, png, out, reservation, guard):
    job = out.parent
    timing(job, "evaluate_enter")
    try:
        result = await evaluate(engine, inputs, png, out, reservation=reservation,
                                assert_live=guard.assert_live, can_start_arm=guard.can_start_arm)
    except BaseException as error:
        try:
            timing(job, "evaluate_raised", exception=type(error).__name__)
        except Exception as write_error:
            error.add_note(f"could not record outer evaluation exception time: {write_error!r}")
        raise
    mark = timing(job, "evaluate_return", result=result)
    return result, mark


async def physical(root, issue, inputs, rows, fence, bound):
    job = root / "job"
    out = job / "wave"
    engine = None
    try:
        with business_timer(fence):
            runtime = runtime_inputs(root, issue, EXTENSION)
            driver, Args, AsyncLLM = bindings(root, runtime)
            require(fence.live() >= issue["minimum_start_seconds"], "under 360 seconds at business startup")
            import torch
            device = board(torch.cuda, bound["gpu_uuid"])
            admission = {**memory_sample(torch.cuda), "reservation": bound, "host_kib": host_memory(),
                         "gpu_uuid_sha256": device["uuid_sha256"], "pid": os.getpid()}
            put(job / "wave-admission-memory.json", admission)
            sufficient(admission)
            guard = LiveGuard(fence, torch.cuda, rows)
            args = Args(**runtime["engine_options"])
            require(args.worker_extension_cls == EXTENSION and fence.live() >= issue["minimum_start_seconds"],
                    "worker extension or business-start window changed")
            engine = AsyncLLM.from_engine_args(args)
            runtime["effective"] = engine_identity(engine, job)
            checked = CheckedEngine(engine, guard, runtime, device)
            checked.book=inputs
            async with asyncio.timeout(fence.live() - 90):
                result, finish = await timed_evaluate(driver.evaluate, checked, inputs,
                                                      root / "science/event.png", out, bound, guard)
            fence.live()
            require(checked.attached and checked.detached, "physical worker lifecycle incomplete")
            terminal = wave_outcome(out, result, guard)
            terminal.update(science_finished_utc=finish["utc"],
                            science_finished_monotonic_ns=finish["monotonic_ns"])
            fence.live()
            return terminal
    finally:
        if engine is not None:
            primary = sys.exception()
            try:
                engine.shutdown()
            except BaseException as error:
                if primary is None:
                    raise
                primary.add_note(f"engine.shutdown also failed: {error!r}")


def get_pins(mode):
    require(os.environ.get("LADDER_TAG") == TAG, "wrong LADDER_TAG")
    need = ["ISSUE"]
    if mode == "run":
        need += ["PACKAGE", "LEASE", "ROW", "QUALIFIED", "ADMISSION", "ADMISSION_RECEIPT"]
    return {k: hash_field(os.environ.get(f"LADDER_{k}_SHA256"), k) for k in need}


def claim(job, bound, rows):
    for name in ("wave", "wave-terminal.json", "wave-admission-memory.json",
                 "engine-config.json", "engine-identity.json", "cuda-checks.jsonl", "arm-admission.jsonl",
                 "wave-timing.jsonl", "wave-rejected-responses.jsonl"):
        require(not os.path.lexists(job / name), "existing physical evidence: " + name)
    put(job / "wave-started.json", {"ticket": TAG, "reservation": bound, **timestamp(),
                                    "pid": os.getpid(), "stage": "wave", "registered": registration(rows)})


def run(root, issue, inputs, rows, pins):
    require(socket.gethostname() == NODE and os.environ.get("LADDER_OUT", "/job/wave") == "/job/wave",
            "wrong container hostname or output")
    bound = reservation(pinned_json(root / "lease.json", pins["LEASE"]),
                        pinned_json(root / "qualified.json", pins["QUALIFIED"]), issue, pins)
    fence = BusinessFence(root, bound)
    require(fence.live() >= issue["minimum_start_seconds"], "under 360 seconds at business startup")
    job = root / "job"
    claim(job, bound, rows)
    def terminate(signum, frame):
        raise InterruptedError(f"container received signal {signum}")
    old_handler = signal.signal(signal.SIGTERM, terminate)
    try:
        result = asyncio.run(physical(root, issue, inputs, rows, fence, bound))
    except BaseException as error:
        result = {"outcome": "interrupted", "error": type(error).__name__, "detail": str(error),
                  "notes": getattr(error, "__notes__", [])}
        try:
            result["partial_receipts"] = read_vision_journal(job / "wave", rows)
        except Exception as partial_error:
            result["partial_receipts_error"] = str(partial_error)
        try:
            put(job / "wave-terminal.json", {**result, "reservation": bound, **timestamp()})
        except Exception as record_error:
            error.add_note(f"failed to record interruption: {record_error!r}")
        raise
    finally:
        signal.signal(signal.SIGTERM, old_handler)
    result.update(reservation=bound, **timestamp())
    put(job / "wave-terminal.json", result)
    return result


def spawn_process_record(root, issue):
    main_path = Path(sys.modules["__main__"].__file__).resolve()
    require(main_path == Path(__file__).resolve() == root / ENTRY, "spawn re-entered a different main file")
    # Importing torch can append a process-specific JIT directory. Compare the search
    # path handed to spawn at child entry, before those child-only import side effects.
    inherited_path = list(sys.path)
    origins = {}
    support_lookup = None
    for rel in support.spawn_sources(issue):
        path = root / rel
        if rel == ENTRY:
            origin = main_path
        else:
            # Bypass sys.modules to test the normal search that a new deployed sibling will use.
            found = PathFinder.find_spec(path.stem, sys.path)
            require(found is not None and found.origin == str(path), f"wrong normal import search for {rel}")
            if rel == "operator/vision_support.py":
                support_lookup = {"path": found.origin, "sha256": sha(Path(found.origin))}
            module = module_at(path.stem, path)
            origin = Path(module.__spec__.origin).resolve(strict=True)
        require(origin == path, f"wrong import origin for {rel}")
        origins[rel] = {"path": str(origin), "sha256": sha(origin)}

    import torch
    require(not torch.cuda.is_initialized(), "spawn qualification initialized CUDA")
    return {"main_name": __name__, "pid": os.getpid(), "ppid": os.getppid(), "cwd": os.getcwd(),
            "isolated": sys.flags.isolated, "no_bytecode": sys.dont_write_bytecode,
            "sys_path": inherited_path if __name__ == "__mp_main__" else list(sys.path),
            "pythonpath": os.environ["PYTHONPATH"], "sources": origins, "support_lookup": support_lookup}


def spawn_child(writer, root, issue):
    with writer:
        require(multiprocessing.get_start_method() == "spawn", "unexpected child start method")
        writer.send(spawn_process_record(root, issue))


def check_spawn(root, issue):
    require(os.environ.get("CUDA_VISIBLE_DEVICES") == "" and os.environ.get("NVIDIA_VISIBLE_DEVICES") in {"void", "none", ""},
            "CPU-only spawn qualification required")
    parent = spawn_process_record(root, issue)
    ctx = multiprocessing.get_context("spawn")
    reader, writer = ctx.Pipe(duplex=False)
    child = ctx.Process(target=spawn_child, args=(writer, root, issue))
    try:
        child.start()
        writer.close()
        require(reader.poll(90), "spawn qualification timed out")
        result = reader.recv()
        child.join(10)
        require(child.exitcode == 0 and result["pid"] == child.pid, "spawn child did not exit cleanly")
    finally:
        reader.close()
        writer.close()
        if child.pid is not None and child.is_alive():
            child.kill()
            child.join()
        child.close()
    proof = {"method": "spawn", "ticket": TAG, "parent": parent, "child": result, "exit": 0}
    support.checked_spawn(proof, issue, root)
    return proof


def prepare_inputs(root, issue, book, driver, args, model):
    """Render the signed inputs through the installed frontend without constructing an inference engine."""
    from types import SimpleNamespace
    import torch
    import transformers
    import vllm
    from vllm.renderers import renderer_from_config
    from vllm.renderers.inputs.preprocess import parse_model_prompt
    from vllm.v1.engine import input_processor

    checker = root / support.PREPARE_SOURCE
    source = checker.read_bytes()
    require(digest(source) == issue["science_prepare_sha256"] == issue["files"][support.PREPARE_SOURCE]["sha256"],
            "different scientific preparation entry")
    namespace = {"__file__": str(checker), "__name__": "frozen_vision_prepare"}
    exec(compile(source, str(checker), "exec"), namespace)
    report = namespace["dry_run"]((root / "science").resolve(strict=True), model.resolve(strict=True))
    require(support.prepare_content_sha(report) == issue["science_prepare_content_sha256"], "full-book preparation differs")
    require(input_processor.parse_model_prompt is parse_model_prompt and
            input_processor.renderer_from_config is renderer_from_config, "different installed engine input path")
    model_config = args.create_model_config()
    model_path = str(model)
    require(model_config.model == model_config.tokenizer == model_path and model_config.max_model_len == 1024 and
            model_config.enable_prompt_embeds == (book["kind"] == "parity"), "render model configuration differs")
    # BaseRenderer consumes only frontend settings. Inference device, KV cache allocation
    # and the worker are deliberately absent. ModelConfig comes from the real business args.
    config = SimpleNamespace(model_config=model_config, cache_config=SimpleNamespace(enable_prefix_caching=args.enable_prefix_caching),
                             parallel_config=SimpleNamespace(_api_process_rank=0, _api_process_count=1, data_parallel_size=1),
                             scheduler_config=SimpleNamespace(max_model_len=model_config.max_model_len), observability_config=None)
    renderer = renderer_from_config(config)
    try:
        ctx = SimpleNamespace(model_config=model_config, renderer=renderer)
        processor = renderer.get_mm_processor()
        tokenizer = renderer.get_tokenizer()
        hf = processor.info.get_hf_processor()
        require(str(tokenizer.name_or_path) == model_path, "tokenizer did not load the mounted checkpoint")
        modules = {}
        for name, obj in (("parse", parse_model_prompt), ("factory", renderer_from_config), ("renderer", type(renderer)),
                          ("tokenizer", type(tokenizer)), ("processor", type(processor)), ("hf_processor", type(hf)),
                          ("image_processor", type(hf.image_processor))):
            module = sys.modules[obj.__module__]
            path = Path(module.__file__).resolve(strict=True)
            owner = {"vllm": vllm, "transformers": transformers}[module.__name__.split(".")[0]]
            require(path.is_relative_to(Path(owner.__file__).resolve().parent), "frontend import outside installation")
            modules[name] = {"module": module.__name__, "name": obj.__name__, "path": str(path), "sha256": sha(path)}
        assets = {name: sha(model / name) for name in support.FRONTEND_ASSETS}
        science = root / "science"
        signed, profile, edge = driver.device_material(book, science)
        frames = driver.public_frames(science / "event.png")
        receipts, references = [], {}
        # The signed check prepares every row. Probe each distinct layout a second
        # time with the exact business args and a distinguishable local input.
        for row in support.layout_rows(book["order"]):
            view, arm = book["variants"][row["variant"]], row["arm"]
            nonce = f"cpu-preflight-{issue['ticket']}-{row['index']}"
            try:
                typed, vector_hashes = driver.prepare(ctx, row, view, frames, profile, edge, references, nonce)
                features = driver.bound_features(typed, view, arm)
                receipt = {"row": row, "prompt_type": typed["type"], "ids_count": len(typed["prompt_token_ids"]),
                           "ids_sha256": support.json_sha(list(typed["prompt_token_ids"])), "images": []}
                if arm != "text":
                    key = "image" if arm == "pixel" else "prompt_embeds"
                    require(set(typed["mm_kwargs"]) == {key}, "extra or missing multimodal field")
                    for index, (feature, item, frame) in enumerate(zip(features, typed["mm_kwargs"][key],
                                                                      frames[:len(view["crops"])], strict=True)):
                        frame_source, image = frame
                        crop = {"source": frame_source, "size": list(image.size), "modality": feature["modality"],
                                "offset": feature["offset"], "count": feature["count"], "length": feature["length"],
                                "mask_sha256": support.json_sha(feature["mask"]), "identifier": feature["identifier"]}
                        if arm == "pixel":
                            pv, pos = item["pixel_values"].data, item["pixel_position_ids"].data
                            require(pv.device.type == pos.device.type == "cpu", "pixel preprocessing moved off CPU")
                            crop.update(origin="signed_pixels", pixel_shape=list(pv.shape), pixel_dtype=str(pv.dtype),
                                        pixel_sha256=driver.digest(pv), pixels_bf16_sha256=driver.digest(pv.to(torch.bfloat16)),
                                        position_shape=list(pos.shape), position_dtype=str(pos.dtype), positions_sha256=driver.digest(pos),
                                        valid_patches=int((pos != -1).any(-1).sum()))
                        else:
                            tensor = item["embedding"].data
                            require(tensor.device.type == "cpu" and driver.digest(tensor) == vector_hashes[index],
                                    "projected data differs from prepared input")
                            crop.update(origin="local_cpu_fixture" if arm == "local" else "signed_rtx_projection",
                                        shape=list(tensor.shape), dtype=str(tensor.dtype), payload_sha256=vector_hashes[index])
                        receipt["images"].append(crop)
                else:
                    require(not typed.get("mm_kwargs") and not features, "text contains multimodal data")
                require(len(vector_hashes) == (len(features) if arm in ("local", "edge") else 0), "unbound vectors")
                if row["role"] == "reference" and arm == "pixel":
                    # The GPU projection is unavailable before this ticket runs. Distinct
                    # negative constants exercise its CPU adapter independently of RTX input.
                    references[row["variant"]] = {"projections": [
                        torch.full((c["rows"], 2816), -(index + 1), dtype=torch.bfloat16, device="cpu")
                        for index, c in enumerate(view["crops"])]}
                receipts.append(receipt)
            except Exception as error:
                raise RuntimeError(f"CPU prepare {issue['ticket']} row {row['index']} {row['row_id']}: {error}") from error
        proof = {"ticket": issue["ticket"], "scientific_report": report, "checker_sha256": digest(source),
                 "scientific_sha256": digest(support.prepare_bytes(report)), "input_book_sha256": signed, "device_sha256": sha(science / "VISION-DEVICE.json"),
                 "driver_sha256": sha(Path(driver.__file__)), "model": model_path, "model_assets": assets,
                 "components": modules, "rows": receipts, "engine_created": False, "business_requests": 0,
                 "cuda_initialized": torch.cuda.is_initialized()}
        support.checked_prepare(proof, issue, science, model)
        return proof
    finally:
        renderer.shutdown()


def preflight(root, issue, inputs, rows):
    require(os.environ.get("CUDA_VISIBLE_DEVICES") == "" and
            os.environ.get("NVIDIA_VISIBLE_DEVICES") in {"void", "none", ""}, "CPU-only runc visibility required")
    runtime = runtime_inputs(root, issue, EXTENSION)
    driver, Args, _ = bindings(root, runtime)
    import torch
    require(not torch.cuda.is_initialized(), "CPU qualification initialized CUDA")
    require(sys.flags.isolated and sys.dont_write_bytecode, "preflight requires python3 -I -B")
    runtime["spawn_reentry"] = check_spawn(root, issue)
    runtime["prepare"] = prepare_inputs(root, issue, inputs, driver, Args(**runtime["engine_options"]), root / "models/gemma")
    return {**runtime, "ticket": TAG, "mode": "preflight", "business_requests": 0, "weight_updates": 0,
            "registered": registration(rows), "cuda_initialized": False, "engine_created": False, "input_book_sha256": BOOK,
            "science_device_sha256": issue["science_device_sha256"], "pid": os.getpid()}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("register", "check-spawn", "preflight", "run"))
    mode = parser.parse_args().mode
    pins = get_pins(mode)
    # Only the CPU re-entry check can operate on a relocated deployment.
    root = Path(__file__).resolve().parents[1] if mode == "check-spawn" else ROOT
    require(Path(__file__).resolve() == root / ENTRY, "wrong container entrypoint")
    issue, inputs, rows = package(root, pins["ISSUE"])
    if mode == "register":
        result = {"ticket": TAG, "mode": mode, "input_book_sha256": BOOK, "registered": registration(rows),
                  "science_device_sha256": issue["science_device_sha256"], "business_requests": 0}
    elif mode == "check-spawn":
        configure_runtime_paths(root)
        result = check_spawn(root, issue)
    elif mode == "preflight":
        result = preflight(ROOT, issue, inputs, rows)
    else:
        result = run(ROOT, issue, inputs, rows, pins)
    print(json.dumps(result, sort_keys=True, allow_nan=False), flush=True)


if __name__ == "__main__":
    main()
