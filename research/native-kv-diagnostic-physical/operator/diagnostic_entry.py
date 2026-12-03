"""Cedar's one-shot native-KV diagnosis container entry. Only the run path imports CUDA/vLLM."""
import argparse
import ast
import asyncio
from collections import Counter
from contextlib import contextmanager
from datetime import datetime, timedelta, timezone
import hashlib
from importlib import import_module, metadata
import inspect
import json
import os
from pathlib import Path, PurePosixPath
import platform
import re
import signal
import socket
import sys
import time
from uuid import UUID


TAG = "native-kv-diagnostic-b-w02-r01"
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
OLD = {
    "kit/channels/pilot_inputs.py": "4e0953dbb20b434374692c223b8d74c1c53c9e12979afb382e90a198e6a4953d",
    "kit/channels/pilot_worker.py": "908cc256c8d32277ba3b43f8b71df724db4e9b3ef5ef8d52889e4ec44bd14741",
}
REFERENCE = {
    "reference/content_native.py": "217ecfd8f33fc80febb215da0987f41aacd84744089b049d4e535261002394fe",
    "reference/fixed_o300_records.py": "568fd17163ec31134b14ab0b565276b7a226395433517bff467e6ecd018cfa33",
}
ARM_ORDER = ("trace_plain_cold",) + ("trace_plain_warm",) * 5 + ("trace_self", "trace_marker")
BUDGETS = {"trace_plain_cold": 1, "trace_plain_warm": 6, "trace_self": 7, "trace_marker": 8}
ARM_START = {"trace_self": 6, "trace_marker": 7}
ARM_SECONDS = dict.fromkeys(ARM_START, 120)
PREVIOUS_RELEASE = 2735
PREVIOUS_ROW = "3e6ee2551cf26c30e65655e200c0a623e30c87a93048d0419a24b97283907085"
DEVICE_SHA = "36a64299184f01f34a8293adc476493b2d9a22496ea1fa9107cfb457569a5033"
EXTENSION = "trace_worker.TraceWorker"
TEXT = "Native KV first-block diagnostic on public inputs. One cold and five warm ordinary forwards, one self-feed and one marker. Up to 8 single-token requests. Zero updates. Sole launcher Cedar. Ledger writer Claude."
BOOK = "d8fd3ce7002381de496333ddb8f39bf78258f52aa7e009ca54a227836278a995"
PNG = "25204c2e092ce3412394c5d1679ddc4a5c2618881b117239173d6acb0a9cd652"
ENTRY = "operator/diagnostic_entry.py"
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
    # Mirrors signed content_native._engine(model). The extension is the only changed keyword.
    return dict(
        model=str(model), tokenizer=str(model), trust_remote_code=False, tensor_parallel_size=1,
        dtype="bfloat16", kv_cache_dtype="bfloat16", load_format="safetensors",
        enable_prefix_caching=False, enforce_eager=True, async_scheduling=False, max_num_seqs=1,
        max_model_len=1024, max_num_batched_tokens=1024, kv_cache_memory_bytes=1 << 30,
        mm_processor_cache_gb=0, seed=0,
        limit_mm_per_prompt={"image": {"count": 1, "height": 224, "width": 224}, "video": 0, "audio": 0},
        worker_extension_cls=extension,
    )


def check_driver(path):
    tree = ast.parse(path.read_bytes(), filename=str(path))
    functions = [n for n in tree.body if isinstance(n, ast.AsyncFunctionDef) and n.name == "evaluate"]
    require(len(functions) == 1, "missing async trace_wave.evaluate")
    args = functions[0].args
    require([a.arg for a in args.args] == ["engine", "inputs", "png_path", "out"]
            and [a.arg for a in args.kwonlyargs] == ["reservation", "assert_live", "can_start_arm"]
            and not (args.vararg or args.kwarg or args.defaults or args.posonlyargs)
            and args.kw_defaults[:2] == [None, None] and isinstance(args.kw_defaults[2], ast.Constant)
            and args.kw_defaults[2].value is None, "wrong signed science ABI")


def check_issue(issue):
    same(issue, ticket=TAG, node=NODE, image=IMAGE, gpu_uuid_sha256=GPU, launcher="Cedar",
         launcher_thread=CEDAR, ledger_writer="Claude", reserve_mib=12288, max_requests=len(ARM_ORDER),
         request_budgets=BUDGETS, arm_min_remaining_seconds=ARM_SECONDS, return_reserve_seconds=90)
    same(issue, window_minutes=30, minimum_start_seconds=360, reservation_text=TEXT,
         weight_updates=0, input_book_sha256=BOOK)
    for field in ("input_book_sha256", "science_device_sha256", "science_contract_sha256"):
        hash_field(issue[field], field)
    same(issue, kit_manifest_sha256=KIT, science_device_sha256=DEVICE_SHA,
         minimum_previous_release_number=PREVIOUS_RELEASE, minimum_previous_release_sha256=PREVIOUS_ROW)
    model = issue["model"]
    same(model, revision=REV, path=MODEL_PATH)
    require(len(model["files"]) == 10 and model["files"]["model.safetensors.index.json"] == MODEL_INDEX,
            "unexpected model inventory")


def register_science(science, issue):
    """Execute the signed pure plan from source, without importing the runtime or the worker."""
    book = pinned_json(science / "wave-inputs.json", issue["input_book_sha256"])
    require(sha(science / "event.png") == PNG, "different public PNG")
    sys.path.insert(0, str(science))
    try:
        for name in ("diag_plan", "native_attention", "trace_first_block"):
            module_at(name, science / (name + ".py"))
        plan = module_at("trace_plan", science / "trace_plan.py").plan
        rows = plan(book)
    finally:
        sys.path.remove(str(science))
    require(tuple(row["arm"] for row in rows) == ARM_ORDER, "different registered diagnostic order")
    ids = [r["row_id"] for r in rows]
    require(len(set(ids)) == len(rows) and all(isinstance(k, str) and re.fullmatch(r"[a-zA-Z0-9_-]+", k)
            for k in ids), "reused or invalid registered row ID")
    require([r["index"] for r in rows] == list(range(len(rows))), "different registered indices")
    for row in rows:
        require(len(row["ids"]) == 443 and 0 < len(row["lex"]) <= 443 and
                (row["start"], row["end"]) == (4, 389), "unregistered physical tokens or event span")
    return book, rows


def registration(rows):
    return [{"arm": row["arm"], "row_id": row["row_id"], "source_id": row["source_id"],
             "index": row["index"], "event": row["event"], "physical_tokens": len(row["ids"]),
             "lexical_tokens": len(row["lex"])} for row in rows]


def package(root, issue_sha):
    issue = pinned_json(root / "operator/ISSUE.json", issue_sha)
    check_issue(issue)
    files = issue["files"]
    required = {*OLD, *REFERENCE, ENTRY, "science/DEVICE.json"}
    require(required <= files.keys() and "operator/ISSUE.json" not in files, "incomplete or recursive ISSUE")
    for key, record in files.items():
        area, separator, name = key.partition("/")
        require(separator and name and area in {"science", "operator", "kit", "reference", "host"},
                "unknown package path")
        if area != "host":
            verify_member(root, key, record)
    for key, expected in (OLD | REFERENCE).items():
        same(files[key], sha256=expected)
    # The signed pilot's inventory is a literal. Registration can compare all ten pins without
    # importing PIL, opening a model, or touching a device. Image preflight verifies file bytes.
    pilot_source = ast.parse((root / "kit/channels/pilot_inputs.py").read_bytes())
    model_files = {"model.safetensors.index.json": MODEL_INDEX}
    for node in pilot_source.body:
        if isinstance(node, ast.Assign) and isinstance(node.targets[0], ast.Name):
            if node.targets[0].id in ("ASSETS", "SHARDS"):
                model_files.update(ast.literal_eval(node.value))
    same(issue["model"], files=model_files)
    science = root / "science"
    device = pinned_json(science / "DEVICE.json", issue["science_device_sha256"])
    actual = set()
    for path in science.rglob("*"):
        require(not path.is_symlink(), "symlink in clean science payload")
        if not path.is_dir():
            actual.add(path.relative_to(science).as_posix())
    require(actual == {key[8:] for key in files if key.startswith("science/")}
            == {"DEVICE.json", *device["files"]}, "science tree differs from signed inventory")
    require({"diag_plan.py", "trace_plan.py", "trace_first_block.py", "trace_worker.py", "trace_wave.py", "native_attention.py",
             "native_gate.py", "event.png", "wave-inputs.json", "DEVICE.json"} == actual, "incomplete diagnostic clean payload")
    for name, record in device["files"].items():
        same(files["science/" + name], bytes=record["bytes"], sha256=record["sha256"])
    check_driver(science / "trace_wave.py")
    inputs, rows = register_science(science, issue)
    order = [{k: row[k] for k in ("index", "arm", "row_id", "source_id", "event")} for row in rows]
    same(device, ticket="native-kv-diagnostic-02", rpc="native_trace", entry="trace_wave.evaluate",
         worker=EXTENSION, inputs_sha256=BOOK, image_sha256=PNG, maximum_requests=len(rows), order=order)
    return issue, inputs, rows


def module_at(name, path):
    module = import_module(name)
    require(Path(module.__file__).resolve() == path.resolve(), f"wrong imported {name}")
    return module


def runtime_inputs(root, issue, extension):
    # -02 loaded the in-image runtime. Neither a downloaded wheel nor a remote model is needed.
    versions = {k: metadata.version(k) for k in ("torch", "vllm", "transformers")}
    require(platform.machine() == "aarch64" and sys.byteorder == "little", "wrong target architecture")
    require(versions["vllm"].split("+")[0] == "0.32.0" and versions["torch"] == "2.13.0+cu130"
            and versions["transformers"] == "5.19.0", "different pinned image runtime")
    paths = [str(root / "science"), str(root / "kit/channels")]
    package_paths = {*paths, str(root / "reference"), str(root / "operator"), ""}
    sys.path[:] = paths + [path for path in sys.path if path not in package_paths]
    os.environ.update(PYTHONPATH=os.pathsep.join(paths), HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1",
                      VLLM_USE_V2_MODEL_RUNNER="0", VLLM_USAGE_STATS_NO_USAGE_STATS="1")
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

    def can_start_arm(self, arm):
        timing(self.job, "can_start_arm", arm=arm, row_id=None)
        require(self.entered and self.pending is None and arm in ARM_START and arm not in self.gates
                and self.taken == len(self.sent) == ARM_START[arm], "invalid optional arm boundary")
        remaining = self.fence.live()
        allow = remaining >= ARM_SECONDS[arm]
        self.gates[arm] = allow
        append(self.job / "arm-admission.jsonl", {**timestamp(), "arm": arm,
               "remaining_seconds": remaining, "allowed": allow})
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
        if arm in ARM_START and self.taken == ARM_START[arm]:
            require(self.gates.get(arm) is True, "optional arm lacks admission")
        self.measure("admit", arm=arm, row_id=row_id)
        self.pending = {"row": row}

    def measure(self, point, **fields):
        self.fence.live()
        sample = memory_sample(self.cuda)
        append(self.job / "cuda-checks.jsonl", {**sample, "point": point, **fields})
        sufficient(sample)
        self.fence.live()


def worker_identity(identity, device):
    same(identity, model_class="Gemma4ForConditionalGeneration", global_sites=[6, 12, 18, 24, 30],
         device_capability=device["sm"], gpu=device["name"])
    require(any("expert" in k and "nvfp4" in v.lower() for k, v in identity["packed_methods"].items()),
            "no executing NVFP4 expert")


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
        self.attached = False
        self.detached = False

    async def collective_rpc(self, method, *, args):
        action, data = args
        g = self.guard
        require(method == "native_trace" and action in {"attach", "arm", "take", "detach"},
                "unexpected diagnostic worker RPC")
        if action != "detach":
            g.fence.live()
        if action == "attach":
            require(not self.attached and not self.detached, "duplicate attach")
        else:
            require(self.attached and not self.detached, "worker not attached")
        if action == "arm":
            p = g.pending
            require(p is not None and "nonce" not in p, "no unsent row admission")
            row = p["row"]
            same(data, **{k: row[k] for k in ("arm", "row_id", "index", "source_id", "event")})
            nonce = data["nonce"]
            require(isinstance(nonce, str) and re.fullmatch(r"[0-9a-f]{32}", nonce) and nonce not in g.nonces,
                    "invalid or previously consumed nonce")
            expected_uid = f"native-trace-{row['arm']}-{row['row_id']}-{nonce}"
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
            worker_identity(reply[0], self.device)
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
        require(request_id == f"native-trace-{row['arm']}-{row['row_id']}-{nonce}" and request_id not in g.uids
                and prompt["cache_salt"] == nonce and prompt["multi_modal_uuids"] == {"image": nonce}
                and set(prompt["multi_modal_data"]) == {"image"} and prompt["prompt_token_ids"] == row["lex"],
                "different client identity or lexical prompt")
        require(sampling_params.n == 1 and sampling_params.max_tokens == 1 and sampling_params.temperature == 0
                and sampling_params.detokenize is False
                and sampling_params.extra_args == {"gemma_pilot": nonce, "native_kv_nonce": nonce}, "different physical sampling request")
        fields = {"arm": row["arm"], "row_id": row["row_id"], "uid": request_id, "nonce": nonce}
        g.measure("dispatch", **fields)
        p["uid"] = request_id
        g.uids.add(request_id)
        g.sent.append(fields)
        stream = self.engine.generate(prompt, sampling_params, request_id)

        async def observed():
            async for response in one_token_responses(stream, g.job, request_id, row["arm"], row["row_id"], nonce):
                if response.finished:
                    p["terminal"] = True
                    fields["token_id"] = int(response.outputs[0].token_ids[0])
                yield response

        return observed()


def scan_receipts(out, rows, *, partial, dispatches=None):
    """Close plan -> client intent -> actual dispatch/take -> worker ID -> exact on-disk bytes."""
    path = out / "receipts.jsonl"
    if partial and not path.exists():
        return {"intents": 0, "returns": 0, "open_uid": None}
    require(path.is_file() and not path.is_symlink(), "missing regular receipts file")
    intents = returned = 0
    opened = None
    model_seen = False
    names, nonces, backend_ids = set(), set(), set()
    with path.open("rb") as stream:
        for line in stream:
            if partial and not line.endswith(b"\n"):
                break
            r = parse(line)
            if "model" in r:
                require(not model_seen and intents == 0 and set(r) == {"model"}, "duplicate/late model header")
                model_seen = True
                continue
            require(model_seen and returned < len(rows), "receipt beyond registered order")
            row = rows[returned]
            same(r, **{k: row[k] for k in ("arm", "row_id", "index", "source_id", "event")})
            arm, rid, nonce, uid = r["arm"], r["row_id"], r["nonce"], r["uid"]
            name = f"{arm}-{rid}"
            require(isinstance(nonce, str) and re.fullmatch("[0-9a-f]{32}", nonce)
                    and uid == f"native-trace-{name}-{nonce}", "invalid client UID/nonce")
            if "request" in r:
                require("returned" not in r and opened is None and nonce not in nonces and r["request"] == name,
                        "reused, overlapping or differently named intent")
                nonces.add(nonce)
                opened = uid
                intents += 1
                continue
            same(r, returned=name)
            worker_uid = r["worker_uid"]
            require(opened == uid and isinstance(worker_uid, str) and worker_uid not in backend_ids
                    and (worker_uid == uid or (worker_uid.startswith(uid + "-") and len(worker_uid) > len(uid)+1)),
                    "incorrect client/backend UID pairing")
            require(type(r["argmax"]) is int and 0 <= r["argmax"] < 262144, "invalid returned token")
            file = out / (name + ".pt")
            require(not file.is_symlink() and file.is_file(), "missing physical payload")
            same(r, sha256=sha(file))
            if dispatches is not None:
                require(returned < len(dispatches), "receipt without hardware dispatch")
                same(dispatches[returned], arm=arm, row_id=rid, uid=uid, nonce=nonce, token_id=r["argmax"],
                     worker_payload_sha256=r["sha256"])
            backend_ids.add(worker_uid)
            names.add(file.name)
            returned += 1
            opened = None
    if not partial:
        require(model_seen and opened is None and dispatches is not None and returned == len(dispatches)
                and {p.name for p in out.glob("*.pt")} == names, "open intent or physical file count differs")
    return {"intents": intents, "returns": returned, "open_uid": opened, "receipts_sha256": sha(path)}


def wave_outcome(out, result, guard):
    rows = guard.rows
    receipts = scan_receipts(out, rows, partial=False, dispatches=guard.sent)
    n = receipts["returns"]
    status = parse((out / "wave-status.json").read_bytes())
    same(status, intents=n, returned=n)
    outcome = status["outcome"]
    require(guard.entered and guard.pending is None and guard.taken == n and type(result) is bool,
            "evaluator returned without closing all dispatches")
    if outcome == "boundary_stop":
        require(result and n in ARM_START.values() and guard.gates.get(rows[n]["arm"]) is False,
                "unwitnessed whole-arm boundary")
    elif outcome == "numerical_stop":
        require(result is False and 1 <= n <= len(rows), "unregistered numerical stop")
    else:
        require(outcome == "complete" and result and n == len(rows), "invalid complete return")
    last = rows[n if outcome == "boundary_stop" else n - 1]
    same(status, arm=last["arm"], row_id=last["row_id"])
    same(status, completed_arms=[row["arm"] for i, row in enumerate(rows[:n])
                                if i + 1 == len(rows) or rows[i + 1]["arm"] != row["arm"]])
    # The frozen driver records a failed raw row before writing any passing-row summary.
    failed = outcome == "numerical_stop"
    passed = n - int(failed)
    reports = {"ordinary.json": passed >= 6, "trace_self.json": passed >= 7,
               "trace_marker.json": passed == 8, "downstream-failure.json": failed}
    for name, expected in reports.items():
        path = out / name
        require(not path.is_symlink() and path.is_file() == expected, "wrong report scope: " + name)
        if not expected:
            continue
        report = parse(path.read_bytes())
        if name == "downstream-failure.json":
            same(report, index=n - 1, arm=last["arm"])
            require(isinstance(report["mismatches"], dict) and type(report["intervention_ok"]) is bool and
                    (report["mismatches"] or not report["intervention_ok"]), "unwitnessed numerical stop")
        elif name == "ordinary.json":
            require(len(report["cold_against_warm"]) == 5 and len(report["within_warm"]) == 10 and
                    len(report["emissions"]) == 6, "wrong ordinary trace denominator")
        else:
            same(report, downstream_checked=True, last_position=442)
    counts = Counter(r["arm"] for r in rows[:n])
    return {"outcome": outcome, "observed": {a: counts[a] for a in dict.fromkeys(ARM_ORDER)}, "returned": n,
            "science_status_sha256": sha(out / "wave-status.json"), "scientific_return": result, **receipts}


def bindings(root, runtime):
    from vllm.engine.arg_utils import AsyncEngineArgs
    from vllm.v1.engine.async_llm import AsyncLLM

    driver = module_at("trace_wave", root / "science/trace_wave.py")
    worker = module_at("trace_worker", root / "science/trace_worker.py").TraceWorker
    module_at("pilot_worker", root / "kit/channels/pilot_worker.py")
    require(worker.__module__ + "." + worker.__qualname__ == EXTENSION
            and callable(worker.native_trace) and inspect.iscoroutinefunction(driver.evaluate),
            "wrong scientific worker or evaluator")
    # Import and bind the actual image ABI on CPU. from_engine_args is called only by run.
    inspect.signature(AsyncEngineArgs).bind(**runtime["engine_options"])
    inspect.signature(driver.evaluate).bind(None, None, None, None, reservation=None,
                                            assert_live=None, can_start_arm=None)
    runtime["worker_extension_sha256"] = sha(root / "science/trace_worker.py")
    runtime["pilot_worker_sha256"] = OLD["kit/channels/pilot_worker.py"]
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
            result["partial_receipts"] = scan_receipts(job / "wave", rows, partial=True)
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


def preflight(root, issue, rows):
    require(os.environ.get("CUDA_VISIBLE_DEVICES") == "" and
            os.environ.get("NVIDIA_VISIBLE_DEVICES") in {"void", "none", ""}, "CPU-only runc visibility required")
    runtime = runtime_inputs(root, issue, EXTENSION)
    bindings(root, runtime)
    import torch
    require(not torch.cuda.is_initialized(), "CPU qualification initialized CUDA")
    return {**runtime, "ticket": TAG, "mode": "preflight", "business_requests": 0, "weight_updates": 0,
            "registered": registration(rows), "cuda_initialized": False, "engine_created": False, "input_book_sha256": BOOK,
            "science_device_sha256": issue["science_device_sha256"], "pid": os.getpid()}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("register", "preflight", "run"))
    mode = parser.parse_args().mode
    pins = get_pins(mode)
    issue, inputs, rows = package(ROOT, pins["ISSUE"])
    require(Path(__file__).resolve() == ROOT / ENTRY, "wrong container entrypoint")
    if mode == "register":
        result = {"ticket": TAG, "mode": mode, "input_book_sha256": BOOK, "registered": registration(rows),
                  "science_device_sha256": issue["science_device_sha256"], "business_requests": 0}
    elif mode == "preflight":
        result = preflight(ROOT, issue, rows)
    else:
        result = run(ROOT, issue, inputs, rows, pins)
    print(json.dumps(result, sort_keys=True, allow_nan=False), flush=True)


if __name__ == "__main__":
    main()
