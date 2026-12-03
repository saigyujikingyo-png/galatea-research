"""Cedar's one-shot native-KV container entry. Only the run path imports CUDA/vLLM."""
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


TAG = "native-kv-ladder-b-w01-r01"
NODE = "compute-3188.example.invalid"
CEDAR = "deployment-ebc25987700d"
IMAGE = "sha256:4ceb6c60eed291c1d179c35674bd8ece7acfd4f9abe8b9be83a6a4dcc3c70ea2"
GPU = "cb4da630878ae4bd25f497f70a7db07ef39e1149be83f3fbcac9106a38460077"
REV = "a19cfe00be84568a6867111c9a68c9c44fdcffe6"
BASE = "site-data/project/"
MODEL_PATH = BASE + "dual-gemma-native-pair-decomp-r02/model-view"
PHYSICAL = BASE + TAG + "/physical-01"
STAGING = BASE + TAG + "-inputs/prepare-01"
TEXT = ("Native KV ladder on public inputs. One frozen engine and one physical run. "
        "Up to 208 single-token requests. Zero updates. Sole launcher Cedar. Ledger writer Claude.")
BOOK = "d8fd3ce7002381de496333ddb8f39bf78258f52aa7e009ca54a227836278a995"
PNG = "25204c2e092ce3412394c5d1679ddc4a5c2618881b117239173d6acb0a9cd652"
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
SCIENCE = "472b2741df9a16668919185be58f74684e33357db289c48c9abca9aa70db3ba9"
CONTRACT = "ee51c812050b5c36f34dc6f5a794aaf9db6f114ecfe25194d96e4759de7454cb"
EXTENSION = "worker.NativeLadderWorker"
ARMS = {"capture": 8, "stock": 32, "repeat": 32, "self_feed": 8,
        "C0": 32, "L0": 32, "L1": 32, "L2": 32}
ARM_SECONDS = {"L0": 300, "L1": 300, "L2": 300}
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


def engine_options(model):
    # Mirrors signed content_native._engine(model). The extension is the only changed keyword.
    return dict(
        model=str(model), tokenizer=str(model), trust_remote_code=False, tensor_parallel_size=1,
        dtype="bfloat16", kv_cache_dtype="bfloat16", load_format="safetensors",
        enable_prefix_caching=False, enforce_eager=True, async_scheduling=False, max_num_seqs=1,
        max_model_len=1024, max_num_batched_tokens=1024, kv_cache_memory_bytes=1 << 30,
        mm_processor_cache_gb=0, seed=0,
        limit_mm_per_prompt={"image": {"count": 1, "height": 224, "width": 224}, "video": 0, "audio": 0},
        worker_extension_cls=EXTENSION,
    )


def check_driver(path):
    tree = ast.parse(path.read_bytes(), filename=str(path))
    functions = [n for n in tree.body if isinstance(n, ast.AsyncFunctionDef) and n.name == "evaluate"]
    require(len(functions) == 1, "missing async first_wave.evaluate")
    args = functions[0].args
    require([a.arg for a in args.args] == ["engine", "inputs", "png_path", "out"]
            and [a.arg for a in args.kwonlyargs] == ["reservation", "assert_live", "can_start_arm"]
            and not (args.vararg or args.kwarg or args.defaults or args.posonlyargs)
            and args.kw_defaults[:2] == [None, None] and isinstance(args.kw_defaults[2], ast.Constant)
            and args.kw_defaults[2].value is None, "wrong signed science ABI")


def package(root, issue_sha):
    issue = pinned_json(root / "operator/ISSUE.json", issue_sha)
    same(issue, ticket=TAG, node=NODE, image=IMAGE, gpu_uuid_sha256=GPU, launcher="Cedar",
         launcher_thread=CEDAR, ledger_writer="Claude", reservation_text=TEXT, window_minutes=45,
         reserve_mib=12288, max_requests=208, input_book_sha256=BOOK, return_reserve_seconds=90,
         minimum_start_seconds=600, arm_min_remaining_seconds=ARM_SECONDS)
    same(issue, science_device_sha256=SCIENCE, science_contract_sha256=CONTRACT)
    model = issue["model"]
    same(model, revision=REV, path=MODEL_PATH)
    require(len(model["files"]) == 10 and model["files"]["model.safetensors.index.json"] == MODEL_INDEX,
            "unexpected model inventory")
    files = issue["files"]
    required = {*OLD, *REFERENCE, "operator/ladder_entry.py", "science/DEVICE.json"}
    require(required <= files.keys() and "operator/ISSUE.json" not in files, "incomplete or self-referential ISSUE")
    for key, record in files.items():
        area = key.partition("/")[0]
        require(area in {"science", "operator", "kit", "reference", "host"} and "/" in key, "unknown package root")
        if area == "host":
            continue  # Host-only files are verified on the other side of the bind mounts.
        verify_member(root, key, record)
    for key, expected in OLD.items():
        same(files[key], sha256=expected)
    for key in REFERENCE:
        same(files[key], sha256=REFERENCE[key])
    if "kit_manifest_sha256" in issue:
        same(issue, kit_manifest_sha256=KIT)
    science = root / "science"
    device = pinned_json(science / "DEVICE.json", issue["science_device_sha256"])
    require({"first_wave.py", "worker.py", "native_attention.py", "event.png", "wave-inputs.json"}
            <= device["files"].keys(), "incomplete science payload")
    actual = set()
    for path in science.rglob("*"):
        require(not path.is_symlink(), "symlink in clean science payload")
        if not path.is_dir():
            actual.add(path.relative_to(science).as_posix())
    names = {key[8:] for key in files if key.startswith("science/")}
    require(names == actual == {"DEVICE.json", *device["files"]}, "science tree differs from both manifests")
    for name, record in device["files"].items():
        same(files["science/" + name], bytes=record["bytes"], sha256=record["sha256"])
    same(files["science/event.png"], sha256=PNG)
    same(files["science/wave-inputs.json"], sha256=BOOK)
    check_driver(science / "first_wave.py")
    inputs = parse((science / "wave-inputs.json").read_bytes())
    require(len(inputs["capture"]) == 8 and len({row["id"] for row in inputs["questions"]}) ==
            len(inputs["questions"]) == 32, "wrong input cardinality")
    return issue, inputs


def module_at(name, path):
    module = import_module(name)
    require(Path(module.__file__).resolve() == path.resolve(), f"wrong imported {name}")
    return module


def runtime_inputs(root, issue):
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
            "engine_options": engine_options(root / "models/gemma")}


def uuid_hash(value):
    return digest(str(UUID(value.lower().removeprefix("gpu-"))).encode("ascii"))


def utc(text):
    require(isinstance(text, str) and re.fullmatch(
        r"\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}(?:\.\d{1,6})?(?:Z|\+00:00)", text), "expected UTC instant")
    return datetime.fromisoformat(text)


def reservation(lease, qualified, issue, pins):
    same(lease, ticket=TAG, node=NODE, owner="Cedar", owner_thread=CEDAR, ledger_writer="Claude",
         physical_directory=PHYSICAL, issue_sha256=pins["ISSUE"], input_book_sha256=BOOK,
         science_device_sha256=issue["science_device_sha256"], qualified_sha256=pins["QUALIFIED"],
         row_sha256=pins["ROW"])
    same(lease["validated_parameters"], MODEL=issue["model"])
    require(uuid_hash(lease["gpu_uuid"]) == GPU, "wrong reserved GPU")
    require(type(lease["number"]) is int and type(lease["previous_release_number"]) is int
            and 0 < lease["previous_release_number"] < lease["number"], "wrong reservation predecessor")
    for key in ("previous_release_sha256", "book_before_sha256", "book_after_sha256", "package_sha256",
                "admission_sha256", "admission_receipt_sha256"):
        hash_field(lease[key], key)
    for env_key, key in (("PACKAGE", "package_sha256"), ("ADMISSION", "admission_sha256"),
                         ("ADMISSION_RECEIPT", "admission_receipt_sha256")):
        if env_key in pins:
            same(lease, **{key: pins[env_key]})
    start, end = utc(lease["utc"]), utc(lease["until"])
    require(end - start == timedelta(minutes=45), "wrong reservation duration")
    row = f"{lease['utc']} RESERVED until {lease['until']} | {TEXT} | Spark B | {TAG}"
    require(lease["row"] == row and digest(row.encode()) == pins["ROW"], "wrong exact ledger row")
    same(qualified, ticket=TAG, node=NODE, image=IMAGE, directory=STAGING, issue_sha256=pins["ISSUE"],
         package_sha256=lease["package_sha256"], input_book_sha256=BOOK,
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
    def __init__(self, fence, cuda, inputs, self_feed):
        self.fence, self.cuda = fence, cuda
        self.job = fence.root / "job"
        self.questions = {row["id"]: row for row in inputs["questions"]}
        self.capture = inputs["capture"]
        self.self_feed = set(self_feed)
        require(len(self.self_feed) == 8 and self.self_feed <= self.questions.keys(), "wrong self-feed panel")
        self.counts = Counter()
        self.sent = set()
        self.allowed = set()
        self.pending = None

    def can_start_arm(self, arm):
        timing(self.job, "can_start_arm", arm=arm, row_id=None)
        require(arm in ARM_SECONDS and not self.pending and arm not in self.allowed, "invalid optional boundary")
        require(self.counts["C0"] == 32, "incomplete C0")
        same(parse((self.job / "wave/c0.json").read_bytes()), **{"pass": True, "measured": 32})
        if arm in ("L1", "L2"):
            require(self.counts["L0"] == 32, "incomplete L0")
            same(parse((self.job / "wave/l0.json").read_bytes()), **{"pass": True, "measured": 32})
        if arm == "L2":
            require(self.counts["L1"] == 32, "incomplete L1")
        remaining = self.fence.live()
        allow = remaining >= ARM_SECONDS[arm]
        append(self.job / "arm-admission.jsonl", {"arm": arm, "remaining_seconds": remaining, "allowed": allow,
                                                 **timestamp()})
        if allow:
            self.allowed.add(arm)
        return allow

    def plan(self, arm, row_id):
        rows = self.capture if arm == "capture" else self.questions
        require(arm in ARMS and row_id in rows and (arm, row_id) not in self.sent
                and not self.pending and self.counts[arm] < ARMS[arm], "unregistered or repeated request")
        if arm != "capture":
            require(self.counts["capture"] == 8, "incomplete blind captures")
        if arm == "repeat":
            require(("stock", row_id) in self.sent, "repeat before corresponding stock")
        if arm == "self_feed":
            require(self.counts["stock"] == self.counts["repeat"] == 32
                    and row_id in self.self_feed, "unregistered/early self-feed")
        if arm == "C0":
            require(self.counts["self_feed"] == 8, "C0 before all eight self-feeds")
        if arm in ARM_SECONDS:
            require(arm in self.allowed, "optional arm has no whole-arm admission")
        return rows[row_id]

    def assert_live(self, reservation, *, arm=None, row_id=None):
        timing(self.job, "assert_live", arm=arm, row_id=row_id)
        require(reservation == self.fence.bound, "changed callback reservation")
        self.fence.live()
        if arm is None:
            require(row_id is None, "unpaired row callback")
            self.measure("evaluate")
            return
        row = self.plan(arm, row_id)
        self.measure("admit", arm=arm, row_id=row_id)
        self.pending = {"arm": arm, "row_id": row_id, "row": row}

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
    """The science API uses only collective_rpc and generate. No second attach or model call."""
    def __init__(self, engine, guard, runtime, device):
        self.engine, self.guard = engine, guard
        self.runtime, self.device = runtime, device

    async def collective_rpc(self, method, *, args):
        action, data = args
        require(method == "native_ladder" and action in {"attach", "arm", "take", "detach"}, "unexpected worker RPC")
        pending = self.guard.pending
        if action != "detach":
            self.guard.fence.live()
        if action == "arm":
            require(pending and "nonce" not in pending, "no unsent row admission")
            row = pending["row"]
            same(data, arm=pending["arm"], row_id=pending["row_id"], event=row["event"],
                 ids=row["ids"], start=row["start"], end=row["end"])
            require(re.fullmatch("[a-f0-9]{32}", data["nonce"]), "wrong request nonce")
            pending["nonce"] = data["nonce"]
        if action == "take":
            require(pending and pending.get("dispatched"), "worker take without a dispatch")
        result = await self.engine.collective_rpc(method, args=args)
        require(len(result) == 1, "expected one engine worker")
        if action == "attach":
            put(self.guard.job / "engine-identity.json", {**self.runtime, "worker": result[0],
                "device": self.device, "executor_pid": os.getpid(), "utc": utc_now().isoformat()})
            worker_identity(result[0], self.device)
        if action == "take":
            self.guard.pending = None
        return result

    def generate(self, prompt, sampling_params, request_id):
        g = self.guard
        pending = g.pending
        require(pending and "nonce" in pending and not pending.get("dispatched"), "unarmed or duplicate generate")
        nonce, arm, row_id = pending["nonce"], pending["arm"], pending["row_id"]
        prefix = "c0" if arm == "C0" else arm
        require(request_id == f"native-kv-{prefix}-{row_id}-{nonce}" and prompt["cache_salt"] == nonce
                and prompt["multi_modal_uuids"] == {"image": nonce} and set(prompt["multi_modal_data"]) == {"image"}
                and prompt["prompt_token_ids"] == pending["row"]["lex"] and len(pending["row"]["ids"]) < 1024,
                "client identity or full prompt changed")
        require(sampling_params.n == 1 and sampling_params.max_tokens == 1 and sampling_params.temperature == 0
                and sampling_params.extra_args == {"gemma_pilot": nonce, "native_kv_nonce": nonce},
                "unexpected physical sampling request")
        # arm is an awaited worker RPC. Reobserve memory and the cutoff at the actual dispatch.
        g.measure("dispatch", arm=arm, row_id=row_id, uid=request_id, nonce=nonce)
        pending["dispatched"] = True
        g.counts[arm] += 1
        g.sent.add((arm, row_id))
        stream = self.engine.generate(prompt, sampling_params, request_id)
        return one_token_responses(stream, g.job, request_id, arm, row_id, nonce)


def wave_outcome(out, result, counts):
    s = parse((out / "wave-status.json").read_bytes())
    n = sum(counts.values())
    same(s, intents=n, returned=n)
    outcome = s["outcome"]
    require(type(result) is bool and ((outcome == "numerical_stop" and result is False)
            or (outcome in {"boundary_stop", "complete"} and result is True)), "wrong science return/outcome")
    require(all(counts.get(arm, 0) == cap for arm, cap in ARMS.items() if arm not in ARM_SECONDS),
            "incomplete C0 population")
    if outcome == "numerical_stop":
        require((n == 112 and s["c0_pass"] is False and s["l0_pass"] is None)
                or (113 <= n <= 144 and s["c0_pass"] is True and s["l0_pass"] is False
                    and counts["L0"] == n - 112), "invalid numerical-stop denominator")
    else:
        require(s["c0_pass"] is True and (s["l0_pass"] is True if n >= 144 else s["l0_pass"] is None),
                "unpassed prerequisite")
        require(n == 208 if outcome == "complete" else n in (112, 144, 176, 208), "invalid whole-arm boundary")
    return {"outcome": outcome, "observed": dict(counts), "returned": n,
            "science_status_sha256": sha(out / "wave-status.json"), "scientific_return": result}


def bindings(root, runtime):
    from vllm.engine.arg_utils import AsyncEngineArgs
    from vllm.v1.engine.async_llm import AsyncLLM

    driver = module_at("first_wave", root / "science/first_wave.py")
    worker = module_at("worker", root / "science/worker.py").NativeLadderWorker
    module_at("pilot_worker", root / "kit/channels/pilot_worker.py")
    require(worker.__module__ + "." + worker.__qualname__ == EXTENSION
            and callable(worker.native_ladder) and inspect.iscoroutinefunction(driver.evaluate),
            "wrong scientific worker or evaluator")
    # Import and bind the actual image ABI on CPU. from_engine_args is called only by run.
    inspect.signature(AsyncEngineArgs).bind(**runtime["engine_options"])
    inspect.signature(driver.evaluate).bind(None, None, None, None, reservation=None,
                                            assert_live=None, can_start_arm=None)
    runtime["worker_extension_sha256"] = sha(root / "science/worker.py")
    runtime["pilot_worker_sha256"] = OLD["kit/channels/pilot_worker.py"]
    return driver, AsyncEngineArgs, AsyncLLM


def scan_receipts(out, *, partial):
    path = out / "receipts.jsonl"
    if not path.is_file() and partial:
        return {"intents": 0, "returns": 0, "open_uid": None}
    intents = returned = 0
    pending = None
    seen = set()
    with path.open("rb") as stream:
        for line in stream:
            if partial and not line.endswith(b"\n"):
                break
            item = parse(line)
            if "reservation" in item:
                continue
            uid = item["uid"]
            if "request" in item:
                require(pending is None and uid not in seen, "duplicate/overlapping client intent")
                seen.add(uid)
                pending = uid
                intents += 1
            else:
                worker_uid = item["worker_uid"]
                require("returned" in item and pending == uid
                        and (worker_uid == uid or worker_uid.startswith(uid + "-")), "backend/client UID mismatch")
                pending = None
                returned += 1
    require(partial or pending is None, "unreturned client intent")
    return {"intents": intents, "returns": returned, "open_uid": pending, "receipts_sha256": sha(path)}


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


async def physical(root, issue, inputs, fence, bound):
    job = root / "job"
    out = job / "wave"
    engine = None
    try:
        with business_timer(fence):
            runtime = runtime_inputs(root, issue)
            driver, Args, AsyncLLM = bindings(root, runtime)
            require(fence.live() >= issue["minimum_start_seconds"], "under 600 seconds at business startup")
            import torch
            device = board(torch.cuda, bound["gpu_uuid"])
            admission = {**memory_sample(torch.cuda), "reservation": bound, "host_kib": host_memory(),
                         "gpu_uuid_sha256": device["uuid_sha256"], "pid": os.getpid()}
            put(job / "wave-admission-memory.json", admission)
            sufficient(admission)
            guard = LiveGuard(fence, torch.cuda, inputs, driver.SELF_FEED_IDS)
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
            require(guard.pending is None, "driver returned with an armed request")
            terminal = wave_outcome(out, result, guard.counts)
            receipts = scan_receipts(out, partial=False)
            require(receipts["intents"] == receipts["returns"] == terminal["returned"], "receipt count mismatch")
            terminal.update(receipts, science_finished_utc=finish["utc"],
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
    need = ["ISSUE"] if mode == "preflight" else ["ISSUE", "LEASE", "ROW", "QUALIFIED"]
    if mode == "run":
        need.extend(k for k in ("PACKAGE", "ADMISSION", "ADMISSION_RECEIPT")
                    if f"LADDER_{k}_SHA256" in os.environ)
    return {k: hash_field(os.environ.get(f"LADDER_{k}_SHA256"), k) for k in need}


def claim(job, bound):
    for name in ("wave", "wave-terminal.json", "wave-admission-memory.json",
                 "engine-config.json", "engine-identity.json", "cuda-checks.jsonl", "arm-admission.jsonl",
                 "wave-timing.jsonl", "wave-rejected-responses.jsonl"):
        require(not os.path.lexists(job / name), "existing physical evidence: " + name)
    put(job / "wave-started.json", {"ticket": TAG, "reservation": bound, "utc": utc_now().isoformat(),
                                    "pid": os.getpid(), "stage": "wave"})


def run(root, issue, inputs, pins):
    require(socket.gethostname() == NODE and os.environ.get("LADDER_OUT", "/job/wave") == "/job/wave",
            "wrong container hostname or output")
    bound = reservation(pinned_json(root / "lease.json", pins["LEASE"]),
                        pinned_json(root / "qualified.json", pins["QUALIFIED"]), issue, pins)
    fence = BusinessFence(root, bound)
    require(fence.live() >= issue["minimum_start_seconds"], "under 600 seconds at business startup")
    job = root / "job"
    claim(job, bound)
    def terminate(signum, frame):
        raise InterruptedError(f"container received signal {signum}")
    old_handler = signal.signal(signal.SIGTERM, terminate)
    try:
        result = asyncio.run(physical(root, issue, inputs, fence, bound))
    except BaseException as error:
        result = {"outcome": "interrupted", "error": type(error).__name__, "detail": str(error),
                  "notes": getattr(error, "__notes__", [])}
        try:
            result["partial_receipts"] = scan_receipts(job / "wave", partial=True)
        except Exception as partial_error:
            result["partial_receipts_error"] = str(partial_error)
        try:
            put(job / "wave-terminal.json", {**result, "reservation": bound, "utc": utc_now().isoformat()})
        except Exception as record_error:
            error.add_note(f"failed to record interruption: {record_error!r}")
        raise
    finally:
        signal.signal(signal.SIGTERM, old_handler)
    result.update(reservation=bound, utc=utc_now().isoformat())
    put(job / "wave-terminal.json", result)
    return result


def preflight(root, issue):
    require(os.environ.get("CUDA_VISIBLE_DEVICES") == "" and
            os.environ.get("NVIDIA_VISIBLE_DEVICES") in {"void", "none", ""}, "CPU-only runc visibility required")
    runtime = runtime_inputs(root, issue)
    bindings(root, runtime)
    import torch
    require(not torch.cuda.is_initialized(), "CPU qualification initialized CUDA")
    return {**runtime, "ticket": TAG, "mode": "preflight", "business_requests": 0, "weight_updates": 0,
            "cuda_initialized": False, "engine_created": False, "input_book_sha256": BOOK,
            "science_device_sha256": issue["science_device_sha256"], "pid": os.getpid()}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("preflight", "run"))
    mode = parser.parse_args().mode
    pins = get_pins(mode)
    issue, inputs = package(ROOT, pins["ISSUE"])
    require(Path(__file__).resolve() == ROOT / "operator/ladder_entry.py", "wrong container entrypoint")
    result = preflight(ROOT, issue) if mode == "preflight" else run(ROOT, issue, inputs, pins)
    print(json.dumps(result, sort_keys=True, allow_nan=False), flush=True)


if __name__ == "__main__":
    main()
