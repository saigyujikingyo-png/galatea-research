"""Container-only expert qualification and per-request physical witnesses. Inlined by pack_expert."""
from functools import wraps
import io
import multiprocessing
from threading import Lock


def expert_generate_source(cls):
    method = vars(cls)["generate"]
    name = method.__module__ + "." + method.__qualname__
    source = sha(Path(inspect.getsourcefile(method)))
    require(name == "vllm.v1.engine.async_llm.AsyncLLM.generate" and
            source == EXPERT["image_files"]["v1/engine/async_llm.py"] and inspect.isasyncgenfunction(method),
            "unexpected original public generate method")
    return name, source


@contextmanager
def expert_generate_registration(cls, job):
    """Observe calls on the original API, including any during construction, until shutdown."""
    original = vars(cls)["generate"]
    name, source = expert_generate_source(cls)
    path = job / "expert-generates.jsonl"
    identity = {"ticket": TAG, "pid": os.getpid(), "birth_ticks": Path("/proc/self/stat").read_text().rsplit(")",1)[1].split()[19],
                "boot_id": expert_boot_id(), "method": name, "source_sha256": source}
    state = {"uids": [], "phase": "engine_initialization"}
    signature = inspect.signature(original)
    lock = Lock()
    receiving = True
    intact = True

    @wraps(original)
    def observed(self, *args, **kwargs):
        nonlocal intact
        uid = signature.bind(self, *args, **kwargs).arguments["request_id"]
        with lock:
            require(receiving and intact, "public generate observer is closed or incomplete")
            intact = False
            stream = original(self, *args, **kwargs)
            index = len(state["uids"])
            append(path, {"event": "call", "index": index, "uid": uid, "phase": state["phase"], **timestamp()})
            state["uids"].append(uid)
            intact = True
            return stream

    cls.generate = observed
    try:
        put(path, {"event": "armed", **identity, **timestamp()})
        try:
            yield state
        finally:
            with lock:
                receiving = False
                if intact:
                    append(path, {"event": "closed", "calls": len(state["uids"]), **timestamp()})
    finally:
        cls.generate = original


def expert_engine_options(root, original):
    science = module_at("expert_repair", root / "science/expert_repair.py")
    selected = science.engine_options(original, arm=EXPERT["arm"])
    require(selected == {**original, "moe_backend": EXPERT["option"], "worker_extension_cls": EXPERT["extension"]},
            "scientific selector changed other original engine options")
    return selected


def expert_extension(root):
    science = module_at("expert_repair", root / "science/expert_repair.py")
    worker = getattr(science, EXPERT["extension"].split(".")[1])
    base = module_at("trace_worker", root / "science/trace_worker.py").TraceWorker
    require(issubclass(worker, base) and callable(worker.native_trace) and worker.native_trace is not base.native_trace,
            "extension does not observe the real trace worker")
    return worker


def expert_args(cls, options):
    from vllm.config import KernelConfig
    args = cls(**options)
    require(type(args.kernel_config) is KernelConfig, "constructor did not produce the installed KernelConfig")
    receipt = {"class": type(args).__module__ + "." + type(args).__qualname__,
               "worker_extension_cls": args.worker_extension_cls, "moe_backend": args.moe_backend,
               "kernel_config_class": type(args.kernel_config).__module__ + "." + type(args.kernel_config).__qualname__,
               "kernel_config_is_native": type(args.kernel_config) is KernelConfig,
               "kernel_config_source_sha256": sha(Path(inspect.getsourcefile(KernelConfig))), "kernel_backend_at_constructor": args.kernel_config.moe_backend}
    require(receipt["class"] == "vllm.engine.arg_utils.AsyncEngineArgs" and receipt["worker_extension_cls"] == EXPERT["extension"]
            and receipt["moe_backend"] == EXPERT["option"], "wrong constructed AsyncEngineArgs")
    return args, receipt


def expert_image_sources():
    import vllm
    folder = Path(vllm.__file__).resolve().parent
    actual = {rel: sha(folder / rel) for rel in EXPERT["image_files"]}
    require(actual == EXPERT["image_files"], "original installed expert backend/ABI differs")
    return actual


def expert_spawn_child(pipe, root, issue, options, check_image):
    with pipe:
        inherited = list(sys.path)
        entry = Path(sys.modules["__main__"].__file__).resolve()
        require(__name__ == "__mp_main__" and entry == root / ENTRY == Path(__file__).resolve(), "different spawned main")
        origins = {}
        for key, meta in issue["files"].items():
            if key.endswith(".py") and key.startswith(("science/", "kit/")):
                path = root / key
                module = module_at(path.stem, path)
                require(Path(module.__spec__.origin).resolve() == path and sha(path) == meta["sha256"], "wrong import " + key)
                origins[key] = meta["sha256"]
        extension = expert_extension(root)
        selected = expert_engine_options(root, engine_options(root / "models/gemma", EXTENSION))
        require(selected == options, "spawned selector differs from parent")
        rec = method = None
        if check_image:
            from vllm.engine.arg_utils import AsyncEngineArgs
            from vllm.v1.engine.async_llm import AsyncLLM
            _, rec = expert_args(AsyncEngineArgs, selected)
            method = list(expert_generate_source(AsyncLLM))
        import torch
        require(not torch.cuda.is_initialized(), "CPU spawn initialized CUDA")
        pipe.send({"ticket": TAG, "arm": EXPERT["arm"], "main": __name__, "method": multiprocessing.get_start_method(),
                   "pid": os.getpid(), "ppid": os.getppid(), "entry": str(entry), "entry_sha256": sha(entry),
                   "worker_extension_cls": extension.__module__ + "." + extension.__qualname__, "origins": origins, "sys_path": inherited, "cwd": os.getcwd(), "isolated": sys.flags.isolated,
                   "no_bytecode": sys.dont_write_bytecode, "cuda_initialized": False, "args": rec, "generate_source": method})


def expert_spawn(root, issue, options, *, check_image):
    require(os.environ.get("CUDA_VISIBLE_DEVICES") == "" and os.environ.get("NVIDIA_VISIBLE_DEVICES") in ("void","none","")
            and sys.flags.isolated and sys.dont_write_bytecode, "requires isolated python -I -B on CPU")
    parent_path = list(sys.path)
    paths = [str(root/"science"),str(root/"kit/channels"),str(root/"operator")]
    require(parent_path[:3] == paths and all(parent_path.count(p) == 1 for p in paths) and
            "" not in parent_path and str(root/"reference") not in parent_path and os.environ["PYTHONPATH"] == os.pathsep.join(paths),
            "different production search path")
    ctx = multiprocessing.get_context("spawn")
    reader, writer = ctx.Pipe(False)
    child = ctx.Process(target=expert_spawn_child, args=(writer, root, issue, options, check_image))
    try:
        child.start()
        writer.close()
        require(reader.poll(100), "expert spawn timed out")
        proof = reader.recv()
        child.join(10)
        require(child.exitcode == 0 and proof["pid"] == child.pid and proof["ppid"] == os.getpid()
                and proof["sys_path"] == parent_path and proof["cwd"] == os.getcwd(), "unbound spawned worker qualification")
        return proof
    finally:
        writer.close()
        reader.close()
        if child.pid is not None and child.is_alive():
            child.kill()
            child.join()
        child.close()


def check_expert_take(blob, pending, job, worker_process):
    import torch
    row = pending["row"]
    try:
        result = torch.load(io.BytesIO(blob), map_location="cpu", weights_only=True)
        summary = expert_row(result, row, pending["uid"], pending["nonce"], worker_process)
        append(job / "expert-witness.jsonl", {**summary, "sha256": digest(blob), **timestamp()})
    except BaseException:
        # The frozen driver has not yet received the RPC return. Preserve the very first bytes.
        with (job / "wave" / (row["arm"]+"-"+row["row_id"]+".pt")).open("xb") as f:
            f.write(blob)
        raise
