"""Run inside the pinned image under the signed single-station watchdog."""
import asyncio
from contextlib import aclosing, contextmanager
from datetime import datetime, timezone
import hashlib
import inspect
from functools import wraps
from importlib import metadata
import json
import os
from pathlib import Path
import socket
import sys
from time import monotonic_ns
from uuid import uuid4

sys.path.insert(0,str(Path(__file__).resolve().parent))
from teacher_contract import BODY, GEN, GPU, IMAGE, INPUT, NODE, TAG, check_result, panel_digest as digest, load_panel, need


def file_sha(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def append(path, row):
    with path.open("a", encoding="utf8") as f:
        f.write(json.dumps(row, ensure_ascii=False, allow_nan=False)+"\n")
        f.flush()
        os.fsync(f.fileno())


def prepare():
    import torch
    import vllm
    from frozen_recipe import engine_options
    from teacher_worker import TeacherWorker
    from vllm.engine.arg_utils import AsyncEngineArgs
    issue_path = Path("/operator/ISSUE.json")
    need(file_sha(issue_path) == os.environ["LADDER_ISSUE_SHA256"], "external issue")
    issue = json.loads(issue_path.read_bytes())
    need((issue["ticket"],issue["node"],issue["image"],issue["input_book_sha256"]) == (TAG,NODE,IMAGE,INPUT),
         "foreign issue")
    for name, rec in issue["files"].items():
        if name.startswith(("operator/","science/")):
            need(file_sha(Path("/")/name) == rec["sha256"], "material "+name)
    for name, pin in issue["model"]["files"].items():
        need(file_sha(Path("/models/gemma")/name) == pin, "checkpoint "+name)
    versions = {k:metadata.version(k) for k in ("vllm","torch","transformers")}
    need(versions["vllm"].split("+")[0] == "0.32.0" and versions["torch"] == "2.13.0+cu130"
         and versions["transformers"] == "5.19.0", "runtime versions")
    for name,pin in issue["image_files"].items():
        need(file_sha(Path(vllm.__file__).parent/name) == pin, "expert image "+name)
    extension = TeacherWorker.__module__ + "." + TeacherWorker.__name__
    options = engine_options("/models/gemma", extension)
    args = AsyncEngineArgs(**options, moe_backend="cutlass")
    need(args.moe_backend == "cutlass" and args.worker_extension_cls == extension and args.enforce_eager
         and args.max_num_seqs == args.tensor_parallel_size == 1 and not args.enable_prefix_caching, "native args")
    return issue, load_panel(Path("/science")), args, versions


def live(lease, torch):
    now = datetime.now(timezone.utc)
    remaining = (datetime.fromisoformat(lease["until"]) - now).total_seconds() - 90
    need(remaining > 0 and datetime.fromisoformat(lease["utc"]) <= now and not Path("/job/STOP").exists(), "STOP/window")
    need(torch.cuda.mem_get_info(0)[0] >= 12288*1024**2, "CUDA free floor")
    return remaining


@contextmanager
def observe_generates(cls, out):
    original = vars(cls)["generate"]
    signature = inspect.signature(original)
    calls = []
    def record(event, **data):
        append(out/"generate-events.jsonl",dict(event=event, monotonic_ns=monotonic_ns(), **data))
    @wraps(original)
    def generate(self, *args, **kwargs):
        uid = signature.bind(self,*args,**kwargs).arguments["request_id"]
        stream = original(self,*args,**kwargs)
        record("call",uid=uid)
        calls.append(uid)
        return stream
    record("open")
    cls.generate = generate
    try:
        yield calls
    finally:
        cls.generate = original
        record("close",calls=len(calls))


async def drive(engine, rows, params_factory, out, row_sha, guard):
    async def rpc(action, data):
        replies = await engine.collective_rpc("teacher_rpc", args=(action,data))
        need(len(replies) == 1, "expected one worker")
        return replies[0]
    async with asyncio.timeout(guard()):
        model = await rpc("attach", {})
    (out/"worker.json").write_text(json.dumps(model))
    for i,r in enumerate(rows):
        nonce = uuid4().hex
        intent = dict(index=i, id=r["id"], display=r["display"], nonce=nonce, uid=f"{TAG}-{row_sha}-{i}-{nonce}")
        p = params_factory(**GEN, n=1, detokenize=True, extra_args={"public_nonce":nonce})
        prompt = dict(prompt_token_ids=r["prompt_token_ids"], cache_salt=nonce)
        guard()
        append(out/"intents.jsonl", intent)
        async with asyncio.timeout(guard()):
            await rpc("arm", intent)
            stream = engine.generate(prompt,p,intent["uid"])
            append(out/"calls.jsonl", dict(**intent, monotonic_ns=monotonic_ns()))
            final = None
            async with aclosing(stream):
                async for reply in stream:
                    guard()
                    need(final is None and reply.request_id == intent["uid"] and
                         list(reply.prompt_token_ids) == prompt["prompt_token_ids"], "foreign response")
                    if reply.finished:
                        final = reply
            need(final is not None and len(final.outputs) == 1, "no terminal")
            item = final.outputs[0]
            terminal = dict(token_ids=list(item.token_ids), text=item.text, finish_reason=item.finish_reason,
                            stop_reason=item.stop_reason)
            append(out/"outputs.jsonl",dict(**intent, **terminal))
            observed = await rpc("take",intent)
            result = dict(**observed, **terminal, first_token_id=item.token_ids[0])
            append(out/"raw.jsonl", dict(index=i,id=r["id"],display=r["display"],result=result))
            check_result(r,intent,result,model)
    return model


async def run(issue, rows, args):
    import torch
    from vllm import SamplingParams
    from vllm.v1.engine.async_llm import AsyncLLM
    pins = {k:os.environ["LADDER_"+k+"_SHA256"] for k in ("LEASE","ROW","ISSUE","PACKAGE","QUALIFIED","ADMISSION","ADMISSION_RECEIPT")}
    p = Path("/lease.json")
    need(file_sha(p) == pins["LEASE"] and file_sha(Path("/qualified.json")) == pins["QUALIFIED"], "lease/qualification")
    lease = json.loads(p.read_bytes())
    expected_row = f"{lease['utc']} RESERVED until {lease['until']} | {BODY} | Spark A | {TAG}"
    need(lease["row"] == expected_row and lease["row_sha256"] == digest(expected_row.encode()) == pins["ROW"]
         and lease["ticket"] == TAG and lease["owner"] == lease["ledger_writer"] == "Codex"
         and lease["owner_thread"] == issue["launcher_thread"] == os.environ["CEDAR_OWNER_THREAD"]
         and os.environ["CEDAR_OPERATOR"] == "Codex" and lease["node"] == socket.gethostname() == NODE
         and lease["gpu_uuid"] == GPU and lease["input_book_sha256"] == INPUT and
         all(lease[k.lower()+"_sha256"] == pins[k] for k in ("ISSUE","PACKAGE","QUALIFIED","ADMISSION","ADMISSION_RECEIPT")),
         "unmatched physical lease")
    need(torch.cuda.device_count() == 1 and str(torch.cuda.get_device_properties(0).uuid).lower().removeprefix("gpu-") == GPU[4:],
         "wrong actual board")
    guard = lambda: live(lease,torch)
    guard()
    out = Path("/job/wave")
    out.mkdir()
    with observe_generates(AsyncLLM, out) as calls:
        engine = AsyncLLM.from_engine_args(args)
        try:
            cfg = engine.vllm_config
            need(not calls and cfg.kernel_config.moe_backend == "cutlass" and
                 cfg.parallel_config.worker_extension_cls == args.worker_extension_cls, "effective cold engine")
            await drive(engine,rows,SamplingParams,out,pins["ROW"],guard)
            guard()
        finally:
            engine.shutdown()
    intended = [json.loads(line)["uid"] for line in (out/"intents.jsonl").read_bytes().splitlines()]
    need(calls == intended and len(set(calls)) == 10, "unexpected native generate calls")
    (out/"wave-status.json").write_text(json.dumps(dict(ticket=TAG,completed=10,updates=0,lease=pins["LEASE"])))



def main():
    import torch
    need(sys.argv[1:] in (["preflight"],["run"]) and sys.flags.isolated and sys.dont_write_bytecode, "entry arguments")
    issue,rows,args,versions = prepare()
    if sys.argv[1] == "preflight":
        need(os.environ["CUDA_VISIBLE_DEVICES"] == "" and not torch.cuda.is_initialized(), "CPU-only qualification")
        print(json.dumps(dict(ticket=TAG, panel=INPUT, rows=len(rows), versions=versions, backend=args.moe_backend,
                              extension=args.worker_extension_cls, cuda_initialized=False)))
    else:
        asyncio.run(run(issue,rows,args))


if __name__ == "__main__":
    main()
