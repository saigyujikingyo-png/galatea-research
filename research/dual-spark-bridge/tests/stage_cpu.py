"""Two actual Python processes. No vLLM, GPU, device admission or model weights.

The control pipe substitutes for vLLM's TP1 serialization. The real station,
peer, extension dispatch, validation, layout, receipt and publication code run.
Only CUDA placement/fence/readback and the model-specific donor class are
substituted in the worker with fresh, separately allocated CPU tensor storage.
"""

import argparse
import asyncio
from concurrent.futures import Future, ThreadPoolExecutor
from contextlib import nullcontext
from dataclasses import asdict, replace
import hashlib
import json
import multiprocessing as mp
import os
from pathlib import Path
import pickle
import sys
import threading
import time
from types import SimpleNamespace as NS
from uuid import uuid4

LAYOUTS = ("raw5", "event30")
TARGET = "synth-event-000000000000-original"
WITHDRAW = "synth-event-000000000000-swapped"


def check(ok, msg):
    if not ok:
        raise AssertionError(msg)


def resources():
    fds = []
    for path in Path("/proc/self/fd").iterdir():
        try:
            fds.append(os.readlink(path))
        except FileNotFoundError:
            pass
    maps = Path("/proc/self/maps").read_text().splitlines()
    return dict(
        stage_fds=sum("memfd:galatea-stage" in f for f in fds),
        stage_maps=sum("memfd:galatea-stage" in line for line in maps),
        sockets=sum(f.startswith("socket:") for f in fds),
    )


def cpu_target():
    import torch
    from model import runtime
    from collections import namedtuple

    torch.set_num_threads(1)
    check(not torch.cuda.is_initialized(), "unexpected CUDA initialization")

    class Target(torch.Tensor):
        @property
        def device(self):
            return torch.device("cuda:0")

        @property
        def is_cuda(self):
            return True

        def cpu(self):
            return self.as_subclass(torch.Tensor).clone()

    to, arange = torch.Tensor.to, torch.arange

    def cpu_copy(tensor, *args, **kwargs):
        device = kwargs.get("device", args[0] if args else None)
        if isinstance(device, torch.device) and device.type == "cuda":
            return tensor.clone().as_subclass(Target)
        return to(tensor, *args, **kwargs)

    def positions(*args, **kwargs):
        if str(kwargs.get("device")) == "cuda:0":
            return arange(*args, **dict(kwargs, device="cpu")).as_subclass(Target)
        return arange(*args, **kwargs)

    torch.Tensor.to, torch.arange = cpu_copy, positions
    torch.cuda.device = lambda device: nullcontext()
    torch.cuda.current_stream = lambda device: NS(
        cuda_stream=1,
        record_event=lambda: NS(synchronize=lambda: None, query=lambda: True, cuda_event=1),
    )
    torch.cuda.memory_allocated = lambda device: 0
    torch.cuda.get_device_name = lambda device: "SYNTHETIC_CPU_ONLY"
    runtime.attention = lambda: NS(EventKV=namedtuple("TestEventKV", "K V positions"))


def worker_main(pipe, source, support, controls):
    sys.path[:0] = [source, support]
    import torch
    from model import runtime, worker

    cpu_target()
    host = worker.DuplexWorker()
    host.model_runner = NS(device=torch.device("cuda:0"))
    host._duplex = worker._Session(host, None)
    session = host._duplex
    sending = threading.Lock()
    paused, resume = threading.Event(), threading.Event()
    armed = [False]
    if controls:
        verify = runtime.verify_segments

        def pause_after_verify(*args):
            result = verify(*args)
            if armed[0]:
                armed[0] = False
                paused.set()
                check(resume.wait(8), "test staging gate expired")
            return result

        runtime.verify_segments = pause_after_verify

    def execute(seq, action, data):
        try:
            if action == "_resources":
                result = {
                    **resources(),
                    "pid": os.getpid(),
                    "cuda_initialized": torch.cuda.is_initialized(),
                    "channels": len(getattr(session, "stage_channels", {})),
                    "mounts": len(session.mounts),
                    "inflight": len(getattr(session, "stage_inflight", {})),
                }
            elif action == "_pointers":
                result = {
                    key: next(iter(m.donors.values()))[0].data_ptr()
                    for key, m in session.mounts.items()
                }
            elif action == "_arm_pause":
                paused.clear()
                resume.clear()
                armed[0] = True
                result = True
            elif action == "_paused":
                result = paused.wait(5)
            elif action == "_resume":
                resume.set()
                result = True
            elif action == "_exit":
                os._exit(23)
            else:
                result = host.native_duplex(action, data)
            reply = (seq, True, result)
        except Exception as exc:
            reply = (seq, False, f"{type(exc).__name__}: {exc}")
        with sending:
            pipe.send_bytes(pickle.dumps(reply, protocol=5))

    try:
        with ThreadPoolExecutor(4) as pool:
            while True:
                blob = pipe.recv_bytes()
                if not blob:
                    break
                message = pickle.loads(blob)
                del blob
                pool.submit(execute, *message)
                del message
    except EOFError:
        pass
    finally:
        if hasattr(session, "close_channels"):
            session.close_channels()
        pipe.close()


class RPC:
    def __init__(self, source, support, controls):
        ctx = mp.get_context("spawn")
        self.pipe, child = ctx.Pipe()
        self.worker = ctx.Process(target=worker_main, args=(child, source, support, controls))
        self.worker.start()
        child.close()
        self.lock = threading.Lock()
        self.seq = 0
        self.pending = {}
        self.messages = []
        self.reader = threading.Thread(target=self.read, daemon=True)
        self.reader.start()

    def read(self):
        try:
            while True:
                seq, ok, value = pickle.loads(self.pipe.recv_bytes())
                with self.lock:
                    future = self.pending.pop(seq)
                if ok:
                    future.set_result(value)
                else:
                    future.set_exception(ValueError(value))
        except (EOFError, OSError):
            with self.lock:
                for future in self.pending.values():
                    future.set_exception(EOFError("worker exited"))
                self.pending.clear()

    def call(self, action, data=None):
        future = Future()
        with self.lock:
            self.seq += 1
            blob = pickle.dumps((self.seq, action, data or {}), protocol=5)
            self.pipe.send_bytes(blob)
            self.pending[self.seq] = future
            self.messages.append((action, len(blob)))
            del blob
        return future.result(15)

    async def collective_rpc(self, method, *, args):
        check(method == "native_duplex", "wrong worker extension")
        return [await asyncio.to_thread(self.call, *args)]

    def close(self):
        if self.worker.is_alive():
            try:
                self.pipe.send_bytes(b"")
            except (OSError, BrokenPipeError):
                pass
        self.worker.join(5)
        if self.worker.is_alive():
            self.worker.kill()
            self.worker.join()
            raise RuntimeError("worker did not exit")
        self.pipe.close()
        self.reader.join(2)


def fixture(source, support, mode, controls):
    sys.path[:0] = [source, support]
    from station.business import Business
    from station.materials import SOURCE
    from model.engine import EnginePort
    from model.payload import Binding, descriptor, header, sha
    from galatea_duplex.contracts import EventRef
    import struct

    rpc = RPC(source, support, controls)
    loop = asyncio.new_event_loop()
    loop_thread = threading.Thread(target=loop.run_forever, daemon=True)
    loop_thread.start()
    b = Business.__new__(Business)
    b.ctx = NS(
        role="A",
        session="cpu-control",
        issue={"max_clock_error_ms": 0},
        fence=NS(live=lambda: 600.0, reserve=1.0),
        guard=lambda: 30.0,
    )
    if mode != "original":
        b.ctx.issue["stage_transport"] = mode
    b.engine, b.port, b.active, b.peers, b.packets = rpc, EnginePort(rpc, loop), set(), {}, {}
    names = {"target": TARGET, "withdraw": WITHDRAW}
    b.materials = NS(rows={k: {"event": v} for k, v in names.items()})
    captures, packets = [], {}
    for layout, name in (("raw5", "target"), ("event30", "target"), ("event30", "withdraw")):
        binding = Binding(
            EventRef(SOURCE, names[name], 1, 1),
            ("a" if name == "target" else "b") * 32,
            layout,
            4,
            389,
        )
        segments, chunks, offset = [], [], 0
        for i, (depth, field, shape) in enumerate(binding.segments()):
            row = descriptor(depth, field, shape, offset, "")
            chunk = bytes([(i + 1 if name == "target" else 230 - i)]) * row["nbytes"]
            row["sha256"] = sha(chunk)
            offset += len(chunk)
            segments.append(row)
            chunks.append(chunk)
        manifest = header(binding, segments)
        packet = bytearray().join([struct.pack(">I", len(manifest)), manifest, *chunks])
        digest = sha(packet)
        captures.append(
            dict(nonce=binding.donor_nonce, start=4, end=389, bytes=len(packet), sha256=digest)
        )
        packets[layout, name] = (binding, memoryview(packet).toreadonly(), digest)
    check(
        [r["bytes"] for r in captures] == [3943492, 86743437, 86743436],
        "different physical extents",
    )
    b.install({"captures": captures})
    return b, rpc, packets, loop, loop_thread


def frame_for(b, packets, layout, name="target"):
    from galatea_duplex.contracts import SourceRevision
    from galatea_duplex.wire import Frame, Header

    binding, payload, digest = packets[layout, name]
    ref = binding.ref
    h = Header(
        "event",
        "R2L",
        b.peers[layout].session,
        uuid4().hex,
        None,
        ref.source_id,
        ref.epoch,
        ref.event_id,
        ref.version,
        time.time_ns() // 1000000 + 25000,
        digest,
        (SourceRevision(ref.source_id, ref.epoch),),
    )
    return Frame(h, payload)


def measure(b, rpc, packets, layout):
    peer = b.peers[layout]
    frame = frame_for(b, packets, layout)
    base = len(rpc.messages)
    start = time.monotonic_ns()
    ack = peer.receive(frame)
    elapsed = time.monotonic_ns() - start
    handle = peer.with_mount(frame.header.message_id, lambda m: m)
    ready = handle.ready_receipt
    check(
        ready["device_name"] == "SYNTHETIC_CPU_ONLY"
        and ack.header.in_reply_to == frame.header.message_id
        and ready["payload_sha256"] == frame.header.sha256,
        "wrong CPU witness or request",
    )
    if ready.get("stage_transport"):
        check(
            ready["stage_request"]["request_id"] == frame.header.message_id
            and ready["stage_request"]["session"] == frame.header.session
            and ready["stage_request"]["sources"] == [asdict(g) for g in frame.header.sources],
            "wrong bridge/IPC identity",
        )
    peer.release_mount(frame.header.message_id)
    (request,) = [
        (action, size) for action, size in rpc.messages[base:] if action in ("stage", "stage_fd")
    ]
    return dict(
        receive_to_ack_ns=elapsed,
        request_id=frame.header.message_id,
        handle=handle.handle,
        transfer=ready.get("stage_request", {}).get("transfer_id"),
        worker_pid=ready["worker_pid"],
        stage_rpc_ns=ready["station_rpc_ns"],
        control_action=request[0],
        control_pickle_bytes=request[1],
        fd_payload_bytes=ready.get("stage_fd_payload_bytes", 0),
        segment_receipt_sha256=hashlib.sha256(
            json.dumps(ready["segments"], sort_keys=True).encode()
        ).hexdigest(),
        source_sha256=frame.header.sha256,
        payload_bytes=ready["payload_bytes"],
        station_copy_bytes=ready["station_snapshot_copy_bytes"],
        costs=ready["costs"],
        station_verify_ns=ready["station_verify_ns"],
        segment_count=len(ready["segments"]),
    )


def run(args):
    b, rpc, packets, loop, thread = fixture(args.source, args.support, args.mode, args.checks)
    samples = {k: [] for k in LAYOUTS}
    try:
        station_before = resources()
        before = rpc.call("_resources")
        for i in range(args.warm + args.samples):
            for layout in LAYOUTS if i % 2 == 0 else reversed(LAYOUTS):
                row = measure(b, rpc, packets, layout)
                if i >= args.warm:
                    samples[layout].append(row)
        after = rpc.call("_resources")
        check(
            after["stage_fds"] == after["stage_maps"] == after["mounts"] == after["inflight"] == 0,
            "worker retained payload",
        )
        if args.checks:
            from stage_faults import run_faults

            faults = run_faults(b, rpc, packets, frame_for)
        else:
            faults = {}
        b.close_peers()
        if rpc.worker.is_alive():
            for _ in range(100):
                closed = rpc.call("_resources")
                if closed["channels"] == 0:
                    break
                time.sleep(0.01)
            check(
                closed["stage_fds"]
                == closed["stage_maps"]
                == closed["channels"]
                == closed["mounts"]
                == closed["inflight"]
                == 0
                and closed["sockets"] == before["sockets"],
                "worker retained channel or mount",
            )
        else:
            closed = None
        station_end = resources()
        check(station_end == station_before, "station retained a stage fd, mapping or socket")
        result = dict(
            scope="SYNTHETIC_CPU_TWO_PROCESSES_NO_GPU",
            mode=args.mode,
            parent_pid=os.getpid(),
            worker_pid=rpc.worker.pid,
            warm_per_layout=args.warm,
            measured_per_layout=args.samples,
            before=before,
            after=after,
            closed=closed,
            samples=samples,
            checks=faults,
            station_before=station_before,
            station_end=station_end,
            source=str(args.source),
        )
    finally:
        loop.call_soon_threadsafe(loop.stop)
        thread.join(2)
        loop.close()
        rpc.close()
    result["worker_exit"] = rpc.worker.exitcode
    with Path(args.out).open("x") as f:
        json.dump(result, f, separators=(",", ":"))
        f.write("\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--source", required=True)
    parser.add_argument("--support", required=True)
    parser.add_argument("--mode", choices=("original", "pickle", "sealed_memfd"), required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--checks", action="store_true")
    parser.add_argument("--samples", type=int, default=12)
    parser.add_argument("--warm", type=int, default=2)
    run(parser.parse_args())
