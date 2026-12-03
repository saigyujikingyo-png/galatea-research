"""One resident eager TP1 engine, three B captures, and one mounted A generation."""
import asyncio
from dataclasses import asdict, replace
from importlib import metadata
import math
import os
import platform
import sys
import time

from duplex_contract import GPUS, fields, file_sha, gpuh, hexd, put
from station.context import event_ref, has_live_booking, registered_capture, request_identity
from station.materials import BOOK, EXTENSION, LIMITS, MODEL, SLOTS, SOURCE, canonical, load, require, sha


def job_file(job, path):
    return {"path": path.relative_to(job).as_posix(), "bytes": path.stat().st_size, "sha256": file_sha(path)}


class CheckedClient:
    """Keep the original one-token terminal check at the actual AsyncLLM.generate call."""
    def __init__(self, engine, context, normal_responses):
        self.engine = engine
        self.collective_rpc = engine.collective_rpc
        self.context = context
        self.normal_responses = normal_responses

    def generate(self, prompt, params, uid):
        self.context.guard()
        return self.normal_responses(self.engine.generate(prompt, params, uid), self.context.job,
                                     uid, self.context.role, uid, prompt["cache_salt"])


class Business:
    def __init__(self, ctx, bundle, loop):
        self.ctx, self.bundle, self.loop = ctx, bundle, loop
        self.materials = load(bundle)
        self.registration_sha = sha(canonical(self.materials.registration))
        fields(ctx.issue, registration_sha256=self.registration_sha)
        self.engine = self.port = self.link = None
        self.active = set()
        self.attached = False
        self.peers, self.refs, self.packets = {}, {}, {}
        self.capture_catalogue = None
        self.used_consumer = False

    async def bounded(self, call, *args):
        task = asyncio.current_task()
        self.active.add(task)
        try:
            async with asyncio.timeout(self.ctx.guard()):
                return await call(*args)
        finally:
            self.active.discard(task)

    async def start_model(self, out, *, worker_extension=EXTENSION):
        import torch
        from model.engine import EnginePort, call_worker
        from vllm.engine.arg_utils import AsyncEngineArgs
        from vllm.v1.engine.async_llm import AsyncLLM

        c = self.ctx
        require(self.engine is None and platform.machine() == "aarch64" and sys.byteorder == "little",
                "expected one new Spark engine")
        versions = {k: metadata.version(k) for k in ("torch", "vllm", "transformers")}
        require(versions["vllm"].split("+")[0] == "0.32.0" and versions["torch"] == "2.13.0+cu130"
                and versions["transformers"] == "5.19.0", "wrong in-image runtime")
        c.guard()
        require(torch.cuda.is_available() and torch.cuda.device_count() == 1, "expected one visible CUDA device")
        gpu = torch.cuda.get_device_properties(0)
        require(gpuh(str(gpu.uuid)) == gpuh(GPUS[c.role]) and (gpu.major, gpu.minor) == (12, 1)
                and "gb10" in gpu.name.lower(), "unexpected physical GPU")
        c.cuda = torch.cuda
        c.guard()
        require(worker_extension == EXTENSION or (c.role == "A" and has_live_booking(c)
                                                   and worker_extension == "station.live_worker.LiveWorker"),
                "unregistered worker extension")
        options = dict(self.materials.options, worker_extension_cls=worker_extension)
        self.engine = AsyncLLM.from_engine_args(AsyncEngineArgs(**options))
        c.guard()
        cfg = self.engine.vllm_config
        require(cfg.parallel_config.worker_extension_cls == worker_extension and cfg.parallel_config.tensor_parallel_size == 1
                and cfg.scheduler_config.max_num_seqs == 1 and cfg.scheduler_config.max_num_batched_tokens == 1024
                and cfg.model_config.max_model_len == 1024 and cfg.model_config.enforce_eager
                and not cfg.cache_config.enable_prefix_caching and cfg.speculative_config is None
                and (worker_extension == EXTENSION or cfg.scheduler_config.async_scheduling is False),
                "different executing engine profile")
        self.port = EnginePort(self.engine, asyncio.get_running_loop())
        self.client = CheckedClient(self.engine, c, self.materials.normal_responses)
        observed = await call_worker(self.engine, "attach", {})
        self.attached = True
        model = observed["model_identity"]
        fields(model, revision=self.materials.registration["model_revision"],
               files=self.materials.registration["model_files"])
        fields(observed, model_class="Gemma4ForConditionalGeneration", global_sites=[6,12,18,24,30])
        require(any("expert" in k and "nvfp4" in v.lower() for k, v in observed["packed_methods"].items()),
                "missing executing NVFP4 experts")
        self.model_identity = model
        c.guard()
        put(out / "engine.json", {**c.ident, "worker": observed, "engine_options": options,
                                   "versions": versions, "device": gpu.name, "station_pid": os.getpid()})

    def worker_rpc(self, action, data):
        from model.engine import call_worker
        if action == "discard":
            # Disposal after a failed authority check remains permissible and bounded.
            async def discard():
                async with asyncio.timeout(3):
                    return await call_worker(self.engine, action, data)
            return self.port.run(discard)
        return self.port.run(self.bounded, call_worker, self.engine, action, data)

    def capture(self, nonce, out):
        from galatea_duplex.contracts import EventRef, SourceRevision
        from model.engine import capture_event
        from model.payload import Binding

        c = self.ctx
        if c.role == "A":
            return {"capture_requests": 0}
        require(not self.packets and self.capture_catalogue is None, "capture already consumed")
        entries = []
        for layout, name in SLOTS:
            c.guard()
            spec = registered_capture(self.materials, layout, name)
            donor, uid = request_identity(c.session, nonce, layout, name)
            binding = Binding(EventRef(**spec["ref"]), donor, layout, spec["start"], spec["end"])
            receipt = {}
            put(out / f"{layout}-{name}-intent.json", {**c.ident, **spec, "nonce": donor, "client_uid": uid})
            packet = self.port.run(self.bounded, capture_event, self.client, binding, self.materials.rows[name]["ids"],
                                   self.materials.prompt(name, donor), uid, receipt)
            c.guard()
            fields(receipt, client_uid=uid, nonce=donor, payload_sha256=packet.sha256,
                   payload_bytes=packet.payload.nbytes)
            grants = tuple(SourceRevision(**s) for s in spec["sources"])
            self.packets[layout, name] = replace(packet, sources=grants)
            put(out / f"{layout}-{name}-return.json", receipt)
            entries.append(dict(**spec, uid=receipt["worker_uid"], nonce=donor,
                                sha256=packet.sha256, bytes=packet.payload.nbytes))
        self.capture_catalogue = dict(ticket=c.ident["ticket"], role="B", session=c.session, stage_nonce=nonce,
                                      input_book_sha256=BOOK, model_sha256=MODEL, captures=entries)
        return dict(capture_requests=len(entries), catalogue=self.capture_catalogue)

    def install(self, catalogue):
        from bridge_index import ArchiveIndex
        from galatea_duplex.catalogue import Capture, CaptureAccess
        from galatea_duplex.contracts import EventRef, SourceRevision
        from galatea_duplex.peer import Peer
        from model.payload import Binding, descriptor, encoded, header
        from model.registration import FILES_SHA256
        from model.worker import RPCReceiver

        c = self.ctx
        self.refs = {name: EventRef(**event_ref(self.materials, name)) for name in ("target", "withdraw")}
        grant = SourceRevision(SOURCE, 1)
        until = time.monotonic_ns() + int((c.fence.live() - c.fence.reserve) * 1e9)
        rows, records = [], {"raw5": [], "event30": []}
        if c.role == "B":
            require(self.capture_catalogue == catalogue, "Cedar catalogue differs from B's sealed captures")
        for row, (layout, name) in zip(catalogue["captures"], SLOTS, strict=True):
            ref = self.refs[name]
            binding = Binding(ref, row["nonce"], layout, row["start"], row["end"])
            # Packet extent is fixed by the booked rows and geometry, before any RoCE frame.
            segments = []
            offset = 0
            for depth, field, shape in binding.segments():
                entry = descriptor(depth, field, shape, offset, "0"*64)
                segments.append(entry)
                offset += entry["nbytes"]
            require(row["bytes"] == 4 + len(header(binding, segments)) + offset, "unregistered packet extent")
            rows.append(dict(binding=asdict(binding), sha256=row["sha256"]))
            records[layout].append((name, Capture(ref, row["sha256"], (grant,))))
        if c.role == "A":
            manifest = encoded(dict(version=1, model_files_sha256=FILES_SHA256, captures=rows))
            require(RPCReceiver(self.worker_rpc).register_manifest(manifest, sha(manifest), until) is True,
                    "worker did not install the three independently bound representations")
        for layout, items in records.items():
            session = sha(canonical([c.session, layout]))
            access = CaptureAccess([r for _, r in items],
                                   allows_source=lambda s, epoch: (s, epoch) == (SOURCE, 1),
                                   allows_event=lambda ref: ref in self.refs.values(),
                                   allows_push=lambda ref: ref in self.refs.values(),
                                   allows_retraction=lambda ref, origin: ref == self.refs["withdraw"] and origin == "B",
                                   allows_source_withdrawal=lambda grant, origin: False)
            if c.role == "A":
                adapters = dict(receiver=RPCReceiver(self.worker_rpc, layout=layout))
            else:
                bank = {self.refs[name]: self.packets[layout, name].payload for name, _ in items}
                index = ArchiveIndex(session, lambda g: g == grant, bank.get)
                for name, item in items:
                    index.register_capture(item.ref, sha256=item.sha256, cues=[name], sources=item.sources, expires_ns=until)
                adapters = dict(index=index)
            self.peers[layout] = Peer(c.role, session, access, c.guard, **adapters,
                                      max_clock_error_ms=c.issue["max_clock_error_ms"])
        c.guard()

    def consume(self, out, handle, message_id, uid, nonce):
        from model.engine import consume_event

        c = self.ctx
        require(c.role == "A" and not self.used_consumer and handle.ready_receipt["ref"] == asdict(self.refs["target"])
                and handle.ready_receipt["layout"] == "event30", "only the booked A event30 consumer may generate")
        self.used_consumer = True
        c.guard()
        put(out / "generate-intent.json", {**c.ident, "client_uid": uid, "nonce": nonce, "event_message_id": message_id})
        result = self.port.run(self.bounded, consume_event, self.client, handle, self.materials.rows["question"]["ids"],
                               self.materials.prompt("question", nonce), uid, nonce)
        c.guard()
        return self.archive_generation(out, result, message_id, uid, nonce)

    def archive_generation(self, out, result, message_id, uid, nonce):
        fields(result, client_uid=uid, nonce=nonce)
        layers = result["layers"]
        require(sorted(map(int, layers.keys())) == list(range(1,31)), "incomplete mounted depths")
        for key, row in layers.items():
            fields(row, layer=int(key), start=4, end=389, projection_input_sha256=hexd(row["suffix_sha256"]))
            hexd(row["post_attention_input_sha256"])
        files = {}
        for name in ("native_logits", "sampler_logits"):
            data = result.pop(name)
            desc = result["vocabulary"][name]
            fields(desc, elements=262144, nbytes=len(data), sha256=sha(data), byteorder="little")
            width = {"torch.bfloat16": 2, "torch.float16": 2, "torch.float32": 4}[desc["dtype"]]
            require(type(data) is bytes and math.prod(desc["shape"]) == 262144 and len(data) == 262144 * width,
                    "incomplete returned vocabulary")
            path = out / (name + ".bin")
            with path.open("xb") as f:
                f.write(data)
            files[name] = job_file(self.ctx.job, path)
            fields(files[name], sha256=desc["sha256"])
        summary = {**result, "event_message_id": message_id, "logit_files": files, "question": self.materials.registration["rows"]["question"]}
        put(out / "generation.json", summary)
        self.ctx.guard()
        return {"client_uid":uid, "worker_uid":result["worker_uid"], "nonce":nonce, "argmax":result["argmax"],
                "native_logits_sha256":files["native_logits"]["sha256"],
                "sampler_logits_sha256":files["sampler_logits"]["sha256"], "depths":sorted(map(int,layers)),
                "layers":layers, "logit_files":files, "vocabulary":result["vocabulary"],
                "downstream":job_file(self.ctx.job, out / "generation.json")}

    async def register_model(self, out):
        if "live_look" in self.ctx.issue:
            from model.look_resident import prepare_look_model

            require(self.ctx.role == "B" and has_live_booking(self.ctx), "different live model booking")
            await prepare_look_model(self, out)
            return
        await self.bounded(self.start_model, out)

    def run(self, kind, request, out):
        from galatea_duplex.wave import run_stage
        c = self.ctx
        nonce = request["stage_nonce"]
        if kind == "register":
            asyncio.run_coroutine_threadsafe(self.register_model(out), self.loop).result()
            return {"registration_sha256": self.registration_sha, "peer_role": c.other}
        if kind in ("live_capture", "live_turn"):
            from station.public_look import PublicLook

            require(has_live_booking(c), "missing live station booking")
            station = getattr(self, "public_look", None)
            if kind == "live_capture":
                require(station is None, "live capture already started")
                self.public_look = station = PublicLook(self)
            require(station is not None, "missing original public capture")
            return station.run(request, out)
        if kind == "capture":
            return self.capture(nonce, out)
        catalogue = c.catalogue(request, self.materials)
        if not self.peers:
            require(kind == "mount30", "missing initial receiver registration")
            self.install(catalogue)
        result = run_stage(kind, role=c.role, link=self.link, peers=self.peers, refs=self.refs,
                           packets=self.packets, consume=lambda *args: self.consume(out, *args), guard=c.guard,
                           out=out, stage_nonce=nonce, limits=dict(LIMITS))
        c.guard()
        return result

    def close_peers(self):
        for peer in self.peers.values():
            peer.close()
        station = getattr(self, "public_look", None)
        if station is not None and station.archive is not None:
            station.archive.retire()
        self.packets.clear()

    async def shutdown(self):
        if self.engine is not None:
            from model.engine import call_worker
            try:
                if self.attached:
                    async with asyncio.timeout(3):
                        await call_worker(self.engine, "detach", {})
            finally:
                self.engine.shutdown()
