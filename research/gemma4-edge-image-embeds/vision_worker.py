"""Single-rank eager vLLM observations for image passthrough parity and prefill timing."""

from contextlib import ExitStack
import hashlib
import io
import json
import os
from pathlib import Path
import time

import torch


def clock_domain():
    return {
        "boot": Path("/proc/sys/kernel/random/boot_id").read_text().strip(),
        "namespace": os.readlink("/proc/self/ns/time"),
        "clock": "CLOCK_MONOTONIC",
    }


def field_rows(value):
    if isinstance(value, torch.Tensor):
        return list(value.unbind(0)) if value.ndim == 3 else [value]
    return list(value)


def digest(tensor):
    return hashlib.sha256(
        tensor.detach().contiguous().reshape(-1).view(torch.uint8).cpu().numpy()
    ).hexdigest()


def cpu(tensor):
    return tensor.detach().to("cpu", copy=True).contiguous()


def install(stack, obj, attr, method):
    original = getattr(obj, attr)
    if attr in vars(obj):
        stack.callback(setattr, obj, attr, original)
    else:
        stack.callback(delattr, obj, attr)
    setattr(obj, attr, method(original))


class Stages:
    def __init__(self):
        self.pairs = []

    def mark(self):
        stream = torch.cuda.current_stream()
        event = torch.cuda.Event(enable_timing=True)
        event.record(stream)
        return (time.monotonic_ns(), stream.cuda_stream, event)

    def wrap(self, obj, attr, name, stack, *, before=None, after=None, when=None):
        def make(original):
            def call(*args, **kwargs):
                if when is not None and not when(args, kwargs):
                    return original(*args, **kwargs)
                if before is not None:
                    before(args, kwargs)
                begin = self.mark()
                result = original(*args, **kwargs)
                end = self.mark()
                self.pairs.append((name, begin, end))
                if after is not None:
                    after(args, kwargs, result)
                return result

            return call

        install(stack, obj, attr, make)

    def finish(self):
        torch.cuda.synchronize()
        rows = []
        for name, (hs, s0, t0), (he, s1, t1) in self.pairs:
            rows.append(
                {
                    "stage": name,
                    "host_start_ns": hs,
                    "host_end_ns": he,
                    "stream_start": s0,
                    "stream_end": s1,
                    "gpu_ms": t0.elapsed_time(t1) if s0 == s1 else None,
                }
            )
        return rows


class RequestProbe:
    def __init__(self, runner, row, view, nonce, uid, parity):
        self.runner = runner
        self.model = runner.get_model()
        self.row, self.view, self.nonce, self.uid = row, view, nonce, uid
        self.parity = parity
        self.clock = Stages()
        self.stack = ExitStack()
        self.values = {}
        self.features = []
        self.projections = []
        self.pixels = []
        self.positions = []
        self.in_encoder = False
        self.transfer_bytes = []
        try:
            self.attach()
        except BaseException:
            self.stack.close()
            raise

    def record(self, key, value):
        if key in self.values:
            raise ValueError("repeated active observation: " + key)
        self.values[key] = value

    def attach(self):
        from vllm.multimodal import inputs as mm_inputs
        from vllm.v1.worker import gpu_model_runner as runner_module

        stack = self.stack
        observe = self.clock.wrap
        runner, m = self.runner, self.model
        vt = m.vision_tower

        def enc_scope(original):
            def execute(*a, **kw):
                self.in_encoder = True
                try:
                    return original(*a, **kw)
                finally:
                    self.in_encoder = False

            return execute

        install(stack, runner, "_execute_mm_encoder", enc_scope)

        def cpu_bytes(value):
            if isinstance(value, torch.Tensor):
                return value.numel() * value.element_size() if value.device.type == "cpu" else 0
            if isinstance(value, dict):
                return sum(cpu_bytes(x) for x in value.values())
            if isinstance(value, (tuple, list)):
                return sum(cpu_bytes(x) for x in value)
            return 0

        def transfer(stage):
            def applies(args, kwargs):
                dest = kwargs.get("device", args[1] if len(args) > 1 else None)
                if not self.in_encoder or dest is None or torch.device(dest).type != "cuda":
                    return False
                data = args[0] if args else kwargs.get("tensors")
                n = cpu_bytes(data)
                if n:
                    self.transfer_bytes.append({"stage": stage, "bytes": n})
                return n > 0

            return applies

        observe(
            mm_inputs,
            "_nested_tensors_h2d",
            "image_field_h2d",
            stack,
            when=transfer("image_field_h2d"),
        )
        observe(
            runner_module,
            "async_tensor_h2d",
            "projected_h2d",
            stack,
            when=transfer("projected_h2d"),
        )
        observe(runner, "_prepare_inputs", "runner_prepare", stack)
        observe(vt.patch_embedder, "forward", "patch_embedding", stack)
        observe(vt.encoder, "forward", "vision_encoder", stack)
        observe(vt.pooler, "forward", "pooling", stack)
        observe(m.embed_vision, "forward", "projection", stack)
        observe(m, "embed_multimodal", "image_path", stack, after=self.on_images)
        observe(
            m.language_model.model, "forward", "language_prefill", stack, before=self.on_language
        )
        observe(m, "compute_logits", "vocab", stack, after=self.on_logits)
        observe(runner, "_sample", "sampling", stack)
        if self.parity:

            def native_logits(module, args, out):
                self.record("native", out.detach().clone())

            stack.callback(
                m.language_model.logits_processor.register_forward_hook(native_logits).remove
            )

    def on_images(self, args, kwargs, result):
        if self.parity:
            self.projections.extend(x.detach().clone() for x in field_rows(result))
            self.pixels.extend(x.detach() for x in field_rows(kwargs["pixel_values"]))
        self.positions.extend(x.detach() for x in field_rows(kwargs["pixel_position_ids"]))

    def on_language(self, args, kwargs):
        runner = self.runner
        [uid] = list(runner.input_batch.req_ids)
        req = runner.requests[uid]
        if (
            not (uid == self.uid or uid.startswith(self.uid + "-"))
            or (req.sampling_params.extra_args or {}).get("vision_nonce") != self.nonce
        ):
            raise ValueError("another request or nonce reached the worker")
        matched = self.view["text"] if self.row["arm"] == "text" else self.view["ids"]
        if (
            list(req.prompt_token_ids) != matched
            or req.sampling_params.max_tokens != 1
            or list(map(int, runner.query_start_loc.np[:2])) != [0, len(matched)]
            or int(runner.input_batch.num_computed_tokens_cpu[0]) != 0
        ):
            raise ValueError("nonexclusive prefill, changed tokens or reused prefix")
        self.record("uid", uid)
        pos = kwargs["positions"] if "positions" in kwargs else args[1]
        self.record("positions", pos.detach().clone())
        for item in req.mm_features or []:
            r = item.mm_position
            self.features.append(
                {
                    "modality": item.modality,
                    "identifier": item.identifier,
                    "offset": int(r.offset),
                    "length": int(r.length),
                    "count": r.get_num_embeds(),
                    "mask": r.is_embed.detach().cpu().tolist()
                    if self.parity and r.is_embed is not None
                    else None,
                }
            )
        if self.parity:
            emb = kwargs["inputs_embeds"]
            if emb.shape != (len(matched), 2816):
                raise ValueError("unexpected real language input")
            self.record("embeddings", emb.detach().clone())
            from vllm.forward_context import get_forward_context

            metadata = get_forward_context().attn_metadata
            groups = metadata if isinstance(metadata, list) else [metadata]
            scopes = []
            for group in groups:
                if group is None:
                    continue
                for name, attn in group.items():
                    if ".layers." in name:
                        bounds = getattr(attn, "mm_prefix_range", None)
                        entry = {
                            "name": name,
                            "field_exposed": hasattr(attn, "mm_prefix_range"),
                            "ranges": None if bounds is None else list(bounds.get(0, [])),
                        }
                        for attr in ("mm_prefix_range_tensor", "mm_prefix_query_range_tensor"):
                            if hasattr(attn, attr):
                                tensor = getattr(attn, attr)
                                entry[attr] = None if tensor is None else tensor.detach().clone()
                        scopes.append(entry)
            self.record("attention_scopes", scopes)

    def on_logits(self, args, kwargs, out):
        if out.shape != (1, 262144):
            raise ValueError("unexpected sampled vocabulary shape")
        if self.parity:
            self.record("sampler", out.detach().clone())

    def finish(self):
        times = self.clock.finish()
        expected = self.view["text"] if self.row["arm"] == "text" else self.view["ids"]
        if cpu(self.values["positions"]).flatten().tolist() != list(range(len(expected))):
            raise ValueError("observed absolute positions differ")
        result = {
            "row_id": self.row["row_id"],
            "arm": self.row["arm"],
            "variant": self.row["variant"],
            "uid": self.values["uid"],
            "nonce": self.nonce,
            "last_position": len(expected) - 1,
            "worker_clock": clock_domain(),
            "features": self.features,
            "stages": times,
            "transfers": self.transfer_bytes,
            "valid_patches": [int((p[..., 0] >= 0).sum()) for p in self.positions],
            "patch_capacity": [int(p.shape[0]) for p in self.positions],
        }
        if self.parity:
            emb = cpu(self.values["embeddings"])
            for item in self.values["attention_scopes"]:
                for key in ("mm_prefix_range_tensor", "mm_prefix_query_range_tensor"):
                    if item.get(key) is not None:
                        item[key] = cpu(item[key])
            result.update(
                embeddings_sha256=digest(emb),
                attention_scopes=self.values["attention_scopes"],
                projected_sha256=[digest(x) for x in self.projections],
                pixels_sha256=[digest(x) for x in self.pixels],
                patch_positions_sha256=[digest(x) for x in self.positions],
                mounted_sha256=[
                    digest(emb[s + 1 : s + 1 + c["rows"]])
                    for s, c in zip(self.view["offsets"], self.view["crops"], strict=True)
                ],
                native_logits=cpu(self.values["native"]),
                sampler_logits=cpu(self.values["sampler"]),
            )
            if self.row["role"] == "reference":
                result["projections"] = [cpu(x) for x in self.projections]
        return result


class VisionWorker:
    def gemma_vision(self, action, data):
        if action == "attach":
            from vllm.model_executor.models import gemma4_mm
            from vllm.v1.worker import gpu_model_runner

            if hasattr(self, "_vision_run") or getattr(self, "use_v2_model_runner", False):
                raise ValueError("wrong or already attached worker")
            for path, expected in (
                (
                    gemma4_mm.__file__,
                    "21f216a93c2386ee37b983d5da788c685e8465d9c18356c48c3bda912087bdd4",
                ),
                (
                    gpu_model_runner.__file__,
                    "4cf95efe4ea8caa3110dcd231ff95ceb97e8136f5056e6bdd388300a484c4a81",
                ),
            ):
                if hashlib.sha256(Path(path).read_bytes()).hexdigest() != expected:
                    raise ValueError("original image code differs")
            raw = Path(__file__).with_name("vision-book.json").read_bytes()
            book = json.loads(raw)
            if (
                hashlib.sha256(raw).hexdigest() != data["book_sha256"]
                or book["kind"] != data["kind"]
            ):
                raise ValueError("worker registered a different input book")
            m = self.model_runner.get_model()
            if (
                not isinstance(m, gemma4_mm.Gemma4ForConditionalGeneration)
                or len(m.language_model.model.layers) != 30
            ):
                raise ValueError("unexpected model or layer count")
            self._vision_run = {"book": book, "next": 0, "active": None, "nonces": set()}
            return {
                "model": type(m).__name__,
                "book_sha256": data["book_sha256"],
                "gpu": torch.cuda.get_device_name(),
            }
        state = self._vision_run
        if action == "detach":
            if state["active"] is not None:
                state["active"].stack.close()
            del self._vision_run
            return True
        if action == "arm":
            row = state["book"]["order"][state["next"]]
            if (
                state["active"] is not None
                or row["row_id"] != data["row_id"]
                or row["arm"] != data["arm"]
                or not data["nonce"]
                or data["nonce"] in state["nonces"]
            ):
                raise ValueError("replayed or out-of-order request")
            state["nonces"].add(data["nonce"])
            state["next"] += 1
            state["active"] = RequestProbe(
                self.model_runner,
                row,
                state["book"]["variants"][row["variant"]],
                data["nonce"],
                data["uid"],
                state["book"]["kind"] == "parity",
            )
            return True
        if action == "take" and state["active"] is not None:
            probe = state["active"]
            try:
                buf = io.BytesIO()
                torch.save(probe.finish(), buf)
                return buf.getvalue()
            finally:
                probe.stack.close()
                state["active"] = None
        raise ValueError("unexpected vision action")
