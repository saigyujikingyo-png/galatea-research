"""Use vLLM's native grouped NVFP4 CUTLASS experts for a new diagnostic engine.

The previous trace driver, eight inputs, model files, route and attention stay bound
by the physical host. The observer below records the actual expert calls in each
request without reading or synchronizing their device tensors.
"""

from hashlib import sha256
from importlib import import_module
from pathlib import Path
import os
from uuid import UUID

from trace_worker import TraceWorker

# Both arms use the same trace driver and observer. Only the selected expert backend changes.
PROFILES = {
    "stock": (
        "flashinfer_cutlass",
        "FLASHINFER_CUTLASS",
        "StockWorker",
        "flashinfer_cutlass_moe",
        "FlashInferExperts",
        "82e1784f277df2d4e079b61c3af68fa11375e0f71f6cd9a7a95111c885e75963",
    ),
    "repair": (
        "cutlass",
        "VLLM_CUTLASS",
        "RepairWorker",
        "cutlass_moe",
        "CutlassExpertsFp4",
        "d2228313c93fd4d87d3f89e44a218a697803bb29d1bc73018e71ee77deef5880",
    ),
}


EXPERT_SOURCE_SHA256 = sha256(Path(__file__).read_bytes()).hexdigest()
QUANT_METHOD = "vllm.model_executor.layers.quantization.modelopt.ModelOptNvFp4FusedMoE"
OPERAND = {"stock": (1408, "torch.uint8"), "repair": (2816, "torch.bfloat16")}


def worker_process():
    # proc(5) field 22, counted from field 3 after the (possibly spaced) command.
    fields = Path("/proc/self/stat").read_text().rsplit(")", 1)[1].split()
    return {
        "pid": os.getpid(),
        "birth_ticks": fields[19],
        "boot_id": str(
            UUID(Path("/proc/sys/kernel/random/boot_id").read_text().strip())
        ),
    }


def engine_options(options, *, arm):
    """Construct the two explicitly selected AsyncEngineArgs from the same original options."""
    backend, _, worker, _, _, _ = PROFILES[arm]
    if options.get("moe_backend", "auto") not in ("auto", backend):
        raise ValueError("unexpected original MoE backend")
    extension = "expert_repair." + worker
    if options.get("worker_extension_cls") not in (
        None,
        "",
        "trace_worker.TraceWorker",
        extension,
    ):
        raise ValueError("unexpected original worker extension")
    return {**options, "moe_backend": backend, "worker_extension_cls": extension}


def loaded_experts(layers, expert_type, expected_backend):
    if len(layers) != 30:
        raise ValueError("expected all 30 Gemma4 blocks")
    experts = []
    for depth, layer in enumerate(layers, 1):
        method = layer.experts.routed_experts.quant_method
        actual = method.moe_kernel.fused_experts
        if (
            type(method).__module__ + "." + type(method).__qualname__ != QUANT_METHOD
            or type(actual) is not expert_type
            or method.experts_cls is not expert_type
            or method.nvfp4_backend.value != expected_backend
            or method.use_a16
            or method.per_token_activation
        ):
            raise ValueError(f"wrong loaded NVFP4 expert at layer {depth}")
        experts.append(actual)
    if len(set(map(id, experts))) != 30:
        raise ValueError("expected one expert kernel instance per layer")
    return experts


def observe_calls(experts, active, arm):
    """Join per-layer host launch witnesses to this row's original real-consumer trace."""
    _, backend, _, _, _, source_sha = PROFILES[arm]
    trace = active["trace"]
    expected_rows = len(active["row"]["ids"])
    chunks = [[] for _ in experts]

    widths = []

    def wrap(depth, original):
        def observe(**args):
            n = args["topk_ids"].shape[0]
            hidden = args["hidden_states"]
            # The FlashInfer wrapper may receive packed NVFP4. The native grouped
            # path quantizes internally and takes BF16 activations. Record the actual shape.
            if (
                not 0 < n <= expected_rows
                or args["topk_ids"].shape != (n, 8)
                or args["topk_weights"].shape != (n, 8)
                or hidden.ndim != 2
                or hidden.shape[0] != n
                or (hidden.shape[1], str(hidden.dtype)) != OPERAND[arm]
                or str(args["output"].dtype) != "torch.bfloat16"
                or args["output"].shape != (n, 2816)
            ):
                raise ValueError(f"unexpected expert operands at layer {depth + 1}")
            result = original(**args)
            chunks[depth].append(n)
            widths[depth].append([hidden.shape[1], str(hidden.dtype)])
            return result

        return observe

    for depth, expert in enumerate(experts):
        widths.append([])
        if "apply" in vars(expert):
            raise ValueError("expert apply already has an instance override")
        expert.apply = wrap(depth, expert.apply)
        active["stack"].callback(delattr, expert, "apply")

    finish = trace.finish

    def finish_observed():
        result = finish()
        if any(sum(rows) != expected_rows for rows in chunks):
            raise ValueError(
                "registered token rows did not traverse all 30 native expert kernels"
            )
        result["moe_backend"] = {
            "arm": arm,
            "name": backend,
            "observer_sha256": EXPERT_SOURCE_SHA256,
            "worker_process": worker_process(),
            "ordinal": active["row"]["index"],
            "implementation_sha256": source_sha,
            "client_uid": active["uid"],
            "nonce": active["nonce"],
            "token_rows_per_layer": chunks,
            "hidden_width_dtype": widths,
        }
        return result

    trace.finish = finish_observed
    active["stack"].callback(delattr, trace, "finish")


class _ExpertWorker(TraceWorker):
    def native_trace(self, action, data):
        if action == "attach":
            if hasattr(self, "_expert_attached_once"):
                raise ValueError("a fresh worker can attach only once")
            self._expert_attached_once = True
            _, backend, _, name, symbol, expected_hash = PROFILES[
                self._galatea_expert_arm
            ]
            module = import_module(
                "vllm.model_executor.layers.fused_moe.experts." + name
            )
            if sha256(Path(module.__file__).read_bytes()).hexdigest() != expected_hash:
                raise ValueError(
                    "loaded FP4 expert source differs from the reviewed implementation"
                )
            expert_type = getattr(module, symbol)
            identity = TraceWorker.native_trace(self, action, data)
            try:
                layers = self._pilot_capture.model.language_model.model.layers
                self._repair_experts = loaded_experts(layers, expert_type, backend)
            except BaseException:
                TraceWorker.native_trace(self, "detach", {})
                raise
            return {
                **identity,
                "moe_backend": backend,
                "observer_sha256": EXPERT_SOURCE_SHA256,
                "worker_process": {
                    **worker_process(),
                    "requests_before_attach": 0,
                    "quant_methods": [QUANT_METHOD] * len(self._repair_experts),
                },
                "actual_expert_class": module.__name__ + "." + symbol,
                "actual_expert_layers": len(self._repair_experts),
                "expert_source_sha256": expected_hash,
            }
        if action == "detach":
            try:
                return TraceWorker.native_trace(self, action, data)
            finally:
                self.__dict__.pop("_repair_experts", None)
        result = TraceWorker.native_trace(self, action, data)
        if action == "arm":
            state = self._first_block_trace
            try:
                observe_calls(
                    self._repair_experts, state["active"], self._galatea_expert_arm
                )
            except BaseException:
                state["active"]["stack"].close()
                self._pilot_capture.active = None
                state["active"] = None
                raise
        return result


class StockWorker(_ExpertWorker):
    _galatea_expert_arm = "stock"


class RepairWorker(_ExpertWorker):
    _galatea_expert_arm = "repair"
