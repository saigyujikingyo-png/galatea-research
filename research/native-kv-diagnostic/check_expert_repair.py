"""Targeted CPU checks for the two expert backends and the original grouped FP4 driver."""

import argparse
import ast
from contextlib import ExitStack
from enum import Enum
import hashlib
import json
from pathlib import Path
from types import SimpleNamespace as NS
from unittest.mock import patch

import torch
from torch.nn import functional as F

from expert_repair import (
    QUANT_METHOD,
    PROFILES,
    engine_options,
    loaded_experts,
    observe_calls,
)


def source(root, name, digest):
    data = (root / name).read_bytes()
    assert hashlib.sha256(data).hexdigest() == digest
    return ast.parse(data)


def load_nodes(nodes, env):
    code = "from __future__ import annotations\n" + "\n".join(ast.unparse(node) for node in nodes)
    exec(compile(code, "<pinned-vllm-cpu-control>", "exec"), env)


def named(nodes, name):
    return next(node for node in nodes if getattr(node, "name", None) == name)


# The class is a CPU stand-in for the quantization method whose module and class the worker attests.
Method = type("ModelOptNvFp4FusedMoE", (NS,), {"__module__": QUANT_METHOD.rsplit(".", 1)[0]})


def operands(n, width):
    return dict(
        hidden_states=torch.empty(
            n,
            width,
            dtype=torch.uint8 if width == 1408 else torch.bfloat16,
            device="meta",
        ),
        output=torch.empty(n, 2816, dtype=torch.bfloat16, device="meta"),
        topk_ids=torch.empty(n, 8, dtype=torch.int32, device="meta"),
        topk_weights=torch.empty(n, 8, device="meta"),
    )


def observers(arm):
    class Expert:
        def apply(self, **inputs):
            return inputs["output"]

    class Trace:
        def finish(self):
            return {"downstream_checked": True}

    expected = PROFILES[arm][1]
    layers = []
    for _ in range(30):
        method = Method(
            moe_kernel=NS(fused_experts=Expert()),
            experts_cls=Expert,
            nvfp4_backend=NS(value=expected),
            use_a16=False,
            per_token_activation=False,
        )
        layers.append(NS(experts=NS(routed_experts=NS(quant_method=method))))
    kernels = loaded_experts(layers, Expert, expected)
    bad = layers[17].experts.routed_experts.quant_method
    bad.nvfp4_backend = NS(value="UNEXPECTED")
    try:
        loaded_experts(layers, Expert, expected)
    except ValueError:
        pass
    else:
        raise AssertionError("accepted a false backend at one layer")
    bad.nvfp4_backend = NS(value=expected)
    width = 1408 if arm == "stock" else 2816
    with ExitStack() as stack:
        trace = Trace()
        active = {
            "stack": stack,
            "trace": trace,
            "row": {"ids": [0] * 443, "index": 0},
            "uid": "cpu-client",
            "nonce": "cpu-row",
        }
        observe_calls(kernels, active, arm)
        for k in kernels[:-1]:
            assert k.apply(**operands(443, width)).shape == (443, 2816)
        try:
            trace.finish()
        except ValueError:
            pass
        else:
            raise AssertionError("accepted a skipped real apply")
        for n in (221, 222):
            kernels[-1].apply(**operands(n, width))
        report = trace.finish()["moe_backend"]
        assert report["token_rows_per_layer"] == [[443]] * 29 + [[221, 222]]
        assert (
            report["implementation_sha256"] == PROFILES[arm][-1]
            and report["client_uid"] == active["uid"]
        )
    assert all("apply" not in vars(k) for k in kernels) and "finish" not in vars(trace)
    return {
        "backend": expected,
        "layers": len(kernels),
        "tokens": 443,
        "two_chunk_last_layer": [221, 222],
        "wrong_layer_refused": True,
        "missing_call_refused": True,
        "restored": True,
    }


def extension_rpc(root, image, arm):
    import expert_repair
    from trace_worker import TraceWorker

    cli, backend, worker_name, module_name, class_name, source_hash = PROFILES[arm]
    # Execute the release's own extension injection. Give each backend its own worker class
    # just as separate engine processes do. The pilot parent is replaced only in this CPU test.
    tree = source(
        root,
        "worker_base.py",
        "71e3047f7b53b3b43e25c76aa29ec84d49e774d032919061c945935c62a9dd37",
    )
    init = named(named(tree.body, "WorkerWrapperBase").body, "init_worker")
    (loader,) = [
        node
        for node in init.body
        if isinstance(node, ast.If)
        and ast.unparse(node.test) == "parallel_config.worker_extension_cls"
    ]

    class CoreBase:
        pass

    class Core(CoreBase):
        pass

    name = "expert_repair." + worker_name
    extension = getattr(expert_repair, worker_name)
    opts = engine_options({}, arm=arm)
    assert opts == {"moe_backend": cli, "worker_extension_cls": name}
    load_nodes(
        [loader],
        dict(
            parallel_config=NS(worker_extension_cls=name),
            worker_class=Core,
            resolve_obj_by_qualname={name: extension}.__getitem__,
            logger=NS(info=lambda *args: None),
        ),
    )

    actual_type = type(class_name, (), {"apply": lambda self, **kw: kw["output"]})
    module_path = image / "vllm/model_executor/layers/fused_moe/experts" / (module_name + ".py")
    full_name = "vllm.model_executor.layers.fused_moe.experts." + module_name
    module = NS(__name__=full_name, __file__=str(module_path), **{class_name: actual_type})
    kernels = [actual_type() for _ in range(30)]
    layers = [
        NS(
            experts=NS(
                routed_experts=NS(
                    quant_method=Method(
                        moe_kernel=NS(fused_experts=k),
                        experts_cls=actual_type,
                        nvfp4_backend=NS(value=backend),
                        use_a16=False,
                        per_token_activation=False,
                    )
                )
            )
        )
        for k in kernels
    ]

    class Trace:
        def finish(self):
            return {"downstream_checked": True}

    def prior(self, action, data):
        if action == "attach":
            self._pilot_capture = NS(
                model=NS(language_model=NS(model=NS(layers=layers))), active=None
            )
            self._first_block_trace = {"active": None}
            return {"model_class": "cpu_stub"}
        if action == "arm":
            self._first_block_trace["active"] = {
                "row": {"ids": range(443), "index": 0},
                "trace": Trace(),
                "stack": ExitStack(),
                **data,
            }
            return True
        if action == "take":
            a = self._first_block_trace["active"]
            try:
                return a["trace"].finish()
            finally:
                a["stack"].close()
                self._first_block_trace["active"] = None
        if action == "detach":
            a = self._first_block_trace.pop("active")
            if a:
                a["stack"].close()
            del self._first_block_trace, self._pilot_capture
            return True
        raise AssertionError(action)

    worker = Core()
    width = 1408 if arm == "stock" else 2816
    with (
        patch.object(TraceWorker, "native_trace", prior),
        patch.object(expert_repair, "import_module", {full_name: module}.__getitem__),
    ):
        attach = worker.native_trace("attach", {})
        assert attach["moe_backend"] == backend and attach["expert_source_sha256"] == source_hash
        assert (
            attach["actual_expert_class"] == full_name + "." + class_name
            and attach["actual_expert_layers"] == 30
        )
        assert worker.native_trace("arm", {"uid": "cpu-uid", "nonce": "cpu-nonce"})
        for kernel in kernels:
            kernel.apply(**operands(443, width))
        evidence = worker.native_trace("take", {})["moe_backend"]
        assert evidence["token_rows_per_layer"] == [[443]] * 30 and evidence["nonce"] == "cpu-nonce"
        assert all("apply" not in vars(k) for k in kernels)
        assert worker.native_trace("detach", {}) and vars(worker) == {"_expert_attached_once": True}
        try:
            worker.native_trace("attach", {})
        except ValueError as exc:
            assert "fresh worker" in str(exc)
        else:
            raise AssertionError("second attach to the same process accepted")
    return {
        "rpc_sequence": ["attach", "arm", "take", "detach"],
        "inherited_extension": name,
        "layers_called": 30,
        "scope": "upstream pinned loader, actual image expert file, simulated original pilot on CPU",
    }


class CpuPrimitives:
    """Replace the unavailable CUDA sorter/FP4 GEMMs, retaining the actual Python grouping and merge."""

    def __init__(self, down, maps, *, corrupt):
        self.down, self.maps, self.corrupt = down, maps, corrupt
        self.order = None
        self.experts = None
        self.calls = []

    def get_cutlass_moe_mm_data(
        self, ids, offsets, sizes1, sizes2, a_map, c_map, e, n, k, sf, *, is_gated
    ):
        self.calls.append("group")
        flat = ids.flatten().long()
        shuffled = self.maps
        self.order = shuffled[torch.argsort(flat[shuffled], stable=True)]
        self.experts = flat[self.order]
        inv = torch.argsort(self.order)
        a_map.copy_(self.order // ids.shape[1])
        c_map.copy_(inv.roll(1) if self.corrupt else inv)
        offsets.zero_()
        sf.zero_()
        sizes1.zero_()
        sizes2.zero_()
        assert is_gated

    def shuffle_rows(self, x, order):
        return x[order.long()]

    def scaled_fp4_experts_quant(self, x, *args):
        # Identity only for this CPU routing/merge check. No NVFP4 numerical claim.
        return x, None

    def cutlass_fp4_moe_mm(
        self, output, x, w, a_scale, w_scale, scales, sizes, offsets, scale_offsets
    ):
        down = output.shape[1] == self.down.shape[1] and self.calls[-1] == "up"
        self.calls.append("down" if down else "up")
        weights = self.down if down else self.up
        values = torch.bmm(weights[self.experts], x.float().unsqueeze(-1)).squeeze(-1)
        output.copy_(values)


def verify_image(image, clearance):
    raw = (image / "SOURCE-RECEIPT.json").read_bytes()
    receipt = json.loads(raw)
    prior = json.loads(clearance.read_bytes())
    assert receipt["signed_by"] == prior["owner"] == "Cedar"
    assert receipt["container"] == prior["owned_stages"]["wave"]["cid"]
    assert receipt["prior_clearance_sha256"] == hashlib.sha256(clearance.read_bytes()).hexdigest()
    hashes = {}
    for name, record in (receipt["files"] | receipt["support"]).items():
        data = (image / name).read_bytes()
        value = hashlib.sha256(data).hexdigest()
        assert (
            len(data) == record["bytes"]
            and value == record["sha256"] == record["readonly_mirror_sha256"]
        )
        hashes[name] = value
    assert len(receipt["files"]) == 5 and len(receipt["support"]) == 3
    return dict(
        receipt_sha256=hashlib.sha256(raw).hexdigest(),
        image=receipt["image_id"],
        container=receipt["container"],
        actual_files=hashes,
    )


def grouped_driver(root, image):
    moe = image / "vllm/model_executor/layers/fused_moe"
    backend = source(moe / "experts", "cutlass_moe.py", PROFILES["repair"][-1])
    activation = source(
        root,
        "activation.py",
        "d955095c44b8de4954da61efa01f2e360eda76f4724eb53dd98d7b8f5cb9048f",
    )
    oracle = source(
        moe / "oracle",
        "nvfp4.py",
        "7508ae9c8cc248ee14e664ec51481bb10ba38e3891e2e4a5e509be13198e5fab",
    )
    env = {"torch": torch, "Enum": Enum}
    load_nodes(
        [
            named(oracle.body, "NvFp4MoeBackend"),
            named(oracle.body, "map_nvfp4_backend"),
        ],
        env,
    )
    for arm, profile in PROFILES.items():
        assert (
            env["map_nvfp4_backend"](engine_options({}, arm=arm)["moe_backend"]).value == profile[1]
        )
    act = named(activation.body, "MoEActivation")
    aset = next(
        n
        for n in activation.body
        if isinstance(n, ast.Assign)
        and any(getattr(t, "id", None) == "_APPLY_MOE_ACTIVATIONS" for t in n.targets)
    )
    load_nodes([act, aset, named(activation.body, "apply_moe_activation_supported")], env)
    gen = torch.Generator().manual_seed(24)

    def values(*shape):
        return torch.randint(-3, 4, shape, generator=gen).float() / 8

    k, n, e, m, top = 32, 16, 11, 9, 8
    x = values(m, k).bfloat16()
    w1 = values(e, n * 2, k)
    w2 = values(e, k, n)
    ids = torch.stack([torch.randperm(e, generator=gen)[:top] for _ in range(m)])
    weight = (torch.arange(1, top + 1, dtype=torch.float32) / 32).repeat(m, 1)

    def activate(z):
        gate, up = z.chunk(2, dim=-1)
        return F.gelu(gate, approximate="tanh") * up

    first = torch.einsum("mtok,mk->mto", w1[ids], x.float()).bfloat16()
    second = torch.einsum("mtko,mto->mtk", w2[ids], activate(first).float()).bfloat16()
    dense = (second * weight.bfloat16().unsqueeze(-1)).sum(1)

    def original_activation(activation, out, input, *, activation_config):
        assert activation is env["MoEActivation"].GELU_TANH
        out.copy_(activate(input))

    env.update(
        apply_moe_activation=original_activation,
        _resize_cache=lambda workspace, shape: workspace.flatten()[: shape[0] * shape[1]].view(
            shape
        ),
    )
    load_nodes(
        [
            named(backend.body, "_prepare_topk_ids_for_cutlass_fp4_moe"),
            named(backend.body, "run_cutlass_moe_fp4"),
        ],
        env,
    )
    cut = named(backend.body, "CutlassExpertsFp4")
    env.update(
        current_platform=NS(is_cuda=lambda: True, is_device_capability_family=lambda a: a == 120),
        kNvfp4Static=object(),
        kNvfp4Dynamic=object(),
    )
    for name in (
        "_supports_current_device",
        "_supports_activation",
        "_supports_quant_scheme",
    ):
        fn = named(cut.body, name)
        fn.decorator_list = []
        load_nodes([fn], env)
    assert env["_supports_current_device"]() and env["_supports_activation"](
        env["MoEActivation"].GELU_TANH
    )
    assert env["_supports_quant_scheme"](env["kNvfp4Static"], env["kNvfp4Dynamic"])
    deltas = []
    for corrupt in (False, False, False, True):
        ops = CpuPrimitives(w2, torch.randperm(m * top, generator=gen), corrupt=corrupt)
        ops.up = w1
        env["ops"] = ops
        output = torch.empty_like(x)
        packed1 = torch.empty(e, 2 * n, k // 2, dtype=torch.uint8)
        packed2 = torch.empty(e, k, n // 2, dtype=torch.uint8)
        scales = torch.ones(e)
        # Execute the installed expert method, including its actual choice of grouped kernel.
        layer = NS(
            a1_gscale=scales,
            a2_gscale=scales,
            w1_scale=packed1,
            w2_scale=packed2,
            g1_alphas=scales,
            g2_alphas=scales,
            activation_config=None,
            moe_problem_size=lambda *args: (e, m, n, k, top),
        )
        load_nodes([named(cut.body, "apply")], env)
        env["apply"](
            layer,
            output,
            x,
            packed1,
            packed2,
            weight,
            ids,
            env["MoEActivation"].GELU_TANH,
            e,
            None,
            None,
            None,
            torch.empty(m * top, max(k, 2 * n), dtype=torch.bfloat16),
            torch.empty(m * top, n, dtype=torch.bfloat16),
            None,
            False,
        )
        deltas.append(int((output != dense).sum()))
        assert ops.calls == ["group", "up", "down"]
    assert deltas[:3] == [0, 0, 0] and deltas[3] > 0
    stock = source(moe / "experts", "flashinfer_cutlass_moe.py", PROFILES["stock"][-1])
    stock_fn = named(named(stock.body, "FlashInferExperts").body, "apply")
    dispatched = []

    def fused(**kw):
        assert torch.equal(kw["token_selected_experts"], ids.to(torch.int))
        assert kw["token_final_scales"] is weight and kw["output"] is output
        assert len(kw["quant_scales"]) == 6 and kw["fc1_expert_weights"].dtype == torch.int64
        dispatched.append("flashinfer_cutlass_fused_moe")

    env.update(flashinfer_cutlass_fused_moe=fused, activation_to_flashinfer_type=lambda a: a)
    load_nodes([stock_fn], env)
    stock_layer = NS(
        quant_dtype="nvfp4",
        w1_scale=packed1,
        w2_scale=packed2,
        a1_gscale=scales,
        a2_gscale=scales,
        g1_alphas=scales,
        g2_alphas=scales,
        out_dtype=torch.bfloat16,
        tp_size=1,
        tp_rank=0,
        ep_size=1,
        ep_rank=0,
        use_deepseek_fp8_block_scale=False,
    )
    env["apply"](
        stock_layer,
        output,
        torch.empty(m, k // 2, dtype=torch.uint8),
        packed1,
        packed2,
        weight,
        ids,
        env["MoEActivation"].GELU_TANH,
        e,
        None,
        scales,
        None,
        None,
        None,
        None,
        False,
    )
    assert dispatched == ["flashinfer_cutlass_fused_moe"]
    return {
        "shape": [m, top, k],
        "stock_dispatch": dispatched,
        "candidate_dispatch": "CutlassExpertsFp4.apply → run_cutlass_moe_fp4",
        "changed_elements_vs_dense": deltas,
        "reference": "BF16 output and route weighting",
        "evidence": "pinned grouped Python driver; CUDA sorting, quantization and GEMMs replaced by CPU fixtures",
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--vllm-sources", required=True, type=Path)
    parser.add_argument("--image-source", required=True, type=Path)
    parser.add_argument("--clearance", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()
    base = {
        "worker_extension_cls": "trace_worker.TraceWorker",
        "tensor_parallel_size": 1,
        "dtype": "bfloat16",
        "enable_prefix_caching": False,
        "max_num_seqs": 1,
    }
    choices = {arm: engine_options(base, arm=arm) for arm in PROFILES}
    assert set(k for k in choices["stock"] if choices["stock"][k] != choices["repair"][k]) == {
        "worker_extension_cls",
        "moe_backend",
    }
    result = {
        "options": choices,
        "witnesses": {arm: observers(arm) for arm in PROFILES},
        "extension_rpc": {
            arm: extension_rpc(args.vllm_sources, args.image_source, arm) for arm in PROFILES
        },
        "actual_image": verify_image(args.image_source, args.clearance),
        "grouped_cpu": grouped_driver(args.vllm_sources, args.image_source),
        "gpu_requests": 0,
    }
    with args.out.open("x") as stream:
        json.dump(result, stream, indent=2)
        stream.write("\n")
