"""Run packed, first-order VJP and full optimizer controls on the 30-layer CPU fixture."""
import argparse
from contextlib import ExitStack
import gc
import json
from pathlib import Path
import weakref
from unittest.mock import patch

import torch

import check_packed_expert_speed as controls
import native_expert_math as math
import packed_experts_batched as candidate
from packed_gemma import materialize, open_shards
from pilot_inputs import require


def write(path, record):
    with path.open("x", encoding="utf-8") as output:
        json.dump(record, output, indent=2, allow_nan=False)


def load_layer(owner, decoder, root, config, capacity):
    reader = open_shards(decoder, root, "cpu", 0)
    owner.callback(reader.close)
    reader.capacity = capacity
    net, _ = materialize(config, reader, "cpu")
    return net, reader


def exercise(experts, ids, data, weights, cot, both=True):
    samples = []
    inputs = ((True, True), (True, False), (False, True)) if both else ((True, True),)
    for hidden_grad, router_grad in inputs:
        h = data.detach().requires_grad_(hidden_grad)
        w = weights.detach().requires_grad_(router_grad)
        with torch.inference_mode():
            first = experts(h, ids, w)
        out = experts(h, ids, w)
        selected = tuple(t for t in (h, w) if t.requires_grad)
        grads = []
        if out.requires_grad:
            for i, signal in enumerate(cot):
                grads.extend(torch.autograd.grad(out, selected, signal, retain_graph=i == 0))
        samples.append(controls.digest([first, out, out.requires_grad, *grads]))
    return samples


def normal(kernel, decoder, path, cfg, capacity):
    with ExitStack() as owner:
        net, reader = load_layer(owner, decoder, path, cfg, capacity)
        scales = owner.enter_context(math.correction(net, "w4a4-ste"))
        require(all(s["different_w1_w3_globals"] == 3 for s in scales.values()), "unequal W1/W3 lost")
        if kernel:
            audit = owner.enter_context(candidate.batched_execution(net))
        else:
            audit = {"mode": "stock"}
        experts = net.model.language_model.layers[0].experts
        gen = torch.Generator().manual_seed(10636)
        data = torch.randn(16, 7, dtype=torch.bfloat16, generator=gen).T
        weights = torch.randn(3, 7, generator=gen).T
        cot = [torch.randn(16, 7, dtype=torch.bfloat16, generator=gen).T for _ in range(2)]
        ids = torch.tensor([[2, 0, 1], [1, 2, 0], [0, 1, 2], [1, 0, 2],
                            [0, 2, 1], [2, 1, 0], [1, 0, 2]], dtype=torch.int32).T.contiguous().T
        cases = [
            ("noncontiguous", ids, data, weights, cot),
            ("bf16_router", ids, data, weights.bfloat16(), cot),
            ("one_expert", ids[:1, :1], data[:1], weights[:1, :1], [v[:1] for v in cot]),
            ("uneven", ids[:, :2], data, weights[:, :2], cot),
            ("within_token_duplicate", ids.index_select(1, torch.tensor([1, 0, 1])),
             data, weights, cot),
            ("no_tokens", ids[:0], data[:0], weights[:0], [v[:0] for v in cot]),
            ("no_choices", ids[:, :0], data, weights[:, :0], cot),
        ]
        cases_out = {name: exercise(experts, *args) for name, *args in cases}
        require(reader.cached_bytes == sum(t.numel() * t.element_size() for t in reader.cache.values())
                and reader.cached_bytes <= capacity, "reader LRU accounting changed")
        for bad in (-(2**63), -1, 3, 2**63-1):
            wrong = ids.long()
            wrong[0, 0] = bad
            controls.expect_error(lambda: experts(data, wrong, weights))
        require(torch.equal(experts.last_routes, wrong) or not kernel, "lost last routed IDs")
        info = {"mode": audit["mode"], "capacity_bytes": capacity, "cache_bytes": reader.cached_bytes,
                "actual_decodes": reader.decode_count, "audit": audit}
    require("forward" not in experts.__dict__, "owner leaked the hook")
    return cases_out, info


def lifecycle(decoder, path, cfg):
    with ExitStack() as stage:
        network, reader = load_layer(stage, decoder, path, cfg, 0)
        controls.expect_error(lambda: stage.enter_context(candidate.batched_execution(network)))
        stage.enter_context(math.correction(network, "w4a4-ste"))
        blocks = network.model.language_model.layers
        with patch.object(blocks[-1].experts, "one", lambda *_: None):
            controls.expect_error(lambda: stage.enter_context(candidate.batched_execution(network)))
        require(all("forward" not in block.experts.__dict__ for block in blocks), "partial setup leaked")
        experts = blocks[0].experts
        ids = torch.tensor([[1, 2], [0, 1], [2, 0]])
        data = torch.randn(3, 16, dtype=torch.bfloat16).requires_grad_()
        weights = torch.rand(3, 2).requires_grad_()
        sinks = []
        joint = candidate._joint_weight
        implementation = reader.expert_matrix.__func__.__globals__
        decode = implementation["dequant_nvfp4"]
        def watch(fn):
            def call(*args, **kwargs):
                t = fn(*args, **kwargs)
                sinks.append(weakref.ref(t))
                return t
            return call
        with patch.dict(implementation, {"dequant_nvfp4": watch(decode)}), \
                patch.object(candidate, "_joint_weight", watch(joint)), candidate.batched_execution(network):
            controls.expect_error(lambda: stage.enter_context(candidate.batched_execution(network)))
            output = experts(data, ids, weights)
            gc.collect()
            require(sinks and not any(ref() is not None for ref in sinks), "evicted matrix retained by graph")
            torch.autograd.grad(output.sum(), (data, weights), retain_graph=True)
            gc.collect()
            require(not any(ref() is not None for ref in sinks), "evicted matrix retained after VJP")
        controls.expect_error(lambda: torch.autograd.grad(output.sum(), data))
        try:
            with candidate.batched_execution(network), patch.object(math, "block_qdq",
                                                                    side_effect=RuntimeError("control fault")):
                experts(data, ids, weights)
        except RuntimeError as err:
            require(str(err) == "control fault", "unexpected exception")
        else:
            raise AssertionError("operator fault was swallowed")
        require(all("forward" not in block.experts.__dict__ for block in blocks), "fault leaked a hook")
        return {"checks": ["unregistered_math", "partial_install", "nested_install", "no_weights_saved",
                           "no_weights_retained_after_vjp", "expired_owner", "operator_exception"],
                "decoded_or_joined_tensors_observed": len(sinks), "live_afterwards": 0}


def macro(decoder, path, cfg, root):
    cache, batches = controls.macro_inputs()
    original = controls.expert_execution
    def select(network, mode):
        return candidate.batched_execution(network) if mode == "batched-exact" else original(network, mode)
    summary = {}
    with patch.object(controls, "expert_execution", select):
        for arm in ("A", "B"):
            outcomes = []
            for mode in ("stock", "batched-exact"):
                row = controls.run_macro(decoder, path, cfg, arm, mode, cache, batches)
                write(root / f"{arm}-{mode}.json", row)
                outcomes.append(row["fingerprint"])
                if mode == "batched-exact":
                    require(row["audit"]["batched_forwards"] == 960
                            and row["audit"]["backward_calls"] > 0 and row["audit"]["weight_reloads"] > 0
                            and row["audit"]["duplicate_fallbacks"] == 0, "macro did not use the candidate")
            require(outcomes[0] == outcomes[1], f"{arm} differed on a complete update")
            summary[arm] = outcomes
            print(arm, *outcomes, flush=True)
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--decoder", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--suite", required=True, choices=("layer", "macro"))
    args = parser.parse_args()
    args.out.mkdir(exist_ok=False)
    torch.set_num_threads(1)
    path, cfg = controls.fixture(args.out)
    result = {"suite": args.suite, "device": "cpu", "torch": str(torch.__version__)}
    if args.suite == "layer":
        runs = []
        for cap in (0, 1024, 1 << 20):
            previous, old_info = normal(False, args.decoder, path, cfg, cap)
            actual, new_info = normal(True, args.decoder, path, cfg, cap)
            for name in previous:
                require(previous[name] == actual[name], f"layer/VJP mismatch: {name}, {cap}")
            runs.append({"stock": old_info, "batched": new_info, "same_cases": sorted(actual)})
        result.update(runs=runs, controls=lifecycle(args.decoder, path, cfg), same=previous)
    else:
        result["results"] = macro(args.decoder, path, cfg, args.out)
    write(args.out / "result.json", result)
    print(args.suite, "passed", flush=True)


if __name__ == "__main__":
    main()
