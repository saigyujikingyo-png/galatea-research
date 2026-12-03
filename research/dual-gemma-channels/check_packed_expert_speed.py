"""CPU controls for signed W4A4, including the ordinary six-pair/four-anchor update."""
import argparse
from contextlib import ExitStack
import hashlib
import json
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import torch
from safetensors.torch import load_file, save_file

import bridge_fit
from campaign_model import build_arm
from check_packed_gemma import make_golden
from language_math import language_correction
from native_expert_math import correction
from packed_expert_speed import MODES, expert_execution, ordered_routes
from packed_gemma import open_shards, materialize
from pilot_inputs import require
from shared_receiver import TextView, fresh_parameters
from test_campaign_math import CPUArithmetic


def digest(value):
    if isinstance(value, torch.Tensor):
        require(torch.isfinite(value).all().item(), "nonfinite control tensor")
        raw = value.detach().cpu().contiguous().reshape(-1).view(torch.uint8).numpy().tobytes()
        return {"dtype": str(value.dtype), "shape": list(value.shape),
                "sha256": hashlib.sha256(raw).hexdigest()}
    if isinstance(value, dict):
        return {key: digest(entry) for key, entry in value.items()}
    if isinstance(value, (list, tuple)):
        return [digest(entry) for entry in value]
    return value


def expect_error(fn):
    try:
        fn()
    except ValueError:
        return
    raise AssertionError("negative control was accepted")


def routes():
    fixtures = [torch.tensor([[2, 0, 1, 2], [1, 2, 2, 0], [2, 2, 1, 0]], dtype=torch.int32),
                torch.tensor([[2, 1, 2], [0, 3, 0], [3, 2, 0], [2, 0, 1]]).T,
                torch.zeros((0, 2), dtype=torch.long), torch.zeros((3, 0), dtype=torch.long)]
    for ids in fixtures:
        actual = [(e, choices.tolist(), tokens.tolist()) for e, choices, tokens in ordered_routes(ids, 4)]
        expected = []
        for expert in torch.unique(ids, sorted=True).tolist():
            choice, token = torch.where(ids.T == expert)
            expected.append((expert, choice.tolist(), token.tolist()))
        require(actual == expected, "routed expert, choice or token order changed")
    for invalid in (-1, 4):
        expect_error(lambda: list(ordered_routes(torch.tensor([[0, invalid]]), 4)))
    return {"order_controls": len(fixtures), "invalid_ids_rejected": 2}


def fixture(root):
    directory = root / "fixture"
    directory.mkdir()
    torch.manual_seed(19017)
    cfg, _ = make_golden(directory)
    # A fresh synthetic view forces different registered W1/W3 scales before BF16 rounding.
    bank = directory / "unequal-global.safetensors"
    tensors = load_file(directory / "fixture.safetensors")
    for key in list(tensors):
        if key.endswith(".up_proj.weight_scale_2"):
            tensors[key] = tensors[key] * 2
    save_file(tensors, bank)
    (directory / "model.safetensors.index.json").write_text(
        json.dumps({"weight_map": dict.fromkeys(tensors, bank.name)}), encoding="utf-8")
    return directory, cfg


def layers(stage, decoder, path, cfg, mode, capacity):
    reader = open_shards(decoder, path, "cpu", 0)
    stage.callback(reader.close)
    reader.capacity = capacity
    net, _ = materialize(cfg, reader, "cpu")
    scales = stage.enter_context(correction(net, "w4a4-ste"))
    require(all(s["different_w1_w3_globals"] == 3 for s in scales.values()), "missing unequal scale control")
    audit = stage.enter_context(expert_execution(net, mode))
    return net, reader, audit


def check_layer(decoder, path, cfg):
    torch.manual_seed(249)
    x = torch.randn(9, 16, dtype=torch.bfloat16)
    cot = torch.randn_like(x)
    alt = torch.randn_like(x)
    weight = torch.rand(9, 2)
    ids = torch.tensor([[0, 1], [1, 2], [2, 0]] * 3, dtype=torch.int32)
    results = []
    for capacity in (0, 1024, 1 << 20):
        for mode in MODES:
            with ExitStack() as stage:
                net, reader, audit = layers(stage, decoder, path, cfg, mode, capacity)
                one = net.model.language_model.layers[0].experts
                h, w = x.clone().requires_grad_(), weight.clone().requires_grad_()
                # Populate the same reader from a true inference context before enabling the VJP.
                with torch.inference_mode():
                    first = one(h.detach(), ids, w.detach())
                out = one(h, ids, w)
                dx, dw = torch.autograd.grad(out, (h, w), cot, retain_graph=True)
                dx2, dw2 = torch.autograd.grad(out, (h, w), alt)
                require(all(torch.count_nonzero(t).item() for t in (out, dx, dw, dx2, dw2)), "empty signal")
                require(reader.cached_bytes == sum(t.numel() * t.element_size() for t in reader.cache.values())
                        and reader.cached_bytes <= capacity, "expert cache exceeded its byte limit")
                evidence = digest([first, out, dx, dw, dx2, dw2])
                if not results:
                    reference = evidence
                require(evidence == reference, f"layer or VJP mismatch in {mode} at {capacity} bytes")
                if mode == "stable-reload":
                    require(audit["weight_reloads"] == 12, "registered autograd did not unpack both matrices")
                results.append({"capacity_bytes": capacity, "mode": mode, "audit": audit,
                                "cached_bytes": reader.cached_bytes, "decoder_calls": reader.decode_count})
            require("forward" not in one.__dict__, "expert hook survived its owner")
    return {"same_forward_and_two_vjps": reference, "runs": results}


def macro_inputs():
    generator = torch.Generator().manual_seed(7913)
    pairs, anchors, batches = {}, {}, []
    for step in range(2):
        batch = {"pairs": [], "anchors": []}
        for j in range(6):
            key = f"pair-{step}-{j}"
            batch["pairs"].append(key)
            pairs[key] = {"pair": key, "kind": f"kind-{j}", "family": f"family-{step}-{j}",
                          "events": [key + "-a", key + "-b"], "targets": [j % 2, 1 - j % 2],
                          "wires": torch.randn(2, 8, 16, generator=generator).bfloat16(),
                          "teacher_h": torch.randn(2, 2, 16, generator=generator).bfloat16(),
                          "ids": torch.tensor([[2, 3, 4 + j, 40 + step, 10]]),
                          "boundary": 2, "donor_scores": [[.5, -.5], [-.25, .25]]}
        for j in range(4):
            key = f"anchor-{step}-{j}"
            batch["anchors"].append(key)
            anchors[key] = {"anchor": key, "ids": torch.tensor([[2, 3, 60 + j, 65 + step]]),
                            "boundary": 2, "logits": torch.randn(1, 128, generator=generator).bfloat16()}
        batches.append(batch)
    return SimpleNamespace(pair=pairs.__getitem__, anchor=anchors.__getitem__), batches


def run_macro(decoder, path, cfg, arm, mode, cache, batches):
    device = torch.device("cpu")
    with ExitStack() as stage:
        net, reader, audit = layers(stage, decoder, path, cfg, mode, 1 << 20)
        stage.enter_context(language_correction(net, "combined", CPUArithmetic()))
        view = TextView(net)
        torch.manual_seed(5317)
        adapter = build_arm(arm, view, device)
        masters, opt = fresh_parameters(adapter)
        opt.param_groups[0]["lr"] = 3e-4
        stage.enter_context(patch.object(bridge_fit, "CHOICES", (36, 42)))  # target 128-word fixture
        steps = []
        for name, batch in zip(("local", "behavior"), batches, strict=True):
            packet, proof = bridge_fit.update(arm, adapter, view, device, cache, batch,
                                              torch.ones(2), masters, opt, name, observe=True)
            del packet["cache_read_seconds"]
            require(len(proof["pairs"]) == 6 and len(proof["anchors"]) == 4, "truncated macro")
            require(any(torch.count_nonzero(p.grad) for p in masters.values()), "empty master gradients")
            steps.append(digest({"packet": packet, "proof": proof, "bf16": adapter.state_dict(),
                                 "fp32": masters, "adam": opt.state_dict(),
                                 "grads": {key: p.grad for key, p in masters.items()}}))
        if mode != "stock":
            require(audit["layer_forwards"] == [32] * 30, "missing a physical layer or forward")
        fingerprint = hashlib.sha256(json.dumps(steps, sort_keys=True, allow_nan=False).encode()).hexdigest()
        return {"mode": mode, "steps": steps, "fingerprint": fingerprint, "audit": audit,
                "decoder_calls": reader.decode_count}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--decoder", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--suite", choices=("layer", "macro"), required=True)
    args = parser.parse_args()
    args.out.mkdir(exist_ok=False)
    torch.set_num_threads(1)
    path, cfg = fixture(args.out)
    report = {"suite": args.suite, "torch": str(torch.__version__), "device": "cpu", "routes": routes()}
    if args.suite == "layer":
        report["layer"] = check_layer(args.decoder, path, cfg)
        with ExitStack() as owner:
            reader = open_shards(args.decoder, path, "cpu", 0)
            owner.callback(reader.close)
            net, _ = materialize(cfg, reader, "cpu")
            expect_error(lambda: owner.enter_context(expert_execution(net, "stable-reload")))
            # A partial installation failing on a later layer must restore all earlier modules.
            active = owner.enter_context(correction(net, "w4a4-ste"))
            require(len(active) == 30, "fixture layers missing")
            mismatched = net.model.language_model.layers[-1].experts
            with patch.object(mismatched, "one", lambda *_: None):
                expect_error(lambda: owner.enter_context(expert_execution(net, "stable-reload")))
                require(all("forward" not in l.experts.__dict__ for l in net.model.language_model.layers),
                        "failed installation leaked an expert hook")
        report["context_rejections"] = ["unregistered_math", "partial_install"]
    else:
        cache, batches = macro_inputs()
        report["macro"] = {}
        for arm in ("A", "B"):
            arms = []
            for mode in MODES:
                measured = run_macro(args.decoder, path, cfg, arm, mode, cache, batches)
                with (args.out / f"{arm}-{mode}.json").open("x", encoding="utf-8") as stream:
                    json.dump(measured, stream, sort_keys=True, allow_nan=False)
                arms.append(measured["fingerprint"])
                require(arms[0] == arms[-1], f"{arm} {mode} differs from stock; inspect per-tensor evidence")
                print(arm, mode, arms[-1], flush=True)
            report["macro"][arm] = dict(zip(MODES, arms, strict=True))
    with (args.out / "result.json").open("x", encoding="utf-8") as stream:
        json.dump(report, stream, indent=2, allow_nan=False)
    print(args.suite, "passed", flush=True)


if __name__ == "__main__":
    main()
