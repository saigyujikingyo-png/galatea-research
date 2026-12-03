"""Fixed two-donor language math ablation using prior physical receiver and W4A4 rows."""
import argparse
import json
import os
from contextlib import ExitStack, contextmanager
from pathlib import Path
from unittest.mock import patch

import torch

from language_math import language_correction
from language_math_ops import CudaArithmetic
from layer_probe import Trace, row_differences
from layer_probe_run import KEY, PAIR, OLD_HF_SHA, SOURCES, load_case, load_manifest
from native_alignment import score_logits
from native_counterfactual import capture
from native_expert_math import correction
from native_pair_cache import NativePair, common, save_json
from packed_pilot import memory, runtime
from pilot_capture import cpu_prepare
from pilot_inputs import file_sha, prepared, require
from pilot_worker import tensor_sha


SOURCE_SHA = "7204045ea3b48e971c7982735452fd1047048fd59d033bed5ca3a24e7b1d74fe"
LAYER_SHA = "82f8b79af18c42596ea5b71ae39bed0276fa4e1c462ac820f79ac83051f7ec0a"
HF_LAYER_SHA = "dcc123c0205851680965e88da3a08662a368eccf1cb42d8587bc5b53bb3d0446"
OTHER = "6d0d314ae56e58973e071765"
PRIOR = {KEY: OLD_HF_SHA, OTHER: "a9f4c779b736b58abfcc133e2aafd89251d14842f629d95dfb1ea82d33fa639e"}
MODES = ("rope", "router", "combined")


def prior_rows(folder, pair):
    rows = {}
    for event, signature in PRIOR.items():
        path = folder / f"w4a4-ste-1-donor-{event}.pt"
        require(file_sha(path) == signature, "different original W4A4 row")
        a = torch.load(path, map_location="cpu", weights_only=True)
        raw = pair.rows["donor", event]["actual"]
        require(a["inputs"] == pair.origins["donor", event] and a["mode"] == "w4a4-ste" and a["returned_vision"]
                and a["actual"]["embeddings_sha256"] == raw["embeddings_sha256"]
                and torch.equal(a["actual"]["embed_ids"], raw["embed_ids"])
                and torch.equal(a["actual"]["encoded_image"], raw["encoded_image"]), "incompatible W4A4 parent")
        rows[event] = a["actual"]["native_logits"]
    return rows


@contextmanager
def observe_layers(net, enabled, ids, mode):
    if not enabled:
        yield None, None
        return
    from transformers.models.gemma4 import modeling_gemma4 as hf
    trace = Trace(ids, 6)
    by_attn = {}
    old = hf.eager_attention_forward
    def attention(layer, q, k, v, *args, **kwargs):
        if layer in by_attn:
            depth = by_attn[layer]
            for site, data in (("attn_q", q), ("attn_k", k)):
                trace.put(depth, site, data[0].transpose(0, 1))
        return old(layer, q, k, v, *args, **kwargs)
    def project(depth, x, out):
        if depth in (1, 6):
            trace.put(depth, "router_project_in", x)
            trace.put(depth, "router_logits", out)
    with ExitStack() as stack:
        stack.enter_context(patch.object(hf, "eager_attention_forward", attention))
        for d in (1, 6):
            layer = net.model.language_model.layers[d-1]
            by_attn[layer.self_attn] = d
            for site in ("q", "k"):
                def save_norm(_, args, out, depth=d, name="norm_"+site):
                    trace.put(depth, name, out[0])
                stack.callback(getattr(layer.self_attn, site+"_norm").register_forward_hook(save_norm).remove)
            def experts(_, args, depth=d):
                trace.put(depth, "route_ids", args[1])
                trace.put(depth, "route_weights", args[2])
            stack.callback(layer.experts.register_forward_pre_hook(experts).remove)
            if mode == "rope":
                def original_gate(_, args, out, depth=d):
                    project(depth, args[0], out)
                stack.callback(layer.router.proj.register_forward_hook(original_gate).remove)
        yield trace, project


def compare_sites(trace, layers):
    report = {}
    require(trace.ids == layers["ids"] and trace.positions == layers["positions"], "wrong physical token positions")
    for d in (1, 6):
        ns = layers["layers"][d]["sites"]
        hs = trace.layers[d]["sites"]
        require(set(hs) == {"norm_q", "norm_k", "attn_q", "attn_k", "router_project_in", "router_logits",
                            "route_ids", "route_weights"}, f"missing corrected site at L{d}")
        details = {}
        for key, val in hs.items():
            diffs = row_differences(ns[key], val, len(trace.ids))
            details[key] = {"different_rows": len(diffs), "first_position": diffs[0] if diffs else None,
                            "native_dtype": ns[key]["dtype"], "candidate_dtype": val["dtype"]}
        from layer_probe import route_differences
        details["routes"] = route_differences(ns, hs)
        report[d] = details
    return report


@torch.no_grad()
def check_components(net, arithmetic, native):
    """Exercise the candidate kernels directly on the existing seven real L1 input rows."""
    from language_math import NativeRotation, native_scale_rows
    from language_math_physical import summarize
    inner = net.model.language_model
    router = inner.layers[0].router
    dev = router.proj.weight.device
    sites = native["trace"]["layers"][1]["sites"]
    pos = torch.tensor(native["trace"]["positions"], device=dev)
    tokens = len(native["trace"]["ids"])
    table = arithmetic.rotations(inner)["sliding_attention"]
    table.prepare(pos)
    result = {"positions":pos.tolist(), "projection_token_count":tokens,
              "projection_other_rows":"repeat first recorded input to preserve original dispatch shape"}
    for key, heads in (("q",16),("k",8)):
        x = sites["norm_"+key]["sample"].to(dev).reshape(1,-1,heads,256)
        y = NativeRotation.apply(x, pos[None], table).cpu().reshape(len(pos), -1)
        result["rope_"+key] = summarize(y, sites["attn_"+key]["sample"])
    norm = sites["router_norm"]["sample"].to(dev)
    project_in = sites["router_project_in"]["sample"].to(dev)
    result["scale_order"] = summarize(native_scale_rows(norm, router.scale).cpu(), project_in.cpu())
    matrix = project_in[0].expand(tokens,-1).contiguous()
    matrix[pos] = project_in
    observed = arithmetic.projection(router)(matrix, router.proj.weight).index_select(0,pos)
    result["projection"] = summarize(observed.cpu(),sites["router_logits"]["sample"])
    weights, ids = arithmetic.route(sites["router_logits"]["sample"].to(dev).float(),8,router.per_expert_scale)
    result["ids"] = summarize(ids.cpu().long(),sites["route_ids"]["sample"].long())
    result["weights"] = summarize(weights.cpu(),sites["route_weights"]["sample"].float())
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    common(parser)
    for name in ("model", "decoder", "previous-w4a4", "native-layers", "reference-layers"):
        parser.add_argument("--"+name, type=Path, required=True)
    parser.add_argument("--run", required=True)
    parser.add_argument("--reserve-mib", type=int, default=12288)
    parser.add_argument("--expert-cache-mib", type=int, default=512)
    args = parser.parse_args()
    args.cpu_fixture = False
    require(args.pair == PAIR and args.source_sha256 == SOURCE_SHA and args.receiver_sha256 == SOURCES[0],
            "unregistered physical panel")
    args.out.mkdir(parents=True, exist_ok=False)
    report = {"status": "STARTED", "run": args.run, "pair": PAIR, "reference_forwards": 0, "native_requests": 0,
              "optimizer_updates": 0, "baseline_source": PRIOR, "native_layer_manifest": LAYER_SHA,
              "reference_layer_manifest": HF_LAYER_SHA, "rows": []}
    try:
        pair = NativePair(args)
        require(set(pair.events) == set(PRIOR) and args.run != pair.run, "unregistered donors or run")
        priors = prior_rows(args.previous_w4a4, pair)
        native = load_case(args.native_layers, load_manifest(args.native_layers, LAYER_SHA, "native"), 0)
        old_hf = load_case(args.reference_layers, load_manifest(args.reference_layers, HF_LAYER_SHA, "reference"), 0)
        require(tensor_sha(priors[KEY]) == tensor_sha(old_hf["logits"]) and
                native["identity"] == old_hf["identity"] and old_hf["native_uid"] == native["physical_uid"],
                "incompatible layer baseline")
        native_old = pair.rows["donor", KEY]["actual"]["native_logits"]
        require(tensor_sha(native_old) == native["old_logits_sha256"], "different original native vocabulary")
        report["native_repeat"] = score_logits(native_old, native["logits"], True)
        torch.set_num_threads(1)
        with runtime(args, report) as (net, proc, device), torch.no_grad(), correction(net, "w4a4-ste"):
            prompts = {p.key: p for p in prepared(proc.tokenizer, args.train, args.pilot)
                       if p.kind == "donor" and p.pair == PAIR}
            require(set(prompts) == set(PRIOR), "different registered prompts")
            arithmetic = CudaArithmetic()
            report["same_input_components"] = check_components(net, arithmetic, native)
            for mode in MODES:
                for event in PRIOR:
                    report["active"] = [mode, event]
                    raw = pair.rows["donor", event]
                    p = prompts[event]
                    batch = cpu_prepare(proc, p)
                    with observe_layers(net, event == KEY, batch.input_ids[0].tolist(), mode) as (trace, note):
                        with language_correction(net, mode, arithmetic, note):
                            measured = capture(net, device, raw, p, batch, pair.origins["donor", event],
                                               mode, True, args.out)
                    require(measured["embeddings_byte_equal"], "actual language inputs differ")
                    revised = torch.load(args.out/measured["result_file"], map_location="cpu", weights_only=True)
                    now = revised["actual"]["native_logits"]
                    row = {"mode": mode, "event": event, "physical_uid": measured["uid"], "target": p.target,
                           "seconds": measured["seconds"], "cuda_after": memory(device),
                           "raw": measured["result_file"], "raw_sha256": measured["result_sha256"],
                           "embeddings_sha256": measured["first_text_input_sha256"],
                           "native_attention_image_source": measured["origin"],
                           "old_native_vs_current": measured["logits"],
                           "old_native_vs_baseline": score_logits(raw["actual"]["native_logits"], priors[event], True),
                           "baseline_vs_current": score_logits(priors[event], now, True)}
                    if trace is not None:
                        row["layer_native_vs_current"] = score_logits(native["logits"], now, True)
                        row["matched_sites"] = compare_sites(trace, native["trace"])
                        row["matched_sites_vs_old_hf"] = compare_sites(trace, old_hf["trace"])
                    report["reference_forwards"] += 1
                    report["rows"].append(row)
            report["operator_sources"] = arithmetic.identities()
        del report["active"]
        require(report["reference_forwards"] == 6, "incomplete two-factor matrix")
    except BaseException as exc:
        save_json(args.out/"failed.json", dict(report, status="INCOMPLETE", error=repr(exc)))
        raise
    save_json(args.out/"complete.json", dict(report, status="MEASURED"))


if __name__ == "__main__":
    os.environ.update(HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1")
    main()
