"""Replay the two local operators on the original full-width L1 sample, on CPU."""
import argparse
import json
from pathlib import Path

import torch
from safetensors import safe_open

from language_math import native_scale_rows, rotate_with_table, torch_route
from layer_probe_run import load_case, load_manifest
from native_pair_cache import save_json
from pilot_inputs import SHARDS, file_sha, require
from pilot_worker import tensor_sha


NATIVE_MANIFEST = "82f8b79af18c42596ea5b71ae39bed0276fa4e1c462ac820f79ac83051f7ec0a"
REFERENCE_MANIFEST = "dcc123c0205851680965e88da3a08662a368eccf1cb42d8587bc5b53bb3d0446"
PREFIX = "model.language_model.layers.0.router."
FIELDS = ("scale", "proj.weight", "per_expert_scale")


def load_weights(args):
    if args.weight_rows is not None:
        require(args.weight_rows_sha256 and file_sha(args.weight_rows) == args.weight_rows_sha256,
                "different source of physical router weights")
        if args.weight_rows.suffix == ".safetensors":
            with safe_open(args.weight_rows, framework="pt", device="cpu") as f:
                require(set(f.keys()) == {PREFIX+k for k in FIELDS}, "wrong physical weight fields")
                return {k:f.get_tensor(PREFIX+k) for k in FIELDS}
        data = torch.load(args.weight_rows, map_location="cpu", weights_only=True)
        return {k:data[PREFIX+k] for k in FIELDS}
    idx = json.loads((args.model/"model.safetensors.index.json").read_bytes())["weight_map"]
    out = {}
    for name in {idx[PREFIX+k] for k in FIELDS}:
        path = args.model/name
        require(file_sha(path) == SHARDS[name], "wrong frozen shard")
        with safe_open(path, framework="pt", device="cpu") as f:
            for k in FIELDS:
                if idx[PREFIX+k] == name:
                    out[k] = f.get_tensor(PREFIX+k)
    return out


def local_table(rows):
    # The measured samples are L1 sliding, all D=256 features rotate, base=10000.
    inv = 1.0 / (10000.0 ** (torch.arange(0, 256, 2, dtype=torch.float32)/256))
    freqs = rows.float()[:, None] * inv[None, :]
    return torch.cat((freqs.cos(), freqs.sin()), -1)


def summarize(x, target):
    require(x.shape == target.shape and x.ndim >= 2, "incompatible sample geometries")
    d = (x.float() - target.float()).abs().flatten(1)
    raw_mismatches = None
    if x.dtype == target.dtype:
        a = x.contiguous().view(torch.uint8).reshape(*d.shape, x.element_size())
        b = target.contiguous().view(torch.uint8).reshape_as(a)
        raw_mismatches = int((a != b).any(-1).sum())
    return {"total_rows": len(x), "width":d.shape[1], "matched_rows": int((d==0).all(1).sum()),
            "raw_word_mismatches":raw_mismatches, "candidate_sha256":tensor_sha(x), "target_sha256":tensor_sha(target),
            "different_elements": int((d!=0).sum()), "max_abs": d.max().item(),
            "max_abs_by_row": d.amax(1).tolist(), "operand_dtype":str(x.dtype), "target_dtype":str(target.dtype)}


def rope_numeric(sites, rows, coeff):
    result={}
    for k, heads in (("q",16),("k",8)):
        x = sites["norm_"+k]["sample"].reshape(len(rows),heads,256)
        y = sites["attn_"+k]["full"][rows].reshape_as(x)
        c,s = coeff.bfloat16().unsqueeze(1).chunk(2,-1)
        a,b = x.chunk(2,-1)
        baseline = torch.cat((a*c-b*s,b*c+a*s),-1)
        result[k] = {"recorded_input": tensor_sha(x), "recorded_output":tensor_sha(y),
                     "HF_BF16_products": summarize(baseline,y),
                     "FP32_accum_BF16_table":summarize(rotate_with_table(x,coeff.bfloat16()),y),
                     "FP32_accum_FP32_table":summarize(rotate_with_table(x,coeff.float()),y)}
    return result


def route_numeric(sites, rows, weights):
    norm, proj, logits = (sites[x]["sample"] for x in ("router_norm","router_project_in","router_logits"))
    scale,w,s = (weights[k] for k in FIELDS)
    old = (norm * scale) * (norm.shape[-1]**-.5)
    revised = native_scale_rows(norm,scale)
    a,b = (proj.float() @ w.float().T), torch.nn.functional.linear(proj,w)
    scale_top, ids = torch_route(logits.float(), 8, s)
    iw = sites["route_weights"]["full"][rows]
    ii = sites["route_ids"]["full"][rows]
    ag, si = ids.sort(1)
    physical, pi = ii.sort(1)
    same_set = (ag == physical).all(1)
    expected = logits.float()
    return {"captured_norm_sha256":tensor_sha(norm), "captured_projection_input_sha256":tensor_sha(proj),
            "captured_logits_sha256":tensor_sha(logits),
            "old_scale_order_on_own_norm": summarize(old,proj),
            "revised_scale_order_on_own_norm": summarize(revised,proj),
            "BF16_projection_on_own_input":summarize(b,expected),
            "FP32_projection_on_own_input":summarize(a,expected),
            "fixed_logits_routed_ids_equal":(ids==ii).all(1).tolist(), "same_set":same_set.tolist(),
            "fixed_logits_weights_by_expert":summarize(scale_top.gather(1,si)[same_set], iw.gather(1,pi)[same_set])
            if same_set.any() else None}


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for name in ("native-layers","reference-layers","out"):
        p.add_argument("--"+name, type=Path, required=True)
    group=p.add_mutually_exclusive_group(required=True)
    group.add_argument("--rope-only", action="store_true")
    group.add_argument("--model", type=Path)
    p.add_argument("--manifest-root", type=Path, help="previous manifests, when only the PT payloads were transferred")
    group.add_argument("--weight-rows", type=Path)
    p.add_argument("--weight-rows-sha256")
    args=p.parse_args()
    torch.set_num_threads(1)
    pair=[]
    for path,digest,backend in ((args.native_layers,NATIVE_MANIFEST,"native"),(args.reference_layers,REFERENCE_MANIFEST,"reference")):
        mpath = (args.manifest_root / (backend+"-layer6")) if args.manifest_root else path
        pair.append(load_case(path,load_manifest(mpath,digest,backend),0))
    n,h=pair
    require(n["identity"]==h["identity"] and h["native_uid"]==n["physical_uid"]
            and n["trace"]["positions"]==h["trace"]["positions"] and n["trace"]["ids"]==h["trace"]["ids"],
            "mismatched physical history")
    rows=torch.tensor(n["trace"]["positions"])
    require(rows.tolist()==[0,4,5,133,260,261,348], "different sample of image and text positions")
    w={} if args.rope_only else load_weights(args)
    if w:
        require(w["scale"].shape==(2816,) and w["proj.weight"].shape==(128,2816)
                and w["per_expert_scale"].shape==(128,), "different router weight geometry")
    coeff=local_table(rows)
    result={"positions":rows.tolist(),"native_manifest":NATIVE_MANIFEST,"reference_manifest":REFERENCE_MANIFEST,
            "native_uid":n["physical_uid"],"hf_uid":h["physical_uid"],"coefficients":"CPU reconstructed",
            "weights":{k:{"dtype":str(v.dtype),"sha256":tensor_sha(v)} for k,v in w.items()}}
    for key,t in zip(("native","hf"),pair):
        sites=t["trace"]["layers"][1]["sites"]
        result[key]={"rope":rope_numeric(sites,rows,coeff),"route":route_numeric(sites,rows,w) if w else None}
    save_json(args.out,result)


if __name__=="__main__":
    main()
