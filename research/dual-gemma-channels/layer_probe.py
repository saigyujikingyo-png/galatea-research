"""Token-aligned Gemma layer readout, with full first-block inputs for attention re-evaluation."""
import hashlib

import torch

from pilot_inputs import IMAGE, require


# Actual comparison order follows dependencies. The three FF branches share one residual.
STEPS = (
    ("input",), ("rms",), ("raw_q", "raw_k", "raw_v"),
    ("norm_q", "norm_k", "norm_v"), ("attn_q", "attn_k", "attn_v"),
    ("context",), ("attn_projected",), ("post_attn_norm",), ("ff_residual",),
    ("dense_input", "router_norm", "expert_input"), ("dense_output", "router_project_in"),
    ("dense_norm", "router_logits"), ("route_ids", "route_weights"),
    ("expert_output",), ("expert_norm",), ("ff_sum",), ("ff_norm",), ("output",),
)
OPTIONAL = {"route_ids", "route_weights"}
SITES = {name for group in STEPS for name in group}
FULL_FIRST = {"input", "rms", "attn_q", "attn_k", "attn_v", "context"}


def sample_positions(ids):
    image = [i for i, token in enumerate(ids) if token == IMAGE]
    indices = {0, len(ids)-1}
    if image:
        indices.update((image[0]-1, image[0], image[len(image)//2], image[-1], image[-1]+1))
    return sorted(i for i in indices if 0 <= i < len(ids))


class Trace:
    def __init__(self, ids, depth):
        self.ids = list(ids)
        self.positions = sample_positions(self.ids)
        self.layers = {d: {"sites": {}, "attention": {}, "experts": {}} for d in range(1, depth+1)}

    def put(self, depth, name, x):
        n = len(self.ids)
        fields = self.layers[depth]["sites"]
        require(name not in fields and x.ndim >= 2 and x.shape[0] == n, f"duplicate or wrong token axis {depth}/{name}")
        # The caller has already removed HF's B=1, or moved the attention sequence axis.
        rows = x.detach().reshape(n, -1).to("cpu").contiguous()
        require(rows.shape[1] > 0 and torch.isfinite(rows).all().item(), f"invalid values in {name}")
        canonical = rows.to(torch.float32 if rows.is_floating_point() else torch.int64)
        raw = memoryview(canonical.numpy()).cast("B")
        stride = len(raw) // n
        digests = b"".join(hashlib.sha256(raw[i:i+stride]).digest() for i in range(0, len(raw), stride))
        value = {"cols": rows.shape[1], "dtype": str(rows.dtype), "rows": digests,
                 "sample": rows[self.positions].clone() if depth == 1 else rows[self.positions, :8].clone()}
        if depth == 1 and name in FULL_FIRST:
            value["full"] = rows.clone()
        if name in OPTIONAL:
            value["full"] = rows.clone()
        fields[name] = value

    def finish(self):
        for depth, layer in self.layers.items():
            require(SITES - OPTIONAL <= layer["sites"].keys(), f"unobserved layer {depth}: {SITES - OPTIONAL - layer['sites'].keys()}")
            require(bool(layer["attention"]), f"missing actual attention call at layer {depth}")
            require(("route_ids" in layer["sites"]) == ("route_weights" in layer["sites"]), "partial route observation")
        return {"ids": self.ids, "positions": self.positions, "layers": self.layers}


def row_differences(a, b, n):
    require(a["cols"] == b["cols"] and len(a["rows"]) == len(b["rows"]) == n*32, "incompatible trace shapes")
    return [i for i in range(n) if a["rows"][i*32:i*32+32] != b["rows"][i*32:i*32+32]]


def route_differences(a, b):
    ia, ib = (x["route_ids"]["full"].long() for x in (a,b))
    wa, wb = (x["route_weights"]["full"].float() for x in (a,b))
    require(ia.shape == ib.shape == wa.shape == wb.shape, "different route dimensions")
    sa, pa = ia.sort(-1)
    sb, pb = ib.sort(-1)
    require(torch.all(sa[:,1:] > sa[:,:-1]) and torch.all(sb[:,1:] > sb[:,:-1]), "duplicate routed ID")
    common = (sa == sb).all(-1)
    delta = (wa.gather(1,pa) - wb.gather(1,pb)).abs()[common]
    return {"ordered_id_rows_differ": int((ia != ib).any(-1).sum()), "expert_set_rows_differ": int((~common).sum()),
            "same_set_rows": int(common.sum()), "max_abs_weight_by_expert_on_same_sets": delta.max().item() if delta.numel() else None}


def read_layers(x, y):
    ids = x["ids"]
    require(ids and ids == y["ids"] and x["positions"] == y["positions"] == sample_positions(ids), "mismatched tokens/selection")
    require(x["layers"].keys() == y["layers"].keys() and sorted(x["layers"]) == list(range(1,len(x["layers"])+1)), "missing layer")
    first, report = None, {}
    for depth in sorted(x["layers"]):
        la, lb = x["layers"][depth], y["layers"][depth]
        a, b = la["sites"], lb["sites"]
        require(SITES-OPTIONAL <= a.keys() and SITES-OPTIONAL <= b.keys(), "missing mandatory stage")
        items = {}
        for group in STEPS:
            changed = []
            for name in group:
                if name not in a or name not in b:
                    items[name] = {"status":"NOT_OBSERVED"}
                    continue
                changed_at = row_differences(a[name], b[name], len(ids))
                items[name] = {"count": len(changed_at), "first": changed_at[0] if changed_at else None,
                               "image_rows": sum(ids[i] == IMAGE for i in changed_at),
                               "first_image":next((i for i in changed_at if ids[i]==IMAGE),None),
                               "first_text":next((i for i in changed_at if ids[i]!=IMAGE),None),
                               "dtypes": [a[name]["dtype"], b[name]["dtype"]]}
                if changed_at:
                    sa,sb=(z[name]["sample"].float() for z in (a,b))
                    items[name]["sample_max_abs"]=(sa-sb).abs().amax(dim=-1).tolist()
                if changed_at:
                    changed.append(name)
            if first is None and changed:
                first = {"layer": depth, "sites": changed, "first_token_by_site": {s: items[s]["first"] for s in changed}}
        report[depth] = {"sites": items, "native_attention": la["attention"]["settings"],
                         "hf_attention": lb["attention"]["settings"],
                         "native_experts":{k:v for k,v in la["experts"].items() if not isinstance(v,torch.Tensor)},
                         "hf_experts":{k:v for k,v in lb["experts"].items() if not isinstance(v,torch.Tensor)},
                         "routes": route_differences(a,b) if OPTIONAL <= a.keys() & b.keys() else None}
    return {"earliest_observed_numeric_difference": first, "layers": report}


def attention_replay(trace, hf_mask, source):
    """Counterfactual, same measured Q/K/V and head layout, CPU FP32. Only L1, no cached prefix."""
    layer = trace["layers"][1]
    settings, sites = layer["attention"]["settings"], layer["sites"]
    n, dim = len(trace["ids"]), settings["head_dim"]
    q,k,v = (sites[name]["full"].float().reshape(n,-1,dim).transpose(0,1) for name in ("attn_q","attn_k","attn_v"))
    heads, kv = q.shape[0], k.shape[0]
    require(k.shape == v.shape and heads % kv == 0 and q.shape == (heads,n,dim), "incompatible attention layout")
    k, v = (x.repeat_interleave(heads//kv,dim=0) for x in (k,v))
    scores = (q @ k.transpose(-1,-2))*settings["scale"]
    cap = settings["logit_softcap"]
    if cap:
        scores = cap * torch.tanh(scores/cap)
    reference = sites["context"]["full"].float()
    require(reference.shape == (n,heads*dim), "bad recorded context")
    pos = torch.arange(n)
    causal = pos[:,None] >= pos[None,:]
    local = settings["sliding_window_tokens"]
    require(isinstance(local,int) and local>0, "first block expected sliding attention")
    dist = (pos[:,None]-pos[None,:]).abs() < local
    image = torch.tensor(trace["ids"]) == IMAGE
    # The frozen panel has at most one contiguous visual region.
    img = image.nonzero().flatten()
    require(len(img) == 0 or img[-1]-img[0]+1 == len(img), "multiple image blocks")
    masks = {"causal": causal & dist, "same_image_plus_causal": (causal | (image[:,None]&image[None,:])) & dist}
    require(hf_mask.shape == (n,n) and hf_mask.is_floating_point(), "need the actual additive eager bias")
    results = {}
    for name in ("actual_hf_bias", *masks):
        biased = scores + hf_mask.float() if name == "actual_hf_bias" else scores.masked_fill(~masks[name],float("-inf"))
        out = (biased.softmax(dim=-1) @ v).transpose(0,1).reshape_as(reference)
        diff = (out-reference).abs()
        results[name] = {"max_abs":diff.max().item(), "relative_l2":float((out-reference).norm()/reference.norm().clamp_min(1e-30)),
                         "image_max_abs":diff[image].max().item() if image.any() else None,
                         "text_max_abs":diff[~image].max().item() if (~image).any() else None}
    return {"qkv_and_context": source, "math":"FP32 CPU, no cache", "cases":results,
            "hf_support_equals_registered_support":bool(torch.equal(hf_mask == 0,masks["same_image_plus_causal"]))}
