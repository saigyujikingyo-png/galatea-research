"""Independent offline check of the five saved attention sites and the two actual updates."""
import argparse
import hashlib
import json
from pathlib import Path

import torch


def report(directory):
    result = json.loads((directory / "result.json").read_text(encoding="utf8"))
    raw = directory / "actual.pt"
    if hashlib.sha256(raw.read_bytes()).hexdigest() != result["actual_sha256"]:
        raise ValueError("Tensor file does not match its receipt")
    data = torch.load(raw, map_location="cpu", weights_only=True)
    errors = {}
    for i, row in data["merge_trace"].items():
        q = row["query"].double()
        self_k, self_v = row["self_k"].double(), row["self_v"].double()
        mk, mv = row["memory_k"].double(), row["memory_v"].double()
        n = q.size(-2)
        groups = q.size(1) // mk.size(1)
        ks = torch.cat((self_k, mk.repeat_interleave(groups, dim=1)), dim=-2)
        vs = torch.cat((self_v, mv.repeat_interleave(groups, dim=1)), dim=-2)
        allowed = torch.ones(n, n, dtype=torch.bool).tril().expand(q.size(0), 1, -1, -1)
        allowed = torch.cat((allowed, row["allowed"]), dim=-1)
        logits = torch.einsum("bhtd,bhsd->bhts", q, ks).masked_fill(~allowed, -torch.inf)
        joint = torch.einsum("bhts,bhsd->bhtd", logits.softmax(-1), vs)
        plain = torch.einsum("bhts,bhsd->bhtd", logits[..., :n].softmax(-1), self_v)
        err = float((joint - plain - row["head_delta"].double()).abs().max())
        if err > 3e-5:
            raise ValueError(f"FP64 head reconstruction failed at layer {i+1}: {err}")
        errors[i+1] = err
    if sorted(errors) != [6, 12, 18, 24, 30]:
        raise ValueError("Wrong global layers")
    for name in ("A", "B"):
        for step in data[name+"_steps"]:
            if not any(not torch.equal(t, step["after"][k]) for k, t in step["before"].items()):
                raise ValueError(f"No actual {name} update")
        if not torch.equal(data[name+"_final"].flip(0), data[name+"_swapped"]):
            torch.testing.assert_close(data[name+"_final"].flip(0), data[name+"_swapped"], atol=1e-6, rtol=1e-6)
    if not torch.equal(data["stock"].view(torch.uint8), data["B_zero_gate"].view(torch.uint8)):
        raise ValueError("Zero gate no longer matches the ordinary receiver")
    return {"fp64_head_max_abs_by_site": errors, "A_updates": len(data["A_steps"]),
            "B_updates": len(data["B_steps"]), "source_sha256": result["actual_sha256"]}


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("directory", type=Path)
    print(json.dumps(report(parser.parse_args().directory)))
