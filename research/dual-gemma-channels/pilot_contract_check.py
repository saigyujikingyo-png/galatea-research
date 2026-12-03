"""Exercise the v0.32 observer contract on CPU with tiny vLLM-shaped method calls and genuine HF pilot rows."""
import argparse
import json
from pathlib import Path
from types import SimpleNamespace as NS

import torch
from torch import nn

from pilot_capture import GLOBAL
from pilot_inputs import IMAGE, require
from pilot_worker import PilotObserver, same


class TestNvFp4Method:
    """Class-name fixture for installation only. All computations in this control use CPU tensors."""


class Project(nn.Module):
    def forward(self,x):
        return torch.cat([x,x,x],-1),None


class Block(nn.Module):
    def __init__(self,depth):
        super().__init__()
        self.self_attn = nn.Module()
        self.self_attn.is_sliding = depth not in GLOBAL
        self.self_attn.is_kv_shared_layer = False
        self.self_attn.q_size = self.self_attn.kv_size = 16
        self.self_attn.qkv_proj = Project()
    def forward(self,positions,h):
        self.self_attn.qkv_proj(h)
        return h,None


class Processor(nn.Module):
    def forward(self,head,x):
        return head(x)


class Interface(nn.Module):
    def __init__(self):
        super().__init__()
        self.language_model = nn.Module()
        self.language_model.model = nn.Module()
        self.language_model.model.layers = nn.ModuleList([Block(d) for d in range(1,31)])
        self.language_model.model.experts = nn.Module()
        self.language_model.model.experts.quant_method = TestNvFp4Method()
        self.language_model.logits_processor = Processor()
        self.age = nn.Parameter(torch.zeros(1))
    def embed_multimodal(self,**kw):
        return [self.features]
    def embed_input_ids(self,input_ids,*,multimodal_embeddings,is_multimodal):
        x = (input_ids[:,None] % 8).to(torch.bfloat16).expand(-1,16).clone()
        if len(multimodal_embeddings):
            x[is_multimodal] = multimodal_embeddings[0]
        return x
    def forward(self,*,input_ids,positions,inputs_embeds):
        x = inputs_embeds
        for block in self.language_model.model.layers:
            x,_ = block(positions,x)
        return x
    def compute_logits(self,x):
        return self.language_model.logits_processor(lambda h:h.float().sum(-1,keepdim=True).expand(-1,4).clone(),x)


def one(record, fault):
    fields = record["actual"]
    ids, pos = fields["embed_ids"],fields["position_ids"]
    n = len(ids)
    req = NS(prompt_token_ids=ids.tolist(),sampling_params=NS(extra_args={"gemma_pilot":"bound"}))
    runner = NS(input_batch=NS(req_ids=["physical-7"],num_computed_tokens_cpu=[0]),
                requests={"physical-7":req},query_start_loc=NS(np=[0,n,n]))
    if fault == "uid":
        req.sampling_params.extra_args["gemma_pilot"] = "other"
    if fault == "computed":
        runner.input_batch.num_computed_tokens_cpu[0] = 1
    if fault == "partial":
        runner.query_start_loc.np[1] -= 1
    model = Interface()
    probe = PilotObserver(runner,model)
    try:
        probe.active = {"nonce":"bound","kind":record["row"]["kind"],"fields":{}}
        images, mask = [],ids == IMAGE
        if mask.any():
            model.features = fields["encoded_image"]
            images = model.embed_multimodal(pixel_values=torch.zeros((1,2,8)),pixel_position_ids=torch.zeros((1,2,2)))
        if fault == "image":
            images = [images[0]+1]
        emb = model.embed_input_ids(ids,multimodal_embeddings=images,is_multimodal=mask)
        if fault == "input":
            emb = emb+1
        hidden = model(input_ids=None,positions=pos,inputs_embeds=emb)
        sampled = hidden[-1:] if fault != "head" else hidden[-1:]+1
        raw = model.compute_logits(sampled)
        got = probe.active["fields"]
        require(same(got["native_logits"],raw) and same(got["position_ids"],pos),"raw row")
        require(got["batch"]["uid"] == "physical-7","physical UID")
        require(set(k for k in got if k.startswith("raw_kv_")) ==
                ({f"raw_kv_{i}" for i in GLOBAL} if record["row"]["kind"]=="right" else set()),"KV coverage")
    finally:
        probe.close()


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("cpu",type=Path)
    args=ap.parse_args()
    data=json.loads((args.cpu/"complete.json").read_bytes())
    cases = {}
    for kind in ("right","question"):
        row=next(r for r in data["rows"] if r["kind"]==kind)
        cases[kind]=torch.load(args.cpu/row["file"],weights_only=True)
        one(cases[kind],None)
    negatives = {"uid":"different physical request","partial":"partial","computed":"partial",
                 "image":"encoded image did not reach","head":"logits did not consume","input":"observed embeddings differ"}
    for case,reason in negatives.items():
        try:
            one(cases["right"],case)
        except ValueError as exc:
            require(reason in str(exc),f"unexpected failure: {exc}")
        else:
            raise ValueError(f"failed to reject {case}")
    print(json.dumps({"cpu_adapter_controls":{"accepted":["right","question"],"rejected":list(negatives)},
                      "actual_vllm_forwards":0}))


if __name__ == "__main__":
    main()
