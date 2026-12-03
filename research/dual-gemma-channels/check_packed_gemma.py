"""Exercise packed safetensor loading and multi-token expert rematerialization against official HF."""
import argparse
import json
from pathlib import Path

import torch
from safetensors.torch import save_file
from transformers import Gemma4Config, Gemma4ForConditionalGeneration, Gemma4TextConfig, Gemma4VisionConfig
from transformers.models.gemma4 import modeling_gemma4 as hf

from packed_gemma import materialize, open_shards
from pilot_inputs import require


def tiny_config():
    text = Gemma4TextConfig(vocab_size=128,hidden_size=16,intermediate_size=32,num_hidden_layers=30,
            num_attention_heads=2,num_key_value_heads=1,head_dim=8,global_head_dim=8,
            num_global_key_value_heads=1,attention_k_eq_v=True,hidden_size_per_layer_input=0,
            enable_moe_block=True,num_experts=3,top_k_experts=2,moe_intermediate_size=16,
            sliding_window=16,max_position_embeddings=128,use_cache=False,
            use_bidirectional_attention="vision",final_logit_softcapping=30.0)
    vision = Gemma4VisionConfig(hidden_size=16,intermediate_size=32,num_hidden_layers=1,
                    num_attention_heads=2,num_key_value_heads=2,head_dim=8,patch_size=16,pooling_kernel_size=3)
    cfg = Gemma4Config(text_config=text,vision_config=vision,audio_config=None,image_token_id=127,video_token_id=126,audio_token_id=125)
    cfg._attn_implementation = "eager"
    cfg._experts_implementation = "eager"
    return cfg


def synthetic_weight(rows,cols):
    # Independent fixture starts with signed E2M1 codes and known BF16 expansion.
    level = torch.tensor([0,.5,1.,1.5,2.,3.,4.,6.])
    codes = torch.randint(16,(rows,cols),dtype=torch.uint8)
    packed = codes[:,0::2] | (codes[:,1::2] << 4)
    scales = (torch.randint(1,5,(rows,cols//16)).float()/4).to(torch.float8_e4m3fn)
    tscale = torch.tensor(.0625)
    magnitude = level[(codes & 7).long()]
    value = torch.where((codes>=8) & (magnitude>0),-magnitude,magnitude) * tscale * scales.float().repeat_interleave(16,1)
    return value.bfloat16(), {"weight":packed,"weight_scale":scales,"weight_scale_2":tscale,
                              "input_scale":torch.tensor(.03125)}


def make_golden(root):
    cfg = tiny_config()
    net = Gemma4ForConditionalGeneration(cfg).to(torch.bfloat16).eval().requires_grad_(False)
    inner = net.model.language_model
    inner.rotary_emb = hf.Gemma4TextRotaryEmbedding(cfg.text_config)
    net.model.vision_tower.encoder.rotary_emb = hf.Gemma4VisionRotaryEmbedding(cfg.vision_config)
    fields = {k:v.clone() for k,v in net.state_dict().items() if ".experts." not in k and k!="lm_head.weight"}
    for i,layer in enumerate(inner.layers):
        for e in range(3):
            dense = {}
            for proj in ("gate_proj","up_proj","down_proj"):
                mat, group = synthetic_weight(16,16)
                dense[proj] = mat
                prefix = f"model.language_model.layers.{i}.experts.{e}.{proj}."
                fields.update({prefix+k:v for k,v in group.items()})
            layer.experts.gate_up_proj[e].copy_(torch.cat((dense["gate_proj"],dense["up_proj"])))
            layer.experts.down_proj[e].copy_(dense["down_proj"])
    file = "fixture.safetensors"
    save_file(fields,root/file)
    (root/"model.safetensors.index.json").write_text(json.dumps({"weight_map":dict.fromkeys(fields,file)}))
    return cfg, net


def core(net,embeds):
    return net(inputs_embeds=embeds,mm_token_type_ids=torch.zeros_like(embeds[...,0],dtype=torch.long),
               attention_mask=torch.ones_like(embeds[...,0],dtype=torch.long),logits_to_keep=1,use_cache=False).logits


def run(out, decoder):
    torch.manual_seed(3211)
    torch.set_num_threads(1)
    out.mkdir(parents=True,exist_ok=False)
    cfg,golden = make_golden(out)
    reader = open_shards(decoder,out,"cpu",0)
    try:
        tested, facts = materialize(cfg,reader,"cpu")
        probe = torch.randn(1,9,16,dtype=torch.bfloat16)
        x = probe.clone().requires_grad_()
        y = probe.clone().requires_grad_()
        original = core(golden,x)
        forward_start = reader.decode_count
        packed = core(tested,y)
        after_forward = reader.decode_count
        cot = torch.randn(original.shape)
        dx, = torch.autograd.grad((original.float()*cot).sum(),x)
        dy, = torch.autograd.grad((packed.float()*cot).sum(),y)
        after_backward = reader.decode_count
        report = {**facts,"complete_vocab":int(original.numel()),"prompt_positions":probe.shape[1],
                  "logit_max_abs":float((original.detach().float()-packed.detach().float()).abs().max()),
                  "dx_nonzero":int(dy.count_nonzero()),"dx_relative_l2":float((dx.float()-dy.float()).norm()/dx.float().norm()),
                  "forward_decodes":after_forward-forward_start,"backward_decodes":after_backward-after_forward}
        # Independently check route-weight and input gradients on one physical mixed-router batch.
        original_expert = golden.model.language_model.layers[5].experts
        ref_expert = tested.model.language_model.layers[5].experts
        routes = torch.tensor([[0,1],[1,2],[2,0],[1,0]])
        feat = torch.randn(4,16,dtype=torch.bfloat16)
        weights = torch.randn(4,2)
        upstream = torch.randn(4,16)
        g = []
        for model in (original_expert,ref_expert):
            h = feat.clone().requires_grad_()
            w = weights.clone().requires_grad_()
            result = model(h,routes,w)
            gh,gw = torch.autograd.grad((result.float()*upstream).sum(),(h,w))
            g.append((result.detach(),gh,gw))
        for i,k in enumerate(("expert_output","expert_input_grad","route_weight_grad")):
            report[k+"_max_abs"] = float((g[0][i].float()-g[1][i].float()).abs().max())
        torch.save({"golden_logits":original.detach(),"packed_logits":packed.detach(),"golden_dx":dx,"packed_dx":dy,
                    "routes":routes,"golden_expert":g[0],"packed_expert":g[1]},out/"values.pt")
        (out/"result.json").write_text(json.dumps(report,indent=2))
        print(json.dumps(report))
        require(report["logit_max_abs"]==0 and report["dx_nonzero"]>0 and report["dx_relative_l2"] < .06
                and report["backward_decodes"]>0 and report["expert_output_max_abs"]==0
                and report["route_weight_grad_max_abs"]==0, "packed/dense control failed")
    finally:
        reader.close()


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--decoder",type=Path,required=True)
    ap.add_argument("--out",type=Path,required=True)
    args = ap.parse_args()
    run(args.out,args.decoder)
