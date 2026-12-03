"""Run the native HF Gemma 4 architecture with small random BF16 weights, using the actual pilot processor."""
import argparse
from contextlib import ExitStack
from pathlib import Path

import torch
from transformers import (AutoProcessor, Gemma4Config, Gemma4ForConditionalGeneration,
                          Gemma4TextConfig, Gemma4VisionConfig)

from pilot_capture import GLOBAL, cpu_prepare, save_row, select, write_json
from pilot_inputs import IMAGE, PILOT, REV, TRAIN, inputs_identity, prepared, require
from pilot_worker import cpu, same, tensor_sha


def small_model():
    text = Gemma4TextConfig(vocab_size=262144,hidden_size=16,intermediate_size=32,num_hidden_layers=30,
            num_attention_heads=2,num_key_value_heads=1,head_dim=8,global_head_dim=8,
            num_global_key_value_heads=1,attention_k_eq_v=True,hidden_size_per_layer_input=0,
            enable_moe_block=False,sliding_window=16,max_position_embeddings=1024,use_cache=False,
            use_bidirectional_attention="vision",final_logit_softcapping=30.0)
    vision = Gemma4VisionConfig(hidden_size=16,intermediate_size=32,num_hidden_layers=1,num_attention_heads=2,
            num_key_value_heads=2,head_dim=8,patch_size=16,pooling_kernel_size=3,position_embedding_size=1024)
    cfg = Gemma4Config(text_config=text,vision_config=vision,audio_config=None,image_token_id=IMAGE)
    cfg._attn_implementation = "eager"
    return Gemma4ForConditionalGeneration(cfg).eval().to(dtype=torch.bfloat16).requires_grad_(False)


def run_step(model,batch,kind,uid, *, record_layers=False):
    inner = model.model.language_model
    fields = {}
    def hook_input(_m,_a,kw):
        fields["embed_ids"] = cpu(kw["input_ids"][0])
    def hook_visual(_m,_a,kw):
        pixels = kw["pixel_values"].flatten(0,1)
        fields["pixels"] = {"sha256":tensor_sha(pixels),"shape":list(pixels.shape),"dtype":str(pixels.dtype)}
        fields["patch_positions"] = cpu(kw["pixel_position_ids"].reshape(-1,2))
    def hook_projection(_m,_a,x):
        fields["encoded_image"] = cpu(x.flatten(0,-2))
    def hook_lm(_m,_a,kw):
        pos = fields["position_ids"] = cpu(kw["position_ids"][0])
        emb = kw["inputs_embeds"][0]
        fields["embeddings_sha256"] = tensor_sha(emb)
        if "encoded_image" in fields:
            actual = cpu(emb)[fields["embed_ids"] == IMAGE]
            require(same(actual,fields["encoded_image"]),"HF image scatter")
        fields["batch"] = {"uid":uid,"computed":0,"bounds":[0,len(pos)]}
    def capture_layer(layer):
        def observe(_m,_a,kw,out):
            fields[f"positions_{layer}"] = cpu(kw["position_ids"][0])
            h = out[0]
            fields[f"layer_{layer}"] = cpu(h if kind == "right" else h[-1:])
        return observe
    def capture_kv(layer):
        def observe(_m,_a,out):
            fields[f"raw_kv_{layer}"] = cpu(out[0])
        return observe
    def hook_norm(_m,_a,out):
        fields["sampled_hidden"] = cpu(out[0,-1:])
    def hook_head(_m,args):
        require(same(cpu(args[0][0]),fields["sampled_hidden"]), "head causal selection")
    with ExitStack() as hooks, torch.no_grad():
        def add(h):
            hooks.callback(h.remove)
        add(model.register_forward_pre_hook(hook_input,with_kwargs=True))
        add(model.model.vision_tower.register_forward_pre_hook(hook_visual,with_kwargs=True))
        add(model.model.embed_vision.register_forward_hook(hook_projection))
        add(inner.register_forward_pre_hook(hook_lm,with_kwargs=True))
        add(inner.norm.register_forward_hook(hook_norm))
        add(model.lm_head.register_forward_pre_hook(hook_head))
        for layer in (24,30):
            add(inner.layers[layer-1].register_forward_hook(capture_layer(layer),with_kwargs=True))
        if kind == "right":
            for layer in GLOBAL:
                attention = inner.layers[layer-1].self_attn
                require(attention.v_proj is None and not attention.is_kv_shared_layer,"raw shared K/V")
                add(attention.k_proj.register_forward_hook(capture_kv(layer)))
        if record_layers:
            fields["decoder_layers"] = {}
            def record(layer):
                def observed(module, _args, kwargs, out):
                    pos = cpu(kwargs["position_ids"][0])
                    receipt = {"positions": pos, "output_sha256": tensor_sha(out),
                               "shape": list(out.shape), "dtype": str(out.dtype)}
                    if getattr(module, "enable_moe_block", False):
                        receipt["expert_indices"] = cpu(module.experts.last_routes)
                    fields["decoder_layers"][layer] = receipt
                return observed
            for i,module in enumerate(inner.layers, 1):
                add(module.register_forward_hook(record(i),with_kwargs=True))
        device = inner.embed_tokens.weight.device
        inputs = {k:x.to(device=device, dtype=torch.bfloat16 if x.is_floating_point() else x.dtype)
                  for k,x in batch.items()}
        out = model(**inputs,logits_to_keep=1,use_cache=False,return_dict=True)
        fields["native_logits"] = cpu(out.logits[0])
    return fields


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    for name in ("assets","train","pilot","out"):
        ap.add_argument("--"+name,type=Path,required=True)
    args = ap.parse_args()
    args.out.mkdir(parents=True,exist_ok=False)
    torch.set_num_threads(1)
    torch.manual_seed(20261129)
    manifest = {"backend":"tiny-random-hf-cpu","asset_revision":REV,"inputs_sha256":TRAIN,"pilot_sha256":PILOT,
                "width":16,"rows":[],"target_device_forwards":0}
    try:
        inputs_identity(args.assets,weights=False)
        proc = AutoProcessor.from_pretrained(str(args.assets),local_files_only=True,trust_remote_code=False)
        cases = prepared(proc.tokenizer,args.train,args.pilot)
        model = small_model()
        for role in ("source","receiver"):
            (args.out/role).mkdir()
            role_manifest = {**manifest, "role":role, "rows":[]}
            for prompt in select(cases,role):
                uid = f"cpu-{prompt.kind}-{prompt.key}"
                batch = cpu_prepare(proc,prompt)
                fields = run_step(model,batch,prompt.kind,uid)
                row = save_row(args.out/role,prompt,manifest["backend"],fields,batch,uid,width=16)
                manifest["rows"].append({**row,"file":role+"/"+row["file"]})
                role_manifest["rows"].append(row)
                print(prompt.kind,prompt.key,row["last_position"],flush=True)
            write_json(args.out/role/"complete.json",role_manifest)
    except BaseException as exc:
        write_json(args.out/"failed.json",{**manifest,"error":repr(exc)})
        raise
    write_json(args.out/"complete.json",manifest)


if __name__ == "__main__":
    main()
