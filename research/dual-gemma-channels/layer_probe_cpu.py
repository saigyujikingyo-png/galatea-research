"""Verify the real donor layout and discriminate the pinned routers' arithmetic on a controlled BF16 input."""
import argparse
import ast
from pathlib import Path
from types import SimpleNamespace

import torch
from torch import nn
from transformers.models.gemma4 import modeling_gemma4 as hf

from layer_probe_hooks import source_id
from layer_probe_run import KEY, SOURCES, load_original, panel
from native_pair_cache import save_json
from native_scatter_check import load_words, reconstruct
from pilot_inputs import IMAGE, file_sha, require
from pilot_worker import tensor_sha


def pinned_native_forward(source):
    require(file_sha(source)=="e3922b9373db89b1aec00b06f4128448056f324e36c9ce7b81927bda04da3a33","different native model source")
    tree=ast.parse(source.read_bytes())
    router=next(n for n in tree.body if isinstance(n,ast.ClassDef) and n.name=="Gemma4Router")
    fn=next(n for n in router.body if isinstance(n,ast.FunctionDef) and n.name=="forward")
    scope={"torch":torch}
    exec(compile(ast.Module(body=[fn],type_ignores=[]),str(source),"exec"),scope)
    return scope["forward"]


def main():
    from transformers import AutoProcessor, Gemma4Config
    ap=argparse.ArgumentParser(description=__doc__)
    for key in ("train","pilot","receiver","assets","native-model-code","words","out"):
        ap.add_argument("--"+key,type=Path,required=True)
    args=ap.parse_args()
    torch.set_num_threads(1)
    args.receiver_sha256=SOURCES[0]
    orig=load_original(args)
    proc=AutoProcessor.from_pretrained(args.assets,local_files_only=True,trust_remote_code=False)
    [(prompt,batch,identity)]=list(panel(args,proc,orig))
    raw=orig["raw"]["actual"]
    words=load_words(args.words,"3bfff611b2e16ac5b7059eedf88bf3cbb2f2518e6a41a8fc0040d0e1b8bfeddb")
    x=reconstruct(words,raw["embed_ids"],raw["encoded_image"])
    require(tensor_sha(x)==raw["embeddings_sha256"],"different reconstructed L1 input")
    cfg=Gemma4Config.from_pretrained(args.assets,local_files_only=True).text_config
    cfg._attn_implementation="eager"
    tags=batch.mm_token_type_ids
    pos=raw["position_ids"][None].long()
    masks=hf.create_masks_for_vision_model(cfg,x[None],batch.attention_mask,None,pos,hf.get_block_sequence_ids_for_mask(tags,x.device))
    positions=(raw["embed_ids"]==IMAGE).nonzero().flatten()
    lo,hi=int(positions[0]),int(positions[-1])+1
    def mask_info(bias):
        allowed=bias[0,0]==0
        causal=torch.ones_like(allowed).tril()
        return {"shape":list(bias.shape),"sha256":tensor_sha(bias),"future_visible":int((allowed&~causal).sum()),
                "first_image_to_last_image":bool(allowed[lo,hi-1]),"text_before_to_first_image":bool(allowed[lo-1,lo]),
                "last_text_to_last_image":bool(allowed[-1,hi-1])}

    # Execute the actual two router Python forwards, providing the same normalized source,
    # scale and capturing each projection INPUT. The learned scale below is synthetic.
    torch.manual_seed(771)
    scale=(0.5+torch.rand(cfg.hidden_size)).to(torch.bfloat16)
    norm=hf.Gemma4RMSNorm(cfg.hidden_size,eps=cfg.rms_norm_eps,with_scale=False)
    ref=hf.Gemma4TextRouter(cfg).eval().to(torch.bfloat16)
    ref.scale.data.copy_(scale)
    observed={}
    def capture(_,args):
        observed["hf"]=args[0].detach().clone()
    handle=ref.proj.register_forward_pre_hook(capture)
    with torch.no_grad():
        try:
            ref(x)
        finally:
            handle.remove()
    def as_native(z):
        observed["native"]=z.detach().clone()
        return z,None
    native=pinned_native_forward(args.native_model_code)
    native(SimpleNamespace(norm=norm,scale=scale,root_size=torch.tensor(cfg.hidden_size**-.5),proj=as_native),x)
    a,b=observed["native"],observed["hf"]
    positive={"elements":a.numel(),"different":int((a!=b).sum()),"max_abs":float((a.float()-b.float()).abs().max()),
              "native_sha256":tensor_sha(a),"hf_sha256":tensor_sha(b)}
    require(positive["different"]>0,"rounding control did not discriminate the two multiplication orders")
    result=dict(kind="CPU_ORIGINAL_INPUT_AND_SOURCE_CONTROLS",identity=identity,image_interval=[lo,hi],
                input_sha256=tensor_sha(x),n=len(x),language_input_shape=list(x.shape),
                hf_source=source_id(hf),native_source=file_sha(args.native_model_code),
                hf_masks={k:mask_info(v) for k,v in masks.items()},native_physical_mask="NOT_OBSERVED",
                router_order_control=positive,scope="Original language input and synthetic router scale; native fused kernels not executed",
                new_full_size_model_prefills=0)
    save_json(args.out,result)


if __name__=="__main__":
    main()
