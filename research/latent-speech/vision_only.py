"""Run the real edge Qwen visual stack without instantiating a language model."""
import argparse, json, time
from pathlib import Path
import numpy as np
import torch
from PIL import Image, ImageDraw
from safetensors import safe_open
from transformers import AutoConfig, AutoProcessor
from transformers.models.qwen3_vl.modeling_qwen3_vl import Qwen3VLVisionModel


def load_visual(root, device):
    cfg=AutoConfig.from_pretrained(root,local_files_only=True)
    cfg.vision_config._attn_implementation="sdpa"
    with torch.device("cpu"):
        model=Qwen3VLVisionModel(cfg.vision_config)
    state={}
    prefix="model.visual."
    for p in sorted(root.glob("*.safetensors")):
        with safe_open(p,framework="pt",device="cpu") as f:
            for k in f.keys():
                if k.startswith(prefix):
                    v=f.get_tensor(k)
                    state[k[len(prefix):]]=v.to(device=device,dtype=torch.float16)
    if not state:raise RuntimeError("no visual weights in artifact")
    model.load_state_dict(state,strict=True,assign=True)
    model.to(device=device)
    return model.eval(),AutoProcessor.from_pretrained(root,local_files_only=True).image_processor


def images():
    for idx in range(96):
        rng=np.random.default_rng(12237+idx)
        side=idx%2
        color=(idx//2)%2
        a=rng.integers(35,85,(224,224,3),dtype=np.uint8)
        img=Image.fromarray(a)
        draw=ImageDraw.Draw(img); x=int((55 if not side else 169)+rng.integers(-13,14)); y=int(112+rng.integers(-35,36))
        r=int(rng.integers(18,38))
        fill=(210,38,38) if color==0 else (25,62,211)
        shape=draw.ellipse if idx%3 else draw.rectangle
        shape((x-r,y-r,x+r,y+r),fill=fill)
        yield img,(side,color)


def main():
    ap=argparse.ArgumentParser();ap.add_argument("weights",type=Path);ap.add_argument("out",type=Path)
    args=ap.parse_args(); dev="cuda"
    torch.cuda.reset_peak_memory_stats()
    model,prep=load_visual(args.weights,dev)
    rows=[];labels=[];timings=[]
    with torch.inference_mode():
        for image,truth in images():
            start=time.perf_counter()
            inputs=prep(images=[image],return_tensors="pt")
            pix=inputs.pixel_values.to(device=dev,dtype=torch.float16)
            grid=inputs.image_grid_thw.to(dev)
            result=model(pix,grid_thw=grid)
            if isinstance(result,tuple): spatial=result[0]
            elif hasattr(result,"pooler_output"): spatial=result.pooler_output
            else: spatial=result
            h,w=map(int,grid[0,1:].tolist());merge=model.config.spatial_merge_size
            spatial=spatial.float().reshape(h//merge,w//merge,-1).permute(2,0,1)
            quarters=torch.nn.functional.adaptive_avg_pool2d(spatial,(2,2)).permute(1,2,0).reshape(4,-1)
            torch.cuda.synchronize();timings.append((time.perf_counter()-start)*1000)
            rows.append(quarters.half().cpu().numpy());labels.append(truth)
    np.savez_compressed(args.out,features=np.stack(rows),classes=labels)
    print(json.dumps(dict(images=len(rows),shape=list(rows[0].shape),visual_parameters=sum(p.numel() for p in model.parameters()),
          parameter_dtype=str(next(model.parameters()).dtype),decoder_parameters=0,
          process_peak_mib=torch.cuda.max_memory_allocated()/2**20,
          crop_to_vector_p50_p95_ms=np.percentile(timings[4:],[50,95]).tolist())))
if __name__=="__main__":main()
