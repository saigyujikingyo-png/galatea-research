"""Measure native, unpadded B1 outputs for the same fixed control prompts."""
import argparse
import hashlib
import json
from pathlib import Path
import time
import zlib

import numpy as np
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, GenerationConfig

from panel import controls
from run import check_model, file_sha, prepare, write_json


def check(model_dir, physical_run, out):
    out.mkdir(exist_ok=False)
    torch.set_num_threads(8)
    torch.set_num_interop_threads(1)
    torch.manual_seed(1129)
    check_model(model_dir)
    tokenizer = AutoTokenizer.from_pretrained(model_dir, local_files_only=True, trust_remote_code=False)
    model = AutoModelForCausalLM.from_pretrained(model_dir, torch_dtype=torch.bfloat16, attn_implementation="sdpa",
                                                 local_files_only=True, trust_remote_code=False, use_safetensors=True).eval()
    spec = GenerationConfig(max_new_tokens=1, do_sample=False, num_beams=1, use_cache=False, output_logits=True,
                            return_dict_in_generate=True, pad_token_id=tokenizer.pad_token_id, eos_token_id=model.generation_config.eos_token_id)
    expected, _ = controls()
    physical = [json.loads(l) for l in (physical_run/"rows.jsonl").read_text(encoding="utf8").splitlines()]
    if len(physical) != len(expected):
        raise ValueError("complete control run required")
    observations = []
    for i, (item, orig) in enumerate(zip(expected, physical)):
        if any(orig[k] != v for k,v in item.items()):
            raise ValueError("different input")
        _, _, ids, labels = prepare(tokenizer, item["prompt"])
        if orig["input_ids"][orig["attention_start"]:] != ids:
            raise ValueError("active token mismatch")
        inputs = torch.tensor([ids], dtype=torch.long)
        started = time.monotonic()
        with torch.inference_mode():
            result = model.generate(input_ids=inputs, attention_mask=torch.ones_like(inputs), generation_config=spec, use_model_defaults=False)
        seconds = time.monotonic() - started
        arr = result.logits[0][0].float().numpy().astype("<f4", copy=False)
        first = int(result.sequences[0,-1].item())
        previous = np.frombuffer(zlib.decompress((physical_run/orig["row_path"]).read_bytes()),dtype="<f4")
        if first != int(arr.argmax()) or hashlib.sha256(previous.tobytes()).hexdigest() != orig["raw_sha256"]:
            raise ValueError("invalid full row")
        raw = arr.tobytes()
        rawfile = out/f"row-{i:03d}.f32.zlib"
        rawfile.write_bytes(zlib.compress(raw, 3))
        obs = {"case_id":item["case_id"], "arm":item["arm"], "repeat_of":item.get("repeat_of"),
               "gold":item["gold_index"], "tokens":len(ids), "global_id":first, "global_index":labels.index(first) if first in labels else None,
               "padded_id":orig["global_id"], "candidate_logits":arr[labels].tolist(), "raw_sha256":hashlib.sha256(raw).hexdigest(),
               "compressed_sha256":file_sha(rawfile), "padded_raw_sha256":orig["raw_sha256"], "words_different":int(np.count_nonzero(previous.view("<u4") != arr.view("<u4"))),
               "max_abs_difference":float(np.abs(previous-arr).max()), "seconds":seconds}
        observations.append(obs)
    write_json(out/"report.json",{"scope":"post-control unpadded B1 diagnostic", "source_trace":file_sha(physical_run/"rows.jsonl"),"rows":observations})


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for option in ("model","physical-run","out"):
        p.add_argument("--"+option,required=True,type=Path)
    a=p.parse_args()
    check(a.model, a.physical_run,a.out)
