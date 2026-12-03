"""Finite lexical generation and actual soft-prefix experiment on the frozen target.
Only synthetic source phrases and geometry are used. compare.py fits the visual
projection on the edge before this program consumes a transported prefix.
"""
import argparse,json,re,time
from pathlib import Path
import numpy as np
import torch
from safetensors import safe_open
from vllm import LLM, SamplingParams
from samples import episodes

def vocabulary_rows(path,ids):
    weights=json.loads((path/"model.safetensors.index.json").read_text())["weight_map"]
    keys=[k for k in weights if k.endswith(("embed_tokens.weight","word_embeddings.weight","embeddings.word_embeddings.weight","backbone.embeddings.weight","model.embeddings.weight")) and not any(s in k for s in ("vision","mtp","audio"))]
    if len(keys)!=1:raise RuntimeError("expected a unique language token embedding: "+repr(keys[:12]))
    with safe_open(path/weights[keys[0]],framework="pt",device="cpu") as f:
        table=f.get_slice(keys[0]); cache={int(k):table[int(k):int(k)+1].float() for k in set(ids)}
    return torch.cat([cache[int(k)] for k in ids],dim=0)

def instruction(tok,words):
    return tok.apply_chat_template([{"role":"system","content":"Speak conversationally in the language of the person addressing you. Begin directly with the words you intend to say. Keep names, numbers, negation and corrections intact."},{"role":"user","content":words}],
                                   tokenize=False,add_generation_prompt=True,enable_thinking=False)
def scalar(s):
    return None if not s else s[0]
def main():
    ap=argparse.ArgumentParser();ap.add_argument("model",type=Path);ap.add_argument("out",type=Path)
    args=ap.parse_args();args.out.mkdir(exist_ok=False)
    llm=LLM(model=str(args.model),trust_remote_code=True,tensor_parallel_size=1,enforce_eager=True,max_model_len=768,
            max_num_seqs=1,max_num_batched_tokens=768,gpu_memory_utilization=.8,
            enable_prompt_embeds=True,kernel_config={"enable_flashinfer_autotune":False,"moe_backend":"flashinfer_cutlass"},
            load_format="instanttensor",mamba_backend="flashinfer",mamba_ssm_cache_dtype="float16",
            limit_mm_per_prompt={"image":0,"video":0},enable_prefix_caching=False,worker_extension_cls="latent_worker.LatentWorker")
    tok=llm.get_tokenizer();llm.collective_rpc("install_latent_readout")
    weights=np.load(Path(__file__).parent/"head.npz",allow_pickle=False)
    llm.collective_rpc("set_latent_weights",args=(weights["weight"].tolist(),weights["bias"].tolist()))
    rows=[]
    for i,s in enumerate(episodes()[-8:]):
        key=f"spoken-{i}"; llm.collective_rpc("arm_latent",args=(key,len(tok),tok.eos_token_id,False))
        t=time.perf_counter()
        params=SamplingParams(temperature=0,max_tokens=20)
        llm.llm_engine.add_request(key,instruction(tok,s["heard"]),params)
        first_ms=None;word=None
        while llm.llm_engine.has_unfinished_requests():
            for out in llm.llm_engine.step():
                if out.request_id!=key:raise RuntimeError("request attribution")
                gen=out.outputs[0]
                value=gen.text
                if value and first_ms is None:first_ms=1000*(time.perf_counter()-t);word=scalar(value)
        rec,=llm.collective_rpc("take_latent",args=(key,))
        verdict=int(np.argmax(rec['readout'][:3])); tool=int(np.argmax(rec['readout'][7:10]))
        rows.append(dict(index=i,intent=verdict,tool=tool,expected_intent=int(np.argmax(s["target"][:3])),
                         lm_steps=rec["lm_steps"],first_visible_ms=first_ms,
                         first_visible_lexical=bool(word and word.isalnum()),public_text=value))
    (args.out/"spoken.json").write_text(json.dumps(rows,ensure_ascii=False))
    print(json.dumps({"spoken":rows},ensure_ascii=False),flush=True)
    # Hard-token prompt embedding parity must hold before interpreting visual changes.
    src=np.load(Path(__file__).parent/"vision-alignment.npz",allow_pickle=False)
    weights=src['choice_weights']
    # Each vector is a learned mixture of the target's own left/right token representations,
    # fitted to frozen Qwen visual features from 64 synthetic crops on another machine.
    cue=[tok.encode(v,add_special_tokens=False) for v in ("左","右")]
    if any(len(ids)!=1 for ids in cue):raise RuntimeError("non-atomic landmark")
    bank=vocabulary_rows(args.model,[s[0] for s in cue])
    prompt=instruction(tok,"位置提示：左。只回答左或右。")
    ids=tok.encode(prompt,add_special_tokens=False)
    pos=ids.index(cue[0][0])
    emb=vocabulary_rows(args.model,ids)
    base=llm.generate([{"prompt_token_ids":ids}],SamplingParams(temperature=0,max_tokens=3),use_tqdm=False)[0].outputs[0]
    def decoded(tensor):
        return llm.generate([{"prompt_embeds":tensor.to(torch.bfloat16)}],SamplingParams(temperature=0,max_tokens=3),use_tqdm=False)[0].outputs[0]
    match=decoded(emb)
    if base.token_ids!=match.token_ids:raise RuntimeError("hard/embedded prompt parity failed")
    expected=src['expected'].tolist(); rows=[]
    for index,(mix,truth) in enumerate(zip(weights,expected)):
        for arm,w in (("aligned",mix),("permuted",weights[index^1]),("blank",np.array([.5,.5],np.float32))):
            x=emb.clone()
            x[pos]=torch.tensor(w,dtype=torch.float32)@bank
            out=decoded(x); txt=out.text.strip()
            rows.append(dict(i=index,arm=arm,expected=truth,read=(0 if txt.startswith("左") else 1 if txt.startswith("右") else -1)))
    (args.out/"prefix.json").write_text(json.dumps(rows))
    print(json.dumps({"soft_prefix":{a:sum(x["expected"]==x["read"] for x in rows if x["arm"]==a) for a in ("aligned","permuted","blank")},"n":len(expected),"parity":True}),flush=True)
if __name__=="__main__":main()
