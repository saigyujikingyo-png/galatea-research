"""Compare target-token verification with a fresh, canonical greedy continuation.

Uses generated synthetic inputs. The oracle drafts estimate an upper bound on
acceptance; their origin is the target, so they do not estimate draft coverage.
Durations cover the local engine call and extraction, including one output step.
"""
import argparse
import json
import time
import threading
from pathlib import Path

from vllm import LLM, SamplingParams


def longest_match(actual, wanted):
    for i, (left, right) in enumerate(zip(actual, wanted)):
        if left != right:
            return i
    return min(len(actual), len(wanted))


def run():
    parser = argparse.ArgumentParser()
    parser.add_argument("model", type=Path)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    args.out.mkdir(exist_ok=False)
    before_engine = set(threading.enumerate())
    engine = LLM(model=str(args.model), trust_remote_code=True, tensor_parallel_size=1,
                 max_model_len=768, max_num_seqs=1, max_num_batched_tokens=768,
                 gpu_memory_utilization=.8, enforce_eager=True, enable_prefix_caching=True,
                 kernel_config={"enable_flashinfer_autotune": False, "moe_backend":"flashinfer_cutlass"},
                 load_format="instanttensor", mamba_backend="flashinfer", mamba_ssm_cache_dtype="float16",
                 limit_mm_per_prompt={"image":0,"video":0})
    try:
        tokenizer = engine.get_tokenizer()
        cases = (
            ("name", "回答时原样重复这个人名和编号：陆琪，一零七。"),
            ("quantity", "只回答下面这句话：取回三十四号箱子。"),
            ("negation", "朗读这句：不用开门，保持原样。"),
            ("repair", "我改口了。只回答：是钥匙，不是杯子。"),
        )
        greedy = SamplingParams(temperature=0, max_tokens=12, ignore_eos=True)
        verify = SamplingParams(temperature=0, max_tokens=1, prompt_logprobs=1, ignore_eos=True)
        target_rows, rows = [], []
        def generate(ids, params):
            return engine.generate([{"prompt_token_ids": ids}], params, use_tqdm=False)[0]
        for index, (kind, text) in enumerate(cases):
            ctx = tokenizer.apply_chat_template(
                [{"role": "system", "content": "你正在和人交谈，只输出直接说的话。"},
                 {"role": "user", "content": text}], tokenize=True, add_generation_prompt=True,
                enable_thinking=False)
            if hasattr(ctx, "input_ids"):
                ctx = ctx.input_ids
            ctx = list(ctx)
            start = time.perf_counter()
            canonical = list(generate(ctx, greedy).outputs[0].token_ids)
            initial_ms = (time.perf_counter()-start)*1000
            if len(canonical)<9:
                raise ValueError("insufficient reference")
            target_rows.append({"case":kind,"prefix_tokens":len(ctx),"reference_ms":initial_ms})
            # Rotate the length and arm order so initialization is visible separately.
            sizes = (1,2,4,6,8)
            for k in sizes[index:]+sizes[:index]:
                for altered in ((False,True) if (index+k)%2 else (True,False)):
                    draft = canonical[:k]
                    if altered:
                        midpoint=k//2
                        replacements=tokenizer.encode("不左右七",add_special_tokens=False)
                        draft[midpoint]=next(token for token in replacements if token!=draft[midpoint])
                    start = time.perf_counter()
                    result = generate(ctx + draft, verify)
                    end=time.perf_counter()
                    scores = result.prompt_logprobs
                    if scores is None or len(scores) != len(ctx)+k:
                        raise RuntimeError("prompt logprobs are unavailable or shifted")
                    predicted = []
                    for i, proposed in enumerate(draft):
                        values = scores[len(ctx)+i]
                        if not values or proposed not in values:
                            raise RuntimeError("missing proposed token score")
                        best = [token for token, value in values.items() if value.rank==1]
                        if len(best)!=1:
                            raise RuntimeError("ambiguous greedy target")
                        predicted.append(best[0])
                    accepted=longest_match(predicted,draft)
                    expected=longest_match(canonical,draft)
                    rows.append(dict(case=kind,k=k,arm="perturbed" if altered else "oracle",
                                     accepted=accepted,expected=expected,equivalent=accepted==expected,
                                     elapsed_ms=1000*(end-start),cached_tokens=getattr(result,"num_cached_tokens",None)))
        (args.out/"verdict.json").write_text(json.dumps(dict(reference=target_rows, rows=rows)),encoding="utf8")
        print(json.dumps(dict(requests=len(rows),equivalent=sum(r["equivalent"] for r in rows))),flush=True)
    finally:
        # In the pinned v0.32 client shutdown signals the owning threads and
        # returns before the output thread has necessarily closed both sockets.
        client = engine.llm_engine.engine_core
        threads = {client.output_queue_thread}
        threads.update(t for t in threading.enumerate() if t not in before_engine and t.name == "MPClientEngineMonitor")
        client.shutdown()
        for thread in threads:
            thread.join(timeout=10.)
            if thread.is_alive():
                raise RuntimeError("engine thread did not settle: " + thread.name)
        print("owned engine output and monitor threads settled", flush=True)


if __name__=="__main__":
    run()
