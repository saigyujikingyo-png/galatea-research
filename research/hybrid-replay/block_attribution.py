"""Attribute the aligned-prefix control to reading cache or to the priming suffix.

Only synthetic prompts. Within each fixture every measured distribution belongs
to exactly the same full target prefix, regardless of the priming request.
"""
import argparse
import json
from pathlib import Path
import threading

from native_replay import (
    TOLERANCE, comparison, generate, ids_sha, next_distribution, prompt_ids,
)


def prefixes(tokenizer, block):
    seed = prompt_ids(tokenizer, "合成工作台按顺序放着不同的编号牌。")
    common = (seed * (1 + block // len(seed)))[:block]
    yield ("repeated-ids", common + tokenizer.encode("接下来只写数字三。", add_special_tokens=False),
           common + tokenizer.encode("改为只写数字九。", add_special_tokens=False))
    # A new synthetic setting with one proper chat envelope and varied records.
    colors = ["红", "绿", "蓝", "白", "黑"]
    shapes = ["圆环", "纸盒", "三角片", "方扣"]
    items = []
    for i in range(1, 601):
        items.append(f"第{i}格放{colors[i % 5]}色{shapes[i % 4]}，物件编号{(17*i+3)%997}。")
        if i % 8:
            continue
        body = "这是合成清单。" + "".join(items) + "清单结束。只复述这里指定的一个阿拉伯数字："
        b = prompt_ids(tokenizer, body + "9")
        if len(b) > block + 48:
            a = prompt_ids(tokenizer, body + "3")
            if not (len(a) == len(b) < 4608 and a[:block] == b[:block] and
                    sum(x != y for x, y in zip(a, b)) == 1):
                raise ValueError("inventory suffix or budget mismatch")
            yield "inventory", a, b
            return
    raise ValueError("inventory never reached cache boundary")


def observe(llm, name, a, b):
    def clear():
        if not llm.reset_prefix_cache():
            raise RuntimeError("cache reset unsuccessful")
    clear()
    ref, base = next_distribution(llm, b, cold=True)
    clear()
    cold_repeat, repeat = next_distribution(llm, b, cold=True)
    rows = {}
    warm = {}
    # Counterbalance priming order across the two fixtures.
    arms = (("same", b), ("different", a))
    for tag, priming in arms if name == "repeated-ids" else reversed(arms):
        clear()
        result, _ = generate(llm, priming, 1, cold=False)
        if result.num_cached_tokens != 0:
            raise RuntimeError("source was not clean after reset")
        warm[tag], meta = next_distribution(llm, b, cold=False)
        if meta["prefix_sha256"] != base["prefix_sha256"]:
            raise RuntimeError("target canonical input changed")
        bypass, bypass_meta = next_distribution(llm, b, cold=True)
        rows[tag] = dict(prime_sha256=ids_sha(priming), cached=meta,
                         relative_to_cold=comparison(ref, warm[tag]), bypass=bypass_meta,
                         bypass_relative_to_cold=comparison(ref, bypass))
    return dict(case=name, cold=base, cold_repeat=repeat, repeated_cold=comparison(ref, cold_repeat),
                arms=rows, warm_same_vs_different=comparison(warm["same"], warm["different"]))


def study(args):
    from vllm import LLM

    args.out.mkdir(exist_ok=False)
    prior = set(threading.enumerate())
    llm = LLM(model=str(args.model), trust_remote_code=True, tensor_parallel_size=1,
              max_model_len=4608, max_num_batched_tokens=4608, max_num_seqs=1,
              gpu_memory_utilization=0.8, enforce_eager=True, enable_prefix_caching=True,
              max_logprobs=-1, seed=0,
              kernel_config={"enable_flashinfer_autotune": False, "moe_backend": "flashinfer_cutlass"},
              load_format="instanttensor", mamba_backend="flashinfer", mamba_ssm_cache_dtype="float16",
              limit_mm_per_prompt={"image": 0, "video": 0})
    try:
        rows = []
        block = llm.llm_engine.vllm_config.cache_config.block_size
        with (args.out / "rows.ndjson").open("x", encoding="utf8") as journal:
            for name, a, b in prefixes(llm.get_tokenizer(), block):
                row = observe(llm, name, a, b)
                rows.append(row)
                journal.write(json.dumps(row, allow_nan=False) + "\n")
                journal.flush()
                print(name, row["warm_same_vs_different"], flush=True)
        data = dict(block_size=block, threshold=TOLERANCE, rows=rows)
        (args.out / "verdict.json").write_text(json.dumps(data, indent=2, allow_nan=False), encoding="utf8")
    finally:
        client = llm.llm_engine.engine_core
        owned = {client.output_queue_thread}
        owned.update(t for t in threading.enumerate() if t not in prior and t.name == "MPClientEngineMonitor")
        client.shutdown()
        for thread in owned:
            thread.join(timeout=10)
            if thread.is_alive():
                raise RuntimeError("engine thread did not settle: " + thread.name)
        print("Owned engine threads settled", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", type=Path)
    parser.add_argument("out", type=Path)
    study(parser.parse_args())
