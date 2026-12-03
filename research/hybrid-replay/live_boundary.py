"""Compare live decode, exact-prefix replay and ordinary block reuse in isolation."""
import argparse
import json
from pathlib import Path
import threading

from native_replay import (
    CASES, CONTROL_TV_MIN, TOLERANCE, comparison, full_row, generate,
    ids_sha, next_distribution, prompt_ids,
)


def live_position(llm, name, ids, count):
    """Capture the target distribution at a precise live decode position."""
    from vllm import SamplingParams
    from vllm.sampling_params import RequestOutputKind

    engine = llm.llm_engine
    rid = "live-boundary-" + name
    if engine.has_unfinished_requests():
        raise RuntimeError("another request is live")
    params = SamplingParams(temperature=0, max_tokens=count + 12, ignore_eos=True,
                            detokenize=False, logprobs=-1, skip_reading_prefix_cache=True,
                            output_kind=RequestOutputKind.DELTA)
    engine.add_request(rid, {"prompt_token_ids": ids}, params)
    acknowledged = []
    try:
        for _ in range(len(ids) + count + 16):
            for output in engine.step():
                if output.request_id != rid or output.finished:
                    raise RuntimeError("private request identity or lifetime changed")
                item = output.outputs[0]
                if len(item.token_ids) != len(item.logprobs):
                    raise RuntimeError("token/logprob position mismatch")
                for token, values in zip(item.token_ids, item.logprobs):
                    if len(acknowledged) == count:
                        row = full_row(values, engine.model_config.get_vocab_size())
                        if row[token] != row.max():
                            raise RuntimeError("live greedy token differs from raw scores")
                        return acknowledged, row, int(token)
                    acknowledged.append(int(token))
        raise RuntimeError("live frontier never reached")
    finally:
        engine.abort_request([rid])
        if engine.has_unfinished_requests():
            raise RuntimeError("private request still visible after cancellation")


def same_position(llm, tokenizer, name, question, old, new):
    before = prompt_ids(tokenizer, question + old)
    after = prompt_ids(tokenizer, question + new)
    changed = [i for i, (a, b) in enumerate(zip(before, after)) if a != b]
    if len(before) != len(after) or len(changed) != 1:
        raise ValueError("control must change only one token, preserving all positions")
    a, a_meta = next_distribution(llm, before, cold=True)
    b, b_meta = next_distribution(llm, after, cold=True)
    metrics = comparison(a, b)
    return dict(case=name, changed_token_position=changed[0], before=a_meta, after=b_meta,
                metrics=metrics, detected=metrics["tv"] > CONTROL_TV_MIN)


def ordinary_block(llm, tokenizer, block_size, model_len):
    # Synthetic repeated IDs exercise an ordinary shared cache block across two
    # different requests. Keep the two suffixes outside the physical block.
    if not 32 <= block_size <= model_len - 64:
        raise ValueError(f"block size cannot be exercised in this profile: {block_size}")
    seed = prompt_ids(tokenizer, "合成工作台按顺序放着不同的编号牌。")
    common = (seed * (1 + block_size // len(seed)))[:block_size]
    a_ids = common + tokenizer.encode("接下来只写数字三。", add_special_tokens=False)
    b_ids = common + tokenizer.encode("改为只写数字九。", add_special_tokens=False)
    if a_ids[block_size] == b_ids[block_size]:
        raise RuntimeError("suffixes must diverge at the first post-block token")
    if not llm.reset_prefix_cache():
        raise RuntimeError("cannot clear trial before cold baseline")
    b, baseline = next_distribution(llm, b_ids, cold=True)
    if not llm.reset_prefix_cache():
        raise RuntimeError("cannot clear baseline before priming other suffix")
    prime, _ = generate(llm, a_ids, 1, cold=False)
    after, replay = next_distribution(llm, b_ids, cold=False)
    return dict(common_prefix_len=block_size, common_sha256=ids_sha(common),
                prime_cached_tokens=prime.num_cached_tokens, cold=baseline, ordinary=replay,
                measured_cache_hit=replay["cached_tokens"] > 0, metrics=comparison(b, after))


def study(args):
    import vllm
    from vllm import LLM

    args.out.mkdir(exist_ok=False)
    prior = set(threading.enumerate())
    capacity = 4608
    llm = LLM(model=str(args.model), trust_remote_code=True, tensor_parallel_size=1,
              max_model_len=capacity, max_num_batched_tokens=capacity, max_num_seqs=1,
              gpu_memory_utilization=0.8, enforce_eager=True, enable_prefix_caching=True,
              max_logprobs=-1, seed=0,
              kernel_config={"enable_flashinfer_autotune": False, "moe_backend": "flashinfer_cutlass"},
              load_format="instanttensor", mamba_backend="flashinfer", mamba_ssm_cache_dtype="float16",
              limit_mm_per_prompt={"image": 0, "video": 0})
    try:
        tokenizer = llm.get_tokenizer()
        cfg = llm.llm_engine.vllm_config
        summary = dict(vllm=vllm.__version__, threshold=TOLERANCE, control_tv_min=CONTROL_TV_MIN,
                       max_model_len=capacity, max_num_batched_tokens=capacity, tp=cfg.parallel_config.tensor_parallel_size,
                       mamba_cache_mode=str(cfg.cache_config.mamba_cache_mode), block_size=cfg.cache_config.block_size,
                       replay_ssm=cfg.cache_config.use_replayssm, spec=str(cfg.speculative_config),
                       live_vs_replay=[], same_position_controls=[])
        with (args.out / "rows.ndjson").open("x", encoding="utf8") as journal:
            def record(section, row):
                journal.write(json.dumps({"section": section, "row": row}, allow_nan=False) + "\n")
                journal.flush()
                print(section, row["metrics"], flush=True)
            for name, _, initial, _, _, count in CASES[:2]:
                ids = prompt_ids(tokenizer, initial)
                ack, live, sample = live_position(llm, name, ids, count)
                replay, meta = next_distribution(llm, ids + ack, cold=True)
                row = dict(case=name, sampled_in_live=sample, confirmed_ids=ack, reconstructed=meta,
                           metrics=comparison(live, replay))
                summary["live_vs_replay"].append(row)
                record("live_vs_replay", row)
            for case in (
                ("one-digit-revision", "只重复最后一个数字，用阿拉伯数字作答：", "8", "3"),
                ("one-letter-revision", "只重复最后一个大写英文字母：", "K", "P"),
            ):
                row = same_position(llm, tokenizer, *case)
                summary["same_position_controls"].append(row)
                record("same_position_controls", row)
            block = ordinary_block(llm, tokenizer, cfg.cache_config.block_size, capacity)
            summary["ordinary_block"] = block
            record("ordinary_block", block)
        # A numerical difference is an observation. Preserve it under the same
        # frozen threshold; program success only means all measurements completed.
        (args.out / "verdict.json").write_text(json.dumps(summary, indent=2, allow_nan=False), encoding="utf8")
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
