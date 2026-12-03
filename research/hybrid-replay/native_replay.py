"""Measure canonical replay after a live, cancelled hybrid-model request.

Run in the pinned target environment: python native_replay.py MODEL EMPTY_OUTPUT_DIR.
All prompts and playback acknowledgements in this study are synthetic.
"""
import argparse
import hashlib
import json
import threading
import time
from pathlib import Path

import numpy as np


# Freeze acceptance before target execution. Record every control, including failures.
TOLERANCE = 1e-6
CONTROL_TV_MIN = 0.001
SYSTEM = "按用户最后一次明确的指示作答。只输出要说的字词。"
# label, branch type, originally heard, corrected final input, deliberately wrong
# continuation, length of synthetic confirmed prefix
CASES = (
    ("match-number", "match", "逐字照读：五七二，蓝色纸条。", None, "", 2),
    ("match-name", "match", "逐字照读：唐音说，明天见。", None, "", 5),
    ("repair-direction", "repair", "只说方位：向南。", "只说方位：向南。改口，向北。", "", 0),
    ("repair-negation", "repair", "只说：要收起雨伞。", "只说：要收起雨伞。我改口，不要收起雨伞。", "", 0),
    ("wrong-unheard", "wrong", "逐字照读：甲号箱装着红色纸片。", None, "黄河的航班", 0),
    ("wrong-after-prefix", "wrong", "逐字照读：现已确认，编号为八六三。", None, "绝不接受的草稿", 2),
)


def ids_sha(ids):
    return hashlib.sha256(np.asarray(ids, dtype="<u4").tobytes()).hexdigest()


def full_row(values, width):
    if len(values) != width:
        raise ValueError(f"incomplete vocabulary: {len(values)} of {width}")
    row = np.full(width, np.nan, dtype=np.float64)
    for token, entry in values.items():
        if not 0 <= token < width:
            raise ValueError("token outside target vocabulary")
        row[token] = entry.logprob
    if np.isnan(row).any() or np.isposinf(row).any() or not np.isfinite(row).any():
        raise ValueError("invalid full-vocabulary row")
    # vLLM reports log probabilities. Check the mass before normalizing away
    # finite-precision error so a row of raw/unrelated scores cannot pass.
    if abs(float(np.exp(row).sum()) - 1.0) > 1e-4:
        raise ValueError("next-token log probabilities do not sum to one")
    return row


def comparison(first, second):
    if first.shape != second.shape or first.ndim != 1:
        raise ValueError("vocabularies do not align")
    a, b = np.exp(first), np.exp(second)
    a /= a.sum()
    b /= b.sum()
    delta = np.abs(a - b)
    tv = float(delta.sum() / 2)
    maximum = float(delta.max())
    same_support = bool(np.array_equal(np.isfinite(first), np.isfinite(second)))
    same_argmax = int(np.argmax(a)) == int(np.argmax(b))
    return dict(tv=tv, max_probability_delta=maximum, same_support=same_support,
                same_top1=same_argmax, raw_rows_identical=bool(np.array_equal(first, second)),
                within_tolerance=same_support and same_argmax and tv <= TOLERANCE
                and maximum <= TOLERANCE)


def prompt_ids(tokenizer, user_text):
    result = tokenizer.apply_chat_template(
        [{"role": "system", "content": SYSTEM}, {"role": "user", "content": user_text}],
        tokenize=True, add_generation_prompt=True, enable_thinking=False)
    ids = result.input_ids if hasattr(result, "input_ids") else result
    return list(ids)


def generate(llm, ids, steps, *, scores=False, cold=True):
    from vllm import SamplingParams

    params = SamplingParams(temperature=0, max_tokens=steps, ignore_eos=True,
                            logprobs=-1 if scores else None, detokenize=False,
                            skip_reading_prefix_cache=cold)
    start = time.perf_counter()
    result = llm.generate([{"prompt_token_ids": list(ids)}], params, use_tqdm=False)[0]
    elapsed_ms = (time.perf_counter() - start) * 1000
    if not result.finished or list(result.prompt_token_ids) != ids:
        raise RuntimeError("target did not finish on the exact requested prefix")
    return result, elapsed_ms


def next_distribution(llm, ids, *, cold):
    result, elapsed_ms = generate(llm, ids, 1, scores=True, cold=cold)
    output = result.outputs[0]
    width = llm.llm_engine.model_config.get_vocab_size()
    row = full_row(output.logprobs[0], width)
    sampled = int(output.token_ids[0])
    if row[sampled] != row.max():
        raise RuntimeError("greedy target and full vocabulary disagree")
    cached = result.num_cached_tokens
    if cold and cached != 0:
        raise RuntimeError(f"cold request reports {cached} cached tokens")
    return row, dict(prefix_len=len(ids), prefix_sha256=ids_sha(ids), vocab=width,
                     finite=int(np.isfinite(row).sum()), top1=sampled,
                     row_sha256=hashlib.sha256(row.astype("<f4").tobytes()).hexdigest(),
                     cached_tokens=cached, engine_return_ms=round(elapsed_ms, 3))


def live_then_abort(llm, name, ids, count):
    """Run a real independent request past the logical commit, then retire it."""
    from vllm import SamplingParams

    engine = llm.llm_engine
    if engine.has_unfinished_requests():
        raise RuntimeError("another request is live")
    request_id = "synthetic-private-" + name
    params = SamplingParams(temperature=0, max_tokens=count + 20, ignore_eos=True,
                            detokenize=False, skip_reading_prefix_cache=True)
    engine.add_request(request_id, {"prompt_token_ids": list(ids)}, params)
    seen = []
    for _ in range(len(ids) + count + 16):
        for output in engine.step():
            if output.request_id != request_id or output.finished:
                raise RuntimeError("private request identity or lifetime changed")
            seen = list(output.outputs[0].token_ids)
        if len(seen) >= count:
            break
    if len(seen) < count or not engine.has_unfinished_requests():
        raise RuntimeError("no live candidate at cancellation")
    engine.abort_request([request_id])
    if engine.has_unfinished_requests():
        raise RuntimeError("request still visible after cancellation")
    return seen


def run_case(llm, tokenizer, case):
    name, kind, initial, corrected, wrong_text, confirmed_length = case
    original = prompt_ids(tokenizer, initial)
    revised = prompt_ids(tokenizer, corrected) if corrected else original.copy()
    # Oracle tokens represent only synthetic confirmed speech, not prediction coverage.
    initial_result, _ = generate(llm, original, max(confirmed_length + 1, 2))
    oracle = list(initial_result.outputs[0].token_ids)
    confirmed = oracle[:confirmed_length]
    canonical = revised + confirmed
    if not llm.reset_prefix_cache():
        raise RuntimeError("unable to establish clean reference")
    reference, ref = next_distribution(llm, canonical, cold=True)
    if not llm.reset_prefix_cache():
        raise RuntimeError("unable to establish separate trial")
    if kind == "wrong":
        wrong = tokenizer.encode(wrong_text, add_special_tokens=False)
        if not wrong or wrong[0] == oracle[confirmed_length]:
            raise ValueError("wrong continuation did not diverge at boundary")
        private_prefix = original + confirmed + list(wrong)
    else:
        private_prefix = original
    count = confirmed_length + 2 if kind == "match" else 2
    seen = live_then_abort(llm, name, private_prefix, count)
    if kind == "match" and seen[:confirmed_length] != confirmed:
        raise RuntimeError("private oracle and acknowledged prefix disagree")
    # No cache reset here. The sampled child has run and been aborted. The replay
    # deliberately skips cache reads and reconstructs ONLY the authoritative history.
    rebuilt = prompt_ids(tokenizer, corrected or initial) + confirmed
    if rebuilt != canonical:
        raise RuntimeError("reconstructed canonical prefix mismatch")
    replay, rep = next_distribution(llm, rebuilt, cold=True)
    # Ordinary block reuse is an optional, separately reported control.
    cached_replay, warm = next_distribution(llm, rebuilt, cold=False)
    dirty, counter = next_distribution(llm, private_prefix + seen, cold=True)
    control = comparison(reference, dirty)
    return dict(case=name, kind=kind, acknowledged_tokens=confirmed_length,
                discarded_sampled_tokens=len(seen) - confirmed_length if kind == "match" else len(seen),
                private_input_len=len(private_prefix), private_input_sha256=ids_sha(private_prefix),
                live_sampled_ids=seen, synthetic_acknowledged_ids=confirmed,
                clean=ref, reconstructed=rep, cache_allowed=warm, withheld_counterfactual=counter,
                replay= comparison(reference, replay),
                ordinary_prefix_cache=comparison(reference, cached_replay),
                counterfactual=control, counterfactual_detected=control["tv"] > CONTROL_TV_MIN)


def study(args):
    import vllm
    from vllm import LLM

    args.out.mkdir(exist_ok=False)
    before = set(threading.enumerate())
    llm = LLM(model=str(args.model), trust_remote_code=True, tensor_parallel_size=1,
              max_model_len=768, max_num_seqs=1, max_num_batched_tokens=768,
              gpu_memory_utilization=0.8, enforce_eager=True, enable_prefix_caching=True,
              max_logprobs=-1, seed=0,
              kernel_config={"enable_flashinfer_autotune": False, "moe_backend": "flashinfer_cutlass"},
              load_format="instanttensor", mamba_backend="flashinfer", mamba_ssm_cache_dtype="float16",
              limit_mm_per_prompt={"image": 0, "video": 0})
    rows = []
    try:
        cfg = llm.llm_engine.vllm_config
        summary = dict(vllm=vllm.__version__, tolerance=TOLERANCE, control_tv_min=CONTROL_TV_MIN,
                       expected_cases=len(CASES), tensor_parallel=cfg.parallel_config.tensor_parallel_size,
                       seed=cfg.model_config.seed, logprobs_mode=str(cfg.model_config.logprobs_mode),
                       mamba_cache_mode=str(cfg.cache_config.mamba_cache_mode),
                       block_size=cfg.cache_config.block_size, speculative_config=str(cfg.speculative_config),
                       rows=rows)
        tokenizer = llm.get_tokenizer()
        with (args.out / "rows.ndjson").open("x", encoding="utf8") as journal:
            for case in CASES:
                row = run_case(llm, tokenizer, case)
                rows.append(row)
                journal.write(json.dumps(row, allow_nan=False) + "\n")
                journal.flush()
                print(row["case"], row["replay"], flush=True)
        summary["passed"] = sum(row["replay"]["within_tolerance"] for row in rows)
        summary["controls_detected"] = sum(row["counterfactual_detected"] for row in rows)
        (args.out / "verdict.json").write_text(json.dumps(summary, indent=2, allow_nan=False), encoding="utf8")
        if summary["passed"] != len(CASES) or summary["controls_detected"] != len(CASES):
            raise RuntimeError("predeclared replay or counterfactual gate failed")
    finally:
        client = llm.llm_engine.engine_core
        owned = {client.output_queue_thread}
        owned.update(t for t in threading.enumerate() if t not in before and t.name == "MPClientEngineMonitor")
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
