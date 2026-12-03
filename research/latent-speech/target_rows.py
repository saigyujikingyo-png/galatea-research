"""Obtain supervised readout examples from a pinned, already-local NVFP4 target.

This is a finite synthetic experiment, with a fresh output directory and no
listener. It never downloads weights, opens a sensor, or samples a control token.
"""
import argparse
import json
from pathlib import Path
from time import perf_counter
import numpy as np


def collect(llm, dataset, root):
    from vllm import SamplingParams
    tokenizer = llm.get_tokenizer()
    vocab = len(tokenizer)
    eos = tokenizer.eos_token_id
    names = llm.collective_rpc("install_latent_readout")
    if len(names) != 1:
        raise RuntimeError("this dispatch admits one rank")
    times, hidden, labels = [], [], []
    for index, sample in enumerate(dataset):
        key = f"shadow-{index}"
        prompt = tokenizer.apply_chat_template(
            [{"role": "system", "content": "Respond conversationally when addressed. You may wait or remain quiet."},
             {"role": "user", "content": sample["heard"]}],
            tokenize=False, add_generation_prompt=True, enable_thinking=False)
        llm.collective_rpc("arm_latent", args=(key, vocab, eos, True))
        start = perf_counter()
        outputs = llm.generate([prompt], SamplingParams(max_tokens=1, temperature=0), use_tqdm=False)
        elapsed = perf_counter() - start
        row, = llm.collective_rpc("take_latent", args=(key,))
        if row["lm_steps"] or row["steps"] != 1 or not row["hidden"] or outputs[0].outputs[0].text.strip():
            raise RuntimeError("unexpected silent capture output")
        hidden.append(row["hidden"])
        labels.append(sample["target"])
        times.append(elapsed)
    np.savez_compressed(root / "synthetic-hidden.npz", hidden=np.asarray(hidden, np.float32),
                        target=np.array(labels, np.float32), family=[s["family"] for s in dataset],
                        split=[s["split"] for s in dataset])
    print(json.dumps({"model_class": names[0], "captured": len(hidden), "width": len(hidden[0]),
                      "lexical_projections": 0, "control_tokens": 0,
                      "prefill_warm_p50_ms": 1000 * float(np.median(times[1:]))}), flush=True)


def main():
    from vllm import LLM
    from samples import episodes
    parser = argparse.ArgumentParser()
    parser.add_argument("model", type=Path)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    args.out.mkdir(exist_ok=False)
    llm = LLM(model=str(args.model), trust_remote_code=True, tensor_parallel_size=1,
              enforce_eager=True, max_model_len=768, max_num_seqs=1,
              max_num_batched_tokens=768, gpu_memory_utilization=.80,
              kernel_config={"enable_flashinfer_autotune": False, "moe_backend": "flashinfer_cutlass"},
              load_format="instanttensor", mamba_backend="flashinfer", mamba_ssm_cache_dtype="float16",
              limit_mm_per_prompt={"image": 0, "video": 0}, enable_prefix_caching=False,
              worker_extension_cls="latent_worker.LatentWorker")
    collect(llm, episodes(), args.out)


if __name__ == "__main__":
    main()
