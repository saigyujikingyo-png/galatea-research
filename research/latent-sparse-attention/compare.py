"""Same-key-budget tests for grouped query attention and an installed, frozen Qwen talker.
CLI: compare.py OUTPUT_DIR [--model LOCAL_QWEN3_TTS_BASE]. No media or external calls.
"""

import argparse
import hashlib
import json
import platform
import statistics
import time
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from latent_attention import (
    Budget,
    BucketCache,
    Indexer,
    dense_attention,
    distillation_loss,
    indexed_attention,
    teacher_distribution,
)


def synthetic(seed, length):
    g = torch.Generator().manual_seed(seed)
    topics = torch.randn(43, 128, generator=g)
    positions = torch.randperm(43, generator=g)[torch.arange(length) % 43]
    k = (topics[positions] + 0.15 * torch.randn(length, 128, generator=g)).unsqueeze(1)
    desired = positions[(torch.arange(length) - 67).clamp_min(0)]
    q = topics[desired, None, :] + 0.20 * torch.randn(length, 16, 128, generator=g)
    v = torch.randn(length, 1, 128, generator=g)
    return [x.cuda() for x in (q, k, v)]


def sync_ms(fn, n=4):
    fn()
    torch.cuda.synchronize()
    times = []
    for _ in range(n):
        torch.cuda.synchronize()
        at = time.perf_counter()
        fn()
        torch.cuda.synchronize()
        times.append((time.perf_counter() - at) * 1000)
    return statistics.median(times)


def run_bank(name, fit_bank, eval_bank, weights_path):
    torch.manual_seed(60177)
    q0, k0, _ = fit_bank[0]
    b = Budget()
    trained = Indexer(q0.shape[1], k0.shape[1], q0.shape[-1], 16).cuda()
    random = Indexer(q0.shape[1], k0.shape[1], q0.shape[-1], 16).cuda()
    random.load_state_dict(trained.state_dict())
    opt = torch.optim.AdamW(trained.parameters(), lr=0.004)
    loss = []
    for step in range(144):
        q, k, _ = fit_bank[step % len(fit_bank)]
        pos = torch.randint(32, len(k), (16,), device=k.device)
        opt.zero_grad()
        l = distillation_loss(trained, q[pos], k, pos)
        l.backward()
        opt.step()
        loss.append(float(l.detach()))
    np.savez(
        weights_path,
        wq=trained.wq.weight.detach().cpu().numpy(),
        wk=trained.wk.weight.detach().cpu().numpy(),
    )
    rows = []
    with torch.no_grad():
        for q, k, v in eval_bank:
            length = len(k)
            pos = torch.tensor([length - 1 - i * 5 for i in range(8)], device=k.device)
            dist = teacher_distribution(q[pos], k, pos)
            target = dense_attention(q[pos], k, v, pos).float()
            for tag, index in [
                ("untrained", random),
                ("trained", trained),
                ("local", None),
                ("sinkLocal", None),
            ]:
                if index is not None:
                    cache = BucketCache(index, b)
                    cache.append(k)

                    def indices():
                        return [cache.indices(q[int(p)], int(p)) for p in pos.tolist()]

                    ids = indices()
                elif tag == "local":
                    ids = [
                        torch.arange(
                            max(0, int(p) + 1 - b.sinks - b.block - b.distant),
                            int(p) + 1,
                            device=k.device,
                        )
                        for p in pos
                    ]
                else:
                    ids = [
                        torch.cat(
                            [
                                torch.arange(min(b.sinks, int(p) + 1), device=k.device),
                                torch.arange(
                                    max(b.sinks, int(p) + 1 - b.block - b.distant),
                                    int(p) + 1,
                                    device=k.device,
                                ),
                            ]
                        )
                        for p in pos
                    ]
                # Use the exact same number of keys under local control.
                assert all(
                    len(ix) == min(int(p) + 1, b.sinks + b.block + b.distant)
                    and len(ix.unique()) == len(ix)
                    and int(ix.max()) <= int(p)
                    for ix, p in zip(ids, pos)
                )
                out = indexed_attention(q[pos], k, v, ids)
                kept = [float(dist[j][ix].sum()) for j, ix in enumerate(ids)]
                a = {
                    "arm": tag,
                    "tokens": length,
                    "queries": len(pos),
                    "keyBudget": len(ids[0]),
                    "teacherMass": statistics.mean(kept),
                    "relativeOutputL2": float(
                        (out - target).norm() / target.norm().clamp_min(1e-8)
                    ),
                }
                if tag == "trained":
                    p = int(pos[0])
                    c = BucketCache(index, b)
                    build = sync_ms(lambda: rebuild(index, b, k), 2)
                    # An appended clone must produce identical key indices for every split and prefix.
                    c.append(k[: length // 2 - 3])
                    c.append(k[length // 2 - 3 :])
                    assert all(
                        torch.equal(c.indices(q[int(i)], int(i)), ix)
                        for i, ix in zip(pos, ids)
                    )
                    prefix = BucketCache(index, b)
                    up = int(pos[-1])
                    prefix.append(k[: up + 1])
                    assert torch.equal(prefix.indices(q[up], up), ids[-1])
                    all_ids = [torch.arange(int(i) + 1, device=k.device) for i in pos]
                    err = float(
                        (indexed_attention(q[pos], k, v, all_ids) - target).abs().max()
                    )
                    assert torch.allclose(
                        indexed_attention(q[pos], k, v, all_ids),
                        target,
                        rtol=0.018,
                        atol=0.018,
                    )
                    a.update(
                        {
                            "exactFullMaxAbs": err,
                            "buildMs": build,
                            "denseOneQueryMs": sync_ms(
                                lambda: dense_attention(q[p : p + 1], k, v, pos[:1])
                            ),
                            "sparseOneQueryMs": sync_ms(
                                lambda: indexed_attention(
                                    q[p : p + 1], k, v, [cache.indices(q[p], p)]
                                )
                            ),
                        }
                    )
                rows.append(a)
    return {
        "name": name,
        "steps": len(loss),
        "fitSequences": len(fit_bank),
        "queriesPerUpdate": 16,
        "qkv": [q0.shape[1], k0.shape[1], q0.shape[-1]],
        "trainStartCE": statistics.mean(loss[:12]),
        "trainEndCE": statistics.mean(loss[-12:]),
        "rows": rows,
    }


def rebuild(index, b, k):
    c = BucketCache(index, b)
    c.append(k)
    return c


def talker_banks(path):
    from qwen_tts import Qwen3TTSModel
    from qwen_tts.core.models.modeling_qwen3_tts import apply_multimodal_rotary_pos_emb

    model = Qwen3TTSModel.from_pretrained(
        str(path), device_map="cuda:0", dtype=torch.bfloat16, attn_implementation="sdpa"
    ).model.talker.eval()
    layer = model.model.layers[7].self_attn
    captured = []

    def capture(m, args, kwargs):
        h = kwargs["hidden_states"] if "hidden_states" in kwargs else args[0]
        shape = (*h.shape[:-1], -1, m.head_dim)
        q = m.q_norm(m.q_proj(h).view(shape)).transpose(1, 2)
        k = m.k_norm(m.k_proj(h).view(shape)).transpose(1, 2)
        v = m.v_proj(h).view(shape).transpose(1, 2)
        cos, sin = kwargs["position_embeddings"]
        q, k = apply_multimodal_rotary_pos_emb(
            q,
            k,
            cos,
            sin,
            m.rope_scaling["mrope_section"],
            m.rope_scaling["interleaved"],
        )
        captured.append(tuple(t[0].transpose(0, 1).float().clone() for t in (q, k, v)))

    hook = layer.register_forward_pre_hook(capture, with_kwargs=True)
    lengths = [224] * 8 + [256, 512, 896]
    try:
        with torch.inference_mode():
            for i, length in enumerate(lengths):
                gen = torch.Generator().manual_seed(3081 + i * 997)
                # Synthetic codec-token streams with recurring and novel motifs; no reference voice.
                motifs = torch.randint(0, 2048, (13, 9), generator=gen)
                ids = (
                    motifs[torch.randint(0, 13, ((length + 8) // 9,), generator=gen)]
                    .flatten()[:length]
                    .cuda()[None, :]
                )
                emb = model.get_input_embeddings()(ids)
                model.model(inputs_embeds=emb, use_cache=False, return_dict=True)
    finally:
        hook.remove()
    # Inference tensors cannot enter a trainable projection until cloned outside inference mode.
    copied = [tuple(x.clone() for x in sequence) for sequence in captured]
    return copied[:8], copied[8:]


def main():
    p = argparse.ArgumentParser()
    p.add_argument("output", type=Path)
    p.add_argument("--model", type=Path)
    args = p.parse_args()
    if not torch.cuda.is_available():
        raise RuntimeError("study requires the booked edge CUDA device")
    torch.set_num_threads(1)
    result = {
        "torch": torch.__version__,
        "cuda": torch.version.cuda,
        "gpu": torch.cuda.get_device_name(0),
        "python": platform.python_version(),
        "source": {
            x: hashlib.sha256(Path(__file__).with_name(x).read_bytes()).hexdigest()
            for x in ("compare.py", "latent_attention.py")
        },
        "banks": [],
    }
    sources = [synthetic(725 + i, 256) for i in range(10)]
    result["banks"].append(
        run_bank(
            "synthetic Nemotron TP2 rank dimensions",
            sources,
            [synthetic(94131 + n, n) for n in (128, 512, 1536)],
            args.output / "synthetic-index.npz",
        )
    )
    with (args.output / "index-synthetic.json").open("x") as f:
        json.dump(result, f, allow_nan=False)
    if args.model:
        fit, held = talker_banks(args.model)
        result["banks"].append(
            run_bank(
                "actual frozen Qwen3-TTS attention block 7, synthetic codec input",
                fit,
                held,
                args.output / "talker-index.npz",
            )
        )
    result["peakAllocatedBytes"] = torch.cuda.max_memory_allocated()
    with (args.output / "index-results.json").open("x") as f:
        json.dump(result, f, allow_nan=False)
    for bank in result["banks"]:
        print(
            bank["name"],
            [(r["tokens"], r["arm"], round(r["teacherMass"], 4)) for r in bank["rows"]],
            flush=True,
        )


if __name__ == "__main__":
    main()
