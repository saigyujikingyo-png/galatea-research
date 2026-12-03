#!/usr/bin/env python3
"""Two-node data-parallel QLoRA on text-only multi-turn chat, official NVFP4 checkpoint (experiment 5).

Same engine as train_vl_qlora.py. Rows are {"messages": [...]} ending on an assistant turn. Each dialogue is one
sequence; the loss covers every assistant reply and its <|im_end|>. The chat template renders earlier assistant turns as
"<think></think>reply<|im_end|>", exactly what a thinking-off generation produces, so training matches serving.
With --sequential the file order is kept (rank r takes rows r, r+world, ...), so after S steps exactly the first
S x global-batch rows are consumed; together with --schedule constant, the adapters saved by --save-at-rows are the same
as separate runs on those prefixes (the dose curve comes from one run).
Experiment 12 (2026-11-04, make_sleep_trainer.py): --init-adapter, --lora-dropout and --neftune-alpha, all off by
default.
"""
import argparse
import datetime
import json
import math
import os
import random
import time

import torch
import torch.distributed as dist
from safetensors.torch import load_file

import tools_encode as TE  # experiment 10
from nvfp4_qlora import generate, lm_loss_sum, load_model, lora_parameters, save_lora

BASE = "nvidia/NVIDIA-Nemotron-3.5-Super-VL-120B-A12B-NVFP4"


def parse_args():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-dir", default="${MODELS}/nemotron35vl")
    ap.add_argument("--train-data", required=True)
    ap.add_argument("--eval-data", required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--lora-r", type=int, default=16)
    ap.add_argument("--lora-alpha", type=int, default=32)
    ap.add_argument("--lora-targets", default="", help="experiment 11: comma-separated LoRA module names; empty = nvfp4_qlora.DEFAULT_LORA_TARGETS")
    ap.add_argument("--lr", type=float, default=2e-4)
    ap.add_argument("--epochs", type=float, default=1.0)
    ap.add_argument("--micro-batch", type=int, default=4)
    ap.add_argument("--warmup", type=int, default=5)
    ap.add_argument("--schedule", choices=["cosine", "constant"], default="constant")
    ap.add_argument("--sequential", action="store_true", help="keep file order instead of shuffling")
    ap.add_argument("--save-at-rows", default="", help="comma-separated global row counts to save adapters at")
    ap.add_argument("--max-tokens", type=int, default=2048, help="longer dialogues are skipped and counted")
    ap.add_argument("--eval-gen", type=int, default=4)
    ap.add_argument("--max-new-tokens", type=int, default=160)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--init-adapter", default="", help="experiment 12: start from this saved adapter")
    ap.add_argument("--lora-dropout", type=float, default=0.0, help="experiment 12: LoRA dropout")
    ap.add_argument("--neftune-alpha", type=float, default=0.0, help="experiment 12: NEFTune noise while training")
    return ap.parse_args()


class JsonlChat:
    """Experiment 10 (2026-11-03): rows from make_steps.py, one assistant target per row, the record's tools rendered by
    the chat template (tools_encode.py). Rows longer than --max-tokens are skipped and counted."""

    def __init__(self, path, tok, max_tokens):
        self.tok = tok
        rows = [json.loads(line) for line in open(path, encoding="utf-8") if line.strip()]
        self.items, self.skipped = [], 0
        for row in rows:
            ids, labels = TE.encode_ids(tok, row)
            if len(ids) > max_tokens:
                self.skipped += 1
                continue
            self.items.append((row, (torch.tensor(ids), torch.tensor(labels))))

    def prompt_ids(self, i):
        prompt, _ = TE.encode_text(self.tok, self.items[i][0])
        return torch.tensor(self.tok(prompt, add_special_tokens=False)["input_ids"])

    def __len__(self):
        return len(self.items)


def init_from_adapter(model, d, r, alpha, log):
    """As train_chat_pref.py (experiment 17): every LoRA tensor must be in the file with the same shape."""
    cfg = json.load(open(os.path.join(d, "adapter_config.json")))
    assert (cfg["r"], cfg["lora_alpha"]) == (r, alpha), (cfg["r"], cfg["lora_alpha"], r, alpha)
    t = load_file(os.path.join(d, "adapter_model.safetensors"))
    named = lora_parameters(model)
    for n, p in named:
        key = f"base_model.model.{n}.weight"
        assert key in t and t[key].shape == p.shape, (key, tuple(t[key].shape) if key in t else None, tuple(p.shape))
        p.data.copy_(t[key].to(p.dtype))
    assert len(named) == len(t), f"adapter has {len(t)} tensors, the model {len(named)} LoRA parameters"
    log(f"[init] {len(named)} LoRA tensors from {d}")


def add_neftune(model, alpha):
    """NEFTune on the token embeddings, active only in training mode."""
    def hook(module, inputs, output):
        if not module.training:
            return output
        mag = alpha / math.sqrt(output.size(1) * output.size(2))
        return output + torch.empty_like(output).uniform_(-mag, mag)
    return model.language_model.model.embeddings.register_forward_hook(hook)


def collate(samples, pad_id):
    """Right-pad (safe without masks: every mixer is causal)."""
    width = max(x.numel() for x, _ in samples)
    ids = torch.full((len(samples), width), pad_id, dtype=torch.long)
    labels = torch.full((len(samples), width), -100, dtype=torch.long)
    for j, (x, y) in enumerate(samples):
        ids[j, : x.numel()] = x
        labels[j, : y.numel()] = y
    return ids, labels


def all_reduce_(t, world):
    if world > 1:
        dist.all_reduce(t)
    return t


@torch.no_grad()
def eval_loss(model, ds, rank, world, args, pad_id):
    model.eval()
    idx = list(range(rank, len(ds), world))
    loss_sum, n_tok = 0.0, 0
    for b in range(0, len(idx), args.micro_batch):
        ids, labels = collate([ds.items[i][1] for i in idx[b: b + args.micro_batch]], pad_id)
        loss, n = lm_loss_sum(model, ids.cuda(), labels.cuda(), None, checkpointing=False)
        loss_sum, n_tok = loss_sum + loss.item(), n_tok + n
    st = all_reduce_(torch.tensor([loss_sum, n_tok], device="cuda", dtype=torch.float64), world)
    model.train()
    return st[0].item() / max(st[1].item(), 1)


@torch.no_grad()
def samples(model, tok, ds, args):
    model.eval()
    out = []
    for i in range(min(args.eval_gen, len(ds))):
        gen = generate(model, ds.prompt_ids(i)[None].cuda(), None, max_new_tokens=args.max_new_tokens)
        out.append({"i": i, "last_user": ds.items[i][0]["messages"][-2]["content"],
                    "pred": tok.decode(gen, skip_special_tokens=True).strip()})
    model.train()
    return out


def main():
    args = parse_args()
    rank, world = int(os.environ.get("RANK", 0)), int(os.environ.get("WORLD_SIZE", 1))
    torch.cuda.set_device(int(os.environ.get("LOCAL_RANK", 0)))
    if world > 1:
        dist.init_process_group("nccl", timeout=datetime.timedelta(minutes=60))

    def log(*a):
        if rank == 0:
            print(f"[{time.strftime('%H:%M:%S')}]", *a, flush=True)

    torch.manual_seed(args.seed)
    t_start = time.time()
    model, proc = load_model(args.model_dir, "cuda", lora_r=args.lora_r, lora_alpha=args.lora_alpha,
                             lora_dropout=args.lora_dropout, log=log,
                             **({"lora_targets": tuple(args.lora_targets.split(","))} if args.lora_targets else {}))
    tok = proc.tokenizer
    pad_id = tok.pad_token_id
    if args.init_adapter:
        init_from_adapter(model, args.init_adapter, args.lora_r, args.lora_alpha, log)
    if args.neftune_alpha:
        add_neftune(model, args.neftune_alpha)
    log(f"[sleep] init {args.init_adapter or '-'} lora_dropout {args.lora_dropout} neftune {args.neftune_alpha}")
    named = lora_parameters(model)
    params = [p for _, p in named]
    if world > 1:
        for p in params:
            dist.broadcast(p.data, src=0)
    n_lora = sum(p.numel() for p in params)

    train, evals = JsonlChat(args.train_data, tok, args.max_tokens), JsonlChat(args.eval_data, tok, args.max_tokens)
    per_step = args.micro_batch * world
    if len(train) < per_step:  # an empty or tiny set would loop forever without a step
        raise SystemExit(f"[train] only {len(train)} training dialogues; one global batch needs {per_step}")
    total = max(1, int(len(train) // per_step * args.epochs))
    save_at = sorted(int(x) for x in args.save_at_rows.split(",") if x)
    assert all(r % per_step == 0 for r in save_at), "save points must be multiples of the global batch"
    opt = torch.optim.AdamW(params, lr=args.lr, betas=(0.9, 0.99), weight_decay=0.0, fused=True)
    if args.schedule == "constant":
        lam = lambda s: min(1.0, (s + 1) / args.warmup)  # noqa: E731
    else:
        lam = lambda s: min(1.0, (s + 1) / args.warmup) * (0.1 + 0.45 * (1 + math.cos(math.pi * min(s, total) / total)))  # noqa: E731
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lam)
    tokens = sum(int((y != -100).sum()) for _, (_, y) in train.items)
    log(f"[train] {len(train)} dialogues ({train.skipped} over {args.max_tokens} tokens skipped), {tokens} loss tokens, "
        f"{len(evals)} eval, global batch {per_step}, {total} steps, schedule {args.schedule}, "
        f"{'sequential' if args.sequential else 'shuffled'}, save at {save_at}; LoRA {n_lora / 1e6:.1f}M")
    metrics = {"world": world, "args": vars(args), "train_dialogues": len(train), "skipped": train.skipped,
               "loss_tokens": tokens, "load_s": round(time.time() - t_start, 1),
               "eval_loss_before": eval_loss(model, evals, rank, world, args, pad_id), "saves": []}
    log(f"[eval before] loss {metrics['eval_loss_before']:.4f}")

    def save(tag, rows):
        el = eval_loss(model, evals, rank, world, args, pad_id)
        if rank == 0:
            d = os.path.join(args.out_dir, tag)
            save_lora(model, d, args.lora_r, args.lora_alpha, BASE)  # rows go to metrics.json; vLLM parses the config
        metrics["saves"].append({"tag": tag, "rows": rows, "step": step, "eval_loss": el})
        log(f"[save {tag}] rows {rows} step {step} eval loss {el:.4f}")

    model.train()
    torch.cuda.reset_peak_memory_stats()
    step, epoch, history, t_train = 0, 0, [], time.time()
    while step < total:
        perm = list(range(len(train)))
        if not args.sequential:
            random.Random(args.seed + epoch).shuffle(perm)
        shard = perm[rank::world]
        for s0 in range(0, len(shard) - args.micro_batch + 1, args.micro_batch):
            if step >= total:
                break
            t0 = time.time()
            ids, labels = collate([train.items[i][1] for i in shard[s0: s0 + args.micro_batch]], pad_id)
            loss, n = lm_loss_sum(model, ids.cuda(), labels.cuda(), None)
            # Mean over this node's loss tokens; the cross-node average below weights both nodes equally.
            (loss / max(n, 1)).backward()
            torch.cuda.synchronize()
            t_c = time.time()
            if world > 1:
                grads = [p.grad for p in params]
                flat = torch._utils._flatten_dense_tensors(grads)
                dist.all_reduce(flat)
                flat.div_(world)
                for g, s in zip(grads, torch._utils._unflatten_dense_tensors(flat, grads)):
                    g.copy_(s)
                torch.cuda.synchronize()
            t_comm = time.time() - t_c
            gnorm = torch.nn.utils.clip_grad_norm_(params, 1.0).item()
            opt.step()
            sched.step()
            opt.zero_grad(set_to_none=True)
            step += 1
            dt = time.time() - t0
            st = all_reduce_(torch.tensor([loss.item(), n, ids.numel()], device="cuda", dtype=torch.float64), world)
            rec = {"step": step, "loss": st[0].item() / max(st[1].item(), 1), "lr": sched.get_last_lr()[0],
                   "grad_norm": gnorm, "step_s": dt, "allreduce_ms": t_comm * 1e3,
                   "tokens_per_s": st[2].item() / dt, "peak_gb": torch.cuda.max_memory_allocated() / 1e9}
            history.append(rec)
            if step % 10 == 0 or step == 1:
                log(f"[train] step {step}/{total} loss {rec['loss']:.4f} lr {rec['lr']:.2e} gnorm {gnorm:.3f} "
                    f"{dt:.1f}s/step {rec['tokens_per_s']:.0f} tok/s global, peak {rec['peak_gb']:.1f} GB")
            if step * per_step in save_at:
                save(f"at-{step * per_step}", step * per_step)
        epoch += 1
    train_s = time.time() - t_train

    if world > 1:
        flat = torch._utils._flatten_dense_tensors([p.data for p in params])
        ref = flat.clone()
        dist.broadcast(ref, src=0)
        diff = torch.tensor([(flat - ref).abs().max().item()], device="cuda")
        dist.all_reduce(diff, op=dist.ReduceOp.MAX)
        metrics["max_param_diff_across_nodes"] = diff.item()
        log(f"[dist] max |LoRA param difference| across nodes = {diff.item():.3g}")

    metrics["eval_loss_after"] = eval_loss(model, evals, rank, world, args, pad_id)
    if rank == 0:
        metrics["samples"] = samples(model, tok, evals, args)
    tail = history[2:] or history
    metrics["train"] = {"steps": step, "train_s": round(train_s, 1),
                        "mean_step_s": sum(h["step_s"] for h in tail) / len(tail),
                        "mean_tokens_per_s": sum(h["tokens_per_s"] for h in tail) / len(tail),
                        "peak_gb": max(h["peak_gb"] for h in history),
                        "first_loss": history[0]["loss"], "last_loss": history[-1]["loss"]}
    metrics["history"] = history
    if rank == 0:
        save_lora(model, args.out_dir, args.lora_r, args.lora_alpha, BASE)
        metrics["final_rows"] = step * per_step
        json.dump(metrics, open(os.path.join(args.out_dir, "metrics.json"), "w"), indent=2, ensure_ascii=False)
        log(f"[done] eval loss {metrics['eval_loss_before']:.4f} -> {metrics['eval_loss_after']:.4f}; "
            f"train {train_s / 60:.1f} min, total {(time.time() - t_start) / 60:.1f} min")
    if world > 1:
        dist.barrier()
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
