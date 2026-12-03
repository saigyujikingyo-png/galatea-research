# coding=utf-8
# Galatea G6: pre-flight gate for the training environment; run it before a paid fine-tune.
#     python -B check_alignment_pretrained.py --model_path <base snapshot> --jsonl <train_with_codes.jsonl> --out gate.json
# then pass gate.json to sft_12hz.py --alignment_gate_json, which records it in the run receipt.
"""Does the inference alignment (sft_12hz.py --alignment inference) fit the pretrained base model far better than
the official 022e286b pairing, with the qwen-tts and transformers installed here?

Forward only, batch size 1, on the first --n utterances of a prepared JSONL (audio_codes from prepare_data.py),
batched by the G6 dataset.py collate (the official layout).  For both alignments it measures cross-entropy and
top-1 of codec group 0 (talker codec_head) and of the sub-codebooks (code predictor), utterance means:

  official   text without text_projection; logit p scored on label p+2 (labels are passed pre-shifted and the
             installed loss_function shifts again); sub-talker hidden from the frame's own position; lm_head[j]
             on group j+2.  Premise check: the trainer's own path, talker(..., labels=codec_0_labels[:, 1:]).loss
             and the loss forward_sub_talker_finetune returns, must equal these hand-computed pairings.
  inference  text through text_projection; logit p on label p+1; sub-talker hidden from the position that
             predicts the frame; lm_head[j] on group j+1.  This is what generate() does and what
             sft_12hz.py --alignment inference trains.

Exit 0 only if, for the inference alignment:
  group-0 CE < --max_ce_ratio (0.5) x official group-0 CE    and group-0 top-1 > --min_top1 (0.30)
  sub CE < --max_sub_ce_ratio (0.75) x official sub CE,  sub CE < --max_sub_ce (6.0),  sub top-1 > --min_sub_top1 (0.08)
Exit 1 if that gate fails.  Exit 2 if the premise check fails (the installed code no longer trains the official
pairing measured here: look before training) or if no utterance could be evaluated.

Reference (1.7B-Base fd4b2543, qwen-tts 0.1.1, transformers 4.57.3, CPU fp32, 26 utterances): group-0 CE
12.94 -> 1.12, top-1 0.1% -> 66.4%; sub-codebook CE 9.54 -> 4.51, top-1 0.148.  Wrong-but-unshifted sub-talker
pairings measured 7.07-7.38 (top-1 <= 0.043); chance is 7.625.  Memory: the model is loaded whole (1.7B in fp32
is about 7.7 GB on the chosen device), plus the speech tokenizer that qwen-tts loads with it.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time
from typing import Any, Dict, List

import torch
import torch.nn.functional as F

ALIGNMENTS = ("official", "inference")
CHECK_TOLERANCE = 1e-3  # relative to max(1, CE): the measured fp32 discrepancy was 2.9e-6
DEFAULT_THRESHOLDS = {
    "max_ce_ratio": 0.5,
    "min_top1": 0.30,
    "max_sub_ce_ratio": 0.75,
    "max_sub_ce": 6.0,
    "min_sub_top1": 0.08,
}


@torch.no_grad()
def evaluate_batch(model: Any, batch: Dict[str, Any], device: Any = "cpu") -> Dict[str, Dict[str, float]]:
    """Group-0 and sub-codebook CE and top-1 of one collated batch under both alignments."""
    b = {k: (v.to(device) if torch.is_tensor(v) else v) for k, v in batch.items()}
    talker = model.talker
    speaker_dtype = next(model.speaker_encoder.parameters()).dtype
    speaker_embedding = model.speaker_encoder(b["ref_mels"].to(speaker_dtype))
    text_raw = talker.model.text_embedding(b["input_ids"][:, :, 0])
    labels = b["codec_0_labels"][:, 1:]
    codes = b["codec_ids"][b["codec_mask"]]
    results = {}
    for name in ALIGNMENTS:
        official = name == "official"
        text = text_raw if official else talker.text_projection(text_raw)
        codec = talker.model.codec_embedding(b["input_ids"][:, :, 1]) * b["codec_embedding_mask"]
        codec[:, 6, :] = speaker_embedding.to(codec.dtype)
        embeddings = text * b["text_embedding_mask"] + codec
        for i in range(1, 16):
            embeddings = embeddings + talker.code_predictor.get_input_embeddings()[i - 1](b["codec_ids"][:, :, i]) * b["codec_mask"].unsqueeze(-1)
        # The official pass goes through the trainer's own path (labels=codec_0_labels[:, 1:]) for the premise check.
        out = talker(
            inputs_embeds=embeddings[:, :-1],
            attention_mask=b["attention_mask"][:, :-1],
            labels=labels if official else None,
            output_hidden_states=True,
        )
        logits = out.logits.float()
        hidden = out.hidden_states[0][-1]
        if official:
            g_logits, g_labels = logits[:, :-1], labels[:, 1:]  # logit p -> label p+2
            sub_hidden = hidden[b["codec_mask"][:, :-1]]  # the frame's own position
        else:
            g_logits, g_labels = logits, labels  # logit p -> label p+1
            sub_hidden = hidden[b["codec_mask"][:, 1:]]  # the position that predicts the frame
        valid = g_labels != -100
        g_logits, g_labels = g_logits[valid], g_labels[valid]
        sub_logits, runtime_sub_loss = talker.forward_sub_talker_finetune(codes, sub_hidden)
        sub_logits = sub_logits.float()
        if official:
            s_logits, s_labels = sub_logits[:, :-1], codes[:, 2:]  # lm_head[j] -> group j+2
        else:
            s_logits, s_labels = sub_logits, codes[:, 1:]  # lm_head[j] -> group j+1
        r = {
            "g0_ce": F.cross_entropy(g_logits, g_labels).item(),
            "g0_top1": (g_logits.argmax(-1) == g_labels).float().mean().item(),
            "g0_n": int(g_labels.numel()),
            "sub_ce": F.cross_entropy(s_logits.flatten(0, 1), s_labels.flatten()).item(),
            "sub_top1": (s_logits.argmax(-1) == s_labels).float().mean().item(),
            "sub_n": int(s_labels.numel()),
        }
        if official:  # the losses the official recipe optimises, as its own path computes them
            r["check_runtime_talker_loss"] = abs(out.loss.item() - r["g0_ce"])
            r["check_runtime_sub_loss"] = abs(runtime_sub_loss.item() - r["sub_ce"])
        results[name] = r
    return results


def summarise(per_utterance: List[Dict[str, Dict[str, float]]]) -> Dict[str, Any]:
    summary: Dict[str, Any] = {"n_utterances": len(per_utterance)}
    for name in ALIGNMENTS:
        rows = [u[name] for u in per_utterance]
        tokens = sum(r["g0_n"] for r in rows)
        s = {key: sum(r[key] for r in rows) / len(rows) for key in ("g0_ce", "g0_top1", "sub_ce", "sub_top1")}
        s["g0_ce_token_mean"] = sum(r["g0_ce"] * r["g0_n"] for r in rows) / max(1, tokens)
        s["g0_top1_token_mean"] = sum(r["g0_top1"] * r["g0_n"] for r in rows) / max(1, tokens)
        s["g0_tokens"] = tokens
        summary[name] = s
    summary["inference_wins_g0_ce"] = sum(u["inference"]["g0_ce"] < u["official"]["g0_ce"] for u in per_utterance)
    summary["max_check_runtime_talker_loss"] = max(u["official"]["check_runtime_talker_loss"] for u in per_utterance)
    summary["max_check_runtime_sub_loss"] = max(u["official"]["check_runtime_sub_loss"] for u in per_utterance)
    return summary


def gate(summary: Dict[str, Any], **thresholds: float) -> List[str]:
    """Reasons the gate fails (empty list = pass).  NaN never passes.  Thresholds default to DEFAULT_THRESHOLDS."""
    t = dict(DEFAULT_THRESHOLDS, **thresholds)
    off, inf = summary["official"], summary["inference"]
    failures = []
    if not inf["g0_ce"] < t["max_ce_ratio"] * off["g0_ce"]:
        failures.append("group-0 CE %.4f is not below %.2f x official %.4f" % (inf["g0_ce"], t["max_ce_ratio"], off["g0_ce"]))
    if not inf["g0_top1"] > t["min_top1"]:
        failures.append("group-0 top-1 %.4f is not above %.2f" % (inf["g0_top1"], t["min_top1"]))
    if not inf["sub_ce"] < t["max_sub_ce_ratio"] * off["sub_ce"]:
        failures.append("sub-codebook CE %.4f is not below %.2f x official %.4f" % (inf["sub_ce"], t["max_sub_ce_ratio"], off["sub_ce"]))
    if not inf["sub_ce"] < t["max_sub_ce"]:
        failures.append("sub-codebook CE %.4f is not below %.2f" % (inf["sub_ce"], t["max_sub_ce"]))
    if not inf["sub_top1"] > t["min_sub_top1"]:
        failures.append("sub-codebook top-1 %.4f is not above %.3f" % (inf["sub_top1"], t["min_sub_top1"]))
    return failures


def premise_failures(summary: Dict[str, Any]) -> List[str]:
    """Reasons the official pairing measured here is not what the installed code trains (empty = premise holds)."""
    tolerance = CHECK_TOLERANCE * max(1.0, summary["official"]["g0_ce"], summary["official"]["sub_ce"])
    failures = []
    for key, what in (("max_check_runtime_talker_loss", "talker"), ("max_check_runtime_sub_loss", "sub-talker")):
        if not summary[key] <= tolerance:
            failures.append("%s runtime loss differs from the hand-computed official pairing by %.3g (tolerance %.3g)"
                            % (what, summary[key], tolerance))
    return failures


def _jsonable(obj: Any) -> Any:
    """Strict JSON: non-finite floats become strings ("nan", "inf")."""
    if isinstance(obj, float):
        return obj if math.isfinite(obj) else repr(obj)
    if isinstance(obj, dict):
        return {k: _jsonable(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_jsonable(v) for v in obj]
    return obj


def main(argv: Any = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--model_path", required=True, help="local snapshot of the base model sft_12hz.py will load")
    ap.add_argument("--jsonl", required=True, help="prepared JSONL with audio_codes (prepare_data.py output)")
    ap.add_argument("--n", type=int, default=20, help="utterances to evaluate (first N lines with audio_codes)")
    ap.add_argument("--device", default="auto", help="auto, cpu, cuda or cuda:N")
    ap.add_argument("--dtype", choices=["fp32", "bf16"], default="fp32")
    ap.add_argument("--attn_implementation", default="sdpa")
    for name, value in DEFAULT_THRESHOLDS.items():
        ap.add_argument("--" + name, type=float, default=value)
    ap.add_argument("--threads", type=int, default=0, help="CPU threads (0 = torch default)")
    ap.add_argument("--out", default=None, help="write the verdict and per-utterance results as JSON")
    args = ap.parse_args(argv)
    thresholds = {name: getattr(args, name) for name in DEFAULT_THRESHOLDS}
    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
    if args.threads > 0:
        torch.set_num_threads(args.threads)
    here = os.path.dirname(os.path.abspath(__file__))
    if here not in sys.path:
        sys.path.insert(0, here)  # the G6 dataset.py and style_adapter.py next to this file
    from dataset import TTSDataset
    from qwen_tts.inference.qwen3_tts_model import Qwen3TTSModel
    from style_adapter import OK, ORIGIN
    from transformers import AutoConfig

    if args.device == "auto":
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        device = torch.device(args.device)
    dtype = torch.float32 if args.dtype == "fp32" else torch.bfloat16
    started = time.time()
    with open(args.jsonl, "r", encoding="utf-8") as f:
        lines = [json.loads(line) for line in f if line.strip()]
    lines = [line for line in lines if line.get("audio_codes")][: max(0, args.n)]
    if not lines:
        print("[G6] no utterance with audio_codes in %s" % args.jsonl, file=sys.stderr)
        return 2
    tts = Qwen3TTSModel.from_pretrained(
        args.model_path, torch_dtype=dtype, attn_implementation=args.attn_implementation, device_map=str(device)
    )
    model = tts.model.to(device).eval()
    config = AutoConfig.from_pretrained(args.model_path)
    dataset = TTSDataset(lines, tts.processor, config, styles=([ORIGIN] * len(lines), [OK] * len(lines)))
    per_utterance = []
    for i in range(len(lines)):
        r = evaluate_batch(model, dataset.collate_fn([dataset[i]]), device)
        per_utterance.append(r)
        print(
            "[%d/%d] group-0 CE official %.3f inference %.3f | top-1 %.3f %.3f | sub CE %.3f %.3f"
            % (i + 1, len(lines), r["official"]["g0_ce"], r["inference"]["g0_ce"], r["official"]["g0_top1"],
               r["inference"]["g0_top1"], r["official"]["sub_ce"], r["inference"]["sub_ce"]),
            flush=True,
        )
    summary = summarise(per_utterance)
    failures = gate(summary, **thresholds)
    premise = premise_failures(summary)
    if premise:
        verdict, code = "inconsistent_official_pairing", 2
    elif failures:
        verdict, code = "fail", 1
    else:
        verdict, code = "pass", 0
    off, inf = summary["official"], summary["inference"]
    print("alignment   group-0 CE  top-1   sub CE  sub top-1   (utterance means, n=%d)" % summary["n_utterances"])
    for name, s in (("official", off), ("inference", inf)):
        print("%-10s  %10.3f  %5.3f  %7.3f  %9.3f" % (name, s["g0_ce"], s["g0_top1"], s["sub_ce"], s["sub_top1"]))
    print("inference wins on %d/%d utterances; premise check %.2e / %.2e"
          % (summary["inference_wins_g0_ce"], summary["n_utterances"], summary["max_check_runtime_talker_loss"],
             summary["max_check_runtime_sub_loss"]))
    print("verdict: %s%s" % (verdict, "" if not (premise or failures) else " (" + "; ".join(premise + failures) + ")"))
    if args.out:
        try:
            import transformers

            versions = {"torch": torch.__version__, "transformers": transformers.__version__}
        except Exception:  # pragma: no cover - fakes in tests
            versions = {"torch": torch.__version__}
        report = {
            "verdict": verdict, "exit_code": code, "failures": failures, "premise_failures": premise,
            "thresholds": dict(thresholds, check_tolerance=CHECK_TOLERANCE),
            "model_path": os.path.abspath(args.model_path), "jsonl": os.path.abspath(args.jsonl),
            "device": str(device), "dtype": args.dtype, "attn_implementation": args.attn_implementation,
            "versions": versions, "seconds": round(time.time() - started, 1),
            "summary": summary, "per_utterance": per_utterance,
        }
        with open(args.out, "w", encoding="utf-8") as f:
            json.dump(_jsonable(report), f, indent=1, allow_nan=False)
            f.write("\n")
    return code


if __name__ == "__main__":
    sys.exit(main())
