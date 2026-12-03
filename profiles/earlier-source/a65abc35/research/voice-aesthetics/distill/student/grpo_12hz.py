# coding=utf-8
# Galatea reading RL (../RL-READING.zh-CN.md): online GRPO with LoRA for the G6 student after SFT-2. An extra
# checkpoint next to SFT-2; it replaces SFT-2 only if it passes the gates and wins the blind A/B (RL-READING 6).
"""Online GRPO for a G6 checkpoint (sft_12hz.py, --alignment inference) on reading prompts.

Policy and reference.  The SFT-2 checkpoint loads once, in bf16 (the deployed precision), frozen.  LoRA adapters
(--lora_r, --lora_alpha; B starts at zero) wrap the talker's decoder projections (q, k, v, o, gate, up, down); the code
predictor, the embeddings (row 3000 = the speaker), text_projection, codec_head and the style adapter stay frozen, so
timbre rendering is untouched and only how the talker reads the text can move.  The reference is the same model with
the adapters switched off: no second copy, and at step 0 policy and reference agree bit for bit.

Sampling is the deployment's: Qwen3TTSModel.generate_custom_voice's path (generate_defaults merged as
_merge_generate_kwargs does; language Auto, non-streaming, the speaker row, style at the origin, whose offset is exactly
zero).  Log-probabilities are computed for exactly that sampling distribution, so the update is on-policy: per frame
the codec-0 logits go through the same logits processors as transformers' generate() (repetition penalty over the
codec-0 tokens already generated, suppressed special tokens, no end before min_new_tokens, temperature, top-k, top-p)
and the sub-codebook logits through the sub-talker's (temperature, top-k, top-p).  A sampled token outside the
recomputed top-k set (bf16 rounding) is kept in the support and counted (coverage in the receipt; the smoke gates on it).

Forward: sft_12hz.py's # G6-ALIGN forward (inference alignment), mirrored in g6_forward (sft_12hz.py keeps it inline in
train() and stays untouched; dpo_12hz.py on its branch mirrors the same lines).  Slot 6 = row 3000 + style(origin).

Objective per step (B prompts x K takes, one optimizer step, so every take is from the current policy):
  advantages  Dr. GRPO: reward minus the group mean (rl_reward.group_advantages); groups whose rewards are all equal
              carry no gradient and are left out of the token count.
  pg          -sum_i A_i * sum_t log pi(y_it) / (codec-0 tokens of the groups with signal), codec-0 tokens and the end
              token only (pronunciation, pacing and length live in codec 0; --pg_sub_weight adds the sub-codebooks).
  kl          beta * mean over codec-0 tokens of k3 = exp(ref - pol) - (ref - pol) - 1, plus --sub_kl_weight times the
              same over the sub-codebook tokens (keeps the acoustic detail of every take near SFT-2).
  rft         --rft_weight * mean negative log-likelihood of accepted hint takes under the ORIGINAL text: takes read
              from a hint text (an unambiguous homophone for a polyphone, kana for a Japanese word the reference reads
              in Chinese), scored against the hint and the original text (the fewer edits count), kept only if every
              guard passes, every polyphone target is right
              and it has at most HINT_EDITS (1) edits.  This is how a reading the policy never samples can still be
              learnt (GRPO alone cannot raise a reading it never draws).

Prompts (rl_prompts.py): train prompts are drawn without replacement, HARD_SHARE of each step from those where the
reference pre-pass found a fault (a take with errors, a wrong polyphone or a failed guard), the rest from the others;
hint takes go to prompts where no reference take had every polyphone target right, or (ja) every take had errors.

Evaluation every --eval_every steps on the held-out prompts (fixed seeds, adapters on), and stop rules (RL-READING 5.4):
  S1 SPK      eval median SPK-01 below step 0's by more than 0.01
  S2 pace     eval median rate ratio (units per speech second over step 0's, per prompt) outside 0.95-1.05
  S3 drift    mean codec-0 KL over the last 10 steps above --kl_stop
  S4 regress  eval pooled error rate (lang_gate's pooling) above step 0's by more than 0.005 at two evaluations in a row
  S5 no gain  after --no_gain_steps, the eval score (-pooled rate + W_POLY * polyphone accuracy) not up by 0.01
Hard prompts and hint triggers count a reference take as faulty from HARD_EDITS (2) edits up: one edit is mostly
recogniser noise (RL-READING 4.1).
  S6 budget   wall clock above --budget_min
The best evaluation that passes S1 and S2 is merged and saved (checkpoint-rl-step-<k>): the init checkpoint's files
with model.safetensors (bf16, merged), model.fp32.safetensors (merged in FP32: from the init checkpoint's FP32 master
when its sidecar binds one, else its bf16 weights upcast), the style sidecar re-bound, and the LoRA adapter beside
(rl_lora.safetensors + rl_lora.json).  The receipt records how many bf16 weights the merge changed.

Refusals before any model load, each written to rl_run_receipt.json with its exit code: prompts not matching their
manifest or without train or eval prompts (30); the checkpoint not matching its style sidecar or not inference-aligned
(31); an output folder that already holds a run (32, left alone).  Later: non-finite loss (4) or gradient (23); a
scoring worker failure (33).

usage (from distill/student, the student environment; see ../cloud/chain-sft2.sh stage rl):
  python grpo_12hz.py --init_model_path SFT2_CKPT --prompts PROMPTS.jsonl --output_model_path OUT
         --whisper DIR --paraformer DIR --step_source DIR --step_python PY --onnx campplus.onnx --reference MASTER.wav
         --dsp_python PY --ja_terms ja_terms.json [design values below]
"""
import argparse
import hashlib
import json
import logging
import math
import os
import random
import shutil
import statistics
import sys
import time

import torch
import torch.nn.functional as F
from torch import nn

HERE = os.path.dirname(os.path.abspath(__file__))
RUN_DIR = os.path.join(os.path.dirname(HERE), "run")
if RUN_DIR not in sys.path:
    sys.path.insert(0, RUN_DIR)

import rl_reward  # noqa: E402
from dataset import TTSDataset  # noqa: E402
from transformers import AutoConfig  # noqa: E402
from style_infer import verify_speaker_row  # noqa: E402
from style_adapter import (  # noqa: E402
    ADAPTER_SIDECAR,
    ADAPTER_WEIGHTS,
    CHECKPOINT_FILE,
    CHECKPOINT_FP32_FILE,
    EXIT_NONFINITE_LOSS,
    ORIGIN,
    SPEAKER_ROW,
    SPEAKER_SLOT,
    load_style_adapter,
    row_sha256_by_dtype,
    save_style_adapter,
    sha256_file,
    verify_checkpoint,
)

LOG = logging.getLogger("g6.style.grpo")

RECEIPT_SCHEMA = "galatea.voice.rl_run_receipt.v1"
RECEIPT_FILE = "rl_run_receipt.json"
PROMPTS_SCHEMA = "galatea.voice-distill.rl-prompts/1"
CHECKPOINT_PREFIX = "checkpoint-rl-step-"
LORA_FILE, LORA_SIDECAR = "rl_lora.safetensors", "rl_lora.json"
SOURCES = ("grpo_12hz.py", "sft_12hz.py", "dataset.py", "style_adapter.py", "style_infer.py")
EMOTION_FILES = ("emotion_adapter.json", "emotion_adapter.safetensors")
NUM_CODE_GROUPS = 16
LANGS = ("zh", "zh-en", "en", "ja")

# design values (RL-READING 5): the smoke on the edge may move them before the run, never during it
K, PROMPTS_PER_STEP, LR, BETA, SUB_KL_WEIGHT, RFT_WEIGHT = 8, 16, 2e-5, 0.02, 0.3, 0.2
LORA_R, LORA_ALPHA = 16, 32
LORA_TARGETS = ("q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj")
HARD_SHARE, HINT_TAKES, HINT_EDITS, REF_TAKES, HARD_EDITS = 0.75, 2, 1, 4, 2
MAX_STEPS, EVAL_EVERY, KL_STOP, NO_GAIN_STEPS = 300, 25, 0.05, 150
SPK_DROP, PACE_BAND, TER_REGRESS, GAIN_MIN = 0.01, (0.95, 1.05), 0.005, 0.01

EXIT_NONFINITE_GRAD = 23
EXIT_PROMPTS = 30
EXIT_CHECKPOINT = 31
EXIT_OUTPUT_EXISTS = 32
EXIT_WORKER = 33
EXIT_ERROR = 34


def design_values():
    return {"k": K, "prompts_per_step": PROMPTS_PER_STEP, "lr": LR, "beta": BETA, "sub_kl_weight": SUB_KL_WEIGHT,
            "rft_weight": RFT_WEIGHT, "lora_r": LORA_R, "lora_alpha": LORA_ALPHA, "lora_targets": list(LORA_TARGETS),
            "hard_share": HARD_SHARE, "hint_takes": HINT_TAKES, "hint_edits": HINT_EDITS, "ref_takes": REF_TAKES, "hard_edits": HARD_EDITS,
            "max_steps": MAX_STEPS, "eval_every": EVAL_EVERY, "kl_stop": KL_STOP, "no_gain_steps": NO_GAIN_STEPS,
            "stop": {"spk_drop": SPK_DROP, "pace_band": list(PACE_BAND), "ter_regress": TER_REGRESS, "gain_min": GAIN_MIN}}


# --------------------------------------------------------------------------- receipt


def _finite(value):
    if isinstance(value, float) and not math.isfinite(value):
        return repr(value)
    return value


class Receipt:
    def __init__(self, path, args):
        self.path = path
        self.data = {"schema": RECEIPT_SCHEMA, "outcome": "running", "exit_code": None, "message": None,
                     "args": dict(args), "design_values": design_values(), "torch_version": torch.__version__,
                     "source_sha256": source_sha256(), "prompts": None, "init": None, "models": None, "scorer": None,
                     "sampler": None, "prepass": None, "steps": [], "evals": [], "stop": None, "checkpoint": None,
                     "warnings": []}

    def __getitem__(self, key):
        return self.data[key]

    def __setitem__(self, key, value):
        self.data[key] = value

    def write(self):
        os.makedirs(os.path.dirname(os.path.abspath(self.path)), exist_ok=True)
        tmp = self.path + ".tmp"
        with open(tmp, "w", encoding="utf-8") as f:
            json.dump(self.data, f, indent=1, ensure_ascii=False)
            f.write("\n")
        os.replace(tmp, self.path)

    def abort(self, outcome, exit_code, message, **failure):
        self.data.update(outcome=outcome, exit_code=int(exit_code), message=message,
                         failure={k: _finite(v) for k, v in failure.items()} or None)
        self.write()
        LOG.error("[RL] %s (exit %d; receipt %s)", message, int(exit_code), self.path)
        raise SystemExit(int(exit_code))


def source_sha256(directory=None):
    directory = directory or HERE
    out = {n: sha256_file(os.path.join(directory, n)) for n in SOURCES if os.path.isfile(os.path.join(directory, n))}
    for n in ("rl_reward.py", "rl_worker.py", "rl_prompts.py"):
        p = os.path.join(RUN_DIR, n)
        if os.path.isfile(p):
            out[n] = sha256_file(p)
    return out


# --------------------------------------------------------------------------- LoRA


class LoRALinear(nn.Module):
    """y = base(x) + (x A^T B^T) * alpha / r; base frozen, A, B in fp32 (A seeded, B zero), switchable."""

    def __init__(self, base, r, alpha, generator):
        super().__init__()
        self.base = base
        for p in self.base.parameters():
            p.requires_grad_(False)
        self.r, self.alpha, self.scale = int(r), float(alpha), float(alpha) / float(r)
        self.lora_A = nn.Parameter(torch.empty(r, base.in_features, dtype=torch.float32, device=base.weight.device))
        self.lora_B = nn.Parameter(torch.zeros(base.out_features, r, dtype=torch.float32, device=base.weight.device))
        bound = 1.0 / math.sqrt(base.in_features)
        with torch.no_grad():
            self.lora_A.copy_((torch.rand(r, base.in_features, generator=generator) * 2 - 1) * bound)
        self.enabled = True

    @property
    def weight(self):  # for code that reads .weight (dtype, device)
        return self.base.weight

    @property
    def in_features(self):
        return self.base.in_features

    @property
    def out_features(self):
        return self.base.out_features

    def forward(self, x):
        y = self.base(x)
        if not self.enabled:
            return y
        # fp32 adapter: without autocast (generation in bf16) the input is upcast here; under autocast F.linear casts
        z = F.linear(F.linear(x.to(self.lora_A.dtype), self.lora_A), self.lora_B)
        return y + (z * self.scale).to(y.dtype)

    def delta(self):
        return (self.lora_B.detach().float() @ self.lora_A.detach().float()) * self.scale


def inject_lora(model, targets=LORA_TARGETS, r=LORA_R, alpha=LORA_ALPHA, seed=0):
    """Wrap the talker decoder's target projections. Returns {qualified name of the base linear: LoRALinear}."""
    gen = torch.Generator().manual_seed(int(seed))
    out = {}
    layers = model.talker.model.layers
    for li, layer in enumerate(layers):
        parents = [(n, m) for n, m in layer.named_modules() if not isinstance(m, LoRALinear)]
        for parent_name, parent in parents:
            for child_name, child in list(parent.named_children()):
                if child_name in targets and type(child) is nn.Linear:
                    wrapped = LoRALinear(child, r, alpha, gen)
                    setattr(parent, child_name, wrapped)
                    q = ".".join(x for x in ("talker.model.layers", str(li), parent_name, child_name) if x)
                    out[q] = wrapped
    if not out:
        raise ValueError("no LoRA target found in talker.model.layers (targets %s)" % (list(targets),))
    return out


def set_lora(mods, enabled):
    for m in mods.values():
        m.enabled = bool(enabled)


def lora_state(mods):
    st = {}
    for q, m in mods.items():   # clone: on CPU .to() would hand back the live parameter
        st[q + ".lora_A"] = m.lora_A.detach().to("cpu", torch.float32).clone().contiguous()
        st[q + ".lora_B"] = m.lora_B.detach().to("cpu", torch.float32).clone().contiguous()
    return st


def load_lora_state(mods, state):
    for q, m in mods.items():
        with torch.no_grad():
            m.lora_A.copy_(state[q + ".lora_A"])
            m.lora_B.copy_(state[q + ".lora_B"])


def merged_state(base_state, mods, lora_st=None):
    """FP32 state dict of the merged model: base_state (name -> tensor, FP32) plus each adapter's delta on its
    '<name>.weight'. lora_st (from lora_state) overrides the live adapters (the best evaluation's)."""
    out = {k: v.detach().to("cpu", torch.float32).clone() for k, v in base_state.items()}
    for q, m in mods.items():
        if lora_st is not None:
            d = (lora_st[q + ".lora_B"] @ lora_st[q + ".lora_A"]) * m.scale
        else:
            d = m.delta().to("cpu")
        key = q + ".weight"
        if key not in out:
            raise KeyError("merge target %s not in the base state" % key)
        out[key] += d
    return out


# --------------------------------------------------------------------------- the deployment's sampling distribution


def sampler_config(tts, max_new_tokens=None):
    """The generate() settings of generate_custom_voice for this checkpoint (generate_defaults merged with the hard
    defaults exactly as Qwen3TTSModel._merge_generate_kwargs), plus what Qwen3TTSForConditionalGeneration.generate adds:
    min_new_tokens 2, the end token, and the suppressed special tokens."""
    kw = tts._merge_generate_kwargs(max_new_tokens=max_new_tokens) if hasattr(tts, "_merge_generate_kwargs") else {}
    tc = tts.model.config.talker_config
    vocab = int(tc.vocab_size)
    eos = int(tc.codec_eos_token_id)
    cfg = {"do_sample": bool(kw.get("do_sample", True)), "temperature": float(kw.get("temperature", 0.9)),
           "top_k": int(kw.get("top_k", 50)), "top_p": float(kw.get("top_p", 1.0)),
           "repetition_penalty": float(kw.get("repetition_penalty", 1.05)), "min_new_tokens": 2,
           "sub_do_sample": bool(kw.get("subtalker_dosample", True)),
           "sub_temperature": float(kw.get("subtalker_temperature", 0.9)), "sub_top_k": int(kw.get("subtalker_top_k", 50)),
           "sub_top_p": float(kw.get("subtalker_top_p", 1.0)),
           "max_new_tokens": int(max_new_tokens or kw.get("max_new_tokens", 2048)),
           "eos": eos, "vocab": vocab, "suppress": [vocab - 1024, vocab]}
    if not (cfg["do_sample"] and cfg["sub_do_sample"]):
        raise ValueError("the deployment samples (do_sample); greedy decoding has no policy gradient")
    return cfg


def _keep_mask(scores, top_k, top_p, labels):
    """transformers' TopK then TopP warpers (ties at the k-th value kept), with the sampled label always kept."""
    keep = torch.ones_like(scores, dtype=torch.bool)
    if top_k and 0 < top_k < scores.shape[-1]:
        kth = torch.topk(scores, top_k, dim=-1).values[..., -1:]
        keep &= scores >= kth
    if top_p < 1.0:
        masked = scores.masked_fill(~keep, float("-inf"))
        sorted_logits, sorted_idx = torch.sort(masked, descending=False, dim=-1)
        cum = sorted_logits.softmax(dim=-1).cumsum(dim=-1)
        remove_sorted = cum <= (1 - top_p)
        remove_sorted[..., -1:] = False
        remove = remove_sorted.scatter(-1, sorted_idx, remove_sorted)
        keep &= ~remove
    lab = F.one_hot(labels.clamp_min(0), scores.shape[-1]).bool()
    outside = ~(keep.gather(-1, labels.clamp_min(0).unsqueeze(-1)).squeeze(-1))
    return keep | lab, outside


def codec0_logprobs(logits, labels, cfg):
    """Per-position log-probability of codec-0 labels under the deployment's processors. logits (b, t, V) for the
    positions that predict labels (b, t); labels -100 where none. Repetition penalty over the codec-0 labels already
    generated in that row (the frames before, in label order). Returns (logp (b, t) with 0 where no label, outside
    (b, t) bool: label not in the recomputed top-k/top-p set)."""
    scores = logits.float()
    b, t, v = scores.shape
    valid = labels != -100
    logp = torch.zeros(b, t, dtype=torch.float32, device=scores.device)
    outside = torch.zeros(b, t, dtype=torch.bool, device=scores.device)
    lo, hi = cfg["suppress"]
    eos = cfg["eos"]
    for i in range(b):
        pos = valid[i].nonzero(as_tuple=True)[0]
        if pos.numel() == 0:
            continue
        s = scores[i, pos].clone()                                      # (n, V) in generation order
        lab = labels[i, pos]
        p = cfg["repetition_penalty"]
        if p != 1.0 and pos.numel() > 1:
            prev = F.one_hot(lab[:-1].clamp(0, v - 1), v).cumsum(dim=0) > 0  # tokens generated before step j+1
            seen = torch.cat([torch.zeros(1, v, dtype=torch.bool, device=s.device), prev], dim=0)
            pen = torch.where(s < 0, s * p, s / p)
            s = torch.where(seen, pen, s)
        sup = torch.zeros(v, dtype=torch.bool, device=s.device)
        sup[lo:hi] = True
        sup[eos] = False
        s = s.masked_fill(sup.unsqueeze(0), float("-inf"))
        n_min = min(cfg["min_new_tokens"], s.shape[0])
        if n_min > 0:
            s[:n_min, eos] = float("-inf")
        s = s / cfg["temperature"]
        keep, out = _keep_mask(s, cfg["top_k"], cfg["top_p"], lab)
        s = s.masked_fill(~keep, float("-inf"))
        lp = torch.log_softmax(s, dim=-1).gather(-1, lab.unsqueeze(-1)).squeeze(-1)
        logp[i, pos] = lp
        outside[i, pos] = out
    return logp, outside


def sub_logprobs(sub_logits, sub_targets, cfg):
    """Sub-codebook targets (n_frames, 15) under the sub-talker's temperature, top-k and top-p."""
    s = sub_logits.float() / cfg["sub_temperature"]
    keep, outside = _keep_mask(s, cfg["sub_top_k"], cfg["sub_top_p"], sub_targets)
    s = s.masked_fill(~keep, float("-inf"))
    return torch.log_softmax(s, dim=-1).gather(-1, sub_targets.unsqueeze(-1)).squeeze(-1), outside


# --------------------------------------------------------------------------- the G6-ALIGN forward


def g6_forward(model, batch, speaker_embedding, style_embedding, use_autocast):
    """sft_12hz.py's inference-alignment forward (# G6-ALIGN lines of its step), mirrored line for line.
    Returns (talker logits, codec_0_labels[:, 1:], sub-talker logits, sub-talker targets, codec_mask)."""
    input_ids = batch['input_ids']
    codec_ids = batch['codec_ids']
    text_embedding_mask = batch['text_embedding_mask']
    codec_embedding_mask = batch['codec_embedding_mask']
    attention_mask = batch['attention_mask']
    codec_0_labels = batch['codec_0_labels']
    codec_mask = batch['codec_mask']
    with torch.autocast(device_type=model.device.type, dtype=torch.bfloat16, enabled=use_autocast):
        input_text_ids = input_ids[:, :, 0]
        input_codec_ids = input_ids[:, :, 1]
        input_text_embedding = model.talker.text_projection(model.talker.model.text_embedding(input_text_ids)) * text_embedding_mask
        input_codec_embedding = model.talker.model.codec_embedding(input_codec_ids) * codec_embedding_mask
        input_codec_embedding[:, SPEAKER_SLOT, :] = speaker_embedding.to(input_codec_embedding.dtype) + style_embedding.to(input_codec_embedding.dtype)
        input_embeddings = input_text_embedding + input_codec_embedding
        for i in range(1, NUM_CODE_GROUPS):
            codec_i_embedding = model.talker.code_predictor.get_input_embeddings()[i - 1](codec_ids[:, :, i])
            codec_i_embedding = codec_i_embedding * codec_mask.unsqueeze(-1)
            input_embeddings = input_embeddings + codec_i_embedding
        outputs = model.talker(
            inputs_embeds=input_embeddings[:, :-1, :],
            attention_mask=attention_mask[:, :-1],
            labels=None,
            output_hidden_states=True
        )
        hidden_states = outputs.hidden_states[0][-1]
        talker_hidden_states = hidden_states[codec_mask[:, 1:]]
        talker_codec_ids = codec_ids[codec_mask]
        sub_talker_logits = sub_talker_logits_of(model.talker, talker_codec_ids, talker_hidden_states)
    return outputs.logits, codec_0_labels[:, 1:], sub_talker_logits, talker_codec_ids[:, 1:], codec_mask


def sub_talker_logits_of(talker, codec_ids, talker_hidden_states):
    """talker.forward_sub_talker_finetune's logits without its loss (labels=None: the cross-entropy over every frame's
    15 groups only costs memory here; the edge smoke ran out of memory in it): the same input layout, line for line."""
    embeds = [talker_hidden_states.unsqueeze(1)]
    for i in range(talker.config.num_code_groups - 1):
        if i == 0:
            embeds.append(talker.get_input_embeddings()(codec_ids[:, :1]))
        else:
            embeds.append(talker.code_predictor.get_input_embeddings()[i - 1](codec_ids[:, i:i + 1]))
    return talker.code_predictor.forward_finetune(inputs_embeds=torch.cat(embeds, dim=1), labels=None).logits


DUMMY_REF = None


def take_items(texts, codes):
    """TTSDataset lines for takes: the scored text and the sampled codes; the reference audio is a 0.1 s silence
    (the speaker comes from row 3000, never from the reference mel)."""
    import numpy as np
    global DUMMY_REF
    if DUMMY_REF is None:
        DUMMY_REF = (np.zeros(2400, dtype=np.float32), 24000)
    def codes_of(c):    # a list of frames; a take without frames stays a (0, 16) tensor so the layout keeps its shape
        if torch.is_tensor(c):
            return c.tolist() if c.shape[0] else c.reshape(0, NUM_CODE_GROUPS).to(torch.long)
        return c
    return [{"audio": None, "text": t, "audio_codes": codes_of(c), "ref_audio": DUMMY_REF, "style": list(ORIGIN)}
            for t, c in zip(texts, codes)]


def take_logprobs(model, dataset, items, capped, speaker_row, style_zero, cfg, use_autocast, device):
    """Log-probabilities of takes under the current switch state of the adapters. Returns dict with main (b, t) logp,
    main_mask (b, t), sub (n_frames, 15) logp, frame_rows (n_frames,), outside counts."""
    batch = dataset.collate_fn([dataset[i] for i in range(len(items))])
    batch = {k: (v.to(device) if torch.is_tensor(v) else v) for k, v in batch.items()}
    labels_full = batch["codec_0_labels"]
    for i, cap in enumerate(capped):     # a capped take never generated its end token: no end label
        if cap:
            last = (labels_full[i] != -100).nonzero(as_tuple=True)[0]
            if last.numel():
                labels_full[i, last[-1]] = -100
    b = len(items)
    spk = speaker_row.unsqueeze(0).expand(b, -1)
    sty = style_zero.unsqueeze(0).expand(b, -1)
    logits, labels, sub_logits, sub_targets, codec_mask = g6_forward(model, batch, spk, sty, use_autocast)
    main, out0 = codec0_logprobs(logits, labels, cfg)
    sub, out1 = sub_logprobs(sub_logits, sub_targets, cfg)
    return {"main": main, "mask": labels != -100, "sub": sub, "frame_rows": codec_mask.nonzero(as_tuple=True)[0],
            "outside_main": int(out0[labels != -100].sum()), "outside_sub": int(out1.sum()),
            "n_main": int((labels != -100).sum()), "n_sub": int(sub.numel())}


# --------------------------------------------------------------------------- sampling and decoding (real model)


class DeploySampler:
    """generate_custom_voice's path, returning codes: one model.generate() per chunk of texts, language Auto,
    non-streaming, the checkpoint's speaker; the style offset at the origin is exactly zero, so row 3000 is used as is."""

    def __init__(self, tts, speaker, cfg, chunk=32):
        self.tts, self.speaker, self.cfg, self.chunk = tts, speaker, cfg, chunk

    def sample(self, texts, seed):
        tts, cfg = self.tts, self.cfg
        out = []
        torch.manual_seed(seed)
        for s in range(0, len(texts), self.chunk):
            part = texts[s:s + self.chunk]
            input_ids = tts._tokenize_texts([tts._build_assistant_text(t) for t in part])
            with torch.no_grad():
                codes, _ = tts.model.generate(
                    input_ids=input_ids, instruct_ids=[None] * len(part), languages=["Auto"] * len(part),
                    speakers=[self.speaker] * len(part), non_streaming_mode=True, max_new_tokens=cfg["max_new_tokens"],
                    do_sample=True, top_k=cfg["top_k"], top_p=cfg["top_p"], temperature=cfg["temperature"],
                    subtalker_dosample=True, subtalker_top_k=cfg["sub_top_k"], subtalker_top_p=cfg["sub_top_p"],
                    subtalker_temperature=cfg["sub_temperature"], repetition_penalty=cfg["repetition_penalty"])
            for c in codes:
                c = c.detach().to("cpu")
                # generate() completes a frame one step after sampling its codec-0 token, so a take that hit the
                # cap returns max_new_tokens - 1 frames (an end token sampled exactly there is taken as capped too)
                out.append((c, int(c.shape[0]) >= cfg["max_new_tokens"] - 1))
        return out

    def decode(self, codes):
        """Codes to waveforms in chunks of the generation chunk (one padded batch of a whole step's ~160 takes could
        run the card out of memory)."""
        out, sr = [], None
        for s in range(0, len(codes), self.chunk):
            wavs, sr = self.tts.model.speech_tokenizer.decode(
                [{"audio_codes": c.to(self.tts.model.device)} for c in codes[s:s + self.chunk]])
            out += [w for w in wavs]
        return out, sr


# --------------------------------------------------------------------------- prompts


def read_jsonl(path):
    with open(path, "r", encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def check_prompts(path, manifest_path=None):
    rows = read_jsonl(path)
    digest = sha256_file(path)
    man = {}
    if manifest_path:
        with open(manifest_path, "r", encoding="utf-8") as f:
            man = json.load(f)
        if man.get("schema") != PROMPTS_SCHEMA or (man.get("outputs_sha256") or {}).get(os.path.basename(path)) != digest:
            raise ValueError("the prompts file is not the one its manifest lists")
    ids = [r.get("id") for r in rows]
    if len(set(ids)) != len(ids) or any(not isinstance(i, str) for i in ids):
        raise ValueError("prompt ids must be unique strings")
    bad = [r["id"] for r in rows if r.get("lang") not in LANGS or not isinstance(r.get("text"), str) or not r["text"].strip()
           or r.get("split") not in ("train", "eval") or not isinstance(r.get("units"), int) or r["units"] < 1]
    if bad:
        raise ValueError("%d prompts lack lang, text, split or units: %s" % (len(bad), bad[:5]))
    for r in rows:
        for t in r.get("poly") or []:
            if not t.get("right") or not t.get("wrong"):
                raise ValueError("%s: a polyphone target needs right and wrong texts" % r["id"])
    train = [r for r in rows if r["split"] == "train"]
    evals = [r for r in rows if r["split"] == "eval"]
    if not train or not evals:
        raise ValueError("need train and eval prompts (%d, %d)" % (len(train), len(evals)))
    return train, evals, {"path": os.path.abspath(path), "sha256": digest, "train": len(train), "eval": len(evals),
                          "by_lang": {g: sum(1 for r in rows if r["lang"] == g) for g in LANGS},
                          "terms_sha256": man.get("terms_sha256"), "textnorm_sha256_lf": man.get("textnorm_sha256_lf")}


def terms_mismatch(prompts_info, scorer_info, served):
    """The Japanese terms file the prompts' units were counted with versus the one the dsp worker reads (lang_gate
    counts Japanese units through it): a message when both are known and differ, else None."""
    want = (prompts_info or {}).get("terms_sha256")
    got = (((scorer_info or {}).get("dsp_worker") or {}).get("info") or {}).get("ja", {}).get("terms_sha256")
    if "ja" in served and want and got and want != got:
        return "the prompts were counted with ja_terms %s, the worker reads %s" % (want[:12], got[:12])
    return None


class PromptDrawer:
    """Train prompts without replacement, HARD_SHARE from the hard pool per step, each pool reshuffled when it runs
    out; a pool too small for its share leaves the rest to the other."""

    def __init__(self, train, hard_ids, seed, hard_share=HARD_SHARE):
        self.rng = random.Random(seed)
        self.pools = {"hard": [r for r in train if r["id"] in hard_ids],
                      "easy": [r for r in train if r["id"] not in hard_ids]}
        self.share = hard_share
        self.queues = {"hard": [], "easy": []}

    def _take(self, name, n, have):
        pool = self.pools[name]
        out = []
        while len(out) < n and len(out) + sum(1 for r in have if r in pool) < len(pool):
            if not self.queues[name]:
                self.queues[name] = pool[:]
                self.rng.shuffle(self.queues[name])
            cand = self.queues[name].pop()
            if cand["id"] not in {r["id"] for r in out + have}:
                out.append(cand)
        return out

    def draw(self, n):
        hard = self._take("hard", int(round(n * self.share)), [])
        easy = self._take("easy", n - len(hard), hard)
        if len(hard) + len(easy) < n:
            hard += self._take("hard", n - len(hard) - len(easy), hard + easy)
        return hard + easy


# --------------------------------------------------------------------------- one scored round of takes


def score_takes(scorer, prompts, takes, wavs, sr, ref_stats, hint_flags=None, tag=None):
    """rl_reward over the takes of a round. takes [(prompt index, codes, capped)], wavs aligned. Returns rows."""
    return scorer.score([{"prompt": prompts[pi], "codes": c, "capped": cap, "wav": w, "sr": sr,
                          "hint": bool(hint_flags[j]) if hint_flags else False}
                         for j, ((pi, c, cap), w) in enumerate(zip(takes, wavs))], ref_stats, tag)


def edits_of(r):
    """A take's edit count; a scorer that gives none (the CPU stand-in) counts its rate as edits of a 10-unit line."""
    e = r.get("edits")
    return int(e) if e is not None else int(round(10 * (r.get("ter") or 0.0)))


def faulty(r):
    """A reference take that shows a fault worth training on: >= HARD_EDITS edits (one edit is mostly recogniser
    noise: RL-READING 4.1), a failed guard, or a polyphone target not called right."""
    return edits_of(r) >= HARD_EDITS or bool(r.get("failed")) or any(d <= 0 for d in r.get("poly_decisions") or [])


def error_of(summary):
    """The error measure of an evaluation: the pooled rate (lang_gate's), else the mean rate."""
    return summary.get("pooled") if summary.get("pooled") is not None else summary.get("ter")


def pooled_rate(rows):
    """sum of edits (each capped at its line's units) over the sum of units, as lang_gate pools; None without units."""
    pairs = [(min(r["edits"], r["units"]), r["units"]) for r in rows
             if r.get("edits") is not None and r.get("units")]
    return round(sum(e for e, _ in pairs) / sum(n for _, n in pairs), 6) if pairs else None


def summarize(rows):
    def mean(xs):
        xs = [x for x in xs if x is not None]
        return round(sum(xs) / len(xs), 6) if xs else None

    def med(xs):
        xs = [x for x in xs if x is not None]
        return round(statistics.median(xs), 6) if xs else None
    polys = [d for r in rows for d in (r.get("poly_decisions") or [])]
    fails = {}
    for r in rows:
        for g in r.get("failed") or []:
            fails[g] = fails.get(g, 0) + 1
    by_lang = {}
    for g in LANGS:
        rr = [r for r in rows if r["lang"] == g]
        if rr:
            by_lang[g] = {"n": len(rr), "ter": mean([r["ter"] for r in rr]), "pooled": pooled_rate(rr),
                          "edits_mean": mean([edits_of(r) for r in rr])}
    return {"n": len(rows), "reward": mean([r["reward"] for r in rows]), "ter": mean([r["ter"] for r in rows]),
            "pooled": pooled_rate(rows), "edits_mean": mean([edits_of(r) for r in rows]),
            "poly_n": len(polys), "poly_acc": round(sum(1 for d in polys if d > 0) / len(polys), 4) if polys else None,
            "guard_fail": fails, "guard_fail_share": round(sum(1 for r in rows if r.get("failed")) / len(rows), 4) if rows else None,
            "spk_median": med([r.get("spk") for r in rows]), "by_lang": by_lang}


# --------------------------------------------------------------------------- training


def parse_args(argv=None):
    p = argparse.ArgumentParser(description="reading RL (GRPO + LoRA) after SFT-2 (RL-READING.zh-CN.md)")
    p.add_argument("--init_model_path", required=True)
    p.add_argument("--prompts", required=True)
    p.add_argument("--prompts_manifest", default=None)
    p.add_argument("--output_model_path", required=True)
    p.add_argument("--speaker", default="galatea_vd_d1")
    p.add_argument("--langs", default=",".join(LANGS), help="the languages the checkpoint serves (ja only after SFT-2 "
                                                            "trained Japanese); prompts of other languages are left out")
    # scorer (real models)
    p.add_argument("--whisper")
    p.add_argument("--paraformer")
    p.add_argument("--step_source")
    p.add_argument("--step_python")
    p.add_argument("--onnx")
    p.add_argument("--reference")
    p.add_argument("--dsp_python")
    p.add_argument("--ja_terms")
    p.add_argument("--scratch", default=None, help="folder for the takes' WAVs (default OUT/takes)")
    # design values
    p.add_argument("--k", type=int, default=K)
    p.add_argument("--prompts_per_step", type=int, default=PROMPTS_PER_STEP)
    p.add_argument("--lr", type=float, default=LR)
    p.add_argument("--beta", type=float, default=BETA)
    p.add_argument("--sub_kl_weight", type=float, default=SUB_KL_WEIGHT)
    p.add_argument("--pg_sub_weight", type=float, default=0.0)
    p.add_argument("--rft_weight", type=float, default=RFT_WEIGHT)
    p.add_argument("--lora_r", type=int, default=LORA_R)
    p.add_argument("--lora_alpha", type=float, default=LORA_ALPHA)
    p.add_argument("--lora_targets", default=",".join(LORA_TARGETS))
    p.add_argument("--hint_takes", type=int, default=HINT_TAKES)
    p.add_argument("--ref_takes", type=int, default=REF_TAKES)
    p.add_argument("--max_steps", type=int, default=MAX_STEPS)
    p.add_argument("--eval_every", type=int, default=EVAL_EVERY)
    p.add_argument("--eval_seeds", default="17")
    p.add_argument("--kl_stop", type=float, default=KL_STOP)
    p.add_argument("--no_gain_steps", type=int, default=NO_GAIN_STEPS)
    p.add_argument("--budget_min", type=float, default=600.0)
    p.add_argument("--micro_batch", type=int, default=16)
    p.add_argument("--gen_chunk", type=int, default=32)
    p.add_argument("--max_new_tokens", type=int, default=400,
                   help="runaway cap (33 s at 12 Hz; the longest prompt reads in ~15 s): a take that reaches it fails "
                        "the cap guard; the deployment's own 2048 only lets a runaway take run longer")
    p.add_argument("--max_grad_norm", type=float, default=1.0)
    p.add_argument("--seed", type=int, default=20261127)
    p.add_argument("--device", default=None)
    p.add_argument("--autocast", choices=["off", "bf16"], default="off",
                   help="off: the bf16 model runs as in generation (the sampler's numbers); bf16: autocast")
    p.add_argument("--attn_implementation", default="eager")
    p.add_argument("--keep_takes_every", type=int, default=25, help="keep the WAVs of every Nth step (audits)")
    p.add_argument("--save_dtype", choices=["bf16", "fp32"], default="bf16")
    p.add_argument("--no_save", action="store_true", help="smoke: no merged checkpoint (the adapter is still saved)")
    p.add_argument("--code_commit", default="uncommitted")
    args = p.parse_args(argv)
    for name in ("k", "prompts_per_step", "lora_r", "micro_batch", "gen_chunk", "eval_every", "ref_takes"):
        if getattr(args, name) < 1:
            p.error("--%s must be >= 1" % name)
    if args.k < 2:
        p.error("--k must be >= 2 (a group needs a baseline)")
    if args.lr <= 0 or args.beta < 0 or args.max_steps < 0:
        p.error("--lr > 0, --beta >= 0, --max_steps >= 0")
    return args


def fp32_master(init_dir, sidecar):
    """The FP32 master file the sidecar binds, when it is there (a copy may leave it out, as the edge's SFT-1 does)."""
    name = (sidecar.get("checkpoint") or {}).get("model_fp32_file")
    return name if name and os.path.isfile(os.path.join(init_dir, name)) else None


def check_init(init_dir):
    adapter, sidecar = load_style_adapter(init_dir)
    master = fp32_master(init_dir, sidecar)
    verified = verify_checkpoint(init_dir, sidecar, include_fp32=master is not None)
    if sidecar.get("alignment") != "inference":
        raise ValueError("the checkpoint was trained with alignment %r; RL needs 'inference'" % sidecar.get("alignment"))
    ck = sidecar.get("checkpoint") or {}
    return adapter, sidecar, {"dir": os.path.abspath(init_dir), "verified_files": verified,
                              "model_sha256": ck.get("model_sha256"), "model_fp32_sha256": ck.get("model_fp32_sha256"),
                              "fp32_master_present": master is not None,
                              "style_adapter_sha256": sidecar.get("weights_sha256"),
                              "speaker_row_sha256": (sidecar.get("speaker_row") or {}).get("sha256")}


def grads_finite(params):
    return all(p.grad is None or bool(torch.isfinite(p.grad).all()) for p in params)


class Trainer:
    """The loop, with the model, sampler and scorer injected (the CPU tests pass stand-ins)."""

    def __init__(self, args, tts, sampler, scorer, receipt, style_adapter, device, use_autocast, sidecar=None):
        self.args, self.tts, self.sampler, self.scorer, self.receipt = args, tts, sampler, scorer, receipt
        self.model = tts.model
        self.device, self.use_autocast = device, use_autocast
        self.cfg = sampler.cfg
        self.config = AutoConfig.from_pretrained(args.init_model_path)
        self.TTSDataset = TTSDataset
        self.speaker_row = self.model.talker.model.codec_embedding.weight.detach()[SPEAKER_ROW].clone().to(device)
        if sidecar is not None:   # the loaded row 3000 is the checkpoint's (bf16 as saved)
            verify_speaker_row(self.speaker_row.to("cpu", torch.bfloat16), sidecar)
        with torch.no_grad():
            z = style_adapter(torch.tensor([list(ORIGIN)], dtype=torch.float32, device=device))[0]
        if bool(z.abs().max() != 0):
            raise ValueError("the style adapter is not exactly zero at the origin (pin_origin off?)")
        self.style_zero = z.detach()
        self.model.requires_grad_(False)
        targets = tuple(t for t in args.lora_targets.split(",") if t)
        self.lora = inject_lora(self.model, targets=targets, r=args.lora_r, alpha=args.lora_alpha, seed=args.seed)
        self.params = [q for m in self.lora.values() for q in (m.lora_A, m.lora_B)]
        self.opt = torch.optim.AdamW(self.params, lr=args.lr, betas=(0.9, 0.99), weight_decay=0.0)
        self.t0 = time.time()

    # ---- helpers
    def dataset(self, items):
        return self.TTSDataset(items, self.tts.processor, self.config)

    def logprobs(self, texts, codes, capped, lora_on, grad):
        set_lora(self.lora, lora_on)
        items = take_items(texts, codes)
        ds = self.dataset(items)
        ctx = torch.enable_grad() if grad else torch.no_grad()
        with ctx:
            out = take_logprobs(self.model, ds, items, capped, self.speaker_row, self.style_zero, self.cfg,
                                self.use_autocast, self.device)
        set_lora(self.lora, True)
        return out

    def sample(self, texts, seed, lora_on=True):
        set_lora(self.lora, lora_on)
        try:
            takes = self.sampler.sample(texts, seed)
        finally:
            set_lora(self.lora, True)
        return takes

    def round(self, prompts, n_each, seed, lora_on, hint_for=None, ref_stats=None, tag=None, keep=True):
        """Sample n_each takes per prompt (plus hint takes for the prompts in hint_for), decode, score. Returns rows
        with codes and capped attached. keep=False drops the round's WAVs after scoring."""
        texts, owners, hint = [], [], []
        for i, p in enumerate(prompts):
            texts += [p["text"]] * n_each
            owners += [i] * n_each
            hint += [False] * n_each
            if hint_for and p["id"] in hint_for and p.get("hint"):
                texts += [p["hint"]] * self.args.hint_takes
                owners += [i] * self.args.hint_takes
                hint += [True] * self.args.hint_takes
        t0 = time.time()
        sampled = self.sample(texts, seed, lora_on=lora_on)
        t1 = time.time()
        wavs, sr = self.sampler.decode([c for c, _ in sampled])
        t2 = time.time()
        takes = [(owners[j], c, cap) for j, (c, cap) in enumerate(sampled)]
        rows = score_takes(self.scorer, prompts, takes, wavs, sr, ref_stats, hint, tag)
        if not keep and tag and hasattr(self.scorer, "discard"):
            self.scorer.discard(tag)
        self.last_timing = {"generate": round(t1 - t0, 2), "decode": round(t2 - t1, 2),
                            "score": round(time.time() - t2, 2), "takes": len(sampled),
                            "frames": sum(int(c.shape[0]) for c, _ in sampled)}
        for j, r in enumerate(rows):
            r["codes"], r["capped"], r["hint"], r["owner"] = sampled[j][0], sampled[j][1], hint[j], owners[j]
        return rows

    # ---- the pre-pass: reference takes of every train and eval prompt
    def prepass(self, train, evals):
        import rl_reward
        rows = []
        prompts = train + evals
        chunk = max(1, self.args.gen_chunk // self.args.ref_takes)
        for s in range(0, len(prompts), chunk):
            part = prompts[s:s + chunk]
            rows += self.round(part, self.args.ref_takes, self.args.seed + 7919 + s, lora_on=False,
                               tag="prepass-%05d" % s, keep=False)
        ids = [r["prompt"] for r in rows]
        lang_of = {p["id"]: p["lang"] for p in prompts}
        units_of = {p["id"]: p["units"] for p in prompts}
        stats = rl_reward.reference_stats(rows, lang_of, units_of)
        hard, hint_for = set(), set()
        by_prompt = {}
        for r in rows:
            by_prompt.setdefault(r["prompt"], []).append(r)
        for p in train:
            rr = by_prompt.get(p["id"], [])
            if any(faulty(r) for r in rr):
                hard.add(p["id"])
            # hints only where the reference was scored and never right (an unscored, uncalibrated target gets none)
            decided = [r for r in rr if r.get("poly_decisions")]
            poly_never = bool(decided) and not any(all(d > 0 for d in r["poly_decisions"]) for r in decided)
            ja_always = p["lang"] == "ja" and bool(rr) and all(edits_of(r) >= HARD_EDITS for r in rr)
            if p.get("hint") and (poly_never or ja_always):
                hint_for.add(p["id"])
        summary = {"takes": len(rows), "prompts": len(set(ids)), "hard": len(hard), "hint_for": len(hint_for),
                   "train": summarize([r for r in rows if r["split"] == "train"]),
                   "eval": summarize([r for r in rows if r["split"] == "eval"]),
                   "ref_langs": stats["langs"], "prompts_with_ref": len(stats["prompts"])}
        return stats, hard, hint_for, summary

    # ---- evaluation (adapters on unless step 0)
    def evaluate(self, evals, ref_stats, step, lora_on=None, name=None):
        seeds = [int(s) for s in str(self.args.eval_seeds).split(",") if s.strip()]
        on = step > 0 if lora_on is None else lora_on
        rows = []
        for sd in seeds:
            for s in range(0, len(evals), self.args.gen_chunk):
                rows += self.round(evals[s:s + self.args.gen_chunk], 1, sd * 1000003 + s, lora_on=on,
                                   ref_stats=ref_stats, tag="%s-s%d-%05d" % (name or "eval-%d" % step, sd, s), keep=True)
        units_of = {p["id"]: p["units"] for p in evals}
        out = summarize(rows)
        rates = {}
        for r in rows:
            if r.get("speech_s"):
                rates.setdefault(r["prompt"], []).append(units_of[r["prompt"]] / r["speech_s"])
        out["rate"] = {p: statistics.median(v) for p, v in rates.items()}
        out["step"] = step
        err = error_of(out)
        out["score"] = None if err is None else round(-err + rl_reward.W_POLY * (out["poly_acc"] or 0.0), 6)
        return out, rows

    def evaluate_merged(self, ckpt_dir, evals, ref_stats, step):
        """The held-out evaluation on the saved merged checkpoint's bf16 weights, as deployed: the adapters' base
        weights are overwritten with the merged ones and the adapters switched off (the end of a run only)."""
        from safetensors.torch import load_file
        state = load_file(os.path.join(ckpt_dir, CHECKPOINT_FILE))
        with torch.no_grad():
            for q, m in self.lora.items():
                m.base.weight.copy_(state[q + ".weight"].to(m.base.weight.device, m.base.weight.dtype))
        ev, rows = self.evaluate(evals, ref_stats, step, lora_on=False, name="eval-merged-%d" % step)
        _write_rows(self.args, "eval-merged-step-%d" % step, rows)
        return ev

    # ---- one GRPO step
    def step(self, step, train_drawer, ref_stats, hint_for):
        import rl_reward
        a = self.args
        prompts = train_drawer.draw(a.prompts_per_step)
        t_s = time.time()
        if self.device.type == "cuda":
            torch.cuda.reset_peak_memory_stats(self.device)
        keep = step == 1 or step % a.keep_takes_every == 0
        rows = self.round(prompts, a.k, a.seed + step, lora_on=True, hint_for=hint_for, ref_stats=ref_stats,
                          tag="train-%05d" % step, keep=keep)
        t_g = time.time()
        groups = {}
        for j, r in enumerate(rows):
            if not r["hint"]:
                groups.setdefault(r["owner"], []).append(j)
        adv = {}
        signal = 0
        for owner, js in groups.items():
            rewards = [rows[j]["reward"] for j in js]
            if max(rewards) - min(rewards) > 1e-9:
                signal += 1
                for j, A in zip(js, rl_reward.group_advantages(rewards)):
                    adv[j] = A
        # a hint take is kept when every guard passes, every polyphone call is right and it has at most HINT_EDITS
        # edits (the scorer counts the fewer of hint and original text: Paraformer writes 中 for a well-read 众)
        hints_ok = [j for j, r in enumerate(rows) if r["hint"] and not r.get("failed")
                    and edits_of(r) <= HINT_EDITS and all(d > 0 for d in r.get("poly_decisions") or [1])]
        on_policy = [j for j in range(len(rows)) if not rows[j]["hint"]]
        n_pg = sum(int(rows[j]["codes"].shape[0]) + (0 if rows[j]["capped"] else 1) for j in adv) or 1
        n_kl = sum(int(rows[j]["codes"].shape[0]) + (0 if rows[j]["capped"] else 1) for j in on_policy) or 1
        n_kl_sub = sum(int(rows[j]["codes"].shape[0]) * (NUM_CODE_GROUPS - 1) for j in on_policy) or 1
        n_rft = sum(int(rows[j]["codes"].shape[0]) + 1 for j in hints_ok) or 1
        work = on_policy + hints_ok
        stats = {"pg": 0.0, "kl": 0.0, "kl_sub": 0.0, "rft": 0.0, "outside_main": 0, "outside_sub": 0, "n_main": 0}
        self.opt.zero_grad(set_to_none=True)
        for s in range(0, len(work), a.micro_batch):
            js = work[s:s + a.micro_batch]
            texts = [prompts[rows[j]["owner"]]["text"] for j in js]      # hint takes are trained on the ORIGINAL text
            codes = [rows[j]["codes"] for j in js]
            capped = [rows[j]["capped"] for j in js]
            with torch.no_grad():
                ref = self.logprobs(texts, codes, capped, lora_on=False, grad=False)
            pol = self.logprobs(texts, codes, capped, lora_on=True, grad=True)
            mask = pol["mask"]
            loss = torch.zeros((), device=self.device)
            frame_rows = pol["frame_rows"]
            for bi, j in enumerate(js):
                m = mask[bi]
                lp = pol["main"][bi][m]
                if j in adv:
                    term = -adv[j] * lp.sum()
                    if a.pg_sub_weight:
                        sel = frame_rows == bi
                        term = term - a.pg_sub_weight * adv[j] * pol["sub"][sel].mean(-1).sum()
                    loss = loss + term / n_pg
                    stats["pg"] += float(term.detach()) / n_pg
                if not rows[j]["hint"]:
                    d = ref["main"][bi][m] - lp
                    k3 = (torch.exp(d) - d - 1).sum()
                    loss = loss + a.beta * k3 / n_kl
                    stats["kl"] += float(k3.detach()) / n_kl
                    if a.sub_kl_weight:
                        sel = frame_rows == bi
                        ds = ref["sub"][sel] - pol["sub"][sel]
                        k3s = (torch.exp(ds) - ds - 1).sum()
                        loss = loss + a.beta * a.sub_kl_weight * k3s / n_kl_sub
                        stats["kl_sub"] += float(k3s.detach()) / n_kl_sub
                else:
                    nll = -lp.sum()
                    loss = loss + a.rft_weight * nll / n_rft
                    stats["rft"] += float(nll.detach()) / n_rft
            if not bool(torch.isfinite(loss)):
                self.receipt.abort("nonfinite_loss", EXIT_NONFINITE_LOSS, "non-finite loss at step %d" % step, step=step)
            loss.backward()
            stats["outside_main"] += pol["outside_main"]
            stats["outside_sub"] += pol["outside_sub"]
            stats["n_main"] += pol["n_main"]
        norm = torch.nn.utils.clip_grad_norm_(self.params, a.max_grad_norm)
        if not bool(torch.isfinite(norm)):
            self.receipt.abort("nonfinite_grad", EXIT_NONFINITE_GRAD, "non-finite gradient norm at step %d" % step,
                               step=step, grad_norm=float(norm))
        self.opt.step()
        self.opt.zero_grad(set_to_none=True)
        t_u = time.time()
        on = [rows[j] for j in on_policy]
        rec = {"step": step, "prompts": len(prompts), "takes": len(on), "hint_takes": len(rows) - len(on),
               "hints_used": len(hints_ok), "groups_with_signal": signal, **summarize(on),
               "pg": round(stats["pg"], 6), "kl": round(stats["kl"], 6), "kl_sub": round(stats["kl_sub"], 6),
               "rft": round(stats["rft"], 6), "grad_norm": round(float(norm), 6),
               "outside_main": stats["outside_main"], "outside_sub": stats["outside_sub"], "n_main": stats["n_main"],
               "seconds": {"sample_score": round(t_g - t_s, 2), "update": round(t_u - t_g, 2),
                           **getattr(self, "last_timing", {})},
               "wall_min": round((t_u - self.t0) / 60, 2),
               "peak_gib": round(torch.cuda.max_memory_allocated(self.device) / 2 ** 30, 2)
               if self.device.type == "cuda" else None,
               "frames_max": max((int(r["codes"].shape[0]) for r in rows), default=0)}
        return rec, rows


def step_stop(steps, args, t0):
    """The stop rules checked after every step: S3 (KL drift) and S6 (budget)."""
    recent = [s["kl"] for s in steps[-10:]]
    if recent and sum(recent) / len(recent) > args.kl_stop:
        return "S3_drift"
    if (time.time() - t0) / 60 > args.budget_min:
        return "S6_budget"
    return None


def stop_reason(evals, steps, step, args, t0):
    """RL-READING 5.4: the first stop rule that holds after an evaluation, or None."""
    base = evals[0]
    last = evals[-1]
    if len(evals) > 1:
        if base.get("spk_median") is not None and last.get("spk_median") is not None \
                and last["spk_median"] < base["spk_median"] - SPK_DROP:
            return "S1_spk"
        ratios = [last["rate"][p] / base["rate"][p] for p in last.get("rate", {}) if p in base.get("rate", {}) and base["rate"][p]]
        if ratios:
            med = statistics.median(ratios)
            if not (PACE_BAND[0] <= med <= PACE_BAND[1]):
                return "S2_pace"
    recent = [s["kl"] for s in steps[-10:]]
    if recent and sum(recent) / len(recent) > args.kl_stop:
        return "S3_drift"
    if len(evals) > 2 and all(error_of(e) is not None and error_of(base) is not None and error_of(e) > error_of(base) + TER_REGRESS
                              for e in evals[-2:]):
        return "S4_regress"
    later = [e["score"] for e in evals[1:] if e["score"] is not None]
    if step >= args.no_gain_steps and later and base["score"] is not None and max(later) < base["score"] + GAIN_MIN:
        return "S5_no_gain"
    if (time.time() - t0) / 60 > args.budget_min:
        return "S6_budget"
    return None


def eligible(e, base):
    """An evaluation that may be kept: S1 and S2 hold."""
    if base.get("spk_median") is not None and e.get("spk_median") is not None and e["spk_median"] < base["spk_median"] - SPK_DROP:
        return False
    ratios = [e["rate"][p] / base["rate"][p] for p in e.get("rate", {}) if p in base.get("rate", {}) and base["rate"][p]]
    return not ratios or PACE_BAND[0] <= statistics.median(ratios) <= PACE_BAND[1]


def strip_rows(rows):
    return [{k: v for k, v in r.items() if k not in ("codes", "wav")} for r in rows]


def save_lora(path_dir, state, meta):
    """state: lora_state() of the adapters to keep."""
    from safetensors.torch import save_file
    os.makedirs(path_dir, exist_ok=True)
    p = os.path.join(path_dir, LORA_FILE)
    save_file(state, p)
    meta = dict(meta, weights_sha256=sha256_file(p))
    with open(os.path.join(path_dir, LORA_SIDECAR), "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=1, ensure_ascii=False)
    return meta


def save_merged(args, receipt, model, lora, best_state, style_adapter, sidecar, step):
    """checkpoint-rl-step-<k>: the init checkpoint's files with the merged weights and a re-bound style sidecar."""
    from safetensors.torch import load_file, save_file
    out_dir = os.path.join(args.output_model_path, "%s%d" % (CHECKPOINT_PREFIX, step))
    top = os.path.abspath(args.init_model_path)
    rewritten = {CHECKPOINT_FILE, CHECKPOINT_FP32_FILE, ADAPTER_SIDECAR, ADAPTER_WEIGHTS, *EMOTION_FILES}
    shutil.copytree(top, out_dir, ignore=lambda d, names: [n for n in names if os.path.abspath(d) == top and n in rewritten])
    fp32_name = fp32_master(top, sidecar)
    base_file = os.path.join(top, fp32_name if fp32_name else CHECKPOINT_FILE)
    base = {k: v.to(torch.float32) if v.is_floating_point() else v for k, v in load_file(base_file).items()}
    merged = merged_state({k: v for k, v in base.items() if v.is_floating_point()}, lora, best_state)
    for k, v in base.items():
        if not v.is_floating_point():
            merged[k] = v
    key = "talker.model.codec_embedding.weight"
    init_bf16 = load_file(os.path.join(top, CHECKPOINT_FILE))
    save_dtype = torch.bfloat16 if args.save_dtype == "bf16" else torch.float32
    # clone: with --save_dtype fp32, .to() would alias `merged`, and the FP32 row write below would move this row too
    state = {k: (v.to(save_dtype) if v.is_floating_point() else v).contiguous().clone() for k, v in merged.items()}
    state[key][SPEAKER_ROW] = init_bf16[key][SPEAKER_ROW].to(save_dtype)        # row 3000 bit-identical to SFT-2's
    save_file(state, os.path.join(out_dir, CHECKPOINT_FILE))
    fp32 = {k: v.contiguous() for k, v in merged.items()}
    fp32[key][SPEAKER_ROW] = base[key][SPEAKER_ROW]
    save_file(fp32, os.path.join(out_dir, CHECKPOINT_FP32_FILE))
    checkpoint = {"step": step, "dir": os.path.basename(out_dir), "model_file": CHECKPOINT_FILE,
                  "model_sha256": sha256_file(os.path.join(out_dir, CHECKPOINT_FILE)),
                  "model_fp32_file": CHECKPOINT_FP32_FILE,
                  "model_fp32_sha256": sha256_file(os.path.join(out_dir, CHECKPOINT_FP32_FILE))}
    row = state[key][SPEAKER_ROW]
    side = save_style_adapter(
        style_adapter, out_dir, base=sidecar.get("base"), checkpoint=checkpoint, speaker_row=row,
        code_commit=args.code_commit, norm_bound_ratio=float(sidecar.get("norm_bound_ratio", 0.5)),
        alignment=sidecar.get("alignment"),
        run={"rl": {"step": step, "lr": args.lr, "beta": args.beta, "lora_r": args.lora_r,
                    "lora_alpha": args.lora_alpha, "prompts_sha256": receipt["prompts"]["sha256"]},
             "init_checkpoint": {k: receipt["init"][k] for k in ("dir", "model_sha256", "model_fp32_sha256",
                                                                  "style_adapter_sha256")}})
    diff = total = 0
    for k, v in state.items():
        if k in init_bf16 and v.is_floating_point():
            diff += int((v.to(init_bf16[k].dtype) != init_bf16[k]).sum())
            total += v.numel()
    lora_meta = save_lora(out_dir, best_state, {"r": args.lora_r, "alpha": args.lora_alpha, "targets": args.lora_targets.split(","),
                                                "step": step, "init_model_sha256": receipt["init"]["model_sha256"]})
    return dict(checkpoint, style_adapter_sha256=side["weights_sha256"], speaker_row_sha256=row_sha256_by_dtype(row),
                bf16_changed_vs_init={"elements": diff, "of": total, "fraction": round(diff / total, 8) if total else None},
                lora_sha256=lora_meta["weights_sha256"],
                merged_onto=fp32_name or "%s (bf16 upcast: no FP32 master in the init folder)" % CHECKPOINT_FILE)


def train(argv=None, tts=None, sampler=None, scorer=None):
    """Run from the command line, or (tests) with tts, sampler and scorer stand-ins."""
    args = parse_args(argv)
    os.makedirs(args.output_model_path, exist_ok=True)
    if os.path.exists(os.path.join(args.output_model_path, RECEIPT_FILE)):
        LOG.error("[RL] %s already holds a run; never overwritten", args.output_model_path)
        raise SystemExit(EXIT_OUTPUT_EXISTS)
    receipt = Receipt(os.path.join(args.output_model_path, RECEIPT_FILE), vars(args))
    torch.manual_seed(args.seed)
    try:
        train_p, eval_p, receipt["prompts"] = check_prompts(args.prompts, args.prompts_manifest)
        served = set(args.langs.split(","))
        if served - set(LANGS):
            raise ValueError("unknown --langs %s" % sorted(served - set(LANGS)))
        train_p = [r for r in train_p if r["lang"] in served]
        eval_p = [r for r in eval_p if r["lang"] in served]
        if not train_p or not eval_p:
            raise ValueError("no train or eval prompts in the served languages %s" % sorted(served))
        receipt["prompts"]["served"] = {"langs": sorted(served), "train": len(train_p), "eval": len(eval_p)}
    except (OSError, ValueError, KeyError) as exc:
        receipt.abort("refused_prompts", EXIT_PROMPTS, "prompts: %s: %s" % (type(exc).__name__, exc))
    try:
        style_adapter, sidecar, receipt["init"] = check_init(args.init_model_path)
    except (OSError, ValueError, KeyError) as exc:
        receipt.abort("refused_checkpoint", EXIT_CHECKPOINT, "init checkpoint: %s: %s" % (type(exc).__name__, exc))
    receipt.write()

    device = torch.device(args.device or ("cuda" if torch.cuda.is_available() else "cpu"))
    use_autocast = args.autocast == "bf16" and device.type == "cuda"
    if tts is None:
        from qwen_tts import Qwen3TTSModel
        tts = Qwen3TTSModel.from_pretrained(args.init_model_path, device_map=str(device), dtype=torch.bfloat16,
                                            attn_implementation=args.attn_implementation)
    tts.model.eval()
    for m in tts.model.modules():   # no dropout anywhere: the policy and the reference agree at step 0
        if isinstance(m, nn.Dropout):
            m.p = 0.0
    style_adapter.to(device).eval()
    style_adapter.requires_grad_(False)
    cfg = sampler_config(tts, args.max_new_tokens)
    if sampler is None:
        sampler = DeploySampler(tts, args.speaker, cfg, chunk=args.gen_chunk)
    else:
        sampler.cfg = cfg
    receipt["sampler"] = cfg
    if scorer is None:
        try:
            from rl_reward import RealScorer
            scorer = RealScorer(args, args.scratch or os.path.join(args.output_model_path, "takes"))
        except Exception as exc:  # noqa: BLE001  a worker that does not start stops the run before any update
            receipt.abort("worker_failed", EXIT_WORKER, "scorer: %s: %s" % (type(exc).__name__, exc))
    receipt["scorer"] = getattr(scorer, "info", None)
    mismatch = terms_mismatch(receipt["prompts"], receipt["scorer"], set(args.langs.split(",")))
    if mismatch:
        scorer.close()
        receipt.abort("refused_prompts", EXIT_PROMPTS, mismatch)
    try:
        trainer = Trainer(args, tts, sampler, scorer, receipt, style_adapter, device, use_autocast, sidecar)
    except ValueError as exc:
        scorer.close()
        receipt.abort("refused_checkpoint", EXIT_CHECKPOINT, "loaded model: %s" % exc)
    receipt["models"] = {"device": str(device), "autocast": "bf16" if use_autocast else "off",
                         "attn_implementation": args.attn_implementation, "lora_modules": len(trainer.lora),
                         "trainable_parameters": sum(p.numel() for p in trainer.params),
                         "speaker_row_sha256": row_sha256_by_dtype(trainer.speaker_row.to("cpu"))}
    receipt.write()

    best = {"step": 0, "score": None, "state": None}
    evals, reason, ref_stats = [], None, None

    def salvage(scorer_alive):
        """Merge and save the best evaluated adapter (after any stop, also an error), then evaluate the merged bf16
        weights as they are deployed (bf16 rounding can swallow small updates: experiment 14)."""
        if best["step"] == 0 or args.no_save or receipt["checkpoint"] is not None:
            return
        try:
            receipt["checkpoint"] = save_merged(args, receipt, trainer.model, trainer.lora, best["state"],
                                                style_adapter, sidecar, best["step"])
        except Exception as exc:  # noqa: BLE001
            receipt["warnings"].append("merge failed: %s: %s" % (type(exc).__name__, exc))
            return
        if not scorer_alive or ref_stats is None:
            receipt["checkpoint"]["merged_eval"] = None
            return
        try:
            ck = os.path.join(args.output_model_path, receipt["checkpoint"]["dir"])
            ev = trainer.evaluate_merged(ck, eval_p, ref_stats, best["step"])
            receipt["checkpoint"]["merged_eval"] = {k: v for k, v in ev.items() if k != "rate"}
            base_score = evals[0]["score"] if evals else None
            gap = None if ev["score"] is None or best["score"] is None else round(ev["score"] - best["score"], 6)
            receipt["checkpoint"]["merged_minus_adapter_score"] = gap
            if base_score is not None and ev["score"] is not None and ev["score"] < base_score + GAIN_MIN / 2:
                receipt["warnings"].append("the merged bf16 checkpoint keeps less than half of the minimum gain "
                                           "(score %s, step 0 %s): bf16 rounding may have swallowed the update"
                                           % (ev["score"], base_score))
        except Exception as exc:  # noqa: BLE001
            receipt["warnings"].append("merged evaluation failed: %s: %s" % (type(exc).__name__, exc))

    try:
        ref_stats, hard, hint_for, summary = trainer.prepass(train_p, eval_p)
        receipt["prepass"] = summary
        receipt.write()
        ev0, ev_rows = trainer.evaluate(eval_p, ref_stats, 0)
        evals.append(ev0)
        receipt["evals"].append({k: v for k, v in ev0.items() if k != "rate"})
        _write_rows(args, "eval-step-0", ev_rows)
        receipt.write()
        drawer = PromptDrawer(train_p, hard, args.seed)
        best = {"step": 0, "score": ev0["score"], "state": lora_state(trainer.lora)}
        for step in range(1, args.max_steps + 1):
            rec, rows = trainer.step(step, drawer, ref_stats, hint_for)
            receipt["steps"].append(rec)
            if step % args.keep_takes_every == 0 or step == 1:
                _write_rows(args, "train-step-%d" % step, rows)
            LOG.info("[RL] step %d reward %s ter %s poly %s kl %.4f fail %s (%.1f min)", step, rec["reward"], rec["ter"],
                     rec["poly_acc"], rec["kl"], rec["guard_fail_share"], rec["wall_min"])
            reason = step_stop(receipt["steps"], args, trainer.t0)          # S3, S6 after every step
            if step % args.eval_every == 0 or step == args.max_steps or reason:
                ev, ev_rows = trainer.evaluate(eval_p, ref_stats, step)
                evals.append(ev)
                receipt["evals"].append({k: v for k, v in ev.items() if k != "rate"})
                _write_rows(args, "eval-step-%d" % step, ev_rows)
                if ev["score"] is not None and (best["score"] is None or ev["score"] > best["score"]) and eligible(ev, ev0):
                    best = {"step": step, "score": ev["score"], "state": lora_state(trainer.lora)}
                    save_lora(os.path.join(args.output_model_path, "lora-best"), best["state"],
                              {"r": args.lora_r, "alpha": args.lora_alpha, "targets": args.lora_targets.split(","), "step": step,
                               "init_model_sha256": receipt["init"]["model_sha256"]})
                reason = reason or stop_reason(evals, receipt["steps"], step, args, trainer.t0)
            receipt.write()
            if reason:
                break
    except SystemExit:        # a refusal inside the loop (non-finite loss or gradient) already wrote its receipt
        salvage(scorer_alive=True)
        receipt.write()
        scorer.close()
        raise
    except Exception as exc:  # noqa: BLE001
        from rl_reward import WorkerError
        alive = not isinstance(exc, WorkerError)
        salvage(scorer_alive=alive)
        receipt["stop"] = {"reason": "error", "best_step": best["step"], "best_score": best["score"]}
        try:
            scorer.close()
        except Exception:  # noqa: BLE001
            pass
        if not alive:
            receipt.abort("worker_failed", EXIT_WORKER, "scorer: %s" % exc)
        receipt.abort("error", EXIT_ERROR, "%s: %s" % (type(exc).__name__, exc))
    receipt["stop"] = {"reason": reason or "max_steps", "best_step": best["step"], "best_score": best["score"],
                       "base_score": evals[0]["score"]}
    salvage(scorer_alive=True)
    scorer.close()
    receipt.data.update(outcome="completed", exit_code=0)
    receipt.write()
    return {"receipt": receipt, "trainer": trainer, "best": best, "evals": evals}


def _write_rows(args, name, rows):
    d = os.path.join(args.output_model_path, "rows")
    os.makedirs(d, exist_ok=True)
    with open(os.path.join(d, name + ".jsonl"), "w", encoding="utf-8") as f:
        for r in strip_rows(rows):
            f.write(json.dumps(r, ensure_ascii=False, default=str) + "\n")


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    train()
