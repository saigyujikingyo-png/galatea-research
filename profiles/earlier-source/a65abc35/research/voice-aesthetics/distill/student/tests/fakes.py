# coding=utf-8
"""Test doubles for the G6 CPU tests (no model download, no network).

TinyQwen3TTS mimics the parts of qwen_tts 0.1.1 Qwen3TTSForConditionalGeneration that the fine-tuning step
touches: speaker_encoder; talker.model.text_embedding and talker.model.codec_embedding (3072 rows, as in the
1.7B config, so row 3000 is real); talker.code_predictor.get_input_embeddings(); talker(...) returning .loss
and .hidden_states == (all_hidden_states, None); talker.forward_sub_talker_finetune(...).  Both losses are
computed like transformers 4.57.3 ForCausalLMLoss (labels padded and shifted by one inside the loss).

install_fake_modules() registers fake accelerate / librosa / qwen_tts / transformers modules so that the
official scripts (official_022e286b/) and the G6 scripts can be imported and run unchanged on CPU.
"""
from __future__ import annotations

import contextlib
import importlib.util
import json
import logging
import math
import os
import sys
import types
import zlib
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

G6_DIR = Path(__file__).resolve().parents[1]
OFFICIAL_DIR = G6_DIR / "official_022e286b"
if str(G6_DIR) not in sys.path:
    sys.path.insert(0, str(G6_DIR))
# Keep the R3.P2 warnings of the training runs out of the test output; tests that check them use assertLogs.
logging.getLogger("g6.style").addHandler(logging.NullHandler())

# sha256 of the read-only copies of QwenLM/Qwen3-TTS finetuning/ at 022e286b handed to this slice.
OFFICIAL_SHA256 = {
    "sft_12hz.py": "74d4359bff1ac5eddaca99f0cb5a8b76a55ffbd94af0ab50bffd49aee0e5c473",
    "dataset.py": "fd15ee9e71822d9fc1cdf8eb6d6f042836d186e95de5920087d80828cf98a1cb",
}

D_MODEL = 32
TEXT_VOCAB = 1010
CODEC_VOCAB = 3072
CP_VOCAB = 64
NUM_CODE_GROUPS = 16
MEL_DIM = 128
TINY_INIT_SEED = 1234
SHUFFLE_SEED = 20261126

TINY_CONFIG = SimpleNamespace(
    tts_pad_token_id=1001,
    tts_bos_token_id=1002,
    tts_eos_token_id=1003,
    talker_config=SimpleNamespace(
        hidden_size=D_MODEL,
        codec_nothink_id=2155,
        codec_think_bos_id=2156,
        codec_think_eos_id=2157,
        codec_pad_id=2148,
        codec_bos_id=2149,
        codec_eos_token_id=2150,
    ),
)


# --------------------------------------------------------------------------- tiny model


def causal_lm_loss(logits, labels, vocab_size, ignore_index=-100):
    """Same computation as transformers 4.57.3 ForCausalLMLoss (no num_items_in_batch)."""
    logits = logits.float()
    labels = F.pad(labels, (0, 1), value=ignore_index)
    shift_labels = labels[..., 1:].contiguous()
    return F.cross_entropy(
        logits.reshape(-1, vocab_size), shift_labels.reshape(-1).to(logits.device), ignore_index=ignore_index
    )


def plain_ce(logits, labels, vocab_size, ignore_index=-100):
    """A loss_function that does not shift (what a fixed library would compute)."""
    return F.cross_entropy(logits.float().reshape(-1, vocab_size), labels.reshape(-1), ignore_index=ignore_index)


class TinyBlock(nn.Module):
    def __init__(self, d):
        super().__init__()
        self.norm1 = nn.LayerNorm(d)
        self.q = nn.Linear(d, d)
        self.k = nn.Linear(d, d)
        self.v = nn.Linear(d, d)
        self.o = nn.Linear(d, d)
        self.norm2 = nn.LayerNorm(d)
        self.ff1 = nn.Linear(d, 2 * d)
        self.ff2 = nn.Linear(2 * d, d)

    def forward(self, x, key_valid):
        h = self.norm1(x)
        scores = self.q(h) @ self.k(h).transpose(1, 2) / math.sqrt(x.shape[-1])
        t = x.shape[1]
        causal = torch.ones(t, t, dtype=torch.bool, device=x.device).tril()
        scores = scores.masked_fill(~(causal.unsqueeze(0) & key_valid.unsqueeze(1)), float("-inf"))
        x = x + self.o(torch.softmax(scores, dim=-1) @ self.v(h))
        return x + self.ff2(F.silu(self.ff1(self.norm2(x))))


class TinyTalkerModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.layers = nn.ModuleList([TinyBlock(D_MODEL)])
        self.norm = nn.LayerNorm(D_MODEL)
        self.codec_embedding = nn.Embedding(CODEC_VOCAB, D_MODEL)
        self.text_embedding = nn.Embedding(TEXT_VOCAB, D_MODEL)

    def forward(self, inputs_embeds, attention_mask, output_hidden_states=False):
        key_valid = attention_mask.bool()
        hidden = inputs_embeds
        all_hidden = ()
        for layer in self.layers:
            all_hidden += (hidden,)
            hidden = layer(hidden, key_valid)
        hidden = self.norm(hidden)
        all_hidden += (hidden,)
        return SimpleNamespace(last_hidden_state=hidden, hidden_states=all_hidden if output_hidden_states else None)


class TinyCodePredictor(nn.Module):
    def __init__(self):
        super().__init__()
        self.codec_embedding = nn.ModuleList([nn.Embedding(CP_VOCAB, D_MODEL) for _ in range(NUM_CODE_GROUPS - 1)])
        self.mix = nn.Linear(D_MODEL, D_MODEL)
        self.lm_head = nn.ModuleList([nn.Linear(D_MODEL, CP_VOCAB, bias=False) for _ in range(NUM_CODE_GROUPS - 1)])

    def get_input_embeddings(self):
        return self.codec_embedding

    @property
    def loss_function(self):  # what transformers resolves for "...ForConditionalGeneration": ForCausalLMLoss
        return lambda logits, labels, vocab_size, **kw: causal_lm_loss(logits, labels, vocab_size)

    def forward_finetune(self, inputs_embeds, labels=None):
        # like qwen_tts: no loss without labels (grpo_12hz.py asks for the logits only)
        n = inputs_embeds.shape[1]
        steps = torch.arange(1, n + 1, device=inputs_embeds.device, dtype=inputs_embeds.dtype).view(1, n, 1)
        hidden = torch.tanh(self.mix(torch.cumsum(inputs_embeds, dim=1) / steps))
        logits = torch.stack([self.lm_head[i - 1](hidden[:, i]) for i in range(1, NUM_CODE_GROUPS)], dim=1)
        loss = self.loss_function(logits, labels, CP_VOCAB) if labels is not None else None
        return SimpleNamespace(logits=logits, loss=loss)


class TinyTalker(nn.Module):
    def __init__(self):
        super().__init__()
        self.model = TinyTalkerModel()
        # Present in the real talker (text_projection); the official fine-tune step never calls it.
        self.text_projection = nn.Sequential(nn.Linear(D_MODEL, D_MODEL), nn.SiLU(), nn.Linear(D_MODEL, D_MODEL))
        self.codec_head = nn.Linear(D_MODEL, CODEC_VOCAB, bias=False)
        self.code_predictor = TinyCodePredictor()
        self.config = SimpleNamespace(hidden_size=D_MODEL, num_code_groups=NUM_CODE_GROUPS, vocab_size=CODEC_VOCAB)

    def get_input_embeddings(self):
        return self.model.codec_embedding

    @property
    def loss_function(self):  # what transformers resolves for "...ForConditionalGeneration": ForCausalLMLoss
        return lambda logits, labels, vocab_size, **kw: causal_lm_loss(logits, labels, vocab_size)

    def forward(self, inputs_embeds=None, attention_mask=None, labels=None, output_hidden_states=None):
        out = self.model(inputs_embeds, attention_mask, output_hidden_states=bool(output_hidden_states))
        logits = self.codec_head(out.last_hidden_state)
        self.last_logits_dtype = logits.dtype  # probe for the autocast test
        loss = self.loss_function(logits, labels, CODEC_VOCAB) if labels is not None else None
        return SimpleNamespace(loss=loss, logits=logits, hidden_states=(out.hidden_states, None))

    def forward_sub_talker_finetune(self, codec_ids, talker_hidden_states):
        # Same input layout as qwen_tts 0.1.1 Qwen3TTSTalkerForConditionalGeneration.forward_sub_talker_finetune.
        assert codec_ids.dim() == 2 and talker_hidden_states.dim() == 2
        assert codec_ids.shape[0] == talker_hidden_states.shape[0]
        assert talker_hidden_states.shape[1] == self.config.hidden_size
        assert codec_ids.shape[1] == self.config.num_code_groups
        embeds = [talker_hidden_states.unsqueeze(1)]
        for i in range(self.config.num_code_groups - 1):
            if i == 0:
                embeds.append(self.get_input_embeddings()(codec_ids[:, :1]))
            else:
                embeds.append(self.code_predictor.get_input_embeddings()[i - 1](codec_ids[:, i : i + 1]))
        out = self.code_predictor.forward_finetune(inputs_embeds=torch.cat(embeds, dim=1), labels=codec_ids[:, 1:])
        return out.logits, out.loss


class TinySpeakerEncoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.conv = nn.Conv1d(MEL_DIM, 16, kernel_size=1)
        self.fc = nn.Linear(32, D_MODEL)

    def forward(self, mels):  # (b, t, 128) -> (b, d), like the real ECAPA encoder's interface
        self.last_input_dtype = mels.dtype  # probe for the autocast test
        x = torch.relu(self.conv(mels.transpose(1, 2)))
        return self.fc(torch.cat([x.mean(-1), x.std(-1)], dim=-1))


class TinyQwen3TTS(nn.Module):
    def __init__(self):
        super().__init__()
        self.talker = TinyTalker()  # registered first, as in the real model (so .dtype follows the talker)
        self.speaker_encoder = TinySpeakerEncoder()

    @property
    def dtype(self):
        return next(p.dtype for p in self.parameters() if p.is_floating_point())

    @property
    def device(self):
        return next(self.parameters()).device


def build_tiny_model(seed: int = TINY_INIT_SEED) -> TinyQwen3TTS:
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(seed)
        return TinyQwen3TTS()


class AlignmentProbe:
    """Oracle stand-ins for TinyTalker.forward and .forward_sub_talker_finetune that reveal target pairing.

    The talker's logit p is confident (+margin, all else -margin) about the codec-0 label at p + offset of the
    batch being processed, and its last hidden state carries (position, batch row) in dims 0 and 1.  The
    sub-talker's lm_head[j] is confident about group j + offset of the frame it is given, and records which
    hidden rows (position, batch row) it was paired with.  With offset=1 (the pairing generate() uses) a
    correctly paired loss is ~0 and any other pairing costs ~2 * margin per target.
    batch_for_call(i) returns the collated batch of the i-th talker call.  The runtime losses the probe returns
    (talker with labels, sub-talker) shift like transformers 4.57.3 unless runtime_*_shift is False, which
    simulates an installed library whose loss_function no longer shifts."""

    def __init__(self, batch_for_call, offset=1, margin=30.0, runtime_talker_shift=True, runtime_sub_shift=True):
        self.batch_for_call = batch_for_call
        self.offset = offset
        self.margin = margin
        self.talker_loss = causal_lm_loss if runtime_talker_shift else plain_ce
        self.sub_loss = causal_lm_loss if runtime_sub_shift else plain_ce
        self.talker_calls = []
        self.sub_calls = []

    def talker_forward(self, module, inputs_embeds=None, attention_mask=None, labels=None, output_hidden_states=None):
        batch = self.batch_for_call(len(self.talker_calls))
        self.talker_calls.append({"inputs": inputs_embeds.detach().clone(), "labels": labels, "batch": batch})
        b, t, _ = inputs_embeds.shape
        k = self.offset
        target = torch.full((b, t), -100, dtype=torch.long)
        target[:, : t + 1 - k] = batch["codec_0_labels"][:, k : t + 1]
        logits = torch.full((b, t, CODEC_VOCAB), -self.margin).scatter(2, target.clamp_min(0).unsqueeze(-1), self.margin)
        hidden = torch.zeros(b, t, D_MODEL)
        hidden[..., 0] = torch.arange(t, dtype=torch.float32).view(1, t)
        hidden[..., 1] = torch.arange(b, dtype=torch.float32).view(b, 1)
        anchor = 0.0 * inputs_embeds.float().sum()  # keeps an autograd path so the training step can run backward
        logits, hidden = logits + anchor, hidden + anchor
        loss = self.talker_loss(logits, labels, CODEC_VOCAB) if labels is not None else None
        return SimpleNamespace(loss=loss, logits=logits, hidden_states=((hidden,), None))

    def sub_forward(self, module, codec_ids, talker_hidden_states):
        where = talker_hidden_states[:, :2].detach().float().round().long()
        self.sub_calls.append({"codec_ids": codec_ids.clone(), "position": where[:, 0], "row": where[:, 1]})
        n, k = codec_ids.shape[0], self.offset
        target = torch.zeros(n, NUM_CODE_GROUPS - 1, dtype=torch.long)
        target[:, : NUM_CODE_GROUPS - k] = codec_ids[:, k:]
        logits = torch.full((n, NUM_CODE_GROUPS - 1, CP_VOCAB), -self.margin).scatter(2, target.unsqueeze(-1), self.margin)
        logits = logits + 0.0 * talker_hidden_states.float().sum()
        return logits, self.sub_loss(logits, codec_ids[:, 1:], CP_VOCAB)  # what forward_finetune's loss computes

    def patches(self):
        """mock.patch objects installing the probe on TinyTalker."""
        from unittest import mock

        return (
            mock.patch.object(TinyTalker, "forward", lambda module, **kw: self.talker_forward(module, **kw)),
            mock.patch.object(
                TinyTalker, "forward_sub_talker_finetune",
                lambda module, codec_ids, talker_hidden_states: self.sub_forward(module, codec_ids, talker_hidden_states),
            ),
        )


class Doubler(nn.Module):
    """text_projection stand-in: records its input and doubles it, so a test can see whether it was applied."""

    def __init__(self, record):
        super().__init__()
        self.record = record

    def forward(self, x):
        self.record.append(x.detach().clone())
        return 2.0 * x


# --------------------------------------------------------------------------- fake processor / audio


_SPECIAL = (("<|im_start|>", 1004), ("<|im_end|>", 1005), ("assistant", 1006), ("\n", 1007))


def fake_tokenize(text: str):
    ids, i = [], 0
    while i < len(text):
        for token, tid in _SPECIAL:
            if text.startswith(token, i):
                ids.append(tid)
                i += len(token)
                break
        else:
            ids.append(100 + ord(text[i]) % 900)
            i += 1
    return ids


class FakeProcessor:
    def __call__(self, text, return_tensors="pt", padding=True):
        return {"input_ids": torch.tensor([fake_tokenize(text)], dtype=torch.long)}


def fake_librosa_load(path, sr=None, mono=True):
    rng = np.random.default_rng(zlib.crc32(str(path).encode("utf-8")))
    return rng.uniform(-0.5, 0.5, size=6000).astype(np.float32), 24000


def fake_mel_spectrogram(y, n_fft, num_mels, sampling_rate, hop_size, win_size, fmin, fmax=None, center=False):
    frames = y.shape[-1] // hop_size
    env = y[..., : frames * hop_size].reshape(y.shape[0], frames, hop_size).abs().mean(-1)
    scale = torch.linspace(0.5, 1.5, num_mels, dtype=y.dtype)
    return torch.log(env.unsqueeze(1) * scale.view(1, num_mels, 1) + 1e-5)  # (1, num_mels, frames)


class FakeQwen3TTSModel:
    calls = []
    force_dtype = None

    def __init__(self, model, processor):
        self.model = model
        self.processor = processor

    @classmethod
    def from_pretrained(cls, path, **kwargs):
        cls.calls.append(dict(path=path, **kwargs))
        dtype = cls.force_dtype or kwargs.get("torch_dtype") or kwargs.get("dtype") or torch.float32
        return cls(build_tiny_model().to(dtype), FakeProcessor())


# --------------------------------------------------------------------------- fake accelerate


class FakeAccelerator:
    """Single-process CPU stand-in following accelerate 1.12.0 semantics for what the scripts use:
    accumulate() with _do_sync (step counter, end of dataloader), backward() dividing by the accumulation
    steps, clip_grad_norm_, and an optimizer whose step/zero_grad act only when gradients sync."""

    instances = []
    num_processes_default = 1

    def __init__(self, gradient_accumulation_steps=1, mixed_precision=None, log_with=None, **kwargs):
        self.gradient_accumulation_steps = gradient_accumulation_steps
        self.mixed_precision = mixed_precision
        self.device = torch.device("cpu")
        self.num_processes = FakeAccelerator.num_processes_default
        self.is_main_process = True
        self.sync_gradients = True
        self.end_of_dataloader = False
        self._step = 0
        self.models = []
        self.backward_losses = []
        self.clip_calls = []
        self.snapshots = []
        self.printed = []
        FakeAccelerator.instances.append(self)

    def prepare(self, *objs):
        out = []
        for obj in objs:
            if isinstance(obj, torch.optim.Optimizer):
                out.append(FakeOptimizer(obj, self))
            elif isinstance(obj, torch.utils.data.DataLoader):
                out.append(FakeDataLoader(obj, self))
            else:
                self.models.append(obj)
                out.append(obj)
        return tuple(out) if len(out) > 1 else out[0]

    @contextlib.contextmanager
    def accumulate(self, *models):
        if self.end_of_dataloader:
            self._step = 0
            self.sync_gradients = True
        else:
            self._step += 1
            self.sync_gradients = self._step % self.gradient_accumulation_steps == 0
        yield

    def backward(self, loss):
        self.backward_losses.append(loss.detach().clone())
        (loss / self.gradient_accumulation_steps).backward()

    def clip_grad_norm_(self, parameters, max_norm, norm_type=2):
        params = list(parameters)
        self.clip_calls.append([None if p.grad is None else p.grad.detach().clone() for p in params])
        return torch.nn.utils.clip_grad_norm_(params, max_norm, norm_type=norm_type)

    def unwrap_model(self, model):
        return model

    def print(self, *args, **kwargs):
        self.printed.append(" ".join(str(a) for a in args))

    def after_optimizer_step(self):
        if self.models:
            self.snapshots.append({k: v.detach().clone() for k, v in self.models[0].state_dict().items()})


class FakeOptimizer:
    def __init__(self, optimizer, accelerator):
        self.optimizer = optimizer
        self.accelerator = accelerator

    @property
    def param_groups(self):
        return self.optimizer.param_groups

    def step(self):
        if self.accelerator.sync_gradients:
            self.optimizer.step()
            self.accelerator.after_optimizer_step()

    def zero_grad(self, set_to_none=None):
        if self.accelerator.sync_gradients:
            self.optimizer.zero_grad()


class FakeDataLoader:
    """Flags the last batch before it is yielded, like accelerate's DataLoaderShard."""

    def __init__(self, dataloader, accelerator):
        self.dataloader = dataloader
        self.accelerator = accelerator

    def __len__(self):
        return len(self.dataloader)

    def __iter__(self):
        self.accelerator.end_of_dataloader = False
        iterator = iter(self.dataloader)
        try:
            current = next(iterator)
        except StopIteration:
            return
        for nxt in iterator:
            yield current
            current = nxt
        self.accelerator.end_of_dataloader = True
        yield current
        self.accelerator.end_of_dataloader = False


# --------------------------------------------------------------------------- module plumbing


def install_fake_modules() -> None:
    def module(name, **attrs):
        m = types.ModuleType(name)
        m.__dict__.update(attrs)
        sys.modules[name] = m
        return m

    module("accelerate", Accelerator=FakeAccelerator)
    module("librosa", load=fake_librosa_load)
    module("transformers", AutoConfig=SimpleNamespace(from_pretrained=lambda path, **kw: TINY_CONFIG))
    qwen = module("qwen_tts", __path__=[])
    core = module("qwen_tts.core", __path__=[])
    models = module("qwen_tts.core.models", __path__=[])
    configuration = module("qwen_tts.core.models.configuration_qwen3_tts", Qwen3TTSConfig=type("Qwen3TTSConfig", (), {}))
    modeling = module("qwen_tts.core.models.modeling_qwen3_tts", mel_spectrogram=fake_mel_spectrogram)
    inference = module("qwen_tts.inference", __path__=[])
    wrapper = module("qwen_tts.inference.qwen3_tts_model", Qwen3TTSModel=FakeQwen3TTSModel)
    qwen.core, qwen.inference = core, inference
    core.models = models
    models.configuration_qwen3_tts, models.modeling_qwen3_tts = configuration, modeling
    inference.qwen3_tts_model = wrapper


def load_module(alias, path, deps=None):
    """Import a source file under a unique module name, with `deps` visible in sys.modules meanwhile."""
    deps = deps or {}
    saved = {k: sys.modules.get(k) for k in deps}
    sys.modules.update(deps)
    try:
        spec = importlib.util.spec_from_file_location(alias, str(path))
        mod = importlib.util.module_from_spec(spec)
        sys.modules[alias] = mod
        spec.loader.exec_module(mod)
        return mod
    finally:
        for k, v in saved.items():
            if v is None:
                sys.modules.pop(k, None)
            else:
                sys.modules[k] = v


def load_g6():
    install_fake_modules()
    dataset = load_module("g6_dataset", G6_DIR / "dataset.py")
    return dataset, load_module("g6_sft_12hz", G6_DIR / "sft_12hz.py", {"dataset": dataset})


def load_official():
    install_fake_modules()
    dataset = load_module("official_dataset", OFFICIAL_DIR / "dataset.py")
    return dataset, load_module("official_sft_12hz", OFFICIAL_DIR / "sft_12hz.py", {"dataset": dataset})


# --------------------------------------------------------------------------- synthetic corpus

ABSENT = object()

# (expected status, style) for 12 lines = 4 micro-batches of 3, i.e. exactly one optimizer step per epoch.
STYLE_CASES = [
    ("ok", [0.3, -0.2, 0.1, 0.5]),
    ("missing", ABSENT),
    ("ok", [0.9, 0.0, 0.0, 0.0]),  # inside [-1, 1] but energy above the box (0.6): used as given
    ("missing", None),
    ("malformed", [0.1, 0.2]),
    ("ok", [-0.8, 0.6, 0.6, -0.3]),  # late_night_low anchor
    ("nonfinite", [float("nan"), 0.0, 0.0, 0.0]),
    ("ok", [0.4, -0.5, -0.3, 0.6]),  # curious_light anchor
    ("out_of_range", [1.5, 0.0, 0.0, 0.0]),
    ("ok", [0.0, 0.0, 0.0, 0.0]),  # the origin itself
    ("malformed", ["0.1", 0.0, 0.0, 0.0]),
    ("ok", [-1.0, -1.0, 1.0, 1.0]),  # corner of [-1, 1], outside the box on three axes: used as given
]

# What upstream QC should deliver: every label usable (same shapes and sizes as STYLE_CASES).
CLEAN_CASES = [("ok", [round(0.1 * (i % 5) - 0.2, 6), 0.0, round(0.05 * i - 0.3, 6), -0.1]) for i in range(12)]


def make_lines(cases=STYLE_CASES, ref_audio="ref.wav"):
    rng = np.random.default_rng(7)
    lines = []
    for i, (_, style) in enumerate(cases):
        n_frames = int(rng.integers(3, 7))
        line = {
            "audio": "utt%02d.wav" % i,
            "text": "line %d hello" % i,
            "audio_codes": rng.integers(0, CP_VOCAB, size=(n_frames, NUM_CODE_GROUPS)).tolist(),
            "ref_audio": ref_audio,
        }
        if style is not ABSENT:
            line["style"] = style
        lines.append(line)
    return lines


def write_jsonl(path, lines):
    with open(path, "w", encoding="utf-8") as f:
        for line in lines:
            f.write(json.dumps(line) + "\n")
    return path


def make_model_dir(root, rel="base_model"):
    path = os.path.join(root, *rel.split("/"))
    os.makedirs(path)
    with open(os.path.join(path, "config.json"), "w", encoding="utf-8") as f:
        json.dump({"tts_model_type": "base", "talker_config": {"hidden_size": D_MODEL, "spk_id": {}, "spk_is_dialect": {}}}, f)
    with open(os.path.join(path, "model.safetensors"), "wb") as f:
        f.write(b"placeholder")
    return path


def run_train(module, argv, force_dtype=None):
    """Run module.train() with argv; same global seed before each run so the DataLoader order matches."""
    module.target_speaker_embedding = None
    FakeQwen3TTSModel.force_dtype = force_dtype
    old_argv = sys.argv
    sys.argv = ["sft_12hz.py"] + [str(a) for a in argv]
    torch.manual_seed(SHUFFLE_SEED)
    try:
        result = module.train()
    finally:
        sys.argv = old_argv
        FakeQwen3TTSModel.force_dtype = None
    return result, FakeAccelerator.instances[-1]
