"""Small differentiable causal-attention core; token IDs are its only input."""
from __future__ import annotations

import math

import torch
from torch import nn
from torch.nn import functional as F

MODEL = dict(vocabulary=24, width=8, layers=2, heads=2, headWidth=4, feedForward=9,
             maxPositions=16, parameters=1386, layerNormEpsilon=1e-5,
             logitsAtol=1e-12, logitsRtol=1e-10, gradientsAtol=1e-11, gradientsRtol=1e-9)
DRAW_ORDER = tuple(f"layers.{layer}.{name}" for layer in range(2) for name in (
    "q_weight", "q_bias", "k_weight", "k_bias", "v_weight", "v_bias", "o_weight", "o_bias",
    "ff1_weight", "ff1_bias", "ff2_weight", "ff2_bias")) + ("head_weight", "head_bias")


def random_parameter(shape, generator, bias=False):
    return nn.Parameter(torch.randn(shape, generator=generator, dtype=torch.float64, device="cpu")
                        * (.05 if bias else .2))


class AttentionLayer(nn.Module):
    def __init__(self, generator):
        super().__init__()
        for name in ("q", "k", "v", "o"):
            setattr(self, name + "_weight", random_parameter((8, 8), generator))
            setattr(self, name + "_bias", random_parameter((8,), generator, True))
        self.ff1_weight = random_parameter((9, 8), generator)
        self.ff1_bias = random_parameter((9,), generator, True)
        self.ff2_weight = random_parameter((8, 9), generator)
        self.ff2_bias = random_parameter((8,), generator, True)
        for name in ("ln1", "ln2"):
            setattr(self, name + "_weight", nn.Parameter(torch.ones(8, dtype=torch.float64)))
            setattr(self, name + "_bias", nn.Parameter(torch.zeros(8, dtype=torch.float64)))

    def normalize(self, x, which):
        return F.layer_norm(x, (8,), getattr(self, which + "_weight"),
                            getattr(self, which + "_bias"), MODEL["layerNormEpsilon"])

    def projections(self, x):
        normalized = self.normalize(x, "ln1")
        batch, length, _ = normalized.shape
        return tuple(F.linear(normalized, getattr(self, name + "_weight"), getattr(self, name + "_bias"))
                     .reshape(batch, length, 2, 4).transpose(1, 2) for name in ("q", "k", "v"))

    def finish(self, x, attended):
        joined = attended.transpose(1, 2).contiguous().reshape(x.shape[0], x.shape[1], 8)
        residual = x + F.linear(joined, self.o_weight, self.o_bias)
        hidden = F.gelu(F.linear(self.normalize(residual, "ln2"), self.ff1_weight, self.ff1_bias),
                        approximate="none")
        return residual + F.linear(hidden, self.ff2_weight, self.ff2_bias)


class KVCache:
    """Graph-preserving K/V: create/reset inside the actual autograd context."""
    def __init__(self, model, batch_size, mode):
        self.owner = model._cache_owner
        self._batch_size, self._mode = batch_size, mode
        self.signature = model.cache_signature()
        self.length = 0
        self.keys, self.values = [None, None], [None, None]

    @property
    def batch_size(self):
        return self._batch_size

    @property
    def mode(self):
        return self._mode

    @property
    def scalars(self):
        return sum(value.numel() for value in self.keys + self.values if value is not None)


class CausalKV(nn.Module):
    def __init__(self, embedding):
        super().__init__()
        if (embedding.shape != (24, 8) or embedding.dtype != torch.float64
                or embedding.device.type != "cpu" or not bool(torch.isfinite(embedding).all())):
            raise ValueError("A finite CPU float64 untrained embedding of shape24x8 is required")
        self.embedding = nn.Parameter(embedding.detach().clone())
        generator = torch.Generator(device="cpu").manual_seed(1337)
        self.layers = nn.ModuleList([AttentionLayer(generator), AttentionLayer(generator)])
        self.final_ln_weight = nn.Parameter(torch.ones(8, dtype=torch.float64))
        self.final_ln_bias = nn.Parameter(torch.zeros(8, dtype=torch.float64))
        self.head_weight = random_parameter((24, 8), generator)
        self.head_bias = random_parameter((24,), generator, True)
        positions = torch.arange(16, dtype=torch.float64)[:, None]
        frequencies = torch.pow(torch.tensor(10000., dtype=torch.float64), torch.arange(0, 8, 2, dtype=torch.float64) / 8)
        angles = positions / frequencies[None, :]
        pe = torch.empty((16, 8), dtype=torch.float64)
        pe[:, 0::2], pe[:, 1::2] = torch.sin(angles), torch.cos(angles)
        self.register_buffer("position_encoding", pe, persistent=False)
        self._cache_owner, self._load_generation = object(), 0

    def cache_signature(self):
        return (self._load_generation, torch.is_grad_enabled(), torch.is_inference_mode_enabled(),
                tuple((id(p), p._version, str(p.dtype), str(p.device), p.requires_grad)
                                             for p in self.parameters()))

    def load_state_dict(self, state_dict, strict=True, assign=False):
        self._load_generation += 1
        return super().load_state_dict(state_dict, strict=strict, assign=assign)

    def check_mode(self, mode):
        if mode not in ("native", "sham", "self_only"):
            raise ValueError("Unknown attention observation mode")
        if mode == "self_only" and (self.training or any(p.requires_grad for p in self.parameters())):
            raise ValueError("self_only is a frozen-eval observation, never training")
        if any(p.dtype != torch.float64 or p.device.type != "cpu" for p in self.parameters()):
            raise ValueError("This registration requires CPU float64 parameters")

    def new_cache(self, batch_size=1, mode="native"):
        self.check_mode(mode)
        if not isinstance(batch_size, int) or batch_size < 1:
            raise ValueError("Cache batch size must be positive")
        return KVCache(self, batch_size, mode)

    def reset_cache(self, cache):
        if cache.owner is not self._cache_owner:
            raise ValueError("FOREIGN_CACHE")
        self.check_mode(cache.mode)
        cache.keys, cache.values = [None, None], [None, None]
        cache.length, cache.signature = 0, self.cache_signature()
        return cache

    @staticmethod
    def token_tensor(ids):
        value = torch.as_tensor(ids, device="cpu")
        if value.dtype not in (torch.int64, torch.int32) or bool(((value < 0) | (value >= 24)).any()):
            raise ValueError("Only integer token IDs0..23 are accepted")
        return value.to(dtype=torch.long)

    def readout(self, hidden):
        normalized = F.layer_norm(hidden, (8,), self.final_ln_weight, self.final_ln_bias, MODEL["layerNormEpsilon"])
        return F.linear(normalized, self.head_weight, self.head_bias)

    def forward(self, ids, mode="native"):
        self.check_mode(mode)
        tokens = self.token_tensor(ids)
        single = tokens.ndim == 1
        if single:
            tokens = tokens.unsqueeze(0)
        if tokens.ndim != 2 or tokens.shape[0] < 1 or not 1 <= tokens.shape[1] <= 16:
            raise ValueError("Expected a nonempty batch with1..16 positions")
        length = tokens.shape[1]
        hidden = math.sqrt(8) * self.embedding[tokens] + self.position_encoding[:length]
        allowed = torch.eye(length, dtype=torch.bool) if mode == "self_only" else torch.ones((length, length), dtype=torch.bool).tril()
        for layer in self.layers:
            query, key, value = layer.projections(hidden)
            scores = (query @ key.transpose(-2, -1)) / math.sqrt(4)
            attention = torch.softmax(scores.masked_fill(~allowed[None, None, :, :], float("-inf")), dim=-1)
            hidden = layer.finish(hidden, attention @ value)
        logits = self.readout(hidden)
        return logits[0] if single else logits

    def step(self, ids, cache):
        self.check_mode(cache.mode)
        if cache.owner is not self._cache_owner:
            raise ValueError("FOREIGN_CACHE")
        if cache.signature != self.cache_signature():
            raise ValueError("STALE_CACHE: reset after a weight change or model load")
        if cache.length >= 16:
            raise ValueError("CACHE_OVERFLOW")
        tokens = self.token_tensor(ids)
        if tokens.ndim == 0:
            tokens = tokens.unsqueeze(0)
        if tokens.ndim != 1 or tokens.shape[0] != cache.batch_size:
            raise ValueError("Incremental tokens differ from the cache batch")
        hidden = math.sqrt(8) * self.embedding[tokens][:, None, :] + self.position_encoding[cache.length]
        keys, values = [], []
        for index, layer in enumerate(self.layers):
            query, key, value = layer.projections(hidden)
            all_keys = key if cache.keys[index] is None else torch.cat((cache.keys[index], key), dim=2)
            all_values = value if cache.values[index] is None else torch.cat((cache.values[index], value), dim=2)
            scores = (query @ all_keys.transpose(-2, -1)) / math.sqrt(4)
            if cache.mode == "self_only":
                allowed = torch.arange(cache.length + 1) == cache.length
                scores = scores.masked_fill(~allowed[None, None, None, :], float("-inf"))
            hidden = layer.finish(hidden, torch.softmax(scores, dim=-1) @ all_values)
            keys.append(all_keys)
            values.append(all_values)
        logits = self.readout(hidden)[:, 0, :]
        cache.keys, cache.values = keys, values
        cache.length += 1
        return logits
