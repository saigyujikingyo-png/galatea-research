"""Single-device differentiable reference for the frozen ModelOpt Gemma 4 checkpoint."""
from collections import Counter
import importlib.util
from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint
from transformers import Gemma4Config, Gemma4ForConditionalGeneration
from transformers.models.gemma4 import modeling_gemma4 as hf

from pilot_inputs import file_sha, require

DECODER_SHA = "691d7ec32ff4c09c3ec40244778e9abdf4b4d018957bf0681e6b0e05425ad376"
PROJECTIONS = ("gate_proj", "up_proj", "down_proj")
FIELDS = ("weight", "weight_scale", "weight_scale_2", "input_scale")


def open_shards(path, model, device, cache_mib):
    require(file_sha(path) == DECODER_SHA, "wrong ModelOpt unpacking implementation")
    require(cache_mib >= 0, "expert cache size must be nonnegative")
    spec = importlib.util.spec_from_file_location("frozen_reference_decoder", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.FrozenShards(Path(model), device, cache_mib)


class PackedExperts(nn.Module):
    """Route all prompt rows with the stock router; rematerialize frozen expert weights for VJPs."""

    def __init__(self, reader, prefix, original):
        super().__init__()
        self.reader = reader
        self.prefix = prefix
        self.activation = original.act_fn
        self.count = original.num_experts
        self.last_routes = None

    def one(self, index, rows, weights):
        prefix = f"{self.prefix}.{index}."
        # Use the official Gemma gate+up GEMM and split, including its input-gradient accumulation.
        gate_up = torch.cat((self.reader.expert_matrix(prefix + "gate_proj"),
                             self.reader.expert_matrix(prefix + "up_proj")), dim=0)
        gate, up = F.linear(rows, gate_up).chunk(2, dim=-1)
        down = F.linear(self.activation(gate) * up, self.reader.expert_matrix(prefix + "down_proj"))
        return (down * weights[:, None]).to(rows.dtype)

    def forward(self, hidden_states, top_k_index, top_k_weights):
        result = torch.zeros_like(hidden_states)
        self.last_routes = top_k_index.detach()
        # Same expert order and per-expert (top-k position, physical token) ordering as Gemma4TextExperts.
        for index in torch.unique(top_k_index.detach(), sorted=True).tolist():
            require(0 <= index < self.count, "invalid routed expert")
            choice, token = torch.where(top_k_index.T == index)
            rows, weights = hidden_states[token], top_k_weights[token, choice]
            if torch.is_grad_enabled() and (rows.requires_grad or weights.requires_grad):
                value = checkpoint(self.one, index, rows, weights, use_reentrant=False, preserve_rng_state=False)
            else:
                value = self.one(index, rows, weights)
            result.index_add_(0, token, value)
        return result


def skeleton(config, reader):
    config._attn_implementation = "eager"
    config._experts_implementation = "eager"
    config.text_config.use_cache = False
    with torch.device("meta"):
        network = Gemma4ForConditionalGeneration(config)
    text = network.model.language_model
    for i, layer in enumerate(text.layers):
        prefix = f"model.language_model.layers.{i}.experts"
        layer.experts = PackedExperts(reader, prefix, layer.experts)
    return network


def validate_layout(network, keys):
    dense = set(network.state_dict()) - {"lm_head.weight"}
    experts = network.config.text_config.num_experts
    expert_keys = {f"model.language_model.layers.{i}.experts.{e}.{p}.{f}"
                   for i in range(len(network.model.language_model.layers)) for e in range(experts)
                   for p in PROJECTIONS for f in FIELDS}
    require(set(keys) == dense | expert_keys,
            f"model layout differs: missing={sorted((dense | expert_keys)-set(keys))[:5]}, "
            f"unexpected={sorted(set(keys)-(dense | expert_keys))[:5]}")
    return dense, expert_keys


def materialize(config, reader, device):
    network = skeleton(config, reader)
    dense, expert_keys = validate_layout(network, reader.index)
    # All required direct tensors are bf16 or fp32. Load individual registered items onto the
    # final device without allocating the meta expert bank or a second complete dense model.
    specs = network.state_dict()
    weights = {}
    for name in sorted(dense):
        t = reader.raw(name)
        require(t.shape == specs[name].shape and t.dtype in (torch.bfloat16, torch.float32),
                f"unexpected frozen tensor shape or dtype: {name}")
        weights[name] = t
    weights["lm_head.weight"] = weights["model.language_model.embed_tokens.weight"]
    network.load_state_dict(weights, strict=True, assign=True)
    inner = network.model.language_model
    network.lm_head.weight = inner.embed_tokens.weight
    inner.embed_tokens.embed_scale = torch.tensor(inner.embed_tokens.scalar_embed_scale, device=device)
    inner.rotary_emb = hf.Gemma4TextRotaryEmbedding(config.text_config, device=device).to(device)
    network.model.vision_tower.encoder.rotary_emb = hf.Gemma4VisionRotaryEmbedding(config.vision_config).to(device)
    require(all(t.device.type != "meta" for t in (*network.parameters(), *network.buffers())),
            "uninitialized Gemma nonpersistent state")
    require(network.lm_head.weight is inner.embed_tokens.weight, "LM head must share the actual input weight")
    return network.eval().requires_grad_(False), {
        "direct_fields": len(dense), "routed_fields": len(expert_keys),
        "direct_dtypes": dict(Counter(str(weights[k].dtype) for k in dense)),
        "direct_bytes": sum(weights[k].numel()*weights[k].element_size() for k in dense),
        "text_layers": len(inner.layers), "routed_experts_per_layer": config.text_config.num_experts,
        "matmul": "BF16 activations with unpacked BF16 frozen expert weights; eager joint gate/up",
        "expert_input_scale": "registered ModelOpt fields; native activation quantization is not emulated",
        "expert_recomputation": "one routed expert group per non-reentrant checkpoint",
        "decoder_sha256": DECODER_SHA,
    }


def pinned_config(root):
    cfg = Gemma4Config.from_pretrained(root, local_files_only=True)
    text = cfg.text_config
    require((text.num_hidden_layers, text.hidden_size, text.num_experts, text.num_kv_shared_layers,
             text.hidden_size_per_layer_input) == (30, 2816, 128, 0, 0), "incorrect target geometry")
    require([i+1 for i,t in enumerate(text.layer_types) if t == "full_attention"] == [6,12,18,24,30]
            and text.attention_k_eq_v and text.enable_moe_block and text.tie_word_embeddings,
            "incorrect global attention layout, MoE or tied head")
    return cfg
