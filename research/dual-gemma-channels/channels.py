"""Two offline receiver paths for a frozen miniature Gemma 4 text model (eager, no KV cache)."""
from contextlib import ExitStack
from dataclasses import dataclass
from math import isfinite

import torch
from torch import nn
from torch.nn import functional as F
from transformers.models.gemma4 import modeling_gemma4
from transformers.models.gemma4.modeling_gemma4 import repeat_kv


@dataclass(frozen=True)
class Event:
    hidden: torch.Tensor
    raw_kv: dict[int, torch.Tensor]
    positions: torch.Tensor
    valid: torch.Tensor

    def swap(self):
        return Event(self.hidden.flip(0), {i: z.flip(0) for i, z in self.raw_kv.items()},
                     self.positions.flip(0), self.valid.flip(0))


def global_layers(model):
    return [i for i, layer in enumerate(model.model.layers)
            if layer.self_attn.layer_type == "full_attention"]


@torch.no_grad()
def observe_sender(model, input_ids, positions, valid):
    """Capture the actual shared projection, before K and V are transformed independently."""
    projections = {}
    with ExitStack() as stack:
        for i in global_layers(model):
            layer = model.model.layers[i].self_attn
            if layer.v_proj is not None or layer.is_kv_shared_layer:
                raise ValueError("Expected an independent global layer with one raw KV projection")
            def capture(_module, _args, z, site=i):
                projections[site] = z.detach().clone()
            stack.callback(layer.k_proj.register_forward_hook(capture).remove)
        out = model.model(input_ids=input_ids, position_ids=positions, attention_mask=valid,
                          use_cache=False)
    return Event(out.last_hidden_state.detach().clone(), projections, positions.clone(), valid.clone())


class SoftPrefix(nn.Module):
    """Insert already available right states before the current turn. No event reserves no positions."""
    def __init__(self, sender_dim, receiver_dim):
        super().__init__()
        self.project = nn.Linear(sender_dim, receiver_dim, bias=False)

    def forward(self, model, ids, boundary, event=None, *, zero_control=False, last_only=False):
        b, n = ids.shape
        if not 0 <= boundary <= n:
            raise ValueError("Current turn boundary outside the final token sequence")
        text_positions = torch.arange(n, device=ids.device)
        if event is None:
            select = {"logits_to_keep": 1} if last_only else {}
            return model(input_ids=ids, use_cache=False, **select).logits, text_positions
        if model.config.hidden_size_per_layer_input:
            raise ValueError("This inputs_embeds receiver requires a PLE-free configuration")
        if (event.valid.dtype != torch.bool or event.hidden.shape[:2] != event.valid.shape
                or event.hidden.shape[0] != b):
            raise ValueError("Each request must have its own event mask")
        embeddings = model.get_input_embeddings()(ids)
        clean = event.hidden.masked_fill(~event.valid[..., None], 0.0)
        prefix = self.project(clean)
        if zero_control:
            prefix = torch.zeros_like(prefix)
        m = prefix.size(1)
        combined = torch.cat((embeddings[:, :boundary], prefix, embeddings[:, boundary:]), dim=1)
        allowed = torch.ones_like(ids, dtype=torch.bool)
        allowed = torch.cat((allowed[:, :boundary], event.valid, allowed[:, boundary:]), dim=1)
        positions = torch.arange(n + m, device=ids.device).expand(b, -1)
        text_positions = text_positions + (text_positions >= boundary).long() * m
        select = {"logits_to_keep": text_positions[-1:]} if last_only else {}
        out = model(inputs_embeds=combined, attention_mask=allowed, position_ids=positions,
                    use_cache=False, **select).logits
        return (out if last_only else out.index_select(1, text_positions)), text_positions


def partition(scores, values, allowed):
    """An empty region has zero output and log normalizer -inf, including in backward."""
    any_visible = allowed.any(dim=-1, keepdim=True)
    masked = scores.masked_fill(~allowed, -torch.inf)
    safe = torch.where(any_visible, masked, 0.0)
    weights = torch.where(any_visible, safe.softmax(-1), 0.0)
    lse = torch.where(any_visible, safe.logsumexp(-1, keepdim=True), -torch.inf)
    return weights @ values, lse


class MemorySite(nn.Module):
    def __init__(self, raw_size, source_width=None):
        super().__init__()
        self.map = nn.Linear(raw_size if source_width is None else source_width, raw_size, bias=False)
        nn.init.eye_(self.map.weight)
        self.gate = nn.Parameter(torch.zeros(()))

    def forward(self, layer, rope, args, original, raw, positions, allowed, math, trace, cap=1.0):
        hidden = args["hidden_states"]
        b, n, _ = hidden.shape
        def heads(x):
            return x.reshape(b, x.size(1), -1, layer.head_dim)
        def rotate(x, phase):
            return modeling_gemma4.apply_rotary_pos_emb(x, *phase, unsqueeze_dim=2).transpose(1, 2)
        groups = layer.num_key_value_groups
        phase = args["position_embeddings"]
        q = rotate(layer.q_norm(heads(layer.q_proj(hidden))), phase)
        self_raw = heads(layer.k_proj(hidden))
        ks = repeat_kv(rotate(layer.k_norm(self_raw), phase), groups)
        vs = repeat_kv(layer.v_norm(self_raw).transpose(1, 2), groups)
        stock_y, stock_weights = original
        hs = stock_weights @ vs
        # The sender and recipient agree on the raw shared-projection layout. Receiver K and V
        # reuse the raw vector, then follow the recipient's distinct native norms and rotation.
        z = heads(self.map(raw))
        km = rotate(layer.k_norm(z), rope(z.flatten(2), positions, layer.layer_type))
        vm = layer.v_norm(z).transpose(1, 2)
        memory_scores = (q @ repeat_kv(km, groups).transpose(-1, -2)) * layer.scaling
        self_scores = (q @ ks.transpose(-1, -2)) * layer.scaling
        mask = args["attention_mask"]
        if mask is None:
            raise ValueError("Require the ordinary causal additive mask from the eager receiver")
        self_scores = self_scores + mask
        vals = repeat_kv(vm, groups)
        allowed = allowed[:, None, :, :]
        if math == "merge-fp32":
            hm, lm = partition(memory_scores.float(), vals.float(), allowed)
            ls = self_scores.float().logsumexp(-1, keepdim=True)
        else:
            hm, lm = partition(memory_scores, vals, allowed)
            ls = self_scores.logsumexp(-1, keepdim=True)
        fraction = (lm - torch.logaddexp(ls, lm)).exp()
        if math in ("merge", "merge-fp32"):
            # The self rows always have a visible native token in this fixture.
            delta = fraction * (hm - hs)
        elif math == "concat":
            combined = torch.cat((self_scores, memory_scores.masked_fill(~allowed, -torch.inf)), -1)
            hj = combined.softmax(-1) @ torch.cat((vs, vals), dim=-2)
            delta = torch.where(allowed.any(-1, keepdim=True), hj - hs, 0.0)
        elif math == "separate":
            # Deliberately different ablation: separately normalized external readout.
            delta = hm
        else:
            raise ValueError(f"Unknown attention math {math}")
        if trace is not None:
            trace.update({name: value.detach().clone() for name, value in
                          {"query": q, "raw_memory": z, "memory_k": km, "memory_v": vm,
                           "allowed": allowed, "memory_fraction": fraction,
                           "self_head": hs, "head_delta": delta, "self_k": ks, "self_v": vs}.items()})
        gate = self.gate.tanh()
        if cap != 1.0:
            gate = gate * cap
        adjust = (gate * delta).to(layer.o_proj.weight.dtype).transpose(1, 2).reshape(b, n, -1)
        # Keep the actual stock output; the linear output projection's bias (if any)
        # has already been added once by the original layer.
        return stock_y + F.linear(adjust, layer.o_proj.weight), stock_weights


class ReadOnlySlots(nn.Module):
    """Research-only synchronous prefill. External slots never append to the receiver's KV cache."""
    def __init__(self, receiver, *, source_width=None):
        super().__init__()
        self.sites = nn.ModuleDict({
            str(i): MemorySite(receiver.model.layers[i].self_attn.k_proj.out_features, source_width)
            for i in global_layers(receiver)
        })

    def forward(self, receiver, ids, event=None, *, query_allowed=None, math="merge", trace=None, layer_caps=None):
        bounds = tuple([1.0] * len(self.sites) if layer_caps is None else layer_caps)
        if len(bounds) != len(self.sites) or any(type(c) not in (float, int) or not isfinite(c) or not 0 <= c <= 1 for c in bounds):
            raise ValueError("Expected one external gate ceiling in [0,1] per global layer")
        if event is None or not any(bounds):
            return receiver(input_ids=ids, use_cache=False).logits
        b, n = ids.shape
        if event.valid.dtype != torch.bool or event.positions.shape != event.valid.shape:
            raise ValueError("Bad external slot positions or validity")
        if query_allowed is None or query_allowed.dtype != torch.bool or query_allowed.shape != (b, n):
            raise ValueError("Supply each request's exact query permission mask")
        if event.valid.size(0) != b or set(event.raw_kv) != {int(i) for i in self.sites}:
            raise ValueError("External slots do not cover this batch and these global layers")
        allow = query_allowed[:, :, None] & event.valid[:, None, :]
        with ExitStack() as stack:
            for (key, site), cap in zip(self.sites.items(), bounds, strict=True):
                if cap == 0:
                    continue
                index = int(key)
                attention = receiver.model.layers[index].self_attn
                raw = event.raw_kv[index]
                if raw.shape != (*event.valid.shape, site.map.in_features):
                    raise ValueError("Bad packed, per-request shared projection")
                raw = raw.masked_fill(~allow.any(dim=1)[..., None], 0.0)
                def combine(module, _positional, args, output, s=site, z=raw, i=index, ceiling=cap):
                    per_layer = None if trace is None else trace.setdefault(i, {})
                    return s(module, receiver.model.rotary_emb, args, output, z, event.positions,
                             allow, math, per_layer, ceiling)
                stack.callback(attention.register_forward_hook(combine, with_kwargs=True).remove)
            return receiver(input_ids=ids, use_cache=False).logits
