"""Learned event queries and native Qwen3 input/caching for the B-prime arm."""
from contextlib import contextmanager
import hashlib
import json

import torch
from torch import nn
from torch.nn import functional as F


PREFIX_SLOTS = 16
B1_WIDTH = 256
PREFIX_WIDTH = 3 * B1_WIDTH
ARM = "prefix16"
STAGE = "Bprime"
CONDITIONS = ("base", "matched", "swapped", "neutral")


def ids_sha(ids):
    encoded = json.dumps(list(ids), separators=(",", ":")).encode()
    return hashlib.sha256(encoded).hexdigest()


def tensor_sha(tensor):
    raw = tensor.detach().contiguous().cpu().view(torch.uint8).numpy().tobytes()
    return hashlib.sha256(raw).hexdigest()


def parameter_budget(receiver, sender):
    # Three independent B1 sites versus one wider site with sixteen learned queries.
    unit = 2 * (receiver + sender)
    return {"b1_trainable_params": 3 * (B1_WIDTH * unit + 1),
            "trainable_params": PREFIX_WIDTH * unit + PREFIX_SLOTS * receiver + 1,
            "prefix_width": PREFIX_WIDTH, "prefix_slots": PREFIX_SLOTS}


class PrefixBridge(nn.Module):
    def __init__(self, seed, receiver, sender):
        super().__init__()
        from bridge import Write

        generator = torch.Generator().manual_seed(seed)
        self.bridge = Write(generator, receiver, sender, PREFIX_WIDTH)
        queries = torch.empty(PREFIX_SLOTS, receiver, dtype=torch.bfloat16)
        queries.uniform_(-receiver ** -0.5, receiver ** -0.5, generator=generator)
        self.bridge.queries = nn.Parameter(queries)
        self.budget = parameter_budget(receiver, sender)
        count = sum(p.numel() for p in self.parameters() if p.requires_grad)
        if count != self.budget["trainable_params"] or abs(count / self.budget["b1_trainable_params"] - 1) > .05:
            raise ValueError("prefix and residual parameter budgets do not match the registered comparison")

    def forward(self, packet):
        w = self.bridge
        slots = packet["slots"]
        if slots.shape != (8, w.k.in_features) or slots.dtype != torch.bfloat16:
            raise ValueError("expected the original eight BF16 sender slots")
        slots = slots.to(w.k.weight.device)
        if not torch.isfinite(slots).all():
            raise ValueError("nonfinite sender observation")
        query = F.normalize(w.q(w.queries).float(), dim=-1, eps=1e-12)
        keys = F.normalize(w.k(slots).float(), dim=-1, eps=1e-12)
        scores = 4.0 * (query @ keys.transpose(0, 1))
        context = (scores.softmax(-1) @ w.v(slots).float()).to(w.o.weight.dtype)
        return w.scalar() * w.o(context)

    def optimizer(self):
        from bridge import Masters
        from types import SimpleNamespace

        return Masters(SimpleNamespace(side=dict(self.named_parameters()), sum=float), 3e-4)


def insertion_point(tokenizer, content, logical_ids):
    """Find the single user role's content seam from the actual signed chat template."""
    if not isinstance(content, str) or not content:
        raise ValueError("empty user content")
    def render(body):
        return tokenizer.apply_chat_template([{"role": "user", "content": body}], tokenize=False,
                                             add_generation_prompt=True, enable_thinking=False)

    marker = "GALATEA_CONTENT_SEAM_9F31D0"
    skeleton = render(marker)
    if skeleton.count(marker) != 1:
        raise ValueError("the single-user template did not render its content exactly once")
    header, trailer = skeleton.split(marker)
    full = render(content)
    if full != header + content + trailer:
        raise ValueError("user content or surrounding chat template changed")
    prefix = tokenizer(header, add_special_tokens=False)["input_ids"]
    actual = tokenizer(full, add_special_tokens=False)["input_ids"]
    if not prefix or actual != list(logical_ids) or actual[:len(prefix)] != prefix or len(prefix) >= len(actual):
        raise ValueError("the user-content boundary does not align with the physical prompt tokens")
    return len(prefix)


def splice(row, at, middle):
    return torch.cat((row[:at], middle, row[at:]), dim=0)


def training_inputs(model, batch, prompt_positions, boundaries, prefixes):
    """Insert after collation/truncation. Retain section padding, original labels and RoPE order."""
    device = model.get_input_embeddings().weight.device
    logical = {k: batch[k].to(device) for k in ("input_ids", "attention_mask", "labels", "position_ids")}
    embedded = model.get_input_embeddings()(logical["input_ids"])
    packed = {k: [] for k in ("inputs_embeds", "attention_mask", "labels", "position_ids")}
    physical_insertions = []
    for j, (positions, boundary, value) in enumerate(zip(prompt_positions, boundaries, prefixes, strict=True)):
        if not 0 < boundary < len(positions):
            raise ValueError("insertion falls outside the measured prompt")
        at = positions[boundary]
        pos = logical["position_ids"][j]
        mask = logical["attention_mask"][j]
        labels = logical["labels"][j]
        if pos[at].item() != boundary or not mask[at].item() or value.shape != (PREFIX_SLOTS, embedded.shape[-1]):
            raise ValueError("prefix shape or upstream physical content position changed")
        if value.dtype != embedded.dtype:
            raise ValueError("prefix and live receiver embeddings require the same dtype")
        virtual = torch.arange(boundary, boundary + PREFIX_SLOTS, device=device, dtype=pos.dtype)
        shifted = torch.cat((pos[:at], virtual, pos[at:] + mask[at:].long() * PREFIX_SLOTS))
        packed["position_ids"].append(shifted)
        packed["attention_mask"].append(splice(mask, at, mask.new_ones(PREFIX_SLOTS)))
        packed["labels"].append(splice(labels, at, labels.new_full((PREFIX_SLOTS,), -100)))
        packed["inputs_embeds"].append(splice(embedded[j], at, value))
        physical_insertions.append(at)
    if len(physical_insertions) != embedded.shape[0]:
        raise ValueError("logical and physical training batch sizes differ")
    return {k: torch.stack(v) for k, v in packed.items()}, physical_insertions


def training_forward(model, physical):
    """Read the actual frozen decoder's ingress on this differentiable HF call."""
    seen = []
    def ingress(module, args, kwargs):
        if (seen or kwargs.get("input_ids") is not None or kwargs.get("use_cache") is not False
                or any(kwargs.get(k) is not physical[k] for k in ("inputs_embeds", "attention_mask", "position_ids"))):
            raise ValueError("the training decoder did not receive the packed physical batch")
        seen.append(physical["inputs_embeds"].shape[0])
    hook = model.model.register_forward_pre_hook(ingress, with_kwargs=True)
    try:
        loss = model(**physical, use_cache=False).loss
    finally:
        hook.remove()
    if not seen:
        raise ValueError("the frozen training decoder did not execute")
    return loss


@contextmanager
def observe_generation(model, logical_ids, at, prefix, original_embeddings):
    """Check the decoder arguments that HF actually dispatched before signing a completed generation."""
    n = logical_ids.shape[1]
    v = 0 if prefix is None else PREFIX_SLOTS
    size = n + v
    layout = {"insert_at": at, "virtual_tokens": v, "consumed_prefixes": 0,
              "physical_prefill_tokens": None, "cache_positions": None,
              "prefix_bf16_sha256": None, "prefix_nonzero": 0,
              "decoder_input_ids_sha256": None, "decode_input_ids": [], "decode_cache_positions": []}

    def seen(module, args, kwargs):
        ids = kwargs.get("input_ids")
        emb = kwargs.get("inputs_embeds")
        cache = kwargs["cache_position"].detach().reshape(-1).tolist()
        rope = kwargs["position_ids"].detach().reshape(-1).tolist()
        if cache != rope:
            raise ValueError("actual Qwen cache and RoPE positions differ")
        if layout["cache_positions"] is None:
            if cache != list(range(size)):
                raise ValueError("Qwen received the wrong initial physical span")
            if prefix is None:
                if emb is not None or ids is None or not torch.equal(ids, logical_ids):
                    raise ValueError("native-off changed the receiver token stream")
                raw_ids = ids[0]
            else:
                if ids is not None or emb is None or emb.shape != (1, size, prefix.shape[-1]):
                    raise ValueError("prefix did not reach the actual Qwen input embeddings")
                block = emb[0, at:at+v]
                if (not torch.equal(block, prefix) or not torch.isfinite(block).all()
                        or not torch.equal(emb[0, :at], original_embeddings[0, :at])
                        or not torch.equal(emb[0, at+v:], original_embeddings[0, at:])):
                    raise ValueError("prefix or logical-token embeddings differ at the decoder")
                layout.update(consumed_prefixes=1, prefix_bf16_sha256=tensor_sha(block),
                              prefix_nonzero=torch.count_nonzero(block).item())
                raw_ids = logical_ids[0]
            layout.update(cache_positions=cache, physical_prefill_tokens=size,
                          decoder_input_ids_sha256=ids_sha(raw_ids.tolist()))
            return
        if emb is not None or ids is None or ids.shape != (1, 1) or cache != [size + len(layout["decode_input_ids"])]:
            raise ValueError("decode consumed a second prefix, wrong physical position or more than one token")
        layout["decode_input_ids"].append(ids.item())
        layout["decode_cache_positions"].extend(cache)

    handle = model.model.register_forward_pre_hook(seen, with_kwargs=True)
    try:
        yield layout
    finally:
        handle.remove()


@torch.no_grad()
def generate(model, tokenizer, batch, content, bridge, condition, packet):
    from ab_inputs import GENERATION

    if condition not in CONDITIONS or (packet is not None) != (condition in ("matched", "swapped")):
        raise ValueError("incorrect sender for prefix condition")
    if set(batch) != {"input_ids", "attention_mask"} or batch["input_ids"].shape[0] != 1 or not batch["attention_mask"].all():
        raise ValueError("expected the signed evaluator's single full logical prompt")
    ids = batch["input_ids"]
    n = ids.shape[1]
    at = insertion_point(tokenizer, content, ids[0].tolist())
    kwargs = dict(batch)
    logical = None
    prefix = None
    if condition != "base":
        logical = model.get_input_embeddings()(ids)
        prefix = (logical.new_zeros((PREFIX_SLOTS, logical.shape[-1])) if condition == "neutral" else bridge(packet))
        if prefix.dtype != torch.bfloat16 or logical.dtype != prefix.dtype:
            raise ValueError("the signed BF16 receiver/prefix dtype changed")
        kwargs["inputs_embeds"] = splice(logical[0], at, prefix).unsqueeze(0)
        mask = batch["attention_mask"][0]
        kwargs["attention_mask"] = splice(mask, at, mask.new_ones(PREFIX_SLOTS)).unsqueeze(0)
    # Keep logical IDs in HF's generation history; only the first decoder call consumes the physical embeddings.
    with observe_generation(model, ids, at, prefix, logical) as layout:
        returned = model.generate(**kwargs, **GENERATION)[0].tolist()
    generated = returned[n:]
    if (returned[:n] != ids[0].tolist() or not 0 < len(generated) <= GENERATION["max_new_tokens"]
            or layout["cache_positions"] is None or layout["decode_input_ids"] != generated[:-1]):
        raise ValueError("returned generation differs from actual prefill/cache continuation")
    eos = model.generation_config.eos_token_id
    stops = eos if isinstance(eos, list) else [eos]
    proof = {"generated_token_ids": generated, "finish": "eos" if generated[-1] in stops else
             "length" if len(generated) == GENERATION["max_new_tokens"] else "other",
             "actual_sender_token_sha256": packet["sender_token_sha256"] if packet is not None else None}
    return tokenizer.decode(generated, skip_special_tokens=True).strip("\n"), proof, layout
