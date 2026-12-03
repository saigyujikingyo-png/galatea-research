"""Equal-budget Stage 1 receivers on the shared, frozen eight-slot sender."""
from contextlib import ExitStack
from math import isfinite
import torch
from torch import nn

from channels import Event, SoftPrefix, ReadOnlySlots
from pilot_inputs import require
from pilot_worker import tensor_sha


class ResidualProjection(nn.Module):
    def __init__(self, in_features, out_features, rank, base=None, prefix=False):
        super().__init__()
        self.in_features = in_features
        self.down = nn.Linear(in_features, rank, bias=False)
        self.up = nn.Linear(rank, out_features, bias=False)
        # The frozen projection belongs to the base model; do not duplicate it in a receiver checkpoint.
        object.__setattr__(self, "_base", base)
        self.gate = nn.Parameter(torch.zeros(())) if prefix else None

    def forward(self, x):
        fixed = x if self._base is None else self._base(x)
        result = fixed + self.up(self.down(x))
        return result if self.gate is None else self.gate.tanh() * result


def build_arm(arm, view, device):
    width = view.config.hidden_size
    require(arm in ("A", "B") and width in (16, 2816), "unsupported receiver geometry")
    # Fixture: 16->15->16 equals five 16->4->8 maps. Target: both arms have 3,379,200 matrix elements.
    arank, brank = (600, 176) if width == 2816 else (15, 4)
    if arm == "A":
        model = SoftPrefix(width, width)
        model.project = ResidualProjection(width, width, arank, prefix=True)
    else:
        model = ReadOnlySlots(view, source_width=width)
        for i, site in model.sites.items():
            projection = view.model.layers[int(i)].self_attn.k_proj
            require(not any(p.requires_grad for p in projection.parameters()), "frozen base K projection required")
            site.map = ResidualProjection(width, projection.out_features, brank, projection)
    n_matrices = sum(p.numel() for p in model.parameters() if p.ndim == 2)
    require(n_matrices == 2 * width * arank, "unequal matrix parameter budget")
    return model.to(device=device, dtype=torch.bfloat16)


def current_boundary(tokenizer, rendered, ids):
    marker = "<|turn>user\n"
    require(rendered.startswith("<bos>" + marker) and rendered.count(marker) == 1,
            "the registered single-turn inputs must contain exactly one user turn")
    encoded = tokenizer(rendered, add_special_tokens=False, return_offsets_mapping=True)
    require(encoded.input_ids == ids, "rendered question differs from the executed input")
    begin = len("<bos>")
    rows = [i for i, (a, b) in enumerate(encoded.offset_mapping) if a == begin and b > a]
    require(len(rows) == 1, "current user marker has no unambiguous token")
    return rows[0]


def forward(arm, adapter, view, ids, boundary, wire, condition, *, caps=None, observe=False):
    """The caller supplies the actual event selected for matched, swapped or unrelated."""
    require(condition in ("off", "matched", "swapped", "zero", "unrelated"), "unknown condition")
    require(ids.ndim == 2 and ids.shape[0] == 1 and 0 <= boundary < ids.shape[1], "one unpadded current turn required")
    caps = tuple((1.0,) * 5 if caps is None else caps)
    require(len(caps) == 5 and all(type(x) in (float, int) and isfinite(x) and 0 <= x <= 1 for x in caps),
            "invalid Core layer policy")
    stock = condition == "off" or not any(caps) or (arm == "A" and min(caps) < 1)
    event = None
    if not stock:
        require(wire.shape == (1, 8, view.config.hidden_size) and wire.dtype == torch.bfloat16
                and torch.isfinite(wire).all().item(), "invalid Stage 1 payload")
        features = torch.zeros_like(wire) if condition == "zero" else wire
        # The sender's eight queries distinguish slot identity. All B slots were visible at the last committed text position.
        positions = (torch.full((1,8),max(0,boundary-1),device=ids.device,dtype=torch.long) if arm=="B"
                     else torch.arange(8,device=ids.device)[None])
        event = Event(features, {int(i):features for i in adapter.sites} if arm == "B" else {},
                      positions, torch.ones_like(positions, dtype=torch.bool))
    reads = []
    with ExitStack() as hooks:
        if observe:
            modules = [(0, adapter.project)] if arm == "A" else [(int(k)+1, s.map) for k,s in adapter.sites.items()]
            def observe_map(layer):
                def record(_m, inputs):
                    reads.append((layer,tensor_sha(inputs[0])))
                return record
            for layer, module in modules:
                hooks.callback(module.register_forward_pre_hook(observe_map(layer)).remove)
        if arm == "A":
            out, positions = adapter(view, ids, boundary, event, last_only=True)
            first = None if stock else boundary
            sites = []
        elif arm == "B":
            allowed = torch.arange(ids.shape[1], device=ids.device)[None] >= boundary
            out = adapter(view, ids, event, query_allowed=allowed, layer_caps=caps, math="merge-fp32")
            positions = torch.arange(ids.shape[1], device=ids.device)
            first = None if stock else boundary
            sites = [] if stock else [i+1 for i,c in zip(map(int, adapter.sites),caps,strict=True) if c]
        else:
            raise ValueError("unknown arm")
    require(int(positions[-1]) == view.position, "mismatched final physical logit position")
    wire_digest = None if event is None else tensor_sha(event.hidden)
    if observe:
        expected = [] if stock else ([(0,wire_digest)] if arm=="A" else [(i,wire_digest) for i in sites])
        require(reads==expected,"physical receiver-map inputs differ from the selected wire")
    return out[0,-1], view.hidden, {"condition":condition, "stock":stock, "first_affected":first,
             "read_position":view.position, "sites":sites, "caps":list(caps),
             "external_rope_positions":event.positions[0].tolist() if event is not None and arm=="B" else [],
             "wire_sha256":wire_digest,"observed_maps":reads if observe else None}
