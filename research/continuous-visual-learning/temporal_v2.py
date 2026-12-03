"""Same-space attention readout; the original causal perception state is unchanged."""
from __future__ import annotations
import math
import torch
from torch import nn
from torch.nn import functional as F
from temporal import TemporalVision

ARMS = ("reference-v1", "matched-balanced-v2")


class ReadoutVision(TemporalVision):
    """Both arms instantiate/compute the same modules; only readout/loss paths differ."""
    def __init__(self, config, *, arm):
        if arm not in ARMS:
            raise ValueError("unknown readout arm")
        super().__init__(config)
        self.arm = arm
        self.match_projection = nn.Linear(config.visual_dim, config.hidden, bias=False)
        self.match_residual = nn.Sequential(nn.Linear(2*config.hidden+1, config.hidden),
                                           nn.SiLU(), nn.Linear(config.hidden, 1))
        self.log_temperature = nn.Parameter(torch.tensor(math.log(10.)))
        self.null_threshold = nn.Parameter(torch.tensor(.8))

    def forward(self, frame, previous=None, *, carry_state=True):
        output, state = super().forward(frame, previous, carry_state=carry_state)
        slots = torch.tensor([[x is not None for x in row] for row in frame.track_ids],
                             dtype=torch.bool, device=frame.query.device)
        known = frame.visual.known & slots[..., None]
        values = torch.where(known, frame.visual.values, torch.zeros_like(frame.visual.values))
        query = torch.where(frame.query_known[:, None], frame.query, torch.zeros_like(frame.query))
        if not bool(torch.isfinite(values).all()) or not bool(torch.isfinite(query).all()):
            raise ValueError("known matching features must be finite")
        # Preserve the exact common observed feature coordinates for each pair.
        query = torch.where(known, query[:, None, :], torch.zeros_like(values))
        norm_v, norm_q = values.norm(dim=-1), query.norm(dim=-1)
        available = known.any(-1) & (norm_v > 1e-8) & (norm_q > 1e-8) & frame.query_known[:, None]
        values, query = F.normalize(values, dim=-1), F.normalize(query, dim=-1)
        raw_cosine = (values*query).sum(-1)
        v = F.normalize(self.match_projection(values), dim=-1)
        q = F.normalize(self.match_projection(query), dim=-1)
        residual = self.match_residual(torch.cat((v*q, (v-q).abs(), raw_cosine[..., None]), -1)).squeeze(-1)
        temperature = self.log_temperature.exp().clamp(1., 100.)
        candidate_logits = (temperature*raw_cosine + residual).masked_fill(~available, -torch.inf)
        null_logit = (temperature*self.null_threshold).expand(len(values), 1)
        logits = torch.cat((candidate_logits, null_logit), -1)
        probabilities = logits.softmax(-1)
        output["matching_logits"] = logits
        output["matching_available"] = available
        output["active_relevance"] = output["active_relevance"]*available.to(values.dtype)
        if self.arm == "matched-balanced-v2":
            output["active_relevance"] = probabilities[:, :-1]
            # Null denotes a need to search, not a claim that the target is absent.
            output["search_priority"] = probabilities[:, -1]*frame.query_known.to(values.dtype)
        return output, state


def balanced_bce(probability, target, known, *, positive, negative):
    """Fixed counts come only from the exact sampled training windows."""
    if positive <= 0 or negative <= 0:
        raise ValueError("both training classes are required")
    total = positive+negative
    p = probability.clamp(1e-6, 1-1e-6)
    y = torch.where(known, target, torch.zeros_like(target))
    loss = -(y*p.log()*total/(2*positive)+(1-y)*(1-p).log()*total/(2*negative))
    loss = torch.where(known, loss, torch.zeros_like(loss)).flatten(1)
    return loss.sum(-1)/known.flatten(1).sum(-1).clamp_min(1)


def matching_loss(logits, positive_targets, explicit_absence, eligible):
    """Only a visible positive or explicit absence can supervise target/null."""
    targets = positive_targets & torch.isfinite(logits[:, :-1])
    present = targets.any(-1)
    if bool((present & explicit_absence & eligible).any()):
        raise ValueError("contradictory matching label")
    labelled = present | explicit_absence
    # Computational sentinel for unlabelled rows: finite arithmetic, zero loss/gradient.
    target_set = torch.cat((targets, (explicit_absence | ~labelled)[:, None]), -1)
    loss = torch.logsumexp(logits, -1)-torch.logsumexp(logits.masked_fill(~target_set, -torch.inf), -1)
    return torch.where(eligible & labelled, loss, torch.zeros_like(loss))
