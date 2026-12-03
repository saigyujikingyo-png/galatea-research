"""Small causal temporal learner over frozen visual features.

Research arithmetic only: no capture, model downloads, I/O, optimizer or Host.
The producer supplies existing freshness/source identities and validated finite
known features. Unknown elements may contain arbitrary placeholders.
"""
from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Optional

import torch
from torch import Tensor, nn
from torch.nn import functional as F

TrackIds = tuple[tuple[Optional[str], ...], ...]


@dataclass(frozen=True)
class Config:
    feature_version: str
    visual_dim: int = 384
    geometry_dim: int = 8
    auditory_dim: int = 12
    body_dim: int = 6
    hidden: int = 64
    fused_dim: int = 32
    gain_mode: str = "learned"

    def __post_init__(self):
        if not self.feature_version or self.gain_mode not in ("learned", "fixed"):
            raise ValueError("feature version and gain mode must be explicit")
        if min(self.visual_dim, self.geometry_dim, self.auditory_dim,
               self.body_dim, self.hidden, self.fused_dim) < 1:
            raise ValueError("dimensions must be positive")


@dataclass(frozen=True)
class Observation:
    values: Tensor
    known: Tensor
    age_seconds: Tensor
    age_known: Tensor
    fresh: Tensor

    def packed(self, slot_mask: Optional[Tensor] = None) -> tuple[Tensor, Tensor]:
        known = self.known if slot_mask is None else self.known & slot_mask[..., None]
        if known.dtype != torch.bool or self.age_known.dtype != torch.bool:
            raise ValueError("known masks must be boolean")
        # where, not multiplication: unknown NaN placeholders must not leak.
        values = torch.where(known, self.values, torch.zeros_like(self.values))
        age = torch.where(self.age_known, self.age_seconds,
                          torch.zeros_like(self.age_seconds))
        if not bool(torch.isfinite(age).all()) or bool((age < 0).any()):
            raise ValueError("known ages must be finite nonnegative seconds")
        packed = torch.cat((values, known.to(values.dtype),
                            torch.log1p(age)[..., None],
                            self.age_known.to(values.dtype)[..., None],
                            self.fresh.to(values.dtype)[..., None]), dim=-1)
        return packed, known.any(dim=-1)


@dataclass(frozen=True)
class Frame:
    feature_version: str
    track_ids: TrackIds
    dt_seconds: Tensor
    visual: Observation
    global_visual: Observation
    geometry: Observation
    auditory: Observation
    body: Observation
    query: Tensor  # Same-space visual target embedding, not arbitrary text.
    query_known: Tensor


@dataclass(frozen=True)
class State:
    feature_version: str
    track_ids: TrackIds
    objects: Tensor
    object_seen: Tensor
    scene: Tensor
    scene_seen: Tensor


class TimedCell(nn.Module):
    def __init__(self, width: int, hidden: int, gain_mode: str):
        super().__init__()
        self.cell = nn.GRUCell(width, hidden)
        self.gain = nn.Linear(width + hidden, hidden)
        rate = math.log(2.0) / 30.0  # Initial half-life, seconds; learnable.
        self.raw_rate = nn.Parameter(torch.full((hidden,), math.log(math.expm1(rate))))
        self.gain_mode = gain_mode

    def forward(self, values: Tensor, previous: Tensor, dt: Tensor,
                fresh: Tensor) -> Tensor:
        prior = previous * torch.exp(-F.softplus(self.raw_rate) * dt[..., None])
        proposed = self.cell(values.reshape(-1, values.shape[-1]),
                             prior.reshape(-1, prior.shape[-1])).reshape_as(prior)
        calculated_gain = torch.sigmoid(self.gain(torch.cat((values, prior), dim=-1)))
        gain = calculated_gain if self.gain_mode == "learned" else torch.ones_like(calculated_gain)
        return prior + fresh[..., None].to(prior.dtype) * gain * (proposed - prior)


class TemporalVision(nn.Module):
    """Permutation-equivariant object state and a query-independent scene state."""

    def __init__(self, config: Config):
        super().__init__()
        self.config = config
        h = config.hidden
        self.visual_encoder = nn.Linear(2 * config.visual_dim + 3, h)
        self.global_encoder = nn.Linear(2 * config.visual_dim + 3, h)
        self.geometry_encoder = nn.Linear(2 * config.geometry_dim + 3, h)
        self.auditory_encoder = nn.Linear(2 * config.auditory_dim + 3, h)
        self.body_encoder = nn.Linear(2 * config.body_dim + 3, h)
        self.object_cell = TimedCell(2 * h, h, config.gain_mode)
        self.scene_cell = TimedCell(5 * h + 4, h, config.gain_mode)
        self.prediction = nn.Linear(2 * h, 2 * config.geometry_dim)
        self.global_prediction = nn.Linear(h, 2 * config.visual_dim)
        self.scene_salience_head = nn.Sequential(nn.Linear(h, h), nn.SiLU(), nn.Linear(h, 1))
        self.passive_head = nn.Sequential(nn.Linear(2 * h, h), nn.SiLU(), nn.Linear(h, 1))
        self.query_encoder = nn.Linear(config.visual_dim, h)
        self.active_head = nn.Sequential(nn.Linear(3 * h, h), nn.SiLU(), nn.Linear(h, 1))
        self.search_head = nn.Sequential(nn.Linear(2 * h, h), nn.SiLU(), nn.Linear(h, 1))
        self.fusion_head = nn.Linear(h, config.fused_dim)

    @staticmethod
    def _encode(observation: Observation, layer: nn.Module,
                slots: Optional[Tensor] = None) -> tuple[Tensor, Tensor, Tensor]:
        packed, available = observation.packed(slots)
        encoded = F.silu(layer(packed))
        encoded = torch.where(available[..., None], encoded, torch.zeros_like(encoded))
        return encoded, available, observation.fresh & available

    def _align(self, frame: Frame, previous: Optional[State]) -> tuple[Tensor, Tensor, Tensor, Tensor]:
        ids = frame.track_ids
        batch, slots = frame.visual.values.shape[:2]
        if slots < 1 or len(ids) != batch or any(len(row) != slots for row in ids):
            raise ValueError("use at least one padded slot and matching track IDs")
        for row in ids:
            actual = [key for key in row if key is not None]
            if len(set(actual)) != len(actual):
                raise ValueError("duplicate track in a frame")
        if previous is None:
            zeros = frame.visual.values.new_zeros
            return (zeros(batch, slots, self.config.hidden),
                    torch.zeros((batch, slots), dtype=torch.bool, device=frame.visual.values.device),
                    zeros(batch, self.config.hidden),
                    torch.zeros(batch, dtype=torch.bool, device=frame.visual.values.device))
        if previous.feature_version != frame.feature_version or len(previous.track_ids) != batch:
            raise ValueError("state feature version or batch differs")
        object_rows, seen_rows = [], []
        for b, row in enumerate(ids):
            lookup = {key: i for i, key in enumerate(previous.track_ids[b]) if key is not None}
            object_rows.append(torch.stack([
                previous.objects[b, lookup[key]] if key in lookup
                else torch.zeros_like(previous.objects[b, 0]) for key in row]))
            seen_rows.append(torch.stack([
                previous.object_seen[b, lookup[key]] if key in lookup
                else torch.zeros_like(previous.object_seen[b, 0]) for key in row]))
        return torch.stack(object_rows), torch.stack(seen_rows), previous.scene, previous.scene_seen

    def forward(self, frame: Frame, previous: Optional[State] = None, *,
                carry_state: bool = True) -> tuple[dict[str, Tensor], State]:
        if frame.feature_version != self.config.feature_version:
            raise ValueError("encoder/preprocess feature version differs")
        batch, slots = frame.visual.values.shape[:2]
        dt = frame.dt_seconds
        if dt.shape != (batch,) or not bool(torch.isfinite(dt).all()) or bool((dt < 0).any()):
            raise ValueError("dt must be finite nonnegative seconds per stream")
        if frame.query_known.dtype != torch.bool or frame.query_known.shape != (batch,):
            raise ValueError("query availability must be boolean per stream")
        old_objects, old_seen, old_scene, old_scene_seen = self._align(frame, previous)
        if not carry_state:
            old_objects, old_scene = torch.zeros_like(old_objects), torch.zeros_like(old_scene)
            old_seen, old_scene_seen = torch.zeros_like(old_seen), torch.zeros_like(old_scene_seen)
        slot_mask = torch.tensor([[key is not None for key in row] for row in frame.track_ids],
                                 dtype=torch.bool, device=dt.device)
        visual, visual_available, visual_fresh = self._encode(
            frame.visual, self.visual_encoder, slot_mask)
        global_visual, global_available, global_fresh = self._encode(frame.global_visual, self.global_encoder)
        geometry, geometry_available, geometry_fresh = self._encode(
            frame.geometry, self.geometry_encoder, slot_mask)
        auditory, auditory_available, auditory_fresh = self._encode(frame.auditory, self.auditory_encoder)
        body, body_available, body_fresh = self._encode(frame.body, self.body_encoder)
        observed_now = visual_fresh | geometry_fresh
        available = visual_available | geometry_available
        objects = self.object_cell(torch.cat((visual, geometry), dim=-1),
                                   old_objects, dt[:, None].expand(-1, slots), observed_now)
        seen = old_seen | observed_now
        supported = torch.where(seen[..., None], objects, torch.zeros_like(objects))
        count = seen.sum(dim=1, keepdim=True)
        mean_pool = supported.sum(dim=1) / count.clamp_min(1).to(objects.dtype)
        maximum = objects.masked_fill(~seen[..., None], -torch.finfo(objects.dtype).max).amax(dim=1)
        maximum = torch.where((count > 0), maximum, torch.zeros_like(maximum))
        scene_input = torch.cat((mean_pool, maximum, global_visual, auditory, body,
                                 torch.log1p(count.to(objects.dtype)),
                                 global_available[:, None].to(objects.dtype),
                                 auditory_available[:, None].to(objects.dtype),
                                 body_available[:, None].to(objects.dtype)), dim=-1)
        scene_fresh = observed_now.any(dim=1) | global_fresh | auditory_fresh | body_fresh
        scene = self.scene_cell(scene_input, old_scene, dt, scene_fresh)
        scene_seen = old_scene_seen | scene_fresh
        scene_objects = scene[:, None, :].expand(-1, slots, -1)
        evidence = torch.cat((objects, scene_objects), dim=-1)
        prediction_mean, log_variance = self.prediction(evidence).chunk(2, dim=-1)
        passive = torch.sigmoid(self.passive_head(evidence).squeeze(-1))
        global_mean, global_log_variance = self.global_prediction(scene).chunk(2, dim=-1)
        scene_salience = torch.sigmoid(self.scene_salience_head(scene).squeeze(-1))

        # Query can select future observations; it cannot rewrite current perception.
        # The first profile also blocks the active-loss gradient into perception.
        safe_query = torch.where(frame.query_known[:, None], frame.query, torch.zeros_like(frame.query))
        query = F.silu(self.query_encoder(safe_query))
        active_input = torch.cat((evidence.detach(), query[:, None, :].expand(-1, slots, -1)), dim=-1)
        active = torch.sigmoid(self.active_head(active_input).squeeze(-1))
        search = torch.sigmoid(self.search_head(torch.cat((scene.detach(), query), dim=-1)).squeeze(-1))
        outputs = {
            "fusion": self.fusion_head(scene) * scene_seen[:, None].to(scene.dtype),
            "passive_salience": passive * observed_now.to(passive.dtype),
            "scene_salience": scene_salience * global_fresh.to(scene_salience.dtype),
            "global_prediction_mean": global_mean,
            "global_prediction_log_variance": global_log_variance.clamp(-6.0, 4.0),
            "active_relevance": active * available.to(active.dtype) * frame.query_known[:, None].to(active.dtype),
            "search_priority": search * frame.query_known.to(search.dtype),
            "prediction_mean": prediction_mean,
            "prediction_log_variance": log_variance.clamp(-6.0, 4.0),
            "observed_now": observed_now,
            "evidence_available": available,
            "global_observed_now": global_fresh,
            "history_valid": seen,
            "fusion_has_history": scene_seen,
        }
        state = State(frame.feature_version, frame.track_ids, objects, seen, scene, scene_seen)
        return outputs, state


def masked_gaussian_nll(mean: Tensor, log_variance: Tensor,
                        target: Tensor, known: Tensor) -> Tensor:
    """Per-stream loss; the trainer must then apply the frozen scene weighting."""
    safe_target = torch.where(known, target, mean.detach())
    loss = 0.5 * ((safe_target - mean).square() * torch.exp(-log_variance) + log_variance)
    loss = torch.where(known, loss, torch.zeros_like(loss))
    return loss.flatten(1).sum(dim=1) / known.flatten(1).sum(dim=1).clamp_min(1)
