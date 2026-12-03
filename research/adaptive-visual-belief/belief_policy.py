"""Research-only causal global context; original action selection remains authoritative."""
from __future__ import annotations
from contextlib import contextmanager
from dataclasses import dataclass
import copy
import math
from pathlib import Path
import sys

LEGACY = Path(__file__).resolve().parents[1] / "adaptive-visual-loop"
if str(LEGACY) not in sys.path:
    sys.path.insert(0, str(LEGACY))
import numpy as np
import torch
from torch import nn
from loop import DetailResult, Stamp, check_domain_switch, local_view_key, box_checked
from policy import CausalValues, FEATURES, FocusPolicy

PROFILE = "observed-global-context-v1"
CONTEXT_FEATURES = (
    "track_count", "observed_fraction", "unknown_fraction",
    "max_position_age", "max_category_age", "min_category_score",
    "last_full_source_age", "last_full_arrival_age", "last_full_detection_count",
    "detail_pending", "remaining_call_fraction", "dt",
)
MODES = ("observed", "masked")


@dataclass(frozen=True)
class Arrival:
    source: Stamp
    available_at: float
    full: bool
    count: int


class ObservationFeedback:
    """At most one in-flight metadata item and the last arrived full-view receipt.

    No pixels, class IDs, relations, truth or durable record are stored here.
    The original loop/consumer owns execution and the result's availability clock.
    """
    def __init__(self):
        self.current = None
        self.pending = None
        self.last_full = None
        self.last_registered = None

    def begin_domain(self, stamp):
        stamp.check()
        check_domain_switch(self.current, stamp)
        self.current = stamp
        self.pending = self.last_full = self.last_registered = None

    def advance(self, stamp):
        stamp.check()
        if self.current is not None:
            if stamp.domain != self.current.domain:
                raise ValueError("explicit feedback domain transition required")
            if stamp != self.current and (stamp.seq <= self.current.seq or stamp.t <= self.current.t):
                raise ValueError("feedback capture order")
        self.current = stamp
        item = self.pending
        if item is not None and item.available_at <= stamp.t:
            if item.full:
                old = self.last_full
                if old is None or (item.source.seq >= old.source.seq and item.source.t >= old.source.t):
                    self.last_full = item
            self.pending = None
        return self.last_full

    def register(self, result):
        if not isinstance(result, DetailResult):
            raise ValueError("actual detail result required")
        source = result.view.parent_stamp
        source.check()
        if source != self.current:
            raise ValueError("result must belong to the actual current request capture")
        if not math.isfinite(result.available_at) or result.available_at < source.t:
            raise ValueError("result availability clock")
        if (result.consumer_kind not in ("synthetic", "rtdetr")
                or type(result.model_calls) is not int or result.model_calls < 0):
            raise ValueError("consumer result metadata")
        for box, category, score in result.detections:
            box_checked(box)
            if type(category) is not int or category < 0 or not math.isfinite(score) or not 0 <= score <= 1:
                raise ValueError("detector output")
        for object_id, held in result.relations:
            if object_id != result.view.object_id or held not in ("held", "not_held", "unknown"):
                raise ValueError("explicit relation binding")
        count = len(result.detections)
        if not 0 <= count <= 16:
            raise ValueError("bounded detector result")
        item = Arrival(source, float(result.available_at),
                       result.view.crop == (0, 0, source.width, source.height), count)
        if self.last_registered is not None and item.source == self.last_registered.source:
            if item != self.last_registered:
                raise ValueError("same capture result metadata changed")
            return  # no second observation from a repeated callback
        if self.pending is not None:
            raise ValueError("original pending result has not arrived")
        self.pending = self.last_registered = item


class FeedbackConsumer:
    """Observe only a validated return from the caller's original consumer."""
    def __init__(self, consumer, feedback):
        self.consumer, self.feedback = consumer, feedback

    @property
    def model_calls(self):
        # AttributeError is intentional when the original synthetic consumer has
        # no counter; DetailBudget then uses the original result.model_calls path.
        return self.consumer.model_calls

    def __call__(self, view):
        result = self.consumer(view)
        if not isinstance(result, DetailResult) or local_view_key(result.view) != local_view_key(view):
            raise ValueError("consumer changed original local view")
        self.feedback.register(result)
        return result


def global_context(views, stamp, feedback, budget, *, detail_busy, previous_stamp):
    """Values describe retained observations, never the true set of scene objects."""
    stamp.check()
    if len(views) > 16:
        raise ValueError("bounded object views")
    evidence = {"track_count": len(views)/16., "detail_pending": float(detail_busy),
                "remaining_call_fraction": ((budget.call_cap-budget.calls)/budget.call_cap
                                            if budget.call_cap else 0.)}
    if budget.calls < 0 or budget.calls > budget.call_cap:
        raise ValueError("actual call budget")
    observed = 0
    position_ages, category_ages, scores = [], [], []
    for view in views:
        if view.visibility not in ("observed", "unknown"):
            raise ValueError("object visibility")
        observed += int(view.visibility == "observed" and view.position is not None
                        and view.position.stamp == stamp)
        for record, output in ((view.position, position_ages), (view.category, category_ages)):
            if record is None:
                continue
            record.stamp.check()
            if (record.stamp.domain != stamp.domain or record.stamp.seq > stamp.seq
                    or record.stamp.t > stamp.t):
                raise ValueError("object evidence clock")
            output.append(stamp.t-record.stamp.t)
        if view.category is not None:
            score = float(view.category.value[1])
            if not math.isfinite(score) or not 0 <= score <= 1:
                raise ValueError("uncalibrated detector score")
            scores.append(score)
    if views:
        evidence.update(observed_fraction=observed/len(views), unknown_fraction=1-observed/len(views))
    if position_ages:
        evidence["max_position_age"] = max(position_ages)
    if category_ages:
        evidence["max_category_age"] = max(category_ages)
    if scores:
        evidence["min_category_score"] = min(scores)
    # Zero tracks alone says nothing about physical absence. Only an actual
    # arrived full result makes its own detection count (including zero) known.
    item = feedback.last_full
    if item is not None:
        if (item.source.domain != stamp.domain or item.source.seq > stamp.seq
                or item.source.t > stamp.t or item.available_at > stamp.t):
            raise ValueError("full observation is not available at this cut")
        evidence.update(last_full_source_age=stamp.t-item.source.t,
                        last_full_arrival_age=stamp.t-item.available_at,
                        last_full_detection_count=item.count/16.)
    if previous_stamp is not None:
        if previous_stamp.domain != stamp.domain or stamp.t <= previous_stamp.t:
            raise ValueError("dt clock")
        evidence["dt"] = stamp.t-previous_stamp.t
    values = np.zeros(len(CONTEXT_FEATURES), np.float32)
    known = np.zeros(len(CONTEXT_FEATURES), bool)
    for index, name in enumerate(CONTEXT_FEATURES):
        if name in evidence:
            value = float(evidence[name])
            if not math.isfinite(value):
                raise ValueError("finite context")
            values[index], known[index] = np.clip(value, -10., 10.), True
    return values, known


class BeliefValues(nn.Module):
    """Same GRU32/eight action heads, explicit extra values+mask input profile.

    Both paired modes have the same parameters and initial tensors. The initial
    old columns/head are copied from CausalValues; new columns start at zero.
    An old checkpoint alone is not a checkpoint for this profile.
    """
    def __init__(self, initial=None, *, mode="observed"):
        super().__init__()
        if mode not in MODES:
            raise ValueError("context mode")
        base = CausalValues() if initial is None else initial
        self.hidden, self.mode = base.hidden, mode
        self.cell = nn.GRUCell(2*(len(FEATURES)+len(CONTEXT_FEATURES)), self.hidden)
        self.head = nn.Linear(self.hidden, 8)
        f, c = len(FEATURES), len(CONTEXT_FEATURES)
        with torch.no_grad():
            self.cell.weight_ih.zero_()
            self.cell.weight_ih[:, :f].copy_(base.cell.weight_ih[:, :f])
            self.cell.weight_ih[:, f+c:2*f+c].copy_(base.cell.weight_ih[:, f:])
            self.cell.weight_hh.copy_(base.cell.weight_hh)
            self.cell.bias_ih.copy_(base.cell.bias_ih)
            self.cell.bias_hh.copy_(base.cell.bias_hh)
            self.head.load_state_dict(base.head.state_dict())
        self._context = None

    @contextmanager
    def observation(self, values, known):
        if self._context is not None:
            raise ValueError("nested policy observation")
        device = self.cell.weight_ih.device
        self._context = (torch.as_tensor(values, device=device), torch.as_tensor(known, device=device))
        try:
            yield
        finally:
            self._context = None

    def forward(self, values, known, previous, context_values=None, context_known=None):
        if context_values is None or context_known is None:
            if context_values is not None or context_known is not None or self._context is None:
                raise ValueError("explicit context and mask required")
            context_values, context_known = self._context
        if (values.shape != known.shape or values.shape[-1] != len(FEATURES)
                or context_values.shape != context_known.shape or context_values.shape[-1] != len(CONTEXT_FEATURES)
                or known.dtype != torch.bool or context_known.dtype != torch.bool):
            raise ValueError("belief feature shape/mask")
        context_values = torch.broadcast_to(context_values, (*values.shape[:-1], len(CONTEXT_FEATURES)))
        context_known = torch.broadcast_to(context_known, context_values.shape)
        if not torch.isfinite(values[known]).all() or not torch.isfinite(context_values[context_known]).all():
            raise ValueError("known context is not finite")
        if self.mode == "masked":
            context_known = torch.zeros_like(context_known)
        clean = torch.where(known, values, torch.zeros_like(values))
        context = torch.where(context_known, context_values, torch.zeros_like(context_values))
        current = self.cell(torch.cat((clean, context, known.to(clean.dtype), context_known.to(clean.dtype)), -1), previous)
        return self.head(current), current


class BeliefPolicy(FocusPolicy):
    """Only the observed input changes. Original action/grid/budget/once code runs."""
    def __init__(self, network, feedback=None, **kwargs):
        if not isinstance(network, BeliefValues):
            raise TypeError("belief profile network required")
        super().__init__(network, **kwargs)
        self.feedback = ObservationFeedback() if feedback is None else feedback
        self.last_context = None

    def begin_domain(self, stamp):
        # Prevalidate both before mutating either RAM state.
        check_domain_switch(self.feedback.current, stamp)
        super().begin_domain(stamp)
        self.feedback.begin_domain(stamp)
        self.last_context = None

    def step(self, views, stamp, relevance, features, budget, detail_busy=False):
        stamp.check()
        if stamp == self.last_stamp:
            return super().step(views, stamp, relevance, features, budget, detail_busy)
        if self.domain is not None and stamp.domain != self.domain:
            raise ValueError("capture owner must explicitly begin policy domain")
        if self.floor_stamp is not None and (stamp.seq < self.floor_stamp.seq or stamp.t < self.floor_stamp.t):
            raise ValueError("policy capture precedes activation")
        previous = self.last_stamp
        if previous is not None and (stamp.seq <= previous.seq or stamp.t <= previous.t):
            raise ValueError("policy capture order")
        preview = copy.copy(self.feedback)
        preview.advance(stamp)
        values, known = global_context(views, stamp, preview, budget,
                                      detail_busy=detail_busy, previous_stamp=previous)
        self.feedback.current, self.feedback.pending, self.feedback.last_full = (
            preview.current, preview.pending, preview.last_full)
        self.last_context = (values.copy(), known.copy())
        with self.network.observation(values, known):
            return super().step(views, stamp, relevance, features, budget, detail_busy)
