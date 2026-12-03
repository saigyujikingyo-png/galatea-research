"""Finite, causal recurrent attention. Targets and future truth never enter step()."""
from __future__ import annotations
import math
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from loop import _rect, check_domain_switch

FEATURES = ("position_age", "category_age", "area", "motion", "novelty",
            "urgency", "task_relevance", "visible", "correction", "load")
DELAYS = (1/30, .1, .5, 2.)
ARMS = ("fixed", "time", "space", "joint")


def expand_box(box, scale):
    x, y, w, h = box
    cx, cy = x+w/2, y+h/2
    x0, y0 = max(0., cx-w*scale/2), max(0., cy-h*scale/2)
    x1, y1 = min(1., cx+w*scale/2), min(1., cy+h*scale/2)
    return x0, y0, x1-x0, y1-y0


def action_grid(views, stamp):
    """Scale changes coverage, not detector resolution. Pixel-equivalent crops collapse."""
    actions, seen = [], set()
    for delay_index, delay in enumerate(DELAYS):
        actions.append(dict(kind="defer", object_id=None, roi=None, scale=None,
                            delay=delay, slot=None, head=delay_index, pixels=0))
        actions.append(dict(kind="full", object_id=None, roi=(0.,0.,1.,1.), scale=None,
                            delay=delay, slot=None, head=4+delay_index, pixels=640*640))
        seen.add(((0,0,stamp.width,stamp.height), delay))
    for view in views:
        if view.visibility != "observed" or not view.position or view.position.stamp != stamp:
            continue
        for scale_index, scale in enumerate((1,2)):
            box = expand_box(view.position.value, scale)
            crop = _rect(box, (stamp.height,stamp.width))
            # All recognizer outputs are remapped into the common scene; identical
            # pixels need one action even if two proposed object slots overlap.
            for delay_index, delay in enumerate(DELAYS):
                if (crop,delay) in seen:
                    continue
                seen.add((crop,delay))
                actions.append(dict(kind="local", object_id=view.object_id, roi=box,
                    scale=scale, delay=delay, slot=view.object_id,
                    head=scale_index*4+delay_index, pixels=640*640))
    return actions


class CausalValues(nn.Module):
    def __init__(self, hidden=32):
        super().__init__()
        self.hidden = hidden
        self.cell = nn.GRUCell(2*len(FEATURES), hidden)
        self.head = nn.Linear(hidden, 8)

    def forward(self, values, known, previous):
        if values.shape != known.shape or values.shape[-1] != len(FEATURES):
            raise ValueError("feature shape")
        if not torch.isfinite(values[known]).all():
            raise ValueError("known feature is not finite")
        clean = torch.where(known, values, torch.zeros_like(values))
        current = self.cell(torch.cat((clean, known.to(clean.dtype)), dim=-1), previous)
        return self.head(current), current


def value_loss(predicted, target, valid, ranking_weight=.2, tie_tolerance=1e-6):
    """Huber + masked tied-best CE. Unmeasured actions are not negative examples."""
    if predicted.shape != target.shape or target.shape != valid.shape or predicted.ndim != 2:
        raise ValueError("target shape")
    if not torch.isfinite(target[valid]).all() or not torch.isfinite(predicted[valid]).all():
        raise ValueError("valid target/value")
    if not valid.any():
        return predicted.sum()*0
    clean = torch.where(valid, target, torch.zeros_like(target))
    regression = F.smooth_l1_loss(predicted[valid], clean[valid])
    rows = valid.any(-1)
    p, y, m = predicted[rows], clean[rows], valid[rows]
    highest = y.masked_fill(~m, -torch.inf).max(-1, keepdim=True).values
    optimal = m & (y >= highest-tie_tolerance)
    logp = F.log_softmax(p.masked_fill(~m, -torch.inf), dim=-1)
    # Avoid 0 * -inf for masked actions, in both forward and backward.
    ranking = -(logp.masked_fill(~optimal, 0).sum(-1) / optimal.sum(-1)).mean()
    return regression + ranking_weight*ranking


def observed_features(view, stamp, relevance, extra):
    values = np.zeros(len(FEATURES),dtype=np.float32)
    known = np.zeros(len(FEATURES),dtype=bool)
    evidence = {}
    if view is not None:
        evidence["visible"] = float(view.visibility == "observed")
        if view.position:
            evidence["position_age"] = stamp.t-view.position.stamp.t
            evidence["area"] = view.position.value[2]*view.position.value[3]
        if view.category:
            evidence["category_age"] = stamp.t-view.category.stamp.t
        if view.object_id in relevance:
            evidence["task_relevance"] = relevance[view.object_id]
    for name in ("motion","novelty","urgency","correction","load"):
        if name in extra and extra[name] is not None:
            evidence[name] = extra[name]
    for i,name in enumerate(FEATURES):
        if name in evidence and evidence[name] is not None:
            value = float(evidence[name])
            if not math.isfinite(value):
                raise ValueError("observed feature")
            values[i], known[i] = np.clip(value,-10,10), True
    return values,known


class FocusPolicy:
    def __init__(self, network, arm="joint", fixed_period=.5, review_period=2.):
        if arm not in ARMS or fixed_period not in DELAYS or review_period <= 0:
            raise ValueError("policy settings")
        self.network, self.arm = network, arm
        self.fixed_period, self.review_period = fixed_period, review_period
        self.states, self.last_features, self.last_scores = {}, {}, {}
        self.last_stamp, self.last_action = None, None
        self.next_due, self.last_full_attempt = -math.inf,-math.inf
        self.updates = 0
        self.last_candidates = []
        self.domain = None
        self.floor_stamp = None

    def begin_domain(self, stamp):
        check_domain_switch(self.last_stamp or self.floor_stamp,stamp)
        self.domain,self.floor_stamp = stamp.domain,stamp
        self.states.clear()
        self.last_features.clear()
        self.last_scores.clear()
        self.last_stamp,self.last_action = None,None
        self.next_due,self.last_full_attempt = -math.inf,-math.inf
        self.last_candidates = []


    def step(self, views, stamp, relevance, features, budget, detail_busy=False):
        stamp.check()
        if stamp == self.last_stamp:
            return None  # A consumed capture cannot produce another executable action.
        if self.domain is not None and stamp.domain != self.domain:
            raise ValueError("capture owner must explicitly begin policy domain")
        if self.floor_stamp is not None and (stamp.seq < self.floor_stamp.seq or stamp.t < self.floor_stamp.t):
            raise ValueError("policy capture precedes activation")
        if self.last_stamp is not None and (stamp.seq <= self.last_stamp.seq or stamp.t <= self.last_stamp.t):
            raise ValueError("policy capture order")
        self.domain = stamp.domain
        self.last_stamp = stamp
        device = next(self.network.parameters()).device
        keys = {None} | {v.object_id for v in views}
        self.states = {k:v for k,v in self.states.items() if k in keys}
        self.last_features, self.last_scores = {}, {}
        with torch.inference_mode():
            for view in (None, *views):
                key = view.object_id if view else None
                values, known = observed_features(view,stamp,relevance,features.get(key,{}))
                x = torch.as_tensor(values,device=device).unsqueeze(0)
                m = torch.as_tensor(known,device=device).unsqueeze(0)
                h = self.states.get(key,torch.zeros(1,self.network.hidden,device=device))
                score,h = self.network(x,m,h)
                self.states[key] = h
                self.last_features[key] = (values.copy(),known.copy())
                self.last_scores[key] = score[0].cpu().numpy().copy()
        self.updates += 1
        actions = action_grid(views,stamp)
        if self.arm in ("fixed","time"):
            actions = [a for a in actions if a["kind"] != "local"]
        if self.arm in ("fixed","space"):
            actions = [a for a in actions if a["kind"] != "defer" and a["delay"] == self.fixed_period]
        if detail_busy or not budget.available():
            actions = [a for a in actions if a["kind"] == "defer"]
        self.last_candidates = actions
        if stamp.t+1e-9 < self.next_due or not actions:
            self.last_action = None
            return None
        if not detail_busy and budget.available() and stamp.t-self.last_full_attempt >= self.review_period:
            actions = [a for a in actions if a["kind"] == "full"]
        if not actions:
            return None
        chosen = actions[0] if self.arm == "fixed" else max(
            actions,key=lambda a:float(self.last_scores[a["slot"]][a["head"]]))
        self.last_action = chosen
        self.next_due = stamp.t+chosen["delay"]
        if chosen["kind"] == "defer":
            return None
        if chosen["kind"] == "full":
            self.last_full_attempt = stamp.t
        return dict(chosen,tier="detail_detector",next_due=self.next_due)
