"""Inactive arrival-aware research adapter. Original production/research files are unchanged."""
from __future__ import annotations
import copy
from dataclasses import asdict
import math
from pathlib import Path
import sys

BELIEF = Path(__file__).resolve().parents[1] / "adaptive-visual-belief"
if str(BELIEF) not in sys.path:
    sys.path.insert(0, str(BELIEF))
import numpy as np
from belief_policy import BeliefPolicy, FeedbackConsumer
from loop import AdaptiveLoop, ObjectState, DetailBudget
from policy import action_grid
from experiment import TaskInputs


def budget_state(budget):
    return dict(calls=budget.calls, call_cap=budget.call_cap, pixels=budget.pixels,
                pixel_cap=budget.pixel_cap, model_calls=budget.model_calls)


def finite(value):
    return float(value) if math.isfinite(value) else None


class ArrivalPolicy(BeliefPolicy):
    """One confirmed-application notice; default off. The original GRU/selector runs once.

    A notice is not consumer metadata. ArrivalLoop sets it only after an entire
    tick with a successful ObjectState.apply_detail has returned normally.
    """
    def __init__(self, network, *, reconsider=False, **kwargs):
        if type(reconsider) is not bool:
            raise ValueError("explicit arrival arm")
        super().__init__(network, **kwargs)
        self.reconsider = reconsider
        self.confirmed_application = None
        self.last_delivery = None
        self.last_reconsidered = False
        self._forced = None
        self.histories, self.contexts, self.trace = {}, [], []
        self.decision_actions = []
        self.decision_busy = False

    def begin_domain(self, stamp):
        super().begin_domain(stamp)
        self.confirmed_application = self.last_delivery = None
        self.last_reconsidered = False
        self._forced = None
        self.histories, self.contexts, self.trace = {}, [], []
        self.decision_actions = []
        self.decision_busy = False

    def force_once(self, action):
        """Research intervention on the next valid capture, after one normal GRU step."""
        if self._forced is not None:
            raise ValueError("one intervention")
        self._forced = copy.deepcopy(action)

    def step(self, views, stamp, relevance, features, budget, detail_busy=False):
        stamp.check()
        if stamp == self.last_stamp:
            return super().step(views, stamp, relevance, features, budget, detail_busy)
        # Match the inherited preconditions before consuming the one RAM notice.
        if self.domain is not None and stamp.domain != self.domain:
            raise ValueError("capture owner must explicitly begin policy domain")
        if self.floor_stamp is not None and (stamp.seq < self.floor_stamp.seq or stamp.t < self.floor_stamp.t):
            raise ValueError("policy capture precedes activation")
        if self.last_stamp is not None and (stamp.seq <= self.last_stamp.seq or stamp.t <= self.last_stamp.t):
            raise ValueError("policy capture order")
        notice, self.confirmed_application = self.confirmed_application, None
        self.last_delivery = (notice if notice is not None and notice.domain == stamp.domain
                              and notice.seq < stamp.seq and notice.t < stamp.t else None)
        due_before = self.next_due
        self.last_reconsidered = bool(self.last_delivery is not None and self.reconsider
                                      and not detail_busy and budget.available())
        if self.last_reconsidered:
            self.next_due = min(self.next_due, stamp.t)
        # Retain the scheduling state before the selector, not before arrival delivery.
        due, full_attempt = self.next_due, self.last_full_attempt
        before = budget_state(budget)
        forced, self._forced = self._forced, None
        request = super().step(views, stamp, relevance, features, budget, detail_busy)
        self.decision_actions = copy.deepcopy(action_grid(views, stamp))
        self.decision_busy = bool(detail_busy)
        if forced is not None:
            if forced not in self.decision_actions:
                raise ValueError("intervention must be an original action at this capture")
            if forced["kind"] != "defer" and (detail_busy or not budget.available()):
                raise ValueError("intervention cannot bypass busy/budget")
            self.next_due, self.last_full_attempt = due, full_attempt
            self.last_action = copy.deepcopy(forced)
            self.next_due = stamp.t + forced["delay"]
            if forced["kind"] == "full":
                self.last_full_attempt = stamp.t
            request = (None if forced["kind"] == "defer" else
                       dict(forced, tier="detail_detector", next_due=self.next_due))
        self.histories = {key: self.histories.get(key, []) + [(v.copy(), m.copy())]
                          for key, (v, m) in self.last_features.items()}
        self.contexts.append(tuple(x.copy() for x in self.last_context))
        self.trace.append(dict(stamp=asdict(stamp), budget_before=before,
            detail_busy=bool(detail_busy), next_due_before=finite(due_before),
            waiting_before=bool(stamp.t + 1e-9 < due_before),
            delivery_applied_at=None if self.last_delivery is None else asdict(self.last_delivery),
            reconsidered=self.last_reconsidered, requested=copy.deepcopy(request),
            selected=copy.deepcopy(self.last_action), next_due_after=finite(self.next_due),
            scores=[dict(slot=k, values=v.tolist()) for k, v in self.last_scores.items()],
            context=dict(values=self.last_context[0].tolist(), known=self.last_context[1].tolist())))
        return request


class ConfirmingScene(ObjectState):
    """Only a normal return from the original application sets this tick-local flag."""
    def __init__(self):
        super().__init__()
        self.applied_this_tick = False

    def apply_detail(self, result, source):
        views = super().apply_detail(result, source)
        self.applied_this_tick = True
        return views


class ArrivalLoop(AdaptiveLoop):
    def __init__(self, policy, consumer, encoder_key, budget=None):
        self.arrival_policy = policy
        # External recognizer/cache is shared across counterfactuals. All causal
        # state, including feedback and pending results, is cloned as one graph.
        self.external_consumer = consumer
        super().__init__(TaskInputs(policy), FeedbackConsumer(consumer, policy.feedback),
                         encoder_key, DetailBudget(6, 6*640*640) if budget is None else budget)
        self.scene = ConfirmingScene()

    def begin_domain(self, stamp):
        super().begin_domain(stamp)
        self.scene.applied_this_tick = False

    def tick(self, frame, rgb, **kwargs):
        previous = self.previous
        policy = self.arrival_policy
        old_notice = policy.confirmed_application
        trace_start = len(policy.trace)
        self.scene.applied_this_tick = False
        succeeded = False
        try:
            result = super().tick(frame, rgb, **kwargs)
            succeeded = True
            return result
        finally:
            fresh_consumed = self.previous == frame.stamp and self.previous != previous
            if fresh_consumed:
                # An error before the policy still consumes that capture; it must
                # not replay an older notice on a later continuation after catch.
                if policy.confirmed_application is old_notice:
                    policy.confirmed_application = None
                if succeeded and self.scene.applied_this_tick:
                    policy.confirmed_application = frame.stamp
            if len(policy.trace) > trace_start:
                policy.trace[-1].update(budget_after=budget_state(self.budget),
                    detail_executed=bool(self.last_result.get("detail_executed", False)),
                    pending_after=self.pending is not None, error=self.last_result.get("error"),
                    application_confirmed=bool(fresh_consumed and succeeded and self.scene.applied_this_tick))
            self.scene.applied_this_tick = False


def clone_loop(loop):
    """Tick-before whole-graph copy; never clone/reload the external device model.

    The frozen network is shared read-only. Its temporary observation context is
    absent between ticks; hidden tensors, clocks, pixels, budget, feedback and
    the consumed/unconsumed application notice are copied together.
    """
    network = loop.arrival_policy.network
    if network._context is not None:
        raise ValueError("clone only between complete ticks")
    return copy.deepcopy(loop, {id(loop.external_consumer): loop.external_consumer,
                                id(network): network})
