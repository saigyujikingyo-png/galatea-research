"""Research-only roll-in comparison; no product runtime or old result is changed."""
from __future__ import annotations
import copy
from dataclasses import replace
import hashlib
import json
import math
from pathlib import Path
import statistics
import sys

ARRIVAL = Path(__file__).resolve().parents[1] / "adaptive-visual-arrival"
if str(ARRIVAL) not in sys.path:
    sys.path.insert(0, str(ARRIVAL))
import arrival_experiment as prior
from arrival_runtime import clone_loop
from belief_policy import CONTEXT_FEATURES
from loop import DetailResult, local_view_key
import numpy as np
import torch


def check_cpu_policy(network):
    prior._check_pi(network)
    if any(p.device.type != "cpu" or p.dtype != torch.float32 for p in network.parameters()):
        raise ValueError("all policy inference must use CPU FP32")
    if network._context is not None:
        raise ValueError("policy must be between observations")


def freeze_delay(path, *, expected_sha256, training_sessions, last_training_call, encoder_key):
    """Choose the median of a frozen OLD training-only native-forward prefix.

    No model invocation, cache preload or dev/test latency is used. Keep full
    binary64 precision; delta_hex is the reproducible floating-point identity.
    """
    raw = Path(path).read_bytes()
    if hashlib.sha256(raw).hexdigest() != expected_sha256:
        raise ValueError("old native receipt changed")
    if not training_sessions or type(last_training_call) is not int or last_training_call <= 0:
        raise ValueError("explicit training prefix required")
    selected, indices = [], []
    for line in raw.decode("utf-8").splitlines():
        row = json.loads(line)
        call = row["model_call"]
        if type(call) is not int or call < 1:
            raise ValueError("native forward index")
        if call > last_training_call:
            continue
        if (row["parent"]["session"] not in training_sessions
                or row["resize"] != [640, 640] or row["encoder_key"] != encoder_key):
            raise ValueError("training prefix/specification mismatch")
        latency = float(row["available_at"]) - float(row["parent"]["t"])
        if not math.isfinite(latency) or latency <= 0:
            raise ValueError("positive training-only latency required")
        selected.append(latency)
        indices.append(call)
    if indices != list(range(1, last_training_call + 1)):
        raise ValueError("complete unique native training prefix required")
    delta = statistics.median(selected)
    return dict(source_sha256=expected_sha256, rule="median-all-first-native-training-forwards",
                training_sessions=sorted(training_sessions), last_training_call=last_training_call,
                sample_count=len(selected), delta=delta, delta_hex=delta.hex(),
                encoder_key=encoder_key, resize=[640, 640])


class FixedArrivalConsumer:
    """Change only the simulated arrival clock after the original cache/consumer.

    The caller still owns native timing, cache receipts and physical-forward caps.
    A cache hit still consumes the loop's logical calls/pixels.
    """
    def __init__(self, consumer, *, delta, encoder_key):
        if not math.isfinite(delta) or delta <= 0 or not encoder_key:
            raise ValueError("one positive frozen delay and encoder")
        self.consumer, self.delta, self.encoder_key = consumer, float(delta), encoder_key

    @property
    def model_calls(self):
        return self.consumer.model_calls

    def __call__(self, view):
        if view.resize != (640, 640) or view.encoder_key != self.encoder_key:
            raise ValueError("unmeasured processing specification")
        result = self.consumer(view)
        if not isinstance(result, DetailResult) or local_view_key(result.view) != local_view_key(view):
            raise ValueError("original crop binding changed")
        return replace(result, available_at=view.parent_stamp.t + self.delta)


def rebuild_pi(loop, pi, *, require_live_match=False):
    """Replace only network/hidden, with pre-intervention causal history.

    This does not tick, select, call the recognizer, advance feedback or consume
    a notice. Histories retain only each live slot's current lifetime; contexts
    retain the corresponding complete domain prefix.
    """
    check_cpu_policy(pi)
    policy = loop.arrival_policy
    if loop.policy.policy is not policy or loop.consumer.feedback is not policy.feedback:
        raise ValueError("broken original causal graph")
    if loop.consumer.consumer is not loop.external_consumer:
        raise ValueError("broken original consumer graph")
    if policy._forced is not None:
        raise ValueError("rebuild before the intervention")
    contexts = policy.contexts
    histories = policy.histories
    if len(contexts) != len(policy.trace) or (contexts and
            (None not in histories or len(histories[None]) != len(contexts))):
        raise ValueError("complete pre-intervention history")
    if set(histories) != set(policy.states):
        raise ValueError("current slot lifetime mismatch")
    states = {}
    with torch.inference_mode():
        for key, history in histories.items():
            if not history or len(history) > len(contexts):
                raise ValueError("slot birth prefix")
            h = torch.zeros(1, pi.hidden, dtype=torch.float32, device="cpu")
            offset = len(contexts) - len(history)
            for index, (values, known) in enumerate(history, offset):
                cv, cm = contexts[index]
                with pi.observation(cv, cm):
                    _, h = pi(torch.as_tensor(values).unsqueeze(0),
                              torch.as_tensor(known).unsqueeze(0), h)
            states[key] = h
    matched = set(states) == set(policy.states) and all(
        torch.equal(h, policy.states[key]) for key, h in states.items())
    if require_live_match and not matched:
        raise ValueError("same-path live pi/rebuilt pi hidden mismatch")
    # Nothing else in the loop is replaced; shared TaskInputs and feedback links survive.
    policy.network, policy.states = pi, states
    return dict(prefix_frames=len(contexts), live_slots=len(states),
                recurrent_slot_ticks=sum(map(len, histories.values())),
                live_pi_match=matched if require_live_match else None)


def continuation_cut(cut, pi, *, require_live_match=False):
    rebuilt = dict(cut, loop=clone_loop(cut["loop"]))
    receipt = rebuild_pi(rebuilt["loop"], pi, require_live_match=require_live_match)
    return rebuilt, receipt


def coverage(trace):
    """Prescribed slots, with missing first-arrival cases retained in the denominator."""
    arrivals = [row for row in trace if row.get("delivery_applied_at") is not None]
    seq30 = next((row for row in trace if row["stamp"]["seq"] == 30), None)
    result = {}
    for name, row in (("seq30", seq30), ("first_arrival", arrivals[0] if arrivals else None)):
        if row is None:
            result[name] = dict(present=False)
            continue
        c = row["context"]
        i = CONTEXT_FEATURES.index("last_full_arrival_age")
        result[name] = dict(present=True, seq=row["stamp"]["seq"], t=row["stamp"]["t"],
            remaining_calls=6-row["budget_before"]["calls"],
            exhausted=row["budget_before"]["calls"] == 6,
            pending_before_selection=row["detail_busy"], pending_after_tick=row["pending_after"],
            last_full_arrival_age_known=bool(c["known"][i]),
            last_full_arrival_age=float(c["values"][i]) if c["known"][i] else None,
            selected=copy.deepcopy(row["selected"]), reconsidered=row["reconsidered"])
    return result
