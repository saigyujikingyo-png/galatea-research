"""Causal finite-history observation alignment with an optional 52-parameter gain.

Research only: encoded48 is unchanged; raw age_ms and a local elapsed clock are
an additional explicit seam. Unknown ages must not be invented as zero. No
teacher/audit input, native Host integration, backward extrapolation or replay.
The transport is the homogeneous held-flow decay of an innovation drive, NOT
the Jacobian of later target/rate changes, corrections or nonlinear bounds.
"""
from __future__ import annotations

import array
import math
from pathlib import Path
import sys
from typing import NamedTuple

sys.dont_write_bytecode = True
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "research/affect-core"))
import torch
from torch import nn
from model import (HeldHistoryObservationFlow, _held_flow, _held_finite,
                   decoded, normalized, snapshot, write_tensor_file)
from protocol import (HELD_HISTORY_FLOW_TENSOR_ORDER, MAX_ARTIFACT, SCHEMA,
                      require, digest, file_digest, read_json, write_json)

FORMAT = "affect-aligned-gain-observation-flow-v1"
CAPACITY = 64
CONTINUOUS = tuple(j for j in range(16) if j not in (2, 3, 10))
BASE_ORDER = HELD_HISTORY_FLOW_TENSOR_ORDER + ("innovation_K",)
MAX_MS = 9007199254740991
AGE_LOG = math.log1p(3600000)
DIAGNOSTIC_NAMES = ("new_samples", "delayed_new_samples", "reordered_new_samples",
                    "duplicate_samples", "off_grid_samples", "out_of_window_samples",
                    "direct_correction_slots")


class AlignedGainState(NamedTuple):
    """Caller-owned state; every step/clone/reset is out of place and keeps BPTT.

    Anchors retain the first pre-observation normalized prediction at each
    event timestamp. seen is per (anchor, slot), including first initialization.
    Pure ticks neither insert nor evict anchors. diagnostics is PER CALL, [B,7],
    and counts slots (all 16 except direct_correction_slots, continuous 13).
    """
    h: torch.Tensor
    mu: torch.Tensor
    tau: torch.Tensor
    initialized: torch.Tensor
    elapsed_since_observation_ms: torch.Tensor
    now_ms: torch.Tensor
    anchor_ms: torch.Tensor
    prior: torch.Tensor
    log_survival: torch.Tensor
    valid: torch.Tensor
    seen: torch.Tensor
    cursor: torch.Tensor
    last_arrival_ms: torch.Tensor
    has_arrival: torch.Tensor
    diagnostics: torch.Tensor

    def clone(self):
        return AlignedGainState(*(value.clone() for value in self))

    def reset(self, mask=None):
        if mask is not None:
            require(isinstance(mask, torch.Tensor) and mask.dtype == torch.bool and
                    mask.shape == self.initialized.shape and mask.device == self.h.device,
                    "ALIGNED_RESET_MASK")
        cleared = [torch.full_like(value, 60000) if name == "tau" else torch.zeros_like(value)
                   for name, value in zip(self._fields, self)]
        if mask is None:
            return AlignedGainState(*cleared)
        return AlignedGainState(*(torch.where(mask.reshape((-1,) + (1,) * (value.ndim - 1)), zero, value)
                                  for value, zero in zip(self, cleared)))


class AlignedGainObservationFlow(HeldHistoryObservationFlow):
    """A/U share all admission, deduplication, transport and gradient rules.

    aligned=True uses the immutable measurement-time prior; False uses the
    immutable arrival-time prior. Multiple calls at the same timestamp reuse
    that timestamp's FIRST anchor, even after initialization/correction. The
    optional return_current is instead this call's actual pre-correction h
    readout, as in J. Post-observation current is decoded(head(new_state.h)).

    g_j = 2 sigmoid(theta_j dot [1, age, abs(residual), arrival_gap]), initially 1.
    The sigmoid is bounded away from machine zero/one. Gap is time since this
    slot's previous accepted first arrival (first gap=0), not sample-time order.
    Fixed gain registers no gain parameter. Full encoded48 updates context even
    for duplicate, delayed, off-grid or evicted samples; only direct innovation
    is restricted. History absence cannot be classified as new or duplicate.
    """
    def __init__(self, hidden_size, *, aligned: bool, learned_gain: bool):
        require(type(aligned) is bool and type(learned_gain) is bool, "ALIGNED_FLAGS")
        super().__init__(hidden_size)
        self.aligned, self.learned_gain = aligned, learned_gain
        self.innovation_K = nn.Parameter(torch.zeros(hidden_size, 16))
        if learned_gain:
            self.gain_theta = nn.Parameter(torch.zeros(len(CONTINUOUS), 4))

    def initial(self, batch):
        base = super().initial(batch)
        h, device = base.h, base.h.device
        def zeros(shape, dtype):
            return torch.zeros(shape, dtype=dtype, device=device)
        return AlignedGainState(*base, zeros((batch,), torch.float64),
            zeros((batch, CAPACITY), torch.float64), h.new_zeros((batch, CAPACITY, 16)),
            h.new_zeros((batch, CAPACITY, self.hidden_size)), zeros((batch, CAPACITY), torch.bool),
            zeros((batch, CAPACITY, 16), torch.bool), zeros((batch,), torch.int64),
            zeros((batch, 16), torch.float64), zeros((batch, 16), torch.bool),
            zeros((batch, len(DIAGNOSTIC_NAMES)), torch.int64))

    def _validate(self, inputs, state, elapsed_ms, age_ms, event, reset, return_current):
        require(isinstance(state, AlignedGainState) and isinstance(state.h, torch.Tensor) and
                state.h.ndim == 2 and state.h.shape[1] == self.hidden_size, "ALIGNED_STATE")
        batch, ref = state.h.shape[0], self.input.weight
        require(batch > 0 and all(type(v) is bool for v in (event, reset, return_current)), "STEP_FLAGS")
        for value, shape in ((inputs, (batch, 48)), (state.h, (batch, self.hidden_size)),
                             (state.mu, (batch, self.hidden_size)), (state.tau, (batch, self.hidden_size)),
                             (state.prior, (batch, CAPACITY, 16)),
                             (state.log_survival, (batch, CAPACITY, self.hidden_size))):
            require(isinstance(value, torch.Tensor) and value.shape == shape and
                    value.device == ref.device and value.dtype == ref.dtype and
                    value.dtype in (torch.float32, torch.float64), "ALIGNED_TENSOR")
            _held_finite(value)
        for value, shape, dtype in (
                (elapsed_ms, (batch,), torch.float64), (age_ms, (batch, 16), torch.float64),
                (state.elapsed_since_observation_ms, (batch,), torch.float64),
                (state.now_ms, (batch,), torch.float64), (state.anchor_ms, (batch, CAPACITY), torch.float64),
                (state.last_arrival_ms, (batch, 16), torch.float64),
                (state.initialized, (batch,), torch.bool), (state.valid, (batch, CAPACITY), torch.bool),
                (state.seen, (batch, CAPACITY, 16), torch.bool), (state.has_arrival, (batch, 16), torch.bool),
                (state.cursor, (batch,), torch.int64),
                (state.diagnostics, (batch, len(DIAGNOSTIC_NAMES)), torch.int64)):
            require(isinstance(value, torch.Tensor) and value.shape == shape and value.dtype == dtype and
                    value.device == ref.device, "ALIGNED_METADATA")
            if dtype == torch.float64:
                require(bool((torch.isfinite(value) & (value >= 0) & (value <= MAX_MS)).all()), "ALIGNED_TIME")
        require(bool(((state.tau >= 1000) & (state.tau <= 3600000)).all()), "TAU_RANGE")
        require(bool(((state.cursor >= 0) & (state.cursor < CAPACITY)).all()) and
                not bool((state.seen & ~state.valid[:, :, None]).any()) and
                not bool((state.valid & (state.anchor_ms > state.now_ms[:, None])).any()) and
                not bool((state.has_arrival & (state.last_arrival_ms > state.now_ms[:, None])).any()) and
                bool((state.log_survival <= 0).all()), "ALIGNED_HISTORY")
        values, masks, ages = inputs[:, :16], inputs[:, 16:32], inputs[:, 32:]
        lower = inputs.new_tensor([-1 if j in (5, 11) else 0 for j in range(16)])
        require(bool((((masks == 0) | (masks == 1)) & (values >= lower) & (values <= 1) &
                      ((masks != 0) | (values == 0)) & (ages >= 0) & (ages <= 1)).all()), "ALIGNED_INPUT")
        expected = (torch.log1p(age_ms) / AGE_LOG).clamp(max=1).to(inputs.dtype)
        # Raw time is authoritative; tolerance only covers log/cast rounding.
        require(bool(((ages - expected).abs() <= 2e-7).all()) and
                bool(((ages == 0) == (age_ms == 0)).all()), "ALIGNED_AGE_ENCODING")
        return batch

    def step(self, inputs, state, elapsed_ms, *, age_ms, event=True, reset=False, return_current=False):
        batch = self._validate(inputs, state, elapsed_ms, age_ms, event, reset, return_current)
        if reset:
            state = state.reset()
        clock = state.elapsed_since_observation_ms + elapsed_ms
        now = state.now_ms + elapsed_ms
        require(bool((torch.isfinite(clock) & (clock <= MAX_MS) & torch.isfinite(now) & (now <= MAX_MS)).all()),
                "ALIGNED_CLOCK")
        hidden = _held_flow(state.h, state.mu, state.tau, elapsed_ms.to(inputs.dtype))
        target, tau, initialized = state.mu, state.tau, state.initialized
        anchors, prior, valid, seen, cursor = state.anchor_ms, state.prior, state.valid, state.seen, state.cursor
        # Accumulate the actual successive held-rate segments. No backward
        # extrapolation with the current tau, and no detached learned path.
        survival = _held_finite(torch.where(valid[:, :, None], state.log_survival -
                    elapsed_ms.to(inputs.dtype)[:, None, None] / state.tau[:, None, :],
                    torch.zeros_like(state.log_survival)))
        last_arrival, has_arrival = state.last_arrival_ms, state.has_arrival
        diagnostics = torch.zeros_like(state.diagnostics)
        current_observation = None
        if event:
            current = normalized(_held_finite(decoded(_held_finite(self.head(hidden)))))
            at_now = valid & (anchors == now[:, None])
            insert = ~at_now.any(dim=1)
            positions = torch.arange(CAPACITY, device=inputs.device)[None, :]
            replace = insert[:, None] & (positions == cursor[:, None])
            anchors = torch.where(replace, now[:, None], anchors)
            prior = torch.where(replace[:, :, None], current[:, None, :], prior)
            survival = torch.where(replace[:, :, None], torch.zeros_like(survival), survival)
            valid = valid | replace
            seen = seen & ~replace[:, :, None]
            cursor = torch.where(insert, (cursor + 1) % CAPACITY, cursor)
            now_index = (valid & (anchors == now[:, None])).long().argmax(dim=1)
            arrival_prior = prior.gather(1, now_index[:, None, None].expand(batch, 1, 16)).squeeze(1)

            values, masks, ages = inputs[:, :16], inputs[:, 16:32].bool(), inputs[:, 32:]
            sample = now[:, None] - age_ms
            matched = valid[:, :, None] & (anchors[:, :, None] == sample[:, None, :])
            found = matched.any(dim=1)
            index = matched.long().argmax(dim=1)
            already_seen = (seen & matched).any(dim=1)
            new = masks & found & ~already_seen
            duplicate = masks & found & already_seen
            oldest = torch.where(valid, anchors, torch.full_like(anchors, float("inf"))).min(dim=1).values
            outwindow = masks & ~found & (sample < oldest[:, None])
            offgrid = masks & ~found & ~outwindow
            previous_max = torch.where(seen, anchors[:, :, None],
                                       torch.full_like(anchors[:, :, None], -1)).amax(dim=1)
            reordered = new & (sample < previous_max)
            continuous = inputs.new_tensor([j in CONTINUOUS for j in range(16)], dtype=torch.bool)
            direct = new & continuous & initialized[:, None]
            diagnostics = torch.stack([v.sum(dim=1) for v in (new, new & (age_ms > 0), reordered,
                                      duplicate, offgrid, outwindow, direct)], dim=1)
            measurement_prior = prior.gather(1, index[:, None, :]).squeeze(1)
            reference = measurement_prior if self.aligned else arrival_prior
            residual = _held_finite(normalized(values) - reference)[:, CONTINUOUS]
            gap = torch.where(has_arrival, now[:, None] - last_arrival, torch.zeros_like(last_arrival))
            gap_feature = (torch.log1p(gap) / AGE_LOG).clamp(max=1).to(inputs.dtype)[:, CONTINUOUS]
            if self.learned_gain:
                features = torch.stack((torch.ones_like(residual), ages[:, CONTINUOUS], residual.abs(), gap_feature), dim=-1)
                logits = _held_finite((features * self.gain_theta[None, :, :]).sum(dim=-1))
                eps = torch.finfo(inputs.dtype).eps
                gain = 2 * torch.sigmoid(logits).clamp(min=eps, max=1-eps)
            else:
                gain = torch.ones_like(residual)
            weights = _held_finite(direct[:, CONTINUOUS] * residual * gain)
            transported = torch.exp(survival.gather(1, index[:, CONTINUOUS, None].expand(batch, len(CONTINUOUS), self.hidden_size)))
            drive = _held_finite((transported * weights[:, :, None] *
                                 self.innovation_K[:, CONTINUOUS].t()[None, :, :]).sum(dim=1))
            corrected = _held_finite(hidden + (1 - hidden.abs()) * torch.tanh(drive))

            indices = torch.nonzero(masks.any(dim=1), as_tuple=False).flatten()
            if indices.numel():
                if return_current:
                    current_observation = {"indices": indices, "prediction": current[indices],
                                           "initialized": initialized[indices]}
                encoded = torch.tanh(_held_finite(self.input(inputs[indices])))
                context = torch.tanh(_held_finite(self.context(encoded)))
                new_target = torch.tanh(_held_finite(self.target(context)))
                interval = torch.log1p(clock[indices].to(inputs.dtype) / 1000.)
                history = torch.tanh(_held_finite(nn.functional.linear(hidden[indices], self.history_V) +
                                    interval[:, None] * self.history_dt + self.history_bias))
                logits = _held_finite(self.rate(context) + nn.functional.linear(history, self.history_U))
                new_tau = _held_finite(1000. + 3599000. * torch.sigmoid(logits))
                hidden = hidden.index_copy(0, indices, torch.where(initialized[indices, None], corrected[indices], encoded))
                target = target.index_copy(0, indices, new_target)
                tau = tau.index_copy(0, indices, new_tau)
                initialized = initialized.index_fill(0, indices, True)
                clock = clock.index_fill(0, indices, 0.)
            # Consume matched first arrivals even on first initialization. All
            # updates are out of place: quiet branches and autograd own old state.
            seen = seen | (matched & new[:, None, :])
            last_arrival = torch.where(new, now[:, None], last_arrival)
            has_arrival = has_arrival | new
        forecast = _held_flow(hidden, target, tau, inputs.new_full((batch,), 15000))
        prediction = _held_finite(decoded(_held_finite(self.head(forecast))))
        new_state = AlignedGainState(hidden, target, tau, initialized, clock, now, anchors, prior,
                                     survival, valid, seen, cursor, last_arrival, has_arrival, diagnostics)
        return (prediction, new_state, current_observation) if return_current else (prediction, new_state)

    def export_tensors(self):
        tensors = {**super().export_tensors(), "innovation_K": self.innovation_K}
        return {**tensors, "gain_theta": self.gain_theta} if self.learned_gain else tensors


def export_model(directory, model, tensors):
    require(type(model) is AlignedGainObservationFlow and
            type(model.aligned) is bool and type(model.learned_gain) is bool, "ALIGNED_MODEL")
    expected = model.export_tensors()
    require(tuple(tensors) == tuple(expected) and all(isinstance(tensors[n], torch.Tensor) and
            tensors[n].shape == v.shape for n, v in expected.items()), "ALIGNED_TENSORS")
    directory = Path(directory)
    directory.mkdir()
    write_tensor_file(directory / "weights.f32le", tensors)
    manifest = {"format": FORMAT, "featureSchema": SCHEMA, "hiddenSize": model.hidden_size,
                "historyCapacity": CAPACITY, "aligned": model.aligned, "learnedGain": model.learned_gain,
                "weightsSha256": file_digest(directory / "weights.f32le")}
    write_json(directory / "manifest.json", manifest)
    return manifest


def load_model(directory, expected_sha256, *, aligned: bool, learned_gain: bool):
    require(type(aligned) is bool and type(learned_gain) is bool, "ALIGNED_FLAGS")
    directory = Path(directory)
    manifest = read_json(directory / "manifest.json", 4096)
    require(isinstance(manifest, dict) and set(manifest) == {"format", "featureSchema", "hiddenSize",
            "historyCapacity", "aligned", "learnedGain", "weightsSha256"} and
            manifest["format"] == FORMAT and manifest["featureSchema"] == SCHEMA and
            type(manifest["historyCapacity"]) is int and manifest["historyCapacity"] == CAPACITY and
            type(manifest["aligned"]) is bool and manifest["aligned"] == aligned and
            type(manifest["learnedGain"]) is bool and manifest["learnedGain"] == learned_gain and
            manifest["weightsSha256"] == expected_sha256, "ALIGNED_MANIFEST")
    size = manifest["hiddenSize"]
    require(type(size) is int and 8 <= size <= 1792, "HIDDEN_SIZE")
    shapes = ((size,48),(size,),(size,size),(size,),(size,size),(size,),
              (size,size),(size,),(16,size),(16,),(size,8),(8,size),(8,),(8,),(size,16))
    if learned_gain:
        shapes += ((len(CONTINUOUS), 4),)
    expected_bytes = sum(math.prod(shape) * 4 for shape in shapes)
    path = directory / "weights.f32le"
    require(not path.is_symlink() and path.is_file() and path.stat().st_size == expected_bytes <= MAX_ARTIFACT,
            "ALIGNED_LENGTH")
    with path.open("rb") as handle:
        raw = handle.read(expected_bytes + 1)
    require(len(raw) == expected_bytes and digest(raw) == expected_sha256, "ALIGNED_HASH")
    with torch.random.fork_rng(devices=[]):
        model = AlignedGainObservationFlow(size, aligned=aligned, learned_gain=learned_gain)
    offset = 0
    with torch.no_grad():
        for parameter, shape in zip(model.export_tensors().values(), shapes):
            length = parameter.numel() * 4
            block = array.array("f")
            block.frombytes(raw[offset:offset+length])
            offset += length
            if sys.byteorder != "little":
                block.byteswap()
            value = torch.tensor(block, dtype=torch.float32).reshape(shape)
            require(bool(torch.isfinite(value).all()), "NONFINITE_WEIGHTS")
            parameter.copy_(value)
    model.requires_grad_(False)
    return model.eval(), manifest
