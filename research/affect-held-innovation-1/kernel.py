"""Isolated research innovation kernel; original H/core formats are untouched."""
from __future__ import annotations

import array
import math
from pathlib import Path
import sys

sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT / "research/affect-core"))
import torch
from torch import nn
from model import (HeldHistoryObservationFlow, HeldHistoryFlowState, _held_flow, _held_finite,
                   decoded, normalized, snapshot, delta_report, save_checkpoint, write_checkpoint, write_tensor_file)
from protocol import (HELD_HISTORY_FLOW_TENSOR_ORDER, MAX_ARTIFACT, SCHEMA, require,
                      digest, file_digest, read_json, write_json)

FORMAT = "affect-held-innovation-observation-flow-v1"
CONTINUOUS_FORMAT = "affect-held-continuous-innovation-observation-flow-v1"
FRESH_CONTINUOUS_FORMAT = "affect-held-fresh-continuous-innovation-observation-flow-v1"
ORDER = HELD_HISTORY_FLOW_TENSOR_ORDER + ("innovation_K",)


class HeldInnovationObservationFlow(HeldHistoryObservationFlow):
    def __init__(self, hidden_size):
        super().__init__(hidden_size)
        self.innovation_K = nn.Parameter(torch.zeros(hidden_size, 16))

    def _innovation_residual(self, residual, ages):
        return residual

    def step(self, inputs, state, elapsed_ms, *, event=True, reset=False, return_current=False):
        require(isinstance(state, HeldHistoryFlowState) and isinstance(state.h, torch.Tensor) and
                state.h.ndim == 2 and state.h.shape[1] == self.hidden_size, "HELD_HISTORY_STATE")
        batch, reference = state.h.shape[0], self.input.weight
        require(batch > 0 and type(event) is bool and type(reset) is bool, "STEP_FLAGS")
        require(type(return_current) is bool, "RETURN_CURRENT")
        for value, shape in ((inputs, (batch, 48)), (state.h, (batch, self.hidden_size)),
                             (state.mu, (batch, self.hidden_size)), (state.tau, (batch, self.hidden_size))):
            require(isinstance(value, torch.Tensor) and value.shape == shape and value.device == reference.device and
                    value.dtype == reference.dtype and value.dtype in (torch.float32, torch.float64), "HELD_TENSOR")
            _held_finite(value)
        require(isinstance(state.initialized, torch.Tensor) and state.initialized.shape == (batch,) and
                state.initialized.dtype == torch.bool and state.initialized.device == reference.device, "HELD_INITIALIZED")
        require(isinstance(elapsed_ms, torch.Tensor) and elapsed_ms.shape == (batch,) and
                elapsed_ms.device == reference.device and elapsed_ms.dtype in (torch.float32, torch.float64), "HELD_ELAPSED_TENSOR")
        clock = state.elapsed_since_observation_ms
        require(isinstance(clock, torch.Tensor) and clock.shape == (batch,) and clock.dtype == torch.float64 and
                clock.device == reference.device, "HELD_HISTORY_CLOCK")
        require(bool(torch.isfinite(elapsed_ms).all()) and bool(((elapsed_ms.double() >= 0) &
                (elapsed_ms.double() <= 9007199254740991)).all()), "ELAPSED")
        require(bool(torch.isfinite(clock).all()) and bool(((clock >= 0) & (clock <= 9007199254740991)).all()), "HELD_HISTORY_CLOCK")
        require(bool(((state.tau >= 1000) & (state.tau <= 3600000)).all()), "TAU_RANGE")
        values, masks, ages = inputs[:, :16], inputs[:, 16:32], inputs[:, 32:]
        lower = inputs.new_tensor([-1 if i in (5, 11) else 0 for i in range(16)])
        require(bool(((masks == 0) | (masks == 1)).all()) and bool(((values >= lower) & (values <= 1)).all()) and
                bool(((masks != 0) | (values == 0)).all()) and bool(((ages >= 0) & (ages <= 1)).all()), "HELD_ENCODED_INPUT")
        if reset:
            state = state.reset()
        clock = state.elapsed_since_observation_ms + elapsed_ms.double()
        require(bool(torch.isfinite(clock).all()) and bool((clock <= 9007199254740991).all()), "HELD_HISTORY_CLOCK")
        hidden = _held_flow(state.h, state.mu, state.tau, elapsed_ms.to(reference.dtype))
        target, tau, initialized = state.mu, state.tau, state.initialized
        current_observation = None
        if event:
            indices = torch.nonzero(masks.bool().any(dim=1), as_tuple=False).flatten()
            if indices.numel():
                encoded = torch.tanh(_held_finite(self.input(inputs[indices])))
                context = torch.tanh(_held_finite(self.context(encoded)))
                new_target = torch.tanh(_held_finite(self.target(context)))
                interval = torch.log1p(clock[indices].to(reference.dtype) / 1000.)
                history = torch.tanh(_held_finite(nn.functional.linear(hidden[indices], self.history_V)
                    + interval[:, None] * self.history_dt + self.history_bias))
                logits = _held_finite(self.rate(context) + nn.functional.linear(history, self.history_U))
                new_tau = _held_finite(1000. + 3599000. * torch.sigmoid(logits))
                prior = hidden[indices]
                current = normalized(_held_finite(decoded(_held_finite(self.head(prior)))))
                if return_current:
                    current_observation = {"indices": indices, "prediction": current, "initialized": initialized[indices]}
                innovation = _held_finite(masks[indices] * (normalized(values[indices]) - current))
                adjustment = torch.tanh(_held_finite(nn.functional.linear(self._innovation_residual(innovation, ages[indices]), self.innovation_K)))
                corrected = _held_finite(prior + _held_finite((1 - prior.abs()) * adjustment))
                hidden = hidden.index_copy(0, indices, torch.where(initialized[indices, None], corrected, encoded))
                target = target.index_copy(0, indices, new_target)
                tau = tau.index_copy(0, indices, new_tau)
                initialized = initialized.index_fill(0, indices, True)
                clock = clock.index_fill(0, indices, 0.)
        forecast = _held_flow(hidden, target, tau, inputs.new_full((batch,), 15000))
        prediction = _held_finite(decoded(_held_finite(self.head(forecast))))
        new_state = HeldHistoryFlowState(hidden, target, tau, initialized, clock)
        return (prediction, new_state, current_observation) if return_current else (prediction, new_state)

    def export_tensors(self):
        return {**super().export_tensors(), "innovation_K": self.innovation_K}


def export_model(directory, model, tensors):
    require(isinstance(model, HeldInnovationObservationFlow) and tuple(tensors) == ORDER, "INNOVATION_TENSORS")
    require(all(isinstance(tensors[n], torch.Tensor) and tensors[n].shape == p.shape
                for n, p in model.export_tensors().items()), "INNOVATION_SHAPES")
    directory = Path(directory)
    directory.mkdir()
    write_tensor_file(directory / "weights.f32le", tensors)
    manifest = {"format": FRESH_CONTINUOUS_FORMAT if isinstance(model, FreshContinuousInnovationObservationFlow)
                else CONTINUOUS_FORMAT if isinstance(model, ContinuousInnovationObservationFlow) else FORMAT,
                "featureSchema": SCHEMA, "hiddenSize": model.hidden_size,
                "weightsSha256": file_digest(directory / "weights.f32le")}
    write_json(directory / "manifest.json", manifest)
    return manifest


def load_model(directory, expected_sha256, *, coalesced_checks=False, continuous_innovation=False,
               fresh_innovation=False):
    selected_class = model_class(coalesced_checks=coalesced_checks, continuous_innovation=continuous_innovation,
                                 fresh_innovation=fresh_innovation)
    expected_format = FRESH_CONTINUOUS_FORMAT if fresh_innovation else CONTINUOUS_FORMAT if continuous_innovation else FORMAT
    directory = Path(directory)
    manifest = read_json(directory / "manifest.json", 4096)
    require(set(manifest) == {"format", "featureSchema", "hiddenSize", "weightsSha256"} and
            manifest["format"] == expected_format and manifest["featureSchema"] == SCHEMA and
            manifest["weightsSha256"] == expected_sha256, "INNOVATION_MANIFEST")
    size = manifest["hiddenSize"]
    require(type(size) is int and 8 <= size <= 1792, "HIDDEN_SIZE")
    shapes = ((size,48),(size,),(size,size),(size,),(size,size),(size,),
              (size,size),(size,),(16,size),(16,),(size,8),(8,size),(8,),(8,),(size,16))
    expected_bytes = sum(math.prod(s) * 4 for s in shapes)
    path = directory / "weights.f32le"
    require(not path.is_symlink() and path.is_file() and path.stat().st_size == expected_bytes <= MAX_ARTIFACT,
            "INNOVATION_LENGTH")
    raw = path.read_bytes()
    require(len(raw) == expected_bytes and digest(raw) == expected_sha256, "INNOVATION_HASH")
    # This constructor consumes only its own temporary RNG, not the caller's stream.
    with torch.random.fork_rng(devices=[]):
        model = selected_class(size)
    require(type(model) is selected_class,
            "COALESCED_MODEL_CLASS")
    offset = 0
    with torch.no_grad():
        for (name, parameter), shape in zip(model.export_tensors().items(), shapes):
            length = parameter.numel() * 4
            block = array.array("f")
            block.frombytes(raw[offset:offset+length]); offset += length
            if sys.byteorder != "little":
                block.byteswap()
            value = torch.tensor(block, dtype=torch.float32).reshape(shape)
            require(bool(torch.isfinite(value).all()), "NONFINITE_WEIGHTS")
            parameter.copy_(value)
    model.requires_grad_(False)
    return model.eval(), manifest


class _CoalescedChecks:
    """Per-call detached predicates; no model state or cross-call cache."""
    def __init__(self):
        self.flags, self.codes = [], []

    def finite(self, value):
        with torch.no_grad():
            flag = torch.isfinite(value.detach()).all()
            if value.dtype != torch.float32:
                flag = flag & torch.isfinite(value.detach().float()).all()
            self.flags.append(flag)
            self.codes.append("HELD_NONFINITE_F32")
        return value

    def predicate(self, function, code):
        with torch.no_grad():
            self.flags.append(function().detach())
            self.codes.append(code)

    def metadata(self, valid, code):
        if not valid:
            # Earlier numeric failures retain priority over this later metadata error.
            self.finish()
            require(False, code)

    def finish(self):
        if self.flags:
            # One batched validation D2H; nonzero elsewhere still synchronizes.
            flags = torch.stack(self.flags).to(device="cpu").tolist()
            for flag, code in zip(flags, self.codes):
                require(flag, code)


def _coalesced_flow(checks, hidden, target, tau, elapsed):
    ratio = checks.finite(elapsed[:, None] / tau)
    gain = checks.finite(-torch.expm1(-ratio))
    difference = checks.finite(target - hidden)
    return checks.finite(hidden + checks.finite(difference * gain))


class CoalescedHeldInnovationObservationFlow(HeldInnovationObservationFlow):
    """Explicit opt-in only; original class, artifact format and default loader stay unchanged."""
    def step(self, inputs, state, elapsed_ms, *, event=True, reset=False, return_current=False):
        require(isinstance(state, HeldHistoryFlowState) and isinstance(state.h, torch.Tensor) and
                state.h.ndim == 2 and state.h.shape[1] == self.hidden_size, "HELD_HISTORY_STATE")
        batch, reference = state.h.shape[0], self.input.weight
        require(batch > 0 and type(event) is bool and type(reset) is bool, "STEP_FLAGS")
        require(type(return_current) is bool, "RETURN_CURRENT")
        checks = _CoalescedChecks()
        for value, shape in ((inputs, (batch, 48)), (state.h, (batch, self.hidden_size)),
                             (state.mu, (batch, self.hidden_size)), (state.tau, (batch, self.hidden_size))):
            checks.metadata(isinstance(value, torch.Tensor) and value.shape == shape and value.device == reference.device and
                    value.dtype == reference.dtype and value.dtype in (torch.float32, torch.float64), "HELD_TENSOR")
            checks.finite(value)
        checks.metadata(isinstance(state.initialized, torch.Tensor) and state.initialized.shape == (batch,) and
                state.initialized.dtype == torch.bool and state.initialized.device == reference.device, "HELD_INITIALIZED")
        checks.metadata(isinstance(elapsed_ms, torch.Tensor) and elapsed_ms.shape == (batch,) and
                elapsed_ms.device == reference.device and elapsed_ms.dtype in (torch.float32, torch.float64), "HELD_ELAPSED_TENSOR")
        clock = state.elapsed_since_observation_ms
        checks.metadata(isinstance(clock, torch.Tensor) and clock.shape == (batch,) and clock.dtype == torch.float64 and
                clock.device == reference.device, "HELD_HISTORY_CLOCK")
        checks.predicate(lambda: torch.isfinite(elapsed_ms).all() & ((elapsed_ms.double() >= 0) &
                (elapsed_ms.double() <= 9007199254740991)).all(), "ELAPSED")
        checks.predicate(lambda: torch.isfinite(clock).all() & ((clock >= 0) & (clock <= 9007199254740991)).all(), "HELD_HISTORY_CLOCK")
        checks.predicate(lambda: ((state.tau >= 1000) & (state.tau <= 3600000)).all(), "TAU_RANGE")
        values, masks, ages = inputs[:, :16], inputs[:, 16:32], inputs[:, 32:]
        lower = inputs.new_tensor([-1 if i in (5, 11) else 0 for i in range(16)])
        checks.predicate(lambda: ((masks == 0) | (masks == 1)).all() & ((values >= lower) & (values <= 1)).all() &
                ((masks != 0) | (values == 0)).all() & ((ages >= 0) & (ages <= 1)).all(), "HELD_ENCODED_INPUT")
        if reset:
            state = state.reset()
        clock = state.elapsed_since_observation_ms + elapsed_ms.double()
        checks.predicate(lambda: torch.isfinite(clock).all() & (clock <= 9007199254740991).all(), "HELD_HISTORY_CLOCK")
        hidden = _coalesced_flow(checks, state.h, state.mu, state.tau, elapsed_ms.to(reference.dtype))
        target, tau, initialized = state.mu, state.tau, state.initialized
        current_observation = None
        if event:
            indices = torch.nonzero(masks.bool().any(dim=1), as_tuple=False).flatten()
            if indices.numel():
                encoded = torch.tanh(checks.finite(self.input(inputs[indices])))
                context = torch.tanh(checks.finite(self.context(encoded)))
                new_target = torch.tanh(checks.finite(self.target(context)))
                interval = torch.log1p(clock[indices].to(reference.dtype) / 1000.)
                history = torch.tanh(checks.finite(nn.functional.linear(hidden[indices], self.history_V)
                    + interval[:, None] * self.history_dt + self.history_bias))
                logits = checks.finite(self.rate(context) + nn.functional.linear(history, self.history_U))
                new_tau = checks.finite(1000. + 3599000. * torch.sigmoid(logits))
                prior = hidden[indices]
                current = normalized(checks.finite(decoded(checks.finite(self.head(prior)))))
                if return_current:
                    current_observation = {"indices": indices, "prediction": current, "initialized": initialized[indices]}
                innovation = checks.finite(masks[indices] * (normalized(values[indices]) - current))
                adjustment = torch.tanh(checks.finite(nn.functional.linear(self._innovation_residual(innovation, ages[indices]), self.innovation_K)))
                corrected = checks.finite(prior + checks.finite((1 - prior.abs()) * adjustment))
                hidden = hidden.index_copy(0, indices, torch.where(initialized[indices, None], corrected, encoded))
                target = target.index_copy(0, indices, new_target)
                tau = tau.index_copy(0, indices, new_tau)
                initialized = initialized.index_fill(0, indices, True)
                clock = clock.index_fill(0, indices, 0.)
        forecast = _coalesced_flow(checks, hidden, target, tau, inputs.new_full((batch,), 15000))
        prediction = checks.finite(decoded(checks.finite(self.head(forecast))))
        checks.finish()
        new_state = HeldHistoryFlowState(hidden, target, tau, initialized, clock)
        return (prediction, new_state, current_observation) if return_current else (prediction, new_state)


class ContinuousInnovationObservationFlow(HeldInnovationObservationFlow):
    """J: retain all inputs, project only the validated direct correction residual."""
    def _innovation_residual(self, residual, ages):
        return residual * residual.new_tensor([0 if j in (2, 3, 10) else 1 for j in range(16)])


class CoalescedContinuousInnovationObservationFlow(CoalescedHeldInnovationObservationFlow,
                                                  ContinuousInnovationObservationFlow):
    """Identical J arithmetic with the already explicit coalesced checks."""


class FreshContinuousInnovationObservationFlow(ContinuousInnovationObservationFlow):
    """Current-time innovation from fresh observations; stale values remain context.

    Ages are the caller's validated, normalized measurement ages, not confidence.
    Unknown ages must not be supplied as zero. A newly arrived delayed reading
    also has positive age: this is a current-only baseline, not an out-of-sequence
    measurement filter, and encoded48 cannot distinguish it from cached data.
    On initialized rows only fresh
    continuous residuals correct h; all original inputs still update mu/tau.
    First-observation initialization, pre-correction readout and quiet flow are
    unchanged. No new parameter or mutable per-call model attribute is introduced.
    """
    def _innovation_residual(self, residual, ages):
        return super()._innovation_residual(residual, ages) * (ages == 0)


class CoalescedFreshContinuousInnovationObservationFlow(CoalescedHeldInnovationObservationFlow,
                                                       FreshContinuousInnovationObservationFlow):
    """The same fresh-only correction with the existing coalesced validation."""


def model_class(*, coalesced_checks=False, continuous_innovation=False, fresh_innovation=False):
    """Closed routing of strict flags; fresh-only correction requires continuous J."""
    require(type(coalesced_checks) is bool, "COALESCED_CHECKS")
    require(type(continuous_innovation) is bool, "CONTINUOUS_INNOVATION")
    require(type(fresh_innovation) is bool, "FRESH_INNOVATION")
    require(not fresh_innovation or continuous_innovation, "FRESH_REQUIRES_CONTINUOUS")
    if fresh_innovation:
        return CoalescedFreshContinuousInnovationObservationFlow if coalesced_checks else FreshContinuousInnovationObservationFlow
    if continuous_innovation:
        return CoalescedContinuousInnovationObservationFlow if coalesced_checks else ContinuousInnovationObservationFlow
    return CoalescedHeldInnovationObservationFlow if coalesced_checks else HeldInnovationObservationFlow
