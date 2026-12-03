"""PyTorch GRUCell r/z/n equations, full elapsed leak, and strict raw-f32 artifacts."""
from __future__ import annotations

import array
import math
import os
from pathlib import Path
import sys
from typing import NamedTuple

import torch
from torch import nn

from protocol import (FORMAT, EQUILIBRIUM_FORMAT, EQUILIBRIUM_TENSOR_ORDER, MAX_ARTIFACT,
                      OBSERVATION_EQUILIBRIUM_FORMAT, OBSERVATION_EQUILIBRIUM_TENSOR_ORDER,
                      HELD_FLOW_FORMAT, HELD_FLOW_TENSOR_ORDER,
                      HELD_HISTORY_FLOW_FORMAT, HELD_HISTORY_FLOW_TENSOR_ORDER,
                      HELD_HISTORY_RANK, HELD_HISTORY_INIT_SEED,
                      SCHEMA, TENSOR_ORDER, digest, file_digest, read_json, require, write_json)


def decoded(logits):
    scale = logits.new_tensor([2 if i in (5, 11) else 1 for i in range(16)])
    return torch.sigmoid(logits) * scale - (scale - 1)


def normalized(values):
    scale = values.new_tensor([2 if i in (5, 11) else 1 for i in range(16)])
    return (values + scale - 1) / scale


class LeakyGRU(nn.Module):
    def __init__(self, hidden_size):
        super().__init__()
        require(type(hidden_size) is int and 8 <= hidden_size <= 1792, "HIDDEN_SIZE")
        self.hidden_size = hidden_size
        self.cell = nn.GRUCell(48, hidden_size)
        self.head = nn.Linear(hidden_size, 16)
        groups = torch.arange(hidden_size) * 3 // hidden_size
        self.register_buffer("base_tau_ms", torch.tensor([20000., 300000., 3600000.])[groups])
        # A log *offset* gives exactly the three initial taus, including the upper
        # endpoint, with an inward gradient. Projected Adam keeps every tau bounded.
        self.log_tau_offset = nn.Parameter(torch.zeros(hidden_size))
        self.register_buffer("imported_tau_ms", torch.empty(0))

    def tau_ms(self):
        if self.imported_tau_ms.numel():
            return self.imported_tau_ms
        return (self.base_tau_ms * self.log_tau_offset.exp()).clamp(1000., 3600000.)

    @torch.no_grad()
    def project_tau(self):
        self.log_tau_offset.clamp_(torch.log(1000. / self.base_tau_ms), torch.log(3600000. / self.base_tau_ms))

    def initial(self, batch):
        return self.cell.weight_ih.new_zeros((batch, self.hidden_size))

    def step(self, inputs, hidden, elapsed_ms, *, event=True, reset=False):
        if reset:
            hidden = torch.zeros_like(hidden)
        # No 1h clipping of elapsed: only the separate age feature is clipped.
        hidden = hidden * torch.exp(-elapsed_ms.reshape(-1, 1) / self.tau_ms().reshape(1, -1))
        if event:
            hidden = self.cell(inputs, hidden)
        return decoded(self.head(hidden)), hidden

    def export_tensors(self):
        return dict(zip(TENSOR_ORDER, (
            self.cell.weight_ih, self.cell.weight_hh, self.cell.bias_ih, self.cell.bias_hh,
            self.tau_ms(), self.head.weight, self.head.bias,
        )))


class EquilibriumState(NamedTuple):
    """Caller-owned batch state. Copies preserve autograd; no persistent model state."""
    h: torch.Tensor
    mu: torch.Tensor

    def clone(self):
        return EquilibriumState(self.h.clone(), self.mu.clone())

    def reset(self, mask=None):
        if mask is None:
            return EquilibriumState(torch.zeros_like(self.h), torch.zeros_like(self.mu))
        require(isinstance(mask, torch.Tensor) and mask.dtype == torch.bool
                and mask.shape == (self.h.shape[0],) and mask.device == self.h.device, "STATE_RESET_MASK")
        return EquilibriumState(torch.where(mask[:, None], torch.zeros_like(self.h), self.h),
                                torch.where(mask[:, None], torch.zeros_like(self.mu), self.mu))


class EquilibriumGRU(LeakyGRU):
    """Exact held-target flow between events; original GRU jump at the right endpoint.

    x is the original encoded 48-vector, not teacher control or a physical tau.
    Quiet validates its tensor contract but never consumes x numerically. New mu
    and the GRU jump both read the same pre-event h, after OLD mu advances dt.
    The readout is unchanged. Float32 arithmetic is not bitwise TS/BLAS parity.
    """
    def __init__(self, hidden_size):
        super().__init__(hidden_size)
        self.weight_mu = nn.Parameter(torch.zeros(hidden_size, 48))
        self.state_mu = nn.Parameter(torch.zeros(hidden_size))
        self.bias_mu = nn.Parameter(torch.zeros(hidden_size))

    def initial(self, batch):
        require(type(batch) is int and batch >= 1, "BATCH")
        return EquilibriumState(super().initial(batch), super().initial(batch))

    def step(self, inputs, state, elapsed_ms, *, event=True, reset=False):
        require(isinstance(state, EquilibriumState) and isinstance(state.h, torch.Tensor)
                and state.h.ndim == 2 and state.h.shape[1] == self.hidden_size, "EQUILIBRIUM_STATE")
        batch = state.h.shape[0]
        require(batch > 0 and type(event) is bool and type(reset) is bool, "STEP_FLAGS")
        reference = self.cell.weight_ih
        for value, shape in ((inputs, (batch, 48)), (state.h, (batch, self.hidden_size)),
                             (state.mu, (batch, self.hidden_size)), (elapsed_ms, (batch,))):
            require(isinstance(value, torch.Tensor) and value.shape == shape and value.device == reference.device
                    and value.dtype == reference.dtype and value.dtype in (torch.float32, torch.float64)
                    and bool(torch.isfinite(value).all()), "EQUILIBRIUM_TENSOR")
        require(bool(((elapsed_ms >= 0) & (elapsed_ms <= 9007199254740991)).all()), "ELAPSED")
        tau = self.tau_ms()
        require(bool((torch.isfinite(tau) & (tau >= 1000) & (tau <= 3600000)).all()), "TAU_RANGE")
        if reset:
            state = state.reset()
        before = state.mu + (state.h - state.mu) * torch.exp(-elapsed_ms[:, None] / tau[None, :])
        hidden, target = before, state.mu
        if event:
            hidden = self.cell(inputs, before)
            affine = nn.functional.linear(inputs, self.weight_mu, self.bias_mu) + self.state_mu * before
            require(bool(torch.isfinite(affine).all()), "NONFINITE_TARGET")
            target = torch.tanh(affine)
        logits = self.head(hidden)
        require(bool(torch.isfinite(logits).all()), "NONFINITE_READOUT")
        prediction = decoded(logits)
        require(all(bool(torch.isfinite(value).all()) for value in (hidden, target, prediction)), "NONFINITE_STATE")
        return prediction, EquilibriumState(hidden, target)

    def export_tensors(self):
        return {**super().export_tensors(), **dict(zip(EQUILIBRIUM_TENSOR_ORDER[-3:],
                (self.weight_mu, self.state_mu, self.bias_mu)))}


class ObservationEquilibriumState(NamedTuple):
    """Equilibrium state plus the learned readout held from the last event."""
    h: torch.Tensor
    mu: torch.Tensor
    s: torch.Tensor

    def clone(self):
        return ObservationEquilibriumState(self.h.clone(), self.mu.clone(), self.s.clone())

    def reset(self, mask=None):
        if mask is None:
            return ObservationEquilibriumState(*(torch.zeros_like(value) for value in self))
        require(isinstance(mask, torch.Tensor) and mask.dtype == torch.bool
                and mask.shape == (self.h.shape[0],) and mask.device == self.h.device, "STATE_RESET_MASK")
        return ObservationEquilibriumState(*(torch.where(mask[:, None], torch.zeros_like(value), value)
                                             for value in self))


class ObservationEquilibriumGRU(EquilibriumGRU):
    """Original equilibrium dynamics with a learned event-observation readout.

    s = Vx is replaced only at a real event, after the original (h, mu) advance.
    Quiet holds s exactly; neither s nor V feeds back into h, mu or tau. V starts
    at zero, so a copied equilibrium model initially computes the same function.
    This is a trainable connection, not an output limiter or expression permission.
    """
    def __init__(self, hidden_size):
        super().__init__(hidden_size)
        self.weight_observation = nn.Parameter(torch.zeros(16, 48))

    def initial(self, batch):
        state = super().initial(batch)
        return ObservationEquilibriumState(state.h, state.mu, state.h.new_zeros((batch, 16)))

    def step(self, inputs, state, elapsed_ms, *, event=True, reset=False):
        require(isinstance(state, ObservationEquilibriumState) and isinstance(state.h, torch.Tensor)
                and state.h.ndim == 2, "OBSERVATION_STATE")
        reference = self.cell.weight_ih
        require(isinstance(state.s, torch.Tensor) and state.s.shape == (state.h.shape[0], 16)
                and state.s.device == reference.device and state.s.dtype == reference.dtype
                and bool(torch.isfinite(state.s).all()), "OBSERVATION_TENSOR")
        # Keep the existing validated advance, including the shared h-minus for
        # the GRU and mu update. The extra branch changes only the final logits.
        _, advanced = super().step(inputs, EquilibriumState(state.h, state.mu), elapsed_ms,
                                   event=event, reset=reset)
        held = torch.zeros_like(state.s) if reset else state.s
        if event:
            held = nn.functional.linear(inputs, self.weight_observation)
        require(bool(torch.isfinite(held).all()), "NONFINITE_OBSERVATION")
        logits = self.head(advanced.h) + held
        require(bool(torch.isfinite(logits).all()), "NONFINITE_READOUT")
        prediction = decoded(logits)
        require(bool(torch.isfinite(prediction).all()), "NONFINITE_STATE")
        return prediction, ObservationEquilibriumState(advanced.h, advanced.mu, held)

    def export_tensors(self):
        return {**super().export_tensors(), "weight_observation": self.weight_observation}


def _held_finite(value):
    # Check before tanh/sigmoid: saturation must not conceal f32 overflow.
    require(bool(torch.isfinite(value).all()) and bool(torch.isfinite(value.float()).all()), "HELD_NONFINITE_F32")
    return value


def _held_flow(hidden, target, tau, elapsed):
    ratio = _held_finite(elapsed[:, None] / tau)
    gain = _held_finite(-torch.expm1(-ratio))
    difference = _held_finite(target - hidden)
    return _held_finite(hidden + _held_finite(difference * gain))


class HeldFlowState(NamedTuple):
    """Physical-time latent state; clone keeps autograd, reset cuts selected rows."""
    h: torch.Tensor
    mu: torch.Tensor
    tau: torch.Tensor
    initialized: torch.Tensor

    def clone(self):
        return HeldFlowState(*(value.clone() for value in self))

    def reset(self, mask=None):
        if mask is None:
            return HeldFlowState(torch.zeros_like(self.h), torch.zeros_like(self.mu),
                                 torch.full_like(self.tau, 60000), torch.zeros_like(self.initialized))
        require(isinstance(mask, torch.Tensor) and mask.dtype == torch.bool
                and mask.shape == (self.h.shape[0],) and mask.device == self.h.device, "STATE_RESET_MASK")
        return HeldFlowState(torch.where(mask[:, None], torch.zeros_like(self.h), self.h),
                             torch.where(mask[:, None], torch.zeros_like(self.mu), self.mu),
                             torch.where(mask[:, None], torch.full_like(self.tau, 60000), self.tau),
                             self.initialized & ~mask)


class HeldObservationFlow(nn.Module):
    """Learned held observation coefficients, exact diagonal flow, no event h jump.

    A first present observation initializes h once. Subsequent events change only
    the coefficients for future time. Readout uses a separate 15-second forecast;
    it never advances stored state. This is not an equivalent GRU warmstart.
    """
    def __init__(self, hidden_size):
        super().__init__()
        require(type(hidden_size) is int and 8 <= hidden_size <= 1792, "HIDDEN_SIZE")
        self.hidden_size = hidden_size
        self.input = nn.Linear(48, hidden_size)
        self.context = nn.Linear(hidden_size, hidden_size)
        self.target = nn.Linear(hidden_size, hidden_size)
        self.rate = nn.Linear(hidden_size, hidden_size)
        self.head = nn.Linear(hidden_size, 16)
        with torch.no_grad():
            self.rate.weight.zero_()
            groups = torch.arange(hidden_size) * 3 // hidden_size
            base = self.rate.bias.new_tensor([20000., 300000., 1800000.])[groups]
            self.rate.bias.copy_(torch.logit((base - 1000.) / 3599000.))

    def initial(self, batch):
        require(type(batch) is int and batch >= 1, "BATCH")
        h = self.input.weight.new_zeros((batch, self.hidden_size))
        return HeldFlowState(h, torch.zeros_like(h), torch.full_like(h, 60000),
                             torch.zeros(batch, dtype=torch.bool, device=h.device))

    def step(self, inputs, state, elapsed_ms, *, event=True, reset=False):
        require(isinstance(state, HeldFlowState) and isinstance(state.h, torch.Tensor)
                and state.h.ndim == 2 and state.h.shape[1] == self.hidden_size, "HELD_STATE")
        batch, reference = state.h.shape[0], self.input.weight
        require(batch > 0 and type(event) is bool and type(reset) is bool, "STEP_FLAGS")
        for value, shape in ((inputs, (batch, 48)), (state.h, (batch, self.hidden_size)),
                             (state.mu, (batch, self.hidden_size)), (state.tau, (batch, self.hidden_size)),
                             (elapsed_ms, (batch,))):
            require(isinstance(value, torch.Tensor) and value.shape == shape and value.device == reference.device
                    and value.dtype == reference.dtype and value.dtype in (torch.float32, torch.float64), "HELD_TENSOR")
            _held_finite(value)
        require(isinstance(state.initialized, torch.Tensor) and state.initialized.dtype == torch.bool
                and state.initialized.shape == (batch,) and state.initialized.device == reference.device, "HELD_INITIALIZED")
        # Compare in f64: converting MAX_SAFE_INTEGER to f32 rounds the bound UP to 2**53.
        require(bool(((elapsed_ms >= 0) & (elapsed_ms.double() <= 9007199254740991)).all()), "ELAPSED")
        require(bool(((state.tau >= 1000) & (state.tau <= 3600000)).all()), "TAU_RANGE")
        values, masks, ages = inputs[:, :16], inputs[:, 16:32], inputs[:, 32:]
        lower = inputs.new_tensor([-1 if i in (5, 11) else 0 for i in range(16)])
        require(bool(((masks == 0) | (masks == 1)).all()) and bool(((values >= lower) & (values <= 1)).all())
                and bool(((masks != 0) | (values == 0)).all())
                and bool(((ages >= 0) & (ages <= 1)).all()), "HELD_ENCODED_INPUT")
        if reset:
            state = state.reset()
        hidden = _held_flow(state.h, state.mu, state.tau, elapsed_ms)
        target, tau, initialized = state.mu, state.tau, state.initialized
        if event:
            indices = torch.nonzero(masks.bool().any(dim=1), as_tuple=False).flatten()
            if indices.numel():
                # Missing rows are not passed through the encoder, even in a mixed batch.
                encoded = torch.tanh(_held_finite(self.input(inputs[indices])))
                context = torch.tanh(_held_finite(self.context(encoded)))
                new_target = torch.tanh(_held_finite(self.target(context)))
                new_tau = _held_finite(1000. + 3599000. * torch.sigmoid(_held_finite(self.rate(context))))
                hidden = hidden.index_copy(0, indices, torch.where(initialized[indices, None], hidden[indices], encoded))
                target = target.index_copy(0, indices, new_target)
                tau = tau.index_copy(0, indices, new_tau)
                initialized = initialized.index_fill(0, indices, True)
        forecast = _held_flow(hidden, target, tau, elapsed_ms.new_full((batch,), 15000))
        logits = _held_finite(self.head(forecast))
        prediction = _held_finite(decoded(logits))
        return prediction, HeldFlowState(hidden, target, tau, initialized)

    def export_tensors(self):
        return dict(zip(HELD_FLOW_TENSOR_ORDER, (self.input.weight, self.input.bias,
            self.context.weight, self.context.bias, self.target.weight, self.target.bias,
            self.rate.weight, self.rate.bias, self.head.weight, self.head.bias)))


class HeldHistoryFlowState(NamedTuple):
    h: torch.Tensor
    mu: torch.Tensor
    tau: torch.Tensor
    initialized: torch.Tensor
    elapsed_since_observation_ms: torch.Tensor

    def clone(self):
        return HeldHistoryFlowState(*(value.clone() for value in self))

    def reset(self, mask=None):
        if mask is None:
            return HeldHistoryFlowState(torch.zeros_like(self.h), torch.zeros_like(self.mu),
                torch.full_like(self.tau, 60000), torch.zeros_like(self.initialized),
                torch.zeros_like(self.elapsed_since_observation_ms))
        require(isinstance(mask, torch.Tensor) and mask.shape == self.initialized.shape and
                mask.dtype == torch.bool and mask.device == self.h.device, "HELD_RESET_MASK")
        return HeldHistoryFlowState(torch.where(mask[:, None], 0., self.h),
            torch.where(mask[:, None], 0., self.mu), torch.where(mask[:, None], 60000., self.tau),
            self.initialized & ~mask, torch.where(mask, 0., self.elapsed_since_observation_ms))


class HeldHistoryObservationFlow(HeldObservationFlow):
    """Rank-eight rate residual from pre-observation state and physical event interval.

    elapsed_ms may be f32 or f64, independently of model dtype. Accumulate its
    supplied value in f64 before casting the per-call flow or neural interval.
    The caller must supply f64 if its physical time is not representable in f32.
    """
    def __init__(self, hidden_size):
        super().__init__(hidden_size)
        self.history_U = nn.Parameter(torch.zeros(hidden_size, HELD_HISTORY_RANK))
        self.history_V = nn.Parameter(torch.empty(HELD_HISTORY_RANK, hidden_size))
        self.history_dt = nn.Parameter(torch.zeros(HELD_HISTORY_RANK))
        self.history_bias = nn.Parameter(torch.zeros(HELD_HISTORY_RANK))
        generator = torch.Generator(device="cpu").manual_seed(HELD_HISTORY_INIT_SEED)
        with torch.no_grad():
            self.history_V.uniform_(-1 / math.sqrt(hidden_size), 1 / math.sqrt(hidden_size), generator=generator)

    def initial(self, batch):
        base = super().initial(batch)
        return HeldHistoryFlowState(*base, torch.zeros(batch, dtype=torch.float64, device=base.h.device))

    def step(self, inputs, state, elapsed_ms, *, event=True, reset=False):
        require(isinstance(state, HeldHistoryFlowState) and isinstance(state.h, torch.Tensor) and
                state.h.ndim == 2 and state.h.shape[1] == self.hidden_size, "HELD_HISTORY_STATE")
        batch, reference = state.h.shape[0], self.input.weight
        require(batch > 0 and type(event) is bool and type(reset) is bool, "STEP_FLAGS")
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
                hidden = hidden.index_copy(0, indices, torch.where(initialized[indices, None], hidden[indices], encoded))
                target = target.index_copy(0, indices, new_target)
                tau = tau.index_copy(0, indices, new_tau)
                initialized = initialized.index_fill(0, indices, True)
                clock = clock.index_fill(0, indices, 0.)
        forecast = _held_flow(hidden, target, tau, inputs.new_full((batch,), 15000))
        prediction = _held_finite(decoded(_held_finite(self.head(forecast))))
        return prediction, HeldHistoryFlowState(hidden, target, tau, initialized, clock)

    def export_tensors(self):
        return {**super().export_tensors(), **{name: getattr(self, name) for name in HELD_HISTORY_FLOW_TENSOR_ORDER[-4:]}}


class CurrentMLP(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.width = width
        self.first = nn.Linear(48, width)
        self.second = nn.Linear(width, width)
        self.head = nn.Linear(width, 16)

    def forward(self, inputs):
        return decoded(self.head(torch.tanh(self.second(torch.tanh(self.first(inputs))))))

    def export_tensors(self):
        return {name: value for name, value in self.named_parameters()}


def mlp_width(hidden_size):
    target = 3 * hidden_size**2 + 167 * hidden_size + 16
    estimate = int((-66 + math.sqrt(66**2 + 4 * (target - 16))) / 2)
    return min((max(1, estimate), max(1, estimate + 1)), key=lambda n: abs(n*n + 66*n + 16 - target))


def make_model(arm, hidden_size):
    return CurrentMLP(mlp_width(hidden_size)) if arm == "mlp" else LeakyGRU(hidden_size)


def snapshot(model):
    return {name: tensor.detach().cpu().clone() for name, tensor in model.export_tensors().items()}


def install(model, tensors):
    with torch.no_grad():
        if isinstance(model, HeldHistoryObservationFlow):
            require(tuple(tensors) == HELD_HISTORY_FLOW_TENSOR_ORDER, "HELD_HISTORY_TENSORS")
            for name, parameter in model.export_tensors().items():
                require(isinstance(tensors[name], torch.Tensor) and tensors[name].shape == parameter.shape, "HELD_HISTORY_SHAPES")
                parameter.copy_(tensors[name])
        elif isinstance(model, HeldObservationFlow):
            require(tuple(tensors) == HELD_FLOW_TENSOR_ORDER, "HELD_TENSORS")
            for name, parameter in model.export_tensors().items():
                require(isinstance(tensors[name], torch.Tensor) and tensors[name].shape == parameter.shape, "HELD_SHAPES")
                parameter.copy_(tensors[name])
        elif isinstance(model, LeakyGRU):
            for name in ("weight_ih", "weight_hh", "bias_ih", "bias_hh"):
                getattr(model.cell, name).copy_(tensors[name])
            model.head.weight.copy_(tensors["weight_out"])
            model.head.bias.copy_(tensors["bias_out"])
            # Inference uses exact serialized tau bits, not a log/exp round trip.
            model.imported_tau_ms = tensors["tau_ms"].clone()
            if isinstance(model, EquilibriumGRU):
                for name in EQUILIBRIUM_TENSOR_ORDER[-3:]:
                    getattr(model, name).copy_(tensors[name])
            if isinstance(model, ObservationEquilibriumGRU):
                model.weight_observation.copy_(tensors["weight_observation"])
        else:
            for name, value in model.named_parameters():
                value.copy_(tensors[name])
    model.requires_grad_(False)
    return model.eval()


def write_tensor_file(path, tensors):
    descriptors, offset = [], 0
    with Path(path).open("xb") as handle:
        for name, tensor in tensors.items():
            flat = tensor.detach().cpu().to(torch.float32).contiguous().view(-1)
            require(bool(torch.isfinite(flat).all()), "NONFINITE_EXPORT")
            size = flat.numel() * 4
            require(offset + size <= MAX_ARTIFACT, "ARTIFACT_TOO_LARGE")
            descriptors.append({"name": name, "shape": list(tensor.shape), "offset": offset, "bytes": size})
            for start in range(0, flat.numel(), 65536):
                block = array.array("f", flat[start:start+65536].tolist())
                require(block.itemsize == 4, "FLOAT_SIZE")
                if sys.byteorder != "little":
                    block.byteswap()
                handle.write(block.tobytes())
            offset += size
        handle.flush()
        os.fsync(handle.fileno())
    return descriptors


def export_model(directory, model, tensors):
    if isinstance(model, HeldHistoryObservationFlow):
        require(tuple(tensors) == HELD_HISTORY_FLOW_TENSOR_ORDER, "HELD_HISTORY_TENSORS")
        require(all(isinstance(tensors[name], torch.Tensor) and tensors[name].shape == value.shape
                    for name, value in model.export_tensors().items()), "HELD_HISTORY_SHAPES")
    elif isinstance(model, HeldObservationFlow):
        require(tuple(tensors) == HELD_FLOW_TENSOR_ORDER, "HELD_TENSORS")
        require(all(isinstance(tensors[name], torch.Tensor) and tensors[name].shape == value.shape
                    for name, value in model.export_tensors().items()), "HELD_SHAPES")
    if isinstance(model, EquilibriumGRU):
        order = OBSERVATION_EQUILIBRIUM_TENSOR_ORDER if isinstance(model, ObservationEquilibriumGRU) else EQUILIBRIUM_TENSOR_ORDER
        require(tuple(tensors) == order, "EQUILIBRIUM_TENSORS")
        require(all(isinstance(tensors[name], torch.Tensor) and tensors[name].shape == value.shape
                    for name, value in model.export_tensors().items()), "EQUILIBRIUM_SHAPES")
    directory = Path(directory)
    directory.mkdir()
    write_tensor_file(directory / "weights.f32le", tensors)
    model_format = (HELD_HISTORY_FLOW_FORMAT if isinstance(model, HeldHistoryObservationFlow)
                    else HELD_FLOW_FORMAT if isinstance(model, HeldObservationFlow)
                    else OBSERVATION_EQUILIBRIUM_FORMAT if isinstance(model, ObservationEquilibriumGRU)
                    else EQUILIBRIUM_FORMAT if isinstance(model, EquilibriumGRU) else FORMAT)
    manifest = {"format": model_format,
                "featureSchema": SCHEMA, "hiddenSize": model.hidden_size,
                "weightsSha256": file_digest(directory / "weights.f32le")} if isinstance(model, (LeakyGRU, HeldObservationFlow)) else {
                    "format": "affect-current-mlp-v1", "featureSchema": SCHEMA, "width": model.width,
                    "weightsSha256": file_digest(directory / "weights.f32le")}
    write_json(directory / "manifest.json", manifest)
    return manifest


def load_model(directory, expected_sha256):
    directory = Path(directory)
    manifest = read_json(directory / "manifest.json", 4096)
    require(manifest.get("featureSchema") == SCHEMA and manifest.get("weightsSha256") == expected_sha256,
            "MANIFEST_BINDING")
    path = directory / "weights.f32le"
    require(not path.is_symlink() and path.is_file() and path.stat().st_size <= MAX_ARTIFACT, "WEIGHTS_FILE")
    # Hash the very bytes decoded, not a previous read of a mutable file.
    with path.open("rb") as handle:
        raw = handle.read(MAX_ARTIFACT + 1)
    require(len(raw) <= MAX_ARTIFACT and digest(raw) == expected_sha256, "WEIGHTS_HASH")
    if manifest.get("format") == HELD_HISTORY_FLOW_FORMAT:
        require(set(manifest) == {"format", "featureSchema", "hiddenSize", "weightsSha256"}, "MANIFEST_FIELDS")
        size = manifest["hiddenSize"]
        model = HeldHistoryObservationFlow(size)
        names = HELD_HISTORY_FLOW_TENSOR_ORDER
        shapes = ((size, 48), (size,), (size, size), (size,), (size, size), (size,),
                  (size, size), (size,), (16, size), (16,), (size, 8), (8, size), (8,), (8,))
    elif manifest.get("format") == HELD_FLOW_FORMAT:
        require(set(manifest) == {"format", "featureSchema", "hiddenSize", "weightsSha256"}, "MANIFEST_FIELDS")
        size = manifest["hiddenSize"]
        model = HeldObservationFlow(size)
        names = HELD_FLOW_TENSOR_ORDER
        shapes = ((size, 48), (size,), (size, size), (size,), (size, size), (size,),
                  (size, size), (size,), (16, size), (16,))
    elif manifest.get("format") in (FORMAT, EQUILIBRIUM_FORMAT, OBSERVATION_EQUILIBRIUM_FORMAT):
        require(set(manifest) == {"format", "featureSchema", "hiddenSize", "weightsSha256"}, "MANIFEST_FIELDS")
        size = manifest["hiddenSize"]
        observation = manifest["format"] == OBSERVATION_EQUILIBRIUM_FORMAT
        equilibrium = observation or manifest["format"] == EQUILIBRIUM_FORMAT
        model = ObservationEquilibriumGRU(size) if observation else EquilibriumGRU(size) if equilibrium else LeakyGRU(size)
        shapes = ((3*size, 48), (3*size, size), (3*size,), (3*size,), (size,), (16, size), (16,))
        names = OBSERVATION_EQUILIBRIUM_TENSOR_ORDER if observation else EQUILIBRIUM_TENSOR_ORDER if equilibrium else TENSOR_ORDER
        if equilibrium:
            shapes += ((size, 48), (size,), (size,))
        if observation:
            shapes += ((16, 48),)
    else:
        require(manifest.get("format") == "affect-current-mlp-v1" and
                set(manifest) == {"format", "featureSchema", "width", "weightsSha256"}, "MLP_MANIFEST_FIELDS")
        size = manifest["width"]
        require(type(size) is int and 1 <= size <= 3200, "MLP_WIDTH")
        model = CurrentMLP(size)
        names = tuple(name for name, _ in model.named_parameters())
        shapes = ((size, 48), (size,), (size, size), (size,), (16, size), (16,))
    require(len(raw) == sum(math.prod(shape) * 4 for shape in shapes), "WEIGHTS_LENGTH")
    tensors, offset = {}, 0
    for name, shape in zip(names, shapes):
        size = math.prod(shape) * 4
        values = array.array("f")
        values.frombytes(raw[offset:offset+size])
        offset += size
        if sys.byteorder != "little":
            values.byteswap()
        tensor = torch.tensor(values, dtype=torch.float32).reshape(shape)
        require(bool(torch.isfinite(tensor).all()), "NONFINITE_WEIGHTS")
        tensors[name] = tensor
    if "tau_ms" in tensors:
        require(bool(((tensors["tau_ms"] >= 1000) & (tensors["tau_ms"] <= 3600000)).all()), "TAU_RANGE")
    return install(model, tensors), manifest


def delta_report(initial, final):
    result = {}
    for name, values in final.items():
        delta = values.double() - initial[name].double()
        result[name] = {"changedElements": int(torch.count_nonzero(delta)), "elements": delta.numel(),
                        "l2": float(torch.linalg.vector_norm(delta)), "maxAbs": float(delta.abs().max())}
    return result


def save_checkpoint(directory, model, optimizer, epoch, plan_hash):
    """Actual chosen model/Adam/RNG state in bounded f32 + JSON, never pickle.

    A diagnostic checkpoint only: no resume or permission restoration API.
    """
    tensors = {"parameter/" + name: value.detach().cpu().clone() for name, value in model.named_parameters()}
    for name, parameter in model.named_parameters():
        state = optimizer.state.get(parameter, {})
        for key in ("step", "exp_avg", "exp_avg_sq"):
            if key in state:
                tensors[f"adam/{name}/{key}"] = state[key].detach().cpu().clone()
    return {"tensors": tensors, "epoch": epoch, "planSha256": plan_hash,
            "cpuRngHex": bytes(torch.get_rng_state().tolist()).hex(),
            "cudaRngHex": {str(next(model.parameters()).device): bytes(torch.cuda.get_rng_state(next(model.parameters()).device).tolist()).hex()}
                          if next(model.parameters()).device.type == "cuda" else {}}


def write_checkpoint(directory, checkpoint, weights_hash):
    path = Path(directory) / "checkpoint.f32le"
    descriptors = write_tensor_file(path, checkpoint["tensors"])
    write_json(Path(directory) / "checkpoint.json", {
        "format": "affect-adam-diagnostic-checkpoint-v1", "dtype": "float32-le",
        "epoch": checkpoint["epoch"], "planSha256": checkpoint["planSha256"],
        "weightsSha256": weights_hash, "checkpointSha256": file_digest(path), "tensors": descriptors,
        "cpuRngHex": checkpoint["cpuRngHex"], "cudaRngHex": checkpoint["cudaRngHex"],
        "dataPosition": "EPOCH_BOUNDARY", "restorable": False,
    })
