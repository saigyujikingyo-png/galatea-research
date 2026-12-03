"""AFF-FASTSLOW-1 fixed-size kernels; no experiment runs on import."""
from __future__ import annotations

import array
import importlib.util
import math
import time
from pathlib import Path
import sys

sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(HERE.parent / "affect-core"))
import torch
from torch import nn
from model import (HeldFlowState, decoded, normalized, snapshot, delta_report,
                   save_checkpoint, write_checkpoint, write_tensor_file)
from protocol import require, file_digest, digest, read_json, write_json, SCHEMA

# Frozen J's per-call checks only: no model construction, training or global patch.
_spec = importlib.util.spec_from_file_location(
    "aff_fastslow_j_numeric", HERE.parent / "affect-held-innovation-1/kernel.py")
_j = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_j)
Checks, checked_flow = _j._CoalescedChecks, _j._coalesced_flow

ARMS = ("connected", "split")
WIDTH, FAN_IN, SEED = 600, 300, 2026110601
PARAMETERS = 588616
FORMAT = "affect-fast-slow-held-flow-v1"
CONTINUOUS = tuple(i for i in range(16) if i not in (2, 3, 10))
SHAPES = {
    "innovation_K": (600, 13),
    "input.weight": (600, 48), "input.bias": (600,),
    "context.weight": (600, 300), "context.bias": (600,),
    "target.weight": (600, 300), "target.bias": (600,),
    "rate.weight": (600, 300), "rate.bias": (600,),
    "head.weight": (16, 600), "head.bias": (16,),
}


class RowSparseLinear(nn.Module):
    """300 stored active coefficients/row, identical dense temporary execution."""
    def __init__(self):
        super().__init__()
        self.weight = nn.Parameter(torch.empty(WIDTH, FAN_IN))
        self.bias = nn.Parameter(torch.empty(WIDTH))
        nn.init.kaiming_uniform_(self.weight, a=math.sqrt(5))
        nn.init.uniform_(self.bias, -1 / math.sqrt(FAN_IN), 1 / math.sqrt(FAN_IN))

    def forward(self, value, routing):
        dense = self.weight.new_zeros((WIDTH, WIDTH)).scatter(1, routing, self.weight)
        return nn.functional.linear(value, dense, self.bias)


class FastSlowHeldFlow(nn.Module):
    """Split coefficient banks or one connected graph, shared J innovation/readout."""
    def __init__(self, arm):
        super().__init__()
        require(arm in ARMS, "FASTSLOW_ARM")
        self.arm, self.hidden_size = arm, WIDTH
        self.execution_deadline = None
        self.input = nn.Linear(48, WIDTH)
        self.context, self.target, self.rate = (RowSparseLinear() for _ in range(3))
        self.head = nn.Linear(WIDTH, 16)
        self.innovation_K = nn.Parameter(torch.zeros(WIDTH, len(CONTINUOUS)))
        rows = torch.arange(WIDTH)[:, None]
        columns = torch.arange(FAN_IN)[None, :]
        routing = ((rows // FAN_IN) * FAN_IN + columns if arm == "split"
                   else (rows + columns) % WIDTH)
        lower = torch.full((WIDTH,), 1000.)
        upper = torch.full((WIDTH,), 3600000.)
        if arm == "split":
            lower[FAN_IN:], upper[:FAN_IN] = 60000., 60000.
        self.register_buffer("routing", routing, persistent=False)
        self.register_buffer("tau_lower", lower, persistent=False)
        self.register_buffer("tau_width", upper - lower, persistent=False)
        self.register_buffer("continuous", torch.tensor(CONTINUOUS), persistent=False)
        with torch.no_grad():
            self.rate.weight.zero_()
            physical = torch.cat((torch.full((FAN_IN,), 20000.),
                                  torch.full((FAN_IN,), 300000.)))
            self.rate.bias.copy_(torch.logit((physical - lower) / (upper - lower)))
        require({n: tuple(p.shape) for n, p in self.named_parameters()} == SHAPES,
                "FASTSLOW_PARAMETER_SHAPES")
        require(sum(p.numel() for p in self.parameters()) == PARAMETERS,
                "FASTSLOW_PARAMETER_COUNT")

    def initial(self, batch_size):
        require(type(batch_size) is int and batch_size > 0, "BATCH_SIZE")
        p = self.input.weight
        zero = p.new_zeros((batch_size, WIDTH))
        return HeldFlowState(zero, zero.clone(), torch.full_like(zero, 60000.),
                             torch.zeros(batch_size, device=p.device, dtype=torch.bool))

    def step(self, inputs, state, elapsed_ms, *, event=True, reset=False,
             return_current=False):
        if self.execution_deadline is not None:
            require(time.monotonic() < self.execution_deadline, "RUN_TIME_BUDGET")
        require(isinstance(state, HeldFlowState) and isinstance(state.h, torch.Tensor)
                and state.h.ndim == 2 and state.h.shape[1] == WIDTH, "FASTSLOW_STATE")
        n, p, checks = state.h.shape[0], self.input.weight, Checks()
        checks.metadata(n > 0 and type(event) is bool and type(reset) is bool
                        and type(return_current) is bool, "STEP_FLAGS")
        for value, shape in ((inputs, (n, 48)), (state.h, (n, WIDTH)),
                             (state.mu, (n, WIDTH)), (state.tau, (n, WIDTH))):
            checks.metadata(isinstance(value, torch.Tensor) and value.shape == shape
                            and value.device == p.device and value.dtype == p.dtype
                            and value.dtype in (torch.float32, torch.float64), "HELD_TENSOR")
            checks.finite(value)
        checks.metadata(isinstance(state.initialized, torch.Tensor)
                        and state.initialized.shape == (n,)
                        and state.initialized.dtype == torch.bool
                        and state.initialized.device == p.device, "HELD_INITIALIZED")
        checks.metadata(isinstance(elapsed_ms, torch.Tensor)
                        and elapsed_ms.shape == (n,) and elapsed_ms.device == p.device
                        and elapsed_ms.dtype in (torch.float32, torch.float64), "HELD_ELAPSED")
        checks.predicate(lambda: torch.isfinite(elapsed_ms).all()
                         & ((elapsed_ms.double() >= 0)
                            & (elapsed_ms.double() <= 9007199254740991)).all(), "ELAPSED")
        checks.predicate(lambda: ((state.tau >= self.tau_lower)
                         & (state.tau <= self.tau_lower + self.tau_width)).all(), "TAU_RANGE")
        values, masks, ages = inputs[:, :16], inputs[:, 16:32], inputs[:, 32:]
        lower = inputs.new_tensor([-1 if i in (5, 11) else 0 for i in range(16)])
        checks.predicate(lambda: ((masks == 0) | (masks == 1)).all()
                         & ((values >= lower) & (values <= 1)).all()
                         & ((masks != 0) | (values == 0)).all()
                         & ((ages >= 0) & (ages <= 1)).all(), "HELD_ENCODED_INPUT")
        if reset:
            state = state.reset()
        hidden = checked_flow(checks, state.h, state.mu, state.tau, elapsed_ms.to(p.dtype))
        target, tau, initialized = state.mu, state.tau, state.initialized
        current_observation = None
        if event:
            indices = torch.nonzero(masks.bool().any(dim=1), as_tuple=False).flatten()
            if indices.numel():
                prior = hidden[indices]
                encoded = torch.tanh(checks.finite(self.input(inputs[indices])))
                context = torch.tanh(checks.finite(
                    self.context(checks.finite(encoded + prior), self.routing)))
                new_target = torch.tanh(checks.finite(self.target(context, self.routing)))
                logits = checks.finite(self.rate(context, self.routing))
                new_tau = checks.finite(
                    self.tau_lower + self.tau_width * torch.sigmoid(logits))
                current = normalized(checks.finite(decoded(checks.finite(self.head(prior)))))
                if return_current:
                    current_observation = {"indices": indices, "prediction": current,
                                           "initialized": initialized[indices]}
                residual = checks.finite(
                    masks[indices] * (normalized(values[indices]) - current))
                adjustment = torch.tanh(checks.finite(nn.functional.linear(
                    residual.index_select(1, self.continuous), self.innovation_K)))
                corrected = checks.finite(prior + checks.finite((1 - prior.abs()) * adjustment))
                hidden = hidden.index_copy(
                    0, indices, torch.where(initialized[indices, None], corrected, encoded))
                target = target.index_copy(0, indices, new_target)
                tau = tau.index_copy(0, indices, new_tau)
                initialized = initialized.index_fill(0, indices, True)
        forecast = checked_flow(checks, hidden, target, tau, inputs.new_full((n,), 15000.))
        prediction = checks.finite(decoded(checks.finite(self.head(forecast))))
        checks.finish()
        new_state = HeldFlowState(hidden, target, tau, initialized)
        return ((prediction, new_state, current_observation) if return_current
                else (prediction, new_state))

    def export_tensors(self):
        return dict(self.named_parameters())


def build_kernel(arm, seed=SEED):
    require(type(seed) is int and seed == SEED, "FROZEN_INITIALIZATION_SEED")
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(seed)
        return FastSlowHeldFlow(arm)


def tensor_bytes(value):
    return value.numel() * value.element_size()


def capacity_record(model, optimizer=None):
    parameters = {n: {"shape": list(p.shape), "elements": p.numel(),
                      "bytes": tensor_bytes(p), "trainable": p.requires_grad}
                  for n, p in model.named_parameters()}
    state = model.initial(1)
    result = {"parameterCount": sum(v["elements"] for v in parameters.values()),
              "parameters": parameters,
              "statePerRow": {n: {"elements": v.numel(), "bytes": tensor_bytes(v)}
                             for n, v in zip(state._fields, state)},
              "stateBytesPerRow": sum(tensor_bytes(v) for v in state),
              "immutableBuffers": {n: {"shape": list(v.shape), "bytes": tensor_bytes(v)}
                                   for n, v in model.named_buffers()},
              "denseTemporaryElementsPerLayerCall": WIDTH * WIDTH,
              "denseTemporaryBytesPerLayerCall": WIDTH * WIDTH * model.input.weight.element_size()}
    if optimizer is not None:
        slots = {}
        for name, p in model.named_parameters():
            row = optimizer.state.get(p, {})
            require(set(row) == {"step", "exp_avg", "exp_avg_sq"}, "ADAM_SLOT_KEYS")
            require(row["step"].numel() == 1 and all(
                row[k].shape == p.shape and bool(torch.isfinite(row[k]).all())
                for k in ("exp_avg", "exp_avg_sq")), "ADAM_SLOT_SHAPES")
            require(bool(torch.isfinite(row["step"]).all()), "ADAM_STEP_FINITE")
            slots[name] = {k: {"elements": v.numel(), "bytes": tensor_bytes(v)}
                           for k, v in row.items()}
            slots[name]["updates"] = int(row["step"].item())
        result["adam"] = slots
        result["adamBytes"] = sum(v["bytes"] for row in slots.values()
                                  for v in row.values() if isinstance(v, dict))
    return result


def export_model(directory, model, tensors):
    directory = Path(directory)
    require(tuple(tensors) == tuple(SHAPES), "FASTSLOW_TENSOR_ORDER")
    require(all(isinstance(tensors[n], torch.Tensor)
                and tuple(tensors[n].shape) == shape and tensors[n].dtype == torch.float32
                and bool(torch.isfinite(tensors[n]).all()) for n, shape in SHAPES.items()),
            "FASTSLOW_EXPORT_TENSORS")
    directory.mkdir()
    write_tensor_file(directory / "weights.f32le", tensors)
    manifest = {"format": FORMAT, "featureSchema": SCHEMA, "arm": model.arm,
                "width": WIDTH, "fanIn": FAN_IN, "parameterCount": PARAMETERS,
                "tensorOrder": list(SHAPES),
                "weightsSha256": file_digest(directory / "weights.f32le")}
    write_json(directory / "manifest.json", manifest)
    return manifest


def load_model(directory, expected_sha256, expected_arm):
    directory = Path(directory)
    manifest = read_json(directory / "manifest.json", 8192)
    expected = {"format": FORMAT, "featureSchema": SCHEMA, "arm": expected_arm,
                "width": WIDTH, "fanIn": FAN_IN, "parameterCount": PARAMETERS,
                "tensorOrder": list(SHAPES), "weightsSha256": expected_sha256}
    require(manifest == expected and expected_arm in ARMS, "FASTSLOW_MANIFEST")
    path = directory / "weights.f32le"
    require(not path.is_symlink() and path.is_file()
            and path.stat().st_size == PARAMETERS * 4, "FASTSLOW_WEIGHT_SIZE")
    raw = path.read_bytes()
    require(len(raw) == PARAMETERS * 4 and digest(raw) == expected_sha256,
            "FASTSLOW_WEIGHT_HASH")
    values = array.array("f")
    values.frombytes(raw)
    if sys.byteorder != "little":
        values.byteswap()
    flat = torch.tensor(values, dtype=torch.float32)
    require(bool(torch.isfinite(flat).all()), "FASTSLOW_NONFINITE_WEIGHTS")
    model, offset = build_kernel(expected_arm), 0
    with torch.no_grad():
        for name, p in model.named_parameters():
            p.copy_(flat[offset:offset + p.numel()].reshape(SHAPES[name]))
            offset += p.numel()
    require(offset == PARAMETERS, "FASTSLOW_WEIGHT_LENGTH")
    return model.requires_grad_(False).eval(), manifest
