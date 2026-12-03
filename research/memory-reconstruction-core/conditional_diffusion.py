"""IF-14 categorical conditional diffusion and a clamped modern Hopfield control.

Import is numpy-only. Explicit construction/training/loading uses existing torch.
The original generator, visible encoder, provenance and calibration remain in
reconstruct.py. This module does not authenticate sources or authorize use.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass
import hashlib
import json
import math
from pathlib import Path
import time

import numpy as np
import reconstruct as base

FORMAT = "if14-conditional-reconstruction/v1"
REQUEST_FORMAT = "if14-reconstruction-request/v1"


@dataclass(frozen=True)
class DiffusionConfig:
    steps: int = 16
    chains: int = 8
    hidden: int = 368
    time_width: int = 16
    cosine_offset: float = .008
    auxiliary_ce: float = 1.
    sampler_seed: int = 20261106

    def __post_init__(self):
        if asdict(self) != dict(steps=16, chains=8, hidden=368, time_width=16,
                              cosine_offset=.008, auxiliary_ce=1., sampler_seed=20261106):
            raise ValueError("only the frozen IF-14 diffusion recipe is supported")


FROZEN_DIFFUSION = DiffusionConfig()
HOPFIELD_STEPS = 8
HOPFIELD_BETA = 8.


def schedule(config=FROZEN_DIFFUSION):
    t = np.arange(config.steps + 1, dtype=np.float64) / config.steps
    abar = np.cos((t + config.cosine_offset) / (1 + config.cosine_offset) * math.pi / 2) ** 2
    abar /= abar[0]
    abar[0], abar[-1] = 1., 0.
    alpha = np.r_[1., abar[1:] / abar[:-1]]
    return abar, alpha


def transition(categories, t, config=FROZEN_DIFFUSION):
    if type(categories) is not int or categories < 2 or type(t) is not int or not 1 <= t <= config.steps:
        raise ValueError("invalid transition dimensions/time")
    _, alpha = schedule(config)
    return alpha[t] * np.eye(categories) + (1 - alpha[t]) / categories


def reverse_probabilities(clean, noisy, t, *, exact_posterior=False, config=FROZEN_DIFFUSION):
    """Normalized joint-mixture; exact_posterior also supports a one-hot x0.

    The learned t=1 distribution is the direct clean head. This is deliberately
    NOT a mixture of individually normalized q(x[t-1] | x[t], x0) posteriors.
    """
    p = np.asarray(clean, dtype=np.float64)
    if p.ndim != 2 or not np.isfinite(p).all() or (p < 0).any() or not np.allclose(p.sum(1), 1):
        raise ValueError("invalid clean distribution")
    noisy, t = np.asarray(noisy), np.asarray(t)
    if (noisy.shape != (len(p),) or t.shape != (len(p),) or noisy.dtype.kind not in "iu"
            or t.dtype.kind not in "iu" or (noisy < 0).any() or (noisy >= p.shape[1]).any()
            or (t < 1).any() or (t > config.steps).any()):
        raise ValueError("invalid noisy values/time")
    abar, alpha = schedule(config)
    k = p.shape[1]
    prior = abar[t - 1, None] * p + (1 - abar[t - 1, None]) / k
    like = alpha[t, None] * np.eye(k)[noisy] + (1 - alpha[t, None]) / k
    result = like * prior
    result /= result.sum(1, keepdims=True)
    if not exact_posterior:
        result[t == 1] = p[t == 1]
    return result


def _field_observations(x, schema):
    layout = list(base._layout(schema))[:len(schema.fields)]
    mask = np.stack([x[:, flag] == 1 for _, flag in layout], axis=1)
    values = np.stack([x[:, sl].argmax(1) for sl, _ in layout], axis=1)
    return values, mask


def planned_parameters(schema, config=FROZEN_DIFFUSION):
    width = schema.input_width + schema.output_width + config.time_width
    h = config.hidden
    return (width + 1) * h + (h + 1) * h + (h + 1) * schema.output_width


def forward_macs(schema, config=FROZEN_DIFFUSION):
    h = config.hidden
    return (schema.input_width + schema.output_width + config.time_width) * h + h*h + h*schema.output_width


def _sincos(t, config, torch):
    frequencies = torch.exp(torch.arange(config.time_width // 2, device=t.device, dtype=torch.float32)
                            * (-math.log(10000.) / (config.time_width // 2 - 1)))
    angles = t[:, None].float() * frequencies[None, :]
    return torch.cat((angles.sin(), angles.cos()), dim=1)


def _onehot(values, schema, torch):
    return torch.cat([torch.nn.functional.one_hot(values[:, j], len(v.categories)).float()
                      for j, v in enumerate(schema.fields)], dim=1)


def _torch_reverse(clean, noisy, t, abar, alpha, torch, *, exact=False):
    k = clean.shape[1]
    prior = abar[t - 1, None] * clean + (1 - abar[t - 1, None]) / k
    like = alpha[t, None] * torch.nn.functional.one_hot(noisy, k).float() + (1 - alpha[t, None]) / k
    joint = prior * like
    p = joint / joint.sum(1, keepdim=True)
    return p if exact else torch.where((t == 1)[:, None], clean, p)


@dataclass
class DiffusionPrediction(base.Prediction):
    chain_variance: np.ndarray | None = None
    joint_samples: np.ndarray | None = None


class ConditionalDiffusion:
    kind = "categorical-diffusion"

    def __init__(self, schema, seed, device="cpu", config=FROZEN_DIFFUSION):
        if schema.expectedProjectionSpaceId is not None:
            raise ValueError("IF-14 v1 freezes the original unprojected visible schema")
        torch = base._torch()
        self.schema, self.config, self.device = schema, config, str(device)
        self.trained = False
        self.model_id = f"untrained-diffusion:{seed}:{schema.fingerprint}"
        width, h = schema.input_width + schema.output_width + config.time_width, config.hidden
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(seed)
            self.network = torch.nn.Sequential(torch.nn.Linear(width, h, dtype=torch.float32), torch.nn.ReLU(),
                                               torch.nn.Linear(h, h, dtype=torch.float32), torch.nn.ReLU(),
                                               torch.nn.Linear(h, schema.output_width, dtype=torch.float32)).to(device)
        parameters = sum(p.numel() for p in self.network.parameters())
        state_bytes = sum(p.numel()*p.element_size() for p in self.network.state_dict().values())
        if parameters != planned_parameters(schema, config) or state_bytes > base.MODEL_STATE_CAP_BYTES:
            raise ValueError("diffusion numeric state budget")
        self.cost = dict(parameters=parameters, model_storage_bytes=state_bytes, training_steps=0,
                         sample_exposures=0, training_seconds=None, artifact_bytes=None,
                         forward_macs_per_sample=forward_macs(schema, config),
                         forward_calls=0, forward_sample_calls=0, backward_calls=0,
                         inference_steps=config.steps, inference_chains=config.chains,
                         inference_forward_sample_calls_per_query=config.steps*config.chains)

    def predict_batch(self, x):
        x = base._encoded_batch(x, self.schema)
        n, c, f = len(x), self.config.chains, len(self.schema.fields)
        if not self.trained:
            return DiffusionPrediction(base._uniform(self.schema, n), np.zeros((n, f), dtype=bool))
        if n == 0:
            return DiffusionPrediction(base._uniform(self.schema, 0), np.zeros((0, f), dtype=bool))
        torch = base._torch()
        # One independent RNG per visible row. No batch position, ID or hidden
        # target can affect the stochastic path; duplicate views share noise.
        uniforms = []
        for row in x:
            hashed = hashlib.sha256(np.asarray(row, dtype="<f4").tobytes()
                                    + str(self.config.sampler_seed).encode()).digest()
            rng = np.random.default_rng(int.from_bytes(hashed[:16], "little"))
            uniforms.append(rng.random((c, self.config.steps + 1, f)))
        random = torch.as_tensor(np.asarray(uniforms).reshape(n*c, self.config.steps+1, f),
                                 device=self.device, dtype=torch.float64)
        obs, known = _field_observations(x, self.schema)
        known = torch.as_tensor(np.repeat(known, c, axis=0), device=self.device)
        observed = torch.as_tensor(np.repeat(obs, c, axis=0), device=self.device, dtype=torch.long)
        condition = torch.as_tensor(np.repeat(x, c, axis=0), device=self.device)
        cardinalities = torch.as_tensor([len(v.categories) for v in self.schema.fields], device=self.device)
        state = torch.floor(random[:, 0, :] * cardinalities).long()
        state = torch.where(known, observed, state)
        abar0, alpha0 = schedule(self.config)
        abar = torch.as_tensor(abar0, dtype=torch.float32, device=self.device)
        alpha = torch.as_tensor(alpha0, dtype=torch.float32, device=self.device)
        self.network.eval()
        with torch.inference_mode():
            for t0 in range(self.config.steps, 0, -1):
                t = torch.full((n*c,), t0, dtype=torch.long, device=self.device)
                logits = self.network(torch.cat((condition, _onehot(state, self.schema, torch),
                                                 _sincos(t, self.config, torch)), dim=1))
                self.cost["forward_calls"] += 1
                self.cost["forward_sample_calls"] += n*c
                heads = []
                for j, sl in enumerate(base._heads(self.schema)):
                    clean = logits[:, sl].softmax(1)
                    p = _torch_reverse(clean, state[:, j], t, abar, alpha, torch)
                    draw = (random[:, self.config.steps-t0+1, j, None] > p.double().cumsum(1)).sum(1)
                    state[:, j] = torch.where(known[:, j], observed[:, j], draw.clamp(max=p.shape[1]-1))
                    heads.append(p)
                if t0 == 1:
                    last = torch.cat(heads, dim=1).double().reshape(n, c, -1)
            mean = last.mean(1).cpu().numpy()
            variance = last.var(1, unbiased=False).cpu().numpy()
            samples = state.reshape(n, c, f).cpu().numpy()
        return DiffusionPrediction(mean, np.ones((n, f), dtype=bool), None, variance, samples)


def train_diffusion(examples, schema, seed, recipe=base.FROZEN_RECIPE, device="cpu", guard=None):
    torch = base._torch()
    model = ConditionalDiffusion(schema, seed, device)
    optimizer = torch.optim.AdamW(model.network.parameters(), lr=recipe.learning_rate,
                                 weight_decay=recipe.weight_decay)
    abar0, alpha0 = schedule(model.config)
    abar = torch.as_tensor(abar0, dtype=torch.float32, device=device)
    alpha = torch.as_tensor(alpha0, dtype=torch.float32, device=device)
    rng = np.random.default_rng(seed + 900001)
    started = time.perf_counter()
    stream_hash = hashlib.sha256()
    model.cost["initial_model_id"] = model_identity(model)
    model.network.train()
    if guard:
        guard("training", model.cost)
    for x, y, missing in base.training_stream(examples, schema, seed, recipe):
        if guard:
            guard.pending = dict(optimizer_step=model.cost["training_steps"]+1, sample_exposures=len(x))
            guard("training", model.cost)
        for array in (x, y, missing):
            stream_hash.update(array.tobytes())
        xt = y.copy()
        times = rng.integers(1, model.config.steps+1, len(x))
        for j, v in enumerate(schema.fields):
            replacement = rng.integers(0, len(v.categories), len(x))
            corrupt = rng.random(len(x)) >= abar0[times]
            xt[:, j] = np.where(missing[:, j] & corrupt, replacement, y[:, j])
        condition = torch.as_tensor(x, device=device)
        targets, noisy = (torch.as_tensor(a, device=device, dtype=torch.long) for a in (y, xt))
        t = torch.as_tensor(times, device=device, dtype=torch.long)
        mask = torch.as_tensor(missing, device=device)
        optimizer.zero_grad(set_to_none=True)
        logits = model.network(torch.cat((condition, _onehot(noisy, schema, torch),
                                          _sincos(t, model.config, torch)), dim=1))
        model.cost["forward_calls"] += 1
        model.cost["forward_sample_calls"] += len(x)
        terms, vbs, ces = [], [], []
        for j, sl in enumerate(base._heads(schema)):
            clean = logits[:, sl].softmax(1)
            truth = torch.nn.functional.one_hot(targets[:, j], clean.shape[1]).float()
            q = _torch_reverse(truth, noisy[:, j], t, abar, alpha, torch, exact=True)
            p = _torch_reverse(clean, noisy[:, j], t, abar, alpha, torch)
            ce = torch.nn.functional.cross_entropy(logits[:, sl], targets[:, j], reduction="none")
            kl = (q * (q.clamp_min(1e-30).log() - p.clamp_min(1e-30).log())).sum(1)
            vb = torch.where(t == 1, ce, kl)
            terms.append(model.config.steps*vb + model.config.auxiliary_ce*ce)
            vbs.append(vb)
            ces.append(ce)
        loss = (torch.stack(terms, 1)*mask).sum()/mask.sum()
        if not bool(torch.isfinite(loss)):
            raise ValueError("nonfinite diffusion loss")
        loss.backward()
        optimizer.step()
        model.cost["training_steps"] += 1
        model.cost["backward_calls"] += 1
        model.cost["sample_exposures"] += len(x)
        model.cost["final_loss"] = float(loss.detach())
        model.cost["final_vb_term"] = float((torch.stack(vbs, 1)*mask).sum().detach()/mask.sum())
        model.cost["final_auxiliary_ce"] = float((torch.stack(ces, 1)*mask).sum().detach()/mask.sum())
        if guard:
            guard.pending = None
            guard("training", model.cost)
    model.cost["training_seconds"] = time.perf_counter()-started
    model.cost["stream_sha256"] = stream_hash.hexdigest()
    if any(not bool(torch.isfinite(p).all()) for p in model.network.parameters()):
        raise ValueError("nonfinite diffusion weights")
    model.trained = True
    model.model_id = model_identity(model)
    if guard:
        guard("training", model.cost)
    return model


class HopfieldPredictor:
    """Fixed-pattern continuous Hopfield update with visible coordinates clamped.

    It stores the same sampled training rows as nearest; it performs zero learned
    optimizer updates. The query state has free missing-field target coordinates.
    """
    kind = "clamped-hopfield"
    device = "cpu"

    def __init__(self, schema, x, y):
        x = base._encoded_batch(x, schema)
        y = np.asarray(y)
        if (y.shape != (len(x), len(schema.fields)) or y.dtype.kind not in "iu" or not len(x)):
            raise ValueError("invalid Hopfield target bank")
        if any((y[:, j] < 0).any() or (y[:, j] >= len(v.categories)).any() for j, v in enumerate(schema.fields)):
            raise ValueError("Hopfield target outside vocabulary")
        target = np.concatenate([np.eye(len(v.categories), dtype=np.float32)[y[:, j]]
                                 for j, v in enumerate(schema.fields)], axis=1)
        self.patterns = np.concatenate((x, target), axis=1).astype(np.float32)
        if len(x) > 4096 or self.patterns.nbytes > base.MODEL_STATE_CAP_BYTES:
            raise ValueError("Hopfield numeric-state budget")
        self.schema, self.trained = schema, True
        self.cost = dict(parameters=0, learned_parameters=0, training_steps=0, sample_exposures=0,
                         model_storage_bytes=self.patterns.nbytes, artifact_bytes=None,
                         training_seconds=None, inference_steps=HOPFIELD_STEPS,
                         associative_sample_updates=0, bank_rows=len(x),
                         approximate_macs_per_query=2*HOPFIELD_STEPS*len(x)*self.patterns.shape[1])
        self.model_id = model_identity(self)

    def predict_batch(self, x):
        x = base._encoded_batch(x, self.schema)
        values, known = _field_observations(x, self.schema)
        width = self.schema.input_width
        state = np.concatenate((x, base._uniform(self.schema, len(x))), axis=1).astype(np.float64)
        clamp = np.zeros(state.shape, dtype=bool)
        clamp[:, :width] = True
        for j, sl in enumerate(base._heads(self.schema)):
            target = slice(width+sl.start, width+sl.stop)
            clamp[:, target] = known[:, j, None]
            state[:, target] = np.where(known[:, j, None], np.eye(sl.stop-sl.start)[values[:, j]], state[:, target])
        fixed = state.copy()
        for _ in range(HOPFIELD_STEPS):
            scores = HOPFIELD_BETA*(state @ self.patterns.T)
            weights = np.exp(scores-scores.max(1, keepdims=True))
            weights /= weights.sum(1, keepdims=True)
            state = np.where(clamp, fixed, weights @ self.patterns)
        self.cost["associative_sample_updates"] += len(x)*HOPFIELD_STEPS
        return base.Prediction(state[:, width:], np.ones((len(x), len(self.schema.fields)), dtype=bool))


def model_identity(model):
    descriptor = dict(format=FORMAT, kind=model.kind, schema=asdict(model.schema))
    if isinstance(model, ConditionalDiffusion):
        descriptor["sampler"] = asdict(model.config)
        arrays = [(k, t.detach().cpu().numpy()) for k, t in model.network.state_dict().items()]
    elif isinstance(model, HopfieldPredictor):
        descriptor.update(beta=HOPFIELD_BETA, steps=HOPFIELD_STEPS)
        arrays = [("patterns", model.patterns)]
    else:
        raise ValueError("unknown IF-14 predictor")
    h = hashlib.sha256(base.digest(descriptor).encode())
    for name, array in arrays:
        h.update(base.digest([name, list(array.shape), str(array.dtype)]).encode())
        h.update(np.asarray(array, dtype="<f4").tobytes())
    return model.kind+":"+h.hexdigest()


def save_artifact(path, model, profile=None):
    profile = base._profile(model, model.schema, profile)
    if not model.trained or model.model_id != model_identity(model):
        raise ValueError("untrained or modified IF-14 artifact")
    arrays = ({k: v.detach().cpu().numpy() for k, v in model.network.state_dict().items()}
              if isinstance(model, ConditionalDiffusion) else {"patterns": model.patterns})
    metadata = dict(format=FORMAT, kind=model.kind, schema=asdict(model.schema), model_id=model.model_id,
                    config=asdict(model.config) if isinstance(model, ConditionalDiffusion) else
                    dict(beta=HOPFIELD_BETA, steps=HOPFIELD_STEPS), profile=asdict(profile), cost=model.cost)
    data = np.frombuffer(json.dumps(metadata, allow_nan=False, sort_keys=True).encode(), dtype=np.uint8)
    path = Path(path)
    with path.open("xb") as handle:
        np.savez_compressed(handle, metadata=data, **arrays)
    model.cost["artifact_bytes"] = path.stat().st_size
    return dict(sha256=hashlib.sha256(path.read_bytes()).hexdigest(), bytes=path.stat().st_size,
                model_id=model.model_id, profile_id=profile.profile_id)


def load_artifact(path, expected_sha256=None):
    path = Path(path)
    if path.stat().st_size > 20_000_000:
        raise ValueError("artifact size limit")
    if expected_sha256 is not None and hashlib.sha256(path.read_bytes()).hexdigest() != expected_sha256:
        raise ValueError("artifact SHA256 mismatch")
    with np.load(path, allow_pickle=False) as archive:
        metadata = json.loads(archive["metadata"].tobytes())
        arrays = {k: archive[k].copy() for k in archive.files if k != "metadata"}
    if metadata["format"] != FORMAT or sum(a.nbytes for a in arrays.values()) > base.MODEL_STATE_CAP_BYTES:
        raise ValueError("invalid IF-14 artifact format/state size")
    if any(a.dtype != np.float32 or not np.isfinite(a).all() for a in arrays.values()):
        raise ValueError("invalid IF-14 artifact numeric state")
    schema = base._schema_from_dict(metadata["schema"])
    if metadata["kind"] == ConditionalDiffusion.kind:
        model = ConditionalDiffusion(schema, 0, "cpu", DiffusionConfig(**metadata["config"]))
        torch = base._torch()
        model.network.load_state_dict({k: torch.from_numpy(v) for k, v in arrays.items()}, strict=True)
    elif metadata["kind"] == HopfieldPredictor.kind:
        if metadata["config"] != dict(beta=HOPFIELD_BETA, steps=HOPFIELD_STEPS) or set(arrays) != {"patterns"}:
            raise ValueError("Hopfield artifact config")
        patterns = arrays["patterns"]
        width = schema.input_width
        if patterns.ndim != 2 or patterns.shape[1] != width+schema.output_width:
            raise ValueError("Hopfield artifact shape")
        y = np.stack([patterns[:, width+sl.start:width+sl.stop].argmax(1) for sl in base._heads(schema)], 1)
        model = HopfieldPredictor(schema, patterns[:, :width], y)
        if not np.array_equal(model.patterns, patterns):
            raise ValueError("Hopfield artifact target encoding")
    else:
        raise ValueError("unknown IF-14 artifact kind")
    model.trained = True
    model.model_id = model_identity(model)
    if model.model_id != metadata["model_id"]:
        raise ValueError("IF-14 content identity mismatch")
    model.cost.update({k: v for k, v in metadata["cost"].items()
                       if k not in ("parameters", "model_storage_bytes")})
    model.cost["artifact_bytes"] = path.stat().st_size
    profile = base._profile(model, schema, base.CalibrationProfile(**metadata["profile"]))
    return model, profile


def reconstruct_request(request, model, profile):
    """Pure inference interface; current source authorization is the caller's job."""
    required = {"format", "query_id", "observed_values", "observed_mask", "cue_values", "evidence_refs",
                "expected_model_id", "expected_profile_id"}
    if (not isinstance(request, dict) or set(request) != required or request["format"] != REQUEST_FORMAT
            or not isinstance(request["query_id"], str) or not request["query_id"] or len(request["query_id"]) > 256
            or request["expected_model_id"] != model.model_id
            or request["expected_profile_id"] != profile.profile_id):
        raise ValueError("IF-14 request identity/shape mismatch")
    # base.reconstruct preserves observations and handles original source gates.
    # Capture the one actual predictor result to attach uncertainty without a
    # second sampling pass or a mutable global last-result cache.
    class Capture:
        schema, model_id, trained = model.schema, model.model_id, model.trained
        prediction = None
        def predict_batch(self, x):
            self.prediction = model.predict_batch(x)
            return self.prediction
    capture = Capture()
    output = base.reconstruct(request["observed_values"], request["observed_mask"], request["cue_values"],
                              model.schema, capture, request["evidence_refs"], profile=profile)
    output.update(format=FORMAT, query_id=request["query_id"], semantics="CONDITIONAL_INFERENCE_NOT_FACT",
                  visible_query_key=base.provider_query(request["observed_values"], request["observed_mask"],
                                                       request["cue_values"], model.schema)["query_key"],
                  sampler=asdict(model.config) if isinstance(model, ConditionalDiffusion) else
                  dict(beta=HOPFIELD_BETA, steps=HOPFIELD_STEPS),
                  source_authorization="CALLER_MUST_REVALIDATE_CURRENT_SOURCES",
                  uncertainty_semantics="FINITE_CHAIN_DISAGREEMENT_NOT_CALIBRATED_ERROR_BOUND")
    variance = getattr(capture.prediction, "chain_variance", None)
    for j, (field, sl) in enumerate(zip(output["fields"], base._heads(model.schema))):
        field["chain_variance"] = (dict(zip(model.schema.fields[j].categories, variance[0, sl].tolist()))
                                   if variance is not None and field["basis"] == "inference" else None)
    return output
