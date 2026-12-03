"""Explicit 512-state conditional distribution. Import never loads torch or trains."""
from __future__ import annotations

from dataclasses import asdict, dataclass
import hashlib
import io
import itertools
import json
from pathlib import Path
import time
import zipfile

import numpy as np
import reconstruct as base

FORMAT = "if14-joint-checkpoint/v1"
KIND = "explicit-joint-conditional"
CARDS = (2, 4, 2, 2, 8, 2)
HIDDEN = 228
STATE_COUNT = 512
PARAMETERS = 176_300
FORWARD_MACS = 175_332
FORMAL_SEEDS = (17, 29, 43)


def _schema(schema):
    if schema != base.synthetic_schema(False):
        raise ValueError("joint kernel requires the frozen unprojected schema")
    return schema


def state_table(schema):
    _schema(schema)
    states = np.asarray(list(itertools.product(*(range(k) for k in CARDS))), dtype=np.int64)
    states.flags.writeable = False
    return states


def state_order_sha(schema):
    return base.digest({"schema": _schema(schema).fingerprint,
                        "states": state_table(schema).tolist()})


def visible_arrays(x, schema):
    """Gold and identifiers are absent. Missing encoded values must be all zero."""
    _schema(schema)
    x = base._encoded_batch(x, schema)
    values, known = [], []
    for sl, present in list(base._layout(schema))[:len(CARDS)]:
        values.append(x[:, sl].argmax(axis=1))
        known.append(x[:, present].astype(bool))
    return x, np.stack(values, axis=1), np.stack(known, axis=1), x[:, 26:]


def _observations(values, known, n):
    values, known = np.asarray(values), np.asarray(known)
    if (values.shape != (n, 6) or values.dtype.kind not in "iu" or
            known.shape != (n, 6) or known.dtype != np.bool_):
        raise ValueError("observations require integer values and boolean masks")
    if any(np.any(known[:, j] & ((values[:, j] < 0) | (values[:, j] >= k)))
           for j, k in enumerate(CARDS)):
        raise ValueError("known value outside schema")
    # Unknown payload is never inspected for a category value.
    return np.where(known, values, 0), known


def _compatible(states, values, known):
    return ((states[None, :, :] == values[:, None, :]) | ~known[:, None, :]).all(axis=2)


@dataclass
class JointPrediction(base.Prediction):
    joint_log_probabilities: np.ndarray | None = None
    log_normalizers: np.ndarray | None = None
    state_order_sha256: str | None = None


def condition_log_probabilities(log_weights, values, known, schema):
    """Normalize arbitrary finite/-inf log weights after exact observations.

    Also supports conditioning an existing joint a second time. A structurally
    impossible observation raises instead of inventing a distribution.
    """
    states = state_table(schema)
    log_weights = np.asarray(log_weights, dtype=np.float64)
    if (log_weights.ndim != 2 or log_weights.shape[1] != STATE_COUNT or
            np.isnan(log_weights).any() or np.isposinf(log_weights).any()):
        raise ValueError("expected [batch,512] finite or -inf log weights")
    n = len(log_weights)
    values, known = _observations(values, known, n)
    compatible = _compatible(states, values, known)
    masked = np.where(compatible, log_weights, -np.inf)
    maximum = masked.max(axis=1, keepdims=True)
    if not np.isfinite(maximum).all():
        raise ValueError("observations have empty positive-probability support")
    shifted = masked - maximum
    normalizers = np.log(np.exp(shifted).sum(axis=1, keepdims=True))
    logp = shifted - normalizers
    p = np.exp(logp)
    heads = []
    for j, k in enumerate(CARDS):
        head = np.stack([p[:, states[:, j] == category].sum(axis=1)
                         for category in range(k)], axis=1)
        # Exact one-hot preserves observations independently of summation order.
        head[known[:, j]] = np.eye(k)[values[known[:, j], j]]
        heads.append(head)
    return JointPrediction(np.concatenate(heads, axis=1), np.ones((n, 6), dtype=bool),
                           None, logp, (maximum + normalizers).ravel(), state_order_sha(schema))


def condition_logits(logits, values, known, schema):
    logits = np.asarray(logits)
    if not np.isfinite(logits).all():
        raise ValueError("network logits must be finite")
    return condition_log_probabilities(logits, values, known, schema)


def _targets(x, y, missing, schema):
    x, values, known, cues = visible_arrays(x, schema)
    y, missing = np.asarray(y), np.asarray(missing)
    if (y.shape != (len(x), 6) or y.dtype.kind not in "iu" or
            missing.shape != y.shape or missing.dtype != np.bool_ or
            not np.array_equal(missing, ~known) or not missing.any()):
        raise ValueError("targets/missing mask disagree with visible input")
    if any(np.any((y[:, j] < 0) | (y[:, j] >= k)) for j, k in enumerate(CARDS)):
        raise ValueError("target category outside schema")
    if np.any(known & (values != y)):
        raise ValueError("known targets disagree with observations")
    return x, y.astype(np.int64, copy=False), missing, values, known, cues


def joint_nll(logits, x, y, missing, schema):
    """Differentiable conditional joint NLL / total missing categorical targets."""
    torch = base._torch()
    x, y, missing, values, known, _ = _targets(x, y, missing, schema)
    if (logits.ndim != 2 or tuple(logits.shape) != (len(x), STATE_COUNT) or
            logits.dtype not in (torch.float32, torch.float64) or
            not bool(torch.isfinite(logits).all())):
        raise ValueError("invalid joint logits")
    compatible = torch.as_tensor(_compatible(state_table(schema), values, known), device=logits.device)
    indices = torch.as_tensor(np.ravel_multi_index(y.T, CARDS).copy(), device=logits.device)
    masked = logits.masked_fill(~compatible, -torch.inf)
    # Normalize before gathering: logsumexp(masked) - a large target logit can
    # lose both the small NLL and the correct backward normalization in float32.
    terms = -torch.log_softmax(masked, dim=1).gather(1, indices[:, None]).squeeze(1)
    return terms.sum() / int(missing.sum())


class JointConditional:
    kind = KIND

    def __init__(self, schema, seed):
        self.schema, self.seed, self.device = _schema(schema), int(seed), "cpu"
        if isinstance(seed, bool) or not isinstance(seed, int) or not 0 <= seed < 2**63:
            raise ValueError("seed must be a nonnegative integer")
        torch = base._torch()
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(seed)
            self.network = torch.nn.Sequential(
                torch.nn.Linear(29, HIDDEN, dtype=torch.float32), torch.nn.ReLU(),
                torch.nn.Linear(HIDDEN, HIDDEN, dtype=torch.float32), torch.nn.ReLU(),
                torch.nn.Linear(HIDDEN, STATE_COUNT, dtype=torch.float32))
        if sum(p.numel() for p in self.network.parameters()) != PARAMETERS:
            raise ValueError("parameter budget mismatch")
        self.trained = False
        self.loaded_training_receipt = None
        self.model_id = f"untrained:{KIND}:{seed}"
        self.cost = dict(parameters=PARAMETERS, model_storage_bytes=PARAMETERS*4,
                         forward_macs_per_sample=FORWARD_MACS, forward_calls=0,
                         forward_sample_calls=0, forward_completed_calls=0,
                         backward_calls=0, backward_completed_calls=0,
                         optimizer_attempted_calls=0, optimizer_calls=0, optimizer_pending=False,
                         sample_exposures=0, missing_target_exposures=0,
                         training_seconds=None, training_state="NOT_RUN")

    def predict_batch(self, x):
        x, values, known, cues = visible_arrays(x, self.schema)
        result = condition_logits(np.zeros((len(x), STATE_COUNT)), values, known, self.schema)
        result.supported[:] = self.trained
        result.supported[~known.any(axis=1)] = False
        # The original zero-observation gate has no model forward.
        active = known.any(axis=1) & ~known.all(axis=1)
        if self.trained and active.any():
            torch = base._torch()
            self.network.eval()
            with torch.inference_mode():
                self.cost["forward_calls"] += 1
                self.cost["forward_sample_calls"] += int(active.sum())
                logits = self.network(torch.as_tensor(cues[active].copy(), dtype=torch.float32))
                self.cost["forward_completed_calls"] += 1
            predicted = condition_logits(logits.double().cpu().numpy(), values[active], known[active], self.schema)
            result.probabilities[active] = predicted.probabilities
            result.joint_log_probabilities[active] = predicted.joint_log_probabilities
            result.log_normalizers[active] = predicted.log_normalizers
        return result


def model_identity(model):
    metadata = {"kind": KIND, "schema": model.schema.fingerprint,
                "hidden": HIDDEN, "state_order_sha256": state_order_sha(model.schema)}
    h = hashlib.sha256(base.digest(metadata).encode())
    for name, tensor in sorted(model.network.state_dict().items()):
        array = tensor.detach().cpu().numpy()
        if array.dtype != np.dtype("float32") or not np.isfinite(array).all():
            raise ValueError("checkpoint state must be finite float32")
        h.update(name.encode())
        h.update(np.asarray(array, dtype="<f4").tobytes(order="C"))
    return f"{KIND}:{h.hexdigest()}"


def fit_batches(model, batches, *, updates, batch_size, max_seconds=120., observer=None):
    """Explicit optimizer entry. Caller supplies bounded admitted synthetic/fit rows."""
    if ((updates, batch_size) not in ((4, 4), (1000, 64)) or
            type(updates) is not int or type(batch_size) is not int or
            not 0 < max_seconds <= 120 or model.trained or
            model.cost["optimizer_attempted_calls"] or model.loaded_training_receipt is not None):
        raise ValueError("fresh model and frozen micro/formal training budget required")
    torch = base._torch()
    if any(p.dtype != torch.float32 or p.device.type != "cpu" for p in model.network.parameters()):
        raise ValueError("training requires CPU float32 state")
    start = time.monotonic()
    model.cost["training_state"] = "RUNNING"
    iterator = iter(batches)

    def report(stage):
        model.cost["training_seconds"] = time.monotonic() - start
        if observer is not None:
            observer(stage, dict(model.cost))
        if model.cost["training_seconds"] >= max_seconds:
            raise TimeoutError("training deadline exhausted")

    try:
        optimizer = torch.optim.AdamW(model.network.parameters(), lr=.001, weight_decay=.0001)
        model.network.train()
        for _ in range(updates):
            report("before_batch")
            x, y, missing = next(iterator)
            x, y, missing, _, _, cues = _targets(x, y, missing, model.schema)
            if len(x) != batch_size:
                raise ValueError("batch size differs from frozen budget")
            model.cost["sample_exposures"] += len(x)
            model.cost["missing_target_exposures"] += int(missing.sum())
            optimizer.zero_grad(set_to_none=True)
            model.cost["forward_calls"] += 1
            model.cost["forward_sample_calls"] += len(x)
            logits = model.network(torch.as_tensor(cues.copy(), dtype=torch.float32))
            model.cost["forward_completed_calls"] += 1
            loss = joint_nll(logits, x, y, missing, model.schema)
            if not bool(torch.isfinite(loss)):
                raise ValueError("nonfinite conditional loss")
            model.cost["backward_calls"] += 1
            loss.backward()
            model.cost["backward_completed_calls"] += 1
            if any(p.grad is None or not bool(torch.isfinite(p.grad).all()) for p in model.network.parameters()):
                raise ValueError("missing/nonfinite gradient")
            report("before_optimizer")
            model.cost["optimizer_attempted_calls"] += 1
            model.cost["optimizer_pending"] = True
            # Persist pending before entering an operation with uncertain failure semantics.
            if observer is not None:
                observer("optimizer_pending", dict(model.cost))
            optimizer.step()
            model.cost["optimizer_calls"] += 1
            model.cost["optimizer_pending"] = False
            model.cost["final_loss"] = float(loss.detach())
            report("optimizer_completed")
        model.model_id = model_identity(model)
        model.trained = True
        model.cost["training_state"] = "COMPLETE"
        return model
    except BaseException:
        model.cost["training_state"] = "UNKNOWN" if model.cost["optimizer_pending"] else "FAILED"
        raise
    finally:
        model.cost["training_seconds"] = time.monotonic() - start
        if observer is not None:
            observer("training_exit", dict(model.cost))


def train_joint(examples, schema, seed, *, observer=None):
    """Formal entry: exactly the original fit stream. Not called by author micro."""
    if seed not in FORMAL_SEEDS or not examples or any(ex.split != "train" for ex in examples):
        raise ValueError("formal training needs an admitted fit-only source and frozen seed")
    model = JointConditional(schema, seed)
    return fit_batches(model, base.training_stream(examples, schema, seed, base.FROZEN_RECIPE),
                       updates=1000, batch_size=64, observer=observer)


def _sha(data):
    return hashlib.sha256(data).hexdigest()


def source_pins():
    return {name: _sha(Path(path).read_bytes()) for name, path in
            (("joint_conditional.py", __file__), ("reconstruct.py", base.__file__))}


def save_checkpoint(path, model):
    if (not model.trained or model.cost["optimizer_pending"] or
            model.model_id != model_identity(model)):
        raise ValueError("only a completed immutable model may be exported")
    receipt = model.loaded_training_receipt or model.cost
    metadata = {"format": FORMAT, "schema": asdict(model.schema), "hidden": HIDDEN,
                "state_order_sha256": state_order_sha(model.schema), "model_id": model.model_id,
                "seed": model.seed, "training_receipt": receipt, "source_pins": source_pins()}
    arrays = {name: value.detach().cpu().numpy() for name, value in model.network.state_dict().items()}
    arrays["metadata"] = np.frombuffer(json.dumps(metadata, sort_keys=True, ensure_ascii=False,
                                                  allow_nan=False, separators=(",", ":")).encode(), dtype=np.uint8)
    path = Path(path)
    with path.open("xb") as handle:
        np.savez_compressed(handle, **arrays)
    return {"path": str(path), "sha256": _sha(path.read_bytes()), "model_id": model.model_id}


def load_checkpoint(path, expected_sha256):
    if not base._sha256_hex(expected_sha256):
        raise ValueError("an exact checkpoint SHA256 is required")
    path = Path(path)
    if path.stat().st_size > 4_000_000:
        raise ValueError("checkpoint file exceeds bound")
    data = path.read_bytes()
    if _sha(data) != expected_sha256:
        raise ValueError("checkpoint SHA256 mismatch")
    with zipfile.ZipFile(io.BytesIO(data)) as archive:
        if sum(info.file_size for info in archive.infolist()) > 4_000_000:
            raise ValueError("expanded checkpoint exceeds bound")
    with np.load(io.BytesIO(data), allow_pickle=False) as payload:
        raw_meta = payload["metadata"]
        if raw_meta.dtype != np.uint8 or raw_meta.ndim != 1 or raw_meta.size > 32_768:
            raise ValueError("invalid primitive checkpoint metadata")
        metadata = json.loads(raw_meta.tobytes().decode(), object_pairs_hook=base._unique_json_object)
        required = {"format", "schema", "hidden", "state_order_sha256", "model_id", "seed",
                    "training_receipt", "source_pins"}
        if (not isinstance(metadata, dict) or set(metadata) != required or metadata["format"] != FORMAT or
                metadata["hidden"] != HIDDEN or
                base.digest(metadata["schema"]) != base.synthetic_schema().fingerprint):
            raise ValueError("checkpoint schema/architecture mismatch")
        schema = base.synthetic_schema()
        if metadata["state_order_sha256"] != state_order_sha(schema):
            raise ValueError("checkpoint state ordering mismatch")
        receipt = metadata["training_receipt"]
        if (not isinstance(receipt, dict) or receipt.get("training_state") != "COMPLETE" or
                receipt.get("optimizer_pending") is not False or
                type(receipt.get("optimizer_calls")) is not int or receipt["optimizer_calls"] not in (4, 1000) or
                receipt.get("optimizer_attempted_calls") != receipt["optimizer_calls"] or
                receipt.get("sample_exposures") != (16 if receipt["optimizer_calls"] == 4 else 64_000)):
            raise ValueError("invalid completed training receipt")
        pins = metadata["source_pins"]
        if not isinstance(pins, dict) or set(pins) != set(source_pins()) or not all(base._sha256_hex(v) for v in pins.values()):
            raise ValueError("invalid source provenance")
        # Provenance is retained, not misrepresented as current-source authentication.
        model = JointConditional(schema, metadata["seed"])
        expected = model.network.state_dict()
        if set(payload.files) != set(expected) | {"metadata"}:
            raise ValueError("checkpoint tensor names mismatch")
        torch = base._torch()
        tensors = {}
        for name, template in expected.items():
            array = payload[name]
            if array.shape != tuple(template.shape) or array.dtype != np.float32 or not np.isfinite(array).all():
                raise ValueError("checkpoint tensor shape/dtype/value mismatch")
            tensors[name] = torch.from_numpy(array.copy())
        model.network.load_state_dict(tensors, strict=True)
    model.model_id = model_identity(model)
    if model.model_id != metadata["model_id"]:
        raise ValueError("checkpoint content identity mismatch")
    model.trained = True
    model.loaded_training_receipt = receipt
    return model
