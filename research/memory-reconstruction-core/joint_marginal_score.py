"""Fixed mixed proper score over the original conditional joint; no import work."""
from __future__ import annotations

import hashlib
from pathlib import Path
import time

import numpy as np
import reconstruct as base
import joint_conditional as joint

OBJECTIVE = "if14-half-joint-half-marginal/v1"


def score_terms(logits, x, y, missing, schema):
    """Return (joint, marginal, half/half) losses with one missing-target divisor.

    The original target validator rejects an empty target batch. Select missing
    rows BEFORE marginal reduction, so no unused all--inf slice enters autograd.
    """
    torch = base._torch()
    _, y, missing, values, known, _ = joint._targets(x, y, missing, schema)
    if (not isinstance(logits, torch.Tensor) or tuple(logits.shape) != (len(y), joint.STATE_COUNT)
            or logits.dtype not in (torch.float32, torch.float64)
            or not bool(torch.isfinite(logits).all())):
        raise ValueError("expected finite float32/float64 [batch,512] logits")
    states = joint.state_table(schema)
    compatible = torch.as_tensor(joint._compatible(states, values, known), device=logits.device)
    logp = torch.log_softmax(logits.masked_fill(~compatible, -torch.inf), dim=1)
    indices = torch.as_tensor(np.ravel_multi_index(y.T, joint.CARDS).copy(), device=logits.device)
    divisor = int(missing.sum())
    joint_loss = -logp.gather(1, indices[:, None]).sum() / divisor
    marginal_sum = logits.new_zeros(())
    for j in range(len(joint.CARDS)):
        rows = np.flatnonzero(missing[:, j])
        if not len(rows):
            continue
        selected = logp[torch.as_tensor(rows, device=logits.device)]
        target_states = torch.as_tensor(states[None, :, j] == y[rows, j, None], device=logits.device)
        marginal_sum = marginal_sum - torch.logsumexp(selected.masked_fill(~target_states, -torch.inf), dim=1).sum()
    marginal_loss = marginal_sum / divisor
    mixed_loss = .5 * joint_loss + .5 * marginal_loss
    if not bool(torch.isfinite(mixed_loss)):
        raise ValueError("conditional mixed score is not representable in the input dtype")
    return joint_loss, marginal_loss, mixed_loss


def mixed_nll(logits, x, y, missing, schema):
    return score_terms(logits, x, y, missing, schema)[2]


def fit_mixed(model, batches, *, updates, batch_size, max_seconds=120., observer=None):
    """Only explicit fresh handwritten-micro or frozen-formal input streams."""
    if (type(model) is not joint.JointConditional or type(updates) is not int
            or type(batch_size) is not int or (updates, batch_size) not in ((4, 4), (1000, 64))
            or not 0 < max_seconds <= 120 or model.trained
            or model.cost["optimizer_attempted_calls"] or model.loaded_training_receipt is not None):
        raise ValueError("fresh original joint and a frozen mixed training budget required")
    torch = base._torch()
    if any(p.dtype != torch.float32 or p.device.type != "cpu" for p in model.network.parameters()):
        raise ValueError("mixed training requires CPU float32 state")
    model.cost.update(objective=OBJECTIVE, objective_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                      loss_calls=0, loss_completed_calls=0, training_state="RUNNING")
    started = time.monotonic()
    iterator = iter(batches)

    def report(stage):
        model.cost["training_seconds"] = time.monotonic() - started
        if observer is not None:
            observer(stage, dict(model.cost))
        if model.cost["training_seconds"] >= max_seconds:
            raise TimeoutError("mixed training deadline exhausted")

    try:
        optimizer = torch.optim.AdamW(model.network.parameters(), lr=.001, weight_decay=.0001)
        model.network.train()
        for _ in range(updates):
            report("before_batch")
            x, y, missing = next(iterator)
            x, y, missing, _, _, cues = joint._targets(x, y, missing, model.schema)
            if len(x) != batch_size:
                raise ValueError("mixed batch size differs from protocol")
            model.cost["sample_exposures"] += len(x)
            model.cost["missing_target_exposures"] += int(missing.sum())
            optimizer.zero_grad(set_to_none=True)
            model.cost["forward_calls"] += 1
            model.cost["forward_sample_calls"] += len(x)
            logits = model.network(torch.as_tensor(cues.copy(), dtype=torch.float32))
            model.cost["forward_completed_calls"] += 1
            model.cost["loss_calls"] += 1
            report("loss_pending")
            loss = mixed_nll(logits, x, y, missing, model.schema)
            model.cost["loss_completed_calls"] += 1
            model.cost["backward_calls"] += 1
            loss.backward()
            model.cost["backward_completed_calls"] += 1
            if any(p.grad is None or not bool(torch.isfinite(p.grad).all()) for p in model.network.parameters()):
                raise ValueError("missing or nonfinite mixed gradient")
            report("before_optimizer")
            model.cost["optimizer_attempted_calls"] += 1
            model.cost["optimizer_pending"] = True
            report("optimizer_pending")
            optimizer.step()
            model.cost["optimizer_calls"] += 1
            model.cost["optimizer_pending"] = False
            model.cost["final_loss"] = float(loss.detach())
            report("optimizer_completed")
        model.model_id = joint.model_identity(model)
        model.trained = True
        model.cost["training_state"] = "COMPLETE"
        return model
    except BaseException:
        model.cost["training_state"] = "UNKNOWN" if model.cost["optimizer_pending"] else "FAILED"
        raise
    finally:
        model.cost["training_seconds"] = time.monotonic() - started
        if observer is not None:
            observer("training_exit", dict(model.cost))
