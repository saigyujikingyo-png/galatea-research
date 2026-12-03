"""Inactive research objective: compete across slots at one time, never across time."""
from __future__ import annotations
import importlib.util
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
_RUNTIME_PATH = HERE.parent / "adaptive-visual-continuation" / "runtime.py"
_RUNTIME_NAME = "visual_continuation_runtime"
rt = sys.modules.get(_RUNTIME_NAME)
if rt is None:
    _spec = importlib.util.spec_from_file_location(_RUNTIME_NAME, _RUNTIME_PATH)
    rt = importlib.util.module_from_spec(_spec)
    sys.modules[_RUNTIME_NAME] = rt
    try:
        _spec.loader.exec_module(rt)
    except BaseException:
        del sys.modules[_RUNTIME_NAME]
        raise
elif Path(rt.__file__).resolve() != _RUNTIME_PATH:
    raise ImportError("continuation runtime belongs to another source")
reference = rt.load_file("visual_joint_reference", _RUNTIME_PATH.with_name("experiment.py"))
np, torch = rt.np, rt.torch
from policy import FEATURES, value_loss
from belief_policy import CONTEXT_FEATURES
from torch.nn import functional as F


def joint_value_loss(predicted, target, valid, *, ranking_weight=.2, tie_tolerance=1e-6):
    """Keep T; the existing 2-D masked loss accepts S*8 candidates per row.

    Its Huber still averages every valid cell. Only the ranking grouping and
    denominator change: valid times instead of valid (time, slot) rows.
    """
    if (predicted.ndim != 3 or predicted.shape != target.shape
            or target.shape != valid.shape or predicted.shape[-1] != 8
            or valid.dtype != torch.bool):
        raise ValueError("joint loss requires [time, slot, 8] and bool mask")
    if not valid.any():
        # An empty differentiable selection avoids masked NaN/Inf times zero.
        return predicted[valid].sum()
    t = predicted.shape[0]
    return value_loss(predicted.reshape(t, -1), target.reshape(t, -1),
                      valid.reshape(t, -1), ranking_weight, tie_tolerance)


def sequence_scores(network, example, device="cpu"):
    """The original full-prefix forward and birth resets; no second forward."""
    x, m, y, valid = [torch.as_tensor(example[k], device=device)
                      for k in ("values", "known", "targets", "valid")]
    c, cm = [torch.as_tensor(example[k], device=device)
             for k in ("context_values", "context_known")]
    reset = torch.as_tensor(example["resets"], device=device)
    if (x.ndim != 3 or x.shape != m.shape or x.shape[-1] != len(FEATURES)
            or y.shape != valid.shape or y.shape != (*x.shape[:2], 8)
            or c.shape != (x.shape[0], len(CONTEXT_FEATURES)) or c.shape != cm.shape
            or reset.shape != x.shape[:2]
            or any(a.dtype != torch.bool for a in (m, valid, cm, reset))
            or not valid.any() or not 0 <= example["scene_slot"] < x.shape[1]):
        raise ValueError("original sequence/mask and scene slot required")
    state = torch.zeros(x.shape[1], network.hidden, device=device)
    scores = []
    for t in range(x.shape[0]):
        state = torch.where(reset[t, :, None], torch.zeros_like(state), state)
        score, state = network(x[t].float(), m[t], state, c[t].float(), cm[t])
        scores.append(score)
    return torch.stack(scores), y.float(), valid


def joint_sequence_loss_with_parts(network, example, device="cpu"):
    predicted, target, valid = sequence_scores(network, example, device)
    loss = joint_value_loss(predicted, target, valid)
    with torch.no_grad():
        p, y = predicted.detach(), target.detach()
        parts = {}
        for name in ("scene", "object"):
            slots = torch.arange(p.shape[1], device=device) == example["scene_slot"]
            if name == "object":
                slots = ~slots
            mask = valid & slots[None, :, None]
            parts[name] = dict(huber_numerator=float(F.smooth_l1_loss(
                p[mask], y[mask], reduction="sum").cpu()), huber_denominator=int(mask.sum().cpu()))
        pp, yy, mm = (a.reshape(a.shape[0], -1) for a in (p, y, valid))
        rows = mm.any(-1)
        pp, yy, mm = pp[rows], yy[rows], mm[rows]
        best = yy.masked_fill(~mm, -torch.inf).max(-1, keepdim=True).values
        optimal = mm & (yy >= best - 1e-6)
        logp = F.log_softmax(pp.masked_fill(~mm, -torch.inf), dim=-1)
        terms = -logp.masked_fill(~optimal, 0).sum(-1) / optimal.sum(-1)
        parts["joint_ranking"] = dict(numerator=float(terms.sum().cpu()),
            denominator=int(rows.sum().cpu()), tied_best_counts=optimal.sum(-1).cpu().tolist(),
            grouping="one-time-all-valid-slots-and-heads")
        parts["loss"] = float(loss.detach().cpu())
    return loss, parts


def train_joint(network, examples, *, seed, device):
    """Original fixed training loop; only the objective call differs."""
    prior = reference.prior
    if seed not in reference.SEEDS or any(k not in examples for k in prior.sample_schedule()):
        raise prior.IncompleteCohort("complete fixed 16 x 3 cohort required")
    torch.manual_seed(seed)
    network.to(device).train().requires_grad_(True)
    optimizer = torch.optim.Adam(network.parameters(), lr=.001)
    history = []
    for step, (row, slot) in enumerate(prior.sample_schedule()):
        loss, parts = joint_sequence_loss_with_parts(network, examples[row, slot], device)
        if not torch.isfinite(loss):
            raise ValueError("non-finite joint loss")
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        norm = torch.nn.utils.clip_grad_norm_(network.parameters(), 1.)
        if not torch.isfinite(norm):
            raise ValueError("non-finite joint gradient")
        optimizer.step()
        history.append(dict(step=step, row=row, slot=slot, **parts))
    if any(not torch.isfinite(p).all() for p in network.parameters()):
        raise ValueError("non-finite joint final weights")
    return history