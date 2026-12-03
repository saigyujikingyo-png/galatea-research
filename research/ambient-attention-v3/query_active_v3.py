"""One explicit objective profile; frozen N5 remains an exact delegate."""
import torch
from config_v3 import CONTRACT
from loss_v3 import objective as original_objective, raw_bce

NEW_PROFILE = "N5_QUERY_ACTIVE"
REFERENCE_PROFILE = "N5"


def query_active_loss(outputs, batch):
    mask = batch["valid"][..., None] * batch["query"] * (1 + 3 * batch["active"])
    denominator = mask.sum()
    loss = (raw_bce(outputs["active"], batch["active"]) * mask).sum() / denominator.clamp_min(1)
    count = dict(
        eligibleClassWindows=int((batch["valid"][..., None] * batch["query"]).sum()),
        weightedDenominator=float(denominator),
        positiveWindows=int((batch["valid"][..., None] * batch["query"] * batch["active"]).sum()),
        emptySupport=bool(denominator == 0))
    return loss, count


def objective_for_profile(outputs, batch, profile):
    if profile == REFERENCE_PROFILE:
        return original_objective(outputs, batch, "N5")
    if profile != NEW_PROFILE:
        raise ValueError("QUERY_ACTIVE_PROFILE")
    _, original_parts, original_counts = original_objective(outputs, batch, "N5")
    active, support = query_active_loss(outputs, batch)
    parts = dict(original_parts)
    parts["active"] = active
    base = parts["presence"] + active + parts["passive"] + .25 * parts["mask"] + .05 * parts["future"]
    parts["base"] = base
    total = base + CONTRACT["loss"]["conditionalWeight"] * parts["conditional"]
    total = total + CONTRACT["loss"]["transitionWeight"] * (parts["boundary"] + parts["persistence"])
    counts = dict(original_counts)
    counts["queryActiveSupport"] = support
    return total, parts, counts
