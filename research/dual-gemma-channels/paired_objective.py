"""Paired teacher supervision for the two Gemma receiver arms. All positions are pre-aligned."""
import torch
from torch.nn import functional as F


def paired_objective(student_h, teacher_h, valid, layer_scale, student_rows, choices,
                     target, anchor_rows, teacher_anchor_rows, *, stage):
    """h [pair, member, aligned_question_position, layer, hidden]; rows are full vocabulary logits."""
    if stage not in {"local", "behavior"}:
        raise ValueError("unknown training stage")
    if student_h.shape != teacher_h.shape or student_h.ndim != 5:
        raise ValueError("supply aligned student and teacher tensors")
    pairs, members, positions, layers, _ = student_h.shape
    if not pairs or members != 2 or valid.shape != (pairs, positions) or valid.dtype != torch.bool:
        raise ValueError("expected pairs and an aligned per-pair position mask")
    if not valid.any(dim=1).all().item():
        raise ValueError("each pair needs a shared question position")
    if layer_scale.shape != (layers,) or not torch.all(torch.isfinite(layer_scale) & (layer_scale > 0)).item():
        raise ValueError("invalid frozen train-only layer scales")
    if student_rows.ndim != 3 or student_rows.shape[:2] != (pairs, members):
        raise ValueError("missing full next-token scores for both members")
    vocab = student_rows.shape[-1]
    if choices.dtype != torch.long or choices.shape != (pairs, 2):
        raise ValueError("expected two contextual token IDs per question")
    if not ((choices >= 0) & (choices < vocab)).all().item() or (choices[:, 0] == choices[:, 1]).any().item():
        raise ValueError("ambiguous or out-of-range choice token")
    if (target.shape != (pairs, 2) or target.dtype != torch.long or
            not ((target == 0) | (target == 1)).all().item() or (target.sum(1) != 1).any().item()):
        raise ValueError("both opposing physical targets are required")
    if (anchor_rows.ndim != 2 or not anchor_rows.shape[0] or anchor_rows.shape[1] != vocab or
            anchor_rows.shape != teacher_anchor_rows.shape):
        raise ValueError("student/teacher anchors must cover the same complete vocabulary")

    # Apply the mask before arithmetic. Padded positions may contain NaN.
    mask = valid[:, None, :, None, None]
    scale = layer_scale.detach().float().reshape(1, 1, 1, layers, 1)
    s = student_h.float().masked_fill(~mask, 0) / scale
    t = teacher_h.detach().float().masked_fill(~mask, 0) / scale

    # First average the shared valid positions within each pair, then weight pairs equally.
    def reduce_positions(difference):
        pointwise = F.smooth_l1_loss(difference, torch.zeros_like(difference), reduction="none")
        per_position = pointwise.mean(dim=(-1, -2))
        return (per_position.sum(dim=1) / valid.sum(dim=1)).mean()

    diff = reduce_positions(((s[:, 0] - s[:, 1]) - (t[:, 0] - t[:, 1])) * 0.5)
    center = reduce_positions((s.mean(dim=1) - t.mean(dim=1)))
    teacher_lp = F.log_softmax(teacher_anchor_rows.detach().float(), dim=-1)
    student_lp = F.log_softmax(anchor_rows.float(), dim=-1)
    kl = F.kl_div(student_lp, teacher_lp, reduction="batchmean", log_target=True)
    terms = {"difference": diff, "center": center, "anchor_kl": kl}
    total = diff + 0.10 * center + 0.10 * kl
    if stage == "behavior":
        logits = student_rows.float()
        goal_ids = choices.gather(dim=1, index=target)
        ce = F.cross_entropy(logits.reshape(-1, vocab), goal_ids.flatten())
        chosen = logits.gather(dim=2, index=choices[:, None, :].expand(-1, 2, -1))
        margins = chosen[:, :, 0] - chosen[:, :, 1]
        orientation = 1 - 2 * target[:, 0]
        paired_margin = orientation * (margins[:, 0] - margins[:, 1]) * 0.5
        ranking = F.softplus(0.25 - paired_margin).mean()
        terms.update(answer_ce=ce, paired_margin_loss=ranking)
        total = total + ce + 0.25 * ranking
    if not torch.isfinite(total).item():
        raise ValueError("non-finite objective on a visible position")
    return total, terms
