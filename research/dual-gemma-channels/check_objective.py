"""Exercise the training objective on counterfactual pairs, including reversed target order."""
import json
from pathlib import Path
import sys

import torch
from paired_objective import paired_objective


def run():
    torch.manual_seed(2911)
    torch.set_num_threads(2)
    mask = torch.tensor([[True, True, False], [True, False, False]])
    s0 = torch.randn(2, 2, 3, 2, 4)
    t = torch.randn_like(s0).requires_grad_()
    s = s0.masked_fill(~mask[:, None, :, None, None], torch.nan).requires_grad_()
    with torch.no_grad():
        t.masked_fill_(~mask[:, None, :, None, None], torch.nan)
    scales = torch.tensor([0.9, 1.3], requires_grad=True)
    rows = torch.randn(2, 2, 7, requires_grad=True)
    ids = torch.tensor([[1, 2], [3, 5]])
    targets = torch.tensor([[0, 1], [1, 0]])
    anchors = torch.randn(3, 7, requires_grad=True)
    teacher_a = torch.randn_like(anchors).requires_grad_()

    def obj(h=s, teacher=t, r=rows, target=targets, choice=ids, keep=mask, stage="behavior"):
        return paired_objective(h, teacher, keep, scales, r, choice, target, anchors,
                                teacher_a, stage=stage)

    base, terms = obj()
    swapped_both = obj(h=s.flip(1), teacher=t.flip(1), r=rows.flip(1), target=targets.flip(1))[0]
    swapped_option_names = obj(target=1-targets, choice=ids.flip(-1))[0]
    same_hidden = obj(h=t.detach(), stage="local")[1]
    base.backward()
    invalid = 0
    for bad in [{"choice": ids[:, :1].expand(-1, 2)}, {"target": torch.zeros_like(targets)},
                {"keep": torch.zeros_like(mask)}]:
        try:
            obj(**bad)
        except ValueError:
            invalid += 1
    ideal = torch.full_like(rows, -3)
    ideal.scatter_(2, ids.gather(1, targets)[:, :, None], 3.0)
    correct = obj(r=ideal)[1]
    wrong = obj(r=ideal.flip(1))[1]
    # Only the shorter pair contributes local direction error. Both pairs retain equal weight.
    short = torch.zeros_like(s0)
    short[1, 0, 0] = 2 * scales.detach()[:, None]
    short[1, 1, 0] = -2 * scales.detach()[:, None]
    equal_pair_difference = obj(h=short, teacher=torch.zeros_like(short), stage="local")[1]["difference"]
    checks = {
        "length_two_and_one_keep_equal_pair_weights": abs(equal_pair_difference.item() - 0.75) < 1e-6,
        "symmetric_physical_order": bool(torch.allclose(base, swapped_both)),
        "symmetric_choice_names": bool(torch.allclose(base, swapped_option_names)),
        "identical_hidden_zero_difference_and_center": all(same_hidden[k].item() == 0 for k in ("difference", "center")),
        "teacher_and_train_scales_frozen": all(x.grad is None for x in (t, teacher_a, scales)),
        "finite_student_gradients": all(torch.isfinite(x.grad).all().item() and x.grad.abs().sum().item() > 0
                                        for x in (s, rows, anchors)),
        "masked_gradient_zero": s.grad.masked_select(~mask[:, None, :, None, None]).count_nonzero().item() == 0,
        "matching_beats_exchange": all(correct[k] < wrong[k] for k in ("answer_ce", "paired_margin_loss")),
        "missing_position_and_tied_choice_and_wrong_targets_rejected": invalid == 3,
    }
    result = {"checks": {name: bool(ok) for name, ok in checks.items()},
              "behavior_objective": base.item(), "components": {k: v.item() for k, v in terms.items()},
              "matched_margin_loss": correct["paired_margin_loss"].item(),
              "exchanged_margin_loss": wrong["paired_margin_loss"].item(),
              "scope": "CPU synthetic two pairs, different physical orientation, seven-token vocabulary"}
    assert all(result["checks"].values()), result
    return result


if __name__ == "__main__":
    result = run()
    with Path(sys.argv[1]).open("x", encoding="utf-8") as stream:
        json.dump(result, stream, indent=2, allow_nan=False)
    print(json.dumps(result))
