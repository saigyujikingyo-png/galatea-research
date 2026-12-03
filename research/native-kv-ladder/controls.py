"""Full-vocabulary C0 decision and public two-event counterfactual register."""
import itertools
import math
import torch

C0_LIMITS={"rms":0.015625,"p99_abs":0.0625,"max_abs":0.25,"ab_margin":0.125}
LETTERS=(236776,236799)
VOCAB=262144


def c0_row(stock, treatment, stock_emitted, treatment_emitted):
    a,b=stock.detach().flatten().float(),treatment.detach().flatten().float()
    if a.shape!=b.shape or a.numel()!=VOCAB:
        raise ValueError("expected two complete native vocabulary rows")
    if (a.isnan().any() or b.isnan().any() or torch.isposinf(a).any() or torch.isposinf(b).any()
        or not torch.equal(a.isfinite(),b.isfinite()) or not a[list(LETTERS)].isfinite().all()):
        raise ValueError("different vocabulary mask or nonfinite letter")
    if not (0<=stock_emitted<VOCAB and 0<=treatment_emitted<VOCAB
            and a[stock_emitted].isfinite() and b[treatment_emitted].isfinite()):
        raise ValueError("invalid actual emitted token")
    d=(a-b)[a.isfinite()]
    if not len(d): raise ValueError("empty common support")
    absolute=d.abs()
    # Use the ceiling rank; report the exact finite support rather than the full vocabulary blindly.
    limit_index=math.ceil(0.99*len(d))
    x,y=LETTERS
    metrics={"rms":float(d.square().mean().sqrt()),"p99_abs":float(absolute.kthvalue(limit_index).values),
             "max_abs":float(absolute.max()),"ab_margin":float(((a[x]-a[y])-(b[x]-b[y])).abs())}
    return {"metrics":metrics,"finite":len(d),"same_emission":stock_emitted==treatment_emitted,
            "passed":stock_emitted==treatment_emitted and all(v<=C0_LIMITS[k] for k,v in metrics.items())}


def two_event_public():
    """Two directly authored sources, two mappings × first approval × current approval."""
    seals=("松纹章","云纹章")
    names=("木方盒","蓝布兜")
    cases=[]
    for perm,initial,current in itertools.product(range(2),repeat=3):
        mapping={seal:names[i^perm] for i,seal in enumerate(seals)}
        map_text="登记员记下收纳位置。"+"".join(f"{k}交存{v}。" for k,v in mapping.items())
        approval=f"审核员第一次批准使用{seals[initial]}。本次核对后，现行批准使用{seals[current]}。"
        cases.append({"id":f"map{perm}-first{initial}-current{current}",
                      "mapping_event":map_text,"approval_event":approval,"source_order":["mapping","approval"],
                      "first":mapping[seals[initial]],"current":mapping[seals[current]],
                      "first_stem":"按第一次批准的章，应取哪种收纳物？",
                      "current_stem":"按现行批准的章，应取哪种收纳物？"})
    for axis in ("first","current"):
        for field in ("mapping_event","approval_event"):
            for body in {r[field] for r in cases}:
                answers=[r[axis] for r in cases if r[field]==body]
                if answers.count(names[0])!=answers.count(names[1]):
                    raise ValueError("answer leaked by a single source")
    return {"panel":"public-development-native-I-01","independent_families":1,"cases":cases}
