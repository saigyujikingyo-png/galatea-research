"""Update the event sender through a fixed A or B suffix and the registered Stage 1 losses."""
import math

import torch
from torch.nn import functional as F

from bridge_fit import pair_rows, sample
from campaign_model import forward
from paired_objective import paired_objective
from pilot_inputs import CHOICES, require
from pilot_worker import tensor_sha


def adam_for_sender(sender, lr):
    require(math.isfinite(lr) and lr > 0, "invalid sender learning rate")
    groups = sender.parameter_groups()
    return torch.optim.AdamW(groups,lr=lr,weight_decay=0.) if groups else None


def _encode(sender, inputs, view, event, kind, key, ids, *, pair):
    right = inputs.right(event)
    require(right.event == event and right.pair == pair, "right input belongs to a different registered member")
    kwargs = {}
    if sender.options.question_selector:
        prompt = inputs.prompt(kind,key)
        require(prompt.key == key and prompt.kind == kind, "wrong actual bare request")
        kwargs = {"prompt":prompt,"ids":ids,"embedding":view.get_input_embeddings()}
    wire, penalty = sender.encode(right, **kwargs)
    return wire, penalty, {"event":event,"source_uid":right.uid,"source_sha256":right.source_sha256,
                           "bare_uid":kwargs["prompt"].uid if kwargs else None}


def _norm(parts):
    return math.sqrt(sum(x.detach().double().square().sum().item() for x in parts))


def update(sender, optimizer, arm, adapter, view, device, cache, inputs, batch, scale, stage, *, gradients=False):
    require(not view.network.training and not adapter.training and not any(p.requires_grad for p in view.network.parameters()) and
            not any(p.requires_grad for p in adapter.parameters()), "sender trial requires a fixed entire suffix")
    groups = sender.parameter_groups()
    expected = [p for g in groups for p in g["params"]]
    actual = [p for g in optimizer.param_groups for p in g["params"]] if optimizer is not None else []
    require([id(p) for p in expected] == [id(p) for p in actual], "optimizer and sender groups differ")
    pair_ids, anchor_ids = batch["pairs"], batch["anchors"]
    require(len(set(pair_ids)) == len(pair_ids) == 6 and len(set(anchor_ids)) == len(anchor_ids) == 4,
            "six registered pairs and four distinct anchors required")
    pairs = [sample(cache,key,view.config.hidden_size) for key in pair_ids]
    require(len({d["kind"] for d in pairs}) == 6, "incomplete registered pair classes")
    anchors = [cache.anchor(key) for key in anchor_ids]
    require([a["anchor"] for a in anchors] == list(anchor_ids), "wrong anchor order")
    before = {p:p.detach().clone() for p in expected}
    components = {}
    if optimizer is not None:
        optimizer.zero_grad(set_to_none=True)
    if gradients and expected:
        components = {name:[torch.zeros_like(p) for p in expected] for name in
                      (["local", "anchor"] + (["vocabulary"] if stage == "behavior" else []))}

    def record_component(name, objective):
        if name in components:
            g = torch.autograd.grad(objective, expected, retain_graph=True, allow_unused=True)
            for dest, value in zip(components[name],g,strict=True):
                if value is not None:
                    dest.add_(value.detach())

    equal = anchors[0]["logits"].detach().to(device)
    report = {"stage":stage, "pairs":[], "anchors":[], "groups":{}, "optimizer_step":False}
    for d in pairs:
        ids = d["ids"].to(device)
        produced = [_encode(sender,inputs,view,e,"question",d["pair"],ids,pair=d["pair"]) for e in d["events"]]
        wires = torch.stack([v[0] for v in produced]).to(device)
        scores, hidden, physical = pair_rows(arm,adapter,view,d,wires,"matched",device)
        target = torch.tensor([d["targets"]],device=device)
        obj,terms = paired_objective(hidden[None,:,None], d["teacher_h"].to(device)[None,:,None],
                    torch.ones(1,1,dtype=torch.bool,device=device),scale,scores[None],
                    torch.tensor([CHOICES],device=device),target,equal,equal,stage=stage)
        record_component("local",(terms["difference"] + .10*terms["center"])/6)
        if stage == "behavior":
            record_component("vocabulary",(terms["answer_ce"] + .25*terms["paired_margin_loss"])/6)
        extra = None
        if sender.options.diversity_weight:
            extra = torch.stack([v[1] for v in produced]).mean()
            obj = obj + sender.options.diversity_weight * extra.to(device)
        if optimizer is not None:
            (obj/6).backward()
        report["pairs"].append({"pair":d["pair"],"sources":[v[2] for v in produced],"physical":physical,
             "logits_sha256":tensor_sha(scores),"terms":{k:float(v.detach()) for k,v in terms.items()},
             "diversity":float(extra.detach()) if extra is not None else None})

    for i,a in enumerate(anchors):
        origin = pairs[(i+1) % len(pairs)]
        event = origin["events"][i%2]
        ids = a["ids"].to(device)
        wire,_,source = _encode(sender,inputs,view,event,"anchor",a["anchor"],ids,pair=origin["pair"])
        z,_,physical = forward(arm,adapter,view,ids,a["boundary"],wire.unsqueeze(0).to(device),"unrelated")
        teacher = a["logits"].detach().to(device)
        require(teacher.shape == (1,z.numel()) and physical["wire_sha256"] == tensor_sha(wire),
                "anchor suffix read a different sender or vocabulary")
        kl = F.kl_div(F.log_softmax(z[None].float(),-1), F.log_softmax(teacher.float(),-1),
                      reduction="batchmean",log_target=True)
        require(torch.isfinite(kl).item(),"nonfinite anchor KL")
        record_component("anchor",(.10/4)*kl)
        if optimizer is not None:
            ((.10/4)*kl).backward()
        report["anchors"].append({"anchor":a["anchor"],"source":source,"physical":physical,
                                  "logits_sha256":tensor_sha(z),"kl":float(kl.detach())})
    if optimizer is None:
        return report

    require(all(p.grad is not None for p in expected), "a trainable sender parameter was disconnected")
    offset = 0
    for group in groups:
        params = group["params"]
        end = offset + len(params)
        stats = {"parameters":sum(p.numel() for p in params),"gradient_l2_before_clip":_norm(p.grad for p in params),
                 "gradient_nonzero":sum(torch.count_nonzero(p.grad).item() for p in params)}
        if components:
            stats["component_l2"] = {k:_norm(g[offset:end]) for k,g in components.items()}
            if "vocabulary" in components:
                dot = sum((a.double()*b.double()).sum().item() for a,b in
                          zip(components["local"][offset:end],components["vocabulary"][offset:end],strict=True))
                denom = stats["component_l2"]["local"]*stats["component_l2"]["vocabulary"]
                stats["local_vocabulary_cosine"] = dot/denom if denom else None
        report["groups"][group["name"]] = stats
        offset = end
    report["gradient_l2_before_clip"] = float(torch.nn.utils.clip_grad_norm_(expected,1.,error_if_nonfinite=True))
    optimizer.step()
    report["optimizer_step"] = True
    for group in groups:
        params = group["params"]
        report["groups"][group["name"]].update(
            update_l2=_norm(p-before[p] for p in params),
            changed_parameters=sum(torch.count_nonzero(p!=before[p]).item() for p in params),
            adam_steps=[int(optimizer.state[p]["step"]) for p in params])
    return report
