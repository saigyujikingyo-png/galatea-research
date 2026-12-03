"""One ordinary sender update. Receiver and backbone stay fixed at their observed O checkpoint."""
from pathlib import Path

import torch
from torch.nn import functional as F

from bridge_fit import pair_rows
from campaign_model import forward
from pilot_inputs import CHOICES, require
from pilot_worker import tensor_sha
from sender_distill import component_loss, pair_components, scale_record
from oracle_slots import oracle_slots


def compute_scales(cache, keys, width, physical):
    squares, entries = [0.,0.], 0
    for key in keys:
        row = cache.pair(key)
        teacher, _ = oracle_slots(row, row, width, physical)
        parts = pair_components(teacher)
        for n, part in enumerate(parts):
            squares[n] += part.double().square().sum().item()
        entries += parts[0].numel()
    require(entries == len(keys)*2*width, "incomplete fit-only teacher scale")
    return {k:scale_record(total, entries) for k,total in zip(("half_difference","common"), squares, strict=True)}


def encode_pair(sender, rights, case):
    events = [rights.right(e) for e in case["events"]]
    require(len(events)==2 and events[0].uid != events[1].uid and
            all(event.pair == case["pair"] for event in events), "misassigned event-only member")
    return torch.stack([sender.encode(event)[0] for event in events])


class EncodedCache:
    """Read event states only on the sender side. The frozen left receives a bare question and a BF16 wire."""
    def __init__(self, cache, rights, sender, binding):
        self.cache, self.rights, self.sender = cache, rights, sender
        self.manifest_sha256 = binding
        self.pair_ids, self.anchor_ids = cache.pair_ids, cache.anchor_ids
        self.preregistered_donors = cache.preregistered_donors

    @torch.no_grad()
    def pair(self, key):
        case = self.cache.pair(key)
        return case | {"wires":encode_pair(self.sender, self.rights, case)}

    def anchor(self, key):
        return self.cache.anchor(key)


def task_terms(full, targets):
    # Identical answer CE and paired-margin terms to paired_objective(behavior), starting at update 1.
    goals = torch.tensor([CHOICES[t] for t in targets], device=full.device)
    logits = full.float()
    ce = F.cross_entropy(logits, goals)
    candidates = logits[:, list(CHOICES)]
    margins = candidates[:,0] - candidates[:,1]
    orientation = 1 - 2 * targets[0]
    ranking = F.softplus(.25 - orientation * (margins[0] - margins[1]) * .5)
    return ce, ranking


def gradient_sha(grad):
    return {"sha256":tensor_sha(grad), "norm":grad.detach().double().norm().item(),
            "nonzero":int(grad.detach().count_nonzero())}


def update(ctx, sender, optimizer, condition, batch, scales, prove):
    fit, rights, adapter, view, device = ctx.cache, ctx.rights, ctx.adapter, ctx.view, ctx.device
    rows = [fit.pair(key) for key in batch["pairs"]]
    require(len(rows)==len({x["kind"] for x in rows})==6 and len(set(batch["anchors"]))==4, "invalid original macro")
    optimizer.zero_grad(set_to_none=True)
    packet = {"pairs":[],"anchors":[],"condition":condition,"task_wire_nonzero":0}
    proof = {"pairs":[],"anchors":[]} if prove else None
    weights = dict(sender.named_parameters())
    for i, r in enumerate(rows):
        pred = encode_pair(sender, rights, r)
        wire = pred.to(device)
        full, _, evidence = pair_rows("B", adapter, view, r, wire, "matched", device)
        ce, ranking = task_terms(full, r["targets"])
        task = (ce+.25*ranking)/len(rows)
        (grad,) = torch.autograd.grad(task, wire)
        require(torch.isfinite(task).item() and torch.isfinite(grad).all().item(), "nonfinite task/slot gradient")
        packet["task_wire_nonzero"] += int(grad.count_nonzero())
        dense = condition == "task_dense"
        pred.backward(grad.detach().to(pred.device), retain_graph=dense)
        rec = {"pair":r["pair"],"events":list(r["events"]),"targets":list(r["targets"]),
               "input_uids":[rights.right(e).uid for e in r["events"]],"ce":ce.item(),"margin_loss":ranking.item(),
               "candidate_logits":full[:,list(CHOICES)].detach().float().cpu().tolist(),"reads":evidence}
        if prove:
            proof["pairs"].append({"pair":r["pair"],"wire":pred.detach().cpu(),"task_wire_grad":grad.detach().cpu(),
                                  "full_logits_sha256":tensor_sha(full)})
            if i==0:
                proof["task_only_first_pair_parameter_grads"] = {
                    n:p.grad.detach().cpu().clone() for n,p in weights.items() if p.requires_grad}
        if dense:
            target, _ = oracle_slots(r, r, view.config.hidden_size, not ctx.fixture)
            half, common = component_loss(pred, target.detach(), scales)
            require(torch.isfinite(half+common).item(), "nonfinite supervised wire loss")
            ((half+common)/len(rows)).backward()
            rec.update(half_difference=half.item(), common=common.item())
        packet["pairs"].append(rec)
        del pred,wire,full,grad,task
    for i, key in enumerate(batch["anchors"]):
        anchor = fit.anchor(key)
        other = rows[(i+1)%len(rows)]
        event = other["events"][i%2]
        pred = sender.encode(rights.right(event))[0].unsqueeze(0)
        wire = pred.to(device)
        scores, _, trace = forward("B", adapter, view, anchor["ids"].to(device), anchor["boundary"], wire, "unrelated")
        require(not trace["stock"] and trace["wire_sha256"] == tensor_sha(wire), "auxiliary anchor did not consume real learned wire")
        teacher = anchor["logits"].detach().to(device)
        require(teacher.shape == (1,scores.numel()), "incomplete anchor teacher")
        kl = F.kl_div(F.log_softmax(scores[None].float(),-1), F.log_softmax(teacher.float(),-1), reduction="batchmean", log_target=True)
        (grad,) = torch.autograd.grad(.1*kl/len(batch["anchors"]),wire)
        require(torch.isfinite(kl).item() and torch.isfinite(grad).all().item(), "nonfinite anchor result")
        pred.backward(grad.detach().to(pred.device))
        packet["anchors"].append({"anchor":key,"event":event,"pair":other["pair"],"input_uid":rights.right(event).uid,
                                  "kl":kl.item(),"read":trace,"full_logits_sha256":tensor_sha(scores)})
        if prove:
            proof["anchors"].append({"anchor":key,"event":event,"wire":pred.detach().cpu(),"kl_wire_grad":grad.detach().cpu()})
    require(all(p.grad is not None and torch.isfinite(p.grad).all().item() for p in weights.values() if p.requires_grad),
            "sender gradient absent or nonfinite")
    if prove:
        proof["all_sender_grad_before_clip"] = {n:p.grad.detach().cpu().clone() for n,p in weights.items() if p.requires_grad}
        packet["task_gradient_witness"] = {n:gradient_sha(v) for n,v in proof["task_only_first_pair_parameter_grads"].items()}
    packet["grad_norm_before_clip"] = float(torch.nn.utils.clip_grad_norm_(list(weights.values()), 1., error_if_nonfinite=True))
    optimizer.step()
    require(all(p.grad is None and p._version == v for p,v in ctx.frozen), "frozen O receiver or backbone mutated")
    return packet, proof


def calibration_panel(ctx, sender, cal_rights, binding, ids):
    from bridge_fit import calibration
    data = EncodedCache(ctx.cal, cal_rights, sender, binding)
    return calibration("B",ctx.adapter,ctx.view,data,ids,ctx.device)


@torch.no_grad()
def witness(ctx, sender, batch):
    from bridge_fit import smoke_panel
    data = EncodedCache(ctx.cache,ctx.rights,sender,"witness")
    raw = smoke_panel("B",ctx.adapter,ctx.view,data,batch,ctx.device)
    def hashes(value):
        if isinstance(value,torch.Tensor):
            return {"shape":list(value.shape),"dtype":str(value.dtype),"sha256":tensor_sha(value)}
        if isinstance(value,dict):
            return {k:hashes(v) for k,v in value.items()}
        if isinstance(value,(tuple,list)):
            return [hashes(v) for v in value]
        return value
    return hashes(raw)
