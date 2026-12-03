"""Write unscored full rows and the actual receiver reads for the frozen development panel."""
from time import monotonic_ns

import torch

from campaign_model import forward
from campaign_slots import Grant, SlotHandle, SlotExchange
from pilot_inputs import file_sha, require
from pilot_worker import tensor_sha
from shared_receiver import TextView

CONDITIONS = ("off", "matched", "swapped", "zero", "unrelated")


def controls(cache, groups):
    """Pick the next other pair in the same family without reference to any answers."""
    by_family = {}
    for pid in cache.pair_ids:
        by_family.setdefault(groups[pid],[]).append(pid)
    result = {}
    for keys in by_family.values():
        if len(keys) == 1:
            # Only the deliberately shortened CPU panel can need this fallback.
            require(len(cache.pair_ids)<=12,"no other member of this family")
            i = cache.pair_ids.index(keys[0])
            result[keys[0]] = cache.pair_ids[(i+1)%len(cache.pair_ids)]
        else:
            result.update(zip(keys,keys[1:]+keys[:1],strict=True))
    return result


def event_input(case, other, condition, member):
    if condition=="off":
        return None, None
    if condition=="zero":
        return torch.zeros_like(case["wires"][member:member+1]), "neutral"
    row = other if condition=="unrelated" else case
    m = 1-member if condition=="swapped" else member
    return row["wires"][m:m+1], row["events"][m]


def run_read(args, adapter, view, device, exchange, grant, q, uid, event, wire, condition):
    ids = q["ids"].to(device)
    if event is None:
        row,_,physical = forward(args.arm,adapter,view,ids,q["boundary"],None,"off",observe=True)
        return row.cpu(),physical,None
    wire = wire.to(device)
    h = SlotHandle(grant.session,event,exchange.sequence+1,"public_synthetic",grant.encoder,grant.sender,
                   monotonic_ns(),2**63-1,False,tensor_sha(wire))
    require(exchange.publish(h,wire)=="PUBLISHED","unable to stage research event")
    def execute(borrowed, policy):
        selected = "off" if borrowed is None else condition
        row,_,physical = forward(args.arm,adapter,view,ids,q["boundary"],borrowed,selected,caps=policy.caps,observe=True)
        return row.cpu(),physical
    row,physical,receipt = exchange.read_at_boundary(lambda: grant, monotonic_ns, uid, execute)
    require(receipt["commit"] and receipt.get("event")==event and receipt["version"]==h.version,
            "research arm did not consume the registered event")
    return row,physical,receipt


def evaluate(args, plan, network, device, cache, groups):
    from bridge_fit import load_adapter
    view = TextView(network)
    adapter = load_adapter(args.arm,view,device,args.checkpoint,args.checkpoint_sha256,args.plan_sha256)
    binding = {"run":args.run,"arm":args.arm,"plan_sha256":args.plan_sha256,"cache_sha256":cache.manifest_sha256,
               "checkpoint_sha256":args.checkpoint_sha256,"scope":plan["scope"],"split":args.split}
    require(cache.preregistered_donors is not None and set(cache.preregistered_donors)==set(cache.pair_ids),
            "bind the raw donor panel before evaluation")
    wrong = controls(cache, groups)
    exchange = SlotExchange(view.config.hidden_size)
    grant = Grant(args.run,frozenset({"public_synthetic"}),plan["revision"],plan["sender_sha256"])
    files = {}
    def save(name, item):
        path = args.out/(name+".pt")
        with path.open("xb") as f:
            torch.save(binding | item,f)
        files[name] = {"file":path.name,"sha256":file_sha(path)}
    with torch.no_grad():
        for pid in cache.pair_ids:
            case, other = cache.pair(pid), cache.pair(wrong[pid])
            observed = {}
            for condition in CONDITIONS:
                rows, traces = [], []
                for k in (0,1):
                    uid = f"{args.run}/{args.arm}/{pid}/{condition}/{k}"
                    wire,event = event_input(case,other,condition,k)
                    row,physical,use = run_read(args,adapter,view,device,exchange,grant,case,uid,event,wire,condition)
                    rows.append(row)
                    traces.append({"uid":uid,"physical":physical,"use":use})
                observed[condition] = {"logits":torch.stack(rows),"traces":traces}
            save(pid,{"pair":pid,"unrelated_pair":wrong[pid],"kind":case["kind"],"family":case["family"],
                      "events":case["events"],"targets":case["targets"],"conditions":observed,
                      "question_ids_sha256":tensor_sha(case["ids"])})
        for i,aid in enumerate(cache.anchor_ids):
            anchor = cache.anchor(aid)
            other = cache.pair(cache.pair_ids[i%len(cache.pair_ids)])
            wire, eid = other["wires"][0:1],other["events"][0]
            uid = f"{args.run}/{args.arm}/anchor/{aid}"
            bare,_,_ = run_read(args,adapter,view,device,exchange,grant,anchor,uid+"/off",None,None,"off")
            row,trace,use = run_read(args,adapter,view,device,exchange,grant,anchor,uid,eid,wire,"unrelated")
            save(aid,{"anchor":aid,"donor_pair":other["pair"],"event":eid,"off":bare,"open":row,"physical":trace,"use":use})
    return binding | {"files":files,"work_units":len(cache.pair_ids),
                      "anchor_count":len(cache.anchor_ids),"actual_forwards":10*len(cache.pair_ids)+2*len(cache.anchor_ids)}
