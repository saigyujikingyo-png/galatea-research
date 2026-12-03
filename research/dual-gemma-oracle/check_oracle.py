"""CPU-only controls for the registered B teacher intervention, scoring and real attention tap."""
from contextlib import nullcontext
import argparse
import json
from pathlib import Path
import sys

import torch
from oracle_train import CHANNELS
sys.path.insert(0,str(CHANNELS))
from campaign_model import build_arm, forward
from oracle_attention import LAYERS,measure_forward
from oracle_score import class_of, double_sided, margins_of, summarize
from oracle_slots import donor_map, oracle_slots
from pilot_hf_check import small_model
from pilot_worker import tensor_sha
from shared_receiver import TextView


def require(condition,message):
    if not condition:
        raise AssertionError(message)


def denied(action):
    try:
        action()
    except (KeyError, ValueError, RuntimeError) as error:
        return str(error)
    raise AssertionError("invalid input was accepted")


def check_slots():
    generator=torch.Generator().manual_seed(1117)
    sender=torch.randn(2,8,16,generator=generator).bfloat16()
    hidden=torch.randn(2,2,16,generator=generator).bfloat16()
    event={"pair":"pair-C0","events":["e0","e1"],"wires":sender,"teacher_h":hidden}
    event["donor_trace"]=[{"kind":"donor","pair":"pair-C0","event":e,"uid":i+42,
                          "hidden_sha256":{str(layer):tensor_sha(hidden[i,j:j+1]) for j,layer in enumerate((24,30))}}
                          for i,e in enumerate(event["events"])]
    metrics={}
    real, meta=oracle_slots(event,event,16,True)
    for i in range(2):
        gain=(sender[i].double().square().mean()/hidden[i].double().square().mean()).sqrt()
        require(torch.equal(real[i],(hidden[i].double()*gain).bfloat16().repeat(4,1)),"wrong layer/member round-trip")
        require(meta[i]["teacher_uid"]==42+i and meta[i]["positive_gain"]>0,"wrong donor UID or scale")
    metrics["positive_rms_members"]=[m["positive_gain"] for m in meta]
    groups={f"{c}_{i}":c for c in "abcdef" for i in range(4)}
    ids=list(groups)
    selection=donor_map(ids,groups,"S","fit",20261129)
    require(selection==donor_map(ids[::-1],groups,"S","fit",20261129) and
            set(selection.values())==set(ids) and all(t!=s and groups[t]==groups[s] for t,s in selection.items()),
            "selection uses incoming order or is not within-class")
    metrics["same_class_derangement_pairs"]=len(selection)
    metrics["wrong_donor_event"]=denied(lambda: oracle_slots(event,event|{"donor_trace":event["donor_trace"][::-1]},16,True))
    invalid={}
    for name,source in (("missing",None),("nan",float("nan")),("inf",float("inf")),("zero",0.)):
        if source is None:
            val=event.copy()
            del val["teacher_h"]
        else:
            changed=hidden.clone()
            changed[0,0].fill_(source)
            val=event|{"teacher_h":changed}
        invalid[name]=denied(lambda:oracle_slots(event,val,16,True))
    for name,value in (("zero_sender",torch.zeros_like(sender)),("nan_sender",torch.full_like(sender,float("nan")))):
        invalid[name]=denied(lambda:oracle_slots(event|{"wires":value},event,16,True))
    invalid["singleton_shuffled_class"]=denied(lambda:donor_map(["x"],{"x":"k"},"S","fit",1))
    metrics["rejections"]=invalid
    return metrics


def check_outcomes():
    groups={"R":([0,1],[[2.,1.],[1.,2.]]),"W":([1,0],[[2.,1.],[1.,2.]]),
            "tie":([0,1],[[1.,1.],[2.,1.]]),"split":([0,1],[[1.,2.],[1.,2.]])}
    for expected,(t,z) in groups.items():
        require(expected==class_of({"candidate_logits":z,"targets":t,"target_margins":margins_of(z,t)}),"bad paired sign")
    def verdict(classes,ce):
        return summarize(classes,[ce]*len(classes))["verdict"]
    visits=["R"]*64+["W"]+["split"]*835
    require(verdict(visits,.54)=="POSITIVE" and verdict(visits,.55)=="PARTIAL","positive boundaries")
    require(verdict(["R"]*450+["W"]*450,.66)=="NEGATIVE" and verdict(["tie"]*900,.65)=="PARTIAL","negative boundaries")
    require(verdict(visits[:-1],.10)=="INCOMPLETE" and double_sided(5,0)==.0625,"missing opportunity or sign tail")
    require(verdict(["split"]*900,.90)=="PARTIAL" and double_sided(0,0) is None,"undefined sign test must not pass a negative gate")
    denied(lambda:class_of({"candidate_logits":[[1+2**-30,1],[1,1+2**-30]],
                            "targets":[0,1],"target_margins":[2**-30,2**-30]}))
    wide=[[1.0,2**-25],[4.,2**-30]]
    require(margins_of(wide,[0,1])==[1.,-4.],"use original FP32 subtraction")
    return {"sign_classes":list(groups),"wide_exponents_fp32":True,"signed_baseline_exact_p":double_sided(63,42),
            "incomplete_denominator_refused":True,"nonrepresentable_candidate_rejected":True,"zero_decisive_pairs_partial":True}


def check_attention():
    torch.manual_seed(4919)
    model=small_model().to(dtype=torch.bfloat16).eval().requires_grad_(False)
    view=TextView(model)
    adapter=build_arm("B",view,torch.device("cpu"))
    with torch.no_grad():
        for i,site in enumerate(adapter.sites.values()):
            site.gate.fill_((i-2)/8)
    wire=torch.randn(1,8,16).bfloat16()
    ids=torch.tensor([[2,5,6,7,8,13]])
    caps=(.6,.5,.9,.25,.75)
    stored=[]
    def once(with_tap):
        with measure_forward(adapter,stored.append) if with_tap else nullcontext():
            scores,h,physical=forward("B",adapter,view,ids,2,wire,"matched",caps=caps)
            weights=tuple(adapter.parameters())
            g=torch.autograd.grad(scores.float().square().mean()+h.float().square().mean(),weights)
        return {"scores":tensor_sha(scores),"hidden":tensor_sha(h),
                "gradients":[tensor_sha(value) for value in g],"physical":physical}
    ref,measured=once(False),once(True)
    require(ref==measured and tuple(v["layer"] for v in stored)==LAYERS,"real attention observation changed a forward or VJP")
    require(all(v["last_query_position"]==len(ids[0])-1 and v["heads"]==len(v["p_external_by_head"]) for v in stored),
            "tap missed actual last attention position")
    require(all(all(x==v["effective_gate"]*y for x,y in zip(v["effective_gate_times_p_by_head"],v["p_external_by_head"],strict=True))
                for v in stored),"wrong actual effective coefficient")
    return {"same_forward_vjp":True,"vocab_sha256":measured["scores"],"gradients":len(ref["gradients"]),
            "nonzero_effective_gate_sites":sum(v["effective_gate"]!=0 for v in stored),"sites":stored}


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out",type=Path,required=True)
    args=parser.parse_args()
    torch.set_num_threads(2)
    result={"scope":"tiny_cpu_only","slots":check_slots(),"scoring":check_outcomes(),"unchanged_observed_forward":check_attention()}
    with args.out.open("x",encoding="utf8") as f:
        json.dump(result,f,allow_nan=False,sort_keys=True)
    print("SYNTHETIC_CHECKS_PASSED")


if __name__=="__main__":
    main()
