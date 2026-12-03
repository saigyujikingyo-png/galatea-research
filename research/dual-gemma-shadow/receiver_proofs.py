"""Check the ordinary update's original proof VJPs from returned files. No model call."""
import argparse
from pathlib import Path

import torch

from shadow_contract import check, put, read, sha
from shadow_measure import fingerprint


def collect(path,expected,step,raw_step):
    check(sha(path)==expected,"wrong or unreturned original wire-proof SHA")
    check(raw_step["step"]==step,"wrong original step")
    doc=torch.load(path,map_location="cpu",weights_only=True)
    pairs=raw_step["pairs"]
    anchors=raw_step["anchors"]
    behavior=raw_step["stage"]=="behavior"
    check(set(doc)=={"pairs","anchors"} and len(pairs)==len(doc["pairs"])==6
          and len(anchors)==len(doc["anchors"])==4,"incomplete physical proof")
    out={}
    width=None
    for item,witness in zip(pairs,doc["pairs"],strict=True):
        names={"pair","logits","last_hidden","local_wire_gradient"}
        if behavior:
            names.add("vocabulary_wire_gradient")
        check(set(witness)==names and item["pair"]==witness["pair"] and witness["logits"].ndim==2
              and witness["logits"].shape[0]==2 and fingerprint(witness["logits"])==item["logits_sha256"],
              "wrong proof pair or observed full word rows")
        h=witness["last_hidden"]
        check(h.ndim==3 and h.shape[:2]==(2,2),"wrong last two actual hidden layers")
        width=h.shape[2] if width is None else width
        check(h.shape[2]==width,"proof width changed")
        for name in ("local_wire_gradient","vocabulary_wire_gradient") if behavior else ("local_wire_gradient",):
            grad=witness[name]
            check(grad.dtype==torch.bfloat16 and tuple(grad.shape)==(2,8,width) and torch.isfinite(grad).all().item(),
                  "missing, nonfinite or wrongly shaped source VJP")
            out[name+"/"+item["pair"]]=grad
    for item,witness in zip(anchors,doc["anchors"],strict=True):
        check(set(witness)=={"anchor","logits","kl_wire_gradient"} and item["anchor"]==witness["anchor"]
              and witness["logits"].ndim==1 and fingerprint(witness["logits"])==item["logits_sha256"],
              "wrong unrelated-anchor proof row")
        grad=witness["kl_wire_gradient"]
        check(grad.dtype==torch.bfloat16 and tuple(grad.shape)==(1,8,width) and torch.isfinite(grad).all().item(),
              "invalid anchor-to-history gradient")
        out["kl_wire_gradient/"+item["anchor"]]=grad
    return out


def comparison(a,b):
    from shadow_compare import tensor_difference
    check(set(a)==set(b),"wire-gradient identities differ")
    tensors={k:tensor_difference(x,b[k]) for k,x in a.items()}
    counts={}
    for k,v in tensors.items():
        name=k.split("/",1)[0]
        rec=counts.setdefault(name,{"observed":0,"bitwise":0})
        rec["observed"]+=1
        rec["bitwise"]+=int(v["bitwise"])
    return {"types":counts,"total":len(tensors),"all_bitwise":all(x["bitwise"] for x in tensors.values()),"tensors":tensors}


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--original",metavar=("STEP_JSON","STEP_SHA","PROOF_PT","PROOF_SHA"),nargs=4,required=True)
    p.add_argument("--compared",metavar=("STEP_JSON","STEP_SHA","PROOF_PT","PROOF_SHA"),nargs=4,required=True)
    p.add_argument("--out",type=Path,required=True)
    args=p.parse_args()
    material=[]
    attribution=[]
    for s,h,pt,dig in (args.original,args.compared):
        check(sha(s)==h,"wrong physical step return SHA")
        step=read(s)
        material.append(collect(Path(pt),dig,step["step"],step))
        attribution.append({"step":step["step"],"stage":step["stage"],
            "pairs":[[r["pair"],r["events"],r["targets"]] for r in step["pairs"]],
            "anchors":[[r["anchor"],r["source_pair"],r["event"]] for r in step["anchors"]]})
    check(attribution[0]==attribution[1],"mixed actual source members or conditions")
    put(args.out,{"scope":"returned_wire_vjps_only","step":attribution[0]["step"],"stage":attribution[0]["stage"],
                  "original":{"step_sha256":args.original[1],"proof_sha256":args.original[3]},
                  "compared":{"step_sha256":args.compared[1],"proof_sha256":args.compared[3]},**comparison(*material)})
    print(sha(args.out))


if __name__=="__main__":
    main()
