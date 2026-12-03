"""Test whether a frozen last-state key follows a shared object or a shared wording.

Uses the existing 80 synthetic target states. No neural training, new model
calls, media, text re-embedding, or prompts to the target. Same surface anchor
on each positive. Template labels in the centering arm are an oracle diagnostic.
"""
import argparse
import json
from pathlib import Path

import numpy as np

from samples import episodes


def compare(bank):
    rows = episodes()
    with np.load(bank, allow_pickle=False) as data:
        x = data["hidden"].astype(np.float64)
        family = data["family"].tolist()
        split = data["split"].tolist()
        if (x.shape != (len(rows),4096) or not np.isfinite(x).all() or family != [r["family"] for r in rows]
                or split != [r["split"] for r in rows]
                or not np.array_equal(data["target"],np.asarray([r["target"] for r in rows],dtype=np.float32))):
            raise ValueError("source mismatch")
    names = list(dict.fromkeys(family))
    held = [i for i in range(len(names)) if split[i*8]=="test"]
    train = [i for i in range(len(names)) if split[i*8]=="train"]
    if len(held)!=4 or len(train)!=6:
        raise ValueError("split")
    # Choose the next *different* wording featuring the very same object or detail.
    pairs = {}
    for group in ((0,2,3,5,6),(1,4,7)):
        for i,template in enumerate(group):
            pairs[template]=group[(i+1)%len(group)]
    features=x.reshape(len(names),8,-1)
    counters={}
    offsets=np.mean(features[train],axis=0)
    for key,values in (("raw",features),("train_template_centered",features-offsets)):
        norms=np.linalg.norm(values,axis=-1,keepdims=True)
        if np.any(norms<1e-12):
            raise ValueError("degenerate key")
        directions=values/norms
        for mode in ("same_foil_wording","balanced_foil_wording"):
            correct=0
            ties=0
            for subject in held:
                for template,positive in sorted(pairs.items()):
                    query=directions[subject,template]
                    scores=[float(query@directions[other,positive if (other==subject or mode=="balanced_foil_wording") else template])
                            for other in held]
                    winner=max(scores)
                    if sum(abs(score-winner)<1e-10 for score in scores)!=1:
                        ties+=1
                    else:
                        correct+=int(held[int(np.argmax(scores))]==subject)
            counters[f"{key}/{mode}"]={"correct":correct,"queries":len(held)*8,"ties":ties}
    return {"subjects":len(held),"options":len(held),"templates":8,"chance":.25,"results":counters}


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("bank",type=Path)
    parser.add_argument("output",type=Path)
    args=parser.parse_args()
    result=compare(args.bank)
    with args.output.open("x",encoding="utf8") as f:
        json.dump(result,f,indent=2)
    print(json.dumps(result))
