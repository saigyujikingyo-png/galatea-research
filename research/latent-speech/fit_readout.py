"""Fit a small linear readout on actual frozen last-normalized hidden states.
The ridge size, synthetic family split and shuffle seed are fixed before fitting.
"""
import argparse, json
from pathlib import Path
import numpy as np
import torch


def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("data",type=Path); ap.add_argument("out",type=Path)
    args=ap.parse_args()
    device=torch.device("cuda")
    if "RTX PRO 4000" not in torch.cuda.get_device_name(device):raise RuntimeError("training device")
    with np.load(args.data,allow_pickle=False) as source:
        x=torch.from_numpy(source["hidden"]).to(device,torch.float64)
        y=torch.from_numpy(source["target"]).to(device,torch.float64)
        train=torch.tensor(source["split"]=="train",device=device)
        family=source["family"]
        if set(family[source["split"]=="train"]) & set(family[source["split"]=="test"]):raise ValueError("split overlap")
    def fit(target):
        X=x[train]; Y=target[train]; centre=X.mean(0)
        X=X-centre; mean=Y.mean(0); gram=X @ X.T
        reg=gram.diag().mean()*.08
        weights=(X.T @ torch.linalg.solve(gram+reg*torch.eye(len(X),device=device),Y-mean)).T
        return weights,mean-weights @ centre
    def evaluate(w,b):
        pred=x[~train] @ w.T+b; truth=y[~train]
        def hits(a,z):return int((pred[:,a:z].argmax(1)==truth[:,a:z].argmax(1)).sum().item())
        return dict(n=len(truth),stance_hits=hits(0,3),tool_hits=hits(7,10),
                    affect_mae=float((pred[:,3]-truth[:,3]).abs().mean()))
    w,b=fit(y)
    g=torch.Generator(device=device);g.manual_seed(7129)
    shuffled=y.clone();shuffled[train]=y[train][torch.randperm(int(train.sum()),generator=g,device=device)]
    null=evaluate(*fit(shuffled))
    np.savez_compressed(args.out,weight=w.float().cpu().numpy(),bias=b.float().cpu().numpy())
    print(json.dumps(dict(train=int(train.sum()),heldout=evaluate(w,b),shuffled=null,
                          width=x.shape[1],parameters=w.numel()+b.numel(),device=torch.cuda.get_device_name(0))))
if __name__=="__main__":main()
