"""Fit a two-landmark bridge on synthetic geometry. Frozen edge features, family-
independent image seeds and a fixed ridge coefficient; no target-model labels
or generation results are used to select parameters.
"""
from pathlib import Path
import json,sys
import numpy as np
import torch
p=Path(sys.argv[1]);d=np.load(p,allow_pickle=False)
if "RTX PRO 4000" not in torch.cuda.get_device_name(0):raise RuntimeError("device")
x=torch.tensor(d["features"].astype(np.float32),device="cuda")
# Spatial left/right contrast of the four learned patch-merger quadrants.
x=(x[:,[0,2]].mean(1)-x[:,[1,3]].mean(1))
y=torch.tensor(d["classes"][:,0],device="cuda")
X=x[:64];mu=X.mean(0);X=X-mu; Y=torch.nn.functional.one_hot(y[:64],2).float()
gram=X@X.T; w=X.T@torch.linalg.solve(gram+torch.eye(64,device="cuda")*.08*gram.diag().mean(),Y-Y.mean(0))
logits=(x[64:]-mu)@w+Y.mean(0);prob=torch.softmax(logits*4,1)
np.savez(sys.argv[2],choice_weights=prob[:16].cpu().numpy(),expected=y[64:80].cpu().numpy())
print(json.dumps({"train":64,"test":32,"hits":int((prob.argmax(1)==y[64:]).sum()),"permuted_hits":int((prob.argmax(1)==y[64:].reshape(-1,2).flip(1).reshape(-1)).sum()),"native_prefix_cases":16}))
