"""A fresh CPU process reloads a final checkpoint and checks the original GPU dev predictions."""
import argparse,json
from pathlib import Path
import numpy as np
import torch
from model import AmbientNet
from train import load,forward,sha,save_json,resource_info

def run(a):
    torch.set_num_threads(2)
    modelpath=Path(a.model);parent=modelpath.parent
    trained=json.loads((parent/'result.json').read_text())
    if sha(modelpath)!=trained['modelSha256']:raise RuntimeError('MODEL_HASH')
    if sha(parent/'reference-dev-first.npz')!=trained['referenceDevSha256']:raise RuntimeError('REFERENCE_HASH')
    package=torch.load(modelpath,map_location='cpu',weights_only=True)
    m=AmbientNet(package['arm']);m.load_state_dict(package['state']);m.eval()
    b={k:v[:1] for k,v in load(a.dev,'cpu').items()}
    with torch.no_grad():o,_=forward(m,b)
    errors={}
    with np.load(parent/'reference-dev-first.npz',allow_pickle=False) as r:
        for k,v in o.items():
            got=v.numpy();expected=r[k]
            errors[k]=float(np.max(np.abs(got-expected)))
            if not np.allclose(got,expected,atol=5e-5,rtol=5e-5):raise AssertionError('CPU_GPU_PREDICTION '+k)
    result={'status':'PASS','acceptance':'fresh process CPU checkpoint and GPU prediction parity',
        'modelSha256':sha(modelpath),'maxAbs':errors,'atol':5e-5,'rtol':5e-5,'environment':resource_info()}
    save_json(a.out,result);print(json.dumps(result),flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--model',required=True);p.add_argument('--dev',required=True)
    p.add_argument('--out',required=True);run(p.parse_args())
