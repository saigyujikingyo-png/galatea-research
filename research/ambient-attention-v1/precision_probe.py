"""Diagnose stream/batch arithmetic on frozen weights; never train or tune thresholds."""
import argparse,json
from pathlib import Path
import numpy as np
import torch
from model import AmbientNet
from train import load,forward,save_json,sha,resource_info

def run(a):
    if not torch.cuda.is_available() or 'RTX PRO 4000' not in torch.cuda.get_device_name(0):raise RuntimeError('EDGE_REQUIRED')
    torch.set_num_threads(2)
    checkpoint=torch.load(a.model,map_location='cpu',weights_only=True)
    m=AmbientNet(checkpoint['arm']).cuda().eval();m.load_state_dict(checkpoint['state'])
    data=load(a.dev,'cuda');values={}
    with torch.no_grad():
        for enabled in (True,False):
            torch.backends.cuda.matmul.allow_tf32=enabled;torch.backends.cudnn.allow_tf32=enabled
            error=0.0
            for index in range(12):
                b={k:v[index:index+1] for k,v in data.items()};whole,_=forward(m,b)
                h=m.initial(1,'cuda')
                for t in range(b['x'].shape[1]):
                    o,h=m.step(b['x'][:,t],b['query'][:,t],h,b['valid'][:,t],rms=b['rms'][:,t])
                    for key in ('presence','active','passive'):
                        error=max(error,float((o[key]-whole[key][:,t]).abs().max()))
            values[str(enabled)]={'streamBatchMaxAbs':error,'tf32Enabled':enabled}
    result={'status':'PASS' if values['False']['streamBatchMaxAbs']<=2e-5 else 'FAIL',
        'modelSha256':sha(a.model),'devSha256':sha(a.dev),'modes':values,'environment':resource_info()}
    save_json(a.out,result);print(json.dumps(result),flush=True)
    if result['status']!='PASS':raise AssertionError('FULL_PRECISION_PARITY')

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--model',required=True);p.add_argument('--dev',required=True)
    p.add_argument('--out',required=True);run(p.parse_args())
