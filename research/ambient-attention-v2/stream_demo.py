"""Frozen dev groups through real PCM windows and the public A12 adapter."""
import argparse,json,time
from pathlib import Path
import numpy as np
import torch
from data import group,hard_slot,CLASSES,STEP_SAMPLES,STEPS,DT
from adapter import AmbientFeatureAdapter
from train import sha,save_json,source_hashes,resource_info,forward
from evaluation import score_arrays


def run(args):
    out=Path(args.out);out.mkdir(parents=True,exist_ok=False)
    device='cuda' if args.gpu else 'cpu'
    if args.gpu and (not torch.cuda.is_available() or 'RTX PRO 4000' not in torch.cuda.get_device_name(0)):raise RuntimeError('WRONG_GPU')
    torch.set_num_threads(2);torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
    latencies=[];max_delta=0.;query_delta=0.;allitems={};allout={k:[] for k in ('presence','active','passive')};metas=[];scene_count=0
    with (out/'trace.jsonl').open('w',encoding='utf8') as trace:
        for index in range(16):
            pair_presence={}
            for item,meta,pcm in group('dev',index,hard=hard_slot(index),return_audio=True):
                adapter=AmbientFeatureAdapter(args.model,f'dev-{index}-{scene_count}',device=device)
                batch={k:torch.from_numpy(v)[None].to(device) for k,v in item.items()}
                with torch.no_grad():batched,_=forward(adapter.model,batch)
                collected=[]
                for step in range(STEPS):
                    q=CLASSES[meta['target']] if item['query'][step,meta['target']] else None
                    t=time.perf_counter();r=adapter.push(pcm[step*STEP_SAMPLES:(step+1)*STEP_SAMPLES],sample_start=step*STEP_SAMPLES,query=q,valid=bool(item['valid'][step]))
                    latencies.append((time.perf_counter()-t)*1000);values=np.array(r['values']);collected.append(values)
                    expected=np.concatenate([batched[k][0,step].cpu().numpy() for k in ('presence','active','passive')]);max_delta=max(max_delta,float(abs(expected-values).max()))
                    trace.write(json.dumps({'group':index,'target':meta['target'],'targetPresent':meta['targetPresent'],'queryOn':meta['queryOn'],'step':step,
                        'expectedPresence':item['presence'][step].tolist(),'expectedActive':item['active'][step].tolist(),'expectedPassive':item['passive'][step].tolist(),**r})+'\n')
                arr=np.array(collected);key=meta['targetPresent']
                if not meta['queryOn']:pair_presence[key]=arr[:,:4]
                else:query_delta=max(query_delta,float(abs(arr[:,:4]-pair_presence[key]).max()))
                for j,k in enumerate(('presence','active','passive')):allout[k].append(arr[:,4*j:4*j+4])
                for k,v in item.items():allitems.setdefault(k,[]).append(v)
                metas.append(meta);scene_count+=1
    result={'status':'COMPLETE','modelSha256':sha(args.model),'traceSha256':sha(out/'trace.jsonl'),'source':source_hashes(),
        'scenes':scene_count,'streamBatchMaxAbs':max_delta,'samePcmQueryPresenceMaxAbs':query_delta,'windowSeconds':DT,
        'latencyMs':{'p50':float(np.percentile(latencies,50)),'p95':float(np.percentile(latencies,95)),'max':max(latencies)},
        'classwise':score_arrays({k:np.stack(v) for k,v in allout.items()},{k:np.stack(v) for k,v in allitems.items()},metas),'environment':resource_info(),
        'scope':'actual synthetic PCM -> learned A12; no physical media or production Host'}
    result['mechanics']='PASS' if max_delta<=2e-5 and query_delta==0 else 'FAIL'
    save_json(out/'result.json',result)
    if result['mechanics']!='PASS':raise AssertionError('STREAM_PARITY')
    print(json.dumps({k:result[k] for k in ('status','scenes','streamBatchMaxAbs','samePcmQueryPresenceMaxAbs','latencyMs')}))

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--model',required=True);p.add_argument('--out',required=True);p.add_argument('--gpu',action='store_true');run(p.parse_args())
