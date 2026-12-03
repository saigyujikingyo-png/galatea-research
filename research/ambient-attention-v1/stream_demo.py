"""Checkpoint -> real streamed synthetic PCM -> learned routing -> target spectral observation.

No waveform reconstruction, microphone or speaker. Dev scene seeds are fixed before fitting;
this is a mechanics/consumer demonstration, not the held-out scientific quality gate.
"""
import argparse, json, time, wave
from pathlib import Path
import numpy as np
import torch
from data import episode,CLASSES,SR,STEPS,STEP_SAMPLES,DT
from model import AmbientNet,AttentionRuntime
from train import sha,save_json,source_hashes,resource_info,forward


def run(args):
    out=Path(args.out);out.mkdir(parents=True,exist_ok=False)
    device='cuda' if args.gpu else 'cpu'
    if args.gpu and (not torch.cuda.is_available() or 'RTX PRO 4000' not in torch.cuda.get_device_name(0)):
        raise RuntimeError('WRONG_DEMO_GPU')
    torch.set_num_threads(2)
    torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cudnn.allow_tf32=False
    checkpoint=torch.load(args.model,map_location='cpu',weights_only=True)
    model=AmbientNet(checkpoint['arm']);model.load_state_dict(checkpoint['state']);model.to(device).eval()
    records=[];latencies=[];max_delta=0.0
    with (out/'trace.jsonl').open('w',encoding='utf-8') as trace:
        for seed in range(28001,28013):
            item,meta,pcm=episode(seed,return_audio=True)
            batch={k:torch.from_numpy(v)[None].to(device) for k,v in item.items()}
            with torch.no_grad():batched,_=forward(model,batch)
            target=meta['queryTarget']
            for with_query in (True,False):
                runtime=AttentionRuntime(model)
                active_tp=active_n=passive_tp=passive_n=unexpected=focus_n=0
                active_only_tp=active_only_n=0
                for i in range(STEPS):
                    isvalid=bool(item['valid'][i])
                    query=CLASSES[target] if with_query and item['query'][i,target] else None
                    audio=pcm[i*STEP_SAMPLES:(i+1)*STEP_SAMPLES]
                    t0=time.perf_counter()
                    r=runtime.push(audio,query,isvalid)
                    latencies.append((time.perf_counter()-t0)*1000)
                    # Reconstruct the exact per-frame model input independently of Runtime.
                    # Compare presence and focus weights with batched predictions on the same PCM.
                    if with_query:
                        for key,field in (('presence','backgroundPresence'),('active','activeAttention'),('passive','passiveAttention')):
                            a=batched[key][0,i].cpu().numpy()
                            max_delta=max(max_delta,float(np.max(np.abs(a-np.array(r[field])))))
                        for f in r['focus']:
                            c=CLASSES.index(f['source'])
                            expected=max(float(batched['active'][0,i,c]),float(batched['passive'][0,i,c]))
                            max_delta=max(max_delta,abs(expected-f['weight']))
                    focused={CLASSES.index(f['source']) for f in r['focus']}
                    for c in range(len(CLASSES)):
                        active_truth=bool(isvalid and with_query and item['active'][i,c])
                        passive_truth=bool(isvalid and item['passive'][i,c])
                        active_n+=active_truth;passive_n+=passive_truth
                        active_tp+=active_truth and c in focused;passive_tp+=passive_truth and c in focused
                        active_only_n+=active_truth and not passive_truth
                        active_only_tp+=active_truth and not passive_truth and c in focused
                        focus_n+=c in focused
                        unexpected+=c in focused and not (active_truth or passive_truth)
                    trace.write(json.dumps({'seed':seed,'queryEnabled':with_query,'step':i,
                        'expectedActive':item['active'][i].tolist() if with_query else [0]*len(CLASSES),
                        'expectedPassive':item['passive'][i].tolist(),**r},allow_nan=False)+'\n')
                records.append({'seed':seed,'queryEnabled':with_query,'meta':meta,'focusWindows':focus_n,
                    'activeTargetRetrieved':active_tp,'activeTargetWindows':active_n,
                    'activeOnlyTargetRetrieved':active_only_tp,'activeOnlyTargetWindows':active_only_n,
                    'passiveTargetRetrieved':passive_tp,'passiveTargetWindows':passive_n,
                    'unexpectedFocusWindows':unexpected})
            # Only the first two predetermined scenes are saved as optional original synthetic audio files.
            if seed<28003:
                with wave.open(str(out/f'synthetic-scene-{seed}.wav'),'wb') as w:
                    w.setnchannels(1);w.setsampwidth(2);w.setframerate(SR)
                    w.writeframes((np.clip(pcm,-1,1)*32767).astype('<i2').tobytes())
    if max_delta>2e-5:raise AssertionError(f'STREAM_BATCH_DIVERGENCE {max_delta}')
    result={'status':'COMPLETE','acceptance':'synthetic learned feature consumer, no Host or physical audio',
        'modelSha256':sha(args.model),'traceSha256':sha(out/'trace.jsonl'),'source':source_hashes(),
        'streamBatchMaxAbs':max_delta,'scenes':records,'windowSeconds':DT,
        'windowLatencyMs':{'p50':float(np.percentile(latencies,50)),'p95':float(np.percentile(latencies,95)),
                           'max':max(latencies)},'environment':resource_info()}
    save_json(out/'result.json',result)
    print(json.dumps({k:v for k,v in result.items() if k not in ('scenes','source','environment')}),flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--model',required=True);p.add_argument('--out',required=True)
    p.add_argument('--gpu',action='store_true');run(p.parse_args())
