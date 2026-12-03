"""One CPU diagnosis of existing train/dev and frozen weights. No optimizer or test split."""
import argparse,hashlib,json,math,sys,time
from pathlib import Path
import numpy as np
import torch
SOURCE=Path(__file__).resolve().parents[1]/'ambient-attention-v2'
sys.path.insert(0,str(SOURCE))
from data import group,hard_slot,features,powers,HANN,MEL,SR,FFT_N,FRAMES_PER_STEP,STEP_SAMPLES,STEPS,CLASSES
from model import AmbientNet,loss
from evaluation import event_lags


def sha(p):
    h=hashlib.sha256()
    with Path(p).open('rb') as f:
        for b in iter(lambda:f.read(1024*1024),b''):h.update(b)
    return h.hexdigest()

def describe(a):
    a=np.asarray(a,dtype=np.float64)
    return {'count':int(a.size),'min':float(a.min()),'p10':float(np.quantile(a,.1)),
            'median':float(np.median(a)),'p90':float(np.quantile(a,.9)),'max':float(a.max())} if a.size else {'count':0}

def rate(bits,mask):
    n=int(np.count_nonzero(bits&mask));d=int(np.count_nonzero(mask))
    return {'n':n,'d':d,'rate':n/d if d else None}

def load(path,limit=None):
    with np.load(path,allow_pickle=False) as z:
        return {k:np.array(z[k][:limit],copy=True) for k in z.files}

@torch.no_grad()
def infer(model,data):
    results={k:[] for k in ('presence','active','passive')}
    for start in range(0,len(data['x']),16):
        b={k:torch.from_numpy(data[k][start:start+16]) for k in ('x','query','valid','rms')}
        o,_=model(b['x'],b['query'],b['valid'],rms=b['rms'])
        for k in results:results[k].append(o[k].numpy().copy())
    return {k:np.concatenate(v) for k,v in results.items()}

def observability(data):
    source=data['sourcePower'].astype(np.float64);source_total=source.sum(axis=2)
    mask=data['mask'].astype(np.float64);source_weights=mask[:,:,:4].sum(axis=2)
    # Reconstruct isolated residual component power from the original ideal ratio teacher.
    residual=np.divide(source_total*mask[:,:,4],source_weights,out=np.zeros_like(source_total),where=source_weights>0).sum(axis=-1)
    s=source.sum(axis=-1);other=np.maximum(s.sum(axis=-1,keepdims=True)-s,0)+residual[...,None]
    ratio=10*np.log10(np.maximum(s,1e-30)/np.maximum(other,1e-30))
    present=data['presence'].astype(bool)&data['valid'][...,None].astype(bool)
    return ratio,{name:{'positivePowerRatioDb':describe(ratio[...,c][present[...,c]]),
         'positiveFractionBelowDb':{str(t):rate(ratio[...,c]<t,present[...,c]) for t in (-20,-10,0)}} for c,name in enumerate(CLASSES)}

def metrics(o,d,episodes,ratio):
    v=d['valid'].astype(bool);truth=d['presence'].astype(bool);q=d['query'].astype(bool)
    groups=np.array([x['group'] for x in episodes]);hard=np.array([x['hard'] for x in episodes])[:,None]
    classes={}
    for c,name in enumerate(CLASSES):
        p=o['presence'][...,c]>=.5;a=o['active'][...,c]>=.5;ps=o['passive'][...,c]>=.5;y=truth[...,c];query=q[...,c]
        absent=v&~y;asked_absent=absent&query
        active_truth=query&y;passive_truth=d['passive'][...,c].astype(bool)
        changed=np.zeros_like(y);changed[:,1:]=(y[:,1:]!=y[:,:-1])&v[:,1:]&v[:,:-1]
        edge=changed.copy()
        for shift in (1,2):edge[:,shift:]|=changed[:,:-shift]
        item={'presenceFpr':rate(p,absent),'presenceFprDuringAbsentRequest':rate(p,asked_absent),
              'absentQueryFpr':rate(a,asked_absent),'activeRecall':rate(a,v&active_truth),
              'hardAbsentQueryFpr':rate(a,asked_absent&hard),'ordinaryAbsentQueryFpr':rate(a,asked_absent&~hard),
              'presenceRecall':rate(p,v&y),'passiveRecall':rate(ps,v&passive_truth),
              'boundaryError':rate(p!=y,v&edge),'steadyError':rate(p!=y,v&~edge),
              'activeOnset':event_lags(a,active_truth,v,groups),
              'passiveRise':event_lags(ps,passive_truth,v,groups),
              'presenceDisappearance':event_lags(p,y,v,groups,fall=True),
              'focusRelease':event_lags(a|ps,y,v&query,groups,fall=True),
              'presenceRecallByPowerRatio':{f'[{lo},{hi})':rate(p,v&y&(ratio[...,c]>=lo)&(ratio[...,c]<hi)) for lo,hi in [(-200,-20),(-20,-10),(-10,0),(0,200)]}}
        for k in ('activeOnset','passiveRise','presenceDisappearance','focusRelease'):
            item[k]={x:item[k][x] for x in ('opportunities','excludedShortOrGap','misses','p95Windows')}
        classes[name]=item
    return {'classes':classes,'routeNeverExceedsPresence':bool(np.all(o['active']<=o['presence']+2e-6)),
            'queryValidFraction':float((q&v[...,None]).sum()/(v.sum()*4))}

def objective_diagnostic(model,data):
    b={k:torch.from_numpy(v[:16]) for k,v in data.items()};o,_=model(b['x'],b['query'],b['valid'],rms=b['rms'])
    v=b['valid'][...,None];p=o['presence'].clamp(1e-6,1-1e-6)
    def bce(pred,y,weighted):
        weight=1+3*y if weighted else torch.ones_like(y)
        return (torch.nn.functional.binary_cross_entropy(pred.clamp(1e-6,1-1e-6),y,reduction='none')*weight*v).sum()/(weight*v).sum()
    terms={'presence':bce(p,b['presence'],False),'active':bce(o['active'],b['active'],True),'passive':bce(o['passive'],b['passive'],True)}
    params=list(model.encoder.parameters())+list(model.cell.parameters())
    grads={}
    for k,value in terms.items():
        g=torch.autograd.grad(value,params,retain_graph=True,allow_unused=True)
        grads[k]=torch.cat([(torch.zeros_like(p) if x is None else x).reshape(-1) for p,x in zip(params,g)]).detach()
    cos={}
    for a,bname in [('presence','active'),('presence','passive'),('active','passive')]:
        x,y=grads[a],grads[bname];cos[a+'-'+bname]=float(torch.dot(x,y)/(x.norm()*y.norm()).clamp_min(1e-20))
    return {'fixedFirst16TrainScenes':True,'losses':{k:float(x.detach()) for k,x in terms.items()},
            'sharedGradientNorm':{k:float(g.norm()) for k,g in grads.items()},'gradientCosine':cos,'optimizerUpdates':0}

def frontend_diagnostic():
    values=[]
    # Same fixed first16 original train/dev groups; no heldout test generation.
    for split in ('train','dev'):
        for i in range(16):
            variants=group(split,i,hard=hard_slot(i),return_audio=True)
            absent,meta0,pcm0=variants[0];present,meta,pcm=variants[2]
            start=meta['onset']*STEP_SAMPLES;frame=pcm[start:start+STEP_SAMPLES].reshape(8,512)
            frame=frame*np.linspace(.25,1,8,dtype=np.float32)[:,None]
            reversed_frame=frame[::-1].copy()
            f1=features(frame.reshape(-1));f2=features(reversed_frame.reshape(-1))
            envelopes=np.sqrt(np.mean(frame.astype(np.float64)**2,axis=1));reverse_env=envelopes[::-1]
            windows=(np.arange(STEPS)>=meta['onset']+1)&(np.arange(STEPS)<meta['offset'])
            feature_delta=np.sqrt(np.mean((present['x'][windows]-absent['x'][windows])**2,axis=1))
            raw_delta=np.sqrt(np.mean((pcm.reshape(STEPS,-1)[windows]-pcm0.reshape(STEPS,-1)[windows])**2,axis=1))
            raw_norm=np.sqrt(np.mean(pcm.reshape(STEPS,-1)[windows]**2,axis=1)).clip(1e-12)
            values.append({'split':split,'group':i,'target':meta['target'],'hard':meta['hard'],
                'reversedFrameFeatureMaxAbs':float(abs(f1-f2).max()),'originalFirstLastFrameRmsRatio':float(envelopes[-1]/max(envelopes[0],1e-20)),
                'reversedFirstLastFrameRmsRatio':float(reverse_env[-1]/max(reverse_env[0],1e-20)),
                'pairedFeatureDelta':describe(feature_delta),'pairedRawRelativeDelta':describe(raw_delta/raw_norm)})
    hz=np.arange(FFT_N//2+1)*SR/FFT_N;centers=(MEL*hz).sum(axis=1);widths=[]
    for i,center in enumerate(centers):
        if 1700<=center<=2600:
            nonzero=hz[MEL[i]>0];widths.append({'centerHz':float(center),'supportWidthHz':float(nonzero[-1]-nonzero[0])})
    return {'inputSampleRate':SR,'fftSamples':FFT_N,'fftBinSpacingHz':SR/FFT_N,'analysisFrameMs':FFT_N/SR*1000,
        'framesAveraged':8,'outputRateHz':SR/STEP_SAMPLES,'outputNyquistHz':SR/STEP_SAMPLES/2,
        'chirpFmDeviationHz':[3*.6,3*1.5],'chirpAmplitudeModulationHz':6,
        'meanWindowResponseAt6HzAbs':float(abs(np.sin(np.pi*6*STEP_SAMPLES/SR)/(np.pi*6*STEP_SAMPLES/SR))),
        'chirpMelBands':widths,'permutationCounterexamples':values,
        'meaning':'Frame permutation destroys ordering identifiability in mean spectra; standalone diagnosis, not a new classifier or quality acceptance.'}

def run(args):
    e=Path(args.evidence);assert (e/'INDEX.md').is_file();out=e/'diagnosis.json';assert not out.exists()
    data_root=Path(args.data_root);assert not (data_root/'test.npz').exists()
    checkpoint_meta=json.loads((e/'models-source.json').read_text());freeze=json.loads(Path(args.freeze).read_text())
    for name,digest in freeze['files'].items():
        if name.endswith('.py') or name=='PLAN.md':assert sha(SOURCE/name)==digest,name
    for name,digest in freeze['data'].items():assert sha(data_root/name)==digest,name
    torch.set_num_threads(2);torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
    datasets={key:load(data_root/(key+'.npz'),128 if key.startswith('train') else None) for key in ['train-ordinary','train-hard','dev']}
    manifests={key:json.loads((data_root/(key+'.json')).read_text()) for key in datasets}
    observed={key:observability(d) for key,d in datasets.items()}
    result={'scope':'frozen checkpoint CPU inference and train/dev diagnostics; no optimizer/no heldout test','sourceHead':freeze['head'],
        'dataSha256':freeze['data'],'modelSha256':checkpoint_meta['models'],'torch':torch.__version__,'numpy':np.__version__,
        'device':'cpu','optimizerUpdates':0,'models':{},'observability':{key:v[1] for key,v in observed.items()},'frontend':frontend_diagnostic()}
    t=time.monotonic()
    for arm in 'ABCD':
        for seed in (73,101,137):
            key=f'{arm}-{seed}';p=e/'models'/(key+'.pt');assert sha(p)==checkpoint_meta['models'][key]
            package=torch.load(p,map_location='cpu',weights_only=True);m=AmbientNet(arm);m.load_state_dict(package['state']);m.eval()
            item={'tauSeconds':describe((.05+torch.nn.functional.softplus(m.tau_raw)).detach().numpy())}
            for split in (('train-ordinary' if arm=='A' else 'train-hard'),'dev'):
                d=datasets[split];o=infer(m,d);episodes=manifests[split]['episodes'][:len(d['x'])]
                item[split]=metrics(o,d,episodes,observed[split][0])
            if arm=='D':item['objective']=objective_diagnostic(m,datasets['train-hard'])
            result['models'][key]=item;print(json.dumps({'model':key,'elapsed':time.monotonic()-t}),flush=True)
    result['wallSeconds']=time.monotonic()-t
    out.write_text(json.dumps(result,indent=2,allow_nan=False)+'\n',encoding='utf8')
    print(json.dumps({'status':'COMPLETE','file':'diagnosis.json','wallSeconds':result['wallSeconds'],'optimizerUpdates':0}))

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--evidence',required=True);p.add_argument('--data-root',required=True);p.add_argument('--freeze',required=True);run(p.parse_args())
