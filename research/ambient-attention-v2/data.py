"""Portable, synthetic-only raw PCM -> causal spectral windows; labels never enter the frontend."""
import hashlib, json
from pathlib import Path
import numpy as np

SR=16000
FFT_N=512
FRAMES_PER_STEP=8
STEP_SAMPLES=FFT_N*FRAMES_PER_STEP
DT=STEP_SAMPLES/SR
STEPS=64
BINS=64
CLASSES=("motor_texture","hiss_texture","chirp_texture","ring_texture")
C=len(CLASSES)
SPLITS={"train":(610001,384),"dev":(710001,128),"test":(810001,256)}

def matrix():
    hz=np.arange(FFT_N//2+1)*SR/FFT_N
    mel=lambda x:2595*np.log10(1+x/700)
    inv=lambda x:700*(10**(x/2595)-1)
    edges=inv(np.linspace(mel(40),mel(7900),BINS+2))
    weights=np.zeros((BINS,len(hz)),np.float32)
    for i,(lo,mid,hi) in enumerate(zip(edges,edges[1:],edges[2:])):
        weights[i]=np.maximum(0,np.minimum((hz-lo)/(mid-lo),(hi-hz)/(hi-mid)))
        weights[i]/=max(weights[i].sum(),1e-8)
    return weights
MEL=matrix()
HANN=np.hanning(FFT_N).astype(np.float32)
NORM=float(FFT_N*(HANN**2).sum())

def powers(pcm):
    """Only past/current samples. Last dimension must be a whole number of 256 ms windows."""
    x=np.asarray(pcm,np.float32)
    if x.shape[-1]%STEP_SAMPLES:raise ValueError("INCOMPLETE_WINDOW")
    f=x.reshape(*x.shape[:-1],-1,FRAMES_PER_STEP,FFT_N)
    spec=np.fft.rfft(f*HANN,axis=-1)
    power=(spec.real**2+spec.imag**2)/NORM
    power[...,1:-1]*=2
    return (power.mean(axis=-2)@MEL.T).astype(np.float32)

def features(pcm):
    p=powers(pcm)
    return ((10*np.log10(np.maximum(p,1e-12))+70)/20).astype(np.float32)


def normalized(x):
    return x/np.sqrt(np.mean(x*x)+1e-12)


def room_filter(x,delay,echo):
    y=x.copy()
    y[...,delay:]+=echo*x[...,:-delay]
    y[...,2*delay:]+=(echo*.35)*x[...,:-2*delay]
    return y


def hard_slot(index):
    return index%4==(index//4)%4


def group(split,index,hard=False,return_audio=False):
    """Four counterfactuals share a latent group; query never changes the PCM."""
    start,count=SPLITS[split]
    if not 0<=index<count:raise ValueError('GROUP_INDEX')
    seed=start+index;r=np.random.default_rng(seed);target=index%C
    n=STEPS*STEP_SAMPLES;t=np.arange(n)/SR
    phase=r.uniform(0,2*np.pi,C);fm=r.uniform(85,155);fc=r.uniform(1700,2600);fr=r.uniform(550,850)
    noise=r.standard_normal(n);freq=np.fft.rfftfreq(n,1/SR)
    source=np.stack([
        np.sin(2*np.pi*fm*t+phase[0])+.45*np.sin(4*np.pi*fm*t)+.2*np.sin(8*np.pi*fm*t),
        np.fft.irfft(np.fft.rfft(noise)/np.sqrt(1+(freq/r.uniform(1800,4500))**2),n=n),
        np.sin(2*np.pi*fc*t+3*np.sin(2*np.pi*r.uniform(.6,1.5)*t)+phase[2])*(.7+.3*np.sin(6*np.pi*t)**2),
        np.sin(2*np.pi*fr*t+phase[3])+.38*np.sin(2*np.pi*1.49*fr*t)+.2*np.sin(2*np.pi*2.01*fr*t)]).astype(np.float32)
    source=np.stack([normalized(x) for x in source])
    # Hard distractors are acoustically different, not a hidden provenance relabel.
    extra_noise=r.standard_normal(n)
    candidates=[np.sin(2*np.pi*fm*t)+.45*np.sin(2*np.pi*2.7*fm*t)+.2*np.sin(2*np.pi*4.7*fm*t),
        np.fft.irfft(np.fft.rfft(extra_noise)*(freq/np.maximum(freq+1800,1)),n=n),
        np.sin(2*np.pi*fc*t+phase[2]),
        np.sin(2*np.pi*fr*t)+.38*np.sin(4*np.pi*fr*t)+.2*np.sin(6*np.pi*fr*t)]
    distractor=normalized(candidates[target] if hard else extra_noise).astype(np.float32)
    levels=r.uniform(-53,-35,(C,1))+np.zeros((C,STEPS))
    occupied=r.random(C)<.55;occupied[target]=True
    onset=int(r.integers(2,21));offset=int(r.integers(46,62))
    on=np.full(C,2);off=np.full(C,STEPS);on[target]=onset;off[target]=offset
    target_ramp=bool(index%3!=0);ramp_class=target if target_ramp else (target+1+index%3)%C
    if not occupied[ramp_class]:ramp_class=-1
    ramp_start=int(r.integers(23,31));ramp_end=min(ramp_start+8,42)
    shape=np.zeros(STEPS);rise=float(r.uniform(10,16))
    if ramp_class>=0:
        shape[ramp_start:ramp_end]=np.linspace(0,rise,ramp_end-ramp_start)
        shape[ramp_end:46]=rise;shape[46:55]=np.linspace(rise,0,9)
        levels[ramp_class]+=shape
    occupancy=np.stack([(np.arange(STEPS)>=on[c])&(np.arange(STEPS)<off[c])&occupied[c] for c in range(C)])
    source*=np.repeat(10**(levels/20)*occupancy,STEP_SAMPLES,axis=1)
    distractor*=np.float32(10**(r.uniform(-50,-34)/20));distractor[:2*STEP_SAMPLES]=0
    floor=(r.standard_normal(n)*10**(r.uniform(-76,-64)/20)).astype(np.float32);floor[:2*STEP_SAMPLES]=0
    delay=int(r.integers(160,1000));echo=float(r.uniform(.06,.22))
    source=room_filter(source,delay,echo);residual=room_filter(distractor,delay,echo)+floor
    qstart=int(r.integers(10,25));qend=int(r.integers(52,65))
    valid=np.ones(STEPS,np.float32)
    gap=-1
    if index%7==0:
        gap=int(r.integers(34,44));valid[gap:gap+3]=0
    target_rms=10**(r.uniform(-42,-32)/20)
    variants=[]
    for present in (False,True):
        components=source.copy()
        if not present:components[target]=0
        mixed=components.sum(axis=0)+residual
        scale=target_rms/np.sqrt(np.mean(mixed*mixed)+1e-20)
        components*=scale;other=residual*scale;mixed=mixed*scale
        power=powers(mixed);component=powers(np.concatenate((components,other[None]),axis=0))
        energy=np.mean(components.reshape(C,STEPS,STEP_SAMPLES)**2,axis=-1).T
        # Finite causal FIR support defines active wet-source windows. Partial windows remain scored.
        presence=(energy>0).astype(np.float32)
        passive=np.zeros_like(presence)
        if ramp_class>=0 and (present or ramp_class!=target):
            stable_start=max(int(on[ramp_class])+2,4)
            baseline=float(np.median(energy[stable_start:ramp_start,ramp_class]))
            if baseline>0:
                relative=10*np.log10(np.maximum(energy[:,ramp_class],1e-30)/baseline)
                passive[:,ramp_class]=((np.arange(STEPS)>=ramp_start)&(relative>=6)&(presence[:,ramp_class]>0)).astype(np.float32)
        x=((10*np.log10(np.maximum(power,1e-12))+70)/20).astype(np.float32);x[valid==0]=0
        mask=(component/np.maximum(component.sum(axis=0,keepdims=True),1e-20)).transpose(1,0,2).astype(np.float32)
        # During true zero PCM the mask is unknown; no arbitrary source identity is taught.
        for query_on in (False,True):
            query=np.zeros((STEPS,C),np.float32)
            if query_on:query[qstart:qend,target]=1
            item={'x':x,'power':power,'query':query,'valid':valid,'rms':(10*np.log10(np.maximum(np.mean(mixed.reshape(STEPS,STEP_SAMPLES)**2,axis=1),1e-12))).astype(np.float32),
                'presence':presence,'active':query*presence,'passive':passive,'mask':mask,'sourcePower':component[:C].transpose(1,0,2),
                'sourceLevelDb':(10*np.log10(np.maximum(energy,1e-20))).astype(np.float32)}
            meta={'group':index,'seed':seed,'split':split,'target':target,'targetPresent':present,'queryOn':query_on,'hard':bool(hard),
                'onset':onset,'offset':offset,'queryStart':qstart,'queryEnd':qend,'rampClass':ramp_class,'gapStart':gap,
                'pcmSha256':hashlib.sha256(mixed.astype('<f4').tobytes()).hexdigest()}
            variants.append((item,meta,mixed.astype(np.float32).copy()) if return_audio else (item,meta))
    return variants


def build(split,out,variant='hard',groups=None):
    if split not in SPLITS or variant not in ('ordinary','hard'):raise ValueError('SPLIT_VARIANT')
    if split!='train' and variant!='hard':raise ValueError('EVAL_USES_FIXED_MIX')
    count=SPLITS[split][1] if groups is None else groups
    if not 0<count<=SPLITS[split][1]:raise ValueError('GROUP_COUNT')
    path=Path(out)
    if path.exists() or path.with_suffix('.json').exists():raise FileExistsError('DATA_EXISTS')
    arrays={};metas=[]
    for i in range(count):
        for item,meta in group(split,i,hard=variant=='hard' and hard_slot(i)):
            for k,v in item.items():arrays.setdefault(k,[]).append(v)
            metas.append(meta)
    path.parent.mkdir(parents=True,exist_ok=True)
    np.savez_compressed(path,**{k:np.stack(v) for k,v in arrays.items()})
    manifest={'format':'ambient-v2-group-split','split':split,'variant':variant,'groupCount':count,'count':len(metas),
        'completeSplit':count==SPLITS[split][1],'sampleRate':SR,'windowSamples':STEP_SAMPLES,'dt':DT,'classes':list(CLASSES),
        'sha256':hashlib.sha256(path.read_bytes()).hexdigest(),'episodes':metas}
    path.with_suffix('.json').write_text(json.dumps(manifest,indent=2)+'\n',encoding='utf8')
    return manifest

if __name__=='__main__':
    import argparse
    p=argparse.ArgumentParser();p.add_argument('split',choices=SPLITS);p.add_argument('out');p.add_argument('--variant',default='hard',choices=('ordinary','hard'));a=p.parse_args()
    m=build(a.split,a.out,a.variant);print(json.dumps({k:v for k,v in m.items() if k!='episodes'}))
