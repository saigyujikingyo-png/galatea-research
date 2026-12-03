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
SPLITS={"train":(18001,384),"dev":(28001,96),"test":(38001,144)}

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

def episode(seed, *, room="usual", return_audio=False):
    r=np.random.default_rng(seed)
    count=STEPS*STEP_SAMPLES
    t=np.arange(count,dtype=np.float64)/SR
    phase=r.uniform(0,2*np.pi,4)
    f=r.uniform(85,155)
    motor=np.sin(2*np.pi*f*t+phase[0])+.45*np.sin(2*np.pi*2*f*t)+.2*np.sin(2*np.pi*4*f*t)
    noise=r.standard_normal(count)
    freq=np.fft.rfftfreq(count,1/SR)
    hiss=np.fft.irfft(np.fft.rfft(noise)/np.sqrt(1+(freq/r.uniform(1800,4500))**2),n=count)
    f=r.uniform(1700,2600)
    chirp=np.sin(2*np.pi*f*t+3*np.sin(2*np.pi*r.uniform(.6,1.5)*t)+phase[2])*(.7+.3*np.sin(2*np.pi*3*t)**2)
    f=r.uniform(550,850)
    ring=np.sin(2*np.pi*f*t+phase[3])+.38*np.sin(2*np.pi*1.49*f*t)+.2*np.sin(2*np.pi*2.01*f*t)
    source=np.stack((motor,hiss,chirp,ring)).astype(np.float32)
    source/=np.sqrt(np.mean(source**2,axis=-1,keepdims=True)+1e-12)
    present=r.random(C)<.75
    if seed%12==0:present[:]=False
    elif not present.any():present[r.integers(C)]=True
    levels=r.uniform(-53,-35,(C,1))+np.zeros((C,STEPS))
    passive=np.zeros((STEPS,C),np.float32)
    ramp_class=-1
    if seed%3!=0 and present.any():
        ramp_class=int(r.choice(np.flatnonzero(present)))
        onset=int(r.integers(20,29))
        gain=float(r.uniform(10,16))
        shape=np.zeros(STEPS)
        shape[onset:onset+8]=np.linspace(0,gain,8)
        shape[onset+8:48]=gain
        shape[48:56]=np.linspace(gain,0,8)
        levels[ramp_class]+=shape
        passive[:,ramp_class]=(shape>=6).astype(np.float32)
    query=np.zeros((STEPS,C),np.float32)
    target=int(r.integers(C))
    q_start=int(r.integers(10,17));q_end=int(r.integers(37,44))
    query[q_start:q_end,target]=1
    # Active target can be absent. Intent never proves acoustic presence.
    active=query*present[None,:]
    gain=(10**(levels/20)*present[:,None]).astype(np.float32)
    source*=np.repeat(gain,STEP_SAMPLES,axis=1)
    # Stable room response, shared by all sources. Novel-room shift is reserved for adaptation tests.
    delay=int(r.integers(160,1000));echo=float(r.uniform(.06,.22))
    source[:,delay:]+=echo*source[:,:-delay].copy()
    if room=="shifted":
        filt=(.25+.75*(freq/8000)**.7).astype(np.float32)
        source=np.fft.irfft(np.fft.rfft(source,axis=-1)*filt,n=count,axis=-1).astype(np.float32)
    elif room!="usual":raise ValueError("ROOM")
    floor=(r.standard_normal(count)*10**(-73/20)).astype(np.float32)
    mix=source.sum(axis=0)+floor
    p=powers(mix)
    component=powers(np.concatenate((source,floor[None,:]),axis=0))
    ideal=(component/np.maximum(component.sum(axis=0,keepdims=True),1e-20)).transpose(1,0,2).astype(np.float32)
    valid=np.ones(STEPS,np.float32)
    if seed%7==0:
        gap=int(r.integers(44,58));valid[gap:gap+3]=0
    x=((10*np.log10(np.maximum(p,1e-12))+70)/20).astype(np.float32)
    x[valid==0]=0
    meta={"seed":int(seed),"room":room,"queryTarget":target,"queryStart":q_start,
          "queryEnd":q_end,"rampClass":ramp_class,"present":present.tolist()}
    item={"x":x,"power":p,"query":query,"valid":valid,
            "rms":(10*np.log10(np.maximum(np.mean(mix.reshape(STEPS,STEP_SAMPLES)**2,axis=1),1e-12))).astype(np.float32),
            "presence":np.broadcast_to(present.astype(np.float32),(STEPS,C)).copy(),
            "active":active.astype(np.float32),"passive":passive,
            "mask":ideal,"sourcePower":component[:C].transpose(1,0,2)}
    return (item,meta,mix.copy()) if return_audio else (item,meta)

def build(split,out, *, count=None, room="usual"):
    if split not in SPLITS:raise ValueError("SPLIT")
    start,n=SPLITS[split]
    if count is not None:n=count
    arrays={};metas=[]
    for i in range(n):
        item,meta=episode(start+i,room=room)
        for k,v in item.items():arrays.setdefault(k,[]).append(v)
        metas.append(meta)
    path=Path(out);path.parent.mkdir(parents=True,exist_ok=True)
    np.savez_compressed(path,**{k:np.stack(v) for k,v in arrays.items()})
    raw=path.read_bytes()
    manifest={"split":split,"count":n,"startSeed":start,"room":room,"dt":DT,"sampleRate":SR,
              "frontend":"Hann512/nonoverlap/8-frame causal power pool/64mel",
              "sha256":hashlib.sha256(raw).hexdigest(),"episodes":metas}
    path.with_suffix(".json").write_text(json.dumps(manifest,indent=2)+"\n",encoding="utf-8")
    return manifest

if __name__=="__main__":
    import argparse
    p=argparse.ArgumentParser();p.add_argument("split",choices=tuple(SPLITS));p.add_argument("out")
    p.add_argument("--count",type=int);a=p.parse_args()
    m=build(a.split,a.out,count=a.count);print(json.dumps({k:v for k,v in m.items() if k!="episodes"}))
