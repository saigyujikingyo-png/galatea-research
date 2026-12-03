"""Causal fixed frontends; no signal-dependent episode normalization."""
import numpy as np
from config_v3 import SR,FFT,FRAMES,WINDOW,BINS,CONTRACT

def mel_matrix():
    hz=np.arange(FFT//2+1)*SR/FFT
    mel=lambda x:2595*np.log10(1+x/700)
    inv=lambda x:700*(10**(x/2595)-1)
    edges=inv(np.linspace(mel(40),mel(7900),BINS+2))
    weights=np.zeros((BINS,len(hz)),np.float32)
    for i,(lo,mid,hi) in enumerate(zip(edges,edges[1:],edges[2:])):
        weights[i]=np.maximum(0,np.minimum((hz-lo)/(mid-lo),(hi-hz)/(hi-mid)))
        weights[i]/=max(weights[i].sum(),1e-8)
    return weights

MEL=mel_matrix();HANN=np.hanning(FFT).astype(np.float32)
NORM=float(FFT*(HANN**2).sum())
LONG=CONTRACT["longSamples"];LONG_HANN=np.hanning(LONG).astype(np.float32)
LONG_NORM=float(LONG*(LONG_HANN**2).sum())
FINE_INDEX=np.concatenate([np.arange(a,b) for a,b in CONTRACT["fineBinRanges"]])
FINE_BINS=len(FINE_INDEX)

def log_features(power):
    return ((10*np.log10(np.maximum(power,1e-12))+70)/20).astype(np.float32)

def short_powers(pcm):
    x=np.asarray(pcm,np.float32)
    if x.shape[-1]%WINDOW:raise ValueError("INCOMPLETE_WINDOW")
    f=x.reshape(*x.shape[:-1],-1,FRAMES,FFT)
    s=np.fft.rfft(f*HANN,axis=-1)
    power=(s.real*s.real+s.imag*s.imag)/NORM
    power[...,1:-1]*=2
    return power

def powers(pcm):
    # Identical operation order to frozen v2 coarse frontend.
    return (short_powers(pcm).mean(axis=-2)@MEL.T).astype(np.float32)

def short_features(pcm):
    return log_features(short_powers(pcm)@MEL.T)

def fine_features(pcm):
    x=np.asarray(pcm,np.float32)
    if x.shape[-1]!=LONG:raise ValueError("LONG_HISTORY")
    s=np.fft.rfft(x*LONG_HANN,axis=-1)
    power=(s.real*s.real+s.imag*s.imag)/LONG_NORM
    power[...,1:-1]*=2
    return log_features(power[...,FINE_INDEX])

class Frontend:
    def __init__(self):
        self.previous=None

    def push(self,pcm,valid=True):
        x=np.asarray(pcm,np.float32)
        if x.shape!=(WINDOW,) or not np.isfinite(x).all():raise ValueError("PCM_WINDOW")
        if type(valid) is not bool:raise ValueError("VALID")
        if not valid:
            self.previous=None
            return {"x":np.zeros(BINS,np.float32),"short":np.zeros((FRAMES,BINS),np.float32),
                    "fine":np.zeros(FINE_BINS,np.float32),"fine_valid":np.float32(0),
                    "power":np.zeros(BINS,np.float32),"rms":np.float32(-120)}
        power=powers(x)[0]
        fine=np.zeros(FINE_BINS,np.float32) if self.previous is None else fine_features(np.concatenate((self.previous,x)))
        available=self.previous is not None;self.previous=x.copy()
        return {"x":log_features(power),"short":short_features(x)[0],"fine":fine,
                "fine_valid":np.float32(available),"power":power,
                "rms":np.float32(10*np.log10(max(float(np.mean(x*x)),1e-12)))}

def extract(pcm,valid):
    x=np.asarray(pcm,np.float32);v=np.asarray(valid)
    if x.ndim!=1 or len(x)!=len(v)*WINDOW or not np.isfinite(x).all():raise ValueError("PCM_EPISODE")
    if not np.isin(v,[0,1]).all():raise ValueError("VALID")
    raw=powers(x);short=short_features(x);coarse=log_features(raw)
    fine=np.zeros((len(v),FINE_BINS),np.float32);fv=np.zeros(len(v),np.float32)
    windows=x.reshape(-1,WINDOW)
    for i in range(1,len(v)):
        if v[i] and v[i-1]:
            fine[i]=fine_features(x[(i-1)*WINDOW:(i+1)*WINDOW]);fv[i]=1
    # Acquisition gaps are unknown observations, not synthetic numerical silence.
    raw=raw.copy();raw[v==0]=0;coarse[v==0]=0;short[v==0]=0
    rms=(10*np.log10(np.maximum(np.mean(windows*windows,axis=-1),1e-12))).astype(np.float32)
    rms[v==0]=-120
    return {"x":coarse,"short":short,"fine":fine,"fine_valid":fv,"power":raw,"rms":rms}
