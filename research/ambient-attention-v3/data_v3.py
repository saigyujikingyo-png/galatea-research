"""New train/dev only. Counterfactual PCM shares gain and independent random streams."""
import hashlib,json
from pathlib import Path
import numpy as np
from config_v3 import CONTRACT,CONTRACT_SHA,SR,WINDOW,STEPS,C,CLASSES,D,SPLITS
from frontend_v3 import extract,powers

def rng(seed,stream,source=0):
    return np.random.default_rng(np.random.SeedSequence([D["versionSeed"],seed,stream,source]))

def hard_slot(i):
    return i%4==(i//4)%4

def room(x,delay,echo):
    y=x.copy()
    y[...,delay:]+=echo*x[...,:-delay]
    y[...,2*delay:]+=(echo*.35)*x[...,:-2*delay]
    return y

def events(seed,c,n):
    r=rng(seed,20,c);result=[]
    count=int(r.integers(*D["eventCount"]))
    start=int(r.integers(*D["firstStartWindows"]))*WINDOW+int(r.integers(WINDOW))
    for _ in range(count):
        if start>=n:break
        duration=int(r.integers(*D["durationWindows"]))*WINDOW
        end=min(start+duration,n)
        ramp=bool(r.random()<D["rampProbability"]);rise=float(r.uniform(*D["riseDb"]))
        result.append({"start":start,"end":end,"nominalEnd":start+duration,"ramp":ramp,"riseDb":rise})
        start+=duration+int(r.integers(*D["gapWindows"]))*WINDOW+int(r.integers(WINDOW))
    return result

def texture(seed,c,n):
    r=rng(seed,10,c);t=np.arange(n)/SR;phase=float(r.uniform(0,2*np.pi))
    noise=rng(seed,11,c).standard_normal(n)
    if c==0:
        f=float(r.uniform(85,155));x=(np.sin(2*np.pi*f*t+phase)+.45*np.sin(4*np.pi*f*t)+.2*np.sin(8*np.pi*f*t))/np.sqrt(.5*(1+.45**2+.2**2))
        hard=(np.sin(2*np.pi*f*t)+.45*np.sin(2*np.pi*2.7*f*t)+.2*np.sin(2*np.pi*4.7*f*t))/np.sqrt(.5*(1+.45**2+.2**2))
    elif c==1:
        alpha=float(r.uniform(.4,.8));k=np.array([1,alpha,alpha**2]);k/=np.sqrt((k*k).sum())
        x=np.convolve(noise,k,mode="full")[:n]
        z=rng(seed,31,c).standard_normal(n);hard=np.convolve(z,np.array([1,-alpha])/np.sqrt(1+alpha**2),mode="full")[:n]
    elif c==2:
        f=float(r.uniform(1700,2600));fm=float(r.uniform(.6,1.5))
        x=np.sin(2*np.pi*f*t+3*np.sin(2*np.pi*fm*t)+phase)*(.7+.3*np.sin(6*np.pi*t)**2)/np.sqrt(.5*(.85**2+.15**2/2))
        hard=np.sqrt(2)*np.sin(2*np.pi*f*t+phase)
    else:
        f=float(r.uniform(550,850));norm=np.sqrt(.5*(1+.38**2+.2**2))
        x=(np.sin(2*np.pi*f*t+phase)+.38*np.sin(2*np.pi*1.49*f*t)+.2*np.sin(2*np.pi*2.01*f*t))/norm
        hard=(np.sin(2*np.pi*f*t)+.38*np.sin(4*np.pi*f*t)+.2*np.sin(6*np.pi*f*t))/norm
    return x.astype(np.float32),hard.astype(np.float32)

def source_track(seed,c,n):
    wave,hard=texture(seed,c,n);env=np.zeros(n,np.float32)
    base=float(rng(seed,12,c).uniform(*D["sourceDb"]));schedule=events(seed,c,n)
    for event in schedule:
        length=event["end"]-event["start"];full=event["nominalEnd"]-event["start"]
        rel=np.arange(length);db=np.zeros(length)
        if event["ramp"]:
            a=D["rampStableWindows"]*WINDOW;b=a+D["rampUpWindows"]*WINDOW
            down=full-D["rampDownWindows"]*WINDOW
            db=np.where(rel<a,0,np.where(rel<b,event["riseDb"]*(rel-a)/(b-a),
               np.where(rel<down,event["riseDb"],event["riseDb"]*(full-rel)/(full-down))))
        env[event["start"]:event["end"]]=(10**((base+db)/20)).astype(np.float32)
    return wave*env,hard,schedule

def passive_labels(wet,schedule,delay):
    energy=np.mean(wet.reshape(STEPS,WINDOW)**2,axis=-1)
    truth=np.zeros(STEPS,np.float32);available=np.ones(STEPS,np.float32)
    starts=np.arange(STEPS)*WINDOW;ends=starts+WINDOW
    for event in schedule:
        if not event["ramp"]:continue
        rise_start=event["start"]+D["rampStableWindows"]*WINDOW
        if rise_start>=event["end"]:continue
        stable=(starts>=event["start"]+2*delay)&(ends<=rise_start)
        take=(ends>rise_start)&(starts<event["end"]+2*delay)
        baseline=float(np.median(energy[stable])) if stable.any() else 0
        if baseline<=0:
            available[take]=0
        else:
            truth[take]=((10*np.log10(np.maximum(energy[take],1e-30)/baseline)>=6)&(energy[take]>0)).astype(np.float32)
    return truth,available

def query_schedule(seed,target):
    r=rng(seed,40);q=np.zeros((STEPS,C),np.float32);intervals=[]
    start=int(r.integers(*D["queryFirstWindows"]))*WINDOW+int(r.integers(WINDOW))
    for _ in range(int(r.integers(*D["queryCount"]))):
        if start>=STEPS*WINDOW:break
        duration=int(r.integers(*D["queryDurationWindows"]))*WINDOW;end=min(STEPS*WINDOW,start+duration)
        intervals.append([start,end])
        # Query is the explicit selection at this window's publishing boundary.
        times=(np.arange(STEPS)+1)*WINDOW-1
        q[(times>=start)&(times<end),target]=1
        start+=duration+int(r.integers(*D["queryGapWindows"]))*WINDOW+int(r.integers(WINDOW))
    return q,intervals

def group(split,index,return_audio=False):
    if split not in SPLITS:raise ValueError("TRAIN_DEV_ONLY")
    start,count=SPLITS[split]
    if type(index) is not int or not 0<=index<count:raise ValueError("GROUP_INDEX")
    seed=start+index;n=STEPS*WINDOW;target=index%C;hard=hard_slot(index)
    gain=float(10**(rng(seed,1).uniform(*D["gainDb"])/20))
    rr=rng(seed,2);delay=int(rr.integers(*D["roomDelaySamples"]));echo=float(rr.uniform(*D["roomEcho"]))
    dry=[];schedules=[];target_hard=None
    for c in range(C):
        track,h,schedule=source_track(seed,c,n);dry.append(track);schedules.append(schedule)
        if c==target:target_hard=h
    source=room(np.stack(dry),delay,echo)*np.float32(gain)
    dr=rng(seed,30);distractor=target_hard if hard else dr.standard_normal(n).astype(np.float32)
    distractor=distractor*np.float32(10**(rng(seed,32).uniform(*D["distractorDb"])/20))
    floor=(rng(seed,33).standard_normal(n)*10**(rng(seed,34).uniform(*D["floorDb"])/20)).astype(np.float32)
    residual=(room(distractor,delay,echo)+floor)*np.float32(gain)
    valid=np.ones(STEPS,np.float32);gap=None
    if index%D["acquisitionGapEvery"]==0:
        gr=rng(seed,41);a=int(gr.integers(*D["gapStartWindows"]));b=min(STEPS,a+int(gr.integers(*D["gapDurationWindows"])))
        valid[a:b]=0;gap=[a,b]
    query,intervals=query_schedule(seed,target)
    variants=[]
    for retained in (False,True):
        components=source.copy()
        if not retained:components[target]=0
        pcm=(components.sum(axis=0)+residual).astype(np.float32)
        f=extract(pcm,valid)
        component=powers(np.concatenate((components,residual[None]),axis=0))
        energy=np.mean(components.reshape(C,STEPS,WINDOW)**2,axis=-1).T
        presence=(energy>0).astype(np.float32);passive=[];pv=[]
        for c in range(C):
            y,available=passive_labels(components[c],schedules[c],delay) if retained or c!=target else (np.zeros(STEPS,np.float32),np.ones(STEPS,np.float32))
            passive.append(y);pv.append(available)
        passive=np.stack(passive,axis=-1);pv=np.stack(pv,axis=-1)
        mask=(component/np.maximum(component.sum(axis=0,keepdims=True),1e-20)).transpose(1,0,2).astype(np.float32)
        for asked in (False,True):
            q=query.copy() if asked else np.zeros_like(query)
            item={**f,"valid":valid.copy(),"query":q,"presence":presence,"active":q*presence,
              "passive":passive,"passive_valid":pv,"mask":mask,"sourcePower":component[:C].transpose(1,0,2),
              "residualPower":component[C],"hard":np.full(STEPS,float(hard),np.float32)}
            meta={"group":index,"seed":seed,"split":split,"target":target,"targetPresent":retained,
              "queryOn":asked,"hard":hard,"gain":gain,"events":schedules,"queryIntervals":intervals,
              "gap":gap,"pcmSha256":hashlib.sha256(pcm.astype("<f4").tobytes()).hexdigest()}
            variants.append((item,meta,pcm) if return_audio else (item,meta))
    return variants

def build(split,out,groups=None):
    if split not in SPLITS:raise ValueError("TRAIN_DEV_ONLY")
    count=SPLITS[split][1] if groups is None else groups
    if type(count) is not int or not 0<count<=SPLITS[split][1]:raise ValueError("GROUP_COUNT")
    path=Path(out);mp=path.with_suffix(".json")
    if path.exists() or mp.exists():raise FileExistsError("DATA_EXISTS")
    arrays={};episodes=[]
    for i in range(count):
        for data,meta in group(split,i):
            for k,v in data.items():arrays.setdefault(k,[]).append(v)
            episodes.append(meta)
    path.parent.mkdir(parents=True,exist_ok=True)
    with path.open("xb") as f:np.savez_compressed(f,**{k:np.stack(v) for k,v in arrays.items()})
    manifest={"format":"ambient-v3-train-dev","contractSha256":CONTRACT_SHA,"split":split,
      "groups":count,"completeSplit":count==SPLITS[split][1],"episodes":episodes,"sha256":sha(path)}
    with mp.open("x",encoding="utf8") as f:json.dump(manifest,f,indent=2)
    return manifest

def sha(path):
    h=hashlib.sha256()
    with Path(path).open("rb") as f:
        for chunk in iter(lambda:f.read(1024*1024),b""):h.update(chunk)
    return h.hexdigest()
