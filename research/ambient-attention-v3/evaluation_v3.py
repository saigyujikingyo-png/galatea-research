"""Explicit event opportunities, unavailable boundaries and real response misses."""
import math
import numpy as np
from config_v3 import C,CLASSES,DT

def ratio(n,d):
    return {"numerator":int(n),"denominator":int(d),"rate":float(n/d) if d else None}

def event_lags(pred,truth,valid,*,fall=False,context=None,truth_known=None):
    pred=np.asarray(pred,bool);truth=np.asarray(truth,bool);valid=np.asarray(valid,bool)
    context=np.ones_like(valid) if context is None else np.asarray(context,bool)
    known=np.ones_like(valid) if truth_known is None else np.asarray(truth_known,bool)
    if pred.shape!=truth.shape or truth.shape!=valid.shape or context.shape!=valid.shape or known.shape!=valid.shape:
        raise ValueError("EVENT_SHAPES")
    records=[];excluded=[];initial=0;n,t=truth.shape
    for i in range(n):
        wanted=~truth[i] if fall else truth[i]
        initial+=int(wanted[0])
        for start in np.flatnonzero(wanted[1:]&~wanted[:-1])+1:
            reasons=[]
            if not known[i,start-1:start+1].all():reasons.append("unknown_boundary_truth")
            if not valid[i,start-1:start+1].all():reasons.append("unobserved_boundary")
            if not context[i,start-1:start+1].all():reasons.append("boundary_context")
            stop=min(t,start+4)
            # An observed return before four windows is genuinely short; an
            # ongoing event at record end has unknown length, not a short label.
            ended=not wanted[start:stop].all()
            tail_censored=bool(stop-start<4 and not ended)
            if ended:reasons.append("short_span")
            elif tail_censored:reasons.append("right_censored_span")
            if not valid[i,start:stop].all():reasons.append("acquisition_gap")
            if not context[i,start:stop].all():reasons.append("context_ended")
            if not known[i,start:stop].all():reasons.append("unknown_truth")
            if reasons:
                excluded.append({"scene":i,"start":int(start),"reasons":reasons,
                                 "rightCensored":tail_censored});continue
            end=int(start)
            while end<t and wanted[end] and valid[i,end] and context[i,end] and known[i,end]:end+=1
            matches=~pred[i,start:end] if fall else pred[i,start:end]
            hit=np.flatnonzero(matches[:-1]&matches[1:]) if fall else np.flatnonzero(matches)
            lag=int(hit[0])+(2 if fall else 1) if len(hit) else None
            records.append({"scene":i,"start":int(start),"observedEnd":end,"lagWindows":lag,
                "miss":lag is None,"rightCensored":bool(end==t or (end<t and wanted[end]))})
    lags=[x["lagWindows"] for x in records]
    observed=[x for x in lags if x is not None]
    rank=math.ceil(.95*(len(lags)-1)) if lags else None
    ordered=sorted(lags,key=lambda x:float("inf") if x is None else x)
    p95=ordered[rank] if rank is not None else None
    reasons={r:sum(r in x["reasons"] for x in excluded) for r in sorted({r for x in excluded for r in x["reasons"]})}
    return {"opportunities":len(records),"candidateTransitions":len(records)+len(excluded),
        "initialLeftCensored":initial,"excludedEvents":len(excluded),"exclusionReasonCounts":reasons,
        "misses":sum(x is None for x in lags),
        "rightCensoredEvents":sum(x["rightCensored"] for x in records+excluded),
        "admittedRightCensoredEvents":sum(x["rightCensored"] for x in records),
        "excludedRightCensoredEvents":sum(x["rightCensored"] for x in excluded),
        "p95Windows":p95,"p95Seconds":p95*DT if p95 is not None else None,
        "p95IsMiss":bool(lags and p95 is None),
        "observedResponsesOnlyP95Windows":int(np.quantile(observed,.95,method="higher")) if observed else None,
        "deadlinePass":p95 is not None and p95<=3,"events":records,"excluded":excluded}

def longest_run(bits):
    best=run=0
    for bit in bits:
        run=run+1 if bit else 0;best=max(best,run)
    return best

def score(outputs,data,episodes):
    v=np.asarray(data["valid"],bool);truth=np.asarray(data["presence"],bool)
    q=np.asarray(data["query"],bool);ps=np.asarray(data["passive"],bool)
    known=np.asarray(data["passive_valid"],bool)
    results={}
    for c,name in enumerate(CLASSES):
        p=np.asarray(outputs["presence"])[...,c]>=.5
        a=np.asarray(outputs["active"])[...,c]>=.5
        b=np.asarray(outputs["passive"])[...,c]>=.5
        y=truth[...,c];asked=q[...,c];pt=ps[...,c];pk=known[...,c];focus=a|b
        def rate(pred,take):return ratio(np.count_nonzero(pred&take),np.count_nonzero(take))
        item={"presenceFpr":rate(p,v&~y),"presenceRecall":rate(p,v&y),
          "absentQueryFpr":rate(a,v&asked&~y),"activeRecall":rate(a,v&asked&y),
          "passiveFpr":rate(b,v&pk&~pt),"passiveRecall":rate(b,v&pk&pt),
          "unknownPassiveClassWindows":int((v&~pk).sum())}
        hard=np.asarray(data["hard"],bool)
        item["hardAbsentQueryFpr"]=rate(a,v&asked&~y&hard)
        item["ordinaryAbsentQueryFpr"]=rate(a,v&asked&~y&~hard)
        source=np.asarray(data["sourcePower"])[...,c,:].sum(axis=-1)
        other=np.asarray(data["sourcePower"]).sum(axis=(-1,-2))-source+np.asarray(data["residualPower"]).sum(axis=-1)
        proxy=10*np.log10(np.maximum(source,1e-30)/np.maximum(other,1e-30))
        item["isolatedComponentPowerRatioStrata"]={}
        for lo,hi in ((-float("inf"),-20),(-20,-10),(-10,0),(0,float("inf"))):
            take=v&asked&y&(proxy>=lo)&(proxy<hi)
            item["isolatedComponentPowerRatioStrata"][f"{lo}:{hi}"]=rate(a,take)
        item["activeOnset"]=event_lags(a,asked&y,v)
        item["passiveRise"]=event_lags(b,pt,v,truth_known=pk)
        item["presenceDisappearance"]=event_lags(p,y,v,fall=True)
        item["focusRelease"]=event_lags(focus,y,v,fall=True,context=asked)
        runs=[]
        for i,m in enumerate(episodes):
            if m["target"]==c and not m["targetPresent"] and m["queryOn"]:
                runs.append(longest_run(focus[i]&v[i]&asked[i]&~y[i]))
        item["longFalseFocus"]={**ratio(sum(x>=4 for x in runs),len(runs)),"runLengths":runs}
        results[name]=item
    return {"scope":"train/dev mechanism diagnostics, not heldout acceptance","classes":results}
