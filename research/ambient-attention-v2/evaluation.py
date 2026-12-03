"""Classwise, opportunity-conditioned scoring. No fitting or threshold selection."""
import numpy as np
from data import C,CLASSES,DT,STEPS
THRESHOLD=.5


def ratio(num,den):
    return {'numerator':int(num),'denominator':int(den),'rate':float(num/den) if den else None}


def group_ci(numerator,denominator,group_ids,seed=91017):
    groups=np.unique(group_ids);n=np.array([numerator[group_ids==g].sum() for g in groups]);d=np.array([denominator[group_ids==g].sum() for g in groups])
    rng=np.random.default_rng(seed);idx=rng.integers(len(groups),size=(1000,len(groups)))
    ns=n[idx].sum(axis=1);ds=d[idx].sum(axis=1);rates=ns[ds>0]/ds[ds>0]
    return [float(x) for x in np.quantile(rates,[.025,.975])] if len(rates) else None


def counted(pred,selection,groups):
    n=(pred&selection).sum(axis=1);d=selection.sum(axis=1)
    return {**ratio(n.sum(),d.sum()),'baseGroupBootstrap95':group_ci(n,d,groups)}


def longest_run(bits):
    best=current=0
    for b in bits:
        current=current+1 if b else 0;best=max(best,current)
    return best


def event_lags(pred,truth,valid,groups,*,fall=False):
    """Events need four valid target windows. Misses=65; no bridging gaps.

    Onset latency includes the first 256ms acquisition window. Falling latency
    includes both confirming below-threshold windows after an actual fall.
    The first two known-quiet fixture windows are not an onset observation.
    """
    lags=[];ids=[];misses=0;excluded=0
    for i in range(len(truth)):
        wanted=~truth[i] if fall else truth[i]
        starts=np.flatnonzero(wanted[1:]&~wanted[:-1]&valid[i,1:]&valid[i,:-1])+1
        for start in starts:
            if start+4>STEPS or not np.all(valid[i,start:start+4]&wanted[start:start+4]):
                excluded+=1;continue
            end=start
            while end<STEPS and valid[i,end] and wanted[end]:end+=1
            matches=~pred[i,start:end] if fall else pred[i,start:end]
            if fall:
                hits=np.flatnonzero(matches[:-1]&matches[1:])
            else:hits=np.flatnonzero(matches)
            lag=int(hits[0])+(2 if fall else 1) if len(hits) else STEPS+1
            lags.append(lag);ids.append(int(groups[i]));misses+=not len(hits)
    return {'opportunities':len(lags),'excludedShortOrGap':excluded,'misses':int(misses),'p95Windows':int(np.quantile(lags,.95,method='higher')) if lags else None,
            'p95Seconds':float(np.quantile(lags,.95,method='higher')*DT) if lags else None,'lags':lags,'baseGroups':ids}


def score_arrays(outputs,data,episodes):
    valid=data['valid'].astype(bool);presence=data['presence'].astype(bool);query=data['query'].astype(bool)
    passive=data['passive'].astype(bool);groups=np.array([m['group'] for m in episodes]);focus=np.maximum(outputs['active'],outputs['passive'])>=THRESHOLD
    results={}
    for c,name in enumerate(CLASSES):
        p=outputs['presence'][...,c];a=outputs['active'][...,c]>=THRESHOLD;ps=outputs['passive'][...,c]>=THRESHOLD
        v=valid;true=presence[...,c];q=query[...,c];target=passive[...,c]
        absent_request=v&q&~true;present_request=v&q&true
        long_n=long_d=0;durations=[];long_num=[];long_den=[];long_groups=[]
        for i,m in enumerate(episodes):
            if m['target']==c and not m['targetPresent'] and m['queryOn']:
                run=longest_run(focus[i,:,c]&absent_request[i]);durations.append(run)
                long_n+=run>=4;long_d+=1;long_num.append(int(run>=4));long_den.append(1);long_groups.append(m['group'])
        selected=np.clip(p[v],1e-6,1-1e-6);labels=true[v].astype(float)
        stable=v&true&~target;absent=v&~true
        rise=event_lags(ps,target,v,groups)
        active=event_lags(a,q&true,v,groups)
        # Presence falling measures actual disappearance even if query has ended.
        disappear=event_lags(p>=THRESHOLD,true,v,groups,fall=True)
        # Consumer release is measured only where the explicit query remains on.
        release=event_lags(focus[...,c],true,v&q,groups,fall=True)
        bins=[]
        for b in range(10):
            take=(selected>=b/10)&(selected<(b+1)/10 if b<9 else selected<=1)
            bins.append({'count':int(take.sum()),'meanPrediction':float(selected[take].mean()) if take.any() else None,'observedRate':float(labels[take].mean()) if take.any() else None})
        item={'presenceFpr':counted(p>=THRESHOLD,absent,groups),'presenceRecall':counted(p>=THRESHOLD,v&true,groups),
            'absentQueryFpr':counted(a,absent_request,groups),'activeRecall':counted(a,present_request,groups),
            'passiveRecall':counted(ps,v&target,groups),'passiveFpr':counted(ps,v&~target,groups),
            'passiveAbsentFpr':counted(ps,absent,groups),'passiveStableFpr':counted(ps,stable,groups),
            'longFalseFocus':{**ratio(long_n,long_d),'maxWindows':max(durations,default=0),'runLengths':durations,
                'baseGroupBootstrap95':group_ci(np.array(long_num),np.array(long_den),np.array(long_groups)) if long_groups else None},
            'activeOnset':active,'passiveRise':rise,'presenceDisappearance':disappear,'focusRelease':release,
            'brier':float(np.mean((selected-labels)**2)),'nll':float(-np.mean(labels*np.log(selected)+(1-labels)*np.log1p(-selected))),'reliability':bins}
        strata={}
        source=data['sourcePower'][...,c,:].sum(axis=-1);other=np.maximum(data['sourcePower'].sum(axis=(2,3))-source,0)
        snr=10*np.log10(np.maximum(source,1e-20)/np.maximum(other,1e-20))
        # Other modeled sources only; label this SIR, not physical SNR against residual.
        for low,high in ((-200,-6),(-6,0),(0,6),(6,200)):
            sel=present_request&(snr>=low)&(snr<high)
            strata[f'sourceInterferenceDb[{low},{high})']=counted(a,sel,groups)
        item['activeRecallStrata']=strata
        transition=np.zeros_like(v)
        for i,m in enumerate(episodes):
            if m['target']==c and m['targetPresent']:
                transition[i,m['onset']]=True;transition[i,m['offset']]=True
        item['transitionPresenceRecall']=counted(p>=THRESHOLD,v&true&transition,groups)
        item['nontransitionPresenceRecall']=counted(p>=THRESHOLD,v&true&~transition,groups)
        gates={'presenceFpr':item['presenceFpr']['rate'] is not None and item['presenceFpr']['rate']<=.10,
            'absentQueryFpr':item['absentQueryFpr']['rate'] is not None and item['absentQueryFpr']['rate']<=.10,
            'activeRecall':item['activeRecall']['rate'] is not None and item['activeRecall']['rate']>=.85,
            'passiveRecall':item['passiveRecall']['rate'] is not None and item['passiveRecall']['rate']>=.75,
            'passiveFpr':item['passiveFpr']['rate'] is not None and item['passiveFpr']['rate']<=.10,
            'longFalseFocus':long_d>0 and long_n/long_d<=.10}
        for key in ('activeOnset','passiveRise','presenceDisappearance','focusRelease'):
            gates[key]=item[key]['p95Windows'] is not None and item[key]['p95Windows']<=3
        item['gates']=gates;item['quality']='PASS' if all(gates.values()) else 'FAIL';results[name]=item
    return {'classes':results,'quality':'PASS' if all(v['quality']=='PASS' for v in results.values()) else 'FAIL',
            'threshold':THRESHOLD,'groups':len(np.unique(groups)),'scenes':len(episodes)}
