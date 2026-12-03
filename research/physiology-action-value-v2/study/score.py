"""Separate read-only heldout scoring. No forward, optimizer or trajectory generation."""
from __future__ import annotations
import argparse
import importlib.util
import math
import random
from pathlib import Path
import statistics
import sys
HERE=Path(__file__).resolve().parent
spec=importlib.util.spec_from_file_location('_physiology_study_score_prepare',HERE/'prepare.py')
P=importlib.util.module_from_spec(spec);sys.modules[spec.name]=P;spec.loader.exec_module(P)
require,keys=P.require,P.keys

def read_pin(root,pin):
    keys(pin,('path','sha256'));path=P.safe(root,pin['path'])
    require(P.sha256(path)==P.A.digest(pin['sha256']),'INPUT_HASH');return path,P.strict_json(path)

def episode_metrics(row):
    scene,derived=row['scene'],row['derived'];events=derived['goalTerminals']
    require(scene['spec']['mode']=='own' and scene['anchor']['execution']=='confirmed','OWN_EXECUTION')
    require(derived['physiology'] is not None and derived['continuation'] is not None and all(e['status'] in ('achieved','not-achieved') for e in events),'UNKNOWN_EPISODE')
    achieved=[float(e['status']=='achieved') for e in events]
    urgent=[float(e['status']=='achieved') for e in events if e['task']['kind']=='urgent']
    recovery=[float(e['status']=='achieved') for e in events if e['task']['kind']=='recovery']
    require(len(recovery)==3 and len(urgent)==int(scene['spec']['urgent']),'TASK_DENOMINATOR')
    cost=-derived['physiology'];success=statistics.fmean(achieved)
    return {'sceneId':scene['sceneId'],'familyId':scene['familyId'],'highF':scene['spec']['fatigue']==.8,
        'success':success,'cost':cost,'net':success-cost,'urgent':urgent[0] if urgent else None,
        'recovery':statistics.fmean(recovery),'taskCount':len(events),'achieved':sum(achieved)}

def aggregate(rows):
    families={r['familyId'] for r in rows};require(len(rows)==64 and len(families)==8,'OWN_COUNTS')
    by=[]
    for family in sorted(families):
        rs=[r for r in rows if r['familyId']==family];require(len(rs)==8,'FAMILY_VARIANTS')
        urgent=[r['urgent'] for r in rs if r['urgent'] is not None]
        recovery=[r['recovery'] for r in rs if r['highF']]
        require(len(urgent)==len(recovery)==4,'STRATUM_DENOMINATOR')
        by.append({'familyId':family,**{k:statistics.fmean(r[k] for r in rs) for k in ('success','cost','net')},
                   'urgent':statistics.fmean(urgent),'highFRecovery':statistics.fmean(recovery)})
    return {'episodes':64,'families':8,**{k:statistics.fmean(r[k] for r in by) for k in ('success','cost','net','urgent','highFRecovery')},
            'byFamily':by,'scheduledTasks':sum(r['taskCount'] for r in rows),'achievedTasks':sum(r['achieved'] for r in rows)}

def gates(values):
    p=values['full-typed'];b=values['zero-collapsed']
    delta={k:p[k]-b[k] for k in ('net','success','urgent','highFRecovery')}
    ratio=p['cost']/b['cost'] if b['cost']>0 else None
    factors={arm:p['net']-values[arm]['net'] for arm in ('zero-typed','full-collapsed')}
    checks={'netGain':delta['net']>=.02,'taskNoHarm':delta['success']>=-.02 and delta['urgent']>=-.02,
            'usefulRecovery':ratio is not None and ratio<=.95 and delta['highFRecovery']>=.05,
            'factorContribution':all(v>0 for v in factors.values())}
    return {'status':'PASS' if all(checks.values()) else 'FAIL','checks':checks,'primaryDeltas':delta,
            'costRatio':ratio,'factorNetDeltas':factors}

BOOTSTRAP_REPLICATES=10000
BOOTSTRAP_SEED=72019

def percentile(values,q):
    values=sorted(values);position=(len(values)-1)*q;lo=math.floor(position);hi=math.ceil(position)
    return values[lo]+(values[hi]-values[lo])*(position-lo)

def paired_uncertainty(values):
    """Resample entire matched parameter families; no point/episode pseudoreplication."""
    primary={r['familyId']:r for r in values['full-typed']['byFamily']};result={}
    for arm in ('zero-collapsed','zero-typed','full-collapsed'):
        baseline={r['familyId']:r for r in values[arm]['byFamily']}
        require(set(primary)==set(baseline) and len(primary)==8,'PAIRED_FAMILIES')
        families=sorted(primary);rng=random.Random(BOOTSTRAP_SEED)
        metrics=('net','success','cost','urgent','highFRecovery');draws={k:[] for k in metrics};ratios=[]
        for _ in range(BOOTSTRAP_REPLICATES):
            sample=[families[rng.randrange(len(families))] for _ in families]
            for metric in metrics:draws[metric].append(statistics.fmean(primary[f][metric]-baseline[f][metric] for f in sample))
            denominator=statistics.fmean(baseline[f]['cost'] for f in sample)
            if denominator>0:ratios.append(statistics.fmean(primary[f]['cost'] for f in sample)/denominator)
        result[arm]={'families':8,'pairedDifferences':{k:{'mean':statistics.fmean(primary[f][k]-baseline[f][k] for f in families),
              'percentile95':[percentile(v,.025),percentile(v,.975)]} for k,v in draws.items()},
            'costRatioPercentile95':[percentile(ratios,.025),percentile(ratios,.975)] if ratios else None,
            'knownRatioReplicates':len(ratios)}
    return {'method':'paired-family-percentile','replicates':BOOTSTRAP_REPLICATES,'seed':BOOTSTRAP_SEED,
            'selectionUsed':False,'gateUsed':False,'comparisons':result}

def ranks(predicted,observed):
    """Fixed four-candidate ranks; exact ties count as ties, never wins."""
    require(set(predicted)==set(observed)==set(P.SUPPORTED),'RANK_OPTIONS')
    for value in (*predicted.values(),*observed.values()):P.number(value,-1,1)
    pairs=[]
    for i,left in enumerate(P.SUPPORTED):
        for right in P.SUPPORTED[i+1:]:
            a=predicted[left]-predicted[right];b=observed[left]-observed[right]
            pairs.append({'left':left,'right':right,'predictedSign':(a>0)-(a<0),'observedSign':(b>0)-(b<0)})
    first=max(P.SUPPORTED,key=lambda o:predicted[o]);best=max(observed.values())
    return {'pairs':pairs,'pairCount':6,'signMatches':sum(p['predictedSign']==p['observedSign'] for p in pairs),
        'strictObservedPairs':sum(p['observedSign']!=0 for p in pairs),'firstArgmax':first,
        'firstArgmaxRegret':best-observed[first],
        'predictedRanks':{o:1+sum(predicted[other]>predicted[o] for other in P.SUPPORTED) for o in P.SUPPORTED},
        'observedRanks':{o:1+sum(observed[other]>observed[o] for other in P.SUPPORTED) for o in P.SUPPORTED}}


def owner_report(scene,raw):
    snapshots=raw['ownerSnapshots'];start=scene['anchorMs'];end=scene['endMs'];episodes={};seconds={}
    previous=None
    for row in snapshots:
        view=row['snapshot'];at=P.number(view['physiology']['atMs'],scene['startMs'],end)
        state=view['physiology']['v2']['state']
        require(state in ('AWAKE','ENTERING','ASLEEP','WAKING'),'PHYSIOLOGY_STATE')
        if previous is not None:
            require(at>=previous[0],'OWNER_TIME')
            duration=max(0,min(at,end)-max(previous[0],start))/1000
            seconds[previous[1]]=seconds.get(previous[1],0)+duration
        previous=(at,state)
        for key in ('episode','lastEpisode'):
            episode=view['v2'][key]
            if episode is not None and start<=episode['enteredAtMs']<=end:
                identity=P.A.identifier(episode['id']);cause=episode['cause']
                require(cause in ('SUBJECT_INTENT','PHYSIOLOGICAL_PRESSURE'),'SLEEP_CAUSE')
                if identity in episodes:require(episodes[identity]['cause']==cause and episodes[identity]['enteredAtMs']==episode['enteredAtMs'],'SLEEP_EPISODE_BINDING')
                episodes[identity]=episode
    require(previous is not None and previous[0]==end and abs(sum(seconds.values())-(end-start)/1000)<1e-8,'OWNER_SNAPSHOT_COVERAGE')
    intervals=raw.get('activityIntervals');require(isinstance(intervals,list),'ACTIVITY_INTERVALS');at=scene['startMs'];area=0.0;occupied=0.0
    for row in intervals:
        P.keys(row,('fromMs','toMs','activityDuty'));require(row['fromMs']==at,'ACTIVITY_COVERAGE')
        stop=P.number(row['toMs'],at,end);require(stop>at,'ACTIVITY_DURATION');duty=P.number(row['activityDuty'],0,1)
        duration=max(0,stop-max(at,start))/1000;area+=duty*duration;occupied+=duration if duty>0 else 0;at=stop
    require(at==end,'ACTIVITY_COVERAGE')
    return {'sleepEpisodes':len(episodes),'subjectIntentEpisodes':sum(e['cause']=='SUBJECT_INTENT' for e in episodes.values()),
            'forcedEpisodes':sum(e['cause']=='PHYSIOLOGICAL_PRESSURE' for e in episodes.values()),
            'ownerSnapshotLeftHoldSeconds':seconds,'observedActivityDutySeconds':area,
            'observedNonzeroDutySeconds':occupied,'episodes':list(episodes.values())}


def native_consumer(scene,scene_path,bundle):
    pin=scene['evidence']['native'];path=P.safe(scene_path.parent,pin['path'])
    require(P.sha256(path)==pin['sha256'],'NATIVE_HASH');raw=P.strict_json(path)
    require(raw.get('schemaVersion')=='physiology-study-native-v1' and raw.get('source')=='CONTROLLED_SYNTHETIC_NATIVE_MODULES','NATIVE_KIND')
    calls=raw.get('calls');require(isinstance(calls,list) and 1<=len(calls)<=20,'ROOT_CALL_COUNT')
    require(calls[0]['recordRef']==scene['anchor']['traceRef'],'ANCHOR_TRACE')
    decisions=[];clipping={'candidates':0,'clipped':0,'maxAbsoluteUnclipped':0.0}
    for call in calls:
        diagnostic=call['result'].get('observation',{}).get('diagnostic',{})
        require(diagnostic.get('status')=='AVAILABLE','NATIVE_DIAGNOSTIC')
        trace=diagnostic.get('decision');require(isinstance(trace,dict),'DECISION_TRACE')
        q=trace.get('actionValueV2');require(isinstance(q,dict) and q.get('source')=='learned-candidate-value'
            and q['weightsSha256']==bundle['value']['weightsSha256'] and q['values'] is not None,'NATIVE_VALUE_CONSUMPTION')
        require(q['asOfMs']==call['atMs'] and q['goal']==call['goal'] and q['candidates']==call['candidates'],'NATIVE_SAME_CAPTURE')
        affect=trace.get('affect');require(isinstance(affect,dict) and affect['weightsSha256']==bundle['backbone']['weightsSha256']
                and affect.get('usePredictedModulation') is False,'NATIVE_BACKBONE')
        require(all(trace['modulation'][k]==.5 for k in ('explorationTemperature','proactiveThreshold','restBias','verbosity','riskAversion')),'NON_NEUTRAL_MODULATION')
        choice=call['result']['option'];require(trace['mask'][choice] is True,'SELECTED_MASK')
        values=q['values'];require('continuation' in values,'NATIVE_CONTINUATION_MISSING')
        for candidate in call['candidates']:
            option=candidate['option'];parts=[0.0 if values['task'] is None else values['task'][option],
                values['physiology'][option],values['continuation'][option]]
            for part in parts:P.number(part,-1,1)
            total=sum(parts);combined=P.number(values['combined'][option],-1,1)
            require(math.isclose(combined,max(-1,min(1,total)),abs_tol=1e-12,rel_tol=0),'NATIVE_COMPONENT_COMBINATION')
            clipping['candidates']+=1;clipping['clipped']+=int(abs(total)>1)
            clipping['maxAbsoluteUnclipped']=max(clipping['maxAbsoluteUnclipped'],abs(total))
        decisions.append({'requestId':call['requestId'],'atMs':call['atMs'],'option':choice,'seed':trace['seed'],
            'task':q['values']['task'],'physiology':q['values']['physiology'],
            'continuation':q['values']['continuation'],'combined':q['values']['combined']})
    posts=raw.get('posts');require(isinstance(posts,list) and len(calls)<=len(posts)<=27,'ACTUAL_POST_COUNT')
    return {'rootCalls':len(calls),'actualCalls':len(posts),'readChildCalls':len(posts)-len(calls),'decisions':decisions,'clipping':clipping,
            'owner':owner_report(scene,raw)}

def run(args):
    output=Path(args.output);output.mkdir(exist_ok=False);result={'status':'FAILED','optimizerUpdates':0,'forwardCalls':0};code=1
    try:
        require(args.open_test is True,'TEST_NOT_OPEN')
        for path,sha in ((args.evaluation,args.evaluation_sha),(args.training,args.training_sha),(args.cold,args.cold_sha)):
            require(P.sha256(path)==P.A.digest(sha),'INPUT_HASH')
        evaluation=P.strict_json(args.evaluation);training=P.strict_json(args.training);cold=P.strict_json(args.cold)
        require(evaluation['schemaVersion']=='physiology-recovery-evaluation-v1' and evaluation['testOpened'] is True
                and evaluation['trainingSha256']==args.training_sha,'EVALUATION_BINDING')
        require(training['status']=='COMPLETE' and training['actualUpdatesThisRun']==1024 and training['testOpened'] is False
                and training['continuationTaskProfile']==P.V.CONTINUATION_PROFILE,'TRAINING')
        require(cold['status']=='PASS' and cold['optimizerUpdates']==0 and cold['trainingSha256']==args.training_sha,'COLD')
        require(len(training['fits'])==len(cold['fits'])==8,'FIT_COUNT')
        source_binding={p:P.representation(P.safe(P.ROOT,p),h) for p,h in training['sourceSha256'].items()}
        require(set(P.SOURCE_PATHS)<=set(training['sourceSha256']),'TRAINING_SOURCE_CLOSURE')
        if 'sourceSha256' in cold:require(cold['sourceSha256']==training['sourceSha256'],'COLD_SOURCE')
        trained={(r['arm'],r['seed']):r for r in training['fits']};cooled={(r['arm'],r['seed']):r for r in cold['fits']}
        require(set(trained)==set(cooled)=={(a,s) for a in P.ARMS for s in P.SEEDS},'FIT_KEYS')
        root=Path(args.evaluation).resolve().parent
        reference_path,_=read_pin(root,evaluation['reference'])
        _,reference,_,_=P.load_numeric(reference_path,evaluation['reference']['sha256'],allow_test=True)
        require(not reference['train'] and not reference['dev'] and len(reference['test'])==256,'REFERENCE_COUNT')
        ref={}
        for row in reference['test']:
            s=row['scene'];require(s['spec']['mode']=='balanced' and s['anchor']['execution']=='confirmed','REFERENCE_EXECUTION')
            require(row['derived']['physiology'] is not None and row['derived']['continuation'] is not None,'REFERENCE_COVERAGE')
            key=(s['familyId'],s['spec']['pressure'],s['spec']['fatigue'],s['spec']['urgent'],s['anchor']['selected']['option'])
            require(key not in ref,'REFERENCE_DUPLICATE');ref[key]=row
        rows=[];seen=set();by_seed={s:{} for s in P.SEEDS}
        for item in evaluation['runs']:
            keys(item,('arm','seed','bundle','manifest'));key=(item['arm'],item['seed']);require(key in trained and key not in seen,'EVAL_FIT');seen.add(key)
            fit=trained[key];c=cooled[key]
            require(fit['state']=='COMPLETE' and fit['counters']['updates']==128 and fit['parameterCount']==23692
                and fit['continuationTaskProfile']==P.V.CONTINUATION_PROFILE and c['byteExact'] is True
                and c['checkpointSha256']==fit['checkpointSha256'] and c['selectedParameterSha256']==fit['selectedParameterSha256'],'COLD_FIT')
            bundle_path,bundle=read_pin(root,item['bundle']);require(item['bundle']['sha256']==fit['native']['bundleSha256']==c['bundleSha256'],'BUNDLE_BINDING')
            require(bundle['format']=='physiology-action-value-v2-bundle-v1' and (bundle['arm'],bundle['seed'])==key
                and bundle['updates']==128 and bundle['trainingManifestSha256']==training['manifestSha256']
                and bundle['sourceSha256']==training['sourceSha256'] and bundle['continuationTaskProfile']==P.V.CONTINUATION_PROFILE,'BUNDLE')
            for name in ('backbone','value'):
                pin=bundle[name]
                require(P.sha256(P.safe(bundle_path.parent,pin['manifestPath']))==pin['manifestSha256']
                    and P.sha256(P.safe(bundle_path.parent,pin['weightsPath']))==pin['weightsSha256'],'ARTIFACT_HASH')
            value_manifest=P.strict_json(P.safe(bundle_path.parent,bundle['value']['manifestPath']));P.V.validate_manifest(value_manifest)
            require(value_manifest.get('continuationTaskProfile')==P.V.CONTINUATION_PROFILE,'VALUE_PROFILE')
            manifest_path,_=read_pin(root,item['manifest']);_,splits,_,_=P.load_numeric(manifest_path,item['manifest']['sha256'],allow_test=True)
            require(not splits['train'] and not splits['dev'],'EVAL_SPLIT')
            metrics=[];native=[];q_errors=[];q_ranks=[];integrals=[]
            for row in splits['test']:
                scene=row['scene'];metrics.append(episode_metrics(row))
                consumer=native_consumer(scene,P.safe(manifest_path.parent,row['entry']['path']),bundle);native.append(consumer)
                first=consumer['decisions'][0];observed={name:{} for name in ('task','physiology','continuation','combined')}
                phys=row['derived']['physiologyEvidence']
                require(math.isclose(consumer['owner']['observedActivityDutySeconds'],phys['knownActivityDutyIntegralMs']/1000,abs_tol=1e-6,rel_tol=0),'ACTIVITY_TARGET_BINDING')
                integrals.append({'sceneId':scene['sceneId'],'awakePressureSeconds':phys['knownAwakePressureIntegralMs']/1000,
                                  'observedActivityDutySeconds':phys['knownActivityDutyIntegralMs']/1000})
                for option in P.SUPPORTED:
                    match=ref[(scene['familyId'],scene['spec']['pressure'],scene['spec']['fatigue'],scene['spec']['urgent'],option)]
                    target=match['derived'];pred_phys=first['physiology'][option]
                    observed['physiology'][option]=target['physiology']
                    observed['continuation'][option]=target['continuation']
                    observed['combined'][option]=max(-1,min(1,(target['task'] or 0)+target['physiology']+target['continuation']))
                    q_errors.append({'component':'continuation','squaredError':(first['continuation'][option]-target['continuation'])**2})
                    q_errors.append({'component':'physiology','squaredError':(pred_phys-target['physiology'])**2})
                    if target['task'] is not None:
                        require(first['task'] is not None,'TASK_VALUE');q_errors.append({'component':'task','squaredError':(first['task'][option]-target['task'])**2})
                        observed['task'][option]=target['task']
                q_ranks.append({'sceneId':scene['sceneId'],**{name:ranks({o:first[name][o] for o in P.SUPPORTED},targets)
                    for name,targets in observed.items() if targets}})
            agg=aggregate(metrics);by_seed[item['seed']][item['arm']]=agg
            rows.append({'arm':item['arm'],'seed':item['seed'],'metrics':agg,'rootCalls':sum(n['rootCalls'] for n in native),
                         'actualCalls':sum(n['actualCalls'] for n in native),'readChildCalls':sum(n['readChildCalls'] for n in native),
                         'actualChoices':{o:sum(d['option']==o for n in native for d in n['decisions']) for o in P.SUPPORTED},
                         'sleep':{k:sum(n['owner'][k] for n in native) for k in ('sleepEpisodes','subjectIntentEpisodes','forcedEpisodes')},
                         'ownerEpisodes':[{'sceneId':m['sceneId'],**n['owner']} for m,n in zip(metrics,native,strict=True)],
                         'observedIntegrals':integrals,'firstDeviationRanks':q_ranks,
                         'valueComponents':[{ 'sceneId':m['sceneId'],'decisions':n['decisions']} for m,n in zip(metrics,native,strict=True)],
                         'clipping':{'candidates':sum(n['clipping']['candidates'] for n in native),
                            'clipped':sum(n['clipping']['clipped'] for n in native),
                            'maxAbsoluteUnclipped':max(n['clipping']['maxAbsoluteUnclipped'] for n in native)},
                         'readoutStages':{'afterPrefix':{'count':len(native),'maxAbsCombined':max(abs(v) for n in native for v in n['decisions'][0]['combined'].values())},
                           'later':{'count':sum(len(n['decisions'])-1 for n in native),
                             'maxAbsCombined':max((abs(v) for n in native for d in n['decisions'][1:] for v in d['combined'].values()),default=None)},
                           'hiddenVectors':'NOT_OBSERVED_IN_NATIVE_TRACE','extraForwards':0},
                         'firstDeviationMse':{name:statistics.fmean(r['squaredError'] for r in q_errors if r['component']==name) for name in ('task','physiology','continuation')}})
        require(seen==set(trained),'MISSING_EVALUATION')
        decisions={str(seed):gates(values) for seed,values in by_seed.items()}
        result.update(status='COMPLETE',overall='PASS' if all(r['status']=='PASS' for r in decisions.values()) else 'FAIL',
            gates=decisions,pairedUncertainty={str(seed):paired_uncertainty(values) for seed,values in by_seed.items()},
            trainingSourceBindings=source_binding,fits=rows,testOpened=True,trainingSha256=args.training_sha,coldSha256=args.cold_sha,evaluationSha256=args.evaluation_sha,
            scope='controlled synthetic native modules; no real N, media, deployment or learned-quality implication from mechanics')
        for path,sha in ((args.evaluation,args.evaluation_sha),(args.training,args.training_sha),(args.cold,args.cold_sha)):
            require(P.sha256(path)==sha,'INPUT_CHANGED')
        code=0
    except Exception as exc:result.update(status='FAILED',errorType=type(exc).__name__,error=str(exc))
    finally:P.write_json(output/'result.json',result)
    return code
if __name__=='__main__':
    ap=argparse.ArgumentParser(description=__doc__)
    for name in ('evaluation','evaluation-sha','training','training-sha','cold','cold-sha','output'):ap.add_argument('--'+name,required=True)
    ap.add_argument('--open-test',action='store_true');raise SystemExit(run(ap.parse_args()))
