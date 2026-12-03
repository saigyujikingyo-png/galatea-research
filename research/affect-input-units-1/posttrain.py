"""Frozen input-unit study posttraining: CPU parity and separate factual policy gates.
plan only prints original collector argv; it never launches collection or opens test.
parity uses the already-open train/dev manifest. score reads only explicitly supplied
completed collections. No optimizer, scenario modification, or policy search exists here.
"""
from __future__ import annotations
import argparse
import hashlib
import importlib.util
import json
import math
import os
from pathlib import Path
import subprocess
import sys
import time
import torch

HERE=Path(__file__).resolve().parent
sp=importlib.util.spec_from_file_location('_units_posttrain_original',HERE/'train.py')
U=importlib.util.module_from_spec(sp);sys.modules[sp.name]=U;sp.loader.exec_module(U)
A,M,T,W=U.A,U.M,U.T,U.W
require,number,integer,sha256,read,write=A.require,A.number,A.integer,A.sha256,A.strict_json,A.write_json
POLICIES=('single-deviation','greedy')
NATIVE_FILES=('backbone/manifest.json','backbone/weights.f32','bundle.json','value/manifest.json','value/weights.f32')
COLLECTOR_SOURCES=('research/affect-input-units-1/collect.ts','research/affect-input-units-1/scenarios.py','research/affect-input-units-1/PROTOCOL.md',
    'research/affect-action-value-1/collect.ts','research/affect-action-value-1/scenarios.py','src/affect-n2-unit-scaling.ts',
    'research/affect-action-value-1/PROTOCOL.md','research/affect-live-n2/native-loop.ts','research/affect-live-n1/native-labels.ts',
    'src/affect-feature-input.ts','src/affect-event-input.ts','src/affect-live-network-n2.ts','src/cognitive-action-value.ts',
    'src/cognitive-cycle-runtime.ts','src/live-choice-host.ts','src/cognitive-decision-policy.ts')

def mean(values):
    values=list(values);require(bool(values),'EMPTY_MEAN')
    return math.fsum(number(v) for v in values)/len(values)

def source_pins():
    names=tuple(dict.fromkeys((*U.SOURCE_PATHS,'research/affect-action-value-1/parity.ts',
                              'research/affect-input-units-1/posttrain.py','research/affect-input-units-1/test_posttrain.py')))
    return {name:sha256(U.ROOT/name) for name in names}

def pinned_json(path,pin):
    require(sha256(path)==A.digest(pin),'FILE_HASH');return read(path)

def validate_training(result,cold):
    require(result['status']=='COMPLETE' and result['actualUpdatesThisRun']==960 and result['testOpened'] is False
            and result['plannedFits']==10 and result['plannedUpdates']==960,'TRAINING_COMPLETE')
    require(cold['status']=='PASS' and cold['optimizerUpdates']==0,'COLD_COMPLETE')
    expected={(arm,seed) for arm in U.ARMS for seed in U.SEEDS};fits={};cold_rows={}
    for row in result['fits']:
        key=(row['arm'],row['seed']);require(key in expected and key not in fits,'FIT_ID');fits[key]=row
        c=row['counters'];require(row['state']=='COMPLETE' and row['valueArm']=='MC' and row['selection']=='fixed-terminal'
            and c['updates']==c['optimizerAttempts']==96 and c['optimizerInflight'] is False,'FIT_BUDGET')
        require([e['epoch'] for e in row['epochs']]==list(range(1,17))
            and [e['updates'] for e in row['epochs']]==list(range(6,97,6)),'EPOCH_BUDGET')
        require(row['measurementProfile']==U.PROFILE and row['inputUnits']==(M.INPUT_UNITS if key[0]=='units' else None),'FIT_PROFILE')
        for name in ('checkpointSha256','selectedParameterSha256','initialParameterSha256',
                     'initialBackboneParameterSha256','initialValueParameterSha256','shuffleOrderSha256'):
            A.digest(row[name])
    for row in cold['fits']:
        key=(row['arm'],row['seed']);require(key in expected and key not in cold_rows,'COLD_ID');cold_rows[key]=row
        require(row['byteExact'] is True and sorted(row['files'])==list(NATIVE_FILES),'COLD_FILES')
        require(row['bundleSha256']==fits[key]['native']['bundleSha256'],'COLD_BUNDLE')
    require(set(fits)==set(cold_rows)==expected,'FIT_SET')
    for seed in U.SEEDS:
        a,b=fits[('raw',seed)],fits[('units',seed)]
        require(all(a[k]==b[k] for k in ('parameterCount','initialParameterSha256','initialBackboneParameterSha256',
            'initialValueParameterSha256','shuffleOrderSha256','counters')),'PAIRED_FIT')
    return fits

def bind(args):
    training=Path(args.training);cold_path=Path(args.cold)
    result=pinned_json(training,args.training_sha);cold=pinned_json(cold_path,args.cold_sha)
    fits=validate_training(result,cold)
    require(set(result['sourceSha256'])==set(U.SOURCE_PATHS),'TRAINING_SOURCE_SET')
    bindings={name:U.source_representation(U.ROOT/name,pin) for name,pin in result['sourceSha256'].items()}
    require(sha256(args.manifest)==result['manifestSha256'],'TRAINING_MANIFEST')
    manifest=read(args.manifest)
    qualified=pinned_json(args.qualification,result['qualificationSha256'])
    require(qualified['status']=='READY' and qualified['testOpened'] is False and qualified['manifestSha256']==result['manifestSha256']
            and qualified['sourceSha256']==result['sourceSha256'] and qualified['dataSha256']==result['dataSha256'],'QUALIFICATION_BINDING')
    require(qualified['qualificationRule']==result['qualificationRule'],'QUALIFICATION_RULE')
    records={}
    for key,fit in fits.items():
        arm,seed=key;directory=training.parent/f'{arm}-seed{seed}';native=directory/'native';cold_native=cold_path.parent/directory.name
        require(sha256(directory/'terminal.pt')==fit['checkpointSha256'],'CHECKPOINT_HASH')
        bundle=pinned_json(native/'bundle.json',fit['native']['bundleSha256'])
        require({**bundle,'bundleSha256':fit['native']['bundleSha256']}==fit['native'],'NATIVE_METADATA')
        require(bundle['arm']=='MC' and bundle['seed']==seed and bundle['updates']==96
                and bundle['checkpointSha256']==fit['checkpointSha256'] and bundle['selectedParameterSha256']==fit['selectedParameterSha256'],'NATIVE_CHECKPOINT')
        actual=sorted(p.relative_to(native).as_posix() for p in native.rglob('*') if p.is_file())
        require(actual==list(NATIVE_FILES) and sorted(p.relative_to(cold_native).as_posix() for p in cold_native.rglob('*') if p.is_file())==list(NATIVE_FILES),'NATIVE_FILE_SET')
        hashes={name:sha256(native/name) for name in NATIVE_FILES}
        require(all(sha256(cold_native/name)==pin for name,pin in hashes.items()),'COLD_BYTE_MISMATCH')
        for part in ('backbone','value'):
            require(hashes[part+'/manifest.json']==bundle[part]['manifestSha256']
                    and hashes[part+'/weights.f32']==bundle[part]['weightsSha256']
                    and (native/part/'weights.f32').stat().st_size==bundle[part]['bytes'],'NATIVE_FILE_HASH')
        bm=read(native/'backbone/manifest.json')
        require(bm.get('measurementProfile')==U.PROFILE and bm.get('inputUnits')==(M.INPUT_UNITS if arm=='units' else None)
                and bm['sourceVersions']==manifest['sourceVersions'],'NATIVE_PROFILE')
        records[key]={'fit':fit,'directory':directory,'native':native,'files':hashes}
    evidence={'trainingSha256':args.training_sha,'coldSha256':args.cold_sha,'manifestSha256':result['manifestSha256'],
        'qualificationSha256':result['qualificationSha256'],'qualificationRule':result['qualificationRule'],
        'collectionSourceBindings':bindings,'sourceSha256':source_pins(),'optimizerUpdatesThisEntry':0,
        'artifacts':{f'{arm}-seed{seed}':{'checkpointSha256':r['fit']['checkpointSha256'],
            'selectedParameterSha256':r['fit']['selectedParameterSha256'],'nativeFiles':r['files']}
            for (arm,seed),r in records.items()}}
    return manifest,qualified,records,evidence

def trace_input(scene,*,first_only=False):
    decisions={d['pointIndex']:d for d in scene['decisions']}
    last=scene['decisions'][0]['pointIndex'] if first_only else len(scene['points'])-1
    points=[{'atMs':p['asOfMs'],'eventCut':p['eventCut'],'goal':decisions[i]['goal'] if i in decisions else None}
            for i,p in enumerate(scene['points'][:last+1])]
    cut=points[-1]['eventCut']
    return {'startMs':scene['startMs'],'events':[{k:v for k,v in e.items() if k!='recordRef'} for e in scene['events'][:cut]],'points':points}

def compare_rows(actual,expected,tolerance):
    require(len(actual)==len(expected),'PARITY_ROW_COUNT');maximum=0.0
    def compare(a,b):
        nonlocal maximum
        if a is None or b is None:require(a is None and b is None,'PARITY_NULL');return
        if isinstance(a,list) or isinstance(b,list):
            require(isinstance(a,list) and isinstance(b,list) and len(a)==len(b),'PARITY_SHAPE')
            for x,y in zip(a,b,strict=True):compare(x,y)
        else:
            error=abs(number(a)-number(b));maximum=max(maximum,error);require(error<=tolerance,'PARITY_VALUE')
    for a,b in zip(actual,expected,strict=True):
        A.keys(a,('atMs','hidden','predictions','utilities'));A.keys(b,('atMs','hidden','predictions','utilities'))
        require(a['atMs']==b['atMs'],'PARITY_TIME')
        for name in ('hidden','predictions','utilities'):compare(a[name],b[name])
    return maximum

def node_parity(node,loader,native,bundle_sha,input_path,output_path,log_prefix):
    command=[node,*(['--import',loader] if loader else []),str(U.ROOT/'research/affect-action-value-1/parity.ts'),
        '--native',str(native),'--bundle-sha',bundle_sha,'--input',str(input_path),'--output',str(output_path)]
    started=time.monotonic();killed=False
    with Path(str(log_prefix)+'.stdout.log').open('xb') as out,Path(str(log_prefix)+'.stderr.log').open('xb') as err:
        child=subprocess.Popen(command,stdout=out,stderr=err)
        try:code=child.wait(timeout=60)
        except subprocess.TimeoutExpired:
            killed=True;child.kill();code=child.wait(timeout=10)
        finally:
            write(Path(str(log_prefix)+'.process.json'),{'pid':child.pid,'exitCode':child.returncode,
                'timedOut':killed,'naturalExit':not killed and child.returncode is not None,'elapsedSeconds':time.monotonic()-started,'argv':command})
    require(not killed and code==0,'NODE_PARITY_FAILED');value=read(output_path)
    require(value['pid']==child.pid and value['dtype']=='native-f64' and value['inputSha256']==sha256(input_path)
            and value['bundleSha256']==bundle_sha,'NODE_PARITY_BINDING')
    return value['rows']

def parity(args,output):
    manifest,qualified,records,evidence=bind(args)
    _,splits,pins,_=U.load_numeric(args.manifest,evidence['manifestSha256'])
    require(pins==qualified['dataSha256'],'PARITY_DATA_CHANGED')
    rows=[]
    for (arm,seed),record in records.items():
        fit=record['fit'];checkpoint,data=A.load_checkpoint(record['directory']/'terminal.pt',fit['checkpointSha256'])
        require(A.parameter_pin(checkpoint)==fit['selectedParameterSha256'] and data['config']==U.model_config(manifest,arm),'CHECKPOINT_PARAMETERS')
        destination=output/f'{arm}-seed{seed}';destination.mkdir();native=record['native'];bundle_sha=fit['native']['bundleSha256']
        models=[A.load_bundle(native,bundle_sha,dtype)[:2] for dtype in (torch.float64,torch.float32)]
        comparisons=[]
        for scene in splits['dev']:
            source=trace_input(scene);path=destination/(scene['sceneId']+'.input.json');write(path,source)
            actual=node_parity(args.node,args.loader,native,bundle_sha,path,destination/(scene['sceneId']+'.ts.json'),destination/scene['sceneId'])
            errors=[]
            for dtype,(backbone,value),tolerance in zip(('fp64','fp32'),models,(1e-10,2e-5),strict=True):
                expected=A.forward_records(backbone,value,source['startMs'],source['events'],source['points'])
                write(destination/(scene['sceneId']+'.'+dtype+'.json'),expected)
                errors.append(compare_rows(actual,expected,tolerance))
            comparisons.append({'sceneId':scene['sceneId'],'reads':len(actual),'maxErrorFp64':errors[0],'maxErrorFp32':errors[1]})
        rows.append({'arm':arm,'seed':seed,'bundleSha256':bundle_sha,'scenes':comparisons})
    return {**evidence,'status':'PASS','scope':'actual terminal artifacts; native TS/PyTorch CPU dev replay only',
        'testOpened':False,'fits':rows,'readsPerRuntime':sum(s['reads'] for r in rows for s in r['scenes']),
        'maxErrorFp64':max(s['maxErrorFp64'] for r in rows for s in r['scenes']),
        'maxErrorFp32':max(s['maxErrorFp32'] for r in rows for s in r['scenes'])}

def collector_plan(args,output):
    _,_,records,evidence=bind(args);root=Path(args.collections_root).resolve();jobs=[]
    # Constants only: this command does not call worlds('test') or read test files.
    for split,world_count in (('dev',8),('test',16)):
        if split=='test':
            r=records[('raw',U.SEEDS[0])];jobs.append(('reference',split,r,root/'test-reference',48))
        for mode in POLICIES:
            for (arm,seed),r in records.items():jobs.append((mode,split,r,root/split/mode/f'{arm}-seed{seed}',world_count))
    commands=[]
    for mode,split,r,directory,count in jobs:
        argv=[args.node,*(['--import',args.loader] if args.loader else []),str(HERE/'collect.ts'),'--mode',mode,'--split',split,
            '--python',args.python,'--edge-source',args.edge_source,'--output',str(directory),
            '--bundle',str(r['native']),'--bundle-sha',r['fit']['native']['bundleSha256'],'--max-seconds',str(args.max_seconds)]
        commands.append({'mode':mode,'split':split,'arm':r['fit']['arm'] if mode!='reference' else 'balanced-mu-reference',
            'seed':r['fit']['seed'],'scenes':count,'expectedNativeCalls':count*6,'ensureParentDirectory':str(directory.parent),'argv':argv})
    return {**evidence,'status':'PLANNED_NOT_EXECUTED','testOpened':False,'totalNativeCalls':sum(c['expectedNativeCalls'] for c in commands),
        'referenceNativeCalls':288,'policyNativeCalls':2880,'commands':commands,
        'note':'Root executes each original collector once after artifact review. No new scheduler; same-call neutral choice is not a trajectory.'}

def recompute_task(world):
    rewards=[e for e in world['emissions'] if e['kind']=='task-reward']
    value=math.fsum((e['goal']['values'][1] if e['completionOutcome']==e['goal']['values'][0] else 0)
        -.05*e['goal']['values'][2]*number(e['effort'],0)-.10*e['goal']['values'][3]*number(e['interruption'],0) for e in rewards)
    return {'undiscountedNetReturn':value,'effort':math.fsum(e['effort'] for e in rewards),
        'interruptions':math.fsum(e['interruption'] for e in rewards),
        'successfulCompletions':sum(e['completionOutcome']==e['goal']['values'][0] for e in rewards)}

def collection(directory,split,mode,manifest,record=None):
    directory=Path(directory);summary=read(directory/'collection-result.json')
    require(summary['completed'] is True and summary['failure'] is None and summary['mode']==mode
        and summary['split']==split and summary['testOpened']==(split=='test'),'COLLECTION_COMPLETE')
    require(summary['measurementProfile']==U.PROFILE and summary['sourceVersions']==manifest['sourceVersions'],'COLLECTION_PROFILE')
    require(set(summary['sourcePins'])==set(COLLECTOR_SOURCES),'COLLECTION_SOURCE_SET')
    source_bindings={name:U.source_representation(U.ROOT/name,pin) for name,pin in summary['sourcePins'].items() if name in U.SOURCE_PATHS}
    require(len(source_bindings)==len(summary['sourcePins']),'COLLECTION_SOURCE_SET')
    if record is not None:
        require(summary['bundleSha256']==record['fit']['native']['bundleSha256'] and summary['seed']==record['fit']['seed'],'COLLECTION_BUNDLE')
    if mode=='reference':require(summary['arm']=='balanced-mu-reference' and summary['inputUnits'] is None,'REFERENCE_POLICY')
    else:require(record is not None and summary['arm']=='MC' and summary['inputUnits']==record['fit']['inputUnits'],'COLLECTION_ARM')
    specs=W.worlds(split,'balanced' if mode=='reference' else 'rollout')
    require(read(directory/(split+'-world-specs.json'))==specs,'WORLD_SPEC_SET')
    expected={s['sceneId']:s for s in specs};metrics={r['sceneId']:r for r in summary['results']}
    require(len(metrics)==len(summary['results'])==summary['totalScenes']==len(expected) and set(metrics)==set(expected),'COLLECTION_SIZE')
    rows=[];pins={'collection-result.json':sha256(directory/'collection-result.json')}
    for sid,spec in expected.items():
        root=directory/sid;scene=U.validate_scene(read(root/'action-value.scene.json'),spec,manifest)
        raw=read(root/'raw-evidence.json');native=read(root/'result.json');world=read(root/'world-evidence.json');task=read(root/'task-metrics.json')
        require(native['schema']=='controlled-native-loop-result/1' and native['sceneId']==sid and native['familyId']==spec['familyId'],'NATIVE_ID')
        require(world['spec']==spec and world['policy']==mode and world['continuousEpisode'] is True,'WORLD_BINDING')
        require(raw['completed'] is True and not raw['captureErrors'] and not raw['closeErrors'] and raw['processId']==native['processId'],'NATIVE_COMPLETE')
        require(raw['model']=='SCRIPTED_RAW_NOT_A_MODEL' and raw['arm']==native['arm']==('neutral' if mode=='reference' else 'n2'),'NATIVE_ARM')
        require(native['nativeCalls']==native['opportunities']==len(raw['decisions'])==len(scene['decisions'])==len(world['choices'])==6,'NATIVE_COUNT')
        require(set(native['files'])=={'scenario.json','raw-evidence.json','journal.json','label-input.json','labels-detailed.json','n1.scene.json','n1.audit.json','n2.scene.json'},'NATIVE_FILE_SET')
        for name,pin in native['files'].items():
            require('/' not in name and '\\' not in name and name not in ('.','..'),'NATIVE_PATH')
            require(sha256(root/name)==A.digest(pin),'NATIVE_HASH')
        require(scene['startMs']==1000000 and scene['endMs']==1180000
                and [scene['points'][d['pointIndex']]['asOfMs']-scene['startMs'] for d in scene['decisions']]==spec['opportunitiesMs'],'SCENE_TIME')
        require(scene['events']==read(root/'n2.scene.json')['events'],'EVENT_PROJECTION')
        coverage=read(root/'world-coverage.json');traces=[]
        for i,(decision,witness,choice) in enumerate(zip(scene['decisions'],raw['decisions'],world['choices'],strict=True)):
            result=witness['result'];at=scene['points'][decision['pointIndex']]['asOfMs']
            require(result['kind']=='SELECTED' and result['option']==decision['option']==choice['option']
                and result['observation']['selectedOption']==decision['option'],'ACTUAL_SELECTION')
            require(decision['id']==witness['id']==choice['id'] and at==witness['atMs']==choice['atMs']
                    and decision['goal']==choice['goal'] and decision['execution']==choice['execution']=='confirmed'
                    and choice['worldKnown'] is True,'ACTUAL_CHOICE')
            require(decision['selectionRef']=='raw-evidence.json:decisions:'+str(i)
                    and scene['points'][decision['pointIndex']]['eventCut']==choice['eventCut'],'CHOICE_CUT')
            interval=decision['rewardInterval'];end=world['choices'][i+1]['worldStart'] if i+1<6 else len(world['emissions'])
            start=integer(choice['worldStart'],0,end)
            selected=[e for e in world['emissions'][start:end] if T.goal_key(e['goal'])==T.goal_key(decision['goal'])]
            terminal=next((e for e in selected if e['kind']=='goal-terminal'),None)
            rewards=[{'ref':'world-'+str(e['localIndex']),'atMs':scene['startMs']+e['atMs'],
                'completionOutcome':e['completionOutcome'],'effort':e['effort'],'interruption':e['interruption']} for e in selected if e['kind']=='task-reward']
            witness_coverage=next((c for c in coverage if c['recordRef']==interval['coverageRef']),None)
            require(witness_coverage is not None and witness_coverage['known'] is True and witness_coverage['startMs']==at
                and witness_coverage['throughMs']==interval['throughMs'] and witness_coverage['fromWorldIndex']==start
                and witness_coverage['toWorldIndex']==end,'COVERAGE_BINDING')
            require(interval['status']=='known' and interval['rewards']==rewards and interval['terminal']==(terminal is not None)
                and interval['terminalRef']==('world-'+str(terminal['localIndex']) if terminal is not None else None),'FACTUAL_REWARD_BINDING')
            command=result.get('perception',{}).get('commands',[])
            if decision['option']=='SILENT':require(not command and result['observation']['execution']['status']=='COMPLETED_NO_OUTPUT','SILENT')
            else:require(len(command)==1 and command[0]['kind']=='SAY' and command[0]['state']=='HANDED_OVER'
                         and decision['actionRef']==choice['actionRef']=='action:'+command[0]['actionId'],'ACTUAL_SEND')
            if mode=='reference' or (mode=='single-deviation' and i>0):
                index=int.from_bytes(hashlib.sha256(json.dumps([spec['muSeed'],i],separators=(',',':')).encode()).digest()[:4],'big')
                require(decision['option']==(spec['firstAction'] if i==0 else W.ACTIONS[index%3]),'ACTUAL_MU')
            diagnostic=result['observation'].get('diagnostic')
            require(isinstance(diagnostic,dict) and diagnostic.get('semantics')=='COGNITIVE_CYCLE_DIAGNOSTIC_V2'
                    and diagnostic.get('status')=='AVAILABLE','ACTUAL_TRACE')
            trace=diagnostic.get('decision')
            require(isinstance(trace,dict) and trace['mask'][decision['option']] is True
                    and trace['selection']['status']=='SELECTED' and trace['selection']['selected']['option']==decision['option'],'ACTUAL_TRACE')
            integer(trace['seed'],0,2**32-1)
            if mode!='reference':
                affect=trace.get('affect',{});value=trace.get('actionValue',{})
                require(affect.get('source')=='network' and affect.get('weightsSha256')==record['fit']['native']['backbone']['weightsSha256']
                    and affect.get('fallback') is None and affect.get('usePredictedModulation') is False,'NETWORK_CONSUMPTION')
                require(value.get('source')=='learned-option-value' and value.get('weightsSha256')==record['fit']['native']['value']['weightsSha256']
                    and value.get('goal')==decision['goal'] and value.get('asOfMs')==at,'VALUE_CONSUMPTION')
            # Original collector preserves the entire decision result, not a fabricated neutral rollout.
            traces.append({'id':decision['id'],'option':decision['option'],'atMs':at,'diagnostic':trace})
        sent=sum(d['option']!='SILENT' for d in scene['decisions'])
        require(native['actualSends']==native['actualPlaybackStarts']==native['admittedReceipts']==sent and native['guardRejected']==0,'RECEIPT_CLOSURE')
        require(all(a['result']['outcome']=='ADMITTED' for a in raw['arrivals']),'REJECTED_ARRIVAL')
        require(task['allReturnsKnown'] is True and task['unknownDecisions']==0,'UNKNOWN_RETURN')
        calculated=recompute_task(world)
        for name,value in calculated.items():require(abs(number(task[name])-value)<=1e-12,'TASK_METRIC')
        require(metrics[sid]=={'sceneId':sid,'familyId':spec['familyId'],'task':spec['task'],**task},'SUMMARY_METRIC')
        for name in ('action-value.scene.json','raw-evidence.json','result.json','world-evidence.json','world-coverage.json','task-metrics.json'):
            pins[sid+'/'+name]=sha256(root/name)
        rows.append({'spec':spec,'scene':scene,'metrics':task,'decisions':traces})
    return rows,{'files':pins,'sources':source_bindings}

def q_metrics(rows):
    require(bool(rows),'Q_EMPTY');errors=[];baselines=[];groups={};hidden=[]
    for row in rows:
        errors.append((number(row['predicted'])-number(row['target']))**2)
        baselines.append((number(row['baseline'])-row['target'])**2)
        key=(row['familyId'],row['goal'],row['action']);h=row['history'];require(h in (-1,1),'HISTORY')
        require(h not in groups.setdefault(key,{}),'DUPLICATE_HISTORY');groups[key][h]=row
        hidden.extend(number(v) for v in row['hidden'])
    contrasts=[]
    for key,pair in groups.items():
        require(set(pair)=={-1,1},'MISSING_HISTORY')
        p,n=pair[1],pair[-1];pred=p['predicted']-n['predicted'];target=p['target']-n['target']
        contrasts.append({'familyId':key[0],'goal':key[1],'action':key[2],'predictedContrast':pred,'targetContrast':target,'squaredError':(pred-target)**2})
    return {'firstQMuMse':mean(errors),'trainOnlyBaselineMse':mean(baselines),'historyContrastMse':mean(c['squaredError'] for c in contrasts),
        'historyContrasts':contrasts,'firstHiddenAbsGe099Fraction':mean(int(abs(v)>=.99) for v in hidden),
        'firstHiddenMeanAbs':mean(abs(v) for v in hidden),'rows':rows}

def frozen_gates(q,behavior,reference_mean,seeds=U.SEEDS):
    require(set(q)==set(behavior)==set(seeds),'GATE_SEEDS')
    q_rows=[];policies={}
    for seed in seeds:
        a,b=q[seed]['raw'],q[seed]['units']
        require(a['trainOnlyBaselineMse']==b['trainOnlyBaselineMse'],'BASELINE_PAIR')
        q_rows.append({'seed':seed,'raw':a['firstQMuMse'],'units':b['firstQMuMse'],'trainBaseline':b['trainOnlyBaselineMse'],
            'noHarm':b['firstQMuMse']<=a['firstQMuMse'] and b['firstQMuMse']<=b['trainOnlyBaselineMse'],
            'strictHistoryImprovement':b['historyContrastMse']<a['historyContrastMse']})
    for policy in POLICIES:
        rows=[{'seed':s,'raw':number(behavior[s]['raw'][policy]),'units':number(behavior[s]['units'][policy])} for s in seeds]
        noharm=all(r['units']>=r['raw'] and r['units']>=reference_mean for r in rows)
        improvement=mean(r['units'] for r in rows)>mean(r['raw'] for r in rows)
        policies[policy]={'rows':rows,'balancedMuReference':reference_mean,'allSeedNoHarm':noharm,'strictMeanImprovement':improvement,'pass':noharm and improvement}
    gates={'firstQMu':{'pass':all(r['noHarm'] for r in q_rows),'rows':q_rows},
        'historyContrast':{'pass':sum(r['strictHistoryImprovement'] for r in q_rows)>=4,
                           'strictImprovementSeeds':sum(r['strictHistoryImprovement'] for r in q_rows)},**policies}
    return {'gates':gates,'frozenGate':'PASS' if all(r['pass'] for r in gates.values()) else 'FAIL'}

def score(args,output):
    manifest,qualified,records,evidence=bind(args);split=args.split
    require(split in ('dev','test'),'SPLIT');data_root=Path(args.manifest).parent
    if split=='dev':
        _,splits,pins,_=U.load_numeric(args.manifest,evidence['manifestSha256']);require(pins==qualified['dataSha256'],'REFERENCE_CHANGED')
        references=[]
        for scene in splits['dev']:
            root=data_root/scene['sceneId'];world=read(root/'world-evidence.json');spec=world['spec'];task=read(root/'task-metrics.json')
            require(task['allReturnsKnown'] is True and task['unknownDecisions']==0,'REFERENCE_UNKNOWN')
            for name,value in recompute_task(world).items():require(abs(number(task[name])-value)<=1e-12,'REFERENCE_METRIC')
            references.append({'spec':spec,'scene':scene,'metrics':task})
        reference_binding={'manifestSha256':evidence['manifestSha256'],'metricsSha256':{r['scene']['sceneId']:sha256(data_root/r['scene']['sceneId']/'task-metrics.json') for r in references}}
    else:
        require(args.reference_test is not None,'TEST_REFERENCE_REQUIRED')
        references,reference_binding=collection(args.reference_test,split,'reference',manifest,records[('raw',U.SEEDS[0])])
    baseline=qualified['trainOnlyActionMeanBaseline'];q={s:{} for s in U.SEEDS};behavior={s:{a:{} for a in U.ARMS} for s in U.SEEDS};bindings={};actual=[]
    for (arm,seed),record in records.items():
        backbone,value,_=A.load_bundle(record['native'],record['fit']['native']['bundleSha256'],torch.float64);predictions=[]
        for entry in references:
            scene,spec=entry['scene'],entry['spec'];source=trace_input(scene,first_only=True)
            last=A.forward_records(backbone,value,source['startMs'],source['events'],source['points'])[-1]
            first=scene['decisions'][0];target=T.value_targets(scene)[0]['MC'];require(target is not None,'UNKNOWN_Q_TARGET')
            predictions.append({'sceneId':scene['sceneId'],'familyId':spec['familyId'],'goal':spec['initialDesiredOutcome'],
                'history':spec['historyClearanceSign'],'action':first['option'],'target':target,
                'predicted':last['utilities'][A.OPTIONS.index(first['option'])],'baseline':number(baseline[first['option']]),'hidden':last['hidden'][-1]})
        q[seed][arm]=q_metrics(predictions)
        for policy in POLICIES:
            directory=Path(args.collections_root)/split/policy/f'{arm}-seed{seed}'
            rows,binding=collection(directory,split,policy,manifest,record);bindings[f'{arm}-seed{seed}/{policy}']=binding
            behavior[seed][arm][policy]=mean(r['metrics']['undiscountedNetReturn'] for r in rows)
            actual.append({'arm':arm,'seed':seed,'policy':policy,'meanNetReturn':behavior[seed][arm][policy],
                'meanEffort':mean(r['metrics']['effort'] for r in rows),'meanInterruptions':mean(r['metrics']['interruptions'] for r in rows),
                'nativeCalls':sum(r['metrics']['nativeCalls'] for r in rows),'actualSends':sum(r['metrics']['actualSends'] for r in rows),
                'scenes':[{'sceneId':r['scene']['sceneId'],'metrics':r['metrics'],'decisions':r['decisions']} for r in rows]})
    reference_mean=mean(r['metrics']['undiscountedNetReturn'] for r in references)
    gate=frozen_gates(q,behavior,reference_mean)
    return {**evidence,'status':'COMPLETE','split':split,'testOpened':split=='test','scope':'finite controlled-synthetic mechanism only',
        'acceptance':gate if split=='test' else {'quality':'NOT_ACCEPTED_ON_DEV','diagnosticFrozenRules':gate},
        'referenceMeanNetReturn':reference_mean,'referenceBinding':reference_binding,'collectionBindings':bindings,'q':q,'actualPolicies':actual,
        'limitations':['Same-call neutralChoice is not an executed trajectory.','Repeated greedy has a different state distribution from Q-mu.',
            'Missing semantic completion feedback is unchanged; no oracle state was added.','Unit conversion is not a physical hard bound or real-world quality acceptance.',
            'Dev ASK had no negative returns; train-only eligibility was clarified after inspecting dev support, before optimization.']}

def main():
    ap=argparse.ArgumentParser(description=__doc__);sub=ap.add_subparsers(dest='command',required=True)
    for command in ('plan','parity','score'):
        p=sub.add_parser(command)
        for name in ('training','training-sha','cold','cold-sha','qualification','manifest','output'):p.add_argument('--'+name,required=True)
        if command in ('plan','parity'):
            p.add_argument('--node',required=True);p.add_argument('--loader')
        if command=='plan':
            for name in ('python','edge-source','collections-root'):p.add_argument('--'+name,required=True)
            p.add_argument('--max-seconds',type=int,required=True)
        if command=='score':
            p.add_argument('--split',choices=('dev','test'),required=True);p.add_argument('--collections-root',required=True);p.add_argument('--reference-test')
    args=ap.parse_args();output=Path(args.output);output.mkdir(exist_ok=False)
    write(output/'INDEX.json',{'pid':os.getpid(),'command':args.command,'optimizerUpdates':0,'testAccessRequested':args.command=='score' and args.split=='test'})
    started=time.monotonic();code=1;initial_sources=source_pins()
    try:
        require(all(os.environ.get(k) for k in ('TEMP','TMP','TMPDIR')),'TEMP_BINDING')
        torch.set_num_threads(1)
        if args.command=='plan':integer(args.max_seconds,1,2400);result=collector_plan(args,output)
        elif args.command=='parity':result=parity(args,output)
        else:result=score(args,output)
        require(source_pins()==initial_sources,'POSTTRAIN_SOURCE_CHANGED')
        code=0
    except Exception as exc:result={'status':'FAILED','errorType':type(exc).__name__,'error':str(exc),'optimizerUpdatesThisEntry':0,'testAccessRequested':args.command=='score' and args.split=='test'}
    result.update(pid=os.getpid(),elapsedSeconds=time.monotonic()-started,runtime={'python':'.'.join(map(str,sys.version_info[:3])),'torch':torch.__version__,'device':'cpu'});write(output/'result.json',result);return code

if __name__=='__main__':raise SystemExit(main())
