"""Source-time paired MC training: CPU prepare, explicit finite edge-only optimizer."""
from __future__ import annotations
import argparse
import hashlib
import importlib.util
import math
import os
from pathlib import Path
import random
import socket
import sys
import time
import torch

HERE=Path(__file__).resolve().parent
ROOT=HERE.parent.parent

def module(name,path):
    spec=importlib.util.spec_from_file_location(name,path);value=importlib.util.module_from_spec(spec)
    sys.modules[name]=value;spec.loader.exec_module(value);return value

R=module('_source_write_original_training',HERE.parent/'affect-task-feedback-1/train.py')
W=module('_source_write_world',HERE/'world.py')
U,T,A,M=R.U,R.T,R.A,R.M
require,keys,number,integer=A.require,A.keys,A.number,A.integer
sha256,strict_json,write_json=A.sha256,A.strict_json,A.write_json
validate_scene,bind_task_evidence,bind_evidence=R.validate_scene,R.bind_task_evidence,R.bind_evidence
encoded_hash=U.encoded_hash
SCHEMA='affect-source-time-write-data-v1'
BEHAVIOR=W.BEHAVIOR
TASKS=W.TASKS
ARMS=('bounded-chrono','source-time-split')
SEEDS=(3109,4211)
CURRENT_AGE_TOLERANCE_MS=1e-6
PLAN=dict(R.PLAN)
FACTORS={arm:{'transitionProfile':'rms-bounded-v1','updateInitialization':'chrono-4-32-v1',
              'writeProfile':None if arm=='bounded-chrono' else 'source-time-split-v1'} for arm in ARMS}
COLLECTION_SOURCE_PATHS=(
    'research/affect-source-time-write-1/collect.ts','research/affect-source-time-write-1/world.py',
    'research/affect-source-time-write-1/PROTOCOL.md','research/affect-task-feedback-1/world.py',
    *R.COLLECTION_SOURCE_PATHS[3:])
SOURCE_PATHS=tuple(dict.fromkeys((*R.SOURCE_PATHS,*COLLECTION_SOURCE_PATHS,
    *('research/affect-source-time-write-1/'+n for n in
      ('train.py','score.py','test_world.py','test_train.py','test_score.py')))))


def source_pins():return {name:sha256(ROOT/name) for name in SOURCE_PATHS}

def protocol_binding(collected):
    A.digest(collected)
    return {'collectedSha256':collected,'binding':'frozen-no-amendment',
            'currentRepresentation':U.source_representation(HERE/'PROTOCOL.md',collected)}


def compile_scene(scene,arm='bounded-chrono'):
    require(arm in ARMS,'ARM')
    targets=T.value_targets(scene)
    by_point={d['pointIndex']:(d,t) for d,t in zip(scene['decisions'],targets,strict=True)}
    steps=[];at=last_event=scene['startMs'];cut=0;windows={};reports=[];source_times={}
    for index,point in enumerate(scene['points']):
        events=[]
        for original in scene['events'][cut:point['eventCut']]:
            event,windows,rows=M.align_measurements(original,windows);reports.extend(rows)
            if event is None:continue
            now=event['arrivalMs']
            encoded={'groups':{n:M.encode_group(g,name=n,input_units=M.INPUT_UNITS) for n,g in event['groups'].items()},
                     'dt':now-at,'gap':M.phi(now-last_event)}
            if arm=='source-time-split':
                dt,initial,source_times=M.source_write_timing(event,source_times)
                encoded.update(sourceDt=dt,sourceInitial=initial)
            events.append(encoded);at=last_event=now
        cut=point['eventCut'];labels=[point['labels'][n] for n in M.HEADS]
        decision,target=by_point.get(index,(None,None))
        steps.append({'events':events,'dt':point['asOfMs']-at,
            'y':[float(v['y']) if v['status']=='known' else 0.0 for v in labels],
            'mask':[v['status']=='known' for v in labels],
            'goal':A.goal_values(decision['goal']) if decision else [1,0,0,0],
            'option':A.OPTIONS.index(decision['option']) if decision else 0,
            'target':target or {'I':None,'MC':None},'decision':decision is not None})
        at=point['asOfMs']
    return {'scene':scene,'steps':steps,'counts':[sum(p['mask'][h] for p in steps) for h in range(7)],
            'measurementReports':reports,'taskFeedbackProfile':M.TASK_FEEDBACK_PROFILE,
            **({'writeProfile':M.WRITE_PROFILE} if arm=='source-time-split' else {})}


def current_signature(scene,index):
    point=scene['points'][scene['decisions'][index]['pointIndex']];windows={};found={}
    for event in scene['events'][:point['eventCut']]:
        accepted,windows,_=M.align_measurements(event,windows)
        if accepted is None:continue
        for name in ('B12','D6'):
            if name in accepted['groups']:
                g=accepted['groups'][name];age=g['ageMs']
                # Independent producer sessions have different validated epochs.
                # Compare the original generation, not their fresh UUID strings.
                found[name]={'sourceVersion':g['sourceVersion'],'mask':g['mask'],
                    'values':[v if m else 0 for v,m in zip(g['values'],g['mask'],strict=True)],
                    'sampleSeq':event['groups'][name]['measurement']['sampleSeq'],
                    'ageAtDecisionMs':None if age is None else age+point['asOfMs']-accepted['arrivalMs']}
    return found


def current_match(a,b):
    """Only derived f64 age has a tolerance; no data or scientific gate is rounded."""
    for signature in (a,b):
        for group in signature.values():
            if group['ageAtDecisionMs'] is not None:number(group['ageAtDecisionMs'],0)
    without_age=lambda s:{name:{k:v for k,v in g.items() if k!='ageAtDecisionMs'} for name,g in s.items()}
    exact=without_age(a)==without_age(b)
    if not exact:return {'matches':False,'nonAgeExact':False,'ageMaxErrorMs':None}
    errors=[]
    for name in a:
        left,right=a[name]['ageAtDecisionMs'],b[name]['ageAtDecisionMs']
        if left is None or right is None:
            if left is not right:return {'matches':False,'nonAgeExact':True,'ageMaxErrorMs':None}
        else:errors.append(abs(left-right))
    maximum=max(errors) if errors else None
    return {'matches':maximum is None or maximum<=CURRENT_AGE_TOLERANCE_MS,
            'nonAgeExact':True,'ageMaxErrorMs':maximum}


def paired_inputs(splits):
    result=[]
    for split,scenes in splits.items():
        catalog={s['sceneId']:s for s in W.specs(split)};groups={}
        for scene in scenes:groups.setdefault(catalog[scene['sceneId']]['baseSceneId'],[]).append(scene)
        for base,variants in groups.items():
            require(len(variants)==3,'DENSITY_PAIR_COUNT')
            for i in range(6):
                signatures=[current_signature(s,i) for s in variants]
                require(all(set(v)=={'B12','D6'} for v in signatures),'CURRENT_GROUP_MISSING')
                comparisons=[current_match(v,signatures[0]) for v in signatures]
                require(all(v['matches'] for v in comparisons),'CURRENT_DENSITY_MISMATCH')
                require(len({s['points'][s['decisions'][i]['pointIndex']]['asOfMs'] for s in variants})==1,'CURRENT_TIME_MISMATCH')
                errors=[v['ageMaxErrorMs'] for v in comparisons if v['ageMaxErrorMs'] is not None]
                result.append({'split':split,'baseSceneId':base,'decision':i,'currentValuesExact':True,
                    'ageMaxErrorMs':max(errors) if errors else None,'ageAbsoluteToleranceMs':CURRENT_AGE_TOLERANCE_MS})
    return result


def validate_entries(entries):
    require(isinstance(entries,list),'SCENES')
    expected={s['sceneId']:s for split in ('train','dev') for s in W.specs(split)}
    ids=set();paths=set()
    for entry in entries:
        keys(entry,('sceneId','familyId','task','split','path','sha256'))
        require(entry['split'] in ('train','dev'),'TEST_DATA_FORBIDDEN')
        sid=A.identifier(entry['sceneId']);spec=expected.get(sid)
        require(spec is not None and all(entry[k]==spec[k] for k in ('familyId','task','split')),'WORLD_METADATA')
        require(entry['path']==sid+'/action-value.scene.json','SCENE_PATH');A.digest(entry['sha256'])
        require(sid not in ids and entry['path'] not in paths,'DUPLICATE_SCENE');ids.add(sid);paths.add(entry['path'])
    require([e['sceneId'] for e in entries]==list(expected),'STUDY_CATALOG_ORDER')
    return expected


def verify_producer_triplet(variants):
    require(len(variants)==3,'DENSITY_PAIR_COUNT')
    require(variants[0]['uniqueD']<variants[1]['uniqueD']<variants[2]['uniqueD'],'DENSITY_FRESH_EXPOSURE')
    require(len({p['frameSha256'] for p in variants})==1 and len({p['frameCount'] for p in variants})==1,'PHYSICAL_FRAME_DENSITY_MISMATCH')
    require(all(len(p['cuts'])==6 for p in variants),'PRODUCER_CUTS')
    for i in range(6):
        require(all(p['cuts'][i]['current']==variants[0]['cuts'][i]['current'] for p in variants),'PRODUCER_CURRENT_MISMATCH')
        require(len({p['cuts'][i]['frameSha256'] for p in variants})==1,'PHYSICAL_PREFIX_MISMATCH')
        require(len({(p['cuts'][i]['atMs'],p['cuts'][i]['frameCount']) for p in variants})==1,'PHYSICAL_PREFIX_MISMATCH')


def load_numeric(path,expected_sha):
    path=Path(path);require(sha256(path)==A.digest(expected_sha),'MANIFEST_HASH');manifest=strict_json(path)
    keys(manifest,('schemaVersion','purpose','clock','protocolSha256','labelRuleSha256','behaviorPolicyId',
                   'sourceVersions','e64Binding','measurementProfile','taskFeedbackProfile','scenes'))
    require(manifest['schemaVersion']==SCHEMA and manifest['purpose']=='synthetic-closed-loop'
            and manifest['clock']=='core-monotonic-ms' and manifest['measurementProfile']==M.MEASUREMENT_PROFILE
            and manifest['taskFeedbackProfile']==M.TASK_FEEDBACK_PROFILE,'DATA_CONTRACT')
    protocol_binding(manifest['protocolSha256'])
    require(manifest['labelRuleSha256']==sha256(ROOT/'research/affect-live-n1/native-labels.ts'),'SOURCE_RULE_HASH')
    require(manifest['behaviorPolicyId']==BEHAVIOR and manifest['e64Binding'] is None,'BEHAVIOR_POLICY')
    M.validate_sources(manifest['sourceVersions'],None,M.TASK_FEEDBACK_PROFILE)
    require(manifest['sourceVersions']['native19']=='core-native19/1','NATIVE_VERSION')
    entries=manifest['scenes'];expected=validate_entries(entries)  # No test path is resolved or read.
    root=path.resolve().parent;collection=strict_json(root/'collection-result.json')
    require(collection['completed'] is True and collection['mode']=='collect' and collection['testOpened'] is False
            and collection['totalScenes']==360 and collection['measurementProfile']==M.MEASUREMENT_PROFILE
            and collection['taskFeedbackProfile']==M.TASK_FEEDBACK_PROFILE,'COLLECTION_COMPLETE')
    pins={'collection-result.json':sha256(root/'collection-result.json')};bindings={}
    require(set(collection['sourcePins'])==set(COLLECTION_SOURCE_PATHS),'COLLECTION_SOURCE_CLOSURE')
    for name,pin in collection['sourcePins'].items():
        require(name in SOURCE_PATHS,'COLLECTION_SOURCE_PATH')
        bindings[name]=(protocol_binding(pin) if name=='research/affect-source-time-write-1/PROTOCOL.md'
                        else U.source_representation(ROOT/name,pin))
    require(collection['sourceVersions']==manifest['sourceVersions'],'COLLECTION_SOURCES')
    splits={'train':[],'dev':[]};producer_proofs={}
    for entry in entries:
        file=(root/entry['path']).resolve();require(file.is_relative_to(root),'PATH_ESCAPE')
        require(sha256(file)==entry['sha256'],'SCENE_HASH');pins[entry['path']]=entry['sha256']
        scene=validate_scene(strict_json(file),entry,manifest)
        require(scene['startMs']==1000000 and scene['endMs']==1180000 and len(scene['decisions'])==6,'SCENE_TIME')
        require([scene['points'][d['pointIndex']]['asOfMs']-scene['startMs'] for d in scene['decisions']]
                ==[20000,40000,60000,80000,100000,120000],'OPPORTUNITIES')
        spec=expected[scene['sceneId']]
        for i,d in enumerate(scene['decisions']):
            value=int.from_bytes(hashlib.sha256(U.json.dumps([spec['muSeed'],i],separators=(',',':')).encode()).digest()[:4],'big')
            require(d['option']==('SPEAK','ASK','SILENT')[value%3],'COLLECTION_MU')
        bind_evidence(scene,file.parent,pins,root,spec)
        raw=strict_json(file.parent/'raw-evidence.json');journal=strict_json(file.parent/'journal.json')
        bind_task_evidence({**scene,'_sourceVersions':manifest['sourceVersions']},raw,journal)
        proof_path=file.parent/'producer-proof.json';proof=strict_json(proof_path)
        pins[proof_path.relative_to(root).as_posix()]=sha256(proof_path)
        require(len(proof['cuts'])==6 and all(c['deliveredD']>=c['uniqueD'] for c in proof['cuts']),'PRODUCER_CUTS')
        producer_proofs[scene['sceneId']]=proof
        splits[entry['split']].append(scene)
    for split in splits:
        groups={}
        for spec in W.specs(split):groups.setdefault(spec['baseSceneId'],[]).append(producer_proofs[spec['sceneId']])
        for variants in groups.values():verify_producer_triplet(variants)
    paired_inputs(splits)  # Only after exact physical producer/source/frame checks above.
    return manifest,splits,pins,bindings


def batch_schedule(size,seed):
    require(size==288 and seed in SEEDS,'TRAINING_SIZE_SEED')
    rng=random.Random(seed);rows=[];epoch=0
    while len(rows)<PLAN['updatesPerFit']:
        epoch+=1;order=list(range(size));rng.shuffle(order)
        for start in range(0,size,PLAN['batchScenes']):
            if len(rows)==PLAN['updatesPerFit']:break
            rows.append({'epoch':epoch,'indices':order[start:start+PLAN['batchScenes']]})
    return rows


def model_config(manifest,arm):
    require(arm in ARMS,'ARM')
    return {'hidden':16,'projection':64,'layers':1,'gainMode':'learned','sourceVersions':manifest['sourceVersions'],
        'e64Binding':None,'measurementProfile':M.MEASUREMENT_PROFILE,'inputUnits':M.INPUT_UNITS,
        'taskFeedbackProfile':M.TASK_FEEDBACK_PROFILE,**{k:v for k,v in FACTORS[arm].items() if v is not None}}


def initialization(manifest,seed):
    result={}
    for arm in ARMS:
        torch.manual_seed(seed);model=A.ActionValueNetwork(model_config(manifest,arm),'MC')
        result[arm]={'parameters':A.parameter_pin(model),'value':A.parameter_pin(model.value),
                     'count':sum(p.numel() for p in model.parameters())}
    require(result[ARMS[0]]==result[ARMS[1]],'UNPAIRED_INITIALIZATION')
    require(result[ARMS[0]]['count']==21197,'PARAMETER_BUDGET')
    return result


def qualify(splits):
    report={};reasons=[]
    for split,scenes in splits.items():
        support=U.summarize_support(scenes)
        by_world={task:U.summarize_support([s for s in scenes if s['task']==task]) for task in TASKS}
        report[split]={'support':support,'byWorld':by_world}
        if split=='train':
            for task in TASKS:
                known={a:0 for a in A.SUPPORTED}
                for scene in scenes:
                    if scene['task']!=task:continue
                    for d,target in zip(scene['decisions'],T.value_targets(scene),strict=True):
                        known[d['option']]+=int(target['MC'] is not None)
                report[split]['byWorld'][task]['allDecisionKnownTargets']=known
                reasons.extend('train:'+task+':no-known-'+a for a,count in known.items() if count==0)
    compiled={split:[compile_scene(s) for s in scenes] for split,scenes in splits.items()}
    maximum=max(len(s['steps']) for rows in compiled.values() for s in rows)
    for split,rows in compiled.items():
        report[split]['compiledExposure']={'points':sum(len(s['steps']) for s in rows),
            'events':sum(len(p['events']) for s in rows for p in s['steps']),
            'groups':{n:sum(n in e['groups'] for s in rows for p in s['steps'] for e in p['events'])
                      for n in M.group_dimensions(M.TASK_FEEDBACK_PROFILE)}}
    return {'status':'READY' if not reasons else 'NOT_READY','reasons':reasons,'splits':report,
            'maxEvaluationPoints':maximum,'chunkPoints':256,'hasWithinSceneDetach':maximum>256,
            'currentDensityPairs':paired_inputs(splits),
            'qualificationRule':'train-known-MC-support-each-world-and-option; dev-diagnostic-only'}


def prepare(manifest_path,manifest_sha,output):
    output=Path(output);output.mkdir(exist_ok=False)
    receipt={'status':'NOT_READY','optimizerUpdates':0,'testOpened':False,'scope':'numeric eligibility only'}
    try:
        manifest,splits,pins,bindings=load_numeric(manifest_path,manifest_sha)
        receipt.update(qualify(splits),manifestSha256=manifest_sha,dataSha256=pins,sourceSha256=source_pins(),collectionSourceBindings=bindings,
                       protocolBinding=protocol_binding(manifest['protocolSha256']))
        receipt['pairedInitializations']={str(seed):initialization(manifest,seed) for seed in SEEDS}
        receipt['batchSchedules']={str(seed):{'sha256':encoded_hash(batch_schedule(288,seed)),
            'batches':128,'sceneExposures':2048,'completeEpochs':7,'lastEpochBatches':2} for seed in SEEDS}
    except Exception as exc:receipt.update(status='NOT_READY',errorType=type(exc).__name__,error=str(exc))
    write_json(output/'qualification.json',receipt);return receipt


def fit(arm,seed,manifest,splits,directory,device,receipt,budget):
    torch.manual_seed(seed);model=A.ActionValueNetwork(model_config(manifest,arm),'MC').to(device)
    counts=T.counters();counts['groupExposures']={n:0 for n in model.backbone.group_dimensions}
    receipt.update(state='RUNNING',arm=arm,valueArm='MC',seed=seed,factors=FACTORS[arm],counters=counts,epochs=[],
        parameterCount=sum(p.numel() for p in model.parameters()),initialParameterSha256=A.parameter_pin(model),
        initialSharedParameterSha256=A.parameter_pin(model),initialValueParameterSha256=A.parameter_pin(model.value),
        measurementProfile=M.MEASUREMENT_PROFILE,inputUnits=M.INPUT_UNITS,taskFeedbackProfile=M.TASK_FEEDBACK_PROFILE,writeProfile=FACTORS[arm]['writeProfile'])
    train=[compile_scene(s,arm) for s in splits['train']];dev=[compile_scene(s,arm) for s in splits['dev']]
    optimizer=torch.optim.Adam(model.parameters(),lr=.003,weight_decay=0);schedule=batch_schedule(len(train),seed)
    for epoch in sorted({r['epoch'] for r in schedule}):
        model.train();losses=[];rows=[r for r in schedule if r['epoch']==epoch]
        for row in rows:
            budget();batch=T.pack_batch([train[i] for i in row['indices']],device)
            loss=T.train_batch(model,optimizer,batch,counts,budget,256)
            require(loss is not None,'EMPTY_TRAINING_BATCH');losses.append(loss)
        receipt['epochs'].append({'epoch':epoch,'batches':len(rows),'updates':counts['updates'],
            'forecastLoss':math.fsum(x['forecastLoss'] for x in losses)/len(losses),
            'valueLoss':math.fsum(x['valueLoss'] for x in losses)/len(losses),
            'preClipGradientNormMax':max(x['preClipGradientNorm'] for x in losses)})
    require(counts['updates']==counts['optimizerAttempts']==128 and not counts['optimizerInflight'],'ACTUAL_UPDATE_BUDGET')
    budget();directory.mkdir(exist_ok=False);checkpoint=directory/'terminal.pt'
    A.save_checkpoint(checkpoint,model,seed,128);checkpoint_sha=sha256(checkpoint);selected_sha=A.parameter_pin(model)
    native=A.export_checkpoint(directory/'native',checkpoint,checkpoint_sha,selected_sha)
    metrics,predictions=T.evaluate(model,dev,device,budget);write_json(directory/'dev-predictions.json',predictions)
    receipt.update(state='COMPLETE',selection='fixed-terminal',checkpointSha256=checkpoint_sha,
        selectedParameterSha256=selected_sha,finalBackboneParameterSha256=A.parameter_pin(model.backbone),
        finalValueParameterSha256=A.parameter_pin(model.value),shuffleOrderSha256=encoded_hash(schedule),native=native,dev=metrics)
    write_json(directory/'fit.json',receipt);return receipt


def validate_config(config):
    keys(config,('schemaVersion','purpose','sourceSha256','runtime','execution','arms','seeds','training','factors'))
    require(config['schemaVersion']=='affect-source-time-write-training-v1' and config['purpose']=='synthetic-closed-loop','CONFIG')
    require(config['sourceSha256']==source_pins(),'SOURCE_PINS');keys(config['runtime'],('python','torch'))
    require(config['runtime']=={'python':'.'.join(map(str,sys.version_info[:3])),'torch':torch.__version__},'RUNTIME')
    keys(config['execution'],('device','expectedDeviceName','expectedHost','maxSeconds'));e=config['execution']
    require(isinstance(e['device'],str) and e['device'].startswith('cuda:') and e['device'][5:].isdigit(),'EDGE_DEVICE_REQUIRED')
    require(isinstance(e['expectedDeviceName'],str) and 'RTX PRO 4000' in e['expectedDeviceName'],'EDGE_DEVICE_REQUIRED')
    A.identifier(e['expectedHost']);integer(e['maxSeconds'],1,7200)
    require(config['arms']==list(ARMS) and config['seeds']==list(SEEDS) and config['training']==PLAN
            and config['factors']==FACTORS,'TRAINING_PLAN');return config


def run(args):
    started=time.monotonic();output=Path(args.output);output.mkdir(exist_ok=False)
    receipt={'status':'RUNNING','scope':'finite-synthetic-training; no test or policy acceptance','pid':os.getpid(),
             'fits':[],'testOpened':False,'quality':'NOT_EVALUATED'};code=1
    try:
        require(sha256(args.config)==A.digest(args.config_sha),'CONFIG_HASH');config=validate_config(strict_json(args.config))
        require(sha256(args.qualification)==A.digest(args.qualification_sha),'QUALIFICATION_HASH');qualified=strict_json(args.qualification)
        require(qualified['status']=='READY' and qualified['manifestSha256']==args.manifest_sha
                and qualified['sourceSha256']==config['sourceSha256'] and qualified['testOpened'] is False,'QUALIFICATION')
        require(socket.gethostname()==config['execution']['expectedHost'],'HOST_IDENTITY')
        require(os.environ.get('CUBLAS_WORKSPACE_CONFIG') in (':4096:8',':16:8'),'CUBLAS_CONFIG')
        require(all(os.environ.get(k) for k in ('TEMP','TMP','TMPDIR')),'TEMP_BINDING')
        torch.set_num_threads(1);torch.set_num_interop_threads(1);torch.use_deterministic_algorithms(True)
        require(torch.cuda.is_available(),'CUDA_UNAVAILABLE');device=torch.device(config['execution']['device'])
        require(torch.cuda.get_device_name(device)==config['execution']['expectedDeviceName'],'DEVICE_IDENTITY')
        manifest,splits,pins,bindings=load_numeric(args.manifest,args.manifest_sha)
        require(pins==qualified['dataSha256'] and bindings==qualified['collectionSourceBindings']
                and qualify(splits)['status']=='READY','QUALIFICATION_CHANGED')
        receipt.update(configSha256=args.config_sha,manifestSha256=args.manifest_sha,qualificationSha256=args.qualification_sha,
            sourceSha256=source_pins(),dataSha256=pins,qualificationRule=qualified['qualificationRule'],runtime=config['runtime'],
            protocolBinding=protocol_binding(manifest['protocolSha256']),
            execution=config['execution'],plannedFits=4,plannedUpdates=512,pairedComparisons=[])
        def budget():require(time.monotonic()-started<=config['execution']['maxSeconds'],'DEADLINE')
        for seed in SEEDS:
            pair=[]
            for arm in ARMS:
                budget();row={};receipt['fits'].append(row);pair.append(fit(arm,seed,manifest,splits,output/f'{arm}-seed{seed}',device,row,budget))
            for key in ('parameterCount','initialSharedParameterSha256','initialValueParameterSha256','shuffleOrderSha256'):
                require(len({r[key] for r in pair})==1,'UNPAIRED_SHARED_INITIALIZATION_EXPOSURE')
            require(pair[0]['initialParameterSha256']==pair[1]['initialParameterSha256'],'UNPAIRED_INITIALIZATION')
            require(all(r['counters']==pair[0]['counters'] for r in pair),'UNPAIRED_EXPOSURE')
            receipt['pairedComparisons'].append({'seed':seed,'sameParameterCount':True,'sharedParametersExact':True,
                'sameBatchOrderAndExposure':True,'onlyWriteProfileDifferent':True,'qualityGate':'NOT_EVALUATED_ON_DEV'})
        require(sum(r['counters']['updates'] for r in receipt['fits'])==512,'TOTAL_UPDATE_BUDGET');budget()
        require(source_pins()==config['sourceSha256'] and sha256(args.manifest)==args.manifest_sha,'INPUT_CHANGED')
        root=Path(args.manifest).resolve().parent;require(all(sha256(root/p)==h for p,h in pins.items()),'DATA_CHANGED')
        receipt.update(status='COMPLETE',actualUpdatesThisRun=512);code=0
    except Exception as exc:receipt.update(status='FAILED',errorType=type(exc).__name__,error=str(exc))
    finally:receipt['elapsedSeconds']=time.monotonic()-started;write_json(output/'result.json',receipt)
    return code


def main():
    ap=argparse.ArgumentParser(description=__doc__);sub=ap.add_subparsers(dest='command',required=True)
    p=sub.add_parser('prepare')
    for key in ('manifest','manifest-sha','output'):p.add_argument('--'+key,required=True)
    p=sub.add_parser('train')
    for key in ('manifest','manifest-sha','config','config-sha','qualification','qualification-sha','output'):p.add_argument('--'+key,required=True)
    p=sub.add_parser('plan')
    for key in ('device','device-name','expected-host','output'):p.add_argument('--'+key,required=True)
    p.add_argument('--max-seconds',type=int,required=True);args=ap.parse_args()
    if args.command=='train':return run(args)
    if args.command=='prepare':
        torch.set_num_threads(1);return 0 if prepare(args.manifest,args.manifest_sha,args.output)['status']=='READY' else 1
    config={'schemaVersion':'affect-source-time-write-training-v1','purpose':'synthetic-closed-loop','sourceSha256':source_pins(),
        'runtime':{'python':'.'.join(map(str,sys.version_info[:3])),'torch':torch.__version__},
        'execution':{'device':args.device,'expectedDeviceName':args.device_name,'expectedHost':args.expected_host,'maxSeconds':args.max_seconds},
        'arms':list(ARMS),'seeds':list(SEEDS),'training':PLAN,'factors':FACTORS}
    validate_config(config);write_json(args.output,config);return 0

if __name__=='__main__':raise SystemExit(main())
