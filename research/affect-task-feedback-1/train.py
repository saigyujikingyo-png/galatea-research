"""Paired task-feedback retention study. CPU prepare; explicit edge-only training.
Uses the original MC targets, macro forecast/value loss, optimizer step and bundle.
No collection, test access, policy selection or live activation occurs here.
"""
from __future__ import annotations
import argparse
import copy
import hashlib
import importlib.util
import math
import os
from pathlib import Path
import random
import socket
import struct
import sys
import time
import torch

HERE=Path(__file__).resolve().parent
ROOT=HERE.parent.parent

def module(name,path):
    spec=importlib.util.spec_from_file_location(name,path);result=importlib.util.module_from_spec(spec)
    sys.modules[name]=result;spec.loader.exec_module(result);return result

U=module('_retention_original_units',HERE.parent/'affect-input-units-1/train.py')
W=module('_retention_frozen_worlds',HERE/'world.py')
T,A,M=U.T,U.A,U.M
require,keys,number,integer=A.require,A.keys,A.number,A.integer
sha256,strict_json,write_json=A.sha256,A.strict_json,A.write_json
SCHEMA='affect-task-feedback-action-value-data-v1'
BEHAVIOR='task-feedback1-sha256-family-opportunity-mu-v1'
TASKS=('retention-result','revision-result')
ARMS=('neither','bounded','chrono','bounded-chrono')
SEEDS=(1103,2207)
COLLECTION_PROTOCOL_SHA256='515f4b8e0ba1ffb7a9e29537c77b4d88990881bf3bd338fdf2db41280cd0df3f'
TRAINING_PROTOCOL_SHA256='60bc986c8420fbf42920a4739afc48d0c122c1695c5b73fe0ca04c05c308bd93'
PLAN={'batchScenes':16,'chunkPoints':256,'learningRate':.003,'weightDecay':0,
      'clipNorm':1,'valueWeight':1,'selection':'fixed-terminal','updatesPerFit':128}
FACTORS={arm:{'transitionProfile':M.TRANSITION_PROFILE if arm in ('bounded','bounded-chrono') else None,
              'updateInitialization':M.UPDATE_INITIALIZATION if arm in ('chrono','bounded-chrono') else None}
         for arm in ARMS}
COLLECTION_SOURCE_PATHS=(
    'research/affect-task-feedback-1/collect.ts','research/affect-task-feedback-1/world.py','research/affect-task-feedback-1/PROTOCOL.md',
    'research/affect-input-units-1/scenarios.py','research/affect-action-value-1/scenarios.py','research/affect-live-n2/native-loop.ts',
    'research/affect-live-n1/native-labels.ts','src/task-feedback-input.ts','src/affect-feature-input.ts','src/affect-event-input.ts',
    'src/affect-n2-unit-scaling.ts','src/affect-live-network-n2.ts','src/cognitive-action-value.ts','src/perceptual-cycle.ts',
    'src/perceptual-journal.ts','src/sensory-ingress.ts','src/cognitive-cycle-runtime.ts','src/live-choice-host.ts','src/cognitive-decision-policy.ts')
SOURCE_PATHS=tuple(dict.fromkeys((*U.SOURCE_PATHS,*COLLECTION_SOURCE_PATHS,
    'research/affect-task-feedback-1/PROTOCOL.md','research/affect-task-feedback-1/world.py',
    'research/affect-task-feedback-1/collect.ts','research/affect-task-feedback-1/train.py',
    'research/affect-task-feedback-1/test_train.py','research/affect-task-feedback-1/TRAINING.md',
    'src/task-feedback-input.ts','src/perceptual-cycle.ts','src/perceptual-cycle-port.ts',
    'src/percept-history.ts','src/perceptual-renderer.ts')))


def source_pins():return {name:sha256(ROOT/name) for name in SOURCE_PATHS}
def encoded_hash(value):return U.encoded_hash(value)


def protocol_binding(collected):
    require(collected==COLLECTION_PROTOCOL_SHA256,'COLLECTION_PROTOCOL_HASH')
    current=U.source_representation(HERE/'PROTOCOL.md',TRAINING_PROTOCOL_SHA256)
    return {'collectedSha256':collected,'trainingSha256':TRAINING_PROTOCOL_SHA256,
            'currentRepresentation':current,'binding':'explicit-pre-optimizer-amendment',
            'change':'history-direction gate retention-result only; all four return inequalities unchanged',
            'worldAndDataChanged':False,'beforeOptimizerAndTest':True}


def validate_scene(scene,entry,manifest):
    def event_validator(event):
        M.validate_event({k:v for k,v in event.items() if k!='recordRef'},manifest['sourceVersions'],None,
                         M.MEASUREMENT_PROFILE,M.TASK_FEEDBACK_PROFILE)
    # Only the event schema is extended. The original reward/goal/coverage and MC
    # target validator receives the actual scene, never a fabricated source group.
    T.validate_scene(scene,entry,manifest,validate_event=event_validator)
    compile_scene(scene)  # Cross-event sample identity and duplicate conflict closure.
    return scene


def compile_scene(scene):
    # The same measurement alignment, masks/units, causal point cuts and MC targets.
    return {**U.compile_scene(scene,'units'),'taskFeedbackProfile':M.TASK_FEEDBACK_PROFILE}


def bind_task_evidence(scene,raw,journal):
    rows=raw.get('taskFeedback');require(isinstance(rows,list),'TASK_EVIDENCE')
    stored=[r['value']['record'] for r in journal['records']
            if r['stream']=='events' and r['value'].get('event')=='task_feedback']
    expected=[];ids=set()
    for row in rows:
        keys(row,('recordRef','atMs','result','projection'))
        ref=A.identifier(row['recordRef']);require(ref not in ids,'TASK_STEP_DUPLICATE');ids.add(ref)
        result=row['result'];keys(result,('outcome','networkInput','record'))
        require(result['outcome'] in ('ADMITTED','DUPLICATE') and result['networkInput'] in ('ELIGIBLE','NOT_CURRENT'),'TASK_ADMISSION')
        record=result['record'];require(sum(r==record for r in stored)==1,'TASK_JOURNAL_BINDING')
        number(row['atMs'],scene['startMs'],scene['endMs'])
        if result['outcome']=='ADMITTED':require(record['arrivalMs']==row['atMs'],'TASK_ARRIVAL')
        projection=row['projection']
        if result['outcome']=='ADMITTED' and result['networkInput']=='ELIGIBLE':
            require(isinstance(projection,dict) and projection['arrivalMs']==record['arrivalMs']
                    and projection['externalStimulus'] is False and set(projection['groups'])=={'T15'},'TASK_PROJECTION')
            M.validate_event(projection,scene['_sourceVersions'],None,M.MEASUREMENT_PROFILE,M.TASK_FEEDBACK_PROFILE)
            require(projection['groups']['T15']['ageMs']==record['ageMs'],'TASK_AGE')
            expected.append({'recordRef':'task-'+ref,**projection})
        else:require(projection is None,'TASK_UNADMITTED_PROJECTION')
    require([e for e in scene['events'] if 'T15' in e['groups']]==expected,'TASK_EVENT_BINDING')
    require(len(stored)==sum(r['result']['outcome']=='ADMITTED' for r in rows),'TASK_JOURNAL_COMPLETE')


# Bind this study's actual evidence schema; reward arithmetic remains T's original.
def bind_evidence(scene,directory,pins,relative_root,spec):
    def evidence(name):
        path=directory/name;value=strict_json(path);pins[path.relative_to(relative_root).as_posix()]=sha256(path);return value
    native=evidence('result.json');raw=evidence('raw-evidence.json');world=evidence('world-evidence.json')
    original=evidence('n2.scene.json');inputs=evidence('label-input.json');coverage=evidence('world-coverage.json')
    require(native['schema']=='controlled-native-loop-result/1' and native['nativeCalls']==native['opportunities']==6,'NATIVE_CALLS')
    require(raw['completed'] is True and not raw['captureErrors'] and not raw['closeErrors'],'NATIVE_COMPLETION')
    require(raw['processId']==native['processId']==inputs['start']['processId'],'NATIVE_PROCESS')
    require(raw['arm']==native['arm']=='neutral' and raw['model']=='SCRIPTED_RAW_NOT_A_MODEL','COLLECTION_ARM')
    require(world['spec']==spec and world['source']=='CONTROLLED_SYNTHETIC_WORLD_NOT_NATIVE_RECEIPTS'
            and world['frameInput']=='synthetic-producer-frame' and world['continuousEpisode'] is True,'WORLD_BINDING')
    require(scene['events']==original['events'],'EVENT_PROJECTION')
    original_labels={p['asOfMs']:p['labels'] for p in original['points']}
    for point in scene['points']:
        if point['asOfMs'] in original_labels:require(point['labels']==original_labels[point['asOfMs']],'LABEL_PROJECTION')
    for name,pin in native['files'].items():
        require('/' not in name and '\\' not in name and name not in ('.','..'),'EVIDENCE_PATH')
        path=directory/name;require(sha256(path)==A.digest(pin),'NATIVE_FILE_HASH')
        pins[path.relative_to(relative_root).as_posix()]=pin
    require(len(raw['decisions'])==len(world['choices'])==len(scene['decisions'])==6,'CHOICE_COUNT')
    for i,(decision,witness,factual) in enumerate(zip(scene['decisions'],raw['decisions'],world['choices'],strict=True)):
        result=witness['result'];at=scene['points'][decision['pointIndex']]['asOfMs']
        require(result['kind']=='SELECTED' and result['option']==decision['option']==result['observation']['selectedOption'],'ACTUAL_SELECTION')
        require(at==witness['atMs']==factual['atMs'] and decision['id']==witness['id']==factual['id'],'CHOICE_ID')
        require(decision['selectionRef']=='raw-evidence.json:decisions:'+str(i),'SELECTION_REF')
        require(decision['execution']==factual['execution']=='confirmed','EXECUTION_UNKNOWN')
        require(factual['goal']==decision['goal'] and factual['worldKnown'] is True,'GOAL_BINDING')
        command=result.get('perception',{}).get('commands',[])
        if decision['option']=='SILENT':
            require(command==[] and result['observation']['execution']['status']=='COMPLETED_NO_OUTPUT','SILENT_EXECUTION')
        else:
            require(len(command)==1 and command[0]['kind']=='SAY' and command[0]['state']=='HANDED_OVER','SEND_EXECUTION')
            require(decision['actionRef']==factual['actionRef']=='action:'+command[0]['actionId'],'ACTION_REF')
        interval=decision['rewardInterval'];w=next((c for c in coverage if c['recordRef']==interval['coverageRef']),None)
        require(w is not None and w['known'] is True and w['startMs']==at and w['throughMs']==interval['throughMs'],'COVERAGE_BINDING')
        end=world['choices'][i+1]['worldStart'] if i+1<len(world['choices']) else len(world['emissions'])
        selected=[e for e in world['emissions'][factual['worldStart']:end] if T.goal_key(e['goal'])==T.goal_key(decision['goal'])]
        terminal=next((e for e in selected if e['kind']=='goal-terminal'),None)
        expected=[{'ref':'world-'+str(e['localIndex']),'atMs':scene['startMs']+e['atMs'],
                   'completionOutcome':e['completionOutcome'],'effort':e['effort'],'interruption':e['interruption']}
                  for e in selected if e['kind']=='task-reward']
        require(interval['rewards']==expected and interval['terminal']==(terminal is not None),'FACTUAL_REWARD_BINDING')
        require(interval['terminalRef']==('world-'+str(terminal['localIndex']) if terminal is not None else None),'FACTUAL_TERMINAL_BINDING')
        require(w['fromWorldIndex']==factual['worldStart'] and w['toWorldIndex']==end,'WORLD_COVERAGE_SLICE')
    require(all(a['result']['outcome']=='ADMITTED' for a in raw['arrivals']),'REJECTED_WIRE')
    sent=sum(d['option']!='SILENT' for d in scene['decisions'])
    require(native['actualSends']==native['actualPlaybackStarts']==native['admittedReceipts']==sent and native['guardRejected']==0,'RECEIPT_CLOSURE')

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
            and collection['totalScenes']==120 and collection['measurementProfile']==M.MEASUREMENT_PROFILE
            and collection['taskFeedbackProfile']==M.TASK_FEEDBACK_PROFILE,'COLLECTION_COMPLETE')
    pins={'collection-result.json':sha256(root/'collection-result.json')};bindings={}
    require(set(collection['sourcePins'])==set(COLLECTION_SOURCE_PATHS),'COLLECTION_SOURCE_CLOSURE')
    for name,pin in collection['sourcePins'].items():
        require(name in SOURCE_PATHS,'COLLECTION_SOURCE_PATH')
        bindings[name]=(protocol_binding(pin) if name=='research/affect-task-feedback-1/PROTOCOL.md'
                        else U.source_representation(ROOT/name,pin))
    require(collection['sourceVersions']==manifest['sourceVersions'],'COLLECTION_SOURCES')
    splits={'train':[],'dev':[]}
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
        splits[entry['split']].append(scene)
    return manifest,splits,pins,bindings


def batch_schedule(size,seed):
    require(size==96 and seed in SEEDS,'TRAINING_SIZE_SEED')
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


def shared_initial_pin(model):
    h=hashlib.sha256();hidden=model.backbone.hidden
    for name,tensor in model.state_dict().items():
        value=tensor.detach().cpu().clone()
        if name.startswith('backbone.cells.') and name.endswith(('bias_ih','bias_hh')):
            value[hidden:2*hidden]=0  # Only the explicitly different z initializer.
        flat=value.reshape(-1).tolist();h.update(name.encode());h.update(str(list(value.shape)).encode())
        h.update(struct.pack('<'+'f'*len(flat),*flat))
    return h.hexdigest()


def initialization(manifest,seed):
    result={}
    for arm in ARMS:
        torch.manual_seed(seed);model=A.ActionValueNetwork(model_config(manifest,arm),'MC')
        result[arm]={'parameters':A.parameter_pin(model),'sharedExceptZ':shared_initial_pin(model),
                     'value':A.parameter_pin(model.value),'count':sum(p.numel() for p in model.parameters())}
    require(result['neither']==result['bounded'] and result['chrono']==result['bounded-chrono'],'UNPAIRED_BOUND_INITIALIZATION')
    for key in ('sharedExceptZ','value','count'):require(len({r[key] for r in result.values()})==1,'UNPAIRED_SHARED_INITIALIZATION')
    require(result['neither']['parameters']!=result['chrono']['parameters'],'CHRONO_INITIALIZATION_MISSING')
    return result


def current_history_pairs(splits):
    rows=[]
    for split,scenes in splits.items():
        catalog={s['sceneId']:s for s in W.specs(split)};pairs={}
        for scene in scenes:
            spec=catalog[scene['sceneId']]
            pairs[(spec['familyId'],spec['initialDesiredOutcome'],spec['historyClearanceSign'])]=scene
        def latest(scene):
            point=scene['points'][scene['decisions'][0]['pointIndex']];windows={};found={}
            for event in scene['events'][:point['eventCut']]:
                accepted,windows,_=M.align_measurements(event,windows)
                if accepted is not None:
                    for name in ('B12','D6'):
                        if name in accepted['groups']:found[name]=(accepted['arrivalMs'],accepted['groups'][name])
            return found
        for (fid,goal,h),positive in pairs.items():
            if h!=1:continue
            negative=pairs[(fid,goal,-1)];left,right=latest(positive),latest(negative)
            entry={'split':split,'familyId':fid,'goal':goal,'groups':{}}
            for name in ('B12','D6'):
                a,b=left.get(name),right.get(name);row={'bothPresent':a is not None and b is not None}
                if a is not None and b is not None:
                    ta,ga=a;tb,gb=b;va=M.encode_group(ga,name=name,input_units=M.INPUT_UNITS);vb=M.encode_group(gb,name=name,input_units=M.INPUT_UNITS)
                    row.update(sameArrival=ta==tb,sameMask=ga['mask']==gb['mask'],sameAge=ga['ageMs']==gb['ageMs'],
                        encodedExact=va==vb,maxEncodedDifference=max(abs(x-y) for x,y in zip(va,vb,strict=True)),
                        observedCoordinateDifferences=[{'index':i,'positiveHistory':x,'negativeHistory':y}
                            for i,(x,y,m,n) in enumerate(zip(ga['values'],gb['values'],ga['mask'],gb['mask'],strict=True)) if m and n and x!=y])
                entry['groups'][name]=row
            rows.append(entry)
    return rows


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
            'currentHistoryPairDifferences':current_history_pairs(splits),
            'qualificationRule':'train-known-MC-support-each-world-and-option; dev-diagnostic-only'}


def prepare(manifest_path,manifest_sha,output):
    output=Path(output);output.mkdir(exist_ok=False)
    receipt={'status':'NOT_READY','optimizerUpdates':0,'testOpened':False,'scope':'numeric eligibility only'}
    try:
        manifest,splits,pins,bindings=load_numeric(manifest_path,manifest_sha)
        receipt.update(qualify(splits),manifestSha256=manifest_sha,dataSha256=pins,sourceSha256=source_pins(),collectionSourceBindings=bindings,
                       protocolAmendment=protocol_binding(manifest['protocolSha256']))
        receipt['pairedInitializations']={str(seed):initialization(manifest,seed) for seed in SEEDS}
        receipt['batchSchedules']={str(seed):{'sha256':encoded_hash(batch_schedule(96,seed)),
            'batches':128,'sceneExposures':2048,'completeEpochs':21,'lastEpochBatches':2} for seed in SEEDS}
    except Exception as exc:receipt.update(status='NOT_READY',errorType=type(exc).__name__,error=str(exc))
    write_json(output/'qualification.json',receipt);return receipt


def fit(arm,seed,manifest,splits,directory,device,receipt,budget):
    torch.manual_seed(seed);model=A.ActionValueNetwork(model_config(manifest,arm),'MC').to(device)
    counts=T.counters();counts['groupExposures']={n:0 for n in model.backbone.group_dimensions}
    receipt.update(state='RUNNING',arm=arm,valueArm='MC',seed=seed,factors=FACTORS[arm],counters=counts,epochs=[],
        parameterCount=sum(p.numel() for p in model.parameters()),initialParameterSha256=A.parameter_pin(model),
        initialSharedExceptZSha256=shared_initial_pin(model),initialValueParameterSha256=A.parameter_pin(model.value),
        measurementProfile=M.MEASUREMENT_PROFILE,inputUnits=M.INPUT_UNITS,taskFeedbackProfile=M.TASK_FEEDBACK_PROFILE)
    train=[compile_scene(s) for s in splits['train']];dev=[compile_scene(s) for s in splits['dev']]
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
    require(config['schemaVersion']=='affect-task-feedback-training-v1' and config['purpose']=='synthetic-closed-loop','CONFIG')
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
            protocolAmendment=protocol_binding(manifest['protocolSha256']),
            execution=config['execution'],plannedFits=8,plannedUpdates=1024,pairedComparisons=[])
        def budget():require(time.monotonic()-started<=config['execution']['maxSeconds'],'DEADLINE')
        for seed in SEEDS:
            pair=[]
            for arm in ARMS:
                budget();row={};receipt['fits'].append(row);pair.append(fit(arm,seed,manifest,splits,output/f'{arm}-seed{seed}',device,row,budget))
            for key in ('parameterCount','initialSharedExceptZSha256','initialValueParameterSha256','shuffleOrderSha256'):
                require(len({r[key] for r in pair})==1,'UNPAIRED_SHARED_INITIALIZATION_EXPOSURE')
            require(pair[0]['initialParameterSha256']==pair[1]['initialParameterSha256']
                    and pair[2]['initialParameterSha256']==pair[3]['initialParameterSha256']
                    and pair[0]['initialParameterSha256']!=pair[2]['initialParameterSha256'],'UNPAIRED_FACTOR_INITIALIZATION')
            require(all(r['counters']==pair[0]['counters'] for r in pair),'UNPAIRED_EXPOSURE')
            receipt['pairedComparisons'].append({'seed':seed,'sameParameterCount':True,'sharedExceptZExact':True,
                'sameBatchOrderAndExposure':True,'chronoInitialZDifferent':True,'qualityGate':'NOT_EVALUATED_ON_DEV'})
        require(sum(r['counters']['updates'] for r in receipt['fits'])==1024,'TOTAL_UPDATE_BUDGET');budget()
        require(source_pins()==config['sourceSha256'] and sha256(args.manifest)==args.manifest_sha,'INPUT_CHANGED')
        root=Path(args.manifest).resolve().parent;require(all(sha256(root/p)==h for p,h in pins.items()),'DATA_CHANGED')
        receipt.update(status='COMPLETE',actualUpdatesThisRun=1024);code=0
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
    config={'schemaVersion':'affect-task-feedback-training-v1','purpose':'synthetic-closed-loop','sourceSha256':source_pins(),
        'runtime':{'python':'.'.join(map(str,sys.version_info[:3])),'torch':torch.__version__},
        'execution':{'device':args.device,'expectedDeviceName':args.device_name,'expectedHost':args.expected_host,'maxSeconds':args.max_seconds},
        'arms':list(ARMS),'seeds':list(SEEDS),'training':PLAN,'factors':FACTORS}
    validate_config(config);write_json(args.output,config);return 0

if __name__=='__main__':raise SystemExit(main())
