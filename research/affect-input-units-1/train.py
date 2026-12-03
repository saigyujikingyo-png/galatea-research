"""Fresh paired unit study: original action targets/loss, explicit n2 profiles.
prepare is CPU validation only. train is explicit edge-only, never invoked by import.
"""
from __future__ import annotations
import argparse
import copy
import hashlib
import importlib.util
import json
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

T=module('_units_original_action_training',HERE.parent/'affect-action-value-1/train.py')
W=module('_units_frozen_worlds',HERE/'scenarios.py')
A,M=T.A,T.A.M
require,keys,number,integer=A.require,A.keys,A.number,A.integer
sha256,strict_json,write_json=A.sha256,A.strict_json,A.write_json
SCHEMA='affect-input-units-action-value-data-v1'
PROFILE='source-sample-v1'
ARMS=('raw','units')
SEEDS=(101,211,307,401,503)
PLAN={'epochs':16,'batchScenes':16,'chunkPoints':256,'learningRate':.003,'weightDecay':0,
      'clipNorm':1,'valueWeight':1,'selection':'fixed-terminal','updatesPerFit':96}
SOURCE_PATHS=tuple(dict.fromkeys((*T.SOURCE_PATHS,'research/affect-action-value-1/collect.ts',
    'research/affect-input-units-1/train.py',
    'research/affect-input-units-1/test_train.py','research/affect-input-units-1/PROTOCOL.md',
    'research/affect-input-units-1/TRAINING-CLARIFICATION.md',
    'research/affect-input-units-1/scenarios.py','research/affect-input-units-1/collect.ts',
    'research/affect-live-n2/native-loop.ts','research/affect-live-n1/native-labels.ts','src/affect-feature-input.ts',
    'src/affect-event-input.ts','src/cognitive-cycle-runtime.ts','src/live-choice-host.ts')))


def source_pins():return {name:sha256(ROOT/name) for name in SOURCE_PATHS}
def encoded_hash(value):return hashlib.sha256(json.dumps(value,sort_keys=True,separators=(',',':'),allow_nan=False).encode()).hexdigest()

def validate_scene(scene,entry,manifest):
    # Validate the new identity-bearing input before using the unchanged v1 arithmetic
    # validator on a structural projection. This does not feed a stripped event to n2.
    projected=copy.deepcopy(scene)
    for event,legacy in zip(scene['events'],projected['events'],strict=True):
        M.validate_event({k:v for k,v in event.items() if k!='recordRef'},manifest['sourceVersions'],None,PROFILE)
        for name in ('B12','D6'):
            if name in legacy['groups']:legacy['groups'][name].pop('measurement')
    T.validate_scene(projected,entry,manifest)
    compile_scene(scene,'raw')  # Validate original cross-event identity/conflict closure.
    return scene


def compile_scene(scene,arm):
    require(arm in ARMS,'ARM');units=M.INPUT_UNITS if arm=='units' else None
    targets=T.value_targets(scene);by_point={d['pointIndex']:(d,t) for d,t in zip(scene['decisions'],targets,strict=True)}
    steps=[];at=last_event=scene['startMs'];cut=0;windows={};reports=[]
    for index,point in enumerate(scene['points']):
        events=[]
        for original in scene['events'][cut:point['eventCut']]:
            event,windows,rows=M.align_measurements(original,windows);reports.extend(rows)
            if event is None:continue
            now=event['arrivalMs']
            events.append({'groups':{n:M.encode_group(g,name=n,input_units=units) for n,g in event['groups'].items()},
                           'dt':now-at,'gap':M.phi(now-last_event)})
            at=last_event=now
        cut=point['eventCut'];labels=[point['labels'][name] for name in M.HEADS]
        decision,target=by_point.get(index,(None,None))
        steps.append({'events':events,'dt':point['asOfMs']-at,
            'y':[float(v['y']) if v['status']=='known' else 0.0 for v in labels],
            'mask':[v['status']=='known' for v in labels],
            'goal':A.goal_values(decision['goal']) if decision else [1,0,0,0],
            'option':A.OPTIONS.index(decision['option']) if decision else 0,
            'target':target or {'I':None,'MC':None},'decision':decision is not None})
        at=point['asOfMs']
    return {'scene':scene,'steps':steps,'counts':[sum(p['mask'][h] for p in steps) for h in range(7)],
            'measurementReports':reports}


def bind_evidence(scene,directory,pins,relative_root,spec):
    def evidence(name):
        path=directory/name;value=strict_json(path);pins[path.relative_to(relative_root).as_posix()]=sha256(path);return value
    native=evidence('result.json');raw=evidence('raw-evidence.json');world=evidence('world-evidence.json')
    original=evidence('n2.scene.json');inputs=evidence('label-input.json');coverage=evidence('world-coverage.json')
    require(native['schema']=='controlled-native-loop-result/1' and native['nativeCalls']==native['opportunities']==6,'NATIVE_CALLS')
    require(raw['completed'] is True and not raw['captureErrors'] and not raw['closeErrors'],'NATIVE_COMPLETION')
    require(raw['processId']==native['processId']==inputs['start']['processId'],'NATIVE_PROCESS')
    require(raw['arm']==native['arm']=='neutral' and raw['model']=='SCRIPTED_RAW_NOT_A_MODEL','COLLECTION_ARM')
    require(world['spec']==spec and world['policy']=='collect' and world['continuousEpisode'] is True
            and world['freshDspPerCue'] is False,'WORLD_BINDING')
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


def source_representation(path,expected):
    raw=Path(path).read_bytes();raw.decode('utf8')
    lf=raw.replace(b'\r\n',b'\n');crlf=lf.replace(b'\n',b'\r\n')
    hashes={name:hashlib.sha256(data).hexdigest() for name,data in (('raw',raw),('LF',lf),('CRLF',crlf))}
    require(A.digest(expected) in hashes.values(),'COLLECTION_SOURCE_CHANGED')
    return {'collectedSha256':expected,'currentSha256':hashes['raw'],'canonicalLfSha256':hashes['LF'],
            'matchedRepresentation':next(name for name,pin in hashes.items() if pin==expected)}


def load_numeric(path,expected_sha):
    path=Path(path);require(sha256(path)==A.digest(expected_sha),'MANIFEST_HASH');manifest=strict_json(path)
    keys(manifest,('schemaVersion','purpose','clock','protocolSha256','labelRuleSha256','behaviorPolicyId',
                   'sourceVersions','e64Binding','measurementProfile','scenes'))
    require(manifest['schemaVersion']==SCHEMA and manifest['purpose']=='synthetic-closed-loop'
            and manifest['clock']=='core-monotonic-ms' and manifest['measurementProfile']==PROFILE,'DATA_CONTRACT')
    require(manifest['protocolSha256']==sha256(HERE/'PROTOCOL.md') and manifest['labelRuleSha256']==sha256(ROOT/'research/affect-live-n1/native-labels.ts'),'SOURCE_RULE_HASH')
    require(manifest['behaviorPolicyId']==W.BEHAVIOR and manifest['e64Binding'] is None,'BEHAVIOR_POLICY')
    M.validate_sources(manifest['sourceVersions'],None);require(manifest['sourceVersions']['native19']=='core-native19/1','NATIVE_VERSION')
    expected={s['sceneId']:s for split in ('train','dev') for s in W.worlds(split,'balanced')}
    ids=set();paths=set()
    require(isinstance(manifest['scenes'],list),'SCENES')
    # Reject every test entry from metadata before resolving/statting any scene path.
    for entry in manifest['scenes']:
        keys(entry,('sceneId','familyId','task','split','path','sha256'))
        require(entry['split'] in ('train','dev'),'TEST_DATA_FORBIDDEN')
        sid=A.identifier(entry['sceneId']);spec=expected.get(sid)
        require(spec is not None and all(entry[k]==spec[k] for k in ('familyId','task','split')),'WORLD_METADATA')
        require(entry['path']==sid+'/action-value.scene.json','SCENE_PATH');A.digest(entry['sha256'])
        require(sid not in ids and entry['path'] not in paths,'DUPLICATE_SCENE');ids.add(sid);paths.add(entry['path'])
    require(ids==set(expected),'STUDY_SIZE')
    root=path.resolve().parent;collection=strict_json(root/'collection-result.json')
    require(collection['completed'] is True and collection['mode']=='collect' and collection['testOpened'] is False
            and collection['totalScenes']==120 and collection['measurementProfile']==PROFILE,'COLLECTION_COMPLETE')
    pins={'collection-result.json':sha256(root/'collection-result.json')}
    bindings={}
    for name,pin in collection['sourcePins'].items():
        require(name in SOURCE_PATHS,'COLLECTION_SOURCE_PATH')
        source=(ROOT/name).resolve();require(source.is_relative_to(ROOT.resolve()),'COLLECTION_SOURCE_PATH')
        bindings[name]=source_representation(source,pin)
    require(collection['sourceVersions']==manifest['sourceVersions'],'COLLECTION_SOURCES')
    splits={'train':[],'dev':[]}
    for entry in manifest['scenes']:
        file=(root/entry['path']).resolve();require(file.is_relative_to(root),'PATH_ESCAPE')
        require(sha256(file)==entry['sha256'],'SCENE_HASH');pins[entry['path']]=entry['sha256']
        scene=validate_scene(strict_json(file),entry,manifest);spec=expected[scene['sceneId']]
        require(scene['startMs']==1000000 and scene['endMs']==1180000 and len(scene['decisions'])==6,'SCENE_TIME')
        require([scene['points'][d['pointIndex']]['asOfMs']-scene['startMs'] for d in scene['decisions']]==spec['opportunitiesMs'],'OPPORTUNITIES')
        require(scene['decisions'][0]['option']==spec['firstAction'],'FIRST_ACTION')
        for i,d in enumerate(scene['decisions'][1:],1):
            value=int.from_bytes(hashlib.sha256(json.dumps([spec['muSeed'],i],separators=(',',':')).encode()).digest()[:4],'big')
            require(d['option']==W.ACTIONS[value%3],'CONTINUATION_MU')
        bind_evidence(scene,file.parent,pins,root,spec);splits[entry['split']].append(scene)
    return manifest,splits,pins,bindings


def summarize_support(scenes):
    heads={name:{'known':0,'positive':0,'negative':0,'masked':0,'uniqueTargets':set(),'sceneMeans':[]} for name in M.HEADS}
    actions={name:{'known':0,'positive':0,'negative':0,'zero':0,'unknown':0,'values':[]} for name in W.ACTIONS}
    for scene in scenes:
        for name,row in heads.items():
            known=[p['labels'][name] for p in scene['points'] if p['labels'][name]['status']=='known']
            row['known']+=len(known);row['masked']+=len(scene['points'])-len(known)
            row['positive']+=sum(v['y']==1 for v in known);row['negative']+=sum(v['y']==0 for v in known)
            row['uniqueTargets'].update((scene['sceneId'],v['targetRef']) for v in known if v['targetRef'] is not None)
            if known:row['sceneMeans'].append(math.fsum(v['y'] for v in known)/len(known))
        first=scene['decisions'][0];value=T.value_targets(scene)[0]['MC'];row=actions[first['option']]
        if value is None:row['unknown']+=1
        else:
            row['known']+=1;row['positive']+=int(value>0);row['negative']+=int(value<0);row['zero']+=int(value==0);row['values'].append(value)
    for row in heads.values():
        row['uniqueTargets']=len(row['uniqueTargets']);means=row.pop('sceneMeans');row['sceneMacroPrior']=math.fsum(means)/len(means) if means else None
    for row in actions.values():
        values=row.pop('values');row['sceneMacroMean']=math.fsum(values)/len(values) if values else None
    return {'forecastHeads':heads,'firstActionReturns':actions}


def prefix_numbers(scene):
    cut=scene['points'][scene['decisions'][0]['pointIndex']]['eventCut'];result=[]
    for event in scene['events'][:cut]:
        result.append({k:v for k,v in event.items() if k!='recordRef'}|{'groups':{
            name:{k:v for k,v in group.items() if k!='measurement'} for name,group in event['groups'].items()}})
    return result


def support_reasons(support):
    # Explicit pre-optimizer interpretation revision; dev support remains diagnostic.
    return ['train:first-return-support:'+action for action,row in support['train']['firstActionReturns'].items()
            if row['unknown'] or not row['positive'] or not row['negative']]


def qualify(splits):
    support={split:summarize_support(rows) for split,rows in splits.items()};reasons=support_reasons(support);pairs={};current=[]
    for split,scenes in splits.items():
        groups={}
        for scene in scenes:
            spec=next(s for s in W.worlds(split,'balanced') if s['sceneId']==scene['sceneId'])
            groups.setdefault((spec['familyId'],spec['historyClearanceSign'],spec['initialDesiredOutcome']),[]).append(scene)
        for (fid,h,g),rows in groups.items():
            require(len(rows)==3 and {s['decisions'][0]['option'] for s in rows}==set(W.ACTIONS),'FIRST_ACTION_BALANCE')
            require(len({encoded_hash(prefix_numbers(s)) for s in rows})==1,'FIRST_PREFIX_UNPAIRED')
            pairs[(fid,h,g)]=rows[0]
    for (fid,h,g),positive in pairs.items():
        if h!=1:continue
        negative=pairs[(fid,-1,g)];entry={'familyId':fid,'goal':g,'groups':{}}
        for name in ('B12','D6'):
            def last(scene):return next((e['groups'][name] for e in reversed(prefix_numbers(scene)) if name in e['groups']),None)
            a,b=last(positive),last(negative)
            entry['groups'][name]={'bothPresent':a is not None and b is not None,'sameMask':a is not None and b is not None and a['mask']==b['mask'],
                'maxObservedDifference':max((abs(x-y) for x,y,m,n in zip(a['values'],b['values'],a['mask'],b['mask']) if m and n),default=None) if a is not None and b is not None else None}
        current.append(entry)
    sizes=[len(s['points']) for rows in splits.values() for s in rows]
    return {'status':'NOT_READY' if reasons else 'READY','reasons':reasons,'support':support,
        'trainOnlyActionMeanBaseline':{a:r['sceneMacroMean'] for a,r in support['train']['firstActionReturns'].items()},
        'qualificationRule':{'documentSha256':sha256(HERE/'TRAINING-CLARIFICATION.md'),
            'revisedAfterDevSupportInspection':True,'beforeAnyOptimizerExecution':True,
            'actionSignSupportGate':'train-only','devSupport':'diagnostic-only',
            'unchangedTestGatesProtocolSha256':sha256(HERE/'PROTOCOL.md')},
        'currentHistoryPairDifferences':current,'maxEvaluationPoints':max(sizes),
        'maxDetachChunks':max((n+255)//256 for n in sizes),'quality':'NOT_EVALUATED','testOpened':False}


def model_config(manifest,arm):
    require(arm in ARMS,'ARM')
    return {'hidden':16,'projection':64,'layers':1,'gainMode':'learned','sourceVersions':manifest['sourceVersions'],
            'e64Binding':None,'measurementProfile':PROFILE,**({'inputUnits':M.INPUT_UNITS} if arm=='units' else {})}


def initialization(manifest,seed):
    result={}
    for arm in ARMS:
        torch.manual_seed(seed);model=A.ActionValueNetwork(model_config(manifest,arm),'MC')
        result[arm]={'parameters':A.parameter_pin(model),'backbone':A.parameter_pin(model.backbone),
                     'value':A.parameter_pin(model.value),'count':sum(p.numel() for p in model.parameters())}
    require(result['raw']==result['units'],'UNPAIRED_INITIALIZATION')
    return result


def prepare(manifest_path,manifest_sha,output):
    output=Path(output);output.mkdir(exist_ok=False)
    receipt={'status':'NOT_READY','optimizerUpdates':0,'testOpened':False,'scope':'numeric eligibility only'}
    try:
        manifest,splits,pins,bindings=load_numeric(manifest_path,manifest_sha)
        report=qualify(splits);receipt.update(report,manifestSha256=manifest_sha,dataSha256=pins,sourceSha256=source_pins(),collectionSourceBindings=bindings)
        # All 5 pairs are initial tensors only. No forward, backward, or optimizer.
        receipt['pairedInitializations']={str(seed):initialization(manifest,seed) for seed in SEEDS}
        compiled={arm:{split:[compile_scene(s,arm) for s in rows] for split,rows in splits.items()} for arm in ARMS}
        def exposure(s):return {'points':len(s['steps']),'events':sum(len(p['events']) for p in s['steps']),
            'groups':{n:sum(n in e['groups'] for p in s['steps'] for e in p['events']) for n in M.GROUPS},
            'reports':[dict(v) for v in s['measurementReports']]}
        for split in splits:
            require([exposure(s) for s in compiled['raw'][split]]==[exposure(s) for s in compiled['units'][split]],'UNPAIRED_COMPILED_EXPOSURE')
        receipt['compiledExposure']={split:{'points':sum(len(s['steps']) for s in rows),
            'events':sum(len(p['events']) for s in rows for p in s['steps']),
            'measurementStatusCounts':{status:sum(v['status']==status for s in rows for v in s['measurementReports'])
                                       for status in ('new','duplicate','out_of_window')}} for split,rows in compiled['raw'].items()}
    except Exception as exc:
        receipt.update(status='NOT_READY',errorType=type(exc).__name__,error=str(exc))
    write_json(output/'qualification.json',receipt)
    return receipt


def fit(arm,seed,manifest,splits,directory,device,receipt,budget):
    torch.manual_seed(seed);rng=random.Random(seed);model=A.ActionValueNetwork(model_config(manifest,arm),'MC').to(device)
    counts=T.counters();receipt.update(state='RUNNING',arm=arm,valueArm='MC',seed=seed,counters=counts,epochs=[],
        parameterCount=sum(p.numel() for p in model.parameters()),initialParameterSha256=A.parameter_pin(model),
        initialBackboneParameterSha256=A.parameter_pin(model.backbone),initialValueParameterSha256=A.parameter_pin(model.value),
        measurementProfile=PROFILE,inputUnits=model.backbone.config.get('inputUnits'))
    train=[compile_scene(s,arm) for s in splits['train']];dev=[compile_scene(s,arm) for s in splits['dev']]
    optimizer=torch.optim.Adam(model.parameters(),lr=.003,weight_decay=0);orders=[]
    for epoch in range(1,17):
        order=list(range(len(train)));rng.shuffle(order);orders.append(order);model.train();losses=[]
        for start in range(0,len(order),16):
            budget();batch=T.pack_batch([train[i] for i in order[start:start+16]],device)
            loss=T.train_batch(model,optimizer,batch,counts,budget,256)
            if loss is not None:losses.append(loss)
        receipt['epochs'].append({'epoch':epoch,'updates':counts['updates'],
            'forecastLoss':math.fsum(x['forecastLoss'] for x in losses)/len(losses) if losses else None,
            'valueLoss':math.fsum(x['valueLoss'] for x in losses)/len(losses) if losses else None,
            'preClipGradientNormMax':max((x['preClipGradientNorm'] for x in losses),default=None)})
    require(counts['updates']==counts['optimizerAttempts']==96 and not counts['optimizerInflight'],'ACTUAL_UPDATE_BUDGET')
    budget();directory.mkdir(exist_ok=False);checkpoint=directory/'terminal.pt'
    A.save_checkpoint(checkpoint,model,seed,96);checkpoint_sha=sha256(checkpoint);selected_sha=A.parameter_pin(model)
    native=A.export_checkpoint(directory/'native',checkpoint,checkpoint_sha,selected_sha)
    metrics,predictions=T.evaluate(model,dev,device,budget);write_json(directory/'dev-predictions.json',predictions)
    receipt.update(state='COMPLETE',selection='fixed-terminal',checkpointSha256=checkpoint_sha,
        selectedParameterSha256=selected_sha,finalBackboneParameterSha256=A.parameter_pin(model.backbone),
        finalValueParameterSha256=A.parameter_pin(model.value),shuffleOrderSha256=encoded_hash(orders),native=native,dev=metrics)
    write_json(directory/'fit.json',receipt);return receipt


def validate_config(config):
    keys(config,('schemaVersion','purpose','sourceSha256','runtime','execution','arms','seeds','training'))
    require(config['schemaVersion']=='affect-input-units-training-v1' and config['purpose']=='synthetic-closed-loop','CONFIG')
    require(config['sourceSha256']==source_pins(),'SOURCE_PINS');keys(config['runtime'],('python','torch'))
    require(config['runtime']=={'python':'.'.join(map(str,sys.version_info[:3])),'torch':torch.__version__},'RUNTIME')
    keys(config['execution'],('device','expectedDeviceName','expectedHost','maxSeconds'));e=config['execution']
    require(isinstance(e['device'],str) and e['device'].startswith('cuda:') and e['device'][5:].isdigit(),'EDGE_DEVICE_REQUIRED')
    require(isinstance(e['expectedDeviceName'],str) and 'RTX PRO 4000' in e['expectedDeviceName'],'EDGE_DEVICE_REQUIRED')
    A.identifier(e['expectedHost']);integer(e['maxSeconds'],1,7200)
    require(config['arms']==list(ARMS) and config['seeds']==list(SEEDS) and config['training']==PLAN,'TRAINING_PLAN')
    return config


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
            sourceSha256=source_pins(),dataSha256=pins,qualificationRule=qualified['qualificationRule'],runtime=config['runtime'],execution=config['execution'],plannedFits=10,plannedUpdates=960)
        write_json(output/'command.json',{'argv':sys.argv,'configSha256':args.config_sha,'manifestSha256':args.manifest_sha,
            'environment':{k:os.environ.get(k) for k in ('TEMP','TMP','TMPDIR','CUBLAS_WORKSPACE_CONFIG')}})
        def budget():require(time.monotonic()-started<=config['execution']['maxSeconds'],'DEADLINE')
        receipt['pairedComparisons']=[]
        for seed in SEEDS:
            pair=[]
            for arm in ARMS:
                budget();row={};receipt['fits'].append(row);pair.append(fit(arm,seed,manifest,splits,output/f'{arm}-seed{seed}',device,row,budget))
            a,b=pair
            require(all(a[k]==b[k] for k in ('parameterCount','initialParameterSha256','initialBackboneParameterSha256',
                    'initialValueParameterSha256','shuffleOrderSha256')),'UNPAIRED_INITIALIZATION')
            require(a['counters']==b['counters'],'UNPAIRED_EXPOSURE')
            receipt['pairedComparisons'].append({'seed':seed,'matchedParametersInitializationExposure':True,
                'rawDevValueMse':a['dev']['valueMse'],'unitsDevValueMse':b['dev']['valueMse'],'qualityGate':'NOT_EVALUATED_ON_DEV'})
        budget();require(sum(r['counters']['updates'] for r in receipt['fits'])==960,'TOTAL_UPDATE_BUDGET')
        require(source_pins()==config['sourceSha256'] and sha256(args.manifest)==args.manifest_sha,'INPUT_CHANGED')
        root=Path(args.manifest).resolve().parent
        require(all(sha256(root/p)==h for p,h in pins.items()),'DATA_CHANGED')
        receipt.update(status='COMPLETE',actualUpdatesThisRun=960);code=0
    except Exception as exc:receipt.update(status='FAILED',errorType=type(exc).__name__,error=str(exc))
    finally:
        receipt['elapsedSeconds']=time.monotonic()-started;write_json(output/'result.json',receipt)
    return code


def main():
    ap=argparse.ArgumentParser(description=__doc__);sub=ap.add_subparsers(dest='command',required=True)
    p=sub.add_parser('prepare')
    for key in ('manifest','manifest-sha','output'):p.add_argument('--'+key,required=True)
    p=sub.add_parser('train')
    for key in ('manifest','manifest-sha','config','config-sha','qualification','qualification-sha','output'):p.add_argument('--'+key,required=True)
    p=sub.add_parser('plan')
    for key in ('device','device-name','expected-host','output'):p.add_argument('--'+key,required=True)
    p.add_argument('--max-seconds',type=int,required=True)
    args=ap.parse_args()
    if args.command=='train':return run(args)
    if args.command=='prepare':
        torch.set_num_threads(1)
        return 0 if prepare(args.manifest,args.manifest_sha,args.output)['status']=='READY' else 1
    config={'schemaVersion':'affect-input-units-training-v1','purpose':'synthetic-closed-loop','sourceSha256':source_pins(),
        'runtime':{'python':'.'.join(map(str,sys.version_info[:3])),'torch':torch.__version__},
        'execution':{'device':args.device,'expectedDeviceName':args.device_name,'expectedHost':args.expected_host,'maxSeconds':args.max_seconds},
        'arms':list(ARMS),'seeds':list(SEEDS),'training':PLAN}
    validate_config(config);write_json(args.output,config);return 0

if __name__=='__main__':raise SystemExit(main())
