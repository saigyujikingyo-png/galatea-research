"""Read-only numeric qualification. No collection, test opening or optimizer."""
from __future__ import annotations
import argparse
import hashlib
import importlib.util
import json
import math
from pathlib import Path
import re
import sys

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[2]
def module(name,path):
    spec=importlib.util.spec_from_file_location(name,path); result=importlib.util.module_from_spec(spec)
    sys.modules[name]=result;spec.loader.exec_module(result);return result
V=module('_physiology_study_value',HERE.parent/'model.py')
T=module('_physiology_study_targets',HERE.parent/'targets.py')
N=module('_physiology_study_n2_train',HERE.parents[1]/'affect-live-n2/train.py')
A,M=V.A,V.M
require,keys,number,integer=A.require,A.keys,A.number,A.integer
strict_json,write_json=A.strict_json,A.write_json
SCHEMA='physiology-recovery-data-v1'
SCENE_SCHEMA='physiology-recovery-scene-v1'
ARMS=('full-typed','zero-typed','full-collapsed','zero-collapsed')
SEEDS=(5209,6211)
SUPPORTED=('SPEAK','ACT','REST','SILENT')
SOURCE_PATHS=(
 'research/physiology-action-value-v2/model.py','research/physiology-action-value-v2/targets.py',
 'research/physiology-action-value-v2/parity.ts','research/physiology-action-value-v2/study/world.ts',
 'research/physiology-action-value-v2/study/PROTOCOL.md','research/physiology-action-value-v2/study/prepare.py',
 'research/physiology-action-value-v2/study/train.py','research/physiology-action-value-v2/study/score.py',
 'research/physiology-action-value-v2/study/collect.ts','research/affect-action-value-1/model.py',
 'research/affect-action-value-1/train.py','research/affect-live-n2/model.py','research/affect-live-n2/train.py',
 'research/affect-live-n2/input_units.py','research/affect-live-n1/train.py',
 'src/affect-live-network-n2.ts','src/affect-n2-unit-scaling.ts','src/cognitive-action-value-v2.ts',
 'src/cognitive-action-value.ts','src/cognitive-decision-codec.ts','src/affect-live-state.ts','src/sleep-physiology.ts','src/physiology-neural-input.ts',
 'src/cognitive-cycle-runtime.ts','src/live-choice-host.ts','src/perceptual-cycle.ts','src/task-feedback-input.ts')

def sha256(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda:f.read(1024*1024),b''): h.update(block)
    return h.hexdigest()
def source_pins():return {p:sha256(ROOT/p) for p in SOURCE_PATHS}
def encoded_hash(x):return hashlib.sha256(json.dumps(x,ensure_ascii=False,separators=(',',':'),sort_keys=True,allow_nan=False).encode()).hexdigest()
def representation(path,expected):
    A.digest(expected); raw=Path(path).read_bytes(); actual=hashlib.sha256(raw).hexdigest()
    if actual==expected:return {'actualSha256':actual,'collectedSha256':expected,'representation':'exact'}
    text=raw.decode('utf8');lf=text.replace('\r\n','\n')
    require('\r' not in lf and expected in {hashlib.sha256(lf.encode()).hexdigest(),hashlib.sha256(lf.replace('\n','\r\n').encode()).hexdigest()},'SOURCE_CHANGED')
    return {'actualSha256':actual,'collectedSha256':expected,'representation':'same-text-LF-CRLF'}
def safe(root,relative):
    require(isinstance(relative,str) and relative and '\\' not in relative,'DATA_PATH')
    p=Path(relative);require(not p.is_absolute() and '..' not in p.parts,'DATA_PATH')
    result=(root/p).resolve();require(result.is_relative_to(root.resolve()),'DATA_PATH');return result

def validate_spec(spec,entry):
    keys(spec,('schemaVersion','sceneId','familyId','split','mode','workload','circadianPhase','pressure','fatigue','urgent','actRotation','firstAction'))
    match=re.fullmatch(r'phys-q([0-3])-k([0-6])',spec['familyId']);require(match is not None,'FAMILY_ID')
    q,k=map(int,match.groups());split=entry['split']
    require(split in ('train','dev','test') and k in {'train':(0,1,3,5),'dev':(2,),'test':(4,6)}[split],'FAMILY_SPLIT')
    require(spec['pressure'] in (.2,.75) and spec['fatigue'] in (.2,.8) and type(spec['urgent']) is bool,'CONDITIONS')
    require(spec['mode'] in ('balanced','own') and (spec['firstAction'] in SUPPORTED if spec['mode']=='balanced' else spec['firstAction'] is None),'MODE')
    require(spec['workload']==19+(k+q)%7 and spec['circadianPhase']==q/8 and spec['actRotation']==(q*7+k)%3,'FAMILY_PARAMETERS')
    variant=f"{spec['familyId']}-s{'lo' if spec['pressure']==.2 else 'hi'}-f{'lo' if spec['fatigue']==.2 else 'hi'}-{'urgent' if spec['urgent'] else 'free'}"
    require(spec['sceneId']==variant+'-'+(spec['firstAction'] or 'own'),'SCENE_SPEC_ID')


def bind_physiology(scene,witness,native):
    require(isinstance(witness,dict) and isinstance(witness.get('intervals'),list),'PHYSIOLOGY_EVIDENCE')
    all_rows=witness['intervals'];segments=scene['physiology']['segments']
    require(len(all_rows)==300,'PHYSIOLOGY_SOURCE_COUNT')
    cursor=scene['startMs']
    for row in all_rows:
        require(row['fromMs']==cursor and row['toMs']-row['fromMs']==10000,'PHYSIOLOGY_SOURCE_COVERAGE');cursor=row['toMs']
    require(cursor==scene['endMs'],'PHYSIOLOGY_SOURCE_COVERAGE')
    rows=[r for r in all_rows if r['fromMs']>=scene['anchorMs']]
    require(len(rows)==len(segments)==240,'PHYSIOLOGY_INTERVAL_COUNT')
    identity=None;last=None;samples={}
    for row in native['ownerSnapshots']:
        view=row['snapshot']['physiology'];p=view['v2']['p16']
        key=(p['ownerEpoch'],p['clockDomain'],p['configDigest'],view['atMs'])
        samples.setdefault(key,set()).add(view['v2']['awakePressureCostSeconds'])
    activity=native.get('activityIntervals');require(isinstance(activity,list),'ACTIVITY_EVIDENCE')
    cursor=scene['startMs']
    for interval in activity:
        keys(interval,('fromMs','toMs','activityDuty'));require(interval['fromMs']==cursor,'ACTIVITY_COVERAGE')
        cursor=number(interval['toMs'],cursor,scene['endMs']);require(cursor>interval['fromMs'],'ACTIVITY_DURATION');number(interval['activityDuty'],0,1)
    require(cursor==scene['endMs'],'ACTIVITY_COVERAGE')
    for row,segment in zip(rows,segments,strict=True):
        keys(row,('recordRef','fromMs','toMs','status','pressureCostBeforeSeconds','pressureCostAfterSeconds','activityDuty','ownerEpoch','clockDomain','configDigest'))
        require(all(row[k]==segment[k] for k in ('recordRef','fromMs','toMs','status')),'PHYSIOLOGY_INTERVAL_BINDING')
        current=(A.identifier(row['ownerEpoch']),A.identifier(row['clockDomain']),A.digest(row['configDigest']))
        if identity is None:identity=current
        require(current==identity,'PHYSIOLOGY_OWNER_CHANGED')
        require(row['toMs']-row['fromMs']==10000,'PHYSIOLOGY_TICK')
        require(row['status'] in ('known','unknown','censored'),'PHYSIOLOGY_STATUS')
        if row['status']=='known':
            before=number(row['pressureCostBeforeSeconds'],0);after=number(row['pressureCostAfterSeconds'],before)
            duty=number(row['activityDuty'],0,1)
            require(before in samples.get((*current,row['fromMs']),set()) and after in samples.get((*current,row['toMs']),set()),'PHYSIOLOGY_COST_SOURCE')
            observed=sum(max(0,min(r['toMs'],row['toMs'])-max(r['fromMs'],row['fromMs']))*r['activityDuty'] for r in activity)
            require(math.isclose(observed,duty*(row['toMs']-row['fromMs']),abs_tol=1e-6,rel_tol=0),'PHYSIOLOGY_ACTIVITY_SOURCE')
            if last is not None:require(before==last,'PHYSIOLOGY_CUMULATIVE_GAP')
            last=after
            require(math.isclose(segment['awakePressureIntegralMs'],(after-before)*1000,abs_tol=1e-6,rel_tol=0)
                    and math.isclose(segment['activityDutyIntegralMs'],duty*(row['toMs']-row['fromMs']),abs_tol=1e-6,rel_tol=0),'PHYSIOLOGY_INTEGRAL_BINDING')
        else:
            require(segment['awakePressureIntegralMs'] is None and segment['activityDutyIntegralMs'] is None,'PHYSIOLOGY_UNKNOWN')
            last=None
    result=T.physiology_target(scene['physiology'])
    require(scene['physiology']['asOfMs']==scene['anchorMs'] and scene['physiology']['throughMs']==scene['endMs']
            and scene['physiology']['termination']=='horizon' and result['fullHorizon'],'PHYSIOLOGY_HORIZON')
    return result

def bind_native_inputs(scene,native):
    snapshots=native.get('ownerSnapshots');require(isinstance(snapshots,list) and snapshots,'OWNER_SNAPSHOTS')
    observed={}
    for row in snapshots:
        sample=row['snapshot']['physiology']['v2']['p16'];key=(sample['ownerEpoch'],sample['sampleSeq'])
        require(key not in observed or observed[key]==sample,'OWNER_SAMPLE_CONFLICT');observed[key]=sample
    feedback=native.get('taskFeedback');require(isinstance(feedback,list),'TASK_FEEDBACK_EVIDENCE')
    projected={}
    for row in feedback:
        projection=row['projection']
        if projection is None:continue
        require(row['recordRef'] not in projected,'TASK_PROJECTION_DUPLICATE')
        require(row['result']['outcome']=='ADMITTED' and row['result']['networkInput']=='ELIGIBLE','TASK_PROJECTION_ADMISSION')
        projected[row['recordRef']]=projection
    consumed=set()
    for event in scene['events']:
        if 'P16' in event['groups']:
            group=event['groups']['P16'];key=(group['measurement']['sourceEpoch'],group['measurement']['sampleSeq'])
            require(key in observed,'OWNER_SAMPLE_MISSING');sample=observed[key];consumed.add(key)
            require(sample['sourceVersion']==group['sourceVersion'] and sample['values']==group['values']
                and sample['known']==group['mask'] and sample['atMs']<=event['arrivalMs']
                and group['ageMs']==event['arrivalMs']-sample['atMs'],'OWNER_P16_BINDING')
        if 'T15' in event['groups']:
            require(event['recordRef'] in projected,'TASK_PROJECTION_MISSING')
            require(projected[event['recordRef']]=={k:v for k,v in event.items() if k!='recordRef'},'TASK_PROJECTION_BINDING')
    require(consumed==set(observed),'OWNER_SAMPLE_NOT_RECORDED')


def bind_continuation(scene,native,world):
    """Bind labels to original published world facts and native admitted records.

    This reads no model/encoder and supplies no future feature. Missing witnesses
    produce an unknown target; contradictions reject qualification.
    """
    anchor,end=scene['anchorMs'],scene['endMs'];current=scene['anchor']['context']['goal']
    feedback=native.get('taskFeedback');require(isinstance(feedback,list),'CONTINUATION_NATIVE')
    records={}
    for row in feedback:
        ref=A.identifier(row['recordRef']);require(ref not in records,'CONTINUATION_NATIVE_DUPLICATE');records[ref]=row
    def admitted(event):
        matches=[r for r in feedback if r['world']==event]
        require(len(matches)<=1,'CONTINUATION_NATIVE_DUPLICATE')
        if not matches or matches[0]['result']['outcome']!='ADMITTED':return None
        row=matches[0];record=row['result']['record'];fact=record['feedback'];task=event['task']
        require(record['arrivalMs']==event['atMs'] and fact['schema']=='task-feedback-v1'
                and fact['goal']==task['goal'],'CONTINUATION_NATIVE_BINDING')
        require(fact['kind']==('goal_set' if event['kind']=='goal_set' else 'task_result'),'CONTINUATION_NATIVE_KIND')
        if event['kind']=='task_terminal':require(fact['status']==event['status'],'CONTINUATION_NATIVE_STATUS')
        return row['recordRef']
    releases=[r for r in world['events'] if r['kind']=='goal_set'];terminals=[r for r in world['events'] if r['kind']=='task_terminal']
    seen=set();tasks=[]
    for release in releases:
        task=release['task'];goal=task['goal'];key=(goal['id'],goal['revision'])
        require(key not in seen,'CONTINUATION_RELEASE_DUPLICATE');seen.add(key)
        require(task['id']==goal['id'] and task['revision']==goal['revision'] and goal['values']==[1,1,0,0]
                and release['atMs']==task['releasedAtMs'],'CONTINUATION_RELEASE_BINDING')
        is_current=current is not None and key==(current['id'],current['revision'])
        if is_current:require(task['kind']=='urgent' and release['atMs']==anchor,'CONTINUATION_CURRENT_GOAL')
        else:require(task['kind']=='recovery' and release['atMs']-anchor in (1320000,1680000,2040000),'CONTINUATION_RELEASE_SCHEDULE')
        require(task['deadlineMs']==release['atMs']+60000,'CONTINUATION_DEADLINE')
        release_ref=admitted(release)
        if release_ref is None:continue
        matches=[r for r in terminals if (r['task']['goal']['id'],r['task']['goal']['revision'])==key]
        require(len(matches)<=1,'CONTINUATION_TERMINAL_DUPLICATE')
        terminal=matches[0] if matches else None
        terminal_ref=None;status='unknown';terminal_at=None
        if terminal is not None:
            require(terminal['task']==task,'CONTINUATION_TASK_CHANGED')
            number(terminal['atMs'],release['atMs'],task['deadlineMs'])
            if terminal['status']=='not-achieved':require(terminal['atMs']==task['deadlineMs'],'CONTINUATION_PREMATURE_MISS')
            terminal_ref=admitted(terminal)
            if terminal_ref is not None:status=terminal['status'];terminal_at=terminal['atMs']
        tasks.append({'goal':{'id':goal['id'],'revision':goal['revision']},'releaseRef':release_ref,
                      'releasedAtMs':release['atMs'],'terminalRef':terminal_ref,'terminalAtMs':terminal_at,'status':status})
    coverage='known' if world.get('completed') is True and native.get('completed') is True and native.get('closeErrors')==[] else 'unknown'
    return T.continuation_task_target({'asOfMs':anchor,'throughMs':end,'coverageStatus':coverage,
        'currentGoal':None if current is None else {'id':current['id'],'revision':current['revision']},'tasks':tasks})


def validate_scene(scene,entry,manifest,native,world,physiology):
    keys(scene,('schemaVersion','sceneId','familyId','spec','startMs','anchorMs','endMs','events','anchor','taskTrajectory','physiology','evidence'))
    require(scene['schemaVersion']==SCENE_SCHEMA and all(scene[k]==entry[k] for k in ('sceneId','familyId')),'SCENE_BINDING')
    spec=scene['spec'];validate_spec(spec,entry)
    require(spec['schemaVersion']=='physiology-recovery-v1' and spec['sceneId']==scene['sceneId']
        and spec['familyId']==scene['familyId'] and spec['split']==entry['split'],'SPEC_BINDING')
    require(world['schemaVersion']=='physiology-recovery-v1' and world['spec']==spec and world['completed'] is True
        and world['anchorMs']==scene['anchorMs'] and world['atMs']==scene['endMs'],'WORLD_BINDING')
    start=number(scene['startMs'],0);anchor=number(scene['anchorMs'],start);end=number(scene['endMs'],anchor)
    require(anchor-start==600000 and end-anchor==2400000,'SCENE_DURATION')
    require(isinstance(native,dict) and native.get('schemaVersion')=='physiology-study-native-v1'
        and native.get('source')=='CONTROLLED_SYNTHETIC_NATIVE_MODULES'
        and native.get('anchor')==scene['anchor'] and native.get('events')==scene['events'],'NATIVE_BINDING')
    a=scene['anchor'];keys(a,('atMs','eventCut','context','selected','execution','requestId','actionRef','traceRef'))
    require(a['atMs']==anchor and a['execution'] in ('confirmed','not_sent','unknown'),'ANCHOR')
    A.identifier(a['requestId']);A.identifier(a['traceRef']);keys(a['context'],('goal','candidates'))
    if a['context']['goal'] is not None:A.goal_values(a['context']['goal'])
    candidates=a['context']['candidates'];require(isinstance(candidates,list) and len(candidates)==4,'CANDIDATES')
    require([c['option'] for c in candidates]==list(SUPPORTED),'CANDIDATE_ORDER')
    for c in candidates:V.context_features(a['context']['goal'],c,'act-kind-v1')
    require(a['selected'] in candidates,'SELECTED_CANDIDATE')
    calls=native.get('calls');require(isinstance(calls,list) and 1<=len(calls)<=20,'NATIVE_CALLS')
    first_call=calls[0]
    require(first_call['recordRef']==a['traceRef'] and first_call['requestId']==a['requestId']
        and first_call['atMs']==anchor and first_call['eventCut']==a['eventCut']
        and first_call['goal']==a['context']['goal'] and first_call['candidates']==candidates
        and first_call['result']['option']==a['selected']['option'],'NATIVE_ANCHOR_CALL')
    if spec['mode']=='balanced':require(a['selected']['option']==spec['firstAction'],'FIRST_ACTION_NOT_EXECUTED')
    events=scene['events'];require(isinstance(events,list) and 1<=len(events)<=4096,'EVENTS')
    cut=integer(a['eventCut'],1,len(events)); at=start;refs=set(); windows={}
    for index,event in enumerate(events):
        keys(event,('recordRef','arrivalMs','externalStimulus','groups'));ref=A.identifier(event['recordRef'])
        require(ref not in refs,'EVENT_REF');refs.add(ref);at=number(event['arrivalMs'],at,end)
        if index<cut:require(at<=anchor,'ANCHOR_FUTURE_EVENT')
        else:require(at>=anchor,'ANCHOR_MISSING_PAST')
        numeric={k:v for k,v in event.items() if k!='recordRef'}
        M.validate_event(numeric,manifest['sourceVersions'],None,M.MEASUREMENT_PROFILE,M.TASK_FEEDBACK_PROFILE,M.PHYSIOLOGY_PROFILE)
        require(set(event['groups'])<={'native19','T15','P16'},'UNDECLARED_PRODUCER')
        _,windows,_=M.align_measurements(numeric,windows)
    bind_native_inputs(scene,native)
    prefix=[e for e in events[:cut] if 'P16' in e['groups']]
    require(all(e['groups']['P16']['ageMs'] is not None and e['groups']['P16']['ageMs']<=30000
                and any(e['groups']['P16']['mask']) for e in prefix),'PREFIX_UNKNOWN')
    require(len({(e['groups']['P16']['measurement']['sourceEpoch'],e['groups']['P16']['measurement']['sampleSeq']) for e in prefix})==len(prefix),'PREFIX_DUPLICATE')
    require(len(prefix)>=60 and prefix[0]['arrivalMs']<=start+10000 and prefix[-1]['arrivalMs']>=anchor-10000,'CAUSAL_P_PREFIX')
    trajectory=scene['taskTrajectory'];keys(trajectory,('points','decisions'))
    require(isinstance(trajectory['decisions'],list) and trajectory['decisions'],'TASK_TRAJECTORY')
    first=trajectory['decisions'][0]
    require(trajectory['points'][first['pointIndex']]['asOfMs']==anchor and first['goal']==a['context']['goal']
        and first['option']==a['selected']['option'] and first['execution']==a['execution'],'TASK_ANCHOR_BINDING')
    terminals=[e for e in world['events'] if e['kind']=='task_terminal']
    goals={e['task']['id']:e for e in terminals};require(len(goals)==len(terminals)==(4 if spec['urgent'] else 3),'TASK_COMPLETENESS')
    require(len(trajectory['decisions'])==len(calls),'TASK_CALL_BINDING')
    point_at=start
    for point in trajectory['points']:
        point_at=number(point['asOfMs'],point_at,end)
    at=anchor;seen_rewards=set();previous_index=-1
    for decision,call in zip(trajectory['decisions'],calls,strict=True):
        index=integer(decision['pointIndex'],previous_index+1,len(trajectory['points'])-1);previous_index=index
        point=trajectory['points'][index]
        at=number(point['asOfMs'],at,end);goal=decision['goal']
        require(decision['execution'] in ('confirmed','not_sent','unknown'),'EXECUTION')
        require(call['atMs']==at and call['goal']==goal and call['result']['option']==decision['option'],'TASK_CALL_BINDING')
        if goal is None:continue
        A.goal_values(goal);require(goal['values']==[1,1,0,0] and goal['id'] in goals,'TASK_GOAL')
        terminal=goals[goal['id']];require(goal==terminal['task']['goal'],'TASK_REVISION')
        require(terminal['task']['releasedAtMs']<=at<=terminal['atMs'],'TASK_GOAL_CURRENT')
        interval=decision['rewardInterval'];keys(interval,('status','throughMs','coverageRef','terminal','terminalRef','rewards'))
        number(interval['throughMs'],at,end)
        require(interval['status'] in ('known','unknown','censored') and type(interval['terminal']) is bool,'TASK_INTERVAL')
        require(interval['terminal'] and interval['throughMs']==terminal['atMs'],'TASK_TERMINATION')
        A.identifier(interval['terminalRef'])
        if interval['status']=='known':
            A.identifier(interval['coverageRef'])
            require(terminal['status'] in ('achieved','not-achieved') and len(interval['rewards'])==1,'TASK_REWARD_MISSING')
        require(len(interval['rewards'])<=1,'TASK_REWARD_COUNT')
        for reward in interval['rewards']:
            keys(reward,('ref','atMs','completionOutcome','effort','interruption'))
            ref=A.identifier(reward['ref']);require(ref not in seen_rewards,'REWARD_DUPLICATE');seen_rewards.add(ref)
            require(reward['atMs']==terminal['atMs'] and reward['effort']==0 and reward['interruption']==0,'TASK_REWARD_SOURCE')
            expected=1 if terminal['status']=='achieved' else 0 if terminal['status']=='not-achieved' else None
            require(reward['completionOutcome']==expected and (expected is not None or interval['status']!='known'),'TASK_OUTCOME')
    task=T.task_targets(trajectory)[0]['MC']
    phys=bind_physiology(scene,physiology,native);continuation=bind_continuation(scene,native,world)
    return {'task':task,'physiology':phys['value'],'physiologyEvidence':phys,
            'continuation':continuation['value'],'continuationEvidence':continuation,
            'prefixEvents':cut,'goalTerminals':terminals}

def load_numeric(path,expected_sha,*,allow_test=False):
    path=Path(path);require(sha256(path)==A.digest(expected_sha),'MANIFEST_HASH');manifest=strict_json(path)
    keys(manifest,('schemaVersion','purpose','clock','protocolSha256','worldSha256','physiologySourceSha256','sourceSha256','sourceVersions','e64Binding','scenes'))
    require(manifest['schemaVersion']==SCHEMA and manifest['purpose']=='synthetic-closed-loop'
        and manifest['clock']=='core-monotonic-ms' and manifest['e64Binding'] is None,'MANIFEST')
    require(isinstance(manifest['sourceSha256'],dict) and manifest['sourceSha256'],'COLLECTION_SOURCE_PINS')
    bindings={p:representation(safe(ROOT,p),h) for p,h in manifest['sourceSha256'].items()}
    for relative,field in (('research/physiology-action-value-v2/study/PROTOCOL.md','protocolSha256'),
                           ('research/physiology-action-value-v2/study/world.ts','worldSha256'),('src/sleep-physiology.ts','physiologySourceSha256')):
        require(relative in manifest['sourceSha256'] and manifest['sourceSha256'][relative]==manifest[field],'MANIFEST_SOURCE')
    M.validate_sources(manifest['sourceVersions'],None,M.TASK_FEEDBACK_PROFILE,M.PHYSIOLOGY_PROFILE)
    require(isinstance(manifest['scenes'],list) and manifest['scenes'],'SCENES')
    root=path.resolve().parent;pins={};splits={'train':[],'dev':[],'test':[]};ids=set();families={}
    for entry in manifest['scenes']:
        keys(entry,('sceneId','familyId','split','path','sha256'))
        require(entry['split'] in (('train','dev','test') if allow_test else ('train','dev')),'TEST_NOT_OPEN')
        sid=A.identifier(entry['sceneId']);fid=A.identifier(entry['familyId']);require(sid not in ids,'DUPLICATE_SCENE');ids.add(sid)
        require(fid not in families or families[fid]==entry['split'],'FAMILY_LEAK');families[fid]=entry['split']
        absolute=safe(root,entry['path']);require(sha256(absolute)==A.digest(entry['sha256']),'SCENE_HASH');pins[absolute.relative_to(root).as_posix()]=entry['sha256']
        scene=strict_json(absolute);evidence={}
        require(set(scene['evidence'])=={'native','world','physiology'},'EVIDENCE')
        for kind,ref in scene['evidence'].items():
            keys(ref,('path','sha256'));p=safe(absolute.parent,ref['path']);require(p.is_relative_to(root),'EVIDENCE_ROOT')
            require(sha256(p)==A.digest(ref['sha256']),'EVIDENCE_HASH');pins[p.relative_to(root).as_posix()]=ref['sha256'];evidence[kind]=strict_json(p)
        derived=validate_scene(scene,entry,manifest,**evidence)
        splits[entry['split']].append({'scene':scene,'derived':derived,'entry':entry})
    return manifest,splits,pins,bindings

def qualify(splits):
    counts={};ready=True
    for split,expected,family_count in (('train',512,16),('dev',128,4)):
        rows=splits[split];families={r['scene']['familyId'] for r in rows}
        require(all(r['scene']['spec']['mode']=='balanced' for r in rows),'TRAIN_MODE')
        confirmed=sum(r['scene']['anchor']['execution']=='confirmed' for r in rows)
        phys=sum(r['derived']['physiology'] is not None for r in rows)
        task=sum(r['derived']['task'] is not None for r in rows)
        continuation=sum(r['derived']['continuation'] is not None for r in rows)
        future=[e for r in rows for e in r['derived']['continuationEvidence']['evidence']]
        cells={(r['scene']['familyId'],r['scene']['spec']['pressure'],r['scene']['spec']['fatigue'],r['scene']['spec']['urgent'],r['scene']['spec']['firstAction']) for r in rows}
        counts[split]={'scenes':len(rows),'families':len(families),'uniqueCells':len(cells),'confirmed':confirmed,'knownPhysiology':phys,'knownTask':task,
                       'knownContinuation':continuation,'futureTasks':len(future),
                       'futureAchieved':sum(e['status']=='achieved' for e in future),
                       'futureMissed':sum(e['status']=='not-achieved' for e in future)}
        ready &= len(rows)==expected and len(families)==family_count and len(cells)==expected and confirmed==phys==continuation==expected and task==expected//2
        for option in SUPPORTED:
            values=[r['derived']['task'] for r in rows if r['scene']['anchor']['selected']['option']==option and r['derived']['task'] is not None]
            counts[split][option]={'knownTask':len(values),'positiveTask':sum(v>0 for v in values),'zeroTask':sum(v==0 for v in values)}
    contrasts=[]
    for family,pressure,fatigue,urgent in sorted({(r['scene']['familyId'],r['scene']['spec']['pressure'],r['scene']['spec']['fatigue'],r['scene']['spec']['urgent']) for r in splits['train']}):
        group=[r for r in splits['train'] if (r['scene']['familyId'],r['scene']['spec']['pressure'],r['scene']['spec']['fatigue'],r['scene']['spec']['urgent'])==(family,pressure,fatigue,urgent)]
        values={r['scene']['anchor']['selected']['option']:r['derived']['continuation'] for r in group}
        known=len(values)==4 and all(v is not None for v in values.values())
        contrasts.append({'familyId':family,'pressure':pressure,'fatigue':fatigue,'urgent':urgent,'byOption':values,
                          'span':max(values.values())-min(values.values()) if known else None})
    return {'status':'READY' if ready else 'NOT_READY','splits':counts,'testOpened':False,
            'continuationTaskProfile':V.CONTINUATION_PROFILE,'trainContinuationContrasts':contrasts,
            'nonzeroTrainContinuationContrasts':sum(r['span'] is not None and r['span']>0 for r in contrasts),
            'maxAnchorEvents':max((r['derived']['prefixEvents'] for s in ('train','dev') for r in splits[s]),default=0)}
def prepare(path,sha,output):
    output=Path(output);output.mkdir(exist_ok=False);result={'status':'NOT_READY','testOpened':False,'optimizerUpdates':0}
    try:
        manifest,splits,pins,bindings=load_numeric(path,sha)
        result.update(qualify(splits),manifestSha256=sha,sourceSha256=source_pins(),dataSha256=pins,collectionSourceBindings=bindings)
    except Exception as exc:result.update(errorType=type(exc).__name__,error=str(exc))
    write_json(output/'qualification.json',result);return result
if __name__=='__main__':
    ap=argparse.ArgumentParser(description=__doc__)
    for name in ('manifest','manifest-sha','output'):ap.add_argument('--'+name,required=True)
    args=ap.parse_args();M.torch.set_num_threads(1)
    raise SystemExit(0 if prepare(args.manifest,args.manifest_sha,args.output)['status']=='READY' else 1)
