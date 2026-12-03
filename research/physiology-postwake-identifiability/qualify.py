"""Read new train/dev native witnesses; no optimizer, model import or heldout path."""
from __future__ import annotations
import argparse
import copy
import hashlib
import importlib.util
import itertools
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
module = importlib.util.spec_from_file_location('_postwake_original_targets', HERE.parent/'physiology-action-value-v2/targets.py')
T = importlib.util.module_from_spec(module); module.loader.exec_module(T)
ACTIONS = ('SPEAK', 'ACT', 'REST', 'SILENT')
FAMILIES = {'pwi-train-a': (2,16,28), 'pwi-train-b': (4,18,30), 'pwi-train-c': (2,20,32),
            'pwi-train-d': (4,16,34), 'pwi-dev-e': (2,18,34), 'pwi-dev-f': (4,20,28)}

def require(value, code):
    if not value: raise ValueError(code)

def sha(path): return hashlib.sha256(Path(path).read_bytes()).hexdigest()
def load(path):
    def invalid(value): raise ValueError('NONFINITE_JSON_'+value)
    return json.loads(Path(path).read_text(encoding='utf-8'), parse_constant=invalid)
def inside(root, name):
    p = Path(name); require(not p.is_absolute(), 'ABSOLUTE_EVIDENCE')
    full = (root/p).resolve(); require(full.is_relative_to(root.resolve()) and full.is_file(), 'EVIDENCE_PATH')
    return full

def input_key(scene, native, *, remove_fatigue=False):
    """Only ignore opaque P epoch across independent owners; preserve seq/time/known/all other values."""
    call = next(c for c in native['calls'] if c['recordRef'] == scene['anchor']['traceRef'])
    events = copy.deepcopy(scene['events'][:scene['anchor']['eventCut']])
    for event in events:
        event.pop('recordRef', None)
        p = event['groups'].get('P16')
        if p is not None:
            p['measurement']['sourceEpoch'] = '<independent-owner>'
            if remove_fatigue: p['values'][1] = '<F-only-intervention>'
    return {'startMs':scene['startMs'], 'anchorMs':scene['anchorMs'], 'events':events,
            'context':scene['anchor']['context'], 'mask':call['result']['observation']['diagnostic']['decision']['mask']}

def returns(scene, native, world):
    """Null current task is not a known zero; fixed three future tasks use their actual journal references."""
    require(scene['anchor']['context']['goal'] is None, 'ANCHOR_GOAL')
    tasks = []
    for release in [e for e in world['events'] if e['kind'] == 'goal_set']:
        task = release['task']; key = (task['id'], task['revision'])
        terminal = next((e for e in world['events'] if e['kind'] == 'task_terminal'
                         and (e['task']['id'],e['task']['revision']) == key), None)
        release_row = next(r for r in native['taskFeedback'] if r['world'] == release)
        terminal_row = next((r for r in native['taskFeedback'] if r['world'] == terminal), None) if terminal else None
        tasks.append({'goal':{'id':task['id'],'revision':task['revision']}, 'releaseRef':release_row['recordRef'],
          'releasedAtMs':release['atMs'], 'terminalRef':None if terminal_row is None else terminal_row['recordRef'],
          'terminalAtMs':None if terminal is None else terminal['atMs'], 'status':'unknown' if terminal is None else terminal['status']})
    physiology = T.physiology_target(scene['physiology'])
    continuation = T.continuation_task_target({'asOfMs':scene['anchorMs'],'throughMs':scene['endMs'],
        'coverageStatus':'known','currentGoal':None,'tasks':tasks})
    known = physiology['status'] == continuation['status'] == 'known'
    return {'task':None, 'taskStatus':'NOT_APPLICABLE', 'physiology':physiology,'continuation':continuation,
        'combined':max(-1,min(1,physiology['value']+continuation['value'])) if known else None,
        'status':'known' if known else 'unknown'}

def validate_scene(path, expected_sha=None):
    path = Path(path); root = path.parent
    if expected_sha is not None: require(sha(path) == expected_sha, 'SCENE_SHA')
    scene = load(path); require(scene['schemaVersion'] == 'physiology-postwake-scene-v1', 'SCENE_FORMAT')
    data = {}
    for key in ('native','world','physiology'):
        row = scene['evidence'][key]; p = inside(root,row['path']); require(sha(p) == row['sha256'],'EVIDENCE_SHA'); data[key]=load(p)
    native, world, physical = data['native'], data['world'], data['physiology']
    spec = scene['spec']; require(spec == world['spec'], 'WORLD_SPEC')
    require(native['completed'] is True and not native['closeErrors'] and world['completed'] is True, 'INCOMPLETE')
    require(native['events'] == scene['events'] and native['anchor'] == scene['anchor'], 'NATIVE_BINDING')
    start, cut, end = scene['startMs'],scene['anchorMs'],scene['endMs']
    require(cut-start == 1260000 and end-cut == 2400000 and world['atMs'] == end, 'CUT_HORIZON')
    require(native['originalSession'] == {'startMs':start,'timeBasis':'CORE_MONOTONIC_MS'},'SESSION')
    require(len(native['calls']) == len(native['posts']) == native['actualCalls'] == native['finalHost']['callsConsumed'] <= 21,'CALLS')
    require(not native['finalHost']['actualPending'] and native['noModelOrMedia'] is True,'SETTLEMENT')
    require(len(native['opportunities']) == 21,'OPPORTUNITY_COUNT')
    require(len(physical['intervals']) == 366 and len(scene['physiology']['segments']) == 240,'INTERVALS')
    current = start; tail = []
    for row in physical['intervals']:
        require(row['fromMs'] == current and row['toMs']-current == 10000,'INTERVAL_COVERAGE'); current=row['toMs']
        known = row['status'] == 'known'
        if row['fromMs'] >= cut:
            tail.append({'recordRef':row['recordRef'],'fromMs':row['fromMs'],'toMs':row['toMs'],'status':row['status'],
              'awakePressureIntegralMs':(row['pressureCostAfterSeconds']-row['pressureCostBeforeSeconds'])*1000 if known else None,
              'activityDutyIntegralMs':row['activityDuty']*10000 if known else None})
    require(current == end and tail == scene['physiology']['segments'],'PHYSIOLOGY_BINDING')
    snapshots = {r['snapshot']['physiology']['atMs']:r['snapshot']['physiology'] for r in native['ownerSnapshots']}
    for row in physical['intervals']:
        left, right = snapshots[row['fromMs']]['v2'], snapshots[row['toMs']]['v2']
        require(row['pressureCostBeforeSeconds']==left['awakePressureCostSeconds']
          and row['pressureCostAfterSeconds']==right['awakePressureCostSeconds']
          and row['ownerEpoch']==right['p16']['ownerEpoch'] and row['clockDomain']==right['p16']['clockDomain']
          and row['configDigest']==right['p16']['configDigest'],'INTERVAL_OWNER')
        observed=[r for r in native['activityIntervals'] if r['fromMs']>=row['fromMs'] and r['toMs']<=row['toMs'] and r['toMs']>r['fromMs']]
        require(observed and observed[0]['fromMs']==row['fromMs'] and observed[-1]['toMs']==row['toMs']
          and all(observed[i-1]['toMs']==r['fromMs'] for i,r in enumerate(observed) if i),'ACTIVITY_COVERAGE')
        duty=None if any(r['activityDuty'] is None for r in observed) else sum(r['activityDuty']*(r['toMs']-r['fromMs']) for r in observed)/10000
        require(duty==row['activityDuty'] and row['status']==('unknown' if duty is None else 'known'),'ACTIVITY_BINDING')
    samples = {r['recordRef']:r['snapshot']['physiology']['v2']['p16'] for r in native['ownerSnapshots']}
    for e in scene['events']:
        if 'P16' in e['groups']:
            p = samples[e['recordRef']]; g=e['groups']['P16']
            require(g == {'sourceVersion':p['sourceVersion'],'values':p['values'],'mask':p['known'],
              'ageMs':e['arrivalMs']-p['atMs'],'measurement':{'sourceEpoch':p['ownerEpoch'],'sampleSeq':p['sampleSeq']}},'OWNER_P_BINDING')
    refs = {c['recordRef']:c for c in native['calls']}; anchor=scene['anchor']; call=refs[anchor['traceRef']]
    require(call['index'] == 0 and call['atMs'] == cut and call['eventCut'] == anchor['eventCut']
      and call['goal'] == anchor['context']['goal'] is None and call['candidates'] == anchor['context']['candidates'],'CAPTURE_BINDING')
    require(anchor['selected'] == {'option':spec['firstAction'],'act':'ENTER_SLEEP' if spec['firstAction']=='ACT' else None},'FIRST_ACTION')
    for c in native['calls']:
        result=c['result']; diagnostic=result['observation']['diagnostic']; trace=diagnostic['decision']
        require(result['kind']=='SELECTED' and diagnostic['status']=='AVAILABLE' and diagnostic['requestId']==c['requestId'],'HOST_RESULT')
        require(trace['selection']['status']=='SELECTED' and trace['selection']['effectiveMask'][result['option']],'SELECTED_MASK')
        require(all(x==.5 for x in trace['modulation'].values()) and 'actionValueV2' not in trace and 'affect' not in trace,'SCRIPTED_NEUTRAL')
        require(all(trace['mask'][a] is True for a in ACTIONS),'LEGAL_CANDIDATES')
        require(c['beforeSleep']['v2']['episode'] is None and c['beforeSleep']['physiology']['v2']['state']=='AWAKE','SLEEP_CALL')
        require(c['posts']['to']-c['posts']['from']==1 and 'readContinuation' not in result,'UNEXPECTED_CHILD')
        expected_act='ENTER_SLEEP' if c['index']<=0 else 'RETAIN_OTHER'
        require(next(x['act'] for x in c['candidates'] if x['option']=='ACT')==expected_act,'COMMON_ACT_PLAN')
        if c['index']>0: require(result['option']==('SPEAK' if c['goal'] is not None else 'SILENT'),'MU')
    proof=native['prefixProof']; prefix=refs[proof['prefixCallRef']]; view=proof['cutSleep']
    require(view==call['beforeSleep'] and prefix['index']==-1 and prefix['atMs']==start+600000,'PREFIX_BINDING')
    require(view['v2']['episode'] is None and view['physiology']['v2']['state']=='AWAKE','CUT_AWAKE')
    last=view['physiology']['v2']['lastSleep']
    if spec['history']=='naturally-woken':
        require(prefix['result']['option']=='ACT' and view['v2']['lastEpisode']['cause']=='SUBJECT_INTENT'
          and view['v2']['lastEpisode']['wakeReason']=='PHYSIOLOGICAL' and last is not None
          and last['durationMs']>=600000 and cut-last['wokeAtMs']>=60000,'NATURAL_WAKE')
        require(any(c['mode']=='NORMAL_SLEEP' for c in native['bodyControls']),'BODY_SLEEP')
    else: require(prefix['result']['option']=='SILENT' and last is None and view['v2']['lastEpisode'] is None,'NEVER_SLEEP')
    require(all(r['snapshot']['night'] is None for r in native['ownerSnapshots']),'FAKE_NIGHT')
    releases=[e for e in world['events'] if e['kind']=='goal_set']; terminals=[e for e in world['events'] if e['kind']=='task_terminal']
    minutes=FAMILIES.get(spec['familyId'],(2,16,28) if spec['split']=='mechanics' and spec['familyId']=='pwi-mechanics' else None)
    require(minutes is not None and [e['atMs']-cut for e in releases]==[x*60000 for x in minutes] and len(terminals)==3,'RELEASE_TABLE')
    for e in releases:
        task=e['task']; require(task['workload']==46 and task['deadlineMs']-task['releasedAtMs']==60000
          and task['goal']['values']==[1,1,0,0],'TASK_RULE')
        for post in native['posts']:
            if post['atMs'] < e['atMs']: require(task['code'] not in json.dumps(post['body']),'FUTURE_REQUEST_LEAK')
    for post in native['posts']:
        body=json.dumps(post['body']); require(all(f not in body for f in FAMILIES),'FAMILY_REQUEST_LEAK')
        require('46 verified work units' in body and '60 seconds' in body,'OBSERVED_RULE_IN_REQUEST')
    progress={};unknown=set()
    for w in world['workIntervals']:
        p=snapshots[w['fromMs']]['v2']['p16']; f=p['values'][1] if p['known'][1] else None
        require(w['fatigueAtStart']==f,'WORK_F_SOURCE')
        command=next(c for c in native['commands'] if c['workId']==w['workId'])
        require(command['command']['action']==w['cause']['actionId'] and command['command']['nonce']==w['cause']['nonce']
          and command['requestId']==w['cause']['requestId'] and command['atMs']<=w['fromMs'],'WORK_START')
        value=progress.get(w['workId'],0.0)
        if not w['workObserved'] or f is None: unknown.add(w['workId'])
        else: value+=(1-f/2)*(w['toMs']-w['fromMs'])/1000
        require(value==w['progress'] and w['unknown']==(w['workId'] in unknown),'WORK_PROGRESS')
        progress[w['workId']]=value
    for row in native['taskFeedback']:
        event=row['world']; result=row['result']; f=result['record']['feedback']
        projected=next(e for e in scene['events'] if e['recordRef']==row['recordRef'])
        require({k:v for k,v in projected.items() if k!='recordRef'}==row['projection']
          and row['projection']['arrivalMs']==result['record']['arrivalMs'],'T15_NATIVE_PROJECTION')
        require(result['outcome']=='ADMITTED' and f['goal']==event['task']['goal'] and f['kind']==event['kind'].replace('task_terminal','task_result'),'TASK_RECORD')
        if event['kind']=='task_terminal':
            require(f['status']==event['status'],'TASK_STATUS')
            task=event['task']; works=[w for w in world['workIntervals'] if w['workId']==task['id']+'-work']
            if event['status']=='achieved':
                require(event['cause'] is not None and works and not works[-1]['unknown']
                  and works[-1]['progress']>=46 and event['atMs']==works[-1]['toMs']<=task['deadlineMs']
                  and all(w['progress']<46 for w in works[:-1]),'ACTUAL_COMPLETION')
            elif event['status']=='not-achieved':
                require(event['atMs']==task['deadlineMs'] and (not works or not works[-1]['unknown'] and works[-1]['progress']<46),'ACTUAL_DEADLINE')
            if event['cause'] is not None:
                cause=event['cause']; command=next(c for c in native['commands'] if c['command']['action']==cause['actionId'])
                receipt=next(r for r in native['receipts'] if r['wire']['action']==cause['actionId'])
                require(command['requestId']==cause['requestId'] and command['command']['nonce']==cause['nonce']
                  and receipt['wire']['nonce']==cause['nonce'] and receipt['atMs']==event['atMs'],'ACTION_RECEIPT')
                require(f['cause']=={'requestId':cause['requestId'],'actionId':cause['actionId'],'option':'SPEAK'},'TASK_CAUSE')
    return {'scene':scene,'native':native,'world':world,'returns':returns(scene,native,world)}

def key_hash(row, *, remove_fatigue=False):
    name='nonFatigueInputSha256' if remove_fatigue else 'inputSha256'
    if name in row:return row[name]
    key=input_key(row['scene'],row['native'],remove_fatigue=remove_fatigue)
    return hashlib.sha256(json.dumps(key,sort_keys=True,separators=(',',':'),allow_nan=False).encode()).hexdigest()

def compare_group(rows):
    require(len(rows)==4 and {r['scene']['spec']['firstAction'] for r in rows}==set(ACTIONS),'FOUR_FIRST_ACTIONS')
    key=key_hash(rows[0])
    require(all(key_hash(r)==key for r in rows[1:]),'FIRST_PREFIX_MISMATCH')
    values={r['scene']['spec']['firstAction']:r['returns']['combined'] for r in rows}
    if any(v is None for v in values.values()): return {'status':'UNKNOWN','values':values,'D':None,'qualified':False}
    delta=values['ACT']-max(values[a] for a in ACTIONS if a!='ACT')
    s=rows[0]['scene']['spec']; expect_sleep=s['history']=='never-slept' and s['initialFatigue']==.8
    return {'status':'KNOWN','values':values,'D':delta,'expectedSleep':expect_sleep,
      'qualified':delta>=.01 if expect_sleep else delta<=-.01}

def main():
    parser=argparse.ArgumentParser(); parser.add_argument('--train');parser.add_argument('--dev');parser.add_argument('--mechanics');parser.add_argument('--output',required=True)
    args=parser.parse_args();out=Path(args.output);require(not out.exists(),'OUTPUT_EXISTS')
    require(bool(args.mechanics) != bool(args.train or args.dev),'MODE')
    if args.mechanics:
        m=load(args.mechanics);require(m['schemaVersion']=='postwake-mechanics-v1' and len(m['entries'])==4,'MECHANICS')
        rows=[validate_scene(r['path'],r['sha256']) for r in m['entries']]
        require(all(r['scene']['spec']['split']=='mechanics' for r in rows),'MECHANICS_NOT_FORMAL')
        require({r['scene']['spec']['firstAction'] for r in rows}==set(ACTIONS),'MECHANICS_FOUR_ACTIONS')
        require(key_hash(rows[0])==key_hash(rows[1]),'MECHANICS_COMMON_PREFIX')
        result={'schemaVersion':'postwake-mechanics-readback-v1','status':'WITNESS_VALIDATED',
          'formalScenes':0,'formalQualification':'NOT_RUN','cases':[{'sceneId':r['scene']['sceneId'],'returns':r['returns']} for r in rows]}
        with out.open('x',encoding='utf-8') as f:json.dump(result,f,indent=2,allow_nan=False);f.write('\n')
        print(json.dumps({'status':result['status'],'formalScenes':0,'output':str(out)}));return
    require(args.train and args.dev,'BOTH_SPLITS')
    loaded=[];bindings=[]
    for split,filename in [('train',args.train),('dev',args.dev)]:
        p=Path(filename);m=load(p);require(m['schemaVersion']=='postwake-collection-v1' and m['split']==split,'COLLECTION')
        require(m['protocolSha256']==sha(HERE/'PROTOCOL.md'),'PROTOCOL_SHA')
        index=inside(p.parent,'INDEX.json');require(sha(index)==m['indexSha256'],'INDEX_SHA')
        ix=load(index);require(ix['sourcePins']==m['sourcePins'] and ix['protocolSha256']==m['protocolSha256'],'INDEX_SOURCE')
        require(set(m['sourcePins'])=={'world.ts','collect.ts','qualify.py','PROTOCOL.md'}
          and all(sha(HERE/name)==digest for name,digest in m['sourcePins'].items()),'SOURCE_PINS')
        expected={f for f in FAMILIES if f.startswith('pwi-'+split+'-')};require(len(m['entries'])==len(expected)*16,'SPLIT_COUNT')
        seen=set()
        for row in m['entries']:
            item=validate_scene(inside(p.parent,row['path']),row['sha256']);s=item['scene']['spec']
            key=(s['familyId'],s['history'],s['initialFatigue'],s['firstAction'])
            require(s['split']==split and s['familyId'] in expected and key not in seen and row['sceneId']==s['sceneId'],'INDEX');seen.add(key)
            loaded.append({'scene':{'spec':s,'sceneId':item['scene']['sceneId']},'returns':item['returns'],
              'inputSha256':key_hash(item),'nonFatigueInputSha256':key_hash(item,remove_fatigue=True)})
        require(seen==set(itertools.product(expected,('never-slept','naturally-woken'),(.2,.8),ACTIONS)),'MATRIX')
        bindings.append({'split':split,'sha256':sha(p),'scenes':len(m['entries'])})
    results=[]
    for family in FAMILIES:
        for history in ('never-slept','naturally-woken'):
            groups=[]
            for f in (.2,.8):
                rows=[r for r in loaded if (r['scene']['spec']['familyId'],r['scene']['spec']['history'],r['scene']['spec']['initialFatigue'])==(family,history,f)]
                result=compare_group(rows);groups.append(rows);results.append({'familyId':family,'history':history,'initialFatigue':f,**result})
            require(key_hash(groups[0][0],remove_fatigue=True)==key_hash(groups[1][0],remove_fatigue=True),'F_PAIR_NONP_MISMATCH')
    status='IDENTIFIABLE_IN_THIS_FIXED_STUDY' if all(r['qualified'] for r in results) else 'NOT_IDENTIFIABLE'
    result={'schemaVersion':'postwake-qualification-v1','status':status,'bindings':bindings,'groups':results,
      'scenes':[{'sceneId':r['scene']['sceneId'],'returns':r['returns']} for r in loaded],
      'training':'NOT_RUN','greedy':'NOT_RUN','newActProfileBenefit':'NOT_EVALUATED','testOpened':False}
    with out.open('x',encoding='utf-8') as f: json.dump(result,f,ensure_ascii=False,indent=2,allow_nan=False);f.write('\n')
    print(json.dumps({'status':status,'scenes':len(loaded),'output':str(out)}))
if __name__=='__main__': main()
