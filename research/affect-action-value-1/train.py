"""Fixed P/I/MC training. Train/dev only; no collector, sealed reads or live activation."""
from __future__ import annotations
import time
STARTED = time.monotonic()
import argparse
import hashlib
import importlib.util
import json
import math
import os
import random
import sys
from pathlib import Path
import torch
from torch import nn


def module(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    value = importlib.util.module_from_spec(spec); sys.modules[name] = value; spec.loader.exec_module(value)
    return value


HERE = Path(__file__).resolve().parent
A = module('_action_value_model', HERE/'model.py')
N2 = module('_action_value_old_trainer', HERE.parent/'affect-live-n2/train.py')
require, keys, number, integer = A.require, A.keys, A.number, A.integer
sha256, strict_json, write_json = A.sha256, A.strict_json, A.write_json
SCHEMA = 'affect-action-value-data-v1'
TASKS = ('delayed-completion','effort-conflict','goal-revision')
SEEDS = (101,211,307,401,503)
SOURCE_PATHS = ('research/affect-action-value-1/PROTOCOL.md','research/affect-action-value-1/model.py',
    'research/affect-action-value-1/train.py','research/affect-action-value-1/test_model.py',
    'research/affect-action-value-1/parity.ts','research/affect-action-value-1/scenarios.py',
    'src/cognitive-action-value.ts','test/cognitive-action-value.test.ts',
    *N2.SOURCE_PATHS,'src/cognitive-decision-codec.ts','src/cognitive-decision-policy.ts')


def source_pins():
    root = HERE.parent.parent
    return {p: sha256(root/p) for p in dict.fromkeys(SOURCE_PATHS)}


def goal_key(goal):
    return goal['id'], goal['revision']


def validate_scene(scene, entry, manifest, *, validate_event=None):
    keys(scene, ('sceneId','familyId','task','startMs','endMs','events','points','decisions'))
    require(all(scene[k] == entry[k] for k in ('sceneId','familyId','task')), 'SCENE_ID')
    start = number(scene['startMs'], 0); end = number(scene['endMs'], start, start+180000)
    events, points, decisions = scene['events'], scene['points'], scene['decisions']
    require(isinstance(events, list) and isinstance(points, list) and points and isinstance(decisions, list)
            and 1 <= len(decisions) <= 6, 'SCENE_SEQUENCE')
    refs, at = set(), start
    for event in events:
        keys(event, ('recordRef','arrivalMs','externalStimulus','groups'))
        A.identifier(event['recordRef']); require(event['recordRef'] not in refs, 'DUPLICATE_EVENT'); refs.add(event['recordRef'])
        at = number(event['arrivalMs'], at, end)
        if validate_event is None:
            A.M.validate_event({k:v for k,v in event.items() if k != 'recordRef'}, manifest['sourceVersions'], manifest['e64Binding'])
        else:
            validate_event(event)  # Internal research adapter owns its complete optional input profile.
    previous_at, previous_cut = start, 0
    for i, point in enumerate(points):
        keys(point, ('asOfMs','eventCut','phase','labels'))
        at = number(point['asOfMs'], previous_at, end)
        cut = integer(point['eventCut'], previous_cut, len(events))
        require(i == 0 or at > previous_at or cut > previous_cut, 'POINT_ORDER')
        require(all(previous_at <= e['arrivalMs'] <= at for e in events[previous_cut:cut]), 'POINT_EVENT_CUT')
        require(cut == len(events) or events[cut]['arrivalMs'] >= at, 'EXCLUDED_PAST_EVENT')
        require(point['phase'] in ('original','inserted_quiet'), 'POINT_PHASE')
        require(point['phase'] != 'inserted_quiet' or cut == previous_cut, 'QUIET_HAS_EVENT')
        keys(point['labels'], A.M.HEADS)
        for h, name in enumerate(A.M.HEADS):
            label = point['labels'][name]; keys(label, ('status','y','targetRef'))
            require(label['status'] in N2.N1.STATUSES, 'LABEL_STATUS')
            if label['targetRef'] is not None: A.identifier(label['targetRef'])
            if label['status'] == 'known':
                require(type(label['y']) is int and label['y'] in (0,1), 'LABEL_VALUE')
                require((h < 3 and label['y'] == 0) or label['targetRef'] is not None, 'LABEL_REF')
            else:
                require(label['y'] is None, 'MASKED_LABEL')
        previous_at, previous_cut = at, cut
    require(previous_cut == len(events), 'UNCONSUMED_EVENT')
    ids, selections, reward_refs, goals, completed = set(), set(), set(), {}, {}
    previous_index, previous_goal = -1, None
    segments, successes = [], 0
    for i, decision in enumerate(decisions):
        keys(decision, ('id','pointIndex','goal','option','selectionRef','actionRef','execution','rewardInterval'))
        A.identifier(decision['id']); A.identifier(decision['selectionRef'])
        require(decision['id'] not in ids and decision['selectionRef'] not in selections, 'DUPLICATE_DECISION')
        ids.add(decision['id']); selections.add(decision['selectionRef'])
        index = integer(decision['pointIndex'], previous_index+1, len(points)-1); previous_index = index
        at = points[index]['asOfMs']; g = decision['goal']; values = A.goal_values(g); key = goal_key(g)
        if key in goals: require(goals[key] == values, 'GOAL_MUTATION')
        else: goals[key] = values
        if key != previous_goal:
            require(key not in segments, 'GOAL_REENTERED'); segments.append(key)
        previous_goal = key
        require(decision['option'] in A.SUPPORTED and decision['execution'] in ('confirmed','not_sent','unknown'), 'DECISION')
        if decision['actionRef'] is not None: A.identifier(decision['actionRef'])
        require(decision['option'] != 'SILENT' or decision['actionRef'] is None, 'QUIET_ACTION_REF')
        require(decision['execution'] != 'confirmed' or decision['option'] == 'SILENT' or decision['actionRef'] is not None, 'ACTION_REF')
        interval = decision['rewardInterval']
        keys(interval, ('status','throughMs','coverageRef','terminal','terminalRef','rewards'))
        require(interval['status'] in ('known','unknown','censored') and type(interval['terminal']) is bool, 'REWARD_STATUS')
        through = number(interval['throughMs'], at, end)
        for field in ('coverageRef','terminalRef'):
            if interval[field] is not None: A.identifier(interval[field])
        require(interval['status'] != 'known' or interval['coverageRef'] is not None, 'COVERAGE_REF')
        require(not interval['terminal'] or interval['terminalRef'] is not None, 'TERMINAL_REF')
        require(interval['terminal'] or interval['terminalRef'] is None, 'FALSE_TERMINAL_REF')
        if i+1 < len(decisions):
            next_decision = decisions[i+1]
            next_index = integer(next_decision['pointIndex'], index+1, len(points)-1)
            next_at = points[next_index]['asOfMs']
            require(through <= next_at, 'INTERVAL_OVERLAP')
            if goal_key(next_decision['goal']) == key:
                require(not interval['terminal'] and through == next_at, 'SEGMENT_GAP')
        require(isinstance(interval['rewards'], list), 'REWARDS')
        reward_at, effort, interruption = at, 0.0, 0.0
        for reward in interval['rewards']:
            keys(reward, ('ref','atMs','completionOutcome','effort','interruption'))
            A.identifier(reward['ref']); require(reward['ref'] not in reward_refs, 'DUPLICATE_REWARD'); reward_refs.add(reward['ref'])
            reward_at = number(reward['atMs'], reward_at, through)
            effort += number(reward['effort'],0,1); interruption += number(reward['interruption'],0,1)
            outcome = reward['completionOutcome']
            require(outcome is None or (type(outcome) is int and outcome in (-1,0,1)), 'COMPLETION_OUTCOME')
            if outcome is not None:
                require(key not in completed, 'DUPLICATE_COMPLETION'); completed[key] = outcome
                successes += int(outcome == values[0])
        require(effort <= 1+1e-12 and interruption <= 1+1e-12, 'INTERVAL_COST_BOUND')
    require(len(segments) <= 2 and successes <= 1, 'REVISION_REWARD_BOUND')
    value_targets(scene)  # Validate arithmetic independently of whether a value arm is trained.
    return scene


def interval_return(decision, interval, as_of):
    g = A.goal_values(decision['goal']); total = 0.0
    for r in interval['rewards']:
        component = (g[1] if r['completionOutcome'] == g[0] else 0.0) - .05*g[2]*r['effort'] - .10*g[3]*r['interruption']
        total += math.exp2(-(r['atMs']-as_of)/A.HALF_LIFE_MS)*component
    require(math.isfinite(total) and -.9-1e-12 <= total <= 1+1e-12, 'RETURN_RANGE')
    return total


def value_targets(scene):
    result = []
    decisions = scene['decisions']
    for i, decision in enumerate(decisions):
        at = scene['points'][decision['pointIndex']]['asOfMs']; interval = decision['rewardInterval']
        confirmed = decision['execution'] == 'confirmed'
        immediate = interval_return(decision, interval, at) if confirmed and interval['status'] == 'known' else None
        total, known, terminal = 0.0, confirmed, False
        for later in decisions[i:]:
            if goal_key(later['goal']) != goal_key(decision['goal']): break
            tail = later['rewardInterval']
            known = known and tail['status'] == 'known' and later['execution'] != 'unknown'
            if tail['status'] == 'known': total += interval_return(decision, tail, at)
            if tail['terminal']:
                terminal = True; break
        require(math.isfinite(total) and -.9-1e-12 <= total <= 1+1e-12, 'RETURN_RANGE')
        result.append({'I': immediate, 'MC': total if known and terminal else None})
    return result


def load_numeric(path, expected_sha, *, study=True):
    require(sha256(path) == A.digest(expected_sha), 'MANIFEST_HASH')
    manifest = strict_json(path)
    keys(manifest, ('schemaVersion','purpose','clock','protocolSha256','labelRuleSha256','behaviorPolicyId','sourceVersions','e64Binding','scenes'))
    require(manifest['schemaVersion'] == SCHEMA and manifest['purpose'] == 'synthetic-closed-loop'
            and manifest['clock'] == 'core-monotonic-ms', 'DATA_CONTRACT')
    require(manifest['protocolSha256'] == sha256(HERE/'PROTOCOL.md'), 'PROTOCOL_HASH')
    A.digest(manifest['labelRuleSha256']); A.identifier(manifest['behaviorPolicyId'])
    A.M.validate_sources(manifest['sourceVersions'], manifest['e64Binding'])
    require(manifest['e64Binding'] is None, 'STUDY_E64_OFF')
    require(isinstance(manifest['scenes'],list) and manifest['scenes'], 'SCENES')
    ids, paths, families, counts = set(), set(), {}, {s:[] for s in ('train','dev')}
    for entry in manifest['scenes']:
        keys(entry, ('sceneId','familyId','task','split','path','sha256'))
        sid, fid = A.identifier(entry['sceneId']), A.identifier(entry['familyId'])
        relative = N2.N1.relative_path(entry['path']); A.digest(entry['sha256'])
        require(entry['split'] != 'test', 'TEST_DATA_FORBIDDEN')
        require(entry['split'] in counts and entry['task'] in TASKS, 'SPLIT_TASK')
        require(sid not in ids and relative not in paths, 'DUPLICATE_SCENE')
        pair = (entry['split'],entry['task'])
        require(fid not in families or families[fid] == pair, 'FAMILY_LEAKAGE')
        families[fid] = pair; ids.add(sid); paths.add(relative); counts[entry['split']].append(entry)
    if study:
        for split, size, family_count in (('train',96,24),('dev',24,6)):
            rows = counts[split]; fs = {r['familyId'] for r in rows}
            require(len(rows) == size and len(fs) == family_count
                    and all(sum(r['familyId']==f for r in rows)==4 for f in fs)
                    and all(sum(r['task']==task for r in rows)==size//3 for task in TASKS), 'STUDY_SIZE')
    root = Path(path).resolve().parent; splits, pins = {'train':[],'dev':[]}, {}
    for entry in manifest['scenes']:
        file = (root/entry['path']).resolve(); require(file.is_relative_to(root), 'PATH_ESCAPE')
        require(sha256(file) == entry['sha256'], 'SCENE_HASH')
        scene = validate_scene(strict_json(file), entry, manifest)
        if study: require(len(scene['decisions']) == 6, 'STUDY_OPPORTUNITIES')
        splits[entry['split']].append(scene); pins[entry['path']] = entry['sha256']
    require(splits['train'] and splits['dev'], 'TRAIN_DEV_REQUIRED')
    return manifest, splits, pins


def compile_scene(scene):
    targets = value_targets(scene); by_point = {d['pointIndex']:(d,t) for d,t in zip(scene['decisions'],targets,strict=True)}
    steps, at, last_event, cut = [], scene['startMs'], scene['startMs'], 0
    for index, point in enumerate(scene['points']):
        events = []
        for event in scene['events'][cut:point['eventCut']]:
            now = event['arrivalMs']; events.append({'groups':{n:A.M.encode_group(g) for n,g in event['groups'].items()},
                                                    'dt':now-at, 'gap':A.M.phi(now-last_event)})
            at = last_event = now
        cut = point['eventCut']; labels = [point['labels'][h] for h in A.M.HEADS]
        d, t = by_point.get(index,(None,None))
        steps.append({'events':events,'dt':point['asOfMs']-at,
                      'y':[float(l['y']) if l['status']=='known' else 0.0 for l in labels],
                      'mask':[l['status']=='known' for l in labels],
                      'goal':A.goal_values(d['goal']) if d else [1,0,0,0],
                      'option':A.OPTIONS.index(d['option']) if d else 0,
                      'target':t or {'I':None,'MC':None}, 'decision':d is not None})
        at = point['asOfMs']
    return {'scene':scene,'steps':steps,'counts':[sum(p['mask'][h] for p in steps) for h in range(7)]}


def pack_batch(scenes, device='cpu', dtype=torch.float32):
    batch = N2.pack_batch(scenes, device, dtype)
    b,t = batch['y'].shape[:2]
    goals = torch.zeros((b,t,4),dtype=dtype); options = torch.zeros((b,t),dtype=torch.long)
    targets = {a:torch.zeros((b,t),dtype=dtype) for a in ('I','MC')}
    masks = {a:torch.zeros((b,t),dtype=torch.bool) for a in ('I','MC')}
    decision_counts = 0
    for i,scene in enumerate(scenes):
        for j,p in enumerate(scene['steps']):
            goals[i,j] = torch.tensor(p['goal'],dtype=dtype); options[i,j] = p['option']; decision_counts += int(p['decision'])
            for arm in ('I','MC'):
                if p['target'][arm] is not None: targets[arm][i,j] = p['target'][arm]; masks[arm][i,j] = True
    batch.update(goals=goals.to(device),options=options.to(device),targets={a:x.to(device) for a,x in targets.items()},
                 valueMasks={a:x.to(device) for a,x in masks.items()},decisionCount=decision_counts)
    return batch


def value_weights(mask):
    counts = mask.sum(1); valid = counts > 0
    return torch.where(valid, 1/(counts.clamp_min(1)*valid.sum().clamp_min(1)), torch.zeros_like(counts,dtype=torch.float32))


def loss_parts(logits, values, batch, arm, begin=0):
    weights = torch.tensor(N2.loss_weights(batch['scenes']),device=logits.device,dtype=logits.dtype)
    forecast = N2.objective(logits,batch,weights,begin)
    value = logits.new_zeros(())
    if arm != 'P':
        end = begin+logits.shape[1]; mask = batch['valueMasks'][arm]
        selected = values.gather(2,batch['options'][:,begin:end,None]).squeeze(-1)
        value = (((selected-batch['targets'][arm][:,begin:end])**2)*mask[:,begin:end]
                 *value_weights(mask).to(logits.dtype)[:,None]).sum()
    return forecast,value


def counters():
    return {'batchesStarted':0,'batchesCompleted':0,'sceneExposures':0,'eventExposures':0,'pointExposures':0,
            'decisionExposures':0,'valueTargetExposures':0,'emptyBatches':0,'optimizerAttempts':0,
            'optimizerInflight':False,'updates':0,'groupExposures':{n:0 for n in A.M.GROUPS}}


def train_batch(model,optimizer,batch,counts,budget,chunk_points=256):
    counts['batchesStarted'] += 1; counts['sceneExposures'] += len(batch['scenes']); counts['decisionExposures'] += batch['decisionCount']
    if model.arm != 'P': counts['valueTargetExposures'] += int(batch['valueMasks'][model.arm].sum())
    optimizer.zero_grad(set_to_none=True)
    has_forecast = bool(batch['mask'].any()); has_value = model.arm != 'P' and bool(batch['valueMasks'][model.arm].any())
    if not has_forecast and not has_value:
        counts['emptyBatches'] += 1; counts['batchesCompleted'] += 1; return None
    totals = [0.0,0.0]
    for begin,logits,values in model.chunks(batch,chunk_points,counts,budget):
        losses = loss_parts(logits,values,batch,model.arm,begin); total = sum(losses)
        require(bool(torch.isfinite(total)), 'NONFINITE_LOSS'); total.backward()
        for k,loss in enumerate(losses): totals[k] += float(loss.detach())
    grads = [p.grad for p in model.parameters() if p.grad is not None]
    require(grads and all(bool(torch.isfinite(g).all()) for g in grads), 'NONFINITE_GRADIENT')
    norm = nn.utils.clip_grad_norm_(model.parameters(),1.0,error_if_nonfinite=True)
    budget(); counts['optimizerAttempts'] += 1; counts['optimizerInflight'] = True
    optimizer.step(); counts['updates'] += 1; counts['optimizerInflight'] = False
    require(all(bool(torch.isfinite(p).all()) for p in model.parameters()), 'NONFINITE_PARAMETER')
    counts['batchesCompleted'] += 1
    return {'forecastLoss':totals[0],'valueLoss':totals[1],'preClipGradientNorm':float(norm)}


def evaluate(model,scenes,device,budget):
    model.eval(); predictions,values,details = [],[],[]
    with torch.no_grad():
        for scene in scenes:
            budget(); batch = pack_batch([scene],device); pp,qq = [],[]
            for _,logits,q in model.chunks(batch,256,budget=budget):
                pp.extend(torch.sigmoid(logits)[0].cpu().tolist())
                if q is not None: qq.extend(q[0].cpu().tolist())
            predictions.append(pp); values.append(qq or None)
            valid = []
            if model.arm != 'P':
                for j,p in enumerate(scene['steps']):
                    target = p['target'][model.arm]
                    if target is not None: valid.append((qq[j][p['option']]-target)**2)
            details.append({'sceneId':scene['scene']['sceneId'],'knownValues':len(valid),
                            'valueMse':sum(valid)/len(valid) if valid else None})
    forecast = N2.summarize([s['scene'] for s in scenes],predictions,tuple(range(7)))
    supported = [r['valueMse'] for r in details if r['valueMse'] is not None]
    return {'forecast':forecast,'valueMse':sum(supported)/len(supported) if supported else None,
            'valueScenes':details}, {'scenes':[{'sceneId':s['scene']['sceneId'],'predictions':p,'utilities':v}
                                             for s,p,v in zip(scenes,predictions,values,strict=True)]}


def fit(arm,seed,manifest,splits,directory,device,receipt,budget):
    torch.manual_seed(seed); rng = random.Random(seed)
    config = {'hidden':16,'projection':64,'layers':1,'gainMode':'learned',
              'sourceVersions':manifest['sourceVersions'],'e64Binding':manifest['e64Binding']}
    model = A.ActionValueNetwork(config,arm).to(device)
    counts = counters(); receipt.update(state='RUNNING',arm=arm,seed=seed,counters=counts,epochs=[],
        parameterCount=sum(p.numel() for p in model.parameters()),initialParameterSha256=A.parameter_pin(model),
        initialBackboneParameterSha256=A.parameter_pin(model.backbone),
        initialValueParameterSha256=A.parameter_pin(model.value) if model.value is not None else None)
    train = [compile_scene(s) for s in splits['train']]; dev = [compile_scene(s) for s in splits['dev']]
    optimizer = torch.optim.Adam(model.parameters(),lr=.003,weight_decay=0)
    for epoch in range(1,17):
        order = list(range(len(train))); rng.shuffle(order); model.train(); losses=[]
        for start in range(0,len(order),16):
            budget(); batch = pack_batch([train[i] for i in order[start:start+16]],device)
            loss = train_batch(model,optimizer,batch,counts,budget)
            if loss is not None: losses.append(loss)
        receipt['epochs'].append({'epoch':epoch,'updates':counts['updates'],
            'forecastLoss':sum(x['forecastLoss'] for x in losses)/len(losses) if losses else None,
            'valueLoss':sum(x['valueLoss'] for x in losses)/len(losses) if losses else None,
            'preClipGradientNormMax':max((x['preClipGradientNorm'] for x in losses),default=None)})
    require(counts['updates']==96 and counts['optimizerAttempts']==96 and not counts['optimizerInflight'], 'ACTUAL_UPDATE_BUDGET')
    budget(); directory.mkdir(exist_ok=False)
    checkpoint = directory/'terminal.pt'; A.save_checkpoint(checkpoint,model,seed,counts['updates'])
    checkpoint_sha,selected_sha = sha256(checkpoint),A.parameter_pin(model)
    exported = A.export_checkpoint(directory/'native',checkpoint,checkpoint_sha,selected_sha)
    metrics,predictions = evaluate(model,dev,device,budget)
    write_json(directory/'dev-predictions.json',predictions)
    receipt.update(state='COMPLETE',selection='fixed-terminal',checkpointSha256=checkpoint_sha,
        selectedParameterSha256=selected_sha,finalBackboneParameterSha256=A.parameter_pin(model.backbone),
        finalValueParameterSha256=A.parameter_pin(model.value) if model.value is not None else None,
        native=exported,dev=metrics)
    write_json(directory/'fit.json',receipt)
    return receipt


def validate_config(config):
    keys(config,('schemaVersion','purpose','sourceSha256','runtime','execution','seeds','training'))
    require(config['schemaVersion']=='affect-action-value-training-v1' and config['purpose']=='synthetic-closed-loop','CONFIG')
    require(config['sourceSha256']==source_pins(),'SOURCE_PINS')
    keys(config['runtime'],('python','torch'))
    require(config['runtime']['python']=='.'.join(map(str,sys.version_info[:3])) and config['runtime']['torch']==torch.__version__,'RUNTIME')
    keys(config['execution'],('device','expectedDeviceName','maxSeconds'))
    e=config['execution']; require(isinstance(e['device'],str) and e['device'].startswith('cuda:')
        and e['device'][5:].isdigit() and isinstance(e['expectedDeviceName'],str)
        and 'RTX PRO 4000' in e['expectedDeviceName'] and e['maxSeconds']==2400,'EDGE_DEVICE_REQUIRED')
    require(config['seeds']==list(SEEDS),'SEEDS')
    require(config['training']=={'epochs':16,'batchScenes':16,'chunkPoints':256,'learningRate':.003,
                                 'weightDecay':0,'clipNorm':1,'valueWeight':1,'selection':'fixed-terminal'},'TRAINING_PLAN')


def run(args):
    output=Path(args.output); output.mkdir(exist_ok=False)
    receipt={'status':'RUNNING','scope':'finite-synthetic-training; not behavioral quality or live acceptance',
             'pid':os.getpid(),'fits':[],'testOpened':False,'quality':'NOT_EVALUATED'}
    code=1
    try:
        require(sha256(args.config)==A.digest(args.config_sha),'CONFIG_HASH'); config=strict_json(args.config);validate_config(config)
        torch.set_num_threads(1);torch.set_num_interop_threads(1);torch.use_deterministic_algorithms(True)
        require(os.environ.get('CUBLAS_WORKSPACE_CONFIG') in (':4096:8',':16:8'),'CUBLAS_CONFIG')
        require(torch.cuda.is_available(),'CUDA_UNAVAILABLE');device=torch.device(config['execution']['device'])
        require(torch.cuda.get_device_name(device)==config['execution']['expectedDeviceName'],'DEVICE_IDENTITY')
        require(all(os.environ.get(k) for k in ('TEMP','TMP','TMPDIR')),'TEMP_BINDING')
        manifest,splits,pins=load_numeric(args.manifest,args.manifest_sha)
        receipt.update(configSha256=args.config_sha,manifestSha256=args.manifest_sha,sourceSha256=source_pins(),
            dataSha256=pins,runtime=config['runtime'],execution=config['execution'],plannedFits=15,plannedUpdates=1440)
        write_json(output/'command.json',{'argv':sys.argv,'configSha256':args.config_sha,'manifestSha256':args.manifest_sha,
                                          'environment':{k:os.environ.get(k) for k in ('TEMP','TMP','TMPDIR','CUBLAS_WORKSPACE_CONFIG')}})
        def budget(): require(time.monotonic()-STARTED <= 2400,'DEADLINE')
        for seed in SEEDS:
            shared = None; value_initial = None; exposure = None
            for arm in A.ARMS:
                budget(); row={};receipt['fits'].append(row)
                fit(arm,seed,manifest,splits,output/f'{arm}-seed{seed}',device,row,budget)
                if shared is None: shared=row['initialBackboneParameterSha256']
                require(row['initialBackboneParameterSha256']==shared,'UNPAIRED_BACKBONE')
                if arm=='I': value_initial=row['initialValueParameterSha256']
                if arm=='MC': require(row['initialValueParameterSha256']==value_initial,'UNPAIRED_VALUE')
                actual = {k:row['counters'][k] for k in ('batchesStarted','batchesCompleted','sceneExposures',
                    'eventExposures','pointExposures','decisionExposures','groupExposures','updates')}
                if exposure is None: exposure=actual
                require(actual==exposure,'UNPAIRED_EXPOSURE')
        budget();require(sum(r['counters']['updates'] for r in receipt['fits'])==1440,'TOTAL_UPDATE_BUDGET')
        require(source_pins()==config['sourceSha256'] and sha256(args.manifest)==args.manifest_sha,'INPUT_CHANGED')
        data_root=Path(args.manifest).resolve().parent
        require(all(sha256(data_root/p)==h for p,h in pins.items()),'DATA_CHANGED')
        receipt['status']='COMPLETE';code=0
    except Exception as exc:
        receipt.update(status='FAILED',errorType=type(exc).__name__,error=str(exc))
    finally:
        receipt['elapsedSeconds']=time.monotonic()-STARTED;write_json(output/'result.json',receipt)
    return code


def main():
    parser=argparse.ArgumentParser();sub=parser.add_subparsers(dest='command',required=True)
    p=sub.add_parser('train')
    for name in ('manifest','manifest-sha','config','config-sha','output'):p.add_argument('--'+name,required=True)
    p=sub.add_parser('export')
    for name in ('checkpoint','checkpoint-sha','parameter-sha','output'):p.add_argument('--'+name,required=True)
    p=sub.add_parser('forward')
    for name in ('native','bundle-sha','input','output'):p.add_argument('--'+name,required=True)
    p.add_argument('--dtype',choices=('float64','float32'),required=True)
    p=sub.add_parser('plan')
    for name in ('device','device-name','output'):p.add_argument('--'+name,required=True)
    args=parser.parse_args()
    if args.command=='train':return run(args)
    if args.command=='plan':
        config={'schemaVersion':'affect-action-value-training-v1','purpose':'synthetic-closed-loop',
            'sourceSha256':source_pins(),'runtime':{'python':'.'.join(map(str,sys.version_info[:3])),'torch':torch.__version__},
            'execution':{'device':args.device,'expectedDeviceName':args.device_name,'maxSeconds':2400},'seeds':list(SEEDS),
            'training':{'epochs':16,'batchScenes':16,'chunkPoints':256,'learningRate':.003,'weightDecay':0,
                        'clipNorm':1,'valueWeight':1,'selection':'fixed-terminal'}}
        validate_config(config);write_json(args.output,config);return 0
    torch.set_num_threads(1)
    if args.command=='export':
        A.export_checkpoint(args.output,args.checkpoint,args.checkpoint_sha,args.parameter_sha);return 0
    backbone,value,bundle=A.load_bundle(args.native,args.bundle_sha,getattr(torch,args.dtype))
    data=strict_json(args.input);keys(data,('startMs','events','points'))
    result=A.forward_records(backbone,value,data['startMs'],data['events'],data['points'])
    write_json(args.output,{'pid':os.getpid(),'dtype':args.dtype,'inputSha256':sha256(args.input),
                            'bundleSha256':args.bundle_sha,'rows':result});return 0


if __name__=='__main__':
    raise SystemExit(main())
