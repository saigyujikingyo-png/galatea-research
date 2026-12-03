"""Finite n2 synthetic train/dev comparison. No collection, test access or live activation."""
from __future__ import annotations
import argparse
import hashlib
import importlib.util
import json
import math
import os
import random
import struct
import sys
import time
from pathlib import Path
import torch
from torch import nn


def module_from(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


HERE = Path(__file__).resolve().parent
M = module_from('_affect_n2_model', HERE/'model.py')
N1 = module_from('_affect_original_n1_train', HERE.parent/'affect-live-n1/train.py')
require, keys, number, integer = N1.require, N1.keys, N1.number, N1.integer
sha256, strict_json, write_json = N1.sha256, N1.strict_json, N1.write_json
SCHEMA = 'affect-live-n2-numeric-v1'
CONFIG_SCHEMA = 'affect-live-n2-training-v1'
COMMON = (1, 4, 6)
OLD_MAPPING = (1, 4, 6, 0)
SOURCE_PATHS = ('research/affect-live-n2/model.py', 'research/affect-live-n2/train.py',
    'research/affect-live-n2/CONTRACT.md', 'research/affect-live-n1/train.py',
    'src/affect-live-network-n2.ts', 'src/affect-live-network.ts', 'src/affect-live-state.ts',
    'research/affect-live-n2/input_units.py', 'src/affect-n2-unit-scaling.ts',
    'src/visual-neural-input.ts', 'src/sensory-validation.ts')


def validate_scene(scene, entry, manifest):
    keys(scene, ('sceneId','familyId','startMs','endMs','events','points'))
    require(scene['sceneId'] == entry['sceneId'] and scene['familyId'] == entry['familyId'], 'SCENE_ID')
    start = number(scene['startMs'], 0); end = number(scene['endMs'], start)
    require(isinstance(scene['events'], list) and isinstance(scene['points'], list) and scene['points'], 'SEQUENCE')
    refs, event_times, last = set(), set(), start
    for event in scene['events']:
        keys(event, ('recordRef','arrivalMs','externalStimulus','groups'))
        N1.identifier(event['recordRef'])
        require(event['recordRef'] not in refs, 'DUPLICATE_EVENT')
        refs.add(event['recordRef'])
        last = number(event['arrivalMs'], last, end)
        event_times.add(last)
        M.validate_event({k:v for k,v in event.items() if k != 'recordRef'},
                         manifest['sourceVersions'], manifest['e64Binding'], manifest.get('measurementProfile'), manifest.get('taskFeedbackProfile'),
                         manifest.get('physiologyProfile'), manifest.get('ambientProfile'), manifest.get('visualProfile'))
    point_times, last = set(), None
    for point in scene['points']:
        keys(point, ('asOfMs','phase','labels'))
        at = number(point['asOfMs'], start, end)
        require(last is None or at > last, 'POINT_ORDER'); last = at
        point_times.add(at)
        require(point['phase'] in ('original','inserted_quiet'), 'POINT_PHASE')
        require(point['phase'] != 'inserted_quiet' or at not in event_times, 'QUIET_HAS_EVENT')
        keys(point['labels'], M.HEADS)
        for h, name in enumerate(M.HEADS):
            label = point['labels'][name]
            keys(label, ('y','status','targetRef'))
            require(label['status'] in N1.STATUSES, 'LABEL_STATUS')
            if label['targetRef'] is not None:
                N1.identifier(label['targetRef'])
            if label['status'] == 'known':
                require(type(label['y']) is int and label['y'] in (0,1), 'LABEL_VALUE')
                require((h < 3 and label['y'] == 0) or label['targetRef'] is not None, 'TARGET_REF_REQUIRED')
            else:
                require(label['y'] is None, 'MASKED_LABEL_MUST_BE_NULL')
    require(event_times <= point_times, 'EVENT_POINT_MISSING')
    return scene


def load_numeric(path, expected_sha):
    require(sha256(path) == N1.digest(expected_sha), 'MANIFEST_HASH')
    manifest = strict_json(path)
    keys(manifest, ('schemaVersion','purpose','clock','contractSha256','labelRuleSha256',
                    'sourceVersions','e64Binding','scenes'), ('measurementProfile','taskFeedbackProfile','physiologyProfile','ambientProfile','visualProfile'))
    require('measurementProfile' not in manifest or manifest['measurementProfile']==M.MEASUREMENT_PROFILE,'MEASUREMENT_PROFILE')
    require(manifest['schemaVersion'] == SCHEMA and manifest['purpose'] == 'synthetic-closed-loop'
            and manifest['clock'] == 'core-monotonic-ms', 'DATA_CONTRACT')
    N1.digest(manifest['contractSha256']); N1.digest(manifest['labelRuleSha256'])
    require('taskFeedbackProfile' not in manifest or manifest['taskFeedbackProfile']==M.TASK_FEEDBACK_PROFILE,'TASK_FEEDBACK_PROFILE')
    for name,expected in (('physiologyProfile',M.PHYSIOLOGY_PROFILE),('ambientProfile',M.AMBIENT_PROFILE),('visualProfile',M.VISUAL_PROFILE)):
        require(name not in manifest or manifest[name]==expected,'OWNER_PROFILE')
    require(not ('physiologyProfile' in manifest or 'ambientProfile' in manifest or 'visualProfile' in manifest)
            or manifest.get('measurementProfile')==M.MEASUREMENT_PROFILE,'OWNER_MEASUREMENT_PROFILE')
    M.validate_sources(manifest['sourceVersions'], manifest['e64Binding'], manifest.get('taskFeedbackProfile'),
                       manifest.get('physiologyProfile'), manifest.get('ambientProfile'), manifest.get('visualProfile'))
    require(isinstance(manifest['scenes'], list) and manifest['scenes'], 'SCENES')
    ids, paths, families = set(), set(), {}
    # Inspect only metadata for test entries. Do not resolve/stat/hash/open their paths.
    for entry in manifest['scenes']:
        keys(entry, ('sceneId','familyId','split','path','sha256'))
        sid, fid = N1.identifier(entry['sceneId']), N1.identifier(entry['familyId'])
        relative = N1.relative_path(entry['path']); N1.digest(entry['sha256'])
        require(entry['split'] in ('train','dev','test'), 'SPLIT')
        require(sid not in ids and relative not in paths, 'DUPLICATE_SCENE')
        require(fid not in families or families[fid] == entry['split'], 'FAMILY_LEAKAGE')
        ids.add(sid); paths.add(relative); families[fid] = entry['split']
    root = Path(path).resolve().parent
    splits, pins = {'train':[], 'dev':[]}, {}
    for entry in manifest['scenes']:
        if entry['split'] == 'test':
            continue
        f = (root/entry['path']).resolve()
        require(f.is_relative_to(root), 'PATH_ESCAPE')
        require(sha256(f) == entry['sha256'], 'SCENE_HASH')
        splits[entry['split']].append(validate_scene(strict_json(f), entry, manifest))
        pins[entry['path']] = entry['sha256']
    require(splits['train'] and splits['dev'], 'TRAIN_DEV_REQUIRED')
    return manifest, splits, pins


def compile_scene(scene, old=False, *, measurement_profile=None, input_units=None, task_feedback_profile=None, write_profile=None,
                  physiology_profile=None, ambient_profile=None, visual_profile=None):
    require(measurement_profile in (None,M.MEASUREMENT_PROFILE) and not (old and measurement_profile is not None),'MEASUREMENT_PROFILE')
    require(input_units in (None,M.INPUT_UNITS) and not (old and input_units is not None),'INPUT_UNITS')
    dimensions=M.group_dimensions(task_feedback_profile, physiology_profile, ambient_profile, visual_profile)
    require((physiology_profile is None and ambient_profile is None and visual_profile is None) or (not old and measurement_profile == M.MEASUREMENT_PROFILE), 'OWNER_PROFILE')
    require(not old or task_feedback_profile is None, "TASK_FEEDBACK_PROFILE")
    require(write_profile in (None, M.WRITE_PROFILE), "WRITE_PROFILE")
    require(write_profile is None or (not old and measurement_profile == M.MEASUREMENT_PROFILE
            and task_feedback_profile == M.TASK_FEEDBACK_PROFILE), "WRITE_PROFILE_INPUT")
    arrivals = {}
    steps, at, last_event, index = [], scene['startMs'], scene['startMs'], 0
    windows, reports = {}, []
    names = [M.HEADS[i] for i in OLD_MAPPING] if old else M.HEADS
    for point in scene['points']:
        events = []
        while index < len(scene['events']) and scene['events'][index]['arrivalMs'] <= point['asOfMs']:
            event = scene['events'][index]; index += 1
            now = event['arrivalMs']
            if old:
                native = event['groups'].get('native19')
                if native is None:
                    continue  # Crucially does not change the old model's last-native gap.
                values = [v if m else 0.0 for v,m in zip(native['values'], native['mask'], strict=True)]
                events.append((values+[M.phi(now-last_event)], now-at))
            else:
                require(set(event['groups']) <= dimensions.keys(), 'GROUPS')
                if measurement_profile is not None:
                    event, windows, event_reports = M.align_measurements(event,windows)
                    reports.extend(event_reports)
                    if event is None:continue
                groups = {name:M.encode_group(group,name=name,input_units=input_units) for name,group in event['groups'].items()}
                timing = {}
                if write_profile is not None:
                    source_dt, initial, arrivals = M.source_write_timing(event, arrivals,
                        physiology_profile=physiology_profile, ambient_profile=ambient_profile, visual_profile=visual_profile)
                    timing = {'sourceDt':source_dt, 'sourceInitial':initial}
                events.append({'groups':groups, 'dt':now-at, 'gap':M.phi(now-last_event), **timing})
            at = last_event = now
        labels = [point['labels'][name] for name in names]
        steps.append({'events':events,'dt':point['asOfMs']-at,
            'y':[float(v['y']) if v['status']=='known' else 0.0 for v in labels],
            'mask':[v['status']=='known' for v in labels]})
        at = point['asOfMs']
    return {'scene':scene,'steps':steps,'counts':[sum(p['mask'][h] for p in steps) for h in range(len(names))],
            **({'measurementReports':reports} if measurement_profile is not None else {}),
            **({'taskFeedbackProfile':task_feedback_profile} if task_feedback_profile is not None else {}),
            **({'physiologyProfile':physiology_profile} if physiology_profile is not None else {}),
            **({'ambientProfile':ambient_profile} if ambient_profile is not None else {}),
            **({'visualProfile':visual_profile} if visual_profile is not None else {}),
            **({'writeProfile':write_profile} if write_profile is not None else {})}


def pack_batch(scenes, device, dtype=torch.float32, old=False):
    if old:
        return N1.pack_batch(scenes, device, dtype)
    profile=scenes[0].get('taskFeedbackProfile')
    require(all(s.get('taskFeedbackProfile')==profile for s in scenes),'TASK_FEEDBACK_PROFILE')
    physiology,ambient,visual=(scenes[0].get(k) for k in ('physiologyProfile','ambientProfile','visualProfile'))
    require(all(s.get('physiologyProfile')==physiology and s.get('ambientProfile')==ambient and s.get('visualProfile')==visual for s in scenes),'OWNER_PROFILE')
    dimensions=M.group_dimensions(profile,physiology,ambient,visual)
    write_profile = scenes[0].get('writeProfile')
    require(write_profile in (None, M.WRITE_PROFILE) and all(s.get('writeProfile') == write_profile for s in scenes), 'WRITE_PROFILE')
    b, t = len(scenes), max(len(s['steps']) for s in scenes)
    e = max(1, max(len(p['events']) for s in scenes for p in s['steps']))
    groups = {name:torch.zeros((b,t,e,2*n+2), dtype=dtype) for name,n in dimensions.items()}
    present = {name:torch.zeros((b,t,e), dtype=torch.bool) for name in dimensions}
    dt, gap = torch.zeros((b,t,e), dtype=dtype), torch.zeros((b,t,e), dtype=dtype)
    source_dt = torch.zeros((b,t,e), dtype=dtype) if write_profile is not None else None
    source_initial = torch.zeros((b,t,e), dtype=torch.bool) if write_profile is not None else None
    valid = torch.zeros((b,t,e), dtype=torch.bool); point_dt = torch.zeros((b,t), dtype=dtype)
    y = torch.zeros((b,t,7), dtype=dtype); mask = torch.zeros((b,t,7), dtype=torch.bool)
    counts, point_counts = [[0]*e for _ in range(t)], [0]*t
    group_counts = {name:[[0]*e for _ in range(t)] for name in dimensions}
    for i, scene in enumerate(scenes):
        for j, step in enumerate(scene['steps']):
            point_counts[j] += 1; point_dt[i,j] = step['dt']
            y[i,j] = torch.tensor(step['y'], dtype=dtype); mask[i,j] = torch.tensor(step['mask'])
            for k, event in enumerate(step['events']):
                counts[j][k] += 1; valid[i,j,k] = True
                dt[i,j,k], gap[i,j,k] = event['dt'], event['gap']
                if write_profile is not None:
                    source_dt[i,j,k] = event['sourceDt']; source_initial[i,j,k] = event['sourceInitial']
                for name, x in event['groups'].items():
                    groups[name][i,j,k] = torch.tensor(x,dtype=dtype); present[name][i,j,k] = True
                    group_counts[name][j][k] += 1
    return {'groups':{n:x.to(device) for n,x in groups.items()},
            'present':{n:x.to(device) for n,x in present.items()},
            **{n:x.to(device) for n,x in {'eventDt':dt,'gap':gap,'eventValid':valid,'pointDt':point_dt,'y':y,'mask':mask}.items()},
            'scenes':scenes,'eventCounts':counts,'pointCounts':point_counts,'groupCounts':group_counts,
            **({'writeProfile':write_profile,'sourceDt':source_dt.to(device),
                'sourceInitial':source_initial.to(device)} if write_profile is not None else {})}


def loss_weights(scenes):
    counts = [s['counts'] for s in scenes]
    valid = [sum(c[h]>0 for c in counts) for h in range(7)]
    heads = sum(n>0 for n in valid)
    return [[1/(heads*c[h]*valid[h]) if c[h] and valid[h] else 0.0 for h in range(7)] for c in counts]


def objective(logits, batch, weights, begin=0):
    end = begin+logits.shape[1]
    # Uncapped, stable Bernoulli likelihood; never train on quiet-capped modulation.
    losses = torch.nn.functional.binary_cross_entropy_with_logits(logits, batch['y'][:,begin:end], reduction='none')
    return (losses*batch['mask'][:,begin:end]*weights[:,None,:]).sum()


def counters(task_feedback_profile=None, physiology_profile=None, ambient_profile=None, visual_profile=None):
    return {**N1.new_counters(), 'groupExposures':{n:0 for n in M.group_dimensions(task_feedback_profile,physiology_profile,ambient_profile,visual_profile)}}


def train_batch(model, optimizer, batch, config, counts, budget, old=False):
    if old:
        try:
            return N1.train_batch(model, optimizer, batch, {**config,'auxWeight':.3}, counts, budget)
        finally:
            counts['groupExposures']['native19'] = counts['eventExposures']
    counts['batchesStarted'] += 1; counts['sceneExposures'] += len(batch['scenes'])
    optimizer.zero_grad(set_to_none=True)
    weights = torch.tensor(loss_weights(batch['scenes']), device=batch['y'].device, dtype=batch['y'].dtype)
    if not bool(weights.any()):
        counts['emptyBatches'] += 1; counts['batchesCompleted'] += 1
        return None
    total = 0.0
    for begin, logits in model.chunks(batch, config['chunkPoints'], counts, budget):
        loss = objective(logits,batch,weights,begin)
        require(bool(torch.isfinite(loss)), 'NONFINITE_LOSS')
        loss.backward(); total += float(loss.detach())
    grads = [p.grad for p in model.parameters() if p.grad is not None]
    require(grads and all(bool(torch.isfinite(g).all()) for g in grads), 'NONFINITE_GRADIENT')
    norm = nn.utils.clip_grad_norm_(model.parameters(),config['clipNorm'],error_if_nonfinite=True)
    budget(); counts['optimizerAttempts'] += 1; counts['optimizerInflight'] = True
    optimizer.step(); counts['updates'] += 1; counts['optimizerInflight'] = False
    require(all(bool(torch.isfinite(p).all()) for p in model.parameters()), 'NONFINITE_PARAMETER')
    counts['batchesCompleted'] += 1
    return {'loss':total,'preClipGradientNorm':float(norm)}


def summarize(scenes, predictions, available):
    by_scene = []
    for scene, probs in zip(scenes,predictions,strict=True):
        row = {'sceneId':scene['sceneId'],'familyId':scene['familyId'],'heads':{}}
        for h,name in enumerate(M.HEADS):
            status = {s:0 for s in N1.STATUSES}; valid=[]; refs=set(); strata={'original':[],'inserted_quiet':[]}
            for point, probability in zip(scene['points'],probs,strict=True):
                label=point['labels'][name];status[label['status']]+=1
                if label['status']!='known' or h not in available:
                    continue
                p=number(probability[h],0,1); y=label['y']; nll,brier=N1.point_scores(p,y)
                valid.append((nll,brier,y));strata[point['phase']].append((nll,brier))
                if label['targetRef'] is not None:refs.add(label['targetRef'])
            row['heads'][name]={'statuses':status,'predictionAvailable':h in available,'valid':len(valid),
                'positive':sum(v[2] for v in valid),'negative':sum(1-v[2] for v in valid),
                'distinctTargetRefs':len(refs),'nll':sum(v[0] for v in valid)/len(valid) if valid else None,
                'brier':sum(v[1] for v in valid)/len(valid) if valid else None,
                'strata':{n:{'valid':len(v),'nll':sum(x[0] for x in v)/len(v) if v else None,
                            'brier':sum(x[1] for x in v)/len(v) if v else None} for n,v in strata.items()}}
        by_scene.append(row)
    heads={}
    for h,name in enumerate(M.HEADS):
        rows=[s['heads'][name] for s in by_scene if s['heads'][name]['nll'] is not None]
        heads[name]={'available':h in available,'validScenes':len(rows),
            'validFamilies':len({s['familyId'] for s in by_scene if s['heads'][name]['nll'] is not None}),
            'validPoints':sum(v['valid'] for v in rows),'positive':sum(v['positive'] for v in rows),
            'negative':sum(v['negative'] for v in rows),'distinctSceneTargetRefs':sum(v['distinctTargetRefs'] for v in rows),
            'nll':sum(v['nll'] for v in rows)/len(rows) if rows else None,
            'brier':sum(v['brier'] for v in rows)/len(rows) if rows else None}
    def mean(indices):
        values=[heads[M.HEADS[i]]['nll'] for i in indices if heads[M.HEADS[i]]['nll'] is not None]
        return sum(values)/len(values) if values else None
    return {'heads':heads,'scenes':by_scene,'macroNll':mean(available),'commonMacroNll':mean(COMMON)}


@torch.no_grad()
def evaluate(model, scenes, device, config, budget, old=False):
    model.eval(); predictions=[]
    for start in range(0,len(scenes),config['batchScenes']):
        rows=scenes[start:start+config['batchScenes']]
        batch=pack_batch(rows,device,next(model.parameters()).dtype,old)
        probs=torch.cat([torch.sigmoid(logits).cpu() for _,logits in
                         model.chunks(batch,config['chunkPoints'],budget=budget)],dim=1).tolist()
        for scene,p in zip(rows,probs,strict=True):
            points=p[:len(scene['steps'])]
            if old:
                points=[[point[OLD_MAPPING.index(h)] if h in OLD_MAPPING else None for h in range(7)] for point in points]
            predictions.append(points)
    return summarize([s['scene'] for s in scenes],predictions,OLD_MAPPING if old else tuple(range(7))),predictions


def train_macro_priors(train):
    probabilities=[]
    for name in M.HEADS:
        rates=[]
        for s in train:
            values=[p['labels'][name]['y'] for p in s['points'] if p['labels'][name]['status']=='known']
            if values:rates.append(sum(values)/len(values))
        probabilities.append(sum(rates)/len(rates) if rates else None)
    return probabilities


def train_readout_baseline(train, manifest_sha256, label_rule_sha256):
    probabilities=train_macro_priors(train)
    require(all(p is not None for p in probabilities),'PRIOR_WITHOUT_KNOWN_TRAIN_LABELS')
    return M.validate_readout_baseline({'estimator':'scene-macro-known-v1','probabilities':probabilities,
        'trainManifestSha256':N1.digest(manifest_sha256),'labelRuleSha256':N1.digest(label_rule_sha256)})


def constant_baseline(train,dev):
    probabilities=train_macro_priors(train)
    available=tuple(i for i,p in enumerate(probabilities) if p is not None)
    return {'trainProbabilities':probabilities,
            'dev':summarize(dev,[[probabilities[:] for _ in s['points']] for s in dev],available)}


def parameter_pin(model, common=False):
    h=hashlib.sha256()
    for name,tensor in model.state_dict().items():
        if common and '.gain' in name:continue
        h.update(name.encode());h.update(str(list(tensor.shape)).encode())
        values=tensor.detach().cpu().reshape(-1).tolist()
        h.update(struct.pack('<'+'f'*len(values),*values))
    return h.hexdigest()


def gain_summary(model):
    rows={}
    if not isinstance(model,M.LiveN2) or not model.learned:return rows
    for group in model.group_dimensions:
        values=torch.cat([v.detach().cpu().reshape(-1) for n,v in model.groups[group].named_parameters() if n.startswith('gain')])
        rows[group]={'coordinates':values.numel(),'nonzero':int(torch.count_nonzero(values)),
                     'finite':bool(torch.isfinite(values).all()),'l2':float(torch.linalg.vector_norm(values))}
    return rows


def make_model(arm, manifest, readout_baseline=None):
    prior=arm.get('readoutMode')=='train-prior-v1'
    require((arm.get('readoutMode') is None or prior) and (readout_baseline is not None)==prior,'READOUT_MODE')
    if arm['kind']=='old20-n1':
        require(not prior,'READOUT_MODE')
        return N1.LiveN1(arm['hidden'],arm['tauInitMs'])
    config={k:arm[k] for k in ('hidden','projection','layers','gainMode')}
    config.update({k:manifest[k] for k in ('sourceVersions','e64Binding')})
    if prior:config['readoutBaseline']=readout_baseline
    if 'measurementProfile' in arm:
        require(arm['measurementProfile']==M.MEASUREMENT_PROFILE
                and manifest.get('measurementProfile')==M.MEASUREMENT_PROFILE,'MEASUREMENT_PROFILE')
        config['measurementProfile']=arm['measurementProfile']
    if 'inputUnits' in arm:
        require(arm['inputUnits']==M.INPUT_UNITS,'INPUT_UNITS')
        config['inputUnits']=arm['inputUnits']
    require(arm.get('taskFeedbackProfile')==manifest.get('taskFeedbackProfile'),'TASK_FEEDBACK_PROFILE')
    for key in ('physiologyProfile','ambientProfile','visualProfile'):
        require(arm.get(key)==manifest.get(key),'OWNER_PROFILE')
    for key in ('taskFeedbackProfile','transitionProfile','updateInitialization','physiologyProfile','physiologyMaxAgeMs','ambientProfile','visualProfile'):
        if key in arm:config[key]=arm[key]
    return M.LiveN2(config,arm['tauInitMs'])


def save_checkpoint(path, model, arm, manifest):
    prior=arm.get('readoutMode')=='train-prior-v1'
    baseline=model.config.get('readoutBaseline') if isinstance(model,M.LiveN2) else None
    require((baseline is not None)==prior,'READOUT_MODE')
    require((model.config.get('measurementProfile') if isinstance(model,M.LiveN2) else None)
            ==arm.get('measurementProfile'),'MEASUREMENT_PROFILE')
    require((model.config.get('inputUnits') if isinstance(model,M.LiveN2) else None)==arm.get('inputUnits'),'INPUT_UNITS')
    for key in ('taskFeedbackProfile','transitionProfile','updateInitialization','physiologyProfile','physiologyMaxAgeMs','ambientProfile','visualProfile'):
        require((model.config.get(key) if isinstance(model,M.LiveN2) else None)==arm.get(key),key.upper())
    if prior:M.validate_prior_buffer(model)
    torch.save({'format':'affect-live-n2-prior-checkpoint-v1' if prior else 'affect-live-n2-engineering-checkpoint-v1',
        'arm':arm,'sources':{k:manifest[k] for k in ('sourceVersions','e64Binding')
            + (('measurementProfile',) if 'measurementProfile' in arm else ())
            + tuple(k for k in ('taskFeedbackProfile','physiologyProfile','ambientProfile','visualProfile') if k in arm)},
        'stateDict':N1.clone_state(model),**({'readoutBaseline':baseline} if prior else {})},path)


def load_checkpoint(path, expected_sha, device='cpu'):
    require(sha256(path)==N1.digest(expected_sha),'CHECKPOINT_HASH')
    data=torch.load(path,map_location='cpu',weights_only=True)
    prior=data.get('format')=='affect-live-n2-prior-checkpoint-v1' if isinstance(data,dict) else False
    keys(data,('format','arm','sources','stateDict')+(('readoutBaseline',) if prior else ()))
    require(data['format'] in ('affect-live-n2-engineering-checkpoint-v1','affect-live-n2-prior-checkpoint-v1')
            and (data['arm'].get('readoutMode')=='train-prior-v1')==prior,'CHECKPOINT_FORMAT')
    model=(make_model(data['arm'],data['sources'],data['readoutBaseline']) if prior
           else make_model(data['arm'],data['sources']))
    model.load_state_dict(data['stateDict'],strict=True)
    require(all(bool(torch.isfinite(p).all()) for p in model.state_dict().values()),'CHECKPOINT_NONFINITE')
    if prior:M.validate_prior_buffer(model)
    return model.to(device).eval()



def export_checkpoint(directory, path, expected_sha, selected_parameter_sha):
    # Derived tau must be evaluated on the same CPU backend used by a cold reopen.
    # Read the persisted selection, not the live GPU model; never alter its state.
    canonical=load_checkpoint(path,expected_sha,device='cpu')
    require(parameter_pin(canonical)==N1.digest(selected_parameter_sha),'SELECTED_CHECKPOINT_PARAMETER')
    with torch.no_grad():
        return (N1.export_native if isinstance(canonical,N1.LiveN1) else M.export_native)(directory,canonical)


def fit(arm, seed, splits, manifest, config, device, directory, receipt, budget, *, train_manifest_sha256=None):
    old=arm['kind']=='old20-n1';torch.manual_seed(seed);rng=random.Random(seed)
    baseline=(train_readout_baseline(splits['train'],train_manifest_sha256,manifest['labelRuleSha256'])
              if arm.get('readoutMode')=='train-prior-v1' else None)
    model=(make_model(arm,manifest,baseline) if baseline is not None else make_model(arm,manifest)).to(device)
    if baseline is not None:receipt['readoutBaseline']=baseline
    training={**config['training'],'clipNorm':config['optimizer']['clipNorm']}
    train=[compile_scene(s,old,measurement_profile=arm.get('measurementProfile'),input_units=arm.get('inputUnits'),task_feedback_profile=arm.get('taskFeedbackProfile'),physiology_profile=arm.get('physiologyProfile'),ambient_profile=arm.get('ambientProfile'),visual_profile=arm.get('visualProfile')) for s in splits['train']]
    dev=[compile_scene(s,old,measurement_profile=arm.get('measurementProfile'),input_units=arm.get('inputUnits'),task_feedback_profile=arm.get('taskFeedbackProfile'),physiology_profile=arm.get('physiologyProfile'),ambient_profile=arm.get('ambientProfile'),visual_profile=arm.get('visualProfile')) for s in splits['dev']]
    counts=counters(arm.get("taskFeedbackProfile"),arm.get("physiologyProfile"),arm.get("ambientProfile"),arm.get("visualProfile"))
    receipt.update({'state':'RUNNING','arm':arm,'seed':seed,'counters':counts,'history':[],
        'parameterCount':sum(p.numel() for p in model.parameters()),'initialParameterSha256':parameter_pin(model),
        'initialSharedParameterSha256':parameter_pin(model,True),
        'trainingObjective':'original n1 three heads plus 0.3 aux' if old else 'seven heads, scene-normalized stable logit NLL'})
    optimizer=torch.optim.Adam(model.parameters(),lr=config['optimizer']['learningRate'],
                               weight_decay=config['optimizer']['weightDecay'])
    best_score,best_state,best_update=math.inf,None,None
    for epoch in range(1,training['maxEpochs']+1):
        order=list(range(len(train)));rng.shuffle(order);model.train()
        losses=[];norms=[]
        for start in range(0,len(order),training['batchScenes']):
            budget()
            if counts['updates']>=training['maxUpdatesPerFit']:break
            batch=pack_batch([train[i] for i in order[start:start+training['batchScenes']]],device,old=old)
            result=train_batch(model,optimizer,batch,training,counts,budget,old)
            if result is not None:losses.append(result['loss']);norms.append(result['preClipGradientNorm'])
        metrics,_=evaluate(model,dev,device,training,budget,old)
        score=metrics['commonMacroNll'];require(score is not None and math.isfinite(score),'DEV_WITHOUT_COMMON_LABELS')
        if score<best_score:
            best_score,best_state,best_update=score,N1.clone_state(model),counts['updates']
        receipt['history'].append({'epoch':epoch,'updates':counts['updates'],'devCommonMacroNll':score,
            'devHeadNll':{n:v['nll'] for n,v in metrics['heads'].items()},
            'trainBatchLossMean':sum(losses)/len(losses) if losses else None,
            'preClipGradientNormMax':max(norms) if norms else None})
        if counts['updates']>=training['maxUpdatesPerFit']:break
    require(counts['updates']>0 and best_state is not None,'NO_TRAIN_UPDATES')
    receipt['terminalParameterSha256']=parameter_pin(model)
    receipt['terminalGain']=gain_summary(model)
    model.load_state_dict(best_state)
    metrics,predictions=evaluate(model,dev,device,training,budget,old)
    budget()
    directory.mkdir(exist_ok=False)
    checkpoint=directory/'best-state.pt';save_checkpoint(checkpoint,model,arm,manifest)
    checkpoint_sha,selected_sha=sha256(checkpoint),parameter_pin(model)
    export=export_checkpoint(directory/'native',checkpoint,checkpoint_sha,selected_sha)
    receipt.update({'state':'COMPLETE','bestUpdate':best_update,'bestDev':metrics,'native':export,
                    'checkpointSha256':checkpoint_sha,'selectedParameterSha256':selected_sha,
                    'selectedGain':gain_summary(model)})
    write_json(directory/'dev-predictions.json',{'heads':list(M.HEADS),'scenes':[
        {'sceneId':s['sceneId'],'probabilities':p} for s,p in zip(splits['dev'],predictions,strict=True)]})
    write_json(directory/'fit.json',receipt)
    return model


def validate_config(config):
    keys(config,('schemaVersion','purpose','sourceSha256','runtime','execution','arms','seeds','optimizer','training','selectionHeads'))
    require(config['schemaVersion']==CONFIG_SCHEMA and config['purpose']=='synthetic-closed-loop','CONFIG_PURPOSE')
    require(config['selectionHeads']==[M.HEADS[i] for i in COMMON],'COMMON_SELECTION_HEADS')
    require(set(config['sourceSha256'])==set(SOURCE_PATHS),'SOURCE_CLOSURE')
    for d in config['sourceSha256'].values():N1.digest(d)
    keys(config['runtime'],('python','torch'));keys(config['execution'],('hostname','device','deviceName','cpuThreads','maxSeconds'))
    require(config['execution']['cpuThreads']==1,'CPU_THREADS');number(config['execution']['maxSeconds'],1)
    require(isinstance(config['arms'],list) and config['arms'],'ARMS')
    ids=set()
    for arm in config['arms']:
        required=('id','kind','hidden','tauInitMs')
        keys(arm,required,('projection','layers','gainMode','readoutMode','measurementProfile','inputUnits','taskFeedbackProfile','transitionProfile','updateInitialization','physiologyProfile','physiologyMaxAgeMs','ambientProfile','visualProfile') if arm.get('kind')=='n2' else ())
        require(arm['kind'] in ('old20-n1','n2'),'ARM_KIND')
        N1.identifier(arm['id']);require(arm['id'] not in ids and '/' not in arm['id'] and ':' not in arm['id'],'ARM_ID')
        ids.add(arm['id']);integer(arm['hidden'],1,64 if arm['kind']=='old20-n1' else 1024)
        require(M.TAU_MIN<number(arm['tauInitMs'])<M.TAU_MAX,'TAU_INIT')
        if arm['kind']=='n2':
            keys(arm,required+('projection','layers','gainMode'),('readoutMode','measurementProfile','inputUnits','taskFeedbackProfile','transitionProfile','updateInitialization','physiologyProfile','physiologyMaxAgeMs','ambientProfile','visualProfile'))
            require('readoutMode' not in arm or arm['readoutMode']=='train-prior-v1','READOUT_MODE')
            require('measurementProfile' not in arm or arm['measurementProfile']==M.MEASUREMENT_PROFILE,'MEASUREMENT_PROFILE')
            require('inputUnits' not in arm or arm['inputUnits']==M.INPUT_UNITS,'INPUT_UNITS')
            for key,expected in (('taskFeedbackProfile',M.TASK_FEEDBACK_PROFILE),('transitionProfile',M.TRANSITION_PROFILE),
                                 ('updateInitialization',M.UPDATE_INITIALIZATION),('physiologyProfile',M.PHYSIOLOGY_PROFILE),('ambientProfile',M.AMBIENT_PROFILE),('visualProfile',M.VISUAL_PROFILE)):
                require(key not in arm or arm[key]==expected,key.upper())
            require(('physiologyProfile' in arm)==('physiologyMaxAgeMs' in arm),'PHYSIOLOGY_FRESHNESS')
            require('physiologyProfile' not in arm or arm['physiologyMaxAgeMs']==30000,'PHYSIOLOGY_FRESHNESS')
            require(not ('physiologyProfile' in arm or 'ambientProfile' in arm or 'visualProfile' in arm) or arm.get('measurementProfile')==M.MEASUREMENT_PROFILE,'OWNER_MEASUREMENT_PROFILE')
            integer(arm['projection'],1,512);integer(arm['layers'],1,2)
            require(arm['gainMode'] in ('fixed','learned'),'GAIN_MODE')
    require(isinstance(config['seeds'],list) and config['seeds'] and len(set(config['seeds']))==len(config['seeds']),'SEEDS')
    for seed in config['seeds']:integer(seed,0,2**32-1)
    keys(config['optimizer'],('learningRate','weightDecay','clipNorm'))
    for k,v in config['optimizer'].items():number(v,0);require(k=='weightDecay' or v>0,'OPTIMIZER')
    keys(config['training'],('batchScenes','chunkPoints','maxEpochs','maxUpdatesPerFit'))
    tr=config['training'];require(tr['batchScenes']==16 and tr['chunkPoints']==256,'BATCH_CHUNK')
    integer(tr['maxEpochs'],1);integer(tr['maxUpdatesPerFit'],1)
    return config


def comparisons(fits):
    out=[]
    for a in fits:
        for b in fits:
            aa,bb=a['arm'],b['arm']
            if a['seed']!=b['seed'] or aa['kind']!='n2' or aa.get('gainMode')!='learned':continue
            if bb['kind']!='n2' or bb['gainMode']!='fixed':continue
            if any(aa[k]!=bb[k] for k in ('hidden','projection','layers','tauInitMs')):continue
            if aa.get('readoutMode')!=bb.get('readoutMode'):continue
            if aa.get('measurementProfile')!=bb.get('measurementProfile'):continue
            if aa.get('inputUnits')!=bb.get('inputUnits'):continue
            if any(aa.get(k)!=bb.get(k) for k in ('taskFeedbackProfile','transitionProfile','updateInitialization','physiologyProfile','physiologyMaxAgeMs','ambientProfile','visualProfile')):continue
            matched=all(a['counters'][k]==b['counters'][k] for k in
                ('updates','sceneExposures','eventExposures','pointExposures','groupExposures','emptyBatches'))
            matched=matched and a['initialSharedParameterSha256']==b['initialSharedParameterSha256']
            out.append({'learned':aa['id'],'fixed':bb['id'],'seed':a['seed'],'matchedBudgetAndSharedInit':matched,
                'devCommonNllDifference':a['bestDev']['commonMacroNll']-b['bestDev']['commonMacroNll'],
                'headNllDifferences':{h:(a['bestDev']['heads'][h]['nll']-b['bestDev']['heads'][h]['nll'])
                    if a['bestDev']['heads'][h]['nll'] is not None and b['bestDev']['heads'][h]['nll'] is not None else None for h in M.HEADS}})
    return out


def run(manifest_path,manifest_sha,config_path,config_sha,output,source_root):
    started=time.monotonic()
    require(sha256(config_path)==N1.digest(config_sha),'CONFIG_HASH')
    config=validate_config(strict_json(config_path));N1.verify_sources(config,source_root)
    # Uses original explicit hostname/device/runtime check; no notebook CUDA fallback.
    device=N1.execution_device(config)
    output=Path(output);output.mkdir(exist_ok=False)
    receipt={'format':'affect-live-n2-engineering-run-v1','status':'RUNNING','pid':os.getpid(),
        'configSha256':config_sha,'manifestSha256':manifest_sha,'sourceSha256':config['sourceSha256'],
        'execution':config['execution'],'runtime':config['runtime'],'fits':[],'testOpened':False,
        'quality':'SYNTHETIC_ENGINEERING_ONLY','liveActivation':False,'v0':{'status':'NOT_RUN'}}
    def budget():
        if time.monotonic()-started>config['execution']['maxSeconds']:raise TimeoutError('RUN_DEADLINE')
    try:
        manifest,splits,pins=load_numeric(manifest_path,manifest_sha)
        require(manifest['contractSha256']==config['sourceSha256']['research/affect-live-n2/CONTRACT.md'],'DATA_CONTRACT_PIN')
        receipt['sceneSha256']=pins;receipt['labelRuleSha256']=manifest['labelRuleSha256']
        receipt['dataSupport']={s:{'families':len({x['familyId'] for x in scenes}),'scenes':len(scenes),
            'events':sum(len(x['events']) for x in scenes),'points':sum(len(x['points']) for x in scenes)} for s,scenes in splits.items()}
        write_json(output/'config.json',config);write_json(output/'data-manifest.json',manifest)
        receipt['constant']=constant_baseline(splits['train'],splits['dev'])
        for arm in config['arms']:
            for seed in config['seeds']:
                budget();entry={'arm':arm,'seed':seed,'state':'STARTING'};receipt['fits'].append(entry)
                model=fit(arm,seed,splits,manifest,config,device,output/f"{arm['id']}-seed{seed}",entry,budget,
                          **({'train_manifest_sha256':manifest_sha} if arm.get('readoutMode')=='train-prior-v1' else {}))
                del model
        budget()
        receipt['gainComparisons']=comparisons(receipt['fits'])
        receipt['actualUpdates']=sum(f['counters']['updates'] for f in receipt['fits'])
        receipt['plannedFits']=len(config['arms'])*len(config['seeds'])
        N1.verify_sources(config,source_root)
        receipt['status']='COMPLETE'
        return receipt
    except BaseException as exc:
        receipt['status']='FAILED'
        receipt['error']={'type':type(exc).__name__,'code':str(exc) if isinstance(exc,(ValueError,TimeoutError)) else 'RUNTIME_FAILURE'}
        raise
    finally:
        receipt['elapsedSeconds']=time.monotonic()-started
        write_json(output/'result.json',receipt)


def main():
    ap=argparse.ArgumentParser()
    for name in ('manifest','manifest-sha256','config','config-sha256','output','source-root'):
        ap.add_argument('--'+name,required=True)
    a=ap.parse_args()
    result=run(a.manifest,a.manifest_sha256,a.config,a.config_sha256,a.output,a.source_root)
    print(json.dumps({'status':result['status'],'fits':len(result['fits']),'updates':result['actualUpdates']}))


if __name__=='__main__':
    main()
