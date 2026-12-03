"""Frozen observation reliability study; stdlib preparation, no optimizer or device.
Generate new DSP scenarios, then prepare only from the existing neutral native-loop receipts.
The original TypeScript label helper is the sole label algorithm.
"""
import argparse
from collections import Counter, defaultdict
from copy import deepcopy
import hashlib
import importlib.util
import json
import math
from pathlib import Path
import random
import re
import subprocess
import sys

SCHEMA = 'affect-observation-study/1'
VIEWS = ('clean', 'noise', 'stale', 'delay', 'missing', 'irrelevant', 'cadence_fast', 'cadence_slow')
HEADS = ('p1_10', 'p1_30', 'p1_120', 'p2_10', 'p2_30', 'p2_120', 'p3_next')
GROUP_DIMS = {'B12': 12, 'D6': 6}
START, DURATION = 1_000_000, 420_000
DECISIONS = (64_000, 84_000, 104_000, 124_000)
SOURCE_PATHS = ('research/affect-live-n2/model.py', 'research/affect-live-n2/train.py',
    'research/affect-live-n2/CONTRACT.md', 'research/affect-live-n1/train.py',
    'src/affect-live-network-n2.ts', 'src/affect-live-network.ts', 'src/affect-live-state.ts')
LABEL_PATH = 'research/affect-live-n1/native-labels.ts'
NOISE_SD = {'B12': (.35, .35, .12, .35, 1., 1., 1., .2, .05, .03, .03, .15),
            'D6': (.05, .05, .3, .3, .3, .05)}
BOUNDS = {'B12': {1: (0, None), 6: (0, None), 8: (0, None), 9: (0, 1), 10: (0, 1), 11: (0, None)},
          'D6': {0: (0, 1), 1: (0, 1), 5: (0, 1)}}
COLLECTOR_FILES = ('scenario.json', 'raw-evidence.json', 'journal.json', 'label-input.json',
                   'labels-detailed.json', 'n1.scene.json', 'n1.audit.json', 'n2.scene.json')


def need(ok, code):
    if not ok:
        raise ValueError('OBSERVATION_' + code)


def encode(value):
    return json.dumps(value, ensure_ascii=False, sort_keys=True, allow_nan=False, separators=(',', ':'))


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def read_json(path):
    def unique(pairs):
        result = {}
        for k, v in pairs:
            need(k not in result, 'DUPLICATE_JSON_KEY')
            result[k] = v
        return result
    return json.loads(Path(path).read_text(encoding='utf-8-sig'), object_pairs_hook=unique,
                      parse_constant=lambda _: need(False, 'NONFINITE_JSON'))


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('x', encoding='utf-8', newline='\n') as f:
        f.write(encode(value) + '\n')
    return digest(path)


def fresh_output(path, description):
    root = Path(path).resolve()
    root.mkdir(parents=True, exist_ok=False)
    (root / 'INDEX.md').write_text(description + '\n', encoding='utf-8')
    return root


def seeded(*parts):
    return random.Random(int.from_bytes(hashlib.sha256(encode(parts).encode()).digest()[:8], 'big'))


def identifier(text):
    need(isinstance(text, str) and re.fullmatch(r'[A-Za-z0-9_.-]{1,128}', text), 'IDENTIFIER')
    return text


def load_dsp(path):
    root = Path(path).resolve()
    result = {}
    for name in ('m1', 'prosody', 'affect_features'):
        spec = importlib.util.spec_from_file_location('_observation_' + name, root / (name + '.py'))
        need(spec is not None and spec.loader is not None, 'DSP_SOURCE')
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        result[name] = module
    return result


def make_scenario(edge, split, family, variant):
    """A past acoustic trajectory causes later partner behavior in this synthetic environment.
    The last B observation and native turn values match; no future risk/label is an input.
    """
    name = 'obs-' + split + '-' + str(family).zfill(2)
    m1, pb = edge['m1'].M1(), edge['prosody'].ProsodyB()
    pb.m1 = m1
    versions = edge['affect_features'].source_versions()
    # Dev uses held-out combinations of these same mechanisms, not new real-world families.
    shift = (family % 3) * .25 + (.125 if split == 'dev' else 0)
    rhythm = 3.1 + (family % 4) * .23 + (.115 if split == 'dev' else 0)
    trajectory = (.2, .4, .6, .8, .5) if variant == 0 else (.8, .6, .4, .2, .5)
    utterances = [(3 + 12*i + shift, 7 + 12*i + shift, trajectory[i]) for i in range(5)]
    rng, schedule, frame_hash = seeded(name, 'frames'), [], hashlib.sha256()
    completed, summary_count = 0, 0
    try:
        for k in range(1876):  # The same 60-second, 32-ms physical frame schedule in both variants.
            t = k * .032
            active = next(((i, u) for i, u in enumerate(utterances) if u[0] <= t < u[1]), None)
            level = active[1][2] if active else .5
            phase = 2 * math.pi * rhythm * t
            frame = {'t': START/1000 + t, 'p': .92 if active else .08,
                     'db': -39 + 16*level + 3*math.sin(phase) + rng.gauss(0, .15) if active else -61 + rng.gauss(0, .15),
                     'f0': 3*math.sin(phase*.35) + (level-.5)*5 if active else 0,
                     'voiced': active is not None, 'on': active is not None, 'playing': False}
            frame_hash.update((encode(frame) + '\n').encode())
            for summary in m1.push(frame):
                summary_count += 1
                if summary_count % 2:  # Frozen subsampling of real summaries, not an invented feature.
                    continue
                wire = edge['affect_features'].from_m1(summary, versions)
                schedule.append({'kind': 'features', 'id': 'd-' + str(summary_count),
                    'atMs': START + round(t*1000) + 32,
                    'sampleStartMs': round(wire['t_start']*1000), 'sampleEndMs': round(wire['t_end']*1000),
                    'sourceHeardId': None, 'groups': wire['groups']})
            pb.frame(frame)
            while completed < 5 and utterances[completed][1] <= t:
                i = completed; completed += 1
                on, off, _ = utterances[i]
                uid = 'heard-' + str(i)
                summary = pb.verdict({'ev': 'turn_end', 't_speech_on': START/1000+on,
                    't_speech_off': START/1000+off, 'report': {'track_id': 'track-'+str(i), 'seq': i+1}})
                summary['own_sound'] = False
                wire = edge['affect_features'].from_prosody(summary,
                    {'body_id': 'synthetic', 'session': 'synthetic', 'seq': i+1}, versions)
                heard_at = START + round(t*1000) + 100
                schedule.append({'kind': 'heard', 'id': uid, 'atMs': heard_at,
                    'sampleStartMs': round((START/1000+on)*1000), 'sampleEndMs': round((START/1000+off)*1000),
                    'text': 'Synthetic observation.', 'addressed': 'to_her',
                    'turn': {'endProbability': .5, 'backchannel': False, 'event': 'ended'}})
                schedule.append({'kind': 'features', 'id': 'b-'+str(i),
                    'atMs': START+62_500 if i == 4 else heard_at+20,
                    'sampleStartMs': round(wire['t_start']*1000), 'sampleEndMs': round(wire['t_end']*1000),
                    'sourceHeardId': uid, 'groups': wire['groups']})
    finally:
        pb.close()
    for i, offset in enumerate(DECISIONS):
        failed = i % 2 == 0  # The same balanced attempt schedule in every family; no acoustic/channel factor coupling.
        logits = {key: -4 for key in ('THINK', 'RECALL', 'SPEAK', 'ASK', 'ACT', 'REST', 'SILENT')}
        logits.update(SPEAK=.5, SILENT=0)
        schedule.append({'kind': 'decide', 'id': 'decision-'+str(i), 'atMs': START+offset,
            'decision': {'version': 5, 'z': logits, 'payloads': {'SPEAK': {'mode': 'SAY', 'say': 'Synthetic response.'}}},
            'outcome': {'dispatch': 'not_sent' if failed else 'handed_over',
                'playbackStartAfterMs': None if failed else 150,
                'terminalAfterMs': None if failed else 2500,
                'terminal': None if failed else ('complete' if variant == 0 else 'speech_to_her')}})
        if variant == 1:  # Exogenous continuation is independent of whether this arm sends.
            schedule.append({'kind': 'heard', 'id': 'continuation-'+str(i), 'atMs': START+offset+1600,
                'sampleStartMs': START+offset+300, 'sampleEndMs': START+offset+1500,
                'text': 'Synthetic continuation.', 'addressed': 'to_her',
                'turn': {'endProbability': .5, 'backchannel': False, 'event': 'ended'}})
    schedule.sort(key=lambda row: row['atMs'])
    scene = {'format': 'affect-native-loop/1', 'sceneId': name+'-v'+str(variant), 'familyId': name,
             'split': split, 'startMs': START, 'endMs': START+DURATION, 'schedule': schedule}
    audit = {'sceneId': scene['sceneId'], 'variant': variant, 'frameCount': 1876,
             'frameSha256': frame_hash.hexdigest(), 'versions': versions,
             'latestMatchedObservation': 'b-4', 'labels': 'NOT_BUILT', 'ownSound': False}
    return scene, audit


def generate(edge_source, output):
    out = fresh_output(output, 'New controlled synthetic DSP scenarios; no labels, Host replay, optimizer or device.')
    edge = load_dsp(edge_source)
    scenarios, proofs = [], []
    for split, count in (('train', 8), ('dev', 4)):
        for family in range(count):
            for variant in (0, 1):
                value, proof = make_scenario(edge, split, family, variant)
                scenarios.append(value); proofs.append(proof)
    validate_scenarios(scenarios)
    scenario_sha = write_json(out/'scenarios.json', scenarios)
    write_json(out/'sample-two.json', scenarios[:2])
    root = Path(edge_source).resolve()
    receipt = {'schema': SCHEMA, 'generatorSha256': digest(__file__), 'scenariosSha256': scenario_sha,
        'producerSha256': {name+'.py': digest(root/(name+'.py')) for name in edge},
        'trainBaseScenes': 16, 'devBaseScenes': 8, 'testOpened': False, 'provenance': proofs}
    write_json(out/'source.json', receipt)
    return receipt


def validate_scenarios(scenarios):
    need(isinstance(scenarios, list) and len(scenarios) == 24, 'BASE_SCENE_COUNT')
    families, ids = defaultdict(list), set()
    for s in scenarios:
        identifier(s['sceneId']); identifier(s['familyId'])
        need(s['sceneId'] not in ids and s['split'] in ('train', 'dev'), 'SCENE_SPLIT')
        ids.add(s['sceneId']); families[s['familyId']].append(s)
        need(s['startMs'] == START and s['endMs'] == START+DURATION, 'SCENE_INTERVAL')
    need(Counter(s['split'] for s in scenarios) == {'train': 16, 'dev': 8}, 'SPLIT_COUNT')
    for rows in families.values():
        need(len(rows) == 2 and len({s['split'] for s in rows}) == 1, 'FAMILY_LEAKAGE')
        latest = [next(s for s in row['schedule'] if s['id'] == 'b-4') for row in rows]
        need(latest[0] == latest[1], 'CURRENT_OBSERVATION_NOT_MATCHED')
    need(len(families) == 12, 'FAMILY_COUNT')


def load_collection(path, scenarios, scenario_sha):
    root = Path(path).resolve()
    index = read_json(root/'INDEX.json')
    need(index['arm'] == 'neutral' and index['weightsSha256'] is None and index['noModelOrTokenizer'] is True
         and index['noTraining'] is True and index['scenariosSha256'] == scenario_sha, 'COLLECTION_BINDING')
    receipts = read_json(root/'results.json')
    need(len(receipts) == len(scenarios) and len({r['sceneId'] for r in receipts}) == len(receipts), 'COLLECTION_COUNT')
    by_id = {r['sceneId']: r for r in receipts}
    result, pins = [], {'INDEX.json': digest(root/'INDEX.json'), 'results.json': digest(root/'results.json')}
    for scenario in scenarios:
        sid = scenario['sceneId']; receipt = by_id[sid]; directory = root/sid
        need(read_json(directory/'result.json') == receipt, 'RECEIPT_BINDING')
        need(receipt['schema'] == 'controlled-native-loop-result/1' and receipt['arm'] == 'neutral'
             and receipt['split'] == scenario['split'] and receipt['familyId'] == scenario['familyId']
             and receipt['retainedAfterEnd'] == 0, 'COLLECTION_INCOMPLETE')
        need(set(receipt['files']) == set(COLLECTOR_FILES), 'COLLECTION_FILES')
        for name, sha in receipt['files'].items():
            need(digest(directory/name) == sha, 'COLLECTION_HASH')
            pins[sid+'/'+name] = sha
        pins[sid+'/result.json'] = digest(directory/'result.json')
        need(read_json(directory/'scenario.json') == scenario, 'SCENARIO_CHANGED')
        raw = read_json(directory/'raw-evidence.json')
        need(raw['completed'] is True and not raw['captureErrors'] and not raw['closeErrors']
             and raw['arm'] == 'neutral' and raw['model'] == 'SCRIPTED_RAW_NOT_A_MODEL'
             and raw['tokenizer'] == 'SYNTHETIC_MESSAGE_COUNT_NOT_A_TOKENIZER', 'CAPTURE_FAILED')
        scene, labels = read_json(directory/'n2.scene.json'), read_json(directory/'label-input.json')
        need(scene['sceneId'] == sid and labels['sceneId'] == sid and scene['startMs'] == START
             and labels['endMs'] == START+DURATION, 'LABEL_BINDING')
        # Exact physical sample timestamps come from the admitted wire/journal, not inverted encoded age.
        journal = read_json(directory/'journal.json')
        rows = journal['records']
        samples = {}
        for row in rows:
            value = row['value']
            if row['stream'] == 'events' and isinstance(value, dict) and value.get('event') == 'affect_features':
                samples['dense-'+str(value['ref']['seq'])] = {
                    'sampleStartMs': value['record']['t_start']*1000,
                    'sampleEndMs': value['record']['t_end']*1000}
        for e in scene['events']:
            if any(g in e['groups'] for g in GROUP_DIMS):
                need(e['recordRef'] in samples, 'SAMPLE_PROVENANCE')
        result.append({'scenario': scenario, 'scene': scene, 'input': labels, 'samples': samples})
    return result, pins


def train_marginals(bases):
    pools = {g: [[] for _ in range(n)] for g, n in GROUP_DIMS.items()}
    for base in bases:
        if base['scenario']['split'] != 'train':
            continue
        for e in base['scene']['events']:
            for g in GROUP_DIMS:
                if g in e['groups']:
                    item = e['groups'][g]
                    for i, (value, mask) in enumerate(zip(item['values'], item['mask'], strict=True)):
                        if mask:
                            pools[g][i].append(value)
    return pools


def shifted_group(group, delta):
    result = deepcopy(group)
    if result['ageMs'] is not None:
        result['ageMs'] += delta
    return result


def corrupt_group(group, name, view, rng, pools):
    result = deepcopy(group)
    # Draw for every coordinate, including already-missing coordinates: acquisition masks do not shift the noise/missing RNG.
    draws = [rng.gauss(0, sd) for sd in NOISE_SD[name]] if view == 'noise' else [rng.random() for _ in result['mask']]
    for i, mask in enumerate(result['mask']):
        if not mask:
            continue
        if view == 'noise':
            value = result['values'][i] + draws[i]
            lo, hi = BOUNDS[name].get(i, (None, None))
            if lo is not None: value = max(lo, value)
            if hi is not None: value = min(hi, value)
            result['values'][i] = value
        elif view == 'missing' and draws[i] < .3:
            result['values'][i], result['mask'][i] = 0., False
        elif view == 'irrelevant':
            need(pools[name][i], 'TRAIN_MARGINAL_MISSING')
            result['values'][i] = pools[name][i][min(len(pools[name][i])-1, int(draws[i]*len(pools[name][i])))]
    if not any(result['mask']): result['ageMs'] = None
    return result


def transform(base, view, pools):
    need(view in VIEWS, 'VIEW')
    rows, audit, previous, ordinal = [], [], {}, Counter()
    family = base['scenario']['familyId']
    for order, event in enumerate(base['scene']['events']):
        if 'native19' in event['groups']:
            need(set(event['groups']) == {'native19'}, 'MIXED_NATIVE_RECORD')
            rows.append((event['arrivalMs'], order, 0, deepcopy(event)))
            continue
        need(set(event['groups']) <= set(GROUP_DIMS), 'UNSUPPORTED_GROUP')
        for name, group in event['groups'].items():
            i = ordinal[name]; ordinal[name] += 1
            source, original_at = event['recordRef'], event['arrivalMs']
            physical = base['samples'][source]
            chosen = (source, original_at, group, physical)
            stale = view == 'stale' and i % 3 == 2 and name in previous
            if stale: chosen = previous[name]
            else: previous[name] = chosen
            source, sample_arrival, values, physical = chosen
            delay = 4500 if view == 'delay' and i % 3 == 2 else 0
            at = original_at + delay
            values = shifted_group(values, at-sample_arrival)
            values = corrupt_group(values, name, view, seeded(family, name, i, view), pools)
            copies = (0,) if view == 'cadence_slow' or name == 'B12' else (0, 500, 1000) if view == 'cadence_fast' else (0, 500)
            for copy_index, gap in enumerate(copies):
                arrival = at + gap
                need(arrival <= base['scene']['endMs'], 'TRANSFORM_AFTER_END')
                record_ref = event['recordRef']+'-'+name+'-r'+str(copy_index)
                row = {'recordRef': record_ref, 'arrivalMs': arrival, 'externalStimulus': False,
                       'groups': {name: shifted_group(values, gap)}}
                rows.append((arrival, order, copy_index, row))
                audit.append({'recordRef': record_ref, 'sourceSampleRef': source+'/'+name,
                    'physical': physical, 'firstSourceArrivalMs': sample_arrival, 'arrivalMs': arrival,
                    'repeatedCache': stale or copy_index > 0, 'delayedFirst': delay > 0 and copy_index == 0,
                    'scheduledSampleRef': event['recordRef']+'/'+name, 'view': view})
    rows.sort(key=lambda row: row[:3])
    return [row[3] for row in rows], sorted(audit, key=lambda row: row['arrivalMs'])


def common_grid(base, views):
    result = sorted({p['asOfMs'] for p in base['scene']['points']} |
                    {e['arrivalMs'] for events in views.values() for e in events})
    need(result and len(result) < 256, 'COMMON_GRID_LIMIT')
    return result


def label_grids(source_root, requests, node='node'):
    """Run only the existing pure label helper; neither Host nor a network/model is launched."""
    helper = Path(source_root).resolve()/LABEL_PATH
    script = """import { readFileSync } from 'node:fs';
import { labelNativeHorizons } from %s;
const rows = JSON.parse(readFileSync(0, 'utf8'));
process.stdout.write(JSON.stringify(rows.map(r => r.times.map(asOfMs =>
  ({asOfMs, labels: labelNativeHorizons(r.input, asOfMs)})))));
""" % json.dumps(helper.as_uri())
    child = subprocess.run([node, '--input-type=module', '-e', script], input=encode(requests),
                           text=True, encoding='utf-8', capture_output=True, timeout=120, check=False)
    need(child.returncode == 0, 'LABEL_HELPER_FAILED:' + child.stderr[-1000:])
    result = json.loads(child.stdout)
    need(len(result) == len(requests), 'LABEL_HELPER_COUNT')
    return result


def numeric_scene(base, view, events, detailed, masked=False):
    sid = base['scenario']['sceneId']+'--'+view
    copied = deepcopy(events)
    if masked:
        for e in copied:
            for name, n in GROUP_DIMS.items():
                if name in e['groups']:
                    e['groups'][name].update(values=[0.]*n, mask=[False]*n, ageMs=None)
    event_times = {e['arrivalMs'] for e in copied}
    original = {p['asOfMs'] for p in base['scene']['points']}
    return {'sceneId': sid, 'familyId': base['scenario']['familyId'],
        'startMs': base['scene']['startMs'], 'endMs': base['scene']['endMs'], 'events': copied,
        'points': [{'asOfMs': p['asOfMs'], 'phase': 'original' if p['asOfMs'] in event_times | original else 'inserted_quiet',
            'labels': {head: {key: p['labels'][head][key] for key in ('y', 'status', 'targetRef')} for head in HEADS}}
            for p in detailed]}


def support(scenes):
    result = {}
    for head in HEADS:
        counts, targets, means = Counter(), set(), []
        for s in scenes:
            ys = []
            for p in s['points']:
                label = p['labels'][head]; counts[label['status']] += 1
                if label['status'] == 'known':
                    need(type(label['y']) is int and label['y'] in (0, 1), 'KNOWN_LABEL')
                    counts['positive' if label['y'] else 'negative'] += 1; ys.append(label['y'])
                    if label['targetRef'] is not None:
                        targets.add((s['sceneId'].split('--')[0], label['targetRef']))
                else: need(label['y'] is None, 'UNKNOWN_NOT_NEGATIVE')
            if ys: means.append(sum(ys)/len(ys))
        result[head] = {**{k: counts[k] for k in ('known', 'positive', 'negative', 'censored', 'unexposed', 'unknown')},
            'uniqueTargets': len(targets), 'knownScenes': len(means),
            'sceneMacroPrior': sum(means)/len(means) if means else None}
    return result


def qualification(rows):
    table, reasons = {}, []
    for split in ('train', 'dev'):
        table[split] = {}
        for view in VIEWS:
            stats = support([s for s, meta in rows if meta['split'] == split and meta['view'] == view])
            table[split][view] = stats
            for head, values in stats.items():
                if not values['positive'] or not values['negative']:
                    reasons.append(split+'/'+view+'/'+head+':MISSING_CLASS')
    return {'status': 'READY' if not reasons else 'NOT_READY', 'reasons': reasons, 'support': table,
            'trainPriors': {h: v['sceneMacroPrior'] for h, v in support([s for s,m in rows if m['split']=='train']).items()}}


def training_plan(source_root, manifests):
    arms = lambda stem: [{'id': stem+'-'+mode, 'kind': 'n2', 'hidden': 16, 'projection': 64, 'layers': 1,
        'gainMode': mode, 'tauInitMs': 30000, 'readoutMode': 'train-prior-v1'} for mode in ('fixed', 'learned')]
    return {'schema': SCHEMA, 'status': 'PREPARED_NOT_EXECUTED', 'manifests': manifests,
        'sourceSha256': {name: digest(Path(source_root)/name) for name in SOURCE_PATHS},
        'armsByManifest': {'full': arms('full'), 'maskBD': arms('maskBD')}, 'seeds': [11,22],
        'optimizer': {'learningRate': .003, 'weightDecay': 0., 'clipNorm': 1.},
        'training': {'batchScenes': 16, 'chunkPoints': 256, 'maxEpochs': 16, 'maxUpdatesPerFit': 128},
        'selectionHeads': ['p1_30','p2_30','p3_next'], 'expectedFits': 8, 'expectedUpdates': 1024,
        'trainableParameters': {'fixed': 18144, 'learned': 18476},
        'serializedParameters': {'fixed': 18151, 'learned': 18483},
        'runtimeAndResourceFreeze': 'REQUIRED_FROM_TARGET_OWNER_BEFORE_EXECUTION',
        'gates': {'primaryViews': ['noise','stale','delay'], 'primaryHeads': ['p1_30','p2_30'],
            'learnedVsFixedPrimaryMaximumRatioPerSeed': .99,
            'perPrimaryHeadCleanAndP3MaximumRatioPerSeed': 1.02,
            'fullVsMaskBDCleanPrimaryMaximumRatioPerSeed': .99,
            'irrelevantVsMaskBDCommonMaximumRatioPerSeed': 1.02,
            'allSevenNllBrierAndCadenceSensitivity': 'REPORT_EVERY_SEED_NO_POSTHOC_SELECTION'},
        'qualityAcceptance': 'NOT_RUN', 'testOpened': False}


def prepare(scenarios_path, provenance_path, collection, output, source_root, node='node'):
    out = fresh_output(output, 'Synthetic observation interventions over new native receipts. No Host replay or optimizer.')
    scenario_sha = digest(scenarios_path)
    provenance = read_json(provenance_path)
    need(provenance['schema'] == SCHEMA and provenance['generatorSha256'] == digest(__file__)
         and provenance['scenariosSha256'] == scenario_sha and provenance['testOpened'] is False, 'GENERATOR_BINDING')
    scenarios = read_json(scenarios_path); validate_scenarios(scenarios)
    bases, input_pins = load_collection(collection, scenarios, scenario_sha)
    pools, prepared, requests = train_marginals(bases), [], []
    for base in bases:
        views, audits = {}, {}
        for view in VIEWS: views[view], audits[view] = transform(base, view, pools)
        grid = common_grid(base, views)
        requests.append({'input': base['input'], 'times': grid})
        prepared.append((base, views, audits, grid))
    labels = label_grids(source_root, requests, node)
    rows, entries = [], {'full': [], 'maskBD': []}
    versions = {'native19': 'core-native19/1', 'E64': 'not-connected/1'}
    for base, _, _, _ in prepared:
        for event in base['scene']['events']:
            for name, group in event['groups'].items():
                need(name in ('native19','B12','D6'), 'GROUP_VERSION')
                prior = versions.setdefault(name, group['sourceVersion'])
                need(prior == group['sourceVersion'], 'SOURCE_VERSION_CHANGED')
    need(set(versions) == {'native19','B12','D6','E64'}, 'SOURCE_VERSION_MISSING')
    grid_counts = {}
    for (base, views, audits, grid), detailed in zip(prepared, labels, strict=True):
        sid = base['scenario']['sceneId']; grid_counts[sid] = len(grid)
        need([r['asOfMs'] for r in detailed] == grid, 'LABEL_GRID_CHANGED')
        write_json(out/'audit'/sid/'labels-detailed.json', detailed)
        write_json(out/'audit'/sid/'label-input.json', base['input'])
        for view in VIEWS:
            write_json(out/'audit'/sid/(view+'.json'), audits[view])
            for kind in entries:
                scene = numeric_scene(base, view, views[view], detailed, kind == 'maskBD')
                relative = 'scenes/'+scene['sceneId']+'.json'
                sha = write_json(out/kind/relative, scene)
                entries[kind].append({'sceneId': scene['sceneId'], 'familyId': scene['familyId'],
                    'split': base['scenario']['split'], 'path': relative, 'sha256': sha})
                if kind == 'full': rows.append((scene, {'split': base['scenario']['split'], 'view': view}))
    manifest_pins = {}
    for kind in entries:
        manifest = {'schemaVersion': 'affect-live-n2-numeric-v1', 'purpose': 'synthetic-closed-loop',
            'clock': 'core-monotonic-ms', 'contractSha256': digest(Path(source_root)/'research/affect-live-n2/CONTRACT.md'),
            'labelRuleSha256': digest(Path(source_root)/LABEL_PATH), 'sourceVersions': versions,
            'e64Binding': None, 'scenes': entries[kind]}
        manifest_pins[kind] = {'path': kind+'/manifest.json', 'sha256': write_json(out/kind/'manifest.json', manifest)}
    report = qualification(rows)
    report.update(schema=SCHEMA, generatorSha256=digest(__file__), scenariosSha256=scenario_sha,
        provenanceSha256=digest(provenance_path), collectionFiles=input_pins, manifests=manifest_pins,
        labelRuleSha256=digest(Path(source_root)/LABEL_PATH), commonGridCounts=grid_counts,
        maximumPoints=max(grid_counts.values()), baseScenes={'train':16,'dev':8},
        expandedScenes={'train':128,'dev':64}, independentReplicationUnits='12 base families; views are paired, not new families',
        optimizerUpdates=0, modelForwards=0, testOpened=False, qualityAcceptance='NOT_RUN')
    write_json(out/'qualification.json', report)
    plan = training_plan(source_root, manifest_pins)
    plan['status'] = 'PREPARED_NOT_EXECUTED' if report['status'] == 'READY' else 'NOT_READY'
    write_json(out/'training-plan.json', plan)
    return report


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    sub = ap.add_subparsers(dest='operation', required=True)
    gen = sub.add_parser('generate'); gen.add_argument('--edge-source', required=True); gen.add_argument('--output', required=True)
    prep = sub.add_parser('prepare')
    for name in ('scenarios','provenance','collection','output','source-root'):
        prep.add_argument('--'+name, required=True)
    prep.add_argument('--node', default='node')
    args = ap.parse_args()
    if args.operation == 'generate':
        result = generate(args.edge_source, args.output)
        print(encode({'status': 'GENERATED_NOT_COLLECTED', 'sha256': result['scenariosSha256']}))
    else:
        result = prepare(args.scenarios,args.provenance,args.collection,args.output,args.source_root,args.node)
        print(encode({'status': result['status'], 'maximumPoints': result['maximumPoints'], 'reasons': result['reasons']}))
        if result['status'] != 'READY': return 2
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
