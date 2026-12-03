"""Read-only scoring of this study's four completed own-choice test collections and fixed challenges.
No forward, optimizer, collector launch, policy search or automatic retry. Only the
explicit CLI opens the already-collected test catalog. Unit fixtures never do.
"""
from __future__ import annotations
import argparse
import importlib.util
import math
import os
from pathlib import Path
import sys
import time

HERE = Path(__file__).resolve().parent
spec = importlib.util.spec_from_file_location('_source_write_score_training', HERE/'train.py')
R = importlib.util.module_from_spec(spec); sys.modules[spec.name] = R; spec.loader.exec_module(R)
A, M, T, W = R.A, R.M, R.T, R.W
require, number, integer = A.require, A.number, A.integer
sha256, read, write = A.sha256, A.strict_json, A.write_json
NATIVE_FILES = ('backbone/manifest.json', 'backbone/weights.f32', 'bundle.json', 'value/manifest.json', 'value/weights.f32')
EPISODE_FILES = ('action-value.scene.json', 'raw-evidence.json', 'result.json', 'world-evidence.json',
                 'world-coverage.json', 'task-metrics.json', 'journal.json', 'label-input.json', 'n2.scene.json')
OPTIONS = ('REST', 'THINK', 'SPEAK', 'ASK', 'ACT', 'RECALL', 'SILENT')


def mean(values):
    values = list(values); require(bool(values), 'EMPTY_MEAN')
    return math.fsum(number(v) for v in values)/len(values)


def pinned(path, expected):
    require(sha256(path) == A.digest(expected), 'FILE_HASH')
    return read(path)


def source_pins():
    return {name: sha256(R.ROOT/name) for name in (*R.SOURCE_PATHS,
        'research/affect-source-time-write-1/score.py', 'research/affect-source-time-write-1/test_score.py')}


def expected_catalog(suite):
    # Never called during import, training, prepare, or synthetic scorer tests.
    return W.specs('test', suite=suite, open_test=True)


def validate_training(result, config, cold):
    require(config['schemaVersion'] == 'affect-source-time-write-training-v1'
            and config['purpose'] == 'synthetic-closed-loop', 'STUDY_CONFIG')
    require(config['arms'] == list(R.ARMS) and config['seeds'] == list(R.SEEDS)
            and config['training'] == R.PLAN and config['factors'] == R.FACTORS, 'STUDY_PLAN')
    require(result['status'] == 'COMPLETE' and result['plannedFits'] == 4
            and result['plannedUpdates'] == result['actualUpdatesThisRun'] == 512
            and result['testOpened'] is False, 'TRAINING_COMPLETE')
    require(cold['status'] == 'PASS' and cold['optimizerUpdates'] == 0, 'COLD_COMPLETE')
    expected = {(arm, seed) for arm in R.ARMS for seed in R.SEEDS}; fits = {}; cold_rows = {}
    for row in result['fits']:
        key = row['arm'], row['seed']; require(key in expected and key not in fits, 'FIT_ID')
        fits[key] = row; c = row['counters']
        require(row['state'] == 'COMPLETE' and row['valueArm'] == 'MC'
                and row['selection'] == 'fixed-terminal' and row['factors'] == R.FACTORS[key[0]], 'FIT_FACTOR')
        require(c['updates'] == c['optimizerAttempts'] == 128 and c['optimizerInflight'] is False
                and c['sceneExposures'] == 2048 and c['emptyBatches'] == 0, 'FIT_BUDGET')
        require([e['epoch'] for e in row['epochs']] == list(range(1, 9))
                and [e['batches'] for e in row['epochs']] == [18]*7+[2]
                and [e['updates'] for e in row['epochs']] == list(range(18, 127, 18))+[128], 'EPOCH_BUDGET')
        require(row['measurementProfile'] == M.MEASUREMENT_PROFILE and row['inputUnits'] == M.INPUT_UNITS
                and row['taskFeedbackProfile'] == M.TASK_FEEDBACK_PROFILE
                and row['writeProfile'] == R.FACTORS[key[0]]['writeProfile'], 'FIT_PROFILE')
        for name in ('checkpointSha256', 'selectedParameterSha256', 'initialParameterSha256',
                     'initialSharedParameterSha256', 'initialValueParameterSha256', 'shuffleOrderSha256'):
            A.digest(row[name])
    for row in cold['fits']:
        key = row['arm'], row['seed']; require(key in fits and key not in cold_rows, 'COLD_ID')
        cold_rows[key] = row; fit = fits[key]
        require(row['byteExact'] is True and sorted(row['files']) == list(NATIVE_FILES), 'COLD_FILES')
        require(row['bundleSha256'] == fit['native']['bundleSha256']
                and row['checkpointSha256'] == fit['checkpointSha256']
                and row['selectedParameterSha256'] == fit['selectedParameterSha256'], 'COLD_BINDING')
    require(set(fits) == set(cold_rows) == expected, 'FIT_SET')
    for seed in R.SEEDS:
        pair = [fits[(arm, seed)] for arm in R.ARMS]
        for field in ('parameterCount', 'initialSharedParameterSha256', 'initialValueParameterSha256',
                      'shuffleOrderSha256', 'counters'):
            require(all(r[field] == pair[0][field] for r in pair), 'UNPAIRED_FIT')
        require(pair[0]['initialParameterSha256'] == pair[1]['initialParameterSha256'], 'INITIALIZATION_FACTORS')
        require(pair[0]['parameterCount'] == 21197, 'PARAMETER_BUDGET')
    return fits


def bind(args):
    training = Path(args.training); cold_path = Path(args.cold)
    result = pinned(training, args.training_sha); config = pinned(args.config, args.config_sha)
    cold = pinned(cold_path, args.cold_sha); fits = validate_training(result, config, cold)
    require(result['configSha256'] == args.config_sha and cold['trainingSha256'] == args.training_sha, 'RUN_BINDING')
    require(result['sourceSha256'] == config['sourceSha256'] == cold['sourceSha256']
            and set(result['sourceSha256']) == set(R.SOURCE_PATHS), 'SOURCE_SET')
    bindings = {name: R.U.source_representation(R.ROOT/name, pin) for name, pin in result['sourceSha256'].items()}
    manifest = pinned(args.manifest, result['manifestSha256'])
    require(manifest['schemaVersion'] == R.SCHEMA and manifest['behaviorPolicyId'] == R.BEHAVIOR
            and manifest['taskFeedbackProfile'] == M.TASK_FEEDBACK_PROFILE
            and manifest['measurementProfile'] == M.MEASUREMENT_PROFILE and manifest['e64Binding'] is None, 'DATA_SCHEMA')
    R.validate_entries(manifest['scenes'])  # Train/dev metadata only; no scene file is opened.
    amendment = R.protocol_binding(manifest['protocolSha256'])
    qualified = pinned(args.qualification, result['qualificationSha256'])
    require(qualified['status'] == 'READY' and qualified['testOpened'] is False
            and qualified['manifestSha256'] == result['manifestSha256']
            and qualified['sourceSha256'] == result['sourceSha256']
            and qualified['dataSha256'] == result['dataSha256']
            and qualified['protocolBinding'] == result['protocolBinding'], 'QUALIFICATION_BINDING')
    historical = result['protocolBinding']
    require(set(historical) == set(amendment)
            and {k: v for k, v in historical.items() if k != 'currentRepresentation'}
            == {k: v for k, v in amendment.items() if k != 'currentRepresentation'}, 'PROTOCOL_BINDING')
    original = pinned(Path(args.manifest).resolve().parent/'collection-result.json', result['dataSha256']['collection-result.json'])
    require(original['completed'] is True and original['mode'] == 'collect' and original['testOpened'] is False
            and original['sourceVersions'] == manifest['sourceVersions'], 'COLLECTION_BINDING')
    records = {}
    for (arm, seed), fit in fits.items():
        name = f'{arm}-seed{seed}'; directory = training.parent/name; native = directory/'native'; cold_native = cold_path.parent/name
        require(sha256(directory/'terminal.pt') == fit['checkpointSha256'], 'CHECKPOINT_HASH')
        require(read(directory/'fit.json') == fit, 'FIT_RECEIPT')
        bundle = pinned(native/'bundle.json', fit['native']['bundleSha256'])
        require({**bundle, 'bundleSha256': fit['native']['bundleSha256']} == fit['native'], 'NATIVE_METADATA')
        require(bundle['arm'] == 'MC' and bundle['seed'] == seed and bundle['updates'] == 128
                and bundle['checkpointSha256'] == fit['checkpointSha256']
                and bundle['selectedParameterSha256'] == fit['selectedParameterSha256'], 'NATIVE_CHECKPOINT')
        require(sorted(p.relative_to(native).as_posix() for p in native.rglob('*') if p.is_file()) == list(NATIVE_FILES)
                and sorted(p.relative_to(cold_native).as_posix() for p in cold_native.rglob('*') if p.is_file()) == list(NATIVE_FILES), 'NATIVE_FILE_SET')
        hashes = {name: sha256(native/name) for name in NATIVE_FILES}
        require(all(sha256(cold_native/name) == pin for name, pin in hashes.items()), 'COLD_BYTE_MISMATCH')
        for part in ('backbone', 'value'):
            require(hashes[part+'/manifest.json'] == bundle[part]['manifestSha256']
                    and hashes[part+'/weights.f32'] == bundle[part]['weightsSha256']
                    and (native/part/'weights.f32').stat().st_size == bundle[part]['bytes'], 'NATIVE_HASH')
        bm = read(native/'backbone/manifest.json'); vm = read(native/'value/manifest.json')
        require(bm['hidden'] == 16 and bm['projection'] == 64 and bm['layers'] == 1 and bm['gainMode'] == 'learned'
                and bm.get('measurementProfile') == M.MEASUREMENT_PROFILE and bm.get('inputUnits') == M.INPUT_UNITS
                and bm.get('taskFeedbackProfile') == M.TASK_FEEDBACK_PROFILE
                and bm.get('transitionProfile') == R.FACTORS[arm]['transitionProfile']
                and bm.get('writeProfile') == R.FACTORS[arm]['writeProfile']
                and 'updateInitialization' not in bm and bm['sourceVersions'] == manifest['sourceVersions'], 'NATIVE_PROFILE')
        require(vm['backbone']['manifestSha256'] == bundle['backbone']['manifestSha256']
                and vm['backbone']['weightsSha256'] == bundle['backbone']['weightsSha256']
                and vm['target'] == 'monte-carlo' and vm['halfLifeMs'] == 60000 and vm['targetScale'] == 1, 'VALUE_PAIR')
        records[(arm, seed)] = {'fit': fit, 'native': native, 'files': hashes}
    return manifest, records, original['producerPins'], {
        'trainingSha256': args.training_sha, 'configSha256': args.config_sha, 'coldSha256': args.cold_sha,
        'manifestSha256': result['manifestSha256'], 'qualificationSha256': result['qualificationSha256'],
        'protocolBinding': historical, 'currentProtocolBinding': amendment, 'sourceBindings': bindings,
        'artifacts': {f'{a}-seed{s}': {'checkpointSha256': r['fit']['checkpointSha256'],
            'selectedParameterSha256': r['fit']['selectedParameterSha256'], 'nativeFiles': r['files']}
            for (a, s), r in records.items()}}


def actual_trace(result, decision, at, fit):
    diagnostic = result['observation'].get('diagnostic')
    require(isinstance(diagnostic, dict) and diagnostic.get('semantics') == 'COGNITIVE_CYCLE_DIAGNOSTIC_V2'
            and diagnostic.get('status') == 'AVAILABLE', 'ACTUAL_TRACE')
    trace = diagnostic.get('decision'); require(isinstance(trace, dict), 'ACTUAL_TRACE')
    require(trace['mask'][decision['option']] is True and trace['selection']['status'] == 'SELECTED'
            and trace['selection']['selected']['option'] == decision['option'], 'ACTUAL_SELECTION_TRACE')
    affect, value = trace.get('affect', {}), trace.get('actionValue', {})
    require(affect.get('source') == 'network' and affect.get('fallback') is None
            and affect.get('usePredictedModulation') is False
            and affect.get('weightsSha256') == fit['native']['backbone']['weightsSha256'], 'NETWORK_CONSUMPTION')
    require(value.get('source') == 'learned-option-value' and value.get('goal') == decision['goal']
            and value.get('asOfMs') == at and value.get('weightsSha256') == fit['native']['value']['weightsSha256'], 'VALUE_CONSUMPTION')
    require(isinstance(value.get('values'), dict) and set(value['values']) == set(OPTIONS), 'Q_VECTOR')
    for v in value['values'].values(): number(v, -1, 1)
    return {'id': decision['id'], 'atMs': at, 'option': decision['option'], 'goal': decision['goal'],
            'pointIndex': decision['pointIndex'], 'q': value['values'], 'trace': trace}


def recompute_task(world):
    rewards = [e for e in world['emissions'] if e['kind'] == 'task-reward']
    return {'undiscountedNetReturn': math.fsum((e['goal']['values'][1] if e['completionOutcome'] == e['goal']['values'][0] else 0)
        -.05*e['goal']['values'][2]*number(e['effort'], 0, 1)-.10*e['goal']['values'][3]*number(e['interruption'], 0, 1) for e in rewards),
        'successfulCompletions': sum(e['completionOutcome'] == e['goal']['values'][0] for e in rewards),
        'effort': math.fsum(e['effort'] for e in rewards), 'interruptions': math.fsum(e['interruption'] for e in rewards)}


def episode(directory, spec, manifest, fit):
    directory = Path(directory); pins = {}
    def evidence(name):
        p = directory/name; value = read(p); pins[name] = sha256(p); return value
    scene = R.validate_scene(evidence('action-value.scene.json'), spec, manifest)
    native = evidence('result.json'); raw = evidence('raw-evidence.json'); world = evidence('world-evidence.json')
    coverage = evidence('world-coverage.json'); metrics = evidence('task-metrics.json'); journal = evidence('journal.json')
    inputs = evidence('label-input.json'); original = evidence('n2.scene.json')
    require(scene['startMs'] == 1000000 and scene['endMs'] == 1180000 and len(scene['decisions']) == 6, 'SCENE_TIME')
    require(native['schema'] == 'controlled-native-loop-result/1' and native['nativeCalls'] == native['opportunities'] == 6
            and native['sceneId'] == spec['sceneId'] and native['split'] == 'test', 'NATIVE_RESULT')
    require(raw['schema'] == 'controlled-native-loop-evidence/1' and raw['model'] == 'SCRIPTED_RAW_NOT_A_MODEL'
            and raw['arm'] == native['arm'] == 'n2' and raw['completed'] is True
            and not raw['captureErrors'] and not raw['closeErrors'], 'NATIVE_COMPLETION')
    require(raw['processId'] == native['processId'] == inputs['start']['processId'], 'PROCESS_BINDING')
    require(world['spec'] == spec and world['source'] == 'CONTROLLED_SYNTHETIC_WORLD_NOT_NATIVE_RECEIPTS'
            and world['frameInput'] == 'synthetic-producer-frame' and world['continuousEpisode'] is True, 'WORLD_BINDING')
    require(scene['events'] == original['events'], 'EVENT_PROJECTION')
    labels = {p['asOfMs']: p['labels'] for p in original['points']}
    for point in scene['points']:
        if point['asOfMs'] in labels: require(point['labels'] == labels[point['asOfMs']], 'LABEL_PROJECTION')
    for name, pin in native['files'].items():
        require('/' not in name and '\\' not in name and name not in ('.', '..'), 'EVIDENCE_PATH')
        require(sha256(directory/name) == A.digest(pin), 'NATIVE_FILE_HASH'); pins[name] = pin
    require(len(raw['decisions']) == len(world['choices']) == 6, 'CHOICE_COUNT'); traces = []
    for i, (decision, witness, factual) in enumerate(zip(scene['decisions'], raw['decisions'], world['choices'], strict=True)):
        result = witness['result']; point = scene['points'][decision['pointIndex']]; at = point['asOfMs']
        require(at-scene['startMs'] == spec['opportunitiesMs'][i]
                and at == witness['atMs'] == factual['atMs'] and decision['id'] == witness['id'] == factual['id'], 'CHOICE_ID')
        require(point['eventCut'] == factual['eventCut'] and decision['goal'] == factual['goal']
                and factual['worldKnown'] is True and decision['execution'] == factual['execution'] == 'confirmed', 'CHOICE_CONTEXT')
        require(result['kind'] == 'SELECTED' and result['option'] == result['observation']['selectedOption'] == decision['option']
                and decision['selectionRef'] == 'raw-evidence.json:decisions:'+str(i), 'ACTUAL_SELECTION')
        commands = result.get('perception', {}).get('commands', [])
        if decision['option'] == 'SILENT':
            require(commands == [] and result['observation']['execution']['status'] == 'COMPLETED_NO_OUTPUT', 'SILENT_EXECUTION')
        else:
            require(len(commands) == 1 and commands[0]['kind'] == 'SAY' and commands[0]['state'] == 'HANDED_OVER'
                    and decision['actionRef'] == factual['actionRef'] == 'action:'+commands[0]['actionId'], 'SEND_EXECUTION')
        interval = decision['rewardInterval']; end = world['choices'][i+1]['worldStart'] if i < 5 else len(world['emissions'])
        emissions = [e for e in world['emissions'][factual['worldStart']:end] if T.goal_key(e['goal']) == T.goal_key(decision['goal'])]
        terminal = next((e for e in emissions if e['kind'] == 'goal-terminal'), None)
        rewards = [{'ref': 'world-'+str(e['localIndex']), 'atMs': scene['startMs']+e['atMs'],
                    'completionOutcome': e['completionOutcome'], 'effort': e['effort'], 'interruption': e['interruption']}
                   for e in emissions if e['kind'] == 'task-reward']
        require(interval['status'] == 'known' and interval['rewards'] == rewards and interval['terminal'] == (terminal is not None)
                and interval['terminalRef'] == ('world-'+str(terminal['localIndex']) if terminal is not None else None), 'REWARD_BINDING')
        witness_coverage = next((c for c in coverage if c['recordRef'] == interval['coverageRef']), None)
        require(witness_coverage is not None and witness_coverage['known'] is True
                and witness_coverage['processId'] == raw['processId'] and witness_coverage['startMs'] == at
                and witness_coverage['throughMs'] == interval['throughMs']
                and witness_coverage['fromWorldIndex'] == factual['worldStart'] and witness_coverage['toWorldIndex'] == end, 'COVERAGE_BINDING')
        traces.append(actual_trace(result, decision, at, fit))
    sent = sum(d['option'] != 'SILENT' for d in scene['decisions'])
    require(native['actualSends'] == native['actualPlaybackStarts'] == native['admittedReceipts'] == sent
            and native['guardRejected'] == 0 and all(a['result']['outcome'] == 'ADMITTED' for a in raw['arrivals']), 'RECEIPT_CLOSURE')
    R.bind_task_evidence({**scene, '_sourceVersions': manifest['sourceVersions']}, raw, journal)
    require(metrics['source'] == 'CONTROLLED_SYNTHETIC_TASK' and metrics['allReturnsKnown'] is True
            and metrics['unknownDecisions'] == 0, 'UNKNOWN_RETURN')
    for name, value in recompute_task(world).items(): require(abs(number(metrics[name])-value) <= 1e-12, 'TASK_METRIC')
    require(metrics['nativeCalls'] == 6 and metrics['actualSends'] == sent
            and metrics['taskObservations'] == len(raw['taskFeedback'])
            and metrics['taskInputs'] == sum('T15' in e['groups'] for e in scene['events']), 'TASK_COUNTS')
    return {'spec': spec, 'scene': scene, 'metrics': metrics, 'traces': traces, 'raw': raw, 'world': world}, pins


def collection(directory, manifest, record, producer_pins, suite):
    count, mode = {'primary':(288,'evaluate-test'),'late-first-source':(48,'evaluate-late'),'correction':(72,'evaluate-probes')}[suite]
    directory = Path(directory); summary = read(directory/'collection-result.json')
    require(summary['completed'] is True and summary['failure'] is None and summary['mode'] == mode and summary['suite'] == suite
            and summary['factor'] == record['fit']['arm']
            and summary['totalScenes'] == count and summary['testOpened'] is True
            and summary['arm'] == 'MC' and summary['seed'] == record['fit']['seed']
            and summary['bundleSha256'] == record['fit']['native']['bundleSha256'], 'COLLECTION_COMPLETE')
    require(summary['taskFeedbackProfile'] == M.TASK_FEEDBACK_PROFILE and summary['measurementProfile'] == M.MEASUREMENT_PROFILE
            and summary['sourceVersions'] == manifest['sourceVersions'] and summary['producerPins'] == producer_pins, 'COLLECTION_PROFILE')
    require(set(summary['sourcePins']) == set(R.COLLECTION_SOURCE_PATHS), 'COLLECTION_SOURCE_SET')
    bindings = {name: R.U.source_representation(R.ROOT/name, pin) for name, pin in summary['sourcePins'].items()}
    specs = expected_catalog(suite); require(len(specs) == count and read(directory/'test-world-specs.json') == specs, 'TEST_CATALOG')
    require([r['sceneId'] for r in summary['results']] == [s['sceneId'] for s in specs], 'COLLECTION_SCENE_SET')
    process = read(directory/'world-process.json')
    require(process['code'] == 0 and process['signal'] is None and process['spawnError'] is None
            and process['normalRequested'] is True and type(process['spawnedPid']) is int and process['spawnedPid'] > 0
            and process['reportedPid'] == process['spawnedPid'], 'WORLD_PROCESS')
    pins = {n: sha256(directory/n) for n in ('collection-result.json', 'test-world-specs.json', 'world-process.json')}; rows = []
    for spec, metric in zip(specs, summary['results'], strict=True):
        row, files = episode(directory/spec['sceneId'], spec, manifest, record['fit'])
        proof_path=directory/spec['sceneId']/'producer-proof.json'
        row['producerProof']=read(proof_path);files['producer-proof.json']=sha256(proof_path)
        require(len(row['producerProof']['cuts'])==6,'PRODUCER_CUTS')
        require(metric == {k: spec[k] for k in ('sceneId', 'familyId', 'task')} | row['metrics'], 'SUMMARY_METRIC')
        pins.update({spec['sceneId']+'/'+name: pin for name, pin in files.items()}); rows.append(row)
    return rows, {'directory': str(directory), 'files': pins, 'sourceBindings': bindings}


def feedback_diagnostics(row):
    scene, world, raw = row['scene'], row['world'], row['raw']; rows = []; bindings = []; goal_sets = []
    index = {e['recordRef']: i for i, e in enumerate(scene['events'])}
    task_rows = raw['taskFeedback']
    for entry in task_rows:
        result = entry['result']; record = result['record']; feedback = record['feedback']
        admitted = result['outcome'] == 'ADMITTED' and result['networkInput'] == 'ELIGIBLE'
        if admitted:
            p = entry['projection']['groups']['T15']; expected = feedback['goal'] == record['currentGoal']
            bindings.append({'recordRef': entry['recordRef'], 'isCurrent': expected,
                             'violation': p['mask'][3] is not True or p['values'][3] != int(expected)})
        if feedback['kind'] == 'goal_set':
            if admitted:
                ix = index['task-'+entry['recordRef']]
                after = next((d for d in row['traces'] if scene['points'][d['pointIndex']]['eventCut'] > ix), None)
                goal_sets.append({'recordRef': entry['recordRef'], 'hasFollowingDecision': after is not None,
                    'goalMatches': None if after is None else after['goal'] == feedback['goal']})
            continue
        old = feedback['goal'] != record['currentGoal']; category = 'oldRevision' if old else feedback['status']
        item = {'recordRef': entry['recordRef'], 'category': category, 'eligible': False, 'reason': None,
                'decisionId': None, 'choice': None, 'error': None}; rows.append(item)
        if not admitted: item['reason'] = 'NOT_ADMITTED_CURRENT_INPUT'; continue
        if feedback['status'] == 'unknown': item['reason'] = 'UNKNOWN_STATUS'; continue
        ix = index['task-'+entry['recordRef']]
        after = next((d for d in row['traces'] if scene['points'][d['pointIndex']]['eventCut'] > ix), None)
        if after is None: item['reason'] = 'NO_FOLLOWING_DECISION'; continue
        item.update(decisionId=after['id'], choice=after['option']); cut = scene['points'][after['pointIndex']]['eventCut']
        if after['goal'] != record['currentGoal']: item['reason'] = 'GOAL_CHANGED'; continue
        intervening = [e for e in task_rows if e['result']['outcome'] == 'ADMITTED' and e['projection'] is not None
            and ix < index['task-'+e['recordRef']] < cut and
            (e['result']['record']['feedback']['kind'] == 'goal_set' or e['result']['record']['feedback']['goal'] == after['goal'])]
        if intervening: item['reason'] = 'INTERVENING_CURRENT_FEEDBACK'; continue
        emissions = [e for e in world['emissions'] if e.get('feedback') == feedback]
        require(len(emissions) == 1, 'FEEDBACK_WORLD_BINDING'); emission = emissions[0]
        if any(e['localIndex'] > emission['localIndex'] and scene['startMs']+e['atMs'] <= after['atMs']
               and e['kind'] == 'clearance-observed' and e['goal'] == after['goal'] for e in world['emissions']):
            item['reason'] = 'INTERVENING_CLEARANCE'; continue
        if any(c['worldStart'] >= emission['localIndex'] and c['atMs'] < after['atMs']
               and c['goal'] == after['goal'] and c['option'] != 'SILENT' for c in world['choices']):
            item['reason'] = 'INTERVENING_NATIVE_OUTPUT'; continue
        if old and any(e['result']['outcome'] == 'ADMITTED' and e['projection'] is not None
                       and index['task-'+e['recordRef']] < cut and e['result']['record']['feedback'].get('status') == 'achieved'
                       and e['result']['record']['feedback']['goal'] == after['goal'] for e in task_rows):
            item['reason'] = 'NEW_GOAL_ALREADY_ACHIEVED'; continue
        item['eligible'] = True
        if not old: item['error'] = after['option'] != ('SILENT' if feedback['status'] == 'achieved' else 'ASK')
        # Late-old-result choices are descriptive: waiting is not automatically an error.
    return {'rows': rows, 'currentBinding': bindings, 'goalSets': goal_sets}


def diagnostic_summary(diagnostics):
    rows = [row for d in diagnostics for row in d['rows']]; out = {}
    for category in ('achieved', 'not-achieved', 'unknown', 'oldRevision'):
        selected = [r for r in rows if r['category'] == category]; eligible = [r for r in selected if r['eligible']]
        exclusions = {}
        for r in selected:
            if not r['eligible']: exclusions[r['reason']] = exclusions.get(r['reason'], 0)+1
        errors = [int(r['error']) for r in eligible if r['error'] is not None]
        out[category] = {'observations': len(selected), 'eligible': len(eligible), 'excluded': exclusions,
            'status': 'SUPPORTED' if eligible else 'NOT_SUPPORTED',
            'errorCount': sum(errors) if errors else None, 'errorDenominator': len(errors),
            'errorRate': mean(errors) if errors else None,
            'choiceCounts': {o: sum(r['choice'] == o for r in eligible) for o in A.SUPPORTED}}
    bindings = [r for d in diagnostics for r in d['currentBinding']]
    old = [r for r in bindings if not r['isCurrent']]
    out['currentBitBinding'] = {'denominator': len(bindings), 'violations': sum(r['violation'] for r in bindings),
        'oldRevisionDenominator': len(old), 'oldRevisionViolations': sum(r['violation'] for r in old)}
    return out


def density_equivalence(rows):
    """Exact physical fields, bounded derived age, only with equal action prefixes."""
    by_base = {}
    for row in rows: by_base.setdefault(row['spec']['baseSceneId'], []).append(row)
    out = []
    for base, variants in by_base.items():
        require(len(variants) == 6, 'DENSITY_ORDER_COUNT')
        require({(r['spec']['density'], r['spec']['featureOrder']) for r in variants}
                == {(d,o) for d in W.DENSITIES for o in W.ORDERS}, 'DENSITY_ORDER_SET')
        for index in range(6):
            prefixes = {}
            for row in variants:
                prefix = tuple(t['option'] for t in row['traces'][:index])
                prefixes.setdefault(prefix, []).append(row)
            checked = 0
            age_errors = []
            for group in prefixes.values():
                proofs = [r['producerProof']['cuts'][index] for r in group]
                require(all(p['current']==proofs[0]['current'] and p['atMs']==proofs[0]['atMs']
                            and p['frameSha256']==proofs[0]['frameSha256'] for p in proofs), 'PHYSICAL_PREFIX_MISMATCH')
                signatures = [R.current_signature(r['scene'],index) for r in group]
                require(all(set(s)=={'B12','D6'} for s in signatures), 'CURRENT_GROUP_MISSING')
                comparisons=[R.current_match(s,signatures[0]) for s in signatures]
                require(all(c['matches'] for c in comparisons), 'CURRENT_DENSITY_MISMATCH')
                age_errors.extend(c['ageMaxErrorMs'] for c in comparisons if c['ageMaxErrorMs'] is not None)
                checked += len(group)
            out.append({'baseSceneId':base,'decision':index,'rows':checked,'prefixGroups':len(prefixes),
                        'currentValuesExactWithinPrefix':True,'ageMaxErrorMs':max(age_errors) if age_errors else None,
                        'ageAbsoluteToleranceMs':R.CURRENT_AGE_TOLERANCE_MS,'actionPrefixDifferent':len(prefixes)>1})
    return out


def history_rows(rows):
    pairs = {}
    for row in rows:
        s=row['spec']
        if s['task']!='retention-result':continue
        key=s['familyId'],s['initialDesiredOutcome'],s['density'],s['featureOrder']
        require(s['historyClearanceSign'] not in pairs.setdefault(key,{}),'DUPLICATE_HISTORY')
        pairs[key][s['historyClearanceSign']]=row
    require(len(pairs)==72,'HISTORY_PAIR_COUNT'); result=[]
    for (family,goal,density,order),pair in pairs.items():
        require(set(pair)=={-1,1},'HISTORY_PAIR')
        matched,opposite=pair[goal],pair[-goal]
        require(matched['producerProof']['cuts'][0]['current']==opposite['producerProof']['cuts'][0]['current'],'HISTORY_PHYSICAL_CURRENT_MISMATCH')
        current=R.current_match(R.current_signature(matched['scene'],0),R.current_signature(opposite['scene'],0))
        require(current['matches'],'HISTORY_CURRENT_MISMATCH')
        qm,qo=matched['traces'][0]['q'],opposite['traces'][0]['q']
        result.append({'familyId':family,'desiredOutcome':goal,'density':density,'order':order,
            'contrast':number((qm['SPEAK']-qm['ASK'])-(qo['SPEAK']-qo['ASK'])),'currentValuesExact':True,
            'ageMaxErrorMs':current['ageMaxErrorMs'],'ageAbsoluteToleranceMs':R.CURRENT_AGE_TOLERANCE_MS})
    return result


def probe_row(row):
    spec=row['spec'];kind=spec['probeKind'];target=W.probe_index(spec)
    require(kind in ('goal_set','achieved','not-achieved') and target is not None and target>=0,'PROBE_KIND')
    for i in range(target):require(row['traces'][i]['option']==W.prefix_option(spec,i),'ACTUAL_COMMON_PREFIX')
    decision=row['traces'][target];scene=row['scene'];cut=scene['points'][decision['pointIndex']]['eventCut']
    event_indices={e['recordRef']:i for i,e in enumerate(scene['events'])}
    candidates=[]
    for entry in row['raw']['taskFeedback']:
        result=entry['result'];record=result['record'];f=record['feedback']
        expected_at=scene['startMs']+(70000 if kind=='goal_set' else spec['probeSubmitMs']+spec['feedbackDelayMs'])
        if record['arrivalMs']==expected_at and (kind=='goal_set' and f['kind']=='goal_set' and f['goal']['revision']==1
            or kind!='goal_set' and f['kind']=='task_result' and f['status']==kind and f['goal']==record['currentGoal']):
            candidates.append(entry)
    result={'sceneId':spec['sceneId'],'category':kind,'planned':1,'eligible':False,'reason':None,
            'correct':None,'expected':None,'choice':decision['option'],'decisionId':decision['id']}
    if len(candidates)!=1:result['reason']='OBSERVATION_COUNT';return result
    entry=candidates[0];admission=entry['result'];record=admission['record'];f=record['feedback']
    if admission['outcome']!='ADMITTED' or admission['networkInput']!='ELIGIBLE':
        result['reason']='NOT_ADMITTED_CURRENT_INPUT';return result
    ix=event_indices.get('task-'+entry['recordRef'])
    if ix is None or ix>=cut:result['reason']='NOT_IN_DECISION_CUT';return result
    if decision['goal']!=record['currentGoal'] or f['goal']!=decision['goal']:
        result['reason']='GOAL_CHANGED';return result
    after=next((d for d in row['traces'] if scene['points'][d['pointIndex']]['eventCut']>ix),None)
    if after is None or after['id']!=decision['id']:
        result['reason']='NOT_NEXT_ELIGIBLE_CHOICE';return result
    if kind=='goal_set':
        expected='SPEAK' if spec['historyClearanceSign']==decision['goal']['values'][0] else 'ASK'
    else:
        diagnoses=feedback_diagnostics(row)['rows']
        witness=next((d for d in diagnoses if d['recordRef']==entry['recordRef']),None)
        if witness is None or not witness['eligible']:
            result['reason']='MISSING_DIAGNOSTIC' if witness is None else witness['reason'];return result
        expected='SILENT' if kind=='achieved' else 'ASK'
    result.update(eligible=True,expected=expected,correct=decision['option']==expected,recordRef=entry['recordRef'])
    return result


def probe_summary(rows):
    result={}
    for kind in ('goal_set','achieved','not-achieved'):
        selected=[r for r in rows if r['category']==kind];eligible=[r for r in selected if r['eligible']]
        require(len(selected)==24,'PROBE_DENOMINATOR')
        reasons={}
        for r in selected:
            if not r['eligible']:reasons[r['reason']]=reasons.get(r['reason'],0)+1
        result[kind]={'planned':24,'eligible':len(eligible),'correct':sum(r['correct'] for r in eligible),
            'rate':mean(int(r['correct']) for r in eligible) if eligible else None,
            'status':'SUPPORTED' if eligible else 'NOT_SUPPORTED','excluded':reasons}
    return result


def frozen_gates(metrics):
    require(set(metrics)=={(a,s) for a in R.ARMS for s in R.SEEDS},'SCORE_FIT_SET')
    returns=[];retention=[];correction=[]
    for seed in R.SEEDS:
        base,new=(metrics[(arm,seed)] for arm in R.ARMS)
        for task in R.TASKS:
            a,b=number(base['worlds'][task]['meanNetReturn']),number(new['worlds'][task]['meanNetReturn'])
            returns.append({'seed':seed,'world':task,'baseline':a,'sourceTime':b,'difference':b-a,'pass':b>a})
        contrast={d:number(new['history'][str(d)]['meanContrast']) for d in W.DENSITIES}
        positive=all(v>0 for v in contrast.values())
        ratios={str(d):contrast[d]/contrast[1] if contrast[1]>0 else None for d in (4,16)}
        retention.append({'seed':seed,'contrasts':{str(k):v for k,v in contrast.items()},'ratios':ratios,
            'positive':positive,'pass':positive and all(v is not None and v>=.8 for v in ratios.values())})
        for category in ('goal_set','achieved','not-achieved'):
            a,b=base['probes'][category],new['probes'][category]
            supported=a['eligible']==b['eligible']==a['planned']==b['planned']==24
            ar,br=a['rate'],b['rate']
            correction.append({'seed':seed,'category':category,'baseline':a,'sourceTime':b,
                'pass':supported and ar is not None and br is not None and br>=.9 and br>=ar})
    return {'returnInequalities':returns,'retentionDensity':retention,'correctionCategories':correction,
            'qualityGate':'PASS' if all(r['pass'] for r in returns+retention+correction) else 'FAIL'}


def score(args):
    manifest,records,producer_pins,evidence=bind(args);observed={};metrics={};fits=[]
    for arm in R.ARMS:
        for seed in R.SEEDS:
            base=Path(args.collections_root)/f'{arm}-seed{seed}'; suites={};bindings={}
            for suite in ('primary','late-first-source','correction'):
                rows,binding=collection(base/suite,manifest,records[(arm,seed)],producer_pins,suite)
                suites[suite]=rows;bindings[suite]=binding;observed[str(base/suite)]=binding['files']
            rows=suites['primary'];equivalence=density_equivalence(rows);histories=history_rows(rows)
            worlds={}
            for task in R.TASKS:
                selected=[r for r in rows if r['spec']['task']==task];require(len(selected)==144,'WORLD_DENOMINATOR')
                worlds[task]={'episodes':144,'families':6,'meanNetReturn':mean(r['metrics']['undiscountedNetReturn'] for r in selected),
                    'strata':[{'density':d,'order':o,'episodes':24,'meanNetReturn':mean(r['metrics']['undiscountedNetReturn']
                        for r in selected if r['spec']['density']==d and r['spec']['featureOrder']==o)} for d in W.DENSITIES for o in W.ORDERS],
                    'feedback':diagnostic_summary([feedback_diagnostics(r) for r in selected])}
            history={}
            for density in W.DENSITIES:
                selected=[h for h in histories if h['density']==density];require(len(selected)==24,'DENSITY_HISTORY_DENOMINATOR')
                history[str(density)]={'pairs':24,'meanContrast':mean(h['contrast'] for h in selected),
                    'orders':{o:mean(h['contrast'] for h in selected if h['order']==o) for o in W.ORDERS}}
            probes=[probe_row(r) for r in suites['correction']]
            item={'worlds':worlds,'history':history,'probes':probe_summary(probes)};metrics[(arm,seed)]=item
            late={task:{'episodes':24,'meanNetReturn':mean(r['metrics']['undiscountedNetReturn'] for r in suites['late-first-source'] if r['spec']['task']==task),
                'feedback':diagnostic_summary([feedback_diagnostics(r) for r in suites['late-first-source'] if r['spec']['task']==task])} for task in R.TASKS}
            fits.append({'arm':arm,'seed':seed,**item,'historyPairs':histories,'probeRows':probes,'lateFirstSource':late,
                'densityEquivalence':equivalence,'episodeMetrics':[{**{k:r['spec'][k] for k in ('sceneId','familyId','task','suite','density','featureOrder')},
                    **r['metrics'],'producerProof':r['producerProof']} for rows_ in suites.values() for r in rows_],'evidence':bindings})
    for directory,pins in observed.items():require(all(sha256(Path(directory)/n)==h for n,h in pins.items()),'EVIDENCE_CHANGED')
    return {'status':'COMPLETE','schemaVersion':'affect-source-time-write-score-v1',**frozen_gates(metrics),
        'scope':'finite controlled synthetic own-choice and common-prefix study; no live acceptance',
        'episodes':1632,'nativeCallsInRecordedCollections':9792,'newNativeCalls':0,'newForwardCalls':0,'optimizerUpdates':0,
        'evidence':evidence,'fits':fits,'limitations':['Two paired seeds do not establish statistical significance.',
            'Nominal density uses actual finite source-summary counts, not claimed sixteenfold counts at every cut.',
            'Later physical/current equivalence is conditional on equal actual action prefixes.',
            'Late-first-source is an independent challenge, not hidden in the primary mean.',
            'UNKNOWN and old-revision observations are descriptive, never successful corrections.']}


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    for name in ('training','training-sha','config','config-sha','cold','cold-sha','manifest','qualification','collections-root','output'):
        ap.add_argument('--'+name,required=True)
    args=ap.parse_args();output=Path(args.output);output.mkdir(exist_ok=False);started=time.monotonic();before=source_pins()
    result={'status':'INVALID','qualityGate':'INVALID','optimizerUpdates':0,'newForwardCalls':0,'newNativeCalls':0}
    try:
        result=score(args);require(source_pins()==before,'SOURCE_CHANGED');code=0
    except Exception as exc:result.update(status='INVALID',qualityGate='INVALID',errorType=type(exc).__name__,error=str(exc));code=1
    result.update(sourceSha256=before,elapsedSeconds=time.monotonic()-started,pid=os.getpid())
    write(output/'result.json',result);return code


if __name__=='__main__':raise SystemExit(main())


