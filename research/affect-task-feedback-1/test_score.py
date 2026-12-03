"""Synthetic receipt arithmetic and binding tests; no real held-out data/forward."""
from __future__ import annotations
import copy
import hashlib
import importlib.util
import json
from pathlib import Path
import shutil
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

HERE = Path(__file__).resolve().parent
sp = importlib.util.spec_from_file_location('_task_feedback_scorer', HERE/'score.py')
S = importlib.util.module_from_spec(sp); sys.modules[sp.name] = S; sp.loader.exec_module(S)
R, M = S.R, S.M
V = {'native19': 'core-native19/1', 'B12': 'synthetic-B', 'D6': 'synthetic-D',
     'E64': 'disabled', 'T15': 'core-task-feedback/1'}
GOAL = {'id': 'synthetic-goal', 'revision': 0, 'values': [1, 1, 1, 1]}


def digest(value): return hashlib.sha256(str(value).encode()).hexdigest()
def put(path, value):
    path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, sort_keys=True, allow_nan=False), encoding='utf-8')
    return S.sha256(path)


def training_fixture():
    fits = []; cold = []
    for seed in R.SEEDS:
        for arm in R.ARMS:
            fit = {'arm': arm, 'seed': seed, 'state': 'COMPLETE', 'valueArm': 'MC', 'selection': 'fixed-terminal',
                'factors': R.FACTORS[arm], 'measurementProfile': M.MEASUREMENT_PROFILE,
                'inputUnits': M.INPUT_UNITS, 'taskFeedbackProfile': M.TASK_FEEDBACK_PROFILE,
                'parameterCount': 42, 'checkpointSha256': digest((arm, seed, 'checkpoint')),
                'selectedParameterSha256': digest((arm, seed, 'selected')),
                'initialParameterSha256': digest((seed, 'chrono' in arm)), 'initialSharedExceptZSha256': digest((seed, 'shared')),
                'initialValueParameterSha256': digest((seed, 'value')), 'shuffleOrderSha256': digest((seed, 'order')),
                'counters': {'updates': 128, 'optimizerAttempts': 128, 'optimizerInflight': False,
                             'sceneExposures': 2048, 'emptyBatches': 0},
                'epochs': [{'epoch': i, 'batches': 6 if i <= 21 else 2, 'updates': i*6 if i <= 21 else 128} for i in range(1, 23)],
                'native': {'bundleSha256': digest((arm, seed, 'bundle')),
                           'backbone': {'weightsSha256': digest('backbone')}, 'value': {'weightsSha256': digest('value')}}}
            fits.append(fit); cold.append({'arm': arm, 'seed': seed, 'byteExact': True, 'files': list(S.NATIVE_FILES),
                'bundleSha256': fit['native']['bundleSha256'], 'checkpointSha256': fit['checkpointSha256'],
                'selectedParameterSha256': fit['selectedParameterSha256']})
    config = {'schemaVersion': 'affect-task-feedback-training-v1', 'purpose': 'synthetic-closed-loop',
              'arms': list(R.ARMS), 'seeds': list(R.SEEDS), 'training': R.PLAN, 'factors': R.FACTORS}
    result = {'status': 'COMPLETE', 'plannedFits': 8, 'plannedUpdates': 1024, 'actualUpdatesThisRun': 1024,
              'testOpened': False, 'fits': fits}
    return result, config, {'status': 'PASS', 'optimizerUpdates': 0, 'fits': cold}


def trace_fixture(option='SPEAK'):
    fit = training_fixture()[0]['fits'][0]
    decision = {'id': 'd', 'option': option, 'goal': GOAL, 'pointIndex': 0}
    trace = {'mask': {o: True for o in S.OPTIONS}, 'selection': {'status': 'SELECTED', 'selected': {'option': option}},
        'affect': {'source': 'network', 'fallback': None, 'usePredictedModulation': False,
                   'weightsSha256': fit['native']['backbone']['weightsSha256']},
        'actionValue': {'source': 'learned-option-value', 'goal': GOAL, 'asOfMs': 20,
            'weightsSha256': fit['native']['value']['weightsSha256'], 'values': {o: 0.0 for o in S.OPTIONS}}}
    return {'observation': {'diagnostic': {'semantics': 'COGNITIVE_CYCLE_DIAGNOSTIC_V2', 'status': 'AVAILABLE', 'decision': trace}}}, decision, fit


def gate_fixture():
    return {(a, s): {t: {'meanNetReturn': .2 if a == 'bounded-chrono' else .1,
                         'meanHistoryContrast': .1 if a == 'bounded-chrono' else .05}
                    for t in R.TASKS} for a in R.ARMS for s in R.SEEDS}


def diagnostic_fixture(status='achieved', choice='SILENT', old=False, following=True):
    goal = copy.deepcopy(GOAL); current = copy.deepcopy(goal)
    if old: current.update(revision=1, values=[-1, 1, 1, 1])
    feedback = {'kind': 'task_result', 'status': status, 'goal': goal, 'cause': {'requestId': 'send', 'actionId': 'a', 'option': 'SPEAK'}}
    record = {'feedback': feedback, 'currentGoal': current, 'arrivalMs': 10, 'ageMs': None}
    projection = {'groups': {'T15': {'values': [1, 0, 1, int(not old)]+[0]*11, 'mask': [True]*15}}}
    entry = {'recordRef': 'observed', 'result': {'outcome': 'ADMITTED', 'networkInput': 'ELIGIBLE', 'record': record}, 'projection': projection}
    scene = {'startMs': 0, 'events': [{'recordRef': 'task-observed'}], 'points': [{'asOfMs': 20, 'eventCut': 1}]}
    traces = [{'id': 'next', 'atMs': 20, 'pointIndex': 0, 'goal': current, 'option': choice}] if following else []
    return {'scene': scene, 'raw': {'taskFeedback': [entry]}, 'traces': traces,
            'world': {'choices': [], 'emissions': [{'localIndex': 1, 'atMs': 10, 'kind': 'task-feedback', 'feedback': feedback, 'goal': goal}]}}


def bind_fixture():
    root = Path(tempfile.mkdtemp(prefix='task-score-')); print('RETAINED_SYNTHETIC_ROOT:', root)
    result, config, cold = training_fixture(); sources = R.source_pins()
    config['sourceSha256'] = sources; result['sourceSha256'] = sources; cold['sourceSha256'] = sources
    specs = [x for split in ('train', 'dev') for x in R.W.specs(split)]  # Never enumerate test families.
    manifest = {'schemaVersion': R.SCHEMA, 'behaviorPolicyId': R.BEHAVIOR, 'taskFeedbackProfile': M.TASK_FEEDBACK_PROFILE,
        'measurementProfile': M.MEASUREMENT_PROFILE, 'e64Binding': None, 'sourceVersions': V,
        'protocolSha256': R.COLLECTION_PROTOCOL_SHA256,
        'scenes': [{k: s[k] for k in ('sceneId', 'familyId', 'task', 'split')} |
                   {'path': s['sceneId']+'/action-value.scene.json', 'sha256': digest('unopened')} for s in specs]}
    args = SimpleNamespace(training=str(root/'train/result.json'), config=str(root/'config.json'), cold=str(root/'cold/result.json'),
        manifest=str(root/'data/manifest.json'), qualification=str(root/'qualification.json'))
    result['manifestSha256'] = put(args.manifest, manifest)
    original = {'completed': True, 'mode': 'collect', 'testOpened': False, 'sourceVersions': V, 'producerPins': {'synthetic': digest('producer')}}
    result['dataSha256'] = {'collection-result.json': put(root/'data/collection-result.json', original)}
    result['protocolAmendment'] = R.protocol_binding(manifest['protocolSha256'])
    qualified = {'status': 'READY', 'testOpened': False, 'manifestSha256': result['manifestSha256'],
        'sourceSha256': sources, 'dataSha256': result['dataSha256'], 'protocolAmendment': result['protocolAmendment']}
    result['qualificationSha256'] = put(args.qualification, qualified)
    args.config_sha = result['configSha256'] = put(args.config, config)
    for fit, c in zip(result['fits'], cold['fits'], strict=True):
        name = f"{fit['arm']}-seed{fit['seed']}"; directory = root/'train'/name; native = directory/'native'
        directory.mkdir(parents=True); (directory/'terminal.pt').write_bytes(b'SYNTHETIC HASH ONLY, NEVER LOADED')
        fit['checkpointSha256'] = c['checkpointSha256'] = S.sha256(directory/'terminal.pt')
        bm = {'format': 'affect-live-n2', 'hidden': 16, 'projection': 64, 'layers': 1, 'gainMode': 'learned',
              'measurementProfile': M.MEASUREMENT_PROFILE, 'inputUnits': M.INPUT_UNITS,
              'taskFeedbackProfile': M.TASK_FEEDBACK_PROFILE, 'sourceVersions': V}
        if R.FACTORS[fit['arm']]['transitionProfile'] is not None: bm['transitionProfile'] = R.FACTORS[fit['arm']]['transitionProfile']
        bh = put(native/'backbone/manifest.json', bm)
        (native/'backbone/weights.f32').write_bytes(b'\x00\x00\x00\x00'); bw = S.sha256(native/'backbone/weights.f32')
        vm = {'backbone': {'manifestSha256': bh, 'weightsSha256': bw}, 'target': 'monte-carlo', 'halfLifeMs': 60000, 'targetScale': 1}
        vh = put(native/'value/manifest.json', vm); (native/'value/weights.f32').write_bytes(b'\x00\x00\x00\x00')
        vw = S.sha256(native/'value/weights.f32')
        bundle = {'arm': 'MC', 'seed': fit['seed'], 'updates': 128, 'checkpointSha256': fit['checkpointSha256'],
                  'selectedParameterSha256': fit['selectedParameterSha256'],
                  'backbone': {'manifestSha256': bh, 'weightsSha256': bw, 'bytes': 4},
                  'value': {'manifestSha256': vh, 'weightsSha256': vw, 'bytes': 4}}
        bsha = put(native/'bundle.json', bundle); fit['native'] = {**bundle, 'bundleSha256': bsha}; c['bundleSha256'] = bsha
        put(directory/'fit.json', fit)
        for rel in S.NATIVE_FILES:
            dst = root/'cold'/name/rel; dst.parent.mkdir(parents=True, exist_ok=True); shutil.copyfile(native/rel, dst)
    args.training_sha = cold['trainingSha256'] = put(args.training, result); args.cold_sha = put(args.cold, cold)
    return args, root


class ScoreMechanics(unittest.TestCase):
    def setUp(self):
        # These tests cannot instantiate a network, use gradients, or open the real test catalog.
        self.guards = [patch.object(R.A, 'ActionValueNetwork', side_effect=AssertionError('NO_FORWARD_MODEL')),
                       patch.object(R.torch.Tensor, 'backward', side_effect=AssertionError('NO_BACKWARD'))]
        self.original_specs = R.W.specs
        def catalog(split, **kwargs):
            self.assertNotEqual(split, 'test', 'held-out catalog opened by a scorer fixture')
            return self.original_specs(split, **kwargs)
        self.guards.append(patch.object(R.W, 'specs', side_effect=catalog))
        for guard in self.guards: guard.start(); self.addCleanup(guard.stop)

    def test_training_exact_factors_terminal_budget_and_cold_parameter_chain(self):
        a, b, c = training_fixture(); self.assertEqual(len(S.validate_training(a, b, c)), 8)
        for mutation in ('missing', 'duplicate', 'updates', 'partial', 'cold-parameter', 'profile', 'shuffle', 'factor', 'initial'):
            aa, bb, cc = copy.deepcopy(a), copy.deepcopy(b), copy.deepcopy(c)
            if mutation == 'missing': aa['fits'].pop()
            elif mutation == 'duplicate': cc['fits'][-1] = copy.deepcopy(cc['fits'][0])
            elif mutation == 'updates': aa['fits'][0]['counters']['updates'] = 127
            elif mutation == 'partial': aa['fits'][0]['epochs'][-1]['batches'] = 1
            elif mutation == 'cold-parameter': cc['fits'][0]['selectedParameterSha256'] = digest('wrong')
            elif mutation == 'profile': aa['fits'][0]['taskFeedbackProfile'] = 'old-study'
            elif mutation == 'shuffle': aa['fits'][1]['shuffleOrderSha256'] = digest('different')
            elif mutation == 'factor': aa['fits'][0]['factors'] = copy.deepcopy(R.FACTORS['bounded'])
            else: aa['fits'][1]['initialSharedExceptZSha256'] = digest('different')
            with self.subTest(mutation=mutation), self.assertRaises(ValueError): S.validate_training(aa, bb, cc)

    def test_file_bind_uses_actual_checkpoint_hash_and_both_cold_native_sets_without_loading(self):
        args, root = bind_fixture(); manifest, records, _, proof = S.bind(args)
        self.assertEqual(len(records), 8); self.assertEqual(manifest['schemaVersion'], R.SCHEMA)
        self.assertEqual(proof['trainingSha256'], args.training_sha)
        path = root/'cold/neither-seed1103/backbone/weights.f32'; path.write_bytes(b'bad!')
        with self.assertRaisesRegex(ValueError, 'COLD_BYTE_MISMATCH'): S.bind(args)

    def test_protocol_binding_accepts_lf_to_crlf_without_changing_original_receipts(self):
        args, root = bind_fixture(); protocol_dir = root/'current-protocol'; protocol_dir.mkdir()
        current = protocol_dir/'PROTOCOL.md'
        lf = (R.HERE/'PROTOCOL.md').read_bytes().replace(b'\r\n', b'\n')
        current.write_bytes(lf)
        with patch.object(R, 'HERE', protocol_dir):
            historical = R.protocol_binding(R.COLLECTION_PROTOCOL_SHA256)
        original = S.read(args.training); config = S.read(args.config); cold = S.read(args.cold)
        qualification = S.read(args.qualification)
        key = 'research/affect-task-feedback-1/PROTOCOL.md'
        for document in (original, config, cold, qualification):
            document['sourceSha256'][key] = S.sha256(current)
        original['protocolAmendment'] = qualification['protocolAmendment'] = historical
        def save():
            args.config_sha = original['configSha256'] = put(args.config, config)
            original['qualificationSha256'] = put(args.qualification, qualification)
            args.training_sha = cold['trainingSha256'] = put(args.training, original)
            args.cold_sha = put(args.cold, cold)
        save(); current.write_bytes(lf.replace(b'\n', b'\r\n'))
        with patch.object(R, 'HERE', protocol_dir):
            _, records, _, proof = S.bind(args)
            self.assertEqual(len(records), 8)
            self.assertEqual(proof['protocolAmendment'], historical)
            self.assertNotEqual(historical['currentRepresentation'], R.protocol_binding(R.COLLECTION_PROTOCOL_SHA256)['currentRepresentation'])
            qualification['protocolAmendment'] = copy.deepcopy(historical)
            qualification['protocolAmendment']['worldAndDataChanged'] = True
            save()
            with self.assertRaisesRegex(ValueError, 'QUALIFICATION_BINDING'): S.bind(args)
            original['protocolAmendment'] = copy.deepcopy(qualification['protocolAmendment'])
            save()
            with self.assertRaisesRegex(ValueError, 'PROTOCOL_AMENDMENT'): S.bind(args)

    def test_actual_nested_trace_accepts_and_top_level_decoys_never_substitute(self):
        result, decision, fit = trace_fixture(); self.assertEqual(S.actual_trace(result, decision, 20, fit)['option'], 'SPEAK')
        bad = copy.deepcopy(result); bad['diagnostic'] = bad['observation'].pop('diagnostic')
        with self.assertRaisesRegex(ValueError, 'ACTUAL_TRACE'): S.actual_trace(bad, decision, 20, fit)
        bad = copy.deepcopy(result); bad['diagnostic'] = copy.deepcopy(bad['observation']['diagnostic'])
        bad['observation']['diagnostic']['status'] = 'UNAVAILABLE'
        with self.assertRaisesRegex(ValueError, 'ACTUAL_TRACE'): S.actual_trace(bad, decision, 20, fit)
        bad = copy.deepcopy(result); bad['observation']['diagnostic']['decision']['actionValue']['weightsSha256'] = digest('wrong')
        with self.assertRaisesRegex(ValueError, 'VALUE_CONSUMPTION'): S.actual_trace(bad, decision, 20, fit)

    def test_actual_trace_rejects_fallback_wrong_goal_time_mask_or_nonfinite_q(self):
        for change in ('fallback', 'goal', 'time', 'mask', 'nonfinite'):
            result, decision, fit = trace_fixture(); trace = result['observation']['diagnostic']['decision']
            if change == 'fallback': trace['affect']['fallback'] = 'bad'
            elif change == 'goal': trace['actionValue']['goal'] = {**GOAL, 'revision': 1}
            elif change == 'time': trace['actionValue']['asOfMs'] = 19
            elif change == 'mask': trace['mask']['SPEAK'] = False
            else: trace['actionValue']['values']['ASK'] = float('nan')
            with self.subTest(change=change), self.assertRaises(ValueError): S.actual_trace(result, decision, 20, fit)

    def test_four_separate_return_inequalities_do_not_pool_away_one_regression(self):
        m = gate_fixture(); self.assertEqual(S.frozen_gates(m)['qualityGate'], 'PASS')
        m[('bounded-chrono', 1103)]['revision-result']['meanNetReturn'] = .09
        m[('bounded-chrono', 1103)]['retention-result']['meanNetReturn'] = 100
        got = S.frozen_gates(m); self.assertEqual(got['qualityGate'], 'FAIL')
        self.assertEqual(sum(r['pass'] for r in got['returnInequalities']), 3)

    def test_history_gate_is_retention_only_strict_positive_and_baseline_nonlower(self):
        m = gate_fixture()
        for seed in R.SEEDS: m[('bounded-chrono', seed)]['revision-result']['meanHistoryContrast'] = -100
        self.assertEqual(S.frozen_gates(m)['qualityGate'], 'PASS')
        m[('bounded-chrono', 1103)]['retention-result']['meanHistoryContrast'] = .05
        self.assertEqual(S.frozen_gates(m)['qualityGate'], 'PASS')
        m[('bounded-chrono', 1103)]['retention-result']['meanHistoryContrast'] = .049
        self.assertEqual(S.frozen_gates(m)['qualityGate'], 'FAIL')
        m = gate_fixture(); m[('bounded-chrono', 1103)]['retention-result']['meanHistoryContrast'] = 0
        m[('neither', 1103)]['retention-result']['meanHistoryContrast'] = -1
        self.assertEqual(S.frozen_gates(m)['qualityGate'], 'FAIL')

    def test_single_factors_cannot_be_selected_as_winners(self):
        m = gate_fixture(); m[('bounded-chrono', 2207)]['retention-result']['meanNetReturn'] = .1
        for arm in ('bounded', 'chrono'):
            for seed in R.SEEDS:
                for task in R.TASKS: m[(arm, seed)][task] = {'meanNetReturn': 1000, 'meanHistoryContrast': 1000}
        self.assertEqual(S.frozen_gates(m)['qualityGate'], 'FAIL')

    def test_history_pair_direction_uses_matching_goal_not_raw_sign(self):
        rows = []
        for family in range(6):
            for goal in (-1, 1):
                for history in (-1, 1):
                    rows.append({'spec': {'task': 'retention-result', 'familyId': 'synthetic-'+str(family),
                        'initialDesiredOutcome': goal, 'historyClearanceSign': history},
                        'traces': [{'q': {'SPEAK': .5 if goal == history else -.25, 'ASK': .1}}],
                        'scene': {'events': [], 'points': [{'eventCut': 0}], 'decisions': [{'pointIndex': 0}]}})
        got = S.history_rows(rows, 'retention-result'); self.assertEqual(len(got), 12)
        self.assertTrue(all(abs(r['contrast']-.75) < 1e-15 and r['currentInputsExact'] for r in got))
        with self.assertRaises(ValueError): S.history_rows(rows[:-1], 'retention-result')

    def test_no_eligible_feedback_is_not_supported_not_zero_error(self):
        got = S.diagnostic_summary([S.feedback_diagnostics(diagnostic_fixture(following=False))])
        self.assertEqual(got['achieved']['status'], 'NOT_SUPPORTED'); self.assertIsNone(got['achieved']['errorRate'])
        self.assertEqual(got['achieved']['excluded'], {'NO_FOLLOWING_DECISION': 1})

    def test_current_success_failure_and_late_old_result_have_separate_denominators(self):
        values = [diagnostic_fixture(), diagnostic_fixture('not-achieved', 'SPEAK'), diagnostic_fixture(old=True)]
        got = S.diagnostic_summary([S.feedback_diagnostics(r) for r in values])
        self.assertEqual(got['achieved']['errorRate'], 0); self.assertEqual(got['not-achieved']['errorRate'], 1)
        self.assertEqual(got['oldRevision']['eligible'], 1); self.assertEqual(got['oldRevision']['errorDenominator'], 0)
        self.assertIsNone(got['oldRevision']['errorRate']); self.assertEqual(got['currentBitBinding']['oldRevisionDenominator'], 1)
        values[2]['raw']['taskFeedback'][0]['projection']['groups']['T15']['values'][3] = 1
        wrong = S.diagnostic_summary([S.feedback_diagnostics(values[2])])
        self.assertEqual(wrong['currentBitBinding']['oldRevisionViolations'], 1)

    def test_unknown_and_intervening_clearance_are_excluded_explicitly(self):
        unknown = S.feedback_diagnostics(diagnostic_fixture('unknown'))
        failure = diagnostic_fixture('not-achieved', 'ASK')
        failure['world']['emissions'].append({'localIndex': 2, 'atMs': 15, 'kind': 'clearance-observed', 'goal': GOAL})
        got = S.diagnostic_summary([unknown, S.feedback_diagnostics(failure)])
        self.assertEqual(got['unknown']['excluded'], {'UNKNOWN_STATUS': 1})
        self.assertEqual(got['not-achieved']['excluded'], {'INTERVENING_CLEARANCE': 1})

    def test_partial_or_wrong_study_collection_refuses_before_catalog_access(self):
        root = Path(tempfile.mkdtemp(prefix='task-score-partial-'))
        put(root/'collection-result.json', {'completed': False})
        with patch.object(S, 'expected_catalog', side_effect=AssertionError('NO_TEST_CATALOG')):
            with self.assertRaisesRegex(ValueError, 'COLLECTION_COMPLETE'): S.collection(root, {}, {}, {})


if __name__ == '__main__': unittest.main()
