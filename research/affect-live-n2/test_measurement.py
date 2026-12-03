"""CPU/no-grad measurement oracles, including actual TS and PyTorch prefixes.

Set AFFECT_N2_NODE to the existing Node executable for cross-runtime acceptance.
No optimizer, training data, devices or network. Temporary roots are caller-owned.
"""
import copy
import hashlib
import importlib.util
import json
import math
import os
import random
import struct
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch
import torch

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
spec = importlib.util.spec_from_file_location('_measurement_train_tests', HERE/'train.py')
T = importlib.util.module_from_spec(spec); sys.modules[spec.name] = T; spec.loader.exec_module(T)
M = T.M
VERSIONS = {'native19': 'synthetic/n', 'B12': 'synthetic/b', 'D6': 'synthetic/d', 'E64': 'disabled'}


def config(aligned=True, h=1, d=1, layers=1, gain='fixed', prior=False):
    result = {'hidden': h, 'projection': d, 'layers': layers, 'gainMode': gain,
              'sourceVersions': VERSIONS, 'e64Binding': None}
    if aligned: result['measurementProfile'] = M.MEASUREMENT_PROFILE
    if prior:
        result['readoutBaseline'] = {'estimator': 'scene-macro-known-v1',
            'probabilities': [.2, .3, .4, .1, .15, .25, .2],
            'trainManifestSha256': '1'*64, 'labelRuleSha256': '2'*64}
    return result


def group(name, seq, age=None, epoch='synthetic-epoch'):
    n = M.GROUPS[name]
    return {'sourceVersion': VERSIONS[name],
        'values': [((seq*17+i*3+(5 if name=='B12' else 0)) % 37-18)/23 for i in range(n)],
        'mask': [(seq+i) % 5 != 0 for i in range(n)], 'ageMs': age,
        'measurement': {'sourceEpoch': epoch, 'sampleSeq': seq}}


def event(at, seq, age=None):
    return {'arrivalMs': at, 'externalStimulus': False, 'groups': {'D6': group('D6', seq, age)}}


def analytic(aligned=True):
    model = M.LiveN2(config(aligned)).double()
    with torch.no_grad():
        for p in model.parameters(): p.zero_()
        model._native_tau = True; model.taus[0].fill_(30000)
        model.cells[0].bias_ih[2] = struct.unpack('<f', struct.pack('<f', math.atanh(.8)))[0]
    return model


def numeric_snapshot(state, output):
    return {'hidden': [x[0].tolist() for x in state.hidden],
        'predictions': output['probabilities'][0].tolist(), 'excessRaw': output['excessRaw'][0].tolist(),
        'excess': output['excess'][0].tolist(), 'modulation': output['modulation'][0].tolist()}


def maximum_error(a, b):
    if isinstance(a, dict):
        if set(a) != set(b): raise AssertionError((set(a), set(b)))
        return max((maximum_error(a[k], b[k]) for k in a), default=0.)
    if isinstance(a, list):
        if len(a) != len(b): raise AssertionError((len(a), len(b)))
        return max((maximum_error(x, y) for x, y in zip(a, b)), default=0.)
    if not math.isfinite(a) or not math.isfinite(b): raise AssertionError('NONFINITE_COMPARISON')
    return abs(a-b)


def independent_admission(events):
    # Oracle deliberately uses an ever-seen set, not the implementation's bitmap.
    seen, highest, steps = {'B12': set(), 'D6': set()}, {'B12': -1, 'D6': -1}, []
    for raw in events:
        groups, reports = {}, []
        for name in M.GROUPS:
            if name not in raw['groups']: continue
            g = raw['groups'][name]
            if name not in seen:
                groups[name] = copy.deepcopy(g); continue
            seq = g['measurement']['sampleSeq']
            status = 'out_of_window' if seq < highest[name]-255 else 'duplicate' if seq in seen[name] else 'new'
            if status == 'new':
                seen[name].add(seq); highest[name] = max(highest[name], seq)
                groups[name] = {k: copy.deepcopy(g[k]) for k in ('sourceVersion', 'values', 'mask', 'ageMs')}
            reports.append({'group': name, **g['measurement'], 'arrivalMs': raw['arrivalMs'],
                            'ageMs': g['ageMs'], 'status': status})
        accepted = [{**raw, 'groups': groups}] if groups else []
        steps.append((accepted, reports))
    return steps


def fixture_scene(events, sid='synthetic-scene', family='synthetic-family'):
    times = sorted({0, *(e['arrivalMs'] for e in events), events[-1]['arrivalMs']+1000})
    original = {e['arrivalMs'] for e in events}
    points = [{'asOfMs': at, 'phase': 'original' if at in original else 'inserted_quiet',
        'labels': {name: {'y': (i+h) % 2, 'status': 'known', 'targetRef': f'{sid}-target-{i}-{h}'}
                   for h, name in enumerate(M.HEADS)}} for i, at in enumerate(times)]
    return {'sceneId': sid, 'familyId': family, 'startMs': 0, 'endMs': times[-1],
        'events': [{'recordRef': f'{sid}-record-{i}', **e} for i, e in enumerate(events)], 'points': points}


class MeasurementTests(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1)
        for target, name in ((torch.Tensor, 'backward'), (torch.autograd, 'grad'), (torch.optim, 'Adam')):
            guard = patch.object(target, name, side_effect=AssertionError('CPU_FORWARD_ONLY'))
            guard.start(); self.addCleanup(guard.stop)
        context = torch.no_grad(); context.__enter__(); self.addCleanup(context.__exit__, None, None, None)

    def test_original_counterexample_and_aligned_analytic_solution(self):
        old, new = analytic(False), analytic()
        self.assertEqual(M.native_bytes(old), M.native_bytes(new))
        first = event(0, 0); first['groups']['D6']['mask'] = [False]*6
        legacy = copy.deepcopy(first); del legacy['groups']['D6']['measurement']
        s, _, _ = old.read(old.start(0), 0, [legacy])
        quiet, _, _ = old.read(s, 1000, [])
        repeated, _, _ = old.read(s, 1000, [{**legacy, 'arrivalMs': 1000}])
        self.assertAlmostEqual(quiet.hidden[0].item(), .3868864436458951, places=14)
        self.assertAlmostEqual(repeated.hidden[0].item(), .5934432253930833, places=14)
        n, _, _ = new.read(new.start(0), 0, [first])
        replay = copy.deepcopy(first); replay['arrivalMs'] = 1000; replay['externalStimulus'] = True
        replay['groups']['D6']['ageMs'] = 1900
        got, _, gains = new.read(n, 1000, [replay])
        self.assertEqual(len(gains), 0); self.assertEqual(got.last_event_ms, 0); self.assertEqual(got.last_external_ms, 0)
        self.assertEqual(got.measurement_reports[0]['status'], 'duplicate')
        self.assertEqual(got.measurement_reports[0]['ageMs'], 1900)
        self.assertTrue(torch.equal(got.hidden[0], quiet.hidden[0]))

    def test_window_holes_conflicts_epoch_and_immutable_session(self):
        model = analytic(); state = model.start(0)
        seqs = [0, 255, 0, 256, 0, 1, 512, 256, 257, 511, 257, 2**53-1, 511]
        expected = ['new', 'new', 'duplicate', 'new', 'out_of_window', 'new', 'new', 'out_of_window',
                    'new', 'new', 'duplicate', 'new', 'out_of_window']
        for i, (seq, status) in enumerate(zip(seqs, expected)):
            before = state
            state, _, gains = model.read(state, i, [event(i, seq, None if i % 2 else i)])
            self.assertEqual(state.measurement_reports[0]['status'], status)
            self.assertEqual(len(gains), int(status == 'new'))
            self.assertLessEqual(len(state.measurements['D6'].samples), 256)
            self.assertLessEqual(state.measurements['D6'].seen.bit_length(), 256)
            if status != 'new':
                query, _, _ = model.read(before, i, [])
                self.assertTrue(torch.equal(query.hidden[0], state.hidden[0]))
        initial, _, _ = model.read(model.start(0), 0, [event(0, 5)])
        for change in ('values', 'mask', 'sourceEpoch'):
            bad = event(1, 5)
            if change == 'sourceEpoch': bad['groups']['D6']['measurement'][change] = 'another'
            elif change == 'mask': bad['groups']['D6']['mask'][0] = not bad['groups']['D6']['mask'][0]
            else: bad['groups']['D6']['values'][0] += .1
            with self.assertRaisesRegex(ValueError, 'MEASUREMENT_(CONFLICT|EPOCH)'):
                model.read(initial, 1, [bad])
        self.assertEqual(model.read(initial, 1, [event(1, 5)])[0].measurement_reports[0]['status'], 'duplicate')
        for seq in (-1, 1.5, 2**53, True):
            with self.assertRaisesRegex(ValueError, 'MEASUREMENT_SEQUENCE'): model.read(initial, 1, [event(1, seq)])
        with self.assertRaises(ValueError): model.read(initial, 3, [event(2, 5), event(1, 5)])

    def test_compiler_and_actual_chunks_match_read_and_leave_point_masks_unchanged(self):
        torch.manual_seed(17); model = M.LiveN2(config(h=3, d=4, layers=2, gain='learned')).double()
        events = [event(0, 3, None), event(100, 2, 4000), event(200, 3, 200), event(300, 300), event(400, 3)]
        events[2]['groups']['B12'] = group('B12', 8, 900)
        scene = fixture_scene(events)
        compiled = T.compile_scene(scene, measurement_profile=M.MEASUREMENT_PROFILE)
        legacy = T.compile_scene(scene)
        self.assertEqual([s['y'] for s in compiled['steps']], [s['y'] for s in legacy['steps']])
        self.assertEqual([s['mask'] for s in compiled['steps']], [s['mask'] for s in legacy['steps']])
        self.assertEqual(len(scene['events']), 5)
        self.assertEqual(sum(len(s['events']) for s in compiled['steps']), 4)
        self.assertEqual(sum(len(s['events']) for s in legacy['steps']), 5)
        self.assertEqual([x['status'] for x in compiled['measurementReports']], ['new', 'new', 'new', 'duplicate', 'new', 'out_of_window'])
        batch = T.pack_batch([compiled], 'cpu', torch.float64); counts = T.counters()
        predictions = torch.sigmoid(torch.cat([x for _, x in model.chunks(batch, 2, counts)], dim=1))[0]
        state, index, actual = model.start(0), 0, []
        for point in scene['points']:
            incoming = []
            while index < len(events) and events[index]['arrivalMs'] <= point['asOfMs']:
                incoming.append(events[index]); index += 1
            state, output, _ = model.read(state, point['asOfMs'], incoming)
            actual.append(output['probabilities'][0])
        torch.testing.assert_close(predictions, torch.stack(actual), rtol=0, atol=1e-12)
        self.assertEqual(counts['eventExposures'], 4)
        self.assertEqual(counts['groupExposures']['D6'], 3)
        self.assertEqual(counts['groupExposures']['B12'], 1)
        self.assertEqual(counts['pointExposures'], len(scene['points']))

    def test_manifest_checkpoint_and_native_coldload_retain_only_explicit_profile(self):
        with tempfile.TemporaryDirectory(prefix='n2-measurement-format-') as temporary:
            root = Path(temporary); rows = []
            for split in ('train', 'dev'):
                s = fixture_scene([event(0, 1), event(100, 1)], split, split+'-family')
                path = root/(split+'.json'); path.write_text(json.dumps(s), encoding='utf8')
                rows.append({'sceneId': split, 'familyId': split+'-family', 'split': split,
                             'path': path.name, 'sha256': T.sha256(path)})
            # A missing sealed file must never be resolved/read by this loader.
            rows.append({'sceneId': 'sealed', 'familyId': 'sealed-family', 'split': 'test',
                         'path': 'not-opened.json', 'sha256': 'f'*64})
            manifest = {'schemaVersion': T.SCHEMA, 'purpose': 'synthetic-closed-loop', 'clock': 'core-monotonic-ms',
                'contractSha256': T.sha256(HERE/'CONTRACT.md'), 'labelRuleSha256': '1'*64,
                'sourceVersions': VERSIONS, 'e64Binding': None, 'measurementProfile': M.MEASUREMENT_PROFILE, 'scenes': rows}
            path = root/'manifest.json'; path.write_text(json.dumps(manifest), encoding='utf8')
            _, splits, pins = T.load_numeric(path, T.sha256(path))
            self.assertEqual(set(splits), {'train', 'dev'}); self.assertEqual(len(pins), 2)
            arm = {'id': 'aligned', 'kind': 'n2', 'hidden': 2, 'projection': 3, 'layers': 2,
                   'gainMode': 'learned', 'tauInitMs': 30000., 'measurementProfile': M.MEASUREMENT_PROFILE}
            model = T.make_model(arm, manifest)
            checkpoint = root/'state.pt'; T.save_checkpoint(checkpoint, model, arm, manifest)
            cold = T.load_checkpoint(checkpoint, T.sha256(checkpoint))
            self.assertEqual(cold.config, model.config); self.assertEqual(T.parameter_pin(cold), T.parameter_pin(model))
            info = T.export_checkpoint(root/'native', checkpoint, T.sha256(checkpoint), T.parameter_pin(model))
            native = json.loads((root/'native/manifest.json').read_text()); data = (root/'native/weights.f32').read_bytes()
            self.assertEqual(native['measurementProfile'], M.MEASUREMENT_PROFILE)
            loaded = M.load_native(native, data, info['weightsSha256'])
            self.assertEqual(M.native_bytes(loaded), data)
            self.assertEqual(loaded.config['measurementProfile'], M.MEASUREMENT_PROFILE)
            missing = dict(manifest); del missing['measurementProfile']
            with self.assertRaisesRegex(ValueError, 'MEASUREMENT_PROFILE'): T.make_model(arm, missing)
            path.write_text(json.dumps(missing), encoding='utf8')
            with self.assertRaisesRegex(ValueError, 'FIELDS'): T.load_numeric(path, T.sha256(path))
            for bad in (None, 'dedup'):
                with self.assertRaisesRegex(ValueError, 'MEASUREMENT_PROFILE'):
                    M.load_native({**native, 'measurementProfile': bad}, data, info['weightsSha256'])

    @unittest.skipUnless(os.environ.get('AFFECT_N2_NODE'), 'AFFECT_N2_NODE is required for real cross-runtime prefixes')
    def test_real_ts_torch_normal_random_prefixes_same_f32_bytes_and_independent_admission(self):
        rng = random.Random(173)
        events = [event(0, 3, None), event(10, 2, 900), event(20, 3, 500), event(30, 300), event(40, 3), event(50, 45)]
        histories, high, now = {'B12': [], 'D6': [3, 2, 300, 45]}, {'B12': 0, 'D6': 300}, 50
        for i in range(72):
            now += rng.choice([0, 17, 500, 3200]); groups = {}
            for name in rng.choice([('B12',), ('D6',), ('B12', 'D6')]):
                if histories[name] and i % 3 == 0: seq = rng.choice(histories[name])
                elif i % 7 == 0: seq = max(0, high[name]-1)
                else:
                    high[name] += 260 if i in (27, 53) else rng.choice([1, 2, 3]); seq = high[name]
                if seq not in histories[name]: histories[name].append(seq)
                groups[name] = group(name, seq, None if i % 4 == 0 else rng.choice([0, 700, 9000, 20000]))
            if i % 13 == 0:
                groups['native19'] = {'sourceVersion': VERSIONS['native19'], 'values': [.1]*19,
                                      'mask': [True]*19, 'ageMs': 0}
            events.append({'arrivalMs': now, 'externalStimulus': 'native19' in groups, 'groups': groups})
        oracle = independent_admission(events)
        steps, expected = [], []
        for i, (e, (accepted, reports)) in enumerate(zip(events, oracle)):
            steps.append({'toMs': e['arrivalMs'], 'events': [e]}); expected.append((accepted, reports))
            next_at = events[i+1]['arrivalMs'] if i+1 < len(events) else e['arrivalMs']+1000
            if next_at > e['arrivalMs'] and i % 3 == 0:
                steps.append({'toMs': (next_at+e['arrivalMs'])/2, 'events': []}); expected.append(([], []))
        for at in (now+120000, now+600000):
            steps.append({'toMs': at, 'events': []}); expected.append(([], []))
        node_script = """import fs from 'node:fs';const x=JSON.parse(fs.readFileSync(0,'utf8'));
          const M=await import(x.module);const w=M.loadLiveNetworkN2(x.manifest,Buffer.from(x.bytes,'hex'),x.manifest.weightsSha256);
          let s=M.startLiveNetworkN2(w,0);const rows=x.steps.map(step=>{s=M.readLiveNetworkN2(w,s,step.toMs,step.events).session;
          if(s.mode!=='live')throw Error('UNEXPECTED_FALLBACK');return {hidden:s.hidden,predictions:s.predictions,
          excessRaw:s.excessRaw,excess:s.excess,modulation:['explorationTemperature','proactiveThreshold','restBias','verbosity','riskAversion'].map(k=>s.modulation[k]),
          lastEventMs:s.lastEventMs,lastExternalMs:s.lastExternalMs,reports:s.measurementReports};});
          console.log(JSON.stringify({pid:process.pid,rows}));"""
        receipts = []
        with tempfile.TemporaryDirectory(prefix='n2-measurement-parity-') as temporary:
            for index, (h, d, layers, gain) in enumerate([(1, 2, 1, 'fixed'), (1, 2, 1, 'learned'),
                    (3, 5, 1, 'fixed'), (3, 5, 1, 'learned'), (4, 6, 2, 'fixed'), (4, 6, 2, 'learned')]):
                torch.manual_seed(701+index)
                model = M.LiveN2(config(h=h, d=d, layers=layers, gain=gain, prior=index >= 4))
                for name, parameter in model.named_parameters():
                    if '.gain' in name:
                        parameter.copy_((torch.arange(parameter.numel()).reshape(parameter.shape)+1).sin()*.2)
                directory = Path(temporary)/str(index); M.export_native(directory, model)
                manifest = json.loads((directory/'manifest.json').read_text()); data = (directory/'weights.f32').read_bytes()
                request = {'module': (ROOT/'src/affect-live-network-n2.ts').as_uri(), 'manifest': manifest,
                           'bytes': data.hex(), 'steps': steps}
                child = subprocess.run([os.environ['AFFECT_N2_NODE'], '--experimental-strip-types', '--input-type=module', '-e', node_script],
                    input=json.dumps(request), encoding='utf8', stdout=subprocess.PIPE, stderr=subprocess.PIPE, timeout=30)
                self.assertEqual(child.returncode, 0, child.stderr)
                native = json.loads(child.stdout); self.assertGreater(native['pid'], 0)
                self.assertEqual(len(native['rows']), len(steps))
                errors = {}
                for dtype, tolerance in ((torch.float64, 1e-10), (torch.float32, 2e-5)):
                    loaded = M.load_native(manifest, data, manifest['weightsSha256'], dtype)
                    legacy_manifest = {k: v for k, v in manifest.items() if k != 'measurementProfile'}
                    clean = M.load_native(legacy_manifest, data, manifest['weightsSha256'], dtype)
                    state, clean_state, maximum = loaded.start(0), clean.start(0), 0.
                    for step, want, (accepted, reports) in zip(steps, native['rows'], expected):
                        state, output, _ = loaded.read(state, step['toMs'], step['events'])
                        clean_state, clean_output, _ = clean.read(clean_state, step['toMs'], accepted)
                        actual = numeric_snapshot(state, output)
                        projected = {k: want[k] for k in actual}
                        maximum = max(maximum, maximum_error(actual, projected))
                        self.assertLessEqual(maximum, tolerance, (index, str(dtype), step['toMs']))
                        self.assertLessEqual(maximum_error(actual, numeric_snapshot(clean_state, clean_output)), tolerance)
                        self.assertEqual(list(state.measurement_reports), reports); self.assertEqual(want['reports'], reports)
                        self.assertEqual(state.last_event_ms, want['lastEventMs']); self.assertEqual(state.last_external_ms, want['lastExternalMs'])
                    errors[str(dtype)] = maximum
                receipts.append({'shape': [h, d, layers], 'gainMode': gain, 'weightsSha256': manifest['weightsSha256'],
                                 'nodePid': native['pid'], 'prefixes': len(steps), 'maximumAbsoluteError': errors})
        print(json.dumps({'measurementParity': receipts, 'trainingUpdates': 0}, sort_keys=True))


if __name__ == '__main__':
    unittest.main(verbosity=2)
