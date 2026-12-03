"""Read-only analysis of frozen observation-study outputs; never fits or selects anew."""
from __future__ import annotations
import argparse
import hashlib
import json
import math
from pathlib import Path
from statistics import fmean

HEADS = ('p1_10', 'p1_30', 'p1_120', 'p2_10', 'p2_30', 'p2_120', 'p3_next')
VIEWS = ('clean', 'noise', 'stale', 'delay', 'missing', 'irrelevant', 'cadence_fast', 'cadence_slow')
PRIMARY = ('p1_30', 'p2_30')
COMMON = ('p1_30', 'p2_30', 'p3_next')
ROBUST = ('noise', 'stale', 'delay')

def load(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))

def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()

def analyze(root: Path):
    plan = load(root / 'prepared/training-plan.json')
    assert plan['seeds'] == [11, 22] and plan['expectedFits'] == 8 and plan['expectedUpdates'] == 1024
    results, raw, pins = {}, {}, {}
    for information in ('full', 'maskBD'):
        base = root / ('edge-' + information + '-01')
        data = base / 'payload/data'
        manifest = load(data / 'manifest.json')
        assert sha(data / 'manifest.json') == plan['manifests'][information]['sha256']
        scenes = {}
        for row in manifest['scenes']:
            assert sha(data / row['path']) == row['sha256']
            if row['split'] == 'dev':
                scenes[row['sceneId']] = load(data / row['path'])
        assert len(scenes) == 64
        for gain in ('fixed', 'learned'):
            for seed in plan['seeds']:
                key = f'{information}-{gain}-seed{seed}'
                directory = base / 'retrieved/run-01/training' / key
                fit = load(directory / 'fit.json')
                pred = load(directory / 'dev-predictions.json')
                pins[key] = {name: sha(directory / name) for name in ('fit.json', 'dev-predictions.json')}
                assert fit['state'] == 'COMPLETE' and fit['counters']['updates'] == 128
                assert fit['counters']['sceneExposures'] == 2048 and len(fit['history']) == 16
                assert fit['parameterCount'] == plan['trainableParameters'][gain]
                assert tuple(pred['heads']) == HEADS
                predictions = {x['sceneId']: x['probabilities'] for x in pred['scenes']}
                assert set(predictions) == set(scenes)
                original = {x['sceneId']: x for x in fit['bestDev']['scenes']}
                by_scene = {}
                max_delta = 0.0
                for sid, scene in scenes.items():
                    probabilities = predictions[sid]
                    assert len(probabilities) == len(scene['points'])
                    values = {}
                    for hi, head in enumerate(HEADS):
                        nll, brier, positive, negative, target_refs, statuses = [], [], 0, 0, set(), {}
                        for point, vector in zip(scene['points'], probabilities):
                            assert len(vector) == 7 and all(math.isfinite(p) and 0 <= p <= 1 for p in vector)
                            label = point['labels'][head]
                            statuses[label['status']] = statuses.get(label['status'], 0) + 1
                            if label['status'] != 'known':
                                assert label['y'] is None
                                continue
                            y = label['y']; assert y in (0, 1)
                            p = min(1 - 1e-7, max(1e-7, vector[hi]))
                            nll.append(-math.log(p if y else 1 - p)); brier.append((vector[hi] - y) ** 2)
                            positive += y; negative += 1 - y
                            if label['targetRef'] is not None: target_refs.add(label['targetRef'])
                        values[head] = {'nll': fmean(nll) if nll else None, 'brier': fmean(brier) if brier else None,
                                        'known': len(nll), 'positive': positive, 'negative': negative,
                                        'statuses': statuses, 'uniqueTargetRefs': len(target_refs)}
                        old = original[sid]['heads'][head]
                        assert old['valid'] == len(nll) and old['positive'] == positive and old['negative'] == negative
                        if nll:
                            delta = abs(values[head]['nll'] - old['nll']); max_delta = max(max_delta, delta)
                            assert delta < 2e-5, (key, sid, head, delta)
                            assert abs(values[head]['brier'] - old['brier']) < 2e-7
                    by_scene[sid] = values
                grouped = {}
                for view in VIEWS:
                    members = [v for sid, v in by_scene.items() if sid.endswith('--' + view)]
                    assert len(members) == 8
                    grouped[view] = {}
                    for head in HEADS:
                        rows = [s[head] for s in members]
                        known = [x for x in rows if x['known']]
                        assert known and sum(x['positive'] for x in rows) and sum(x['negative'] for x in rows)
                        grouped[view][head] = {metric: fmean(x[metric] for x in known) for metric in ('nll', 'brier')}
                        grouped[view][head].update({k: sum(x[k] for x in rows) for k in ('known', 'positive', 'negative')})
                        grouped[view][head]['baseScenes'] = len(known)
                spread = {}
                for hi, head in enumerate(HEADS):
                    per_base, maximum = [], 0.0
                    for sid in predictions:
                        if not sid.endswith('--cadence_fast'): continue
                        other = sid.removesuffix('--cadence_fast') + '--cadence_slow'
                        assert [p['asOfMs'] for p in scenes[sid]['points']] == [p['asOfMs'] for p in scenes[other]['points']]
                        deltas = [abs(a[hi] - b[hi]) for a, b in zip(predictions[sid], predictions[other])]
                        per_base.append(fmean(deltas)); maximum = max(maximum, max(deltas))
                    spread[head] = {'meanAbsolute': fmean(per_base), 'maxAbsolute': maximum}
                history = fit['history']
                results[key] = {'information': information, 'gain': gain, 'seed': seed,
                    'parameterCount': fit['parameterCount'], 'counters': fit['counters'],
                    'initialSharedParameterSha256': fit['initialSharedParameterSha256'],
                    'bestUpdate': fit['bestUpdate'], 'terminalEqualsSelected': fit['terminalParameterSha256'] == fit['selectedParameterSha256'],
                    'trainLossFirstLast': [history[0]['trainBatchLossMean'], history[-1]['trainBatchLossMean']],
                    'terminalDevCommonNll': history[-1]['devCommonMacroNll'],
                    'selectedDevCommonNll': fit['bestDev']['commonMacroNll'],
                    'lastThreeDevCommonNll': [h['devCommonMacroNll'] for h in history[-3:]],
                    'maxIndependentNllDifference': max_delta, 'views': grouped, 'cadenceSpread': spread}
                raw[key] = {'scenes': scenes, 'predictions': predictions}
    def score(key, views, heads):
        return fmean(results[key]['views'][view][head]['nll'] for view in views for head in heads)
    gates = []
    for seed in plan['seeds']:
        keys = [f'{i}-{g}-seed{seed}' for i in ('full', 'maskBD') for g in ('fixed', 'learned')]
        assert len({results[k]['initialSharedParameterSha256'] for k in keys}) == 1
        for counter in ('updates', 'sceneExposures', 'eventExposures', 'pointExposures'):
            assert len({results[k]['counters'][counter] for k in keys}) == 1
        for info in ('full', 'maskBD'):
            learned, fixed = f'{info}-learned-seed{seed}', f'{info}-fixed-seed{seed}'
            ratios = {'primary': score(learned, ROBUST, PRIMARY) / score(fixed, ROBUST, PRIMARY),
                      'p3All': score(learned, VIEWS, ('p3_next',)) / score(fixed, VIEWS, ('p3_next',))}
            for head in PRIMARY: ratios['robust-' + head] = score(learned, ROBUST, (head,)) / score(fixed, ROBUST, (head,))
            for head in COMMON: ratios['clean-' + head] = score(learned, ('clean',), (head,)) / score(fixed, ('clean',), (head,))
            passed = ratios['primary'] <= .99 and all(value <= 1.02 for name, value in ratios.items() if name != 'primary')
            gates.append({'comparison': 'learned-v-fixed', 'information': info, 'seed': seed, 'ratios': ratios, 'passed': passed})
        for gain in ('fixed', 'learned'):
            full, masked = f'full-{gain}-seed{seed}', f'maskBD-{gain}-seed{seed}'
            ratios = {'cleanPrimary': score(full, ('clean',), PRIMARY) / score(masked, ('clean',), PRIMARY),
                      'irrelevantCommon': score(full, ('irrelevant',), COMMON) / score(masked, ('irrelevant',), COMMON)}
            gates.append({'comparison': 'full-v-maskBD', 'gain': gain, 'seed': seed, 'ratios': ratios,
                          'passed': ratios['cleanPrimary'] <= .99 and ratios['irrelevantCommon'] <= 1.02})
    accepted = all(g['passed'] for g in gates if g.get('information') == 'full' or g.get('gain') == 'learned')
    return {'schema': 'observation-study-analysis/1', 'scope': 'development-selected checkpoints; no test acceptance',
            'scientificGate': 'PASS' if accepted else 'FAIL', 'optimizerUpdates': 1024,
            'baseTrain': 16, 'baseDev': 8, 'trainFamilies': 8, 'devFamilies': 4,
            'pins': pins, 'fits': results, 'gates': gates}

if __name__ == '__main__':
    p = argparse.ArgumentParser(); p.add_argument('--root', type=Path, required=True); p.add_argument('--out', type=Path, required=True)
    args = p.parse_args(); result = analyze(args.root)
    with args.out.open('x', encoding='utf-8') as out: json.dump(result, out, indent=2)
    print(json.dumps({'scientificGate': result['scientificGate'], 'gates': result['gates']}))
