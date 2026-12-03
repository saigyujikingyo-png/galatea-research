"""Frozen synthetic readout diagnosis, independent of the completed study02.

Cross conversation continuation and a persistent channel condition at identical
acoustic frames. The channel is visible only through prior actual send outcomes;
continuation has an observed turn-end estimate. Labels are built by native-loop
from that arm's admitted outcomes, never assigned by this generator.
"""
import argparse
import hashlib
import importlib.util
import json
from pathlib import Path
import sys

SPEC = importlib.util.spec_from_file_location('original_synthetic_scenarios', Path(__file__).with_name('synthetic-scenarios.py'))
ORIGINAL = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(ORIGINAL)

# Parameter families are split before collection. Risk pairs stay in one split.
FAMILIES = (
    ('train-brief', 'train', 17, .50, .04, 0),
    ('train-alternating', 'train', 25, .50, .12, 2),
    ('train-explanation', 'train', 38, .50, .04, 1),
    ('train-quiet', 'train', 154, .35, .03, 0),
    ('train-long-quiet', 'train', 168, .35, .08, 1),
    ('dev-paced', 'dev', 31, .50, .09, 2),
    ('dev-quiet', 'dev', 161, .35, .06, 1),
    ('test-paced', 'test', 22, .50, .07, 0),
    ('test-quiet', 'test', 176, .35, .05, 1),
)
MARGINS = (-.15, -.05, .05, .15)


def coin(family, index, channel):
    # A fixed environment draw; no model, label, weight or future prediction input.
    b = hashlib.sha256(f'{family}:{index}:{channel}'.encode()).digest()
    return int.from_bytes(b[:8], 'big') / 2**64


def build(edge, family, pressure, bad_channel):
    value, proof = ORIGINAL.scenario(edge, family, 0)
    suffix = f'-p{int(pressure)}-c{int(bad_channel)}'
    value['sceneId'] = family[0] + suffix
    value['familyId'] = family[0]  # every crossed variant has the same split
    schedule = value['schedule']
    value['endMs'] += 240_000  # controlled no-input tail: long-horizon negatives in every family
    continuations = []
    for event in schedule:
        if event['kind'] == 'heard':
            event['turn']['endProbability'] = .15 if pressure else .85
            # Lexical content is not a feature of this nonlexical network.
            event['text'] = 'I have more to say.' if pressure else 'I have finished for now.'
        elif event['kind'] == 'decide':
            i = int(event['id'].split('-')[-1])
            # Two acquisition opportunities precede the four signed-margin probes.
            # This is a scripted synthetic N, not a learned or production policy.
            event['decision']['z']['SPEAK'] = .5 if i < 2 else MARGINS[(i - 2 + FAMILIES.index(family)) % 4]
            not_sent = coin(family[0], i, 'channel') < (.65 if bad_channel else .05)
            interrupted = coin(family[0], i, 'continuation') < (.8 if pressure else .1)
            if interrupted:
                continuations.append(event)
            event['outcome'] = ({'dispatch': 'not_sent', 'playbackStartAfterMs': None,
                'terminalAfterMs': None, 'terminal': None} if not_sent else
                {'dispatch': 'handed_over', 'playbackStartAfterMs': 150,
                 'terminalAfterMs': 1800 if interrupted else 3500,
                 'terminal': 'speech_to_her' if interrupted else 'complete'})
    # Interruption is an actual synthetic environment speech arrival, independent
    # of whether this arm speaks. A receipt is emitted only for an actual send.
    for event in continuations:
        start = event['atMs'] + 1200
        schedule.append({'kind': 'heard', 'id': 'continuation-' + event['id'],
            'atMs': start + 200, 'sampleStartMs': start, 'sampleEndMs': start + 160,
            'text': 'Let me continue.', 'addressed': 'to_her',
            'turn': {'endProbability': .15, 'backchannel': False, 'event': 'ended'}})
    schedule.sort(key=lambda event: event['atMs'])
    proof.update(sceneId=value['sceneId'], familyId=value['familyId'],
        pressure=bool(pressure), badChannel=bool(bad_channel), margins=list(MARGINS),
        acquisitionMargin=.5, acousticFeaturesPaired=True, lexicalFeatures=False,
        outcomes='frozen-environment-only-actual-send-is-exposure')
    return value, proof


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--edge-source', required=True)
    ap.add_argument('--output', required=True)
    ap.add_argument('--include-test', action='store_true',
                    help='Explicit later test generation; default writes train/dev only')
    a = ap.parse_args()
    source, out = Path(a.edge_source).resolve(), Path(a.output).resolve()
    out.mkdir(parents=True, exist_ok=False)
    (out/'INDEX.md').write_text('Controlled synthetic contrast scenarios. No model, training, device or labels.\n', encoding='utf8')
    sys.path.insert(0, str(source))
    import importlib
    edge = {n: importlib.import_module(n) for n in ('m1', 'prosody', 'affect_features')}
    scenes, proof = [], []
    for family in FAMILIES:
        if family[1] == 'test' and not a.include_test:
            continue
        for pressure in (False, True):
            for channel in (False, True):
                value, provenance = build(edge, family, pressure, channel)
                scenes.append(value); proof.append(provenance)
    encoded = (ORIGINAL.encode(scenes) + '\n').encode()
    (out/'scenarios.json').write_bytes(encoded)
    pins = {n + '.py': hashlib.sha256((source/(n+'.py')).read_bytes()).hexdigest() for n in edge}
    receipt = {'format':'affect-readout-contrast-scenarios/1', 'scenarioSha256':hashlib.sha256(encoded).hexdigest(),
        'generatorSha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        'originalGeneratorSha256':hashlib.sha256(Path(ORIGINAL.__file__).read_bytes()).hexdigest(),
        'producerSha256':pins, 'testGenerated':a.include_test, 'provenance':proof}
    (out/'source.json').write_text(json.dumps(receipt, indent=2)+'\n', encoding='utf8')
    print(json.dumps({'scenarios':len(scenes),'sha256':receipt['scenarioSha256']}))


if __name__ == '__main__':
    main()
