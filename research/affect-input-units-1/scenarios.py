"""New frozen physical-unit study worlds; no Host, optimizer, model or device entry.
World laws are imported from the old study, whose files/results are left unchanged.
"""
from __future__ import annotations
import argparse
import copy
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
spec = importlib.util.spec_from_file_location('_input_units_original_world', HERE.parent/'affect-action-value-1/scenarios.py')
OLD = importlib.util.module_from_spec(spec); sys.modules[spec.name] = OLD; spec.loader.exec_module(OLD)
COUNTS = {'train': 8, 'dev': 2, 'test': 4}
ACTIONS = ('SPEAK', 'ASK', 'SILENT')
BEHAVIOR = 'units1-balanced-first-family-mu-v1'


def worlds(split, purpose):
    if split not in COUNTS or purpose not in ('balanced', 'rollout'): raise ValueError('SPLIT_PURPOSE')
    result = []
    for family in range(COUNTS[split]):
        fid = f'units1-{split}-effort-{family:02d}'
        mu = int.from_bytes(hashlib.sha256((fid+':continuation-mu').encode()).digest()[:4], 'little')
        for history in (-1, 1):
            for goal in (-1, 1):
                base = f'{fid}-h{"p" if history > 0 else "n"}-g{"p" if goal > 0 else "n"}'
                for first in ACTIONS if purpose == 'balanced' else (None,):
                    result.append({'format': 'input-units-world-v1', 'sceneId': base+'-'+(first.lower() if first else 'rollout'),
                        'familyId': fid, 'task': 'effort-conflict', 'split': split, 'purpose': purpose,
                        'familyIndex': family, 'muSeed': mu, 'firstAction': first,
                        'historyClearanceSign': history, 'initialDesiredOutcome': goal,
                        'opportunitiesMs': list(OLD.OPPORTUNITIES), 'endMs': OLD.END_MS,
                        'feedbackDelayMs': (20000, 40000, 60000)[family % 3], 'commonCueLeadMs': 2000})
    return result


def capture_spec(value):
    if not isinstance(value, dict): raise ValueError('SPEC')
    candidates = worlds(value.get('split'), value.get('purpose'))
    expected = next((s for s in candidates if s['sceneId'] == value.get('sceneId')), None)
    if value != expected: raise ValueError('WORLD_NOT_FROZEN')
    return copy.deepcopy(value)


class World(OLD.World):
    """Same original transition/reward law; new IDs, policy schedule and common cue time."""
    def __init__(self, value):
        frozen = capture_spec(value)
        legacy = next(s for s in OLD.specs(frozen['split']) if s['task'] == 'effort-conflict'
                      and s['familyId'].endswith(f"-{frozen['familyIndex']:02d}")
                      and s['historyClearanceSign'] == frozen['historyClearanceSign']
                      and s['initialDesiredOutcome'] == frozen['initialDesiredOutcome'])
        super().__init__(legacy)
        self.frozen = frozen
        self.spec = {**self.spec, 'sceneId': frozen['sceneId'], 'familyId': frozen['familyId'], 'muSeed': frozen['muSeed']}
        self.fixed = [(at-2000 if kind == 'neutral' and at >= 20000 else at, kind) for at, kind in self.fixed]
        self.fixed.sort()


class FrameProducer(OLD.FrameProducer):
    """One explicit source epoch and continuous original DSP instance per episode.
    Every summary ID below comes from the original producer; no ID is allocated on send.
    Only synthetic numeric frames enter these DSP classes. No media device or SDK is used.
    """
    def __init__(self, source):
        super().__init__(source)
        self.m1 = self.pb = None

    def begin(self, scene_id, start_ms):
        if self.pb is not None: raise ValueError('PRODUCER_ALREADY_OPEN')
        epoch = 'synthetic-units1-'+hashlib.sha256(scene_id.encode()).hexdigest()[:24]
        self.epochs = {'B12': epoch+'-B12', 'D6': epoch+'-D6'}
        self.m1 = self.modules['m1'].M1(producer_epoch=self.epochs['D6'])
        self.pb = self.modules['prosody'].ProsodyB(m1=self.m1, producer_epoch=self.epochs['B12'])
        self.cursor = start_ms-3072; self.last_cue_end = None; self.latest_d = None

    def cue(self, emission, start_ms):
        if 'f0' not in emission: return [], None
        if self.pb is None: raise ValueError('NO_PRODUCER')
        at = start_ms+emission['atMs']; uid = 'world-'+str(emission['localIndex'])
        if self.last_cue_end is not None and at-1000 < self.last_cue_end: raise ValueError('OVERLAPPING_SYNTHETIC_CUES')
        frame_hash = hashlib.sha256(); frames = 0; first_frame = self.cursor; latest_frame = None
        while self.cursor <= at:
            stamp = self.cursor; on = at-1000 <= stamp < at
            frame = {'t': stamp/1000, 'p': .92 if on else .08, 'db': -32.0 if on else -61.0,
                     'f0': float(emission['f0']) if on else 0.0, 'voiced': on, 'on': on, 'playing': False}
            frame_hash.update((json.dumps(frame,sort_keys=True,separators=(',',':'))+'\n').encode())
            generated = self.m1.push(frame)
            if generated: self.latest_d = generated[-1]
            self.pb.frame(frame); self.cursor += 32; frames += 1; latest_frame = stamp
        summary = self.pb.verdict({'ev': 'turn_end', 't_speech_on': (at-1000)/1000, 't_speech_off': at/1000,
                                  'report': {'track_id': 'synthetic-partner', 'seq': emission['localIndex']}})
        summary['own_sound'] = False
        b = self.modules['affect_features'].from_prosody(summary, {'body_id': 'synthetic', 'session': 'synthetic', 'seq': emission['localIndex']}, self.versions)
        if self.latest_d is None: raise ValueError('M1_SUMMARY_MISSING')
        d = self.modules['affect_features'].from_m1(self.latest_d, self.versions)
        identities = {}
        for name, record in [('B12', b), ('D6', d)]:
            identity = record['groups'][name].get('measurement')
            if not isinstance(identity, dict) or identity.get('sourceEpoch') != self.epochs[name]: raise ValueError('ORIGINAL_MEASUREMENT_MISSING')
            identities[name] = copy.deepcopy(identity)
        rows = [{'kind': 'heard', 'id': uid, 'atMs': at, 'sampleStartMs': at-1000, 'sampleEndMs': at,
                 'text': 'Synthetic task observation.', 'addressed': 'to_her',
                 'turn': {'endProbability': .8, 'backchannel': False, 'event': 'ended'}},
                {'kind': 'features', 'id': uid+'-b', 'atMs': at, 'sampleStartMs': round(b['t_start']*1000),
                 'sampleEndMs': round(b['t_end']*1000), 'sourceHeardId': uid, 'groups': b['groups']},
                {'kind': 'features', 'id': uid+'-d', 'atMs': at, 'sampleStartMs': round(d['t_start']*1000),
                 'sampleEndMs': round(d['t_end']*1000), 'sourceHeardId': None, 'groups': d['groups']}]
        self.last_cue_end = at
        return rows, {'worldIndex': emission['localIndex'], 'frameCount': frames, 'firstFrameMs': first_frame,
                      'lastFrameMs': latest_frame, 'frameSha256': frame_hash.hexdigest(), 'measurement': identities,
                      'inputLevel': 'synthetic-producer-frame', 'freshDspClip': False, 'continuousEpisode': True}

    def end(self):
        if self.pb is None: raise ValueError('NO_PRODUCER')
        counts = {'B12': self.pb.close(), 'D6': self.m1.stats()}
        self.pb = self.m1 = None
        return counts


def serve(source):
    producer = FrameProducer(source); world = None; start = 1_000_000
    for line in sys.stdin:
        if len(line) > 1_000_000: raise ValueError('REQUEST_SIZE')
        request = json.loads(line); op = request['op']; result = {}
        if op == 'meta': result = {'producerPins': producer.pins, 'sourceVersions': {'native19': 'core-native19/1', **producer.versions, 'E64': 'disabled-input-units-E64'}}
        elif op == 'list': result = {'specs': worlds(request['split'], request['purpose'])}
        elif op == 'open':
            if world is not None: raise ValueError('WORLD_ALREADY_OPEN')
            world = World(request['spec']); producer.begin(world.frozen['sceneId'], start); result = {'goal': world.goal()}
        elif op in ('advance', 'choose'):
            if world is None: raise ValueError('NO_WORLD')
            emissions = world.advance(request['toMs']) if op == 'advance' else world.choose(request['atMs'], request['option'], request['execution'])
            rows = []; proofs = []
            for emission in emissions:
                added, proof = producer.cue(emission, start); rows.extend(added)
                if proof is not None: proofs.append(proof)
            result = {'emissions': emissions, 'steps': rows, 'frames': proofs, 'goal': world.goal()}
        elif op == 'finish':
            if world is None or world.at != OLD.END_MS: raise ValueError('WORLD_NOT_FINISHED')
            result = {'producerCounts': producer.end()}; world = None
        elif op == 'close':
            if world is not None: raise ValueError('WORLD_NOT_FINISHED')
        else: raise ValueError('OP')
        print(json.dumps({'id': request['id'], 'pid': os.getpid(), 'ok': True, **result},allow_nan=False,separators=(',',':')),flush=True)
        if op == 'close': return


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--serve-edge-source'); parser.add_argument('--split', choices=tuple(COUNTS))
    parser.add_argument('--purpose', choices=('balanced','rollout')); parser.add_argument('--output')
    args = parser.parse_args()
    if args.serve_edge_source is not None:
        if args.split or args.purpose or args.output: parser.error('serve cannot also write worlds')
        serve(args.serve_edge_source); return
    if not args.split or not args.purpose or not args.output: parser.error('explicit split/purpose/output required')
    with Path(args.output).open('x',encoding='utf8',newline='\n') as f:
        json.dump({'format':'input-units-world-specs-v1','split':args.split,'purpose':args.purpose,
                   'worlds':worlds(args.split,args.purpose)},f,indent=2);f.write('\n')

if __name__ == '__main__': main()
