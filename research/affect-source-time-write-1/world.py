"""Frozen source-cadence worlds. Original transition law and original DSP only."""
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
_spec = importlib.util.spec_from_file_location('_source_time_original_world', HERE.parent/'affect-task-feedback-1/world.py')
OLD = importlib.util.module_from_spec(_spec)
sys.modules[_spec.name] = OLD
_spec.loader.exec_module(OLD)
TASKS, OPPORTUNITIES, END_MS = OLD.TASKS, OLD.OPPORTUNITIES, OLD.END_MS
COUNTS = {'train': 12, 'dev': 3, 'test': 6}
OFFSETS = {'train': 64, 'dev': 96, 'test': 128}
DENSITIES = (1, 4, 16)
ORDERS = ('BD', 'DB')
BEHAVIOR = 'source-time-write1-sha256-family-opportunity-mu-v1'
SOURCE_VERSION = OLD.SOURCE_VERSION


def specs(split, *, suite='primary', open_test=False):
    if split not in COUNTS or (split == 'test' and not open_test):
        raise ValueError('SPLIT_NOT_OPEN')
    if suite not in ('primary', 'late-first-source', 'correction') or (suite != 'primary' and split != 'test'):
        raise ValueError('SUITE')
    rows = []
    for task in TASKS:
        for family in range(COUNTS[split]):
            j = OFFSETS[split]+family
            fid = f'stw1-{split}-{task}-{family:02d}'
            seed = int.from_bytes(hashlib.sha256((fid+':mu').encode()).digest()[:4], 'little')
            for history in (-1, 1):
                for desired in (-1, 1):
                    base_id = f'{fid}-h{"p" if history > 0 else "n"}-g{"p" if desired > 0 else "n"}'
                    probes = ([(None, None)] if suite != 'correction' else
                              [('goal_set', None)] if task == 'revision-result' else
                              [('achieved' if history == desired else 'not-achieved', t) for t in (20000, 40000)])
                    for probe, submit_ms in probes:
                        for density in DENSITIES if suite == 'primary' else (16,):
                            orders = ORDERS if split == 'test' and suite == 'primary' else (ORDERS[family % 2] if split != 'test' else 'BD',)
                            for order in orders:
                                sid = f'{base_id}-d{density}-{order}-'+(probe or suite)+(f'-submit{submit_ms}' if submit_ms else '')
                                rows.append({'format': 'source-time-write-world-v1', 'sceneId': sid, 'baseSceneId': base_id,
                                    'familyId': fid, 'task': task, 'split': split, 'suite': suite, 'density': density,
                                    'featureOrder': order, 'probeKind': probe, 'probeSubmitMs': submit_ms, 'muSeed': seed,
                                    'historyClearanceSign': history, 'initialDesiredOutcome': desired,
                                    'goalWeights': [1, 1, 1], 'opportunitiesMs': list(OPPORTUNITIES), 'endMs': END_MS,
                                    'clearanceDelayMs': 20000, 'commonCueLeadMs': 2000+50*j,
                                    'feedbackDelayMs': 60000 if task == 'revision-result' else (20000, 40000, 60000)[j % 3],
                                    'revisionMs': 70000 if task == 'revision-result' else None,
                                    'acousticCue': {'inputLevel': 'synthetic-producer-frame',
                                        'f0Unit': 'semitones-relative-to-speaker-median', 'historyF0': 4*history,
                                        'commonF0': 0, 'durationMs': 1000}})
    return rows


def capture_spec(value, *, open_test=False):
    if not isinstance(value, dict):
        raise ValueError('SPEC')
    catalog = specs(value.get('split'), suite=value.get('suite'), open_test=open_test)
    expected = next((s for s in catalog if s['sceneId'] == value.get('sceneId')), None)
    if expected != value:
        raise ValueError('WORLD_NOT_FROZEN')
    return copy.deepcopy(value)


def probe_index(spec):
    if spec['probeKind'] is None:
        return None
    at = 80000 if spec['probeKind'] == 'goal_set' else spec['probeSubmitMs']+spec['feedbackDelayMs']
    return OPPORTUNITIES.index(at)


def prefix_option(spec, index):
    target = probe_index(spec)
    if target is None or index >= target:
        return None
    return 'SPEAK' if OPPORTUNITIES[index] == spec['probeSubmitMs'] else 'SILENT'


class World(OLD.World):
    """Only catalog/initialization differs; advance/choose/reward are original."""
    def __init__(self, value, *, open_test=False):
        self.spec = capture_spec(value, open_test=open_test)
        self.at = -1
        self.index = self.serial = self.revision = 0
        self.desired = self.spec['initialDesiredOutcome']
        self.ready = {-1: False, 1: False}
        self.ready[self.spec['historyClearanceSign']] = True
        self.complete = self.unknown = False
        self.submission = self.clarification = None
        self.chosen, self.pending = set(), []
        self.fixed = [(0, 'initial'), (10000, 'common')]
        self.fixed.extend((t-self.spec['commonCueLeadMs'], 'common') for t in OPPORTUNITIES)
        if self.spec['revisionMs'] is not None:
            self.fixed.append((self.spec['revisionMs'], 'revision'))
        self.fixed.append((END_MS, 'terminal'))
        self.fixed.sort()


class FrameProducer(OLD.producer_type()):
    """Subsample real M1 summaries, never their identities or physical frame flow."""
    def begin(self, scene_id, start_ms, spec):
        super().begin(scene_id, start_ms)
        self.spec, self.start = spec, start_ms
        self.stride = 16//spec['density']
        self.frame_hash = hashlib.sha256()
        self.frame_count = self.generated = self.delivered = 0
        self.sampling_origin_seq = None
        self.seen = set()
        self.cuts, self.latest_b = [], None
        self.d_enabled = spec['suite'] != 'late-first-source'
        self.delivery_window = None
        self.delivery_windows, self.deferred_reports = [], []

    def confirm_output_window(self, at, cause, window):
        """The original handed-over SAY's fixed schedule, not a terminal receipt."""
        expected = {'fromMs': at, 'throughMs': at+1000,
                    'requestId': cause['requestId'], 'actionId': cause['actionId']}
        if window != expected or not isinstance(cause['actionId'], str) or not cause['actionId']:
            raise ValueError('CONTROLLED_OUTPUT_WINDOW')
        if self.delivery_window is not None and at < self.delivery_window['throughMs']:
            raise ValueError('OVERLAPPING_OUTPUT_WINDOWS')
        self.delivery_window = dict(expected)
        self.delivery_windows.append(dict(expected))

    def d_step(self, summary, at, identity):
        record = self.modules['affect_features'].from_m1(summary, self.versions)
        measurement = record['groups']['D6']['measurement']
        if measurement['sourceEpoch'] != self.epochs['D6']:
            raise ValueError('ORIGINAL_MEASUREMENT_MISSING')
        self.delivered += 1
        self.seen.add(measurement['sampleSeq'])
        window = self.delivery_window
        if window is not None and window['fromMs'] < at < window['throughMs']:
            self.deferred_reports.append({'id': identity, 'scheduledArrivalMs': at,
                'actualArrivalMs': window['throughMs'], 'measurement': dict(measurement)})
            at = window['throughMs']
        return {'kind': 'features', 'id': identity, 'atMs': at,
                'sampleStartMs': round(record['t_start']*1000), 'sampleEndMs': round(record['t_end']*1000),
                'sourceHeardId': None, 'groups': record['groups']}

    def push_to(self, at, *, cue_f0=None):
        rows = []
        while self.cursor <= at:
            stamp = self.cursor
            on = cue_f0 is not None and at-1000 <= stamp < at
            frame = {'t': stamp/1000, 'p': .92 if on else .08, 'db': -32.0 if on else -61.0,
                     'f0': float(cue_f0) if on else 0.0, 'voiced': on, 'on': on, 'playing': False}
            self.frame_hash.update((json.dumps(frame, sort_keys=True, separators=(',', ':'))+'\n').encode())
            generated = self.m1.push(frame)
            for summary in generated:
                self.latest_d = summary
                # Read identity from the canonical producer projection, not from a report counter.
                canonical = self.modules['affect_features'].from_m1(summary, self.versions)
                measurement = canonical['groups']['D6']['measurement']
                if stamp > self.start:
                    if self.sampling_origin_seq is None:
                        self.sampling_origin_seq = measurement['sampleSeq']
                    self.generated += 1
                    rank = measurement['sampleSeq']-self.sampling_origin_seq+1
                    if self.d_enabled and rank % self.stride == 0:
                        rows.append(self.d_step(summary, stamp, 'd-source-'+str(measurement['sampleSeq'])))
            self.pb.frame(frame)
            self.cursor += 32
            self.frame_count += 1
        return rows

    def cue(self, emission, start_ms):
        if 'f0' not in emission:
            return [], None
        at = start_ms+emission['atMs']; uid = 'world-'+str(emission['localIndex'])
        if self.last_cue_end is not None and at-1000 < self.last_cue_end:
            raise ValueError('OVERLAPPING_SYNTHETIC_CUES')
        rows = self.push_to(at, cue_f0=emission['f0'])
        summary = self.pb.verdict({'ev': 'turn_end', 't_speech_on': (at-1000)/1000, 't_speech_off': at/1000,
                                  'report': {'track_id': 'synthetic-partner', 'seq': emission['localIndex']}})
        summary['own_sound'] = False
        b = self.modules['affect_features'].from_prosody(summary,
            {'body_id': 'synthetic', 'session': 'synthetic', 'seq': emission['localIndex']}, self.versions)
        heard = {'kind': 'heard', 'id': uid, 'atMs': at, 'sampleStartMs': at-1000, 'sampleEndMs': at,
                 'text': 'Synthetic task observation.', 'addressed': 'to_her',
                 'turn': {'endProbability': .8, 'backchannel': False, 'event': 'ended'}}
        b_row = {'kind': 'features', 'id': uid+'-b', 'atMs': at,
                 'sampleStartMs': round(b['t_start']*1000), 'sampleEndMs': round(b['t_end']*1000),
                 'sourceHeardId': uid, 'groups': b['groups']}
        if self.latest_d is None:
            raise ValueError('M1_SUMMARY_MISSING')
        if emission['atMs'] > 10000:
            self.d_enabled = True
        d_row = self.d_step(self.latest_d, at, uid+'-d') if self.d_enabled else None
        self.latest_b = b_row
        pair = [b_row, d_row] if self.spec['featureOrder'] == 'BD' else [d_row, b_row]
        rows.extend([heard, *(r for r in pair if r is not None)])
        self.last_cue_end = at
        return rows, {'worldIndex': emission['localIndex'], 'frameCount': self.frame_count,
                      'frameSha256': self.frame_hash.hexdigest(), 'inputLevel': 'synthetic-producer-frame',
                      'continuousEpisode': True, 'freshDspClip': False}

    def finish_arrival(self, at, *, decision=False):
        rows = self.push_to(at)
        if self.latest_d is None:
            raise ValueError('M1_SUMMARY_MISSING')
        final_d = self.d_step(self.latest_d, at, 'd-endpoint-'+str(at-self.start)) if self.d_enabled else None
        if final_d is not None:
            rows.append(final_d)
        if decision:
            current = {}
            for name, row in [('B12', self.latest_b), ('D6', final_d)]:
                if row is None:
                    current[name] = None
                    continue
                group = row['groups'][name]
                current[name] = {'sourceVersion': group['sourceVersion'], 'mask': group['mask'],
                    'values': [v if m else 0 for v, m in zip(group['values'], group['mask'], strict=True)],
                    'sampleEndMs': row['sampleEndMs'], 'ageAtDecisionMs': at-row['sampleEndMs']}
            self.cuts.append({'atMs': at, 'generatedD': self.generated, 'deliveredD': self.delivered,
                              'uniqueD': len(self.seen), 'duplicatesD': self.delivered-len(self.seen),
                              'frameCount': self.frame_count, 'frameSha256': self.frame_hash.hexdigest(),
                              'current': current})
        return rows

    def end(self):
        counts = super().end()
        return {**counts, 'frameCount': self.frame_count, 'frameSha256': self.frame_hash.hexdigest(),
                'generatedD': self.generated, 'deliveredD': self.delivered, 'uniqueD': len(self.seen),
                'duplicatesD': self.delivered-len(self.seen), 'cuts': self.cuts,
                'deliveryWindows': self.delivery_windows, 'deferredD': self.deferred_reports}


def observed_steps(emissions, producer, start):
    return OLD.observed_steps(emissions, producer, start)


def serve(source, *, open_test=False):
    producer, world, start = FrameProducer(source), None, 1_000_000
    for line in sys.stdin:
        if len(line) > 1_000_000:
            raise ValueError('REQUEST_SIZE')
        request = json.loads(line); op, result = request['op'], {}
        if op == 'meta':
            result = {'producerPins': producer.pins, 'sourceVersions': {'native19': 'core-native19/1', **producer.versions,
                      'E64': 'disabled-source-time-E64', 'T15': SOURCE_VERSION}}
        elif op == 'list':
            result = {'specs': specs(request['split'], suite=request.get('suite', 'primary'), open_test=open_test)}
        elif op == 'open':
            if world is not None:
                raise ValueError('WORLD_ALREADY_OPEN')
            world = World(request['spec'], open_test=open_test)
            producer.begin(world.spec['sceneId'], start, world.spec)
            result = {'goal': world.goal()}
        elif op in ('advance', 'choose'):
            if world is None:
                raise ValueError('NO_WORLD')
            emissions = world.advance(request['toMs']) if op == 'advance' else world.choose(
                request['atMs'], request['option'], request['execution'], request['cause'])
            if op == 'choose':
                window = request.get('deliveryWindow')
                if request['execution'] == 'confirmed' and request['option'] != 'SILENT':
                    producer.confirm_output_window(start+request['atMs'], request['cause'], window)
                elif window is not None:
                    raise ValueError('UNCONFIRMED_OUTPUT_WINDOW')
            steps, frames = observed_steps(emissions, producer, start)
            if op == 'advance':
                steps.extend(producer.finish_arrival(start+request['toMs'], decision=request['toMs'] in OPPORTUNITIES))
            result = {'emissions': emissions, 'steps': steps, 'frames': frames, 'goal': world.goal()}
        elif op == 'finish':
            if world is None or world.at != END_MS:
                raise ValueError('WORLD_NOT_FINISHED')
            result = {'producerCounts': producer.end()}; world = None
        elif op == 'close':
            if world is not None:
                raise ValueError('WORLD_NOT_FINISHED')
        else:
            raise ValueError('OP')
        print(json.dumps({'id': request['id'], 'pid': os.getpid(), 'ok': True, **result}, allow_nan=False, separators=(',', ':')), flush=True)
        if op == 'close':
            return


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--serve-edge-source', required=True)
    parser.add_argument('--open-test', action='store_true')
    args = parser.parse_args(); serve(args.serve_edge_source, open_test=args.open_test)


if __name__ == '__main__':
    main()
