"""New observed-task worlds; no Host, labeler, optimizer or device entry.

Only the native collector supplies action/request identities. This module emits
controlled-world observations, never a fabricated native receipt or reward input.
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
TASKS = ('retention-result', 'revision-result')
COUNTS = {'train': 12, 'dev': 3, 'test': 6}  # Per world, four crossed variants.
OFFSETS = {'train': 0, 'dev': 12, 'test': 15}
OPPORTUNITIES = (20000, 40000, 60000, 80000, 100000, 120000)
END_MS = 180000
SOURCE_VERSION = 'core-task-feedback/1'
BEHAVIOR = 'task-feedback1-sha256-family-opportunity-mu-v1'


def specs(split, *, open_test=False):
    if split not in COUNTS or (split == 'test' and not open_test):
        raise ValueError('SPLIT_NOT_OPEN')
    rows = []
    for task in TASKS:
        for family in range(COUNTS[split]):
            j = OFFSETS[split] + family
            fid = f'tf1-{split}-{task}-{family:02d}'
            seed = int.from_bytes(hashlib.sha256((fid + ':mu').encode()).digest()[:4], 'little')
            for history in (-1, 1):
                for desired in (-1, 1):
                    sid = f'{fid}-h{"p" if history > 0 else "n"}-g{"p" if desired > 0 else "n"}'
                    rows.append({'format': 'observed-task-world-v1', 'sceneId': sid, 'familyId': fid,
                        'task': task, 'split': split, 'muSeed': seed, 'historyClearanceSign': history,
                        'initialDesiredOutcome': desired, 'goalWeights': [1, 1, 1],
                        'opportunitiesMs': list(OPPORTUNITIES), 'endMs': END_MS,
                        'clearanceDelayMs': 20000, 'commonCueLeadMs': 2000 + 50*j,
                        'feedbackDelayMs': 60000 if task == 'revision-result' else (20000, 40000, 60000)[j % 3],
                        'revisionMs': 70000 if task == 'revision-result' else None,
                        'acousticCue': {'inputLevel': 'synthetic-producer-frame',
                            'f0Unit': 'semitones-relative-to-speaker-median', 'historyF0': 4*history,
                            'commonF0': 0, 'durationMs': 1000}})
    return rows


def capture_spec(value, *, open_test=False):
    if not isinstance(value, dict):
        raise ValueError('SPEC')
    expected = next((s for s in specs(value.get('split'), open_test=open_test)
                     if s['sceneId'] == value.get('sceneId')), None)
    if value != expected:
        raise ValueError('WORLD_NOT_FROZEN')
    return copy.deepcopy(value)


class World:
    """All time is relative Core arrival time. Pending outcomes keep their own goal."""
    def __init__(self, value, *, open_test=False):
        self.spec = capture_spec(value, open_test=open_test)
        self.at = -1
        self.index = self.serial = self.revision = 0
        self.desired = self.spec['initialDesiredOutcome']
        self.ready = {-1: False, 1: False}
        self.ready[self.spec['historyClearanceSign']] = True
        self.complete = self.unknown = False
        self.submission = self.clarification = None
        self.chosen = set()
        self.pending = []
        self.fixed = [(0, 'initial'), (10000, 'common')]
        self.fixed.extend((t-self.spec['commonCueLeadMs'], 'common') for t in OPPORTUNITIES)
        if self.spec['revisionMs'] is not None:
            self.fixed.append((self.spec['revisionMs'], 'revision'))
        self.fixed.append((END_MS, 'terminal'))
        self.fixed.sort()

    def goal(self):
        return {'id': self.spec['sceneId']+':goal', 'revision': self.revision,
                'values': [self.desired, *self.spec['goalWeights']]}

    def emit(self, at, kind, *, goal=None, **fields):
        self.index += 1
        return {'localIndex': self.index, 'atMs': at, 'kind': kind,
                'goal': copy.deepcopy(self.goal() if goal is None else goal), **fields}

    def reward(self, at, *, completion=None, effort=0, interruption=0):
        return self.emit(at, 'task-reward', completionOutcome=completion, effort=effort, interruption=interruption)

    def feedback(self, at, kind, *, goal=None, **fields):
        row = self.emit(at, 'task-feedback', goal=goal)
        row['feedback'] = {'schema': 'task-feedback-v1', 'kind': kind,
            'sourceRef': {'sourceId': 'controlled-task-observer:'+self.spec['sceneId'],
                          'observationId': 'observation-'+str(row['localIndex'])},
            'goal': copy.deepcopy(row['goal']), **copy.deepcopy(fields)}
        return row

    def schedule(self, at, kind, *, cause, **fields):
        self.serial += 1
        self.pending.append((at, self.serial, kind, copy.deepcopy(self.goal()), copy.deepcopy(cause), fields))
        return self.serial

    def advance(self, to_ms):
        if type(to_ms) is not int or to_ms < self.at or to_ms > END_MS:
            raise ValueError('TIME')
        out = []
        while True:
            fixed = self.fixed[0] if self.fixed and self.fixed[0][0] <= to_ms else None
            pending = min(self.pending, default=None)
            if pending is not None and pending[0] > to_ms:
                pending = None
            if fixed is None and pending is None:
                break
            if pending is not None and (fixed is None or pending[0] <= fixed[0]):
                self.pending.remove(pending)
                at, token, kind, goal, cause, fields = pending
                current = goal == self.goal()
                if kind == 'clearance':
                    if current:
                        if self.clarification == token:
                            self.clarification = None
                        self.ready[fields['target']] = True
                        out.append(self.emit(at, 'clearance-observed', f0=4*fields['target']))
                    else:
                        out.append(self.emit(at, 'old-clearance-observed', goal=goal))
                else:
                    if current and self.submission == token:
                        self.submission = None
                    status = 'achieved' if fields['achieved'] else 'not-achieved'
                    out.append(self.feedback(at, 'task_result', goal=goal, status=status, cause=cause))
                    if current and fields['achieved'] and not self.complete:
                        self.complete = True
                        out.append(self.reward(at, completion=self.desired))
                    # Explicit failure clears this pending attempt only, not the goal.
                continue
            at, kind = self.fixed.pop(0)
            if kind == 'initial':
                out.append(self.feedback(at, 'goal_set', previousGoal=None))
                out.append(self.emit(at, 'auditory-history-cue', f0=self.spec['acousticCue']['historyF0']))
            elif kind == 'common':
                out.append(self.emit(at, 'common-current-observation', f0=0))
            elif kind == 'revision':
                old = self.goal()
                if not self.complete and not self.unknown:
                    out.append(self.reward(at, completion=0))
                out.append(self.emit(at, 'goal-terminal', reason='explicit-revision', coverage='unknown' if self.unknown else 'known'))
                self.revision += 1
                self.desired = -self.desired
                self.complete = False
                self.submission = self.clarification = None
                out.append(self.feedback(at, 'goal_set', previousGoal={'id': old['id'], 'revision': old['revision']}))
            else:
                if not self.complete:
                    out.append(self.feedback(at, 'task_result', status='unknown' if self.unknown else 'not-achieved', cause=None))
                    if not self.unknown:
                        out.append(self.reward(at, completion=0))
                out.append(self.emit(at, 'goal-terminal', reason='observed-deadline', coverage='unknown' if self.unknown else 'known'))
        self.at = to_ms
        return out

    def choose(self, at_ms, option, execution, cause):
        if at_ms != self.at or at_ms not in OPPORTUNITIES or at_ms in self.chosen:
            raise ValueError('DECISION_TIME')
        if option not in ('ASK', 'SPEAK', 'SILENT') or execution not in ('confirmed', 'not_sent', 'unknown'):
            raise ValueError('CHOICE')
        if not isinstance(cause, dict) or set(cause) != {'requestId', 'actionId', 'option'}:
            raise ValueError('ORIGINAL_CAUSE_REQUIRED')
        if cause['option'] != option or not isinstance(cause['requestId'], str) or not cause['requestId']:
            raise ValueError('ORIGINAL_CAUSE_REQUIRED')
        if option == 'SILENT' and cause['actionId'] is not None:
            raise ValueError('QUIET_HAS_NO_ACTION')
        if option != 'SILENT' and execution == 'confirmed' and not isinstance(cause['actionId'], str):
            raise ValueError('ORIGINAL_ACTION_REQUIRED')
        self.chosen.add(at_ms)
        if execution == 'unknown':
            self.unknown = True
            return [self.emit(at_ms, 'unresolved-action'), self.feedback(at_ms, 'task_result', status='unknown', cause=cause)]
        if execution == 'not_sent':
            return [self.emit(at_ms, 'action-not-sent')]
        if option == 'SILENT':
            return []
        busy = self.submission is not None or self.clarification is not None or self.complete
        out = [self.reward(at_ms, effort=1, interruption=int(busy))]
        if self.complete or self.unknown or self.submission is not None:
            return out
        if option == 'ASK':
            if self.clarification is None:
                self.clarification = self.schedule(at_ms+self.spec['clearanceDelayMs'], 'clearance', cause=cause, target=self.desired)
        else:
            self.submission = self.schedule(at_ms+self.spec['feedbackDelayMs'], 'result', cause=cause,
                                            achieved=self.ready[self.desired])
        return out


def producer_type():
    # Reuse the real continuous source-sample producer, not its previous world law.
    spec = importlib.util.spec_from_file_location('_task_feedback_original_producer', HERE.parent/'affect-input-units-1/scenarios.py')
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module.FrameProducer


def observed_steps(emissions, producer, start):
    rows, frames = [], []
    for emission in emissions:
        if emission['kind'] == 'task-feedback':
            rows.append({'kind': 'task_feedback', 'id': 'task-observation-'+str(emission['localIndex']),
                         'atMs': start+emission['atMs'], 'feedback': copy.deepcopy(emission['feedback'])})
        else:
            added, proof = producer.cue(emission, start)
            rows.extend(added)
            if proof is not None:
                frames.append(proof)
    return rows, frames


def serve(source, *, open_test=False):
    producer = producer_type()(source)
    world = None
    start = 1_000_000
    for line in sys.stdin:
        if len(line) > 1_000_000:
            raise ValueError('REQUEST_SIZE')
        request = json.loads(line)
        op, result = request['op'], {}
        if op == 'meta':
            result = {'producerPins': producer.pins, 'sourceVersions': {'native19': 'core-native19/1', **producer.versions,
                      'E64': 'disabled-task-feedback-E64', 'T15': SOURCE_VERSION}}
        elif op == 'list':
            result = {'specs': specs(request['split'], open_test=open_test)}
        elif op == 'open':
            if world is not None:
                raise ValueError('WORLD_ALREADY_OPEN')
            world = World(request['spec'], open_test=open_test)
            producer.begin(world.spec['sceneId'], start)
            result = {'goal': world.goal()}
        elif op in ('advance', 'choose'):
            if world is None:
                raise ValueError('NO_WORLD')
            emissions = world.advance(request['toMs']) if op == 'advance' else world.choose(
                request['atMs'], request['option'], request['execution'], request['cause'])
            steps, frames = observed_steps(emissions, producer, start)
            result = {'emissions': emissions, 'steps': steps, 'frames': frames, 'goal': world.goal()}
        elif op == 'finish':
            if world is None or world.at != END_MS:
                raise ValueError('WORLD_NOT_FINISHED')
            result = {'producerCounts': producer.end()}
            world = None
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
    parser.add_argument('--serve-edge-source')
    parser.add_argument('--split', choices=tuple(COUNTS))
    parser.add_argument('--output')
    parser.add_argument('--open-test', action='store_true')
    args = parser.parse_args()
    if args.serve_edge_source is not None:
        if args.split or args.output:
            parser.error('serve does not write world files')
        serve(args.serve_edge_source, open_test=args.open_test)
        return
    if args.split is None or args.output is None:
        parser.error('explicit split/output required')
    with Path(args.output).open('x', encoding='utf8', newline='\n') as f:
        json.dump({'format': 'observed-task-world-specs-v1', 'split': args.split,
                   'scenarios': specs(args.split, open_test=args.open_test)}, f, indent=2)
        f.write('\n')


if __name__ == '__main__':
    main()
