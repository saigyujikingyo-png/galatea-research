import assert from 'node:assert/strict';
import { mkdtempSync, readFileSync, existsSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import test from 'node:test';
import type { TestContext } from 'node:test';
import { collectNativeLoopScene } from '../research/affect-live-n2/native-loop.ts';
import type { NativeLoopResearch, NativeLoopScenario, NativeLoopStep } from '../research/affect-live-n2/native-loop.ts';
import type { ActionValueGoal } from '../src/cognitive-action-value.ts';

const START = 1_000_000;
const goal: ActionValueGoal = { id: 'synthetic-goal', revision: 0, values: [1, 1, 1, 1] };
const heard = (at: number, id: string, text = 'SYNTHETIC_INITIAL'): NativeLoopStep => ({ kind: 'heard', id,
  atMs: START + at, sampleStartMs: START + at - 100, sampleEndMs: START + at, text,
  turn: { endProbability: .8, backchannel: false, event: 'ended' } });
const decide = (at: number, id: string): NativeLoopStep => ({ kind: 'decide', id, atMs: START + at,
  decision: { version: 5, z: { THINK: -4, RECALL: -4, SPEAK: -4, ASK: -4, ACT: -4, REST: -4, SILENT: 4 }, payloads: {} },
  outcome: { dispatch: 'handed_over', playbackStartAfterMs: 100, terminalAfterMs: 1000, terminal: 'complete' } });
const scenario = (): NativeLoopScenario => ({ format: 'affect-native-loop/1', sceneId: 'new-feedback-fixture',
  familyId: 'synthetic-family', split: 'train', startMs: START, endMs: START + 6000,
  schedule: [heard(1000, 'initial'), decide(2000, 'first'), decide(4000, 'second')] });
function directory(t: TestContext) { const p = mkdtempSync(join(tmpdir(), 'task-feedback-native-')); t.diagnostic('RETAINED: ' + p); return join(p, 'scene'); }
function hooks(after: NativeLoopResearch['afterDecision'], optIn = true): NativeLoopResearch {
  return { beforeDecision: async () => [], afterDecision: after, beforeFinish: async () => [],
    ...(optIn ? { afterDecisionSteps: 'observed-steps-v1' as const } : {}) };
}

test('opt-in afterDecision steps reach the next real prompt but not the producing decision', async t => {
  const dir = directory(t);
  const result = await collectNativeLoopScene(scenario(), { directory: dir, arm: { mode: 'neutral' },
    research: hooks(async p => p.id === 'first' ? [heard(2000, 'post-first', 'POST_DECISION_OBSERVED_MARKER')] : []) });
  const raw = JSON.parse(readFileSync(join(dir, 'raw-evidence.json'), 'utf8'));
  assert.equal(result.receipt.nativeCalls, 2); assert.equal(result.receipt.actualSends, 0);
  assert.equal(raw.posts[0].includes('POST_DECISION_OBSERVED_MARKER'), false);
  assert.equal(raw.posts[1].includes('POST_DECISION_OBSERVED_MARKER'), true);
  assert.equal(result.n2.events.filter(e => e.arrivalMs === START + 2000).length, 1);
});

test('absent opt-in retains the old ignored callback return', async t => {
  const dir = directory(t);
  const result = await collectNativeLoopScene(scenario(), { directory: dir, arm: { mode: 'neutral' },
    research: hooks(async () => [heard(2000, 'ignored', 'MUST_REMAIN_IGNORED')], false) });
  const raw = JSON.parse(readFileSync(join(dir, 'raw-evidence.json'), 'utf8'));
  assert.equal(raw.posts.some((p: string) => p.includes('MUST_REMAIN_IGNORED')), false);
  assert.equal(result.n2.events.length, 1);
  assert.equal(Object.hasOwn(raw, 'taskFeedback'), false);
});

test('opt-in post-decision rows cannot be backdated, future dated or missing', async t => {
  for (const dt of [1999, 2001]) await assert.rejects(collectNativeLoopScene(scenario(), {
    directory: directory(t), arm: { mode: 'neutral' }, research: hooks(async () => [heard(dt, 'bad')]),
  }), /RESEARCH_CAUSAL_ROW/);
  await assert.rejects(collectNativeLoopScene(scenario(), { directory: directory(t), arm: { mode: 'neutral' },
    research: hooks(async () => undefined) }), /RESEARCH_ROWS/);
});

test('invalid opt-in refuses before creating an instance', async t => {
  const dir = directory(t);
  await assert.rejects(collectNativeLoopScene(scenario(), { directory: dir, arm: { mode: 'neutral' },
    research: { ...hooks(async () => []), afterDecisionSteps: 'all-times' } as unknown as NativeLoopResearch }), /AFTER_DECISION_STEPS/);
  assert.equal(existsSync(dir), false);
});

test('actual journal admission binds SILENT cause, deduplicates feedback and preserves old revision input', async t => {
  const dir = directory(t), revised: ActionValueGoal = { ...goal, revision: 1, values: [-1, 1, 1, 1] };
  const initial: NativeLoopStep = { kind: 'task_feedback', id: 'goal-initial', atMs: START,
    feedback: { schema: 'task-feedback-v1', kind: 'goal_set', sourceRef: { sourceId: 'observer', observationId: 'initial' }, goal, previousGoal: null } };
  const unknown = { schema: 'task-feedback-v1' as const, kind: 'task_result' as const,
    sourceRef: { sourceId: 'observer', observationId: 'result-first' }, goal, status: 'unknown' as const,
    cause: { requestId: 'first', actionId: null, option: 'SILENT' as const } };
  const cuts: number[] = [];
  const result = await collectNativeLoopScene({ ...scenario(), schedule: [initial, ...scenario().schedule] }, {
    directory: dir, arm: { mode: 'neutral' }, research: { ...hooks(async p => {
      cuts.push(p.eventCut);
      if (p.id !== 'first') return [];
      return [{ kind: 'task_feedback', id: 'revision', atMs: p.atMs, feedback: { schema: 'task-feedback-v1', kind: 'goal_set',
        sourceRef: { sourceId: 'observer', observationId: 'revision' }, goal: revised, previousGoal: { id: goal.id, revision: 0 } } },
      { kind: 'task_feedback', id: 'result-a', atMs: p.atMs, feedback: unknown },
      { kind: 'task_feedback', id: 'result-duplicate', atMs: p.atMs, feedback: unknown }];
    }), taskFeedbackProfile: 'observed-task-v1' } });
  const task = result.n2.events.filter(e => e.groups.T15 !== undefined);
  assert.equal(task.length, 3); assert.deepEqual(cuts, [2, 4]);
  const old = task[2]!.groups.T15!;
  assert.equal(old.values[2], 0); assert.equal(old.mask[2], false);
  assert.equal(old.values[3], 0); assert.equal(old.values[10], 1); assert.equal(old.values[11], 1);
  assert.equal(task[2]!.externalStimulus, false);
  const raw = JSON.parse(readFileSync(join(dir, 'raw-evidence.json'), 'utf8'));
  assert.deepEqual(raw.taskFeedback.map((r: { result: { outcome: string } }) => r.result.outcome), ['ADMITTED', 'ADMITTED', 'ADMITTED', 'DUPLICATE']);
  const journal = JSON.parse(readFileSync(join(dir, 'journal.json'), 'utf8'));
  const stored = journal.records.filter((r: { stream: string; value: { event?: string } }) => r.stream === 'events' && r.value.event === 'task_feedback');
  assert.equal(stored.length, 3); assert.equal(result.input.records.some(r => r.affect.fact.kind === ('task_result' as string)), false);
});
