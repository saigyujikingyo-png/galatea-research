import assert from 'node:assert/strict';
import test from 'node:test';
import { captureTaskFeedback, captureTaskFeedbackRecord, projectTaskFeedback,
  TASK_FEEDBACK_DIMENSION, TASK_FEEDBACK_PROFILE, TASK_FEEDBACK_SOURCE_VERSION } from '../src/task-feedback-input.ts';
import type { TaskFeedbackInput, TaskFeedbackContext, TaskFeedbackRecord, TaskFeedbackProjection } from '../src/task-feedback-input.ts';
import type { ActionValueGoal } from '../src/cognitive-action-value.ts';

const goal = (revision = 0, id = 'task-a', sign: -1 | 1 = 1): ActionValueGoal =>
  ({ id, revision, values: [sign, .5, .25, .125] });
const result = (status: 'achieved' | 'not-achieved' | 'unknown' = 'achieved', g = goal()): TaskFeedbackInput => ({
  schema: 'task-feedback-v1', kind: 'task_result', sourceRef: { sourceId: 'actual-observer', observationId: 'observation-3' },
  goal: g, status, cause: { requestId: 'request-1', actionId: 'action-1', option: 'SPEAK' },
});
const set = (g = goal(), previousGoal: { id: string; revision: number } | null = null): TaskFeedbackInput => ({
  schema: 'task-feedback-v1', kind: 'goal_set', sourceRef: { sourceId: 'actual-observer', observationId: 'observation-1' },
  goal: g, previousGoal,
});
const context = (currentGoal = goal()): TaskFeedbackContext => ({ arrivalMs: 22000, ageMs: null, currentGoal });
const project = (input: TaskFeedbackInput, c = context(input.goal)) => projectTaskFeedback(captureTaskFeedbackRecord(input, c));

test('T15 has the frozen option order and preserves original arrival and unknown age', () => {
  const value = project(result())!;
  assert.equal(TASK_FEEDBACK_PROFILE, 'observed-task-v1');
  assert.equal(TASK_FEEDBACK_DIMENSION, 15);
  assert.deepEqual(value, { arrivalMs: 22000, externalStimulus: false, groups: { T15: {
    sourceVersion: 'core-task-feedback/1', ageMs: null,
    // THINK, RECALL, SPEAK, ASK, ACT, REST, SILENT; then the original goal4.
    values: [1, 0, 1, 1, 0, 0, 1, 0, 0, 0, 0, 1, .5, .25, .125],
    mask: Array(15).fill(true),
  } } });
  assert.equal(value.groups.T15.sourceVersion, TASK_FEEDBACK_SOURCE_VERSION);
});

test('UNKNOWN is an observed event with a masked outcome, distinct from explicit non-achievement', () => {
  const unknown = project(result('unknown'))!, failed = project(result('not-achieved'))!;
  assert.deepEqual(unknown.groups.T15.values.slice(0, 4), [1, 0, 0, 1]);
  assert.deepEqual(unknown.groups.T15.mask.slice(0, 4), [true, true, false, true]);
  assert.deepEqual(failed.groups.T15.values.slice(0, 4), [1, 0, -1, 1]);
  assert.deepEqual(failed.groups.T15.mask.slice(0, 4), [true, true, true, true]);
  for (const status of [undefined, null, 'pending', 'not_sent', 'handed_over', 'completed_no_output'])
    assert.throws(() => captureTaskFeedback({ ...result(), status }));
});

test('null cause or unknown option never invents an action from a SAY or request identifier', () => {
  const original = result(); assert.equal(original.kind, 'task_result');
  for (const cause of [null, { requestId: 'say-request', actionId: 'SAY', option: null }]) {
    const x: TaskFeedbackProjection['groups']['T15'] = project({ ...original, cause })!.groups.T15;
    assert.deepEqual(x.values.slice(4, 11), [0, 0, 0, 0, 0, 0, 0]);
    assert.deepEqual(x.mask.slice(4, 11), [false, false, false, false, false, false, false]);
    assert.equal(x.values[2], 1);
  }
  const silent = project({ ...original, cause: { requestId: 'quiet-request', actionId: null, option: 'SILENT' } })!;
  assert.deepEqual(silent.groups.T15.values.slice(4, 11), [0, 0, 0, 0, 0, 0, 1]);
  assert.deepEqual(silent.groups.T15.mask.slice(4, 11), Array(7).fill(true));
});

test('initial goal, explicit revision and switching task IDs have the same typed goal-set projection', () => {
  const cases = [set(), set(goal(1, 'task-a', -1), { id: 'task-a', revision: 0 }),
    set(goal(0, 'task-b', -1), { id: 'task-a', revision: 9 })];
  for (const input of cases) {
    const x = project(input)!.groups.T15;
    assert.deepEqual(x.values.slice(0, 4), [0, 1, 0, 1]);
    assert.deepEqual(x.mask.slice(0, 4), [true, true, false, true]);
    assert.deepEqual(x.values.slice(4, 11), Array(7).fill(0));
    assert.deepEqual(x.mask.slice(4, 11), Array(7).fill(false));
    assert.deepEqual(x.values.slice(11), input.goal.values);
  }
  assert.throws(() => captureTaskFeedback(set(goal(2), { id: 'task-a', revision: 2 })));
  assert.throws(() => captureTaskFeedback(set(goal(1), { id: 'task-a', revision: 2 })));
  assert.throws(() => captureTaskFeedbackRecord(set(goal(1)), context(goal(0))));
});

test('late old-revision evidence retains its original goal and cannot complete the current revision', () => {
  const old = result('achieved', goal(0, 'task-a', 1));
  const x = project(old, { arrivalMs: 82000, ageMs: 60000, currentGoal: goal(1, 'task-a', -1) })!;
  assert.equal(x.arrivalMs, 82000);
  assert.equal(x.groups.T15.ageMs, 60000);
  assert.deepEqual(x.groups.T15.values.slice(0, 4), [1, 0, 1, 0]);
  assert.deepEqual(x.groups.T15.values.slice(11), [1, .5, .25, .125]);
});

test('a result for another task remains recordable but projects NOT_CURRENT as null', () => {
  const record = captureTaskFeedbackRecord(result('achieved', goal()), context(goal(0, 'task-b')));
  assert.equal(record.feedback.goal.id, 'task-a');
  assert.equal(record.currentGoal.id, 'task-b');
  assert.equal(projectTaskFeedback(record), null);
  assert.throws(() => captureTaskFeedbackRecord(result('achieved', goal(3)), context(goal(2))));
  assert.throws(() => captureTaskFeedbackRecord(result('achieved', goal(2, 'task-a', 1)), context(goal(2, 'task-a', -1))));
});

test('source, request, action and goal identifiers do not leak into numeric features', () => {
  const original = result(); assert.equal(original.kind, 'task_result');
  const renamed: TaskFeedbackInput = { ...original, sourceRef: { sourceId: 'other-source', observationId: 'other-observation' },
    cause: { requestId: 'other-request', actionId: 'other-action', option: 'SPEAK' }, goal: goal(0, 'renamed') };
  assert.deepEqual(project(renamed), project(original));
});

test('the admission snapshot is copied and frozen before later goal changes', () => {
  const raw = structuredClone(result()), c = structuredClone(context());
  const record = captureTaskFeedbackRecord(raw, c), before = projectTaskFeedback(record);
  (raw.goal as { revision: number }).revision = 10;
  (c.currentGoal as { revision: number }).revision = 20;
  (raw.sourceRef as { observationId: string }).observationId = 'changed';
  assert.deepEqual(projectTaskFeedback(record), before);
  for (const object of [record, record.feedback, record.feedback.sourceRef, record.feedback.goal,
    record.feedback.goal.values, record.currentGoal, before, before!.groups, before!.groups.T15,
    before!.groups.T15.values, before!.groups.T15.mask]) assert.ok(Object.isFrozen(object));
  assert.deepEqual(projectTaskFeedback(JSON.parse(JSON.stringify(record)) as TaskFeedbackRecord), before);
});

test('goal coordinates use the original goal contract and canonical f32 values, without clipping', () => {
  const g: ActionValueGoal = { id: 'task', revision: 0, values: [-1, .1, .2, 1] };
  assert.deepEqual(project(set(g))!.groups.T15.values.slice(11), [-1, Math.fround(.1), Math.fround(.2), 1]);
  for (const values of [[0, .5, .5, .5], [1, -1, .5, .5], [1, 1.1, .5, .5], [1, NaN, .5, .5]])
    assert.throws(() => captureTaskFeedback({ ...set(), goal: { id: 'task', revision: 0, values } }));
});

test('missing and malformed cause/source/context data are refused, never filled with healthy defaults', () => {
  const raw = result(); assert.equal(raw.kind, 'task_result');
  const { status: _status, ...missingStatus } = raw;
  assert.throws(() => captureTaskFeedback(missingStatus));
  for (const sourceRef of [null, {}, { sourceId: 's', observationId: '' }, { sourceId: 's', observationId: 'o', extra: true }])
    assert.throws(() => captureTaskFeedback({ ...raw, sourceRef }));
  for (const cause of [{ requestId: 'r', actionId: null }, { requestId: '', actionId: null, option: null },
    { requestId: 'r', actionId: 'a', option: 'WRITE' }]) assert.throws(() => captureTaskFeedback({ ...raw, cause }));
  for (const ageMs of [undefined, -1, Infinity, NaN])
    assert.throws(() => captureTaskFeedbackRecord(raw, { ...context(), ageMs }));
  for (const arrivalMs of [-1, Infinity, NaN])
    assert.throws(() => captureTaskFeedbackRecord(raw, { ...context(), arrivalMs }));
  assert.throws(() => captureTaskFeedbackRecord(raw, { ...context(), currentGoal: null }));
  assert.throws(() => captureTaskFeedback({ ...raw, previousGoal: null }));
  assert.throws(() => captureTaskFeedback({ ...set(), status: 'achieved' }));
});

test('proxy and accessor inputs are refused without evaluating an attacker-controlled getter', () => {
  let reads = 0;
  const raw = result();
  const getter = { ...raw, get kind() { reads++; return 'task_result'; } };
  const proxy = new Proxy(raw, { get() { reads++; throw new Error('must not read'); } });
  assert.throws(() => captureTaskFeedback(getter)); assert.throws(() => captureTaskFeedback(proxy));
  const source = { get sourceId() { reads++; return 's'; }, observationId: 'o' };
  assert.throws(() => captureTaskFeedback({ ...raw, sourceRef: source }));
  assert.equal(reads, 0);
});

test('task projections never infer external stimulation from kind, outcome or arrival', () => {
  for (const input of [result('achieved'), result('not-achieved'), result('unknown'), set()]) {
    for (const ageMs of [null, 0, 600000]) {
      const p = project(input, { ...context(input.goal), ageMs })!;
      assert.equal(p.externalStimulus, false);
      p.groups.T15.values.forEach((v, i) => { if (!p.groups.T15.mask[i]) assert.equal(v, 0); });
    }
  }
});
