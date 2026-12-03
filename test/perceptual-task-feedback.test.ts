import assert from 'node:assert/strict';
import { mkdtempSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import test from 'node:test';
import type { TestContext } from 'node:test';
import { createManualLiveChoiceClock } from '../src/passive-time.ts';
import { createPerceptualCycle, consumeNativePerceptualAffect } from '../src/perceptual-cycle.ts';
import type { PerceptualCycle, PerceptualCycleOptions } from '../src/perceptual-cycle.ts';
import type { NativePerceptualSnapshot } from '../src/perceptual-cycle-port.ts';
import type { ActionValueGoal } from '../src/cognitive-action-value.ts';
import type { TaskFeedbackInput, TaskFeedbackProjection } from '../src/task-feedback-input.ts';
import { PerceptualJournal, PerceptualJournalError } from '../src/perceptual-journal.ts';
import type { EffectorCommand, SayCommand } from '../src/edge-percept-contract.ts';

const BODY = 'synthetic-task-body', SESSION = 'synthetic-task-session', CLOCK = 'synthetic-task-clock';
const goal = (revision = 0, id = 'task-a', sign: -1 | 1 = 1): ActionValueGoal => ({ id, revision, values: [sign, .5, .25, .125] });
const set = (observationId = 'set-0', g = goal(), previousGoal: { id: string; revision: number } | null = null): TaskFeedbackInput => ({
  schema: 'task-feedback-v1', kind: 'goal_set', sourceRef: { sourceId: 'task-observer', observationId }, goal: g, previousGoal,
});
const result = (observationId = 'result-0', status: 'achieved' | 'not-achieved' | 'unknown' = 'achieved', g = goal(),
  cause: { requestId: string; actionId: string | null; option: 'SILENT' | 'SPEAK' | null } | null = null): TaskFeedbackInput => ({
  schema: 'task-feedback-v1', kind: 'task_result', sourceRef: { sourceId: 'task-observer', observationId }, goal: g, status, cause,
});
function fixture(t: TestContext, enabled = true) {
  const directory = mkdtempSync(join(tmpdir(), 'perceptual-task-feedback-'));
  t.diagnostic('RETAINED_SYNTHETIC_ROOT: ' + directory);
  let samples = 0;
  const clock = createManualLiveChoiceClock(1000, () => { samples++; });
  const sent: EffectorCommand[] = [];
  const options: PerceptualCycleOptions = { instanceDirectory: directory, journalId: 'task-feedback',
    body: { body_id: BODY, label: 'Synthetic' }, clock: clock.sample, monotonic: clock.sample,
    observationVersion: 'V2', affectNetwork: 'n2', ...(enabled ? { taskFeedback: true as const } : {}),
    send(command) { sent.push(command); return 'handed_over'; } };
  const owner = createPerceptualCycle(options); t.after(() => owner.close());
  function connect(value = owner, seq = 1) {
    assert.equal(value.receive({ iface: 'edge-perception/0.3', kind: 'link_echo', body_id: BODY, session: SESSION, seq,
      nonce: value.probe().nonce, clocks: { [CLOCK]: 100 } }).outcome, 'ADMITTED');
  }
  return { owner, options, directory, clock, sent, connect, samples: () => samples };
}
function take(owner: PerceptualCycle, snapshot: NativePerceptualSnapshot = owner.port.capture(), enabled = true) {
  const got = consumeNativePerceptualAffect(owner.port, snapshot, 'source-sample-v1', enabled ? 'observed-task-v1' : undefined);
  assert(got !== null && got.n2Events !== undefined && !got.overflow);
  return { ...got, task: got.n2Events.filter((e): e is TaskFeedbackProjection => 'groups' in e && 'T15' in e.groups) };
}
function commit(owner: PerceptualCycle, requestId: string, speaking = false) {
  return owner.port.commit({ requestId, snapshot: owner.port.capture(), selectedOption: speaking ? 'SPEAK' : 'SILENT',
    action: speaking ? { kind: 'output', option: 'SPEAK', utterance: { mode: 'SAY', say: 'synthetic answer' } } : null,
    validateBeforeSend: () => true });
}

test('the original capture cut admits task feedback once and excludes later observations', t => {
  const f = fixture(t); f.connect();
  assert.equal(f.owner.observeTaskFeedback!(set()).outcome, 'ADMITTED');
  const before = f.owner.port.capture();
  f.clock.advanceTo(1001);
  const observed = f.owner.observeTaskFeedback!(result());
  assert.equal(observed.record.arrivalMs, 1001000); assert.equal(observed.record.ageMs, null);
  const after = f.owner.port.capture(), first = take(f.owner, before), second = take(f.owner, after);
  assert.equal(first.task.length, 1); assert.deepEqual(first.task[0]!.groups.T15.values.slice(0, 3), [0, 1, 0]);
  assert.equal(second.task.length, 1); assert.deepEqual(second.task[0]!.groups.T15.values.slice(0, 4), [1, 0, 1, 1]);
  assert.equal(second.task[0]!.externalStimulus, false);
  assert.equal(take(f.owner, after).task.length, 0); assert.equal(f.sent.length, 0);
  for (const text of [before.text, after.text]) {
    assert.equal(text.includes('task-observer'), false);
    assert.equal(JSON.parse(text).now.noticed, undefined);
  }
  assert.equal(before.text.includes('achieved'), false);
  assert.deepEqual(JSON.parse(after.text).now.task_results.map((item: { task_result: string }) => item.task_result),
    ['The current goal was observed as achieved.']);
});

test('a Core-owned goal may precede the first body echo without acquiring an edge clock identity', t => {
  const f = fixture(t); f.owner.observeTaskFeedback!(set()); f.connect();
  assert.equal(take(f.owner).task.length, 1);
});

test('stable observer duplicates do not sample time or republish, and changed payload conflicts', t => {
  const f = fixture(t); f.connect(); f.owner.observeTaskFeedback!(set()); take(f.owner);
  const first = f.owner.observeTaskFeedback!(result()), samples = f.samples();
  f.clock.advanceTo(1002);
  const duplicate = f.owner.observeTaskFeedback!(result());
  assert.equal(duplicate.outcome, 'DUPLICATE'); assert.deepEqual(duplicate.record, first.record); assert.equal(f.samples(), samples);
  assert.throws(() => f.owner.observeTaskFeedback!(result('result-0', 'not-achieved')), /TASK_FEEDBACK_CONFLICT/);
  assert.equal(take(f.owner).task.length, 1); assert.equal(take(f.owner).task.length, 0);
});

test('old-revision feedback keeps old goal values; cross-task evidence never becomes the current task input', t => {
  const f = fixture(t); f.connect(); f.owner.observeTaskFeedback!(set()); take(f.owner);
  f.owner.observeTaskFeedback!(set('set-1', goal(1, 'task-a', -1), { id: 'task-a', revision: 0 })); take(f.owner);
  f.owner.observeTaskFeedback!(result('old-result'));
  const late = take(f.owner).task[0]!.groups.T15;
  assert.equal(late.values[3], 0); assert.deepEqual(late.values.slice(11), [1, .5, .25, .125]);
  f.owner.observeTaskFeedback!(set('set-b', goal(0, 'task-b'), { id: 'task-a', revision: 1 })); take(f.owner);
  assert.equal(f.owner.observeTaskFeedback!(result('other-task')).networkInput, 'NOT_CURRENT');
  assert.equal(take(f.owner).task.length, 0);
  assert.throws(() => f.owner.observeTaskFeedback!(result('unseen', 'achieved', goal(7))), /TASK_GOAL_UNSEEN/);
  assert.throws(() => f.owner.observeTaskFeedback!(set('rewrite', goal(0, 'task-a', -1), { id: 'task-b', revision: 0 })), /TASK_GOAL_CONFLICT/);
  assert.throws(() => f.owner.observeTaskFeedback!(set('bad-parent', goal(1, 'task-b'), { id: 'task-a', revision: 1 })), /TASK_PREVIOUS_GOAL/);
  assert.equal(f.owner.currentTaskGoal!()!.id, 'task-b');
});

test('task success is explicit observer evidence, never synthesized from dispatch or playback', t => {
  const f = fixture(t); f.connect(); f.owner.observeTaskFeedback!(set()); take(f.owner);
  commit(f.owner, 'spoken', true);
  const command = f.sent[0] as SayCommand;
  assert.equal(take(f.owner).task.length, 0); // handing a SAY to the device is not achievement
  assert.equal(f.owner.receive({ iface: 'edge-perception/0.3', kind: 'playback', body_id: BODY, session: SESSION, seq: 2,
    action: command.action, nonce: command.nonce, played_units: 16, total_units: 16, complete: true,
    interrupted_by: null, t_start: 100, t_end: 100, clock: CLOCK }).outcome, 'ADMITTED');
  assert.equal(take(f.owner).task.length, 0); // physical completion still is not a semantic task result
  assert.throws(() => f.owner.observeTaskFeedback!(result('bad-request', 'achieved', goal(),
    { requestId: 'invented', actionId: null, option: 'SPEAK' })), /TASK_CAUSE/);
  assert.throws(() => f.owner.observeTaskFeedback!(result('bad-action', 'achieved', goal(),
    { requestId: 'spoken', actionId: 'invented', option: 'SPEAK' })), /TASK_CAUSE/);
  f.owner.observeTaskFeedback!(result('observed-unknown', 'unknown', goal(),
    { requestId: 'spoken', actionId: command.action, option: 'SPEAK' }));
  const unknown = take(f.owner).task[0]!.groups.T15;
  assert.equal(unknown.mask[2], false); assert.equal(unknown.values[2], 0);
});

test('actual SILENT commit supports an attributed task result without inventing a physical action', t => {
  const f = fixture(t); f.connect(); f.owner.observeTaskFeedback!(set()); take(f.owner);
  const quiet = commit(f.owner, 'quiet'); assert.deepEqual(quiet.commands, []);
  f.owner.observeTaskFeedback!(result('silent-result', 'achieved', goal(), { requestId: 'quiet', actionId: null, option: 'SILENT' }));
  assert.deepEqual(take(f.owner).task[0]!.groups.T15.values.slice(4, 11), [0, 0, 0, 0, 0, 0, 1]);
  assert.throws(() => f.owner.observeTaskFeedback!(result('wrong-option', 'achieved', goal(),
    { requestId: 'quiet', actionId: null, option: 'SPEAK' })), /TASK_CAUSE/);
  assert.equal(f.sent.length, 0);
});

test('old opt-in-free owners expose no feedback method and old network reads receive no T15', t => {
  const legacy = fixture(t, false); legacy.connect();
  assert.equal(legacy.owner.observeTaskFeedback, undefined); assert.equal(legacy.owner.currentTaskGoal, undefined);
  assert.equal(consumeNativePerceptualAffect(legacy.owner.port, legacy.owner.port.capture(), undefined, 'observed-task-v1'), null);
  const f = fixture(t); f.connect(); f.owner.observeTaskFeedback!(set());
  assert.equal(take(f.owner, f.owner.port.capture(), false).n2Events!.length, 0);
  assert.equal(take(f.owner).task.length, 0); // no later reinterpretation of an already consumed cut
});

test('cold reopen retains original observation deduplication but no active goal or neural replay', t => {
  const f = fixture(t); f.connect(); f.owner.observeTaskFeedback!(set()); f.owner.observeTaskFeedback!(result());
  f.owner.close();
  const cold = createPerceptualCycle(f.options); t.after(() => cold.close()); f.connect(cold, 2);
  assert.equal(cold.currentTaskGoal!(), null); assert.equal(take(cold).task.length, 0);
  assert.equal(cold.observeTaskFeedback!(result()).outcome, 'DUPLICATE'); assert.equal(take(cold).task.length, 0);
  assert.throws(() => cold.observeTaskFeedback!(result('fresh-result')), /TASK_GOAL_REQUIRED/);
  assert.equal(cold.observeTaskFeedback!(set('fresh-set')).outcome, 'ADMITTED');
  assert.equal(take(cold).task.length, 1); assert.equal(cold.currentTaskGoal!()!.revision, 0);
});

test('COMMIT_UNKNOWN records remain evidence and never publish neural input or silently restore a live goal', t => {
  const f = fixture(t); f.connect();
  const original = PerceptualJournal.prototype.transaction;
  const patched = t.mock.method(PerceptualJournal.prototype, 'transaction', function<T>(this: PerceptualJournal, apply: () => T): T {
    original.call(this, apply); throw new PerceptualJournalError('COMMIT_UNKNOWN');
  });
  try { assert.throws(() => f.owner.observeTaskFeedback!(set()), /COMMIT_UNKNOWN/); }
  finally { patched.mock.restore(); f.owner.close(); }
  const cold = createPerceptualCycle(f.options); t.after(() => cold.close()); f.connect(cold, 2);
  assert.equal(cold.currentTaskGoal!(), null); assert.equal(cold.observeTaskFeedback!(set()).outcome, 'DUPLICATE');
  assert.equal(take(cold).task.length, 0); assert.equal(f.sent.length, 0);
});


test('a late cause belongs to the goal captured for that original decision, not a later revision', t => {
  const f = fixture(t); f.connect(); f.owner.observeTaskFeedback!(set());
  const captured = f.owner.port.capture();
  f.owner.observeTaskFeedback!(set('new-goal', goal(1, 'task-a', -1), { id: 'task-a', revision: 0 }));
  f.owner.port.commit({ requestId: 'prior-decision', snapshot: captured, action: null, selectedOption: 'SILENT', validateBeforeSend: () => true });
  const cause = { requestId: 'prior-decision', actionId: null, option: 'SILENT' as const };
  assert.throws(() => f.owner.observeTaskFeedback!(result('misattributed', 'achieved', goal(1, 'task-a', -1), cause)), /TASK_CAUSE/);
  const actual = f.owner.observeTaskFeedback!(result('old-cause', 'achieved', goal(), cause));
  assert.equal(actual.record.feedback.goal.revision, 0);
  const event = take(f.owner).task.at(-1)!.groups.T15;
  assert.equal(event.values[3], 0); assert.deepEqual(event.values.slice(11), [1, .5, .25, .125]);
});
