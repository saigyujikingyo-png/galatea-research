import assert from 'node:assert/strict';
import { test, type TestContext } from 'node:test';
import { nativeKey } from '../research/sleep-work/fixture.ts';
import { openSyntheticSleepWork } from '../research/sleep-work/planner.ts';
import { CoreError } from '../src/validation.ts';

function setup(context: TestContext) {
  const work = openSyntheticSleepWork();
  context.after(work.close);
  return work;
}
const code = (expected: string) => (error: unknown) => error instanceof CoreError && error.code === expected;

test('the fixed night explains every inclusion, exclusion and duplicate without emitting bodies', context => {
  const work = setup(context);
  const report = work.bindPlan()();
  assert.deepEqual(report.decisions.map(({ episode, reason }) => [episode, reason]), [
    ['meter-reading', 'OBSERVED_TOOL_RESULT'], ['meter-reading', 'ATTRIBUTED_REPLY'], ['visitor-reply', 'ATTRIBUTED_REPLY'],
    ['contact-use-only', 'PURPOSE_NOT_ALLOWED'], ['unlicensed-reply', 'RIGHTS_NOT_CLEARED'],
    ['expired-reading', 'RETENTION_EXPIRED'], ['withdrawn-reading', 'STALE_SOURCE'],
    ['standalone-expression', 'SELF_EXPRESSION_ONLY'], ['unpulled-cue', 'UNPULLED_CUE_ONLY'],
    ['dream-fragment', 'DREAM_NOT_OBSERVED'], ['unsettled-action', 'OUTCOME_UNKNOWN'],
    ['misbound-result', 'SOURCE_BINDING_CHANGED'], ['missing-result', 'MISSING_SOURCE'],
    ['predicted-result', 'RESULT_NOT_OBSERVED'], ['draft-not-issued', 'ACTION_NOT_OBSERVED'],
    ['unattributed-reply', 'REPLY_NOT_ATTRIBUTED'], ['meter-reading', 'DUPLICATE_SOURCE_PAIR'],
  ]);
  assert.equal(report.stage, 'PLAN_ONLY');
  assert.equal(report.rulesVersion, 'synthetic-action-outcome-v1');
  assert.deepEqual(report.candidates.map(({ episode, basis }) => [episode, basis]), [
    ['meter-reading', 'OBSERVED_TOOL_RESULT'], ['meter-reading', 'ATTRIBUTED_REPLY'], ['visitor-reply', 'ATTRIBUTED_REPLY'],
  ]);
  const [reading, witness] = report.candidates;
  assert.ok(reading && witness);
  assert.deepEqual(reading.action, witness.action);
  assert.notDeepEqual(reading.outcome, witness.outcome);
  const { store, scope } = work.fixture;
  const ticket = store.beginRun(scope);
  for (const candidate of report.candidates) {
    assert.deepEqual(candidate.action, store.selectedEventForRun(ticket, nativeKey(candidate.episode, 'action'))?.ref);
    assert.deepEqual(candidate.outcome, store.selectedEventForRun(ticket, nativeKey(candidate.episode, candidate.basis === 'OBSERVED_TOOL_RESULT' ? 'tool' : 'reply'))?.ref);
  }
  assert.doesNotMatch(JSON.stringify(report), /SYNTHETIC BODY|selectedText|speakerId|fixture gauge/);
});

test('repeated planning is read-only; policy and material exclusions precede source lookup', context => {
  const work = setup(context);
  const { store } = work.fixture;
  const lookups = context.mock.method(store, 'selectedEventForRun');
  const before = store.snapshot();
  const plan = work.bindPlan(), first = plan();
  assert.deepEqual([first.added, first.removed], [3, 0]);
  for (let pass = 0; pass < 2; pass++) assert.deepEqual(plan(), { ...first, added: 0 });
  assert.deepEqual(store.snapshot(), before);
  for (const call of lookups.mock.calls) assert.ok(![
    'contact-use-only', 'unlicensed-reply', 'expired-reading', 'unpulled-cue', 'dream-fragment', 'standalone-expression', 'unsettled-action',
  ].includes(call.arguments[1].eventKey));
  assert.ok(!lookups.mock.calls.some(call => call.arguments[1].eventKey === 'draft-not-issued' && call.arguments[1].source === nativeKey('draft-not-issued', 'tool').source));
});

test('rebinding the same night never counts the same source pairs as new products', context => {
  const work = setup(context);
  const originalBinding = work.bindPlan(), alternateBinding = work.bindPlan();
  const first = originalBinding();
  for (const plan of [alternateBinding, work.bindPlan(), originalBinding]) assert.deepEqual(plan(), { ...first, added: 0 });
});

test('retention ends at the exact boundary; the old candidate is not returned even as a duplicate', context => {
  const work = setup(context), plan = work.bindPlan();
  const original = plan();
  work.fixture.advance(1_999);
  assert.deepEqual(plan(), { ...original, added: 0 });
  work.fixture.advance(1);
  const expired = plan();
  assert.deepEqual(expired.candidates.map(candidate => candidate.episode), ['visitor-reply']);
  assert.deepEqual([expired.added, expired.removed], [0, 2]);
  assert.deepEqual(expired.decisions.filter(row => row.episode === 'meter-reading').map(row => row.reason), Array(3).fill('RETENTION_EXPIRED'));
  assert.deepEqual(plan(), { ...expired, removed: 0 });
});

test('revoking an outcome fences the existing plan; an explicit fresh run cannot admit the withdrawn pair', context => {
  const work = setup(context), plan = work.bindPlan();
  const { store, scope } = work.fixture;
  const meter = plan().candidates.find(candidate => candidate.basis === 'OBSERVED_TOOL_RESULT')!;
  store.revoke(scope, meter.outcome);
  assert.throws(plan, code('STALE_RUN'));
  const fresh = work.bindPlan()();
  assert.deepEqual(fresh.candidates.map(candidate => [candidate.episode, candidate.basis]), [
    ['meter-reading', 'ATTRIBUTED_REPLY'], ['visitor-reply', 'ATTRIBUTED_REPLY'],
  ]);
  assert.deepEqual([fresh.added, fresh.removed], [0, 1]);
  assert.deepEqual(fresh.decisions.filter(row => row.episode === 'meter-reading').map(row => row.reason), ['STALE_SOURCE', 'ATTRIBUTED_REPLY', 'STALE_SOURCE']);
});

test('correcting an action under the same native key never re-labels its old frozen episode', context => {
  const work = setup(context), plan = work.bindPlan();
  const { store, scope } = work.fixture;
  const reply = plan().candidates.find(candidate => candidate.episode === 'visitor-reply')!;
  const next = store.reviseEvent(scope, reply.action, { speakerId: 'fixture-assistant', speakerRole: 'assistant',
    mode: 'observation', occurredAt: 10_000, selectedText: 'SYNTHETIC BODY: a different action' });
  assert.equal(next.id, reply.action.id);
  assert.equal(next.revision, reply.action.revision + 1);
  assert.throws(plan, code('STALE_RUN'));
  const fresh = work.bindPlan()();
  assert.deepEqual(fresh.candidates.map(candidate => [candidate.episode, candidate.basis]), [
    ['meter-reading', 'OBSERVED_TOOL_RESULT'], ['meter-reading', 'ATTRIBUTED_REPLY'],
  ]);
  assert.deepEqual([fresh.added, fresh.removed], [0, 1]);
  assert.equal(fresh.decisions.find(row => row.episode === 'visitor-reply')?.reason, 'SOURCE_BINDING_CHANGED');
});

test('a result-only revision change disqualifies the old pair without dropping the other result of the same action', context => {
  const work = setup(context), plan = work.bindPlan();
  const { store, scope } = work.fixture;
  const reading = plan().candidates.find(candidate => candidate.basis === 'OBSERVED_TOOL_RESULT')!;
  const corrected = store.reviseEvent(scope, reading.outcome, { speakerId: 'fixture-sensor', speakerRole: 'sensor',
    mode: 'observation', occurredAt: 10_000, selectedText: 'SYNTHETIC BODY: a corrected meter reading' });
  assert.deepEqual(corrected, { id: reading.outcome.id, revision: reading.outcome.revision + 1 });
  assert.throws(plan, code('STALE_RUN'));
  const fresh = work.bindPlan()();
  assert.deepEqual(fresh.decisions.filter(row => row.episode === 'meter-reading').map(row => row.reason), [
    'SOURCE_BINDING_CHANGED', 'ATTRIBUTED_REPLY', 'SOURCE_BINDING_CHANGED',
  ]);
  assert.deepEqual(fresh.candidates.map(candidate => candidate.basis), ['ATTRIBUTED_REPLY', 'ATTRIBUTED_REPLY']);
  assert.deepEqual([fresh.added, fresh.removed], [0, 1]);
});

test('learning denial reads no source; later regrant does not revive the original consent epoch', context => {
  const work = setup(context), plan = work.bindPlan();
  const { store, scope } = work.fixture;
  plan();
  const lookups = context.mock.method(store, 'selectedEventForRun');
  const denied = store.setLearningConsent(scope, false);
  assert.throws(plan, code('STALE_CONSENT'));
  assert.throws(work.bindPlan, code('LEARNING_NOT_ALLOWED'));
  store.setLearningConsent(denied, true);
  assert.throws(work.bindPlan, code('STALE_CONSENT'));
  assert.equal(lookups.mock.callCount(), 0);
});

test('an unexpected source read failure returns no partial plan and does not consume its additions', context => {
  const work = setup(context), plan = work.bindPlan();
  const { store } = work.fixture;
  const lookup = store.selectedEventForRun.bind(store);
  const failure = context.mock.method(store, 'selectedEventForRun', (...args: Parameters<typeof lookup>) => {
    if (args[1].eventKey === 'visitor-reply') throw new Error('FIXTURE_READ_FAILURE');
    return lookup(...args);
  });
  assert.throws(plan, /FIXTURE_READ_FAILURE/);
  failure.mock.restore();
  assert.equal(plan().added, 3);
  assert.equal(plan().added, 0);
});
