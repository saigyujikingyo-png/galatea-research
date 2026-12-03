import assert from 'node:assert/strict';
import childProcess from 'node:child_process';
import { mkdirSync, mkdtempSync, writeFileSync } from 'node:fs';
import { syncBuiltinESMExports } from 'node:module';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import test from 'node:test';
import type { TestContext } from 'node:test';
import { createManualLiveChoiceClock } from '../src/passive-time.ts';
import { createPerceptualCycle } from '../src/perceptual-cycle.ts';
import type { PerceptualCycle, PerceptualCycleOptions } from '../src/perceptual-cycle.ts';
import type { NativePerceptualSnapshot } from '../src/perceptual-cycle-port.ts';
import type { ActionValueGoal } from '../src/cognitive-action-value.ts';
import type { TaskFeedbackInput } from '../src/task-feedback-input.ts';
import type { EffectorCommand, SayCommand } from '../src/edge-percept-contract.ts';
import { PerceptualJournal, PerceptualJournalError } from '../src/perceptual-journal.ts';
import { createCp1LocalBindings } from '../src/cp1-local-bindings.ts';
import { createPerceptualDriver } from '../src/perceptual-driver.ts';
import { DECISION_OPTIONS } from '../src/cognitive-decision-codec.ts';
import { cp1BodyFixtureConfig } from './fixtures/cp1-body-config.ts';

const BODY = 'synthetic-task-body', SESSION = 'synthetic-task-session', CLOCK = 'synthetic-task-clock';
const words = { achieved: 'The current goal was observed as achieved.',
  'not-achieved': 'The current goal was observed as not achieved.',
  unknown: 'The observation did not establish whether the current goal was achieved.' } as const;
const goal = (revision = 0, id = 'private-task-id', sign: -1 | 1 = 1): ActionValueGoal => ({ id, revision, values: [sign, .5, .25, .125] });
const set = (observationId = 'private-set-id', g = goal(), previousGoal: { id: string; revision: number } | null = null): TaskFeedbackInput => ({
  schema: 'task-feedback-v1', kind: 'goal_set', sourceRef: { sourceId: 'private-observer-id', observationId }, goal: g, previousGoal,
});
const result = (observationId = 'private-result-id', status: keyof typeof words = 'achieved', g = goal()): TaskFeedbackInput => ({
  schema: 'task-feedback-v1', kind: 'task_result', sourceRef: { sourceId: 'private-observer-id', observationId }, goal: g, status, cause: null,
});
type TaskItem = { task_result: string; received: string; when: string; context_role: string;
  prior_processing?: { state: string } };
type Perception = { now: { task_results?: TaskItem[]; noticed?: unknown }; earlier: TaskItem[] };
const view = (snapshot: NativePerceptualSnapshot): Perception => JSON.parse(snapshot.text) as Perception;
const current = (snapshot: NativePerceptualSnapshot) => view(snapshot).now.task_results ?? [];
const earlier = (snapshot: NativePerceptualSnapshot) => view(snapshot).earlier.filter(item => typeof item.task_result === 'string');
function fixture(t: TestContext, enabled = true) {
  const directory = mkdtempSync(join(tmpdir(), 'task-result-current-context-'));
  writeFileSync(join(directory, 'INDEX.md'), 'Synthetic task observations and original journal/capture. No N, device or media.');
  t.diagnostic('RETAINED_SYNTHETIC_ROOT: ' + directory);
  const clock = createManualLiveChoiceClock(1000), sent: EffectorCommand[] = [];
  const options: PerceptualCycleOptions = { instanceDirectory: directory, journalId: 'task-context',
    body: { body_id: BODY, label: 'Synthetic' }, clock: clock.sample, monotonic: clock.sample,
    observationVersion: 'V2', ...(enabled ? { taskFeedback: true as const } : {}),
    send(command) { sent.push(command); return 'handed_over'; } };
  const owner = createPerceptualCycle(options); t.after(() => owner.close());
  function connect(value = owner, seq = 1) {
    assert.equal(value.receive({ iface: 'edge-perception/0.3', kind: 'link_echo', body_id: BODY, session: SESSION, seq,
      nonce: value.probe().nonce, clocks: { [CLOCK]: 100 } }).outcome, 'ADMITTED');
  }
  return { owner, options, directory, clock, sent, connect };
}
function commit(owner: PerceptualCycle, snapshot = owner.port.capture(), requestId = 'prior-choice') {
  return owner.port.commit({ requestId, snapshot, selectedOption: 'SILENT', action: null, validateBeforeSend: () => true });
}
function hear(owner: PerceptualCycle) {
  assert.equal(owner.receive({ iface: 'edge-perception/0.3', kind: 'observed', sense: 'mic', body_id: BODY, session: SESSION, seq: 2,
    artifact: { asr: 'synthetic' }, label_ns: 'synthetic', calib: { asr: null }, t_start: 100, t_end: 100, clock: CLOCK,
    clock_unc: 0, valid_until: null, stage: 'final', segment: 1, content: 'Synthetic current instruction.', confidence: 1,
    alternatives: [], lang: 'en', affect_other: null, events: [], track_id: null, speaker_hyp: null,
    addressed: { value: 'to_her', confidence: 1 }, retain: 'text', self_output: false, raw_ref: null }).outcome, 'ADMITTED');
}

test('admitted observed outcomes reach current perception without technical identity or invented occurrence time', t => {
  const f = fixture(t); f.owner.observeTaskFeedback!(set());
  for (const status of ['achieved', 'not-achieved', 'unknown'] as const) f.owner.observeTaskFeedback!(result('private-' + status, status));
  f.clock.advanceTo(1020);
  const snapshot = f.owner.port.capture();
  assert.deepEqual(current(snapshot), Object.values(words).map(task_result => ({ task_result, received: 'less than a minute ago',
    when: 'not sure when', context_role: 'new_observation' })));
  assert.equal(view(snapshot).now.noticed, undefined); assert.deepEqual(earlier(snapshot), []);
  for (const token of ['private-', 'sourceRef', 'requestId', 'revision', '.125']) assert.equal(snapshot.text.includes(token), false);
});

test('a captured result and goal stay fixed when later results or a revision arrive', t => {
  const f = fixture(t); f.connect(); f.owner.observeTaskFeedback!(set()); f.owner.observeTaskFeedback!(result());
  const before = f.owner.port.capture(), saved = before.text;
  f.clock.advanceTo(1001); f.owner.observeTaskFeedback!(result('later', 'unknown'));
  assert.equal(before.text, saved); assert.deepEqual(current(before).map(x => x.task_result), [words.achieved]);
  const after = f.owner.port.capture(); assert.deepEqual(current(after).map(x => x.task_result), [words.achieved, words.unknown]);
  f.owner.observeTaskFeedback!(set('revision', goal(1, 'private-task-id', -1), { id: 'private-task-id', revision: 0 }));
  assert.equal(before.text, saved); assert.deepEqual(current(f.owner.port.capture()), []);
  commit(f.owner, before); // its captured cut must not consume the later observation
  assert.deepEqual(current(f.owner.port.capture()), []); // the later result belongs to the previous goal
});

test('a result arriving after the captured cut remains new after that old cut is committed', t => {
  const f = fixture(t); f.connect(); f.owner.observeTaskFeedback!(set()); const before = f.owner.port.capture();
  f.owner.observeTaskFeedback!(result()); commit(f.owner, before);
  assert.deepEqual(current(before), []); assert.deepEqual(earlier(before), []);
  const after = f.owner.port.capture(); assert.deepEqual(current(after).map(x => x.task_result), [words.achieved]);
  assert.deepEqual(earlier(after), []);
});

test('old revision and other task results never complete the captured current goal', t => {
  const f = fixture(t); f.owner.observeTaskFeedback!(set());
  f.owner.observeTaskFeedback!(set('revision', goal(1, 'private-task-id', -1), { id: 'private-task-id', revision: 0 }));
  f.owner.observeTaskFeedback!(result('late-old'));
  assert.deepEqual(current(f.owner.port.capture()), []);
  f.owner.observeTaskFeedback!(result('current-failed', 'not-achieved', goal(1, 'private-task-id', -1)));
  assert.deepEqual(current(f.owner.port.capture()).map(x => x.task_result), [words['not-achieved']]);
  f.owner.observeTaskFeedback!(set('different', goal(0, 'other-private-task'), { id: 'private-task-id', revision: 1 }));
  f.owner.observeTaskFeedback!(result('cross-task'));
  assert.deepEqual(current(f.owner.port.capture()), []); assert.deepEqual(earlier(f.owner.port.capture()), []);
});

test('duplicates retain one source row; only a committed choice moves it from current to earlier', t => {
  const f = fixture(t); f.connect(); f.owner.observeTaskFeedback!(set());
  assert.equal(f.owner.observeTaskFeedback!(result()).outcome, 'ADMITTED');
  assert.equal(f.owner.observeTaskFeedback!(result()).outcome, 'DUPLICATE');
  const first = f.owner.port.capture(); assert.equal(current(first).length, 1);
  assert.equal(current(f.owner.port.capture()).length, 1, 'capture alone does not consume evidence');
  assert.deepEqual(commit(f.owner, first).commands, []);
  const after = f.owner.port.capture(); assert.deepEqual(current(after), []);
  assert.deepEqual(earlier(after), [{ task_result: words.achieved, received: 'just now', when: 'not sure when',
    context_role: 'earlier_context', prior_processing: { state: 'included_in_prior_choice' } }]);
  assert(!after.text.includes('answered')); assert(!after.text.includes('spoken_in_full'));
  assert.equal(f.owner.observeTaskFeedback!(result()).outcome, 'DUPLICATE'); assert.equal(earlier(f.owner.port.capture()).length, 1);
});

test('existing capacities retain the latest complete task observations in original source order', t => {
  const f = fixture(t); f.connect(); f.owner.observeTaskFeedback!(set());
  const statuses: (keyof typeof words)[] = [...Array<keyof typeof words>(12).fill('achieved'), ...Array<keyof typeof words>(5).fill('unknown'), 'not-achieved'];
  statuses.forEach((status, i) => { f.clock.advanceTo(1000 + i * 20); f.owner.observeTaskFeedback!(result('ordered-' + i, status)); });
  const snapshot = f.owner.port.capture();
  assert.deepEqual(current(snapshot).map(x => x.task_result), statuses.slice(-6).map(x => words[x]));
  commit(f.owner, snapshot);
  assert.deepEqual(earlier(f.owner.port.capture()).map(x => x.task_result), statuses.slice(-6).map(x => words[x]),
    'rows omitted by the first current cap were not included in that choice');
  for (let i = 0; i < 6; i++) f.owner.observeTaskFeedback!(result('second-window-' + i));
  commit(f.owner, f.owner.port.capture(), 'second-choice');
  assert.deepEqual(earlier(f.owner.port.capture()).map(x => x.task_result),
    [...statuses.slice(-6).map(x => words[x]), ...Array<string>(6).fill(words.achieved)]);
});

test('cold reopen and a fresh explicit goal set cannot relabel old unprocessed results as new observations', t => {
  const f = fixture(t); f.connect(); f.owner.observeTaskFeedback!(set()); f.owner.observeTaskFeedback!(result()); f.owner.close();
  const cold = createPerceptualCycle(f.options); t.after(() => cold.close()); f.connect(cold, 2);
  assert.deepEqual(current(cold.port.capture()), []); assert.deepEqual(earlier(cold.port.capture()), []);
  assert.equal(cold.observeTaskFeedback!(set('fresh-set')).outcome, 'ADMITTED');
  assert.deepEqual(current(cold.port.capture()), []); assert.deepEqual(earlier(cold.port.capture()), []);
  cold.observeTaskFeedback!(result('fresh-result', 'unknown'));
  assert.deepEqual(current(cold.port.capture()).map(x => x.task_result), [words.unknown]);
});

test('dispatch and complete playback are not observed task success', t => {
  const f = fixture(t); f.connect(); f.owner.observeTaskFeedback!(set());
  f.owner.port.commit({ requestId: 'spoken', snapshot: f.owner.port.capture(), selectedOption: 'SPEAK',
    action: { kind: 'output', option: 'SPEAK', utterance: { mode: 'SAY', say: 'synthetic answer' } }, validateBeforeSend: () => true });
  const command = f.sent[0] as SayCommand;
  assert.equal(f.owner.receive({ iface: 'edge-perception/0.3', kind: 'playback', body_id: BODY, session: SESSION, seq: 2,
    action: command.action, nonce: command.nonce, played_units: 16, total_units: 16, complete: true,
    interrupted_by: null, t_start: 100, t_end: 100, clock: CLOCK }).outcome, 'ADMITTED');
  const snapshot = f.owner.port.capture(); assert.deepEqual(current(snapshot), []); assert.deepEqual(earlier(snapshot), []);
});

test('COMMIT_UNKNOWN cannot publish task semantics through a live or reopened capture', t => {
  const f = fixture(t); f.owner.observeTaskFeedback!(set());
  const original = PerceptualJournal.prototype.transaction;
  const patch = t.mock.method(PerceptualJournal.prototype, 'transaction', function<T>(this: PerceptualJournal, apply: () => T): T {
    original.call(this, apply); throw new PerceptualJournalError('COMMIT_UNKNOWN');
  });
  try { assert.throws(() => f.owner.observeTaskFeedback!(result()), /COMMIT_UNKNOWN/); }
  finally { patch.mock.restore(); }
  assert.throws(() => f.owner.port.capture(), /PERCEPTUAL_CLOSED/); f.owner.close();
  const cold = createPerceptualCycle(f.options); t.after(() => cold.close());
  assert.deepEqual(current(cold.port.capture()), []);
  cold.observeTaskFeedback!(set('fresh-after-unknown'));
  assert.deepEqual(current(cold.port.capture()), []); assert.deepEqual(earlier(cold.port.capture()), []);
});

test('without task opt-in the original captured perception bytes are unchanged', t => {
  const f = fixture(t, false); f.connect(); hear(f.owner);
  assert.equal(f.owner.observeTaskFeedback, undefined);
  assert.equal(f.owner.port.capture().text, '{"now":{"heard":[{"when":"just now","heard":"Synthetic current instruction.","confidence":1,"addressed":"to_you","addressed_confidence":1,"via":"Synthetic mic","context_role":"new_observation"}]},"earlier":[]}');
});

test('original CP1 Host delivers task results to scripted Raw and keeps a processed result in earlier', { timeout: 15000 }, async t => {
  const root = mkdtempSync(join(tmpdir(), 'cp1-task-result-context-')), runDirectory = join(root, 'run'); mkdirSync(runDirectory);
  writeFileSync(join(root, 'INDEX.md'), 'Original CP1/Host/Store with scripted Raw and synthetic token-count stub. No real N, tokenizer process, device or media.');
  t.diagnostic('RETAINED_SYNTHETIC_ROOT: ' + root);
  const { body: _body, ...base } = cp1BodyFixtureConfig(root, runDirectory);
  const requests: Array<{ messages: { role: string; content: string }[] }> = [], results: unknown[] = [], errors: unknown[] = [];
  const counter = t.mock.method(childProcess, 'spawnSync', ((_command: unknown, _args: unknown, options: { input: string }) => {
    const input = JSON.parse(options.input) as { messages: unknown[]; messagesSha256: string };
    const stdout = JSON.stringify({ tokens: input.messages.length, messagesSha256: input.messagesSha256 });
    return { pid: 0, output: [null, stdout, ''], stdout, stderr: '', status: 0, signal: null };
  }) as typeof childProcess.spawnSync); syncBuiltinESMExports();
  const originalFetch = globalThis.fetch;
  globalThis.fetch = async (_url, init) => {
    requests.push(JSON.parse(String(init?.body)) as typeof requests[number]);
    return new Response(JSON.stringify({ choices: [{ index: 0, finish_reason: 'stop', message: { role: 'assistant', content: JSON.stringify({
      version: 5, z: Object.fromEntries(DECISION_OPTIONS.map(option => [option, option === 'SILENT' ? 4 : -4])), payloads: {} }) } }] }),
    { headers: { 'content-type': 'application/json' } });
  };
  const bindings = createCp1LocalBindings({ ...base, perception: { journalId: base.perception.journalId, body: base.perception.body, taskFeedback: true } },
    { send() { throw new Error('UNEXPECTED_PHYSICAL_COMMAND'); } });
  const driver = createPerceptualDriver(bindings, { onResult: (_id, value) => results.push(value), onError: error => errors.push(String(error)) });
  t.after(async () => {
    try { await driver.close(); } finally {
      globalThis.fetch = originalFetch; counter.mock.restore(); syncBuiltinESMExports();
      writeFileSync(join(root, 'synthetic-evidence.json'), JSON.stringify({ scope: 'SCRIPTED_HOST_CONTEXT_NOT_N_QUALITY', requests, results, errors }, null, 2));
    }
  });
  driver.observeTaskFeedback!(set()); driver.observeTaskFeedback!(result());
  let seq = 0;
  const common = () => ({ iface: 'edge-perception/0.3', body_id: base.perception.body.body_id, session: 'synthetic-session', seq: ++seq });
  assert.equal(driver.receive({ ...common(), kind: 'link_echo', nonce: driver.probe().nonce, clocks: { 'synthetic-clock': 100 } }).outcome, 'ADMITTED');
  async function consider(content: string) {
    assert.equal(driver.receive({ ...common(), kind: 'observed', sense: 'mic', artifact: { asr: 'synthetic' }, label_ns: 'synthetic', calib: { asr: null },
      t_start: 100, t_end: 100, clock: 'synthetic-clock', clock_unc: 0, valid_until: null, stage: 'final', segment: seq,
      content, confidence: 1, alternatives: [], lang: 'en', affect_other: null, events: [], track_id: null, speaker_hyp: null,
      addressed: { value: 'to_her', confidence: 1 }, retain: 'text', self_output: false, raw_ref: null }).outcome, 'ADMITTED');
    await driver.idle();
  }
  await consider('Consider the current observation.'); await consider('Consider this later instruction.');
  assert.deepEqual(errors, []); assert.equal(results.length, 2); assert.equal(requests.length, 2);
  function perception(index: number): Perception {
    const found = requests[index]!.messages.flatMap(message => {
      try { const value = JSON.parse(message.content) as Perception; return value && value.now && Array.isArray(value.earlier) ? [value] : []; }
      catch { return []; }
    });
    assert.equal(found.length, 1); return found[0]!;
  }
  assert.deepEqual(perception(0).now.task_results?.map(x => x.task_result), [words.achieved]);
  assert.equal(perception(1).now.task_results, undefined);
  const prior = perception(1).earlier.filter(item => typeof item.task_result === 'string');
  assert.equal(prior.length, 1); assert.equal(prior[0]!.task_result, words.achieved);
  assert.equal(prior[0]!.context_role, 'earlier_context');
  assert.deepEqual(prior[0]!.prior_processing, { state: 'included_in_prior_choice' });
  assert.equal(JSON.stringify(requests).includes('private-'), false);
});
