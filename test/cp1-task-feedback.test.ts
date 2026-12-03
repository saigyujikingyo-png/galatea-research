import assert from 'node:assert/strict';
import childProcess from 'node:child_process';
import { syncBuiltinESMExports } from 'node:module';
import { createHash } from 'node:crypto';
import { existsSync, mkdirSync, mkdtempSync, readFileSync, readdirSync, writeFileSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import test from 'node:test';
import type { TestContext } from 'node:test';
import { cp1BodyFixtureConfig } from './fixtures/cp1-body-config.ts';
import { createCp1LocalBindings } from '../src/cp1-local-bindings.ts';
import type { Cp1LocalBindingsConfig } from '../src/cp1-local-bindings.ts';
import { createPerceptualDriver } from '../src/perceptual-driver.ts';
import { consumeNativePerceptualAffect } from '../src/perceptual-cycle.ts';
import { liveNetworkN2TensorLayout, LIVE_NETWORK_N2_FORMAT } from '../src/affect-live-network-n2.ts';
import type { LiveNetworkN2Shape } from '../src/affect-live-network-n2.ts';
import { DECISION_OPTIONS } from '../src/cognitive-decision-codec.ts';
import type { EffectorCommand, SayCommand } from '../src/edge-percept-contract.ts';
import type { TaskFeedbackInput, TaskFeedbackProjection } from '../src/task-feedback-input.ts';

// Original CP1/driver/Host/committed action and original T15 projection. Only the
// model/counter and explicit task observer are synthetic; no actual task quality claim.
const GOAL = { id: 'synthetic-dispatch', revision: 0, values: [1, .5, .25, .125] as const };
const set: TaskFeedbackInput = { schema: 'task-feedback-v1', kind: 'goal_set',
  sourceRef: { sourceId: 'controlled-task-observer', observationId: 'goal-0' }, goal: GOAL, previousGoal: null };
function paths(t: TestContext) {
  const root = mkdtempSync(join(tmpdir(), 'cp1-task-feedback-')), runDirectory = join(root, 'run'); mkdirSync(runDirectory);
  writeFileSync(join(root, 'INDEX.json'), JSON.stringify({ synthetic: true, model: false, device: false }));
  t.diagnostic('RETAINED: ' + root);
  const { body: _body, ...base } = cp1BodyFixtureConfig(root, runDirectory);
  const config: Cp1LocalBindingsConfig = { ...base, perception: { journalId: base.perception.journalId, body: base.perception.body } };
  return { root, runDirectory, config };
}
function setup(t: TestContext, configure: (c: Cp1LocalBindingsConfig, root: string) => Cp1LocalBindingsConfig = c => c) {
  const f = paths(t), wires: unknown[] = [], commands: EffectorCommand[] = [], results: { requestId: string; option: string | null }[] = [];
  const counter = t.mock.method(childProcess, 'spawnSync', ((_command: unknown, _args: unknown, options: any) => {
    const input = JSON.parse(options.input), stdout = JSON.stringify({ tokens: input.messages.length, messagesSha256: input.messagesSha256 });
    return { pid: 0, output: [null, stdout, ''], stdout, stderr: '', status: 0, signal: null };
  }) as typeof childProcess.spawnSync); syncBuiltinESMExports();
  const oldFetch = globalThis.fetch;
  globalThis.fetch = async (_url, init) => { wires.push(JSON.parse(init!.body as string));
    return new Response(JSON.stringify({ choices: [{ index: 0, finish_reason: 'stop', message: { role: 'assistant', content: JSON.stringify({ version: 5,
      z: Object.fromEntries(DECISION_OPTIONS.map(option => [option, option === 'SPEAK' ? 4 : -4])),
      payloads: { SPEAK: { mode: 'SAY', say: 'The synthetic parcel goes to bay 4.' } } }) } }] }), { headers: { 'content-type': 'application/json' } }); };
  const config = configure(f.config, f.root);
  const bindings = createCp1LocalBindings(config, { send(command) { commands.push(command); return 'handed_over'; } });
  const driver = createPerceptualDriver(bindings, { onResult(requestId, result) { results.push({ requestId, option: result.kind === 'SELECTED' ? result.option : null }); } });
  t.after(async () => { await driver.close(); globalThis.fetch = oldFetch; counter.mock.restore(); syncBuiltinESMExports(); });
  let seq = 0;
  const common = () => ({ iface: 'edge-perception/0.3', body_id: config.perception.body.body_id, session: 'synthetic-session', seq: ++seq });
  const connect = () => driver.receive({ ...common(), kind: 'link_echo', nonce: driver.probe().nonce, clocks: { 'synthetic-clock': 100 } });
  const hear = () => driver.receive({ ...common(), kind: 'observed', sense: 'mic', artifact: { asr: 'synthetic' }, label_ns: 'synthetic', calib: { asr: null },
    t_start: 100, t_end: 100, clock: 'synthetic-clock', clock_unc: 0, valid_until: null, stage: 'final', segment: seq,
    content: 'Please route synthetic parcel P4.', confidence: 1, alternatives: [], lang: 'en', affect_other: null, events: [], track_id: null,
    speaker_hyp: null, addressed: { value: 'to_her', confidence: 1 }, retain: 'text', self_output: false, raw_ref: null });
  const take = () => { const read = consumeNativePerceptualAffect(bindings.perception.port, bindings.perception.port.capture(), undefined, 'observed-task-v1');
    assert(read !== null && read.n2Events !== undefined); return read.n2Events.filter((e): e is TaskFeedbackProjection => 'groups' in e && 'T15' in e.groups).map(e => e.groups.T15); };
  const logs = () => readdirSync(f.runDirectory).filter(n => n.startsWith('cp1-observations-')).flatMap(n => readFileSync(join(f.runDirectory, n), 'utf8').trim().split('\n').map(x => JSON.parse(x)));
  return { ...f, config, bindings, driver, commands, results, wires, connect, hear, take, logs };
}
function artifact(root: string, profile: boolean, corrupt = false) {
  const shape: LiveNetworkN2Shape = { hidden: 1, projection: 1, layers: 1, gainMode: 'fixed', ...(profile ? { taskFeedbackProfile: 'observed-task-v1' } : {}) };
  const layout = liveNetworkN2TensorLayout(shape), bytes = Buffer.alloc(4 * layout.reduce((n, item) => n + item.length, 0));
  for (const item of layout) if (item.name.endsWith('.tauMs')) for (let i = 0; i < item.length; i++) bytes.writeFloatLE(60000, 4 * (item.offset + i));
  const weightsSha256 = createHash('sha256').update(bytes).digest('hex'), manifestPath = join(root, 'manifest.json'), weightsPath = join(root, 'weights.bin');
  writeFileSync(manifestPath, JSON.stringify({ format: LIVE_NETWORK_N2_FORMAT, ...shape, e64Binding: null, weightsSha256,
    sourceVersions: { native19: 'synthetic-native-v1', B12: 'synthetic-B12-v1', D6: 'synthetic-D6-v1', E64: 'synthetic-unbound-E64', ...(profile ? { T15: 'core-task-feedback/1' } : {}) } }));
  writeFileSync(weightsPath, corrupt ? Buffer.from([0]) : bytes);
  return { mode: 'network-n2' as const, manifestPath, weightsPath, weightsSha256 };
}

test('actual CP1 trusted owner attributes explicit feedback to original request/action; no automatic opportunity or success', async t => {
  const f = setup(t, (c, root) => ({ ...c, perception: { ...c.perception, taskFeedback: true },
    decision: { ...c.decision, affect: artifact(root, true) } }));
  assert.equal(typeof f.bindings.observeTaskFeedback, 'function'); assert.equal(typeof f.driver.observeTaskFeedback, 'function');
  assert.equal(f.driver.currentTaskGoal!(), null); assert.equal(f.driver.observeTaskFeedback!(set).outcome, 'ADMITTED');
  assert.deepEqual(f.driver.currentTaskGoal!(), GOAL); assert.equal(f.wires.length, 0);
  assert.equal(f.connect().outcome, 'ADMITTED'); assert.equal(f.take().length, 1);
  assert.equal(f.hear().outcome, 'ADMITTED'); await f.driver.idle();
  assert.equal(f.results[0]!.option, 'SPEAK'); assert.equal(f.wires.length, 1); assert.equal(f.take().length, 0, 'SAY is not task success');
  const action = f.commands.find(c => c.kind === 'say') as SayCommand; assert(action);
  const outcome: TaskFeedbackInput = { schema: 'task-feedback-v1', kind: 'task_result', goal: GOAL, status: 'unknown',
    sourceRef: { sourceId: 'controlled-task-observer', observationId: 'result-0' },
    cause: { requestId: f.results[0]!.requestId, actionId: action.action, option: 'SPEAK' } };
  assert.throws(() => f.driver.observeTaskFeedback!({ ...outcome, cause: { ...outcome.cause, actionId: 'invented' } }), /TASK_CAUSE/);
  const received = f.driver.observeTaskFeedback!(outcome); assert.equal(received.outcome, 'ADMITTED'); assert.equal(received.record.ageMs, null);
  const unknown = f.take()[0]!; assert.equal(unknown.mask[2], false); assert.equal(unknown.values[2], 0);
  assert.equal(f.driver.observeTaskFeedback!(outcome).outcome, 'DUPLICATE'); assert.equal(f.take().length, 0);
  await f.driver.idle(); assert.equal(f.wires.length, 1); assert.equal(f.commands.filter(c => c.kind === 'say').length, 1);
  const start = f.logs().find(r => r.phase === 'START'); assert.equal(start.taskFeedbackProfile, 'observed-task-v1');
  assert(!JSON.stringify(f.wires).includes('controlled-task-observer'));
  await f.driver.close(); assert.throws(() => f.driver.observeTaskFeedback!(outcome), /DRIVER_CLOSED/); assert.throws(() => f.driver.currentTaskGoal!(), /DRIVER_CLOSED/);
});

test('explicit record-only task opt-in uses original observations without inventing an n2 readout', t => {
  const f = setup(t, c => ({ ...c, perception: { ...c.perception, taskFeedback: true } }));
  const observed = f.driver.observeTaskFeedback!(set); assert.equal(observed.outcome, 'ADMITTED');
  assert.deepEqual(f.bindings.currentTaskGoal!(), GOAL);
  const read = consumeNativePerceptualAffect(f.bindings.perception.port, f.bindings.perception.port.capture(), undefined, 'observed-task-v1');
  assert.equal(read, null, 'record-only retains journal evidence without opening any live neural queue');
  assert.equal(f.logs()[0].taskFeedbackProfile, 'observed-task-v1'); assert.equal(f.logs()[0].affect, undefined);
  assert.equal(f.wires.length, 0); assert.equal(f.commands.length, 0);
});

test('default CP1 and driver expose no task capability, make no calls and keep START metadata absent', t => {
  const f = setup(t); assert.equal(f.bindings.observeTaskFeedback, undefined); assert.equal(f.driver.observeTaskFeedback, undefined);
  assert.equal(f.bindings.currentTaskGoal, undefined); assert.equal(f.driver.currentTaskGoal, undefined);
  assert.equal(f.wires.length, 0); assert.equal(f.commands.length, 0); assert(!Object.hasOwn(f.logs()[0], 'taskFeedbackProfile'));
});

for (const kind of ['profile', 'legacy', 'corrupt'] as const) test('CP1 task opt-in follows actual loaded n2 artifact: ' + kind, t => {
  const f = setup(t, (c, root) => ({ ...c, decision: { ...c.decision, affect: artifact(root, kind !== 'legacy', kind === 'corrupt') } }));
  const enabled = kind === 'profile'; assert.equal(typeof f.driver.observeTaskFeedback, enabled ? 'function' : 'undefined');
  assert.equal(f.logs()[0].affect.loaded, kind !== 'corrupt'); assert.equal(f.logs()[0].taskFeedbackProfile, enabled ? 'observed-task-v1' : undefined);
  if (enabled) { f.driver.observeTaskFeedback!(set); assert.equal(f.take().length, 1); }
  assert.equal(f.wires.length, 0); assert.equal(f.commands.length, 0);
});

test('invalid task opt-in is rejected before authority/vault construction', t => {
  for (const mode of ['v1', 'false'] as const) {
    const f = paths(t), config = { ...f.config, observationVersion: mode === 'v1' ? undefined : 'V2',
      perception: { ...f.config.perception, taskFeedback: mode === 'v1' ? true : false } } as unknown as Cp1LocalBindingsConfig;
    assert.throws(() => createCp1LocalBindings(config, { send: () => { throw new Error('MUST_NOT_SEND'); } }), /TASK_FEEDBACK_CONFIG/);
    assert.equal(existsSync(f.config.authority.directory), false); assert.deepEqual(readdirSync(f.runDirectory), []);
  }
});
