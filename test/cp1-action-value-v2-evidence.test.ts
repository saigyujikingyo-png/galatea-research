import assert from 'node:assert/strict';
import childProcess from 'node:child_process';
import { syncBuiltinESMExports } from 'node:module';
import { createHash } from 'node:crypto';
import { mkdirSync, mkdtempSync, readFileSync, readdirSync, writeFileSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import test from 'node:test';
import type { TestContext } from 'node:test';
import { cp1BodyFixtureConfig } from './fixtures/cp1-body-config.ts';
import { createCp1LocalBindings } from '../src/cp1-local-bindings.ts';
import type { Cp1LocalBindingsConfig } from '../src/cp1-local-bindings.ts';
import { createPerceptualDriver } from '../src/perceptual-driver.ts';
import { liveNetworkN2TensorLayout } from '../src/affect-live-network-n2.ts';
import { actionValueV2TensorLayout, loadActionValueV2 } from '../src/cognitive-action-value-v2.ts';
import { actionValueTensorLayout, loadActionValue } from '../src/cognitive-action-value.ts';
import { DECISION_OPTIONS } from '../src/cognitive-decision-codec.ts';
import type { CognitiveCycleResult } from '../src/live-choice-host.ts';

const GOAL = { id: 'synthetic-task', revision: 0, values: [1, 0, 1, 0] as const };
const hash = (bytes: Uint8Array) => createHash('sha256').update(bytes).digest('hex');
const json = <T>(value: T): T => JSON.parse(JSON.stringify(value));
function artifacts(root: string) {
  const shape = { hidden: 1, projection: 1, layers: 1 as const, gainMode: 'fixed' as const,
    taskFeedbackProfile: 'observed-task-v1' as const, physiologyProfile: 'P16-v1' as const };
  const layout = liveNetworkN2TensorLayout(shape), bytes = Buffer.alloc(4 * layout.reduce((n, x) => n + x.length, 0));
  for (const tensor of layout) if (tensor.name.endsWith('.tauMs')) bytes.writeFloatLE(60000, 4 * tensor.offset);
  const weightsSha256 = hash(bytes), manifest = { format: 'affect-live-n2', ...shape, weightsSha256, e64Binding: null,
    measurementProfile: 'source-sample-v1', physiologyMaxAgeMs: 30000,
    sourceVersions: { native19: 'core-native19/1', B12: 'disabled-B12', D6: 'disabled-D6', E64: 'disabled-E64',
      T15: 'core-task-feedback/1', P16: 'core-physiology/1' } };
  const manifestBytes = Buffer.from(JSON.stringify(manifest)), manifestPath = join(root, 'n2.json'), weightsPath = join(root, 'n2.f32');
  writeFileSync(manifestPath, manifestBytes); writeFileSync(weightsPath, bytes);
  const backbone = { format: 'affect-live-n2', weightsSha256, manifestSha256: hash(manifestBytes) };
  const profile = 'future-goals-20m-v1' as const, v2Layout = actionValueV2TensorLayout(1, 1, profile);
  const v2Bytes = Buffer.alloc(4 * v2Layout.reduce((n, x) => n + x.length, 0));
  const bias = v2Layout.find(x => x.name === 'out.bias')!.offset;
  // Distinct original three-head outputs, whose sum is clipped by the value reader.
  for (const [i, value] of [1, .75, .5].entries()) v2Bytes.writeFloatLE(value, 4 * (bias + i));
  const supported = ['SPEAK', 'ACT', 'REST', 'SILENT'];
  const v2 = loadActionValueV2({ format: 'cognitive-action-value-v2', hidden: 1, bottleneck: 1, goalSchema: 'task-goal4-v1',
    candidateProfile: 'act-kind-v1', taskTarget: { kind: 'same-goal-monte-carlo', halfLifeMs: 60000, targetScale: 1 },
    physiologyTarget: { kind: 'continuous-physiology-v1', halfLifeMs: 1200000, horizonMs: 2400000, targetScale: 2 },
    supportedTaskOptions: supported, supportedPhysiologyOptions: supported,
    continuationTaskProfile: profile, supportedContinuationOptions: supported,
    backbone: { ...backbone, physiologyProfile: 'P16-v1' }, weightsSha256: hash(v2Bytes) }, v2Bytes, hash(v2Bytes));
  const legacyLayout = actionValueTensorLayout(1, 1), legacyBytes = Buffer.alloc(4 * legacyLayout.reduce((n, x) => n + x.length, 0));
  legacyBytes.writeFloatLE(.25, 4 * (legacyLayout.find(x => x.name === 'out.bias')!.offset + DECISION_OPTIONS.indexOf('SILENT')));
  const legacy = loadActionValue({ format: 'cognitive-action-value-v1', hidden: 1, bottleneck: 1, goalSchema: 'task-goal4-v1',
    halfLifeMs: 60000, supportedOptions: ['SPEAK', 'SILENT'], target: 'monte-carlo', targetScale: 1,
    backbone, weightsSha256: hash(legacyBytes) }, legacyBytes, hash(legacyBytes));
  return { affect: { mode: 'network-n2' as const, manifestPath, weightsPath, weightsSha256, usePredictedModulation: false as const }, v2, legacy };
}

async function fixture(t: TestContext, options: Readonly<{ head: 'v2' | 'legacy' | 'none'; goal?: boolean; version2?: boolean; unavailable?: boolean }>) {
  const root = mkdtempSync(join(tmpdir(), 'cp1-value-evidence-')), runDirectory = join(root, 'run'); mkdirSync(runDirectory);
  writeFileSync(join(root, 'INDEX.json'), JSON.stringify({ synthetic: true, raw: 'scripted', tokenizer: 'synthetic-counter', realModelOrDevice: false }));
  t.diagnostic('RETAINED_SYNTHETIC_ROOT: ' + root);
  const { body: _body, observationVersion: _version, ...base } = cp1BodyFixtureConfig(root, runDirectory);
  const loaded = options.head === 'none' ? null : artifacts(root), goal = options.goal === false ? null : GOAL;
  if (options.unavailable) writeFileSync(loaded!.affect.weightsPath, Buffer.from([1]));
  const counter = t.mock.method(childProcess, 'spawnSync', ((_cmd: unknown, _args: unknown, config: any) => {
    const request = JSON.parse(config.input), stdout = JSON.stringify({ tokens: request.messages.length, messagesSha256: request.messagesSha256 });
    return { pid: 0, output: [null, stdout, ''], stdout, stderr: '', status: 0, signal: null };
  }) as typeof childProcess.spawnSync);
  syncBuiltinESMExports();
  let calls = 0; const originalFetch = globalThis.fetch;
  globalThis.fetch = async () => {
    calls++;
    const final = { version: 5, z: Object.fromEntries(DECISION_OPTIONS.map(o => [o, o === 'SILENT' ? 2 : -2])),
      payloads: { SPEAK: { mode: 'SAY', say: 'SYNTHETIC_BODY_MUST_NOT_ENTER_VALUE_METADATA' } } };
    return new Response(JSON.stringify({ choices: [{ index: 0, finish_reason: 'stop', message: { role: 'assistant', content: JSON.stringify(final) } }] }),
      { headers: { 'content-type': 'application/json' } });
  };
  t.after(() => { globalThis.fetch = originalFetch; counter.mock.restore(); syncBuiltinESMExports(); });
  const cognition = options.head === 'v2' ? { actionValueV2: { weights: loaded!.v2, goal: () => goal } }
    : options.head === 'legacy' ? { actionValue: { weights: loaded!.legacy, goal: () => GOAL } } : undefined;
  const config: Cp1LocalBindingsConfig = { ...base, perception: { journalId: base.perception.journalId, body: base.perception.body },
    decision: { ...base.decision, ...(loaded === null ? {} : { affect: loaded.affect }) },
    ...(cognition === undefined ? {} : { cognition }), ...(options.version2 === false ? {} : { observationVersion: 'V2' }) };
  const bindings = createCp1LocalBindings(config, { send: () => { throw new Error('MUST_NOT_SEND'); } });
  const results: CognitiveCycleResult[] = [], errors: string[] = [];
  const driver = createPerceptualDriver(bindings, { onResult: (_id, result) => results.push(result), onError: error => errors.push(error.code) });
  t.after(async () => { await driver.close(); });
  if (goal !== null && driver.observeTaskFeedback !== undefined) driver.observeTaskFeedback({
    schema: 'task-feedback-v1', kind: 'goal_set', sourceRef: { sourceId: 'synthetic-observer', observationId: 'goal' }, goal, previousGoal: null });
  let seq = 0; const common = () => ({ iface: 'edge-perception/0.3', body_id: base.perception.body.body_id, session: 'synthetic', seq: ++seq });
  assert.equal(driver.receive({ ...common(), kind: 'link_echo', nonce: driver.probe().nonce, clocks: { 'synthetic-clock': 100 } }).outcome, 'ADMITTED');
  assert.equal(driver.receive({ ...common(), kind: 'observed', sense: 'mic', artifact: { asr: 'synthetic' }, label_ns: 'synthetic', calib: { asr: null },
    t_start: 100, t_end: 100, clock: 'synthetic-clock', clock_unc: 0, valid_until: null, stage: 'final', segment: 1,
    content: 'A synthetic evidence opportunity.', confidence: 1, alternatives: [], lang: 'en', affect_other: null, events: [], track_id: null,
    speaker_hyp: null, addressed: { value: 'to_her', confidence: 1 }, retain: 'text', self_output: false, raw_ref: null }).outcome, 'ADMITTED');
  await driver.idle(); assert.deepEqual(errors, []); assert.equal(calls, 1); assert.equal(results.length, 1);
  const actual = results[0]!.observation!.diagnostic!.decision!;
  assert(actual); assert.equal(actual.selection.selected?.option, 'SILENT');
  const path = join(runDirectory, readdirSync(runDirectory).find(name => name.startsWith('cp1-observations-'))!);
  const rows = readFileSync(path, 'utf8').trim().split('\n').map(line => JSON.parse(line));
  const returns = rows.filter(row => row.phase === 'HOST_RETURN'); assert.equal(returns.length, 1);
  const logged = returns[0].result.observation.decisionTrace;
  assert.equal(logged.seed, actual.seed); assert.deepEqual(logged.mask, actual.mask);
  assert.deepEqual(logged.biases, actual.selection.biases); assert.deepEqual(logged.probabilities, actual.selection.probabilities);
  return { actual, logged, rows };
}

test('CP1 V2 preserves the actual native three-head candidate trace without hidden state or body text', async t => {
  const f = await fixture(t, { head: 'v2' }), original = f.actual.actionValueV2!;
  assert.equal(original.source, 'learned-candidate-value'); assert.deepEqual(original.goal, GOAL);
  assert(original.values!.task!.SILENT > original.values!.physiology.SILENT);
  assert(original.values!.physiology.SILENT > original.values!.continuation!.SILENT);
  assert.equal(original.values!.combined.SILENT, 1);
  assert.deepEqual(f.logged.actionValueV2, json(original));
  assert.deepEqual(Object.keys(f.logged.actionValueV2).sort(), ['asOfMs', 'candidates', 'goal', 'source', 'values', 'weightsSha256']);
  assert.deepEqual(Object.keys(f.logged.actionValueV2.values).sort(), ['combined', 'continuation', 'physiology', 'task']);
  assert(f.logged.actionValueV2.candidates.every((x: object) => Object.keys(x).sort().join() === 'act,option'));
  assert(!JSON.stringify(f.logged.actionValueV2).includes('SYNTHETIC_BODY_MUST_NOT_ENTER_VALUE_METADATA'));
  assert.equal(f.logged.actionValue, undefined);
  assert.equal(f.actual.affect!.activeStreakBefore, 0); assert.equal(f.actual.affect!.activeStreakAfter, 0);
  assert.equal(f.logged.affect.activeStreakBefore, f.actual.affect!.activeStreakBefore);
  assert.equal(f.logged.affect.activeStreakAfter, f.actual.affect!.activeStreakAfter);
});

test('CP1 V2 keeps null task value while retaining original physiology and continuation values', async t => {
  const f = await fixture(t, { head: 'v2', goal: false }), original = f.actual.actionValueV2!;
  assert.equal(original.goal, null); assert.equal(original.values!.task, null);
  assert(original.values!.physiology.SILENT > 0); assert(original.values!.continuation!.SILENT > 0);
  assert.deepEqual(f.logged.actionValueV2, json(original));
});

test('CP1 V2 records unavailable native value without fabricating numerical heads', async t => {
  const f = await fixture(t, { head: 'v2', goal: false, unavailable: true }), original = f.actual.actionValueV2!;
  assert.equal(f.rows[0].affect.loaded, false); assert.equal(original.source, 'unavailable');
  assert.equal(original.values, null); assert.equal(original.asOfMs, null);
  assert.deepEqual(f.logged.actionValueV2, json(original));
});

test('CP1 preserves the legacy actionValue field and adds no v2 value field', async t => {
  const f = await fixture(t, { head: 'legacy' });
  assert.equal(f.actual.actionValue!.source, 'learned-option-value');
  assert.deepEqual(f.logged.actionValue, json(f.actual.actionValue));
  assert.equal(Object.hasOwn(f.logged, 'actionValueV2'), false);
});

for (const version2 of [true, false]) test('CP1 without a value head keeps the original ' + (version2 ? 'V2' : 'V1') + ' trace shape', async t => {
  const f = await fixture(t, { head: 'none', version2 });
  assert.equal(Object.hasOwn(f.logged, 'actionValueV2'), false); assert.equal(Object.hasOwn(f.logged, 'actionValue'), false);
  assert.equal(Object.hasOwn(f.logged, 'affect'), false);
  assert.deepEqual(Object.keys(f.logged).sort(), [...(version2 ? ['policy', 'tied'] : []),
    'mask', 'effectiveMask', 'probabilities', 'biases', 'temperature', 'seed', 'draw', 'selected'].sort());
});
