import assert from 'node:assert/strict';
import childProcess from 'node:child_process';
import { syncBuiltinESMExports } from 'node:module';
import { createHash } from 'node:crypto';
import { mkdirSync, mkdtempSync, writeFileSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import test from 'node:test';
import type { TestContext } from 'node:test';
import { cp1BodyFixtureConfig } from './fixtures/cp1-body-config.ts';
import { createCp1LocalBindings } from '../src/cp1-local-bindings.ts';
import type { Cp1LocalBindingsConfig } from '../src/cp1-local-bindings.ts';
import { createPerceptualDriver } from '../src/perceptual-driver.ts';
import { liveNetworkN2TensorLayout, loadLiveNetworkN2 } from '../src/affect-live-network-n2.ts';
import { actionValueTensorLayout, loadActionValue } from '../src/cognitive-action-value.ts';
import { NATIVE_N2_SOURCE_VERSION } from '../src/affect-feature-input.ts';
import { DECISION_OPTIONS } from '../src/cognitive-decision-codec.ts';
import type { CognitiveCycleResult } from '../src/live-choice-host.ts';

const GOAL = { id: 'synthetic-task', revision: 0, values: [1, 1, 1, 1] as const };
const hash = (b: Buffer) => createHash('sha256').update(b).digest('hex');
function artifacts(root: string) {
  const shape = { hidden: 1, projection: 1, layers: 1 as const, gainMode: 'fixed' as const, taskFeedbackProfile: 'observed-task-v1' as const };
  const layout = liveNetworkN2TensorLayout(shape), bytes = Buffer.alloc(4 * layout.reduce((n, x) => n + x.length, 0));
  const put = (name: string, i: number, v: number) => bytes.writeFloatLE(v, 4 * (layout.find(x => x.name === name)!.offset + i));
  for (const x of layout) if (x.name.endsWith('.tauMs')) put(x.name, 0, 60000);
  put('groups.T15.weight', 2, 1); put('layers.0.weight_ih', 2, 1);
  const weightsSha256 = hash(bytes), manifest = { format: 'affect-live-n2', ...shape, weightsSha256, e64Binding: null,
    sourceVersions: { native19: NATIVE_N2_SOURCE_VERSION, B12: 'synthetic-B12', D6: 'synthetic-D6', E64: 'disabled', T15: 'core-task-feedback/1' } };
  const manifestPath = join(root, 'n2.json'), weightsPath = join(root, 'n2.f32');
  writeFileSync(manifestPath, JSON.stringify(manifest)); writeFileSync(weightsPath, bytes);
  const native = loadLiveNetworkN2(manifest, bytes, weightsSha256);
  const qLayout = actionValueTensorLayout(1, 1), qBytes = Buffer.alloc(4 * qLayout.reduce((n, x) => n + x.length, 0));
  const qput = (name: string, i: number, v: number) => qBytes.writeFloatLE(v, 4 * (qLayout.find(x => x.name === name)!.offset + i));
  qput('hidden.weight', 0, 2); qput('out.weight', DECISION_OPTIONS.indexOf('ASK'), 2); qput('out.weight', DECISION_OPTIONS.indexOf('SPEAK'), -2);
  const q = loadActionValue({ format: 'cognitive-action-value-v1', hidden: 1, bottleneck: 1, goalSchema: 'task-goal4-v1', halfLifeMs: 60000,
    supportedOptions: ['SPEAK', 'ASK', 'SILENT'], target: 'monte-carlo', targetScale: 1,
    backbone: { format: native.format, weightsSha256: native.sha256, manifestSha256: hash(Buffer.from(JSON.stringify(manifest))) }, weightsSha256: hash(qBytes) }, qBytes, hash(qBytes));
  return { affect: { mode: 'network-n2' as const, manifestPath, weightsPath, weightsSha256, usePredictedModulation: false as const }, q };
}
function fixture(t: TestContext, revised = false) {
  const root = mkdtempSync(join(tmpdir(), 'cp1-action-value-')), runDirectory = join(root, 'run'); mkdirSync(runDirectory);
  writeFileSync(join(root, 'INDEX.json'), JSON.stringify({ synthetic: true, modelOrDevice: false })); t.diagnostic('RETAINED: ' + root);
  const { body: _body, ...base } = cp1BodyFixtureConfig(root, runDirectory), loaded = artifacts(root);
  const counter = t.mock.method(childProcess, 'spawnSync', ((_cmd: unknown, _args: unknown, options: any) => {
    const input = JSON.parse(options.input), stdout = JSON.stringify({ tokens: input.messages.length, messagesSha256: input.messagesSha256 });
    return { pid: 0, output: [null, stdout, ''], stdout, stderr: '', status: 0, signal: null };
  }) as typeof childProcess.spawnSync); syncBuiltinESMExports();
  let calls = 0; const originalFetch = globalThis.fetch;
  globalThis.fetch = async () => { calls++; return new Response(JSON.stringify({ choices: [{ index: 0, finish_reason: 'stop', message: { role: 'assistant', content: JSON.stringify({
    version: 5, z: Object.fromEntries(DECISION_OPTIONS.map(o => [o, o === 'ASK' || o === 'SPEAK' || o === 'SILENT' ? 0 : -4])),
    payloads: { ASK: { mode: 'SAY', say: 'Synthetic clarification?', purpose: 'clarify_input' }, SPEAK: { mode: 'SAY', say: 'Synthetic action.' } },
  }) } }] }), { headers: { 'content-type': 'application/json' } }); };
  t.after(() => { globalThis.fetch = originalFetch; counter.mock.restore(); syncBuiltinESMExports(); });
  const goal = () => revised ? { ...GOAL, revision: 1 } : GOAL;
  const config = { ...base, perception: { journalId: base.perception.journalId, body: base.perception.body },
    decision: { ...base.decision, affect: loaded.affect }, cognition: { actionValue: { weights: loaded.q, goal } } } as Cp1LocalBindingsConfig;
  const bindings = createCp1LocalBindings(config, { send: () => 'handed_over' });
  const results: CognitiveCycleResult[] = [], errors: string[] = [];
  const driver = createPerceptualDriver(bindings, { onResult: (_id, r) => results.push(r), onError: e => errors.push(e.code) });
  t.after(async () => { await driver.close(); });
  driver.observeTaskFeedback!({ schema: 'task-feedback-v1', kind: 'goal_set', sourceRef: { sourceId: 'observer', observationId: 'goal' }, goal: GOAL, previousGoal: null });
  driver.observeTaskFeedback!({ schema: 'task-feedback-v1', kind: 'task_result', sourceRef: { sourceId: 'observer', observationId: 'done' }, goal: GOAL, status: 'achieved', cause: null });
  let seq = 0; const common = () => ({ iface: 'edge-perception/0.3', body_id: base.perception.body.body_id, session: 'synthetic', seq: ++seq });
  assert.equal(driver.receive({ ...common(), kind: 'link_echo', nonce: driver.probe().nonce, clocks: { 'synthetic-clock': 100 } }).outcome, 'ADMITTED');
  function hear() { return driver.receive({ ...common(), kind: 'observed', sense: 'mic', artifact: { asr: 'synthetic' }, label_ns: 'synthetic', calib: { asr: null },
    t_start: 100, t_end: 100, clock: 'synthetic-clock', clock_unc: 0, valid_until: null, stage: 'final', segment: 1,
    content: 'A fresh synthetic opportunity.', confidence: 1, alternatives: [], lang: 'en', affect_other: null, events: [], track_id: null,
    speaker_hyp: null, addressed: { value: 'to_her', confidence: 1 }, retain: 'text', self_output: false, raw_ref: null }); }
  return { driver, bindings, calls: () => calls, results, errors, hear, modulation: base.decision.modulation };
}

test('actual CP1 passes the paired Q head and neutral forecast policy to the same native state', async t => {
  const f = fixture(t); assert.equal(f.calls(), 0); assert.equal(f.hear().outcome, 'ADMITTED'); await f.driver.idle();
  assert.deepEqual(f.errors, []); assert.equal(f.calls(), 1);
  const trace = f.results[0]!.observation!.diagnostic!.decision!;
  assert.equal(trace.actionValue!.source, 'learned-option-value'); assert.deepEqual(trace.actionValue!.goal, GOAL);
  assert(trace.actionValue!.values!.ASK > 0); assert(trace.actionValue!.values!.SPEAK < 0);
  assert.deepEqual(trace.modulation, f.modulation); assert.equal(trace.affect!.usePredictedModulation, false);
});

test('actual CP1 refuses a head goal differing from the original task cut before a model call', async t => {
  const f = fixture(t, true); f.hear(); await f.driver.idle();
  assert.equal(f.calls(), 0); assert.equal(f.results.length, 1); assert.notEqual(f.results[0]!.kind, 'SELECTED');
});
