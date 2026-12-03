import assert from 'node:assert/strict';
import { createHash } from 'node:crypto';
import { mkdirSync, mkdtempSync, readFileSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import test from 'node:test';
import { ACTION_VALUE_FORMAT, ACTION_VALUE_GOAL_SCHEMA, actionValueTensorLayout, captureActionValueGoal,
  loadActionValue, readActionValues } from '../src/cognitive-action-value.ts';
import type { ActionValueManifest, ActionValueGoal } from '../src/cognitive-action-value.ts';
import { DECISION_OPTIONS, decodeDecisionV4 } from '../src/cognitive-decision-codec.ts';
import type { DecisionOption } from '../src/cognitive-decision-codec.ts';
import { MODEL_ONLY_DECISION_POLICY, selectDecision } from '../src/cognitive-decision-policy.ts';
import type { DecisionMask } from '../src/cognitive-decision-policy.ts';
import { collectNativeLoopScene } from '../research/affect-live-n2/native-loop.ts';
import type { NativeLoopScenario, NativeLoopStep } from '../research/affect-live-n2/native-loop.ts';
import { collectTaskScene, worldBridge } from '../research/affect-action-value-1/collect.ts';

const backboneSha = 'b'.repeat(64);
const goal: ActionValueGoal = { id: 'synthetic-goal', revision: 0, values: [1, 1, 1, 1] };
const hidden = { atMs: 1000, weightsSha256: backboneSha, topHidden: [0.25, -0.5] };
const near = (a: number, b: number) => assert.ok(Math.abs(a - b) <= 1e-12, `${a} != ${b}`);
function artifact(change: (t: Record<string, number[]>) => void = () => {}) {
  const layout = actionValueTensorLayout(2, 3), t: Record<string, number[]> = {};
  for (const row of layout) t[row.name] = new Array<number>(row.length).fill(0);
  change(t);
  const bytes = Buffer.alloc(layout.reduce((n, t) => n + t.length, 0) * 4);
  for (const row of layout) t[row.name]!.forEach((n, i) => bytes.writeFloatLE(n, 4 * (row.offset + i)));
  const sha = createHash('sha256').update(bytes).digest('hex');
  const manifest: ActionValueManifest = { format: ACTION_VALUE_FORMAT, hidden: 2, bottleneck: 3,
    goalSchema: ACTION_VALUE_GOAL_SCHEMA, target: 'monte-carlo', halfLifeMs: 60000, targetScale: 1,
    supportedOptions: ['SPEAK', 'ASK', 'SILENT'],
    backbone: { format: 'affect-live-n2', manifestSha256: 'a'.repeat(64), weightsSha256: backboneSha }, weightsSha256: sha };
  return { bytes, sha, manifest, weights: loadActionValue(manifest, bytes, sha) };
}

test('layout has one joint hidden-goal projection and seven canonical output rows', () => {
  const rows = actionValueTensorLayout(2, 3);
  assert.deepEqual(rows.map(x => [x.name, x.shape, x.offset, x.length]), [
    ['hidden.weight', [3, 6], 0, 18], ['hidden.bias', [3], 18, 3],
    ['out.weight', [7, 3], 21, 21], ['out.bias', [7], 42, 7],
  ]);
  assert.throws(() => actionValueTensorLayout(0, 3), /ACTION_VALUE_INPUT/);
});

test('independent scalar oracle uses history and declared goal, not identity or clock as features', () => {
  const a = artifact(t => {
    t['hidden.weight']![0] = 2; t['hidden.weight']![2] = -0.5; t['hidden.bias']![0] = 0.25;
    t['out.weight']![2 * 3] = 3; t['out.bias']![2] = -0.125;
    t['out.weight']![3 * 3] = -2;
  });
  const q = readActionValues(a.weights, hidden, goal), mid = Math.tanh(2 * .25 - .5 + .25);
  near(q.SPEAK, Math.tanh(3 * mid - .125)); near(q.ASK, Math.tanh(-2 * mid));
  assert.deepEqual(readActionValues(a.weights, { ...hidden, atMs: 9000 }, { ...goal, id: 'other', revision: 99 }), q);
  assert.notEqual(readActionValues(a.weights, { ...hidden, topHidden: [-.25, -.5] }, goal).SPEAK, q.SPEAK);
  assert.notEqual(readActionValues(a.weights, hidden, { ...goal, values: [-1, 1, 1, 1] }).SPEAK, q.SPEAK);
});

test('unsupported options stay zero even when their serialized bias is large', () => {
  const a = artifact(t => { t['out.bias'] = new Array(7).fill(40); });
  const q = readActionValues(a.weights, hidden, goal);
  assert.equal(q.SPEAK, 1); assert.equal(q.ASK, 1); assert.equal(q.SILENT, 1);
  for (const key of ['THINK', 'RECALL', 'ACT', 'REST'] as const) assert.equal(q[key], 0);
});

test('artifact bytes, exact fields, finite weights, and canonical support cannot be substituted', () => {
  const a = artifact();
  for (const manifest of [{ ...a.manifest, halfLifeMs: 60001 }, { ...a.manifest, targetScale: 2 },
    { ...a.manifest, extra: true }, { ...a.manifest, supportedOptions: ['ASK', 'SPEAK'] },
    { ...a.manifest, supportedOptions: ['SPEAK', 'SPEAK'] }])
    assert.throws(() => loadActionValue(manifest, a.bytes, a.sha), /ACTION_VALUE_INPUT/);
  assert.throws(() => loadActionValue(a.manifest, a.bytes.subarray(4), a.sha), /ACTION_VALUE_INPUT/);
  const bytes = Buffer.from(a.bytes); bytes.writeFloatLE(NaN, 0);
  const sha = createHash('sha256').update(bytes).digest('hex');
  assert.throws(() => loadActionValue({ ...a.manifest, weightsSha256: sha }, bytes, sha), /ACTION_VALUE_INPUT/);
});

test('pure read binds original loaded value handle and backbone weights without mutating a snapshot', () => {
  const a = artifact(), before = JSON.stringify(hidden);
  assert.throws(() => readActionValues({ ...a.weights }, hidden, goal), /ACTION_VALUE_INPUT/);
  assert.throws(() => readActionValues(a.weights, { ...hidden, weightsSha256: 'c'.repeat(64) }, goal), /ACTION_VALUE_INPUT/);
  assert.throws(() => readActionValues(a.weights, { ...hidden, topHidden: [1] }, goal), /ACTION_VALUE_INPUT/);
  readActionValues(a.weights, hidden, goal); assert.equal(JSON.stringify(hidden), before);
  a.bytes.fill(0xff); // Loading copied f32 values; caller-owned bytes are not a mutable model.
  assert.equal(readActionValues(a.weights, hidden, goal).SPEAK, 0);
});

test('goal validation rejects label-like extras, nonfinite values, invalid ranges and accessors', () => {
  for (const g of [{ ...goal, values: [0, 1, 1, 1] }, { ...goal, values: [1, 1.1, 1, 1] },
    { ...goal, values: [1, NaN, 1, 1] }, { ...goal, revision: -1 }, { ...goal, reward: 1 }])
    assert.throws(() => captureActionValueGoal(g), /ACTION_VALUE_INPUT/);
  let read = false;
  const bad = Object.defineProperty({ ...goal }, 'values', { get() { read = true; return [1, 1, 1, 1]; } });
  assert.throws(() => captureActionValueGoal(bad), /ACTION_VALUE_INPUT/); assert.equal(read, false);
  const captured = captureActionValueGoal(goal); assert.ok(Object.isFrozen(captured) && Object.isFrozen(captured.values));
});

test('nonfinite inference is refused, never converted to a saturated successful value', () => {
  const a = artifact(t => { t['hidden.weight']![0] = 3e38; });
  assert.throws(() => readActionValues(a.weights, { ...hidden, topHidden: [Number.MAX_VALUE, 0] }, goal), /ACTION_VALUE_INPUT/);
});

test('existing policy consumes the bounded vector but retains masks and missing-payload constraints', () => {
  const a = artifact(t => { t['out.bias']![2] = -2; t['out.bias']![3] = 2; });
  const utilities = readActionValues(a.weights, hidden, goal);
  const z = Object.fromEntries(DECISION_OPTIONS.map(o => [o, o === 'SPEAK' ? .1 : 0]));
  const d = decodeDecisionV4(JSON.stringify({ version: 4, z, payloads: { SPEAK: { text: 'submit' }, ASK: { text: 'clarify', purpose: 'clarify_input' } } }));
  assert.ok(d);
  const mask = Object.fromEntries(DECISION_OPTIONS.map(o => [o, ['ASK', 'SPEAK', 'SILENT'].includes(o)])) as DecisionMask;
  const base = { decision: d, mask, modulation: { explorationTemperature: .5, proactiveThreshold: .5, restBias: .5, verbosity: .5, riskAversion: .5 },
    initiative: false, seed: 1, parameters: { ...MODEL_ONLY_DECISION_POLICY, selection: 'top' as const } };
  assert.equal(selectDecision(base).selected?.option, 'SPEAK');
  assert.equal(selectDecision({ ...base, opportunityUtilities: utilities }).selected?.option, 'ASK');
  const blocked = selectDecision({ ...base, opportunityUtilities: utilities, mask: { ...mask, ASK: false } });
  assert.notEqual(blocked.selected?.option, 'ASK');
  const missing = decodeDecisionV4(JSON.stringify({ version: 4, z, payloads: {} })); assert.ok(missing);
  assert.equal(selectDecision({ ...base, decision: missing, opportunityUtilities: utilities }).selected?.option, 'SILENT');
  near(selectDecision({ ...base, opportunityUtilities: utilities }).biases.ASK, .25 * utilities.ASK);
});

test('collector hooks retain a real native pre-action cut and actual ASK dispatch before task feedback', async t => {
  const root = mkdtempSync(join(tmpdir(), 'action-value-hook-')); t.diagnostic('RETAINED: ' + root);
  const at = 1_000_000;
  const scenario: NativeLoopScenario = { format: 'affect-native-loop/1', sceneId: 'hook', familyId: 'hook-family', split: 'train',
    startMs: at, endMs: at + 10000, schedule: [{ kind: 'decide', id: 'd', atMs: at + 2000,
      decision: { version: 5, z: { THINK: -4, RECALL: -4, SPEAK: 0, ASK: 2, ACT: -4, REST: -4, SILENT: 0 },
        payloads: { ASK: { mode: 'SAY', say: 'Synthetic clarification.', purpose: 'clarify_input' } } },
      outcome: { dispatch: 'handed_over', playbackStartAfterMs: 100, terminalAfterMs: 1000, terminal: 'complete' } }] };
  const hear = (id: string, time: number): NativeLoopStep => ({ kind: 'heard', id, atMs: time,
    sampleStartMs: time - 1000, sampleEndMs: time, text: 'Synthetic observation.', addressed: 'to_her' });
  let consumed = false, cut = -1;
  const result = await collectNativeLoopScene(scenario, { directory: join(root, 'scene'), arm: { mode: 'neutral' }, research: {
    async beforeDecision() { assert.equal(consumed, false); return [hear('h', at), { kind: 'features', id: 'b', atMs: at,
      sampleStartMs: at - 1000, sampleEndMs: at, sourceHeardId: 'h',
      groups: { B12: { sourceVersion: 'synthetic-B12', values: Array(12).fill(.2), mask: Array(12).fill(true) } } }]; },
    async afterDecision(point) {
      assert.equal(point.result.kind, 'SELECTED'); assert.equal(point.result.observation?.selectedOption, 'ASK');
      assert.equal(point.eventCut, 2); cut = point.eventCut;
      assert.equal(point.commands.length, 1); assert.equal(point.attempts.length, 1);
      assert.equal(point.result.perception?.commands[0]?.actionId, point.commands[0]!.command.action);
      assert.equal(point.result.perception?.commands[0]?.state, 'HANDED_OVER'); consumed = true;
    },
    async beforeFinish() { assert.equal(consumed, true); return [hear('later-task-evidence', at + 5000)]; },
  } });
  assert.equal(result.receipt.nativeCalls, 1); assert.equal(result.receipt.actualSends, 1);
  assert.equal(result.n2.events[0]!.arrivalMs, at);
  assert.deepEqual(result.n2.events.slice(0, cut).map(e => Object.keys(e.groups)), [['native19'], ['B12']]);
  assert.ok(result.n2.events[cut]!.arrivalMs > at + 2000);
  assert.ok(result.input.records.some(r => r.affect.fact.kind === 'said'));
});

test('collector refuses future injections before any Raw call rather than backdating them', async t => {
  const root = mkdtempSync(join(tmpdir(), 'action-value-future-')); t.diagnostic('RETAINED: ' + root);
  const scenario: NativeLoopScenario = { format: 'affect-native-loop/1', sceneId: 'future', familyId: 'f', split: 'train', startMs: 0, endMs: 100,
    schedule: [{ kind: 'decide', id: 'd', atMs: 10,
      decision: { version: 5, z: { THINK: -4, RECALL: -4, SPEAK: -4, ASK: -4, ACT: -4, REST: -4, SILENT: 2 }, payloads: {} },
      outcome: { dispatch: 'handed_over', playbackStartAfterMs: 0, terminalAfterMs: 0, terminal: 'complete' } }] };
  const directory = join(root, 'scene');
  await assert.rejects(collectNativeLoopScene(scenario, { directory, arm: { mode: 'neutral' }, research: {
    async beforeDecision() { return [{ kind: 'heard', id: 'future', atMs: 11, sampleStartMs: 11, sampleEndMs: 11, text: 'Future input.' }]; },
    async afterDecision() { throw new Error('MUST_NOT_SELECT'); }, async beforeFinish() { return []; },
  } }), /RESEARCH_CAUSAL_ROW/);
  const raw = JSON.parse(readFileSync(join(directory, 'raw-evidence.json'), 'utf8'));
  assert.equal(raw.completed, false); assert.deepEqual(raw.posts, []); assert.deepEqual(raw.decisions, []);
});

test('collector world bridge traverses actual DSP, native Host and delayed task evidence without a model', {
  skip: !process.env.ACTION_VALUE_PYTHON || !process.env.ACTION_VALUE_EDGE_SOURCE,
}, async t => {
  const root = process.env.ACTION_VALUE_COLLECTOR_FIXTURE_OUTPUT ?? mkdtempSync(join(tmpdir(), 'action-value-world-'));
  if (process.env.ACTION_VALUE_COLLECTOR_FIXTURE_OUTPUT) mkdirSync(root);
  t.diagnostic('RETAINED: ' + root); const start = performance.now(), check = () => assert.ok(performance.now() - start < 60000);
  const bridge = worldBridge(process.env.ACTION_VALUE_PYTHON!, process.env.ACTION_VALUE_EDGE_SOURCE!, root, check);
  let complete = false;
  try {
    const meta = await bridge.request('meta'); assert.equal(meta.sourceVersions?.native19, 'core-native19/1');
    const rows = await bridge.request('list', { split: 'train' }); assert.equal(rows.specs?.length, 96);
    const result = await collectTaskScene(rows.specs![0]!, bridge, join(root, 'scene'), null, check);
    assert.equal(result.native.nativeCalls, 6); assert.equal(result.numeric.decisions.length, 6);
    assert.equal(result.metrics.unknownDecisions, 0); assert.equal(result.metrics.allReturnsKnown, true);
    assert.deepEqual(result.numeric.events.slice(0, 3).map(e => Object.keys(e.groups)), [['native19'], ['B12'], ['D6']]);
    assert.equal(result.numeric.events[0]!.arrivalMs, 1_000_000);
    assert.equal(result.numeric.events[1]!.groups.B12!.ageMs, 0);
    assert.equal(result.numeric.events[1]!.groups.B12!.values[0], -4);
    assert.ok(result.numeric.events[2]!.groups.D6!.ageMs! >= 0);
    assert.ok(result.numeric.decisions.every(d => d.pointIndex >= 0 && d.rewardInterval.coverageRef.length > 0));
    assert.equal(result.numeric.decisions.at(-1)!.rewardInterval.terminal, true);
    complete = true;
  } finally { await bridge.close(complete); }
  const processResult = JSON.parse(readFileSync(join(root, 'world-process.json'), 'utf8'));
  assert.equal(processResult.spawnedPid, processResult.reportedPid); assert.equal(processResult.code, 0);
  assert.equal(processResult.signal, null);
});
