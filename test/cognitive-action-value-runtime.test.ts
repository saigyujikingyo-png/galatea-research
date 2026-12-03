import assert from 'node:assert/strict';
import { createHash } from 'node:crypto';
import { mkdtempSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import test from 'node:test';
import type { TestContext } from 'node:test';
import { liveNetworkN2TensorLayout, loadLiveNetworkN2 } from '../src/affect-live-network-n2.ts';
import type { LiveNetworkN2Weights } from '../src/affect-live-network-n2.ts';
import { NATIVE_N2_SOURCE_VERSION } from '../src/affect-feature-input.ts';
import { actionValueTensorLayout, loadActionValue } from '../src/cognitive-action-value.ts';
import type { ActionValueGoal, ActionValueWeights } from '../src/cognitive-action-value.ts';
import { captureCognitiveCycleConfig, createCognitiveCycleRuntime } from '../src/cognitive-cycle-runtime.ts';
import type { CognitiveCycleConfig, CognitiveDecisionTrace, CognitiveNativeSources } from '../src/cognitive-cycle-runtime.ts';
import { DECISION_OPTIONS } from '../src/cognitive-decision-codec.ts';
import { MODEL_ONLY_DECISION_POLICY } from '../src/cognitive-decision-policy.ts';
import type { DecisionMask } from '../src/cognitive-decision-policy.ts';
import { EDGE_IFACE } from '../src/edge-percept-contract.ts';
import { createManualLiveChoiceClock } from '../src/passive-time.ts';
import { createPerceptualCycle } from '../src/perceptual-cycle.ts';
import { createSubjectSelfModelCore } from '../src/subject-self-model-core.ts';

function fixtureText(value: unknown): string {
  assert.ok(typeof value === 'string', 'Expected a text-only fixture message.');
  return value;
}

// Invented tiny weights test native consumption, not training or task quality.
const BODY = 'synthetic-value-body', SESSION = 'synthetic-value-session', CLOCK = 'synthetic-value-clock';
const OLD = { explorationTemperature: .2, proactiveThreshold: .8, restBias: .7, verbosity: .6, riskAversion: .3 };
const ALL = Object.fromEntries(DECISION_OPTIONS.map(o => [o, true])) as DecisionMask;
const final = JSON.stringify({ version: 5,
  z: Object.fromEntries(DECISION_OPTIONS.map(o => [o, o === 'SPEAK' ? .05 : o === 'ASK' || o === 'SILENT' ? 0 : -4])),
  payloads: { SPEAK: { mode: 'SAY', say: 'Synthetic action' }, ASK: { mode: 'SAY', say: 'Synthetic question?', purpose: 'clarify_input' } } });
const initialGoal: ActionValueGoal = { id: 'synthetic-task', revision: 1, values: [1, 1, .5, .5] };
function n2(task = false) {
  const shape = { hidden: 1, projection: 1, layers: 1 as const, gainMode: 'fixed' as const,
    ...(task ? { taskFeedbackProfile: 'observed-task-v1' as const } : {}) };
  const layout = liveNetworkN2TensorLayout(shape), last = layout.at(-1)!;
  const bytes = Buffer.alloc((last.offset + last.length) * 4);
  for (const t of layout) if (t.name.endsWith('.tauMs')) bytes.writeFloatLE(10_000, t.offset * 4);
  if (task) {
    const put = (name: string, index: number, value: number) => bytes.writeFloatLE(value, 4 * (layout.find(t => t.name === name)!.offset + index));
    put('groups.T15.weight', 2, 1); put('layers.0.weight_ih', 2, 1); put('heads.weight', 0, 1);
  }
  const sha = createHash('sha256').update(bytes).digest('hex');
  return loadLiveNetworkN2({ format: 'affect-live-n2', ...shape, weightsSha256: sha,
    sourceVersions: { native19: NATIVE_N2_SOURCE_VERSION, B12: 'synthetic-B12', D6: 'synthetic-D6', E64: 'disabled',
      ...(task ? { T15: 'core-task-feedback/1' } : {}) },
    e64Binding: null }, bytes, sha);
}
function q(backbone: LiveNetworkN2Weights, quiet = false, task = false) {
  const layout = actionValueTensorLayout(1, 1), last = layout.at(-1)!;
  const bytes = Buffer.alloc((last.offset + last.length) * 4);
  const put = (name: string, index: number, v: number) => bytes.writeFloatLE(v, 4 * (layout.find(t => t.name === name)!.offset + index));
  if (quiet) put('out.bias', DECISION_OPTIONS.indexOf('SILENT'), 3);
  else {
    put('hidden.weight', task ? 0 : 1, 2); // Task mode reads the same recurrent coordinate; legacy mode tests goal4.
    put('out.weight', DECISION_OPTIONS.indexOf('ASK'), 2);
    put('out.weight', DECISION_OPTIONS.indexOf('SPEAK'), -2);
  }
  const sha = createHash('sha256').update(bytes).digest('hex');
  return loadActionValue({ format: 'cognitive-action-value-v1', hidden: 1, bottleneck: 1,
    goalSchema: 'task-goal4-v1', target: 'monte-carlo', halfLifeMs: 60000, targetScale: 1,
    supportedOptions: DECISION_OPTIONS.filter(o => ['SPEAK', 'ASK', 'SILENT'].includes(o)),
    backbone: { format: backbone.format, weightsSha256: backbone.sha256, manifestSha256: '1'.repeat(64) }, weightsSha256: sha }, bytes, sha);
}
function setup(t: TestContext, options: { quiet?: boolean; fakeValue?: boolean; fakeNetwork?: boolean;
  value?: boolean; predicted?: boolean; utilities?: number; task?: boolean } = {}) {
  let samples = 0;
  const clock = createManualLiveChoiceClock(1000, () => { samples++; });
  const owner = createPerceptualCycle({ instanceDirectory: mkdtempSync(join(tmpdir(), 'native-value-')),
    journalId: 'synthetic-value-journal', body: { body_id: BODY, label: 'Synthetic body' },
    observationVersion: 'V2', affectNetwork: 'n2', ...(options.task ? { taskFeedback: true as const } : {}),
    clock: clock.sample, monotonic: clock.sample, send: () => 'handed_over' });
  t.after(() => owner.close());
  assert.equal(owner.receive({ iface: EDGE_IFACE, kind: 'link_echo', body_id: BODY, session: SESSION, seq: 1,
    nonce: owner.probe().nonce, clocks: { [CLOCK]: 100 } }).outcome, 'ADMITTED');
  assert.equal(owner.receive({ iface: EDGE_IFACE, kind: 'observed', sense: 'mic', body_id: BODY, session: SESSION, seq: 2,
    artifact: { asr: 'synthetic' }, label_ns: 'synthetic', calib: { asr: 'synthetic' }, t_start: 99, t_end: 100,
    clock: CLOCK, clock_unc: 0, valid_until: null, stage: 'final', segment: 1, content: 'Synthetic words', confidence: .8,
    alternatives: [], lang: 'en', affect_other: null, events: [], track_id: null, speaker_hyp: null,
    addressed: { value: 'to_her', confidence: .9 }, retain: 'text', self_output: false, raw_ref: null }).outcome, 'ADMITTED');
  const weights = n2(options.task), values = q(weights, options.quiet, options.task);
  let goal = initialGoal, selfHook: (() => void) | null = null;
  if (options.task) owner.observeTaskFeedback!({ schema: 'task-feedback-v1', kind: 'goal_set',
    sourceRef: { sourceId: 'synthetic-task', observationId: 'initial-goal' }, goal, previousGoal: null });
  const self = createSubjectSelfModelCore({ identity: { coreId: 'synthetic-value-self', primaryLanguage: 'en', facts: [],
    scopeIdentity: { tenantId: 'synthetic', subjectId: 'synthetic', personaId: 'synthetic', relationshipId: 'synthetic' } } });
  const config: CognitiveCycleConfig = { context: { strategy: 'structured', maxInputTokens: 8192,
    maxMessageBytes: 65536, tokenizerId: 'synthetic', countMessages: () => 1 },
    self: () => { selfHook?.(); return self.context({ kind: 'identity' }); }, perception: owner.port, diagnostics: { maxBytes: 65536, version: 'V2' },
    decision: { parameters: { ...MODEL_ONLY_DECISION_POLICY, selection: 'top' }, seed: 17,
      read: () => ({ modulation: OLD, initiative: false,
        ...(options.utilities === undefined ? {} : { opportunityUtilities: Object.fromEntries(DECISION_OPTIONS.map(o => [o, options.utilities])) as never }) }),
      affect: { mode: 'network-n2', weights: options.fakeNetwork ? structuredClone(weights) : weights,
        ...(options.predicted ? {} : { usePredictedModulation: false }) } },
    ...(options.value === false ? {} : { actionValue: { weights: options.fakeValue ? structuredClone(values) : values, goal: () => goal } }) };
  const captured = captureCognitiveCycleConfig(config), runtime = createCognitiveCycleRuntime(captured);
  const sources: CognitiveNativeSources = { run: { id: 'synthetic-run', generation: 1, consentRevision: 1, runtimeEpoch: 1, artifactId: null },
    asOf: 1000, refs: [], dependencyRefs: [], memories: [], current: () => true, timeCurrent: () => true,
    complete() { throw new Error('NO_RECALL'); } };
  const snapshot = owner.port.capture();
  const prepare = (id = 'request', view = snapshot) => runtime.prepare({ requestId: id, sources,
    protocolMessages: [{ role: 'system', content: 'Synthetic protocol' }], currentInput: null, think: null,
    body: null, readMail: false, callsRemaining: 8, perception: view });
  const choose = (p: ReturnType<typeof prepare>, mask = ALL) => {
    const observed: { decision: CognitiveDecisionTrace | null } = { decision: null };
    return { selected: runtime.choose(final, p, mask, false, observed, snapshot), observed };
  };
  return { config, captured, runtime, prepare, choose, owner, snapshot, onSelf: (fn: (() => void) | null) => { selfHook = fn; }, samples: () => samples, setGoal: (g: ActionValueGoal) => { goal = g; } };
}

test('same native representation plus changed goal changes bounded option values, with no second clock read', t => {
  const r = setup(t), before = r.samples(), first = r.prepare();
  assert.equal(r.samples(), before); assert.deepEqual(first.policy.modulation, OLD);
  assert.equal(first.actionValue?.source, 'learned-option-value'); assert.equal(first.actionValue?.asOfMs, 1_000_000);
  assert.equal(r.choose(first).selected?.selected?.option, 'ASK');
  r.setGoal({ ...initialGoal, revision: 2, values: [-1, 1, .5, .5] });
  const second = r.prepare('revised');
  assert.deepEqual(second.messages, first.messages); assert.equal(r.samples(), before);
  assert.equal(r.choose(second).selected?.selected?.option, 'SPEAK');
  assert.equal(first.current(), false); assert.equal(second.current(), true);
});

test('goal capture survives caller mutation, invalid/revised goal invalidates prepared choice', t => {
  const r = setup(t); const values: [number, number, number, number] = [1, 1, .5, .5];
  r.setGoal({ ...initialGoal, values }); const p = r.prepare();
  values[0] = -1;
  assert.deepEqual(p.actionValue?.goal.values, [1, 1, .5, .5]); assert.equal(p.current(), false);
  r.setGoal({ ...initialGoal, values: [1, NaN, .5, .5] }); assert.equal(p.current(), false);
});

test('Q respects original masks, utility clamp and fixed opportunity weight', t => {
  const r = setup(t, { utilities: .9 }), p = r.prepare(), choice = r.choose(p, { ...ALL, ASK: false });
  assert.equal(p.policy.opportunityUtilities?.ASK, 1);
  assert.notEqual(choice.selected?.selected?.option, 'ASK');
  for (const bias of Object.values(choice.selected!.biases)) assert(Math.abs(bias) <= .25);
  const all = r.choose(p, Object.fromEntries(DECISION_OPTIONS.map(o => [o, false])) as DecisionMask);
  assert.equal(all.selected?.status, 'NO_SELECTION');
});

test('absent or forged Q does not contribute values, and unavailable native network cannot issue a Q read', t => {
  const base = setup(t, { value: false }), b = base.prepare();
  assert.equal(b.actionValue, undefined); assert.equal(b.policy.opportunityUtilities, undefined);
  for (const opts of [{ fakeValue: true }, { fakeNetwork: true }]) {
    const r = setup(t, opts), p = r.prepare();
    assert.equal(p.actionValue?.source, 'unavailable'); assert.equal(p.actionValue?.weightsSha256, null);
    assert.equal(p.policy.opportunityUtilities, undefined); assert.deepEqual(p.policy.modulation, OLD);
    assert.deepEqual(r.choose(p).selected, base.choose(b).selected);
  }
});

test('disabled forecast modulation preserves baseline and does not turn useful Q waiting into forecast quiet fallback', t => {
  const r = setup(t, { quiet: true });
  for (let i = 0; i < 5; i++) {
    const p = r.prepare('wait-' + i), result = r.choose(p);
    assert.equal(result.selected?.selected?.option, 'SILENT');
    assert.equal(result.observed.decision?.affect?.quietStreakAfter, 0);
    assert.equal(result.observed.decision?.affect?.fallback, null);
    assert.equal(result.observed.decision?.affect?.usePredictedModulation, false);
    assert.equal(result.observed.decision?.actionValue?.source, 'learned-option-value');
  }
});

test('option-value runtime requires native n2 and the modulation switch is n2-only', t => {
  const r = setup(t);
  assert.throws(() => createCognitiveCycleRuntime({ ...r.config,
    decision: { ...r.config.decision, affect: { mode: 'off' } } }), /COGNITIVE_CYCLE_UNAVAILABLE/);
  assert.throws(() => captureCognitiveCycleConfig({ ...r.config, decision: { ...r.config.decision,
    affect: { mode: 'off', usePredictedModulation: false } as never } }), /COGNITIVE_CYCLE_UNAVAILABLE/);
});


test('observed task results change the original recurrent state and Q head, with no duplicate assimilation', t => {
  const r = setup(t, { task: true });
  const zero = r.prepare(); assert.equal(zero.actionValue!.values!.ASK, 0);
  const outcome = (id: string, status: string) => ({ schema: 'task-feedback-v1', kind: 'task_result',
    sourceRef: { sourceId: 'synthetic-task', observationId: id }, goal: initialGoal, status, cause: null });
  r.owner.observeTaskFeedback!(outcome('positive', 'achieved'));
  const firstSnapshot = r.owner.port.capture(), samples = r.samples(), positive = r.prepare('positive', firstSnapshot);
  assert.equal(r.samples(), samples); assert.equal(positive.actionValue!.source, 'learned-option-value');
  assert(positive.actionValue!.values!.ASK > 0); assert(positive.actionValue!.values!.SPEAK < 0);
  const duplicate = r.owner.observeTaskFeedback!(outcome('positive', 'achieved'));
  assert.equal(duplicate.outcome, 'DUPLICATE');
  const again = r.prepare('again', firstSnapshot); assert.deepEqual(again.actionValue, positive.actionValue);
  r.owner.observeTaskFeedback!(outcome('negative', 'not-achieved'));
  const negative = r.prepare('negative', r.owner.port.capture());
  assert(negative.actionValue!.values!.ASK < 0); assert(negative.actionValue!.values!.SPEAK > 0);
  const positiveTask = positive.messages.filter(m => fixtureText(m.content).includes('"task_results":'));
  const negativeTask = negative.messages.filter(m => fixtureText(m.content).includes('"task_results":'));
  assert.equal(positiveTask.length, 1); assert.equal(negativeTask.length, 1);
  const beforeObservation = JSON.parse(fixtureText(positiveTask[0]!.content)), afterObservation = JSON.parse(fixtureText(negativeTask[0]!.content));
  assert.equal(beforeObservation.now.task_results.length, 1); assert.equal(afterObservation.now.task_results.length, 2);
  assert.equal(beforeObservation.now.task_results[0].task_result, 'The current goal was observed as achieved.');
  assert.equal(afterObservation.now.task_results[1].task_result, 'The current goal was observed as not achieved.');
  delete beforeObservation.now.task_results; delete afterObservation.now.task_results;
  assert.deepEqual(afterObservation, beforeObservation);
  assert.deepEqual(negative.messages.filter(m => !fixtureText(m.content).includes('"task_results":')),
    positive.messages.filter(m => !fixtureText(m.content).includes('"task_results":'))); // Only the original observed task context changes.
});

test('task-enabled preparation rejects a goal changed by a self callback after the original capture', t => {
  const r = setup(t, { task: true }), next: ActionValueGoal = { ...initialGoal, revision: 2, values: [-1, 1, .5, .5] };
  r.onSelf(() => {
    r.onSelf(null); r.setGoal(next);
    r.owner.observeTaskFeedback!({ schema: 'task-feedback-v1', kind: 'goal_set',
      sourceRef: { sourceId: 'synthetic-task', observationId: 'revised-goal' }, goal: next,
      previousGoal: { id: initialGoal.id, revision: initialGoal.revision } });
  });
  assert.throws(() => r.prepare(), /COGNITIVE_CYCLE_UNAVAILABLE/);
  const fresh = r.prepare('fresh', r.owner.port.capture());
  assert.equal(fresh.actionValue!.goal.revision, 2); assert.equal(fresh.actionValue!.source, 'learned-option-value');
  assert.equal(fresh.current(), true);
});
