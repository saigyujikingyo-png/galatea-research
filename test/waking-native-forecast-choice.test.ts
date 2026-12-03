import assert from 'node:assert/strict';
import { createHash } from 'node:crypto';
import { mkdtempSync, readFileSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import test from 'node:test';
import type { TestContext } from 'node:test';
import { loadWakingAffectProfile, WAKING_AFFECT_POLICY } from '../examples/cp1-waking-affect-profile.ts';
import { NATIVE_N2_SOURCE_VERSION } from '../src/affect-feature-input.ts';
import { loadLiveNetwork, readLiveNetwork, startLiveNetwork } from '../src/affect-live-network.ts';
import type { LiveNetworkWeights } from '../src/affect-live-network.ts';
import { liveNetworkN2TensorLayout, loadLiveNetworkN2 } from '../src/affect-live-network-n2.ts';
import type { LiveNetworkN2Weights } from '../src/affect-live-network-n2.ts';
import { LIVE_AFFECT_NEUTRAL_MODULATION } from '../src/affect-live-state.ts';
import { actionValueV2TensorLayout, loadActionValueV2 } from '../src/cognitive-action-value-v2.ts';
import type { ActionValueV2Weights } from '../src/cognitive-action-value-v2.ts';
import { captureCognitiveCycleConfig, createCognitiveCycleRuntime } from '../src/cognitive-cycle-runtime.ts';
import type { CognitiveDecisionTrace, CognitiveNativeSources } from '../src/cognitive-cycle-runtime.ts';
import { DECISION_OPTIONS } from '../src/cognitive-decision-codec.ts';
import type { DecisionMask } from '../src/cognitive-decision-policy.ts';
import { EDGE_IFACE } from '../src/edge-percept-contract.ts';
import { createManualLiveChoiceClock } from '../src/passive-time.ts';
import { captureNativeWakingLink, createPerceptualCycle, projectNativeBodyVisualSleep } from '../src/perceptual-cycle.ts';
import { createSubjectSelfModelCore } from '../src/subject-self-model-core.ts';
import { createWakingNativeForecast } from '../src/waking-native-forecast.ts';

const sha = (bytes: Uint8Array) => createHash('sha256').update(bytes).digest('hex');
const neutral = LIVE_AFFECT_NEUTRAL_MODULATION;
const mask = Object.fromEntries(DECISION_OPTIONS.map(o => [o, o === 'REST' || o === 'SILENT'])) as DecisionMask;
const goal = { id: 'synthetic-goal', revision: 1, values: [1, .5, .25, 0] as const };

type Models = { backbone: LiveNetworkN2Weights; value: ActionValueV2Weights; forecast: LiveNetworkWeights };

function syntheticForecast() {
  // H=1. The candidate sees both addressed (column 0) and elapsed time (column 19).
  const wih = Array<number>(60).fill(0); wih[40] = 1; wih[59] = 2;
  const values = [...wih, ...Array<number>(9).fill(0), 60_000, 2, 0, 0, 0, 0, 0];
  const bytes = Buffer.alloc(4 * values.length);
  values.forEach((v, i) => bytes.writeFloatLE(v, 4 * i));
  return loadLiveNetwork({ format: 'affect-live-n1', hidden: 1, inputs: 20, weightsSha256: sha(bytes) }, bytes, sha(bytes));
}

function tensors(layout: readonly { name: string; offset: number; length: number }[]) {
  const bytes = Buffer.alloc(layout.reduce((size, row) => size + row.length, 0) * 4);
  return { bytes, set(name: string, at: number, value: number) {
    const row = layout.find(item => item.name === name); assert(row && at >= 0 && at < row.length);
    bytes.writeFloatLE(value, (row.offset + at) * 4);
  } };
}

// Portable nonzero P16, value and native20 fixtures. The optional test below uses the supervised files.
function syntheticModels(): Models {
  const shape = { hidden: 1, projection: 1, layers: 1 as const, gainMode: 'fixed' as const, physiologyProfile: 'P16-v1' as const };
  const p = tensors(liveNetworkN2TensorLayout(shape));
  p.set('layers.0.tauMs', 0, 60_000); p.set('groups.P16.weight', 0, 2); p.set('layers.0.weight_ih', 2, 1);
  const backbone = loadLiveNetworkN2({ format: 'affect-live-n2', ...shape, weightsSha256: sha(p.bytes),
    measurementProfile: 'source-sample-v1', physiologyMaxAgeMs: 30_000,
    sourceVersions: { native19: NATIVE_N2_SOURCE_VERSION, P16: 'core-physiology/1', B12: 'synthetic-b',
      D6: 'synthetic-d', E64: 'disabled' }, e64Binding: null }, p.bytes, sha(p.bytes));
  const q = tensors(actionValueV2TensorLayout(1, 1));
  q.set('hidden.weight', 0, .75); q.set('out.weight', 0, .5); q.set('out.weight', 1, .25);
  const value = loadActionValueV2({ format: 'cognitive-action-value-v2', hidden: 1, bottleneck: 1,
    goalSchema: 'task-goal4-v1', candidateProfile: 'act-kind-v1',
    taskTarget: { kind: 'same-goal-monte-carlo', halfLifeMs: 60_000, targetScale: 1 },
    physiologyTarget: { kind: 'continuous-physiology-v1', halfLifeMs: 1_200_000, horizonMs: 2_400_000, targetScale: 2 },
    supportedTaskOptions: DECISION_OPTIONS, supportedPhysiologyOptions: DECISION_OPTIONS,
    backbone: { format: backbone.format, physiologyProfile: 'P16-v1', manifestSha256: '1'.repeat(64),
      weightsSha256: backbone.sha256 }, weightsSha256: sha(q.bytes) }, q.bytes, sha(q.bytes));
  return { backbone, value, forecast: syntheticForecast() };
}

function fixture(t: TestContext, models: Models, enabled: boolean) {
  const clock = createManualLiveChoiceClock(1000);
  const body = { body_id: 'synthetic-forecast-body', label: 'Synthetic body' };
  const owner = createPerceptualCycle({ instanceDirectory: mkdtempSync(join(tmpdir(), 'native-forecast-')), journalId: 'forecast',
    body, observationVersion: 'V2', affectNetwork: 'n2', physiology: true, taskFeedback: true,
    clock: clock.sample, monotonic: clock.sample, send: () => 'not_sent' });
  t.after(() => owner.close());
  const self = createSubjectSelfModelCore({ identity: { coreId: 'forecast', primaryLanguage: 'en', facts: [],
    scopeIdentity: { tenantId: 'synthetic', subjectId: 'synthetic', personaId: 'synthetic', relationshipId: 'synthetic' } } });
  const runtime = createCognitiveCycleRuntime(captureCognitiveCycleConfig({
    perception: owner.port, diagnostics: { maxBytes: 65536, version: 'V2' },
    self: () => self.context({ kind: 'identity' }),
    context: { strategy: 'structured', maxInputTokens: 8192, maxMessageBytes: 65536, tokenizerId: 'synthetic', countMessages: () => 1 },
    decision: { parameters: WAKING_AFFECT_POLICY, seed: 11, read: () => ({ modulation: neutral, initiative: false }),
      affect: { mode: 'network-n2', weights: models.backbone, usePredictedModulation: false,
        ...(enabled ? { nativeForecast: { weights: models.forecast, wake: () => captureNativeWakingLink(owner.port) } } : {}) } },
    actionValueV2: { weights: models.value, goal: () => goal },
  }));
  t.after(() => runtime.dispose());
  const sources: CognitiveNativeSources = { run: { id: 'run', generation: 1, consentRevision: 1, runtimeEpoch: 1, artifactId: null },
    asOf: 1000, refs: [], dependencyRefs: [], memories: [], current: () => true, timeCurrent: () => true,
    complete() { throw new Error('unexpected recall'); } };
  let session = 'synthetic-first', seq = 0;
  function echo(id: string) {
    session = id; seq = 0;
    assert.equal(owner.receive({ iface: EDGE_IFACE, kind: 'link_echo', body_id: body.body_id, session, seq: ++seq,
      clocks: { edge: clock.read() - 900 }, nonce: owner.probe().nonce }).outcome, 'ADMITTED');
  }
  function addressed(at: number) {
    clock.advanceTo(at);
    assert.equal(owner.receive({ iface: EDGE_IFACE, kind: 'observed', sense: 'mic', body_id: body.body_id, session, seq: ++seq,
      artifact: { asr: 'synthetic' }, label_ns: 'synthetic', calib: {}, clock: 'edge', clock_unc: 0,
      t_start: at - 900.25, t_end: at - 900, valid_until: null, stage: 'final', segment: seq, content: 'Synthetic words.',
      confidence: 1, alternatives: [], lang: 'en', affect_other: null, events: [], track_id: null, speaker_hyp: null,
      addressed: { value: 'to_her', confidence: 1 }, retain: 'text', self_output: false, raw_ref: null }).outcome, 'ADMITTED');
  }
  echo(session);
  assert.equal(owner.observeTaskFeedback!({ schema: 'task-feedback-v1', kind: 'goal_set', goal, previousGoal: null,
    sourceRef: { sourceId: 'synthetic-task', observationId: 'start' } }).outcome, 'ADMITTED');
  assert.equal(owner.observePhysiology!({ sourceVersion: 'core-physiology/1', ownerEpoch: 'synthetic', clockDomain: 'fixture',
    configDigest: 'a'.repeat(64), sampleSeq: 1, atMs: 1_000_000,
    values: [.8, .4, 0, 1, .1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0], known: Array(16).fill(true) }), 'APPLIED');
  function prepare(requestId: string) {
    const view = owner.port.capture();
    const p = runtime.prepare({ requestId, sources, protocolMessages: [{ role: 'system', content: 'Synthetic.' }],
      currentInput: null, body: null, think: null, readMail: false, callsRemaining: 1, perception: view });
    return { messages: p.messages, choose(restZ: number) {
      const z = Object.fromEntries(DECISION_OPTIONS.map(o => [o, o === 'REST' ? restZ : o === 'SILENT' ? 0 : 4]));
      const observed: { decision: CognitiveDecisionTrace | null } = { decision: null };
      assert.equal(runtime.choose(JSON.stringify({ version: 5, z, payloads: {} }), p, mask, false, observed, view)?.status, 'SELECTED');
      assert(observed.decision); return observed.decision;
    } };
  }
  return { clock, addressed, echo, prepare, sleep: (asleep: boolean) => projectNativeBodyVisualSleep(owner.port, asleep) };
}

function paired(t: TestContext, models: Models) {
  const on = fixture(t, models, true), off = fixture(t, models, false);
  const old = on.prepare('already-prepared');
  assert.equal(on.prepare('cold-reference').choose(0).nativeForecast?.status, 'at-rest');
  on.addressed(1002); off.addressed(1002);
  const a = on.prepare('matched'), b = off.prepare('matched'), delayed = on.prepare('waiting-for-model');
  const base = off.prepare('neutral-reference').choose(0);
  // Fix a near-boundary N margin using ONLY the neutral P16/Q biases. Both arms get this identical N reply.
  const restZ = .002 + base.selection.biases.SILENT - base.selection.biases.REST;
  const [active, control] = [a.choose(restZ), b.choose(restZ)];
  assert.deepEqual(a.messages, b.messages);
  assert.deepEqual(active.selection.effectiveMask, mask); assert.deepEqual(control.selection.effectiveMask, mask);
  assert.equal(active.affect?.usePredictedModulation, false); assert.deepEqual(active.affect?.predictions, control.affect?.predictions);
  assert.equal(active.affect?.weightsSha256, models.backbone.sha256);
  assert.equal(active.actionValueV2?.weightsSha256, models.value.sha256); assert.equal(active.actionValueV2?.source, 'learned-candidate-value');
  assert.deepEqual(active.actionValueV2, control.actionValueV2); assert.deepEqual(active.opportunityUtilities, control.opportunityUtilities);
  assert(active.actionValueV2?.values?.task && active.actionValueV2.values.physiology);
  assert(Object.values(active.actionValueV2.values.combined).some(x => x !== 0));
  assert.equal(control.nativeForecast, undefined); assert.deepEqual(control.modulation, neutral);
  assert.equal(active.nativeForecast?.status, 'applied'); assert.equal(active.nativeForecast.weightsSha256, models.forecast.sha256);
  assert.equal(active.nativeForecast.eventCount, 1); assert.equal(active.nativeForecast.asOfMs, 1_002_000);
  assert.equal(active.nativeForecast.predictions.length, 3); assert.deepEqual(active.nativeForecast.modulation, active.modulation);
  const restChange = active.modulation.restBias - neutral.restBias;
  assert(Math.abs(active.selection.biases.REST - control.selection.biases.REST - restChange) < 1e-12);
  assert(Math.abs(active.selection.biases.SILENT - control.selection.biases.SILENT - .5 * restChange) < 1e-12);
  assert.equal(control.selection.selected?.option, 'REST'); assert.equal(active.selection.selected?.option, 'SILENT');
  assert.equal(active.nativeForecast.neutralChoice, 'REST');
  assert.equal(active.affect?.neutralChoice, 'SILENT'); // The disabled P16 forecast gets no credit for the flip.
  t.diagnostic('matched native20 ' + JSON.stringify({ weights: models.forecast.sha256, restZ,
    neutral: [restZ + control.selection.biases.REST, control.selection.biases.SILENT],
    addressed: [restZ + active.selection.biases.REST, active.selection.biases.SILENT], modulation: active.modulation }));
  const oldChoice = old.choose(restZ);
  assert.equal(oldChoice.nativeForecast?.eventCount, 0); assert.deepEqual(oldChoice.modulation, neutral);
  on.addressed(1003);
  assert.equal(on.prepare('after-new-input').choose(restZ).nativeForecast?.eventCount, 2);
  assert.deepEqual(delayed.choose(restZ).nativeForecast, active.nativeForecast);
  return { on, restZ };
}

test('addressed input changes the legal native choice with one fixed P16/Q pair and immutable prepared cuts', t => {
  const { on, restZ } = paired(t, syntheticModels());
  const held = on.prepare('before-sleep'), previousWake = on.prepare('decide-after-rewake');
  on.sleep(true);
  const sleeping = held.choose(restZ); assert.deepEqual(sleeping.modulation, neutral);
  assert.equal(sleeping.nativeForecast?.status, 'unavailable'); assert.equal(sleeping.selection.selected?.option, 'REST');
  on.clock.advanceTo(1004); on.sleep(false);
  assert.equal(previousWake.choose(restZ).nativeForecast?.status, 'unavailable');
  const cold = on.prepare('new-awake-period').choose(restZ);
  assert.equal(cold.nativeForecast?.status, 'at-rest'); assert.equal(cold.nativeForecast?.eventCount, 0);
  on.addressed(1005);
  const beforeReconnect = on.prepare('old-link');
  assert.equal(on.prepare('same-link-reference').choose(restZ).nativeForecast?.status, 'applied');
  on.echo('synthetic-second');
  const revoked = beforeReconnect.choose(restZ);
  assert.equal(revoked.nativeForecast?.status, 'unavailable'); assert.deepEqual(revoked.modulation, neutral);
});

test('repeated early reads cannot admit a future waking period or change the first native20 gap', () => {
  const weights = syntheticForecast(), wake = () => ({ sinceMs: 1000, generation: 1, current: () => true });
  const first = createWakingNativeForecast({ weights, wake }), sampled = createWakingNativeForecast({ weights, wake });
  assert.equal(sampled.capture(999), null); assert.equal(sampled.capture(999), null);
  assert.equal(sampled.capture(2500)?.trace.eventCount, 0);
  const event = { kind: 'addressed' as const, tMs: 5000 };
  for (const owner of [first, sampled]) owner.consume({ asOfMs: 5000, events: [event], overflow: false });
  // The canonical native20 encoder must see a 4 s first-event gap under either read schedule.
  const original = readLiveNetwork(weights, startLiveNetwork(weights, 1000), 5000, [event]).session;
  for (const owner of [first, sampled]) {
    const actual = owner.capture(5000)?.trace; assert(actual);
    assert.deepEqual(actual.predictions, original.predictions); assert.deepEqual(actual.modulation, original.modulation);
  }
});

const trainedSpec = process.env.WAKING_NATIVE_FORECAST_SPEC;
function trainedModels(): Models {
  const profile = loadWakingAffectProfile(JSON.parse(readFileSync(trainedSpec!, 'utf8')));
  assert(profile.nativeForecast && profile.value);
  assert.equal(profile.nativeForecast.sha256, 'e0a8e4755c86c9965aa6a71b9b9b2f12e21fd9dc8832b5edfdf1cea7b6c96fa3');
  assert.equal(profile.backbone.sha256, 'f1e9ea45af7a0dc67635c4c487fab62125397d7610ecc200fde1d708566580c4');
  assert.equal(profile.value.sha256, '37eaaba45988dbf272c760893a181dd87b44fac144cd9df71a807daf90a4a792');
  return { backbone: profile.backbone, value: profile.value, forecast: profile.nativeForecast };
}
test('the frozen supervised native20 forecast changes a choice alongside the original trained 05 P16 and Q', { skip: !trainedSpec }, t => {
  paired(t, trainedModels());
});

test('after reconnect the native20 forecast consumes only new addressed facts while the original P16 remains in fallback', t => {
  for (const models of [syntheticModels(), ...(trainedSpec ? [trainedModels()] : [])]) {
    const f = fixture(t, models, true);
    f.addressed(1002);
    const old = f.prepare('old-link-waiting');
    assert.equal(f.prepare('old-link-reference').choose(.002).nativeForecast?.status, 'applied');
    f.clock.advanceTo(1003); f.echo('synthetic-reconnected');
    f.addressed(1005);
    const fresh = f.prepare('first-new-link-event').choose(.002);
    assert.equal(fresh.affect?.source, 'neutral'); assert(fresh.affect.fallback);
    assert.equal(fresh.actionValueV2?.source, 'unavailable');
    assert.equal(fresh.nativeForecast?.status, 'applied'); assert.equal(fresh.nativeForecast.eventCount, 1);
    const canonical = readLiveNetwork(models.forecast, startLiveNetwork(models.forecast, 1_003_000), 1_005_000,
      [{ kind: 'addressed', tMs: 1_005_000 }]).session;
    assert.deepEqual(fresh.nativeForecast.predictions, canonical.predictions);
    assert.deepEqual(fresh.modulation, canonical.modulation);
    assert.equal(fresh.nativeForecast.neutralChoice, 'REST'); assert.equal(fresh.selection.selected?.option, 'SILENT');
    const revoked = old.choose(.002); assert.equal(revoked.nativeForecast?.status, 'unavailable'); assert.deepEqual(revoked.modulation, neutral);
    t.diagnostic('reconnected native20 ' + JSON.stringify({ weights: models.forecast.sha256,
      eventCount: fresh.nativeForecast.eventCount, p16: fresh.affect.fallback.reason, q: fresh.actionValueV2.source,
      restScore: .002 + fresh.selection.biases.REST, silentScore: fresh.selection.biases.SILENT }));
  }
});
