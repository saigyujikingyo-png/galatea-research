import assert from 'node:assert/strict';
import { createHash } from 'node:crypto';
import { mkdtempSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import test from 'node:test';
import type { TestContext } from 'node:test';
import { loadLiveNetwork, readLiveNetwork, startLiveNetwork } from '../src/affect-live-network.ts';
import type { LiveNetworkWeights } from '../src/affect-live-network.ts';
import { LIVE_AFFECT_NEUTRAL_MODULATION } from '../src/affect-live-state.ts';
import { liveNetworkN2TensorLayout, loadLiveNetworkN2 } from '../src/affect-live-network-n2.ts';
import { NATIVE_N2_SOURCE_VERSION } from '../src/affect-feature-input.ts';
import { captureCognitiveCycleConfig, createCognitiveCycleRuntime } from '../src/cognitive-cycle-runtime.ts';
import type { CognitiveCycleConfig, CognitiveDecisionTrace, CognitiveNativeSources } from '../src/cognitive-cycle-runtime.ts';
import { DECISION_OPTIONS } from '../src/cognitive-decision-codec.ts';
import { MODEL_ONLY_DECISION_POLICY } from '../src/cognitive-decision-policy.ts';
import type { DecisionMask, DecisionPolicyParameters } from '../src/cognitive-decision-policy.ts';
import { EDGE_IFACE } from '../src/edge-percept-contract.ts';
import type { EffectorCommand, HeardRecord, SayCommand } from '../src/edge-percept-contract.ts';
import { createManualLiveChoiceClock } from '../src/passive-time.ts';
import { consumeNativePerceptualAffect, createPerceptualCycle } from '../src/perceptual-cycle.ts';
import type { PerceptualCycle, PerceptualCycleOptions } from '../src/perceptual-cycle.ts';
import { createSubjectSelfModelCore } from '../src/subject-self-model-core.ts';

const BODY = 'network-synthetic-body', SESSION = 'network-synthetic-session', CLOCK = 'network-synthetic-clock';
const OLD = { explorationTemperature: .2, proactiveThreshold: .8, restBias: .7, verbosity: .6, riskAversion: .3 };
const ALL = Object.fromEntries(DECISION_OPTIONS.map(option => [option, true])) as DecisionMask;
const NONE = Object.fromEntries(DECISION_OPTIONS.map(option => [option, false])) as DecisionMask;
const quietPolicy: DecisionPolicyParameters = { ...MODEL_ONLY_DECISION_POLICY, selection: 'top',
  weights: { ...MODEL_ONLY_DECISION_POLICY.weights, SILENT: [0, 0, 0, -1, 1] } };
const final = JSON.stringify({ version: 5, z: Object.fromEntries(DECISION_OPTIONS.map(o => [o, o === 'SPEAK' ? .05 : o === 'SILENT' ? 0 : -4])),
  payloads: { SPEAK: { mode: 'SAY', say: 'Synthetic output' } } });
function weights() {
  // One synthetic GRU unit: addressed drives the candidate; all three readouts respond. No learned artifact.
  const wih = Array<number>(60).fill(0); wih[40] = 2;
  const data = Float32Array.from([...wih, 0, 0, 0, 0, 0, 0, 0, 0, 0, 60_000, 4, 4, 4, -1, -1, -1]);
  const bytes = new Uint8Array(data.buffer), sha = createHash('sha256').update(bytes).digest('hex');
  return loadLiveNetwork({ format: 'affect-live-n1', hidden: 1, inputs: 20, weightsSha256: sha }, bytes, sha);
}
function heard(seq: number, patch: Partial<HeardRecord> = {}): HeardRecord {
  return { iface: EDGE_IFACE, kind: 'observed', sense: 'mic', body_id: BODY, session: SESSION, seq,
    artifact: { asr: 'synthetic' }, label_ns: 'synthetic', calib: { asr: 'synthetic' },
    t_start: 99, t_end: 100, clock: CLOCK, clock_unc: 0, valid_until: null, stage: 'final', segment: seq,
    content: 'Synthetic words', confidence: .8, alternatives: [], lang: 'en', affect_other: null, events: [],
    track_id: null, speaker_hyp: null, addressed: { value: 'to_her', confidence: .9 }, retain: 'text', self_output: false, raw_ref: null, ...patch };
}
function fixture(t: TestContext, enabled: boolean | 'n2' = true, handler?: (command: EffectorCommand) => 'handed_over' | 'not_sent', sinkThrows = false) {
  const directory = mkdtempSync(join(tmpdir(), 'network-capture-'));
  t.diagnostic('RETAINED_SYNTHETIC_ROOT: ' + directory);
  let samples = 0;
  const clock = createManualLiveChoiceClock(1000, () => { samples++; });
  const options: PerceptualCycleOptions = { instanceDirectory: directory, journalId: 'network-synthetic-journal',
    body: { body_id: BODY, label: 'Synthetic body' }, observationVersion: 'V2', clock: clock.sample, monotonic: clock.sample,
    send: handler ?? (() => 'handed_over'), ...(enabled ? { affectNetwork: enabled } : {}),
    ...(sinkThrows ? { affectEventSink() { throw new Error('SYNTHETIC_LOG_FAILURE'); } } : {}) };
  const owner = createPerceptualCycle(options); t.after(() => owner.close());
  const connect = (seq = 1) => owner.receive({ iface: EDGE_IFACE, kind: 'link_echo', body_id: BODY, session: SESSION, seq,
    nonce: owner.probe().nonce, clocks: { [CLOCK]: 100 } });
  return { owner, directory, options, clock, connect, samples: () => samples };
}
function configured(f: ReturnType<typeof fixture>, affect?: CognitiveCycleConfig['decision']['affect'], extra: {
  onSelf?: () => void; count?: () => number; parameters?: DecisionPolicyParameters;
} = {}) {
  const self = createSubjectSelfModelCore({ identity: { coreId: 'synthetic-network-self', primaryLanguage: 'en', facts: [],
    scopeIdentity: { tenantId: 'synthetic', subjectId: 'synthetic', personaId: 'synthetic', relationshipId: 'synthetic' } } });
  const config: CognitiveCycleConfig = { context: { strategy: 'structured', maxInputTokens: 8192, maxMessageBytes: 65536,
    tokenizerId: 'synthetic-no-tokenizer-worker', countMessages: () => extra.count?.() ?? 1 },
    self: () => { extra.onSelf?.(); return self.context({ kind: 'identity' }); }, perception: f.owner.port,
    diagnostics: { maxBytes: 65536, version: 'V2' },
    decision: { parameters: extra.parameters ?? MODEL_ONLY_DECISION_POLICY, seed: 17,
      read: () => ({ modulation: OLD, initiative: false }), ...(affect === undefined ? {} : { affect }) } };
  const captured = captureCognitiveCycleConfig(config), runtime = createCognitiveCycleRuntime(captured);
  const sources: CognitiveNativeSources = { run: { id: 'synthetic-run', generation: 1, consentRevision: 1, runtimeEpoch: 1, artifactId: null },
    asOf: 1000, refs: [], dependencyRefs: [], memories: [], current: () => true, timeCurrent: () => true,
    complete() { throw new Error('SYNTHETIC_RECALL_NOT_BOUND'); } };
  const prepare = (snapshot = f.owner.port.capture(), requestId = 'synthetic-request') => runtime.prepare({
    requestId, sources, protocolMessages: [{ role: 'system', content: 'Synthetic protocol.' }],
    currentInput: null, think: null, body: null, readMail: false, callsRemaining: 4, perception: snapshot });
  const choose = (prepared: ReturnType<typeof prepare>, snapshot: ReturnType<typeof f.owner.port.capture>, text = final, mask = ALL) => {
    const observed: { decision: CognitiveDecisionTrace | null } = { decision: null };
    const selected = runtime.choose(text, prepared, mask, false, observed, snapshot);
    return { selected, trace: observed.decision };
  };
  return { config, captured, runtime, prepare, choose };
}

test('network capture requires V2; off/default add no network data or clock reads', t => {
  const a = fixture(t, false), b = fixture(t, false);
  assert.throws(() => createPerceptualCycle({ ...a.options, observationVersion: undefined, affectNetwork: true } as unknown as PerceptualCycleOptions),
    /PERCEPTUAL_OBSERVATION_VERSION/);
  for (const f of [a, b]) { assert.equal(f.connect().outcome, 'ADMITTED'); assert.equal(f.owner.receive(heard(2)).outcome, 'ADMITTED'); }
  const ar = configured(a), br = configured(b, { mode: 'off' });
  const sa = a.owner.port.capture(), sb = b.owner.port.capture(), ap = ar.prepare(sa), bp = br.prepare(sb);
  assert.deepEqual(ap.messages, bp.messages); assert.equal(ap.seed, bp.seed); assert.deepEqual(ap.policy, bp.policy);
  assert.deepEqual(bp.policy.modulation, OLD); assert.equal(a.samples(), b.samples());
  const before = a.samples(); assert.equal(consumeNativePerceptualAffect(a.owner.port, sa), null); assert.equal(a.samples(), before);
  assert.deepEqual(ar.choose(ap, sa), br.choose(bp, sb)); assert.equal(ar.choose(ap, sa).trace?.affect, undefined);
});

test('native snapshot cut retains same-time later events, cannot be forged, and is consumed once without clock reads', t => {
  const f = fixture(t); f.connect(); f.owner.receive(heard(2, { turn: { endProbability: .7, backchannel: false, event: 'ended' } }));
  const first = f.owner.port.capture(); f.owner.receive(heard(3)); const second = f.owner.port.capture();
  const before = f.samples();
  assert.equal(consumeNativePerceptualAffect(f.owner.port, { ...first }), null);
  const a = consumeNativePerceptualAffect(f.owner.port, first)!;
  assert.equal(a.startMs, 1_000_000); assert.equal(a.asOfMs, 1_000_000); assert.equal(a.events.length, 1);
  assert.deepEqual(a.events[0]!.values, { turnEnd: .7 });
  assert.deepEqual(consumeNativePerceptualAffect(f.owner.port, first)!.events, []);
  assert.equal(consumeNativePerceptualAffect(f.owner.port, second)!.events.length, 1);
  assert.equal(f.owner.receive(heard(3)).outcome, 'DUPLICATE');
  const afterDuplicate = f.samples(); assert.deepEqual(consumeNativePerceptualAffect(f.owner.port, second)!.events, []);
  assert.equal(f.samples(), afterDuplicate); assert(afterDuplicate >= before);
});

test('unavailable compilation does not consume; first read starts at original process sample', t => {
  const f = fixture(t); f.connect(); f.owner.receive(heard(2));
  f.clock.advanceTo(1001); const snapshot = f.owner.port.capture(), w = weights();
  let count = 99999; const r = configured(f, { mode: 'network', weights: w }, { count: () => count });
  assert.equal(r.captured.decision.affect?.mode, 'network');
  if (r.captured.decision.affect?.mode === 'network') assert.equal(r.captured.decision.affect.weights, w);
  assert.throws(() => r.prepare(snapshot), /COGNITIVE_CYCLE_UNAVAILABLE/);
  count = 1; const prepared = r.prepare(snapshot), result = r.choose(prepared, snapshot);
  const expected = readLiveNetwork(w, startLiveNetwork(w, 1_000_000), 1_001_000, [{ kind: 'addressed', tMs: 1_000_000 }]);
  assert.deepEqual(prepared.policy.modulation, expected.modulation);
  assert.equal(result.trace?.affect?.eventCount, 1); assert.equal(result.trace?.affect?.source, 'network');
  // Failed decoding is not a selection; it does not refund already propagated events.
  assert.equal(r.choose(prepared, snapshot, 'invalid').selected, null);
  assert.equal(r.choose(r.prepare(snapshot, 'next'), snapshot).trace?.affect?.eventCount, 0);
});

test('capture-to-prepare arrivals and THINK snapshot reuse do not pull events across the frozen cut', t => {
  const f = fixture(t); f.connect(); f.owner.receive(heard(2)); const snapshot = f.owner.port.capture(), w = weights();
  let add = true; const r = configured(f, { mode: 'network', weights: w }, { onSelf() {
    if (add) { add = false; assert.equal(f.owner.receive(heard(3)).outcome, 'ADMITTED'); }
  } });
  const first = r.prepare(snapshot), one = readLiveNetwork(w, startLiveNetwork(w, 1_000_000), 1_000_000, [{ kind: 'addressed', tMs: 1_000_000 }]);
  assert.deepEqual(first.policy.modulation, one.modulation); assert.equal(r.choose(first, snapshot).trace?.affect?.eventCount, 1);
  const child = r.prepare(snapshot, 'think-child'); assert.deepEqual(child.policy.modulation, one.modulation);
  assert.equal(r.choose(child, snapshot).trace?.affect?.eventCount, 0);
  const nextSnapshot = f.owner.port.capture(), next = r.prepare(nextSnapshot, 'next-root');
  const two = readLiveNetwork(w, one.session, 1_000_000, [{ kind: 'addressed', tMs: 1_000_000 }]);
  assert.deepEqual(next.policy.modulation, two.modulation); assert.notDeepEqual(next.policy.modulation, first.policy.modulation);
  assert.equal(r.choose(next, nextSnapshot).trace?.affect?.eventCount, 1);
});

test('null/forged loaded handles fail neutral and never substitute the old nonneutral policy', t => {
  for (const w of [null, structuredClone(weights())]) {
    const f = fixture(t); f.connect(); f.owner.receive(heard(2));
    const r = configured(f, { mode: 'network', weights: w }), snapshot = f.owner.port.capture();
    const p = r.prepare(snapshot), result = r.choose(p, snapshot);
    assert.deepEqual(p.policy.modulation, LIVE_AFFECT_NEUTRAL_MODULATION);
    assert.equal(result.trace?.affect?.source, 'neutral'); assert.equal(result.trace?.affect?.weightsSha256, null);
    f.owner.receive(heard(3)); assert.deepEqual(r.prepare().policy.modulation, LIVE_AFFECT_NEUTRAL_MODULATION);
  }
});

test('same-mask neutral selection settles once; invalid/no selection do not count; quiet substitutions remain reports through later decisions', t => {
  const f = fixture(t); f.connect(); f.owner.receive(heard(2));
  const r = configured(f, { mode: 'network', weights: weights() }, { parameters: quietPolicy });
  const snapshot = f.owner.port.capture(), first = r.prepare(snapshot);
  assert.equal(r.choose(first, snapshot, 'invalid').selected, null);
  assert.equal(r.choose(first, snapshot, final, NONE).selected?.status, 'NO_SELECTION');
  const a = r.choose(first, snapshot); assert.equal(a.selected?.selected?.option, 'SILENT');
  assert.equal(a.trace?.affect?.neutralChoice, 'SPEAK'); assert.equal(a.trace?.affect?.quietStreakAfter, 1);
  assert.deepEqual(r.choose(first, snapshot), a);
  const b = r.choose(r.prepare(snapshot, 'second'), snapshot); assert.equal(b.trace?.affect?.quietStreakAfter, 2);
  const c = r.choose(r.prepare(snapshot, 'third'), snapshot); assert.equal(c.selected?.selected?.option, 'SILENT');
  assert.equal(c.trace?.affect?.source, 'network'); assert.equal(c.trace?.affect?.fallback, null);
  assert.equal(c.trace?.affect?.quietStreakAfter, 3); assert.equal(c.trace?.affect?.activeStreakAfter, 0);
  const d = r.choose(r.prepare(snapshot, 'fourth'), snapshot); assert.equal(d.trace?.affect?.source, 'network');
  assert.equal(d.trace?.affect?.fallback, null); assert.equal(d.trace?.affect?.quietStreakAfter, 4);
  assert.equal(d.selected?.selected?.option, 'SILENT');
  // clear resets episode/context data, not the live neural session.
  r.runtime.clear(); const afterClear = r.prepare();
  assert.deepEqual(afterClear.policy.modulation, d.trace!.modulation);
  const e = r.choose(afterClear, snapshot); assert.equal(e.selected?.selected?.option, 'SILENT');
  assert.equal(e.trace?.affect?.quietStreakBefore, 4); assert.equal(e.trace?.affect?.quietStreakAfter, 5);
  assert.equal(e.trace?.affect?.fallback, null);
});

test('256-event cap: old captured cut stays valid; future overflow permanently selects neutral instead of silently dropping events', t => {
  const f = fixture(t); f.connect();
  for (let seq = 2; seq <= 257; seq++) assert.equal(f.owner.receive(heard(seq)).outcome, 'ADMITTED');
  const snapshot = f.owner.port.capture(); assert.equal(f.owner.receive(heard(258)).outcome, 'ADMITTED');
  const r = configured(f, { mode: 'network', weights: weights() });
  const before = r.choose(r.prepare(snapshot), snapshot); assert.equal(before.trace?.affect?.source, 'network');
  assert.equal(before.trace?.affect?.eventCount, 256);
  const next = f.owner.port.capture(), after = r.choose(r.prepare(next, 'overflow'), next);
  assert.equal(after.trace?.affect?.source, 'neutral'); assert.equal(after.trace?.affect?.fallback?.reason, 'numeric');
  assert.deepEqual(r.prepare().policy.modulation, LIVE_AFFECT_NEUTRAL_MODULATION);
});

test('recording exceptions do not discard projected events; cold reopen never replays old history into a new session', t => {
  const f = fixture(t, true, undefined, true); f.connect(); assert.equal(f.owner.receive(heard(2)).outcome, 'ADMITTED');
  assert.equal(consumeNativePerceptualAffect(f.owner.port, f.owner.port.capture())!.events.length, 1);
  f.owner.close(); const cold = createPerceptualCycle(f.options); t.after(() => cold.close());
  const captured = consumeNativePerceptualAffect(cold.port, cold.port.capture())!;
  assert.deepEqual(captured.events, []); assert.equal(captured.overflow, false);
  assert.equal(cold.receive(heard(2)).outcome, 'DUPLICATE');
  assert.deepEqual(consumeNativePerceptualAffect(cold.port, cold.port.capture())!.events, []);
});

test('network-only collection preserves synchronous terminal receipt plus UNKNOWN dispatch as one own-speech event', t => {
  let owner!: PerceptualCycle;
  const f = fixture(t, true, command => {
    const c = command as SayCommand;
    assert.equal(owner.receive({ iface: EDGE_IFACE, kind: 'playback', body_id: BODY, session: SESSION, seq: 2,
      action: c.action, nonce: c.nonce, played_units: [...c.text].length, total_units: [...c.text].length,
      complete: true, interrupted_by: null, t_start: 100, t_end: 100, clock: CLOCK }).outcome, 'ADMITTED');
    return 'not_sent';
  }); owner = f.owner; f.connect();
  const result = owner.port.commit({ requestId: 'synthetic-sync', snapshot: owner.port.capture(), validateBeforeSend: () => true,
    action: { kind: 'output', option: 'SPEAK', utterance: { mode: 'SAY', say: 'Synthetic reply' } } });
  assert.equal(result.commands[0]!.state, 'UNKNOWN');
  assert.deepEqual(consumeNativePerceptualAffect(owner.port, owner.port.capture())!.events.map(e => e.kind), ['own_speech']);
});


test('network preserves the original policy source fence for initiative and opportunity utilities before consuming events', t => {
  const f = fixture(t); f.connect(); f.owner.receive(heard(2)); const snapshot = f.owner.port.capture();
  const base = configured(f, { mode: 'network', weights: weights() });
  const config: CognitiveCycleConfig = { ...base.config, decision: { ...base.config.decision,
    read: () => ({ ...base.config.decision.read(), initiative: true,
      opportunityUtilities: Object.fromEntries(DECISION_OPTIONS.map(option => [option, option === 'SPEAK' ? 1 : 0])),
      source: { host: {}, modelDigest: 'a'.repeat(64), stateGeneration: 1, asOfMonotonicMs: 1_000_000 },
    }) as ReturnType<CognitiveCycleConfig['decision']['read']> } };
  const runtime = createCognitiveCycleRuntime(config);
  const sources: CognitiveNativeSources = { run: { id: 'synthetic-source-fence', generation: 1, consentRevision: 1, runtimeEpoch: 1, artifactId: null },
    asOf: 1000, refs: [], dependencyRefs: [], memories: [], current: () => true, timeCurrent: () => true,
    complete() { throw new Error('SYNTHETIC_RECALL_NOT_BOUND'); } };
  assert.throws(() => runtime.prepare({ requestId: 'source-fence', sources,
    protocolMessages: [{ role: 'system', content: 'Synthetic protocol.' }], currentInput: null, think: null,
    body: null, readMail: false, callsRemaining: 4, perception: snapshot }), /COGNITIVE_CYCLE_UNAVAILABLE/);
  // A failure before usable compilation cannot consume the genuine native event cut.
  assert.equal(consumeNativePerceptualAffect(f.owner.port, snapshot)!.events.length, 1);
});

test('n1 and n2 report both choice directions through the actual runtime and settle each prepared choice once', t => {
  const shape = { hidden: 1, projection: 1, layers: 1 as const, gainMode: 'fixed' as const };
  const layout = liveNetworkN2TensorLayout(shape);
  const bytes = Buffer.alloc(4 * layout.reduce((n, row) => n + row.length, 0));
  for (const row of layout) for (let i = 0; i < row.length; i++) {
    let value = row.name.endsWith('.tauMs') ? 60000 : 0;
    if (row.name === 'groups.native19.bias' || row.name === 'layers.0.weight_ih') value = 1;
    if (row.name === 'heads.weight') value = 4;
    bytes.writeFloatLE(value, 4 * (row.offset + i));
  }
  const sha = createHash('sha256').update(bytes).digest('hex');
  const n2Weights = loadLiveNetworkN2({ format: 'affect-live-n2', ...shape, e64Binding: null,
    sourceVersions: { native19: NATIVE_N2_SOURCE_VERSION, B12: 'synthetic-b', D6: 'synthetic-d', E64: 'disabled' },
    weightsSha256: sha }, bytes, sha);
  for (const mode of ['network', 'network-n2'] as const) for (const direction of ['quiet', 'active'] as const) {
    const f = fixture(t, mode === 'network-n2' ? 'n2' : true); f.connect(); f.owner.receive(heard(2));
    const option = direction === 'quiet' ? 'SILENT' : 'SPEAK';
    const neutral = direction === 'quiet' ? 'SPEAK' : 'SILENT';
    const parameters: DecisionPolicyParameters = { ...MODEL_ONLY_DECISION_POLICY, selection: 'top',
      weights: { ...MODEL_ONLY_DECISION_POLICY.weights, [option]: [0, 0, 0, -1, 1] } };
    const text = JSON.stringify({ version: 5,
      z: Object.fromEntries(DECISION_OPTIONS.map(o => [o, o === neutral ? .05 : o === option ? 0 : -4])),
      payloads: { SPEAK: { mode: 'SAY', say: 'Synthetic choice, not a physical playback test.' } } });
    const affectConfig = mode === 'network' ? { mode, weights: weights() } : { mode, weights: n2Weights };
    const runtime = configured(f, affectConfig, { parameters });
    const snapshot = f.owner.port.capture();
    for (let i = 0; i < 4; i++) {
      const prepared = runtime.prepare(snapshot, direction + '-' + i);
      assert.notDeepEqual(prepared.policy.modulation, LIVE_AFFECT_NEUTRAL_MODULATION, mode + ': real native input must reach the selected network');
      const actual = runtime.choose(prepared, snapshot, text);
      assert.equal(actual.selected?.selected?.option, option, mode + '/' + direction);
      const affect = actual.trace!.affect!;
      assert.equal(affect.source, 'network'); assert.equal(affect.fallback, null); assert.equal(affect.neutralChoice, neutral);
      assert.equal(affect.quietStreakBefore, direction === 'quiet' ? i : 0);
      assert.equal(affect.quietStreakAfter, direction === 'quiet' ? i + 1 : 0);
      assert.equal(affect.activeStreakBefore, direction === 'active' ? i : 0);
      assert.equal(affect.activeStreakAfter, direction === 'active' ? i + 1 : 0);
      assert.deepEqual(runtime.choose(prepared, snapshot, text), actual);
    }
  }
});
