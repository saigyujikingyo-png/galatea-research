import assert from 'node:assert/strict';
import { createHash } from 'node:crypto';
import { mkdtempSync, realpathSync, writeFileSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { isAbsolute, join, relative, sep } from 'node:path';
import { test } from 'node:test';
import type { TestContext } from 'node:test';
import { fileURLToPath } from 'node:url';
import { generateKeySet } from '../src/anchored-codec.ts';
import { AnchoredVault } from '../src/anchored-vault.ts';
import { LocalSqliteAuthority } from '../src/local-sqlite-authority.ts';
import { createManualLiveChoiceClock } from '../src/passive-time.ts';
import { BodyStateOwner } from '../src/body-state.ts';
import type { BodyChannel, BodyMissingReason } from '../src/body-state.ts';
import { AFFECT_FEATURE_SCHEMA } from '../src/affect-feature-contract.ts';
import { createAffectFeatureShadow } from '../src/affect-feature-shadow.ts';
import { inspectAffectWeights, loadAffectWeights } from '../src/affect-network.ts';
import { createCognitiveAffectPolicy } from '../src/cognitive-affect-policy.ts';
import type { CognitiveAffectPolicy } from '../src/cognitive-affect-policy.ts';
import { createCognitiveCycleRuntime } from '../src/cognitive-cycle-runtime.ts';
import type { CognitiveCycleConfig, CognitiveCycleRuntime, CognitiveNativeSources,
  CognitivePolicyRead, CognitivePreparedCycle } from '../src/cognitive-cycle-runtime.ts';
import { DECISION_OPTIONS } from '../src/cognitive-decision-codec.ts';
import type { DecisionV4, DecisionVector } from '../src/cognitive-decision-codec.ts';
import { FIXED_DECISION_POLICY, MODEL_ONLY_DECISION_POLICY, fitDecisionPolicy,
  selectDecision } from '../src/cognitive-decision-policy.ts';
import type { DecisionMask, DecisionPolicyParameters } from '../src/cognitive-decision-policy.ts';
import { createSubjectSelfModelCore } from '../src/subject-self-model-core.ts';
import type { SourceRef } from '../src/contracts.ts';

// Synthetic native mechanics only: real owners, vault, source API, H8 network, smoother and runtime.
// The weights below are invented, input-dependent and untrained; no H576 export or real data is read.
// Root binds TEMP/TMP/TMPDIR to a fresh external test root. Every fixture and failure is retained.
const WHO = { tenantId: 'synthetic-affect-policy', subjectId: 'subject', personaId: 'persona', relationshipId: 'private' };
const DOMAIN = 'synthetic-affect-policy-monotonic';
const ALL = Object.freeze(Object.fromEntries(DECISION_OPTIONS.map(option => [option, true]))) as DecisionMask;
const ZEROS = Object.freeze(Object.fromEntries(DECISION_OPTIONS.map(option => [option, 0]))) as DecisionVector;
const CENTER = Object.freeze({ explorationTemperature: 0.5, proactiveThreshold: 0.5,
  restBias: 0.5, verbosity: 0.5, riskAversion: 0.5 });
const MODEL: DecisionV4 = {
  version: 4, z: { THINK: 0.2, RECALL: -0.2, SPEAK: 0.3, ASK: -0.1, ACT: 0.2, REST: 0.1, SILENT: 0 },
  payloads: { THINK: { note: 'Synthetic private candidate.' }, RECALL: { query: 'Synthetic query.' },
    SPEAK: { text: 'Synthetic public candidate.' }, ASK: { text: 'Synthetic question?', purpose: 'clarify_input' },
    ACT: { action: 'READ_MAIL', selectedId: 'current-inbox' } },
};

function syntheticWeights(variant: 'low' | 'high') {
  const h = 8, bytes = Buffer.alloc((3 * h * h + 167 * h + 16) * 4);
  const bias = 3 * h * 48 + 3 * h * h, tau = bias + 6 * h, output = tau + h, outputBias = output + 16 * h;
  const put = (index: number, value: number) => bytes.writeFloatLE(value, index * 4);
  // Real recurrent candidate neurons consume the native Body and selectedCount input coordinates.
  put(2 * h * 48, 0.6); put(2 * h * 48 + 1, 0.3); put(2 * h * 48 + 4, 0.4);
  put((2 * h + 1) * 48 + 4, 0.9);
  for (let i = 0; i < h; i++) { put(bias + h + i, -2); put(tau + i, 3_600_000); }
  for (let i = 0; i < 16; i++) {
    put(output + i * h, 0.6); put(output + i * h + 1, 0.3); put(outputBias + i, 0.2);
  }
  // Only these two prediction heads differ. Pressure, engagement and valence heads, hence both
  // motives, remain identical under the same inputs and sampling schedule.
  put(outputBias + 8, variant === 'low' ? -3 : 3);
  put(outputBias + 12, variant === 'low' ? 3 : -3);
  const expectedSha256 = createHash('sha256').update(bytes).digest('hex');
  const weights = loadAffectWeights({ format: 'affect-leaky-gru-v1', featureSchema: AFFECT_FEATURE_SCHEMA,
    hiddenSize: h, weightsSha256: expectedSha256 }, bytes, expectedSha256);
  assert.equal(inspectAffectWeights(weights).hiddenSize, 8);
  return { weights, expectedSha256 };
}

function fixture(t: TestContext, options: {
  variant?: 'low' | 'high'; bodyTtl?: number; featureTtl?: number;
} = {}) {
  const parent = realpathSync(tmpdir()), source = realpathSync(fileURLToPath(new URL('../', import.meta.url)));
  const location = relative(source, parent);
  assert(location === '..' || location.startsWith('..' + sep) || isAbsolute(location), 'TEMP_MUST_BE_OUTSIDE_SOURCE');
  assert(!parent.split(/[/\\]/u).some(part => /^onedrive(?:\s|$)/iu.test(part)));
  const directory = mkdtempSync(join(parent, 'cognitive-affect-policy-native-'));
  writeFileSync(join(directory, 'INDEX.md'), 'Retained synthetic native AFFECT-to-decision fixtures; untrained H8, no external calls.\n');
  t.diagnostic('COGNITIVE_AFFECT_POLICY_TEMP_RETAINED: ' + directory);
  let monoCalls = 0, monoHook: (() => void) | undefined;
  const mono = createManualLiveChoiceClock(1000, () => {
    monoCalls++; const hook = monoHook; monoHook = undefined; hook?.();
  });
  const wall = createManualLiveChoiceClock(100_000);
  const channel: BodyChannel = { id: 'synthetic-technical-load', unit: 'fixture-unit', calibrationVersion: 'synthetic-v1',
    low: 0, high: 100, fastTauMs: 10, slowTauMs: 100, maxAgeMs: options.bodyTtl ?? 60_000 };
  const owner = new BodyStateOwner({ deviceId: 'synthetic-device', clockDomain: DOMAIN, clock: mono.sample, channels: [channel] });
  const binding = { sourceId: 'synthetic-body-source', bootId: 'synthetic-boot' }, publisher = owner.bindSource(binding);
  let sequence = 0;
  const publishBody = (value: number | BodyMissingReason) => publisher.ingest({ ...binding, sequence: ++sequence,
    observedAtMs: mono.read(), readings: [typeof value === 'number' ? { channelId: channel.id, kind: 'value', value }
      : { channelId: channel.id, kind: 'unknown', reason: value }] });
  publishBody(80);
  const initialBody = owner.snapshot(); assert(initialBody.source);
  const keys = generateKeySet();
  const authority = LocalSqliteAuthority.create({ directory: join(directory, 'authority'),
    authorityId: 'synthetic-affect-policy', custodyDomain: 'synthetic-affect-policy-custody' });
  const vault = AnchoredVault.create({ directory: join(directory, 'vault'), vaultId: 'synthetic-affect-policy',
    identity: 'synthetic-affect-policy', storageDomain: 'synthetic-affect-policy-storage', authority, keys,
    schemaVersion: 2 }, 8, { clock: { wall: wall.read, monotonic: mono.read } });
  const store = vault.store, scope = store.ensureScope(WHO);
  // The third memory exists but is outside the explicitly selected native-4 pool.
  const published = ['first', 'second', 'outside-pool'].map(name => {
    const accepted = store.acceptEvent(scope, { source: 'synthetic-affect-policy', eventKey: name,
      evidence: { speakerId: WHO.subjectId, speakerRole: 'subject', mode: 'self_report',
        selectedText: 'SYNTHETIC_SOURCE_TEXT_' + name, occurredAt: null } });
    const root: SourceRef = { id: accepted.id, revision: accepted.revision };
    const job = store.beginJob(scope, [root]), lease = store.claimLease(scope, job.id, 1000);
    store.propose(scope, job.id, lease.token, { kind: 'claim', basis: 'self_report',
      statement: 'SYNTHETIC_SOURCE_TEXT_' + name, validFrom: null, validTo: null });
    return { root, ref: { id: store.publish(scope, job.id, lease.token).id, revision: 1 } };
  });
  const refs = published.slice(0, 2).map(item => item.ref), run = store.beginRun(store.scope(scope.id));
  const model = syntheticWeights(options.variant ?? 'low');
  const host = createAffectFeatureShadow({ vault, run, identity: WHO, refs, ...model,
    clock: mono.sample, clockDomain: DOMAIN, maxFeatureAgeMs: options.featureTtl ?? 60_000,
    body: { purpose: 'BODY_OBSERVATION_FOR_PRIVATE_AFFECT', owner, channel, clock: mono.sample,
      expected: { ownerEpoch: initialBody.ownerEpoch, deviceId: initialBody.deviceId, clockDomain: initialBody.clockDomain,
        sourceId: initialBody.source.sourceId, bootId: initialBody.source.bootId, sourceEpoch: initialBody.source.epoch } } });
  const consumers: CognitiveAffectPolicy[] = [];
  t.after(() => {
    monoHook = undefined;
    for (const consumer of consumers) consumer.close();
    host.close(); owner.close(); vault.close(); authority.close();
    keys.storageDEK.fill(0); keys.ingressKey.fill(0);
  });
  const observeSelectedCount = () => {
    const observed = store.sceneSourceSnapshot(run, refs);
    assert(observed.selected.length > 0 && observed.selected.length <= 4);
    const values = Array<number>(16).fill(0), mask = Array<boolean>(16).fill(false);
    values[4] = observed.selected.length / 4; mask[4] = true;
    // Explicit native-4 count only. No text-derived valence, engagement, reasoning or cache claims.
    return host.ingest({ schema: AFFECT_FEATURE_SCHEMA, channel: 'memory', origin: 'external', private: true,
      refs: observed.selected.map(item => item.ref), observedAtWallMs: observed.asOf, values, mask });
  };
  const selected = observeSelectedCount(); assert.equal(selected.status, 'accepted');
  const body = host.ingestBody(); assert.equal(body.status, 'accepted');
  const nativeSources = (): CognitiveNativeSources => {
    const scene = store.sceneSourceSnapshot(run, refs), snapshot = store.retrievalSnapshotForRun(run, refs);
    const window = store.receiptSourceWindow(run, refs);
    return Object.freeze({ run, asOf: snapshot.asOf, refs: Object.freeze([...refs]),
      dependencyRefs: Object.freeze([...refs, ...scene.roots.map(item => item.ref)]),
      memories: Object.freeze(snapshot.selected.map(item => item.memory)),
      current: () => {
        try { store.validateRun(run); return store.sceneSourceSnapshot(run, refs).metadataIdentity === scene.metadataIdentity; }
        catch { return false; }
      },
      timeCurrent: () => wall.read() >= window.asOf && (window.expiresAt === null || wall.read() < window.expiresAt),
      complete: () => { throw new Error('SYNTHETIC_RECALL_NOT_CONFIGURED'); } });
  };
  const consumer = (readInitiative: () => boolean = () => true) => {
    const result = createCognitiveAffectPolicy(host, readInitiative); consumers.push(result); return result;
  };
  const cycle = (read: () => CognitivePolicyRead, parameters: DecisionPolicyParameters = FIXED_DECISION_POLICY) => {
    const self = createSubjectSelfModelCore({ identity: { coreId: 'synthetic-affect-policy-self',
      scopeIdentity: WHO, primaryLanguage: 'en', facts: [] } });
    const config: CognitiveCycleConfig = {
      context: { strategy: 'structured', maxInputTokens: 8192, maxMessageBytes: 32768,
        tokenizerId: 'synthetic-message-counter-only', countMessages: messages => messages.length },
      self: () => self.context({ kind: 'identity' }), decision: { parameters, seed: 17, read },
    };
    const runtime = createCognitiveCycleRuntime(config);
    const input: Parameters<CognitiveCycleRuntime['prepare']>[0] = {
      requestId: 'synthetic-affect-policy-cycle', sources: nativeSources(), protocolMessages: [{ role: 'system', content: 'Synthetic cognitive decision protocol.' }],
      currentInput: null, think: null, body: null, readMail: false, callsRemaining: 8,
    };
    return { runtime, input, prepare: () => runtime.prepare(input) };
  };
  return { host, owner, store, scope, run, refs, published, model, selected, body,
    publishBody, observeSelectedCount, consumer, cycle,
    advance(ms: number) { mono.advanceTo(mono.read() + ms); wall.advanceTo(wall.read() + ms); },
    monoCalls: () => monoCalls, onMono(hook: () => void) { monoHook = hook; } };
}

function choose(runtime: CognitiveCycleRuntime, prepared: CognitivePreparedCycle,
  mask: DecisionMask = ALL, decision: DecisionV4 = MODEL, readMail = false) {
  const result = runtime.choose(JSON.stringify(decision), prepared, mask, readMail);
  assert(result); return result;
}

test('native selectedCount and Body reach the real network, smoother, decision.read and runtime probabilities', t => {
  const f = fixture(t), policy = f.consumer(), cycle = f.cycle(policy.read);
  assert.equal(f.published.length, 3); assert.equal(f.refs.length, 2);
  assert.equal(f.selected.snapshot.values[4], 2 / 4);
  assert.deepEqual(f.body.snapshot.values.slice(0, 2), [0.8, 0.8]);
  assert.notDeepEqual(f.body.snapshot.predictions, f.selected.snapshot.predictions, 'Body input changes the real recurrent output');
  assert.deepEqual(f.body.snapshot.mask, Array.from({ length: 16 }, (_, i) => [0, 1, 4].includes(i)));
  for (let i = 0; i < 16; i++) if (![0, 1, 4].includes(i)) {
    assert.equal(f.body.snapshot.values[i], 0); assert.equal(f.body.snapshot.mask[i], false);
  }
  assert.equal(f.body.snapshot.visibility, 'PRIVATE_SHADOW_ONLY');
  assert.equal(f.body.snapshot.stateSemantics, 'LEARNED_PREDICTOR_NOT_EMOTION_SEMANTICS');
  assert.equal(f.body.snapshot.attribution, 'NOT_ESTIMATED');
  const first = cycle.prepare(), initial = choose(cycle.runtime, first);
  assert.deepEqual(first.policy.modulation, CENTER); assert.deepEqual(first.policy.opportunityUtilities, ZEROS);
  f.advance(2000);
  const moved = cycle.prepare(), consumed = choose(cycle.runtime, moved);
  assert.equal(Object.hasOwn(moved.policy, 'source'), false, 'the original runtime keeps the prepared policy numeric');
  assert.notDeepEqual(moved.policy.modulation, CENTER);
  assert.notDeepEqual(consumed.probabilities, initial.probabilities);
  assert.deepEqual(consumed, selectDecision({ decision: MODEL, mask: { ...ALL, ACT: false },
    ...moved.policy, parameters: FIXED_DECISION_POLICY, seed: moved.seed }));
  const utilities = moved.policy.opportunityUtilities!;
  assert.equal(utilities.SPEAK, utilities.ASK); assert.equal(utilities.REST, utilities.SILENT);
  for (const option of ['THINK', 'RECALL', 'ACT'] as const) assert.equal(utilities[option], 0);
  assert(Object.values(utilities).every(value => Number.isFinite(value) && value >= -1 && value <= 1));
  assert(Object.isFrozen(moved.policy) && Object.isFrozen(moved.policy.modulation) && Object.isFrozen(utilities));
  assert(!JSON.stringify(moved.policy).includes('SYNTHETIC_SOURCE_TEXT_'));
  assert(!JSON.stringify(moved.messages).includes('SYNTHETIC_SOURCE_TEXT_'));
  // Original mask-v2 still uses non-Body predictions even where the corresponding input is unknown.
  assert.equal(f.body.snapshot.mask[12], false);
  assert(moved.policy.modulation.riskAversion > 0.5);
});

test('equal-motive native pairs isolate five-feature effects from MODEL_ONLY utility effects and synthetic DEC fitting', t => {
  const low = fixture(t, { variant: 'low' }), high = fixture(t, { variant: 'high' });
  const lowPolicy = low.consumer(), highPolicy = high.consumer();
  const lowFixed = low.cycle(lowPolicy.read), highFixed = high.cycle(highPolicy.read);
  const lowOnly = low.cycle(lowPolicy.read, MODEL_ONLY_DECISION_POLICY);
  const highOnly = high.cycle(highPolicy.read, MODEL_ONLY_DECISION_POLICY);
  lowFixed.prepare(); highFixed.prepare();
  const onlyAtCenter = choose(lowOnly.runtime, lowOnly.prepare());
  low.advance(2000); high.advance(2000);
  const lowState = lowFixed.prepare(), highState = highFixed.prepare();
  assert.notDeepEqual(lowState.policy.modulation, highState.policy.modulation);
  assert.deepEqual(lowState.policy.opportunityUtilities, highState.policy.opportunityUtilities,
    'both motives remain exactly equal; only the five-feature policy input changes');
  assert.equal(lowState.policy.modulation.restBias, highState.policy.modulation.restBias);
  assert.equal(lowState.policy.modulation.verbosity, highState.policy.modulation.verbosity);
  assert.notDeepEqual(choose(lowFixed.runtime, lowState).probabilities,
    choose(highFixed.runtime, highState).probabilities, 'the original fixed parameters consume the modulation');
  const lowModelOnly = choose(lowOnly.runtime, lowOnly.prepare());
  const highModelOnly = choose(highOnly.runtime, highOnly.prepare());
  assert.deepEqual(lowModelOnly.probabilities, highModelOnly.probabilities);
  assert.deepEqual(lowModelOnly.biases, highModelOnly.biases);
  assert.equal(lowModelOnly.temperature, 1);
  assert.notDeepEqual(lowModelOnly.probabilities, onlyAtCenter.probabilities,
    'MODEL_ONLY still consumes opportunity utilities; it ignores only the five modulation coordinates');
  const fitted = fitDecisionPolicy([{ decision: MODEL, mask: ALL, ...lowState.policy,
    acceptable: ['REST'], family: 'synthetic-affect-policy-dev-only', language: 'en' }], { epochs: 24 });
  assert(fitted.diagnostics.weightL2Delta > 0);
  const lowFit = low.cycle(lowPolicy.read, fitted.parameters), highFit = high.cycle(highPolicy.read, fitted.parameters);
  const lowFitted = choose(lowFit.runtime, lowFit.prepare()), highFitted = choose(highFit.runtime, highFit.prepare());
  assert.notDeepEqual(lowFitted.probabilities, lowModelOnly.probabilities);
  assert.notDeepEqual(lowFitted.probabilities, highFitted.probabilities,
    'the original dev-only fitted parameters also consume the equal-motive modulation difference');
});

test('the consumer keeps the native first-read and generation-change engineering center', t => {
  const f = fixture(t), policy = f.consumer(), cycle = f.cycle(policy.read);
  const beforeConstruction = f.monoCalls();
  const another = f.consumer();
  assert.equal(f.monoCalls(), beforeConstruction, 'consumer construction must not sample the host');
  assert.deepEqual(cycle.prepare().policy.modulation, CENTER);
  f.advance(2000); assert.notDeepEqual(cycle.prepare().policy.modulation, CENTER);
  const generation = f.host.readPrivate().stateGeneration;
  assert.equal(f.host.reset().stateGeneration, generation + 1);
  f.publishBody(30); assert.equal(f.host.ingestBody().status, 'accepted');
  const reset = cycle.prepare().policy;
  assert.deepEqual(reset.modulation, CENTER); assert.deepEqual(reset.opportunityUtilities, ZEROS);
  assert.equal(f.host.readPrivate().mask[4], false, 'reset does not manufacture a fresh selectedCount event');
  assert.deepEqual(another.read().modulation, CENTER);
});

for (const failure of ['body-unknown', 'body-expired', 'feature-expired', 'source-revoked'] as const) {
  test('read and prepare reject native ' + failure + ' without a policy fallback', t => {
    const f = fixture(t, { bodyTtl: failure === 'body-expired' ? 100 : 60_000,
      featureTtl: failure === 'feature-expired' ? 100 : 60_000 });
    const policy = f.consumer(), cycle = f.cycle(policy.read);
    cycle.prepare();
    let reason: string;
    if (failure === 'body-unknown') {
      f.advance(1); f.publishBody('sensor-error'); reason = 'body-unavailable';
    } else if (failure === 'source-revoked') {
      f.store.revoke(f.scope, f.published[0]!.root); reason = 'source-unavailable';
    } else {
      f.advance(99); cycle.prepare();
      f.advance(1); reason = failure === 'body-expired' ? 'body-expired' : 'feature-expired';
    }
    const message = 'COGNITIVE_AFFECT_UNAVAILABLE:' + reason;
    assert.throws(() => policy.read(), { message });
    assert.throws(() => cycle.prepare(), { message });
    const stopped = f.host.readPrivate();
    assert.equal(stopped.status, 'unavailable'); assert.equal(stopped.predictions, null);
    assert(stopped.mask.every(value => !value));
    f.host.reset(); f.host.resume(); f.advance(1); assert.equal(f.publishBody(70), 'accepted');
    assert.throws(() => cycle.prepare(), { message }, 'a new Body sample cannot revive the original invalid source binding');
  });
}

test('original hard masks and ACT routing stay zero despite motive utilities and high model scores', t => {
  const f = fixture(t), policy = f.consumer(), cycle = f.cycle(policy.read);
  cycle.prepare(); f.advance(2000);
  const prepared = cycle.prepare();
  assert(prepared.policy.opportunityUtilities!.SPEAK > 0);
  const forbidden: DecisionMask = { ...ALL, SPEAK: false, ASK: false, ACT: false };
  const scores: DecisionV4 = { ...MODEL, z: { ...MODEL.z, SPEAK: 4, ASK: 4, ACT: 4 } };
  const masked = choose(cycle.runtime, prepared, forbidden, scores, true);
  for (const option of ['SPEAK', 'ASK', 'ACT'] as const) {
    assert.equal(masked.effectiveMask[option], false); assert.equal(masked.probabilities[option], 0);
  }
  const noMail = choose(cycle.runtime, prepared, ALL, scores, false);
  assert.equal(noMail.effectiveMask.ACT, false); assert.equal(noMail.probabilities.ACT, 0);
});

test('initiative is validated before exactly one native smoother sample; close leaves the borrowed host available', t => {
  const f = fixture(t), order: string[] = [];
  let initiative = true;
  const policy = f.consumer(() => { order.push('initiative'); return initiative; });
  const before = f.monoCalls();
  f.onMono(() => { order.push('affect'); });
  const observed = policy.read();
  assert.equal(observed.initiative, true);
  const binding = observed.source; assert(binding);
  assert.equal(binding.host, f.host);
  assert.equal(binding.modelDigest, f.model.expectedSha256);
  assert.equal(binding.stateGeneration, f.body.snapshot.stateGeneration);
  assert.equal(binding.asOfMonotonicMs, f.body.snapshot.asOfMonotonicMs);
  assert.deepEqual(Object.keys(binding).sort(), ['asOfMonotonicMs', 'host', 'modelDigest', 'stateGeneration']);
  assert(Object.isFrozen(observed) && Object.isFrozen(binding));
  assert.deepEqual(order, ['initiative', 'affect']); assert.equal(f.monoCalls() - before, 1);
  initiative = false; assert.equal(policy.read().initiative, false);
  const invalid = f.consumer(() => 1 as unknown as boolean), beforeInvalid = f.monoCalls();
  assert.throws(() => invalid.read(), { message: 'COGNITIVE_AFFECT_INITIATIVE_INVALID' });
  assert.equal(f.monoCalls(), beforeInvalid);
  policy.close();
  assert.throws(() => policy.read(), { message: 'COGNITIVE_AFFECT_UNAVAILABLE:closed' });
  assert.equal(f.host.readPrivate().status, 'available');
  assert.deepEqual(f.consumer().read().modulation, CENTER);
});

test('native invalidation inside the initiative callback is observed by the following AFFECT read', t => {
  const f = fixture(t);
  const policy = f.consumer(() => { f.advance(1); f.publishBody('sensor-error'); return true; });
  const cycle = f.cycle(policy.read);
  assert.throws(() => cycle.prepare(), { message: 'COGNITIVE_AFFECT_UNAVAILABLE:body-unavailable' });
});

test('copied hosts cannot inject read callbacks or numeric output into the native consumer', t => {
  const f = fixture(t); let calls = 0;
  const fake = { ...f.host, readPrivate: () => { calls++; throw new Error('CALLER_READ_MUST_NOT_RUN'); } };
  const policy = createCognitiveAffectPolicy(fake, () => false); t.after(() => policy.close());
  assert.throws(() => policy.read(), { message: 'COGNITIVE_AFFECT_UNAVAILABLE:invalid-host' });
  assert.equal(calls, 0); assert.equal(f.host.readPrivate().status, 'available');
});