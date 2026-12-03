import assert from 'node:assert/strict';
import { createHash } from 'node:crypto';
import { mkdtempSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import { DatabaseSync } from 'node:sqlite';
import test from 'node:test';
import type { TestContext } from 'node:test';
import { BASE_SCHEMA, QUERY_FORMAT, QUERY_SCHEMA_FINGERPRINT, canonicalJson } from '../scripts/reconstruction-projection-provider.ts';
import { captureCognitiveReconstructionInput, copyCognitiveReconstructionInput,
  prepareCognitiveReconstructionContext, COGNITIVE_RECONSTRUCTION_SOURCE_PINS } from '../src/cognitive-reconstruction-input.ts';
import type { CognitiveReconstructionCapture, CognitiveReconstructionContext,
  CognitiveReconstructionField, CognitiveReconstructionInput } from '../src/cognitive-reconstruction-input.ts';
import { bindCognitiveCycleHttpBudget, captureCognitiveCycleConfig, captureCognitiveCycleSetupConfig,
  createCognitiveCycleRuntime } from '../src/cognitive-cycle-runtime.ts';
import type { CognitiveCycleConfig, CognitiveNativeSources } from '../src/cognitive-cycle-runtime.ts';
import { composeCycleContext } from '../src/cognitive-cycle-context.ts';
import { buildLiveChoiceMessages } from '../src/live-choice-codec.ts';
import { generateKeySet } from '../src/anchored-codec.ts';
import { AnchoredVault } from '../src/anchored-vault.ts';
import { createAnchoredLiveChoiceWorker, createAnchoredPublishedMemoryLiveDeliveryHost } from '../src/anchored-published-memory-live-choice-host.ts';
import { createChatHttpService } from '../src/chat-http-service.ts';
import type { MemoryRecord, SourceRef } from '../src/contracts.ts';
import { DECISION_OPTIONS, DECISION_PROTOCOL } from '../src/cognitive-decision-codec.ts';
import type { DecisionOption, DecisionV4 } from '../src/cognitive-decision-codec.ts';
import { MODEL_ONLY_DECISION_POLICY, selectDecision } from '../src/cognitive-decision-policy.ts';
import type { DecisionMask } from '../src/cognitive-decision-policy.ts';
import { createSubjectSelfModelCore } from '../src/subject-self-model-core.ts';
import { createManualLiveChoiceClock } from '../src/live-choice-host.ts';
import type { CognitiveCycleResult } from '../src/live-choice-host.ts';
import { createLinuxMemoryAdmission } from '../src/linux-memory-admission.ts';
import { LocalSqliteAuthority } from '../src/local-sqlite-authority.ts';
import type { RawTextPort } from '../src/raw-text-http.ts';
import { publish } from './retrieval-fixtures.ts';
import { decision, emptySlots, until, WHO } from './fixtures/text-instance-launcher-child.ts';
import { operatorConfig } from './fixtures/text-instance-inbox-wiring.ts';

// Entirely synthetic producer declarations and scripted native RawText. No Python,
// checkpoint, predictor, affine fit, device or optimizer is run by this suite.
// Hash equality is not source authentication or physical child-process settlement.
const sha = (bytes: string | Uint8Array): string => createHash('sha256').update(bytes).digest('hex');
const modelId = 'categorical-diffusion:' + 'a'.repeat(64), profileId = 'b'.repeat(64);
const originalStatement = 'SYNTHETIC_ORIGINAL_STATEMENT_NOT_MODEL_FEATURE';
const ref: SourceRef = { id: 'synthetic-original-memory', revision: 1 };
const parentRef: SourceRef = { id: 'synthetic-original-event', revision: 1 };
const entropy = (p: Record<string, number>): number => -Object.values(p).reduce((s, v) => s + v * Math.log(Math.max(v, 1e-12)), 0) / Math.log(Object.keys(p).length) || 0;
type FixtureField = { -readonly [K in keyof CognitiveReconstructionField]: CognitiveReconstructionField[K] };
type FixturePacket = ReturnType<typeof packet>;
function visibleKey(observed: Record<string, unknown>, mask: Record<string, boolean>, cues: Record<string, unknown>): string {
  return sha(canonicalJson({ format: QUERY_FORMAT, query_schema_fingerprint: QUERY_SCHEMA_FINGERPRINT,
    observed_values: Object.fromEntries(Object.entries(observed).filter(([key]) => mask[key])), observed_mask: mask,
    cue_values: Object.fromEntries(Object.entries(cues).filter(([, value]) => value !== null)) }));
}
function packet(options: { refs?: SourceRef[]; statement?: string; cycle?: string; observed?: boolean;
  calibrated?: boolean } = {}) {
  const evidence = options.refs ?? [ref], observed = options.observed ?? true, active = observed && evidence.length > 0;
  const mask = Object.fromEntries(BASE_SCHEMA.fields.map(field => [field.key, observed && field.key === 'shape']));
  const values: Record<string, unknown> = Object.fromEntries(BASE_SCHEMA.fields.map(field => [field.key, mask[field.key] ? 'round' : null]));
  const cues: Record<string, unknown> = { switch_a: 'on', beacon: 'b3', season: null };
  const request = { format: 'if14-reconstruction-request/v1', query_id: 'synthetic-query-id-not-a-feature',
    observed_values: values, observed_mask: mask, cue_values: cues, evidence_refs: evidence,
    expected_model_id: modelId, expected_profile_id: profileId };
  const fields: FixtureField[] = BASE_SCHEMA.fields.map(field => {
    const isObserved = mask[field.key], k = field.categories.length;
    // Nonbinary decimal probabilities exercise F32 tolerance rather than only .5/.25 fixtures.
    const p = Object.fromEntries(field.categories.map((category, i) => [category,
      isObserved ? Number(category === 'round') : active ? 2 * (i + 1) / (k * (k + 1)) : 1 / k]));
    return { field: field.key, value: isObserved ? 'round' : null, probabilities: p, normalized_entropy: entropy(p),
      status: isObserved ? 'reconstructed' : 'unknown', basis: isObserved ? 'observed' : 'inference',
      reason: isObserved ? null : !observed ? 'no_original_observations' : !evidence.length ? 'no_evidence_refs'
        : options.calibrated ? 'uncertain' : 'not_calibrated', predictor_supported: active,
      chain_variance: active && !isObserved ? Object.fromEntries(field.categories.map((category, i) => [category, .001 + i * .0001])) : null };
  });
  const result = { kind: 'reconstructed', fields, source_refs: evidence, conditioning_projection_ref: null,
    model_id: modelId, schema_id: BASE_SCHEMA.schema_id, schema_fingerprint: QUERY_SCHEMA_FINGERPRINT,
    profile_id: profileId, calibration_state: options.calibrated ? 'DEV_SELECTED' : 'NOT_CALIBRATED', nearest_match_count: null,
    readiness: options.calibrated ? 'DEV_CANDIDATE' : 'NOT_USABLE', format: 'if14-conditional-reconstruction/v1',
    query_id: request.query_id, semantics: 'CONDITIONAL_INFERENCE_NOT_FACT', visible_query_key: visibleKey(values, mask, cues),
    sampler: { steps: 16, chains: 8, hidden: 368, time_width: 16, cosine_offset: .008, auxiliary_ce: 1, sampler_seed: 20261106 },
    source_authorization: 'CALLER_MUST_REVALIDATE_CURRENT_SOURCES', uncertainty_semantics: 'FINITE_CHAIN_DISAGREEMENT_NOT_CALIBRATED_ERROR_BOUND' };
  const receipt = { worker_pid: 401, parent_pid: 402, optimizer_calls: 0, checkpoint_sha256: 'c'.repeat(64),
    output_sha256: '', request_sha256: '', source_pins: { ...COGNITIVE_RECONSTRUCTION_SOURCE_PINS } as Record<string, string>,
    state: 'INFERENCE_COMPLETE_NOT_SOURCE_AUTHENTICATION', model_id: modelId, profile_id: profileId,
    elapsed_seconds: .125, peak_rss_bytes: 1024 };
  const sourceBindings = evidence.map(item => ({ ref: { ...item }, statementSha256: sha(options.statement ?? originalStatement) }));
  return { request, result, receipt, sourceBindings, cycle: options.cycle ?? 'synthetic-target-cycle' };
}
function seal(p: FixturePacket): CognitiveReconstructionCapture {
  const requestBytes = Buffer.from(JSON.stringify(p.request)), resultBytes = Buffer.from(JSON.stringify(p.result));
  p.receipt.request_sha256 = sha(requestBytes); p.receipt.output_sha256 = sha(resultBytes);
  const processReceiptBytes = Buffer.from(JSON.stringify(p.receipt));
  return { requestBytes, resultBytes, processReceiptBytes, expectedPins: {
    requestSha256: sha(requestBytes), resultSha256: sha(resultBytes), processReceiptSha256: sha(processReceiptBytes),
    checkpointSha256: 'c'.repeat(64), modelId, profileId, workerPid: 401, parentPid: 402 },
  sourceBindings: p.sourceBindings, forCycleId: p.cycle };
}
function capture(p: FixturePacket = packet()): CognitiveReconstructionInput { return captureCognitiveReconstructionInput(seal(p)); }
function sources(): CognitiveNativeSources {
  const memory: MemoryRecord = { ...ref, scopeId: 'synthetic-scope', generation: 1, consentRevision: 1,
    kind: 'claim', basis: 'self_report', statement: originalStatement, sourceRefs: [parentRef],
    recordedAt: 100_000, validFrom: null, validTo: null };
  return { run: { id: 'synthetic-scope', generation: 1, consentRevision: 1, runtimeEpoch: 1, artifactId: null },
    asOf: 100_000, refs: [ref], dependencyRefs: [ref, parentRef], memories: [memory], current: () => true,
    timeCurrent: () => true, complete: () => { throw new Error('NO_RECALL'); } };
}
function context(p = packet()): CognitiveReconstructionContext {
  return prepareCognitiveReconstructionContext(capture(p), p.cycle, sources());
}
function config(countMessages: CognitiveCycleConfig['context']['countMessages'] = messages => messages.length): CognitiveCycleConfig {
  const self = createSubjectSelfModelCore({ identity: { coreId: 'synthetic-reconstruction-self', scopeIdentity: WHO,
    primaryLanguage: 'en', facts: [] } });
  return { context: { strategy: 'structured', maxInputTokens: 8192, maxMessageBytes: 65536,
    tokenizerId: 'synthetic-whole-message-counter', countMessages }, self: () => self.context({ kind: 'identity' }),
    decision: { parameters: MODEL_ONLY_DECISION_POLICY, seed: 11, read: () => ({ initiative: false,
      modulation: { explorationTemperature: .5, proactiveThreshold: .5, restBias: .5, verbosity: .5, riskAversion: .5 } }) },
    diagnostics: { maxBytes: 131072 } };
}
function prepare(c: CognitiveCycleConfig, requestId = 'synthetic-target-cycle', native = sources()) {
  return createCognitiveCycleRuntime(c).prepare({ requestId, sources: native,
    protocolMessages: buildLiveChoiceMessages({ cycleId: requestId, mode: 'PARTICIPATING', input: null }, DECISION_PROTOCOL),
    currentInput: null, think: null, body: null, readMail: false, callsRemaining: 12 });
}
const denied = (fn: () => unknown) => assert.throws(fn, /COGNITIVE_RECONSTRUCTION_UNAVAILABLE/);

test('finite attributes retain every distribution, entropy, support, origin and uncertainty without promotion', () => {
  const p = packet(), c = context(p);
  assert.deepEqual(c.candidate, p.result); assert.deepEqual(c.processReceipt, p.receipt);
  assert.equal(c.visibleInput.base_encoding.length, 55); assert.equal(c.candidate.readiness, 'NOT_USABLE');
  assert.equal(c.candidate.calibration_state, 'NOT_CALIBRATED');
  assert.equal(c.candidate.fields[0]!.basis, 'observed');
  for (const field of c.candidate.fields.slice(1)) {
    assert.equal(field.value, null); assert.equal(field.status, 'unknown'); assert.equal(field.reason, 'not_calibrated');
    assert(field.chain_variance); assert(field.predictor_supported);
  }
  assert.equal(c.candidate.fields[1]!.probabilities.t0, .1);
  assert.match(c.processSemantics, /NOT_SOURCE_AUTHENTICATION_OR_PROCESS_SETTLEMENT/);
  assert(!JSON.stringify(c).includes(originalStatement)); assert(Object.isFrozen(c.candidate.fields[1]!.probabilities));
  const tolerance = packet(); tolerance.result.fields[1]!.normalized_entropy += 5e-7; context(tolerance);
});

test('Python false-mask/null-cue projection discards hidden payload; IDs/refs never alter visible key', () => {
  const a = packet(), b = packet();
  b.request.observed_values.tone = { private: 'HIDDEN_PAYLOAD_MUST_NEVER_LEAK' };
  delete b.request.observed_values.region; delete b.request.cue_values.season;
  b.request.query_id = 'different-caller-id'; b.result.query_id = b.request.query_id;
  const changedRef = { id: 'different-bound-source', revision: 2 };
  b.request.evidence_refs = [changedRef]; b.result.source_refs = [changedRef]; b.sourceBindings[0]!.ref = changedRef;
  const owned = capture(b), native = sources(), altered = { ...native, refs: [changedRef], dependencyRefs: [changedRef, parentRef],
    memories: [{ ...native.memories[0]!, ...changedRef }] };
  const result = prepareCognitiveReconstructionContext(owned, b.cycle, altered);
  assert.deepEqual(result.visibleInput, context(a).visibleInput);
  assert.notEqual(owned.expectedPins.requestSha256, capture(a).expectedPins.requestSha256);
  assert(!JSON.stringify(result).includes('HIDDEN_PAYLOAD')); assert(!JSON.stringify(result.visibleInput).includes(changedRef.id));
  assert(!JSON.stringify(result.visibleInput).includes('different-caller-id'));
});

test('owned capture is detached, closed and getter/proxy-free through setup and HTTP-budget copies', () => {
  const raw = seal(packet()), c = captureCognitiveReconstructionInput(raw), original = c.requestJson;
  raw.requestBytes.fill(0); (raw.sourceBindings[0]!.ref as SourceRef).id = 'mutated';
  assert.equal(copyCognitiveReconstructionInput(c).requestJson, original);
  assert(Object.isFrozen(c) && Object.isFrozen(c.sourceBindings[0]!.ref));
  const base = config(), direct = captureCognitiveCycleConfig({ ...base, reconstruction: c });
  let factories = 0;
  const { self, ...withoutSelf } = base;
  const setup = { ...withoutSelf, reconstruction: c, selfFactory: () => { factories++; return { self, dependencyRefs: [] }; } };
  const captured = captureCognitiveCycleSetupConfig(setup);
  const bound = bindCognitiveCycleHttpBudget(setup, { ...operatorConfig('http://127.0.0.1:1/synthetic').http, maxRequestBytes: 65536 });
  assert.deepEqual(direct.reconstruction, c); assert.deepEqual(captured.reconstruction, c); assert.deepEqual(bound.reconstruction, c);
  assert.equal(factories, 0); assert.equal(prepare({ ...base, reconstruction: c }).context.requiresPrivateOutput, true);
  let touched = 0;
  const getter = { ...c, get forCycleId() { touched++; return 'wrong'; } };
  denied(() => copyCognitiveReconstructionInput(getter));
  denied(() => copyCognitiveReconstructionInput(new Proxy(c, { getPrototypeOf() { touched++; return null; } })));
  denied(() => copyCognitiveReconstructionInput({ ...c, authenticated: true }));
  assert.equal(touched, 0);
});

test('wrong bytes, duplicate JSON keys, malformed UTF8 and open schemas are rejected before consumption', () => {
  const raw = seal(packet());
  denied(() => captureCognitiveReconstructionInput({ ...raw, resultBytes: Buffer.from('{}') }));
  for (const json of ['{"x":1,"x":2}', '{"x":{"q":1,"\\u0071":2}}', '\uFEFF{}']) {
    denied(() => copyCognitiveReconstructionInput({ ...capture(), requestJson: json,
      expectedPins: { ...raw.expectedPins, requestSha256: sha(json) } }));
  }
  // All bindings are resealed; duplicate hidden keys would otherwise be discarded by _visible.
  const duplicate = Buffer.from(Buffer.from(raw.requestBytes).toString('utf8').replace('"tone":null', '"tone":null,"\\u0074one":null'));
  const receipt = JSON.parse(Buffer.from(raw.processReceiptBytes).toString('utf8')) as Record<string, unknown>;
  receipt.request_sha256 = sha(duplicate); const receiptBytes = Buffer.from(JSON.stringify(receipt));
  denied(() => captureCognitiveReconstructionInput({ ...raw, requestBytes: duplicate, processReceiptBytes: receiptBytes,
    expectedPins: { ...raw.expectedPins, requestSha256: sha(duplicate), processReceiptSha256: sha(receiptBytes) } }));
  denied(() => captureCognitiveReconstructionInput({ ...raw, requestBytes: Buffer.from([0xc3, 0x28]) }));
  const p = packet(); Object.assign(p.request, { calibration_gold: 'FORBIDDEN' }); denied(() => capture(p));
  const q = packet(); Object.assign(q.result.fields[0]!, { claim_fact: true }); denied(() => capture(q));
  const r = packet(); Object.assign(r.request.observed_values, { arbitrary_text: 'FORBIDDEN' }); denied(() => capture(r));
});

test('a resealed declaration still must match fixed final source pins, external pins and complete zero-update status', () => {
  for (const mutate of [
    (p: FixturePacket) => { p.receipt.state = 'UNKNOWN'; },
    (p: FixturePacket) => { p.receipt.optimizer_calls = 1; },
    (p: FixturePacket) => { p.receipt.worker_pid = 402; },
    (p: FixturePacket) => { p.receipt.parent_pid = 999; },
    (p: FixturePacket) => { p.receipt.checkpoint_sha256 = 'd'.repeat(64); },
    (p: FixturePacket) => { p.receipt.source_pins['conditional_diffusion_experiment.py'] = 'd'.repeat(64); },
    (p: FixturePacket) => { Object.assign(p.receipt, { physically_settled: true }); },
    (p: FixturePacket) => { p.result.sampler.chains = 4; },
    (p: FixturePacket) => { p.result.visible_query_key = 'e'.repeat(64); },
    (p: FixturePacket) => { p.result.model_id = 'bayes:' + 'a'.repeat(64); },
    (p: FixturePacket) => { p.result.fields[1]!.value = 't3'; p.result.fields[1]!.status = 'reconstructed'; },
    (p: FixturePacket) => { p.result.fields[1]!.normalized_entropy = .01; },
    (p: FixturePacket) => { p.result.fields[1]!.probabilities = { t0: .1, t1: .2, t2: .3 }; },
    (p: FixturePacket) => { p.result.fields[1]!.chain_variance = null; },
    (p: FixturePacket) => { p.result.source_refs = [{ id: 'foreign', revision: 1 }]; },
  ]) { const p = packet(); mutate(p); denied(() => capture(p)); }
});

test('calibrated reconstructed values and inactive no-observation/no-ref unknowns preserve producer semantics', () => {
  const p = packet({ calibrated: true }), probabilities = { t0: .01, t1: .01, t2: .01, t3: .97 };
  Object.assign(p.result.fields[1]!, { value: 't3', status: 'reconstructed', reason: null, probabilities, normalized_entropy: entropy(probabilities) });
  assert.equal(context(p).candidate.fields[1]!.value, 't3');
  p.result.fields[1]!.value = 't0'; denied(() => capture(p));
  for (const inactive of [packet({ observed: false }), packet({ refs: [] }), packet({ observed: false, refs: [] })]) {
    const c = prepareCognitiveReconstructionContext(capture(inactive), inactive.cycle, sources());
    for (const field of c.candidate.fields.filter(field => field.basis === 'inference')) {
      assert.equal(field.value, null); assert.equal(field.status, 'unknown'); assert.equal(field.predictor_supported, false);
      assert.equal(field.chain_variance, null);
      assert.equal(field.reason, inactive.request.observed_mask.shape ? 'no_evidence_refs' : 'no_original_observations');
    }
  }
});

test('DEV_SELECTED cannot reconstruct exact or near-tied maxima; honest uncertain distributions remain consumable', () => {
  for (const gap of [0, 5e-9, 1e-8]) {
    const p = packet({ calibrated: true }), field = p.result.fields.find(field => field.field === 'inscription')!;
    const probabilities = Object.fromEntries(BASE_SCHEMA.fields[4]!.categories.map((category, i) =>
      [category, i === 0 ? .5 + gap / 2 : i === 1 ? .5 - gap / 2 : 0]));
    Object.assign(field, { probabilities, normalized_entropy: entropy(probabilities),
      chain_variance: Object.fromEntries(Object.keys(probabilities).map(category => [category, 0])) });
    assert.equal(context(p).candidate.fields[4]!.status, 'unknown');
    Object.assign(field, { value: 'i0', status: 'reconstructed', reason: null });
    denied(() => capture(p));
  }
});
test('target prepare requires exact memory/revision/statement and original grant dependency closure', () => {
  const c = capture(), s = sources();
  for (const wrong of [ { ...s, memories: [] }, { ...s, refs: [] }, { ...s, dependencyRefs: [ref] },
    { ...s, current: () => false }, { ...s, timeCurrent: () => false },
    { ...s, memories: [{ ...s.memories[0]!, statement: 'changed statement' }] },
    { ...s, memories: [{ ...s.memories[0]!, revision: 2 }] } ]) {
    denied(() => prepareCognitiveReconstructionContext(c, c.forCycleId, wrong));
  }
  denied(() => prepareCognitiveReconstructionContext(c, 'another-cycle', s));
  const badBinding = capture(packet({ statement: 'wrong-original-statement-digest' }));
  assert.equal(prepare({ ...config(), reconstruction: badBinding }, 'another-cycle').context.requiresPrivateOutput, false);
  denied(() => prepare({ ...config(), reconstruction: badBinding }));
  const prepared = prepare({ ...config(), reconstruction: c }, c.forCycleId, s);
  assert.equal(prepared.current(), true);
});

const wire = (option: DecisionOption, payloads: DecisionV4['payloads'] = {}) => JSON.stringify({ version: 4,
  z: Object.fromEntries(DECISION_OPTIONS.map(item => [item, item === option ? 4 : -4])), payloads });
function native(t: TestContext) {
  const root = mkdtempSync(join(tmpdir(), 'if14-consumer-native-'));
  assert(!root.toLowerCase().includes('onedrive')); t.diagnostic('RETAINED_SYNTHETIC_ROOT: ' + root);
  t.mock.method(globalThis, 'fetch', () => { throw new Error('NO_NETWORK_OR_MODEL'); });
  const wall = createManualLiveChoiceClock(100_000), mono = createManualLiveChoiceClock(1000);
  const authority = LocalSqliteAuthority.create({ directory: join(root, 'authority'), authorityId: 'synthetic-if14-authority', custodyDomain: 'synthetic-if14-custody' });
  const vault = AnchoredVault.create({ directory: join(root, 'vault'), vaultId: 'synthetic-if14-vault', identity: 'synthetic-if14-instance',
    storageDomain: 'synthetic-if14-payload', authority, keys: generateKeySet() }, 16, { clock: { wall: wall.read, monotonic: mono.read } });
  const store = vault.store, scope = store.ensureScope(WHO), run = store.beginRun(store.scope(scope.id));
  const memory = createLinuxMemoryAdmission({ minimumAvailableBytes: 1024, maxSampleAgeMs: 1000 },
    { platform: 'linux', clock: mono.read, readMeminfo: () => 'MemTotal: 8388608 kB\nMemAvailable: 4194304 kB\n' });
  type Request = Parameters<RawTextPort['generate']>[0];
  const calls: { requestId: string; messages: string }[] = [], gates: boolean[] = [];
  const steps: Array<(request: Request) => Promise<string>> = [];
  let sends = 0;
  const raw: RawTextPort = Object.freeze({ generate(request: Request) {
    calls.push({ requestId: request.requestId, messages: JSON.stringify(request.messages) });
    const step = steps.shift();
    return step ? step(request) : Object.freeze(Promise.reject(new Error('UNPLANNED_SYNTHETIC_RAW')));
  } });
  const answer = (value: string, beforeGate?: () => void) => steps.push(request => {
    beforeGate?.(); const passed = request.validateBeforeSend() === true; gates.push(passed);
    if (!passed) return Object.freeze(Promise.reject(new Error('SYNTHETIC_FINAL_GATE_REFUSED')));
    sends++; return Object.freeze(Promise.resolve(value));
  });
  const worker = createAnchoredLiveChoiceWorker({ vault, raw, memory,
    limits: { total: 16, hourly: 16, daily: 16 }, clock: mono.read });
  const service = createChatHttpService({ publicOrigin: 'https://if14.synthetic.invalid',
    sender: { id: 'synthetic-sender', displayName: 'Synthetic sender' }, channel: { id: 'synthetic-channel', displayName: 'Synthetic channel' },
    clock: { wall: wall.read, monotonic: mono.read } });
  let host: ReturnType<typeof createAnchoredPublishedMemoryLiveDeliveryHost> | null = null;
  const mount = (cognitiveCycle: CognitiveCycleConfig, refs: SourceRef[] = []) => host = createAnchoredPublishedMemoryLiveDeliveryHost({
    worker, run, identity: WHO, service, route: { lease: 'synthetic-if14-route', senderId: 'synthetic-sender', channelId: 'synthetic-channel',
      decide: true, takeInput: true, express: true }, contextGrant: { purpose: 'PUBLISHED_MEMORY_FOR_EXPLICIT_LIVE_CHOICE',
      refs, read: true, choiceUse: true, disclosure: 'BOUND_ROUTE' }, timeoutMs: 2000, clock: mono.read, cognitiveCycle });
  const seed = (key: string, validTo: number | null = null) => {
    const source = store.acceptEvent(store.scope(scope.id), { source: 'synthetic-if14', eventKey: key,
      evidence: { speakerId: WHO.subjectId, speakerRole: 'subject', mode: 'self_report',
        selectedText: 'RAW_EVENT_NOT_CONSUMER_FEATURE_' + key, occurredAt: null } });
    const ref = publish(store, store.scope(scope.id), [source], { kind: 'claim', basis: 'self_report',
      statement: originalStatement, validFrom: null, validTo });
    return { source, ref };
  };
  const enter = async () => {
    const selection = host!.select(emptySlots()); answer(decision('ENTER'));
    assert.equal((await host!.consider({ requestId: 'enter', selection })).kind, 'DECIDED');
    await until(() => !host!.snapshot().actualPending); return selection;
  };
  // Pick a middle PRNG draw, not a fitted policy or retry of a native request.
  const id = (label: string) => {
    for (let i = 0; i < 256; i++) {
      const id = label + '-' + i, seed = createHash('sha256').update(JSON.stringify([11, run, id])).digest().readUInt32BE(0);
      const decision = { version: 4 as const, z: Object.fromEntries(DECISION_OPTIONS.map(o => [o, 0])) as DecisionV4['z'], payloads: {} };
      const selected = selectDecision({ decision, mask: Object.fromEntries(DECISION_OPTIONS.map(o => [o, true])) as DecisionMask,
        modulation: { explorationTemperature: .5, proactiveThreshold: .5, restBias: .5, verbosity: .5, riskAversion: .5 },
        initiative: false, seed, parameters: MODEL_ONLY_DECISION_POLICY });
      if (selected.draw !== null && selected.draw > .25 && selected.draw < .75) return id;
    }
    assert.fail('synthetic middle draw unavailable');
  };
  const facts = () => {
    const db = new DatabaseSync(':memory:');
    try {
      db.deserialize(store.snapshot());
      return { memories: db.prepare("SELECT * FROM nodes WHERE type='memory' ORDER BY id").all(),
        proposals: db.prepare("SELECT * FROM jobs WHERE kind='memory' ORDER BY id").all() };
    } finally { db.close(); }
  };
  t.after(async () => { host?.close(); await until(() => !host?.snapshot().actualPending);
    service.owner.close(); memory.close(); vault.close(); authority.close(); });
  return { root, wall, mono, vault, store, scope, calls, gates, answer, mount, seed, enter, facts, id, sends: () => sends };
}
function action(messages: string): { reconstruction?: CognitiveReconstructionContext } {
  const result = (JSON.parse(messages) as Array<{ content: string }>).map(message => {
    try { return JSON.parse(message.content) as Record<string, unknown>; } catch { return null; }
  }).find(value => value?.purpose === 'native-cognitive-action-context');
  assert(result); return result;
}
function selected(result: CognitiveCycleResult, option: DecisionOption = 'SILENT') {
  assert.equal(result.kind, 'SELECTED'); assert.equal('option' in result && result.option, option);
}

test('native consumption counts exact full outbound bytes, forces private mask and never writes MemoryRecord/Proposal', async t => {
  const f = native(t), item = f.seed('full-result'), id = f.id('target'), p = packet({ refs: [item.ref], cycle: id });
  p.request.observed_values.tone = 'HIDDEN_VALUE_NOT_IN_CONTEXT';
  const counted: string[] = [], base = config(messages => { counted.push(JSON.stringify(messages)); return messages.length; });
  const host = f.mount({ ...base, reconstruction: capture(p), memoryFeeling: { mode: 'categorical', demand: .7 },
    evaluationContext: { kind: 'SUPPLIED_EVALUATION_CONTEXT_V1', setting: null, privateContext: [], turns: [], recent: [], state: null },
    evaluationDisclosure: 'USE_EXISTING_BOUND_ROUTE' }, [item.ref]);
  const selection = await f.enter(), before = f.facts(); f.answer(wire('SILENT'));
  const result = await host.considerCognitive({ requestId: id, selection }); selected(result);
  await until(() => !host.snapshot().actualPending);
  const outbound = f.calls.at(-1)!.messages, c = action(outbound).reconstruction!;
  assert(counted.includes(outbound)); assert.deepEqual(c.candidate, p.result);
  assert(!outbound.includes(originalStatement)); assert(!outbound.includes('RAW_EVENT_NOT_CONSUMER_FEATURE'));
  assert(!outbound.includes('HIDDEN_VALUE_NOT_IN_CONTEXT'));
  const diagnostic = result.observation!.diagnostic!;
  assert.equal(diagnostic.context!.requiresPrivateOutput, true);
  for (const option of ['RECALL', 'SPEAK', 'ASK', 'ACT'] as const) assert.equal(diagnostic.decision!.mask[option], false);
  assert.deepEqual(diagnostic.context!.selectedIds.memory, []);
  assert.deepEqual(diagnostic.context!.memoryFeeling!.presentedRefs, []);
  assert.deepEqual(diagnostic.context!.memoryFeeling!.availableRecords.map(row => row.ref), [item.ref]);
  assert.equal(diagnostic.publicOffer, null); assert.equal(result.observation!.execution.delivery, null);
  assert.deepEqual(f.facts(), before); assert.equal(f.vault.requestReceipt(id)?.state, 'completed_no_output');
  assert.equal(f.calls.length, 2); assert.equal(f.sends(), 2);
  // Config is static; a later explicit cycle is still usable without this candidate or its private flag.
  f.answer(wire('SILENT')); const next = await host.considerCognitive({ requestId: f.id('different'), selection }); selected(next);
  assert.equal(action(f.calls.at(-1)!.messages).reconstruction, undefined);
  assert.equal(next.observation!.diagnostic!.context!.requiresPrivateOutput, false);
  const duplicate = await host.considerCognitive({ requestId: id, selection });
  assert.equal(duplicate.kind, 'NOT_STARTED'); assert.equal('code' in duplicate && duplicate.code, 'INTERACTION_TERMINATED');
  assert.equal(duplicate.observation!.callsBefore, 3); assert.equal(duplicate.observation!.callsAfter, 3);
  assert.equal(f.calls.length, 3); assert.deepEqual(f.facts(), before);
});

test('absent reconstruction preserves original compiled message bytes and public eligibility', async t => {
  const f = native(t), base = config(), host = f.mount(base), selection = await f.enter(), id = f.id('absent');
  f.answer(wire('SILENT')); const result = await host.considerCognitive({ requestId: id, selection }); selected(result);
  const self = base.self(), expected = composeCycleContext({ identity: { english: self.factCard + '\nUnknowns: ' + JSON.stringify(self.unknowns)
    + '\nContinuity: ' + JSON.stringify(self.continuity), citations: [] }, currentInput: null, history: [], think: null,
    memory: [], openItems: [], body: null }, { ...base.context,
    protocolMessages: [...buildLiveChoiceMessages({ cycleId: id, mode: 'PARTICIPATING', input: null }, DECISION_PROTOCOL),
      { role: 'user', content: JSON.stringify({ purpose: 'native-cognitive-action-context', readMailId: null,
        pending: [], memoryConfidence: null, effort: null }) }] });
  assert.equal(expected.status, 'available'); if (expected.status !== 'available') assert.fail();
  assert.equal(f.calls.at(-1)!.messages, JSON.stringify(expected.messages));
  assert.equal(result.observation!.diagnostic!.context!.requiresPrivateOutput, false);
  assert.equal(result.observation!.diagnostic!.decision!.mask.SPEAK, true);
});

test('wrong digest, revision or grant on the designated native cycle fails closed before raw dispatch', async t => {
  for (const mismatch of ['statement', 'revision', 'grant'] as const) {
    const f = native(t), item = f.seed(mismatch), id = f.id('mismatch'), p = packet({ refs: [item.ref], cycle: id });
    if (mismatch === 'statement') p.sourceBindings[0]!.statementSha256 = sha('other statement');
    if (mismatch === 'revision') {
      const changed = { ...item.ref, revision: 2 }; p.request.evidence_refs = [changed]; p.result.source_refs = [changed]; p.sourceBindings[0]!.ref = changed;
    }
    const host = f.mount({ ...config(), reconstruction: capture(p) }, mismatch === 'grant' ? [] : [item.ref]);
    const selection = await f.enter(), before = f.facts();
    const result = await host.considerCognitive({ requestId: id, selection }); assert.notEqual(result.kind, 'SELECTED');
    assert.equal(f.calls.length, 1); assert.equal(f.sends(), 1); assert.deepEqual(f.facts(), before);
  }
});

test('the whole required reconstruction obeys both original token and serialized message byte limits', async t => {
  for (const limit of ['tokens', 'bytes'] as const) {
    const f = native(t), item = f.seed(limit), id = f.id('budget'), seen: string[] = [];
    const base = config(messages => { const text = JSON.stringify(messages); seen.push(text); return text.includes('if14-conditional-reconstruction/v1') ? 9000 : 1; });
    const host = f.mount({ ...base, reconstruction: capture(packet({ refs: [item.ref], cycle: id })),
      context: { ...base.context, maxMessageBytes: limit === 'bytes' ? 5000 : 65536,
        countMessages: limit === 'bytes' ? messages => messages.length : base.context.countMessages } }, [item.ref]);
    const selection = await f.enter(), result = await host.considerCognitive({ requestId: id, selection });
    assert.notEqual(result.kind, 'SELECTED'); assert.equal(f.calls.length, 1);
    if (limit === 'tokens') assert(seen.some(text => action(text).reconstruction?.candidate.fields.length === 6));
  }
});

test('native source revocation/expiry during counting and at raw final send retain the original fences', async t => {
  for (const point of ['count-revoke', 'count-expire', 'send-expire'] as const) {
    const f = native(t), item = f.seed(point, 100_010), id = f.id(point); let changed = false;
    const base = config(messages => {
      if (!changed && point.startsWith('count')) {
        changed = true;
        if (point === 'count-revoke') f.store.revoke(f.store.scope(f.scope.id), item.source);
        else f.wall.advanceTo(100_010);
      }
      return messages.length;
    });
    const host = f.mount({ ...base, reconstruction: capture(packet({ refs: [item.ref], cycle: id })) }, [item.ref]);
    const selection = await f.enter();
    if (point === 'send-expire') f.answer(wire('SILENT'), () => f.wall.advanceTo(100_010));
    const result = await host.considerCognitive({ requestId: id, selection }); assert.notEqual(result.kind, 'SELECTED');
    assert.equal(f.sends(), 1); assert.equal(f.vault.reserved, 1);
    assert.equal(f.calls.length, point === 'send-expire' ? 2 : 1);
    if (point === 'send-expire') assert.equal(f.gates.at(-1), false);
  }
});

test('a reconstructed private THINK follows original RAM note lifetime on explicit later cycles', async t => {
  const f = native(t), item = f.seed('think', 100_020), id = f.id('think');
  const host = f.mount({ ...config(), reconstruction: capture(packet({ refs: [item.ref], cycle: id })) }, [item.ref]);
  const selection = await f.enter(), before = f.facts();
  f.answer(wire('THINK', { THINK: { note: 'PRIVATE_IF14_SYNTHETIC_DERIVATIVE' } }));
  selected(await host.considerCognitive({ requestId: id, selection }), 'THINK');
  assert(!JSON.stringify(host.snapshot()).includes('PRIVATE_IF14_SYNTHETIC_DERIVATIVE'));
  f.answer(wire('THINK', { THINK: { note: 'PRIVATE_IF14_SUCCESSOR' } }));
  const next = await host.considerCognitive({ requestId: f.id('think-successor'), selection: host.select(emptySlots()) }); selected(next, 'THINK');
  assert.match(f.calls.at(-1)!.messages, /PRIVATE_IF14_SYNTHETIC_DERIVATIVE/);
  assert.equal(action(f.calls.at(-1)!.messages).reconstruction, undefined);
  assert.equal(next.observation!.diagnostic!.context!.requiresPrivateOutput, true);
  assert.equal(next.observation!.diagnostic!.decision!.mask.SPEAK, false);
  assert.deepEqual(f.facts(), before);
  f.wall.advanceTo(100_020);
  const last = await host.considerCognitive({ requestId: f.id('expired-original'), selection: host.select(emptySlots()) });
  assert.notEqual(last.kind, 'SELECTED'); assert.equal(f.calls.length, 3);
});
