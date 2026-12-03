import assert from 'node:assert/strict';
import { createHash } from 'node:crypto';
import { mkdtempSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import test from 'node:test';
import type { TestContext } from 'node:test';
import { generateKeySet } from '../src/anchored-codec.ts';
import { AnchoredVault } from '../src/anchored-vault.ts';
import { createAnchoredLiveChoiceWorker, createAnchoredPublishedMemoryLiveDeliveryHost } from '../src/anchored-published-memory-live-choice-host.ts';
import { createChatHttpService } from '../src/chat-http-service.ts';
import { DECISION_OPTIONS } from '../src/cognitive-decision-codec.ts';
import type { DecisionOption } from '../src/cognitive-decision-codec.ts';
import { MODEL_ONLY_DECISION_POLICY, selectDecision } from '../src/cognitive-decision-policy.ts';
import type { DecisionMask } from '../src/cognitive-decision-policy.ts';
import { COGNITIVE_DECISION_V5_RESPONSE_FORMAT, projectDecisionV5 } from '../src/cognitive-effector-decision.ts';
import { createPerceptualDriver } from '../src/perceptual-driver.ts';
import type { PerceptualDriverObservation } from '../src/perceptual-driver.ts';
import { createPerceptualCycle } from '../src/perceptual-cycle.ts';
import { EDGE_IFACE } from '../src/edge-percept-contract.ts';
import type { EffectorCommand, ReadCommand, SayCommand, WriteCommand, HeardRecord } from '../src/edge-percept-contract.ts';
import type { DecisionV5 } from '../src/cognitive-effector-decision.ts';
import type { CognitiveCycleConfig } from '../src/cognitive-cycle-runtime.ts';
import { bindCognitiveCycleHttpBudget, captureCognitiveCycleConfig, cognitiveMessageByteLimit } from '../src/cognitive-cycle-runtime.ts';
import { captureCognitiveReconstructionInput, COGNITIVE_RECONSTRUCTION_SOURCE_PINS } from '../src/cognitive-reconstruction-input.ts';
import { BASE_SCHEMA, QUERY_FORMAT, QUERY_SCHEMA_FINGERPRINT, canonicalJson } from '../scripts/reconstruction-projection-provider.ts';
import { serializeRawTextRequest } from '../src/raw-text-http.ts';
import type { RawTextHttpConfig, RawTextPort } from '../src/raw-text-http.ts';
import { createSubjectSelfModelCore } from '../src/subject-self-model-core.ts';
import { createManualLiveChoiceClock } from '../src/live-choice-host.ts';
import type { CognitiveCycleResult } from '../src/live-choice-host.ts';
import { createLinuxMemoryAdmission } from '../src/linux-memory-admission.ts';
import { LocalSqliteAuthority } from '../src/local-sqlite-authority.ts';
import { BodyStateOwner } from '../src/body-state.ts';
import type { BodyChoiceContextConfig } from '../src/body-choice-context.ts';
import { scene } from './scene-authority-fixtures.ts';
import { hash } from '../src/wf1-json.ts';
import { publish } from './retrieval-fixtures.ts';
import type { NativePerceptualSnapshot, PerceptualCyclePort, PerceptualDispatch, PerceptualAction } from '../src/perceptual-cycle-port.ts';
import { emptySlots, scriptedRaw, until, WHO } from './fixtures/text-instance-launcher-child.ts';

// Native Host/budget/source tests with a synthetic typed edge port. The real perceptual
// journal and v0.3 report path have separate tests; these are not model/device evidence.
const modulation = { explorationTemperature: .5, proactiveThreshold: .5, restBias: .5, verbosity: .5, riskAversion: .5 };
const all = Object.fromEntries(DECISION_OPTIONS.map(o => [o, true])) as DecisionMask;
const value = (option: DecisionOption, payloads: DecisionV5['payloads'] = {}): DecisionV5 => ({
  version: 5, z: Object.fromEntries(DECISION_OPTIONS.map(o => [o, o === option ? 4 : -4])) as DecisionV5['z'], payloads,
});
const childId = (id: string) => 'read-' + createHash('sha256').update(id).digest('hex').slice(0, 48);

function edge() {
  let text = 'You heard “a blue triangle”, probably; another hypothesis was “a blue trial”.\nUnread item m1 from Synthetic, short.';
  let current = true, outputAvailable = true, captures = 0;
  let readableItems: readonly string[] = ['m1'];
  const commits: Array<{ requestId: string; action: PerceptualAction | null }> = [];
  let readResult: 'COMPLETED' | 'INTERRUPTED' | 'UNKNOWN' | null = null;
  let resolveRead: ((value: 'COMPLETED' | 'INTERRUPTED' | 'UNKNOWN') => void) | null = null;
  const port: PerceptualCyclePort = Object.freeze({
    capture(): NativePerceptualSnapshot {
      captures++;
      return Object.freeze({ text, digest: createHash('sha256').update(text).digest('hex'), readableItems: Object.freeze([...readableItems]),
        outputAvailable, current: () => current, timeCurrent: () => current });
    },
    commit(input): PerceptualDispatch {
      assert.equal(input.validateBeforeSend(), true);
      commits.push({ requestId: input.requestId, action: input.action });
      if (input.action === null) return Object.freeze({ kind: 'PERCEPTUAL_DISPATCH', commands: [], readActionId: null });
      if (input.action.kind === 'read') return Object.freeze({ kind: 'PERCEPTUAL_DISPATCH',
        commands: [Object.freeze({ actionId: 'read-one', kind: 'READ', state: 'HANDED_OVER' })], readActionId: 'read-one' });
      assert.ok(input.action.kind === 'output');
      const mode = input.action.utterance.mode;
      return Object.freeze({ kind: 'PERCEPTUAL_DISPATCH',
        commands: Object.freeze((mode === 'SAY' ? ['SAY'] as const : mode === 'WRITE' ? ['WRITE'] as const : ['SAY', 'WRITE'] as const)
          .map(kind => Object.freeze({ actionId: kind.toLowerCase(), kind, state: 'HANDED_OVER' as const }))), readActionId: null });
    },
    waitRead(_id, signal) {
      if (readResult !== null) return Promise.resolve(readResult);
      return new Promise(resolve => {
        const done = (status: 'COMPLETED' | 'INTERRUPTED' | 'UNKNOWN') => { signal.removeEventListener('abort', abort); resolveRead = null; resolve(status); };
        const abort = () => done('UNKNOWN');
        resolveRead = done;
        if (signal.aborted) abort(); else signal.addEventListener('abort', abort, { once: true });
      });
    },
  });
  return { port, commits, get captures() { return captures; },
    invalidate() { current = false; },
    noOutput() { outputAvailable = false; },
    read(status: 'COMPLETED' | 'INTERRUPTED' | 'UNKNOWN' = 'COMPLETED') {
      text = 'You read “the synthetic answer is seven”.'; readableItems = []; readResult = status; resolveRead?.(status);
    },
  };
}

// One completed synthetic finite-attribute declaration, with no observations or source refs.
// Its original runtime private-context flag is exercised; no predictor/process/device is run.
function privateReconstruction(forCycleId: string): NonNullable<CognitiveCycleConfig['reconstruction']> {
  const sha = (bytes: string | Uint8Array) => createHash('sha256').update(bytes).digest('hex');
  const modelId = 'categorical-diffusion:' + 'a'.repeat(64), profileId = 'b'.repeat(64), checkpoint = 'c'.repeat(64);
  const observed_mask = Object.fromEntries(BASE_SCHEMA.fields.map(field => [field.key, false]));
  const request = { format: 'if14-reconstruction-request/v1', query_id: 'synthetic-private-think',
    observed_values: {}, observed_mask, cue_values: {}, evidence_refs: [], expected_model_id: modelId, expected_profile_id: profileId };
  const result = { kind: 'reconstructed', fields: BASE_SCHEMA.fields.map(field => ({ field: field.key, value: null,
    probabilities: Object.fromEntries(field.categories.map(category => [category, 1 / field.categories.length])), normalized_entropy: 1,
    status: 'unknown', basis: 'inference', reason: 'no_original_observations', predictor_supported: false, chain_variance: null })),
    source_refs: [], conditioning_projection_ref: null, model_id: modelId, schema_id: BASE_SCHEMA.schema_id,
    schema_fingerprint: QUERY_SCHEMA_FINGERPRINT, profile_id: profileId, calibration_state: 'NOT_CALIBRATED', nearest_match_count: null,
    readiness: 'NOT_USABLE', format: 'if14-conditional-reconstruction/v1', query_id: request.query_id,
    semantics: 'CONDITIONAL_INFERENCE_NOT_FACT', visible_query_key: sha(canonicalJson({ format: QUERY_FORMAT,
      query_schema_fingerprint: QUERY_SCHEMA_FINGERPRINT, observed_values: {}, observed_mask, cue_values: {} })),
    sampler: { steps: 16, chains: 8, hidden: 368, time_width: 16, cosine_offset: .008, auxiliary_ce: 1, sampler_seed: 20261106 },
    source_authorization: 'CALLER_MUST_REVALIDATE_CURRENT_SOURCES', uncertainty_semantics: 'FINITE_CHAIN_DISAGREEMENT_NOT_CALIBRATED_ERROR_BOUND' };
  const requestBytes = Buffer.from(JSON.stringify(request)), resultBytes = Buffer.from(JSON.stringify(result));
  const processReceiptBytes = Buffer.from(JSON.stringify({ worker_pid: 401, parent_pid: 402, optimizer_calls: 0, checkpoint_sha256: checkpoint,
    output_sha256: sha(resultBytes), request_sha256: sha(requestBytes), source_pins: COGNITIVE_RECONSTRUCTION_SOURCE_PINS,
    state: 'INFERENCE_COMPLETE_NOT_SOURCE_AUTHENTICATION', model_id: modelId, profile_id: profileId, elapsed_seconds: .125, peak_rss_bytes: 1024 }));
  return captureCognitiveReconstructionInput({ requestBytes, resultBytes, processReceiptBytes, sourceBindings: [], forCycleId,
    expectedPins: { requestSha256: sha(requestBytes), resultSha256: sha(resultBytes), processReceiptSha256: sha(processReceiptBytes),
      checkpointSha256: checkpoint, modelId, profileId, workerPid: 401, parentPid: 402 } });
}

function native(t: TestContext, perception: PerceptualCyclePort, options: { maxCalls?: number; timeoutMs?: number; takeInput?: boolean; image?: boolean;
  bodyChoice?: BodyChoiceContextConfig; thinkContinuation?: 'once';
  disclosure?: 'NONE' | 'BOUND_ROUTE'; recall?: boolean; reconstructionFor?: DecisionV5;
  diagnostics?: boolean | 'V2'; diagnosticBytes?: number; observeRaw?: (request: Parameters<RawTextPort['generate']>[0]) => void } = {}) {
  const root = mkdtempSync(join(tmpdir(), 'perceptual-cognitive-'));
  assert(!root.toLowerCase().includes('onedrive')); t.diagnostic('RETAINED_SYNTHETIC_ROOT: ' + root);
  const wall = createManualLiveChoiceClock(100_000), mono = createManualLiveChoiceClock(1000), maxCalls = options.maxCalls ?? 16;
  const authority = LocalSqliteAuthority.create({ directory: join(root, 'authority'), authorityId: 'perceptual-authority', custodyDomain: 'perceptual-custody' });
  const vault = AnchoredVault.create({ directory: join(root, 'vault'), vaultId: 'perceptual-vault', identity: 'perceptual-instance',
    storageDomain: 'perceptual-payload', authority, keys: generateKeySet() }, maxCalls, { clock: { wall: wall.read, monotonic: mono.read } });
  const store = vault.store, scope = store.ensureScope(WHO), run = store.beginRun(store.scope(scope.id));
  const memory = createLinuxMemoryAdmission({ minimumAvailableBytes: 1024, maxSampleAgeMs: 1000 },
    { platform: 'linux', clock: mono.read, readMeminfo: () => 'MemTotal: 8388608 kB\nMemAvailable: 4194304 kB\n' });
  let imageCalls = 0;
  const imageModel = Object.freeze({ id: 'synthetic-image-model', version: '1' });
  const image = options.image ? { worker: Object.freeze({ id: 'synthetic-image-worker', model: imageModel, generation: new AbortController().signal,
    process: () => { imageCalls++; return Promise.reject(new Error('IMAGE_MUST_NOT_START_WHILE_READ_PENDING')); } }), authorize: () => true } : undefined;
  const event = options.image || options.bodyChoice !== undefined ? store.acceptEvent(store.scope(scope.id), { source: 'synthetic-image', eventKey: 'one',
    evidence: { speakerId: WHO.subjectId, speakerRole: 'subject', mode: 'self_report', selectedText: 'Synthetic image source', occurredAt: null } }) : null;
  const fact = event === null ? null : publish(store, store.scope(scope.id), [event], { kind: 'claim', basis: 'self_report', statement: 'Synthetic image source', validFrom: null, validTo: null });
  const refs = fact === null ? [] : [{ id: fact.id, revision: fact.revision }];
  const script = scriptedRaw(), raw: RawTextPort = options.observeRaw === undefined ? script.raw : Object.freeze({
    generate(request: Parameters<RawTextPort['generate']>[0]): Promise<string> {
      options.observeRaw!(request); return script.raw.generate(request); // Return the original synthetic promise.
    },
  });
  const worker = createAnchoredLiveChoiceWorker({ vault, raw, memory,
    limits: { total: maxCalls, hourly: maxCalls, daily: maxCalls }, clock: mono.read, ...(image === undefined ? {} : { image }) });
  const service = createChatHttpService({ publicOrigin: 'https://perceptual.synthetic.invalid',
    sender: { id: 'synthetic-sender', displayName: 'Synthetic sender' }, channel: { id: 'synthetic-channel', displayName: 'Synthetic channel' },
    clock: { wall: wall.read, monotonic: mono.read } });
  const self = createSubjectSelfModelCore({ identity: { coreId: 'synthetic-perceptual-self', scopeIdentity: WHO, primaryLanguage: 'en', facts: [] } });
  const selected = (id: string, wire: DecisionV5, mask: DecisionMask): DecisionOption | null => {
    const seed = createHash('sha256').update(JSON.stringify([11, run, id])).digest().readUInt32BE(0);
    return selectDecision({ decision: projectDecisionV5(wire), mask, modulation, initiative: false, seed, parameters: MODEL_ONLY_DECISION_POLICY }).selected?.option ?? null;
  };
  // Select a reproducible fixture seed, rather than pretending the native stochastic policy is argmax.
  const idFor = (wire: DecisionV5, next?: DecisionV5, prefix = 'perceptual-', mask: DecisionMask = all): string => {
    const desired = DECISION_OPTIONS.find(k => wire.z[k] === 4)!;
    const nextDesired = next && DECISION_OPTIONS.find(k => next.z[k] === 4);
    for (let n = 0; n < 4096; n++) {
      const id = prefix + n;
      if (selected(id, wire, mask) === desired && (!next || selected(options.thinkContinuation === 'once' && desired === 'THINK' ? thinkChildId(id) : childId(id), next, mask) === nextDesired)) return id;
    }
    throw new Error('SYNTHETIC_FIXTURE_SEED_NOT_FOUND');
  };
  let recallCalls = 0;
  const calibration = { status: 'NO_QUALIFIED_POLICY' as const, minimumTopScore: null, minimumGap: null, counts: null };
  const counted: string[] = [];
  const config: CognitiveCycleConfig = { context: { strategy: 'structured', maxInputTokens: 8192, maxMessageBytes: 32768,
    tokenizerId: 'synthetic-message-counter-only', countMessages: messages => { counted.push(JSON.stringify(messages)); return messages.length; } },
    self: () => self.context({ kind: 'identity' }), perception,
    ...(options.thinkContinuation === undefined ? {} : { thinkContinuation: options.thinkContinuation }),
    ...(options.diagnostics ? { diagnostics: { maxBytes: options.diagnosticBytes ?? 131072, ...(options.diagnostics === 'V2' ? { version: 'V2' as const } : {}) } } : {}),
    ...(options.reconstructionFor === undefined ? {} : { reconstruction: privateReconstruction(idFor(options.reconstructionFor)) }),
    ...(options.recall ? { recall: { scope: 'native-4' as const, modelId: 'synthetic-unused-recall', limit: 1,
      policy: { version: 1 as const, featureSchema: 'memory-hybrid-bm25-dense-metadata-v1' as const,
        coefficients: Array(10).fill(0), centers: Array(9).fill(0), scales: Array(9).fill(1),
        calibration: { lexical: calibration, dense: calibration, hybrid: calibration } },
      encode: (request: Parameters<NonNullable<CognitiveCycleConfig['recall']>['encode']>[0]) => {
        recallCalls++; assert.equal(request.validateBeforeSend(), true);
        const vector = Array.from({ length: 384 }, (_, i) => Number(i === 0));
        return Promise.resolve({ query: vector, candidates: request.candidates.map(c => ({ ref: c.ref, embedding: vector })) }); } } } : {}),
    decision: { parameters: MODEL_ONLY_DECISION_POLICY, seed: 11, read: () => ({ modulation, initiative: false }) } };
  const host = createAnchoredPublishedMemoryLiveDeliveryHost({ worker, run, identity: WHO, service,
    route: { lease: 'perceptual-route', senderId: 'synthetic-sender', channelId: 'synthetic-channel',
      decide: true, takeInput: options.takeInput ?? true, express: true },
    contextGrant: { purpose: 'PUBLISHED_MEMORY_FOR_EXPLICIT_LIVE_CHOICE', refs, read: true, choiceUse: true, disclosure: options.disclosure ?? 'BOUND_ROUTE' },
    timeoutMs: options.timeoutMs ?? 5000, clock: mono.read, cognitiveCycle: config,
    ...(options.bodyChoice === undefined ? {} : { bodyChoice: options.bodyChoice }) });
  const enter = async () => {
    const selection = host.select({ ...emptySlots(), goal: refs[0] ?? null }), start = value('SILENT');
    script.answer(JSON.stringify(start));
    const result = await host.considerCognitive({ requestId: idFor(start, undefined, 'awake-start-'), selection });
    assert.equal(result.kind === 'SELECTED' && result.option, 'SILENT');
    await until(() => !host.snapshot().actualPending); return selection;
  };
  t.after(() => { host.close(); service.owner.close(); memory.close(); vault.close(); authority.close(); });
  const imageRequest = (selection: ReturnType<typeof host.select>) => {
    assert(event); const selectedScope = store.scope(scope.id), epoch = { id: selectedScope.id, generation: selectedScope.generation, consentRevision: selectedScope.consentRevision };
    const sourceRef = { id: event.id, revision: event.revision }, declarations = scene(epoch, sourceRef);
    const bytes = Buffer.from('iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAQAAAC1HAwCAAAAC0lEQVR42mP8/x8AAwMCAO+jRZkAAAAASUVORK5CYII=', 'base64');
    return { requestId: 'image-during-read', selection, bytes, catalogJson: JSON.stringify(declarations.catalog), packetJson: JSON.stringify(declarations.packet),
      requestJson: JSON.stringify({ version: 1, kind: 'static_image_request', id: 'image-during-read', epoch, sourceRefs: [sourceRef],
        media: { sha256: hash(bytes), modality: 'image', acquisition: 'synthetic', sourceRef, capturedAt: wall.read(), acquiredAt: wall.read() },
        validUntil: wall.read() + 60_000, model: imageModel, question: 'Describe the synthetic pixel.', task: 'caption', normalization: null }) };
  };
  return { root, wall, mono, vault, store, run, refs, script, host, enter, idFor, counted, config, imageRequest,
    revokeSource() { assert(fact); store.revoke(store.scope(scope.id), { id: fact.id, revision: fact.revision }); },
    get imageCalls() { return imageCalls; }, get recallCalls() { return recallCalls; } };
}

test('native V5 sends the closed schema once and exposes duplicate-field failure without retry', async t => {
  const requests: Parameters<RawTextPort['generate']>[0][] = [];
  const e = edge(), f = native(t, e.port, { diagnostics: true, observeRaw: request => { requests.push(request); } });
  const selection = f.host.select(emptySlots()), requestId = 'schema-duplicate-once';
  const valid = JSON.stringify(value('SILENT'));
  f.script.answer(valid.slice(0, -1) + ',"payloads":{}}');
  const result = await f.host.considerCognitive({ requestId, selection });
  assert.equal(result.kind, 'UNKNOWN'); assert.equal('code' in result && result.code, 'INVALID_DECISION');
  assert.equal(result.observation?.diagnostic?.status, 'AVAILABLE');
  assert.deepEqual(result.observation?.diagnostic?.decisionDecode, { stage: 'WIRE', reason: 'DUPLICATE_FIELD', field: 'payloads' });
  assert.equal(result.observation?.diagnostic?.decision, null);
  assert.equal(requests.length, 1); assert.equal(requests[0]!.responseFormat, COGNITIVE_DECISION_V5_RESPONSE_FORMAT);
  assert.deepEqual(f.script.gates, [true]); assert.equal(f.vault.reserved, 1); assert.equal(e.commits.length, 0);
  assert.equal(f.vault.requestReceipt(requestId)?.state, 'unknown');
  await until(() => !f.host.snapshot().actualPending);
  const repeated = await f.host.considerCognitive({ requestId, selection });
  assert.equal(repeated.kind, 'NOT_STARTED'); assert.equal('code' in repeated && repeated.code, 'INTERACTION_TERMINATED');
  assert.equal(requests.length, 1); assert.equal(f.vault.reserved, 1);
});

test('native V5 missing THINK payload stays valid and its exact schema bytes reduce only the V5 HTTP budget', async t => {
  const e = edge(), f = native(t, e.port, { diagnostics: true }), selection = f.host.select(emptySlots());
  f.script.answer(JSON.stringify(value('THINK')));
  const result = await f.host.considerCognitive({ requestId: 'missing-think-payload', selection });
  assert.equal(result.kind, 'SELECTED'); assert(result.kind === 'SELECTED' && ['REST', 'SILENT'].includes(result.option));
  const diagnostic = result.observation?.diagnostic, trace = diagnostic?.decision;
  assert.equal(diagnostic?.status, 'AVAILABLE');
  assert.deepEqual(diagnostic?.decisionDecode, { stage: 'SCHEMA', reason: 'VALID', field: null });
  assert(trace); assert.equal(trace.mask.THINK, true); assert.equal(trace.selection.effectiveMask.THINK, false);
  assert.equal(trace.selection.probabilities.THINK, 0); assert.equal(trace.selection.selected?.option, result.kind === 'SELECTED' && result.option);
  assert.equal(f.script.calls.length, 1); assert.equal(f.vault.reserved, 1); assert.deepEqual(e.commits.map(c => c.action), [null]);
  assert.match(f.script.calls[0]!.messages, /needs its corresponding payload/);
  assert.match(f.script.calls[0]!.messages, /not a prerequisite before every answer/);
  const http: RawTextHttpConfig = { endpoint: 'https://synthetic.invalid/v1/chat/completions', model: 'synthetic-served-alias',
    protocol: 'openai-chat-completions', maxRequestBytes: 32768, maxTokens: 256,
    requestRecipe: { kind: 'nemotron-3.5-vllm-text-v1', thinking: 'off', temperature: 0.6, topP: 0.95 } };
  const v5Limit = bindCognitiveCycleHttpBudget(f.config, http).context.maxMessageBytes;
  const { perception: omitted, ...v4Config } = f.config; assert(omitted);
  const v4Limit = bindCognitiveCycleHttpBudget(v4Config, http).context.maxMessageBytes;
  assert.equal(v4Limit, cognitiveMessageByteLimit(http));
  assert.equal(v4Limit - v5Limit, Buffer.byteLength(',"response_format":' + JSON.stringify(COGNITIVE_DECISION_V5_RESPONSE_FORMAT), 'utf8'));
  const baseMessages = [{ role: 'user' as const, content: 'x' }];
  const padding = v5Limit - Buffer.byteLength(JSON.stringify(baseMessages), 'utf8'); assert(padding > 0);
  const messages = [{ role: 'user' as const, content: 'x'.repeat(padding + 1) }];
  assert.equal(Buffer.byteLength(JSON.stringify(messages), 'utf8'), v5Limit);
  const body = serializeRawTextRequest({ model: http.model, messages, maxTokens: http.maxTokens!,
    requestRecipe: http.requestRecipe!, responseFormat: COGNITIVE_DECISION_V5_RESPONSE_FORMAT });
  assert.equal(Buffer.byteLength(body, 'utf8'), http.maxRequestBytes);
  const larger = serializeRawTextRequest({ model: http.model, messages: [{ role: 'user', content: messages[0]!.content + 'x' }],
    maxTokens: http.maxTokens!, requestRecipe: http.requestRecipe!, responseFormat: COGNITIVE_DECISION_V5_RESPONSE_FORMAT });
  assert.equal(Buffer.byteLength(larger, 'utf8'), http.maxRequestBytes! + 1);
});

for (const mode of ['SAY', 'WRITE', 'BOTH'] as const) test('native V5 preserves independent ' + mode + ' text and counts the complete perceptual prompt', async t => {
  const e = edge(), f = native(t, e.port), selection = await f.enter();
  const utterance = mode === 'SAY' ? { mode, say: 'spoken only', prosody: { energy: -.2 }, priority: 'normal' as const }
    : mode === 'WRITE' ? { mode, write: 'written only' }
    : { mode, say: 'spoken half', write: 'different written half' };
  const wire = value('SPEAK', { SPEAK: utterance }), requestId = f.idFor(wire); f.script.answer(JSON.stringify(wire));
  const result = await f.host.considerCognitive({ requestId, selection });
  assert.equal(result.kind, 'SELECTED'); assert.equal(result.kind === 'SELECTED' && result.option, 'SPEAK');
  assert.equal(result.kind === 'SELECTED' && result.delivery, null);
  assert.equal(result.observation?.execution.status, 'EDGE_COMMANDS');
  assert.deepEqual(e.commits[1]!.action, { kind: 'output', option: 'SPEAK', utterance });
  const messages = f.script.calls.at(-1)!.messages;
  assert(f.counted.includes(messages)); assert.match(messages, /blue triangle/); assert.match(messages, /blue trial/);
  assert(!messages.includes('"cycleId"')); assert(!messages.includes('LIVE_CHOICE_CONTEXT'));
  assert.equal(f.host.snapshot().lastCycle?.inputTaken, false);
  assert.equal(f.vault.requestReceipt(requestId)?.state, 'unknown');
  assert.equal(f.vault.reserved, 2);
  const captures = e.captures;
  assert.deepEqual(await f.host.considerCognitive({ requestId, selection }), { kind: 'NOT_STARTED', code: 'INTERACTION_TERMINATED' });
  assert.equal(e.captures, captures); assert.equal(e.commits.length, 2);
});

test('native REST keeps the awake cognitive route available from AWAY', async t => {
  const e = edge(), f = native(t, e.port), selection = await f.enter(), wire = value('REST');
  f.script.answer(JSON.stringify(wire));
  const result = await f.host.considerCognitive({ requestId: f.idFor(wire), selection });
  assert.equal(result.kind, 'SELECTED'); assert.equal(result.kind === 'SELECTED' && result.option, 'REST');
  assert.equal(f.host.snapshot().state, 'AWAY');
  assert.deepEqual(e.commits.map(c => c.action), [null, null]);
});

test('READ waits within one explicit opportunity, then charges one continuation using the actual read context', async t => {
  const e = edge(), f = native(t, e.port), selection = await f.enter();
  const read = value('ACT', { ACT: { action: 'READ', item: 'm1' } });
  const answer = value('SPEAK', { SPEAK: { mode: 'WRITE', write: 'seven' } });
  const requestId = f.idFor(read, answer);
  f.script.answer(JSON.stringify(read)); f.script.answer(JSON.stringify(answer));
  const pending = f.host.considerCognitive({ requestId, selection });
  await until(() => e.commits.length === 2);
  assert.equal(f.host.snapshot().logicalPending, true);
  assert.deepEqual(await f.host.considerCognitive({ requestId: 'busy-other', selection }), { kind: 'NOT_STARTED', code: 'BUSY' });
  assert.equal(f.script.calls.length, 2);
  assert(!f.script.calls[1]!.messages.includes('answer is seven'));
  e.read();
  const result = await pending;
  assert.equal(result.readContinuation?.status, 'COMPLETED');
  assert.equal(result.readContinuation?.result?.kind, 'SELECTED');
  assert.match(f.script.calls[2]!.messages, /answer is seven/);
  assert.equal(f.script.calls[2]!.requestId, childId(requestId));
  assert.equal(f.vault.reserved, 3); assert.equal(e.commits.length, 3);
  assert.equal(f.host.snapshot().logicalPending, false);
});

for (const reason of ['source', 'deadline', 'pause'] as const) test('READ does not renew or resume after ' + reason, async t => {
  const e = edge(), f = native(t, e.port), selection = await f.enter(), wire = value('ACT', { ACT: { action: 'READ', item: 'm1' } });
  f.script.answer(JSON.stringify(wire));
  const pending = f.host.considerCognitive({ requestId: f.idFor(wire), selection });
  await until(() => e.commits.length === 2);
  if (reason === 'source') e.invalidate();
  if (reason === 'deadline') f.mono.advanceTo(6000);
  if (reason === 'pause') f.host.pause();
  e.read();
  const result = await pending;
  assert(['NOT_CONTINUED', 'UNKNOWN'].includes(result.readContinuation!.status));
  assert.equal(f.script.calls.length, 2); assert.equal(f.vault.reserved, 2); assert.equal(e.commits.length, 2);
  assert.equal(f.host.snapshot().logicalPending, false);
});

test('READ interruption resumes only the actual partial reading and never a second automatic READ', async t => {
  const e = edge(), f = native(t, e.port), selection = await f.enter();
  const read = value('ACT', { ACT: { action: 'READ', item: 'm1' } }), rest = value('REST');
  f.script.answer(JSON.stringify(read)); f.script.answer(JSON.stringify(rest));
  const pending = f.host.considerCognitive({ requestId: f.idFor(read, rest), selection });
  await until(() => e.commits.length === 2); e.read('INTERRUPTED');
  const result = await pending;
  assert.equal(result.readContinuation?.status, 'INTERRUPTED');
  assert.equal(f.script.calls.length, 3); assert.equal(f.vault.reserved, 3);
  assert.equal(f.host.snapshot().state, 'AWAY');
});

test('READ continuation cannot bypass the original exhausted call budget', async t => {
  const e = edge(), f = native(t, e.port, { maxCalls: 2 }), selection = await f.enter();
  const read = value('ACT', { ACT: { action: 'READ', item: 'm1' } }), speak = value('SPEAK', { SPEAK: { mode: 'SAY', say: 'must not leave' } });
  f.script.answer(JSON.stringify(read)); f.script.answer(JSON.stringify(speak));
  const pending = f.host.considerCognitive({ requestId: f.idFor(read, speak), selection });
  await until(() => e.commits.length === 2); e.read();
  const result = await pending;
  assert.equal(f.vault.reserved, 2); assert.equal(e.commits.length, 2);
  assert.notEqual(result.readContinuation?.result?.kind, 'SELECTED');
});

test('native perception refuses legacy take-input options before capture or inference', async t => {
  const e = edge(), f = native(t, e.port), selection = await f.enter();
  assert.deepEqual(await f.host.considerCognitive({ requestId: 'legacy-defer', selection, deferInput: false }),
    { kind: 'NOT_STARTED', code: 'INVALID_REQUEST' });
  assert.equal(e.captures, 1); assert.equal(f.script.calls.length, 1); assert.equal(f.vault.reserved, 1);
});

for (const option of ['SPEAK', 'ASK'] as const) test('a bound V5 THINK informs the next explicit ' + option + ' once', async t => {
  const e = edge(), f = native(t, e.port, { diagnostics: true, recall: true });
  const selection = f.host.select(emptySlots()), note = 'SYNTHETIC_PRIVATE_PLANNING_CANARY';
  const think = value('THINK', { THINK: { note } });
  f.script.answer(JSON.stringify(think));
  const first = await f.host.considerCognitive({ requestId: f.idFor(think), selection });
  assert.equal(first.kind === 'SELECTED' && first.option, 'THINK');
  assert(first.kind === 'SELECTED' && first.option === 'THINK' && 'note' in first);
  assert.deepEqual(Reflect.ownKeys(first.note!), []);
  await new Promise(resolve => setImmediate(resolve));
  assert.equal(f.script.calls.length, 1); assert.equal(f.vault.reserved, 1);
  assert.deepEqual(e.commits.map(c => c.action), [null]);

  const utterance = { mode: 'SAY' as const, say: 'A new answer to what was heard.',
    ...(option === 'ASK' ? { purpose: 'clarify_input' as const } : {}) };
  const wire = value(option, { [option]: utterance, RECALL: { query: 'must not run' }, ACT: { action: 'READ', item: 'm1' } });
  const mask = { ...all, RECALL: false, ACT: false }, requestId = f.idFor(wire, undefined, 'after-think-', mask);
  f.script.answer(JSON.stringify(wire));
  const result = await f.host.considerCognitive({ requestId, selection });
  assert.equal(result.kind === 'SELECTED' && result.option, option);
  assert.equal(result.observation?.diagnostic?.context?.requiresPrivateOutput, false);
  assert.equal(result.observation?.diagnostic?.decision?.mask.SPEAK, true);
  assert.equal(result.observation?.diagnostic?.decision?.mask.ASK, true);
  assert.equal(result.observation?.diagnostic?.decision?.mask.RECALL, false);
  assert.equal(result.observation?.diagnostic?.decision?.mask.ACT, false);
  assert.deepEqual(e.commits[1]!.action, { kind: 'output', option, utterance });
  assert.match(f.script.calls[1]!.messages, /SYNTHETIC_PRIVATE_PLANNING_CANARY/);
  assert.match(f.script.calls[1]!.messages, /may inform a new response on the currently bound route/);
  assert(!JSON.stringify(e.commits).includes(note));
  assert.equal(f.script.calls.length, 2); assert.equal(f.vault.reserved, 2); assert.equal(f.recallCalls, 0);
  const captures = e.captures;
  const repeated = await f.host.considerCognitive({ requestId, selection });
  assert.equal(repeated.kind, 'NOT_STARTED'); assert.equal('code' in repeated && repeated.code, 'INTERACTION_TERMINATED');
  assert.equal(e.captures, captures); assert.equal(f.script.calls.length, 2); assert.equal(e.commits.length, 2);

  const silent = value('SILENT'); f.script.answer(JSON.stringify(silent));
  const next = await f.host.considerCognitive({ requestId: f.idFor(silent, undefined, 'after-consumption-'), selection });
  assert.equal(next.kind === 'SELECTED' && next.option, 'SILENT');
  assert(!f.script.calls[2]!.messages.includes(note), 'the consumed note is not reinserted on a later opportunity');
  assert.equal(f.script.calls.length, 3); assert.equal(f.vault.reserved, 3);
  assert.throws(() => captureCognitiveCycleConfig({ ...f.config,
    context: { ...f.config.context, thinkUse: 'BOUND_ROUTE_EXPRESSION' } } as unknown as CognitiveCycleConfig),
  /COGNITIVE_CYCLE_UNAVAILABLE/, 'note qualification cannot become a permanent construction-time override');
});

test('a NONE-disclosure THINK note cannot publish or issue READ on its next consuming cycle', async t => {
  const e = edge(), f = native(t, e.port, { disclosure: 'NONE', diagnostics: true }), selection = await f.enter();
  const think = value('THINK', { THINK: { note: 'private synthetic note' } });
  f.script.answer(JSON.stringify(think));
  const firstId = f.idFor(think), first = await f.host.considerCognitive({ requestId: firstId, selection });
  assert.equal(first.kind === 'SELECTED' && first.option, 'THINK');
  const wanted = value('SPEAK', { SPEAK: { mode: 'SAY', say: 'private must not be published' }, ACT: { action: 'READ', item: 'm1' } });
  f.script.answer(JSON.stringify(wanted));
  const result = await f.host.considerCognitive({ requestId: 'consume-private-note', selection });
  assert.equal(result.kind, 'SELECTED');
  assert(e.commits.every(c => c.action === null));
  assert.match(f.script.calls.at(-1)!.messages, /private synthetic note/);
  assert.equal(result.observation?.diagnostic?.context?.requiresPrivateOutput, true);
  assert.equal(result.observation?.diagnostic?.decision?.mask.SPEAK, false);
  assert.equal(result.observation?.diagnostic?.decision?.mask.ASK, false);
});

test('a private reconstruction restriction survives THINK derivatives on later bound V5 opportunities', async t => {
  const firstThink = value('THINK', { THINK: { note: 'SYNTHETIC_RECONSTRUCTION_NOTE' } });
  const e = edge(), f = native(t, e.port, { reconstructionFor: firstThink, diagnostics: true });
  const selection = f.host.select(emptySlots());
  f.script.answer(JSON.stringify(firstThink));
  const first = await f.host.considerCognitive({ requestId: f.idFor(firstThink), selection });
  assert.equal(first.kind === 'SELECTED' && first.option, 'THINK');
  assert.equal(first.observation?.diagnostic?.context?.requiresPrivateOutput, true);
  // V5 does not render this packet; the configured native private-use restriction still applies.
  assert(!f.script.calls[0]!.messages.includes('if14-conditional-reconstruction'));
  const secondThink = value('THINK', { THINK: { note: 'SYNTHETIC_RECONSTRUCTION_DERIVATIVE' } });
  f.script.answer(JSON.stringify(secondThink));
  const second = await f.host.considerCognitive({ requestId: f.idFor(secondThink, undefined, 'private-derivative-'), selection });
  assert.equal(second.kind === 'SELECTED' && second.option, 'THINK');
  assert.equal(second.observation?.diagnostic?.context?.requiresPrivateOutput, true);
  assert(!f.script.calls[1]!.messages.includes('if14-conditional-reconstruction'));
  const speak = value('SPEAK', { SPEAK: { mode: 'SAY', say: 'must not leave' } });
  f.script.answer(JSON.stringify(speak));
  const third = await f.host.considerCognitive({ requestId: f.idFor(speak, undefined, 'private-output-'), selection });
  assert.equal(third.kind, 'SELECTED');
  assert.equal(third.observation?.diagnostic?.context?.requiresPrivateOutput, true);
  assert.equal(third.observation?.diagnostic?.decision?.mask.SPEAK, false);
  assert.equal(third.observation?.diagnostic?.decision?.mask.ASK, false);
  assert.match(f.script.calls[2]!.messages, /SYNTHETIC_RECONSTRUCTION_DERIVATIVE/);
  assert(e.commits.every(c => c.action === null));
  assert.equal(f.script.calls.length, 3); assert.equal(f.vault.reserved, 3);
});

for (const invalidation of ['expiry', 'source'] as const) test('a qualified THINK cannot speak after original ' + invalidation, async t => {
  const e = edge(), f = native(t, e.port), selection = f.host.select(emptySlots());
  const think = value('THINK', { THINK: { note: 'Synthetic source-bound plan' } });
  f.script.answer(JSON.stringify(think));
  const first = await f.host.considerCognitive({ requestId: f.idFor(think), selection });
  assert.equal(first.kind === 'SELECTED' && first.option, 'THINK');
  if (invalidation === 'expiry') f.mono.advanceTo(61_000); else e.invalidate();
  const speak = value('SPEAK', { SPEAK: { mode: 'SAY', say: 'stale output must not leave' } });
  f.script.answer(JSON.stringify(speak));
  const result = await f.host.considerCognitive({ requestId: f.idFor(speak, undefined, 'stale-note-'), selection });
  assert.notEqual(result.kind, 'SELECTED');
  assert.equal(f.script.calls.length, 1); assert.equal(f.vault.reserved, 1);
  assert(e.commits.every(c => c.action === null));
});


test('THINK expression revalidates its Store source after the final callbackful Body sample', async t => {
  let samples = 0, target: number | null = null, revoked = 0;
  let revoke: () => void = () => assert.fail('fixture source not ready');
  const time = createManualLiveChoiceClock(100, () => {
    samples++;
    if (samples === target) { target = null; revoked++; revoke(); }
  });
  const channel = { id: 'synthetic-think-load', unit: 'ratio', calibrationVersion: 'synthetic-v1',
    low: 0, high: 1, fastTauMs: 10, slowTauMs: 20, maxAgeMs: 1000 };
  const owner = new BodyStateOwner({ deviceId: 'synthetic-think-body', clockDomain: 'synthetic-think-clock',
    clock: time.read, channels: [channel] });
  t.after(() => { target = null; owner.close(); });
  const source = { sourceId: 'synthetic-think-source', bootId: 'synthetic-think-boot' };
  owner.bindSource(source).ingest({ ...source, sequence: 1, observedAtMs: 100,
    readings: [{ channelId: channel.id, kind: 'value', value: .4 }] });
  const snapshot = owner.snapshot();
  const bodyChoice: BodyChoiceContextConfig = { purpose: 'BODY_OBSERVATION_FOR_EXPLICIT_CHOICE', owner, channel, clock: time.sample,
    expected: { ownerEpoch: snapshot.ownerEpoch, deviceId: snapshot.deviceId, clockDomain: snapshot.clockDomain,
      ...source, sourceEpoch: snapshot.source!.epoch } };
  const e = edge(), emitted: PerceptualAction[] = [];
  const perception: PerceptualCyclePort = Object.freeze({ ...e.port,
    commit(input): PerceptualDispatch {
      if (input.action?.kind !== 'output') return e.port.commit(input);
      // Measure the ordinary guard without side effects, then revoke on its last Body sample.
      // This uses the supported clock callback and original native guard, not a patched Store method.
      const before = samples;
      assert.equal(input.validateBeforeSend(), true);
      const guardSamples = samples - before; assert(guardSamples > 0);
      target = samples + guardSamples;
      const allowed = input.validateBeforeSend();
      if (allowed) emitted.push(input.action);
      return Object.freeze({ kind: 'PERCEPTUAL_DISPATCH', commands: Object.freeze([
        Object.freeze({ actionId: 'synthetic-guarded-say', kind: 'SAY', state: allowed ? 'HANDED_OVER' : 'NOT_SENT' }),
      ]), readActionId: null });
    } });
  const f = native(t, perception, { bodyChoice }); revoke = f.revokeSource;
  const selection = f.host.select(emptySlots()), think = value('THINK', { THINK: { note: 'Synthetic body-bound plan' } });
  f.script.answer(JSON.stringify(think));
  const first = await f.host.considerCognitive({ requestId: f.idFor(think), selection });
  assert.equal(first.kind === 'SELECTED' && first.option, 'THINK');
  const speak = value('SPEAK', { SPEAK: { mode: 'SAY', say: 'A source-bound synthetic answer.' } });
  f.script.answer(JSON.stringify(speak));
  const result = await f.host.considerCognitive({ requestId: f.idFor(speak, undefined, 'body-note-output-'), selection });
  assert.equal(revoked, 1, 'the original Body callback actually revoked the selected source');
  assert.equal(emitted.length, 0, 'no edge action may leave after that revocation');
  assert.notEqual(result.kind, 'SELECTED');
  assert.equal(f.script.calls.length, 2); assert.equal(f.vault.reserved, 2);
});

test('a full THINK source chain refuses once then permits a fresh explicit opportunity', async t => {
  const e = edge(), f = native(t, e.port), selection = f.host.select(emptySlots());
  const note = 'SYNTHETIC_CHAIN_NOTE', think = value('THINK', { THINK: { note } });
  let firstId = '';
  for (let n = 0; n < 8; n++) {
    const requestId = f.idFor(think, undefined, 'think-chain-' + n + '-');
    if (n === 0) firstId = requestId;
    f.script.answer(JSON.stringify(think));
    const result = await f.host.considerCognitive({ requestId, selection });
    assert.equal(result.kind === 'SELECTED' && result.option, 'THINK');
  }
  assert.equal(f.script.calls.length, 8); assert.equal(f.vault.reserved, 8);
  assert(e.commits.every(c => c.action === null));
  const speak = value('SPEAK', { SPEAK: { mode: 'SAY', say: 'A fresh synthetic reply.' } });
  f.script.answer(JSON.stringify(speak));
  assert.deepEqual(await f.host.considerCognitive({ requestId: 'chain-overflow', selection }),
    { kind: 'NOT_STARTED', code: 'AUTHORITY_DENIED' });
  assert.equal(f.script.calls.length, 8); assert.equal(f.vault.reserved, 8);
  assert.deepEqual(await f.host.considerCognitive({ requestId: firstId, selection }),
    { kind: 'NOT_STARTED', code: 'INTERACTION_TERMINATED' });
  const fresh = await f.host.considerCognitive({ requestId: f.idFor(speak, undefined, 'after-chain-'), selection });
  assert.equal(fresh.kind === 'SELECTED' && fresh.option, 'SPEAK');
  assert.equal(f.script.calls.length, 9); assert.equal(f.vault.reserved, 9);
  assert(!f.script.calls[8]!.messages.includes(note));
  assert.deepEqual(e.commits[8]!.action, { kind: 'output', option: 'SPEAK', utterance: speak.payloads.SPEAK });
});

test('THINK derivatives preserve the first deadline and a refusal clears the expired note', async t => {
  const e = edge(), f = native(t, e.port), selection = f.host.select(emptySlots());
  const note = 'SYNTHETIC_EXPIRING_NOTE', think = value('THINK', { THINK: { note } });
  f.script.answer(JSON.stringify(think));
  const first = await f.host.considerCognitive({ requestId: f.idFor(think, undefined, 'expiry-first-'), selection });
  assert.equal(first.kind === 'SELECTED' && first.option, 'THINK');
  f.mono.advanceTo(60_000); f.script.answer(JSON.stringify(think));
  const second = await f.host.considerCognitive({ requestId: f.idFor(think, undefined, 'expiry-second-'), selection });
  assert.equal(second.kind === 'SELECTED' && second.option, 'THINK');
  f.mono.advanceTo(61_000);
  const silent = value('SILENT'); f.script.answer(JSON.stringify(silent));
  assert.deepEqual(await f.host.considerCognitive({ requestId: 'expired-chain', selection }),
    { kind: 'NOT_STARTED', code: 'AUTHORITY_DENIED' });
  assert.equal(f.script.calls.length, 2); assert.equal(f.vault.reserved, 2);
  const fresh = await f.host.considerCognitive({ requestId: f.idFor(silent, undefined, 'after-expiry-'), selection });
  assert.equal(fresh.kind === 'SELECTED' && fresh.option, 'SILENT');
  assert.equal(f.script.calls.length, 3); assert.equal(f.vault.reserved, 3);
  assert(!f.script.calls[2]!.messages.includes(note));
  assert(e.commits.every(c => c.action === null));
});

test('awake auditory opportunity can choose speech before any legacy ENTER', async t => {
  const e = edge(), f = native(t, e.port), selection = f.host.select(emptySlots());
  const wire = value('SPEAK', { SPEAK: { mode: 'SAY', say: 'heard you' } });
  f.script.answer(JSON.stringify(wire));
  const result = await f.host.considerCognitive({ requestId: f.idFor(wire), selection });
  assert.equal(result.kind, 'SELECTED'); assert.equal(result.kind === 'SELECTED' && result.option, 'SPEAK');
  assert.equal(f.host.snapshot().state, 'PARTICIPATING');
  assert.equal(f.script.calls.length, 1); assert.equal(f.vault.reserved, 1);
  assert.equal(e.commits[0]!.action?.kind, 'output');
});


test('pending READ blocks the existing image entry before capture or budget use', async t => {
  const e = edge(), f = native(t, e.port, { image: true }), selection = await f.enter();
  const read = value('ACT', { ACT: { action: 'READ', item: 'm1' } }); f.script.answer(JSON.stringify(read));
  const pending = f.host.considerCognitive({ requestId: f.idFor(read), selection });
  await until(() => e.commits.length === 2);
  try {
    assert.deepEqual(await f.host.imageOnce(f.imageRequest(selection)), { status: 'NOT_STARTED', code: 'BUSY' });
    assert.equal(f.imageCalls, 0); assert.equal(f.vault.reserved, 2);
  } finally { e.read('UNKNOWN'); await pending; }
});

test('READ child raw is aborted at the original physical deadline while its unsettled permit remains held', async t => {
  const e = edge(), f = native(t, e.port, { timeoutMs: 3000 }), selection = await f.enter();
  const read = value('ACT', { ACT: { action: 'READ', item: 'm1' } });
  const speak = value('SPEAK', { SPEAK: { mode: 'SAY', say: 'late text must not leave' } });
  f.script.answer(JSON.stringify(read)); const hold = f.script.hold(JSON.stringify(speak));
  const start = performance.now(), pending = f.host.considerCognitive({ requestId: f.idFor(read, speak), selection });
  await until(() => e.commits.length === 2);
  await new Promise(resolve => setTimeout(resolve, 1500)); e.read();
  await until(() => f.script.calls.length === 3); assert.equal(f.script.gates.at(-1), true);
  try {
    const result = await pending, elapsed = performance.now() - start;
    assert(elapsed < 3800, 'child must share parent physical deadline; observed ' + elapsed + 'ms');
    assert.equal(result.readContinuation?.result?.kind, 'UNKNOWN');
    const childElapsed = result.readContinuation?.result?.observation?.elapsedMonotonicMs;
    assert(childElapsed !== undefined && childElapsed < 2200,
      'child observation must exclude the parent READ wait; observed ' + childElapsed + 'ms');
    assert.equal(f.host.snapshot().actualPending, true, 'timeout does not settle the original raw promise');
    assert.equal(e.commits.length, 2); assert.equal(f.vault.reserved, 3);
  } finally { if (f.script.calls.length === 3 && f.script.gates.at(-1)) hold.release(); await until(() => !f.host.snapshot().actualPending); }
});


// Full Core composition: real closed ingress, SQLite journal, renderer and effectors;
// only RawText and the physical body are synthetic. These tests do not use the typed port above.
function journalEdge(t: TestContext, version2 = false) {
  const directory = mkdtempSync(join(tmpdir(), 'native-perceptual-journal-'));
  t.diagnostic('RETAINED_SYNTHETIC_JOURNAL: ' + directory);
  const time = createManualLiveChoiceClock(1000), sent: EffectorCommand[] = [];
  const body = 'native-synthetic-body', session = 'native-synthetic-session', clock = 'native-synthetic-clock';
  const options = { instanceDirectory: directory, journalId: 'native-synthetic-journal',
    body: { body_id: body, label: 'synthetic body' }, clock: time.read, monotonic: time.read,
    send: (command: EffectorCommand) => { sent.push(command); return 'handed_over' as const; },
    ...(version2 ? { observationVersion: 'V2' as const } : {}) };
  const owner = createPerceptualCycle(options); t.after(() => owner.close());
  let sequence = 0;
  const ref = () => ({ iface: EDGE_IFACE, body_id: body, session, seq: ++sequence });
  assert.equal(owner.receive({ ...ref(), kind: 'link_echo', nonce: owner.probe().nonce, clocks: { [clock]: 100 } }).outcome, 'ADMITTED');
  const arrive = () => owner.receive({ ...ref(), kind: 'text_arrival', device: 'chat', item: 'opaque-message-id',
    sender_label: 'Reader', t_arrival: 100, clock, size: 'short' });
  const heardRecord = (content = 'blue triangle', segment = 1): HeardRecord => ({ ...ref(), kind: 'observed', sense: 'mic',
    artifact: { asr: 'synthetic-asr' }, label_ns: 'synthetic-labels', calib: { asr: 'synthetic-calibration' },
    t_start: 99, t_end: 100, clock, clock_unc: 0, valid_until: null, stage: 'final', segment,
    content, confidence: .7, alternatives: [{ content: 'blue trial', confidence: .2 }],
    lang: 'en', affect_other: null, events: [], track_id: 'opaque-speaker-track',
    speaker_hyp: { label: 'not-an-identity', confidence: .6 }, addressed: { value: 'to_her', confidence: .9 },
    retain: 'text', self_output: false, raw_ref: null,
    turn: { endProbability: .8, backchannel: false, event: 'ended' } });
  const hear = () => owner.receive(heardRecord());
  const completeRead = (command: ReadCommand) => {
    time.advanceTo(1001);
    return owner.receive({ ...ref(), kind: 'read_result', action: command.action, nonce: command.nonce,
      device: command.device, item: command.item, sender_label: 'Reader', text: 'violet-read-seven',
      from: command.from, upto: command.from + 17, total: command.from + 17, complete: true, read_s: 1,
      interrupted_by: null, t_start: 100, t_end: 101, clock });
  };
  const played = (command: SayCommand) => owner.receive({ ...ref(), kind: 'playback',
    action: command.action, nonce: command.nonce, played_units: 2, total_units: [...command.text].length,
    complete: false, interrupted_by: 'speech_to_her', t_start: 100, t_end: 101, clock });
  const written = (command: WriteCommand, state: 'handed_over' | 'sent', delivery: 'UNKNOWN' | 'CLIENT_REPORTED_RECEIVED') =>
    owner.receive({ ...ref(), kind: 'write_receipt', action: command.action, nonce: command.nonce,
      state, delivery, why: null, typing_s: 1, t: 101, clock });
  return { owner, options, sent, time, arrive, hear, heardRecord, completeRead, played, written };
}

test('new sensory input during physical settlement leaves the native driver available for the next input', async t => {
  t.mock.timers.enable({ apis: ['setTimeout'] });
  const timeout = 5000, e = journalEdge(t, true), f = native(t, e.owner.port, { timeoutMs: timeout });
  const results: Array<{ id: string; result: CognitiveCycleResult }> = [], errors: string[] = [];
  const observations: PerceptualDriverObservation[] = [];
  const driver = createPerceptualDriver({ perception: e.owner, host: f.host, observationVersion: 'V2',
    select: () => f.host.select(emptySlots()), close: () => f.host.close(), observe: event => observations.push(event) },
    { onResult: (id, result) => results.push({ id, result }), onError: error => errors.push(error.code) });
  t.after(() => driver.close());
  const quiet = JSON.stringify(value('SILENT')), held = f.script.hold(quiet);
  assert.equal(driver.receive(e.heardRecord('first cue', 1)).salient, 'heard');
  await until(() => f.script.gates[0] === true);
  try {
    assert.equal(driver.receive(e.heardRecord('cue during first call', 2)).salient, 'heard');
    f.mono.advanceTo(f.mono.read() + timeout); t.mock.timers.tick(timeout);
    await driver.idle();
    const [first, second] = results;
    assert(first && second); assert.equal(results.length, 2);
    assert.equal(first.result.kind === 'UNKNOWN' && first.result.code, 'TIMEOUT');
    assert.equal(f.vault.requestReceipt(first.id)?.state, 'unknown');
    assert.deepEqual(second.result, { kind: 'NOT_STARTED', code: 'BUSY' });
    assert.equal(f.vault.requestReceipt(second.id), null);
    assert.deepEqual(observations.filter(event => event.requestId === second.id).map(event => event.phase),
      ['BEFORE_SELECT', 'SELECTION_BUSY']);
    assert.equal(f.host.snapshot().actualPending, true);
    assert.equal(f.vault.reserved, 1); assert.equal(f.script.calls.length, 1);
    assert.deepEqual(errors, []);
  } finally { held.release(); }
  await until(() => !f.host.snapshot().actualPending);
  await driver.idle(); assert.equal(f.script.calls.length, 1); assert.equal(e.sent.length, 0);
  f.script.answer(quiet);
  assert.equal(driver.receive(e.heardRecord('fresh cue after settlement', 3)).salient, 'heard');
  await driver.idle();
  assert.equal(results[2]?.result.kind, 'SELECTED'); assert.equal(f.script.calls.length, 2);
  assert.equal(f.script.calls[1]?.requestId, results[2]?.id);
  assert.equal(new Set(results.map(record => record.id)).size, 3); assert.equal(f.vault.reserved, 2);
  assert.equal(f.vault.requestReceipt(results[0]!.id)?.state, 'unknown');
  assert(f.script.calls[1]!.messages.includes('cue during first call'));
  f.host.pause();
  driver.receive(e.heardRecord('fresh cue while paused', 4)); await driver.idle();
  assert.deepEqual(errors, ['SELECTION_FAILED']);
  assert.equal(driver.receive(e.heardRecord('after terminal fault', 5)).code, 'DRIVER_CLOSED');
  assert.equal(f.script.calls.length, 2);
});

test('real perceptual journal drives native READ then independent SAY/WRITE and consumes actual receipts in the next moment', async t => {
  const e = journalEdge(t);
  assert.equal(e.hear().salient, 'heard'); assert.equal(e.arrive().salient, 'arrival');
  const f = native(t, e.owner.port), selection = f.host.select(emptySlots());
  assert.equal(f.host.snapshot().state, 'AWAY');
  const read = value('ACT', { ACT: { action: 'READ', item: '1' } });
  const speak = value('SPEAK', { SPEAK: { mode: 'BOTH', say: 'Hi there', write: 'The answer is seven.',
    prosody: { rate: -.2, energy: .3 }, priority: 'normal' } });
  const requestId = f.idFor(read, speak);
  f.script.answer(JSON.stringify(read)); f.script.answer(JSON.stringify(speak));
  const pending = f.host.considerCognitive({ requestId, selection });
  await until(() => e.sent.length === 1);
  assert.equal(f.script.calls.length, 1); assert.equal(f.host.snapshot().logicalPending, true);
  assert.equal(e.sent[0]!.kind, 'read');
  for (const word of ['blue triangle', 'blue trial', 'endProbability']) assert(f.script.calls[0]!.messages.includes(word));
  for (const hidden of ['violet-read-seven', 'opaque-message-id', 'opaque-speaker-track', 'synthetic-asr', 'not-an-identity'])
    assert.equal(f.script.calls[0]!.messages.includes(hidden), false, hidden);
  assert.equal(e.completeRead(e.sent[0] as ReadCommand).outcome, 'ADMITTED');
  const first = await pending;
  assert.equal(first.readContinuation?.status, 'COMPLETED');
  assert.equal(first.readContinuation?.result?.kind, 'SELECTED');
  assert.equal(first.readContinuation?.result?.observation?.execution.status, 'EDGE_COMMANDS');
  assert.equal(f.script.calls.length, 2); assert.equal(f.vault.reserved, 2);
  assert.equal(f.script.calls[1]!.requestId, childId(requestId));
  assert(f.script.calls[1]!.messages.includes('violet-read-seven'));
  assert.equal(f.vault.requestReceipt(requestId)?.state, 'unknown');
  assert.equal(f.vault.requestReceipt(childId(requestId))?.state, 'unknown');
  assert.equal(f.host.snapshot().state, 'PARTICIPATING');
  assert.deepEqual(f.host.snapshot().lastCycle?.result, { kind: 'SELECTED', cycleId: childId(requestId),
    option: 'SPEAK', delivery: null, protocol: 'COGNITIVE_DECISION_V5' });
  assert.deepEqual(e.sent.map(c => c.kind), ['read', 'say', 'write']);
  const say = e.sent[1] as SayCommand, write = e.sent[2] as WriteCommand;
  assert.equal(say.text, 'Hi there'); assert.equal(write.text, 'The answer is seven.');
  assert.deepEqual(say.prosody, { rate: -.2, energy: .3 }); assert.equal(Object.hasOwn(write, 'prosody'), false);
  const before = JSON.parse(e.owner.port.capture().text);
  assert.equal(before.now.your_output, undefined);
  assert.equal(e.played(say).outcome, 'ADMITTED');
  assert.equal(e.written(write, 'handed_over', 'UNKNOWN').outcome, 'ADMITTED');
  assert.equal(e.written(write, 'sent', 'UNKNOWN').outcome, 'ADMITTED');
  assert.equal(e.written(write, 'sent', 'CLIENT_REPORTED_RECEIVED').outcome, 'ADMITTED');
  const actual = JSON.parse(e.owner.port.capture().text).now.your_output;
  assert.equal(actual[0].you_said, 'Hi'); assert.equal(actual[0].unsaid, ' there');
  assert.equal(actual[1].you_wrote, 'The answer is seven.'); assert.equal(actual[1].delivery, 'received');
  const rest = value('REST'); f.script.answer(JSON.stringify(rest));
  assert.equal((await f.host.considerCognitive({ requestId: f.idFor(rest, undefined, 'after-receipts-'), selection })).kind, 'SELECTED');
  assert(f.script.calls[2]!.messages.includes('you_said')); assert(f.script.calls[2]!.messages.includes(' there'));
  assert.equal(f.host.snapshot().state, 'PARTICIPATING'); assert.equal(e.sent.length, 3);
  assert.equal(JSON.parse(e.owner.port.capture().text).now.your_output, undefined);
});

test('native pause ends a real journal READ continuation; its late receipt persists without another call or restart replay', async t => {
  const e = journalEdge(t); e.arrive();
  const f = native(t, e.owner.port), selection = f.host.select(emptySlots());
  const read = value('ACT', { ACT: { action: 'READ', item: '1' } }), requestId = f.idFor(read);
  f.script.answer(JSON.stringify(read));
  const pending = f.host.considerCognitive({ requestId, selection });
  await until(() => e.sent.length === 1);
  f.host.pause();
  const result = await pending;
  assert(['UNKNOWN', 'NOT_CONTINUED'].includes(result.readContinuation?.status ?? ''));
  assert.equal(f.script.calls.length, 1); assert.equal(f.vault.reserved, 1);
  assert.equal(e.completeRead(e.sent[0] as ReadCommand).outcome, 'ADMITTED');
  assert.equal(JSON.parse(e.owner.port.capture().text).now.read[0].read, 'violet-read-seven');
  assert.equal(f.script.calls.length, 1); assert.equal(e.sent.length, 1);
  e.owner.close();
  const reopened = createPerceptualCycle(e.options); t.after(() => reopened.close());
  const recovered = reopened.port.capture();
  assert.equal(recovered.outputAvailable, false); assert.deepEqual(recovered.readableItems, []);
  assert.equal(JSON.parse(recovered.text).now.read[0].read, 'violet-read-seven'); assert.equal(e.sent.length, 1);
});


const thinkChildId = (id: string) => 'think-' + createHash('sha256').update(id).digest('hex').slice(0, 48);

function v2Timing(result: CognitiveCycleResult) {
  const diagnostic = result.observation?.diagnostic; assert.equal(diagnostic?.semantics, 'COGNITIVE_CYCLE_DIAGNOSTIC_V2');
  const timing = diagnostic?.timing; assert(timing);
  let end = timing.startedAtMs;
  for (const stage of ['prepare', 'raw', 'decode', 'commit'] as const) {
    const span = timing[stage]; if (span === null) continue;
    assert(span.startMs >= end); assert(span.endMs >= span.startMs); end = span.endMs;
  }
  assert(timing.returnedAtMs >= end);
  if (timing.count !== null) for (const span of timing.count) {
    assert(timing.prepare); assert(span.startMs >= timing.prepare.startMs); assert(span.endMs <= timing.prepare.endMs);
  }
  return timing;
}

test('V2 READ exposes both native call diagnostics with one budget charge each and a separate wait', async t => {
  const e = edge(), f = native(t, e.port, { diagnostics: 'V2' });
  const selection = f.host.select(emptySlots()), read = value('ACT', { ACT: { action: 'READ', item: 'm1' } }), answer = value('SILENT');
  const requestId = f.idFor(read, answer); f.script.answer(JSON.stringify(read)); f.script.answer(JSON.stringify(answer));
  const pending = f.host.considerCognitive({ requestId, selection }); await until(() => e.commits.length === 1); e.read();
  const result = await pending, child = result.readContinuation?.result; assert(child);
  assert.equal(result.readContinuation?.status, 'COMPLETED');
  assert.equal(f.vault.reserved, 2); assert.equal(f.script.calls.length, 2);
  assert.deepEqual([result.observation?.callsBefore, result.observation?.callsAfter, child.observation?.callsBefore, child.observation?.callsAfter], [0, 1, 1, 2]);
  assert.deepEqual(result.observation?.diagnostic?.opportunity, { root: requestId, call: 'ROOT', request: requestId, cycle: null, covers: null });
  assert.deepEqual(child.observation?.diagnostic?.opportunity, { root: requestId, call: 'READ', request: childId(requestId), cycle: null, covers: null });
  const first = v2Timing(result), second = v2Timing(child), wait = result.continuationTiming?.readWait; assert(wait);
  assert(first.returnedAtMs <= wait.startMs); assert(wait.endMs <= second.startedAtMs);
  assert(first.count && first.count.length > 0); assert(second.count && second.count.length > 0);
  assert.equal(child.observation?.diagnostic?.decisionDecode?.reason, 'VALID');
  assert.equal(child.observation?.diagnostic?.rawBinding, 'UNBOUND', 'scripted Raw cannot invent registered HTTP observation');
});

test('V2 THINK child keeps the root and reports decode failure without inventing commit or a third call', async t => {
  const e = edge(), f = native(t, e.port, { thinkContinuation: 'once', diagnostics: 'V2' });
  const selection = f.host.select(emptySlots()), think = value('THINK', { THINK: { note: 'SYNTHETIC_PRIVATE_NOTE' } });
  const requestId = f.idFor(think); f.script.answer(JSON.stringify(think)); f.script.answer('invalid-json');
  const result = await f.host.considerCognitive({ requestId, selection }), child = result.thinkContinuation?.result; assert(child);
  assert.equal(child.kind, 'UNKNOWN'); assert.equal(f.script.calls.length, 2); assert.equal(e.captures, 1);
  assert.deepEqual(child.observation?.diagnostic?.opportunity, { root: requestId, call: 'THINK', request: thinkChildId(requestId), cycle: null, covers: null });
  v2Timing(result); const timing = v2Timing(child); assert(timing.decode); assert.equal(timing.commit, null);
  assert.equal(result.continuationTiming?.readWait, null); assert.equal(child.readContinuation, undefined); assert.equal(child.thinkContinuation, undefined);
});

test('V2 READ UNKNOWN keeps its measured wait and does not synthesize a child', async t => {
  const e = edge(), f = native(t, e.port, { diagnostics: 'V2' });
  const selection = f.host.select(emptySlots()), read = value('ACT', { ACT: { action: 'READ', item: 'm1' } });
  const requestId = f.idFor(read); f.script.answer(JSON.stringify(read));
  const pending = f.host.considerCognitive({ requestId, selection }); await until(() => e.commits.length === 1); e.read('UNKNOWN');
  const result = await pending; assert.equal(result.readContinuation?.status, 'UNKNOWN'); assert.equal(result.readContinuation?.result, undefined);
  assert(result.continuationTiming?.readWait); assert.equal(f.script.calls.length, 1); v2Timing(result);
});

test('V2 native journal cuts survive copied runtime ports and same-snapshot THINK consumption', async t => {
  const e = journalEdge(t, true); e.hear();
  const f = native(t, e.owner.port, { diagnostics: 'V2', thinkContinuation: 'once' }), selection = f.host.select(emptySlots());
  const think = value('THINK', { THINK: { note: 'SYNTHETIC_NOTE' } }), silent = value('SILENT'), requestId = f.idFor(think, silent);
  f.script.answer(JSON.stringify(think)); f.script.answer(JSON.stringify(silent));
  const result = await f.host.considerCognitive({ requestId, selection }), child = result.thinkContinuation?.result; assert(child);
  const parentCut = result.observation?.diagnostic?.opportunity, childCut = child.observation?.diagnostic?.opportunity;
  assert.equal(parentCut?.cycle, 1); assert.deepEqual(parentCut?.covers?.history, [0, 1]);
  assert.equal(childCut?.cycle, 2); assert.deepEqual(childCut?.covers?.history, [1, 1]);
  assert.equal(childCut?.root, requestId); assert.equal(childCut?.request, thinkChildId(requestId));
  assert.equal(childCut?.covers?.events[0], parentCut?.covers?.events[1]);
  assert.equal(childCut?.covers?.events[1], parentCut?.covers?.events[1]);
  assert.equal(f.vault.reserved, 2); assert.equal(e.sent.length, 0);
  const repeated = await f.host.considerCognitive({ requestId, selection });
  assert.equal(repeated.kind, 'NOT_STARTED'); assert.equal(repeated.observation?.diagnostic?.opportunity?.covers ?? null, null);
  assert.equal(f.vault.reserved, 2);
});

test('V2 diagnostic byte cap does not expand when native timing cannot fit', async t => {
  const e = edge(), f = native(t, e.port, { diagnostics: 'V2', diagnosticBytes: 1024 });
  const selection = f.host.select(emptySlots()), silent = value('SILENT'); f.script.answer(JSON.stringify(silent));
  const result = await f.host.considerCognitive({ requestId: f.idFor(silent), selection }), diagnostic = result.observation?.diagnostic;
  assert(diagnostic); assert.equal(diagnostic.status, 'BUDGET_EXCEEDED');
  assert(Buffer.byteLength(JSON.stringify(diagnostic)) <= 1024);
  assert.equal(result.kind === 'SELECTED' && result.option, 'SILENT'); assert.equal(f.vault.reserved, 1);
});

test('opt-in THINK continues once into a same-opportunity answer with the original note and receipt budget', async t => {
  const e = edge(), f = native(t, e.port, { thinkContinuation: 'once', diagnostics: true });
  const selection = f.host.select(emptySlots());
  const think = value('THINK', { THINK: { note: 'SYNTHETIC_SAME_OPPORTUNITY_NOTE' } });
  const answer = value('ASK', { ASK: { mode: 'SAY', say: 'Is the synthetic triangle blue?', purpose: 'clarify_input' } });
  const requestId = f.idFor(think, answer);
  f.script.answer(JSON.stringify(think)); f.script.answer(JSON.stringify(answer));
  const result = await f.host.considerCognitive({ requestId, selection });
  assert.equal(result.kind === 'SELECTED' && result.option, 'THINK');
  assert.equal(result.thinkContinuation?.status, 'RETURNED');
  const child = result.thinkContinuation?.result;
  assert.equal(child?.kind === 'SELECTED' && child.option, 'ASK');
  assert.equal(result.readContinuation, undefined);
  assert.equal(f.script.calls.length, 2); assert.equal(f.vault.reserved, 2); assert.equal(e.captures, 1);
  assert.equal(f.script.calls[1]!.requestId, thinkChildId(requestId));
  assert(f.script.calls[1]!.messages.includes('SYNTHETIC_SAME_OPPORTUNITY_NOTE'));
  assert.equal(child?.observation?.callsBefore, 1); assert.equal(child?.observation?.callsAfter, 2);
  assert.equal(f.vault.requestReceipt(requestId)?.state, 'completed_no_output');
  assert.equal(f.vault.requestReceipt(thinkChildId(requestId))?.state, 'unknown');
  assert.deepEqual(e.commits[1]!.action, { kind: 'output', option: 'ASK', utterance: answer.payloads.ASK });
  for (const id of [requestId, thinkChildId(requestId)]) {
    const duplicate = await f.host.considerCognitive({ requestId: id, selection });
    assert.equal(duplicate.kind, 'NOT_STARTED');
    assert.equal('code' in duplicate && duplicate.code, 'INTERACTION_TERMINATED');
    assert.equal(duplicate.observation?.callsBefore, 2); assert.equal(duplicate.observation?.callsAfter, 2);
    assert.equal(duplicate.observation?.diagnostic?.rawBinding, 'NOT_ENTERED');
  }
  assert.equal(f.script.calls.length, 2); assert.equal(f.vault.reserved, 2);
});

test('opt-in THINK child shares the existing call budget and does not retry a denied child', async t => {
  const e = edge(), f = native(t, e.port, { maxCalls: 1, thinkContinuation: 'once' });
  const selection = f.host.select(emptySlots()), think = value('THINK', { THINK: { note: 'bounded synthetic note' } });
  const requestId = f.idFor(think); f.script.answer(JSON.stringify(think)); f.script.answer(JSON.stringify(value('SILENT')));
  const result = await f.host.considerCognitive({ requestId, selection });
  assert(result.thinkContinuation?.result);
  assert.notEqual(result.thinkContinuation.result.kind, 'SELECTED');
  assert.equal(f.script.calls.length, 2, 'second adapter invocation must fail its original physical send gate');
  assert.deepEqual(f.script.gates, [true, false]); assert.equal(f.vault.reserved, 1); assert.equal(e.captures, 1);
  assert(e.commits.every(c => c.action === null));
});

test('opt-in THINK keeps A snapshot while a real driver and journal queue incoming B for exactly one later opportunity', async t => {
  const e = journalEdge(t), f = native(t, e.owner.port, { thinkContinuation: 'once' });
  const think = value('THINK', { THINK: { note: 'reason only about synthetic A' } });
  const answer = value('SPEAK', { SPEAK: { mode: 'SAY', say: 'Synthetic A is blue.' } }), silent = value('SILENT');
  const ids = [f.idFor(think, answer, 'driver-A-'), f.idFor(silent, undefined, 'driver-B-')];
  let selections = 0, hostCalls = 0;
  const results: Awaited<ReturnType<typeof f.host.considerCognitive>>[] = [], errors: unknown[] = [];
  // Stable fixture IDs isolate scheduling from UUID-dependent policy draws; original Host,
  // selection, journal, source checks, raw dispatch and receipts are exercised without replacement.
  const driver = createPerceptualDriver({ perception: e.owner,
    host: { considerCognitive: request => f.host.considerCognitive({ ...request, requestId: ids[hostCalls++]! }) },
    select: () => { selections++; return f.host.select(emptySlots()); }, close: () => f.host.close() },
    { onResult: (_id, result) => results.push(result), onError: error => errors.push(error) });
  t.after(() => driver.close());
  const hold = f.script.hold(JSON.stringify(think)); f.script.answer(JSON.stringify(answer)); f.script.answer(JSON.stringify(silent));
  assert.equal(driver.receive(e.heardRecord('SYNTHETIC_INPUT_A', 1)).salient, 'heard');
  await until(() => f.script.calls.length === 1);
  assert.equal(driver.receive(e.heardRecord('SYNTHETIC_INPUT_B', 2)).salient, 'heard');
  hold.release(); await driver.idle();
  assert.deepEqual(errors, []); assert.equal(results.length, 2); assert.equal(selections, 2); assert.equal(hostCalls, 2);
  assert.equal(results[0]!.thinkContinuation?.result?.kind, 'SELECTED');
  assert.equal(f.script.calls.length, 3); assert.equal(f.vault.reserved, 3); assert.equal(e.sent.length, 1);
  const percepts = f.script.calls.map(call => (JSON.parse(call.messages) as { role: string; content: string }[])
    .filter(m => m.role === 'user').map(m => { try { return JSON.parse(m.content); } catch { return null; } })
    .find(p => p?.now && p?.earlier));
  assert.deepEqual(percepts[0].now.heard.map((h: { heard: string }) => h.heard), ['SYNTHETIC_INPUT_A']);
  assert.deepEqual(percepts[1], percepts[0]);
  assert.deepEqual(percepts[2].now.heard.map((h: { heard: string }) => h.heard), ['SYNTHETIC_INPUT_B']);
  assert.equal(JSON.parse(e.owner.port.capture().text).now.heard, undefined);
});


for (const firstOption of ['THINK', 'ACT'] as const) test('opt-in THINK shares one child slot with ' + firstOption, async t => {
  const e = edge(), f = native(t, e.port, { thinkContinuation: 'once' }), selection = f.host.select(emptySlots());
  const think = value('THINK', { THINK: { note: 'bounded child note' } });
  const first = firstOption === 'THINK' ? think : value('ACT', { ACT: { action: 'READ', item: 'm1' } });
  f.script.answer(JSON.stringify(first)); f.script.answer(JSON.stringify(think));
  const pending = f.host.considerCognitive({ requestId: f.idFor(first, think), selection });
  if (firstOption === 'ACT') { await until(() => e.commits.length === 1); e.read(); }
  const result = await pending;
  const child = (firstOption === 'THINK' ? result.thinkContinuation : result.readContinuation)?.result;
  assert.equal(child?.kind === 'SELECTED' && child.option, 'THINK');
  assert.equal(child?.thinkContinuation, undefined); assert.equal(child?.readContinuation, undefined);
  assert.equal(f.script.calls.length, 2); assert.equal(f.vault.reserved, 2);
  assert.equal(e.captures, firstOption === 'THINK' ? 1 : 2);
});

test('opt-in THINK invalid child stays UNKNOWN without a third call or replay', async t => {
  const e = edge(), f = native(t, e.port, { thinkContinuation: 'once' }), selection = f.host.select(emptySlots());
  const think = value('THINK', { THINK: { note: 'synthetic unknown child' } }), requestId = f.idFor(think);
  f.script.answer(JSON.stringify(think)); f.script.answer('{invalid');
  const result = await f.host.considerCognitive({ requestId, selection });
  assert.equal(result.thinkContinuation?.status, 'RETURNED');
  assert.equal(result.thinkContinuation?.result?.kind, 'UNKNOWN');
  assert.equal(f.vault.requestReceipt(thinkChildId(requestId))?.state, 'unknown');
  assert.equal(f.script.calls.length, 2); assert.equal(f.vault.reserved, 2); assert.equal(e.commits.length, 1);
  assert.deepEqual(await f.host.considerCognitive({ requestId, selection }), { kind: 'NOT_STARTED', code: 'INTERACTION_TERMINATED' });
});

for (const reason of ['perception', 'pause', 'deadline', 'source'] as const)
  test('opt-in THINK child rechecks original ' + reason + ' before physical send', async t => {
    let invalidate = () => {};
    const e = edge(), f = native(t, e.port, { thinkContinuation: 'once', image: reason === 'source',
      observeRaw: request => { if (request.requestId.startsWith('think-')) invalidate(); } });
    const selection = f.host.select({ ...emptySlots(), goal: f.refs[0] ?? null });
    const think = value('THINK', { THINK: { note: 'synthetic source-bound note' } });
    const speak = value('SPEAK', { SPEAK: { mode: 'SAY', say: 'must not leave' } });
    invalidate = reason === 'perception' ? () => e.invalidate() : reason === 'pause' ? () => f.host.pause()
      : reason === 'deadline' ? () => f.mono.advanceTo(6000) : () => f.revokeSource();
    f.script.answer(JSON.stringify(think)); f.script.answer(JSON.stringify(speak));
    const result = await f.host.considerCognitive({ requestId: f.idFor(think, speak), selection });
    assert.notEqual(result.thinkContinuation?.result?.kind, 'SELECTED');
    assert.deepEqual(f.script.gates, [true, false]); assert.equal(f.vault.reserved, 1);
    assert(e.commits.every(c => c.action === null)); assert.equal(f.imageCalls, 0);
  });

test('opt-in THINK private-source child cannot turn its note into public speech', async t => {
  const e = edge(), f = native(t, e.port, { thinkContinuation: 'once', disclosure: 'NONE', diagnostics: true });
  const selection = f.host.select(emptySlots()), think = value('THINK', { THINK: { note: 'SYNTHETIC_PRIVATE_DERIVED_NOTE' } });
  f.script.answer(JSON.stringify(think));
  f.script.answer(JSON.stringify(value('SPEAK', { SPEAK: { mode: 'SAY', say: 'SYNTHETIC_PRIVATE_DERIVED_NOTE' } })));
  const result = await f.host.considerCognitive({ requestId: f.idFor(think), selection });
  assert.equal(result.thinkContinuation?.status, 'RETURNED'); assert.equal(f.vault.reserved, 2);
  assert.equal(result.thinkContinuation?.result?.observation?.diagnostic?.decision?.mask.SPEAK, false);
  assert(e.commits.every(c => c.action === null));
});

test('opt-in THINK child times out at the parent deadline and retains physical occupancy until settlement', async t => {
  // Control logical elapsed time and the original bounded() timers, not CPU/I/O latency.
  // The fixture's ordinary 5s real process-clock guard remains in force and is not mocked.
  t.mock.timers.enable({ apis: ['setTimeout'] });
  const timeout = 5000, parentElapsed = 4500;
  const e = edge(), f = native(t, e.port, { thinkContinuation: 'once', timeoutMs: timeout });
  const selection = f.host.select(emptySlots()), think = value('THINK', { THINK: { note: 'bounded timeout note' } });
  const speak = value('SPEAK', { SPEAK: { mode: 'SAY', say: 'late child must not leave' } });
  const parent = f.script.hold(JSON.stringify(think)), child = f.script.hold(JSON.stringify(speak));
  const requestId = f.idFor(think, speak), started = f.mono.read();
  let returned = false, parentReleased = false, timeoutObserved = false;
  const pending = f.host.considerCognitive({ requestId, selection }).then(result => { returned = true; return result; });
  const flush = () => new Promise<void>(resolve => setImmediate(resolve));
  try {
    await until(() => f.script.gates.length >= 1 || returned);
    assert.deepEqual(f.script.gates, [true], 'the parent hold must pass its original send gate');
    assert.equal(f.vault.reserved, 1);
    f.mono.advanceTo(started + parentElapsed); t.mock.timers.tick(parentElapsed);
    parent.release(); parentReleased = true;
    await until(() => f.script.gates.length >= 2 || returned);
    // calls is recorded before validateBeforeSend; only gate=true proves hold.release exists.
    assert.deepEqual(f.script.gates, [true, true], 'the child hold must pass its original send gate');
    assert.deepEqual(f.script.calls.map(call => call.requestId), [requestId, thinkChildId(requestId)]);
    assert.equal(f.host.snapshot().actualPending, true); assert.equal(f.vault.reserved, 2);

    f.mono.advanceTo(started + timeout - 1); t.mock.timers.tick(timeout - parentElapsed - 1);
    await flush(); assert.equal(returned, false, 'the child is still held one millisecond before the parent deadline');
    assert.equal(f.host.snapshot().actualPending, true);
    f.mono.advanceTo(started + timeout); t.mock.timers.tick(1);
    await flush(); assert.equal(returned, true, 'the child must not receive a fresh full timeout');
    const result = await pending, next = result.thinkContinuation?.result;
    assert.equal(result.thinkContinuation?.status, 'RETURNED');
    assert.equal(next?.kind, 'UNKNOWN');
    assert.equal(next?.kind === 'UNKNOWN' && next.code, 'TIMEOUT'); timeoutObserved = true;
    assert.equal(f.vault.requestReceipt(thinkChildId(requestId))?.state, 'unknown');
    assert.equal(f.host.snapshot().actualPending, true); assert.equal(f.vault.reserved, 2);
    assert.equal(e.commits.length, 1);
    const blocked = await f.host.considerCognitive({ requestId: 'busy-after-think-timeout', selection });
    assert.deepEqual(blocked, { kind: 'NOT_STARTED', code: 'BUSY' });
  } finally {
    // On an earlier assertion failure, prevent another continuation before releasing an
    // admitted parent. Never call a hold's release when its original gate refused it.
    if (!timeoutObserved) f.host.close();
    if (f.script.gates[0] === true && !parentReleased) parent.release();
    if (f.script.gates[1] === true) child.release();
    await pending; await until(() => !f.host.snapshot().actualPending);
  }
  assert.equal(e.commits.length, 1); assert.equal(f.script.calls.length, 2);
  assert.equal(f.vault.reserved, 2);
  assert.equal(f.vault.requestReceipt(thinkChildId(requestId))?.state, 'unknown');
});

test('THINK continuation configuration is captured once and requires native perception', t => {
  const e = edge(), f = native(t, e.port), config = { ...f.config, thinkContinuation: 'once' as const };
  const captured = captureCognitiveCycleConfig(config);
  assert.equal(captured.thinkContinuation, 'once'); assert.equal(Object.isFrozen(captured), true);
  delete (config as { thinkContinuation?: 'once' }).thinkContinuation;
  assert.equal(captured.thinkContinuation, 'once');
  const { perception: _perception, ...withoutPerception } = f.config;
  assert.throws(() => captureCognitiveCycleConfig({ ...withoutPerception, thinkContinuation: 'once' }));
  assert.throws(() => captureCognitiveCycleConfig({ ...f.config, thinkContinuation: 'unbounded' } as unknown as CognitiveCycleConfig));
  let calls = 0;
  assert.throws(() => captureCognitiveCycleConfig({ ...f.config, get thinkContinuation() { calls++; return 'once' as const; } }));
  assert.equal(calls, 0);
});
