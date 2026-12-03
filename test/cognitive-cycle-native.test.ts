import assert from 'node:assert/strict';
import { createHash, Hash } from 'node:crypto';
import { spawnSync } from 'node:child_process';
import { mkdtempSync, mkdirSync, readFileSync, readdirSync, writeFileSync } from 'node:fs';
import { createServer, ServerResponse } from 'node:http';
import { createServer as createHttpsServer } from 'node:https';
import type { AddressInfo } from 'node:net';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import test from 'node:test';
import type { TestContext } from 'node:test';
import { generateKeySet } from '../src/anchored-codec.ts';
import { AnchoredVault } from '../src/anchored-vault.ts';
import { createAnchoredLiveChoiceWorker, createAnchoredPublishedMemoryLiveDeliveryHost,
  createAnchoredLiveChoiceReceiptContext } from '../src/anchored-published-memory-live-choice-host.ts';
import { createChatHttpService } from '../src/chat-http-service.ts';
import type { SourceRef } from '../src/contracts.ts';
import { DECISION_OPTIONS, DECISION_PROTOCOL } from '../src/cognitive-decision-codec.ts';
import type { DecisionOption, DecisionV4, DecisionVector } from '../src/cognitive-decision-codec.ts';
import { fitDecisionPolicy, selectDecision, MODEL_ONLY_DECISION_POLICY } from '../src/cognitive-decision-policy.ts';
import type { DecisionMask } from '../src/cognitive-decision-policy.ts';
import { cognitiveMessageByteLimit, bindCognitiveCycleHttpBudget, createLocalCognitiveRecall, createCognitiveCycleRuntime, captureCognitiveCycleConfig } from '../src/cognitive-cycle-runtime.ts';
import type { CognitiveCycleConfig, CognitiveEmbeddingRequest, CognitiveEmbeddingResult, CognitiveEvaluationContext, CognitiveNativeSources } from '../src/cognitive-cycle-runtime.ts';
import { createTextInstanceOperatorWithDiagnostics } from '../src/text-instance-operator.ts';
import { createSubjectSelfModelCore } from '../src/subject-self-model-core.ts';
import { BodyStateOwner } from '../src/body-state.ts';
import type { BodyChoiceContextConfig } from '../src/body-choice-context.ts';
import { createAffectFeatureShadow } from '../src/affect-feature-shadow.ts';
import { createAffectOutputSmoother } from '../src/affect-output-smoother.ts';
import { loadAffectWeights } from '../src/affect-network.ts';
import { AFFECT_FEATURE_SCHEMA } from '../src/affect-feature-contract.ts';
import { createManualLiveChoiceClock } from '../src/live-choice-host.ts';
import { createLinuxMemoryAdmission } from '../src/linux-memory-admission.ts';
import { LocalSqliteAuthority } from '../src/local-sqlite-authority.ts';
import { buildMemoryHybridIndex, fitMemoryHybridPolicy } from '../src/memory-hybrid-retrieval.ts';
import { fitMemoryConfidence } from '../src/memory-confidence-core.ts';
import { fitCognitiveEffort } from '../src/cognitive-effort-core.ts';
import { publish } from './retrieval-fixtures.ts';
import { admission, configFor, decision, emptySlots, freePort, launcher, provision,
  scriptedRaw, tempRoot, until, WHO, CERT, KEY } from './fixtures/text-instance-launcher-child.ts';
import { login, receive, tlsClient, operatorConfig } from './fixtures/text-instance-inbox-wiring.ts';

// Contract tests only. Scripted outputs, synthetic counters and orthonormal vectors
// establish native mechanics; they are not tokenizer, multilingual or model-quality evidence.
const modulation = { explorationTemperature: .5, proactiveThreshold: .5, restBias: 1, verbosity: .5, riskAversion: .5 };
const all = Object.fromEntries(DECISION_OPTIONS.map(o => [o, true])) as DecisionMask;
const zeros = Object.fromEntries(DECISION_OPTIONS.map(o => [o, 0])) as DecisionVector;
const learned = fitDecisionPolicy([{ decision: { version: 4, z: zeros, payloads: {} }, mask: all,
  modulation, initiative: false, acceptable: ['REST'], family: 'synthetic-fit-rest', language: 'en' }], { epochs: 32 });
const wire = (option: DecisionOption, payloads: DecisionV4['payloads'] = {}) => JSON.stringify({ version: 4,
  z: Object.fromEntries(DECISION_OPTIONS.map(o => [o, o === option ? 4 : -4])), payloads });
const cognitive = (countMessages: CognitiveCycleConfig['context']['countMessages'] = messages => messages.length): CognitiveCycleConfig => {
  const core = createSubjectSelfModelCore({ identity: { coreId: 'synthetic-cognitive-self', scopeIdentity: WHO,
    primaryLanguage: 'en', facts: [] } });
  return { context: { strategy: 'structured', maxInputTokens: 8192, maxMessageBytes: 32768,
    tokenizerId: 'synthetic-message-counter-only', countMessages }, self: () => core.context({ kind: 'identity' }),
    decision: { parameters: learned.parameters, seed: 11, read: () => ({ modulation, initiative: false }) } };
};

function native(t: TestContext, timeoutMs = 1000, publicOrigin = 'https://cognitive.synthetic.invalid') {
  const root = mkdtempSync(join(tmpdir(), 'cognitive-native-'));
  assert(!root.toLowerCase().includes('onedrive')); t.diagnostic('RETAINED_SYNTHETIC_ROOT: ' + root);
  const wall = createManualLiveChoiceClock(100_000), mono = createManualLiveChoiceClock(1000);
  const authority = LocalSqliteAuthority.create({ directory: join(root, 'authority'), authorityId: 'cognitive-authority', custodyDomain: 'cognitive-custody' });
  const vault = AnchoredVault.create({ directory: join(root, 'vault'), vaultId: 'cognitive-vault', identity: 'cognitive-instance',
    storageDomain: 'cognitive-payload', authority, keys: generateKeySet() }, 16, { clock: { wall: wall.read, monotonic: mono.read } });
  const store = vault.store, scope = store.ensureScope(WHO), run = store.beginRun(store.scope(scope.id));
  const memory = createLinuxMemoryAdmission({ minimumAvailableBytes: 1024, maxSampleAgeMs: 1000 },
    { platform: 'linux', clock: mono.read, readMeminfo: () => 'MemTotal: 8388608 kB\nMemAvailable: 4194304 kB\n' });
  const script = scriptedRaw(), worker = createAnchoredLiveChoiceWorker({ vault, raw: script.raw, memory,
    limits: { total: 16, hourly: 16, daily: 16 }, clock: mono.read });
  const service = createChatHttpService({ publicOrigin,
    sender: { id: 'synthetic-sender', displayName: 'Synthetic sender' }, channel: { id: 'synthetic-channel', displayName: 'Synthetic channel' },
    clock: { wall: wall.read, monotonic: mono.read } });
  let host: ReturnType<typeof createAnchoredPublishedMemoryLiveDeliveryHost> | null = null;
  const mount = (config: CognitiveCycleConfig, refs: SourceRef[] = [], bodyChoice?: BodyChoiceContextConfig) => host = createAnchoredPublishedMemoryLiveDeliveryHost({
    worker, run, identity: WHO, service, route: { lease: 'cognitive-route', senderId: 'synthetic-sender', channelId: 'synthetic-channel',
      decide: true, takeInput: true, express: true },
    contextGrant: { purpose: 'PUBLISHED_MEMORY_FOR_EXPLICIT_LIVE_CHOICE', refs, read: true, choiceUse: true, disclosure: 'BOUND_ROUTE' },
    timeoutMs, clock: mono.read, cognitiveCycle: config, ...(bodyChoice === undefined ? {} : { bodyChoice }) });
  const seed = (key: string, text: string, validTo: number | null = null) => {
    const event = store.acceptEvent(store.scope(scope.id), { source: 'synthetic-cognitive', eventKey: key,
      evidence: { speakerId: WHO.subjectId, speakerRole: 'subject', mode: 'self_report', selectedText: text, occurredAt: null } });
    return publish(store, store.scope(scope.id), [event], { kind: 'claim', basis: 'self_report', statement: text, validFrom: null, validTo });
  };
  const enter = async () => {
    const selection = host!.select(emptySlots()); script.answer(decision('ENTER'));
    assert.equal((await host!.consider({ requestId: 'enter', selection })).kind, 'DECIDED');
    await until(() => !host!.snapshot().actualPending); return selection;
  };
  t.after(() => { host?.close(); service.owner.close(); memory.close(); vault.close(); authority.close(); });
  return { root, wall, mono, vault, store, scope, run, script, mount, seed, enter, service };
}

test('compiler-selected exact messages and real Self context reach the one original RawText call', async t => {
  const f = native(t); const counts: string[] = [];
  const host = f.mount(cognitive(messages => { counts.push(JSON.stringify(messages)); return messages.length; }));
  const selection = await f.enter(); f.script.answer(wire('SILENT'));
  const result = await host.considerCognitive({ requestId: 'compiled', selection });
  assert.equal(result.kind, 'SELECTED'); assert.equal(result.option, 'SILENT');
  const counted = f.script.calls.at(-1)!.messages;
  assert(counts.includes(counted), 'the exact whole outbound messages were counted');
  assert.match(counted, /synthetic-cognitive-self/); assert.match(counted, /Continuity/);
  assert.equal(f.script.calls.length, 2); assert.equal(f.vault.reserved, 2);
  assert.equal(result.observation?.rawEffortApplication, 'NOT_APPLIED_TO_RAW');
  assert.equal(result.observation?.executedEffortArmId, null);
  assert.equal(result.observation?.callsBefore, 1); assert.equal(result.observation?.callsAfter, 2);
  assert.equal(result.observation?.totalTokens, null); assert.equal(result.observation?.outputTokens, null);
  assert.equal(result.observation?.selectedOption, 'SILENT');
  assert.equal(result.observation?.execution.status, 'COMPLETED_NO_OUTPUT');
  assert(result.observation!.elapsedMonotonicMs >= 0);
  assert.equal(Object.hasOwn(result.observation!, 'diagnostic'), false);
  assert.deepEqual(await host.considerCognitive({ requestId: 'compiled', selection }), { kind: 'NOT_STARTED', code: 'INTERACTION_TERMINATED' });
});

test('learned policy changes a native model-score choice and REST transitions to AWAY', async t => {
  const f = native(t), host = f.mount(cognitive()), selection = await f.enter();
  const model: DecisionV4 = { version: 4, z: zeros, payloads: {} };
  let requestId: string | null = null;
  for (let i = 0; i < 4096; i++) {
    const id = 'policy-' + i, seed = createHash('sha256').update(JSON.stringify([11, f.run, id])).digest().readUInt32BE(0);
    const context = { decision: model, mask: all, modulation, initiative: false, seed };
    const before = selectDecision({ ...context, parameters: MODEL_ONLY_DECISION_POLICY });
    const after = selectDecision({ ...context, parameters: learned.parameters });
    if (before.selected?.option === 'SILENT' && after.selected?.option === 'REST') { requestId = id; break; }
  }
  assert(requestId); f.script.answer(JSON.stringify(model));
  const result = await host.considerCognitive({ requestId, selection }); assert.equal(result.kind, 'SELECTED'); assert.equal(result.option, 'REST');
  assert.equal(host.snapshot().state, 'AWAY');
  assert.deepEqual(await host.considerCognitive({ requestId: 'no-auto-enter', selection }), { kind: 'NOT_STARTED', code: 'NOT_PARTICIPATING' });
  assert.equal(f.script.calls.length, 2);
});

test('private THINK uses the original opaque slot; next compiled use cannot select public output', async t => {
  const f = native(t), host = f.mount(cognitive()), selection = await f.enter();
  f.script.answer(wire('THINK', { THINK: { note: 'PRIVATE_SYNTHETIC_NOTE' } }));
  const think = await host.considerCognitive({ requestId: 'think', selection });
  assert.equal(think.kind, 'SELECTED'); assert.equal(think.option, 'THINK'); assert(!JSON.stringify(think).includes('PRIVATE_SYNTHETIC_NOTE'));
  const receipts = host.snapshot(); assert(!JSON.stringify(receipts).includes('PRIVATE_SYNTHETIC_NOTE'));
  assert.equal(receipts.lastCycle?.result.kind, 'SELECTED');
  if (receipts.lastCycle?.result.kind === 'SELECTED') assert.equal('protocol' in receipts.lastCycle.result && receipts.lastCycle.result.protocol, DECISION_PROTOCOL);
  const reselection = host.select(emptySlots());
  f.script.answer(wire('SPEAK', { SPEAK: { text: 'PRIVATE_SYNTHETIC_NOTE' } }));
  const next = await host.considerCognitive({ requestId: 'private-consumption', selection: reselection });
  assert.equal(next.kind, 'SELECTED'); assert(next.option === 'SILENT' || next.option === 'REST');
  assert.match(f.script.calls.at(-1)!.messages, /PRIVATE_SYNTHETIC_NOTE/);
  assert.equal(next.delivery, null);
});

test('tokenizer callback expiry or reentry prevents original send and never creates a retry', async t => {
  const f = native(t); let armed = false;
  const host = f.mount(cognitive(messages => { if (armed) f.mono.advanceTo(f.mono.sample() + 1001); return messages.length; }));
  const selection = await f.enter(); armed = true;
  const result = await host.considerCognitive({ requestId: 'expired-counter', selection });
  assert.equal(result.kind, 'UNKNOWN'); assert.equal(f.script.calls.length, 1); assert.equal(f.vault.reserved, 1);
  assert.deepEqual(await host.considerCognitive({ requestId: 'expired-counter', selection }), { kind: 'NOT_STARTED', code: 'INTERACTION_TERMINATED' });
});

test('long Self context stays complete while only the bounded episode lookup query is shortened', async t => {
  const f = native(t), base = cognitive(), long = 'Self synthetic fact '.repeat(40);
  const host = f.mount({ ...base, self: () => ({ ...base.self(), factCard: long }) });
  const selection = await f.enter(); f.script.answer(wire('SILENT'));
  assert.equal((await host.considerCognitive({ requestId: 'long-self', selection })).kind, 'SELECTED');
  assert(f.script.calls.at(-1)!.messages.includes(long));
});

test('real Self facts use the original memory and source dependency closure without expanding recall candidates', async t => {
  const f = native(t), ref = f.seed('self-name', 'Synthetic chosen name is Rowan.');
  const memory = f.store.retrievalSnapshotForRun(f.run, [ref]).selected[0]!.memory;
  const core = createSubjectSelfModelCore({ identity: { coreId: 'synthetic-cognitive-self', scopeIdentity: WHO,
    primaryLanguage: 'en', facts: [] } });
  const update = core.update({ coreId: 'synthetic-cognitive-self', scope: f.store.scope(f.scope.id), asOf: 100_000,
    choices: [{ attribute: 'name', record: { ...memory, sourceRefs: memory.sourceRefs.map(source => ({ ...source })) },
      choice: { state: 'chosen', value: 'Rowan', chosenAt: 100_000, ref } }] });
  assert.equal(update.status, 'updated');
  const self = () => core.context({ kind: 'identity' }); assert(self().sourceRefs.length > 1);
  const host = f.mount({ ...cognitive(), self }, [ref]), selection = await f.enter();
  f.script.answer(wire('SILENT'));
  assert.equal((await host.considerCognitive({ requestId: 'sourced-self', selection })).kind, 'SELECTED');
  assert.match(f.script.calls.at(-1)!.messages, /Rowan/);
});

test('tokenizer callback reentry fences original cycle before any RawText dispatch', async t => {
  const f = native(t); let host: ReturnType<typeof f.mount>, armed = false;
  host = f.mount(cognitive(messages => { if (armed) host.pause(); return messages.length; }));
  const selection = await f.enter(); armed = true;
  assert.equal((await host.considerCognitive({ requestId: 'counter-reentry', selection })).kind, 'UNKNOWN');
  assert.equal(f.script.calls.length, 1); assert.equal(host.snapshot().state, 'PAUSED');
});

const vector = (index: number) => Array.from({ length: 384 }, (_, i) => i === index ? 1 : 0);
function retrievalPolicy(refs: SourceRef[]) {
  const index = buildMemoryHybridIndex(refs.map((ref, i) => ({ ref, text: i === 0 ? 'red key' : 'blue key', language: 'en' as const,
    embedding: vector(i), metadata: { recordedAtMs: null, importance: null, sourceReliability: null } })));
  const examples = (['fit', 'calibration'] as const).flatMap(partition => [0, 1, 2].map(i => ({
    familyId: partition + i, partition, query: { text: i === 0 ? 'blue finder' : i === 1 ? 'red finder' : 'unrecorded object',
      embedding: vector(i), limit: 2, asOfMs: 100_000 }, relevantRefs: i === 2 ? [] : [refs[i]!] })));
  return fitMemoryHybridPolicy(index, examples, { epochs: 200, learningRate: .1, l2: .001, maxNegativesPerQuery: 4,
    minimumAnswerableCoverage: 1, minimumNoAnswerRejection: 1, maximumWrongTopRate: 0 }).policy;
}
test('generated RECALL query reaches finite adapter under full grant and only accepted hits enter next context', async t => {
  const f = native(t), refs = [f.seed('red', 'red key'), f.seed('blue', 'blue key')];
  const seen: CognitiveEmbeddingRequest[] = [], policy = retrievalPolicy(refs);
  const confidence = fitMemoryConfidence([0, 1].map(relevant => ({ familyId: 'native-fit-' + relevant, language: 'en' as const,
    relevant: relevant as 0 | 1, observation: { scope: 'native-4' as const, supportScore: relevant, margin: relevant,
      disagreement: 0, coverage: null, sourceFreshness: null, hasEligibleHit: relevant === 1 } })),
  { scope: 'native-4', iterations: 16, learningRate: .1, l2: .001 });
  const effort = fitCognitiveEffort(confidence, [], [], { loss: { unsupported: 4, abstain: 1 }, iterations: 16, learningRate: .01, l2: .001 });
  const config: CognitiveCycleConfig = { ...cognitive(), metacognition: { model: effort,
    perCallTokenCap: 64, costWeights: { calls: 1, tokens: 0, latencyMs: 0 } },
    recall: { scope: 'native-4', modelId: 'synthetic-vector-contract', limit: 2,
    policy, encode: request => { seen.push(request); assert.equal(request.validateBeforeSend(), true);
      return Promise.resolve({ query: vector(0), candidates: request.candidates.map((c, i) => ({ ref: c.ref, embedding: vector(i) })) }); } } };
  const host = f.mount(config, refs), selection = await f.enter();
  f.script.answer(wire('RECALL', { RECALL: { query: 'blue finder' } }));
  const result = await host.considerCognitive({ requestId: 'generated-query', selection });
  assert.equal(result.kind, 'SELECTED'); assert.equal(result.option, 'RECALL');
  assert.equal(seen.length, 1); assert.equal(seen[0]!.query, 'blue finder');
  assert.deepEqual(seen[0]!.candidates.map(c => c.ref), refs);
  if (result.kind !== 'SELECTED' || result.option !== 'RECALL') assert.fail();
  const hits = host.readRecallCandidates(result.candidates); assert.equal(hits[0]?.id, refs[0]!.id);
  assert.equal(host.inspectRecallCandidates(result.candidates).candidates.length, hits.length);
  f.script.answer(wire('SILENT'));
  assert.equal((await host.considerCognitive({ requestId: 'consume-ranked', selection })).kind, 'SELECTED');
  assert.match(f.script.calls.at(-1)!.messages, /red key/);
  const compiled = JSON.parse(f.script.calls.at(-1)!.messages) as Array<{ role: string; content: string }>;
  const meta = compiled.map(m => { try { return JSON.parse(m.content); } catch { return null; } })
    .find(m => m?.purpose === 'native-cognitive-action-context');
  assert.equal(meta.effort.semantics, 'ONE_STEP_NUMERICAL_PROPOSAL_NOT_ADMISSION');
  assert.equal(typeof meta.memoryConfidence.pTopRelevant, 'number');
  assert.equal(f.script.calls.length, 3); assert.equal(f.vault.reserved, 3);
});

test('embedding timeout keeps original neural permit busy until actual promise settlement', async t => {
  const f = native(t, 2000), refs = [f.seed('held-red', 'red key'), f.seed('held-blue', 'blue key')];
  let release!: (value: CognitiveEmbeddingResult) => void; let captured: CognitiveEmbeddingRequest | null = null;
  const physical = new Promise<CognitiveEmbeddingResult>(resolve => { release = resolve; });
  t.after(() => release({ query: vector(0), candidates: refs.map((ref, i) => ({ ref, embedding: vector(i) })) }));
  const host = f.mount({ ...cognitive(), recall: { scope: 'native-4', modelId: 'synthetic-held-vector', limit: 2,
    policy: retrievalPolicy(refs), encode: request => { captured = request; assert(request.validateBeforeSend()); return physical; } } }, refs);
  const selection = await f.enter(); f.script.answer(wire('RECALL', { RECALL: { query: 'blue finder' } }));
  const result = await host.considerCognitive({ requestId: 'held-recall', selection });
  assert.equal(result.kind, 'UNKNOWN'); assert(captured);
  assert.equal(host.snapshot().actualPending, true);
  assert.deepEqual(await host.considerCognitive({ requestId: 'busy', selection }), { kind: 'NOT_STARTED', code: 'BUSY' });
  release({ query: vector(0), candidates: refs.map((ref, i) => ({ ref, embedding: vector(i) })) });
  await new Promise(resolve => setImmediate(resolve));
  assert.deepEqual(await host.considerCognitive({ requestId: 'held-recall', selection }), { kind: 'NOT_STARTED', code: 'INTERACTION_TERMINATED' });
  assert.equal(f.script.calls.length, 2);
});

test('an unselected full-grant source expiring at embedding send denies the local batch', async t => {
  const f = native(t), refs = [f.seed('stable', 'red key'), f.seed('expiry', 'blue key', 100_010)];
  let sends = 0;
  const host = f.mount({ ...cognitive(), recall: { scope: 'native-4', modelId: 'synthetic-expiry', limit: 2,
    policy: retrievalPolicy(refs), encode: request => {
      f.wall.advanceTo(100_010);
      if (request.validateBeforeSend()) sends++;
      return Promise.resolve({ query: vector(0), candidates: request.candidates.map((item, i) => ({ ref: item.ref, embedding: vector(i) })) });
    } } }, refs);
  await f.enter(); const selection = host.select({ ...emptySlots(), goal: refs[0]! });
  f.script.answer(wire('RECALL', { RECALL: { query: 'blue finder' } }));
  assert.equal((await host.considerCognitive({ requestId: 'full-grant-expiry', selection })).kind, 'UNKNOWN');
  assert.equal(sends, 0); assert.equal(f.script.calls.length, 2);
});

test('invalid finite-vector contract yields UNKNOWN with no recall handle and no vector substitute', async t => {
  const f = native(t), refs = [f.seed('invalid-red', 'red key'), f.seed('invalid-blue', 'blue key')];
  const host = f.mount({ ...cognitive(), recall: { scope: 'native-4', modelId: 'synthetic-invalid-vector', limit: 2,
    policy: retrievalPolicy(refs), encode: request => {
      assert(request.validateBeforeSend());
      return Promise.resolve({ query: Array<number>(384).fill(0), candidates: request.candidates.map((item, i) => ({ ref: item.ref, embedding: vector(i) })) });
    } } }, refs);
  const selection = await f.enter(); f.script.answer(wire('RECALL', { RECALL: { query: 'blue finder' } }));
  const result = await host.considerCognitive({ requestId: 'invalid-vector', selection });
  assert.equal(result.kind, 'UNKNOWN'); assert(!('candidates' in result));
  assert.deepEqual(await host.considerCognitive({ requestId: 'invalid-vector', selection }), { kind: 'NOT_STARTED', code: 'INTERACTION_TERMINATED' });
});

test('RETAIN revalidates native grant after pending callback before performing the one effect', async t => {
  const f = native(t); let retained = 0;
  const host = f.mount({ ...cognitive(), commitments: { read: () => [{ id: 'pending-one', text: 'Synthetic pending item', refs: [] }],
    current: () => { f.mono.advanceTo(f.mono.sample() + 1001); return true; }, retain: () => { retained++; } } });
  const selection = await f.enter(); f.script.answer(wire('ACT', { ACT: { action: 'RETAIN_COMMITMENT', selectedId: 'pending-one' } }));
  assert.equal((await host.considerCognitive({ requestId: 'retention-expiry', selection })).kind, 'UNKNOWN');
  assert.equal(retained, 0); assert.equal(f.script.calls.length, 2);
});

test('RETAIN uses one current pending id, original no-output receipt, and duplicate never invokes it twice', async t => {
  const f = native(t); let retained = 0;
  const host = f.mount({ ...cognitive(), commitments: { read: () => [{ id: 'pending-one', text: 'Pending synthetic promise', refs: [] }],
    current: () => true, retain: item => { assert.equal(item.id, 'pending-one'); retained++; } } });
  const selection = await f.enter(); f.script.answer(wire('ACT', { ACT: { action: 'RETAIN_COMMITMENT', selectedId: 'pending-one' } }));
  const result = await host.considerCognitive({ requestId: 'retain-once', selection });
  assert.equal(result.kind, 'SELECTED'); assert.equal(result.option, 'ACT'); assert.equal(retained, 1);
  assert.equal(f.vault.requestReceipt('retain-once')?.state, 'completed_no_output');
  assert.deepEqual(await host.considerCognitive({ requestId: 'retain-once', selection }), { kind: 'NOT_STARTED', code: 'INTERACTION_TERMINATED' });
  assert.equal(retained, 1);
});

test('operator message byte budget matches exact original request wrapper and recipe', () => {
  const http = { endpoint: 'https://model.synthetic.invalid/v1/chat/completions', model: 'escaped-"-界', protocol: 'openai-chat-completions' as const,
    maxTokens: 64, maxRequestBytes: 32768, requestRecipe: { kind: 'nemotron-3.5-vllm-text-v1' as const, thinking: 'off' as const, temperature: .7, topP: .9 } };
  const messages = [{ role: 'user' as const, content: 'quoted " and 界' }];
  const body = JSON.stringify({ model: http.model, stream: false, max_tokens: http.maxTokens, messages,
    temperature: .7, top_p: .9, chat_template_kwargs: { enable_thinking: false, medium_effort: false } });
  const wrapper = Buffer.byteLength(body) - Buffer.byteLength(JSON.stringify(messages));
  assert.equal(cognitiveMessageByteLimit(http), 32768 - wrapper);
  assert.equal(bindCognitiveCycleHttpBudget(cognitive(), http).context.maxMessageBytes, 32768 - wrapper);
});

test('actual launcher READ_MAIL consumes one original input after selection; next cycle receives episode context', async t => {
  const root = tempRoot(), keys = generateKeySet(), memory = admission(), script = scriptedRaw(); provision(root);
  t.diagnostic('RETAINED_SYNTHETIC_ROOT: ' + root); t.after(() => memory.close());
  const port = await freePort(), config = configFor({ root, keys, memory, raw: script.raw, port, scopeId: null, mode: 'create' });
  const instance = await launcher(t)({ ...config, cognitiveCycle: cognitive() });
  const client = tlsClient(t, port), session = await login(client, () => instance.issuePairingCode());
  const stream = await client.events(session), ready = await stream.next('READY');
  const selection = instance.select(emptySlots()); script.answer(decision('ENTER'));
  assert.equal((await instance.consider({ requestId: 'enter', selection })).kind, 'DECIDED');
  await until(() => !instance.snapshot().live.actualPending);
  await receive(client, session, 'SYNTHETIC_NATIVE_MAIL_ONCE', 'live', ready);
  script.answer(wire('ACT', { ACT: { action: 'READ_MAIL', selectedId: 'current-inbox' } }));
  const mail = await instance.considerCognitive({ requestId: 'read-mail', selection, deferInput: true });
  assert.equal(mail.kind, 'SELECTED'); assert.equal(mail.option, 'ACT');
  assert.equal(instance.snapshot().live.lastCycle?.inputTaken, true);
  assert(!script.calls.at(-1)!.messages.includes('SYNTHETIC_NATIVE_MAIL_ONCE'));
  script.answer(wire('SILENT'));
  const later = await instance.considerCognitive({ requestId: 'use-mail-context', selection });
  assert.equal(later.kind, 'SELECTED'); assert.equal(instance.snapshot().live.lastCycle?.inputTaken, false);
  assert.match(script.calls.at(-1)!.messages, /SYNTHETIC_NATIVE_MAIL_ONCE/);
  assert.deepEqual(await instance.considerCognitive({ requestId: 'read-mail', selection, deferInput: true }),
    { kind: 'NOT_STARTED', code: 'INTERACTION_TERMINATED' });
  for (const option of ['SPEAK', 'ASK'] as const) {
    const text = option === 'ASK' ? 'Synthetic invitation.' : 'Synthetic statement?';
    script.answer(wire(option, option === 'ASK' ? { ASK: { text, purpose: 'clarify_input' } } : { SPEAK: { text } }));
    const offered = await instance.considerCognitive({ requestId: option, selection });
    assert.equal(offered.kind, 'SELECTED'); assert.equal(offered.option, option); assert.equal(offered.delivery?.kind, 'UNKNOWN');
    assert.equal(instance.snapshot().live.lastCycle?.inputTaken, false);
  }
  await receive(client, session, 'SYNTHETIC_INPUT_BEFORE_THINK', 'live', ready);
  script.answer(wire('THINK', { THINK: { note: 'PRIVATE_NOTE_AFTER_INPUT' } }));
  const thought = await instance.considerCognitive({ requestId: 'read-then-think', selection });
  assert.equal(thought.kind, 'SELECTED'); assert.equal(thought.option, 'THINK');
  assert.equal(instance.snapshot().live.lastCycle?.inputTaken, true);
  script.answer(wire('SILENT'));
  assert.equal((await instance.considerCognitive({ requestId: 'private-after-input', selection })).kind, 'SELECTED');
  assert.match(script.calls.at(-1)!.messages, /SYNTHETIC_INPUT_BEFORE_THINK/);
  assert.match(script.calls.at(-1)!.messages, /PRIVATE_NOTE_AFTER_INPUT/);
});

test('actual empty-PWS launcher preserves eight complete input/public turns with native citations', async t => {
  const root = tempRoot(), memory = admission(), script = scriptedRaw(); provision(root);
  t.diagnostic('RETAINED_SYNTHETIC_ROOT: ' + root); t.after(() => memory.close());
  const port = await freePort(), config = configFor({ root, keys: generateKeySet(), memory, raw: script.raw, port, scopeId: null, mode: 'create' });
  const instance = await launcher(t)({ ...config, cognitiveCycle: cognitive() });
  const client = tlsClient(t, port), session = await login(client, () => instance.issuePairingCode());
  const stream = await client.events(session), ready = await stream.next('READY');
  const selection = instance.select(emptySlots()); script.answer(decision('ENTER'));
  assert.equal((await instance.consider({ requestId: 'enter', selection })).kind, 'DECIDED');
  for (let i = 0; i < 8; i++) {
    await receive(client, session, 'SYNTHETIC_EIGHT_INPUT_' + i, 'live', ready);
    script.answer(wire('SPEAK', { SPEAK: { text: 'SYNTHETIC_EIGHT_OUTPUT_' + i } }));
    const result = await instance.considerCognitive({ requestId: 'turn-' + i, selection });
    assert.equal(result.kind, 'SELECTED'); assert.equal(result.option, 'SPEAK'); assert.equal(result.delivery?.kind, 'UNKNOWN');
    const operationId = result.delivery.operationId;
    await until(() => stream.frames.some(frame => frame.operationId === operationId));
    const frame = stream.frames.find(frame => frame.operationId === operationId)!;
    assert.equal((await client.call('POST', '/api/live/acks', session, { version: 1, serverEpoch: frame.serverEpoch,
      roomEpoch: frame.roomEpoch, streamId: frame.streamId, operationId, ackNonce: frame.ackNonce })).status, 200);
    assert.equal(instance.reconcileReceipt('turn-' + i).kind, 'ACKNOWLEDGED');
  }
  script.answer(wire('SILENT'));
  assert.equal((await instance.considerCognitive({ requestId: 'eight-history', selection })).kind, 'SELECTED');
  const messages = JSON.parse(script.calls.at(-1)!.messages) as Array<{ content: string }>;
  const context = messages.map(message => { try { return JSON.parse(message.content); } catch { return null; } })
    .find(value => value?.purpose === 'bounded-cognitive-cycle-context');
  assert.equal(context.history.length, 8);
  assert(context.history.every((turn: { complete: boolean; citations: string[]; utterances: unknown[] }) =>
    turn.complete && turn.utterances.length === 2 && turn.citations.every(id => id.startsWith('native-'))));
  for (let i = 0; i < 8; i++) {
    assert(script.calls.at(-1)!.messages.includes('SYNTHETIC_EIGHT_INPUT_' + i));
    assert(script.calls.at(-1)!.messages.includes('SYNTHETIC_EIGHT_OUTPUT_' + i));
  }
});

test('consumed durable inbox history keeps the original TTL and cannot reach a later RawText call', async t => {
  const root = tempRoot(), memory = admission(), script = scriptedRaw(); provision(root);
  mkdirSync(join(root, 'inbox'), { mode: 0o700 }); t.after(() => memory.close());
  t.diagnostic('RETAINED_SYNTHETIC_ROOT: ' + root);
  const port = await freePort(), config = configFor({ root, keys: generateKeySet(), memory, raw: script.raw, port, scopeId: null, mode: 'create' });
  const instance = await launcher(t)({ ...config, cognitiveCycle: cognitive(),
    inbox: { mode: 'create', directory: join(root, 'inbox'), journalId: 'synthetic-cognitive-inbox', ttlMs: 60_000 } });
  const client = tlsClient(t, port), session = await login(client, () => instance.issuePairingCode());
  const selection = instance.select(emptySlots()); script.answer(decision('ENTER'));
  assert.equal((await instance.consider({ requestId: 'enter', selection })).kind, 'DECIDED');
  await receive(client, session, 'SYNTHETIC_DURABLE_TTL_HISTORY');
  const inbox = instance.inbox!, saved = inbox.save(inbox.received()[0]!.reference);
  script.answer(wire('SILENT'));
  assert.equal((await instance.considerCognitive({ requestId: 'consume-durable', selection }, saved.receipt.identity)).kind, 'SELECTED');
  assert.equal(inbox.inspect().records[0]!.receipt.state, 'CONSUMED');
  script.answer(wire('SILENT'));
  assert.equal((await instance.considerCognitive({ requestId: 'current-history', selection })).kind, 'SELECTED');
  assert(script.calls.at(-1)!.messages.includes('SYNTHETIC_DURABLE_TTL_HISTORY'));
  t.mock.method(Date, 'now', () => saved.receipt.expiresAt);
  const before = script.calls.length;
  script.answer(wire('SILENT'));
  assert.equal((await instance.considerCognitive({ requestId: 'expired-history', selection })).kind, 'UNKNOWN');
  assert.equal(script.calls.length, before, 'expired input history must be rejected before raw dispatch');
});

test('native input and public text longer than 512 bytes remain whole in the next compiled context', async t => {
  const root = tempRoot(), memory = admission(), script = scriptedRaw(); provision(root); t.after(() => memory.close());
  t.diagnostic('RETAINED_SYNTHETIC_ROOT: ' + root);
  const port = await freePort(), config = configFor({ root, keys: generateKeySet(), memory, raw: script.raw, port, scopeId: null, mode: 'create' });
  const instance = await launcher(t)({ ...config, cognitiveCycle: cognitive() });
  const client = tlsClient(t, port), session = await login(client, () => instance.issuePairingCode());
  const stream = await client.events(session), ready = await stream.next('READY');
  const selection = instance.select(emptySlots()); script.answer(decision('ENTER'));
  assert.equal((await instance.consider({ requestId: 'enter', selection })).kind, 'DECIDED');
  const input = '界'.repeat(600) + ' SYNTHETIC_NATIVE_INPUT_END';
  const output = '文'.repeat(600) + ' SYNTHETIC_NATIVE_OUTPUT_END';
  await receive(client, session, input, 'live', ready);
  script.answer(wire('SPEAK', { SPEAK: { text: output } }));
  assert.equal((await instance.considerCognitive({ requestId: 'long-native', selection })).kind, 'SELECTED');
  assert(script.calls.at(-1)!.messages.includes(input));
  script.answer(wire('SILENT'));
  assert.equal((await instance.considerCognitive({ requestId: 'whole-history', selection })).kind, 'SELECTED');
  const messages = JSON.parse(script.calls.at(-1)!.messages) as Array<{ content: string }>;
  const context = messages.map(message => { try { return JSON.parse(message.content); } catch { return null; } })
    .find(value => value?.purpose === 'bounded-cognitive-cycle-context');
  assert.deepEqual(context.history.flatMap((turn: { utterances: Array<{ text: string }> }) => turn.utterances.map(item => item.text)), [input, output]);
});

test('explicit pause and resume bind a fresh native receipt episode for subsequent cognitive history', async t => {
  const root = tempRoot(), memory = admission(), script = scriptedRaw(); provision(root); t.after(() => memory.close());
  t.diagnostic('RETAINED_SYNTHETIC_ROOT: ' + root);
  const port = await freePort(), config = configFor({ root, keys: generateKeySet(), memory, raw: script.raw, port, scopeId: null, mode: 'create' });
  const instance = await launcher(t)({ ...config, cognitiveCycle: cognitive() });
  const client = tlsClient(t, port), session = await login(client, () => instance.issuePairingCode());
  const stream = await client.events(session), ready = await stream.next('READY');
  let selection = instance.select(emptySlots()); script.answer(decision('ENTER'));
  assert.equal((await instance.consider({ requestId: 'enter', selection })).kind, 'DECIDED');
  await receive(client, session, 'SYNTHETIC_BEFORE_PAUSE', 'live', ready); script.answer(wire('SILENT'));
  assert.equal((await instance.considerCognitive({ requestId: 'before-pause', selection })).kind, 'SELECTED');
  instance.pause(); instance.resume(); selection = instance.select(emptySlots());
  script.answer(decision('ENTER'));
  assert.equal((await instance.consider({ requestId: 'explicit-reenter', selection })).kind, 'DECIDED');
  await receive(client, session, 'SYNTHETIC_AFTER_RESUME', 'live', ready); script.answer(wire('SILENT'));
  assert.equal((await instance.considerCognitive({ requestId: 'after-resume', selection })).kind, 'SELECTED');
  script.answer(wire('SILENT'));
  assert.equal((await instance.considerCognitive({ requestId: 'resume-history', selection })).kind, 'SELECTED');
  assert(script.calls.at(-1)!.messages.includes('SYNTHETIC_AFTER_RESUME'));
  assert(!script.calls.at(-1)!.messages.includes('SYNTHETIC_BEFORE_PAUSE'));
});

test('in-flight pause/resume waits for logical settlement before refreshing cognitive receipts', async t => {
  const root = tempRoot(), memory = admission(), script = scriptedRaw(); provision(root); t.after(() => memory.close());
  t.diagnostic('RETAINED_SYNTHETIC_ROOT: ' + root);
  const port = await freePort(), config = configFor({ root, keys: generateKeySet(), memory, raw: script.raw, port, scopeId: null, mode: 'create' });
  const instance = await launcher(t)({ ...config, cognitiveCycle: cognitive() });
  const client = tlsClient(t, port), session = await login(client, () => instance.issuePairingCode());
  const stream = await client.events(session), ready = await stream.next('READY');
  let selection = instance.select(emptySlots()); script.answer(decision('ENTER'));
  assert.equal((await instance.consider({ requestId: 'enter', selection })).kind, 'DECIDED');
  const hold = script.hold(wire('SILENT')); t.after(() => hold.release());
  const pending = instance.considerCognitive({ requestId: 'interrupted-cognitive', selection });
  await until(() => script.calls.length === 2);
  instance.pause(); assert.doesNotThrow(() => instance.resume());
  assert.equal((await pending).kind, 'UNKNOWN');
  assert.equal(instance.snapshot().live.actualPending, true);
  hold.release(); await until(() => !instance.snapshot().live.actualPending);
  selection = instance.select(emptySlots()); script.answer(decision('ENTER'));
  assert.equal((await instance.consider({ requestId: 'explicit-reenter', selection })).kind, 'DECIDED');
  await receive(client, session, 'SYNTHETIC_AFTER_PENDING_RESUME', 'live', ready); script.answer(wire('SILENT'));
  assert.equal((await instance.considerCognitive({ requestId: 'new-input', selection })).kind, 'SELECTED');
  script.answer(wire('SILENT'));
  assert.equal((await instance.considerCognitive({ requestId: 'new-history', selection })).kind, 'SELECTED');
  assert(script.calls.at(-1)!.messages.includes('SYNTHETIC_AFTER_PENDING_RESUME'));
  assert.deepEqual(await instance.considerCognitive({ requestId: 'interrupted-cognitive', selection }),
    { kind: 'NOT_STARTED', code: 'INTERACTION_TERMINATED' });
});

test('actual public offer followed by timeout preserves UNKNOWN without disabling the next cognitive cycle', async t => {
  const root = tempRoot(), memory = admission(), script = scriptedRaw(); provision(root); t.after(() => memory.close());
  t.diagnostic('RETAINED_SYNTHETIC_ROOT: ' + root);
  const port = await freePort(), config = configFor({ root, keys: generateKeySet(), memory, raw: script.raw, port, scopeId: null, mode: 'create' });
  const instance = await launcher(t)({ ...config, choice: { ...config.choice, timeoutMs: 1000 }, cognitiveCycle: cognitive() });
  const client = tlsClient(t, port), session = await login(client, () => instance.issuePairingCode());
  const stream = await client.events(session); await stream.next('READY');
  const selection = instance.select(emptySlots()); script.answer(decision('ENTER'));
  assert.equal((await instance.consider({ requestId: 'enter', selection })).kind, 'DECIDED');
  const write = ServerResponse.prototype.write; let observed = false;
  t.mock.method(ServerResponse.prototype, 'write', function(this: ServerResponse, ...args: Parameters<typeof write>) {
    const value = Reflect.apply(write, this, args);
    if (String(args[0]).includes('SYNTHETIC_TIMEOUT_PUBLIC')) {
      observed = true; Atomics.wait(new Int32Array(new SharedArrayBuffer(4)), 0, 0, 1100);
    }
    return value;
  });
  script.answer(wire('SPEAK', { SPEAK: { text: 'SYNTHETIC_TIMEOUT_PUBLIC' } }));
  const timedOut = await instance.considerCognitive({ requestId: 'offer-timeout', selection });
  assert(observed); assert.equal(timedOut.kind, 'UNKNOWN');
  const after = instance.snapshot().live;
  assert.equal(after.lastCycle?.result.kind, 'UNKNOWN');
  script.answer(wire('SILENT'));
  const next = await instance.considerCognitive({ requestId: 'after-offer-timeout', selection });
  assert.equal(next.kind, 'SELECTED');
  assert(!script.calls.at(-1)!.messages.includes('SYNTHETIC_TIMEOUT_PUBLIC'), 'UNKNOWN does not invent an accepted public-expression antecedent');
});

test('original local factory executes one synthetic child batch under native RECALL and original raw quota', async t => {
  const f = native(t, 5000), refs = [f.seed('factory-red', 'red key'), f.seed('factory-blue', 'blue key')];
  // Reuse N's explicit process-only fixture. It imports no E5, torch or transformers.
  const source = readFileSync(new URL('./local-memory-embedding.test.ts', import.meta.url), 'utf8');
  const worker = /const fakeWorker = String.raw`([\s\S]*?)`;/.exec(source)?.[1]; assert(worker);
  const modelDir = join(f.root, 'model'), evidenceRoot = join(f.root, 'local-evidence');
  mkdirSync(modelDir); mkdirSync(evidenceRoot);
  writeFileSync(join(modelDir, 'synthetic.json'), JSON.stringify({ mode: 'success' }));
  const workerPath = join(f.root, 'synthetic-worker.py'), manifestPath = join(f.root, 'manifest.json');
  writeFileSync(workerPath, worker); writeFileSync(manifestPath, 'SYNTHETIC_NOT_A_MODEL_MANIFEST');
  const discovered = spawnSync(process.env.MEMORY_EMBEDDING_PYTHON ?? 'python',
    ['-I', '-B', '-c', 'import sys; sys.stdout.buffer.write(sys.executable.encode("utf-8"))'],
    { encoding: 'utf8', windowsHide: true, timeout: 10_000, env: { ...process.env, CUDA_VISIBLE_DEVICES: '' } });
  assert.equal(discovered.status, 0); assert.equal(discovered.error, undefined);
  const recall = createLocalCognitiveRecall({ pythonPath: discovered.stdout.trim(), workerPath, modelDir,
    manifestPath, manifestSha256: createHash('sha256').update(readFileSync(manifestPath)).digest('hex'), device: 'cpu',
    evidenceRoot, evidenceMode: 'evaluation-replay' }, retrievalPolicy(refs), 2);
  const host = f.mount({ ...cognitive(), recall }, refs), selection = await f.enter();
  f.script.answer(wire('RECALL', { RECALL: { query: 'blue finder' } }));
  const result = await host.considerCognitive({ requestId: 'factory-recall', selection });
  assert.equal(result.kind, 'SELECTED'); assert.equal(result.option, 'RECALL');
  assert.equal(f.script.calls.length, 2); assert.equal(f.vault.reserved, 2);
  assert.equal(result.observation?.embedding.attempted, true); assert.equal(result.observation?.embedding.admitted, true);
  assert.equal(host.snapshot().actualPending, false);
  const runs = readdirSync(evidenceRoot); assert.equal(runs.length, 1);
  const run = join(evidenceRoot, runs[0]!);
  const child = JSON.parse(readFileSync(join(run, 'result.json'), 'utf8'));
  assert.equal(child.status, 'complete'); assert.equal(child.physicalSettled, true); assert.equal(child.child.exitCode, 0);
  const report = JSON.parse(readFileSync(join(run, 'output', 'report.json'), 'utf8'));
  const expected = [{ id: 'query', text: 'blue finder', kind: 'query' },
    { id: 'candidate-0', text: 'red key', kind: 'passage' }, { id: 'candidate-1', text: 'blue key', kind: 'passage' }];
  const bytes = expected.map(row => JSON.stringify(row)).join('\n') + '\n';
  assert.equal(report.input.sha256, createHash('sha256').update(bytes).digest('hex'));
  assert.equal(report.input.rows, 3); assert.equal(report.output.path, 'stdout');
  const epoch = f.store.scope(f.scope.id);
  const [origin] = f.store.publishedEventSources(epoch, [refs[0]!]);
  assert(origin && origin.id !== refs[0]!.id);
  f.store.revoke(epoch, origin);
  assert.throws(() => f.store.publishedEventSources(epoch, [refs[0]!]), /SOURCE_NOT_PUBLISHED/u);
  assert.equal(f.store.publishedEventSources(epoch, [refs[1]!]).length, 1);
  const checkTree = (directory: string): void => {
    for (const entry of readdirSync(directory, { withFileTypes: true })) {
      const path = join(directory, entry.name);
      if (entry.isDirectory()) { checkTree(path); continue; }
      assert(!['input.jsonl', 'embeddings.jsonl', 'embeddings.partial.jsonl'].includes(entry.name));
      const bytes = readFileSync(path);
      for (const row of expected) assert(!bytes.includes(Buffer.from(row.text)));
    }
  };
  checkTree(evidenceRoot);
  assert.equal(JSON.parse(readFileSync(join(run, 'started.json'), 'utf8')).heavyImported, false);
});

const suppliedContext = (): CognitiveEvaluationContext => ({ kind: 'SUPPLIED_EVALUATION_CONTEXT_V1',
  setting: { timeLocal: '2026-11-05 14:00', channel: 'voice', partnerName: 'Synthetic partner' }, privateContext: [],
  turns: [{ role: 'user', text: 'Earlier synthetic question.' },
    { role: 'assistant', text: 'Said draft and unheard ending.', said: 'Said draft', unsaid: 'and unheard ending.' }],
  recent: [], state: { fatigue: .2, partnerStatus: 'idle', quietHours: false,
    pending: [{ kind: 'promise', text: 'Synthetic supplied promise.', due: null }], modulation } });

function cognitiveBodyFixture(t: TestContext, unknown = false) {
  const time = createManualLiveChoiceClock(100), channel = { id: 'synthetic-evaluation-fatigue', unit: 'ratio',
    calibrationVersion: 'synthetic-v1', low: 0, high: 1, fastTauMs: 10, slowTauMs: 20, maxAgeMs: 1000 };
  const owner = new BodyStateOwner({ deviceId: 'synthetic-evaluation-device', clockDomain: 'synthetic-evaluation-clock',
    clock: time.read, channels: [channel] }); t.after(() => owner.close());
  const source = { sourceId: 'synthetic-evaluation-source', bootId: 'synthetic-evaluation-boot' }, publisher = owner.bindSource(source);
  let sequence = 0;
  const publish = (value: number | null) => publisher.ingest({ ...source, sequence: ++sequence, observedAtMs: time.read(),
    readings: [value === null ? { channelId: channel.id, kind: 'unknown', reason: 'missing' }
      : { channelId: channel.id, kind: 'value', value }] });
  publish(unknown ? null : .42); const snapshot = owner.snapshot();
  const config: BodyChoiceContextConfig = { purpose: 'BODY_OBSERVATION_FOR_EXPLICIT_CHOICE', owner, channel, clock: time.read,
    expected: { ownerEpoch: snapshot.ownerEpoch, deviceId: snapshot.deviceId, clockDomain: snapshot.clockDomain,
      sourceId: source.sourceId, bootId: source.bootId, sourceEpoch: snapshot.source!.epoch } };
  return { owner, time, publish, config };
}

function affectPolicyFixture(t: TestContext, f: ReturnType<typeof native>, body?: ReturnType<typeof cognitiveBodyFixture>,
  counter?: CognitiveCycleConfig['context']['countMessages']) {
  const ref = f.seed('affect-policy-source', 'Synthetic native AFFECT source.'), h = 8;
  const bytes = Buffer.alloc((3 * h * h + 167 * h + 16) * 4);
  for (let n = 0; n < h; n++) bytes.writeFloatLE(20_000, (3 * h * 48 + 3 * h * h + 6 * h + n) * 4);
  const modelDigest = createHash('sha256').update(bytes).digest('hex');
  const weights = loadAffectWeights({ format: 'affect-leaky-gru-v1', featureSchema: AFFECT_FEATURE_SCHEMA,
    hiddenSize: h, weightsSha256: modelDigest }, bytes, modelDigest);
  const affect = createAffectFeatureShadow({ vault: f.vault, run: f.run, identity: WHO, refs: [ref], weights,
    expectedSha256: modelDigest, clock: body?.time.read ?? f.mono.read,
    clockDomain: body?.config.expected.clockDomain ?? 'synthetic-cognitive-affect', maxFeatureAgeMs: 1000,
    ...(body === undefined ? {} : { body: { ...body.config, purpose: 'BODY_OBSERVATION_FOR_PRIVATE_AFFECT' as const } }) });
  const values = Array<number>(16).fill(0), mask = Array<boolean>(16).fill(false); values[8] = .8; mask[8] = true;
  assert.equal(affect.ingest({ schema: AFFECT_FEATURE_SCHEMA, channel: 'context', origin: 'external', private: false,
    refs: [ref], observedAtWallMs: f.wall.read(), values, mask }).status, 'accepted');
  if (body) assert.equal(affect.ingestBody().status, 'accepted');
  const smoother = createAffectOutputSmoother(affect), base = cognitive(counter); let reads = 0;
  t.after(() => { smoother.close(); affect.close(); });
  const config: CognitiveCycleConfig = { ...base, diagnostics: { maxBytes: 65536 }, decision: { ...base.decision,
    parameters: MODEL_ONLY_DECISION_POLICY, read() {
      reads++; const result = smoother.read(); assert.equal(result.status, 'available');
      if (result.status !== 'available') throw new Error('SYNTHETIC_AFFECT_UNAVAILABLE');
      return { modulation: result.modulation, initiative: false, source: { host: affect,
        modelDigest: result.modelDigest, stateGeneration: result.stateGeneration, asOfMonotonicMs: result.asOfMonotonicMs } };
    } } };
  return { affect, config, ref, reads: () => reads };
}

test('native AFFECT policy is read once per cycle and an unchanged source survives a later private THINK read', async t => {
  const f = native(t), policy = affectPolicyFixture(t, f), host = f.mount(policy.config, [policy.ref]);
  const selection = await f.enter();
  for (const [i, option] of ['SILENT', 'THINK', 'THINK'].entries()) {
    f.wall.advanceTo(100_000 + i); f.mono.advanceTo(1000 + i);
    f.script.answer(wire(option as DecisionOption, option === 'THINK' ? { THINK: { note: 'Synthetic AFFECT private derivative.' } } : {}));
    const result = await host.considerCognitive({ requestId: 'native-affect-' + i, selection });
    assert.equal(result.kind, 'SELECTED'); assert.equal(result.option, option); assert.equal(policy.reads(), i + 1);
  }
  assert.equal(f.script.calls.length, 4);
  const g = native(t), base = cognitive(); let callerChecks = 0;
  const unbound = g.mount({ ...base, decision: { ...base.decision, read: () => ({ modulation, initiative: false,
    source: { current() { callerChecks++; return true; }, timeCurrent() { callerChecks++; return true; } } as never }) } });
  const chosen = await g.enter();
  assert.equal((await unbound.considerCognitive({ requestId: 'caller-affect-validators', selection: chosen })).kind, 'UNKNOWN');
  assert.equal(callerChecks, 0); assert.equal(g.script.calls.length, 1);
});

test('native AFFECT expiry before send and during original raw work refuses selection without another policy read', async t => {
  const f = native(t), prepared = affectPolicyFixture(t, f, undefined, messages => {
    f.wall.advanceTo(101_000); return messages.length;
  });
  const host = f.mount(prepared.config, [prepared.ref]), selection = await f.enter();
  assert.equal((await host.considerCognitive({ requestId: 'affect-expired-at-compiler', selection })).kind, 'UNKNOWN');
  assert.equal(f.script.calls.length, 1); assert.equal(prepared.reads(), 1);
  for (const kind of ['feature', 'body'] as const) {
    const g = native(t), body = kind === 'body' ? cognitiveBodyFixture(t) : undefined;
    const policy = affectPolicyFixture(t, g, body), pendingHost = g.mount(policy.config, [policy.ref]), selected = await g.enter();
    const hold = g.script.hold(wire('SILENT')); t.after(() => hold.release());
    const pending = pendingHost.considerCognitive({ requestId: 'pending-affect-' + kind, selection: selected });
    await until(() => g.script.calls.length === 2);
    if (body) body.time.advanceTo(1100); else g.wall.advanceTo(101_000);
    hold.release(); const result = await pending;
    assert.equal(result.kind, 'UNKNOWN'); assert.equal(result.observation?.diagnostic?.decision, null);
    assert.equal(result.observation?.diagnostic?.publicOffer, null); assert.equal(policy.reads(), 1);
    assert.equal(g.script.calls.length, 2);
    assert.equal((await pendingHost.considerCognitive({ requestId: 'pending-affect-' + kind, selection: selected })).kind, 'NOT_STARTED');
  }
});

test('native AFFECT passive OUTPUT tail rejects expiry after authority and nonce preparation before TLS retention', async t => {
  const port = await freePort(), f = native(t, 1000, 'https://localhost:' + port);
  const policy = affectPolicyFixture(t, f), host = f.mount(policy.config, [policy.ref]);
  const server = createHttpsServer({ key: KEY, cert: CERT }, f.service.handler);
  await new Promise<void>(resolve => server.listen(port, '127.0.0.1', resolve));
  t.after(() => new Promise<void>(resolve => { server.closeAllConnections(); server.close(() => resolve()); }));
  const client = tlsClient(t, port), session = await login(client, () => f.service.owner.issuePairingCode());
  const stream = await client.events(session); await stream.next('READY');
  const selection = await f.enter();
  let fired = false;
  const update = Hash.prototype.update;
  t.mock.method(Hash.prototype, 'update', function(this: Hash, ...args: Parameters<typeof update>) {
    const result = Reflect.apply(update, this, args);
    // This is the original service's 32-byte base64url ACK nonce, prepared only after OUTPUT authority.
    // Hashing/retention/write remain the real original path; no synthetic offer result is injected.
    if (!fired && typeof args[0] === 'string' && /^[A-Za-z0-9_-]{43}$/u.test(args[0])) {
      fired = true; f.wall.advanceTo(101_000);
    }
    return result;
  });
  f.script.answer(wire('SPEAK', { SPEAK: { text: 'SYNTHETIC_EXPIRED_AFFECT_OUTPUT' } }));
  const result = await host.considerCognitive({ requestId: 'affect-output-tail', selection });
  assert.equal(fired, true); assert.equal(result.kind, 'UNKNOWN');
  assert.equal(result.observation?.diagnostic?.decision?.selection.selected?.option, 'SPEAK');
  assert.equal(result.observation?.diagnostic?.publicOffer?.delivery?.kind, 'NOT_SENT');
  assert.equal(policy.reads(), 1); assert.equal(f.script.calls.length, 2);
  assert.equal(stream.frames.filter(frame => frame.kind === 'PUBLIC_TEXT').length, 0);
});

test('supplied context is closed data and opt-in diagnostics leave exact compiled message bytes unchanged', t => {
  const f = native(t), context = suppliedContext();
  const sources: CognitiveNativeSources = { run: f.run, asOf: 100_000, refs: [], dependencyRefs: [], memories: [],
    current: () => true, timeCurrent: () => true, complete() { throw new Error('NO_RECALL_IN_CONTEXT_TEST'); } };
  const prepare = (config: CognitiveCycleConfig) => createCognitiveCycleRuntime(config).prepare({
    requestId: 'same-context', sources, protocolMessages: [{ role: 'system', content: 'Synthetic protocol.' }],
    currentInput: null, think: null, body: null, readMail: false, callsRemaining: 4 });
  const base = cognitive();
  assert.equal(JSON.stringify(prepare(base).messages), JSON.stringify(prepare({ ...base, diagnostics: { maxBytes: 65536 } }).messages));
  assert.equal(JSON.stringify(prepare({ ...base, evaluationContext: context }).messages),
    JSON.stringify(prepare({ ...base, evaluationContext: context, diagnostics: { maxBytes: 65536 } }).messages));
  for (const invalid of [{ ...context, gold: {} }, { ...context, privateContext: [{ kind: 'her_note', text: 'Private.', canary: 'LABEL' }] },
    { ...context, turns: [{ role: 'assistant', text: 'Draft.', said: 'Only.' }] },
    { ...context, state: { pending: [{ kind: 'promise', text_zh: 'Outdated schema.' }] } }]) {
    assert.throws(() => captureCognitiveCycleConfig({ ...base, evaluationContext: invalid as CognitiveEvaluationContext }));
  }
});

test('same native V4 call binds exact raw Promise diagnostics, ACT mask, supplied context and actual public offer', async t => {
  const root = tempRoot(), memory = admission(); provision(root); t.after(() => memory.close());
  t.diagnostic('RETAINED_SYNTHETIC_ROOT: ' + root);
  const final = wire('SPEAK', { SPEAK: { text: 'SYNTHETIC_DIAGNOSTIC_PUBLIC' }, ACT: { action: 'READ_MAIL', selectedId: 'unbound-mail' } });
  const bodies: string[] = [];
  const server = createServer((request, response) => {
    let body = ''; request.setEncoding('utf8'); request.on('data', part => { body += part; });
    request.on('end', () => { bodies.push(body); response.writeHead(200, { 'content-type': 'application/json' });
      response.end(JSON.stringify({ choices: [{ index: 0, finish_reason: 'stop', message: {
        role: 'assistant', content: bodies.length === 1 ? decision('ENTER') : final } }] })); });
  });
  await new Promise<void>(resolve => server.listen(0, '127.0.0.1', resolve));
  t.after(() => new Promise<void>(resolve => { server.closeAllConnections(); server.close(() => resolve()); }));
  const endpoint = 'http://127.0.0.1:' + (server.address() as AddressInfo).port + '/v1/chat/completions';
  const operator = createTextInstanceOperatorWithDiagnostics(operatorConfig(endpoint), { fetch: ((url, init) => {
    assert.equal(String(url), endpoint); return fetch(url, init);
  }) as typeof fetch });
  const port = await freePort(), { raw: unused, ...config } = configFor({ root, keys: generateKeySet(), memory,
    raw: scriptedRaw().raw, port, scopeId: null, mode: 'create' }); void unused;
  const context = suppliedContext(), counts: string[] = [], body = cognitiveBodyFixture(t);
  const instance = await operator.launch({ ...config, choice: { ...config.choice, disclosure: 'BOUND_ROUTE' }, bodyChoice: body.config,
    cognitiveCycle: { ...cognitive(messages => { counts.push(JSON.stringify(messages)); return messages.length; }),
    evaluationContext: context, diagnostics: { maxBytes: 131072 } } });
  t.after(() => instance.close());
  const client = tlsClient(t, port), session = await login(client, () => instance.issuePairingCode());
  const stream = await client.events(session), ready = await stream.next('READY');
  const selection = instance.select(emptySlots());
  assert.equal((await instance.consider({ requestId: 'enter', selection })).kind, 'DECIDED');
  await receive(client, session, 'SYNTHETIC_CURRENT_PARTNER_INPUT', 'live', ready);
  const result = await instance.considerCognitive({ requestId: 'diagnostic-cycle', selection });
  assert.equal(result.kind, 'SELECTED'); assert.equal(result.option, 'SPEAK'); assert.equal(bodies.length, 2);
  const diag = result.observation!.diagnostic!; assert.equal(diag.status, 'AVAILABLE');
  assert.equal(diag.rawBinding, 'BOUND'); assert.equal(diag.raw?.requestId, 'diagnostic-cycle');
  assert.equal(diag.raw?.actualBodyUtf8, bodies[1]); assert.equal(diag.rawFinal, final);
  assert.equal(diag.decision?.mask.ACT, false); assert.equal(diag.decision?.selection.effectiveMask.ACT, false);
  assert.deepEqual(diag.decision?.modulation, modulation); assert.equal(diag.decision?.initiative, false);
  assert.equal(diag.decision?.opportunityUtilities, null);
  assert.equal(diag.decision?.seed, createHash('sha256').update(JSON.stringify([11, diag.run, 'diagnostic-cycle'])).digest().readUInt32BE(0));
  assert.equal(diag.decision?.selection.selected?.option, 'SPEAK');
  assert.equal(diag.publicOffer?.text, 'SYNTHETIC_DIAGNOSTIC_PUBLIC');
  assert.equal(diag.publicOffer?.operationId, result.delivery?.kind === 'UNKNOWN' ? result.delivery.operationId : null);
  assert.equal(result.observation?.callsAfter! - result.observation?.callsBefore!, 1);
  assert.equal(result.observation?.totalTokens, null); assert.equal(result.observation?.outputTokens, null);
  const messages = JSON.parse(bodies[1]!).messages as Array<{ content: string }>;
  assert(counts.includes(JSON.stringify(messages)));
  const payloads = messages.map(message => { try { return JSON.parse(message.content); } catch { return null; } });
  assert.deepEqual(payloads.find(item => item?.purpose === 'supplied-evaluation-context').context, context);
  assert.deepEqual(payloads.find(item => item?.purpose === 'bounded-cognitive-cycle-context').history, []);
  const actualBody = JSON.parse(payloads.find(item => item?.purpose === 'bounded-cognitive-cycle-context').body.text);
  assert.equal(actualBody.raw, .42); assert.deepEqual(actualBody.binding, body.config.expected);
  assert.deepEqual(diag.context?.nativeBody, { status: 'AVAILABLE', observation: actualBody });
  assert.equal(instance.snapshot().live.lastCycle?.inputTaken, true);
  assert.equal(bodies[1]!.split('SYNTHETIC_CURRENT_PARTNER_INPUT').length - 1, 1);
  assert.match(diag.context!.evaluationContextSha256!, /^[a-f0-9]{64}$/);
});

test('native Body unknown is null, while captured expiry still fences a V4 send and THINK descendants', async t => {
  const unknown = cognitiveBodyFixture(t, true), f = native(t);
  const host = f.mount({ ...cognitive(), diagnostics: { maxBytes: 65536 } }, [], unknown.config);
  const selection = await f.enter(); f.script.answer(wire('SILENT'));
  const result = await host.considerCognitive({ requestId: 'unknown-body', selection });
  assert.equal(result.kind, 'SELECTED');
  assert.deepEqual(result.observation?.diagnostic?.context?.nativeBody, { status: 'UNAVAILABLE', reason: 'unknown-reading' });
  const messages = JSON.parse(f.script.calls.at(-1)!.messages) as Array<{ content: string }>;
  const compiled = messages.map(item => { try { return JSON.parse(item.content); } catch { return null; } })
    .find(item => item?.purpose === 'bounded-cognitive-cycle-context'); assert.equal(compiled.body, null);

  const expires = cognitiveBodyFixture(t), g = native(t); let expire = false;
  const gated = g.mount({ ...cognitive(messages => { if (expire) expires.time.advanceTo(1100); return messages.length; }),
    diagnostics: { maxBytes: 65536 } }, [], expires.config);
  const selected = await g.enter(); expire = true;
  assert.equal((await gated.considerCognitive({ requestId: 'body-expired-at-compiler', selection: selected })).kind, 'UNKNOWN');
  assert.equal(g.script.calls.length, 1);

  const noteBody = cognitiveBodyFixture(t), h = native(t), privateHost = h.mount(cognitive(), [], noteBody.config);
  const privateSelection = await h.enter();
  for (const requestId of ['body-note', 'consume-body-note']) {
    h.script.answer(wire('THINK', { THINK: { note: 'SYNTHETIC_PRIVATE_BODY_DERIVATIVE' } }));
    const thought = await privateHost.considerCognitive({ requestId, selection: privateSelection });
    assert.equal(thought.kind, 'SELECTED'); assert.equal(thought.option, 'THINK');
  }
  noteBody.time.advanceTo(1100); noteBody.publish(.2);
  assert.notEqual((await privateHost.considerCognitive({ requestId: 'expired-original-body-note', selection: privateSelection })).kind, 'SELECTED');
  assert.equal(h.script.calls.length, 3, 'a new Body sample must not extend a private derivative of the old capture');
});

test('supplied private context keeps original public mask and never issues a THINK capability', async t => {
  const f = native(t), context = { ...suppliedContext(), privateContext: [{ kind: 'her_note', text: 'SYNTHETIC_PRIVATE_CANARY' }] };
  const host = f.mount({ ...cognitive(), evaluationContext: context, diagnostics: { maxBytes: 65536 } });
  const selection = await f.enter(); f.script.answer(wire('SPEAK', { SPEAK: { text: 'SYNTHETIC_PRIVATE_CANARY' } }));
  const result = await host.considerCognitive({ requestId: 'private-supplied', selection });
  assert.equal(result.kind, 'SELECTED'); assert(result.option === 'REST' || result.option === 'SILENT');
  assert.equal(result.delivery, null); assert.equal(Object.hasOwn(result, 'note'), false);
  const diag = result.observation!.diagnostic!;
  assert.equal(diag.context?.requiresPrivateOutput, true); assert.equal(diag.decision?.mask.SPEAK, false);
  assert.equal(diag.decision?.mask.ASK, false); assert.equal(diag.decision?.mask.ACT, false); assert.equal(diag.publicOffer, null);
});

test('diagnostic budget failure preserves the actual cycle outcome, and early refusal keeps unobserved fields null', async t => {
  const f = native(t), host = f.mount({ ...cognitive(), diagnostics: { maxBytes: 1024 } });
  const early = await host.considerCognitive({ requestId: 'before-enter', selection: host.select(emptySlots()) });
  assert.equal(early.kind, 'NOT_STARTED'); assert.equal(early.observation?.diagnostic?.rawFinal, null);
  assert.equal(early.observation?.diagnostic?.decision, null); assert.equal(early.observation?.diagnostic?.rawBinding, 'NOT_ENTERED');
  const selection = await f.enter(); f.script.answer(wire('SILENT'));
  const result = await host.considerCognitive({ requestId: 'small-diagnostic', selection });
  assert.equal(result.kind, 'SELECTED'); assert.equal(result.option, 'SILENT'); assert.equal(f.script.calls.length, 2);
  assert.equal(result.observation?.diagnostic?.status, 'BUDGET_EXCEEDED');
  assert.equal(result.observation?.diagnostic?.rawFinal, null); assert.equal(result.observation?.diagnostic?.decision, null);
  assert(Buffer.byteLength(JSON.stringify(result.observation!.diagnostic)) <= 1024);
});

test('supplied evaluation context stays behind original full-grant currentness and malformed raw is not a decision', async t => {
  const f = native(t), ref = f.seed('evaluation-expiry', 'Synthetic source.', 100_100); let expire = false;
  const host = f.mount({ ...cognitive(messages => { if (expire) f.wall.advanceTo(100_100); return messages.length; }),
    evaluationContext: suppliedContext(), diagnostics: { maxBytes: 65536 } }, [ref]);
  const selection = await f.enter(); expire = true;
  const result = await host.considerCognitive({ requestId: 'eval-expiry', selection });
  assert.equal(result.kind, 'UNKNOWN'); assert.equal(f.script.calls.length, 1);
  assert.equal(result.observation?.diagnostic?.rawFinal, null); assert.equal(result.observation?.diagnostic?.decision, null);
  const g = native(t), second = g.mount({ ...cognitive(), diagnostics: { maxBytes: 65536 } }), selected = await g.enter();
  g.script.answer('MALFORMED_SYNTHETIC_V4');
  const invalid = await second.considerCognitive({ requestId: 'malformed', selection: selected });
  assert.equal(invalid.kind, 'UNKNOWN'); assert.equal(invalid.observation?.diagnostic?.rawFinal, 'MALFORMED_SYNTHETIC_V4');
  assert.equal(invalid.observation?.diagnostic?.decision, null); assert.equal(invalid.observation?.diagnostic?.publicOffer, null);
});
