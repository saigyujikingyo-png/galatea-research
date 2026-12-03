import { bindSyntheticTraceProducer } from './fixtures/trace-producer.ts';
import assert from 'node:assert/strict';
import childProcess from 'node:child_process';
import type { SpawnSyncOptionsWithStringEncoding } from 'node:child_process';
import { createHash } from 'node:crypto';
import { mkdirSync, mkdtempSync, readFileSync, readdirSync, writeFileSync } from 'node:fs';
import { syncBuiltinESMExports } from 'node:module';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import test from 'node:test';
import type { TestContext } from 'node:test';
import { generateKeySet } from '../src/anchored-codec.ts';
import type { AnchoredPublishedMemoryLiveDeliveryHost } from '../src/anchored-published-memory-live-choice-host.ts';
import { createCp1LocalBindings } from '../src/cp1-local-bindings.ts';
import type { Cp1LocalBindings, Cp1LocalBindingsConfig } from '../src/cp1-local-bindings.ts';
import { STUDENT_TARGET } from '../src/corpus-teacher-types.ts';
import { MODEL_ONLY_DECISION_POLICY } from '../src/cognitive-decision-policy.ts';
import { DECISION_OPTIONS } from '../src/cognitive-decision-codec.ts';
import type { DecisionOption } from '../src/cognitive-decision-codec.ts';
import type { DecisionV5 } from '../src/cognitive-effector-decision.ts';
import { captureCognitiveCycleConfig, createLocalCognitiveRecall } from '../src/cognitive-cycle-runtime.ts';
import type { CognitiveCycleConfig, CognitiveRecallConfig } from '../src/cognitive-cycle-runtime.ts';
import { createPerceptualDriver } from '../src/perceptual-driver.ts';
import { prepareNativeMemoryConceptQuery } from '../src/native-memory-concept.ts';
import type { NativeMemoryConceptConfig } from '../src/native-memory-concept.ts';
import type { RetrievalSnapshot } from '../src/retrieval-types.ts';
import type { CognitiveEmbeddingRequest } from '../src/cognitive-cycle-runtime.ts';
import type { RunTicket, SourceRef } from '../src/contracts.ts';
import { EDGE_IFACE } from '../src/edge-percept-contract.ts';
import type { FormationEncoderIdentity, FormationItem, MemoryFormationConfig } from '../src/memory-formation.ts';
import type { PerceptualMemoryCandidate, PerceptualMemoryFormationConfig } from '../src/perceptual-memory-formation.ts';
import { createRawTextHttpPortWithDiagnostics } from '../src/raw-text-http.ts';
import type { RawTextHttpConfig, RawTextMessage } from '../src/raw-text-http.ts';
import type { MemoryHybridPolicy, MemoryHybridPolicyV2 } from '../src/memory-hybrid-retrieval.ts';
import type { ConceptCalibration } from '../src/memory-concept-core.ts';
import type { WorkingStateSelection } from '../src/private-working-state.ts';

// The actual CP1 constructor owns the journal, vault, Store, native Self, PWS, Host and
// request serializer. Only model responses, embedding vectors and the tokenizer
// subprocess response are synthetic. No real tokenizer/model/device or quality claim.
const OLD = 'lookup silver', NEW = 'lookup revised silver';
const MODEL = 'synthetic-concept-native-v1';
const basis = (axis: number) => Array.from({ length: 384 }, (_, i) => Number(i === axis));
const vectorFor = (text: string) => basis(text === 'anchor memory' || text.includes('silver') ? 0 : text.includes('copper') ? 2 : 3);
const conceptCalibration: ConceptCalibration = { status: 'CALIBRATED_ON_DEV', embeddingRevision: MODEL, threshold: .9, minMargin: .1,
  devSamples: 2, devFamilies: 2, devDigest: 'd'.repeat(64), precision: 1, recall: 1, f1: 1 };
// Hand-specified synthetic oracle coefficients/calibration, never a trained or qualified production artifact.
function policy(version: 1 | 2): MemoryHybridPolicy | MemoryHybridPolicyV2 {
  const coefficients = Array(version === 1 ? 10 : 20).fill(0); coefficients[1] = 2; coefficients[2] = -.1;
  if (version === 2) coefficients[10] = 10;
  const calibration = { status: 'QUALIFIED' as const, minimumTopScore: 0, minimumGap: 0, counts: null };
  const common = { coefficients, centers: Array(coefficients.length - 1).fill(0), scales: Array(coefficients.length - 1).fill(1),
    calibration: { lexical: calibration, dense: calibration, hybrid: calibration } };
  return version === 1 ? { ...common, version: 1, featureSchema: 'memory-hybrid-bm25-dense-metadata-v1' }
    : { ...common, version: 2, featureSchema: 'memory-hybrid-bm25-dense-metadata-query-signals-v2', poolKind: 'native-4' };
}
const VECTOR = Array.from({ length: 384 }, (_, i) => Number(i === 0));
const ENCODER: FormationEncoderIdentity = { modelId: 'intfloat/multilingual-e5-small',
  revision: '614241f622f53c4eeff9890bdc4f31cfecc418b3', manifestSha256: 'a'.repeat(64), workerSha256: 'b'.repeat(64),
  dimension: 384, maxLength: 512, queryPrefix: 'query: ', passagePrefix: 'passage: ', pooling: 'ATTENTION_MASK_MEAN', normalization: 'L2' };
const PERMISSIONS = { transientRawText: true, publish: true, invalidate: true, recall: true };
const sha = (s: string) => createHash('sha256').update(s).digest('hex');
const citation = (ref: SourceRef) => 'ref-' + sha(JSON.stringify([ref.id, ref.revision]));
const wire = (option: DecisionOption, payloads: DecisionV5['payloads'] = {}) => JSON.stringify({ version: 5,
  z: Object.fromEntries(DECISION_OPTIONS.map(o => [o, o === option ? 4 : -4])), payloads });
function fixtureText(value: unknown): string {
  assert.ok(typeof value === 'string', 'Expected a text-only fixture message.');
  return value;
}

type WireRequest = { messages: RawTextMessage[] };
function context(request: WireRequest): { memory: Array<{ id: string; text: string; citations: string[] }> } {
  for (const message of request.messages) {
    const content = fixtureText(message.content);
    try { const parsed = JSON.parse(content); if (parsed.purpose === 'bounded-cognitive-cycle-context') return parsed; }
    catch { /* The system instruction is ordinary text. */ }
  }
  throw new Error('ACTUAL_CONTEXT_NOT_FOUND');
}
function fixture(t: TestContext, strategy: 'v1' | 'concept' | 'uncalibrated' = 'concept',
  changeRecall?: (recall: CognitiveRecallConfig) => CognitiveRecallConfig) {
  const root = mkdtempSync(join(tmpdir(), 'cp1-memory-concept-')), runDirectory = join(root, 'run');
  writeFileSync(join(root, 'INDEX.json'), JSON.stringify({ synthetic: true, retain: true, scope: 'actual CP1 concept-query Qv2' }) + '\n');
  mkdirSync(runDirectory); t.diagnostic('retained synthetic fixture: ' + root);
  const hostWires: WireRequest[] = [], formationWires: WireRequest[] = [], counted: RawTextMessage[][] = [], embedded: CognitiveEmbeddingRequest[] = [];
  let formationItems: unknown[] = [], answer = wire('SILENT'), sends = 0, operation = 0, session = 0, seq = 0, historyIndex = -1;
  const reply = (content: string) => new Response(JSON.stringify({ choices: [{ index: 0, finish_reason: 'stop',
    message: { role: 'assistant', content } }] }), { headers: { 'content-type': 'application/json' } });
  const rawConfig: RawTextHttpConfig = { endpoint: 'https://synthetic-formation.invalid/v1/chat/completions',
    protocol: 'openai-chat-completions', model: 'synthetic-formation', maxTokens: 4096 };
  const formationRaw = createRawTextHttpPortWithDiagnostics(rawConfig, { fetch: async (_url, init) => {
    const body = JSON.parse(init!.body as string) as WireRequest; formationWires.push(body);
    const request = JSON.parse(fixtureText(body.messages[1]!.content));
    return reply(JSON.stringify(request.pageId === undefined
      ? { version: 1, dialogueId: request.dialogue.dialogueId, items: formationItems }
      : { version: 1, dialogueId: request.dialogue.dialogueId, pageId: request.pageId, relations: [] }));
  } });
  const formation: MemoryFormationConfig = { rawText: formationRaw.port, rawConfig, encoder: ENCODER,
    bank: { sourceSha256: 'c'.repeat(64), records: [], encoder: ENCODER, embeddings: [] },
    embedding: { async encode() { return { query: VECTOR, candidates: [] }; } },
    budget: { contextTokens: 16384, countPromptTokens: () => 100 }, validateBeforeSend: () => true,
    semanticMode: 'subject-relation-v1', structuredOutput: 'json-schema-v1' };
  const encode = async (request: CognitiveEmbeddingRequest) => {
    assert.equal(request.validateBeforeSend(), true); embedded.push(request);
    return { query: VECTOR, candidates: request.candidates.map(c => ({ ref: c.ref, embedding: vectorFor(c.text) })) };
  };
  const commonRecall = { scope: 'native-4' as const, modelId: MODEL, limit: 1, encode };
  const memoryConfig: NonNullable<Cp1LocalBindingsConfig['perceptualMemory']> = { formation, bindTraceProducer: bindSyntheticTraceProducer, permissions: PERMISSIONS, recall: strategy === 'v1'
    ? { ...commonRecall, policy: policy(1) as MemoryHybridPolicy }
    : { ...commonRecall, strategy: 'concept-q-v2', policy: policy(2) as MemoryHybridPolicyV2,
      concept: { namespace: 'synthetic-cp1', calibration: strategy === 'uncalibrated' ? null : conceptCalibration,
        forgetHalfLifeMs: 86400000, steps: 3, damping: .6, associationWeight: .5 } } };
  let config: Cp1LocalBindingsConfig = { mode: 'create', run: null, runDirectory,
    authority: { mode: 'create', directory: join(root, 'authority'), authorityId: 'synthetic-authority', custodyDomain: 'synthetic-custody' },
    vault: { vaultId: 'synthetic-vault', identity: 'synthetic-instance', storageDomain: 'synthetic-storage', keys: generateKeySet(), maxCalls: 16, schemaVersion: 3 },
    identity: { tenantId: 'synthetic', subjectId: 'subject', personaId: 'cp1-memory', relationshipId: 'test' },
    contact: { publicOrigin: 'https://synthetic.invalid', routeLease: 'synthetic-route',
      sender: { id: 'sender', displayName: 'Synthetic' }, channel: { id: 'channel', displayName: 'Synthetic' } },
    perception: { journalId: 'synthetic-journal', body: { body_id: 'body', label: 'Synthetic' } }, disclosure: 'BOUND_ROUTE',
    expectedModel: { repository: STUDENT_TARGET.repo, revision: STUDENT_TARGET.revision },
    http: { endpoint: 'https://synthetic-host.invalid/v1/chat/completions', protocol: 'openai-chat-completions', model: 'synthetic-host',
      maxRequestBytes: 32768, maxTokens: 2048, requestRecipe: { kind: 'nemotron-3.5-vllm-text-v1', thinking: 'off', temperature: .6, topP: .95 } },
    tokenizer: { pythonPath: join(root, 'SYNTHETIC_COUNTER_RESPONSE_ONLY'), assetRoot: join(root, 'NO_TOKENIZER_ASSETS'),
      runtime: { python: 'synthetic', tokenizers: 'synthetic', jinja2: 'synthetic', markupsafe: 'synthetic' } },
    memory: { minimumAvailableBytes: 1024, maxSampleAgeMs: 1000 }, limits: { total: 16, hourly: 16, daily: 16 }, timeoutMs: 5000, maxInputTokens: 8192,
    observationVersion: 'V2', decision: { parameters: { ...MODEL_ONLY_DECISION_POLICY, selection: 'top' }, seed: 11, initiative: false,
      modulation: { explorationTemperature: .5, proactiveThreshold: .5, restBias: .5, verbosity: .5, riskAversion: .5 } },
    perceptualMemory: { ...memoryConfig, recall: changeRecall?.(memoryConfig.recall) ?? memoryConfig.recall } };
  const counter = t.mock.method(childProcess, 'spawnSync', ((command: string, args: readonly string[], options: SpawnSyncOptionsWithStringEncoding) => {
    assert.equal(command, config.tokenizer.pythonPath); assert.deepEqual(args.slice(0, 3), ['-I', '-B', '-c']);
    const input = JSON.parse(options.input as string); assert.equal(input.messagesSha256, sha(JSON.stringify(input.messages)));
    counted.push(input.messages);
    const stdout = JSON.stringify({ tokens: input.messages.length, messagesSha256: input.messagesSha256 });
    return { pid: 0, output: [null, stdout, ''], stdout, stderr: '', status: 0, signal: null };
  }) as typeof childProcess.spawnSync);
  syncBuiltinESMExports();
  const originalFetch = globalThis.fetch;
  globalThis.fetch = async (url, init) => {
    assert.equal(String(url), config.http.endpoint); hostWires.push(JSON.parse(init!.body as string)); return reply(answer);
  };
  let bindings: Cp1LocalBindings, observationPath = '';
  function open() {
    const before = new Set(readdirSync(runDirectory));
    bindings = createCp1LocalBindings(config, { send() { sends++; return 'not_sent'; } });
    observationPath = join(runDirectory, readdirSync(runDirectory).find(name => name.startsWith('cp1-observations-') && !before.has(name))!);
    session++; seq = 1;
    assert.equal(bindings.perception.receive({ iface: EDGE_IFACE, kind: 'link_echo', body_id: 'body', session: 'session-' + session,
      seq, nonce: bindings.perception.probe().nonce, clocks: { edge: 100 } }).outcome, 'ADMITTED');
  }
  t.after(async () => { try { await bindings?.close(); } finally { globalThis.fetch = originalFetch; counter.mock.restore(); syncBuiltinESMExports(); } });
  open();
  function records() { return readFileSync(observationPath, 'utf8').trim().split('\n').map(line => JSON.parse(line)); }
  async function reopen() {
    const priorRun = records().find(row => row.phase === 'START').run as RunTicket;
    await bindings.close(); config = { ...config, mode: 'open', run: priorRun, authority: { ...config.authority, mode: 'open' } }; open();
    assert(records().find(row => row.phase === 'START').run.runtimeEpoch > priorRun.runtimeEpoch);
  }
  function heard(content = '甲在蓝屋', receive = (record: unknown) => bindings.perception.receive(record)) {
    seq++; historyIndex++;
    assert.equal(receive({ iface: EDGE_IFACE, kind: 'observed', sense: 'mic', body_id: 'body', session: 'session-' + session, seq,
      artifact: { asr: 'synthetic-asr' }, label_ns: 'synthetic', calib: { asr: null }, t_start: 99, t_end: 100,
      clock: 'edge', clock_unc: 0, valid_until: null, stage: 'final', segment: seq, content, confidence: .8,
      alternatives: [], lang: 'zh', affect_other: null, events: [], track_id: null, speaker_hyp: null,
      addressed: { value: 'to_her', confidence: .9 }, retain: 'text', self_output: false, raw_ref: null }).outcome, 'ADMITTED');
  }
  function formInput(targetSourceRefs: readonly SourceRef[] = []) { return { historyIndex, requestId: 'form-' + historyIndex,
    language: 'zh' as const, date: new Date().toISOString().slice(0, 10), targetSourceRefs, signal: new AbortController().signal }; }
  async function formMany(statements: readonly string[], op: FormationItem['op'] = 'assert', targets: readonly SourceRef[] = []) {
    heard(statements.join('；'));
    formationItems = statements.map((statement, id) => ({ id, op, kind: 'fact', statement, validFrom: formInput().date, validTo: null,
      evidence: [{ turn: 0, quote: statement }], targets: [], semantics: { subject: { text: 'subject-' + id, kind: 'named' }, relation: statement,
        value: { kind: 'text', text: statement, unit: null }, polarity: 'positive', modality: 'asserted' } }));
    const result = await bindings.perceptualMemory!.form(formInput(targets));
    assert.equal(result.status, 'FORMED_NOT_PUBLISHED'); return result as PerceptualMemoryCandidate;
  }
  function approve(candidate: PerceptualMemoryCandidate, invalidations: readonly { itemId: number; sourceRef: SourceRef }[] = [], itemIds: readonly number[] = candidate.memories.map(item => item.itemId)) {
    const result = bindings.perceptualMemory!.approve({ candidateSha256: candidate.candidateSha256, itemIds, invalidations });
    assert('results' in result); return result;
  }
  const roles = ['goal', 'adoptedConclusion', 'openQuestion', 'nextStep'] as const;
  const bindInput = (candidate: PerceptualMemoryCandidate) => ({ record: candidate.record, itemRoles: candidate.memories.map((item, i) => ({ itemId: item.itemId, role: roles[i]! })) });
  const bind = (candidate: PerceptualMemoryCandidate) => bindings.perceptualMemory!.bind(bindInput(candidate));
  async function call(option: DecisionOption = 'SILENT', payloads: DecisionV5['payloads'] = {}, selection?: WorkingStateSelection) {
    answer = wire(option, payloads);
    const result = await bindings.host.considerCognitive({ requestId: 'cp1-memory-' + ++operation, selection: selection ?? bindings.select() });
    const native = bindings.host as AnchoredPublishedMemoryLiveDeliveryHost;
    for (let i = 0; i < 100 && native.snapshot().actualPending; i++) await new Promise<void>(resolve => setImmediate(resolve));
    assert.equal(native.snapshot().actualPending, false); return result;
  }
  return { root, get bindings() { return bindings; }, hostWires, formationWires, counted, embedded, formMany, approve, bind, select: () => bindings.select(), bindInput, heard, formInput, call, reopen,
    respond(option: DecisionOption, payloads: DecisionV5['payloads'] = {}) { answer = wire(option, payloads); },
    get recall() { return memoryConfig.recall; }, get sends() { return sends; }, records };
}
async function populate(f: ReturnType<typeof fixture>) {
  const candidate = await f.formMany(['lookup copper', 'anchor memory', OLD, 'unrelated noise']);
  assert.throws(() => f.bind(candidate), /NOT_PUBLISHED/);
  const receipt = f.approve(candidate); assert.equal(receipt.results.length, 4);
  const bound = f.bind(candidate), refs = receipt.results.map(item => item.ref);
  assert.deepEqual(bound.refs, refs);
  return { refs, candidate, receipt };
}
async function consume(f: ReturnType<typeof fixture>) {
  const recalled = await f.call('RECALL', { RECALL: { query: 'lookup' } });
  assert.equal(recalled.kind === 'SELECTED' && recalled.option, 'RECALL');
  assert.deepEqual(context(f.hostWires.at(-1)!).memory, []);
  assert.equal((await f.call()).kind, 'SELECTED');
  return context(f.hostWires.at(-1)!).memory;
}

test('actual CP1 concept Qv2 consumes the whole native four and changes the next request through the original bindings.select', async t => {
  const f = fixture(t), data = await populate(f);
  const memory = await consume(f);
  assert(data.candidate.memories.every(item => item.trace.qualification === 'MODEL_CLAIMS_NOT_VERIFIED'));
  assert.deepEqual(memory.map(({ id, text, citations }) => ({ id, text, citations })),
    [{ id: citation(data.refs[2]!), text: OLD, citations: [citation(data.refs[2]!)] }]);
  assert.equal(f.embedded.length, 1);
  assert.deepEqual(f.embedded[0]!.candidates.map(item => item.ref), data.refs);
  assert(f.counted.some(messages => JSON.stringify(messages) === JSON.stringify(f.hostWires.at(-1)!.messages)));
  assert.equal(f.sends, 0);
  writeFileSync(join(f.root, 'actual-cp1-requests.json'), JSON.stringify(f.hostWires, null, 2) + '\n');
});

for (const strategy of ['v1', 'uncalibrated'] as const) test('actual CP1 ' + strategy + ' retains the original decoy ranking without known concept association', async t => {
  const f = fixture(t, strategy), data = await populate(f), memory = await consume(f);
  assert.deepEqual(memory.map(({ id, text, citations }) => ({ id, text, citations })),
    [{ id: citation(data.refs[0]!), text: 'lookup copper', citations: [citation(data.refs[0]!)] }]);
  assert.equal(f.embedded.length, 1); assert.equal(f.embedded[0]!.candidates.length, 4); assert.equal(f.sends, 0);
});

test('actual CP1 concept recall respects correction and withdrawal fences and fresh explicit bindings', async t => {
  const f = fixture(t), data = await populate(f); await consume(f);
  const stale = f.select(), corrected = await f.formMany(['lookup copper', 'anchor memory', NEW, 'unrelated noise'], 'correct', [data.receipt.sourceRef]);
  const replacement = f.approve(corrected, [{ itemId: 0, sourceRef: data.receipt.sourceRef }]);
  assert.throws(() => f.select(), /STALE_RUN/);
  const before = f.hostWires.length; assert.notEqual((await f.call('SILENT', {}, stale)).kind, 'SELECTED'); assert.equal(f.hostWires.length, before);
  await f.reopen(); assert.throws(() => f.bind(data.candidate), /REVOKED/);
  assert.equal((await f.call()).kind, 'SELECTED'); assert.deepEqual(context(f.hostWires.at(-1)!).memory, []);
  f.bind(corrected); const updated = await consume(f);
  assert.deepEqual(updated.map(({ id, text, citations }) => ({ id, text, citations })),
    [{ id: citation(replacement.results[2]!.ref), text: NEW, citations: [citation(replacement.results[2]!.ref)] }]);
  const held = f.select(), withdrawal = await f.formMany(['Withdraw the synthetic report'], 'withdraw', [replacement.sourceRef]);
  f.approve(withdrawal, [{ itemId: 0, sourceRef: replacement.sourceRef }], []);
  const count = f.hostWires.length; assert.notEqual((await f.call('SILENT', {}, held)).kind, 'SELECTED'); assert.equal(f.hostWires.length, count);
  await f.reopen(); assert.throws(() => f.bind(corrected), /REVOKED/); assert.throws(() => f.bind(data.candidate), /REVOKED/);
  assert.equal(f.sends, 0);
});

test('the unchanged perceptual driver uses CP1 select, actual RECALL and the next actual N request', async t => {
  const f = fixture(t), data = await populate(f), results: unknown[] = [], errors: unknown[] = [];
  const driver = createPerceptualDriver(f.bindings, { onResult: (_id, result) => results.push(result), onError: error => errors.push(error) });
  t.after(() => driver.close());
  f.respond('RECALL', { RECALL: { query: 'lookup' } }); f.heard('Which lookup memory is relevant?', driver.receive); await driver.idle();
  assert.equal(results.length, 1); assert.deepEqual(errors, []); assert.equal(f.embedded.length, 1);
  assert.deepEqual(context(f.hostWires.at(-1)!).memory, []);
  f.respond('SILENT'); f.heard('Continue with that memory.', driver.receive); await driver.idle();
  assert.equal(results.length, 2); assert.deepEqual(errors, []); assert.equal(f.hostWires.length, 2);
  assert.deepEqual(context(f.hostWires[1]!).memory.map(({ id, text, citations }) => ({ id, text, citations })),
    [{ id: citation(data.refs[2]!), text: OLD, citations: [citation(data.refs[2]!)] }]);
  assert.equal(f.sends, 0);
});

for (const [name, change] of [
  ['model revision', (r: CognitiveRecallConfig) => ({ ...r, modelId: MODEL + '-different' })],
  ['Q version', (r: CognitiveRecallConfig) => ({ ...r, policy: policy(1) })],
  ['Q pool', (r: CognitiveRecallConfig) => ({ ...r, policy: { ...r.policy, poolKind: 'full-2000' } })],
  ['unsupported strategy', (r: CognitiveRecallConfig) => ({ ...r, strategy: 'unknown' })],
] as const) test('actual CP1 rejects mismatched ' + name + ' before model work', t => {
  assert.throws(() => fixture(t, 'concept', change as (recall: CognitiveRecallConfig) => CognitiveRecallConfig),
    /NATIVE_MEMORY_CONCEPT_BINDING|COGNITIVE_CYCLE_UNAVAILABLE/);
});

function syntheticProjection(count = 3) {
  const refs = ['decoy', 'seed', 'target', 'zz-same-root-target'].slice(0, count).map(id => ({ id, revision: 1 }));
  const selected = refs.map((ref, i) => {
    const root = { id: i === 0 ? 'unrelated-event' : 'shared-event', revision: 1 };
    return { memory: { ...ref, scopeId: 'scope', generation: 0, consentRevision: 0, kind: 'claim' as const, basis: 'observation' as const,
      statement: i === 0 ? 'lookup copper' : i === 1 ? 'anchor memory' : 'lookup silver',
      sourceRefs: [root], recordedAt: 2, validFrom: 1, validTo: 20 }, rootEventRefs: [root] };
  });
  const snapshot: RetrievalSnapshot = { version: 1, authority: { id: 'scope', generation: 0, consentRevision: 0, runtimeEpoch: 1 },
    asOf: 10, selected, counts: { selected: count, nodes: count + 2, edges: count, bytes: 100 } };
  const config: NativeMemoryConceptConfig = { namespace: 'synthetic-projection', calibration: conceptCalibration,
    forgetHalfLifeMs: 1000, steps: 3, damping: .6, associationWeight: .5 };
  const embeddings = refs.map((ref, i) => ({ ref, embedding: basis(i === 0 ? 2 : i === 1 ? 0 : 1) }));
  return { modelId: MODEL, config, snapshot, query: { text: 'lookup', embedding: VECTOR, limit: 4, asOfMs: 10 }, embeddings };
}

test('native projection preserves exact source families, publication time and full pool without making model claims into facts', () => {
  const input = syntheticProjection(), before = structuredClone(input), original = prepareNativeMemoryConceptQuery(input);
  const duplicated = prepareNativeMemoryConceptQuery(syntheticProjection(4));
  assert.equal(original.index.size, 3); assert.equal(duplicated.index.size, 4);
  const target = (value: typeof original) => value.snapshot.concepts.find(node => node.members.some(m => m.ref.id === 'target'))!;
  assert.equal(target(original).rootSupport, 1); assert.equal(target(duplicated).rootSupport, 1);
  assert.deepEqual(original.snapshot.edges, duplicated.snapshot.edges);
  const signal = (value: typeof original) => value.query.signals!.find(row => row.ref.id === 'target')!.conceptAssociation;
  assert(signal(original)! > 0); assert.equal(signal(original), signal(duplicated));
  assert.deepEqual(target(original).members[0]!.rootEventRefs, [{ id: 'shared-event', revision: 1 }]);
  assert.equal(target(original).members[0]!.observedAt, 2);
  assert(original.snapshot.concepts.every(node => node.conflicts.length === 0)); assert.deepEqual(input, before);
});

test('native projection leaves uncalibrated or absent-seed association unknown and never borrows an excluded seed', () => {
  const input = syntheticProjection();
  const unknown = prepareNativeMemoryConceptQuery({ ...input, config: { ...input.config, calibration: null } });
  assert(unknown.query.signals!.every(row => row.conceptAssociation === null));
  const selected = input.snapshot.selected.filter(item => item.memory.id !== 'seed');
  const narrowed = prepareNativeMemoryConceptQuery({ ...input, snapshot: { ...input.snapshot, selected, counts: { ...input.snapshot.counts, selected: selected.length } },
    embeddings: input.embeddings.filter(item => item.ref.id !== 'seed') });
  assert.equal(narrowed.index.size, 2); assert.equal(narrowed.concept.seedConceptId, null);
  assert(narrowed.query.signals!.every(row => row.conceptAssociation === null));
});

test('native projection refuses out-of-pool, reordered, duplicate, rootless, future or mismatched-clock source bindings', () => {
  const input = syntheticProjection();
  assert.throws(() => prepareNativeMemoryConceptQuery({ ...input, embeddings: [...input.embeddings].reverse() }), /NATIVE_MEMORY_CONCEPT_BINDING/);
  assert.throws(() => prepareNativeMemoryConceptQuery({ ...input, embeddings: input.embeddings.slice(1) }), /NATIVE_MEMORY_CONCEPT_BINDING/);
  assert.throws(() => prepareNativeMemoryConceptQuery({ ...input, embeddings: input.embeddings.map((row, i) => i ? row : { ...row, ref: { id: 'outside', revision: 1 } }) }), /NATIVE_MEMORY_CONCEPT_BINDING/);
  assert.throws(() => prepareNativeMemoryConceptQuery({ ...input, snapshot: { ...input.snapshot, asOf: 11 } }), /NATIVE_MEMORY_CONCEPT_BINDING/);
  for (const replacement of [input.snapshot.selected[1]!, { ...input.snapshot.selected[0]!, rootEventRefs: [] },
    { ...input.snapshot.selected[0]!, memory: { ...input.snapshot.selected[0]!.memory, recordedAt: 11 } }]) {
    assert.throws(() => prepareNativeMemoryConceptQuery({ ...input,
      snapshot: { ...input.snapshot, selected: [replacement, ...input.snapshot.selected.slice(1)] } }), /NATIVE_MEMORY_CONCEPT_BINDING/);
  }
  const fourth = syntheticProjection(4);
  assert.throws(() => prepareNativeMemoryConceptQuery({ ...fourth, snapshot: { ...fourth.snapshot, selected: [...fourth.snapshot.selected, fourth.snapshot.selected[0]!] },
    embeddings: [...fourth.embeddings, fourth.embeddings[0]!] }), /NATIVE_MEMORY_CONCEPT_BINDING/);
});

test('default recall capture keeps the exact v1 data and does not introduce a strategy or concept field', () => {
  const recall: CognitiveRecallConfig = { scope: 'native-4', modelId: MODEL, limit: 1, policy: policy(1) as MemoryHybridPolicy,
    async encode() { throw new Error('NOT_CALLED'); } };
  const config: CognitiveCycleConfig = { context: { strategy: 'structured', maxInputTokens: 8192, maxMessageBytes: 20000,
      tokenizerId: 'synthetic', countMessages: () => 1 }, self: () => { throw new Error('NOT_CALLED'); },
    decision: { parameters: MODEL_ONLY_DECISION_POLICY, seed: 1, read: () => ({ initiative: false,
      modulation: { explorationTemperature: .5, proactiveThreshold: .5, restBias: .5, verbosity: .5, riskAversion: .5 } }) }, recall };
  const copied = captureCognitiveCycleConfig(config).recall!;
  assert.deepEqual(copied, recall); assert.equal(JSON.stringify(copied), JSON.stringify(recall));
  assert.equal(Object.hasOwn(copied, 'strategy'), false); assert.equal(Object.hasOwn(copied, 'concept'), false);
});

test('the local Qv2 factory rejects extra strategy fields before any local asset or process access', () => {
  const concept = syntheticProjection().config;
  for (const extra of [{ modelId: MODEL }, { encode: () => { throw new Error('NOT_CALLED'); } }, { policy: policy(1) }]) {
    assert.throws(() => createLocalCognitiveRecall({} as never, policy(2) as MemoryHybridPolicyV2, 4,
      { strategy: 'concept-q-v2', concept, ...extra } as never), /COGNITIVE_CYCLE_UNAVAILABLE/);
  }
});
