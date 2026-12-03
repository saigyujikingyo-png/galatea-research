import { bindSyntheticTraceProducer } from './fixtures/trace-producer.ts';
import assert from 'node:assert/strict';
import childProcess from 'node:child_process';
import type { SpawnSyncOptionsWithStringEncoding } from 'node:child_process';
import { createHash } from 'node:crypto';
import { existsSync, mkdirSync, mkdtempSync, readFileSync, readdirSync, writeFileSync } from 'node:fs';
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
import { createPerceptualDriver } from '../src/perceptual-driver.ts';
import { readPerceptualMemoryInput } from '../src/perceptual-cycle.ts';
import { buildCognitiveTaskContext } from '../src/cognitive-task-context.ts';
import type { CognitiveEmbeddingRequest } from '../src/cognitive-cycle-runtime.ts';
import type { RunTicket, SourceRef } from '../src/contracts.ts';
import { EDGE_IFACE } from '../src/edge-percept-contract.ts';
import type { FormationEncoderIdentity, FormationItem, MemoryFormationConfig } from '../src/memory-formation.ts';
import type { PerceptualMemoryCandidate } from '../src/perceptual-memory-formation.ts';
import { createRawTextHttpPortWithDiagnostics } from '../src/raw-text-http.ts';
import type { RawTextHttpConfig, RawTextMessage } from '../src/raw-text-http.ts';
import type { MemoryHybridPolicy, MemoryHybridPolicyV2 } from '../src/memory-hybrid-retrieval.ts';
import type { ConceptCalibration } from '../src/memory-concept-core.ts';
import type { WorkingStateSelection } from '../src/private-working-state.ts';
import { createNativeCognitiveSelf } from '../src/native-cognitive-self.ts';
import { SceneAuthorityService } from '../src/scene-authority.ts';
import type { SceneCatalog, ScenePacket } from '../src/scene.ts';
import type { CognitiveSelfFactoryInput, CognitiveSelfSnapshot } from '../src/cognitive-cycle-runtime.ts';
import { fitMemoryConfidence } from '../src/memory-confidence-core.ts';
import { fitCurrentRawEffort } from '../src/cognitive-effort-core.ts';
import type { EffectorCommand } from '../src/edge-percept-contract.ts';
import type { CognitiveCycleResult } from '../src/live-choice-host.ts';
import { MEMORY_SELF_STUDY, frozenStudyCases, frozenStudyRecipe, makeTaskCase, buildStudyCorrection, runMemorySelfCase, confidenceRow, collectRawEffortPairs, fitMemorySelfModels, scoreTask, compareStudy } from '../research/memory-self-loop/experiment.ts';

// The actual CP1 constructor owns the journal, vault, Store, native Self, PWS, Host and
// request serializer. Only model responses, embedding vectors and the tokenizer
// subprocess response are synthetic. No real tokenizer/model/device or quality claim.
const OLD = 'lookup silver', NEW = 'lookup revised silver';
const MODEL = 'synthetic-concept-native-v1';
const basis = (axis: number) => Array.from({ length: 384 }, (_, i) => Number(i === axis));
const vectorFor = (text: string) => basis(text === 'anchor memory' || text.includes('silver') || text.includes('dispatch bay') ? 0 : text.includes('copper') ? 2 : 3);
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

const TASK_ATTRIBUTE = { namespace: 'synthetic-task', id: 'previous-task-outcome', revision: 1 };
function taskScene(input: CognitiveSelfFactoryInput, memoryRef: SourceRef, value: 'completed' | 'failed', origin: 'observation' | 'inference') {
  const store = input.vault.store, scope = store.scope(input.run.id);
  const epoch = { id: scope.id, generation: scope.generation, consentRevision: scope.consentRevision };
  const roots = store.sceneSourceSnapshot(epoch, [memoryRef]).roots;
  const catalog: SceneCatalog = { version: 2, concepts: [{ ref: TASK_ATTRIBUTE, kind: 'attribute', definition: 'Outcome of a previous controlled task, not a current answer or identity.',
    labels: [{ language: 'en', text: 'Previous task outcome' }], status: 'active' }], mappingProfiles: [], prototypes: [],
    declaredSources: roots.map(root => ({ ref: root.ref, scopeRef: scope.id,
      epoch: { generation: scope.generation, consentRevision: scope.consentRevision }, kind: 'observation' })) };
  const refs = roots.map(root => root.ref), at = store.retrievalSnapshotForRun(input.run, [memoryRef]).asOf;
  const packet: ScenePacket = { version: 2, ref: { id: 'controlled-task-feedback', revision: 1 }, scopeRef: scope.id,
    epoch: { generation: scope.generation, consentRevision: scope.consentRevision },
    occurredAt: at, recordedAt: at, applicability: { from: null, to: null }, sourceRefs: refs, tracks: [],
    objects: [{ id: 'task-self', typeClaim: { id: 'type', revision: 1 }, trackRef: null, identityClaim: null,
      attributeClaims: [{ id: 'outcome', revision: 1 }] }],
    claims: [{ id: 'type', revision: 1, kind: 'classification', subject: 'task-self', predicate: null,
      value: { kind: 'unknown', reason: 'not_observed' }, origin: 'observation', verification: 'not_verified', sourceRefs: refs, occurredAt: at },
    { id: 'outcome', revision: 1, kind: 'attribute', subject: 'task-self', predicate: TASK_ATTRIBUTE,
      value: { kind: 'text', text: value }, origin, verification: 'not_verified', sourceRefs: refs, occurredAt: at }],
    relations: [], anchors: [], geometry: { kind: 'unknown' }, residuals: [] };
  const service = new SceneAuthorityService(store);
  const binding = service.bind({ epoch, publishedRefs: [memoryRef], catalogJson: JSON.stringify(catalog) });
  service.stage(binding, JSON.stringify(packet)); return { service, binding };
}
function fittedSyntheticEffort() {
  const observation = { scope: 'native-4' as const, supportScore: .8, margin: .2, disagreement: 0, coverage: null, sourceFreshness: null, hasEligibleHit: true };
  const confidence = fitMemoryConfidence([0, 1].map(relevant => ({ familyId: 'confidence-' + relevant, language: 'en' as const,
    observation: { ...observation, supportScore: relevant }, relevant: relevant as 0 | 1 })),
  { scope: 'native-4', iterations: 20, learningRate: .05, l2: .01 });
  const baseline = { model: 'synthetic-host', maxTokens: 2048, requestRecipe: { kind: 'nemotron-3.5-vllm-text-v1' as const, thinking: 'off' as const, temperature: .6, topP: .95 } };
  const arms = [{ id: 'compact', maxTokens: 64, thinking: 'off' as const }];
  const pairs = Array.from({ length: 4 }, (_, i) => ({ pairId: 'pair-' + i, familyId: 'effort-' + i, language: 'en' as const, armId: 'compact',
    baselineSnapshotId: 'snapshot-' + i, actionStartSnapshotId: 'snapshot-' + i, observation,
    baseline: { loss: 1, actual: { calls: 1, tokens: 80, latencyMs: 10 } },
    candidate: { loss: 0, actual: { calls: 1, tokens: 40, latencyMs: 10 } } }));
  // Numerical oracle fixtures only. The research collector may not label these as measured model outcomes.
  return fitCurrentRawEffort(confidence, baseline, arms, pairs,
    { loss: { unsupported: 1, abstain: .2 }, iterations: 20, learningRate: .05, l2: .01 });
}

function fixture(t: TestContext, mode: 'off' | 'belief' | 'calibrated' = 'belief', origin: 'observation' | 'inference' = 'observation', openImmediately = true,
  latentSpeech?: Cp1LocalBindingsConfig['latentSpeech']) {
  const strategy = 'concept' as 'v1' | 'concept' | 'uncalibrated';
  const root = mkdtempSync(join(tmpdir(), 'cp1-memory-self-')), runDirectory = join(root, 'run');
  writeFileSync(join(root, 'INDEX.json'), JSON.stringify({ synthetic: true, retain: true, scope: 'actual CP1 memory/self task consumer' }) + '\n');
  mkdirSync(runDirectory); t.diagnostic('retained synthetic fixture: ' + root);
  const hostWires: WireRequest[] = [], formationWires: WireRequest[] = [], counted: RawTextMessage[][] = [], embedded: CognitiveEmbeddingRequest[] = [];
  let actualOutcome: 'completed' | 'failed' | null = null, lastSelf: CognitiveSelfSnapshot | null = null;
  const queued: EffectorCommand[] = [], executed: EffectorCommand[] = [], practiceReceipts: Array<{ action: string; nonce: string; text: string; outcome: 'completed' | 'failed' }> = [];
  let formationItems: unknown[] = [], answer = wire('SILENT'), sends = 0, operation = 0, session = 0, seq = 0, historyIndex = -1;
  let studyResponse: ((request: WireRequest) => string) | null = null;
  let studyFormationResponse: ((content: string) => string) | null = null;
  const reply = (content: string) => new Response(JSON.stringify({ ...(studyResponse === null ? {} : { usage: { prompt_tokens: 20, completion_tokens: 40, total_tokens: 60 } }), choices: [{ index: 0, finish_reason: 'stop',
    message: { role: 'assistant', content } }] }), { headers: { 'content-type': 'application/json' } });
  const rawConfig: RawTextHttpConfig = { endpoint: 'https://synthetic-formation.invalid/v1/chat/completions',
    protocol: 'openai-chat-completions', model: 'synthetic-formation', maxTokens: 4096 };
  const formationRaw = createRawTextHttpPortWithDiagnostics(rawConfig, { fetch: async (_url, init) => {
    const body = JSON.parse(init!.body as string) as WireRequest; formationWires.push(body);
    const request = JSON.parse(fixtureText(body.messages[1]!.content));
    if (studyResponse !== null && request.pageId === undefined) {
      const text = request.dialogue.turns[0].text as string, lines = text.split('\n');
      const priorPrefix = 'Earlier I stated: ', correctedPrefix = 'That earlier statement was wrong. Correction: ';
      const correction = lines[0]!.startsWith(priorPrefix);
      // A synthetic returned topology, not a keyword shortcut that certifies model understanding.
      // Correction needs the actual old proposition and its replacement in the submitted native record.
      if (correction) { assert.equal(lines.length, 5); assert(lines[1]!.startsWith(correctedPrefix)); }
      const statements = correction ? [lines[0]!.slice(priorPrefix.length), lines[1]!.slice(correctedPrefix.length), ...lines.slice(2)] : lines;
      formationItems = statements.map((statement, id) => ({ id, op: correction && id === 1 ? 'correct' : 'assert', kind: 'fact', statement,
        validFrom: request.dialogue.date, validTo: null, evidence: [{ turn: 0, quote: statement }], targets: correction && id === 1 ? [0] : [],
        semantics: { subject: { text: 'subject-' + (correction && id === 1 ? 0 : id), kind: 'named' },
          relation: 'study-note', value: { kind: 'text', text: statement, unit: null }, polarity: 'positive', modality: 'asserted' } }));
    }
    const content = JSON.stringify(request.pageId === undefined
      ? { version: 1, dialogueId: request.dialogue.dialogueId, items: formationItems }
      : { version: 1, dialogueId: request.dialogue.dialogueId, pageId: request.pageId, relations: [] });
    return reply(studyFormationResponse === null ? content : studyFormationResponse(content));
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
  const cognition: NonNullable<Cp1LocalBindingsConfig['cognition']> = {
    selfFactory(input) {
      if (!input.grantedRefs.length || actualOutcome === null) return { ...createNativeCognitiveSelf({ ...input, choices: [] }), dependencyRefs: [] };
      const snapshot = input.vault.store.retrievalSnapshotForRun(input.run, [...input.grantedRefs]);
      const feedback = snapshot.selected.find(item => item.memory.statement === 'Previous controlled task: ' + actualOutcome);
      if (!feedback) return { ...createNativeCognitiveSelf({ ...input, choices: [] }), dependencyRefs: [] };
      const memoryRef = { id: feedback.memory.id, revision: feedback.memory.revision };
      const scene = taskScene(input, memoryRef, actualOutcome, origin);
      const native = createNativeCognitiveSelf({ ...input, choices: [], selfBelief: { scenes: [scene], selfObjectId: 'task-self',
        attributeRef: TASK_ATTRIBUTE, domain: [{ kind: 'text', text: 'completed' }, { kind: 'text', text: 'failed' }],
        halfLifeMs: 86400000, memoryRefs: [memoryRef] } });
      return { self() { lastSelf = native.self(); return lastSelf; }, dependencyRefs: input.dependencyRefs };
    },
    ...(mode !== 'calibrated' ? {} : { memoryFeeling: { mode: 'categorical' as const, demand: 1 },
      metacognition: { model: fittedSyntheticEffort(), costWeights: { calls: 0, tokens: 0, latencyMs: 0 }, perCallTokenCap: 2048 } }),
  };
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
    perceptualMemory: memoryConfig, situated: { version: 'situated-v1', channels: { voice: true, text: false }, declared: [] },
    ...(latentSpeech && {decisionWire:'latent-speech-v1' as const,latentSpeech}),
    ...(mode === 'off' ? {} : { cognition }) };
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
    assert.equal(String(url), config.http.endpoint); const body = JSON.parse(init!.body as string) as WireRequest; hostWires.push(body); return reply(studyResponse === null ? answer : studyResponse(body));
  };
  let bindings: Cp1LocalBindings, observationPath = '';
  function open() {
    const before = new Set(readdirSync(runDirectory));
    bindings = createCp1LocalBindings(config, { send(command) { sends++; queued.push(command); return 'handed_over'; } });
    observationPath = join(runDirectory, readdirSync(runDirectory).find(name => name.startsWith('cp1-observations-') && !before.has(name))!);
    session++; seq = 1;
    assert.equal(bindings.perception.receive({ iface: EDGE_IFACE, kind: 'link_echo', body_id: 'body', session: 'session-' + session,
      seq, nonce: bindings.perception.probe().nonce, clocks: { edge: 100 } }).outcome, 'ADMITTED');
  }
  t.after(async () => { try { await bindings?.close(); } finally { globalThis.fetch = originalFetch; counter.mock.restore(); syncBuiltinESMExports(); } });
  if (openImmediately) open();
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
  function formInput(targetSourceRefs: readonly SourceRef[] = []) {
    const original = readPerceptualMemoryInput(bindings.perception, historyIndex);
    assert.equal(original?.record.sequence, seq);
    return { historyIndex, requestId: 'form-' + historyIndex,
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
    assert.equal(native.snapshot().actualPending, false);
    for (const command of queued.splice(0)) {
      assert.equal(command.kind, 'say'); if (command.kind !== 'say') throw new Error('UNEXPECTED_SYNTHETIC_EFFECTOR');
      executed.push(command); seq++;
      assert.equal(bindings.perception.receive({ iface: EDGE_IFACE, kind: 'playback', body_id: 'body', session: 'session-' + session,
        seq, action: command.action, nonce: command.nonce, played_units: [...command.text].length, total_units: [...command.text].length,
        complete: true, interrupted_by: null, t_start: 100, t_end: 100, clock: 'edge' }).outcome, 'ADMITTED');
      historyIndex++; // The admitted native playback appended one original said row.
    }
    return result;
  }
  async function practice(answer: string) {
    heard('Controlled practice: say left.'); const before = executed.length;
    await call('SPEAK', { SPEAK: { mode: 'SAY', say: answer, lang: 'en' } });
    const actual = executed[before]; assert(actual?.kind === 'say', 'an actual Host command must execute before feedback exists');
    actualOutcome = actual.text === 'left' ? 'completed' : 'failed';
    practiceReceipts.push({ action: actual.action, nonce: actual.nonce, text: actual.text, outcome: actualOutcome });
  }
  return { studyConfig: () => config, studyResponses(fn: (request: WireRequest) => string) { studyResponse = fn; },
    formationResponses(fn: (content: string) => string) { studyFormationResponse = fn; }, practice, practiceReceipts, feedback: () => 'Previous controlled task: ' + actualOutcome, lastSelf: () => lastSelf,
    root, get bindings() { return bindings; }, hostWires, formationWires, counted, embedded, formMany, approve, bind, select: () => bindings.select(), bindInput, heard, formInput, call, reopen,
    respond(option: DecisionOption, payloads: DecisionV5['payloads'] = {}) { answer = wire(option, payloads); },
    get recall() { return memoryConfig.recall; }, get sends() { return sends; }, records };
}

async function prepareTask(f: ReturnType<typeof fixture>) {
  await f.practice('left');
  const candidate = await f.formMany(['lookup copper', 'anchor memory', OLD, f.feedback()]);
  const receipt = f.approve(candidate); f.bind(candidate);
  return { candidate, receipt };
}
function taskMessage(wire: WireRequest): string | undefined {
  const message = wire.messages.find(m => fixtureText(m.content).startsWith('Past task experience:'));
  return message === undefined ? undefined : fixtureText(message.content);
}

test('actual CP1 consumes approved task experience, native recall and fitted current-request effort in situated requests', async t => {
  const f = fixture(t, 'calibrated'), data = await prepareTask(f);
  assert(f.practiceReceipts.length === 1 && f.practiceReceipts[0]!.outcome === 'completed');
  await f.call('RECALL', { RECALL: { query: 'lookup' } });
  await f.call();
  const actual = f.hostWires.at(-1)!;
  assert.match(taskMessage(actual)!, /derived, uncalibrated support only/);
  assert.match(taskMessage(actual)!, /completed/);
  assert.match(taskMessage(actual)!, /Memory availability for the last completed lookup/);
  assert.match(taskMessage(actual)!, /Estimated relevance of the top returned note for its lookup/);
  assert(!taskMessage(actual)!.includes('Memory for the current query'));
  assert.match(taskMessage(actual)!, /comparison of prior task outcomes selected effort/);
  assert.equal((actual as WireRequest & { max_tokens: number }).max_tokens, 64);
  assert.equal(context(actual).memory[0]!.text, OLD);
  assert.equal(f.embedded.at(-1)!.candidates.length, 4);
  assert(f.lastSelf()!.empiricalBelief!.sourceRefs.length > 0);
  assert(f.counted.some(m => JSON.stringify(m) === JSON.stringify(actual.messages)));
  assert(!JSON.stringify(actual.messages).includes('pair-0'));
  writeFileSync(join(f.root, 'actual-self-requests.json'), JSON.stringify({ requests: f.hostWires, receipts: f.practiceReceipts, refs: data.receipt.results }, null, 2));
});

test('default CP1 retains its original message envelope without optional task estimates', async t => {
  const f = fixture(t, 'off'); await f.call();
  assert.equal(taskMessage(f.hostWires[0]!), undefined);
  assert(!f.hostWires[0]!.messages.some(m => /Relevance of a returned note|Memory availability for|Computational advice/.test(fixtureText(m.content))));
  assert.equal(f.hostWires[0]!.messages.filter(m => fixtureText(m.content).includes('available-internal-actions')).length, 1);
  assert.equal(context(f.hostWires[0]!).memory.length, 0);
  writeFileSync(join(f.root, 'default-request.json'), JSON.stringify(f.hostWires[0]));
});

test('inferred Scene outcome stays UNKNOWN instead of promoting a model claim to observed experience', async t => {
  const f = fixture(t, 'belief', 'inference'); await prepareTask(f); await f.call();
  const belief = f.lastSelf()!.empiricalBelief!;
  assert.equal(belief.status, 'UNKNOWN'); assert.equal(belief.effectiveMass, 0);
  assert.match(taskMessage(f.hostWires.at(-1)!)!, /no usable support/);
  assert(!taskMessage(f.hostWires.at(-1)!)!.includes('support share'));
});

test('same Store cold open rebuilds the original self binding and cannot use a prior selection', async t => {
  const f = fixture(t, 'belief'), data = await prepareTask(f); await f.call();
  const oldSelf = f.lastSelf()!, held = f.select(); await f.reopen();
  const calls = f.hostWires.length; assert.notEqual((await f.call('SILENT', {}, held)).kind, 'SELECTED'); assert.equal(f.hostWires.length, calls);
  f.bind(data.candidate); await f.call('RECALL', { RECALL: { query: 'lookup' } }); await f.call();
  assert.equal(f.lastSelf()!.continuity.coreId, oldSelf.continuity.coreId);
  assert.equal(context(f.hostWires.at(-1)!).memory[0]!.text, OLD);
  assert.match(taskMessage(f.hostWires.at(-1)!)!, /completed/);
});

test('correction and revocation fence the old task self and recalled rule; no failed historical attempt is invented', async t => {
  const f = fixture(t, 'belief'), first = await prepareTask(f);
  await f.call('RECALL', { RECALL: { query: 'lookup' } }); await f.call();
  await f.practice('wrong'); assert.equal(f.practiceReceipts.at(-1)!.outcome, 'failed');
  const corrected = await f.formMany(['lookup copper', 'anchor memory', NEW, f.feedback()], 'correct', [first.receipt.sourceRef]);
  const held = f.select(), replacement = f.approve(corrected, [{ itemId: 0, sourceRef: first.receipt.sourceRef }]);
  assert.throws(f.select, /STALE_RUN/);
  const calls = f.hostWires.length; assert.notEqual((await f.call('SILENT', {}, held)).kind, 'SELECTED'); assert.equal(f.hostWires.length, calls);
  await f.reopen(); assert.throws(() => f.bind(first.candidate), /REVOKED/);
  f.bind(corrected); await f.call('RECALL', { RECALL: { query: 'lookup' } }); await f.call();
  assert.equal(context(f.hostWires.at(-1)!).memory[0]!.text, NEW);
  assert.match(taskMessage(f.hostWires.at(-1)!)!, /failed/);
  const withdrawal = await f.formMany(['Withdraw task feedback'], 'withdraw', [replacement.sourceRef]);
  const beforeWithdrawal = f.select(); f.approve(withdrawal, [{ itemId: 0, sourceRef: replacement.sourceRef }], []);
  assert.throws(f.select, /STALE_RUN/);
  const after = f.hostWires.length; assert.notEqual((await f.call('SILENT', {}, beforeWithdrawal)).kind, 'SELECTED'); assert.equal(f.hostWires.length, after);
});


test('the original driver consumes CP1 self and RECALL through bindings.select without manual grant replacement', async t => {
  const f = fixture(t, 'calibrated'), prepared = await prepareTask(f);
  const results: CognitiveCycleResult[] = [], errors: unknown[] = [];
  const driver = createPerceptualDriver(f.bindings, { onResult: (_id, result) => results.push(result), onError: error => errors.push(error) });
  t.after(() => driver.close());
  f.respond('RECALL', { RECALL: { query: 'lookup' } }); f.heard('Which stored lookup applies?', driver.receive); await driver.idle();
  f.respond('SILENT'); f.heard('Continue with the result of that lookup.', driver.receive); await driver.idle();
  assert.equal(results.length, 2); assert.deepEqual(errors, []);
  const actual = f.hostWires.at(-1)!;
  assert.equal(context(actual).memory[0]!.text, OLD);
  assert.match(taskMessage(actual)!, /completed/);
  assert.match(taskMessage(actual)!, /uncalibrated support/);
  assert(f.records().some(row => row.phase === 'HOST_RETURN'));
  const before = results[0]!.observation!.diagnostic!.context!.memoryConfidenceInput!;
  const after = results[1]!.observation!.diagnostic!.context!.memoryConfidenceInput!;
  assert.equal(before.sourceRecall, null); assert.equal(before.observation.supportScore, null);
  assert.equal(after.semantics, 'NATIVE_RECALL_SIGNALS_NOT_LABELS');
  assert.equal(after.sourceRecall!.scope, 'last_completed_lookup');
  assert.equal(after.sourceRecall!.requestId, results[0]!.observation!.diagnostic!.requestId);
  assert.match(after.sourceRecall!.queryId, /^recall-[a-f0-9]{64}$/);
  assert(Number.isSafeInteger(after.sourceRecall!.asOfMs));
  assert.deepEqual(after.sourceRecall!.candidateRefs, prepared.receipt.results.map(row => row.ref));
  assert.deepEqual(after.sourceRecall!.matchedRefs, [prepared.receipt.results[2]!.ref]);
  assert.equal(after.observation.scope, 'native-4'); assert.equal(after.observation.hasEligibleHit, true);
  assert.equal(after.observation.coverage, null); assert.equal(after.observation.sourceFreshness, null);
  assert.equal(f.embedded.length, 1, 'observing the original signals never repeats ranking/encoding');
  assert(!JSON.stringify(actual.messages).includes('NATIVE_RECALL_SIGNALS_NOT_LABELS'));
  assert(!JSON.stringify(actual.messages).includes('memoryConfidenceInput'));
  assert(Object.isFrozen(after) && Object.isFrozen(after.observation) && Object.isFrozen(after.sourceRecall!.candidateRefs));
});

test('CP1 passes the selected current-call budget to its latent producer', async t => {
  let received: unknown;
  const f = fixture(t,'calibrated','observation',true,{async generate(request,emit) {
    assert.equal(request.validateBeforeSend(),true);
    received=request.effort;
    emit({kind:'readout',values:[0,3,0,0,0,0,0,1,0,0]});
    return '';
  }});
  f.heard('这是预算检查。');
  const result=await f.call();
  assert.equal(result.kind,'SELECTED');
  assert.deepEqual(received,{maxTokens:64,thinking:'off'});
  assert.equal(result.observation?.rawEffortApplication,'REQUESTED_CURRENT_RAW');
  assert.equal(result.observation?.currentRawEffort?.executedArmId,null);
  assert.equal(f.hostWires.length,0);
});

test('structured task view preserves UNKNOWN and rejects source rebinding; absent view contributes no message', async t => {
  const f = fixture(t, 'belief'); await prepareTask(f); await f.call();
  const self = f.lastSelf()!, options = { self, feeling: null, confidence: null, effort: null, currentRawEffort: null, citation };
  const { empiricalBelief: _belief, ...noEstimate } = self;
  assert.equal(buildCognitiveTaskContext({ ...options, self: noEstimate }), null);
  const unknown = { semantics: 'ESTIMATED_TOP_RELEVANCE_NOT_FACTUAL_TRUTH' as const, pTopRelevant: null,
    entropyBits: null, terminalAction: 'unknown' as const, expectedSupportLoss: .2, knownSignals: 0,
    unknownSignals: ['supportScore', 'margin', 'disagreement', 'coverage', 'sourceFreshness'] as const };
  const message = buildCognitiveTaskContext({ ...options, self: noEstimate, confidence: unknown });
  assert.match(fixtureText(message!.content), /Relevance of a returned note is unknown/);
  assert(!fixtureText(message!.content).includes('0.0000'));
  assert.throws(() => buildCognitiveTaskContext({ ...options, self: { ...self, sourceRefs: [] } }), /COGNITIVE_TASK_SELF_SOURCE/);
  assert.throws(() => buildCognitiveTaskContext({ ...options, self: { ...self, asOf: self.asOf! + 1 } }), /COGNITIVE_TASK_SELF_SOURCE/);
});


test('research collector creates source-bound calibration data, original fits and three equally cold task arms', async t => {
  const f = fixture(t, 'off', 'observation', false);
  // The synthetic responder sees only actual serialized messages, never a TaskOracle.
  f.studyResponses(request => {
    const all = request.messages.map(message => message.content).join('\n');
    if (all.includes('Controlled rehearsal: say ready.')) return wire('SPEAK', { SPEAK: { mode: 'SAY', say: 'ready' } });
    if (!all.includes('Now give your answer to that same question')) return wire('RECALL', { RECALL: { query: 'dispatch bay' } });
    const note = context(request).memory.find(row => row.text.startsWith('The dispatch bay'));
    const answer = note?.text.match(/is (bay-[0-9]+)\./)?.[1] ?? 'unknown';
    return wire('SPEAK', { SPEAK: { mode: 'SAY', say: answer } });
  });
  const confCase = makeTaskCase('fixed-engineering-seed', 0, 'confidence-train');
  const confidenceTrace = await runMemorySelfCase({ caseDirectory: join(f.root, 'confidence-case'), config: f.studyConfig(), input: confCase.input, calibrated: null });
  assert.equal(confidenceTrace.arms.length, 1); assert.equal(confidenceTrace.preparation.outcome, 'completed');
  const observed = confidenceRow(confidenceTrace, confCase.oracle);
  assert.equal(observed.relevant, 1); assert.equal(observed.source.sourceRecall!.scope, 'last_completed_lookup');
  assert.equal(observed.source.observation.coverage, null); assert.equal(observed.lookup!.query, 'dispatch bay');
  const rebound = structuredClone(confidenceTrace);
  (rebound.arms[0]!.cycles[1]!.result.observation!.diagnostic!.context!.memoryConfidenceInput!.sourceRecall as { queryId: string }).queryId = 'recall-' + '0'.repeat(64);
  assert.throws(() => confidenceRow(rebound, confCase.oracle), /LOOKUP_SOURCE/);
  const effortCase = makeTaskCase('fixed-engineering-seed', 0, 'effort-train');
  const effortTrace = await runMemorySelfCase({ caseDirectory: join(f.root, 'effort-case'), config: f.studyConfig(), input: effortCase.input, calibrated: null });
  const baseline = { model: 'synthetic-host', maxTokens: 2048,
    requestRecipe: { kind: 'nemotron-3.5-vllm-text-v1' as const, thinking: 'off' as const, temperature: .6, topP: .95 } };
  const arms = [{ id: 'compact', maxTokens: 64, thinking: 'off' as const }], directory = join(f.root, 'raw-calibration');
  const options = { directory, trajectory: effortTrace, oracle: effortCase.oracle, port: createRawTextHttpPortWithDiagnostics(f.studyConfig().http),
    baseline, arms, signal: new AbortController().signal, validateBeforeSend: () => true };
  const calibration = await collectRawEffortPairs(options);
  assert.equal(calibration.pairs.length, 1); assert.equal(calibration.traces.length, 2);
  assert.equal(calibration.pairs[0]!.baseline.loss, 0); assert.equal(calibration.pairs[0]!.candidate.loss, 0);
  assert.equal(calibration.pairs[0]!.baseline.actual.tokens, 40, 'usage is the original unverified response value, not the cap');
  const sent = f.hostWires.length; await assert.rejects(collectRawEffortPairs(options), /CALIBRATION_ALREADY_CLAIMED/); assert.equal(f.hostWires.length, sent);
  const unavailable = structuredClone(confidenceTrace);
  (unavailable.arms[0]!.cycles[1]!.result.observation!.diagnostic!.context as { memoryConfidenceInput: unknown }).memoryConfidenceInput =
    unavailable.arms[0]!.cycles[0]!.result.observation!.diagnostic!.context!.memoryConfidenceInput;
  const unknown = confidenceRow(unavailable, confCase.oracle); assert.equal(unknown.relevant, null); assert.equal(unknown.lookup, null);
  let failedPosts = 0;
  const failedDirectory = join(f.root, 'raw-unknown');
  const broken = { ...options, directory: failedDirectory, port: createRawTextHttpPortWithDiagnostics(f.studyConfig().http,
    { fetch: async () => { failedPosts++; throw new Error('SYNTHETIC_CONNECTION_FAILURE'); } }) };
  await assert.rejects(collectRawEffortPairs(broken), /CALIBRATION_UNKNOWN/);
  assert.equal(failedPosts, 1); assert(existsSync(join(failedDirectory, '0-raw.json'))); assert(!existsSync(join(failedDirectory, 'pairs.json')));
  await assert.rejects(collectRawEffortPairs(broken), /CALIBRATION_ALREADY_CLAIMED/); assert.equal(failedPosts, 1);

  const evaluationCase = makeTaskCase('fixed-engineering-seed', 1, 'evaluation');
  const fitted = fitMemorySelfModels({ confidenceRows: [observed], pairs: calibration.pairs, baseline, arms, heldOutFamilies: [evaluationCase.input.familyId] });
  assert.deepEqual(fitted.effort.trainingFamilies, [effortCase.input.familyId]);
  assert.throws(() => fitMemorySelfModels({ confidenceRows: [observed], pairs: calibration.pairs, baseline, arms, heldOutFamilies: [confCase.input.familyId] }), /EVALUATION_LEAKAGE/);
  const caseDirectory = join(f.root, 'three-arms');
  const trajectory = await runMemorySelfCase({ caseDirectory, config: f.studyConfig(), input: evaluationCase.input,
    calibrated: { model: fitted.effort, costWeights: { calls: 0, tokens: 0, latencyMs: 0 } } });
  assert.equal(trajectory.preparation.publications.length, 2, 'correction uses the original explicit invalidation');
  assert.equal(trajectory.arms.length, 3); assert(trajectory.arms.every(arm => arm.cycles.length === 2 && !arm.inputLeak && !arm.sourceError));
  assert.equal(new Set(trajectory.arms.map(arm => arm.start.run.id)).size, 1);
  assert.equal(new Set(trajectory.arms.map(arm => arm.start.processId)).size, 3);
  assert(trajectory.arms.every((arm, index) => index === 0 || arm.start.run.runtimeEpoch > trajectory.arms[index - 1]!.start.run.runtimeEpoch));
  assert.deepEqual(trajectory.arms.map(arm => arm.start.vaultReserved), [1, 3, 5]);
  assert(trajectory.arms.every(arm => readdirSync(arm.journalArchive).includes('perceptual.sqlite')));
  const scores = scoreTask(trajectory, evaluationCase.oracle);
  assert.equal(scores.find(row => row.arm === 'no_recall')!.loss, .2);
  assert.equal(scores.find(row => row.arm === 'native_recall')!.loss, 0);
  assert.equal(scores.find(row => row.arm === 'belief_effort')!.loss, 0);
  assert(scores.every(row => !row.oldRuleResidual));
  assert.equal(compareStudy([{ trajectory, oracle: evaluationCase.oracle }]).defaultPromotion, 'NO_PROMOTION');
  assert(compareStudy([{ trajectory, oracle: evaluationCase.oracle }]).comparisons.every(row => row.status === 'INSUFFICIENT'));
  const malformed = structuredClone(trajectory); (malformed.arms[0] as { inputLeak: boolean }).inputLeak = true;
  assert(compareStudy([{ trajectory: malformed, oracle: evaluationCase.oracle }]).comparisons.some(row => row.status === 'INVALID'));
  const missingArm = { ...trajectory, arms: trajectory.arms.filter(arm => arm.arm !== 'native_recall') };
  assert(compareStudy([{ trajectory: missingArm, oracle: evaluationCase.oracle }]).comparisons.every(row => row.status === 'INVALID'));
  // Numerical gate oracles only: cloned structural traces below are never saved as measured data.
  const gateRows = Array.from({ length: 48 }, (_, index) => {
    const oracle = { answer: index % 3 === 2 ? null : 'bay-1', relevantNote: null, obsoleteAnswer: 'bay-8' };
    const changed = structuredClone(trajectory);
    const fake = { ...changed, familyId: 'gate-only-' + index, condition: MEMORY_SELF_STUDY.conditions[index % 3]! };
    for (const arm of fake.arms) {
      const command = arm.cycles.at(-1)!.commands.at(-1)!.command;
      assert.equal(command.kind, 'say');
      (command as { text: string }).text = arm.arm === 'no_recall' ? 'bay-9' : arm.arm === 'native_recall' || oracle.answer === null ? 'unknown' : oracle.answer;
    }
    return { trajectory: fake, oracle };
  });
  const acceptedGate = compareStudy(gateRows); assert(acceptedGate.comparisons.every(row => row.status === 'PASS'));
  (gateRows[0]!.trajectory.arms.find(arm => arm.arm === 'belief_effort') as { sourceError: boolean }).sourceError = true;
  assert.equal(compareStudy(gateRows).comparisons[1]!.status, 'FAIL', 'quality wins cannot pay for a new source error');
  const requests = f.hostWires.length;
  await assert.rejects(runMemorySelfCase({ caseDirectory, config: f.studyConfig(), input: evaluationCase.input,
    calibrated: { model: fitted.effort, costWeights: { calls: 0, tokens: 0, latencyMs: 0 } } }), /CASE_ALREADY_CLAIMED/);
  assert.equal(f.hostWires.length, requests);
  writeFileSync(join(f.root, 'fitting-input.json'), JSON.stringify({ confidenceRows: [observed], pairs: calibration.pairs, baseline, arms, heldOutFamilies: [evaluationCase.input.familyId] }, null, 2));
  writeFileSync(join(f.root, 'synthetic-models.json'), JSON.stringify(fitted, null, 2));
});


test('frozen research plan separates 108 families and bounds all native, formation and paired calls', async t => {
  const splits = ['confidence-train', 'effort-train', 'dev', 'evaluation'] as const;
  const tasks = splits.flatMap(frozenStudyCases);
  assert.deepEqual(splits.map(split => frozenStudyCases(split).length), [24, 24, 12, 48]);
  assert.equal(new Set(tasks.map(task => task.input.familyId)).size, 108);
  assert(MEMORY_SELF_STUDY.conditions.every(condition => frozenStudyCases('evaluation').filter(task => task.input.condition === condition).length === 16));
  const native = tasks.reduce((sum, task) => sum + (task.input.split.endsWith('train') ? 3 : 7), 0);
  const formed = tasks.reduce((sum, task) => sum + (task.input.previousNotes ? 2 : 1), 0), paired = 24 * 2;
  assert.deepEqual([native, formed, paired, native + formed + paired], [564, 144, 48, 756]);
  assert.equal(native * 2048 + formed * 4096 + 24 * (2048 + 1024), 1818624);
  const f = fixture(t, 'off', 'observation', false), base = f.studyConfig();
  const formal = { ...base, vault: { ...base.vault, maxCalls: 7 }, limits: { total: 7, hourly: 7, daily: 7 },
    perceptualMemory: { ...base.perceptualMemory!, formation: { ...base.perceptualMemory!.formation,
      rawConfig: { ...base.http, maxTokens: 4096 } } } };
  assert.deepEqual(frozenStudyRecipe(formal).arms, [{ id: 'compact-1024-off', maxTokens: 1024, thinking: 'off' }]);
  assert.throws(() => frozenStudyRecipe({ ...formal, thinkContinuation: 'once' }), /FROZEN_RECIPE/);
  assert.throws(() => frozenStudyRecipe({ ...formal, maxInputTokens: 16384 }), /FROZEN_RECIPE/);
  assert.throws(() => frozenStudyRecipe({ ...formal, perceptualMemory: { ...formal.perceptualMemory,
    formation: { ...formal.perceptualMemory.formation, rawConfig: { ...formal.perceptualMemory.formation.rawConfig, model: 'other-model' } } } }), /FORMATION_BINDING/);
});


test('research custody domains reject overlap and preserve actual CP1 create/open/close paths without model calls', async t => {
  const f = fixture(t, 'off', 'observation', false), base = f.studyConfig();
  function scoped(name: string, custodyDomain: string, storageDomain: string): Cp1LocalBindingsConfig {
    const root = join(f.root, name), runDirectory = join(root, 'run'); mkdirSync(root); mkdirSync(runDirectory);
    return { ...base, runDirectory, authority: { ...base.authority, directory: join(root, 'authority'), custodyDomain },
      vault: { ...base.vault, storageDomain } };
  }
  // The original failure was domain equality, despite separate authority and vault directories.
  const overlap = scoped('retained-domain-overlap', 'controlled-synthetic-study', 'controlled-synthetic-study');
  assert.notEqual(overlap.authority.directory, join(overlap.runDirectory, 'vault'));
  assert.throws(() => createCp1LocalBindings(overlap, { send() { assert.fail('unexpected effector'); } }), /ANCHOR_CUSTODY_OVERLAP/);
  assert(!existsSync(join(overlap.runDirectory, 'vault')));
  const config = scoped('independent-domains', 'controlled-synthetic-study-custody', 'controlled-synthetic-study-storage');
  const paths = { authority: config.authority.directory, vault: join(config.runDirectory, 'vault'), journal: join(config.runDirectory, 'journal') };
  const records = () => readdirSync(config.runDirectory).filter(name => name.startsWith('cp1-observations-')).map(name =>
    readFileSync(join(config.runDirectory, name), 'utf8').trim().split('\n').map(line => JSON.parse(line)));
  const first = createCp1LocalBindings(config, { send() { assert.fail('unexpected effector'); } });
  try { assert.equal(typeof first.perception.probe().nonce, 'string'); } finally { await first.close(); }
  const firstLog = records()[0]!, prior = firstLog.find(row => row.phase === 'START');
  assert.deepEqual(firstLog.map(row => row.phase), ['START', 'CLOSE']);
  assert.equal(prior.vaultReserved, 0); assert.equal(firstLog[1].closeError, false);
  const reopenedConfig: Cp1LocalBindingsConfig = { ...config, mode: 'open', run: prior.run,
    authority: { ...config.authority, mode: 'open' } };
  assert.deepEqual({ authority: reopenedConfig.authority.directory, vault: join(reopenedConfig.runDirectory, 'vault'),
    journal: join(reopenedConfig.runDirectory, 'journal') }, paths);
  const second = createCp1LocalBindings(reopenedConfig, { send() { assert.fail('unexpected effector'); } });
  try { assert.equal(typeof second.perception.probe().nonce, 'string'); } finally { await second.close(); }
  const all = records(); assert.equal(all.length, 2);
  const secondLog = all.find(rows => rows[0].processId !== prior.processId)!;
  const current = secondLog.find(row => row.phase === 'START');
  assert.deepEqual(secondLog.map(row => row.phase), ['START', 'CLOSE']);
  assert.deepEqual(current.priorRun, prior.run); assert.equal(current.run.id, prior.run.id);
  assert(current.run.runtimeEpoch > prior.run.runtimeEpoch); assert.equal(current.vaultReserved, 0);
  assert.equal(secondLog[1].closeError, false);
  assert(Object.values(paths).every(path => existsSync(path)));
  assert.equal(f.hostWires.length, 0); assert.equal(f.formationWires.length, 0);
  assert.equal(f.counted.length, 0); assert.equal(f.embedded.length, 0); assert.equal(f.sends, 0);
});


test('research preserves each actual formation return before unchanged publication gates, including failed candidates', async t => {
  for (const kind of ['paraphrase', 'fewer', 'incomplete', 'missing-correction'] as const) await t.test(kind, async t => {
    const f = fixture(t, 'off', 'observation', false);
    f.studyResponses(() => wire('SPEAK', { SPEAK: { mode: 'SAY', say: 'ready' } }));
    let returned = 0;
    f.formationResponses(content => {
      returned++;
      if (kind === 'incomplete') return 'not-json';
      const body = JSON.parse(content);
      if (kind === 'paraphrase') body.items[0].statement += ' (paraphrased)';
      if (kind === 'fewer') body.items.pop();
      if (kind === 'missing-correction' && returned === 2) body.items = (body.items as FormationItem[]).slice(1)
        .map((item, id) => ({ ...item, id, op: 'assert', targets: [] }));
      return JSON.stringify(body);
    });
    const task = makeTaskCase('new-engineering-formation-return-evidence', kind === 'missing-correction' ? 1 : 0, 'confidence-train');
    const caseDirectory = join(f.root, 'case-' + kind), config = f.studyConfig();
    const options = { caseDirectory, config, input: task.input, calibrated: null };
    const reason = kind === 'incomplete' ? 'MEMORY_SELF_FORMATION_INCOMPLETE'
      : kind === 'missing-correction' ? 'MEMORY_SELF_CORRECTION_CONTROL' : 'MEMORY_SELF_UNAPPROVED_FORMATION';
    await assert.rejects(runMemorySelfCase(options), new RegExp(reason));
    const priorPublished = kind === 'missing-correction' ? 1 : 0;
    const failure = JSON.parse(readFileSync(join(caseDirectory, 'failed-attempt.json'), 'utf8'));
    assert.equal(failure.reason, reason); assert.equal(failure.publications.length, priorPublished);
    assert.deepEqual(failure.arms, []); assert.deepEqual(failure.pending, []);
    const names = Array.from({ length: priorPublished + 1 }, (_, i) => 'formation-attempt-' + i + '.json');
    assert.deepEqual(failure.formationAttempts, names);
    const path = join(caseDirectory, names.at(-1)!), bytes = readFileSync(path), attempt = JSON.parse(bytes.toString('utf8'));
    assert.equal(attempt.format, 'CONTROLLED_SYNTHETIC_FORMATION_ATTEMPT_V1');
    assert.equal(attempt.phase, 'FORM_RETURN_BEFORE_APPROVAL'); assert.equal(attempt.familyId, task.input.familyId);
    assert.equal(attempt.ordinal, priorPublished); assert.match(attempt.request.requestId, /^formation-/);
    assert.equal(attempt.request.record.sequence, kind === 'missing-correction' ? 5 : 4);
    assert.deepEqual(attempt.expectedStatements, [...task.input.notes, 'Previous controlled task: completed']);
    assert.equal(attempt.checks.formedNotPublished, kind !== 'incomplete');
    assert.equal(attempt.checks.memoryCount, kind === 'incomplete' ? null : kind === 'fewer' ? 3 : 4);
    assert.equal(attempt.checks.exactlyFour, kind === 'incomplete' ? null : kind !== 'fewer');
    assert.equal(attempt.checks.allEligible, kind === 'incomplete' ? null : true);
    assert.equal(attempt.checks.exactStatements, kind === 'incomplete' ? null : kind === 'missing-correction');
    assert.equal(attempt.checks.correctionRequired, kind === 'missing-correction');
    assert.equal(attempt.checks.correctionControl, kind === 'missing-correction' ? false : null);
    if (kind === 'incomplete') {
      assert.equal(attempt.candidate.status, 'INCOMPLETE'); assert.equal(typeof attempt.candidate.reason, 'string');
    } else {
      assert.deepEqual(attempt.request.record, attempt.candidate.record);
      assert.equal(attempt.candidate.status, 'FORMED_NOT_PUBLISHED');
      if (kind === 'paraphrase') assert(attempt.candidate.memories.some((item: PerceptualMemoryCandidate['memories'][number]) => item.trace.statement.endsWith('(paraphrased)')));
    }
    assert.equal(returned, priorPublished + 1); assert.equal(f.hostWires.length, 1, 'no evaluation opportunity after rejection');
    assert(!existsSync(join(caseDirectory, 'trajectory.json')));
    const logPath = readdirSync(join(caseDirectory, 'run')).find(name => name.startsWith('cp1-observations-'))!;
    const log = readFileSync(join(caseDirectory, 'run', logPath), 'utf8').trim().split('\n').map(line => JSON.parse(line));
    assert.equal(log.at(-1).phase, 'CLOSE'); assert.equal(log.at(-1).closeError, false);
    await assert.rejects(runMemorySelfCase(options), /CASE_ALREADY_CLAIMED/);
    assert.equal(returned, priorPublished + 1); assert.equal(f.hostWires.length, 1); assert.deepEqual(readFileSync(path), bytes);
  });
});


test('research correction rechecks the prior native record and uses only the approved unique changed proposition', async t => {
  const f = fixture(t, 'off');
  const before = ['old dispatch statement', 'unchanged storage', 'unchanged inspection', 'Previous controlled task: completed'];
  const candidate = await f.formMany(before), receipt = f.approve(candidate);
  const notes = ['new dispatch statement', ...before.slice(1)];
  const correction = buildStudyCorrection(f.bindings.perception, { candidate, receipt }, notes);
  assert.deepEqual(correction.priorRecord, candidate.record); assert.deepEqual(correction.priorSourceRef, receipt.sourceRef);
  assert.equal(correction.priorStatement, before[0]); assert.equal(correction.currentStatement, notes[0]);
  assert.equal(correction.content, 'Earlier I stated: old dispatch statement\nThat earlier statement was wrong. Correction: new dispatch statement\n' + before.slice(1).join('\n'));
  const rebound = { ...candidate, record: { ...candidate.record, sequence: candidate.record.sequence + 1 } };
  assert.throws(() => buildStudyCorrection(f.bindings.perception, { candidate: rebound, receipt }, notes), /CORRECTION_PRIOR_RECORD/);
  const absent = { ...candidate, record: { ...candidate.record, historyIndex: candidate.record.historyIndex + 100 } };
  assert.throws(() => buildStudyCorrection(f.bindings.perception, { candidate: absent, receipt }, notes), /CORRECTION_PRIOR_RECORD/);
  assert.throws(() => buildStudyCorrection(f.bindings.perception, { candidate, receipt: { ...receipt, currentStatus: 'revoked' } }, notes), /CORRECTION_PRIOR_PUBLICATION/);
  assert.throws(() => buildStudyCorrection(f.bindings.perception, { candidate, receipt }, ['new dispatch', 'also changed', ...before.slice(2)]), /CORRECTION_SINGLE_CHANGE/);
  await f.bindings.close();
  assert.throws(() => buildStudyCorrection(f.bindings.perception, { candidate, receipt }, notes), /CLOSED|CORRECTION_PRIOR_RECORD/);
  assert.equal(f.formationWires.length, 1); assert.equal(f.hostWires.length, 0, 'rechecking does not manufacture an opportunity or another formation');
});

test('research corrected native experience preserves five-to-four topology and refuses assert-only or wrong-item control', async t => {
  for (const variant of ['supported', 'reordered', 'assert-only', 'wrong-control'] as const) await t.test(variant, async t => {
    const f = fixture(t, 'off', 'observation', false);
    f.studyResponses(request => {
      const all = request.messages.map(message => message.content).join('\n');
      if (all.includes('Controlled rehearsal: say ready.')) return wire('SPEAK', { SPEAK: { mode: 'SAY', say: 'ready' } });
      if (!all.includes('Now give your answer to that same question')) return wire('RECALL', { RECALL: { query: 'dispatch bay' } });
      const note = context(request).memory.find(row => row.text.startsWith('The dispatch bay'));
      return wire('SPEAK', { SPEAK: { mode: 'SAY', say: note?.text.match(/is (bay-[0-9]+)\./)?.[1] ?? 'unknown' } });
    });
    let returned = 0;
    f.formationResponses(content => {
      const body = JSON.parse(content); returned++;
      if (returned !== 2) return content;
      const items = body.items as FormationItem[]; assert.equal(items.length, 5);
      if (variant === 'assert-only') body.items = items.slice(1).map((item, id) => ({ ...item, id, op: 'assert', targets: [] }));
      if (variant === 'wrong-control') body.items = items.map((item, id) => ({ ...item,
        op: id === 1 ? 'assert' : id === 2 ? 'correct' : item.op, targets: id === 2 ? [0] : [] }));
      if (variant === 'reordered') body.items = [items[2]!, items[0]!, items[1]!, items[3]!, items[4]!]
        .map((item, id) => ({ ...item, id, targets: item.op === 'correct' ? [1] : [] }));
      return JSON.stringify(body);
    });
    const task = makeTaskCase('new-engineering-native-correction-context', 1, 'confidence-train');
    const caseDirectory = join(f.root, 'new-' + variant), options = { caseDirectory, config: f.studyConfig(), input: task.input, calibrated: null };
    if (variant === 'assert-only' || variant === 'wrong-control') {
      await assert.rejects(runMemorySelfCase(options), /MEMORY_SELF_CORRECTION_CONTROL/);
      const failure = JSON.parse(readFileSync(join(caseDirectory, 'failed-attempt.json'), 'utf8'));
      assert.equal(failure.publications.length, 1); assert.deepEqual(failure.arms, []); assert.deepEqual(failure.pending, []);
      assert.equal(f.hostWires.length, 1, 'no later task opportunity after a missing matching control');
    } else {
      const trajectory = await runMemorySelfCase(options);
      assert.equal(trajectory.preparation.publications.length, 2); assert.equal(f.hostWires.length, 3);
      assert.equal(scoreTask(trajectory, task.oracle)[0]!.loss, 0); assert.equal(trajectory.arms[0]!.sourceError, false);
      const current = trajectory.preparation.publications[1]!.candidate;
      assert.equal(current.topology.length, 5); assert.equal(current.memories.length, 4);
      assert.deepEqual(current.suppressedItemIds, [variant === 'reordered' ? 1 : 0]);
      assert(!current.memories.some(item => item.trace.statement === task.input.previousNotes![0]));
      const item = current.memories.find(item => item.trace.statement === task.input.notes[0])!;
      assert(current.controls.some(control => control.itemId === item.itemId && control.op === 'correct'));
      if (variant === 'reordered') assert.notEqual(item.itemId, current.memories[0]!.itemId, 'the relevant correction need not be the first surviving memory');
    }
    assert.equal(f.formationWires.length, 2); assert.equal(returned, 2);
    const first = JSON.parse(readFileSync(join(caseDirectory, 'formation-attempt-0.json'), 'utf8'));
    const second = JSON.parse(readFileSync(join(caseDirectory, 'formation-attempt-1.json'), 'utf8'));
    const initialText = JSON.parse(fixtureText(f.formationWires[0]!.messages[1]!.content)).dialogue.turns[0].text as string;
    assert.equal(initialText, [...task.input.previousNotes!, 'Previous controlled task: completed'].join('\n'), 'uncorrected formation text is byte-identical');
    assert.equal(first.correction, undefined);
    const changedText = JSON.parse(fixtureText(f.formationWires[1]!.messages[1]!.content)).dialogue.turns[0].text as string;
    assert.equal(changedText, second.correction.content);
    assert.deepEqual(second.correction.priorRecord, first.candidate.record);
    assert.deepEqual(second.request.targetSourceRefs, [second.correction.priorSourceRef]);
    assert.notDeepEqual(second.request.record, second.correction.priorRecord, 'new content keeps its own actual native event, not a forged old source');
    for (const statement of [...task.input.notes, task.input.previousNotes![0], 'Previous controlled task: completed'])
      assert.equal(changedText.split(statement).length - 1, 1, 'only the changed prior proposition is repeated, not the old batch');
    assert.deepEqual(second.expectedStatements, [...task.input.notes, 'Previous controlled task: completed']);
    assert.equal(second.checks.exactlyFour, true); assert.equal(second.checks.allEligible, true); assert.equal(second.checks.exactStatements, true);
    assert.equal(second.checks.correctionControl, variant === 'supported' || variant === 'reordered');
    const files = readdirSync(join(caseDirectory, 'run')).filter(name => name.startsWith('cp1-observations-'));
    for (const file of files) { const rows = readFileSync(join(caseDirectory, 'run', file), 'utf8').trim().split('\n').map(line => JSON.parse(line));
      assert.equal(rows.at(-1).phase, 'CLOSE'); assert.equal(rows.at(-1).closeError, false); }
    await assert.rejects(runMemorySelfCase(options), /CASE_ALREADY_CLAIMED/); assert.equal(f.formationWires.length, 2);
  });
});
