import { bindSyntheticTraceProducer } from './fixtures/trace-producer.ts';
import assert from 'node:assert/strict';
import { createHash } from 'node:crypto';
import { mkdirSync, mkdtempSync, writeFileSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import test from 'node:test';
import type { TestContext } from 'node:test';
import { AnchoredVault } from '../src/anchored-vault.ts';
import { generateKeySet } from '../src/anchored-codec.ts';
import { LocalSqliteAuthority } from '../src/local-sqlite-authority.ts';
import { createAnchoredLiveChoiceWorker, createAnchoredPublishedMemoryLiveDeliveryHost } from '../src/anchored-published-memory-live-choice-host.ts';
import { createChatHttpService } from '../src/chat-http-service.ts';
import { createLinuxMemoryAdmission } from '../src/linux-memory-admission.ts';
import { createManualLiveChoiceClock } from '../src/passive-time.ts';
import { createPerceptualCycle } from '../src/perceptual-cycle.ts';
import { createPerceptualMemoryFormation } from '../src/perceptual-memory-formation.ts';
import type { PerceptualMemoryCandidate } from '../src/perceptual-memory-formation.ts';
import { bindPerceptualMemoryChoice } from '../src/perceptual-memory-choice.ts';
import * as choiceBindings from '../src/perceptual-memory-choice.ts';
import { createNativeNightOwner } from '../src/native-night-owner.ts';
import type { NightPreSleepCopy } from '../src/night-consolidation.ts';
import type { PerceptualMemoryChoiceInput } from '../src/perceptual-memory-choice.ts';
import type { SourceRef } from '../src/contracts.ts';
import type { FormationEncoderIdentity, FormationItem, MemoryFormationConfig } from '../src/memory-formation.ts';
import { createRawTextHttpPortWithDiagnostics } from '../src/raw-text-http.ts';
import type { RawTextHttpConfig, RawTextMessage } from '../src/raw-text-http.ts';
import { createSubjectSelfModelCore } from '../src/subject-self-model-core.ts';
import { DECISION_OPTIONS } from '../src/cognitive-decision-codec.ts';
import type { DecisionOption } from '../src/cognitive-decision-codec.ts';
import type { DecisionV5 } from '../src/cognitive-effector-decision.ts';
import { MODEL_ONLY_DECISION_POLICY } from '../src/cognitive-decision-policy.ts';
import type { CognitiveEmbeddingRequest, CognitiveCycleConfig } from '../src/cognitive-cycle-runtime.ts';
import type { WorkingStateSelection } from '../src/private-working-state.ts';
import { EDGE_IFACE } from '../src/edge-percept-contract.ts';

// Actual journal, structured formation, approval, Store/vault, PWS, V5 Host, hybrid
// retrieval and Raw HTTP serialization. Only the responses/vectors are synthetic;
// these tests establish neither extraction/E5 quality nor a device deployment.
const WHO = { tenantId: 'synthetic-k5', subjectId: 'subject', personaId: 'memory-choice', relationshipId: 'test' };
const DAY = '2026-11-13', NOW = Date.parse(DAY + 'T12:00:00Z');
const OLD = '甲的位置是蓝屋', NEW = '甲的位置是绿屋';
const VECTOR = Array.from({ length: 384 }, (_, i) => Number(i === 0));
const ENCODER: FormationEncoderIdentity = { modelId: 'intfloat/multilingual-e5-small',
  revision: '614241f622f53c4eeff9890bdc4f31cfecc418b3', manifestSha256: 'a'.repeat(64), workerSha256: 'b'.repeat(64),
  dimension: 384, maxLength: 512, queryPrefix: 'query: ', passagePrefix: 'passage: ', pooling: 'ATTENTION_MASK_MEAN', normalization: 'L2' };
const empty = () => ({ goal: null, adoptedConclusion: null, openQuestion: null, nextStep: null });
const cite = (ref: SourceRef) => 'ref-' + createHash('sha256').update(JSON.stringify([ref.id, ref.revision])).digest('hex');
const wire = (option: DecisionOption, payloads: DecisionV5['payloads'] = {}) => JSON.stringify({ version: 5,
  z: Object.fromEntries(DECISION_OPTIONS.map(o => [o, o === option ? 4 : -4])), payloads });
async function idle(host: ReturnType<typeof createAnchoredPublishedMemoryLiveDeliveryHost>) {
  for (let i = 0; i < 100 && host.snapshot().actualPending; i++) await new Promise<void>(resolve => setImmediate(resolve));
  assert.equal(host.snapshot().actualPending, false);
}
type WireRequest = { messages: RawTextMessage[]; response_format?: unknown };
function context(request: WireRequest): { memory: Array<{ id: string; text: string; citations: string[] }> } {
  for (const message of request.messages) {
    assert.ok(typeof message.content === 'string');
    try { const parsed = JSON.parse(message.content); if (parsed.purpose === 'bounded-cognitive-cycle-context') return parsed; }
    catch { /* The system instruction is ordinary text. */ }
  }
  throw new Error('ACTUAL_CONTEXT_NOT_FOUND');
}
function fixture(t: TestContext) {
  const directory = mkdtempSync(join(tmpdir(), 'perceptual-memory-choice-'));
  writeFileSync(join(directory, 'INDEX.json'), JSON.stringify({ synthetic: true, retain: true, scope: 'K5 native vertical slice' }) + '\n');
  t.diagnostic('retained synthetic fixture: ' + directory);
  const wall = createManualLiveChoiceClock(NOW), mono = createManualLiveChoiceClock(1000);
  const edgeWall = createManualLiveChoiceClock(NOW / 1000), edgeMono = createManualLiveChoiceClock(1);
  const authority = LocalSqliteAuthority.create({ directory: join(directory, 'authority'), authorityId: 'k5-authority', custodyDomain: 'k5-custody' });
  const vault = AnchoredVault.create({ directory: join(directory, 'vault'), vaultId: 'k5-vault', identity: 'k5-instance',
    storageDomain: 'k5-payload', authority, keys: generateKeySet(), schemaVersion: 3 }, 16,
    { clock: { wall: wall.read, monotonic: mono.read } });
  const store = vault.store, scope = store.ensureScope(WHO); let run = store.beginRun(scope);
  mkdirSync(join(directory, 'perception'));
  let sends = 0;
  const perception = createPerceptualCycle({ instanceDirectory: join(directory, 'perception'), journalId: 'k5-journal',
    body: { body_id: 'body', label: 'Synthetic body' }, observationVersion: 'V2', clock: edgeWall.sample, monotonic: edgeMono.sample,
    send() { sends++; return 'not_sent'; } });
  assert.equal(perception.receive({ iface: EDGE_IFACE, kind: 'link_echo', body_id: 'body', session: 'session', seq: 1,
    nonce: perception.probe().nonce, clocks: { edge: 100 } }).outcome, 'ADMITTED');
  let seq = 1, historyIndex = -1, operation = 0;
  let formationItems: unknown[] = [], nextAnswer = wire('SILENT');
  const formationWires: WireRequest[] = [], hostWires: WireRequest[] = [], counted: string[] = [];
  const rawConfig: RawTextHttpConfig = { endpoint: 'https://synthetic.invalid/v1/chat/completions',
    protocol: 'openai-chat-completions', model: 'synthetic-k5', maxTokens: 4096 };
  const reply = (content: string) => new Response(JSON.stringify({ choices: [{ index: 0, finish_reason: 'stop',
    message: { role: 'assistant', content } }] }), { headers: { 'content-type': 'application/json' } });
  const formationRaw = createRawTextHttpPortWithDiagnostics(rawConfig, { fetch: async (_url, init) => {
    const body = JSON.parse(init!.body as string) as WireRequest; formationWires.push(body);
    const content = body.messages[1]!.content;
    assert.ok(typeof content === 'string');
    const request = JSON.parse(content);
    return reply(JSON.stringify(request.pageId === undefined
      ? { version: 1, dialogueId: request.dialogue.dialogueId, items: formationItems }
      : { version: 1, dialogueId: request.dialogue.dialogueId, pageId: request.pageId, relations: [] }));
  } });
  const formationConfig: MemoryFormationConfig = { rawText: formationRaw.port, rawConfig, encoder: ENCODER,
    bank: { sourceSha256: 'c'.repeat(64), records: [], encoder: ENCODER, embeddings: [] },
    embedding: { async encode() { return { query: VECTOR, candidates: [] }; } },
    budget: { contextTokens: 16384, countPromptTokens: () => 100 }, validateBeforeSend: () => true,
    semanticMode: 'subject-relation-v1', structuredOutput: 'json-schema-v1' };
  const openFormation = () => createPerceptualMemoryFormation({ cycle: perception, store, run, formation: formationConfig, bindTraceProducer: bindSyntheticTraceProducer,
    permissions: { transientRawText: true, publish: true, invalidate: true, recall: true } });
  let formation = openFormation();
  const raw = createRawTextHttpPortWithDiagnostics(rawConfig, { fetch: async (_url, init) => {
    hostWires.push(JSON.parse(init!.body as string) as WireRequest); return reply(nextAnswer);
  } });
  const memory = createLinuxMemoryAdmission({ minimumAvailableBytes: 1024, maxSampleAgeMs: 1000 },
    { platform: 'linux', clock: mono.read, readMeminfo: () => 'MemTotal: 8388608 kB\nMemAvailable: 4194304 kB\n' });
  const worker = createAnchoredLiveChoiceWorker({ vault, raw: raw.port, memory,
    limits: { total: 16, hourly: 16, daily: 16 }, clock: mono.read });
  const openService = () => createChatHttpService({ publicOrigin: 'https://synthetic.invalid',
    sender: { id: 'sender', displayName: 'Synthetic' }, channel: { id: 'channel', displayName: 'Synthetic' },
    clock: { wall: wall.read, monotonic: mono.read } });
  let service = openService();
  const self = createSubjectSelfModelCore({ identity: { coreId: 'synthetic-k5-self', scopeIdentity: WHO, primaryLanguage: 'en', facts: [] } });
  const embedded: CognitiveEmbeddingRequest[] = [];
  // A declared synthetic policy fixture, with no fitted weights or E5 invocation.
  const calibration = { status: 'QUALIFIED' as const, minimumTopScore: .1, minimumGap: 0, counts: null };
  const cognitive: CognitiveCycleConfig = {
    context: { strategy: 'structured', maxInputTokens: 8192, maxMessageBytes: 32768, tokenizerId: 'synthetic-message-count',
      countMessages(messages) { counted.push(JSON.stringify(messages)); return messages.length; } },
    self: () => self.context({ kind: 'identity' }), perception: perception.port,
    decision: { parameters: { ...MODEL_ONLY_DECISION_POLICY, selection: 'top' }, seed: 11,
      read: () => ({ modulation: { explorationTemperature: .5, proactiveThreshold: .5, restBias: .5, verbosity: .5, riskAversion: .5 }, initiative: false }) },
    recall: { scope: 'native-4', modelId: 'synthetic-fixed-vector-contract', limit: 4,
      policy: { version: 1, featureSchema: 'memory-hybrid-bm25-dense-metadata-v1', coefficients: Array(10).fill(0),
        centers: Array(9).fill(0), scales: Array(9).fill(1), calibration: { lexical: calibration, dense: calibration, hybrid: calibration } },
      encode(request) { assert.equal(request.validateBeforeSend(), true); embedded.push(request);
        return Promise.resolve({ query: VECTOR, candidates: request.candidates.map(c => ({ ref: c.ref, embedding: VECTOR })) }); } },
  };
  const openHost = () => createAnchoredPublishedMemoryLiveDeliveryHost({ worker, run, identity: WHO, service,
    route: { lease: 'k5-route', senderId: 'sender', channelId: 'channel', decide: true, takeInput: true, express: true },
    contextGrant: { purpose: 'PUBLISHED_MEMORY_FOR_EXPLICIT_LIVE_CHOICE', refs: [], read: true, choiceUse: true, disclosure: 'NONE' },
    timeoutMs: 5000, clock: mono.read, cognitiveCycle: cognitive });
  let host = openHost();
  function explicitlyBeginNextRun() {
    formation.close(); host.close(); service.owner.close();
    // Native live service binding is once per instance; a new run gets a fresh local service.
    run = store.beginRun(store.scope(scope.id)); service = openService(); formation = openFormation(); host = openHost();
  }
  t.after(() => { formation.close(); host.close(); perception.close(); service.owner.close(); memory.close(); vault.close(); authority.close(); });
  function hear(content: string) {
    seq++; historyIndex++;
    assert.equal(perception.receive({ iface: EDGE_IFACE, kind: 'observed', sense: 'mic', body_id: 'body', session: 'session', seq,
      artifact: { asr: 'synthetic-asr' }, label_ns: 'synthetic', calib: { asr: null }, t_start: 99, t_end: 100,
      clock: 'edge', clock_unc: 0, valid_until: null, stage: 'final', segment: seq, content, confidence: .8,
      alternatives: [], lang: 'zh', affect_other: null, events: [], track_id: null, speaker_hyp: null,
      addressed: { value: 'to_her', confidence: .9 }, retain: 'text', self_output: false, raw_ref: null }).outcome, 'ADMITTED');
  }
  async function form(content = '甲在蓝屋', statement = OLD, op: FormationItem['op'] = 'assert', targets: readonly SourceRef[] = []) {
    hear(content);
    formationItems = [{ id: 0, op, kind: 'fact', statement, validFrom: DAY, validTo: null,
      evidence: [{ turn: 0, quote: content }], targets: [], semantics: { subject: { text: '甲', kind: 'named' },
        relation: '位置', value: { kind: 'text', text: statement.includes('绿屋') ? '绿屋' : '蓝屋', unit: null },
        polarity: 'positive', modality: 'asserted' } }];
    const candidate = await formation.form({ historyIndex, requestId: 'form-' + historyIndex, language: 'zh', date: DAY,
      targetSourceRefs: targets, signal: new AbortController().signal });
    assert.equal(candidate.status, 'FORMED_NOT_PUBLISHED'); return candidate as PerceptualMemoryCandidate;
  }
  function approve(candidate: PerceptualMemoryCandidate, invalidations: readonly { itemId: number; sourceRef: SourceRef }[] = [], itemIds: readonly number[] = [0]) {
    const receipt = formation.approve({ candidateSha256: candidate.candidateSha256, itemIds, invalidations });
    assert('results' in receipt); return receipt;
  }
  const bindingInput = (candidate: PerceptualMemoryCandidate): PerceptualMemoryChoiceInput => ({ store, run, host, record: candidate.record,
    itemRoles: [{ itemId: 0, role: 'adoptedConclusion' }], disclosure: 'NONE' });
  async function call(selection: WorkingStateSelection, option: DecisionOption = 'SILENT', payloads: DecisionV5['payloads'] = {}) {
    nextAnswer = wire(option, payloads);
    const result = await host.considerCognitive({ requestId: 'native-choice-' + ++operation, selection });
    await idle(host); return result;
  }
  return { directory, store, scope, get run() { return run; }, get host() { return host; }, get formation() { return formation; },
    form, approve, bindingInput, call, explicitlyBeginNextRun, hostWires, formationWires, counted, embedded,
    hear, perception, formationConfig, get historyIndex() { return historyIndex; },
    get sends() { return sends; }, empty: () => host.select(empty()) };
}

async function recallAndConsume(f: ReturnType<typeof fixture>, binding: Pick<ReturnType<typeof bindPerceptualMemoryChoice>, 'select' | 'refs'>, statement: string) {
  const first = await f.call(binding.select(), 'RECALL', { RECALL: { query: '甲的位置' } });
  assert.equal(first.kind === 'SELECTED' && first.option, 'RECALL');
  if (first.kind !== 'SELECTED' || first.option !== 'RECALL') assert.fail();
  assert.deepEqual(f.host.readRecallCandidates(first.candidates), binding.refs);
  assert.deepEqual(context(f.hostWires.at(-1)!).memory, [], 'grant/PWS alone must not masquerade as a recalled body');
  const next = await f.call(binding.select());
  assert.equal(next.kind === 'SELECTED' && next.option, 'SILENT');
  const items = context(f.hostWires.at(-1)!).memory;
  assert.deepEqual(items.map(({ id, text, citations }) => ({ id, text, citations })),
    [{ id: cite(binding.refs[0]!), text: statement, citations: [cite(binding.refs[0]!)] }]);
  assert(f.counted.includes(JSON.stringify(f.hostWires.at(-1)!.messages)), 'the exact outbound memory-bearing request was counted');
  assert.equal(f.sends, 0);
}

test('approved native publication reaches actual V5 RECALL and the next serialized Host request', async t => {
  const f = fixture(t), candidate = await f.form();
  assert.equal(f.formationWires.length, 1); assert.equal(f.store.readPerceptualMemoryReceipt(f.run, candidate.record), null);
  assert.throws(() => bindPerceptualMemoryChoice(f.bindingInput(candidate)), /NOT_PUBLISHED/);
  assert.equal(f.hostWires.length, 0);
  const receipt = f.approve(candidate), stored = f.store.read(f.run, receipt.results[0]!.ref)!;
  assert.equal(stored.statement, OLD); assert.equal(stored.trace!.qualification, 'MODEL_CLAIMS_NOT_VERIFIED');
  assert(stored.trace?.version === 1);
  assert.deepEqual(stored.trace!.source, candidate.record);
  const binding = bindPerceptualMemoryChoice(f.bindingInput(candidate));
  assert.deepEqual(binding.refs, [receipt.results[0]!.ref]); assert.deepEqual(binding.sourceRef, receipt.sourceRef);
  assert.deepEqual(binding.slots.adoptedConclusion, receipt.results[0]!.ref);
  await recallAndConsume(f, binding, OLD);
  assert.equal(f.embedded.length, 1); assert.deepEqual(f.embedded[0]!.candidates, [{ ref: receipt.results[0]!.ref, text: OLD }]);
  writeFileSync(join(f.directory, 'actual-host-requests.json'), JSON.stringify(f.hostWires, null, 2) + '\n');
});

test('approved correction fences the old run; an explicit new Host consumes the replacement and withdrawal closes both', async t => {
  const f = fixture(t), old = await f.form(), original = f.approve(old), binding = bindPerceptualMemoryChoice(f.bindingInput(old));
  await recallAndConsume(f, binding, OLD);
  const corrected = await f.form('甲在绿屋', NEW, 'correct', [original.sourceRef]);
  assert.equal(f.store.readPerceptualMemoryReceipt(f.run, old.record)!.currentStatus, 'active', 'a model correction is not approval');
  const oldSelection = binding.select(), oldRun = f.run;
  const replacement = f.approve(corrected, [{ itemId: 0, sourceRef: original.sourceRef }]);
  assert.throws(() => binding.select(), /STALE_RUN/);
  const before = f.hostWires.length, refused = await f.call(oldSelection);
  assert.notEqual(refused.kind, 'SELECTED'); assert.equal(f.hostWires.length, before);

  // This is an explicit trusted owner step, never a binder/Host auto-resume.
  f.explicitlyBeginNextRun(); assert(f.run.runtimeEpoch > oldRun.runtimeEpoch);
  assert.equal(f.store.readPerceptualMemoryReceipt(f.run, old.record)!.currentStatus, 'revoked');
  assert.equal(f.store.read(f.run, original.results[0]!.ref), null);
  assert.throws(() => bindPerceptualMemoryChoice(f.bindingInput(old)), /REVOKED/);
  const rebound = bindPerceptualMemoryChoice(f.bindingInput(corrected));
  await recallAndConsume(f, rebound, NEW);
  assert(!JSON.stringify(context(f.hostWires.at(-1)!)).includes(OLD));
  const replacementSelection = rebound.select();
  const withdrawal = await f.form('不要再记住甲的位置', NEW, 'withdraw', [replacement.sourceRef]);
  const withdrawn = f.approve(withdrawal, [{ itemId: 0, sourceRef: replacement.sourceRef }], []);
  assert.deepEqual(withdrawn.results, []); assert.throws(() => rebound.select(), /STALE_RUN/);
  const count = f.hostWires.length, afterWithdrawal = await f.call(replacementSelection);
  assert.notEqual(afterWithdrawal.kind, 'SELECTED'); assert.equal(f.hostWires.length, count);
  f.explicitlyBeginNextRun();
  assert.equal(f.store.read(f.run, original.results[0]!.ref), null);
  assert.equal(f.store.read(f.run, replacement.results[0]!.ref), null);
  assert.throws(() => bindPerceptualMemoryChoice(f.bindingInput(old)), /REVOKED/);
  assert.throws(() => bindPerceptualMemoryChoice(f.bindingInput(corrected)), /REVOKED/);
  assert.throws(() => bindPerceptualMemoryChoice(f.bindingInput(withdrawal)), /ITEM_NOT_APPROVED/);
  assert.equal((await f.call(f.empty())).kind, 'SELECTED');
  assert.deepEqual(context(f.hostWires.at(-1)!).memory, []);
});

test('the full native locator and explicit approved item roles are checked before replacing a grant', async t => {
  const f = fixture(t), candidate = await f.form(); f.approve(candidate);
  const original = f.bindingInput(candidate);
  assert.throws(() => bindPerceptualMemoryChoice({ ...original, record: { ...candidate.record, contentSha256: 'f'.repeat(64) } }), /SOURCE_MISMATCH/);
  assert.throws(() => bindPerceptualMemoryChoice({ ...original, itemRoles: [{ itemId: 1, role: 'goal' }] }), /ITEM_NOT_APPROVED/);
  assert.throws(() => bindPerceptualMemoryChoice({ ...original, itemRoles: [] }));
  assert.throws(() => bindPerceptualMemoryChoice({ ...original, itemRoles: [{ itemId: 0, role: 'goal' }, { itemId: 0, role: 'goal' }] }), /DUPLICATE_ROLE/);
  assert.equal(f.hostWires.length, 0);
  await recallAndConsume(f, bindPerceptualMemoryChoice(original), OLD);
});

test('NONE disclosure remains private and the binder never enables speech', async t => {
  const f = fixture(t), candidate = await f.form(); f.approve(candidate);
  const binding = bindPerceptualMemoryChoice(f.bindingInput(candidate));
  await recallAndConsume(f, binding, OLD);
  const result = await f.call(binding.select(), 'SPEAK', { SPEAK: { mode: 'SAY', say: 'Synthetic private statement.' } });
  assert.notEqual(result.kind === 'SELECTED' && result.option, 'SPEAK'); assert.equal(f.sends, 0);
});

test('grant replacement retires prior PWS selections without the binder regranting them', async t => {
  const f = fixture(t), candidate = await f.form(); f.approve(candidate);
  const binding = bindPerceptualMemoryChoice(f.bindingInput(candidate)), oldSelection = binding.select();
  f.host.replaceContextGrant({ purpose: 'PUBLISHED_MEMORY_FOR_EXPLICIT_LIVE_CHOICE', refs: [], read: true, choiceUse: true, disclosure: 'NONE' });
  assert.throws(() => binding.select());
  const before = f.hostWires.length, result = await f.call(oldSelection);
  assert.notEqual(result.kind, 'SELECTED'); assert.equal(f.hostWires.length, before);
});


async function publishNativeDialogue(f: ReturnType<typeof fixture>) {
  const fromHistoryIndex = f.historyIndex + 1;
  f.hear('Rin lives in Kyoto.'); f.hear('Correction: Rin lives in Osaka.');
  const pin: NightPreSleepCopy = { kind: 'PRE_SLEEP_SELF_COPY', referenceDigest: '1'.repeat(64),
    snapshotDigest: '2'.repeat(64), receiptDigest: '3'.repeat(64) };
  const rawConfig: RawTextHttpConfig = { endpoint: 'https://synthetic.invalid/v1/chat/completions',
    protocol: 'openai-chat-completions', model: 'synthetic-frozen-current-self', maxTokens: 4096 };
  const wires: WireRequest[] = [];
  const raw = createRawTextHttpPortWithDiagnostics(rawConfig, { fetch: async (_url, init) => {
    const wire = JSON.parse(init!.body as string), payload = JSON.parse(wire.messages[1].content); wires.push(wire);
    const schema = wire.response_format?.json_schema?.name;
    const semantics = (city: string) => ({ subject: { text: 'Rin', kind: 'named' }, relation: 'lives in',
      value: { kind: 'text', text: city, unit: null }, polarity: 'positive', modality: 'asserted' });
    const response = schema === 'night_clean_v1' ? { version: 1, eligibleTurns: [0, 1] }
      : schema === 'night_audit_v1' ? { version: 1, approvedItemIds: [1], invalidations: [] }
      : { version: 1, dialogueId: payload.dialogue.dialogueId, items: [
        { id: 0, op: 'assert', kind: 'fact', statement: 'Rin lives in Kyoto', validFrom: DAY, validTo: null,
          targets: [], evidence: [{ turn: 0, quote: 'Rin lives in Kyoto.' }], semantics: semantics('Kyoto') },
        { id: 1, op: 'correct', kind: 'fact', statement: 'Rin lives in Osaka', validFrom: DAY, validTo: null,
          targets: [0], evidence: [{ turn: 0, quote: 'Rin lives in Kyoto.' }, { turn: 1, quote: 'Rin lives in Osaka.' }],
          semantics: semantics('Osaka') },
      ] };
    return new Response(JSON.stringify({ choices: [{ index: 0, finish_reason: 'stop',
      message: { role: 'assistant', content: JSON.stringify(response) } }] }), { headers: { 'content-type': 'application/json' } });
  } });
  const { rawText: _raw, rawConfig: _config, validateBeforeSend: _guard, onDiagnostic: _diagnostic, ...formation } = f.formationConfig;
  const owner = createNativeNightOwner({ cycle: f.perception, store: f.store, run: f.run,
    dialogue: { fromHistoryIndex, untilHistoryIndex: null, dialogueId: 'native-choice-dialogue', language: 'en', date: DAY },
    permissions: { transientRawText: true, publish: true, invalidate: false }, targetSourceRefs: [], formation,
    source: {
      freezeCurrent() { return { operationId: 'freeze-choice',
        result: Promise.resolve({ operationId: 'freeze-choice', referenceDigest: pin.referenceDigest, value: pin }),
        settled: Promise.resolve({ operationId: 'freeze-choice', status: 'PHYSICALLY_SETTLED', receiptDigest: '4'.repeat(64) }), cancel() {} }; },
      bind() { return { reference: pin, rawText: raw.port, rawConfig, current: () => true,
        settled: operationId => Promise.resolve({ operationId, status: 'PHYSICALLY_SETTLED', receiptDigest: '5'.repeat(64) }), cancel() {} }; },
    } });
  const freeze = owner.freezeCurrent({ run: f.run, requestId: 'native-choice-night', referenceDigest: pin.referenceDigest });
  await freeze.result; await freeze.settled;
  const light = owner.light!({ run: f.run, requestId: 'native-choice-night', reference: pin });
  const result = (await light.result).value; await light.settled;
  assert.equal(wires.length, 3); assert.equal(result.publishedRefs.length, 1);
  assert(result.records, 'native owner must hand back the original dialogue locators, not just published refs');
  const receipt = f.store.readDialogueMemoryReceipt(f.run, result.records)!;
  assert.equal(receipt.sourceRefs.length, 2); assert.equal(receipt.results[0]!.itemId, 1);
  const input = { store: f.store, run: f.run, host: f.host, records: result.records,
    itemRoles: [{ itemId: 1, role: 'adoptedConclusion' as const }], disclosure: 'NONE' as const };
  return { result, receipt, input };
}
test('V2 native Light approval binds original multi-source receipt, V5 RECALL and next actual Host request', async t => {
  const f = fixture(t), light = await publishNativeDialogue(f);
  const binding = choiceBindings.bindDialogueMemoryChoice(light.input);
  assert.deepEqual(binding.sourceRefs, light.receipt.sourceRefs); assert.deepEqual(binding.refs, light.result.publishedRefs);
  await recallAndConsume(f, binding, 'Rin lives in Osaka');
  assert.equal(JSON.stringify(context(f.hostWires.at(-1)!)).includes('Rin lives in Kyoto'), false);
  assert.equal(f.store.read(f.run, binding.refs[0]!)!.trace!.qualification, 'MODEL_CLAIMS_NOT_VERIFIED');
});
test('V2 binding rejects changed/full-locator subset, reversed records and unapproved item before a grant replacement', async t => {
  const f = fixture(t), light = await publishNativeDialogue(f), input = light.input;
  assert.throws(() => choiceBindings.bindDialogueMemoryChoice({ ...input, records: [input.records[0]!] }), /NOT_PUBLISHED/);
  assert.throws(() => choiceBindings.bindDialogueMemoryChoice({ ...input, records: [...input.records].reverse() }));
  assert.throws(() => choiceBindings.bindDialogueMemoryChoice({ ...input, records: input.records.map((r, i) => i === 0 ? { ...r, contentSha256: 'f'.repeat(64) } : r) }), /IDEMPOTENCY_CONFLICT|SOURCE_MISMATCH/);
  assert.throws(() => choiceBindings.bindDialogueMemoryChoice({ ...input, itemRoles: [{ itemId: 0, role: 'goal' }] }), /ITEM_NOT_APPROVED/);
  assert.throws(() => choiceBindings.bindDialogueMemoryChoice({ ...input, itemRoles: [] }));
  assert.equal(f.hostWires.length, 0);
  await recallAndConsume(f, choiceBindings.bindDialogueMemoryChoice(input), 'Rin lives in Osaka');
});
test('V2 source revocation fences selected recall and never auto-rebinds a new run', async t => {
  const f = fixture(t), light = await publishNativeDialogue(f), binding = choiceBindings.bindDialogueMemoryChoice(light.input);
  await recallAndConsume(f, binding, 'Rin lives in Osaka'); const selected = binding.select();
  f.store.revoke(f.run, light.receipt.sourceRefs[1]!);
  assert.throws(() => binding.select(), /STALE_RUN/);
  const calls = f.hostWires.length; assert.notEqual((await f.call(selected)).kind, 'SELECTED'); assert.equal(f.hostWires.length, calls);
  f.explicitlyBeginNextRun();
  assert.throws(() => choiceBindings.bindDialogueMemoryChoice({ ...light.input, run: f.run, host: f.host }), /REVOKED/);
  assert.equal((await f.call(f.empty())).kind, 'SELECTED'); assert.deepEqual(context(f.hostWires.at(-1)!).memory, []);
});
