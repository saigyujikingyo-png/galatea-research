import { bindSyntheticTraceProducer } from './fixtures/trace-producer.ts';
import assert from 'node:assert/strict';
import childProcess from 'node:child_process';
import type { SpawnSyncOptionsWithStringEncoding } from 'node:child_process';
import { createHash } from 'node:crypto';
import { mkdirSync, mkdtempSync, readFileSync, readdirSync, writeFileSync } from 'node:fs';
import { syncBuiltinESMExports } from 'node:module';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import { fileURLToPath } from 'node:url';
import test from 'node:test';
import type { TestContext } from 'node:test';
import { generateKeySet } from '../src/anchored-codec.ts';
import { createPerceptualDriver } from '../src/perceptual-driver.ts';
import { withWakingTurnMemory } from '../examples/cp1-waking-turn-memory.ts';
import { chooseWakingMemoryItem, openWakingMemory } from '../examples/cp1-waking-memory-profile.ts';
import type { DayRecallConfig } from '../src/perceptual-day-memory.ts';
import type { AnchoredPublishedMemoryLiveDeliveryHost } from '../src/anchored-published-memory-live-choice-host.ts';
import { createCp1LocalBindings } from '../src/cp1-local-bindings.ts';
import type { Cp1LocalBindings, Cp1LocalBindingsConfig } from '../src/cp1-local-bindings.ts';
import { STUDENT_TARGET } from '../src/corpus-teacher-types.ts';
import { MODEL_ONLY_DECISION_POLICY } from '../src/cognitive-decision-policy.ts';
import { DECISION_OPTIONS } from '../src/cognitive-decision-codec.ts';
import type { DecisionOption } from '../src/cognitive-decision-codec.ts';
import type { DecisionV5 } from '../src/cognitive-effector-decision.ts';
import type { CognitiveEmbeddingRequest } from '../src/cognitive-cycle-runtime.ts';
import type { RunTicket, SourceRef } from '../src/contracts.ts';
import { EDGE_IFACE } from '../src/edge-percept-contract.ts';
import type { FormationEncoderIdentity, FormationItem, MemoryFormationConfig } from '../src/memory-formation.ts';
import type { PerceptualMemoryCandidate, PerceptualMemoryFormationConfig } from '../src/perceptual-memory-formation.ts';
import { createRawTextHttpPortWithDiagnostics } from '../src/raw-text-http.ts';
import type { RawTextHttpConfig, RawTextMessage } from '../src/raw-text-http.ts';
import type { WorkingStateSelection } from '../src/private-working-state.ts';

// The actual CP1 constructor owns the journal, vault, Store, native Self, PWS, Host and
// request serializer. Only model responses, embedding vectors and the tokenizer
// subprocess response are synthetic. No real tokenizer/model/device or quality claim.
const OLD = '甲的位置是蓝屋', NEW = '甲的位置是绿屋';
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
function fixture(t: TestContext, enabled = true, permissions: PerceptualMemoryFormationConfig['permissions'] = PERMISSIONS,
  options: Readonly<{ dayRecall?: DayRecallConfig; retainIntradayPercept?: import('../src/intraday-percepts.ts').IntradayRetention;
    coldRoot?: string; priorRun?: RunTicket }> = {}) {
  const root = options.coldRoot ?? mkdtempSync(join(tmpdir(), 'cp1-perceptual-memory-')), runDirectory = join(root, 'run');
  if (!options.priorRun) {
    writeFileSync(join(root, 'INDEX.json'), JSON.stringify({ synthetic: true, retain: true, scope: 'actual CP1 optional memory' }) + '\n');
    mkdirSync(runDirectory);
  }
  t.diagnostic('retained synthetic fixture: ' + root);
  const sessionPrefix = options.coldRoot === undefined ? 'session-' : 'session-' + process.env.CP1_SYNTHETIC_DAY_PHASE + '-';
  const hostWires: WireRequest[] = [], formationWires: WireRequest[] = [], counted: RawTextMessage[][] = [], embedded: CognitiveEmbeddingRequest[] = [];
  let formationItems: unknown[] = [], answer = wire('SILENT'), sends = 0, operation = 100 * (options.priorRun?.runtimeEpoch ?? 0),
    session = options.priorRun?.runtimeEpoch ?? 0, seq = 0, historyIndex = -1;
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
  const calibration = { status: 'QUALIFIED' as const, minimumTopScore: .1, minimumGap: 0, counts: null };
  const memoryConfig: NonNullable<Cp1LocalBindingsConfig['perceptualMemory']> = { formation, permissions, bindTraceProducer: bindSyntheticTraceProducer,
    ...(options.retainIntradayPercept ? {retainIntradayPercept: options.retainIntradayPercept} : {}),
    ...(options.dayRecall === undefined ? {} : { dayRecall: options.dayRecall }), recall: {
    scope: 'native-4', modelId: 'synthetic-fixed-vector-contract', limit: 4,
    policy: { version: 1, featureSchema: 'memory-hybrid-bm25-dense-metadata-v1', coefficients: Array(10).fill(0),
      centers: Array(9).fill(0), scales: Array(9).fill(1), calibration: { lexical: calibration, dense: calibration, hybrid: calibration } },
    async encode(request) { assert.equal(request.validateBeforeSend(), true); embedded.push(request);
      return { query: VECTOR, candidates: request.candidates.map(c => ({ ref: c.ref, embedding: VECTOR })) }; },
  } };
  const keys = options.coldRoot === undefined ? generateKeySet() : { version: 2 as const, keyEpoch: 1,
    storageDEK: new Uint8Array(32).fill(41), ingressKey: new Uint8Array(32).fill(52) }; // synthetic process-independent fixture only
  let config: Cp1LocalBindingsConfig = { mode: 'create', run: null, runDirectory,
    authority: { mode: 'create', directory: join(root, 'authority'), authorityId: 'synthetic-authority', custodyDomain: 'synthetic-custody' },
    vault: { vaultId: 'synthetic-vault', identity: 'synthetic-instance', storageDomain: 'synthetic-storage', keys, maxCalls: 16, schemaVersion: 3 },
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
    ...(enabled ? { perceptualMemory: memoryConfig } : {}) };
  if (options.priorRun) config = { ...config, mode: 'open', run: options.priorRun, authority: { ...config.authority, mode: 'open' } };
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
    const link = bindings.perception.receive({ iface: EDGE_IFACE, kind: 'link_echo', body_id: 'body', session: sessionPrefix + session,
      seq, nonce: bindings.perception.probe().nonce, clocks: { edge: 100 } });
    assert.equal(link.outcome, 'ADMITTED', JSON.stringify(link));
  }
  t.after(async () => { try { await bindings?.close(); } finally { globalThis.fetch = originalFetch; counter.mock.restore(); syncBuiltinESMExports(); } });
  open();
  function records() { return readFileSync(observationPath, 'utf8').trim().split('\n').map(line => JSON.parse(line)); }
  async function reopen() {
    const priorRun = records().find(row => row.phase === 'START').run as RunTicket;
    await bindings.close(); config = { ...config, mode: 'open', run: priorRun, authority: { ...config.authority, mode: 'open' } }; open();
    assert(records().find(row => row.phase === 'START').run.runtimeEpoch > priorRun.runtimeEpoch);
  }
  function heard(content = '甲在蓝屋', receiver: Pick<Cp1LocalBindings['perception'], 'receive'> = bindings.perception) {
    seq++; historyIndex++;
    assert.equal(receiver.receive({ iface: EDGE_IFACE, kind: 'observed', sense: 'mic', body_id: 'body', session: sessionPrefix + session, seq,
      artifact: { asr: 'synthetic-asr' }, label_ns: 'synthetic', calib: { asr: null }, t_start: 99, t_end: 100,
      clock: 'edge', clock_unc: 0, valid_until: null, stage: 'final', segment: seq, content, confidence: .8,
      alternatives: [], lang: 'zh', affect_other: null, events: [], track_id: null, speaker_hyp: null,
      addressed: { value: 'to_her', confidence: .9 }, retain: 'text', self_output: false, raw_ref: null }).outcome, 'ADMITTED');
  }
  function formInput(targetSourceRefs: readonly SourceRef[] = []) { return { historyIndex, requestId: 'form-' + historyIndex,
    language: 'zh' as const, date: new Date(Date.now()).toISOString().slice(0, 10), targetSourceRefs, signal: new AbortController().signal }; }
  function prepareFormation(content: string, statement: string, op: FormationItem['op'] = 'assert') {
    formationItems = [{ id: 0, op, kind: 'fact', statement, validFrom: formInput().date, validTo: null,
      evidence: [{ turn: 0, quote: content }], targets: [], semantics: { subject: { text: '甲', kind: 'named' }, relation: '位置',
        value: { kind: 'text', text: statement.match(/(?:绿|蓝|紫|白|红|黄)屋/u)?.[0] ?? '蓝屋', unit: null }, polarity: 'positive', modality: 'asserted' } }];
  }
  async function form(content = '甲在蓝屋', statement = OLD, op: FormationItem['op'] = 'assert', targets: readonly SourceRef[] = []) {
    heard(content);
    prepareFormation(content, statement, op);
    const result = await bindings.perceptualMemory!.form(formInput(targets));
    assert.equal(result.status, 'FORMED_NOT_PUBLISHED'); return result as PerceptualMemoryCandidate;
  }
  function approve(candidate: PerceptualMemoryCandidate, invalidations: readonly { itemId: number; sourceRef: SourceRef }[] = [], itemIds: readonly number[] = [0]) {
    const result = bindings.perceptualMemory!.approve({ candidateSha256: candidate.candidateSha256, itemIds, invalidations });
    assert('results' in result); return result;
  }
  const bindInput = (candidate: PerceptualMemoryCandidate) => ({ record: candidate.record, itemRoles: [{ itemId: 0, role: 'adoptedConclusion' as const }] });
  const bind = (candidate: PerceptualMemoryCandidate) => bindings.perceptualMemory!.bind(bindInput(candidate));
  async function call(option: DecisionOption = 'SILENT', payloads: DecisionV5['payloads'] = {}, selection?: WorkingStateSelection) {
    answer = wire(option, payloads);
    const result = await bindings.host.considerCognitive({ requestId: sessionPrefix + 'cp1-memory-' + ++operation, selection: selection ?? bindings.select() });
    const native = bindings.host as AnchoredPublishedMemoryLiveDeliveryHost;
    for (let i = 0; i < 100 && native.snapshot().actualPending; i++) await new Promise<void>(resolve => setImmediate(resolve));
    assert.equal(native.snapshot().actualPending, false); return result;
  }
  return { root, get bindings() { return bindings; }, hostWires, formationWires, counted, embedded, form, approve, bind, bindInput, heard, prepareFormation, formInput, call, reopen,
    get sends() { return sends; }, records };
}
async function recallAndConsume(f: ReturnType<typeof fixture>, ref: SourceRef, statement: string) {
  const result = await f.call('RECALL', { RECALL: { query: '甲的位置' } });
  assert.equal(result.kind === 'SELECTED' && result.option, 'RECALL');
  assert.deepEqual(context(f.hostWires.at(-1)!).memory, []);
  assert.equal((await f.call()).kind, 'SELECTED');
  assert.deepEqual(context(f.hostWires.at(-1)!).memory.map(({ id, text, citations }) => ({ id, text, citations })),
    [{ id: citation(ref), text: statement, citations: [citation(ref)] }]);
  assert(f.counted.some(messages => JSON.stringify(messages) === JSON.stringify(f.hostWires.at(-1)!.messages)));
}

test('actual CP1 local memory capability forms, approves, binds and feeds V5 RECALL into the next request', async t => {
  const f = fixture(t); assert.deepEqual(Object.keys(f.bindings.perceptualMemory!).sort(), ['approve', 'bind', 'bindDialogue', 'discard', 'form', 'intraday', 'intradayPercepts', 'withholdIntradayPercept']);
  assert.equal(f.hostWires.length + f.formationWires.length + f.counted.length, 0);
  const candidate = await f.form(); assert.equal(f.formationWires.length, 1); assert.equal(f.hostWires.length, 0);
  assert.throws(() => f.bind(candidate), /NOT_PUBLISHED/);
  const receipt = f.approve(candidate), bound = f.bind(candidate); assert.deepEqual(bound.refs, [receipt.results[0]!.ref]);
  assert.deepEqual(bound.sourceRef, receipt.sourceRef);
  const first = await f.call('RECALL', { RECALL: { query: '甲的位置' } });
  assert.equal(first.kind === 'SELECTED' && first.option, 'RECALL'); assert.deepEqual(context(f.hostWires.at(-1)!).memory, []);
  assert.throws(() => f.bindings.perceptualMemory!.bind({ ...f.bindInput(candidate), record: { ...candidate.record, contentSha256: 'f'.repeat(64) } }), /SOURCE_MISMATCH/);
  assert.equal((await f.call()).kind, 'SELECTED');
  assert.deepEqual(context(f.hostWires.at(-1)!).memory.map(({ id, text, citations }) => ({ id, text, citations })),
    [{ id: citation(receipt.results[0]!.ref), text: OLD, citations: [citation(receipt.results[0]!.ref)] }]);
  assert(f.counted.some(messages => JSON.stringify(messages) === JSON.stringify(f.hostWires.at(-1)!.messages)));
  assert.equal(f.embedded.length, 1); assert.deepEqual(f.embedded[0]!.candidates, [{ ref: receipt.results[0]!.ref, text: OLD }]);
  assert.equal(f.sends, 0); writeFileSync(join(f.root, 'actual-cp1-requests.json'), JSON.stringify(f.hostWires, null, 2) + '\n');
});

test('default CP1 exposes no memory capability, performs no implicit work and keeps its empty memory context', async t => {
  const f = fixture(t, false); assert.equal(Object.hasOwn(f.bindings, 'perceptualMemory'), false);
  f.heard(); assert.equal(f.hostWires.length + f.formationWires.length + f.counted.length, 0);
  assert.equal((await f.call()).kind, 'SELECTED'); assert.equal(f.hostWires.length, 1);
  assert.deepEqual(context(f.hostWires[0]!).memory, []); assert.equal(f.embedded.length + f.formationWires.length + f.sends, 0);
  assert.equal(f.records()[0].perceptualMemory, undefined);
});

test('CP1 explicit correction and withdrawal fence the old run; explicit reopen never restores its old memory grant', async t => {
  const f = fixture(t), old = await f.form(), original = f.approve(old); f.bind(old);
  await recallAndConsume(f, original.results[0]!.ref, OLD);
  const corrected = await f.form('甲在绿屋', NEW, 'correct', [original.sourceRef]);
  assert.throws(() => f.bind(corrected), /NOT_PUBLISHED/); const stale = f.bindings.select();
  const replacement = f.approve(corrected, [{ itemId: 0, sourceRef: original.sourceRef }]);
  assert.throws(() => f.bindings.select(), /STALE_RUN/);
  const before = f.hostWires.length; assert.notEqual((await f.call('SILENT', {}, stale)).kind, 'SELECTED'); assert.equal(f.hostWires.length, before);
  await f.reopen(); assert.equal((await f.call()).kind, 'SELECTED'); assert.deepEqual(context(f.hostWires.at(-1)!).memory, []);
  assert.throws(() => f.bind(old), /REVOKED/); f.bind(corrected);
  await recallAndConsume(f, replacement.results[0]!.ref, NEW);
  const held = f.bindings.select(), withdrawal = await f.form('不要再记住甲的位置', NEW, 'withdraw', [replacement.sourceRef]);
  assert.deepEqual(f.approve(withdrawal, [{ itemId: 0, sourceRef: replacement.sourceRef }], []).results, []);
  assert.throws(() => f.bindings.select(), /STALE_RUN/);
  const count = f.hostWires.length; assert.notEqual((await f.call('SILENT', {}, held)).kind, 'SELECTED'); assert.equal(f.hostWires.length, count);
  await f.reopen(); assert.throws(() => f.bind(old), /REVOKED/); assert.throws(() => f.bind(corrected), /REVOKED/);
  assert.throws(() => f.bind(withdrawal), /ITEM_NOT_APPROVED/); assert.equal((await f.call()).kind, 'SELECTED');
  assert.deepEqual(context(f.hostWires.at(-1)!).memory, []); assert.equal(f.sends, 0);
});

test('CP1 discard and close retain the original once and candidate lifetime', async t => {
  const f = fixture(t), candidate = await f.form(), capability = f.bindings.perceptualMemory!;
  capability.discard({ candidateSha256: candidate.candidateSha256 }); assert.throws(() => f.approve(candidate), /FORMATION_APPROVAL_MISMATCH/);
  await assert.rejects(() => capability.form(f.formInput()), /PERCEPTUAL_FORM_ALREADY_ATTEMPTED/);
  const pending = await f.form('甲在绿屋', NEW); await f.bindings.close();
  assert.throws(() => capability.bind(f.bindInput(pending)), /PERCEPTUAL_MEMORY_CLOSED/);
  await assert.rejects(() => capability.form(f.formInput()), /PERCEPTUAL_MEMORY_CLOSED/);
  assert.throws(() => f.approve(pending), /FORMATION_APPROVAL_MISMATCH/);
  assert.equal(f.hostWires.length, 0); assert.equal(f.formationWires.length, 2);
});

for (const denied of ['publish', 'recall'] as const) test('CP1 preserves explicit ' + denied + ' permission refusal', async t => {
  const f = fixture(t, true, { ...PERMISSIONS, [denied]: false }), candidate = await f.form();
  if (denied === 'publish') { assert.throws(() => f.approve(candidate), /PERCEPTUAL_MEMORY_PERMISSION/); assert.throws(() => f.bind(candidate), /NOT_PUBLISHED/); }
  else { f.approve(candidate); assert.throws(() => f.bind(candidate), /PERCEPTUAL_MEMORY_PERMISSION/); }
  assert.equal((await f.call()).kind, 'SELECTED'); assert.deepEqual(context(f.hostWires.at(-1)!).memory, []);
  assert.equal(f.embedded.length + f.sends, 0);
});

test('intraday CP1 interference follows the native source across sessions and preserves explicit evidence', async t => {
  const f = fixture(t, true, PERMISSIONS, { dayRecall: { authorizeOriginal: () => true } });
  const first = await f.form('所听到的蓝屋原句', OLD), original = f.approve(first);
  const lookup = () => f.bindings.perceptualMemory!.intraday!({day:'today',limit:16}).find(row => row.ref.id === original.results[0]!.ref.id)!;
  const before = lookup();
  assert.equal(before.precision, 'exact');
  assert.equal(before.qualification, 'MODEL_CLAIMS_NOT_VERIFIED');
  const sourceTime = before.knownAtMs;
  // Enumeration, exact original inspection and a completed but unsupported free lookup do not rehearse evidence.
  f.bind(first);
  assert.equal(f.bindings.perceptualMemory!.dayRecall!.original({record:first.record}).content, '所听到的蓝屋原句');
  assert.equal((await f.call('RECALL',{RECALL:{query:'zzzzzz'}})).kind,'SELECTED');
  assert.equal((await f.call()).kind, 'SELECTED');
  await f.reopen();
  const next = await f.form('再一次收到绿色地点', NEW); f.approve(next);
  assert.notEqual(first.record.session,next.record.session);
  assert(next.record.historyIndex > first.record.historyIndex);
  assert.equal(lookup().precision, 'coarse');
  assert.equal(lookup().exactNote, null);
  assert.equal(lookup().qualification, before.qualification);
  assert.equal(lookup().interference, 1);
  assert.equal(f.bindings.perceptualMemory!.intraday!({day:'today',knownByMs:sourceTime,limit:16})[0]?.precision, 'exact');
  const duplicate = await f.form('同一地点的复述', NEW); f.approve(duplicate);
  assert.equal(lookup().interference, 1);
  f.bind(first);
  assert.equal((await f.call('RECALL',{RECALL:{query:'甲的位置'}})).kind,'SELECTED');
  assert.equal((await f.call()).kind,'SELECTED');
  const wire = f.hostWires.at(-1)!, shown = context(wire).memory.find(item => item.id === citation(before.ref))!;
  assert.equal(JSON.parse(shown.text).precision,'coarse');
  assert(!shown.text.includes('蓝屋') && !shown.text.includes('所听到的'));
  assert(f.counted.some(messages => JSON.stringify(messages) === JSON.stringify(wire.messages)));
  // Previously cited exact words can still be inspected with the independently authorized portal.
  assert.equal(f.bindings.perceptualMemory!.dayRecall!.original({record:first.record}).content, '所听到的蓝屋原句');
  f.approve(await f.form('第三地点','甲的位置是红屋'));
  f.approve(await f.form('第四地点','甲的位置是白屋'));
  assert.equal(lookup().interference, 3);
  assert.equal(lookup().precision, 'coarse', 'a successful delivered retrieval shielded one later distinct event');
  await f.reopen();
  assert.equal(lookup().precision, 'coarse');
  f.approve(await f.form('第五地点','甲的位置是紫屋'));
  assert.equal(lookup().precision, 'gist');
  assert.deepEqual(lookup().ref,before.ref);
  const replacement = await f.form('更正旧位置','甲的位置是黄屋','correct',[original.sourceRef]);
  f.approve(replacement,[{itemId:0,sourceRef:original.sourceRef}]);
  await f.reopen();
  assert.equal(lookup(), undefined);
  assert.equal(f.bindings.perceptualMemory!.intraday!({day:'today',knownByMs:sourceTime,limit:16}).length, 0);
  assert.throws(() => f.bindings.perceptualMemory!.dayRecall!.original({record:first.record}));
});

test('intraday journal precedes formation, serves a distinct bounded recall, and withholds across cold reopen', async t => {
  const schedule = '下周三 14:37 的日程会议确定了吗？', product = '这款产品的私有型号是 X-3902。';
  const allowed = new Set([sha(schedule),sha(product)]);
  const f = fixture(t,true,PERMISSIONS,{retainIntradayPercept:r => r.kind === 'percept_record_ref' && allowed.has(r.contentSha256),
    dayRecall:{claimLookupBudget:1,authorizeOriginal:r => r.contentSha256 === sha(schedule)}});
  const memory = () => f.bindings.perceptualMemory!;
  f.heard(schedule); f.heard(product);
  f.heard('我也直接对你说：私人的产品计划，未授日内保留权。');
  const day = () => memory().intradayPercepts!({day:'today',limit:8});
  const initial = day();
  assert.equal(f.formationWires.length,0); assert.equal(memory().intraday!({day:'today',limit:8}).length,0);
  assert.equal(initial.length,2); assert(initial[0]!.gist.includes('product')); assert(initial[1]!.gist.includes('schedule'));
  assert(!initial.some(e => /X-3902|14:37|下周三/u.test(e.gist)));
  assert.equal((await f.call('RECALL',{RECALL:{query:'上次的日程会议'}})).kind,'SELECTED');
  assert.equal((await f.call()).kind,'SELECTED');
  const recalled = context(f.hostWires.at(-1)!).memory[0]!;
  assert.deepEqual(recalled.citations,[initial[1]!.id]); assert.equal(JSON.parse(recalled.text).basis,'coarse percept');
  assert.equal(JSON.parse(recalled.text).content,initial[1]!.gist);
  // Raw original is granted separately and only for this exact source.
  const quote = async (id:string) => {
    assert.equal((await f.call('RECALL',{RECALL:{query:JSON.stringify({dayPercept:1,id,basis:'original'})}})).kind,'SELECTED');
    assert.equal((await f.call()).kind,'SELECTED');
    return context(f.hostWires.at(-1)!).memory;
  };
  assert.equal(JSON.parse((await quote(initial[1]!.id))[0]!.text).content,schedule);
  assert.deepEqual(await quote(initial[0]!.id),[]);
  // Publish the previously received product without re-ingesting the source.
  f.prepareFormation(product,'合成产品记录');
  const formed = await memory().form({...f.formInput(),historyIndex:1});
  assert.equal(formed.status,'FORMED_NOT_PUBLISHED'); f.approve(formed as PerceptualMemoryCandidate);
  assert.deepEqual(day().map(e => e.id),[initial[1]!.id]); assert.equal(memory().intraday!({day:'today',limit:8}).length,1);
  memory().withholdIntradayPercept!({id:initial[1]!.id});
  assert.deepEqual(day(),[]);
  await f.reopen(); assert.deepEqual(day(),[]);
  assert.throws(() => memory().dayRecall!.originalPercept({id:initial[1]!.id}));
  assert.deepEqual(await quote(initial[1]!.id),[]);
  assert(!JSON.stringify(f.hostWires.at(-1)!.messages).includes(schedule),'withdrawn words must not reappear in recent history');
});

test('intraday passive cue reaches a normal bounded request only for a currently granted note', async t => {
  const f = fixture(t);
  const first = await f.form(), receipt = f.approve(first);
  f.heard('甲的位置请回想');
  assert.equal((await f.call()).kind,'SELECTED');
  assert.deepEqual(context(f.hostWires.at(-1)!).memory,[]);
  f.bind(first);
  f.heard('甲的位置请回想');
  assert.equal((await f.call()).kind,'SELECTED');
  const shown = context(f.hostWires.at(-1)!).memory;
  assert.deepEqual(shown.map(m => [m.text,m.citations]),[[OLD,[citation(receipt.results[0]!.ref)]]]);
  for (const cue of ['昨天甲的位置', '昨日の甲的位置', '甲的位置 on 1999-01-01']) {
    f.heard(cue);
    assert.equal((await f.call()).kind, 'SELECTED');
    assert.deepEqual(context(f.hostWires.at(-1)!).memory, []);
  }
  f.approve(await f.form('之后再听绿屋',NEW));
  const projected = f.bindings.perceptualMemory!.intraday!({day:'today',limit:4});
  assert.equal(projected.find(e => e.ref.id === receipt.results[0]!.ref.id)?.precision,'coarse');
  assert.equal(f.embedded.length,0);
});

test('intraday authorized meeting cue reaches both actual requests while an unrelated medium-term slot is bound', async t => {
  const original = '下周三的重要日程会议'; const f = fixture(t,true,PERMISSIONS,{
    retainIntradayPercept:r => r.kind === 'percept_record_ref' && r.contentSha256 === sha(original),
    dayRecall:{claimLookupBudget:0,authorizeOriginal:() => true}});
  const location = await f.form(); f.approve(location); f.bind(location);
  f.heard(original);
  const event = f.bindings.perceptualMemory!.intradayPercepts!({day:'today',limit:4})[0]!;
  assert.equal((await f.call()).kind,'SELECTED');
  f.heard('那次会议日程');
  assert.equal((await f.call()).kind,'SELECTED');
  const offered = () => context(f.hostWires.at(-1)!).memory;
  const check = (kind: 'passive' | 'active') => {
    const request = f.hostWires.at(-1)!;
    writeFileSync(join(f.root,kind+'-intraday-request.json'), JSON.stringify({source:event.id, request}));
    const memory = offered();
    assert.deepEqual(memory.map(row => row.id),[event.id]);
    assert.equal(JSON.parse(memory[0]!.text).content,event.gist);
    assert(f.counted.some(messages => JSON.stringify(messages) === JSON.stringify(f.hostWires.at(-1)!.messages)));
  };
  check('passive');
  f.heard('昨天那次会议日程');
  assert.equal((await f.call()).kind, 'SELECTED'); assert.deepEqual(offered(), []);
  assert.equal((await f.call('RECALL',{RECALL:{query:'那次会议日程'}})).kind,'SELECTED');
  assert.equal((await f.call()).kind,'SELECTED'); check('active');
  assert.equal((await f.call('RECALL',{RECALL:{query:JSON.stringify({dayPercept:1,id:event.id,basis:'original'})}})).kind,'SELECTED');
  assert.equal((await f.call()).kind,'SELECTED'); assert.deepEqual(offered(),[]);
});

test('intraday competing approved names remain ambiguous and missing exact detail earns no protection', async t => {
  const f = fixture(t,true,PERMISSIONS,{dayRecall:{}});
  const incomplete = await f.form('一条合成记录','甲的位置刚刚有更新。'); const a = f.approve(incomplete);
  f.bind(incomplete);
  assert.equal((await f.call('RECALL',{RECALL:{query:'甲的位置'}})).kind,'SELECTED');
  assert.equal((await f.call()).kind,'SELECTED');
  assert.deepEqual(context(f.hostWires.at(-1)!).memory.map(m => m.text),['甲的位置刚刚有更新。']);
  const other = await f.form('另一条记录',NEW); f.approve(other);
  const memory = f.bindings.perceptualMemory!;
  assert.equal(memory.intraday!({day:'today',limit:4}).find(e => e.ref.id === a.results[0]!.ref.id)?.precision,'coarse');
  memory.dayRecall!.bindEpisodes({items:[{record:incomplete.record,itemId:0,role:'adoptedConclusion'},
    {record:other.record,itemId:0,role:'openQuestion'}]});
  f.heard('甲的位置，上次那个？'); assert.equal((await f.call()).kind,'SELECTED');
  assert.deepEqual(context(f.hostWires.at(-1)!).memory,[]);
  const cycleModule = await import('../src/perceptual-cycle.ts');
  const dayModule = await import('../src/perceptual-day-memory.ts');
  assert.equal('nativeIntradayJournal' in cycleModule,false);
  assert.equal('nativeIntradayBuffer' in dayModule,false);
  assert.equal('withhold' in f.bindings.perception,false);
  assert.equal('consumed' in f.bindings.perception.port,false);
});

test('intraday retention callback cannot return a just-withdrawn source', async t => {
  let withdraw: (() => void) | undefined;
  const f = fixture(t,true,PERMISSIONS,{retainIntradayPercept:() => {
    const once = withdraw; withdraw = undefined; once?.(); return true;
  }});
  f.heard('一条产品消息');
  const memory = f.bindings.perceptualMemory!, read = () => memory.intradayPercepts!({day:'today',limit:8});
  const id = read()[0]!.id;
  withdraw = () => memory.withholdIntradayPercept!({id});
  assert.deepEqual(read(),[]); assert.deepEqual(read(),[]);
});

test('intraday identity stays unresolved and exact protection checks the numerical value really delivered', async t => {
  const f = fixture(t), left = await f.form(); f.approve(left);
  const right = await f.form('另一件合成记录',NEW); f.approve(right);
  const {projectIntradayEvents,deliveredIntradayDetail} = await import('../src/intraday-buffer.ts');
  const names = (a:string,b:string,kind:'named'|'pronoun') => {
    const sources = [left,right].map((candidate,i) => {
      const source = candidate.memories[0]!.trace, subject = {text:i ? b : a,kind};
      return {ref:{id:'synthetic-'+i,revision:1},publishedAtMs:candidate.record.receivedAtMs,
        trace:{...source,semantics:{...source.semantics,subject}}};
    });
    return projectIntradayEvents(sources,{asOfMs:Date.now()})[0]!;
  };
  assert.equal(names('I','I','pronoun').interference,0);
  assert.equal(names('Alice Chen','Alice Wang','named').interference,0);
  const source = names('April','April','named'); assert.equal(source.interference,1);
  const testNumber = (note:string) => deliveredIntradayDetail({...source,precision:'exact',exactNote:note,
    details:{...source.details,value:{kind:'number',precision:'exact',text:'7',unit:'cartons'}}});
  for (const note of ['April counted some cartons','April counted 37 cartons','April counted -7 cartons',
    'April counted 0.7 cartons','April counted 7 boxes and some cartons']) assert.equal(testNumber(note),false,note);
  assert.equal(testNumber('April counted 7 cartons.'),true);
  const has = (note:string,kind:'number'|'text'|'entity',text:string) => deliveredIntradayDetail({
    ...source,precision:'exact',exactNote:note,details:{...source.details,value:{kind,precision:'exact',text,unit:null}}});
  assert.equal(has('April counted 7.','number','7'),true);
  assert.equal(has('April counted 7.1.','number','7'),false);
  assert.equal(has('April read a blueprint.','text','blue'),false);
  assert.equal(has('April saw the New Yorker.','entity','New York'),false);
  for (const decimal of ['9.9999999999999999','-10.0000000000000001','19.9999999999999999','19.5']) {
    const rows = [left,right].map((candidate,i) => {
      const trace = candidate.memories[0]!.trace;
      return {ref:{id:'synthetic-'+i,revision:1},publishedAtMs:candidate.record.receivedAtMs,
        trace:{...trace,semantics:{...trace.semantics,value:{kind:'number' as const,text:i ? '33' : decimal,unit:'kg'}}}};
    });
    const coarse = projectIntradayEvents(rows,{asOfMs:Date.now()})[0]!.details.value!;
    if (decimal === '19.5') assert.deepEqual(coarse.interval,[10,20]);
    else assert.equal(coarse.precision,'category');
  }
});

function runDayChildren(t: TestContext, name: string, phases: readonly (readonly [string, string])[]) {
  const root = mkdtempSync(join(tmpdir(), 'cp1-day-cold-'));
  const preload = 'Date.now = () => Number(process.env.CP1_SYNTHETIC_DAY_WALL);';
  for (const [step, time] of phases) {
    const result = childProcess.spawnSync(process.execPath, ['--import', 'data:text/javascript,' + encodeURIComponent(preload),
      '--test', '--test-name-pattern', name, fileURLToPath(import.meta.url)], {
      encoding: 'utf8', windowsHide: true, timeout: 60000, env: { SystemRoot: process.env.SystemRoot, PATH: process.env.PATH,
        TEMP: tmpdir(), TMP: tmpdir(), TMPDIR: tmpdir(), CP1_SYNTHETIC_DAY_PHASE: step, CP1_SYNTHETIC_DAY_ROOT: root,
        CP1_SYNTHETIC_DAY_WALL: String(Date.parse(time)) } });
    assert.equal(result.error, undefined); assert.equal(result.status, 0, step + '\n' + result.stdout + result.stderr);
  }
  t.diagnostic(phases.length + ' separately launched native CP1 processes in ' + root);
}

const dayColdTest = 'a fresh CP1 process retrieves the previous UTC day and the original Host consumes its selected trace';
test(dayColdTest, async t => {
  const phase = process.env.CP1_SYNTHETIC_DAY_PHASE;
  if (phase === undefined) {
    return runDayChildren(t, dayColdTest, [['write', '2030-04-11T23:59:59Z'], ['read', '2030-04-12T00:00:00Z'],
      ['read-again', '2030-04-12T08:00:00Z']]);
  }
  assert(['write', 'read', 'read-again'].includes(phase));
  const root = process.env.CP1_SYNTHETIC_DAY_ROOT!, handoff = join(root, 'prior-run.json');
  const raw = '听写原词「甲在蓝屋」🌙', privateText = '合成未批准逐字材料';
  const priorRun = phase === 'write' ? undefined : JSON.parse(readFileSync(handoff, 'utf8')) as RunTicket;
  const f = fixture(t, true, PERMISSIONS, { coldRoot: root, ...(priorRun ? { priorRun } : {}),
    dayRecall: { authorizeOriginal: record => record.contentSha256 === sha(raw) } });
  const day = f.bindings.perceptualMemory!.dayRecall!;
  // No locator, definition, raw words or memory ref is carried in this handoff.
  writeFileSync(handoff, JSON.stringify(f.records().find(entry => entry.phase === 'START').run));
  if (phase === 'write') {
    assert.deepEqual(day.page({ day: 'yesterday', limit: 1 }).entries, []);
    const first = await f.form(raw); f.approve(first);
    const second = await f.form('另一来源记录甲在绿屋', NEW); f.approve(second);
    const pending = await f.form(privateText); // Explicitly formed, never approved.
    const page = day.page({ day: 'today', limit: 1 });
    assert.equal(page.next?.utcDay, '2030-04-11'); assert.equal(page.entries[0]!.record.contentSha256, sha(raw));
    const previousWall = Number(process.env.CP1_SYNTHETIC_DAY_WALL);
    process.env.CP1_SYNTHETIC_DAY_WALL = String(previousWall + 500);
    f.heard('同日稍后才被接收的合成记录');
    process.env.CP1_SYNTHETIC_DAY_WALL = String(previousWall);
    assert.equal(day.page({ day: 'today', limit: 8 }).inspected, 3, 'a wall rollback cannot reveal a later receipt');
    process.env.CP1_SYNTHETIC_DAY_WALL = String(previousWall + 500);
    assert.equal(day.page({ day: 'today', limit: 8 }).inspected, 4);
    for (let i = 0; i < 14; i++) f.heard('合成后续轮次' + i);
    const rest = day.page({ day: page.utcDay, cursor: page.next!, limit: 8 });
    assert.equal(rest.inspected, 2); assert.equal(rest.next, null); assert.equal(rest.notPublished, 1);
    assert.equal(rest.entries[0]!.claims[0]!.statement, NEW);
    assert.throws(() => day.original({ record: pending.record }), /NO_CURRENT_APPROVED_CLAIM/);
    assert.throws(() => day.original({ record: second.record }), /ORIGINAL_NOT_AUTHORIZED/);
    assert.equal((await f.call()).kind, 'SELECTED'); // Advance the original recent-history cut past both approved entries.
  } else {
    const first = day.page({ day: 'yesterday', limit: 1 }), entry = first.entries[0]!;
    assert.equal(first.utcDay, '2030-04-11'); assert.equal(entry.basis, 'HEARD_ASR_HYPOTHESIS');
    assert.equal(entry.confidence, .8); assert.equal(entry.claims[0]!.qualification, 'MODEL_CLAIMS_NOT_VERIFIED');
    assert.equal(entry.claims[0]!.sourceUse, 'CITED_TURN'); assert.equal(entry.claims[0]!.statement, OLD);
    assert.equal(entry.record.receivedAtMs, Date.parse('2030-04-11T23:59:59Z'));
    assert.deepEqual(first, day.page({ day: first.utcDay, limit: 1 }));
    assert.equal(day.original({ record: entry.record }).content, raw);
    assert.throws(() => day.original({ record: { ...entry.record, contentSha256: 'f'.repeat(64) } }), /SOURCE_UNAVAILABLE/);
    assert.equal(day.page({ day: 'today', limit: 8 }).entries.length, 0);
    assert.throws(() => day.page({ day: '2030-04-13', limit: 1 }), /UTC_DAY/);
    assert.throws(() => day.page({ day: 'today', limit: 1, cursor: first.next! }), /CURSOR_DAY/);
    assert.throws(() => day.page({ day: 'today', limit: 9 }));
    let next = first.next, inspected = first.inspected, unpublished = first.notPublished;
    while (next) {
      const page = day.page({ day: first.utcDay, cursor: next, limit: 8 });
      assert.equal(JSON.stringify(page).includes(privateText), false);
      inspected += page.inspected; unpublished += page.notPublished; next = page.next;
    }
    assert.equal(inspected, 18); assert.equal(unpublished, 16);
    assert.equal((await f.call()).kind, 'SELECTED');
    assert.deepEqual(context(f.hostWires.at(-1)!).memory, []);
    const choice = { record: entry.record, itemId: entry.claims[0]!.itemId, role: 'adoptedConclusion' as const };
    const bound = day.bind(choice); assert.deepEqual(bound.refs, [entry.claims[0]!.ref]);
    const held = bound.select(); assert.equal(day.bind(choice), bound);
    const decision = await f.call('RECALL', { RECALL: { query: '甲的位置' } }, held);
    assert.equal(decision.kind === 'SELECTED' && decision.option, 'RECALL'); assert.equal(day.bind(choice), bound);
    assert.equal((await f.call()).kind, 'SELECTED');
    const actual = f.hostWires.at(-1)!;
    assert.deepEqual(context(actual).memory.map(item => item.text), [OLD]);
    assert.equal(JSON.stringify(actual).includes(raw), false);
    assert.equal(f.counted.some(messages => JSON.stringify(messages) === JSON.stringify(actual.messages)), true);
    assert.equal(f.formationWires.length + f.sends, 0);
  }
});

const pairedUse = 'intraday same named topic with and without successful ordinary recall competes at fixed one-event pressure';
test(pairedUse, async t => {
  const arm = process.env.CP1_SYNTHETIC_DAY_PHASE;
  if (!arm) return runDayChildren(t,pairedUse,[['inspect','2031-05-21T09:00:00Z'],['consume','2031-05-21T09:00:00Z']]);
  const f = fixture(t), at = Date.now(), first = await f.form('第一条记录说甲在蓝屋',OLD);
  const receipt = f.approve(first); f.bind(first);
  const read = () => f.bindings.perceptualMemory!.intraday!({day:'today',limit:4})
    .find(event => event.ref.id === receipt.results[0]!.ref.id)!;
  const before = read(); assert.equal(before.precision,'exact');
  process.env.CP1_SYNTHETIC_DAY_WALL = String(at+2000);
  if (arm === 'consume') {
    assert.equal((await f.call('RECALL',{RECALL:{query:'甲的位置'}})).kind,'SELECTED');
    assert.equal((await f.call()).kind,'SELECTED');
    assert.deepEqual(context(f.hostWires.at(-1)!).memory.map(row => row.text),[OLD]);
  } else {
    assert.equal(arm,'inspect'); read(); read();
  }
  process.env.CP1_SYNTHETIC_DAY_WALL = String(at+4000);
  await f.reopen();
  const later = await f.form('第二条独立记录说甲在绿屋',NEW); f.approve(later);
  const after = read();
  assert.notEqual(first.record.session,later.record.session);
  assert.equal(after.interference,1); assert.equal(after.precision,arm === 'inspect' ? 'coarse' : 'exact');
  assert.equal(after.qualification,before.qualification);
  writeFileSync(join(process.env.CP1_SYNTHETIC_DAY_ROOT!,arm+'-outcome.json'),JSON.stringify({
    arm,before,after,physicalSources:[first.record,later.record],requests:f.hostWires}));
});

const priorPercept = 'intraday as-of retains the eligible precursor until its later publication and honors current withdrawal';
test(priorPercept, async t => {
  if (!process.env.CP1_SYNTHETIC_DAY_PHASE)
    return runDayChildren(t,priorPercept,[['history','2031-05-21T09:00:00Z']]);
  const raw = '一条已获授权的产品消息', f = fixture(t,true,PERMISSIONS,{
    retainIntradayPercept:r => r.kind === 'percept_record_ref' && r.contentSha256 === sha(raw)});
  const memory = () => f.bindings.perceptualMemory!, cut = Date.now();
  f.heard(raw);
  const asOf = () => memory().intradayPercepts!({day:'today',knownByMs:cut,limit:4});
  const id = asOf()[0]!.id;
  process.env.CP1_SYNTHETIC_DAY_WALL = String(cut+2500);
  f.prepareFormation(raw,OLD);
  const formed = await memory().form(f.formInput());
  assert.equal(formed.status,'FORMED_NOT_PUBLISHED');
  const receipt = f.approve(formed as PerceptualMemoryCandidate);
  assert.deepEqual(memory().intradayPercepts!({day:'today',limit:4}),[]);
  assert.deepEqual(memory().intraday!({day:'today',knownByMs:cut,limit:4}),[]);
  assert.deepEqual(asOf().map(e=>e.id),[id]);
  process.env.CP1_SYNTHETIC_DAY_WALL = String(cut+5000);
  const correction = await f.form('更正原先的产品记录',NEW,'correct',[receipt.sourceRef]);
  f.approve(correction,[{itemId:0,sourceRef:receipt.sourceRef}]);
  await f.reopen(); assert.deepEqual(asOf(),[]);
});

const sameInstant = 'intraday journal ordinal orders two physical sessions at a fixed UTC instant';
test(sameInstant, async t => {
  if (!process.env.CP1_SYNTHETIC_DAY_PHASE) return runDayChildren(t,sameInstant,[['pair','2031-05-21T09:00:00Z']]);
  const f = fixture(t), first = await f.form(); f.approve(first);
  await f.reopen(); const second = await f.form('另一个地点：绿屋',NEW); f.approve(second);
  assert.equal(first.record.receivedAtMs,second.record.receivedAtMs);
  assert.notEqual(first.record.session,second.record.session);
  assert(first.record.historyIndex < second.record.historyIndex);
  const views = f.bindings.perceptualMemory!.intraday!({day:'today',limit:8});
  assert.equal(views.find(e => e.origins[0]!.historyIndex === first.record.historyIndex)?.precision,'coarse');
});

const sequentialDayTest = 'two independently reviewed waking turns survive midnight and reach the next cold Host separately';
test(sequentialDayTest, async t => {
  const phase = process.env.CP1_SYNTHETIC_DAY_PHASE;
  if (phase === undefined) {
    return runDayChildren(t, sequentialDayTest, [['write', '2031-05-20T23:59:55Z'], ['first', '2031-05-21T00:00:15Z'],
      ['second', '2031-05-21T07:00:00Z']]);
  }
  assert(['write', 'first', 'second'].includes(phase));
  const root = process.env.CP1_SYNTHETIC_DAY_ROOT!, ticketPath = join(root, 'prior-run.json');
  const priorRun = phase === 'write' ? undefined : JSON.parse(readFileSync(ticketPath, 'utf8')) as RunTicket;
  const f = fixture(t, true, { ...PERMISSIONS, invalidate: false }, { coldRoot: root, dayRecall: {},
    ...(priorRun ? { priorRun } : {}) });
  const run = f.records().find(row => row.phase === 'START').run as RunTicket;
  if (priorRun) assert(run.runtimeEpoch > priorRun.runtimeEpoch);
  writeFileSync(ticketPath, JSON.stringify(run));
  const reports = [{ words: '第一条消息说甲在蓝屋。', statement: OLD }, { words: '另一条消息说甲在绿屋。', statement: NEW }];
  const day = f.bindings.perceptualMemory!.dayRecall!;

  if (phase === 'write') {
    const reviewed: string[] = [];
    const memory = withWakingTurnMemory(f.bindings, { maxFormations: 2,
      choose: offered => ({ record: offered[0]!, language: 'zh' }),
      review: candidate => {
        reviewed.push(candidate.record.contentSha256);
        const item = candidate.memories.find(row => row.eligibility === 'ELIGIBLE');
        assert(item); return { itemId: item.itemId, role: 'openQuestion' };
      } });
    const driver = createPerceptualDriver(memory.bindings);
    try {
      for (const report of reports) {
        const before = f.formationWires.length;
        f.prepareFormation(report.words, report.statement);
        f.heard(report.words, driver);
        await driver.idle(); await memory.idle();
        assert(f.formationWires.length > before);
      }
      const beforeThird = f.formationWires.length;
      f.heard('第三条未批准的观察。', driver);
      await driver.idle(); await memory.idle();
      assert.equal(f.formationWires.length, beforeThird);
      assert.deepEqual(reviewed, reports.map(report => sha(report.words)));
      const today = day.page({ day: 'today', limit: 8 });
      assert.deepEqual(today.entries.map(entry => entry.record.contentSha256), reviewed);
      assert.equal(today.notPublished, 1);
    } finally { await driver.close(); }
    return;
  }

  assert.deepEqual(day.page({ day: 'today', limit: 8 }).entries, []);
  const yesterday = day.page({ day: 'yesterday', limit: 8 });
  assert.equal(yesterday.inspected, 3);
  assert.equal(yesterday.notPublished, 1);
  assert.deepEqual(yesterday.entries.map(entry => entry.record.contentSha256), reports.map(report => sha(report.words)));
  const report = reports[phase === 'first' ? 0 : 1]!;
  const entry = yesterday.entries.find(row => row.record.contentSha256 === sha(report.words))!;
  const claim = entry.claims.find(item => item.statement === report.statement)!;
  const selection = { record: entry.record, itemId: claim.itemId, role: 'openQuestion' as const };
  const wrongRow = { ...entry.record, contentSha256: 'f'.repeat(64) };
  const absent = openWakingMemory(f.bindings, { day: 'yesterday',
    choose: chooseWakingMemoryItem({ ...selection, record: wrongRow }) });
  assert.equal(absent.carry.status, 'NOT_SELECTED');
  assert.equal((await f.call()).kind, 'SELECTED');
  assert.deepEqual(context(f.hostWires.at(-1)!).memory, []);
  const { carry } = openWakingMemory(f.bindings, { day: 'yesterday', choose: chooseWakingMemoryItem(selection) });
  assert.equal(carry.status, 'BOUND');
  assert.deepEqual(carry.ref, claim.ref);
  await recallAndConsume(f, carry.ref, report.statement);
  assert.equal(f.formationWires.length, 0);
  assert.equal(f.sends, 0);
});

test('a single-record original grant cannot release words after its callback withdraws the active source', async t => {
  let withdraw: (() => void) | undefined;
  const f = fixture(t, true, PERMISSIONS, { dayRecall: { authorizeOriginal() { withdraw!(); return true; } } });
  const first = await f.form(), receipt = f.approve(first), day = f.bindings.perceptualMemory!.dayRecall!;
  const entry = day.page({ day: 'today', limit: 2 }).entries[0]!;
  const control = await f.form('不要再记住甲的位置', OLD, 'withdraw', [receipt.sourceRef]);
  withdraw = () => { f.approve(control, [{ itemId: 0, sourceRef: receipt.sourceRef }], []); };
  assert.throws(() => day.original({ record: entry.record }), /STALE_RUN/);
  await f.reopen();
  const fresh = f.bindings.perceptualMemory!.dayRecall!, page = fresh.page({ day: 'today', limit: 8 });
  assert.equal(page.entries.length, 0); assert.equal(page.noCurrentClaim, 2);
  assert.throws(() => fresh.bind({ record: entry.record, itemId: 0, role: 'goal' }), /NO_CURRENT_APPROVED_CLAIM/);
});
