import { bindSyntheticTraceProducer } from './fixtures/trace-producer.ts';
import assert from 'node:assert/strict';
import childProcess from 'node:child_process';
import { createHash } from 'node:crypto';
import { mkdirSync, mkdtempSync } from 'node:fs';
import { syncBuiltinESMExports } from 'node:module';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import test from 'node:test';
import { openWakingMemory, withWakingMemory } from '../examples/cp1-waking-memory-profile.ts';
import { createCp1LocalBindings } from '../src/cp1-local-bindings.ts';
import type { Cp1LocalBindingsConfig } from '../src/cp1-local-bindings.ts';
import { DECISION_OPTIONS } from '../src/cognitive-decision-codec.ts';
import { EDGE_IFACE } from '../src/edge-percept-contract.ts';
import { createRawTextHttpPortWithDiagnostics } from '../src/raw-text-http.ts';
import type { RawTextHttpConfig, RawTextMessage } from '../src/raw-text-http.ts';
import type { FormationEncoderIdentity } from '../src/memory-formation.ts';
import { cp1BodyFixtureConfig } from './fixtures/cp1-body-config.ts';

const statement = 'The blue lamp might be absent.';
const raw = 'Perhaps the blue lamp was absent. Synthetic private tail 17.';
const hash = (value: string) => createHash('sha256').update(value).digest('hex');
const vector = Array.from({ length: 384 }, (_, index) => Number(index === 0));
const encoder: FormationEncoderIdentity = { modelId: 'intfloat/multilingual-e5-small',
  revision: '614241f622f53c4eeff9890bdc4f31cfecc418b3', workerSha256: 'a'.repeat(64), manifestSha256: 'b'.repeat(64),
  dimension: 384, maxLength: 512, queryPrefix: 'query: ', passagePrefix: 'passage: ', pooling: 'ATTENTION_MASK_MEAN', normalization: 'L2' };
const reply = (body: unknown) => new Response(JSON.stringify({ choices: [{ index: 0, finish_reason: 'stop',
  message: { role: 'assistant', content: JSON.stringify(body) } }] }), { headers: { 'content-type': 'application/json' } });
function memoryConfig(): NonNullable<Cp1LocalBindingsConfig['perceptualMemory']> {
  const rawConfig: RawTextHttpConfig = { endpoint: 'https://formation.synthetic.invalid/v1/chat/completions',
    protocol: 'openai-chat-completions', model: 'synthetic-formation', maxTokens: 4096 };
  const transport = createRawTextHttpPortWithDiagnostics(rawConfig, { fetch: async (_url, init) => {
    const request = JSON.parse(JSON.parse(String(init!.body)).messages[1].content);
    if (request.pageId !== undefined) return reply({ version: 1, dialogueId: request.dialogue.dialogueId, pageId: request.pageId, relations: [] });
    return reply({ version: 1, dialogueId: request.dialogue.dialogueId, items: [{ id: 0, op: 'assert', kind: 'inference', statement,
      validFrom: request.dialogue.date, validTo: request.dialogue.date, targets: [], evidence: [{ turn: 0, quote: request.dialogue.turns[0].text }],
      semantics: { subject: { text: 'blue lamp', kind: 'description' }, relation: 'presence',
        value: { kind: 'text', text: 'absent', unit: null }, polarity: 'negative', modality: 'uncertain' } }] });
  } });
  const calibration = { status: 'QUALIFIED' as const, minimumTopScore: .1, minimumGap: 0, counts: null };
  return { formation: { rawText: transport.port, rawConfig, encoder,
    bank: { sourceSha256: 'c'.repeat(64), records: [], encoder, embeddings: [] },
    embedding: { async encode() { throw new Error('EMPTY_SYNTHETIC_BANK'); } },
    budget: { contextTokens: 16384, countPromptTokens: () => 100 }, validateBeforeSend: () => true,
    structuredOutput: 'json-schema-v1', semanticMode: 'subject-relation-v1' },
    bindTraceProducer: bindSyntheticTraceProducer,
    permissions: { transientRawText: true, publish: true, invalidate: false, recall: true },
    dayRecall: { authorizeOriginal: () => false },
    recall: { scope: 'native-4', modelId: 'synthetic-encoder', limit: 4,
      policy: { version: 1, featureSchema: 'memory-hybrid-bm25-dense-metadata-v1', coefficients: Array(10).fill(0),
        centers: Array(9).fill(0), scales: Array(9).fill(1), calibration: { lexical: calibration, dense: calibration, hybrid: calibration } },
      async encode(input) { assert(input.validateBeforeSend()); return { query: vector, candidates: input.candidates.map(c => ({ ref: c.ref, embedding: vector })) }; } } };
}

test('trusted waking profile forms reviewed material and the real CP1 RECALL sends its source-qualified statement', async t => {
  const root = mkdtempSync(join(tmpdir(), 'cp1-waking-profile-')), runDirectory = join(root, 'run');
  mkdirSync(runDirectory, { mode: 0o700 }); t.diagnostic('retained synthetic fixture ' + root);
  const base = cp1BodyFixtureConfig(root, runDirectory), memory = memoryConfig();
  assert.throws(() => withWakingMemory(base), /RECALL_GRANT_REQUIRED/);
  assert.throws(() => withWakingMemory({ ...base, perceptualMemory: { ...memory, permissions: { ...memory.permissions, recall: false } } }), /RECALL_GRANT_REQUIRED/);
  const { body: _body, ...input } = base;
  const profile = withWakingMemory({ ...input, perceptualMemory: memory, cognition: { memoryFeeling: { mode: 'heuristic' as const, demand: .35 } } });
  assert.deepEqual(profile.cognition.memoryFeeling, { mode: 'heuristic', demand: .35, sourceMonitoring: true });
  assert.equal(profile.perceptualMemory.formation, memory.formation); assert.equal(profile.perceptualMemory.recall, memory.recall);
  assert.equal(profile.perceptualMemory.permissions, memory.permissions); assert.equal(profile.perceptualMemory.dayRecall, memory.dayRecall);
  assert.deepEqual(withWakingMemory({ ...input, perceptualMemory: memory }).cognition.memoryFeeling,
    { mode: 'categorical', demand: 0, sourceMonitoring: true });
  const sent: RawTextMessage[][] = [], counted: RawTextMessage[][] = [];
  const counter = t.mock.method(childProcess, 'spawnSync', ((cmd: string, _args: unknown, options: { input: string }) => {
    assert.equal(cmd, profile.tokenizer.pythonPath);
    const request = JSON.parse(options.input); counted.push(request.messages);
    assert.equal(hash(JSON.stringify(request.messages)), request.messagesSha256);
    const stdout = JSON.stringify({ tokens: request.messages.length, messagesSha256: request.messagesSha256 });
    return { pid: 0, status: 0, stderr: '', stdout, signal: null, output: [null, stdout, ''] };
  }) as typeof childProcess.spawnSync); syncBuiltinESMExports();
  const originalFetch = globalThis.fetch;
  let option: 'SILENT' | 'RECALL' = 'SILENT', calls = 0;
  globalThis.fetch = async (url, init) => {
    assert.equal(String(url), profile.http.endpoint); sent.push(JSON.parse(String(init!.body)).messages);
    return reply({ version: 5, z: Object.fromEntries(DECISION_OPTIONS.map(current => [current, current === option ? 4 : -4])),
      payloads: option === 'RECALL' ? { RECALL: { query: 'blue lamp' } } : {} });
  };
  let bindings: ReturnType<typeof createCp1LocalBindings> | undefined;
  t.after(async () => { try { await bindings?.close(); } finally { globalThis.fetch = originalFetch; counter.mock.restore(); syncBuiltinESMExports(); } });
  bindings = createCp1LocalBindings(profile, { send() { assert.fail('no effectors selected'); } });
  const active = bindings, body = profile.perception.body.body_id, session = 'synthetic-carry';
  let seq = 1;
  assert.equal(active.perception.receive({ iface: EDGE_IFACE, kind: 'link_echo', body_id: body, session, seq,
    nonce: active.perception.probe().nonce, clocks: { edge: 100 } }).outcome, 'ADMITTED');
  function hear(content: string) {
    seq++;
    assert.equal(active.perception.receive({ iface: EDGE_IFACE, kind: 'observed', sense: 'mic', body_id: body, session, seq,
      artifact: { asr: 'synthetic-asr' }, label_ns: 'synthetic', calib: { asr: null }, t_start: 99, t_end: 100, clock: 'edge',
      clock_unc: 0, valid_until: null, stage: 'final', segment: seq, content, confidence: .8, alternatives: [], lang: 'en',
      affect_other: null, events: [], track_id: null, speaker_hyp: null, addressed: { value: 'to_her', confidence: .9 },
      retain: 'text', self_output: false, raw_ref: null }).outcome, 'ADMITTED');
  }
  async function ask(next: typeof option) {
    option = next;
    const result = await active.host.considerCognitive({ requestId: 'native-waking-' + ++calls, selection: active.select() });
    for (let i = 0; i < 100 && active.host.snapshot().actualPending; i++) await new Promise<void>(resolve => setImmediate(resolve));
    assert.equal(active.host.snapshot().actualPending, false);
    assert.equal(result.kind === 'SELECTED' && result.option, next);
    const context = sent.at(-1)!.flatMap(message => {
      if (typeof message.content !== 'string') return [];
      try { const data = JSON.parse(message.content); return data.purpose === 'bounded-cognitive-cycle-context' ? [data] : []; } catch { return []; }
    });
    assert.equal(context.length, 1); return context[0];
  }
  const noChoice = () => null, open = openWakingMemory(active, { day: 'yesterday', choose: noChoice });
  assert.equal(open.carry.status, 'EMPTY'); assert.equal(open.carry.hostUse, 'NOT_OBSERVED');
  for (let i = 0; i < 8; i++) hear('synthetic unapproved record ' + i);
  const request = (historyIndex: number) => ({ historyIndex, requestId: 'form-' + historyIndex, date: new Date().toISOString().slice(0, 10),
    language: 'en' as const, targetSourceRefs: [], signal: new AbortController().signal });
  await assert.rejects(open.formAndApprove(request(0), () => { throw new Error('synthetic review interruption'); }), /synthetic review interruption/);
  await assert.rejects(open.formAndApprove(request(0), () => null), /ALREADY_ATTEMPTED/);
  assert.equal((await open.formAndApprove(request(1), () => ({ itemIds: [], invalidations: [] }))).status, 'NO_CHANGE');
  hear('declined synthetic form');
  assert.equal((await open.formAndApprove(request(8), () => null)).status, 'DECLINED');
  hear(raw);
  const formed = await open.formAndApprove(request(9), candidate => {
    assert.equal(candidate.status, 'FORMED_NOT_PUBLISHED'); const item = candidate.memories[0]!;
    assert.equal(item.eligibility, 'ELIGIBLE', item.exclusionReason ?? undefined); assert.equal(item.trace.statement, statement);
    return { itemIds: [item.itemId], invalidations: [] };
  });
  assert.equal(formed.status, 'APPLIED');
  const capability = active.perceptualMemory!, originalDay = capability.dayRecall!;
  // Isolate local choice from the journal's separate native V2 citation test.
  const contextOnly = openWakingMemory({ perceptualMemory: { ...capability, dayRecall: { ...originalDay,
    page(request) {
      const page = originalDay.page(request);
      return { ...page, entries: page.entries.map(entry => ({ ...entry, claims: entry.claims.map(claim =>
        ({ ...claim, sourceUse: 'DIALOGUE_CONTEXT' as const })) })) };
    },
    bind() { return assert.fail('dialogue context must never become a local choice'); },
  } } }, { day: 'today', choose: () => assert.fail('context-only words offered to local choice') });
  assert.equal(contextOnly.carry.status, 'EMPTY'); assert.equal(contextOnly.carry.citedCandidatesSeen, 0);
  assert.equal(openWakingMemory(active, { day: 'today', maxPages: 1, choose: noChoice }).carry.status, 'PAGE_LIMIT');
  assert.equal(openWakingMemory(active, { day: 'today', choose: noChoice }).carry.status, 'NOT_SELECTED');
  assert.throws(() => openWakingMemory(active, { day: 'today', choose: candidates => ({
    record: candidates[0]!.record, itemId: 14, role: 'goal' }) }), /NOT_OFFERED/);
  assert.deepEqual((await ask('SILENT')).memory, []);
  const opened = openWakingMemory(active, { day: 'today', choose: candidates => {
    assert.equal(candidates.length, 1); assert.equal(candidates[0]!.statement, statement);
    assert(!JSON.stringify(candidates).includes(raw));
    return { record: candidates[0]!.record, itemId: candidates[0]!.itemId, role: 'adoptedConclusion' };
  } });
  assert.equal(opened.carry.status, 'BOUND'); assert.equal(opened.carry.hostUse, 'NOT_OBSERVED');
  assert.deepEqual((await ask('RECALL')).memory, []);
  const used = await ask('SILENT');
  assert.deepEqual(used.memory.map((item: { text: string }) => item.text), [statement]);
  assert.deepEqual(used.memory[0].evidence, { form: 'model_formed_statement', basis: 'inference', channels: ['heard'],
    polarity: 'negative', modality: 'uncertain' });
  assert(used.readingMemory.includes('Exact wording')); assert(!JSON.stringify(used.memory).includes(raw));
  assert(counted.some(messages => JSON.stringify(messages) === JSON.stringify(sent.at(-1))));
});
