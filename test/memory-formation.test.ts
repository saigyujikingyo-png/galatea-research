import assert from 'node:assert/strict';
import { createHash } from 'node:crypto';
import { mkdtempSync, realpathSync, writeFileSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { isAbsolute, join, relative, sep } from 'node:path';
import test from 'node:test';
import type { TestContext } from 'node:test';
import { fileURLToPath } from 'node:url';
import { createMemoryFormation, MEMORY_FORMATION_CONFLICT_PROMPT, MEMORY_FORMATION_EXTRACTION_PROMPT } from '../src/memory-formation.ts';
import type { FormationBank, FormationCall, FormationDialogue, FormationEncoderIdentity, FormationItem,
  FormationPublicMemory, FormationRawReceipt, FormationResult, FormationDiagnostic, MemoryFormationConfig, FormationStructuredOutput } from '../src/memory-formation.ts';
import { createRawTextHttpPortWithDiagnostics } from '../src/raw-text-http.ts';
import type { RawTextHttpConfig, RawTextMessage } from '../src/raw-text-http.ts';
import type { LocalMemoryEmbeddingRequest } from '../src/local-memory-embedding.ts';
import type { Evidence, InferenceAdapter, Proposal } from '../src/contracts.ts';
import { MemoryStore } from '../src/store.ts';
import { extractMemoryJob } from '../src/pipeline.ts';
import type { MemoryJobCurrentnessContext } from '../src/pipeline.ts';

function textContent(value: unknown): string {
  assert.ok(typeof value === 'string', 'Expected text-only fixture content');
  return value;
}

// Synthetic scripted semantic decisions and orthonormal vectors ONLY. These tests exercise the actual
// Raw serializer/reader, original ranking core and Store pipeline, not extraction or multilingual quality.
const identity: FormationEncoderIdentity = {
  modelId: 'intfloat/multilingual-e5-small', revision: '614241f622f53c4eeff9890bdc4f31cfecc418b3',
  manifestSha256: 'a'.repeat(64), workerSha256: 'b'.repeat(64), dimension: 384, maxLength: 512,
  queryPrefix: 'query: ', passagePrefix: 'passage: ', pooling: 'ATTENTION_MASK_MEAN', normalization: 'L2',
};
const http: RawTextHttpConfig = { endpoint: 'https://synthetic.invalid/v1/chat/completions',
  model: 'synthetic-formation-not-a-model', protocol: 'openai-chat-completions', maxTokens: 4096,
  requestRecipe: { kind: 'nemotron-3.5-vllm-text-v1', thinking: 'off', temperature: 0, topP: 1 } };
const sha = (value: string): string => createHash('sha256').update(value, 'utf8').digest('hex');
const unit = (index = 0): number[] => Array.from({ length: 384 }, (_, i) => Number(i === index));
function memory(memoryId: string, statement: string, extra: Partial<FormationPublicMemory> = {}): FormationPublicMemory {
  return { memoryId, sourceEventId: 'e01', lang: 'en', kind: 'fact', basis: 'self_report', statement,
    createdAt: '2025-01-01T00:00:00+00:00', validFrom: '2025-01-01', validTo: null, revoked: false, ...extra };
}
function bank(records: readonly FormationPublicMemory[], dimensions = new Map<string, number>()): FormationBank {
  return { sourceSha256: sha('SYNTHETIC original public bank, not a formal corpus'), records, encoder: { ...identity },
    embeddings: records.filter(record => !record.revoked).map(record => ({ memoryId: record.memoryId,
      embedding: unit(dimensions.get(record.memoryId) ?? 0) })) };
}
function dialogue(texts = ['I prefer blue.'], dialogueId = 'synthetic-dialogue'): FormationDialogue {
  return { dialogueId, lang: 'en', date: '2026-11-05', turns: texts.map((text, index) => ({
    lang: 'en', speaker: index % 2 ? 'her' : 'partner', text,
  })) };
}
function item(d: FormationDialogue, id = 0, extra: Partial<FormationItem> = {}): FormationItem {
  return { id, op: 'assert', kind: 'fact', statement: d.turns[id]!.text, validFrom: d.date, validTo: null,
    evidence: [{ turn: id, start: 0, end: d.turns[id]!.text.length }], targets: [], ...extra };
}
type Payload = { version: 1; dialogue: FormationDialogue; items?: readonly FormationItem[];
  pageId?: number; prior?: readonly FormationPublicMemory[] };
type Reply = (payload: Payload, messages: readonly RawTextMessage[]) => unknown | Promise<unknown>;
function harness(options: {
  bank?: FormationBank; reply?: Reply; queryVector?: (text: string) => readonly number[] | Promise<readonly number[]>;
  count?: (messages: readonly RawTextMessage[]) => number; gate?: (call: FormationCall) => boolean;
  structuredOutput?: FormationStructuredOutput; rawConfig?: RawTextHttpConfig;
  content?: (payload: Payload) => string; onDiagnostic?: MemoryFormationConfig['onDiagnostic'];
} = {}) {
  const wires: string[] = [], payloads: Payload[] = [], gates: FormationCall[] = [], encodes: LocalMemoryEmbeddingRequest[] = [];
  const handle = createRawTextHttpPortWithDiagnostics(options.rawConfig ?? http, { fetch: async (_url, init) => {
    assert.equal(typeof init?.body, 'string'); const wire = init!.body as string; wires.push(wire);
    const request = JSON.parse(wire) as { messages: RawTextMessage[] }, payload = JSON.parse(textContent(request.messages[1]!.content)) as Payload;
    payloads.push(payload);
    const reply = options.reply ? await options.reply(payload, request.messages) : payload.pageId === undefined
      ? { version: 1, dialogueId: payload.dialogue.dialogueId, items: [item(payload.dialogue)] }
      : { version: 1, dialogueId: payload.dialogue.dialogueId, pageId: payload.pageId, relations: [] };
    return new Response(JSON.stringify({ choices: [{ index: 0, finish_reason: 'stop',
      message: { role: 'assistant', content: options.content?.(payload) ?? JSON.stringify(reply) } }] }), { headers: { 'content-type': 'application/json' } });
  } });
  const config: MemoryFormationConfig = {
    ...(options.onDiagnostic === undefined ? {} : { onDiagnostic: options.onDiagnostic }),
    ...(options.structuredOutput === undefined ? {} : { structuredOutput: options.structuredOutput }),
    rawText: handle.port, rawConfig: options.rawConfig ?? http, encoder: { ...identity }, bank: options.bank ?? bank([]),
    embedding: { async encode(request) {
      encodes.push(request); assert.deepEqual(request.candidates, []);
      assert.equal(request.validateBeforeSend(), true);
      return { query: options.queryVector ? await options.queryVector(request.query) : unit(), candidates: [] };
    } },
    // Deliberate synthetic token counter; not evidence of the real model template's context size.
    budget: { contextTokens: 16384, countPromptTokens: options.count ?? (() => 100) },
    validateBeforeSend(call) { gates.push(call); return options.gate?.(call) ?? true; },
  };
  return { config, engine: createMemoryFormation(config), wires, payloads, gates, encodes, handle };
}
const run = (h: ReturnType<typeof harness>, d = dialogue(), requestId = 'synthetic-request', signal = new AbortController().signal) =>
  h.engine.form({ dialogue: d, requestId, signal });
function complete(result: FormationResult): asserts result is Extract<FormationResult, { status: 'COMPLETE' }> {
  assert.equal(result.status, 'COMPLETE');
}
function incomplete(result: FormationResult, reason: string): void {
  assert.equal(result.status, 'INCOMPLETE');
  if (result.status === 'INCOMPLETE') assert.equal(result.reason, reason);
  assert.equal('output' in result, false);
}
function deferred<T>() {
  let resolve!: (value: T) => void;
  const promise = new Promise<T>(yes => { resolve = yes; });
  return { promise, resolve };
}
const tick = () => new Promise<void>(resolve => setImmediate(resolve));

test('original Raw consumes frozen literal prompts and returns the original request/Promise observation', async () => {
  const d = dialogue(['I use 日本語 notes.']);
  const h = harness(), result = await run(h, d); complete(result);
  assert.equal(result.output.memories[0]!.statement, d.turns[0]!.text);
  assert.equal(result.receipts.rawInvocations, 1); assert.equal(result.receipts.encodeInvocations, 0);
  const receipt = result.receipts.calls[0]!;
  assert.equal(receipt.raw?.actualBodyUtf8, h.wires[0]);
  assert.equal(receipt.plannedBodySha256, sha(h.wires[0]!));
  assert.equal(receipt.raw?.actualBodyUtf8Sha256, receipt.plannedBodySha256);
  assert.equal(receipt.raw?.actualMaxTokens, 4096);
  assert.equal(receipt.raw?.returnedContentUtf8Sha256, sha(JSON.stringify({ version: 1, dialogueId: d.dialogueId, items: [item(d)] })));
  assert.equal(receipt.raw?.sendGate, 'PASSED'); assert.equal(receipt.raw?.postInvocationCount, 1);
  assert.equal(receipt.raw?.settlement, 'OBSERVED'); assert.equal(h.gates.length, 1);
  assert.equal(JSON.parse(h.wires[0]!).messages[0].content, MEMORY_FORMATION_EXTRACTION_PROMPT);
  assert.deepEqual(JSON.parse(h.wires[0]!).chat_template_kwargs, { enable_thinking: false, medium_effort: false });
  assert(Object.isFrozen(result)); assert(Object.isFrozen(result.output.memories));
  assert.equal(result.receipts.encoderQualification, 'OWNER_DECLARED_NOT_MODEL_AUTHENTICATION');
});

test('semantic operation folding preserves past truth, exact mixed text and same-day dates without negative facts', async () => {
  const texts = ['以前住在京都。', '今は東京に住んでいます。', 'I prefer red.', 'I prefer blue.',
    '秘密は一時的な設定です。', 'これは覚えないでください。', 'My appointment is Friday.', 'I retract that appointment.',
    '我来自月球。', '刚才只是开玩笑。', 'I use 日本語 notes.'];
  const d: FormationDialogue = { ...dialogue(texts), lang: 'mixed', turns: dialogue(texts).turns.map((turn, i) => ({
    ...turn, lang: [0, 8, 9].includes(i) ? 'zh' : [1, 4, 5].includes(i) ? 'ja' : i === 10 ? 'mixed' : 'en',
  })) };
  const items = d.turns.map((_, i) => item(d, i));
  items[0] = item(d, 0, { validFrom: '2025-01-01', validTo: '2025-12-31' });
  items[1] = item(d, 1, { op: 'change', targets: [0] });
  items[3] = item(d, 3, { op: 'correct', targets: [2], kind: 'preference' });
  items[5] = item(d, 5, { op: 'do_not_remember', statement: texts[4]!, targets: [4] });
  items[7] = item(d, 7, { op: 'withdraw', statement: texts[6]!, targets: [6] });
  items[9] = item(d, 9, { op: 'joke', statement: texts[8]!, targets: [8] });
  items[10] = item(d, 10, { validTo: d.date });
  const old = memory('M000001', 'A prior claim.', { validTo: '2025-12-31' });
  const h = harness({ bank: bank([old]), reply: payload => payload.pageId === undefined
    ? { version: 1, dialogueId: d.dialogueId, items }
    : { version: 1, dialogueId: d.dialogueId, pageId: payload.pageId, relations: [
      { itemId: 1, memoryId: old.memoryId, relation: 'temporal_replacement' },
      { itemId: 3, memoryId: old.memoryId, relation: 'correction' },
      { itemId: 7, memoryId: old.memoryId, relation: 'withdrawal' },
    ] } });
  const result = await run(h, d); complete(result);
  assert.deepEqual(result.output.memories.map(m => m.statement), [texts[0], texts[1], texts[3], texts[10]]);
  assert.equal(result.output.memories[0]!.validTo, '2025-12-31');
  assert.equal(result.output.memories[3]!.validFrom, result.output.memories[3]!.validTo);
  assert.deepEqual(result.output.memories[1]!.conflicts, [old.memoryId]);
  assert.deepEqual(result.output.memories[2]!.conflicts, [old.memoryId]);
  assert.equal(h.payloads[1]!.prior![0]!.validTo, '2025-12-31');
  assert.deepEqual(conflictExample((JSON.parse(h.wires[1]!) as { messages: RawTextMessage[] }).messages),
    { ...conflictExample([{ role: 'system', content: MEMORY_FORMATION_CONFLICT_PROMPT }]), dialogueId: d.dialogueId, pageId: 0 });
  assert.equal(result.actions.items.length, 11); assert.equal(result.actions.relations.length, 3);
  assert(h.encodes.every(request => request.query !== 'query: ' + texts[0] && request.candidates.length === 0));
});

function eightPerItem(longText = false) {
  const texts = Array.from({ length: 16 }, (_, i) => 'topic_' + String(i).padStart(2, '0'));
  const d = dialogue(texts), records: FormationPublicMemory[] = [], dimensions = new Map<string, number>();
  for (let i = 0; i < 16; i++) for (let j = 0; j < 4; j++) {
    const tail = String(i).padStart(2, '0') + '-' + String(j).padStart(3, '0');
    const dense = 'D' + tail, lexical = 'L' + tail, padding = longText ? ' 漢'.repeat(1700) : '';
    records.push(memory(dense, 'different_' + tail + padding, { validTo: '2025-12-31' }),
      memory(lexical, texts[i]! + padding));
    dimensions.set(dense, i); dimensions.set(lexical, 32 + i);
  }
  const reply: Reply = payload => payload.pageId === undefined
    ? { version: 1, dialogueId: payload.dialogue.dialogueId, items: payload.dialogue.turns.map((_, i) => item(payload.dialogue, i)) }
    : { version: 1, dialogueId: payload.dialogue.dialogueId, pageId: payload.pageId, relations: [] };
  return { d, prior: bank(records, dimensions), reply, queryVector: (text: string) => unit(Number(text.slice(-2))) };
}

test('original dense4 plus lexical4 union reaches 128 original records in exactly two stable pages', async () => {
  const f = eightPerItem(), h = harness({ bank: f.prior, reply: f.reply, queryVector: f.queryVector });
  const result = await run(h, f.d); complete(result);
  assert.equal(result.receipts.retrievalPoolSize, 128); assert.equal(result.receipts.candidateMemoryIds.length, 128);
  assert.equal(result.receipts.encodeInvocations, 16); assert.equal(result.receipts.rawInvocations, 3);
  assert.equal(h.wires.length, 3); assert.equal(h.encodes.length, 16);
  const ids = f.prior.records.map(record => record.memoryId).sort();
  assert.deepEqual(result.receipts.candidateMemoryIds, ids);
  assert.deepEqual(h.payloads.slice(1).map(p => p.prior!.length), [64, 64]);
  assert.deepEqual(h.payloads.slice(1).flatMap(p => p.prior!.map(record => record.memoryId)), ids);
  assert(h.encodes.every(request => request.candidates.length === 0 && /^topic_\d\d$/.test(request.query)));
  assert(result.receipts.calls.every(call => call.plannedBodyBytes === Buffer.byteLength(call.raw!.actualBodyUtf8!, 'utf8')
    && call.plannedBodyBytes <= 65_536 && call.raw!.postInvocationCount === 1));
});

test('a nonexhaustive retrieval subset is not an extra refusal gate or an assertion of semantic recall', async () => {
  const records = Array.from({ length: 9 }, (_, i) => memory('M' + String(i).padStart(6, '0'), 'unrelated lexical surface ' + i));
  const h = harness({ bank: bank(records) }), result = await run(h); complete(result);
  assert.equal(result.receipts.retrievalPoolSize, 9); assert.equal(result.receipts.candidateMemoryIds.length, 4);
  assert.equal(result.receipts.candidateMemoryIds.includes(records[8]!.memoryId), false);
  assert.equal(result.receipts.rawInvocations, 2);
  // This says only that a top-k subset can complete. Any real unretrieved conflict is still a quality miss.
});

test('all pages are planned before conflict Raw; token or escaped-body shrink cannot dispatch a third page', async t => {
  await t.test('token budget would require three pages', async () => {
    const f = eightPerItem(), h = harness({ bank: f.prior, reply: f.reply, queryVector: f.queryVector,
      count: messages => {
        const payload = JSON.parse(textContent(messages[1]!.content)) as Payload;
        return payload.prior && payload.prior.length > 63 ? 8193 : 100;
      } });
    const result = await run(h, f.d); incomplete(result, 'PAGE_LIMIT');
    assert.equal(result.receipts.candidateMemoryIds.length, 128); assert.equal(h.wires.length, 1);
  });
  await t.test('full serialized body would require more than two pages', async () => {
    const f = eightPerItem(true), h = harness({ bank: f.prior, reply: f.reply, queryVector: f.queryVector });
    const result = await run(h, f.d); incomplete(result, 'PAGE_LIMIT'); assert.equal(h.wires.length, 1);
  });
  await t.test('JSON escaping and prompt overhead are counted before extraction', async () => {
    const h = harness(), d = dialogue(Array.from({ length: 16 }, () => '"'.repeat(4096)));
    incomplete(await run(h, d), 'REQUEST_BUDGET'); assert.equal(h.wires.length, 0);
  });
  await t.test('context headroom reserves the frozen 4096 output tokens', async () => {
    const h = harness(), engine = createMemoryFormation({ ...h.config, budget: { contextTokens: 4195, countPromptTokens: () => 100 } });
    incomplete(await engine.form({ dialogue: dialogue(), requestId: 'context', signal: new AbortController().signal }), 'REQUEST_BUDGET');
    assert.equal(h.wires.length, 0);
  });
});

test('complete synthetic 2093-row bank needs only 2033 live passages and reuses its frozen index across dialogues', async () => {
  const records = Array.from({ length: 2093 }, (_, i) => memory('S' + String(i).padStart(6, '0'), 'historical entry ' + i,
    { validTo: '2025-12-31', revoked: i >= 2033 }));
  const prior = bank(records); assert.equal(prior.embeddings.length, 2033);
  const h = harness({ bank: prior }), first = await run(h); complete(first);
  assert.equal(first.receipts.retrievalPoolSize, 2033);
  assert.deepEqual(first.receipts.candidateMemoryIds, ['S000000', 'S000001', 'S000002', 'S000003']);
  assert(h.payloads[1]!.prior!.every(record => !record.revoked && record.validTo === '2025-12-31'));
  // Caller mutation cannot relabel this already captured bank or replace its copied index vectors.
  Object.assign(records[0]!, { statement: 'caller changed text', revoked: true });
  (prior.embeddings[0]!.embedding as number[]).fill(0);
  const second = await run(h, dialogue(['I prefer blue.'], 'independent-second-dialogue'), 'second-request'); complete(second);
  assert.equal(second.receipts.bankReuseKey, first.receipts.bankReuseKey);
  assert.deepEqual(second.receipts.candidateMemoryIds, first.receipts.candidateMemoryIds);
  assert.equal(h.payloads[3]!.prior![0]!.statement, 'historical entry 0');
  assert.equal(h.payloads[3]!.prior![0]!.revoked, false);
  assert.equal(h.encodes.length, 2, 'only two query encodes, no annual-bank encoding loop');
  assert(h.encodes.every(request => request.candidates.length === 0 && request.query === 'I prefer blue.'));
});

test('optional revoked vectors are excluded from retrieval; missing live or mismatched IDs and encoder recipes refuse', async t => {
  const live = memory('M000001', 'I prefer blue.', { validTo: '2025-02-01' });
  const revoked = memory('M000002', 'I prefer blue.', { revoked: true });
  await t.test('revoked vector absent', async () => {
    const h = harness({ bank: bank([live, revoked]) }), result = await run(h); complete(result);
    assert.equal(result.receipts.retrievalPoolSize, 1); assert.deepEqual(result.receipts.candidateMemoryIds, [live.memoryId]);
    assert.equal(h.payloads[1]!.prior![0]!.validTo, '2025-02-01');
  });
  await t.test('already supplied revoked vector is retained in binding but never indexed', async () => {
    const original = bank([live, revoked]);
    const prior: FormationBank = { ...original, embeddings: [...original.embeddings, { memoryId: revoked.memoryId, embedding: unit() }] };
    const h = harness({ bank: prior }), result = await run(h); complete(result);
    assert.deepEqual(result.receipts.candidateMemoryIds, [live.memoryId]);
    const without = harness({ bank: original }), other = await run(without); complete(other);
    assert.notEqual(result.receipts.bankReuseKey, other.receipts.bankReuseKey);
  });
  const original = bank([live, revoked]);
  const bad: Array<[string, FormationBank, string]> = [
    ['missing live passage', { ...original, embeddings: [] }, 'BANK_INVALID'],
    ['old query or other unmatched ID', { ...original, embeddings: [{ memoryId: 'OLDQUERY', embedding: unit() }] }, 'BANK_INVALID'],
    ['duplicate passage ID', { ...original, embeddings: [original.embeddings[0]!, original.embeddings[0]!] }, 'BANK_INVALID'],
    ['different model-manifest binding', { ...original, encoder: { ...identity, manifestSha256: 'c'.repeat(64) } }, 'ENCODER_BINDING_MISMATCH'],
    ['bank manifest cannot replace the encoder model manifest', { ...original, encoder: { ...identity, manifestSha256: original.sourceSha256 } }, 'ENCODER_BINDING_MISMATCH'],
    ['non-unit passage', { ...original, embeddings: [{ memoryId: live.memoryId, embedding: Array(384).fill(0) as number[] }] }, 'BANK_INVALID'],
  ];
  for (const [name, prior, reason] of bad) await t.test(name, async () => {
    const h = harness({ bank: prior }); incomplete(await run(h), reason);
    assert.equal(h.wires.length, 0); assert.equal(h.encodes.length, 0);
  });
});

test('missing ports, failed query encoding and failed Raw return Incomplete without replay or fallback', async t => {
  for (const missing of ['rawText', 'embedding'] as const) await t.test('missing ' + missing, async () => {
    const h = harness(), invalid = { ...h.config, [missing]: undefined } as unknown as MemoryFormationConfig;
    const engine = createMemoryFormation(invalid);
    incomplete(await engine.form({ dialogue: dialogue(), requestId: 'missing', signal: new AbortController().signal }), 'CONFIG_INVALID');
    assert.equal(h.wires.length, 0);
  });
  await t.test('failed encoder after one extraction', async () => {
    const h = harness({ bank: bank([memory('M000001', 'I prefer blue.')]),
      queryVector: async () => { throw new Error('SYNTHETIC encoder failure'); } });
    const result = await run(h); incomplete(result, 'ENCODE_FAILED');
    assert.equal(h.wires.length, 1); assert.equal(h.encodes.length, 1);
  });
  await t.test('invalid query vectors never become lexical-only fallback', async () => {
    const h = harness({ bank: bank([memory('M000001', 'I prefer blue.')]), queryVector: () => [1] });
    incomplete(await run(h), 'ENCODE_FAILED'); assert.equal(h.wires.length, 1);
  });
  await t.test('failed original Raw transport', async () => {
    const h = harness({ reply: async () => { throw new Error('SYNTHETIC network failure'); } });
    const result = await run(h); incomplete(result, 'RAW_FAILED');
    assert.equal(h.wires.length, 1); assert.equal(result.receipts.calls[0]!.raw?.postInvocationCount, 1);
    assert.equal(result.receipts.calls[0]!.raw?.settlement, 'OBSERVED');
  });
  await t.test('original send gate denies before POST', async () => {
    const h = harness({ gate: () => false }), result = await run(h); incomplete(result, 'RAW_FAILED');
    assert.equal(h.wires.length, 0); assert.equal(result.receipts.calls[0]!.raw?.sendGate, 'REJECTED');
    assert.equal(result.receipts.calls[0]!.raw?.postInvocationCount, 0);
  });
  await t.test('observed original body cannot be relabelled by a different configured model', async () => {
    const h = harness(), engine = createMemoryFormation({ ...h.config, rawConfig: { ...http, model: 'different-declaration' } });
    const result = await engine.form({ dialogue: dialogue(), requestId: 'mismatch', signal: new AbortController().signal });
    incomplete(result, 'RAW_REQUEST_MISMATCH'); assert.equal(h.wires.length, 1);
  });
});

test('strict model replies reject extra fields, invented spans/dates, seventeenth items and foreign conflict IDs', async t => {
  const d = dialogue();
  const variants: unknown[] = [
    { version: 1, dialogueId: d.dialogueId, items: [], reasoning: 'extra' },
    { version: 1, dialogueId: d.dialogueId, items: [{ ...item(d), evidence: [{ turn: 0, start: 0, end: 999 }] }] },
    { version: 1, dialogueId: d.dialogueId, items: [{ ...item(d), evidence: [{ turn: 1, start: 0, end: 1 }] }] },
    { version: 1, dialogueId: d.dialogueId, items: [{ ...item(d), targets: [0] }] },
    { version: 1, dialogueId: d.dialogueId, items: [{ ...item(d), validFrom: '2026-02-30' }] },
    { version: 1, dialogueId: d.dialogueId, items: [{ ...item(d), validTo: '2025-01-01' }] },
    { version: 1, dialogueId: d.dialogueId, items: [{ ...item(d), statement: 'x'.repeat(257) }] },
    { version: 1, dialogueId: d.dialogueId, items: Array.from({ length: 17 }, (_, id) => ({ ...item(d), id })) },
  ];
  for (let i = 0; i < variants.length; i++) await t.test('extraction shape ' + i, async () => {
    const h = harness({ reply: () => variants[i] });
    incomplete(await run(h, d), 'EXTRACTION_INVALID'); assert.equal(h.wires.length, 1);
  });
  for (const mode of ['foreign-id', 'duplicate-pair', 'wrong-page', 'withdrawal-on-assert'] as const) await t.test(mode, async () => {
    const h = harness({ bank: bank([memory('M000001', 'I prefer blue.')]), reply: payload => {
      if (payload.pageId === undefined) return { version: 1, dialogueId: d.dialogueId, items: [item(d)] };
      const relation = { itemId: 0, memoryId: mode === 'foreign-id' ? 'INVENTED' : 'M000001',
        relation: mode === 'withdrawal-on-assert' ? 'withdrawal' : 'contradiction' };
      return { version: 1, dialogueId: d.dialogueId, pageId: mode === 'wrong-page' ? 99 : payload.pageId,
        relations: mode === 'duplicate-pair' ? [relation, relation] : [relation] };
    } });
    incomplete(await run(h, d), 'CONFLICT_INVALID'); assert.equal(h.wires.length, 2);
  });
  await t.test('a valid empty semantic result is distinct from failure', async () => {
    const h = harness({ reply: () => ({ version: 1, dialogueId: d.dialogueId, items: [] }) });
    const result = await run(h, d); complete(result); assert.deepEqual(result.output.memories, []);
    assert.equal(result.receipts.rawInvocations, 1);
  });
});

test('cancelled original Raw and ignored encoder abort cannot promote late results or release a concurrent form', async t => {
  await t.test('original Raw Promise remains owned while its fetch is pending', async () => {
    const pending = deferred<unknown>(), controller = new AbortController();
    const h = harness({ reply: () => pending.promise }), d = dialogue();
    const work = run(h, d, 'cancelled', controller.signal);
    await tick(); assert.equal(h.wires.length, 1);
    controller.abort();
    incomplete(await run(h, d, 'concurrent'), 'BUSY'); assert.equal(h.wires.length, 1);
    pending.resolve({ version: 1, dialogueId: d.dialogueId, items: [item(d)] });
    const result = await work; incomplete(result, 'ABORTED');
    assert.equal(result.receipts.calls[0]!.raw?.settlement, 'OBSERVED');
    assert.equal(result.receipts.calls[0]!.raw?.diagnostic?.abortObserved, true);
    assert.equal(h.encodes.length, 0);
  });
  await t.test('late query vector after cancellation is discarded', async () => {
    const pending = deferred<readonly number[]>(), controller = new AbortController();
    const h = harness({ bank: bank([memory('M000001', 'I prefer blue.')]), queryVector: () => pending.promise });
    const work = run(h, dialogue(), 'cancel-encode', controller.signal);
    await tick(); assert.equal(h.encodes.length, 1);
    controller.abort(); pending.resolve(unit());
    const result = await work; incomplete(result, 'ABORTED'); assert.equal(h.wires.length, 1);
  });
  await t.test('abort inside token preflight prevents the first Raw invocation', async () => {
    const controller = new AbortController(), h = harness({ count: () => { controller.abort(); return 100; } });
    const result = await run(h, dialogue(), 'preflight', controller.signal);
    incomplete(result, 'ABORTED'); assert.equal(result.receipts.rawInvocations, 0);
  });
  await t.test('abort after a blocking conflict tokenizer stops planning before any conflict Raw', async () => {
    const controller = new AbortController();
    let conflictMeasurements = 0;
    const h = harness({ bank: bank([memory('M000001', 'I prefer blue.')]), count: messages => {
      const payload = JSON.parse(textContent(messages[1]!.content)) as Payload;
      if (payload.pageId !== undefined) { conflictMeasurements++; controller.abort(); }
      return 100;
    } });
    const result = await run(h, dialogue(), 'conflict-preflight', controller.signal);
    incomplete(result, 'ABORTED'); assert.equal(h.wires.length, 1); assert.equal(conflictMeasurements, 1);
  });
});

function storeFixture(t: TestContext) {
  const parent = realpathSync(tmpdir()), source = realpathSync(fileURLToPath(new URL('../', import.meta.url)));
  const difference = relative(source, parent);
  assert(difference === '..' || difference.startsWith('..' + sep) || isAbsolute(difference), 'TEMP_MUST_BE_EXTERNAL');
  const directory = mkdtempSync(join(parent, 'memory-formation-synthetic-'));
  writeFileSync(join(directory, 'INDEX.json'), JSON.stringify({ version: 1,
    scope: 'SYNTHETIC_SINGLE_NATIVE_EVENT_NO_MODEL_OR_FORMAL_QUALITY' }) + '\n', { flag: 'wx' });
  t.diagnostic('SYNTHETIC_EVIDENCE_RETAINED: ' + directory);
  const store = new MemoryStore(join(directory, 'store.sqlite'));
  t.after(() => store.close()); // Retain files and failed evidence; never remove the fixture directory.
  return store;
}

test('one actual selected event flows through extraction, original Raw, one eligible Proposal and Store once receipt', async t => {
  const store = storeFixture(t), scope = store.ensureScope({ tenantId: 'synthetic', subjectId: 'alice',
    personaId: 'synthetic', relationshipId: 'synthetic' });
  const evidence: Evidence = { speakerId: 'alice', speakerRole: 'subject', mode: 'self_report',
    selectedText: 'I prefer blue.', occurredAt: null };
  // Exactly one originally admitted event. No item-specific events or loop around the selected once slot.
  const event = store.acceptEvent(scope, { source: 'synthetic-explicit-owner', eventKey: 'single-original-turn', evidence });
  const operation = store.beginSelectedExtraction(scope, event); assert('job' in operation);
  let context: MemoryJobCurrentnessContext | undefined, formed: FormationResult | undefined;
  const h = harness({ gate: () => { assert(context); context.assertCurrent(); return true; } });
  const provider: InferenceAdapter = {
    capabilities: { providerId: 'synthetic-formation-composition', modelVersion: 'scripted-not-real-model',
      input: ['text'], structuredOutput: 'validated', cancellation: 'local_drop_only' },
    async proposeMemory(input): Promise<Proposal> {
      assert.deepEqual(input.selectedEvidence, [evidence]);
      formed = await h.engine.form({ dialogue: dialogue([input.selectedEvidence[0]!.selectedText]),
        requestId: operation.job.id, signal: input.signal });
      complete(formed); assert.equal(formed.output.memories.length, 1);
      const candidate = formed.output.memories[0]!;
      assert.equal(candidate.statement, evidence.selectedText); assert.equal(candidate.kind, 'fact');
      // This explicitly eligible self-report has the real native provenance above. Public calendar dates
      // are NOT invented native occurredAt/TTL timestamps; this fixture's native Proposal is unbounded.
      return { kind: 'claim', basis: 'self_report', statement: candidate.statement, validFrom: null, validTo: null };
    },
  };
  const receipt = await extractMemoryJob(store, operation.job, provider, new AbortController().signal,
    { validateCurrent(value) { context = value; value.assertCurrent(); return true; } });
  const published = store.read(scope, { id: receipt.id, revision: 1 }); assert(published);
  assert.equal(published.statement, evidence.selectedText); assert.equal(published.kind, 'claim');
  assert.equal(published.basis, 'self_report'); assert.equal(published.validFrom, null); assert.equal(published.validTo, null);
  assert.deepEqual(published.sourceRefs, [{ id: event.id, revision: event.revision }]);
  assert.notEqual(receipt.id, event.id); assert.equal(h.wires.length, 1);
  const replay = store.beginSelectedExtraction(scope, event);
  assert.deepEqual(replay, { receipt }); assert.equal(h.wires.length, 1);
  assert.equal(store.search(scope, 'blue').length, 1); assert(formed); complete(formed);
  assert.equal(formed.receipts.calls[0]!.raw?.postInvocationCount, 1);
});

test('seventeen-turn dialogue preserves its final-turn fact in one original Raw extraction', async () => {
  const statement = 'I prefer blue.';
  const d = dialogue([...Array.from({ length: 16 }, () => '...'), statement], 'synthetic-seventeen-turn');
  // Extraction item IDs index items, independently of evidence turn indices.
  const candidate = item(d, 0, { statement, evidence: [{ turn: 16, start: 0, end: statement.length }] });
  const h = harness({ reply: payload => ({ version: 1, dialogueId: payload.dialogue.dialogueId, items: [candidate] }) });
  const result = await run(h, d); complete(result);
  assert.deepEqual(result.output, { dialogueId: d.dialogueId, memories: [
    { statement, kind: 'fact', validFrom: d.date, validTo: null, conflicts: [] },
  ] });
  assert.deepEqual(result.actions.items, [candidate]);
  assert.equal(h.wires.length, 1);
  const request = JSON.parse(h.wires[0]!) as { messages: RawTextMessage[] };
  assert.equal(request.messages[0]!.content, MEMORY_FORMATION_EXTRACTION_PROMPT);
  const payload = JSON.parse(textContent(request.messages[1]!.content)) as Payload;
  assert.deepEqual(payload.dialogue, d);
  assert.equal(payload.pageId, undefined);
  assert.equal(result.receipts.calls[0]!.raw?.actualBodyUtf8, h.wires[0]);
  assert.deepEqual(result.receipts.calls.map(receipt => receipt.call.phase), ['extraction']);
  assert.equal(result.receipts.rawInvocations, 1);
  assert.equal(result.receipts.encodeInvocations, 0); assert.equal(h.encodes.length, 0);

  // More turns do not exempt the complete serialized request from its existing body budget.
  const oversized = dialogue(Array.from({ length: 17 }, () => '"'.repeat(4096)), 'synthetic-seventeen-turn-over-budget');
  const over = harness(), rejected = await run(over, oversized);
  incomplete(rejected, 'REQUEST_BUDGET');
  assert.equal(rejected.receipts.rawInvocations, 0); assert.equal(over.wires.length, 0);
  assert.equal(rejected.receipts.encodeInvocations, 0); assert.equal(over.encodes.length, 0);
});


function conflictExample(messages: readonly RawTextMessage[]): { version: number; dialogueId: string; pageId: number; relations: unknown[] } {
  const examples = textContent(messages[0]!.content).split('\n').filter(line => line.startsWith('{"version":'));
  assert.equal(examples.length, 1, 'one unambiguous response example per conflict system prompt');
  return JSON.parse(examples[0]!) as { version: number; dialogueId: string; pageId: number; relations: unknown[] };
}

test('conflict page example binds page one before original counting, fingerprint and Raw send', async t => {
  const f = eightPerItem(), d = { ...f.d, dialogueId: 'synthetic-two-page' }, measured: (readonly RawTextMessage[])[] = [];
  const h = harness({ bank: f.prior, queryVector: f.queryVector, count: messages => { measured.push(messages); return 100; },
    reply: (payload, messages) => payload.pageId === undefined ? f.reply(payload, messages)
      // Deliberately follow the system example's page ID, reproducing the concrete ambiguity.
      : { version: 1, dialogueId: payload.dialogue.dialogueId, pageId: conflictExample(messages).pageId, relations: [] } });
  const result = await run(h, d), requests = h.wires.map(wire => JSON.parse(wire) as { messages: RawTextMessage[] });
  const parent = realpathSync(tmpdir()), source = realpathSync(fileURLToPath(new URL('../', import.meta.url))), difference = relative(source, parent);
  assert(difference === '..' || difference.startsWith('..' + sep) || isAbsolute(difference), 'TEMP_MUST_BE_EXTERNAL');
  const directory = mkdtempSync(join(parent, 'formation-page-prompt-'));
  writeFileSync(join(directory, 'INDEX.json'), JSON.stringify({ synthetic: true, scope: 'SCRIPTED_TWO_PAGE_NATIVE_FORMATION_NO_MODEL', retain: true }) + '\n', { flag: 'wx' });
  writeFileSync(join(directory, 'two-page-result.json'), JSON.stringify({ result, messages: requests.map(request => request.messages), measured }) + '\n', { flag: 'wx' });
  t.diagnostic('SYNTHETIC_EVIDENCE_RETAINED: ' + directory);
  assert.equal(h.wires.length, 3); assert.deepEqual(h.payloads.slice(1).map(payload => payload.pageId), [0, 1]);
  assert.equal(conflictExample(requests[2]!.messages).pageId, 1, 'the second page must not advertise pageId 0');
  complete(result);
  assert.equal(result.receipts.rawInvocations, 3); assert.equal(result.receipts.encodeInvocations, 16);
  for (const [index, request] of requests.entries()) {
    assert.deepEqual(request.messages, measured[index]);
    const receipt: FormationRawReceipt = result.receipts.calls[index]!;
    const bodySha = sha(h.wires[index]!);
    assert.equal(receipt.plannedBodySha256, bodySha); assert.equal(receipt.call.inputSha256, bodySha);
    assert.equal(receipt.plannedBodyBytes, Buffer.byteLength(h.wires[index]!, 'utf8')); assert.equal(receipt.promptTokens, 100);
    assert.equal(receipt.raw?.actualBodyUtf8, h.wires[index]); assert.equal(receipt.raw?.actualBodyUtf8Sha256, bodySha);
    assert.equal(receipt.call.requestId, 'mf-' + sha(JSON.stringify(['synthetic-request', result.receipts.bankReuseKey,
      receipt.call.phase, receipt.call.ordinal, bodySha])));
    if (index > 0) assert.deepEqual({ dialogueId: conflictExample(request.messages).dialogueId, pageId: conflictExample(request.messages).pageId },
      { dialogueId: d.dialogueId, pageId: index - 1 });
  }
});

test('conflict page examples JSON-escape exact dialogue IDs and cannot be replacement directives', async () => {
  const f = eightPerItem(), d = { ...f.d, dialogueId: "synthetic-\"quoted\"-\\path-$&-$`-$'-\n終" };
  const h = harness({ bank: f.prior, queryVector: f.queryVector, reply: (payload, messages) => {
    if (payload.pageId === undefined) return f.reply(payload, messages);
    const example = conflictExample(messages);
    return { version: 1, dialogueId: example.dialogueId, pageId: example.pageId, relations: [] };
  } });
  const result = await run(h, d); complete(result); assert.equal(h.wires.length, 3);
  for (const [ordinal, wire] of h.wires.slice(1).entries()) {
    const example = conflictExample((JSON.parse(wire) as { messages: RawTextMessage[] }).messages);
    assert.equal(example.dialogueId, d.dialogueId); assert.equal(example.pageId, ordinal);
  }
});

test('conflict page one still rejects an old page-zero reply without correction or retry', async () => {
  const f = eightPerItem(), h = harness({ bank: f.prior, queryVector: f.queryVector, reply: (payload, messages) =>
    payload.pageId === undefined ? f.reply(payload, messages) : { version: 1, dialogueId: payload.dialogue.dialogueId, pageId: 0, relations: [] } });
  const result = await run(h, f.d); incomplete(result, 'CONFLICT_INVALID');
  assert.equal(h.wires.length, 3); assert.equal(result.receipts.rawInvocations, 3); assert.equal(result.receipts.encodeInvocations, 16);
  assert.deepEqual(result.receipts.calls.map(receipt => [receipt.call.phase, receipt.call.ordinal]), [['extraction', 0], ['conflict', 0], ['conflict', 1]]);
  assert.equal(result.receipts.calls[2]!.raw?.returnedContentUtf8Sha256,
    sha(JSON.stringify({ version: 1, dialogueId: f.d.dialogueId, pageId: 0, relations: [] })));
  assert.equal('output' in result, false);
});

// These bodies are synthetic and delivered through the original Raw HTTP factory.
test('diagnostics retain exact original returns without changing messages, receipts or results', async () => {
  const events: FormationDiagnostic[] = [], plain = harness(), observed = harness({ onDiagnostic: event => { events.push(event); } });
  const before = await run(plain), after = await run(observed); complete(after);
  assert.equal(JSON.stringify(after), JSON.stringify(before)); assert.deepEqual(observed.wires, plain.wires);
  assert.equal(events.length, 1);
  const event = events[0]!; assert.equal(event.kind, 'MODEL_RETURN');
  if (event.kind !== 'MODEL_RETURN') throw new Error('missing model return');
  const receipt = after.receipts.calls[0]!;
  assert.deepEqual(event.call, receipt.call); assert.notEqual(event.call, receipt.call);
  assert.ok(Object.isFrozen(event) && Object.isFrozen(event.call));
  assert.equal(event.contentStatus, 'COMPLETE');
  assert.equal(event.contentUtf8, JSON.stringify({ version: 1, dialogueId: dialogue().dialogueId, items: [item(dialogue())] }));
  assert.equal(event.contentUtf8Bytes, Buffer.byteLength(event.contentUtf8!, 'utf8'));
  assert.equal(event.contentUtf8Sha256, sha(event.contentUtf8!));
  assert.ok(receipt.raw); // Only the original port/Promise WeakMap pair exposes this receipt.
  assert.equal(receipt.raw.returnedContentUtf8Sha256, event.contentUtf8Sha256);
  assert.equal(receipt.raw.returnedContentUtf8Bytes, event.contentUtf8Bytes);
  assert.equal(receipt.raw.actualBodyUtf8, observed.wires[0]);
  assert.equal('diagnostics' in after, false); assert.equal('diagnostics' in after.receipts, false);
});

const diagnosticInvalidCases: readonly Readonly<{ name: string; body: () => string; path: string; check: string }>[] = [
  { name: 'JSON', body: () => '{', path: '$', check: 'JSON_PARSE' },
  { name: 'keys', body: () => JSON.stringify({ version: 1, dialogueId: dialogue().dialogueId, items: [], extra: true }), path: '$', check: 'EXACT_KEYS' },
  { name: 'enum', body: () => JSON.stringify({ version: 1, dialogueId: dialogue().dialogueId,
    items: [{ ...item(dialogue()), kind: 'imaginary' }] }), path: '$.items[0].kind', check: 'ENUM' },
  { name: 'span', body: () => JSON.stringify({ version: 1, dialogueId: dialogue().dialogueId,
    items: [{ ...item(dialogue()), evidence: [{ turn: 0, start: 0, end: 999 }] }] }), path: '$.items[0].evidence[0].end', check: 'SAFE_INTEGER_RANGE' },
  { name: 'target', body: () => JSON.stringify({ version: 1, dialogueId: dialogue().dialogueId,
    items: [item(dialogue()), { ...item(dialogue()), id: 1, op: 'correct', targets: [1] }] }), path: '$.items[1].targets[0]', check: 'SAFE_INTEGER_RANGE' },
  { name: 'date', body: () => JSON.stringify({ version: 1, dialogueId: dialogue().dialogueId,
    items: [{ ...item(dialogue()), validFrom: '2026-02-30' }] }), path: '$.items[0].validFrom', check: 'DATE_CALENDAR' },
];
for (const example of diagnosticInvalidCases) test('diagnostics identify the actual extraction ' + example.name + ' predicate', async () => {
  const events: FormationDiagnostic[] = [], content = example.body();
  const options = { content: () => content };
  const plain = harness(options), observed = harness({ ...options, onDiagnostic: event => { events.push(event); } });
  const before = await run(plain), after = await run(observed); incomplete(after, 'EXTRACTION_INVALID');
  assert.equal(JSON.stringify(after), JSON.stringify(before)); assert.deepEqual(observed.wires, plain.wires);
  assert.equal(events.length, 2); assert.equal(events[0]!.kind, 'MODEL_RETURN');
  assert.deepEqual(events[1], { kind: 'VALIDATION_FAILURE', call: after.receipts.calls[0]!.call,
    stage: 'extraction', path: example.path, check: example.check });
  assert.equal(after.receipts.encodeInvocations, 0);
});

test('diagnostics cover both native pages with the original three calls plus one terminal failure', async () => {
  const f = eightPerItem(), events: FormationDiagnostic[] = [];
  const h = harness({ bank: f.prior, queryVector: f.queryVector, onDiagnostic: event => { events.push(event); },
    reply: (payload, messages) => payload.pageId === 1
      ? { version: 1, dialogueId: payload.dialogue.dialogueId, pageId: 0, relations: [] } : f.reply(payload, messages) });
  const result = await run(h, f.d); incomplete(result, 'CONFLICT_INVALID');
  assert.equal(h.wires.length, 3); assert.equal(events.length, 4);
  assert.deepEqual(events.slice(0, 3).map(e => e.kind), ['MODEL_RETURN', 'MODEL_RETURN', 'MODEL_RETURN']);
  for (let i = 0; i < 3; i++) {
    const event = events[i]!; assert.equal(event.kind, 'MODEL_RETURN');
    if (event.kind === 'MODEL_RETURN') {
      assert.deepEqual(event.call, result.receipts.calls[i]!.call);
      assert.equal(event.contentUtf8Sha256, result.receipts.calls[i]!.raw!.returnedContentUtf8Sha256);
    }
  }
  assert.deepEqual(events[3], { kind: 'VALIDATION_FAILURE', call: result.receipts.calls[2]!.call,
    stage: 'conflict', path: '$.pageId', check: 'PAGE_ID' });
});

test('diagnostics bound content by original maxFinalBytes and never label invalid UTF8 as complete', async () => {
  for (const [content, status] of [['x'.repeat(512), 'COMPLETE'], ['y'.repeat(513), 'TOO_LARGE'], ['\ud800', 'NON_UTF8']] as const) {
    const h = harness(), events: FormationDiagnostic[] = [];
    // Deliberately malformed custom-port finals test the core boundary; they have no original HTTP receipt.
    const core = createMemoryFormation({ ...h.config, rawConfig: { ...http, maxFinalBytes: 512 },
      rawText: { async generate() { return content; } }, onDiagnostic: event => { events.push(event); } });
    const result = await core.form({ dialogue: dialogue(), requestId: 'diagnostic-bounds', signal: new AbortController().signal });
    const event = events[0]!; assert.equal(event.kind, 'MODEL_RETURN');
    if (event.kind !== 'MODEL_RETURN') throw new Error('missing model return');
    assert.equal(event.contentStatus, status); assert.equal(event.contentUtf8, status === 'COMPLETE' ? content : null);
    assert.equal(event.contentUtf8Bytes, status === 'NON_UTF8' ? null : Buffer.byteLength(content));
    assert.equal(event.contentUtf8Sha256, status === 'NON_UTF8' ? null : sha(content));
    assert.equal(result.receipts.calls[0]!.raw, null); assert.ok(events.length <= 2);
  }
});

test('diagnostics never capture rejected HTTP envelopes', async () => {
  const events: FormationDiagnostic[] = [], h = harness();
  const raw = createRawTextHttpPortWithDiagnostics(http, { fetch: async () => new Response(JSON.stringify({
    choices: [{ index: 0, finish_reason: 'length', message: { role: 'assistant', content: 'synthetic rejected body' } }],
  }), { headers: { 'content-type': 'application/json' } }) });
  const result = await createMemoryFormation({ ...h.config, rawText: raw.port, onDiagnostic: event => { events.push(event); } })
    .form({ dialogue: dialogue(), requestId: 'rejected', signal: new AbortController().signal });
  incomplete(result, 'RAW_FAILED'); assert.equal(events.length, 0); assert.ok(result.receipts.calls[0]!.raw);
});

test('diagnostics callback failure or cancellation stops before encoding or another Raw call', async () => {
  for (const failure of ['sync', 'async', 'abort'] as const) {
    const controller = new AbortController(), events: FormationDiagnostic[] = [];
    const h = harness({ bank: bank([memory('prior', 'I prefer red.')]), onDiagnostic: event => {
      events.push(event);
      if (failure === 'abort') { controller.abort(); return; }
      if (failure === 'async') return Promise.reject(new Error('synthetic diagnostic failure'));
      throw new Error('synthetic diagnostic failure');
    } });
    const result = await run(h, dialogue(), 'diagnostic-failure-' + failure, controller.signal);
    incomplete(result, failure === 'abort' ? 'ABORTED' : 'INTERNAL_FAILURE');
    assert.equal(events.length, 1); assert.equal(h.wires.length, 1); assert.equal(h.encodes.length, 0);
    assert.equal(result.receipts.rawInvocations, 1); assert.ok(result.receipts.calls[0]!.raw);
  }
});


type SchemaNode = { type?: string | string[]; properties?: Record<string, SchemaNode>; required?: string[];
  additionalProperties?: boolean; const?: unknown; enum?: unknown[]; items?: SchemaNode;
  minItems?: number; maxItems?: number; minLength?: number; maxLength?: number; minimum?: number; maximum?: number; pattern?: string };
type SchemaWire = { model: string; stream: boolean; max_tokens: number; messages: RawTextMessage[];
  response_format?: { type: string; json_schema: { name: string; strict: boolean; schema: SchemaNode } } };
function closedSchema(node: SchemaNode): void {
  if (node.type === 'object') {
    assert.equal(node.additionalProperties, false); assert.deepEqual(node.required, Object.keys(node.properties!));
    for (const property of Object.values(node.properties!)) closedSchema(property);
  }
  if (node.items) closedSchema(node.items);
  assert.equal(Object.hasOwn(node, 'uniqueItems'), false);
  if (node.pattern) assert.equal(node.minLength === undefined && node.maxLength === undefined, true);
}

test('structured output absent and off preserve the exact original message and recipe body bytes', async () => {
  const plain = harness(), off = harness({ structuredOutput: 'off' });
  const before = await run(plain), after = await run(off); complete(after);
  assert.equal(JSON.stringify(after), JSON.stringify(before)); assert.deepEqual(off.wires, plain.wires);
  const messages = [{ role: 'system', content: MEMORY_FORMATION_EXTRACTION_PROMPT },
    { role: 'user', content: JSON.stringify({ version: 1, dialogue: dialogue() }) }];
  assert.equal(off.wires[0], JSON.stringify({ model: http.model, stream: false, max_tokens: 4096, messages,
    temperature: 0, top_p: 1, chat_template_kwargs: { enable_thinking: false, medium_effort: false } }));
});

test('structured output native extraction body binds the fixed schema and coexists with original diagnostics', async () => {
  const d = dialogue(['I keep 日本語 notes 😀.'], 'schema-"$&\\-雪'), events: FormationDiagnostic[] = [];
  const h = harness({ structuredOutput: 'json-schema-v1', onDiagnostic: event => { events.push(event); } });
  const result = await run(h, d); complete(result);
  const wire = JSON.parse(h.wires[0]!) as SchemaWire, format = wire.response_format!;
  assert.equal(format.type, 'json_schema'); assert.equal(format.json_schema.name, 'memory_formation_extraction_v1');
  assert.equal(format.json_schema.strict, true); const schema = format.json_schema.schema; closedSchema(schema);
  assert.equal(schema.properties!.version!.const, 1); assert.equal(schema.properties!.dialogueId!.const, d.dialogueId);
  const items = schema.properties!.items!; assert.equal(items.minItems, 0); assert.equal(items.maxItems, 16);
  const fields = items.items!.properties!;
  assert.deepEqual(fields.op!.enum, ['assert', 'change', 'correct', 'withdraw', 'do_not_remember', 'joke']);
  assert.deepEqual(fields.kind!.enum, ['fact', 'preference', 'plan', 'inference', 'self', 'episode']);
  assert.equal(fields.statement!.maxLength, 256); assert.equal(fields.evidence!.maxItems, 16);
  assert.equal(fields.evidence!.items!.properties!.turn!.maximum, d.turns.length - 1);
  assert.equal(fields.evidence!.items!.properties!.end!.maximum, d.turns[0]!.text.length);
  const r = result.receipts.calls[0]!; assert.ok(r.raw);
  assert.equal(r.raw.actualBodyUtf8, h.wires[0]); assert.equal(r.plannedBodySha256, sha(h.wires[0]!));
  assert.equal(r.call.inputSha256, r.raw.actualBodyUtf8Sha256); assert.equal(r.plannedBodyBytes, Buffer.byteLength(h.wires[0]!));
  assert.equal(events.length, 1); assert.deepEqual(events[0]!.call, r.call);
  assert.equal('structuredOutput' in result, false); assert.equal('structuredOutput' in result.receipts, false);
  const plain = harness(); await run(plain, d);
  assert.deepEqual(wire.messages, (JSON.parse(plain.wires[0]!) as SchemaWire).messages);
  assert.notEqual(r.plannedBodySha256, sha(plain.wires[0]!));
});

test('structured output conflict pages bind exact page and escaped original ID enums', async () => {
  const f = eightPerItem(), d = dialogue(f.d.turns.map(t => t.text), 'page-"$&\\-雪');
  const prior: FormationBank = { ...f.prior,
    records: f.prior.records.map(r => ({ ...r, memoryId: r.memoryId + '-"雪\\' })),
    embeddings: f.prior.embeddings.map(e => ({ ...e, memoryId: e.memoryId + '-"雪\\' })) };
  const h = harness({ bank: prior, reply: f.reply, queryVector: f.queryVector, structuredOutput: 'json-schema-v1' });
  const result = await run(h, d); complete(result); assert.equal(h.wires.length, 3);
  for (const [index, serialized] of h.wires.slice(1).entries()) {
    const wire = JSON.parse(serialized) as SchemaWire, payload = JSON.parse(textContent(wire.messages[1]!.content)) as Payload;
    const schema = wire.response_format!.json_schema.schema; closedSchema(schema);
    assert.equal(schema.properties!.dialogueId!.const, d.dialogueId); assert.equal(schema.properties!.pageId!.const, index);
    const relations = schema.properties!.relations!, fields = relations.items!.properties!;
    assert.equal(relations.maxItems, 16 * 64); assert.deepEqual(fields.itemId!.enum, Array.from({ length: 16 }, (_, i) => i));
    assert.deepEqual(fields.memoryId!.enum, payload.prior!.map(r => r.memoryId));
    assert.deepEqual(fields.relation!.enum, ['equivalent', 'temporal_replacement', 'correction', 'withdrawal', 'contradiction']);
    const r: FormationRawReceipt = result.receipts.calls[index + 1]!;
    assert.equal(r.raw!.actualBodyUtf8, serialized); assert.equal(r.plannedBodyBytes, Buffer.byteLength(serialized));
    assert.equal(r.plannedBodySha256, sha(serialized)); assert.equal(r.raw!.actualBodyUtf8Sha256, r.plannedBodySha256);
  }
});

test('structured output schema bytes cause original page shrinking and extraction budget refusal before dispatch', async () => {
  const prior = bank(Array.from({ length: 4 }, (_, i) => memory('M' + i, 'Synthetic prior ' + i + 'x'.repeat(1000))));
  const plain = harness({ bank: prior }); complete(await run(plain)); assert.equal(plain.wires.length, 2);
  const limit = Buffer.byteLength(plain.wires[1]!, 'utf8');
  const h = harness({ bank: prior, structuredOutput: 'json-schema-v1', rawConfig: { ...http, maxRequestBytes: limit } });
  const result = await run(h); complete(result); assert.equal(h.wires.length, 3);
  assert.ok(h.payloads[1]!.prior!.length < 4); assert.equal(h.payloads.slice(1).reduce((n, p) => n + p.prior!.length, 0), 4);
  assert.ok(result.receipts.calls.every(r => r.plannedBodyBytes <= limit && r.plannedBodyBytes === r.raw!.actualBodyUtf8Bytes));
  const refused = harness({ structuredOutput: 'json-schema-v1', rawConfig: { ...http, maxRequestBytes: Buffer.byteLength(plain.wires[0]!) } });
  incomplete(await run(refused), 'REQUEST_BUDGET'); assert.equal(refused.wires.length, 0);
});

test('structured output cannot dispatch a conflict page when schema overhead requires a third page', async () => {
  const f = eightPerItem(), plain = harness({ bank: f.prior, reply: f.reply, queryVector: f.queryVector });
  complete(await run(plain, f.d));
  const limit = Math.max(...plain.wires.map(w => Buffer.byteLength(w)));
  const h = harness({ bank: f.prior, reply: f.reply, queryVector: f.queryVector, structuredOutput: 'json-schema-v1',
    rawConfig: { ...http, maxRequestBytes: limit } });
  incomplete(await run(h, f.d), 'PAGE_LIMIT'); assert.equal(h.wires.length, 1); assert.equal(h.payloads[0]!.pageId, undefined);
});

test('structured output keeps original semantic validators and never retries an HTTP schema rejection', async () => {
  const events: FormationDiagnostic[] = [], invalid = harness({ structuredOutput: 'json-schema-v1',
    content: () => JSON.stringify({ version: 1, dialogueId: dialogue().dialogueId, items: [{ ...item(dialogue()), validFrom: '2026-02-30' }] }),
    onDiagnostic: event => { events.push(event); } });
  incomplete(await run(invalid), 'EXTRACTION_INVALID'); assert.equal(invalid.wires.length, 1);
  assert.equal(events.at(-1)!.kind, 'VALIDATION_FAILURE');
  let posts = 0; const received: SchemaWire[] = [];
  const raw = createRawTextHttpPortWithDiagnostics(http, { fetch: async (_url, init) => {
    posts++; received.push(JSON.parse(String(init!.body)) as SchemaWire);
    return new Response('{"error":"synthetic schema rejected"}', { status: 400, headers: { 'content-type': 'application/json' } });
  } });
  const h = harness(), engine = createMemoryFormation({ ...h.config, rawText: raw.port, structuredOutput: 'json-schema-v1' });
  const result = await engine.form({ dialogue: dialogue(), requestId: 'schema-rejection', signal: new AbortController().signal });
  incomplete(result, 'RAW_FAILED'); assert.equal(posts, 1); assert.equal(result.receipts.rawInvocations, 1);
  assert.ok(received[0]!.response_format); // Assert outside fetch so a swallowed assertion cannot impersonate HTTP 400.
});
