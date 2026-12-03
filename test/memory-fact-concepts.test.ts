import assert from 'node:assert/strict';
import { test } from 'node:test';
import { createRawTextHttpPortWithDiagnostics, RAW_TEXT_HTTP_LIMITS } from '../src/raw-text-http.ts';
import type { RawTextPort } from '../src/raw-text-http.ts';
import { STUDENT_TARGET } from '../src/corpus-teacher-types.ts';
import { calibrateFactConcepts, createMemoryFactConceptIndex, encodeMemoryFactPassages, FACT_LIMITS,
  memoryFactPassages, startMemoryFactExtraction } from '../src/memory-fact-concepts.ts';
import type { FactExtractionRow, FactMemory, FactSpan, GroundedFact, GroundedMention, FactTokenizer } from '../src/memory-fact-concepts.ts';
import { conceptTextHash, fitEntityPairScorer, resolveMemoryEntities, SYNTHETIC_FACT_EMBEDDING } from '../src/memory-entity-resolution.ts';
import type { EntityMentionPoint, EntityTrainingPair, PassageVector } from '../src/memory-entity-resolution.ts';

const basis = (axis: number): number[] => Array.from({ length: 384 }, (_, i) => i === axis ? 1 : 0);
const angle = (degrees: number) => { const v = basis(0); v[0] = Math.cos(degrees * Math.PI / 180); v[1] = Math.sin(degrees * Math.PI / 180); return v; };
const memory = (id: string, originalText = 'Ada badge 42 likes tea.', patch: Partial<FactMemory> = {}): FactMemory =>
  ({ memoryId: id, revision: 1, rootEventRefs: [{ id: 'root-' + id, revision: 1 }], originalText,
    language: 'en', observedAt: 0, validFrom: null, validTo: null, revoked: false, ...patch });
const synthetic = (id: string, kind: 'atom' | 'mention', text: string, embedding384 = basis(0)): PassageVector =>
  ({ id, kind, textSha256: conceptTextHash(text), modelId: SYNTHETIC_FACT_EMBEDDING.modelId,
    modelRevision: SYNTHETIC_FACT_EMBEDDING.revision, provenance: 'SYNTHETIC_TEST_ONLY', embedding384 });
function row(id: string, values = ['tea'], options: Readonly<{
  verb?: string; name?: string; key?: string; memory?: Partial<FactMemory>; fact?: Partial<GroundedFact>;
}> = {}): FactExtractionRow {
  const name = options.name ?? 'Ada', key = options.key ?? '42', verb = options.verb ?? 'likes';
  const lines = values.map(v => name + ' badge ' + key + ' ' + verb + ' ' + v + '.');
  const m = memory(id, lines.join(' '), options.memory), first = m.originalText.indexOf(name);
  const mentions: GroundedMention[] = values.length === 0 ? [] : [{
    id: 'subject', span: [first, first + name.length], context: [0, m.originalText.length], kind: 'named',
    entityType: 'person', canonical: 'person', identity: { namespace: 'badge-id', value: key,
      span: [m.originalText.indexOf(key), m.originalText.indexOf(key) + key.length] }, unresolved: false,
  }];
  let offset = 0;
  const facts = values.map((value, i): GroundedFact => {
    const start = offset, end = start + lines[i]!.length, vStart = m.originalText.indexOf(value, start); offset = end + 1;
    return { id: 'f' + i, span: [start, end], subject: 'subject', relation: 'likes',
      value: { kind: 'text', value, unit: null, mention: null, span: [vStart, vStart + value.length] },
      polarity: 'positive', modality: 'asserted', time: { kind: 'unspecified', start: null, end: null, span: null },
      unresolved: [], ...options.fact };
  });
  return { memory: m, status: 'COMPLETE', reason: null, mentions, facts, claims: 'MODEL_CLAIMS_NOT_AUTHENTICATED' };
}
const noAssertion = (id: string, patch: Partial<FactMemory> = {}): FactExtractionRow =>
  ({ memory: memory(id, 'A synthetic greeting.', patch), status: 'COMPLETE', reason: null, mentions: [], facts: [], claims: 'MODEL_CLAIMS_NOT_AUTHENTICATED' });
const vectors = (rows: readonly FactExtractionRow[]) => memoryFactPassages(rows).map(p =>
  synthetic(p.id, p.kind, p.text, basis(p.kind === 'mention' ? 0 : p.text.includes('cake') ? 2 : 1)));
const envelope = (rows: readonly FactExtractionRow[]) => ({ version: 1,
  memories: rows.filter(r => !r.memory.revoked).map((r, i) => ({ memoryId: 'm' + i, mentions: r.mentions, facts: r.facts })) });
const tokenizer: FactTokenizer = { kind: 'SYNTHETIC_TEST_ONLY', thinking: 'off', count: () => 500 };
function start(rows: readonly FactExtractionRow[], raw: RawTextPort, options: Partial<Parameters<typeof startMemoryFactExtraction>[0]> = {}) {
  return startMemoryFactExtraction({ memories: rows.map(r => r.memory), raw,
    model: { repo: STUDENT_TARGET.repo, revision: STUDENT_TARGET.revision, maxTokens: 4096 },
    tokenizer, requestId: 'synthetic-extraction', signal: new AbortController().signal, validateBeforeSend: () => true,
    timeoutMs: 1000, ...options });
}
async function extract(rows: readonly FactExtractionRow[], mutate?: (payload: any) => void) {
  const payload = structuredClone(envelope(rows)); mutate?.(payload);
  return start(rows, { generate: async () => JSON.stringify(payload) }).result;
}
function deferred<T>() { let resolve!: (value: T) => void; const promise = new Promise<T>(r => { resolve = r; }); return { promise, resolve }; }
const tick = () => new Promise<void>(r => setImmediate(r));
function point(id: string, vector = basis(0), extras: Partial<EntityMentionPoint> = {}): EntityMentionPoint {
  const context = 'Name independent context', surface = 'Name';
  const base: EntityMentionPoint = { id, surface, context, start: 0, end: 4, kind: 'named', entityType: 'person',
    canonical: 'person', identity: null, unresolved: false, vector: synthetic(id, 'mention', context, vector) };
  return { ...base, ...extras };
}
function trainingPair(family: string, positive: boolean): EntityTrainingPair {
  const leftContext = 'Left ab', rightContext = positive ? 'Right cd' : 'Other zz';
  const left = point(family + '-l', basis(0), { context: leftContext, surface: 'Left', end: 4,
    vector: synthetic(family + '-l', 'mention', leftContext) });
  const right = point(family + '-r', basis(0), { context: rightContext, surface: positive ? 'Right' : 'Other', end: 5,
    canonical: positive ? 'person' : 'different', vector: synthetic(family + '-r', 'mention', rightContext, positive ? angle(40) : basis(3)) });
  return { family, left, right, sameEntity: positive };
}
const fitRows = [trainingPair('fit-p1', true), trainingPair('fit-p2', true), trainingPair('fit-n1', false), trainingPair('fit-n2', false)];
const calRows = [trainingPair('cal-p1', true), trainingPair('cal-p2', true), trainingPair('cal-n1', false), trainingPair('cal-n2', false)];
const entityScorer = fitEntityPairScorer({ mode: 'SYNTHETIC_TEST_ONLY', fit: fitRows, calibration: calRows });
const dev = (id: string, vector: number[]) => ({ id, text: id, vector: synthetic(id, 'atom', id, vector) });
const factCalibration = calibrateFactConcepts({ mode: 'SYNTHETIC_TEST_ONLY', devSamples: [
  { family: 'fresh-dev-positive', query: dev('positive', basis(1)), candidates: [{ concept: 'a', passage: dev('prototype-a', basis(1)) }], expectedConcept: 'a' },
  { family: 'fresh-dev-negative', query: dev('negative', basis(2)), candidates: [{ concept: 'a', passage: dev('prototype-b', basis(1)) }], expectedConcept: null },
] });
const index = (calibrated = true) => createMemoryFactConceptIndex({ namespace: 'synthetic-overlap', mode: 'SYNTHETIC_TEST_ONLY',
  entityScorer: calibrated ? entityScorer : null, factCalibration: calibrated ? factCalibration : null, forgetHalfLifeMs: 1000 });

test('maximum-count small schema fixture fits original Raw final byte cap and preserves exact native receipt key', async () => {
  const rows = Array.from({ length: 4 }, (_, i) => {
    const r = row('private-family-name-' + i, ['tea', 'cake', 'soup', 'rice']);
    const mentions = r.facts.map((f, j): GroundedMention => ({ ...r.mentions[0]!, id: 's' + j,
      span: [f.span[0], f.span[0] + 3], context: f.span, identity: { namespace: 'badge-id', value: '42',
        span: [f.span[0] + 10, f.span[0] + 12] } }));
    return { ...r, mentions, facts: r.facts.map((f, j) => ({ ...f, subject: 's' + j })) };
  });
  const content = JSON.stringify(envelope(rows));
  assert(Buffer.byteLength(content) < RAW_TEXT_HTTP_LIMITS.finalBytes);
  let calls = 0, actualBody: any;
  const native = createRawTextHttpPortWithDiagnostics({ endpoint: 'http://127.0.0.1:1/v1/chat/completions',
    model: STUDENT_TARGET.repo, protocol: 'openai-chat-completions', maxTokens: 4096,
    requestRecipe: { kind: 'nemotron-3.5-vllm-text-v1', thinking: 'medium', temperature: .6, topP: .95 } },
  { fetch: async (_url, init) => {
    calls++; actualBody = JSON.parse(String(init?.body));
    return new Response(JSON.stringify({ choices: [{ index: 0, finish_reason: 'stop', message: { role: 'assistant', content } }] }),
      { headers: { 'content-type': 'application/json' } });
  } });
  let counts = 0;
  const attempt = start(rows, native.port, { tokenizer: { ...tokenizer, kind: 'SYNTHETIC_TEST_ONLY', thinking: 'medium',
    count: messages => { counts++; assert(!JSON.stringify(messages).includes('private-family-name')); assert(!JSON.stringify(messages).includes('root-')); return 500; } } });
  const result = await attempt.result;
  assert.equal(result.status, 'COMPLETE'); assert.equal(result.rows.length, 4); assert.equal(counts, 1); assert.equal(calls, 1);
  assert.equal(actualBody.max_tokens, 4096); assert.deepEqual(actualBody.chat_template_kwargs, { enable_thinking: true, medium_effort: true });
  assert(attempt.originalRequest() instanceof Promise); assert.equal(result.observation?.postInvocationCount, 1);
  assert.equal(attempt.readObservation()?.returnedContentUtf8Sha256, conceptTextHash(content));
  assert.equal(result.tokenizer, 'SYNTHETIC_TEST_ONLY');
});

test('closed schema rejects duplicate JSON keys, extra fields, invalid mapping and over-cap facts without truncation', async () => {
  const rows = [row('one'), row('two')];
  for (const mutate of [
    (p: any) => { p.memories.reverse(); },
    (p: any) => { p.memories[0].extra = true; },
    (p: any) => { p.memories[0].facts = Array(5).fill(p.memories[0].facts[0]); },
    (p: any) => { p.memories.pop(); },
    (p: any) => { p.memories[0].facts[0].value.value = null; },
    (p: any) => { p.memories[0].mentions[0].identity.namespace = 'name'; },
  ]) {
    const result = await extract(rows, mutate);
    assert.equal(result.status, 'INCOMPLETE'); assert.equal(result.rows.length, 2);
    assert(result.rows.every(r => r.facts.length === 0));
  }
  const raw = JSON.stringify(envelope(rows)).replace('"version":1', '"version":1,"version":1');
  const duplicate = await start(rows, { generate: async () => raw }).result;
  assert.equal(duplicate.reason, 'FACT_CONCEPT_DUPLICATE_JSON_KEY');
});

test('UTF16 original spans reject wrong bounds, split emoji, and evidence outside its own memory', async () => {
  const r = row('unicode', ['tea'], { name: '😀Ada' });
  assert.equal((await extract([r])).status, 'COMPLETE');
  for (const span of [[0, 1], [-1, 5], [0, 999], [4, 4]]) {
    const bad = await extract([r], p => { p.memories[0].mentions[0].span = span; });
    assert.equal(bad.status, 'INCOMPLETE');
  }
  const badValue = await extract([row('a', ['tea', 'cake'])], p => { p.memories[0].facts[0].value.span = p.memories[0].facts[1].span; });
  assert.equal(badValue.status, 'INCOMPLETE');
});

test('tokenizer failure, token cap, batch cap and pre-cancel preserve all denominator rows with zero Raw calls', async () => {
  let calls = 0; const raw: RawTextPort = { generate: async () => { calls++; return '{}'; } };
  for (const count of [() => 8193, () => NaN, () => { throw new Error('synthetic tokenizer failure'); }]) {
    const result = await start([row('a')], raw, { tokenizer: { kind: 'SYNTHETIC_TEST_ONLY', thinking: 'off', count } }).result;
    assert.equal(result.status, 'INCOMPLETE'); assert.equal(result.outcome, 'NO_CALL'); assert.equal(result.rows.length, 1);
  }
  const over = await start(Array.from({ length: 5 }, (_, i) => row('m' + i)), raw).result;
  assert.equal(over.rows.length, 5); assert.equal(over.status, 'INCOMPLETE');
  const cancelled = await start([row('a')], raw, { signal: AbortSignal.abort() }).result;
  assert.equal(cancelled.outcome, 'NO_CALL'); assert.equal(calls, 0);
});

test('one original call preserves gate/signal, snapshots mutation, and null observation remains unavailable', async () => {
  const r = structuredClone(row('source')), pending = deferred<string>(), originalText = r.memory.originalText;
  const controller = new AbortController(), gate = () => true;
  let calls = 0;
  const attempt = start([r], { generate: input => {
    calls++; assert.equal(input.signal, controller.signal); assert.equal(input.validateBeforeSend, gate);
    assert.equal(input.effort?.maxTokens, 4096); return pending.promise;
  } }, { signal: controller.signal, validateBeforeSend: gate });
  (r.memory as { originalText: string }).originalText = 'Changed after send.';
  pending.resolve(JSON.stringify(envelope([row('source')])));
  const result = await attempt.result;
  assert.equal(result.status, 'COMPLETE'); assert.equal(result.rows[0]!.memory.originalText, originalText);
  assert.equal(attempt.originalRequest(), pending.promise); assert.equal(calls, 1); assert.equal(result.observation, null);
});

test('cancel, timeout and rejection are UNKNOWN without retry; late output cannot replace an incomplete result', async () => {
  for (const cancel of [true, false]) {
    const pending = deferred<string>(), controller = new AbortController(); let calls = 0;
    const attempt = start([row('a')], { generate: () => { calls++; return pending.promise; } },
      { signal: controller.signal, timeoutMs: cancel ? 1000 : 10 });
    if (cancel) controller.abort();
    const result = await attempt.result;
    assert.equal(result.status, 'INCOMPLETE'); assert.equal(result.outcome, 'UNKNOWN'); assert.equal(calls, 1);
    assert.equal(attempt.originalRequest(), pending.promise);
    pending.resolve(JSON.stringify(envelope([row('a')]))); await tick();
    assert.equal(result.status, 'INCOMPLETE'); assert.equal(result.rows[0]!.facts.length, 0);
  }
  let calls = 0;
  const result = await start([row('a')], { generate: async () => { calls++; throw new Error('network unknown'); } }).result;
  assert.equal(result.outcome, 'UNKNOWN'); assert.equal(calls, 1);
});

test('encoder uses serial max-four candidate passages, discards query vector, and snapshots caller mutation', async () => {
  const rows = [row('a', ['tea', 'cake', 'soup', 'rice']), row('b', ['tea', 'cake', 'soup', 'rice'])];
  const expected = memoryFactPassages(rows), mutable = structuredClone(rows);
  const controller = new AbortController(); let active = 0, maxActive = 0, calls = 0;
  const result = await encodeMemoryFactPassages({ rows: mutable, source: { kind: 'SYNTHETIC_TEST_ONLY', encode: async request => {
    active++; maxActive = Math.max(maxActive, active); calls++;
    assert(request.query.length > 0); assert(request.candidates.length <= 4); assert.equal(request.signal, controller.signal);
    (mutable[0]!.memory as { originalText: string }).originalText = 'mutated';
    await tick(); active--;
    return { query: basis(30), candidates: [...request.candidates].reverse().map(c => ({ ref: c.ref, embedding: basis(1) })) };
  } }, requestId: 'fresh-passages', signal: controller.signal, validateBeforeSend: () => true });
  assert.equal(result.status, 'COMPLETE'); assert.equal(calls, 3); assert.equal(maxActive, 1);
  assert.deepEqual(result.vectors.map(v => v.id), expected.map(p => p.id)); assert(result.vectors.every(v => v.embedding384[1] === 1 && v.embedding384[30] === 0));
  assert.equal(Object.isFrozen(controller.signal), false); controller.abort();
});

test('encoder rejects wrong reference/count/dimension/nonfinite outputs and cancellation, retaining no partial vector bank', async () => {
  for (const variant of ['ref', 'count', 'dimension', 'finite', 'cancel']) {
    const controller = new AbortController();
    const result = await encodeMemoryFactPassages({ rows: [row('a')], source: { kind: 'SYNTHETIC_TEST_ONLY', encode: async request => {
      if (variant === 'cancel') controller.abort();
      const candidates = request.candidates.map(c => ({ ref: variant === 'ref' ? { id: 'wrong', revision: 1 } : c.ref,
        embedding: variant === 'dimension' ? [1] : variant === 'finite' ? [NaN, ...basis(1).slice(1)] : basis(1) }));
      return { query: basis(0), candidates: variant === 'count' ? candidates.slice(1) : candidates };
    } }, requestId: 'bad-passages', signal: controller.signal, validateBeforeSend: () => true });
    assert.equal(result.status, 'INCOMPLETE'); assert.equal(result.vectors.length, 0);
  }
});
test('numeric pair fitting is deterministic, family-disjoint and calibrated only on explicit labels', () => {
  assert.equal(entityScorer.status, 'CALIBRATED'); assert(entityScorer.coefficients.some(w => w !== 0));
  assert.deepEqual(entityScorer, fitEntityPairScorer({ mode: 'SYNTHETIC_TEST_ONLY', fit: fitRows, calibration: calRows }));
  assert.throws(() => fitEntityPairScorer({ mode: 'SYNTHETIC_TEST_ONLY', fit: fitRows, calibration: fitRows }), /FAMILY_LEAK/);
  const empty = fitEntityPairScorer({ mode: 'SYNTHETIC_TEST_ONLY', fit: [], calibration: [] });
  assert.equal(empty.status, 'LOCAL_UNCALIBRATED'); assert.equal(empty.threshold, null);
  assert.throws(() => resolveMemoryEntities({ mode: 'E5', mentions: [], scorer: { ...entityScorer, mode: 'E5' } }), /SCORER_BINDING/);
  assert.throws(() => createMemoryFactConceptIndex({ namespace: 'fake-native', mode: 'E5', forgetHalfLifeMs: 10,
    factCalibration: { ...factCalibration, mode: 'E5' } }), /CALIBRATION_BINDING/);
});

test('aliases merge through contextual scorer; homonyms with conflicting grounded keys and unresolved pronouns stay local', () => {
  const alias = point('alias', basis(0), { surface: 'Sora', context: 'Sora independent context', end: 4,
    vector: synthetic('alias', 'mention', 'Sora independent context') });
  const result = resolveMemoryEntities({ mode: 'SYNTHETIC_TEST_ONLY', scorer: entityScorer, mentions: [
    point('a'), alias, point('homonym1', basis(0), { context: 'Name badge 42', vector: synthetic('homonym1', 'mention', 'Name badge 42'), identity: { namespace: 'badge', value: '42', span: [11, 13] } }),
    point('homonym2', basis(0), { context: 'Name badge 77', vector: synthetic('homonym2', 'mention', 'Name badge 77'), identity: { namespace: 'badge', value: '77', span: [11, 13] } }),
    point('pronoun', basis(0), { kind: 'pronoun' }), point('unresolved', basis(0), { unresolved: true }),
  ] });
  const byId = new Map(result.assignments.map(a => [a.mentionId, a]));
  assert.equal(byId.get('a')!.entityId, byId.get('alias')!.entityId);
  assert.notEqual(byId.get('homonym1')!.entityId, byId.get('homonym2')!.entityId);
  assert.equal(byId.get('pronoun')!.resolution, 'LOCAL'); assert.equal(byId.get('unresolved')!.resolution, 'LOCAL');
  const spellingOnly = ['x', 'y'].map(id => point(id, basis(0), { context: 'Name', vector: synthetic(id, 'mention', 'Name') }));
  assert(resolveMemoryEntities({ mentions: spellingOnly, mode: 'SYNTHETIC_TEST_ONLY', scorer: entityScorer }).assignments.every(a => a.resolution === 'LOCAL'));
});

test('complete-link blocks the transitivity trap and reports top8 candidate limits without dropping mentions', () => {
  const trap = resolveMemoryEntities({ mode: 'SYNTHETIC_TEST_ONLY', scorer: entityScorer,
    mentions: [point('a', angle(0)), point('b', angle(30)), point('c', angle(60))] });
  assert.equal(new Set(trap.assignments.map(a => a.entityId)).size, 2);
  const larger = resolveMemoryEntities({ mode: 'SYNTHETIC_TEST_ONLY', scorer: entityScorer,
    mentions: Array.from({ length: 20 }, (_, i) => point('mention-' + i)) });
  assert.equal(larger.coverage, 'TOP8_COMPLETE_LINK_NOT_GLOBAL'); assert.equal(larger.candidateLimited, true);
  assert.equal(larger.assignments.length, 20); assert(larger.candidateEdges <= 160);
  const sizes = new Map<string, number>();
  larger.assignments.forEach(a => sizes.set(a.entityId, (sizes.get(a.entityId) ?? 0) + 1));
  assert([...sizes.values()].every(n => n <= 17));
});

test('A+B has exactly the union of A and B addresses; paraphrase uses original semantic prototype admission', () => {
  const rows = [row('A'), row('B', ['cake']), row('AB', ['tea', 'cake']), row('Aprime', ['tea'], { verb: 'enjoys', memory: { language: 'ja' } })];
  const result = index().upsert({ rows, vectors: vectors(rows), asOf: 0 });
  assert.equal(result.status, 'COMPLETE'); assert.equal(result.semanticStatus, 'CALIBRATED');
  const mapped = new Map(result.rows.map(r => [r.memoryId, r]));
  assert.equal(mapped.get('A')!.concepts.length, 1); assert.equal(mapped.get('B')!.concepts.length, 1);
  assert.notDeepEqual(mapped.get('A')!.concepts, mapped.get('B')!.concepts);
  assert.deepEqual(mapped.get('AB')!.concepts, [...mapped.get('A')!.concepts, ...mapped.get('B')!.concepts].sort());
  assert.deepEqual(mapped.get('Aprime')!.concepts, mapped.get('A')!.concepts);
  assert(result.blocks.every(b => b.snapshot.calibration.status === 'CALIBRATED_ON_DEV'));
  assert(result.blocks.every(b => b.snapshot.concepts.every(c => c.members.length <= 4)));
});

test('value/unit, canonical relation, polarity, modality and explicit time are hard gates before identical vectors', () => {
  const base = row('a'), variants = [
    row('value', ['cake']),
    row('relation', ['tea'], { fact: { relation: 'dislikes' } }),
    row('negation', ['tea'], { fact: { polarity: 'negative' } }),
    row('modality', ['tea'], { fact: { modality: 'uncertain' } }),
    row('time', ['tea'], { fact: { time: { kind: 'explicit', start: '2026-01-01', end: null, span: [0, 3] } } }),
  ];
  const result = index().upsert({ rows: [base, ...variants], vectors: vectors([base, ...variants]).map(v =>
    ({ ...v, embedding384: basis(v.kind === 'mention' ? 0 : 1) })), asOf: 0 });
  assert.equal(result.status, 'COMPLETE');
  assert.equal(new Set(result.rows.flatMap(r => r.concepts)).size, 6);
  const a = row('n1', ['10']), b = row('n2', ['10']), c = row('n3', ['11']);
  const numbers = [a, b, c].map((r, i): FactExtractionRow => ({ ...r, facts: [{ ...r.facts[0]!, value: {
    ...r.facts[0]!.value, kind: 'number', value: i === 2 ? '11' : '10', unit: i === 1 ? 'cm' : 'm',
  } }] }));
  const numeric = index().upsert({ rows: numbers, vectors: vectors(numbers), asOf: 0 });
  assert.equal(new Set(numeric.rows.flatMap(r => r.concepts)).size, 3);
});

test('missing calibration and unresolved subjects remain local despite perfect vector similarity', () => {
  const rows = [row('a'), row('b', ['tea'], { verb: 'enjoys' }), row('c', ['tea'], { fact: { unresolved: ['subject'] } })];
  const local = index(false).upsert({ rows, vectors: vectors(rows), asOf: 0 });
  assert.equal(local.semanticStatus, 'LOCAL_UNCALIBRATED'); assert.equal(new Set(local.rows.flatMap(r => r.concepts)).size, 3);
  const withoutFactCalibration = createMemoryFactConceptIndex({ namespace: 'uncalibrated', mode: 'SYNTHETIC_TEST_ONLY',
    entityScorer, forgetHalfLifeMs: 10 }).upsert({ rows, vectors: vectors(rows), asOf: 0 });
  assert.equal(withoutFactCalibration.semanticStatus, 'LOCAL_UNCALIBRATED');
  assert.notDeepEqual(withoutFactCalibration.rows.find(r => r.memoryId === 'a')!.concepts,
    withoutFactCalibration.rows.find(r => r.memoryId === 'b')!.concepts);
});

test('source event roots cannot supervise semantic grouping; original core deduplicates root prototype weight', () => {
  const shared = [{ id: 'shared-root-no-label', revision: 1 }];
  const rows = [row('a', ['tea'], { memory: { rootEventRefs: shared } }), row('b', ['tea'], { verb: 'enjoys', memory: { rootEventRefs: shared } }),
    row('c', ['cake'], { memory: { rootEventRefs: shared } })];
  const first = index().upsert({ rows, vectors: vectors(rows), asOf: 0 });
  const changed = rows.map((r, i) => ({ ...r, memory: { ...r.memory, rootEventRefs: [{ id: 'unrelated-' + i, revision: 1 }] } }));
  const second = index().upsert({ rows: changed, vectors: vectors(changed), asOf: 0 });
  assert.deepEqual(first.rows.map(r => r.concepts), second.rows.map(r => r.concepts));
  const tea = first.rows.find(r => r.memoryId === 'a')!.concepts[0]!;
  assert.equal(first.blocks.flatMap(b => b.snapshot.concepts).find(c => c.conceptId === tea)!.rootSupport, 1);
  assert.equal(second.blocks.flatMap(b => b.snapshot.concepts).find(c => c.conceptId === tea)!.rootSupport, 2);
  assert.notDeepEqual(first.rows.find(r => r.memoryId === 'a')!.concepts, first.rows.find(r => r.memoryId === 'c')!.concepts);
});

test('reembedding calls original lifecycle, revision replacement removes stale atoms, and old revisions cannot return', () => {
  const kernel = index(), rows = [row('a'), row('b', ['tea'], { verb: 'enjoys' })];
  const before = kernel.upsert({ rows, vectors: vectors(rows), asOf: 0 }), address = before.rows[0]!.concepts[0]!;
  const replacedVectors = vectors(rows).map(v => ({ ...v, embedding384: v.kind === 'mention' ? v.embedding384 : angle(10) }));
  const after = kernel.replaceEmbeddings({ vectors: replacedVectors, asOf: 1 });
  assert.equal(after.rows[0]!.concepts[0], address);
  assert.notDeepEqual(after.blocks[0]!.snapshot.concepts[0]!.prototype, before.blocks[0]!.snapshot.concepts[0]!.prototype);
  const replacement = row('a', ['cake'], { memory: { revision: 2, observedAt: 2 } });
  const updated = kernel.upsert({ rows: [replacement], vectors: vectors([replacement]), asOf: 2 });
  assert.notDeepEqual(updated.rows.find(r => r.memoryId === 'a')!.concepts, updated.rows.find(r => r.memoryId === 'b')!.concepts);
  assert(updated.blocks.flatMap(b => b.snapshot.concepts.flatMap(c => c.members)).every(m => m.originalText !== rows[0]!.memory.originalText));
  assert.throws(() => kernel.upsert({ rows: [rows[0]!], vectors: vectors([rows[0]!]), asOf: 3 }), /OLD_REVISION/);
  const retracted = kernel.retract({ rootEventRefs: rows[1]!.memory.rootEventRefs, asOf: 3 });
  assert.deepEqual(retracted.rows.map(r => r.memoryId), ['a']);
  assert(retracted.blocks.flatMap(b => b.snapshot.concepts.flatMap(c => c.members)).every(m => !m.originalText.includes('enjoys')));
});

test('malformed or sentence-bank bindings invalidate old support and preserve incomplete denominator rows', () => {
  for (const field of ['hash', 'kind', 'model', 'id', 'dimension', 'extra']) {
    const kernel = index(), rows = [row('a'), row('b')]; kernel.upsert({ rows, vectors: vectors(rows), asOf: 0 });
    const wrong = structuredClone(vectors(rows)) as any[];
    if (field === 'hash') wrong[0].textSha256 = '0'.repeat(64);
    if (field === 'kind') wrong[0].kind = 'sentence';
    if (field === 'model') wrong[0].modelRevision = 'old-bank';
    if (field === 'id') wrong[0].id = 'old-memory-sentence';
    if (field === 'dimension') wrong[0].embedding384 = [1];
    if (field === 'extra') wrong.push({ ...wrong[0], id: 'unknown' });
    const result = kernel.replaceEmbeddings({ vectors: wrong, asOf: 1 });
    assert.equal(result.status, 'INCOMPLETE'); assert.equal(result.rows.length, 2);
    assert(result.rows.every(r => r.concepts.length === 0)); assert.equal(result.blocks.length, 0);
  }
});

test('historical assignments survive current expiry without nulling validity; all 2033 nonrevoked denominator rows remain', () => {
  const kernel = index(false), expired = row('historical', ['tea'], { memory: { validFrom: 0, validTo: 1 } });
  const result = kernel.upsert({ rows: [expired], vectors: vectors([expired]), asOf: 10 });
  assert.equal(result.rows[0]!.concepts.length, 1); assert.equal(result.rows[0]!.activeConcepts.length, 0);
  assert.equal(result.rows[0]!.validFrom, 0); assert.equal(result.rows[0]!.validTo, 1);
  assert.equal(result.blocks[0]!.snapshot.concepts.length, 0);
  const emptyRows = Array.from({ length: 2032 }, (_, i) => noAssertion('empty-' + i, { validTo: 1 }));
  const revoked = noAssertion('revoked', { revoked: true });
  const full = kernel.upsert({ rows: [...emptyRows, revoked], vectors: [], asOf: 11 });
  assert.equal(full.rows.length, 2033); assert.equal(full.rows.filter(r => r.status === 'NO_ASSERTION').length, 2032);
  assert(!full.rows.some(r => r.memoryId === 'revoked')); assert(full.rows.every(r => r.validTo === 1));
});

test('empty-assertion extraction remains complete with an empty concept/entity union', async () => {
  const r = noAssertion('greeting');
  const result = await extract([r]); assert.equal(result.status, 'COMPLETE');
  const view = index().upsert({ rows: result.rows, vectors: [], asOf: 0 });
  assert.equal(view.rows[0]!.status, 'NO_ASSERTION'); assert.deepEqual(view.rows[0]!.concepts, []); assert.deepEqual(view.rows[0]!.entities, []);
  assert.equal(FACT_LIMITS.outputTokens, 4096); assert.equal(FACT_LIMITS.inputTokens, 8192); assert.equal(FACT_LIMITS.blockRecords, 2048);
});
test('explicit model cap error, final-byte overflow, and synchronous transport exceptions never become successful partial batches', async () => {
  const rows = [row('a'), row('b')];
  for (const response of ['{"error":"TOO_MANY_FACTS"}', ' '.repeat(16385)]) {
    let calls = 0;
    const result = await start(rows, { generate: async () => { calls++; return response; } }).result;
    assert.equal(result.status, 'INCOMPLETE'); assert.equal(result.rows.length, 2); assert.equal(calls, 1);
    assert(result.rows.every(r => r.facts.length === 0));
  }
  const thrown = await start(rows, { generate: () => { throw new Error('possibly-dispatched'); } }).result;
  assert.equal(thrown.outcome, 'UNKNOWN'); assert.equal(thrown.status, 'INCOMPLETE');
});

test('invalid replacement extraction removes previously active support instead of keeping a stale successful snapshot', () => {
  const kernel = index(), rows = [row('a'), row('b')];
  kernel.upsert({ rows, vectors: vectors(rows), asOf: 0 });
  const malformed = structuredClone(rows[0]!) as any;
  malformed.facts[0].span = [0, 999];
  const result = kernel.upsert({ rows: [malformed], vectors: [], asOf: 1 });
  assert.equal(result.rows.find(r => r.memoryId === 'a')!.status, 'INCOMPLETE');
  assert.deepEqual(result.rows.find(r => r.memoryId === 'a')!.concepts, []);
  assert.equal(result.blocks.flatMap(b => b.snapshot.concepts.flatMap(c => c.members)).length, 1);
});

test('entity identity feature requires a matching original-context evidence span even for supplied fit inputs', () => {
  assert.throws(() => resolveMemoryEntities({ mentions: [point('ungrounded', basis(0), {
    identity: { namespace: 'badge', value: 'never-present', span: [0, 4] },
  })], mode: 'SYNTHETIC_TEST_ONLY', scorer: entityScorer }), /ENTITY_IDENTITY/);
});
test('review P1: extraction rechecks cancellation after the return gate callback', async () => {
  const controller = new AbortController(), r = row('gate-abort'); let gates = 0;
  const result = await start([r], { generate: async () => JSON.stringify(envelope([r])) }, {
    signal: controller.signal, validateBeforeSend: () => { gates++; controller.abort(); return true; },
  }).result;
  assert.equal(gates, 1); assert.equal(result.status, 'INCOMPLETE'); assert.equal(result.rows[0]!.facts.length, 0);
});

test('review P1: extraction rechecks deadline after a synchronous return gate callback', async () => {
  const r = row('gate-deadline'); let gates = 0;
  const result = await start([r], { generate: async () => JSON.stringify(envelope([r])) }, {
    timeoutMs: 30, validateBeforeSend: () => { gates++; const until = Date.now() + 60; while (Date.now() < until) { /* Synthetic bounded gate delay. */ } return true; },
  }).result;
  assert.equal(gates, 1); assert.equal(result.status, 'INCOMPLETE'); assert.equal(result.rows[0]!.facts.length, 0);
});

test('review P1: encoder rechecks cancellation after its final return gate callback', async () => {
  const controller = new AbortController(); let gates = 0;
  const result = await encodeMemoryFactPassages({ rows: [row('encode-gate-abort')], requestId: 'return-gate',
    signal: controller.signal, validateBeforeSend: () => { gates++; controller.abort(); return true; },
    source: { kind: 'SYNTHETIC_TEST_ONLY', encode: async request => ({
      query: basis(30), candidates: request.candidates.map(c => ({ ref: c.ref, embedding: basis(1) })),
    }) },
  });
  assert.equal(gates, 1); assert.equal(result.status, 'INCOMPLETE'); assert.deepEqual(result.vectors, []);
});

test('review P2: mixed upsert reembeds retained facts before admitting newly extracted facts', () => {
  const first = row('A'), second = row('A', ['tea'], { verb: 'enjoys' }), offset = first.memory.originalText.length + 1;
  const originalText = first.memory.originalText + ' ' + second.memory.originalText;
  const full: FactExtractionRow = { ...first, memory: { ...first.memory, originalText },
    mentions: first.mentions.map(m => ({ ...m, context: [0, originalText.length] as FactSpan })),
    facts: [first.facts[0]!, { ...second.facts[0]!, id: 'f1', span: [offset, originalText.length],
      value: { ...second.facts[0]!.value, span: [offset + second.facts[0]!.value.span![0], offset + second.facts[0]!.value.span![1]] } }],
  };
  const initial: FactExtractionRow = { ...full, facts: [full.facts[0]!] }, other = row('B', ['cake']);
  const kernel = index(), before = kernel.upsert({ rows: [initial, other], vectors: vectors([initial, other]), asOf: 0 });
  assert.equal(before.rows.find(r => r.memoryId === 'A')!.concepts.length, 1);
  const oldAtomId = memoryFactPassages([initial]).find(p => p.kind === 'atom')!.id;
  const updates = vectors([full]).map(v => ({ ...v, embedding384: v.kind === 'mention' ? basis(0) : v.id === oldAtomId ? basis(2) : basis(1) }));
  const after = kernel.upsert({ rows: [full], vectors: updates, asOf: 1 });
  assert.equal(after.status, 'COMPLETE'); assert.equal(after.rows.find(r => r.memoryId === 'A')!.concepts.length, 2);
  assert.equal(after.blocks.flatMap(b => b.snapshot.concepts).length, 3);
});

test('anchored entities keep existing native fact concept addresses through alias growth removal and reembedding', () => {
  const scorer = fitEntityPairScorer({ mode: 'SYNTHETIC_TEST_ONLY', fit: [], calibration: [], algorithm: 'anchored-diagonal-v1' });
  const core = createMemoryFactConceptIndex({ namespace: 'anchored-native-facts', mode: 'SYNTHETIC_TEST_ONLY',
    entityScorer: scorer, factCalibration, forgetHalfLifeMs: 1000 });
  const a = row('anchored-a'), b = row('anchored-b', ['tea'], { name: 'Curator' }), c = row('anchored-c', ['tea'], { name: 'Keeper' });
  const first = core.upsert({ rows: [a, b], vectors: vectors([a, b]), asOf: 0 });
  const added = core.upsert({ rows: [c], vectors: vectors([c]), asOf: 1 });
  for (const old of first.rows) {
    const current = added.rows.find(r => r.memoryId === old.memoryId)!;
    assert.deepEqual(current.entities, old.entities); assert.deepEqual(current.concepts, old.concepts);
  }
  const removed = core.retract({ memoryIds: ['anchored-c'], asOf: 2 });
  const replaced = core.replaceEmbeddings({ vectors: vectors([a, b]).map(v => ({ ...v,
    embedding384: v.kind === 'mention' ? basis(3) : v.embedding384 })), asOf: 3 });
  for (const view of [removed, replaced]) for (const old of first.rows) {
    const current = view.rows.find(r => r.memoryId === old.memoryId)!;
    assert.deepEqual(current.entities, old.entities); assert.deepEqual(current.concepts, old.concepts);
  }
});

test('anchored identity never collapses negative different-value or explicit-time fact blocks', () => {
  const scorer = fitEntityPairScorer({ mode: 'SYNTHETIC_TEST_ONLY', fit: [], calibration: [], algorithm: 'anchored-diagonal-v1' });
  const core = createMemoryFactConceptIndex({ namespace: 'anchored-distinct-facts', mode: 'SYNTHETIC_TEST_ONLY',
    entityScorer: scorer, factCalibration, forgetHalfLifeMs: 1000 });
  const future = row('future', ['tea'], { verb: 'will like after 2028-01-01' });
  const date = future.memory.originalText.indexOf('2028-01-01');
  const futureRow: FactExtractionRow = { ...future, facts: future.facts.map(f => ({ ...f,
    time: { kind: 'explicit', start: '2028-01-01', end: null, span: [date, date + 10] } })) };
  const rows = [row('positive'), row('negative', ['tea'], { verb: 'does not like', fact: { polarity: 'negative' } }),
    row('different', ['cake']), futureRow];
  const result = core.upsert({ rows, vectors: vectors(rows), asOf: 0 });
  assert.equal(result.status, 'COMPLETE'); assert.equal(result.rows.length, 4);
  assert.equal(new Set(result.rows.flatMap(r => r.entities)).size, 1);
  assert.equal(new Set(result.rows.flatMap(r => r.concepts)).size, 4); assert.equal(result.blocks.length, 4);
  assert.ok(result.rows.every(r => r.concepts.length === 1 && r.activeConcepts.length === 1));
});

for (const [label, otherKey] of [['case', 'ab7'], ['compatibility', '\uFF21b7']] as const)
  test('opaque identity ' + label + ' remains distinct through grounded extraction and native fact blocks', async () => {
    const scorer = fitEntityPairScorer({ mode: 'SYNTHETIC_TEST_ONLY', fit: [], calibration: [], algorithm: 'anchored-diagonal-v1' });
    const sourceRows = [row('original', ['tea'], { name: 'Ledger', key: 'Ab7' }),
      row('alias', ['tea'], { name: 'Reserve', key: 'Ab7' }), row('distinct', ['tea'], { name: 'Other', key: otherKey })]
      .map(r => ({ ...r, mentions: r.mentions.map(m => ({ ...m, entityType: 'account', canonical: 'ledger-account',
        identity: { ...m.identity!, namespace: 'case-sensitive-account-id' } })) }));
    const extracted = await extract(sourceRows);
    assert.equal(extracted.status, 'COMPLETE');
    assert.deepEqual(extracted.rows.map(r => r.mentions[0]!.identity!.value), ['Ab7', 'Ab7', otherKey]);
    for (const r of extracted.rows) {
      const identity = r.mentions[0]!.identity!;
      assert.equal(r.memory.originalText.slice(...identity.span), identity.value);
    }
    const core = createMemoryFactConceptIndex({ namespace: 'opaque-identity-' + label, mode: 'SYNTHETIC_TEST_ONLY',
      entityScorer: scorer, factCalibration, forgetHalfLifeMs: 1000 });
    const result = core.upsert({ rows: extracted.rows, vectors: vectors(extracted.rows), asOf: 0 });
    assert.equal(result.status, 'COMPLETE'); assert.equal(result.blocks.length, 2);
    const byId = new Map(result.rows.map(r => [r.memoryId, r]));
    assert.deepEqual(byId.get('original')!.entities, byId.get('alias')!.entities);
    assert.notDeepEqual(byId.get('original')!.entities, byId.get('distinct')!.entities);
    assert.deepEqual(byId.get('original')!.concepts, byId.get('alias')!.concepts);
    assert.notDeepEqual(byId.get('original')!.concepts, byId.get('distinct')!.concepts);
  });
