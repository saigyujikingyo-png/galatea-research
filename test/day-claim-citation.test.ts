import assert from 'node:assert/strict';
import test from 'node:test';
import type { MemoryRecord } from '../src/contracts.ts';
import { dayClaimContext, decideDayClaim, parseDayClaimQuery } from '../src/day-claim-recall.ts';
import type { DayClaimPrediction, DayClaimQuestion } from '../src/day-claim-recall.ts';
import { traceTextDigest } from '../src/memory-trace.ts';
import type { MemoryTraceV1, MemoryTraceV2 } from '../src/memory-trace.ts';

const sentence = '蓝灯🌱亮着。', other = '蓝灯🌱熄了。', day = '2026-03-04', now = Date.parse(day + 'T12:00Z');
const question: DayClaimQuestion = { dayClaim: 1, day, source: 'heard', subject: '蓝灯', relation: '状态' };
function record(content: string, spans: readonly (readonly [number, number])[], statement = sentence, id = 'approved'): MemoryRecord & { trace: MemoryTraceV1 } {
  const source = { kind: 'percept_record_ref' as const, journalId: 'synthetic', bodyId: 'fixture', session: 'fixture',
    sequence: 2, historyIndex: 1, contentSha256: traceTextDigest(content), contentUnits: content.length,
    receivedAtMs: now - 3, observedAtMs: now - 7, percept: 'heard' as const, readAction: null };
  return { id, revision: 1, kind: 'claim', statement, basis: 'observation', validFrom: now - 500, validTo: null,
    scopeId: 'synthetic', generation: 0, consentRevision: 0, recordedAt: now - 1, sourceRefs: [{ id: 'original', revision: 1 }],
    trace: { version: 1, kind: 'memory_trace', qualification: 'MODEL_CLAIMS_NOT_VERIFIED', semanticKind: 'fact',
      statement, language: 'zh', semantics: { subject: { text: '蓝灯', kind: 'description' }, relation: '状态',
        value: { kind: 'text', text: statement === sentence ? '亮着' : '熄了', unit: null }, polarity: 'positive', modality: 'asserted' },
      validFromDay: day, validToDay: day, source, formationSha256: 'a'.repeat(64), extractionRecipeSha256: 'b'.repeat(64),
      contributors: [{ itemId: 0, op: 'assert', targets: [], spans: spans.map(([start, end]) => ({ start, end,
        quoteSha256: traceTextDigest(content.slice(start, end)) })) }] } };
}
test('an approved note can report a negative hypothesis with no resolved value and no original read', () => {
  const words = '蓝灯🌱也许不会亮。';
  const m = record(words, [[0, words.length]], words);
  const labels = { semanticKind: 'inference', polarity: 'negative', modality: 'hypothetical',
    qualification: 'MODEL_CLAIMS_NOT_VERIFIED' } as const;
  const hypothesis = { ...m, trace: { ...m.trace, semanticKind: labels.semanticKind, semantics: {
    ...m.trace.semantics, value: null, polarity: labels.polarity, modality: labels.modality } } };
  const note = decideDayClaim('note', now, { ...question, basis: 'note' }, [hypothesis], [m], {
    budget: 0, original(): string { assert.fail('an approved note needs no original access'); } });
  assert.equal(note.outcome, 'ATTRIBUTED_NOTE');
  assert.equal(note.statement, words);
  assert.deepEqual(note.confidence, { event: 'APPROVED_NOTE_REPORTS_STATEMENT', value: 1 });
  assert.deepEqual(note.lookup, { budget: 0, attempts: 0, completedReads: 0 });
  assert.equal(note.preLookup, null);
  const ctx = JSON.parse(dayClaimContext(note, ref => ref.id).content);
  assert.equal(ctx.citedMemoryId, hypothesis.id);
  assert.deepEqual(ctx.attribution, { basis: 'APPROVED_NOTE', noteSemantics: labels, worldTruth: 'NOT_VERIFIED' });
  assert.deepEqual(note.attribution, ctx.attribution);
  assert.ok(!JSON.stringify(ctx).includes(words));
});

test('original wording can be checked for an inference even when its truth and polarity are unknown', () => {
  const words = '蓝灯🌱也许不会亮。', prefix = '此说未经证实：', tail = '仅供讨论。', content = prefix + words + tail;
  const m = record(content, [[0, content.length]], words);
  const semantics = { ...m.trace.semantics, value: null, polarity: 'unknown', modality: 'uncertain' } as const;
  const hypothesis = { ...m, trace: { ...m.trace, semanticKind: 'inference' as const, semantics } };
  let calls = 0;
  const reader = { budget: 1 as const, original(_origin: unknown, prediction: DayClaimPrediction) {
    calls++;
    assert.equal(prediction.matchingRanges, 0);
    return content;
  } };
  const original = { ...question, basis: 'original' as const };
  const quote = decideDayClaim('quote', now, original, [hypothesis], [m], reader);
  assert.equal(calls, 1);
  assert.equal(quote.outcome, 'ATTRIBUTED_QUOTE');
  assert.equal(quote.statement, words);
  assert.deepEqual(quote.range, { unit: 'UTF8_BYTES', startInclusive: Buffer.byteLength(prefix), endExclusive: Buffer.byteLength(prefix + words) });
  assert.deepEqual(quote.confidence, { event: 'CITED_RANGE_CONTAINS_STATEMENT', value: 1 });
  const ctx = JSON.parse(dayClaimContext(quote, ref => ref.id).content);
  assert.equal(ctx.citedMemoryId, hypothesis.id);
  assert.deepEqual(ctx.attribution, { basis: 'CITED_ORIGINAL_WORDS', noteSemantics: {
    semanticKind: 'inference', polarity: 'unknown', modality: 'uncertain', qualification: 'MODEL_CLAIMS_NOT_VERIFIED' }, worldTruth: 'NOT_VERIFIED' });
  const headOnly = record(content, [[0, prefix.length]], words);
  const uncited = { ...headOnly, trace: { ...headOnly.trace, semanticKind: 'inference' as const, semantics } };
  const miss = decideDayClaim('absent', now, original, [uncited], [m], reader);
  assert.equal(calls, 2);
  assert.equal(miss.reason, 'NO_EXACT_QUOTE');
  const denied = decideDayClaim('denied', now, original, [hypothesis], [m], { budget: 1, original() {
    throw new Error('DAY_MEMORY_ORIGINAL_NOT_AUTHORIZED');
  } });
  assert.equal(denied.reason, 'ORIGINAL_NOT_AUTHORIZED');
  assert.deepEqual(denied.lookup, { budget: 1, attempts: 1, completedReads: 0 });
  for (const unknown of [miss, denied]) {
    assert.equal(unknown.statement, null);
    assert.equal(unknown.confidence, null);
    assert.equal(unknown.range, null);
    const context = JSON.parse(dayClaimContext(unknown, () => assert.fail('an abstention has no citation')).content);
    assert.equal(context.citedMemoryId, null);
    assert.equal(context.attribution, null);
  }
});

test('authenticate each entire original span and return a byte position for its first literal match', () => {
  const content = '未选。' + sentence + '引文：🍵 ' + sentence + sentence + '（结束）';
  const start = content.indexOf('引文'), inSpan = content.indexOf(sentence, start);
  const m = record(content, [[start, content.length]]);
  let before: DayClaimPrediction | null = null;
  const answer = decideDayClaim('query', now, question, [m], [m], { budget: 1, original(_origin, prediction) { before = prediction; return content; } });
  assert.equal(answer.outcome, 'ATTRIBUTED_QUOTE'); assert.equal(before, answer.preLookup);
  assert.equal(answer.preLookup?.matchingRanges, 0); assert.equal(answer.preLookup?.longerRanges, 1);
  assert.deepEqual(answer.range, { unit: 'UTF8_BYTES', startInclusive: Buffer.byteLength(content.slice(0, inSpan)),
    endExclusive: Buffer.byteLength(content.slice(0, inSpan + sentence.length)) });
  const bad = { ...m, trace: { ...m.trace, contributors: [{ ...m.trace.contributors[0]!,
    spans: [{ start, end: content.length, quoteSha256: traceTextDigest('different approved range') }] }] } };
  assert.equal(decideDayClaim('bad', now, question, [bad], [bad], { budget: 1, original: () => content }).reason, 'NO_EXACT_QUOTE');
});
test('uncited text, split spans, a different dialogue turn and an unavailable original cannot support the statement', () => {
  const head = '另一条已批准的完整叙述。', content = head + sentence;
  for (const spans of [[[0, head.length]], [[head.length, head.length + 2], [head.length + 2, content.length]]] as const) {
    const m = record(content, spans);
    const got = decideDayClaim('only-cited', now, question, [m], [m], { budget: 1, original: () => content });
    assert.equal(got.reason, 'NO_EXACT_QUOTE'); assert.equal(got.statement, null); assert.equal(got.range, null);
    if (spans.length > 1) assert.equal(got.preLookup?.probability, null);
    assert.equal(got.lookup.completedReads, 1); assert.equal(got.confidence, null);
  }
  const m = record(content, [[0, head.length]]);
  const { source, ...trace } = m.trace;
  const turn = { kind: 'dialogue_record_ref' as const, journalId: source.journalId, bodyId: source.bodyId, session: source.session,
    contentSha256: source.contentSha256, contentUnits: source.contentUnits, receivedAtMs: source.receivedAtMs, observedAtMs: source.observedAtMs,
    sequence: source.sequence, historyIndex: source.historyIndex, action: null, percept: 'heard' as const };
  const dialogue: MemoryTraceV2 = { ...trace, version: 2, sources: [turn, { ...turn, percept: 'read', action: 'synthetic-read',
    sequence: 3, historyIndex: 2 }], contributors: [{ itemId: 0, op: 'assert', targets: [], spans: [
      { turn: 0, start: 0, end: head.length, quoteSha256: traceTextDigest(head) },
      { turn: 1, start: head.length, end: content.length, quoteSha256: traceTextDigest(sentence) }] }] };
  const multi = { ...m, trace: dialogue };
  assert.equal(decideDayClaim('dialogue', now, question, [multi], [multi], { budget: 1, original: () => content }).reason, 'NO_EXACT_QUOTE');
  const altered = decideDayClaim('moved', now, question, [m], [m], { budget: 1, original: () => sentence });
  assert.equal(altered.reason, 'SOURCE_UNAVAILABLE'); assert.equal(altered.confidence, null);
});
test('several approved ranges may establish a quote with no single-range probability', () => {
  const prefix = 'Synthetic context. ', body = prefix + sentence;
  const m = record(body, [[0, prefix.length], [prefix.length, body.length]]);
  const got = decideDayClaim('multi', now, question, [m], [m], { budget: 1, original() { return body; } });
  assert.equal(got.preLookup?.citedRanges, 2);
  assert.equal(got.preLookup?.probability, null);
  assert.equal(got.reason, 'EXACT_QUOTE');
});

test('a hit without original budget, a future publication and a rank-omitted competitor supply no proof', () => {
  const m = record(sentence, [[0, sentence.length]]), n = record(other, [[0, other.length]], other, 'different');
  const reader = { budget: 0 as const, original(): string { assert.fail('unavailable original must not be read'); } };
  const zero = decideDayClaim('zero', now, question, [m], [m], reader);
  assert.equal(zero.reason, 'NO_LOOKUP_BUDGET'); assert.equal(zero.confidence, null);
  assert.equal(zero.preLookup?.matchingRanges, 1); assert.equal(zero.preLookup?.longerRanges, 0);
  assert.equal(zero.preLookup?.probability, 13 / 14);
  assert.equal(decideDayClaim('miss', now, question, [m], [], reader).reason, 'NOT_RETRIEVED');
  assert.equal(decideDayClaim('future', now, question, [{ ...m, recordedAt: now + 1 }], [m], reader).reason, 'NO_GRANTED_MATCH');
  assert.equal(decideDayClaim('ambiguous', now, question, [m, n], [m], reader).reason, 'AMBIGUOUS');
  assert.equal(decideDayClaim('wrong-source', now, { ...question, source: 'said' }, [m], [m], reader).reason, 'NO_GRANTED_MATCH');
  assert.equal(decideDayClaim('uncertain', now, question, [{ ...m, trace: { ...m.trace, semanticKind: 'inference' } }], [m], reader).reason, 'NO_LOOKUP_BUDGET');
  assert.equal(parseDayClaimQuery('an ordinary question'), null);
  assert.deepEqual(parseDayClaimQuery(JSON.stringify(question)), question);
  assert.equal(parseDayClaimQuery(JSON.stringify({ ...question, day: '2026-02-30' })), 'INVALID');
  assert.equal(parseDayClaimQuery('{"dayClaim":1,"dayClaim":1}'), 'INVALID');
});
