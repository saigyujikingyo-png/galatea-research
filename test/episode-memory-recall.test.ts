import assert from 'node:assert/strict';
import test from 'node:test';
import type { MemoryRecord } from '../src/contracts.ts';
import { dayClaimContext, decideDayClaim, parseDayClaimQuery } from '../src/day-claim-recall.ts';
import type { NativeDayClaimReader } from '../src/day-claim-recall.ts';
import { conflictSourceLabel, episodeEligible, navigateEpisode } from '../src/episode-memory-recall.ts';
import type { EpisodeQuestion } from '../src/episode-memory-recall.ts';
import type { MemoryHybridResult } from '../src/memory-hybrid-retrieval.ts';
import { prepareNativeMemoryConceptQuery } from '../src/native-memory-concept.ts';
import { traceTextDigest } from '../src/memory-trace.ts';
import type { MemoryTraceV1 } from '../src/memory-trace.ts';

const early = '2026-04-01', middle = '2026-04-02', late = '2026-04-03';
const now = Date.parse(late + 'T12:00:00Z'), earlier = Date.parse(middle + 'T12:00:00Z');
const q: EpisodeQuestion = { dayClaim: 2, day: middle, cue: 'workshop enamel' };
type Note = MemoryRecord & { trace: MemoryTraceV1 };
const silent: NativeDayClaimReader = { budget: 1, original() { return assert.fail('unexpected original read'); } };
function note(id: string, sequence: number, value: string, opts: {
  label?: string; from?: string; to?: string | null; received?: number; observed?: number; approved?: number;
  statement?: string; original?: string; span?: string;
} = {}): Note {
  const label = opts.label ?? 'enamel gauge', statement = opts.statement ?? 'The workshop ' + label + ' reads ' + value + '.';
  const original = opts.original ?? statement, span = opts.span ?? original, start = original.indexOf(span);
  assert(start >= 0);
  const source = { kind: 'percept_record_ref' as const, journalId: 'synthetic-lab', bodyId: 'room', session: 'synthetic',
    sequence, historyIndex: sequence, contentSha256: traceTextDigest(original), contentUnits: original.length,
    receivedAtMs: opts.received ?? earlier - 10, observedAtMs: opts.observed ?? earlier - 20,
    percept: 'heard' as const, readAction: null };
  const trace: MemoryTraceV1 = { version: 1, kind: 'memory_trace', qualification: 'MODEL_CLAIMS_NOT_VERIFIED',
    statement, language: 'en', semanticKind: 'fact', semantics: { subject: { kind: 'description', text: label },
      relation: 'reading', value: { kind: 'text', text: value, unit: null }, polarity: 'positive', modality: 'asserted' },
    validFromDay: opts.from ?? early, validToDay: opts.to ?? null, source, formationSha256: traceTextDigest(id),
    extractionRecipeSha256: traceTextDigest('synthetic-recipe'), contributors: [{ itemId: 0, op: 'assert', targets: [],
      spans: [{ start, end: start + span.length, quoteSha256: traceTextDigest(span) }] }] };
  return { id, revision: 1, kind: 'claim', basis: 'observation', statement, validFrom: Date.parse(trace.validFromDay),
    validTo: trace.validToDay === null ? null : Date.parse(trace.validToDay) + 86_400_000, scopeId: 'synthetic',
    generation: 1, consentRevision: 1, sourceRefs: [{ id: 'journal-' + sequence, revision: 1 }], recordedAt: opts.approved ?? earlier - 1, trace };
}
function ranking(rows: Note[], cosines = rows.map(() => .5)): MemoryHybridResult {
  const ranked = rows.map((m, i) => ({ ref: { id: m.id, revision: m.revision }, lexicalScore: 0, denseScore: cosines[i]!, score: .03 }));
  return { status: 'rejected', reason: 'below-threshold', calibrated: true, topScore: .03, scoreGap: 0, hits: [], ranked };
}
function decide(input: EpisodeQuestion, notes: Note[], reader = silent, hits: readonly Note[] = notes) {
  return decideDayClaim('synthetic', now, input, notes, hits, reader);
}
test('partial cues identify one subject among similar situations, preserve unanswerable cues and deduplicate the same turn', () => {
  const a = note('gauge', 1, 'six'), copy = { ...a, id: 'other-publication' };
  const other = note('dial', 2, 'six', { label: 'brass dial' });
  const resolved = decide(q, [other, a, copy]);
  assert.equal(resolved.statement, a.statement); assert.equal(resolved.episode?.distinctRecords, 1);
  assert.equal(resolved.episode!.timeline.length, 1); assert.equal(resolved.lookup.attempts, 0);
  assert.equal(decide({ ...q, cue: 'workshop' }, [a, copy, other]).reason, 'AMBIGUOUS');
  assert.equal(decide({ ...q, cue: 'six' }, [a]).statement, null);
  assert.equal(decide({ ...q, cue: 'comet telescope' }, [a, other]).reason, 'NO_GRANTED_MATCH');
  // A shared location or one shared descriptive word cannot establish a different object's identity.
  for (const cue of ['workshop telescope', 'enamel telescope', 'enamel gauge under a waterfall']) {
    const stray = decide({ ...q, cue, basis: 'original' }, [a], silent);
    assert.equal(stray.statement, null); assert.equal(stray.lookup.attempts, 0);
  }
  assert.equal(decide({ ...q, source: 'wrote' }, [a]).statement, null);
  assert.equal(decide({ ...q, cue: '  ' }, [a]).statement, null);
  const location = note('location', 7, 'six', { statement: 'The enamel gauge under the arch reads six.' });
  assert.equal(decide({ ...q, cue: 'gauge under arch' }, [location]).statement, location.statement);
  assert.equal(decide({ ...q, cue: 'arch under gauge' }, [location], silent).statement, null);
  const zh = note('zh', 3, '常亮', { label: '楼梯蓝灯', statement: '维修间楼梯蓝灯常亮。' });
  assert.equal(decide({ ...q, cue: '楼梯边的灯' }, [zh, a]).statement, zh.statement);
});
test('the nearest approved neighbours straddle a gap; missing states and future knowledge stay missing', () => {
  const old = note('old', 1, 'four', { to: early });
  const recent = note('later', 2, 'eight', { from: late, received: now - 200, approved: now - 8 });
  const unknown = decide(q, [old, recent]);
  assert.equal(unknown.statement, null); assert.equal(unknown.lookup.attempts, 0);
  assert.deepEqual(unknown.episode!.timeline.map(e => [e.ref.id, e.position]), [['old','BEFORE'], ['later','AFTER']]);
  assert.deepEqual(unknown.episode!.links, []);
  const backdated = note('backdated', 3, 'nine', { from: early, received: now - 200, approved: now - 8 });
  assert.equal(decide({ ...q, knownByMs: earlier }, [backdated, old]).statement, null);
  assert.equal(decide(q, [old, backdated]).statement, backdated.statement);
  assert.equal(decide({ ...q, knownByMs: now + 1 }, [old]).reason, 'INVALID_QUESTION');
  for (const opts of [{ approved: earlier + 1 }, { received: earlier + 1 }, { observed: earlier + 1 }])
    assert.equal(episodeEligible(note('future', 4, 'three', opts), now, { ...q, knownByMs: earlier }), false);
  const at = note('inclusive', 4, 'two', { received: earlier, observed: earlier, approved: earlier, from: middle, to: middle });
  assert.equal(decide({ ...q, knownByMs: earlier }, [at]).statement, at.statement);
  const context = JSON.parse(dayClaimContext(unknown, m => m.id).content);
  assert.deepEqual(context.timeline.map((e: { memoryId: string }) => e.memoryId), ['old','later']);
  assert(!JSON.stringify(context).includes(old.statement));
});
test('one read goes to the source that can establish exact wording; no second attempt on denial or failed verification', () => {
  const weak = note('earlier', 1, 'six', { original: 'Synthetic loose paraphrase for this instrument. No other content.' });
  const best = note('exact', 2, 'six');
  const notes = [weak, best], used: number[] = [];
  const verified = decide({ ...q, basis: 'original' }, notes, { budget: 1, original(origin) {
    used.push(origin.sequence); return best.statement;
  } });
  assert.deepEqual(used, [2]); assert.equal(verified.outcome, 'ATTRIBUTED_QUOTE');
  assert.equal(verified.attribution?.worldTruth, 'NOT_VERIFIED'); assert.equal(verified.range?.endExclusive, Buffer.byteLength(best.statement));
  assert.equal(decide(q, notes).action, 'ANSWER');
  const inference: Note = { ...best, trace: { ...best.trace, semanticKind: 'inference',
    semantics: { ...best.trace.semantics, modality: 'hypothetical' } } };
  const denied = decide(q, [inference], { budget: 1, original() { throw Error('DAY_MEMORY_ORIGINAL_NOT_AUTHORIZED'); } });
  assert.equal(denied.reason, 'ORIGINAL_NOT_AUTHORIZED'); assert.deepEqual(denied.lookup, { budget: 1, attempts: 1, completedReads: 0 });
  const altered = decide({ ...q, basis: 'original' }, notes, { budget: 1, original() { return 'different original'; } });
  assert.equal(altered.reason, 'SOURCE_UNAVAILABLE'); assert.equal(altered.lookup.attempts, 1);
  const conflict = note('rival', 3, 'seven');
  assert.equal(decide({ ...q, basis: 'original' }, [best, conflict], silent, [best]).reason, 'AMBIGUOUS');
});
test('an approved relation explains an inflected verb in context without identifying the object on its own', () => {
  const phrase = 'At the quay the glass counter notified the steward.';
  const original = note('glass', 4, 'the steward', { label: 'glass counter', statement: phrase });
  const m: Note = { ...original, trace: { ...original.trace, semantics: { ...original.trace.semantics, relation: 'notify' } } };
  const query: EpisodeQuestion = { ...q, basis: 'original', cue: 'quay glass counter notify' };
  let attempts = 0;
  const reader: NativeDayClaimReader = { budget: 1, original() { attempts++; return phrase; } };
  assert.equal(decide(query, [m], reader).statement, phrase);
  assert.equal(decide({ ...query, cue: 'notify quay glass counter' }, [m], reader).statement, phrase);
  assert.equal(attempts, 2);
  const denied = decide(query, [m], { budget: 1, original() { throw Error('DAY_MEMORY_ORIGINAL_NOT_AUTHORIZED'); } });
  assert.equal(denied.reason, 'ORIGINAL_NOT_AUTHORIZED'); assert.equal(denied.lookup.attempts, 1);
  for (const cue of ['notify', 'quay wooden counter notify'])
    assert.equal(decide({ ...query, cue }, [m], silent).lookup.attempts, 0);
});

test('a reference and an evidence request keep separate roles in confirmations, date restatements and changes of mind', () => {
  const subject = 'glass counter', phrase = 'The glass counter under the arch has dispatch marker amber.';
  const make = (id: string, sequence: number, label: string, relation: string, value: string, statement: string) => {
    const m = note(id, sequence, value, { label, statement });
    return { ...m, trace: { ...m.trace, semantics: { ...m.trace.semantics, relation } } };
  };
  const marker = make('marker', 2, subject, 'dispatch marker', 'amber', phrase);
  const temperature = make('temperature', 3, subject, 'temperature', 'ten', 'The glass counter under the arch has temperature ten.');
  const spare = make('spare', 4, 'slate tablet', 'dispatch marker', 'mint', 'The slate tablet by the door has dispatch marker mint.');
  const pool = [temperature, spare, marker];
  for (const cue of ['Yes, I mean the glass counter under the arch. What dispatch marker did its note give?',
    'What dispatch marker did its note give? I meant the glass counter under the arch.',
    'I meant the glass counter under the arch. What dispatch marker did its note give for collection?',
    'What dispatch marker was recorded for the glass counter under the arch?',
    'I mean the glass counter under the arch on April 2, 2026 — what dispatch marker did its note give?',
    'I referred to something else earlier. No, I mean the glass counter under the arch. What dispatch marker did its note give?']) {
    const receipt = decide({ ...q, cue }, pool);
    assert.equal(receipt.statement, phrase, cue); assert.equal(receipt.lookup.attempts, 0);
  }
  const explicit: EpisodeQuestion = { ...q, cue: 'glass counter under arch', askedFor: 'dispatch marker' };
  assert.deepEqual(parseDayClaimQuery(JSON.stringify(explicit)), explicit);
  assert.equal(decide(explicit, pool).statement, phrase);
  assert.equal(decide({ ...explicit, askedFor: 'temperature' }, pool).statement, temperature.statement);
  const plain = { ...q, cue: 'I mean the glass counter. What did its note say?' };
  assert.equal(decide(plain, [marker]).statement, phrase);
  for (const query of [{ ...explicit, askedFor: 'price' },
    { ...q, cue: 'I mean the glass counter. What price did its note give?' },
    { ...q, cue: 'I mean the glass counter. What was its price?' }]) {
    const nav = navigateEpisode(query, now, [marker, spare], ranking([marker, spare], [.92,.08]), 1).episodeNavigation!;
    assert.deepEqual(nav.hits, []); assert.equal(nav.route, 'NO_LEAD');
    const receipt = decideDayClaim('missing-property', now, query, [marker, spare], [], silent, nav);
    assert.equal(receipt.reason, 'UNRECORDED_ATTRIBUTE');
    assert.equal(receipt.statement, null); assert.equal(receipt.lookup.attempts, 0);
    assert(JSON.parse(dayClaimContext(receipt, m => m.id).content).attribute);
  }
  for (const cue of ['the arch under the glass counter. What dispatch marker did its note give?',
    'I mean the wooden counter under the arch. What dispatch marker did its note give?',
    'glass counter under arch on April 2, 2025. What dispatch marker did its note give?']) {
    const unknown = decide({ ...q, cue, basis: 'original' }, pool);
    assert.equal(unknown.statement, null, cue); assert.equal(unknown.lookup.attempts, 0);
  }
  const alternate = decide({ ...q, cue: 'Not the glass counter. I mean the slate tablet. What dispatch marker did it show?' }, pool);
  assert.equal(alternate.statement, spare.statement);
  const corrected = 'I confused the two. Which dispatch marker belongs to the slate tablet by the door?';
  assert.equal(decide({ ...q, cue: corrected }, pool).statement, spare.statement);
  const otherNamed = 'I mixed them up. It was the slate tablet. Which dispatch marker belongs to it?';
  assert.equal(decide({ ...q, cue: otherNamed }, pool).statement, spare.statement);
  for (const cue of [corrected.replace('slate', 'wooden'), corrected.replace('by the door', 'behind the furnace')])
    assert.equal(decide({ ...q, cue, basis: 'original' }, pool, silent).statement, null);
  for (const cue of ['No, not the glass counter.', '我弄混了，是另一个。',
    'Not the glass counter. I mean the glass plate. What was recorded?', 'What was in its note?']) {
    const n = navigateEpisode({ ...q, cue }, now, pool, ranking(pool, [.1,.2,.8]), 2).episodeNavigation!;
    assert.equal(n.route, 'NO_LEAD', cue); assert.deepEqual(n.hits, []);
  }
});
test('an opening location or manner question may find a topic; a pure evidence operation or denial offers none', () => {
  const item = note('flute', 1, 'silver', { label: 'tuning fork', statement: 'A tuning fork on the bench sounded.' });
  const second = note('box', 2, 'gray', { label: 'packing case' }), pool = [item, second];
  for (const cue of ['Where did we hear the tuning fork vibrate?', 'How did the tuning fork respond?']) {
    const question = { ...q, cue, basis: 'original' as const };
    const result = navigateEpisode(question, now, pool, ranking(pool, [.78,.16]), 1).episodeNavigation!;
    assert.equal(result.route, 'CUE_LEAD_ONLY'); assert.deepEqual(result.hits.map(hit => hit.ref.id), [item.id]);
    const receipt = decideDayClaim('first', now, question, pool, result.hits.map(hit => hit.ref), silent, result);
    assert.equal(receipt.statement, null); assert.equal(receipt.lookup.attempts, 0);
    assert.equal(receipt.episode?.leads?.[0]?.ref.id, item.id);
  }
  for (const cue of ['What did it say?', 'Where did I hear it?', 'Which original note was it?', 'No, not the tuning fork. Where did I hear it?']) {
    const result = navigateEpisode({ ...q, cue }, now, pool, ranking(pool, [.95,.1]), 1).episodeNavigation!;
    assert.equal(result.route, 'NO_LEAD', cue); assert.deepEqual(result.hits, []);
  }
});

test('a Chinese confirmed object can request an original without turning the evidence operation into a scene qualifier', () => {
  const phrase = '木牌在石梁下方，复位时发出短音。';
  const one = note('wood', 6, '短音', { label: '木牌', statement: phrase });
  const other = note('steel', 7, '长音', { label: '铁片', statement: '铁片在石梁上方，复位时发出长音。' });
  const pool = [one, other];
  let reads = 0;
  const reader: NativeDayClaimReader = { budget: 1, original(origin) { reads++; assert.equal(origin.sequence, 6); return phrase; } };
  for (const cue of ['我指的是木牌在石梁下方，请核对关于该物品复位的原始记录，告诉我原句。',
    '我弄混了，是另一个木牌。请核对其原始记录。',
    '我指的是4月2日木牌在石梁下方。请核对原句。']) {
    const receipt = decide({ ...q, cue, basis: 'original' }, pool, reader);
    assert.equal(receipt.outcome, 'ATTRIBUTED_QUOTE', cue); assert.equal(receipt.statement, phrase);
  }
  assert.equal(reads, 3);
  assert.equal(decide({ ...q, cue: '我指的是木牌，它的价格是多少？' }, pool).reason, 'UNRECORDED_ATTRIBUTE');
  for (const cue of ['我指的是石梁在木牌下方，请核对原句。','不是木牌。请核对原句。',
    '我指的是4月3日木牌在石梁下方。请核对原句。']) {
    const receipt = decide({ ...q, cue, basis: 'original' }, pool);
    assert.equal(receipt.statement, null, cue); assert.equal(receipt.lookup.attempts, 0);
  }
});

test('concrete questions require the requested property or event role in the same statement clause', () => {
  const object = 'sample prism';
  const simple = (id: string, statement: string) => note(id, 8, 'violet', { label: object, statement });
  const color = simple('color', 'The sample prism had a violet coating.');
  const ask = (tail: string, m: Note) => decide({ ...q, cue: 'I mean the sample prism. ' + tail }, [m]);
  for (const tail of ['How warm was it?', 'Where did they pack it?', 'When did it flicker?', 'How did they adjust it?']) {
    const no = ask(tail, color); assert.equal(no.reason, 'UNRECORDED_ATTRIBUTE', tail);
    assert.equal(no.statement, null); assert.equal(no.lookup.attempts, 0);
  }
  for (const [tail, sentence] of [
    ['Where did they pack it?', 'They packed the sample prism inside the cabinet.'],
    ['When did it flicker?', 'The sample prism flickered at noon.'],
    ['How did they adjust it?', 'They adjusted the sample prism using a spacer.']
  ] as const) {
    assert.equal(ask(tail, simple('supported', sentence)).statement, sentence, tail);
  }
  const unrelated = simple('other-event', 'The sample prism flickered inside the cabinet; it warmed at noon.');
  assert.equal(ask('When did it flicker?', unrelated).reason, 'UNRECORDED_ATTRIBUTE');
  assert.equal(ask('What did its note say?', color).statement, color.statement);
  const words = decide({ ...q, cue: 'I mean the sample prism. Please quote its exact words.' }, [color],
    { budget: 1, original() { return color.statement; } });
  assert.equal(words.outcome, 'ATTRIBUTED_QUOTE'); assert.equal(words.lookup.completedReads, 1);
});

test('wording belongs to the original record; the requested event, attribute and method still need their own evidence', () => {
  const zh = note('spool', 1, '两声', { label: '彩绸线轴', statement: '彩绸线轴发出两声轻响。' });
  const en = note('chime', 2, 'twice', { label: 'slate chime', statement: 'The slate chime rang twice.' });
  for (const [object, cue] of [
    [zh, '我指的是彩绸线轴，请核对原文是怎么写的。'],
    [zh, '我指的是彩绸线轴。记录里写的是怎样的原话？'],
    [zh, '我指的是彩绸线轴。怎么写的？'],
    [en, 'I mean the slate chime. How exactly was the original note phrased?'],
    [en, 'I mean the slate chime. How did the log word it?'],
    [en, 'I mean the slate chime. What exact words did the entry use?']
  ] as const) {
    let reads = 0;
    const query: EpisodeQuestion = { ...q, cue, basis: 'original' };
    const answer = decide(query, [object], { budget: 1, original(origin) { reads++; assert.equal(origin.sequence, object.trace.source.sequence); return object.statement; } });
    assert.equal(answer.outcome, 'ATTRIBUTED_QUOTE', cue); assert.equal(answer.statement, object.statement);
    assert.deepEqual(answer.lookup, { budget: 1, attempts: 1, completedReads: 1 }); assert.equal(reads, 1);
    const denied = decide(query, [object], { budget: 1, original() { throw Error('DAY_MEMORY_ORIGINAL_NOT_AUTHORIZED'); } });
    assert.equal(denied.reason, 'ORIGINAL_NOT_AUTHORIZED', cue); assert.equal(denied.statement, null);
    assert.deepEqual(denied.lookup, { budget: 1, attempts: 1, completedReads: 0 });
  }
  for (const [object, cue, askedFor] of [
    [zh, '彩绸线轴', '原句怎么写'], [en, 'slate chime', 'how was it worded?']
  ] as const) {
    let reads = 0;
    const verified = decide({ ...q, cue, askedFor }, [object], { budget: 1, original() { reads++; return object.statement; } });
    assert.equal(verified.outcome, 'ATTRIBUTED_QUOTE', askedFor);
    assert.equal(verified.statement, object.statement); assert.equal(reads, 1);
    const denied = decide({ ...q, cue, askedFor }, [object], { budget: 1, original() { throw Error('DAY_MEMORY_ORIGINAL_NOT_AUTHORIZED'); } });
    assert.equal(denied.reason, 'ORIGINAL_NOT_AUTHORIZED'); assert.equal(denied.lookup.completedReads, 0);
    const missing = decide({ ...q, cue, askedFor: object === zh ? '价格是多少？请核对原话。' : 'How did it ring? Quote the exact words.', basis: 'original' }, [object]);
    assert.equal(missing.reason, 'UNRECORDED_ATTRIBUTE'); assert.equal(missing.lookup.attempts, 0);
  }
  const priced = note('priced', 7, '九元', { label: '彩绸线轴', statement: '彩绸线轴的价格为九元。' });
  const price = decide({ ...q, cue: '彩绸线轴', askedFor: '价格是多少？请核对原话。' }, [priced],
    { budget: 1, original() { return priced.statement; } });
  assert.equal(price.outcome, 'ATTRIBUTED_QUOTE'); assert.equal(price.statement, priced.statement);
  for (const [object, cue] of [
    [zh, '我指的是彩绸线轴。关于它的价格，原文是怎么写的？'],
    [zh, '我指的是彩绸线轴。请核对怎么复位的原话。'],
    [zh, '我指的是彩绸线轴。它是怎样发出轻响的？请核对原句。'],
    [en, 'I mean the slate chime. How did it ring? Please quote the exact words.'],
    [en, 'I mean the slate chime. Where did they repair it? How was that phrased?'],
    [en, 'I mean the slate chime. What price did it have? Please quote the original words.'],
    [en, 'I mean the slate chime. What exact words did the entry use about its price?'],
    [note('placed', 5, 'rack', { label: 'slate chime', statement: 'The slate chime was put on the rack.' }),
      'I mean the slate chime. How did they put it on the rack? Quote its exact words.'],
    [note('inscribed', 6, '蓝卡', { label: '刻字板', statement: '刻字板的记录写入蓝卡。' }),
      '我指的是刻字板。原文是怎么写入蓝卡的？请核对原句。']
  ] as const) {
    const absent = decide({ ...q, cue, basis: 'original' }, [object]);
    assert.equal(absent.statement, null, cue); assert.equal(absent.lookup.attempts, 0, cue);
    const verbatim = decide({ ...q, cue, askedFor: 'original wording', basis: 'original' }, [object]);
    assert.equal(verbatim.statement, null, cue); assert.equal(verbatim.lookup.attempts, 0, cue);
  }
  for (const [object, cue] of [
    [note('reset', 3, '拉带', { label: '彩绸线轴', statement: '彩绸线轴通过拉带复位。' }), '我指的是彩绸线轴。请核对怎么复位的原话。'],
    [note('pulse', 4, 'reed', { label: 'slate chime', statement: 'The slate chime pulsed using a reed.' }),
      'I mean the slate chime. How did it pulse? Please quote the exact words.']
  ] as const) {
    let reads = 0;
    const answer = decide({ ...q, cue }, [object], { budget: 1, original() { reads++; return object.statement; } });
    assert.equal(answer.outcome, 'ATTRIBUTED_QUOTE', cue); assert.equal(reads, 1);
  }
});

test('a same-name Chinese conflict survives an epistemic question; one hit can identify only the note actually delivered', () => {
  const blue = note('blue', 1, '开', { label: '银扣', statement: '蓝册：银扣的锁定状态为开。' });
  const red = note('red', 2, '关', { label: '银扣', statement: '据红簿中记载，银扣的锁定状态为关。' });
  for (const cue of ['银扣当时能确认什么？', '当时可以核实银扣吗？', '我指的是银扣，当时能确认的是哪一种说法？', '银扣当时的锁定状态能确认吗？']) {
    const got = decide({ ...q, cue, basis: 'original' }, [blue, red], silent, [red]);
    assert.equal(got.episode?.conflict, true, cue); assert.equal(got.statement, null); assert.equal(got.lookup.attempts, 0);
    assert.deepEqual(got.episode.timeline.map(x => x.ref.id), ['red']);
    const field = JSON.parse(dayClaimContext(got, m => m.id).content);
    assert.deepEqual(field.timeline.map((x: { memoryId: string }) => x.memoryId), ['red']); assert(field.conflict);
    assert(!JSON.stringify(field).includes('蓝册')); assert(!JSON.stringify(field).includes('红簿'));
  }
  const absent = decide({ ...q, cue: '银扣当时的镀层能确认吗？' }, [blue, red], silent, [red]);
  assert.equal(absent.reason, 'UNRECORDED_ATTRIBUTE'); assert.equal(absent.episode?.conflict, undefined);
  assert.equal(conflictSourceLabel(red), '红簿'); assert.equal(conflictSourceLabel(blue), '蓝册');
  assert.equal(conflictSourceLabel(note('plain', 7, '开', { label: '银扣', statement: '银扣为开。' })), null);
  for (const cue of ['镀铂银扣当时能核实吗？', '银扣当时能确定是蚀刻工艺的吗？']) {
    const got = decide({ ...q, cue }, [blue, red]);
    assert.equal(got.statement, null); assert.equal(got.episode?.conflict, undefined); assert.equal(got.lookup.attempts, 0);
  }
});

test('only local targets in the same formation establish a correction; matching item IDs across records do not', () => {
  const first = 'The workshop enamel gauge reads four.', second = 'The workshop enamel gauge reads eight.';
  const original = first + ' A correction followed. ' + second;
  const old = note('old', 1, 'four', { original, span: first });
  const next = note('next', 2, 'eight', { original, span: second });
  const correction = (m: Note, shared: boolean): Note => ({ ...m, trace: { ...m.trace,
    source: shared ? old.trace.source : m.trace.source, formationSha256: old.trace.formationSha256,
    contributors: [{ ...m.trace.contributors[0]!, itemId: 1, op: 'correct', targets: [0] }] } });
  const explicit = decide({ ...q, basis: 'note' }, [old, correction(next, true)]);
  assert.equal(explicit.statement, next.statement); assert.deepEqual(explicit.episode!.links.map(l => [l.from.id, l.to.id]), [['old','next']]);
  const unrelated = decide(q, [old, correction(next, false)]);
  assert.deepEqual(unrelated.episode!.links, []); assert.equal(unrelated.reason, 'AMBIGUOUS');
});
test('ordinary hybrid rejection is preserved while a one-item episodic navigation prioritizes the target over neighbours', () => {
  const neighbour = note('before', 1, 'four', { to: early }), target = note('target', 2, 'six', { from: middle });
  const other = note('other', 3, 'eight', { label: 'trailing cable' }), rows = [neighbour, other, target];
  const result = navigateEpisode(q, now, rows, ranking(rows), 1);
  assert.deepEqual(result.hits, []); assert.equal(result.reason, 'below-threshold');
  assert.equal(result.episodeNavigation?.route, 'SITUATION_CUE');
  assert.deepEqual(result.episodeNavigation?.hits.map(h => h.ref.id), ['target']);
  const lead = navigateEpisode({ ...q, cue: 'foreign phrase' }, now, rows, ranking(rows, [.51,.19,.55]), 1);
  assert.equal(lead.episodeNavigation?.route, 'SEMANTIC_LEAD_ONLY');
  assert.deepEqual(lead.episodeNavigation?.hits.map(h => h.ref.id), ['target']);
  const disagree = navigateEpisode(q, now, rows, ranking(rows, [.1,.91,.24]), 1);
  assert.equal(disagree.episodeNavigation?.route, 'CUE_LEAD_ONLY');
  const routed = decideDayClaim('disagree', now, { ...q, basis: 'original' }, rows,
    disagree.episodeNavigation!.hits.map(h => h.ref), silent, disagree.episodeNavigation);
  assert.equal(routed.statement, null); assert.equal(routed.lookup.attempts, 0);
  const guidance = JSON.parse(dayClaimContext(routed, m => m.id).content);
  assert.deepEqual(guidance.clarificationCandidates.map((l: { memoryId: string; source: string }) => [l.memoryId, l.source]), [['other','heard']]);
  assert.equal(guidance.citedMemoryId, null);
  const noComparator = navigateEpisode({ ...q, cue: 'foreign phrase' }, now, [target], ranking([target], [.98]), 1);
  assert.equal(noComparator.episodeNavigation?.route, 'NO_LEAD'); assert.deepEqual(noComparator.episodeNavigation.hits, []);
  const tied = navigateEpisode({ ...q, cue: 'foreign phrase' }, now, rows, ranking(rows, [.55,.54,.55]), 1);
  assert.equal(tied.episodeNavigation?.route, 'NO_LEAD');
  assert.equal(decide({ ...q, cue: 'foreign phrase', basis: 'original' }, rows, silent, [target]).statement, null);
});
test('concept projection and embeddings share the historically visible subset even when a wrong future item is first', () => {
  const visible = note('known', 1, 'four'), future = note('unknown-then', 2, 'six', { received: earlier + 1 });
  const vector = Array.from({ length: 384 }, (_, i) => Number(i === 0));
  const input = { modelId: 'synthetic', config: { namespace: 'synthetic', calibration: null, steps: 0,
    damping: .5, associationWeight: 0, forgetHalfLifeMs: 86_400_000 }, episode: { ...q, knownByMs: earlier },
    snapshot: { version: 1 as const, authority: { id: 'synthetic', generation: 1, consentRevision: 1, runtimeEpoch: 1 },
      asOf: now, selected: [future, visible].map(memory => ({ memory, rootEventRefs: memory.sourceRefs })),
      counts: { selected: 2, nodes: 4, edges: 2, bytes: 0 } },
    query: { text: q.cue, asOfMs: earlier, embedding: vector, limit: 1 },
    embeddings: [{ ref: { id: visible.id, revision: 1 }, embedding: vector }] };
  const result = prepareNativeMemoryConceptQuery(input);
  assert.equal(result.index.size, 1); assert.equal(result.snapshot.asOf, earlier);
  assert.deepEqual(result.concept.candidates.map(c => c.ref.id), ['known']);
  assert.throws(() => prepareNativeMemoryConceptQuery({ ...input, embeddings: [{ ref: future, embedding: vector }] }),
    /NATIVE_MEMORY_CONCEPT_BINDING/);
});

test('wire parsing distinguishes ordinary text, an exact V1 question and a dated V2 cue', () => {
  assert.deepEqual(parseDayClaimQuery(JSON.stringify(q)), q);
  assert.equal(parseDayClaimQuery(JSON.stringify({ ...q, knownByMs: -1 })), 'INVALID');
  assert.equal(parseDayClaimQuery(JSON.stringify({ ...q, day: '2026-02-30' })), 'INVALID');
  assert.equal(parseDayClaimQuery(JSON.stringify({ ...q, cue: ' ' })), 'INVALID');
  assert.equal(parseDayClaimQuery('workshop gauge'), null);
});
