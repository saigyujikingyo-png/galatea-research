import assert from 'node:assert/strict';
import test from 'node:test';
import { buildCueRecallPool, keepImpressions, recallByCue, renderImpressions,
  CUE_RECALL_HEADING, CUE_RECALL_VERSION } from '../src/cue-recall.ts';
import type { CueRecallInput, CueRecallThresholds } from '../src/cue-recall.ts';
import { buildMemoryHybridIndex, rankMemoryHybrid, MEMORY_EMBEDDING_SIZE } from '../src/memory-hybrid-retrieval.ts';
import type { MemoryHybridCandidate } from '../src/memory-hybrid-retrieval.ts';

// Synthetic unit vectors test the arithmetic and the wording, not the quality of any embedding model.
const NOW = 1_800_000_000_000, HOUR = 3_600_000, DAY = 24 * HOUR;
function basis(dimension: number): number[] {
  const vector = new Array<number>(MEMORY_EMBEDDING_SIZE).fill(0); vector[dimension] = 1; return vector;
}
/** A unit vector whose cosine with the cue is `cosine`; `axis` (1 or more) keeps traces apart from each other. */
function related(cosine: number, axis: number): number[] {
  const vector = basis(axis); vector[axis] = Math.sqrt(1 - cosine * cosine); vector[0] = cosine; return vector;
}
function trace(id: string, statement: string, embedding: number[], agoMs: number | null = 3 * DAY,
  language: MemoryHybridCandidate['language'] = 'en'): MemoryHybridCandidate {
  return { ref: { id, revision: 1 }, text: statement, language, embedding,
    metadata: { recordedAtMs: agoMs === null ? null : NOW - agoMs, importance: null, sourceReliability: null } };
}
const CUE = basis(0);
const thresholds: CueRecallThresholds = { minimum: 0.5, close: 0.8 };
function recall(traces: readonly MemoryHybridCandidate[], overrides: Readonly<{ limit?: number; thresholds?: CueRecallThresholds }> = {}) {
  return recallByCue({ memory: buildCueRecallPool(traces), cue: CUE, asOfMs: NOW, limit: 4, thresholds, ...overrides });
}
const near = (actual: number | null, expected: number) => assert.ok(actual !== null && Math.abs(actual - expected) < 1e-6, `${actual} is not ${expected}`);
const SEA = '她说周末想去看海。', CAT = '猫の名前はミケだと聞いた。', MUG = 'He said the blue mug is his favourite.';

test('what is most closely related to the cue comes to mind first, in the words of the trace', () => {
  const result = recall([trace('sea', SEA, related(0.9, 1), 3 * DAY, 'zh'), trace('cat', CAT, related(0.7, 2), 3 * DAY, 'ja'),
    trace('mug', MUG, related(0.95, 3)), trace('far', 'The bus was late on Monday.', related(0.1, 4))]);
  assert.equal(result.version, CUE_RECALL_VERSION);
  assert.equal(result.state, 'provided');
  assert.deepEqual(result.impressions.map(item => [item.ref.id, item.statement, item.relation]),
    [['mug', MUG, 'close'], ['sea', SEA, 'close'], ['cat', CAT, 'loose']]);
  near(result.impressions[0]!.score, 0.95); near(result.impressions[1]!.score, 0.9); near(result.impressions[2]!.score, 0.7);
  assert.equal(result.considered, 4);
  near(result.topScore, 0.95);
});

test('when nothing is related enough, nothing comes to mind and the best score is still reported', () => {
  const result = recall([trace('a', MUG, related(0.3, 1)), trace('b', SEA, related(0.49, 2), DAY, 'zh')]);
  assert.equal(result.state, 'none_found');
  assert.deepEqual(result.impressions, []);
  assert.equal(result.considered, 2);
  near(result.topScore, 0.49);
  assert.equal(renderImpressions(result), '');
});

test('a memory that holds no traces yet is one in which nothing was found', () => {
  assert.deepEqual(recall([]), { version: CUE_RECALL_VERSION, state: 'none_found', impressions: [], considered: 0, topScore: null, dropped: 0 });
});

test('the five states are told apart', () => {
  const pool = buildCueRecallPool([trace('mug', MUG, related(0.9, 1))]);
  const withPool = { memory: pool, asOfMs: NOW, limit: 4, thresholds };
  const nothing = (state: string) => ({ version: CUE_RECALL_VERSION, state, impressions: [], considered: 0, topScore: null, dropped: 0 });
  assert.deepEqual(recallByCue({ memory: 'not_connected' }), nothing('not_connected'));
  assert.deepEqual(recallByCue({ memory: 'unavailable' }), nothing('unavailable'));
  assert.deepEqual(recallByCue({ ...withPool, cue: null }), nothing('not_queried'));
  assert.equal(recallByCue({ ...withPool, cue: basis(5) }).state, 'none_found');
  assert.equal(recallByCue({ ...withPool, cue: CUE }).state, 'provided');
});

test('at most `limit` impressions come to mind, the most closely related ones', () => {
  const traces = [0.6, 0.95, 0.7, 0.85, 0.65, 0.9].map((cosine, i) => trace('t' + i, MUG, related(cosine, i + 1)));
  assert.deepEqual(recall(traces, { limit: 2 }).impressions.map(item => item.ref.id), ['t1', 't5']);
  assert.deepEqual(recall(traces).impressions.map(item => item.ref.id), ['t1', 't5', 't3', 't2']);
  near(recall(traces, { limit: 1 }).topScore, 0.95);
});

test('both thresholds are inclusive, and equal thresholds leave a single cut', () => {
  // Basis vectors give scores of exactly 0 and 1.
  const edges = recall([trace('same', MUG, basis(0)), trace('unrelated', SEA, basis(1))], { thresholds: { minimum: 0, close: 1 } });
  assert.deepEqual(edges.impressions.map(item => [item.ref.id, item.score, item.relation]), [['same', 1, 'close'], ['unrelated', 0, 'loose']]);
  const single = recall([trace('in', MUG, related(0.9, 1)), trace('out', SEA, related(0.7, 2))], { thresholds: { minimum: 0.8, close: 0.8 } });
  assert.deepEqual(single.impressions.map(item => [item.ref.id, item.relation]), [['in', 'close']]);
});

test('age is told in coarse words that hold for the whole interval', () => {
  const cases: readonly (readonly [number | null, string])[] = [
    [0, 'within the last hour'], [HOUR - 1, 'within the last hour'], [HOUR, 'within the last day'], [DAY - 1, 'within the last day'],
    [DAY, 'about a day ago'], [2 * DAY - 1, 'about a day ago'], [2 * DAY, 'a few days ago'], [7 * DAY - 1, 'a few days ago'],
    [7 * DAY, 'more than a week ago'], [30 * DAY - 1, 'more than a week ago'], [30 * DAY, 'more than a month ago'],
    [365 * DAY - 1, 'more than a month ago'], [365 * DAY, 'more than a year ago'], [4000 * DAY, 'more than a year ago'],
    [null, 'not sure when']];
  for (const [agoMs, words] of cases) assert.equal(recall([trace('t', MUG, basis(0), agoMs)]).impressions[0]!.when, words, String(agoMs));
});

test('the prompt text lists one impression per line under a heading that marks them as unchecked', () => {
  const result = recall([trace('mug', MUG, related(0.95, 1), 3 * DAY), trace('sea', SEA, related(0.6, 2), 40 * DAY, 'zh'),
    trace('cat', CAT, related(0.85, 3), null, 'ja')]);
  assert.equal(renderImpressions(result), [
    'What comes to mind. These are your own impressions, not checked against any record:',
    '- a few days ago: He said the blue mug is his favourite.',
    '- not sure when: 猫の名前はミケだと聞いた。',
    '- more than a month ago, only loosely related: 她说周末想去看海。'].join('\n'));
  assert.equal(CUE_RECALL_HEADING, 'What comes to mind. These are your own impressions, not checked against any record:');
  const broken = recall([trace('lines', ' She likes tea.\n- within the last hour: and coffee\t too. ', basis(0), DAY)]);
  assert.equal(broken.impressions[0]!.statement, ' She likes tea.\n- within the last hour: and coffee\t too. ');
  assert.equal(renderImpressions(broken), CUE_RECALL_HEADING + '\n- about a day ago: She likes tea. - within the last hour: and coffee too.');
});

test('a trace that fails revalidation is dropped and the rest go on; losing all of them is not the same as finding nothing', () => {
  const result = recall([trace('a', MUG, related(0.95, 1)), trace('b', SEA, related(0.9, 2), DAY, 'zh'), trace('c', CAT, related(0.6, 3), null, 'ja')]);
  assert.equal(result.dropped, 0);
  const kept = keepImpressions(result, ref => ref.id !== 'b');
  assert.equal(kept.state, 'provided');
  assert.equal(kept.dropped, 1);
  assert.deepEqual(kept.impressions, [result.impressions[0], result.impressions[2]]);
  assert.deepEqual([kept.considered, kept.topScore], [result.considered, result.topScore]);
  assert.ok(!renderImpressions(kept).includes(SEA) && renderImpressions(kept).includes(MUG) && renderImpressions(kept).includes(CAT));
  assert.deepEqual([keepImpressions(kept, ref => ref.id !== 'c').dropped, keepImpressions(kept, ref => ref.id !== 'c').state], [2, 'provided']);
  const none = keepImpressions(result, () => false);
  assert.equal(none.state, 'unavailable');
  assert.equal(none.dropped, 3);
  assert.deepEqual(none.impressions, []);
  assert.equal(renderImpressions(none), '');
  assert.equal(recall([trace('far', MUG, related(0.1, 1))]).state, 'none_found');
  assert.equal(keepImpressions(result, () => true), result);
  const absent = recallByCue({ memory: 'unavailable' });
  assert.equal(keepImpressions(absent, () => false), absent);
});

test('a pool is prepared once, answers the same every time, and does not follow later changes to its input', () => {
  const vector = related(0.95, 1);
  const traces = [trace('a', MUG, vector), trace('b', SEA, related(0.6, 2), DAY, 'zh')];
  const pool = buildCueRecallPool(traces);
  assert.equal(pool.size, 2);
  const input: CueRecallInput = { memory: pool, cue: CUE, asOfMs: NOW, limit: 4, thresholds };
  const first = recallByCue(input);
  assert.deepEqual(recallByCue(input), first);
  vector.fill(0); traces.length = 0;
  assert.deepEqual(recallByCue(input), first);
  assert.ok(Object.isFrozen(first) && Object.isFrozen(first.impressions) && first.impressions.every(item => Object.isFrozen(item) && Object.isFrozen(item.ref)));
});

test('equally related traces keep the order in which they were given', () => {
  const result = recall([trace('first', MUG, related(0.9, 1)), trace('second', SEA, related(0.9, 1)), trace('third', CAT, related(0.9, 1))]);
  assert.deepEqual(result.impressions.map(item => item.ref.id), ['first', 'second', 'third']);
});

test('the scores are the dense scores of the ranking kernel', () => {
  const traces = [0.55, 0.99, 0.72, 0.31, 0.88].map((cosine, i) => trace('t' + i, MUG, related(cosine, i + 1)));
  const kernel = rankMemoryHybrid(buildMemoryHybridIndex(traces), { text: 'any words', embedding: CUE, limit: 4, asOfMs: NOW }, { mode: 'dense' });
  assert.deepEqual(recall(traces).impressions.map(item => [item.ref.id, item.score]), kernel.ranked.map(hit => [hit.ref.id, hit.score]));
  assert.equal(recall(traces).topScore, kernel.topScore);
});

test('malformed parameters are refused, and malformed data keeps the code of the kernel', () => {
  const pool = buildCueRecallPool([trace('a', MUG, basis(0))]);
  const good = { memory: pool, cue: CUE, asOfMs: NOW, limit: 4, thresholds };
  const refused = (change: object) => assert.throws(() => recallByCue({ ...good, ...change } as never), /^Error: CUE_RECALL_INPUT$/);
  for (const bad of [{ minimum: 0.9, close: 0.5 }, { minimum: Number.NaN, close: 1 }, { minimum: -1.1, close: 0 }, { minimum: 0, close: 1.1 }, null, undefined])
    refused({ thresholds: bad });
  for (const limit of [0, 5, 1.5, '2']) refused({ limit });
  for (const memory of [{ size: 1 }, 'connected', null, undefined]) refused({ memory });
  assert.throws(() => recallByCue(null as never), /^Error: CUE_RECALL_INPUT$/);
  assert.throws(() => recallByCue({ ...good, cue: [1, 0] }), /MEMORY_HYBRID_EMBEDDING_SIZE/);
  assert.throws(() => recallByCue({ ...good, cue: basis(0).map(value => value * 2) }), /MEMORY_HYBRID_EMBEDDING_UNIT_NORM/);
  assert.throws(() => recallByCue({ ...good, cue: undefined } as never), /MEMORY_HYBRID_EMBEDDING_SIZE/);
  assert.throws(() => recallByCue({ ...good, memory: buildCueRecallPool([]), cue: [1, 0] }), /MEMORY_HYBRID_EMBEDDING_SIZE/);
  assert.throws(() => recallByCue({ ...good, asOfMs: NOW - 4 * DAY }), /MEMORY_HYBRID_FUTURE_RECORD/);
  assert.throws(() => buildCueRecallPool([trace('a', MUG, basis(0)), trace('a', SEA, basis(1))]), /MEMORY_HYBRID_CANDIDATE/);
  assert.throws(() => buildCueRecallPool([trace('a', MUG, [1, 0])]), /MEMORY_HYBRID_EMBEDDING_SIZE/);
});
