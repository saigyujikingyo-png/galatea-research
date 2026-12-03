import test from 'node:test';
import assert from 'node:assert/strict';
import { Buffer } from 'node:buffer';
import { ALWAYS_ABSTAIN, LIMITS, RetrievalInputError, SAME_RANKING_UNGATED, selectRetrieval } from './selector.mjs';

const gated = (minTopScore, minQueryCoverage) => ({ mode: 'gated', minTopScore, minQueryCoverage });
const document = (id, statement, sourceGroup = 'synthetic-group') => ({ id, statement, sourceGroup });
function input(documents, text, tombstones = []) {
  return { version: 1, id: 'micro-case', synthetic: true, panels: [
    { id: 'panel', documents, tombstones, queries: [{ id: 'query', text }] },
  ] };
}
function single(cohort, policy = SAME_RANKING_UNGATED) {
  const result = selectRetrieval(cohort, policy);
  assert.equal(result.outputs.length, 1);
  assert.deepEqual(Object.keys(result.outputs[0]).sort(), ['deliveredIds', 'queryId', 'state']);
  return { row: result.outputs[0], detail: result.diagnostics[0] };
}
function near(actual, expected) { assert.ok(Math.abs(actual - expected) < 1e-12, `${actual} differs from ${expected}`); }
function sizedDocument(id, targetBytes) {
  const empty = document(id, '', 'g');
  const room = targetBytes - Buffer.byteLength(JSON.stringify([empty]), 'utf8');
  assert.ok(room >= 0);
  // Multibyte text makes a UTF-16-length budget implementation fail this case.
  return { ...empty, statement: '界'.repeat(Math.floor(room / 3)) + 'x'.repeat(room % 3) };
}

test('OOV information lowers both cosine and coverage, with hand-derived values', () => {
  const known = single(input([document('d', 'ab')], 'ab'));
  const unknown = single(input([document('d', 'ab')], 'abxy'));
  // ab has weight 1; bx, xy, abx and bxy are four distinct df=0 grams.
  const unseenIdf = Math.log(2) + 1;
  near(known.detail.topScore, 1);
  near(known.detail.queryCoverage, 1);
  near(unknown.detail.topScore, 1 / Math.sqrt(1 + 4 * unseenIdf ** 2));
  near(unknown.detail.queryCoverage, 1 / (1 + 4 * unseenIdf));
  assert.equal(single(input([document('d', 'ab')], 'abxy'), gated(0.5, 0)).row.state, 'RETURNED_EMPTY');
});

test('repeated query grams use raw tf in cosine and weighted coverage', () => {
  const result = single(input([document('d', 'aa')], 'aaaa'));
  // aa occurs three times; the OOV trigram aaa occurs twice.
  const unseenIdf = Math.log(2) + 1;
  near(result.detail.topScore, 3 / Math.sqrt(9 + 4 * unseenIdf ** 2));
  near(result.detail.queryCoverage, 3 / (3 + 2 * unseenIdf));
});

test('normalization is NFKC then lowercase; grams count Unicode code points', () => {
  const normalized = single(input([document('d', 'ＡＢ \n Ｃ')], 'ab c'));
  near(normalized.detail.topScore, 1);
  assert.equal(normalized.detail.queryFeatureCount, 5);
  const astral = single(input([document('d', '😀x')], '😀x'));
  near(astral.detail.topScore, 1);
  assert.equal(astral.detail.queryFeatureCount, 1);
  assert.equal(single(input([document('d', '😀x')], '😀')).row.state, 'RETURNED_EMPTY');
});

test('2/3-gram identity is unambiguous even when text contains feature delimiters', () => {
  // Three bigrams and two trigrams are distinct features, despite colon/digit text.
  const result = single(input([document('d', '2:ab')], '2:ab'));
  assert.equal(result.detail.queryFeatureCount, 5);
  near(result.detail.queryCoverage, 1);
});

test('exact-score ties use ordinal ID, independent of input order and locale', () => {
  const rows = [document('ä', 'ab'), document('a', 'ab'), document('Z', 'ab')];
  const first = single(input(rows, 'ab'));
  const reversed = single(input([...rows].reverse(), 'ab'));
  assert.deepEqual(first.row.deliveredIds, ['Z', 'a', 'ä']);
  assert.deepEqual(reversed, first);
  assert.deepEqual(single(input(rows, 'ab'), gated(1, 1)).row.deliveredIds, first.row.deliveredIds);
});

test('ungated keeps zero-score documents but no-feature queries return empty', () => {
  const cohort = input([document('b', ''), document('a', 'zz')], 'ab');
  const result = single(cohort);
  assert.equal(result.detail.topScore, 0);
  assert.equal(result.detail.queryCoverage, 0);
  assert.deepEqual(result.row.deliveredIds, ['a', 'b']);
  assert.deepEqual(single(cohort, gated(0, 0)).row, result.row);
  for (const text of ['x', '😀']) {
    assert.equal(single(input([document('d', 'ab')], text)).row.state, 'RETURNED_EMPTY');
  }
  assert.equal(single(input([], 'ab')).row.state, 'RETURNED_EMPTY');
});

test('2048 UTF-8 JSON bytes fit exactly; one more byte blocks before any gate', () => {
  const exact = sizedDocument('edge', LIMITS.deliveredBytes);
  assert.equal(Buffer.byteLength(JSON.stringify([exact]), 'utf8'), 2048);
  const fits = single(input([exact], '界界'));
  assert.equal(fits.row.state, 'RETURNED_NONEMPTY');
  assert.equal(fits.detail.candidateBytes, 2048);
  const excessive = { ...exact, statement: exact.statement + 'x' };
  assert.equal(Buffer.byteLength(JSON.stringify([excessive]), 'utf8'), 2049);
  for (const policy of [SAME_RANKING_UNGATED, gated(1, 1), ALWAYS_ABSTAIN]) {
    const blocked = single(input([excessive], '界界'), policy);
    assert.equal(blocked.row.state, 'BUDGET_BLOCKED');
    assert.deepEqual(blocked.row.deliveredIds, []);
  }
  const wide = document('wide', '界'.repeat(700));
  assert.ok(wide.statement.length < 2048);
  assert.equal(single(input([wide], '界界')).row.state, 'BUDGET_BLOCKED');
});

test('prefix packing stops at the first overflow, with no skipping or backfilling', () => {
  const cohort = input([document('c', 'zz'), document('b', 'ab'.repeat(1100)), document('a', 'ab')], 'ab');
  const result = single(cohort);
  assert.deepEqual(result.row.deliveredIds, ['a']);
  assert.equal(result.detail.overflowed, true);
  assert.equal(result.detail.rankedCount, 3);
  assert.ok(Buffer.byteLength(JSON.stringify([cohort.panels[0].documents[2], cohort.panels[0].documents[0]])) < 2048);
});

test('coverage uses the deliverable four-document union, never the whole corpus', () => {
  const cohort = input(['ab', 'cd', 'ef', 'gh', 'ij'].map((text, i) => document(String.fromCharCode(97 + i), text)), 'ab cd ef gh ij');
  // The 14-code-point query has 25 unique grams. Five occur in one document each;
  // twenty are OOV. Four known grams, not five, survive the document limit.
  const knownIdf = Math.log(3) + 1;
  const unseenIdf = Math.log(6) + 1;
  const denominator = 5 * knownIdf + 20 * unseenIdf;
  const result = single(cohort);
  assert.deepEqual(result.row.deliveredIds, ['a', 'b', 'c', 'd']);
  near(result.detail.queryCoverage, 4 * knownIdf / denominator);
  const boundary = result.detail.queryCoverage;
  assert.equal(single(cohort, gated(0, boundary)).row.state, 'RETURNED_NONEMPTY');
  assert.equal(single(cohort, gated(0, 4.5 * knownIdf / denominator)).row.state, 'RETURNED_EMPTY');
});

test('byte overflow also removes later lexical evidence from coverage', () => {
  const cohort = input([document('a', 'ab'), document('b', 'cd'.repeat(1100)), document('c', 'zz')], 'ab cd');
  const result = single(cohort);
  const knownIdf = Math.log(2) + 1;
  const unseenIdf = Math.log(4) + 1;
  assert.deepEqual(result.row.deliveredIds, ['a']);
  near(result.detail.queryCoverage, knownIdf / (2 * knownIdf + 5 * unseenIdf));
});

test('gate only discards the packed package and always-abstain preserves failures', () => {
  const cohort = input([document('a', 'ab'), document('b', 'zz')], 'ab');
  const ungated = single(cohort);
  const control = single(cohort, ALWAYS_ABSTAIN);
  assert.equal(control.row.state, 'RETURNED_EMPTY');
  assert.deepEqual(control.detail.candidateIds, ungated.detail.candidateIds);
  assert.equal(control.detail.candidateBytes, ungated.detail.candidateBytes);
  near(control.detail.queryCoverage, ungated.detail.queryCoverage);
  const invalid = input([], 'ab', [{ id: 'retired', sourceGroup: 'g', statement: 'forbidden tombstone body' }]);
  assert.throws(() => selectRetrieval(invalid, ALWAYS_ABSTAIN), RetrievalInputError);
});

test('tombstones never rank; metadata collisions and extra bodies fail before success', () => {
  const result = single(input([document('live', 'ab')], 'ab', [{ id: 'ab', sourceGroup: 'old' }]));
  assert.deepEqual(result.row.deliveredIds, ['live']);
  for (const tombstones of [
    [{ id: 'live', sourceGroup: 'old' }],
    [{ id: 'old', sourceGroup: 'old', statement: 'ab' }],
    [{ id: 'old', sourceGroup: 'old' }, { id: 'old', sourceGroup: 'old' }],
  ]) assert.throws(() => selectRetrieval(input([document('live', 'ab')], 'ab', tombstones), SAME_RANKING_UNGATED), RetrievalInputError);
});

test('bounded whole-input validation rejects duplicates, extra fields and accessors', () => {
  const mutations = [
    (cohort) => { cohort.synthetic = false; },
    (cohort) => { cohort.panels = []; },
    (cohort) => { cohort.panels[0].queries = []; },
    (cohort) => { cohort.panels[0].queries[0].text = ' \t\n '; },
    (cohort) => { cohort.panels[0].queries[0].text = ''; },
    (cohort) => { cohort.panels[0].documents[0].sourceGroup = '  '; },
    (cohort) => { cohort.panels[0].documents.push(document('d', 'duplicate')); },
    (cohort) => { cohort.panels.push({ ...cohort.panels[0], id: 'second', documents: [] }); },
    (cohort) => { cohort.panels.push({ ...cohort.panels[0], queries: [] }); },
    (cohort) => { cohort.panels[0].queries[0].text = 'x'.repeat(257); },
    (cohort) => { cohort.panels[0].documents[0].statement = 'x'.repeat(4097); },
    (cohort) => { cohort.panels[0].documents[0].sourceGroup = ''; },
    (cohort) => { cohort.panels[0].documents[0].id = 'x'.repeat(129); },
    (cohort) => { cohort.panels[0].queries[0].text = '\ud800'; },
    (cohort) => { cohort.panels[0].documents = Array.from({ length: 33 }, (_, i) => document(`d${i}`, 'ab')); },
    (cohort) => { cohort.panels[0].queries[0].gold = 'not a public input'; },
  ];
  for (const mutate of mutations) {
    const cohort = input([document('d', 'ab')], 'ab');
    mutate(cohort);
    assert.throws(() => selectRetrieval(cohort, SAME_RANKING_UNGATED), RetrievalInputError);
  }
  let getterCalls = 0;
  const cohort = input([document('d', 'ab')], 'ab');
  Object.defineProperty(cohort.panels[0].documents[0], 'statement', { enumerable: true, get() { getterCalls += 1; return 'ab'; } });
  assert.throws(() => selectRetrieval(cohort, SAME_RANKING_UNGATED), RetrievalInputError);
  assert.equal(getterCalls, 0);
  for (const policy of [undefined, gated(NaN, 0), gated(0, Infinity), gated(-0.1, 0), gated(0, 1.1)]) {
    assert.throws(() => selectRetrieval(input([], 'ab'), policy), RetrievalInputError);
  }
});

test('algorithm failure is not empty, and diagnostics never contain non-finite numbers', () => {
  const originalLog = Math.log;
  let result;
  try {
    Math.log = () => Infinity;
    result = single(input([document('d', 'ab')], 'ab'), ALWAYS_ABSTAIN);
  } finally {
    Math.log = originalLog;
  }
  assert.equal(result.row.state, 'INPUT_OR_ALGORITHM_ERROR');
  assert.equal(result.detail.reason, 'ALGORITHM_ERROR');
  for (const value of Object.values(result.detail)) {
    if (typeof value === 'number') assert.ok(Number.isFinite(value));
  }
  assert.equal(single(input([], 'ab')).row.state, 'RETURNED_EMPTY');
});

test('selection is read-only and public rows do not manufacture authority states', () => {
  const cohort = input([document('d', 'ab')], 'ab');
  const before = JSON.stringify(cohort);
  const result = selectRetrieval(cohort, gated(0, 0));
  assert.equal(JSON.stringify(cohort), before);
  assert.ok(result.outputs.every((row) => ['RETURNED_EMPTY', 'RETURNED_NONEMPTY', 'BUDGET_BLOCKED', 'INPUT_OR_ALGORITHM_ERROR'].includes(row.state)));
});
