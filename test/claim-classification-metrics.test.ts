import assert from 'node:assert/strict';
import test from 'node:test';
import {
  CLAIM_LABELS, CLAIM_GROUPS, CLAIM_CLASSIFICATION_LIMITS, scoreClaimClassifications,
} from '../src/claim-classification-metrics.ts';
import type {
  ClaimClassificationInput, ClaimClassificationGold, ClaimClassificationPrediction, ClaimClassLabel,
} from '../src/claim-classification-metrics.ts';

type Fixture = { gold: ClaimClassificationGold[]; prediction: ClaimClassificationPrediction[] };
function row(i: number, label: ClaimClassLabel = 'entails'): ClaimClassificationGold {
  return { itemId: `item-${i}`, label, group: i % 2 === 0 ? 'T6' : 'T7',
    familyId: `family-${String(Math.floor(i / 8)).padStart(3, '0')}`, language: i % 2 === 0 ? 'en' : 'zh' };
}
function scored(input: ClaimClassificationInput) {
  const result = scoreClaimClassifications(input);
  assert(result.status === 'SCORED');
  return result;
}
function refusal(input: unknown, reason: string): void {
  assert.deepEqual(scoreClaimClassifications(input as ClaimClassificationInput), { status: 'REFUSED', reason });
}
function matrixFixture(matrix: readonly (readonly number[])[]): Fixture {
  const result: Fixture = { gold: [], prediction: [] };
  for (let a = 0; a < 3; a++) for (let b = 0; b < 3; b++) for (let j = 0; j < matrix[a]![b]!; j++) {
    const i = result.gold.length, gold = { ...row(i, CLAIM_LABELS[a]!), familyId: `f${String(i % 82).padStart(3, '0')}` };
    result.gold.push(gold); result.prediction.push({ itemId: gold.itemId, label: CLAIM_LABELS[b] });
  }
  return result;
}
function close(actual: number | null, expected: number): void {
  assert(actual !== null); assert(Math.abs(actual - expected) < 2e-15, `${actual} versus ${expected}`);
}

test('the static 217-row rounding counterexample fails the exact 17/20 gate', () => {
  const matrix = [[71, 1, 4], [1, 49, 11], [4, 11, 65]];
  const result = scored(matrixFixture(matrix));
  assert.deepEqual(result.overall.confusion, matrix);
  assert.equal(result.overall.n, 217); assert.equal(result.overall.familyCount, 82);
  assert.equal(result.overall.correct, 185);
  assert.deepEqual(result.overall.exact.macroF1, { numerator: '47287', denominator: '55632' });
  close(result.overall.macroF1, 0.849996404946793);
  // This is a public mathematical counterexample, not an execution of the private scorer.
  assert.equal(Number(result.overall.macroF1!.toFixed(4)) >= 0.85, true);
  assert.equal(result.gates.macroF1.decision, 'FAIL'); assert.equal(result.gates.decision, 'FAIL');
});

test('an exactly 17/20 macro F1 passes without a rounding margin', () => {
  const result = scored(matrixFixture([[17, 3, 0], [0, 17, 3], [3, 0, 17]]));
  assert.deepEqual(result.overall.exact.macroF1, { numerator: '17', denominator: '20' });
  assert.equal(result.overall.macroF1, 0.85); assert.equal(result.gates.macroF1.decision, 'PASS');
});

test('T6 and T7 accuracy use inclusive exact 3/4 gates with missing predictions in the denominator', () => {
  const gold = Array.from({ length: 8 }, (_, i) => ({ ...row(i), group: i < 4 ? 'T6' as const : 'T7' as const }));
  const prediction = gold.filter((_, i) => i !== 3 && i !== 7).map(g => ({ itemId: g.itemId, label: g.label }));
  const result = scored({ gold, prediction });
  for (const group of ['T6', 'T7'] as const) {
    assert.equal(result.groups[group].n, 4); assert.equal(result.groups[group].missing, 1);
    assert.deepEqual(result.groups[group].exact.accuracy, { numerator: '3', denominator: '4' });
  }
  assert.equal(result.gates.T6Accuracy.decision, 'PASS'); assert.equal(result.gates.T7Accuracy.decision, 'PASS');
  prediction.pop();
  assert.equal(scored({ gold, prediction }).gates.T7Accuracy.decision, 'FAIL');
});

test('all gates pass only with populated required groups and successful point estimates', () => {
  const result = scored(matrixFixture([[4, 0, 0], [0, 4, 0], [0, 0, 4]]));
  assert.equal(result.gates.decision, 'PASS');
  assert.equal(result.overall.macroF1, 1); assert.equal(result.overall.accuracy, 1);
  const noT7 = matrixFixture([[2, 0, 0], [0, 2, 0], [0, 0, 2]]);
  noT7.gold = noT7.gold.map(g => ({ ...g, group: 'T6' }));
  assert.equal(scored(noT7).gates.decision, 'UNAVAILABLE');
});

test('full confusion, invalid and missing buckets retain every gold row in each denominator', () => {
  const gold = Array.from({ length: 6 }, (_, i) => ({
    ...row(i, CLAIM_LABELS[Math.floor(i / 2)]!),
    group: (['T1', 'T6', 'T7'] as const)[Math.floor(i / 2)]!,
    familyId: `f${Math.floor(i / 2)}`, language: i < 3 ? 'zh' : 'en',
  }));
  const labels: unknown[] = ['entails', 'neutral', 'contradicts', { raw: 'SECRET_RAW_LABEL' }, undefined, 'entails'];
  const prediction = gold.filter((_, i) => i !== 4).map(g => ({ itemId: g.itemId, label: labels[Number(g.itemId.slice(5))] }));
  const result = scored({ gold, prediction });
  assert.deepEqual(result.overall.confusion, [[1, 0, 1], [0, 1, 0], [1, 0, 0]]);
  assert.deepEqual(result.overall.invalidByGold, [0, 1, 0]); assert.deepEqual(result.overall.missingByGold, [0, 0, 1]);
  assert.equal(result.overall.n, 6); assert.equal(result.overall.validPredictions, 4);
  assert.equal(result.overall.invalid, 1); assert.equal(result.overall.missing, 1);
  assert.deepEqual(result.overall.exact.macroF1, { numerator: '7', denominator: '18' });
  assert.deepEqual(result.overall.exact.accuracy, { numerator: '1', denominator: '3' });
  assert.deepEqual(result.languages.map(x => [x.language, x.metrics.n, x.metrics.correct]), [['en', 3, 0], ['zh', 3, 2]]);
  for (const group of ['T1', 'T6', 'T7'] as const) assert.equal(result.groups[group].n, 2);
  assert.equal(JSON.stringify(result).includes('SECRET_RAW_LABEL'), false);
});

test('an empty gold population has unavailable point values, gates and intervals', () => {
  const result = scored({ gold: [], prediction: [] });
  assert.equal(result.overall.n, 0); assert.equal(result.overall.macroF1, null); assert.equal(result.overall.accuracy, null);
  assert.equal(result.gates.decision, 'UNAVAILABLE'); assert.deepEqual(result.languages, []);
  assert.deepEqual(result.intervals.overallMacroF1, { status: 'UNAVAILABLE', lower: null, upper: null, validReplicates: 0, emptyReplicates: 1000 });
  for (const group of CLAIM_GROUPS) {
    assert.equal(result.groups[group].n, 0);
    assert.deepEqual(result.intervals.groupAccuracy[group], result.intervals.overallMacroF1);
  }
});

test('all-missing predictions score zero rather than shrink the population', () => {
  const gold = [row(0, 'entails'), row(1, 'contradicts'), row(2, 'neutral')];
  const result = scored({ gold, prediction: [] });
  assert.equal(result.overall.missing, 3); assert.equal(result.overall.invalid, 0);
  assert.equal(result.overall.macroF1, 0); assert.equal(result.overall.accuracy, 0);
  assert.deepEqual(result.overall.exact.macroF1, { numerator: '0', denominator: '1' });
  assert.equal(result.intervals.overallMacroF1.lower, 0); assert.equal(result.intervals.overallMacroF1.upper, 0);
});

test('absent classes contribute zero in the fixed three-class macro convention', () => {
  const gold = [row(0)];
  const result = scored({ gold, prediction: [{ itemId: gold[0]!.itemId, label: 'entails' }] });
  assert.equal(result.overall.accuracy, 1);
  assert.deepEqual(result.overall.exact.macroF1, { numerator: '1', denominator: '3' });
  assert.equal(result.gates.macroF1.decision, 'FAIL');
});

test('duplicate predictions refuse both wrong-then-right and right-then-wrong; unknown IDs refuse', () => {
  const gold = [row(0)], itemId = gold[0]!.itemId;
  for (const labels of [['neutral', 'entails'], ['entails', 'neutral'], [{}, 'entails']])
    refusal({ gold, prediction: labels.map(label => ({ itemId, label })) }, 'DUPLICATE_PREDICTION_ID');
  refusal({ gold, prediction: [{ itemId: 'unknown', label: 'entails' }] }, 'UNKNOWN_PREDICTION_ID');
  refusal({ gold: [gold[0], { ...gold[0], label: 'neutral' }], prediction: [] }, 'DUPLICATE_GOLD_ID');
});

test('non-string and structural labels are fixed errors without coercion, traversal or raw echo', () => {
  let invoked = 0;
  const hostile = { get toString() { invoked++; throw new Error('SECRET_RAW_LABEL'); } };
  const cyclic: unknown[] = []; cyclic.push(cyclic);
  const revoked = Proxy.revocable({}, {}); revoked.revoke();
  const labels: unknown[] = [[], {}, ['entails'], hostile, cyclic, revoked.proxy, null, undefined,
    true, 1, NaN, Infinity, 1n, Symbol('SECRET_RAW_LABEL'), () => 'entails', new String('entails'), 'Entails', ' entails'];
  const gold = labels.map((_, i) => row(i, CLAIM_LABELS[i % 3]!));
  const result = scored({ gold, prediction: gold.map((g, i) => ({ itemId: g.itemId, label: labels[i] })) });
  assert.equal(invoked, 0); assert.equal(result.overall.invalid, labels.length); assert.equal(result.overall.missing, 0);
  assert.equal(result.overall.accuracy, 0); assert.equal(JSON.stringify(result).includes('SECRET_RAW_LABEL'), false);
});

test('missing, blank and non-string family labels refuse without an iid fallback', () => {
  for (const familyId of [undefined, null, '', '  ', 1, {}])
    refusal({ gold: [{ ...row(0), familyId }], prediction: [] }, 'FAMILY_ID_REQUIRED');
});

test('whole families preserve multiplicity and expose empty-group replicates', () => {
  const gold: ClaimClassificationGold[] = Array.from({ length: 8 }, (_, i) => ({
    ...row(i, CLAIM_LABELS[i % 3]!), familyId: 'A', group: 'T6',
  }));
  gold.push({ ...row(8, 'neutral'), familyId: 'B', group: 'T7' });
  const prediction = gold.map((g, i) => ({ itemId: g.itemId, label: i === 8 ? 'entails' : g.label }));
  const result = scored({ gold, prediction });
  assert.deepEqual(result.intervals.overallMacroF1, { status: 'AVAILABLE', lower: 0, upper: 1, validReplicates: 1000, emptyReplicates: 0 });
  // Independent unsigned-integer oracle: AA=249, AB/BA=503, BB=248 for this fixed seed.
  assert.deepEqual(result.intervals.groupAccuracy.T6, { status: 'AVAILABLE', lower: 1, upper: 1, validReplicates: 752, emptyReplicates: 248 });
  assert.deepEqual(result.intervals.groupAccuracy.T7, { status: 'AVAILABLE', lower: 0, upper: 0, validReplicates: 751, emptyReplicates: 249 });
  assert.equal(result.groups.T6.familyCount, 1); assert.equal(result.overall.familyCount, 2);
  assert.equal(result.intervals.groupAccuracy.T1.emptyReplicates, 1000);
  assert.equal(result.intervals.usedForPointGates, false);
});

function mixedFamilies(): Fixture {
  const input: Fixture = { gold: [], prediction: [] };
  for (let f = 0; f < 18; f++) for (let j = 0; j < 1 + f % 8; j++) {
    const labelIndex = (f + j) % 3, label = CLAIM_LABELS[labelIndex]!;
    const g: ClaimClassificationGold = { ...row(input.gold.length, label), familyId: `f${String(f).padStart(2, '0')}`,
      group: CLAIM_GROUPS[(f + j) % 7]!, language: f % 2 ? 'zh' : 'en' };
    input.gold.push(g);
    if ((f + 2 * j) % 13 === 0) input.prediction.push({ itemId: g.itemId, label: [] });
    else if ((f + j) % 11 !== 0)
      input.prediction.push({ itemId: g.itemId, label: (f + 3 * j) % 5 === 0 ? CLAIM_LABELS[(labelIndex + 1) % 3] : label });
  }
  return input;
}
test('cluster percentile intervals match independent exact-Fraction item-list golden values', () => {
  const result = scored(mixedFamilies());
  assert.equal(result.overall.n, 75); assert.equal(result.overall.familyCount, 18);
  // Reference: independently materialized family draws, exact Fraction F1, then Type-7 interpolation.
  close(result.intervals.overallMacroF1.lower, 0.6266884091457882);
  close(result.intervals.overallMacroF1.upper, 0.7764949137549757);
  const expected = [[0.5384615384615384, 1], [0.4, 1], [0.444047619047619, 1],
    [0.25, 0.8571428571428571], [0.23076923076923078, 0.8461538461538461], [0.5, 1], [0.1, 0.7146103896103894]];
  for (let i = 0; i < 7; i++) {
    const actual = result.intervals.groupAccuracy[CLAIM_GROUPS[i]!]!;
    close(actual.lower, expected[i]![0]!); close(actual.upper, expected[i]![1]!);
    assert.equal(actual.validReplicates, 1000); assert.equal(actual.emptyReplicates, 0);
  }
  assert.equal(result.intervals.scope, 'CONDITIONAL_ON_RETAINED_DEVELOPMENT_FAMILIES');
});

test('fixed-seed results are byte-stable across calls and input row permutations', () => {
  const input = mixedFamilies(), first = scored(input);
  assert.deepEqual(scored(input), first);
  refusal({ gold: [], prediction: [{ itemId: 'unknown', label: null }] }, 'UNKNOWN_PREDICTION_ID');
  assert.deepEqual(scored({ gold: [...input.gold].reverse(), prediction: [...input.prediction].reverse() }), first);
  assert.equal(first.intervals.seed, 20261106); assert.equal(first.intervals.replicates, 1000);
});

test('inputs remain unchanged and returned results are detached and deeply immutable', () => {
  const input = mixedFamilies(), before = structuredClone(input), result = scored(input);
  assert.deepEqual(input, before); assert.equal(Object.isFrozen(input), false);
  assert(Object.isFrozen(result)); assert(Object.isFrozen(result.overall.confusion[0]));
  assert(Object.isFrozen(result.intervals.groupAccuracy.T6));
  assert.throws(() => Object.assign(result.overall, { n: -1 }), TypeError);
  assert.throws(() => Object.assign(result.overall.confusion[0], { 0: 999 }), TypeError);
  input.gold.length = 0; input.prediction.length = 0;
  assert.equal(result.overall.n, 75); assert.equal(result.overall.familyCount, 18);
});

test('identifiers retain exact whitespace and Unicode identity; input text is not normalized', () => {
  const gold = [' x ', 'x', '\u00e9', 'e\u0301'].map((itemId, i) => ({
    ...row(i, CLAIM_LABELS[i % 3]!), itemId, familyId: itemId, language: i % 2 ? 'en' : ' en ',
  }));
  const result = scored({ gold, prediction: gold.map(g => ({ itemId: g.itemId, label: g.label })) });
  assert.equal(result.overall.familyCount, 4); assert.equal(result.overall.accuracy, 1);
  assert.deepEqual(result.languages.map(x => x.language), [' en ', 'en']);
});

test('malformed envelopes, proxies, accessors and sparse arrays reject without callbacks', () => {
  let invoked = 0;
  const getter = { get gold() { invoked++; return []; }, prediction: [] };
  const proxy = new Proxy({}, { ownKeys() { invoked++; return []; } });
  refusal(getter, 'INVALID_INPUT'); refusal(proxy, 'INVALID_INPUT');
  refusal({ gold: new Array(1), prediction: [] }, 'INVALID_INPUT');
  refusal({ gold: [row(0)], prediction: [{ itemId: 'item-0', get label() { invoked++; return 'entails'; } }] }, 'INVALID_INPUT');
  refusal({ gold: [{ ...row(0), claimText: 'private' }], prediction: [] }, 'INVALID_INPUT');
  refusal({ gold: [{ ...row(0), group: 'T8' }], prediction: [] }, 'INVALID_INPUT');
  refusal({ gold: [{ ...row(0), label: [] }], prediction: [] }, 'INVALID_INPUT');
  assert.equal(invoked, 0);
});

test('declared size caps reject before scoring oversized input', () => {
  refusal({ gold: Array.from({ length: 4097 }, (_, i) => row(i)), prediction: [] }, 'LIMIT_EXCEEDED');
  refusal({ gold: [row(0)], prediction: Array.from({ length: 4097 }, () => ({ itemId: 'item-0', label: 'entails' })) }, 'LIMIT_EXCEEDED');
  refusal({ gold: Array.from({ length: 1025 }, (_, i) => ({ ...row(i), familyId: `f${i}` })), prediction: [] }, 'LIMIT_EXCEEDED');
  refusal({ gold: Array.from({ length: 65 }, (_, i) => ({ ...row(i), language: `l${i}` })), prediction: [] }, 'LIMIT_EXCEEDED');
  refusal({ gold: [{ ...row(0), itemId: 'x'.repeat(257) }], prediction: [] }, 'LIMIT_EXCEEDED');
});

test('maximum declared item, family and language counts execute within the same bounded algorithm', () => {
  const gold = Array.from({ length: CLAIM_CLASSIFICATION_LIMITS.items }, (_, i) => ({
    ...row(i, CLAIM_LABELS[i % 3]!), familyId: `f${String(Math.floor(i / 4)).padStart(4, '0')}`, language: `l${i % 64}`,
  }));
  const result = scored({ gold, prediction: gold.map(g => ({ itemId: g.itemId, label: g.label })) });
  assert.equal(result.overall.n, 4096); assert.equal(result.overall.familyCount, 1024); assert.equal(result.languages.length, 64);
  assert.equal(result.gates.decision, 'PASS'); assert.equal(result.intervals.overallMacroF1.lower, 1);
});
