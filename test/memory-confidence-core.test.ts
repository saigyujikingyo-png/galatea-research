import assert from 'node:assert/strict';
import test from 'node:test';
import { assessMemoryConfidence, encodeMemoryConfidenceObservation, evaluateMemoryConfidence,
  fitMemoryConfidence, memorySignalsFromRank } from '../src/memory-confidence-core.ts';
import type { MemoryConfidenceExample, MemoryConfidenceObservation } from '../src/memory-confidence-core.ts';

const loss = { unsupported: 1, abstain: 0.25 };
const options = { scope: 'native-4' as const, iterations: 600, learningRate: 0.2, l2: 0.001 };
const observation = (supportScore = 0.8): MemoryConfidenceObservation => ({ scope: 'native-4', supportScore,
  margin: 0.5, disagreement: 0.1, coverage: 0.9, sourceFreshness: 0.9, hasEligibleHit: true });
const missing: MemoryConfidenceObservation = { scope: 'native-4', supportScore: null, margin: null,
  disagreement: null, coverage: null, sourceFreshness: null, hasEligibleHit: false };
// Numerical mechanism fixtures with three language tags, not semantic or official trilingual evaluation.
// All translations of a case share one family. Fit and scoring use separate case families/feature vectors.
function rows(partition: 'fit' | 'score'): MemoryConfidenceExample[] {
  const cases = partition === 'fit'
    ? [[0.8, 0.5, 0.1, 0.9, 0.9, 1], [0.65, 0.4, 0.05, 0.8, 0.8, 1],
      [0.85, 0.02, 0.9, 0.2, 0.1, 0], [0.4, 0.01, 0.7, 0.1, 0.2, 0]]
    : [[0.76, 0.45, 0.08, 0.85, 0.85, 1], [0.6, 0.35, 0.12, 0.75, 0.95, 1],
      [0.8, 0.03, 0.85, 0.25, 0.15, 0], [0.35, 0.04, 0.8, 0.15, 0.1, 0]];
  return cases.flatMap((v, i) => (['zh', 'en', 'ja'] as const).map(language => ({ familyId: `${partition}-numeric-case-${i}`, language,
    observation: { scope: 'native-4' as const, supportScore: v[0]!, margin: v[1]!, disagreement: v[2]!,
      coverage: v[3]!, sourceFreshness: v[4]!, hasEligibleHit: true }, relevant: v[5]! as 0 | 1 })));
}
const model = () => fitMemoryConfidence(rows('fit'), options);

test('query-level calibration consumes rank evidence and scores independent development families', t => {
  const fitted = model(), report = evaluateMemoryConfidence(fitted, rows('score'), loss);
  assert(report.all.brier !== null && report.all.alwaysAnswerBrierOnScoredRows !== null);
  assert(report.all.brier < report.all.alwaysAnswerBrierOnScoredRows);
  assert.equal(report.all.scored, 12); assert.equal(report.all.unknownLabels, 0);
  assert.equal(report.languages.zh.knownLabels, 4); assert.equal(report.languages.en.knownLabels, 4);
  assert.equal(report.languages.ja.knownLabels, 4);
  assert(report.families.every(family => family.rows === 3));
  assert(Object.isFrozen(fitted) && Object.isFrozen(fitted.coefficients) && Object.isFrozen(fitted.centers));
  t.diagnostic('SYNTHETIC_NUMERIC_DEVELOPMENT_ONLY ' + JSON.stringify(report));
});

test('a high raw support score with disagreement can cause abstention; eligible supported evidence can answer', () => {
  const fitted = model(), reliable = assessMemoryConfidence(fitted, rows('score')[0]!.observation, loss);
  const conflicting = assessMemoryConfidence(fitted, rows('score')[6]!.observation, loss);
  assert.equal(reliable.terminalAction, 'answer'); assert.equal(conflicting.terminalAction, 'unknown');
  assert(reliable.pTopRelevant! > conflicting.pTopRelevant!);
  assert.equal(assessMemoryConfidence(fitted, { ...rows('score')[0]!.observation, hasEligibleHit: false }, loss).terminalAction, 'unknown');
});

test('unknown inputs and outcomes remain distinct from measured zeros and negative labels', () => {
  const fitted = model(), zero = { ...missing, supportScore: 0 };
  assert.notDeepEqual(encodeMemoryConfidenceObservation(zero, fitted.centers), encodeMemoryConfidenceObservation(missing, fitted.centers));
  const unknown = assessMemoryConfidence(fitted, missing, loss);
  assert.equal(unknown.pTopRelevant, null); assert.equal(unknown.entropyBits, null);
  assert.equal(unknown.knownSignals, 0); assert.equal(unknown.terminalAction, 'unknown');
  assert.equal(assessMemoryConfidence(fitted, zero, loss).knownSignals, 1);
  const empty = fitMemoryConfidence([], options);
  assert.equal(assessMemoryConfidence(empty, observation(), loss).pTopRelevant, null);
  const unlabeled = fitMemoryConfidence([{ familyId: 'unknown', language: 'ja', observation: observation(), relevant: null }], options);
  assert.equal(unlabeled.labeledRows, 0); assert.equal(unlabeled.unknownLabels, 1); assert.equal(unlabeled.coefficients, null);
});

test('query distribution is not silently class-balanced and single-class fitting stays finite', () => {
  const examples: MemoryConfidenceExample[] = Array.from({ length: 10 }, (_, i) => ({
    familyId: `prior-${i}`, language: 'en', observation: observation(), relevant: i === 0 ? 0 : 1 }));
  const fitted = fitMemoryConfidence(examples, options);
  assert(assessMemoryConfidence(fitted, observation(), loss).pTopRelevant! > 0.8);
  const single = fitMemoryConfidence(examples.map(row => ({ ...row, relevant: 1 as const })), options);
  const p = assessMemoryConfidence(single, observation(), loss).pTopRelevant!;
  assert(Number.isFinite(p) && p > 0.5 && p <= 1);
});

test('large allowed step and regularization cannot reverse-fit an all-positive sample', () => {
  const input: MemoryConfidenceObservation = { scope: 'native-4', supportScore: 0.5, margin: 0.5,
    disagreement: 0.5, coverage: 0.5, sourceFreshness: 0.5, hasEligibleHit: true };
  const fitted = fitMemoryConfidence([{ familyId: 'strong-l2-counterexample', language: 'en', observation: input, relevant: 1 }],
    { scope: 'native-4', iterations: 4, learningRate: 1, l2: 10 });
  assert(assessMemoryConfidence(fitted, input, loss).pTopRelevant! >= 0.75, 'must not fall below the initial smoothed positive prior');
});

test('rank adapter distinguishes hybrid support features from lexical/cosine scores and absent runners-up', () => {
  const rank = { status: 'accepted' as const, calibrated: true, topScore: 0.8, scoreGap: 0.2,
    hits: [{ ref: { id: 'synthetic', revision: 1 } }], ranked: [
      { lexicalScore: 4, denseScore: 0.2 }, { lexicalScore: 1, denseScore: 0.9 }] };
  const context = { mode: 'hybrid' as const, scope: 'native-4' as const, candidateCount: 2, coverage: null, sourceFreshness: null };
  const hybrid = memorySignalsFromRank(rank, context);
  assert.equal(hybrid.supportScore, 0.8); assert.equal(hybrid.disagreement, 1); assert.equal(hybrid.margin, 0.2);
  assert.equal(hybrid.coverage, null); assert.equal(hybrid.sourceFreshness, null);
  for (const mode of ['lexical', 'dense'] as const) {
    const raw = memorySignalsFromRank({ ...rank, topScore: mode === 'lexical' ? 4 : -0.5 }, { ...context, mode });
    assert.equal(raw.supportScore, null); assert.equal(raw.margin, null);
  }
  assert.equal(memorySignalsFromRank({ ...rank, calibrated: false }, context).supportScore, null);
  const singleton = memorySignalsFromRank({ ...rank, scoreGap: 0, ranked: [rank.ranked[0]!] }, { ...context, candidateCount: 1 });
  assert.equal(singleton.margin, null); assert.equal(singleton.disagreement, null);
  const tied = memorySignalsFromRank({ ...rank, scoreGap: 0, ranked: [rank.ranked[0]!, rank.ranked[0]!] }, context);
  assert.equal(tied.margin, 0); assert.equal(tied.disagreement, null);
  assert.equal(memorySignalsFromRank({ ...rank, hits: [] }, context).hasEligibleHit, false);
});

test('gold/identifiers are not prediction features and frozen labels cannot cross family or pool partitions', () => {
  const fitted = model(), a = { ...observation(), relevant: 0, familyId: 'hidden-label-a' };
  const b = { ...observation(), relevant: 1, familyId: 'hidden-label-b' };
  assert.deepEqual(assessMemoryConfidence(fitted, a, loss), assessMemoryConfidence(fitted, b, loss));
  assert.throws(() => evaluateMemoryConfidence(fitted, rows('fit'), loss), /FAMILY_LEAKAGE/);
  assert.throws(() => assessMemoryConfidence(fitted, { ...observation(), scope: 'full-2000' }, loss), /SCOPE_MISMATCH/);
  assert.throws(() => fitMemoryConfidence(rows('fit'), { ...options, scope: 'full-10000' }), /SCOPE_MISMATCH/);
  for (const bad of [NaN, Infinity, -0.1, 1.1]) assert.throws(() => assessMemoryConfidence(fitted, { ...observation(), coverage: bad }, loss), /SIGNAL/);
});
