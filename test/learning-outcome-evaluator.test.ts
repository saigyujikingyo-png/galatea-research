import assert from 'node:assert/strict';
import { test } from 'node:test';
import { evaluateLearningOutcome, LearningOutcomeInputError } from '../src/learning-outcome-evaluator.ts';
import type { LearningOutcomeCheckpoint, LearningOutcomeInput, LearningOutcomePolicy,
  LearningOutcomePrediction, LearningOutcomeSample } from '../src/learning-outcome-evaluator.ts';

const digest = (n: number): string => n.toString(16).padStart(64, '0');
const POLICY: LearningOutcomePolicy = Object.freeze({
  nllEpsilon: 1e-12, eceBins: 2, bootstrapIterations: 256, bootstrapSeed: 0,
  minimumSamplesPerCohort: 2, minimumFamiliesPerCohort: 2, minimumNllGain: 0.1,
  maximumHeldoutBrierIncrease: 0.05, maximumHeldoutEceIncrease: 0.05, maximumHeldoutAccuracyDrop: 0.05,
  maximumRetentionNllIncrease: 0.05, maximumRetentionBrierIncrease: 0.05,
  maximumRetentionEceIncrease: 0.05, maximumRetentionAccuracyDrop: 0.05, maximumForgettingRate: 0.05,
});
const BEFORE: LearningOutcomeCheckpoint = Object.freeze({
  checkpointDigest: digest(1), versionDigest: digest(2), parentVersionDigest: digest(3), weightsDigest: digest(4),
});
const AFTER: LearningOutcomeCheckpoint = Object.freeze({
  checkpointDigest: digest(5), versionDigest: digest(6), parentVersionDigest: BEFORE.versionDigest, weightsDigest: digest(7),
});
type Fixture = {
  beforeCheckpoint: LearningOutcomeCheckpoint; afterCheckpoint: LearningOutcomeCheckpoint;
  trainingFamilyIds: string[]; samples: LearningOutcomeSample[];
  beforePredictions: LearningOutcomePrediction[]; afterPredictions: LearningOutcomePrediction[];
  policy: LearningOutcomePolicy;
};
function prediction(sampleId: string, checkpoint: LearningOutcomeCheckpoint, probabilities: number[]): LearningOutcomePrediction {
  return { sampleId, checkpointDigest: checkpoint.checkpointDigest, probabilities,
    choice: probabilities.indexOf(Math.max(...probabilities)) };
}
function fixture(): Fixture {
  const result: Fixture = { beforeCheckpoint: { ...BEFORE }, afterCheckpoint: { ...AFTER },
    trainingFamilyIds: ['train-family'], samples: [], beforePredictions: [], afterPredictions: [], policy: { ...POLICY } };
  for (const language of ['zh', 'en', 'ja'] as const) for (const cohort of ['heldout', 'retention'] as const) {
    for (let family = 0; family < 2; family++) {
      const id = `${language}-${cohort}-${family}`;
      result.samples.push({ sampleId: id, familyId: id, language, cohort, label: 0 });
      result.beforePredictions.push(prediction(id, BEFORE, cohort === 'heldout' ? [0.6, 0.4] : [0.8, 0.2]));
      result.afterPredictions.push(prediction(id, AFTER, [0.8, 0.2]));
    }
  }
  return result;
}
function select(input: Fixture, keep: (s: LearningOutcomeSample) => boolean): Fixture {
  const samples = input.samples.filter(keep), ids = new Set(samples.map(s => s.sampleId));
  return { ...input, samples, beforePredictions: input.beforePredictions.filter(p => ids.has(p.sampleId)),
    afterPredictions: input.afterPredictions.filter(p => ids.has(p.sampleId)) };
}
function near(actual: number | null, expected: number, tolerance = 1e-12): void {
  assert.notEqual(actual, null); assert.ok(Math.abs(actual! - expected) <= tolerance, `${actual} != ${expected}`);
}
function rejects(input: unknown, code: string): void {
  assert.throws(() => evaluateLearningOutcome(input as LearningOutcomeInput),
    (error: unknown) => error instanceof LearningOutcomeInputError && error.code === code);
}

test('frozen improving candidate differs from no-change and catastrophic-forgetting baselines', () => {
  const improved = evaluateLearningOutcome(fixture());
  assert.equal(improved.numericRecommendation, 'FAVORABLE');
  for (const report of [improved.overall, ...Object.values(improved.byLanguage)]) {
    assert.equal(report.numericRecommendation, 'FAVORABLE');
    near(report.heldout.before.nll, -Math.log(0.6)); near(report.heldout.after.nll, -Math.log(0.8));
    near(report.heldout.familyPaired.nll.change, Math.log(0.75));
    assert.equal(report.retention.forgetting.sampleRate, 0);
    assert.equal(report.retention.forgetting.familyMeanRate, 0);
    assert.deepEqual(report.retention.forgetting.ci95, { lower: 0, upper: 0 });
    assert.ok(report.checks.every(c => c.relation === 'SATISFIED'));
  }
  const unchanged = fixture();
  unchanged.afterPredictions = unchanged.beforePredictions.map(p => ({ ...p, checkpointDigest: AFTER.checkpointDigest }));
  const noChange = evaluateLearningOutcome(unchanged);
  assert.equal(noChange.numericRecommendation, 'UNFAVORABLE');
  assert.equal(noChange.overall.checks[0]!.relation, 'VIOLATED');
  near(noChange.overall.checks[0]!.observed, 0);
  const forgetting = fixture();
  const retentionIds = new Set(forgetting.samples.filter(s => s.cohort === 'retention').map(s => s.sampleId));
  forgetting.afterPredictions = forgetting.afterPredictions.map(p => retentionIds.has(p.sampleId) ? prediction(p.sampleId, AFTER, [0.2, 0.8]) : p);
  const forgot = evaluateLearningOutcome(forgetting);
  assert.equal(forgot.numericRecommendation, 'UNFAVORABLE');
  near(forgot.overall.retention.familyPaired.nll.change, Math.log(4));
  assert.equal(forgot.overall.retention.forgetting.beforeCorrect, 6);
  assert.equal(forgot.overall.retention.forgetting.forgotten, 6);
  assert.equal(forgot.overall.retention.forgetting.sampleRate, 1);
  assert.deepEqual(forgot.overall.retention.forgetting.ci95, { lower: 1, upper: 1 });
});

test('three-class hand calculation, pooled ECE and nonlinear family bootstrap', () => {
  const input = select(fixture(), s => s.language === 'zh' && s.cohort === 'heldout');
  input.samples = input.samples.map((s, i) => ({ ...s, label: i === 0 ? 0 : 2 }));
  input.beforePredictions = input.samples.map(s => prediction(s.sampleId, BEFORE, [0.5, 0.25, 0.25]));
  input.afterPredictions = input.samples.map((s, i) => prediction(s.sampleId, AFTER, i === 0 ? [0.75, 0.125, 0.125] : [0.25, 0.25, 0.5]));
  const report = evaluateLearningOutcome(input).overall.heldout;
  near(report.before.nll, 1.5 * Math.log(2)); near(report.before.brier, 0.625);
  near(report.before.accuracy, 0.5); near(report.before.ece, 0);
  near(report.after.nll, Math.log(8 / 3) / 2); near(report.after.brier, 0.234375);
  near(report.after.accuracy, 1); near(report.after.ece, 0.375);
  // Averaging the two individual-family ECEs would wrongly give 0.5 before.
  near(report.familyPaired.ece.before, 0); near(report.familyPaired.ece.change, 0.375);
  // AA, AB/BA, BB yield ECE changes -0.25, 0.375, 0. The seed-0 stream is nondegenerate.
  near(report.familyPaired.ece.ci95!.lower, -0.25); near(report.familyPaired.ece.ci95!.upper, 0.375);
  near(report.familyPaired.nll.ci95!.lower, -Math.log(2)); near(report.familyPaired.nll.ci95!.upper, -Math.log(1.5));
});

test('family-balanced ECE pools weighted bins; many variants cannot dominate it', () => {
  const input = fixture(); input.samples = []; input.beforePredictions = []; input.afterPredictions = [];
  for (let i = 0; i < 10; i++) {
    const id = `weighted-${i}`;
    input.samples.push({ sampleId: id, familyId: i < 9 ? 'large' : 'small', language: 'zh', cohort: 'heldout', label: i < 9 ? 0 : 1 });
    input.beforePredictions.push(prediction(id, BEFORE, [0.8, 0.2])); input.afterPredictions.push(prediction(id, AFTER, [0.8, 0.2]));
  }
  const h = evaluateLearningOutcome(input).overall.heldout;
  near(h.before.ece, 0.1); near(h.before.accuracy, 0.9);
  near(h.familyPaired.ece.before, 0.3); near(h.familyPaired.accuracy.before, 0.5);
  assert.equal(h.familyCount, 2); assert.equal(h.sampleCount, 10);
});

test('weak Japanese performance is visible even when overall clears its numerical thresholds', () => {
  const input = fixture();
  // Many independent zh/en families make overall improve; each ja family degrades.
  for (const language of ['zh', 'en'] as const) for (let family = 2; family < 30; family++) {
    const id = `${language}-heldout-${family}`;
    input.samples.push({ sampleId: id, familyId: id, language, cohort: 'heldout', label: 0 });
    input.beforePredictions.push(prediction(id, BEFORE, [0.6, 0.4])); input.afterPredictions.push(prediction(id, AFTER, [0.8, 0.2]));
  }
  const jaHeldout = new Set(input.samples.filter(s => s.language === 'ja' && s.cohort === 'heldout').map(s => s.sampleId));
  input.afterPredictions = input.afterPredictions.map(p => jaHeldout.has(p.sampleId) ? prediction(p.sampleId, AFTER, [0.55, 0.45]) : p);
  const result = evaluateLearningOutcome(input);
  assert.equal(result.overall.numericRecommendation, 'FAVORABLE');
  assert.equal(result.byLanguage.ja.numericRecommendation, 'UNFAVORABLE');
  assert.equal(result.numericRecommendation, 'UNFAVORABLE');
  assert.ok(result.byLanguage.ja.heldout.familyPaired.nll.change! > 0);
});

test('train-only improvement cannot become heldout evidence or enter the frozen roster', () => {
  const input = fixture();
  input.afterPredictions = input.beforePredictions.map(p => ({ ...p, checkpointDigest: AFTER.checkpointDigest }));
  assert.equal(evaluateLearningOutcome(input).numericRecommendation, 'UNFAVORABLE');
  // A tempting high-scoring training row is extra, not evidence for the evaluation roster.
  input.afterPredictions.push(prediction('train-only', AFTER, [1, 0]));
  rejects(input, 'LO_PREDICTIONS');
  const leaked = fixture(); leaked.trainingFamilyIds.push(leaked.samples[0]!.familyId);
  rejects(leaked, 'LO_LEAKAGE');
});

test('duplicating variants preserves the family estimand and CI; one family remains insufficient', () => {
  const original = fixture(), duplicated = fixture();
  for (let i = 0; i < original.samples.length; i++) {
    const sample = original.samples[i]!, id = sample.sampleId + '-variant';
    duplicated.samples.push({ ...sample, sampleId: id });
    duplicated.beforePredictions.push({ ...original.beforePredictions[i]!, sampleId: id });
    duplicated.afterPredictions.push({ ...original.afterPredictions[i]!, sampleId: id });
  }
  const a = evaluateLearningOutcome(original), b = evaluateLearningOutcome(duplicated);
  assert.deepEqual(b.overall.heldout.familyPaired, a.overall.heldout.familyPaired);
  assert.equal(b.overall.heldout.familyCount, a.overall.heldout.familyCount);
  assert.equal(b.overall.heldout.sampleCount, 2 * a.overall.heldout.sampleCount);
  duplicated.samples = duplicated.samples.map(s => ({ ...s, familyId: s.cohort + '-only-family' }));
  const insufficient = evaluateLearningOutcome(duplicated);
  assert.equal(insufficient.overall.heldout.familyCount, 1);
  assert.equal(insufficient.numericRecommendation, 'INSUFFICIENT_EVIDENCE');
  assert.equal(insufficient.overall.heldout.familyPaired.nll.ci95, null);
  assert.equal(insufficient.overall.retention.forgetting.ci95, null);
});

test('families may span languages, but never cohorts', () => {
  const input = fixture();
  input.samples = input.samples.map(s => ({ ...s, familyId: s.cohort + '-' + s.sampleId.slice(-1) }));
  const result = evaluateLearningOutcome(input);
  assert.equal(result.overall.heldout.familyCount, 2); assert.equal(result.byLanguage.ja.heldout.familyCount, 2);
  assert.equal(result.numericRecommendation, 'FAVORABLE');
  input.samples = input.samples.map(s => ({ ...s, familyId: 'cross-cohort-' + s.sampleId.slice(-1) }));
  rejects(input, 'LO_LEAKAGE');
});
test('forgetting exposes sample and family denominators, excluding families with no old correct answer', () => {
  const input = fixture(); input.samples = []; input.beforePredictions = []; input.afterPredictions = [];
  for (let i = 0; i < 10; i++) {
    const id = `retained-${i}`;
    input.samples.push({ sampleId: id, familyId: i < 9 ? 'large' : 'small', language: 'zh', cohort: 'retention', label: 0 });
    input.beforePredictions.push(prediction(id, BEFORE, [0.8, 0.2]));
    input.afterPredictions.push(prediction(id, AFTER, i === 0 || i === 9 ? [0.2, 0.8] : [0.8, 0.2]));
  }
  const r = evaluateLearningOutcome(input).overall.retention.forgetting;
  assert.equal(r.beforeCorrect, 10); assert.equal(r.forgotten, 2); near(r.sampleRate, 0.2);
  near(r.familyMeanRate, 5 / 9); assert.equal(r.eligibleFamilyCount, 2);
  near(r.ci95!.lower, 1 / 9); near(r.ci95!.upper, 1);
  input.samples.push({ sampleId: 'always-wrong', familyId: 'no-old-correct', language: 'zh', cohort: 'retention', label: 0 });
  input.beforePredictions.push(prediction('always-wrong', BEFORE, [0.2, 0.8]));
  input.afterPredictions.push(prediction('always-wrong', AFTER, [0.8, 0.2]));
  const withNoDenominator = evaluateLearningOutcome(input).overall.retention.forgetting;
  assert.deepEqual(withNoDenominator, r);
});

test('zero retention-correct denominator is null, not zero forgetting', () => {
  const input = fixture(), retentionIds = new Set(input.samples.filter(s => s.cohort === 'retention').map(s => s.sampleId));
  input.beforePredictions = input.beforePredictions.map(p => retentionIds.has(p.sampleId) ? prediction(p.sampleId, BEFORE, [0.2, 0.8]) : p);
  const result = evaluateLearningOutcome(input), f = result.overall.retention.forgetting;
  assert.equal(f.beforeCorrect, 0); assert.equal(f.forgotten, 0); assert.equal(f.sampleRate, null);
  assert.equal(f.familyMeanRate, null); assert.equal(f.ci95, null); assert.equal(f.eligibleFamilyCount, 0);
  assert.ok(f.insufficiencyReasons.includes('NO_BEFORE_CORRECT_SAMPLES'));
  assert.equal(result.numericRecommendation, 'INSUFFICIENT_EVIDENCE');
  assert.equal(result.overall.checks.at(-1)!.pointRelation, null);
});

test('empty cohorts and missing languages retain every null metric and insufficient relation', () => {
  for (const cohort of ['heldout', 'retention'] as const) {
    const result = evaluateLearningOutcome(select(fixture(), s => s.language === 'zh' && s.cohort !== cohort));
    const empty = result.overall[cohort];
    assert.equal(empty.sampleCount, 0); assert.equal(empty.familyCount, 0);
    assert.deepEqual(empty.before, { nll: null, brier: null, ece: null, accuracy: null });
    assert.deepEqual(empty.after, empty.before);
    for (const metric of Object.values(empty.familyPaired)) assert.deepEqual(metric, { before: null, after: null, change: null, ci95: null });
    assert.equal(result.byLanguage.en.numericRecommendation, 'INSUFFICIENT_EVIDENCE');
    assert.equal(result.byLanguage.ja.numericRecommendation, 'INSUFFICIENT_EVIDENCE');
    assert.equal(result.numericRecommendation, 'INSUFFICIENT_EVIDENCE');
  }
  rejects({ ...fixture(), samples: [] }, 'LO_ROSTER');
});

test('the explicit minimum governs both paired metrics and eligible forgetting families', () => {
  const input = fixture(); input.policy = { ...POLICY, minimumSamplesPerCohort: 3, minimumFamiliesPerCohort: 3 };
  const result = evaluateLearningOutcome(input);
  assert.equal(result.overall.heldout.evidence, 'SUFFICIENT');
  assert.equal(result.byLanguage.zh.heldout.evidence, 'INSUFFICIENT_EVIDENCE');
  assert.equal(result.byLanguage.zh.retention.forgetting.ci95, null);
  assert.equal(result.numericRecommendation, 'INSUFFICIENT_EVIDENCE');
});

test('inclusive CI thresholds and an interval crossing the threshold have distinct relations', () => {
  const input = fixture(), first = evaluateLearningOutcome(input);
  input.policy = { ...POLICY, minimumNllGain: first.overall.checks[0]!.ci95!.lower,
    maximumRetentionNllIncrease: 0, maximumRetentionBrierIncrease: 0, maximumRetentionEceIncrease: 0,
    maximumRetentionAccuracyDrop: 0, maximumForgettingRate: 0 };
  assert.equal(evaluateLearningOutcome(input).overall.checks[0]!.relation, 'SATISFIED');
  input.policy = { ...input.policy, minimumNllGain: first.overall.checks[0]!.ci95!.upper + 1e-10 };
  assert.equal(evaluateLearningOutcome(input).overall.checks[0]!.relation, 'VIOLATED');
  const mixed = fixture(); mixed.policy = { ...POLICY, minimumNllGain: 0.15 };
  const sampleById = new Map(mixed.samples.map(s => [s.sampleId, s]));
  mixed.afterPredictions = mixed.afterPredictions.map(p => {
    const sample = sampleById.get(p.sampleId)!;
    if (sample.cohort === 'retention') return p;
    const confidence = 0.6 * Math.exp(sample.sampleId.endsWith('0') ? 0.05 : 0.3);
    return prediction(p.sampleId, AFTER, [confidence, 1 - confidence]);
  });
  const check = evaluateLearningOutcome(mixed).byLanguage.zh.checks[0]!;
  assert.equal(check.pointRelation, 'SATISFIED'); assert.equal(check.relation, 'INCONCLUSIVE');
  assert.ok(check.ci95!.lower < check.threshold && check.ci95!.upper > check.threshold);
});

test('NLL floor, unnormalized multiclass Brier and ECE bin boundaries are explicit', () => {
  const input = select(fixture(), s => s.language === 'zh' && s.cohort === 'heldout');
  input.policy = { ...POLICY, nllEpsilon: 1e-3 };
  input.beforePredictions = input.samples.map(s => prediction(s.sampleId, BEFORE, [0, 1]));
  const r = evaluateLearningOutcome(input).overall.heldout;
  near(r.before.nll, Math.log(1000)); near(r.before.brier, 2); near(r.before.ece, 1); near(r.before.accuracy, 0);
  input.samples = input.samples.map((s, i) => ({ ...s, label: i }));
  input.beforePredictions = input.samples.map((s, i) => prediction(s.sampleId, BEFORE, i === 0 ? [0.5, 0.25, 0.25] : [0.49, 0.48, 0.03]));
  input.afterPredictions = input.beforePredictions.map(p => ({ ...p, checkpointDigest: AFTER.checkpointDigest }));
  near(evaluateLearningOutcome(input).overall.heldout.before.ece, 0.495);
});

test('ECE uses direct decimal bin boundaries and distinguishes adjacent representable confidences', () => {
  // Binary64 spacing in [0.25, 0.5) is 2^-54; these offsets give the immediate neighbors.
  const boundary = 29 / 100, ulp = 2 ** -54;
  assert.equal(0.29, boundary);
  for (const [confidence, below] of [
    [0.29, false], [29 / 100, false], [boundary - ulp, true], [boundary + ulp, false],
  ] as const) {
    const input = select(fixture(), s => s.language === 'zh' && s.cohort === 'heldout');
    input.policy = { ...POLICY, eceBins: 100 };
    input.samples = input.samples.map((s, i) => ({ ...s, label: i }));
    input.beforePredictions = input.samples.map((s, i) => prediction(s.sampleId, BEFORE,
      i === 0 ? [confidence, 0.28, 0.25, 0.18] : [0.285, 0.28, 0.25, 0.185]));
    // Move the wrong answer to the boundary to distinguish membership on both sides.
    input.afterPredictions = input.samples.map((s, i) => prediction(s.sampleId, AFTER,
      i === 0 ? [confidence, 0.28, 0.25, 0.18] : [boundary, 0.28, 0.25, 0.18]));
    const result = evaluateLearningOutcome(input);
    const expectedBefore = below ? 0.2125 : 0.4975, expectedAfter = below ? 0.5 : 0.21;
    const expectedChange = expectedAfter - expectedBefore;
    for (const scope of [result.overall, result.byLanguage.zh]) {
      const report = scope.heldout, paired = report.familyPaired.ece;
      near(report.before.ece, expectedBefore); near(report.after.ece, expectedAfter);
      near(paired.before, expectedBefore); near(paired.after, expectedAfter); near(paired.change, expectedChange);
      // AA, AB/BA, BB yield changes 0, expectedChange, 0.005 respectively.
      near(paired.ci95!.lower, below ? 0 : expectedChange);
      near(paired.ci95!.upper, below ? expectedChange : 0.005);
      const check = scope.checks.find(c => c.cohort === 'heldout' && c.metric === 'eceIncrease')!;
      near(check.observed, expectedChange);
      assert.equal(check.pointRelation, below ? 'VIOLATED' : 'SATISFIED');
      assert.equal(check.relation, below ? 'INCONCLUSIVE' : 'SATISFIED');
    }
  }
});

test('permutations are deterministic and evaluation does not freeze or mutate input', () => {
  const input = fixture(), before = structuredClone(input);
  const result = evaluateLearningOutcome(input);
  assert.deepEqual(input, before); assert.equal(Object.isFrozen(input), false); assert.equal(Object.isFrozen(input.policy), false);
  assert.ok(Object.isFrozen(result)); assert.ok(Object.isFrozen(result.byLanguage.zh.retention.forgetting));
  const permuted = structuredClone(input);
  permuted.samples.reverse(); permuted.beforePredictions.reverse();
  permuted.afterPredictions = [...permuted.afterPredictions.slice(5), ...permuted.afterPredictions.slice(0, 5)];
  assert.deepEqual(evaluateLearningOutcome(permuted), result);
  input.policy = { ...input.policy, minimumNllGain: 0.9 };
  input.beforeCheckpoint = { ...input.beforeCheckpoint, checkpointDigest: digest(100) };
  assert.equal(result.policy.minimumNllGain, 0.1); assert.equal(result.beforeCheckpoint.checkpointDigest, BEFORE.checkpointDigest);
});

test('roster/prediction join rejects missing, extra, unknown and duplicate IDs on both sides', () => {
  for (const side of ['beforePredictions', 'afterPredictions'] as const) {
    const missing = fixture(); missing[side].pop(); rejects(missing, 'LO_PREDICTIONS');
    const extra = fixture(); extra[side].push({ ...extra[side][0]!, sampleId: 'extra' }); rejects(extra, 'LO_PREDICTIONS');
    const unknown = fixture(); unknown[side][0] = { ...unknown[side][0]!, sampleId: 'unknown' }; rejects(unknown, 'LO_PREDICTIONS');
    const duplicate = fixture(); duplicate[side][0] = duplicate[side][1]!; rejects(duplicate, 'LO_PREDICTIONS');
    const empty = fixture(); empty[side] = []; rejects(empty, 'LO_PREDICTIONS');
  }
  const duplicate = fixture(); duplicate.samples[0] = duplicate.samples[1]!; rejects(duplicate, 'LO_ROSTER');
  const trainingDuplicate = fixture(); trainingDuplicate.trainingFamilyIds.push('train-family'); rejects(trainingDuplicate, 'LO_ROSTER');
  const invalidId = fixture(); invalidId.samples[0] = { ...invalidId.samples[0]!, familyId: '' }; rejects(invalidId, 'LO_ROSTER');
  const badLanguage = fixture(); badLanguage.samples[0] = { ...badLanguage.samples[0]!, language: 'fr' as 'zh' }; rejects(badLanguage, 'LO_ROSTER');
  const badCohort = fixture(); badCohort.samples[0] = { ...badCohort.samples[0]!, cohort: 'train' as 'heldout' }; rejects(badCohort, 'LO_ROSTER');
});

test('all probability vectors, dimensions, labels and deterministic argmax choices are checked', () => {
  for (const probabilities of [[NaN, 1], [Infinity, 0], [-0.1, 1.1], [1.1, -0.1], [0.4, 0.4], [], [1], [0.6, 0.3, 0.1]]) {
    const input = fixture(); input.beforePredictions[0] = { ...input.beforePredictions[0]!, probabilities };
    rejects(input, 'LO_PROBABILITIES');
  }
  const crossDimension = fixture();
  crossDimension.afterPredictions = crossDimension.samples.map(s => prediction(s.sampleId, AFTER, [0.6, 0.3, 0.1]));
  rejects(crossDimension, 'LO_PROBABILITIES');
  for (const label of [-1, 0.5, 2, NaN, Infinity]) {
    const input = fixture(); input.samples[0] = { ...input.samples[0]!, label }; rejects(input, 'LO_ROSTER');
  }
  for (const choice of [-1, 0.5, 1, 2, NaN, Infinity]) {
    const input = fixture(); input.beforePredictions[0] = { ...input.beforePredictions[0]!, choice }; rejects(input, 'LO_CHOICE');
  }
  const tie = fixture(); tie.beforePredictions[0] = { ...tie.beforePredictions[0]!, probabilities: [0.5, 0.5], choice: 1 };
  rejects(tie, 'LO_CHOICE');
  tie.beforePredictions[0] = { ...tie.beforePredictions[0]!, choice: 0 };
  assert.doesNotThrow(() => evaluateLearningOutcome(tie));
});

test('checkpoints cannot be swapped, mixed, malformed or detached from the parent version', () => {
  const swapped = fixture(); [swapped.beforePredictions, swapped.afterPredictions] = [swapped.afterPredictions, swapped.beforePredictions];
  rejects(swapped, 'LO_CHECKPOINT');
  const mixed = fixture(); mixed.afterPredictions[1] = { ...mixed.afterPredictions[1]!, checkpointDigest: BEFORE.checkpointDigest };
  rejects(mixed, 'LO_CHECKPOINT');
  const parent = fixture(); parent.afterCheckpoint = { ...AFTER, parentVersionDigest: digest(99) }; rejects(parent, 'LO_CHECKPOINT');
  const reused = fixture(); reused.afterCheckpoint = { ...AFTER, checkpointDigest: BEFORE.checkpointDigest }; rejects(reused, 'LO_CHECKPOINT');
  const malformed = fixture(); malformed.beforeCheckpoint = { ...BEFORE, weightsDigest: 'unknown' }; rejects(malformed, 'LO_CHECKPOINT');
});
test('every policy field is required, numeric and finite; extra misspelled policy fields are refused', () => {
  for (const key of Object.keys(POLICY)) {
    const missing: Record<string, unknown> = { ...POLICY }; delete missing[key];
    rejects({ ...fixture(), policy: missing }, 'LO_POLICY');
    for (const invalid of [undefined, null, NaN, Infinity, -Infinity, '0']) {
      rejects({ ...fixture(), policy: { ...POLICY, [key]: invalid } }, 'LO_POLICY');
    }
  }
  rejects({ ...fixture(), policy: { ...POLICY, minimumNLLGain: 0.1 } }, 'LO_POLICY');
  rejects({ ...fixture(), policy: null }, 'LO_POLICY');
  rejects({ ...fixture(), policy: undefined }, 'LO_POLICY');
});

test('policy bounds reject zero gain, fractional counts, out-of-range thresholds and excess work', () => {
  const cases: [keyof LearningOutcomePolicy, number[]][] = [
    ['nllEpsilon', [0, 1e-16, 0.01]], ['eceBins', [0, 0.5, 101]],
    ['bootstrapIterations', [99, 100.5, 10_001]], ['bootstrapSeed', [-1, 0.5, 0x100000000]],
    ['minimumSamplesPerCohort', [1, 2.5, 10_001]], ['minimumFamiliesPerCohort', [1, 2.5, 1_001]],
    ['minimumNllGain', [-1, 0, 100]], ['maximumRetentionNllIncrease', [-1, 100]],
    ['maximumHeldoutBrierIncrease', [-0.01, 2.01]], ['maximumRetentionBrierIncrease', [-0.01, 2.01]],
    ['maximumHeldoutEceIncrease', [-0.01, 1.01]], ['maximumRetentionEceIncrease', [-0.01, 1.01]],
    ['maximumHeldoutAccuracyDrop', [-0.01, 1.01]], ['maximumRetentionAccuracyDrop', [-0.01, 1.01]],
    ['maximumForgettingRate', [-0.01, 1.01]],
  ];
  for (const [key, values] of cases) for (const value of values) {
    rejects({ ...fixture(), policy: { ...POLICY, [key]: value } }, 'LO_POLICY');
  }
  rejects({ ...fixture(), policy: { ...POLICY, minimumFamiliesPerCohort: 3 } }, 'LO_POLICY');
  rejects({ ...fixture(), policy: { ...POLICY, eceBins: 100, bootstrapIterations: 10_000 } }, 'LO_LIMIT');
  const upperSeed = fixture(); upperSeed.policy = { ...POLICY, bootstrapSeed: 0xffffffff };
  assert.equal(evaluateLearningOutcome(upperSeed).numericRecommendation, 'FAVORABLE');
});

test('roster, family and class caps prevent unbounded numeric work', () => {
  const input = fixture();
  rejects({ ...input, samples: Array(10_001).fill(input.samples[0]) }, 'LO_ROSTER');
  rejects({ ...input, trainingFamilyIds: Array(1_001).fill('train') }, 'LO_ROSTER');
  rejects({ ...input, samples: Array.from({ length: 1_001 }, (_, i) => ({
    sampleId: `sample-${i}`, familyId: `family-${i}`, language: 'zh', cohort: 'heldout', label: 0,
  })) }, 'LO_LIMIT');
  input.beforePredictions[0] = { ...input.beforePredictions[0]!, probabilities: Array(129).fill(1 / 129) };
  rejects(input, 'LO_PROBABILITIES');
  input.beforePredictions[0] = { ...input.beforePredictions[0]!, probabilities: Array<number>(2) };
  rejects(input, 'LO_PROBABILITIES');
});
