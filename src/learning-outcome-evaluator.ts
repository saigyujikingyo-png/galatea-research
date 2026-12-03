import type { SyntheticCheckpoint } from './train-adapter-lifecycle.ts';

export type LearningOutcomeCheckpoint = Readonly<Pick<SyntheticCheckpoint,
  'checkpointDigest' | 'versionDigest' | 'parentVersionDigest' | 'weightsDigest'>>;
export type LearningOutcomeLanguage = 'zh' | 'en' | 'ja';
export type LearningOutcomeCohortName = 'heldout' | 'retention';
export type LearningOutcomeMetric = 'nll' | 'brier' | 'ece' | 'accuracy';
export type LearningOutcomeSample = Readonly<{
  sampleId: string; familyId: string; language: LearningOutcomeLanguage;
  cohort: LearningOutcomeCohortName; label: number;
}>;
export type LearningOutcomePrediction = Readonly<{
  sampleId: string; checkpointDigest: string; probabilities: readonly number[]; choice: number;
}>;
/** All values must be frozen by the caller before observing candidate predictions. No defaults. */
export type LearningOutcomePolicy = Readonly<{
  nllEpsilon: number; eceBins: number; bootstrapIterations: number; bootstrapSeed: number;
  minimumSamplesPerCohort: number; minimumFamiliesPerCohort: number;
  minimumNllGain: number;
  maximumHeldoutBrierIncrease: number; maximumHeldoutEceIncrease: number; maximumHeldoutAccuracyDrop: number;
  maximumRetentionNllIncrease: number; maximumRetentionBrierIncrease: number;
  maximumRetentionEceIncrease: number; maximumRetentionAccuracyDrop: number; maximumForgettingRate: number;
}>;
export type LearningOutcomeInput = Readonly<{
  beforeCheckpoint: LearningOutcomeCheckpoint; afterCheckpoint: LearningOutcomeCheckpoint;
  trainingFamilyIds: readonly string[]; samples: readonly LearningOutcomeSample[];
  beforePredictions: readonly LearningOutcomePrediction[]; afterPredictions: readonly LearningOutcomePrediction[];
  policy: LearningOutcomePolicy;
}>;
export type LearningOutcomeInterval = Readonly<{ lower: number; upper: number }>;
export type LearningOutcomeEvidence = 'SUFFICIENT' | 'INSUFFICIENT_EVIDENCE';
export type LearningOutcomeRecommendation = 'FAVORABLE' | 'UNFAVORABLE' | 'INCONCLUSIVE' | 'INSUFFICIENT_EVIDENCE';
export type LearningOutcomeRelation = 'SATISFIED' | 'VIOLATED' | 'INCONCLUSIVE' | 'INSUFFICIENT_EVIDENCE';
export type LearningOutcomeMetrics = Readonly<Record<LearningOutcomeMetric, number | null>>;
export type LearningOutcomePairedMetric = Readonly<{
  before: number | null; after: number | null; change: number | null;
  /** Marginal, approximate 95% percentile interval for after minus before. */
  ci95: LearningOutcomeInterval | null;
}>;
export type LearningOutcomeForgetting = Readonly<{
  beforeCorrect: number; forgotten: number; sampleRate: number | null;
  eligibleFamilyCount: number; familyMeanRate: number | null; ci95: LearningOutcomeInterval | null;
  evidence: LearningOutcomeEvidence; insufficiencyReasons: readonly string[];
}>;
export type LearningOutcomeCohort = Readonly<{
  sampleCount: number; familyCount: number; evidence: LearningOutcomeEvidence;
  insufficiencyReasons: readonly string[];
  /** Descriptive sample-weighted metrics, including ordinary pooled confidence ECE. */
  before: LearningOutcomeMetrics; after: LearningOutcomeMetrics;
  /** Each family has equal total weight; ECE pools these weights before taking absolute values. */
  familyPaired: Readonly<Record<LearningOutcomeMetric, LearningOutcomePairedMetric>>;
}>;
export type LearningOutcomeCheck = Readonly<{
  cohort: LearningOutcomeCohortName;
  metric: 'nllGain' | 'nllIncrease' | 'brierIncrease' | 'eceIncrease' | 'accuracyDrop' | 'forgettingRate';
  operator: '>=' | '<='; threshold: number; observed: number | null;
  ci95: LearningOutcomeInterval | null;
  pointRelation: 'SATISFIED' | 'VIOLATED' | null; relation: LearningOutcomeRelation;
}>;
export type LearningOutcomeScope = Readonly<{
  heldout: LearningOutcomeCohort;
  retention: LearningOutcomeCohort & Readonly<{ forgetting: LearningOutcomeForgetting }>;
  checks: readonly LearningOutcomeCheck[]; numericRecommendation: LearningOutcomeRecommendation;
}>;
export type LearningOutcomeEvaluation = Readonly<{
  method: 'TR_EVAL_NUMERIC_V1'; classCount: number; sampleCount: number;
  beforeCheckpoint: LearningOutcomeCheckpoint; afterCheckpoint: LearningOutcomeCheckpoint;
  policy: LearningOutcomePolicy; overall: LearningOutcomeScope;
  byLanguage: Readonly<Record<LearningOutcomeLanguage, LearningOutcomeScope>>;
  /** A numeric comparison only: never permission, activation, authentication or a formal quality verdict. */
  numericRecommendation: LearningOutcomeRecommendation;
}>;

export class LearningOutcomeInputError extends Error {
  readonly code: string;
  constructor(code: string) { super(code); this.name = 'LearningOutcomeInputError'; this.code = code; }
}
function fail(code: string): never { throw new LearningOutcomeInputError(code); }
const MAX_SAMPLES = 10_000, MAX_FAMILIES = 1_000, MAX_CLASSES = 128;
const PROBABILITY_SUM_TOLERANCE = 1e-8, MAX_BOOTSTRAP_WORK = 20_000_000;
const METRICS: readonly LearningOutcomeMetric[] = ['nll', 'brier', 'ece', 'accuracy'];
const LANGUAGES: readonly LearningOutcomeLanguage[] = ['zh', 'en', 'ja'];
const POLICY_KEYS: readonly (keyof LearningOutcomePolicy)[] = [
  'nllEpsilon', 'eceBins', 'bootstrapIterations', 'bootstrapSeed',
  'minimumSamplesPerCohort', 'minimumFamiliesPerCohort', 'minimumNllGain',
  'maximumHeldoutBrierIncrease', 'maximumHeldoutEceIncrease', 'maximumHeldoutAccuracyDrop',
  'maximumRetentionNllIncrease', 'maximumRetentionBrierIncrease', 'maximumRetentionEceIncrease',
  'maximumRetentionAccuracyDrop', 'maximumForgettingRate',
];
function object(value: unknown, code: string): Record<string, unknown> {
  if (value === null || typeof value !== 'object' || Array.isArray(value)) fail(code);
  return value as Record<string, unknown>;
}
function identifier(value: unknown, code: string): string {
  if (typeof value !== 'string' || value.length === 0 || value.length > 256 ||
      value.trim() !== value || /[\u0000-\u001f\u007f]/.test(value)) fail(code);
  return value;
}
function hash(value: unknown): string {
  if (typeof value !== 'string' || !/^[0-9a-f]{64}$/.test(value)) fail('LO_CHECKPOINT');
  return value;
}
function finite(value: unknown, lower: number, upper: number, code: string, integer = false): number {
  if (typeof value !== 'number' || !Number.isFinite(value) || value < lower || value > upper ||
      (integer && !Number.isInteger(value))) fail(code);
  return value;
}
function array(value: unknown, maximum: number, code: string): readonly unknown[] {
  if (!Array.isArray(value) || value.length > maximum) fail(code);
  return value;
}
function checkpoint(value: unknown): LearningOutcomeCheckpoint {
  const v = object(value, 'LO_CHECKPOINT');
  return { checkpointDigest: hash(v.checkpointDigest), versionDigest: hash(v.versionDigest),
    parentVersionDigest: hash(v.parentVersionDigest), weightsDigest: hash(v.weightsDigest) };
}
function policy(value: unknown): LearningOutcomePolicy {
  const v = object(value, 'LO_POLICY');
  if (Object.keys(v).length !== POLICY_KEYS.length || POLICY_KEYS.some(k => !Object.hasOwn(v, k))) fail('LO_POLICY');
  const result = {} as Record<keyof LearningOutcomePolicy, number>;
  for (const key of POLICY_KEYS) result[key] = finite(v[key], 0, Number.MAX_SAFE_INTEGER, 'LO_POLICY');
  finite(result.nllEpsilon, 1e-15, 1e-3, 'LO_POLICY');
  finite(result.eceBins, 1, 100, 'LO_POLICY', true);
  finite(result.bootstrapIterations, 100, 10_000, 'LO_POLICY', true);
  finite(result.bootstrapSeed, 0, 0xffffffff, 'LO_POLICY', true);
  finite(result.minimumSamplesPerCohort, 2, MAX_SAMPLES, 'LO_POLICY', true);
  finite(result.minimumFamiliesPerCohort, 2, MAX_FAMILIES, 'LO_POLICY', true);
  if (result.minimumSamplesPerCohort < result.minimumFamiliesPerCohort || result.minimumNllGain <= 0) fail('LO_POLICY');
  finite(result.minimumNllGain, 0, -Math.log(result.nllEpsilon), 'LO_POLICY');
  finite(result.maximumRetentionNllIncrease, 0, -Math.log(result.nllEpsilon), 'LO_POLICY');
  for (const key of ['maximumHeldoutBrierIncrease', 'maximumRetentionBrierIncrease'] as const) {
    finite(result[key], 0, 2, 'LO_POLICY');
  }
  for (const key of ['maximumHeldoutEceIncrease', 'maximumHeldoutAccuracyDrop', 'maximumRetentionEceIncrease',
    'maximumRetentionAccuracyDrop', 'maximumForgettingRate'] as const) finite(result[key], 0, 1, 'LO_POLICY');
  return result;
}

type Row = LearningOutcomeSample & { before: readonly number[]; after: readonly number[]; beforeChoice: number; afterChoice: number };
type Scores = { nll: number; brier: number; accuracy: number; residuals: number[] };
type Family = { before: Scores; after: Scores; beforeCorrect: number; forgotten: number };
function emptyScores(bins: number): Scores { return { nll: 0, brier: 0, accuracy: 0, residuals: Array<number>(bins).fill(0) }; }
function scoreRow(probabilities: readonly number[], choice: number, label: number, p: LearningOutcomePolicy): Scores {
  const result = emptyScores(p.eceBins), confidence = probabilities[choice]!;
  result.nll = -Math.log(Math.max(p.nllEpsilon, probabilities[label]!));
  for (let k = 0; k < probabilities.length; k++) result.brier += (probabilities[k]! - (k === label ? 1 : 0)) ** 2;
  result.accuracy = choice === label ? 1 : 0;
  // [k/B, (k+1)/B), with 1 in the final bin. Exact ties choose the smallest class index.
  // Compare boundaries directly: multiplying confidence by B can round into the preceding bin.
  let bin = 0, upper = p.eceBins;
  while (bin + 1 < upper) {
    const boundary = Math.floor((bin + upper) / 2);
    if (confidence < boundary / p.eceBins) upper = boundary;
    else bin = boundary;
  }
  result.residuals[bin] = result.accuracy - confidence;
  return result;
}
function add(target: Scores, source: Scores, weight = 1): void {
  target.nll += weight * source.nll; target.brier += weight * source.brier; target.accuracy += weight * source.accuracy;
  for (let k = 0; k < target.residuals.length; k++) target.residuals[k]! += weight * source.residuals[k]!;
}
function values(scores: Scores, denominator: number): LearningOutcomeMetrics {
  if (denominator === 0) return { nll: null, brier: null, ece: null, accuracy: null };
  return { nll: scores.nll / denominator, brier: scores.brier / denominator,
    ece: scores.residuals.reduce((sum, v) => sum + Math.abs(v), 0) / denominator, accuracy: scores.accuracy / denominator };
}
function random(seed: number): () => number {
  let state = seed >>> 0;
  return () => {
    state = (state + 0x6d2b79f5) >>> 0;
    let n = Math.imul(state ^ (state >>> 15), state | 1);
    n ^= n + Math.imul(n ^ (n >>> 7), n | 61);
    return ((n ^ (n >>> 14)) >>> 0) / 0x100000000;
  };
}
function interval(draws: number[]): LearningOutcomeInterval {
  draws.sort((a, b) => a - b);
  const quantile = (q: number): number => {
    const position = (draws.length - 1) * q, low = Math.floor(position), fraction = position - low;
    return draws[low]! + fraction * (draws[Math.min(low + 1, draws.length - 1)]! - draws[low]!);
  };
  return { lower: quantile(0.025), upper: quantile(0.975) };
}
function reasons(samples: number, families: number, p: LearningOutcomePolicy): string[] {
  const result: string[] = [];
  if (samples < p.minimumSamplesPerCohort) result.push('TOO_FEW_SAMPLES');
  if (families < p.minimumFamiliesPerCohort) result.push('TOO_FEW_FAMILIES');
  return result;
}
function summarize(rows: readonly Row[], p: LearningOutcomePolicy): { report: LearningOutcomeCohort; families: readonly Family[] } {
  const pooledBefore = emptyScores(p.eceBins), pooledAfter = emptyScores(p.eceBins);
  const grouped = new Map<string, { count: number; family: Family }>();
  for (const row of rows) {
    const before = scoreRow(row.before, row.beforeChoice, row.label, p);
    const after = scoreRow(row.after, row.afterChoice, row.label, p);
    add(pooledBefore, before); add(pooledAfter, after);
    let group = grouped.get(row.familyId);
    if (!group) {
      group = { count: 0, family: { before: emptyScores(p.eceBins), after: emptyScores(p.eceBins), beforeCorrect: 0, forgotten: 0 } };
      grouped.set(row.familyId, group);
    }
    group.count++; add(group.family.before, before); add(group.family.after, after);
    if (row.beforeChoice === row.label) {
      group.family.beforeCorrect++;
      if (row.afterChoice !== row.label) group.family.forgotten++;
    }
  }
  const families = [...grouped.entries()].sort(([a], [b]) => a < b ? -1 : a > b ? 1 : 0).map(([, group]) => {
    const normalizedBefore = emptyScores(p.eceBins), normalizedAfter = emptyScores(p.eceBins);
    add(normalizedBefore, group.family.before, 1 / group.count); add(normalizedAfter, group.family.after, 1 / group.count);
    return { ...group.family, before: normalizedBefore, after: normalizedAfter };
  });
  const balancedBefore = emptyScores(p.eceBins), balancedAfter = emptyScores(p.eceBins);
  for (const family of families) { add(balancedBefore, family.before); add(balancedAfter, family.after); }
  const before = values(balancedBefore, families.length), after = values(balancedAfter, families.length);
  const insufficiencyReasons = reasons(rows.length, families.length, p);
  const evidence: LearningOutcomeEvidence = insufficiencyReasons.length === 0 ? 'SUFFICIENT' : 'INSUFFICIENT_EVIDENCE';
  const draws: Record<LearningOutcomeMetric, number[]> = { nll: [], brier: [], ece: [], accuracy: [] };
  if (evidence === 'SUFFICIENT') {
    // Restart the same frozen stream for each scope; these are marginal intervals, not a joint test.
    const next = random(p.bootstrapSeed);
    for (let replicate = 0; replicate < p.bootstrapIterations; replicate++) {
      const drawBefore = emptyScores(p.eceBins), drawAfter = emptyScores(p.eceBins);
      for (let i = 0; i < families.length; i++) {
        const family = families[Math.floor(next() * families.length)]!;
        add(drawBefore, family.before); add(drawAfter, family.after);
      }
      const b = values(drawBefore, families.length), a = values(drawAfter, families.length);
      for (const metric of METRICS) draws[metric].push(a[metric]! - b[metric]!);
    }
  }
  const paired = {} as Record<LearningOutcomeMetric, LearningOutcomePairedMetric>;
  for (const metric of METRICS) paired[metric] = { before: before[metric], after: after[metric],
    change: before[metric] === null ? null : after[metric]! - before[metric]!,
    ci95: evidence === 'SUFFICIENT' ? interval(draws[metric]) : null };
  return { report: { sampleCount: rows.length, familyCount: families.length, evidence, insufficiencyReasons,
    before: values(pooledBefore, rows.length), after: values(pooledAfter, rows.length), familyPaired: paired }, families };
}
function forgetting(families: readonly Family[], p: LearningOutcomePolicy): LearningOutcomeForgetting {
  const eligible = families.filter(f => f.beforeCorrect > 0);
  const beforeCorrect = families.reduce((sum, f) => sum + f.beforeCorrect, 0);
  const forgotten = families.reduce((sum, f) => sum + f.forgotten, 0);
  const rates = eligible.map(f => f.forgotten / f.beforeCorrect);
  const familyMeanRate = rates.length === 0 ? null : rates.reduce((sum, rate) => sum + rate, 0) / rates.length;
  const insufficiencyReasons = reasons(beforeCorrect, eligible.length, p);
  if (beforeCorrect === 0) insufficiencyReasons.push('NO_BEFORE_CORRECT_SAMPLES');
  const evidence: LearningOutcomeEvidence = insufficiencyReasons.length === 0 ? 'SUFFICIENT' : 'INSUFFICIENT_EVIDENCE';
  let ci95: LearningOutcomeInterval | null = null;
  if (evidence === 'SUFFICIENT') {
    const next = random(p.bootstrapSeed), draws: number[] = [];
    for (let replicate = 0; replicate < p.bootstrapIterations; replicate++) {
      let sum = 0;
      for (let i = 0; i < rates.length; i++) sum += rates[Math.floor(next() * rates.length)]!;
      draws.push(sum / rates.length);
    }
    ci95 = interval(draws);
  }
  return { beforeCorrect, forgotten, sampleRate: beforeCorrect === 0 ? null : forgotten / beforeCorrect,
    eligibleFamilyCount: eligible.length, familyMeanRate, ci95, evidence, insufficiencyReasons };
}
function check(cohort: LearningOutcomeCohortName, metric: LearningOutcomeCheck['metric'],
  operator: LearningOutcomeCheck['operator'], threshold: number, observed: number | null,
  ci95: LearningOutcomeInterval | null): LearningOutcomeCheck {
  const pointRelation = observed === null ? null :
    ((operator === '>=' ? observed >= threshold : observed <= threshold) ? 'SATISFIED' : 'VIOLATED');
  let relation: LearningOutcomeRelation = 'INSUFFICIENT_EVIDENCE';
  if (ci95 !== null) {
    if (operator === '>=') relation = ci95.lower >= threshold ? 'SATISFIED' : ci95.upper < threshold ? 'VIOLATED' : 'INCONCLUSIVE';
    else relation = ci95.upper <= threshold ? 'SATISFIED' : ci95.lower > threshold ? 'VIOLATED' : 'INCONCLUSIVE';
  }
  return { cohort, metric, operator, threshold, observed, ci95, pointRelation, relation };
}
function negateInterval(ci: LearningOutcomeInterval | null): LearningOutcomeInterval | null {
  return ci === null ? null : { lower: -ci.upper, upper: -ci.lower };
}
function pairedCheck(cohort: LearningOutcomeCohortName, metric: LearningOutcomeCheck['metric'],
  threshold: number, estimate: LearningOutcomePairedMetric, negate = false): LearningOutcomeCheck {
  return check(cohort, metric, metric === 'nllGain' ? '>=' : '<=', threshold,
    estimate.change === null ? null : (negate ? -estimate.change : estimate.change),
    negate ? negateInterval(estimate.ci95) : estimate.ci95);
}
function recommendation(relations: readonly LearningOutcomeRelation[]): LearningOutcomeRecommendation {
  if (relations.includes('INSUFFICIENT_EVIDENCE')) return 'INSUFFICIENT_EVIDENCE';
  if (relations.includes('VIOLATED')) return 'UNFAVORABLE';
  if (relations.includes('INCONCLUSIVE')) return 'INCONCLUSIVE';
  return 'FAVORABLE';
}
function scope(rows: readonly Row[], p: LearningOutcomePolicy): LearningOutcomeScope {
  const h = summarize(rows.filter(row => row.cohort === 'heldout'), p);
  const r = summarize(rows.filter(row => row.cohort === 'retention'), p);
  const f = forgetting(r.families, p), hp = h.report.familyPaired, rp = r.report.familyPaired;
  const checks: LearningOutcomeCheck[] = [
    pairedCheck('heldout', 'nllGain', p.minimumNllGain, hp.nll, true),
    pairedCheck('heldout', 'brierIncrease', p.maximumHeldoutBrierIncrease, hp.brier),
    pairedCheck('heldout', 'eceIncrease', p.maximumHeldoutEceIncrease, hp.ece),
    pairedCheck('heldout', 'accuracyDrop', p.maximumHeldoutAccuracyDrop, hp.accuracy, true),
    pairedCheck('retention', 'nllIncrease', p.maximumRetentionNllIncrease, rp.nll),
    pairedCheck('retention', 'brierIncrease', p.maximumRetentionBrierIncrease, rp.brier),
    pairedCheck('retention', 'eceIncrease', p.maximumRetentionEceIncrease, rp.ece),
    pairedCheck('retention', 'accuracyDrop', p.maximumRetentionAccuracyDrop, rp.accuracy, true),
    check('retention', 'forgettingRate', '<=', p.maximumForgettingRate, f.familyMeanRate, f.ci95),
  ];
  return { heldout: h.report, retention: { ...r.report, forgetting: f }, checks,
    numericRecommendation: recommendation(checks.map(c => c.relation)) };
}

function predictions(raw: unknown, expected: LearningOutcomeCheckpoint, samples: ReadonlyMap<string, LearningOutcomeSample>,
  expectedClasses: number | null): { byId: Map<string, { probabilities: readonly number[]; choice: number }>; classes: number } {
  const input = array(raw, MAX_SAMPLES, 'LO_PREDICTIONS');
  if (input.length !== samples.size) fail('LO_PREDICTIONS');
  const byId = new Map<string, { probabilities: readonly number[]; choice: number }>();
  let classes = expectedClasses;
  for (const item of input) {
    const value = object(item, 'LO_PREDICTIONS'), id = identifier(value.sampleId, 'LO_PREDICTIONS');
    if (!samples.has(id) || byId.has(id)) fail('LO_PREDICTIONS');
    if (hash(value.checkpointDigest) !== expected.checkpointDigest) fail('LO_CHECKPOINT');
    const rawProbabilities = array(value.probabilities, MAX_CLASSES, 'LO_PROBABILITIES');
    if (rawProbabilities.length < 2 || (classes !== null && rawProbabilities.length !== classes)) fail('LO_PROBABILITIES');
    classes = rawProbabilities.length;
    const probabilities: number[] = [];
    let sum = 0, argmax = 0;
    for (let k = 0; k < classes; k++) {
      const probability = finite(rawProbabilities[k], 0, 1, 'LO_PROBABILITIES');
      probabilities.push(probability); sum += probability;
      if (probability > probabilities[argmax]!) argmax = k;
    }
    if (Math.abs(sum - 1) > PROBABILITY_SUM_TOLERANCE) fail('LO_PROBABILITIES');
    const choice = finite(value.choice, 0, classes - 1, 'LO_CHOICE', true);
    if (choice !== argmax) fail('LO_CHOICE');
    if (samples.get(id)!.label >= classes) fail('LO_ROSTER');
    byId.set(id, { probabilities, choice });
  }
  return { byId, classes: classes! };
}
function freeze<T>(value: T): T {
  if (value !== null && typeof value === 'object') {
    for (const child of Object.values(value)) freeze(child);
    Object.freeze(value);
  }
  return value;
}

/** Pure numeric evaluation of a complete frozen roster and paired prediction arrays.
 * Digests are checked as identity declarations, not authenticated or recomputed from model weights.
 * Invalid input throws; valid but underpowered cohorts remain visible as INSUFFICIENT_EVIDENCE.
 */
export function evaluateLearningOutcome(input: LearningOutcomeInput): LearningOutcomeEvaluation {
  const raw = object(input, 'LO_INPUT'), p = policy(raw.policy);
  const beforeCheckpoint = checkpoint(raw.beforeCheckpoint), afterCheckpoint = checkpoint(raw.afterCheckpoint);
  if (afterCheckpoint.parentVersionDigest !== beforeCheckpoint.versionDigest ||
      afterCheckpoint.checkpointDigest === beforeCheckpoint.checkpointDigest) fail('LO_CHECKPOINT');
  const trainingFamilyIds = array(raw.trainingFamilyIds, MAX_FAMILIES, 'LO_ROSTER'), training = new Set<string>();
  for (const rawId of trainingFamilyIds) {
    const id = identifier(rawId, 'LO_ROSTER');
    if (training.has(id)) fail('LO_ROSTER');
    training.add(id);
  }
  const roster = array(raw.samples, MAX_SAMPLES, 'LO_ROSTER');
  if (roster.length === 0) fail('LO_ROSTER');
  const samples = new Map<string, LearningOutcomeSample>(), familyCohorts = new Map<string, LearningOutcomeCohortName>();
  for (const item of roster) {
    const value = object(item, 'LO_ROSTER'), sampleId = identifier(value.sampleId, 'LO_ROSTER');
    const familyId = identifier(value.familyId, 'LO_ROSTER');
    if (samples.has(sampleId)) fail('LO_ROSTER');
    if (!LANGUAGES.includes(value.language as LearningOutcomeLanguage) ||
      (value.cohort !== 'heldout' && value.cohort !== 'retention')) fail('LO_ROSTER');
    const cohort = value.cohort, language = value.language as LearningOutcomeLanguage;
    if (training.has(familyId) || (familyCohorts.has(familyId) && familyCohorts.get(familyId) !== cohort)) fail('LO_LEAKAGE');
    familyCohorts.set(familyId, cohort);
    const label = finite(value.label, 0, MAX_CLASSES - 1, 'LO_ROSTER', true);
    samples.set(sampleId, { sampleId, familyId, language, cohort, label });
  }
  if (familyCohorts.size > MAX_FAMILIES) fail('LO_LIMIT');
  // Bound all four scope reports, including nonlinear ECE resampling and forgetting resampling.
  let scopedFamilies = familyCohorts.size;
  for (const language of LANGUAGES) scopedFamilies += new Set([...samples.values()].filter(s => s.language === language).map(s => s.familyId)).size;
  if (p.bootstrapIterations * scopedFamilies * (2 * p.eceBins + 10) > MAX_BOOTSTRAP_WORK) fail('LO_LIMIT');
  const before = predictions(raw.beforePredictions, beforeCheckpoint, samples, null);
  const after = predictions(raw.afterPredictions, afterCheckpoint, samples, before.classes);
  const rows: Row[] = [...samples.values()].sort((a, b) => a.sampleId < b.sampleId ? -1 : a.sampleId > b.sampleId ? 1 : 0).map(sample => ({
    ...sample, before: before.byId.get(sample.sampleId)!.probabilities, after: after.byId.get(sample.sampleId)!.probabilities,
    beforeChoice: before.byId.get(sample.sampleId)!.choice, afterChoice: after.byId.get(sample.sampleId)!.choice,
  }));
  const overall = scope(rows, p), byLanguage = {} as Record<LearningOutcomeLanguage, LearningOutcomeScope>;
  for (const language of LANGUAGES) byLanguage[language] = scope(rows.filter(row => row.language === language), p);
  const allChecks = [overall, ...LANGUAGES.map(language => byLanguage[language])].flatMap(result => result.checks);
  return freeze({ method: 'TR_EVAL_NUMERIC_V1', classCount: before.classes, sampleCount: rows.length,
    beforeCheckpoint, afterCheckpoint, policy: p, overall, byLanguage,
    numericRecommendation: recommendation(allChecks.map(c => c.relation)) });
}
