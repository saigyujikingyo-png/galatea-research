/** Query-level relevance calibration. Numerical advice only: a relevant memory is
 * not a verified fact, and this module neither retrieves nor grants access. */
export const MEMORY_CONFIDENCE_SCHEMA = 'memory-confidence-query-v1';
export const MEMORY_CONFIDENCE_SIGNALS = Object.freeze([
  'supportScore', 'margin', 'disagreement', 'coverage', 'sourceFreshness',
] as const);
export type MemoryConfidenceLanguage = 'zh' | 'en' | 'ja';
export type MemoryConfidenceScope = 'full-2000' | 'full-10000' | 'native-4';
export type MemoryConfidenceObservation = Readonly<{
  scope: MemoryConfidenceScope;
  supportScore: number | null; margin: number | null; disagreement: number | null;
  coverage: number | null; sourceFreshness: number | null; hasEligibleHit: boolean;
}>;
/** Structural subset of Q's MemoryHybridResult; no dependency on its mutable index. */
export type MemoryRankForConfidence = Readonly<{
  status: 'accepted' | 'rejected'; calibrated: boolean; topScore: number | null; scoreGap: number | null;
  hits: readonly unknown[]; ranked: readonly Readonly<{ lexicalScore: number; denseScore: number }>[];
}>;
export type MemoryConfidenceExample = Readonly<{
  familyId: string; language: MemoryConfidenceLanguage;
  observation: MemoryConfidenceObservation; relevant: 0 | 1 | null;
}>;
export type MemoryConfidenceFitOptions = Readonly<{ scope: MemoryConfidenceScope; iterations: number; learningRate: number; l2: number }>;
export type MemoryConfidenceModel = Readonly<{
  schema: typeof MEMORY_CONFIDENCE_SCHEMA; scope: MemoryConfidenceScope; centers: readonly number[]; coefficients: readonly number[] | null;
  trainingFamilies: readonly string[]; labeledRows: number; unknownLabels: number;
}>;
export type MemorySupportLoss = Readonly<{ unsupported: number; abstain: number }>;
export type MemoryConfidenceAssessment = Readonly<{
  semantics: 'ESTIMATED_TOP_RELEVANCE_NOT_FACTUAL_TRUTH'; pTopRelevant: number | null;
  entropyBits: number | null; terminalAction: 'answer' | 'unknown'; expectedSupportLoss: number;
  knownSignals: number; unknownSignals: readonly (typeof MEMORY_CONFIDENCE_SIGNALS[number])[];
}>;
const finite = (x: unknown): x is number => typeof x === 'number' && Number.isFinite(x);
const unit = (x: unknown): x is number => finite(x) && x >= 0 && x <= 1;
function requireValue(condition: unknown, code: string): asserts condition {
  if (!condition) throw new Error('MEMORY_CONFIDENCE_' + code);
}
function checkedObservation(input: MemoryConfidenceObservation): void {
  requireValue(input && ['full-2000', 'full-10000', 'native-4'].includes(input.scope)
    && typeof input.hasEligibleHit === 'boolean', 'OBSERVATION');
  for (const key of MEMORY_CONFIDENCE_SIGNALS) requireValue(input[key] === null || unit(input[key]), 'SIGNAL');
}
function checkedLoss(loss: MemorySupportLoss): void {
  requireValue(loss && finite(loss.unsupported) && loss.unsupported > 0 && loss.unsupported <= 1e6
    && finite(loss.abstain) && loss.abstain > 0 && loss.abstain < loss.unsupported, 'LOSS');
}
function checkedExample(row: MemoryConfidenceExample): void {
  requireValue(row && typeof row.familyId === 'string' && row.familyId.length > 0 && row.familyId.length <= 256
    && ['zh', 'en', 'ja'].includes(row.language) && [0, 1, null].includes(row.relevant), 'EXAMPLE');
  checkedObservation(row.observation);
}
const sigmoid = (x: number) => x >= 0 ? 1 / (1 + Math.exp(-x)) : Math.exp(x) / (1 + Math.exp(x));
const dot = (a: readonly number[], b: readonly number[]) => a.reduce((sum, value, i) => sum + value * b[i]!, 0);

/** Q's QUALIFIED threshold policy does not certify probability calibration. Only
 * its hybrid score is a bounded support feature; BM25/cosine are never relabeled.
 * Disagreement describes strict ordering pairs within the returned pool only. */
export function memorySignalsFromRank(rank: MemoryRankForConfidence, context: Readonly<{
  mode: 'lexical' | 'dense' | 'hybrid'; scope: MemoryConfidenceScope; candidateCount: number;
  coverage: number | null; sourceFreshness: number | null;
}>): MemoryConfidenceObservation {
  requireValue(rank && ['accepted', 'rejected'].includes(rank.status) && typeof rank.calibrated === 'boolean'
    && Array.isArray(rank.hits) && Array.isArray(rank.ranked) && rank.ranked.length <= 100
    && rank.hits.length <= rank.ranked.length, 'RANK');
  requireValue(['lexical', 'dense', 'hybrid'].includes(context.mode)
    && Number.isSafeInteger(context.candidateCount) && context.candidateCount >= rank.ranked.length
    && context.candidateCount <= ({ 'full-2000': 2000, 'full-10000': 10_000, 'native-4': 4 }[context.scope] ?? -1), 'RANK_CONTEXT');
  let comparable = 0, reversed = 0;
  for (let i = 0; i < rank.ranked.length; i++) {
    const a = rank.ranked[i]!;
    requireValue(finite(a.lexicalScore) && finite(a.denseScore), 'RANK_SCORE');
    for (let j = 0; j < i; j++) {
      const b = rank.ranked[j]!, lexical = Math.sign(a.lexicalScore - b.lexicalScore), dense = Math.sign(a.denseScore - b.denseScore);
      if (lexical !== 0 && dense !== 0) { comparable++; if (lexical !== dense) reversed++; }
    }
  }
  const hybrid = context.mode === 'hybrid' && rank.calibrated && rank.ranked.length > 0;
  const observation = Object.freeze({ scope: context.scope, supportScore: hybrid ? rank.topScore : null,
    margin: hybrid && context.candidateCount > 1 ? rank.scoreGap : null,
    disagreement: comparable ? reversed / comparable : null, coverage: context.coverage,
    sourceFreshness: context.sourceFreshness, hasEligibleHit: rank.status === 'accepted' && rank.hits.length > 0 });
  checkedObservation(observation); return observation;
}

/** Shared numerical encoding for the effort model. A missing centered value is
 * accompanied by its own indicator; it is never an observed zero. No label or ID is read. */
export function encodeMemoryConfidenceObservation(observation: MemoryConfidenceObservation, centers: readonly number[]): readonly number[] {
  checkedObservation(observation);
  requireValue(centers.length === 5 && centers.every(unit), 'CENTERS');
  return Object.freeze([1, ...MEMORY_CONFIDENCE_SIGNALS.map((key, i) => observation[key] === null ? 0 : observation[key]! - centers[i]!),
    ...MEMORY_CONFIDENCE_SIGNALS.map(key => observation[key] === null ? 1 : 0), observation.hasEligibleHit ? 1 : 0]);
}

/** Fits on query-level labels, without rebalancing positive/negative classes.
 * The caller supplies independent development families or out-of-fold Q scores. */
export function fitMemoryConfidence(examples: readonly MemoryConfidenceExample[], options: MemoryConfidenceFitOptions): MemoryConfidenceModel {
  requireValue(Array.isArray(examples) && examples.length <= 4096, 'ROW_LIMIT');
  requireValue(Number.isSafeInteger(options.iterations) && options.iterations >= 1 && options.iterations <= 2000
    && finite(options.learningRate) && options.learningRate > 0 && options.learningRate <= 1
    && finite(options.l2) && options.l2 >= 0 && options.l2 <= 10, 'FIT_OPTIONS');
  requireValue(['full-2000', 'full-10000', 'native-4'].includes(options.scope), 'SCOPE');
  examples.forEach(row => { checkedExample(row); requireValue(row.observation.scope === options.scope, 'SCOPE_MISMATCH'); });
  const labeled = examples.filter(row => row.relevant !== null);
  const centers = Object.freeze(MEMORY_CONFIDENCE_SIGNALS.map(key => {
    const values = labeled.flatMap(row => row.observation[key] === null ? [] : [row.observation[key]!]);
    return values.length ? values.reduce((sum, value) => sum + value, 0) / values.length : 0.5;
  }));
  let coefficients: number[] | null = null;
  if (labeled.length) {
    const rows = labeled.map(row => ({ x: encodeMemoryConfidenceObservation(row.observation, centers), y: row.relevant! }));
    const meanSquaredNorm = rows.reduce((sum, row) => sum + dot(row.x, row.x), 0) / rows.length;
    // The logistic Hessian is bounded by 0.25 * mean(x x^T) + l2 * I.
    const stepSize = Math.min(options.learningRate, 1 / (0.25 * meanSquaredNorm + options.l2));
    coefficients = Array<number>(12).fill(0);
    const positives = rows.reduce((sum, row) => sum + row.y, 0), prior = (positives + 0.5) / (rows.length + 1);
    coefficients[0] = Math.log(prior / (1 - prior));
    for (let step = 0; step < options.iterations; step++) {
      const gradient = Array<number>(12).fill(0);
      for (const row of rows) {
        const error = sigmoid(dot(coefficients, row.x)) - row.y;
        for (let i = 0; i < gradient.length; i++) gradient[i]! += error * row.x[i]! / rows.length;
      }
      coefficients = coefficients.map((weight, i) => Math.max(-8, Math.min(8,
        weight - stepSize * (gradient[i]! + (i === 0 ? 0 : options.l2 * weight)))));
    }
    Object.freeze(coefficients);
  }
  return Object.freeze({ schema: MEMORY_CONFIDENCE_SCHEMA, scope: options.scope, centers, coefficients,
    trainingFamilies: Object.freeze([...new Set(examples.map(row => row.familyId))].sort()),
    labeledRows: labeled.length, unknownLabels: examples.length - labeled.length });
}

export function assessMemoryConfidence(model: MemoryConfidenceModel, observation: MemoryConfidenceObservation,
  loss: MemorySupportLoss): MemoryConfidenceAssessment {
  checkedLoss(loss);
  requireValue(model?.schema === MEMORY_CONFIDENCE_SCHEMA && (model.coefficients === null
    || (model.coefficients.length === 12 && model.coefficients.every(x => finite(x) && Math.abs(x) <= 8))), 'MODEL');
  const encoded = encodeMemoryConfidenceObservation(observation, model.centers);
  requireValue(observation.scope === model.scope, 'SCOPE_MISMATCH');
  const unknownSignals = Object.freeze(MEMORY_CONFIDENCE_SIGNALS.filter(key => observation[key] === null));
  const knownSignals = 5 - unknownSignals.length;
  const p = knownSignals && model.coefficients !== null ? sigmoid(dot(model.coefficients, encoded)) : null;
  const answerLoss = p === null ? null : (1 - p) * loss.unsupported;
  const answer = observation.hasEligibleHit && answerLoss !== null && answerLoss < loss.abstain;
  const entropyBits = p === null ? null : (p === 0 || p === 1 ? 0 : -p * Math.log2(p) - (1 - p) * Math.log2(1 - p));
  return Object.freeze({ semantics: 'ESTIMATED_TOP_RELEVANCE_NOT_FACTUAL_TRUTH', pTopRelevant: p, entropyBits,
    terminalAction: answer ? 'answer' : 'unknown', expectedSupportLoss: answer ? answerLoss! : loss.abstain,
    knownSignals, unknownSignals });
}

/** Development scoring only. Labels remain outside the prediction API. Brier
 * comparisons share the same scored rows; abstention loss also includes missing predictions. */
export function evaluateMemoryConfidence(model: MemoryConfidenceModel, examples: readonly MemoryConfidenceExample[],
  loss: MemorySupportLoss, fixedThreshold = 0.8) {
  requireValue(Array.isArray(examples) && examples.length <= 4096 && unit(fixedThreshold), 'EVALUATION');
  checkedLoss(loss);
  const trained = new Set(model.trainingFamilies);
  for (const row of examples) {
    checkedExample(row); requireValue(row.observation.scope === model.scope, 'SCOPE_MISMATCH');
    requireValue(!trained.has(row.familyId), 'FAMILY_LEAKAGE');
  }
  const summarize = (rows: readonly MemoryConfidenceExample[]) => {
    let known = 0, scored = 0, brier = 0, alwaysBrier = 0, rawBrier = 0, candidateRawBrier = 0, rawScored = 0;
    let candidateLoss = 0, alwaysLoss = 0, thresholdLoss = 0, answered = 0, unsupportedAnswers = 0;
    for (const row of rows) {
      if (row.relevant === null) continue;
      known++;
      const assessment = assessMemoryConfidence(model, row.observation, loss), p = assessment.pTopRelevant;
      if (p !== null) { scored++; brier += (p - row.relevant) ** 2; alwaysBrier += (1 - row.relevant) ** 2; }
      if (p !== null && row.observation.supportScore !== null) {
        rawScored++; rawBrier += (row.observation.supportScore - row.relevant) ** 2; candidateRawBrier += (p - row.relevant) ** 2;
      }
      const actual = (answer: boolean) => answer ? (1 - row.relevant!) * loss.unsupported : loss.abstain;
      candidateLoss += actual(assessment.terminalAction === 'answer'); alwaysLoss += actual(true);
      thresholdLoss += actual(row.observation.hasEligibleHit && row.observation.supportScore !== null
        && row.observation.supportScore >= fixedThreshold);
      if (assessment.terminalAction === 'answer') { answered++; if (row.relevant === 0) unsupportedAnswers++; }
    }
    return Object.freeze({ rows: rows.length, knownLabels: known, unknownLabels: rows.length - known, scored,
      brier: scored ? brier / scored : null, alwaysAnswerBrierOnScoredRows: scored ? alwaysBrier / scored : null,
      rawScoreBrier: rawScored ? rawBrier / rawScored : null,
      candidateBrierOnRawRows: rawScored ? candidateRawBrier / rawScored : null, rawScored,
      answerCoverage: known ? answered / known : null,
      unsupportedAnswerRate: answered ? unsupportedAnswers / answered : null,
      meanSupportLoss: known ? candidateLoss / known : null, alwaysAnswerLoss: known ? alwaysLoss / known : null,
      fixedThresholdLoss: known ? thresholdLoss / known : null });
  };
  return Object.freeze({ all: summarize(examples), languages: Object.freeze({
    zh: summarize(examples.filter(row => row.language === 'zh')), en: summarize(examples.filter(row => row.language === 'en')),
    ja: summarize(examples.filter(row => row.language === 'ja')) }),
    families: Object.freeze([...new Set(examples.map(row => row.familyId))].sort().map(familyId =>
      Object.freeze({ familyId, ...summarize(examples.filter(row => row.familyId === familyId)) }))) });
}
