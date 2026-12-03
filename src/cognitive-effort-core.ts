import { assessMemoryConfidence, encodeMemoryConfidenceObservation } from './memory-confidence-core.ts';
import type { MemoryConfidenceAssessment, MemoryConfidenceLanguage, MemoryConfidenceModel,
  MemoryConfidenceObservation, MemorySupportLoss } from './memory-confidence-core.ts';
import type { RawTextCallEffort, RawTextRequestRecipe } from './raw-text-http.ts';

/** A one-step computational proposal. It never reserves a budget or invokes a model. */
export type CognitiveEffortArm = Readonly<{
  id: string; action: 'reason' | 'recheck' | 'recall'; effort: 'low' | 'medium' | 'high';
  maxTokens: number; maxCalls: 0 | 1;
}>;
export type CognitiveActualCost = Readonly<{ calls: number | null; tokens: number | null; latencyMs: number | null }>;
export type CognitiveTerminalObservation = Readonly<{ decision: 'answer' | 'unknown'; relevant: 0 | 1 | null }>;
export type CognitiveEffortPair = Readonly<{
  pairId: string; familyId: string; language: MemoryConfidenceLanguage; armId: string;
  baselineSnapshotId: string; actionStartSnapshotId: string; observation: MemoryConfidenceObservation;
  afterObservation: MemoryConfidenceObservation | null;
  before: CognitiveTerminalObservation | null; after: CognitiveTerminalObservation | null;
  actualIncremental: CognitiveActualCost;
}>;
export type CognitiveEffortFitOptions = Readonly<{
  loss: MemorySupportLoss; iterations: number; learningRate: number; l2: number;
}>;
type Response = Readonly<{ coefficients: readonly number[]; scale: number }>;
type ArmModel = Readonly<{
  arm: CognitiveEffortArm; gain: Response | null; costs: Readonly<Record<keyof CognitiveActualCost, Response | null>>;
  pairs: number; identifiedPairs: number; costCounts: Readonly<Record<keyof CognitiveActualCost, number>>;
}>;
export type CognitiveEffortModel = Readonly<{
  version: 'cognitive-effort-paired-v1'; confidence: MemoryConfidenceModel; loss: MemorySupportLoss;
  arms: readonly ArmModel[]; trainingFamilies: readonly string[];
}>;
export type CognitiveEffortBudget = Readonly<{
  /** Remaining calls after the original owner accounts for reservations. */
  callsRemaining: number | null; perCallTokenCap: number;
  /** Explicit native absence of a call quota. Bare null remains unknown. */
  callQuota?: 'UNLIMITED';
  /** This optional quota is for output tokens, like maxTokens. Absence of an
   * output-token quota differs from an existing quota whose balance is unknown. */
  outputTokenQuota: Readonly<{ status: 'not-tracked' | 'unknown' } | { status: 'known'; remaining: number }>;
}>;
export type CognitiveEffortCostWeights = Readonly<{ calls: number; tokens: number; latencyMs: number }>;
type Alternative = Readonly<{
  armId: string; status: 'ELIGIBLE' | 'NOT_IDENTIFIED' | 'COST_UNKNOWN' | 'BUDGET_UNKNOWN' | 'CAP_EXCEEDED';
  estimatedGain: number | null; estimatedIncremental: CognitiveActualCost; netValue: number | null;
  pairs: number; identifiedPairs: number;
}>;
export type CognitiveEffortProposal = Readonly<{
  semantics: 'ONE_STEP_NUMERICAL_PROPOSAL_NOT_ADMISSION'; baseline: MemoryConfidenceAssessment;
  action: 'answer' | 'unknown' | CognitiveEffortArm['action']; selectedArmId: string | null;
  effort: CognitiveEffortArm['effort'] | null; maxTokens: number; maxCalls: 0 | 1;
  estimatedGain: number | null; netValue: number | null; estimatedIncremental: CognitiveActualCost | null;
  alternatives: readonly Alternative[];
}>;
const KEYS = ['calls', 'tokens', 'latencyMs'] as const;
const finite = (x: unknown): x is number => typeof x === 'number' && Number.isFinite(x);
const nonnegative = (x: unknown): x is number => finite(x) && x >= 0 && x <= Number.MAX_SAFE_INTEGER;
const label = (x: unknown): x is string => typeof x === 'string' && x.length > 0 && x.length <= 256;
function requireValue(condition: unknown, code: string): asserts condition {
  if (!condition) throw new Error('COGNITIVE_EFFORT_' + code);
}
function checkedArm(arm: CognitiveEffortArm): void {
  requireValue(arm && label(arm.id) && ['reason', 'recheck', 'recall'].includes(arm.action)
    && ['low', 'medium', 'high'].includes(arm.effort) && [0, 1].includes(arm.maxCalls)
    && Number.isSafeInteger(arm.maxTokens) && arm.maxTokens >= 0 && arm.maxTokens <= 1_000_000
    && (arm.maxCalls === 0 ? arm.maxTokens === 0 && arm.action !== 'reason' : arm.maxTokens > 0), 'ARM');
}
function terminalLoss(terminal: CognitiveTerminalObservation | null, loss: MemorySupportLoss): number | null {
  if (terminal === null) return null; // An unknown execution is not an explicit abstention.
  requireValue(terminal && ['answer', 'unknown'].includes(terminal.decision) && [0, 1, null].includes(terminal.relevant), 'OUTCOME');
  return terminal.decision === 'unknown' ? loss.abstain : terminal.relevant === null ? null : (1 - terminal.relevant) * loss.unsupported;
}
function features(model: MemoryConfidenceModel, observation: MemoryConfidenceObservation, loss: MemorySupportLoss): readonly number[] {
  const state = assessMemoryConfidence(model, observation, loss);
  return [...encodeMemoryConfidenceObservation(observation, model.centers), state.entropyBits ?? 0,
    state.entropyBits === null ? 1 : 0, state.expectedSupportLoss / loss.unsupported,
    state.pTopRelevant ?? 0.5, state.terminalAction === 'answer' ? 1 : 0];
}
const dot = (a: readonly number[], b: readonly number[]) => a.reduce((sum, value, i) => sum + value * b[i]!, 0);
function fitResponse(rows: readonly Readonly<{ x: readonly number[]; y: number }>[], scale: number,
  options: CognitiveEffortFitOptions): Response | null {
  if (!rows.length) return null;
  const meanSquaredNorm = rows.reduce((sum, row) => sum + dot(row.x, row.x), 0) / rows.length;
  const stepSize = Math.min(options.learningRate, 1 / (2 * meanSquaredNorm + options.l2));
  let coefficients = Array<number>(17).fill(0);
  coefficients[0] = rows.reduce((sum, row) => sum + row.y / scale, 0) / rows.length;
  for (let iteration = 0; iteration < options.iterations; iteration++) {
    const gradient = Array<number>(17).fill(0);
    for (const row of rows) {
      const error = dot(coefficients, row.x) - row.y / scale;
      for (let i = 0; i < gradient.length; i++) gradient[i]! += 2 * error * row.x[i]! / rows.length;
    }
    coefficients = coefficients.map((weight, i) => Math.max(-8, Math.min(8,
      weight - stepSize * (gradient[i]! + (i === 0 ? 0 : options.l2 * weight)))));
  }
  return Object.freeze({ coefficients: Object.freeze(coefficients), scale });
}
function response(model: Response | null, x: readonly number[], signed: boolean): number | null {
  if (model === null) return null;
  return Math.max(signed ? -model.scale : 0, Math.min(model.scale, dot(model.coefficients, x) * model.scale));
}

/** Fits paired terminal-loss reductions, not absolute action success rates. Each
 * pair starts from the same declared snapshot and uses this frozen stop policy.
 * Identifiers check grouping only; they never enter a numerical feature. */
export function fitCognitiveEffort(confidence: MemoryConfidenceModel, arms: readonly CognitiveEffortArm[],
  pairs: readonly CognitiveEffortPair[], options: CognitiveEffortFitOptions): CognitiveEffortModel {
  requireValue(Array.isArray(arms) && arms.length <= 32 && Array.isArray(pairs) && pairs.length <= 8192, 'LIMIT');
  requireValue(Number.isSafeInteger(options.iterations) && options.iterations >= 1 && options.iterations <= 2000
    && finite(options.learningRate) && options.learningRate > 0 && options.learningRate <= 0.05
    && finite(options.l2) && options.l2 >= 0 && options.l2 <= 10, 'FIT_OPTIONS');
  const copiedConfidence: MemoryConfidenceModel = Object.freeze({ ...confidence,
    centers: Object.freeze([...confidence.centers]), coefficients: confidence.coefficients === null ? null : Object.freeze([...confidence.coefficients]),
    trainingFamilies: Object.freeze([...confidence.trainingFamilies]) });
  const loss = Object.freeze({ unsupported: options.loss.unsupported, abstain: options.loss.abstain });
  // Validate the fitted calibration/loss even when there are no history rows.
  assessMemoryConfidence(copiedConfidence, { scope: copiedConfidence.scope, supportScore: null, margin: null, disagreement: null,
    coverage: null, sourceFreshness: null, hasEligibleHit: false }, loss);
  const armIds = new Set<string>();
  for (const arm of arms) { checkedArm(arm); requireValue(!armIds.has(arm.id), 'DUPLICATE_ARM'); armIds.add(arm.id); }
  const trainingFamilies = new Set(confidence.trainingFamilies), signatures = new Map<string, string>(), seen = new Set<string>();
  const prepared = pairs.map(pair => {
    requireValue(pair && label(pair.pairId) && label(pair.familyId) && ['zh', 'en', 'ja'].includes(pair.language)
      && armIds.has(pair.armId) && label(pair.baselineSnapshotId) && pair.baselineSnapshotId === pair.actionStartSnapshotId, 'PAIR');
    requireValue(!trainingFamilies.has(pair.familyId), 'CONFIDENCE_FAMILY_LEAKAGE');
    const key = JSON.stringify([pair.pairId, pair.armId]); requireValue(!seen.has(key), 'DUPLICATE_PAIR_ARM'); seen.add(key);
    const x = features(copiedConfidence, pair.observation, loss), baseline = assessMemoryConfidence(copiedConfidence, pair.observation, loss);
    if (pair.before !== null) requireValue(pair.before.decision === baseline.terminalAction, 'STOP_POLICY_MISMATCH');
    const before = terminalLoss(pair.before, loss), after = terminalLoss(pair.after, loss);
    if (pair.after !== null) {
      requireValue(pair.afterObservation !== null, 'MISSING_POST_OBSERVATION');
      requireValue(pair.after.decision === assessMemoryConfidence(copiedConfidence, pair.afterObservation, loss).terminalAction,
        'POST_STOP_POLICY_MISMATCH');
    }
    const signature = JSON.stringify([pair.familyId, pair.language, pair.baselineSnapshotId, x, pair.before]);
    requireValue(!signatures.has(pair.pairId) || signatures.get(pair.pairId) === signature, 'PAIR_STATE_MISMATCH');
    signatures.set(pair.pairId, signature);
    for (const key of KEYS) requireValue(pair.actualIncremental[key] === null || nonnegative(pair.actualIncremental[key]), 'ACTUAL_COST');
    if (pair.actualIncremental.calls !== null) requireValue(Number.isSafeInteger(pair.actualIncremental.calls), 'ACTUAL_CALLS');
    const arm = arms.find(arm => arm.id === pair.armId)!;
    if (pair.actualIncremental.calls !== null) requireValue(pair.actualIncremental.calls <= arm.maxCalls, 'HISTORY_CALL_CAP_MISMATCH');
    if (pair.actualIncremental.tokens !== null) requireValue(Number.isSafeInteger(pair.actualIncremental.tokens), 'ACTUAL_TOKENS');
    return { pair, x, gain: before === null || after === null ? null : before - after };
  });
  const models = arms.map(arm => {
    const rows = prepared.filter(row => row.pair.armId === arm.id), knownGain = rows.filter(row => row.gain !== null);
    const costs = {} as Record<keyof CognitiveActualCost, Response | null>, costCounts = {} as Record<keyof CognitiveActualCost, number>;
    for (const key of KEYS) {
      const known = rows.filter(row => row.pair.actualIncremental[key] !== null);
      costCounts[key] = known.length;
      const scale = Math.max(1, ...known.map(row => row.pair.actualIncremental[key]!));
      costs[key] = fitResponse(known.map(row => ({ x: row.x, y: row.pair.actualIncremental[key]! })), scale, options);
    }
    return Object.freeze({ arm: Object.freeze({ id: arm.id, action: arm.action, effort: arm.effort, maxTokens: arm.maxTokens, maxCalls: arm.maxCalls }),
      gain: fitResponse(knownGain.map(row => ({ x: row.x, y: row.gain! })), loss.unsupported, options),
      costs: Object.freeze(costs), costCounts: Object.freeze(costCounts), pairs: rows.length, identifiedPairs: knownGain.length });
  });
  return Object.freeze({ version: 'cognitive-effort-paired-v1', confidence: copiedConfidence, loss,
    arms: Object.freeze(models), trainingFamilies: Object.freeze([...new Set(pairs.map(pair => pair.familyId))].sort()) });
}

/** Maximizes predicted paired loss reduction minus incremental observed-cost
 * models. Unknown outcomes/costs remain unknown. Feasibility uses the arm's hard
 * cap, never its mean predicted token use; no cap is silently resized. */
export function chooseCognitiveEffort(model: CognitiveEffortModel, observation: MemoryConfidenceObservation,
  budget: CognitiveEffortBudget, costWeights: CognitiveEffortCostWeights): CognitiveEffortProposal {
  requireValue(model?.version === 'cognitive-effort-paired-v1' && Array.isArray(model.arms) && model.arms.length <= 32, 'MODEL');
  requireValue(budget && (budget.callsRemaining === null || (Number.isSafeInteger(budget.callsRemaining) && budget.callsRemaining >= 0))
    && Number.isSafeInteger(budget.perCallTokenCap) && budget.perCallTokenCap >= 0
    && budget.perCallTokenCap <= 1_000_000
    && (budget.callQuota === undefined || (budget.callQuota === 'UNLIMITED' && budget.callsRemaining === null)), 'BUDGET');
  const quota = budget.outputTokenQuota;
  requireValue(quota && ['known', 'unknown', 'not-tracked'].includes(quota.status)
    && (quota.status !== 'known' || (Number.isSafeInteger(quota.remaining) && quota.remaining >= 0)), 'TOKEN_QUOTA');
  for (const key of KEYS) requireValue(finite(costWeights[key]) && costWeights[key] >= 0 && costWeights[key] <= 1e6, 'COST_WEIGHT');
  const baseline = assessMemoryConfidence(model.confidence, observation, model.loss), x = features(model.confidence, observation, model.loss);
  const alternatives: Alternative[] = [];
  let best: { arm: CognitiveEffortArm; alternative: Alternative } | null = null;
  for (const candidate of model.arms) {
    const arm = candidate.arm; checkedArm(arm);
    for (const fitted of [candidate.gain, ...KEYS.map(key => candidate.costs[key])]) {
      requireValue(fitted === null || (fitted.coefficients.length === 17 && fitted.coefficients.every((value: unknown) => finite(value) && Math.abs(value) <= 8)
        && finite(fitted.scale) && fitted.scale > 0), 'RESPONSE_MODEL');
    }
    const gain = response(candidate.gain, x, true);
    const estimatedGain = gain === null ? null : Math.max(baseline.expectedSupportLoss - model.loss.unsupported,
      Math.min(baseline.expectedSupportLoss, gain));
    const estimatedIncremental = Object.freeze({ calls: response(candidate.costs.calls, x, false),
      tokens: response(candidate.costs.tokens, x, false), latencyMs: response(candidate.costs.latencyMs, x, false) });
    let status: Alternative['status'] = 'ELIGIBLE';
    if (!candidate.pairs || candidate.identifiedPairs !== candidate.pairs || gain === null) status = 'NOT_IDENTIFIED';
    else if (KEYS.some(key => costWeights[key] > 0 && (estimatedIncremental[key] === null || candidate.costCounts[key] !== candidate.pairs))) status = 'COST_UNKNOWN';
    else if ((arm.maxCalls > 0 && budget.callsRemaining === null && budget.callQuota !== 'UNLIMITED') || (arm.maxTokens > 0 && quota.status === 'unknown')) status = 'BUDGET_UNKNOWN';
    else if ((budget.callsRemaining !== null && arm.maxCalls > budget.callsRemaining) || arm.maxTokens > budget.perCallTokenCap
      || (quota.status === 'known' && arm.maxTokens > quota.remaining)) status = 'CAP_EXCEEDED';
    let expectedCost = 0;
    for (const key of KEYS) if (costWeights[key] > 0 && estimatedIncremental[key] !== null) expectedCost += costWeights[key] * estimatedIncremental[key]!;
    const netValue = status === 'ELIGIBLE' ? estimatedGain! - expectedCost : null;
    const alternative: Alternative = Object.freeze({ armId: arm.id, status, estimatedGain, estimatedIncremental,
      netValue, pairs: candidate.pairs, identifiedPairs: candidate.identifiedPairs });
    alternatives.push(alternative);
    if (netValue !== null && netValue > 0 && (best === null || netValue > best.alternative.netValue!
      || (netValue === best.alternative.netValue && (arm.maxCalls < best.arm.maxCalls
        || (arm.maxCalls === best.arm.maxCalls && (arm.maxTokens < best.arm.maxTokens
          || (arm.maxTokens === best.arm.maxTokens && arm.id < best.arm.id))))))) best = { arm, alternative };
  }
  return Object.freeze({ semantics: 'ONE_STEP_NUMERICAL_PROPOSAL_NOT_ADMISSION', baseline,
    action: best?.arm.action ?? baseline.terminalAction, selectedArmId: best?.arm.id ?? null,
    effort: best?.arm.effort ?? null, maxTokens: best?.arm.maxTokens ?? 0, maxCalls: best?.arm.maxCalls ?? 0,
    estimatedGain: best?.alternative.estimatedGain ?? null, netValue: best?.alternative.netValue ?? null,
    estimatedIncremental: best?.alternative.estimatedIncremental ?? null, alternatives: Object.freeze(alternatives) });
}

/** A different intervention from incremental-v1: choose the recipe of the ONE current request.
 * Baseline and candidate each execute once from the same declared pre-cycle snapshot. */
export type CurrentRawEffortBaseline = Readonly<{
  model: string; maxTokens: number; requestRecipe: RawTextRequestRecipe | null;
}>;
export type CurrentRawEffortArm = RawTextCallEffort & Readonly<{ id: string }>;
export type CurrentRawEffortMeasurement = Readonly<{
  /** Frozen task loss of the actual V4 outcome, not retrieval confidence or cap reduction. */
  loss: number | null;
  /** tokens means reported output usage, never the requested maxTokens. */
  actual: CognitiveActualCost;
}>;
export type CurrentRawEffortPair = Readonly<{
  pairId: string; familyId: string; language: MemoryConfidenceLanguage; armId: string;
  baselineSnapshotId: string; actionStartSnapshotId: string; observation: MemoryConfidenceObservation;
  baseline: CurrentRawEffortMeasurement; candidate: CurrentRawEffortMeasurement;
}>;
type CurrentRawArmModel = Readonly<{
  arm: CurrentRawEffortArm; gain: Response | null;
  costDifference: Readonly<Record<keyof CognitiveActualCost, Response | null>>;
  pairs: number; identifiedPairs: number; costCounts: Readonly<Record<keyof CognitiveActualCost, number>>;
}>;
export type CurrentRawEffortModel = Readonly<{
  version: 'cognitive-current-raw-paired-v1'; confidence: MemoryConfidenceModel; loss: MemorySupportLoss;
  baseline: CurrentRawEffortBaseline; arms: readonly CurrentRawArmModel[]; trainingFamilies: readonly string[];
}>;
export type CurrentRawEffortProposal = Readonly<{
  semantics: 'CURRENT_RAW_RECIPE_SELECTION_NOT_ADMISSION'; baseline: CurrentRawEffortBaseline;
  selectedArmId: string | null; request: RawTextCallEffort | null;
  estimatedGain: number | null; estimatedCostDifference: CognitiveActualCost | null; netValue: number | null;
  alternatives: readonly Readonly<{ armId: string;
    status: 'ELIGIBLE' | 'NOT_IDENTIFIED' | 'COST_UNKNOWN' | 'CURRENT_CALL_UNAVAILABLE';
    estimatedGain: number | null; estimatedCostDifference: CognitiveActualCost; netValue: number | null;
  }>[];
}>;
const thinkingRank = { off: 0, medium: 1, high: 2 } as const;
function currentBaseline(value: CurrentRawEffortBaseline): CurrentRawEffortBaseline {
  requireValue(value && label(value.model) && Number.isSafeInteger(value.maxTokens)
    && value.maxTokens >= 1 && value.maxTokens <= 4096, 'CURRENT_BASELINE');
  const recipe = value.requestRecipe;
  if (recipe !== null) requireValue(recipe && recipe.kind === 'nemotron-3.5-vllm-text-v1'
    && ['off', 'medium', 'high'].includes(recipe.thinking) && finite(recipe.temperature)
    && recipe.temperature >= 0 && recipe.temperature <= 2 && finite(recipe.topP) && recipe.topP > 0 && recipe.topP <= 1, 'CURRENT_RECIPE');
  return Object.freeze({ model: value.model, maxTokens: value.maxTokens, requestRecipe: recipe === null ? null
    : Object.freeze({ kind: recipe.kind, thinking: recipe.thinking, temperature: recipe.temperature, topP: recipe.topP }) });
}
function currentArm(arm: CurrentRawEffortArm, baseline: CurrentRawEffortBaseline): CurrentRawEffortArm {
  requireValue(arm && label(arm.id) && Object.keys(arm).every(key => ['id', 'maxTokens', 'thinking'].includes(key))
    && Number.isSafeInteger(arm.maxTokens) && arm.maxTokens >= 1 && arm.maxTokens <= baseline.maxTokens, 'CURRENT_ARM');
  if (Object.hasOwn(arm, 'thinking')) requireValue(arm.thinking !== undefined && baseline.requestRecipe !== null
    && ['off', 'medium', 'high'].includes(arm.thinking)
    && thinkingRank[arm.thinking] <= thinkingRank[baseline.requestRecipe.thinking], 'CURRENT_ARM_RECIPE');
  requireValue(arm.maxTokens < baseline.maxTokens || (arm.thinking !== undefined
    && arm.thinking !== baseline.requestRecipe?.thinking), 'CURRENT_ARM_IS_BASELINE');
  return Object.freeze({ id: arm.id, maxTokens: arm.maxTokens,
    ...(arm.thinking === undefined ? {} : { thinking: arm.thinking }) });
}
function checkResponse(value: Response | null): void {
  requireValue(value === null || (Array.isArray(value.coefficients) && value.coefficients.length === 17
    && value.coefficients.every(item => finite(item) && Math.abs(item) <= 8)
    && finite(value.scale) && value.scale > 0 && value.scale <= Number.MAX_SAFE_INTEGER), 'CURRENT_RESPONSE');
}
export function validateCurrentRawEffortModel(model: CurrentRawEffortModel): void {
  requireValue(model?.version === 'cognitive-current-raw-paired-v1' && Array.isArray(model.arms)
    && model.arms.length <= 32, 'CURRENT_MODEL');
  const baseline = currentBaseline(model.baseline), ids = new Set<string>();
  assessMemoryConfidence(model.confidence, { scope: model.confidence.scope, supportScore: null, margin: null,
    disagreement: null, coverage: null, sourceFreshness: null, hasEligibleHit: false }, model.loss);
  for (const row of model.arms) {
    const arm = currentArm(row.arm, baseline);
    requireValue(!ids.has(arm.id), 'DUPLICATE_ARM'); ids.add(arm.id);
    requireValue(Number.isSafeInteger(row.pairs) && row.pairs >= 0 && row.pairs <= 8192
      && Number.isSafeInteger(row.identifiedPairs) && row.identifiedPairs >= 0 && row.identifiedPairs <= row.pairs, 'CURRENT_COUNTS');
    checkResponse(row.gain);
    for (const key of KEYS) {
      checkResponse(row.costDifference[key]);
      requireValue(Number.isSafeInteger(row.costCounts[key]) && row.costCounts[key] >= 0
        && row.costCounts[key] <= row.pairs, 'CURRENT_COUNTS');
    }
  }
}
export function fitCurrentRawEffort(confidence: MemoryConfidenceModel, baselineInput: CurrentRawEffortBaseline,
  arms: readonly CurrentRawEffortArm[], pairs: readonly CurrentRawEffortPair[], options: CognitiveEffortFitOptions): CurrentRawEffortModel {
  requireValue(Array.isArray(arms) && arms.length <= 32 && Array.isArray(pairs) && pairs.length <= 8192, 'LIMIT');
  requireValue(Number.isSafeInteger(options.iterations) && options.iterations >= 1 && options.iterations <= 2000
    && finite(options.learningRate) && options.learningRate > 0 && options.learningRate <= .05
    && finite(options.l2) && options.l2 >= 0 && options.l2 <= 10, 'FIT_OPTIONS');
  const baseline = currentBaseline(baselineInput), loss = Object.freeze({ ...options.loss });
  const copiedConfidence: MemoryConfidenceModel = Object.freeze({ ...confidence, centers: Object.freeze([...confidence.centers]),
    coefficients: confidence.coefficients === null ? null : Object.freeze([...confidence.coefficients]),
    trainingFamilies: Object.freeze([...confidence.trainingFamilies]) });
  assessMemoryConfidence(copiedConfidence, { scope: copiedConfidence.scope, supportScore: null, margin: null,
    disagreement: null, coverage: null, sourceFreshness: null, hasEligibleHit: false }, loss);
  const copiedArms = arms.map(arm => currentArm(arm, baseline)), ids = new Set(copiedArms.map(arm => arm.id));
  requireValue(ids.size === arms.length, 'DUPLICATE_ARM');
  const signatures = new Map<string, string>(), seen = new Set<string>();
  const measurement = (value: CurrentRawEffortMeasurement): void => {
    requireValue(value && (value.loss === null || (finite(value.loss) && value.loss >= 0 && value.loss <= loss.unsupported)), 'CURRENT_LOSS');
    for (const key of KEYS) requireValue(value.actual[key] === null || nonnegative(value.actual[key]), 'ACTUAL_COST');
    requireValue(value.actual.calls === null || value.actual.calls === 0 || value.actual.calls === 1, 'CURRENT_CALLS');
    requireValue(value.actual.tokens === null || Number.isSafeInteger(value.actual.tokens), 'ACTUAL_TOKENS');
    requireValue(value.loss === null || value.actual.calls === 1, 'CURRENT_LOSS_WITHOUT_POST');
  };
  const prepared = pairs.map(pair => {
    requireValue(pair && label(pair.pairId) && label(pair.familyId) && ['zh', 'en', 'ja'].includes(pair.language)
      && ids.has(pair.armId) && label(pair.baselineSnapshotId)
      && pair.baselineSnapshotId === pair.actionStartSnapshotId, 'PAIR');
    requireValue(!copiedConfidence.trainingFamilies.includes(pair.familyId), 'CONFIDENCE_FAMILY_LEAKAGE');
    const key = JSON.stringify([pair.pairId, pair.armId]); requireValue(!seen.has(key), 'DUPLICATE_PAIR_ARM'); seen.add(key);
    measurement(pair.baseline); measurement(pair.candidate);
    const x = features(copiedConfidence, pair.observation, loss);
    const signature = JSON.stringify([pair.familyId, pair.language, pair.baselineSnapshotId, x, pair.baseline]);
    requireValue(!signatures.has(pair.pairId) || signatures.get(pair.pairId) === signature, 'PAIR_STATE_MISMATCH');
    signatures.set(pair.pairId, signature);
    const difference = Object.fromEntries(KEYS.map(cost => [cost,
      pair.baseline.actual[cost] === null || pair.candidate.actual[cost] === null ? null
        : pair.candidate.actual[cost]! - pair.baseline.actual[cost]!])) as CognitiveActualCost;
    return { pair, x, gain: pair.baseline.loss === null || pair.candidate.loss === null ? null
      : pair.baseline.loss - pair.candidate.loss, difference };
  });
  const models = copiedArms.map(arm => {
    const rows = prepared.filter(row => row.pair.armId === arm.id), identified = rows.filter(row => row.gain !== null);
    const costs = {} as Record<keyof CognitiveActualCost, Response | null>, counts = {} as Record<keyof CognitiveActualCost, number>;
    for (const key of KEYS) {
      const known = rows.filter(row => row.difference[key] !== null); counts[key] = known.length;
      // Signed differences preserve real savings, rather than clipping them to zero.
      costs[key] = fitResponse(known.map(row => ({ x: row.x, y: row.difference[key]! })),
        Math.max(1, ...known.map(row => Math.abs(row.difference[key]!))), options);
    }
    return Object.freeze({ arm, gain: fitResponse(identified.map(row => ({ x: row.x, y: row.gain! })), loss.unsupported, options),
      costDifference: Object.freeze(costs), costCounts: Object.freeze(counts), pairs: rows.length, identifiedPairs: identified.length });
  });
  const model: CurrentRawEffortModel = Object.freeze({ version: 'cognitive-current-raw-paired-v1', confidence: copiedConfidence,
    loss, baseline, arms: Object.freeze(models), trainingFamilies: Object.freeze([...new Set(pairs.map(pair => pair.familyId))].sort()) });
  validateCurrentRawEffortModel(model); return model;
}
/** No arm resizing, additional call or admission. Baseline wins ties and all unidentified cases. */
export function chooseCurrentRawEffort(model: CurrentRawEffortModel, observation: MemoryConfidenceObservation,
  budget: Readonly<{ currentCallAvailable: boolean | null; perCallTokenCap: number }>, weights: CognitiveEffortCostWeights): CurrentRawEffortProposal {
  validateCurrentRawEffortModel(model);
  requireValue(budget && [true, false, null].includes(budget.currentCallAvailable)
    && budget.perCallTokenCap === model.baseline.maxTokens, 'CURRENT_BASELINE_CAP_MISMATCH');
  for (const key of KEYS) requireValue(finite(weights[key]) && weights[key] >= 0 && weights[key] <= 1e6, 'COST_WEIGHT');
  const x = features(model.confidence, observation, model.loss);
  const alternatives: Array<CurrentRawEffortProposal['alternatives'][number]> = [];
  let best: { arm: CurrentRawEffortArm; value: CurrentRawEffortProposal['alternatives'][number] } | null = null;
  for (const row of model.arms) {
    const gain = response(row.gain, x, true);
    const difference: CognitiveActualCost = Object.freeze({ calls: response(row.costDifference.calls, x, true),
      tokens: response(row.costDifference.tokens, x, true), latencyMs: response(row.costDifference.latencyMs, x, true) });
    let status: CurrentRawEffortProposal['alternatives'][number]['status'] = 'ELIGIBLE';
    if (!row.pairs || row.identifiedPairs !== row.pairs || gain === null) status = 'NOT_IDENTIFIED';
    else if (KEYS.some(key => weights[key] > 0 && (difference[key] === null || row.costCounts[key] !== row.pairs))) status = 'COST_UNKNOWN';
    else if (budget.currentCallAvailable !== true) status = 'CURRENT_CALL_UNAVAILABLE';
    const cost = status === 'ELIGIBLE'
      ? KEYS.reduce((sum, key) => sum + (weights[key] === 0 ? 0 : weights[key] * difference[key]!), 0) : null;
    const netValue = cost === null ? null : gain! - cost;
    const value = Object.freeze({ armId: row.arm.id, status, estimatedGain: gain, estimatedCostDifference: difference, netValue });
    alternatives.push(value);
    if (netValue !== null && netValue > 0 && (best === null || netValue > best.value.netValue!
      || (netValue === best.value.netValue && row.arm.id < best.arm.id))) best = { arm: row.arm, value };
  }
  return Object.freeze({ semantics: 'CURRENT_RAW_RECIPE_SELECTION_NOT_ADMISSION', baseline: currentBaseline(model.baseline),
    selectedArmId: best?.arm.id ?? null, request: best === null ? null : Object.freeze({ maxTokens: best.arm.maxTokens,
      ...(best.arm.thinking === undefined ? {} : { thinking: best.arm.thinking }) }), estimatedGain: best?.value.estimatedGain ?? null,
    estimatedCostDifference: best?.value.estimatedCostDifference ?? null, netValue: best?.value.netValue ?? null,
    alternatives: Object.freeze(alternatives) });
}
