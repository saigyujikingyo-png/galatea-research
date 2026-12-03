import { createHash } from 'node:crypto';
import { isProxy } from 'node:util/types';
import { assessClaims } from './cognitive-claim-assessment.ts';
import type { ClaimAssessment, ClaimCalibration, ClaimCandidate, ClaimCitation, ClaimPolicy } from './cognitive-claim-assessment.ts';
import type { SourceRef } from './contracts.ts';
import type { FiniteMemoryBinding, FiniteMemoryFailureReason, FiniteMemoryResult } from './finite-memory-reconstruction.ts';
import type { MemoryFeelingSource } from './memory-feeling-core.ts';
import { memoryFactPassages } from './memory-fact-concepts.ts';
import type { FactExtractionRow, GroundedFact, GroundedMention } from './memory-fact-concepts.ts';
import type { EntityResolution } from './memory-entity-resolution.ts';

/** Numerical advice only. No tool execution, source permission or verification is issued here. */
export const CLAIM_VERIFICATION_LIMITS = Object.freeze({ candidates: 32, actions: 16, tools: 4, outcomes: 16 });
const SUM_TOLERANCE = 1e-12;

export type VerificationAction = Readonly<{ id: string;
  losses: readonly Readonly<{ candidateId: string; loss: number | null }>[] | null }>;
export type VerificationTool = Readonly<{ id: string; modelId: string;
  modelApplicability: Readonly<{ status: 'APPLICABLE' | 'OUT_OF_DOMAIN' | 'UNKNOWN'; domain: Readonly<SourceRef> | null }>;
  cost: Readonly<{ value: number | null; unit: string }>;
  outcomes: readonly Readonly<{ id: string; kind: 'OBSERVATION' | 'FAILURE';
    likelihood: readonly Readonly<{ candidateId: string; probability: number | null }>[] | null }>[] | null }>;
export type VerificationOutcomeValue = Readonly<{ id: string; kind: 'OBSERVATION' | 'FAILURE'; probability: number;
  posterior: readonly Readonly<{ candidateId: string; probability: number }>[] | null;
  minimumRisk: number | null; minimumRiskActionId: string | null }>;
export type VerificationToolValue = Readonly<{ id: string; modelId: string; cost: number;
  expectedRiskAfterObservation: number; expectedValueOfInformation: number; netValue: number;
  outcomes: readonly VerificationOutcomeValue[] }>;
export type ClaimVerificationProblem = Readonly<{ lossUnit: string;
  actions: readonly VerificationAction[] | null; tools: readonly VerificationTool[] | null }>;
export type ClaimVerificationInput = ClaimVerificationProblem & Readonly<{
  binding: FiniteMemoryBinding; reconstruction: FiniteMemoryResult | null }>;
export type ClaimVerificationResult = Readonly<{ binding: FiniteMemoryBinding; lossUnit: string;
  semantics: 'FINITE_MODEL_EXPECTED_LOSS_NOT_PERMISSION_NOT_VERIFICATION'; verification: 'NOT_VERIFIED';
  reconstructionStatus: FiniteMemoryResult['status'] | null; reconstructionReason: FiniteMemoryFailureReason | null }> & Readonly<
  | { status: 'VOI_UNAVAILABLE'; reason: VerificationUnavailableReason }
  | { status: 'AVAILABLE'; riskBeforeObservation: number; minimumRiskActionId: string;
      actionRisks: readonly Readonly<{ id: string; risk: number }>[];
      tools: readonly VerificationToolValue[]; positiveToolIds: readonly string[] }
>;
export type ClaimSourceKind = 'evidence' | 'trace' | 'schema' | 'reconstructed' | 'unknown';
export type ClaimSourceKindObservation = Readonly<{ ref: Readonly<SourceRef>; kind: ClaimSourceKind }>;
export type RelationEvidenceInput = Readonly<{
  query: Readonly<{ row: FactExtractionRow; factId: string; at: number }>; asOf: number;
  evidence: readonly FactExtractionRow[]; entities: EntityResolution;
  cardinality: 'SINGLE_VALUE_AT_INSTANT' | 'UNSPECIFIED';
  /** Explicit UTC [start,end); seconds or exactly three millisecond digits, with round-trip validation. */
  timeSemantics: 'UTC_HALF_OPEN_EXPLICIT_BOUNDS';
}>;
export type RelationFactRef = Readonly<{ sourceRef: Readonly<SourceRef>; factId: string | null }>;
export type RelationFactAssessment = Readonly<{
  fact: RelationFactRef; sources: readonly Readonly<SourceRef>[]; citation: ClaimCitation | null;
  subject: 'SAME' | 'DIFFERENT' | 'UNKNOWN'; applicability: 'APPLICABLE' | 'EXCLUDED' | 'UNKNOWN';
  implication: 'SUPPORT' | 'REFUTE' | 'NONE' | 'UNKNOWN'; reasons: readonly string[];
}>;
export type RelationCheck = Readonly<{
  status: 'SUPPORTED' | 'REFUTED' | 'CONFLICT' | 'UNKNOWN';
  semantics: 'STRUCTURED_MODEL_CLAIMS_ONLY'; verification: 'NOT_VERIFIED'; queryAt: number; asOf: number;
  queryReasons: readonly string[]; facts: readonly RelationFactAssessment[];
  conflicts: readonly Readonly<{ left: RelationFactRef; right: RelationFactRef }>[];
  recheckRefs: readonly Readonly<SourceRef>[];
}>;
export type RelationAdvice = Readonly<{
  action: 'lookup' | 'retain-uncertain' | null; recheckRefs: readonly Readonly<SourceRef>[];
}>;
export type ClaimMetamemoryInput = Readonly<{ binding: FiniteMemoryBinding; reconstruction: FiniteMemoryResult;
  claim: ClaimCandidate; calibration: ClaimCalibration; policy?: ClaimPolicy;
  /** Producer labels, not inferred from citation/NLI scores. Omission means unknown. */
  sourceKinds?: readonly ClaimSourceKindObservation[];
  verificationProblem?: ClaimVerificationProblem; relationEvidence?: RelationEvidenceInput }>;
export type ClaimMetamemoryResult = Readonly<{ binding: FiniteMemoryBinding; verification: 'NOT_VERIFIED';
  semantics: 'CLAIM_WITNESSES_AND_RECONSTRUCTION_NOT_WORLD_TRUTH'; sourceIssues: readonly MemoryFeelingSource[] }> & Readonly<
  | { status: 'UNAVAILABLE'; reason: 'RECONSTRUCTION_UNAVAILABLE' | 'BINDING_MISMATCH' | 'CLAIM_TEXT_MISMATCH' | 'EVIDENCE_SOURCE_UNAVAILABLE';
      reconstructionStatus: FiniteMemoryResult['status']; reconstructionReason: FiniteMemoryFailureReason | null }
  | { status: 'ASSESSED'; witness: ClaimAssessment; reconstruction: FiniteMemoryResult;
      sourceKinds: readonly ClaimSourceKindObservation[];
      /** No producer currently supplies retained/lost detail inventories. Empty would assert knowledge we lack. */
      retainedDetailIds: null; missingDetailIds: null;
      verificationValue: ClaimVerificationResult | null; relationCheck?: RelationCheck; relationAdvice?: RelationAdvice }
>;

function invalid(): never { throw new Error('CLAIM_METAMEMORY_INVALID_INPUT'); }
function record(value: unknown, keys: readonly string[], optional: readonly string[] = []): Record<string, unknown> {
  if (value === null || typeof value !== 'object' || isProxy(value)
    || ![Object.prototype, null].includes(Object.getPrototypeOf(value))) invalid();
  const descriptors = Object.getOwnPropertyDescriptors(value), names = Reflect.ownKeys(descriptors);
  if (names.length < keys.length || names.length > keys.length + optional.length) invalid();
  const copy: Record<string, unknown> = Object.create(null);
  for (const name of names) {
    if (typeof name !== 'string' || (!keys.includes(name) && !optional.includes(name))) invalid();
    const descriptor = descriptors[name]!;
    if (!Object.hasOwn(descriptor, 'value') || !descriptor.enumerable) invalid();
    copy[name] = descriptor.value;
  }
  if (!keys.every(key => Object.hasOwn(copy, key))) invalid();
  return copy;
}
function array(value: unknown, maximum: number): unknown[] {
  if (!Array.isArray(value) || isProxy(value)) invalid();
  const descriptors: Record<string, PropertyDescriptor> = Object.getOwnPropertyDescriptors(value);
  const length: unknown = descriptors.length?.value;
  if (typeof length !== 'number' || !Number.isSafeInteger(length) || length < 0 || length > maximum
    || Reflect.ownKeys(descriptors).length !== length + 1) invalid();
  return Array.from({ length }, (_, index) => {
    const descriptor = descriptors[String(index)];
    if (!descriptor || !Object.hasOwn(descriptor, 'value') || !descriptor.enumerable) invalid();
    return descriptor.value;
  });
}
function text(value: unknown, maximum = 256): string {
  if (typeof value !== 'string' || !value.trim() || value.includes('\0') || Buffer.byteLength(value, 'utf8') > maximum
    || Buffer.from(value, 'utf8').toString('utf8') !== value) invalid();
  return value;
}
/** R and native SourceRef/claim IDs bound JavaScript string.length, not UTF8 bytes. */
function identifier(value: unknown, maximum = 256): string {
  const result = text(value, maximum * 3);
  if (result.length > maximum) invalid();
  return result;
}
function nonnegative(value: unknown, maximum = Number.MAX_VALUE): number {
  if (typeof value !== 'number' || !Number.isFinite(value) || value < 0 || value > maximum) invalid();
  return value;
}
function member<const T extends string>(value: unknown, choices: readonly T[]): T {
  if (typeof value !== 'string' || !choices.includes(value as T)) invalid();
  return value as T;
}
function freeze<T>(value: T): T {
  if (value !== null && typeof value === 'object') { Object.values(value).forEach(freeze); Object.freeze(value); }
  return value;
}
/** Own data only: this prevents legacy numerical readers from invoking caller getters after source checks. */
function data(value: unknown, budget = { nodes: 4_300_000 }, depth = 0): unknown {
  if (--budget.nodes < 0 || depth > 16) invalid();
  if (value === null || typeof value === 'boolean' || typeof value === 'string') return value;
  if (typeof value === 'number') { if (!Number.isFinite(value)) invalid(); return value; }
  if (Array.isArray(value)) return array(value, 16384).map(item => data(item, budget, depth + 1));
  if (typeof value !== 'object' || isProxy(value) || value === null
    || ![Object.prototype, null].includes(Object.getPrototypeOf(value))) invalid();
  const names = Reflect.ownKeys(Object.getOwnPropertyDescriptors(value));
  if (names.length > 256 || names.some(name => typeof name !== 'string')) invalid();
  const copied = record(value, names as string[]);
  return Object.fromEntries(Object.entries(copied).map(([name, item]) => [name, data(item, budget, depth + 1)]));
}
function sourceRef(value: unknown): Readonly<SourceRef> {
  const row = record(value, ['id', 'revision']), revision = nonnegative(row.revision, Number.MAX_SAFE_INTEGER);
  if (!Number.isInteger(revision) || revision < 1) invalid();
  return Object.freeze({ id: identifier(row.id, 128), revision });
}
const refKey = (ref: Readonly<SourceRef>): string => JSON.stringify([ref.id, ref.revision]);
function digest(value: unknown): string {
  const hash = text(value, 64); if (!/^[a-f0-9]{64}$/u.test(hash)) invalid(); return hash;
}
function binding(value: unknown): FiniteMemoryBinding {
  const row = record(value, ['queryId', 'claimId', 'querySha256', 'claimTextSha256', 'domain']);
  return Object.freeze({ queryId: identifier(row.queryId), claimId: identifier(row.claimId), querySha256: digest(row.querySha256),
    claimTextSha256: digest(row.claimTextSha256), domain: sourceRef(row.domain) });
}
function source(value: unknown): MemoryFeelingSource {
  const row = record(value, ['ref', 'access', 'reason']), access = member(row.access, ['readable', 'unreadable', 'unknown']);
  const reason = member(row.reason, ['current', 'expired', 'revoked', 'not-granted', 'source-unavailable', 'clock-unavailable', 'unknown']);
  if ((access === 'readable') !== (reason === 'current')
    || (access === 'unknown' && !['unknown', 'clock-unavailable', 'source-unavailable'].includes(reason))) invalid();
  return Object.freeze({ ref: sourceRef(row.ref), access, reason });
}
function reconstruction(value: unknown): FiniteMemoryResult | null {
  if (value === null) return null;
  const copied = data(value);
  if (copied === null || typeof copied !== 'object' || Array.isArray(copied)) invalid();
  const status = member(record(copied, Object.keys(copied)).status,
    ['POSTERIOR', 'PRIOR_ONLY', 'NUMERICAL_UNDERFLOW', 'ZERO_EVIDENCE', 'REFUSED', 'UNAVAILABLE']);
  const base = ['queryId', 'claimId', 'querySha256', 'claimTextSha256', 'domain', 'priorModel', 'observationModel',
    'observationState', 'sourceSnapshotId', 'sourceStates', 'candidates', 'isReconstructed', 'verification', 'sourceSemantics', 'status', 'posterior'];
  const row = record(copied, [...base, ...(status === 'POSTERIOR' || status === 'PRIOR_ONLY' ? ['logNormalizer']
    : status === 'NUMERICAL_UNDERFLOW' ? ['logNormalizer', 'logPosterior', 'underflowCandidateIds'] : ['reason'])]);
  const domain = record(row.domain, ['ref', 'condition', 'coverage', 'other']);
  binding({ queryId: row.queryId, claimId: row.claimId, querySha256: row.querySha256,
    claimTextSha256: row.claimTextSha256, domain: domain.ref });
  if (domain.condition !== 'X_IN_C' || domain.coverage !== 'COVERAGE_UNKNOWN' || row.isReconstructed !== true
    || row.verification !== 'NOT_VERIFIED' || row.sourceSemantics !== 'CALLER_CURRENT_SNAPSHOT_NOT_AUTHORITY') invalid();
  const candidates = array(row.candidates, 128).map(raw => {
    const candidate = record(raw, ['candidateId', 'sourceRefs']);
    array(candidate.sourceRefs, 256).forEach(sourceRef);
    return identifier(candidate.candidateId);
  });
  if ((status === 'POSTERIOR' || status === 'PRIOR_ONLY') && !candidates.length) invalid(); distinct(candidates);
  if (domain.other !== null) {
    const other = record(domain.other, ['candidateId', 'definition']);
    if (!candidates.includes(identifier(other.candidateId))) invalid(); text(other.definition, 32768);
  }
  sourceRef(row.priorModel); if (row.observationModel !== null) sourceRef(row.observationModel);
  member(row.observationState, ['OBSERVED', 'MISSING', 'UNAVAILABLE']); identifier(row.sourceSnapshotId);
  const states = array(row.sourceStates, 256).map(source); distinct(states.map(state => refKey(state.ref)));
  if (status === 'POSTERIOR' || status === 'PRIOR_ONLY') {
    const rows = array(row.posterior, 128).map(raw => {
      const probability = record(raw, ['candidateId', 'probability', 'logProbability']);
      const id = identifier(probability.candidateId), p = nonnegative(probability.probability, 1);
      if (probability.logProbability !== 'ZERO' && (typeof probability.logProbability !== 'number'
        || !Number.isFinite(probability.logProbability) || probability.logProbability > 0)) invalid();
      if ((probability.logProbability === 'ZERO') !== (p === 0)) invalid();
      return { id, p };
    });
    distinct(rows.map(row => row.id));
    if (rows.length !== candidates.length || rows.some(row => !candidates.includes(row.id))) invalid();
    distribution(rows.map(row => row.p));
    if (typeof row.logNormalizer !== 'number' || !Number.isFinite(row.logNormalizer)) invalid();
  } else {
    if (row.posterior !== null) invalid();
    if (status !== 'NUMERICAL_UNDERFLOW') member(row.reason, ['INVALID_INPUT', 'MODEL_MISSING', 'MODEL_INCOMPLETE', 'MODEL_INCOMPATIBLE',
      'SCOPE_MISMATCH', 'DEPENDENCE_UNDECLARED', 'SOURCE_STATUS_MISSING', 'SOURCE_UNAVAILABLE', 'NOT_GRANTED', 'REVOKED', 'EXPIRED', 'NUMERICAL_FAILURE']);
  }
  return freeze(copied as FiniteMemoryResult);
}
function matches(expected: FiniteMemoryBinding, actual: FiniteMemoryResult): boolean {
  return expected.queryId === actual.queryId && expected.claimId === actual.claimId
    && expected.querySha256 === actual.querySha256 && expected.claimTextSha256 === actual.claimTextSha256
    && refKey(expected.domain) === refKey(actual.domain.ref);
}
function currentRef(ref: Readonly<SourceRef>, result: FiniteMemoryResult): boolean {
  return result.sourceStates.some(state => refKey(state.ref) === refKey(ref) && state.access === 'readable' && state.reason === 'current');
}
function currentReconstruction(result: FiniteMemoryResult): boolean {
  const current = new Set(result.sourceStates.filter(state => state.access === 'readable' && state.reason === 'current').map(state => refKey(state.ref)));
  return [result.domain.ref, result.priorModel, ...(result.observationModel === null ? [] : [result.observationModel]),
    ...result.candidates.flatMap(candidate => candidate.sourceRefs)].every(ref => current.has(refKey(ref)));
}
function reconstructionReason(result: FiniteMemoryResult | null): FiniteMemoryFailureReason | null {
  return result !== null && (result.status === 'REFUSED' || result.status === 'UNAVAILABLE' || result.status === 'ZERO_EVIDENCE')
    ? result.reason : null;
}
function distinct(ids: readonly string[]): void { if (new Set(ids).size !== ids.length) invalid(); }
const order = (a: string, b: string): number => a < b ? -1 : a > b ? 1 : 0;
/** Neumaier sum: callers validate finite results before exposing numerical risk. */
function sum(values: readonly number[]): number {
  let total = 0, correction = 0;
  for (const value of values) {
    const next = total + value;
    correction += Math.abs(total) >= Math.abs(value) ? (total - next) + value : (value - next) + total;
    total = next;
  }
  return total + correction;
}
function distribution(values: readonly number[]): number[] {
  const total = sum(values);
  if (!Number.isFinite(total) || Math.abs(total - 1) > SUM_TOLERANCE) invalid();
  return values.map(value => value / total);
}
function actions(value: unknown): readonly VerificationAction[] | null {
  if (value === null) return null;
  const result = array(value, CLAIM_VERIFICATION_LIMITS.actions).map(raw => {
    const row = record(raw, ['id', 'losses']);
    const losses = row.losses === null ? null : array(row.losses, CLAIM_VERIFICATION_LIMITS.candidates).map(rawLoss => {
      const loss = record(rawLoss, ['candidateId', 'loss']);
      return Object.freeze({ candidateId: identifier(loss.candidateId), loss: loss.loss === null ? null : nonnegative(loss.loss) });
    });
    if (losses !== null) distinct(losses.map(loss => loss.candidateId));
    return Object.freeze({ id: text(row.id), losses: losses === null ? null : Object.freeze(losses) });
  });
  distinct(result.map(row => row.id));
  return Object.freeze(result.sort((a, b) => order(a.id, b.id)));
}
function tools(value: unknown): readonly VerificationTool[] | null {
  if (value === null) return null;
  const result = array(value, CLAIM_VERIFICATION_LIMITS.tools).map(raw => {
    const row = record(raw, ['id', 'modelId', 'modelApplicability', 'cost', 'outcomes']), cost = record(row.cost, ['value', 'unit']);
    const applicability = record(row.modelApplicability, ['status', 'domain']);
    const outcomes = row.outcomes === null ? null : array(row.outcomes, CLAIM_VERIFICATION_LIMITS.outcomes).map(rawOutcome => {
      const outcome = record(rawOutcome, ['id', 'kind', 'likelihood']);
      const likelihood = outcome.likelihood === null ? null : array(outcome.likelihood, CLAIM_VERIFICATION_LIMITS.candidates).map(rawProbability => {
        const probability = record(rawProbability, ['candidateId', 'probability']);
        return Object.freeze({ candidateId: identifier(probability.candidateId),
          probability: probability.probability === null ? null : nonnegative(probability.probability, 1) });
      });
      if (likelihood !== null) distinct(likelihood.map(probability => probability.candidateId));
      return Object.freeze({ id: text(outcome.id), kind: member(outcome.kind, ['OBSERVATION', 'FAILURE']),
        likelihood: likelihood === null ? null : Object.freeze(likelihood) });
    });
    if (outcomes !== null) distinct(outcomes.map(outcome => outcome.id));
    return Object.freeze({ id: text(row.id), modelId: text(row.modelId),
      modelApplicability: Object.freeze({ status: member(applicability.status, ['APPLICABLE', 'OUT_OF_DOMAIN', 'UNKNOWN']),
        domain: applicability.domain === null ? null : sourceRef(applicability.domain) }),
      cost: Object.freeze({ value: cost.value === null ? null : nonnegative(cost.value), unit: text(cost.unit) }),
      outcomes: outcomes === null ? null : Object.freeze(outcomes.sort((a, b) => order(a.id, b.id))) });
  });
  distinct(result.map(row => row.id));
  return Object.freeze(result.sort((a, b) => order(a.id, b.id)));
}

type NumericAction = Readonly<{ id: string; loss: readonly number[] }>;
type NumericTool = Readonly<{ id: string; modelId: string; cost: number;
  outcomes: readonly Readonly<{ id: string; kind: 'OBSERVATION' | 'FAILURE'; likelihood: readonly number[] }>[] }>;
type NumericValue = Readonly<{ risk: number; actionId: string; actions: readonly Readonly<{ id: string; risk: number }>[];
  tools: readonly VerificationToolValue[]; positiveToolIds: readonly string[] }>;

export type VerificationUnavailableReason = 'POSTERIOR_UNAVAILABLE' | 'BINDING_MISMATCH' | 'COVERAGE_UNKNOWN'
  | 'MODEL_OUT_OF_DOMAIN' | 'MODEL_APPLICABILITY_UNKNOWN' | 'ACTIONS_UNAVAILABLE' | 'TOOLS_UNAVAILABLE'
  | 'LOSS_UNAVAILABLE' | 'OBSERVATION_UNAVAILABLE' | 'FAILURE_UNMODELED' | 'COST_UNAVAILABLE'
  | 'LOSS_UNIT_MISMATCH' | 'NUMERICAL_UNDERFLOW' | 'NUMERICAL_FAILURE' | 'SOURCE_UNAVAILABLE' | 'DOMAIN_TOO_LARGE';
type CompiledProblem = Readonly<{ actions: readonly NumericAction[]; tools: readonly NumericTool[] }>;
function compileProblem(candidateIds: readonly string[], domain: Readonly<SourceRef>, unit: string, decisions: readonly VerificationAction[] | null,
  alternatives: readonly VerificationTool[] | null): CompiledProblem | VerificationUnavailableReason {
  if (decisions === null || decisions.length === 0) return 'ACTIONS_UNAVAILABLE';
  if (alternatives === null || alternatives.length === 0) return 'TOOLS_UNAVAILABLE';
  const ids = new Set(candidateIds), numericActions: NumericAction[] = [], numericTools: NumericTool[] = [];
  for (const action of decisions) {
    if (action.losses === null) return 'LOSS_UNAVAILABLE';
    if (action.losses.some(row => !ids.has(row.candidateId))) invalid();
    const lossById = new Map(action.losses.map(row => [row.candidateId, row.loss]));
    if (candidateIds.some(id => lossById.get(id) == null)) return 'LOSS_UNAVAILABLE';
    numericActions.push({ id: action.id, loss: candidateIds.map(id => lossById.get(id)!) as number[] });
  }
  for (const tool of alternatives) {
    if (tool.modelApplicability.status === 'OUT_OF_DOMAIN') return 'MODEL_OUT_OF_DOMAIN';
    if (tool.modelApplicability.status === 'UNKNOWN' || tool.modelApplicability.domain === null) return 'MODEL_APPLICABILITY_UNKNOWN';
    if (refKey(tool.modelApplicability.domain) !== refKey(domain)) return 'MODEL_OUT_OF_DOMAIN';
    if (tool.cost.value === null) return 'COST_UNAVAILABLE';
    if (tool.cost.unit !== unit) return 'LOSS_UNIT_MISMATCH';
    if (tool.outcomes === null || tool.outcomes.length === 0) return 'OBSERVATION_UNAVAILABLE';
    if (!tool.outcomes.some(outcome => outcome.kind === 'FAILURE')) return 'FAILURE_UNMODELED';
    const outcomes: { id: string; kind: 'OBSERVATION' | 'FAILURE'; likelihood: number[] }[] = [];
    for (const outcome of tool.outcomes) {
      if (outcome.likelihood === null) return 'OBSERVATION_UNAVAILABLE';
      if (outcome.likelihood.some(row => !ids.has(row.candidateId))) invalid();
      const probabilityById = new Map(outcome.likelihood.map(row => [row.candidateId, row.probability]));
      if (candidateIds.some(id => probabilityById.get(id) == null)) return 'OBSERVATION_UNAVAILABLE';
      outcomes.push({ id: outcome.id, kind: outcome.kind,
        likelihood: candidateIds.map(id => probabilityById.get(id)!) as number[] });
    }
    // P(observation | candidate, tool) is normalized over every outcome, including failure.
    for (let candidate = 0; candidate < candidateIds.length; candidate++) {
      const column = distribution(outcomes.map(outcome => outcome.likelihood[candidate]!));
      outcomes.forEach((outcome, index) => { outcome.likelihood[candidate] = column[index]!; });
    }
    numericTools.push({ id: tool.id, modelId: tool.modelId, cost: tool.cost.value, outcomes });
  }
  return { actions: numericActions, tools: numericTools };
}

type NumericalFailure = 'NUMERICAL_UNDERFLOW' | 'NUMERICAL_FAILURE';
/** Sum actual probability-weighted losses; an unrelated action cannot rescale this row to zero. */
function actionRisks(mass: readonly number[], decisions: readonly NumericAction[]): readonly { id: string; risk: number }[] | NumericalFailure {
  const result: { id: string; risk: number }[] = [];
  for (const action of decisions) {
    const terms = mass.map((probability, index) => probability * action.loss[index]!);
    if (terms.some((term, index) => term === 0 && mass[index]! > 0 && action.loss[index]! > 0)) return 'NUMERICAL_UNDERFLOW';
    const risk = sum(terms);
    if (!Number.isFinite(risk)) return 'NUMERICAL_FAILURE';
    result.push({ id: action.id, risk });
  }
  return result;
}

/** Same terminal action set before/after observation. Joint masses avoid division by rare outcome probabilities in EVI. */
function valueOfInformation(candidateIds: readonly string[], posterior: readonly number[], decisions: readonly NumericAction[],
  alternatives: readonly NumericTool[]): NumericValue | NumericalFailure {
  const minimum = (values: readonly { id: string; risk: number }[]) => values.reduce((best, value) =>
    value.risk < best.risk ? value : best);
  const current = actionRisks(posterior, decisions);
  if (typeof current === 'string') return current;
  const best = minimum(current), bestIndex = current.findIndex(action => action.id === best.id), values: VerificationToolValue[] = [];
  for (const tool of alternatives) {
    const weightedRisks: number[] = [], gains: number[] = [], outcomes: VerificationOutcomeValue[] = [];
    for (const outcome of tool.outcomes) {
      const joint = posterior.map((probability, index) => probability * outcome.likelihood[index]!);
      if (joint.some((mass, index) => mass === 0 && posterior[index]! > 0 && outcome.likelihood[index]! > 0)) return 'NUMERICAL_UNDERFLOW';
      const probability = sum(joint);
      if (probability === 0) {
        weightedRisks.push(0);
        outcomes.push(Object.freeze({ id: outcome.id, kind: outcome.kind, probability: 0,
          posterior: null, minimumRisk: null, minimumRiskActionId: null }));
        continue;
      }
      const risksAfter = actionRisks(joint, decisions);
      if (typeof risksAfter === 'string') return risksAfter;
      const conditional = joint.map(mass => mass / probability), bestAfter = minimum(risksAfter), conditionalRisk = bestAfter.risk / probability;
      if (!Number.isFinite(conditionalRisk)) return 'NUMERICAL_FAILURE';
      weightedRisks.push(bestAfter.risk);
      // Sum per-outcome improvement over the same current best action. This is EVI without
      // subtracting two nearly equal total risks, and is exactly zero when that action stays best.
      gains.push(risksAfter[bestIndex]!.risk - bestAfter.risk);
      outcomes.push(Object.freeze({ id: outcome.id, kind: outcome.kind, probability,
        posterior: Object.freeze(candidateIds.map((candidateId, index) => Object.freeze({ candidateId, probability: conditional[index]! }))),
        minimumRisk: conditionalRisk, minimumRiskActionId: bestAfter.id }));
    }
    const expected = sum(weightedRisks), gain = sum(gains);
    if (!Number.isFinite(expected) || !Number.isFinite(gain)) return 'NUMERICAL_FAILURE';
    // Exact uninformative columns cannot earn a tiny positive gain from summation roundoff.
    const uninformative = tool.outcomes.every(outcome => outcome.likelihood.every(value => value === outcome.likelihood[0]));
    const information = uninformative ? 0 : gain;
    values.push(Object.freeze({ id: tool.id, modelId: tool.modelId, cost: tool.cost,
      expectedRiskAfterObservation: uninformative ? best.risk : expected, expectedValueOfInformation: information,
      netValue: information - tool.cost, outcomes: Object.freeze(outcomes) }));
  }
  const positive = values.filter(tool => tool.netValue > 0).sort((a, b) => b.netValue - a.netValue || order(a.id, b.id)).map(tool => tool.id);
  return Object.freeze({ risk: best.risk, actionId: best.id,
    actions: Object.freeze(current.map(action => Object.freeze(action))),
    tools: Object.freeze(values), positiveToolIds: Object.freeze(positive) });
}

/** All probabilities/losses describe one frozen finite decision problem, not factual confidence or a tool grant. */
export function evaluateClaimVerification(input: ClaimVerificationInput): ClaimVerificationResult {
  const row = record(input, ['binding', 'reconstruction', 'lossUnit', 'actions', 'tools']);
  const bound = binding(row.binding), result = reconstruction(row.reconstruction), lossUnit = text(row.lossUnit);
  const decisions = actions(row.actions), alternatives = tools(row.tools);
  const common = Object.freeze({ binding: bound, lossUnit,
    semantics: 'FINITE_MODEL_EXPECTED_LOSS_NOT_PERMISSION_NOT_VERIFICATION' as const, verification: 'NOT_VERIFIED' as const,
    reconstructionStatus: result?.status ?? null, reconstructionReason: reconstructionReason(result) });
  const unavailable = (reason: VerificationUnavailableReason): ClaimVerificationResult =>
    Object.freeze({ ...common, status: 'VOI_UNAVAILABLE' as const, reason });
  if (result === null || (result.status !== 'POSTERIOR' && result.status !== 'PRIOR_ONLY')) return unavailable('POSTERIOR_UNAVAILABLE');
  if (!matches(bound, result)) return unavailable('BINDING_MISMATCH');
  if (!currentReconstruction(result)) return unavailable('SOURCE_UNAVAILABLE');
  // R always reports conditional coverage. Only its explicitly modeled OTHER gives this finite risk a whole-domain interpretation.
  if (result.domain.other === null) return unavailable('COVERAGE_UNKNOWN');
  if (result.posterior.length > CLAIM_VERIFICATION_LIMITS.candidates) return unavailable('DOMAIN_TOO_LARGE');
  const probabilities = [...result.posterior].sort((a, b) => order(a.candidateId, b.candidateId));
  const ids = probabilities.map(candidate => candidate.candidateId), posterior = distribution(probabilities.map(candidate => candidate.probability));
  const problem = compileProblem(ids, bound.domain, lossUnit, decisions, alternatives);
  if (typeof problem === 'string') return unavailable(problem);
  const value = valueOfInformation(ids, posterior, problem.actions, problem.tools);
  if (typeof value === 'string') return unavailable(value);
  return Object.freeze({ ...common, status: 'AVAILABLE', riskBeforeObservation: value.risk,
    minimumRiskActionId: value.actionId, actionRisks: value.actions, tools: value.tools, positiveToolIds: value.positiveToolIds });
}

/** Read only source metadata during the opt-in preflight, before touching row text/facts/mentions. */
function relationField(value: unknown, key: string): unknown {
  if (value === null || typeof value !== 'object' || isProxy(value)
    || ![Object.prototype, null].includes(Object.getPrototypeOf(value))) invalid();
  const descriptor = Object.getOwnPropertyDescriptor(value, key);
  if (!descriptor || !Object.hasOwn(descriptor, 'value') || !descriptor.enumerable) invalid();
  return descriptor.value;
}
function relationSourceIssues(value: unknown, allowed: readonly Readonly<SourceRef>[], result: FiniteMemoryResult): MemoryFeelingSource[] {
  const issues = new Map<string, MemoryFeelingSource>(), permitted = new Set(allowed.map(refKey));
  for (const raw of array(relationField(value, 'evidence'), 128)) {
    const memory = relationField(raw, 'memory');
    const ref = sourceRef({ id: relationField(memory, 'memoryId'), revision: relationField(memory, 'revision') });
    const revoked = relationField(memory, 'revoked'); if (typeof revoked !== 'boolean') invalid();
    if (revoked || !permitted.has(refKey(ref)) || !currentRef(ref, result)) {
      issues.set(refKey(ref), revoked ? { ref, access: 'unreadable', reason: 'revoked' }
        : result.sourceStates.find(s => refKey(s.ref) === refKey(ref) && s.access !== 'readable')
          ?? { ref, access: 'unknown', reason: 'unknown' });
      continue;
    }
    for (const root of array(relationField(memory, 'rootEventRefs'), 32).map(sourceRef)) if (!currentRef(root, result)) {
      issues.set(refKey(root), result.sourceStates.find(s => refKey(s.ref) === refKey(root))
        ?? { ref: root, access: 'unknown', reason: 'unknown' });
    }
  }
  return [...issues.values()];
}
function relationRefs(input: readonly Readonly<SourceRef>[]): readonly Readonly<SourceRef>[] {
  return [...new Map(input.map(ref => [refKey(ref), ref])).values()].sort((a, b) => order(refKey(a), refKey(b)));
}
type RelationMention = { id: string; mention: GroundedMention; identityGrounded: boolean };
type RelationRow = { row: FactExtractionRow; mentions: Map<string, RelationMention>; signature: string };
type EntityAssignments = { complete: boolean; byId: Map<string, EntityResolution['assignments'][number]>; inconsistent: Set<string> };
function relationEntities(value: unknown): EntityAssignments {
  const e = record(value, ['status', 'reason', 'semanticStatus', 'coverage', 'candidateLimited', 'candidateEdges', 'assignments']);
  const status = member(e.status, ['COMPLETE', 'INCOMPLETE']);
  if (e.reason !== null) text(e.reason); if (typeof e.candidateLimited !== 'boolean') invalid();
  nonnegative(e.candidateEdges, 65536);
  member(e.semanticStatus, ['CALIBRATED', 'LOCAL_UNCALIBRATED']);
  member(e.coverage, ['TOP8_COMPLETE_LINK_NOT_GLOBAL', 'ANCHORED_MULTI_FRAGMENT']);
  const byId = new Map<string, EntityResolution['assignments'][number]>();
  for (const raw of array(e.assignments, 8192)) {
    const a = record(raw, ['mentionId', 'entityId', 'resolution']), mentionId = identifier(a.mentionId);
    if (byId.has(mentionId)) invalid();
    byId.set(mentionId, { mentionId, entityId: identifier(a.entityId), resolution: member(a.resolution, ['RESOLVED', 'LOCAL']) });
  }
  return { complete: status === 'COMPLETE', byId, inconsistent: new Set() };
}
function relationRow(row: FactExtractionRow): RelationRow {
  // Reuse the original closed fact/span/number contract. No numeric placeholder or new passage ID scheme.
  const all = memoryFactPassages([row]), passages = all.filter(p => p.kind === 'mention'), m = row.memory;
  const signature = JSON.stringify([m.originalText, m.language, m.observedAt, m.validFrom, m.validTo, m.revoked,
    [...new Set(m.rootEventRefs.map(refKey))].sort(), row.status, row.reason, row.claims, all.map(p => p.id).sort()]);
  return { row, signature, mentions: new Map(row.status === 'COMPLETE' ? row.mentions.map((mention, i) => {
    if (passages[i] === undefined) invalid();
    // Opaque keys require the entire original span, without legacy normalization or substring matching.
    return [mention.id, { id: passages[i]!.id, mention, identityGrounded: mention.identity !== null
      && m.originalText.slice(...mention.identity.span) === mention.identity.value }] as const;
  }) : []) };
}
function relationIdentity(a: RelationMention | undefined, b: RelationMention | undefined,
  entities: EntityAssignments): RelationFactAssessment['subject'] {
  if (!a || !b || a.mention.unresolved || b.mention.unresolved || a.mention.kind === 'pronoun' || b.mention.kind === 'pronoun') return 'UNKNOWN';
  if (a.mention.entityType !== b.mention.entityType) return 'UNKNOWN';
  const left = entities.byId.get(a.id), right = entities.byId.get(b.id);
  const ia = a.mention.identity, ib = b.mention.identity;
  if ((ia !== null && !a.identityGrounded) || (ib !== null && !b.identityGrounded)) return 'UNKNOWN';
  const different = ia !== null && ib !== null && a.mention.entityType === b.mention.entityType
    && ia.namespace === ib.namespace && ia.value !== ib.value;
  const sameGroup = left?.resolution === 'RESOLVED' && right?.resolution === 'RESOLVED' && left.entityId === right.entityId;
  if (sameGroup && different) return 'UNKNOWN';
  if ((left && entities.inconsistent.has(left.entityId)) || (right && entities.inconsistent.has(right.entityId))) return 'UNKNOWN';
  if (a.id === b.id) return different ? 'UNKNOWN' : 'SAME';
  if (different) return 'DIFFERENT';
  if (entities.complete && sameGroup) return 'SAME';
  // A different cluster or a LOCAL assignment is not evidence of distinct real entities.
  return 'UNKNOWN';
}
function relationIdentityConflicts(rows: readonly RelationRow[], entities: EntityAssignments): void {
  const keys = new Map<string, Map<string, string>>();
  for (const rr of rows) for (const point of rr.mentions.values()) {
    const m = point.mention, a = entities.byId.get(point.id);
    if (!a || a.resolution !== 'RESOLVED' || m.identity === null) continue;
    if (!point.identityGrounded) { entities.inconsistent.add(a.entityId); continue; }
    if (m.unresolved || m.kind === 'pronoun') continue;
    const group = keys.get(a.entityId) ?? new Map<string, string>();
    const scope = JSON.stringify([m.entityType, m.identity.namespace]), previous = group.get(scope);
    if (previous !== undefined && previous !== m.identity.value) entities.inconsistent.add(a.entityId);
    group.set(scope, m.identity.value); keys.set(a.entityId, group);
  }
}
function utcTime(value: string | null): number | null {
  if (value === null || !/^\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}(?:\.\d{3})?Z$/u.test(value)) return null;
  const time = Date.parse(value); if (!Number.isFinite(time)) return null;
  const roundTrip = new Date(time).toISOString();
  return (value.includes('.') ? roundTrip : roundTrip.replace('.000Z', 'Z')) === value ? time : null;
}
function relationInterval(fact: GroundedFact): readonly [number, number] | null {
  if (fact.time.kind !== 'explicit' || fact.unresolved.includes('time')) return null;
  const start = utcTime(fact.time.start), end = utcTime(fact.time.end);
  return start !== null && end !== null && start < end ? [start, end] : null;
}
/** Existing parseRow has already admitted canonical finite decimals, at most 128 characters. No Number conversion. */
function decimalIdentity(value: string): string {
  const negative = value.startsWith('-'), [whole, fraction = ''] = (negative ? value.slice(1) : value).split('.');
  const digits = (whole! + fraction).replace(/^0+/u, '');
  if (!digits) return 'zero';
  const significant = digits.replace(/0+$/u, ''), exponent = digits.length - significant.length - fraction.length;
  return JSON.stringify([negative ? -1 : 1, significant, exponent]);
}
type RelationValueComparison = 'SAME' | 'DIFFERENT' | 'UNKNOWN';
function relationValue(a: GroundedFact, ar: RelationRow, b: GroundedFact, br: RelationRow,
  entities: EntityAssignments): RelationValueComparison {
  if (a.unresolved.length || b.unresolved.length || a.value.kind !== b.value.kind || a.value.unit !== b.value.unit) return 'UNKNOWN';
  if (a.value.kind === 'number') return decimalIdentity(a.value.value!) === decimalIdentity(b.value.value!) ? 'SAME' : 'DIFFERENT';
  if (a.value.kind === 'boolean') return a.value.value === b.value.value ? 'SAME' : 'DIFFERENT';
  if (a.value.kind === 'text') return a.value.value === b.value.value ? 'SAME' : 'UNKNOWN';
  if (a.value.kind === 'entity') return relationIdentity(ar.mentions.get(a.value.mention!), br.mentions.get(b.value.mention!), entities);
  return 'UNKNOWN';
}
function relationCitation(row: FactExtractionRow, fact: GroundedFact, claim: ClaimCandidate): ClaimCitation | null {
  const source = row.memory.originalText;
  const startInclusive = Buffer.byteLength(source.slice(0, fact.span[0]), 'utf8');
  const endExclusive = Buffer.byteLength(source.slice(0, fact.span[1]), 'utf8');
  const ref = { id: row.memory.memoryId, revision: row.memory.revision };
  if (!claim.evidence.some(e => refKey(e.sourceRef) === refKey(ref) && e.range.startInclusive <= startInclusive
    && endExclusive <= e.range.endExclusive)) return null;
  return { sourceRef: ref, range: { unit: 'UTF8_BYTES', startInclusive, endExclusive }, exactText: source.slice(...fact.span) };
}
function assessRelations(raw: unknown, claim: ClaimCandidate, witness: ClaimAssessment): Readonly<{
  relationCheck: RelationCheck; relationAdvice: RelationAdvice;
}> {
  const input = record(data(raw), ['query', 'asOf', 'evidence', 'entities', 'cardinality', 'timeSemantics']);
  const query = record(input.query, ['row', 'factId', 'at']), at = query.at, asOf = input.asOf;
  if (typeof at !== 'number' || !Number.isSafeInteger(at) || Math.abs(at) > 8640000000000000
    || typeof asOf !== 'number' || !Number.isSafeInteger(asOf) || Math.abs(asOf) > 8640000000000000) invalid();
  if (input.timeSemantics !== 'UTC_HALF_OPEN_EXPLICIT_BOUNDS') invalid();
  const functional = member(input.cardinality, ['SINGLE_VALUE_AT_INSTANT', 'UNSPECIFIED']) === 'SINGLE_VALUE_AT_INSTANT';
  const qr = relationRow(query.row as FactExtractionRow), qid = identifier(query.factId, 32);
  if (qr.row.status !== 'COMPLETE' || qr.row.facts.length !== 1 || qr.row.facts[0]!.id !== qid
    || qr.row.memory.originalText !== claim.text) invalid();
  const q = qr.row.facts[0]!, entities = relationEntities(input.entities), rows = new Map<string, RelationRow>();
  for (const item of array(input.evidence, 128)) {
    const rr = relationRow(item as FactExtractionRow), m = rr.row.memory, key = refKey({ id: m.memoryId, revision: m.revision });
    if (m.memoryId === qr.row.memory.memoryId && m.revision === qr.row.memory.revision) invalid();
    if (!claim.evidence.some(e => refKey(e.sourceRef) === key && e.sourceText === m.originalText)) invalid();
    const previous = rows.get(key);
    if (previous && previous.signature !== rr.signature) invalid();
    rows.set(key, rr);
  }
  // A keyless query must not hide a clash between two grounded members of its resolved group.
  relationIdentityConflicts([qr, ...[...rows.values()].filter(rr => rr.row.memory.observedAt <= asOf)], entities);
  const queryReasons: string[] = [];
  if (q.unresolved.length) queryReasons.push('QUERY_UNRESOLVED');
  if (q.modality !== 'asserted') queryReasons.push('QUERY_NON_ASSERTED');
  if (q.subject === null) queryReasons.push('QUERY_SUBJECT_UNKNOWN');
  if (q.time.kind !== 'unspecified') {
    const interval = relationInterval(q);
    if (interval === null) queryReasons.push('QUERY_TIME_UNKNOWN');
    else if (!(interval[0] <= at && at < interval[1])) queryReasons.push('QUERY_TIME_MISMATCH');
  }
  const facts: RelationFactAssessment[] = [];
  const applicable: { rr: RelationRow; fact: GroundedFact; trace: RelationFactAssessment }[] = [];
  for (const [, rr] of [...rows].sort(([a], [b]) => order(a, b))) {
    const row = rr.row, m = row.memory, source = { id: m.memoryId, revision: m.revision };
    const sources = relationRefs([source, ...m.rootEventRefs]);
    if (row.status !== 'COMPLETE') {
      facts.push({ fact: { sourceRef: source, factId: null }, sources, citation: null, subject: 'UNKNOWN',
        applicability: m.observedAt > asOf ? 'EXCLUDED' : 'UNKNOWN', implication: m.observedAt > asOf ? 'NONE' : 'UNKNOWN',
        reasons: [m.observedAt > asOf ? 'RECORDED_AFTER_AS_OF' : 'ROW_INCOMPLETE'] });
      continue;
    }
    for (const fact of [...row.facts].sort((a, b) => order(a.id, b.id))) {
      const subject = q.unresolved.includes('subject') || fact.unresolved.includes('subject') ? 'UNKNOWN'
        : relationIdentity(qr.mentions.get(q.subject!), rr.mentions.get(fact.subject!), entities);
      const citation = relationCitation(row, fact, claim), interval = relationInterval(fact);
      const base = { fact: { sourceRef: source, factId: fact.id }, sources, citation, subject };
      let excluded: string | null = null;
      if (m.observedAt > asOf) excluded = 'RECORDED_AFTER_AS_OF';
      else if (!q.unresolved.includes('relation') && !fact.unresolved.includes('relation') && fact.relation !== q.relation) excluded = 'OTHER_RELATION';
      else if (subject === 'DIFFERENT') excluded = 'OTHER_SUBJECT';
      else if (!fact.unresolved.includes('modality') && fact.modality !== 'asserted') excluded = 'NON_ASSERTED';
      else if (interval !== null && !(interval[0] <= at && at < interval[1])) excluded = 'OUTSIDE_VALIDITY';
      if (excluded !== null) {
        facts.push({ ...base, applicability: 'EXCLUDED', implication: 'NONE', reasons: [excluded] }); continue;
      }
      const reasons: string[] = [];
      if (subject === 'UNKNOWN') reasons.push('SUBJECT_UNKNOWN');
      if (subject === 'UNKNOWN' && [qr.mentions.get(q.subject!), rr.mentions.get(fact.subject!)].some(m => {
        const a = m === undefined ? undefined : entities.byId.get(m.id);
        return a !== undefined && entities.inconsistent.has(a.entityId);
      })) reasons.push('IDENTITY_CONFLICT');
      if (interval === null) reasons.push('VALIDITY_UNKNOWN');
      if (fact.unresolved.length || q.unresolved.includes('relation')) reasons.push('UNRESOLVED_SLOTS');
      if (citation === null) reasons.push('OUTSIDE_CITED_RANGE');
      if (reasons.length) { facts.push({ ...base, applicability: 'UNKNOWN', implication: 'UNKNOWN', reasons }); continue; }
      const compared = relationValue(q, qr, fact, rr, entities);
      let implication: RelationFactAssessment['implication'] = 'NONE';
      if (compared === 'UNKNOWN') { implication = 'UNKNOWN'; reasons.push('VALUE_UNKNOWN'); }
      else if (compared === 'SAME') implication = fact.polarity === q.polarity ? 'SUPPORT' : 'REFUTE';
      else if (functional && fact.polarity === 'positive') implication = q.polarity === 'positive' ? 'REFUTE' : 'SUPPORT';
      else reasons.push('NO_QUERY_IMPLICATION');
      const trace: RelationFactAssessment = { ...base, applicability: 'APPLICABLE', implication, reasons };
      facts.push(trace); applicable.push({ rr, fact, trace });
    }
  }
  const conflicts: { left: RelationFactRef; right: RelationFactRef }[] = [];
  for (let i = 0; i < applicable.length; i++) for (let j = i + 1; j < applicable.length; j++) {
    const a = applicable[i]!, b = applicable[j]!;
    const compared = relationValue(a.fact, a.rr, b.fact, b.rr, entities);
    if ((compared === 'SAME' && a.fact.polarity !== b.fact.polarity)
      || (functional && compared === 'DIFFERENT' && a.fact.polarity === 'positive' && b.fact.polarity === 'positive'))
      conflicts.push({ left: a.trace.fact, right: b.trace.fact });
  }
  const supports = facts.some(f => f.implication === 'SUPPORT'), refutes = facts.some(f => f.implication === 'REFUTE');
  const status: RelationCheck['status'] = conflicts.length || (supports && refutes) ? 'CONFLICT'
    : queryReasons.length || facts.some(f => f.applicability === 'UNKNOWN' || f.implication === 'UNKNOWN') ? 'UNKNOWN'
      : supports ? 'SUPPORTED' : refutes ? 'REFUTED' : 'UNKNOWN';
  const conflictKeys = new Set(conflicts.flatMap(pair => [JSON.stringify(pair.left), JSON.stringify(pair.right)]));
  const pending = facts.filter(f => f.applicability !== 'EXCLUDED' && (status === 'UNKNOWN'
    || conflictKeys.has(JSON.stringify(f.fact)) || (status === 'CONFLICT' && f.implication !== 'NONE')));
  const recheckRefs = relationRefs(pending.flatMap(f => f.sources));
  const relationCheck: RelationCheck = { status, semantics: 'STRUCTURED_MODEL_CLAIMS_ONLY', verification: 'NOT_VERIFIED',
    queryAt: at, asOf, queryReasons, facts, conflicts, recheckRefs };
  const disagreement = (status === 'SUPPORTED' && witness.classification === 'contradiction')
    || (status === 'REFUTED' && witness.classification === 'support');
  const merged = relationRefs([...witness.recheckRefs, ...recheckRefs,
    ...(disagreement ? applicable.flatMap(a => a.trace.sources) : [])]);
  const relationAdvice: RelationAdvice = { action: merged.length ? 'lookup' : status === 'UNKNOWN' || status === 'CONFLICT' ? 'retain-uncertain' : null,
    recheckRefs: merged };
  return freeze({ relationCheck, relationAdvice });
}

/** The caller still owns current source permission. A copied native snapshot is not authority or a completed original read. */
export function assessClaimMetamemory(input: ClaimMetamemoryInput): ClaimMetamemoryResult {
  const row = record(input, ['binding', 'reconstruction', 'claim', 'calibration'], ['policy', 'sourceKinds', 'verificationProblem', 'relationEvidence']);
  const bound = binding(row.binding), result = reconstruction(row.reconstruction);
  if (result === null) invalid();
  const sourceIssues = Object.freeze(result.sourceStates.filter(state => state.access !== 'readable' || state.reason !== 'current'));
  const common = Object.freeze({ binding: bound, verification: 'NOT_VERIFIED' as const,
    semantics: 'CLAIM_WITNESSES_AND_RECONSTRUCTION_NOT_WORLD_TRUTH' as const, sourceIssues });
  const unavailable = (reason: Extract<ClaimMetamemoryResult, { status: 'UNAVAILABLE' }>['reason'],
    extraIssues: readonly MemoryFeelingSource[] = []): ClaimMetamemoryResult => Object.freeze({ ...common,
    sourceIssues: Object.freeze([...sourceIssues, ...extraIssues]), status: 'UNAVAILABLE', reason,
    reconstructionStatus: result.status, reconstructionReason: reconstructionReason(result) });
  // Do not inspect claim text, evidence, NLI calibration or optional metadata before these source/binding gates.
  if (result.status !== 'POSTERIOR' && result.status !== 'PRIOR_ONLY') return unavailable('RECONSTRUCTION_UNAVAILABLE');
  if (!matches(bound, result)) return unavailable('BINDING_MISMATCH');
  if (!currentReconstruction(result)) return unavailable('EVIDENCE_SOURCE_UNAVAILABLE');
  const claim = record(row.claim, ['id', 'text', 'language', 'evidence']);
  const evidenceRefs = array(claim.evidence, 128).map(raw => {
    const evidence = record(raw, ['sourceRef', 'range', 'exactText', 'sourceText', 'nliLogits', 'claimEmbedding', 'evidenceEmbedding', 'missing', 'scoreBinding']);
    return sourceRef(evidence.sourceRef);
  });
  const missing = new Map<string, MemoryFeelingSource>();
  for (const ref of evidenceRefs) if (!currentRef(ref, result)) {
    const known = result.sourceStates.find(state => refKey(state.ref) === refKey(ref));
    if (known === undefined) missing.set(refKey(ref), Object.freeze({ ref, access: 'unknown', reason: 'unknown' }));
  }
  if (evidenceRefs.some(ref => !currentRef(ref, result))) return unavailable('EVIDENCE_SOURCE_UNAVAILABLE', [...missing.values()]);
  const claimText = text(claim.text, 16384);
  if (identifier(claim.id) !== bound.claimId || createHash('sha256').update(claimText, 'utf8').digest('hex') !== bound.claimTextSha256)
    return unavailable('CLAIM_TEXT_MISMATCH');
  if (row.relationEvidence !== undefined) {
    const issues = relationSourceIssues(row.relationEvidence, evidenceRefs, result);
    if (issues.length) return unavailable('EVIDENCE_SOURCE_UNAVAILABLE', issues);
  }
  const copied = data(row.claim);
  const used = new Map([result.domain.ref, result.priorModel, ...(result.observationModel === null ? [] : [result.observationModel]),
    ...result.candidates.flatMap(candidate => candidate.sourceRefs), ...evidenceRefs].map(ref => [refKey(ref), ref]));
  const kinds = new Map<string, ClaimSourceKind>();
  if (row.sourceKinds !== undefined) for (const raw of array(row.sourceKinds, 256)) {
    const item = record(raw, ['ref', 'kind']), ref = sourceRef(item.ref);
    const kind = member(item.kind, ['evidence', 'trace', 'schema', 'reconstructed', 'unknown']), key = refKey(ref);
    if (!used.has(key) || (kinds.has(key) && kinds.get(key) !== kind)) invalid();
    kinds.set(key, kind);
  }
  const calibration = data(row.calibration) as ClaimCalibration;
  record(calibration, ['modelKey', 'temperature']);
  const policy = row.policy === undefined ? undefined : data(row.policy) as ClaimPolicy;
  if (policy !== undefined) record(policy, ['supportThreshold', 'contradictionThreshold', 'conflictThreshold']);
  let verificationValue: ClaimVerificationResult | null = null;
  if (row.verificationProblem !== undefined) {
    const problem = record(row.verificationProblem, ['lossUnit', 'actions', 'tools']);
    verificationValue = evaluateClaimVerification({ binding: bound, reconstruction: result,
      lossUnit: problem.lossUnit as string, actions: problem.actions as ClaimVerificationProblem['actions'], tools: problem.tools as ClaimVerificationProblem['tools'] });
  }
  // This is the original NLI/citation/conflict algorithm. Its max witnesses are never converted into a Bayes likelihood.
  const witness = assessClaims({ claims: [copied as ClaimCandidate], calibration, ...(policy === undefined ? {} : { policy }) })[0]!;
  return Object.freeze({ ...common, status: 'ASSESSED', witness, reconstruction: result,
    sourceKinds: Object.freeze([...used].sort(([a], [b]) => order(a, b)).map(([key, ref]) => Object.freeze({ ref, kind: kinds.get(key) ?? 'unknown' }))),
    retainedDetailIds: null, missingDetailIds: null, verificationValue,
    ...(row.relationEvidence === undefined ? {} : assessRelations(row.relationEvidence, copied as ClaimCandidate, witness)) });
}
