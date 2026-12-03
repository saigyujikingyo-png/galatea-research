/** Pure finite reconstruction of a declared conditional model. No NLI, I/O or authority. */
import { createHash } from 'node:crypto';
import { isProxy } from 'node:util/types';
import type { SourceRef } from './contracts.ts';
import type { MemoryFeelingSource } from './memory-feeling-core.ts';
import { refs as validateRefs } from './validation.ts';

export const FINITE_MEMORY_LIMITS = Object.freeze({ candidates: 128, sources: 256, normalizationTolerance: 1e-12 });
export type FiniteLogProbability = number | 'ZERO';
export type FiniteLogRow = Readonly<{ candidateId: string; value: FiniteLogProbability }>;
export type FiniteMemoryOrigins = Readonly<{
  direct: readonly Readonly<SourceRef>[]; closure: readonly Readonly<SourceRef>[];
}>;
export type FiniteMemoryBinding = Readonly<{
  queryId: string; claimId: string; querySha256: string; claimTextSha256: string;
  domain: Readonly<SourceRef>;
}>;
export type FiniteMemoryCandidate = Readonly<{
  candidateId: string; role: 'VALUE' | 'OTHER'; otherDefinition: string | null; origins: FiniteMemoryOrigins;
}>;
export type FiniteMemoryPrior = Readonly<{
  model: Readonly<SourceRef>; binding: FiniteMemoryBinding; origins: FiniteMemoryOrigins;
  logP: readonly FiniteLogRow[];
}>;
export type FiniteMemoryObservation = Readonly<
  | { status: 'OBSERVED'; id: string; origins: FiniteMemoryOrigins }
  | { status: 'MISSING'; id: string; basis: 'CONFIRMED_NO_INFORMATION'; origins: FiniteMemoryOrigins }
  | { status: 'UNAVAILABLE'; id: string; reason: Exclude<MemoryFeelingSource['reason'], 'current'>;
      origins: FiniteMemoryOrigins }
>;
export type FiniteMemoryObservationModel = Readonly<{
  model: Readonly<SourceRef>; binding: FiniteMemoryBinding; observationId: string;
  kind: 'CONDITIONAL_OBSERVATION_ROW' | 'EXPLICIT_UNINFORMATIVE_MISSING';
  conditionedOnPrior: Readonly<SourceRef>; sharedSourceIds: readonly string[];
  origins: FiniteMemoryOrigins; logLikelihood: readonly FiniteLogRow[];
}>;
export type FiniteMemoryInput = Readonly<{
  query: Readonly<{ id: string; text: string }>; claimId: string; claimText: string;
  domain: Readonly<{ ref: Readonly<SourceRef>; definition: string; candidates: readonly FiniteMemoryCandidate[] }>;
  prior: FiniteMemoryPrior; observation: FiniteMemoryObservation;
  observationModel: FiniteMemoryObservationModel | null;
  sourceSnapshot: Readonly<{ id: string; states: readonly MemoryFeelingSource[] }>;
}>;
export type FiniteMemoryMeta = Readonly<{
  queryId: string; claimId: string; querySha256: string; claimTextSha256: string;
  domain: Readonly<{ ref: Readonly<SourceRef>; condition: 'X_IN_C'; coverage: 'COVERAGE_UNKNOWN';
    other: Readonly<{ candidateId: string; definition: string }> | null }>;
  priorModel: Readonly<SourceRef>; observationModel: Readonly<SourceRef> | null;
  observationState: FiniteMemoryObservation['status']; sourceSnapshotId: string;
  sourceStates: readonly MemoryFeelingSource[];
  candidates: readonly Readonly<{ candidateId: string; sourceRefs: readonly Readonly<SourceRef>[] }>[];
  isReconstructed: true; verification: 'NOT_VERIFIED';
  sourceSemantics: 'CALLER_CURRENT_SNAPSHOT_NOT_AUTHORITY';
}>;
export type FiniteMemoryFailureReason =
  | 'INVALID_INPUT' | 'MODEL_MISSING' | 'MODEL_INCOMPLETE' | 'MODEL_INCOMPATIBLE'
  | 'SCOPE_MISMATCH' | 'DEPENDENCE_UNDECLARED' | 'SOURCE_STATUS_MISSING'
  | 'SOURCE_UNAVAILABLE' | 'NOT_GRANTED' | 'REVOKED' | 'EXPIRED' | 'NUMERICAL_FAILURE';
export type FiniteMemoryResult = FiniteMemoryMeta & Readonly<
  | { status: 'POSTERIOR' | 'PRIOR_ONLY'; logNormalizer: number;
      posterior: readonly Readonly<{ candidateId: string; probability: number; logProbability: FiniteLogProbability }>[] }
  | { status: 'NUMERICAL_UNDERFLOW'; logNormalizer: number; posterior: null;
      logPosterior: readonly FiniteLogRow[]; underflowCandidateIds: readonly string[] }
  | { status: 'ZERO_EVIDENCE'; reason: 'MODEL_INCOMPATIBLE'; posterior: null }
  | { status: 'REFUSED' | 'UNAVAILABLE'; reason: FiniteMemoryFailureReason; posterior: null }
>;

function invalid(): never { throw new Error('FINITE_MEMORY_INVALID_INPUT'); }
function record(value: unknown, keys: readonly string[], optional: readonly string[] = []): Record<string, unknown> {
  if (value === null || typeof value !== 'object' || isProxy(value)
    || ![Object.prototype, null].includes(Object.getPrototypeOf(value))) invalid();
  const descriptors = Object.getOwnPropertyDescriptors(value), names = Reflect.ownKeys(descriptors);
  if (names.length < keys.length || names.length > keys.length + optional.length) invalid();
  const copy: Record<string, unknown> = Object.create(null);
  for (const name of names) {
    if (typeof name !== 'string' || ![...keys, ...optional].includes(name)) invalid();
    const d = descriptors[name]!;
    if (!Object.hasOwn(d, 'value') || !d.enumerable) invalid();
    copy[name] = d.value;
  }
  if (!keys.every(key => Object.hasOwn(copy, key))) invalid();
  return copy;
}
function array(value: unknown, maximum: number): unknown[] {
  if (!Array.isArray(value) || isProxy(value)) invalid();
  const length: unknown = Object.getOwnPropertyDescriptor(value, 'length')?.value;
  if (typeof length !== 'number' || !Number.isSafeInteger(length) || length < 0 || length > maximum) invalid();
  const d = Object.getOwnPropertyDescriptors(value);
  if (Reflect.ownKeys(d).length !== length + 1) invalid();
  return Array.from({ length }, (_, i) => {
    const item = d[String(i)];
    if (!item || !Object.hasOwn(item, 'value') || !item.enumerable) invalid();
    return item.value as unknown;
  });
}
function text(value: unknown, maximum = 256): string {
  if (typeof value !== 'string' || !value.trim() || value.length > maximum || value.includes('\0')
    || Buffer.from(value, 'utf8').toString('utf8') !== value) invalid();
  return value;
}
function member<const T extends string>(value: unknown, allowed: readonly T[]): T {
  if (typeof value !== 'string' || !allowed.includes(value as T)) invalid();
  return value as T;
}
function ref(value: unknown): Readonly<SourceRef> {
  const r = record(value, ['id', 'revision']), id = text(r.id, 128);
  try { return validateRefs([{ id, revision: r.revision as number }])[0]!; } catch { return invalid(); }
}
const refKey = (r: Readonly<SourceRef>): string => JSON.stringify([r.id, r.revision]);
const uniqueRefs = (values: readonly Readonly<SourceRef>[]): Readonly<SourceRef>[] =>
  [...new Map(values.map(r => [refKey(r), r])).values()];
function references(value: unknown): readonly Readonly<SourceRef>[] {
  return uniqueRefs(array(value, FINITE_MEMORY_LIMITS.sources).map(ref));
}
function origins(value: unknown): FiniteMemoryOrigins {
  const r = record(value, ['direct', 'closure']);
  return { direct: references(r.direct), closure: references(r.closure) };
}
function digest(value: unknown): string {
  const result = text(value, 64);
  if (!/^[a-f0-9]{64}$/u.test(result)) invalid();
  return result;
}
function binding(value: unknown): FiniteMemoryBinding {
  const r = record(value, ['queryId', 'claimId', 'querySha256', 'claimTextSha256', 'domain']);
  return { queryId: text(r.queryId), claimId: text(r.claimId), querySha256: digest(r.querySha256),
    claimTextSha256: digest(r.claimTextSha256), domain: ref(r.domain) };
}
function rows(value: unknown): readonly FiniteLogRow[] {
  return array(value, FINITE_MEMORY_LIMITS.candidates).map(item => {
    const r = record(item, ['candidateId', 'value']);
    if (r.value !== 'ZERO' && typeof r.value !== 'number') invalid();
    return { candidateId: text(r.candidateId), value: r.value };
  });
}
function prior(value: unknown): FiniteMemoryPrior {
  const r = record(value, ['model', 'binding', 'origins', 'logP']);
  return { model: ref(r.model), binding: binding(r.binding), origins: origins(r.origins), logP: rows(r.logP) };
}
const UNAVAILABLE_REASONS = ['expired', 'revoked', 'not-granted', 'source-unavailable', 'clock-unavailable', 'unknown'] as const;
function observation(value: unknown): FiniteMemoryObservation {
  const r = record(value, ['status', 'id', 'origins'], ['basis', 'reason']);
  const status = member(r.status, ['OBSERVED', 'MISSING', 'UNAVAILABLE']);
  const common = { id: text(r.id), origins: origins(r.origins) };
  if (status === 'OBSERVED') {
    if (Object.hasOwn(r, 'basis') || Object.hasOwn(r, 'reason')) invalid();
    return { status, ...common };
  }
  if (status === 'MISSING') {
    if (!Object.hasOwn(r, 'basis') || Object.hasOwn(r, 'reason')) invalid();
    return { status, ...common, basis: member(r.basis, ['CONFIRMED_NO_INFORMATION']) };
  }
  if (!Object.hasOwn(r, 'reason') || Object.hasOwn(r, 'basis')) invalid();
  return { status, ...common, reason: member(r.reason, UNAVAILABLE_REASONS) };
}
function model(value: unknown): FiniteMemoryObservationModel | null {
  if (value === null) return null;
  const r = record(value, ['model', 'binding', 'observationId', 'kind', 'conditionedOnPrior', 'sharedSourceIds', 'origins', 'logLikelihood']);
  return { model: ref(r.model), binding: binding(r.binding), observationId: text(r.observationId),
    kind: member(r.kind, ['CONDITIONAL_OBSERVATION_ROW', 'EXPLICIT_UNINFORMATIVE_MISSING']),
    conditionedOnPrior: ref(r.conditionedOnPrior),
    sharedSourceIds: array(r.sharedSourceIds, FINITE_MEMORY_LIMITS.sources).map(value => text(value, 128)),
    origins: origins(r.origins), logLikelihood: rows(r.logLikelihood) };
}
function sourceStates(value: unknown): readonly MemoryFeelingSource[] {
  const unique = new Map<string, MemoryFeelingSource>();
  for (const raw of array(value, FINITE_MEMORY_LIMITS.sources)) {
    const r = record(raw, ['ref', 'access', 'reason']), sourceRef = ref(r.ref);
    const access = member(r.access, ['readable', 'unreadable', 'unknown']);
    const reason = member(r.reason, ['current', ...UNAVAILABLE_REASONS]);
    // Existing MemoryFeelingSource consistency rules, not an authority check.
    if ((access === 'readable') !== (reason === 'current')
      || (access === 'unknown' && !['unknown', 'clock-unavailable', 'source-unavailable'].includes(reason))) invalid();
    const key = refKey(sourceRef), previous = unique.get(key);
    if (previous && (previous.access !== access || previous.reason !== reason)) invalid();
    unique.set(key, { ref: sourceRef, access, reason });
  }
  return [...unique.values()];
}
function capture(value: unknown): FiniteMemoryInput {
  const r = record(value, ['query', 'claimId', 'claimText', 'domain', 'prior', 'observation', 'observationModel', 'sourceSnapshot']);
  const q = record(r.query, ['id', 'text']), d = record(r.domain, ['ref', 'definition', 'candidates']);
  const s = record(r.sourceSnapshot, ['id', 'states']);
  const candidates = array(d.candidates, FINITE_MEMORY_LIMITS.candidates).map(value => {
    const c = record(value, ['candidateId', 'role', 'otherDefinition', 'origins']);
    return { candidateId: text(c.candidateId), role: member(c.role, ['VALUE', 'OTHER']),
      otherDefinition: c.otherDefinition === null ? null : text(c.otherDefinition, 4096), origins: origins(c.origins) };
  });
  if (!candidates.length || new Set(candidates.map(c => c.candidateId)).size !== candidates.length
    || candidates.filter(c => c.role === 'OTHER').length > 1) invalid();
  return { query: { id: text(q.id), text: text(q.text, 4096) }, claimId: text(r.claimId), claimText: text(r.claimText, 4096),
    domain: { ref: ref(d.ref), definition: text(d.definition, 4096), candidates }, prior: prior(r.prior),
    observation: observation(r.observation), observationModel: model(r.observationModel),
    sourceSnapshot: { id: text(s.id), states: sourceStates(s.states) } };
}
function frozen<T>(value: T): T {
  if (value !== null && typeof value === 'object' && !Object.isFrozen(value)) {
    for (const child of Object.values(value)) frozen(child);
    Object.freeze(value);
  }
  return value;
}
const sha = (value: string): string => createHash('sha256').update(value, 'utf8').digest('hex');
const allOrigins = (o: FiniteMemoryOrigins): readonly Readonly<SourceRef>[] => [...o.direct, ...o.closure];
function metadata(input: FiniteMemoryInput): FiniteMemoryMeta {
  const m = input.observationModel, other = input.domain.candidates.find(c => c.role === 'OTHER');
  const common = uniqueRefs([input.domain.ref, input.prior.model, ...allOrigins(input.prior.origins),
    ...allOrigins(input.observation.origins), ...(m === null ? [] : [m.model, ...allOrigins(m.origins)])]);
  return {
    queryId: input.query.id, claimId: input.claimId, querySha256: sha(input.query.text), claimTextSha256: sha(input.claimText),
    domain: { ref: input.domain.ref, condition: 'X_IN_C', coverage: 'COVERAGE_UNKNOWN',
      other: other?.otherDefinition == null ? null : { candidateId: other.candidateId, definition: other.otherDefinition } },
    priorModel: input.prior.model, observationModel: m?.model ?? null, observationState: input.observation.status,
    sourceSnapshotId: input.sourceSnapshot.id, sourceStates: input.sourceSnapshot.states,
    candidates: input.domain.candidates.map(c => ({ candidateId: c.candidateId,
      sourceRefs: uniqueRefs([...common, ...allOrigins(c.origins)]) })),
    isReconstructed: true, verification: 'NOT_VERIFIED', sourceSemantics: 'CALLER_CURRENT_SNAPSHOT_NOT_AUTHORITY',
  };
}
function sameBinding(a: FiniteMemoryBinding, meta: FiniteMemoryMeta): boolean {
  return a.queryId === meta.queryId && a.claimId === meta.claimId && a.querySha256 === meta.querySha256
    && a.claimTextSha256 === meta.claimTextSha256 && refKey(a.domain) === refKey(meta.domain.ref);
}
function completeOrigins(value: FiniteMemoryOrigins): boolean {
  const closure = new Set(value.closure.map(refKey));
  return value.direct.every(r => closure.has(refKey(r)));
}
function completeRows(value: readonly FiniteLogRow[], ids: readonly string[]): boolean {
  return value.length === ids.length && new Set(value.map(row => row.candidateId)).size === ids.length
    && value.every(row => ids.includes(row.candidateId));
}
const validLog = (p: FiniteLogProbability): boolean => p === 'ZERO' || (Number.isFinite(p) && p <= 0);
function logSum(values: readonly number[]): { maximum: number; logScaledSum: number; total: number } | null {
  const maximum = Math.max(...values);
  if (!Number.isFinite(maximum)) return null;
  let sum = 0, correction = 0;
  for (const value of values) {
    const term = Math.exp(value - maximum) - correction, next = sum + term;
    correction = (next - sum) - term; sum = next;
  }
  const logScaledSum = Math.log(sum), total = maximum + logScaledSum;
  return Number.isFinite(total) ? { maximum, logScaledSum, total } : null;
}
function refusal(reasons: readonly MemoryFeelingSource['reason'][]): FiniteMemoryFailureReason | null {
  if (reasons.includes('revoked')) return 'REVOKED';
  if (reasons.includes('expired')) return 'EXPIRED';
  if (reasons.includes('not-granted')) return 'NOT_GRANTED';
  return null;
}

/** Own-data capture precedes inference. Invalid basic shape/identity throws
 * FINITE_MEMORY_INVALID_INPUT; bound model/source failures return no posterior.
 * Currentness and ancestor completeness are caller declarations, not new grants. */
export function reconstructFiniteMemory(value: FiniteMemoryInput): FiniteMemoryResult {
  const input = capture(value), meta = metadata(input), m = input.observationModel;
  const unavailable = (reason: FiniteMemoryFailureReason): FiniteMemoryResult =>
    frozen({ ...meta, status: 'UNAVAILABLE', reason, posterior: null });
  const zero = (): FiniteMemoryResult => frozen({ ...meta, status: 'ZERO_EVIDENCE', reason: 'MODEL_INCOMPATIBLE', posterior: null });
  if (!sameBinding(input.prior.binding, meta) || (m !== null && (!sameBinding(m.binding, meta)
    || m.observationId !== input.observation.id))) return unavailable('SCOPE_MISMATCH');
  if (m !== null && refKey(m.conditionedOnPrior) !== refKey(input.prior.model)) return unavailable('DEPENDENCE_UNDECLARED');
  const required = uniqueRefs(meta.candidates.flatMap(c => c.sourceRefs));
  if (required.length > FINITE_MEMORY_LIMITS.sources) return unavailable('INVALID_INPUT');
  const byRef = new Map(input.sourceSnapshot.states.map(s => [refKey(s.ref), s]));
  const states = required.map(r => byRef.get(refKey(r)));
  const reasons = states.flatMap(s => s?.access !== 'readable' && s !== undefined ? [s.reason] : []);
  if (input.observation.status === 'UNAVAILABLE') reasons.push(input.observation.reason);
  const denied = refusal(reasons);
  if (denied !== null) return frozen({ ...meta, status: 'REFUSED', reason: denied, posterior: null });
  if (states.some(s => s === undefined)) return unavailable('SOURCE_STATUS_MISSING');
  if (reasons.length) return unavailable('SOURCE_UNAVAILABLE');
  const declaredOrigins = [input.prior.origins, input.observation.origins,
    ...input.domain.candidates.map(c => c.origins), ...(m === null ? [] : [m.origins])];
  if (!declaredOrigins.every(completeOrigins)) return unavailable('MODEL_INCOMPLETE');
  if (input.domain.candidates.some(c => c.role === 'OTHER' ? c.otherDefinition === null : c.otherDefinition !== null))
    return unavailable('MODEL_INCOMPLETE');
  if (m === null) return unavailable('MODEL_MISSING');
  const priorSourceIds = new Set(input.prior.origins.closure.map(r => r.id));
  const traceSourceIds = new Set([...input.observation.origins.closure, ...m.origins.closure].map(r => r.id));
  const shared = [...priorSourceIds].filter(id => traceSourceIds.has(id));
  if (new Set(m.sharedSourceIds).size !== m.sharedSourceIds.length || shared.length !== m.sharedSourceIds.length
    || !shared.every(id => m.sharedSourceIds.includes(id))) return unavailable('DEPENDENCE_UNDECLARED');
  const ids = input.domain.candidates.map(c => c.candidateId);
  if (!completeRows(input.prior.logP, ids) || !completeRows(m.logLikelihood, ids)) return unavailable('MODEL_INCOMPLETE');
  if (![...input.prior.logP, ...m.logLikelihood].every(row => validLog(row.value))) return unavailable('INVALID_INPUT');
  const missing = input.observation.status === 'MISSING';
  if (missing ? m.kind !== 'EXPLICIT_UNINFORMATIVE_MISSING' || m.logLikelihood.some(row => row.value !== 0)
    : m.kind !== 'CONDITIONAL_OBSERVATION_ROW') return unavailable('MODEL_INCOMPATIBLE');
  const finitePrior = input.prior.logP.flatMap(row => row.value === 'ZERO' ? [] : [row.value]);
  if (!finitePrior.length) return zero();
  const priorSum = logSum(finitePrior);
  if (priorSum === null) return unavailable('NUMERICAL_FAILURE');
  if (Math.abs(priorSum.total) > FINITE_MEMORY_LIMITS.normalizationTolerance) return unavailable('MODEL_INCOMPATIBLE');
  const priors = new Map(input.prior.logP.map(row => [row.candidateId, row.value]));
  const likelihoods = new Map(m.logLikelihood.map(row => [row.candidateId, row.value]));
  const active = ids.flatMap(id => {
    const p = priors.get(id)!, l = likelihoods.get(id)!;
    return p === 'ZERO' || l === 'ZERO' ? [] : [{ p, l }];
  });
  if (!active.length) return zero();
  // Center both factors before adding. A common very negative likelihood must
  // not round distinct prior odds into identical joint log weights.
  const priorMaximum = Math.max(...active.map(row => row.p));
  const likelihoodMaximum = Math.max(...active.map(row => row.l));
  const weights: FiniteLogProbability[] = ids.map(id => {
    const p = priors.get(id)!, l = likelihoods.get(id)!;
    return p === 'ZERO' || l === 'ZERO' ? 'ZERO' : (p - priorMaximum) + (l - likelihoodMaximum);
  });
  if (weights.some(v => v !== 'ZERO' && !Number.isFinite(v))) return unavailable('NUMERICAL_FAILURE');
  const nonzero = weights.flatMap(v => v === 'ZERO' ? [] : [v]);
  if (!nonzero.length) return zero();
  const normalizer = logSum(nonzero);
  if (normalizer === null) return unavailable('NUMERICAL_FAILURE');
  const logNormalizer = (priorMaximum + normalizer.total) + likelihoodMaximum;
  if (!Number.isFinite(logNormalizer)) return unavailable('NUMERICAL_FAILURE');
  // Subtract the maximum before the small log-sum; avoid cancellation against logZ.
  const logPosterior: FiniteLogRow[] = weights.map((w, i) => ({ candidateId: ids[i]!,
    value: w === 'ZERO' ? 'ZERO' : (w - normalizer.maximum) - normalizer.logScaledSum }));
  if (logPosterior.some(row => !validLog(row.value))) return unavailable('NUMERICAL_FAILURE');
  const posterior = logPosterior.map(row => ({ candidateId: row.candidateId, logProbability: row.value,
    probability: row.value === 'ZERO' ? 0 : Math.exp(row.value) }));
  const underflowCandidateIds = posterior.filter(row => row.logProbability !== 'ZERO' && row.probability === 0).map(row => row.candidateId);
  if (underflowCandidateIds.length) return frozen({ ...meta, status: 'NUMERICAL_UNDERFLOW', logNormalizer,
    posterior: null, logPosterior, underflowCandidateIds });
  return frozen({ ...meta, status: missing ? 'PRIOR_ONLY' : 'POSTERIOR', logNormalizer, posterior });
}
