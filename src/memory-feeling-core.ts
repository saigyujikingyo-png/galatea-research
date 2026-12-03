import { isProxy } from 'node:util/types';
import type { SourceRef } from './contracts.ts';
import type { MemoryConfidenceAssessment } from './memory-confidence-core.ts';
import type { MemoryHybridResult } from './memory-hybrid-retrieval.ts';

/** Query-level numerical advice only. No source authentication, truth estimate,
 * content disclosure, action selection, clock, callback or retained state. */
export type MemoryFeelingMode = 'categorical' | 'heuristic';
export type MemoryFeelingState = 'have_notes' | 'impression_only' | 'not_found' | 'unavailable' | 'unknown';
export type MemoryFeelingImpression = 'reported' | 'absent' | 'unknown';
export type MemoryFeelingSource = Readonly<{
  ref: Readonly<SourceRef>; access: 'readable' | 'unreadable' | 'unknown';
  reason: 'current' | 'expired' | 'revoked' | 'not-granted' | 'source-unavailable' | 'clock-unavailable' | 'unknown';
}>;
export type MemoryFeelingLookup = Readonly<{
  queryId: string; status: 'not-attempted' | 'completed' | 'unavailable' | 'unknown';
  reason: MemoryHybridResult['reason'] | null; matchedRefs: readonly Readonly<SourceRef>[];
}>;
export type MemoryFeelingRelevance = Readonly<{ queryId: string; assessment: MemoryConfidenceAssessment }>;
export type MemoryFeelingConsult = Readonly<{
  queryId: string;
  status: 'ELIGIBLE' | 'NOT_IDENTIFIED' | 'COST_UNKNOWN' | 'BUDGET_UNKNOWN' | 'CAP_EXCEEDED';
  netValue: number | null; lossScale: number;
  estimatedIncremental: Readonly<{ calls: number | null; tokens: number | null; latencyMs: number | null }>;
}>;
export type MemoryFeelingInput = Readonly<{
  queryId: string; mode: MemoryFeelingMode; demand: number; impression?: MemoryFeelingImpression;
  lookup: MemoryFeelingLookup; notes: readonly MemoryFeelingSource[]; conflict: boolean | null;
  relevance: MemoryFeelingRelevance | null; consult: MemoryFeelingConsult | null;
}>;
export type MemoryFeelingComponent = 'unresolved' | 'conflict' | 'inaccessible';
export type MemoryFeelingAssessment = Readonly<{
  queryId: string; mode: MemoryFeelingMode;
  semantics: 'MEMORY_ACCESS_AND_RELEVANCE_NOT_TRUTH';
  numericalSemantics: 'CATEGORICAL_BASELINE' | 'FIXED_HEURISTIC_NOT_MEASURED_FEELING';
  state: MemoryFeelingState; impression: MemoryFeelingImpression;
  lookupStatus: MemoryFeelingLookup['status']; lookupReason: MemoryFeelingLookup['reason'];
  /** Readable means available to consult, not already displayed or read. */
  readableHints: readonly Readonly<SourceRef>[];
  hintScope: 'query-matched' | 'readable-pool-only' | 'none';
  sourceIssues: readonly MemoryFeelingSource[];
  queryMismatches: readonly ('lookup' | 'relevance' | 'consult')[];
  components: Readonly<Record<MemoryFeelingComponent, number | null>>;
  strain: number; strainBounds: readonly [number, number]; unknownSignals: readonly MemoryFeelingComponent[];
  consultValue: number | null;
  consultReason: 'available' | 'categorical-baseline' | 'no-estimate' | 'query-mismatch'
    | 'lookup-unresolved' | 'not-eligible' | 'cost-unknown' | 'value-unknown' | 'no-readable-source';
}>;

function fail(): never { throw new Error('MEMORY_FEELING_INVALID_INPUT'); }
function record(value: unknown, keys: readonly string[], optional: readonly string[] = []): Record<string, unknown> {
  if (value === null || typeof value !== 'object' || isProxy(value)
    || ![Object.prototype, null].includes(Object.getPrototypeOf(value))) fail();
  const descriptors = Object.getOwnPropertyDescriptors(value), names = Reflect.ownKeys(descriptors);
  if (names.length < keys.length || names.length > keys.length + optional.length) fail();
  const copied: Record<string, unknown> = Object.create(null);
  for (const name of names) {
    if (typeof name !== 'string' || (!keys.includes(name) && !optional.includes(name))) fail();
    const descriptor = descriptors[name]!;
    if (!Object.hasOwn(descriptor, 'value') || !descriptor.enumerable) fail();
    copied[name] = descriptor.value;
  }
  if (!keys.every(key => Object.hasOwn(copied, key))) fail();
  return copied;
}
function array(value: unknown, maximum: number): unknown[] {
  if (!Array.isArray(value) || isProxy(value)) fail();
  const d = Object.getOwnPropertyDescriptors(value), length: unknown = Object.getOwnPropertyDescriptor(value, 'length')?.value;
  if (typeof length !== 'number' || !Number.isSafeInteger(length) || length < 0 || length > maximum
    || Reflect.ownKeys(d).length !== length + 1) fail();
  const copied: unknown[] = [];
  for (let i = 0; i < length; i++) {
    const descriptor = d[String(i)];
    if (!descriptor || !Object.hasOwn(descriptor, 'value') || !descriptor.enumerable) fail();
    copied.push(descriptor.value);
  }
  return copied;
}
function text(value: unknown): string {
  if (typeof value !== 'string' || !value.trim() || value.includes('\0') || Buffer.byteLength(value, 'utf8') > 256
    || Buffer.from(value, 'utf8').toString('utf8') !== value) fail();
  return value;
}
function number(value: unknown, min: number, max: number): number {
  if (typeof value !== 'number' || !Number.isFinite(value) || value < min || value > max) fail();
  return value;
}
function member<const T extends string>(value: unknown, values: readonly T[]): T {
  if (typeof value !== 'string' || !values.includes(value as T)) fail();
  return value as T;
}
function ref(value: unknown): Readonly<SourceRef> {
  const r = record(value, ['id', 'revision']), revision = number(r.revision, 1, Number.MAX_SAFE_INTEGER);
  if (!Number.isSafeInteger(revision)) fail();
  return Object.freeze({ id: text(r.id), revision });
}
const key = (value: Readonly<SourceRef>) => JSON.stringify([value.id, value.revision]);
function refs(value: unknown): readonly Readonly<SourceRef>[] {
  const copied = array(value, 4).map(ref), unique = new Map<string, Readonly<SourceRef>>();
  for (const item of copied) unique.set(key(item), item);
  return Object.freeze([...unique.values()]);
}
function sources(value: unknown): readonly MemoryFeelingSource[] {
  const unique = new Map<string, MemoryFeelingSource>();
  for (const item of array(value, 4)) {
    const r = record(item, ['ref', 'access', 'reason']), sourceRef = ref(r.ref);
    const access = member(r.access, ['readable', 'unreadable', 'unknown']);
    const reason = member(r.reason, ['current', 'expired', 'revoked', 'not-granted', 'source-unavailable', 'clock-unavailable', 'unknown']);
    if ((access === 'readable') !== (reason === 'current')
      || (access === 'unknown' && reason !== 'unknown' && reason !== 'clock-unavailable' && reason !== 'source-unavailable')) fail();
    const previous = unique.get(key(sourceRef));
    if (previous && (previous.access !== access || previous.reason !== reason)) fail();
    unique.set(key(sourceRef), Object.freeze({ ref: sourceRef, access, reason }));
  }
  return Object.freeze([...unique.values()]);
}
function lookup(value: unknown): MemoryFeelingLookup {
  const r = record(value, ['queryId', 'status', 'reason', 'matchedRefs']);
  const status = member(r.status, ['not-attempted', 'completed', 'unavailable', 'unknown']);
  const matchedRefs = refs(r.matchedRefs), reason = r.reason === null ? null
    : member(r.reason, ['accepted', 'empty-index', 'no-lexical-match', 'policy-not-qualified', 'below-threshold']);
  if ((status === 'completed') !== (reason !== null)
    || (reason === 'accepted' ? matchedRefs.length === 0 : matchedRefs.length !== 0)) fail();
  return Object.freeze({ queryId: text(r.queryId), status, reason, matchedRefs });
}
function relevance(value: unknown): MemoryFeelingRelevance | null {
  if (value === null) return null;
  const r = record(value, ['queryId', 'assessment']);
  const a = record(r.assessment, ['semantics', 'pTopRelevant', 'entropyBits', 'terminalAction', 'expectedSupportLoss', 'knownSignals', 'unknownSignals']);
  if (a.semantics !== 'ESTIMATED_TOP_RELEVANCE_NOT_FACTUAL_TRUTH') fail();
  const pTopRelevant = a.pTopRelevant === null ? null : number(a.pTopRelevant, 0, 1);
  const entropyBits = a.entropyBits === null ? null : number(a.entropyBits, 0, 1);
  const terminalAction = member(a.terminalAction, ['answer', 'unknown']);
  const knownSignals = number(a.knownSignals, 0, 5);
  const unknownSignals = array(a.unknownSignals, 5).map(item => member(item,
    ['supportScore', 'margin', 'disagreement', 'coverage', 'sourceFreshness']));
  if (!Number.isInteger(knownSignals) || knownSignals + unknownSignals.length !== 5
    || new Set(unknownSignals).size !== unknownSignals.length || (pTopRelevant === null) !== (entropyBits === null)
    || (pTopRelevant !== null && knownSignals === 0) || (terminalAction === 'answer' && pTopRelevant === null)) fail();
  return Object.freeze({ queryId: text(r.queryId), assessment: Object.freeze({
    semantics: 'ESTIMATED_TOP_RELEVANCE_NOT_FACTUAL_TRUTH', pTopRelevant, entropyBits, terminalAction,
    expectedSupportLoss: number(a.expectedSupportLoss, 0, 1e6), knownSignals, unknownSignals: Object.freeze(unknownSignals),
  }) });
}
function consult(value: unknown): MemoryFeelingConsult | null {
  if (value === null) return null;
  const r = record(value, ['queryId', 'status', 'netValue', 'lossScale', 'estimatedIncremental']);
  const costs = record(r.estimatedIncremental, ['calls', 'tokens', 'latencyMs']);
  const cost = (value: unknown) => value === null ? null : number(value, 0, Number.MAX_SAFE_INTEGER);
  const lossScale = number(r.lossScale, Number.MIN_VALUE, Number.MAX_VALUE);
  return Object.freeze({ queryId: text(r.queryId),
    status: member(r.status, ['ELIGIBLE', 'NOT_IDENTIFIED', 'COST_UNKNOWN', 'BUDGET_UNKNOWN', 'CAP_EXCEEDED']),
    netValue: r.netValue === null ? null : number(r.netValue, -Number.MAX_VALUE, Number.MAX_VALUE), lossScale,
    estimatedIncremental: Object.freeze({ calls: cost(costs.calls), tokens: cost(costs.tokens), latencyMs: cost(costs.latencyMs) }) });
}

/** Pure, single-observation assessment. Input snapshots come from the original
 * assembler: these declarations cannot replace its native grant or final checks. */
export function assessMemoryFeeling(input: MemoryFeelingInput): MemoryFeelingAssessment {
  const r = record(input, ['queryId', 'mode', 'demand', 'lookup', 'notes', 'conflict', 'relevance', 'consult'], ['impression']);
  const queryId = text(r.queryId), mode = member(r.mode, ['categorical', 'heuristic']);
  const demand = number(r.demand, 0, 1), impression = r.impression === undefined ? 'unknown'
    : member(r.impression, ['reported', 'absent', 'unknown']);
  if (r.conflict !== null && typeof r.conflict !== 'boolean') fail();
  // Copy all own data before deriving anything; accessors and proxy traps are not input ports.
  const observed = lookup(r.lookup), notes = sources(r.notes), confidence = relevance(r.relevance), estimate = consult(r.consult);
  const queryMismatches: ('lookup' | 'relevance' | 'consult')[] = [];
  if (observed.queryId !== queryId) queryMismatches.push('lookup');
  if (confidence !== null && confidence.queryId !== queryId) queryMismatches.push('relevance');
  if (estimate !== null && estimate.queryId !== queryId) queryMismatches.push('consult');
  const currentLookup = observed.queryId === queryId ? observed : null;
  const matched = currentLookup?.matchedRefs ?? [], byRef = new Map(notes.map(note => [key(note.ref), note]));
  const matchedSources = matched.map(sourceRef => byRef.get(key(sourceRef))
    ?? Object.freeze({ ref: sourceRef, access: 'unknown' as const, reason: 'unknown' as const }));
  const poolReadable = notes.filter(note => note.access === 'readable').map(note => note.ref);
  const matchedReadable = matchedSources.filter(note => note.access === 'readable').map(note => note.ref);
  const issueMap = new Map<string, MemoryFeelingSource>();
  for (const note of [...notes, ...matchedSources]) if (note.access !== 'readable') issueMap.set(key(note.ref), note);
  const unavailable = currentLookup?.status === 'unavailable'
    || matchedSources.some(note => note.access === 'unreadable')
    || (notes.length > 0 && notes.every(note => note.access === 'unreadable'));
  const noMatch = currentLookup?.status === 'completed'
    && (currentLookup.reason === 'empty-index' || currentLookup.reason === 'no-lexical-match');
  const state: MemoryFeelingState = matchedReadable.length ? 'have_notes' : unavailable ? 'unavailable'
    : impression === 'reported' ? 'impression_only' : noMatch ? 'not_found' : 'unknown';
  const p = confidence?.queryId === queryId ? confidence.assessment.pTopRelevant : null;
  // Rejection means no currently usable result, not that no memory exists. A
  // readable candidate with unknown relevance remains an unknown gap, not zero.
  const unresolved = currentLookup?.status === 'unavailable' ? 1
    : currentLookup?.status !== 'completed' ? null
      : currentLookup.reason !== 'accepted' || (matchedReadable.length === 0 && unavailable) ? 1
        : matchedReadable.length > 0 && p !== null ? 1 - p : null;
  const relevantSources = matchedSources.length ? matchedSources : notes;
  const inaccessible = relevantSources.some(note => note.access === 'unreadable') ? 1
    : !relevantSources.length || relevantSources.some(note => note.access === 'unknown') ? null : 0;
  const components = Object.freeze({ unresolved, conflict: r.conflict === null ? null : r.conflict ? 1 : 0, inaccessible });
  const weighted = [['unresolved', 0.5], ['conflict', 0.25], ['inaccessible', 0.25]] as const;
  const unknownSignals = Object.freeze(weighted.flatMap(([name]) => components[name] === null ? [name] : []));
  const lower = mode === 'categorical' ? 0 : demand * weighted.reduce((sum, [name, weight]) => sum + weight * (components[name] ?? 0), 0);
  const upper = mode === 'categorical' ? 0 : demand * weighted.reduce((sum, [name, weight]) => sum + weight * (components[name] ?? 1), 0);
  let consultReason: MemoryFeelingAssessment['consultReason'] = 'available';
  if (estimate === null) consultReason = 'no-estimate';
  else if (estimate.queryId !== queryId || currentLookup === null) consultReason = 'query-mismatch';
  else if (currentLookup.status === 'unknown' || currentLookup.status === 'unavailable') consultReason = 'lookup-unresolved';
  else if (estimate.status !== 'ELIGIBLE') consultReason = 'not-eligible';
  else if (Object.values(estimate.estimatedIncremental).some(value => value === null)) consultReason = 'cost-unknown';
  else if (estimate.netValue === null) consultReason = 'value-unknown';
  else if (!poolReadable.length) consultReason = 'no-readable-source';
  let consultValue: number | null = null;
  if (consultReason === 'available' && estimate !== null && estimate.netValue !== null) {
    // Compare first so even a finite value / subnormal scale cannot overflow.
    consultValue = estimate.netValue >= estimate.lossScale ? 1 : estimate.netValue <= -estimate.lossScale ? -1
      : estimate.netValue / estimate.lossScale;
    if (mode === 'categorical') { consultValue = 0; consultReason = 'categorical-baseline'; }
  }
  return Object.freeze({ queryId, mode, semantics: 'MEMORY_ACCESS_AND_RELEVANCE_NOT_TRUTH',
    numericalSemantics: mode === 'categorical' ? 'CATEGORICAL_BASELINE' : 'FIXED_HEURISTIC_NOT_MEASURED_FEELING',
    state, impression, lookupStatus: currentLookup?.status ?? 'unknown', lookupReason: currentLookup?.reason ?? null,
    readableHints: Object.freeze(matchedReadable.length ? matchedReadable : poolReadable),
    hintScope: matchedReadable.length ? 'query-matched' : poolReadable.length ? 'readable-pool-only' : 'none',
    sourceIssues: Object.freeze([...issueMap.values()]), queryMismatches: Object.freeze(queryMismatches), components,
    strain: (lower + upper) / 2, strainBounds: Object.freeze([lower, upper] as const), unknownSignals, consultValue, consultReason });
}
