import type { SourceRef } from './contracts.ts';
import type { ConceptRetrieval, ConceptSnapshot } from './memory-concept-core.ts';
import type { FusionHybridSignal } from './multimodal-memory-fusion.ts';

/** Numerical ranking of a caller-owned, already authorized pool. Neither the index,
 * a fitted policy nor a returned ref grants access or proves a fact is current. */
export const MEMORY_EMBEDDING_SIZE = 384;
export const MEMORY_HYBRID_FEATURE_SCHEMA = 'memory-hybrid-bm25-dense-metadata-v1';
export const MEMORY_HYBRID_SIGNAL_FEATURE_SCHEMA = 'memory-hybrid-bm25-dense-metadata-query-signals-v2';
export const MEMORY_HYBRID_TEMPORAL_FEATURE_SCHEMA = 'memory-hybrid-bm25-dense-metadata-query-signals-temporal-v3';
export type MemoryLanguage = 'zh' | 'en' | 'ja' | 'mixed' | 'unknown';
/** Integer UTC epoch days, inclusive at both ends. A null endpoint is explicitly
 * unbounded; a null/absent whole interval is unknown, not always valid. */
export type MemoryHybridValidity = Readonly<{ fromDay: number | null; throughDay: number | null }>;
export type MemoryHybridCandidate = Readonly<{
  ref: Readonly<SourceRef>; text: string; language: MemoryLanguage;
  embedding: readonly number[] | Float32Array;
  metadata: Readonly<{ recordedAtMs: number | null; importance: number | null; sourceReliability: number | null }>;
  validity?: MemoryHybridValidity | null;
}>;
export type MemoryHybridQuery = Readonly<{
  text: string; embedding: readonly number[] | Float32Array; limit: number; asOfMs: number;
  signals?: readonly MemoryHybridQuerySignal[];
  /** Historical reference day, separate from the corpus-read/recency clock asOfMs. */
  referenceDay?: number | null;
}>;
/** Query-relative numeric support for an exact already-approved ref. Null is
 * unavailable; observed zero is a separate learned input through its known bit. */
export type MemoryHybridQuerySignal = Readonly<{
  ref: Readonly<SourceRef>; conceptAssociation: number | null;
  /** Presence of an explicit conflict declaration, never probability of truth. */
  conflictSupport: number | null; multimodalScore: number | null;
  coverage: number | null; disagreement: number | null;
}>;
export type MemoryHybridPoolKind = 'full-2000' | 'full-10000' | 'native-4';
export type MemoryHybridV2Selection = Readonly<{ version: 2; poolKind: MemoryHybridPoolKind }>;
export type MemoryHybridPoolV3 = Readonly<{ kind: 'full'; expectedSize: number }> | Readonly<{ kind: 'native-4' }>;
export type MemoryHybridV3Selection = Readonly<{ version: 3; pool: MemoryHybridPoolV3 }>;
export type MemoryHybridMode = 'lexical' | 'dense' | 'hybrid';
export type MemoryHybridIndex = Readonly<{ size: number; embeddingSize: 384; tokenizer: string }>;
export type MemoryHybridDevelopmentExample = Readonly<{
  familyId: string; partition: 'fit' | 'calibration'; query: MemoryHybridQuery;
  relevantRefs: readonly Readonly<SourceRef>[];
}>;
/** The native index is this query's complete eligible pool, not a global index
 * whose scores or runner-up gap can be reused after narrowing the grant. */
export type MemoryHybridPooledDevelopmentExample = MemoryHybridDevelopmentExample & Readonly<{ index: MemoryHybridIndex }>;
export type MemoryHybridFitOptions = Readonly<{
  epochs: number; learningRate: number; l2: number; maxNegativesPerQuery: number;
  minimumAnswerableCoverage: number; minimumNoAnswerRejection: number; maximumWrongTopRate: number;
}>;
export type MemoryHybridV2FitOptions = MemoryHybridFitOptions & MemoryHybridV2Selection;
export type MemoryHybridV3FitOptions = MemoryHybridFitOptions & MemoryHybridV3Selection;
type AnyFitOptions = MemoryHybridFitOptions | MemoryHybridV2FitOptions | MemoryHybridV3FitOptions;
export type MemoryHybridCalibrationCounts = Readonly<{
  queries: number; answerable: number; unanswerable: number; accepted: number;
  correctTop: number; wrongTop: number; rejectedUnanswerable: number;
  correctAnswerableCoverage: number; noAnswerRejection: number; wrongTopRate: number | null;
}>;
export type MemoryHybridCalibration = Readonly<{
  status: 'QUALIFIED' | 'NO_QUALIFIED_POLICY'; minimumTopScore: number | null; minimumGap: number | null;
  counts: MemoryHybridCalibrationCounts | null;
}>;
export type MemoryHybridPolicy = Readonly<{
  version: 1; featureSchema: typeof MEMORY_HYBRID_FEATURE_SCHEMA;
  coefficients: readonly number[]; centers: readonly number[]; scales: readonly number[];
  calibration: Readonly<Record<MemoryHybridMode, MemoryHybridCalibration>>;
}>;
export type MemoryHybridPolicyV2 = Readonly<Omit<MemoryHybridPolicy, 'version' | 'featureSchema'> & {
  version: 2; featureSchema: typeof MEMORY_HYBRID_SIGNAL_FEATURE_SCHEMA; poolKind: MemoryHybridPoolKind;
}>;
export type MemoryHybridPolicyV3 = Readonly<Omit<MemoryHybridPolicy, 'version' | 'featureSchema'> & {
  version: 3; featureSchema: typeof MEMORY_HYBRID_TEMPORAL_FEATURE_SCHEMA; pool: MemoryHybridPoolV3;
}>;
type AnyPolicy = MemoryHybridPolicy | MemoryHybridPolicyV2 | MemoryHybridPolicyV3;
export type MemoryHybridRankOptions = Readonly<{ mode: MemoryHybridMode; policy?: MemoryHybridPolicy; version?: 1 }>
  | Readonly<{ mode: MemoryHybridMode; policy?: MemoryHybridPolicyV2 } & MemoryHybridV2Selection>
  | Readonly<{ mode: MemoryHybridMode; policy?: MemoryHybridPolicyV3 } & MemoryHybridV3Selection>;
export type MemoryHybridHit = Readonly<{
  ref: Readonly<SourceRef>; score: number; lexicalScore: number; denseScore: number;
}>;
export type MemoryHybridResult = Readonly<{
  status: 'accepted' | 'rejected';
  reason: 'accepted' | 'empty-index' | 'no-lexical-match' | 'policy-not-qualified' | 'below-threshold';
  calibrated: boolean; hits: readonly MemoryHybridHit[]; ranked: readonly MemoryHybridHit[];
  topScore: number | null; scoreGap: number | null;
}>;
export type MemoryHybridFitResult<P extends AnyPolicy = MemoryHybridPolicy> = Readonly<{
  status: MemoryHybridCalibration['status']; policy: P;
  report: Readonly<{
    fitQueries: number; calibrationQueries: number; fitPairs: number; fitFamilies: number; calibrationFamilies: number;
    optimizerSteps: number; initialLoss: number; finalLoss: number; coefficientL2Delta: number;
    features: readonly string[]; metadataAvailable: Readonly<{ recordedAtMs: number; importance: number; sourceReliability: number }>;
    options: AnyFitOptions;
    calibration: Readonly<Record<MemoryHybridMode, MemoryHybridCalibration>>; interpretation: string;
    v3?: Readonly<{
      negativeSampling: Readonly<{ method: 'HALF_HARD_HALF_STABLE_REF_STRATA'; maximumPerQuery: number;
        hardPairs: number; backgroundPairs: number }>;
      feasibility: Readonly<Record<MemoryHybridMode, Readonly<{ answerable: number; unanswerable: number;
        correctTopWithoutRejection: number; maximumCorrectAnswerableCoverage: number; requiredCorrectTop: number;
        failureReason: 'RANKING_CEILING' | 'NO_FEASIBLE_THRESHOLD' | null }>>>;
    }>;
  }>;
}>;

const FEATURES = ['logBm25', 'denseCosine', 'queryCoverage', 'recencyLogDays', 'recencyKnown',
  'importance', 'importanceKnown', 'sourceReliability', 'sourceReliabilityKnown'] as const;
const SIGNALS = ['conceptAssociation', 'conflictSupport', 'multimodalScore', 'coverage', 'disagreement'] as const;
const SIGNAL_FEATURES = [...FEATURES, ...SIGNALS.flatMap(name => [name, name + 'Known'])];
const TEMPORAL_FEATURES = [...SIGNAL_FEATURES, 'referenceDayKnown', 'validityKnown', 'inValidityInterval', 'beforeStartLogDays', 'afterEndLogDays'];
type Selection = Readonly<{ version: 1 }> | MemoryHybridV2Selection | MemoryHybridV3Selection;
function copyPool(value: unknown): MemoryHybridPoolV3 {
  requireValue(value !== null && typeof value === 'object' && !Array.isArray(value), 'POOL');
  const pool = value as Record<string, unknown>;
  if (pool.kind === 'native-4') { requireValue(Object.keys(pool).length === 1, 'POOL'); return { kind: 'native-4' }; }
  requireValue(pool.kind === 'full' && Object.keys(pool).length === 2 && Number.isSafeInteger(pool.expectedSize)
    && (pool.expectedSize as number) >= 1 && (pool.expectedSize as number) <= 10_000, 'POOL');
  return { kind: 'full', expectedSize: pool.expectedSize as number };
}
function samePool(left: MemoryHybridPoolV3, right: MemoryHybridPoolV3): boolean {
  return left?.kind === right.kind && (left.kind !== 'full' || (right.kind === 'full' && left.expectedSize === right.expectedSize));
}
function selection(version: unknown, poolKind: unknown, pool: unknown = undefined): Selection {
  if (version === 3) { requireValue(poolKind === undefined, 'VERSION'); return { version: 3, pool: copyPool(pool) }; }
  requireValue(pool === undefined, 'VERSION');
  if (version === undefined || version === 1) { requireValue(poolKind === undefined, 'VERSION'); return { version: 1 }; }
  requireValue(version === 2 && ['full-2000', 'full-10000', 'native-4'].includes(poolKind as string), 'VERSION');
  return { version: 2, poolKind: poolKind as MemoryHybridPoolKind };
}
const featureNames = (selected: Selection) => selected.version === 1 ? FEATURES : selected.version === 2 ? SIGNAL_FEATURES : TEMPORAL_FEATURES;
const LANGUAGES = new Set<MemoryLanguage>(['zh', 'en', 'ja', 'mixed', 'unknown']);
const MODES: readonly MemoryHybridMode[] = ['lexical', 'dense', 'hybrid'];
const segmenters = ['zh', 'en', 'ja'].map(language => new Intl.Segmenter(language, { granularity: 'word' }));
const freeze = <T>(value: T): T => {
  if (value !== null && typeof value === 'object') {
    for (const child of Object.values(value)) freeze(child);
    Object.freeze(value);
  }
  return value;
};
function requireValue(condition: unknown, code: string): asserts condition {
  if (!condition) throw new Error('MEMORY_HYBRID_' + code);
}
const finite = (value: unknown): value is number => typeof value === 'number' && Number.isFinite(value);
const unit = (value: unknown): value is number => finite(value) && value >= 0 && value <= 1;
const timestamp = (value: unknown): value is number => Number.isSafeInteger(value) && (value as number) >= 0;
const epochDay = (value: unknown): value is number => Number.isSafeInteger(value) && Math.abs(value as number) <= 100_000_000;
function copyValidity(value: MemoryHybridValidity | null | undefined): MemoryHybridValidity | null {
  if (value === null || value === undefined) return null;
  requireValue(typeof value === 'object' && !Array.isArray(value) && Object.keys(value).length === 2
    && (value.fromDay === null || epochDay(value.fromDay)) && (value.throughDay === null || epochDay(value.throughDay))
    && (value.fromDay === null || value.throughDay === null || value.fromDay <= value.throughDay), 'VALIDITY');
  return Object.freeze({ fromDay: value.fromDay, throughDay: value.throughDay });
}
const refKey = (ref: Readonly<SourceRef>) => JSON.stringify([ref.id, ref.revision]);
function copyRef(ref: Readonly<SourceRef>): Readonly<SourceRef> {
  requireValue(ref && typeof ref.id === 'string' && ref.id.length > 0 && ref.id.length <= 128
    && !ref.id.includes('\0') && Number.isSafeInteger(ref.revision) && ref.revision >= 1, 'REF');
  return Object.freeze({ id: ref.id, revision: ref.revision });
}
function checkedText(text: string, maximum: number): string {
  requireValue(typeof text === 'string' && text.trim().length > 0 && text.length <= maximum
    && !text.includes('\0'), 'TEXT');
  return text.normalize('NFKC').toLowerCase();
}
function vector(input: readonly number[] | Float32Array): Float32Array {
  requireValue((Array.isArray(input) || input instanceof Float32Array) && input.length === MEMORY_EMBEDDING_SIZE, 'EMBEDDING_SIZE');
  let norm = 0;
  for (const value of input) { requireValue(finite(value), 'EMBEDDING_FINITE'); norm += value * value; }
  requireValue(Math.abs(norm - 1) <= 0.002, 'EMBEDDING_UNIT_NORM');
  // Copy and normalize the small float-rounding residue, never a zero or arbitrary vector.
  const scale = Math.sqrt(norm);
  return Float32Array.from(input, value => value / scale);
}
/** ICU word segmentation plus literal CJK bigrams. These are lexical features,
 * not language inference, translations, concept labels or semantic evidence. */
export function memoryLexicalTerms(text: string): Map<string, number> {
  const counts = new Map<string, number>();
  for (const segmenter of segmenters) {
    const local = new Map<string, number>();
    for (const part of segmenter.segment(text)) if (part.isWordLike) {
      const key = 'w:' + part.segment;
      local.set(key, (local.get(key) ?? 0) + 1);
    }
    // Avoid counting the same English token three times. Retain segmentation
    // alternatives when the dictionaries split a CJK string differently.
    for (const [key, count] of local) counts.set(key, Math.max(counts.get(key) ?? 0, count));
  }
  for (const run of text.matchAll(/[\p{Script=Han}\p{Script=Hiragana}\p{Script=Katakana}]+/gu)) {
    const characters = Array.from(run[0]);
    for (let i = 1; i < characters.length; i++) {
      const key = 'c:' + characters[i - 1]! + characters[i]!;
      counts.set(key, (counts.get(key) ?? 0) + 1);
    }
  }
  return counts;
}
type Document = { ref: Readonly<SourceRef>; embedding: Float32Array; length: number;
  metadata: MemoryHybridCandidate['metadata']; validity: MemoryHybridValidity | null };
type IndexData = { documents: Document[]; postings: Map<string, Array<{ ordinal: number; count: number }>>;
  averageLength: number; refs: Map<string, number> };
const indices = new WeakMap<MemoryHybridIndex, IndexData>();
function owned(index: MemoryHybridIndex): IndexData {
  const value = indices.get(index); requireValue(value, 'INDEX'); return value;
}
function checkPool(data: IndexData, selected: Selection): void {
  if (selected.version === 3) {
    requireValue(selected.pool.kind === 'native-4' ? data.documents.length <= 4
      : data.documents.length === selected.pool.expectedSize, 'POOL_SIZE'); return;
  }
  if (selected.version === 1 || data.documents.length === 0) return;
  requireValue(selected.poolKind === 'native-4' ? data.documents.length <= 4
    : data.documents.length === (selected.poolKind === 'full-2000' ? 2000 : 10_000), 'POOL_KIND');
}
function querySignals(data: IndexData, query: MemoryHybridQuery, selected: Selection): Map<number, MemoryHybridQuerySignal> {
  const out = new Map<number, MemoryHybridQuerySignal>();
  if (selected.version === 1) { requireValue(query.signals === undefined, 'SIGNALS_REQUIRE_V2'); return out; }
  if (query.signals === undefined) return out;
  requireValue(Array.isArray(query.signals) && query.signals.length <= data.documents.length, 'SIGNALS');
  for (const signal of query.signals) {
    const ordinal = data.refs.get(refKey(copyRef(signal.ref)));
    requireValue(ordinal !== undefined, 'SIGNAL_REF_OUTSIDE_POOL');
    requireValue(!out.has(ordinal) && SIGNALS.every(name => signal[name] === null || unit(signal[name])), 'SIGNALS');
    out.set(ordinal, signal);
  }
  return out;
}
export function buildMemoryHybridIndex(candidates: readonly MemoryHybridCandidate[]): MemoryHybridIndex {
  requireValue(Array.isArray(candidates) && candidates.length <= 10_000, 'CANDIDATE_LIMIT');
  const documents: Document[] = [], postings: IndexData['postings'] = new Map(), refs = new Map<string, number>();
  let totalLength = 0;
  for (const candidate of candidates) {
    const ref = copyRef(candidate.ref), key = refKey(ref), ordinal = documents.length;
    requireValue(!refs.has(key) && LANGUAGES.has(candidate.language), 'CANDIDATE');
    const terms = memoryLexicalTerms(checkedText(candidate.text, 4096)), metadata = candidate.metadata;
    requireValue(metadata && (metadata.recordedAtMs === null || timestamp(metadata.recordedAtMs))
      && (metadata.importance === null || unit(metadata.importance))
      && (metadata.sourceReliability === null || unit(metadata.sourceReliability)), 'METADATA');
    let length = 0;
    for (const [term, count] of terms) {
      const list = postings.get(term) ?? [];
      list.push({ ordinal, count }); postings.set(term, list); length += count;
    }
    totalLength += length; refs.set(key, ordinal);
    documents.push({ ref, embedding: vector(candidate.embedding), length, validity: copyValidity(candidate.validity), metadata: Object.freeze({
      recordedAtMs: metadata.recordedAtMs, importance: metadata.importance, sourceReliability: metadata.sourceReliability }) });
  }
  const index = Object.freeze({ size: documents.length, embeddingSize: MEMORY_EMBEDDING_SIZE,
    tokenizer: 'Intl.Segmenter(zh,en,ja)+CJK2;ICU=' + process.versions.icu });
  indices.set(index, { documents, postings, averageLength: documents.length ? totalLength / documents.length : 0, refs });
  return index;
}

/** Project actual numeric core outputs onto this already-approved pool only.
 * Snapshot conflicts are declarations, not fact judgements. Upstream callers
 * retain source/currentness checks; this mapping creates no authority. */
export function mapMemoryHybridQuerySignals(index: MemoryHybridIndex, input: Readonly<{
  asOfMs: number; concept?: ConceptRetrieval; conceptSnapshot?: ConceptSnapshot;
  multimodal?: readonly FusionHybridSignal[];
  multimodalRefs?: readonly Readonly<{ id: string; ref: Readonly<SourceRef> }>[];
}>): readonly MemoryHybridQuerySignal[] {
  const data = owned(index);
  requireValue(timestamp(input.asOfMs), 'SIGNAL_TIME');
  const values = data.documents.map(document => ({ ref: document.ref, conceptAssociation: null as number | null,
    conflictSupport: null as number | null, multimodalScore: null as number | null,
    coverage: null as number | null, disagreement: null as number | null }));
  if (input.concept !== undefined) {
    requireValue(input.concept.asOf === input.asOfMs, 'SIGNAL_TIME');
    const seen = new Set<string>();
    for (const candidate of input.concept.candidates) {
      const key = refKey(copyRef(candidate.ref));
      requireValue(!seen.has(key), 'SIGNAL_DUPLICATE'); seen.add(key);
      const ordinal = data.refs.get(key); if (ordinal === undefined) continue;
      if (input.concept.calibrationStatus === 'CALIBRATED_ON_DEV' && input.concept.seedConceptId !== null) {
        // Finite diffusion can accumulate a few ulps at the closed interval ends.
        requireValue(finite(candidate.associationScore) && candidate.associationScore >= -1e-12
          && candidate.associationScore <= 1 + 1e-12, 'SIGNAL_SOURCE');
        values[ordinal]!.conceptAssociation = Math.max(0, Math.min(1, candidate.associationScore));
      }
    }
  }
  if (input.conceptSnapshot !== undefined) {
    const snapshot = input.conceptSnapshot;
    requireValue(snapshot.asOf === input.asOfMs, 'SIGNAL_TIME');
    const members = new Set<string>();
    for (const node of snapshot.concepts) for (const member of node.members) {
      const key = refKey(copyRef(member.ref)), ordinal = data.refs.get(key);
      if (ordinal !== undefined) { members.add(key); values[ordinal]!.conflictSupport = 0; }
    }
    for (const node of snapshot.concepts) for (const conflict of node.conflicts) {
      requireValue(conflict.basis === 'DECLARED_ONLY', 'SIGNAL_SOURCE');
      const left = refKey(copyRef(conflict.left)), right = refKey(copyRef(conflict.right));
      if (members.has(left) && members.has(right)) {
        values[data.refs.get(left)!]!.conflictSupport = 1;
        values[data.refs.get(right)!]!.conflictSupport = 1;
      }
    }
  }
  requireValue((input.multimodal === undefined) === (input.multimodalRefs === undefined), 'SIGNAL_BINDING');
  if (input.multimodal !== undefined && input.multimodalRefs !== undefined) {
    const bindings = new Map<string, number>(), bound = new Set<number>();
    for (const binding of input.multimodalRefs) {
      const ordinal = data.refs.get(refKey(copyRef(binding.ref)));
      requireValue(ordinal !== undefined, 'SIGNAL_REF_OUTSIDE_POOL');
      requireValue(typeof binding.id === 'string' && binding.id.length > 0
        && !bindings.has(binding.id) && !bound.has(ordinal), 'SIGNAL_BINDING');
      bindings.set(binding.id, ordinal); bound.add(ordinal);
    }
    const seen = new Set<string>();
    for (const hit of input.multimodal) {
      const ordinal = bindings.get(hit.id);
      requireValue(ordinal !== undefined && !seen.has(hit.id), 'SIGNAL_BINDING'); seen.add(hit.id);
      requireValue((hit.multimodalScore === null || unit(hit.multimodalScore))
        && unit(hit.coverage) && unit(hit.disagreement), 'SIGNAL_SOURCE');
      if (hit.multimodalScore !== null) Object.assign(values[ordinal]!, {
        multimodalScore: hit.multimodalScore, coverage: hit.coverage, disagreement: hit.disagreement });
    }
  }
  return freeze(values.filter(value => SIGNALS.some(name => value[name] !== null)));
}
type Scored = { ordinal: number; lexicalScore: number; denseScore: number; features: number[] };
function score(data: IndexData, query: MemoryHybridQuery, selected: Selection): Scored[] {
  checkPool(data, selected);
  const signals = querySignals(data, query, selected);
  const terms = memoryLexicalTerms(checkedText(query.text, 256)), embedding = vector(query.embedding);
  requireValue(Number.isSafeInteger(query.limit) && query.limit >= 1 && query.limit <= 100 && timestamp(query.asOfMs), 'QUERY');
  const referenceDay = query.referenceDay ?? null;
  requireValue(selected.version === 3 ? referenceDay === null || epochDay(referenceDay) : query.referenceDay === undefined, 'REFERENCE_DAY');
  const lexical = new Float64Array(data.documents.length), matches = new Uint32Array(data.documents.length);
  for (const term of terms.keys()) {
    const list = data.postings.get(term); if (!list) continue;
    const idf = Math.log(1 + (data.documents.length - list.length + 0.5) / (list.length + 0.5));
    for (const { ordinal, count } of list) {
      const lengthRatio = data.averageLength === 0 ? 0 : data.documents[ordinal]!.length / data.averageLength;
      lexical[ordinal]! += idf * count * 2.2 / (count + 1.2 * (0.25 + 0.75 * lengthRatio));
      matches[ordinal]!++;
    }
  }
  return data.documents.map((document, ordinal) => {
    let denseScore = 0;
    for (let dimension = 0; dimension < MEMORY_EMBEDDING_SIZE; dimension++) denseScore += document.embedding[dimension]! * embedding[dimension]!;
    denseScore = Math.max(-1, Math.min(1, denseScore));
    const { recordedAtMs, importance, sourceReliability } = document.metadata;
    requireValue(recordedAtMs === null || recordedAtMs <= query.asOfMs, 'FUTURE_RECORD');
    const features = [Math.log1p(lexical[ordinal]!), denseScore, terms.size ? matches[ordinal]! / terms.size : 0,
      recordedAtMs === null ? 0 : -Math.log1p((query.asOfMs - recordedAtMs) / 86_400_000), recordedAtMs === null ? 0 : 1,
      importance ?? 0, importance === null ? 0 : 1, sourceReliability ?? 0, sourceReliability === null ? 0 : 1];
    if (selected.version !== 1) for (const name of SIGNALS) {
      const value = signals.get(ordinal)?.[name] ?? null;
      features.push(value ?? 0, value === null ? 0 : 1);
    }
    if (selected.version === 3) {
      const interval = document.validity, known = referenceDay !== null && interval !== null;
      const before = known && interval.fromDay !== null ? Math.max(0, interval.fromDay - referenceDay) : 0;
      const after = known && interval.throughDay !== null ? Math.max(0, referenceDay - interval.throughDay) : 0;
      features.push(referenceDay === null ? 0 : 1, interval === null ? 0 : 1, known && before === 0 && after === 0 ? 1 : 0,
        -Math.log1p(before), -Math.log1p(after));
    }
    return { ordinal, lexicalScore: lexical[ordinal]!, denseScore, features };
  });
}
const sigmoid = (value: number) => value >= 0 ? 1 / (1 + Math.exp(-value)) : Math.exp(value) / (1 + Math.exp(value));
function modelScore(features: readonly number[], policy: Pick<MemoryHybridPolicy, 'coefficients' | 'centers' | 'scales'>): number {
  let logit = policy.coefficients[0]!;
  for (let i = 0; i < features.length; i++) logit += policy.coefficients[i + 1]! * (features[i]! - policy.centers[i]!) / policy.scales[i]!;
  requireValue(finite(logit), 'NUMERIC'); return sigmoid(logit);
}
type Ranked = Scored & { score: number };
function rank(rows: readonly Scored[], mode: MemoryHybridMode, policy?: AnyPolicy): Ranked[] {
  return rows.filter(row => mode !== 'lexical' || row.lexicalScore > 0).map(row => ({ ...row,
    score: mode === 'lexical' ? row.lexicalScore : mode === 'dense' ? row.denseScore : modelScore(row.features, policy!) }))
    .sort((a, b) => b.score - a.score || a.ordinal - b.ordinal);
}
function checkedPolicy(policy: AnyPolicy, selected: Selection): void {
  requireValue(policy?.version === selected.version && (selected.version === 1
    ? policy.featureSchema === MEMORY_HYBRID_FEATURE_SCHEMA
    : selected.version === 2 ? policy.version === 2 && policy.featureSchema === MEMORY_HYBRID_SIGNAL_FEATURE_SCHEMA && policy.poolKind === selected.poolKind
      : policy.version === 3 && policy.featureSchema === MEMORY_HYBRID_TEMPORAL_FEATURE_SCHEMA && samePool(copyPool(policy.pool), selected.pool)), 'POLICY');
  const count = featureNames(selected).length;
  for (const [values, length] of [[policy.coefficients, count + 1], [policy.centers, count],
    [policy.scales, count]] as const)
    requireValue(Array.isArray(values) && values.length === length && values.every(finite), 'POLICY');
  requireValue(policy.scales.every(value => value > 0), 'POLICY');
  for (const mode of MODES) {
    const c = policy.calibration?.[mode];
    requireValue(c && ((c.status === 'QUALIFIED' && finite(c.minimumTopScore) && finite(c.minimumGap) && c.minimumGap >= 0)
      || (c.status === 'NO_QUALIFIED_POLICY' && c.minimumTopScore === null && c.minimumGap === null)), 'POLICY');
  }
}
export function rankMemoryHybrid(index: MemoryHybridIndex, query: MemoryHybridQuery,
  options: MemoryHybridRankOptions): MemoryHybridResult {
  requireValue(MODES.includes(options.mode), 'MODE');
  const selected = selection(options.version, 'poolKind' in options ? options.poolKind : undefined, 'pool' in options ? options.pool : undefined);
  if (options.policy !== undefined) checkedPolicy(options.policy, selected);
  requireValue(options.mode !== 'hybrid' || options.policy !== undefined, 'POLICY_REQUIRED');
  const data = owned(index), ordered = rank(score(data, query, selected), options.mode, options.policy);
  const topScore = ordered[0]?.score ?? null, scoreGap = ordered.length > 1 ? ordered[0]!.score - ordered[1]!.score : ordered.length ? 0 : null;
  const ranked = ordered.slice(0, query.limit).map(row => Object.freeze({ ref: data.documents[row.ordinal]!.ref,
    score: row.score, lexicalScore: row.lexicalScore, denseScore: row.denseScore }));
  const calibration = options.policy?.calibration[options.mode];
  const reason: MemoryHybridResult['reason'] = !data.documents.length ? 'empty-index' : !ordered.length ? 'no-lexical-match'
    : calibration?.status === 'NO_QUALIFIED_POLICY' ? 'policy-not-qualified'
      : calibration && (topScore! < calibration.minimumTopScore! || scoreGap! < calibration.minimumGap!) ? 'below-threshold' : 'accepted';
  const hits = reason === 'accepted' ? ranked.filter(hit => !calibration || hit.score >= calibration.minimumTopScore!) : [];
  return freeze({ status: reason === 'accepted' ? 'accepted' : 'rejected', reason,
    calibrated: calibration?.status === 'QUALIFIED', hits, ranked, topScore, scoreGap });
}

export type MemoryRankObservation = Readonly<{ top: number | null; gap: number; answerable: boolean; correct: boolean }>;
/** The same observed-score/gap calibration used by the hybrid fitter. Scores may
 * be signed logits; a missing top is an abstention, never a zero-valued score. */
export function calibrateMemoryRankObservations(observations: readonly MemoryRankObservation[],
  options: Pick<MemoryHybridFitOptions, 'minimumAnswerableCoverage' | 'minimumNoAnswerRejection' | 'maximumWrongTopRate'>): MemoryHybridCalibration {
  requireValue(unit(options.minimumAnswerableCoverage) && options.minimumAnswerableCoverage > 0
    && unit(options.minimumNoAnswerRejection) && unit(options.maximumWrongTopRate), 'CALIBRATION_OPTIONS');
  requireValue(Array.isArray(observations) && observations.every((row: MemoryRankObservation) => row !== null
    && typeof row === 'object' && (row.top === null || finite(row.top)) && finite(row.gap) && row.gap >= 0
    && typeof row.answerable === 'boolean' && typeof row.correct === 'boolean'
    && (!row.correct || (row.answerable && row.top !== null)) && (row.top !== null || row.gap === 0)), 'CALIBRATION_OBSERVATIONS');
  requireValue(observations.some(row => row.answerable) && observations.some(row => !row.answerable), 'CALIBRATION_CLASSES');
  const tops = [...new Set(observations.flatMap(row => row.top === null ? [] : [row.top]))].sort((a, b) => a - b);
  const gaps = [...new Set([0, ...observations.map(row => row.gap)])].sort((a, b) => b - a);
  const ordered = [...observations].sort((a, b) => b.gap - a.gap);
  const answerable = observations.filter(row => row.answerable).length, unanswerable = observations.length - answerable;
  let best: MemoryHybridCalibration | null = null;
  // Exact observed-score grid with a gap sweep: quadratic rather than cubic in queries.
  for (const minimumTopScore of tops) {
    let cursor = 0, accepted = 0, correctTop = 0, wrongTop = 0, acceptedUnanswerable = 0;
    for (const minimumGap of gaps) {
      while (cursor < ordered.length && ordered[cursor]!.gap >= minimumGap) {
        const row = ordered[cursor++]!;
        if (row.top !== null && row.top >= minimumTopScore) {
          accepted++; if (row.correct) correctTop++; else wrongTop++;
          if (!row.answerable) acceptedUnanswerable++;
        }
      }
      const rejectedUnanswerable = unanswerable - acceptedUnanswerable;
      const report: MemoryHybridCalibrationCounts = { queries: observations.length, answerable, unanswerable, accepted,
        correctTop, wrongTop, rejectedUnanswerable, correctAnswerableCoverage: correctTop / answerable,
        noAnswerRejection: rejectedUnanswerable / unanswerable, wrongTopRate: accepted ? wrongTop / accepted : null };
      if (report.correctAnswerableCoverage < options.minimumAnswerableCoverage || report.noAnswerRejection < options.minimumNoAnswerRejection
        || report.wrongTopRate === null || report.wrongTopRate > options.maximumWrongTopRate) continue;
      const previous = best?.counts;
      if (!previous || report.correctTop > previous.correctTop
        || (report.correctTop === previous.correctTop && report.wrongTop < previous.wrongTop)
        || (report.correctTop === previous.correctTop && report.wrongTop === previous.wrongTop
          && (minimumTopScore > best!.minimumTopScore! || (minimumTopScore === best!.minimumTopScore! && minimumGap > best!.minimumGap!))))
        best = { status: 'QUALIFIED', minimumTopScore, minimumGap, counts: report };
    }
  }
  return best ?? { status: 'NO_QUALIFIED_POLICY', minimumTopScore: null, minimumGap: null, counts: null };
}
/** Fit supervision and threshold calibration are different family partitions.
 * No evaluation labels, default fusion weights or fixed cosine-as-confidence cutoff. */
export function fitMemoryHybridPolicy(index: MemoryHybridIndex, examples: readonly MemoryHybridDevelopmentExample[],
  options: MemoryHybridV3FitOptions): MemoryHybridFitResult<MemoryHybridPolicyV3>;
export function fitMemoryHybridPolicy(index: MemoryHybridIndex, examples: readonly MemoryHybridDevelopmentExample[],
  options: MemoryHybridV2FitOptions): MemoryHybridFitResult<MemoryHybridPolicyV2>;
export function fitMemoryHybridPolicy(index: MemoryHybridIndex, examples: readonly MemoryHybridDevelopmentExample[],
  options: MemoryHybridFitOptions & Readonly<{ version?: 1; poolKind?: never }>): MemoryHybridFitResult;
export function fitMemoryHybridPolicy(index: MemoryHybridIndex, examples: readonly MemoryHybridDevelopmentExample[],
  options: AnyFitOptions): MemoryHybridFitResult<AnyPolicy> {
  return fitMemoryHybridPolicyKernel(examples, options, index);
}
/** One shared feature schema, fitted and calibrated against each query's own pool.
 * Native authority/currentness still belongs to the caller; an index is numerical data. */
export function fitMemoryHybridPolicyAcrossPools(examples: readonly MemoryHybridPooledDevelopmentExample[],
  options: MemoryHybridV3FitOptions): MemoryHybridFitResult<MemoryHybridPolicyV3>;
export function fitMemoryHybridPolicyAcrossPools(examples: readonly MemoryHybridPooledDevelopmentExample[],
  options: MemoryHybridV2FitOptions): MemoryHybridFitResult<MemoryHybridPolicyV2>;
export function fitMemoryHybridPolicyAcrossPools(examples: readonly MemoryHybridPooledDevelopmentExample[],
  options: MemoryHybridFitOptions & Readonly<{ version?: 1; poolKind?: never }>): MemoryHybridFitResult;
export function fitMemoryHybridPolicyAcrossPools(examples: readonly MemoryHybridPooledDevelopmentExample[],
  options: AnyFitOptions): MemoryHybridFitResult<AnyPolicy> {
  return fitMemoryHybridPolicyKernel(examples, options, null);
}
function fitMemoryHybridPolicyKernel(examples: readonly MemoryHybridDevelopmentExample[],
  options: AnyFitOptions, singleIndex: MemoryHybridIndex | null): MemoryHybridFitResult<AnyPolicy> {
  const selected = selection('version' in options ? options.version : undefined, 'poolKind' in options ? options.poolKind : undefined,
    'pool' in options ? options.pool : undefined);
  const names = featureNames(selected);
  requireValue(Number.isSafeInteger(options.epochs) && options.epochs >= 1 && options.epochs <= 2000
    && finite(options.learningRate) && options.learningRate > 0 && options.learningRate <= 1
    && finite(options.l2) && options.l2 >= 0 && options.l2 <= 10
    && Number.isSafeInteger(options.maxNegativesPerQuery) && options.maxNegativesPerQuery >= 1 && options.maxNegativesPerQuery <= 128
    && unit(options.minimumAnswerableCoverage) && options.minimumAnswerableCoverage > 0
    && unit(options.minimumNoAnswerRejection) && unit(options.maximumWrongTopRate), 'FIT_OPTIONS');
  requireValue(Array.isArray(examples) && examples.length >= 4 && examples.length <= 2000, 'DEVELOPMENT');
  const commonData = singleIndex === null ? null : owned(singleIndex);
  if (commonData !== null) requireValue(commonData.documents.length > 0, 'EMPTY_FIT_INDEX');
  const pools = new Set<IndexData>();
  const families = new Map<string, string>();
  const prepared = examples.map((example: MemoryHybridDevelopmentExample) => {
    const data = commonData ?? owned((example as MemoryHybridPooledDevelopmentExample).index);
    requireValue(data.documents.length > 0, 'EMPTY_FIT_INDEX'); pools.add(data);
    checkPool(data, selected);
    requireValue(typeof example.familyId === 'string' && example.familyId.length > 0 && example.familyId.length <= 128
      && ['fit', 'calibration'].includes(example.partition), 'DEVELOPMENT');
    requireValue(!families.has(example.familyId) || families.get(example.familyId) === example.partition, 'FAMILY_LEAKAGE');
    families.set(example.familyId, example.partition);
    requireValue(Array.isArray(example.relevantRefs) && example.relevantRefs.length <= 100, 'DEVELOPMENT_REFS');
    const relevant = new Set<number>(example.relevantRefs.map((ref: Readonly<SourceRef>) => {
      const ordinal = data.refs.get(refKey(copyRef(ref))); requireValue(ordinal !== undefined, 'DEVELOPMENT_REF_OUTSIDE_POOL'); return ordinal;
    }));
    requireValue(relevant.size === example.relevantRefs.length, 'DEVELOPMENT_REFS');
    const query: MemoryHybridQuery = { text: example.query.text, embedding: vector(example.query.embedding),
      limit: example.query.limit, asOfMs: example.query.asOfMs,
      ...(example.query.signals === undefined ? {} : { signals: example.query.signals }),
      ...(example.query.referenceDay === undefined ? {} : { referenceDay: example.query.referenceDay }) };
    querySignals(data, query, selected);
    return { data, partition: example.partition, relevant, query };
  });
  const fitting = prepared.filter(row => row.partition === 'fit'), calibrationRows = prepared.filter(row => row.partition === 'calibration');
  for (const partition of [fitting, calibrationRows])
    requireValue(partition.some(row => row.relevant.size > 0) && partition.some(row => row.relevant.size === 0), 'DEVELOPMENT_CLASSES');
  const training: Array<{ features: number[]; target: number; weight: number }> = [];
  let hardPairs = 0, backgroundPairs = 0;
  for (const example of fitting) {
    const scored = score(example.data, example.query, selected);
    const negatives = new Set<number>(), dense = rank(scored, 'dense'), lexical = rank(scored, 'lexical');
    const hardLimit = selected.version === 3 ? Math.floor(options.maxNegativesPerQuery / 2) : options.maxNegativesPerQuery;
    for (let i = 0; i < dense.length && negatives.size < hardLimit; i++) for (const row of [dense[i], lexical[i]]) {
      if (row && !example.relevant.has(row.ordinal) && negatives.size < hardLimit) negatives.add(row.ordinal);
    }
    hardPairs += negatives.size;
    if (selected.version === 3) {
      // Fixed before fitting: cover the remaining whole pool, not just high-score
      // negatives. No RNG, seed search, calibration labels or score-based strata.
      const background = scored.filter(row => !example.relevant.has(row.ordinal) && !negatives.has(row.ordinal))
        .map(row => ({ ordinal: row.ordinal, key: refKey(example.data.documents[row.ordinal]!.ref) }))
        .sort((a, b) => a.key < b.key ? -1 : a.key > b.key ? 1 : 0);
      const count = Math.min(options.maxNegativesPerQuery - negatives.size, background.length);
      for (let i = 0; i < count; i++) negatives.add(background[Math.floor((i + 0.5) * background.length / count)]!.ordinal);
      backgroundPairs += count;
    }
    const positiveWeight = negatives.size ? 0.5 : 1, negativeWeight = example.relevant.size ? 0.5 : 1;
    for (const ordinal of example.relevant) training.push({ features: scored[ordinal]!.features, target: 1,
      weight: positiveWeight / example.relevant.size / fitting.length });
    for (const ordinal of negatives) training.push({ features: scored[ordinal]!.features, target: 0,
      weight: negativeWeight / negatives.size / fitting.length });
  }
  const centers = names.map((_, i) => training.reduce((sum, row) => sum + row.weight * row.features[i]!, 0));
  const scales = names.map((_, i) => {
    const variance = training.reduce((sum, row) => sum + row.weight * (row.features[i]! - centers[i]!) ** 2, 0);
    return variance < 1e-12 ? 1 : Math.sqrt(variance);
  });
  const rows = training.map(row => ({ ...row, features: [1, ...row.features.map((value, i) => (value - centers[i]!) / scales[i]!)] }));
  const coefficients = new Array<number>(names.length + 1).fill(0);
  const loss = () => rows.reduce((sum, row) => {
    const logit = row.features.reduce((value, feature, i) => value + feature * coefficients[i]!, 0);
    return sum + row.weight * (Math.max(logit, 0) - row.target * logit + Math.log1p(Math.exp(-Math.abs(logit))));
  }, 0) + options.l2 / 2 * coefficients.slice(1).reduce((sum, value) => sum + value * value, 0);
  const initialLoss = loss();
  for (let epoch = 0; epoch < options.epochs; epoch++) {
    const gradient = new Array<number>(coefficients.length).fill(0);
    for (const row of rows) {
      const prediction = sigmoid(row.features.reduce((sum, value, i) => sum + value * coefficients[i]!, 0));
      for (let i = 0; i < coefficients.length; i++) gradient[i]! += row.weight * (prediction - row.target) * row.features[i]!;
    }
    for (let i = 0; i < coefficients.length; i++) coefficients[i]! -= options.learningRate * (gradient[i]! + (i === 0 ? 0 : options.l2 * coefficients[i]!));
    requireValue(coefficients.every(finite), 'FIT_NUMERIC');
  }
  const unqualified: MemoryHybridCalibration = { status: 'NO_QUALIFIED_POLICY', minimumTopScore: null, minimumGap: null, counts: null };
  const parameters = { coefficients, centers, scales, calibration: { lexical: unqualified, dense: unqualified, hybrid: unqualified } };
  const policy: AnyPolicy = selected.version === 1
    ? { version: 1, featureSchema: MEMORY_HYBRID_FEATURE_SCHEMA, ...parameters }
    : selected.version === 2 ? { version: 2, featureSchema: MEMORY_HYBRID_SIGNAL_FEATURE_SCHEMA, poolKind: selected.poolKind, ...parameters }
      : { version: 3, featureSchema: MEMORY_HYBRID_TEMPORAL_FEATURE_SCHEMA, pool: selected.pool, ...parameters };
  const observations: Record<MemoryHybridMode, MemoryRankObservation[]> = { lexical: [], dense: [], hybrid: [] };
  for (const example of calibrationRows) {
    const scored = score(example.data, example.query, selected);
    for (const mode of MODES) {
      const ordered = rank(scored, mode, policy);
      observations[mode].push({ top: ordered[0]?.score ?? null, gap: ordered.length > 1 ? ordered[0]!.score - ordered[1]!.score : 0,
        answerable: example.relevant.size > 0, correct: ordered.length > 0 && example.relevant.has(ordered[0]!.ordinal) });
    }
  }
  const calibration = Object.fromEntries(MODES.map(mode => [mode, calibrateMemoryRankObservations(observations[mode], options)])) as Record<MemoryHybridMode, MemoryHybridCalibration>;
  const v3 = selected.version === 3 ? {
    negativeSampling: { method: 'HALF_HARD_HALF_STABLE_REF_STRATA' as const, maximumPerQuery: options.maxNegativesPerQuery,
      hardPairs, backgroundPairs },
    feasibility: Object.fromEntries(MODES.map(mode => {
      const rows = observations[mode], answerable = rows.filter(row => row.answerable).length;
      const correctTopWithoutRejection = rows.filter(row => row.correct).length;
      const maximumCorrectAnswerableCoverage = correctTopWithoutRejection / answerable;
      return [mode, { answerable, unanswerable: rows.length - answerable, correctTopWithoutRejection,
        maximumCorrectAnswerableCoverage, requiredCorrectTop: Math.ceil(options.minimumAnswerableCoverage * answerable),
        failureReason: calibration[mode].status === 'QUALIFIED' ? null
          : maximumCorrectAnswerableCoverage < options.minimumAnswerableCoverage ? 'RANKING_CEILING' : 'NO_FEASIBLE_THRESHOLD' }];
    })) as NonNullable<MemoryHybridFitResult['report']['v3']>['feasibility'],
  } : undefined;
  const finalLoss = loss(); requireValue(finite(initialLoss) && finite(finalLoss), 'FIT_NUMERIC');
  // Count numerical entries in distinct index instances, not independent sources:
  // the same SourceRef may intentionally occur in several different query pools.
  const metadataAvailable = { recordedAtMs: 0, importance: 0, sourceReliability: 0 };
  for (const pool of pools) for (const document of pool.documents) {
    if (document.metadata.recordedAtMs !== null) metadataAvailable.recordedAtMs++;
    if (document.metadata.importance !== null) metadataAvailable.importance++;
    if (document.metadata.sourceReliability !== null) metadataAvailable.sourceReliability++;
  }
  return freeze({ status: calibration.hybrid.status, policy: { ...policy, calibration }, report: {
    fitQueries: fitting.length, calibrationQueries: calibrationRows.length, fitPairs: training.length,
    fitFamilies: [...families.values()].filter(partition => partition === 'fit').length,
    calibrationFamilies: [...families.values()].filter(partition => partition === 'calibration').length,
    optimizerSteps: options.epochs, initialLoss, finalLoss,
    coefficientL2Delta: Math.sqrt(coefficients.reduce((sum, value) => sum + value * value, 0)),
    features: [...names], metadataAvailable,
    options: selected.version === 3 ? { ...options, version: 3, pool: { ...selected.pool } } : { ...options }, calibration,
    ...(v3 === undefined ? {} : { v3 }),
    interpretation: 'Development retrieval support only; neither a probability guarantee nor generated-answer accuracy.' } });
}
