import { createMemoryConceptIndex } from './memory-concept-core.ts';
import type { ConceptRecord, ConceptRetrieval, ConceptSnapshot } from './memory-concept-core.ts';
import { buildMemoryHybridIndex, mapMemoryHybridQuerySignals, MEMORY_EMBEDDING_SIZE } from './memory-hybrid-retrieval.ts';
import type { MemoryHybridCandidate, MemoryHybridIndex, MemoryHybridQuery } from './memory-hybrid-retrieval.ts';

export type MemoryConceptCandidate = MemoryHybridCandidate & Pick<ConceptRecord,
  'rootEventRefs' | 'observedAt' | 'validFrom' | 'validTo' | 'corrects' | 'contradicts'>;
export type MemoryConceptQueryInput = Readonly<Parameters<typeof createMemoryConceptIndex>[0] & {
  candidates: readonly MemoryConceptCandidate[]; query: Omit<MemoryHybridQuery, 'signals'>;
} & Pick<Parameters<ReturnType<typeof createMemoryConceptIndex>['retrieve']>[0],
  'steps' | 'damping' | 'associationWeight'>>;
export type MemoryConceptQueryOutput = Readonly<{
  index: MemoryHybridIndex; query: MemoryHybridQuery; concept: ConceptRetrieval; snapshot: ConceptSnapshot;
}>;

/** A fresh numerical view of exactly the caller's pool. The caller retains native
 * grant, source, ancestor and final-use checks, and binds original text/vectors to
 * its loader receipts. embeddingRevision binds calibration, not model identity.
 * Missing calibration stays unavailable; no synthetic calibration is supplied here.
 * Core validity is caller-bound half-open milliseconds, not nullable Q validity.
 * Unknown intervals and inclusive end-day conversion belong to the loader;
 * referenceDay never replaces the core asOfMs clock or filters the Q pool. */
export function prepareMemoryConceptQuery(input: MemoryConceptQueryInput): MemoryConceptQueryOutput {
  if ('signals' in input.query) throw new Error('MEMORY_CONCEPT_QUERY_SIGNALS');
  if (input.candidates.length > 2048) throw new Error('CONCEPT_CAPACITY');
  // Core normalizes arbitrary nonzero vectors; Q instead requires unit inputs.
  // Preserve Q's query-vector precondition before core normalization can hide it.
  const supplied = input.query.embedding;
  if (!(Array.isArray(supplied) || supplied instanceof Float32Array) || supplied.length !== MEMORY_EMBEDDING_SIZE)
    throw new Error('MEMORY_HYBRID_EMBEDDING_SIZE');
  const embedding = Array.from(supplied);
  if (!embedding.every(Number.isFinite)) throw new Error('MEMORY_HYBRID_EMBEDDING_FINITE');
  if (Math.abs(embedding.reduce((sum, value) => sum + value * value, 0) - 1) > 0.002)
    throw new Error('MEMORY_HYBRID_EMBEDDING_UNIT_NORM');

  // Pass every Q candidate field through, including future validity fields.
  // Q owns metadata interpretation, candidate validation and duplicate-ref rejection.
  // Do not filter candidates using core validity or conflate query.limit with pool size.
  const index = buildMemoryHybridIndex(input.candidates), core = createMemoryConceptIndex(input);
  const asOf = input.query.asOfMs;
  core.upsert({ embeddingRevision: input.embeddingRevision, asOf, records: input.candidates.map(candidate => ({
    ref: candidate.ref, rootEventRefs: candidate.rootEventRefs, originalText: candidate.text,
    language: candidate.language, embedding384: Array.from(candidate.embedding), observedAt: candidate.observedAt,
    validFrom: candidate.validFrom, validTo: candidate.validTo,
    ...(candidate.corrects === undefined ? {} : { corrects: candidate.corrects }),
    ...(candidate.contradicts === undefined ? {} : { contradicts: candidate.contradicts }),
  })) });
  const concept = core.retrieve({ embeddingRevision: input.embeddingRevision, embedding384: embedding, asOf,
    limit: Math.min(128, Math.max(1, index.size)), steps: input.steps,
    damping: input.damping, associationWeight: input.associationWeight });
  const snapshot = core.snapshot(asOf);
  // Preserve Q extensions (e.g. referenceDay); caller signals were rejected above.
  // Only the existing mapper decides known zero versus unavailable association.
  const query: MemoryHybridQuery = Object.freeze({ ...input.query, embedding: Object.freeze(embedding),
    signals: mapMemoryHybridQuerySignals(index, { asOfMs: asOf, concept, conceptSnapshot: snapshot }) });
  return Object.freeze({ index, query, concept, snapshot });
}
