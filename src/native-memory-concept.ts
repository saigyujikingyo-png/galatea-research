import { episodeEligible } from './episode-memory-recall.ts';
import type { EpisodeQuestion } from './episode-memory-recall.ts';
import { createMemoryConceptIndex } from './memory-concept-core.ts';
import type { ConceptCalibration } from './memory-concept-core.ts';
import { prepareMemoryConceptQuery } from './memory-concept-query.ts';
import type { MemoryConceptQueryOutput } from './memory-concept-query.ts';
import type { MemoryHybridQuery } from './memory-hybrid-retrieval.ts';
import type { RetrievalSnapshot } from './retrieval-types.ts';
import type { SourceRef } from './contracts.ts';

/** Fixed trusted numerical configuration; no model, source authority or memory writer. */
export type NativeMemoryConceptConfig = Readonly<{
  namespace: string; calibration: ConceptCalibration | null; forgetHalfLifeMs: number;
  steps: number; damping: number; associationWeight: number;
}>;
const key = (ref: Readonly<SourceRef>) => JSON.stringify([ref.id, ref.revision]);
function fail(): never { throw new Error('NATIVE_MEMORY_CONCEPT_BINDING'); }

/** Called after the original runtime has detached/closed all configuration data. */
export function validateNativeMemoryConceptConfig(config: NativeMemoryConceptConfig, modelId: string): void {
  if (typeof config.namespace !== 'string' || !config.namespace.trim() || config.namespace.length > 128
    || !Number.isSafeInteger(config.steps) || config.steps < 0 || config.steps > 8
    || !Number.isFinite(config.damping) || config.damping < 0 || config.damping >= 1
    || !Number.isFinite(config.associationWeight) || config.associationWeight < 0 || config.associationWeight > 1
    || (config.calibration !== null && (!['CALIBRATED_ON_DEV', 'UNCALIBRATED'].includes(config.calibration.status)
      || config.calibration.embeddingRevision !== modelId))) fail();
  // Reuse the original core's calibration/half-life checks. This creates no lasting index.
  createMemoryConceptIndex({ namespace: config.namespace, embeddingRevision: modelId,
    calibration: config.calibration, forgetHalfLifeMs: config.forgetHalfLifeMs });
}

/** A fresh concept view of exactly the original Host snapshot. The Host still owns
 * grant/currentness, the physical embedding gate and final-use checks. No bank search,
 * supplied concept labels, inferred contradiction or promotion of model claims occurs.
 * observedAt is the original Store publication time (index visibility), never an
 * invented percept occurrence time. Store validity remains half-open milliseconds. */
export function prepareNativeMemoryConceptQuery(input: Readonly<{
  modelId: string; config: NativeMemoryConceptConfig; snapshot: RetrievalSnapshot;
  query: MemoryHybridQuery; episode?: EpisodeQuestion;
  embeddings: readonly Readonly<{ ref: Readonly<SourceRef>; embedding: readonly number[] }>[];
}>): MemoryConceptQueryOutput {
  const { snapshot, query, embeddings, config, modelId } = input;
  validateNativeMemoryConceptConfig(config, modelId);
  const episode = input.episode;
  const selected = episode ? snapshot.selected.filter(({ memory }) => episodeEligible(memory, snapshot.asOf, episode)) : snapshot.selected;
  const rankAt = Math.min(episode?.knownByMs ?? snapshot.asOf, snapshot.asOf);
  if (snapshot.selected.length > 4 || selected.length !== embeddings.length
    || rankAt !== query.asOfMs || new Set(snapshot.selected.map(item => key(item.memory))).size !== snapshot.selected.length) fail();
  const candidates = selected.map(({ memory, rootEventRefs }, index) => {
    const encoded = embeddings[index];
    if (!encoded || key(encoded.ref) !== key(memory) || rootEventRefs.length === 0
      || new Set(rootEventRefs.map(key)).size !== rootEventRefs.length
      || !Number.isSafeInteger(memory.recordedAt) || memory.recordedAt < 0 || memory.recordedAt > snapshot.asOf) fail();
    return { ref: { id: memory.id, revision: memory.revision }, text: memory.statement,
      language: memory.trace?.language ?? 'unknown' as const, embedding: encoded.embedding,
      metadata: { recordedAtMs: memory.recordedAt, importance: null, sourceReliability: null },
      rootEventRefs, observedAt: memory.recordedAt, validFrom: memory.validFrom, validTo: memory.validTo };
  });
  return prepareMemoryConceptQuery({ ...config, embeddingRevision: modelId, candidates, query });
}
