import type { SourceRef } from './contracts.ts';
import { buildMemoryHybridIndex, rankMemoryHybrid } from './memory-hybrid-retrieval.ts';
import type { MemoryHybridCandidate, MemoryHybridIndex } from './memory-hybrid-retrieval.ts';

/** Cue-driven recall over internal memory traces, version cue-recall-v1.
 *
 * What comes to mind when something is perceived. The cue is the embedding of the current percept, the pool
 * holds the traces within reach, and the result is a short list of impressions and one of five states. No
 * model call, no clock and no I/O: the caller supplies the traces, the embeddings and the time.
 *
 * This is remembering, not looking something up. An impression is a processed trace, never an original, and
 * it is presented as unchecked. Ranking is the dense mode of memory-hybrid-retrieval (cosine of unit
 * embeddings) cut by two thresholds that are calibrated on a development set; none is built in.
 *
 * The score says how closely a trace is related to the cue. It does not say how reliable or how vivid the
 * trace itself is; that belongs to trace strength, which this version does not have.
 *
 * Nothing here grants access. The caller decides which traces are within reach, leaves out any trace formed
 * from the cue itself, revalidates every returned ref before it is used, and then calls keepImpressions. */
export const CUE_RECALL_VERSION = 'cue-recall-v1';
export const CUE_RECALL_LIMITS = Object.freeze({ impressions: 4 });

/** The same five words as the memory states of the situated context. */
export type CueRecallState = 'not_connected' | 'not_queried' | 'none_found' | 'unavailable' | 'provided';
/** Cosine scores in [-1, 1]. Below `minimum` a trace does not come to mind. From `close` upward it is closely
 * related to the cue; in between it comes to mind as only loosely related. Equal values leave a single cut. */
export type CueRecallThresholds = Readonly<{ minimum: number; close: number }>;
/** The traces within reach, prepared once and reused until that set changes. */
export type CueRecallPool = Readonly<{ size: number }>;
export type CueRecallInput =
  /** This session has no memory. */
  | Readonly<{ memory: 'not_connected' }>
  /** It has one, but the traces or the embedding of the cue cannot be obtained right now. */
  | Readonly<{ memory: 'unavailable' }>
  | Readonly<{
    memory: CueRecallPool;
    /** The embedding of what was just perceived; null when there is nothing to use as a cue. */
    cue: readonly number[] | Float32Array | null;
    /** The time of this opportunity, on the clock that stamped the traces. */
    asOfMs: number;
    /** At most this many impressions, 1 to 4. */
    limit: number;
    thresholds: CueRecallThresholds;
  }>;
export type CueImpression = Readonly<{
  ref: Readonly<SourceRef>; statement: string; score: number;
  relation: 'close' | 'loose';
  /** How long ago the trace was recorded, in coarse words. Elapsed time, not calendar days. */
  when: string;
}>;
export type CueRecallResult = Readonly<{
  version: typeof CUE_RECALL_VERSION; state: CueRecallState;
  /** Most closely related first. */
  impressions: readonly CueImpression[];
  /** For calibration and logs: how many traces were ranked, and the best score among them before any cut. */
  considered: number; topScore: number | null;
  /** How many impressions keepImpressions removed because their trace was no longer valid. */
  dropped: number;
}>;

function requireInput(condition: unknown): asserts condition { if (!condition) throw new Error('CUE_RECALL_INPUT'); }
type PoolData = Readonly<{ index: MemoryHybridIndex;
  traces: ReadonlyMap<string, Readonly<{ statement: string; recordedAtMs: number | null }>> }>;
const pools = new WeakMap<CueRecallPool, PoolData>();
const refKey = (ref: Readonly<SourceRef>) => JSON.stringify([ref.id, ref.revision]);
// Dense mode never reads the query text, but the kernel validates it; this fixed word satisfies that check.
const KERNEL_QUERY_TEXT = 'cue';
const HOUR = 3_600_000, DAY = 24 * HOUR;
// Each phrase is true of every elapsed time in its interval.
const AGES: readonly (readonly [number, string])[] = [[HOUR, 'within the last hour'], [DAY, 'within the last day'],
  [2 * DAY, 'about a day ago'], [7 * DAY, 'a few days ago'], [30 * DAY, 'more than a week ago'], [365 * DAY, 'more than a month ago']];
function coarseAge(elapsedMs: number | null): string {
  if (elapsedMs === null) return 'not sure when';
  return AGES.find(([below]) => elapsedMs < below)?.[1] ?? 'more than a year ago';
}

/** Validates and indexes the traces with the kernel: ref, text, unit embedding of the kernel's size, metadata,
 * no duplicate refs. A malformed trace is refused with the kernel's own MEMORY_HYBRID_* code. */
export function buildCueRecallPool(traces: readonly MemoryHybridCandidate[]): CueRecallPool {
  const index = buildMemoryHybridIndex(traces);
  const pool = Object.freeze({ size: index.size });
  pools.set(pool, { index, traces: new Map(traces.map(trace =>
    [refKey(trace.ref), { statement: trace.text, recordedAtMs: trace.metadata.recordedAtMs }])) });
  return pool;
}

export function recallByCue(input: CueRecallInput): CueRecallResult {
  requireInput(input !== null && typeof input === 'object');
  const result = (state: CueRecallState, impressions: readonly CueImpression[], considered: number,
    topScore: number | null): CueRecallResult =>
    Object.freeze({ version: CUE_RECALL_VERSION, state, impressions: Object.freeze(impressions), considered, topScore, dropped: 0 });
  if (input.memory === 'not_connected' || input.memory === 'unavailable') return result(input.memory, [], 0, null);
  const pool = pools.get(input.memory), t = input.thresholds;
  requireInput(pool !== undefined);
  requireInput(t !== null && typeof t === 'object' && Number.isFinite(t.minimum) && Number.isFinite(t.close)
    && t.minimum >= -1 && t.close <= 1 && t.minimum <= t.close);
  requireInput(Number.isInteger(input.limit) && input.limit >= 1 && input.limit <= CUE_RECALL_LIMITS.impressions);
  if (input.cue === null) return result('not_queried', [], 0, null);
  // The kernel validates the cue and the time, and refuses a trace recorded after `asOfMs`.
  const ranked = rankMemoryHybrid(pool.index,
    { text: KERNEL_QUERY_TEXT, embedding: input.cue, limit: input.limit, asOfMs: input.asOfMs }, { mode: 'dense' });
  const impressions = ranked.ranked.filter(hit => hit.score >= t.minimum).map(hit => {
    const trace = pool.traces.get(refKey(hit.ref))!;
    return Object.freeze({ ref: hit.ref, statement: trace.statement, score: hit.score,
      relation: hit.score >= t.close ? 'close' as const : 'loose' as const,
      when: coarseAge(trace.recordedAtMs === null ? null : input.asOfMs - trace.recordedAtMs) });
  });
  return result(impressions.length > 0 ? 'provided' : 'none_found', impressions, pool.index.size, ranked.topScore);
}

/** For use after the caller has revalidated each ref. An impression whose trace is no longer valid is dropped
 * and the opportunity goes on with the rest; `considered` and `topScore` still describe the ranking.
 * `provided` then describes only what is left. When nothing is left the state is `unavailable`: something came
 * to mind and could not be used, which is not the same as a recall that found nothing. */
export function keepImpressions(result: CueRecallResult, valid: (ref: Readonly<SourceRef>) => boolean): CueRecallResult {
  const impressions = result.impressions.filter(item => valid(item.ref));
  const removed = result.impressions.length - impressions.length;
  return removed === 0 ? result : Object.freeze({ ...result,
    state: impressions.length > 0 ? 'provided' as const : 'unavailable' as const,
    impressions: Object.freeze(impressions), dropped: result.dropped + removed });
}

export const CUE_RECALL_HEADING = 'What comes to mind. These are your own impressions, not checked against any record:';
/** The text for the prompt, one impression per line; empty unless something came to mind. */
export function renderImpressions(result: CueRecallResult): string {
  if (result.impressions.length === 0) return '';
  return [CUE_RECALL_HEADING, ...result.impressions.map(item => '- ' + item.when
    + (item.relation === 'loose' ? ', only loosely related' : '') + ': ' + item.statement.replace(/\s+/gu, ' ').trim())].join('\n');
}
