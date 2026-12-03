import { performance } from 'node:perf_hooks';
import { createHash } from 'node:crypto';
import { createNativeVllmAdapter, type NativeAdapterOptions } from './native-vllm-adapter.ts';
import type { DraftRequest, Proposal, TargetRequest } from './response-preparation.ts';

export type NativeTrialCase = Readonly<{
  id: string;
  draft: Omit<DraftRequest, 'requestId' | 'targetKey'>;
  final: Omit<TargetRequest, 'requestId' | 'targetKey'>;
  expectedLiteral: string;
}>;
type PromptCache = Readonly<{ promptTokens: number; cachedTokens: number; uncachedTokens: number }>;
type Prediction = Readonly<{
  matchingPrefixTokens: number;
  outcome: 'proposal-matched' | 'diverged' | 'target-ended-first';
}>;
export type NativeTrialPair = Readonly<{
  caseId: string;
  explicitGreedyTarget: boolean;
  predictionVsControl: Prediction | null;
  sameCompleteTokenSequence: boolean | null;
  sameCompleteVisibleAnswer: boolean | null;
  sameGreedyAnswerAfterSubmittedWrongPrediction: boolean | null;
}>;
export type NativeTrialRow = Readonly<{
  caseId: string; arm: 'mtp-only' | 'mtp-plus-proposal'; requestId: string;
  finishReason: string; truncated: boolean; completeComparable: boolean;
  proposalSubmitted: boolean; acceptedExternalTokens: number | null;
  preparedTokens: number; preparationWallMs: number; firstContentMs: number | null;
  firstExpectedLiteralMs: number | null; expectedLiteralMatched: boolean;
  elapsedMs: number; serializedPreparationPlusTargetMs: number;
  outputTokens: number; outputSha256: string; promptFingerprint: string;
  completeTokenIdsSha256: string | null; reportedPromptCache: PromptCache | null;
  usage: unknown; upstreamMixedMetrics: unknown; physicalCancellation: 'NOT_OBSERVED';
}>;
type Options = Readonly<{
  runId: string; native: Omit<NativeAdapterOptions, 'onTargetContent' | 'targetSignal'>;
  cases: readonly NativeTrialCase[]; ttlMs: number; signal: AbortSignal;
  onRow?(row: NativeTrialRow): void;
}>;

function record(value: unknown): Record<string, unknown> | undefined {
  return value !== null && typeof value === 'object' && !Array.isArray(value)
    ? value as Record<string, unknown> : undefined;
}

function tokenCount(value: unknown): value is number {
  return typeof value === 'number' && Number.isSafeInteger(value) && value >= 0;
}

function reportedPromptCache(usage: Record<string, unknown> | undefined): PromptCache | null {
  const total = usage?.prompt_tokens;
  const cached = record(usage?.prompt_tokens_details)?.cached_tokens;
  if (!tokenCount(total) || !tokenCount(cached) || cached > total) return null;
  return Object.freeze({ promptTokens: total, cachedTokens: cached, uncachedTokens: total - cached });
}

function comparePrediction(draft: readonly number[], control: readonly number[]): Prediction {
  let matchingPrefixTokens = 0;
  const shared = Math.min(draft.length, control.length);
  while (matchingPrefixTokens < shared && draft[matchingPrefixTokens] === control[matchingPrefixTokens])
    matchingPrefixTokens++;
  const outcome = matchingPrefixTokens < shared ? 'diverged'
    : matchingPrefixTokens === draft.length ? 'proposal-matched' : 'target-ended-first';
  return Object.freeze({ matchingPrefixTokens, outcome });
}

/** Finite engine comparison only; never call from a live Host turn.
 * Both arms follow the same preparation, isolating proposal consumption rather than
 * attributing preparation-induced prefix-cache warmup to an end-to-end speedup.
 * Counterbalanced order is deterministic; target parameters/messages are frozen once.
 */
export async function runNativeComparison(options: Options) {
  const cases = structuredClone(options.cases), rows: NativeTrialRow[] = [];
  const pairs: NativeTrialPair[] = [];
  const now = options.native.now ?? (() => performance.now());
  if (!options.runId || cases.length < 1 || cases.length > 16
    || new Set(cases.map(c => c.id)).size !== cases.length
    || cases.some(c => !c.id || typeof c.expectedLiteral !== 'string' || !c.expectedLiteral)
    || !Number.isFinite(options.ttlMs) || options.ttlMs <= 0) throw new Error('NATIVE_TRIAL_OPTIONS');
  let completedCases = 0, transportCompletedCases = 0, callsStarted = 0;
  const summary = (status: 'completed' | 'stopped', failure: string | null = null) => ({
    scope: 'NATIVE_PROPOSAL_CONSUMPTION_AFTER_SHARED_PREPARATION' as const,
    status, failure, rows, pairs, completedCases, transportCompletedCases, callsStarted,
    // Requires independent workload/cancellation/device traces; not inferred from HTTP.
    foregroundInterference: null, physicalCancellation: 'NOT_OBSERVED' as const,
    semanticCorrectness: 'REQUIRES_REVIEW' as const,
  });
  try {
    for (let index = 0; index < cases.length; index++) {
      options.signal.throwIfAborted();
      const sample = cases[index]!, prefix = options.runId + '-' + index;
      const onId = prefix + '-proposal', offId = prefix + '-mtp';
      const draftRequest: DraftRequest = { ...sample.draft, requestId: onId, targetKey: options.native.targetKey };
      const finalRequest: TargetRequest = { ...sample.final, requestId: onId, targetKey: options.native.targetKey };
      // Freeze before any preparation await: both arms receive exactly the same final body.
      const draftBody = structuredClone(options.native.buildDraft(draftRequest));
      const targetBody = structuredClone(options.native.buildTarget(finalRequest));
      let streamed = '', firstExpectedLiteralMs: number | null = null;
      const adapter = createNativeVllmAdapter({ ...options.native, targetSignal: options.signal,
        buildDraft: () => draftBody, buildTarget: () => targetBody,
        onTargetContent: (delta, elapsedMs) => {
          streamed += delta;
          if (firstExpectedLiteralMs === null && streamed.includes(sample.expectedLiteral))
            firstExpectedLiteralMs = elapsedMs;
        },
      });
      const createdAtMs = now(), expiresAtMs = createdAtMs + options.ttlMs;
      callsStarted++;
      const draft = await adapter.prepareDraft(draftRequest, options.signal);
      const preparationWallMs = Math.max(0, now() - createdAtMs);
      const proposal: Proposal = { version: 1, requestId: onId, targetKey: options.native.targetKey,
        intent: sample.draft.intent, anticipatedInput: sample.draft.anticipatedInput,
        draftTokens: draft.tokens, dependencyVersions: {}, createdAtMs, expiresAtMs };
      const arms = index % 2 === 0 ? ['mtp-only', 'mtp-plus-proposal'] as const
        : ['mtp-plus-proposal', 'mtp-only'] as const;
      let predictionVsControl: Prediction | null = null;
      for (const arm of arms) {
        options.signal.throwIfAborted();
        streamed = ''; firstExpectedLiteralMs = null;
        const requestId = arm === 'mtp-only' ? offId : onId;
        callsStarted++;
        const verified = await adapter.verify({ ...finalRequest, requestId }, arm === 'mtp-only' ? null : proposal);
        const out = verified.output;
        const usage = record(out.usage);
        const completeTokenIds = out.finishReason === 'stop' && out.tokenIds.length > 0
          && usage?.completion_tokens === out.tokenIds.length;
        if (arm === 'mtp-only' && completeTokenIds)
          predictionVsControl = comparePrediction(draft.tokens, out.tokenIds);
        const row: NativeTrialRow = Object.freeze({
          caseId: sample.id, arm, requestId, finishReason: out.finishReason,
          truncated: out.finishReason === 'length', completeComparable: out.finishReason === 'stop',
          proposalSubmitted: out.proposalSubmitted,
          acceptedExternalTokens: verified.acceptedDraftTokens, preparedTokens: draft.tokens.length,
          preparationWallMs, firstContentMs: out.firstContentMs,
          firstExpectedLiteralMs, expectedLiteralMatched: out.content.includes(sample.expectedLiteral),
          elapsedMs: out.elapsedMs, serializedPreparationPlusTargetMs: preparationWallMs + out.elapsedMs,
          outputTokens: out.tokenIds.length, reportedPromptCache: reportedPromptCache(usage),
          completeTokenIdsSha256: completeTokenIds
            ? createHash('sha256').update(JSON.stringify(out.tokenIds)).digest('hex') : null,
          outputSha256: createHash('sha256').update(out.content).digest('hex'),
          promptFingerprint: out.promptFingerprint, usage: out.usage, upstreamMixedMetrics: out.serverMetrics,
          physicalCancellation: out.physicalCancellation,
        });
        rows.push(row); options.onRow?.(row);
      }
      transportCompletedCases++;
      const first = rows[rows.length - 2]!, second = rows[rows.length - 1]!;
      const proposed = first.arm === 'mtp-plus-proposal' ? first : second;
      const bothFinished = first.completeComparable && second.completeComparable;
      if (bothFinished) completedCases++;
      const bothHaveVisibleContent = first.firstContentMs !== null && second.firstContentMs !== null;
      const sameCompleteVisibleAnswer = bothFinished && bothHaveVisibleContent ? first.outputSha256 === second.outputSha256 : null;
      const sameCompleteTokenSequence = first.completeTokenIdsSha256 !== null && second.completeTokenIdsSha256 !== null
        ? first.completeTokenIdsSha256 === second.completeTokenIdsSha256 : null;
      const explicitGreedyTarget = targetBody.temperature === 0;
      // Compare the prediction with the independent control. The proposed arm could itself
      // emit the wrong guess. Matching output does not count how many draft tokens were verified.
      const canCompareRecovery = explicitGreedyTarget && proposed.proposalSubmitted
        && predictionVsControl?.outcome === 'diverged' && sameCompleteTokenSequence !== null && sameCompleteVisibleAnswer !== null;
      pairs.push(Object.freeze({ caseId: sample.id, explicitGreedyTarget, predictionVsControl,
        sameCompleteTokenSequence, sameCompleteVisibleAnswer, sameGreedyAnswerAfterSubmittedWrongPrediction:
          canCompareRecovery ? sameCompleteTokenSequence && sameCompleteVisibleAnswer === true : null }));
    }
    return summary('completed');
  } catch (error) {
    // Preserve completed rows. No retries, no next case after an incomplete/cancelled call.
    // Error messages can contain response data; report only the generic error class.
    return summary('stopped', options.signal.aborted ? 'ABORTED' : error instanceof Error ? error.name : 'ERROR');
  }
}
