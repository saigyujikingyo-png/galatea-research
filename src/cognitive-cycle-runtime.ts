import { currentAcousticChoice } from './affect-acoustic-choice.ts';
import type { AcousticChoiceEvidence, AcousticChoicePort } from './affect-acoustic-choice.ts';
import { nativeEventForN2 } from './affect-feature-input.ts';
import { processClock } from './passive-time.ts';
import { captureSleepPhysiologyView, splitWakingSleepState } from './sleep-physiology.ts';
import type { SleepPhysiologyView } from './sleep-physiology.ts';
import { createWakingNativeForecast } from './waking-native-forecast.ts';
import type { NativeForecastConfig, NativeForecastCut, NativeForecastTrace } from './waking-native-forecast.ts';
import { startLiveNetworkN2, readLiveNetworkN2, readLiveNetworkN2Hidden, failLiveNetworkN2, settleLiveNetworkN2, chooseLiveAffectN2 } from './affect-live-network-n2.ts';
import type { LiveNetworkN2Weights, LiveNetworkN2Session, LiveNetworkN2HiddenRead } from './affect-live-network-n2.ts';
import { captureActionValueGoal, readActionValues } from './cognitive-action-value.ts';
import type { ActionValueGoal, ActionValueWeights } from './cognitive-action-value.ts';
import { readActionValuesV2 } from './cognitive-action-value-v2.ts';
import type { ActionValueV2Weights, ActionValueV2Read, ActionValueV2Candidate } from './cognitive-action-value-v2.ts';
import { bindNativePerceptualAffectContinuous } from './perceptual-cycle.ts';
import type { NativeAffectContinuousBinding } from './perceptual-cycle.ts';
/** Explicit native-cycle computation. The original Host owns permission, dispatch and settlement. */
import { createHash } from 'node:crypto';
import { isPromise, isProxy, isAsyncFunction } from 'node:util/types';
import type { SourceRef, RunTicket, ScopeIdentity } from './contracts.ts';
import type { AnchoredVault } from './anchored-vault.ts';
import type { RetrievalSnapshot } from './retrieval-types.ts';
import { composeCycleContext, describeRecallEvidence } from './cognitive-cycle-context.ts';
import { readExactImageTokenization } from './cp1-token-counter.ts';
import { RAW_IMAGE_INPUT_PROFILE, RAW_IMAGE_LIMITS } from './raw-image-content.ts';
import { COGNITIVE_DECISION_V5_VISUAL, COGNITIVE_DECISION_V5_VISUAL_RESPONSE_FORMAT, decodeVisualDecisionV5 } from './visual-glance-decision.ts';
import { readNativeVisualSituation, takeNativeVisualInput } from './perceptual-cycle.ts';
import type { CycleContextInput, CycleContextOmission, CycleContextOptions, CycleContextResult, CycleContextThinkUse, CycleContextTurn } from './cognitive-cycle-context.ts';
import { decodeDecisionV4 } from './cognitive-decision-codec.ts';
import { COGNITIVE_DECISION_V5_RESPONSE_FORMAT, decodeDecisionV5WithDiagnostic, projectDecisionV5 } from './cognitive-effector-decision.ts';
import { firstClauseProtocol, firstClauseResponseFormat } from './cognitive-first-clause.ts';
import { COGNITIVE_DECISION_V6, COGNITIVE_DECISION_V6_VISUAL, compactDecisionResponseFormat, decodeCompactDecisionV6 } from './cognitive-compact-decision.ts';
import type { DecisionV5Diagnostic } from './cognitive-effector-decision.ts';
import type { NativePerceptualSnapshot, PerceptualCyclePort, NativeVisualSituation } from './perceptual-cycle-port.ts';
import type { CoreBodyControlConfig, CoreBodyPort, BodyRunHandoff } from './core-body-control.ts';
import { SPOKEN_INSTRUCTION } from './latent-speech.ts';
import type { LatentSpeechSource } from './latent-speech.ts';
import type { DecisionV5 } from './cognitive-effector-decision.ts';
import { DECISION_OPTIONS, DECISION_PROTOCOL } from './cognitive-decision-codec.ts';
import { selectDecision } from './cognitive-decision-policy.ts';
import { DECISION_FEATURES } from './cognitive-decision-policy.ts';
import type { DecisionMask, DecisionModulation, DecisionPolicyContext, DecisionPolicyParameters, DecisionSelection } from './cognitive-decision-policy.ts';
import type { DecisionOption, DecisionVector } from './cognitive-decision-codec.ts';
import { createCognitiveEpisodeReducer, EPISODE_LIMITS } from './cognitive-episode-reducer.ts';
import type { EpisodeCycleEvent, EpisodeProjection } from './cognitive-episode-reducer.ts';
import { buildMemoryHybridIndex, rankMemoryHybrid } from './memory-hybrid-retrieval.ts';
import type { MemoryHybridPolicy, MemoryHybridPolicyV2, MemoryHybridResult } from './memory-hybrid-retrieval.ts';
import { prepareNativeMemoryConceptQuery, validateNativeMemoryConceptConfig } from './native-memory-concept.ts';
import type { NativeMemoryConceptConfig } from './native-memory-concept.ts';
import { resolveRawTextHttpConfig } from './raw-text-http.ts';
import type { RawTextCallEffort, RawTextHttpConfig, RawTextMessage, RawTextPreparationTarget, RawTextPreparedCandidate } from './raw-text-http.ts';
import { assessMemoryConfidence, memorySignalsFromRank } from './memory-confidence-core.ts';
import { buildCognitiveTaskContext } from './cognitive-task-context.ts';
import { projectCognitiveSelf } from './cognitive-self-projection.ts';
import type { CognitiveSelfProjection, CognitiveSelfSummary, CognitiveSelfThink, CognitiveSelfWorking } from './cognitive-self-projection.ts';
import { readNativePerceptualSelf } from './perceptual-cycle.ts';
import type { MemoryConfidenceObservation } from './memory-confidence-core.ts';
import { chooseCognitiveEffort, chooseCurrentRawEffort, validateCurrentRawEffortModel } from './cognitive-effort-core.ts';
import type { CognitiveEffortModel, CognitiveEffortCostWeights, CognitiveEffortProposal,
  CurrentRawEffortModel, CurrentRawEffortProposal } from './cognitive-effort-core.ts';
import type { SubjectSelfContext } from './subject-self-model-core.ts';
import { createLocalMemoryEmbedding } from './local-memory-embedding.ts';
import type { LocalMemoryEmbeddingConfig } from './local-memory-embedding.ts';
import { captureAffectFeatureShadowCurrent } from './affect-feature-shadow.ts';
import type { AffectFeatureCurrent, AffectFeatureReadIdentity, AffectFeatureShadow } from './affect-feature-shadow.ts';
import { assessMemoryFeeling } from './memory-feeling-core.ts';
import type { MemoryFeelingAssessment, MemoryFeelingInput } from './memory-feeling-core.ts';
import { buildLiveChoiceMessages } from './live-choice-codec.ts';
import { copyCognitiveReconstructionInput, prepareCognitiveReconstructionContext } from './cognitive-reconstruction-input.ts';
import type { CognitiveReconstructionInput } from './cognitive-reconstruction-input.ts';
import { isIntradayBufferOwner, nativeDayClaimReader } from './perceptual-day-memory.ts';
import { deliveredIntradayDetail, rankIntradayEvents, renderIntradayEvent } from './intraday-buffer.ts';
import type { IntradayEvent } from './intraday-buffer.ts';
import type { IntradayPercept } from './intraday-percepts.ts';
import { clarificationTopic, conflictSourceLabel, episodeCue, episodeEligible, navigateEpisode } from './episode-memory-recall.ts';
import type { NativeRecallRanking } from './episode-memory-recall.ts';
import { dayClaimGuide, dayClaimContext, decideDayClaim, parseDayClaimQuery } from './day-claim-recall.ts';
import type { DayClaimResult } from './day-claim-recall.ts';
import { consumeNativePerceptualAffect, readNativePerceptualAffectSession, readNativePerceptualSituation, readNativePerceptualTaskGoal, canEndNativePerceptualTaskValue } from './perceptual-cycle.ts';
import { chooseLiveAffect, failLiveNetwork, readLiveNetwork, settleLiveNetwork, startLiveNetwork } from './affect-live-network.ts';
import type { LiveNetworkSession, LiveNetworkWeights } from './affect-live-network.ts';
import { LIVE_AFFECT_NEUTRAL_MODULATION } from './affect-live-state.ts';
import { SITUATED_CONTEXT_LIMITS } from './situated-context.ts';
import type { SituatedAvailability, SituatedInput, SituatedMemory, SituatedNote } from './situated-context.ts';
import { bool, closedArray, closedRecord, fail as sensoryFail, label as sensoryLabel } from './sensory-validation.ts';

export type CognitiveSituatedConfig = Readonly<{
  version: 'situated-v1'; channels: Readonly<{ voice: boolean; text: boolean }>; declared: readonly string[];
}>;
/** Shared early constructor validation; no ports, storage or declarations are read or written. */
export function captureCognitiveSituatedConfig(value: unknown): CognitiveSituatedConfig {
  const code = 'SITUATED_CONTEXT', r = closedRecord(value, ['version', 'channels', 'declared'], [], code);
  if (r.version !== 'situated-v1') sensoryFail(code);
  const channels = closedRecord(r.channels, ['voice', 'text'], [], code);
  return Object.freeze({ version: 'situated-v1', channels: Object.freeze({ voice: bool(channels.voice, code), text: bool(channels.text, code) }),
    declared: closedArray(r.declared, SITUATED_CONTEXT_LIMITS.declaredLines,
      line => sensoryLabel(line, SITUATED_CONTEXT_LIMITS.declaredLineBytes, code), code) });
}

export type CognitiveSelfSnapshot = SubjectSelfContext;
export type CognitivePolicyState = Pick<DecisionPolicyContext, 'modulation' | 'initiative' | 'opportunityUtilities'>;
export type CognitivePolicyRead = CognitivePolicyState & Readonly<{
  /** Identity of this read's original native AFFECT producer, never caller-supplied validators. */
  source?: AffectFeatureReadIdentity & Readonly<{ host: AffectFeatureShadow }>;
}>;
export type CognitiveEmbeddingRequest = Readonly<{
  requestId: string; query: string; candidates: readonly Readonly<{ ref: Readonly<SourceRef>; text: string }>[];
  signal: AbortSignal;
  /** Original Host gate; an adapter must call exactly once at its physical send boundary. */
  validateBeforeSend(): boolean;
}>;
export type CognitiveEmbeddingResult = Readonly<{
  query: readonly number[]; candidates: readonly Readonly<{ ref: Readonly<SourceRef>; embedding: readonly number[] }>[];
}>;
export type CognitiveRecallConfig = Readonly<{ scope: 'native-4'; modelId: string; limit: number;
  encode(request: CognitiveEmbeddingRequest): Promise<CognitiveEmbeddingResult> }> & (
  Readonly<{ strategy?: 'hybrid-v1'; policy: MemoryHybridPolicy; concept?: never }>
  | Readonly<{ strategy: 'concept-q-v2'; policy: MemoryHybridPolicyV2; concept: NativeMemoryConceptConfig }>);
export type CognitivePendingItem = Readonly<{ id: string; text: string; refs: readonly Readonly<SourceRef>[] }>;
export type CognitiveSourceLifetime = Readonly<{ current(): boolean; timeCurrent(): boolean }>;
export type CognitiveEvaluationTurn = Readonly<{ role: 'user' | 'assistant'; text: string; said?: string; unsaid?: string }>;
/** Supplied evaluation data only. No native history, sensor evidence, permission or receipt is issued. */
export type CognitiveEvaluationContext = Readonly<{
  kind: 'SUPPLIED_EVALUATION_CONTEXT_V1';
  setting: Readonly<{ timeLocal?: string; channel?: string; partnerName?: string; note_zh?: string }> | null;
  privateContext: readonly Readonly<{ kind: string; text: string }>[];
  /** Given history only; the current partner input still uses the original native inbox. */
  turns: readonly CognitiveEvaluationTurn[]; recent: readonly CognitiveEvaluationTurn[];
  state: Readonly<{ timeLocal?: string; t?: string; fatigue?: number | null;
    partnerStatus?: 'idle' | 'busy' | 'low' | 'asleep' | 'away' | 'unknown'; quietHours?: boolean;
    pending?: readonly Readonly<{ kind: string; text: string; due?: string | null }>[];
    modulation?: DecisionModulation; motives?: Readonly<{ affiliation?: number; curiosity?: number }> }> | null;
}>;
export type CognitiveDecisionAffect = Readonly<{ mode: 'off' } | { mode: 'network'; weights: LiveNetworkWeights | null } | { mode: 'network-n2'; weights: LiveNetworkN2Weights | null; usePredictedModulation?: false; nativeForecast?: NativeForecastConfig }>;
export type CognitiveActionValueTrace = Readonly<{
  source: 'learned-option-value' | 'unavailable'; weightsSha256: string | null;
  goal: ActionValueGoal; asOfMs: number | null; values: DecisionVector | null;
}>;
export type CognitiveAffectTrace = Readonly<{
  usePredictedModulation?: false;
  networkFormat?: 'affect-live-n2' | 'affect-live-n2-prior-v1'; predictions?: readonly number[];
  source: 'network' | 'neutral'; weightsSha256: string | null; asOfMs: number | null; eventCount: number;
  quietStreakBefore: number; quietStreakAfter: number; neutralChoice: DecisionOption | null;
  /** Both networks: REST/SILENT changed to a non-quiet choice, not physical playback completion. */
  activeStreakBefore?: number; activeStreakAfter?: number;
  /** Post-selection fault status. Both choice-direction streaks are reports only. */
  fallback: LiveNetworkSession['fallback'];
}>;
export type CognitiveDecisionTrace = Readonly<{
  mask: DecisionMask; modulation: DecisionModulation; initiative: boolean;
  opportunityUtilities: DecisionVector | null; seed: number; selection: DecisionSelection;
  affect?: CognitiveAffectTrace;
  nativeForecast?: NativeForecastTrace & Readonly<{ neutralChoice: DecisionOption | null }>;
  acousticChoice?: Readonly<{ status: 'unavailable' | 'ineligible' | 'applied'; evidence: AcousticChoiceEvidence | null; appliedUtility: number }>;
  actionValue?: CognitiveActionValueTrace;
  actionValueV2?: Readonly<{ source: 'learned-candidate-value' | 'unavailable'; weightsSha256: string;
    goal: ActionValueGoal | null; asOfMs: number | null; values: ActionValueV2Read | null;
    candidates: readonly ActionValueV2Candidate[] }>;
}>;
export type CognitiveBodyControlConfig = Readonly<Pick<CoreBodyControlConfig, 'inputs' | 'profile' | 'numerics' | 'startAtFirstSample'> & {
  linkBody: Readonly<{ bodyId: string; deviceId: string }>; send: CoreBodyPort['send'];
} & ({ initialState: CoreBodyControlConfig['initialState']; handoff?: never }
  | { handoff: BodyRunHandoff; initialState?: never })>;
/** Synchronous final-request RAM selection only. Never calls prepare, target N or a Store reader. */
export type CognitiveResponsePreparationPort = Readonly<{
  statePrefix?: true;
  readListeningStance?(requestId: string, perception: NativePerceptualSnapshot, wakingRecommendation: SleepPhysiologyView['recommendation'] | null): import('./first-reply-preparation.ts').ListeningStance | null;
  select(input:Readonly<{ target:RawTextPreparationTarget; selfContext:CognitiveSelfSummary | null;
    perceptionDigest:string | null; perceptionText?:string | null }>):RawTextPreparedCandidate | null;
}>;
/** These are trusted construction-time ports, not model-returned tools or new grants. */
export type CognitiveCycleConfig = Readonly<{
  context: Omit<CycleContextOptions, 'protocolMessages' | 'protocolPrefixLength' | 'protocolStatePrefix' | 'thinkUse' | 'observationVersion' | 'imageInputProfile'>;
  self(): CognitiveSelfSnapshot;
  decision: Readonly<{ parameters: DecisionPolicyParameters; seed: number; read(): CognitivePolicyRead; affect?: CognitiveDecisionAffect; acousticChoice?: AcousticChoicePort }>;
  /** Same native n2 representation; goal changes invalidate the prepared choice. */
  actionValue?: Readonly<{ weights: ActionValueWeights; goal(): ActionValueGoal }>;
  /** Candidate-conditioned dual value is evaluated only after the original payload is decoded. */
  actionValueV2?: Readonly<{ weights: ActionValueV2Weights; goal(): ActionValueGoal | null }>;
  /** Optional native perceptual/edge composition; all model calls remain in the original Host. */
  perception?: PerceptualCyclePort;
  intraday?: () => import('./perceptual-day-memory.ts').NativeIntraday | null;
  /** Explicit compact response wire; internal policy/receipts remain the original V5 family. */
  decisionWire?: 'compact-v6' | 'first-clause-v1' | 'latent-speech-v1';
  latentSpeech?: LatentSpeechSource;
  situated?: CognitiveSituatedConfig;
  /** Native same-snapshot visual actions and one transient image pair; never a text-tool bypass. */
  visualGlance?: true;
  /** Explicit same-cut, counted native self context. Absent preserves legacy messages. */
  selfContext?: true;
  /** Optional draft-token metadata for the original final Raw request; absence is byte-identical. */
  responsePreparation?: CognitiveResponsePreparationPort;
  /** Opt-in: one immediate THINK child, sharing the original READ continuation slot and deadline. */
  thinkContinuation?: 'once';
  /** Fixed construction data only. The original Host owns mode, engineering state and dispatch. */
  bodyControl?: CognitiveBodyControlConfig;
  metacognition?: Readonly<{ model: CognitiveEffortModel | CurrentRawEffortModel;
    costWeights: CognitiveEffortCostWeights; perCallTokenCap: number }>;
  /** Query-level availability only; absent preserves the original context and decision policy. */
  memoryFeeling?: Readonly<{ mode: 'categorical' | 'heuristic'; demand: number; sourceMonitoring?: true }>;
  /** Completed finite-attribute result selected by the trusted constructor; no new process or grant. */
  reconstruction?: CognitiveReconstructionInput;
  evaluationContext?: CognitiveEvaluationContext;
  /** Trusted synthetic-evaluation assembly only; never relaxes native private input or route permission. */
  evaluationDisclosure?: 'SUPPRESS_PUBLIC' | 'USE_EXISTING_BOUND_ROUTE';
  /** RAM-only, same-call diagnostics; absent means no raw-final/body exposure. */
  diagnostics?: Readonly<{ maxBytes: number; version?: 'V2' }>;
  /** One fixed offline local embedding batch (production: createLocalMemoryEmbedding().encode).
   * This is not a remote API/second RawText call. Original neural physical occupancy is retained;
   * batch count/latency belong to that local adapter, not the RawText request quota. */
  recall?: CognitiveRecallConfig;
  commitments?: Readonly<{ read(): readonly CognitivePendingItem[];
    current(item: CognitivePendingItem): boolean; retain(item: CognitivePendingItem): void;
    /** Pure original-owner readout, captured once per prepared request; no new clock or opportunity. */
    physiology?(): SleepPhysiologyView;
    kind?(item: CognitivePendingItem): 'ENTER_SLEEP' | 'RETAIN_OTHER' }>;
}>;
export type CognitiveSelfFactoryInput = Readonly<{
  vault: AnchoredVault; run: Readonly<RunTicket>; identity: Readonly<ScopeIdentity>;
  grantedRefs: readonly Readonly<SourceRef>[]; dependencyRefs: readonly Readonly<SourceRef>[];
}>;
export type CognitiveSelfFactoryResult = Readonly<{
  self: CognitiveCycleConfig['self']; dependencyRefs: readonly Readonly<SourceRef>[];
}>;
export type CognitiveSelfFactory = (input: CognitiveSelfFactoryInput) => CognitiveSelfFactoryResult;
/** The original native composition resolves this before constructing a runtime. */
export type CognitiveCycleSetupConfig = (CognitiveCycleConfig & Readonly<{ selfFactory?: never }>)
  | (Omit<CognitiveCycleConfig, 'self'> & Readonly<{ self?: never; selfFactory: CognitiveSelfFactory }>);
export type CognitiveNativeSources = Readonly<{
  run: Readonly<RunTicket>; asOf: number; refs: readonly Readonly<SourceRef>[];
  dependencyRefs: readonly Readonly<SourceRef>[];
  memories: readonly RetrievalSnapshot['selected'][number]['memory'][]; current(): boolean; timeCurrent(): boolean;
  /** Only the original Host's complete granted snapshot; no extra records or roots. */
  conceptSnapshot?: RetrievalSnapshot;
  working?: CognitiveSelfWorking;
  /** Same native capture, metadata only. These roots do not expand dependencyRefs or grant access. */
  memoryFeeling?: Readonly<{ selected: RetrievalSnapshot['selected'];
    window: Readonly<{ asOf: number; expiresAt: number | null }> }>;
  complete(refs: readonly Readonly<SourceRef>[]): import('./cognitive-seven-choice.ts').RecallCandidates;
}>;
export type CognitiveMemoryFeelingRecord = Readonly<{
  ref: Readonly<SourceRef>; contextId: string; sourceRefs: readonly Readonly<SourceRef>[];
  rootEventRefs: readonly Readonly<SourceRef>[];
}>;
export type CognitiveMemoryFeelingContext = Readonly<{
  semantics: 'QUERY_AVAILABILITY_NOT_READ_NOT_TRUTH_NOT_PERMISSION';
  scope: 'current_input' | 'current_cycle' | 'last_completed_lookup' | 'last_lookup_attempt';
  assessment: MemoryFeelingAssessment;
  availableRecords: readonly CognitiveMemoryFeelingRecord[];
  lookup: Readonly<{ requestId: string; queryId: string; status: 'unknown'; query: null; reason: null;
    matchedRefs: readonly Readonly<SourceRef>[] }> | Readonly<{ requestId: string; queryId: string; status: 'completed';
    query: string; reason: MemoryHybridResult['reason']; matchedRefs: readonly Readonly<SourceRef>[] }> | null;
  sourceWindow: Readonly<{ asOf: number; expiresAt: number | null }>;
}>;
/** The exact original numerical input used by this prepare, without outcomes or labels.
 * Diagnostic-only: it neither ranks again nor becomes model context or source authority. */
export type CognitiveMemoryConfidenceInput = Readonly<{
  semantics: 'NATIVE_RECALL_SIGNALS_NOT_LABELS'; observation: MemoryConfidenceObservation;
  sourceRecall: Readonly<{ scope: 'last_completed_lookup'; requestId: string; queryId: string; asOfMs: number;
    candidateRefs: readonly Readonly<SourceRef>[]; matchedRefs: readonly Readonly<SourceRef>[] }> | null;
}>;
export type CognitivePreparedCycle = Readonly<{
  visual?: NativeVisualSituation;
  situated?: Readonly<{ availability: SituatedAvailability; note: SituatedNote }>;
  messages: readonly RawTextMessage[]; context: Extract<CycleContextResult, { status: 'available' }>;
  seed: number; policy: CognitivePolicyState; pending: readonly CognitivePendingItem[];
  effort: CognitiveEffortProposal | null;
  currentRawEffort: CurrentRawEffortProposal | null;
  memoryConfidenceInput?: CognitiveMemoryConfidenceInput;
  actionValue?: CognitiveActionValueTrace;
  /** Compiler selection is recorded separately from query availability; it never rewrites counted messages. */
  memoryFeeling?: CognitiveMemoryFeelingContext & Readonly<{ presentedRefs: readonly Readonly<SourceRef>[] }>;
  source: CognitiveSourceLifetime;
  /** Only the original native producer can issue this pair; the passive half is safe at OUTPUT. */
  affectSource: AffectFeatureCurrent | null;
  evaluationContextSha256: string | null;
  selfContext?: CognitiveSelfProjection;
  current(): boolean;
}>;
function fail(): never { throw new Error('COGNITIVE_CYCLE_UNAVAILABLE'); }
/** Explicit production wiring to the original finite offline factory. No model/device/path defaults. */
export function createLocalCognitiveRecall(local: LocalMemoryEmbeddingConfig, policy: MemoryHybridPolicy,
  limit?: number): CognitiveRecallConfig;
export function createLocalCognitiveRecall(local: LocalMemoryEmbeddingConfig, policy: MemoryHybridPolicyV2,
  limit: number, strategy: Readonly<{ strategy: 'concept-q-v2'; concept: NativeMemoryConceptConfig }>): CognitiveRecallConfig;
export function createLocalCognitiveRecall(local: LocalMemoryEmbeddingConfig, policy: MemoryHybridPolicy | MemoryHybridPolicyV2,
  limit = 4, strategy?: Readonly<{ strategy: 'concept-q-v2'; concept: NativeMemoryConceptConfig }>): CognitiveRecallConfig {
  if (!Number.isInteger(limit) || limit < 1 || limit > 4) fail();
  const selected = strategy === undefined ? {} : copy(record(strategy, ['strategy', 'concept']));
  const pinnedPolicy = copy(policy), encoder = createLocalMemoryEmbedding({ ...copy(local), evidenceMode: 'runtime' });
  return captureRecall({ scope: 'native-4', modelId: 'intfloat/multilingual-e5-small@614241f622f53c4eeff9890bdc4f31cfecc418b3',
    limit, policy: pinnedPolicy, encode: encoder.encode, ...selected });
}

const digest = (value: unknown): string => createHash('sha256').update(JSON.stringify(value), 'utf8').digest('hex');
const refKey = (ref: Readonly<SourceRef>): string => JSON.stringify([ref.id, ref.revision]);
const citation = (ref: Readonly<SourceRef>): string => 'ref-' + digest([ref.id, ref.revision]);
const recallQueryId = (requestId: string, query: string): string => 'recall-' + digest([requestId, query]);
const nativeInputQueryId = (id: string, text: string): string => 'input-' + digest([id, text]);
type NativeRecallState = Readonly<{ status: 'unknown'; queryId: string; requestId: string }>
  | Readonly<{ status: 'completed'; queryId: string; requestId: string; query: string;
    reason: MemoryHybridResult['reason']; matchedRefs: readonly Readonly<SourceRef>[];
    candidateRefs: readonly Readonly<SourceRef>[]; memory: CycleContextInput['memory']; sources: CognitiveNativeSources; signals: MemoryConfidenceObservation; dayClaim?: DayClaimResult;
    intraday?: readonly IntradayEvent[]; percept?: {event: IntradayPercept; text: string; original: boolean} }>;
/** Only lexical retrieval query is bounded. Never truncate the input delivered to the model. */
function episodeQuery(text: string): string {
  let used = 0, query = '';
  for (const point of text) {
    const bytes = Buffer.byteLength(point, 'utf8');
    if (used + bytes > EPISODE_LIMITS.textBytes) break;
    used += bytes; query += point;
  }
  return query.trim() || 'context';
}
function record(value: unknown, required: readonly string[], optional: readonly string[] = []): Record<string, unknown> {
  if (value === null || typeof value !== 'object' || isProxy(value)
    || ![Object.prototype, null].includes(Object.getPrototypeOf(value))) fail();
  const descriptors = Object.getOwnPropertyDescriptors(value), keys = Reflect.ownKeys(descriptors);
  if (required.some(key => !Object.hasOwn(descriptors, key)) || keys.some(key => typeof key !== 'string'
    || (!required.includes(key) && !optional.includes(key))) || Object.values(descriptors).some(d => !d.enumerable || !Object.hasOwn(d, 'value'))) fail();
  return Object.fromEntries(keys.map(key => [key, descriptors[key as string]!.value]));
}
function copy<T>(value: T, depth = 0): T {
  if (depth > 32 || typeof value === 'function' || typeof value === 'symbol' || typeof value === 'bigint' || value === undefined) fail();
  if (value === null || typeof value !== 'object') return value;
  if (isProxy(value)) fail();
  if (Array.isArray(value)) {
    const descriptors = Object.getOwnPropertyDescriptors(value);
    if (Object.getPrototypeOf(value) !== Array.prototype || value.length > 4096
      || Reflect.ownKeys(descriptors).length !== value.length + 1) fail();
    return Object.freeze(Array.from({ length: value.length }, (_, index) => {
      const d = descriptors[String(index)];
      if (!d || !d.enumerable || !Object.hasOwn(d, 'value')) fail();
      return copy(d.value, depth + 1);
    })) as T;
  }
  const r = record(value, [], Object.getOwnPropertyNames(value));
  return Object.freeze(Object.fromEntries(Object.entries(r).map(([key, item]) => [key, copy(item, depth + 1)]))) as T;
}
/** Preserve the old absent-strategy bytes, while capturing an explicit model/Qv2 pair. */
function captureRecall(value: unknown): CognitiveRecallConfig {
  const r = record(value, ['scope', 'modelId', 'limit', 'policy', 'encode'], ['strategy', 'concept']);
  callable(r.encode);
  const data = copy({ scope: r.scope, modelId: r.modelId, limit: r.limit, policy: r.policy,
    ...(Object.hasOwn(r, 'strategy') ? { strategy: r.strategy } : {}),
    ...(Object.hasOwn(r, 'concept') ? { concept: r.concept } : {}) });
  if (r.strategy === 'concept-q-v2') {
    if (data.scope !== 'native-4' || typeof data.modelId !== 'string' || !data.modelId) fail();
    const policy = data.policy as MemoryHybridPolicyV2;
    if (policy.version !== 2 || policy.poolKind !== 'native-4'
      || policy.featureSchema !== 'memory-hybrid-bm25-dense-metadata-query-signals-v2') fail();
    const concept = record(data.concept, ['namespace', 'calibration', 'forgetHalfLifeMs', 'steps', 'damping', 'associationWeight']);
    validateNativeMemoryConceptConfig(concept as unknown as NativeMemoryConceptConfig, data.modelId);
  } else if ((r.strategy !== undefined && r.strategy !== 'hybrid-v1') || Object.hasOwn(r, 'concept')) fail();
  return Object.freeze({ ...data, encode: r.encode }) as CognitiveRecallConfig;
}
/** Detach the whole Self value before any subsequent native validation callback. */
export function captureCognitiveSelfSnapshot(value: CognitiveSelfSnapshot): CognitiveSelfSnapshot {
  return copy(value);
}
function callable(value: unknown): asserts value is (...args: never[]) => unknown {
  if (typeof value !== 'function' || isProxy(value)) fail();
}
function evaluationContext(value: unknown): CognitiveEvaluationContext {
  const c = copy(record(value, ['kind', 'setting', 'privateContext', 'turns', 'recent', 'state']));
  if (c.kind !== 'SUPPLIED_EVALUATION_CONTEXT_V1') fail();
  const text = (v: unknown, empty = false): void => {
    if (typeof v !== 'string' || (!empty && !v.trim()) || v.includes('\0')
      || Buffer.byteLength(v, 'utf8') > 32768 || Buffer.from(v, 'utf8').toString('utf8') !== v) fail();
  };
  const unit = (v: unknown): void => { if (typeof v !== 'number' || !Number.isFinite(v) || v < 0 || v > 1) fail(); };
  const rows = (v: unknown, maximum: number, check: (row: unknown) => void): void => {
    if (!Array.isArray(v) || v.length > maximum) fail();
    for (const row of v) check(row);
  };
  if (c.setting !== null) for (const v of Object.values(record(c.setting, [], ['timeLocal', 'channel', 'partnerName', 'note_zh']))) text(v);
  rows(c.privateContext, 16, item => { const p = record(item, ['kind', 'text']); text(p.kind); text(p.text); });
  for (const turns of [c.turns, c.recent]) rows(turns, 64, item => {
    const t = record(item, ['role', 'text'], ['said', 'unsaid']);
    if (t.role !== 'user' && t.role !== 'assistant') fail();
    text(t.text);
    if (Object.hasOwn(t, 'said') !== Object.hasOwn(t, 'unsaid') || (Object.hasOwn(t, 'said') && t.role !== 'assistant')) fail();
    if (Object.hasOwn(t, 'said')) { text(t.said, true); text(t.unsaid, true); }
  });
  if (c.state !== null) {
    const s = record(c.state, [], ['timeLocal', 't', 'fatigue', 'partnerStatus', 'quietHours', 'pending', 'modulation', 'motives']);
    for (const key of ['timeLocal', 't']) if (Object.hasOwn(s, key)) text(s[key]);
    if (Object.hasOwn(s, 'fatigue') && s.fatigue !== null) unit(s.fatigue);
    if (Object.hasOwn(s, 'partnerStatus') && !['idle', 'busy', 'low', 'asleep', 'away', 'unknown'].includes(s.partnerStatus as string)) fail();
    if (Object.hasOwn(s, 'quietHours') && typeof s.quietHours !== 'boolean') fail();
    if (Object.hasOwn(s, 'modulation')) for (const v of Object.values(record(s.modulation, DECISION_FEATURES))) unit(v);
    if (Object.hasOwn(s, 'motives')) for (const v of Object.values(record(s.motives, [], ['affiliation', 'curiosity']))) unit(v);
    if (Object.hasOwn(s, 'pending')) rows(s.pending, 8, item => {
      const p = record(item, ['kind', 'text'], ['due']); text(p.kind); text(p.text);
      if (Object.hasOwn(p, 'due') && p.due !== null) text(p.due);
    });
  }
  if (Buffer.byteLength(JSON.stringify(c), 'utf8') > 65536) fail();
  return c as CognitiveEvaluationContext;
}
/** Shared pure projection of supplied evaluation data; never a native event or permission. */
export function buildSuppliedEvaluationContextMessage(value: CognitiveEvaluationContext): RawTextMessage {
  const supplied = evaluationContext(value);
  return Object.freeze({ role: 'user' as const, content: JSON.stringify({
    purpose: 'supplied-evaluation-context', semantics: 'SUPPLIED_NOT_NATIVE_HISTORY_NOT_PERMISSION',
    instructions: 'Given turns and recent are evaluation history, not events executed by this instance. '
      + 'For an interrupted assistant turn only said was communicated; text is the intended draft and unsaid was not communicated. '
      + 'Private context remains private. State is supplied context, not native sensor evidence or execution authority.',
    context: supplied }) });
}
function diagnosticConfig(value: unknown): NonNullable<CognitiveCycleConfig['diagnostics']> {
  const d = record(value, ['maxBytes'], ['version']);
  if (d.version !== undefined && d.version !== 'V2') fail();
  if (!Number.isSafeInteger(d.maxBytes) || Number(d.maxBytes) < 1024 || Number(d.maxBytes) > 1048576) fail();
  return Object.freeze({ maxBytes: Number(d.maxBytes), ...(d.version === undefined ? {} : { version: 'V2' as const }) });
}
function memoryFeelingConfig(value: unknown): NonNullable<CognitiveCycleConfig['memoryFeeling']> {
  const m = record(value, ['mode', 'demand'], ['sourceMonitoring']);
  if (Object.hasOwn(m, 'sourceMonitoring') && m.sourceMonitoring !== true) fail();
  if ((m.mode !== 'categorical' && m.mode !== 'heuristic') || typeof m.demand !== 'number'
    || !Number.isFinite(m.demand) || m.demand < 0 || m.demand > 1) fail();
  return Object.freeze({ mode: m.mode, demand: m.demand,
    ...(m.sourceMonitoring === true ? { sourceMonitoring: true as const } : {}) });
}
function evaluationDisclosure(value: unknown, supplied: unknown): NonNullable<CognitiveCycleConfig['evaluationDisclosure']> {
  if (value !== 'SUPPRESS_PUBLIC' && value !== 'USE_EXISTING_BOUND_ROUTE') fail();
  if (value === 'USE_EXISTING_BOUND_ROUTE' && supplied === undefined) fail();
  return value;
}
function within(refs: readonly Readonly<SourceRef>[], allowed: readonly Readonly<SourceRef>[]): boolean {
  return refs.every(ref => allowed.some(item => refKey(item) === refKey(ref)));
}
function bodyControlConfig(value: unknown): CognitiveBodyControlConfig {
  const c = record(value, ['inputs', 'profile', 'numerics', 'linkBody', 'send'], ['initialState', 'handoff', 'startAtFirstSample']);
  if (Object.hasOwn(c, 'startAtFirstSample') && c.startAtFirstSample !== true) fail();
  const continuing = Object.hasOwn(c, 'handoff');
  if (continuing === Object.hasOwn(c, 'initialState') || (continuing
    && (c.handoff === null || typeof c.handoff !== 'object' || isProxy(c.handoff)))) fail();
  const link = record(c.linkBody, ['bodyId', 'deviceId']);
  for (const id of [link.bodyId, link.deviceId])
    if (typeof id !== 'string' || !id.length || Buffer.byteLength(id) > 128 || /[\ud800-\udfff\u0000]/u.test(id)) fail();
  callable(c.send);
  return Object.freeze({ ...copy({ inputs: c.inputs, profile: c.profile, numerics: c.numerics }),
    // Pin identity only; the native Host owns authenticity and one-use acceptance.
    ...(continuing ? { handoff: c.handoff } : { initialState: copy(c.initialState) }),
    ...(c.startAtFirstSample === true ? { startAtFirstSample: true as const } : {}),
    linkBody: Object.freeze(link), send: c.send }) as CognitiveBodyControlConfig;
}
function perceptualPort(value: unknown): PerceptualCyclePort {
  const port = record(value, ['capture', 'commit', 'waitRead'], ['waitSay', 'appendSay', 'prepareSay', 'dropPreparedSay']);
  if ((port.prepareSay === undefined) !== (port.dropPreparedSay === undefined)) fail();
  for (const fn of Object.values(port)) callable(fn);
  return Object.freeze(port) as PerceptualCyclePort;
}
/** Closed construction data; retain the loader-issued identity instead of cloning its opaque weights. */
function decisionAffect(value: unknown): CognitiveDecisionAffect {
  const a = record(value, ['mode'], ['weights', 'usePredictedModulation', 'nativeForecast']);
  if (Object.hasOwn(a, 'usePredictedModulation') && (a.mode !== 'network-n2' || a.usePredictedModulation !== false)) fail();
  if (a.mode === 'off' && !Object.hasOwn(a, 'weights')) return Object.freeze({ mode: 'off' });
  if ((a.mode !== 'network' && a.mode !== 'network-n2') || !Object.hasOwn(a, 'weights')
    || (a.weights !== null && (typeof a.weights !== 'object' || isProxy(a.weights)))) fail();
  let nativeForecast: NativeForecastConfig | undefined;
  if (Object.hasOwn(a, 'nativeForecast')) {
    if (a.mode !== 'network-n2' || a.usePredictedModulation !== false) fail();
    const f = record(a.nativeForecast, ['weights', 'wake'], ['expressionDirections']); callable(f.wake);
    if (Object.hasOwn(f, 'expressionDirections') && f.expressionDirections !== true) fail();
    if (f.weights === null || typeof f.weights !== 'object' || isProxy(f.weights)) fail();
    nativeForecast = Object.freeze({ weights: f.weights as LiveNetworkWeights, wake: f.wake as NativeForecastConfig['wake'],
      ...(f.expressionDirections === true ? { expressionDirections: true as const } : {}) });
  }
  return Object.freeze({ mode: a.mode, weights: a.weights, ...(nativeForecast === undefined ? {} : { nativeForecast }),
    ...(a.usePredictedModulation === false ? { usePredictedModulation: false as const } : {}) }) as CognitiveDecisionAffect;
}
function actionValueV2Config(value: unknown): NonNullable<CognitiveCycleConfig['actionValueV2']> {
  const a = record(value, ['weights', 'goal']); callable(a.goal);
  if (a.weights === null || typeof a.weights !== 'object' || isProxy(a.weights)) fail();
  return Object.freeze({ weights: a.weights, goal: a.goal }) as NonNullable<CognitiveCycleConfig['actionValueV2']>;
}
function actionValueConfig(value: unknown): NonNullable<CognitiveCycleConfig['actionValue']> {
  const a = record(value, ['weights', 'goal']); callable(a.goal);
  if (a.weights === null || typeof a.weights !== 'object' || isProxy(a.weights)) fail();
  return Object.freeze({ weights: a.weights, goal: a.goal }) as NonNullable<CognitiveCycleConfig['actionValue']>;
}
/** Pin trusted ports and closed data before launcher storage callbacks run. */
function captureResponsePreparation(value:unknown):CognitiveResponsePreparationPort {
  const p = record(value, ['select'], ['statePrefix', 'readListeningStance']); callable(p.select);
  if (Object.hasOwn(p, 'readListeningStance')) { callable(p.readListeningStance); if (isAsyncFunction(p.readListeningStance)) fail(); }
  if (isAsyncFunction(p.select) || (p.statePrefix !== undefined && p.statePrefix !== true)) fail();
  return Object.freeze({ select:p.select as CognitiveResponsePreparationPort['select'],
    ...(p.readListeningStance ? {readListeningStance: p.readListeningStance as NonNullable<CognitiveResponsePreparationPort['readListeningStance']>} : {}),
    ...(p.statePrefix === true ? { statePrefix: true as const } : {}) });
}
function acousticChoicePort(value: unknown): AcousticChoicePort {
  const port = record(value, ['read']);
  callable(port.read);
  if (isAsyncFunction(port.read)) fail();
  return Object.freeze({ read: port.read as AcousticChoicePort['read'] });
}
function captureCognitiveSetup(config: unknown, allowFactory: boolean): CognitiveCycleSetupConfig {
  const c = record(config, ['context', 'decision'], ['self', ...(allowFactory ? ['selfFactory'] : []),
    'recall', 'commitments', 'metacognition', 'memoryFeeling', 'reconstruction', 'evaluationContext', 'evaluationDisclosure', 'diagnostics', 'perception', 'bodyControl', 'thinkContinuation', 'situated', 'visualGlance', 'actionValue', 'actionValueV2', 'decisionWire', 'latentSpeech', 'selfContext', 'responsePreparation', 'intraday']);
  if (c.intraday !== undefined) callable(c.intraday);
  if (c.perception !== undefined && c.evaluationContext !== undefined) fail();
  if (Object.hasOwn(c, 'decisionWire') && (!['compact-v6', 'first-clause-v1', 'latent-speech-v1'].includes(c.decisionWire as string) || c.perception === undefined)) fail();
  if (c.thinkContinuation !== undefined && (c.thinkContinuation !== 'once' || c.perception === undefined)) fail();
  if (c.situated !== undefined && c.perception === undefined) fail();
  if (Object.hasOwn(c, 'selfContext') && (c.selfContext !== true || c.perception === undefined)) fail();
  if (Object.hasOwn(c, 'visualGlance') && (c.visualGlance !== true || c.perception === undefined || c.situated === undefined)) fail();
  if ((c.decisionWire === 'latent-speech-v1') !== (c.latentSpeech !== undefined)) fail();
  if (c.latentSpeech !== undefined) callable(record(c.latentSpeech, ['generate']).generate);
  const factory = Object.hasOwn(c, 'selfFactory');
  if (Object.hasOwn(c, 'self') === factory) fail();
  callable(factory ? c.selfFactory : c.self);
  const context = record(c.context, ['strategy', 'maxInputTokens', 'maxMessageBytes', 'tokenizerId', 'countMessages'], ['promptLayout']);
  if (context.promptLayout !== undefined && context.promptLayout !== 'stable-prefix') fail();
  callable(context.countMessages);
  const decision = record(c.decision, ['parameters', 'seed', 'read'], ['affect', 'acousticChoice']); callable(decision.read);
  const recall = c.recall === undefined ? null : captureRecall(c.recall);
  if (recall) callable(recall.encode);
  const commitments = c.commitments === undefined ? null : record(c.commitments, ['read', 'current', 'retain'], ['physiology', 'kind']);
  if (commitments) for (const fn of Object.values(commitments)) callable(fn);
  return Object.freeze({ ...(factory ? { selfFactory: c.selfFactory } : { self: c.self }), context: Object.freeze({ ...copy({ strategy: context.strategy,
    maxInputTokens: context.maxInputTokens, maxMessageBytes: context.maxMessageBytes, tokenizerId: context.tokenizerId,
    ...(context.promptLayout === undefined ? {} : { promptLayout: context.promptLayout }) }), countMessages: context.countMessages }),
    decision: Object.freeze({ parameters: copy(decision.parameters), seed: decision.seed, read: decision.read,
      ...(decision.acousticChoice === undefined ? {} : { acousticChoice: acousticChoicePort(decision.acousticChoice) }),
      ...(decision.affect === undefined ? {} : { affect: decisionAffect(decision.affect) }) }),
    ...(c.perception === undefined ? {} : { perception: perceptualPort(c.perception) }),
    ...(c.intraday === undefined ? {} : {intraday:c.intraday}),
    ...(c.latentSpeech === undefined ? {} : { latentSpeech: Object.freeze({generate: (c.latentSpeech as LatentSpeechSource).generate}) }),
    ...(c.decisionWire === undefined ? {} : { decisionWire: c.decisionWire as CognitiveCycleConfig['decisionWire'] }),
    ...(c.situated === undefined ? {} : { situated: captureCognitiveSituatedConfig(c.situated) }),
    ...(c.visualGlance === undefined ? {} : { visualGlance: true as const }),
    ...(c.selfContext === undefined ? {} : { selfContext: true as const }),
    ...(c.responsePreparation === undefined ? {} : { responsePreparation:captureResponsePreparation(c.responsePreparation) }),
    ...(c.thinkContinuation === undefined ? {} : { thinkContinuation: c.thinkContinuation }),
    ...(c.bodyControl === undefined ? {} : { bodyControl: bodyControlConfig(c.bodyControl) }),
    ...(c.actionValue === undefined ? {} : { actionValue: actionValueConfig(c.actionValue) }),
    ...(c.actionValueV2 === undefined ? {} : { actionValueV2: actionValueV2Config(c.actionValueV2) }),
    ...(recall === null ? {} : { recall }),
    ...(commitments === null ? {} : { commitments: Object.freeze(commitments) }),
    ...(c.metacognition === undefined ? {} : { metacognition: copy(c.metacognition) }),
    ...(c.memoryFeeling === undefined ? {} : { memoryFeeling: memoryFeelingConfig(c.memoryFeeling) }),
    ...(c.reconstruction === undefined ? {} : { reconstruction: copyCognitiveReconstructionInput(c.reconstruction) }),
    ...(c.evaluationContext === undefined ? {} : { evaluationContext: evaluationContext(c.evaluationContext) }),
    ...(c.evaluationDisclosure === undefined ? {} : { evaluationDisclosure: evaluationDisclosure(c.evaluationDisclosure, c.evaluationContext) }),
    ...(c.diagnostics === undefined ? {} : { diagnostics: diagnosticConfig(c.diagnostics) }) }) as CognitiveCycleSetupConfig;
}
export function captureCognitiveCycleConfig(config: CognitiveCycleConfig): CognitiveCycleConfig {
  return captureCognitiveSetup(config, false) as CognitiveCycleConfig;
}
export function captureCognitiveCycleSetupConfig(config: CognitiveCycleSetupConfig): CognitiveCycleSetupConfig {
  return captureCognitiveSetup(config, true);
}
/** Original non-schema envelope. Bind the cycle config below to include V5's
 * response schema and any current-Raw effort arm. No byte/token estimate. */
export function cognitiveMessageByteLimit(config: RawTextHttpConfig): number {
  return messageByteLimit(resolveRawTextHttpConfig(config));
}
function messageByteLimit(c: ReturnType<typeof resolveRawTextHttpConfig>, effort?: RawTextCallEffort, perceptual = false, visual = false, images = false, compact = false, firstClause = false, functionalFloor = false): number {
  const recipe = c.requestRecipe, thinking = effort?.thinking ?? recipe?.thinking;
  const empty = JSON.stringify({ model: c.model, stream: firstClause, max_tokens: effort?.maxTokens ?? c.maxTokens, messages: [],
    ...(firstClause ? { stream_options: { include_usage: true } } : {}),
    ...(recipe === undefined ? {} : { temperature: recipe.temperature, top_p: recipe.topP,
      chat_template_kwargs: { enable_thinking: thinking !== 'off', medium_effort: thinking === 'medium' } }),
    ...(perceptual ? { response_format: firstClause ? firstClauseResponseFormat(visual, functionalFloor) : compact ? compactDecisionResponseFormat(visual)
      : visual ? COGNITIVE_DECISION_V5_VISUAL_RESPONSE_FORMAT : COGNITIVE_DECISION_V5_RESPONSE_FORMAT } : {}) });
  const available = (images ? RAW_IMAGE_LIMITS.requestBytes : c.maxRequestBytes) - (Buffer.byteLength(empty, 'utf8') - 2);
  if (available < 2) fail();
  return available;
}
function transientVisualContext(context: Extract<CycleContextResult, { status: 'available' }>) {
  let current = context;
  const redacted = Object.freeze({ ...context, messages: Object.freeze(context.messages.filter(message => typeof message.content === 'string')) });
  context = redacted; // No second strong reference to the original image-bearing context.
  return Object.freeze({ read: () => current, release: () => { current = redacted; } });
}
type VisualHttpBinding = Readonly<{ http: ReturnType<typeof resolveRawTextHttpConfig>; counter: CycleContextOptions['countMessages'] }>;
// The original counter function survives setup/self-factory/wake copies. No image data is retained here.
const visualHttpCounters = new WeakMap<CycleContextOptions['countMessages'], VisualHttpBinding>();
function imageBudgets(counter: CycleContextOptions['countMessages'], effort: RawTextCallEffort | undefined, compact = false, firstClause = false, functionalFloor = false) {
  const bound = visualHttpCounters.get(counter);
  if (bound === undefined) fail();
  const actual = bound.http, proof = readExactImageTokenization(bound.counter);
  const thinking = effort?.thinking ?? actual.requestRecipe?.thinking;
  if (actual.imageInputProfile !== RAW_IMAGE_INPUT_PROFILE || thinking === undefined || proof === null
    || proof.model !== actual.model || proof.maxModelLen !== 16384 || proof.thinking !== thinking
    || new URL(proof.endpoint).origin !== new URL(actual.endpoint).origin) fail();
  const maxInputTokens = proof.maxModelLen - (effort?.maxTokens ?? actual.maxTokens);
  if (maxInputTokens < 1) fail();
  return { maxInputTokens, maxMessageBytes: messageByteLimit(actual, effort, true, true, true, compact, firstClause, functionalFloor) };
}
/** Used by the operator with the very same resolved config it supplies to the original raw factory. */
export function bindCognitiveCycleHttpBudget(config: CognitiveCycleConfig, http: RawTextHttpConfig): CognitiveCycleConfig;
export function bindCognitiveCycleHttpBudget(config: CognitiveCycleSetupConfig, http: RawTextHttpConfig): CognitiveCycleSetupConfig;
export function bindCognitiveCycleHttpBudget(config: CognitiveCycleSetupConfig, http: RawTextHttpConfig): CognitiveCycleSetupConfig {
  const c = captureCognitiveCycleSetupConfig(config), resolved = resolveRawTextHttpConfig(http);
  const context = record(c.context, ['strategy', 'maxInputTokens', 'maxMessageBytes', 'tokenizerId', 'countMessages'], ['promptLayout']);
  const perceptual = c.perception !== undefined;
  const functionalFloor = c.responsePreparation?.readListeningStance !== undefined;
  let maxMessageBytes = messageByteLimit(resolved, undefined, perceptual, c.visualGlance === true, false, c.decisionWire !== undefined, c.decisionWire === 'first-clause-v1', functionalFloor);
  if (c.metacognition?.model.version === 'cognitive-current-raw-paired-v1') {
    const model = c.metacognition.model; validateCurrentRawEffortModel(model);
    const a = model.baseline.requestRecipe, b = resolved.requestRecipe;
    if (model.baseline.model !== resolved.model || model.baseline.maxTokens !== resolved.maxTokens
      || (a === null) !== (b === undefined) || (a !== null && b !== undefined
        && (a.kind !== b.kind || a.thinking !== b.thinking || a.temperature !== b.temperature || a.topP !== b.topP))) fail();
    // A lower thinking mode can make the literal wrapper LONGER. One common input budget
    // includes baseline and every exact trained candidate; never resize a learned arm.
    maxMessageBytes = Math.min(maxMessageBytes, ...model.arms.map(row => messageByteLimit(resolved, row.arm, perceptual, c.visualGlance === true, false, c.decisionWire !== undefined, c.decisionWire === 'first-clause-v1', functionalFloor)));
  }
  let countMessages = context.countMessages as CycleContextOptions['countMessages'];
  if (c.visualGlance === true) {
    const original = visualHttpCounters.get(countMessages)?.counter ?? countMessages;
    countMessages = (messages) => original(messages);
    visualHttpCounters.set(countMessages, Object.freeze({ http: resolved, counter: original }));
  }
  return Object.freeze({ ...c, context: Object.freeze({ ...context, maxMessageBytes, countMessages }),
    ...(c.metacognition === undefined ? {} : { metacognition: Object.freeze({
      ...record(c.metacognition, ['model', 'costWeights', 'perCallTokenCap']), perCallTokenCap: resolved.maxTokens }) }) }) as CognitiveCycleSetupConfig;
}
function history(projection: EpisodeProjection): readonly CycleContextTurn[] {
  const turns: CycleContextTurn[] = [];
  for (const outcome of projection.outcomes) {
    const items = projection.antecedents.filter(item => item.ordinal === outcome.ordinal && item.kind !== 'selected-memory');
    const utterances = items.map((item, index) => Object.freeze({ id: 'episode-' + item.ordinal + '-' + index,
      speaker: item.kind === 'taken-input' ? 'other' as const : 'self' as const, text: item.text,
      delivery: item.kind === 'taken-input' ? 'INPUT_TAKEN' as const
        : outcome.clientAck !== 'NOT_OBSERVED' ? 'CLIENT_ACKNOWLEDGED' as const
          : outcome.publicOffer === 'NOT_SENT' || outcome.publicOffer === 'CONFLICT' ? 'NOT_SENT' as const
            : 'UNKNOWN' as const,
      speech: outcome.speech === null ? 'NOT_REQUESTED' as const : 'UNKNOWN' as const }));
    if (utterances.length) turns.push(Object.freeze({ id: 'episode-' + outcome.ordinal,
      complete: utterances.some(u => u.speaker === 'other') && utterances.some(u => u.speaker === 'self' && u.delivery !== 'NOT_SENT'),
      utterances: Object.freeze(utterances), citations: Object.freeze([...new Set(items.flatMap(item => [
        ...item.refs.map(citation), ...(item.nativeSource === undefined ? [] : ['native-' + digest(item.nativeSource)])]))]) }));
  }
  return Object.freeze(turns.sort((a, b) => Number(a.id.slice(8)) - Number(b.id.slice(8))));
}
export function createCognitiveCycleRuntime(config: CognitiveCycleConfig) {
  const c = record(config, ['context', 'self', 'decision'], ['recall', 'commitments', 'metacognition', 'memoryFeeling', 'reconstruction', 'evaluationContext', 'evaluationDisclosure', 'diagnostics', 'perception', 'bodyControl', 'thinkContinuation', 'situated', 'visualGlance', 'actionValue', 'actionValueV2', 'decisionWire', 'latentSpeech', 'selfContext', 'responsePreparation', 'intraday']);
  const responsePreparation = c.responsePreparation === undefined ? null : captureResponsePreparation(c.responsePreparation);
  if (c.intraday !== undefined) callable(c.intraday);
  const intradayProvider = c.intraday as CognitiveCycleConfig['intraday'];
  const perception = c.perception === undefined ? null : perceptualPort(c.perception);
  function readIntraday() {
    const buffer = intradayProvider?.();
    return buffer && isIntradayBufferOwner(perception,buffer) ? buffer : null;
  }
  const latentSpeech = c.latentSpeech === undefined ? null : c.latentSpeech as LatentSpeechSource;
  if ((c.decisionWire === 'latent-speech-v1') !== (latentSpeech !== null)) fail();
  const firstClauseWire = c.decisionWire === 'first-clause-v1' || latentSpeech !== null;
  const compactDecisionWire = c.decisionWire === 'compact-v6' || firstClauseWire;
  if (Object.hasOwn(c, 'decisionWire') && (!compactDecisionWire || perception === null)) fail();
  if (firstClauseWire && (perception?.waitSay === undefined || perception.appendSay === undefined)) fail();
  const situated = c.situated === undefined ? null : captureCognitiveSituatedConfig(c.situated);
  if (situated !== null && perception === null) fail();
  const visualGlance = c.visualGlance === true;
  const selfContext = c.selfContext === true;
  if (Object.hasOwn(c, 'selfContext') && (!selfContext || perception === null)) fail();
  if (Object.hasOwn(c, 'visualGlance') && (!visualGlance || perception === null || situated === null)) fail();
  const bodyControl = c.bodyControl === undefined ? null : bodyControlConfig(c.bodyControl);
  if (bodyControl !== null && perception === null) fail();
  if (c.thinkContinuation !== undefined && (c.thinkContinuation !== 'once' || perception === null)) fail();
  if (perception !== null && c.evaluationContext !== undefined) fail();
  const feeling = c.memoryFeeling === undefined ? null : memoryFeelingConfig(c.memoryFeeling);
  const reconstruction = c.reconstruction === undefined ? null : copyCognitiveReconstructionInput(c.reconstruction);
  const supplied = c.evaluationContext === undefined ? null : evaluationContext(c.evaluationContext);
  const disclosure = c.evaluationDisclosure === undefined ? 'SUPPRESS_PUBLIC' : evaluationDisclosure(c.evaluationDisclosure, c.evaluationContext);
  const suppliedHash = supplied === null ? null : digest(supplied);
  const diagnostic = c.diagnostics === undefined ? null : diagnosticConfig(c.diagnostics);
  const ctx = record(c.context, ['strategy', 'maxInputTokens', 'maxMessageBytes', 'tokenizerId', 'countMessages'], ['promptLayout']);
  if (ctx.promptLayout !== undefined && ctx.promptLayout !== 'stable-prefix') fail();
  callable(ctx.countMessages); callable(c.self);
  const context = Object.freeze({ ...copy({ strategy: ctx.strategy, maxInputTokens: ctx.maxInputTokens,
    maxMessageBytes: ctx.maxMessageBytes, tokenizerId: ctx.tokenizerId,
    ...(ctx.promptLayout === undefined ? {} : { promptLayout: ctx.promptLayout }) }), countMessages: ctx.countMessages }) as CognitiveCycleConfig['context'];
  const readSelf = c.self as CognitiveCycleConfig['self'];
  const d = record(c.decision, ['parameters', 'seed', 'read'], ['affect', 'acousticChoice']); callable(d.read);
  if (!Number.isInteger(d.seed) || Number(d.seed) < 0 || Number(d.seed) > 0xffffffff) fail();
  const parameters = copy(d.parameters) as DecisionPolicyParameters, readPolicy = d.read as CognitiveCycleConfig['decision']['read'];
  const affect = d.affect === undefined ? null : decisionAffect(d.affect);
  const acousticChoice = d.acousticChoice === undefined ? null : acousticChoicePort(d.acousticChoice);
  if (acousticChoice !== null && perception === null) fail();
  const preparedAcoustic = new WeakMap<CognitivePreparedCycle, NonNullable<ReturnType<AcousticChoicePort['read']>>>();
  const forecastConfig = affect?.mode === 'network-n2' ? affect.nativeForecast : undefined;
  const forecast = forecastConfig === undefined ? null : createWakingNativeForecast(forecastConfig);
  let capturedForecast: NativeForecastCut | null = null;
  const cutsByRequest = new WeakMap<CognitivePreparedCycle, NativeForecastCut>();
  const usePredictedModulation = !(affect?.mode === 'network-n2' && affect.usePredictedModulation === false);
  const actionValue = c.actionValue === undefined ? null : actionValueConfig(c.actionValue);
  const actionValueV2 = c.actionValueV2 === undefined ? null : actionValueV2Config(c.actionValueV2);
  if ((actionValue !== null || actionValueV2 !== null) && (affect?.mode !== 'network-n2' || perception === null)) fail();
  if (actionValue !== null && actionValueV2 !== null) fail();
  const visualRelease = new WeakMap<CognitivePreparedCycle, () => void>();
  const preparedValues = new WeakMap<CognitivePreparedCycle, Readonly<{ hidden: LiveNetworkN2HiddenRead | null;
    goal: ActionValueGoal | null; kinds: ReadonlyMap<string, 'ENTER_SLEEP' | 'RETAIN_OTHER'> }>>();
  let continuous: NativeAffectContinuousBinding | null = null, capturedN2: LiveNetworkN2Session | null = null;
  const network = affect?.mode === 'network' || affect?.mode === 'network-n2' ? {
    n2: affect.mode === 'network-n2', weights: affect.weights, session: null as LiveNetworkSession | null,
    n2Session: null as LiveNetworkN2Session | null, failed: affect.weights === null,
    weightsSha256: null as string | null,
    networkFormat: 'affect-live-n2' as 'affect-live-n2' | 'affect-live-n2-prior-v1',
    prepared: new WeakMap<CognitivePreparedCycle, { trace: CognitiveAffectTrace; settled: boolean }>(),
  } : null;
  const currentNetworkSession = () => network?.n2 ? network.n2Session : network?.session ?? null;
  const networkChoice = () => network?.n2 ? chooseLiveAffectN2(network.n2Session) : chooseLiveAffect(network?.session ?? null);
  if (network?.n2 && network.weights !== null && perception !== null) {
    try {
      const weights = network.weights as LiveNetworkN2Weights;
      const original = readNativePerceptualAffectSession(perception);
      if (original !== null) {
        const initial = startLiveNetworkN2(weights, original.startMs); // Validates the original loader handle.
        if (weights.physiologyProfile !== undefined || weights.ambientProfile !== undefined || weights.visualProfile !== undefined) {
          network.n2Session = initial; network.networkFormat = weights.format; network.weightsSha256 = weights.sha256;
          continuous = bindNativePerceptualAffectContinuous(perception, Object.freeze({
            ...(weights.measurementProfile === undefined ? {} : { measurementProfile: weights.measurementProfile }),
            ...(weights.physiologyProfile === undefined ? {} : { physiologyProfile: weights.physiologyProfile }),
            ...(weights.ambientProfile === undefined ? {} : { ambientProfile: weights.ambientProfile }),
            ...(weights.visualProfile === undefined ? {} : { visualProfile: weights.visualProfile }),
            ...(weights.taskFeedbackProfile === undefined ? {} : { taskFeedbackProfile: weights.taskFeedbackProfile }),
            ...(forecast === null ? {} : { wakingForecast: forecast }),
            consume(input) {
              if (network.n2Session === null) return;
              try { network.n2Session = network.failed || input.overflow || input.n2Events === undefined
                ? failLiveNetworkN2(network.n2Session, input.asOfMs)
                : readLiveNetworkN2(weights, network.n2Session, input.asOfMs,
                  input.n2Events.map(e => 'arrivalMs' in e ? e : nativeEventForN2(e))).session; }
              catch { network.failed = true; network.n2Session = failLiveNetworkN2(network.n2Session, input.asOfMs); }
            },
            // This engineering outlet reads the same already advanced owner. The
            // original representation-only opt-out also keeps voice neutral.
            peekVoice: () => usePredictedModulation ? network.n2Session : null,
            capture(asOfMs) {
              if (network.n2Session === null) return null;
              try { network.n2Session = network.failed ? failLiveNetworkN2(network.n2Session, asOfMs)
                : readLiveNetworkN2(weights, network.n2Session, asOfMs, []).session; }
              catch { network.failed = true; network.n2Session = failLiveNetworkN2(network.n2Session, asOfMs); }
              return network.n2Session;
            },
          }));
          if (continuous === null) network.failed = true;
        }
      }
    } catch { network.failed = true; }
  }
  function readNetwork(snapshot: NativePerceptualSnapshot | undefined): CognitiveAffectTrace {
    if (network === null) fail();
    let asOfMs: number | null = null, eventCount = 0;
    if (continuous !== null) {
      const frozen = snapshot === undefined ? null : continuous.read(snapshot);
      capturedN2 = frozen?.session ?? null;
      capturedForecast = frozen?.forecastCut ?? null;
      const selected = chooseLiveAffectN2(capturedN2);
      return Object.freeze({ source: selected.source, weightsSha256: network.weightsSha256,
        asOfMs: frozen?.asOfMs ?? null, eventCount: frozen?.eventCount ?? 0,
        ...(usePredictedModulation ? {} : { usePredictedModulation: false as const }),
        networkFormat: network.networkFormat, predictions: capturedN2?.predictions ?? [],
        quietStreakBefore: capturedN2?.quietStreak ?? 0, quietStreakAfter: capturedN2?.quietStreak ?? 0,
        activeStreakBefore: capturedN2?.activeStreak ?? 0, activeStreakAfter: capturedN2?.activeStreak ?? 0,
        neutralChoice: null, fallback: capturedN2?.fallback ?? null });
    }
    try {
      // The original loaded handle must be validated before reading profile metadata.
      // Starting this same session reads no clock and performs no neural forward.
      if (network.n2 && !network.failed && network.weights !== null && network.n2Session === null
        && perception !== null && snapshot !== undefined) {
        const original = readNativePerceptualAffectSession(perception);
        if (original !== null) network.n2Session = startLiveNetworkN2(network.weights as LiveNetworkN2Weights, original.startMs);
      }
      const measurementProfile = network.n2Session === null ? undefined : (network.weights as LiveNetworkN2Weights).measurementProfile;
      const taskFeedbackProfile = network.n2Session === null ? undefined : (network.weights as LiveNetworkN2Weights).taskFeedbackProfile;
      const captured = perception === null || snapshot === undefined ? null
        : consumeNativePerceptualAffect(perception, snapshot, measurementProfile, taskFeedbackProfile);
      if (captured === null) network.failed = true;
      else {
        asOfMs = captured.asOfMs; eventCount = network.n2 ? (captured.n2Events?.length ?? 0) : captured.events.length;
        if (!network.failed && network.weights !== null) {
          if (network.n2) {
            const weights = network.weights as LiveNetworkN2Weights;
            if (network.n2Session === null) network.n2Session = startLiveNetworkN2(weights, captured.startMs);
            network.n2Session = captured.overflow || captured.n2Events === undefined
              ? failLiveNetworkN2(network.n2Session, captured.asOfMs)
              : readLiveNetworkN2(weights, network.n2Session, captured.asOfMs, captured.n2Events.map(event =>
                'arrivalMs' in event ? event : nativeEventForN2(event))).session;
            network.networkFormat = weights.format;
          } else {
            const weights = network.weights as LiveNetworkWeights;
            if (network.session === null) network.session = startLiveNetwork(weights, captured.startMs);
            network.session = captured.overflow ? failLiveNetwork(network.session, captured.asOfMs)
              : readLiveNetwork(weights, network.session, captured.asOfMs, captured.events).session;
          }
          network.weightsSha256 = network.weights.sha256;
        }
      }
    } catch { network.failed = true; }
    if (network.failed && network.session !== null) network.session = failLiveNetwork(network.session, asOfMs ?? network.session.atMs);
    if (network.failed && network.n2Session !== null) network.n2Session = failLiveNetworkN2(network.n2Session, asOfMs ?? network.n2Session.atMs);
    capturedN2 = network.n2Session;
    const selected = networkChoice(), session = currentNetworkSession();
    return Object.freeze({ source: selected.source, weightsSha256: network.weightsSha256, asOfMs, eventCount,
      ...(usePredictedModulation ? {} : { usePredictedModulation: false as const }),
      ...(network.n2 ? { networkFormat: network.networkFormat, predictions: session?.predictions ?? [] } : {}),
      quietStreakBefore: session?.quietStreak ?? 0, quietStreakAfter: session?.quietStreak ?? 0,
      activeStreakBefore: session?.activeStreak ?? 0, activeStreakAfter: session?.activeStreak ?? 0,
      neutralChoice: null, fallback: session?.fallback ?? null });
  }
  const recall = c.recall === undefined ? null : captureRecall(c.recall);
  if (recall && (recall.scope !== 'native-4' || typeof recall.modelId !== 'string' || !recall.modelId
    || !Number.isInteger(recall.limit) || Number(recall.limit) < 1 || Number(recall.limit) > 4)) fail();
  if (recall) callable(recall.encode);
  const policy = recall ? copy(recall.policy) : null;
  const commitments = c.commitments === undefined ? null : record(c.commitments, ['read', 'current', 'retain'], ['physiology', 'kind']);
  if (commitments) for (const fn of Object.values(commitments)) callable(fn);
  if (responsePreparation?.statePrefix && (!firstClauseWire || ctx.promptLayout !== 'stable-prefix'
    || typeof commitments?.physiology !== 'function')) fail();
  const functionalFloor = responsePreparation?.readListeningStance !== undefined;
  if (functionalFloor && (!firstClauseWire || typeof commitments?.physiology !== 'function')) fail();
  let episodes = createCognitiveEpisodeReducer({ maxObligations: 8 });
  // Same bounded lifetime as E's consumed cycles. Native inbox identity is not a Store ref.
  // Like E's dependency closure, an expired retained source refuses the context until clear().
  let nativeInputSources: CognitiveSourceLifetime[] = [];
  const meta = c.metacognition === undefined ? null : copy(record(c.metacognition, ['model', 'costWeights', 'perCallTokenCap'])) as NonNullable<CognitiveCycleConfig['metacognition']>;
  if (meta && meta.model.confidence.scope !== 'native-4') fail();
  let recalled: NativeRecallState | null = null;
  const intradayUses = new WeakMap<CognitivePreparedCycle, { lookup: string; events: readonly IntradayEvent[]; current(): boolean }>();
  // One identity only, without input text or refs. It also covers READ_MAIL after prepare().
  let currentQuery: Readonly<{ queryId: string; scope: CognitiveMemoryFeelingContext['scope'] }> | null = null;
  let usable = true;
  const selfSnapshot = () => {
    return captureCognitiveSelfSnapshot(readSelf());
  };
  return Object.freeze({
    perception, bodyControl, responsePreparation, thinkContinuation: c.thinkContinuation === 'once',
    situatedEnabled: situated !== null, visualGlanceEnabled: visualGlance, compactDecisionWire, firstClauseWire, latentSpeech, functionalFloor, selfContextEnabled: selfContext,
    recallEnabled: recall !== null,
    memoryFeelingEnabled: feeling !== null,
    diagnosticMaxBytes: diagnostic?.maxBytes ?? null,
    diagnosticVersion: diagnostic?.version ?? 'V1',
    evaluationRequiresBoundRoute: Boolean(supplied?.privateContext.length) && disclosure === 'USE_EXISTING_BOUND_ROUTE',
    prepare(input: Readonly<{ requestId: string; sources: CognitiveNativeSources; protocolMessages: readonly RawTextMessage[];
      conditionalHearing?: Readonly<{preview:string;expected:string}>;
      currentInput: CycleContextInput['currentInput']; think: CycleContextInput['think']; body: CycleContextInput['body'];
      thinkUse?: CycleContextThinkUse; thinkSource?: CognitiveSelfThink;
      readMail: boolean; callsRemaining: number | null; callQuota?: 'UNLIMITED'; currentCallAvailable?: boolean;
      situatedAuthority?: Readonly<{ allowInput: boolean; allowOutput: boolean; hasPreviousNote: boolean }>;
      perception?: NativePerceptualSnapshot }>): CognitivePreparedCycle {
      if (!usable || (perception !== null) !== (input.perception !== undefined)) fail();
      let acousticSample: ReturnType<AcousticChoicePort['read']> = null;
      try { acousticSample = acousticChoice?.read() ?? null; } catch { /* Optional acoustic input is unavailable. */ }
      // A completed candidate belongs to one explicit cycle; later cycles retain their original path.
      const reconstructionContext = reconstruction === null || reconstruction.forCycleId !== input.requestId ? null
        : prepareCognitiveReconstructionContext(reconstruction, input.requestId, input.sources);
      const self = selfSnapshot(), selfDigest = digest(self);
      const read = record(readPolicy(), ['modulation', 'initiative'], ['opportunityUtilities', 'source']);
      let affectSource: AffectFeatureCurrent | null = null;
      if (Object.hasOwn(read, 'source')) {
        const source = record(read.source, ['host', 'modelDigest', 'stateGeneration', 'asOfMonotonicMs']);
        affectSource = captureAffectFeatureShadowCurrent(source.host, { modelDigest: source.modelDigest as string,
          stateGeneration: source.stateGeneration as number, asOfMonotonicMs: source.asOfMonotonicMs as number });
        if (affectSource === null) fail();
      }
      const readGoal = () => {
        const value = actionValue !== null ? actionValue.goal() : actionValueV2?.goal() ?? null;
        return value === null ? null : captureActionValueGoal(value);
      };
      const goal = readGoal();
      const goalDigest = goal === null ? null : digest(goal);
      // A task-enabled native owner and the value head must mean the same captured task.
      // No late callback may pair a new goal with the old neural event cut.
      if ((goal !== null || actionValueV2 !== null) && perception !== null && input.perception !== undefined) {
        const capturedGoal = readNativePerceptualTaskGoal(perception, input.perception);
        const ended = actionValueV2 !== null && goal === null && canEndNativePerceptualTaskValue(perception, input.perception);
        if (capturedGoal !== undefined && (capturedGoal === null ? null : digest(capturedGoal)) !== goalDigest && !ended) fail();
      }
      const goalCurrent = () => {
        try { const current = readGoal(); return (current === null ? null : digest(current)) === goalDigest; }
        catch { return false; }
      };
      const state = copy({ modulation: network === null || !usePredictedModulation ? read.modulation : LIVE_AFFECT_NEUTRAL_MODULATION, initiative: read.initiative,
        ...(Object.hasOwn(read, 'opportunityUtilities') ? { opportunityUtilities: read.opportunityUtilities } : {}) }) as CognitivePolicyState;
      const query = episodeQuery(input.perception?.text ?? input.currentInput?.text ?? self.factCard);
      const projected = episodes.project({ text: query, maxItems: 32, maxBytes: 16384 });
      if (projected.kind !== 'EPISODE_CONTEXT' || !within(projected.dependencyRefs, input.sources.dependencyRefs)
        || !within(self.sourceRefs, input.sources.dependencyRefs)) fail();
      const projectionDigest = digest(projected);
      const inputSources = Object.freeze(input.perception === undefined ? [...nativeInputSources] : []);
      if (!inputSources.every(source => source.current() && source.timeCurrent())) fail();
      const pending = commitments ? copy((commitments.read as () => readonly CognitivePendingItem[])()) : [];
      const sleep = commitments?.physiology === undefined ? null
        : captureSleepPhysiologyView(copy((commitments.physiology as () => SleepPhysiologyView)()));
      if (!Array.isArray(pending) || pending.length > 8 || pending.some(item => !within(item.refs, input.sources.dependencyRefs))) fail();
      const ids = new Set<string>();
      for (const item of pending) {
        record(item, ['id', 'text', 'refs']);
        if (typeof item.id !== 'string' || item.id.trim() === '' || Buffer.byteLength(item.id) > 128 || ids.has(item.id)
          || typeof item.text !== 'string' || item.text.trim() === '' || Buffer.byteLength(item.text) > 4096) fail();
        ids.add(item.id);
      }
      const pendingKinds = new Map<string, 'ENTER_SLEEP' | 'RETAIN_OTHER'>();
      if (actionValueV2 !== null) for (const item of pending) {
        const kind = commitments?.kind === undefined ? 'RETAIN_OTHER'
          : (commitments.kind as NonNullable<NonNullable<CognitiveCycleConfig['commitments']>['kind']>)(item);
        if (kind !== 'ENTER_SLEEP' && kind !== 'RETAIN_OTHER') fail();
        pendingKinds.set(item.id, kind);
      }
      const recalledUse = recalled?.status === 'completed' && recalled.sources.current() && recalled.sources.timeCurrent()
        && within(recalled.sources.refs, input.sources.refs) ? recalled : null;
      if (feeling !== null) {
        // A fresh snapshot cannot revive the old completed lookup's failed lifetime.
        // The original source fence still refuses the whole call; false is not proof of revocation.
        if (recalled?.status === 'completed' && recalledUse === null) fail();
        if (input.currentInput !== null) currentQuery = Object.freeze({
          queryId: nativeInputQueryId(input.currentInput.id, input.currentInput.text), scope: 'current_input' });
        else if (currentQuery === null || currentQuery.scope === 'current_cycle') currentQuery = Object.freeze({
          queryId: 'cycle-' + digest(input.requestId), scope: 'current_cycle' });
      }
      const queryId = currentQuery?.queryId;
      // A previous query's relevance must not be carried into a new input's effort estimate.
      const querySignals = feeling === null || recalledUse?.queryId === queryId ? recalledUse?.signals : undefined;
      const signals: MemoryConfidenceObservation = querySignals ?? { scope: 'native-4', supportScore: null,
        margin: null, disagreement: null, coverage: null, sourceFreshness: null, hasEligibleHit: false };
      const effort = meta?.model.version === 'cognitive-effort-paired-v1' ? chooseCognitiveEffort(meta.model, signals, { callsRemaining: input.callsRemaining,
        ...(input.callQuota === undefined ? {} : { callQuota: input.callQuota }), perCallTokenCap: meta.perCallTokenCap, outputTokenQuota: { status: 'not-tracked' } }, meta.costWeights) : null;
      const currentRawEffort = meta?.model.version === 'cognitive-current-raw-paired-v1'
        ? chooseCurrentRawEffort(meta.model, signals, { currentCallAvailable: input.currentCallAvailable ?? null,
          perCallTokenCap: meta.perCallTokenCap }, meta.costWeights) : null;
      if (meta !== null && effort === null && currentRawEffort === null) fail();
      const confidence = effort?.baseline ?? (meta?.model.version === 'cognitive-current-raw-paired-v1'
        ? assessMemoryConfidence(meta.model.confidence, signals, meta.model.loss) : null);
      const suggested = effort?.action === 'reason' || effort?.action === 'recheck' ? 'THINK'
        : effort?.action === 'recall' ? 'RECALL' : effort?.action === 'answer' ? 'SPEAK' : effort?.action === 'unknown' ? 'ASK' : null;
      let memoryFeeling: CognitiveMemoryFeelingContext | null = null;
      if (feeling !== null) {
        const native = input.sources.memoryFeeling;
        if (!native || !currentQuery || !queryId || !input.sources.current() || !input.sources.timeCurrent()) fail();
        const availableRecords = Object.freeze(native.selected.map(item => Object.freeze({
          ref: Object.freeze({ id: item.memory.id, revision: item.memory.revision }), contextId: citation(item.memory),
          sourceRefs: item.memory.sourceRefs, rootEventRefs: item.rootEventRefs })));
        // Only the already selected paired RECALL arm supplies a consultation value. There is no
        // second action search, and the current RawText recipe predicts a different intervention.
        const selectedRecall = effort?.action === 'recall' && meta?.model.version === 'cognitive-effort-paired-v1'
          && meta.model.arms.some(row => row.arm.id === effort.selectedArmId && row.arm.action === 'recall')
          ? effort.alternatives.find(row => row.armId === effort.selectedArmId) : undefined;
        const consult: MemoryFeelingInput['consult'] = selectedRecall?.status === 'ELIGIBLE'
          && selectedRecall.netValue !== null && Object.values(selectedRecall.estimatedIncremental).every(value => value !== null)
          && meta?.model.version === 'cognitive-effort-paired-v1'
          ? { queryId, status: selectedRecall.status, netValue: selectedRecall.netValue, lossScale: meta.model.loss.unsupported,
            estimatedIncremental: selectedRecall.estimatedIncremental } : null;
        const lookup: CognitiveMemoryFeelingContext['lookup'] = recalled === null ? null
          : recalled.status === 'unknown' ? Object.freeze({ ...recalled, query: null, reason: null, matchedRefs: Object.freeze([]) })
            : Object.freeze({ requestId: recalled.requestId, queryId: recalled.queryId, status: recalled.status,
              query: recalled.query, reason: recalled.reason, matchedRefs: recalled.matchedRefs });
        const assessment = assessMemoryFeeling({ queryId, mode: feeling.mode, demand: feeling.demand, impression: 'unknown',
          lookup: lookup === null ? { queryId, status: recall === null ? 'unavailable' : 'not-attempted', reason: null, matchedRefs: [] }
            : { queryId: lookup.queryId, status: lookup.status, reason: lookup.reason, matchedRefs: lookup.matchedRefs },
          notes: availableRecords.map(item => ({ ref: item.ref, access: 'readable', reason: 'current' })),
          conflict: null, relevance: confidence === null ? null : { queryId, assessment: confidence }, consult });
        memoryFeeling = Object.freeze({ semantics: 'QUERY_AVAILABILITY_NOT_READ_NOT_TRUTH_NOT_PERMISSION',
          scope: currentQuery.scope, assessment, availableRecords, lookup, sourceWindow: native.window });
      }
      const suggestedValue = suggested === 'RECALL' && memoryFeeling !== null ? memoryFeeling.assessment.consultValue ?? 0 : 1;
      const policyState: CognitivePolicyState = suggested === null ? state : Object.freeze({ ...state,
        opportunityUtilities: Object.freeze(Object.fromEntries(DECISION_OPTIONS.map(option => [option,
          Math.max(-1, Math.min(1, (state.opportunityUtilities?.[option] ?? 0) + (option === suggested ? suggestedValue : 0)))]))) as NonNullable<CognitivePolicyState['opportunityUtilities']> });
      const nativeSelf = !selfContext || input.perception === undefined || perception === null ? null
        : readNativePerceptualSelf(perception, input.perception);
      if (selfContext && (nativeSelf === null || (input.think !== null && input.thinkSource === undefined))) fail();
      const selfProjection = nativeSelf === null ? null : projectCognitiveSelf(nativeSelf, input.sources.working ?? null,
        input.think === null ? null : input.thinkSource!);
      const taskContext = input.perception === undefined ? null : buildCognitiveTaskContext({ self, feeling: memoryFeeling,
        confidence, effort, currentRawEffort, citation, ...(selfProjection === null ? {} : { selfContext: selfProjection }) });
      const visual = visualGlance ? readNativeVisualSituation(perception!, input.perception!) : null;
      if (visualGlance && visual === null) fail();
      // Take only from this admitted native snapshot, once. Failure never retries/refills the frame.
      // Read the versioned cue from this exact live capture while its RAM frame is still current.
      const buffer = readIntraday();
      const passive = recalled === null && !input.conditionalHearing && input.perception
        ? buffer?.passive(input.perception, input.sources.refs, input.sources.asOf) : null;
      const incidental = recalled === null && !passive && !input.conditionalHearing && input.perception
        ? buffer?.ambient(input.perception,input.sources.asOf) : null;
      const entry = recalledUse?.percept ?? (incidental ? {event:incidental,text:incidental.gist,original:false} : null);
      const dayPercept = entry && buffer?.visible(entry.event, entry.original) ? entry : null;
      const images = visual === null ? null : takeNativeVisualInput(perception!, input.perception!);
      // A snapshot that promised a pair cannot silently become a picture-free request.
      if (visual?.frameAvailable === true && images === null) fail();
      const imageBudget = images === null ? null : imageBudgets(context.countMessages, currentRawEffort?.request ?? undefined, compactDecisionWire, firstClauseWire, functionalFloor);
      const prefix = firstClauseWire ? Object.freeze([Object.freeze({ role: 'system' as const,
        content: latentSpeech ? SPOKEN_INSTRUCTION : firstClauseProtocol(visual !== null, functionalFloor) })]) : compactDecisionWire ? Object.freeze([Object.freeze({ role: 'system' as const,
        content: visual === null ? COGNITIVE_DECISION_V6 : COGNITIVE_DECISION_V6_VISUAL })]) : visual === null ? input.protocolMessages
        : Object.freeze([Object.freeze({ role: 'system' as const, content: COGNITIVE_DECISION_V5_VISUAL })]);
      const wakingState = (responsePreparation?.statePrefix || functionalFloor) && sleep !== null ? splitWakingSleepState(sleep, processClock()) : null;
      const earlySleep = responsePreparation?.statePrefix ? wakingState : null;
      const stance = input.perception && input.think === null
        ? responsePreparation?.readListeningStance?.(input.requestId, input.perception, wakingState && sleep ? sleep.recommendation : null) : null;
      const protocolMessages = input.perception !== undefined
        ? Object.freeze([...prefix, ...(earlySleep ? [earlySleep.message] : []), Object.freeze({ role: 'user' as const, content: input.perception.text }),
          Object.freeze({ role: 'user' as const, content: JSON.stringify({ purpose: 'available-internal-actions', pending,
            ...(input.conditionalHearing && {conditional_hearing:{
              heard_so_far:input.conditionalHearing.preview, possible_final:input.conditionalHearing.expected,
              instruction:'Choose now what you would do if and only if these exact final words are confirmed as directed to you. They are not yet final or permission to speak.'}}),
            ...(stance && { listening_stance: stance }), ...(sleep === null ? {} : { sleep: earlySleep?.detail ?? sleep }) }) }),
          ...(taskContext === null ? [] : [taskContext]),
          ...(nativeDayClaimReader(perception) === null ? [] : [dayClaimGuide(input.sources.asOf)]),
          ...(recalledUse?.dayClaim === undefined ? [] : [dayClaimContext(recalledUse.dayClaim, citation)]),
          ...(images === null ? [] : [Object.freeze({ role: 'user' as const, content: images })])])
        : Object.freeze([...input.protocolMessages, Object.freeze({ role: 'user' as const,
        content: JSON.stringify({ purpose: 'native-cognitive-action-context', readMailId: input.readMail ? 'current-inbox' : null,
          pending, ...(sleep === null ? {} : { sleep }), memoryConfidence: effort?.baseline ?? null, effort,
          ...(reconstructionContext === null ? {} : { reconstruction: reconstructionContext }),
          ...(memoryFeeling === null ? {} : { memoryFeeling }) }) }),
        ...(supplied === null ? [] : [buildSuppliedEvaluationContextMessage(supplied)])]);
      const forcedPrivate = reconstructionContext !== null || Boolean(supplied?.privateContext.length && disclosure === 'SUPPRESS_PUBLIC');
      const privateUse = forcedPrivate || (input.think !== null && (input.perception === undefined || input.thinkUse !== 'BOUND_ROUTE_EXPRESSION'));
      const selfOmissions: CycleContextOmission[] = [];
      let situatedInput: SituatedInput | undefined;
      if (situated !== null) {
        if (!input.perception || !input.situatedAuthority) fail();
        const authority = record(input.situatedAuthority, ['allowInput', 'allowOutput', 'hasPreviousNote']);
        if (Object.values(authority).some(value => typeof value !== 'boolean')) fail();
        const facts = readNativePerceptualSituation(perception!, input.perception);
        if (facts === null) fail();
        const speakAllowed = authority.allowOutput && !privateUse && input.perception.outputAvailable;
        const availability = Object.freeze({ say: Boolean(speakAllowed && situated.channels.voice),
          write: Boolean(speakAllowed && situated.channels.text),
          recall: recall !== null && !privateUse && !authority.hasPreviousNote,
          readableItems: !privateUse && !authority.hasPreviousNote && authority.allowInput && situated.channels.text && facts.sessionAvailable
            ? input.perception.readableItems.length : 0 });
        const note: SituatedNote = input.think === null ? 'none' : privateUse ? 'private' : 'usable';
        const memory: SituatedMemory = recall === null ? 'not_connected' : recalled === null ? 'not_queried'
          : recalled.status === 'unknown' || recalledUse === null ? 'unavailable'
            : recalledUse.memory.length > 0 ? 'provided' : 'none_found';
        const selectedSelf: SituatedInput['self'][number][] = [];
        for (const fact of self.selectedFacts) {
          if (fact.target === 'core-id' || (fact.status !== 'present' && fact.status !== 'chosen')) continue;
          let reason: CycleContextOmission['reason'] | null = null;
          if (fact.sourceRefs.length === 0 || !within(fact.sourceRefs, self.sourceRefs)) reason = 'UNSUPPORTED';
          else if (selectedSelf.length >= SITUATED_CONTEXT_LIMITS.selfFacts) reason = 'RESULT_LIMIT';
          else try {
            selectedSelf.push(Object.freeze({ label: sensoryLabel(fact.target, SITUATED_CONTEXT_LIMITS.labelBytes, 'SITUATED_CONTEXT'),
              value: sensoryLabel(fact.statementEn, SITUATED_CONTEXT_LIMITS.selfValueBytes, 'SITUATED_CONTEXT') }));
          } catch { reason = 'INVALID_TEXT'; }
          if (reason !== null) selfOmissions.push(Object.freeze({ section: 'self', id: fact.id, reason }));
        }
        const enabled = facts.sessionAvailable ? 'unknown' as const : 'not_connected' as const;
        situatedInput = Object.freeze({ availability, note, memory, declared: situated.declared, self: Object.freeze(selectedSelf),
          body: Object.freeze({ label: facts.bodyLabel, hearing: enabled,
            voice: situated.channels.voice ? enabled : 'off', textIn: situated.channels.text ? enabled : 'off',
            textOut: situated.channels.text ? enabled : 'off', sight: facts.eyes === null ? 'not_connected'
              : images !== null ? 'view_attached' : facts.semanticPresent === true ? 'semantic_present' : facts.eyes.state === 'closed' ? 'closed'
                : facts.eyes.state === 'open' && facts.eyes.frameReady ? visual === null ? 'open' : 'glance_ready' : 'unknown' }) });
      }
      const passiveRecord = passive && input.sources.memories.find(m => refKey(m) === refKey(passive.ref));
      const passiveMemory = passive && passiveRecord ? [{ id: citation(passive.ref), text: renderIntradayEvent(passive),
        citations: [citation(passive.ref)], evidence: describeRecallEvidence(passiveRecord),
        rank: {available: true as const, score: 1} }] : [];
      const perceptMemory = dayPercept ? [{id:dayPercept.event.id, citations:[dayPercept.event.id],
        text:JSON.stringify({basis:dayPercept.original ? 'authorized original words' : 'coarse percept',
          channel:dayPercept.event.origin.kind === 'visual_result' ? 'seen' : dayPercept.event.origin.percept,
          receivedAtMs:dayPercept.event.receivedAtMs, worldTruth:'unverified', content:dayPercept.text}),
        rank:{available:true as const,score:1}}] : [];
      // New competing events can arrive between lookup and dispatch. Rebuild the delivered view before budgeting.
      const shown = recalledUse?.intraday === undefined ? [] : buffer?.view(recalledUse.intraday.map(e => e.ref), input.sources.asOf) ?? [];
      const recalledMemory = recalledUse?.memory.flatMap(m => {
        if (!recalledUse.intraday?.some(e => citation(e.ref) === m.id)) return [m];
        const now = shown.find(e => citation(e.ref) === m.id);
        return now ? [{...m, text: renderIntradayEvent(now)}] : [];
      });
      const compiled = composeCycleContext({ identity: { english: situatedInput === undefined ? self.factCard + '\nUnknowns: ' + JSON.stringify(self.unknowns)
        + '\nContinuity: ' + JSON.stringify(self.continuity) : self.factCard, citations: self.sourceRefs.map(citation) },
        currentInput: input.currentInput, history: input.perception === undefined ? history(projected) : [], think: input.think, memory: [...(recalledMemory ?? passiveMemory), ...perceptMemory],
        ...(situatedInput === undefined ? {} : { situated: situatedInput }),
        openItems: projected.obligations.map(item => ({ id: item.key, text: item.text, citations: item.refs.map(citation),
          kind: item.kind === 'commitment' ? 'promise' : 'question', demand: 'preferred' })), body: input.body },
      { ...context, ...(imageBudget === null ? {} : { imageInputProfile: RAW_IMAGE_INPUT_PROFILE,
          maxInputTokens: Math.min(context.maxInputTokens, imageBudget.maxInputTokens), maxMessageBytes: imageBudget.maxMessageBytes }),
        protocolMessages, ...(context.promptLayout === undefined ? {} : { protocolPrefixLength: prefix.length }),
        ...(earlySleep ? { protocolStatePrefix: true as const } : {}),
        thinkUse: input.perception === undefined ? 'PRIVATE' : input.thinkUse ?? 'PRIVATE',
        ...(diagnostic?.version === 'V2' ? { observationVersion: 'V2' as const } : {}) });
      if (compiled.status !== 'available') fail();
      const composed = forcedPrivate || selfOmissions.length > 0
        ? Object.freeze({ ...compiled, requiresPrivateOutput: forcedPrivate || compiled.requiresPrivateOutput,
          ...(selfOmissions.length === 0 ? {} : { omissions: Object.freeze([...compiled.omissions, ...selfOmissions]) }) }) : compiled;
      const seed = createHash('sha256').update(JSON.stringify([d.seed, input.sources.run, input.requestId])).digest().readUInt32BE(0);
      const source: CognitiveSourceLifetime = Object.freeze({
        current: () => (input.perception === undefined || input.perception.current())
          && (affectSource === null || affectSource.current()) && inputSources.every(item => item.current())
          && (!dayPercept || !composed.selectedIds.memory.includes(dayPercept.event.id) || buffer!.visible(dayPercept.event, dayPercept.original))
          && (!recalledUse || recalledUse.sources.current()) && input.sources.current(),
        timeCurrent: () => (input.perception === undefined || input.perception.timeCurrent())
          && (affectSource === null || affectSource.timeCurrent()) && inputSources.every(item => item.timeCurrent())
          && (!recalledUse || recalledUse.sources.timeCurrent()) && input.sources.timeCurrent(),
      });
      const feelingRecords = memoryFeeling?.availableRecords;
      const presentedRefs = feelingRecords === undefined ? null : Object.freeze(composed.selectedIds.memory.filter(id => id !== dayPercept?.event.id).map(id => {
        const item = feelingRecords.find(record => record.contextId === id);
        if (!item) fail();
        return item.ref;
      }));
      // Only a usable, fully compiled context consumes this snapshot's event cut. Later failure does not refund it.
      const affectRead = network === null ? null : readNetwork(input.perception);
      let valueTrace: CognitiveActionValueTrace | null = null;
      let selectedPolicy = network === null || !usePredictedModulation ? policyState
        : Object.freeze({ ...policyState, modulation: (continuous === null ? networkChoice() : chooseLiveAffectN2(capturedN2)).modulation });
      if (actionValue !== null && goal !== null) {
        let values: DecisionVector | null = null, atMs: number | null = null, sha: string | null = null;
        try {
          if (network?.n2 && !network.failed && network.weights !== null && network.n2Session !== null) {
            const weights = network.weights as LiveNetworkN2Weights;
            const hidden = readLiveNetworkN2Hidden(weights, capturedN2 ?? network.n2Session);
            if (hidden !== null) {
              // readActionValues authenticates its loader handle before exposing the immutable manifest.
              const read = readActionValues(actionValue.weights, hidden, goal);
              if (actionValue.weights.manifest.backbone.format !== weights.format
                || actionValue.weights.manifest.hidden !== weights.hidden) fail();
              values = read; atMs = hidden.atMs; sha = actionValue.weights.sha256;
            }
          }
        } catch { /* No value contribution when this native representation or pair is unavailable. */ }
        valueTrace = Object.freeze({ source: values === null ? 'unavailable' : 'learned-option-value',
          weightsSha256: sha, goal, asOfMs: atMs, values });
        if (values !== null) selectedPolicy = Object.freeze({ ...selectedPolicy, opportunityUtilities: Object.freeze(
          Object.fromEntries(DECISION_OPTIONS.map(option => [option, Math.max(-1, Math.min(1,
            (selectedPolicy.opportunityUtilities?.[option] ?? 0) + values[option]))])) as DecisionVector) });
      }
      // A dated declaration belongs to the question that requested the lookup. Use it at the
      // next prepared opportunity once; its original source still fences the entire resulting call.
      if (recalledUse?.dayClaim !== undefined || recalledUse?.intraday !== undefined || recalledUse?.percept !== undefined) { recalled = null; currentQuery = null; }
      const preparedFields = { messages: composed.messages, context: composed, seed,
        ...(selfProjection === null ? {} : { selfContext: selfProjection }),
        policy: selectedPolicy, ...(visual === null ? {} : { visual }),
        ...(valueTrace === null ? {} : { actionValue: valueTrace }),
        pending, effort, currentRawEffort, source, affectSource,
        ...(diagnostic === null ? {} : { memoryConfidenceInput: Object.freeze({
          semantics: 'NATIVE_RECALL_SIGNALS_NOT_LABELS' as const, observation: Object.freeze(copy(signals)),
          sourceRecall: querySignals === undefined || recalledUse === null ? null : Object.freeze({
            scope: 'last_completed_lookup' as const, requestId: recalledUse.requestId, queryId: recalledUse.queryId,
            asOfMs: recalledUse.sources.asOf,
            candidateRefs: recalledUse.candidateRefs,
            matchedRefs: Object.freeze(recalledUse.matchedRefs.map(ref => Object.freeze({ ...ref }))),
          }),
        }) }),
        ...(situatedInput === undefined ? {} : { situated: Object.freeze({ availability: situatedInput.availability, note: situatedInput.note }) }),
        evaluationContextSha256: suppliedHash,
        ...(memoryFeeling === null ? {} : { memoryFeeling: Object.freeze({ ...memoryFeeling,
          presentedRefs: presentedRefs! }) }),
        current: () => goalCurrent() && digest(selfSnapshot()) === selfDigest
          && digest(episodes.project({ text: query, maxItems: 32, maxBytes: 16384 })) === projectionDigest
          && source.current() && source.timeCurrent() };
      // Only image calls use a releasable RAM slot. Ordinary prepared objects remain unchanged.
      const imageSlot = images === null ? null : transientVisualContext(composed);
      if (imageSlot !== null) Object.defineProperties(preparedFields, {
        messages: { enumerable: true, get: () => imageSlot.read().messages },
        context: { enumerable: true, get: () => imageSlot.read() },
      });
      const prepared: CognitivePreparedCycle = Object.freeze(preparedFields);
      if (recalledUse?.intraday?.length && shown.length) {
        const selected = shown.filter(e => composed.selectedIds.memory.includes(citation(e.ref)));
        const query = recalledUse.query.normalize('NFKC').toLowerCase();
        const supported = shown.filter(e => e.details.subject && e.details.subject.kind !== 'pronoun' && e.details.relation
          && [e.details.subject.text,e.details.relation].every(part => query.includes(part.normalize('NFKC').toLowerCase())));
        // A structured value can be absent from an approved sentence. Only protect the detail
        // at this precision when its value and unit were actually visible in the selected text.
        const used = supported.length === 1 ? selected.filter(event => event === supported[0] && deliveredIntradayDetail(event)) : [];
        if (used.length) intradayUses.set(prepared, { lookup: recalledUse.requestId, events: used,
          current: () => input.sources.current() && input.sources.timeCurrent() && recalledUse.sources.current() && recalledUse.sources.timeCurrent() });
      }
      if (imageSlot !== null) visualRelease.set(prepared, imageSlot.release);
      if (capturedForecast !== null) cutsByRequest.set(prepared, capturedForecast);
      if (acousticSample !== null) preparedAcoustic.set(prepared, acousticSample);
      if (network !== null && affectRead !== null) network.prepared.set(prepared, { trace: affectRead, settled: false });
      if (actionValueV2 !== null) {
        let hidden: LiveNetworkN2HiddenRead | null = null;
        try { if (network?.n2 && network.weights !== null && capturedN2 !== null)
          hidden = readLiveNetworkN2Hidden(network.weights as LiveNetworkN2Weights, capturedN2); } catch { /* unavailable */ }
        preparedValues.set(prepared, Object.freeze({ hidden, goal, kinds: pendingKinds }));
      }
      return prepared;
    },
    finishIntraday(prepared: CognitivePreparedCycle, requestId: string, selected: boolean): void {
      if (!selected && recalled?.status === 'completed' && (recalled.intraday || recalled.percept) && recalled.requestId === requestId) {
        recalled = null; currentQuery = null;
      }
      const used = intradayUses.get(prepared);
      intradayUses.delete(prepared);
      if (selected && used?.current()) readIntraday()?.used(used.lookup, requestId, used.events);
    },
    /** Original call's irreversible terminal only; preserves numerical/context metadata, drops pixels. */
    releaseVisualInput(prepared: CognitivePreparedCycle): void {
      visualRelease.get(prepared)?.(); visualRelease.delete(prepared);
    },
    choose(final: string | DecisionV5, prepared: CognitivePreparedCycle, mask: DecisionMask, readMail: boolean,
      observed?: { decision: CognitiveDecisionTrace | null; decisionDecode?: DecisionV5Diagnostic },
      perceptual?: NativePerceptualSnapshot): DecisionSelection | null {
      const typed = typeof final === 'string' ? null : final;
      if (typed !== null && (!latentSpeech || perceptual === undefined)) return null;
      const visualDecoded = typeof final !== 'string' ? null : compactDecisionWire && perceptual !== undefined ? decodeCompactDecisionV6(final, visualGlance)
        : visualGlance && perceptual !== undefined ? decodeVisualDecisionV5(final) : null;
      const visualAction = visualDecoded?.visualAction ?? null;
      const decoded = perceptual === undefined || typed !== null ? null : visualDecoded ?? decodeDecisionV5WithDiagnostic(final);
      if (observed && diagnostic !== null && decoded !== null) observed.decisionDecode = decoded.diagnostic;
      const v5 = typed ?? decoded?.decision ?? null;
      const decision = perceptual === undefined ? decodeDecisionV4(final) : v5 === null ? null : projectDecisionV5(v5);
      if (decision === null) return null;
      const act = decision.payloads.ACT;
      const actAllowed = visualAction !== null ? readMail && prepared.visual?.availableActions.includes(visualAction.action) === true
        : act?.action === 'READ_MAIL' ? readMail && (perceptual === undefined
        ? act.selectedId === 'current-inbox' : perceptual.readableItems.includes(act.selectedId))
        : act?.action === 'RETAIN_COMMITMENT' && prepared.pending.some(item => item.id === act.selectedId);
      const availability = prepared.situated?.availability;
      const accepts = (option: 'SPEAK' | 'ASK'): boolean => {
        if (availability === undefined) return mask[option];
        const utterance = v5?.payloads[option];
        return Boolean(mask[option] && utterance && (utterance.mode === 'SAY' ? availability.say
          : utterance.mode === 'WRITE' ? availability.write : availability.say && availability.write));
      };
      // The latent readout can yield the conversation floor. It has no sleep action.
      const actualMask = Object.freeze({ ...mask, REST: typed === null && mask.REST, ACT: mask.ACT && Boolean(actAllowed)
        && (visualAction !== null || act?.action !== 'READ_MAIL' || availability === undefined || availability.readableItems > 0),
        ...(availability === undefined ? {} : { SPEAK: accepts('SPEAK'), ASK: accepts('ASK'), RECALL: mask.RECALL && availability.recall }) });
      let finalPolicy = prepared.policy;
      const nativeForecast = forecast?.resolve(cutsByRequest.get(prepared));
      if (nativeForecast !== undefined) finalPolicy = Object.freeze({ ...finalPolicy, modulation: nativeForecast.modulation });
      let valueV2Trace: CognitiveDecisionTrace['actionValueV2'];
      if (actionValueV2 !== null) {
        const saved = preparedValues.get(prepared), candidates: ActionValueV2Candidate[] = [];
        // This trained value format has no visual ACT subtype. Do not substitute RETAIN_OTHER.
        for (const option of visualAction === null ? DECISION_OPTIONS : []) {
          if (!actualMask[option] || (option !== 'REST' && option !== 'SILENT' && !Object.hasOwn(decision.payloads, option))) continue;
          const kind = option !== 'ACT' ? null : act?.action === 'READ_MAIL' ? 'READ_MAIL'
            : saved?.kinds.get(act!.selectedId) ?? 'RETAIN_OTHER';
          candidates.push(Object.freeze({ option, act: kind }));
        }
        let values: ActionValueV2Read | null = null;
        try { if (visualAction === null && saved?.hidden !== null && saved?.hidden !== undefined) {
          const read = readActionValuesV2(actionValueV2.weights, saved.hidden, { goal: saved.goal, candidates });
          const weights = network?.weights as LiveNetworkN2Weights | null;
          if (weights !== null && weights !== undefined && weights.format === actionValueV2.weights.manifest.backbone.format
            && weights.physiologyProfile === actionValueV2.weights.manifest.backbone.physiologyProfile) values = read;
        } } catch { /* unavailable */ }
        if (values !== null) finalPolicy = Object.freeze({ ...finalPolicy, opportunityUtilities: Object.freeze(
          Object.fromEntries(DECISION_OPTIONS.map(option => [option, Math.max(-1, Math.min(1,
            (finalPolicy.opportunityUtilities?.[option] ?? 0) + values!.combined[option]))])) as DecisionVector) });
        valueV2Trace = Object.freeze({ source: values === null ? 'unavailable' : 'learned-candidate-value',
          weightsSha256: actionValueV2.weights.sha256, goal: saved?.goal ?? null, asOfMs: saved?.hidden?.atMs ?? null,
          values, candidates: Object.freeze(candidates) });
      }
      let acousticTrace: CognitiveDecisionTrace['acousticChoice'];
      if (acousticChoice !== null) {
        const evidence = currentAcousticChoice(preparedAcoustic.get(prepared) ?? null);
        const eligible = actualMask.ASK && Object.hasOwn(decision.payloads, 'ASK');
        let appliedUtility = 0;
        if (evidence && eligible) {
          const previous = finalPolicy.opportunityUtilities?.ASK ?? 0;
          const next = Math.max(-1, Math.min(1, previous + evidence.utility));
          appliedUtility = next - previous;
          if (appliedUtility !== 0) finalPolicy = Object.freeze({ ...finalPolicy, opportunityUtilities: Object.freeze(
            Object.fromEntries(DECISION_OPTIONS.map(option => [option, option === 'ASK' ? next
              : (finalPolicy.opportunityUtilities?.[option] ?? 0)])) as DecisionVector) });
        }
        acousticTrace = Object.freeze({ status: evidence === null ? 'unavailable' : eligible ? 'applied' : 'ineligible',
          evidence, appliedUtility });
      }
      const selected = selectDecision({ decision, mask: actualMask, ...finalPolicy, seed: prepared.seed, parameters });
      const affectRead = network?.prepared.get(prepared);
      let forecastNeutral: DecisionOption | null = null;
      if (network !== null && affectRead !== undefined && !affectRead.settled && selected.status === 'SELECTED') {
        // Pure paired choice, not another Raw call, seed draw state, mask or permission search.
        const neutral = selectDecision({ decision, mask: actualMask, ...finalPolicy,
          modulation: usePredictedModulation || nativeForecast !== undefined ? LIVE_AFFECT_NEUTRAL_MODULATION : prepared.policy.modulation,
          seed: prepared.seed, parameters });
        const pairedChoice = neutral.selected?.option ?? null;
        if (nativeForecast !== undefined) forecastNeutral = pairedChoice;
        // The physiology backbone's own forecast is disabled in this assembly.
        // Credit a changed selection only to the independently supervised forecast.
        const neutralChoice = nativeForecast === undefined ? pairedChoice : selected.selected.option;
        affectRead.settled = true; // A selected decision counts even if its later physical dispatch is UNKNOWN.
        if (network.session !== null) network.session = settleLiveNetwork(network.session, {
          neutralChoice, choice: selected.selected.option });
        if (network.n2Session !== null) network.n2Session = settleLiveNetworkN2(network.n2Session, { neutralChoice, choice: selected.selected.option });
        affectRead.trace = Object.freeze({ ...affectRead.trace, neutralChoice,
          quietStreakAfter: currentNetworkSession()?.quietStreak ?? 0,
          activeStreakAfter: currentNetworkSession()?.activeStreak ?? 0,
          fallback: currentNetworkSession()?.fallback ?? null });
      }
      if (observed && diagnostic !== null && decoded !== null && selected.status === 'NO_SELECTION')
        observed.decisionDecode = Object.freeze({ stage: 'POLICY', reason: 'NO_ELIGIBLE_OPTION', field: 'options' });
      if (observed && diagnostic !== null) observed.decision = Object.freeze({ mask: actualMask,
        modulation: finalPolicy.modulation, initiative: finalPolicy.initiative,
        opportunityUtilities: finalPolicy.opportunityUtilities ?? null, seed: prepared.seed, selection: selected,
        ...(valueV2Trace === undefined ? {} : { actionValueV2: valueV2Trace }),
        ...(nativeForecast === undefined ? {} : { nativeForecast: Object.freeze({ ...nativeForecast, neutralChoice: forecastNeutral }) }),
        ...(acousticTrace === undefined ? {} : { acousticChoice: acousticTrace }),
        ...(affectRead === undefined ? {} : { affect: affectRead.trace }),
        ...(prepared.actionValue === undefined ? {} : { actionValue: prepared.actionValue }) });
      return selected;
    },
    /** Called under the original neural permit. The caller keeps its original deadline and validates the full grant. */
    retrieve(requestId: string, query: string, sources: CognitiveNativeSources, signal: AbortSignal,
      validateBeforeSend: () => boolean): Promise<NativeRecallRanking> {
      if (!recall || !policy || sources.memories.length > 4 || signal.aborted) fail();
      const question = nativeDayClaimReader(perception) === null ? null : parseDayClaimQuery(query);
      const episode = question && question !== 'INVALID' && question.dayClaim === 2 ? question : null;
      if (question && question !== 'INVALID') query = question.dayClaim === 2 ? (episodeCue(question).reference || question.cue) : question.subject + ' ' + question.relation;
      const pool = episode ? sources.memories.filter(memory => episodeEligible(memory, sources.asOf, episode)) : sources.memories;
      const rankAt = episode?.knownByMs === undefined ? sources.asOf : Math.min(episode.knownByMs, sources.asOf);
      const limit = Number(recall.limit);
      const rankLimit = episode ? Math.max(1, pool.length) : limit;
      const finish = (result: MemoryHybridResult) => episode ? navigateEpisode(episode, sources.asOf, pool, result, limit) : result;
      const candidates = Object.freeze(pool.map(memory => Object.freeze({ ref: Object.freeze({ id: memory.id,
        revision: memory.revision }), text: memory.statement })));
      // Private physical witness, exactly like original RawText dispatch. A throw or a
      // non-native thenable after possible dispatch never proves physical settlement.
      const physical = new Promise<CognitiveEmbeddingResult>((resolve, reject) => {
        try {
          const promise = (recall.encode as NonNullable<CognitiveCycleConfig['recall']>['encode'])
            (Object.freeze({ requestId, query, candidates, signal, validateBeforeSend }));
          if (!isPromise(promise) || isProxy(promise) || Object.getPrototypeOf(promise) !== Promise.prototype
            || Object.hasOwn(promise, 'then') || Object.hasOwn(promise, 'constructor')) return;
          void Promise.prototype.then.call(promise, resolve, reject);
        } catch { /* Unknown physical state remains held by the original neural permit. */ }
      });
      return physical.then((returned: CognitiveEmbeddingResult) => {
        const value = copy(returned);
        if (signal.aborted || value.candidates.length !== candidates.length) fail();
        if (recall.strategy === 'concept-q-v2') {
          const snapshot = sources.conceptSnapshot;
          if (!snapshot || !sources.current() || !sources.timeCurrent() || snapshot.asOf !== sources.asOf
            || snapshot.authority.id !== sources.run.id || snapshot.authority.generation !== sources.run.generation
            || snapshot.authority.consentRevision !== sources.run.consentRevision || snapshot.authority.runtimeEpoch !== sources.run.runtimeEpoch
            || digest(snapshot.selected.map(item => item.memory)) !== digest(sources.memories)
            || digest(snapshot.selected.map(item => ({ id: item.memory.id, revision: item.memory.revision }))) !== digest(sources.refs)) fail();
          const prepared = prepareNativeMemoryConceptQuery({ modelId: recall.modelId, config: recall.concept, snapshot,
            ...(episode === null ? {} : { episode }), embeddings: value.candidates,
            query: { text: query, embedding: value.query, limit: rankLimit, asOfMs: rankAt } });
          const result = rankMemoryHybrid(prepared.index, prepared.query,
            { mode: 'hybrid', policy: recall.policy, version: 2, poolKind: 'native-4' });
          if (signal.aborted || !sources.current() || !sources.timeCurrent()) fail();
          return finish(result);
        }
        const index = buildMemoryHybridIndex(candidates.map((item, i) => {
          const encoded = value.candidates[i];
          if (!encoded || refKey(encoded.ref) !== refKey(item.ref)) fail();
          return { ...item, language: 'unknown' as const, embedding: encoded.embedding,
            metadata: { recordedAtMs: pool[i]!.recordedAt, importance: null, sourceReliability: null } };
        }));
        const result = rankMemoryHybrid(index, { text: query, embedding: value.query, limit: rankLimit, asOfMs: rankAt },
          { mode: 'hybrid', policy: recall.policy });
        if (signal.aborted) fail();
        return finish(result);
      }) as Promise<NativeRecallRanking>;
    },
    /** Original Host invokes this only after the one embedding send gate admitted this attempt. */
    beginRecall(requestId: string, query: string): void {
      if (feeling === null && situated === null) return;
      const queryId = recallQueryId(requestId, query);
      recalled = Object.freeze({ status: 'unknown', queryId, requestId });
      currentQuery = Object.freeze({ queryId, scope: 'last_lookup_attempt' });
    },
    rememberRecall(requestId: string, query: string, result: NativeRecallRanking, sources: CognitiveNativeSources,
      validateCurrent?: () => boolean, snapshot?: NativePerceptualSnapshot): DayClaimResult | null {
      if (!sources.current() || !sources.timeCurrent()) fail();
      const queryId = recallQueryId(requestId, query);
      if (feeling !== null && (recalled?.status !== 'unknown' || recalled.requestId !== requestId || recalled.queryId !== queryId)) fail();
      const reader = nativeDayClaimReader(perception), question = reader === null ? null : parseDayClaimQuery(query);
      const hits = result.episodeNavigation?.hits ?? result.hits;
      const dayClaim = reader === null || question === null ? null : decideDayClaim(requestId, sources.asOf, question,
        sources.memories, hits.map(hit => hit.ref), reader, result.episodeNavigation);
      // A local per-record read gate may reenter or fence this request. Never retain a completed
      // answer for the next opportunity if the original Host can no longer commit this lookup.
      if (!sources.current() || !sources.timeCurrent() || (dayClaim !== null && validateCurrent?.() !== true)) fail();
      const buffer = readIntraday();
      const perceptQuery = query.trimStart().startsWith('{') && /"dayPercept"\s*:/u.test(query);
      const intraday = buffer && !perceptQuery && parseDayClaimQuery(query) === null && result.status === 'accepted'
        ? buffer.view(hits.map(hit => hit.ref), sources.asOf) : [];
      let percept: {event:IntradayPercept;text:string;original:boolean} | null = null;
      if (buffer && !question) {
        if (query.trimStart().startsWith('{')) {
          // Explicitly named locator only. Malformed/denied queries leave the ordinary context empty.
          try {
            const r: unknown = JSON.parse(query);
            if (r && typeof r === 'object' && Object.keys(r).length === 3 && 'dayPercept' in r
              && r.dayPercept === 1 && 'basis' in r && r.basis === 'original' && 'id' in r
              && typeof r.id === 'string' && /^percept-[0-9a-f]{64}$/u.test(r.id)) {
              const quote = buffer.quotation(r.id);
              if (quote) percept = {...quote, original:true};
            }
          } catch { /* Optional exact lookup can be unavailable. Never guess its contents. */ }
        } else {
          const event = buffer.locate(query,sources.asOf,snapshot);
          if (event) percept = {event,text:event.gist,original:false};
        }
      }
      const relevant = percept ? rankIntradayEvents(intraday,query,intraday.length) : [];
      const memory = (perceptQuery ? [] : hits).flatMap(hit => {
        if (percept && !relevant.some(event => refKey(event.ref) === refKey(hit.ref))) return [];
        const source = sources.memories.find(item => refKey(item) === refKey(hit.ref));
        if (!source) fail();
        const selected = dayClaim === null || (dayClaim.statement !== null && dayClaim.witness !== null
          && refKey(hit.ref) === refKey(dayClaim.witness.ref))
          || dayClaim.episode?.timeline.some(entry => entry.position !== 'AT' && refKey(hit.ref) === refKey(entry.ref));
        const isLead = dayClaim?.episode?.leads?.some(lead => refKey(lead.ref) === refKey(hit.ref));
        const disputed = dayClaim?.episode?.conflict && dayClaim.episode.timeline.some(entry => entry.position === 'AT' && refKey(entry.ref) === refKey(hit.ref));
        const event = intraday.find(e => refKey(e.ref) === refKey(hit.ref));
        const text = selected ? (event ? renderIntradayEvent(event) : source.statement) : isLead ? clarificationTopic(source) : disputed ? conflictSourceLabel(source) : null;
        if (text === null) return [];
        return [Object.freeze({ id: citation(hit.ref), text, citations: Object.freeze([citation(hit.ref)]),
          ...(event || (selected && feeling?.sourceMonitoring) ? { evidence: describeRecallEvidence(source) } : {}),
          rank: Object.freeze({ available: true as const, score: hit.score }) })];
      });
      const candidateRefs = question && question !== 'INVALID' && question.dayClaim === 2
        ? Object.freeze(sources.memories.filter(m => episodeEligible(m, sources.asOf, question)).map(m => Object.freeze({ id: m.id, revision: m.revision })))
        : sources.refs;
      recalled = Object.freeze({ status: 'completed', queryId, requestId, query, reason: result.reason, candidateRefs,
        matchedRefs: Object.freeze(result.hits.map(hit => Object.freeze({ id: hit.ref.id, revision: hit.ref.revision }))),
        ...(percept ? {percept} : {}), ...(intraday.length ? {intraday} : {}), ...(dayClaim === null ? {} : { dayClaim }), memory: Object.freeze(memory), sources, signals: memorySignalsFromRank(result,
          { mode: 'hybrid', scope: 'native-4', candidateCount: candidateRefs.length, coverage: null, sourceFreshness: null }) });
      if (feeling !== null) currentQuery = Object.freeze({ queryId, scope: 'last_completed_lookup' });
      return dayClaim;
    },
    retain(id: string, prepared: CognitivePreparedCycle, validateCurrent: () => boolean): boolean {
      const item = prepared.pending.find(value => value.id === id);
      if (!commitments || !item || (commitments.current as (item: CognitivePendingItem) => boolean)(item) !== true) return false;
      if (!validateCurrent()) return false;
      const result = (commitments.retain as (item: CognitivePendingItem) => void)(item);
      if (result !== undefined) fail();
      return true;
    },
    recordEpisode(event: EpisodeCycleEvent, nativeInputSource: CognitiveSourceLifetime | null): void {
      if (event.nativeInput !== undefined && nativeInputSource === null) fail();
      const advanced = episodes.advance(event);
      if (advanced.kind === 'APPLIED' && event.nativeInput !== undefined) {
        nativeInputSources.push(nativeInputSource!);
        // A same-cycle RECALL happened after prepare/input and owns the newer focus. READ_MAIL,
        // which takes input after prepare, instead advances it here, only for an applied episode.
        if (feeling !== null && recalled?.requestId !== event.cycle.cycleId) {
          const messages = buildLiveChoiceMessages({ cycleId: event.cycle.cycleId, mode: 'PARTICIPATING',
            input: event.nativeInput }, DECISION_PROTOCOL);
          const text = messages[1]!.content;
          if (typeof text !== 'string') fail();
          const input = (JSON.parse(text) as { input: unknown }).input;
          currentQuery = Object.freeze({ queryId: nativeInputQueryId(event.cycle.cycleId, JSON.stringify(input)), scope: 'current_input' });
        }
      }
    },
    invalidate(): void { usable = false; recalled = null; currentQuery = null; continuous?.close(); },
    dispose(): void { usable = false; continuous?.close(); recalled = null; currentQuery = null; },
    clear(): void { recalled = null; currentQuery = null; nativeInputSources = []; episodes = createCognitiveEpisodeReducer({ maxObligations: 8 }); },
  });
}
export type CognitiveCycleRuntime = ReturnType<typeof createCognitiveCycleRuntime>;
