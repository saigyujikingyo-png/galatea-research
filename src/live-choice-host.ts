/** Explicit local participation cycles. No scheduler, delivery ledger, model identity or TA consent claim. */
import { createHash, createHmac, randomBytes, randomUUID } from 'node:crypto';
import { passiveTimeReader, processClock, systemWall } from './passive-time.ts';
import { BodyStateOwner } from './body-state.ts';
import { createBodyChoiceContext } from './body-choice-context.ts';
import { createCoreBodyControl, CORE_BODY_CONTROL_LIMITS } from './core-body-control.ts';
import type { BodyMode, BodyRunHandoff, CoreBodyControlAdvance, CoreBodyControlSend, CoreBodyControlSource } from './core-body-control.ts';
import { projectBodyLoadDrive } from './body-load-input.ts';
import { takeConditionalFirstClause } from './conditional-first-clause.ts';
import type { ConditionalVoice } from './conditional-first-clause.ts';
import { createLatentSpeechDecoder } from './latent-speech.ts';
import type { SpokenFrame } from './latent-speech.ts';
import type { FirstClauseFrame } from './cognitive-first-clause.ts';
import { captureNativePerceptualLink, nativeThinkingContinuationSignal, readNativePerceptualSpeech, readNativePerceptualCommit, projectNativeBodyVisualSleep } from './perceptual-cycle.ts';
import type { NativePerceptualLink } from './perceptual-cycle.ts';
import type { BodyChoiceCapture, BodyChoiceContextConfig, BodyChoiceContextSource, BodyChoiceObservation, BodyChoiceUnavailableReason } from './body-choice-context.ts';
import { readCognitiveModulationBodySnapshot } from './cognitive-modulation-input.ts';
import { inboxSelectionTimeCheck } from './text-instance-inbox-bridge.ts';
export { createManualLiveChoiceClock } from './passive-time.ts';
import { isPromise, isProxy } from 'node:util/types';
import { isDeepStrictEqual } from 'node:util';
import type { AnchoredVault } from './anchored-vault.ts';
import { bindLivePortForHost } from './chat-http-service.ts';
import type { ChatHttpService } from './chat-http-service.ts';
import { decodeLiveBind, judgeLiveAuthority, liveBindingKey } from './chat-live-transport.ts';
import type { LiveAuthority, LiveBinding, LiveChoiceInput, LiveChoiceInboxSelection, LiveOfferResult, LivePhase, LivePort, LiveVerdict } from './chat-live-transport.ts';
import type { RunTicket, SourceRef } from './contracts.ts';
import { copyRecallQuery, decodeSevenChoice, SEVEN_PROTOCOL } from './cognitive-seven-choice.ts';
import type { RecallCandidates, RecallQuery, SevenDecision } from './cognitive-seven-choice.ts';
import { PRIVATE_NOTE_PROTOCOL, PRIVATE_NOTE_MAX_BYTES, decodePrivateNoteChoice } from './cognitive-private-note-codec.ts';
import { RATE_CHOICE_PROTOCOL, decodeRateChoice } from './cognitive-rate-choice.ts';
import { projectSpeechRate } from './speech-rate-projection.ts';
import type { SpeechRateProjection } from './speech-rate-projection.ts';
import { canonicalSpeech, validateSpeechProfile } from './speech-contract.ts';
import type { SpeechProfile } from './speech-contract.ts';
import { dispatchRawText } from './endogenous-text.ts';
import { DECISION_PROTOCOL } from './cognitive-decision-codec.ts';
import type { DecisionCandidate } from './cognitive-decision-codec.ts';
import type { CognitiveCycleRuntime, CognitiveDecisionTrace, CognitiveNativeSources, CognitivePreparedCycle } from './cognitive-cycle-runtime.ts';
import type { CognitiveSelfSummary } from './cognitive-self-projection.ts';
import type { CycleContextThinkUse } from './cognitive-cycle-context.ts';
import type { AnchoredReceiptContextEntry } from './anchored-published-memory-live-choice-host.ts';
import { InteractionResources, RawOperationPermit, RequestBudget } from './interaction.ts';
import { buildLiveChoiceMessages, decodeLiveChoice } from './live-choice-codec.ts';
import type { LiveChoiceDecision, LiveChoiceMode } from './live-choice-codec.ts';
import type { AnchoredLiveChoiceReceiptContext } from './anchored-published-memory-live-choice-host.ts';
import { captureAnchoredReceiptUse, readAnchoredRawTextFirstClauseTiming, readAnchoredRawTextRequestObservation } from './anchored-published-memory-live-choice-host.ts';
import type { ConsiderHostReturnObservation, RawTextRequestObservation, SevenHostReturnObservation, SevenObservationRouteGeneration } from './native-seven-observation-types.ts';
import type { LinuxMemoryAdmission } from './linux-memory-admission.ts';
import { buildPublishedMemoryLiveChoiceMessages } from './published-memory-live-choice-codec.ts';
import type { PublishedMemoryContext } from './published-memory-live-choice-codec.ts';
import type { WorkingStateSelection } from './private-working-state.ts';
import type { RawTextPort, RawTextMessage, RawTextPreparationTarget } from './raw-text-http.ts';
import { summarizeRawImageMessages, RAW_IMAGE_LIMITS } from './raw-image-content.ts';
import { COGNITIVE_DECISION_V5_VISUAL_RESPONSE_FORMAT, decodeVisualDecisionV5 } from './visual-glance-decision.ts';
import type { VisualAct } from './visual-glance-decision.ts';
import { bounded, timeoutMs as validateTimeout } from './runtime.ts';
import { CoreError } from './validation.ts';
import { createNativeBudgetReader } from './native-budget-view.ts';
import type { NativeBudgetViewSource, NativeBudgetViewResult, NativeBudgetReader } from './native-budget-view.ts';
import { COGNITIVE_DECISION_V5_RESPONSE_FORMAT, EFFECTOR_DECISION_PROTOCOL, decodeDecisionV5 } from './cognitive-effector-decision.ts';
import { compactDecisionResponseFormat, decodeCompactDecisionV6 } from './cognitive-compact-decision.ts';
import { createFirstClauseDecoder, firstClauseResponseFormat } from './cognitive-first-clause.ts';
import type { DecisionV5, DecisionV5Diagnostic } from './cognitive-effector-decision.ts';
import type { NativePerceptualSnapshot, PerceptualDispatch, PerceptualAction, PerceptualCommitObservation } from './perceptual-cycle-port.ts';
import type { AnchoredImageHooks, StaticImagePerceptionOperation, StaticImagePerceptionResult } from './static-image-perception.ts';

const nativeBudgetSources = new WeakMap<object, NativeBudgetReader>();
/** Internal registry bridge. Only createHost can issue a source; readers cannot register themselves. */
export function readLiveChoiceBudgetView(source: unknown): NativeBudgetViewResult {
  const reader = source !== null && typeof source === 'object' ? nativeBudgetSources.get(source) : undefined;
  return reader ? reader.read() : Object.freeze({ kind: 'UNAVAILABLE', reason: 'INVALID_SOURCE' });
}
export function currentLiveChoiceBudgetView(source: unknown, observation: unknown): boolean {
  const reader = source !== null && typeof source === 'object' ? nativeBudgetSources.get(source) : undefined;
  return reader?.current(observation) ?? false;
}

export type LiveChoiceHostConfig = Readonly<{
  service: ChatHttpService; run: RunTicket; routeLease: string;
  readCurrent: (binding: LiveBinding, phase: LivePhase | 'DECIDE') => LiveAuthority;
  raw: RawTextPort; resources: InteractionResources; memory: LinuxMemoryAdmission;
  timeoutMs: number; clock?: () => number;
}>;
type NotStartedCode = 'PAUSED' | 'CLOSED' | 'BUSY' | 'AUTHORITY_DENIED' | 'MEMORY_DENIED' | 'UNAVAILABLE';
type UnknownCode = 'TIMEOUT' | 'PAUSED' | 'CLOSED' | 'CURRENTNESS' | 'INVALID_DECISION' | 'RAW_FAILURE' | 'FENCED';
export type LiveChoiceResult = Readonly<{ kind: 'NOT_STARTED'; code: NotStartedCode }>
  | Readonly<{ kind: 'DECIDED'; cycleId: string; choice: LiveChoiceDecision['choice']; delivery: LiveOfferResult | null }>
  | Readonly<{ kind: 'UNKNOWN'; cycleId: string; code: UnknownCode }>;
export type LiveChoiceCycleMetadata = Readonly<{
  cycleId: string; mode: LiveChoiceMode; inputTaken: boolean;
  result: Exclude<LiveChoiceResult, { kind: 'NOT_STARTED' }>;
}>;
export type LiveChoiceSnapshot = Readonly<{
  semantics: 'LIVE_CHOICE_HOST_PROTOTYPE'; state: LiveChoiceMode | 'PAUSED' | 'CLOSED';
  logicalPending: boolean; actualPending: boolean; callsConsumed: number;
  lastCycle: LiveChoiceCycleMetadata | null;
  /** Opt-in private body state; independent of legacy participation and administrative pause. */
  bodyMode?: BodyMode;
}>;
export type LiveChoiceHost = Readonly<{
  openBudgetView(): NativeBudgetViewSource;
  /** Opt-in body-free summary of the last native request cut, not an edge transport. */
  readSelfContext?(): CognitiveSelfSummary | null;
  consider(): Promise<LiveChoiceResult>; pause(): void; resume(): void; close(): void; snapshot(): LiveChoiceSnapshot;
}>;
/** Opt-in anchored composition only. Legacy factories never produce these additional codes. */
export type AnchoredLiveChoiceRequest = Readonly<{ requestId: string; selection: WorkingStateSelection;
  inbox?: LiveChoiceInboxSelection; receiptContext?: AnchoredLiveChoiceReceiptContext; recall?: RecallQuery }>;
export type AnchoredLiveChoiceResult = Exclude<LiveChoiceResult, { kind: 'DECIDED' }>
  | Readonly<{ kind: 'DECIDED'; cycleId: string; choice: Exclude<LiveChoiceDecision['choice'], 'PUBLIC_TEXT'>; delivery: null }>
  | Readonly<{ kind: 'NOT_STARTED'; code: 'INVALID_REQUEST' | 'INTERACTION_TERMINATED' | 'INTERACTION_IDEMPOTENCY_CONFLICT' }>
  | Readonly<{ kind: 'UNKNOWN'; cycleId: string; code: 'OUTPUT_DISABLED' | 'DURABLE_WRITE_FAILED' }>;
/** Only the opt-in public factory can produce DELIVERY_UNAVAILABLE. */
export type AnchoredLiveDeliveryResult = LiveChoiceResult
  | Extract<AnchoredLiveChoiceResult, { kind: 'NOT_STARTED' }>
  | Readonly<{ kind: 'UNKNOWN'; cycleId: string; code: 'DURABLE_WRITE_FAILED' | 'DELIVERY_UNAVAILABLE' }>;
export type WakeOpportunityRequest = Readonly<{ requestId: string; selection: WorkingStateSelection }>;
export type AnchoredImageOnceRequest = Readonly<{ requestId:string; selection:WorkingStateSelection;
  requestJson:string; bytes:Uint8Array; catalogJson:string; packetJson:string }>;
export type WakeOpportunityResult = Exclude<AnchoredLiveDeliveryResult, { kind: 'DECIDED' }>
  | Readonly<{ kind: 'NOT_STARTED'; code: 'NOT_AWAY' }>
  | Readonly<{ kind: 'DECIDED'; cycleId: string; choice: 'ENTER' | 'REST'; delivery: null }>;
export type SevenCycleResult = Exclude<AnchoredLiveDeliveryResult, { kind: 'DECIDED' }>
  | Readonly<{ kind: 'NOT_STARTED'; code: 'NOT_PARTICIPATING' }>
  | Readonly<{ kind: 'SELECTED'; cycleId: string; option: Extract<SevenDecision, { choice: 'PUBLIC_TEXT' }>['option']; delivery: LiveOfferResult }>
  | Readonly<{ kind: 'SELECTED'; cycleId: string; option: Extract<SevenDecision, { choice: 'NO_OUTPUT' }>['option']; delivery: null }>
  | Readonly<{ kind: 'SELECTED'; cycleId: string; option: 'RECALL'; delivery: null; candidates: RecallCandidates }>
  | Readonly<{ kind: 'REFUSED'; cycleId: string; option: Extract<SevenDecision, { choice: 'UNAVAILABLE' }>['option']; code: 'NO_BOUND_ACTION' }>;
declare const privateThinkNoteBrand: unique symbol;
/** Original-object capability from this Host only; deliberately no body getter or registration. */
export type PrivateThinkNote = Readonly<{ [privateThinkNoteBrand]: true }>;
export type PrivateNoteChoiceRequest = Readonly<{ requestId: string; selection: WorkingStateSelection;
  maxNoteBytes: number; previousNote?: PrivateThinkNote; recall?: RecallQuery }>;
export type BodyChoiceRequest = Readonly<{ requestId: string; selection: WorkingStateSelection }>;
export type CognitiveCycleRequest = Readonly<{ requestId: string; selection: WorkingStateSelection;
  inbox?: LiveChoiceInboxSelection; deferInput?: boolean }>;
export type CognitiveBodyDiagnostic = Readonly<{ status: 'AVAILABLE'; observation: BodyChoiceObservation }>
  | Readonly<{ status: 'UNAVAILABLE'; reason: BodyChoiceUnavailableReason }> | Readonly<{ status: 'NOT_CONFIGURED' }>;
export type CognitiveDiagnosticContext = Readonly<Pick<CognitivePreparedCycle['context'],
  'selectedIds' | 'omissions' | 'tokenUsage' | 'requiresPrivateOutput'> & {
    evaluationContextSha256: string | null; nativeBody: CognitiveBodyDiagnostic;
    memoryFeeling?: NonNullable<CognitivePreparedCycle['memoryFeeling']>;
    memoryConfidenceInput?: NonNullable<CognitivePreparedCycle['memoryConfidenceInput']> }>;
export type HostMonotonicInterval = Readonly<{ startMs: number; endMs: number }>;
export type CognitiveOpportunityV2 = Readonly<{ root: string; call: 'ROOT' | 'READ' | 'THINK'; request: string;
  cycle: number | null; covers: PerceptualCommitObservation['covers'] | null }>;
/** Process-local observations for one streamed choice. A missing endpoint stays null at Host return. */
export type CognitiveFirstClauseTiming = Readonly<{
  rawCallAtMs: number | null; postInvokedAtMs: number | null; firstSseContentAtMs: number | null;
  conditionalFirstReply?: Readonly<{selectedAtMs:number|null; confirmedAtMs:number|null}>;
  selectedSpokenClauseAtMs: number | null; firstSayHandover: NonNullable<PerceptualCommitObservation['firstSayHandover']> | null;
  sseDoneAtMs: number | null; responseEofAtMs: number | null;
}>;
export type CognitiveCallTimingV2 = Readonly<{ clock: 'PROCESS_MONOTONIC_MS'; startedAtMs: number; returnedAtMs: number;
  prepare: HostMonotonicInterval | null; raw: HostMonotonicInterval | null;
  decode: HostMonotonicInterval | null; commit: HostMonotonicInterval | null;
  /** Subintervals of prepare, never added to the mutually exclusive main stages. */
  count: readonly HostMonotonicInterval[] | null; firstClause?: CognitiveFirstClauseTiming }>;
export type CognitiveCycleDiagnostic = Readonly<{
  semantics: 'COGNITIVE_CYCLE_DIAGNOSTIC_V1' | 'COGNITIVE_CYCLE_DIAGNOSTIC_V2'; status: 'AVAILABLE' | 'BUDGET_EXCEEDED' | 'OBSERVATION_FAILURE';
  requestId: string | null; run: Readonly<RunTicket> | null; routeGeneration: SevenObservationRouteGeneration | null;
  rawFinal: string | null; decision: CognitiveDecisionTrace | null; context: CognitiveDiagnosticContext | null;
  decisionDecode?: DecisionV5Diagnostic;
  raw: RawTextRequestObservation | null; rawBinding: 'BOUND' | 'NOT_ENTERED' | 'UNBOUND';
  publicOffer: Readonly<{ text: string; operationId: string; delivery: LiveOfferResult | null }> | null;
  physicalPendingAtHostReturn: boolean | null;
  opportunity?: CognitiveOpportunityV2 | null;
  timing?: CognitiveCallTimingV2;
}>;
export type CognitiveCycleObservation = Readonly<{
  semantics: 'NATIVE_COGNITIVE_HOST_RETURN_NOT_MODEL_QUALITY';
  effortProposal: CognitivePreparedCycle['effort']; rawEffortApplication: 'NOT_APPLIED_TO_RAW' | 'REQUESTED_CURRENT_RAW' | 'OBSERVED_CURRENT_RAW_POST';
  selectedEffortArmId: string | null; executedEffortArmId: null;
  currentRawEffort?: CurrentRawEffortObservation;
  selectedOption: DecisionCandidate['option'] | null;
  execution: Readonly<{ status: 'NOT_SELECTED' | 'COMPLETED_NO_OUTPUT' | 'PUBLIC_OFFER' | 'EDGE_COMMANDS' | 'UNKNOWN';
    option: DecisionCandidate['option'] | null; delivery: LiveOfferResult['kind'] | null }>;
  callsBefore: number | null; callsAfter: number | null; totalTokens: number | null; outputTokens: number | null; elapsedMonotonicMs: number;
  embedding: Readonly<{ kind: 'OFFLINE_LOCAL_BATCH'; attempted: boolean; admitted: boolean; neuralPendingAtReturn: boolean }>;
  diagnostic?: CognitiveCycleDiagnostic;
}>;
export type CurrentRawEffortObservation = Readonly<{
  semantics: 'ORIGINAL_POST_INVOCATION_NOT_MODEL_COMPLETION';
  proposal: NonNullable<CognitivePreparedCycle['currentRawEffort']>;
  application: 'NOT_REQUESTED' | 'UNOBSERVED' | 'PENDING' | 'NOT_SENT' | 'MISMATCH' | 'OBSERVED_POST';
  executedArmId: string | null; rawBinding: 'NOT_ENTERED' | 'UNBOUND' | 'BOUND';
  postInvocationCount: number | null; actualMaxTokens: number | null; settlement: RawTextRequestObservation['settlement'] | null;
  outputTokens: number | null; totalTokens: number | null; usageUnverified: true; latencyMs: number | null;
}>;
export type NormalSleepResult = Readonly<{ kind: 'SLEEPING'; changed: boolean; bodyControl: CoreBodyControlSend }>
  | Readonly<{ kind: 'NOT_CHANGED'; code: 'UNAVAILABLE' | 'CLOSED'; bodyControl: CoreBodyControlSend }>;
export type WakeFromSleepResult = Readonly<{ kind: 'AWAKE'; mode: Exclude<BodyMode, 'NORMAL_SLEEP'>;
  body: BodyChoiceObservation; bodyControl: CoreBodyControlSend }>
  | Readonly<{ kind: 'UNAVAILABLE'; reason: string; bodyControl: CoreBodyControlSend }>;
export type BodyDetachResult = Readonly<{ kind: 'DETACHED'; handoff: BodyRunHandoff }>
  | Readonly<{ kind: 'NOT_DETACHED'; reason: 'NOT_CONFIGURED' | 'NOT_SLEEPING' | 'BUSY' | 'REENTRANT'
    | 'ALREADY_DETACHED' | 'INVALID_SUCCESSOR' | 'PAUSED' | 'CLOSED' }>;
export type BodyControlHostMethods = Readonly<{
  detachBodyForRunChange(successorRun: RunTicket): BodyDetachResult;
  enterNormalSleep(): NormalSleepResult;
  wakeFromSleep(): WakeFromSleepResult;
  advanceBodyControl(interval: Readonly<{ fromMs: number; toMs: number }>): CoreBodyControlAdvance;
}>;
// Bound only by the local driver to the original selection. A THINK child shares this
// selection and parent id. A separate opportunity or a cold restart gets no such state.
export type VisualRootPublication = { readonly root: string; state: 'OPEN' | 'WITHDRAWN' | 'COMMITTED';
  holdsLocalRaw?: () => boolean;
  afterLocalRawRelease?: (notify: (localIdle: boolean) => void) => () => void };
const visualRoots = new WeakMap<WorkingStateSelection, VisualRootPublication>();
export function bindVisualRootPublication(selection: WorkingStateSelection, publication: VisualRootPublication): () => void {
  visualRoots.set(selection, publication);
  return () => { if (visualRoots.get(selection) === publication) visualRoots.delete(selection); };
}

type SupersededVisualAction = Readonly<{ kind: 'REFUSED'; cycleId: string; option: 'SPEAK' | 'ASK' | 'ACT'; code: 'SUPERSEDED_BY_HEARING' }>;
export type CognitiveCycleResult = (SevenCycleResult | PrivateNoteCycleResult | SupersededVisualAction
  | Readonly<{ kind: 'SELECTED'; cycleId: string; option: 'ACT'; delivery: null }>
  | Readonly<{ kind: 'SELECTED'; cycleId: string; option: 'SPEAK' | 'ASK'; delivery: null; perception: PerceptualDispatch }>)
  & Readonly<{ observation?: CognitiveCycleObservation; perception?: PerceptualDispatch;
    dayClaim?: import('./day-claim-recall.ts').DayClaimResult;
    bodyControl?: CoreBodyControlSend;
    readContinuation?: Readonly<{ status: 'COMPLETED' | 'INTERRUPTED' | 'UNKNOWN' | 'NOT_CONTINUED'; result?: CognitiveCycleResult }>;
    /** RETURNED describes the child call returning, not successful inference, output or playback. */
    thinkContinuation?: Readonly<{ status: 'RETURNED' | 'NOT_CONTINUED'; result?: CognitiveCycleResult }>;
    continuationTiming?: Readonly<{ readWait: HostMonotonicInterval | null }> }>;
export type CognitiveNativeComposition = Readonly<{ runtime: CognitiveCycleRuntime;
  readReceipt(): AnchoredReceiptContextEntry | null; logicalSettled(): void }>;
export type BodyRateCycleResult = Exclude<SevenCycleResult, { kind: 'SELECTED'; option: 'RECALL' }>
  | Readonly<{ kind: 'REFUSED'; cycleId: string; option: 'SPEAK' | 'ASK'; code: 'BODY_RATE_UNAVAILABLE' }>;
/** Fixed data for the private launcher composition; it conveys no source or output authority. */
export type BodyRatePolicy = Readonly<{ profiles: readonly SpeechProfile[];
  bands: readonly Readonly<{ upTo: number; maxRate: number }>[] }>;
export type PrivateNoteCycleResult = Exclude<SevenCycleResult, { kind: 'REFUSED' }>
  | Readonly<{ kind: 'REFUSED'; cycleId: string; option: 'RECALL' | 'ACT'; code: 'NO_BOUND_ACTION' }>
  | Readonly<{ kind: 'SELECTED'; cycleId: string; option: 'THINK'; delivery: null; note: PrivateThinkNote }>
  | Readonly<{ kind: 'UNKNOWN'; cycleId: string; code: 'OUTPUT_DISABLED' }>;
type PrivateNoteMetadata = Readonly<{ kind: 'SELECTED'; cycleId: string; option: 'THINK'; delivery: null;
  protocol: typeof PRIVATE_NOTE_PROTOCOL }>
  | Readonly<{ kind: 'UNKNOWN'; cycleId: string; code: 'OUTPUT_DISABLED' }>;
type CognitiveMetadata = Readonly<{ kind: 'SELECTED'; cycleId: string; option: 'THINK' | 'ACT'; delivery: null;
  protocol: typeof DECISION_PROTOCOL }>;
type ChoiceProtocol = typeof SEVEN_PROTOCOL | typeof PRIVATE_NOTE_PROTOCOL | typeof RATE_CHOICE_PROTOCOL | typeof DECISION_PROTOCOL | typeof EFFECTOR_DECISION_PROTOCOL;
type PerceptualMetadata = SupersededVisualAction | Readonly<{ kind: 'SELECTED'; cycleId: string; option: DecisionCandidate['option']; delivery: null; protocol: typeof EFFECTOR_DECISION_PROTOCOL }>;
export type SevenCycleMetadataResult = Exclude<SevenCycleResult, { option: 'RECALL'; kind: 'SELECTED' }>
  | Omit<Extract<SevenCycleResult, { option: 'RECALL'; kind: 'SELECTED' }>, 'candidates'>;
/** Internal native composition value. Never returned by the launcher or accepted from caller JSON. */
export type NativeCommittedExpression = Readonly<{
  text: string; cycleId: string; sessionId: string; turnId: string;
  run: Readonly<RunTicket>; refs: readonly Readonly<SourceRef>[];
  speechRate?: Readonly<{ protocol: typeof RATE_CHOICE_PROTOCOL; desiredRate: number; profile: SpeechProfile }>;
  current(): boolean; timeCurrent(): boolean;
}>;
export type NativeExpressionResult = Readonly<{ nativeResult: SevenCycleResult; expression: NativeCommittedExpression | null }>;
export type NativeBodyRateExpressionResult = Readonly<{ nativeResult: BodyRateCycleResult; expression: NativeCommittedExpression | null }>;
export type NativeExpressionBinding = Readonly<{
  bind(consider: (request: AnchoredLiveChoiceRequest) => Promise<NativeExpressionResult>): void;
  bodyRate?: Readonly<{ policy: BodyRatePolicy;
    bind(consider: (request: BodyChoiceRequest) => Promise<NativeBodyRateExpressionResult>): void }>;
}>;
type SafetyReceipt = ReturnType<AnchoredVault['requestReceipt']>;
export type AnchoredLiveReceiptResult = Readonly<{
  kind: 'ACKNOWLEDGED'; receipt: Readonly<{ state: 'acknowledged'; reserved: true; deliveryId: string }>;
}> | Readonly<{ kind: 'UNCHANGED'; receipt: SafetyReceipt }>
  | Readonly<{ kind: 'UNKNOWN'; code: 'INVALID_REQUEST' | 'BUSY' | 'DURABLE_UNAVAILABLE' | 'INVALID_RECEIPT' | 'CURRENTNESS' }>;
type EngineResult = LiveChoiceResult | AnchoredLiveChoiceResult | AnchoredLiveDeliveryResult | SevenCycleResult | WakeOpportunityResult | PrivateNoteCycleResult | BodyRateCycleResult | CognitiveCycleResult;
type EngineCycleMetadata = Omit<LiveChoiceCycleMetadata, 'result'> & Readonly<{
  result: Exclude<LiveChoiceResult | AnchoredLiveChoiceResult | AnchoredLiveDeliveryResult | SevenCycleMetadataResult | PrivateNoteMetadata | BodyRateCycleResult | CognitiveMetadata | PerceptualMetadata, { kind: 'NOT_STARTED' }>;
}>;
export type AnchoredLiveChoiceSnapshot = Omit<LiveChoiceSnapshot, 'lastCycle'> & Readonly<{
  lastCycle: (Omit<LiveChoiceCycleMetadata, 'result'> & Readonly<{
    result: Exclude<AnchoredLiveChoiceResult, { kind: 'NOT_STARTED' }>;
  }>) | null;
}>;
export type AnchoredLiveDeliverySnapshot = Omit<LiveChoiceSnapshot, 'lastCycle'> & Readonly<{
  lastCycle: (Omit<LiveChoiceCycleMetadata, 'result'> & Readonly<{
    result: Exclude<AnchoredLiveDeliveryResult | SevenCycleMetadataResult | PrivateNoteMetadata | BodyRateCycleResult | CognitiveMetadata | PerceptualMetadata, { kind: 'NOT_STARTED' }>;
  }>) | null;
}>;
export class LiveChoiceHostError extends Error {
  readonly code: 'INVALID_CONFIG' | 'BIND_FAILED' | 'CYCLE_REFUSED';
  constructor(code: LiveChoiceHostError['code']) { super(code); this.name = 'LiveChoiceHostError'; this.code = code; }
}

function invalid(): never { throw new LiveChoiceHostError('INVALID_CONFIG'); }
function record(value: unknown, required: readonly string[], optional: readonly string[] = []): Record<string, unknown> {
  if (value === null || typeof value !== 'object' || isProxy(value)
    || ![Object.prototype, null].includes(Object.getPrototypeOf(value))) invalid();
  const descriptors = Object.getOwnPropertyDescriptors(value), keys = Reflect.ownKeys(descriptors);
  if (required.some(key => !Object.hasOwn(descriptors, key))) invalid();
  const copy: Record<string, unknown> = Object.create(null) as Record<string, unknown>;
  for (const key of keys) {
    if (typeof key !== 'string' || ![...required, ...optional].includes(key)) invalid();
    const d = descriptors[key]!;
    if (!Object.hasOwn(d, 'value') || !d.enumerable) invalid();
    copy[key] = d.value as unknown;
  }
  return copy;
}
function ownValue(value: unknown, key: string): unknown {
  if (value === null || typeof value !== 'object' || isProxy(value)) invalid();
  const d = Object.getOwnPropertyDescriptor(value, key);
  if (!d || !Object.hasOwn(d, 'value')) invalid();
  return d.value as unknown;
}
function ownFunction(value: unknown, key: string): (...args: never[]) => unknown {
  const fn = ownValue(value, key);
  if (typeof fn !== 'function' || isProxy(fn)) invalid();
  return fn as (...args: never[]) => unknown;
}
function nativeInstance(value: unknown, prototype: object): void {
  if (value === null || typeof value !== 'object' || isProxy(value) || Object.getPrototypeOf(value) !== prototype) invalid();
}
/** Never use then/species access to inspect a malformed promise or arbitrary thenable. */
function observeDenied(value: unknown): void {
  if (!isPromise(value) || Object.getPrototypeOf(value) !== Promise.prototype) return;
  const descriptors = Object.getOwnPropertyDescriptors(value);
  if (Object.hasOwn(descriptors, 'then') || Object.hasOwn(descriptors, 'constructor')
    || Reflect.ownKeys(descriptors).some(key => !Object.hasOwn(Reflect.get(descriptors, key) as object, 'value'))) return;
  try { void Promise.prototype.then.call(value, undefined, () => undefined); } catch { /* never authorization */ }
}
const temporary = (): LiveAuthority => Object.freeze({ kind: 'denied', reason: 'TEMPORARILY_UNAVAILABLE' });
const revoked = (): LiveAuthority => Object.freeze({ kind: 'denied', reason: 'ROUTE_REVOKED' });
const notStarted = (code: NotStartedCode): LiveChoiceResult => Object.freeze({ kind: 'NOT_STARTED', code });
const UUID = /^[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}$/;
const nativeAborted = Object.getOwnPropertyDescriptor(AbortSignal.prototype, 'aborted')!.get!;
const aborted = (signal: AbortSignal | null): boolean => signal !== null && Reflect.apply(nativeAborted, signal, []) === true;
/** Private per-host namespace, no per-request table. A taken row from another host cannot pass its first ACK write. */
function deliveryForRequest(namespace: Buffer, requestId: string): string {
  const id = createHmac('sha256', namespace).update('live-delivery-v1\0').update(requestId, 'utf8').digest().subarray(0, 16);
  id[6] = (id[6]! & 15) | 0x80; id[8] = (id[8]! & 63) | 0x80;
  const hex = id.toString('hex');
  return `${hex.slice(0, 8)}-${hex.slice(8, 12)}-${hex.slice(12, 16)}-${hex.slice(16, 20)}-${hex.slice(20)}`;
}
function requestIdentifier(id: unknown): id is string {
  return typeof id === 'string' && id.trim() !== '' && id.length <= 128 && Buffer.byteLength(id, 'utf8') <= 128
    && Buffer.from(id, 'utf8').toString('utf8') === id && !/[\u0000-\u001f\u007f-\u009f]/u.test(id);
}
/** Inspect only closed own data; never use a returned thenable/accessor as delivery evidence. */
function deliveryFact(value: unknown, binding: LiveBinding, operationId: string, receiptOnly = false): LiveOfferResult | null {
  try {
    const kind = ownValue(value, 'kind');
    if (kind === 'NOT_SENT' && !receiptOnly) {
      const r = record(value, ['kind', 'code']);
      if (!['INVALID_INPUT', 'NOT_CONNECTED', 'BUSY', 'CAPACITY', 'AUTHORITY_DENIED', 'UNAVAILABLE', 'CLOSED'].includes(r.code as string)) return null;
      return Object.freeze({ kind, code: r.code as Extract<LiveOfferResult, { kind: 'NOT_SENT' }>['code'] });
    }
    if (kind !== 'UNKNOWN' && kind !== 'CLIENT_REPORTED_RECEIVED' && (receiptOnly || kind !== 'CONFLICT')) return null;
    const r = record(value, ['kind', 'serverEpoch', 'roomEpoch', 'operationId']);
    if (r.serverEpoch !== binding.serverEpoch || r.roomEpoch !== binding.roomEpoch || r.operationId !== operationId) return null;
    return Object.freeze({ kind, serverEpoch: binding.serverEpoch, roomEpoch: binding.roomEpoch, operationId });
  } catch { observeDenied(value); return null; }
}

const PRIVATE_NOTE_LIFETIME_MS = 60_000, PRIVATE_NOTE_SOURCE_LIMIT = 8;
type PrivateNoteSource = NonNullable<PublishedMemoryCycleContext['expression']>;
type PrivateNoteSlot = Readonly<{ handle: PrivateThinkNote; text: string; digest: string; validUntil: number;
  fence: number; sources: readonly PrivateNoteSource[] }>;
type PrivateNoteUse = Readonly<{ maxNoteBytes: number; previousText: string | null; previousDigest: string | null;
  validUntil: number; sources: readonly PrivateNoteSource[] }>;
type BodyUse = { readonly capture: Extract<BodyChoiceCapture, { status: 'available' }>; valid: boolean };
type RateUse = { readonly capture: Extract<BodyChoiceCapture, { status: 'available' }>;
  readonly projection: Extract<SpeechRateProjection, { status: 'available' }>; active: boolean; issued: boolean };
const nativeBodyRead = readCognitiveModulationBodySnapshot, bodyOwnerPrototype = BodyStateOwner.prototype;
const bodyChannelKeys = ['id', 'unit', 'calibrationVersion', 'low', 'high', 'fastTauMs', 'slowTauMs', 'maxAgeMs'] as const;

type Cycle = {
  readonly id: string; readonly mode: LiveChoiceMode; readonly fence: number; readonly controller: AbortController;
  readonly seven: boolean; readonly image:boolean; deadline: number | null; physicalDeadline: number; inboxTime: (() => boolean) | null;
  signal: AbortSignal | null; accepted: boolean; failure: UnknownCode | 'DURABLE_WRITE_FAILED' | null;
  input: LiveChoiceInput | null; inbox: LiveChoiceInboxSelection | null; inputTaken: boolean; takeWindow: boolean; publishWindow: boolean;
  sendEntered: boolean; reserveSucceeded: boolean; sendAdmitted: boolean;
  context: PublishedMemoryCycleContext | null; privateNote: PrivateNoteUse | null;
  bodyRequested?: boolean; body?: BodyUse;
  rate?: RateUse;
  readonly cognitive?: boolean; prepared?: CognitivePreparedCycle; perception?: NativePerceptualSnapshot;
  parent?: PerceptualContinuation;
  receipt: ReturnType<typeof captureAnchoredReceiptUse> | null;
  claimed: boolean; terminalCompleted: boolean; retainTaken: boolean; unknownAttempted: boolean;
};

type PerceptualContinuation = Readonly<{ parentId: string; selection: WorkingStateSelection;
  context: PublishedMemoryCycleContext; source: CognitivePreparedCycle['source']; body: BodyUse | null;
  fence: number; mode: LiveChoiceMode; deadline: number; physicalDeadline: number; controller: AbortController }
  & ({ kind: 'READ'; readActionId: string } | { kind: 'THINK'; snapshot: NativePerceptualSnapshot; note: PrivateThinkNote })>;

export function createLiveChoiceHost(config: LiveChoiceHostConfig): LiveChoiceHost {
  // Anchored-only result branches are unreachable without the private lifecycle composition.
  return createHost(config, null, null) as LiveChoiceHost;
}

/** Internal composition seam. Only the published-memory root supplies these fixed local callbacks.
 * The legacy factory still accepts exactly its original closed config and has no selection parameter. */
export type PublishedMemoryCycleContext = Readonly<{
  memory: PublishedMemoryContext; allowInput: boolean; allowOutput: boolean; validateCurrent(): boolean;
  expression?: Readonly<{ refs: readonly Readonly<SourceRef>[]; noteBinding?: string; noteExpression?: boolean;
    current(): boolean; timeCurrent(): boolean }>;
  recall?: Readonly<{ query: RecallQuery; execute(): readonly Readonly<SourceRef>[];
    complete(refs: readonly Readonly<SourceRef>[]): RecallCandidates }>;
  cognitive?: CognitiveNativeSources;
}>;
export type PublishedMemoryChoiceEngine = Omit<LiveChoiceHost, 'consider'> & Readonly<{
  consider(selection: WorkingStateSelection): Promise<LiveChoiceResult>;
  /** Callback-free commit used only by the original memory composition while idle. */
  advanceReceiptGeneration(): AnchoredReceiptEpisode | null;
  /** Native composition only; clears the one idle slot without discarding an accepted attempt's proof. */
  retirePrivateNote(): void;
}>;
export function createLiveChoiceHostWithPublishedMemory(config: LiveChoiceHostConfig,
  capture: (selection: WorkingStateSelection) => PublishedMemoryCycleContext): PublishedMemoryChoiceEngine {
  if (typeof capture !== 'function' || isProxy(capture)) invalid();
  return createHost(config, capture, null) as PublishedMemoryChoiceEngine;
}

/** Internal lifecycle seam, supplied only by the anchored published-memory root. No hook is
 * added to either legacy public config. The raw generate/witness path is unchanged. */
export type AnchoredChoiceLifecycle = Readonly<{
  claim(requestId: string, intent: Readonly<{ mode: LiveChoiceMode; binding: LiveBinding; memory: PublishedMemoryContext;
    previousReceipt?: string; protocol?: ChoiceProtocol; recall?: RecallQuery;
    bodyObservation?: string; bodyRate?: BodyRatePolicy;
    cognitive?: Readonly<{ deferInput: boolean; perceptionDigest?: string; parentId?: string }>;
    privateNote?: Readonly<{ maxNoteBytes: number; previousDigest: string | null }>; image?: Readonly<{requestDigest:string}> }>): void;
  completeNoOutput(requestId: string): void;
  unknown(requestId: string): void;
}>;
export type AnchoredMemoryChoiceEngine = Omit<PublishedMemoryChoiceEngine, 'consider' | 'snapshot'> & Readonly<{
  consider(request: AnchoredLiveChoiceRequest): Promise<AnchoredLiveChoiceResult>;
  snapshot(): AnchoredLiveChoiceSnapshot;
  receiptEpisode: AnchoredReceiptEpisode | null;
}>;
/** Private to the anchored composition. undefined = no proven claim, null = no delivery ID issued. */
export type AnchoredReceiptEpisode = Readonly<{
  current(): boolean;
  snapshot(): AnchoredLiveChoiceSnapshot | AnchoredLiveDeliverySnapshot;
  deliveryFor(requestId: string): string | null | undefined;
  lastOffer(): LiveOfferResult | null;
  lastClientAck(): boolean;
}>;
type Capture = (selection: WorkingStateSelection, receiptContext?: AnchoredLiveChoiceReceiptContext,
  protocol?: ChoiceProtocol, recall?: RecallQuery, bodyRequested?: boolean) => PublishedMemoryCycleContext;
export type AnchoredDeliveryLifecycle = Readonly<{
  ready(requestId: string, deliveryId: string): void;
  taken(requestId: string, deliveryId: string): void;
  acknowledge(requestId: string, deliveryId: string): void;
  requestReceipt(requestId: string): SafetyReceipt;
}>;
export type AnchoredMemoryDeliveryEngine = Omit<AnchoredMemoryChoiceEngine, 'consider' | 'snapshot'> & BodyControlHostMethods & Readonly<{
  consider(request: AnchoredLiveChoiceRequest): Promise<AnchoredLiveDeliveryResult>;
  considerObserved(request: AnchoredLiveChoiceRequest): Promise<ConsiderHostReturnObservation>;
  wakeOnce(request: WakeOpportunityRequest): Promise<WakeOpportunityResult>;
  considerSeven(request: AnchoredLiveChoiceRequest): Promise<SevenCycleResult>;
  considerCognitive(request: CognitiveCycleRequest): Promise<CognitiveCycleResult>;
  considerSevenWithPrivateNote(request: PrivateNoteChoiceRequest): Promise<PrivateNoteCycleResult>;
  considerSevenWithBody(request: BodyChoiceRequest): Promise<SevenCycleResult>;
  /** Internal explicit entry, bound privately to the launcher's synthetic bridge. */
  considerSevenForExpression(request: AnchoredLiveChoiceRequest): Promise<NativeExpressionResult>;
  considerSevenForBodyRateExpression(request: BodyChoiceRequest): Promise<NativeBodyRateExpressionResult>;
  /** Internal capture at the same logical return, without waiting for physical settlement. */
  considerSevenObserved(request: AnchoredLiveChoiceRequest): Promise<SevenHostReturnObservation>;
  /** Internal bridge state for the composition's own preflight BUSY return; no issuance capability. */
  sevenObservationState(): Readonly<{ run: Readonly<RunTicket>; routeGeneration: SevenObservationRouteGeneration;
    callsConsumed: number | null; physicalPending: boolean | null }>;
  imageOnce(request:AnchoredImageOnceRequest):Promise<StaticImagePerceptionResult>;
  /** Internal composition guard; omitted from the published host facade. */
  fenceImageControlReentry():void;
  /** Internal final native check after the composition's new-run Store checks. */
  bodyHandoffCurrent(): boolean;
  reconcileReceipt(requestId: string): AnchoredLiveReceiptResult;
  snapshot(): AnchoredLiveDeliverySnapshot;
}>;
/** Original owner closures only; never accepted through a public request or legacy config. */
export type AnchoredImageCycleContext = Readonly<{
  context:PublishedMemoryCycleContext;
  head():string; refreshWindow():void; wall():number;
  current():boolean; timeCurrent(wall:number):boolean;
  create(permit:RawOperationPermit,timeoutMs:number,hooks:AnchoredImageHooks):StaticImagePerceptionOperation;
  close():void;
}>;
export type AnchoredImageComposition = Readonly<{
  capture(request:AnchoredImageOnceRequest,external:<T>(operation:()=>T)=>T):AnchoredImageCycleContext;
}>;
export function createLiveChoiceHostWithAnchoredMemory(config: LiveChoiceHostConfig,
  capture: Capture,
  lifecycle: AnchoredChoiceLifecycle): AnchoredMemoryChoiceEngine {
  if (typeof capture !== 'function' || isProxy(capture)) invalid();
  const d = record(lifecycle, ['claim', 'completeNoOutput', 'unknown']);
  for (const key of ['claim', 'completeNoOutput', 'unknown'])
    if (typeof d[key] !== 'function' || isProxy(d[key])) invalid();
  const bound: AnchoredChoiceLifecycle = Object.freeze({ claim: d.claim as AnchoredChoiceLifecycle['claim'],
    completeNoOutput: d.completeNoOutput as AnchoredChoiceLifecycle['completeNoOutput'], unknown: d.unknown as AnchoredChoiceLifecycle['unknown'] });
  return createHost(config, capture, bound) as AnchoredMemoryChoiceEngine;
}

/** Separate internal entry: the old factories neither accept these hooks nor expose reconciliation. */
export function createLiveChoiceHostWithAnchoredDelivery(config: LiveChoiceHostConfig,
  capture: Capture,
  lifecycle: AnchoredChoiceLifecycle, delivery: AnchoredDeliveryLifecycle, nativeRecall = false,
  image:AnchoredImageComposition|null=null, bodyChoice: BodyChoiceContextConfig | null = null,
  bodyRate: BodyRatePolicy | null = null, cognitive: CognitiveNativeComposition | null = null): AnchoredMemoryDeliveryEngine {
  if (typeof capture !== 'function' || isProxy(capture)) invalid();
  const l = record(lifecycle, ['claim', 'completeNoOutput', 'unknown']);
  const d = record(delivery, ['ready', 'taken', 'acknowledge', 'requestReceipt']);
  for (const value of [...Object.values(l), ...Object.values(d)])
    if (typeof value !== 'function' || isProxy(value)) invalid();
  return createHost(config, capture, Object.freeze(l) as AnchoredChoiceLifecycle,
    Object.freeze(d) as AnchoredDeliveryLifecycle, nativeRecall, image, bodyChoice, bodyRate, cognitive) as AnchoredMemoryDeliveryEngine;
}

type BodyHealth = { fenced: boolean; highWater: number | null; sequence: number | null; asOf: number | null };
type BodyHeldForRun = Readonly<{
  successor: RunTicket; engine: CoreBodyControlSource; source: BodyChoiceContextSource;
  owner: BodyStateOwner; clock: () => number; peek: () => number; health: BodyHealth;
  expected: BodyChoiceContextConfig['expected']; channel: BodyChoiceContextConfig['channel'];
  definition: unknown; send: NonNullable<CognitiveCycleRuntime['bodyControl']>['send'];
  perception: NonNullable<CognitiveCycleRuntime['perception']>;
  mode: 'NORMAL_SLEEP'; sequence: number; link: NativePerceptualLink | null;
}>;
// Only this native Host can issue a handle. Deleting the entry is the one-use claim;
// the original engine and shared physical monitor move together, never copied numbers.
const bodyRunHandoffs = new WeakMap<object, BodyHeldForRun>();
const bodyRunKeys = ['id', 'generation', 'consentRevision', 'runtimeEpoch', 'artifactId'] as const;
const bodyDefinition = (setup: NonNullable<CognitiveCycleRuntime['bodyControl']>) => ({
  inputs: setup.inputs, profile: setup.profile, numerics: setup.numerics, linkBody: setup.linkBody,
  startAtFirstSample: setup.startAtFirstSample,
});
function createHost(config: LiveChoiceHostConfig,
  capture: Capture | null,
  lifecycle: AnchoredChoiceLifecycle | null, deliveryLifecycle: AnchoredDeliveryLifecycle | null = null, nativeRecall = false,
  image:AnchoredImageComposition|null=null, bodyChoice: BodyChoiceContextConfig | null = null,
  bodyRate: BodyRatePolicy | null = null, cognitive: CognitiveNativeComposition | null = null) {
  const c = record(config, ['service', 'run', 'routeLease', 'readCurrent', 'raw', 'resources', 'memory', 'timeoutMs'], ['clock']);
  const decoded = decodeLiveBind({ run: c.run, routeLease: c.routeLease, readCurrent: c.readCurrent });
  if (decoded === null) invalid();
  const bodyControlSetup = cognitive?.runtime.bodyControl ?? null;
  const handoff = bodyControlSetup?.handoff;
  const adopted = handoff === undefined ? null : bodyRunHandoffs.get(handoff);
  if (handoff !== undefined) {
    if (adopted === undefined) invalid();
    bodyRunHandoffs.delete(handoff); // Burn before callbacks; a later construction failure cannot retry it.
    if (bodyRunKeys.some(key => adopted!.successor[key] !== decoded.run[key])) invalid();
  }
  const service = record(c.service, ['handler', 'owner']);
  ownFunction(c.service, 'handler');
  const owner = service.owner, bind = ownFunction(owner, 'bindLive');
  const raw = c.raw as RawTextPort, generate = ownFunction(raw, 'generate');
  const memory = c.memory as LinuxMemoryAdmission, memoryCheck = ownFunction(memory, 'check');
  ownFunction(memory, 'snapshot'); ownFunction(memory, 'close');
  nativeInstance(c.resources, InteractionResources.prototype);
  const calls = ownValue(c.resources, 'calls') as RawOperationPermit;
  const transport = ownValue(c.resources, 'transport') as RawOperationPermit;
  const neural = ownValue(c.resources, 'neural') as RawOperationPermit;
  const budget = ownValue(c.resources, 'budget') as RequestBudget;
  for (const permit of [calls, transport, neural]) nativeInstance(permit, RawOperationPermit.prototype);
  nativeInstance(budget, RequestBudget.prototype);
  const activeGetter = Object.getOwnPropertyDescriptor(RawOperationPermit.prototype, 'active')!.get!;
  const permitVersion = Object.getOwnPropertyDescriptor(RawOperationPermit.prototype, 'observationVersion')!.get!;
  const usageGetter = Object.getOwnPropertyDescriptor(RequestBudget.prototype, 'usage')!.get!;
  const active = (permit: RawOperationPermit): boolean => Reflect.apply(activeGetter, permit, []) as boolean;
  const usage = (): number => (Reflect.apply(usageGetter, budget, []) as RequestBudget['usage']).total;
  let duration: number;
  try { duration = validateTimeout(c.timeoutMs as number); active(calls); active(transport); active(neural); usage(); }
  catch { invalid(); }
  const clock = c.clock === undefined ? processClock : c.clock;
  if (typeof clock !== 'function' || isProxy(clock)) invalid();
  const clockPeek = passiveTimeReader(clock as () => number);
  // Only the explicit Body entry uses this source. Construction samples neither clock nor owner.
  const bodyConfig = bodyChoice === null ? null : record(bodyChoice, ['purpose', 'owner', 'expected', 'channel', 'clock']);
  const bodyClock = bodyConfig?.clock;
  if (bodyConfig !== null && (typeof bodyClock !== 'function' || isProxy(bodyClock) || bodyClock === systemWall)) invalid();
  const bodyPeek = bodyConfig === null ? null : passiveTimeReader(bodyClock as () => number);
  if (bodyConfig !== null && bodyPeek === null) invalid();
  const bodyOwner = bodyConfig?.owner as BodyStateOwner | undefined;
  const bodyHealth: BodyHealth = adopted?.health ?? { fenced: false, highWater: null, sequence: null, asOf: null };
  const bodyTime = (value: unknown): value is number => {
    if (typeof value !== 'number' || !Number.isFinite(value) || value < 0 || value > Number.MAX_SAFE_INTEGER
      || (bodyHealth.highWater !== null && value < bodyHealth.highWater)) { bodyHealth.fenced = true; return false; }
    bodyHealth.highWater = value; return !bodyHealth.fenced;
  };
  const checkedBodySource = bodyConfig === null ? null : createBodyChoiceContext({ ...bodyConfig,
    clock: () => {
      let value: unknown;
      try { value = Reflect.apply(bodyClock as () => number, undefined, []); }
      catch (error) { bodyHealth.fenced = true; throw error; }
      if (!bodyTime(value)) invalid();
      return value;
    },
  } as BodyChoiceContextConfig);
  // The source constructor has checked these own-data records without callbacks.
  // Pin the same binding/channel before any service callback can mutate the caller's config.
  if (bodyConfig !== null && bodyControlSetup !== null) {
    bodyConfig.expected = Object.freeze({ ...(bodyConfig.expected as BodyChoiceContextConfig['expected']) });
    bodyConfig.channel = Object.freeze({ ...(bodyConfig.channel as BodyChoiceContextConfig['channel']) });
  }
  const bodySource = adopted?.source ?? checkedBodySource;
  const ratePolicy = bodyRate === null ? null : (() => {
    if (bodyConfig === null || bodyPeek === null || deliveryLifecycle === null) invalid();
    const policy = record(bodyRate, ['profiles', 'bands']);
    const list = (value: unknown, maximum: number): unknown[] => {
      if (value === null || typeof value !== 'object' || isProxy(value) || !Array.isArray(value)
        || Object.getPrototypeOf(value) !== Array.prototype || value.length < 1 || value.length > maximum
        || Reflect.ownKeys(value).length !== value.length + 1) invalid();
      return Array.from({ length: value.length }, (_, index) => {
        const d = Object.getOwnPropertyDescriptor(value, String(index));
        if (!d || !Object.hasOwn(d, 'value') || !d.enumerable) invalid();
        return d.value as unknown;
      });
    };
    const keys = ['cognitiveBundleId','voiceBackendId','backendVersion','voiceProfileId','voiceTokenId',
      'voiceRevision','locale','rate','volume','style','deviceTokenId','transportProfileId'] as const;
    const profiles = list(policy.profiles, 21).map(value => {
      const profile = validateSpeechProfile(record(value, keys));
      return Object.freeze({ ...profile, rate: profile.rate === 0 ? 0 : profile.rate });
    });
    if (new Set(profiles.map(p => p.rate)).size !== profiles.length
      || profiles.some(p => keys.some(key => key !== 'rate' && p[key] !== profiles[0]![key]))) invalid();
    profiles.sort((a, b) => a.rate - b.rate);
    let last = -Infinity;
    const bands = list(policy.bands, 16).map(value => {
      const band = record(value, ['upTo', 'maxRate']), upTo = band.upTo, maxRate = band.maxRate;
      if (typeof upTo !== 'number' || !Number.isFinite(upTo) || upTo <= last
        || typeof maxRate !== 'number' || !Number.isInteger(maxRate) || maxRate < -10 || maxRate > 10) invalid();
      last = upTo;
      return Object.freeze({ upTo, maxRate: maxRate === 0 ? 0 : maxRate });
    });
    const channel = record(bodyConfig.channel, bodyChannelKeys);
    if (typeof channel.high !== 'number' || last < channel.high) invalid();
    return Object.freeze({ profiles: Object.freeze(profiles), bands: Object.freeze(bands) });
  })();
  const root = c.readCurrent as LiveChoiceHostConfig['readCurrent'];
  let state: LiveChoiceSnapshot['state'] = 'AWAY', fence = 0, callbackDepth = 0, portDepth = 0, reconciling = false;
  let highWater: number | null = null, current: Cycle | null = null, lastCycle: EngineCycleMetadata | null = null;
  let privateNoteSlot: PrivateNoteSlot | null = null;
  let selfRead: Readonly<{ summary: CognitiveSelfSummary; fence: number; current(): boolean }> | null = null;
  let readingSelf = false;
  if (bodyControlSetup !== null && (bodyConfig === null || bodySource === null || deliveryLifecycle === null
    || cognitive?.runtime.perception == null || bodyControlSetup.linkBody.deviceId !== (bodyConfig.expected as BodyChoiceContextConfig['expected']).deviceId)) invalid();
  if (adopted && (bodyControlSetup === null || bodyConfig === null || cognitive?.runtime.perception == null
    || bodyOwner !== adopted.owner || bodyClock !== adopted.clock || bodyPeek !== adopted.peek
    || !isDeepStrictEqual(bodyConfig.expected, adopted.expected) || !isDeepStrictEqual(bodyConfig.channel, adopted.channel)
    || !isDeepStrictEqual(bodyDefinition(bodyControlSetup), adopted.definition) || bodyControlSetup.send !== adopted.send
    || (['capture', 'commit', 'waitRead', 'waitSay', 'appendSay', 'prepareSay', 'dropPreparedSay'] as const).some(key => cognitive!.runtime.perception![key] !== adopted.perception[key]))) invalid();
  const bodyControl = bodyControlSetup === null ? null : adopted?.engine ?? createCoreBodyControl({
    inputs: bodyControlSetup.inputs, profile: bodyControlSetup.profile, initialState: bodyControlSetup.initialState!,
    numerics: bodyControlSetup.numerics, owner: bodyOwner!, expected: bodyConfig!.expected as BodyChoiceContextConfig['expected'],
    ...(bodyControlSetup.startAtFirstSample === true ? { startAtFirstSample: true as const } : {}) });
  let bodyMode: BodyMode = adopted?.mode ?? 'AWAKE_IDLE', bodyControlSequence = adopted?.sequence ?? 0;
  let lastBodyLink: NativePerceptualLink | null = adopted?.link ?? null;
  let bodyDetached = false;
  let perceptualWaiting: PerceptualContinuation | null = null;
  let port: LivePort | null = null, binding: LiveBinding, bindingKey: string, ready = false;
  let portCurrent: (() => boolean) | null = null;
  let capturePortCurrent: (() => () => boolean) | null = null;
  let timedOffer: ReturnType<typeof bindLivePortForHost>['timedOffer'] = null;
  let retainedOutput: ((id: string, text: string) => (() => boolean) | null) | null = null;
  let portControl: ((action: 'close' | 'fence') => void) | null = null;
  const deliveryNamespace = deliveryLifecycle === null ? null : randomBytes(32);
  let originalOffer: (...args: never[]) => unknown, originalReceipt: (...args: never[]) => unknown;
  const isClosed = (): boolean => state === 'CLOSED';

  const external = <T>(operation: () => T): T => {
    callbackDepth++;
    try { return operation(); } finally { callbackDepth--; }
  };
  const discard = (cycle: Cycle): void => {
    if (cycle.body) cycle.body.valid = false;
    if (cycle.rate && !cycle.rate.issued) cycle.rate.active = false;
    cycle.input = null; cycle.inbox = null; cycle.context = null; cycle.receipt = null; cycle.privateNote = null; cycle.takeWindow = false; cycle.publishWindow = false;
  };
  const failCycle = (cycle: Cycle, code: UnknownCode): void => {
    if (cycle.rate) cycle.rate.active = false;
    cycle.failure ??= code; discard(cycle);
    if (current === cycle && !aborted(cycle.controller.signal)) external(() => cycle.controller.abort());
  };
  const reentry = (): void => {
    privateNoteSlot = null;
    cognitive?.runtime.clear();
    fence++; portControl?.('fence');
    if (current !== null) failCycle(current, 'FENCED');
    if (perceptualWaiting) external(() => perceptualWaiting!.controller.abort());
  };
  const close = (): void => {
    privateNoteSlot = null;
    cognitive?.runtime.dispose();
    if (state === 'CLOSED') { if (reconciling) fence++; return; }
    state = 'CLOSED'; fence++;
    if (perceptualWaiting) external(() => perceptualWaiting!.controller.abort());
    if (current !== null) failCycle(current, 'CLOSED');
    try { portControl?.('close'); } catch { /* only the owned binding; never close shared dependencies */ }
  };
  const localCurrent = (cycle: Cycle): boolean => current === cycle && cycle.fence === fence
    && cycle.failure === null && state === cycle.mode && !aborted(cycle.controller.signal) && !aborted(cycle.signal);
  // This is the sole Body closure admitted to the private native OUTPUT tail. No caller callbacks,
  // Store I/O, clock sampling, abort listeners or capability lookup occur here, including on failure.
  const bodySourceTime = (use: BodyUse): boolean => {
    const deny = (): false => { if (use) use.valid = false; return false; };
    if (!use.valid || bodyHealth.fenced || bodyPeek === null
      || Object.getPrototypeOf(bodyOwner) !== bodyOwnerPrototype) return deny();
    try {
      const read = nativeBodyRead(bodyOwner), at = bodyPeek();
      if (!bodyTime(at) || read.status !== 'available') return deny();
      const snapshot = read.snapshot, source = snapshot.source, original = use.capture.observation;
      const expected = original.binding;
      if (snapshot.status !== 'ACTIVE' || source === null || snapshot.ownerEpoch !== expected.ownerEpoch
        || snapshot.deviceId !== expected.deviceId || snapshot.clockDomain !== expected.clockDomain
        || source.sourceId !== expected.sourceId || source.bootId !== expected.bootId || source.epoch !== expected.sourceEpoch
        || snapshot.sequence === null || snapshot.sequence < original.sequence || snapshot.asOfMonotonicMs < original.asOfMonotonicMs
        || (bodyHealth.sequence !== null && snapshot.sequence < bodyHealth.sequence) || (bodyHealth.asOf !== null && snapshot.asOfMonotonicMs < bodyHealth.asOf)) return deny();
      bodyHealth.sequence = snapshot.sequence; bodyHealth.asOf = snapshot.asOfMonotonicMs;
      const matches = snapshot.channels.filter(reading => reading.channel.id === original.channel.id);
      if (matches.length !== 1) return deny();
      const reading = matches[0]!;
      if (bodyChannelKeys.some(key => reading.channel[key] !== original.channel[key]) || reading.validity !== 'VALID_AT_AS_OF'
        || at < original.capturedAtMonotonicMs || at < snapshot.asOfMonotonicMs || at < reading.observedAtMs || at < reading.receivedAtMs
        || at >= original.expiresAtMs || at >= reading.expiresAtMs) return deny();
      return true;
    } catch { return deny(); }
  };
  const bodyTail = (cycle: Cycle, use = cycle.body): boolean => {
    if (!cycle.bodyRequested) return true;
    if (!use || cycle.body !== use || !localCurrent(cycle)) { if (use) use.valid = false; return false; }
    return bodySourceTime(use) && localCurrent(cycle);
  };
  const bodyCurrent = (cycle: Cycle): boolean => {
    if (!cycle.bodyRequested || (!cycle.accepted && cycle.body === undefined)) return localCurrent(cycle);
    const use = cycle.body;
    let valid = false;
    try { valid = use !== undefined && use.valid && !bodyHealth.fenced && external(() => use.capture.current()); }
    catch { /* A failed ordinary source read cannot become a successful terminal read. */ }
    if (valid !== true || !localCurrent(cycle)) {
      if (use) use.valid = false;
      failCycle(cycle, 'CURRENTNESS'); return false;
    }
    return true;
  };
  // Both operations below are native RAM/passive-time only. They neither advance Body nor grant an effect.
  const projectRate = (use: BodyUse['capture'], desiredRate: number): SpeechRateProjection | null => {
    if (!ratePolicy || bodyPeek === null || Object.getPrototypeOf(bodyOwner) !== bodyOwnerPrototype) return null;
    const at = bodyPeek();
    if (!bodyTime(at)) return null;
    const channel = use.observation.channel;
    return projectSpeechRate(bodyOwner, { desiredRate, profiles: ratePolicy.profiles,
      expected: use.observation.binding, nowMs: at,
      policy: { channel: { id: channel.id, unit: channel.unit, calibrationVersion: channel.calibrationVersion,
        low: channel.low, high: channel.high }, bands: ratePolicy.bands } });
  };
  const rateTail = (use: RateUse): boolean => {
    const deny = (): false => { use.active = false; return false; };
    if (!use.active || bodyHealth.fenced || bodyPeek === null || Object.getPrototypeOf(bodyOwner) !== bodyOwnerPrototype) return deny();
    try {
      const read = nativeBodyRead(bodyOwner), at = bodyPeek(), original = use.capture.observation, chosen = use.projection.provenance;
      if (!bodyTime(at) || read.status !== 'available') return deny();
      const snapshot = read.snapshot, expected = original.binding, source = snapshot.source;
      if (snapshot.status !== 'ACTIVE' || !source || snapshot.ownerEpoch !== expected.ownerEpoch
        || snapshot.deviceId !== expected.deviceId || snapshot.clockDomain !== expected.clockDomain
        || source.sourceId !== expected.sourceId || source.bootId !== expected.bootId || source.epoch !== expected.sourceEpoch
        || snapshot.sequence === null || snapshot.sequence < original.sequence || snapshot.sequence < chosen.sequence
        || snapshot.asOfMonotonicMs < original.asOfMonotonicMs || snapshot.asOfMonotonicMs < chosen.asOfMonotonicMs
        || (bodyHealth.sequence !== null && snapshot.sequence < bodyHealth.sequence) || (bodyHealth.asOf !== null && snapshot.asOfMonotonicMs < bodyHealth.asOf)) return deny();
      bodyHealth.sequence = snapshot.sequence; bodyHealth.asOf = snapshot.asOfMonotonicMs;
      const matches = snapshot.channels.filter(r => r.channel.id === original.channel.id);
      if (matches.length !== 1) return deny();
      const reading = matches[0]!;
      if (bodyChannelKeys.some(key => reading.channel[key] !== original.channel[key]) || reading.validity !== 'VALID_AT_AS_OF'
        || reading.outOfRange !== false || at < original.capturedAtMonotonicMs || at < chosen.evaluatedAtMonotonicMs
        || at < snapshot.asOfMonotonicMs || at < reading.observedAtMs || at < reading.receivedAtMs
        || at >= original.expiresAtMs || at >= chosen.expiresAtMs || at >= reading.expiresAtMs) return deny();
      // A higher ceiling never upgrades this profile. A lower ceiling cannot silently replace it.
      const currentRate = projectRate(use.capture, use.projection.profile.rate);
      if (currentRate?.status !== 'available' || currentRate.provenance.evaluatedAtMonotonicMs >= original.expiresAtMs
        || currentRate.provenance.evaluatedAtMonotonicMs >= chosen.expiresAtMs
        || canonicalSpeech(currentRate.profile) !== canonicalSpeech(use.projection.profile)) return deny();
      return use.active && !bodyHealth.fenced;
    } catch { return deny(); }
  };
  const now = (): number | null => {
    let value: unknown;
    try { value = external(() => Reflect.apply(clock, undefined, [])); } catch { close(); return null; }
    if (typeof value !== 'number' || !Number.isFinite(value) || value < 0 || value > Number.MAX_SAFE_INTEGER
      || (highWater !== null && value < highWater)) { close(); return null; }
    highWater = value; return value;
  };
  const privateNoteTimeCurrent = (cycle: Cycle): boolean => {
    const use = cycle.privateNote;
    if (use === null) return true;
    try {
      const at = clockPeek?.();
      return localCurrent(cycle) && (cycle.cognitive || (cycle.input === null && cycle.inbox === null && cycle.receipt === null))
        && at !== undefined && at >= highWater! && at < use.validUntil
        && use.sources.every(source => source.timeCurrent()) && localCurrent(cycle);
    } catch { return false; }
  };
  const timely = (cycle: Cycle): boolean => {
    if (!localCurrent(cycle)) return false;
    const at = now();
    if (at === null || !localCurrent(cycle)) return false;
    if (cycle.deadline === null || at >= cycle.deadline) { failCycle(cycle, 'TIMEOUT'); return false; }
    return true;
  };
  const rootVerdict = (phase: LivePhase | 'DECIDE'): LiveVerdict => {
    let result: unknown;
    try { result = external(() => Reflect.apply(root, undefined, [binding, phase])); }
    catch { return 'TEMPORARY'; }
    // judgeLiveAuthority observes promises; screen them here before that observer could touch species.
    if (isPromise(result)) { observeDenied(result); return 'TEMPORARY'; }
    const verdict = judgeLiveAuthority(result, binding, bindingKey);
    if (verdict === 'PERMANENT') close();
    return verdict;
  };
  const contextCurrent = (cycle: Cycle): boolean => {
    if (cycle.inbox !== null && cycle.mode === 'PARTICIPATING') {
      let valid: unknown;
      try { valid = external(() => cycle.inbox!.validateCurrent()); } catch { valid = false; }
      if (valid !== true) { observeDenied(valid); failCycle(cycle, 'CURRENTNESS'); return false; }
      if (!localCurrent(cycle)) return false;
    }
    if (capture === null || (!cycle.accepted && cycle.context === null)) return localCurrent(cycle);
    const context = cycle.context;
    let valid: unknown;
    try {
      if (cycle.perception && external(() => cycle.perception!.current()) !== true) throw new LiveChoiceHostError('CYCLE_REFUSED');
      if (cycle.parent && external(() => cycle.parent!.source.current()) !== true) throw new LiveChoiceHostError('CYCLE_REFUSED');
      if (cycle.prepared && external(() => cycle.prepared!.current()) !== true) throw new LiveChoiceHostError('CYCLE_REFUSED');
      valid = context !== null && external(() => context.validateCurrent());
      if (valid === true && cycle.receipt) valid = external(() => cycle.receipt!.refresh());
    } catch { valid = false; }
    if (valid !== true) { observeDenied(valid); failCycle(cycle, 'CURRENTNESS'); return false; }
    if (cycle.privateNote !== null) {
      for (const source of cycle.privateNote.sources) {
        try { valid = external(() => source.current()); } catch { valid = false; }
        if (valid !== true || !localCurrent(cycle)) {
          privateNoteSlot = null; failCycle(cycle, 'CURRENTNESS'); return false;
        }
      }
      if (!privateNoteTimeCurrent(cycle)) { privateNoteSlot = null; failCycle(cycle, 'CURRENTNESS'); return false; }
    }
    if (cycle.seven) {
      const at = clockPeek!();
      if (at < highWater! || at >= cycle.deadline! || processClock() >= cycle.physicalDeadline) { failCycle(cycle, 'TIMEOUT'); return false; }
      if ((cycle.inboxTime && !cycle.inboxTime()) || (cycle.receipt && !cycle.receipt.timeCurrent())) { failCycle(cycle, 'CURRENTNESS'); return false; }
    }
    // No caller clock or other callback after the final PWS source check.
    if ((cycle.perception && !cycle.perception.timeCurrent()) || (cycle.parent && !cycle.parent.source.timeCurrent())
      || (cycle.prepared && !cycle.prepared.source.timeCurrent()) || !bodyTail(cycle)) { failCycle(cycle, 'CURRENTNESS'); return false; }
    return localCurrent(cycle);
  };
  const decideCurrent = (cycle: Cycle): boolean => {
    if (!timely(cycle) || !bodyCurrent(cycle)) return false;
    if (!affectCurrent(cycle)) return false;
    const verdict = rootVerdict('DECIDE');
    if (verdict !== 'CURRENT') { failCycle(cycle, 'CURRENTNESS'); return false; }
    return timely(cycle) && contextCurrent(cycle);
  };
  const affectCurrent = (cycle: Cycle): boolean => {
    const source = cycle.prepared?.affectSource;
    if (!source) return localCurrent(cycle);
    try { if (external(() => source.current()) === true && localCurrent(cycle)) return true; }
    catch { /* Native source failure never falls back to an unbound policy. */ }
    failCycle(cycle, 'CURRENTNESS'); return false;
  };
  const memoryCurrent = (cycle: Cycle): boolean => {
    if (!timely(cycle)) return false;
    let result: unknown;
    try { result = external(() => Reflect.apply(memoryCheck, memory, [() => decideCurrent(cycle)])); }
    catch { return false; }
    if (result !== true) { observeDenied(result); return false; }
    return timely(cycle);
  };
  const interposer = (_binding: LiveBinding, phase: LivePhase): LiveAuthority => {
    if (!ready) return temporary();
    if (state === 'CLOSED') return revoked();
    if (callbackDepth !== 0) { reentry(); return temporary(); }
    const originalFence = fence, cycle = current;
    const windowOpen = (): boolean => phase === 'TAKE_INPUT'
      ? cycle !== null && cycle.accepted && cycle.mode === 'PARTICIPATING' && cycle.takeWindow && timely(cycle)
      : phase !== 'OUTPUT' || (cycle !== null && cycle.publishWindow && cycle.sendAdmitted && timely(cycle));
    if (!windowOpen()) return temporary();
    if (phase === 'OUTPUT' && cycle !== null && (!bodyCurrent(cycle) || !affectCurrent(cycle))) return temporary();
    const verdict = rootVerdict(phase);
    if (verdict === 'PERMANENT' || isClosed()) return revoked();
    if (verdict !== 'CURRENT' || originalFence !== fence || !windowOpen()) return temporary();
    // ACK/CONNECT/INPUT are original transport facts, independent of a later memory selection.
    if ((phase === 'TAKE_INPUT' || phase === 'OUTPUT') && cycle !== null) {
      if (!contextCurrent(cycle)) return temporary();
      if (phase === 'OUTPUT' && cycle.context?.allowOutput === false) return temporary();
    }
    return Object.freeze({ kind: 'current', binding });
  };
  try {
    const bound = bindLivePortForHost(lifecycle === null ? null : c.service as ChatHttpService, interposer, () =>
      Reflect.apply(bind, owner, [{ run: decoded.run, routeLease: decoded.routeLease, readCurrent: interposer }]) as LivePort);
    port = bound.port; portCurrent = lifecycle === null ? null : bound.current; portControl = bound.control; timedOffer = bound.timedOffer;
    capturePortCurrent = lifecycle === null ? null : bound.captureCurrent;
    retainedOutput = lifecycle === null ? null : bound.retainedOutput;
    for (const key of ['binding', 'takeInput', 'offerPublicText', 'receipt', 'fence', 'close']) ownFunction(port, key);
    originalOffer = ownFunction(port, 'offerPublicText'); originalReceipt = ownFunction(port, 'receipt');
    // The service is a trusted local dependency; this original frozen binding is never caller/model supplied.
    binding = port.binding();
    const b = record(binding, ['run', 'routeLease', 'serverEpoch', 'roomEpoch', 'senderId', 'channelId']);
    for (const key of ['serverEpoch', 'roomEpoch', 'senderId', 'channelId'])
      if (typeof b[key] !== 'string' || (b[key] as string).length > 128) invalid();
    const anchor: LiveBinding = { run: decoded.run, routeLease: decoded.routeLease,
      serverEpoch: b.serverEpoch as string, roomEpoch: b.roomEpoch as string,
      senderId: b.senderId as string, channelId: b.channelId as string };
    bindingKey = liveBindingKey(anchor);
    if (!Object.isFrozen(port) || !Object.isFrozen(binding) || !Object.isFrozen(b.run)
      || judgeLiveAuthority({ kind: 'current', binding }, anchor, bindingKey) !== 'CURRENT') invalid();
    ready = true;
    if (capture !== null && rootVerdict('CONNECT') !== 'CURRENT') invalid();
  } catch { try { portControl?.('close'); } catch { /* malformed local dependency */ } throw new LiveChoiceHostError('BIND_FAILED'); }
  const live = port;
  // Paired with lastCycle only. A failed/ambiguous claim has no association, even if an ID exists on disk.
  let lastDeliveryId: string | null | undefined;
  let lastOffer: LiveOfferResult | null = null;
  let receiptGeneration = {};
  const snapshot = () => Object.freeze({ semantics: 'LIVE_CHOICE_HOST_PROTOTYPE' as const, state,
    logicalPending: current !== null || reconciling || perceptualWaiting !== null, actualPending: active(calls) || (cognitive !== null && active(neural)), callsConsumed: usage(), lastCycle,
    ...(bodyControl === null ? {} : { bodyMode: currentBodyMode() }) });
  const newReceiptEpisode = (): AnchoredReceiptEpisode | null => {
    const episodePort = cognitive === null ? portCurrent : capturePortCurrent?.() ?? null;
    if (episodePort === null) return null;
    const generation = receiptGeneration, boundFence = fence, baseline = lastCycle;
    const sameEpisode = () => generation === receiptGeneration && fence === boundFence && !isClosed() && episodePort();
    const hasCycle = () => sameEpisode() && lastCycle !== baseline;
    return Object.freeze({ current: sameEpisode,
      // The two native factories restrict their result branches, as on their public snapshots.
      snapshot: () => Object.freeze({ ...snapshot(), lastCycle: hasCycle() ? lastCycle : null }) as AnchoredLiveChoiceSnapshot | AnchoredLiveDeliverySnapshot,
      deliveryFor: (id: string) => hasCycle() && lastCycle?.cycleId === id ? lastDeliveryId : undefined,
      lastOffer: () => hasCycle() ? lastOffer : null,
      lastClientAck: () => hasCycle() && typeof lastDeliveryId === 'string' && deliveryFact(
        Reflect.apply(originalReceipt, live, [lastDeliveryId]), binding, lastDeliveryId, true)?.kind === 'CLIENT_REPORTED_RECEIVED',
    });
  };
  let receiptEpisode = newReceiptEpisode();
  const controlNotSent = (reason: string): CoreBodyControlSend => Object.freeze({ status: 'not_sent', packet: null, reason });
  function bodyLink(): NativePerceptualLink | null {
    if (bodyControl === null || bodyControlSetup === null || cognitive?.runtime.perception == null) return null;
    const link = captureNativePerceptualLink(cognitive.runtime.perception);
    if (link === null || link.bodyId !== bodyControlSetup.linkBody.bodyId || !link.current()) {
      if (lastBodyLink !== null) bodyControl.disconnect();
      return null;
    }
    if (lastBodyLink !== null && (!lastBodyLink.current() || lastBodyLink.session !== link.session
      || lastBodyLink.generation !== link.generation || lastBodyLink.bodyId !== link.bodyId)) bodyControl.disconnect();
    lastBodyLink = link;
    return link;
  }
  function currentBodyMode(): BodyMode {
    if (bodyControl !== null && bodyMode !== 'NORMAL_SLEEP' && bodyLink() !== null) {
      const speech = readNativePerceptualSpeech(cognitive!.runtime.perception!);
      // UNKNOWN is unresolved SAY work, never proof that playback stopped. No receipt is consumed here.
      if (speech !== null) bodyMode = speech === 'idle' ? 'AWAKE_IDLE' : 'AWAKE_TALKING';
    }
    return bodyMode;
  }
  function sendBodyControl(requestId: string, cycle?: Cycle, unsafe = false): CoreBodyControlSend {
    if (bodyControl === null || bodyControlSetup === null || bodySource === null || bodyPeek === null) return controlNotSent('not-configured');
    if (bodyControlSequence >= Number.MAX_SAFE_INTEGER) return controlNotSent('sequence-exhausted');
    const sequence = ++bodyControlSequence; // Consume before every attempt, including UNKNOWN or a refused transition.
    if (unsafe || callbackDepth !== 0 || portDepth !== 0 || reconciling) return controlNotSent('reentrant');
    if (state === 'CLOSED' || state === 'PAUSED') return controlNotSent(state.toLowerCase());
    const link = bodyLink();
    if (link === null) return controlNotSent('link-unavailable');
    const mode = currentBodyMode(), boundFence = fence;
    let bodyStart: number;
    try { bodyStart = external(() => Reflect.apply(bodyClock as () => number, undefined, [])) as number; }
    catch { return controlNotSent('body-clock-invalid'); }
    if (!bodyTime(bodyStart)) return controlNotSent('body-clock-invalid');
    const hostStart = now(), physicalStart = processClock();
    if (hostStart === null) return controlNotSent('host-clock-invalid');
    const hostDeadline = cycle?.deadline ?? hostStart + CORE_BODY_CONTROL_LIMITS.maxTtlMs;
    const physicalDeadline = cycle?.physicalDeadline ?? physicalStart + CORE_BODY_CONTROL_LIMITS.maxTtlMs;
    // B0 is sampled before H1/P1: the elapsed local work only shortens this budget.
    const remaining = Math.min(hostDeadline - hostStart, physicalDeadline - physicalStart, CORE_BODY_CONTROL_LIMITS.maxTtlMs);
    if (!(remaining > 0) || bodyStart + remaining > Number.MAX_SAFE_INTEGER) return controlNotSent('expired');
    const unchanged = () => fence === boundFence && currentBodyMode() === mode && bodyControlSequence === sequence
      && state !== 'CLOSED' && state !== 'PAUSED' && link.current();
    return bodyControl.send({ requestId, linkSession: link.session, generation: link.generation, sequence, mode,
      expiresAtMs: bodyStart + remaining }, {
      captureBody: () => {
        const captured = external(() => bodySource.capture());
        return captured.status !== 'available' ? captured : Object.freeze({ ...captured,
          current: () => external(() => captured.current()) });
      },
      send: (packet, validateBeforeSend) => external(() => bodyControlSetup.send(packet, validateBeforeSend)),
    }, {
      // This is the original registered Body clock's passive reader. No user code runs after the Host guard.
      clock: () => { const at = bodyPeek(); return bodyTime(at) ? at : NaN; },
      current: () => {
        if (!unchanged()) return false;
        if (cycle !== undefined ? !decideCurrent(cycle) : rootVerdict('DECIDE') !== 'CURRENT') return false;
        const at = clockPeek!();
        return at >= highWater! && at < hostDeadline && processClock() < physicalDeadline && unchanged();
      },
    });
  }
  function bodyHandoffCurrent(): boolean {
    if (!adopted) return true;
    if (state === 'CLOSED' || bodyDetached || bodyOwner !== adopted.owner) return false;
    const link = captureNativePerceptualLink(cognitive!.runtime.perception!), prior = adopted.link;
    const native = nativeBodyRead(bodyOwner), expected = adopted.expected;
    if (link === null || prior === null || !prior.current() || !link.current() || link.bodyId !== prior.bodyId
      || link.session !== prior.session || link.generation !== prior.generation || native.status !== 'available') return false;
    const snapshot = native.snapshot, source = snapshot.source;
    return snapshot.status === 'ACTIVE' && snapshot.ownerEpoch === expected.ownerEpoch && snapshot.deviceId === expected.deviceId
      && snapshot.clockDomain === expected.clockDomain && source !== null && source.sourceId === expected.sourceId
      && source.bootId === expected.bootId && source.epoch === expected.sourceEpoch
      && snapshot.channels.some(reading => isDeepStrictEqual(reading.channel, adopted.channel));
  }
  function detachBodyForRunChange(successorRun: RunTicket): BodyDetachResult {
    const refuse = (reason: Extract<BodyDetachResult, { kind: 'NOT_DETACHED' }>['reason']): BodyDetachResult =>
      Object.freeze({ kind: 'NOT_DETACHED', reason });
    if (bodyDetached) return refuse('ALREADY_DETACHED');
    if (state === 'PAUSED') return refuse('PAUSED');
    if (state === 'CLOSED') return refuse('CLOSED');
    if (bodyControl === null || bodyControlSetup === null || bodySource === null) return refuse('NOT_CONFIGURED');
    if (bodyMode !== 'NORMAL_SLEEP') return refuse('NOT_SLEEPING');
    if (callbackDepth !== 0 || portDepth !== 0 || reconciling) return refuse('REENTRANT');
    if (current !== null || perceptualWaiting !== null || physicalBusy()) return refuse('BUSY');
    let successor: RunTicket;
    try {
      const r = record(successorRun, bodyRunKeys), prior = binding.run;
      if (r.id !== prior.id || r.generation !== prior.generation || r.consentRevision !== prior.consentRevision
        || !Number.isSafeInteger(r.runtimeEpoch) || (r.runtimeEpoch as number) <= prior.runtimeEpoch
        || typeof r.artifactId !== 'string' || !r.artifactId.length || r.artifactId.length > 128 || r.artifactId.includes('\0')) return refuse('INVALID_SUCCESSOR');
      successor = Object.freeze(r) as RunTicket;
    } catch { return refuse('INVALID_SUCCESSOR'); }
    const handle = Object.freeze(Object.create(null)) as BodyRunHandoff;
    bodyRunHandoffs.set(handle, Object.freeze({ successor, engine: bodyControl, source: bodySource,
      owner: bodyOwner!, clock: bodyClock as () => number, peek: bodyPeek!, health: bodyHealth,
      expected: Object.freeze({ ...(bodyConfig!.expected as BodyChoiceContextConfig['expected']) }),
      channel: Object.freeze({ ...(bodyConfig!.channel as BodyChoiceContextConfig['channel']) }),
      definition: bodyDefinition(bodyControlSetup), send: bodyControlSetup.send, perception: cognitive!.runtime.perception!,
      mode: 'NORMAL_SLEEP', sequence: bodyControlSequence, link: lastBodyLink }));
    bodyDetached = true;
    close(); // Local fencing only: an already stale old run need not become current again.
    return Object.freeze({ kind: 'DETACHED', handoff: handle });
  }
  function enterNormalSleep(): NormalSleepResult {
    if (bodyControl === null) return Object.freeze({ kind: 'NOT_CHANGED', code: 'UNAVAILABLE', bodyControl: controlNotSent('not-configured') });
    if (state === 'CLOSED') return Object.freeze({ kind: 'NOT_CHANGED', code: 'CLOSED', bodyControl: controlNotSent('closed') });
    if (bodyMode === 'NORMAL_SLEEP') return Object.freeze({ kind: 'SLEEPING', changed: false, bodyControl: controlNotSent('unchanged') });
    const unsafe = callbackDepth !== 0 || portDepth !== 0 || reconciling;
    bodyMode = 'NORMAL_SLEEP';
    projectNativeBodyVisualSleep(cognitive!.runtime.perception, true);
    privateNoteSlot = null; cognitive!.runtime.clear();
    fence++; portControl!('fence');
    if (perceptualWaiting) external(() => perceptualWaiting!.controller.abort());
    if (current !== null) failCycle(current, 'FENCED');
    // Mode is already local truth even if transport is unsafe, unavailable or ambiguous. Never replay this UUID.
    return Object.freeze({ kind: 'SLEEPING', changed: true, bodyControl: sendBodyControl(randomUUID(), undefined, unsafe) });
  }
  function wakeFromSleep(): WakeFromSleepResult {
    const unavailable = (reason: string): WakeFromSleepResult => Object.freeze({ kind: 'UNAVAILABLE', reason, bodyControl: controlNotSent(reason) });
    if (bodyControl === null || bodySource === null || bodyControlSetup === null) return unavailable('not-configured');
    if (state === 'CLOSED' || state === 'PAUSED') return unavailable(state.toLowerCase());
    if (callbackDepth !== 0 || portDepth !== 0 || reconciling) return unavailable('reentrant');
    if (bodyMode !== 'NORMAL_SLEEP') return unavailable('already-awake');
    const wakingFence = fence, link = bodyLink();
    if (link === null) return unavailable('link-unavailable');
    let captured: BodyChoiceCapture;
    try { captured = external(() => bodySource.capture()); }
    catch { return unavailable('body-unavailable'); }
    if (captured.status !== 'available') return unavailable(captured.reason);
    const original = captured;
    try {
      if (external(() => original.current()) !== true || rootVerdict('DECIDE') !== 'CURRENT') return unavailable('body-unavailable');
      const native = nativeBodyRead(bodyOwner);
      if (native.status !== 'available' || projectBodyLoadDrive(native.snapshot, original.observation.binding, bodyControlSetup.inputs).status !== 'available'
        || !bodySourceTime({ capture: original, valid: true })) return unavailable('body-unavailable');
      if (isClosed() || (state as LiveChoiceSnapshot['state']) === 'PAUSED' || bodyMode !== 'NORMAL_SLEEP' || fence !== wakingFence || !link.current()) return unavailable('currentness');
      const speech = readNativePerceptualSpeech(cognitive!.runtime.perception!);
      if (speech === null) return unavailable('link-unavailable');
      bodyMode = speech === 'idle' ? 'AWAKE_IDLE' : 'AWAKE_TALKING';
      projectNativeBodyVisualSleep(cognitive!.runtime.perception, false);
      privateNoteSlot = null; cognitive!.runtime.clear(); fence++; portControl!('fence');
      // Waking reads actual Body only; it neither advances a missing interval nor constructs a healthy new engine.
      return Object.freeze({ kind: 'AWAKE', mode: bodyMode, body: original.observation, bodyControl: sendBodyControl(randomUUID()) });
    } catch { return unavailable('body-unavailable'); }
  }
  function advanceBodyControl(interval: Readonly<{ fromMs: number; toMs: number }>): CoreBodyControlAdvance {
    const unavailable = (reason: string): CoreBodyControlAdvance => Object.freeze({ status: 'unavailable', reason, state: null });
    if (bodyControl === null) return unavailable('not-configured');
    if (state === 'CLOSED' || state === 'PAUSED') return unavailable(state.toLowerCase());
    if (callbackDepth !== 0 || portDepth !== 0 || reconciling) return unavailable('reentrant');
    let heldInterval: Readonly<{ fromMs: number; toMs: number }>;
    try {
      const input = record(interval, ['fromMs', 'toMs']);
      if (typeof input.fromMs !== 'number' || typeof input.toMs !== 'number') return unavailable('invalid-interval');
      heldInterval = Object.freeze({ fromMs: input.fromMs, toMs: input.toMs });
    } catch { return unavailable('invalid-interval'); }
    const advancingFence = fence, link = bodyLink();
    if (link === null) return unavailable('link-unavailable');
    if (rootVerdict('DECIDE') !== 'CURRENT') return unavailable('currentness');
    let at: number;
    try { at = external(() => Reflect.apply(bodyClock as () => number, undefined, [])) as number; }
    catch { return unavailable('body-clock-invalid'); }
    if (!bodyTime(at) || heldInterval.toMs > at) return unavailable('body-clock-invalid');
    if (fence !== advancingFence || isClosed() || (state as LiveChoiceSnapshot['state']) === 'PAUSED' || !link.current()) return unavailable('currentness');
    currentBodyMode();
    // Keep ownership fixed through the complete native read and numerical update.
    return external(() => bodyControl.advanceHeld(heldInterval));
  }
  const physicalBusy = (): boolean => active(calls) || active(transport) || active(neural);
  const finalSend = (cycle: Cycle, imageGate?:()=>boolean): boolean => {
    if (cycle.sendEntered) {
      // An old raw closure must not fence a later, unrelated cycle.
      if (current === cycle) { fence++; portControl!('fence'); }
      failCycle(cycle, 'FENCED'); return false;
    }
    cycle.sendEntered = true;
    if (!decideCurrent(cycle)) return false;
    if (!memoryCurrent(cycle)) { failCycle(cycle, 'CURRENTNESS'); return false; }
    if (!timely(cycle)) return false;
    if (imageGate && !imageGate()) return false;
    try { external(() => RequestBudget.prototype.reserve.call(budget, cycle.id)); cycle.reserveSucceeded = true; }
    catch { failCycle(cycle, 'RAW_FAILURE'); return false; }
    if (imageGate ? !imageGate() : !decideCurrent(cycle)) return false;
    if (cycle.receipt !== null) {
      // The digest pin can block on SQLite. Sample the original request clock passively after
      // the pin, including for an empty grant. No caller code runs between this check and fetch.
      if (!timely(cycle)) return false;
      const deadline = cycle.deadline!, sampled = highWater!;
      try {
        if (!cycle.receipt.pinned() || !localCurrent(cycle)) { failCycle(cycle, 'CURRENTNESS'); return false; }
        const at = clockPeek!();
        if (at < sampled || at >= deadline || processClock() >= cycle.physicalDeadline) { failCycle(cycle, 'TIMEOUT'); return false; }
        if (!cycle.receipt.timeCurrent() || (cycle.inboxTime && cycle.mode === 'PARTICIPATING' && !cycle.inboxTime())) {
          failCycle(cycle, 'CURRENTNESS'); return false;
        }
      }
      catch { failCycle(cycle, 'CURRENTNESS'); return false; }
    }
    if (!privateNoteTimeCurrent(cycle)) { failCycle(cycle, 'CURRENTNESS'); return false; }
    if (cycle.prepared && !cycle.prepared.source.timeCurrent()) { failCycle(cycle, 'CURRENTNESS'); return false; }
    if (!bodyTail(cycle)) { failCycle(cycle, 'CURRENTNESS'); return false; }
    cycle.sendAdmitted = true;
    return true;
  };
  const unknown = (cycle: Cycle, fallback: UnknownCode | 'OUTPUT_DISABLED' | 'DURABLE_WRITE_FAILED' | 'DELIVERY_UNAVAILABLE'): EngineResult => Object.freeze({
    kind: 'UNKNOWN', cycleId: cycle.id, code: cycle.failure ?? fallback,
  });
  const preflightFailure = (code: NotStartedCode): LiveChoiceResult => notStarted(
    state === 'CLOSED' ? 'CLOSED' : state === 'PAUSED' ? 'PAUSED' : code);

  type CaptureState = {
    run: Readonly<RunTicket>; routeGeneration: SevenObservationRouteGeneration;
    before: number | null; rawEntered: boolean; rawPromise: Promise<string> | null;
    cycleId: string | null; publicText: string | null;
  };
  type SevenCapture = CaptureState & { kind: 'SEVEN'; returned: SevenHostReturnObservation | null };
  type ConsiderCapture = CaptureState & { kind: 'CONSIDER'; returned: ConsiderHostReturnObservation | null };
  type CognitiveDiagnosticCapture = { maxBytes: number; started: number; rawCapture: CaptureState;
    rawFinal: string | null; decision: CognitiveDecisionTrace | null; context: CognitiveDiagnosticContext | null;
    decisionDecode?: DecisionV5Diagnostic;
    publicOperationId: string | null; offer: LiveOfferResult | null;
    v2?: { root: string | null; request: string | null; call: CognitiveOpportunityV2['call']; commitEntered: boolean;
      phase: 'prepare' | 'raw' | 'decode' | 'commit' | null; phaseStart: number;
      returnedAtMs: number | null; prepare: HostMonotonicInterval | null; raw: HostMonotonicInterval | null;
      decode: HostMonotonicInterval | null; commit: HostMonotonicInterval | null;
      count: readonly HostMonotonicInterval[] | null; firstClause?: { selectedSpokenClauseAtMs: number | null; conditionalFirstReply?: {selectedAtMs:number|null;confirmedAtMs:number|null} } } };
  type CognitiveCapture = { bodyControl?: CoreBodyControlSend; value: CognitiveCycleObservation | null; diagnostic: CognitiveDiagnosticCapture | null; continuation?: PerceptualContinuation };
  const observedUsage = (): number | null => { try { return usage(); } catch { return null; } };
  const createCaptureState = (): CaptureState => ({ run: binding.run,
    routeGeneration: Object.freeze({ serverEpoch: binding.serverEpoch, roomEpoch: binding.roomEpoch,
      senderId: binding.senderId, channelId: binding.channelId, fence }),
    before: observedUsage(), rawEntered: false, rawPromise: null, cycleId: null, publicText: null });
  const createCognitiveCapture = (maxBytes: number | null, call: CognitiveOpportunityV2['call'] = 'ROOT',
    root: string | null = null, request: string | null = null): CognitiveCapture => ({ value: null,
    diagnostic: maxBytes === null ? null : {
      maxBytes, started: processClock(), rawCapture: createCaptureState(), rawFinal: null, decision: null, context: null,
      publicOperationId: null, offer: null,
      ...(cognitive?.runtime.diagnosticVersion !== 'V2' ? {} : { v2: { root, request, call, commitEntered: false,
        phase: null, phaseStart: 0, returnedAtMs: null, prepare: null, raw: null, decode: null, commit: null, count: null } }) } });
  function diagnosticPhase(observed: CognitiveDiagnosticCapture | null, next: 'prepare' | 'raw' | 'decode' | 'commit' | null): void {
    const trace = observed?.v2;
    if (trace === undefined) return;
    const at = processClock();
    if (trace.phase !== null) trace[trace.phase] = Object.freeze({ startMs: trace.phaseStart, endMs: at });
    trace.phase = next; trace.phaseStart = at;
  }
  function diagnosticV2(observed: CognitiveDiagnosticCapture, snapshot?: NativePerceptualSnapshot): Readonly<{
    opportunity?: CognitiveOpportunityV2 | null; timing?: CognitiveCallTimingV2 }> {
    const trace = observed.v2;
    if (trace === undefined) return {};
    const commit = !trace.commitEntered || trace.request === null || cognitive?.runtime.perception == null
      || (trace.firstClause !== undefined && snapshot === undefined) ? null
      : readNativePerceptualCommit(cognitive.runtime.perception, trace.request, trace.firstClause === undefined ? undefined : snapshot);
    let firstClause: CognitiveFirstClauseTiming | undefined;
    if (trace.firstClause !== undefined) {
      const promise = observed.rawCapture.rawPromise;
      const sample = promise === null ? null : readAnchoredRawTextFirstClauseTiming(raw, promise);
      const stream = sample?.requestId === trace.request ? sample : null;
      firstClause = Object.freeze({
        rawCallAtMs: stream?.rawCallAtMs ?? null, postInvokedAtMs: stream?.postInvokedAtMs ?? null,
        firstSseContentAtMs: stream?.firstSseContentAtMs ?? null, sseDoneAtMs: stream?.sseDoneAtMs ?? null,
        responseEofAtMs: stream?.responseEofAtMs ?? null,
        ...(trace.firstClause.conditionalFirstReply && {conditionalFirstReply:Object.freeze({...trace.firstClause.conditionalFirstReply})}), selectedSpokenClauseAtMs: trace.firstClause.selectedSpokenClauseAtMs,
        firstSayHandover: trace.firstClause.selectedSpokenClauseAtMs === null ? null : commit?.firstSayHandover ?? null,
      });
    }
    return { opportunity: trace.root === null || trace.request === null ? null : Object.freeze({
      root: trace.root, call: trace.call, request: trace.request, cycle: commit?.cycle ?? null, covers: commit?.covers ?? null }),
      timing: Object.freeze({ clock: 'PROCESS_MONOTONIC_MS', startedAtMs: observed.started,
        returnedAtMs: trace.returnedAtMs ?? processClock(), prepare: trace.prepare, raw: trace.raw,
        decode: trace.decode, commit: trace.commit, count: trace.count, ...(firstClause === undefined ? {} : { firstClause }) }) };
  }
  type CurrentRawCapture = { entered: boolean; promise: Promise<string> | null; started: number | null; settled: number | null };
  const observeCurrentRaw = (proposal: NonNullable<CognitivePreparedCycle['currentRawEffort']>,
    captured: CurrentRawCapture, requestId: string, messages?: readonly RawTextMessage[]): CurrentRawEffortObservation => {
    let rawObservation: RawTextRequestObservation | null = null;
    try { if (captured.promise !== null) rawObservation = readAnchoredRawTextRequestObservation(raw, captured.promise); }
    catch { /* No original request observation means unknown, never inferred execution. */ }
    const bound = rawObservation !== null && rawObservation.requestId === requestId;
    const baseline = proposal.baseline, recipe = baseline.requestRecipe, request = proposal.request;
    let matches = false;
    if (bound && rawObservation!.actualBodyUtf8 !== null) try {
      const body = JSON.parse(rawObservation!.actualBodyUtf8) as Record<string, unknown>;
      const thinking = request?.thinking ?? recipe?.thinking;
      matches = body.model === baseline.model && body.stream === false
        && body.max_tokens === (request?.maxTokens ?? baseline.maxTokens)
        && rawObservation!.actualMaxTokens === body.max_tokens
        && (recipe === null ? !['temperature', 'top_p', 'chat_template_kwargs'].some(key => Object.hasOwn(body, key))
          : body.temperature === recipe.temperature && body.top_p === recipe.topP
            && JSON.stringify(body.chat_template_kwargs) === JSON.stringify({ enable_thinking: thinking !== 'off', medium_effort: thinking === 'medium' }));
    } catch { /* A body mismatch is not permission to retry or repair the request. */ }
    else if (bound && rawObservation!.imageInput !== undefined && messages !== undefined) try {
      const actual = rawObservation!.actualRequestRecipe, expectedImages = summarizeRawImageMessages(messages);
      const thinking = request?.thinking ?? recipe?.thinking, actualRecipe = actual?.requestRecipe;
      matches = expectedImages !== null && JSON.stringify(expectedImages) === JSON.stringify(rawObservation!.imageInput)
        && typeof rawObservation!.actualBodyUtf8Sha256 === 'string' && /^[0-9a-f]{64}$/.test(rawObservation!.actualBodyUtf8Sha256)
        && typeof rawObservation!.actualBodyUtf8Bytes === 'number' && rawObservation!.actualBodyUtf8Bytes > 0
        && rawObservation!.actualBodyUtf8Bytes <= RAW_IMAGE_LIMITS.requestBytes
        && actual?.model === baseline.model && actual.stream === false
        && actual.maxTokens === (request?.maxTokens ?? baseline.maxTokens) && rawObservation!.actualMaxTokens === actual.maxTokens
        && (recipe === null ? actualRecipe === undefined : actualRecipe?.kind === recipe.kind
          && actualRecipe.thinking === thinking && actualRecipe.temperature === recipe.temperature && actualRecipe.topP === recipe.topP);
    } catch { /* Image metadata never reconstructs or exposes the original body. */ }
    const application: CurrentRawEffortObservation['application'] = !captured.entered ? 'NOT_REQUESTED'
      : !bound ? 'UNOBSERVED' : rawObservation!.postInvocationCount === 0
        ? (rawObservation!.settlement === 'OBSERVED' ? 'NOT_SENT' : 'PENDING')
        : matches && rawObservation!.postInvocationCount === 1 && rawObservation!.sendGate === 'PASSED' ? 'OBSERVED_POST' : 'MISMATCH';
    return Object.freeze({ semantics: 'ORIGINAL_POST_INVOCATION_NOT_MODEL_COMPLETION', proposal, application,
      executedArmId: application === 'OBSERVED_POST' ? proposal.selectedArmId : null,
      rawBinding: !captured.entered ? 'NOT_ENTERED' : bound ? 'BOUND' : 'UNBOUND',
      postInvocationCount: bound ? rawObservation!.postInvocationCount : null,
      actualMaxTokens: bound ? rawObservation!.actualMaxTokens : null, settlement: bound ? rawObservation!.settlement : null,
      outputTokens: bound ? rawObservation!.diagnostic?.completionTokens ?? null : null,
      totalTokens: bound ? rawObservation!.diagnostic?.totalTokens ?? null : null, usageUnverified: true,
      latencyMs: bound && rawObservation!.settlement === 'OBSERVED' && captured.started !== null && captured.settled !== null
        ? Math.max(0, captured.settled - captured.started) : null });
  };
  const captureReturn = (observed: CaptureState) => {
    let rawObservation: RawTextRequestObservation | null = null, physicalPending: boolean | null = null;
    // Observation failures cannot change the native terminal or cause another read/dispatch attempt.
    try { if (observed.rawPromise !== null) rawObservation = readAnchoredRawTextRequestObservation(raw, observed.rawPromise); }
    catch { /* Missing observation is not evidence of no dispatch. */ }
    try { physicalPending = active(calls); } catch { /* Preserve unknown physical state. */ }
    const rawBinding: ConsiderHostReturnObservation['rawBinding'] = !observed.rawEntered ? 'NOT_ENTERED'
      : rawObservation !== null && rawObservation.requestId === observed.cycleId ? 'BOUND' : 'UNBOUND';
    return { publicText: observed.publicText, raw: rawObservation, rawBinding,
      run: observed.run, routeGeneration: observed.routeGeneration,
      callsConsumedBefore: observed.before, callsConsumedAfter: observedUsage(), physicalPendingAtHostReturn: physicalPending };
  };
  const readCognitiveDiagnostic = (observed: CognitiveDiagnosticCapture, snapshot?: NativePerceptualSnapshot): CognitiveCycleDiagnostic => {
    const semantics = observed.v2 === undefined ? 'COGNITIVE_CYCLE_DIAGNOSTIC_V1' as const : 'COGNITIVE_CYCLE_DIAGNOSTIC_V2' as const;
    const v2 = diagnosticV2(observed, snapshot);
    const empty = (status: 'BUDGET_EXCEEDED' | 'OBSERVATION_FAILURE'): CognitiveCycleDiagnostic => {
      const base: CognitiveCycleDiagnostic = { semantics, status, requestId: null, run: null, routeGeneration: null,
        rawFinal: null, decision: null, context: null, raw: null,
        ...(observed.decisionDecode === undefined ? {} : { decisionDecode: observed.decisionDecode }),
        rawBinding: observed.rawCapture.rawEntered ? 'UNBOUND' : 'NOT_ENTERED', publicOffer: null, physicalPendingAtHostReturn: null };
      const extended = { ...base, ...v2 };
      return Object.freeze(Buffer.byteLength(JSON.stringify(extended), 'utf8') <= observed.maxBytes ? extended : base);
    };
    try {
      const actual = captureReturn(observed.rawCapture);
      const result: CognitiveCycleDiagnostic = Object.freeze({ semantics, status: 'AVAILABLE',
        requestId: observed.rawCapture.cycleId, run: actual.run, routeGeneration: actual.routeGeneration,
        rawFinal: observed.rawFinal, decision: observed.decision, context: observed.context,
        ...(observed.decisionDecode === undefined ? {} : { decisionDecode: observed.decisionDecode }),
        raw: actual.raw, rawBinding: actual.rawBinding,
        publicOffer: observed.publicOperationId === null || actual.publicText === null ? null : Object.freeze({
          text: actual.publicText, operationId: observed.publicOperationId, delivery: observed.offer }),
        physicalPendingAtHostReturn: physicalBusy(), ...v2 });
      return Buffer.byteLength(JSON.stringify(result), 'utf8') <= observed.maxBytes ? result : empty('BUDGET_EXCEEDED');
    } catch { return empty('OBSERVATION_FAILURE'); }
  };
  const freezeObservedReturn = (observed: SevenCapture | ConsiderCapture, result: EngineResult): void => {
    if (observed.returned !== null) return;
    const captured = captureReturn(observed);
    if (observed.kind === 'CONSIDER') {
      // This capture is only supplied to consider(input, undefined, false); never coerce ENTER/REST to seven.
      observed.returned = Object.freeze({ nativeResult: result as AnchoredLiveDeliveryResult, ...captured });
    } else {
      const seven = result as SevenCycleResult;
      const metadata: SevenCycleMetadataResult = seven.kind === 'SELECTED' && seven.option === 'RECALL'
        ? Object.freeze({ kind: 'SELECTED', cycleId: seven.cycleId, option: 'RECALL', delivery: null }) : seven;
      observed.returned = Object.freeze({ nativeResult: metadata, ...captured });
    }
  };
  async function consider(input?: WorkingStateSelection | AnchoredLiveChoiceRequest | PrivateNoteChoiceRequest | CognitiveCycleRequest, protocol?: ChoiceProtocol,
    wake = false, observed?: SevenCapture | ConsiderCapture, expressionCapture?: { value: NativeCommittedExpression | null },
    bodyRequested = false, cognitiveObserved?: CognitiveCapture, continuation?: PerceptualContinuation): Promise<EngineResult> {
    const noteProtocol = protocol === PRIVATE_NOTE_PROTOCOL;
    const perceptualProtocol = protocol === EFFECTOR_DECISION_PROTOCOL;
    const cognitiveProtocol = protocol === DECISION_PROTOCOL || perceptualProtocol;
    const cognitiveBody = cognitiveProtocol && bodySource !== null;
    const rateProtocol = protocol === RATE_CHOICE_PROTOCOL;
    const diagnostic = cognitiveObserved?.diagnostic ?? null;
    const rawObserved = observed ?? diagnostic?.rawCapture;
    const early = <T extends EngineResult>(result: T): T => {
      if (diagnostic?.v2) diagnostic.v2.returnedAtMs = processClock();
      if (observed !== undefined) freezeObservedReturn(observed, result);
      if (diagnostic && cognitiveObserved) cognitiveObserved.value = Object.freeze({
        semantics: 'NATIVE_COGNITIVE_HOST_RETURN_NOT_MODEL_QUALITY', effortProposal: null, rawEffortApplication: 'NOT_APPLIED_TO_RAW',
        selectedEffortArmId: null, executedEffortArmId: null, selectedOption: null,
        execution: Object.freeze({ status: 'NOT_SELECTED', option: null, delivery: null }),
        callsBefore: diagnostic.rawCapture.before, callsAfter: observedUsage(), totalTokens: null, outputTokens: null,
        elapsedMonotonicMs: Math.max(0, processClock() - diagnostic.started),
        embedding: Object.freeze({ kind: 'OFFLINE_LOCAL_BATCH', attempted: false, admitted: false, neuralPendingAtReturn: active(neural) }),
        diagnostic: readCognitiveDiagnostic(diagnostic) });
      return result;
    };
    if (callbackDepth !== 0 || portDepth !== 0 || reconciling) { reentry(); return early(preflightFailure('BUSY')); }
    if (state === 'CLOSED') return early(notStarted('CLOSED'));
    if (state === 'PAUSED') return early(notStarted('PAUSED'));
    if (cognitive?.runtime.perception != null && !perceptualProtocol) return early(notStarted('UNAVAILABLE'));
    if (bodyControl !== null && bodyMode === 'NORMAL_SLEEP') return early(notStarted('UNAVAILABLE'));
    if (current !== null || physicalBusy() || (perceptualWaiting !== null && continuation !== perceptualWaiting)) return early(notStarted('BUSY'));
    if (cognitiveProtocol && (cognitive === null || (perceptualProtocol && cognitive.runtime.perception === null))) return early(notStarted('UNAVAILABLE'));
    if (wake && state !== 'AWAY') return early(Object.freeze({ kind: 'NOT_STARTED', code: 'NOT_AWAY' }));
    if (protocol !== undefined && !perceptualProtocol && state !== 'PARTICIPATING') return early(Object.freeze({ kind: 'NOT_STARTED', code: 'NOT_PARTICIPATING' }));
    let selection = input as WorkingStateSelection, stableId: string | null = null, inbox: LiveChoiceInboxSelection | null = null;
    let inboxTime: (() => boolean) | null = null;
    let receiptContext: AnchoredLiveChoiceReceiptContext | undefined, issuedDeliveryId: string | null = null;
    let recall: RecallQuery | undefined;
    let maxNoteBytes = 0, previousNote: unknown, hasPreviousNote = false;
    let noteToConsume: PrivateNoteSlot | null = null;
    let thinkUse: CycleContextThinkUse = 'PRIVATE';
    let deferInput = false, cognitiveDecision: DecisionCandidate | null = null;
    let effectorDecision: DecisionV5 | null = null, perceptualDispatch: PerceptualDispatch | undefined;
    let visualAction: VisualAct | null = null;
    let firstClauseStop: AbortController | null = null, firstClausePending: Promise<void> | null = null;
    let firstClauseTailFailed = false;
    const preparationCleanup: { release: (() => void) | null } = { release: null };
    let episodeInput: LiveChoiceInput | null = null, episodePublic: string | null = null;
    let episodeSources: CognitiveNativeSources | null = null;
    let effortProposal: CognitivePreparedCycle['effort'] = null, embeddingAttempted = false, embeddingAdmitted = false;
    let currentRawProposal: CognitivePreparedCycle['currentRawEffort'] = null;
    const currentRawCapture: CurrentRawCapture = { entered: false, promise: null, started: null, settled: null };
    let nativeBody: CognitiveBodyDiagnostic = Object.freeze({ status: 'NOT_CONFIGURED' });
    let classifiedOffer: LiveOfferResult | null = null;
    if (lifecycle !== null) {
      try {
        const request = record(input, ['requestId', 'selection', ...(noteProtocol ? ['maxNoteBytes'] : [])],
          cognitiveProtocol ? ['inbox', 'deferInput'] : bodyRequested ? [] : noteProtocol ? ['previousNote', 'recall'] : wake ? [] : deliveryLifecycle === null ? ['receiptContext']
            : ['inbox', 'receiptContext', ...(protocol === SEVEN_PROTOCOL ? ['recall'] : [])]);
        if (noteProtocol) {
          const cap = request.maxNoteBytes;
          if (typeof cap !== 'number' || !Number.isSafeInteger(cap) || cap < 1 || cap > PRIVATE_NOTE_MAX_BYTES) invalid();
          maxNoteBytes = cap; hasPreviousNote = Object.hasOwn(request, 'previousNote'); previousNote = request.previousNote;
        }
        if (cognitiveProtocol) {
          if (perceptualProtocol && (Object.hasOwn(request, 'inbox') || Object.hasOwn(request, 'deferInput'))) invalid();
          if (request.deferInput !== undefined && typeof request.deferInput !== 'boolean') invalid();
          deferInput = request.deferInput === true;
          if (continuation?.kind === 'THINK' && privateNoteSlot?.handle !== continuation.note)
            return early(preflightFailure('AUTHORITY_DENIED'));
          maxNoteBytes = 1024; hasPreviousNote = privateNoteSlot !== null; previousNote = privateNoteSlot?.handle;
        }
        const id = request.requestId;
        if (!requestIdentifier(id)) invalid();
        if (Object.hasOwn(request, 'recall')) {
          const query = copyRecallQuery(request.recall);
          if (query === null) invalid();
          recall = query;
        }
        if (Object.hasOwn(request, 'receiptContext')) {
          if (request.receiptContext === null || typeof request.receiptContext !== 'object' || isProxy(request.receiptContext)) invalid();
          receiptContext = request.receiptContext as AnchoredLiveChoiceReceiptContext;
        }
        if (Object.hasOwn(request, 'inbox')) {
          const chosen = record(request.inbox, ['takeInput', 'validateCurrent']);
          for (const key of ['takeInput', 'validateCurrent'])
            if (typeof chosen[key] !== 'function' || isProxy(chosen[key])) invalid();
          inbox = Object.freeze(chosen) as LiveChoiceInboxSelection;
          if (receiptContext !== undefined || protocol === SEVEN_PROTOCOL || cognitiveProtocol)
            inboxTime = inboxSelectionTimeCheck(request.inbox as LiveChoiceInboxSelection, c.service, binding);
          if ((protocol === SEVEN_PROTOCOL || cognitiveProtocol) && !inboxTime) return early(preflightFailure('AUTHORITY_DENIED'));
        }
        stableId = id; selection = request.selection as WorkingStateSelection;
      } catch { return early(Object.freeze({ kind: 'NOT_STARTED', code: 'INVALID_REQUEST' })); }
    }
    const conditional = perceptualProtocol && continuation===undefined && cognitive?.runtime.functionalFloor && stableId
      ? takeConditionalFirstClause(selection,stableId) : null;
    if (conditional && (hasPreviousNote || !conditional.current())) return early(preflightFailure('AUTHORITY_DENIED'));
    let confirmedConditional=false;
    const cycleStartedAt = processClock();
    const cycle: Cycle = { id: stableId ?? randomUUID(), mode: state, fence, controller: new AbortController(), seven: protocol !== undefined, image:false, bodyRequested, cognitive: cognitiveProtocol, deadline: null,
      physicalDeadline: Math.min(cycleStartedAt + duration, continuation?.physicalDeadline ?? Infinity), inboxTime, signal: null, accepted: false, failure: null, input: null, inbox, inputTaken: false, takeWindow: false, publishWindow: false,
      sendEntered: false, reserveSucceeded: false, sendAdmitted: false, context: null, privateNote: null, receipt: null, claimed: false, terminalCompleted: false,
      retainTaken: false, unknownAttempted: false, ...(continuation === undefined ? {} : { parent: continuation }) };
    const abortConditional=()=>cycle.controller.abort();
    conditional?.signal.addEventListener('abort',abortConditional,{once:true});
    const expressionPort = expressionCapture === undefined ? null : capturePortCurrent?.() ?? null;
    current = cycle;
    const inputSource = Object.freeze({
      current: () => cycle.fence === fence && (inbox === null || inbox.validateCurrent() === true),
      timeCurrent: () => cycle.fence === fence && (inboxTime === null || inboxTime()),
    });
    const cognitiveCallsBefore = cognitiveProtocol ? usage() : 0;
    if (rawObserved !== undefined) rawObserved.cycleId = cycle.id;
    if (diagnostic?.v2) { diagnostic.v2.request = cycle.id; diagnostic.v2.root ??= cycle.id; }
    let result: EngineResult = notStarted('UNAVAILABLE');
    try {
      diagnosticPhase(diagnostic, 'prepare');
      // Native seven requests never reread PWS/body data merely to classify an old ID.
      // This is only a read; the original claim below still consumes every new request.
      if (cognitiveProtocol || bodyRequested || wake || (protocol === SEVEN_PROTOCOL && nativeRecall) || noteProtocol || privateNoteSlot !== null) {
        const prior = external(() => deliveryLifecycle!.requestReceipt(cycle.id));
        if (!localCurrent(cycle)) return result = preflightFailure('AUTHORITY_DENIED');
        if (prior !== null) return result = Object.freeze({ kind: 'NOT_STARTED', code: 'INTERACTION_TERMINATED' });
      }
      if (bodyRequested && bodySource === null) return result = preflightFailure('UNAVAILABLE');
      if (rateProtocol && ratePolicy === null) return result = preflightFailure('UNAVAILABLE');
      const started = now();
      if (started === null || !localCurrent(cycle)) return result = preflightFailure('UNAVAILABLE');
      if (started + duration > Number.MAX_SAFE_INTEGER) { close(); return result = preflightFailure('UNAVAILABLE'); }
      cycle.deadline = Math.min(started + duration, continuation?.deadline ?? Infinity);
      if (!decideCurrent(cycle)) return result = preflightFailure('AUTHORITY_DENIED');
      if (!memoryCurrent(cycle)) return result = preflightFailure('MEMORY_DENIED');
      if (!timely(cycle)) return result = preflightFailure('UNAVAILABLE');
      if (physicalBusy()) return result = notStarted('BUSY');
      if (continuation?.body) {
        cycle.bodyRequested = true; cycle.body = { capture: continuation.body.capture, valid: continuation.body.valid };
        nativeBody = Object.freeze({ status: 'AVAILABLE', observation: cycle.body.capture.observation });
      } else if (continuation === undefined && (bodyRequested || cognitiveBody)) {
        const captured = external(() => bodySource!.capture());
        if (!localCurrent(cycle)) return result = preflightFailure('AUTHORITY_DENIED');
        if (captured.status === 'available') {
          cycle.bodyRequested = true; cycle.body = { capture: captured, valid: true };
          nativeBody = Object.freeze({ status: 'AVAILABLE', observation: captured.observation });
          if (!bodyTail(cycle)) return result = preflightFailure('AUTHORITY_DENIED');
        } else {
          nativeBody = Object.freeze({ status: 'UNAVAILABLE', reason: captured.reason });
          if (!cognitiveBody) return result = preflightFailure('AUTHORITY_DENIED');
        }
      }
      if (capture !== null) {
        try {
          cycle.context = continuation?.context ?? external(() => cycle.bodyRequested ? capture(selection!, undefined, protocol, undefined, true)
            : protocol !== undefined ? capture(selection!, receiptContext, protocol, recall)
            : receiptContext === undefined ? capture(selection!) : capture(selection!, receiptContext));
          if (receiptContext !== undefined) cycle.receipt = external(() => captureAnchoredReceiptUse(receiptContext!, receiptEpisode));
        }
        catch { return result = preflightFailure('AUTHORITY_DENIED'); }
        // Every receipt carries the request deadline, even without source, artifact or inbox TTLs.
        if ((cycle.seven || cycle.receipt) && (!clockPeek || (cycle.inbox && !cycle.inboxTime)))
          return result = preflightFailure('AUTHORITY_DENIED');
        if (noteProtocol || cognitiveProtocol) {
          const source = cycle.context.expression;
          if (source?.noteBinding === undefined || !clockPeek) return result = preflightFailure('AUTHORITY_DENIED');
          if (hasPreviousNote) {
            noteToConsume = privateNoteSlot;
            if (noteToConsume === null || noteToConsume.handle !== previousNote || noteToConsume.fence !== fence)
              return result = preflightFailure('AUTHORITY_DENIED');
          }
          const sources = Object.freeze([...(noteToConsume?.sources ?? []), source]);
          if (sources.length > PRIVATE_NOTE_SOURCE_LIMIT) {
            // Refuse this overlong derivative without keeping an automatically reattached, unusable slot.
            privateNoteSlot = null;
            return result = preflightFailure('AUTHORITY_DENIED');
          }
          if (perceptualProtocol && noteToConsume !== null && sources.every(item => item.noteExpression === true))
            thinkUse = 'BOUND_ROUTE_EXPRESSION';
          cycle.privateNote = Object.freeze({ maxNoteBytes, previousText: noteToConsume?.text ?? null,
            previousDigest: noteToConsume?.digest ?? null, validUntil: noteToConsume?.validUntil ?? Number.MAX_SAFE_INTEGER, sources });
          cycle.context = Object.freeze({ ...cycle.context, allowInput: cognitiveProtocol && cycle.context.allowInput,
            allowOutput: (noteToConsume === null || thinkUse === 'BOUND_ROUTE_EXPRESSION') && cycle.context.allowOutput });
        }
        if (!decideCurrent(cycle)) return result = preflightFailure('AUTHORITY_DENIED');
      }
      if (perceptualProtocol) {
        // THINK reasons over the parent's exact input cut. A newly arrived B stays pending
        // for the driver's next opportunity; READ alone captures the newly completed read.
        cycle.perception = continuation?.kind === 'THINK' ? continuation.snapshot
          : external(() => cognitive!.runtime.perception!.capture());
        if (!decideCurrent(cycle)) return result = preflightFailure('AUTHORITY_DENIED');
      }
      if (lifecycle !== null) {
        if (physicalBusy()) return result = notStarted('BUSY');
        if (hasPreviousNote && privateNoteSlot !== noteToConsume) return result = preflightFailure('AUTHORITY_DENIED');
        // Retire once before the original claim, including other accepted protocols. No refund on failure.
        privateNoteSlot = null;
        try {
          const claimed = external(() => lifecycle.claim(cycle.id, Object.freeze({
            mode: cycle.mode, binding, memory: cycle.context!.memory,
            ...(protocol === undefined ? {} : { protocol }),
            ...(!cognitiveProtocol ? {} : { cognitive: Object.freeze({ deferInput,
              ...(cycle.perception === undefined ? {} : { perceptionDigest: cycle.perception.digest }),
              ...(continuation === undefined ? {} : { parentId: continuation.parentId }) }) }),
            ...(recall === undefined ? {} : { recall }),
            ...(cycle.body === undefined ? {} : { bodyObservation: cycle.body.capture.payload }),
            ...(!rateProtocol ? {} : { bodyRate: ratePolicy! }),
            ...(cycle.privateNote === null ? {} : { privateNote: Object.freeze({ maxNoteBytes,
              previousDigest: cycle.privateNote.previousDigest }) }),
            ...(cycle.receipt === null ? {} : { previousReceipt: cycle.receipt.payload }),
          })));
          if (claimed !== undefined) { observeDenied(claimed); throw new LiveChoiceHostError('CYCLE_REFUSED'); }
          cycle.claimed = true;
        } catch (error) {
          const code = error !== null && typeof error === 'object' && !isProxy(error)
            && Object.getPrototypeOf(error) === CoreError.prototype ? Object.getOwnPropertyDescriptor(error, 'code')?.value : undefined;
          if (code === 'INTERACTION_TERMINATED' || code === 'INTERACTION_IDEMPOTENCY_CONFLICT')
            return result = Object.freeze({ kind: 'NOT_STARTED', code });
          return result = unknown(cycle, 'DURABLE_WRITE_FAILED');
        }
      }
      cycle.accepted = true;
      if (lifecycle !== null && !decideCurrent(cycle)) return result = unknown(cycle, 'CURRENTNESS');
      if (!perceptualProtocol && !noteProtocol && !deferInput && cycle.mode === 'PARTICIPATING' && cycle.context?.allowInput !== false) {
        cycle.takeWindow = true; portDepth++;
        try {
          if (cycle.inbox === null) cycle.input = live.takeInput();
          else {
            if (interposer(binding, 'TAKE_INPUT').kind !== 'current') return result = unknown(cycle, 'CURRENTNESS');
            cycle.input = external(() => cycle.inbox!.takeInput());
          }
          cycle.inputTaken = cycle.input !== null;
        }
        finally { portDepth--; cycle.takeWindow = false; }
        if (!timely(cycle)) return result = unknown(cycle, 'CURRENTNESS');
      }
      if (noteProtocol && cycle.input !== null) return result = unknown(cycle, 'CURRENTNESS');
      const context = Object.freeze({ cycleId: cycle.id, mode: cycle.mode, input: cycle.input });
      let messages = cognitiveProtocol ? buildLiveChoiceMessages(context, protocol) : cycle.context === null ? buildLiveChoiceMessages(context)
        : buildPublishedMemoryLiveChoiceMessages(context, cycle.context.memory, cycle.receipt?.payload, protocol, cycle.context.recall?.query,
          cycle.privateNote === null ? undefined : { maxNoteBytes, previousText: cycle.privateNote.previousText }, cycle.body?.capture.payload);
      if (cognitiveProtocol) {
        const sources = cycle.context?.cognitive;
        if (!sources) return result = unknown(cycle, 'CURRENTNESS');
        episodeSources = sources; episodeInput = cycle.input;
        // The codec has validated the original input. It appears once in compiled context.
        const originalText = messages[1]?.content;
        let validated: { input: LiveChoiceInput | null } = { input: null };
        if (!perceptualProtocol) {
          if (typeof originalText !== 'string') return result = unknown(cycle, 'CURRENTNESS');
          validated = JSON.parse(originalText) as { input: LiveChoiceInput | null };
        }
        const quota = external(() => RequestBudget.prototype.observe.call(budget));
        const remaining = quota.calls.mode === 'UNLIMITED' ? null
          : Math.min(quota.calls.total.remaining, quota.calls.hour.remaining, quota.calls.day.remaining);
        cycle.prepared = external(() => cognitive!.runtime.prepare({ requestId: cycle.id, sources,
          protocolMessages: buildLiveChoiceMessages({ ...context, input: null }, protocol),
          ...(cycle.perception === undefined ? {} : { perception: cycle.perception }),
          ...(conditional && {conditionalHearing:{preview:conditional.preview,expected:conditional.expected}}),
          currentInput: validated.input === null ? null : { id: cycle.id, text: JSON.stringify(validated.input), citations: [] },
          think: cycle.privateNote?.previousText == null ? null : { id: 'previous-think', text: cycle.privateNote.previousText, citations: [] },
          thinkUse,
          ...(cognitive!.runtime.selfContextEnabled && cycle.privateNote?.previousText != null ? {
            thinkSource: { use: thinkUse, validUntilHostMs: cycle.privateNote.validUntil } } : {}),
          ...(cognitive!.runtime.situatedEnabled ? { situatedAuthority: { allowInput: cycle.context!.allowInput,
            allowOutput: cycle.context!.allowOutput, hasPreviousNote } } : {}),
          body: cycle.body ? { id: 'native-body', text: cycle.body.capture.payload, citations: [] } : null,
          readMail: (perceptualProtocol ? cycle.perception!.readableItems.length > 0 : deferInput) && cycle.context!.allowInput && !hasPreviousNote,
          currentCallAvailable: remaining === null || remaining > 0,
          callsRemaining: remaining === null ? null : Math.max(0, remaining - 1),
          ...(quota.calls.mode === 'UNLIMITED' ? { callQuota: 'UNLIMITED' as const } : {}) }));
        messages = cycle.prepared.messages;
        if (diagnostic?.v2) diagnostic.v2.count = cycle.prepared.context.countTiming ?? null;
        effortProposal = cycle.prepared.effort;
        currentRawProposal = cycle.prepared.currentRawEffort;
        if (diagnostic) diagnostic.context = Object.freeze({ evaluationContextSha256: cycle.prepared.evaluationContextSha256,
          selectedIds: cycle.prepared.context.selectedIds, omissions: cycle.prepared.context.omissions,
          tokenUsage: cycle.prepared.context.tokenUsage, requiresPrivateOutput: cycle.prepared.context.requiresPrivateOutput, nativeBody,
          ...(cycle.prepared.memoryFeeling === undefined ? {} : { memoryFeeling: cycle.prepared.memoryFeeling }),
          ...(cycle.prepared.memoryConfidenceInput === undefined ? {} : { memoryConfidenceInput: cycle.prepared.memoryConfidenceInput }) });
        // A THINK derivative keeps the original input/history lifetime, including native inbox TTL.
        const noteUse = cycle.privateNote, preparedSource = cycle.prepared.source;
        if (noteUse !== null) {
          const original = noteUse.sources.at(-1)!;
          // Retain the same captured observation and expiry in the existing private slot.
          // Cycle cleanup retires its own BodyUse; it does not extend this original source.
          const noteBody = cycle.body === undefined ? null : { capture: cycle.body.capture, valid: true };
          const guarded = Object.freeze({ ...original,
            // A private reconstruction/context must remain private through every later THINK derivative.
            noteExpression: original.noteExpression === true && !cycle.prepared.context.requiresPrivateOutput,
            // Body/input callbacks may revoke Store sources; revalidate those sources after the callbacks.
            current: () => (noteBody === null || (noteBody.valid && !bodyHealth.fenced && noteBody.capture.current()))
              && inputSource.current() && original.current() && preparedSource.current(),
            timeCurrent: () => original.timeCurrent() && preparedSource.timeCurrent() && inputSource.timeCurrent()
              && (noteBody === null || bodySourceTime(noteBody)) });
          cycle.privateNote = Object.freeze({ ...noteUse, sources: Object.freeze([...noteUse.sources.slice(0, -1), guarded]) });
        }
        if (cycle.prepared.context.requiresPrivateOutput) cycle.context = Object.freeze({ ...cycle.context!, allowOutput: false });
        if (!decideCurrent(cycle)) return result = unknown(cycle, 'CURRENTNESS');
      }
      if (!timely(cycle)) return result = unknown(cycle, 'CURRENTNESS');
      const at = highWater!; // timely just read and checked the original clock/deadline.
      const remaining = Math.min(duration, Math.ceil(cycle.deadline - at),
        continuation === undefined ? duration : Math.ceil(cycle.physicalDeadline - processClock()));
      if (remaining <= 0) return result = unknown(cycle, 'TIMEOUT');
      const registered = perceptualProtocol ? visualRoots.get(selection) : undefined;
      const publication = registered?.root === (continuation?.parentId ?? cycle.id) ? registered : undefined;
      // Only the final effector send guard commits this root. Once entered it may already
      // have handed over, even if the caller re-enters synchronously or later throws.
      const guardPublication = (guard: () => boolean) => () => {
        if (!guard() || publication?.state === 'WITHDRAWN') return false;
        if (publication !== undefined) publication.state = 'COMMITTED';
        return true;
      };
      const firstClauseWire = perceptualProtocol && cognitive!.runtime.firstClauseWire;
      const streamed: { decision: DecisionCandidate | null; effector: DecisionV5 | null; visual: VisualAct | null;
        committed: boolean; dispatch: PerceptualDispatch | undefined } = { decision: null, effector: null, visual: null,
        committed: false, dispatch: undefined };
      if (firstClauseWire) {
        firstClauseStop = new AbortController();
        if (diagnostic?.v2) diagnostic.v2.firstClause = { selectedSpokenClauseAtMs: null,
          ...(conditional && {conditionalFirstReply:{selectedAtMs:null,confirmedAtMs:null}}) };
      }
      const stopFirstClause = () => { firstClauseStop?.abort(); };
      const sayGuard = () => firstClauseStop?.signal.aborted === false && (!conditional || conditional.current()) && decideCurrent(cycle)
        && rootVerdict('OUTPUT') === 'CURRENT' && decideCurrent(cycle);
      type Tail = Extract<FirstClauseFrame,{kind:'tail'}>;
      let heldTail: Tail | null=null, held: Promise<void> | null=null;
      const publishTail=(frame: Tail) => {
        if (!streamed.committed || streamed.decision?.option !== frame.option) return;
        const parent = perceptualDispatch?.sayContinuation, head = perceptualDispatch?.commands[0];
        if (parent === undefined || head?.kind !== 'SAY' || firstClausePending !== null)
          throw new LiveChoiceHostError('CYCLE_REFUSED');
        const until = Math.min(Math.ceil(cycle.deadline! - highWater!), Math.ceil(cycle.physicalDeadline - processClock()));
        if (until <= 0) throw new LiveChoiceHostError('CYCLE_REFUSED');
        const perception = cognitive!.runtime.perception!;
        if (perception.prepareSay !== undefined && perception.dropPreparedSay !== undefined) {
          const stopSignal = firstClauseStop!.signal, cycleSignal = cycle.controller.signal;
          const drop = () => { try { external(() => perception.dropPreparedSay!(parent)); } catch { /* Disposable exact-key hint. */ } };
          stopSignal.addEventListener('abort', drop, { once: true }); cycleSignal.addEventListener('abort', drop, { once: true });
          preparationCleanup.release = () => {
            stopSignal.removeEventListener('abort', drop); cycleSignal.removeEventListener('abort', drop); drop();
          };
          const ttlMs = Math.min(300_000, Math.floor(cycle.deadline! - highWater!), Math.floor(cycle.physicalDeadline - processClock()));
          if (ttlMs > 0) try { external(() => perception.prepareSay!({ continuation: parent, text: frame.text,
            ttlMs, ...(frame.floorFunction && {floorFunction: frame.floorFunction}), validateBeforeSend: sayGuard })); } catch { /* Preparation is optional; original append guards remain authoritative. */ }
          if (!sayGuard()) throw new LiveChoiceHostError('CYCLE_REFUSED');
        }
        // This wait never blocks the SSE reader or substitutes its terminal Promise.
        firstClausePending = bounded(AbortSignal.any([cycle.controller.signal, firstClauseStop!.signal]), until, async signal => {
          const hearing = nativeThinkingContinuationSignal(parent), waiting = hearing ? AbortSignal.any([signal, hearing]) : signal;
          const outcome = await external(() => cognitive!.runtime.perception!.waitSay!(head.actionId, waiting));
          if (outcome !== 'COMPLETED' || waiting.aborted || !sayGuard()) return;
          perceptualDispatch = external(() => cognitive!.runtime.perception!.appendSay!({ continuation: parent,
            text: frame.text, ...(frame.floorFunction && {floorFunction: frame.floorFunction}), validateBeforeSend: sayGuard }));
          streamed.dispatch = perceptualDispatch;
        }).then(() => {}, () => { firstClauseTailFailed = true; }).finally(() => { preparationCleanup.release?.(); });
      };
      const hold=(speech:ConditionalVoice|null,publish?:()=>void) => {
        const timing=diagnostic?.v2?.firstClause?.conditionalFirstReply;
        if (timing) timing.selectedAtMs=processClock();
        if (!conditional || !conditional.arm(cycle.id,speech)) throw new LiveChoiceHostError('CYCLE_REFUSED');
        held=conditional.confirmation.then(snapshot=>{
          if (!snapshot || !conditional.current() || firstClauseStop?.signal.aborted || !decideCurrent(cycle)) return;
          cycle.perception=snapshot;
          if (!decideCurrent(cycle)) return;
          confirmedConditional=true;
          if (timing) timing.confirmedAtMs=processClock();
          publish?.();
          if (heldTail) {const tail=heldTail;heldTail=null;publishTail(tail);}
        }).catch(()=>{firstClauseTailFailed=true;stopFirstClause();});
      };
      const latentSource = firstClauseWire ? cognitive!.runtime.latentSpeech : null;
      const onFrame = (frame: FirstClauseFrame | SpokenFrame) => {
          if (firstClauseStop!.signal.aborted || !cycle.sendAdmitted || !cycle.reserveSucceeded || !decideCurrent(cycle))
            throw new LiveChoiceHostError('CYCLE_REFUSED');
          if (frame.kind === 'head' || frame.kind === 'latent') {
            // Identical original selector inputs. No partial z, early option or second choose.
            const privateUse = cycle.prepared!.context.requiresPrivateOutput, availability = cycle.prepared!.situated?.availability;
            const selected = external(() => cognitive!.runtime.choose(frame.kind === 'latent' ? frame.decision : frame.raw, cycle.prepared!, {
              THINK: true, RECALL: availability?.recall ?? (cognitive!.runtime.recallEnabled && !privateUse && !hasPreviousNote),
              SPEAK: availability === undefined ? cycle.context!.allowOutput && !privateUse && (cycle.perception?.outputAvailable ?? true)
                : availability.say || availability.write,
              ASK: availability === undefined ? cycle.context!.allowOutput && !privateUse && (cycle.perception?.outputAvailable ?? true)
                : availability.say || availability.write,
              ACT: !privateUse && !hasPreviousNote, REST: true, SILENT: true },
              !hasPreviousNote && cycle.context!.allowInput, diagnostic ?? undefined, cycle.perception));
            if (!decideCurrent(cycle) || selected?.status !== 'SELECTED') throw new LiveChoiceHostError('CYCLE_REFUSED');
            const decoded = frame.kind === 'latent' ? {decision:frame.decision, visualAction:null} : decodeCompactDecisionV6(frame.raw, cognitive!.runtime.visualGlanceEnabled);
            if (decoded.decision === null) throw new LiveChoiceHostError('CYCLE_REFUSED');
            streamed.decision = selected.selected; streamed.effector = decoded.decision; streamed.visual = decoded.visualAction;
            const option = selected.selected.option;
            if (option !== 'SPEAK' && option !== 'ASK') {
              if (conditional) {
                if (option!=='SILENT') { conditional.cancel(); throw new LiveChoiceHostError('CYCLE_REFUSED'); }
                hold(null);
              }
              return;
            }
            const utterance = decoded.decision.payloads[option]!;
            const floorFunction=frame.kind === 'latent' ? frame.floorFunction : frame.floorFunctions?.[option];
            if (conditional && (utterance.mode!=='SAY' || !floorFunction)) {
              conditional.cancel(); throw new LiveChoiceHostError('CYCLE_REFUSED');
            }
            if (utterance.mode !== 'WRITE' && diagnostic?.v2?.firstClause)
              diagnostic.v2.firstClause.selectedSpokenClauseAtMs = processClock();
            if (utterance.mode !== 'SAY' || publication?.state === 'WITHDRAWN') return; // Continue reading the original stream.
            if (!cycle.context!.allowOutput) throw new LiveChoiceHostError('CYCLE_REFUSED');
            const publish=()=>{
              const deliveryId = deliveryForRequest(deliveryNamespace!, cycle.id); issuedDeliveryId = deliveryId;
              // The HTTP stream sanitizes callback exceptions. Keep a native write failure
              // on this cycle while the original stream still owns physical settlement.
              const writeReceipt = (write: () => void): void => {
                try { external(write); }
                catch (error) { cycle.failure ??= 'DURABLE_WRITE_FAILED'; throw error; }
              };
              for (const commit of [deliveryLifecycle!.ready, deliveryLifecycle!.taken]) {
                writeReceipt(() => commit(cycle.id, deliveryId));
                if (!decideCurrent(cycle)) throw new LiveChoiceHostError('CYCLE_REFUSED');
              }
              if (!sayGuard()) throw new LiveChoiceHostError('CYCLE_REFUSED');
              cycle.retainTaken = true;
              if (diagnostic?.v2) diagnostic.v2.commitEntered = true;
              perceptualDispatch = external(() => cognitive!.runtime.perception!.commit({ requestId: cycle.id,
                snapshot: cycle.perception!, action: { kind: 'output', option, utterance }, selectedOption: option,
                firstClause: true, ...(floorFunction && {floorFunction}), validateBeforeSend: guardPublication(sayGuard) }));
              streamed.dispatch = perceptualDispatch;
              streamed.committed = true; conditional?.markPublished();
              cycle.unknownAttempted = true;
              writeReceipt(() => lifecycle!.unknown(cycle.id)); cycle.terminalCompleted = true;
              if (!decideCurrent(cycle)) throw new LiveChoiceHostError('CYCLE_REFUSED');
            };
            if (conditional && floorFunction) hold({floorFunction,voice:{
              text:utterance.say,lang:utterance.lang??null,...(utterance.prosody&&{prosody:utterance.prosody}),
              ...(utterance.priority&&{priority:utterance.priority})}},publish);
            else publish();
            return;
          }
          if (conditional && !confirmedConditional) { heldTail=frame; return; }
          publishTail(frame);
        };
      const decoder = !firstClauseWire || latentSource ? null : createFirstClauseDecoder({ visual: cognitive!.runtime.visualGlanceEnabled,
        functionalFloor: cognitive!.runtime.functionalFloor, onFrame });
      const latentDecoder = latentSource ? createLatentSpeechDecoder(onFrame, cognitive!.runtime.functionalFloor) : null;
      const facade: RawTextPort = Object.freeze({ generate(input: Parameters<RawTextPort['generate']>[0]): Promise<string> {
        // No assimilation here. dispatchRawText alone judges the returned physical settlement witness.
        if (conditional) {
          const version=Reflect.apply(permitVersion,calls,[]), released=RawOperationPermit.prototype.observeRelease.call(calls,version);
          if (released) conditional.trackRelease(released);
        }
        if (publication !== undefined) {
          // This exact local permit changes generation on release and on every acquisition.
          const held = Reflect.apply(permitVersion, calls, []);
          publication.holdsLocalRaw = () => Reflect.apply(permitVersion, calls, []) === held;
          const released = RawOperationPermit.prototype.observeRelease.call(calls, held);
          if (released !== null) publication.afterLocalRawRelease = notify => {
            let listener: typeof notify | null = notify;
            void released.then(() => { const once = listener; listener = null; once?.(!active(calls)); });
            return () => { listener = null; };
          };
        }
        if (rawObserved !== undefined) rawObserved.rawEntered = true;
        if (cycle.prepared?.selfContext !== undefined) {
          // Only redacted metadata and original guards; never another THINK/PWS body slot.
          const summary = cycle.prepared.selfContext.summary, source = cycle.prepared.source;
          const noteSources = cycle.privateNote?.sources ?? [], until = summary.intention?.validUntilHostMs ?? null;
          selfRead = Object.freeze({ summary, fence: cycle.fence, current: () => source.current() && source.timeCurrent()
            && noteSources.every(item => item.current() && item.timeCurrent())
            && (until === null || (clockPeek !== null && clockPeek() < until)) });
        }
        if (currentRawProposal !== null) { currentRawCapture.entered = true; currentRawCapture.started = processClock(); }
        const originalPromise = latentSource && latentDecoder ? external(() => latentSource.generate(Object.freeze({
          requestId:input.requestId, messages:input.messages, signal:input.signal, validateBeforeSend:() => finalSend(cycle),
          ...(currentRawProposal?.request == null ? {} : {effort:currentRawProposal.request}),
        }), frame => { try { latentDecoder.push(frame); } catch (error) { stopFirstClause(); throw error; } })) : external(() => Reflect.apply(generate, raw, [Object.freeze({ ...input,
          ...(currentRawProposal?.request == null ? {} : { effort: currentRawProposal.request }),
          ...(decoder === null ? {} : { stream: Object.freeze({ kind: 'first-clause-v1' as const,
            onContent(delta: string) { try { decoder.push(delta); } catch (error) { stopFirstClause(); throw error; } },
            onFailure: stopFirstClause }) }),
          ...(perceptualProtocol ? { responseFormat: firstClauseWire ? firstClauseResponseFormat(cognitive!.runtime.visualGlanceEnabled, cognitive!.runtime.functionalFloor)
            : cognitive!.runtime.compactDecisionWire ? compactDecisionResponseFormat(cognitive!.runtime.visualGlanceEnabled) : cognitive!.runtime.visualGlanceEnabled
            ? COGNITIVE_DECISION_V5_VISUAL_RESPONSE_FORMAT : COGNITIVE_DECISION_V5_RESPONSE_FORMAT } : {}),
          ...(cognitive?.runtime.responsePreparation == null ? {} : {
            responsePreparation: (target:RawTextPreparationTarget) => external(() => Reflect.apply(
              cognitive.runtime.responsePreparation!.select, undefined, [Object.freeze({ target,
                selfContext:cycle.prepared?.selfContext?.summary ?? null, perceptionDigest:cycle.perception?.digest ?? null,
                perceptionText:cycle.perception?.text ?? null })])) }),
          validateBeforeSend: () => finalSend(cycle) })])) as Promise<string>;
        if (rawObserved !== undefined) rawObserved.rawPromise = originalPromise;
        if (currentRawProposal !== null) {
          currentRawCapture.promise = originalPromise;
          if (isPromise(originalPromise) && !isProxy(originalPromise)) try {
            // Passive sibling observer only. The original Promise is still returned unchanged and
            // remains the sole physical settlement witness used by dispatch/RawOperationPermit.
            // Only the original registered producer's Promise is eligible for timing observation.
            if (readAnchoredRawTextRequestObservation(raw, originalPromise) !== null) {
              const settled = () => { currentRawCapture.settled = processClock(); };
              Reflect.apply(Promise.prototype.then, originalPromise, [settled, settled]);
            }
          } catch { /* Observation failure must not replace or lose the physical witness. */ }
        }
        return originalPromise;
      } });
      diagnosticPhase(diagnostic, 'raw');
      const rawFinal = await bounded(cycle.controller.signal, remaining, signal => {
        cycle.signal = signal;
        return RawOperationPermit.prototype.run.call(calls, signal, () => dispatchRawText(facade, {
          decisionId: cycle.id, signal, validateCurrent: () => {
            if (!decideCurrent(cycle)) throw new LiveChoiceHostError('CYCLE_REFUSED');
            return true;
          },
        }, messages)) as Promise<string>;
      });
      diagnosticPhase(diagnostic, 'decode');
      if (diagnostic) diagnostic.rawFinal = rawFinal;
      const final = latentDecoder ? latentDecoder.finish(rawFinal) : decoder === null ? rawFinal : decoder.finish(rawFinal);
      if (conditional) {
        if (!held || !conditional.current()) return result=unknown(cycle,'CURRENTNESS');
        const remaining=Math.min(Math.ceil(cycle.deadline!-highWater!),Math.ceil(cycle.physicalDeadline-processClock()));
        if (remaining<=0) return result=unknown(cycle,'TIMEOUT');
        await bounded(cycle.controller.signal,remaining,()=>held!);
        if (!confirmedConditional || !conditional.current() || firstClauseTailFailed) return result=unknown(cycle,'CURRENTNESS');
      }
      if (firstClauseWire) { cognitiveDecision = streamed.decision; effectorDecision = streamed.effector; visualAction = streamed.visual; }
      if (!cycle.sendAdmitted || !cycle.reserveSucceeded || !timely(cycle)) return result = unknown(cycle, 'CURRENTNESS');
      const rateDecision = rateProtocol ? decodeRateChoice(final) : null;
      if (cognitiveProtocol && !firstClauseWire) {
        if (cycle.prepared!.affectSource !== null && !decideCurrent(cycle)) return result = unknown(cycle, 'CURRENTNESS');
        const privateUse = cycle.prepared!.context.requiresPrivateOutput;
        const availability = cycle.prepared!.situated?.availability;
        const selected = external(() => cognitive!.runtime.choose(final, cycle.prepared!, {
          THINK: true, RECALL: availability?.recall ?? (cognitive!.runtime.recallEnabled && !privateUse && !hasPreviousNote),
          SPEAK: availability === undefined ? cycle.context!.allowOutput && !privateUse && (cycle.perception?.outputAvailable ?? true)
            : availability.say || availability.write,
          ASK: availability === undefined ? cycle.context!.allowOutput && !privateUse && (cycle.perception?.outputAvailable ?? true)
            : availability.say || availability.write,
          ACT: !privateUse && !hasPreviousNote, REST: true, SILENT: true },
          !hasPreviousNote && (perceptualProtocol ? true : deferInput) && cycle.context!.allowInput,
          diagnostic ?? undefined, cycle.perception));
        if (!decideCurrent(cycle)) return result = unknown(cycle, 'CURRENTNESS');
        if (!selected || selected.status !== 'SELECTED') return result = unknown(cycle, 'INVALID_DECISION');
        cognitiveDecision = selected.selected;
        if (perceptualProtocol) {
          const visual = cognitive!.runtime.compactDecisionWire ? decodeCompactDecisionV6(final, cognitive!.runtime.visualGlanceEnabled)
            : cognitive!.runtime.visualGlanceEnabled ? decodeVisualDecisionV5(final) : null;
          effectorDecision = visual === null ? decodeDecisionV5(final) : visual.decision;
          visualAction = visual?.visualAction ?? null;
          if (effectorDecision === null) return result = unknown(cycle, 'INVALID_DECISION');
        }
      }
      const decision = cognitiveDecision ? cognitiveDecision.option === 'THINK'
        ? { choice: 'PRIVATE_NOTE' as const, option: 'THINK' as const, text: cognitiveDecision.payload.note }
        : cognitiveDecision.option === 'SPEAK' || cognitiveDecision.option === 'ASK'
          ? { choice: 'PUBLIC_TEXT' as const, option: cognitiveDecision.option, text: cognitiveDecision.payload.text }
          : { choice: 'NO_OUTPUT' as const, option: cognitiveDecision.option }
        : noteProtocol ? decodePrivateNoteChoice(final, maxNoteBytes)
        : rateProtocol ? rateDecision : protocol === SEVEN_PROTOCOL ? decodeSevenChoice(final) : decodeLiveChoice(final, cycle.mode);
      if (decision === null) return result = unknown(cycle, 'INVALID_DECISION');
      if (!decideCurrent(cycle)) return result = unknown(cycle, 'CURRENTNESS');
      diagnosticPhase(diagnostic, 'commit');
      if (streamed.committed) {
        if (firstClausePending !== null) await firstClausePending;
        perceptualDispatch = streamed.dispatch;
        if (perceptualDispatch === undefined) return result = unknown(cycle, 'CURRENTNESS');
        if (firstClauseTailFailed || !decideCurrent(cycle)) return result = unknown(cycle, 'CURRENTNESS');
        if (cognitiveDecision?.option !== 'SPEAK' && cognitiveDecision?.option !== 'ASK')
          return result = unknown(cycle, 'INVALID_DECISION');
        if (bodyControl !== null && cognitiveObserved) cognitiveObserved.bodyControl = sendBodyControl(cycle.id, cycle);
        if (cycle.mode === 'AWAY') state = 'PARTICIPATING';
        return result = Object.freeze({ kind: 'SELECTED', cycleId: cycle.id, option: cognitiveDecision.option,
          delivery: null, perception: perceptualDispatch });
      }
      if (perceptualProtocol && cognitiveDecision && (cognitiveDecision.option === 'SPEAK' || cognitiveDecision.option === 'ASK'
        || (cognitiveDecision.option === 'ACT' && (visualAction !== null || cognitiveDecision.payload.action === 'READ_MAIL')))) {
        const visual = cognitiveDecision.option === 'ACT' ? visualAction : null;
        const reading = cognitiveDecision.option === 'ACT' && visual === null, takingInput = reading || visual !== null;
        const selectedOption = cognitiveDecision.option;
        if (publication?.state === 'WITHDRAWN') {
          // The original inference completed. Close its request once, without publishing or
          // consuming the incoming hearing in the old perceptual snapshot.
          try {
            const completed = external(() => lifecycle!.completeNoOutput(cycle.id));
            if (completed !== undefined) { observeDenied(completed); throw new LiveChoiceHostError('CYCLE_REFUSED'); }
            cycle.terminalCompleted = true;
          } catch { return result = unknown(cycle, 'DURABLE_WRITE_FAILED'); }
          if (!decideCurrent(cycle)) return result = unknown(cycle, 'CURRENTNESS');
          return result = Object.freeze({ kind: 'REFUSED', cycleId: cycle.id, option: selectedOption, code: 'SUPERSEDED_BY_HEARING' });
        }
        if (takingInput ? !cycle.context!.allowInput : !cycle.context!.allowOutput) return result = unknown(cycle, 'OUTPUT_DISABLED');
        if (visual !== null && cycle.prepared!.visual?.availableActions.includes(visual.action) !== true)
          return result = unknown(cycle, 'CURRENTNESS');
        let action: PerceptualAction;
        if (visual !== null) action = { kind: 'visual', action: visual };
        else if (reading) action = { kind: 'read', item: (effectorDecision!.payloads.ACT as { action: 'READ'; item: string }).item };
        else action = { kind: 'output', option: cognitiveDecision.option as 'SPEAK' | 'ASK',
          utterance: effectorDecision!.payloads[cognitiveDecision.option as 'SPEAK' | 'ASK']! };
        // Request once and edge receipts are separate: handover is not a chat-delivery ACK.
        const deliveryId = deliveryForRequest(deliveryNamespace!, cycle.id);
        issuedDeliveryId = deliveryId;
        for (const commit of [deliveryLifecycle!.ready, deliveryLifecycle!.taken]) {
          external(() => commit(cycle.id, deliveryId));
          if (!decideCurrent(cycle)) return result = unknown(cycle, 'CURRENTNESS');
        }
        const guard = () => {
          if (!decideCurrent(cycle)) return false;
          const verdict = rootVerdict(takingInput ? 'TAKE_INPUT' : 'OUTPUT');
          return verdict === 'CURRENT' && decideCurrent(cycle);
        };
        if (!guard()) return result = unknown(cycle, 'CURRENTNESS');
        cycle.retainTaken = true;
        if (diagnostic?.v2) diagnostic.v2.commitEntered = true;
        perceptualDispatch = external(() => cognitive!.runtime.perception!.commit({ requestId: cycle.id,
          snapshot: cycle.perception!, action, selectedOption, validateBeforeSend: guardPublication(guard) }));
        // Consumed/unknown is intentional; never report 'completed without output' here.
        cycle.unknownAttempted = true;
        external(() => lifecycle!.unknown(cycle.id)); cycle.terminalCompleted = true;
        if (!decideCurrent(cycle)) return result = unknown(cycle, 'CURRENTNESS');
        if (reading && continuation === undefined && perceptualDispatch.readActionId && cognitiveObserved) {
          cognitiveObserved.continuation = Object.freeze({ kind: 'READ', parentId: cycle.id, selection,
            readActionId: perceptualDispatch.readActionId, context: cycle.context!, source: cycle.prepared!.source,
            body: cycle.body === undefined ? null : { capture: cycle.body.capture, valid: true }, fence, mode: cycle.mode,
            deadline: cycle.deadline!, physicalDeadline: cycle.physicalDeadline, controller: new AbortController() });
        }
        if (bodyControl !== null && cognitiveObserved) cognitiveObserved.bodyControl = sendBodyControl(cycle.id, cycle);
        if (!takingInput && cycle.mode === 'AWAY') state = 'PARTICIPATING';
        return result = Object.freeze({ kind: 'SELECTED', cycleId: cycle.id, option: cognitiveDecision.option,
          delivery: null, perception: perceptualDispatch });
      }
      if (cognitiveDecision?.option === 'ACT') {
        if (cognitiveDecision.payload.action === 'READ_MAIL') {
          if (!deferInput || cycle.inputTaken || cycle.context?.allowInput !== true) return result = unknown(cycle, 'CURRENTNESS');
          cycle.takeWindow = true; portDepth++;
          try {
            if (cycle.inbox === null) cycle.input = live.takeInput();
            else {
              if (interposer(binding, 'TAKE_INPUT').kind !== 'current') return result = unknown(cycle, 'CURRENTNESS');
              cycle.input = external(() => cycle.inbox!.takeInput());
            }
            cycle.inputTaken = cycle.input !== null; episodeInput = cycle.input;
          } finally { portDepth--; cycle.takeWindow = false; }
          if (!decideCurrent(cycle) || !cycle.inputTaken) return result = unknown(cycle, 'CURRENTNESS');
        } else {
          const selectedId = cognitiveDecision.payload.selectedId;
          if (!external(() => cognitive!.runtime.retain(selectedId, cycle.prepared!, () => decideCurrent(cycle))) || !decideCurrent(cycle))
            return result = unknown(cycle, 'CURRENTNESS');
        }
      }
      let cognitiveRecalled: import('./episode-memory-recall.ts').NativeRecallRanking | null = null;
      if (cognitiveDecision?.option === 'RECALL') {
        const query = cognitiveDecision.payload.query, sources = cycle.context!.cognitive!;
        if (!decideCurrent(cycle)) return result = unknown(cycle, 'CURRENTNESS');
        const remaining = Math.min(duration, Math.ceil(cycle.deadline! - highWater!),
          continuation === undefined ? duration : Math.ceil(cycle.physicalDeadline - processClock()));
        if (remaining <= 0) return result = unknown(cycle, 'TIMEOUT');
        let embeddingGateEntered = false;
        const embeddingGate = () => {
          if (embeddingGateEntered) { failCycle(cycle, 'FENCED'); return false; }
          embeddingGateEntered = true;
          embeddingAdmitted = decideCurrent(cycle);
          if (embeddingAdmitted && cognitive!.runtime.memoryFeelingEnabled) cognitive!.runtime.beginRecall(cycle.id, query);
          return embeddingAdmitted;
        };
        cognitiveRecalled = await bounded(cycle.controller.signal, remaining, signal => {
          cycle.signal = signal;
          embeddingAttempted = true;
          return RawOperationPermit.prototype.run.call(neural, signal,
            () => external(() => cognitive!.runtime.retrieve(cycle.id, query, sources, signal, embeddingGate))) as Promise<import('./episode-memory-recall.ts').NativeRecallRanking>;
        });
        if (!embeddingAdmitted || !decideCurrent(cycle)) return result = unknown(cycle, 'CURRENTNESS');
      }
      if (decision.choice === 'PUBLIC_TEXT' && cycle.privateNote?.previousDigest != null)
        return result = unknown(cycle, 'OUTPUT_DISABLED');
      if (lifecycle !== null && decision.choice === 'PUBLIC_TEXT' && deliveryLifecycle === null)
        return result = unknown(cycle, 'OUTPUT_DISABLED');
      if (rateDecision?.choice === 'PUBLIC_TEXT') {
        const use = cycle.body;
        if (!use || !decideCurrent(cycle) || !bodyTail(cycle, use))
          return result = unknown(cycle, 'CURRENTNESS');
        const projected = projectRate(use.capture, rateDecision.desiredRate);
        if (projected?.status !== 'available') {
          if (projected?.status !== 'unavailable' || !['no-profile', 'out-of-range'].includes(projected.reason)
            || !decideCurrent(cycle) || !bodyTail(cycle, use)) return result = unknown(cycle, 'CURRENTNESS');
          try {
            const completed = external(() => lifecycle!.completeNoOutput(cycle.id));
            if (completed !== undefined) { observeDenied(completed); throw new LiveChoiceHostError('CYCLE_REFUSED'); }
            cycle.terminalCompleted = true;
          } catch { return result = unknown(cycle, 'DURABLE_WRITE_FAILED'); }
          if (!decideCurrent(cycle) || !bodyTail(cycle, use)) return result = unknown(cycle, 'CURRENTNESS');
          return result = Object.freeze({ kind: 'REFUSED', cycleId: cycle.id, option: rateDecision.option,
            code: 'BODY_RATE_UNAVAILABLE' });
        }
        cycle.rate = { capture: use.capture, projection: projected, active: true, issued: false };
        if (!rateTail(cycle.rate)) return result = unknown(cycle, 'CURRENTNESS');
      }
      const recallAction = 'option' in decision && decision.option === 'RECALL' ? cycle.context?.recall : undefined;
      let recalled: readonly Readonly<SourceRef>[] | undefined;
      if (recallAction !== undefined) {
        try { recalled = external(() => recallAction.execute()); }
        catch { return result = unknown(cycle, 'CURRENTNESS'); }
        if (!decideCurrent(cycle)) return result = unknown(cycle, 'CURRENTNESS');
      }
      if (lifecycle !== null && decision.choice !== 'PUBLIC_TEXT') {
        try {
          const completed = external(() => lifecycle.completeNoOutput(cycle.id));
          if (completed !== undefined) { observeDenied(completed); throw new LiveChoiceHostError('CYCLE_REFUSED'); }
          cycle.terminalCompleted = true;
        } catch { return result = unknown(cycle, 'DURABLE_WRITE_FAILED'); }
        // A synchronous commit callback can close/revoke after durable finalization. The real
        // receipt remains complete, but no DECIDED or RAM participation transition is reported.
        if (!decideCurrent(cycle)) return result = unknown(cycle, 'CURRENTNESS');
      }
      if (perceptualProtocol) {
        if (diagnostic?.v2) diagnostic.v2.commitEntered = true;
        perceptualDispatch = external(() => cognitive!.runtime.perception!.commit({ requestId: cycle.id, snapshot: cycle.perception!,
          action: null, ...(cognitiveDecision === null ? {} : { selectedOption: cognitiveDecision.option }), validateBeforeSend: () => decideCurrent(cycle) }));
        if (!decideCurrent(cycle)) return result = unknown(cycle, 'CURRENTNESS');
      }
      if (decision.choice === 'PRIVATE_NOTE') {
        const use = cycle.privateNote, issuedAt = clockPeek?.();
        if (use === null || !cycle.terminalCompleted || issuedAt === undefined
          || issuedAt + PRIVATE_NOTE_LIFETIME_MS > Number.MAX_SAFE_INTEGER)
          return result = unknown(cycle, 'CURRENTNESS');
        const validUntil = Math.min(issuedAt + PRIVATE_NOTE_LIFETIME_MS, use.validUntil);
        const digest = createHash('sha256').update(JSON.stringify({ protocol: PRIVATE_NOTE_PROTOCOL,
          cycleId: cycle.id, text: decision.text, maxNoteBytes, validUntil,
          sources: use.sources.map(source => source.noteBinding) }), 'utf8').digest('hex');
        // Durable no-output completion and every original source must still hold at issuance.
        if (!decideCurrent(cycle) || clockPeek!() >= validUntil || !privateNoteTimeCurrent(cycle))
          return result = unknown(cycle, 'CURRENTNESS');
        const note = Object.freeze(Object.create(null)) as PrivateThinkNote;
        privateNoteSlot = Object.freeze({ handle: note, text: decision.text, digest, validUntil, fence: cycle.fence,
          sources: use.sources });
        if (perceptualProtocol && cognitive!.runtime.thinkContinuation && continuation === undefined && cognitiveObserved) {
          cognitiveObserved.continuation = Object.freeze({ kind: 'THINK', parentId: cycle.id, selection,
            snapshot: cycle.perception!, note, context: cycle.context!, source: cycle.prepared!.source,
            body: cycle.body === undefined ? null : { capture: cycle.body.capture, valid: true }, fence, mode: cycle.mode,
            deadline: cycle.deadline!, physicalDeadline: cycle.physicalDeadline, controller: new AbortController() });
        }
        return result = Object.freeze({ kind: 'SELECTED', cycleId: cycle.id, option: 'THINK', delivery: null, note });
      }
      if (cognitiveRecalled !== null) {
        const sources = cycle.context!.cognitive!, ranked = cognitiveRecalled;
        const query = cognitiveDecision?.option === 'RECALL' ? cognitiveDecision.payload.query : null;
        if (query === null) return result = unknown(cycle, 'CURRENTNESS');
        if (!decideCurrent(cycle)) return result = unknown(cycle, 'CURRENTNESS');
        const hits = ranked.episodeNavigation?.hits ?? ranked.hits;
        const candidates = external(() => sources.complete(hits.map(hit => hit.ref)));
        if (!decideCurrent(cycle)) return result = unknown(cycle, 'CURRENTNESS');
        const dayClaim = external(() => cognitive!.runtime.rememberRecall(cycle.id, query, ranked, sources, () => decideCurrent(cycle), cycle.perception));
        if (!decideCurrent(cycle)) return result = unknown(cycle, 'CURRENTNESS');
        return result = Object.freeze({ kind: 'SELECTED', cycleId: cycle.id, option: 'RECALL', delivery: null, candidates,
          ...(dayClaim === null ? {} : { dayClaim }) });
      }
      if (recallAction !== undefined && recalled !== undefined) {
        let candidates: RecallCandidates;
        try { candidates = external(() => recallAction.complete(recalled)); }
        catch { return result = unknown(cycle, 'CURRENTNESS'); }
        if (!localCurrent(cycle)) return result = unknown(cycle, 'CURRENTNESS');
        const at = clockPeek!();
        if (at < highWater! || at >= cycle.deadline! || processClock() >= cycle.physicalDeadline)
          return result = unknown(cycle, 'TIMEOUT');
        // complete() may block in original source/authority I/O. Recheck the captured
        // time windows without another callback, read, query or durable transition.
        if ((cycle.inboxTime && !cycle.inboxTime()) || (cycle.receipt && !cycle.receipt.timeCurrent()) || !privateNoteTimeCurrent(cycle))
          return result = unknown(cycle, 'CURRENTNESS');
        return result = Object.freeze({ kind: 'SELECTED', cycleId: cycle.id, option: 'RECALL', delivery: null, candidates });
      }
      let delivery: LiveOfferResult | null = null;
      if (decision.choice === 'PUBLIC_TEXT') {
        if (deliveryLifecycle !== null) {
          if (cycle.seven && !timedOffer) return result = unknown(cycle, 'DELIVERY_UNAVAILABLE');
          const deliveryId = deliveryForRequest(deliveryNamespace!, cycle.id);
          issuedDeliveryId = deliveryId; // The actual ready/taken argument, including when the offer never returns.
          for (const commit of [deliveryLifecycle.ready, deliveryLifecycle.taken]) {
            try {
              const written = external(() => commit(cycle.id, deliveryId));
              if (written !== undefined) { observeDenied(written); throw new LiveChoiceHostError('CYCLE_REFUSED'); }
            } catch { return result = unknown(cycle, 'DURABLE_WRITE_FAILED'); }
            if (!decideCurrent(cycle)) return result = unknown(cycle, 'CURRENTNESS');
          }
          const offer = Object.freeze({ operationId: deliveryId, text: decision.text });
          cycle.publishWindow = true; portDepth++;
          let offered: unknown;
          try {
            // Last external gate precedes entry. The actual service repeats its original OUTPUT gate.
            if (interposer(binding, 'OUTPUT').kind !== 'current') return result = unknown(cycle, 'CURRENTNESS');
            cycle.retainTaken = true; // offerEntered: consumption is no longer evidence of no effect.
            if (cognitiveProtocol) episodePublic = decision.text;
            if (rawObserved !== undefined) rawObserved.publicText = decision.text;
            if (diagnostic) diagnostic.publicOperationId = deliveryId;
            const originalAffect = cycle.prepared?.affectSource ?? null;
            if (cycle.bodyRequested || originalAffect !== null) {
              const originalBody = cycle.body, originalRate = cycle.rate;
              offered = timedOffer!(offer, () => bodyTail(cycle, originalBody)
                && (originalRate === undefined || rateTail(originalRate))
                && (originalAffect === null || originalAffect.timeCurrent()) && localCurrent(cycle));
            } else offered = cycle.seven ? timedOffer!(offer) : Reflect.apply(originalOffer, live, [offer]);
          } catch {
            if (!decideCurrent(cycle)) return result = unknown(cycle, 'CURRENTNESS');
            return result = unknown(cycle, 'DELIVERY_UNAVAILABLE');
          } finally { portDepth--; cycle.publishWindow = false; }
          delivery = deliveryFact(offered, binding, deliveryId);
          classifiedOffer = delivery;
          if (diagnostic) diagnostic.offer = delivery;
          if (delivery === null) {
            if (!decideCurrent(cycle)) return result = unknown(cycle, 'CURRENTNESS');
            return result = unknown(cycle, 'DELIVERY_UNAVAILABLE');
          }
          if (delivery.kind === 'NOT_SENT' || delivery.kind === 'CONFLICT') {
            cycle.retainTaken = false; cycle.unknownAttempted = true;
            try {
              const written = external(() => lifecycle!.unknown(cycle.id));
              if (written !== undefined) { observeDenied(written); throw new LiveChoiceHostError('CYCLE_REFUSED'); }
              cycle.terminalCompleted = true;
            } catch { return result = unknown(cycle, 'DURABLE_WRITE_FAILED'); }
          }
          if (!decideCurrent(cycle)) return result = unknown(cycle, 'CURRENTNESS');
          // Issue only from the actual native retained record plus this request's durable taken row.
          // Observed offer-entry text, UNKNOWN alone and an adapter's alleged result are insufficient.
          const source = cycle.context?.expression;
          if (expressionCapture && expressionPort && retainedOutput && source && source.refs.length > 0
            && cycle.context?.allowOutput === true && cycle.receipt === null && cycle.inbox === null
            && delivery.kind !== 'NOT_SENT' && delivery.kind !== 'CONFLICT') {
            const retained = retainedOutput(deliveryId, decision.text);
            const minimumTime = highWater!;
            const issuedRate = cycle.rate;
            const refuseProof = (): false => { if (issuedRate) issuedRate.active = false; return false; };
            const passive = () => {
              const valid = cycle.fence === fence && state === 'PARTICIPATING' && cycle.failure === null
                && !aborted(cycle.controller.signal) && expressionPort() && retained?.() === true
                && clockPeek !== null && clockPeek() >= minimumTime && clockPeek() < cycle.deadline!
                && processClock() < cycle.physicalDeadline && source.timeCurrent()
                && (issuedRate === undefined || rateTail(issuedRate));
              return valid || refuseProof();
            };
            const stillCurrent = () => {
              if (callbackDepth !== 0 || portDepth !== 0) { reentry(); return refuseProof(); }
              if (!passive()) return refuseProof();
              try {
                // Body sampling can call host code and revoke a memory source. Finish it before
                // the original receipt/root/source reads; the final Body check below is passive.
                if (issuedRate && (external(() => issuedRate.capture.current()) !== true || !passive())) return refuseProof();
                const receipt = external(() => deliveryLifecycle.requestReceipt(cycle.id));
                if (!passive()) return refuseProof();
                const row = record(receipt, ['state', 'reserved', 'deliveryId']);
                if (row.reserved !== true || row.deliveryId !== deliveryId
                  || (row.state !== 'taken' && row.state !== 'acknowledged')) return refuseProof();
                if (rootVerdict('OUTPUT') !== 'CURRENT' || !passive()) return refuseProof();
                if (external(() => source.current()) !== true) return refuseProof();
                return passive();
              } catch { return refuseProof(); }
            };
            if (retained && stillCurrent()) {
              // This same capture/projection now belongs to the retained native expression, not the
              // ephemeral BodyUse. Normal discard stays unchanged; every failure remains monotone.
              if (issuedRate) issuedRate.issued = true;
              expressionCapture.value = Object.freeze({ text: decision.text,
                cycleId: cycle.id, sessionId: binding.roomEpoch, turnId: deliveryId,
                run: binding.run, refs: source.refs, current: stillCurrent, timeCurrent: passive,
                ...(issuedRate === undefined ? {} : { speechRate: Object.freeze({ protocol: RATE_CHOICE_PROTOCOL,
                  desiredRate: issuedRate.projection.desiredRate, profile: issuedRate.projection.profile }) }) });
            }
          }
        } else {
          cycle.publishWindow = true; portDepth++;
          try { delivery = live.offerPublicText(Object.freeze({ operationId: cycle.id, text: decision.text })); }
          finally { portDepth--; cycle.publishWindow = false; }
          if (!timely(cycle)) return result = unknown(cycle, 'CURRENTNESS');
        }
        if ('option' in decision) return result = Object.freeze({ kind: 'SELECTED', cycleId: cycle.id, option: decision.option, delivery });
      } else if (decision.choice === 'UNAVAILABLE') {
        return result = Object.freeze({ kind: 'REFUSED', cycleId: cycle.id, option: decision.option, code: 'NO_BOUND_ACTION' });
      } else if (decision.choice === 'NO_OUTPUT') {
        if (decision.option === 'RECALL') return result = unknown(cycle, 'CURRENTNESS');
        if (cognitiveProtocol && !perceptualProtocol && decision.option === 'REST') state = 'AWAY';
        return result = Object.freeze({ kind: 'SELECTED', cycleId: cycle.id, option: decision.option, delivery: null });
      } else if (decision.choice === 'ENTER') state = 'PARTICIPATING';
      else if (decision.choice === 'LEAVE') state = 'AWAY';
      return result = Object.freeze({ kind: 'DECIDED', cycleId: cycle.id, choice: decision.choice, delivery });
    } catch (error) {
      const errorCode = error !== null && typeof error === 'object' && !isProxy(error)
        && Object.getPrototypeOf(error) === CoreError.prototype ? Object.getOwnPropertyDescriptor(error, 'code') : undefined;
      return result = cycle.accepted ? unknown(cycle,
        errorCode && Object.hasOwn(errorCode, 'value') && errorCode.value === 'INFERENCE_TIMEOUT' ? 'TIMEOUT' : 'RAW_FAILURE')
        : preflightFailure('UNAVAILABLE');
    } finally {
      conditional?.signal.removeEventListener('abort',abortConditional);
      firstClauseStop?.abort();
      if (firstClausePending !== null) await firstClausePending;
      preparationCleanup.release?.();
      try {
        diagnosticPhase(diagnostic, null);
        if (lifecycle !== null && cycle.claimed && !cycle.terminalCompleted && !cycle.retainTaken && !cycle.unknownAttempted) {
          try { observeDenied(external(() => lifecycle.unknown(cycle.id))); }
          catch { /* Original poisoned/PREPARED state is unresolved; never invent a terminal or retry. */ }
        }
        if ((!conditional || confirmedConditional) && bodyControl !== null && cognitiveProtocol && cycle.accepted && cognitiveObserved?.bodyControl === undefined && cognitiveObserved)
          cognitiveObserved.bodyControl = sendBodyControl(cycle.id, cycle);
        if (cognitive && cycle.prepared) {
          try { cognitive.runtime.finishIntraday(cycle.prepared, cycle.id, cycle.fence === fence && result.kind === 'SELECTED'); }
          catch { cognitive.runtime.invalidate(); }
        }
        discard(cycle);
        if (result.kind !== 'NOT_STARTED') {
          const metadata = result.kind === 'SELECTED' && (perceptualProtocol || 'perception' in result)
            ? Object.freeze({ kind: 'SELECTED' as const, cycleId: result.cycleId, option: result.option, delivery: null, protocol: EFFECTOR_DECISION_PROTOCOL })
            : result.kind === 'SELECTED' && (result.option === 'ACT' || (cognitiveProtocol && result.option === 'THINK'))
            ? Object.freeze({ kind: 'SELECTED' as const, cycleId: result.cycleId, option: result.option,
              delivery: null, protocol: DECISION_PROTOCOL })
            : result.kind === 'SELECTED' && result.option === 'THINK'
            ? Object.freeze({ kind: 'SELECTED' as const, cycleId: result.cycleId, option: 'THINK' as const,
              delivery: null, protocol: PRIVATE_NOTE_PROTOCOL as typeof PRIVATE_NOTE_PROTOCOL })
            : result.kind === 'SELECTED' && result.option === 'RECALL'
              ? Object.freeze({ kind: 'SELECTED' as const, cycleId: result.cycleId, option: 'RECALL' as const, delivery: null }) : result;
          lastCycle = Object.freeze({ cycleId: cycle.id, mode: cycle.mode, inputTaken: cycle.inputTaken, result: metadata });
          lastDeliveryId = cycle.claimed ? issuedDeliveryId : undefined;
          lastOffer = cycle.claimed ? classifiedOffer : null;
        }
        if (current === cycle) current = null;
        if (cognitiveProtocol && !perceptualProtocol && cognitive && cycle.claimed && cycle.fence === fence && lastCycle?.cycleId === cycle.id && episodeSources) {
          try {
            const receipt = external(() => cognitive.readReceipt());
            if (receipt && cycle.fence === fence) external(() => cognitive.runtime.recordEpisode({ cycle: lastCycle!, receipt,
              contextRefs: episodeSources!.refs, inputs: [],
              ...(episodeInput === null ? {} : { nativeInput: episodeInput }),
              ...(result.kind !== 'SELECTED' || episodePublic === null || !classifiedOffer
                || classifiedOffer.kind === 'NOT_SENT' || classifiedOffer.kind === 'CONFLICT'
                || !issuedDeliveryId || !retainedOutput?.(issuedDeliveryId, episodePublic) ? {} : { publicExpression: {
                cycleId: cycle.id, text: episodePublic, refs: episodeSources!.refs, delivery: classifiedOffer } }) },
              episodeInput === null ? null : inputSource));
          } catch { cognitive.runtime.invalidate(); }
        }
        // A synchronous pause/resume may precede this logical finally. Rebind its fresh
        // receipt episode only now; physical occupancy remains on the original permits.
        if (cognitive) { try { external(() => cognitive.logicalSettled()); } catch { cognitive.runtime.invalidate(); } }
        if (cognitiveObserved && (cycle.accepted || diagnostic)) {
          if (diagnostic?.v2) diagnostic.v2.returnedAtMs = processClock();
          const selected = result.kind === 'SELECTED' ? result : null;
          const currentRawEffort = currentRawProposal === null ? null : observeCurrentRaw(currentRawProposal, currentRawCapture, cycle.id, cycle.prepared?.messages);
          cognitiveObserved.value = Object.freeze({ semantics: 'NATIVE_COGNITIVE_HOST_RETURN_NOT_MODEL_QUALITY',
            effortProposal, rawEffortApplication: currentRawProposal?.request == null || !currentRawCapture.entered ? 'NOT_APPLIED_TO_RAW'
              : currentRawEffort?.application === 'OBSERVED_POST' ? 'OBSERVED_CURRENT_RAW_POST' : 'REQUESTED_CURRENT_RAW',
            selectedEffortArmId: effortProposal?.selectedArmId ?? null,
            executedEffortArmId: null, selectedOption: cognitiveDecision?.option ?? null,
            ...(currentRawEffort === null ? {} : { currentRawEffort }),
            execution: Object.freeze({ status: selected ? (perceptualDispatch?.commands.length ? 'EDGE_COMMANDS' : selected.delivery === null ? 'COMPLETED_NO_OUTPUT' : 'PUBLIC_OFFER')
              : result.kind === 'UNKNOWN' ? 'UNKNOWN' : 'NOT_SELECTED', option: selected?.option ?? null, delivery: selected?.delivery?.kind ?? null }),
            callsBefore: cognitiveCallsBefore, callsAfter: usage(), totalTokens: currentRawEffort?.totalTokens ?? null,
            outputTokens: currentRawEffort?.outputTokens ?? null,
            elapsedMonotonicMs: Math.max(0, processClock() - cycleStartedAt),
            embedding: Object.freeze({ kind: 'OFFLINE_LOCAL_BATCH', attempted: embeddingAttempted,
              admitted: embeddingAdmitted, neuralPendingAtReturn: active(neural) }),
            ...(diagnostic === null ? {} : { diagnostic: readCognitiveDiagnostic(diagnostic, cycle.perception) }) });
        }
        if (observed !== undefined) freezeObservedReturn(observed, result);
      } finally {
        if (cycle.prepared !== undefined) cognitive?.runtime.releaseVisualInput(cycle.prepared);
      }
    }
  }
  function reconcileReceipt(requestId: string): AnchoredLiveReceiptResult {
    const refused = (code: Extract<AnchoredLiveReceiptResult, { kind: 'UNKNOWN' }>['code']): AnchoredLiveReceiptResult =>
      Object.freeze({ kind: 'UNKNOWN', code });
    if (reconciling || callbackDepth !== 0 || portDepth !== 0) { reentry(); return refused('BUSY'); }
    if (current !== null) return refused('BUSY');
    if (!requestIdentifier(requestId)) return refused('INVALID_REQUEST');
    reconciling = true;
    const enteredFence = fence, currentOperation = (): boolean => fence === enteredFence;
    const unchanged = (receipt: SafetyReceipt): AnchoredLiveReceiptResult => Object.freeze({ kind: 'UNCHANGED', receipt });
    const matches = (receipt: SafetyReceipt, state: 'taken' | 'acknowledged', id?: string): boolean =>
      receipt !== null && receipt.state === state && receipt.reserved === true && typeof receipt.deliveryId === 'string'
      && UUID.test(receipt.deliveryId) && (id === undefined || receipt.deliveryId === id);
    const acknowledged = (receipt: SafetyReceipt): AnchoredLiveReceiptResult => Object.freeze({ kind: 'ACKNOWLEDGED',
      receipt: receipt as Readonly<{ state: 'acknowledged'; reserved: true; deliveryId: string }> });
    try {
      const receipt = external(() => deliveryLifecycle!.requestReceipt(requestId));
      if (!currentOperation()) return refused('CURRENTNESS');
      if (receipt === null || (receipt.state !== 'taken' && receipt.state !== 'acknowledged')) return unchanged(receipt);
      if (!matches(receipt, receipt.state)) return refused('INVALID_RECEIPT');
      if (receipt.state === 'acknowledged') return acknowledged(receipt);
      const deliveryId = receipt.deliveryId!;
      if (deliveryId !== deliveryForRequest(deliveryNamespace!, requestId)) return unchanged(receipt);
      const observed = external(() => Reflect.apply(originalReceipt, live, [deliveryId]));
      if (!currentOperation()) return refused('CURRENTNESS');
      if (observed === null) return unchanged(receipt);
      const fact = deliveryFact(observed, binding, deliveryId, true);
      if (fact === null) return refused('INVALID_RECEIPT');
      if (fact.kind === 'UNKNOWN') return unchanged(receipt);
      if (fact.kind !== 'CLIENT_REPORTED_RECEIVED') return refused('INVALID_RECEIPT');
      const before = external(() => deliveryLifecycle!.requestReceipt(requestId));
      if (!currentOperation() || !matches(before, 'taken', deliveryId)) return refused('CURRENTNESS');
      const written = external(() => deliveryLifecycle!.acknowledge(requestId, deliveryId));
      if (written !== undefined) { observeDenied(written); return refused(currentOperation() ? 'DURABLE_UNAVAILABLE' : 'CURRENTNESS'); }
      const after = external(() => deliveryLifecycle!.requestReceipt(requestId));
      if (!currentOperation()) return refused('CURRENTNESS');
      return matches(after, 'acknowledged', deliveryId) ? acknowledged(after) : refused('INVALID_RECEIPT');
    } catch {
      const result = refused(currentOperation() ? 'DURABLE_UNAVAILABLE' : 'CURRENTNESS');
      close();
      return result;
    }
    finally { reconciling = false; }
  }
  async function imageOnce(input:AnchoredImageOnceRequest):Promise<StaticImagePerceptionResult> {
    const refused=(code:string):StaticImagePerceptionResult=>Object.freeze({status:'NOT_STARTED',code});
    if(callbackDepth!==0||portDepth!==0||reconciling){reentry();return refused('BUSY');}
    if(state==='CLOSED')return refused('CLOSED');
    if(state==='PAUSED')return refused('PAUSED');
    if(current!==null||physicalBusy()||perceptualWaiting!==null)return refused('BUSY');
    if(image===null)return refused('IMAGE_DISABLED');
    if(state!=='PARTICIPATING')return refused('NOT_PARTICIPATING');
    let request:AnchoredImageOnceRequest;
    try {
      const r=record(input,['requestId','selection','requestJson','bytes','catalogJson','packetJson']);
      if(!requestIdentifier(r.requestId))invalid();
      request=Object.freeze(r) as AnchoredImageOnceRequest;
    }catch{return refused('INVALID_REQUEST');}
    const cycle:Cycle={id:request.requestId,mode:'PARTICIPATING',fence,controller:new AbortController(),seven:false,image:true,
      deadline:null,physicalDeadline:processClock()+duration,inboxTime:null,signal:null,accepted:false,failure:null,
      input:null,inbox:null,inputTaken:false,takeWindow:false,publishWindow:false,sendEntered:false,reserveSucceeded:false,
      sendAdmitted:false,context:null,privateNote:null,receipt:null,claimed:false,terminalCompleted:false,retainTaken:false,unknownAttempted:false};
    current=cycle;
    let captured:AnchoredImageCycleContext|null=null,claimAttempted=false,claimFailure:string|null=null;
    let outputGate:(()=>boolean)|null=null;
    const uncertain=(code:string):StaticImagePerceptionResult=>Object.freeze({status:'UNKNOWN',code:cycle.failure??code});
    try {
      const prior=external(()=>deliveryLifecycle!.requestReceipt(cycle.id));
      if(!localCurrent(cycle))return refused('AUTHORITY_DENIED');
      if(prior!==null)return refused('INTERACTION_TERMINATED');
      // Capture once for this cycle; prior receipt and budget-view episodes keep their original fence.
      const imagePortCurrent=capturePortCurrent?.()??null;
      const gate=(read:()=>void,tail:(wall:number)=>void):boolean=>{
        if(!localCurrent(cycle)||captured===null||clockPeek===null||imagePortCurrent===null)return false;
        try {
          const head=external(()=>captured!.head());
          if(!decideCurrent(cycle)||!memoryCurrent(cycle))return false;
          external(read);
          external(()=>captured!.refreshWindow());
          if(!decideCurrent(cycle))return false;
          if(external(()=>captured!.head())!==head){failCycle(cycle,'CURRENTNESS');return false;}
          // No Store call, ordinary clock or authorization callback after the head pin.
          const wall=captured.wall(),at=clockPeek();
          if(at<highWater!||at>=cycle.deadline!||processClock()>=cycle.physicalDeadline){failCycle(cycle,'TIMEOUT');return false;}
          if(!captured.current()||!captured.timeCurrent(wall)||!imagePortCurrent()||!localCurrent(cycle)){
            failCycle(cycle,'CURRENTNESS');return false;
          }
          tail(wall); // Original worker descriptors, native signals and image/source time limits.
          return localCurrent(cycle)&&imagePortCurrent()&&captured.current();
        }catch{failCycle(cycle,'CURRENTNESS');return false;}
      };
      const started=now();
      if(started===null||!localCurrent(cycle)||started+duration>Number.MAX_SAFE_INTEGER||clockPeek===null||imagePortCurrent===null)
        return refused('UNAVAILABLE');
      cycle.deadline=started+duration;
      if(!decideCurrent(cycle))return refused('AUTHORITY_DENIED');
      if(!memoryCurrent(cycle))return refused('MEMORY_DENIED');
      captured=external(()=>image.capture(request,external));
      cycle.context=captured.context;
      if(!decideCurrent(cycle))return refused('AUTHORITY_DENIED');
      const hooks:AnchoredImageHooks=Object.freeze({requestId:cycle.id,physicalDeadline:cycle.physicalDeadline,external,
        prepared(digest:string,read:()=>void,tail:(wall:number)=>void) {
          if(!gate(read,tail))throw new CoreError('IMAGE_CURRENTNESS');
          claimAttempted=true;
          privateNoteSlot=null; // Other explicit accepted work retires the one note before its original claim.
          try {
            const result=external(()=>lifecycle!.claim(cycle.id,Object.freeze({mode:cycle.mode,binding,
              memory:cycle.context!.memory,image:Object.freeze({requestDigest:digest})})));
            if(result!==undefined){observeDenied(result);throw new CoreError('DURABLE_WRITE_FAILED');}
            cycle.claimed=true;cycle.accepted=true;
          }catch(error){
            const code=error!==null&&typeof error==='object'&&!isProxy(error)&&Object.getPrototypeOf(error)===CoreError.prototype
              ? Object.getOwnPropertyDescriptor(error,'code')?.value:undefined;
            const failure:string=code==='INTERACTION_TERMINATED'||code==='INTERACTION_IDEMPOTENCY_CONFLICT'?code:'DURABLE_WRITE_FAILED';
            claimFailure=failure;throw new CoreError(failure);
          }
        },
        beforeProcess(read:()=>void,tail:(wall:number)=>void) {
          if(!finalSend(cycle,()=>gate(read,tail)))throw new CoreError('IMAGE_CURRENTNESS');
        },
        validate(read:()=>void,tail:(wall:number)=>void) {
          if(!gate(read,tail))throw new CoreError('IMAGE_CURRENTNESS');
        },
        beforeOutput(read:()=>void,tail:(wall:number)=>void) {
          outputGate=()=>gate(read,tail);
          if(!outputGate())throw new CoreError('IMAGE_CURRENTNESS');
        },
      });
      const operation=external(()=>captured!.create(calls,duration,hooks));
      const result=await operation.execute(cycle.controller.signal);
      if(claimFailure!==null&&!cycle.claimed){
        if(claimFailure==='INTERACTION_TERMINATED'||claimFailure==='INTERACTION_IDEMPOTENCY_CONFLICT')return refused(claimFailure);
        return uncertain(claimFailure);
      }
      if(result.status!=='COMPLETED')return claimAttempted?uncertain(result.code):refused(result.code);
      // Recheck after the async boundary, then finalize the original ledger and rebuild the gate.
      const check=outputGate as (()=>boolean)|null;
      if(!cycle.claimed||!cycle.reserveSucceeded||!cycle.sendAdmitted||check===null||!check())return uncertain('CURRENTNESS');
      try {
        const completed=external(()=>lifecycle!.completeNoOutput(cycle.id));
        if(completed!==undefined){observeDenied(completed);throw new CoreError('DURABLE_WRITE_FAILED');}
        cycle.terminalCompleted=true;
      }catch{return uncertain('DURABLE_WRITE_FAILED');}
      if(!check())return uncertain('CURRENTNESS');
      return result;
    }catch{return claimAttempted?uncertain('DURABLE_WRITE_FAILED'):refused('INVALID_REQUEST');}
    finally {
      if(cycle.claimed&&!cycle.terminalCompleted&&!cycle.unknownAttempted){
        cycle.unknownAttempted=true;
        try{observeDenied(external(()=>lifecycle!.unknown(cycle.id)));}catch{/* Preserve original PREPARED/poison; no replay. */}
      }
      try{if(captured)external(()=>captured!.close());}catch{/* Original outcome remains authoritative. */}
      discard(cycle);
      if(current===cycle)current=null;
      // Image work never rewrites choice metadata, participation or public delivery facts.
    }
  }
  return Object.freeze({
    ...(cognitive?.runtime.selfContextEnabled !== true ? {} : { readSelfContext(): CognitiveSelfSummary | null {
      const captured = selfRead;
      if (captured === null || readingSelf || callbackDepth !== 0 || portDepth !== 0 || reconciling
        || state === 'PAUSED' || state === 'CLOSED' || captured.fence !== fence) return null;
      readingSelf = true;
      try {
        if (!captured.current() || captured !== selfRead || captured.fence !== fence || isClosed()) return null;
        return captured.summary;
      } catch { return null; } finally { readingSelf = false; }
    } }),
    openBudgetView(): NativeBudgetViewSource {
      const source = Object.freeze(Object.create(null)) as NativeBudgetViewSource;
      const reader = createNativeBudgetReader({ budget, permits: [calls, transport, neural], external,
        runtime: () => ({ fence, generation: receiptGeneration, state, cycle: current, lastCycle,
          lastCycleResult: lastCycle?.result.kind ?? null,
          lastDeliveryState: lastCycle !== null && 'delivery' in lastCycle.result ? lastCycle.result.delivery?.kind ?? null : null }),
        enter: () => {
          if (callbackDepth !== 0 || portDepth !== 0 || reconciling) { reentry(); return false; }
          return true;
        },
        authority: () => ready && rootVerdict('DECIDE') === 'CURRENT' && !isClosed() && (portCurrent === null || portCurrent()),
      });
      nativeBudgetSources.set(source, reader); return source;
    },
    consider: (input?: WorkingStateSelection | AnchoredLiveChoiceRequest) => consider(input),
    retirePrivateNote() { privateNoteSlot = null; },
    advanceReceiptGeneration() { privateNoteSlot = null; receiptGeneration = {}; receiptEpisode = newReceiptEpisode(); return receiptEpisode; },
    ...(lifecycle === null ? {} : { receiptEpisode }),
    ...(deliveryLifecycle === null ? {} : { reconcileReceipt,imageOnce, enterNormalSleep, wakeFromSleep, advanceBodyControl, detachBodyForRunChange, bodyHandoffCurrent,
      fenceImageControlReentry(){if(current?.image&&callbackDepth!==0)reentry();},
      wakeOnce: (input: WakeOpportunityRequest) => consider(input, undefined, true),
      considerSeven: (input: AnchoredLiveChoiceRequest) => consider(input, SEVEN_PROTOCOL),
      async considerCognitive(input: CognitiveCycleRequest): Promise<CognitiveCycleResult> {
        const maxBytes = cognitive?.runtime.diagnosticMaxBytes ?? null;
        const captured = createCognitiveCapture(maxBytes);
        const result = await consider(input, cognitive?.runtime.perception ? EFFECTOR_DECISION_PROTOCOL : DECISION_PROTOCOL,
          false, undefined, undefined, false, captured) as CognitiveCycleResult;
        const first = captured.value === null && captured.bodyControl === undefined ? result : Object.freeze({ ...result,
          ...(captured.value === null ? {} : { observation: captured.value }),
          ...(captured.bodyControl === undefined ? {} : { bodyControl: captured.bodyControl }) });
        const parent = captured.continuation, perception = cognitive?.runtime.perception;
        if (parent === undefined || perception == null) return first;
        // READ and opt-in THINK share one child slot in this explicit opportunity. Each model call
        // still has a different durable request id and is charged by the original budget.
        // No timer launches another cycle, and restart never resumes this RAM continuation.
        perceptualWaiting = parent;
        let readWait: HostMonotonicInterval | null = null;
        const finish = (status: 'COMPLETED' | 'INTERRUPTED' | 'UNKNOWN' | 'NOT_CONTINUED', next?: CognitiveCycleResult): CognitiveCycleResult => {
          const continuationTiming = captured.diagnostic?.v2 === undefined ? {} : { continuationTiming: Object.freeze({ readWait }) };
          return parent.kind === 'THINK'
            ? Object.freeze({ ...first, ...continuationTiming, thinkContinuation: Object.freeze({ status: next === undefined ? 'NOT_CONTINUED' : 'RETURNED',
              ...(next === undefined ? {} : { result: next }) }) })
            : Object.freeze({ ...first, ...continuationTiming, readContinuation: Object.freeze({ status, ...(next === undefined ? {} : { result: next }) }) });
        };
        const intact = (): boolean => {
          if (parent.fence !== fence || state !== parent.mode || aborted(parent.controller.signal)
            || rootVerdict('DECIDE') !== 'CURRENT') return false;
          try {
            if (parent.body && external(() => parent.body!.capture.current()) !== true) return false;
            if (external(() => parent.source.current()) !== true || external(() => parent.context.validateCurrent()) !== true) return false;
            const at = clockPeek?.();
            return (parent.kind !== 'THINK' || privateNoteSlot?.handle === parent.note)
              && parent.fence === fence && state === parent.mode && !aborted(parent.controller.signal)
              && at !== undefined && at >= highWater! && at < parent.deadline && processClock() < parent.physicalDeadline
              && parent.source.timeCurrent() && (parent.body === null || bodySourceTime(parent.body));
          } catch { return false; }
        };
        try {
          if (!intact()) return finish('NOT_CONTINUED');
          const remaining = Math.min(Math.ceil(parent.deadline - clockPeek!()), Math.ceil(parent.physicalDeadline - processClock()));
          if (remaining <= 0) return finish('NOT_CONTINUED');
          let read: 'COMPLETED' | 'INTERRUPTED' | 'UNKNOWN' = 'COMPLETED';
          if (parent.kind === 'READ') {
            const waitStart = captured.diagnostic?.v2 === undefined ? null : processClock();
            try { read = await bounded(parent.controller.signal, remaining,
              signal => external(() => perception.waitRead(parent.readActionId, signal))); }
            catch { read = 'UNKNOWN'; }
            finally { if (waitStart !== null) readWait = Object.freeze({ startMs: waitStart, endMs: processClock() }); }
            if (read === 'UNKNOWN') return finish('UNKNOWN');
          }
          if (!intact()) return finish('NOT_CONTINUED');
          const requestId = (parent.kind === 'THINK' ? 'think-' : 'read-')
            + createHash('sha256').update(parent.parentId).digest('hex').slice(0, 48);
          const nextCapture = createCognitiveCapture(parent.kind !== 'THINK' && cognitive?.runtime.diagnosticVersion !== 'V2'
            ? null : maxBytes, parent.kind, parent.parentId, requestId);
          const next = await consider({ requestId, selection: parent.selection }, EFFECTOR_DECISION_PROTOCOL,
            false, undefined, undefined, false, nextCapture, parent) as CognitiveCycleResult;
          return finish(read, Object.freeze({ ...next, ...(nextCapture.value === null ? {} : { observation: nextCapture.value }),
            ...(nextCapture.bodyControl === undefined ? {} : { bodyControl: nextCapture.bodyControl }) }));
        } finally {
          if (perceptualWaiting === parent) perceptualWaiting = null;
          if (parent.body) parent.body.valid = false;
        }
      },
      considerSevenWithPrivateNote: (input: PrivateNoteChoiceRequest) => consider(input, PRIVATE_NOTE_PROTOCOL),
      considerSevenWithBody: (input: BodyChoiceRequest) => consider(input, SEVEN_PROTOCOL, false, undefined, undefined, true),
      async considerSevenForExpression(input: AnchoredLiveChoiceRequest): Promise<NativeExpressionResult> {
        const captured: { value: NativeCommittedExpression | null } = { value: null };
        const nativeResult = await consider(input, SEVEN_PROTOCOL, false, undefined, captured) as SevenCycleResult;
        const expression = captured.value;
        return Object.freeze({ nativeResult, expression: expression?.current() === true ? expression : null });
      },
      async considerSevenForBodyRateExpression(input: BodyChoiceRequest): Promise<NativeBodyRateExpressionResult> {
        const captured: { value: NativeCommittedExpression | null } = { value: null };
        const nativeResult = await consider(input, RATE_CHOICE_PROTOCOL, false, undefined, captured, true) as BodyRateCycleResult;
        const expression = captured.value;
        return Object.freeze({ nativeResult, expression: expression?.current() === true ? expression : null });
      },
      sevenObservationState() {
        let physicalPending: boolean | null = null;
        try { physicalPending = active(calls); } catch { /* Observation only. */ }
        return Object.freeze({ run: binding.run,
          routeGeneration: Object.freeze({ serverEpoch: binding.serverEpoch, roomEpoch: binding.roomEpoch,
            senderId: binding.senderId, channelId: binding.channelId, fence }),
          callsConsumed: observedUsage(), physicalPending });
      },
      async considerObserved(input: AnchoredLiveChoiceRequest): Promise<ConsiderHostReturnObservation> {
        const observed: ConsiderCapture = { ...createCaptureState(), kind: 'CONSIDER', returned: null };
        await consider(input, undefined, false, observed);
        return observed.returned!;
      },
      async considerSevenObserved(input: AnchoredLiveChoiceRequest): Promise<SevenHostReturnObservation> {
        const observed: SevenCapture = { ...createCaptureState(), kind: 'SEVEN', returned: null };
        await consider(input, SEVEN_PROTOCOL, false, observed);
        // Every original return path froze the capture before its logical Promise settled.
        return observed.returned!;
      } }),
    pause(): void {
      privateNoteSlot = null;
      cognitive?.runtime.clear();
      if (state === 'CLOSED') return;
      state = 'PAUSED'; fence++; portControl!('fence');
      if (perceptualWaiting) external(() => perceptualWaiting!.controller.abort());
      if (current !== null) failCycle(current, 'PAUSED');
    },
    resume(): void {
      if (state === 'CLOSED') return;
      if (callbackDepth !== 0 || portDepth !== 0) reentry();
      if (state === 'PAUSED') { state = 'AWAY'; fence++; }
    },
    close,
    snapshot,
  });
}
