import { captureAffectVoiceConfig, projectAffectVoice, NEUTRAL_AFFECT_VOICE } from './affect-voice-readout.ts';
import type { AffectVoiceConfig, AffectVoiceReadout, VoiceModulationCommand, VoiceModulationDelivery } from './affect-voice-readout.ts';
import { captureVisualSceneConfig, assertVisualSceneBinding, visualSceneRelationBound, visualSceneSpatialBound, VISUAL_SCENE_LIMITS, VISUAL_SCENE_V2_IFACE } from './visual-scene-contract.ts';
import type { VisualSceneConfig, VisualSceneRecord, VisualSceneObserved, VisualSceneView, VisualObjectSourceRef } from './visual-scene-contract.ts';
import { captureVisualSemanticConfig, assertVisualSemanticBinding } from './visual-semantic-contract.ts';
import type { VisualSemanticConfig, VisualSemanticRecord, VisualSemanticView } from './visual-semantic-contract.ts';
import { REINSPECTION_MAX_AGE_MS, suggestReinspection } from './visual-reinspection.ts';
import type { ScreenSample } from './visual-reinspection.ts';
import type { VisualFrame } from './visual-glance-contract.ts';
import { admittedPercept, summarizeHeardOrDone, summarizeScene } from './intraday-percepts.ts';
import type { IntradayPercept } from './intraday-percepts.ts';
import type { VisualNeuralSample } from './visual-neural-input.ts';
import { captureVisualGlanceConfig, captureVisualEnvelope, VISUAL_GLANCE_IFACE, VISUAL_GLANCE_LIMITS, visualObservationText } from './visual-glance-contract.ts';
import type { VisualGlanceConfig, VisualRecord, VisualResultRecord, VisualAttentionRecord, VisualEnvelope } from './visual-glance-contract.ts';
import { captureVisualAct } from './visual-glance-decision.ts';
import type { VisualAct, VisualGaze } from './visual-glance-decision.ts';
import { captureVisualOrientConfig, sameOrientChoice, VisualOrient } from './visual-orient.ts';
import type { OrientPlan, VisualOrientConfig } from './visual-orient.ts';
import { visualObservationForN2 } from './visual-neural-input.ts';
import type { RawTextContentPart } from './raw-image-content.ts';
import type { NativeVisualSituation } from './perceptual-cycle-port.ts';
import { takeLatentFirstSayHandover } from './latent-speech.ts';
import type { FirstSayPlayback } from './latent-speech.ts';
/** Internal Core composition: fixed perception -> original Host decision/guard -> independent body commands.
 * No model, device, network, inbox take or scheduler lives here. The Host owns PWS, budget and continuation.
 * Only journal-committed intents may leave Core; every send has its own final original Host guard. */
import { captureEdgeBodySummaryConfig, captureBodyControl, createEdgeBodySummaryBridge, BODY_SUMMARY_IFACE } from './edge-body-summary.ts';
import type { EdgeBodySummaryConfig, EdgeBodySummaryBridge, EdgeBodyControlReceipt } from './edge-body-summary.ts';
import type { BodyControl } from './core-body-control.ts';
import { createHash, randomBytes } from 'node:crypto';
import { isProxy } from 'node:util/types';
import { checkEffectorCommand, checkEyeReflexSettings, checkSpeechPreparationMessage, SPEECH_PREPARATION_IFACE, EDGE_IFACE, EYE_IFACE } from './edge-percept-contract.ts';
import type { EffectorCommand, EyeCommand, EyeRecord, LinkEchoRecord, LinkProbe, RecordRef, SayCommand, SpeechPreparationMessage, SpeechPreparationScope } from './edge-percept-contract.ts';
import { createEffectorLedgers } from './effector-ledger.ts';
import { captureCognitiveSelfNative } from './cognitive-self-projection.ts';
import type { CognitiveSelfNative } from './cognitive-self-projection.ts';
import type { OutstandingOutput, ReadingRow, SaidRow, WrittenRow } from './effector-ledger.ts';
import { passiveTimeReader, processClock, systemWall } from './passive-time.ts';
import type { AffectFeatureJournalEntry, BodyJournalEntry, EventEntry, EyeJournalEntry, HeardEntry, HistoryEntry, ReadEntry, Stamp, TaskFeedbackJournalEntry, VisualJournalEntry, VisualSceneJournalEntry, VisualSemanticJournalEntry } from './percept-history.ts';
import { committedLookReader } from './committed-look.ts';
import type { CommittedLookPort } from './committed-look.ts';
import { PerceptualJournal, PerceptualJournalError } from './perceptual-journal.ts';
import type { NativePerceptualSnapshot, NativePerceptualSituation, PerceptualAction, PerceptualCyclePort, PerceptualDispatch, PerceptualCommitObservation, SayContinuation } from './perceptual-cycle-port.ts';
import { PROMPT_CAPS, renderPerceptualText, visibleUnread } from './perceptual-renderer.ts';
import type { PerceptualView, PriorProcessing, VisualOutputBasis } from './perceptual-renderer.ts';
import { createSensoryIngress, readDirectedHearing } from './sensory-ingress.ts';
import type { Cue, DevFault, IngressPolicy, IngressResult, IngressSeen, SensoryIngress } from './sensory-ingress.ts';
import { bool, closedRecord, errorCode, fail, finite, label, probability } from './sensory-validation.ts';
import { captureEyeAttention, commitEyeAttention, createEyeState, readEyeState, reduceEyeState } from './eye-state.ts';
import type { EyeAttentionCapture, EyeEvent, EyeExpectation, EyeHabitClass, EyeReflexSettings, EyeScalarSource, EyeState } from './eye-state.ts';
import { captureToolRecordRef, captureDialogueRecordRef, traceTextDigest } from './memory-trace.ts';
import type { ToolRecordRef, DialogueRecordRef } from './memory-trace.ts';
import { denseEventForN2 } from './affect-feature-input.ts';
import type { NativeForecastCut, WakingLink } from './waking-native-forecast.ts';
import { captureAcousticBinding, createAcousticObservation, projectAcousticFeatures } from './affect-acoustic-input.ts';
import type { AcousticBinding, AcousticObservationOptions, AcousticObservationRead } from './affect-acoustic-input.ts';
import type { LiveNetworkN2Event, LiveNetworkN2Session } from './affect-live-network-n2.ts';
import { capturePhysiologyNeuralSample, physiologyNeuralEvent } from './physiology-neural-input.ts';
import type { PhysiologyNeuralSample } from './physiology-neural-input.ts';
import { decodeAmbientBinding, projectAmbientObservation } from './ambient-observation.ts';
import type { AmbientBinding, AmbientInputPath, AmbientJournalEntry } from './ambient-observation.ts';
import { projectNativeAffectEvent } from './affect-event-input.ts';
import type { AffectNativeFact, NativeAffectEvent } from './affect-event-input.ts';
import type { CommittedHistoryEntry, RecordStore } from './perceptual-journal.ts';
import { captureTaskFeedback, captureTaskFeedbackRecord, projectTaskFeedback, TASK_FEEDBACK_PROFILE } from './task-feedback-input.ts';
import type { TaskFeedbackRecord, TaskFeedbackProjection } from './task-feedback-input.ts';
import type { ActionValueGoal } from './cognitive-action-value.ts';
import { DECISION_OPTIONS } from './cognitive-decision-codec.ts';
import type { DecisionOption } from './cognitive-decision-codec.ts';

export type AffectFeaturePerceptionConfig = Readonly<{ mode: 'record' | 'perception' }> | Readonly<{ mode: 'acoustic' } & AcousticBinding>;
/** Capture trusted local policy before any assembly or clock callback; never a wire option. */
export function captureAffectFeaturePerceptionConfig(value: unknown): AffectFeaturePerceptionConfig | undefined {
  if (value === undefined) return undefined;
  const item = closedRecord(value, ['mode'], ['sourceVersions', 'maxAgeMs'], 'AFFECT_FEATURE_MODE');
  if (item.mode === 'acoustic') return Object.freeze({ mode: item.mode, ...captureAcousticBinding(item.sourceVersions, item.maxAgeMs) });
  if (Object.keys(item).length !== 1) fail('AFFECT_FEATURE_MODE');
  if (item.mode !== 'record' && item.mode !== 'perception') fail('AFFECT_FEATURE_MODE');
  return Object.freeze({ mode: item.mode });
}

export type PerceptualCycleOptions = Readonly<{
  instanceDirectory: string; journalId: string; anchorDirectory?: string; body: Readonly<{ body_id: string; label: string }>;
  send(command: EffectorCommand): 'handed_over' | 'not_sent';
  /** Native instance/consent identity for locally permitted transient classification. */
  intradayScope?(): string;
  bindIntradayJournal?(journal: IntradayJournal): void;
  committedLook?: CommittedLookPort;
  captureIntradayPercepts?: true;
  retainIntradayPercept?: import('./intraday-percepts.ts').IntradayRetention;
  /** Separate non-action snapshot; never enters the effector/nonce ledger. */
  voiceModulation?: AffectVoiceConfig;
  sendVoiceModulation?(command: VoiceModulationCommand): 'handed_over' | 'not_sent';
  /** Disposable next-SAY computation, independent of the command/receipt journal. */
  speechPreparation?: true;
  functionalFloor?: true;
  sendSpeechPreparation?(message: SpeechPreparationMessage): 'handed_over' | 'not_sent';
  /** Called only for the original journaled first SAY, before its final Host guard. */
  bindFirstReply?(requestId: string, command: SayCommand): void;
  finishListeningScope?(requestId: string): void;
  /** Seconds, as in PR167. Custom clocks must have a passiveTimeReader registration. */
  clock?: () => number; monotonic?: () => number; policy?: Partial<IngressPolicy>;
  observationVersion?: 'V2';
  /** Trusted record-only observer. Called only after a successful original transaction; never on recovery. */
  affectEventSink?(facts: readonly AffectNativeFact[]): void;
  /** Separate numeric observation of committed features; never a label or a network opt-in. */
  affectFeatureSink?(entries: readonly AffectFeatureJournalEntry[]): void;
  /** Absent preserves perception. Record keeps original feature admission/journal/sink, without neural projection. */
  affectFeatures?: AffectFeaturePerceptionConfig;
  /** Optional separate numeric N2 observation. No access to the decision's representation or authority. */
  acousticObservation?: AcousticObservationOptions;
  acousticChoiceInput?: Readonly<{ wake(): WakingLink | null; clear(): void }>;
  acousticObservationSink?(read: AcousticObservationRead, bodySleeping: boolean, bodyWakeMs: number): void;
  /** Opt-in RAM projection for the learned network; shares the original V2 committed facts. */
  affectNetwork?: true | 'n2';
  /** Trusted task-observer input, in the original journal. Not a wire report or model output. */
  taskFeedback?: true;
  /** Original internal owner; no wire input or new model opportunity. */
  physiology?: true;
  /** Absent mode keeps perception; record stores without prompt or neural projection. */
  ambient?: Readonly<{ binding: AmbientBinding; inputPath: AmbientInputPath; maxAgeMs: number;
    mode?: 'record' | 'perception' }>;
  /** Trusted engineering opt-in. No model eye actions or automatic opportunities. */
  visualGlance?: VisualGlanceConfig;
  visualOrient?: VisualOrientConfig;
  /** Periodic metadata only; never enables LOOK, media, weights or an opportunity. */
  visualScene?: VisualSceneConfig;
  /** Asynchronous single-capture estimates; no images, neural measurements or opportunities. */
  visualSemantic?: VisualSemanticConfig;
  eyes?: Readonly<{ clock: string; motion_threshold: EyeScalarSource }>;
  /** Explicit engineering calibration and exact live collector identity. */
  interoception?: EdgeBodySummaryConfig;
}>;
export type EyeEngineeringInput = Extract<EyeEvent, { kind: 'sleep' | 'arousal' | 'expectation' }>;
export type NativeEyeRead = ReturnType<typeof readEyeState> & Readonly<{
  binding: EyeState['binding']; attention: EyeAttentionCapture; ingressMaxSeq: number | null;
  command: (NonNullable<EyeState['command']> & Readonly<{ state: DispatchState }>) | null;
  expectations: EyeState['expectations']; diagnostics: Readonly<{ selfCausedCount: number; repeatsMismatchCount: number }>;
}>;
export type NativeEyes = Readonly<{
  read(): NativeEyeRead;
  /** Always labelled engineering. Expectation times MUST be Core monotonic seconds. */
  inject(event: EyeEngineeringInput): NativeEyeRead;
  /** Optional reflex A/H are engineering settings, not evidence of current A/H.
   * q fields must stay null: v0.4 cannot invalidate a remote q on a clock step. */
  command(input: Readonly<{ requestId: string; kind: 'close_eyes' | 'open_eyes'; reason?: string;
    determined?: boolean; reflex?: EyeReflexSettings }>): PerceptualDispatch;
}>;
export type NativeEdgeBodyState = Readonly<Pick<EdgeBodySummaryBridge, 'owner' | 'expected' | 'channels' | 'clock'> & {
  send(packet: BodyControl, validateBeforeSend: () => boolean): 'handed_over' | 'not_sent' | 'unknown';
  read(): ReturnType<EdgeBodySummaryBridge['read']> & Readonly<{ lastControl: EdgeBodyControlReceipt | null }>;
}>;
export type PerceptualTaskFeedbackResult = Readonly<{ outcome: 'ADMITTED' | 'DUPLICATE';
  networkInput: 'ELIGIBLE' | 'NOT_CURRENT'; record: TaskFeedbackRecord }>;
export type PerceptualCycle = Readonly<{
  port: PerceptualCyclePort; receive(record: unknown): IngressResult; probe(): LinkProbe; close(): void;
  eyes?: NativeEyes;
  bodyState?(): NativeEdgeBodyState;
  observeTaskFeedback?(input: unknown): PerceptualTaskFeedbackResult;
  currentTaskGoal?(): ActionValueGoal | null;
  observePhysiology?(sample: PhysiologyNeuralSample): 'APPLIED' | 'DUPLICATE';
  physicalPending(): boolean;
  publishVoiceModulation?(): VoiceModulationDelivery;
}>;
export type PerceptualMemoryInput = Readonly<{ record: ToolRecordRef; content: string; speaker?: 'her' }>;
const memoryReaders = new WeakMap<PerceptualCycle, (historyIndex: number) => PerceptualMemoryInput | null>();
export type PerceptualDaySource = Readonly<{ sequence: number; historyIndex: number; record: ToolRecordRef | null;
  basis: 'HEARD_ASR_HYPOTHESIS' | 'READ_TEXT' | 'ACTUALLY_SAID' | 'CONFIRMED_WRITING' | 'NO_ELIGIBLE_TEXT' | 'OUTSIDE_TRACE_LIMIT';
  confidence: number | null; outcome: string | null;
  readRange: Readonly<Pick<ReadEntry, 'from' | 'upto' | 'total' | 'complete'>> | null }>;
type DayRange = Readonly<{ fromMs: number; untilMs: number; afterSequence: number; throughSequence: number | null; limit: number }>;
type DaySourcePage = Readonly<{ throughSequence: number; rows: readonly PerceptualDaySource[] }>;
type DayUse = import('./intraday-buffer.ts').IntradayRehearsal & Readonly<{ scope: string; lookup: string; consumer: string }>;
export type IntradayJournal = Readonly<{
  journalId: string; bodyId: string;
  uses(fromMs: number, asOfMs: number): readonly DayUse[];
  percepts(fromMs: number, throughMs: number, id?: string): readonly IntradayPercept[];
  withhold(id: string, eligible: (event: IntradayPercept) => boolean): void;
  consumed(rows: readonly Omit<DayUse, 'scope'>[]): void;
  cue(snapshot: NativePerceptualSnapshot): { words: {text: string; ref: RecordRef} | null; frame: VisualResultRecord | null } | null;
  visual(record: ToolRecordRef): VisualResultRecord | null;
}>;
const intradayOwners = new WeakMap<IntradayJournal, PerceptualCycle>();
export function isIntradayJournalOwner(cycle: PerceptualCycle, journal: IntradayJournal): boolean {
  return intradayOwners.get(journal) === cycle;
}
const dayReaders = new WeakMap<PerceptualCycle, (range: DayRange) => DaySourcePage>();
/** Locator metadata only, sourced from the same live native owner. Reading the text is a separate operation. */
export function readPerceptualDaySources(cycle: PerceptualCycle, range: DayRange): DaySourcePage {
  const read = dayReaders.get(cycle);
  if (read === undefined) fail('PERCEPTUAL_MEMORY_OWNER_REQUIRED');
  const input = closedRecord(range, ['fromMs', 'untilMs', 'afterSequence', 'throughSequence', 'limit']);
  return read({ fromMs: input.fromMs as number, untilMs: input.untilMs as number,
    afterSequence: input.afterSequence as number, throughSequence: input.throughSequence as number | null, limit: input.limit as number });
}
/** Native owner identity is required on every read. A serialized reader, ToolRecordRef or copied
 * cycle cannot become a capability after restart. Only committed heard/read and actual own-output receipts are exposed. */
export function readPerceptualMemoryInput(cycle: PerceptualCycle, historyIndex: number): PerceptualMemoryInput | null {
  const read = memoryReaders.get(cycle);
  if (read === undefined) fail('PERCEPTUAL_MEMORY_OWNER_REQUIRED');
  if (!Number.isSafeInteger(historyIndex) || historyIndex < 0) fail('PERCEPTUAL_MEMORY_SELECTION');
  return read(historyIndex);
}
export type PerceptualDialogue = Readonly<{
  journalId: string; fromHistoryIndex: number; untilHistoryIndex: number;
  turns: readonly Readonly<{ record: DialogueRecordRef; speaker: 'partner' | 'her'; content: string;
    language: string | null; outcome: string | null; confidence: number | null;
    addressed: 'to_her' | 'unknown' | null }>[];
  excluded: readonly Readonly<{ historyIndex: number; reason: string }>[];
}>;
const dialogueReaders = new WeakMap<PerceptualCycle, (input: Readonly<{
  fromHistoryIndex: number; untilHistoryIndex: number | null;
}>) => PerceptualDialogue>();
/** One synchronous snapshot of the original committed history. Null freezes its current tail;
 * rereading an explicit interval neither consumes history nor follows later receipts. */
export function readPerceptualDialogue(cycle: PerceptualCycle, input: Readonly<{
  fromHistoryIndex: number; untilHistoryIndex: number | null;
}>): PerceptualDialogue {
  const read = dialogueReaders.get(cycle);
  if (read === undefined) fail('PERCEPTUAL_MEMORY_OWNER_REQUIRED');
  const value = closedRecord(input, ['fromHistoryIndex', 'untilHistoryIndex']);
  const from = value.fromHistoryIndex, until = value.untilHistoryIndex;
  if (!Number.isSafeInteger(from) || (from as number) < 0 || (until !== null
    && (!Number.isSafeInteger(until) || (until as number) < (from as number)))) fail('PERCEPTUAL_MEMORY_SELECTION');
  return read({ fromHistoryIndex: from as number, untilHistoryIndex: until as number | null });
}
// Only the exact live continuation receives the original hearing cut. Cold/replayed rows have no capability.
const thinkingHearing = new WeakMap<SayContinuation, AbortSignal>();
export function nativeThinkingContinuationSignal(continuation: SayContinuation): AbortSignal | undefined {
  return thinkingHearing.get(continuation);
}
export type NativePerceptualLink = Readonly<{ bodyId: string; session: string; generation: number; current(): boolean }>;
export type NativePerceptualSpeech = 'idle' | 'in_progress' | 'unknown';
export type NativePerceptualAffectSession = Readonly<{ startMs: number; timeBasis: 'CORE_MONOTONIC_MS' }>;
export type NativePerceptualAffect = Readonly<{ startMs: number; asOfMs: number;
  events: readonly NativeAffectEvent[]; n2Events?: readonly (NativeAffectEvent | LiveNetworkN2Event)[]; overflow: boolean }>;
export type NativeAffectContinuousOwner = Readonly<{
  measurementProfile?: 'source-sample-v1'; taskFeedbackProfile?: typeof TASK_FEEDBACK_PROFILE;
  physiologyProfile?: 'P16-v1'; ambientProfile?: 'A12-v1'; visualProfile?: 'V12-frame-v1';
  wakingForecast?: Readonly<{
    captureDispatch(): (() => boolean) | null;
    consume(input: Readonly<{ events: readonly NativeAffectEvent[]; asOfMs: number; overflow: boolean }>): void;
    capture(asOfMs: number): NativeForecastCut | null }>;
  consume(input: NativePerceptualAffect): void; capture(asOfMs: number): LiveNetworkN2Session | null;
  /** Pure native state read. Must not call capture/readLiveNetworkN2 or advance time. */
  peekVoice?(): LiveNetworkN2Session | null;
}>;
export type NativeAffectContinuousRead = Readonly<{ session: LiveNetworkN2Session | null; asOfMs: number; eventCount: number;
  forecastCut?: NativeForecastCut | null }>;
export type NativeAffectContinuousBinding = Readonly<{ read(snapshot: NativePerceptualSnapshot): NativeAffectContinuousRead | null; close(): void }>;
type NativePortRead = Readonly<{
  wakingLink(): WakingLink | null;
  bodySleep(asleep: boolean): void; link(): NativePerceptualLink | null; speech(): NativePerceptualSpeech | null;
  clockBounds(session: string, clock: string, t: number): Readonly<{ lo: number; hi: number }> | null;
  affectSession(): NativePerceptualAffectSession | null;
  bindContinuous(owner: NativeAffectContinuousOwner): NativeAffectContinuousBinding | null;
  consumeAffect(snapshot: NativePerceptualSnapshot, measurementProfile?: 'source-sample-v1',
    taskFeedbackProfile?: typeof TASK_FEEDBACK_PROFILE): NativePerceptualAffect | null;
  taskGoal(snapshot: NativePerceptualSnapshot): ActionValueGoal | null | undefined;
  taskValueMayEnd(snapshot: NativePerceptualSnapshot): boolean;
  situation(snapshot: NativePerceptualSnapshot): NativePerceptualSituation | null;
  self(snapshot: NativePerceptualSnapshot): CognitiveSelfNative | null;
  visual(snapshot: NativePerceptualSnapshot): NativeVisualSituation | null;
  takeVisual(snapshot: NativePerceptualSnapshot): readonly RawTextContentPart[] | null;
  commit(requestId: string, snapshot?: NativePerceptualSnapshot): PerceptualCommitObservation | null }>;
const nativePorts = new WeakMap<PerceptualCyclePort['capture'], NativePortRead>();
function nativePortRead(port: PerceptualCyclePort): NativePortRead | undefined {
  if (port === null || typeof port !== 'object' || isProxy(port)) return undefined;
  const descriptor = Object.getOwnPropertyDescriptor(port, 'capture');
  return descriptor && Object.hasOwn(descriptor, 'value') && typeof descriptor.value === 'function'
    ? nativePorts.get(descriptor.value as PerceptualCyclePort['capture']) : undefined;
}
/** Native Body mode takes effect before transport. A wake with accumulated eye events records one summary. */
export function projectNativeBodyVisualSleep(port: PerceptualCyclePort | null | undefined, asleep: boolean): void {
  if (port != null) nativePortRead(port)?.bodySleep(asleep);
}

/** The original producer holds raw images in RAM, never in the serialized snapshot or journal. */
export function readNativeVisualSituation(port: PerceptualCyclePort, snapshot: NativePerceptualSnapshot): NativeVisualSituation | null {
  return nativePortRead(port)?.visual(snapshot) ?? null;
}
export function takeNativeVisualInput(port: PerceptualCyclePort, snapshot: NativePerceptualSnapshot): readonly RawTextContentPart[] | null {
  return nativePortRead(port)?.takeVisual(snapshot) ?? null;
}
/** Original capture-function identity survives the trusted runtime's own-data port copy.
 * Pure native RAM/passive-clock inspection: no probe, I/O, listener, session grant or delivery proof. */
export function captureNativePerceptualLink(port: PerceptualCyclePort): NativePerceptualLink | null {
  return nativePortRead(port)?.link() ?? null;
}
export function captureNativeWakingLink(port: PerceptualCyclePort): WakingLink | null {
  return nativePortRead(port)?.wakingLink() ?? null;
}
/** Original default processClock LinkEcho bounds in monotonic seconds. Custom clock domains return null.
 * Read-only; no fresh observation or renewed TTL. */
export function readNativePerceptualClockBounds(port: PerceptualCyclePort, session: string, clock: string,
  t: number): Readonly<{ lo: number; hi: number }> | null {
  return nativePortRead(port)?.clockBounds(session, clock, t) ?? null;
}
/** Unsettled SAY work only. Neither in_progress nor unknown proves that a speaker is playing. */
export function readNativePerceptualSpeech(port: PerceptualCyclePort): NativePerceptualSpeech | null {
  return nativePortRead(port)?.speech() ?? null;
}

/** Reads only the original capture's metadata; never samples the later live body. */
export function readNativePerceptualSituation(port: PerceptualCyclePort, snapshot: NativePerceptualSnapshot): NativePerceptualSituation | null {
  return nativePortRead(port)?.situation(snapshot) ?? null;
}
/** Original captured cut only; no new journal read, clock sampling or consumption. */
export function readNativePerceptualSelf(port: PerceptualCyclePort, snapshot: NativePerceptualSnapshot): CognitiveSelfNative | null {
  return nativePortRead(port)?.self(snapshot) ?? null;
}

/** Original construction sample only. Shared by recording and network consumption; no clock read,
 * capture, queue consumption, journal recovery or callback. A reopened cycle has a new origin. */
export function readNativePerceptualAffectSession(port: PerceptualCyclePort): NativePerceptualAffectSession | null {
  return nativePortRead(port)?.affectSession() ?? null;
}

/** Consumes only this original snapshot's committed event cut, after context compilation succeeds.
 * Later facts stay pending. No journal coverage, clock read, callback, grant or cold replay. */
export function consumeNativePerceptualAffect(port: PerceptualCyclePort, snapshot: NativePerceptualSnapshot,
  measurementProfile?: 'source-sample-v1', taskFeedbackProfile?: typeof TASK_FEEDBACK_PROFILE): NativePerceptualAffect | null {
  return nativePortRead(port)?.consumeAffect(snapshot, measurementProfile, taskFeedbackProfile) ?? null;
}

/** One original neural owner advances post-COMMIT; captures freeze its immutable session. */
export function bindNativePerceptualAffectContinuous(port: PerceptualCyclePort,
  owner: NativeAffectContinuousOwner): NativeAffectContinuousBinding | null {
  return nativePortRead(port)?.bindContinuous(owner) ?? null;
}

/** Task meaning frozen with this same original capture. Undefined is a legacy/non-native owner. */
export function readNativePerceptualTaskGoal(port: PerceptualCyclePort, snapshot: NativePerceptualSnapshot): ActionValueGoal | null | undefined {
  return nativePortRead(port)?.taskGoal(snapshot);
}

/** A known current-goal outcome allows the trusted task owner to end its value horizon.
 * An unsuccessful attempt does not itself terminate a retryable goal. No provenance is removed. */
export function canEndNativePerceptualTaskValue(port: PerceptualCyclePort, snapshot: NativePerceptualSnapshot): boolean {
  return nativePortRead(port)?.taskValueMayEnd(snapshot) ?? false;
}

/** Original journal's RAM index only; no capture, commit, I/O, grant or replay. */
export function readNativePerceptualCommit(port: PerceptualCyclePort, requestId: string,
  snapshot?: NativePerceptualSnapshot): PerceptualCommitObservation | null {
  return nativePortRead(port)?.commit(requestId, snapshot) ?? null;
}
type DispatchState = PerceptualDispatch['commands'][number]['state'];
type ReadOutcome = Awaited<ReturnType<PerceptualCyclePort['waitRead']>>;
type CycleRow = Readonly<{
  requestId: string; cycle: number; digest: string; historyCut: number; eventCut: number;
  commands: readonly EffectorCommand[]; selectedOption?: DecisionOption; taskGoal?: ActionValueGoal | null;
  /** Only refs actually present in the whole captured prompt, not raw event cuts. */
  coveredEyeRefs?: readonly RecordRef[];
  /** Actual same-call image metadata, only when this snapshot consumed images and chose an output. */
  visualMetadataSha256?: string;
  firstClause?: true;
}>;
/** A bounded continuation of one original choice, in its original journal stream. */
type CycleAppendRow = Readonly<{ appendTo: string; cycle: number; segment: 1; commands: readonly SayCommand[] }>;
type DispatchRow = Readonly<{ requestId: string; actionId: string; state: DispatchState }>;
type AffectQueuedEvent = Readonly<{ index: number; event: NativeAffectEvent | null; dense?: LiveNetworkN2Event;
  measuredDense?: LiveNetworkN2Event; task?: TaskFeedbackProjection; direct?: LiveNetworkN2Event; generation?: number }>;
type VisualRamFrame = { readonly record: VisualResultRecord; content: readonly RawTextContentPart[] | null;
  readonly arrivalMs: number; readonly ageMs: number; readonly generation: number };
type Captured = Readonly<{
  hearingSignal?: AbortSignal;
  cueWords?: {text: string; ref: RecordRef};
  session: string | null; generation: number; historyCut: number; eventCut: number; taskGoal?: ActionValueGoal | null;
  taskValueMayEnd?: boolean;
  offered: ReadonlyMap<string, Cue>;
  situation: NativePerceptualSituation;
  self: CognitiveSelfNative;
  eyes?: EyeAttentionCapture;
  visual?: NativeVisualSituation;
  visualFrame?: VisualRamFrame;
  continuous?: NativeAffectContinuousRead & Readonly<{ owner: NativeAffectContinuousOwner }>;
  affect?: Readonly<{ asOfMs: number; cut: number; overflow: boolean;
    events: readonly AffectQueuedEvent[] }>;
}>;
const hash = (value: string) => createHash('sha256').update(value).digest('hex');
const refused = (code: string): IngressResult => Object.freeze({ outcome: 'REFUSED', code, salient: null });
const fresh = () => randomBytes(16).toString('hex');
const EARLIER_LIMIT = 12, UNKNOWN_VISIBLE_SECONDS = 600;

export function createPerceptualCycle(options: PerceptualCycleOptions): PerceptualCycle {
  if (options.observationVersion !== undefined && options.observationVersion !== 'V2') fail('PERCEPTUAL_OBSERVATION_VERSION');
  const observeCommits = options.observationVersion === 'V2';
  if (options.functionalFloor !== undefined && options.functionalFloor !== true) fail('FUNCTIONAL_FLOOR_CONFIG');
  let hearingCut = options.functionalFloor ? new AbortController() : null;
  const preparationDescriptor = Object.getOwnPropertyDescriptor(options, 'speechPreparation');
  if (preparationDescriptor !== undefined && (!Object.hasOwn(preparationDescriptor, 'value') || !preparationDescriptor.enumerable
    || preparationDescriptor.value !== true)) fail('SPEECH_PREPARATION_CONFIG');
  const preparationEnabled = preparationDescriptor !== undefined, sendPreparation = options.sendSpeechPreparation;
  const bindFirstReply = options.bindFirstReply, finishListeningScope = options.finishListeningScope;
  if (finishListeningScope !== undefined && (!options.functionalFloor || typeof finishListeningScope !== 'function')) fail('FUNCTIONAL_FLOOR_CONFIG');
  if (bindFirstReply !== undefined && typeof bindFirstReply !== 'function') fail('FIRST_REPLY_BIND_PORT');
  if ((sendPreparation !== undefined && typeof sendPreparation !== 'function')
    || (preparationEnabled && typeof sendPreparation !== 'function')) fail('SPEECH_PREPARATION_PORT');
  const voiceDescriptor = Object.getOwnPropertyDescriptor(options, 'voiceModulation');
  if (voiceDescriptor !== undefined && (!Object.hasOwn(voiceDescriptor, 'value') || !voiceDescriptor.enumerable)) fail('AFFECT_VOICE_CONFIG');
  const voiceConfig = captureAffectVoiceConfig(voiceDescriptor?.value), sendVoice = options.sendVoiceModulation;
  if (voiceConfig !== undefined && !observeCommits) fail('PERCEPTUAL_OBSERVATION_VERSION');
  if (sendVoice !== undefined && typeof sendVoice !== 'function') fail('AFFECT_VOICE_PORT');
  const affectFeatures = captureAffectFeaturePerceptionConfig(options.affectFeatures);
  if (affectFeatures !== undefined && !observeCommits) fail('PERCEPTUAL_OBSERVATION_VERSION');
  const affectSink = options.affectEventSink, featureSink = options.affectFeatureSink, denseNetwork = options.affectNetwork === 'n2';
  const affectNetwork = options.affectNetwork === true || denseNetwork;
  if (affectFeatures?.mode === 'acoustic' && !denseNetwork) fail('ACOUSTIC_REQUIRES_N2');
  const acousticSink = options.acousticObservationSink;
  if (options.acousticObservation !== undefined && (!observeCommits || typeof acousticSink !== 'function')) fail('ACOUSTIC_OBSERVATION_BINDING');
  const observationConfig = options.acousticObservation, choiceInput = options.acousticChoiceInput;
  if (choiceInput && (!observationConfig || typeof choiceInput.wake !== 'function' || typeof choiceInput.clear !== 'function')) fail('ACOUSTIC_CHOICE_BINDING');
  let observeAcoustic = observationConfig === undefined ? undefined : createAcousticObservation(observationConfig);
  let acousticWake: WakingLink | null = null, bodyWakeEpoch = 0, linkSinceMs = 0;
  if (options.affectNetwork !== undefined && (!affectNetwork || !observeCommits)) fail('PERCEPTUAL_OBSERVATION_VERSION');
  const ambient = options.ambient === undefined ? null : (() => {
    const v = closedRecord(options.ambient, ['binding', 'inputPath', 'maxAgeMs'], ['mode']);
    const mode = Object.hasOwn(v, 'mode') ? v.mode : 'perception';
    if (mode !== 'record' && mode !== 'perception') fail('AMBIENT_MODE');
    if (v.inputPath !== 'raw-mic' && v.inputPath !== 'apm-clean') fail('AMBIENT_INPUT_PATH');
    return Object.freeze({ binding: decodeAmbientBinding(v.binding), inputPath: v.inputPath,
      maxAgeMs: finite(v.maxAgeMs, 1, 60000), mode });
  })();
  if (ambient !== null && !observeCommits) fail('PERCEPTUAL_OBSERVATION_VERSION');
  const taskFeedbackEnabled = options.taskFeedback === true;
  const physiologyEnabled = options.physiology === true;
  if (options.physiology !== undefined && (!physiologyEnabled || !denseNetwork)) fail('PHYSIOLOGY_CONFIG');
  if (options.taskFeedback !== undefined && (!taskFeedbackEnabled || !observeCommits)) fail('TASK_FEEDBACK_CONFIG');
  const collectAffect = affectNetwork || affectSink !== undefined || featureSink !== undefined || observeAcoustic !== undefined || taskFeedbackEnabled;
  // A cold process retains evidence and deduplication, never resumes a live goal or neural input.
  let currentTaskGoal: ActionValueGoal | null = null;
  if (affectSink !== undefined && (typeof affectSink !== 'function' || !observeCommits)) fail('PERCEPTUAL_OBSERVATION_VERSION');
  if (featureSink !== undefined && (typeof featureSink !== 'function' || !observeCommits)) fail('PERCEPTUAL_OBSERVATION_VERSION');
  const interoConfig = options.interoception === undefined ? null : captureEdgeBodySummaryConfig(options.interoception);
  const body = Object.freeze({ body_id: label(options.body.body_id), label: label(options.body.label, 64) });
  const eyeConfig = options.eyes === undefined ? null : (() => {
    const r = closedRecord(options.eyes, ['clock', 'motion_threshold']), m = closedRecord(r.motion_threshold, ['value', 'source']);
    return Object.freeze({ clock: label(r.clock, 64), motion_threshold: Object.freeze({
      value: finite(m.value, Number.MIN_VALUE, 1), source: label(m.source, 128) }) });
  })();
  let eyeState: EyeState | null = eyeConfig === null ? null : createEyeState(eyeConfig);
  let bodyVisuallyAsleep = false, lastBodyWakeMs = -Infinity;
  function projectedEyes(state: EyeState): EyeState {
    return bodyVisuallyAsleep ? { ...state, sleep: { bound: true, asleep: true, source: 'native-body-mode' } } : state;
  }
  const visualConfig = options.visualGlance === undefined ? null : captureVisualGlanceConfig(options.visualGlance);
  if (visualConfig !== null && (eyeConfig === null || !observeCommits)) fail('VISUAL_CONFIG');
  const orientOption = Object.getOwnPropertyDescriptor(options, 'visualOrient');
  if (orientOption && (!orientOption.enumerable || !Object.hasOwn(orientOption, 'value') || visualConfig === null)) fail('VISUAL_ORIENT_CONFIG');
  const orient = orientOption ? new VisualOrient(captureVisualOrientConfig(orientOption.value)) : null;
  let visualTask: ActionValueGoal | null = null;
  const orientOffers = new WeakMap<NativeVisualSituation, OrientPlan>();
  const orientCommands = new WeakMap<EffectorCommand, OrientPlan>();
  const sceneConfig = options.visualScene === undefined ? null : captureVisualSceneConfig(options.visualScene);
  const mixedScene = sceneConfig?.version === VISUAL_SCENE_V2_IFACE;
  if (sceneConfig !== null && (eyeConfig === null || !observeCommits)) fail('VISUAL_SCENE_CONFIG');
  const semanticConfig = options.visualSemantic === undefined ? null : captureVisualSemanticConfig(options.visualSemantic);
  if (semanticConfig !== null && (sceneConfig === null || eyeConfig === null || !observeCommits)) fail('VISUAL_SEMANTIC_CONFIG');
  let visualGaze: VisualGaze = Object.freeze({ x: 0.5, y: 0.5, zoom: 1 });
  let visualFrame: VisualRamFrame | null = null, latestVisual: VisualResultRecord | null = null;
  // Live time provenance only. Journal arrivalMs belongs to its original process and is
  // never rebased by a cold open or a fresh link anchor. Existing take/replacement clears content.
  let latestLiveVisual: VisualRamFrame | null = null;
  const outputVisualFrames = new WeakMap<CycleRow, VisualRamFrame>();
  let lastLookMs = -Infinity, pendingVisual: Readonly<{ action: string; session: string; generation: number; atMs: number }> | null = null;
  let lastAttention: Readonly<{ cause: string; x: number | null; y: number | null; atMs: number; seenAtMs: number; count: number }> | null = null;
  const consumedVisualFrames = new WeakSet<VisualRamFrame>();
  const consumedVisualSnapshots = new WeakSet<NativePerceptualSnapshot>();
  let latestScene: VisualSceneJournalEntry | null = null, sceneObservation: VisualSceneJournalEntry | null = null;
  let liveScene: Readonly<{ entry: VisualSceneJournalEntry; generation: number }> | null = null;
  let liveSceneObservation: Readonly<{ entry: VisualSceneJournalEntry; generation: number }> | null = null;
  // Keep at most three measured screen positions for each of three recent categories.
  type BoundScreenSample = ScreenSample & { key: string; sampleSeq: number };
  const recentVisualCategories = new Map<number, { key: string; trackId: string; samples: readonly BoundScreenSample[] }>();
  let lastCameraMotion: { domain: string; seq: number } | null = null;
  const recentVisualLimitMs = sceneConfig?.version === VISUAL_SCENE_V2_IFACE
    ? Math.min(sceneConfig.maxAgeMs, sceneConfig.objectMaxAgeMs.category, sceneConfig.objectMaxAgeMs.position) : 0;
  let scenePending: (VisualSceneJournalEntry | VisualJournalEntry)[] | null = null;
  let semanticPending: VisualSemanticJournalEntry[] | null = null, latestSemantic: VisualSemanticJournalEntry | null = null;
  let liveSemantic: Readonly<{ entry: VisualSemanticJournalEntry; generation: number }> | null = null;
  type CaptureTime = Readonly<{ entry: VisualSceneJournalEntry | VisualJournalEntry; generation: number; offsetMs: number }>;
  type CaptureFact = { frame: VisualFrame; features: VisualNeuralSample | null; lightReference: number | null;
    sceneDigest: string | null; sampled: boolean; captured: boolean; captureRef: RecordRef; time: CaptureTime | null; semanticDigest: string | null };
  // One derived current-source pointer, not a replayable clock or another journal.
  let semanticSource: Readonly<{ frame: VisualFrame; session: string; generation: number }> | null = null;
  // Bounded derived RAM index; the original journal remains the only persistence source.
  const sceneCaptures = new Map<string, CaptureFact>(), neuralCaptures = new WeakSet<object>();
  let lastNeuralFrame: Readonly<{ frame: VisualFrame; session: string; generation: number }> | null = null;
  // Only a checked current epoch frontier is retained; evicted/other-epoch keys use the original journal.
  let captureFrontier: Readonly<{ domain: string; maxSeq: number }> | null = null, haveCaptures = false;
  // Actual committed loss of the live eye/session window, not arrival of a new source epoch.
  let sceneLiveSinceMs = 0;
  let motionWakeSinceMs = Infinity;
  // The edge sends attention and scene at different rates. Join committed records only, in either order.
  const motionCues = new Map<string, { sample: ScreenSample | undefined; generation: number; expiresMs: number }>();
  const captureDomain = (f: VisualFrame, r: Pick<RecordRef, 'body_id' | 'session'>) => mixedScene
    ? JSON.stringify([r.body_id, r.session, f.source, f.sourceEpoch, f.clock, f.width, f.height]) : f.sourceEpoch;
  const captureKey = (f: VisualFrame, r: RecordRef) => mixedScene
    ? JSON.stringify([captureDomain(f, r), f.sampleSeq]) : JSON.stringify([f.sourceEpoch, f.sampleSeq]);
  const motionKey = (f: VisualFrame, r: RecordRef) => JSON.stringify([captureKey(f, r), f.t]);
  const relationBound = (r: VisualSceneObserved): boolean => sceneConfig !== null && visualSceneRelationBound(r, sceneConfig);
  const objectSources = (r: VisualSceneObserved): readonly VisualObjectSourceRef[] => r.iface !== VISUAL_SCENE_V2_IFACE ? []
    : (r.objects?.items ?? []).flatMap(item => [item.category?.sourceRef, item.position?.sourceRef,
      ...(relationBound(r) ? [item.relation?.sourceRef] : [])].filter(s => s !== undefined));
  const sourceFrame = (f: VisualFrame, ref: VisualObjectSourceRef): VisualFrame => Object.freeze({ ...f, ...ref });
  const sceneDigest = (r: VisualSceneObserved) => hash(JSON.stringify([r.frame, r.features, r.lightReference, r.objects]));
  const semanticDigest = (r: VisualSemanticRecord) => hash(JSON.stringify([r.frame, r.binding, r.status, r.description, r.why]));
  function cacheCapture(key: string, fact: CaptureFact): void {
    sceneCaptures.set(key, fact);
    while (sceneCaptures.size > VISUAL_SCENE_LIMITS.captureWindow) sceneCaptures.delete(sceneCaptures.keys().next().value!);
  }
  function extendCapture(fact: CaptureFact, r: VisualSceneObserved | VisualResultRecord): void {
    if (r.features !== null) {
      if (fact.features === null) { fact.features = r.features; fact.lightReference = r.lightReference; }
      else {
        // Retain newly known camera facts for later consistency checks, without emitting a second measurement.
        const values = [...fact.features.values], known = [...fact.features.known];
        for (const i of [0, 1, 2, 4, 5, 6, 7, 8]) if (!known[i] && r.features.known[i]) {
          values[i] = r.features.values[i]!; known[i] = true;
          if (i === 1) fact.lightReference = r.lightReference;
        }
        fact.features = Object.freeze({ ...fact.features, values: Object.freeze(values), known: Object.freeze(known) });
      }
    }
    if (r.kind === 'scene_snapshot') fact.sceneDigest = sceneDigest(r);
  }
  function captureFact(frame: VisualFrame, ref: RecordRef): CaptureFact | undefined {
    const key = captureKey(frame, ref), domain = captureDomain(frame, ref), cached = sceneCaptures.get(key);
    if (cached !== undefined) {
      // Keep this transaction's bounded /2 references resident until publication. /1 order is unchanged.
      if (mixedScene) { sceneCaptures.delete(key); sceneCaptures.set(key, cached); }
      return cached;
    }
    if (!haveCaptures || captureFrontier?.domain === domain && frame.sampleSeq > captureFrontier.maxSeq) return undefined;
    // A cache miss is not proof of novelty. This rare read also certifies the whole epoch's frontier,
    // so subsequent genuinely newer frames do not reread history. No incoming record advances it here.
    let found: CaptureFact | undefined, maxSeq = -1;
    const rows = eventsStore.all();
    for (let i = 0; i < rows.length; i++) {
      const e = rows[i]!;
      if (e.event === 'visual_semantic') {
        if (found?.captured && captureKey(e.record.frame, e.record) === key) found.semanticDigest = semanticDigest(e.record);
        continue;
      }
      if (e.event !== 'visual_scene' && e.event !== 'visual') continue;
      const r = e.record;
      if (r.kind === 'visual_attention' || r.frame === null || r.kind === 'look_result' && r.status !== 'seen'
        || captureDomain(r.frame, r) !== domain) continue;
      maxSeq = Math.max(maxSeq, r.frame.sampleSeq);
      if (r.frame.sampleSeq === frame.sampleSeq) {
        found ??= { frame: r.frame, features: null, lightReference: null, sceneDigest: null, sampled: false,
          captured: true, captureRef: e.ref, time: null, semanticDigest: null };
        if (!found.captured) { found.captured = true; found.captureRef = e.ref; }
        extendCapture(found, r);
        // Cold or legacy-unknown rows never regain sampling authority. A warm explicit false remains eligible.
        if (i < coldSceneEventCount || e.neuralCaptureSelected !== false) found.sampled = true;
      }
      if (mixedScene && r.kind === 'scene_snapshot') for (const source of objectSources(r)) {
        if (source.sampleSeq !== frame.sampleSeq) continue;
        // A historical reference proves prior admission, never a live clock or receipt of that image.
        found ??= { frame: sourceFrame(r.frame, source), features: null, lightReference: null, sceneDigest: null,
          sampled: i < coldSceneEventCount, captured: false, captureRef: e.ref, time: null, semanticDigest: null };
      }
    }
    captureFrontier = { domain, maxSeq };
    if (found !== undefined) cacheCapture(key, found);
    return found;
  }
  function assertCapture(frame: VisualFrame, features: VisualNeuralSample | null, lightReference: number | null, ref: RecordRef): CaptureFact | undefined {
    const prior = captureFact(frame, ref);
    if (prior === undefined) return undefined;
    if (JSON.stringify(prior.frame) !== JSON.stringify(frame)) fail('VISUAL_CAPTURE_CONFLICT');
    if (prior.features !== null && features !== null) {
      if (prior.features.known[1] && features.known[1] && prior.lightReference !== lightReference) fail('VISUAL_CAPTURE_CONFLICT');
      for (const i of [0, 1, 2, 4, 5, 6, 7, 8]) if (prior.features.known[i] && features.known[i]
        && prior.features.values[i] !== features.values[i]) fail('VISUAL_CAPTURE_CONFLICT');
    }
    return prior;
  }
  // ageMs is measured from the earliest plausible exposure on this Core's monotonic clock.
  function currentWakeExposure(arrivalMs: number, ageMs: number | null): ageMs is number {
    return ageMs !== null && arrivalMs - ageMs >= lastBodyWakeMs;
  }
  function selectCapture(r: VisualSceneRecord | VisualRecord, ageMs: number | null): boolean {
    if (r.kind === 'visual_attention' || r.frame === null || r.kind === 'look_result' && r.status !== 'seen'
      || r.features === null) return false;
    const fact = captureFact(r.frame, r), prior = lastNeuralFrame;
    const advances = prior === null || prior.generation !== ingress.generation() || prior.session !== r.session
      || (r.frame.clock === prior.frame.clock && (r.frame.t > prior.frame.t
        || r.frame.t === prior.frame.t && r.frame.sourceEpoch === prior.frame.sourceEpoch && r.frame.sampleSeq > prior.frame.sampleSeq));
    return fact?.sampled !== true && advances && sceneAwake()
      && currentWakeExposure(lastMono * 1000, ageMs) && ageMs <= sceneConfig!.maxAgeMs;
  }
  function rememberCapture(entry: VisualSceneJournalEntry | VisualJournalEntry, cold: boolean): void {
    const r = entry.record;
    if (r.kind === 'visual_attention' || r.frame === null || (r.kind === 'look_result' && r.status !== 'seen')) return;
    const key = captureKey(r.frame, r), domain = captureDomain(r.frame, r), old = sceneCaptures.get(key);
    const proven = (lastBodyWakeMs === -Infinity || currentWakeExposure(entry.arrivalMs, entry.ageMs))
      && (!mixedScene || entry.ageMs !== null && entry.arrivalMs - entry.ageMs >= sceneLiveSinceMs);
    const fact: CaptureFact = old ?? { frame: r.frame, features: null, lightReference: null, sceneDigest: null, sampled: cold,
      captured: true, captureRef: entry.ref, time: !cold && proven && (semanticConfig !== null || mixedScene)
        ? { entry, generation: ingress.generation(), offsetMs: 0 } : null, semanticDigest: null };
    // A later actual scene/LOOK can supply content, but cannot re-anchor an old or revoked time proof.
    if (!fact.captured) { fact.captured = true; fact.captureRef = entry.ref; }
    extendCapture(fact, r);
    if (cold) fact.sampled = true;
    // This function only runs after successful COMMIT/file validation or over the original cold journal.
    if (!cold && (!haveCaptures || captureFrontier?.domain === domain)) {
      captureFrontier = { domain, maxSeq: Math.max(captureFrontier?.maxSeq ?? -1, r.frame.sampleSeq) };
    }
    haveCaptures = true;
    // Publish the exact choice captured by this successful transaction, never infer it from V12 presence.
    if (!cold && !fact.sampled && entry.neuralCaptureSelected === true) {
      fact.sampled = true; neuralCaptures.add(entry);
      lastNeuralFrame = { frame: r.frame, session: r.session, generation: ingress.generation() };
    }
    cacheCapture(key, fact);
    if (mixedScene && r.kind === 'scene_snapshot') for (const source of objectSources(r)) {
      const f = sourceFrame(r.frame, source), k = captureKey(f, r);
      if (sceneCaptures.has(k)) continue;
      const time = fact.time, offsetMs = (time?.offsetMs ?? 0) + (r.frame.t - source.t) * 1000;
      cacheCapture(k, { frame: f, features: null, lightReference: null, sceneDigest: null, sampled: cold,
        captured: false, captureRef: entry.ref, semanticDigest: null,
        time: cold || time === null || time.entry.ageMs === null
          || time.entry.arrivalMs - time.entry.ageMs - offsetMs < sceneLiveSinceMs ? null : { ...time, offsetMs } });
    }
    if (!cold && (semanticConfig !== null || mixedScene)) {
      const prior = semanticSource;
      // A retained capture cannot acquire a new live origin on LOOK, reconnect or re-anchoring.
      const liveOrigin = fact.time !== null && fact.time.generation === ingress.generation() && fact.time.entry.record.session === r.session;
      if (liveOrigin && (prior === null || prior.generation !== ingress.generation() || prior.session !== r.session
        || r.frame.clock === prior.frame.clock && r.frame.t > prior.frame.t
        || r.frame.clock === prior.frame.clock && r.frame.sourceEpoch === prior.frame.sourceEpoch
          && r.frame.t === prior.frame.t && r.frame.sampleSeq > prior.frame.sampleSeq
        || entry.event === 'visual_scene' && r.frame.clock === prior.frame.clock && r.frame.sourceEpoch !== prior.frame.sourceEpoch
          && r.frame.t === prior.frame.t))
        semanticSource = { frame: r.frame, session: r.session, generation: ingress.generation() };
      if (mixedScene && semanticSource?.generation === ingress.generation() && semanticSource.session === r.session) {
        const domain = captureDomain(semanticSource.frame, { body_id: body.body_id, session: semanticSource.session });
        // Use the original advancing scene/LOOK source, not completion order or a time-only reference.
        for (const old of sceneCaptures.values()) if (captureDomain(old.frame, old.captureRef) !== domain) old.time = null;
      }
    }
  }
  function rememberSeenCategories(r: VisualSceneObserved): void {
    if (r.iface !== VISUAL_SCENE_V2_IFACE || r.objects == null || r.objects.items.length === 0) return;
    const key = captureKey(r.frame, r);
    const atCapture = captureAgeMs(key);
    if (atCapture === null || atCapture > recentVisualLimitMs) return;
    const domain = captureDomain(r.frame, r);
    const counts = new Map<number, number>();
    for (const item of r.objects.items) {
      if (item.category !== null) counts.set(item.category.classIndex, (counts.get(item.category.classIndex) ?? 0) + 1);
    }
    const measured = r.objects.items.flatMap(item => {
      const c = item.category, p = item.position;
      return item.visibility === 'observed' && c !== null && p !== null
        && c.sourceRef.sampleSeq === r.frame.sampleSeq && c.sourceRef.t === r.frame.t
        && p.sourceRef.sampleSeq === r.frame.sampleSeq && p.sourceRef.t === r.frame.t
        ? [{ category: c, box: p.box, trackId: item.trackId }] : [];
    }).sort((a, b) => a.category.score - b.category.score || b.category.classIndex - a.category.classIndex);
    const previous = new Map(recentVisualCategories);
    for (const item of measured) {
      const index = item.category.classIndex, prior = previous.get(index);
      const original = prior === undefined ? undefined : sceneCaptures.get(prior.key);
      const afterMotion = (seq: number) => lastCameraMotion?.domain !== domain || seq > lastCameraMotion.seq;
      let samples: readonly BoundScreenSample[] = [];
      if (visualConfig !== null && !r.objects.truncated && counts.get(index) === 1 && afterMotion(r.frame.sampleSeq)) {
        const point = { key, sampleSeq: r.frame.sampleSeq, x: item.box.x + item.box.width / 2, y: item.box.y + item.box.height / 2, t: r.frame.t };
        const continues = prior !== undefined && original !== undefined && captureAgeMs(prior.key) !== null
          && captureDomain(original.frame, original.captureRef) === domain && afterMotion(original.frame.sampleSeq)
          && original.frame.sampleSeq < r.frame.sampleSeq && original.frame.t < r.frame.t && prior.trackId === item.trackId;
        // A repeated exposure may reuse its old samples, but can never turn one point into a velocity.
        samples = prior?.key === key ? prior.samples : continues ? [...prior.samples.slice(-2), point] : [point];
      }
      recentVisualCategories.delete(index);
      recentVisualCategories.set(index, { key, trackId: item.trackId, samples });
      if (recentVisualCategories.size > 3) recentVisualCategories.delete(recentVisualCategories.keys().next().value!);
    }
  }
  function rememberMotionCue(entry: VisualJournalEntry): void {
    const r = entry.record;
    if (!mixedScene || r.kind !== 'visual_attention' || r.cause !== 'motion' || !visualAwake()
      || !currentWakeExposure(entry.arrivalMs, entry.ageMs)) return;
    const capturedMs = entry.arrivalMs - entry.ageMs;
    if (capturedMs < motionWakeSinceMs || entry.ageMs > REINSPECTION_MAX_AGE_MS) return;
    const key = motionKey(r.frame, r), generation = ingress.generation(), prior = motionCues.get(key);
    const sample = r.selfCaused === false && !r.cameraMotion && r.strength > 0 && r.point !== null
      ? { ...r.point, t: r.frame.t } : undefined;
    if (prior?.generation === generation) {
      // A new transport seq cannot refresh the exposure or resolve two conflicting motion reports.
      if (prior.sample?.x !== sample?.x || prior.sample?.y !== sample?.y) prior.sample = undefined;
      return;
    }
    motionCues.set(key, { sample, generation, expiresMs: capturedMs + REINSPECTION_MAX_AGE_MS });
    if (motionCues.size > VISUAL_SCENE_LIMITS.captureWindow) motionCues.delete(motionCues.keys().next().value!);
  }
  function publishSceneEntries(entries: readonly (VisualSceneJournalEntry | VisualJournalEntry)[]): void {
    for (const entry of entries) {
      rememberCapture(entry, false);
      if (entry.event === 'visual') rememberMotionCue(entry);
      if (entry.event === 'visual_scene') {
        latestScene = entry; liveScene = { entry, generation: ingress.generation() };
        if (entry.record.status === 'observed') {
          sceneObservation = entry; liveSceneObservation = liveScene;
          rememberSeenCategories(entry.record);
        }
      }
    }
  }
  function publishSemanticEntry(entry: VisualSemanticJournalEntry, cold: boolean): void {
    const fact = sceneCaptures.get(captureKey(entry.record.frame, entry.record));
    if (fact !== undefined) fact.semanticDigest = semanticDigest(entry.record);
    const previous = latestSemantic;
    if (previous !== null && previous.record.session === entry.record.session
      && (cold || liveSemantic?.generation === ingress.generation())) {
      const a = previous.record.frame, b = entry.record.frame;
      if (a.sourceEpoch === b.sourceEpoch && a.clock === b.clock) {
        if (b.sampleSeq <= a.sampleSeq || b.t < a.t) return;
      } else {
        // Completion order cannot choose between epochs. Only the original current capture source can.
        const current = semanticSource;
        if (cold || current?.generation !== ingress.generation() || current.session !== entry.record.session
          || current.frame.sourceEpoch !== b.sourceEpoch || current.frame.clock !== b.clock) return;
      }
    }
    latestSemantic = entry;
    if (!cold) liveSemantic = { entry, generation: ingress.generation() };
  }
  let freshEyeProcess = false;
  const journalId = label(options.journalId);
  const send = options.send;
  if (typeof send !== 'function') fail('EFFECTOR_PORT');
  // Register/read the original clocks, not wrappers which lose their passive-reader identity.
  const wallSample = options.clock ?? systemWall, monoSample = options.monotonic ?? processClock;
  const wallPassive = passiveTimeReader(wallSample), monoPassive = passiveTimeReader(monoSample);
  if (wallPassive === null || monoPassive === null) fail('PASSIVE_CLOCK_REQUIRED');
  const wallScale = options.clock === undefined ? 0.001 : 1, monoScale = options.monotonic === undefined ? 0.001 : 1;
  let closed = false, fenced = false, clockFailed = false, sampling = false, committing = false;
  let lastWall = 0, lastMono = 0;
  function observe(wall: number, mono: number): boolean {
    if (!Number.isFinite(wall) || !Number.isFinite(mono) || mono < lastMono
      || wall < 0 || mono < 0 || wall > Number.MAX_SAFE_INTEGER || mono > Number.MAX_SAFE_INTEGER) {
      clockFailed = true; return false;
    }
    lastWall = wall; lastMono = mono;
    return !closed && !fenced && !clockFailed;
  }
  function sample(): Readonly<{ wall: number; mono: number }> {
    if (closed || fenced || clockFailed) fail('PERCEPTUAL_CLOSED');
    if (sampling) { clockFailed = true; fail('CLOCK_REENTRANT'); }
    sampling = true;
    try {
      const wall = wallSample() * wallScale, mono = monoSample() * monoScale;
      if (!observe(wall, mono)) fail('CLOCK_FAILED');
      return { wall, mono };
    } catch (error) { clockFailed = true; throw error; }
    finally { sampling = false; }
  }
  function passiveCurrent(): boolean {
    if (closed || fenced || clockFailed) return false;
    try { return observe(wallPassive!() * wallScale, monoPassive!() * monoScale); }
    catch { clockFailed = true; return false; }
  }
  sample();
  // Reuse the original startup sample; never initialize from a later first decision.
  const affectSession: NativePerceptualAffectSession | null = collectAffect
    ? Object.freeze({ startMs: lastMono * 1000, timeBasis: 'CORE_MONOTONIC_MS' }) : null;
  const bodyBridge = interoConfig === null ? null : createEdgeBodySummaryBridge({ deviceId: body.body_id,
    clockDomain: 'core-monotonic-' + fresh(), config: interoConfig,
    clock: () => { if (!passiveCurrent()) fail('CLOCK_FAILED'); return lastMono * 1000; } });
  let bodyPending: BodyJournalEntry[] | null = null, bodyGeneration: number | null = null;
  let lastBodyControl: EdgeBodyControlReceipt | null = null;
  let affectIndex = 0, affectConsumed = 0, affectOverflow = false;
  let measurementGeneration: number | null = null;
  let affectEvents: AffectQueuedEvent[] | null = affectNetwork ? [] : null;
  let continuousOwner: NativeAffectContinuousOwner | null = null, continuousEventCount = 0;
  let continuousGeneration: number | null = null;
  let voiceOwnerGeneration: number | null = null, voiceOwnerSerial = 0, voiceGeneration = 0;
  let voiceSending = false, lastVoiceKey: string | null = null;
  let neutralVoice: Readonly<{ session: string; generation: number; readout: AffectVoiceReadout }> | null = null;
  let lastPhysiology: PhysiologyNeuralSample | null = null;
  const journal = PerceptualJournal.openOrCreate({
    instanceDirectory: options.instanceDirectory, journalId, bodyId: body.body_id,
    ...(options.anchorDirectory === undefined ? {} : { anchorDirectory: options.anchorDirectory }),
    ...(options.committedLook && {indexCommittedLooks: true as const}),
  });
  type PerceptAnnotation = {scope: string; event: IntradayPercept} | {scope:string; withdrawn:string; historyIndex:number | null};
  const annotations = journal.stream<PerceptAnnotation>('intraday_percept'), captureScope = options.intradayScope;
  const retention = options.retainIntradayPercept;
  // This transaction-local array is only a projection buffer, never another history or recovery source.
  let affectPending: (HistoryEntry | EventEntry)[] | null = null;
  function observedStore<T extends HistoryEntry | EventEntry>(store: RecordStore<T>): RecordStore<T> {
    if (!options.captureIntradayPercepts && !collectAffect && bodyBridge === null && sceneConfig === null) return store; // exact old path, including all clock calls
    return Object.freeze({ all: store.all, size: store.size, append(value: T): void {
      store.append(value); affectPending?.push(value);
      if (captureScope && options.captureIntradayPercepts) {
        const event = 'entry' in value ? summarizeHeardOrDone(value, store.size() - 1, journalId)
          : value.event === 'visual' && value.record.kind === 'look_result'
          ? summarizeScene(value.record, journalId, value.received, value.observed) : null;
        if (event && admittedPercept(event, retention)) annotations.append({scope:captureScope(), event});
      }
      if ('event' in value && value.event === 'body') bodyPending?.push(value);
      if ('event' in value && (value.event === 'visual_scene' || value.event === 'visual')) scenePending?.push(value);
      if ('event' in value && value.event === 'visual_semantic') semanticPending?.push(value);
    } });
  }
  const historyStore = observedStore(journal.stream<HistoryEntry>('history')),
    eventsStore = observedStore(journal.stream<EventEntry>('events'));
  const coldSceneEventCount = sceneConfig === null ? 0 : eventsStore.size();
  const cycleStore = journal.stream<CycleRow | CycleAppendRow>('cycles'), dispatchStore = journal.stream<DispatchRow>('dispatch');
  const ledgers = (() => {
    try { return createEffectorLedgers({ said: journal.stream<SaidRow>('said'),
      written: journal.stream<WrittenRow>('written'), reading: journal.stream<ReadingRow>('reading') },
      { monotonic() { if (!passiveCurrent()) fail('CLOCK_FAILED'); return lastMono; } }); }
    catch (error) { journal.close(); throw error; }
  })();
  let ingress: SensoryIngress;
  function unbindEyes(): void {
    if (eyeState === null) return;
    eyeState = Object.freeze({ ...eyeState, binding: null, command: null, close: null, settings: null, opening: null,
      expectations: Object.freeze({ light: null, motion: null }),
      device: Object.freeze({ state: 'unknown' as const, frame_ready: false, why: null, ref: null }) });
  }
  function resetEyeSources(): void {
    if (eyeState === null) return;
    unbindEyes();
    eyeState = Object.freeze({ ...eyeState!, sleep: Object.freeze({ bound: false as const, source: 'UNBOUND' as const }),
      arousal: createEyeState(eyeConfig!).arousal });
  }
  function eyePrefix(events: readonly EventEntry[]) {
    let start = 0;
    for (let i = 0; i < events.length; i++) {
      const e = events[i]!;
      // Wire clock names alone do not establish continuity across a step or cold
      // handshake. The existing journal boundary scopes n, not old pending facts.
      if (e.event === 'eye' && (e.resetSources || (e.record.kind === 'bind_session' && e.resetBinding))) start = i + 1;
    }
    return events.slice(start).flatMap(e => e.event === 'eye' && e.record.kind === 'wake_request' ? [e.record] : []);
  }
  function reduceEyeEntry(record: EyeEvent, previous: readonly EventEntry[], resetBinding = false,
    qWindow?: EyeJournalEntry['qWindow'], nativeBodyAsleep = false) {
    if (eyeState === null) fail('EYES_NOT_CONFIGURED');
    if (resetBinding) unbindEyes();
    const original = eyeState!, expectations = original.expectations;
    const input = qWindow === undefined ? original : { ...original,
      expectations: { ...expectations, [qWindow.habit]: qWindow.value } };
    const reduced = reduceEyeState(input, record, eyePrefix(previous), nativeBodyAsleep);
    // Per-request proof is not a new lasting expectation. Keep the original Core window.
    eyeState = qWindow === undefined ? reduced.state : Object.freeze({ ...reduced.state, expectations });
    return reduced;
  }
  function recordEye(record: EyeEvent, source: EyeJournalEntry['source'], stamp: Stamp,
    ref: RecordRef | null, resetBinding = false): void {
    // Persist the first post-recovery projection boundary in this original event,
    // so a later cold replay cannot resurrect old A/sleep/q before this record.
    const resetSources = freshEyeProcess;
    if (resetSources) resetEyeSources();
    let qWindow: EyeJournalEntry['qWindow'];
    if (record.kind === 'wake_request') {
      const habit: EyeHabitClass = record.cause === 'motion' ? 'motion' : 'light';
      const expected = eyeState?.expectations[habit], bounds = ingress.clockBounds(record.session, record.clock, record.t_evaluated);
      const proven = expected !== null && expected !== undefined && expected.clock === 'core-monotonic'
        && bounds !== null && bounds.lo >= expected.start && bounds.hi <= expected.end && bounds.lo <= lastMono;
      qWindow = Object.freeze({ habit, value: proven ? Object.freeze({ ...expected, clock: record.clock,
        start: record.t_evaluated, end: record.t_evaluated }) : null });
    }
    const nativeBodyAsleep = bodyVisuallyAsleep && (record.kind === 'wake_request' || record.kind === 'sleep');
    const previous = record.kind === 'wake_request' ? eventsStore.all() : [];
    const reduced = reduceEyeEntry(record, previous, resetBinding, qWindow, nativeBodyAsleep);
    eventsStore.append(Object.freeze({ event: 'eye', ref, record, ...stamp, source,
      history: reduced.history, pulse: reduced.pulse, assessment: reduced.assessment, status: reduced.status,
      ...(resetBinding ? { resetBinding: true as const } : {}), ...(resetSources ? { resetSources: true as const } : {}),
      ...(nativeBodyAsleep ? { nativeBodyAsleep: true as const } : {}), ...(qWindow === undefined ? {} : { qWindow }) }));
    freshEyeProcess = false;
  }
  try {
    ingress = createSensoryIngress({ body, ledgers,
      stores: { history: historyStore, events: eventsStore, seen: journal.stream<IngressSeen>('ingress') },
      faults: journal.stream<DevFault>('faults'), clock: () => sample().wall, monotonic: () => sample().mono,
      ...(observeCommits ? { observationVersion: 'V2' as const } : {}),
      ...(bodyBridge === null ? {} : { interoception: {
        summary(record, stamp, timing) {
          bodyBridge.validate(record);
          return Object.freeze({event:'body' as const,ref:Object.freeze({body_id:record.body_id,session:record.session,seq:record.seq}),record,...stamp,timing});
        },
        receipt(record, stamp) {
          const command = commands.get(record.action);
          if (command?.kind !== 'body_control' || command.nonce !== record.nonce || command.session !== record.session
            || command.control.mode !== record.mode || command.clock !== record.clock) fail('BODY_CONTROL_RECEIPT');
          const prior = eventsStore.all().find(e => e.event === 'body' && e.record.kind === 'body_control_receipt' && e.record.action === record.action);
          if (prior !== undefined) fail('BODY_CONTROL_TERMINAL');
          return Object.freeze({event:'body' as const,ref:Object.freeze({body_id:record.body_id,session:record.session,seq:record.seq}),record,...stamp,timing:null});
        },
      } } satisfies Pick<Parameters<typeof createSensoryIngress>[0], 'interoception'>),
      ...(denseNetwork || featureSink !== undefined || observeAcoustic !== undefined ? { features(record, stamp, ageMs, sourceEndAligned) {
        const start = observeAcoustic && (record.groups.B12 || choiceInput) ? ingress.clockBounds(record.session, record.clock, record.t_start) : null;
        eventsStore.append(Object.freeze({ event: 'affect_features' as const,
          ref: Object.freeze({ body_id: record.body_id, session: record.session, seq: record.seq }),
          record, ...stamp, arrivalMs: lastMono * 1000, ageMs,
          ...(start == null ? {} : { acousticStartLowerMs: start.lo * 1000 }),
          ...(observeAcoustic !== undefined || affectFeatures?.mode === 'acoustic' ? { acousticGeneration: ingress.generation(),
            ...(record.groups.B12 === undefined ? {} : { sourceEndAligned }) } : {}) }));
      } } satisfies Pick<Parameters<typeof createSensoryIngress>[0], 'features'> : {}),
      ...(ambient === null ? {} : { ambient(record, stamp, ageMs) {
        if (record.inputPath !== ambient.inputPath || JSON.stringify(record.binding) !== JSON.stringify(ambient.binding))
          fail('AMBIENT_BINDING');
        eventsStore.append(Object.freeze({ event: 'ambient_observation' as const,
          ref: Object.freeze({ body_id: record.body_id, session: record.session, seq: record.seq }),
          record, ...stamp, arrivalMs: lastMono * 1000, ageMs }));
      } } satisfies Pick<Parameters<typeof createSensoryIngress>[0], 'ambient'>),
      ...(semanticConfig === null ? {} : { semantic(record: VisualSemanticRecord, stamp: Stamp) {
        assertVisualSemanticBinding(record, semanticConfig);
        if (record.clock !== eyeConfig!.clock) fail('VISUAL_SEMANTIC_CLOCK');
        const source = assertCapture(record.frame, null, null, record);
        if (source === undefined || !source.captured) fail('VISUAL_SEMANTIC_CAPTURE_REQUIRED');
        const digest = semanticDigest(record);
        if (source.semanticDigest !== null) {
          if (source.semanticDigest !== digest) fail('VISUAL_SEMANTIC_CAPTURE_CONFLICT');
          return 'SEMANTIC_DUPLICATE' as const;
        }
        const time = source.time, now = lastMono * 1000;
        const live = time !== null && time.generation === ingress.generation()
          && time.entry.record.session === record.session && now >= time.entry.arrivalMs;
        const ageMs = live && time.entry.ageMs !== null ? time.entry.ageMs + time.offsetMs + now - time.entry.arrivalMs : null;
        eventsStore.append(Object.freeze({ event: 'visual_semantic' as const,
          ref: Object.freeze({ body_id: record.body_id, session: record.session, seq: record.seq }), record,
          captureRef: source.captureRef, received: stamp.received,
          observed: live && time.entry.observed !== null ? time.entry.observed - time.offsetMs / 1000 : null, arrivalMs: now, ageMs }));
        return null;
      } } satisfies Pick<Parameters<typeof createSensoryIngress>[0], 'semantic'>),
      ...(sceneConfig === null ? {} : { scene(record: VisualSceneRecord, stamp: Stamp, ageMs: number | null) {
        assertVisualSceneBinding(record, sceneConfig);
        if (record.clock !== eyeConfig!.clock) fail('VISUAL_SCENE_CLOCK');
        if (liveScene?.generation === ingress.generation() && liveScene.entry.record.session === record.session
          && record.t < liveScene.entry.record.t) fail('VISUAL_SCENE_TIME_REGRESSION');
        if (record.status === 'observed') {
          const prior = assertCapture(record.frame, record.features, record.lightReference, record);
          if (prior?.sceneDigest !== undefined && prior.sceneDigest !== null) {
            if (prior.sceneDigest !== sceneDigest(record)) fail('VISUAL_SCENE_CAPTURE_CONFLICT');
            return 'SCENE_DUPLICATE' as const;
          }
          const previous = liveSceneObservation;
          if (previous?.generation === ingress.generation() && previous.entry.record.session === record.session
            && previous.entry.record.status === 'observed') {
            const f = previous.entry.record.frame;
            if (record.frame.t < f.t || record.frame.sourceEpoch === f.sourceEpoch && record.frame.sampleSeq <= f.sampleSeq)
              fail('VISUAL_SCENE_FRAME_REGRESSION');
          }
          if (mixedScene) for (const source of objectSources(record))
            assertCapture(sourceFrame(record.frame, source), null, null, record);
        }
        eventsStore.append(Object.freeze({ event: 'visual_scene' as const,
          ref: Object.freeze({ body_id: record.body_id, session: record.session, seq: record.seq }),
          record, ...stamp, arrivalMs: lastMono * 1000, ageMs, neuralCaptureSelected: selectCapture(record, ageMs) }));
        return null;
      } } satisfies Pick<Parameters<typeof createSensoryIngress>[0], 'scene'>),
      ...(visualConfig === null ? {} : { visual(record: VisualRecord, stamp: Stamp, ageMs: number | null) {
        if (record.kind === 'look_result') {
          const command = commands.get(record.action);
          if ((command?.kind !== 'look' && command?.kind !== 'set_gaze') || command.nonce !== record.nonce
            || command.session !== record.session || JSON.stringify(command.gaze) !== JSON.stringify(record.gaze)) fail('VISUAL_COMMAND_BINDING');
          if (record.status === 'gaze_set' && command.kind !== 'set_gaze'
            || record.status === 'seen' && command.kind !== 'look') fail('VISUAL_COMMAND_BINDING');
          if (eventsStore.all().some(e => e.event === 'visual' && e.record.kind === 'look_result'
            && e.record.action === record.action)) fail('VISUAL_TERMINAL');
          if (record.status === 'seen' && sceneConfig !== null) assertCapture(record.frame!, record.features, record.lightReference, record);
          if (record.status === 'seen' && record.features !== null) {
            const f = record.features;
            const prior = sceneConfig !== null ? undefined : eventsStore.all().find(e => e.event === 'visual' && e.record.kind === 'look_result'
              && e.record.features?.sourceEpoch === f.sourceEpoch && e.record.features.sampleSeq === f.sampleSeq);
            if (prior?.event === 'visual' && prior.record.kind === 'look_result' && prior.record.features !== null) {
              for (const i of [0, 1, 2, 4, 5, 6, 7, 8]) if (prior.record.features.values[i] !== f.values[i]
                || prior.record.features.known[i] !== f.known[i]) fail('VISUAL_CAPTURE_CONFLICT');
              if (JSON.stringify(prior.record.frame) !== JSON.stringify(record.frame)
                || prior.record.lightReference !== record.lightReference) fail('VISUAL_CAPTURE_CONFLICT');
            }
          }
          if (record.status === 'seen' && (!visualAwake() || !currentWakeExposure(lastMono * 1000, ageMs) || ageMs > VISUAL_GLANCE_LIMITS.maxFrameAgeMs)) fail('VISUAL_FRAME_NOT_CURRENT');
        }
        eventsStore.append(Object.freeze({ event: 'visual' as const,
          ref: Object.freeze({ body_id: record.body_id, session: record.session, seq: record.seq }),
          record, ...stamp, arrivalMs: lastMono * 1000, ageMs,
          ...(sceneConfig === null ? {} : { neuralCaptureSelected: selectCapture(record, ageMs) }) }));
        return record.kind === 'look_result' && record.status !== 'gaze_set' && visualAwake() ? 'visual' as const : null;
      } } satisfies Pick<Parameters<typeof createSensoryIngress>[0], 'visual'>),
      ...(eyeConfig === null ? {} : { eyes: {
        receive(record: EyeRecord, stamp: Stamp) {
          recordEye(record, 'edge', stamp, Object.freeze({ body_id: record.body_id, session: record.session, seq: record.seq }));
        },
        link(record: LinkEchoRecord, changed: boolean) {
          recordEye(Object.freeze({ kind: 'bind_session', body_id: body.body_id, session: record.session,
            clock: eyeConfig.clock, seq: record.seq }), 'link', Object.freeze({ received: lastWall, observed: null }),
          Object.freeze({ body_id: record.body_id, session: record.session, seq: record.seq }), changed);
        },
      } }),
      ...(options.policy === undefined ? {} : { policy: options.policy }) });
  } catch (error) { journal.close(); throw error; }
  const snapshots = new WeakMap<NativePerceptualSnapshot, Captured>();
  const forecastDispatch = new WeakMap<EffectorCommand, () => boolean>();
  // A replay can return the original row using a new snapshot. Keep its origin without retaining the captured content.
  const liveCommits = observeCommits ? new WeakMap<CycleRow, {
    snapshot: WeakRef<NativePerceptualSnapshot>; firstSayHandover?: NonNullable<PerceptualCommitObservation['firstSayHandover']>;
  }>() : null;
  const requests = new Map<string, CycleRow>(), commands = new Map<string, EffectorCommand>(), states = new Map<string, DispatchState>();
  const waiters = new Map<string, Set<(result: ReadOutcome) => void>>();
  const sayWaiters = new Map<string, Set<(result: ReadOutcome) => void>>();
  const sayAppends = new Map<string, CycleAppendRow>(), sayContinuations = new Map<string, SayContinuation>();
  type Preparation = { readonly command: SayCommand; readonly scope: SpeechPreparationScope; readonly expiresAtMs: number;
    status: 'prepared' | 'discarded' | 'committed'; dropAttempted: boolean };
  type ContinuationState = { readonly row: CycleRow; readonly captured: Captured; readonly head: SayCommand; preparation?: Preparation };
  const continuationStates = new WeakMap<SayContinuation, ContinuationState>();
  let pendingPreparation: ContinuationState | null = null, preparationSending = false;
  function sendPreparationDrop(preparation: Preparation): void {
    if (preparation.status !== 'discarded' || preparation.dropAttempted || preparationSending) return;
    preparation.dropAttempted = true; // Transport ambiguity is not permission to retry.
    preparationSending = true;
    try { sendPreparation!(checkSpeechPreparationMessage({ ...preparation.scope, kind: 'drop_prepared_say' })); } catch { /* Disposable hint. */ }
    finally { preparationSending = false; }
  }
  function discardPreparation(state: ContinuationState): void {
    const preparation = state.preparation;
    if (preparation === undefined || preparation.status === 'committed') return;
    preparation.status = 'discarded';
    if (pendingPreparation === state) pendingPreparation = null;
    sendPreparationDrop(preparation);
  }
  function expirePreparation(): void {
    const state = pendingPreparation;
    if (state === null) return;
    const outcome = sayOutcome(state.head.action);
    if ((state.head.floor_function === 'thinking' && state.captured.hearingSignal?.aborted) || !valid(state.captured, true) || lastMono * 1000 >= state.preparation!.expiresAtMs
      || outcome === 'INTERRUPTED' || outcome === 'UNKNOWN') discardPreparation(state);
    // COMPLETED is the original append prerequisite, not cancellation of its future SAY.
  }
  const allCommands = (row: CycleRow): readonly EffectorCommand[] => {
    const append = sayAppends.get(row.requestId);
    return append === undefined ? row.commands : [...row.commands, ...append.commands];
  };
  function tailCommand(head: SayCommand, cycle: number, text: string, tailFunction?: 'answer') {
    const {floor_function, ...voice} = head;
    return checkEffectorCommand({ ...voice, action: 'say-' + cycle + '-tail-' + fresh(), nonce: fresh(), text,
      ...(floor_function === 'thinking' ? {floor_parent: {action: head.action, nonce: head.nonce}, ...(tailFunction && {floor_function: tailFunction})} : {}) });
  }
  function sameVoice(head: SayCommand, tail: SayCommand): boolean {
    return (head.floor_function === 'thinking'
      ? tail.floor_parent?.action === head.action && tail.floor_parent.nonce === head.nonce && (tail.floor_function === undefined || tail.floor_function === 'answer')
      : tail.floor_parent === undefined && tail.floor_function === undefined)
      && head.body_id === tail.body_id && head.session === tail.session && head.lang === tail.lang
      && head.priority === tail.priority && JSON.stringify(head.prosody) === JSON.stringify(tail.prosody)
      && Buffer.byteLength(head.text + tail.text, 'utf8') <= 1024;
  }
  let historyCut = 0, eventCut = 0, lastCycle = 0;
  function eyeNotSent(actionId: string): void {
    if (eyeState?.command?.action !== actionId) return;
    eyeState = Object.freeze({ ...eyeState, command: null, close: null, settings: null, opening: null });
  }
  try {
    for (const row of cycleStore.all()) {
      if ('appendTo' in row) {
        const parent = requests.get(row.appendTo), head = parent?.commands[0];
        const tailCommand = row.commands[0];
        const tail = row.commands.length === 1 && tailCommand !== undefined ? checkEffectorCommand(tailCommand) : null;
        if (parent?.firstClause !== true || parent.commands.length !== 1 || head?.kind !== 'say'
          || tail?.kind !== 'say' || row.segment !== 1 || row.cycle !== parent.cycle
          || sayAppends.has(row.appendTo) || commands.has(tail.action) || !sameVoice(head, tail)) fail('PERCEPTUAL_JOURNAL_STATE');
        sayAppends.set(row.appendTo, row); commands.set(tail.action, tail); states.set(tail.action, 'UNKNOWN');
        continue; // No new selection, capture cut, live continuation capability or recovery send.
      }
      if (row.firstClause !== undefined && (row.firstClause !== true || row.commands.length !== 1
        || row.commands[0]?.kind !== 'say')) fail('PERCEPTUAL_JOURNAL_STATE');
      if (requests.has(row.requestId) || row.cycle <= lastCycle || row.historyCut < historyCut || row.eventCut < eventCut
        || row.historyCut > historyStore.size() || row.eventCut > eventsStore.size()) fail('PERCEPTUAL_JOURNAL_STATE');
      requests.set(row.requestId, row); lastCycle = row.cycle; historyCut = row.historyCut; eventCut = row.eventCut;
      for (const command of row.commands) {
        if (commands.has(command.action) || (command.kind === 'say' && (command.floor_parent !== undefined
          || (command.floor_function !== undefined && row.firstClause !== true)))) fail('PERCEPTUAL_JOURNAL_STATE');
        commands.set(command.action, checkEffectorCommand(command)); states.set(command.action, 'UNKNOWN');
      }
    }
    for (const row of dispatchStore.all()) {
      const cycle = requests.get(row.requestId);
      if (cycle === undefined || !allCommands(cycle).some(command => command.action === row.actionId)) fail('PERCEPTUAL_JOURNAL_STATE');
      // A restart restores no in-flight capability. Unfinished work remains UNKNOWN; no dispatch is repeated.
      states.set(row.actionId, row.state === 'NOT_SENT' ? 'NOT_SENT' : 'UNKNOWN');
    }
    if (sceneConfig !== null) for (const e of eventsStore.all()) {
      if (e.event === 'visual_scene' || e.event === 'visual') rememberCapture(e, true);
      if (e.event === 'visual_scene') {
        latestScene = e;
        if (e.record.status === 'observed') sceneObservation = e;
      }
      if (semanticConfig !== null && e.event === 'visual_semantic') publishSemanticEntry(e, true);
    }
    if (eyeState !== null) {
      const prefix: EventEntry[] = [];
      // Preserve original cross-stream order. A later control/event must not move
      // before the capture commit that consumed earlier attention.
      for (const stored of journal.recover().records) {
        if (stored.stream === 'events') {
          const e = stored.value as EventEntry;
          if (e.event === 'eye') {
            if (e.resetSources) resetEyeSources();
            reduceEyeEntry(e.record, prefix, e.resetBinding, e.qWindow, e.nativeBodyAsleep);
            // The already admitted strength is historical evidence. A changed
            // current calibration must not rewrite the pending past assessment.
            if (e.record.kind === 'wake_request' && e.ref !== null && e.assessment !== null) {
              const r = e.ref, assessment = e.assessment;
              eyeState = Object.freeze({ ...eyeState!, pending: Object.freeze(eyeState!.pending.map(p =>
                p.ref.body_id === r.body_id && p.ref.session === r.session && p.ref.seq === r.seq
                  ? Object.freeze({ ...p, strength: assessment }) : p)) });
            }
          }
          prefix.push(e);
        } else if (stored.stream === 'cycles') {
          const row = stored.value as CycleRow | CycleAppendRow;
          if ('appendTo' in row) continue;
          if (row.coveredEyeRefs !== undefined) eyeState = commitEyeAttention(eyeState!,
            { items: [], coveredRefs: row.coveredEyeRefs }, row.coveredEyeRefs);
        } else if (stored.stream === 'dispatch') {
          const row = stored.value as DispatchRow;
          if (row.state === 'NOT_SENT') eyeNotSent(row.actionId);
        }
      }
      // Durable intent/pending attention survive; live authority and process-clock
      // windows do not. No send/replay, real sleep or arousal source is reconstructed.
      resetEyeSources();
      freshEyeProcess = prefix.some(e => e.event === 'eye');
    }
    if (visualConfig !== null) for (const e of eventsStore.all()) if (e.event === 'visual' && e.record.kind === 'look_result') {
      latestVisual = e.record;
      if (e.record.status === 'seen' || e.record.status === 'gaze_set') visualGaze = e.record.gaze;
    }
  } catch (error) { journal.close(); throw error; }

  function live(): void { if (closed || fenced || clockFailed) fail('PERCEPTUAL_CLOSED'); }
  function readEntry(actionId: string): ReadEntry | null {
    return historyStore.all().find((entry): entry is ReadEntry => entry.entry === 'read' && entry.action === actionId) ?? null;
  }
  function readOutcome(actionId: string): ReadOutcome | null {
    if (closed || fenced || clockFailed) return 'UNKNOWN';
    if (commands.get(actionId)?.kind !== 'read') return 'UNKNOWN';
    const entry = readEntry(actionId);
    if (entry !== null) {
      if (entry.ref === null || entry.interrupted_by === 'fault') return 'UNKNOWN';
      return entry.complete ? 'COMPLETED' : 'INTERRUPTED';
    }
    if (states.get(actionId) !== 'HANDED_OVER') return 'UNKNOWN';
    if (ledgers.outstanding(lastWall).some(row => row.action === actionId && row.status === 'unknown')) return 'UNKNOWN';
    return null;
  }
  function sayOutcome(actionId: string): ReadOutcome | null {
    if (closed || fenced || clockFailed) return 'UNKNOWN';
    const command = commands.get(actionId);
    if (command?.kind !== 'say' || command.session !== ingress.currentSession()) return 'UNKNOWN';
    const entry = historyStore.all().find(e => e.entry === 'said' && e.action === actionId);
    if (entry?.entry === 'said') {
      if (entry.report === null || entry.interrupted_by === 'fault') return 'UNKNOWN';
      return entry.complete ? 'COMPLETED' : 'INTERRUPTED';
    }
    if (states.get(actionId) !== 'HANDED_OVER') return 'UNKNOWN';
    if (ledgers.outstanding(lastWall).some(row => row.action === actionId && row.status === 'unknown')) return 'UNKNOWN';
    return null;
  }
  function notifyReads(): void {
    expirePreparation();
    for (const [actionId, listeners] of [...waiters]) {
      const result = readOutcome(actionId);
      if (result !== null) for (const finish of [...listeners]) finish(result);
    }
    for (const [actionId, listeners] of [...sayWaiters]) {
      const result = sayOutcome(actionId);
      if (result !== null) for (const finish of [...listeners]) finish(result);
    }
  }
  type AffectTransaction = Readonly<{
    receivedAtMs?: number; admitted?: (result: unknown) => boolean; currentHeard?: (result: unknown) => boolean;
    dispatch?: Readonly<{ command: EffectorCommand; requestId: string; state: DispatchState }>;
  }>;
  function nativeAffectFacts(entries: readonly (HistoryEntry | EventEntry)[], meta: AffectTransaction,
    result: unknown): readonly AffectNativeFact[] {
    const tMs = meta.receivedAtMs ?? lastMono * 1000;
    const timeBasis = meta.receivedAtMs === undefined ? 'CORE_DISPATCH_MONOTONIC_MS' as const : 'CORE_RECEIVE_MONOTONIC_MS' as const;
    const facts: AffectNativeFact[] = [];
    for (const entry of entries) {
      if ('event' in entry) {
        if (entry.event !== 'someone_spoke') continue;
        facts.push(Object.freeze({ kind: 'heard', tMs, timeBasis, ref: entry.ref,
          body_id: entry.ref.body_id, session: entry.ref.session, actionId: null, nonce: null, requestId: null,
          addressed: entry.addressed, current: meta.currentHeard?.(result) === true, late: null, segment: entry.segment,
          edgeTime: Object.freeze({ t: entry.t_end, clock: entry.clock }), observedCoreWallSeconds: entry.observed }));
      } else if (entry.entry === 'heard') {
        facts.push(Object.freeze({ kind: 'heard', tMs, timeBasis, ref: entry.ref,
          body_id: entry.ref.body_id, session: entry.ref.session, actionId: null, nonce: null, requestId: null,
          addressed: entry.addressed.value, current: !entry.late && meta.currentHeard?.(result) === true, late: entry.late,
          segment: entry.segment, edgeTime: entry.at, observedCoreWallSeconds: entry.observed,
          ...(entry.turn === undefined ? {} : { turnEnd: entry.turn.endProbability }) }));
      } else if (entry.entry === 'said' || entry.entry === 'wrote' || entry.entry === 'delivery') {
        const command = commands.get(entry.action);
        if (command === undefined || (command.kind !== 'say' && command.kind !== 'write')) continue;
        const requestId = [...requests.values()].find(row => allCommands(row).some(c => c.action === command.action))?.requestId ?? null;
        const base = { tMs, timeBasis, ref: entry.report, body_id: command.body_id, session: command.session,
          actionId: command.action, nonce: command.nonce, requestId, edgeTime: entry.at, observedCoreWallSeconds: entry.observed };
        facts.push(entry.entry === 'said' ? Object.freeze({ ...base, kind: 'said', complete: entry.complete,
          interruptedBy: entry.interrupted_by, playedUnits: entry.played_units, totalUnits: entry.total_units })
          : Object.freeze({ ...base, kind: 'written', state: entry.state, delivery: entry.delivery }));
      }
    }
    const dispatch = meta.dispatch;
    if (dispatch !== undefined && (dispatch.command.kind === 'say' || dispatch.command.kind === 'write')) {
      const command = dispatch.command;
      facts.push(Object.freeze({ kind: 'dispatch', tMs, timeBasis, ref: null, body_id: command.body_id,
        session: command.session, actionId: command.action, nonce: command.nonce, requestId: dispatch.requestId,
        command: command.kind === 'say' ? 'SAY' : 'WRITE', state: dispatch.state }));
    }
    return Object.freeze(facts);
  }
  function transact<T>(apply: () => T, affect?: AffectTransaction, onCommitted?: (result: T) => void): T {
    const previous = affectPending, pending = collectAffect && affect !== undefined ? [] as (HistoryEntry | EventEntry)[] : null;
    affectPending = pending;
    const previousBody = bodyPending, pendingBody = bodyBridge === null ? null : [] as BodyJournalEntry[];
    bodyPending = pendingBody;
    const previousScene = scenePending, pendingScene = sceneConfig === null ? null : [] as (VisualSceneJournalEntry | VisualJournalEntry)[];
    scenePending = pendingScene;
    const previousSemantic = semanticPending, pendingSemantic = semanticConfig === null ? null : [] as VisualSemanticJournalEntry[];
    semanticPending = pendingSemantic;
    const wasVisuallyAwake = mixedScene && sceneAwake();
    let result: T;
    try { result = journal.transaction(apply); }
    catch (error) { fenced = true; notifyReads(); throw error; }
    finally { affectPending = previous; bodyPending = previousBody; scenePending = previousScene; semanticPending = previousSemantic; }
    onCommitted?.(result); // Reflect the new native hearing cut before any reentrant observer can append a tail.
    if (mixedScene && !wasVisuallyAwake && sceneAwake()) motionWakeSinceMs = lastMono * 1000;
    if (pendingScene !== null) publishSceneEntries(pendingScene);
    if (mixedScene && !sceneAwake()) {
      // Preserve seen facts, but a committed close/sleep/rebind cannot later revive their live clocks.
      sceneLiveSinceMs = Math.max(sceneLiveSinceMs, lastMono * 1000);
      for (const fact of sceneCaptures.values()) fact.time = null;
      liveSceneObservation = null;
      recentVisualCategories.clear();
      motionCues.clear();
      lastCameraMotion = null;
    }
    if (pendingSemantic !== null) for (const entry of pendingSemantic) publishSemanticEntry(entry, false);
    // The original committed journal is authoritative. Never project COMMIT_UNKNOWN or replay cold rows.
    if (bodyBridge !== null) {
      const session = ingress.currentSession(), generation = ingress.generation();
      if (session !== null) {
        if (bodyGeneration !== null && bodyGeneration !== generation) bodyBridge.fence();
        bodyGeneration = generation;
      }
      for (const e of pendingBody ?? []) {
        if (e.record.kind === 'body_summary' && e.timing !== null) bodyBridge.apply(e.record,e.timing);
        else if (e.record.kind === 'body_control_receipt') lastBodyControl = e.record;
      }
    }
    // transaction() includes post-COMMIT file validation. Even COMMIT_UNKNOWN must not publish training facts.
    // Observer failure is outside the transaction/fencing path and cannot reverse committed business work.
    if (pending !== null && affect !== undefined) {
      let facts: readonly AffectNativeFact[] = [], nativeProjectionFailed = false;
      try {
        if (affect.admitted === undefined || affect.admitted(result)) facts = nativeAffectFacts(pending, affect, result);
      } catch { nativeProjectionFailed = true; if (affectNetwork) affectOverflow = true; }
      const waking = continuousOwner?.wakingForecast;
      if (waking && (facts.length || nativeProjectionFailed)) {
        let events: NativeAffectEvent[] = [];
        try {
          const session = ingress.currentSession();
          events = facts.flatMap(fact => {
            if (fact.session !== session) return [];
            if (fact.kind !== 'heard') {
              const command = fact.actionId === null ? undefined : commands.get(fact.actionId);
              if (!command || command.nonce !== fact.nonce || !forecastDispatch.get(command)?.()) return [];
            }
            const event = projectNativeAffectEvent(fact);
            return event === null ? [] : [event];
          });
        } catch { nativeProjectionFailed = true; }
        try { waking.consume({ asOfMs: lastMono * 1000, events, overflow: nativeProjectionFailed }); }
        catch { /* An optional forecast cannot reverse a committed perception. */ }
      }
      if (affectEvents !== null) {
        try {
          if (denseNetwork) for (const entry of pending) {
            if ('event' in entry && entry.event === 'visual_scene') {
              if (entry.record.features === null || !neuralCaptures.has(entry)) continue;
              const projected = visualObservationForN2(entry.record.features, { arrivalMs: entry.arrivalMs, ageMs: entry.ageMs });
              if (affectOverflow || affectEvents.length >= 256) { affectOverflow = true; continue; }
              affectEvents.push(Object.freeze({ index: ++affectIndex, event: null,
                dense: projected, measuredDense: projected, generation: ingress.generation() }));
              continue;
            }
            if ('event' in entry && entry.event === 'visual') {
              if (entry.record.kind !== 'look_result' || entry.record.status !== 'seen' || entry.record.features === null) continue;
              const sample = entry.record.features;
              if (sceneConfig !== null) { if (!neuralCaptures.has(entry)) continue; }
              else {
                const first = eventsStore.all().find(e => e.event === 'visual' && e.record.kind === 'look_result'
                  && e.record.features?.sourceEpoch === sample.sourceEpoch && e.record.features.sampleSeq === sample.sampleSeq);
                if (first?.event !== 'visual' || first.ref.session !== entry.ref.session || first.ref.seq !== entry.ref.seq) continue;
              }
              // Another crop of the same captured image is not another neural measurement.
              const projected = visualObservationForN2(entry.record.features, { arrivalMs: entry.arrivalMs, ageMs: entry.ageMs });
              if (affectOverflow || affectEvents.length >= 256) { affectOverflow = true; continue; }
              affectEvents.push(Object.freeze({ index: ++affectIndex, event: null,
                dense: projected, measuredDense: projected, generation: ingress.generation() }));
              continue;
            }
            if ('event' in entry && entry.event === 'ambient_observation') {
              if (ambient?.mode !== 'perception') continue;
              const projected = projectAmbientObservation(entry.record, entry.arrivalMs, entry.ageMs);
              if (projected !== null) {
                if (affectOverflow || affectEvents.length >= 256) { affectOverflow = true; continue; }
                affectEvents.push(Object.freeze({ index: ++affectIndex, event: null,
                  dense: projected, measuredDense: projected, generation: ingress.generation() }));
              }
              continue;
            }
            if ('event' in entry && entry.event === 'task_feedback') {
              const task = projectTaskFeedback(entry.record);
              if (task !== null) {
                if (affectOverflow || affectEvents.length >= 256) { affectOverflow = true; continue; }
                affectEvents.push(Object.freeze({ index: ++affectIndex, event: null, task, generation: ingress.generation() }));
              }
              continue;
            }
            if (!('event' in entry) || entry.event !== 'affect_features' || affectFeatures?.mode === 'record') continue;
            const measuredDense = affectFeatures?.mode === 'acoustic' ? projectAcousticFeatures(entry, affectFeatures)
              : denseEventForN2(entry.record, entry.arrivalMs, entry.ageMs, 'source-sample-v1');
            if (measuredDense === null) continue;
            if (affectOverflow || affectEvents.length >= 256) { affectOverflow = true; continue; }
            affectEvents.push(Object.freeze({ index: ++affectIndex, event: null, measuredDense, generation: entry.acousticGeneration ?? ingress.generation(),
              ...(affectFeatures?.mode === 'acoustic' ? {} : { dense: denseEventForN2(entry.record, entry.arrivalMs, entry.ageMs) }) }));
          }
          for (const fact of facts) {
            const event = projectNativeAffectEvent(fact);
            if (event === null) continue;
            if (affectOverflow || affectEvents.length >= 256) { affectOverflow = true; continue; }
            affectEvents.push(Object.freeze({ index: ++affectIndex, event, generation: ingress.generation() }));
          }
        } catch { affectOverflow = true; }
      }
      // Recording failure never discards an already captured network event or changes business work.
      try { if (facts.length !== 0) affectSink?.(facts); }
      catch { /* A record-only observer cannot retry, reverse or fence the native operation. */ }
      try {
        if ((observeAcoustic !== undefined || featureSink !== undefined) && (affect.admitted === undefined || affect.admitted(result))) {
          const features = pending.filter((entry): entry is AffectFeatureJournalEntry =>
            'event' in entry && entry.event === 'affect_features');
          // Consume only the original admitted cut. A callback cannot relabel it with a later link generation.
          if (observeAcoustic !== undefined) {
            const generation = ingress.generation();
            for (const entry of features) {
              try {
                if (choiceInput && observationConfig) {
                  if (!acousticWake?.current()) {
                    choiceInput.clear();
                    acousticWake = choiceInput.wake();
                    observeAcoustic = createAcousticObservation(observationConfig);
                  }
                  if (!acousticWake?.current() || acousticWake.generation !== entry.acousticGeneration) continue;
                  if (acousticWake.sinceMs > 0 && (entry.acousticStartLowerMs === undefined || entry.acousticStartLowerMs < acousticWake.sinceMs)) {
                    if (entry.record.groups.B12 !== undefined) choiceInput.clear();
                    continue;
                  }
                }
                const read = observeAcoustic(entry, generation);
                if (choiceInput && entry.record.groups.B12 !== undefined
                  && !read?.samples.some(s => s.group === 'B12')) choiceInput.clear();
                if (read !== null) acousticSink!(read, bodyVisuallyAsleep, lastBodyWakeMs);
              } catch { /* An optional observer cannot fence the original transaction or its recorder. */ }
            }
          }
          if (features.length !== 0) featureSink?.(Object.freeze(features));
        }
      } catch { /* Numeric recording has the same post-commit, non-controlling observer boundary. */ }
    }
    flushContinuous();
    return result;
  }
  function projectRows(rows: readonly AffectQueuedEvent[], owner: NativeAffectContinuousOwner) {
    return Object.freeze(rows.flatMap<NativeAffectEvent | LiveNetworkN2Event>(row => {
      if (row.direct !== undefined) return owner.physiologyProfile === 'P16-v1' ? [row.direct] : [];
      if (row.task !== undefined) return owner.taskFeedbackProfile === TASK_FEEDBACK_PROFILE ? [row.task] : [];
      if (row.dense !== undefined && Object.hasOwn(row.dense.groups, 'V12') && owner.visualProfile !== 'V12-frame-v1') return [];
      if (row.dense !== undefined && Object.hasOwn(row.dense.groups, 'A12') && owner.ambientProfile !== 'A12-v1') return [];
      const value = (owner.measurementProfile === undefined ? row.dense : row.measuredDense) ?? row.event;
      return value === null ? [] : [value];
    }));
  }
  function flushContinuous(): void {
    if (continuousOwner === null || affectEvents === null || affectSession === null) return;
    const owner = continuousOwner, rows = affectEvents.filter(row => row.index > affectConsumed);
    if (rows.length === 0 && !affectOverflow) return;
    if (owner.measurementProfile !== undefined) {
      const external = rows.filter(row => row.direct === undefined && row.task === undefined);
      if (external.length !== 0) {
        const generation = ingress.generation();
        if (ingress.currentSession() === null || (continuousGeneration !== null && continuousGeneration !== generation)
          || external.some(row => row.generation !== generation)) affectOverflow = true;
        continuousGeneration = generation;
      }
    }
    const n2Events = projectRows(rows, owner);
    // This committed cut stays consumed even if the numerical observer fails.
    affectConsumed = Math.max(affectConsumed, ...rows.map(row => row.index));
    affectEvents = affectEvents.filter(row => row.index > affectConsumed);
    continuousEventCount += n2Events.length;
    const voiceCutGeneration = ingress.generation();
    try { owner.consume(Object.freeze({ startMs: affectSession.startMs, asOfMs: lastMono * 1000,
      events: Object.freeze(rows.flatMap(row => row.event === null ? [] : [row.event])), n2Events, overflow: affectOverflow }));
      // An owner is bound to its first successfully consumed live link, never re-bound
      // to a later session by projecting its old recurrent state again.
      if (voiceConfig !== undefined && voiceOwnerGeneration === null && continuousOwner === owner
        && ingress.currentSession() !== null && ingress.generation() === voiceCutGeneration) voiceOwnerGeneration = voiceCutGeneration;
    }
    catch { affectOverflow = true; }
  }
  function continuousCapture(): (NativeAffectContinuousRead & Readonly<{ owner: NativeAffectContinuousOwner }>) | undefined {
    if (continuousOwner === null) return undefined;
    if (continuousGeneration !== null && continuousGeneration !== ingress.generation()) affectOverflow = true;
    flushContinuous();
    const owner = continuousOwner, asOfMs = lastMono * 1000, eventCount = continuousEventCount;
    continuousEventCount = 0;
    let session: LiveNetworkN2Session | null = null;
    try { session = owner.capture(asOfMs); } catch { affectOverflow = true; }
    let forecastCut: NativeForecastCut | null | undefined;
    if (owner.wakingForecast) {
      try { forecastCut = owner.wakingForecast.capture(asOfMs); } catch { forecastCut = null; }
    }
    return Object.freeze({ owner, session, asOfMs, eventCount, ...(forecastCut === undefined ? {} : { forecastCut }) });
  }
  function valid(captured: Pick<Captured, 'session' | 'generation'>, passive: boolean): boolean {
    if (closed || fenced || clockFailed) return false;
    try {
      if (passive) {
        // No callbacks, I/O or listeners here, including on failure. These are the original passive readers.
        if (!passiveCurrent()) return false;
      } else sample();
      // Display freshness belongs to the next snapshot. A captured decision keeps the
      // Host's original opportunity deadline; session/clock-generation changes still revoke it.
      return captured.session === ingress.currentSession() && captured.generation === ingress.generation();
    } catch { clockFailed = true; return false; }
  }
  function sceneAwake(): boolean {
    return !bodyVisuallyAsleep && sceneConfig !== null && eyeState?.device.state === 'open' && eyeState.device.frame_ready
      && !(eyeState.sleep.bound && eyeState.sleep.asleep) && eyeState.binding?.session === ingress.currentSession();
  }
  function captureAgeMs(key: string): number | null {
    if (!sceneAwake()) return null;
    const time = sceneCaptures.get(key)?.time, now = lastMono * 1000;
    return time != null && time.generation === ingress.generation() && time.entry.record.session === ingress.currentSession()
      && time.entry.ageMs !== null && now >= time.entry.arrivalMs
      ? time.entry.ageMs + time.offsetMs + now - time.entry.arrivalMs : null;
  }
  function sceneView(): VisualSceneView {
    const entry = sceneObservation, record = entry?.record.status === 'observed' ? entry.record : null;
    const live = entry !== null && liveSceneObservation?.entry === entry && liveSceneObservation.generation === ingress.generation()
      && entry.record.session === ingress.currentSession() && lastMono * 1000 >= entry.arrivalMs;
    function age(ref: VisualObjectSourceRef | undefined): number | null {
      return ref === undefined || record === null || !live ? null : captureAgeMs(captureKey(sourceFrame(record.frame, ref), record));
    }
    const source = semanticSource;
    const sourceKnown = !mixedScene || record !== null && source?.generation === ingress.generation()
      && source.session === record.session && captureDomain(source.frame, { body_id: body.body_id, session: source.session }) === captureDomain(record.frame, record);
    const ageMs = mixedScene ? age(record?.frame) : live && currentWakeExposure(entry.arrivalMs, entry.ageMs)
      ? lastMono * 1000 - entry.arrivalMs + entry.ageMs : null;
    const unavailable = liveScene?.entry === latestScene && liveScene?.generation === ingress.generation()
      && latestScene?.record.session === ingress.currentSession() && latestScene.record.status === 'unavailable';
    const status = unavailable ? 'unavailable' : !sceneAwake() || !sourceKnown || ageMs === null ? 'unknown'
      : ageMs > sceneConfig!.maxAgeMs ? 'stale' : 'current';
    const handRelation = sceneConfig?.version === VISUAL_SCENE_V2_IFACE ? sceneConfig.handRelation : undefined;
    const bound = record !== null && relationBound(record);
    const spatial = sceneConfig?.version === VISUAL_SCENE_V2_IFACE ? sceneConfig.spatial : undefined;
    const spatialBound = record !== null && sceneConfig !== null && visualSceneSpatialBound(record, sceneConfig);
    const objectViews = record?.iface !== VISUAL_SCENE_V2_IFACE || sceneConfig?.version !== VISUAL_SCENE_V2_IFACE ? undefined
      : (record.objects?.items ?? []).map(item => {
        const categoryAgeMs = age(item.category?.sourceRef), positionAgeMs = age(item.position?.sourceRef);
        const state = (age: number | null, limit: number) => age === null ? 'unknown' as const : age > limit ? 'stale' as const : 'current' as const;
        return Object.freeze({ categoryStatus: state(categoryAgeMs, sceneConfig.objectMaxAgeMs.category), categoryAgeMs,
          positionStatus: state(positionAgeMs, sceneConfig.objectMaxAgeMs.position), positionAgeMs,
          trackHint: hash(JSON.stringify([captureDomain(record.frame, record), item.trackId])).slice(0, 24),
          ...(spatial === undefined ? {} : (() => {
            const parentAge = spatialBound ? age(item.spatial?.sourceRef) : null;
            // Retain the older exposure as the conservative source; never re-anchor on arrival/heartbeat.
            const spatialAgeMs = parentAge === null || item.spatial == null ? null
              : parentAge + Math.max(0, item.spatial.colorTimestampUs - item.spatial.depthTimestampUs) / 1000;
            return { spatialStatus: state(spatialAgeMs, spatial.maxAgeMs), spatialAgeMs };
          })()),
          ...(handRelation === undefined ? {} : (() => {
            const relationAgeMs = bound ? age(item.relation?.sourceRef) : null;
            return { relationStatus: state(relationAgeMs, handRelation.maxAgeMs), relationAgeMs };
          })()) });
      });
    const earlierDetections: NonNullable<VisualSceneView['earlierDetections']>[number][] = [];
    if (status === 'current' && record?.iface === VISUAL_SCENE_V2_IFACE && sceneConfig?.version === VISUAL_SCENE_V2_IFACE) {
      const matched = motionCues.get(motionKey(record.frame, record));
      const cue = matched?.generation === ingress.generation() && lastMono * 1000 <= matched.expiresMs
        && ageMs !== null && ageMs <= REINSPECTION_MAX_AGE_MS ? matched.sample : undefined;
      for (const [index, recent] of recentVisualCategories) {
        const seenAgeMs = captureAgeMs(recent.key), category = sceneConfig.detector?.classLabels[index];
        if (category === undefined || seenAgeMs === null || seenAgeMs > recentVisualLimitMs) continue;
        const stillSeen = record.objects?.items.some((item, i) => item.category?.classIndex === index
          && item.visibility === 'observed' && objectViews?.[i]?.categoryStatus === 'current' && objectViews[i]?.positionStatus === 'current');
        if (stillSeen) continue;
        const original = sceneCaptures.get(recent.key);
        const domain = captureDomain(record.frame, record);
        const canAim = seenAgeMs <= REINSPECTION_MAX_AGE_MS && original !== undefined
          && captureDomain(original.frame, original.captureRef) === domain && original.frame.sampleSeq < record.frame.sampleSeq
          && (lastCameraMotion?.domain !== domain || original.frame.sampleSeq > lastCameraMotion.seq);
        const eligible = canAim ? recent.samples.filter(sample => {
          const age = captureAgeMs(sample.key);
          return age !== null && age <= recentVisualLimitMs
            && (lastCameraMotion?.domain !== domain || sample.sampleSeq > lastCameraMotion.seq);
        }) : [];
        const reinspection = eligible.length > 0 ? suggestReinspection(eligible, record.frame, cue) : undefined;
        earlierDetections.push(Object.freeze({ category, ageMs: Math.ceil(seenAgeMs), ...(reinspection && { reinspection }) }));
      }
    }
    return Object.freeze({ status, why: unavailable ? latestScene!.record.why : !sceneAwake() ? 'eyes_or_session_unavailable'
      : !sourceKnown ? 'capture_source_unknown' : ageMs === null ? 'age_unknown' : status === 'stale' ? 'stale_capture' : null,
      ageMs, observation: record, classLabels: sceneConfig!.detector?.classLabels ?? null,
      ...(earlierDetections.length === 0 ? {} : { earlierDetections: Object.freeze(earlierDetections) }),
      ...(handRelation === undefined ? {} : { handRelation: true as const }),
      ...(spatial === undefined ? {} : { spatial: true as const }),
      ...(objectViews === undefined ? {} : { objectViews: Object.freeze(objectViews) }) });
  }
  function semanticView(): VisualSemanticView {
    const entry = latestSemantic, record = entry?.record ?? null, frame = record?.frame, now = lastMono * 1000;
    const live = entry !== null && liveSemantic?.entry === entry && liveSemantic.generation === ingress.generation()
      && entry.record.session === ingress.currentSession() && now >= entry.arrivalMs;
    const ageMs = live && entry.ageMs !== null ? entry.ageMs + now - entry.arrivalMs : null;
    const source = semanticSource;
    const sourceKnown = frame !== undefined && source?.generation === ingress.generation()
      && source.session === ingress.currentSession() && source.frame.sourceEpoch === frame.sourceEpoch && source.frame.clock === frame.clock;
    const currentScene = liveSceneObservation?.generation === ingress.generation()
      && liveSceneObservation.entry.record.session === ingress.currentSession()
      && liveSceneObservation.entry.record.status === 'observed' ? liveSceneObservation.entry.record.frame : null;
    let sceneRelation: VisualSemanticView['sceneRelation'] = 'unknown';
    if (frame !== undefined && currentScene !== null && frame.sourceEpoch === currentScene.sourceEpoch && frame.clock === currentScene.clock) {
      if (JSON.stringify(frame) === JSON.stringify(currentScene)) sceneRelation = 'same_capture';
      else if (frame.sampleSeq < currentScene.sampleSeq && frame.t <= currentScene.t) sceneRelation = 'earlier_capture';
    }
    const status = !sceneAwake() || !sourceKnown || ageMs === null ? 'unknown'
      : ageMs > semanticConfig!.maxAgeMs ? 'stale' : record?.status === 'unavailable' ? 'unavailable' : 'current';
    return Object.freeze({ status, ageMs, record, sceneRelation,
      why: status === 'unknown' ? 'capture_age_or_source_unknown' : status === 'stale' ? 'stale_capture'
        : status === 'unavailable' ? record!.why : null });
  }
  function visualAwake(): boolean {
    return !bodyVisuallyAsleep && visualConfig !== null && eyeState?.device.state === 'open' && eyeState.device.frame_ready
      && !(eyeState.sleep.bound && eyeState.sleep.asleep) && eyeState.binding?.session === ingress.currentSession();
  }
  function voiceBusy(): boolean {
    return ledgers.outstanding(lastWall).some(row => row.kind === 'say' && row.status === 'in_progress');
  }
  function visualFrameCurrent(frame: VisualRamFrame | null): frame is VisualRamFrame {
    return frame !== null && frame.content !== null && !consumedVisualFrames.has(frame) && frame.generation === ingress.generation()
      && frame.record.session === ingress.currentSession() && visualAwake()
      && lastMono * 1000 - frame.arrivalMs + frame.ageMs <= VISUAL_GLANCE_LIMITS.maxFrameAgeMs;
  }
  function visualImageAge(frame: VisualRamFrame | undefined | null, asOfMs: number): number | null {
    if (frame == null || frame.generation !== ingress.generation() || frame.record.session !== ingress.currentSession()
      || asOfMs < frame.arrivalMs) return null;
    const ageMs = asOfMs - frame.arrivalMs + frame.ageMs;
    return Number.isFinite(ageMs) && ageMs >= 0 ? ageMs : null;
  }
  function visualOutputBasis(entries: readonly HistoryEntry[], events: readonly EventEntry[], asOfMs: number): ReadonlyMap<string, VisualOutputBasis> {
    const actions = new Set(entries.flatMap(e => e.entry === 'said' || e.entry === 'wrote' || e.entry === 'delivery' ? [e.action] : []));
    const result = new Map<string, VisualOutputBasis>();
    for (const row of requests.values()) {
      if (row.visualMetadataSha256 === undefined || row.eventCut > events.length) continue;
      const outputs = allCommands(row).filter(c => (c.kind === 'say' || c.kind === 'write') && actions.has(c.action));
      if (outputs.length === 0) continue;
      // Full normalized result, not JPEG/sample identity; later LOOKs cannot bind an old output.
      const originals = events.slice(0, row.eventCut).filter(e => e.event === 'visual' && e.record.kind === 'look_result'
        && e.record.status === 'seen' && hash(JSON.stringify(e.record)) === row.visualMetadataSha256);
      if (originals.length !== 1) continue;
      const liveFrame = outputVisualFrames.get(row);
      const imageAgeMs = liveFrame !== undefined && hash(JSON.stringify(liveFrame.record)) === row.visualMetadataSha256
        ? visualImageAge(liveFrame, asOfMs) : null;
      const basis = Object.freeze({ imageAgeMs,
        meaning: 'An image was taken for the choice behind this output. That past image is not evidence of the current scene or proof that it was understood.' });
      for (const command of outputs) result.set(command.action, basis);
    }
    return result;
  }
  function visualSituation(events: readonly EventEntry[] = eventsStore.all(),
    semantics: VisualSemanticView | null = semanticConfig === null ? null : semanticView()): NativeVisualSituation | null {
    if (visualConfig === null) return null;
    const actions: VisualAct['action'][] = [], linked = ingress.currentSession() !== null && eyeState?.binding?.session === ingress.currentSession();
    const asleep = bodyVisuallyAsleep || (eyeState?.sleep.bound === true && eyeState.sleep.asleep);
    if (linked && !asleep) {
      if (eyeState?.device.state === 'open' || eyeState?.device.state === 'opening') actions.push('CLOSE_EYES');
      else actions.push('OPEN_EYES');
      actions.push('SET_GAZE');
      const pending = pendingVisual !== null && pendingVisual.session === ingress.currentSession()
        && pendingVisual.generation === ingress.generation() && lastMono * 1000 - pendingVisual.atMs < VISUAL_GLANCE_LIMITS.maxFrameAgeMs;
      if (visualAwake() && !voiceBusy() && !pending && lastMono * 1000 - lastLookMs >= VISUAL_GLANCE_LIMITS.minLookIntervalMs) actions.push('LOOK');
    }
    const frameAvailable = visualFrameCurrent(visualFrame);
    const lastSeen = [...events].reverse().find(e => e.event === 'visual' && e.record.kind === 'look_result' && e.record.status === 'seen');
    const liveFrame = lastSeen?.event === 'visual' && latestLiveVisual !== null
      && hash(JSON.stringify(lastSeen.record)) === hash(JSON.stringify(latestLiveVisual.record)) ? latestLiveVisual : null;
    const lastObservation = lastSeen === undefined ? null : {
      imageAgeMs: visualImageAge(liveFrame, lastMono * 1000),
      inputUseAtCapture: liveFrame === null ? 'unknown' : consumedVisualFrames.has(liveFrame) ? 'taken_for_decision_input' : 'not_taken',
    };
    let focus: OrientPlan | undefined;
    if (orient && visualAwake()) {
      orient.synchronize(ingress.generation(), visualTask);
      const now = lastMono * 1000;
      const fresh = lastPhysiology && lastPhysiology.known[1] && lastPhysiology.atMs >= lastBodyWakeMs
        && now >= lastPhysiology.atMs && now - lastPhysiology.atMs <= 2000;
      const reading = ledgers.outstanding(lastWall).some(row => row.kind === 'read' && row.status === 'in_progress');
      focus = orient.plan(visualGaze, { reading, fatigue: fresh ? lastPhysiology!.values[1]! : null }, now);
    }
    const situation = Object.freeze({ enabled: true as const, gaze: visualGaze, availableActions: Object.freeze(actions), frameAvailable,
      text: JSON.stringify({ purpose: 'visual-situation', eyes: eyeState?.device.state ?? 'unknown', gaze: visualGaze,
        availableActions: actions, view: frameAvailable ? 'one-frame-attached-to-this-call' : 'no-image-in-this-call',
        lastResult: latestVisual === null ? null : { status: latestVisual.status, why: latestVisual.why }, lastObservation,
        attention: lastAttention === null ? null : { cause: lastAttention.cause, x: lastAttention.x, y: lastAttention.y,
          ageMs: lastMono * 1000 - lastAttention.atMs },
        ...(orient && focus ? { orientation: orient.view(focus) } : {}),
        notice: semantics?.status === 'current'
          ? 'Opening eyes does not prove a view. LOOK image input and the model description under now.visual_semantics are separate. The description concerns its own captured frame and age, not an attached image or proof of the present scene. Neither source establishes that an object is absent or still present now.'
          : 'Opening eyes does not prove a view. A LOOK brings one panorama and focus from one frame; no continuous video. Taken for decision input does not mean understood. An older image is not a current observation. Without a new image the present scene is unobserved; this does not establish that an object is absent or still present.' }) });
    if (focus) orientOffers.set(situation, focus);
    return situation;
  }
  function dispatch(row: CycleRow): PerceptualDispatch {
    return Object.freeze({ kind: 'PERCEPTUAL_DISPATCH',
      commands: Object.freeze(allCommands(row).map(command => Object.freeze({
        actionId: command.action, kind: command.kind === 'say' ? 'SAY' as const : command.kind === 'write' ? 'WRITE' as const
          : command.kind === 'read' ? 'READ' as const : command.kind === 'look' ? 'LOOK' as const : command.kind === 'set_gaze' ? 'SET_GAZE' as const : command.kind === 'close_eyes' ? 'CLOSE_EYES' as const : command.kind === 'body_control' ? 'BODY_CONTROL' as const : 'OPEN_EYES' as const,
        state: states.get(command.action) ?? 'UNKNOWN',
      }))),
      readActionId: row.commands.find(command => command.kind === 'read')?.action ?? null,
      ...(sayContinuations.has(row.requestId) ? { sayContinuation: sayContinuations.get(row.requestId)! } : {}) });
  }
  function prepare(action: PerceptualAction | null, captured: Captured, cycle: number, floorFunction?: SayCommand['floor_function']): readonly EffectorCommand[] {
    if (action === null) return Object.freeze([]);
    const session = captured.session;
    if (session === null) fail('NO_BODY_SESSION');
    const base = { iface: EDGE_IFACE, body_id: body.body_id, session } as const;
    const result: EffectorCommand[] = [];
    if (action.kind === 'output') {
      if (action.option !== 'SPEAK' && action.option !== 'ASK') fail('PERCEPTUAL_ACTION');
      const u = action.utterance;
      // R's decoded complete V5 utterance is used; the original Host selects/authorizes the action.
      if (u.mode === 'SAY' || u.mode === 'BOTH') {
        const source = captured.continuous;
        const prosody = u.prosody ?? (source && source.owner === continuousOwner
          ? source.forecastCut?.expression?.(lastMono * 1000) : undefined);
        result.push(checkEffectorCommand({
          ...base, kind: 'say', action: 'say-' + cycle + '-' + fresh(), nonce: fresh(), text: u.say, lang: u.lang ?? null,
          ...(prosody === undefined ? {} : { prosody }),
          ...(u.priority === undefined ? {} : { priority: u.priority }),
          ...(floorFunction === undefined ? {} : { floor_function: floorFunction }),
        }));
      }
      if (u.mode === 'WRITE' || u.mode === 'BOTH') result.push(checkEffectorCommand({
        ...base, kind: 'write', action: 'write-' + cycle + '-' + fresh(), nonce: fresh(), device: 'chat', text: u.write,
      }));
      if (result.length === 0) fail('PERCEPTUAL_ACTION');
    } else if (action.kind === 'visual') {
      const act = captureVisualAct(action.action), current = visualSituation();
      if (act === null || current === null || !captured.visual?.availableActions.includes(act.action)
        || !current.availableActions.includes(act.action)) fail('VISUAL_ACTION_UNAVAILABLE');
      if (act.action === 'OPEN_EYES' || act.action === 'CLOSE_EYES') {
        result.push(checkEffectorCommand({ ...base, iface: EYE_IFACE,
          kind: act.action === 'OPEN_EYES' ? 'open_eyes' : 'close_eyes',
          action: 'eye-' + cycle + '-' + fresh(), nonce: fresh() }));
      } else if (act.action === 'LOOK' || act.action === 'SET_GAZE') {
        const liveFocus = orientOffers.get(current), shown = orientOffers.get(captured.visual);
        const focus = liveFocus && act.gaze !== undefined
          ? { ...liveFocus, role: 'explicit' as const, gaze: act.gaze, source: null }
          : liveFocus && sameOrientChoice(shown, liveFocus) ? liveFocus : undefined;
        const command = checkEffectorCommand({ ...base, iface: VISUAL_GLANCE_IFACE,
          kind: act.action === 'LOOK' ? 'look' : 'set_gaze', action: 'visual-' + cycle + '-' + fresh(), nonce: fresh(),
          gaze: act.gaze ?? focus?.gaze ?? current.gaze, event: null });
        result.push(command);
        if (focus) orientCommands.set(command, focus);
      }
    } else if (action.kind === 'read') {
      const item = label(action.item, 16, 'READ_ITEM'), shown = captured.offered.get(item), current = ingress.cueByHandle(item);
      if (!shown || !current || current.device !== shown.device || current.item !== shown.item || current.upto !== shown.upto)
        fail('ITEM_NOT_OFFERED');
      if (ledgers.outstanding(lastWall).some(row => row.kind === 'read' && row.status === 'in_progress')) fail('ALREADY_READING');
      result.push(checkEffectorCommand({ ...base, kind: 'read', action: 'read-' + cycle + '-' + fresh(), nonce: fresh(),
        device: shown.device, item: shown.item, from: shown.upto }));
    } else fail('PERCEPTUAL_ACTION');
    return Object.freeze(result);
  }

  /** A native sender may synchronously admit the original playback before its
   * handover return. Only inspect new committed history within this dispatch. */
  function playbackDuringDispatch(command:SayCommand,start:number|null):FirstSayPlayback|null {
    if (start===null) return null;
    const end=historyStore.size();
    for (let index=start;index<end;index++) {
      const entry=journal.committedHistoryAt(index)?.entry;
      if (entry?.entry==='said' && entry.action===command.action && entry.report!==null &&
          entry.report.body_id===command.body_id && entry.report.session===command.session) {
        // Native playback admission already checked this action's journaled nonce.
        return {...entry.report,action:command.action,nonce:command.nonce,
          played_units:entry.played_units,total_units:entry.total_units,complete:entry.complete};
      }
    }
    return null;
  }

  /** The same once-only dispatch path serves original cognition and explicitly
   * trusted engineering eye commands. No new runner, retry or recovery send. */
  function sendBatch(row: Pick<CycleRow, 'requestId' | 'commands'>, captured: Pick<Captured, 'session' | 'generation'>, validateBeforeSend: () => boolean, at: Readonly<{ t: number; clock: string }>): void {
    // A continuation shares the request ID but dispatches a distinct batch. Only the original row owns this time.
    const original = observeCommits && row.commands[0]?.kind === 'say' ? requests.get(row.requestId) : undefined;
    for (const command of row.commands) {
      const forecast = continuousOwner?.wakingForecast;
      if (forecast && (command.kind === 'say' || command.kind === 'write')) {
        try {
          const stamp = forecast.captureDispatch();
          if (stamp) forecastDispatch.set(command, stamp);
        } catch { /* Missing forecast provenance leaves the original send and settlement intact. */ }
      }
      let result: unknown = 'not_sent';
      let allowed = false;
      if (valid(captured, false)) {
        try { allowed = validateBeforeSend() === true; } catch { allowed = false; }
      }
      // Only passive time/current RAM after the original final guard.
      if (allowed && valid(captured, true) && !(command.kind === 'say' && command.floor_parent && (captured as Captured).hearingSignal?.aborted)) {
        const focus = orientCommands.get(command);
        if (!focus || !orient || focus.role === 'explicit' || (visualAwake() && orient.current(focus, lastMono * 1000))) {
          if (orient && focus && (command.kind === 'look' || command.kind === 'set_gaze'))
            orient.begin(command, focus, lastMono * 1000);
          try { result = send(command); } catch { result = undefined; }
          if (result === 'handed_over' && original === row && original.commands[0] === command) {
            const observed = liveCommits?.get(original);
            if (observed) observed.firstSayHandover = Object.freeze({ actionId: command.action, atMs: processClock() });
          }
        }
      }
      const bodyControl = command.kind === 'body_control';
      const visual = command.kind === 'look' || command.kind === 'set_gaze';
      const eye = command.kind === 'close_eyes' || command.kind === 'open_eyes';
      const actual = visual ? eventsStore.all().some(e => e.event === 'visual' && e.record.kind === 'look_result'
        && e.record.action === command.action && e.record.nonce === command.nonce) : bodyControl ? eventsStore.all().some(e => e.event === 'body' && e.record.kind === 'body_control_receipt'
        && e.record.action === command.action && e.record.nonce === command.nonce) : eye ? eventsStore.all().some(e => e.event === 'eye' && e.ref?.session === command.session
        && ((e.record.kind === 'sensory_status' && e.record.action === command.action && e.record.nonce === command.nonce)
          || ((e.record.kind === 'wake_request' || e.record.kind === 'reflex_open')
            && e.record.close_action === command.action && e.record.close_nonce === command.nonce)))
        : historyStore.all().some(entry => entry.entry !== 'heard' && entry.entry !== 'vocalized' && entry.action === command.action
          && (entry.entry === 'read' ? entry.ref !== null : entry.report !== null));
      if (result === 'not_sent' && actual) result = undefined;
      const state: DispatchState = result === 'handed_over' ? 'HANDED_OVER' : result === 'not_sent' ? 'NOT_SENT' : 'UNKNOWN';
      transact(() => {
        if (state === 'NOT_SENT' && !bodyControl && !visual) { if (eye) eyeNotSent(command.action); else ingress.notSent(command, at); }
        else if (state === 'UNKNOWN' && !eye && !bodyControl && !visual) ingress.outputUnknown(command);
        dispatchStore.append(Object.freeze({ requestId: row.requestId, actionId: command.action, state }));
      }, !collectAffect ? undefined : { dispatch: { command, requestId: row.requestId, state } });
      states.set(command.action, state);
      if (visual && state === 'NOT_SENT') {
        if (pendingVisual?.action === command.action) pendingVisual = null;
        orient?.cancel(command.action);
      }
      notifyReads();
    }
  }

  /** Existing driver receives only the resulting percept. Reflex sensing is not a new model loop,
   * and its metadata-only transaction claims no unpresented dialogue/history cuts. */
  function visualReflex(record: VisualAttentionRecord): boolean {
    if (record.cameraMotion && orient && visualAwake()) {
      const bounds = ingress.clockBounds(record.session, record.frame.clock, record.frame.t);
      if (bounds && bounds.lo * 1000 >= lastBodyWakeMs) orient.cameraMoved(record.frame, bounds.lo * 1000, lastMono * 1000);
    }
    if (record.cameraMotion && visualConfig !== null && sceneAwake()) {
      const domain = captureDomain(record.frame, record);
      if (semanticSource === null || domain === captureDomain(semanticSource.frame, { body_id: body.body_id, session: semanticSource.session })) {
        const previous = lastCameraMotion?.domain === domain ? lastCameraMotion.seq : -1;
        lastCameraMotion = { domain, seq: Math.max(previous, record.frame.sampleSeq) };
      }
    }
    if (visualConfig === null || !visualAwake() || voiceBusy() || record.selfCaused || record.cameraMotion || record.strength < 0.15) return false;
    const dynamics = record.dynamicsVersion === 'visual-dynamics/1';
    // A V0 null cause remains unknown; attending under the existing reflex grant does not assert an external cause.
    // V0 strength already includes its own habituation, so it neither reads nor updates the legacy accumulator.
    const bounds = ingress.clockBounds(record.session, record.frame.clock, record.frame.t), nowMs = lastMono * 1000;
    if (bounds === null || bounds.lo > lastMono || bounds.lo * 1000 < lastBodyWakeMs || (lastMono - bounds.lo) * 1000 > VISUAL_GLANCE_LIMITS.maxAttentionAgeMs) return false;
    if (orient) {
      orient.synchronize(ingress.generation(), visualTask);
      orient.cue(record, bounds.lo * 1000, nowMs);
    }
    if (!dynamics) {
      const x = record.point?.x ?? null, y = record.point?.y ?? null, prior = lastAttention;
      const same = prior !== null && prior.cause === record.cause && nowMs - prior.seenAtMs < 5000
        && (x === null ? prior.x === null : prior.x !== null && Math.abs(x - prior.x) < 0.1)
        && (y === null ? prior.y === null : prior.y !== null && Math.abs(y - prior.y) < 0.1);
      const count = same ? Math.min(5, prior!.count + 1) : 0;
      // An unchanged peripheral region habituates; a new region remains independently interesting.
      if (same && nowMs - prior!.atMs < Math.min(30000, 1000 * 2 ** prior!.count)) {
        lastAttention = Object.freeze({ ...prior!, seenAtMs: nowMs }); return false;
      }
      lastAttention = Object.freeze({ cause: record.cause, x, y, atMs: nowMs, seenAtMs: nowMs, count });
    }
    if (visualConfig.reflex === 'REPORT_ONLY') return true;
    const situation = visualSituation();
    const look = visualConfig.reflex === 'ORIENT_AND_SEE';
    if (situation === null || !situation.availableActions.includes(look ? 'LOOK' : 'SET_GAZE')) return false;
    const session = ingress.currentSession();
    if (session === null) return false;
    const gaze = record.point === null ? dynamics ? Object.freeze({ x: 0.5, y: 0.5, zoom: 1 }) : visualGaze
      : Object.freeze({ ...visualGaze, x: record.point.x, y: record.point.y });
    const requestId = 'visual-reflex-' + hash(JSON.stringify([record.session, record.seq]));
    if (requests.has(requestId)) return false;
    const cycle = Math.max(lastCycle, ledgers.maxCycle()) + 1;
    const command = checkEffectorCommand({ iface: VISUAL_GLANCE_IFACE, kind: look ? 'look' : 'set_gaze',
      body_id: body.body_id, session, action: 'visual-' + cycle + '-' + fresh(), nonce: fresh(), gaze,
      event: Object.freeze({ session: record.session, seq: record.seq }) });
    const captured = Object.freeze({ session, generation: ingress.generation() });
    const row: CycleRow = Object.freeze({ requestId, cycle, digest: hash(JSON.stringify(record)), historyCut, eventCut,
      commands: Object.freeze([command]) });
    const at = Object.freeze({ t: lastWall, clock: 'core' });
    transact(() => cycleStore.append(row));
    requests.set(requestId, row); lastCycle = cycle;
    commands.set(command.action, command); states.set(command.action, 'UNKNOWN');
    if (look) { lastLookMs = nowMs; pendingVisual = Object.freeze({ action: command.action, session,
      generation: captured.generation, atMs: nowMs }); }
    sendBatch(row, captured, () => visualAwake() && !voiceBusy(), at);
    return !look;
  }

  /** A bounded view of the original journal, not a second memory store. The first committed cut covering
   * an input identifies its earlier opportunity; a later action must not be attached by proximity. */
  function priorProcessingView(entries: readonly HistoryEntry[], start: number,
    outstanding: readonly OutstandingOutput[]): ReadonlyMap<HistoryEntry, PriorProcessing> {
    const covered = new Map<HistoryEntry, CycleRow>();
    let previousCut = 0;
    for (const row of requests.values()) {
      for (let i = Math.max(start, previousCut); i < Math.min(row.historyCut, historyCut); i++) {
        const entry = entries[i]!;
        if (entry.entry === 'heard' || entry.entry === 'read') covered.set(entry, row);
      }
      previousCut = row.historyCut;
      if (previousCut >= historyCut) break;
    }
    const actions = new Set([...covered.values()].flatMap(row => allCommands(row).map(command => command.action)));
    const reports = new Map<string, HistoryEntry>();
    for (const entry of entries) if ('action' in entry && actions.has(entry.action)) reports.set(entry.action, entry);
    const pending = new Map(outstanding.map(row => [row.action, row.status]));
    const resultOf = (command: EffectorCommand): PriorProcessing['actions'][number] => {
      const report = reports.get(command.action);
      const state = states.get(command.action);
      const fallback = state === 'NOT_SENT' ? 'not_sent'
        : state === 'HANDED_OVER' && pending.get(command.action) === 'in_progress' ? 'awaiting_report' : 'unknown';
      if (command.kind === 'say') {
        return { kind: 'SAY', result: report?.entry !== 'said' ? fallback : report.report === null ? 'not_sent'
          : report.complete ? 'spoken_in_full' : report.played_units > 0 ? 'partly_spoken' : 'not_spoken' };
      }
      if (command.kind === 'write') {
        if (report?.entry !== 'wrote' && report?.entry !== 'delivery') return { kind: 'WRITE', result: fallback };
        return { kind: 'WRITE', result: report.state === 'handed_over' ? 'handed_to_chat_tool'
          : report.state === 'unsent' ? 'not_sent' : 'sent',
          ...(report.delivery === 'CLIENT_REPORTED_RECEIVED' ? { delivery: 'received' as const }
            : report.delivery === 'UNKNOWN' ? { delivery: 'not_confirmed_yet' as const } : {}) };
      }
      return { kind: 'READ', result: report?.entry !== 'read' || report.ref === null || report.interrupted_by === 'fault'
        ? fallback : report.complete ? 'read_to_end' : 'read_partly' };
    };
    const summaries = new Map<CycleRow, PriorProcessing>(), result = new Map<HistoryEntry, PriorProcessing>();
    for (const [entry, row] of covered) {
      let summary = summaries.get(row);
      if (summary === undefined) {
        summary = Object.freeze({ state: 'included_in_prior_choice', actions: Object.freeze(allCommands(row)
          .filter(command => command.kind === 'say' || command.kind === 'write' || command.kind === 'read')
          .map(command => Object.freeze(resultOf(command)))) });
        summaries.set(row, summary);
      }
      result.set(entry, summary);
    }
    return result;
  }

  /** Project the original event prefix, not a live queue or a second task ledger.
   * The latest explicit goal set also separates a cold/restarted goal from old
   * evidence with the same identity. A prior cut means included, never answered. */
  function taskResultsView(events: readonly EventEntry[], goal: ActionValueGoal | null,
    priorCut: number, asOfMs: number): NonNullable<PerceptualView['taskResults']> {
    const current: TaskFeedbackJournalEntry[] = [], earlier: TaskFeedbackJournalEntry[] = [];
    if (goal !== null) {
      const sameGoal = (value: ActionValueGoal) => value.id === goal.id && value.revision === goal.revision
        && value.values.every((value, index) => value === goal.values[index]);
      let start = -1;
      for (let i = events.length - 1; i >= 0; i--) {
        const entry = events[i]!;
        if (entry.event === 'task_feedback' && entry.record.feedback.kind === 'goal_set'
          && sameGoal(entry.record.feedback.goal)) { start = i; break; }
      }
      if (start >= 0) {
        const candidates: { index: number; entry: TaskFeedbackJournalEntry }[] = [];
        for (let i = start + 1; i < events.length; i++) {
          const entry = events[i]!;
          if (entry.event !== 'task_feedback' || entry.record.feedback.kind !== 'task_result'
            || !sameGoal(entry.record.feedback.goal)) continue;
          if (i < priorCut) candidates.push({ index: i, entry }); else current.push(entry);
        }
        // An event cut also covers filtered rows. Reconstruct the actual bounded
        // result presentation for each original committed choice before saying
        // an earlier result was included. No extra durable coverage is written.
        let previousCut = 0;
        const included = new Set<number>();
        for (const row of requests.values()) {
          if (row.taskGoal !== undefined && row.taskGoal !== null && sameGoal(row.taskGoal)) {
            for (const candidate of candidates.filter(value => value.index >= previousCut && value.index < row.eventCut)
              .slice(-PROMPT_CAPS.noticed)) included.add(candidate.index);
          }
          previousCut = row.eventCut;
        }
        for (const candidate of candidates) if (included.has(candidate.index)) earlier.push(candidate.entry);
      }
    }
    return Object.freeze({ asOfMs, current: Object.freeze(current), earlier: Object.freeze(earlier.slice(-EARLIER_LIMIT)) });
  }

  function taskValueMayEndAtCut(events: readonly EventEntry[], goal: ActionValueGoal | null): boolean {
    if (goal === null) return false;
    for (let i = events.length - 1; i >= 0; i--) {
      const e = events[i]!;
      if (e.event !== 'task_feedback') continue;
      const f = e.record.feedback;
      if (f.goal.id !== goal.id || f.goal.revision !== goal.revision
        || !f.goal.values.every((value, index) => value === goal.values[index])) continue;
      if (f.kind === 'goal_set') return false;
      if (f.status !== 'unknown') return true;
    }
    return false;
  }

  const port: PerceptualCyclePort = Object.freeze({
    capture: (): NativePerceptualSnapshot => {
      live(); sample();
      // Inspection checks ownership/file identity before a new model snapshot is built.
      try { journal.recover(); } catch (error) { fenced = true; notifyReads(); throw error; }
      const capturedTaskGoal = taskFeedbackEnabled ? currentTaskGoal : undefined;
      const taskAsOfMs = lastMono * 1000, priorEventCut = eventCut;
      const hearing = ingress.hearing(), partialUntil = hearing === null ? null : ingress.hearingDeadline();
      const entries = ingress.history.entries(), eventPrefix = ingress.history.events();
      const hidden = new Set(journal.intradayWithheld());
      const visibleHistory = (from: number, to: number) => entries.slice(from,to).filter((_,i) => !hidden.has(from+i));
      const since = visibleHistory(historyCut,entries.length);
      const events = taskFeedbackEnabled ? Object.freeze([...eventPrefix]) : eventPrefix;
      const capturedEventCut = events.length;
      const taskResults = taskFeedbackEnabled ? taskResultsView(events, capturedTaskGoal ?? null, priorEventCut, taskAsOfMs) : undefined;
      const earlierStart = Math.max(0, historyCut - EARLIER_LIMIT), outstanding = ledgers.outstanding(lastWall);
      const offered = new Map(visibleUnread(ingress.cues()).map(cue => [cue.handle, cue]));
      const writtenTexts = new Map<string, string>();
      const visibleEyes = eyeState === null ? null : projectedEyes(eyeState);
      const eyeCapture = visibleEyes === null ? undefined : captureEyeAttention(visibleEyes);
      for (const entry of visibleHistory(0,entries.length)) if (entry.entry === 'wrote') writtenTexts.set(entry.action, entry.text);
      const ambientRows = ambient?.mode !== 'perception' ? [] : events.filter((e): e is AmbientJournalEntry => e.event === 'ambient_observation');
      const latestAmbient = ambientRows.at(-1) ?? null;
      const ambientCurrent = latestAmbient !== null && latestAmbient.record.valid && latestAmbient.record.session === ingress.currentSession()
        && latestAmbient.ageMs !== null && lastMono * 1000 - latestAmbient.arrivalMs + latestAmbient.ageMs <= ambient!.maxAgeMs;
      const capturedSemantic = semanticConfig === null ? null : semanticView();
      const capturedVisual = visualSituation(events, capturedSemantic);
      let text = renderPerceptualText({
        nowT: lastWall, bodyLabel: body.label, heard: since.filter((entry): entry is HeardEntry => entry.entry === 'heard'),
        hearing, noticed: events.slice(eventCut), unread: ingress.cues(), since,
        ...(sceneConfig === null ? {} : { scene: sceneView() }),
        ...(capturedSemantic === null ? {} : { semantic: capturedSemantic }),
        ongoing: outstanding.filter(row => row.status === 'in_progress' || lastWall - row.since <= UNKNOWN_VISIBLE_SECONDS),
        earlier: visibleHistory(earlierStart, historyCut), writtenTexts,
        priorProcessing: priorProcessingView(entries, earlierStart, outstanding),
        ...(visualConfig === null ? {} : { visualOutputBasis: visualOutputBasis(entries.slice(earlierStart), events, lastMono * 1000) }),
        ...(visibleEyes === null ? {} : { eyes: { state: visibleEyes, attention: eyeCapture!, events } }),
        ...(taskResults === undefined ? {} : { taskResults }),
        ...(ambient?.mode !== 'perception' ? {} : { ambient: { asOfMs: lastMono * 1000,
          current: ambientCurrent ? latestAmbient : null,
          earlier: ambientCurrent ? ambientRows.at(-2) ?? null : latestAmbient } }),
      });
      if (capturedVisual !== null) text = JSON.stringify({ ...JSON.parse(text) as Record<string, unknown>,
        visual: JSON.parse(capturedVisual.text) as Record<string, unknown> });
      const frozenNetwork = continuousCapture();
      const committedActions = new Set([...requests.values()].flatMap(row => allCommands(row).map(command => command.action)));
      const nativeSelf = captureCognitiveSelfNative(lastWall, entries, outstanding, committedActions,
        new Set([...states].filter(([, state]) => state === 'NOT_SENT').map(([action]) => action)));
      const newest = since.at(-1);
      const cueWords = newest?.entry === 'heard' && !newest.late && newest.addressed.value === 'to_her'
        ? { text: newest.top, ref: newest.ref }
        : newest?.entry === 'read' && newest.complete && newest.text && newest.ref ? { text: newest.text, ref: newest.ref } : null;
      const captured: Captured = Object.freeze({ session: ingress.currentSession(), generation: ingress.generation(),
        ...(cueWords && cueWords.ref.session === ingress.currentSession() ? { cueWords } : {}),
        ...(hearingCut && {hearingSignal: hearingCut.signal}),
        self: nativeSelf,
        ...(capturedVisual === null ? {} : { visual: capturedVisual,
          ...(visualFrameCurrent(visualFrame) ? { visualFrame } : {}) }),
        ...(frozenNetwork === undefined ? {} : { continuous: frozenNetwork }),
        situation: Object.freeze({ bodyLabel: body.label, sessionAvailable: ingress.currentSession() !== null,
          eyes: eyeState === null ? null : Object.freeze({ state: eyeState.device.state, frameReady: eyeState.device.frame_ready }),
          ...(capturedSemantic === null ? {} : { semanticPresent: capturedSemantic.status === 'current' }) }),
        historyCut: entries.length, eventCut: capturedEventCut, offered, ...(eyeCapture === undefined ? {} : { eyes: eyeCapture }),
        ...(taskFeedbackEnabled ? { taskGoal: capturedTaskGoal ?? null,
          taskValueMayEnd: taskValueMayEndAtCut(events, capturedTaskGoal ?? null) } : {}),
        ...(affectEvents === null ? {} : { affect: Object.freeze({ asOfMs: lastMono * 1000, cut: affectIndex,
          overflow: affectOverflow, events: Object.freeze([...affectEvents]) }) }) });
      const readableItems = Object.freeze([...offered.keys()]), outputAvailable = captured.session !== null;
      const digest = hash(JSON.stringify({ text, readableItems, outputAvailable, historyCut: captured.historyCut,
        eventCut: captured.eventCut, session: captured.session, generation: captured.generation, partialUntil,
        capturedWall: lastWall, capturedMono: lastMono }));
      const snapshot: NativePerceptualSnapshot = Object.freeze({ text, digest, readableItems, outputAvailable,
        current: () => valid(captured, false), timeCurrent: () => valid(captured, true) });
      snapshots.set(snapshot, captured);
      notifyReads();
      return snapshot;
    },
    commit: (input: Parameters<PerceptualCyclePort['commit']>[0]): PerceptualDispatch => {
      live();
      const requestId = label(input.requestId, 128, 'REQUEST_ID'), existing = requests.get(requestId);
      if (existing !== undefined) return dispatch(existing);
      if (committing || preparationSending) fail('PERCEPTUAL_REENTRANT');
      committing = true;
      try {
        const snapshot = input.snapshot, validateBeforeSend = input.validateBeforeSend, action = input.action;
        const captured = snapshots.get(snapshot);
        if (captured === undefined || !valid(captured, false)) fail('PERCEPTUAL_SNAPSHOT_STALE');
        if (typeof validateBeforeSend !== 'function') fail('PERCEPTUAL_GUARD');
        if (input.firstClause !== undefined && (input.firstClause !== true || action?.kind !== 'output'
          || action.utterance.mode !== 'SAY')) fail('PERCEPTUAL_FIRST_CLAUSE');
        if (input.floorFunction !== undefined && (!hearingCut || input.firstClause !== true
          || (input.floorFunction !== 'answer' && input.floorFunction !== 'thinking'))) fail('PERCEPTUAL_FIRST_CLAUSE');
        const cycle = Math.max(lastCycle, ledgers.maxCycle()) + 1, batch = prepare(action, captured, cycle, input.floorFunction);
        const selectedOption = taskFeedbackEnabled ? input.selectedOption : undefined;
        if (selectedOption !== undefined && (!DECISION_OPTIONS.includes(selectedOption)
          || (action?.kind === 'output' && action.option !== selectedOption)
          || ((action?.kind === 'read' || action?.kind === 'visual') && selectedOption !== 'ACT'))) fail('TASK_DECISION_OPTION');
        const row: CycleRow = Object.freeze({ requestId, cycle, digest: snapshot.digest,
          historyCut: Math.max(historyCut, captured.historyCut), eventCut: Math.max(eventCut, captured.eventCut), commands: batch,
          ...(action?.kind === 'output' && captured.visualFrame !== undefined && consumedVisualSnapshots.has(snapshot)
            ? { visualMetadataSha256: hash(JSON.stringify(captured.visualFrame.record)) } : {}),
          ...(input.firstClause === true ? { firstClause: true as const } : {}),
          ...(selectedOption === undefined ? {} : { selectedOption }),
          ...(taskFeedbackEnabled ? { taskGoal: captured.taskGoal ?? null } : {}),
          ...(captured.eyes === undefined ? {} : { coveredEyeRefs: captured.eyes.coveredRefs }) });
        const at = Object.freeze({ t: lastWall, clock: 'core' });
        transact(() => {
          for (const command of batch) {
            if (command.kind === 'say') ledgers.commandSay(command, cycle, at);
            else if (command.kind === 'write') ledgers.commandWrite(command, cycle, at);
            else if (command.kind === 'read') ledgers.commandRead(command, cycle, at);
            else if (command.kind === 'close_eyes' || command.kind === 'open_eyes') recordEye(Object.freeze({
              ...command, clock: eyeConfig!.clock, origin: 'subject' as const }), 'subject',
              Object.freeze({ received: lastWall, observed: lastWall }), null);
          }
          cycleStore.append(row); // display cuts and the whole independent command batch commit together
          if (eyeState !== null && captured.eyes !== undefined) eyeState = commitEyeAttention(eyeState, captured.eyes, captured.eyes.coveredRefs);
        });
        requests.set(requestId, row); historyCut = row.historyCut; eventCut = row.eventCut; lastCycle = cycle;
        liveCommits?.set(row, { snapshot: new WeakRef(snapshot) });
        if (row.visualMetadataSha256 !== undefined && captured.visualFrame !== undefined)
          outputVisualFrames.set(row, captured.visualFrame);
        for (const command of batch) { commands.set(command.action, command); states.set(command.action, 'UNKNOWN'); }
        for (const command of batch) if (command.kind === 'look') {
          lastLookMs = lastMono * 1000; pendingVisual = Object.freeze({ action: command.action,
            session: command.session, generation: ingress.generation(), atMs: lastLookMs });
        }
        const first=batch[0];
        const handover=row.firstClause===true && first?.kind==='say' && action?.kind==='output'
          ? takeLatentFirstSayHandover(action.utterance,requestId) : null;
        let historyBeforeSend:number|null=null;
        if (handover) try { historyBeforeSend=historyStore.size(); } catch { /* The optional cursor is unavailable. */ }
        if (row.firstClause === true && batch[0]?.kind === 'say') {
          const continuation = Object.freeze({}) as SayContinuation;
          sayContinuations.set(requestId, continuation);
          continuationStates.set(continuation, { row, captured, head: batch[0] });
          if (batch[0].floor_function === 'thinking' && captured.hearingSignal) thinkingHearing.set(continuation, captured.hearingSignal);
          // A binding only labels prepared audio. sendBatch independently checks the live guard
          // after this optional callback and sends the original command with its journaled nonce.
          try { bindFirstReply?.(requestId, batch[0]); } catch { /* Fall back to ordinary synthesis. */ }
        }
        else if (finishListeningScope) { try { finishListeningScope(requestId); } catch { /* Optional hint cleanup. */ } }
        if (pendingPreparation !== null && batch.some(command => command.kind === 'say')) discardPreparation(pendingPreparation);
        sendBatch(row, captured, validateBeforeSend, at);
        if (handover && first?.kind==='say' && states.get(first.action)==='HANDED_OVER') {
          try { handover(first,()=>playbackDuringDispatch(first,historyBeforeSend)); } catch { /* Original dispatch is durable. */ }
        }
        return dispatch(row);
      } finally { committing = false; }
    },
    ...(preparationEnabled ? {
      prepareSay: (input: Parameters<NonNullable<PerceptualCyclePort['prepareSay']>>[0]): void => {
        live();
        if (committing || preparationSending) fail('PERCEPTUAL_REENTRANT');
        const state = continuationStates.get(input.continuation);
        if (state === undefined) fail('PERCEPTUAL_CONTINUATION');
        if (state.preparation !== undefined) {
          if (state.preparation.command.text !== input.text || (state.head.floor_function === 'thinking'
            && state.preparation.command.floor_function !== input.floorFunction)) fail('PERCEPTUAL_CONTINUATION_CONFLICT');
          return; // One identity and one prepare attempt, including not_sent, expiry and ambiguity.
        }
        const { row, captured, head } = state;
        if (sayAppends.has(row.requestId)) return;
        if (typeof input.validateBeforeSend !== 'function') fail('PERCEPTUAL_GUARD');
        if (!Number.isSafeInteger(input.ttlMs) || input.ttlMs < 1 || input.ttlMs > 300_000) fail('SPEECH_PREPARATION_TTL');
        if (!valid(captured, false)) fail('PERCEPTUAL_SNAPSHOT_STALE');
        if (sayOutcome(head.action) !== null) return; // Never start new speculation after parent playback ended.
        if (thinkingHearing.get(input.continuation)?.aborted) return;
        const checked = tailCommand(head, row.cycle, input.text, input.floorFunction);
        if (checked.kind !== 'say' || !sameVoice(head, checked)) fail('PERCEPTUAL_CONTINUATION');
        if (pendingPreparation !== null) discardPreparation(pendingPreparation);
        const scope: SpeechPreparationScope = Object.freeze({ iface: SPEECH_PREPARATION_IFACE,
          body_id: head.body_id, session: head.session, parent_action: head.action, parent_nonce: head.nonce,
          next_action: checked.action, next_nonce: checked.nonce });
        const preparation: Preparation = { command: checked, scope, expiresAtMs: lastMono * 1000 + input.ttlMs,
          status: 'prepared', dropAttempted: false };
        state.preparation = preparation; pendingPreparation = state;
        let allowed = false;
        try { allowed = input.validateBeforeSend() === true; } catch { /* Original guard failure. */ }
        if (!allowed || !valid(captured, true) || preparation.status !== 'prepared'
          || thinkingHearing.get(input.continuation)?.aborted || sayOutcome(head.action) !== null || lastMono * 1000 >= preparation.expiresAtMs) {
          discardPreparation(state); return;
        }
        const ttlMs = Math.floor(preparation.expiresAtMs - lastMono * 1000);
        if (ttlMs <= 0) { discardPreparation(state); return; }
        preparationSending = true;
        try {
          sendPreparation!(checkSpeechPreparationMessage({ ...scope, kind: 'prepare_say', text: checked.text, lang: checked.lang,
            ...(checked.prosody === undefined ? {} : { prosody: checked.prosody }),
            ...(checked.priority === undefined ? {} : { priority: checked.priority }), ttl_ms: ttlMs }));
        } catch { /* A miss or ambiguous transport still retains the exact reserved command for ordinary append. */ }
        finally {
          preparationSending = false;
          expirePreparation();
          // A synchronous callback may have closed/rebound the owner. Drop must follow, never precede, its prepare.
          sendPreparationDrop(preparation);
        }
      },
      dropPreparedSay: (continuation: SayContinuation): void => {
        const state = continuationStates.get(continuation);
        if (state === undefined) fail('PERCEPTUAL_CONTINUATION');
        discardPreparation(state);
      },
    } : {}),
    appendSay: (input: Parameters<NonNullable<PerceptualCyclePort['appendSay']>>[0]): PerceptualDispatch => {
      live();
      const state = continuationStates.get(input.continuation);
      if (state === undefined) fail('PERCEPTUAL_CONTINUATION');
      const { row, captured, head } = state, existing = sayAppends.get(row.requestId);
      if (existing !== undefined) {
        if (existing.commands[0]!.text !== input.text || (head.floor_function === 'thinking'
          && existing.commands[0]!.floor_function !== input.floorFunction)) fail('PERCEPTUAL_CONTINUATION_CONFLICT');
        return dispatch(row); // Already attempted, even if its physical outcome is UNKNOWN.
      }
      if (thinkingHearing.get(input.continuation)?.aborted) return dispatch(row);
      if (committing || preparationSending) fail('PERCEPTUAL_REENTRANT');
      if (!valid(captured, false)) fail('PERCEPTUAL_SNAPSHOT_STALE');
      if (typeof input.validateBeforeSend !== 'function') fail('PERCEPTUAL_GUARD');
      if (sayOutcome(head.action) !== 'COMPLETED') fail('PERCEPTUAL_SAY_NOT_COMPLETED');
      if (state.preparation !== undefined && (state.preparation.command.text !== input.text || (head.floor_function === 'thinking'
        && state.preparation.command.floor_function !== input.floorFunction))) fail('PERCEPTUAL_CONTINUATION_CONFLICT');
      const checked = state.preparation?.command
        ?? tailCommand(head, row.cycle, input.text, input.floorFunction);
      if (checked.kind !== 'say' || !sameVoice(head, checked)) fail('PERCEPTUAL_CONTINUATION');
      const append: CycleAppendRow = Object.freeze({ appendTo: row.requestId, cycle: row.cycle, segment: 1,
        commands: Object.freeze([checked]) });
      const at = Object.freeze({ t: lastWall, clock: 'core' });
      committing = true;
      try {
        transact(() => { ledgers.commandSay(checked, row.cycle, at); cycleStore.append(append); });
        sayAppends.set(row.requestId, append); commands.set(checked.action, checked); states.set(checked.action, 'UNKNOWN');
        if (state.preparation !== undefined) state.preparation.status = 'committed';
        if (pendingPreparation === state) pendingPreparation = null;
        sendBatch({ requestId: row.requestId, commands: append.commands }, captured, input.validateBeforeSend, at);
        return dispatch(row);
      } finally { committing = false; }
    },
    waitSay: (actionId: string, signal: AbortSignal): Promise<ReadOutcome> => {
      if (signal.aborted) return Promise.resolve<ReadOutcome>('UNKNOWN');
      const initial = sayOutcome(actionId);
      if (initial !== null) return Promise.resolve<ReadOutcome>(initial);
      return new Promise<ReadOutcome>(resolve => {
        let done = false;
        const finish = (result: ReadOutcome) => {
          if (done) return;
          done = true; signal.removeEventListener('abort', abort);
          const listeners = sayWaiters.get(actionId);
          listeners?.delete(finish); if (listeners?.size === 0) sayWaiters.delete(actionId);
          resolve(result);
        };
        const abort = () => finish('UNKNOWN');
        let listeners = sayWaiters.get(actionId);
        if (listeners === undefined) { listeners = new Set(); sayWaiters.set(actionId, listeners); }
        listeners.add(finish); signal.addEventListener('abort', abort, { once: true });
        if (signal.aborted) finish('UNKNOWN');
        else { const ready = sayOutcome(actionId); if (ready !== null) finish(ready); }
      });
    },
    waitRead: (actionId: string, signal: AbortSignal): Promise<ReadOutcome> => {
      // Cancellation stops waiting only; it does not claim that the edge stopped or resend its command.
      if (signal.aborted) return Promise.resolve<ReadOutcome>('UNKNOWN');
      const initial = readOutcome(actionId);
      if (initial !== null) return Promise.resolve<ReadOutcome>(initial);
      return new Promise<ReadOutcome>(resolve => {
        let done = false;
        const finish = (result: ReadOutcome) => {
          if (done) return;
          done = true; signal.removeEventListener('abort', abort);
          const listeners = waiters.get(actionId);
          listeners?.delete(finish); if (listeners?.size === 0) waiters.delete(actionId);
          resolve(result);
        };
        const abort = () => finish('UNKNOWN');
        let listeners = waiters.get(actionId);
        if (listeners === undefined) { listeners = new Set(); waiters.set(actionId, listeners); }
        listeners.add(finish);
        signal.addEventListener('abort', abort, { once: true });
        if (signal.aborted) finish('UNKNOWN');
        else { const ready = readOutcome(actionId); if (ready !== null) finish(ready); }
      });
    },
  });
  nativePorts.set(port.capture, Object.freeze({
    bodySleep(asleep: boolean) {
      if (closed || bodyVisuallyAsleep === asleep) return;
      if (eyeState === null && observeAcoustic === undefined && !continuousOwner?.wakingForecast) return;
      bodyVisuallyAsleep = asleep;
      bodyWakeEpoch++;
      choiceInput?.clear();
      orient?.reset(ingress.generation());
      if (!passiveCurrent()) {
        if (!asleep && (observeAcoustic !== undefined || continuousOwner?.wakingForecast)) lastBodyWakeMs = Infinity;
        return;
      }
      if (!asleep) lastBodyWakeMs = lastMono * 1000;
      if (eyeState === null) return;
      sceneLiveSinceMs = Math.max(sceneLiveSinceMs, lastMono * 1000);
      for (const fact of sceneCaptures.values()) fact.time = null;
      liveSceneObservation = null; liveSemantic = null; recentVisualCategories.clear(); motionCues.clear();
      if (!asleep) motionWakeSinceMs = lastMono * 1000;
      if (visualFrame !== null) visualFrame.content = null;
      visualFrame = null;
      if (asleep || (eyeState.sleep.bound && eyeState.sleep.asleep)) return;
      const counts = eyeState.sleepSummary;
      if (counts.brighter + counts.darker + counts.motion === 0) return;
      // This local journal fact precedes callbacks on the new awake Body. It cannot run a neural observer.
      try {
        journal.transaction(() => recordEye({ kind: 'body_wake' }, 'native-body-mode',
          { received: lastWall, observed: lastWall }, null));
      } catch {
        // Body already woke. Preserve any uncertain commit for recovery and fence only this journal.
        fenced = true;
        queueMicrotask(notifyReads);
      }
    },
    clockBounds(session: string, clock: string, t: number) {
      if (monoScale !== 0.001 || !passiveCurrent()) return null;
      const bounds = ingress.clockBounds(session, clock, t);
      return bounds === null ? null : Object.freeze({ lo: bounds.lo, hi: bounds.hi });
    },
    affectSession: () => affectSession,
    bindContinuous(owner: NativeAffectContinuousOwner): NativeAffectContinuousBinding | null {
      if (!denseNetwork || affectSession === null || closed || fenced || clockFailed) return null;
      if (continuousOwner !== null || typeof owner.consume !== 'function' || typeof owner.capture !== 'function') fail('AFFECT_OWNER');
      if (owner.measurementProfile !== undefined && owner.measurementProfile !== 'source-sample-v1') fail('AFFECT_MEASUREMENT_PROFILE');
      if (owner.taskFeedbackProfile !== undefined && (owner.taskFeedbackProfile !== TASK_FEEDBACK_PROFILE || !taskFeedbackEnabled)) fail('TASK_FEEDBACK_CONFIG');
      if (owner.visualProfile !== undefined && (owner.visualProfile !== 'V12-frame-v1' || (visualConfig === null && sceneConfig === null))) fail('VISUAL_CONFIG');
      continuousOwner = owner; continuousGeneration = null; continuousEventCount = 0;
      voiceOwnerGeneration = null; voiceOwnerSerial++; neutralVoice = null; flushContinuous();
      let active = true;
      return Object.freeze({
        read(snapshot: NativePerceptualSnapshot): NativeAffectContinuousRead | null {
          const captured = snapshots.get(snapshot)?.continuous;
          if (!active || continuousOwner !== owner || captured?.owner !== owner) return null;
          return Object.freeze({ session: captured.session, asOfMs: captured.asOfMs, eventCount: captured.eventCount,
            ...(captured.forecastCut === undefined ? {} : { forecastCut: captured.forecastCut }) });
        },
        close() { if (!active) return; active = false; if (continuousOwner === owner) continuousOwner = null; },
      });
    },
    visual: (snapshot: NativePerceptualSnapshot) => snapshots.get(snapshot)?.visual ?? null,
    takeVisual(snapshot: NativePerceptualSnapshot): readonly RawTextContentPart[] | null {
      const captured = snapshots.get(snapshot), frame = captured?.visualFrame;
      if (captured === undefined || frame === undefined || !valid(captured, true) || !visualFrameCurrent(frame)) return null;
      const content = frame.content;
      if (content === null) return null;
      frame.content = null; consumedVisualFrames.add(frame); consumedVisualSnapshots.add(snapshot);
      if (visualFrame === frame) visualFrame = null;
      return Object.freeze([{ type: 'text' as const, text: visualObservationText(frame.record,
        lastMono * 1000 - frame.arrivalMs + frame.ageMs) }, ...content.slice(1)]);
    },
    situation: (snapshot: NativePerceptualSnapshot) => snapshots.get(snapshot)?.situation ?? null,
    self: (snapshot: NativePerceptualSnapshot) => snapshots.get(snapshot)?.self ?? null,
    taskGoal: (snapshot: NativePerceptualSnapshot) => snapshots.get(snapshot)?.taskGoal,
    taskValueMayEnd: (snapshot: NativePerceptualSnapshot) => snapshots.get(snapshot)?.taskValueMayEnd ?? false,
    consumeAffect(snapshot: NativePerceptualSnapshot, measurementProfile?: 'source-sample-v1',
      taskFeedbackProfile?: typeof TASK_FEEDBACK_PROFILE): NativePerceptualAffect | null {
      if (continuousOwner !== null) return null; // Never a second consumer beside the live owner.
      const original = snapshots.get(snapshot), captured = original?.affect;
      if (original === undefined || captured === undefined || affectEvents === null || affectSession === null) return null;
      if (measurementProfile !== undefined && measurementProfile !== 'source-sample-v1') fail('AFFECT_MEASUREMENT_PROFILE');
      if (taskFeedbackProfile !== undefined && (taskFeedbackProfile !== TASK_FEEDBACK_PROFILE || !taskFeedbackEnabled)) return null;
      const rows = captured.events.filter(row => row.index > affectConsumed);
      if (measurementProfile !== undefined) {
        // Neither a new echo after a clock step nor another wire session proves that
        // this n2 hidden state may continue. A new owner/session must start explicitly.
        if (!denseNetwork || original.session === null || !valid(original, true)
          || (measurementGeneration !== null && measurementGeneration !== original.generation)
          || rows.some(row => row.task === undefined && row.generation !== original.generation)) return null;
        measurementGeneration = original.generation;
      }
      const events = Object.freeze(rows.flatMap(row => row.event === null ? [] : [row.event]));
      const n2Events = denseNetwork ? Object.freeze(rows.flatMap<NativeAffectEvent | LiveNetworkN2Event>(row => {
        if (row.direct !== undefined || (row.dense !== undefined && (Object.hasOwn(row.dense.groups, 'A12')
          || Object.hasOwn(row.dense.groups, 'V12')))) return [];
        if (row.task !== undefined) return taskFeedbackProfile === TASK_FEEDBACK_PROFILE ? [row.task] : [];
        const value = (measurementProfile === undefined ? row.dense : row.measuredDense) ?? row.event;
        return value === null ? [] : [value];
      })) : undefined;
      affectConsumed = Math.max(affectConsumed, captured.cut);
      affectEvents = affectEvents.filter(row => row.index > affectConsumed);
      return Object.freeze({ startMs: affectSession.startMs, asOfMs: captured.asOfMs, events, ...(n2Events === undefined ? {} : { n2Events }), overflow: captured.overflow });
    },
    commit(requestId: string, snapshot?: NativePerceptualSnapshot): PerceptualCommitObservation | null {
      if (!observeCommits) return null;
      let fromHistory = 0, fromEvents = 0;
      for (const row of requests.values()) {
        if (row.requestId === requestId) {
          const observed = liveCommits?.get(row);
          if (snapshot !== undefined && observed?.snapshot.deref() !== snapshot) return null;
          const firstSayHandover = observed?.firstSayHandover;
          return Object.freeze({ cycle: row.cycle,
            covers: Object.freeze({ history: Object.freeze([fromHistory, row.historyCut] as const),
              events: Object.freeze([fromEvents, row.eventCut] as const) }),
            ...(firstSayHandover === undefined ? {} : { firstSayHandover }) });
        }
        fromHistory = row.historyCut; fromEvents = row.eventCut;
      }
      return null;
    },
    wakingLink(): WakingLink | null {
      if (bodyVisuallyAsleep || !passiveCurrent()) return null;
      const session = ingress.currentSession(), generation = ingress.generation(), epoch = bodyWakeEpoch;
      if (session === null || lastBodyWakeMs === Infinity) return null;
      return Object.freeze({ sinceMs: Math.max(linkSinceMs, lastBodyWakeMs), generation, current: () => !bodyVisuallyAsleep
        && epoch === bodyWakeEpoch && passiveCurrent() && ingress.currentSession() === session && ingress.generation() === generation });
    },
    link(): NativePerceptualLink | null {
      if (!passiveCurrent()) return null;
      const session = ingress.currentSession(), generation = ingress.generation();
      if (session === null) return null;
      return Object.freeze({ bodyId: body.body_id, session, generation,
        current: () => passiveCurrent() && ingress.currentSession() === session && ingress.generation() === generation });
    },
    speech(): NativePerceptualSpeech | null {
      if (!passiveCurrent()) return null;
      try {
        const pending = ledgers.outstanding(lastWall).filter(row => row.kind === 'say');
        return pending.some(row => row.status === 'in_progress') ? 'in_progress' : pending.length ? 'unknown' : 'idle';
      } catch { clockFailed = true; return null; }
    },
  }));
  function readEyes(): NativeEyeRead {
    live();
    if (eyeState === null || !passiveCurrent()) fail('EYES_UNAVAILABLE');
    const state = projectedEyes(eyeState);
    return Object.freeze({ ...readEyeState(state), binding: eyeState.binding,
      attention: captureEyeAttention(state), ingressMaxSeq: ingress.ingressMaxSeq(),
      command: eyeState.command === null ? null : Object.freeze({ ...eyeState.command,
        state: states.get(eyeState.command.action) ?? 'UNKNOWN' }),
      expectations: eyeState.expectations,
      diagnostics: Object.freeze({ selfCausedCount: eyeState.selfCausedCount, repeatsMismatchCount: eyeState.repeatsMismatchCount }) });
  }
  function engineeringEvent(input: EyeEngineeringInput): EyeEngineeringInput {
    const r = closedRecord(input, ['kind', 'value'], ['habit']);
    if (r.kind === 'expectation') {
      if (r.habit !== 'light' && r.habit !== 'motion') fail('EYE_HABIT');
      let value: EyeExpectation | null = null;
      if (r.value !== null) {
        const v = closedRecord(r.value, ['start', 'end', 'q', 'clock', 'source']);
        if (v.clock !== 'core-monotonic') fail('EYE_EXPECTATION_CLOCK');
        const start = finite(v.start, 0, Number.MAX_SAFE_INTEGER), end = finite(v.end, start, Number.MAX_SAFE_INTEGER);
        value = Object.freeze({ start, end, q: probability(v.q), clock: 'core-monotonic', source: 'engineering' });
        if (eyeState?.binding === null || ingress.currentSession() !== eyeState?.binding.session) fail('NO_BODY_SESSION');
      }
      return Object.freeze({ kind: 'expectation', habit: r.habit, value });
    }
    if (Object.hasOwn(r, 'habit')) fail('SHAPE');
    if (r.kind === 'arousal') {
      const v = closedRecord(r.value, ['value', 'source']);
      return Object.freeze({ kind: 'arousal', value: Object.freeze({ value: probability(v.value), source: 'engineering' }) });
    }
    if (r.kind === 'sleep') {
      const v = closedRecord(r.value, ['bound', 'source'], ['asleep']), bound = bool(v.bound);
      if (!bound && Object.hasOwn(v, 'asleep')) fail('SHAPE');
      return Object.freeze({ kind: 'sleep', value: bound ? Object.freeze({ bound: true, asleep: bool(v.asleep), source: 'engineering' })
        : Object.freeze({ bound: false, source: 'UNBOUND' }) });
    }
    return fail('EYE_ENGINEERING_EVENT');
  }
  const eyes: NativeEyes | undefined = eyeConfig === null ? undefined : Object.freeze({
    read: readEyes,
    inject(input: EyeEngineeringInput): NativeEyeRead {
      live(); if (committing) fail('PERCEPTUAL_REENTRANT');
      const event = engineeringEvent(input);
      sample();
      transact(() => recordEye(event, 'engineering', Object.freeze({ received: lastWall, observed: lastWall }), null));
      if (event.kind === 'sleep' && event.value.bound && event.value.asleep) orient?.reset(ingress.generation());
      return readEyes();
    },
    command(input: Parameters<NativeEyes['command']>[0]): PerceptualDispatch {
      live();
      const r = closedRecord(input, ['requestId', 'kind'], ['reason', 'determined', 'reflex']);
      const requestId = label(r.requestId, 128, 'REQUEST_ID'), existing = requests.get(requestId);
      if (existing !== undefined) return dispatch(existing);
      if (committing) fail('PERCEPTUAL_REENTRANT');
      if (r.kind !== 'close_eyes' && r.kind !== 'open_eyes') fail('EYE_COMMAND');
      if (r.kind === 'open_eyes' && (Object.hasOwn(r, 'determined') || Object.hasOwn(r, 'reflex'))) fail('EYE_COMMAND');
      const determined = r.determined === undefined ? undefined : bool(r.determined);
      committing = true;
      try {
        sample();
        const session = ingress.currentSession();
        if (session === null || eyeState!.binding?.session !== session || !ingress.clockBound(session, eyeConfig.clock)) fail('NO_BODY_SESSION');
        let reflex: EyeReflexSettings | undefined;
        if (r.reflex !== undefined) {
          const supplied = checkEyeReflexSettings(r.reflex);
          if (supplied.mode.light === 'enabled') fail('EYE_SHADOW_ONLY');
          // An interval bound is insufficient once the remote named clock steps:
          // v0.4 has no generation/revocation field. Inbound Core q still uses its
          // live complete interval proof; no non-null q leaves this Core slice.
          if (supplied.q.light !== null || supplied.q.motion !== null) fail('EYE_Q_DOWNLINK_DISABLED');
          reflex = supplied;
        }
        const cycle = Math.max(lastCycle, ledgers.maxCycle()) + 1;
        const command = checkEffectorCommand({ iface: EYE_IFACE, kind: r.kind, body_id: body.body_id, session,
          action: r.kind + '-' + cycle + '-' + fresh(), nonce: fresh(),
          ...(r.reason === undefined ? {} : { reason: r.reason as string }), ...(reflex === undefined ? {} : { reflex }) }) as EyeCommand;
        const event: EyeEvent = Object.freeze({ ...command, clock: eyeConfig.clock, origin: 'engineering' as const,
          ...(determined === undefined ? {} : { determined }) });
        const captured = Object.freeze({ session, generation: ingress.generation(), historyCut, eventCut, offered: new Map() });
        const row: CycleRow = Object.freeze({ requestId, cycle, digest: hash(JSON.stringify(event)), historyCut, eventCut,
          commands: Object.freeze([command]) });
        const at = Object.freeze({ t: lastWall, clock: 'core' });
        transact(() => {
          recordEye(event, 'engineering', Object.freeze({ received: lastWall, observed: lastWall }), null);
          cycleStore.append(row); // no capture and no claims on unpresented history/events/attention
        });
        requests.set(requestId, row); lastCycle = cycle;
        commands.set(command.action, command); states.set(command.action, 'UNKNOWN');
        sendBatch(row, captured, () => true, at);
        return dispatch(row);
      } finally { committing = false; }
    },
  });
  const nativeBody: NativeEdgeBodyState | null = bodyBridge === null ? null : Object.freeze({
    owner:bodyBridge.owner,expected:bodyBridge.expected,channels:bodyBridge.channels,clock:bodyBridge.clock,
    read:() => Object.freeze({...bodyBridge.read(),lastControl:lastBodyControl}),
    send(input:BodyControl,validateBeforeSend:()=>boolean):'handed_over'|'not_sent'|'unknown' {
      live();
      const packet = captureBodyControl(input), existing = requests.get(packet.requestId);
      if (existing !== undefined) return 'unknown'; // Original once row is never re-sent, including after reopen.
      if (committing) fail('PERCEPTUAL_REENTRANT');
      if (JSON.stringify(packet.binding) !== JSON.stringify(bodyBridge.expected)) {
        // Binding equality is structural, independent of caller field order.
        if (Object.entries(bodyBridge.expected).some(([k,v]) => packet.binding[k as keyof typeof packet.binding] !== v)) return 'not_sent';
      }
      committing = true;
      try {
        sample();
        const session = ingress.currentSession(), generation = ingress.generation();
        if (session === null || packet.linkSession !== session || packet.generation !== generation
          || bodyBridge.read().sourceStatus !== 'observed' || lastMono*1000 >= packet.expiresAtMs) return 'not_sent';
        const until = ingress.edgeDeadline(session,interoConfig!.clock,packet.expiresAtMs/1000);
        const issued = ingress.edgeDeadline(session,interoConfig!.clock,packet.issuedAtMs/1000);
        if (until === null || issued === null || issued >= until) return 'not_sent';
        const number = Math.max(lastCycle,ledgers.maxCycle())+1;
        const command = checkEffectorCommand({iface:BODY_SUMMARY_IFACE,kind:'body_control',body_id:body.body_id,session,
          action:'body-control-'+number+'-'+fresh(),nonce:fresh(),clock:interoConfig!.clock,
          t_issued:issued,t_until:until,source:interoConfig!.source,control:packet});
        const captured = Object.freeze({session,generation});
        const row:CycleRow = Object.freeze({requestId:packet.requestId,cycle:number,digest:hash(JSON.stringify(command)),
          historyCut,eventCut,commands:Object.freeze([command])});
        transact(()=>cycleStore.append(row)); // No capture and no new history/event coverage.
        requests.set(row.requestId,row);lastCycle=number;commands.set(command.action,command);states.set(command.action,'UNKNOWN');
        sendBatch(row,captured,validateBeforeSend,Object.freeze({t:lastWall,clock:'core'}));
        const state=states.get(command.action);
        return state==='HANDED_OVER'?'handed_over':state==='NOT_SENT'?'not_sent':'unknown';
      } finally { committing=false; }
    },
  });
  const observeTaskFeedback = (input: unknown): PerceptualTaskFeedbackResult => {
    live(); if (committing) fail('PERCEPTUAL_REENTRANT');
    committing = true;
    try {
      const feedback = captureTaskFeedback(input);
      const sourceKey = (record: TaskFeedbackRecord) => record.feedback.sourceRef.sourceId === feedback.sourceRef.sourceId
        && record.feedback.sourceRef.observationId === feedback.sourceRef.observationId;
      const previous = eventsStore.all().find(e => e.event === 'task_feedback' && sourceKey(e.record));
      if (previous?.event === 'task_feedback') {
        if (JSON.stringify(previous.record.feedback) !== JSON.stringify(feedback)) fail('TASK_FEEDBACK_CONFLICT');
        return Object.freeze({ outcome: 'DUPLICATE', networkInput: projectTaskFeedback(previous.record) === null ? 'NOT_CURRENT' : 'ELIGIBLE', record: previous.record });
      }
      const sameGoal = (a: ActionValueGoal, b: ActionValueGoal) => a.id === b.id && a.revision === b.revision
        && a.values.every((value, index) => value === b.values[index]);
      let nextGoal = currentTaskGoal;
      if (feedback.kind === 'goal_set') {
        const prior = feedback.previousGoal;
        if (currentTaskGoal === null ? prior !== null : prior === null || prior.id !== currentTaskGoal.id || prior.revision !== currentTaskGoal.revision)
          fail('TASK_PREVIOUS_GOAL');
        // Reusing a task identity after a switch/cold open cannot redefine its old meaning.
        if (eventsStore.all().some(e => e.event === 'task_feedback' && e.record.feedback.kind === 'goal_set'
          && e.record.feedback.goal.id === feedback.goal.id && e.record.feedback.goal.revision === feedback.goal.revision
          && !sameGoal(e.record.feedback.goal, feedback.goal))) fail('TASK_GOAL_CONFLICT');
        nextGoal = feedback.goal;
      } else {
        if (nextGoal === null) fail('TASK_GOAL_REQUIRED');
        if (!eventsStore.all().some(e => e.event === 'task_feedback' && e.record.feedback.kind === 'goal_set'
          && sameGoal(e.record.feedback.goal, feedback.goal))) fail('TASK_GOAL_UNSEEN');
        if (feedback.cause !== null) {
          const cause = feedback.cause, row = requests.get(cause.requestId);
          if (row === undefined || row.taskGoal === undefined || row.taskGoal === null || !sameGoal(row.taskGoal, feedback.goal)
            || (cause.option !== null && row.selectedOption !== cause.option)
            || (cause.actionId !== null && !allCommands(row).some(command => command.action === cause.actionId))) fail('TASK_CAUSE');
        }
      }
      sample();
      const record = captureTaskFeedbackRecord(feedback, { arrivalMs: lastMono * 1000,
        ageMs: feedback.kind === 'goal_set' ? 0 : null, currentGoal: nextGoal! });
      transact(() => eventsStore.append(Object.freeze({ event: 'task_feedback', ref: null, record, received: lastWall, observed: null })),
        { receivedAtMs: record.arrivalMs });
      currentTaskGoal = nextGoal;
      if (orient) {
        if (feedback.kind === 'goal_set') visualTask = feedback.goal;
        orient.synchronize(ingress.generation(), visualTask);
        if (feedback.kind === 'task_result' && feedback.status === 'achieved') {
          const cause = feedback.cause;
          const attributable = cause && (cause.actionId === null ? cause.option !== null : states.get(cause.actionId) !== 'NOT_SENT');
          orient.completed(feedback.goal, attributable ? requests.get(cause.requestId)!.cycle : null);
          if (visualTask?.id === feedback.goal.id && visualTask.revision === feedback.goal.revision) visualTask = null;
        }
      }
      return Object.freeze({ outcome: 'ADMITTED', networkInput: projectTaskFeedback(record) === null ? 'NOT_CURRENT' : 'ELIGIBLE', record });
    } finally { committing = false; }
  };
  function publishVoiceModulation(): VoiceModulationDelivery {
    const result = (status: VoiceModulationDelivery['status'], code: VoiceModulationDelivery['code'],
      generation: number | null = null, sourceAsOfMs: number | null = null): VoiceModulationDelivery =>
      Object.freeze({ status, code, generation, sourceAsOfMs });
    if (sendVoice === undefined) return result('not_sent', 'PORT_UNAVAILABLE');
    if (voiceConfig === undefined || voiceSending || committing || !passiveCurrent()) return result('not_sent', 'NOT_CURRENT');
    voiceSending = true;
    try {
      const session = ingress.currentSession(), linkGeneration = ingress.generation(), owner = continuousOwner, ownerSerial = voiceOwnerSerial;
      if (session === null) return result('not_sent', 'NOT_CURRENT');
      let readout: AffectVoiceReadout | null = null;
      if (owner !== null && voiceOwnerGeneration === linkGeneration && !affectOverflow) {
        try { readout = projectAffectVoice(owner.peekVoice?.() ?? null); } catch { /* unavailable stays neutral */ }
      }
      // Neutral has one fixed origin per link/owner, not a new lifetime on every poll.
      if (neutralVoice === null || neutralVoice.session !== session || neutralVoice.generation !== linkGeneration) {
        neutralVoice = Object.freeze({ session, generation: linkGeneration,
          readout: Object.freeze({ asOfMs: lastMono * 1000, source: 'neutral', values: NEUTRAL_AFFECT_VOICE }) });
      }
      readout ??= neutralVoice.readout;
      const key = JSON.stringify([linkGeneration, voiceOwnerSerial, session, readout]);
      if (key === lastVoiceKey) return result('not_sent', 'DUPLICATE', null, readout.asOfMs);
      // Revalidate after the trusted read callback; a close/rebind/reentrant receive can
      // revoke this snapshot. The original passive clock supplies age, without ticking n2.
      if (!passiveCurrent() || ingress.currentSession() !== session || ingress.generation() !== linkGeneration
        || continuousOwner !== owner || voiceOwnerSerial !== ownerSerial || voiceGeneration >= Number.MAX_SAFE_INTEGER) return result('not_sent', 'NOT_CURRENT');
      const ageMs = lastMono * 1000 - readout.asOfMs, remainingMs = voiceConfig.ttlMs - ageMs;
      if (ageMs < 0 || remainingMs <= 0) return result('not_sent', 'EXPIRED', null, readout.asOfMs);
      // Consume before entering transport, including NOT_SENT and ambiguous throw.
      lastVoiceKey = key; const generation = ++voiceGeneration;
      try {
        const delivered = sendVoice(Object.freeze({ kind: 'voice_modulation', body_id: body.body_id, session,
          generation, ttl_s: remainingMs / 1000, values: readout.values, source: voiceConfig.version + ':' + readout.source }));
        return result(delivered, delivered === 'handed_over' ? 'SENT' : 'NOT_SENT', generation, readout.asOfMs);
      } catch { return result('unknown', 'SEND_UNKNOWN', generation, readout.asOfMs); }
    } finally { voiceSending = false; }
  }
  const cycle: PerceptualCycle = Object.freeze({
    port, ...(voiceConfig === undefined ? {} : { publishVoiceModulation }),
    physicalPending(): boolean {
      if (!passiveCurrent()) return true;
      return ledgers.outstanding(lastWall).length !== 0;
    },
    ...(physiologyEnabled ? { observePhysiology(input: PhysiologyNeuralSample): 'APPLIED' | 'DUPLICATE' {
      live(); if (committing) fail('PERCEPTUAL_REENTRANT');
      const value = capturePhysiologyNeuralSample(input);
      if (lastPhysiology !== null) {
        if (value.ownerEpoch !== lastPhysiology.ownerEpoch || value.clockDomain !== lastPhysiology.clockDomain
          || value.configDigest !== lastPhysiology.configDigest || value.sampleSeq < lastPhysiology.sampleSeq
          || value.atMs < lastPhysiology.atMs) fail('PHYSIOLOGY_OWNER');
        if (value.sampleSeq === lastPhysiology.sampleSeq) {
          if (JSON.stringify(value) !== JSON.stringify(lastPhysiology)) fail('PHYSIOLOGY_SAMPLE_CONFLICT');
          return 'DUPLICATE';
        }
      }
      sample();
      const event = physiologyNeuralEvent(value, lastMono * 1000);
      if (affectEvents === null || affectOverflow || affectEvents.length >= 256) fail('AFFECT_OVERFLOW');
      affectEvents.push(Object.freeze({ index: ++affectIndex, event: null, direct: event }));
      lastPhysiology = value; flushContinuous(); return 'APPLIED';
    } } : {}),
    ...(taskFeedbackEnabled ? { observeTaskFeedback, currentTaskGoal: () => { live(); return currentTaskGoal; } } : {}),
    ...(eyes === undefined ? {} : { eyes }),
    ...(nativeBody === null ? {} : {bodyState:()=>nativeBody}),
    receive: (record: unknown): IngressResult => {
      if (closed || fenced || clockFailed) return refused('PERCEPTUAL_CLOSED');
      const incomingRef = record !== null && typeof record === 'object' && !isProxy(record) ? Object.freeze({
        body_id: Object.getOwnPropertyDescriptor(record, 'body_id')?.value as unknown,
        session: Object.getOwnPropertyDescriptor(record, 'session')?.value as unknown,
        seq: Object.getOwnPropertyDescriptor(record, 'seq')?.value as unknown }) : null;
      let envelope: VisualEnvelope | null = null;
      if (record !== null && typeof record === 'object' && !isProxy(record)
        && Object.getOwnPropertyDescriptor(record, 'kind')?.value === 'look_result') {
        if (visualConfig === null) return refused('VISUAL_NOT_CONFIGURED');
        try { envelope = captureVisualEnvelope(record); record = envelope.record; }
        catch (error) { return refused(errorCode(error)); }
      }
      try {
        const received = sample();
        const result = transact(() => {
          const generation = ingress.generation();
          const result = ingress.receive(record);
          if (result.outcome === 'ADMITTED' && generation !== ingress.generation()) linkSinceMs = received.mono * 1000;
          return result;
        }, !collectAffect ? undefined : {
          receivedAtMs: received.mono * 1000,
          admitted: value => (value as IngressResult).outcome === 'ADMITTED',
          currentHeard: value => (value as IngressResult).salient === 'heard',
        }, hearingCut ? admitted => {
          const hearing = readDirectedHearing(admitted);
          if (hearing && hearing !== 'partial') {
            const previous = hearingCut!; hearingCut = new AbortController(); previous.abort();
          }
        } : undefined);
        if (result.outcome === 'ADMITTED' && orient) {
          if (!visualAwake()) orient.reset(ingress.generation());
          else if (envelope) {
            orient.synchronize(ingress.generation(), visualTask);
            const observed = envelope.record.frame ?? envelope.record;
            const bounds = ingress.clockBounds(envelope.record.session, observed.clock, observed.t);
            orient.receive(envelope.record, bounds === null ? null : bounds.lo * 1000, received.mono * 1000, lastCycle);
          }
        }
        if (result.outcome === 'ADMITTED' && envelope !== null) {
          latestVisual = envelope.record;
          if (pendingVisual?.action === envelope.record.action) pendingVisual = null;
          if (envelope.record.status === 'seen' || envelope.record.status === 'gaze_set') visualGaze = envelope.record.gaze;
          if (envelope.content !== null && envelope.record.frame !== null) {
            const f = envelope.record.frame, bounds = ingress.clockBounds(envelope.record.session, f.clock, f.t);
            const ageMs = bounds === null || bounds.lo > lastMono ? null : (lastMono - bounds.lo) * 1000;
            if (ageMs !== null && ageMs <= VISUAL_GLANCE_LIMITS.maxFrameAgeMs && visualAwake()) {
              if (visualFrame !== null) visualFrame.content = null;
              visualFrame = { record: envelope.record, content: envelope.content,
                arrivalMs: lastMono * 1000, ageMs, generation: ingress.generation() };
              latestLiveVisual = visualFrame;
            }
          }
        }
        if (result.outcome === 'ADMITTED' && visualConfig !== null
          && !(record !== null && typeof record === 'object'
            && ['scene_snapshot', 'visual_semantic'].includes(Object.getOwnPropertyDescriptor(record, 'kind')?.value))) {
          const tail = eventsStore.all().at(-1);
          const latest = tail?.ref !== null && tail?.ref !== undefined && incomingRef !== null
            && tail.ref.body_id === incomingRef.body_id && tail.ref.session === incomingRef.session
            && tail.ref.seq === incomingRef.seq ? tail : undefined;
          if (latest?.event === 'visual' && latest.record.kind === 'visual_attention'
            && visualReflex(latest.record)) {
            notifyReads();
            return Object.freeze({ ...result, salient: 'visual' as const,
              trigger: Object.freeze({ kind: 'visual' as const, ref: latest.ref }) });
          }
          // A confirmed subject OPEN lets the original next opportunity choose LOOK.
          if (latest?.event === 'eye' && latest.record.kind === 'sensory_status' && latest.record.state === 'open'
            && latest.record.frame_ready && latest.record.action !== null && latest.ref !== null) {
            const issued = commands.get(latest.record.action);
            if (issued?.kind === 'open_eyes' && issued.nonce === latest.record.nonce && visualAwake()) {
              notifyReads();
              return Object.freeze({ ...result, salient: 'visual' as const,
                trigger: Object.freeze({ kind: 'visual' as const, ref: latest.ref }) });
            }
          }
        }
        notifyReads();
        return result;
      } catch (error) {
        fenced = true; notifyReads();
        return refused(error instanceof PerceptualJournalError ? error.code : errorCode(error));
      }
    },
    probe: (): LinkProbe => { live(); sample(); const probe = ingress.probe(); notifyReads(); return probe; },
    close: () => {
      if (closed) return;
      closed = true; if (visualFrame !== null) visualFrame.content = null; visualFrame = null; continuousOwner = null; bodyBridge?.fence(); notifyReads(); journal.close();
    },
  });
  function memoryInput(source: CommittedHistoryEntry | null): PerceptualMemoryInput | null {
    if (source === null || source.entry.entry === 'vocalized') return null;
    const { entry, historyIndex } = source;
    if (entry.entry === 'heard' || entry.entry === 'read') {
      const content = entry.entry === 'heard' ? entry.top : entry.text;
      if (content === null || content.length === 0 || entry.ref === null) return null;
      const record = captureToolRecordRef({ kind: 'percept_record_ref', journalId,
        bodyId: entry.ref.body_id, session: entry.ref.session, sequence: entry.ref.seq, historyIndex,
        percept: entry.entry, readAction: entry.entry === 'read' ? entry.action : null,
        contentSha256: traceTextDigest(content), contentUnits: content.length,
        receivedAtMs: Math.floor(entry.received * 1000), observedAtMs: entry.observed === null ? null : Math.floor(entry.observed * 1000) });
      live(); return Object.freeze({ record, content });
    }
    // Only the original body's actual output receipt is a memory source. Never command text,
    // a private THINK note, a selected-but-unsent payload, or a handed-over-only acknowledgement.
    if (entry.report === null) return null;
    let content: string, percept: 'said' | 'wrote', outcome: string;
    if (entry.entry === 'said') {
      content = entry.said; percept = 'said'; outcome = entry.complete ? 'said_in_full' : 'said_partly';
    } else {
      if (entry.state !== 'sent') return null;
      const original = entry.entry === 'wrote' ? entry : source.priorWriting;
      if (original?.entry !== 'wrote') return null;
      content = original.text; percept = 'wrote'; outcome = 'sent:' + (entry.delivery ?? 'UNKNOWN');
    }
    if (content.trim().length === 0) return null;
    const row = [...requests.values()].find(r => allCommands(r).some(c => c.action === entry.action));
    const record = captureToolRecordRef({ kind: 'percept_record_ref', journalId,
      bodyId: entry.report.body_id, session: entry.report.session, sequence: entry.report.seq, historyIndex,
      percept, action: entry.action, outcome,
      ...(row?.visualMetadataSha256 === undefined ? {} : { visualMetadataSha256: row.visualMetadataSha256 }),
      contentSha256: traceTextDigest(content), contentUnits: content.length,
      receivedAtMs: Math.floor(entry.received * 1000), observedAtMs: entry.observed === null ? null : Math.floor(entry.observed * 1000) });
    live(); return Object.freeze({ record, content, speaker: 'her' as const });
  }
  if (options.committedLook) {
    const owner = options.committedLook;
    try {
      owner.bind(committedLookReader(locator => closed || fenced || clockFailed ? null : journal.committedLookAt(locator),
        record => {
          const command = commands.get(record.action);
          return command?.kind === 'look' && states.get(record.action) !== 'NOT_SENT' && command.nonce === record.nonce
            && command.body_id === record.body_id && command.session === record.session;
        }, origin => owner.grants(origin)));
    } catch (error) { journal.close(); throw error; }
  }
  const useStream = journal.stream<DayUse>('intraday_use');
  if (captureScope && options.bindIntradayJournal) {
    const ownerJournal = Object.freeze<IntradayJournal>({
    journalId, bodyId: body.body_id,
    percepts(from, through, id) {
      live();
      const scope = captureScope();
      const admitted = journal.intradayPercepts(scope,from,through,id).filter(event => admittedPercept(event,retention));
      if (!retention || !admitted.length) return admitted;
      // A trusted policy can synchronously withdraw this or another row during enumeration.
      // A fresh journal read after the last callback validates all admitted locators together.
      if (captureScope() !== scope) return [];
      const visible = new Set(journal.intradayPercepts(scope,from,through,id).map(event => event.id));
      return admitted.filter(event => visible.has(event.id));
    },
    withhold(id,eligible) {
      live();
      const scope = captureScope();
      journal.transaction(() => {
        const rows = annotations.all(), row = rows.find(r => r.scope === scope && 'event' in r && r.event.id === id);
        if (!row || !('event' in row) || rows.some(r => 'withdrawn' in r && r.withdrawn === id)) return;
        if (!eligible(row.event) || captureScope() !== scope) fail('PERCEPTUAL_MEMORY_SOURCE_UNAVAILABLE');
        annotations.append({scope,withdrawn:id,historyIndex:'historyIndex' in row.event.origin ? row.event.origin.historyIndex : null});
      });
    },
    uses(fromMs, asOfMs) {
      live();
      const scope = captureScope();
      return useStream.all().filter(r => r.scope === scope && r.atMs >= fromMs && r.atMs <= asOfMs);
    },
    consumed(rows) {
      live();
      const scope = captureScope();
      if (committing || !rows.length || rows.some(r => !requests.has(r.lookup) || !requests.has(r.consumer))) return;
      journal.transaction(() => {
        const previous = useStream.all();
        for (const row of rows) if (!previous.some(r => r.scope === scope && r.lookup === row.lookup
          && r.ref.id === row.ref.id && r.ref.revision === row.ref.revision)) useStream.append({...row,scope});
      });
    },
    cue(snapshot) {
      const captured = snapshots.get(snapshot);
      if (!captured || !valid(captured, true)) return null;
      const frame = captured.visualFrame;
      return { words: captured.cueWords ?? null, frame: frame && visualFrameCurrent(frame) ? frame.record : null };
    },
    visual(record) {
      live();
      if (!('visualMetadataSha256' in record) || !record.visualMetadataSha256
        || record.journalId !== journalId || record.bodyId !== body.body_id) return null;
      for (const event of eventsStore.all()) if (event.event === 'visual' && event.record.kind === 'look_result'
        && event.record.status === 'seen' && event.record.body_id === body.body_id && event.record.session === record.session
        && hash(JSON.stringify(event.record)) === record.visualMetadataSha256) return event.record;
      return null;
    },
    });
    intradayOwners.set(ownerJournal,cycle);
    options.bindIntradayJournal(ownerJournal);
  }
  memoryReaders.set(cycle, historyIndex => {
    live();
    if (committing) fail('PERCEPTUAL_MEMORY_BUSY');
    return journal.intradayWithheld(historyIndex).length ? null : memoryInput(journal.committedHistoryAt(historyIndex));
  });
  dayReaders.set(cycle, ({ fromMs, untilMs, afterSequence, throughSequence, limit }) => {
    live();
    if (committing) fail('PERCEPTUAL_MEMORY_BUSY');
    const page = journal.committedDayHistory(fromMs, untilMs, afterSequence, throughSequence, limit);
    const rows = page.rows.map(row => {
      const { entry, sequence, historyIndex } = row;
      // A valid long read may exceed the native trace locator's 4096 UTF-16 units. Keep the original intact.
      if (entry.entry === 'read' && entry.text && entry.text.length > 4096) return Object.freeze({
        sequence, historyIndex, record: null, basis: 'OUTSIDE_TRACE_LIMIT' as const, confidence: null, outcome: null, readRange: null,
      });
      const record = journal.intradayWithheld(historyIndex).length ? null : memoryInput(row)?.record ?? null;
      const basis = record === null ? 'NO_ELIGIBLE_TEXT' : record.percept === 'heard' ? 'HEARD_ASR_HYPOTHESIS'
        : record.percept === 'read' ? 'READ_TEXT' : record.percept === 'said' ? 'ACTUALLY_SAID' : 'CONFIRMED_WRITING';
      const outcome = record === null ? null : entry.entry === 'heard' ? (entry.late ? 'reported_late' : null)
        : entry.entry === 'read' ? (entry.complete ? 'read_to_end' : 'read_partly')
        : ('outcome' in record ? record.outcome : null);
      const readRange = entry.entry === 'read' && record !== null
        ? Object.freeze({ from: entry.from, upto: entry.upto, total: entry.total, complete: entry.complete }) : null;
      return Object.freeze({ sequence, historyIndex, record, basis, confidence: entry.entry === 'heard' ? entry.confidence : null, outcome, readRange } as const);
    });
    return Object.freeze({ throughSequence: page.throughSequence, rows: Object.freeze(rows) });
  });
  dialogueReaders.set(cycle, input => {
    live();
    if (committing) fail('PERCEPTUAL_MEMORY_BUSY');
    const history = historyStore.all(), end = input.untilHistoryIndex ?? history.length;
    if (input.fromHistoryIndex > end || end > history.length) fail('PERCEPTUAL_MEMORY_SELECTION');
    const turns: PerceptualDialogue['turns'][number][] = [], excluded: PerceptualDialogue['excluded'][number][] = [];
    const written = new Set<string>();
    const withheld = new Set(journal.intradayWithheld());
    for (let index = input.fromHistoryIndex; index < end; index++) {
      if (withheld.has(index)) { excluded.push({historyIndex:index,reason:'SOURCE_WITHHELD'}); continue; }
      const entry = history[index]!;
      if (entry.entry === 'vocalized') {
        excluded.push(Object.freeze({ historyIndex: index, reason: 'BODY_SHORT_SOUND_NOT_DIALOGUE' })); continue;
      }
      let ref: RecordRef | null, content: string | null, percept: DialogueRecordRef['percept'], action: string | null;
      let outcome: string | null, language: string | null = null, confidence: number | null = null;
      let addressed: 'to_her' | 'unknown' | null = null;
      if (entry.entry === 'heard') {
        ref = entry.ref; content = entry.top; percept = 'heard'; action = null;
        outcome = entry.late ? 'reported_late' : null; language = entry.lang;
        confidence = entry.confidence; addressed = entry.addressed.value;
      } else if (entry.entry === 'read') {
        ref = entry.ref; content = entry.text; percept = 'read'; action = entry.action;
        outcome = entry.complete ? 'read_to_end' : 'read_partly';
      } else if (entry.entry === 'said') {
        ref = entry.report; content = entry.said; percept = 'said'; action = entry.action;
        outcome = entry.complete ? 'said_in_full' : 'said_partly';
      } else {
        if (entry.state !== 'sent' || written.has(entry.action)) {
          excluded.push(Object.freeze({ historyIndex: index, reason: 'WRITING_NOT_CONFIRMED_OR_DUPLICATE' })); continue;
        }
        // A delivery receipt can prove the earlier hand-over; its own receipt index/time
        // is the source, and the text must come from the same original action before the cut.
        const prior = entry.entry === 'wrote' ? entry : history.slice(0, index).findLast(e => e.entry === 'wrote' && e.action === entry.action);
        if (prior?.entry !== 'wrote') {
          excluded.push(Object.freeze({ historyIndex: index, reason: 'WRITING_TEXT_UNAVAILABLE' })); continue;
        }
        ref = entry.report; content = prior.text; percept = 'wrote'; action = entry.action;
        outcome = 'sent:' + (entry.delivery ?? 'UNKNOWN'); written.add(entry.action);
      }
      if (ref === null || content === null || content.trim().length === 0) {
        excluded.push(Object.freeze({ historyIndex: index, reason: 'NO_RECORDED_CONTENT' })); continue;
      }
      const record = captureDialogueRecordRef({ kind: 'dialogue_record_ref', journalId,
        bodyId: ref.body_id, session: ref.session, sequence: ref.seq, historyIndex: index, percept, action,
        contentSha256: traceTextDigest(content), contentUnits: content.length,
        receivedAtMs: Math.floor(entry.received * 1000), observedAtMs: entry.observed === null ? null : Math.floor(entry.observed * 1000) });
      turns.push(Object.freeze({ record, speaker: percept === 'heard' || percept === 'read' ? 'partner' : 'her',
        content, language, outcome, confidence, addressed }));
      if (turns.length > 32) fail('PERCEPTUAL_DIALOGUE_SOURCE_LIMIT'); // Original Store source-ref bound; never silently truncate.
    }
    live();
    return Object.freeze({ journalId, fromHistoryIndex: input.fromHistoryIndex, untilHistoryIndex: end,
      turns: Object.freeze(turns), excluded: Object.freeze(excluded) });
  });
  return cycle;
}
