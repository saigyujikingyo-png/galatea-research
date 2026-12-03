import { LIVE_AFFECT_NEUTRAL_MODULATION } from './affect-live-state.ts';
import { createAcousticChoiceModulator } from './affect-acoustic-choice.ts';
import { captureVisualOrientConfig } from './visual-orient.ts';
import type { WakingLink } from './waking-native-forecast.ts';
import { createAcousticContourReadout } from './affect-acoustic-contour.ts';
import type { AcousticContourRead } from './affect-acoustic-contour.ts';
import { captureAuditoryPreparationConfig, createAuditoryPreparation } from './auditory-preparation.ts';
import type { AuditoryPreparationConfig } from './auditory-preparation.ts';
import type { PerceptualBindingsFactory } from './perceptual-stdio.ts';
import { captureAffectVoiceConfig } from './affect-voice-readout.ts';
import type { AffectVoiceConfig } from './affect-voice-readout.ts';
import { createSubjectSleep } from './sleep-autonomy.ts';
import { createCoreActivityObservation } from './core-activity-observation.ts';
import type { SubjectSleep, SubjectSleepConfig, SubjectSleepPlan, SubjectSleepV2Config } from './sleep-autonomy.ts';
import { createNightConsolidation } from './night-consolidation.ts';
import type { NightBindings, NightConsolidation, NightInput, NightLightOnlyBindings, NightLightOnlyInput } from './night-consolidation.ts';
import type { BodyRunHandoff } from './core-body-control.ts';
import { assembleCp1Body } from './cp1-body.ts';
import type { Cp1BodyConfig } from './cp1-body.ts';
import { captureEdgeBodySummaryConfig } from './edge-body-summary.ts';
import { loadLiveNetworkN2, LIVE_NETWORK_N2_FORMAT } from './affect-live-network-n2.ts';
import type { LiveNetworkN2Weights } from './affect-live-network-n2.ts';
/** Trusted laptop assembly for the original stdin/stdout driver. Construction performs
 * no model request or tokenizer subprocess. The first admitted hearing/arrival uses
 * the original Host, exact offline counter, HTTP port, once budget and perception. */
import { createHash, randomUUID } from 'node:crypto';
import { appendFileSync, existsSync, lstatSync, mkdirSync, writeFileSync } from 'node:fs';
import { basename, dirname, isAbsolute, join, relative, resolve, sep } from 'node:path';
import { fileURLToPath } from 'node:url';
import { createExactCounter, EVAL_LIMITS, readExactCounterMissAttempts } from '../scripts/cognitive-eval.ts';
import type { TokenizerConfig } from '../scripts/cognitive-eval.ts';
import { createPersistentExactCounter, readExactImageTokenization } from './cp1-token-counter.ts';
import type { ImageTokenizationOptions } from './cp1-token-counter.ts';
import { captureVisualSceneConfig } from './visual-scene-contract.ts';
import type { VisualSceneConfig } from './visual-scene-contract.ts';
import { captureVisualSemanticConfig } from './visual-semantic-contract.ts';
import type { VisualSemanticConfig } from './visual-semantic-contract.ts';
import { captureVisualGlanceConfig } from './visual-glance-contract.ts';
import type { VisualGlanceConfig } from './visual-glance-contract.ts';
import { RAW_IMAGE_INPUT_PROFILE } from './raw-image-content.ts';
import { canonicalDirectory, disjoint, readBounded } from './anchored-codec.ts';
import { createAnchoredLiveChoiceWorker, createAnchoredPublishedMemoryLiveDeliveryHost } from './anchored-published-memory-live-choice-host.ts';
import type { AnchoredPublishedMemoryLiveDeliveryHost } from './anchored-published-memory-live-choice-host.ts';
import { AnchoredVault } from './anchored-vault.ts';
import type { AnchoredConfig } from './anchored-vault.ts';
import { createChatHttpService } from './chat-http-service.ts';
import type { ChatHttpService, ChatHttpServiceOptions } from './chat-http-service.ts';
import { bindCognitiveCycleHttpBudget, captureCognitiveSituatedConfig, cognitiveMessageByteLimit } from './cognitive-cycle-runtime.ts';
import type { CognitiveCycleConfig, CognitiveCycleSetupConfig, CognitiveSelfFactory, CognitiveSituatedConfig } from './cognitive-cycle-runtime.ts';
import { DECISION_OPTIONS } from './cognitive-decision-codec.ts';
import type { DecisionOption } from './cognitive-decision-codec.ts';
import type { DecisionModulation, DecisionPolicyParameters } from './cognitive-decision-policy.ts';
import type { RunTicket, ScopeIdentity } from './contracts.ts';
import { TEACHER_TOKENIZER_ASSETS } from './corpus-teacher-tokenizer.ts';
import { STUDENT_TARGET } from './corpus-teacher-types.ts';
import type { CognitiveCycleResult, CognitiveCallTimingV2, HostMonotonicInterval } from './live-choice-host.ts';
import { createLocalMemoryAdmission } from './linux-memory-admission.ts';
import type { LinuxMemoryAdmissionConfig } from './linux-memory-admission.ts';
import { LocalSqliteAuthority } from './local-sqlite-authority.ts';
import type { AuthorityConfig } from './local-sqlite-authority.ts';
import { createNativeCognitiveSelf } from './native-cognitive-self.ts';
import type { RawTextRequestObservation } from './native-seven-observation-types.ts';
import { processClock, systemWall } from './passive-time.ts';
import { bindAcousticNetwork } from './affect-acoustic-input.ts';
import { captureAffectFeaturePerceptionConfig, captureNativeWakingLink, createPerceptualCycle, readNativePerceptualAffectSession } from './perceptual-cycle.ts';
import type { NativePerceptualAffectSession, PerceptualCycle, PerceptualCycleOptions } from './perceptual-cycle.ts';
import type { AffectFeatureJournalEntry } from './percept-history.ts';
import { createPerceptualDayMemory } from './perceptual-day-memory.ts';
import { CoreError } from './validation.ts';
import type { DayRecallConfig, PerceptualDayMemory } from './perceptual-day-memory.ts';
import { createPerceptualMemoryFormation } from './perceptual-memory-formation.ts';
import type { PerceptualMemoryFormation, PerceptualMemoryFormationConfig } from './perceptual-memory-formation.ts';
import { bindDialogueMemoryChoice, bindEpisodeMemoryChoice, bindPerceptualMemoryChoice, narrowStalePerceptualChoice } from './perceptual-memory-choice.ts';
import type { DialogueMemoryChoice, DialogueMemoryChoiceInput, PerceptualMemoryChoice, PerceptualMemoryChoiceInput } from './perceptual-memory-choice.ts';
import { copyJson, fields, list } from './wf1-json.ts';
import type { DialogueMemoryReceipt } from './memory-trace.ts';
import { MemoryStore } from './store.ts';
import type { PerceptualDriverBindings, PerceptualDriverObservation, PerceptualDriverTimingV2, PerceptualOpportunityV2 } from './perceptual-driver.ts';
import { PERCEPTUAL_JOURNAL_FILE } from './perceptual-journal.ts';
import { createRawTextHttpPortWithDiagnostics, resolveRawTextHttpConfig } from './raw-text-http.ts';
import type { RawTextHttpConfig, RawTextRequestRecipe } from './raw-text-http.ts';
import { recordNativeAffectFact } from './affect-event-input.ts';
import { TASK_FEEDBACK_PROFILE } from './task-feedback-input.ts';
import type { NativeAffectRecord } from './affect-event-input.ts';
import { loadLiveNetwork, LIVE_NETWORK_FORMAT } from './affect-live-network.ts';
import type { LiveNetworkWeights } from './affect-live-network.ts';

export const CP1_LOCAL_LIMITS = Object.freeze({ vaultLifetimeCalls: 32,
  counterDistinctCounts: EVAL_LIMITS.counterCalls, counterDeadlineMs: EVAL_LIMITS.counterMs });
/** Explicit finite workload profile, not a timer or permission to replenish an old vault. */
export const CP1_30M_120_LIMITS = Object.freeze({ vaultLifetimeCalls: 120,
  counterDistinctCounts: 1081, counterDeadlineMs: EVAL_LIMITS.counterMs });
type Cp1CallLimits = Readonly<{ total: number; hourly: number; daily: number }>
  | Readonly<{ total: null; hourly: null; daily: null }>;
type SessionLimits = Readonly<{ profile: 'cp1-30m-120-v1' | undefined; callBudget: 'unlimited' | undefined;
  limits: Readonly<{ vaultLifetimeCalls: number | null; counterDistinctCounts: number | null; counterDeadlineMs: number }>;
  maxCalls: number; requestLimits: Cp1CallLimits }>;

/** Explicit operator selection; artifacts are read once before the instance is constructed.
 * A load failure stays neutral for this instance. There is no hand-set fallback or hot reload. */
export type Cp1AffectConfig = Readonly<{ mode: 'off' }> | Readonly<{
  mode: 'network' | 'network-n2'; manifestPath: string; weightsPath: string; weightsSha256: string;
  /** n2 representation/Q can run while the original forecast modulation stays neutral. */
  usePredictedModulation?: false;
}>;
type LoadedCp1Affect = Readonly<{ mode: 'network' | 'network-n2'; weights: LiveNetworkWeights | LiveNetworkN2Weights | null; weightsSha256: string; usePredictedModulation?: false }>;
function captureCp1Affect(value: Cp1AffectConfig | undefined, version2: boolean): LoadedCp1Affect | undefined {
  if (value === undefined) return undefined;
  if (value === null || typeof value !== 'object') refuse('AFFECT_CONFIG');
  const descriptors = Object.getOwnPropertyDescriptors(value);
  if (Object.values(descriptors).some(d => !Object.hasOwn(d, 'value'))) refuse('AFFECT_CONFIG');
  const keys = Reflect.ownKeys(value);
  if (keys.some(key => typeof key !== 'string')) refuse('AFFECT_CONFIG');
  const mode = descriptors.mode?.value;
  if (mode === 'off') {
    if (keys.length !== 1) refuse('AFFECT_CONFIG');
    return undefined;
  }
  const forecast = descriptors.usePredictedModulation;
  if (forecast !== undefined && (mode !== 'network-n2' || forecast.value !== false)) refuse('AFFECT_CONFIG');
  if (!version2 || (mode !== 'network' && mode !== 'network-n2')
    || keys.filter(key => key !== 'usePredictedModulation').sort().join() !== 'manifestPath,mode,weightsPath,weightsSha256') refuse('AFFECT_CONFIG');
  const manifestPath: unknown = descriptors.manifestPath?.value, weightsPath: unknown = descriptors.weightsPath?.value;
  const weightsSha256: unknown = descriptors.weightsSha256?.value;
  if (typeof manifestPath !== 'string' || !isAbsolute(manifestPath) || typeof weightsPath !== 'string' || !isAbsolute(weightsPath)
    || typeof weightsSha256 !== 'string' || !/^[0-9a-f]{64}$/.test(weightsSha256)) refuse('AFFECT_CONFIG');
  let weights: LiveNetworkWeights | LiveNetworkN2Weights | null = null;
  try {
    const manifest: unknown = JSON.parse(readBounded(manifestPath, mode === 'network-n2' ? 4096 : 1024).toString('utf8'));
    // New format is explicit. The original n1 limits and loader remain unchanged.
    weights = mode === 'network-n2' ? loadLiveNetworkN2(manifest, readBounded(weightsPath, 64 * 1024 * 1024), weightsSha256)
      : loadLiveNetwork(manifest, readBounded(weightsPath, 67_084), weightsSha256);
  } catch { /* Missing/corrupt artifacts disable this instance's network, never the original Host. */ }
  return Object.freeze({ mode, weights, weightsSha256, ...(forecast === undefined ? {} : { usePredictedModulation: false as const }) });
}

/** Executable operator configuration, never an edge record. Original key custody and
 * authority storage remain the caller's responsibility; this module creates no keys.
 * open explicitly starts a new base-only run in the original vault/journal. Supply
 * the previous START.run ticket as a scope binding, not as a restored live handle. */
export type Cp1SleepContext = Readonly<{ vault: AnchoredVault; run: RunTicket;
  host: AnchoredPublishedMemoryLiveDeliveryHost; perception: PerceptualCycle }>;
export type Cp1SleepConfig = Omit<SubjectSleepConfig, 'prepare' | 'bodyMode' | 'clock' | 'v2'> & Readonly<{
  /** Original admitted materials/training/current-self owners, bound afresh to this run. */
  v2?: Omit<SubjectSleepV2Config, 'host' | 'ownerEpoch' | 'clockDomain'>;
  prepare?(context: Cp1SleepContext, plan: SubjectSleepPlan, requestId: string):
    Readonly<{ bindings: Omit<NightBindings, 'run' | 'host' | 'trustedHostFactory'>; input: NightInput }>
    | Readonly<{ bindings: Omit<NightLightOnlyBindings, 'run' | 'host'>; input: NightLightOnlyInput }>
    | Readonly<{ kind: 'NO_LEARNING_MATERIAL' | 'OWNER_UNAVAILABLE' }>;
  /** Explicit local PWS policy for the original approved dialogue receipt, after settled
   * KEEP_CURRENT wake. No publication/approval or extra model request is performed here.
   * Empty roles preserve the current grant/PWS. Absent policy makes no additional calls. */
  lightMemoryRoles?(receipt: DialogueMemoryReceipt): DialogueMemoryChoiceInput['itemRoles'];
}>;
import type { LatentSpeechSource } from './latent-speech.ts';
export type Cp1LocalBindingsConfig = Readonly<{
  runDirectory: string;
  authority: AuthorityConfig & Readonly<{ mode: 'create' | 'open' }>;
  vault: Omit<AnchoredConfig, 'directory' | 'authority' | 'callBudget'> & Readonly<{ maxCalls: number }>;
  identity: ScopeIdentity;
  contact: Omit<ChatHttpServiceOptions, 'clock'> & Readonly<{ routeLease: string }>;
  perception: Pick<PerceptualCycleOptions, 'journalId' | 'body' | 'eyes' | 'interoception' | 'taskFeedback' | 'ambient' | 'affectFeatures' | 'acousticObservation' | 'visualGlance' | 'visualScene' | 'visualSemantic' | 'visualOrient'> & Readonly<{
    /** Explicit record-only opt-in. No live affect, prompt change or additional model opportunity. */
    affectEvents?: Readonly<{ mode: 'record' }>;
  }>;
  wakingCoupling?: Readonly<{ nativeForecast?: LiveNetworkWeights; expressionDirections?: true;
    acousticReadout?: Readonly<{ bytes: Uint8Array; sha256: string; maxUtility: number }> }>;
  body?: Cp1BodyConfig;
  /** Explicit engineering n2 readout, not a trained voice head or an artifact opt-in. */
  voiceModulation?: AffectVoiceConfig;
  /** Explicit next-SAY computation only; requires first-clause-v1 and its dedicated volatile transport. */
  speechPreparation?: true;
  sleep?: Cp1SleepConfig;
  disclosure: 'BOUND_ROUTE';
  /** Expected weight identity declared by the trusted operator, not backend verification.
   * http.model is the original Raw API's opaque served-model name. */
  expectedModel: Readonly<{ repository: typeof STUDENT_TARGET.repo; revision: typeof STUDENT_TARGET.revision }>;
  http: RawTextHttpConfig & Readonly<{ requestRecipe: RawTextRequestRecipe }>;
  /** Optional RAM-only input. Never written to observations or discovered in environment/files. */
  apiKey?: string;
  tokenizer: TokenizerConfig & Readonly<{
    /** Explicit same-N preprocessing only; required with visualGlance, never derived from a switch. */
    imageTokenization?: ImageTokenizationOptions;
  }>;
  memory: LinuxMemoryAdmissionConfig;
  /** Explicit trusted policy. Preserves the original vault binding and cumulative use.
   * Requires all three limits to be null; absence retains the original finite policy. */
  callBudget?: 'unlimited';
  limits: Cp1CallLimits;
  timeoutMs: number;
  maxInputTokens: number;
  /** Explicit new assembly only; absent preserves the original one-call THINK behavior. */
  thinkContinuation?: 'once';
  /** Explicit same-cut self context inside the original counted request. No edge delivery. */
  selfContext?: true;
  /** Same-service optional RAM-only hearing drafts; never a final hearing or action authority. */
  auditoryPreparation?: AuditoryPreparationConfig;
  /** Metadata-only opt-in; absent preserves the original V1 log and v0.3 wire. */
  observationVersion?: 'V2';
  /** Explicit response wire for the original perceptual Host; absent retains V5. */
  decisionWire?: 'compact-v6' | 'first-clause-v1' | 'latent-speech-v1';
  latentSpeech?: LatentSpeechSource;
  /** Trusted prompt order opt-in, independent of the original decision wire. */
  promptLayout?: 'stable-prefix' | undefined;
  /** Trusted local declarations and configured output channels, never edge-supplied identity. */
  situated?: CognitiveSituatedConfig;
  /** Trusted local memory capability. Formation, explicit approval and binding remain separate.
   * Original native publication requires the caller's schema-3 vault; no schema migration. */
  perceptualMemory?: Readonly<{ formation: PerceptualMemoryFormationConfig['formation'];
    bindTraceProducer?: NonNullable<PerceptualMemoryFormationConfig['bindTraceProducer']>;
    permissions: PerceptualMemoryFormationConfig['permissions']; recall: NonNullable<CognitiveCycleConfig['recall']>;
    retainIntradayPercept?: import('./intraday-percepts.ts').IntradayRetention;
    dayRecall?: DayRecallConfig }>;
  /** Trusted task cognition uses the original native grant-rebinding factory. The factory
   * may use only the original granted dependency closure; it is never an edge input. */
  cognition?: Readonly<{ selfFactory?: CognitiveSelfFactory;
    memoryFeeling?: CognitiveCycleConfig['memoryFeeling']; metacognition?: CognitiveCycleConfig['metacognition'];
    actionValue?: CognitiveCycleConfig['actionValue']; actionValueV2?: CognitiveCycleConfig['actionValueV2'] }>;
  /** Fixed operator policy, not an invented Body observation or a request to force SAY. */
  decision: Readonly<{ parameters: DecisionPolicyParameters; seed: number;
    modulation: DecisionModulation; initiative: boolean; affect?: Cp1AffectConfig }>;
} & ({ mode: 'create'; run: null } | { mode: 'open'; run: RunTicket })>;

function refuse(code: string): never { throw new Error('CP1_' + code); }
function captureCp1Visual(perception: Cp1LocalBindingsConfig['perception']): VisualGlanceConfig | undefined {
  const descriptor = Object.getOwnPropertyDescriptor(perception, 'visualGlance');
  if (descriptor === undefined) return undefined;
  if (!Object.hasOwn(descriptor, 'value') || !descriptor.enumerable) refuse('VISUAL_CONFIG');
  return descriptor.value === undefined ? undefined : captureVisualGlanceConfig(descriptor.value);
}
function captureCp1Scene(perception: Cp1LocalBindingsConfig['perception']): VisualSceneConfig | undefined {
  const descriptor = Object.getOwnPropertyDescriptor(perception, 'visualScene');
  if (descriptor === undefined) return undefined;
  if (!Object.hasOwn(descriptor, 'value') || !descriptor.enumerable) refuse('VISUAL_SCENE_CONFIG');
  return descriptor.value === undefined ? undefined : captureVisualSceneConfig(descriptor.value);
}
function captureCp1Semantic(perception: Cp1LocalBindingsConfig['perception']): VisualSemanticConfig | undefined {
  const descriptor = Object.getOwnPropertyDescriptor(perception, 'visualSemantic');
  if (descriptor === undefined) return undefined;
  if (!Object.hasOwn(descriptor, 'value') || !descriptor.enumerable) refuse('VISUAL_SEMANTIC_CONFIG');
  return descriptor.value === undefined ? undefined : captureVisualSemanticConfig(descriptor.value);
}
type Cp1VisualMetadata = Readonly<{ version: VisualGlanceConfig['version']; reflex: VisualGlanceConfig['reflex'];
  imageInputProfile: typeof RAW_IMAGE_INPUT_PROFILE;
  tokenization: Readonly<{ maxModelLen: 16384; thinking: 'off' | 'medium' | 'high'; sameService: true; bindingSha256: string }> }>;

function captureCp1Cognition(value: Cp1LocalBindingsConfig['cognition']): Cp1LocalBindingsConfig['cognition'] {
  if (value === undefined) return undefined;
  const c = fields(value, [], ['selfFactory', 'memoryFeeling', 'metacognition', 'actionValue', 'actionValueV2']);
  const valueHead = c.actionValue === undefined ? undefined : fields(c.actionValue, ['weights', 'goal']);
  const valueHeadV2 = c.actionValueV2 === undefined ? undefined : fields(c.actionValueV2, ['weights', 'goal']);
  if (valueHeadV2 !== undefined && typeof valueHeadV2.goal !== 'function') refuse('COGNITION_ACTION_VALUE');
  if (valueHead !== undefined && typeof valueHead.goal !== 'function') refuse('COGNITION_ACTION_VALUE');
  if (Object.hasOwn(c, 'selfFactory') && typeof c.selfFactory !== 'function') refuse('COGNITION_CONFIG');
  return Object.freeze({
    ...(c.selfFactory === undefined ? {} : { selfFactory: c.selfFactory as CognitiveSelfFactory }),
    ...(valueHead === undefined ? {} : { actionValue: Object.freeze({ weights: valueHead.weights, goal: valueHead.goal }) as NonNullable<CognitiveCycleConfig['actionValue']> }),
    ...(valueHeadV2 === undefined ? {} : { actionValueV2: Object.freeze({ weights: valueHeadV2.weights, goal: valueHeadV2.goal }) as NonNullable<CognitiveCycleConfig['actionValueV2']> }),
    ...(c.memoryFeeling === undefined ? {} : { memoryFeeling: structuredClone(c.memoryFeeling) as CognitiveCycleConfig['memoryFeeling'] }),
    ...(c.metacognition === undefined ? {} : { metacognition: structuredClone(c.metacognition) as CognitiveCycleConfig['metacognition'] }),
  });
}

function positive(value: number, maximum: number): void {
  if (!Number.isSafeInteger(value) || value < 1 || value > maximum) refuse('CONFIG_LIMIT');
}
function captureCp1Session(config: Cp1LocalBindingsConfig): SessionLimits {
  const descriptor = Object.getOwnPropertyDescriptor(config, 'callBudget');
  if (descriptor !== undefined && (!Object.hasOwn(descriptor, 'value') || !descriptor.enumerable)) refuse('CALL_BUDGET');
  const callBudget: unknown = descriptor?.value;
  if (callBudget !== undefined && callBudget !== 'unlimited') refuse('CALL_BUDGET');
  // There is one policy owner at the CP1 boundary, never a hidden nested override.
  if (Object.hasOwn(config.vault, 'callBudget')) refuse('CALL_BUDGET');
  const profile = config.vault.callBudgetProfile, maxCalls = config.vault.maxCalls;
  if (profile !== undefined && profile !== 'cp1-30m-120-v1') refuse('SESSION_PROFILE');
  const original = profile === 'cp1-30m-120-v1' ? CP1_30M_120_LIMITS : CP1_LOCAL_LIMITS;
  if (profile !== undefined && (maxCalls !== 120 || config.vault.storageProfile !== 'blocks-br4-safety-br4-v1')) refuse('SESSION_PROFILE');
  positive(maxCalls, original.vaultLifetimeCalls);
  const values = fields(config.limits, ['total', 'hourly', 'daily']);
  let requestLimits: Cp1CallLimits;
  if (callBudget === 'unlimited') {
    if (values.total !== null || values.hourly !== null || values.daily !== null) refuse('CALL_BUDGET');
    requestLimits = Object.freeze({ total: null, hourly: null, daily: null });
  } else {
    if (typeof values.total !== 'number' || typeof values.hourly !== 'number' || typeof values.daily !== 'number') refuse('CONFIG_LIMIT');
    positive(values.total, maxCalls); positive(values.hourly, values.total); positive(values.daily, values.total);
    requestLimits = Object.freeze({ total: values.total, hourly: values.hourly, daily: values.daily });
  }
  return Object.freeze({ profile, callBudget, maxCalls, requestLimits,
    limits: callBudget === 'unlimited' ? Object.freeze({ ...original, vaultLifetimeCalls: null, counterDistinctCounts: null }) : original });
}
function inside(root: string, path: string): boolean {
  const r = relative(root, path);
  return r === '' || (!isAbsolute(r) && r !== '..' && !r.startsWith('..' + sep));
}
function runtimeDirectory(path: string): string {
  const directory = canonicalDirectory(path);
  const source = fileURLToPath(new URL('../', import.meta.url));
  if (directory.toLowerCase().includes('onedrive') || inside(source, directory) || inside(directory, source))
    refuse('RUNTIME_DIRECTORY');
  // Also reject another checkout's runtime subtree, without reading its repository files.
  for (let at = directory; ; at = dirname(at)) {
    if (existsSync(join(at, '.git'))) refuse('RUNTIME_DIRECTORY');
    if (dirname(at) === at) break;
  }
  return directory;
}
/** Stable custody sibling for this vault. Its files are outside both the run backup and the vault authority's own file set. */
export function cp1PerceptualAnchorDirectory(config: Pick<Cp1LocalBindingsConfig, 'authority' | 'vault'>): string {
  const authority = resolve(config.authority.directory);
  const id = createHash('sha256').update(JSON.stringify(['CP1_PERCEPTUAL_HEAD_V1', basename(authority),
    config.authority.authorityId, config.vault.vaultId])).digest('hex');
  return join(dirname(authority), 'perceptual-heads-' + id);
}
function originalRun(run: Readonly<RunTicket>) {
  return { id: run.id, generation: run.generation, consentRevision: run.consentRevision,
    runtimeEpoch: run.runtimeEpoch, artifactId: run.artifactId };
}
function rawMetadata(raw: RawTextRequestObservation | null) {
  if (raw === null) return null;
  const d = raw.diagnostic;
  return { requestId: raw.requestId, sendGate: raw.sendGate, postInvocationCount: raw.postInvocationCount,
    settlement: raw.settlement, actualBodyUtf8Sha256: raw.actualBodyUtf8Sha256,
    actualBodyUtf8Bytes: raw.actualBodyUtf8Bytes, actualMaxTokens: raw.actualMaxTokens,
    responseBodySha256: raw.responseBodySha256, responseBodyBytes: raw.responseBodyBytes,
    returnedContentUtf8Sha256: raw.returnedContentUtf8Sha256, returnedContentUtf8Bytes: raw.returnedContentUtf8Bytes,
    diagnostic: d === null ? null : { outcome: d.outcome, stage: d.stage, failureStage: d.failureStage,
      settled: d.settled, abortObserved: d.abortObserved, fetchStarted: d.fetchStarted, httpStatus: d.httpStatus,
      eofObserved: d.eofObserved, cancelState: d.cancelState, finishReason: d.finishReason,
      usageUnverified: d.usageUnverified, promptTokens: d.promptTokens,
      completionTokens: d.completionTokens, totalTokens: d.totalTokens } };
}
function optionValues<T extends number | boolean>(values: Readonly<Record<DecisionOption, T>>): Readonly<Record<DecisionOption, T>> {
  return Object.freeze(Object.fromEntries(DECISION_OPTIONS.map(option => [option, values[option]]))) as Readonly<Record<DecisionOption, T>>;
}
function callTimingMetadata(timing: CognitiveCallTimingV2 | undefined): CognitiveCallTimingV2 | null {
  if (timing === undefined) return null;
  const interval = (span: HostMonotonicInterval | null) => span === null ? null : { startMs: span.startMs, endMs: span.endMs };
  const stream = timing.firstClause;
  return { clock: timing.clock, startedAtMs: timing.startedAtMs, returnedAtMs: timing.returnedAtMs,
    prepare: interval(timing.prepare), raw: interval(timing.raw), decode: interval(timing.decode), commit: interval(timing.commit),
    count: timing.count?.map(span => ({ startMs: span.startMs, endMs: span.endMs })) ?? null,
    ...(stream === undefined ? {} : { firstClause: {
      rawCallAtMs: stream.rawCallAtMs, postInvokedAtMs: stream.postInvokedAtMs, firstSseContentAtMs: stream.firstSseContentAtMs,
      ...(stream.conditionalFirstReply && {conditionalFirstReply:{selectedAtMs:stream.conditionalFirstReply.selectedAtMs,
        confirmedAtMs:stream.conditionalFirstReply.confirmedAtMs}}),
      selectedSpokenClauseAtMs: stream.selectedSpokenClauseAtMs, sseDoneAtMs: stream.sseDoneAtMs, responseEofAtMs: stream.responseEofAtMs,
      firstSayHandover: stream.firstSayHandover === null ? null : { actionId: stream.firstSayHandover.actionId, atMs: stream.firstSayHandover.atMs },
    } }),
  };
}
function resultMetadata(result: CognitiveCycleResult, version2 = false) {
  const o = result.observation, d = o?.diagnostic, usage = d?.context?.tokenUsage;
  const decoded = d?.decisionDecode, trace = d?.decision, claim = result.dayClaim;
  return { kind: result.kind, code: 'code' in result ? result.code : null,
    cycleId: 'cycleId' in result ? result.cycleId : null, option: 'option' in result ? result.option : null,
    ...(version2 && claim ? { dayClaim: { action: claim.action, outcome: claim.outcome, reason: claim.reason,
      lookup: claim.lookup, preLookup: claim.preLookup === null ? null : { event: claim.preLookup.event,
        probability: claim.preLookup.probability, citedRanges: claim.preLookup.citedRanges,
        matchingRanges: claim.preLookup.matchingRanges, longerRanges: claim.preLookup.longerRanges },
      verifiedEvent: claim.confidence?.event ?? null } } : {}),
    commands: result.perception?.commands.map(c => ({ actionId: c.actionId, kind: c.kind, state: c.state })) ?? [],
    observation: o === undefined ? null : { selectedOption: o.selectedOption,
      execution: { status: o.execution.status, option: o.execution.option, delivery: o.execution.delivery },
      callsBefore: o.callsBefore, callsAfter: o.callsAfter, elapsedMonotonicMs: o.elapsedMonotonicMs,
      diagnosticStatus: d?.status ?? null, rawBinding: d?.rawBinding ?? null,
      decisionDecode: decoded === undefined ? null : { stage: decoded.stage, reason: decoded.reason, field: decoded.field },
      decisionTrace: trace == null ? null : { ...(version2 ? {
        policy: trace.selection.selection === 'TOP' ? 'TOP' as const : 'SAMPLED' as const,
        ...(trace.selection.selection === 'TOP' ? { tied: trace.selection.tied } : {}),
        ...(trace.affect === undefined ? {} : { affect: {
          source: trace.affect.source, weightsSha256: trace.affect.weightsSha256, asOfMs: trace.affect.asOfMs,
          ...(trace.affect.networkFormat === undefined ? {} : { networkFormat: trace.affect.networkFormat, predictions: trace.affect.predictions }),
          eventCount: trace.affect.eventCount, quietStreakBefore: trace.affect.quietStreakBefore,
          quietStreakAfter: trace.affect.quietStreakAfter, neutralChoice: trace.affect.neutralChoice,
          ...(trace.affect.activeStreakBefore === undefined ? {} : {
            activeStreakBefore: trace.affect.activeStreakBefore, activeStreakAfter: trace.affect.activeStreakAfter }),
          fallback: trace.affect.fallback === null ? null : {
            reason: trace.affect.fallback.reason, sinceMs: trace.affect.fallback.sinceMs },
          ...(trace.nativeForecast === undefined ? {} : { usePredictedModulation: false as const }),
          modulation: trace.nativeForecast !== undefined ? LIVE_AFFECT_NEUTRAL_MODULATION : { explorationTemperature: trace.modulation.explorationTemperature,
            proactiveThreshold: trace.modulation.proactiveThreshold, restBias: trace.modulation.restBias,
            verbosity: trace.modulation.verbosity, riskAversion: trace.modulation.riskAversion },
        } }),
        ...(trace.nativeForecast === undefined ? {} : { nativeForecast: trace.nativeForecast }),
        ...(trace.acousticChoice === undefined ? {} : { acousticChoice: trace.acousticChoice }),
        ...(trace.actionValue === undefined ? {} : { actionValue: trace.actionValue }),
        ...(trace.actionValueV2 === undefined ? {} : { actionValueV2: {
          source: trace.actionValueV2.source, weightsSha256: trace.actionValueV2.weightsSha256,
          goal: trace.actionValueV2.goal === null ? null : { id: trace.actionValueV2.goal.id,
            revision: trace.actionValueV2.goal.revision, values: [...trace.actionValueV2.goal.values] },
          asOfMs: trace.actionValueV2.asOfMs,
          values: trace.actionValueV2.values === null ? null : {
            task: trace.actionValueV2.values.task === null ? null : optionValues(trace.actionValueV2.values.task),
            physiology: optionValues(trace.actionValueV2.values.physiology),
            ...(trace.actionValueV2.values.continuation === undefined ? {} : { continuation: optionValues(trace.actionValueV2.values.continuation) }),
            combined: optionValues(trace.actionValueV2.values.combined),
          },
          candidates: trace.actionValueV2.candidates.map(candidate => ({ option: candidate.option, act: candidate.act })),
        } }),
      } : {}), mask: optionValues(trace.mask),
        effectiveMask: optionValues(trace.selection.effectiveMask), probabilities: optionValues(trace.selection.probabilities),
        biases: optionValues(trace.selection.biases), temperature: trace.selection.temperature, seed: trace.seed,
        draw: trace.selection.draw, selected: trace.selection.selected?.option ?? null },
      physicalPendingAtHostReturn: d?.physicalPendingAtHostReturn ?? null,
      inputTokenUsage: usage === undefined ? null : { tokenizerId: usage.tokenizerId, inputTokens: usage.inputTokens,
        maxInputTokens: usage.maxInputTokens, requestBytes: usage.requestBytes }, raw: rawMetadata(d?.raw ?? null),
      ...(version2 ? { opportunity: d?.opportunity ?? null, timing: callTimingMetadata(d?.timing) } : {}) } };
}
export type Cp1HostReturnMetadata = ReturnType<typeof resultMetadata>;
const duration = (span: HostMonotonicInterval | null): number | null => span === null ? null : span.endMs - span.startMs;
/** All endpoints use the same passive process clock. The gaps below are an endpoint
 * partition, not an independent proof of timing accuracy. count is inside prepare;
 * child phases are inside continuation and must never be added a second time. */
export function projectCp1Timing(driver: PerceptualDriverTimingV2 | undefined, result: CognitiveCycleResult) {
  const child = result.readContinuation?.result ?? result.thinkContinuation?.result;
  const root = callTimingMetadata(result.observation?.diagnostic?.timing), next = callTimingMetadata(child?.observation?.diagnostic?.timing);
  const readWait = result.continuationTiming?.readWait ?? null;
  const call = (value: CognitiveCallTimingV2 | null) => {
    if (value === null) return null;
    const stream = value.firstClause;
    const sinceRawCall = (at: number | null) => stream?.rawCallAtMs == null || at === null ? null : at - stream.rawCallAtMs;
    return {
      endpoints: value, outerMs: value.returnedAtMs - value.startedAtMs,
      prepareMs: duration(value.prepare), rawMs: duration(value.raw), decodeMs: duration(value.decode), commitMs: duration(value.commit),
      countMs: value.count === null || value.count.length === 0 ? null : value.count.reduce((sum, part) => sum + part.endMs - part.startMs, 0),
      ...(stream === undefined ? {} : { firstClauseFromRawCallMs: {
        post: sinceRawCall(stream.postInvokedAtMs), firstSseContent: sinceRawCall(stream.firstSseContentAtMs),
        selectedSpokenClause: sinceRawCall(stream.selectedSpokenClauseAtMs), firstSayHandover: sinceRawCall(stream.firstSayHandover?.atMs ?? null),
        sseDone: sinceRawCall(stream.sseDoneAtMs), responseEof: sinceRawCall(stream.responseEofAtMs),
      } }),
    };
  };
  const outer = driver === undefined ? null : { startMs: driver.startedAtMs, endMs: driver.returnedAtMs };
  const segments: Array<HostMonotonicInterval & { stage: string }> = [];
  const add = (stage: string, span: HostMonotonicInterval | null) => { if (span !== null) segments.push({ stage, ...span }); };
  add('select', driver?.select ?? null);
  for (const stage of ['prepare', 'raw', 'decode', 'commit'] as const) add(stage, root?.[stage] ?? null);
  add('readWait', readWait);
  add('continuation', next === null ? null : { startMs: next.startedAtMs, endMs: next.returnedAtMs });
  let partition: 'ENDPOINT_PARTITION' | 'INCOMPLETE' | 'INVALID_ORDER' = outer === null || root === null
    || (child !== undefined && next === null) ? 'INCOMPLETE' : 'ENDPOINT_PARTITION';
  const gaps: HostMonotonicInterval[] = [];
  if (partition === 'ENDPOINT_PARTITION' && outer !== null) {
    let at = outer.startMs;
    for (const span of segments) {
      if (!Number.isFinite(span.startMs) || !Number.isFinite(span.endMs) || span.startMs < at || span.endMs < span.startMs || span.endMs > outer.endMs) {
        partition = 'INVALID_ORDER'; break;
      }
      if (span.startMs > at) gaps.push({ startMs: at, endMs: span.startMs });
      at = span.endMs;
    }
    if (partition === 'ENDPOINT_PARTITION' && at < outer.endMs) gaps.push({ startMs: at, endMs: outer.endMs });
    for (const value of [root, next]) if (value?.count) for (const span of value.count) {
      if (value.prepare === null || span.startMs < value.prepare.startMs || span.endMs < span.startMs || span.endMs > value.prepare.endMs)
        partition = 'INVALID_ORDER';
    }
  }
  return { clock: 'PROCESS_MONOTONIC_MS' as const, outer, outerMs: duration(outer), select: driver?.select ?? null,
    selectMs: duration(driver?.select ?? null), root: call(root), readWait, readWaitMs: duration(readWait), continuation: call(next),
    partition, exclusiveSegments: segments, unclassifiedIntervals: partition === 'ENDPOINT_PARTITION' ? gaps : null,
    otherMs: partition === 'ENDPOINT_PARTITION' ? gaps.reduce((sum, span) => sum + span.endMs - span.startMs, 0) : null };
}
type ObservationBase = Readonly<{
  format: 'CP1_LOCAL_OBSERVATION_V1' | 'CP1_LOCAL_OBSERVATION_V2'; processId: string; wallTimeMs: number; monotonicMs: number;
  /** Host boundary time only: neither socket/GPU time nor actual speaker playback. */
  timeBasis: 'LOCAL_HOST_BOUNDARY';
  requestId: string | null;
}>;
function startupMetadata(config: Cp1LocalBindingsConfig, run: RunTicket, priorRun: RunTicket | null, reserved: number,
  http: ReturnType<typeof resolveRawTextHttpConfig>, maxMessageBytes: number, thinkContinuation: 'once' | undefined, version2: boolean,
  decision: Pick<Cp1LocalBindingsConfig['decision'], 'parameters'>, situated: CognitiveSituatedConfig | undefined, session: SessionLimits,
  affect: LoadedCp1Affect | undefined, affectSession: NativePerceptualAffectSession | null, taskFeedback: boolean,
  visual: Cp1VisualMetadata | undefined, decisionWire: Cp1LocalBindingsConfig['decisionWire'], promptLayout: Cp1LocalBindingsConfig['promptLayout'], scene?: VisualSceneConfig,
  semantic?: VisualSemanticConfig, voice?: Readonly<{ config: AffectVoiceConfig; portAvailable: boolean }>, selfContext?: true, speechPreparation?: true, firstReply?: true) {
  return { run: originalRun(run), priorRun: priorRun === null ? null : originalRun(priorRun), mode: config.mode, vaultReserved: reserved,
    ...(session.callBudget === undefined ? {} : { callBudget: session.callBudget }),
    limits: { ...session.limits, vaultConfiguredCalls: session.callBudget === undefined ? session.maxCalls : null,
      ...(session.callBudget === undefined ? {} : { callQuota: 'UNLIMITED' as const, vaultOriginalConfiguredCalls: session.maxCalls }),
      total: session.requestLimits.total, hourly: session.requestLimits.hourly, daily: session.requestLimits.daily,
      timeoutMs: config.timeoutMs, maxInputTokens: config.maxInputTokens, maxMessageBytes,
      maxTokensPerRequest: http.maxTokens, nativeTokenQuota: 'NO_NATIVE_TOKEN_QUOTA' as const },
    model: { repository: STUDENT_TARGET.repo, revision: STUDENT_TARGET.revision, servedModelName: http.model,
      binding: 'EXPECTED_NOT_BACKEND_VERIFIED' as const },
    recipe: http.requestRecipe, responseProfile: http.responseProfile, thinkContinuation: thinkContinuation ?? 'disabled',
    ...(version2 ? { versions: { promptView: config.perception.eyes === undefined ? 'V1' : 'V1b', decisionProtocol: decisionWire === 'latent-speech-v1' ? 'LATENT_SPEECH_V1' : decisionWire === 'first-clause-v1' ? 'FIRST_CLAUSE_V1' : decisionWire === 'compact-v6' ? 'V6' : 'V5',
      edgeContract: config.perception.eyes === undefined ? '0.3' : '0.3+0.4-eyes', sessionProfile: session.profile ?? 'default' } } : {}),
    ...(decisionWire === undefined ? {} : { decisionWire }),
    ...(promptLayout === undefined ? {} : { promptLayout }),
    ...(selfContext === undefined ? {} : { selfContext: 'cognitive-self/1' as const }),
    ...(speechPreparation === undefined ? {} : { speechPreparation: 'speech-preparation/1' as const }),
    ...(firstReply && { firstReplyPreparation: 'first-reply-preparation/1' as const }),
    ...(voice === undefined ? {} : { voiceModulation: { ...voice.config, portAvailable: voice.portAvailable,
      mapping: 'ENGINEERING_N2_VERBOSITY_AND_ONE_MINUS_REST_BIAS', trainedVoiceHead: false,
      unavailable: 'NEUTRAL', refresh: 'ORIGINAL_STATE_TIME' } }),
    ...(decision.parameters.selection === 'top' ? { decisionPolicy: { selection: 'top' as const,
      parametersSha256: createHash('sha256').update(JSON.stringify(decision.parameters)).digest('hex') } } : {}),
    ...(situated === undefined ? {} : { situated: { version: situated.version, channels: situated.channels,
      declarations: { lines: situated.declared.length,
        utf8Bytes: Buffer.byteLength(JSON.stringify(situated.declared), 'utf8'),
        sha256: createHash('sha256').update(JSON.stringify(situated.declared)).digest('hex') } } }),
    ...(affect === undefined ? {} : { affect: { mode: affect.mode, format: affect.weights?.format
      ?? (affect.mode === 'network-n2' ? LIVE_NETWORK_N2_FORMAT : LIVE_NETWORK_FORMAT),
      weightsSha256: affect.weightsSha256, loaded: affect.weights !== null,
      // Literal policy diagnostics, not evidence that a nonzero policy changes any particular choice.
      decisionWeightsAllZero: DECISION_OPTIONS.every(option => decision.parameters.weights[option].every(value => value === 0)),
      decisionParametersSha256: createHash('sha256').update(JSON.stringify(decision.parameters)).digest('hex') } }),
    ...(affectSession === null ? {} : { affectSession }),
    ...(taskFeedback ? { taskFeedbackProfile: TASK_FEEDBACK_PROFILE } : {}),
    ...(visual === undefined ? {} : { visualGlance: visual }),
    ...(scene === undefined ? {} : { visualScene: { version: scene.version, maxAgeMs: scene.maxAgeMs,
      detectorConfigured: scene.detector !== null, configSha256: createHash('sha256').update(JSON.stringify(scene)).digest('hex') } }),
    ...(semantic === undefined ? {} : { visualSemantic: { version: semantic.version, maxAgeMs: semantic.maxAgeMs,
      binding: semantic.binding, configSha256: createHash('sha256').update(JSON.stringify(semantic)).digest('hex') } }),
    ...(session.profile === undefined ? {} : { callBudgetProfile: session.profile }),
    tokenizer: { ...(session.profile === undefined && visual === undefined && session.callBudget === undefined ? {} : { mode: 'PERSISTENT_EXACT_V1' as const }),
      runtime: { python: config.tokenizer.runtime.python, tokenizers: config.tokenizer.runtime.tokenizers,
      jinja2: config.tokenizer.runtime.jinja2, markupsafe: config.tokenizer.runtime.markupsafe },
      assets: TEACHER_TOKENIZER_ASSETS, validation: 'AT_FIRST_UNCACHED_COUNT' as const,
      counterScope: 'ONE_COUNTER_THIS_PROCESS' as const,
      ...(version2 ? { missAttempts: 0, semantics: 'CACHE_MISS_GATE_ATTEMPTS_INCLUDING_REJECTIONS' as const }
        : { distinctCountsUsed: 'NOT_EXPOSED_BY_ORIGINAL_COUNTER' as const }) },
    memory: { source: process.platform === 'win32' ? 'NODE_OS_PHYSICAL_MEMORY' : process.platform === 'linux' ? 'PROC_MEMINFO' : 'UNSUPPORTED_PLATFORM',
      platform: process.platform, minimumAvailableBytes: config.memory.minimumAvailableBytes, maxSampleAgeMs: config.memory.maxSampleAgeMs },
    journal: 'journal/' + PERCEPTUAL_JOURNAL_FILE,
    playbackEvidence: 'ORIGINAL_EDGE_ACTION_NONCE_CLOCK_RECEIPTS_REQUIRED' as const };
}
export type Cp1LocalObservation = ObservationBase & Readonly<{
  opportunity?: PerceptualOpportunityV2 | null;
  timing?: ReturnType<typeof projectCp1Timing> | PerceptualDriverTimingV2 | null;
  counterMissAttempts?: number | null;
}> & (
  Readonly<{ phase: 'START' } & ReturnType<typeof startupMetadata>>
  | Readonly<{ phase: 'BEFORE_SELECT' | 'BEFORE_CONSIDER' | 'SELECTION_BUSY' }>
  | Readonly<{ phase: 'HOST_RETURN'; result: Cp1HostReturnMetadata;
    readContinuation: { status: NonNullable<CognitiveCycleResult['readContinuation']>['status']; result: Cp1HostReturnMetadata | null } | null;
    thinkContinuation: { status: NonNullable<CognitiveCycleResult['thinkContinuation']>['status']; result: Cp1HostReturnMetadata | null } | null }>
  | Readonly<{ phase: 'DRIVER_ERROR'; code: Extract<PerceptualDriverObservation, { phase: 'DRIVER_ERROR' }>['code'] }>
  | Readonly<{ phase: 'CLOSE'; closeError: boolean; physicalSettlement: 'NOT_INFERRED_FROM_CLOSE' }>
  | Readonly<{ phase: 'AFFECT_EVENT'; affect: NativeAffectRecord }>
  | Readonly<{ phase: 'AFFECT_FEATURE'; feature: AffectFeatureJournalEntry }>
  | Readonly<{ phase: 'ACOUSTIC_OBSERVATION'; acoustic: import('./affect-acoustic-input.ts').AcousticObservationRead; contour: AcousticContourRead | null }>
);

export type Cp1PerceptualMemory = Readonly<Pick<PerceptualMemoryFormation, 'form' | 'approve' | 'discard'> & {
  intraday?: PerceptualDayMemory['intraday'];
  intradayPercepts?: PerceptualDayMemory['percepts'];
  withholdIntradayPercept?: PerceptualDayMemory['withholdPercept'];
  dayRecall?: PerceptualDayMemory;
  bind(input: Pick<PerceptualMemoryChoiceInput, 'record' | 'itemRoles'>): PerceptualMemoryChoice;
  bindDialogue(input: Pick<DialogueMemoryChoiceInput, 'records' | 'itemRoles'>): DialogueMemoryChoice;
}>;
export type Cp1LocalBindings = PerceptualDriverBindings & Readonly<{ host: AnchoredPublishedMemoryLiveDeliveryHost; perceptualMemory?: Cp1PerceptualMemory }>;

export function createCp1LocalBindings(config: Cp1LocalBindingsConfig,
  ports: Parameters<PerceptualBindingsFactory>[0]): Cp1LocalBindings {
  if ((config.mode !== 'create' && config.mode !== 'open')
    || (config.authority.mode !== 'create' && config.authority.mode !== 'open')
    || config.disclosure !== 'BOUND_ROUTE' || typeof ports.send !== 'function') refuse('CONFIG');
  if ((config.mode === 'create' && config.run !== null) || (config.mode === 'open' && config.run === null)) refuse('RUN');
  // Capture only data before any runtime, clock, artifact or asynchronous work.
  const auditoryDescriptor = Object.getOwnPropertyDescriptor(config, 'auditoryPreparation');
  if (auditoryDescriptor !== undefined && (!Object.hasOwn(auditoryDescriptor, 'value') || !auditoryDescriptor.enumerable)) refuse('AUDITORY_PREPARATION_CONFIG');
  const auditoryConfig = captureAuditoryPreparationConfig(auditoryDescriptor?.value);
  const sendFirstReply = auditoryConfig?.firstReply ? ports.sendFirstReply : undefined;
  if (auditoryConfig?.firstReply && typeof sendFirstReply !== 'function') refuse('FIRST_REPLY_PREPARATION_PORT');
  const voiceDescriptor = Object.getOwnPropertyDescriptor(config, 'voiceModulation');
  const selfDescriptor = Object.getOwnPropertyDescriptor(config, 'selfContext');
  if (selfDescriptor !== undefined && (!Object.hasOwn(selfDescriptor, 'value') || !selfDescriptor.enumerable || selfDescriptor.value !== true)) refuse('SELF_CONTEXT_CONFIG');
  const selfContext = selfDescriptor === undefined ? undefined : true;
  if (voiceDescriptor !== undefined && (!Object.hasOwn(voiceDescriptor, 'value') || !voiceDescriptor.enumerable)) refuse('VOICE_MODULATION_CONFIG');
  const voiceModulation = captureAffectVoiceConfig(voiceDescriptor?.value);
  if (voiceModulation !== undefined && config.observationVersion !== 'V2') refuse('VOICE_MODULATION_REQUIRES_V2');
  if (ports.sendVoiceModulation !== undefined && typeof ports.sendVoiceModulation !== 'function') refuse('VOICE_MODULATION_PORT');
  const situatedInput = config.situated;
  const situated = situatedInput === undefined ? undefined : captureCognitiveSituatedConfig(situatedInput);
  const session = captureCp1Session(config), callBudgetProfile = session.profile;
  const longSession = callBudgetProfile === 'cp1-30m-120-v1';
  const visualGlance = captureCp1Visual(config.perception);
  const visualScene = captureCp1Scene(config.perception);
  const visualSemantic = captureCp1Semantic(config.perception);
  const orientInput = Object.getOwnPropertyDescriptor(config.perception, 'visualOrient');
  if (orientInput && !Object.hasOwn(orientInput, 'value')) refuse('VISUAL_ORIENT');
  const visualOrient = orientInput?.value === undefined ? undefined : captureVisualOrientConfig(orientInput.value);
  const thinkContinuation = config.thinkContinuation;
  if (thinkContinuation !== undefined && thinkContinuation !== 'once') refuse('THINK_CONTINUATION');
  const wireDescriptor = Object.getOwnPropertyDescriptor(config, 'decisionWire');
  if (wireDescriptor !== undefined && (!Object.hasOwn(wireDescriptor, 'value')
    || !wireDescriptor.enumerable || !['compact-v6', 'first-clause-v1', 'latent-speech-v1'].includes(wireDescriptor.value))) refuse('DECISION_WIRE');
  const decisionWire: Cp1LocalBindingsConfig['decisionWire'] = wireDescriptor?.value;
  if ((decisionWire === 'latent-speech-v1') !== (typeof config.latentSpeech?.generate === 'function')) refuse('LATENT_SPEECH_BINDING');
  const preparationDescriptor = Object.getOwnPropertyDescriptor(config, 'speechPreparation');
  if (preparationDescriptor !== undefined && (!Object.hasOwn(preparationDescriptor, 'value') || !preparationDescriptor.enumerable
    || preparationDescriptor.value !== true)) refuse('SPEECH_PREPARATION_CONFIG');
  const speechPreparation = preparationDescriptor === undefined ? undefined : true;
  if (speechPreparation && (decisionWire !== 'first-clause-v1' || typeof ports.sendSpeechPreparation !== 'function'))
    refuse('SPEECH_PREPARATION_REQUIRES_STREAM_PORT');
  if (ports.sendSpeechPreparation !== undefined && typeof ports.sendSpeechPreparation !== 'function') refuse('SPEECH_PREPARATION_PORT');
  const layoutDescriptor = Object.getOwnPropertyDescriptor(config, 'promptLayout');
  if (layoutDescriptor !== undefined && (!Object.hasOwn(layoutDescriptor, 'value') || !layoutDescriptor.enumerable
    || (layoutDescriptor.value !== undefined && layoutDescriptor.value !== 'stable-prefix'))) refuse('PROMPT_LAYOUT');
  const promptLayout: Cp1LocalBindingsConfig['promptLayout'] = layoutDescriptor?.value;
  const observationVersion = config.observationVersion, version2 = observationVersion === 'V2';
  if (observationVersion !== undefined && !version2) refuse('OBSERVATION_VERSION');
  if (visualGlance !== undefined && (!version2 || config.perception.eyes === undefined || situated === undefined))
    refuse('VISUAL_REQUIRES_EYES_SITUATED_V2');
  if (visualScene !== undefined && (!version2 || config.perception.eyes === undefined)) refuse('VISUAL_SCENE_REQUIRES_EYES_V2');
  if (visualSemantic !== undefined && (!version2 || config.perception.eyes === undefined || visualScene === undefined))
    refuse('VISUAL_SEMANTIC_REQUIRES_SCENE_EYES_V2');
  if (visualOrient !== undefined && (!version2 || config.perception.eyes === undefined || visualGlance === undefined))
    refuse('VISUAL_ORIENT_REQUIRES_EYES_GLANCE_V2');
  const affectFeatures = captureAffectFeaturePerceptionConfig(config.perception.affectFeatures);
  const acousticObservation = config.perception.acousticObservation;
  if (acousticObservation !== undefined && !version2) refuse('OBSERVATION_VERSION');
  if (affectFeatures !== undefined && !version2) refuse('OBSERVATION_VERSION');
  const affectEvents = config.perception?.affectEvents;
  if (affectEvents !== undefined && (!version2 || affectEvents === null || typeof affectEvents !== 'object'
    || Object.keys(affectEvents).join() !== 'mode' || affectEvents.mode !== 'record')) refuse('CONFIG');
  const taskOptIn = config.perception.taskFeedback;
  if (taskOptIn !== undefined && (taskOptIn !== true || !version2)) refuse('TASK_FEEDBACK_CONFIG');
  const affect = captureCp1Affect(config.decision?.affect, version2);
  if (affectFeatures?.mode === 'acoustic') {
    if (affect?.mode !== 'network-n2' || affect.weights === null || affect.usePredictedModulation !== false) refuse('ACOUSTIC_AFFECT_BINDING');
    const binding = bindAcousticNetwork(affect.weights as LiveNetworkN2Weights, affectFeatures.maxAgeMs);
    if (binding.sourceVersions.B12 !== affectFeatures.sourceVersions.B12 || binding.sourceVersions.D6 !== affectFeatures.sourceVersions.D6)
      refuse('ACOUSTIC_AFFECT_BINDING');
  }
  if (visualGlance === undefined && visualScene === undefined && affect?.mode === 'network-n2' && affect.weights !== null
    && 'visualProfile' in affect.weights && affect.weights.visualProfile !== undefined) refuse('VISUAL_AFFECT_BINDING');
  const nativeForecast = config.wakingCoupling?.nativeForecast, acousticHead = config.wakingCoupling?.acousticReadout;
  const expressionDirections = config.wakingCoupling?.expressionDirections;
  if (expressionDirections !== undefined && (expressionDirections !== true || nativeForecast === undefined)) refuse('NATIVE_EXPRESSION_PAIR');
  if (nativeForecast !== undefined && (!version2 || affect?.mode !== 'network-n2' || affect.usePredictedModulation !== false
    || (affect.weights as LiveNetworkN2Weights | null)?.physiologyProfile === undefined)) refuse('NATIVE_FORECAST_PAIR');
  if (acousticHead !== undefined && (acousticObservation === undefined || !version2
    || !Number.isFinite(acousticHead.maxUtility) || acousticHead.maxUtility <= 0 || acousticHead.maxUtility > .2
    || createHash('sha256').update(acousticHead.bytes).digest('hex') !== acousticHead.sha256)) refuse('ACOUSTIC_CHOICE_BINDING');
  const acousticChoice = acousticHead === undefined ? undefined : createAcousticChoiceModulator(acousticHead.bytes, acousticHead.maxUtility, processClock);
  const taskFeedback = taskOptIn === true || (affect?.mode === 'network-n2' && affect.weights !== null
    && 'taskFeedbackProfile' in affect.weights && affect.weights.taskFeedbackProfile === TASK_FEEDBACK_PROFILE);
  const cognition = captureCp1Cognition(config.cognition);
  if (affectFeatures?.mode === 'acoustic' && (cognition?.actionValue !== undefined || cognition?.actionValueV2 !== undefined))
    refuse('ACOUSTIC_DECISION_VALUE');
  const interoception = config.perception.interoception === undefined ? undefined : captureEdgeBodySummaryConfig(config.perception.interoception);
  const bodyConfig = config.body === undefined ? undefined : structuredClone(config.body);
  if (bodyConfig !== undefined && interoception === undefined) refuse('BODY_CONFIG');
  const sleepConfig = config.sleep;
  const prepareSleep = sleepConfig?.prepare?.bind(sleepConfig);
  if (sleepConfig !== undefined && sleepConfig.v2 === undefined && prepareSleep === undefined) refuse('SLEEP_PREPARE');
  if (sleepConfig?.lightMemoryRoles !== undefined && typeof sleepConfig.lightMemoryRoles !== 'function') refuse('SLEEP_MEMORY_CONFIG');
  const lightMemoryRoles = sleepConfig?.lightMemoryRoles?.bind(sleepConfig);
  if (sleepConfig !== undefined && bodyConfig === undefined) refuse('SLEEP_REQUIRES_BODY');
  const memoryConfig = config.perceptualMemory, disclosure = config.disclosure;
  const bindTraceProducer = memoryConfig?.bindTraceProducer?.bind(memoryConfig);
  const traceProducer = bindTraceProducer ? { bindTraceProducer } : {};
  const memoryPermissions = memoryConfig === undefined ? undefined : Object.freeze(structuredClone(memoryConfig.permissions));
  let intradayJournal: import('./perceptual-cycle.ts').IntradayJournal;
  let intraday: import('./perceptual-day-memory.ts').NativeIntraday | null = null;
  const retention = memoryConfig?.retainIntradayPercept;
  if (retention !== undefined && (typeof retention !== 'function' || !memoryPermissions?.recall || !memoryPermissions.transientRawText))
    refuse('INTRADAY_RETENTION_CONFIG');
  const dayDescriptor = memoryConfig === undefined ? undefined : Object.getOwnPropertyDescriptor(memoryConfig, 'dayRecall');
  if (dayDescriptor && (!Object.hasOwn(dayDescriptor, 'value') || !dayDescriptor.enumerable || memoryPermissions?.recall !== true)) refuse('DAY_RECALL_CONFIG');
  const dayConfig = dayDescriptor === undefined ? undefined : fields(dayDescriptor.value, [], ['authorizeOriginal', 'claimLookupBudget']);
  if (dayConfig?.authorizeOriginal !== undefined && (typeof dayConfig.authorizeOriginal !== 'function'
    || memoryPermissions?.transientRawText !== true)) refuse('DAY_ORIGINAL_CONFIG');
  const claimLookupBudget = dayConfig?.claimLookupBudget;
  if (claimLookupBudget !== undefined && claimLookupBudget !== 0 && claimLookupBudget !== 1) refuse('DAY_CLAIM_BUDGET');
  const authorizeOriginal = dayConfig?.authorizeOriginal as DayRecallConfig['authorizeOriginal'];
  if (lightMemoryRoles !== undefined && !memoryPermissions?.recall) refuse('SLEEP_MEMORY_RECALL_REQUIRED');
  const priorRun = config.mode === 'open' ? structuredClone(config.run) : null;
  if (priorRun !== null) {
    // No implicit downgrade from an activated artifact or recovery of its old owner.
    if (priorRun.artifactId !== null) refuse('BASE_RUN_REQUIRED');
    if (!Number.isSafeInteger(priorRun.runtimeEpoch) || priorRun.runtimeEpoch < 0) refuse('RUN_EPOCH');
  }
  positive(config.timeoutMs, 300_000); positive(config.maxInputTokens, 1_048_576);
  if (config.expectedModel?.repository !== STUDENT_TARGET.repo
    || config.expectedModel?.revision !== STUDENT_TARGET.revision) refuse('MODEL_IDENTITY');
  const http = resolveRawTextHttpConfig(config.http);
  if (http.requestRecipe === undefined) refuse('MODEL_RECIPE');
  if (auditoryConfig !== undefined && (auditoryConfig.endpoint !== http.endpoint || auditoryConfig.model !== http.model
    || decisionWire !== 'first-clause-v1' || auditoryConfig.visual !== (visualGlance !== undefined))) refuse('AUDITORY_PREPARATION_TARGET');
  if (auditoryConfig?.functionalFloor && sleepConfig === undefined) refuse('AUDITORY_FUNCTIONAL_FLOOR_STATE');
  if (auditoryConfig?.statePrefix && (promptLayout !== 'stable-prefix' || sleepConfig === undefined)) refuse('AUDITORY_PREPARATION_STATE_PREFIX');
  if (!isAbsolute(config.tokenizer.pythonPath) || !isAbsolute(config.tokenizer.assetRoot)) refuse('TOKENIZER_PATH');
  if (visualGlance !== undefined && http.imageInputProfile !== RAW_IMAGE_INPUT_PROFILE) refuse('VISUAL_HTTP_PROFILE');
  const visualTokenizer = visualGlance === undefined ? undefined
    : fields(config.tokenizer, ['pythonPath', 'assetRoot', 'runtime', 'imageTokenization']);
  if (visualGlance === undefined && Object.hasOwn(config.tokenizer, 'imageTokenization')) refuse('VISUAL_CONFIG');
  const tokenizer: TokenizerConfig = structuredClone(visualTokenizer === undefined ? config.tokenizer : {
    pythonPath: visualTokenizer.pythonPath, assetRoot: visualTokenizer.assetRoot, runtime: visualTokenizer.runtime,
  }) as TokenizerConfig;
  const decision = structuredClone(config.decision);
  const limits = session.requestLimits;
  // Vision and explicit unlimited counting need the resident counter independently
  // of the original vault binding. Persisted reserved calls are never replenished.
  const residentCounter = longSession || visualGlance !== undefined || session.callBudget !== undefined ? createPersistentExactCounter(tokenizer, http.requestRecipe.thinking,
    { maxMissAttempts: session.limits.counterDistinctCounts, ...(visualTokenizer === undefined ? {}
      : { imageTokenization: visualTokenizer.imageTokenization as ImageTokenizationOptions }) }) : undefined;
  const countMessages = residentCounter?.countMessages ?? createExactCounter(tokenizer, http.requestRecipe.thinking);
  let visualMetadata: Cp1VisualMetadata | undefined;
  if (visualGlance !== undefined) {
    const binding = readExactImageTokenization(countMessages), endpoint = new URL(http.endpoint);
    if (binding === null || endpoint.pathname !== '/v1/chat/completions'
      || binding.endpoint !== new URL('/tokenize', endpoint).href || binding.model !== http.model
      || binding.maxModelLen !== 16384 || binding.thinking !== http.requestRecipe.thinking) refuse('VISUAL_TOKENIZER_BINDING');
    visualMetadata = Object.freeze({ ...visualGlance, imageInputProfile: RAW_IMAGE_INPUT_PROFILE,
      tokenization: Object.freeze({ maxModelLen: binding.maxModelLen, thinking: binding.thinking, sameService: true as const,
        bindingSha256: createHash('sha256').update(JSON.stringify(binding)).digest('hex') }) });
  }
  const counterMissAttempts = residentCounter === undefined
    ? () => readExactCounterMissAttempts(countMessages) : () => residentCounter.missAttempts();
  const raw = createRawTextHttpPortWithDiagnostics(http, config.apiKey === undefined ? {} : { apiKey: config.apiKey });
  const memory = createLocalMemoryAdmission(config.memory);
  const directory = runtimeDirectory(config.runDirectory), journalDirectory = join(directory, 'journal');
  if (!isAbsolute(config.authority.directory)) refuse('AUTHORITY_DIRECTORY');
  const authorityDirectory = config.authority.mode === 'open' ? runtimeDirectory(config.authority.directory)
    : join(runtimeDirectory(dirname(resolve(config.authority.directory))), basename(config.authority.directory));
  if (authorityDirectory.toLowerCase().includes('onedrive')) refuse('AUTHORITY_DIRECTORY');
  // Authority cannot be rolled back by replacing the complete run directory.
  disjoint(directory, authorityDirectory);
  const anchorDirectory = cp1PerceptualAnchorDirectory(config);
  disjoint(directory, anchorDirectory);
  disjoint(authorityDirectory, anchorDirectory);
  if (config.mode === 'create') {
    if (existsSync(join(directory, 'vault')) || existsSync(journalDirectory)) refuse('CREATE_TARGET_EXISTS');
  } else {
    runtimeDirectory(journalDirectory);
    const journalFile = join(journalDirectory, PERCEPTUAL_JOURNAL_FILE);
    if (!existsSync(journalFile) || !lstatSync(journalFile).isFile() || lstatSync(journalFile).isSymbolicLink()) refuse('JOURNAL_MISSING');
  }
  const processId = randomUUID(), observationPath = join(directory, 'cp1-observations-' + processId + '.ndjson');
  writeFileSync(observationPath, '', { flag: 'wx', mode: 0o600 });
  let incomplete = false;
  function incompleteLog(): void {
    if (incomplete) return;
    incomplete = true;
    try { process.stderr.write('CP1_OBSERVATIONS_INCOMPLETE\n'); } catch { /* No control/retry consequence. */ }
  }
  function log(phase: Cp1LocalObservation['phase'], requestId: string | null, fields: object): void {
    if (incomplete) return;
    try {
      const base: ObservationBase = { format: version2 ? 'CP1_LOCAL_OBSERVATION_V2' : 'CP1_LOCAL_OBSERVATION_V1', processId,
        wallTimeMs: systemWall(), monotonicMs: processClock(), timeBasis: 'LOCAL_HOST_BOUNDARY', requestId };
      appendFileSync(observationPath, JSON.stringify({ ...base, phase, ...fields }) + '\n', { encoding: 'utf8' });
    } catch { incompleteLog(); }
  }
  let authority: LocalSqliteAuthority | undefined, vault: AnchoredVault | undefined;
  let perception: PerceptualCycle | undefined, service: ChatHttpService | undefined;
  let host: AnchoredPublishedMemoryLiveDeliveryHost | undefined, closed = false;
  let memoryFormation: PerceptualMemoryFormation | undefined;
  let auditory: ReturnType<typeof createAuditoryPreparation> | undefined;
  let subjectSleep: SubjectSleep | undefined;
  const activity = sleepConfig?.v2 === undefined ? null : createCoreActivityObservation(processClock());
  const contour = acousticObservation === undefined ? undefined : createAcousticContourReadout();
  const sleepActive = () => { const view = subjectSleep?.snapshot();
    return view !== undefined && (view.v2 === undefined ? view.night !== null : view.v2.episode !== null); };
  let episode = 0, subjectWasAsleep = false, awakeSinceMs = 0;
  const captureWaking = (): WakingLink | null => {
    if (!perception || closed || sleepActive()) return null;
    const link = captureNativeWakingLink(perception.port);
    if (!link) return null;
    const captured = episode;
    return Object.freeze({ sinceMs: Math.max(link.sinceMs, awakeSinceMs), generation: link.generation,
      current: () => !closed && captured === episode && !sleepActive() && link.current() });
  };
  const publishPhysiology = () => {
    if (nativeForecast !== undefined || acousticChoice !== undefined || auditoryConfig?.statePrefix || auditoryConfig?.functionalFloor) {
      const asleep = sleepActive();
      if (subjectWasAsleep !== asleep) {
        subjectWasAsleep = asleep; episode++;
        if (!asleep) awakeSinceMs = processClock();
        acousticChoice?.clear();
      }
    }
    const view = subjectSleep?.snapshot();
    if (contour && view) contour.setSleeping(view.v2 === undefined ? view.night !== null : view.v2.episode !== null, processClock());
    const p = view?.physiology.v2?.p16;
    if (p !== undefined) perception?.observePhysiology?.(p);
  };
  let closeResult: Promise<void> | undefined;
  function close(): void | Promise<void> {
    if (closed) return closeResult;
    closed = true;
    try { auditory?.close(); } catch { /* Optional preparation never blocks original resource settlement. */ }
    subjectSleep?.close();
    if (sleepActive()) {
      // Stop opportunities immediately, but retain this owner until its original Night
      // settlement permits wake. The legacy no-sleep close path remains immediate.
      closeResult = new Promise<void>((resolve, reject) => {
        const timer = setInterval(() => {
          try {
            subjectSleep!.tick();
            if (sleepActive() || subjectSleep!.snapshot().pending) return;
            clearInterval(timer); Promise.resolve(closeResources()).then(resolve, reject);
          } catch (error) { clearInterval(timer); reject(error); }
        }, subjectSleep!.intervalMs);
        timer.unref();
      });
      return closeResult;
    }
    return closeResources();
  }
  function closeResources(): void | Promise<void> {
    // Original Host close aborts logically. It does not prove/release physical Raw settlement.
    let failed = false;
    for (const stop of [() => host?.close(), () => memoryFormation?.close(), () => perception?.close(), () => service?.owner.close(),
      () => memory.close(), () => vault?.close(), () => authority?.close()]) {
      try { stop(); } catch { failed = true; }
    }
    const finish = () => {
      log('CLOSE', null, { closeError: failed, physicalSettlement: 'NOT_INFERRED_FROM_CLOSE' });
      if (failed) refuse('CLOSE_FAILED');
    };
    if (residentCounter === undefined) return finish();
    closeResult = residentCounter.close().catch(() => { failed = true; }).then(finish);
    return closeResult;
  }
  try {
    const a: AuthorityConfig = { directory: authorityDirectory, authorityId: config.authority.authorityId,
      custodyDomain: config.authority.custodyDomain,
      ...(config.authority.writeLimitBytes === undefined ? {} : { writeLimitBytes: config.authority.writeLimitBytes }) };
    authority = config.authority.mode === 'create' ? LocalSqliteAuthority.create(a) : LocalSqliteAuthority.open(a);
    const v: AnchoredConfig = { directory: join(directory, 'vault'), authority, vaultId: config.vault.vaultId,
      identity: config.vault.identity, storageDomain: config.vault.storageDomain, keys: config.vault.keys,
      ...(config.vault.schemaVersion === undefined ? {} : { schemaVersion: config.vault.schemaVersion }),
      ...(config.vault.storageProfile === undefined ? {} : { storageProfile: config.vault.storageProfile }),
      ...(callBudgetProfile === undefined ? {} : { callBudgetProfile }),
      ...(session.callBudget === undefined ? {} : { callBudget: session.callBudget }) };
    vault = config.mode === 'create' ? AnchoredVault.create(v, session.maxCalls) : AnchoredVault.open(v, session.maxCalls);
    const store = vault.store, identity = structuredClone(config.identity);
    let scope = priorRun === null ? store.ensureScope(identity) : store.scope(priorRun.id);
    for (const key of ['tenantId', 'subjectId', 'personaId', 'relationshipId'] as const)
      if (scope[key] !== identity[key]) refuse('RUN_IDENTITY');
    if (priorRun !== null) {
      if (scope.id !== priorRun.id || scope.generation !== priorRun.generation
        || scope.consentRevision !== priorRun.consentRevision) refuse('RUN_SCOPE');
      // Native Store boot advanced this epoch; never present the historical ticket
      // as current or resurrect any old selection, session, pending action or model.
      if (priorRun.runtimeEpoch >= scope.runtimeEpoch) refuse('RUN_EPOCH');
    }
    // Explicit sleep assembly installs the caller's admitted learning owners.
    // Its consent is recorded by the existing Store before a fresh run is created.
    if (prepareSleep !== undefined) scope = store.setLearningConsent(scope, true);
    let run = store.beginRun(scope, null);
    store.validateRun(run);
    if (config.mode === 'create') mkdirSync(journalDirectory, { mode: 0o700 });
    try { mkdirSync(anchorDirectory, { mode: 0o700 }); } catch (error) {
      if ((error as NodeJS.ErrnoException).code !== 'EEXIST') throw error;
    }
    perception = createPerceptualCycle({ instanceDirectory: journalDirectory, anchorDirectory, journalId: config.perception.journalId,
      ...(ports.committedLook && { committedLook: ports.committedLook }),
      ...(retention === undefined ? {} : {retainIntradayPercept: retention}),
      ...(memoryPermissions?.recall ? { intradayScope: () => JSON.stringify([run.id, run.generation, run.consentRevision]),
        bindIntradayJournal: journal => { intradayJournal = journal; },
        ...(memoryPermissions.transientRawText ? {captureIntradayPercepts:true as const} : {}) } : {}),
      body: config.perception.body, send: ports.send, ...(version2 ? { observationVersion: 'V2' as const } : {}),
      ...(auditoryConfig?.functionalFloor && { functionalFloor: true as const,
        finishListeningScope: id => auditory?.finishListeningScope?.(id) }),
      ...(speechPreparation ? { speechPreparation: true as const, sendSpeechPreparation: ports.sendSpeechPreparation! } : {}),
      ...(sendFirstReply && { bindFirstReply: (requestId, command) => auditory?.bindFirstReply?.(requestId, command) }),
      ...(voiceModulation === undefined ? {} : { voiceModulation, ...(ports.sendVoiceModulation === undefined ? {} : { sendVoiceModulation: ports.sendVoiceModulation }) }),
      ...(config.perception.eyes === undefined ? {} : { eyes: config.perception.eyes }),
      ...(visualGlance === undefined ? {} : { visualGlance }),
      ...(visualScene === undefined ? {} : { visualScene }),
      ...(visualSemantic === undefined ? {} : { visualSemantic }),
      ...(visualOrient === undefined ? {} : { visualOrient }),
      ...(interoception === undefined ? {} : { interoception }),
      ...(affectFeatures === undefined ? {} : { affectFeatures }),
      ...(acousticChoice === undefined ? {} : { acousticChoiceInput: { wake: captureWaking, clear: acousticChoice.clear } }),
      ...(acousticObservation === undefined ? {} : { acousticObservation, acousticObservationSink(read, bodySleeping, bodyWakeMs) {
        try {
          contour!.setSleeping(sleepActive(), processClock());
          const prosody = bodySleeping ? null : contour!.read(read, bodyWakeMs);
          if (acousticChoice !== undefined) {
            const wake = captureWaking();
            if (wake === null || bodySleeping) acousticChoice.clear();
            else acousticChoice.observe(read, prosody, wake.current);
          }
          log('ACOUSTIC_OBSERVATION', null, { acoustic: read, contour: prosody });
        } catch { incompleteLog(); }
      } }),
      ...(taskFeedback ? { taskFeedback: true as const } : {}),
      ...(config.perception.ambient === undefined ? {} : { ambient: config.perception.ambient }),
      ...(sleepConfig?.v2 !== undefined && affect?.mode === 'network-n2'
        && (affect.weights as LiveNetworkN2Weights | null)?.physiologyProfile !== undefined ? { physiology: true as const } : {}),
      ...(affect === undefined ? {} : { affectNetwork: affect.mode === 'network-n2' ? 'n2' as const : true as const }),
      ...(affectEvents === undefined ? {} : { affectEventSink(facts) {
        try {
          for (const fact of facts) log('AFFECT_EVENT', fact.requestId, { affect: recordNativeAffectFact(fact) });
        } catch { incompleteLog(); }
      }, affectFeatureSink(entries) {
        try {
          for (const feature of entries) log('AFFECT_FEATURE', null, { feature });
        } catch { incompleteLog(); }
      } }) });
    if (memoryConfig !== undefined) memoryFormation = createPerceptualMemoryFormation({
      cycle: perception, store, run, ...traceProducer, formation: memoryConfig.formation, permissions: memoryPermissions!,
    });
    service = createChatHttpService({ publicOrigin: config.contact.publicOrigin,
      sender: config.contact.sender, channel: config.contact.channel });
    const worker = createAnchoredLiveChoiceWorker({ vault, raw: raw.port, memory, limits });
    const nativeBody = perception.bodyState?.();
    const body = bodyConfig === undefined ? undefined : assembleCp1Body(nativeBody!, config.perception.body.body_id, bodyConfig);
    let memoryChoice: PerceptualMemoryChoice | DialogueMemoryChoice | undefined;
    let lightToBind: Readonly<{ night: NightConsolidation; run: RunTicket }> | undefined;
    if (sleepConfig !== undefined) {
      const { v2: configuredSleepV2, ...sleepBase } = sleepConfig;
      subjectSleep = createSubjectSleep({ ...sleepBase, clock: processClock,
      ...(sleepConfig.v2 === undefined ? {} : { v2: {
        ownerEpoch: randomUUID(), clockDomain: 'CORE_MONOTONIC_MS:' + processId,
        host: { enterNormalSleep: () => host!.enterNormalSleep(), wakeFromSleep: () => host!.wakeFromSleep(),
          isPhysicallySettled: () => { const s = host?.snapshot();
            return s !== undefined && (s.state === 'AWAY' || s.state === 'PARTICIPATING')
              && !s.logicalPending && !s.actualPending && perception?.physicalPending() === false; } },
        observe: sleepConfig.v2.observe ?? (interval => {
          const s = host?.snapshot(), unknown = s === undefined || s.actualPending && !activity!.active()
            || perception?.physicalPending() === true || subjectSleep?.snapshot().night !== null && subjectSleep?.snapshot().night !== undefined;
          return { ...interval, activityDuty: activity!.read(interval.fromMs, interval.toMs, unknown), light: null };
        }),
      } }),
      bodyMode: () => host?.snapshot().bodyMode,
      prepare(plan, requestId) {
        if (closed || host === undefined) refuse('SLEEP_CLOSED');
        if (prepareSleep === undefined) return Object.freeze({ kind: 'NO_LEARNING_MATERIAL' as const });
        const prepared = prepareSleep(Object.freeze({ vault: vault!, run, host, perception: perception! }), plan, requestId);
        if ('kind' in prepared) return prepared;
        const night = 'mode' in prepared.bindings && prepared.bindings.mode === 'LIGHT_ONLY'
          ? createNightConsolidation({ ...prepared.bindings, run, host })
          : createNightConsolidation({ ...prepared.bindings, run, host, trustedHostFactory: successorHost });
        if (lightMemoryRoles !== undefined) lightToBind = Object.freeze({ night, run });
        return { input: prepared.input, night };
      } });
    }
    if (subjectSleep !== undefined) activity?.align(subjectSleep.snapshot().physiology.atMs);
    function buildAuditory() {
      return auditoryConfig === undefined ? undefined : createAuditoryPreparation(auditoryConfig, {
        port: perception!.port, busy: () => closed || host === undefined || host.snapshot().actualPending || sleepActive(),
        ...(sendFirstReply && { sendFirstReply }),
        ...(auditoryConfig.statePrefix || auditoryConfig.functionalFloor ? { stateSource: { read: () => subjectSleep!.commitments.physiology!(),
          wake: captureWaking, situated: situated !== undefined } } : {}),
        readState: () => {
          // One pure view of the original physiological owner; no tick or new perception capture.
          const view = subjectSleep?.snapshot().physiology;
          if (view === undefined) return null;
          const p16 = view.v2?.p16;
          return Object.freeze({ sleepPressure: view.pressure,
            activityFatigue: p16?.known[1] === true ? p16.values[1]! : null,
            sleeping: view.v2 === undefined ? view.phase !== 'AWAKE' : view.v2.state !== 'AWAKE',
            asOfMs: view.atMs, attention: null, arousal: null });
        },
      });
    }
    auditory = buildAuditory();
    const cognitive: CognitiveCycleSetupConfig = {
      context: { strategy: 'structured', maxInputTokens: config.maxInputTokens, maxMessageBytes: cognitiveMessageByteLimit(http),
        tokenizerId: 'official-' + STUDENT_TARGET.revision, countMessages,
        ...(promptLayout === undefined ? {} : { promptLayout }) },
      ...(cognition?.selfFactory === undefined ? createNativeCognitiveSelf({ vault, run, identity, choices: [] })
        : { selfFactory: cognition.selfFactory }),
      decision: { parameters: decision.parameters, seed: decision.seed,
        read: () => ({ modulation: decision.modulation, initiative: decision.initiative }),
        ...(acousticChoice === undefined ? {} : { acousticChoice: { read: acousticChoice.read } }),
        ...(affect === undefined ? {} : { affect: affect.mode === 'network-n2' ? { mode: 'network-n2' as const, weights: affect.weights as LiveNetworkN2Weights | null,
            ...(nativeForecast === undefined ? {} : { nativeForecast: { weights: nativeForecast, wake: captureWaking,
              ...(expressionDirections ? { expressionDirections } : {}) } }),
            ...(affect.usePredictedModulation === undefined ? {} : { usePredictedModulation: false as const }) }
          : { mode: 'network' as const, weights: affect.weights as LiveNetworkWeights | null } }) },
      ...(memoryPermissions?.recall ? {intraday:() => intraday} : {}),
      perception: perception.port, diagnostics: { maxBytes: EVAL_LIMITS.diagnosticBytes, ...(version2 ? { version: 'V2' as const } : {}) },
      ...(thinkContinuation === undefined ? {} : { thinkContinuation }),
      ...(selfContext === undefined ? {} : { selfContext: true as const }),
      ...(auditoryConfig === undefined ? {} : { responsePreparation: {
        ...(auditoryConfig.statePrefix ? { statePrefix: true as const } : {}),
        ...(auditoryConfig.functionalFloor ? { readListeningStance: (id, snapshot, state) => auditory?.readListeningStance?.(id, snapshot, state) ?? null } : {}),
        select: input => auditory?.select(input) ?? null } }),
      ...(decisionWire === undefined ? {} : { decisionWire }),
      ...(config.latentSpeech === undefined ? {} : { latentSpeech: config.latentSpeech }),
      ...(visualGlance === undefined ? {} : { visualGlance: true as const }),
      ...(body === undefined ? {} : { bodyControl: body.cognitive }),
      ...(subjectSleep === undefined ? {} : { commitments: subjectSleep.commitments }),
      ...(situated === undefined ? {} : { situated }),
      ...(cognition?.memoryFeeling === undefined ? {} : { memoryFeeling: cognition.memoryFeeling }),
      ...(cognition?.metacognition === undefined ? {} : { metacognition: cognition.metacognition }),
      ...(cognition?.actionValue === undefined ? {} : { actionValue: cognition.actionValue }),
      ...(cognition?.actionValueV2 === undefined ? {} : { actionValueV2: cognition.actionValueV2 }),
      ...(memoryConfig === undefined || !memoryPermissions!.recall ? {} : { recall: memoryConfig.recall }),
    };
    const boundCognitive = bindCognitiveCycleHttpBudget(cognitive, http);
    function makeHost(nextRun: RunTicket, handoff?: BodyRunHandoff) {
      const { initialState: _initial, handoff: _priorHandoff, ...continuingBody } = body?.cognitive ?? {};
      const { self: _oldSelf, selfFactory: _oldFactory, ...sameCognitive } = boundCognitive;
      const nextCognitive: CognitiveCycleSetupConfig = handoff === undefined ? boundCognitive : { ...sameCognitive,
        ...(cognition?.selfFactory === undefined ? createNativeCognitiveSelf({ vault: vault!, run: nextRun, identity, choices: [] })
          : { selfFactory: cognition.selfFactory }),
        bodyControl: { ...continuingBody, handoff } as NonNullable<CognitiveCycleSetupConfig['bodyControl']> };
      return createAnchoredPublishedMemoryLiveDeliveryHost({ worker, run: nextRun, identity, service: service!,
        ...(body === undefined ? {} : { bodyChoice: body.bodyChoice }),
        route: { lease: config.contact.routeLease, senderId: config.contact.sender.id, channelId: config.contact.channel.id,
          decide: true, takeInput: true, express: true },
        contextGrant: { purpose: 'PUBLISHED_MEMORY_FOR_EXPLICIT_LIVE_CHOICE', refs: [], read: true, choiceUse: true,
          disclosure: config.disclosure }, timeoutMs: config.timeoutMs, cognitiveCycle: nextCognitive });
    }
    function successorHost(input: Readonly<{run: RunTicket; handoff: BodyRunHandoff}>) {
      // Closing blocks new plans, but cannot undo an already committed activation.
      // Only this original Night's confirmed successor may finish its handoff.
      if (closed && subjectSleep?.snapshot().night?.activation !== 'CONFIRMED') refuse('SLEEP_CLOSED');
      const previousService = service!;
      const nextService = createChatHttpService({ publicOrigin: config.contact.publicOrigin,
        sender: config.contact.sender, channel: config.contact.channel });
      service = nextService;
      let next: AnchoredPublishedMemoryLiveDeliveryHost;
      try { next = makeHost(input.run, input.handoff); }
      catch (error) { service = previousService; nextService.owner.close(); throw error; }
      try {
        // Construction is pure and precedes publishing the successor owner/run.
        const nextAuditory = buildAuditory();
        const formed = memoryConfig === undefined ? undefined : createPerceptualMemoryFormation({ cycle: perception!, store,
          run: input.run, ...traceProducer, formation: memoryConfig.formation, permissions: memoryPermissions! });
        memoryFormation?.close(); memoryFormation = formed; memoryChoice = undefined; lightToBind = undefined;
        const previousAuditory = auditory;
        run = input.run; host = next; auditory = nextAuditory;
        try { previousAuditory?.close(); } catch { /* The old draft owner cannot undo confirmed activation. */ }
        previousService.owner.close(); return next;
      } catch (error) { next.close(); nextService.owner.close(); service = previousService; throw error; }
    }
    host = makeHost(run);
    log('START', null, startupMetadata(config, run, priorRun, vault.reserved, http, boundCognitive.context.maxMessageBytes, thinkContinuation, version2,
      boundCognitive.decision, situated, session, affect,
      affect === undefined && affectEvents === undefined && !taskFeedback ? null : readNativePerceptualAffectSession(perception.port), taskFeedback, visualMetadata, decisionWire, promptLayout, visualScene, visualSemantic,
      voiceModulation === undefined ? undefined : { config: voiceModulation, portAvailable: ports.sendVoiceModulation !== undefined }, selfContext, speechPreparation, auditoryConfig?.firstReply));

    function bindDialogue(input: Pick<DialogueMemoryChoiceInput, 'records' | 'itemRoles'>): DialogueMemoryChoice {
      if (closed) refuse('PERCEPTUAL_MEMORY_CLOSED');
      if (!memoryPermissions?.recall) refuse('PERCEPTUAL_MEMORY_PERMISSION');
      const selected = fields(input, ['records', 'itemRoles']);
      const bound = bindDialogueMemoryChoice({ store, run, host: host!, disclosure,
        records: selected.records as DialogueMemoryChoiceInput['records'], itemRoles: selected.itemRoles as DialogueMemoryChoiceInput['itemRoles'] });
      memoryChoice = bound; return bound;
    }
    function bindCompletedLight(): void {
      if (lightToBind === undefined) return;
      const completed = lightToBind, observed = completed.night.status();
      if (observed.automatic?.phase !== 'DONE') return;
      // Consume this original result once, before any trusted callback. Never re-adopt
      // an old Night, retry a failed binding, or replace the grant on each later select.
      lightToBind = undefined;
      if (closed || observed.automatic.finishKind !== 'KEPT_CURRENT' || observed.wake?.kind !== 'AWAKE'
        || observed.outcome === 'CANCELLED' || observed.outcome === 'FAILED' || observed.automatic.light === null) return;
      // KEEP_CURRENT closes activation via requestCancel even on a successful Night;
      // the original terminal outcome, not that cleanup flag, distinguishes interruption.
      const records = observed.automatic.light.records;
      if (records === undefined) refuse('SLEEP_MEMORY_RECORDS_REQUIRED');
      const receipt = MemoryStore.prototype.readDialogueMemoryReceipt.call(store, completed.run, records);
      if (receipt === null || receipt.currentStatus !== 'active') refuse('SLEEP_MEMORY_SOURCE_UNAVAILABLE');
      const itemRoles = list(copyJson(lightMemoryRoles!(receipt)), 4) as unknown as DialogueMemoryChoiceInput['itemRoles'];
      // A trusted role policy can run arbitrary local code. Its return is not a proof
      // that the original run/source remains current; the binder rechecks the full receipt.
      MemoryStore.prototype.validateRun.call(store, completed.run);
      if (itemRoles.length !== 0) bindDialogue({ records, itemRoles });
    }
    function bind(input: Pick<PerceptualMemoryChoiceInput, 'record' | 'itemRoles'>) {
      if (closed) refuse('PERCEPTUAL_MEMORY_CLOSED');
      if (!memoryPermissions!.recall) refuse('PERCEPTUAL_MEMORY_PERMISSION');
      const selected = fields(input, ['record', 'itemRoles']);
      const bound = bindPerceptualMemoryChoice({ store, run, host: host!, disclosure,
        record: selected.record as PerceptualMemoryChoiceInput['record'],
        itemRoles: selected.itemRoles as PerceptualMemoryChoiceInput['itemRoles'] });
      memoryChoice = bound; return bound;
    }
    const dayRecall = !memoryPermissions?.recall ? undefined : createPerceptualDayMemory({ store, cycle: perception, journal:intradayJournal!, bindIntraday: buffer => { intraday = buffer; }, authorizeOriginal, allowWithhold: memoryPermissions.invalidate,
      ...(claimLookupBudget === undefined ? {} : { claimLookupBudget }),
      currentRun() { if (closed) refuse('PERCEPTUAL_MEMORY_CLOSED'); return run; },
      currentChoice: () => memoryChoice,
      bindEpisodes(items) {
        if (closed || !memoryPermissions?.recall) refuse('PERCEPTUAL_MEMORY_PERMISSION');
        const bound = bindEpisodeMemoryChoice({ store, run, host: host!, disclosure }, items);
        memoryChoice = bound; return bound;
      },
      bind(trace, itemId, role) {
        const itemRoles = [{ itemId, role }];
        return trace.version === 1 ? bind({ record: trace.source, itemRoles }) : bindDialogue({ records: trace.sources, itemRoles });
      } });
    const perceptualMemory: Cp1PerceptualMemory | undefined = memoryFormation === undefined ? undefined : Object.freeze({
      form: input => memoryFormation!.form(input), approve: input => memoryFormation!.approve(input), discard: input => memoryFormation!.discard(input),
      bind, bindDialogue, ...(dayRecall === undefined ? {} : { intraday: dayRecall.intraday, intradayPercepts: dayRecall.percepts }),
      ...(dayRecall === undefined || !memoryPermissions?.invalidate ? {} : {withholdIntradayPercept: dayRecall.withholdPercept}),
      ...(dayRecall === undefined || dayConfig === undefined ? {} : { dayRecall }),
    });
    return Object.freeze({ perception, get host() { return host!; },
      ...(auditoryConfig === undefined ? {} : { get auditoryPreparation() { return auditory!; } }),
      // Trusted same-instance observations only. These original methods neither parse
      // edge input nor schedule a Host opportunity or infer success from output text.
      ...(taskFeedback ? { observeTaskFeedback: perception.observeTaskFeedback!.bind(perception),
        currentTaskGoal: perception.currentTaskGoal!.bind(perception) } : {}),
      ...(subjectSleep === undefined ? {} : { sleep: subjectSleep, currentHost: () => host!, afterSleepTick: voiceModulation === undefined ? publishPhysiology : () => { publishPhysiology(); perception!.publishVoiceModulation!(); } }), ...(version2 ? { observationVersion: 'V2' as const } : {}),
      ...(perceptualMemory === undefined ? {} : { perceptualMemory }),
      ...(body === undefined && voiceModulation === undefined ? {} : { afterReceive: () => {
        body?.synchronize(host!); perception!.publishVoiceModulation?.();
      } }),
      select() {
        bindCompletedLight();
        if (memoryChoice !== undefined) {
          try { return memoryChoice.select(); }
          catch (error) {
            // An expired dated grant must not close the driver before it can hear a replacement.
            // Only discard that grant. A changed run or authority still takes the ordinary refusal path.
            if (claimLookupBudget === undefined || !(error instanceof CoreError) || error.code !== 'STALE_SOURCE') throw error;
            memoryChoice = narrowStalePerceptualChoice(memoryChoice) ?? undefined;
            if (memoryChoice !== undefined) return memoryChoice.select();
          }
        }
        return host!.select({ goal: null, adoptedConclusion: null, openQuestion: null, nextStep: null });
      },
      close,
      observe(event: PerceptualDriverObservation): void {
        try {
          if (event.phase === 'BEFORE_SELECT') activity?.begin(processClock());
          else if (event.phase === 'HOST_RETURN' || event.phase === 'DRIVER_ERROR' || event.phase === 'SELECTION_BUSY') {
            activity?.end(processClock());
            if (host?.snapshot().actualPending || perception?.physicalPending()) activity?.markUnknown();
          }
          if (event.phase === 'HOST_RETURN') {
            const continuation = event.result.readContinuation, think = event.result.thinkContinuation;
            log(event.phase, event.requestId, { result: resultMetadata(event.result, version2),
              readContinuation: continuation === undefined ? null : { status: continuation.status,
                result: continuation.result === undefined ? null : resultMetadata(continuation.result, version2) },
              thinkContinuation: think === undefined ? null : { status: think.status,
                result: think.result === undefined ? null : resultMetadata(think.result, version2) },
              ...(version2 ? { opportunity: event.opportunity ?? null, timing: projectCp1Timing(event.timing, event.result),
                counterMissAttempts: counterMissAttempts() } : {}) });
          } else log(event.phase, event.requestId, { ...(event.phase === 'DRIVER_ERROR' ? { code: event.code } : {}),
            ...(version2 ? { opportunity: event.opportunity ?? null, timing: event.timing ?? null,
              counterMissAttempts: counterMissAttempts() } : {}) });
        } catch { incompleteLog(); }
      },
    });
  } catch (error) {
    try {
      const closing = close();
      if (closing !== undefined) void closing.catch(() => { /* Original construction error wins. */ });
    } catch { /* Retain the original construction error and its files. */ }
    throw error;
  }
}
