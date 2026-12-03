/** One explicitly invoked night. Original materials, O3 and Body owners retain authority.
 * The optional finite plan advances on its existing owner/tick calls. No timer, retry or recovered attempt adoption. */
import { isPromise, isProxy } from 'node:util/types';
import type { RunTicket, SourceRef } from './contracts.ts';
import type { AnchoredPublishedMemoryLiveDeliveryHost } from './anchored-published-memory-live-choice-host.ts';
import type { BodyRunHandoff } from './core-body-control.ts';
import { canonical, frozenCopy } from './curation-types.ts';
import { captureSegmentStarts } from './hindsight-segments.ts';
import { captureDialogueRecords, dialogueSourceDigest } from './memory-trace.ts';
import type { DialogueRecordRef } from './memory-trace.ts';
import type { NormalSleepResult, WakeFromSleepResult } from './live-choice-host.ts';
import type { MemoryTraceLearning, MemoryTraceLearningRow, PrepareMemoryTraceLearning } from './memory-trace-learning.ts';
import { bindO3TokenizedRow } from './o3-training-consumer.ts';
import type { O3Activation, O3Attempt, O3Candidate, O3TrainingConsumer } from './o3-training-consumer.ts';
import { selectSleepReplay } from './sleep-replay-core.ts';
import type { ReplayEpisode, ReplayFeatures, ReplaySalienceModel, ReplaySelectionOptions, SleepReplayBatch } from './sleep-replay-core.ts';

type TokenizedRow = ReturnType<typeof bindO3TokenizedRow>;
type TrainingStatus = ReturnType<O3TrainingConsumer['status']>;
type PrepareTraining = Parameters<O3TrainingConsumer['prepare']>[0];
export type NightInput = Readonly<{
  material: Omit<PrepareMemoryTraceLearning, 'run'>;
  training: Omit<PrepareTraining, 'materialHandle' | 'expectedRun' | 'replay'>;
  replay: Omit<ReplaySelectionOptions, 'asOf' | 'tokenizerDigest'>;
}>;
export type NightLightOnlyInput = Readonly<{ mode: 'LIGHT_ONLY'; referenceVersionDigest: string }>;
/** Trusted current-self owner boundary. These are operation/settlement receipts,
 * not evidence that the workers' model claims are true. No new persistent ledger. */
export type NightPreSleepCopy = Readonly<{ kind: 'PRE_SLEEP_SELF_COPY'; referenceDigest: string;
  snapshotDigest: string; receiptDigest: string }>;
export type NightOwnerStage<T> = Readonly<{ operationId: string;
  result: Promise<Readonly<{ operationId: string; referenceDigest: string; value: T }>>;
  settled: Promise<Readonly<{ operationId: string; status: 'PHYSICALLY_SETTLED'; receiptDigest: string }>>;
  cancel(): void }>;
export type NightLightResult = Readonly<{ completeDialogues: number; sourceDigest: string;
  /** Only refs already published through the original approved-memory path. */
  publishedRefs: readonly SourceRef[]; receiptDigest: string;
  /** Original whole-dialogue locators. Consumers must re-read the native Store receipt;
   * these locators and publishedRefs are not approval capabilities. */
  records?: readonly DialogueRecordRef[]; segmentStartTurns?: readonly number[] }>;
export type NightDreamResult = Readonly<{ proposalCount: number; receiptDigest: string }>;
export type NightAutomaticOwner = Readonly<{
  mode: 'NATIVE_OWNER' | 'OWNER_PORT_FIXTURE';
  /** Must freeze the actual current serving self, not the factory base or another model. */
  freezeCurrent(input: Readonly<{ run: RunTicket; requestId: string; referenceDigest: string }>): NightOwnerStage<NightPreSleepCopy>;
  /** Owner executes full-dialogue cleaning, understanding and independent audit with
   * this immutable self copy. Audit sees proposal + original evidence, not proposer reasoning. */
  light?(input: Readonly<{ run: RunTicket; requestId: string; reference: NightPreSleepCopy }>): NightOwnerStage<NightLightResult>;
  /** Proposals only: this entry does not promote dreams into facts or same-night train rows. */
  dream?(input: Readonly<{ run: RunTicket; requestId: string; reference: NightPreSleepCopy }>): NightOwnerStage<NightDreamResult>;
}>;
export type NightAutomaticInput = Readonly<{ requestId: string;
  plan: Readonly<{ light: boolean; deep: boolean; dream: boolean }>;
  finish: 'KEEP_CURRENT' | 'ACTIVATE'; input: NightInput | NightLightOnlyInput;
  /** Successful work stays asleep at WAKE until the original owner calls finish.
   * Omission keeps finite Night's original automatic wake; failure/cancel never wait for this owner. */
   wakePolicy?: 'OWNER_FINISH';
   /** Opt-in: the original sleep owner admits unstarted jobs by its physiological phase. */
   phasePolicy?: 'PHYSIOLOGY_OWNER' }>;
export type NightPhysiologicalPhase = 'LIGHT' | 'DEEP' | 'REPLAY' | 'WAKE';
export type NightAutomaticStatus = Readonly<{ requestId: string;
  phase: 'DRAIN' | 'FREEZE' | 'LIGHT' | 'DEEP' | 'DREAM' | 'WAKE' | 'DONE' | 'BLOCKED';
  ownerMode: NightAutomaticOwner['mode'] | null; referenceDigest: string | null;
  ownerPhysicalPending: boolean; code: string | null;
  light: NightLightResult | null; dream: NightDreamResult | null; finishKind: NightFinish['kind'] | null;
  physiology?: Readonly<{ phase: NightPhysiologicalPhase | null; wakeRequested: boolean;
    skippedStages: readonly ('LIGHT' | 'DEEP' | 'DREAM')[] }> }>;
export type NightBindings = Readonly<{
  /** These are the original Host and consumer for this exact run, under one local owner. */
  run: RunTicket;
  host: AnchoredPublishedMemoryLiveDeliveryHost;
  /** Trusted local assembly: synchronously call the original native Host constructor with this
   * new run and original handoff, preserving its Body/clock/perception/config. Never an edge port. */
  trustedHostFactory?(input: Readonly<{ run: RunTicket; handoff: BodyRunHandoff }>): AnchoredPublishedMemoryLiveDeliveryHost;
  materials: MemoryTraceLearning;
  consumer: O3TrainingConsumer;
  tokenizer: Readonly<{
    mode: TokenizedRow['mode']; ownerId: string;
    /** Actual owner tokenizer output, never a character/token estimate. Eval is not sent here.
     * Resolve/reject denotes finished tokenizer work; an external enqueue/ACK is not completion. */
    tokenize(input: Readonly<{ row: MemoryTraceLearningRow; tokenizerDigest: string;
      templateDigest: string; labelsRecipeDigest: string }>): Promise<Readonly<{
      tokenIds: readonly number[]; attentionMask: readonly (0 | 1)[]; lossMask: readonly (0 | 1)[];
    }>>;
  }>;
  automatic?: NightAutomaticOwner;
  /** Frozen development-fitted policy; unavailable features must retain their missing masks. */
  salienceModel: ReplaySalienceModel;
  features(row: MemoryTraceLearningRow): Readonly<{ features: ReplayFeatures; diversityKey: string }>;
}>;
export type NightLightOnlyBindings = Readonly<{
  mode: 'LIGHT_ONLY'; run: RunTicket; host: AnchoredPublishedMemoryLiveDeliveryHost;
  /** Must bind the actual current serving self. No material, training or tokenizer port is needed. */
  automatic: NightAutomaticOwner;
}>;
export type NightStatus = Readonly<{
  phase: 'NEW' | 'PREPARING' | 'TRAINING' | 'REVIEW' | 'ACTIVATING' | 'HOST_INCOMPLETE' | 'ENDED';
  outcome: 'CANDIDATE' | 'NO_CANDIDATE' | 'SKIPPED' | 'FAILED' | 'CANCELLED' | null;
  code: string | null; localPending: boolean; cancelRequested: boolean;
  sleep: NormalSleepResult | null; wake: WakeFromSleepResult | null;
  selection: SleepReplayBatch | null;
  material: Readonly<{ preparedDigest: string; selectedDigest: string | null; evalDigest: string;
    eligibleTrainRows: number; selectedTrainRows: number; evalRows: number; quarantinedRows: number }> | null;
  training: TrainingStatus | null;
  candidate: Readonly<{ artifactDigest: string; mode: O3Candidate['mode'] }> | null;
  activation: 'NOT_REQUESTED' | 'PENDING' | 'CONFIRMED' | 'UNKNOWN';
  activationRun: Readonly<RunTicket> | null;
  automatic?: NightAutomaticStatus;
}>;
/** READY means original local Host wake succeeded. Inspect wake.bodyControl separately for handoff/delivery status. */
export type NightActivated = Readonly<{ kind: 'ACTIVATED'; hostStatus: 'READY' | 'HOST_INCOMPLETE';
  activation: O3Activation; host: AnchoredPublishedMemoryLiveDeliveryHost | null; wake: WakeFromSleepResult | null; code: string | null }>;
export type NightFinish = Readonly<{ kind: 'REFUSED'; code: 'HOST_RUN_HANDOFF_UNAVAILABLE' | 'NOT_SLEEPING' | 'SETTLEMENT_UNAVAILABLE'
    | 'CANDIDATE_UNAVAILABLE' | 'NIGHT_CLOSED' | 'HOST_UNAVAILABLE' }>
  | Readonly<{ kind: 'WAITING'; code: 'LOCAL_WORK_PENDING' | 'PHYSICAL_SETTLEMENT_PENDING' | 'HOST_PHYSICAL_WORK_PENDING'
    | 'HOST_LOGICAL_WORK_PENDING' | 'ACTIVATION_PENDING' }>
  | Readonly<{ kind: 'KEPT_CURRENT'; wake: WakeFromSleepResult }>
  | Readonly<{ kind: 'UNKNOWN'; code: 'ACTIVATION_UNCONFIRMED' }>
  | NightActivated;
export type NightConsolidation = Readonly<{
  /** Consumes this entry once, even when preparation fails. Never wakes or switches weights. */
  runOnce(input: NightInput): Promise<NightStatus>;
  /** Called by the original sleep owner after explicit intent or an admitted physiological entry.
   * Claims this entry once. This promise reports current progress, not completion of remote work. */
  runAutomatic(input: NightAutomaticInput): Promise<NightStatus>;
  /** Advances only this claimed plan; never creates another owner operation or retries UNKNOWN. */
  advanceAutomatic(physiologicalPhase?: NightPhysiologicalPhase): Promise<NightStatus>;
  status(): NightStatus;
  finish(choice: 'KEEP_CURRENT' | 'ACTIVATE'): Promise<NightFinish>;
  /** Requests original cancellation once; a later explicit call is needed after late settlement. */
  cancelAndWake(): NightFinish;
}>;

function nightRecord(value: unknown, keys: readonly string[]): Record<string, unknown> {
  if (value === null || typeof value !== 'object' || isProxy(value)
    || ![Object.prototype, null].includes(Object.getPrototypeOf(value))) throw new Error('NIGHT_INVALID_OWNER_DATA');
  const own = Reflect.ownKeys(value);
  if (own.length !== keys.length || own.some(k => typeof k !== 'string' || !keys.includes(k))) throw new Error('NIGHT_INVALID_OWNER_DATA');
  const result: Record<string, unknown> = Object.create(null) as Record<string, unknown>;
  for (const key of keys) {
    const d = Object.getOwnPropertyDescriptor(value, key);
    if (!d || !Object.hasOwn(d, 'value') || !d.enumerable) throw new Error('NIGHT_INVALID_OWNER_DATA');
    result[key] = d.value as unknown;
  }
  return result;
}
function nightLabel(value: unknown): string {
  if (typeof value !== 'string' || !value.length || value.length > 256 || /[\u0000\ud800-\udfff]/u.test(value))
    throw new Error('NIGHT_INVALID_OWNER_DATA');
  return value;
}
function nightDigest(value: unknown): string {
  if (typeof value !== 'string' || !/^[a-f0-9]{64}$/.test(value)) throw new Error('NIGHT_INVALID_OWNER_DATA');
  return value;
}
function nightCount(value: unknown): number {
  if (typeof value !== 'number' || !Number.isSafeInteger(value) || value < 0) throw new Error('NIGHT_INVALID_OWNER_DATA');
  return value;
}

export function createNightConsolidation(bindings: NightBindings | NightLightOnlyBindings): NightConsolidation {
  const lightOnly = 'mode' in bindings && bindings.mode === 'LIGHT_ONLY';
  const full = lightOnly ? null : bindings as NightBindings;
  const run = frozenCopy(bindings.run), model = full === null ? null : frozenCopy(full.salienceModel);
  const enterSleep = bindings.host.enterNormalSleep.bind(bindings.host);
  let wakeFresh = bindings.host.wakeFromSleep.bind(bindings.host), hostSnapshot = bindings.host.snapshot.bind(bindings.host);
  const detach = bindings.host.detachBodyForRunChange.bind(bindings.host);
  const constructHost = full?.trustedHostFactory?.bind(full);
  // Capture the original training owners only for the original full Night contract.
  // LIGHT_ONLY never constructs placeholder material/tokenizer/O3 capabilities.
  const deep = full === null ? null : (() => {
    const prepareMaterial = full.materials.prepare.bind(full.materials);
    const revalidate = full.materials.revalidate.bind(full.materials), selectTrain = full.materials.selectTrain.bind(full.materials);
    const prepare = full.consumer.prepare.bind(full.consumer), submit = full.consumer.runOnce.bind(full.consumer);
    const consume = full.consumer.consumeResult.bind(full.consumer), readTraining = full.consumer.status.bind(full.consumer);
    const cancel = full.consumer.cancel.bind(full.consumer), tokenize = full.tokenizer.tokenize.bind(full.tokenizer);
    const activate = full.consumer.activate.bind(full.consumer);
    const features = full.features.bind(full), mode = full.tokenizer.mode, ownerId = full.tokenizer.ownerId;
    return { prepareMaterial, revalidate, selectTrain, prepare, submit, consume, readTraining, cancel, tokenize, activate, features, mode, ownerId };
  })();
  let phase: NightStatus['phase'] = 'NEW', outcome: NightStatus['outcome'] = null, code: string | null = null;
  let used = false, localPending = false, cancelRequested = false, cancelInvoked = false, submissionUnknown = false;
  let attempt: O3Attempt | null = null, candidate: O3Candidate | null = null;
  let sleep: NormalSleepResult | null = null, wake: WakeFromSleepResult | null = null;
  let selection: SleepReplayBatch | null = null, material: NightStatus['material'] = null;
  let activationState: NightStatus['activation'] = 'NOT_REQUESTED', activationPreflight = false;
  let activationPromise: Promise<NightFinish> | null = null, confirmed: O3Activation | null = null;
  let successor: AnchoredPublishedMemoryLiveDeliveryHost | null = null, activationResult: NightActivated | null = null;
  const automaticOwner = bindings.automatic === undefined ? null : (() => {
    const owner = bindings.automatic;
    if (!['NATIVE_OWNER', 'OWNER_PORT_FIXTURE'].includes(owner.mode) || typeof owner.freezeCurrent !== 'function'
      || (owner.light !== undefined && typeof owner.light !== 'function')
      || (owner.dream !== undefined && typeof owner.dream !== 'function')) throw new Error('NIGHT_AUTOMATIC_OWNER');
    return Object.freeze({ mode: owner.mode, freezeCurrent: owner.freezeCurrent.bind(owner),
      light: owner.light?.bind(owner), dream: owner.dream?.bind(owner) });
  })();
  if (lightOnly && (automaticOwner?.mode !== 'NATIVE_OWNER' || automaticOwner.light === undefined))
    throw new Error('NIGHT_LIGHT_ONLY_OWNER');
  type StageValue = NightPreSleepCopy | NightLightResult | NightDreamResult;
  type Stage = { phase: 'FREEZE' | 'LIGHT' | 'DREAM'; operationId: string | null; resultDone: boolean;
    value: StageValue | null; resultError: string | null; settled: boolean; settlementUnknown: boolean;
    cancel: (() => void) | null; cancelInvoked: boolean };
  let automatic: { input: NightAutomaticInput; referenceVersionDigest: string; phase: NightAutomaticStatus['phase']; reference: NightPreSleepCopy | null;
    light: NightLightResult | null; dream: NightDreamResult | null; finishKind: NightFinish['kind'] | null; code: string | null } | null = null;
  let ownerStage: Stage | null = null, autoBusy = false, deepStarted = false, deepDone = false, autoFinishing = false;
  let ownerPhase: NightPhysiologicalPhase | null = null, ownerWakeRequested = false, lightStarted = false, dreamStarted = false;
  const skippedStages: ('LIGHT' | 'DEEP' | 'DREAM')[] = [];
  const ownerOperations = new Set<string>();
  function automaticStatus(): NightAutomaticStatus {
    return Object.freeze({ requestId: automatic!.input.requestId, phase: automatic!.phase, ownerMode: automaticOwner?.mode ?? null,
      referenceDigest: automatic!.reference?.referenceDigest ?? null,
      ownerPhysicalPending: ownerStage !== null && !ownerStage.settled, code: automatic!.code ?? code,
      light: automatic!.light, dream: automatic!.dream, finishKind: automatic!.finishKind,
      ...(automatic!.input.phasePolicy === undefined ? {} : { physiology: Object.freeze({ phase: ownerPhase,
        wakeRequested: ownerWakeRequested, skippedStages: Object.freeze([...skippedStages]) }) }) });
  }


  function training(): TrainingStatus | null { return attempt === null ? null : deep!.readTraining(attempt); }
  function status(): NightStatus {
    return Object.freeze({ phase, outcome, code, localPending, cancelRequested, sleep, wake, selection, material,
      training: training(), candidate: candidate === null ? null : Object.freeze({ artifactDigest: candidate.artifactDigest, mode: candidate.mode }),
      activation: activationState, activationRun: confirmed?.run ?? null,
      ...(automatic === null ? {} : { automatic: automaticStatus() }) });
  }
  function requestCancel(): void {
    cancelRequested = true;
    if (ownerStage !== null && !ownerStage.cancelInvoked && ownerStage.cancel !== null) {
      ownerStage.cancelInvoked = true;
      try { ownerStage.cancel(); } catch { automatic!.code ??= 'OWNER_CANCEL_UNAVAILABLE'; }
    }
    if (attempt !== null && !cancelInvoked) {
      // A thrown cancel is an unknown observation, never a second cancel opportunity.
      cancelInvoked = true;
      try { deep!.cancel(attempt); } catch { submissionUnknown = true; code = 'CANCEL_UNAVAILABLE'; }
    }
  }
  function requireSleeping() {
    const observed = hostSnapshot();
    if (observed.state !== 'AWAY' && observed.state !== 'PARTICIPATING') {
      code = 'HOST_UNAVAILABLE'; throw new Error('NIGHT_HOST_UNAVAILABLE');
    }
    if (observed.bodyMode !== 'NORMAL_SLEEP') { code = 'SLEEP_CHANGED'; throw new Error('NIGHT_SLEEP_CHANGED'); }
    if (observed.actualPending) { code = 'HOST_PHYSICAL_WORK_PENDING'; throw new Error('NIGHT_HOST_PHYSICAL_WORK_PENDING'); }
    return observed;
  }
  function cancelled(): boolean {
    if (!cancelRequested) return false;
    outcome = 'CANCELLED'; code = 'CANCELLED'; return true;
  }
  async function work(input: NightInput, alreadySleeping = false): Promise<void> {
    try {
      if (deep === null || model === null) throw new Error('NIGHT_LIGHT_ONLY_AUTOMATIC_REQUIRED');
      const { prepareMaterial, revalidate, selectTrain, prepare, submit, consume, tokenize, features, mode, ownerId } = deep;
      if (!alreadySleeping) sleep = enterSleep();
      if (sleep?.kind !== 'SLEEPING') { outcome = 'SKIPPED'; code = 'SLEEP_UNAVAILABLE'; return; }
      requireSleeping();
      if (cancelled()) return;
      const original = prepareMaterial({ ...input.material, run });
      const materialSummary = Object.freeze({ preparedDigest: original.material.materialDigest, selectedDigest: null,
        evalDigest: original.material.evalDigest, eligibleTrainRows: original.material.train.length,
        selectedTrainRows: 0, evalRows: original.material.eval.length, quarantinedRows: original.material.quarantined.length });
      material = materialSummary;
      if (original.material.train.length === 0 || original.material.eval.length === 0) {
        outcome = 'SKIPPED'; code = 'TRAIN_OR_HOLDOUT_EMPTY'; return;
      }
      const recipe = input.training.recipe, rows = new Map<string, TokenizedRow>();
      const episodes: ReplayEpisode[] = [];
      for (const row of original.material.train) {
        if (cancelled()) return;
        requireSleeping(); revalidate(original.handle, run);
        const tokens = await tokenize({ row, tokenizerDigest: recipe.tokenizerDigest,
          templateDigest: recipe.templateDigest, labelsRecipeDigest: recipe.labelsRecipeDigest });
        if (cancelled()) return;
        requireSleeping(); revalidate(original.handle, run);
        const bound = bindO3TokenizedRow({ mode, ownerId, row, tokenizerDigest: recipe.tokenizerDigest,
          templateDigest: recipe.templateDigest, labelsRecipeDigest: recipe.labelsRecipeDigest,
          tokenIds: [...tokens.tokenIds], attentionMask: [...tokens.attentionMask], lossMask: [...tokens.lossMask] });
        const described = features(row);
        rows.set(canonical(row.memoryRef), bound);
        episodes.push({ sourceRefs: [row.memoryRef], timestamp: row.acquiredAtMs,
          exampleDigest: bound.rowDigest, tokenCost: bound.attendedTokenCost,
          features: described.features, diversityKey: described.diversityKey });
      }
      selection = selectSleepReplay(episodes, { ...input.replay, asOf: original.material.asOf,
        tokenizerDigest: recipe.tokenizerDigest }, model);
      if (selection.episodes.length === 0) { outcome = 'SKIPPED'; code = 'REPLAY_BUDGET_EMPTY'; return; }
      if (cancelled()) return;
      requireSleeping(); revalidate(original.handle, run);
      const selected = selectTrain(original.handle, selection.sourceRefs);
      // Keep the original material capability's eval and full closure; do not fabricate a subset handle.
      const chosen = new Set(selection.sourceRefs.map(ref => canonical(ref)));
      if (canonical(selected.material.train) !== canonical(original.material.train.filter(row => chosen.has(canonical(row.memoryRef))))
        || canonical(selected.material.eval) !== canonical(original.material.eval)
        || canonical(selected.material.sourceRefs) !== canonical(original.material.sourceRefs)
        || canonical(selected.material.rootEventRefs) !== canonical(original.material.rootEventRefs)
        || canonical(selected.material.quarantined) !== canonical(original.material.quarantined)) throw new Error('NIGHT_SELECTION_BINDING');
      material = Object.freeze({ ...materialSummary, selectedDigest: selected.material.materialDigest,
        selectedTrainRows: selected.material.train.length });
      const replayRows = selected.material.train.map(row => rows.get(canonical(row.memoryRef))!);
      requireSleeping(); revalidate(selected.handle, run);
      const prepared = prepare({ ...input.training, materialHandle: selected.handle, expectedRun: run,
        replay: { rows: replayRows, selectionDatasetDigest: selection.datasetDigest,
          selectionConfigDigest: selection.configDigest, kl: selection.options.kl } });
      // No await between the last guard and submit. Original O3 repeats source/currentness checks.
      requireSleeping();
      if (cancelled()) return;
      phase = 'TRAINING';
      try { attempt = submit(prepared); } catch { submissionUnknown = true; throw new Error('NIGHT_SUBMIT_UNKNOWN'); }
      if (cancelRequested) requestCancel();
      candidate = await consume(attempt);
      outcome = cancelRequested ? 'CANCELLED' : candidate === null ? 'NO_CANDIDATE' : 'CANDIDATE';
      code = null;
    } catch {
      outcome = cancelRequested ? 'CANCELLED' : 'FAILED';
      code ??= submissionUnknown ? 'SUBMIT_UNKNOWN' : 'PREPARATION_OR_CONSUMPTION_FAILED';
      // Cancellation closes activation eligibility; HELD remains owned by the original operation.
      if (attempt !== null) requestCancel();
    } finally { localPending = false; phase = 'REVIEW'; }
  }
  function activatedResult(reason: string | null): NightActivated {
    const ready = reason === null && successor !== null && wake?.kind === 'AWAKE';
    code = reason; phase = ready ? 'ENDED' : 'HOST_INCOMPLETE';
    activationResult = Object.freeze({ kind: 'ACTIVATED', hostStatus: ready ? 'READY' : 'HOST_INCOMPLETE',
      activation: confirmed!, host: successor, wake, code });
    return activationResult;
  }
  function activationBoundary(): NightFinish | null {
    // No old Host reads while activate may have committed its successor but detach has not run.
    if (activationPreflight || activationState === 'PENDING' || (activationState === 'CONFIRMED' && localPending))
      return Object.freeze({ kind: 'WAITING', code: 'ACTIVATION_PENDING' });
    if (activationState === 'UNKNOWN') return Object.freeze({ kind: 'UNKNOWN', code: 'ACTIVATION_UNCONFIRMED' });
    return activationState === 'CONFIRMED' ? activationResult : null;
  }
  async function activateOnce(): Promise<NightFinish> {
    try {
      if (cancelRequested) { activationState = 'NOT_REQUESTED'; phase = 'REVIEW';
        return Object.freeze({ kind: 'REFUSED', code: 'NIGHT_CLOSED' }); }
      confirmed = await deep!.activate(candidate!);
      activationState = 'CONFIRMED';
      // No snapshot, callback wait or stale-run validation between confirmed newRun and detach.
      code = 'BODY_HANDOFF_FAILED';
      const detached = detach(confirmed.run);
      if (detached.kind !== 'DETACHED') return activatedResult('BODY_HANDOFF_' + detached.reason);
      code = 'HOST_CONSTRUCTION_FAILED';
      successor = constructHost!({ run: confirmed.run, handoff: detached.handoff });
      // All later explicit wrapper calls use the actual successor's original methods.
      wakeFresh = successor.wakeFromSleep.bind(successor); hostSnapshot = successor.snapshot.bind(successor);
      if (cancelRequested) return activatedResult('CANCELLED_AFTER_ACTIVATION');
      code = 'BODY_WAKE_FAILED'; wake = wakeFresh();
      return activatedResult(wake.kind === 'AWAKE' ? null : 'BODY_WAKE_' + wake.reason);
    } catch {
      if (confirmed !== null) return activatedResult(code ?? 'HOST_CONSTRUCTION_FAILED');
      activationState = 'UNKNOWN'; code = 'ACTIVATION_UNCONFIRMED'; phase = 'REVIEW';
      requestCancel();
      return Object.freeze({ kind: 'UNKNOWN', code: 'ACTIVATION_UNCONFIRMED' });
    } finally { localPending = false; }
  }
  function startActivation(): Promise<NightFinish> {
    if (activationPromise !== null) return activationPromise;
    const refuse = (result: NightFinish) => Promise.resolve(result);
    if (constructHost === undefined) return refuse({ kind: 'REFUSED', code: 'HOST_RUN_HANDOFF_UNAVAILABLE' });
    if (activationPreflight) return refuse({ kind: 'WAITING', code: 'ACTIVATION_PENDING' });
    if (localPending) return refuse({ kind: 'WAITING', code: 'LOCAL_WORK_PENDING' });
    if (cancelRequested || wake?.kind === 'AWAKE') return refuse({ kind: 'REFUSED', code: 'NIGHT_CLOSED' });
    if (submissionUnknown || candidate === null || attempt === null) return refuse({ kind: 'REFUSED', code: 'CANDIDATE_UNAVAILABLE' });
    activationPreflight = true;
    try {
      const current = training();
      if (current?.physical !== 'SETTLED') return refuse({ kind: 'WAITING', code: 'PHYSICAL_SETTLEMENT_PENDING' });
      if (current.state !== 'REGISTERED') return refuse({ kind: 'REFUSED', code: 'CANDIDATE_UNAVAILABLE' });
      const observed = requireSleeping();
      if (observed.logicalPending) return refuse({ kind: 'WAITING', code: 'HOST_LOGICAL_WORK_PENDING' });
      if (cancelRequested) return refuse({ kind: 'REFUSED', code: 'NIGHT_CLOSED' });
      activationState = 'PENDING'; phase = 'ACTIVATING'; localPending = true;
      // Install the original promise before any owner callback can reenter finish/cancel/status.
      activationPromise = Promise.resolve().then(activateOnce);
      return activationPromise;
    } catch { return refuse({ kind: 'REFUSED', code: 'HOST_UNAVAILABLE' }); }
    finally { activationPreflight = false; }
  }
  function keepCurrent(): NightFinish {
    const boundary = activationBoundary(); if (boundary !== null) return boundary;
    if (sleep?.kind !== 'SLEEPING') return Object.freeze({ kind: 'REFUSED', code: 'NOT_SLEEPING' });
    if (localPending) return Object.freeze({ kind: 'WAITING', code: 'LOCAL_WORK_PENDING' });
    if (submissionUnknown) return Object.freeze({ kind: 'REFUSED', code: 'SETTLEMENT_UNAVAILABLE' });
    let current: TrainingStatus | null;
    try { current = training(); } catch { return Object.freeze({ kind: 'REFUSED', code: 'SETTLEMENT_UNAVAILABLE' }); }
    if (current?.physical === 'HELD') return Object.freeze({ kind: 'WAITING', code: 'PHYSICAL_SETTLEMENT_PENDING' });
    if (hostSnapshot().actualPending) return Object.freeze({ kind: 'WAITING', code: 'HOST_PHYSICAL_WORK_PENDING' });
    if (wake?.kind === 'AWAKE') return Object.freeze({ kind: 'KEPT_CURRENT', wake });
    requestCancel();
    if (submissionUnknown) return Object.freeze({ kind: 'REFUSED', code: 'SETTLEMENT_UNAVAILABLE' });
    // This reads a new original Body observation. It neither advances time nor resets reserve/load.
    wake = wakeFresh();
    if (wake.kind === 'AWAKE') phase = 'ENDED';
    return Object.freeze({ kind: 'KEPT_CURRENT', wake });
  }
  function blockAutomatic(reason: string, physicalUnknown = false): void {
    automatic!.code ??= reason; code ??= reason;
    outcome = cancelRequested ? (outcome ?? 'CANCELLED') : 'FAILED';
    // A later failed phase must close activation even when DEEP already registered a candidate.
    // Keep that candidate and its original quality receipts; cancellation never erases evidence.
    requestCancel();
    automatic!.phase = physicalUnknown || sleep?.kind !== 'SLEEPING' ? 'BLOCKED' : 'WAKE';
    phase = 'REVIEW';
  }
  function stageValue(which: Stage['phase'], input: unknown): StageValue {
    if (which === 'FREEZE') {
      const r = nightRecord(input, ['kind', 'referenceDigest', 'snapshotDigest', 'receiptDigest']);
      if (r.kind !== 'PRE_SLEEP_SELF_COPY' || nightDigest(r.referenceDigest) !== automatic!.referenceVersionDigest)
        throw new Error('NIGHT_REFERENCE_MISMATCH');
      return Object.freeze({ kind: 'PRE_SLEEP_SELF_COPY', referenceDigest: nightDigest(r.referenceDigest),
        snapshotDigest: nightDigest(r.snapshotDigest), receiptDigest: nightDigest(r.receiptDigest) });
    }
    if (which === 'LIGHT') {
      const withRecords = input !== null && typeof input === 'object' && !isProxy(input) && Object.hasOwn(input, 'records');
      const withSegments = withRecords && Object.hasOwn(input as object, 'segmentStartTurns');
      const r = nightRecord(input, ['completeDialogues', 'sourceDigest', 'publishedRefs', 'receiptDigest', ...(withRecords ? ['records'] : []),
        ...(withSegments ? ['segmentStartTurns'] : [])]);
      const records = withRecords ? captureDialogueRecords(r.records) : undefined;
      const segmentStartTurns = withSegments ? captureSegmentStarts(r.segmentStartTurns, records!.length) : undefined;
      if (records !== undefined && (r.completeDialogues !== (segmentStartTurns?.length ?? 1)
        || dialogueSourceDigest(records, segmentStartTurns) !== r.sourceDigest)) throw new Error('NIGHT_LIGHT_RECORDS');
      if (!Array.isArray(r.publishedRefs) || r.publishedRefs.length > 32) throw new Error('NIGHT_LIGHT_REFS');
      const publishedRefs = r.publishedRefs.map(item => {
        const ref = nightRecord(item, ['id', 'revision']);
        const revision = nightCount(ref.revision); if (revision < 1) throw new Error('NIGHT_LIGHT_REF');
        return Object.freeze({ id: nightLabel(ref.id), revision });
      });
      if (new Set(publishedRefs.map(ref => canonical(ref))).size !== publishedRefs.length) throw new Error('NIGHT_LIGHT_REFS');
      return Object.freeze({ completeDialogues: nightCount(r.completeDialogues), sourceDigest: nightDigest(r.sourceDigest),
        publishedRefs: Object.freeze(publishedRefs), receiptDigest: nightDigest(r.receiptDigest),
        ...(records === undefined ? {} : { records }), ...(segmentStartTurns === undefined ? {} : { segmentStartTurns }) });
    }
    const r = nightRecord(input, ['proposalCount', 'receiptDigest']);
    return Object.freeze({ proposalCount: nightCount(r.proposalCount), receiptDigest: nightDigest(r.receiptDigest) });
  }
  function startOwnerStage(which: Stage['phase']): void {
    requireSleeping();
    if (which === 'LIGHT') lightStarted = true;
    if (which === 'DREAM') dreamStarted = true;
    // Install the physical hold before calling the owner: a thrown/lost acknowledgement is not no work.
    const held: Stage = { phase: which, operationId: null, resultDone: false, value: null, resultError: null,
      settled: false, settlementUnknown: false, cancel: null, cancelInvoked: false };
    ownerStage = held; localPending = true; automatic!.phase = which;
    try {
      const common = Object.freeze({ run, requestId: automatic!.input.requestId });
      const submitted = which === 'FREEZE'
        ? automaticOwner!.freezeCurrent(Object.freeze({ ...common, referenceDigest: automatic!.referenceVersionDigest }))
        : automaticOwner![which === 'LIGHT' ? 'light' : 'dream']!(Object.freeze({ ...common, reference: automatic!.reference! }));
      const op = nightRecord(submitted, ['operationId', 'result', 'settled', 'cancel']);
      const operationId = nightLabel(op.operationId);
      if (ownerOperations.has(operationId) || !isPromise(op.result) || isProxy(op.result) || !isPromise(op.settled) || isProxy(op.settled)
        || typeof op.cancel !== 'function' || isProxy(op.cancel)) throw new Error('NIGHT_OWNER_OPERATION');
      ownerOperations.add(operationId); held.operationId = operationId;
      held.cancel = () => Reflect.apply(op.cancel as () => void, submitted, []);
      // Native Promise observers do not replace the original owner result/settlement promises.
      Reflect.apply(Promise.prototype.then, op.result, [(value: unknown) => {
        try {
          const r = nightRecord(value, ['operationId', 'referenceDigest', 'value']);
          if (r.operationId !== operationId || nightDigest(r.referenceDigest) !== automatic!.referenceVersionDigest)
            throw new Error('NIGHT_OWNER_RESULT_BINDING');
          held.value = stageValue(which, r.value);
        } catch { held.resultError = 'OWNER_RESULT_INVALID'; }
        held.resultDone = true;
      }, () => { held.resultDone = true; held.resultError = 'OWNER_RESULT_UNAVAILABLE'; }]);
      Reflect.apply(Promise.prototype.then, op.settled, [(value: unknown) => {
        try {
          const r = nightRecord(value, ['operationId', 'status', 'receiptDigest']);
          if (r.operationId !== operationId || r.status !== 'PHYSICALLY_SETTLED') throw new Error('NIGHT_OWNER_SETTLEMENT');
          nightDigest(r.receiptDigest); held.settled = true;
        } catch { held.settlementUnknown = true; }
      }, () => { held.settlementUnknown = true; }]);
      if (cancelRequested) requestCancel();
    } catch {
      held.settlementUnknown = true; blockAutomatic('OWNER_SUBMISSION_UNKNOWN', true);
    }
  }
  function finishAutomatic(result: NightFinish): void {
    autoFinishing = false; automatic!.finishKind = result.kind;
    if ((result.kind === 'KEPT_CURRENT' && result.wake.kind === 'AWAKE')
      || (result.kind === 'ACTIVATED' && result.hostStatus === 'READY')) automatic!.phase = 'DONE';
    else if (result.kind === 'WAITING' || result.kind === 'KEPT_CURRENT') automatic!.phase = 'WAKE';
    else { automatic!.phase = 'BLOCKED'; automatic!.code ??= 'code' in result ? result.code : 'HOST_INCOMPLETE'; }
  }
  function advanceAutomatic(physiologicalPhase?: NightPhysiologicalPhase): Promise<NightStatus> {
    if (physiologicalPhase !== undefined && !['LIGHT', 'DEEP', 'REPLAY', 'WAKE'].includes(physiologicalPhase))
      return Promise.reject(new Error('NIGHT_PHYSIOLOGICAL_PHASE'));
    if (automatic === null || autoBusy || automatic.phase === 'DONE' || automatic.phase === 'BLOCKED') return Promise.resolve(status());
    if (automatic.input.phasePolicy === 'PHYSIOLOGY_OWNER') {
      ownerPhase = physiologicalPhase ?? null;
      if (ownerPhase === 'WAKE') ownerWakeRequested = true;
    }
    const skipUnstarted = () => {
      const p = automatic!.input.plan;
      for (const [stage, enabled, started] of [['LIGHT', p.light, lightStarted], ['DEEP', p.deep, deepStarted], ['DREAM', p.dream, dreamStarted]] as const)
        if (enabled && !started && !skippedStages.includes(stage)) skippedStages.push(stage);
      automatic!.phase = 'WAKE';
    };
    const canStart = (stage: 'LIGHT' | 'DEEP' | 'DREAM') => automatic!.input.phasePolicy === undefined
      || ownerPhase === (stage === 'DREAM' ? 'REPLAY' : stage);
    autoBusy = true;
    try {
      // Finite plan only. Async phases return here; the original trusted tick calls advance again.
      for (let transitions = 0; transitions < 8; transitions++) {
        if (automatic.phase === 'DRAIN') {
          const observed = hostSnapshot();
          if (observed.state !== 'AWAY' && observed.state !== 'PARTICIPATING') { blockAutomatic('HOST_UNAVAILABLE'); break; }
          if (observed.bodyMode !== 'NORMAL_SLEEP') { blockAutomatic('SLEEP_CHANGED'); break; }
          if (observed.actualPending || observed.logicalPending) break;
          if (cancelRequested) { outcome = 'CANCELLED'; automatic.phase = 'WAKE'; continue; }
          automatic.phase = 'FREEZE';
        }
        if (automatic.phase === 'FREEZE' || automatic.phase === 'LIGHT' || automatic.phase === 'DREAM') {
          if (ownerStage === null) {
            if (cancelRequested) { outcome ??= 'CANCELLED'; automatic.phase = 'WAKE'; continue; }
            if (ownerWakeRequested) { skipUnstarted(); continue; }
            if (automatic.phase !== 'FREEZE' && !canStart(automatic.phase)) break;
            startOwnerStage(automatic.phase); break;
          }
          if (ownerStage.settlementUnknown) { blockAutomatic('OWNER_SETTLEMENT_UNKNOWN', true); break; }
          if (!ownerStage.settled || (!ownerStage.resultDone && !cancelRequested)) break;
          const completed = ownerStage; ownerStage = null; localPending = false;
          if (cancelRequested) { outcome ??= 'CANCELLED'; automatic.phase = 'WAKE'; continue; }
          if (completed.resultError !== null || completed.value === null) { blockAutomatic(completed.resultError ?? 'OWNER_RESULT_UNAVAILABLE'); continue; }
          if (completed.phase === 'FREEZE') {
            automatic.reference = completed.value as NightPreSleepCopy;
            automatic.phase = automatic.input.plan.light ? 'LIGHT' : automatic.input.plan.deep ? 'DEEP' : 'DREAM';
          } else if (completed.phase === 'LIGHT') {
            automatic.light = completed.value as NightLightResult;
            automatic.phase = automatic.input.plan.deep ? 'DEEP' : automatic.input.plan.dream ? 'DREAM' : 'WAKE';
          } else { automatic.dream = completed.value as NightDreamResult; automatic.phase = 'WAKE'; }
          continue;
        }
        if (automatic.phase === 'DEEP') {
          if (!deepStarted) {
            if (cancelRequested) { outcome ??= 'CANCELLED'; automatic.phase = 'WAKE'; continue; }
            if (ownerWakeRequested) { skipUnstarted(); continue; }
            if (!canStart('DEEP')) break;
            requireSleeping(); deepStarted = true; localPending = true; phase = 'PREPARING';
            const original = automatic.input.input;
            if (lightOnly || 'mode' in original) throw new Error('NIGHT_LIGHT_ONLY_PLAN');
            // Only original published refs enter original material preparation. The original split,
            // holdout, source, stability, tokenization and O3 checks remain authoritative.
            const refs = [...original.material.publishedRefs, ...(automatic.light?.publishedRefs ?? [])];
            const input: NightInput = frozenCopy({ ...original, material: { ...original.material,
              publishedRefs: [...new Map(refs.map(ref => [canonical(ref), ref])).values()] } });
            void work(input, true).then(() => { deepDone = true; });
            break;
          }
          if (!deepDone) break;
          if (submissionUnknown) { blockAutomatic('SUBMIT_UNKNOWN', true); break; }
          if (training()?.physical === 'HELD') break;
          if (cancelRequested || outcome === 'FAILED' || outcome === 'CANCELLED') {
            automatic.phase = 'WAKE'; automatic.code ??= code; continue;
          }
          automatic.phase = automatic.input.plan.dream ? 'DREAM' : 'WAKE'; continue;
        }
        if (automatic.phase === 'WAKE') {
          if (autoFinishing) break;
          if (automatic.input.wakePolicy === 'OWNER_FINISH' && !cancelRequested
            && outcome !== 'FAILED' && outcome !== 'CANCELLED') break;
          // No candidate (including failed heldout gates) means keep the current self, not activation.
          if (automatic.input.finish === 'ACTIVATE' && candidate !== null && !cancelRequested) {
            autoFinishing = true;
            void startActivation().then(finishAutomatic, () => { autoFinishing = false; blockAutomatic('FINISH_UNAVAILABLE', true); });
          } else finishAutomatic(keepCurrent());
          break;
        }
        break;
      }
    } catch { blockAutomatic('AUTOMATIC_PHASE_UNAVAILABLE', ownerStage !== null && !ownerStage.settled); }
    finally { autoBusy = false; }
    return Promise.resolve(status());
  }
  function runAutomatic(input: NightAutomaticInput): Promise<NightStatus> {
    if (used) return Promise.reject(new Error('NIGHT_ONCE'));
    used = true; phase = 'PREPARING'; autoBusy = true;
    try {
      const hasWakePolicy = input !== null && typeof input === 'object' && !isProxy(input) && Object.hasOwn(input, 'wakePolicy');
      const hasPhasePolicy = input !== null && typeof input === 'object' && !isProxy(input) && Object.hasOwn(input, 'phasePolicy');
      const r = nightRecord(input, ['requestId', 'plan', 'finish', 'input', ...(hasWakePolicy ? ['wakePolicy'] : []), ...(hasPhasePolicy ? ['phasePolicy'] : [])]);
      const p = nightRecord(r.plan, ['light', 'deep', 'dream']);
      if (![p.light, p.deep, p.dream].every(v => typeof v === 'boolean') || (!p.light && !p.deep && !p.dream)
        || (r.finish !== 'KEEP_CURRENT' && r.finish !== 'ACTIVATE')
        || (hasWakePolicy && r.wakePolicy !== 'OWNER_FINISH') || (hasPhasePolicy && r.phasePolicy !== 'PHYSIOLOGY_OWNER')) throw new Error('NIGHT_PLAN');
      const captured = frozenCopy({ requestId: nightLabel(r.requestId), plan: { light: p.light as boolean, deep: p.deep as boolean,
        dream: p.dream as boolean }, finish: r.finish as NightAutomaticInput['finish'], input: r.input as NightInput | NightLightOnlyInput,
        ...(hasWakePolicy ? { wakePolicy: 'OWNER_FINISH' as const } : {}), ...(hasPhasePolicy ? { phasePolicy: 'PHYSIOLOGY_OWNER' as const } : {}) });
      let referenceVersionDigest: string;
      if (lightOnly) {
        const only = nightRecord(captured.input, ['mode', 'referenceVersionDigest']);
        if (only.mode !== 'LIGHT_ONLY' || !captured.plan.light || captured.plan.deep || captured.plan.dream
          || captured.finish !== 'KEEP_CURRENT') throw new Error('NIGHT_LIGHT_ONLY_PLAN');
        referenceVersionDigest = nightDigest(only.referenceVersionDigest);
      } else {
        if ('mode' in captured.input) throw new Error('NIGHT_PLAN');
        referenceVersionDigest = nightDigest(captured.input.replay.kl.referenceVersionDigest);
      }
      automatic = { input: captured, referenceVersionDigest, phase: 'DRAIN', reference: null, light: null, dream: null, finishKind: null, code: null };
      if (automaticOwner === null || (captured.plan.light && automaticOwner.light === undefined)
        || (captured.plan.dream && automaticOwner.dream === undefined)) { blockAutomatic('AUTOMATIC_OWNER_UNAVAILABLE'); return Promise.resolve(status()); }
      // The original owner admitted this entry. The same Host's existing sleeping entry is idempotent.
      sleep = enterSleep();
      if (sleep.kind !== 'SLEEPING') { outcome = 'SKIPPED'; blockAutomatic('SLEEP_UNAVAILABLE'); return Promise.resolve(status()); }
    } catch { outcome = 'FAILED'; code = 'INVALID_INPUT'; phase = 'REVIEW'; if (automatic !== null) automatic.phase = 'BLOCKED'; return Promise.resolve(status()); }
    finally { autoBusy = false; }
    return advanceAutomatic();
  }
  return Object.freeze({
    runOnce(input: NightInput) {
      if (used) return Promise.reject(new Error('NIGHT_ONCE'));
      used = true;
      if (lightOnly) { phase = 'REVIEW'; outcome = 'FAILED'; code = 'LIGHT_ONLY_AUTOMATIC_REQUIRED'; return Promise.resolve(status()); }
      localPending = true; phase = 'PREPARING';
      let captured: NightInput;
      try { captured = frozenCopy(input); }
      catch { localPending = false; phase = 'REVIEW'; outcome = 'FAILED'; code = 'INVALID_INPUT'; return Promise.resolve(status()); }
      return work(captured).then(status);
    },
    runAutomatic, advanceAutomatic, status,
    finish(choice: 'KEEP_CURRENT' | 'ACTIVATE'): Promise<NightFinish> {
      if (automatic !== null && !['WAKE', 'DONE', 'BLOCKED'].includes(automatic.phase))
        return Promise.resolve({ kind: 'WAITING', code: 'LOCAL_WORK_PENDING' });
      const ownerFinish = automatic?.input.wakePolicy === 'OWNER_FINISH';
      const complete = (result: NightFinish): NightFinish => {
        // A concurrent cancel may already have finalized or blocked the same operation.
        if (ownerFinish && automatic?.phase === 'WAKE') finishAutomatic(result);
        return result;
      };
      if (choice === 'ACTIVATE') return ownerFinish ? startActivation().then(complete) : startActivation();
      if (choice !== 'KEEP_CURRENT') return Promise.resolve({ kind: 'REFUSED', code: 'HOST_RUN_HANDOFF_UNAVAILABLE' });
      try { return Promise.resolve(complete(keepCurrent())); } catch (error) { return Promise.reject(error); }
    },
    cancelAndWake(): NightFinish {
      if (activationState === 'CONFIRMED') {
        // ACTIVE cannot be cancelled back to old weights. Only this actual successor may wake.
        cancelRequested = true;
        if (localPending) return Object.freeze({ kind: 'WAITING', code: 'ACTIVATION_PENDING' });
        if (successor !== null && wake?.kind !== 'AWAKE') {
          try {
            const observed = hostSnapshot();
            if (observed.actualPending || observed.logicalPending) return activatedResult('HOST_WORK_PENDING');
            wake = wakeFresh(); const result = activatedResult(wake.kind === 'AWAKE' ? null : 'BODY_WAKE_' + wake.reason);
            if (automatic !== null) finishAutomatic(result);
            return result;
          }
          catch { return activatedResult('BODY_WAKE_FAILED'); }
        }
        const result = activationResult!;
        if (automatic !== null) finishAutomatic(result);
        return result;
      }
      requestCancel();
      if (automatic !== null && ownerStage?.settled === true) { ownerStage = null; localPending = false; }
      if (automatic !== null && ownerStage === null && !localPending) { automatic.phase = 'WAKE'; outcome ??= 'CANCELLED'; }
      const result = keepCurrent();
      if (automatic !== null && result.kind !== 'WAITING') finishAutomatic(result);
      return result;
    },
  });
}
