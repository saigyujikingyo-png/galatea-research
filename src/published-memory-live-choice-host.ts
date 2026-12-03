/** Trusted local composition: exact published references for one explicit live choice.
 * Grants are launcher declarations, not proof of identity, ownership or model endpoint isolation. */
import { isProxy } from 'node:util/types';
import type { NativeBudgetViewSource } from './native-budget-view.ts';
import { createHash } from 'node:crypto';
import { AnchoredVault } from './anchored-vault.ts';
import type { ChatHttpService } from './chat-http-service.ts';
import { decodeLiveBind } from './chat-live-transport.ts';
import type { LiveAuthority, LiveBinding, LivePhase } from './chat-live-transport.ts';
import type { RunTicket, ScopeIdentity, SourceRef } from './contracts.ts';
import { InteractionResources, RawOperationPermit } from './interaction.ts';
import type { RequestCallLimits } from './interaction.ts';
import { createLiveChoiceHostWithPublishedMemory, createLiveChoiceHostWithAnchoredMemory,
  createLiveChoiceHostWithAnchoredDelivery } from './live-choice-host.ts';
import type { LiveChoiceResult, LiveChoiceSnapshot, PublishedMemoryChoiceEngine, AnchoredMemoryChoiceEngine,
  AnchoredLiveChoiceRequest, AnchoredChoiceLifecycle, PublishedMemoryCycleContext, AnchoredDeliveryLifecycle,
  AnchoredMemoryDeliveryEngine, AnchoredLiveReceiptResult, AnchoredReceiptEpisode, NativeExpressionBinding,
  WakeOpportunityRequest, WakeOpportunityResult, AnchoredImageOnceRequest, AnchoredImageComposition,
  PrivateNoteChoiceRequest, PrivateNoteCycleResult } from './live-choice-host.ts';
import type { AnchoredImageWorkerBinding, StaticImagePerceptionResult } from './static-image-perception.ts';
import { SceneAuthorityService } from './scene-authority.ts';
import type { SceneBinding } from './scene-authority-types.ts';
import type { LinuxMemoryAdmission } from './linux-memory-admission.ts';
import { createPrivateWorkingStateForRun } from './private-working-state.ts';
import type { PrivateWorkingState, WorkingStateSelection, WorkingStateSlots } from './private-working-state.ts';
import { encodePublishedMemoryContext } from './published-memory-live-choice-codec.ts';
import type { RawTextPort } from './raw-text-http.ts';
import type { ConsiderHostReturnObservation, SevenHostReturnObservation } from './native-seven-observation-types.ts';
import { MemoryStore } from './store.ts';
import type { RetrievalSnapshot } from './retrieval-types.ts';
import type { LiveChoiceReceiptContextConfig, ReceiptContextBinding } from './live-choice-receipt-context.ts';
import type { AnchoredLiveChoiceReceiptContext } from './anchored-published-memory-live-choice-host.ts';
import { SEVEN_PROTOCOL } from './cognitive-seven-choice.ts';
import { PRIVATE_NOTE_PROTOCOL } from './cognitive-private-note-codec.ts';
import { RATE_CHOICE_PROTOCOL } from './cognitive-rate-choice.ts';
import type { RecallCandidates, RecallQuery } from './cognitive-seven-choice.ts';
import type { SelectedTextRecallBinding } from './anchored-selected-text-control.ts';
import { retainWorkingStateContinuation as retainContinuation, inspectWorkingStateContinuation as inspectContinuation,
  clearWorkingStateContinuation as clearContinuation } from './working-state-continuation.ts';
import type { WorkingStateContinuationGrant, WorkingStateContinuationRetained, WorkingStateContinuationInspection,
  WorkingStateContinuationCleared } from './working-state-continuation.ts';
import { appendHostVoiceDeclaration, captureHostVoiceDeclaration } from './subject-context-projection.ts';
import type { HostVoiceCollection } from './voice-asset-contract.ts';
import type { BodyChoiceContextConfig } from './body-choice-context.ts';
import type { BodyChoiceRequest, SevenCycleResult, BodyControlHostMethods } from './live-choice-host.ts';
import { DECISION_PROTOCOL } from './cognitive-decision-codec.ts';
import { EFFECTOR_DECISION_PROTOCOL } from './cognitive-effector-decision.ts';
import { captureCognitiveCycleSetupConfig, captureCognitiveSelfSnapshot, createCognitiveCycleRuntime } from './cognitive-cycle-runtime.ts';
import type { CognitiveCycleConfig, CognitiveCycleSetupConfig, CognitiveSelfFactoryResult } from './cognitive-cycle-runtime.ts';
import type { CognitiveSelfSummary } from './cognitive-self-projection.ts';

export type PublishedMemoryLiveChoiceConfig = Readonly<{
  vault: AnchoredVault; run: RunTicket; identity: ScopeIdentity; service: ChatHttpService;
  route: Readonly<{ lease: string; senderId: string; channelId: string; decide: boolean; takeInput: boolean; express: boolean }>;
  contextGrant: Readonly<{ purpose: 'PUBLISHED_MEMORY_FOR_EXPLICIT_LIVE_CHOICE'; refs: readonly SourceRef[];
    read: true; choiceUse: true; disclosure?: 'NONE' | 'BOUND_ROUTE' }>;
  raw: RawTextPort; resources: InteractionResources; memory: LinuxMemoryAdmission; timeoutMs: number; clock?: () => number;
  hostVoiceCollection?: HostVoiceCollection;
  bodyChoice?: BodyChoiceContextConfig;
  cognitiveCycle?: CognitiveCycleSetupConfig;
}>;
export type PublishedMemoryLiveChoiceHost = Readonly<{
  openBudgetView(): NativeBudgetViewSource;
  readSelfContext?(): CognitiveSelfSummary | null;
  select(slots: WorkingStateSlots): WorkingStateSelection;
  replaceContextGrant(next: PublishedMemoryLiveChoiceConfig['contextGrant'],
    narrowFrom?: PublishedMemoryLiveChoiceConfig['contextGrant']): void;
  readRecallCandidates(handle: RecallCandidates): readonly Readonly<SourceRef>[];
  inspectRecallCandidates(handle: RecallCandidates): RecallCandidateInspection;
  retainWorkingStateContinuation(slots: WorkingStateSlots): WorkingStateContinuationRetained;
  inspectWorkingStateContinuation(): WorkingStateContinuationInspection;
  clearWorkingStateContinuation(): WorkingStateContinuationCleared;
  consider(selection: WorkingStateSelection): Promise<LiveChoiceResult>;
  pause(): void; resume(): void; close(): void; snapshot(): LiveChoiceSnapshot;
}>;
/** Private as-of copy of this owner's current recall results; not a selection or future authority. */
export type RecallCandidateInspection = Readonly<{
  version: 1; asOf: number; candidates: RetrievalSnapshot['selected'];
}>;
export class PublishedMemoryLiveChoiceHostError extends Error {
  readonly code: 'INVALID_CONFIG' | 'PAUSED' | 'CLOSED' | 'BUSY' | 'SELECTION_REFUSED' | 'GRANT_REFUSED' | 'CANDIDATE_REFUSED' | 'CONTINUATION_REFUSED';
  constructor(code: PublishedMemoryLiveChoiceHostError['code']) {
    super(code); this.name = 'PublishedMemoryLiveChoiceHostError'; this.code = code;
  }
}
const IDENTITY = ['tenantId', 'subjectId', 'personaId', 'relationshipId'] as const;
const ROLES = ['goal', 'adoptedConclusion', 'openQuestion', 'nextStep'] as const;
const sceneBind=SceneAuthorityService.prototype.bind,sceneStage=SceneAuthorityService.prototype.stage,
  sceneRegister=SceneAuthorityService.prototype.register,scenePull=SceneAuthorityService.prototype.pull,
  sceneAck=SceneAuthorityService.prototype.acknowledge,sceneResolve=SceneAuthorityService.prototype.resolve,
  sceneUnbind=SceneAuthorityService.prototype.unbind;
const temporary = (): LiveAuthority => ({ kind: 'denied', reason: 'TEMPORARILY_UNAVAILABLE' });
function invalid(): never { throw new PublishedMemoryLiveChoiceHostError('INVALID_CONFIG'); }

function record(value: unknown, required: readonly string[], optional: readonly string[] = []): Record<string, unknown> {
  if (value === null || typeof value !== 'object' || isProxy(value)
    || ![Object.prototype, null].includes(Object.getPrototypeOf(value))) invalid();
  const descriptors = Object.getOwnPropertyDescriptors(value), keys = Reflect.ownKeys(descriptors);
  if (required.some(key => !Object.hasOwn(descriptors, key))) invalid();
  const copy: Record<string, unknown> = Object.create(null);
  for (const key of keys) {
    if (typeof key !== 'string' || ![...required, ...optional].includes(key)) invalid();
    const descriptor = descriptors[key]!;
    if (!Object.hasOwn(descriptor, 'value') || !descriptor.enumerable) invalid();
    copy[key] = descriptor.value;
  }
  return copy;
}
function identifier(value: unknown): string {
  if (typeof value !== 'string' || value.trim() === '' || value.length > 128 || value.includes('\0')
    || Buffer.byteLength(value, 'utf8') > 512 || Buffer.from(value, 'utf8').toString('utf8') !== value) invalid();
  return value;
}
/** Array descriptors are copied before iteration: no getters, holes, extra keys or proxy traps. */
function grantedRefs(value: unknown, maximum = 4): readonly Readonly<SourceRef>[] {
  if (value === null || typeof value !== 'object' || isProxy(value) || !Array.isArray(value)
    || Object.getPrototypeOf(value) !== Array.prototype) invalid();
  const descriptors: Record<string, PropertyDescriptor> = Object.getOwnPropertyDescriptors(value);
  const length = Object.getOwnPropertyDescriptor(value, 'length')?.value as unknown;
  if (typeof length !== 'number' || !Number.isSafeInteger(length) || length < 0 || length > maximum
    || Reflect.ownKeys(descriptors).length !== length + 1) invalid();
  const refs: Readonly<SourceRef>[] = [], ids = new Set<string>();
  for (let i = 0; i < length; i++) {
    const d = descriptors[String(i)];
    if (!d || !Object.hasOwn(d, 'value') || !d.enumerable) invalid();
    const ref = record(d.value, ['id', 'revision']), id = identifier(ref.id), revision = ref.revision;
    if (typeof revision !== 'number' || !Number.isSafeInteger(revision) || revision < 1 || ids.has(id)) invalid();
    ids.add(id); refs.push(Object.freeze({ id, revision }));
  }
  return Object.freeze(refs);
}
function snapshotDependencies(snapshot: RetrievalSnapshot): readonly Readonly<SourceRef>[] {
  return Object.freeze([...new Map(snapshot.selected.flatMap(item => [
    { id: item.memory.id, revision: item.memory.revision }, ...item.memory.sourceRefs
  ]).map(ref => [JSON.stringify([ref.id, ref.revision]), Object.freeze({ id: ref.id, revision: ref.revision })])).values()]);
}
function refsWithin(refs: readonly Readonly<SourceRef>[], allowed: readonly Readonly<SourceRef>[]): boolean {
  return refs.every(ref => allowed.some(item => item.id === ref.id && item.revision === ref.revision));
}
function grant(value: unknown): ReceiptContextBinding['contextGrant'] {
  const g = record(value, ['purpose', 'refs', 'read', 'choiceUse'], ['disclosure']);
  if (g.purpose !== 'PUBLISHED_MEMORY_FOR_EXPLICIT_LIVE_CHOICE' || g.read !== true || g.choiceUse !== true
    || (g.disclosure !== undefined && g.disclosure !== 'NONE' && g.disclosure !== 'BOUND_ROUTE')) invalid();
  return Object.freeze({ purpose: g.purpose, refs: grantedRefs(g.refs), read: true, choiceUse: true, disclosure: g.disclosure ?? 'NONE' });
}
type GrantControl = Pick<PublishedMemoryLiveChoiceHost, 'select' | 'replaceContextGrant' | 'readRecallCandidates' | 'inspectRecallCandidates'
  | 'retainWorkingStateContinuation' | 'inspectWorkingStateContinuation' | 'clearWorkingStateContinuation'>;

export function createPublishedMemoryLiveChoiceHost(config: PublishedMemoryLiveChoiceConfig): PublishedMemoryLiveChoiceHost {
  return createMemoryHost(config, null) as PublishedMemoryLiveChoiceHost;
}

/** Internal trusted composition only; neither public config accepts arbitrary lifecycle hooks. */
export type AnchoredMemoryLifecycle = Readonly<{
  limits: RequestCallLimits;
  claim(requestId: string, fingerprint: string): void;
  completeNoOutput(requestId: string): void;
  unknown(requestId: string): void;
}>;
/** Internal adapter supplied by the worker-backed factory. Its inputs stay inside that original host. */
export type AnchoredReceiptComposition = Readonly<{
  bind(host: LiveChoiceReceiptContextConfig['host'], binding: ReceiptContextBinding, episode: AnchoredReceiptEpisode): void;
  open?(host: LiveChoiceReceiptContextConfig['host']): AnchoredLiveChoiceReceiptContext;
}>;
export type AnchoredPublishedMemoryComposition = Omit<AnchoredMemoryChoiceEngine, 'receiptEpisode' | 'advanceReceiptGeneration' | 'retirePrivateNote'> & GrantControl;
export function createAnchoredPublishedMemoryComposition(config: PublishedMemoryLiveChoiceConfig,
  lifecycle: AnchoredMemoryLifecycle, receipts?: AnchoredReceiptComposition): AnchoredPublishedMemoryComposition {
  return createMemoryHost(config, lifecycle, null, receipts) as AnchoredPublishedMemoryComposition;
}
export type AnchoredPublishedMemoryDeliveryComposition = Omit<AnchoredMemoryDeliveryEngine, 'receiptEpisode' | 'advanceReceiptGeneration' | 'retirePrivateNote' | 'sevenObservationState' | 'fenceImageControlReentry' | 'considerSevenForExpression' | 'considerSevenForBodyRateExpression' | 'bodyHandoffCurrent'> & GrantControl;
export function createAnchoredPublishedMemoryDeliveryComposition(config: PublishedMemoryLiveChoiceConfig,
  lifecycle: AnchoredMemoryLifecycle, delivery: AnchoredDeliveryLifecycle, receipts?: AnchoredReceiptComposition,
  recall?: SelectedTextRecallBinding, imageWorker?:AnchoredImageWorkerBinding, expression?: NativeExpressionBinding): AnchoredPublishedMemoryDeliveryComposition {
  return createMemoryHost(config, lifecycle, delivery, receipts, recall, imageWorker, expression) as AnchoredPublishedMemoryDeliveryComposition;
}

function createMemoryHost(config: PublishedMemoryLiveChoiceConfig, lifecycle: AnchoredMemoryLifecycle | null,
  delivery: AnchoredDeliveryLifecycle | null = null, receipts?: AnchoredReceiptComposition, recall?: SelectedTextRecallBinding,
  imageWorker?:AnchoredImageWorkerBinding, expression?: NativeExpressionBinding) {
  let pws: PrivateWorkingState | null = null;
  let engine: PublishedMemoryChoiceEngine | AnchoredMemoryChoiceEngine | AnchoredMemoryDeliveryEngine | null = null;
  let closed = false, selecting = false;
  let operationStamp = {}, grantGeneration = {};
  let candidates: { handle: RecallCandidates; generation: object; refs: readonly Readonly<SourceRef>[]; cognitive?: true } | null = null;
  const close = (): void => {
    operationStamp = {}; candidates = null;
    if (closed) { if (delivery !== null) engine?.close(); return; }
    closed = true; pws?.close(); engine?.close();
  };
  try {
    const c = record(config, ['vault', 'run', 'identity', 'service', 'route', 'contextGrant',
      'raw', 'resources', 'memory', 'timeoutMs'], ['clock', 'hostVoiceCollection', 'bodyChoice', 'cognitiveCycle']);
    const setup = c.cognitiveCycle === undefined ? null : captureCognitiveCycleSetupConfig(c.cognitiveCycle as CognitiveCycleSetupConfig);
    const selfFactory = setup?.selfFactory;
    let selfBinding: CognitiveSelfFactoryResult | null = null;
    let cognitive = setup === null || selfFactory !== undefined ? null : createCognitiveCycleRuntime(setup as CognitiveCycleConfig);
    if (setup !== null && (delivery === null || !receipts?.open || c.hostVoiceCollection !== undefined)) invalid();
    let cognitiveReceipts: AnchoredLiveChoiceReceiptContext | null = null;
    let cognitiveReceiptRefreshPending = false;
    if (Object.hasOwn(c, 'bodyChoice') && (delivery === null || c.bodyChoice === null || typeof c.bodyChoice !== 'object')) invalid();
    const hostVoice = Object.hasOwn(c, 'hostVoiceCollection')
      ? captureHostVoiceDeclaration(c.hostVoiceCollection as HostVoiceCollection) : null;
    const rateBinding = expression?.bodyRate;
    if (rateBinding !== undefined && (delivery === null || hostVoice !== null || !Object.hasOwn(c, 'bodyChoice'))) invalid();
    const i = record(c.identity, IDENTITY);
    const identity = Object.freeze({ tenantId: identifier(i.tenantId), subjectId: identifier(i.subjectId),
      personaId: identifier(i.personaId), relationshipId: identifier(i.relationshipId) });
    if (hostVoice !== null && (['tenantId', 'subjectId', 'personaId'] as const).some(key =>
      hostVoice.identity[key] !== identity[key])) invalid();
    if (c.resources === null || typeof c.resources !== 'object' || isProxy(c.resources)
      || Object.getPrototypeOf(c.resources) !== InteractionResources.prototype) invalid();
    // Capture before any supplied service/store callback can replace the resource fields.
    const permits = ['calls', 'transport', 'neural'].map(key => {
      const d = Object.getOwnPropertyDescriptor(c.resources, key);
      if (!d || !Object.hasOwn(d, 'value')) invalid();
      return d.value as RawOperationPermit;
    });
    if (c.vault === null || typeof c.vault !== 'object' || isProxy(c.vault)
      || Object.getPrototypeOf(c.vault) !== AnchoredVault.prototype) invalid();
    const getStore = Object.getOwnPropertyDescriptor(AnchoredVault.prototype, 'store')!.get!;
    const getWall = Object.getOwnPropertyDescriptor(AnchoredVault.prototype, 'receiptWallTime')!.get!;
    const getHead = Object.getOwnPropertyDescriptor(AnchoredVault.prototype, 'head')!.get!;
    const readWindow = MemoryStore.prototype.receiptSourceWindow;
    const store = Reflect.apply(getStore, c.vault, []) as MemoryStore;
    if (isProxy(store) || Object.getPrototypeOf(store) !== MemoryStore.prototype) invalid();
    const r = record(c.route, ['lease', 'senderId', 'channelId', 'decide', 'takeInput', 'express']);
    for (const key of ['decide', 'takeInput', 'express']) if (typeof r[key] !== 'boolean') invalid();
    const route = Object.freeze({ lease: identifier(r.lease), senderId: identifier(r.senderId), channelId: identifier(r.channelId),
      decide: r.decide as boolean, takeInput: r.takeInput as boolean, express: r.express as boolean });
    if (lifecycle !== null && route.express !== (delivery !== null)) invalid();
    const decoded = decodeLiveBind({ run: c.run, routeLease: route.lease, readCurrent: temporary });
    if (decoded === null) invalid();
    const run = decoded.run;
    let contextGrant = grant(c.contextGrant), refs = contextGrant.refs, disclosure = contextGrant.disclosure;
    const scopeCurrent = (): boolean => {
      if (closed) return false;
      try {
        MemoryStore.prototype.validateRun.call(store, run);
        const scope = MemoryStore.prototype.scope.call(store, run.id);
        if (scope.id !== run.id || scope.generation !== run.generation || scope.consentRevision !== run.consentRevision
          || scope.runtimeEpoch !== run.runtimeEpoch || IDENTITY.some(key => scope[key] !== identity[key])) {
          close(); return false;
        }
        return !closed;
      } catch { close(); return false; }
    };
    if (!scopeCurrent()) invalid();
    const voiceOwner = hostVoice === null ? null : Object.freeze(MemoryStore.prototype.scope.call(store, run.id));
    if (hostVoice !== null && (voiceOwner === null || (['tenantId', 'subjectId', 'personaId'] as const).some(key =>
      voiceOwner[key] !== hostVoice.identity[key]))) invalid();
    const readCurrent = (binding: LiveBinding, phase: LivePhase | 'DECIDE'): LiveAuthority => {
      if (!scopeCurrent()) return { kind: 'denied', reason: 'SCOPE_REVOKED' };
      if (binding.routeLease !== route.lease || binding.senderId !== route.senderId || binding.channelId !== route.channelId
        || binding.run.id !== run.id || binding.run.generation !== run.generation
        || binding.run.consentRevision !== run.consentRevision || binding.run.runtimeEpoch !== run.runtimeEpoch
        || binding.run.artifactId !== run.artifactId) { close(); return { kind: 'denied', reason: 'ROUTE_REVOKED' }; }
      if ((phase === 'DECIDE' && !route.decide) || (phase === 'TAKE_INPUT' && !route.takeInput)
        || (phase === 'OUTPUT' && !route.express)) return temporary();
      return { kind: 'current', binding };
    };
    pws = createPrivateWorkingStateForRun({ store, run,
      identity, validateCurrent: context => scopeCurrent() && (context.slots === null || ROLES.every(role => {
        const selected = context.slots![role];
        return selected === null || refs.some(ref => ref.id === selected.id && ref.revision === selected.revision);
      })),
    });
    const working = pws;
    /** Validate only explicit published refs and their required source closure. No scope search. */
    const validateRefs = (requested: readonly SourceRef[], stamp: object): RetrievalSnapshot => {
      if (!scopeCurrent() || stamp !== operationStamp) throw new PublishedMemoryLiveChoiceHostError('SELECTION_REFUSED');
      const observed = MemoryStore.prototype.retrievalSnapshotForRun.call(store, run, requested.map(ref => ({ ...ref })));
      const window = Reflect.apply(readWindow, store, [run, requested]) as ReturnType<MemoryStore['receiptSourceWindow']>;
      const wall = Reflect.apply(getWall, c.vault, []) as AnchoredVault['receiptWallTime'];
      const now = wall?.();
      if (stamp !== operationStamp || closed || observed.selected.length !== requested.length
        || ((requested.length !== 0 || run.artifactId !== null) && (now === undefined || !Number.isSafeInteger(now)
          || now < observed.asOf || now < window.asOf || (window.expiresAt !== null && now >= window.expiresAt))))
        throw new PublishedMemoryLiveChoiceHostError('SELECTION_REFUSED');
      return observed;
    };
    /** Only this native composition possesses the original worker's vault/run. The factory is
     * a trusted constructor, not a new grant; both its declared and returned sources stay bounded. */
    const bindSelf = (requested: readonly Readonly<SourceRef>[], stamp: object): CognitiveSelfFactoryResult => {
      const dependencyRefs = snapshotDependencies(validateRefs(requested, stamp));
      const result = record(selfFactory!(Object.freeze({ vault: c.vault as AnchoredVault, run, identity,
        grantedRefs: requested, dependencyRefs })), ['self', 'dependencyRefs']);
      if (typeof result.self !== 'function' || isProxy(result.self)) invalid();
      const declared = grantedRefs(result.dependencyRefs, dependencyRefs.length);
      const after = snapshotDependencies(validateRefs(requested, stamp));
      if (!refsWithin(declared, dependencyRefs) || !refsWithin(declared, after)) invalid();
      return Object.freeze({ self: result.self as CognitiveCycleConfig['self'], dependencyRefs: declared });
    };
    if (selfFactory !== undefined) {
      selecting = true;
      try { selfBinding = bindSelf(refs, operationStamp); }
      finally { selecting = false; }
      const { selfFactory: _factory, ...runtimeConfig } = setup!;
      cognitive = createCognitiveCycleRuntime({ ...runtimeConfig, self: () => {
        const binding = selfBinding, generation = grantGeneration, stamp = operationStamp;
        if (binding === null || closed) invalid();
        const value = captureCognitiveSelfSnapshot(binding.self());
        if (value === null || typeof value !== 'object' || isProxy(value)
          || ![Object.prototype, null].includes(Object.getPrototypeOf(value))) invalid();
        const sources = Object.getOwnPropertyDescriptor(value, 'sourceRefs');
        if (!sources || !Object.hasOwn(sources, 'value') || !sources.enumerable
          || !refsWithin(grantedRefs(sources.value, binding.dependencyRefs.length), binding.dependencyRefs)) invalid();
        validateRefs(refs, stamp);
        if (binding !== selfBinding || generation !== grantGeneration || stamp !== operationStamp || closed) invalid();
        return value;
      } } as CognitiveCycleConfig);
    }
    const engineConfig = { service: c.service as ChatHttpService, run, routeLease: route.lease,
      readCurrent, raw: c.raw as RawTextPort, resources: c.resources as InteractionResources,
      memory: c.memory as LinuxMemoryAdmission, timeoutMs: c.timeoutMs as number,
      ...(c.clock === undefined ? {} : { clock: c.clock as () => number }) };
    const capture = (selection: WorkingStateSelection, receipt?: AnchoredLiveChoiceReceiptContext,
      protocol?: typeof SEVEN_PROTOCOL | typeof PRIVATE_NOTE_PROTOCOL | typeof RATE_CHOICE_PROTOCOL | typeof DECISION_PROTOCOL | typeof EFFECTOR_DECISION_PROTOCOL, query?: RecallQuery, bodyRequested = false): PublishedMemoryCycleContext => {
      const privateNote = protocol === PRIVATE_NOTE_PROTOCOL, seven = protocol !== undefined;
      const cognitiveRequested = protocol === DECISION_PROTOCOL || protocol === EFFECTOR_DECISION_PROTOCOL;
      if (cognitiveRequested && cognitive === null) invalid();
      if (privateNote && (hostVoice !== null || receipt !== undefined)) invalid();
      if (bodyRequested && (hostVoice !== null || receipt !== undefined || query !== undefined || privateNote)) invalid();
      const generation = grantGeneration, stamp = operationStamp, capturedRefs = refs;
      const selected = working.read(selection), originalMemory = encodePublishedMemoryContext(selected);
      const memory = hostVoice === null ? originalMemory : appendHostVoiceDeclaration(hostVoice, voiceOwner!, originalMemory);
      const needsWindow = cognitiveRequested || privateNote || ((protocol === SEVEN_PROTOCOL || protocol === RATE_CHOICE_PROTOCOL) && (memory.nonempty || run.artifactId !== null));
      const wall = needsWindow ? Reflect.apply(getWall, c.vault, []) as AnchoredVault['receiptWallTime'] : null;
      if (needsWindow && !wall) invalid();
      const window = needsWindow ? Reflect.apply(readWindow, store, [run, cognitiveRequested ? capturedRefs : refs.filter(ref => Object.values(selected.slots).some(slot =>
        slot?.memory.id === ref.id && slot.memory.revision === ref.revision))]) : null;
      const expressionRefs = Object.freeze(ROLES.flatMap(role => {
        const ref = selected.slots[role]?.memory;
        return ref ? [Object.freeze({ id: ref.id, revision: ref.revision })] : [];
      }).filter((ref, index, all) => all.findIndex(other => other.id === ref.id) === index));
      const selectedAsOf = selected.asOf;
      const cognitiveSnapshot = cognitiveRequested ? validateRefs(capturedRefs, stamp) : null;
      const expressionTime = () => {
        if (closed || generation !== grantGeneration || stamp !== operationStamp || !window || !wall) return false;
        const at = wall(); // Original passive wall reader; not the speech monotonic clock.
        return Number.isSafeInteger(at) && at >= window.asOf && at >= selectedAsOf
          && (window.expiresAt === null || at < window.expiresAt);
      };
      const boundRecall = seven && query !== undefined && recall?.available() === true;
      if (privateNote && query !== undefined && !boundRecall) invalid();
      return Object.freeze({ memory, allowInput: privateNote || (bodyRequested && !cognitiveRequested) ? false : route.takeInput,
        ...(!seven ? {} : { expression: Object.freeze({ refs: expressionRefs,
          noteExpression: protocol === EFFECTOR_DECISION_PROTOCOL && disclosure === 'BOUND_ROUTE' && route.express,
          ...(!privateNote && !cognitiveRequested ? {} : { noteBinding: createHash('sha256').update(JSON.stringify({
            protocol, run, identity, route, contextGrant, publishedMemory: memory.payload,
            recall: boundRecall ? query : null, selectedAsOf, window }), 'utf8').digest('hex') }),
          timeCurrent: expressionTime,
          current() {
            if (!expressionTime() || (privateNote && boundRecall && recall?.available() !== true)) return false;
            // Validate this original selected source closure, never the mutable latest PWS selection.
            validateRefs(cognitiveRequested ? capturedRefs : expressionRefs, stamp);
            return expressionTime() && (!privateNote || !boundRecall || recall?.available() === true);
          },
        }) }),
        allowOutput: ((cognitiveRequested ? !bodyRequested && capturedRefs.length === 0 : !bodyRequested && !memory.nonempty && receipt === undefined && !boundRecall) || disclosure === 'BOUND_ROUTE')
          && (!cognitiveRequested || cognitive?.evaluationRequiresBoundRoute !== true || disclosure === 'BOUND_ROUTE'),
        ...(cognitiveSnapshot === null ? {} : { cognitive: Object.freeze({ run, asOf: cognitiveSnapshot.asOf,
          ...(setup?.selfContext === true ? { working: Object.freeze({ view: selected, expiresAtMs: window!.expiresAt }) } : {}),
          refs: capturedRefs, memories: Object.freeze(cognitiveSnapshot.selected.map(item => item.memory)),
          ...(setup?.recall?.strategy !== 'concept-q-v2' ? {} : { conceptSnapshot: cognitiveSnapshot }),
          dependencyRefs: snapshotDependencies(cognitiveSnapshot),
          ...(setup?.memoryFeeling === undefined ? {} : { memoryFeeling: Object.freeze({ selected: cognitiveSnapshot.selected,
            window: Object.freeze({ asOf: window!.asOf, expiresAt: window!.expiresAt }) }) }),
          timeCurrent: expressionTime,
          current() { if (!expressionTime()) return false; validateRefs(capturedRefs, stamp); return expressionTime(); },
          complete(found: readonly Readonly<SourceRef>[]): RecallCandidates {
            if (!expressionTime() || found.length > 4 || found.some(ref => !capturedRefs.some(allowed => allowed.id === ref.id && allowed.revision === ref.revision))) invalid();
            validateRefs(capturedRefs, stamp);
            if (!expressionTime()) invalid();
            const handle = Object.freeze(Object.create(null)) as RecallCandidates;
            candidates = { handle, generation, refs: found, cognitive: true }; return handle;
          },
        }) }),
        ...(!boundRecall ? {} : { recall: Object.freeze({ query,
          execute(): readonly Readonly<SourceRef>[] {
            candidates = null;
            if (generation !== grantGeneration || stamp !== operationStamp || !recall.available()) invalid();
            let found: readonly Readonly<SourceRef>[];
            try { found = recall.recall(query, capturedRefs); }
            catch (error) { if (!recall.available()) close(); throw error; }
            if (generation !== grantGeneration || stamp !== operationStamp || !recall.available()) invalid();
            return found;
          },
          complete(found: readonly Readonly<SourceRef>[]): RecallCandidates {
            if (generation !== grantGeneration || stamp !== operationStamp || !recall.available()
              || found.length > query.limit || found.some(ref => !capturedRefs.some(allowed => allowed.id === ref.id && allowed.revision === ref.revision))) invalid();
            validateRefs(capturedRefs, stamp);
            if (generation !== grantGeneration || !recall.available()) invalid();
            const handle = Object.freeze(Object.create(null)) as RecallCandidates;
            candidates = { handle, generation, refs: found };
            return handle;
          },
        }) }),
        validateCurrent: () => {
          if (generation !== grantGeneration || stamp !== operationStamp
            || (privateNote && boundRecall && recall?.available() !== true)) return false;
          const current = working.read(selection);
          if (cognitiveRequested) validateRefs(capturedRefs, stamp);
          if (generation !== grantGeneration || stamp !== operationStamp) return false;
          if (!window) return true;
          const now = wall!();
          return Number.isSafeInteger(now) && now >= window.asOf && now >= current.asOf && (window.expiresAt === null || now < window.expiresAt);
        } });
    };
    const anchoredLifecycle: AnchoredChoiceLifecycle | null = lifecycle === null ? null : Object.freeze({
        claim(requestId: string, intent: Parameters<AnchoredChoiceLifecycle['claim']>[1]): void {
          if(intent.image!==undefined){
            const purpose='anchored-static-image';
            const fingerprint=createHash('sha256').update(JSON.stringify({version:1,purpose,run,identity,route,
              binding:intent.binding,mode:intent.mode,contextGrant,publishedMemory:intent.memory.payload,
              image:intent.image,limits:lifecycle.limits,timeoutMs:engineConfig.timeoutMs}),'utf8').digest('hex');
            lifecycle.claim(requestId,purpose+'-v1:'+fingerprint);return;
          }
          // Only fixed semantic data: no opaque selection identity, asOf clock or raw/model claims.
          // Keep the old no-output object and prefix exactly unchanged for existing claims.
          const purpose = delivery === null ? 'anchored-published-memory-no-output' : 'anchored-published-memory-live-delivery';
          const fingerprint = createHash('sha256').update(JSON.stringify({ version: 1,
            purpose, run, identity, route, binding: intent.binding, mode: intent.mode,
            ...(intent.protocol === undefined ? {} : { protocol: intent.protocol }),
            ...(intent.cognitive === undefined ? {} : { cognitive: intent.cognitive }),
            ...(intent.recall === undefined ? {} : { recall: intent.recall }),
            ...(intent.privateNote === undefined ? {} : { privateNote: intent.privateNote }),
            ...(intent.bodyObservation === undefined ? {} : { bodyObservation: intent.bodyObservation }),
            ...(intent.bodyRate === undefined ? {} : { bodyRate: intent.bodyRate }),
            contextGrant,
            publishedMemory: intent.memory.payload,
            ...(intent.previousReceipt === undefined ? {} : { previousReceipt: intent.previousReceipt }),
            limits: lifecycle.limits, timeoutMs: engineConfig.timeoutMs,
          }), 'utf8').digest('hex');
          lifecycle.claim(requestId, purpose + '-v1:' + fingerprint);
        },
        completeNoOutput: (requestId: string) => lifecycle.completeNoOutput(requestId),
        unknown: (requestId: string) => lifecycle.unknown(requestId),
      });
    const image:AnchoredImageComposition|null=delivery===null||imageWorker===undefined?null:Object.freeze({
      capture(request:AnchoredImageOnceRequest,external:<T>(operation:()=>T)=>T) {
        imageWorker.assertCurrent();
        const generation=grantGeneration,stamp=operationStamp;
        const selected=working.read(request.selection),memory=encodePublishedMemoryContext(selected);
        const selectedRefs:SourceRef[]=[];
        for(const role of ROLES){
          const item=selected.slots[role];
          if(item&&!selectedRefs.some(ref=>ref.id===item.memory.id&&ref.revision===item.memory.revision))
            selectedRefs.push({id:item.memory.id,revision:item.memory.revision});
        }
        if(selectedRefs.length===0)invalid();
        const wall=Reflect.apply(getWall,c.vault,[]) as AnchoredVault['receiptWallTime'];
        if(wall===null)invalid();
        const scene=new SceneAuthorityService(store);
        let binding:SceneBinding|null=null,active=true,asOf=selected.asOf;
        let window:ReturnType<MemoryStore['receiptSourceWindow']>|null=null;
        const current=()=>active&&!closed&&generation===grantGeneration&&stamp===operationStamp;
        const cleanup=()=>{active=false;if(binding!==null)external(()=>Reflect.apply(sceneUnbind,scene,[binding]));};
        try{
          binding=external(()=>Reflect.apply(sceneBind,scene,[{epoch:{id:run.id,generation:run.generation,
            consentRevision:run.consentRevision},publishedRefs:selectedRefs,catalogJson:request.catalogJson}])) as SceneBinding;
          external(()=>Reflect.apply(sceneStage,scene,[binding,request.packetJson]));
          const consumer=external(()=>Reflect.apply(sceneRegister,scene,[binding])) as ReturnType<SceneAuthorityService['register']>;
          const reset=external(()=>Reflect.apply(scenePull,scene,[binding,consumer])) as ReturnType<SceneAuthorityService['pull']>;
          if(reset?.info.operation!=='reset')invalid();
          external(()=>Reflect.apply(sceneAck,scene,[binding,consumer,reset.frame]));
          const offered=external(()=>Reflect.apply(scenePull,scene,[binding,consumer])) as ReturnType<SceneAuthorityService['pull']>;
          if(offered?.info.operation!=='replace')invalid();
          const resolved=external(()=>Reflect.apply(sceneResolve,scene,[binding,consumer,offered.frame])) as ReturnType<SceneAuthorityService['resolve']>;
          if(!('data' in resolved)||resolved.data.sources.length===0||!current())invalid();
          const source=Object.freeze({service:scene,binding,consumer,frame:offered.frame});
          const context:PublishedMemoryCycleContext=Object.freeze({memory,allowInput:false,allowOutput:false,
            validateCurrent:()=>{
              if(!current())return false;
              const value=working.read(request.selection);
              asOf=value.asOf;
              return current();
            }});
          return Object.freeze({context,current,
            head:()=> (Reflect.apply(getHead,c.vault,[]) as AnchoredVault['head']).digest,
            refreshWindow:()=>{window=Reflect.apply(readWindow,store,[run,selectedRefs]) as ReturnType<MemoryStore['receiptSourceWindow']>;},
            wall,
            timeCurrent:(now:number)=>current()&&window!==null&&Number.isSafeInteger(now)&&now>=asOf&&now>=window.asOf&&
              (window.expiresAt===null||now<window.expiresAt),
            create:(permit:RawOperationPermit,timeoutMs:number,hooks:Parameters<AnchoredImageWorkerBinding['create']>[1])=>
              imageWorker.create({source,permit,requestJson:request.requestJson,bytes:request.bytes,timeoutMs},hooks),
            close:cleanup,
          });
        }catch(error){cleanup();throw error;}
      },
    });
    engine = anchoredLifecycle === null ? createLiveChoiceHostWithPublishedMemory(engineConfig, capture)
      : delivery === null ? createLiveChoiceHostWithAnchoredMemory(engineConfig, capture, anchoredLifecycle)
        : createLiveChoiceHostWithAnchoredDelivery(engineConfig, capture, anchoredLifecycle, delivery, recall !== undefined,image,
          Object.hasOwn(c, 'bodyChoice') ? c.bodyChoice as BodyChoiceContextConfig : null, rateBinding?.policy ?? null,
          cognitive === null ? null : { runtime: cognitive, readReceipt: () => {
            const read = cognitiveReceipts?.read(); return read?.kind === 'AVAILABLE' ? read.entries[0] ?? null : null;
          }, logicalSettled: () => refreshCognitiveReceipts() });
    const live = engine;
    // Refuse replacement during construction as well as retaining the original native instances.
    if (['calls', 'transport', 'neural'].some((key, index) =>
      Object.getOwnPropertyDescriptor(c.resources, key)?.value !== permits[index])) invalid();
    const active = Object.getOwnPropertyDescriptor(RawOperationPermit.prototype, 'active')!.get!;
    const idle = (): void => {
      if('fenceImageControlReentry' in live)live.fenceImageControlReentry();
      if (selecting) { operationStamp = {}; throw new PublishedMemoryLiveChoiceHostError('BUSY'); }
      const snapshot = live.snapshot();
      if (closed || snapshot.state === 'CLOSED') throw new PublishedMemoryLiveChoiceHostError('CLOSED');
      if (snapshot.state === 'PAUSED') throw new PublishedMemoryLiveChoiceHostError('PAUSED');
      if (snapshot.bodyMode === 'NORMAL_SLEEP') throw new PublishedMemoryLiveChoiceHostError('SELECTION_REFUSED');
      if (snapshot.logicalPending || snapshot.actualPending || permits.some(permit => Reflect.apply(active, permit, []) === true))
        throw new PublishedMemoryLiveChoiceHostError('BUSY');
    };
    /** The module receives a fresh declaration from this native grant generation, never launch config.
     * Its return stays as-of; a callback after a committed retain/clear cannot undo that durable write. */
    const continueWorkingState = <T>(action: (currentGrant: WorkingStateContinuationGrant) => T): T => {
      idle();
      const stamp = operationStamp, generation = grantGeneration;
      const currentGrant: WorkingStateContinuationGrant = Object.freeze({ purpose: contextGrant.purpose,
        refs, read: true, choiceUse: true });
      const check = (): void => {
        const state = live.snapshot();
        if (stamp !== operationStamp || generation !== grantGeneration || closed || state.state === 'CLOSED' || state.state === 'PAUSED'
          || state.logicalPending || state.actualPending || permits.some(permit => Reflect.apply(active, permit, []) === true))
          throw new PublishedMemoryLiveChoiceHostError('CONTINUATION_REFUSED');
      };
      selecting = true;
      try {
        // The original continuation module checks run, identity and artifact authority
        // using metadata. scopeCurrent() would materialize unrelated artifact bodies.
        check();
        const result = action(currentGrant);
        check();
        return result;
      } finally { selecting = false; }
    };
    const refreshCognitiveReceipts = (): void => {
      if (!cognitiveReceiptRefreshPending || cognitive === null || selecting) return;
      const snapshot = live.snapshot();
      if (snapshot.logicalPending || snapshot.state === 'PAUSED' || snapshot.state === 'CLOSED') return;
      const episode = live.advanceReceiptGeneration();
      if (receipts && episode !== null) receipts.bind(host, Object.freeze({ run, identity, route, contextGrant }), episode);
      const next = receipts!.open!(host);
      cognitiveReceipts?.close(); cognitiveReceipts = next; cognitiveReceiptRefreshPending = false;
    };
    const host = Object.freeze({
      openBudgetView: () => live.openBudgetView(),
      ...(live.readSelfContext === undefined ? {} : { readSelfContext: () => selecting || closed ? null : live.readSelfContext!() }),
      retainWorkingStateContinuation(slots: WorkingStateSlots): WorkingStateContinuationRetained {
        return continueWorkingState(contextGrant => retainContinuation({ vault: c.vault as AnchoredVault, run, identity, contextGrant, slots }));
      },
      inspectWorkingStateContinuation(): WorkingStateContinuationInspection {
        return continueWorkingState(contextGrant => inspectContinuation({ vault: c.vault as AnchoredVault, run, identity, contextGrant }));
      },
      clearWorkingStateContinuation(): WorkingStateContinuationCleared {
        return continueWorkingState(() => clearContinuation({ vault: c.vault as AnchoredVault, run, identity }));
      },
      replaceContextGrant(next: PublishedMemoryLiveChoiceConfig['contextGrant'],
        narrowFrom?: PublishedMemoryLiveChoiceConfig['contextGrant']): void {
        idle();
        const stamp = operationStamp;
        selecting = true;
        try {
          const replacement = grant(next);
          if (narrowFrom !== undefined) {
            const expected = grant(narrowFrom);
            if (expected.disclosure !== disclosure || replacement.disclosure !== disclosure
              || expected.refs.length !== refs.length || !refsWithin(expected.refs, refs)
              || !refsWithin(replacement.refs, refs)) throw new PublishedMemoryLiveChoiceHostError('GRANT_REFUSED');
          }
          validateRefs(replacement.refs, stamp);
          const replacementSelf = selfFactory === undefined ? null : bindSelf(replacement.refs, stamp);
          const snapshot = live.snapshot();
          if (stamp !== operationStamp || closed || snapshot.state === 'CLOSED' || snapshot.state === 'PAUSED'
            || snapshot.logicalPending || snapshot.actualPending || permits.some(permit => Reflect.apply(active, permit, []) === true))
            throw new PublishedMemoryLiveChoiceHostError('GRANT_REFUSED');
          // No callbacks between retiring the original selection and committing the new generation.
          working.retireSelection();
          contextGrant = replacement; refs = replacement.refs; disclosure = replacement.disclosure;
          if (selfFactory !== undefined) selfBinding = replacementSelf;
          grantGeneration = {}; candidates = null;
          const episode = live.advanceReceiptGeneration();
          if (receipts && episode !== null) receipts.bind(host, Object.freeze({ run, identity, route, contextGrant }), episode);
          if (cognitive) { cognitive.clear(); cognitiveReceipts?.close(); cognitiveReceipts = receipts!.open!(host); }
        } catch { throw new PublishedMemoryLiveChoiceHostError('GRANT_REFUSED'); }
        finally { selecting = false; }
      },
      readRecallCandidates(handle: RecallCandidates): readonly Readonly<SourceRef>[] {
        idle();
        const selected = candidates, stamp = operationStamp;
        if (selected === null || selected.handle !== handle || selected.generation !== grantGeneration)
          throw new PublishedMemoryLiveChoiceHostError('CANDIDATE_REFUSED');
        selecting = true;
        try {
          if (!selected.cognitive && recall?.available() !== true) throw new PublishedMemoryLiveChoiceHostError('CANDIDATE_REFUSED');
          validateRefs(refs, stamp);
          if (candidates !== selected || selected.generation !== grantGeneration || (!selected.cognitive && recall?.available() !== true))
            throw new PublishedMemoryLiveChoiceHostError('CANDIDATE_REFUSED');
          return selected.refs;
        } catch { candidates = null; throw new PublishedMemoryLiveChoiceHostError('CANDIDATE_REFUSED'); }
        finally { selecting = false; }
      },
      inspectRecallCandidates(handle: RecallCandidates): RecallCandidateInspection {
        idle();
        const selected = candidates, stamp = operationStamp;
        if (selected === null || selected.handle !== handle || selected.generation !== grantGeneration)
          throw new PublishedMemoryLiveChoiceHostError('CANDIDATE_REFUSED');
        selecting = true;
        try {
          if (!selected.cognitive && recall?.available() !== true) throw new PublishedMemoryLiveChoiceHostError('CANDIDATE_REFUSED');
          // Reuse the one full-grant snapshot from the original authority/TTL guard.
          // Return only this candidate's refs, in their original order; never search again.
          const snapshot = validateRefs(refs, stamp);
          const inspected = Object.freeze(selected.refs.map(ref => {
            const item = snapshot.selected.find(item => item.memory.id === ref.id && item.memory.revision === ref.revision);
            if (item === undefined) throw new PublishedMemoryLiveChoiceHostError('CANDIDATE_REFUSED');
            return item; // The native snapshot already deeply freezes memories and root references.
          }));
          const available = selected.cognitive === true || recall?.available() === true;
          if (stamp !== operationStamp || candidates !== selected || selected.generation !== grantGeneration || !available)
            throw new PublishedMemoryLiveChoiceHostError('CANDIDATE_REFUSED');
          return Object.freeze({ version: 1, asOf: snapshot.asOf, candidates: inspected });
        } catch { candidates = null; throw new PublishedMemoryLiveChoiceHostError('CANDIDATE_REFUSED'); }
        finally { selecting = false; }
      },
      select(slots: WorkingStateSlots): WorkingStateSelection {
        idle();
        if (cognitive === null) live.retirePrivateNote();
        selecting = true;
        try { return working.select(slots); }
        catch { throw new PublishedMemoryLiveChoiceHostError('SELECTION_REFUSED'); }
        finally { selecting = false; }
      },
      consider(selection: WorkingStateSelection | AnchoredLiveChoiceRequest) {
        if (selecting) { operationStamp = {}; working.pause(); return Promise.resolve(Object.freeze({ kind: 'NOT_STARTED', code: 'BUSY' })); }
        return lifecycle === null ? (live as PublishedMemoryChoiceEngine).consider(selection as WorkingStateSelection)
          : (live as AnchoredMemoryChoiceEngine).consider(selection as AnchoredLiveChoiceRequest);
      },
      ...(delivery === null ? {} : {
        detachBodyForRunChange(successorRun: RunTicket): ReturnType<BodyControlHostMethods['detachBodyForRunChange']> {
          if (selecting) return Object.freeze({ kind: 'NOT_DETACHED', reason: 'BUSY' });
          const result = (live as AnchoredMemoryDeliveryEngine).detachBodyForRunChange(successorRun);
          if (result.kind === 'DETACHED') close();
          return result;
        },
        enterNormalSleep(): ReturnType<BodyControlHostMethods['enterNormalSleep']> {
          const snapshot = live.snapshot();
          if (snapshot.bodyMode !== undefined && snapshot.bodyMode !== 'NORMAL_SLEEP' && snapshot.state !== 'CLOSED') {
            operationStamp = {}; candidates = null; working.pause();
          }
          return (live as AnchoredMemoryDeliveryEngine).enterNormalSleep();
        },
        wakeFromSleep(): ReturnType<BodyControlHostMethods['wakeFromSleep']> {
          const snapshot = live.snapshot();
          if (snapshot.bodyMode === 'NORMAL_SLEEP' && snapshot.state !== 'CLOSED' && snapshot.state !== 'PAUSED') {
            operationStamp = {}; candidates = null; working.pause();
          }
          return (live as AnchoredMemoryDeliveryEngine).wakeFromSleep();
        },
        advanceBodyControl(interval: Parameters<BodyControlHostMethods['advanceBodyControl']>[0]) {
          return (live as AnchoredMemoryDeliveryEngine).advanceBodyControl(interval);
        },
        considerObserved(request: AnchoredLiveChoiceRequest): Promise<ConsiderHostReturnObservation> {
          const deliveryEngine = live as AnchoredMemoryDeliveryEngine;
          if (selecting) {
            // Preserve the original ordinary-consider BUSY branch; never call the engine to observe it.
            const before = deliveryEngine.sevenObservationState();
            operationStamp = {}; working.pause();
            const after = deliveryEngine.sevenObservationState();
            return Promise.resolve(Object.freeze({ nativeResult: Object.freeze({ kind: 'NOT_STARTED', code: 'BUSY' }),
              publicText: null, raw: null, rawBinding: 'NOT_ENTERED', run: before.run, routeGeneration: before.routeGeneration,
              callsConsumedBefore: before.callsConsumed, callsConsumedAfter: after.callsConsumed,
              physicalPendingAtHostReturn: after.physicalPending }));
          }
          return deliveryEngine.considerObserved(request);
        },
        imageOnce(request:AnchoredImageOnceRequest):Promise<StaticImagePerceptionResult> {
          if(selecting){operationStamp={};working.pause();return Promise.resolve(Object.freeze({status:'NOT_STARTED',code:'BUSY'}));}
          return (live as AnchoredMemoryDeliveryEngine).imageOnce(request);
        },
        wakeOnce(request: WakeOpportunityRequest): Promise<WakeOpportunityResult> {
          if (selecting) { operationStamp = {}; working.pause(); return Promise.resolve(Object.freeze({ kind: 'NOT_STARTED', code: 'BUSY' })); }
          return (live as AnchoredMemoryDeliveryEngine).wakeOnce(request);
        },
        considerSeven(request: AnchoredLiveChoiceRequest) {
          if (selecting) { operationStamp = {}; working.pause(); return Promise.resolve(Object.freeze({ kind: 'NOT_STARTED' as const, code: 'BUSY' as const })); }
          return (live as AnchoredMemoryDeliveryEngine).considerSeven(request);
        },
        considerCognitive(request: import('./live-choice-host.ts').CognitiveCycleRequest) {
          if (selecting) { operationStamp = {}; working.pause(); return Promise.resolve(Object.freeze({ kind: 'NOT_STARTED' as const, code: 'BUSY' as const })); }
          return (live as AnchoredMemoryDeliveryEngine).considerCognitive(request);
        },
        considerSevenWithPrivateNote(request: PrivateNoteChoiceRequest): Promise<PrivateNoteCycleResult> {
          if (selecting) { operationStamp = {}; working.pause(); return Promise.resolve(Object.freeze({ kind: 'NOT_STARTED', code: 'BUSY' })); }
          return (live as AnchoredMemoryDeliveryEngine).considerSevenWithPrivateNote(request);
        },
        considerSevenWithBody(request: BodyChoiceRequest): Promise<SevenCycleResult> {
          if (selecting) { operationStamp = {}; working.pause(); return Promise.resolve(Object.freeze({ kind: 'NOT_STARTED', code: 'BUSY' })); }
          if (hostVoice !== null) return Promise.resolve(Object.freeze({ kind: 'NOT_STARTED', code: 'INVALID_REQUEST' }));
          return (live as AnchoredMemoryDeliveryEngine).considerSevenWithBody(request);
        },
        considerSevenObserved(request: AnchoredLiveChoiceRequest): Promise<SevenHostReturnObservation> {
          const deliveryEngine = live as AnchoredMemoryDeliveryEngine;
          if (selecting) {
            // This original branch never calls engine.considerSeven. Capture that actual refusal in place.
            const before = deliveryEngine.sevenObservationState();
            operationStamp = {}; working.pause();
            const after = deliveryEngine.sevenObservationState();
            return Promise.resolve(Object.freeze({ nativeResult: Object.freeze({ kind: 'NOT_STARTED', code: 'BUSY' }),
              publicText: null, raw: null, rawBinding: 'NOT_ENTERED', run: before.run, routeGeneration: before.routeGeneration,
              callsConsumedBefore: before.callsConsumed, callsConsumedAfter: after.callsConsumed,
              physicalPendingAtHostReturn: after.physicalPending }));
          }
          return deliveryEngine.considerSevenObserved(request);
        },
        reconcileReceipt(requestId: string): AnchoredLiveReceiptResult {
          if (selecting) { operationStamp = {}; working.pause(); return Object.freeze({ kind: 'UNKNOWN', code: 'BUSY' }); }
          return (live as AnchoredMemoryDeliveryEngine).reconcileReceipt(requestId);
        },
      }),
      pause(): void { operationStamp = {}; candidates = null; working.pause(); live.pause(); },
      resume(): void {
        const wasPaused = cognitive !== null && live.snapshot().state === 'PAUSED';
        operationStamp = {}; live.resume();
        if (wasPaused && live.snapshot().state === 'AWAY') {
          cognitiveReceiptRefreshPending = true; refreshCognitiveReceipts();
        }
      },
      close,
      snapshot: () => live.snapshot(),
    });
    if (expression && delivery !== null) expression.bind(async request => {
      if (selecting) {
        operationStamp = {}; working.pause();
        return Object.freeze({ nativeResult: Object.freeze({ kind: 'NOT_STARTED' as const, code: 'BUSY' as const }), expression: null });
      }
      return (live as AnchoredMemoryDeliveryEngine).considerSevenForExpression(request);
    });
    if (rateBinding && delivery !== null) rateBinding.bind(async request => {
      if (selecting) {
        operationStamp = {}; working.pause();
        return Object.freeze({ nativeResult: Object.freeze({ kind: 'NOT_STARTED' as const, code: 'BUSY' as const }), expression: null });
      }
      return (live as AnchoredMemoryDeliveryEngine).considerSevenForBodyRateExpression(request);
    });
    if (receipts && 'receiptEpisode' in live && live.receiptEpisode !== null)
      receipts.bind(host, Object.freeze({ run, identity, route, contextGrant }), live.receiptEpisode);
    if (cognitive) cognitiveReceipts = receipts!.open!(host);
    if (setup?.bodyControl?.handoff !== undefined && (!scopeCurrent()
      || !(live as AnchoredMemoryDeliveryEngine).bodyHandoffCurrent())) invalid();
    return host;
  } catch {
    close(); throw new PublishedMemoryLiveChoiceHostError('INVALID_CONFIG');
  }
}
