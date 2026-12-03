/** Trusted local text-instance entry (TEXT_INSTANCE_LAUNCHER_PROTOTYPE).
 * Explicit create or open of one custody-anchored identity, then one anchored worker, one public-delivery
 * host, one quotation control and one native TLS listener for that run. No fallback creation, ledger,
 * scheduler, retry or automatic reconciliation. Declarations never authenticate a person, model, endpoint
 * or device; the borrowed raw port and memory admission are trusted in-process dependencies. */
import { createServer } from 'node:https';
import { randomUUID } from 'node:crypto';
import type { Server } from 'node:https';
import { isIP } from 'node:net';
import type { Socket } from 'node:net';
import { isProxy } from 'node:util/types';
import type { NativeBudgetViewSource } from './native-budget-view.ts';
import type { CognitiveCycleSetupConfig } from './cognitive-cycle-runtime.ts';
import { captureCognitiveCycleSetupConfig } from './cognitive-cycle-runtime.ts';
import type { CognitiveCycleRequest, CognitiveCycleResult, BodyControlHostMethods } from './live-choice-host.ts';
import type { KeySet } from './anchored-codec.ts';
import { AnchoredVault } from './anchored-vault.ts';
import { createAnchoredLiveChoiceWorker, createAnchoredPublishedMemoryLiveDeliveryHost,
  createAnchoredLiveChoiceReceiptContext } from './anchored-published-memory-live-choice-host.ts';
import type { AnchoredLiveChoiceRequest, AnchoredLiveDeliveryResult, AnchoredLiveDeliverySnapshot, AnchoredLiveReceiptResult,
   AnchoredPublishedMemoryLiveDeliveryHost, AnchoredLiveChoiceReceiptContext, AnchoredLiveChoiceWorkerConfig } from './anchored-published-memory-live-choice-host.ts';
import { AnchoredSelectedTextControlError, createAnchoredSelectedTextControl } from './anchored-selected-text-control.ts';
import type { AnchoredSelectedTextControl } from './anchored-selected-text-control.ts';
import { createChatHttpService } from './chat-http-service.ts';
import type { ChatHttpService, ChatHttpInboxService, ChatParty } from './chat-http-service.ts';
import type { RunTicket, Scope, ScopeIdentity, SourceRef } from './contracts.ts';
import type { LinuxMemoryAdmission } from './linux-memory-admission.ts';
import type { SevenCycleResult, WakeOpportunityRequest, WakeOpportunityResult, AnchoredImageOnceRequest,
  PrivateNoteChoiceRequest, PrivateNoteCycleResult } from './live-choice-host.ts';
import type { NativeConsiderObservation, NativeConsiderObservationSnapshot, SevenObservationIntent, NativeSevenOpportunityObservation, NativeSevenObservationSnapshot } from './native-seven-observation-types.ts';
import { bindAnchoredImageWorker } from './static-image-perception.ts';
import type { AnchoredImageWorkerBinding, StaticImagePerceptionResult } from './static-image-perception.ts';
import type { RecallCandidates, RecallQuery } from './cognitive-seven-choice.ts';
import type { PublishedMemoryLiveChoiceConfig, RecallCandidateInspection } from './published-memory-live-choice-host.ts';
import type { WorkingStateContinuationRetained, WorkingStateContinuationInspection,
  WorkingStateContinuationCleared } from './working-state-continuation.ts';
import { LocalSqliteAuthority } from './local-sqlite-authority.ts';
import type { WorkingStateSelection, WorkingStateSlots } from './private-working-state.ts';
import type { RawTextPort } from './raw-text-http.ts';
import { MemoryStore } from './store.ts';
import { createTextInstanceInboxBridge, parseTextInstanceInboxConfig } from './text-instance-inbox-bridge.ts';
import type { TextInstanceInbox, TextInstanceInboxConfig } from './text-instance-inbox-bridge.ts';
import type { InboxIdentity } from './text-instance-inbox-journal.ts';
import { inboxId, inboxScope, inboxIdentity } from './text-instance-inbox-journal-format.ts';
import { SpeechController } from './speech-controller.ts';
import type { SpeechControllerOptions } from './speech-controller.ts';
import { projectSpeechMemoryCandidate } from './speech-memory-candidate.ts';
import type { SpeechMemoryCandidate } from './speech-memory-candidate.ts';
import { canonicalSpeech, prepareSpeechPlan, SPEECH_LIMITS, SpeechError, speechHash, validateSpeechProfile } from './speech-contract.ts';
import type { SpeechAuthority, SpeechPlan, SpeechProfile, SpeechOperation, SpeechCapabilities, OutputLease, ExecutionToken, TechnicalSpeechReceipt } from './speech-contract.ts';
import type { NativeCommittedExpression, NativeExpressionResult, NativeBodyRateExpressionResult,
  BodyRateCycleResult, BodyRatePolicy } from './live-choice-host.ts';
import { RATE_CHOICE_PROTOCOL } from './cognitive-rate-choice.ts';
import { inspectVoiceAssetCollection } from './voice-asset-contract.ts';
import type { HostVoiceCollection } from './voice-asset-contract.ts';
import type { BodyChoiceContextConfig } from './body-choice-context.ts';
import { createBodyChoiceContext } from './body-choice-context.ts';
import { passiveTimeReader, systemWall } from './passive-time.ts';
import type { BodyChoiceRequest } from './live-choice-host.ts';

declare const expressionBrand: unique symbol;
/** Same-owner, RAM-only identity. No body getter, serialized registration or delivery assertion. */
export type CommittedPublicExpression = Readonly<{ [expressionBrand]: true }>;
export type TextInstanceCommittedSpeechConfig = Readonly<{
  mode: 'synthetic-test';
  ports: Omit<SpeechControllerOptions, 'mode' | 'authority'> & Readonly<{
    authority: SpeechAuthority & Readonly<{ assurance: 'synthetic-only' }>;
  }>;
  fixed: Readonly<{ effectNamespaceId: string; hostId: string; hostGeneration: number;
    permissionId: string; permissionEpoch: number; contextRevision: number; profile: SpeechProfile;
    dispatchWithinMs: number; maxUtteranceMs: number }>;
  bodyRate?: BodyRatePolicy;
}>;
export type TextInstanceCommittedSpeech = Readonly<{
  /** receiptContext/selectedInbox are text-only in this slice; neither can issue an expression. */
  considerSevenWithExpression(request: TextInstanceSevenChoiceRequest, selectedInbox?: InboxIdentity):
    Promise<Readonly<{ nativeResult: SevenCycleResult; expression: CommittedPublicExpression | null }>>;
  considerSevenWithBodyRate(request: BodyChoiceRequest):
    Promise<Readonly<{ nativeResult: BodyRateCycleResult; expression: CommittedPublicExpression | null }>>;
  submitCommittedSpeech(expression: CommittedPublicExpression, signal?: AbortSignal): SpeechOperation;
  /** Read the original operation after stop/close; metadata only, never current-use permission. */
  observeMemoryCandidate(operation: SpeechOperation): Promise<SpeechMemoryCandidate>;
}>;

type Permission = 'admit' | 'publishQuote' | 'recall' | 'correct' | 'revoke';
export type TextInstanceConfig = Readonly<{
  mode: 'create' | 'open';
  /** Independently provisioned custody anchor. The entry only opens it, in both modes. */
  authority: Readonly<{ directory: string; authorityId: string; custodyDomain: string }>;
  /** Keys stay in memory; maxCalls is the vault's lifetime request budget (1-32) and must match on open. */
  vault: Readonly<{ directory: string; vaultId: string; identity: string; storageDomain: string; keys: KeySet; maxCalls: number }>;
  /** create: scopeId null. open: the scopeId returned by create, checked against all four identity fields. */
  scope: Readonly<{ identity: ScopeIdentity; scopeId: string | null }>;
  contact: Readonly<{ publicOrigin: string; sender: ChatParty; channel: ChatParty; routeLease: string; takeInput: boolean }>;
  /** host is an IP literal of a local interface; key and cert are PEM text held only in memory. */
  tls: Readonly<{ key: string; cert: string; host: string; port: number }>;
  quotation: Readonly<{ namespace: string; speakerId: string; permissions: Readonly<Record<Permission, boolean>
    & { publishInference?: boolean; publishReinterpretation?: boolean; revokeInference?: boolean }> }>;
  choice: Readonly<{ refs: readonly SourceRef[]; disclosure: 'NONE' | 'BOUND_ROUTE'; timeoutMs: number; hourly: number; daily: number }>;
  raw: RawTextPort;
  memory: LinuxMemoryAdmission;
  image?:AnchoredLiveChoiceWorkerConfig['image'];
  inbox?: TextInstanceInboxConfig;
  hostVoiceCollection?: HostVoiceCollection;
  bodyChoice?: BodyChoiceContextConfig;
  cognitiveCycle?: CognitiveCycleSetupConfig;
  committedSpeech?: TextInstanceCommittedSpeechConfig;
}>;
export type TextInstanceState = 'OPEN' | 'RUN_ENDED' | 'CLOSING' | 'CLOSED';
export type TextInstanceSnapshot = Readonly<{
  semantics: 'TEXT_INSTANCE_LAUNCHER_PROTOTYPE'; state: TextInstanceState; live: AnchoredLiveDeliverySnapshot;
}>;
/** physicalPendingAtClose: a raw request had not physically settled when close began. It stays held. */
export type TextInstanceCloseReport = Readonly<{ physicalPendingAtClose: boolean; live: AnchoredLiveDeliverySnapshot }>;
export type TextInstanceChoiceRequest = Omit<AnchoredLiveChoiceRequest, 'inbox' | 'recall'>;
export type TextInstanceSevenChoiceRequest = TextInstanceChoiceRequest & Readonly<{ recall?: RecallQuery }>;
export type TextInstanceImageRequest=AnchoredImageOnceRequest;
export type TextInstance = BodyControlHostMethods & Readonly<{
  descriptor: Readonly<{ mode: 'create' | 'open'; scopeId: string; origin: string }>;
  issuePairingCode(): Readonly<{ code: string; validForMs: number }>;
  revokeSessions(): void;
  openReceiptContext(): AnchoredLiveChoiceReceiptContext;
  openBudgetView(): NativeBudgetViewSource;
  select(slots: WorkingStateSlots): WorkingStateSelection;
  replaceContextGrant(next: PublishedMemoryLiveChoiceConfig['contextGrant']): void;
  readRecallCandidates(handle: RecallCandidates): readonly Readonly<SourceRef>[];
  inspectRecallCandidates(handle: RecallCandidates): RecallCandidateInspection;
  retainWorkingStateContinuation(slots: WorkingStateSlots): WorkingStateContinuationRetained;
  inspectWorkingStateContinuation(): WorkingStateContinuationInspection;
  clearWorkingStateContinuation(): WorkingStateContinuationCleared;
  consider(request: TextInstanceChoiceRequest): Promise<AnchoredLiveDeliveryResult>;
  considerObserved(request: TextInstanceChoiceRequest): Promise<NativeConsiderObservation>;
  wakeOnce(request: WakeOpportunityRequest): Promise<WakeOpportunityResult>;
  imageOnce(request:AnchoredImageOnceRequest):Promise<StaticImagePerceptionResult>;
  considerSeven(request: TextInstanceSevenChoiceRequest, selectedInbox?: InboxIdentity): Promise<SevenCycleResult>;
  considerCognitive(request: Omit<CognitiveCycleRequest, 'inbox'>, selectedInbox?: InboxIdentity): Promise<CognitiveCycleResult>;
  considerSevenWithPrivateNote(request: PrivateNoteChoiceRequest): Promise<PrivateNoteCycleResult>;
  considerSevenWithBody(request: BodyChoiceRequest): Promise<SevenCycleResult>;
  considerSevenObserved(request: TextInstanceSevenChoiceRequest, intent: SevenObservationIntent,
    selectedInbox?: InboxIdentity): Promise<NativeSevenOpportunityObservation>;
  considerInbox(request: TextInstanceChoiceRequest, identity: InboxIdentity): Promise<AnchoredLiveDeliveryResult>;
  inbox: TextInstanceInbox | null;
  committedSpeech?: TextInstanceCommittedSpeech;
  reconcileReceipt(requestId: string): AnchoredLiveReceiptResult;
  admitSelected(input: Parameters<AnchoredSelectedTextControl['admitSelected']>[0]): ReturnType<AnchoredSelectedTextControl['admitSelected']>;
  approveQuote(input: Parameters<AnchoredSelectedTextControl['approveQuote']>[0]): ReturnType<AnchoredSelectedTextControl['approveQuote']>;
  approveInference: AnchoredSelectedTextControl['approveInference'];
  approveReinterpretation: AnchoredSelectedTextControl['approveReinterpretation'];
  revokeInference: AnchoredSelectedTextControl['revokeInference'];
  recall: AnchoredSelectedTextControl['recall'];
  correctSource: AnchoredSelectedTextControl['correctSource'];
  revokeSource(input: Parameters<AnchoredSelectedTextControl['revokeSource']>[0]): void;
  pause(): void; resume(): void;
  snapshot(): TextInstanceSnapshot;
  close(): Promise<TextInstanceCloseReport>;
}>;
export type TextInstanceErrorCode = 'INVALID_CONFIG' | 'RAW_HELD' | 'CREATE_FAILED' | 'OPEN_FAILED' | 'LISTEN_FAILED' | 'CLOSE_FAILED' | 'INBOX_DISABLED';
/** reason is a fixed lower-layer code or one of the entry's own SCOPE_MISMATCH / VAULT_WITHOUT_SCOPE.
 * scopeId is set only once create has made the scope durable; open it with that id. */
export class TextInstanceError extends Error {
  readonly code: TextInstanceErrorCode;
  readonly reason: string | null;
  readonly scopeId: string | null;
  constructor(code: TextInstanceErrorCode, reason: string | null = null, scopeId: string | null = null) {
    super(code); this.name = 'TextInstanceError'; this.code = code; this.reason = reason; this.scopeId = scopeId;
  }
}

const IDENTITY = ['tenantId', 'subjectId', 'personaId', 'relationshipId'] as const;
const PERMISSIONS = ['admit', 'publishQuote', 'recall', 'correct', 'revoke'] as const;
const REASON = /^[A-Z][A-Z0-9_]{1,63}$/;
/** Original raw port / fixed image worker -> its launcher is open or physically pending. Identity only. */
const rawHolders = new WeakMap<object, () => boolean>();
const nativeConsiderObservations = new WeakMap<object, NativeConsiderObservationSnapshot>();
/** Only an actual ordinary invocation can issue this object; JSON/clones cannot register a source. */
export function readNativeConsiderObservation(observation: unknown): NativeConsiderObservationSnapshot | null {
  return observation !== null && typeof observation === 'object' ? nativeConsiderObservations.get(observation) ?? null : null;
}
const nativeSevenObservations = new WeakMap<object, NativeSevenObservationSnapshot>();
/** Only objects issued by an actual launcher invocation are readable; no serialized registration path. */
export function readNativeSevenOpportunityObservation(observation: unknown): NativeSevenObservationSnapshot | null {
  return observation !== null && typeof observation === 'object' ? nativeSevenObservations.get(observation) ?? null : null;
}
function observationIntent(value: unknown): SevenObservationIntent | null {
  try {
    const r = record(value, ['planId', 'protocolSha256', 'datasetSha256', 'opportunityId', 'promptId', 'languageId',
      'promptSha256', 'capId', 'maxTokens', 'nativeRequestId']);
    if (typeof r.planId !== 'string' || !/^scap-[0-9a-f]{64}$/.test(r.planId)
      || typeof r.opportunityId !== 'string' || !/^op-[0-9a-f]{64}$/.test(r.opportunityId)) return null;
    for (const key of ['protocolSha256', 'datasetSha256', 'promptSha256'])
      if (typeof r[key] !== 'string' || !/^[0-9a-f]{64}$/.test(r[key] as string)) return null;
    for (const key of ['promptId', 'nativeRequestId']) {
      const text = r[key];
      if (typeof text !== 'string' || text.length === 0 || Buffer.byteLength(text, 'utf8') > 128
        || /[\u0000-\u0020\u007f-\u009f]/u.test(text) || Buffer.from(text, 'utf8').toString('utf8') !== text) return null;
    }
    if (!['zh', 'en', 'ja'].includes(r.languageId as string)
      || !['cap256', 'cap512', 'cap1024'].includes(r.capId as string)
      || r.maxTokens !== ({ cap256: 256, cap512: 512, cap1024: 1024 } as Record<string, number>)[r.capId as string]) return null;
    return Object.freeze(r) as SevenObservationIntent;
  } catch { return null; }
}

function invalid(): never { throw new TextInstanceError('INVALID_CONFIG'); }
/** Exactly these own enumerable data properties: no proxy, accessor, symbol, extra key or foreign prototype. */
function record(value: unknown, keys: readonly string[], optional: readonly string[] = []): Record<string, unknown> {
  if (value === null || typeof value !== 'object' || isProxy(value)
    || ![Object.prototype, null].includes(Object.getPrototypeOf(value))) invalid();
  const descriptors = Object.getOwnPropertyDescriptors(value);
  if (keys.some(key => !Object.hasOwn(descriptors, key)) || Reflect.ownKeys(descriptors).some(key =>
    typeof key !== 'string' || ![...keys, ...optional].includes(key))) invalid();
  const copy: Record<string, unknown> = Object.create(null);
  for (const key of Object.keys(descriptors)) {
    const d = Object.hasOwn(descriptors, key) ? descriptors[key] : undefined;
    if (!d || !Object.hasOwn(d, 'value') || !d.enumerable) invalid();
    copy[key] = d.value;
  }
  return copy;
}
function identifier(value: unknown, maxBytes = 512): string {
  if (typeof value !== 'string' || value.trim() === '' || value.length > 128 || Buffer.byteLength(value, 'utf8') > maxBytes
    || Buffer.from(value, 'utf8').toString('utf8') !== value || /[\u0000-\u001f\u007f-\u009f]/u.test(value)) invalid();
  return value;
}
function bounded(value: unknown, max: number): string {
  if (typeof value !== 'string' || value.length === 0 || value.length > max || value.includes('\0')) invalid();
  return value;
}
function integer(value: unknown, min: number, max: number): number {
  if (typeof value !== 'number' || !Number.isSafeInteger(value) || value < min || value > max) invalid();
  return value;
}
function bytes(value: unknown): Uint8Array {
  if (value === null || typeof value !== 'object' || isProxy(value) || !(value instanceof Uint8Array)) invalid();
  return value;
}
function ownFunctions(value: unknown, keys: readonly string[]): void {
  if (value === null || typeof value !== 'object' || isProxy(value)) invalid();
  for (const key of keys) {
    const d = Object.getOwnPropertyDescriptor(value, key);
    if (!d || !Object.hasOwn(d, 'value') || typeof d.value !== 'function' || isProxy(d.value)) invalid();
  }
}
function party(value: unknown): ChatParty {
  const p = record(value, ['id', 'displayName']);
  return { id: identifier(p.id), displayName: bounded(p.displayName, 128) };
}
/** The host's own grant rules, including unique ids, so a bad grant never reaches storage. */
function refsOf(value: unknown): SourceRef[] {
  if (value === null || typeof value !== 'object' || isProxy(value) || !Array.isArray(value)
    || Object.getPrototypeOf(value) !== Array.prototype) invalid();
  const descriptors: Record<string, PropertyDescriptor> = Object.getOwnPropertyDescriptors(value);
  const length = Object.getOwnPropertyDescriptor(value, 'length')?.value as unknown;
  if (typeof length !== 'number' || length > 4 || Reflect.ownKeys(descriptors).length !== length + 1) invalid();
  const refs: SourceRef[] = [], ids = new Set<string>();
  for (let index = 0; index < length; index++) {
    const d = descriptors[String(index)];
    if (!d || !Object.hasOwn(d, 'value') || !d.enumerable) invalid();
    const r = record(d.value, ['id', 'revision']), id = identifier(r.id);
    if (ids.has(id)) invalid();
    ids.add(id); refs.push({ id, revision: integer(r.revision, 1, Number.MAX_SAFE_INTEGER) });
  }
  return refs;
}
/** Only a fixed uppercase code from a lower layer; never a message, path or input material. */
function reasonOf(error: unknown): string | null {
  if (error === null || typeof error !== 'object' || isProxy(error)) return null;
  const d = Object.getOwnPropertyDescriptor(error, 'code');
  const code = d !== undefined && Object.hasOwn(d, 'value') ? d.value as unknown : undefined;
  return typeof code === 'string' && REASON.test(code) ? code : null;
}

/** Capture actual code ports without invoking accessors or rereading mutable methods later. */
function portMember(value: unknown, key: string): unknown {
  if (!value || typeof value !== 'object' || isProxy(value)) invalid();
  let owner: object | null = value;
  while (owner !== null) {
    if (isProxy(owner)) invalid();
    const d = Object.getOwnPropertyDescriptor(owner, key);
    if (d) { if (!Object.hasOwn(d, 'value')) invalid(); return d.value; }
    owner = Object.getPrototypeOf(owner) as object | null;
  }
  invalid();
}
function portMethod<T extends (...args: never[]) => unknown>(owner: unknown, key: string): T {
  const fn = portMember(owner, key);
  if (typeof fn !== 'function' || isProxy(fn)) invalid();
  return ((...args: never[]) => Reflect.apply(fn, owner, args)) as T;
}
function parseCommittedSpeech(value: unknown, bodyChoice?: BodyChoiceContextConfig) {
  const c = record(value, ['mode', 'ports', 'fixed'], ['bodyRate']);
  // Refuse business/verification and fake durable labels before any port callback, listener or storage.
  if (c.mode !== 'synthetic-test') invalid();
  const p = record(c.ports, ['backend', 'gate', 'authority', 'sink', 'controllerBindingId'], ['ownerInstanceId', 'now']);
  if (portMember(p.authority, 'assurance') !== 'synthetic-only') invalid();
  const caps = record(portMember(p.backend, 'capabilities'), ['backendId', 'backendVersion', 'kind', 'profiles']);
  if (caps.kind !== 'synthetic' || !Array.isArray(caps.profiles) || isProxy(caps.profiles)
    || caps.profiles.length < 1 || caps.profiles.length > SPEECH_LIMITS.effects) invalid();
  const profileKeys = ['cognitiveBundleId','voiceBackendId','backendVersion','voiceProfileId','voiceTokenId',
    'voiceRevision','locale','rate','volume','style','deviceTokenId','transportProfileId'];
  const profiles: SpeechProfile[] = [];
  for (let i = 0; i < caps.profiles.length; i++) {
    const d = Object.getOwnPropertyDescriptor(caps.profiles, String(i));
    if (!d || !Object.hasOwn(d, 'value')) invalid();
    profiles.push(validateSpeechProfile(record(d.value, profileKeys)));
  }
  const capabilities: SpeechCapabilities = Object.freeze({ kind: 'synthetic',
    backendId: identifier(caps.backendId, 128), backendVersion: identifier(caps.backendVersion, 128), profiles: Object.freeze(profiles) });
  const f = record(c.fixed, ['effectNamespaceId','hostId','hostGeneration','permissionId','permissionEpoch',
    'contextRevision','profile','dispatchWithinMs','maxUtteranceMs']);
  const fixed = Object.freeze({ effectNamespaceId: identifier(f.effectNamespaceId,128), hostId: identifier(f.hostId,128),
    permissionId: identifier(f.permissionId,128),
    hostGeneration: integer(f.hostGeneration,0,Number.MAX_SAFE_INTEGER), permissionEpoch: integer(f.permissionEpoch,0,Number.MAX_SAFE_INTEGER),
    contextRevision: integer(f.contextRevision,0,Number.MAX_SAFE_INTEGER), profile: validateSpeechProfile(record(f.profile,profileKeys)),
    dispatchWithinMs: integer(f.dispatchWithinMs,1,300_000), maxUtteranceMs: integer(f.maxUtteranceMs,1,SPEECH_LIMITS.utteranceMs) });
  if (!profiles.some(profile => canonicalSpeech(profile) === canonicalSpeech(fixed.profile))) invalid();
  let bodyRate: BodyRatePolicy | null = null;
  if (Object.hasOwn(c, 'bodyRate')) {
    if (bodyChoice === undefined) invalid();
    const policy = record(c.bodyRate, ['profiles', 'bands']);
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
    const approved = list(policy.profiles, 21).map(value => {
      const profile = validateSpeechProfile(record(value, profileKeys));
      if (profile.voiceBackendId !== capabilities.backendId || profile.backendVersion !== capabilities.backendVersion
        || (Object.keys(fixed.profile) as (keyof SpeechProfile)[]).some(key => key !== 'rate' && profile[key] !== fixed.profile[key])
        || !profiles.some(candidate => canonicalSpeech(candidate) === canonicalSpeech(profile))) invalid();
      return Object.freeze({ ...profile, rate: profile.rate === 0 ? 0 : profile.rate });
    });
    if (new Set(approved.map(profile => profile.rate)).size !== approved.length) invalid();
    approved.sort((a, b) => a.rate - b.rate);
    let last = -Infinity;
    const bands = list(policy.bands, 16).map(value => {
      const band = record(value, ['upTo', 'maxRate']), upTo = band.upTo;
      if (typeof upTo !== 'number' || !Number.isFinite(upTo) || upTo <= last) invalid();
      const maxRate = integer(band.maxRate, -10, 10); last = upTo;
      return Object.freeze({ upTo, maxRate: maxRate === 0 ? 0 : maxRate });
    });
    if (last < bodyChoice.channel.high) invalid();
    bodyRate = Object.freeze({ profiles: Object.freeze(approved), bands: Object.freeze(bands) });
  }
  const a = p.authority as SpeechAuthority, output = portMember(a,'output'), claims = portMember(a,'claims');
  const authority: SpeechAuthority = Object.freeze({ assurance: 'synthetic-only',
    output: Object.freeze({ acquire: portMethod<SpeechAuthority['output']['acquire']>(output,'acquire'),
      isCurrent: portMethod<SpeechAuthority['output']['isCurrent']>(output,'isCurrent'),
      release: portMethod<SpeechAuthority['output']['release']>(output,'release'), block: portMethod<SpeechAuthority['output']['block']>(output,'block') }),
    claims: Object.freeze({ claim: portMethod<SpeechAuthority['claims']['claim']>(claims,'claim') }) });
  const options: SpeechControllerOptions = Object.freeze({ mode: 'synthetic-test', authority,
    controllerBindingId: identifier(p.controllerBindingId,128),
    ...(p.ownerInstanceId === undefined ? {} : { ownerInstanceId: identifier(p.ownerInstanceId,128) }),
    backend: Object.freeze({ capabilities, start: portMethod<SpeechControllerOptions['backend']['start']>(p.backend,'start') }),
    gate: Object.freeze({ check: portMethod<SpeechControllerOptions['gate']['check']>(p.gate,'check'),
      subscribeInvalidation: portMethod<SpeechControllerOptions['gate']['subscribeInvalidation']>(p.gate,'subscribeInvalidation') }),
    sink: Object.freeze({ forward: portMethod<SpeechControllerOptions['sink']['forward']>(p.sink,'forward') }),
    now: p.now === undefined ? () => performance.now() : p.now as () => number });
  if (typeof options.now !== 'function' || isProxy(options.now)) invalid();
  return Object.freeze({ fixed, options, bodyRate });
}

/** One private controller, one unconsumed slot, at most the controller's 64 consumed associations.
 * Direct original submit only: no buffer, second submitter, automatic pump, fallback or replay. */
function createCommittedSpeech(config: ReturnType<typeof parseCommittedSpeech>, isOpen: () => boolean,
  consider: (request: TextInstanceSevenChoiceRequest, selectedInbox?: InboxIdentity) => Promise<NativeExpressionResult>,
  considerBodyRate?: (request: BodyChoiceRequest) => Promise<NativeBodyRateExpressionResult>) {
  const { options, fixed } = config;
  type Entry = { native: NativeCommittedExpression; plan: SpeechPlan };
  let slot: { handle: CommittedPublicExpression; native: NativeCommittedExpression; intent: string; utterance: string } | null = null;
  const plans = new Map<string, Entry>(), pending = new Set<Entry>();
  let entry = false, callback = 0, checking = false, fenced = false;
  let notify: (() => void) | null = null;
  const fence = () => { slot = null; if (!fenced) { fenced = true; notify?.(); } };
  const fail = (code: string): never => { throw new SpeechError(code); };
  const checkAll = (): boolean => {
    if (fenced || !isOpen() || checking) return false;
    checking = true;
    try {
      for (const item of pending) if (!item.native.current()) { fence(); return false; }
      // No callbackful validation after this pass: a later item's callback may invalidate an earlier Body.
      for (const item of pending) if (!item.native.timeCurrent()) { fence(); return false; }
      return !fenced && isOpen();
    } catch { fence(); return false; } finally { checking = false; }
  };
  const requireCurrent = () => { if (!checkAll()) { fence(); fail('NATIVE_EXPRESSION_STALE'); } };
  const call = <T>(operation: () => T): T => {
    // A backend can synchronously report a technical event; the original controller may then
    // recheck its ports. Only facade reentry is prohibited, not that original verification.
    requireCurrent(); callback++;
    try { return operation(); }
    finally { callback--; if (!checkAll()) fence(); }
  };
  // Cleanup always reaches the original exact lease/worker, even after permission is fenced.
  const cleanup = <T>(operation: () => T): T => {
    callback++;
    try { return operation(); } finally { callback--; if (!checkAll()) fence(); }
  };
  const find = (plan: SpeechPlan): Entry | undefined => plans.get(speechHash(canonicalSpeech(plan)));
  const now = () => {
    // Time is also needed for cleanup. Preserve the original clock and its health checks;
    // authority failure changes the controller's gate/generation, never the clock value.
    if (!checkAll()) fence();
    callback++;
    try { return options.now!(); }
    finally { callback--; if (!checkAll()) fence(); }
  };
  const authority: SpeechAuthority = Object.freeze({ assurance: 'synthetic-only',
    claims: Object.freeze({ claim: async (input: Parameters<SpeechAuthority['claims']['claim']>[0]) => {
      const result = await call(() => options.authority.claims.claim(input));
      if (!checkAll()) fence();
      return result; // Never discard an actual claim or invent an unconsumed status.
    } }),
    output: Object.freeze({ acquire: async (input: Parameters<SpeechAuthority['output']['acquire']>[0]) => {
      const lease = await call(() => options.authority.output.acquire(input));
      if (!checkAll()) fence();
      return lease; // Original controller must receive and clean up even a late, stale lease.
    }, isCurrent: (lease: OutputLease) => {
      const result = call(() => options.authority.output.isCurrent(lease));
      return result === true && checkAll();
    },
    // Cleanup is never conditional on current business permission. Exact lease/evidence remain original.
    release: (lease: OutputLease, evidence: Parameters<SpeechAuthority['output']['release']>[1]) => {
      const released = cleanup(() => options.authority.output.release(lease, evidence));
      return Promise.resolve(released).finally(() => { if (!checkAll()) fence(); });
    }, block: (lease: OutputLease) => cleanup(() => options.authority.output.block(lease)) }),
  });
  const controller = new SpeechController({ ...options, authority, now,
    gate: Object.freeze({ check(plan: SpeechPlan) {
      const item = find(plan);
      if (!item || !pending.has(item) || !checkAll()) return false;
      const allowed = call(() => options.gate.check(plan));
      return allowed === true && checkAll();
    }, subscribeInvalidation(invalidate: () => void) {
      notify = invalidate;
      return options.gate.subscribeInvalidation(fence);
    } }),
    backend: Object.freeze({ capabilities: options.backend.capabilities, start(plan: SpeechPlan, token: ExecutionToken, receive: (event: unknown) => void) {
      const item = find(plan);
      if (!item) return fail('NATIVE_EXPRESSION_REQUIRED');
      const targetCurrent = () => {
        if (!item.native.timeCurrent()) { fence(); fail('NATIVE_EXPRESSION_STALE'); }
      };
      const operation = call(() => { targetCurrent(); return options.backend.start(plan, token, receive); });
      // No operation member access before returning: the controller must own a backend even
      // if a getter or method validation fails. It attaches settled before reading ready.
      let dispatch: typeof operation.dispatch | undefined;
      return Object.freeze({
        get settled() { return cleanup(() => operation.settled); },
        get ready() { return call(() => {
          dispatch = portMethod<typeof operation.dispatch>(operation,'dispatch');
          return operation.ready;
        }); },
        dispatch: (text: string) => { call(() => {
          if (!dispatch) return fail('BACKEND_NOT_READY');
          targetCurrent();
          dispatch(text);
        }); },
        // Cleanup bypasses business authority; failures leave the controller's original hold intact.
        stop() { cleanup(() => portMethod<typeof operation.stop>(operation,'stop')()); },
      });
    } }),
    sink: Object.freeze({ forward: (receipt: TechnicalSpeechReceipt) => call(() => options.sink.forward(receipt)) }),
  });
  const facade: TextInstanceCommittedSpeech = Object.freeze({
    observeMemoryCandidate(operation) { return projectSpeechMemoryCandidate(controller, operation); },
    async considerSevenWithExpression(request, selectedInbox) {
      if (entry || callback || checking) { fence(); return fail('REENTRANT_SPEECH_BRIDGE'); }
      entry = true; slot = null;
      try {
        const result = await consider(request, selectedInbox);
        const native = result.expression;
        if (fenced || !isOpen() || !native || native.refs.length === 0
          || Buffer.byteLength(native.text,'utf8') > SPEECH_LIMITS.textBytes || !native.current())
          return Object.freeze({ nativeResult: result.nativeResult, expression: null });
        const handle = Object.freeze(Object.create(null)) as CommittedPublicExpression;
        slot = { handle, native, intent: native.cycleId, utterance: randomUUID() };
        return Object.freeze({ nativeResult: result.nativeResult, expression: handle });
      } finally { entry = false; }
    },
    async considerSevenWithBodyRate(request) {
      if (entry || callback || checking) { fence(); return fail('REENTRANT_SPEECH_BRIDGE'); }
      entry = true; slot = null;
      try {
        if (config.bodyRate === null || considerBodyRate === undefined)
          return Object.freeze({ nativeResult: Object.freeze({ kind: 'NOT_STARTED' as const, code: 'UNAVAILABLE' as const }), expression: null });
        const result = await considerBodyRate(request), native = result.expression;
        if (fenced || !isOpen() || !native || native.refs.length === 0 || native.speechRate?.protocol !== RATE_CHOICE_PROTOCOL
          || !config.bodyRate.profiles.some(profile => canonicalSpeech(profile) === canonicalSpeech(native.speechRate!.profile))
          || Buffer.byteLength(native.text, 'utf8') > SPEECH_LIMITS.textBytes || !native.current())
          return Object.freeze({ nativeResult: result.nativeResult, expression: null });
        const utterance = randomUUID();
        if (fenced || !isOpen() || !native.timeCurrent()) return Object.freeze({ nativeResult: result.nativeResult, expression: null });
        const handle = Object.freeze(Object.create(null)) as CommittedPublicExpression;
        slot = { handle, native, intent: native.cycleId, utterance };
        return Object.freeze({ nativeResult: result.nativeResult, expression: handle });
      } finally { entry = false; }
    },
    submitCommittedSpeech(expression, signal) {
      if (entry || callback || checking) { fence(); return fail('REENTRANT_SPEECH_BRIDGE'); }
      if (!slot || slot.handle !== expression) return fail('INVALID_OR_CONSUMED_EXPRESSION');
      const issued = slot; slot = null; entry = true; // Consume before any callback or original submit/acquire. Never refund.
      let detach = () => {};
      try {
        requireCurrent();
        if (!issued.native.current() || !issued.native.timeCurrent()) return fail('NATIVE_EXPRESSION_STALE');
        if (plans.size >= SPEECH_LIMITS.effects) return fail('EFFECT_LIMIT');
        const at = now(); // Speech clock domain only; native source/decision windows have their own passive readers.
        if (!Number.isFinite(at) || at < 0 || at + fixed.dispatchWithinMs > Number.MAX_SAFE_INTEGER) return fail('CLOCK_INVALID');
        if (fenced || !issued.native.current() || !issued.native.timeCurrent()) return fail('NATIVE_EXPRESSION_STALE');
        const run = issued.native.run;
        const plan = prepareSpeechPlan({ version: 1, effectNamespaceId: fixed.effectNamespaceId, speechIntentId: issued.intent,
          utteranceId: issued.utterance, hostId: fixed.hostId, sessionId: issued.native.sessionId, turnId: issued.native.turnId,
          binding: { scopeId: run.id, generation: run.generation, consentRevision: run.consentRevision, runtimeEpoch: run.runtimeEpoch,
            hostGeneration: fixed.hostGeneration, permissionId: fixed.permissionId, permissionEpoch: fixed.permissionEpoch,
            contextRevision: fixed.contextRevision, controllerBindingId: options.controllerBindingId },
          sourceRefs: issued.native.refs,
          // Required by the existing synthetic-test controller. Native text provenance is separately held above.
          expression: { kind: 'committed-expression', origin: 'synthetic-fixture', sha256: speechHash(issued.native.text), utf8Bytes: Buffer.byteLength(issued.native.text,'utf8') },
          profile: issued.native.speechRate?.profile ?? fixed.profile, dispatchDeadlineMonotonicMs: Math.ceil(at + fixed.dispatchWithinMs),
          maxUtteranceMs: fixed.maxUtteranceMs, chunk: { mode: 'whole-utterance', index: 0, final: true } }, issued.native.text, options.backend.capabilities);
        const item = { native: issued.native, plan };
        plans.set(speechHash(canonicalSpeech(plan)), item); pending.add(item);
        let ownedSignal: AbortSignal | undefined;
        try {
          if (signal !== undefined) {
            if (isProxy(signal) || Object.getPrototypeOf(signal) !== AbortSignal.prototype) return fail('INVALID_SIGNAL');
            const owned = new AbortController(), abort = () => owned.abort();
            EventTarget.prototype.addEventListener.call(signal,'abort',abort,{once:true});
            detach = () => EventTarget.prototype.removeEventListener.call(signal,'abort',abort);
            if (Reflect.apply(Object.getOwnPropertyDescriptor(AbortSignal.prototype,'aborted')!.get!,signal,[])) owned.abort();
            ownedSignal = owned.signal;
          }
          const operation = controller.submit(plan, issued.native.text, ownedSignal);
          void operation.result.then(() => { pending.delete(item); detach(); }, () => { pending.delete(item); detach(); });
          return operation;
        } catch (error) { pending.delete(item); detach(); throw error; }
      } finally { entry = false; }
    },
  });
  return Object.freeze({ facade, fence, close() { fence(); return controller.close(); } });
}

function parseBodyChoice(value: unknown): BodyChoiceContextConfig {
  try {
    const c = record(value, ['purpose', 'owner', 'expected', 'channel', 'clock']);
    const expected = Object.freeze(record(c.expected, ['ownerEpoch', 'deviceId', 'sourceId', 'bootId', 'sourceEpoch', 'clockDomain']));
    const channel = Object.freeze(record(c.channel, ['id', 'unit', 'calibrationVersion', 'low', 'high', 'fastTauMs', 'slowTauMs', 'maxAgeMs']));
    const copied = Object.freeze({ ...c, expected, channel }) as BodyChoiceContextConfig;
    // The existing constructor checks the full closed configuration without reading a clock/owner.
    // Discard its unconsumed source; the Host later owns the only source used by actual cycles.
    createBodyChoiceContext(copied);
    if (copied.clock === systemWall || passiveTimeReader(copied.clock) === null) invalid();
    return copied;
  } catch { invalid(); }
}

/** Closed copies of every field. Every rule a downstream component would apply to configuration alone is
 * applied here, so a configuration error is refused before any storage is opened or created. */
function parse(config: unknown) {
  const c = record(config, ['mode', 'authority', 'vault', 'scope', 'contact', 'tls', 'quotation', 'choice', 'raw', 'memory'], ['inbox', 'image', 'hostVoiceCollection', 'committedSpeech', 'bodyChoice', 'cognitiveCycle']);
  const cognitiveCycle = c.cognitiveCycle === undefined ? undefined : captureCognitiveCycleSetupConfig(c.cognitiveCycle as CognitiveCycleSetupConfig);
  const bodyChoice = Object.hasOwn(c, 'bodyChoice') ? parseBodyChoice(c.bodyChoice) : undefined;
  let committedSpeech: ReturnType<typeof parseCommittedSpeech> | null = null;
  if (Object.hasOwn(c, 'committedSpeech')) { try { committedSpeech = parseCommittedSpeech(c.committedSpeech, bodyChoice); } catch { invalid(); } }
  if (committedSpeech?.bodyRate && Object.hasOwn(c, 'hostVoiceCollection')) invalid();
  let image:AnchoredLiveChoiceWorkerConfig['image'],imagePin:AnchoredImageWorkerBinding|undefined;
  if(Object.hasOwn(c,'image')){
    try{
      const declared=record(c.image,['worker','authorize']);
      image=Object.freeze(declared) as NonNullable<AnchoredLiveChoiceWorkerConfig['image']>;
      imagePin=bindAnchoredImageWorker(image);imagePin.assertCurrent();
    }catch{invalid();}
  }
  if (c.mode !== 'create' && c.mode !== 'open') invalid();
  const mode = c.mode as 'create' | 'open';
  const a = record(c.authority, ['directory', 'authorityId', 'custodyDomain']);
  const authority = { directory: bounded(a.directory, 4096), authorityId: identifier(a.authorityId), custodyDomain: identifier(a.custodyDomain) };
  const v = record(c.vault, ['directory', 'vaultId', 'identity', 'storageDomain', 'keys', 'maxCalls']);
  const k = record(v.keys, ['version', 'keyEpoch', 'storageDEK', 'ingressKey']);
  if (k.version !== 2) invalid();
  const keys: KeySet = { version: 2, keyEpoch: integer(k.keyEpoch, 1, Number.MAX_SAFE_INTEGER),
    storageDEK: bytes(k.storageDEK), ingressKey: bytes(k.ingressKey) };
  const vault = { directory: bounded(v.directory, 4096), vaultId: identifier(v.vaultId), identity: identifier(v.identity),
    storageDomain: identifier(v.storageDomain), keys, maxCalls: integer(v.maxCalls, 1, 32) };
  const s = record(c.scope, ['identity', 'scopeId']), i = record(s.identity, IDENTITY);
  const identity: ScopeIdentity = Object.freeze({ tenantId: identifier(i.tenantId), subjectId: identifier(i.subjectId),
    personaId: identifier(i.personaId), relationshipId: identifier(i.relationshipId) });
  let hostVoiceCollection: HostVoiceCollection | null = null;
  if (Object.hasOwn(c, 'hostVoiceCollection')) {
    const inspected = inspectVoiceAssetCollection(c.hostVoiceCollection);
    if (inspected.status !== 'DECLARATION_VALID_ONLY' || inspected.collection === null) invalid();
    hostVoiceCollection = inspected.collection;
    if ((['tenantId', 'subjectId', 'personaId'] as const).some(key =>
      hostVoiceCollection!.identity[key] !== identity[key])) invalid();
  }
  if (mode === 'create' ? s.scopeId !== null : s.scopeId === null) invalid();
  const scopeId = s.scopeId === null ? null : identifier(s.scopeId);
  const n = record(c.contact, ['publicOrigin', 'sender', 'channel', 'routeLease', 'takeInput']);
  if (typeof n.takeInput !== 'boolean') invalid();
  // The live transport binds a route lease of at most 128 UTF-8 bytes.
  const contact = { publicOrigin: bounded(n.publicOrigin, 2048), sender: party(n.sender), channel: party(n.channel),
    routeLease: identifier(n.routeLease, 128), takeInput: n.takeInput };
  const t = record(c.tls, ['key', 'cert', 'host', 'port']), host = identifier(t.host);
  if (isIP(host) === 0) invalid();
  const tls = { key: bounded(t.key, 65_536), cert: bounded(t.cert, 65_536), host, port: integer(t.port, 1, 65_535) };
  const q = record(c.quotation, ['namespace', 'speakerId', 'permissions']), p = record(q.permissions, PERMISSIONS, ['publishInference', 'publishReinterpretation', 'revokeInference']);
  if (PERMISSIONS.some(key => typeof p[key] !== 'boolean')
    || (Object.hasOwn(p, 'publishInference') && typeof p.publishInference !== 'boolean')
    || (Object.hasOwn(p, 'publishReinterpretation') && typeof p.publishReinterpretation !== 'boolean')
    || (Object.hasOwn(p, 'revokeInference') && typeof p.revokeInference !== 'boolean')) invalid();
  const quotation = { namespace: identifier(q.namespace), speakerId: identifier(q.speakerId),
    permissions: Object.freeze({ ...Object.fromEntries(PERMISSIONS.map(key => [key, p[key] as boolean])),
      publishInference: p.publishInference ?? false, publishReinterpretation: p.publishReinterpretation ?? false,
      revokeInference: p.revokeInference ?? false }) as
      Readonly<Record<Permission, boolean> & { publishInference: boolean; publishReinterpretation: boolean; revokeInference: boolean }> };
  // A quotation source is another speaker: never the subject's own self-report.
  if (quotation.speakerId === identity.subjectId) invalid();
  const o = record(c.choice, ['refs', 'disclosure', 'timeoutMs', 'hourly', 'daily']);
  if (o.disclosure !== 'NONE' && o.disclosure !== 'BOUND_ROUTE') invalid();
  const choice = { refs: refsOf(o.refs), disclosure: o.disclosure as 'NONE' | 'BOUND_ROUTE', timeoutMs: integer(o.timeoutMs, 1, 300_000),
    hourly: integer(o.hourly, 1, 1_000_000), daily: integer(o.daily, 1, 1_000_000) };
  ownFunctions(c.raw, ['generate']); ownFunctions(c.memory, ['check', 'snapshot', 'close']);
  let inbox: TextInstanceInboxConfig | null = null;
  if (Object.hasOwn(c, 'inbox')) {
    try {
      inbox = parseTextInstanceInboxConfig(record(c.inbox, ['mode', 'directory', 'journalId', 'ttlMs']));
      for (const value of [...Object.values(identity), contact.sender.id, contact.channel.id]) inboxId(value);
      if (scopeId !== null) inboxId(scopeId);
    } catch { invalid(); }
  }
  return { mode, authority, vault, identity, scopeId, contact, tls, quotation, choice, inbox, hostVoiceCollection, committedSpeech,
    ...(cognitiveCycle === undefined ? {} : { cognitiveCycle }),
    ...(bodyChoice === undefined ? {} : { bodyChoice }),
    raw: c.raw as RawTextPort, memory: c.memory as LinuxMemoryAdmission,image,imagePin };
}

/** TLS material and the port are checked by binding them, before storage. No pairing code exists before launch
 * returns, so no session can authenticate before the host binds: live requests then fail authentication (and an
 * authenticated one would still get UNAVAILABLE). Every raw socket is tracked so close() can end ones that never
 * finish the handshake; handshakeTimeout bounds them in normal operation. */
async function openListener(service: ChatHttpService, tls: ReturnType<typeof parse>['tls'], sockets: Set<Socket>): Promise<Server> {
  let server: Server;
  try {
    server = createServer({ key: tls.key, cert: tls.cert, minVersion: 'TLSv1.2', maxHeaderSize: 16_384, handshakeTimeout: 10_000,
      headersTimeout: 10_000, requestTimeout: 15_000, keepAliveTimeout: 5_000 }, service.handler);
  } catch (error) { throw new TextInstanceError('INVALID_CONFIG', reasonOf(error)); }
  server.maxConnections = 32;
  server.on('connection', (socket: Socket) => { sockets.add(socket); socket.once('close', () => sockets.delete(socket)); });
  try {
    await new Promise<void>((resolve, reject) => {
      server.once('error', reject);
      server.listen({ host: tls.host, port: tls.port }, () => { server.off('error', reject); resolve(); });
    });
  } catch (error) { throw new TextInstanceError('LISTEN_FAILED', reasonOf(error)); }
  server.on('error', () => { /* Post-listen socket faults never carry data into logs; close() still applies. */ });
  return server;
}
/** Stop accepting and end every connection, including half-open TLS; resolves once the port is released. */
function stopListener(server: Server, sockets: Set<Socket>): Promise<void> {
  const stopped = new Promise<void>(resolve => { server.close(() => resolve()); });
  server.closeAllConnections();
  for (const socket of sockets) socket.destroy();
  return stopped;
}

export async function launchTextInstance(config: TextInstanceConfig): Promise<TextInstance> {
  const c = parse(config);
  const holderKeys:object[]=c.image===undefined?[c.raw]:[c.raw,c.image.worker];
  // Check every identity before registering any: a held image worker must not strand a fresh raw port.
  for(const key of holderKeys){const prior=rawHolders.get(key);if(prior!==undefined&&prior())throw new TextInstanceError('RAW_HELD');}
  let state: TextInstanceState | 'LAUNCHING' = 'LAUNCHING';
  let host: AnchoredPublishedMemoryLiveDeliveryHost | undefined;
  let speech: ReturnType<typeof createCommittedSpeech> | undefined;
  let expressionEntry: ((request: AnchoredLiveChoiceRequest) => Promise<NativeExpressionResult>) | undefined;
  let bodyRateEntry: ((request: BodyChoiceRequest) => Promise<NativeBodyRateExpressionResult>) | undefined;
  // Synchronous registration: a concurrent launch with the same raw port sees this launcher immediately.
  const held=() => {
    if (state !== 'CLOSED') return true;
    try { return host?.snapshot().actualPending === true; } catch { return true; }
  };
  for(const key of holderKeys)rawHolders.set(key,held);
  const failure = c.mode === 'create' ? 'CREATE_FAILED' : 'OPEN_FAILED';
  const sockets = new Set<Socket>();
  let service: ChatHttpInboxService | undefined, authority: LocalSqliteAuthority | undefined, vault: AnchoredVault | undefined;
  let control: AnchoredSelectedTextControl | undefined, server: Server | undefined, created: string | null = null;
  let inbox: ReturnType<typeof createTextInstanceInboxBridge> | undefined;
  let run: RunTicket;
  try {
    try { service = createChatHttpService({ publicOrigin: c.contact.publicOrigin, sender: c.contact.sender, channel: c.contact.channel }); }
    catch (error) { throw new TextInstanceError('INVALID_CONFIG', reasonOf(error)); }
    server = await openListener(service, c.tls, sockets);
    try {
      c.imagePin?.assertCurrent(); // Do not recapture a worker changed during asynchronous listener setup.
      authority = LocalSqliteAuthority.open(c.authority);
      const vaultConfig = { directory: c.vault.directory, vaultId: c.vault.vaultId, identity: c.vault.identity,
        storageDomain: c.vault.storageDomain, authority, keys: c.vault.keys };
      // Never a fallback: open failures propagate and nothing is created on their behalf.
      vault = c.mode === 'create' ? AnchoredVault.create(vaultConfig, c.vault.maxCalls) : AnchoredVault.open(vaultConfig, c.vault.maxCalls);
      const store = vault.store;
      let scope: Scope;
      if (c.mode === 'create') {
        // The vault is durable now: a scope failure leaves it registered but unopenable, so say exactly that.
        try { scope = store.ensureScope(c.identity); } catch { throw new TextInstanceError(failure, 'VAULT_WITHOUT_SCOPE'); }
        created = scope.id;
      } else {
        scope = store.scope(c.scopeId!);
        if (IDENTITY.some(key => scope[key] !== c.identity[key])) throw new TextInstanceError(failure, 'SCOPE_MISMATCH');
      }
      run = store.beginRun(scope);
      const inboxQuoteAuthority = c.inbox === null ? undefined : Symbol('inbox-quote');
      control = createAnchoredSelectedTextControl({ vault, run, identity: c.identity,
        sourceBinding: { namespace: c.quotation.namespace, speakerId: c.quotation.speakerId, speakerRole: 'third_party', mode: 'quotation' },
        permissions: c.quotation.permissions }, inboxQuoteAuthority);
      c.imagePin?.assertCurrent(); // Storage/control callbacks cannot replace the launch-pinned worker either.
      const worker = createAnchoredLiveChoiceWorker({ vault, raw: c.raw, memory: c.memory,
        limits: { total: c.vault.maxCalls, hourly: c.choice.hourly, daily: c.choice.daily },
        ...(c.image===undefined?{}:{image:c.image}) });
      host = createAnchoredPublishedMemoryLiveDeliveryHost({ worker, run, identity: c.identity, service,
        route: { lease: c.contact.routeLease, senderId: c.contact.sender.id, channelId: c.contact.channel.id,
          decide: true, takeInput: c.contact.takeInput, express: true },
        contextGrant: { purpose: 'PUBLISHED_MEMORY_FOR_EXPLICIT_LIVE_CHOICE', refs: c.choice.refs,
          read: true, choiceUse: true, disclosure: c.choice.disclosure },
        timeoutMs: c.choice.timeoutMs,
        ...(c.cognitiveCycle === undefined ? {} : { cognitiveCycle: c.cognitiveCycle }),
        ...(Object.hasOwn(c, 'bodyChoice') ? { bodyChoice: c.bodyChoice as BodyChoiceContextConfig } : {}),
        ...(c.hostVoiceCollection === null ? {} : { hostVoiceCollection: c.hostVoiceCollection }) }, control,
        c.committedSpeech === null ? undefined : Object.freeze({ bind(consider) { expressionEntry = consider; },
          ...(c.committedSpeech.bodyRate === null ? {} : { bodyRate: Object.freeze({ policy: c.committedSpeech.bodyRate,
            bind(consider: (request: BodyChoiceRequest) => Promise<NativeBodyRateExpressionResult>) { bodyRateEntry = consider; } }) }) }));
      if (c.committedSpeech !== null) {
        if (!expressionEntry) invalid();
        if (c.committedSpeech.bodyRate !== null && !bodyRateEntry) invalid();
        speech = createCommittedSpeech(c.committedSpeech, () => state === 'OPEN', async (request, selectedInbox) => {
          if (selectedInbox !== undefined && inbox === undefined) throw new TextInstanceError('INBOX_DISABLED');
          const checked = choiceRequest(request, true);
          const selected = checked !== null && selectedInbox !== undefined ? { ...checked, inbox: inbox!.selection(selectedInbox) } : checked;
          return track(async () => {
            // Explicitly text-only: dynamic receipt payload and consumed inbox selection are NOT post-cycle grants.
            // null means no speech handle; it never changes or classifies the original text result.
            if (selectedInbox !== undefined || (checked !== null && Object.hasOwn(checked, 'receiptContext')))
              return Object.freeze({ nativeResult: await host!.considerSeven(selected as AnchoredLiveChoiceRequest), expression: null });
            return expressionEntry!(selected as AnchoredLiveChoiceRequest);
          });
        }, bodyRateEntry === undefined ? undefined : request => track(() => bodyRateEntry!(request)));
      }
      if (c.inbox !== null) {
        const scopeBinding = inboxScope({ ...c.identity, scopeId: scope.id, generation: scope.generation, consentRevision: scope.consentRevision });
        inbox = createTextInstanceInboxBridge({ config: c.inbox, service, scope: scopeBinding,
          senderId: c.contact.sender.id, channelId: c.contact.channel.id, takeInput: c.contact.takeInput,
          quoteSpeakerId: c.quotation.speakerId, quoteCommands: {
            admit: input => manage(() => quotes.admitSelected(input, inboxQuoteAuthority)),
            approve: input => manage(() => quotes.approveQuote(input, inboxQuoteAuthority)),
            revoke: input => endsRun(() => quotes.revokeSource(input, inboxQuoteAuthority)),
          },
          readCurrent() {
            MemoryStore.prototype.validateRun.call(store, run);
            const current = MemoryStore.prototype.scope.call(store, run.id);
            const valid = (state === 'LAUNCHING' || state === 'OPEN') && current.runtimeEpoch === run.runtimeEpoch
              && IDENTITY.every(key => current[key] === c.identity[key]);
            return { scope: inboxScope({ ...c.identity, scopeId: current.id, generation: current.generation,
              consentRevision: current.consentRevision }), now: Date.now(), expiresAt: Number.MAX_SAFE_INTEGER, read: valid, write: valid };
          },
          onFence() {
            if (state === 'OPEN') state = 'RUN_ENDED';
            host?.close(); speech?.fence(); control?.close(); service?.owner.close();
          },
        });
      }
    } catch (error) {
      if (error instanceof TextInstanceError) throw error;
      throw new TextInstanceError(failure, reasonOf(error), created);
    }
  } catch (error) {
    try { host?.close(); } catch { /* owned binding only */ }
    try { await speech?.close(); } catch { /* original bounded speech cleanup */ }
    try { control?.close(); } catch { /* owned control only */ }
    try { service?.owner.close(); } catch { /* idempotent */ }
    try { inbox?.close(); } catch {}
    try { vault?.close(); } catch { /* keys are zeroed by the vault's own cleanup */ }
    try { authority?.close(); } catch { /* caller-provisioned anchor stays on disk */ }
    if (server !== undefined) await stopListener(server, sockets);
    state = 'CLOSED';
    throw error instanceof TextInstanceError ? error : new TextInstanceError(failure, reasonOf(error), created);
  }
  const live = host!, quotes = control!, owner = service.owner, listener = server, storage = vault, anchor = authority;
  const inflight = new Set<Promise<void>>();
  const observationInstanceId = randomUUID();
  let closing: Promise<TextInstanceCloseReport> | null = null;
  state = 'OPEN';
  /** Manager duty once any run-bound owner is gone: close the host, the control and the service together.
   * The listener stays bound and answers UNAVAILABLE until close(); host reconciliation still works. */
  const endRun = (): void => {
    if (state !== 'OPEN') return;
    state = 'RUN_ENDED';
    speech?.fence();
    try { live.close(); } catch { /* owned binding only */ }
    try { quotes.close(); } catch { /* owned control only */ }
    try { owner.close(); } catch { /* idempotent */ }
  };
  /** The host can close itself (scope/route fencing, clock or storage fault); derive the state from it.
   * A fenced private working state is not a closed host: transport and reconciliation continue. */
  const observe = (): void => { if (state === 'OPEN' && live.snapshot().state === 'CLOSED') endRun(); };
  const manage = <T>(operation: () => T): T => {
    observe();
    try { return operation(); }
    catch (error) {
      // OPERATION_REFUSED and CLOSED mean the control closed itself; its run cannot be managed any more.
      // Storage faults inside any control operation surface here too, as OPERATION_REFUSED.
      if (error instanceof AnchoredSelectedTextControlError && (error.code === 'OPERATION_REFUSED' || error.code === 'CLOSED')) endRun();
      throw error;
    } finally { observe(); }
  };
  /** A returned correction or revocation has committed: the runtime epoch is bumped and the control closed
   * itself afterwards. End the run at once; no later recheck (which could meet another process's lock) is
   * needed. No other control operation changes the run's epoch. */
  const endsRun = <T>(operation: () => T): T => { const result = manage(operation); endRun(); return result; };
  const track = <Result>(start: () => Promise<Result>): Promise<Result> => {
    let release!:()=>void;
    const slot=new Promise<void>(resolve=>{release=resolve;});
    inflight.add(slot); // start() can synchronously call close() through an owner callback.
    const settle=():void=>{inflight.delete(slot);release();observe();};
    let result:Promise<Result>;
    try{observe();result=start();}catch(error){settle();throw error;}
    void Promise.prototype.then.call(result,settle,settle);
    return result;
  };
  const consider = (request: unknown) => track(() => live.consider(request as AnchoredLiveChoiceRequest));
  const choiceRequest = (request: TextInstanceChoiceRequest, seven = false): TextInstanceChoiceRequest | null => {
    try { return record(request, ['requestId', 'selection'], ['receiptContext', ...(seven ? ['recall'] : [])]) as TextInstanceChoiceRequest; } catch { return null; }
  };
  const instance: TextInstance = Object.freeze({
    ...(speech === undefined ? {} : { committedSpeech: speech.facade }),
    descriptor: Object.freeze({ mode: c.mode, scopeId: c.mode === 'create' ? created! : c.scopeId!, origin: c.contact.publicOrigin }),
    issuePairingCode() {
      observe(); const issued = owner.issuePairingCode();
      return Object.freeze({ code: issued.code, validForMs: issued.validForMs });
    },
    revokeSessions() { observe(); owner.revokeSessions(); speech?.fence(); },
    openBudgetView() {
      if (this !== instance) throw new TextInstanceError('INVALID_CONFIG');
      observe(); return live.openBudgetView();
    },
    openReceiptContext() {
      if (this !== instance) throw new TextInstanceError('INVALID_CONFIG');
      observe();
      return createAnchoredLiveChoiceReceiptContext(live);
    },
    detachBodyForRunChange(successorRun: RunTicket) {
      try { return live.detachBodyForRunChange(successorRun); } finally { observe(); }
    },
    enterNormalSleep() { observe(); try { return live.enterNormalSleep(); } finally { observe(); } },
    wakeFromSleep() { observe(); try { return live.wakeFromSleep(); } finally { observe(); } },
    advanceBodyControl(interval: Parameters<BodyControlHostMethods['advanceBodyControl']>[0]) {
      observe(); try { return live.advanceBodyControl(interval); } finally { observe(); }
    },
    select(slots: WorkingStateSlots): WorkingStateSelection { observe(); try { return live.select(slots); } finally { observe(); } },
    replaceContextGrant(next: PublishedMemoryLiveChoiceConfig['contextGrant']): void {
      observe(); try { live.replaceContextGrant(next); speech?.fence(); } finally { observe(); }
    },
    readRecallCandidates(handle: RecallCandidates): readonly Readonly<SourceRef>[] {
      observe(); try { return live.readRecallCandidates(handle); } finally { observe(); }
    },
    inspectRecallCandidates(handle: RecallCandidates): RecallCandidateInspection {
      observe(); try { return live.inspectRecallCandidates(handle); } finally { observe(); }
    },
    retainWorkingStateContinuation(slots: WorkingStateSlots): WorkingStateContinuationRetained {
      observe(); try { return live.retainWorkingStateContinuation(slots); } finally { observe(); }
    },
    inspectWorkingStateContinuation(): WorkingStateContinuationInspection {
      observe(); try { return live.inspectWorkingStateContinuation(); } finally { observe(); }
    },
    clearWorkingStateContinuation(): WorkingStateContinuationCleared {
      observe(); try { return live.clearWorkingStateContinuation(); } finally { observe(); }
    },
    inbox: inbox?.facade ?? null,
    consider(request: TextInstanceChoiceRequest): Promise<AnchoredLiveDeliveryResult> {
      return consider(choiceRequest(request));
    },
    async considerObserved(request: TextInstanceChoiceRequest): Promise<NativeConsiderObservation> {
      // One closed own-data copy BEFORE observe/track/capture callbacks. Opaque children keep identity.
      const checked = choiceRequest(request);
      if (checked !== null) Object.freeze(checked);
      let nativeRequestId: string | null = null;
      try { if (checked !== null) nativeRequestId = identifier(checked.requestId, 128); } catch { /* Unavailable input ID. */ }
      // Bad shape remains null for the original BUSY/PAUSED/CLOSED/INVALID_REQUEST precedence.
      return track(async () => {
        const captured = await live.considerObserved(checked as AnchoredLiveChoiceRequest);
        const snapshot: NativeConsiderObservationSnapshot = Object.freeze({
          format: 'NATIVE_CONSIDER_OBSERVATION_V1', asOf: 'HOST_RETURN', designConditions: 'NOT_EVALUATED',
          collectionStatus: 'RECORDED', nativeRequestId,
          source: Object.freeze({ instanceId: observationInstanceId, run: captured.run, routeGeneration: captured.routeGeneration }),
          nativeResult: captured.nativeResult, publicText: captured.publicText, raw: captured.raw, rawBinding: captured.rawBinding,
          callsConsumedBefore: captured.callsConsumedBefore, callsConsumedAfter: captured.callsConsumedAfter,
          physicalPendingAtHostReturn: captured.physicalPendingAtHostReturn, durableReservedForRequest: 'UNKNOWN',
        });
        const observation = Object.freeze(Object.create(null)) as NativeConsiderObservation;
        nativeConsiderObservations.set(observation, snapshot);
        return observation;
      });
    },
    wakeOnce(request: WakeOpportunityRequest): Promise<WakeOpportunityResult> {
      let checked: WakeOpportunityRequest | null;
      try { checked = record(request, ['requestId', 'selection']) as WakeOpportunityRequest; } catch { checked = null; }
      return track(() => live.wakeOnce(checked as WakeOpportunityRequest));
    },
    imageOnce(request:AnchoredImageOnceRequest):Promise<StaticImagePerceptionResult> {
      return track(()=>live.imageOnce(request));
    },
    async considerSeven(request: TextInstanceSevenChoiceRequest, selectedInbox?: InboxIdentity): Promise<SevenCycleResult> {
      if (selectedInbox !== undefined && inbox === undefined) throw new TextInstanceError('INBOX_DISABLED');
      const checked = choiceRequest(request, true);
      const selected = checked !== null && selectedInbox !== undefined ? { ...checked, inbox: inbox!.selection(selectedInbox) } : checked;
      return track(() => live.considerSeven(selected as AnchoredLiveChoiceRequest));
    },
    async considerCognitive(request: Omit<CognitiveCycleRequest, 'inbox'>, selectedInbox?: InboxIdentity): Promise<CognitiveCycleResult> {
      if (selectedInbox !== undefined && inbox === undefined) throw new TextInstanceError('INBOX_DISABLED');
      let checked: Omit<CognitiveCycleRequest, 'inbox'> | null;
      try { checked = record(request, ['requestId', 'selection'], ['deferInput']) as Omit<CognitiveCycleRequest, 'inbox'>; }
      catch { checked = null; }
      const selected = checked !== null && selectedInbox !== undefined ? { ...checked, inbox: inbox!.selection(selectedInbox) } : checked;
      return track(() => live.considerCognitive(selected as CognitiveCycleRequest));
    },
    considerSevenWithPrivateNote(request: PrivateNoteChoiceRequest): Promise<PrivateNoteCycleResult> {
      let checked: PrivateNoteChoiceRequest | null;
      try { checked = record(request, ['requestId', 'selection', 'maxNoteBytes'], ['previousNote', 'recall']) as PrivateNoteChoiceRequest; }
      catch { checked = null; }
      return track(() => live.considerSevenWithPrivateNote(checked as PrivateNoteChoiceRequest));
    },
    considerSevenWithBody(request: BodyChoiceRequest): Promise<SevenCycleResult> {
      let checked: BodyChoiceRequest | null;
      try { checked = record(request, ['requestId', 'selection']) as BodyChoiceRequest; }
      catch { checked = null; }
      return track(() => live.considerSevenWithBody(checked as BodyChoiceRequest));
    },
    async considerSevenObserved(request: TextInstanceSevenChoiceRequest, intent: SevenObservationIntent,
      selectedInbox?: InboxIdentity): Promise<NativeSevenOpportunityObservation> {
      if (this !== instance) throw new TextInstanceError('INVALID_CONFIG');
      // Freeze the declared opportunity and selected inbox before the original selection/track/host entry.
      const frozenIntent = observationIntent(intent);
      let selectedIdentity: InboxIdentity | null = null, identityAvailable = true;
      if (selectedInbox !== undefined) {
        try { selectedIdentity = inboxIdentity(selectedInbox); } catch { identityAvailable = false; }
      }
      if (selectedInbox !== undefined && inbox === undefined) throw new TextInstanceError('INBOX_DISABLED');
      const checked = choiceRequest(request, true);
      const failure: NativeSevenObservationSnapshot['associationFailure'] = frozenIntent === null ? 'INVALID_INTENT'
        : checked === null || checked.requestId !== frozenIntent.nativeRequestId ? 'REQUEST_ID_MISMATCH'
          : !identityAvailable ? 'SOURCE_UNAVAILABLE' : null;
      const selected = checked !== null && selectedInbox !== undefined ? { ...checked, inbox: inbox!.selection(selectedInbox) } : checked;
      // Both the native logical return and finite capture/issuance belong to this original track slot.
      return track(async () => {
        const captured = await live.considerSevenObserved(selected as AnchoredLiveChoiceRequest);
        const snapshot: NativeSevenObservationSnapshot = Object.freeze({
          format: 'NATIVE_SEVEN_OBSERVATION_V1', asOf: 'HOST_RETURN', designConditions: 'NOT_EVALUATED',
          collectionStatus: 'RECORDED', association: failure === null ? 'BOUND' : 'UNBOUND', associationFailure: failure,
          intent: frozenIntent,
          source: Object.freeze({ instanceId: observationInstanceId, run: captured.run,
            routeGeneration: captured.routeGeneration, selectedInbox: selectedIdentity }),
          nativeResult: captured.nativeResult, publicText: captured.publicText, raw: captured.raw, rawBinding: captured.rawBinding,
          callsConsumedBefore: captured.callsConsumedBefore, callsConsumedAfter: captured.callsConsumedAfter,
          physicalPendingAtHostReturn: captured.physicalPendingAtHostReturn, durableReservedForRequest: 'UNKNOWN',
        });
        const observation = Object.freeze(Object.create(null)) as NativeSevenOpportunityObservation;
        nativeSevenObservations.set(observation, snapshot);
        return observation;
      });
    },
    async considerInbox(request: TextInstanceChoiceRequest, identity: InboxIdentity): Promise<AnchoredLiveDeliveryResult> {
      if (inbox === undefined) throw new TextInstanceError('INBOX_DISABLED');
      const checked = choiceRequest(request);
      if (checked === null) return consider(null);
      return consider({ ...checked, inbox: inbox.selection(identity) });
    },
    reconcileReceipt(requestId: string) {
      try { return live.reconcileReceipt(requestId); }
      finally { observe(); }
    },
    admitSelected: input => manage(() => quotes.admitSelected(input)),
    approveQuote: input => manage(() => quotes.approveQuote(input)),
    approveInference: input => manage(() => quotes.approveInference(input)),
    approveReinterpretation: input => manage(() => quotes.approveReinterpretation(input)),
    revokeInference: input => endsRun(() => quotes.revokeInference(input)),
    recall: input => manage(() => quotes.recall(input)),
    correctSource: input => endsRun(() => quotes.correctSource(input)),
    revokeSource: input => endsRun(() => quotes.revokeSource(input)),
    pause() { observe(); live.pause(); speech?.fence(); },
    resume() { observe(); live.resume(); },
    snapshot() {
      observe();
      return Object.freeze({ semantics: 'TEXT_INSTANCE_LAUNCHER_PROTOTYPE', state: state as TextInstanceState, live: live.snapshot() });
    },
    close(): Promise<TextInstanceCloseReport> {
      if(closing!==null)return closing;
      let resolveClose!:(value:TextInstanceCloseReport)=>void,rejectClose!:(reason:unknown)=>void;
      closing=new Promise<TextInstanceCloseReport>((resolve,reject)=>{resolveClose=resolve;rejectClose=reject;});
      const finish=async ():Promise<TextInstanceCloseReport> => {
        const physicalPendingAtClose = live.snapshot().actualPending;
        state = 'CLOSING';
        const speechStopped = speech?.close();
        try { live.close(); } catch { /* owned binding only */ }
        try { quotes.close(); } catch { /* owned control only */ }
        try { owner.close(); } catch { /* idempotent */ }
        const stopped = stopListener(listener, sockets);
        // Logical results only: the original bounded wait returns after abort, never after physical settlement.
        // Their original finally writes unknown before storage closes. The handler never touches storage.
        await Promise.all([...inflight]);
        await speechStopped;
        const final = live.snapshot();
        let fault: unknown = null;
        try { inbox?.close(); } catch (error) { fault = error; }
        try { storage.close(); } catch (error) { fault ??= error; }
        try { anchor.close(); } catch (error) { fault ??= error; }
        await stopped;
        // A storage close failure keeps CLOSING (and the raw port held); the first fault is not masked.
        if (fault !== null) throw new TextInstanceError('CLOSE_FAILED', reasonOf(fault));
        state = 'CLOSED';
        return Object.freeze({ physicalPendingAtClose, live: final });
      };
      // Latch first: synchronous abort handlers can reenter close while finish is starting.
      void Promise.prototype.then.call(finish(),resolveClose,rejectClose);
      return closing;
    },
  });
  return instance;
}
