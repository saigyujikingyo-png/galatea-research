/** Read-only, process-local context over existing anchored choice facts. Never an execution authority. */
import { isPromise, isProxy } from 'node:util/types';
import { AnchoredVault } from './anchored-vault.ts';
import type { LiveOfferResult } from './chat-live-transport.ts';
import { sevenBranch } from './cognitive-seven-choice.ts';
import { PRIVATE_NOTE_PROTOCOL } from './cognitive-private-note-codec.ts';
import { DECISION_PROTOCOL } from './cognitive-decision-codec.ts';
import type { ChoiceOption } from './cognitive-loop-contracts.ts';
import type { RunTicket, SourceRef } from './contracts.ts';
import type { AnchoredLiveChoiceSnapshot, AnchoredLiveDeliverySnapshot } from './live-choice-host.ts';
import type { PublishedMemoryLiveChoiceConfig } from './published-memory-live-choice-host.ts';
import { MemoryStore } from './store.ts';

export const LIVE_CHOICE_RECEIPT_CONTEXT_LIMITS = Object.freeze({ capacity: 32, entries: 32, bytes: 16_384, sources: 4 });
export type ReceiptContextBinding = Readonly<Pick<PublishedMemoryLiveChoiceConfig, 'run' | 'identity' | 'route' | 'contextGrant'>>;
type ReceiptContextHost = Readonly<{ snapshot(): AnchoredLiveChoiceSnapshot | AnchoredLiveDeliverySnapshot }>;
/** Original composition-root input, NOT an independently authenticated proof or a new authority.
 * A null requestId describes the original host binding; otherwise both IDs come from that actual cycle. */
export type ReceiptContextAssociation = ReceiptContextBinding & Readonly<{
  vault: AnchoredVault; host: ReceiptContextHost; requestId: string | null; deliveryId: string | null;
}>;
export type LiveChoiceReceiptContextConfig = ReceiptContextBinding & Readonly<{
  vault: AnchoredVault;
  host: ReceiptContextHost;
  /** Trusted synchronous liveness/expiry gate. Literal true does NOT authenticate snapshots or association. */
  validateCurrent(binding: ReceiptContextBinding): unknown;
  /** Required for availability. Read original root-owned association, or return null if unknown.
   * Never reconstruct it from requestReceipt, supplied labels or validateCurrent's boolean. */
  readAssociation?(requestId: string | null): ReceiptContextAssociation | null;
  capacity?: number; maxEntries?: number; maxBytes?: number;
}>;

type OriginalCycle = NonNullable<(AnchoredLiveChoiceSnapshot | AnchoredLiveDeliverySnapshot)['lastCycle']>;
// Normalize the two factories' overlapping UNKNOWN unions without changing either public contract.
type Cycle = Readonly<Omit<OriginalCycle, 'result'> & { result:
  Pick<Extract<OriginalCycle['result'], { kind: 'UNKNOWN' }>, 'kind' | 'cycleId' | 'code'>
  | Extract<OriginalCycle['result'], { kind: 'DECIDED' | 'SELECTED' | 'REFUSED' }> }>;
type Snapshot = Readonly<Omit<AnchoredLiveDeliverySnapshot, 'lastCycle'> & { lastCycle: Cycle | null }>;
type SafetyReceipt = ReturnType<AnchoredVault['requestReceipt']>;
type Refusal = 'CLOSED' | 'FENCED' | 'BUSY' | 'CURRENTNESS' | 'INVALID_METADATA' | 'HISTORY_UNAVAILABLE' | 'PROVENANCE_UNAVAILABLE';
export type ReceiptContextEntry = Readonly<{
  ordinal: number;
  mode: Cycle['mode']; input: 'TAKEN' | 'NOT_TAKEN';
  selection: Cycle['result']['kind']; choice: Extract<Cycle['result'], { kind: 'DECIDED' }>['choice'] | null;
  option?: ChoiceOption; refusalCode?: Extract<Cycle['result'], { kind: 'REFUSED' }>['code'];
  unknownCode: Extract<Cycle['result'], { kind: 'UNKNOWN' }>['code'] | null;
  offer: 'RETURNED' | 'NOT_APPLICABLE' | 'NOT_OBSERVED';
  offerResult: LiveOfferResult['kind'] | null;
  notSentCode: Extract<LiveOfferResult, { kind: 'NOT_SENT' }>['code'] | null;
  /** The public APIs expose no per-request physical transport settlement witness. */
  physicalSettlement: 'NOT_EXPOSED';
  clientAck: 'REPORTED_IN_OFFER' | 'RECORDED_DURABLY' | 'NOT_OBSERVED';
  durableState: NonNullable<SafetyReceipt>['state'] | 'ABSENT';
  reserved: boolean | null;
  /** Canonical durable fact only; not the caller result of reconcileReceipt. */
  durableReconcile: 'ACKNOWLEDGED_RECORDED' | 'NOT_RECORDED';
  reconcileCallerResult: 'NOT_OBSERVED';
  readByPersonOrSubject: 'NOT_ESTABLISHED';
}>;
export type ReceiptContextView = Readonly<{
  kind: 'AVAILABLE'; semantics: 'LIVE_CHOICE_RECEIPT_CONTEXT_PROTOTYPE';
  provenance: 'TRUSTED_COMPOSITION_INPUT';
  state: 'AWAY' | 'PARTICIPATING'; logicalPending: boolean;
  /** Aggregate original worker observation, never attributed to any individual entry. */
  rawOccupancy: 'RAW_HELD' | 'NO_RAW_HELD_OBSERVED';
  entries: readonly ReceiptContextEntry[];
  scanned: number; omitted: number; evicted: number;
}>;
export type ReceiptContextResult = ReceiptContextView | Readonly<{ kind: 'UNAVAILABLE'; code: Refusal }>;
export type LiveChoiceReceiptContext = Readonly<{
  /** Call after each cycle to retain it. Missed cycles are not recoverable from lastCycle. No I/O writes. */
  read(): ReceiptContextResult;
  /** Only retires this view; never closes the borrowed host/vault or releases resources. */
  close(): void;
}>;
export class LiveChoiceReceiptContextError extends Error {
  readonly code: 'INVALID_CONFIG' | Refusal;
  constructor(code: LiveChoiceReceiptContextError['code']) {
    super(code); this.name = 'LiveChoiceReceiptContextError'; this.code = code;
  }
}
function fail(code: LiveChoiceReceiptContextError['code']): never { throw new LiveChoiceReceiptContextError(code); }
function refusalCode(error: unknown): Refusal {
  if (error !== null && typeof error === 'object' && !isProxy(error)
    && Object.getPrototypeOf(error) === LiveChoiceReceiptContextError.prototype) {
    const d = Object.getOwnPropertyDescriptor(error, 'code');
    if (d && Object.hasOwn(d, 'value') && ['CLOSED', 'FENCED', 'BUSY', 'CURRENTNESS', 'INVALID_METADATA', 'HISTORY_UNAVAILABLE', 'PROVENANCE_UNAVAILABLE'].includes(d.value))
      return d.value as Refusal;
  }
  return 'CURRENTNESS';
}
const UUID = /^[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}$/;
const IDENTITIES = ['tenantId', 'subjectId', 'personaId', 'relationshipId'] as const;
const UNKNOWN_CODES = ['TIMEOUT', 'PAUSED', 'CLOSED', 'CURRENTNESS', 'INVALID_DECISION', 'RAW_FAILURE', 'FENCED',
  'OUTPUT_DISABLED', 'DURABLE_WRITE_FAILED', 'DELIVERY_UNAVAILABLE'] as const;
const NOT_SENT_CODES = ['INVALID_INPUT', 'NOT_CONNECTED', 'BUSY', 'CAPACITY', 'AUTHORITY_DENIED', 'UNAVAILABLE', 'CLOSED'] as const;
const STATES = ['pending', 'ready', 'taken', 'acknowledged', 'failed', 'unknown', 'completed_no_output'] as const;

/** Fixed-field projection, not arbitrary serialization/enumeration. Extra properties are neither read nor copied. */
function data(value: unknown, keys: readonly string[]): Record<string, unknown> {
  if (value === null || typeof value !== 'object' || isProxy(value)
    || ![Object.prototype, null].includes(Object.getPrototypeOf(value))) fail('INVALID_METADATA');
  const copy: Record<string, unknown> = Object.create(null);
  for (const key of keys) {
    const d = Object.getOwnPropertyDescriptor(value, key);
    if (!d || !Object.hasOwn(d, 'value') || !d.enumerable) fail('INVALID_METADATA');
    copy[key] = d.value as unknown;
  }
  return copy;
}
function optional(value: object, key: string): unknown {
  const d = Object.getOwnPropertyDescriptor(value, key);
  if (d === undefined) return undefined;
  if (!Object.hasOwn(d, 'value') || !d.enumerable) fail('INVALID_METADATA');
  return d.value as unknown;
}
function identifier(value: unknown, maxBytes = 128): string {
  if (typeof value !== 'string' || value.length > 128 || value.trim() === '' || Buffer.byteLength(value) > maxBytes
    || Buffer.from(value).toString() !== value || /[\u0000-\u001f\u007f-\u009f]/u.test(value)) fail('INVALID_METADATA');
  return value;
}
function count(value: unknown, max = Number.MAX_SAFE_INTEGER, min = 0): number {
  if (typeof value !== 'number' || !Number.isSafeInteger(value) || value < min || value > max) fail('INVALID_METADATA');
  return value;
}
function bool(value: unknown): boolean { if (typeof value !== 'boolean') fail('INVALID_METADATA'); return value; }
function oneOf<T extends string>(value: unknown, values: readonly T[]): T {
  if (typeof value !== 'string' || !values.includes(value as T)) fail('INVALID_METADATA');
  return value as T;
}
function sourceRefs(value: unknown): readonly Readonly<SourceRef>[] {
  if (value === null || typeof value !== 'object' || isProxy(value) || !Array.isArray(value)
    || Object.getPrototypeOf(value) !== Array.prototype) fail('INVALID_METADATA');
  const length = count(Object.getOwnPropertyDescriptor(value, 'length')?.value, LIVE_CHOICE_RECEIPT_CONTEXT_LIMITS.sources);
  const refs: Readonly<SourceRef>[] = [], seen = new Set<string>();
  for (let i = 0; i < length; i++) {
    const d = Object.getOwnPropertyDescriptor(value, String(i));
    if (!d || !Object.hasOwn(d, 'value') || !d.enumerable) fail('INVALID_METADATA');
    const r = data(d.value, ['id', 'revision']), id = identifier(r.id, 512), revision = count(r.revision, Number.MAX_SAFE_INTEGER, 1);
    if (seen.has(id)) fail('INVALID_METADATA');
    seen.add(id); refs.push(Object.freeze({ id, revision }));
  }
  return Object.freeze(refs);
}
function bindingOf(value: Record<string, unknown>): ReceiptContextBinding {
  const r = data(value.run, ['id', 'generation', 'consentRevision', 'runtimeEpoch', 'artifactId']);
  const run: Readonly<RunTicket> = Object.freeze({ id: identifier(r.id), generation: count(r.generation),
    consentRevision: count(r.consentRevision), runtimeEpoch: count(r.runtimeEpoch), artifactId: r.artifactId === null ? null : identifier(r.artifactId) });
  const i = data(value.identity, IDENTITIES);
  const identity = Object.freeze({ tenantId: identifier(i.tenantId, 512), subjectId: identifier(i.subjectId, 512),
    personaId: identifier(i.personaId, 512), relationshipId: identifier(i.relationshipId, 512) });
  const t = data(value.route, ['lease', 'senderId', 'channelId', 'decide', 'takeInput', 'express']);
  const route = Object.freeze({ lease: identifier(t.lease), senderId: identifier(t.senderId), channelId: identifier(t.channelId),
    decide: bool(t.decide), takeInput: bool(t.takeInput), express: bool(t.express) });
  const g = data(value.contextGrant, ['purpose', 'refs', 'read', 'choiceUse']);
  if (g.purpose !== 'PUBLISHED_MEMORY_FOR_EXPLICIT_LIVE_CHOICE' || g.read !== true || g.choiceUse !== true) fail('INVALID_METADATA');
  const disclosure = optional(value.contextGrant as object, 'disclosure');
  const contextGrant: ReceiptContextBinding['contextGrant'] = Object.freeze({ purpose: g.purpose, refs: sourceRefs(g.refs),
    read: true, choiceUse: true, disclosure: disclosure === undefined ? 'NONE' : oneOf(disclosure, ['NONE', 'BOUND_ROUTE']) });
  return Object.freeze({ run, identity, route, contextGrant });
}
function offerOf(value: unknown): LiveOfferResult {
  const kind = data(value, ['kind']).kind;
  if (kind === 'NOT_SENT') return Object.freeze({ kind, code: oneOf(data(value, ['code']).code, NOT_SENT_CODES) });
  const r = data(value, ['serverEpoch', 'roomEpoch', 'operationId']);
  const serverEpoch = identifier(r.serverEpoch), roomEpoch = identifier(r.roomEpoch), operationId = identifier(r.operationId);
  if (![serverEpoch, roomEpoch, operationId].every(id => UUID.test(id))) fail('INVALID_METADATA');
  return Object.freeze({ kind: oneOf(kind, ['UNKNOWN', 'CLIENT_REPORTED_RECEIVED', 'CONFLICT']), serverEpoch, roomEpoch, operationId });
}
function cycleOf(value: unknown): Cycle | null {
  if (value === null) return null;
  const c = data(value, ['cycleId', 'mode', 'inputTaken', 'result']), cycleId = identifier(c.cycleId);
  const mode = oneOf(c.mode, ['AWAY', 'PARTICIPATING']), inputTaken = bool(c.inputTaken);
  if (mode === 'AWAY' && inputTaken) fail('INVALID_METADATA');
  const r = data(c.result, ['kind', 'cycleId']);
  if (identifier(r.cycleId) !== cycleId) fail('INVALID_METADATA');
  if (r.kind === 'UNKNOWN') return Object.freeze({ cycleId, mode, inputTaken, result: Object.freeze({
    kind: 'UNKNOWN', cycleId, code: oneOf(data(c.result, ['code']).code, UNKNOWN_CODES) }) });
  if (r.kind === 'SELECTED' || r.kind === 'REFUSED') {
    const branch = sevenBranch(data(c.result, ['option']).option);
    if (r.kind === 'REFUSED' && data(c.result, ['code']).code === 'SUPERSEDED_BY_HEARING') {
      if (inputTaken || (branch?.option !== 'SPEAK' && branch?.option !== 'ASK' && branch?.option !== 'ACT')) fail('INVALID_METADATA');
      return Object.freeze({ cycleId, mode, inputTaken, result: Object.freeze({ kind: 'REFUSED', cycleId,
        option: branch.option, code: 'SUPERSEDED_BY_HEARING' }) });
    }
    if (mode !== 'PARTICIPATING' || branch === null) fail('INVALID_METADATA');
    if ((branch.option === 'THINK' || branch.option === 'ACT') && r.kind === 'SELECTED'
      && optional(c.result as object, 'protocol') === DECISION_PROTOCOL) {
      if (data(c.result, ['delivery']).delivery !== null) fail('INVALID_METADATA');
      return Object.freeze({ cycleId, mode, inputTaken, result: Object.freeze({ kind: 'SELECTED', cycleId,
        option: branch.option, delivery: null, protocol: DECISION_PROTOCOL }) });
    }
    if (branch.option === 'THINK' && r.kind === 'SELECTED') {
      const note = data(c.result, ['protocol', 'delivery']);
      if (note.protocol !== PRIVATE_NOTE_PROTOCOL || note.delivery !== null || inputTaken) fail('INVALID_METADATA');
      return Object.freeze({ cycleId, mode, inputTaken, result: Object.freeze({ kind: 'SELECTED', cycleId,
        option: 'THINK', delivery: null, protocol: PRIVATE_NOTE_PROTOCOL as typeof PRIVATE_NOTE_PROTOCOL }) });
    }
    if (branch.option === 'RECALL' && r.kind === 'SELECTED') {
      if (data(c.result, ['delivery']).delivery !== null) fail('INVALID_METADATA');
      return Object.freeze({ cycleId, mode, inputTaken,
        result: Object.freeze({ kind: 'SELECTED', cycleId, option: 'RECALL', delivery: null }) });
    }
    if (branch.choice === 'PUBLIC_TEXT' && r.kind === 'REFUSED') {
      if (inputTaken || data(c.result, ['code']).code !== 'BODY_RATE_UNAVAILABLE') fail('INVALID_METADATA');
      return Object.freeze({ cycleId, mode, inputTaken, result: Object.freeze({ kind: 'REFUSED', cycleId,
        option: branch.option, code: 'BODY_RATE_UNAVAILABLE' }) });
    }
    if (branch.choice === 'UNAVAILABLE') {
      if (r.kind !== 'REFUSED' || data(c.result, ['code']).code !== 'NO_BOUND_ACTION') fail('INVALID_METADATA');
      return Object.freeze({ cycleId, mode, inputTaken, result: Object.freeze({ kind: 'REFUSED', cycleId, option: branch.option, code: 'NO_BOUND_ACTION' }) });
    }
    if (r.kind !== 'SELECTED') fail('INVALID_METADATA');
    const offer = data(c.result, ['delivery']).delivery;
    if (branch.choice === 'PUBLIC_TEXT') return Object.freeze({ cycleId, mode, inputTaken,
      result: Object.freeze({ kind: 'SELECTED', cycleId, option: branch.option, delivery: offerOf(offer) }) });
    if (offer !== null) fail('INVALID_METADATA');
    return Object.freeze({ cycleId, mode, inputTaken, result: Object.freeze({ kind: 'SELECTED', cycleId, option: branch.option, delivery: null }) });
  }
  if (r.kind !== 'DECIDED') fail('INVALID_METADATA');
  const d = data(c.result, ['choice', 'delivery']);
  const choice = oneOf(d.choice, mode === 'AWAY' ? ['ENTER', 'REST'] as const : ['SILENT', 'LEAVE', 'PUBLIC_TEXT'] as const);
  const delivery = d.delivery === null ? null : offerOf(d.delivery);
  if ((choice === 'PUBLIC_TEXT') !== (delivery !== null)) fail('INVALID_METADATA');
  return Object.freeze({ cycleId, mode, inputTaken, result: Object.freeze({ kind: 'DECIDED', cycleId, choice, delivery }) });
}
function snapshotOf(value: unknown): Snapshot {
  const r = data(value, ['semantics', 'state', 'logicalPending', 'actualPending', 'callsConsumed', 'lastCycle']);
  if (r.semantics !== 'LIVE_CHOICE_HOST_PROTOTYPE') fail('INVALID_METADATA');
  return Object.freeze({ semantics: r.semantics, state: oneOf(r.state, ['AWAY', 'PARTICIPATING', 'PAUSED', 'CLOSED']),
    logicalPending: bool(r.logicalPending), actualPending: bool(r.actualPending), callsConsumed: count(r.callsConsumed), lastCycle: cycleOf(r.lastCycle) });
}
function receiptOf(value: unknown): SafetyReceipt {
  if (value === null) return null;
  const r = data(value, ['state', 'reserved', 'deliveryId']), state = oneOf(r.state, STATES), reserved = bool(r.reserved);
  const deliveryId = r.deliveryId === null ? null : identifier(r.deliveryId);
  if (deliveryId !== null && !UUID.test(deliveryId)) fail('INVALID_METADATA');
  if (['ready', 'taken', 'acknowledged'].includes(state) && (!reserved || deliveryId === null)) fail('INVALID_METADATA');
  if (state === 'completed_no_output' && (!reserved || deliveryId !== null)) fail('INVALID_METADATA');
  if (state === 'pending' && deliveryId !== null) fail('INVALID_METADATA');
  return Object.freeze({ state, reserved, deliveryId });
}
function project(cycle: Cycle, ordinal: number, receipt: SafetyReceipt, binding: ReceiptContextBinding): ReceiptContextEntry {
  const result = cycle.result, choice = result.kind === 'DECIDED' ? result.choice : null;
  const delivery = result.kind === 'DECIDED' || result.kind === 'SELECTED' ? result.delivery : null;
  if (result.kind !== 'UNKNOWN') {
    if (receipt === null || !receipt.reserved) fail('INVALID_METADATA');
    if (delivery === null && receipt.state !== 'completed_no_output') fail('INVALID_METADATA');
    if (delivery !== null) {
      if (!binding.route.express) fail('INVALID_METADATA');
      if (receipt.deliveryId === null) fail('INVALID_METADATA');
      if (delivery.kind !== 'NOT_SENT' && delivery.operationId !== receipt.deliveryId) fail('INVALID_METADATA');
      if (delivery.kind === 'NOT_SENT' || delivery.kind === 'CONFLICT') {
        if (receipt.state !== 'unknown') fail('INVALID_METADATA');
      } else if (receipt.state !== 'taken' && receipt.state !== 'acknowledged') fail('INVALID_METADATA');
    }
  }
  // UNKNOWN never acquires a choice, an offer-return fact or a per-request settlement claim.
  // The canonical historical ACK can coexist with an UNKNOWN caller result.
  const acknowledged = receipt?.state === 'acknowledged';
  return Object.freeze({ ordinal, mode: cycle.mode, input: cycle.inputTaken ? 'TAKEN' : 'NOT_TAKEN',
    selection: result.kind, choice, unknownCode: result.kind === 'UNKNOWN' ? result.code : null,
    ...('option' in result ? { option: result.option } : {}), ...(result.kind === 'REFUSED' ? { refusalCode: result.code } : {}),
    offer: delivery !== null ? 'RETURNED' : result.kind !== 'UNKNOWN' ? 'NOT_APPLICABLE' : 'NOT_OBSERVED',
    offerResult: delivery?.kind ?? null, notSentCode: delivery?.kind === 'NOT_SENT' ? delivery.code : null,
    physicalSettlement: 'NOT_EXPOSED',
    clientAck: acknowledged ? 'RECORDED_DURABLY' : delivery?.kind === 'CLIENT_REPORTED_RECEIVED' ? 'REPORTED_IN_OFFER' : 'NOT_OBSERVED',
    durableState: receipt?.state ?? 'ABSENT', reserved: receipt?.reserved ?? null,
    durableReconcile: acknowledged ? 'ACKNOWLEDGED_RECORDED' : 'NOT_RECORDED',
    reconcileCallerResult: 'NOT_OBSERVED', readByPersonOrSubject: 'NOT_ESTABLISHED' });
}
/** Observe only plain native rejected promises; never assimilate an arbitrary thenable/getter. */
function observeRejected(value: unknown): void {
  if (isPromise(value) && Object.getPrototypeOf(value) === Promise.prototype
    && !Object.hasOwn(value, 'constructor') && !Object.hasOwn(value, 'then')) {
    try { void Promise.prototype.then.call(value, undefined, () => undefined); } catch { /* refusal remains */ }
  }
}

/** The trusted launcher must create this alongside a fresh anchored host, before its first cycle.
 * Every grant ref is a conservative dependency, including refs not selected in a particular cycle.
 * No automatic consider/reconcile, raw dispatch, receipt writes, persistence or history restoration. */
export function createLiveChoiceReceiptContext(config: LiveChoiceReceiptContextConfig,
  /** Internal original-engine generation view. The public host's historical lastCycle is unchanged. */
  nativeSnapshot?: LiveChoiceReceiptContextConfig['host']['snapshot']): LiveChoiceReceiptContext {
  let binding: ReceiptContextBinding, capacity: number, maxEntries: number, maxBytes: number;
  let vault: AnchoredVault, store: MemoryStore, host: LiveChoiceReceiptContextConfig['host'];
  let snapshot: LiveChoiceReceiptContextConfig['host']['snapshot'], validate: LiveChoiceReceiptContextConfig['validateCurrent'];
  let readAssociation: LiveChoiceReceiptContextConfig['readAssociation'];
  const getStore = Object.getOwnPropertyDescriptor(AnchoredVault.prototype, 'store')!.get!;
  const readReceipt = AnchoredVault.prototype.requestReceipt, sourceSnapshot = MemoryStore.prototype.retrievalSnapshotForRun;
  const readScope = MemoryStore.prototype.scope;
  try {
    const c = data(config, ['vault', 'host', 'run', 'identity', 'route', 'contextGrant', 'validateCurrent']);
    binding = bindingOf(c);
    const limit = (key: string, fallback: number, min: number, max: number): number => {
      const value = optional(config, key);
      return count(value === undefined ? fallback : value, max, min);
    };
    capacity = limit('capacity', 16, 1, LIVE_CHOICE_RECEIPT_CONTEXT_LIMITS.capacity);
    maxEntries = limit('maxEntries', Math.min(8, capacity), 1, capacity);
    maxBytes = limit('maxBytes', LIVE_CHOICE_RECEIPT_CONTEXT_LIMITS.bytes, 1024, LIVE_CHOICE_RECEIPT_CONTEXT_LIMITS.bytes);
    vault = c.vault as AnchoredVault; host = c.host as LiveChoiceReceiptContextConfig['host'];
    if (vault === null || typeof vault !== 'object' || isProxy(vault) || Object.getPrototypeOf(vault) !== AnchoredVault.prototype) fail('INVALID_CONFIG');
    store = Reflect.apply(getStore, vault, []) as MemoryStore;
    if (isProxy(store) || Object.getPrototypeOf(store) !== MemoryStore.prototype) fail('INVALID_CONFIG');
    snapshot = nativeSnapshot ?? data(host, ['snapshot']).snapshot as typeof snapshot;
    validate = c.validateCurrent as typeof validate;
    readAssociation = optional(config, 'readAssociation') as typeof readAssociation;
    if (readAssociation !== undefined && (typeof readAssociation !== 'function' || isProxy(readAssociation))) fail('INVALID_CONFIG');
    for (const fn of [snapshot, validate]) if (typeof fn !== 'function' || isProxy(fn)) fail('INVALID_CONFIG');
  } catch { fail('INVALID_CONFIG'); }
  let status: 'OPEN' | 'FENCED' | 'CLOSED' = 'OPEN', busy = false, highWater = 0, ordinal = 0, evicted = 0;
  let records: Readonly<{ cycle: Cycle; ordinal: number }>[] = [];
  const check = (): void => { if (status !== 'OPEN') fail(status); };
  const external = <T>(fn: () => T): T => { const value = fn(); check(); return value; };
  const association = (requestId: string | null, receipt: SafetyReceipt = null): void => {
    if (readAssociation === undefined) fail('PROVENANCE_UNAVAILABLE');
    const value: unknown = external(() => Reflect.apply(readAssociation!, undefined, [requestId]));
    if (value === null || value === undefined) fail('PROVENANCE_UNAVAILABLE');
    observeRejected(value);
    const original = data(value, ['vault', 'host', 'run', 'identity', 'route', 'contextGrant', 'requestId', 'deliveryId']);
    // Equality checks bind supplied ORIGINAL evidence; they do not authenticate its producer.
    // In particular, canonical state/reserved/deliveryId cannot supply the missing run or grant.
    if (original.vault !== vault || original.host !== host || original.requestId !== requestId
      || original.deliveryId !== (receipt?.deliveryId ?? null)
      || JSON.stringify(bindingOf(original)) !== JSON.stringify(binding)) fail('PROVENANCE_UNAVAILABLE');
  };
  const policy = (): void => {
    association(null);
    const verdict = external(() => Reflect.apply(validate, undefined, [binding]));
    if (verdict !== true) { observeRejected(verdict); fail('CURRENTNESS'); }
  };
  const sources = (): number => {
    const scope = external(() => Reflect.apply(readScope, store, [binding.run.id]) as ReturnType<MemoryStore['scope']>);
    if (IDENTITIES.some(key => scope[key] !== binding.identity[key])) fail('CURRENTNESS');
    // This existing API checks the active artifact AND the complete selected source closure at one asOf.
    // It returns bounded memory bodies internally; none is retained, serialized, hashed or put in the view.
    const observed = external(() => Reflect.apply(sourceSnapshot, store, [binding.run,
      binding.contextGrant.refs.map(ref => ({ id: ref.id, revision: ref.revision }))]) as ReturnType<MemoryStore['retrievalSnapshotForRun']>);
    const a = observed.authority, run = binding.run;
    if (a.id !== run.id || a.generation !== run.generation || a.consentRevision !== run.consentRevision || a.runtimeEpoch !== run.runtimeEpoch
      || !Number.isSafeInteger(observed.asOf) || observed.asOf < highWater) fail('CURRENTNESS');
    return observed.asOf;
  };
  const hostSnapshot = (): Snapshot => snapshotOf(external(() => Reflect.apply(snapshot, host, [])));
  const usable = (s: Snapshot): void => {
    if (s.state === 'CLOSED' || s.state === 'PAUSED' || !binding.route.decide) fail('CURRENTNESS');
  };
  const fence = (): void => { if (status !== 'CLOSED') status = 'FENCED'; records = []; };
  const refused = (code: Refusal): ReceiptContextResult => Object.freeze({ kind: 'UNAVAILABLE', code });
  // Refuse historical metadata without a provenance seam: no relabeling an already-used host with new grants/run.
  try {
    policy(); highWater = sources(); const first = hostSnapshot(); usable(first);
    if (first.lastCycle !== null || first.logicalPending) fail('HISTORY_UNAVAILABLE');
    policy(); const last = hostSnapshot(); usable(last);
    if (last.lastCycle !== null || last.logicalPending) fail('HISTORY_UNAVAILABLE');
    highWater = sources();
    const final = hostSnapshot(); usable(final);
    if (JSON.stringify(last) !== JSON.stringify(final)) fail('CURRENTNESS');
  } catch (error) {
    fence(); throw new LiveChoiceReceiptContextError(refusalCode(error));
  }
  return Object.freeze({
    read(): ReceiptContextResult {
      if (status !== 'OPEN') return refused(status);
      if (busy) { fence(); return refused('BUSY'); }
      busy = true;
      try {
        policy(); const beforeTime = sources(), before = hostSnapshot(); usable(before);
        const pending = records.slice(), cycle = before.lastCycle;
        let nextOrdinal = ordinal, nextEvicted = evicted;
        if (cycle !== null) {
          const prior = pending.find(entry => entry.cycle.cycleId === cycle.cycleId);
          if (prior !== undefined) {
            if (JSON.stringify(prior.cycle) !== JSON.stringify(cycle) || prior !== pending.at(-1)) fail('INVALID_METADATA');
          } else {
            if (nextOrdinal === Number.MAX_SAFE_INTEGER) fail('HISTORY_UNAVAILABLE');
            pending.push(Object.freeze({ cycle, ordinal: ++nextOrdinal }));
            if (pending.length > capacity) { pending.shift(); nextEvicted++; }
          }
        } else if (pending.length !== 0) fail('INVALID_METADATA');
        // Full bounded retained scan, including rows that will be omitted from the output.
        const entries = pending.map(entry => {
          const receipt = receiptOf(external(() => Reflect.apply(readReceipt, vault, [entry.cycle.cycleId])));
          association(entry.cycle.cycleId, receipt);
          return project(entry.cycle, entry.ordinal, receipt, binding);
        });
        policy(); const after = hostSnapshot(); usable(after);
        if (JSON.stringify(before) !== JSON.stringify(after)) fail('CURRENTNESS');
        const afterTime = sources();
        if (afterTime < beforeTime) fail('CURRENTNESS');
        // Native source validation can call the supplied wall clock. Re-sample after it.
        // The original native host snapshot only reads RAM/native getters (no caller callbacks).
        // That trusted-input contract ends the finite check sequence; arbitrary effectful wrappers
        // cannot be made atomic by alternating host/source callbacks indefinitely.
        const final = hostSnapshot(); usable(final);
        if (JSON.stringify(after) !== JSON.stringify(final)) fail('CURRENTNESS');
        check();
        const selected = entries.slice(-maxEntries);
        const view = (): ReceiptContextView => Object.freeze({ kind: 'AVAILABLE', semantics: 'LIVE_CHOICE_RECEIPT_CONTEXT_PROTOTYPE',
          provenance: 'TRUSTED_COMPOSITION_INPUT',
          state: final.state as 'AWAY' | 'PARTICIPATING', logicalPending: final.logicalPending,
          rawOccupancy: final.actualPending ? 'RAW_HELD' : 'NO_RAW_HELD_OBSERVED', entries: Object.freeze(selected.slice()),
          scanned: pending.length, omitted: pending.length - selected.length, evicted: nextEvicted });
        let result = view();
        while (Buffer.byteLength(JSON.stringify(result)) > maxBytes && selected.length > 0) { selected.shift(); result = view(); }
        if (Buffer.byteLength(JSON.stringify(result)) > maxBytes) fail('INVALID_METADATA');
        records = pending; ordinal = nextOrdinal; evicted = nextEvicted; highWater = afterTime;
        return result;
      } catch (error) {
        fence();
        return refused(refusalCode(error));
      } finally { busy = false; }
    },
    close(): void { status = 'CLOSED'; records = []; },
  });
}
