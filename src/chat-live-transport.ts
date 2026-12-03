/**
 * Closed local boundary of the live text transport (LIVE_TEXT_TRANSPORT_PROTOTYPE).
 *
 * Stateless helpers for createChatHttpService's privileged live port: they decode trusted host records
 * without invoking accessors or proxies and judge one synchronous readCurrent result. Nothing here holds
 * state, performs I/O or authorizes by default. Live delivery facts describe transport only: they are not
 * model-token streaming, human reading, TA intent or a participation/route authority of their own.
 */
import { isPromise, isProxy } from 'node:util/types';
import type { RunTicket } from './contracts.ts';
import type { InboxInput } from './text-instance-inbox-journal.ts';

export const CHAT_LIVE_LIMITS = Object.freeze({
  inputs: 64, inputBytes: 1_048_576, outputs: 64, outputBytes: 1_048_576, frameBytes: 32_768,
  heartbeatMs: 5_000, streamMs: 1_800_000, backpressureMs: 5_000,
});

export type LivePhase = 'CONNECT' | 'INPUT' | 'TAKE_INPUT' | 'OUTPUT' | 'ACK';
export type LiveRun = Readonly<RunTicket>;
export type LiveBinding = Readonly<{ run: LiveRun; routeLease: string; serverEpoch: string; roomEpoch: string;
  senderId: string; channelId: string }>;
export type LiveAuthority = { kind: 'current'; binding: LiveBinding }
  | { kind: 'denied'; reason: 'TEMPORARILY_UNAVAILABLE' | 'SCOPE_REVOKED' | 'ROUTE_REVOKED' };
/** Required synchronous trusted host read; actual revocation must also close the port synchronously. */
export type LiveReadCurrent = (binding: LiveBinding, phase: LivePhase) => LiveAuthority;
export type LiveBindOptions = { run: RunTicket; routeLease: string; readCurrent: LiveReadCurrent };
export type LiveInputVolatile = Readonly<{ kind: 'LIVE_INPUT_VOLATILE'; serverEpoch: string; roomEpoch: string;
  clientMessageId: string; messageId: string; text: string; sender: Readonly<{ id: string; displayName: string }>;
  channel: Readonly<{ id: string; displayName: string }>; acceptedAt: number }>;
export type DurableInboxInput = Readonly<{ kind: 'DURABLE_INBOX_INPUT'; journalId: string; input: InboxInput }>;
export type LiveChoiceInput = LiveInputVolatile | DurableInboxInput;
export type LiveChoiceInboxSelection = Readonly<{ takeInput(): DurableInboxInput; validateCurrent(): boolean }>;
/** Transport facts only: UNKNOWN after a write attempt, or an explicit client-app ACK. Never human attention. */
export type LocalDeliveryResult = Readonly<{ kind: 'UNKNOWN' | 'CLIENT_REPORTED_RECEIVED'; serverEpoch: string;
  roomEpoch: string; operationId: string }>;
export type LiveNotSentCode = 'INVALID_INPUT' | 'NOT_CONNECTED' | 'BUSY' | 'CAPACITY' | 'AUTHORITY_DENIED'
  | 'UNAVAILABLE' | 'CLOSED';
export type LiveOfferResult = LocalDeliveryResult | Readonly<{ kind: 'NOT_SENT'; code: LiveNotSentCode }>
  | Readonly<{ kind: 'CONFLICT'; serverEpoch: string; roomEpoch: string; operationId: string }>;
export type LivePort = Readonly<{
  binding(): LiveBinding;
  takeInput(): LiveInputVolatile | null;
  offerPublicText(input: { operationId: string; text: string }): LiveOfferResult;
  receipt(operationId: string): LocalDeliveryResult | null;
  /** Synchronously invalidate in-progress effects; retain binding, records and an otherwise idle stream. */
  fence(): void;
  close(): void;
}>;
/** CURRENT authorizes one effect; TEMPORARY refuses it; PERMANENT refuses and closes the port forever. */
export type LiveVerdict = 'CURRENT' | 'TEMPORARY' | 'PERMANENT';

const UUID = /^[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}$/;
const ID_BYTES = 128;

/** Exactly these own enumerable data properties; proxies, accessors, symbols and foreign prototypes refused. */
function closedRecord(input: unknown, keys: readonly string[]): Record<string, unknown> | null {
  if (input === null || typeof input !== 'object' || isProxy(input)) return null;
  const prototype: unknown = Object.getPrototypeOf(input);
  if (prototype !== Object.prototype && prototype !== null) return null;
  const descriptors = Object.getOwnPropertyDescriptors(input);
  if (Reflect.ownKeys(descriptors).length !== keys.length) return null;
  const copy = Object.create(null) as Record<string, unknown>;
  for (const key of keys) {
    const descriptor: PropertyDescriptor | undefined = Object.hasOwn(descriptors, key) ? descriptors[key] : undefined;
    if (descriptor === undefined || !Object.hasOwn(descriptor, 'value') || descriptor.enumerable !== true) return null;
    copy[key] = descriptor.value;
  }
  return copy;
}
function identifier(value: unknown): string | null {
  return typeof value === 'string' && value.trim() !== '' && !value.includes('\0')
    && Buffer.byteLength(value, 'utf8') <= ID_BYTES && Buffer.from(value, 'utf8').toString('utf8') === value ? value : null;
}
function count(value: unknown): number | null {
  return typeof value === 'number' && Number.isSafeInteger(value) && value >= 0 ? value : null;
}
function uuid(value: unknown): string | null { return typeof value === 'string' && UUID.test(value) ? value : null; }
function decodeRun(input: unknown): LiveRun | null {
  const r = closedRecord(input, ['id', 'generation', 'consentRevision', 'runtimeEpoch', 'artifactId']);
  if (r === null) return null;
  const id = identifier(r.id), generation = count(r.generation), consentRevision = count(r.consentRevision);
  const runtimeEpoch = count(r.runtimeEpoch), artifactId = r.artifactId === null ? null : identifier(r.artifactId);
  if (id === null || generation === null || consentRevision === null || runtimeEpoch === null
    || (r.artifactId !== null && artifactId === null)) return null;
  return Object.freeze({ id, generation, consentRevision, runtimeEpoch, artifactId });
}

/** bindLive({run, routeLease, readCurrent}) as a frozen copy, or null; the host function is never invoked. */
export function decodeLiveBind(input: unknown): { run: LiveRun; routeLease: string; readCurrent: LiveReadCurrent } | null {
  const r = closedRecord(input, ['run', 'routeLease', 'readCurrent']);
  if (r === null) return null;
  const run = decodeRun(r.run), routeLease = identifier(r.routeLease), readCurrent = r.readCurrent;
  if (run === null || routeLease === null || typeof readCurrent !== 'function' || isProxy(readCurrent)) return null;
  return { run, routeLease, readCurrent: readCurrent as LiveReadCurrent };
}
/** offerPublicText({operationId, text}) shape; the caller applies the shared text bounds. */
export function decodeLiveOffer(input: unknown): { operationId: string; text: string } | null {
  const r = closedRecord(input, ['operationId', 'text']);
  const operationId = r === null ? null : uuid(r.operationId);
  const text = r === null ? null : r.text;
  return operationId !== null && typeof text === 'string' ? { operationId, text } : null;
}
export function liveBindingKey(binding: LiveBinding): string {
  const { run } = binding;
  return JSON.stringify([run.id, run.generation, run.consentRevision, run.runtimeEpoch, run.artifactId,
    binding.routeLease, binding.serverEpoch, binding.roomEpoch, binding.senderId, binding.channelId]);
}
function decodedBindingKey(input: unknown): string | null {
  const r = closedRecord(input, ['run', 'routeLease', 'serverEpoch', 'roomEpoch', 'senderId', 'channelId']);
  if (r === null) return null;
  const run = decodeRun(r.run), routeLease = identifier(r.routeLease), serverEpoch = uuid(r.serverEpoch);
  const roomEpoch = uuid(r.roomEpoch), senderId = identifier(r.senderId), channelId = identifier(r.channelId);
  if (run === null || routeLease === null || serverEpoch === null || roomEpoch === null || senderId === null
    || channelId === null) return null;
  return liveBindingKey({ run, routeLease, serverEpoch, roomEpoch, senderId, channelId });
}

/**
 * Judges one readCurrent result. Only {kind:'current', binding:<the original binding>} is CURRENT; a valid but
 * different binding or a permanent denial is PERMANENT; anything else (thenables, malformed or accessor-shaped
 * values) is TEMPORARY. A native promise is observed so a later rejection is never unhandled.
 */
export function judgeLiveAuthority(raw: unknown, original: LiveBinding, originalKey: string): LiveVerdict {
  const current = closedRecord(raw, ['kind', 'binding']);
  if (current !== null && current.kind === 'current') {
    if (current.binding === original) return 'CURRENT';
    const key = decodedBindingKey(current.binding);
    if (key !== null) return key === originalKey ? 'CURRENT' : 'PERMANENT';
  }
  const denied = closedRecord(raw, ['kind', 'reason']);
  if (denied !== null && denied.kind === 'denied') {
    if (denied.reason === 'TEMPORARILY_UNAVAILABLE') return 'TEMPORARY';
    if (denied.reason === 'SCOPE_REVOKED' || denied.reason === 'ROUTE_REVOKED') return 'PERMANENT';
  }
  if (isPromise(raw)) {
    try { void Promise.prototype.then.call(raw, undefined, () => undefined); } catch { /* still never authorization */ }
  }
  return 'TEMPORARY';
}
