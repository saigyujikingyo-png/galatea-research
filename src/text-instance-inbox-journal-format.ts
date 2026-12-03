import { createHash } from 'node:crypto';
import { isProxy } from 'node:util/types';
import type { ScopeIdentity } from './contracts.ts';

export const TEXT_INSTANCE_INBOX_LIMITS = Object.freeze({
  messages: 64, events: 128, retainedInputBytes: 1_048_576, textUnits: 4_096, textBytes: 16_384,
  idBytes: 128, lifetimeMs: 86_400_000, eventBytes: 32_768, databaseBytes: 4_194_304, pageBytes: 4_096,
});
export type InboxScope = Readonly<ScopeIdentity & { scopeId: string; generation: number; consentRevision: number }>;
export type InboxSource = Readonly<{ senderId: string; channelId: string; serverEpoch: string; sessionRef: string }>;
export type InboxIdentity = Readonly<{ scope: InboxScope; source: InboxSource; clientMessageId: string }>;
export type InboxInput = InboxIdentity & Readonly<{ text: string; receivedAt: number; expiresAt: number }>;
export type ReceivedInboxInput = Readonly<{ kind: 'RECEIVED_VOLATILE'; input: InboxInput }>;
export type InboxDisposition = Readonly<{ kind: 'CONSUMED' | 'REVOKED' | 'EXPIRED'; operationId: string }>;
export type InboxAuthority = Readonly<{ scope: InboxScope; now: number; expiresAt: number; read: boolean; write: boolean }>;
export type InboxEvent = Readonly<{ version: 1; kind: 'COMMITTED'; input: InboxInput; at: number }>
  | Readonly<{ version: 1; kind: 'DISPOSED'; key: string; disposition: InboxDisposition; at: number }>;
export type InboxReceipt = Readonly<{ key: string; identity: InboxIdentity; committedAt: number; commitSequence: number;
  expiresAt: number; state: 'COMMITTED' | InboxDisposition['kind']; disposition: InboxDisposition | null;
  disposedAt: number | null; dispositionSequence: number | null }>;
export type InboxEntry = { input: InboxInput; receipt: InboxReceipt };
export type InboxErrorCode = 'INVALID_INPUT' | 'PATH_DENIED' | 'ALREADY_EXISTS' | 'MISSING' | 'BUSY'
  | 'AUTHORITY_DENIED' | 'CLOCK_FAILED' | 'BINDING_MISMATCH' | 'CORRUPT' | 'UNSUPPORTED_VERSION'
  | 'RECOVERY_REQUIRED' | 'CAPACITY' | 'IDEMPOTENCY_CONFLICT' | 'NOT_FOUND' | 'TERMINAL_CONFLICT'
  | 'NOT_EXPIRED' | 'EXPIRED' | 'COMMIT_UNKNOWN' | 'IO_FAILED' | 'FENCED' | 'CLOSED' | 'REENTRANT';

export class TextInstanceInboxJournalError extends Error {
  readonly code: InboxErrorCode;
  constructor(code: InboxErrorCode) { super(code); this.name = 'TextInstanceInboxJournalError'; this.code = code; }
}
export function inboxFail(code: InboxErrorCode): never { throw new TextInstanceInboxJournalError(code); }
export function inboxRecord(value: unknown, keys: readonly string[]): Record<string, unknown> {
  if (value === null || typeof value !== 'object' || isProxy(value)
    || ![Object.prototype, null].includes(Object.getPrototypeOf(value))) inboxFail('INVALID_INPUT');
  const descriptors = Object.getOwnPropertyDescriptors(value);
  if (Reflect.ownKeys(value).length !== keys.length || keys.some(key => !descriptors[key]
    || !Object.hasOwn(descriptors[key], 'value'))) inboxFail('INVALID_INPUT');
  return Object.fromEntries(keys.map(key => [key, descriptors[key]!.value]));
}
export function inboxId(value: unknown): string {
  if (typeof value !== 'string' || !/^[A-Za-z0-9][A-Za-z0-9_.:-]*$/.test(value)
    || Buffer.byteLength(value) > TEXT_INSTANCE_INBOX_LIMITS.idBytes) inboxFail('INVALID_INPUT');
  return value;
}
export function inboxTime(value: unknown): number {
  if (typeof value !== 'number' || !Number.isSafeInteger(value) || value < 0 || Object.is(value, -0)) inboxFail('INVALID_INPUT');
  return value;
}
export function inboxScope(value: unknown): InboxScope {
  const scope = inboxRecord(value, ['tenantId', 'subjectId', 'personaId', 'relationshipId', 'scopeId', 'generation', 'consentRevision']);
  return Object.freeze({ tenantId: inboxId(scope.tenantId), subjectId: inboxId(scope.subjectId),
    personaId: inboxId(scope.personaId), relationshipId: inboxId(scope.relationshipId), scopeId: inboxId(scope.scopeId),
    generation: inboxTime(scope.generation), consentRevision: inboxTime(scope.consentRevision) });
}
function sourceOf(value: unknown): InboxSource {
  const source = inboxRecord(value, ['senderId', 'channelId', 'serverEpoch', 'sessionRef']);
  return Object.freeze({ senderId: inboxId(source.senderId), channelId: inboxId(source.channelId),
    serverEpoch: inboxId(source.serverEpoch), sessionRef: inboxId(source.sessionRef) });
}
export function inboxIdentity(value: unknown): InboxIdentity {
  const identity = inboxRecord(value, ['scope', 'source', 'clientMessageId']);
  return Object.freeze({ scope: inboxScope(identity.scope), source: sourceOf(identity.source), clientMessageId: inboxId(identity.clientMessageId) });
}
export function identityOf(input: InboxInput): InboxIdentity {
  return Object.freeze({ scope: input.scope, source: input.source, clientMessageId: input.clientMessageId });
}
export function inboxInput(value: unknown): InboxInput {
  const input = inboxRecord(value, ['scope', 'source', 'clientMessageId', 'text', 'receivedAt', 'expiresAt']);
  const text = input.text, receivedAt = inboxTime(input.receivedAt), expiresAt = inboxTime(input.expiresAt);
  if (typeof text !== 'string' || text.trim().length === 0 || text.length > TEXT_INSTANCE_INBOX_LIMITS.textUnits
    || Buffer.byteLength(text) > TEXT_INSTANCE_INBOX_LIMITS.textBytes || Buffer.from(text).toString('utf8') !== text
    || expiresAt <= receivedAt || expiresAt - receivedAt > TEXT_INSTANCE_INBOX_LIMITS.lifetimeMs) inboxFail('INVALID_INPUT');
  return Object.freeze({ scope: inboxScope(input.scope), source: sourceOf(input.source), clientMessageId: inboxId(input.clientMessageId),
    text, receivedAt, expiresAt });
}
export function receiveTextInstanceInput(value: InboxInput): ReceivedInboxInput {
  return Object.freeze({ kind: 'RECEIVED_VOLATILE', input: inboxInput(value) });
}
export function inboxReceived(value: unknown): InboxInput {
  const received = inboxRecord(value, ['kind', 'input']);
  if (received.kind !== 'RECEIVED_VOLATILE') inboxFail('INVALID_INPUT');
  return inboxInput(received.input);
}
export function inboxDisposition(value: unknown): InboxDisposition {
  const disposition = inboxRecord(value, ['kind', 'operationId']);
  if (disposition.kind !== 'CONSUMED' && disposition.kind !== 'REVOKED' && disposition.kind !== 'EXPIRED') inboxFail('INVALID_INPUT');
  return Object.freeze({ kind: disposition.kind, operationId: inboxId(disposition.operationId) });
}
export function inboxAuthority(value: unknown): InboxAuthority {
  const authority = inboxRecord(value, ['scope', 'now', 'expiresAt', 'read', 'write']);
  if (typeof authority.read !== 'boolean' || typeof authority.write !== 'boolean') inboxFail('INVALID_INPUT');
  return Object.freeze({ scope: inboxScope(authority.scope), now: inboxTime(authority.now), expiresAt: inboxTime(authority.expiresAt),
    read: authority.read, write: authority.write });
}
export function inboxHash(value: string): string { return createHash('sha256').update(value, 'utf8').digest('hex'); }
export function inboxKey(identity: InboxIdentity): string { return inboxHash(JSON.stringify(identity)); }
export function inboxEvent(value: unknown): InboxEvent {
  if (value === null || typeof value !== 'object' || isProxy(value)) inboxFail('INVALID_INPUT');
  const version = Object.getOwnPropertyDescriptor(value, 'version');
  if (!version || !Object.hasOwn(version, 'value')) inboxFail('INVALID_INPUT');
  if (version.value !== 1) inboxFail('UNSUPPORTED_VERSION');
  const kind = Object.getOwnPropertyDescriptor(value, 'kind');
  if (!kind || !Object.hasOwn(kind, 'value')) inboxFail('INVALID_INPUT');
  if (kind.value === 'COMMITTED') {
    const event = inboxRecord(value, ['version', 'kind', 'input', 'at']);
    return Object.freeze({ version: 1, kind: 'COMMITTED', input: inboxInput(event.input), at: inboxTime(event.at) });
  }
  const event = inboxRecord(value, ['version', 'kind', 'key', 'disposition', 'at']);
  if (event.kind !== 'DISPOSED' || typeof event.key !== 'string' || !/^[a-f0-9]{64}$/.test(event.key)) inboxFail('INVALID_INPUT');
  return Object.freeze({ version: 1, kind: 'DISPOSED', key: event.key, disposition: inboxDisposition(event.disposition), at: inboxTime(event.at) });
}
export function applyInboxEvent(entries: Map<string, InboxEntry>, event: InboxEvent, sequence: number, scope: InboxScope): void {
  if (event.kind === 'COMMITTED') {
    const input = event.input, identity = identityOf(input), key = inboxKey(identity);
    if (JSON.stringify(scope) !== JSON.stringify(input.scope) || entries.has(key) || input.receivedAt > event.at
      || event.at >= input.expiresAt) inboxFail('CORRUPT');
    entries.set(key, { input, receipt: Object.freeze({ key, identity, committedAt: event.at, commitSequence: sequence,
      expiresAt: input.expiresAt, state: 'COMMITTED', disposition: null, disposedAt: null, dispositionSequence: null }) });
    return;
  }
  const entry = entries.get(event.key);
  if (!entry || entry.receipt.state !== 'COMMITTED' || event.at < entry.receipt.committedAt
    || [...entries.values()].some(item => item.receipt.disposition?.operationId === event.disposition.operationId)
    || (event.disposition.kind === 'CONSUMED' && event.at >= entry.input.expiresAt)
    || (event.disposition.kind === 'EXPIRED' && event.at < entry.input.expiresAt)) inboxFail('CORRUPT');
  entry.receipt = Object.freeze({ ...entry.receipt, state: event.disposition.kind, disposition: event.disposition,
    disposedAt: event.at, dispositionSequence: sequence });
}
