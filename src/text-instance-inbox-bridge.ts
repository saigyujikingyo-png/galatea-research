import { randomUUID } from 'node:crypto';
import { lstatSync, realpathSync } from 'node:fs';
import { dirname, isAbsolute, relative, resolve, sep } from 'node:path';
import { fileURLToPath } from 'node:url';
import { ChatHttpServiceError } from './chat-http-service.ts';
import type { ChatHttpInboxService, ChatInputReference, ChatReceivedMetadata } from './chat-http-service.ts';
import type { LiveBinding, LiveChoiceInboxSelection } from './chat-live-transport.ts';
import { TextInstanceInboxJournal, TEXT_INSTANCE_INBOX_LIMITS, TextInstanceInboxJournalError,
  receiveTextInstanceInput } from './text-instance-inbox-journal.ts';
import type { InboxAuthority, InboxCommitResult, InboxDisposition, InboxDispositionResult, InboxIdentity,
  InboxRecovery, InboxScope } from './text-instance-inbox-journal.ts';
import { inboxAuthority, inboxId, inboxIdentity, inboxKey, inboxRecord, inboxTime } from './text-instance-inbox-journal-format.ts';
import { systemWall } from './passive-time.ts';
import { inboxQuoteNativeId, previewInboxQuote } from './text-instance-inbox-quote.ts';
import type { InboxQuoteCommands, InboxQuotePreview, InboxQuoteSelection, InboxQuoteWithdrawal } from './text-instance-inbox-quote.ts';
import { captureInboxQuoteClaim, projectInboxQuoteClaimRead, unverifiableInboxQuoteClaim } from './inbox-quote-claim.ts';
import type { InboxQuoteClaimInput, InboxQuoteClaimReason, InboxQuoteClaimResult } from './inbox-quote-claim.ts';
import type { InboxRangeObservation } from './text-instance-inbox-journal.ts';

export type TextInstanceInboxConfig = Readonly<{ mode: 'create' | 'open'; directory: string; journalId: string; ttlMs: number }>;
export type TextInstanceInbox = Readonly<{
  received(): readonly ChatReceivedMetadata[];
  save(reference: ChatInputReference): InboxCommitResult;
  inspect(): InboxRecovery;
  previewQuote(input: InboxQuoteSelection): InboxQuotePreview;
  /** Exact quotation at this native read only; no fact support, publication or durable receipt. */
  evaluateQuoteClaim(input: InboxQuoteClaimInput): InboxQuoteClaimResult;
  withdrawQuote(input: InboxQuoteWithdrawal): void;
  dispose(identity: InboxIdentity, disposition: InboxDisposition): InboxDispositionResult;
}>;

const UUID = '[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}';
const PROVENANCE = new RegExp(`^(?:inbox:${UUID}:${UUID}|live:${UUID}:${UUID}:${UUID})$`);
const EPOCH = new RegExp(`^${UUID}$`);
const SOURCE_ROOT = dirname(dirname(fileURLToPath(import.meta.url)));
const EXPECTED = new Set(['INVALID_INPUT', 'BINDING_MISMATCH', 'NOT_FOUND', 'TERMINAL_CONFLICT',
  'NOT_EXPIRED', 'EXPIRED', 'CAPACITY', 'IDEMPOTENCY_CONFLICT']);
const selectionWindows = new WeakMap<LiveChoiceInboxSelection, { service: ChatHttpInboxService; scope: InboxScope;
  senderId: string; channelId: string; current(): boolean }>();
/** The terminal check is issued by the original selection, and performs no journal I/O. */
export function inboxSelectionTimeCheck(selection: LiveChoiceInboxSelection, service: unknown, binding: LiveBinding) {
  const pin = selectionWindows.get(selection), run = binding.run;
  return pin && pin.service === service && pin.scope.scopeId === run.id && pin.scope.generation === run.generation
    && pin.scope.consentRevision === run.consentRevision && pin.senderId === binding.senderId && pin.channelId === binding.channelId ? pin.current : null;
}

function refuse(code: 'INVALID_INPUT' | 'BINDING_MISMATCH' | 'AUTHORITY_DENIED' | 'NOT_FOUND' | 'FENCED' | 'CLOSED'): never {
  throw new TextInstanceInboxJournalError(code);
}

export function parseTextInstanceInboxConfig(value: unknown): TextInstanceInboxConfig {
  const config = inboxRecord(value, ['mode', 'directory', 'journalId', 'ttlMs']);
  if ((config.mode !== 'create' && config.mode !== 'open') || typeof config.directory !== 'string'
    || config.directory.length > 4096 || config.directory.includes('\0') || !isAbsolute(config.directory)
    || /^[/\\]{2}/.test(config.directory) || typeof config.ttlMs !== 'number' || !Number.isSafeInteger(config.ttlMs)
    || config.ttlMs < 1 || config.ttlMs > TEXT_INSTANCE_INBOX_LIMITS.lifetimeMs) refuse('INVALID_INPUT');
  const absolute = resolve(config.directory), real = realpathSync(absolute), stat = lstatSync(absolute);
  const within = relative(SOURCE_ROOT, real), same = process.platform === 'win32'
    ? absolute.toLowerCase() === real.toLowerCase() : absolute === real;
  if (!same || !stat.isDirectory() || stat.isSymbolicLink() || real.split(/[/\\]/).some(part => /^onedrive(?:\s|$)/i.test(part))
    || within === '' || (!within.startsWith(`..${sep}`) && within !== '..' && !isAbsolute(within))
    || (process.platform !== 'win32' && ((stat.mode & 0o077) !== 0 || stat.uid !== process.geteuid?.()))) refuse('INVALID_INPUT');
  return Object.freeze({ mode: config.mode, directory: real, journalId: inboxId(config.journalId), ttlMs: config.ttlMs });
}

export function createTextInstanceInboxBridge(options: Readonly<{
  config: TextInstanceInboxConfig; service: ChatHttpInboxService; scope: InboxScope;
  senderId: string; channelId: string; takeInput: boolean; readCurrent(): InboxAuthority; onFence(): void;
  quoteSpeakerId: string; quoteCommands: InboxQuoteCommands;
}>) {
  // Pin this primitive before journal construction can enter readCurrent. Only the new
  // bound evaluator uses it; caller data and later method replacements cannot supply a witness.
  const verifyQuoteClaim = TextInstanceInboxJournal.prototype.verifyCommittedUtf8Range;
  const { config, service, scope } = options;
  let closed = false, fenced = false;
  const checkState = (): void => {
    if (closed) refuse('CLOSED');
    if (fenced) refuse('FENCED');
  };
  let lastAuthority: InboxAuthority | null = null;
  type ClaimRead = { verifyCalls: number; gateCalls: number; invalidated: boolean;
    authority: InboxAuthority | null; selection: InboxQuoteSelection | null; status: InboxRangeObservation | null };
  let claimRead: ClaimRead | null = null;
  const gate = (): InboxAuthority => {
    checkState();
    const capture = claimRead;
    if (capture && (capture.invalidated || capture.verifyCalls !== 1 || ++capture.gateCalls !== 1)) {
      capture.invalidated = true; throw new TextInstanceInboxJournalError('REENTRANT');
    }
    const authority = inboxAuthority(options.readCurrent());
    if (capture) {
      checkState();
      if (claimRead !== capture || capture.invalidated) throw new TextInstanceInboxJournalError('REENTRANT');
      capture.authority = authority;
    }
    return lastAuthority = authority;
  };
  const journal = TextInstanceInboxJournal[config.mode]({ instanceDirectory: config.directory,
    journalId: config.journalId, scope, readCurrent: gate });
  const fence = (): void => { fenced = true; options.onFence(); };
  const operation = <T>(perform: () => T): T => {
    try { checkState(); return perform(); }
    catch (error) {
      if (error instanceof ChatHttpServiceError && error.code === 'INVALID_INPUT') refuse('INVALID_INPUT');
      if (error instanceof TextInstanceInboxJournalError) {
        if (!EXPECTED.has(error.code)) fence();
        throw error;
      }
      fence(); refuse('FENCED');
    }
  };
  const identityOf = (value: unknown): InboxIdentity => {
    const identity = inboxIdentity(value);
    if (JSON.stringify(identity.scope) !== JSON.stringify(scope) || identity.source.senderId !== options.senderId
      || identity.source.channelId !== options.channelId || !PROVENANCE.test(identity.source.sessionRef)
      || !EPOCH.test(identity.source.serverEpoch)) refuse('BINDING_MISMATCH');
    return identity;
  };
  const quoteIdentityOf = (value: unknown): InboxIdentity => {
    const identity = identityOf(value);
    if (identity.source.senderId !== options.quoteSpeakerId) refuse('BINDING_MISMATCH');
    return identity;
  };
  const recover = (): InboxRecovery => {
    const recovery = journal.recover();
    for (const record of recovery.records) identityOf(record.receipt.identity);
    return recovery;
  };
  const previewQuote = (input: InboxQuoteSelection, capture: ClaimRead | null = null): InboxQuotePreview => {
    checkState();
    return previewInboxQuote(input, selection => operation(() => {
      const identity = quoteIdentityOf(selection.identity);
      if (capture) {
        if (claimRead !== capture || capture.invalidated || ++capture.verifyCalls !== 1)
          throw new TextInstanceInboxJournalError('REENTRANT');
        capture.selection = Object.freeze({ ...selection, identity });
      }
      const status: InboxRangeObservation = capture ? Reflect.apply(verifyQuoteClaim, journal, [identity, selection.original, selection.range, selection.exactText])
        : journal.verifyCommittedUtf8Range(identity, selection.original, selection.range, selection.exactText);
      if (capture) capture.status = status;
      return status;
    }), options.quoteCommands);
  };
  const claimFailure = (error: unknown): InboxQuoteClaimReason => error instanceof TextInstanceInboxJournalError
    && (error.code === 'CLOSED' || error.code === 'FENCED' || error.code === 'REENTRANT') ? error.code : 'READ_FAILED';
  const facade: TextInstanceInbox = Object.freeze({
    received: () => operation(() => { recover(); return service.owner.receivedInputs(); }),
    save: reference => operation(() => {
      recover();
      const received = service.owner.transferInput(reference);
      if (received === null) refuse('NOT_FOUND');
      const ref = received.reference;
      const sessionRef = ref.transport === 'inbox' ? `inbox:${ref.sessionRef}:${ref.messageId}`
        : `live:${ref.sessionRef}:${ref.roomEpoch}:${ref.messageId}`;
      const input = receiveTextInstanceInput({ scope, source: { senderId: received.sender.id, channelId: received.channel.id,
        serverEpoch: ref.serverEpoch, sessionRef }, clientMessageId: ref.clientMessageId, text: received.text,
        receivedAt: received.acceptedAt, expiresAt: received.acceptedAt + config.ttlMs });
      return journal.commit(input);
    }),
    inspect: () => operation(recover),
    previewQuote: input => previewQuote(input),
    evaluateQuoteClaim(input) {
      // A nested request invalidates this observation even if its caller catches the refusal.
      const previous = claimRead;
      if (previous) previous.invalidated = true;
      const captured = captureInboxQuoteClaim(input), binding = captured.binding;
      if (previous) return unverifiableInboxQuoteClaim(binding, 'REENTRANT');
      try { checkState(); } catch (error) { return unverifiableInboxQuoteClaim(binding, claimFailure(error)); }
      if (captured.reason !== null) return unverifiableInboxQuoteClaim(binding, captured.reason);
      const capture: ClaimRead = { verifyCalls: 0, gateCalls: 0, invalidated: false, authority: null, selection: null, status: null };
      claimRead = capture;
      try {
        const preview = previewQuote(captured.selection, capture);
        checkState();
        if (capture.invalidated || capture.verifyCalls !== 1 || capture.gateCalls !== 1 || capture.authority === null
          || capture.selection === null || capture.status === null || preview.status !== capture.status)
          return unverifiableInboxQuoteClaim(binding, 'NATIVE_READ_UNCONFIRMED');
        return projectInboxQuoteClaimRead(binding, capture.selection, capture.authority, capture.status);
      } catch (error) {
        return unverifiableInboxQuoteClaim(binding, capture.invalidated ? 'REENTRANT' : claimFailure(error));
      } finally { claimRead = null; }
    },
    withdrawQuote(input) {
      checkState();
      const data = inboxRecord(input, ['identity', 'original', 'range', 'sourceRef']);
      const key = inboxKey(quoteIdentityOf(data.identity));
      const original = inboxRecord(data.original, ['journalId', 'key', 'commitSequence']);
      if (original.journalId !== config.journalId || original.key !== key) refuse('BINDING_MISMATCH');
      const span = inboxRecord(data.range, ['unit', 'startInclusive', 'endExclusive']);
      const commitSequence = inboxTime(original.commitSequence);
      const startInclusive = inboxTime(span.startInclusive), endExclusive = inboxTime(span.endExclusive);
      if (commitSequence < 1 || span.unit !== 'UTF8_BYTES' || endExclusive <= startInclusive
        || endExclusive > TEXT_INSTANCE_INBOX_LIMITS.textBytes) refuse('INVALID_INPUT');
      const nativeId = inboxQuoteNativeId({ journalId: config.journalId, key, commitSequence },
        { unit: 'UTF8_BYTES', startInclusive, endExclusive });
      const source = inboxRecord(data.sourceRef, ['id', 'revision']);
      options.quoteCommands.revoke({ nativeId, sourceRef: { id: inboxId(source.id), revision: inboxTime(source.revision) } });
    },
    dispose: (identity, disposition) => operation(() => journal.dispose(identityOf(identity), disposition)),
  });
  return Object.freeze({
    facade,
    selection(value: InboxIdentity): LiveChoiceInboxSelection {
      const identity = identityOf(value);
      let disposition: InboxDisposition | null = null;
      let from = 0, until = 0;
      const current = (): boolean => operation(() => {
        until = 0;
        if (!options.takeInput) return false;
        const receipt = journal.lookup(identity);
        if (receipt === null || !lastAuthority || systemWall() >= receipt.expiresAt) return false;
        from = Math.max(receipt.committedAt, lastAuthority.now); until = Math.min(receipt.expiresAt, lastAuthority.expiresAt);
        return disposition === null ? receipt.state === 'COMMITTED'
          : receipt.state === 'CONSUMED' && receipt.disposition?.operationId === disposition.operationId;
      });
      const selection = Object.freeze({
        validateCurrent(): boolean { try { return current(); } catch { return false; } },
        takeInput: () => operation(() => {
          if (disposition !== null || !current()) refuse('AUTHORITY_DENIED');
          const entry = recover().records.find(record => record.receipt.key === inboxKey(identity));
          if (!entry?.input) refuse('NOT_FOUND');
          const taken = Object.freeze({ kind: 'CONSUMED' as const, operationId: randomUUID() });
          const result = journal.dispose(identity, taken);
          if (result.result !== 'DISPOSED' || result.receipt.state !== 'CONSUMED') { fence(); refuse('FENCED'); }
          disposition = taken;
          return Object.freeze({ kind: 'DURABLE_INBOX_INPUT' as const, journalId: config.journalId, input: entry.input });
        }),
      });
      selectionWindows.set(selection, { service, scope, senderId: options.senderId, channelId: options.channelId, current() {
        const now = systemWall(); return !closed && !fenced && now >= from && now < until;
      } });
      return selection;
    },
    close(): void { if (closed) return; closed = true; journal.close(); },
  });
}
