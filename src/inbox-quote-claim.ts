import { inboxFail, inboxHash, inboxIdentity, inboxRecord, TEXT_INSTANCE_INBOX_LIMITS } from './text-instance-inbox-journal-format.ts';
import type { InboxAuthority, InboxCommitRef, InboxIdentity, InboxRangeObservation, InboxScope, InboxUtf8Range } from './text-instance-inbox-journal.ts';
import type { InboxQuoteSelection } from './text-instance-inbox-quote.ts';

export type InboxQuoteClaimInput = Readonly<{
  claimId: string; claimTextSha256: string; queryId: string; selection: InboxQuoteSelection;
}>;
export type InboxQuoteClaimBinding = Readonly<Pick<InboxQuoteClaimInput, 'claimId' | 'claimTextSha256' | 'queryId'>>;
export type InboxQuoteClaimObservation = Readonly<{
  /** Permission sampled for this read, not completion time or the source text's TTL. */
  readGate: Readonly<{ scope: InboxScope; gateAt: number; authorityExpiresAt: number }>;
  /** Requested locator; ORIGIN_MISMATCH does not establish this as an actual commit. */
  identity: InboxIdentity; original: InboxCommitRef; range: InboxUtf8Range;
  claimTextSha256: string; nativeStatus: InboxRangeObservation;
}>;
export type InboxQuoteClaimReason = InboxRangeObservation | 'CLAIM_TEXT_SHA256_MISMATCH' | 'INVALID_SELECTION'
  | 'NATIVE_READ_UNCONFIRMED' | 'READ_FAILED' | 'REENTRANT' | 'FENCED' | 'CLOSED';
export type InboxQuoteClaimResult = InboxQuoteClaimBinding & Readonly<{
  semantics: 'EXACT_INBOX_QUOTE_AT_READ_NOT_WORLD_TRUTH';
  result: 'QUOTE_MATCH' | 'QUOTE_CONFLICT' | 'UNVERIFIABLE'; reason: InboxQuoteClaimReason;
  observation: InboxQuoteClaimObservation | null;
}>;
type PreparationFailure = 'INVALID_SELECTION' | 'CLAIM_TEXT_SHA256_MISMATCH' | 'NO_WITNESS:INVALID_TEXT';
export type CapturedInboxQuoteClaim = Readonly<{ binding: InboxQuoteClaimBinding }> & (
  Readonly<{ selection: InboxQuoteSelection; reason: null }>
  | Readonly<{ selection: null; reason: PreparationFailure }>);

function label(value: unknown): string {
  // Match the existing query-bound cognitive contracts: preserve transparent Unicode labels.
  if (typeof value !== 'string' || !value.trim() || value.includes('\0') || Buffer.byteLength(value, 'utf8') > 256
    || Buffer.from(value, 'utf8').toString('utf8') !== value) inboxFail('INVALID_INPUT');
  return value;
}

/** Pure capture before the native gate can call external code. IDs are correlation, not authority.
 * The trusted consumer must compare its frozen exact-quote claim ID/hash and query with the result.
 * A digest of an evidence quote cannot support a different paraphrase or a world-fact claim. */
export function captureInboxQuoteClaim(value: unknown): CapturedInboxQuoteClaim {
  const data = inboxRecord(value, ['claimId', 'claimTextSha256', 'queryId', 'selection']);
  const claimId = label(data.claimId), queryId = label(data.queryId), claimTextSha256 = data.claimTextSha256;
  if (typeof claimTextSha256 !== 'string' || !/^[a-f0-9]{64}$/.test(claimTextSha256)) inboxFail('INVALID_INPUT');
  const binding: InboxQuoteClaimBinding = Object.freeze({ claimId, claimTextSha256, queryId });
  const invalid = (reason: PreparationFailure): CapturedInboxQuoteClaim => Object.freeze({ binding, selection: null, reason });
  try {
    const selected = inboxRecord(data.selection, ['identity', 'original', 'range', 'exactText']);
    const identity = inboxIdentity(selected.identity);
    const original = inboxRecord(selected.original, ['journalId', 'key', 'commitSequence']);
    const range = inboxRecord(selected.range, ['unit', 'startInclusive', 'endExclusive']);
    if (typeof original.journalId !== 'string' || typeof original.key !== 'string' || typeof original.commitSequence !== 'number'
      || Buffer.byteLength(original.journalId, 'utf8') > TEXT_INSTANCE_INBOX_LIMITS.idBytes
      || Buffer.byteLength(original.key, 'utf8') > TEXT_INSTANCE_INBOX_LIMITS.idBytes
      || range.unit !== 'UTF8_BYTES' || typeof range.startInclusive !== 'number' || typeof range.endExclusive !== 'number')
      return invalid('INVALID_SELECTION');
    const exactText = selected.exactText;
    if (typeof exactText !== 'string' || exactText.length > TEXT_INSTANCE_INBOX_LIMITS.textUnits
      || Buffer.byteLength(exactText, 'utf8') > TEXT_INSTANCE_INBOX_LIMITS.textBytes
      || Buffer.from(exactText, 'utf8').toString('utf8') !== exactText) return invalid('NO_WITNESS:INVALID_TEXT');
    if (inboxHash(exactText) !== claimTextSha256) return invalid('CLAIM_TEXT_SHA256_MISMATCH');
    const selection: InboxQuoteSelection = Object.freeze({ identity,
      original: Object.freeze({ journalId: original.journalId, key: original.key, commitSequence: original.commitSequence }),
      range: Object.freeze({ unit: 'UTF8_BYTES', startInclusive: range.startInclusive, endExclusive: range.endExclusive }), exactText });
    return Object.freeze({ binding, selection, reason: null });
  } catch { return invalid('INVALID_SELECTION'); }
}

export function unverifiableInboxQuoteClaim(binding: InboxQuoteClaimBinding, reason: InboxQuoteClaimReason): InboxQuoteClaimResult {
  return Object.freeze({ ...binding, semantics: 'EXACT_INBOX_QUOTE_AT_READ_NOT_WORLD_TRUTH',
    result: 'UNVERIFIABLE', reason, observation: null });
}

/** Pure projection for the trusted bridge's completed native read. This helper does not authenticate
 * caller-supplied observations and is not an evaluator or a registration/receipt API. */
export function projectInboxQuoteClaimRead(binding: InboxQuoteClaimBinding, selection: InboxQuoteSelection,
  authority: InboxAuthority, nativeStatus: InboxRangeObservation): InboxQuoteClaimResult {
  const result = nativeStatus === 'MATCH_AT_THIS_READ' ? 'QUOTE_MATCH'
    : nativeStatus === 'NO_WITNESS:BYTES_DIFFER' ? 'QUOTE_CONFLICT' : 'UNVERIFIABLE';
  const observation: InboxQuoteClaimObservation = Object.freeze({
    readGate: Object.freeze({ scope: authority.scope, gateAt: authority.now, authorityExpiresAt: authority.expiresAt }),
    identity: selection.identity, original: selection.original, range: selection.range,
    claimTextSha256: binding.claimTextSha256, nativeStatus });
  return Object.freeze({ ...binding, semantics: 'EXACT_INBOX_QUOTE_AT_READ_NOT_WORLD_TRUTH', result,
    reason: nativeStatus, observation });
}
