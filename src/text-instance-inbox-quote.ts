import type { AnchoredSelectedTextControl } from './anchored-selected-text-control.ts';
import type { Receipt, SourceRef } from './contracts.ts';
import { inboxFail, inboxHash, inboxIdentity, inboxRecord } from './text-instance-inbox-journal-format.ts';
import type { InboxCommitRef, InboxIdentity, InboxRangeObservation, InboxUtf8Range } from './text-instance-inbox-journal.ts';

export type InboxQuoteSelection = Readonly<{
  identity: InboxIdentity; original: InboxCommitRef; range: InboxUtf8Range; exactText: string;
}>;
export type InboxQuoteWithdrawal = Omit<InboxQuoteSelection, 'exactText'> & Readonly<{ sourceRef: Readonly<SourceRef> }>;
type NoWitness = Readonly<{ status: Exclude<InboxRangeObservation, 'MATCH_AT_THIS_READ'> }>;
type Approval = NoWitness | Readonly<{ status: 'APPROVED_AFTER_MATCH_AT_READ'; receipt: Readonly<Receipt> }>;
type Admission = NoWitness | Readonly<{ status: 'ADMITTED_AFTER_MATCH_AT_READ'; sourceRef: Readonly<SourceRef>; approveQuote(): Approval }>;
export type InboxQuotePreview = NoWitness | Readonly<{ status: 'MATCH_AT_THIS_READ'; admit(): Admission }>;
export type InboxQuoteCommands = Readonly<{
  admit(input: Parameters<AnchoredSelectedTextControl['admitSelected']>[0]): Readonly<SourceRef>;
  approve(input: Parameters<AnchoredSelectedTextControl['approveQuote']>[0]): Readonly<Receipt>;
  revoke(input: Parameters<AnchoredSelectedTextControl['revokeSource']>[0]): void;
}>;

export function inboxQuoteNativeId(original: InboxCommitRef, range: InboxUtf8Range): string {
  return 'inbox-quote:v1:' + inboxHash(JSON.stringify([original.journalId, original.key, original.commitSequence,
    range.unit, range.startInclusive, range.endExclusive]));
}

export function previewInboxQuote(input: InboxQuoteSelection, verify: (selection: InboxQuoteSelection) => InboxRangeObservation,
  commands: InboxQuoteCommands): InboxQuotePreview {
  const data = inboxRecord(input, ['identity', 'original', 'range', 'exactText']);
  const identity = inboxIdentity(data.identity);
  const { journalId, key, commitSequence } = inboxRecord(data.original, ['journalId', 'key', 'commitSequence']);
  const { unit, startInclusive, endExclusive } = inboxRecord(data.range, ['unit', 'startInclusive', 'endExclusive']);
  if (typeof journalId !== 'string' || typeof key !== 'string' || typeof commitSequence !== 'number') return Object.freeze({ status: 'NO_WITNESS:ORIGIN_MISMATCH' });
  if (unit !== 'UTF8_BYTES' || typeof startInclusive !== 'number' || typeof endExclusive !== 'number') return Object.freeze({ status: 'NO_WITNESS:INVALID_RANGE' });
  if (typeof data.exactText !== 'string') return Object.freeze({ status: 'NO_WITNESS:INVALID_TEXT' });
  const selection: InboxQuoteSelection = Object.freeze({ identity, original: Object.freeze({ journalId, key, commitSequence }),
    range: Object.freeze({ unit, startInclusive, endExclusive }), exactText: data.exactText });
  const status = verify(selection);
  if (status !== 'MATCH_AT_THIS_READ') return Object.freeze({ status });
  return Object.freeze({ status, admit(): Admission {
    if (arguments.length !== 0) inboxFail('INVALID_INPUT');
    const current = verify(selection);
    if (current !== 'MATCH_AT_THIS_READ') return Object.freeze({ status: current });
    const nativeId = inboxQuoteNativeId(selection.original, selection.range), exactText = selection.exactText;
    const sourceRef = commands.admit({ nativeId, exactText });
    return Object.freeze({ status: 'ADMITTED_AFTER_MATCH_AT_READ', sourceRef, approveQuote(): Approval {
      if (arguments.length !== 0) inboxFail('INVALID_INPUT');
      const atApproval = verify(selection);
      if (atApproval !== 'MATCH_AT_THIS_READ') return Object.freeze({ status: atApproval });
      return Object.freeze({ status: 'APPROVED_AFTER_MATCH_AT_READ', receipt: commands.approve({ nativeId, sourceRef, exactText }) });
    } });
  } });
}
