import { isAbsolute, resolve } from 'node:path';
import { isProxy } from 'node:util/types';
import { AnchoredSelectedTextControlError } from './anchored-selected-text-control.ts';
import type { Receipt, SourceRef } from './contracts.ts';
import { inboxFail, inboxId, inboxIdentity, inboxRecord, inboxTime, TextInstanceInboxJournalError } from './text-instance-inbox-journal-format.ts';
import type { InboxErrorCode } from './text-instance-inbox-journal-format.ts';
import { inboxQuoteNativeId } from './text-instance-inbox-quote.ts';
import type { InboxQuotePreview, InboxQuoteSelection, InboxQuoteWithdrawal } from './text-instance-inbox-quote.ts';
import type { TextInstance } from './text-instance-launcher.ts';
import type { TextInstanceOperator, TextInstanceOperatorLaunchConfig } from './text-instance-operator.ts';

/** A quotation replacement reopens text and voice declarations, never image capabilities. */
export type InboxQuoteReplacementConfig = Omit<TextInstanceOperatorLaunchConfig, 'image'> & { image?: never };

type Matched = Extract<InboxQuotePreview, { status: 'MATCH_AT_THIS_READ' }>;
type Admitted = Extract<ReturnType<Matched['admit']>, { status: 'ADMITTED_AFTER_MATCH_AT_READ' }>;
type Outcome = 'NOT_ATTEMPTED' | 'IN_FLIGHT' | 'CONFIRMED' | 'REFUSED' | 'UNKNOWN';
type NoWitness = Exclude<InboxQuotePreview['status'], 'MATCH_AT_THIS_READ'>;
type Reason = NoWitness | 'SAME_INBOX_SOURCE' | 'OPEN_FAILED' | 'PREVIEW_FAILED' | 'REOPEN_FAILED' | 'OPERATOR_CLOSED' |
  'NOT_ALLOWED' | 'SOURCE_CHANGED' | InboxErrorCode | 'OUTCOME_UNKNOWN';
export type InboxQuoteReplacementState = Readonly<{
  next: 'WITHDRAW_OLD' | 'REOPEN_AND_ADMIT_NEW' | 'WAIT_FOR_REOPEN' | 'APPROVE_NEW' | 'NONE'; reason: Reason | null;
  withdrawal: Outcome; admission: Outcome; approval: Outcome;
  oldSource: Readonly<SourceRef>; newSource: Readonly<SourceRef> | null; publication: Readonly<Receipt> | null;
}>;
export type InboxQuoteReplacement = Readonly<{
  snapshot(): InboxQuoteReplacementState;
  withdrawOld(): InboxQuoteReplacementState;
  admitNew(): Promise<InboxQuoteReplacementState>;
  approveNew(): InboxQuoteReplacementState;
  close(): Promise<void>;
}>;

function address(data: Record<string, unknown>) {
  const original = inboxRecord(data.original, ['journalId', 'key', 'commitSequence']);
  const span = inboxRecord(data.range, ['unit', 'startInclusive', 'endExclusive']);
  if (span.unit !== 'UTF8_BYTES') inboxFail('INVALID_INPUT');
  return { identity: inboxIdentity(data.identity), original: Object.freeze({ journalId: inboxId(original.journalId),
    key: inboxId(original.key), commitSequence: inboxTime(original.commitSequence) }),
  range: Object.freeze({ unit: 'UTF8_BYTES' as const, startInclusive: inboxTime(span.startInclusive), endExclusive: inboxTime(span.endExclusive) }) };
}

function invalidRecipe(): never { throw new TypeError('ORIGINAL_OPEN_CONFIG_REQUIRED'); }
// Copy data descriptors, never values obtained through a getter, spread, iterable or proxy trap. Preserve all
// field names for native validation. Only the memory capability and the two opaque key buffers pass by identity.
function pinRecipe(value: unknown, path = '', depth = 0): unknown {
  if (typeof value === 'function' || isProxy(value)) invalidRecipe();
  if (value === null || typeof value !== 'object') return value;
  if (path === '/memory' || path === '/vault/keys/storageDEK' || path === '/vault/keys/ingressKey') return value;
  if (path === '' && Object.hasOwn(value, 'image')) invalidRecipe();
  if (depth > 6) invalidRecipe();
  const proto = Object.getPrototypeOf(value), keys = Reflect.ownKeys(value), array = Array.isArray(value);
  if (keys.length > 32 || (array ? proto !== Array.prototype : proto !== Object.prototype && proto !== null)) invalidRecipe();
  const data = (key: string) => {
    const d = Object.getOwnPropertyDescriptor(value, key);
    if (!d?.enumerable || !Object.hasOwn(d, 'value')) invalidRecipe();
    return pinRecipe(d.value, `${path}/${key}`, depth + 1);
  };
  if (array) {
    const limit = path === '/choice/refs' ? 4 : path === '/hostVoiceCollection/entries' ? 16 : 0;
    if (limit === 0 || value.length > limit || keys.length !== value.length + 1) invalidRecipe();
    return Object.freeze(Array.from({ length: value.length }, (_, i) => data(String(i))));
  }
  const copy: Record<string, unknown> = Object.create(null);
  for (const key of keys) { if (typeof key !== 'string' || key.includes('/')) invalidRecipe(); copy[key] = data(key); }
  return Object.freeze(copy);
}

// Pin both runs to the same existing native host. Never normalize an invalid path/config into an accepted one.
function originalOpener(operator: TextInstanceOperator, config: InboxQuoteReplacementConfig) {
  const fixed = pinRecipe(config) as InboxQuoteReplacementConfig;
  if (fixed?.mode !== 'open' || !fixed.scope?.scopeId || fixed.inbox?.mode !== 'open' ||
    ![fixed.authority?.directory, fixed.vault?.directory, fixed.inbox.directory].every(p => typeof p === 'string' && isAbsolute(p) && resolve(p) === p)) invalidRecipe();
  const launch = operator.launch.bind(operator); return () => launch(fixed);
}

// These native checks precede their respective writes. Other exceptions may follow a successful commit,
// even SOURCE_CHANGED inside admission, or a fence after store access. Never infer the effect from recall.
function refusal(error: unknown, withdrawing: boolean): Reason | null {
  if (error instanceof AnchoredSelectedTextControlError && error.code === 'NOT_ALLOWED') return error.code;
  if (withdrawing && error instanceof AnchoredSelectedTextControlError &&
    (error.code === 'SOURCE_CHANGED' || error.code === 'INVALID_INPUT')) return error.code;
  // #113 verifies the inbox witness before dispatch. A vault write exception is normalized by the selected-text
  // control; it cannot emerge from that control as a journal read error. Never classify an ambiguous commit.
  if (error instanceof TextInstanceInboxJournalError && error.code !== 'COMMIT_UNKNOWN') return error.code;
  return null;
}

/** Exclusive local operation on an existing, closed instance. Opens a native run; preparation writes no quotation.
 * Image capabilities are not carried by this operation; even an own image: undefined is refused.
 * Call close() in finally. Status describes commands in this operation, not every publication in the vault. */
export async function prepareInboxQuoteReplacement(operator: TextInstanceOperator, config: InboxQuoteReplacementConfig,
  oldLocator: InboxQuoteWithdrawal, newSelection: InboxQuoteSelection): Promise<InboxQuoteReplacement> {
  const old = inboxRecord(oldLocator, ['identity', 'original', 'range', 'sourceRef']), ref = inboxRecord(old.sourceRef, ['id', 'revision']);
  const oldSource = Object.freeze({ id: inboxId(ref.id), revision: inboxTime(ref.revision) });
  const locator = Object.freeze({ ...address(old), sourceRef: oldSource });
  const selected = inboxRecord(newSelection, ['identity', 'original', 'range', 'exactText']);
  if (typeof selected.exactText !== 'string') inboxFail('INVALID_INPUT');
  const candidate = Object.freeze({ ...address(selected), exactText: selected.exactText });
  const open = originalOpener(operator, config);
  let state: InboxQuoteReplacementState = Object.freeze({ next: 'NONE', reason: null, withdrawal: 'NOT_ATTEMPTED',
    admission: 'NOT_ATTEMPTED', approval: 'NOT_ATTEMPTED', oldSource, newSource: null, publication: null });
  const set = (part: Partial<InboxQuoteReplacementState>) => state = Object.freeze({ ...state, ...part });
  let host: TextInstance | undefined, admission: Admitted | undefined, pending: Promise<InboxQuoteReplacementState> | undefined, closed = false;
  const preview = (): Matched | null => {
    try {
      const seen = host!.inbox!.previewQuote(candidate);
      if (seen.status === 'MATCH_AT_THIS_READ') return seen;
      set({ next: 'NONE', reason: seen.status });
    } catch (error) { set({ next: 'NONE', reason: error instanceof TextInstanceInboxJournalError ? error.code : 'PREVIEW_FAILED' }); }
    return null;
  };
  const failed = (key: 'withdrawal' | 'admission' | 'approval', error: unknown) => {
    const reason = refusal(error, key === 'withdrawal');
    return set({ [key]: reason ? 'REFUSED' : 'UNKNOWN', next: 'NONE', reason: reason ?? 'OUTCOME_UNKNOWN' });
  };
  try { host = await open(); } catch { set({ reason: 'OPEN_FAILED' }); }
  if (host && preview()) {
    if (inboxQuoteNativeId(locator.original, locator.range) === inboxQuoteNativeId(candidate.original, candidate.range)) set({ reason: 'SAME_INBOX_SOURCE' });
    else set({ next: 'WITHDRAW_OLD' });
  }

  const reopenAndAdmit = async (): Promise<InboxQuoteReplacementState> => {
    try {
      await host!.close();
      if (closed) return state;
      host = await open();
    } catch { return closed ? state : set({ next: 'NONE', reason: 'REOPEN_FAILED' }); }
    if (closed) { await host.close(); return state; }
    const seen = preview();
    if (!seen || closed) return state;
    set({ next: 'NONE', admission: 'IN_FLIGHT' });
    try {
      const result = seen.admit();
      if (result.status !== 'ADMITTED_AFTER_MATCH_AT_READ') return set({ admission: 'REFUSED', reason: result.status });
      admission = result;
      return set({ admission: 'CONFIRMED', newSource: result.sourceRef, next: closed ? 'NONE' : 'APPROVE_NEW' });
    } catch (error) { return failed('admission', error); }
  };
  return Object.freeze({
    snapshot: () => state,
    withdrawOld() {
      if (arguments.length !== 0) inboxFail('INVALID_INPUT');
      if (state.next !== 'WITHDRAW_OLD') return state;
      set({ next: 'NONE' });
      if (!preview() || closed) return state;
      set({ withdrawal: 'IN_FLIGHT' });
      try { host!.inbox!.withdrawQuote(locator); }
      catch (error) { return failed('withdrawal', error); }
      return set({ withdrawal: 'CONFIRMED', next: closed ? 'NONE' : 'REOPEN_AND_ADMIT_NEW' });
    },
    async admitNew() {
      if (arguments.length !== 0) inboxFail('INVALID_INPUT');
      if (pending && (state.next === 'WAIT_FOR_REOPEN' || state.admission === 'IN_FLIGHT')) return pending;
      if (state.next !== 'REOPEN_AND_ADMIT_NEW') return state;
      set({ next: 'WAIT_FOR_REOPEN' });
      pending = reopenAndAdmit();
      return pending;
    },
    approveNew() {
      if (arguments.length !== 0) inboxFail('INVALID_INPUT');
      if (state.next !== 'APPROVE_NEW') return state;
      set({ next: 'NONE', approval: 'IN_FLIGHT' });
      try {
        const result = admission!.approveQuote();
        return result.status === 'APPROVED_AFTER_MATCH_AT_READ' ? set({ approval: 'CONFIRMED', publication: result.receipt }) :
          set({ approval: 'REFUSED', reason: result.status });
      } catch (error) { return failed('approval', error); }
    },
    async close() {
      if (!closed) { closed = true; set({ next: 'NONE', reason: state.reason ?? (state.approval === 'CONFIRMED' ? null : 'OPERATOR_CLOSED') }); }
      try { await pending; } finally { await host?.close(); }
    },
  });
}
