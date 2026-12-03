import assert from 'node:assert/strict';
import { test } from 'node:test';
import type { TestContext } from 'node:test';
import { mkdtempSync, readFileSync, realpathSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import { createTextInstanceInboxBridge } from '../src/text-instance-inbox-bridge.ts';
import type { ChatHttpInboxService } from '../src/chat-http-service.ts';
import { TextInstanceInboxJournal, receiveTextInstanceInput, TEXT_INSTANCE_INBOX_FILE } from '../src/text-instance-inbox-journal.ts';
import type { InboxAuthority, InboxIdentity, InboxReceipt, InboxScope } from '../src/text-instance-inbox-journal.ts';
import { inboxHash } from '../src/text-instance-inbox-journal-format.ts';
import type { InboxQuoteClaimInput, InboxQuoteClaimResult } from '../src/inbox-quote-claim.ts';
import type { InboxQuoteSelection } from '../src/text-instance-inbox-quote.ts';

const scope: InboxScope = { tenantId: 'synthetic-tenant', subjectId: 'synthetic-subject', personaId: 'synthetic-persona',
  relationshipId: 'synthetic-relationship', scopeId: 'synthetic-scope', generation: 1, consentRevision: 1 };
const prefix = 'α🙂', exactText = '原件是蓝色', body = prefix + exactText + '\nsynthetic tail';
const journalId = 'synthetic-quote-claim-journal';
const semantics = 'EXACT_INBOX_QUOTE_AT_READ_NOT_WORLD_TRUTH';

function fixture(context: TestContext) {
  // The runner binds TEMP/TMP/TMPDIR outside source. Retain these synthetic files as evidence;
  // this fixture closes its own handles and never deletes earlier tests or attempts.
  const directory = mkdtempSync(join(realpathSync(tmpdir()), 'inbox-quote-claim-'));
  const state: { authority: InboxAuthority; reads: number; fences: number; onRead: (() => void) | null; afterRead: (() => void) | null } = {
    authority: { scope, now: 1_000, expiresAt: 10_000, read: true, write: true }, reads: 0, fences: 0, onRead: null, afterRead: null };
  const originalJournal = TextInstanceInboxJournal.create({ instanceDirectory: directory, journalId, scope,
    readCurrent: () => state.authority });
  let receipt: InboxReceipt;
  try {
    receipt = originalJournal.commit(receiveTextInstanceInput({ scope, source: { senderId: 'synthetic-sender',
      channelId: 'synthetic-channel', serverEpoch: '11111111-1111-1111-1111-111111111111',
      sessionRef: 'inbox:22222222-2222-2222-2222-222222222222:33333333-3333-3333-3333-333333333333' },
      clientMessageId: 'synthetic-message', text: body, receivedAt: 1_000, expiresAt: 2_000 })).receipt;
  } finally { originalJournal.close(); }
  const effects = { service: 0, admit: 0, approve: 0, revoke: 0 };
  // The service is unused by this route; every read below goes through the actual journal.
  const service = { owner: { receivedInputs() { effects.service++; throw new Error('UNEXPECTED_SERVICE'); },
    transferInput() { effects.service++; throw new Error('UNEXPECTED_SERVICE'); } } } as unknown as ChatHttpInboxService;
  // Install instrumentation after seeding and before the bridge pins the native primitive.
  const calls = watch(context, () => state.afterRead?.());
  const bridge = createTextInstanceInboxBridge({ config: { mode: 'open', directory, journalId, ttlMs: 1_000 },
    service, scope, senderId: 'synthetic-sender', channelId: 'synthetic-channel', quoteSpeakerId: 'synthetic-sender', takeInput: false,
    readCurrent() { state.reads++; state.onRead?.(); return state.authority; }, onFence() { state.fences++; },
    quoteCommands: {
      admit() { effects.admit++; throw new Error('UNEXPECTED_ADMIT'); },
      approve() { effects.approve++; throw new Error('UNEXPECTED_APPROVE'); },
      revoke() { effects.revoke++; throw new Error('UNEXPECTED_REVOKE'); },
    } });
  context.after(() => bridge.close());
  state.reads = 0;
  const selection: InboxQuoteSelection = { identity: receipt.identity,
    original: { journalId, key: receipt.key, commitSequence: receipt.commitSequence },
    range: { unit: 'UTF8_BYTES', startInclusive: Buffer.byteLength(prefix), endExclusive: Buffer.byteLength(prefix + exactText) }, exactText };
  const input: InboxQuoteClaimInput = { claimId: '原句 claim 甲', claimTextSha256: inboxHash(exactText), queryId: '当前 query 甲', selection };
  return { directory, state, effects, bridge, input, receipt, calls, bytes: () => readFileSync(join(directory, TEXT_INSTANCE_INBOX_FILE)) };
}

function watch(context: TestContext, afterRead: () => void) {
  const native = TextInstanceInboxJournal.prototype.verifyCommittedUtf8Range;
  const verify = context.mock.method(TextInstanceInboxJournal.prototype, 'verifyCommittedUtf8Range',
    function(this: TextInstanceInboxJournal, ...args: Parameters<typeof native>) {
      const result = native.apply(this, args); afterRead(); return result;
    });
  const commit = context.mock.method(TextInstanceInboxJournal.prototype, 'commit');
  const dispose = context.mock.method(TextInstanceInboxJournal.prototype, 'dispose');
  const lookup = context.mock.method(TextInstanceInboxJournal.prototype, 'lookup');
  const recover = context.mock.method(TextInstanceInboxJournal.prototype, 'recover');
  return { verify, reset() {
    for (const spy of [verify, commit, dispose, lookup, recover]) spy.mock.resetCalls();
  }, noOtherJournalCalls() {
    assert.deepEqual([commit.mock.callCount(), dispose.mock.callCount(), lookup.mock.callCount(), recover.mock.callCount()], [0, 0, 0, 0]);
  } };
}

function noEffects(lab: ReturnType<typeof fixture>) {
  assert.deepEqual(lab.effects, { service: 0, admit: 0, approve: 0, revoke: 0 });
}
function withoutObservation(result: InboxQuoteClaimResult, reason: InboxQuoteClaimResult['reason']) {
  assert.equal(result.semantics, semantics); assert.equal(result.result, 'UNVERIFIABLE');
  assert.equal(result.reason, reason); assert.equal(result.observation, null);
}

test('real bound facade reads the exact committed UTF-8 quote once and emits only a frozen at-read observation', context => {
  const lab = fixture(context), calls = lab.calls, before = lab.bytes();
  const result = lab.bridge.facade.evaluateQuoteClaim(lab.input);
  assert.deepEqual(result, { claimId: lab.input.claimId, claimTextSha256: lab.input.claimTextSha256, queryId: lab.input.queryId,
    semantics, result: 'QUOTE_MATCH', reason: 'MATCH_AT_THIS_READ', observation: {
      readGate: { scope, gateAt: 1_000, authorityExpiresAt: 10_000 }, identity: lab.receipt.identity,
      original: lab.input.selection.original, range: lab.input.selection.range,
      claimTextSha256: lab.input.claimTextSha256, nativeStatus: 'MATCH_AT_THIS_READ' } });
  assert.equal(calls.verify.mock.callCount(), 1); assert.equal(lab.state.reads, 1);
  calls.noOtherJournalCalls(); noEffects(lab); assert.deepEqual(lab.bytes(), before);
  const serialized = JSON.stringify(result);
  for (const forbidden of [exactText, body, 'exactText', 'admit', 'approve', 'receipt', 'probability', 'supported'])
    assert.equal(serialized.includes(forbidden), false);
  assert(Object.isFrozen(result)); assert(Object.isFrozen(result.observation)); assert(Object.isFrozen(result.observation!.readGate.scope));
  assert(Object.isFrozen(result.observation!.identity.source)); assert(Object.isFrozen(result.observation!.original));
  assert(Object.isFrozen(result.observation!.range)); assert.equal(Object.isFrozen(lab.input), false);
});

test('only actual BYTES_DIFFER is a quote conflict; the candidate hash is tied to the compared text', context => {
  const lab = fixture(context), calls = lab.calls, replacement = '原件是红色';
  const result = lab.bridge.facade.evaluateQuoteClaim({ ...lab.input, claimTextSha256: inboxHash(replacement),
    selection: { ...lab.input.selection, exactText: replacement } });
  assert.equal(result.result, 'QUOTE_CONFLICT'); assert.equal(result.reason, 'NO_WITNESS:BYTES_DIFFER');
  assert.equal(result.observation?.nativeStatus, 'NO_WITNESS:BYTES_DIFFER');
  assert.equal(result.observation?.claimTextSha256, inboxHash(replacement));
  assert.equal(calls.verify.mock.callCount(), 1); assert.equal(lab.state.reads, 1);
  calls.noOtherJournalCalls(); noEffects(lab);
});

test('each explicit call makes a fresh read; observations do not become a once ledger or a continuing permission', context => {
  const lab = fixture(context), calls = lab.calls, before = lab.bytes();
  const first = lab.bridge.facade.evaluateQuoteClaim(lab.input);
  lab.state.authority = { ...lab.state.authority, now: 1_001 };
  const second = lab.bridge.facade.evaluateQuoteClaim(lab.input);
  assert.equal(first.observation?.readGate.gateAt, 1_000); assert.equal(second.observation?.readGate.gateAt, 1_001);
  assert.equal(first.result, 'QUOTE_MATCH'); assert.equal(second.result, 'QUOTE_MATCH');
  assert.equal(calls.verify.mock.callCount(), 2); assert.equal(lab.state.reads, 2);
  calls.noOtherJournalCalls(); noEffects(lab); assert.deepEqual(lab.bytes(), before);
});

test('wrong original journal, commit sequence and key are actual no-witness reads, never quote conflicts', context => {
  const lab = fixture(context), calls = lab.calls, original = lab.input.selection.original;
  for (const pin of [{ ...original, journalId: 'other-journal' }, { ...original, commitSequence: original.commitSequence + 1 },
    { ...original, key: '0'.repeat(64) }]) {
    const result = lab.bridge.facade.evaluateQuoteClaim({ ...lab.input, selection: { ...lab.input.selection, original: pin } });
    assert.equal(result.result, 'UNVERIFIABLE'); assert.equal(result.reason, 'NO_WITNESS:ORIGIN_MISMATCH');
    assert.deepEqual(result.observation?.original, pin); assert.equal(result.observation?.nativeStatus, 'NO_WITNESS:ORIGIN_MISMATCH');
  }
  assert.equal(calls.verify.mock.callCount(), 3); assert.equal(lab.state.reads, 3); calls.noOtherJournalCalls(); noEffects(lab);
});

test('a mismatched scope or bound speaker/channel is rejected before journal admission', context => {
  const lab = fixture(context), calls = lab.calls, identity = lab.input.selection.identity;
  for (const replacement of [{ ...identity, scope: { ...identity.scope, generation: identity.scope.generation + 1 } },
    { ...identity, source: { ...identity.source, senderId: 'another-sender' } },
    { ...identity, source: { ...identity.source, channelId: 'another-channel' } }]) {
    withoutObservation(lab.bridge.facade.evaluateQuoteClaim({ ...lab.input,
      selection: { ...lab.input.selection, identity: replacement } }), 'READ_FAILED');
  }
  assert.equal(calls.verify.mock.callCount(), 0); assert.equal(lab.state.reads, 0);
  calls.noOtherJournalCalls(); noEffects(lab);
});

test('an elapsed source is unverifiable at the same successful read gate even while authority remains valid', context => {
  const lab = fixture(context), calls = lab.calls, before = lab.bytes();
  lab.state.authority = { ...lab.state.authority, now: lab.receipt.expiresAt };
  const result = lab.bridge.facade.evaluateQuoteClaim(lab.input);
  assert.equal(result.result, 'UNVERIFIABLE'); assert.equal(result.reason, 'NO_WITNESS:NOT_READABLE');
  assert.equal(result.observation?.readGate.gateAt, lab.receipt.expiresAt);
  assert.equal(result.observation?.readGate.authorityExpiresAt, 10_000);
  assert.equal(calls.verify.mock.callCount(), 1); assert.equal(lab.state.reads, 1);
  calls.noOtherJournalCalls(); noEffects(lab); assert.deepEqual(lab.bytes(), before);
});

for (const kind of ['CONSUMED', 'REVOKED'] as const) test(`a ${kind} original has no readable quote and evaluation performs no new disposition`, context => {
  const lab = fixture(context);
  lab.bridge.facade.dispose(lab.receipt.identity, { kind, operationId: 'synthetic-disposition' });
  lab.state.reads = 0; lab.calls.reset();
  const calls = lab.calls, before = lab.bytes(), result = lab.bridge.facade.evaluateQuoteClaim(lab.input);
  assert.equal(result.result, 'UNVERIFIABLE'); assert.equal(result.reason, 'NO_WITNESS:NOT_READABLE');
  assert.equal(result.observation?.nativeStatus, 'NO_WITNESS:NOT_READABLE');
  assert.equal(calls.verify.mock.callCount(), 1); assert.equal(lab.state.reads, 1);
  calls.noOtherJournalCalls(); noEffects(lab); assert.deepEqual(lab.bytes(), before);
});

test('native UTF-8 boundary and range refusals retain their own reasons and cannot establish quote conflict', context => {
  const lab = fixture(context), calls = lab.calls, range = lab.input.selection.range;
  for (const [replacement, reason] of [
    [{ ...range, startInclusive: 1 }, 'NO_WITNESS:SPLIT_UTF8'],
    [{ ...range, startInclusive: -1 }, 'NO_WITNESS:INVALID_RANGE'],
    [{ ...range, endExclusive: 99_999 }, 'NO_WITNESS:INVALID_RANGE'],
  ] as const) {
    const result = lab.bridge.facade.evaluateQuoteClaim({ ...lab.input, selection: { ...lab.input.selection, range: replacement } });
    assert.equal(result.result, 'UNVERIFIABLE'); assert.equal(result.reason, reason);
    assert.equal(result.observation?.nativeStatus, reason);
  }
  assert.equal(calls.verify.mock.callCount(), 3); assert.equal(lab.state.reads, 3); calls.noOtherJournalCalls(); noEffects(lab);
});

test('a valid claim with a different SHA or short-circuit selection never reuses the preceding successful gate', context => {
  const lab = fixture(context);
  assert.equal(lab.bridge.facade.evaluateQuoteClaim(lab.input).result, 'QUOTE_MATCH');
  lab.state.reads = 0; const calls = lab.calls; calls.reset();
  withoutObservation(lab.bridge.facade.evaluateQuoteClaim({ ...lab.input, claimTextSha256: inboxHash('a paraphrase') }),
    'CLAIM_TEXT_SHA256_MISMATCH');
  withoutObservation(lab.bridge.facade.evaluateQuoteClaim({ ...lab.input, selection: {
    ...lab.input.selection, range: { ...lab.input.selection.range, unit: 'CHARACTERS' } } } as unknown as InboxQuoteClaimInput), 'INVALID_SELECTION');
  withoutObservation(lab.bridge.facade.evaluateQuoteClaim({ ...lab.input, selection: {
    ...lab.input.selection, exactText: '\ud800' } }), 'NO_WITNESS:INVALID_TEXT');
  assert.equal(calls.verify.mock.callCount(), 0); assert.equal(lab.state.reads, 0); calls.noOtherJournalCalls(); noEffects(lab);
});

test('closed top-level data rejects callback/status injection, malformed IDs, proxies and getters before any I/O', context => {
  const lab = fixture(context), calls = lab.calls; let getters = 0, traps = 0;
  const getter = Object.defineProperty({ ...lab.input }, 'claimId', { get() { getters++; return lab.input.claimId; } });
  const proxy = new Proxy(lab.input, { ownKeys() { traps++; return Reflect.ownKeys(lab.input); } });
  for (const value of [getter, proxy, { ...lab.input, claimId: ' ' }, { ...lab.input, queryId: '甲'.repeat(86) },
    { ...lab.input, queryId: '\ud800' }, { ...lab.input, claimTextSha256: 'not-a-sha' },
    { ...lab.input, verify: () => 'MATCH_AT_THIS_READ' }, { ...lab.input, status: 'MATCH_AT_THIS_READ' },
    { ...lab.input, claimKind: 'paraphrase' }])
    assert.throws(() => lab.bridge.facade.evaluateQuoteClaim(value as InboxQuoteClaimInput), { code: 'INVALID_INPUT' });
  const selectedGetter = Object.defineProperty({ ...lab.input.selection }, 'exactText', { get() { getters++; return exactText; } });
  withoutObservation(lab.bridge.facade.evaluateQuoteClaim({ ...lab.input, selection: selectedGetter }), 'INVALID_SELECTION');
  assert.equal(getters, 0); assert.equal(traps, 0); assert.equal(calls.verify.mock.callCount(), 0); assert.equal(lab.state.reads, 0);
  calls.noOtherJournalCalls(); noEffects(lab);
});

test('native authority failure after success leaves no observation, leaks no error text and is not retried', context => {
  const lab = fixture(context);
  const first = lab.bridge.facade.evaluateQuoteClaim(lab.input); assert.equal(first.result, 'QUOTE_MATCH');
  lab.state.reads = 0; const calls = lab.calls; calls.reset();
  lab.state.onRead = () => { throw new Error('SYNTHETIC_PRIVATE_ERROR_TEXT'); };
  const failed = lab.bridge.facade.evaluateQuoteClaim(lab.input);
  withoutObservation(failed, 'READ_FAILED'); assert.equal(JSON.stringify(failed).includes('SYNTHETIC_PRIVATE'), false);
  assert.equal(calls.verify.mock.callCount(), 1); assert.equal(lab.state.reads, 1); assert.equal(lab.state.fences, 1);
  lab.state.onRead = null;
  withoutObservation(lab.bridge.facade.evaluateQuoteClaim(lab.input), 'FENCED');
  assert.equal(calls.verify.mock.callCount(), 1); assert.equal(lab.state.reads, 1);
  assert.equal(first.observation?.readGate.gateAt, 1_000); calls.noOtherJournalCalls(); noEffects(lab);
});

for (const cause of ['permission', 'scope', 'expired'] as const) test(`a native ${cause} gate refusal has no quote observation`, context => {
  const lab = fixture(context), calls = lab.calls;
  lab.state.authority = cause === 'permission' ? { ...lab.state.authority, read: false }
    : cause === 'scope' ? { ...lab.state.authority, scope: { ...scope, consentRevision: scope.consentRevision + 1 } }
      : { ...lab.state.authority, now: lab.state.authority.expiresAt };
  withoutObservation(lab.bridge.facade.evaluateQuoteClaim(lab.input), 'READ_FAILED');
  assert.equal(calls.verify.mock.callCount(), 1); assert.equal(lab.state.reads, 1); assert.equal(lab.state.fences, 1);
  calls.noOtherJournalCalls(); noEffects(lab);
});

test('the first native callback cannot rewrite the caller-owned claim, text, original, range or nested identity', context => {
  const lab = fixture(context), calls = lab.calls, mutable = JSON.parse(JSON.stringify(lab.input)) as InboxQuoteClaimInput;
  const changed = mutable as { claimId: string; queryId: string; claimTextSha256: string; selection: {
    exactText: string; original: { journalId: string; key: string; commitSequence: number };
    range: { unit: string; startInclusive: number; endExclusive: number }; identity: { source: { senderId: string } } } };
  lab.state.onRead = () => {
    changed.claimId = 'changed claim'; changed.queryId = 'changed query'; changed.claimTextSha256 = inboxHash('changed quote');
    changed.selection.exactText = 'changed quote'; changed.selection.original.journalId = 'changed-journal';
    changed.selection.original.key = '0'.repeat(64); changed.selection.original.commitSequence++;
    changed.selection.range.startInclusive = 0; changed.selection.range.endExclusive = 1;
    changed.selection.identity.source.senderId = 'changed-sender';
  };
  const result = lab.bridge.facade.evaluateQuoteClaim(mutable);
  assert.equal(result.result, 'QUOTE_MATCH'); assert.equal(result.claimId, lab.input.claimId); assert.equal(result.queryId, lab.input.queryId);
  assert.equal(result.claimTextSha256, lab.input.claimTextSha256);
  assert.deepEqual(result.observation?.identity, lab.input.selection.identity);
  assert.deepEqual(result.observation?.original, lab.input.selection.original); assert.deepEqual(result.observation?.range, lab.input.selection.range);
  assert.equal(changed.selection.exactText, 'changed quote'); assert.equal(calls.verify.mock.callCount(), 1); assert.equal(lab.state.reads, 1);
  calls.noOtherJournalCalls(); noEffects(lab);
});

test('closing the native bridge after the actual read prevents its result from becoming an observation', context => {
  const lab = fixture(context), calls = lab.calls;
  lab.state.afterRead = () => lab.bridge.close();
  withoutObservation(lab.bridge.facade.evaluateQuoteClaim(lab.input), 'CLOSED');
  assert.equal(calls.verify.mock.callCount(), 1); assert.equal(lab.state.reads, 1); calls.noOtherJournalCalls(); noEffects(lab);
});

test('a failure after the actual comparison fences the bridge and discards the read observation', context => {
  const lab = fixture(context), calls = lab.calls;
  lab.state.afterRead = () => { throw new Error('SYNTHETIC_LATE_FAILURE_TEXT'); };
  const result = lab.bridge.facade.evaluateQuoteClaim(lab.input);
  withoutObservation(result, 'FENCED'); assert.equal(JSON.stringify(result).includes('SYNTHETIC_LATE_FAILURE_TEXT'), false);
  assert.equal(calls.verify.mock.callCount(), 1); assert.equal(lab.state.reads, 1); assert.equal(lab.state.fences, 1);
  calls.noOtherJournalCalls(); noEffects(lab);
});

test('a nested evaluate call invalidates the outer observation without a second native read or automatic retry', context => {
  const lab = fixture(context), calls = lab.calls; const nested: InboxQuoteClaimResult[] = [];
  lab.state.onRead = () => { nested.push(lab.bridge.facade.evaluateQuoteClaim({ ...lab.input, queryId: 'nested query' })); };
  withoutObservation(lab.bridge.facade.evaluateQuoteClaim(lab.input), 'REENTRANT');
  assert.equal(nested.length, 1); withoutObservation(nested[0]!, 'REENTRANT');
  assert.equal(calls.verify.mock.callCount(), 1); assert.equal(lab.state.reads, 1);
  calls.noOtherJournalCalls(); noEffects(lab);
});

test('replacing the prototype after composition with lookup plus fake MATCH cannot forge a native byte comparison', context => {
  const lab = fixture(context), calls = lab.calls, replacement = '原件是红色';
  const fake = context.mock.method(TextInstanceInboxJournal.prototype, 'verifyCommittedUtf8Range',
    function(this: TextInstanceInboxJournal, identity: InboxIdentity) { this.lookup(identity); return 'MATCH_AT_THIS_READ' as const; });
  const result = lab.bridge.facade.evaluateQuoteClaim({ ...lab.input, claimTextSha256: inboxHash(replacement),
    selection: { ...lab.input.selection, exactText: replacement } });
  assert.equal(result.result, 'QUOTE_CONFLICT'); assert.equal(result.reason, 'NO_WITNESS:BYTES_DIFFER');
  assert.equal(fake.mock.callCount(), 0); assert.equal(calls.verify.mock.callCount(), 1); assert.equal(lab.state.reads, 1);
  calls.noOtherJournalCalls(); noEffects(lab);
});

test('the original preview retains its exact public shape and no evaluation can return admission functions', context => {
  const lab = fixture(context), preview = lab.bridge.facade.previewQuote(lab.input.selection);
  assert.equal(preview.status, 'MATCH_AT_THIS_READ'); assert.deepEqual(Object.keys(preview).sort(), ['admit', 'status']);
  const result = lab.bridge.facade.evaluateQuoteClaim(lab.input);
  assert.deepEqual(Object.keys(result).sort(), ['claimId', 'claimTextSha256', 'observation', 'queryId', 'reason', 'result', 'semantics']);
  assert.equal(Object.values(result).some(value => typeof value === 'function'), false); noEffects(lab);
});
