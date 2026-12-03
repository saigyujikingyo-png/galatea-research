import assert from 'node:assert/strict';
import test from 'node:test';
import type { TestContext } from 'node:test';
import { MemoryStore } from '../src/store.ts';
import { TextInstanceInboxJournal } from '../src/text-instance-inbox-journal.ts';
import { inboxKey } from '../src/text-instance-inbox-journal-format.ts';
import { inboxQuoteNativeId } from '../src/text-instance-inbox-quote.ts';
import type { InboxQuoteSelection } from '../src/text-instance-inbox-quote.ts';
import { disk, fixture, login, receive, tlsClient } from './fixtures/text-instance-inbox-wiring.ts';
import { emptySlots, encodeKeys, freePort, until } from './fixtures/text-instance-launcher-child.ts';
import { OwnedChild } from './fixtures/text-instance-process-recovery-driver.ts';

const exactText = 'bay 23', prefix = '来📬：', body = `${prefix}${exactText} / ${exactText}`;
const start = Buffer.byteLength(prefix), end = start + Buffer.byteLength(exactText);
const lookup = { query: exactText, limit: 8 };
async function terminal(context: TestContext, options: { admit?: boolean; publish?: boolean; mismatchedSpeaker?: boolean } = {}) {
  const lab = await fixture(context), base = await lab.config();
  const quotation = { ...base.quotation, speakerId: options.mismatchedSpeaker ? base.quotation.speakerId : base.contact.sender.id,
    permissions: { ...base.quotation.permissions, admit: options.admit ?? true, publishQuote: options.publish ?? true } };
  const instance = await lab.launch({ ...base, quotation }), inbox = instance.inbox!;
  const client = tlsClient(context, base.tls.port), session = await login(client, () => instance.issuePairingCode());
  async function letter() {
    const sent = await receive(client, session, body);
    const received = inbox.received().find(item => item.reference.clientMessageId === sent.body.clientMessageId)!;
    const receipt = inbox.save(received.reference).receipt;
    const selection: InboxQuoteSelection = { identity: receipt.identity, original: { journalId: base.inbox!.journalId,
      key: receipt.key, commitSequence: receipt.commitSequence }, range: { unit: 'UTF8_BYTES', startInclusive: start, endExclusive: end }, exactText };
    return { receipt, selection };
  }
  return { lab, quotation, instance, inbox, letter };
}

test('trusted preview reads one exact origin; explicit admission rechecks it and writes only the selected bytes', async context => {
  const { lab, instance, inbox, letter } = await terminal(context);
  const first = await letter(), second = await letter();
  const verify = context.mock.method(TextInstanceInboxJournal.prototype, 'verifyCommittedUtf8Range');
  const commit = context.mock.method(TextInstanceInboxJournal.prototype, 'commit');
  const accept = context.mock.method(MemoryStore.prototype, 'acceptEvent'), publish = context.mock.method(MemoryStore.prototype, 'publish');
  const request = structuredClone(first.selection), selected = inbox.previewQuote(request);
  assert.equal(selected.status, 'MATCH_AT_THIS_READ');
  assert.deepEqual(Object.keys(selected).sort(), ['admit', 'status']);
  assert.deepEqual([verify.mock.callCount(), commit.mock.callCount(), accept.mock.callCount(), publish.mock.callCount()], [1, 0, 0, 0]);
  Object.assign(request.identity, second.selection.identity); Object.assign(request.original, second.selection.original);
  Object.assign(request.range, { startInclusive: end + 3, endExclusive: end + 3 + Buffer.byteLength(exactText) });
  Object.assign(request, { exactText: 'edited' });
  const admitted = selected.admit();
  assert.equal(admitted.status, 'ADMITTED_AFTER_MATCH_AT_READ');
  assert.deepEqual(verify.mock.calls[1]!.arguments, [first.selection.identity, first.selection.original, first.selection.range, exactText]);
  assert.deepEqual([verify.mock.callCount(), accept.mock.callCount(), publish.mock.callCount()], [2, 1, 0]);
  assert.equal(accept.mock.calls[0]!.arguments[1].evidence.selectedText, exactText);
  const duplicate = selected.admit(); assert.equal(duplicate.status, 'ADMITTED_AFTER_MATCH_AT_READ');
  assert.deepEqual(duplicate.sourceRef, admitted.sourceRef);
  const later = inbox.previewQuote({ ...first.selection, range: { ...first.selection.range,
    startInclusive: end + 3, endExclusive: end + 3 + Buffer.byteLength(exactText) } });
  const other = inbox.previewQuote(second.selection);
  assert.equal(later.status, 'MATCH_AT_THIS_READ'); assert.equal(other.status, 'MATCH_AT_THIS_READ');
  const laterSaved = later.admit(), otherSaved = other.admit();
  assert.equal(laterSaved.status, 'ADMITTED_AFTER_MATCH_AT_READ'); assert.equal(otherSaved.status, 'ADMITTED_AFTER_MATCH_AT_READ');
  assert.equal(new Set([admitted.sourceRef.id, laterSaved.sourceRef.id, otherSaved.sourceRef.id]).size, 3);
  assert.equal(publish.mock.callCount(), 0); assert.deepEqual(instance.recall(lookup), []);
  assert(inbox.inspect().records.every(record => record.receipt.state === 'COMMITTED')); assert.equal(lab.model.bodies.length, 0);
});

test('independent same-text B is the only published source; a selection of revoked A cannot write or return B', async context => {
  const { lab, instance, inbox, letter } = await terminal(context), { selection } = await letter();
  const accept = context.mock.method(MemoryStore.prototype, 'acceptEvent'), publish = context.mock.method(MemoryStore.prototype, 'publish');
  const stale = inbox.previewQuote(selection); assert.equal(stale.status, 'MATCH_AT_THIS_READ');
  assert.equal(accept.mock.callCount(), 0); assert.equal(publish.mock.callCount(), 0);
  const external = { nativeId: selection.original.key, exactText };
  const sourceB = instance.admitSelected(external), approvalB = instance.approveQuote({ ...external, sourceRef: sourceB });
  const before = instance.recall(lookup); assert.equal(before.length, 1); assert.equal(before[0]!.id, approvalB.id);
  assert.deepEqual(before[0]!.sourceRefs, [sourceB]);
  assert.throws(() => Reflect.apply(stale.admit, null, [sourceB]), { code: 'INVALID_INPUT' });
  inbox.dispose(selection.identity, { kind: 'REVOKED', operationId: 'synthetic-revoke-A' });
  const calls = [accept.mock.callCount(), publish.mock.callCount()];
  assert.deepEqual(calls, [1, 1]);
  assert.deepEqual(stale.admit(), { status: 'NO_WITNESS:NOT_READABLE' });
  assert.deepEqual(inbox.previewQuote(selection), { status: 'NO_WITNESS:NOT_READABLE' });
  assert.deepEqual([accept.mock.callCount(), publish.mock.callCount()], calls);
  assert.deepEqual(instance.recall(lookup), before); assert.equal(lab.model.bodies.length, 0);
});

test('wrong origin, sender, range or bytes never produce an admission handle; expiry is checked at the second read', async context => {
  const { lab, inbox, letter } = await terminal(context), first = await letter(), second = await letter();
  const { selection, receipt } = first, { original, range, identity } = selection;
  const accept = context.mock.method(MemoryStore.prototype, 'acceptEvent');
  for (const altered of [{ ...original, journalId: 'other' }, { ...original, key: second.receipt.key },
    { ...original, commitSequence: second.receipt.commitSequence }]) {
    assert.deepEqual(inbox.previewQuote({ ...selection, original: altered }), { status: 'NO_WITNESS:ORIGIN_MISMATCH' });
  }
  assert.deepEqual(inbox.previewQuote({ ...selection, identity: second.receipt.identity }), { status: 'NO_WITNESS:ORIGIN_MISMATCH' });
  assert.throws(() => inbox.previewQuote({ ...selection, identity: { ...identity, source: { ...identity.source, senderId: 'other' } } }), { code: 'BINDING_MISMATCH' });
  assert.deepEqual(inbox.previewQuote({ ...selection, range: { ...range, startInclusive: 4 } }), { status: 'NO_WITNESS:SPLIT_UTF8' });
  assert.deepEqual(inbox.previewQuote({ ...selection, exactText: 'Bay 23' }), { status: 'NO_WITNESS:BYTES_DIFFER' });
  let reads = 0;
  assert.throws(() => inbox.previewQuote({ ...selection, original: { ...original, get key() { reads++; return original.key; } } }), { code: 'INVALID_INPUT' });
  assert.equal(reads, 0);
  const handle = inbox.previewQuote(selection); assert.equal(handle.status, 'MATCH_AT_THIS_READ');
  const clock = context.mock.method(Date, 'now', () => receipt.expiresAt);
  try { assert.deepEqual(handle.admit(), { status: 'NO_WITNESS:NOT_READABLE' }); } finally { clock.mock.restore(); }
  assert.equal(accept.mock.callCount(), 0); assert.equal(lab.model.bodies.length, 0);
});

test('local terminal cannot attribute a different quotation speaker or bypass the existing admission permission', async context => {
  const wrong = await terminal(context, { mismatchedSpeaker: true }), denied = await terminal(context, { admit: false });
  const first = await wrong.letter(), second = await denied.letter();
  const accept = context.mock.method(MemoryStore.prototype, 'acceptEvent');
  assert.throws(() => wrong.inbox.previewQuote(first.selection), { code: 'BINDING_MISMATCH' });
  const preview = denied.inbox.previewQuote(second.selection); assert.equal(preview.status, 'MATCH_AT_THIS_READ');
  assert.throws(() => preview.admit(), { code: 'NOT_ALLOWED' }); assert.equal(denied.instance.snapshot().state, 'OPEN');
  assert.equal(accept.mock.callCount(), 0);
});

test('reopen invalidates old handles; a fresh observation of the same original keeps the same vault source', async context => {
  const { lab, instance, inbox, letter, quotation } = await terminal(context), { selection } = await letter();
  const first = inbox.previewQuote(selection); assert.equal(first.status, 'MATCH_AT_THIS_READ');
  const other = { nativeId: selection.original.key, exactText }, sourceB = instance.admitSelected(other);
  instance.approveQuote({ ...other, sourceRef: sourceB });
  const admitted = first.admit(); assert.equal(admitted.status, 'ADMITTED_AFTER_MATCH_AT_READ');
  assert.notDeepEqual(admitted.sourceRef, sourceB); assert.deepEqual(instance.recall(lookup).map(memory => memory.sourceRefs), [[sourceB]]);
  await instance.close();
  const reopened = await lab.launch({ ...await lab.config(instance.descriptor.scopeId), quotation });
  const accept = context.mock.method(MemoryStore.prototype, 'acceptEvent');
  assert.throws(() => first.admit(), { code: 'CLOSED' }); assert.equal(accept.mock.callCount(), 0);
  assert.throws(() => admitted.approveQuote(), { code: 'CLOSED' });
  assert.throws(() => inbox.previewQuote({ ...selection, range: { ...selection.range, unit: 'UTF16' as never } }), { code: 'CLOSED' });
  const fresh = reopened.inbox!.previewQuote(selection); assert.equal(fresh.status, 'MATCH_AT_THIS_READ');
  const saved = fresh.admit(); assert.equal(saved.status, 'ADMITTED_AFTER_MATCH_AT_READ'); assert.deepEqual(saved.sourceRef, admitted.sourceRef);
  assert.deepEqual(reopened.recall(lookup).map(memory => memory.sourceRefs), [[sourceB]]);
  assert.equal(lab.model.bodies.length, 0);
});

test('even a manual B approved under the exact native ID of A cannot alias, publish or replace A', async context => {
  const { instance, inbox, letter } = await terminal(context), { selection } = await letter();
  const nativeId = inboxQuoteNativeId(selection.original, selection.range);
  const accept = context.mock.method(MemoryStore.prototype, 'acceptEvent');
  const manual = { nativeId, exactText }, sourceB = instance.admitSelected(manual);
  instance.approveQuote({ ...manual, sourceRef: sourceB });
  const witness = inbox.previewQuote(selection); assert.equal(witness.status, 'MATCH_AT_THIS_READ');
  const admitted = witness.admit(); assert.equal(admitted.status, 'ADMITTED_AFTER_MATCH_AT_READ');
  assert.equal(accept.mock.calls[0]!.arguments[1].eventKey, accept.mock.calls[1]!.arguments[1].eventKey);
  assert.equal(accept.mock.calls[0]!.arguments[1].source, accept.mock.calls[1]!.arguments[1].source);
  assert.notDeepEqual(admitted.sourceRef, sourceB);
  assert.throws(() => Reflect.apply(admitted.approveQuote, null, [sourceB]), { code: 'INVALID_INPUT' });
  assert.throws(() => instance.approveQuote({ ...manual, sourceRef: admitted.sourceRef }), { code: 'SOURCE_CHANGED' });
  const publish = context.mock.method(MemoryStore.prototype, 'publish');
  inbox.dispose(selection.identity, { kind: 'REVOKED', operationId: 'synthetic-exact-key-revoke' });
  assert.deepEqual(witness.admit(), { status: 'NO_WITNESS:NOT_READABLE' });
  assert.deepEqual(admitted.approveQuote(), { status: 'NO_WITNESS:NOT_READABLE' }); assert.equal(publish.mock.callCount(), 0);
  assert.equal(accept.mock.callCount(), 2); assert.deepEqual(instance.recall(lookup).map(memory => memory.sourceRefs), [[sourceB]]);
});

test('only a third, explicit action approves A: recall links the precise quotation to the admitted A alone', async context => {
  const { lab, instance, inbox, letter } = await terminal(context), { selection } = await letter();
  const verify = context.mock.method(TextInstanceInboxJournal.prototype, 'verifyCommittedUtf8Range');
  const accept = context.mock.method(MemoryStore.prototype, 'acceptEvent'), publish = context.mock.method(MemoryStore.prototype, 'publish');
  const preview = inbox.previewQuote(selection); assert.equal(preview.status, 'MATCH_AT_THIS_READ');
  assert.deepEqual([verify.mock.callCount(), accept.mock.callCount(), publish.mock.callCount()], [1, 0, 0]);
  const saved = preview.admit(); assert.equal(saved.status, 'ADMITTED_AFTER_MATCH_AT_READ');
  assert.deepEqual([verify.mock.callCount(), accept.mock.callCount(), publish.mock.callCount()], [2, 1, 0]);
  assert.deepEqual(instance.recall(lookup), []);
  const approved = saved.approveQuote(); assert.equal(approved.status, 'APPROVED_AFTER_MATCH_AT_READ');
  assert.deepEqual([verify.mock.callCount(), accept.mock.callCount(), publish.mock.callCount()], [3, 1, 1]);
  assert.deepEqual(verify.mock.calls[2]!.arguments, [selection.identity, selection.original, selection.range, exactText]);
  const recalled = instance.recall(lookup); assert.equal(recalled.length, 1);
  assert.equal(recalled[0]!.id, approved.receipt.id); assert.equal(recalled[0]!.statement, exactText);
  assert.equal(recalled[0]!.basis, 'quotation'); assert.deepEqual(recalled[0]!.sourceRefs, [saved.sourceRef]);
  assert.deepEqual(saved.approveQuote(), approved); assert.equal(publish.mock.callCount(), 1);
  const manual = { nativeId: inboxQuoteNativeId(selection.original, selection.range), exactText }, sourceB = instance.admitSelected(manual);
  const approvalB = instance.approveQuote({ ...manual, sourceRef: sourceB });
  assert.notEqual(approvalB.id, approved.receipt.id); assert.deepEqual(saved.approveQuote(), approved);
  const both = instance.recall(lookup); assert.equal(both.length, 2);
  assert.deepEqual(both.find(record => record.id === approved.receipt.id)!.sourceRefs, [saved.sourceRef]);
  assert.deepEqual(both.find(record => record.id === approvalB.id)!.sourceRefs, [sourceB]);
  assert.equal(inbox.inspect().records[0]!.receipt.state, 'COMMITTED'); assert.equal(lab.model.bodies.length, 0);
});

async function publishedPair(context: TestContext) {
  const setup = await terminal(context), { instance, inbox } = setup, { receipt, selection } = await setup.letter();
  const { identity, original, range } = selection, nativeId = inboxQuoteNativeId(original, range);
  const preview = inbox.previewQuote(selection); assert.equal(preview.status, 'MATCH_AT_THIS_READ');
  const admitted = preview.admit(); assert.equal(admitted.status, 'ADMITTED_AFTER_MATCH_AT_READ');
  const approvalA = admitted.approveQuote(); assert.equal(approvalA.status, 'APPROVED_AFTER_MATCH_AT_READ');
  const sourceB = instance.admitSelected({ nativeId, exactText });
  const approvalB = instance.approveQuote({ nativeId, exactText, sourceRef: sourceB });
  const both = instance.recall(lookup);
  assert.equal(both.length, 2); assert.notEqual(approvalA.receipt.id, approvalB.id); assert.notDeepEqual(admitted.sourceRef, sourceB);
  for (const [id, source] of [[approvalA.receipt.id, admitted.sourceRef], [approvalB.id, sourceB]] as const) {
    const memory = both.find(record => record.id === id)!;
    assert.equal(memory.statement, exactText); assert.deepEqual(memory.sourceRefs, [source]);
  }
  const locator = { identity, original, range, sourceRef: admitted.sourceRef };
  const reopen = async (changes: Partial<typeof setup.quotation> = {}) => setup.lab.launch({
    ...await setup.lab.config(instance.descriptor.scopeId), quotation: { ...setup.quotation, ...changes } });
  return { ...setup, receipt, selection, nativeId, locator, both, sourceB, approvalB, reopen };
}

test('a next-cycle receipt can accompany surviving manual B but cannot restore withdrawn inbox A', async context => {
  const { lab, instance, quotation, locator, both, sourceB, approvalB } = await publishedPair(context);
  const memoryA = both.find(record => record.id !== approvalB.id)!, memoryB = both.find(record => record.id === approvalB.id)!;
  const refA = { id: memoryA.id, revision: memoryA.revision }, refB = { id: memoryB.id, revision: memoryB.revision };
  const reopenWith = async (refs: (typeof refB)[]) => {
    const config = await lab.config(instance.descriptor.scopeId);
    return lab.launch({ ...config, quotation, choice: { ...config.choice, refs } });
  };
  const envelopes = (index: number) => lab.model.bodies[index]!.messages.filter(message => message.role === 'user')
    .map(message => JSON.parse(message.content));
  const memoryEnvelope = (ref: typeof refB) => ({ version: 1, purpose: 'published-working-memory-for-live-choice', selectedBy: 'host',
    slots: { goal: { ref, kind: 'episode', basis: 'quotation', statement: exactText, validFrom: null, validTo: null },
      adoptedConclusion: null, openQuestion: null, nextStep: null } });
  await instance.close();
  const before = await reopenWith([refA, refB]), oldView = before.openReceiptContext();
  const selectedA = before.select({ ...emptySlots(), goal: refA });
  lab.model.plans.push({ choice: 'REST' });
  assert.equal((await before.consider({ requestId: 'prior-with-inbox-a', selection: selectedA })).kind, 'DECIDED');
  await until(() => !before.snapshot().live.actualPending);
  const oldPrior = oldView.read(); assert(oldPrior.kind === 'AVAILABLE'); assert.equal(oldPrior.entries[0]?.choice, 'REST');
  assert.deepEqual(envelopes(0).filter(value => value.purpose === 'published-working-memory-for-live-choice'), [memoryEnvelope(refA)]);
  before.inbox!.withdrawQuote(locator);
  assert.equal(before.snapshot().state, 'RUN_ENDED'); assert.equal(oldView.read().kind, 'UNAVAILABLE'); await before.close();

  const after = await reopenWith([refB]);
  assert.deepEqual(after.recall(lookup), [memoryB]); assert.deepEqual(memoryB.sourceRefs, [sourceB]);
  const view = after.openReceiptContext();
  const empty = view.read(); assert(empty.kind === 'AVAILABLE'); assert.deepEqual(empty.entries, []);
  assert.deepEqual(await after.consider({ requestId: 'old-receipt-with-b', selection: after.select({ ...emptySlots(), goal: refB }), receiptContext: oldView }),
    { kind: 'NOT_STARTED', code: 'AUTHORITY_DENIED' }); assert.equal(lab.model.bodies.length, 1);
  await lab.cycle(after, 'ENTER');
  const prior = view.read(); assert(prior.kind === 'AVAILABLE'); assert.equal(prior.entries[0]?.choice, 'ENTER');
  assert.deepEqual(await after.consider({ requestId: 'withdrawn-a-with-new-receipt', selection: selectedA, receiptContext: view }),
    { kind: 'NOT_STARTED', code: 'AUTHORITY_DENIED' }); assert.equal(lab.model.bodies.length, 2);
  lab.model.plans.push({ choice: 'SILENT' });
  assert.deepEqual(await after.consider({ requestId: 'surviving-b-with-new-receipt', selection: after.select({ ...emptySlots(), goal: refB }), receiptContext: view }),
    { kind: 'DECIDED', cycleId: 'surviving-b-with-new-receipt', choice: 'SILENT', delivery: null });
  await until(() => !after.snapshot().live.actualPending);
  const sent = envelopes(2);
  assert.deepEqual(sent.filter(value => value.purpose === 'published-working-memory-for-live-choice'), [memoryEnvelope(refB)]);
  assert.deepEqual(sent.filter(value => value.purpose === 'previous-live-choice-receipt'),
    [{ version: 1, purpose: 'previous-live-choice-receipt', entry: prior.entries[0] }]);
  assert(!JSON.stringify(lab.model.bodies[2]).includes(refA.id)); await after.close();

  const staleGrant = await reopenWith([refA]);
  assert.throws(() => staleGrant.select({ ...emptySlots(), goal: refA }), /SELECTION_REFUSED/);
  assert.equal(lab.model.bodies.length, 3);
});

test('the existing manual revoke cannot withdraw published inbox A using its exact native ID and sourceRef', async context => {
  const { lab, instance, nativeId, locator, both, reopen } = await publishedPair(context);
  const revoke = context.mock.method(MemoryStore.prototype, 'revoke');
  assert.throws(() => instance.revokeSource({ nativeId, sourceRef: locator.sourceRef }), { code: 'SOURCE_CHANGED' });
  assert.equal(revoke.mock.callCount(), 0); assert.equal(instance.snapshot().state, 'OPEN');
  await instance.close();
  const reopened = await reopen();
  assert.deepEqual(reopened.recall(lookup), both); assert.equal(lab.model.bodies.length, 0);
});

test('letter withdrawal preserves both published memories; explicit revoke-only action drops only A across a process restart', async context => {
  const { lab, instance, inbox, locator, selection, both, approvalB, reopen } = await publishedPair(context);
  const retained = JSON.parse(JSON.stringify(locator)) as typeof locator;
  assert(!JSON.stringify(retained).includes(exactText));
  assert.equal(inbox.dispose(locator.identity, { kind: 'REVOKED', operationId: 'withdraw-letter-only' }).receipt.state, 'REVOKED');
  assert.deepEqual(inbox.previewQuote(selection), { status: 'NO_WITNESS:NOT_READABLE' });
  assert.deepEqual(instance.recall(lookup), both); await instance.close();
  const denied = await reopen({ permissions: { admit: true, publishQuote: true, recall: true, correct: true, revoke: false } });
  const revoke = context.mock.method(MemoryStore.prototype, 'revoke');
  assert.throws(() => denied.inbox!.withdrawQuote(retained), { code: 'NOT_ALLOWED' });
  assert.equal(denied.snapshot().state, 'OPEN'); assert.equal(revoke.mock.callCount(), 0);
  assert.deepEqual(denied.recall(lookup), both); await denied.close();
  const admin = await reopen({ permissions: { admit: false, publishQuote: false, recall: false, correct: false, revoke: true } });
  assert.throws(() => denied.inbox!.withdrawQuote(retained), { code: 'CLOSED' });
  assert.throws(() => admin.recall(lookup), { code: 'NOT_ALLOWED' });
  const client = tlsClient(context, Number(new URL(admin.descriptor.origin).port));
  const oldSession = await login(client, () => admin.issuePairingCode());
  const journalCalls = (['lookup', 'recover', 'verifyCommittedUtf8Range', 'commit', 'dispose'] as const)
    .map(method => context.mock.method(TextInstanceInboxJournal.prototype, method));
  const accept = context.mock.method(MemoryStore.prototype, 'acceptEvent'), publish = context.mock.method(MemoryStore.prototype, 'publish');
  assert.equal(admin.inbox!.withdrawQuote(retained), undefined);
  assert.deepEqual(revoke.mock.calls.map(call => call.arguments[1]), [retained.sourceRef]);
  assert.equal(admin.snapshot().state, 'RUN_ENDED'); assert.equal(admin.snapshot().live.state, 'CLOSED');
  assert.throws(() => admin.inbox!.withdrawQuote(retained), { code: 'CLOSED' }); await admin.close();
  const survivor = both.filter(record => record.id === approvalB.id), fresh = await reopen();
  assert.throws(() => admin.inbox!.withdrawQuote(retained), { code: 'CLOSED' });
  const nextClient = tlsClient(context, Number(new URL(fresh.descriptor.origin).port));
  const stale = await nextClient.call('POST', '/api/inbox', oldSession, { version: 1, serverEpoch: oldSession.epoch,
    clientMessageId: locator.identity.clientMessageId, text: 'not accepted' });
  assert.equal(stale.status, 401);
  assert.deepEqual(fresh.recall(lookup), survivor);
  const beforeRepeat = disk(lab.root);
  assert.throws(() => fresh.inbox!.withdrawQuote(retained), { code: 'SOURCE_CHANGED' });
  assert.deepEqual(disk(lab.root), beforeRepeat); assert.equal(revoke.mock.callCount(), 1);
  assert.equal(fresh.snapshot().state, 'OPEN'); assert.deepEqual(fresh.recall(lookup), survivor);
  assert(journalCalls.every(spy => spy.mock.callCount() === 0));
  assert.deepEqual([accept.mock.callCount(), publish.mock.callCount()], [0, 0]); await fresh.close();
  const child = new OwnedChild('launcher');
  try {
    assert.notEqual((await child.ready).pid, process.pid);
    const scopeId = instance.descriptor.scopeId;
    assert.deepEqual(await child.call('boot', { root: lab.root, keys: encodeKeys(lab.keys), port: await freePort(),
      endpoint: lab.model.endpoint, scopeId, transport: 'native' }), { scopeId });
    assert.deepEqual(await child.call('recall', lookup), survivor); assert.equal((await child.call('status')).rawCalls, 0);
  } finally { await child.dispose(); }
  assert.equal(lab.model.bodies.length, 0);
});

test('elapsed TTL without a disposition does not unpublish A or prevent its explicit withdrawal', async context => {
  const { lab, instance, inbox, receipt, selection, locator, both, approvalB, reopen } = await publishedPair(context);
  context.mock.method(Date, 'now', () => receipt.expiresAt);
  assert.deepEqual(inbox.previewQuote(selection), { status: 'NO_WITNESS:NOT_READABLE' });
  assert.deepEqual(instance.recall(lookup), both);
  inbox.withdrawQuote(locator); assert.equal(instance.snapshot().state, 'RUN_ENDED'); await instance.close();
  const current = await reopen(), record = current.inbox!.inspect().records[0]!;
  assert.equal(record.receipt.state, 'COMMITTED'); assert.equal(record.expired, true); assert.equal(record.input, null);
  assert.deepEqual(current.recall(lookup), both.filter(memory => memory.id === approvalB.id));
  assert.equal(lab.model.bodies.length, 0); await current.close();
});

for (const committed of [false, true]) test(`uncertain withdrawal is not acknowledged or replayed: committed=${committed}`, async context => {
  const { instance, inbox, selection, locator, approvalB, both, reopen } = await publishedPair(context);
  const realRevoke = MemoryStore.prototype.revoke;
  const lost = context.mock.method(MemoryStore.prototype, 'revoke', function(this: MemoryStore, ...args: Parameters<typeof realRevoke>) {
    if (committed) realRevoke.apply(this, args);
    throw new Error('SYNTHETIC_WITHDRAWAL_FAULT');
  });
  assert.throws(() => inbox.withdrawQuote(locator), { code: 'OPERATION_REFUSED' });
  assert.equal(instance.snapshot().state, 'RUN_ENDED'); assert.equal(lost.mock.callCount(), 1); await instance.close();
  const current = await reopen(), expected = committed ? both.filter(memory => memory.id === approvalB.id) : both;
  assert.deepEqual(current.recall(lookup), expected); assert.equal(lost.mock.callCount(), 1);
  if (committed) {
    const preview = current.inbox!.previewQuote(selection); assert.equal(preview.status, 'MATCH_AT_THIS_READ');
    assert.throws(() => preview.admit(), { code: 'SOURCE_CHANGED' }); assert.deepEqual(current.recall(lookup), expected);
  }
});

test('withdrawal binds the original journal, scope, channel, sender, bytes and vault revision; no fallbacks', async context => {
  const { instance, inbox, letter, locator, both, sourceB, approvalB, nativeId, reopen } = await publishedPair(context);
  const { identity, original, range, sourceRef } = locator, second = await letter();
  const revoke = context.mock.method(MemoryStore.prototype, 'revoke');
  const withMatchingKey = (changed: typeof identity) => ({ ...locator, identity: changed, original: { ...original, key: inboxKey(changed) } });
  const attempts: Array<[typeof locator, string]> = [
    [{ ...locator, sourceRef: sourceB }, 'SOURCE_CHANGED'], [{ ...locator, sourceRef: { id: approvalB.id, revision: 1 } }, 'SOURCE_CHANGED'],
    [{ ...locator, sourceRef: { ...sourceRef, revision: sourceRef.revision + 1 } }, 'SOURCE_CHANGED'],
    [{ ...locator, range: { ...range, startInclusive: end + 3, endExclusive: end + 3 + Buffer.byteLength(exactText) } }, 'SOURCE_CHANGED'],
    [{ ...locator, original: { ...original, journalId: 'other-journal' } }, 'BINDING_MISMATCH'],
    [{ ...locator, original: { ...original, commitSequence: original.commitSequence + 1 } }, 'SOURCE_CHANGED'],
    [{ ...locator, identity: second.receipt.identity }, 'BINDING_MISMATCH'],
    [{ ...locator, identity: second.receipt.identity, original: second.selection.original }, 'SOURCE_CHANGED'],
    [withMatchingKey({ ...identity, source: { ...identity.source, channelId: 'another-channel' } }), 'BINDING_MISMATCH'],
    [withMatchingKey({ ...identity, scope: { ...identity.scope, generation: identity.scope.generation + 1 } }), 'BINDING_MISMATCH'],
    [{ ...locator, range: { ...range, startInclusive: -0 } }, 'INVALID_INPUT'],
  ];
  for (const [input, code] of attempts) assert.throws(() => inbox.withdrawQuote(input), { code });
  let reads = 0;
  assert.throws(() => inbox.withdrawQuote({ ...locator, sourceRef: { ...sourceRef, get id() { reads++; return sourceRef.id; } } }), { code: 'INVALID_INPUT' });
  assert.throws(() => inbox.withdrawQuote({ ...locator, exactText } as typeof locator), { code: 'INVALID_INPUT' });
  assert.throws(() => Reflect.apply(instance.revokeSource, null, [{ nativeId, sourceRef }, Symbol('inbox-quote')]), { code: 'SOURCE_CHANGED' });
  assert.equal(reads, 0); assert.deepEqual(instance.recall(lookup), both); await instance.close();
  const otherSpeaker = await reopen({ speakerId: 'another-speaker' });
  assert.throws(() => otherSpeaker.inbox!.withdrawQuote(locator), { code: 'BINDING_MISMATCH' }); await otherSpeaker.close();
  const otherNamespace = await reopen({ namespace: 'another-namespace' });
  assert.throws(() => otherNamespace.inbox!.withdrawQuote(locator), { code: 'SOURCE_CHANGED' });
  assert.equal(revoke.mock.callCount(), 0); assert.deepEqual(otherNamespace.recall(lookup), both);
});

test('a read match cannot confer publish permission or outlive the original TTL at separate approval', async context => {
  const denied = await terminal(context, { publish: false }), expiring = await terminal(context);
  const first = await denied.letter(), second = await expiring.letter();
  const deniedPreview = denied.inbox.previewQuote(first.selection), expiringPreview = expiring.inbox.previewQuote(second.selection);
  assert.equal(deniedPreview.status, 'MATCH_AT_THIS_READ'); assert.equal(expiringPreview.status, 'MATCH_AT_THIS_READ');
  const deniedSource = deniedPreview.admit(), expiringSource = expiringPreview.admit();
  assert.equal(deniedSource.status, 'ADMITTED_AFTER_MATCH_AT_READ'); assert.equal(expiringSource.status, 'ADMITTED_AFTER_MATCH_AT_READ');
  const publish = context.mock.method(MemoryStore.prototype, 'publish');
  assert.throws(() => deniedSource.approveQuote(), { code: 'NOT_ALLOWED' }); assert.equal(denied.instance.snapshot().state, 'OPEN');
  const clock = context.mock.method(Date, 'now', () => second.receipt.expiresAt);
  try { assert.deepEqual(expiringSource.approveQuote(), { status: 'NO_WITNESS:NOT_READABLE' }); } finally { clock.mock.restore(); }
  assert.equal(publish.mock.callCount(), 0); assert.deepEqual(expiring.instance.recall(lookup), []); assert.deepEqual(denied.instance.recall(lookup), []);
});
