import assert from 'node:assert/strict';
import { mkdirSync } from 'node:fs';
import { join } from 'node:path';
import { test } from 'node:test';
import { generateKeySet } from '../src/anchored-codec.ts';
import type { Receipt, SourceRef } from '../src/contracts.ts';
import { LocalSqliteAuthority } from '../src/local-sqlite-authority.ts';
import { MemoryStore } from '../src/store.ts';
import { TextInstanceInboxJournal } from '../src/text-instance-inbox-journal.ts';
import { inboxKey } from '../src/text-instance-inbox-journal-format.ts';
import { inboxQuoteNativeId } from '../src/text-instance-inbox-quote.ts';
import type { InboxQuoteSelection } from '../src/text-instance-inbox-quote.ts';
import type { TextInstance } from '../src/text-instance-launcher.ts';
import { createTextInstanceOperator } from '../src/text-instance-operator.ts';
import type { TextInstanceOperatorLaunchConfig } from '../src/text-instance-operator.ts';
import { launchConfig, login, operatorConfig, receive, tlsClient } from './fixtures/text-instance-inbox-wiring.ts';
import { admission, assertDuplicateRefused, decision, emptySlots, freePort, provision, tempRoot, until,
  VAULT_ID } from './fixtures/text-instance-launcher-child.ts';

const exactText = 'Synthetic amber quote: 星图📬。\nSecond selected line.';
const prefix = '合成📬起：', tail = '\nUnselected synthetic tail.', inputText = prefix + exactText + tail;
const lookup = { query: 'amber', limit: 4 };
const enterId = 'synthetic-inbox-quote-enter', publicId = 'synthetic-inbox-quote-public';

/** Only two fixed final responses. All requests still pass createTextInstanceOperator's original
 * raw HTTP serializer and send gate; this seam performs no network/model call. */
function fixedResponses() {
  const endpoint = 'https://synthetic.invalid/v1/chat/completions';
  const answers = [decision('ENTER'), decision('PUBLIC_TEXT', exactText)] as const;
  const posts: Array<{ body: string; response: Response; released: boolean; release(): void }> = [];
  let invocations = 0;
  const fetcher: typeof fetch = async (url, init) => {
    const index = invocations++;
    assert.equal(String(url), endpoint);
    assert.equal(init?.method, 'POST'); assert.equal(init.redirect, 'error');
    assert.equal(new Headers(init.headers).get('content-type'), 'application/json');
    assert(init.signal instanceof AbortSignal); assert.equal(init.signal.aborted, false);
    assert.equal(typeof init.body, 'string');
    const body = init.body as string, parsed = JSON.parse(body);
    assert.deepEqual(Object.keys(parsed).sort(), ['max_tokens', 'messages', 'model', 'stream']);
    assert.equal(parsed.model, 'synthetic-inbox-model'); assert.equal(parsed.stream, false);
    assert(Number.isSafeInteger(parsed.max_tokens) && parsed.max_tokens > 0);
    assert.equal(body, JSON.stringify(parsed), 'record the unmodified original HTTP request body');
    assert(index < answers.length, 'NO_EXTRA_SYNTHETIC_REQUEST');
    const response = new Response(JSON.stringify({ choices: [{ index: 0,
      message: { role: 'assistant', content: answers[index] }, finish_reason: 'stop' }] }),
    { status: 200, headers: { 'content-type': 'application/json' } });
    return new Promise<Response>(resolve => {
      const post = { body, response, released: false, release() {
        assert.equal(post.released, false, 'original response settles only once');
        post.released = true; resolve(response);
      } };
      posts.push(post);
    });
  };
  return { endpoint, fetcher, posts, get invocations() { return invocations; } };
}

function recalledQuote(instance: TextInstance, approval: Readonly<Receipt>, sourceRef: Readonly<SourceRef>) {
  const matches = instance.recall(lookup).filter(record => record.id === approval.id);
  assert.equal(matches.length, 1, 'match the approval receipt id, never the first same-text hit');
  const record = matches[0]!;
  assert.equal(approval.currentStatus, 'active'); assert.notEqual(record.id, sourceRef.id);
  assert.equal(record.scopeId, instance.descriptor.scopeId);
  assert.equal(record.kind, 'episode'); assert.equal(record.basis, 'quotation');
  assert.equal(record.statement, exactText); assert.equal(record.validFrom, null); assert.equal(record.validTo, null);
  assert.deepEqual(record.sourceRefs, [sourceRef]);
  return { record, ref: Object.freeze({ id: record.id, revision: record.revision }) };
}

function assertPrompt(body: string, ref: Readonly<SourceRef>, otherRef: Readonly<SourceRef>, cycleId: string,
  mode: 'AWAY' | 'PARTICIPATING') {
  const messages = (JSON.parse(body) as { messages: Array<{ role: string; content: string }> }).messages;
  assert.deepEqual(messages.map(message => message.role), ['system', 'user', 'system', 'user']);
  const quoted = messages.filter(message => message.role === 'user').map(message => JSON.parse(message.content));
  assert.deepEqual(quoted, [
    { version: 1, purpose: 'live-participation-choice', cycleId, mode, input: null },
    { version: 1, purpose: 'published-working-memory-for-live-choice', selectedBy: 'host', slots: {
      goal: { ref, kind: 'episode', basis: 'quotation', statement: exactText, validFrom: null, validTo: null },
      adoptedConclusion: null, openQuestion: null, nextStep: null,
    } },
  ]);
  assert.equal(body.includes(otherRef.id), false);
  assert.equal(body.includes(prefix), false); assert.equal(body.includes('Unselected synthetic tail.'), false);
}

test('inbox quotation keeps its own approval through reopen, bound public delivery, explicit ACK reconciliation and withdrawal',
  { timeout: 30_000 }, async t => {
    const root = tempRoot(), keys = generateKeySet(), memory = admission(), model = fixedResponses();
    const instances: TextInstance[] = [];
    const streams: Array<Awaited<ReturnType<ReturnType<typeof tlsClient>['events']>>> = [];
    // Observe native return objects only. Do not manufacture a RunTicket or replace the implementation.
    const beginRun = t.mock.method(MemoryStore.prototype, 'beginRun');
    t.after(async () => {
      const failures: unknown[] = [];
      for (const post of model.posts) if (!post.released) post.release();
      for (const stream of streams) {
        try { if (!stream.ended()) stream.expectEnd(); } catch (error) { failures.push(error); }
      }
      for (const instance of instances) {
        try { await instance.close(); await until(() => !instance.snapshot().live.actualPending); }
        catch (error) { failures.push(error); }
      }
      try { memory.close(); } catch (error) { failures.push(error); }
      // Preserve fresh synthetic evidence on both success and failure; never touch old runtime data.
      t.diagnostic(`SYNTHETIC_INBOX_QUOTE_DELIVERY_TEMP_RETAINED: ${root}`);
      if (failures.length) throw new AggregateError(failures, 'SYNTHETIC_QUOTE_DELIVERY_CLEANUP_FAILED');
    });
    mkdirSync(join(root, 'inbox'), { mode: 0o700 }); provision(root);
    const operator = createTextInstanceOperator(operatorConfig(model.endpoint), { fetch: model.fetcher });
    assert.equal(operator.binding.backendEvidence, 'NOT_VERIFIED');
    const config = async (scopeId: string | null = null, refs: readonly SourceRef[] = []): Promise<TextInstanceOperatorLaunchConfig> => {
      const base = launchConfig(root, keys, await freePort(), memory, scopeId);
      return { ...base, quotation: { ...base.quotation, speakerId: base.contact.sender.id },
        choice: { ...base.choice, refs, disclosure: 'BOUND_ROUTE' } };
    };
    const launch = async (value: TextInstanceOperatorLaunchConfig) => {
      const before = beginRun.mock.callCount(), instance = await operator.launch(value);
      instances.push(instance);
      assert.equal(beginRun.mock.callCount(), before + 1);
      const call = beginRun.mock.calls[before]!, ticket = call.result;
      assert(ticket); assert.equal(call.error, undefined); assert.equal(ticket.id, instance.descriptor.scopeId);
      assert.equal(call.arguments[0].id, ticket.id); assert(call.this instanceof MemoryStore);
      assert.doesNotThrow(() => MemoryStore.prototype.validateRun.call(call.this, ticket));
      for (const prior of beginRun.mock.calls.slice(0, before)) {
        const priorTicket = prior.result; assert(priorTicket);
        assert.notStrictEqual(ticket, priorTicket, 'each open obtains a new native ticket');
        assert.notStrictEqual(call.this, prior.this, 'each open owns a new native store');
        assert.equal(ticket.id, priorTicket.id); assert(ticket.runtimeEpoch > priorTicket.runtimeEpoch);
        assert.throws(() => MemoryStore.prototype.validateRun.call(call.this, priorTicket), { code: 'STALE_RUN' });
      }
      assert.equal(instance.snapshot().live.state, 'AWAY');
      assert.equal(instance.snapshot().live.logicalPending, false); assert.equal(instance.snapshot().live.actualPending, false);
      return instance;
    };
    const initial = await config(), first = await launch(initial), inbox = first.inbox!;
    assert(initial.vault.maxCalls > 2, 'negative cases must retain an unconsumed request budget');
    const firstClient = tlsClient(t, initial.tls.port), firstSession = await login(firstClient, first.issuePairingCode);
    const sent = await receive(firstClient, firstSession, inputText);
    const received = inbox.received(); assert.equal(received.length, 1);
    const reference = received[0]!.reference;
    assert.equal(reference.transport, 'inbox'); assert.equal(reference.clientMessageId, sent.body.clientMessageId);
    const saved = inbox.save(reference);
    assert.equal(saved.result, 'COMMITTED'); assert.equal(saved.receipt.state, 'COMMITTED');
    assert.equal(saved.receipt.commitSequence, 1); assert.equal(saved.receipt.key, inboxKey(saved.receipt.identity));
    assert.deepEqual(saved.receipt.identity, {
      scope: { ...initial.scope.identity, scopeId: first.descriptor.scopeId,
        generation: beginRun.mock.calls[0]!.result!.generation, consentRevision: beginRun.mock.calls[0]!.result!.consentRevision },
      source: { senderId: initial.contact.sender.id, channelId: initial.contact.channel.id, serverEpoch: firstSession.epoch,
        sessionRef: `inbox:${reference.sessionRef}:${reference.messageId}` }, clientMessageId: sent.body.clientMessageId,
    });
    assert.deepEqual(inbox.received(), []); assert.deepEqual(first.recall(lookup), []);
    assert.equal(model.invocations, 0); assert.equal(first.snapshot().live.callsConsumed, 0);
    const selection: InboxQuoteSelection = { identity: saved.receipt.identity,
      original: { journalId: initial.inbox!.journalId, key: saved.receipt.key, commitSequence: saved.receipt.commitSequence },
      range: { unit: 'UTF8_BYTES', startInclusive: Buffer.byteLength(prefix),
        endExclusive: Buffer.byteLength(prefix + exactText) }, exactText };
    assert.notEqual(selection.range.startInclusive, prefix.length, 'the origin is a UTF-8 byte span');
    const verify = t.mock.method(TextInstanceInboxJournal.prototype, 'verifyCommittedUtf8Range');
    const preview = inbox.previewQuote(selection);
    assert.equal(preview.status, 'MATCH_AT_THIS_READ'); assert.equal(verify.mock.callCount(), 1);
    assert.deepEqual(first.recall(lookup), [], 'preview is not publication');
    const admitted = preview.admit();
    assert.equal(admitted.status, 'ADMITTED_AFTER_MATCH_AT_READ'); assert.equal(verify.mock.callCount(), 2);
    assert.deepEqual(first.recall(lookup), [], 'admission is not approval');

    // Negative 1: same native-id string and exact text still give manual B a different authority/source.
    const manual = { nativeId: inboxQuoteNativeId(selection.original, selection.range), exactText };
    const sourceB = first.admitSelected(manual), approvalB = first.approveQuote({ ...manual, sourceRef: sourceB });
    const memoryB = recalledQuote(first, approvalB, sourceB);
    assert.notDeepEqual(sourceB, admitted.sourceRef); assert.deepEqual(first.recall(lookup), [memoryB.record]);
    assert.throws(() => first.approveQuote({ ...manual, sourceRef: admitted.sourceRef }), { code: 'SOURCE_CHANGED' });
    assert.throws(() => Reflect.apply(admitted.approveQuote, null, [sourceB]), { code: 'INVALID_INPUT' });
    assert.equal(verify.mock.callCount(), 2);
    const approved = admitted.approveQuote();
    assert.equal(approved.status, 'APPROVED_AFTER_MATCH_AT_READ'); assert.equal(verify.mock.callCount(), 3);
    for (const call of verify.mock.calls) assert.deepEqual(call.arguments,
      [selection.identity, selection.original, selection.range, exactText]);
    const memoryA = recalledQuote(first, approved.receipt, admitted.sourceRef);
    assert.notEqual(memoryA.ref.id, memoryB.ref.id); assert.equal(first.recall(lookup).length, 2);
    assert.deepEqual(inbox.inspect().records.map(record => record.receipt), [saved.receipt]);
    assert.equal(model.invocations, 0); assert.equal(first.snapshot().live.callsConsumed, 0);
    // The current run's fixed empty grant cannot grow merely because A has been approved.
    assert.throws(() => first.select({ ...emptySlots(), goal: memoryA.ref }), { code: 'SELECTION_REFUSED' });
    assert.equal((await first.close()).physicalPendingAtClose, false);

    const reopened = await config(first.descriptor.scopeId, [memoryA.ref]);
    assert.deepEqual(reopened.authority, initial.authority); assert.deepEqual(reopened.vault, initial.vault);
    assert.deepEqual(reopened.scope.identity, initial.scope.identity); assert.equal(reopened.scope.scopeId, first.descriptor.scopeId);
    assert.equal(reopened.contact.routeLease, initial.contact.routeLease);
    assert.equal(reopened.inbox!.directory, initial.inbox!.directory); assert.equal(reopened.inbox!.journalId, initial.inbox!.journalId);
    assert.deepEqual(reopened.choice.refs, [memoryA.ref]); assert.equal(reopened.choice.disclosure, 'BOUND_ROUTE');
    const second = await launch(reopened);
    assert.deepEqual(recalledQuote(second, approved.receipt, admitted.sourceRef), memoryA);
    assert.equal(model.invocations, 0); assert.equal(second.snapshot().live.callsConsumed, 0);
    const client = tlsClient(t, reopened.tls.port), session = await login(client, second.issuePairingCode);
    assert.notEqual(session.epoch, firstSession.epoch);
    const stream = await client.events(session); streams.push(stream);
    const ready = await stream.next('READY');
    const selectedA = second.select({ ...emptySlots(), goal: memoryA.ref });
    const enterPending = second.consider({ requestId: enterId, selection: selectedA });
    await until(() => model.posts.length === 1);
    assert.equal(second.snapshot().live.logicalPending, true); assert.equal(second.snapshot().live.actualPending, true);
    assert.equal(second.snapshot().live.callsConsumed, 1); assert.equal(model.posts[0]!.response.bodyUsed, false);
    assertPrompt(model.posts[0]!.body, memoryA.ref, memoryB.ref, enterId, 'AWAY');
    model.posts[0]!.release();
    assert.deepEqual(await enterPending, { kind: 'DECIDED', cycleId: enterId, choice: 'ENTER', delivery: null });
    await until(() => !second.snapshot().live.actualPending);
    assert.equal(model.posts[0]!.response.bodyUsed, true); assert.equal(second.snapshot().live.logicalPending, false);
    assert.equal(second.snapshot().live.state, 'PARTICIPATING');
    assert.equal(stream.frames.filter(frame => frame.kind === 'PUBLIC_TEXT').length, 0);
    const publicPending = second.consider({ requestId: publicId, selection: selectedA });
    await until(() => model.posts.length === 2);
    assert.equal(second.snapshot().live.logicalPending, true); assert.equal(second.snapshot().live.actualPending, true);
    assert.equal(second.snapshot().live.callsConsumed, 2); assert.equal(model.posts[1]!.response.bodyUsed, false);
    assertPrompt(model.posts[1]!.body, memoryA.ref, memoryB.ref, publicId, 'PARTICIPATING');
    model.posts[1]!.release();
    const result = await publicPending;
    assert.equal(result.kind, 'DECIDED'); assert.equal(result.choice, 'PUBLIC_TEXT');
    assert.equal(result.cycleId, publicId); assert(result.delivery); assert.equal(result.delivery.kind, 'UNKNOWN');
    const originalResult = structuredClone(result);
    await until(() => !second.snapshot().live.actualPending);
    assert.equal(model.posts[1]!.response.bodyUsed, true); assert.equal(second.snapshot().live.logicalPending, false);
    const frame = await stream.next('PUBLIC_TEXT');
    assert.equal(frame.text, exactText); assert.equal(frame.serverEpoch, session.epoch);
    assert.equal(frame.roomEpoch, ready.roomEpoch); assert.equal(frame.streamId, ready.streamId);
    assert.equal(frame.operationId, result.delivery.operationId);
    assert.equal(stream.frames.filter(value => value.kind === 'PUBLIC_TEXT').length, 1);
    assert.deepEqual(second.reconcileReceipt(publicId), { kind: 'UNCHANGED',
      receipt: { state: 'taken', reserved: true, deliveryId: frame.operationId } });
    const authority = LocalSqliteAuthority.open(initial.authority);
    try {
      const beforeAck = authority.inspect(VAULT_ID);
      const ack = await client.call('POST', '/api/live/acks', session, { version: 1, serverEpoch: frame.serverEpoch,
        roomEpoch: frame.roomEpoch, streamId: frame.streamId, operationId: frame.operationId, ackNonce: frame.ackNonce });
      assert.equal(ack.status, 200);
      assert.deepEqual(ack.body, { version: 1, kind: 'CLIENT_REPORTED_RECEIVED', serverEpoch: frame.serverEpoch,
        roomEpoch: frame.roomEpoch, operationId: frame.operationId });
      assert.deepEqual(authority.inspect(VAULT_ID), beforeAck, 'client ACK alone is not a durable commit');
      assert.deepEqual(result, originalResult, 'the original UNKNOWN offer is immutable');
      assert.deepEqual(second.reconcileReceipt(publicId), { kind: 'ACKNOWLEDGED',
        receipt: { state: 'acknowledged', reserved: true, deliveryId: frame.operationId } });
      assert.notDeepEqual(authority.inspect(VAULT_ID), beforeAck, 'explicit reconciliation advances the durable authority');
    } finally { authority.close(); }
    const acknowledged = { kind: 'ACKNOWLEDGED', receipt: { state: 'acknowledged', reserved: true, deliveryId: frame.operationId } };
    for (const requestId of [enterId, publicId]) assertDuplicateRefused(await second.consider({ requestId, selection: selectedA }));
    assert.equal(model.invocations, 2); assert.equal(second.snapshot().live.callsConsumed, 2);
    assert.deepEqual(result, originalResult); assert.equal(second.snapshot().live.actualPending, false);
    stream.expectEnd(); assert.equal((await second.close()).physicalPendingAtClose, false);
    await until(() => stream.ended());

    // Negative 2: reopen keeps A readable but neither its old grant nor its old current handle survives.
    const noGrant = await config(first.descriptor.scopeId), third = await launch(noGrant);
    assert.deepEqual(noGrant.choice.refs, []); assert.deepEqual(recalledQuote(third, approved.receipt, admitted.sourceRef), memoryA);
    assert.deepEqual(third.reconcileReceipt(publicId), acknowledged);
    const emptySelection = third.select(emptySlots());
    assert.deepEqual(await third.consider({ requestId: 'synthetic-old-run-selection', selection: selectedA }),
      { kind: 'NOT_STARTED', code: 'AUTHORITY_DENIED' });
    assertDuplicateRefused(await third.consider({ requestId: publicId, selection: emptySelection }));
    assert.throws(() => third.select({ ...emptySlots(), goal: memoryA.ref }), { code: 'SELECTION_REFUSED' });
    assert.equal(model.invocations, 2); assert.equal(third.snapshot().live.callsConsumed, 2);
    assert(third.snapshot().live.callsConsumed < noGrant.vault.maxCalls);

    const { identity, original, range } = selection;
    third.inbox!.withdrawQuote({ identity, original, range, sourceRef: admitted.sourceRef });
    assert.equal(third.snapshot().state, 'RUN_ENDED');
    assert.deepEqual(await third.consider({ requestId: 'synthetic-withdrawn-cache', selection: selectedA }),
      { kind: 'NOT_STARTED', code: 'CLOSED' });
    assert.deepEqual(third.reconcileReceipt(publicId), acknowledged); assert.deepEqual(result, originalResult);
    assert.equal((await third.close()).physicalPendingAtClose, false);

    // Negative 3: even explicitly regranting old A cannot resurrect it; same-text B remains readable.
    const oldGrant = await config(first.descriptor.scopeId, [memoryA.ref]), fourth = await launch(oldGrant);
    assert.deepEqual(oldGrant.choice.refs, [memoryA.ref]); assert.equal(oldGrant.choice.disclosure, 'BOUND_ROUTE');
    assert.deepEqual(fourth.recall(lookup), [memoryB.record]);
    assert.deepEqual(recalledQuote(fourth, approvalB, sourceB), memoryB);
    assert.deepEqual(fourth.reconcileReceipt(publicId), acknowledged);
    const finalClient = tlsClient(t, oldGrant.tls.port), finalSession = await login(finalClient, fourth.issuePairingCode);
    const finalStream = await finalClient.events(finalSession); streams.push(finalStream); await finalStream.next('READY');
    const finalEmpty = fourth.select(emptySlots());
    for (const requestId of [enterId, publicId]) assertDuplicateRefused(await fourth.consider({ requestId, selection: finalEmpty }));
    assert.throws(() => fourth.select({ ...emptySlots(), goal: memoryA.ref }), { code: 'SELECTION_REFUSED' });
    assert.deepEqual(await fourth.consider({ requestId: 'synthetic-reopened-withdrawn-cache', selection: selectedA }),
      { kind: 'NOT_STARTED', code: 'AUTHORITY_DENIED' });
    assert.equal(fourth.snapshot().state, 'OPEN'); assert.equal(fourth.snapshot().live.callsConsumed, 2);
    assert(fourth.snapshot().live.callsConsumed < oldGrant.vault.maxCalls);
    assert.equal(fourth.snapshot().live.logicalPending, false); assert.equal(fourth.snapshot().live.actualPending, false);
    assert.equal(model.invocations, 2); assert.equal(model.posts.length, 2);
    assert.deepEqual(fourth.reconcileReceipt(publicId), acknowledged); assert.deepEqual(result, originalResult);
    assert.equal(stream.frames.filter(value => value.kind === 'PUBLIC_TEXT').length, 1);
    assert.equal(finalStream.frames.filter(value => value.kind === 'PUBLIC_TEXT').length, 0);
    finalStream.expectEnd(); assert.equal((await fourth.close()).physicalPendingAtClose, false);
    await until(() => finalStream.ended());
    assert.equal(finalStream.frames.filter(value => value.kind === 'PUBLIC_TEXT').length, 0);
    assert.equal(beginRun.mock.callCount(), 4);
  });
