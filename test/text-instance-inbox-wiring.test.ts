import assert from 'node:assert/strict';
import { createHash, randomUUID } from 'node:crypto';
import { existsSync, mkdirSync } from 'node:fs';
import { join } from 'node:path';
import { test } from 'node:test';
import type { InboxIdentity } from '../src/text-instance-inbox-journal.ts';
import type { TextInstanceOperatorLaunchConfig } from '../src/text-instance-operator.ts';
import { createTextInstanceOperator } from '../src/text-instance-operator.ts';
import type { ChatInputReference } from '../src/chat-http-service.ts';
import { MemoryStore } from '../src/store.ts';
import { CoreError } from '../src/validation.ts';
import { emptySlots, until, assertDuplicateRefused, rejectsWith } from './fixtures/text-instance-launcher-child.ts';
import { disk, fixture, injectInboxCommitResultLoss, login, operatorConfig, receive, tlsClient } from './fixtures/text-instance-inbox-wiring.ts';

const code = (expected: string) => (error: unknown): boolean => (error as { code?: string }).code === expected;

test('inbox wiring: closed optional configuration is checked before listener, vault or journal effects', async t => {
  const f = await fixture(t), config = await f.config(), before = disk(f.root);
  let touched = 0;
  const accessor = Object.defineProperty({ ...config.inbox }, 'ttlMs', { enumerable: true, get() { touched++; return 1; } });
  for (const inbox of [null, undefined, {}, accessor, new Proxy(config.inbox!, {}), { ...config.inbox, extra: true },
    { ...config.inbox, mode: 'auto' }, { ...config.inbox, ttlMs: 0 }, { ...config.inbox, ttlMs: 86_400_001 },
    { ...config.inbox, journalId: '../wrong' }, { ...config.inbox, directory: '.' },
    { ...config.inbox, directory: join(f.root, 'not-provisioned') }]) {
    await assert.rejects(f.launch({ ...config, inbox } as TextInstanceOperatorLaunchConfig), rejectsWith('INVALID_CONFIG'));
    assert.deepEqual(disk(f.root), before);
  }
  const sync = join(f.root, 'OneDrive - synthetic'); mkdirSync(sync);
  await assert.rejects(f.launch({ ...config, inbox: { ...config.inbox!, directory: sync } }), rejectsWith('INVALID_CONFIG'));
  await assert.rejects(f.launch({ ...config, contact: { ...config.contact, sender: { id: 'valid/http-id', displayName: 'Synthetic' } } }), rejectsWith('INVALID_CONFIG'));
  assert.equal(touched, 0); assert.equal(existsSync(join(f.root, 'vault')), false);
  const { inbox: _inbox, ...without } = config;
  const disabled = await f.launch(without);
  assert.equal(disabled.inbox, null); assert.equal(existsSync(join(f.root, 'inbox', 'text-instance-inbox.sqlite')), false);
  await assert.rejects(disabled.considerInbox({ requestId: 'disabled', selection: disabled.select(emptySlots()) }, {} as InboxIdentity), code('INBOX_DISABLED'));
});

test('inbox wiring: authenticated ordinary and live receipt are volatile; save binds actual data and preserves dedup across sessions', async t => {
  const f = await fixture(t), config = await f.config(), instance = await f.launch(config), inbox = instance.inbox!;
  const client = tlsClient(t, config.tls.port), session = await login(client, () => instance.issuePairingCode());
  const stream = await client.events(session), ready = await stream.next('READY');
  const before = disk(f.root), id = randomUUID();
  const letter = await receive(client, session, 'Synthetic exact letter\nSecond line.', 'inbox', undefined, id);
  const live = await receive(client, session, 'Synthetic exact live input', 'live', ready, id);
  assert.deepEqual(disk(f.root), before); assert.equal(f.model.bodies.length, 0);
  const received = inbox.received(); assert.equal(received.length, 2);
  assert(!JSON.stringify(received).includes('Synthetic exact'));
  for (const reference of [
    { ...received[0]!.reference, transport: 'live' }, { ...received[0]!.reference, serverEpoch: randomUUID() },
    { ...received[0]!.reference, sessionRef: randomUUID() }, { ...received[0]!.reference, messageId: randomUUID() },
    { ...received[0]!.reference, text: 'CALLER_CANNOT_SUPPLY_TEXT' },
  ]) assert.throws(() => inbox.save(reference as ChatInputReference));
  assert.equal(inbox.received().length, 2);
  const committed = received.map(item => inbox.save(item.reference));
  assert.equal(inbox.received().length, 0);
  assert.throws(() => inbox.save(received[0]!.reference), code('NOT_FOUND'));
  const saved = inbox.inspect().records;
  assert.deepEqual(saved.map(item => item.input!.text), [letter.body.text, live.body.text]);
  for (const [index, record] of saved.entries()) {
    const metadata = received[index]!, source = record.input!.source;
    assert.equal(source.senderId, config.contact.sender.id); assert.equal(source.channelId, config.contact.channel.id);
    assert.equal(source.serverEpoch, session.epoch); assert.equal(record.input!.receivedAt, metadata.acceptedAt);
    assert(source.sessionRef.includes(metadata.reference.sessionRef)); assert(source.sessionRef.includes(metadata.reference.messageId));
    if (index === 1) assert(source.sessionRef.includes(String(ready.roomEpoch)));
    for (const secret of [session.cookie.split('=')[1]!, session.csrf]) {
      assert(!JSON.stringify(saved).includes(secret));
      assert(!JSON.stringify(saved).includes(createHash('sha256').update(secret).digest('base64url')));
    }
  }
  stream.expectEnd(); instance.revokeSessions();
  const next = await login(client, () => instance.issuePairingCode());
  assert.notEqual(next.cookie, session.cookie);
  const duplicate = await client.call('POST', '/api/inbox', next, letter.body);
  assert.equal(duplicate.status, 200); assert.deepEqual(duplicate.body, letter.receipt);
  assert.equal(inbox.received().length, 0); assert.deepEqual(inbox.inspect().records, saved);
  assert.equal((await client.call('POST', '/api/inbox', next, { ...letter.body, text: 'CONFLICT' })).status, 409);
  await receive(client, next, 'Synthetic new session');
  assert.notEqual(inbox.received()[0]!.reference.sessionRef, received[0]!.reference.sessionRef);
  assert.equal(f.model.bodies.length, 0); assert.equal(committed[0]!.receipt.state, 'COMMITTED');
});

test('inbox wiring: selection lasts one existing cycle; CONSUMED precedes model and unselected RAM is untouched', async t => {
  const f = await fixture(t), config = await f.config(), instance = await f.launch(config), inbox = instance.inbox!;
  const client = tlsClient(t, config.tls.port), session = await login(client, () => instance.issuePairingCode());
  await receive(client, session, 'Synthetic durable body');
  const identity = inbox.save(inbox.received()[0]!.reference).receipt.identity;
  await f.cycle(instance, 'ENTER', identity);
  assert.equal(f.model.input(0), null); assert.equal(inbox.inspect().records[0]!.receipt.state, 'COMMITTED');
  await f.cycle(instance, 'SILENT');
  assert.equal(f.model.input(1), null); assert.equal(inbox.inspect().records[0]!.receipt.state, 'COMMITTED');
  const stream = await client.events(session), ready = await stream.next('READY');
  await receive(client, session, 'Synthetic unselected RAM', 'live', ready);
  const selection = instance.select(emptySlots());
  assert.deepEqual(await instance.considerInbox({ requestId: '', selection }, identity), { kind: 'NOT_STARTED', code: 'INVALID_REQUEST' });
  assert.equal((await instance.considerInbox({ requestId: 'invalid-pws', selection: { version: 1 } }, identity)).kind, 'NOT_STARTED');
  assert.equal(inbox.inspect().records[0]!.receipt.state, 'COMMITTED');
  await f.cycle(instance, 'SILENT', undefined, 'duplicate-request');
  await receive(client, session, 'Synthetic second unselected RAM', 'live', ready);
  assertDuplicateRefused(await instance.considerInbox({ requestId: 'duplicate-request', selection: instance.select(emptySlots()) }, identity));
  assert.equal(inbox.inspect().records[0]!.receipt.state, 'COMMITTED');
  f.model.plans.push({ choice: 'SILENT', beforeReply() { assert.equal(inbox.inspect().records[0]!.receipt.state, 'CONSUMED'); } });
  const consume = await instance.considerInbox({ requestId: 'explicit-consume', selection: instance.select(emptySlots()) }, identity);
  assert.equal(consume.kind, 'DECIDED'); await until(() => !instance.snapshot().live.actualPending);
  const input = f.model.input(3) as { kind: string; input: { text: string; source: InboxIdentity['source'] } };
  assert.equal(input.kind, 'DURABLE_INBOX_INPUT'); assert.equal(input.input.text, 'Synthetic durable body');
  assert.deepEqual(input.input.source, identity.source); assert.equal(inbox.received().length, 1);
  const calls = f.model.bodies.length;
  assert.equal((await instance.considerInbox({ requestId: 'cannot-reuse', selection: instance.select(emptySlots()) }, identity)).kind, 'NOT_STARTED');
  assert.equal(f.model.bodies.length, calls);
  await f.cycle(instance, 'SILENT');
  assert.equal((f.model.input(4) as { text: string }).text, 'Synthetic second unselected RAM');
  assert.equal(inbox.received().length, 0);
  stream.expectEnd();
});

test('inbox wiring: current source, scope and transport namespace are exact; reopen restores neither auth nor grants', async t => {
  const f = await fixture(t), config = await f.config(), first = await f.launch(config);
  const client = tlsClient(t, config.tls.port), session = await login(client, () => first.issuePairingCode());
  await receive(client, session, 'Synthetic saved source');
  const saved = first.inbox!.save(first.inbox!.received()[0]!.reference), identity = saved.receipt.identity;
  await first.close();
  const open = await f.config(first.descriptor.scopeId), instance = await f.launch(open), reopened = tlsClient(t, open.tls.port);
  assert.equal(instance.snapshot().live.state, 'AWAY'); assert.equal(f.model.bodies.length, 0);
  const anonymous = await reopened.call('GET', '/api/session', session);
  assert.equal(anonymous.body.state, 'anonymous'); assert.notEqual(anonymous.body.serverEpoch, session.epoch);
  assert.equal((await reopened.call('POST', '/api/inbox', session, { version: 1, serverEpoch: session.epoch,
    clientMessageId: randomUUID(), text: 'STALE' })).status, 401);
  assert.deepEqual(instance.inbox!.inspect().records[0]!.receipt, saved.receipt);
  await f.cycle(instance, 'ENTER');
  for (const wrong of [{ ...identity, scope: { ...identity.scope, consentRevision: identity.scope.consentRevision + 1 } },
    { ...identity, source: { ...identity.source, senderId: 'wrong' } },
    { ...identity, source: { ...identity.source, channelId: 'wrong' } },
    { ...identity, source: { ...identity.source, sessionRef: 'unknown-namespace' } }]) {
    await assert.rejects(instance.considerInbox({ requestId: randomUUID(), selection: instance.select(emptySlots()) }, wrong), code('BINDING_MISMATCH'));
  }
  const wrongEpoch = { ...identity, source: { ...identity.source, serverEpoch: randomUUID() } };
  assert.equal((await instance.considerInbox({ requestId: 'wrong-epoch', selection: instance.select(emptySlots()) }, wrongEpoch)).kind, 'NOT_STARTED');
  assert.equal(instance.inbox!.inspect().records[0]!.receipt.state, 'COMMITTED');
  await instance.close();
  const wrongSource = await f.launch({ ...await f.config(first.descriptor.scopeId), contact: { ...open.contact,
    sender: { id: 'wrong', displayName: 'Synthetic wrong' } } });
  assert.throws(() => wrongSource.inbox!.inspect(), code('BINDING_MISMATCH')); await wrongSource.close();
  const denied = await f.launch({ ...await f.config(first.descriptor.scopeId), contact: { ...open.contact, takeInput: false } });
  await f.cycle(denied, 'ENTER');
  assert.equal((await denied.considerInbox({ requestId: 'take-denied', selection: denied.select(emptySlots()) }, identity)).kind, 'NOT_STARTED');
  assert.equal(denied.inbox!.inspect().records[0]!.receipt.state, 'COMMITTED');
});

for (const kind of ['CONSUMED', 'REVOKED', 'EXPIRED'] as const) test(`inbox wiring: ${kind} is terminal across reopen and never refunds its retained slot`, async t => {
  const f = await fixture(t), config = await f.config(), instance = await f.launch(config), inbox = instance.inbox!;
  const client = tlsClient(t, config.tls.port), session = await login(client, () => instance.issuePairingCode());
  await receive(client, session, `Synthetic terminal ${kind}`);
  const saved = inbox.save(inbox.received()[0]!.reference), identity = saved.receipt.identity;
  const originalNow = Date.now;
  if (kind === 'EXPIRED') t.mock.method(Date, 'now', () => saved.receipt.expiresAt + 1);
  const disposition = { kind, operationId: randomUUID() };
  const disposed = inbox.dispose(identity, disposition);
  assert.equal(disposed.receipt.state, kind);
  assert.equal(inbox.dispose(identity, disposition).result, 'ALREADY_DISPOSED');
  assert.throws(() => inbox.dispose(identity, { kind, operationId: randomUUID() }), code('TERMINAL_CONFLICT'));
  assert.equal(inbox.inspect().records.length, 1); assert.equal(inbox.inspect().records[0]!.input, null);
  await instance.close();
  const reopened = await f.launch(await f.config(instance.descriptor.scopeId));
  assert.equal(reopened.inbox!.inspect().records[0]!.receipt.state, kind);
  await f.cycle(reopened, 'ENTER');
  assert.equal((await reopened.considerInbox({ requestId: randomUUID(), selection: reopened.select(emptySlots()) }, identity)).kind, 'NOT_STARTED');
  assert.equal(f.model.bodies.length, 1); assert.equal(reopened.inbox!.inspect().records.length, 1);
  await reopened.close(); Date.now = originalNow;
});

test('inbox wiring: elapsed input is withheld without inference or an implicit terminal write', async t => {
  const f = await fixture(t), config = await f.config(), instance = await f.launch(config), inbox = instance.inbox!;
  const client = tlsClient(t, config.tls.port), session = await login(client, () => instance.issuePairingCode());
  await receive(client, session, 'Synthetic expiry');
  const saved = inbox.save(inbox.received()[0]!.reference), originalNow = Date.now;
  t.mock.method(Date, 'now', () => saved.receipt.expiresAt);
  const before = disk(join(f.root, 'inbox')), expired = inbox.inspect().records[0]!;
  assert.equal(expired.expired, true); assert.equal(expired.input, null); assert.equal(expired.receipt.state, 'COMMITTED');
  assert.deepEqual(disk(join(f.root, 'inbox')), before);
  assert.throws(() => inbox.dispose(saved.receipt.identity, { kind: 'CONSUMED', operationId: randomUUID() }), code('EXPIRED'));
  inbox.dispose(saved.receipt.identity, { kind: 'EXPIRED', operationId: randomUUID() });
  assert.equal(f.model.bodies.length, 0); await instance.close(); Date.now = originalNow;
});

test('inbox wiring: BUSY, pause and resume retain no choice; a saved live input cannot also be taken from RAM', async t => {
  const f = await fixture(t), config = await f.config(), instance = await f.launch(config), inbox = instance.inbox!;
  const client = tlsClient(t, config.tls.port), session = await login(client, () => instance.issuePairingCode());
  const stream = await client.events(session), ready = await stream.next('READY');
  await receive(client, session, 'Synthetic saved live', 'live', ready);
  const reference = inbox.received()[0]!.reference, identity = inbox.save(reference).receipt.identity;
  await f.cycle(instance, 'ENTER');
  const selected = instance.select(emptySlots());
  f.model.plans.push({ choice: 'SILENT', hold: true });
  const held = instance.consider({ requestId: 'busy-holder', selection: selected });
  await until(() => f.model.releases.length === 1);
  assert.deepEqual(await instance.considerInbox({ requestId: 'busy-selected', selection: selected }, identity), { kind: 'NOT_STARTED', code: 'BUSY' });
  assert.equal(f.model.input(1), null); assert.equal(inbox.inspect().records[0]!.receipt.state, 'COMMITTED');
  instance.pause();
  assert.deepEqual(await instance.considerInbox({ requestId: 'paused-selected', selection: selected }, identity), { kind: 'NOT_STARTED', code: 'PAUSED' });
  assert.equal((await held).kind, 'UNKNOWN'); f.model.releases.shift()!();
  await until(() => !instance.snapshot().live.actualPending);
  instance.resume(); await f.cycle(instance, 'ENTER'); await f.cycle(instance, 'SILENT');
  assert.equal(f.model.input(3), null); assert.equal(inbox.inspect().records[0]!.receipt.state, 'COMMITTED');
  await f.cycle(instance, 'SILENT', identity); await f.cycle(instance, 'SILENT');
  assert.equal(f.model.input(5), null); assert.throws(() => inbox.save(reference), code('NOT_FOUND'));
  assert.equal(inbox.inspect().records[0]!.receipt.state, 'CONSUMED'); stream.expectEnd();
});

for (const fault of ['generation', 'consentRevision', 'run'] as const) test(`inbox wiring: current ${fault} denial fences access and the launched run`, async t => {
  const f = await fixture(t), config = await f.config(), instance = await f.launch(config), inbox = instance.inbox!;
  const client = tlsClient(t, config.tls.port), session = await login(client, () => instance.issuePairingCode());
  await receive(client, session, 'Synthetic fenced input');
  const identity = inbox.save(inbox.received()[0]!.reference).receipt.identity;
  const selection = instance.select(emptySlots()), scope = MemoryStore.prototype.scope;
  if (fault === 'run') t.mock.method(MemoryStore.prototype, 'validateRun', () => { throw new CoreError('STALE_RUN'); });
  else t.mock.method(MemoryStore.prototype, 'scope', function(this: MemoryStore, id: string) {
    const value = scope.call(this, id); return { ...value, [fault]: value[fault] + 1 };
  });
  assert.throws(() => inbox.inspect()); assert.equal(instance.snapshot().state, 'RUN_ENDED');
  assert.equal((await instance.considerInbox({ requestId: 'fenced', selection }, identity)).kind, 'NOT_STARTED');
  assert.throws(() => inbox.received()); assert.equal(f.model.bodies.length, 0);
  t.mock.restoreAll(); await instance.close();
});

test('inbox wiring: source revocation ends the run and invalidates an already consumed in-flight body', async t => {
  const f = await fixture(t), config = await f.config(), instance = await f.launch(config), inbox = instance.inbox!;
  const client = tlsClient(t, config.tls.port), session = await login(client, () => instance.issuePairingCode());
  const source = instance.admitSelected({ nativeId: 'synthetic-source', exactText: 'Synthetic quotation' });
  await receive(client, session, 'Synthetic revoke while consumed');
  const identity = inbox.save(inbox.received()[0]!.reference).receipt.identity;
  await f.cycle(instance, 'ENTER');
  f.model.plans.push({ choice: 'SILENT', hold: true });
  const pending = instance.considerInbox({ requestId: 'revoke-after-consume', selection: instance.select(emptySlots()) }, identity);
  await until(() => f.model.releases.length === 1);
  assert.equal(inbox.inspect().records[0]!.receipt.state, 'CONSUMED');
  instance.revokeSource({ nativeId: 'synthetic-source', sourceRef: source });
  assert.equal(instance.snapshot().state, 'RUN_ENDED'); assert.equal((await pending).kind, 'UNKNOWN');
  assert.throws(() => inbox.inspect()); f.model.releases.shift()!();
  await until(() => !instance.snapshot().live.actualPending); await instance.close();
  const next = await f.launch(await f.config(instance.descriptor.scopeId));
  assert.equal(next.inbox!.inspect().records[0]!.receipt.state, 'CONSUMED');
});

for (const settled of [false, true]) test(`inbox wiring: commit-result loss (${settled ? 'after' : 'before'} commit) quarantines RAM and fences the instance`, async t => {
  const f = await fixture(t), config = await f.config(), instance = await f.launch(config), inbox = instance.inbox!;
  const client = tlsClient(t, config.tls.port), session = await login(client, () => instance.issuePairingCode());
  const stream = await client.events(session), ready = await stream.next('READY');
  await receive(client, session, 'Synthetic commit result loss', 'live', ready);
  const reference = inbox.received()[0]!.reference, fault = injectInboxCommitResultLoss(t.mock, settled);
  try { stream.expectEnd(); assert.throws(() => inbox.save(reference), code('COMMIT_UNKNOWN')); }
  finally { t.mock.restoreAll(); }
  assert.deepEqual(fault(), { insertPreparations: 1, injections: 1, completedCommits: settled ? 1 : 0, transactionAtFault: !settled });
  assert.equal(instance.snapshot().state, 'RUN_ENDED');
  assert.throws(() => inbox.received()); assert.throws(() => inbox.inspect());
  assert.equal(f.model.bodies.length, 0); await instance.close();
  const reopened = await f.launch(await f.config(instance.descriptor.scopeId));
  assert.equal(reopened.inbox!.inspect().records.length, settled ? 1 : 0);
  assert.equal(reopened.inbox!.received().length, 0); assert.equal(f.model.bodies.length, 0);
});

test('inbox wiring: original operator RawTextPort stays held through close and unsettled cancellation', async t => {
  const f = await fixture(t), config = await f.config();
  let calls = 0, releaseFetch!: (response: Response) => void, releaseCancel!: () => void, cancelled = false;
  const cancellation = new Promise<void>(resolve => { releaseCancel = resolve; });
  const operator = createTextInstanceOperator(operatorConfig('http://127.0.0.1:1/v1/chat/completions'), {
    fetch: (() => {
      calls++;
      if (calls === 1) return Promise.resolve(new Response(JSON.stringify({ choices: [{ index: 0,
        message: { role: 'assistant', content: '{"version":1,"choice":"ENTER"}' }, finish_reason: 'stop' }] }),
      { headers: { 'content-type': 'application/json' } }));
      return new Promise<Response>(resolve => { releaseFetch = resolve; });
    }) as typeof fetch,
  });
  const instance = await operator.launch(config); t.after(() => instance.close());
  const client = tlsClient(t, config.tls.port), session = await login(client, () => instance.issuePairingCode());
  await receive(client, session, 'Synthetic held input');
  const identity = instance.inbox!.save(instance.inbox!.received()[0]!.reference).receipt.identity;
  await instance.consider({ requestId: 'enter-held', selection: instance.select(emptySlots()) });
  await until(() => !instance.snapshot().live.actualPending);
  const pending = instance.considerInbox({ requestId: 'selected-held', selection: instance.select(emptySlots()) }, identity);
  await until(() => calls === 2); assert.equal(instance.inbox!.inspect().records[0]!.receipt.state, 'CONSUMED');
  assert.equal((await instance.close()).physicalPendingAtClose, true); assert.equal((await pending).kind, 'UNKNOWN');
  const reopen = await f.config(instance.descriptor.scopeId), before = disk(f.root);
  await assert.rejects(operator.launch(reopen), rejectsWith('RAW_HELD')); assert.deepEqual(disk(f.root), before);
  releaseFetch(new Response(new ReadableStream<Uint8Array>({ cancel() { cancelled = true; return cancellation; } }),
    { headers: { 'content-type': 'application/json' } }));
  await until(() => cancelled); await assert.rejects(operator.launch(reopen), rejectsWith('RAW_HELD'));
  releaseCancel(); await until(() => !instance.snapshot().live.actualPending);
  const next = await operator.launch(reopen); t.after(() => next.close());
  assert.equal(next.inbox!.inspect().records[0]!.receipt.state, 'CONSUMED'); assert.equal(next.snapshot().live.callsConsumed, 2);
  assertDuplicateRefused(await next.consider({ requestId: 'selected-held', selection: next.select(emptySlots()) }));
  assert.equal(calls, 2); await next.close();
});
