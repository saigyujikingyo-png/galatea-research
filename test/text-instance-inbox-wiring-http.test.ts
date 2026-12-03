import assert from 'node:assert/strict';
import { createHash, randomUUID } from 'node:crypto';
import { createServer } from 'node:https';
import type { Duplex } from 'node:stream';
import { test } from 'node:test';
import type { TestContext } from 'node:test';
import { createChatHttpService } from '../src/chat-http-service.ts';
import type { ChatInputReference } from '../src/chat-http-service.ts';
import { CERT, KEY, freePort } from './fixtures/text-instance-launcher-child.ts';
import { login, receive, tlsClient } from './fixtures/text-instance-inbox-wiring.ts';

async function transport(t: TestContext) {
  const port = await freePort(), sender = { id: 'synthetic-sender', displayName: 'Synthetic sender' },
    channel = { id: 'synthetic-channel', displayName: 'Synthetic channel' };
  const service = createChatHttpService({ publicOrigin: `https://localhost:${port}`, sender, channel });
  const live = service.owner.bindLive({ run: { id: 'synthetic-run', generation: 0, consentRevision: 0, runtimeEpoch: 0, artifactId: null },
    routeLease: 'synthetic-route', readCurrent: binding => ({ kind: 'current', binding }) });
  const sockets = new Set<Duplex>(), server = createServer({ key: KEY, cert: CERT }, service.handler);
  server.on('connection', socket => { sockets.add(socket); socket.once('close', () => sockets.delete(socket)); });
  await new Promise<void>(resolve => server.listen(port, '127.0.0.1', resolve));
  t.after(async () => {
    service.owner.close(); for (const socket of sockets) socket.destroy();
    await new Promise<void>(resolve => server.close(() => resolve()));
  });
  const client = tlsClient(t, port), session = await login(client, () => service.owner.issuePairingCode());
  return { service, live, client, session, sender, channel };
}

test('inbox wiring HTTP: trusted metadata has fresh nonsecret provenance and transfer preserves original receipt dedup', async t => {
  const f = await transport(t), owner = f.service.owner, id = randomUUID();
  assert.deepEqual(Object.keys(owner), ['issuePairingCode', 'revokeSessions', 'close']);
  const original = await receive(f.client, f.session, 'Synthetic original body\nExact.', 'inbox', undefined, id);
  const metadata = owner.receivedInputs()[0]!;
  assert.equal(metadata.reference.transport, 'inbox'); assert.equal(metadata.reference.roomEpoch, null);
  assert.deepEqual(metadata.sender, f.sender); assert.deepEqual(metadata.channel, f.channel);
  assert.equal(metadata.reference.messageId, original.receipt.messageId); assert.equal(metadata.acceptedAt, original.receipt.acceptedAt);
  assert.match(metadata.reference.sessionRef, /^[a-f0-9-]{36}$/); assert(!JSON.stringify(metadata).includes(original.body.text));
  for (const secret of [f.session.cookie.split('=')[1]!, f.session.csrf]) {
    assert(!JSON.stringify(metadata).includes(secret));
    assert(!JSON.stringify(metadata).includes(createHash('sha256').update(secret).digest('base64url')));
  }
  for (const key of ['serverEpoch', 'sessionRef', 'messageId', 'clientMessageId'] as const)
    assert.equal(owner.transferInput({ ...metadata.reference, [key]: randomUUID() }), null);
  let traps = 0;
  const getter = Object.defineProperty({ ...metadata.reference }, 'messageId', { enumerable: true, get() { traps++; return id; } });
  for (const invalid of [getter, new Proxy(metadata.reference, {}), { ...metadata.reference, text: 'CALLER_TEXT' },
    { ...metadata.reference, senderId: 'CALLER_IDENTITY' }]) assert.throws(() => owner.transferInput(invalid as ChatInputReference));
  assert.equal(traps, 0); assert.equal(owner.receivedInputs().length, 1);
  owner.revokeSessions();
  const next = await login(f.client, () => owner.issuePairingCode());
  const duplicate = await f.client.call('POST', '/api/inbox', next, original.body);
  assert.equal(duplicate.status, 200); assert.deepEqual(duplicate.body, original.receipt);
  assert.deepEqual(owner.receivedInputs()[0], metadata);
  const taken = owner.transferInput(metadata.reference)!;
  assert.equal(taken.text, original.body.text); assert.deepEqual(taken.reference, metadata.reference);
  assert.equal(owner.transferInput(metadata.reference), null); assert.deepEqual(owner.receivedInputs(), []);
  assert.deepEqual((await f.client.call('POST', '/api/inbox', next, original.body)).body, original.receipt);
  assert.equal((await f.client.call('POST', '/api/inbox', next, { ...original.body, text: 'CONFLICT' })).status, 409);
  await receive(f.client, next, 'Synthetic next session');
  assert.notEqual(owner.receivedInputs()[0]!.reference.sessionRef, metadata.reference.sessionRef);
});

test('inbox wiring HTTP: live and letter namespaces remain separate and RAM cannot take a transferred live body', async t => {
  const f = await transport(t), owner = f.service.owner, stream = await f.client.events(f.session), ready = await stream.next('READY');
  const id = randomUUID();
  await receive(f.client, f.session, 'Synthetic letter namespace', 'inbox', undefined, id);
  const original = await receive(f.client, f.session, 'Synthetic live namespace', 'live', ready, id);
  const [letter, live] = owner.receivedInputs(); assert(letter && live);
  assert.equal(letter.reference.sessionRef, live.reference.sessionRef);
  assert.equal(live.reference.roomEpoch, ready.roomEpoch);
  assert.equal(owner.transferInput({ ...live.reference, transport: 'inbox', roomEpoch: null }), null);
  assert.equal(owner.transferInput({ ...letter.reference, transport: 'live', roomEpoch: String(ready.roomEpoch) }), null);
  assert.equal(owner.transferInput(live.reference)!.text, original.body.text);
  assert.equal(f.live.takeInput(), null); assert.equal(owner.receivedInputs().length, 1);
  assert.equal(owner.transferInput(letter.reference)!.text, 'Synthetic letter namespace');
  assert.deepEqual((await f.client.call('POST', '/api/live/messages', f.session, original.body)).body, original.receipt);
  assert.equal(f.live.takeInput(), null);
  await receive(f.client, f.session, 'Synthetic ordinary take', 'live', ready);
  const untaken = owner.receivedInputs()[0]!.reference;
  assert.equal(f.live.takeInput()!.text, 'Synthetic ordinary take');
  assert.equal(owner.transferInput(untaken), null); assert.equal(owner.receivedInputs().length, 0);
  stream.expectEnd();
});

test('inbox wiring HTTP: authentication, CSRF and stream checks precede discoverability; close invalidates local access', async t => {
  const f = await transport(t), owner = f.service.owner;
  const body = { version: 1, serverEpoch: f.session.epoch, clientMessageId: randomUUID(), text: 'Synthetic refused' };
  assert.equal((await f.client.call('POST', '/api/inbox', undefined, body)).status, 401);
  assert.equal((await f.client.call('POST', '/api/inbox', { ...f.session, csrf: 'A'.repeat(43) }, body)).status, 403);
  assert.equal((await f.client.call('POST', '/api/inbox', f.session, { ...body, senderId: 'untrusted' })).status, 400);
  const stale = await f.client.call('POST', '/api/live/messages', f.session, { ...body, roomEpoch: randomUUID(), streamId: randomUUID() });
  assert.equal(stale.status, 409); assert.deepEqual(stale.body.error, { code: 'LIVE_STALE' });
  assert.equal(owner.receivedInputs().length, 0);
  await receive(f.client, f.session, 'Synthetic accepted before close');
  const reference = owner.receivedInputs()[0]!.reference;
  owner.close(); assert.throws(() => owner.receivedInputs()); assert.throws(() => owner.transferInput(reference));
});
