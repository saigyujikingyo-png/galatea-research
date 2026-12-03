import assert from 'node:assert/strict';
import { test } from 'node:test';
import { createChatClient } from '../web/chat/client.js';

// Independent contract tests, authored before either live implementation was read.
// Frozen contract SHA256: 2a55fd4a2973de5a13d64155cb4e3cc5875bd69c779afe751296e8622fd375e7.
// Synthetic transport/participation only: no real TA issuer, browser identity or model.
const LETTER = 'galatea.chat.operations.v1';
const LIVE = 'galatea.chat.live.operations.v1';
const RECEIVER = 'galatea.chat.live.receiver.v1';
const uuid = n => `00000000-0000-4000-8000-${n.toString(16).padStart(12, '0')}`;
const BOOT = uuid(1), ROOM = uuid(2), CSRF = 's'.repeat(43), NONCE = 'n'.repeat(43);
const TEXT = 'SYNTHETIC_LIVE_PRIVATE_TEXT\n<not-html> 中文 🐱';
const encoder = new TextEncoder();
const tick = () => new Promise(resolve => setImmediate(resolve));
const delay = ms => new Promise(resolve => setTimeout(resolve, ms));
const scenario = (name, body) => test(name, { timeout: 5000 }, body);
function deferred() {
  let resolve, reject;
  const promise = new Promise((yes, no) => { resolve = yes; reject = no; });
  return { promise, resolve, reject };
}
async function until(predicate, message = 'synthetic boundary was not observed', ms = 800) {
  const deadline = performance.now() + ms;
  while (!predicate()) {
    if (performance.now() >= deadline) assert.fail(message);
    await tick();
  }
}
const json = (value, status = 200) => new Response(JSON.stringify(value), {
  status, headers: { 'content-type': 'application/json', 'cache-control': 'no-store' },
});
const session = (serverEpoch = BOOT) => ({ version: 1, serverEpoch, state: 'authenticated', csrfToken: CSRF,
  sender: { id: 'synthetic:live-sender', displayName: '合成发送者' },
  channel: { id: 'synthetic:live-channel', displayName: '合成通道' } });
const frame = value => encoder.encode(`data: ${JSON.stringify(value)}\n\n`);
const ready = (streamId, serverEpoch = BOOT, roomEpoch = ROOM) => ({ version: 1, kind: 'READY', serverEpoch, roomEpoch, streamId });
const publicText = (streamId, patch = {}) => ({ version: 1, kind: 'PUBLIC_TEXT', serverEpoch: BOOT,
  roomEpoch: ROOM, streamId, operationId: uuid(900), text: TEXT, ackNonce: NONCE, ...patch });

// Models the public Web Locks contract, including an actual held async callback.
// Metadata and receiver locks are distinct. ifAvailable never queues or steals.
function locksFixture() {
  const held = new Set(), tails = new Map(), reservations = new Map(), calls = [];
  const control = { afterRelease: null };
  const api = { request(name, options, callback) {
    if (typeof options === 'function') { callback = options; options = {}; }
    options ??= {};
    assert([LETTER, LIVE, RECEIVER].includes(name));
    assert.equal(options.mode ?? 'exclusive', 'exclusive'); assert.notEqual(options.steal, true);
    calls.push({ name, options });
    if (options.ifAvailable === true && (reservations.get(name) ?? 0) > 0) return Promise.resolve().then(() => callback(null));
    const before = tails.get(name) ?? Promise.resolve(), release = deferred();
    reservations.set(name, (reservations.get(name) ?? 0) + 1);
    tails.set(name, before.then(() => release.promise));
    return before.then(async () => {
      let entered = false;
      try {
        if (options.signal?.aborted) throw new DOMException('synthetic abort', 'AbortError');
        assert(!held.has(name)); held.add(name); entered = true;
        return await callback({ name, mode: 'exclusive' });
      } finally {
        if (entered) held.delete(name);
        reservations.set(name, reservations.get(name) - 1); release.resolve(); control.afterRelease?.(name);
      }
    });
  } };
  return { api, held, calls, control, async hold(name) {
    const entered = deferred(), release = deferred();
    const complete = api.request(name, { mode: 'exclusive' }, () => { entered.resolve(); return release.promise; });
    await entered.promise; return { release: () => release.resolve(), complete };
  } };
}
function storageFixture(locks, initial = {}) {
  const values = new Map(Object.entries(initial)), writes = [], events = [];
  const fault = { read: false, write: false, readback: false };
  const api = {
    getItem(name) {
      assert([LETTER, LIVE].includes(name)); events.push({ name, operation: 'read' });
      if (name === LIVE && (fault.read || (fault.readback && writes.some(w => w.name === LIVE)))) throw Error('SYNTHETIC_READ_FAILURE');
      return values.get(name) ?? null;
    },
    setItem(name, value) {
      assert([LETTER, LIVE].includes(name)); assert(locks.held.has(name), 'metadata mutation needs its own lock');
      events.push({ name, operation: 'write' });
      if (name === LIVE && fault.write) throw Error('SYNTHETIC_WRITE_FAILURE');
      assert.equal(typeof value, 'string'); values.set(name, value); writes.push({ name, value });
    },
    removeItem() { assert.fail('no history deletion'); }, clear() { assert.fail('no storage clearing'); },
  };
  return { api, values, writes, events, fault,
    rows: name => values.has(name) ? JSON.parse(values.get(name)).operations : [] };
}
function readableFixture() {
  let controller, ended = false, cancellations = 0;
  const body = new ReadableStream({ start(value) { controller = value; },
    cancel() { cancellations++; ended = true; } });
  return { body, push(bytes) { if (!ended) controller.enqueue(bytes); },
    end() { if (!ended) { ended = true; controller.close(); } },
    get cancellations() { return cancellations; } };
}
function world(t, options = {}) {
  const locks = options.locks ?? locksFixture();
  const storage = options.storage ?? storageFixture(locks, options.initial);
  const requests = [], streams = [], clients = [], accepted = new Map(), releases = [];
  let currentSession = session(), currentRoom = ROOM, sequence = 1000;
  const control = { route: null, open: null, autoReady: options.autoReady !== false,
    session(value) { currentSession = value; }, room(value) { currentRoom = value; } };
  function acceptance(call) {
    const b = call.body, key = JSON.stringify([b.serverEpoch, b.roomEpoch, b.clientMessageId]);
    if (!accepted.has(key)) accepted.set(key, { version: 1, serverEpoch: b.serverEpoch, roomEpoch: b.roomEpoch,
      clientMessageId: b.clientMessageId, kind: 'ACCEPTED_VOLATILE', messageId: uuid(++sequence), acceptedAt: 100000 });
    return { ...accepted.get(key) };
  }
  async function fetch(input, init) {
    const native = input instanceof Request ? new Request(input, init) : new Request(new URL(input, 'https://synthetic.invalid'), init);
    const call = { url: new URL(native.url), method: native.method, headers: native.headers, signal: native.signal,
      credentials: native.credentials, redirect: native.redirect, cache: native.cache,
      storageAtDispatch: new Map(storage.values), lastStorageEvent: storage.events.at(-1),
      locksAtDispatch: new Set(locks.held), body: null };
    requests.push(call);
    if (native.method !== 'GET') call.body = JSON.parse(await native.text());
    if (control.route) { const intercepted = control.route(call); if (intercepted !== undefined) return await intercepted; }
    if (call.url.pathname === '/api/session') return json(currentSession);
    if (call.url.pathname === '/api/logout') {
      currentSession = { version: 1, serverEpoch: currentSession.serverEpoch, state: 'anonymous', csrfToken: 'a'.repeat(43) };
      return json(currentSession);
    }
    if (call.url.pathname === '/api/live/events') {
      if (control.open) return await control.open(call);
      const stream = readableFixture(); stream.id = uuid(++sequence);
      stream.ready = ready(stream.id, currentSession.serverEpoch, currentRoom); streams.push(stream);
      if (control.autoReady) stream.push(frame(stream.ready));
      return new Response(stream.body, { status: 200, headers: { 'content-type': 'text/event-stream; charset=utf-8', 'cache-control': 'no-store' } });
    }
    if (call.url.pathname === '/api/live/messages') return json(acceptance(call), 202);
    if (call.url.pathname === '/api/live/acks') return json({ version: 1, serverEpoch: call.body.serverEpoch,
      roomEpoch: call.body.roomEpoch, operationId: call.body.operationId, kind: 'CLIENT_REPORTED_RECEIVED' });
    if (call.url.pathname.startsWith('/api/live/receipts/')) {
      const clientMessageId = call.url.pathname.split('/').at(-1), requestServerEpoch = call.url.searchParams.get('serverEpoch'),
        requestRoomEpoch = call.url.searchParams.get('roomEpoch');
      return json(accepted.get(JSON.stringify([requestServerEpoch, requestRoomEpoch, clientMessageId])) ?? {
        version: 1, serverEpoch: currentSession.serverEpoch, requestServerEpoch, requestRoomEpoch, clientMessageId, kind: 'UNKNOWN' });
    }
    if (call.url.pathname === '/api/inbox') return json({ version: 1, serverEpoch: call.body.serverEpoch,
      clientMessageId: call.body.clientMessageId, messageId: uuid(++sequence), acceptedAt: 100000, kind: 'ACCEPTED_VOLATILE' }, 202);
    assert.fail(`unexpected synthetic route ${call.method} ${call.url.pathname}`);
  }
  t.after(async () => {
    for (const release of releases) release();
    for (const client of clients) { try { client.disconnectLive(); } catch { /* Preserve a primary contract assertion. */ } }
    for (const stream of streams) stream.end();
    await until(() => !locks.held.has(RECEIVER), 'owned receiver lock did not physically settle');
  });
  const w = { locks, storage, requests, streams, control, acceptance, releases,
    calls: path => requests.filter(r => r.url.pathname === path),
    acks: () => requests.filter(r => r.url.pathname === '/api/live/acks'),
    client(extra = {}) {
      const client = createChatClient({ fetch, storage: storage.api, locks: locks.api,
        crypto: { randomUUID: () => uuid(++sequence) }, timeoutMs: 250, liveIdleTimeoutMs: 1000, liveLifetimeMs: 3000, ...extra });
      clients.push(client); return client;
    } };
  return w;
}
async function signedIn(w, extra) {
  const client = w.client(extra); await client.refreshSession();
  assert.equal(client.getSession().status, 'AUTHENTICATED');
  for (const method of ['connectLive', 'disconnectLive', 'getLiveState', 'sendLive', 'queryLiveReceipt', 'listLiveOperations'])
    assert.equal(typeof client[method], 'function', `frozen live method ${method} must exist`);
  return client;
}
async function connected(w, client, onText = () => true) {
  const result = await client.connectLive({ onText }); assert.equal(result.kind, 'CONNECTED');
  assert.equal(client.getLiveState().status, 'CONNECTED'); return w.streams.at(-1);
}
function assertMetadata(w) {
  for (const { name, value } of w.storage.writes) {
    assert(Buffer.byteLength(value) <= 32768); const root = JSON.parse(value);
    assert.deepEqual(Object.keys(root).sort(), ['operations', 'version']); assert.equal(root.version, 1);
    assert(root.operations.length <= 64);
    for (const row of root.operations) assert.deepEqual(Object.keys(row).sort(),
      (name === LIVE ? ['clientMessageId', 'roomEpoch', 'serverEpoch', 'state'] : ['clientMessageId', 'serverEpoch', 'state']));
    for (const privateValue of [TEXT, CSRF, NONCE]) assert(!value.includes(privateValue), 'persistent records contain metadata only');
  }
}

scenario('split UTF-8 and coalesced READY/public/heartbeat frames are decoded before one app-confirmed ACK', async t => {
  const w = world(t, { autoReady: false }), client = await signedIn(w), observed = [];
  const opening = client.connectLive({ onText(value) {
    assert(Object.isFrozen(value)); assert.deepEqual(Object.keys(value).sort(), ['operationId', 'roomEpoch', 'serverEpoch', 'text']);
    assert.equal(w.acks().length, 0, 'ACK must follow the app admission callback'); observed.push(value); return true;
  } });
  await until(() => w.streams.length === 1); const stream = w.streams[0];
  const packed = Buffer.concat([frame(stream.ready), frame(publicText(stream.id)), encoder.encode(': keepalive\n\n')]);
  for (let offset = 0; offset < packed.length; offset += 7) stream.push(packed.subarray(offset, offset + 7));
  assert.equal((await opening).kind, 'CONNECTED'); await until(() => w.acks().length === 1);
  assert.deepEqual(observed, [{ serverEpoch: BOOT, roomEpoch: ROOM, operationId: uuid(900), text: TEXT }]);
  const ack = w.acks()[0]; assert.deepEqual(ack.body, { version: 1, serverEpoch: BOOT, roomEpoch: ROOM,
    streamId: stream.id, operationId: uuid(900), ackNonce: NONCE });
  const get = w.calls('/api/live/events')[0]; assert.equal(get.headers.get('x-csrf-token'), CSRF);
  assert.equal(get.credentials, 'same-origin'); assert.equal(get.redirect, 'error'); assert.equal(get.cache, 'no-store');
  assert.equal(get.url.searchParams.get('serverEpoch'), BOOT); assert.equal(get.headers.has('cookie'), false);
  assert.equal(w.storage.writes.length, 0, 'incoming frames do not create a persistent inbound ledger');
});

for (const [name, bytes] of [
  ['CR framing', s => encoder.encode(`data: ${JSON.stringify(publicText(s.id))}\r\n\r\n`)],
  ['multiline data', s => encoder.encode(`data: ${JSON.stringify(publicText(s.id))}\ndata: {}\n\n`)],
  ['event field', s => encoder.encode(`event: text\ndata: ${JSON.stringify(publicText(s.id))}\n\n`)],
  ['retry field', () => encoder.encode('retry: 1\n\n')],
  ['id field', () => encoder.encode('id: synthetic\n\n')],
  ['invalid UTF-8', () => Uint8Array.from([100, 97, 116, 97, 58, 32, 0xc3, 0x28, 10, 10])],
  ['oversized unfinished frame', () => encoder.encode(`data: ${'x'.repeat(32769)}`)],
  ['private extra field', s => frame(publicText(s.id, { privateThinking: 'SYNTHETIC_DO_NOT_EXPOSE' }))],
  ['wrong stream', s => frame(publicText(uuid(777)))],
  ['wrong boot', s => frame(publicText(s.id, { serverEpoch: uuid(778) }))],
  ['invalid nonce', s => frame(publicText(s.id, { ackNonce: 'bad' }))],
]) scenario(`${name} cannot reach the app or an ACK and never reconnects`, async t => {
  const w = world(t), client = await signedIn(w), seen = [];
  const stream = await connected(w, client, value => { seen.push(value); return true; }); stream.push(bytes(stream));
  await until(() => !w.locks.held.has(RECEIVER));
  assert.equal(seen.length, 0); assert.equal(w.acks().length, 0); assert.equal(w.calls('/api/live/events').length, 1);
});

for (const [name, admission] of [
  ['false', () => false], ['throw', () => { throw Error('SYNTHETIC_APP_FAILURE'); }],
  ['resolved Promise', () => Promise.resolve(true)], ['rejected Promise', () => Promise.reject(Error('SYNTHETIC_REJECTED_APP'))],
  ['thenable', () => ({ then(resolve) { resolve(true); } })],
]) scenario(`app ${name} is never upgraded to an application ACK`, async t => {
  const unhandled = []; const observe = value => unhandled.push(value); process.on('unhandledRejection', observe);
  t.after(() => process.off('unhandledRejection', observe));
  const w = world(t), client = await signedIn(w); let seen = 0;
  const stream = await connected(w, client, () => { seen++; return admission(); }); stream.push(frame(publicText(stream.id)));
  await until(() => !w.locks.held.has(RECEIVER)); await tick();
  assert.equal(seen, 1); assert.equal(w.acks().length, 0); assert.deepEqual(unhandled, []);
});

scenario('callback-triggered disconnect fences ACK even after the app returns literal true', async t => {
  const w = world(t), client = await signedIn(w); let called = 0;
  const stream = await connected(w, client, () => { called++; client.disconnectLive(); return true; });
  stream.push(frame(publicText(stream.id))); await until(() => !w.locks.held.has(RECEIVER));
  assert.equal(called, 1); assert.equal(w.acks().length, 0);
});

scenario('exact duplicate has one display/ACK; contradictory same composite identity closes without overwriting', async t => {
  const w = world(t), client = await signedIn(w), seen = [];
  const stream = await connected(w, client, value => { seen.push(value); return true; });
  const value = publicText(stream.id); stream.push(frame(value)); await until(() => w.acks().length === 1);
  stream.push(frame(value)); await tick(); await tick();
  assert.equal(seen.length, 1); assert.equal(w.acks().length, 1);
  stream.push(frame({ ...value, text: 'SYNTHETIC_CONFLICT' })); await until(() => !w.locks.held.has(RECEIVER));
  assert.equal(seen.length, 1); assert.equal(seen[0].text, TEXT); assert.equal(w.acks().length, 1);
});

scenario('the same operation ID in a new boot/room is distinct; reconnect itself does not display or replay', async t => {
  const w = world(t), client = await signedIn(w), seen = [], admit = value => { seen.push(value); return true; };
  const first = await connected(w, client, admit); first.push(frame(publicText(first.id))); await until(() => w.acks().length === 1);
  for (const [serverEpoch, roomEpoch] of [[BOOT, uuid(11)], [uuid(10), uuid(11)]]) {
    client.disconnectLive(); await until(() => !w.locks.held.has(RECEIVER));
    w.control.session(session(serverEpoch)); w.control.room(roomEpoch); await client.refreshSession();
    const count = seen.length, next = await connected(w, client, admit); assert.equal(seen.length, count);
    next.push(frame(publicText(next.id, { serverEpoch, roomEpoch, ackNonce: 'o'.repeat(43) })));
    await until(() => w.acks().length === count + 1); assert.equal(seen.length, count + 1);
  }
  assert.equal(seen.length, 3); assertMetadata(w);
});

scenario('received-frame capacity never evicts a seen ID or persists a body', async t => {
  const w = world(t), client = await signedIn(w), seen = [];
  const stream = await connected(w, client, value => { seen.push(value); return true; });
  for (let i = 0; i < 64; i++) {
    stream.push(frame(publicText(stream.id, { operationId: uuid(3000 + i), text: `SYNTHETIC ${i}` })));
    await until(() => seen.length === i + 1);
  }
  await until(() => w.acks().length === 64);
  stream.push(frame(publicText(stream.id, { operationId: uuid(4000) }))); await until(() => !w.locks.held.has(RECEIVER));
  assert.equal(seen.length, 64); assert.equal(w.acks().length, 64); assert.equal(w.storage.writes.length, 0);
});

scenario('encoded received-record bytes, not just message count, enforce the 1 MiB bound', async t => {
  const w = world(t), client = await signedIn(w), seen = [];
  const stream = await connected(w, client, value => { seen.push(value); return true; });
  const escaped = '\u0001'.repeat(4096);
  for (let i = 0; i < 64 && w.locks.held.has(RECEIVER); i++) {
    stream.push(frame(publicText(stream.id, { operationId: uuid(5000 + i), text: escaped })));
    await tick(); await tick();
  }
  await until(() => !w.locks.held.has(RECEIVER));
  assert(seen.length > 0 && seen.length < 64, 'UTF-8 JSON accounting must bind before entry count');
  assert.equal(w.acks().length, seen.length); assert.equal(w.storage.writes.length, 0);
});

scenario('cumulative byte and frame budgets stop duplicate/heartbeat streams without replay', async t => {
  const w = world(t), client = await signedIn(w), seen = [];
  const stream = await connected(w, client, value => { seen.push(value); return true; });
  const repeated = frame(publicText(stream.id, { text: '\u0001'.repeat(4096) }));
  stream.push(repeated); await until(() => w.acks().length === 1);
  stream.push(Buffer.concat(Array.from({ length: 140 }, () => repeated)));
  await until(() => !w.locks.held.has(RECEIVER)); assert.equal(seen.length, 1); assert.equal(w.acks().length, 1);
  const next = await connected(w, client); next.push(encoder.encode(': keepalive\n\n'.repeat(513)));
  await until(() => !w.locks.held.has(RECEIVER)); assert.equal(w.calls('/api/live/events').length, 2);
});

scenario('live UNKNOWN is written and read back before the only POST; letter bytes remain unchanged', async t => {
  const letterBytes = JSON.stringify({ version: 1, operations: [{ serverEpoch: BOOT, clientMessageId: uuid(99), state: 'UNKNOWN' }] });
  const w = world(t, { initial: { [LETTER]: letterBytes } }), client = await signedIn(w); await connected(w, client);
  w.control.route = call => {
    if (call.url.pathname !== '/api/live/messages') return;
    assert.deepEqual(JSON.parse(call.storageAtDispatch.get(LIVE)).operations,
      [{ serverEpoch: BOOT, roomEpoch: ROOM, clientMessageId: call.body.clientMessageId, state: 'UNKNOWN' }]);
    assert.deepEqual(call.lastStorageEvent, { name: LIVE, operation: 'read' });
    assert(!call.locksAtDispatch.has(LIVE), 'network does not hold the metadata lock');
    assert(call.locksAtDispatch.has(RECEIVER), 'the physical receiver stays owned');
  };
  await client.sendLive(TEXT); const call = w.calls('/api/live/messages')[0]; assert(call);
  assert.deepEqual(Object.keys(call.body).sort(), ['clientMessageId', 'roomEpoch', 'serverEpoch', 'streamId', 'text', 'version']);
  assert.equal(call.body.text, TEXT); assert.equal(w.storage.rows(LIVE)[0].state, 'ACCEPTED_VOLATILE');
  assert.equal(w.storage.values.get(LETTER), letterBytes); assert.equal(w.calls('/api/inbox').length, 0); assertMetadata(w);
});

for (const [name, status, code, patch, expected] of [
  ['same-binding definite denial', 403, 'ROUTE_DENIED', {}, 'REJECTED'],
  ['conflict', 409, 'IDEMPOTENCY_CONFLICT', {}, 'UNKNOWN'],
  ['unavailable', 503, 'UNAVAILABLE', {}, 'UNKNOWN'],
  ['foreign boot denial', 403, 'ROUTE_DENIED', { serverEpoch: uuid(444) }, 'UNKNOWN'],
  ['foreign room denial', 403, 'ROUTE_DENIED', { roomEpoch: uuid(445) }, 'UNKNOWN'],
  ['unrecognized denial code', 403, 'ARBITRARY_DENIAL', {}, 'UNKNOWN'],
]) scenario(`${name} preserves the correct live operation outcome without retries`, async t => {
  const w = world(t), client = await signedIn(w); await connected(w, client);
  w.control.route = call => call.url.pathname === '/api/live/messages'
    ? json({ version: 1, serverEpoch: BOOT, roomEpoch: ROOM, error: { code }, ...patch }, status) : undefined;
  await client.sendLive(TEXT); assert.equal(w.calls('/api/live/messages').length, 1);
  assert.equal(w.storage.rows(LIVE)[0].state, expected); await tick(); assert.equal(w.calls('/api/live/messages').length, 1); assertMetadata(w);
});

scenario('lost live acceptance is reconciled by GET only, including after explicit reconnect', async t => {
  const w = world(t), client = await signedIn(w); await connected(w, client);
  w.control.route = call => {
    if (call.url.pathname === '/api/live/messages') { w.acceptance(call); throw Error('SYNTHETIC_LOST_ACCEPTANCE'); }
  };
  await client.sendLive(TEXT); const row = w.storage.rows(LIVE)[0]; assert.equal(row.state, 'UNKNOWN');
  client.disconnectLive(); await until(() => !w.locks.held.has(RECEIVER)); await connected(w, client);
  await client.queryLiveReceipt(row); assert.equal(w.storage.rows(LIVE)[0].state, 'ACCEPTED_VOLATILE');
  assert.equal(w.calls('/api/live/messages').length, 1); assert.equal(w.calls(`/api/live/receipts/${row.clientMessageId}`).length, 1); assertMetadata(w);
});

const storedLive = (n, state = 'UNKNOWN') => ({ serverEpoch: BOOT, roomEpoch: ROOM, clientMessageId: uuid(n), state });
for (const [name, raw] of [
  ['full', JSON.stringify({ version: 1, operations: Array.from({ length: 64 }, (_, i) => storedLive(6000 + i)) })],
  ['corrupt', '{bad'], ['duplicate', JSON.stringify({ version: 1, operations: [storedLive(88), storedLive(88)] })],
  ['extra body', JSON.stringify({ version: 1, operations: [], text: TEXT })],
]) scenario(`${name} live storage blocks live POST and is never cleared or migrated into letters`, async t => {
  const w = world(t, { initial: { [LIVE]: raw } }), client = await signedIn(w); await connected(w, client);
  await client.sendLive(TEXT); assert.equal(w.calls('/api/live/messages').length, 0); assert.equal(w.storage.values.get(LIVE), raw);
  await client.submit('SYNTHETIC_INDEPENDENT_LETTER'); assert.equal(w.calls('/api/inbox').length, 1);
  assert.equal(w.storage.values.get(LIVE), raw);
});

for (const fault of ['read', 'write', 'readback']) scenario(`live storage ${fault} failure occurs before body dispatch`, async t => {
  const w = world(t), client = await signedIn(w); await connected(w, client); w.storage.fault[fault] = true;
  await client.sendLive(TEXT); assert.equal(w.calls('/api/live/messages').length, 0); assertMetadata(w);
});

scenario('refresh while live POST waits on the metadata lock cannot send the old body', async t => {
  const w = world(t), client = await signedIn(w); await connected(w, client); const held = await w.locks.hold(LIVE);
  const before = w.locks.calls.length, sending = client.sendLive(TEXT);
  try { await until(() => w.locks.calls.length > before); await client.refreshSession(); }
  finally { held.release(); await held.complete; }
  await sending; assert.equal(w.calls('/api/live/messages').length, 0); assertMetadata(w);
});

scenario('abort-ignoring fetch holds the receiver slot after logical timeout and discards its eventual response', async t => {
  const w = world(t), client = await signedIn(w, { timeoutMs: 35 }), pending = deferred();
  const lateBody = readableFixture(); w.streams.push(lateBody); let seen = 0;
  const lateResponse = new Response(lateBody.body, { headers: { 'content-type': 'text/event-stream; charset=utf-8' } });
  w.releases.push(() => pending.resolve(lateResponse));
  w.control.open = () => pending.promise;
  const result = await client.connectLive({ onText() { seen++; return true; } }); assert.notEqual(result.kind, 'CONNECTED');
  assert(w.locks.held.has(RECEIVER), 'logical timeout is not physical settlement');
  await client.connectLive({ onText: () => true }); assert.equal(w.calls('/api/live/events').length, 1);
  pending.resolve(lateResponse);
  await until(() => !w.locks.held.has(RECEIVER)); assert.equal(lateBody.cancellations, 1);
  assert.equal(seen, 0); assert.equal(w.acks().length, 0);
});

scenario('ignored reader cancellation keeps the physical lock; late bytes cannot display or ACK', async t => {
  const w = world(t), client = await signedIn(w), read = deferred(), afterLateRead = deferred(), cancellation = deferred();
  let reads = 0, cancels = 0, seen = 0;
  const reader = { read() {
    reads++;
    if (reads === 1) return Promise.resolve({ done: false, value: frame(ready(uuid(7100))) });
    return reads === 2 ? read.promise : afterLateRead.promise;
  },
    cancel() { cancels++; return cancellation.promise; }, releaseLock() {} };
  w.control.open = () => ({ status: 200, redirected: false, type: 'basic', headers: new Headers({ 'content-type': 'text/event-stream; charset=utf-8' }),
    body: { getReader: () => reader, cancel: () => reader.cancel() } });
  w.releases.push(() => { read.resolve({ done: true }); afterLateRead.resolve({ done: true }); cancellation.resolve(); });
  assert.equal((await client.connectLive({ onText() { seen++; return true; } })).kind, 'CONNECTED');
  await until(() => reads >= 2); client.disconnectLive(); await until(() => cancels === 1);
  assert.equal(client.getLiveState().status, 'DISCONNECTING'); assert(w.locks.held.has(RECEIVER));
  await client.connectLive({ onText: () => true }); assert.equal(w.calls('/api/live/events').length, 1);
  read.resolve({ done: false, value: frame(publicText(uuid(7100))) }); await tick(); await tick();
  assert.equal(seen, 0); assert.equal(w.acks().length, 0); assert(w.locks.held.has(RECEIVER));
  cancellation.resolve(); await until(() => !w.locks.held.has(RECEIVER)); assert.equal(cancels, 1);
});

scenario('two tabs share one physical receiver; the losing tab cannot dispatch or steal a stream', async t => {
  const w = world(t), a = await signedIn(w), b = await signedIn(w); await connected(w, a);
  assert.equal((await b.connectLive({ onText: () => true })).kind, 'BUSY'); assert.equal(w.calls('/api/live/events').length, 1);
  assert(w.locks.calls.filter(c => c.name === RECEIVER).every(c => c.options.ifAvailable === true));
  a.disconnectLive(); await until(() => !w.locks.held.has(RECEIVER)); await connected(w, b);
  assert.equal(w.calls('/api/live/events').length, 2);
});

scenario('heartbeats reset idle detection but cannot extend the absolute live lifetime', async t => {
  const w = world(t), client = await signedIn(w, { liveIdleTimeoutMs: 100, liveLifetimeMs: 180 });
  const stream = await connected(w, client);
  const beat = setInterval(() => stream.push(encoder.encode(': keepalive\n\n')), 25);
  t.after(() => clearInterval(beat));
  await delay(115); assert.equal(client.getLiveState().status, 'CONNECTED', 'valid heartbeats prevent an idle timeout');
  await until(() => !w.locks.held.has(RECEIVER)); clearInterval(beat);
  assert.equal(w.calls('/api/live/events').length, 1); assert.equal(w.acks().length, 0);
});

scenario('a short first-READY deadline closes an incomplete handshake without an automatic second GET', async t => {
  const w = world(t, { autoReady: false }), client = await signedIn(w, { timeoutMs: 35 });
  const result = await client.connectLive({ onText: () => true }); assert.notEqual(result.kind, 'CONNECTED');
  await until(() => !w.locks.held.has(RECEIVER)); assert.equal(w.calls('/api/live/events').length, 1);
});
