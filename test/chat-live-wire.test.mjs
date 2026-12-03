import { makeTestLeaf } from './fixtures/ephemeral-tls.ts';
const testTLS = makeTestLeaf('localhost');
import assert from 'node:assert/strict';
import { randomUUID, X509Certificate } from 'node:crypto';
import { createServer, request } from 'node:https';
import { Readable } from 'node:stream';
import { TLSSocket } from 'node:tls';
import { test } from 'node:test';
import { createChatClient } from '../web/chat/client.js';
import { createChatHttpService } from '../src/chat-http-service.ts';

// TEST ONLY, NEVER DEPLOY: the existing public synthetic certificate/key.
// Native TLS and the real two product modules are exercised. This small cookie
// jar and Web Lock/storage adapters do not prove browser cookie policy, a real
// TA participation issuer, public-expression intent or a production deployment.
const CERT = testTLS.certificate;
const KEY = testTLS.key;
const FINGERPRINT = testTLS.fingerprint;
const LETTER_KEY = 'galatea.chat.operations.v1';
const LIVE_KEY = 'galatea.chat.live.operations.v1';
const RECEIVER_LOCK = 'galatea.chat.live.receiver.v1';
const SENDER = Object.freeze({ id: 'synthetic:live-sender', displayName: '合成对端账号' });
const CHANNEL = Object.freeze({ id: 'synthetic:live-channel', displayName: '合成实时通道' });
const INPUT = 'SYNTHETIC_LIVE_INPUT 🌱\n原始来话。';
const PUBLIC_TEXT = 'SYNTHETIC_PUBLIC_EXPRESSION 𝄞\n  合成公开表达，不是模型或主体意愿证明。';
const LETTER = 'SYNTHETIC_SEPARATE_LETTER';
const tick = () => new Promise(resolve => setImmediate(resolve));
async function until(predicate, label) {
  const stop = performance.now() + 4_000;
  while (!predicate()) {
    assert(performance.now() < stop, label);
    await tick();
  }
}
const scenario = (name, body) => test(name, { timeout: 15_000 }, body);

function metadata() {
  const values = new Map(), held = new Set(), tails = new Map(), queued = new Map();
  const locks = { request(name, options, callback) {
    if (typeof options === 'function') { callback = options; options = {}; }
    options ??= {};
    assert([LETTER_KEY, LIVE_KEY, RECEIVER_LOCK].includes(name));
    assert.equal(options.mode ?? 'exclusive', 'exclusive'); assert.notEqual(options.steal, true);
    if (options.ifAvailable && (queued.get(name) ?? 0) !== 0) return Promise.resolve(callback(null));
    queued.set(name, (queued.get(name) ?? 0) + 1);
    const task = (tails.get(name) ?? Promise.resolve()).then(async () => {
      let acquired = false;
      try {
        options.signal?.throwIfAborted();
        assert.equal(held.has(name), false); held.add(name); acquired = true;
        return await callback({ name, mode: 'exclusive' });
      } finally {
        if (acquired) held.delete(name);
        queued.set(name, queued.get(name) - 1);
      }
    });
    tails.set(name, task.catch(() => {})); return task;
  } };
  const storage = {
    getItem(name) { assert([LETTER_KEY, LIVE_KEY].includes(name)); return values.get(name) ?? null; },
    setItem(name, value) {
      assert([LETTER_KEY, LIVE_KEY].includes(name)); assert(held.has(name));
      const parsed = JSON.parse(value);
      assert.deepEqual(Object.keys(parsed).sort(), ['operations', 'version']);
      for (const operation of parsed.operations) assert.deepEqual(Object.keys(operation).sort(),
        name === LIVE_KEY ? ['clientMessageId', 'roomEpoch', 'serverEpoch', 'state'] : ['clientMessageId', 'serverEpoch', 'state']);
      assert(!value.includes(INPUT)); assert(!value.includes(PUBLIC_TEXT)); assert(!value.includes(LETTER));
      values.set(name, value);
    },
    clear() { assert.fail('operation history cannot be cleared'); },
    removeItem() { assert.fail('operation history cannot be removed'); },
  };
  return { locks, storage, values, held, operations: key => JSON.parse(values.get(key) ?? '{"operations":[]}').operations };
}

// Readable.toWeb().cancel() destroys the native stream but does not await its
// close event. This synthetic fetch adapter explicitly makes SSE body cleanup
// settle only after its owned response AND request close. The product must keep
// its receiver lock until that real cleanup promise settles.
function nativeSseBody(res, nativeClosed, splitStream) {
  const reader = Readable.toWeb(res).getReader();
  let cancelled = false, cancellation = null;
  const release = () => { try { reader.releaseLock(); } catch { /* Pending read settles during close. */ } };
  return new ReadableStream({
    async pull(controller) {
      try {
        const part = await reader.read();
        if (cancelled) return;
        if (part.done) { await nativeClosed; release(); if (!cancelled) controller.close(); }
        else if (splitStream) {
          for (let index = 0; index < part.value.byteLength; index += 3)
            controller.enqueue(part.value.subarray(index, index + 3));
        } else controller.enqueue(part.value);
      } catch (error) { await nativeClosed; release(); if (!cancelled) controller.error(error); }
    },
    cancel(reason) {
      cancelled = true;
      cancellation ??= (async () => {
        try { await reader.cancel(reason); } finally { await nativeClosed; release(); }
      })();
      return cancellation;
    },
  });
}

async function fixture(t, { splitStream = false } = {}) {
  assert.equal(new X509Certificate(CERT).fingerprint256, FINGERPRINT);
  const local = metadata(), calls = [], received = [], requests = new Set(), sockets = new Set();
  const sessions = new Set(), admitted = [], server = createServer({ cert: CERT, key: KEY });
  let service, live, cookie = null, origin, port, loseAck = false;
  server.on('connection', socket => { sockets.add(socket); socket.once('close', () => sockets.delete(socket)); });
  server.on('request', (req, res) => {
    assert(req.socket instanceof TLSSocket); assert.equal(req.socket.encrypted, true);
    received.push({ method: req.method, path: req.url }); service.handler(req, res);
  });
  t.after(async () => {
    for (const client of sessions) client.disconnectLive();
    service?.owner.close();
    const allClosed = Promise.all([...requests, ...sockets].map(resource =>
      new Promise(resolve => resource.once('close', resolve))));
    for (const req of requests) req.destroy();
    const stopped = new Promise((resolve, reject) => server.close(error => error ? reject(error) : resolve()));
    server.closeAllConnections(); for (const socket of sockets) socket.destroy();
    await stopped; await allClosed;
    await until(() => !local.held.has(RECEIVER_LOCK), 'physical receiver lock must settle after native close');
    assert.equal(requests.size, 0); assert.equal(sockets.size, 0);
    assert.equal(calls.length, received.length, 'native request arrival, not an in-memory API router');
    assert(calls.every(call => call.verifiedTLS));
    t.diagnostic(JSON.stringify({ nativeHttpsCalls: received.length, verifiedTlsCalls: calls.filter(x => x.verifiedTLS).length,
      livePosts: received.filter(x => x.method === 'POST' && x.path === '/api/live/messages').length,
      letterPosts: received.filter(x => x.method === 'POST' && x.path === '/api/inbox').length,
      ackPosts: received.filter(x => x.method === 'POST' && x.path === '/api/live/acks').length,
      displayedTexts: admitted.length, ownedSockets: sockets.size, ownedRequests: requests.size,
      realModelCalls: 0, authority: 'SYNTHETIC_COMPOSITION_NOT_REAL_TA', cookiePolicy: 'SYNTHETIC_JAR_NOT_BROWSER' }));
  });
  await new Promise((resolve, reject) => { server.once('error', reject); server.listen(0, '127.0.0.1', resolve); });
  port = server.address().port; origin = `https://localhost:${port}`;
  service = createChatHttpService({ publicOrigin: origin, sender: SENDER, channel: CHANNEL });
  live = service.owner.bindLive({
    run: { id: 'synthetic:live-run', generation: 0, consentRevision: 0, runtimeEpoch: 0, artifactId: null },
    routeLease: 'synthetic:live-route',
    // Explicit test authority. Production must connect its actual run/route and
    // participation authority; this fixture never authenticates TA intent.
    readCurrent: binding => ({ kind: 'current', binding }),
  });
  function nativeFetch(path, init) {
    const target = new URL(path, origin);
    assert.equal(target.origin, origin); assert.equal(target.protocol, 'https:');
    assert.equal(init.credentials, 'same-origin'); assert.equal(init.redirect, 'error'); assert.equal(init.cache, 'no-store');
    const headers = new Headers(init.headers);
    assert.equal(headers.has('cookie'), false); assert.equal(headers.has('origin'), false);
    headers.set('host', new URL(origin).host);
    if (cookie) headers.set('cookie', cookie);
    if (init.method === 'POST') headers.set('origin', origin);
    const body = init.body === undefined ? null : Buffer.from(init.body, 'utf8');
    if (body !== null) headers.set('content-length', String(body.length));
    if (target.pathname === '/api/live/messages') {
      const message = JSON.parse(init.body);
      assert(local.operations(LIVE_KEY).some(row => row.serverEpoch === message.serverEpoch &&
        row.roomEpoch === message.roomEpoch && row.clientMessageId === message.clientMessageId && row.state === 'UNKNOWN'));
    }
    let markRequestClosed, markResponseClosed;
    const nativeClosed = Promise.all([
      new Promise(resolve => { markRequestClosed = resolve; }),
      new Promise(resolve => { markResponseClosed = resolve; }),
    ]);
    const call = { method: init.method, path: target.pathname + target.search, verifiedTLS: false,
      status: null, admittedBeforeSend: admitted.length, lostAckResponse: false,
      isSse: false, requestClosed: false, responseClosed: false, bodyErrored: false };
    calls.push(call);
    return new Promise((resolve, reject) => {
      const req = request({ hostname: '127.0.0.1', port, servername: 'localhost', method: init.method,
        path: call.path, headers: Object.fromEntries(headers), ca: CERT, rejectUnauthorized: true, agent: false }, res => {
        res.once('close', () => { call.responseClosed = true; markResponseClosed(); });
        res.once('error', () => { call.bodyErrored = true; });
        try {
          assert(req.socket instanceof TLSSocket); assert.equal(req.socket.authorized, true);
          assert.equal(req.socket.getPeerCertificate().fingerprint256, FINGERPRINT);
          call.verifiedTLS = true; call.status = res.statusCode;
          const setCookie = res.headers['set-cookie'];
          if (setCookie) {
            assert.equal(setCookie.length, 1); assert.match(setCookie[0], /^__Host-galatea_session=[A-Za-z0-9_-]{43};/);
            for (const flag of [/;\s*HttpOnly(?:;|$)/i, /;\s*Secure(?:;|$)/i, /;\s*SameSite=Strict(?:;|$)/i, /;\s*Path=\/(?:;|$)/i])
              assert.match(setCookie[0], flag);
            cookie = setCookie[0].split(';')[0];
          }
          const responseHeaders = new Headers();
          for (const [name, value] of Object.entries(res.headers)) if (name !== 'set-cookie' && value !== undefined)
            responseHeaders.set(name, Array.isArray(value) ? value.join(', ') : value);
          call.isSse = String(res.headers['content-type']).startsWith('text/event-stream');
          const bytes = call.isSse ? nativeSseBody(res, nativeClosed, splitStream) : Readable.toWeb(res);
          const response = new Response(bytes, { status: res.statusCode, headers: responseHeaders });
          if (loseAck && target.pathname === '/api/live/acks') {
            loseAck = false; assert.equal(res.statusCode, 200); call.lostAckResponse = true;
            res.destroy(new Error('SYNTHETIC_ACK_RESPONSE_LOSS'));
          }
          resolve(response);
        } catch (error) { res.destroy(); req.destroy(); reject(error); }
      });
      requests.add(req); const abort = () => req.destroy(new Error('SYNTHETIC_FETCH_ABORT'));
      init.signal.addEventListener('abort', abort, { once: true });
      req.once('close', () => {
        call.requestClosed = true; markRequestClosed(); requests.delete(req); init.signal.removeEventListener('abort', abort);
      });
      req.once('error', reject);
      req.setTimeout(8_000, () => req.destroy(new Error('SYNTHETIC_NETWORK_DEADLINE')));
      if (init.signal.aborted) abort(); else req.end(body);
    });
  }
  function client() {
    const instance = createChatClient({ fetch: nativeFetch, storage: local.storage,
      locks: local.locks, crypto: { randomUUID }, timeoutMs: 3_000 });
    sessions.add(instance); return instance;
  }
  const connect = instance => instance.connectLive({ onText: value => {
    assert.deepEqual(Object.keys(value).sort(), ['operationId', 'roomEpoch', 'serverEpoch', 'text']);
    admitted.push(value); return true;
  } });
  async function disconnected(instance) {
    const receivers = calls.filter(call => call.isSse && !(call.requestClosed && call.responseClosed));
    instance.disconnectLive();
    await until(() => !local.held.has(RECEIVER_LOCK), 'disconnect must release only the settled physical stream');
    assert(receivers.every(call => call.requestClosed && call.responseClosed),
      'receiver release must follow native close, before forced teardown');
    assert.notEqual(instance.getLiveState().status, 'CONNECTED');
  }
  return { client, connect, disconnected, live, service, local, calls, received, admitted,
    loseNextAckResponse() { loseAck = true; } };
}

async function pair(f, client) {
  assert.equal((await client.refreshSession()).kind, 'ANONYMOUS');
  assert.equal((await client.pair(f.service.owner.issuePairingCode().code)).kind, 'AUTHENTICATED');
}

scenario('live client and native HTTPS exchange bounded text, isolate letters and confirm only after app admission', async t => {
  const f = await fixture(t, { splitStream: true }), client = f.client();
  await pair(f, client); assert.equal((await f.connect(client)).kind, 'CONNECTED');
  const input = await client.sendLive(INPUT);
  assert.equal(input.kind, 'ACCEPTED_VOLATILE');
  const taken = f.live.takeInput(); assert.equal(taken.kind, 'LIVE_INPUT_VOLATILE'); assert.equal(taken.text, INPUT);
  assert.deepEqual(taken.sender, SENDER); assert.deepEqual(taken.channel, CHANNEL); assert.equal(f.live.takeInput(), null);
  assert.equal((await client.queryLiveReceipt(input.operation)).kind, 'CONFIRMED');
  assert.equal((await client.submit(LETTER)).kind, 'ACCEPTED_VOLATILE');
  assert.equal(f.live.takeInput(), null, 'asynchronous letters cannot enter the live input');
  assert.equal(f.local.operations(LETTER_KEY).length, 1); assert.equal(f.local.operations(LIVE_KEY).length, 1);
  const operationId = randomUUID();
  assert.equal(f.live.offerPublicText({ operationId, text: PUBLIC_TEXT }).kind, 'UNKNOWN');
  await until(() => f.live.receipt(operationId)?.kind === 'CLIENT_REPORTED_RECEIVED', 'native client ACK is required');
  assert.deepEqual(f.admitted.map(x => x.text), [PUBLIC_TEXT]);
  const ack = f.calls.find(x => x.path === '/api/live/acks'); assert.equal(ack.admittedBeforeSend, 1);
  assert.equal(f.live.offerPublicText({ operationId, text: PUBLIC_TEXT }).kind, 'CLIENT_REPORTED_RECEIVED');
  assert.equal(f.live.offerPublicText({ operationId, text: 'SYNTHETIC_CONFLICT' }).kind, 'CONFLICT');
  await f.disconnected(client);
  assert.equal(f.calls.filter(x => x.path === '/api/live/acks').length, 1);
});

scenario('a lost live ACK response and explicit new client connection never replay old public text', async t => {
  const f = await fixture(t), first = f.client(); await pair(f, first);
  assert.equal((await f.connect(first)).kind, 'CONNECTED');
  const operationId = randomUUID(); f.loseNextAckResponse();
  assert.equal(f.live.offerPublicText({ operationId, text: PUBLIC_TEXT }).kind, 'UNKNOWN');
  await until(() => f.calls.some(x => x.lostAckResponse), 'drop the actual committed native ACK body');
  await until(() => f.calls.some(x => x.lostAckResponse && x.bodyErrored && x.requestClosed && x.responseClosed),
    'observe the native ACK body error and close before explicit disconnect');
  assert.equal(f.live.receipt(operationId).kind, 'CLIENT_REPORTED_RECEIVED');
  await f.disconnected(first);
  const count = f.calls.length, second = f.client(); assert.equal(f.calls.length, count);
  assert.equal((await second.refreshSession()).kind, 'AUTHENTICATED');
  assert.equal((await f.connect(second)).kind, 'CONNECTED');
  assert.equal(f.live.offerPublicText({ operationId, text: PUBLIC_TEXT }).kind, 'CLIENT_REPORTED_RECEIVED');
  await f.disconnected(second);
  assert.equal(f.admitted.length, 1); assert.equal(f.calls.filter(x => x.path === '/api/live/acks').length, 1);
  assert.equal(f.calls.filter(x => x.path === '/api/live/messages').length, 0, 'public expression does not require an incoming message');
});

scenario('closing the live route preserves its historical acceptance and leaves the separate letter path usable', async t => {
  const f = await fixture(t), client = f.client(); await pair(f, client);
  assert.equal((await f.connect(client)).kind, 'CONNECTED');
  const sent = await client.sendLive(INPUT); assert.equal(sent.kind, 'ACCEPTED_VOLATILE');
  f.live.close();
  await until(() => !f.local.held.has(RECEIVER_LOCK), 'route close must terminate the actual receiver');
  assert(f.calls.filter(call => call.isSse).every(call => call.requestClosed && call.responseClosed),
    'route closure must be observed before forced teardown');
  assert.equal((await client.queryLiveReceipt(sent.operation)).kind, 'CONFIRMED');
  const refused = f.live.offerPublicText({ operationId: randomUUID(), text: PUBLIC_TEXT });
  assert.equal(refused.kind, 'NOT_SENT'); assert.equal(refused.code, 'CLOSED');
  assert.equal((await client.submit(LETTER)).kind, 'ACCEPTED_VOLATILE');
  assert.equal(f.local.operations(LIVE_KEY)[0].state, 'ACCEPTED_VOLATILE');
  assert.equal(f.admitted.length, 0);
});
