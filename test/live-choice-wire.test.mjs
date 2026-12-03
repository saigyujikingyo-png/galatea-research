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
import { createLiveChoiceHost } from '../src/live-choice-host.ts';
import { InteractionResources, RequestBudget } from '../src/interaction.ts';
import { createLinuxMemoryAdmission } from '../src/linux-memory-admission.ts';

// TEST ONLY, NEVER DEPLOY: the existing public synthetic certificate/key.
// Native TLS, real client, service and participation Host are exercised.
// Independent acceptance written against frozen contract1d42112b, without author source. This small cookie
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
  let service, host, cookie = null, origin, port, holdAck = false, heldAck = null;
  let policy = 'CURRENT', syntheticDispatches = 0;
  const rawCalls = [], decisions = [], phases = [];
  const resources = new InteractionResources(new RequestBudget({ total: 32, hourly: 32, daily: 32 }));
  const memory = createLinuxMemoryAdmission({ minimumAvailableBytes: 1024, maxSampleAgeMs: 1000 },
    { platform: 'linux', readMeminfo: () => 'MemTotal: 8388608 kB\nMemAvailable: 4194304 kB\n' });
  server.on('connection', socket => { sockets.add(socket); socket.once('close', () => sockets.delete(socket)); });
  server.on('request', (req, res) => {
    assert(req.socket instanceof TLSSocket); assert.equal(req.socket.encrypted, true);
    received.push({ method: req.method, path: req.url });
    if (req.url === '/api/live/acks' && holdAck) {
      holdAck = false; heldAck = () => service.handler(req, res); return;
    }
    service.handler(req, res);
  });
  t.after(async () => {
    for (const client of sessions) client.disconnectLive();
    host?.close(); service?.owner.close(); heldAck = null;
    const allClosed = Promise.all([...requests, ...sockets].map(resource =>
      new Promise(resolve => resource.once('close', resolve))));
    for (const req of requests) req.destroy();
    const stopped = new Promise((resolve, reject) => server.close(error => error ? reject(error) : resolve()));
    server.closeAllConnections(); for (const socket of sockets) socket.destroy();
    await stopped; await allClosed;
    await until(() => !local.held.has(RECEIVER_LOCK), 'physical receiver lock must settle after native close');
    assert.equal(requests.size, 0); assert.equal(sockets.size, 0);
    assert.equal(resources.calls.active, false, 'these native scenarios have genuinely settled raw witnesses');
    assert.equal(calls.length, received.length, 'native request arrival, not an in-memory API router');
    assert(calls.every(call => call.verifiedTLS));
    t.diagnostic(JSON.stringify({ nativeHttpsCalls: received.length, verifiedTlsCalls: calls.filter(x => x.verifiedTLS).length,
      livePosts: received.filter(x => x.method === 'POST' && x.path === '/api/live/messages').length,
      letterPosts: received.filter(x => x.method === 'POST' && x.path === '/api/inbox').length,
      ackPosts: received.filter(x => x.method === 'POST' && x.path === '/api/live/acks').length,
      displayedTexts: admitted.length, ownedSockets: sockets.size, ownedRequests: requests.size,
      syntheticRawCalls: rawCalls.length, syntheticDispatches, actualRawPending: resources.calls.active,
      realModelCalls: 0, authority: 'SYNTHETIC_COMPOSITION_NOT_REAL_TA', cookiePolicy: 'SYNTHETIC_JAR_NOT_BROWSER' }));
  });
  await new Promise((resolve, reject) => { server.once('error', reject); server.listen(0, '127.0.0.1', resolve); });
  port = server.address().port; origin = `https://localhost:${port}`;
  service = createChatHttpService({ publicOrigin: origin, sender: SENDER, channel: CHANNEL });
  const raw = Object.freeze({ generate(input) {
    rawCalls.push({ messages: input.messages, requestId: input.requestId });
    const decision = decisions.shift();
    // Ordinary native Promise; this fixture obeys the same final send gate as RawText.
    return (async () => {
      if (input.validateBeforeSend() !== true) throw new Error('SYNTHETIC_SEND_DENIED');
      syntheticDispatches += 1;
      if (decision === undefined) throw new Error('SYNTHETIC_DECISION_NOT_PREPARED');
      return JSON.stringify(decision);
    })();
  } });
  host = createLiveChoiceHost({ service,
    run: { id: 'synthetic:choice-run', generation: 0, consentRevision: 0, runtimeEpoch: 0, artifactId: null },
    routeLease: 'synthetic:choice-route', raw, resources, memory, timeoutMs: 1000,
    readCurrent(binding, phase) {
      phases.push(phase);
      if (policy === 'REVOKED') return { kind: 'denied', reason: 'SCOPE_REVOKED' };
      if (policy === 'DECIDE_DENIED' && phase === 'DECIDE')
        return { kind: 'denied', reason: 'TEMPORARILY_UNAVAILABLE' };
      return { kind: 'current', binding };
    },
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
  return { client, connect, disconnected, host, service, local, calls, received, admitted, resources, rawCalls, phases,
    queue(choice, text) { decisions.push(text === undefined ? { version: 1, choice } : { version: 1, choice, text }); },
    context(index) { return JSON.parse(rawCalls[index].messages[1].content); },
    setPolicy(value) { policy = value; }, holdNextAck() { holdAck = true; }, ackHeld() { return heldAck !== null; },
    releaseAck() { assert.notEqual(heldAck, null); const release = heldAck; heldAck = null; release(); } };
}

async function pair(f, client) {
  assert.equal((await client.refreshSession()).kind, 'ANONYMOUS');
  assert.equal((await client.pair(f.service.owner.issuePairingCode().code)).kind, 'AUTHENTICATED');
}


async function decided(f, choice, text) {
  f.queue(choice, text);
  const result = await f.host.consider();
  assert.equal(result.kind, 'DECIDED'); assert.equal(result.choice, choice);
  if (choice !== 'PUBLIC_TEXT') assert.equal(result.delivery, null);
  assert.equal(f.resources.calls.active, false);
  return result;
}

scenario('subject cycles enter, consume once, remain silent, proactively express and leave over native HTTPS', async t => {
  const f = await fixture(t, { splitStream: true }), client = f.client();
  await pair(f, client); assert.equal((await f.connect(client)).kind, 'CONNECTED');
  assert.equal((await client.sendLive(INPUT)).kind, 'ACCEPTED_VOLATILE');
  await tick();
  assert.equal(f.rawCalls.length, 0, 'HTTP POST must not schedule a model decision');
  assert.equal(f.host.snapshot().state, 'AWAY');
  await decided(f, 'ENTER');
  assert.equal(f.context(0).mode, 'AWAY'); assert.equal(f.context(0).input, null);
  assert.equal(f.host.snapshot().state, 'PARTICIPATING');
  await decided(f, 'SILENT');
  assert.equal(f.context(1).input.kind, 'LIVE_INPUT_VOLATILE');
  assert.equal(f.context(1).input.text, INPUT);
  assert.equal(f.admitted.length, 0, 'a received input does not require public expression');
  const publication = await decided(f, 'PUBLIC_TEXT', PUBLIC_TEXT);
  assert.equal(f.context(2).input, null, 'consumed input must not reappear on the next cycle');
  assert.equal(publication.delivery.kind, 'UNKNOWN');
  await until(() => f.calls.some(x => x.path === '/api/live/acks' && x.status === 200), 'original client application ACK');
  assert.equal(f.admitted.length, 1); assert.equal(f.admitted[0].text, PUBLIC_TEXT);
  assert.equal(f.admitted[0].operationId, publication.delivery.operationId);
  const ack = f.calls.find(x => x.path === '/api/live/acks');
  assert.equal(ack.admittedBeforeSend, 1);
  assert.equal(JSON.stringify(f.host.snapshot()).includes(PUBLIC_TEXT), false);
  assert.equal(JSON.stringify(f.host.snapshot()).includes(INPUT), false);
  await decided(f, 'LEAVE'); assert.equal(f.host.snapshot().state, 'AWAY');
  const second = INPUT + ' AFTER_LEAVE';
  assert.equal((await client.sendLive(second)).kind, 'ACCEPTED_VOLATILE');
  assert.equal(f.rawCalls.length, 4);
  await decided(f, 'REST'); assert.equal(f.context(4).input, null);
  f.host.pause(); f.host.resume(); assert.equal(f.host.snapshot().state, 'AWAY');
  await decided(f, 'ENTER'); assert.equal(f.context(5).input, null);
  await decided(f, 'SILENT'); assert.equal(f.context(6).input.text, second);
  assert.equal(f.resources.budget.usage.total, 7);
  assert.equal(f.admitted.length, 1);
  await f.disconnected(client);
});

scenario('CONNECT and INPUT authority never grant DECIDE permission or consume the queued body', async t => {
  const f = await fixture(t), client = f.client();
  f.setPolicy('DECIDE_DENIED');
  await pair(f, client); assert.equal((await f.connect(client)).kind, 'CONNECTED');
  assert.equal((await client.sendLive(INPUT)).kind, 'ACCEPTED_VOLATILE');
  const blocked = await f.host.consider();
  assert.equal(blocked.kind, 'NOT_STARTED');
  assert.equal(f.rawCalls.length, 0); assert.equal(f.resources.budget.usage.total, 0);
  assert.equal(f.phases.includes('TAKE_INPUT'), false);
  assert.equal(f.host.snapshot().state, 'AWAY');
  f.setPolicy('CURRENT');
  await decided(f, 'ENTER'); await decided(f, 'SILENT');
  assert.equal(f.context(1).input.text, INPUT);
  assert.equal(f.admitted.length, 0);
  await f.disconnected(client);
});

scenario('a legitimate original application ACK remains valid after choosing LEAVE and pausing', async t => {
  const f = await fixture(t), client = f.client();
  await pair(f, client); assert.equal((await f.connect(client)).kind, 'CONNECTED');
  await decided(f, 'ENTER'); f.holdNextAck();
  const offered = await decided(f, 'PUBLIC_TEXT', PUBLIC_TEXT);
  assert.equal(offered.delivery.kind, 'UNKNOWN');
  await until(() => f.ackHeld(), 'actual ACK request must arrive before the deliberate handler hold');
  assert.equal(f.admitted.length, 1); assert.equal(f.calls.find(x => x.path === '/api/live/acks').status, null);
  await decided(f, 'LEAVE'); f.host.pause();
  assert.equal(f.host.snapshot().state, 'PAUSED');
  f.releaseAck();
  await until(() => f.calls.some(x => x.path === '/api/live/acks' && x.status === 200), 'ACK while Host is paused');
  assert.equal(f.received.filter(x => x.method === 'POST' && x.path === '/api/live/acks').length, 1);
  assert.equal(f.resources.budget.usage.total, 3);
  assert.equal(f.rawCalls.length, 3);
  assert.equal((await f.host.consider()).kind, 'NOT_STARTED');
  f.host.close(); assert.equal(f.host.snapshot().state, 'CLOSED');
  await f.disconnected(client);
});
