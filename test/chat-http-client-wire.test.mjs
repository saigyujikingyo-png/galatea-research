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

// Real client and server modules, native HTTPS bytes and explicit client CA.
// The cookie jar, storage and lock scheduling below are test adapters, not a
// browser cookie-policy acceptance or a deployed identity/subject authority.
// TEST ONLY, NEVER DEPLOY: this public dummy pair is embedded for isolated CI.
const CERT = testTLS.certificate;
const KEY = testTLS.key;
const FINGERPRINT = testTLS.fingerprint;
const KEY_NAME = 'galatea.chat.operations.v1';
const COOKIE_NAME = '__Host-galatea_session';
const SENDER = Object.freeze({ id: 'synthetic:wire-sender', displayName: '合成发件人' });
const CHANNEL = Object.freeze({ id: 'synthetic:wire-channel', displayName: '合成收件箱' });
const TEXT = 'SYNTHETIC_WIRE_PRIVATE_TEXT\n<plain text> 真实 TLS 合成测试。';
const scenario = (name, body) => test(name, { timeout: 15_000 }, body);

function localMetadata() {
  let raw = null, held = false, tail = Promise.resolve();
  const writes = [];
  const locks = { request(name, options, callback) {
    assert.equal(name, KEY_NAME); assert.equal(options.mode, 'exclusive');
    assert.notEqual(options.steal, true);
    const task = tail.then(async () => {
      options.signal.throwIfAborted(); assert.equal(held, false); held = true;
      try { return await callback({ name, mode: 'exclusive' }); }
      finally { held = false; }
    });
    tail = task.catch(() => {});
    return task;
  } };
  const storage = {
    getItem(name) { assert.equal(name, KEY_NAME); return raw; },
    setItem(name, value) {
      assert.equal(name, KEY_NAME); assert.equal(held, true);
      const parsed = JSON.parse(value);
      assert.deepEqual(Object.keys(parsed).sort(), ['operations', 'version']);
      for (const record of parsed.operations)
        assert.deepEqual(Object.keys(record).sort(), ['clientMessageId', 'serverEpoch', 'state']);
      writes.push(value); raw = value;
    },
    removeItem() { assert.fail('history must not be removed'); },
    clear() { assert.fail('history must not be cleared'); },
  };
  return { locks, storage, writes, get raw() { return raw; },
    operations: () => raw === null ? [] : JSON.parse(raw).operations };
}

async function wireFixture(t) {
  assert.equal(new X509Certificate(CERT).fingerprint256, FINGERPRINT);
  const metadata = localMetadata(), calls = [], received = [], requests = new Set(), sockets = new Set();
  const secrets = new Set();
  let current, origin, port, boot = 0, cookie = null, cookieVersions = 0, loseNextInboxAck = false;

  async function start(bindPort) {
    const thisBoot = ++boot;
    const server = createServer({ cert: CERT, key: KEY });
    let service;
    server.on('connection', socket => { sockets.add(socket); socket.once('close', () => sockets.delete(socket)); });
    server.on('request', (req, res) => {
      assert(req.socket instanceof TLSSocket); assert.equal(req.socket.encrypted, true);
      received.push({ boot: thisBoot, method: req.method, path: req.url, tls: true });
      service.handler(req, res);
    });
    await new Promise((resolve, reject) => {
      server.once('error', reject); server.listen(bindPort, '127.0.0.1', resolve);
    });
    port = server.address().port;
    const nextOrigin = `https://localhost:${port}`;
    if (origin !== undefined) assert.equal(nextOrigin, origin, 'restart keeps the same origin and metadata custody');
    origin = nextOrigin;
    service = createChatHttpService({ publicOrigin: origin, sender: SENDER, channel: CHANNEL });
    current = { server, service };
  }
  async function stop() {
    if (!current) return;
    const stopped = current; current = undefined;
    stopped.service.owner.close();
    const resourcesClosed = Promise.all([...requests, ...sockets].map(resource =>
      new Promise(resolve => resource.once('close', resolve))));
    for (const req of requests) req.destroy();
    const closed = new Promise((resolve, reject) => stopped.server.close(error => error ? reject(error) : resolve()));
    stopped.server.closeAllConnections();
    for (const socket of sockets) socket.destroy();
    await closed; await resourcesClosed;
    assert.equal(stopped.server.listening, false);
    assert.equal(sockets.size, 0); assert.equal(requests.size, 0);
  }
  t.after(async () => {
    await stop();
    assert.equal(calls.length, received.length, 'every attempted synthetic call reached the owned native handler');
    assert(calls.every(call => call.verifiedTLS), 'every call used an explicitly verified TLS peer');
    const byRoute = Object.fromEntries([...new Set(received.map(x => `${x.method} ${x.path.split('?')[0].replace(/\/receipts\/.+/, '/receipts/:id')}`))]
      .sort().map(route => [route, received.filter(x => `${x.method} ${x.path.split('?')[0].replace(/\/receipts\/.+/, '/receipts/:id')}` === route).length]));
    t.diagnostic(JSON.stringify({ nativeHttpsCalls: received.length, verifiedTlsCalls: calls.filter(x => x.verifiedTLS).length,
      inboxPosts: received.filter(x => x.method === 'POST' && x.path === '/api/inbox').length,
      allPosts: received.filter(x => x.method === 'POST').length, serviceBoots: boot, byRoute,
      openOwnedSockets: sockets.size, openOwnedRequests: requests.size, externalCalls: 0, modelCalls: 0,
      cookieAcceptance: 'SYNTHETIC_JAR_NOT_BROWSER' }));
  });
  await start(0);

  // The adapter adds only browser-owned transport metadata (Origin/Host/cookie)
  // and returns an unmodified native response stream. It never routes by model,
  // returns canned server JSON, retries, or disables TLS verification.
  function nativeFetch(path, init) {
    const url = new URL(path, origin);
    assert.equal(url.origin, origin); assert.equal(url.protocol, 'https:');
    assert.equal(init.credentials, 'same-origin'); assert.equal(init.redirect, 'error');
    assert.equal(init.cache, 'no-store');
    const headers = new Headers(init.headers);
    assert.equal(headers.has('cookie'), false); assert.equal(headers.has('origin'), false);
    const body = init.body === undefined ? null : Buffer.from(init.body, 'utf8');
    headers.set('host', new URL(origin).host);
    if (init.method === 'POST') headers.set('origin', origin);
    if (cookie !== null) headers.set('cookie', cookie);
    if (body !== null) headers.set('content-length', String(body.length));
    if (headers.has('x-csrf-token')) secrets.add(headers.get('x-csrf-token'));
    const call = { boot, method: init.method, path: url.pathname + url.search, verifiedTLS: false,
      status: null, lostAck: false, publicResponse: null };
    if (url.pathname === '/api/inbox' && init.method === 'POST') {
      const letter = JSON.parse(init.body);
      assert.deepEqual(Object.keys(letter).sort(), ['clientMessageId', 'serverEpoch', 'text', 'version']);
      assert.equal(letter.text, TEXT);
      assert(metadata.operations().some(x => x.clientMessageId === letter.clientMessageId &&
        x.serverEpoch === letter.serverEpoch && x.state === 'UNKNOWN'), 'persist UNKNOWN before actual HTTPS dispatch');
    }
    calls.push(call);
    return new Promise((resolve, reject) => {
      const req = request({ hostname: '127.0.0.1', port, servername: 'localhost', method: init.method,
        path: call.path, headers: Object.fromEntries(headers), ca: CERT, rejectUnauthorized: true, agent: false }, res => {
        try {
          const socket = req.socket;
          assert(socket instanceof TLSSocket); assert.equal(socket.authorized, true);
          assert.equal(socket.getPeerCertificate().fingerprint256, FINGERPRINT);
          call.verifiedTLS = true; call.status = res.statusCode;
          if (res.headers['set-cookie'] !== undefined) {
            assert.equal(res.headers['set-cookie'].length, 1);
            const supplied = res.headers['set-cookie'][0];
            assert.match(supplied, /^__Host-galatea_session=[A-Za-z0-9_-]{43};/);
            for (const flag of [/;\s*Secure(?:;|$)/i, /;\s*HttpOnly(?:;|$)/i, /;\s*SameSite=Strict(?:;|$)/i, /;\s*Path=\/(?:;|$)/i])
              assert.match(supplied, flag);
            assert.equal(/;\s*Domain=/i.test(supplied), false);
            const next = supplied.split(';')[0]; secrets.add(next.slice(COOKIE_NAME.length + 1));
            if (next !== cookie) cookieVersions++;
            cookie = next;
          }
          const responseHeaders = new Headers();
          for (const [name, value] of Object.entries(res.headers)) {
            if (name === 'set-cookie') continue; // forbidden to browser page JavaScript
            if (value !== undefined) responseHeaders.set(name, Array.isArray(value) ? value.join(', ') : value);
          }
          const chunks = []; let total = 0;
          const bytes = Readable.toWeb(res).pipeThrough(new TransformStream({
            transform(chunk, controller) {
              total += chunk.byteLength;
              if (total > 32768) throw new Error('SYNTHETIC_RESPONSE_BOUND');
              chunks.push(Buffer.from(chunk)); controller.enqueue(chunk);
            },
            flush() {
              const json = JSON.parse(Buffer.concat(chunks).toString('utf8'));
              // Retain only public reconciliation fields for effect assertions.
              call.publicResponse = Object.fromEntries(['serverEpoch', 'requestServerEpoch', 'kind', 'messageId', 'acceptedAt']
                .filter(key => Object.hasOwn(json, key)).map(key => [key, json[key]]));
            },
          }));
          const response = new Response(bytes, { status: res.statusCode, headers: responseHeaders });
          if (loseNextInboxAck && call.method === 'POST' && url.pathname === '/api/inbox') {
            loseNextInboxAck = false; assert.equal(res.statusCode, 202); call.lostAck = true;
            // Native headers arrived after acceptance; deliberately lose the body.
            res.destroy(new Error('SYNTHETIC_ACK_BODY_LOSS'));
          }
          resolve(response);
        } catch (error) { res.destroy(); req.destroy(); reject(error); }
      });
      requests.add(req);
      const abort = () => req.destroy(new Error('SYNTHETIC_FETCH_ABORT'));
      init.signal.addEventListener('abort', abort, { once: true });
      req.once('close', () => { requests.delete(req); init.signal.removeEventListener('abort', abort); });
      req.once('error', reject);
      req.setTimeout(5_000, () => req.destroy(new Error('SYNTHETIC_SOCKET_DEADLINE')));
      if (init.signal.aborted) abort();
      else req.end(body);
    });
  }
  const client = () => createChatClient({ fetch: nativeFetch, storage: metadata.storage,
    locks: metadata.locks, crypto: { randomUUID }, timeoutMs: 3_000 });
  function pairingCode() {
    const issued = current.service.owner.issuePairingCode(); secrets.add(issued.code); return issued.code;
  }
  function assertPrivateMetadata() {
    assert(!metadata.raw.includes(TEXT));
    for (const value of secrets) assert(!metadata.raw.includes(value), 'no code, cookie or CSRF in operation storage');
    assert.deepEqual(JSON.parse(metadata.raw), { version: 1, operations: metadata.operations() });
  }
  return { client, pairingCode, metadata, calls, received, assertPrivateMetadata,
    get cookieVersions() { return cookieVersions; },
    inboxPosts: () => received.filter(x => x.method === 'POST' && x.path === '/api/inbox').length,
    loseNextAck() { loseNextInboxAck = true; },
    async restart() { const ownedPort = port; await stop(); await start(ownedPort); } };
}

async function pairClient(f, client) {
  assert.equal((await client.refreshSession()).kind, 'ANONYMOUS');
  assert.equal((await client.pair(f.pairingCode())).kind, 'AUTHENTICATED');
  assert.deepEqual(client.getSession(), { status: 'AUTHENTICATED', sender: SENDER, channel: CHANNEL });
}

scenario('real HTTPS wire preserves an accepted receipt across logout and a new same-identity session', async t => {
  const f = await wireFixture(t), client = f.client();
  await pairClient(f, client);
  const sent = await client.submit(TEXT);
  assert.equal(sent.kind, 'ACCEPTED_VOLATILE'); assert.equal(f.inboxPosts(), 1);
  const originalReceipt = f.calls.find(x => x.path === '/api/inbox').publicResponse;
  assert.equal((await client.queryReceipt(sent.operation)).kind, 'CONFIRMED');
  assert.deepEqual(f.calls.at(-1).publicResponse, originalReceipt);
  assert.equal((await client.logout()).kind, 'ANONYMOUS');
  const beforeDenied = f.calls.length;
  assert.equal((await client.submit(TEXT)).kind, 'UNAVAILABLE'); assert.equal(f.calls.length, beforeDenied);
  const beforeReload = f.calls.length, reloaded = f.client();
  assert.equal(f.calls.length, beforeReload, 'constructing a new helper does not replay');
  await pairClient(f, reloaded);
  const queried = await reloaded.queryReceipt(sent.operation);
  assert.equal(queried.kind, 'CONFIRMED'); assert.equal(queried.acceptedAt, sent.acceptedAt);
  assert.deepEqual(f.calls.at(-1).publicResponse, originalReceipt);
  assert.equal(f.cookieVersions, 4); assert.equal(f.inboxPosts(), 1);
  assert.deepEqual(f.metadata.operations(), [sent.operation]);
  f.assertPrivateMetadata(); assert.equal(f.received.length, 8);
});

scenario('real HTTPS lost ACK remains UNKNOWN until a manual receipt GET after helper reload', async t => {
  const f = await wireFixture(t), client = f.client();
  await pairClient(f, client); f.loseNextAck();
  const lost = await client.submit(TEXT);
  assert.equal(lost.kind, 'UNKNOWN'); assert.equal(lost.operation.state, 'UNKNOWN');
  assert.equal(f.inboxPosts(), 1);
  const dispatched = f.calls.find(x => x.path === '/api/inbox');
  assert.equal(dispatched.status, 202); assert.equal(dispatched.lostAck, true);
  const beforeReload = f.calls.length, snapshot = f.metadata.raw, reloaded = f.client();
  assert.equal(f.calls.length, beforeReload); assert.equal(f.metadata.raw, snapshot);
  assert.equal((await reloaded.refreshSession()).kind, 'AUTHENTICATED');
  const reconciled = await reloaded.queryReceipt(lost.operation);
  assert.equal(reconciled.kind, 'CONFIRMED'); assert.equal(reconciled.operation.state, 'ACCEPTED_VOLATILE');
  assert.deepEqual(f.metadata.operations(), [{ ...lost.operation, state: 'ACCEPTED_VOLATILE' }]);
  assert.equal(f.inboxPosts(), 1); f.assertPrivateMetadata(); assert.equal(f.received.length, 5);
});

scenario('real HTTPS service restart changes epoch but never replays or clears old UNKNOWN', async t => {
  const f = await wireFixture(t), client = f.client();
  await pairClient(f, client); f.loseNextAck();
  const lost = await client.submit(TEXT);
  assert.equal(lost.kind, 'UNKNOWN'); assert.equal(f.inboxPosts(), 1);
  const snapshot = f.metadata.raw, beforeRestart = f.calls.length;
  await f.restart();
  assert.equal(f.calls.length, beforeRestart, 'listener restart itself issues no request');
  const reloaded = f.client();
  assert.equal(f.calls.length, beforeRestart); assert.equal(f.metadata.raw, snapshot);
  await pairClient(f, reloaded);
  const newEpoch = f.calls.at(-1).publicResponse.serverEpoch;
  assert.notEqual(newEpoch, lost.operation.serverEpoch);
  const query = await reloaded.queryReceipt(lost.operation);
  assert.equal(query.kind, 'NOT_CONFIRMED'); assert.equal(query.operation.state, 'UNKNOWN');
  assert.deepEqual(f.calls.at(-1).publicResponse, { serverEpoch: newEpoch,
    requestServerEpoch: lost.operation.serverEpoch, kind: 'UNKNOWN' });
  assert.equal((await reloaded.refreshSession()).kind, 'AUTHENTICATED');
  assert.equal(f.metadata.raw, snapshot); assert.equal(f.inboxPosts(), 1);
  f.assertPrivateMetadata(); assert.equal(f.received.length, 7);
});
