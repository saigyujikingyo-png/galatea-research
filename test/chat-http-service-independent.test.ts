import { makeTestLeaf } from './fixtures/ephemeral-tls.ts';
const testTLS = makeTestLeaf('localhost');
import assert from 'node:assert/strict';
import { randomUUID, X509Certificate } from 'node:crypto';
import { createServer as createHttpsServer, request as httpsRequest } from 'node:https';
import { createServer as createHttpServer, request as httpRequest } from 'node:http';
import type { IncomingMessage, ServerResponse, ClientRequest, OutgoingHttpHeaders } from 'node:http';
import type { AddressInfo, Socket } from 'node:net';
import type { Duplex } from 'node:stream';
import { TLSSocket } from 'node:tls';
import { setTimeout as delay } from 'node:timers/promises';
import { test } from 'node:test';
import type { TestContext } from 'node:test';
import { createChatHttpService } from '../src/chat-http-service.ts';

// Independent of the author's implementation. Frozen contract 0ecffc2268c9.
// TEST ONLY, NEVER DEPLOY. Coordinator-generated, public synthetic TLS material;
// these are not user credentials. No runtime file reads or global trust changes.
const CERT: string = testTLS.certificate;
const KEY: string = testTLS.key;
const FINGERPRINT = testTLS.fingerprint;
const COOKIE = '__Host-galatea_session';
const SENDER = { id: 'synthetic:sender', displayName: '合成发件人' };
const CHANNEL = { id: 'synthetic:inbox', displayName: '合成收件箱' };
const TEXT = 'SYNTHETIC_PRIVATE_BODY\n<plain text> 原样保留。';
const UNIX_MS = 1_790_000_000_000;
const tick = () => new Promise<void>(resolve => setImmediate(resolve));
const scenario = (name: string, body: (t: TestContext) => Promise<void>) => test(name, { timeout: 12_000 }, body);
function deferred<T>() {
  let resolve!: (value: T) => void;
  const promise = new Promise<T>(yes => { resolve = yes; });
  return { promise, resolve };
}
type Json = Record<string, any>;
type Reply = { status: number; headers: IncomingMessage['headers']; body: Json | null; raw: string; transportError?: string };
type Session = { cookie: string; csrf: string; epoch: string };
type Seen = { request: IncomingMessage; response: ServerResponse };
type RequestOptions = { session?: Session; value?: unknown; raw?: Buffer; headers?: OutgoingHttpHeaders;
  omitOrigin?: boolean; method?: string; abortAck?: boolean };
function clockFixture() {
  const value = { mono: 1_000, wall: UNIX_MS };
  const hooks: { mono?: () => void; wall?: () => void } = {};
  return { value, hooks, clock: {
    monotonic: () => { hooks.mono?.(); return value.mono; },
    wall: () => { hooks.wall?.(); return value.wall; },
  } };
}
async function fixture(t: TestContext, time = clockFixture()) {
  assert.equal(new X509Certificate(CERT).fingerprint256, FINGERPRINT);
  const server = createHttpsServer({ key: KEY, cert: CERT });
  const sockets = new Set<Duplex>(), requests = new Set<ClientRequest>();
  const arrivals = new Map<string, ReturnType<typeof deferred<Seen>>>();
  let service: ReturnType<typeof createChatHttpService> | undefined;
  server.on('connection', socket => { sockets.add(socket); socket.once('close', () => sockets.delete(socket)); });
  t.after(async () => {
    try { service?.owner.close(); } finally {
      for (const req of requests) req.destroy();
      for (const socket of sockets) socket.destroy();
      if (server.listening) await new Promise<void>(resolve => server.close(() => resolve()));
    }
  });
  await new Promise<void>((resolve, reject) => {
    server.once('error', reject); server.listen(0, '127.0.0.1', resolve);
  });
  const port = (server.address() as AddressInfo).port, origin = `https://localhost:${port}`;
  service = createChatHttpService({ publicOrigin: origin, sender: SENDER, channel: CHANNEL, clock: time.clock });
  const active = service;
  server.on('request', (req, res) => {
    const id = req.headers['x-synthetic-request-id'];
    if (typeof id === 'string') arrivals.get(id)?.resolve({ request: req, response: res });
    active.handler(req, res);
  });
  function start(path: string, options: RequestOptions = {}) {
    const marker = randomUUID(), arrival = deferred<Seen>(); arrivals.set(marker, arrival);
    const data = options.raw ?? (options.value === undefined ? Buffer.alloc(0) : Buffer.from(JSON.stringify(options.value)));
    const method = options.method ?? (options.value === undefined && options.raw === undefined ? 'GET' : 'POST');
    const headers: OutgoingHttpHeaders = { Host: `localhost:${port}`, 'X-Synthetic-Request-Id': marker,
      ...(method === 'POST' ? { 'Content-Type': 'application/json', 'Content-Length': String(data.length) } : {}),
      ...(method === 'POST' && !options.omitOrigin ? { Origin: origin } : {}),
      ...(options.session ? { Cookie: options.session.cookie, 'X-CSRF-Token': options.session.csrf } : {}),
      ...options.headers };
    for (const key of Object.keys(headers)) if (headers[key] === undefined) delete headers[key];
    const response = deferred<Reply>(); let settled = false, verifiedTLS = false;
    const finish = (reply: Reply) => { if (!settled) { settled = true; response.resolve(reply); } };
    const req = httpsRequest({ hostname: '127.0.0.1', port, servername: 'localhost', path, method, headers,
      ca: CERT, rejectUnauthorized: true, agent: false }, res => {
      if (options.abortAck) {
        // Response headers prove the service committed its ACK, but this client
        // deliberately loses its body. Reconciliation must use the original ID.
        res.destroy(); req.destroy(); finish({ status: 0, headers: {}, body: null, raw: '', transportError: 'SYNTHETIC_ACK_LOSS' });
        return;
      }
      const chunks: Buffer[] = []; let bytes = 0;
      res.on('data', (chunk: Buffer) => {
        bytes += chunk.length;
        if (bytes > 32768) { req.destroy(); finish({ status: 0, headers: {}, body: null, raw: '', transportError: 'RESPONSE_OVERFLOW' }); }
        else chunks.push(chunk);
      });
      res.once('end', () => {
        const raw = Buffer.concat(chunks).toString('utf8'); let body: Json | null = null;
        try { body = JSON.parse(raw) as Json; } catch { /* Assert the wire separately. */ }
        finish({ status: res.statusCode ?? 0, headers: res.headers, body, raw });
      });
      res.once('error', () => finish({ status: 0, headers: {}, body: null, raw: '', transportError: 'RESPONSE_ERROR' }));
      res.once('close', () => { if (!res.complete) finish({ status: 0, headers: {}, body: null, raw: '', transportError: 'INCOMPLETE_RESPONSE' }); });
    });
    req.once('socket', socket => {
      assert(socket instanceof TLSSocket);
      socket.once('secureConnect', () => {
        verifiedTLS = socket.authorized && socket.getPeerCertificate().fingerprint256 === FINGERPRINT;
      });
    });
    requests.add(req); req.once('close', () => requests.delete(req));
    req.once('error', () => finish({ status: 0, headers: {}, body: null, raw: '', transportError: 'REQUEST_ERROR' }));
    req.setTimeout(8_000, () => { req.destroy(); finish({ status: 0, headers: {}, body: null, raw: '', transportError: 'TEST_NETWORK_DEADLINE' }); });
    return { req, data, response: response.promise, arrival: arrival.promise, get verifiedTLS() { return verifiedTLS; } };
  }
  async function request(path: string, options: RequestOptions = {}): Promise<Reply> {
    const call = start(path, options); call.req.end(call.data); const reply = await call.response;
    assert.equal(call.verifiedTLS, true, 'the actual client must verify the dedicated certificate'); return reply;
  }
  async function slow(path: string, options: RequestOptions) {
    const call = start(path, options);
    assert(call.data.length > 1); call.req.flushHeaders(); call.req.write(call.data.subarray(0, 1));
    const seen = await call.arrival; await tick();
    assert.equal(seen.request.complete, false); assert.equal(seen.response.writableEnded, false, 'the authenticated request must reach body admission');
    return { ...call, seen, finish: async () => { call.req.end(call.data.subarray(1)); return await call.response; } };
  }
  async function anonymous(): Promise<Session> {
    const reply = await request('/api/session'); wire(reply, 200); assert.equal(reply.body!.state, 'anonymous'); return session(reply);
  }
  async function login(): Promise<Session> {
    const anon = await anonymous(), grant = active.owner.issuePairingCode();
    assert.match(grant.code, /^[A-Za-z0-9_-]{43}$/u); assert.equal(grant.validForMs, 300_000);
    const reply = await request('/api/session', { session: anon, value: { version: 1, pairingCode: grant.code } });
    wire(reply, 200); assert.equal(reply.body!.state, 'authenticated');
    assert.deepEqual(reply.body!.sender, SENDER); assert.deepEqual(reply.body!.channel, CHANNEL);
    const result = session(reply); assert.notEqual(result.cookie, anon.cookie); assert.notEqual(result.csrf, anon.csrf); return result;
  }
  return { service: active, time, origin, request, start, slow, login, anonymous };
}
function wire(reply: Reply, status: number) {
  assert.equal(reply.status, status, reply.transportError ?? reply.raw);
  assert.match(String(reply.headers['content-type']), /^application\/json\b/u);
  assert.equal(reply.headers['cache-control'], 'no-store'); assert(reply.body); assert.equal(reply.body.version, 1);
  assert(!reply.raw.includes(TEXT)); assert(!reply.headers['access-control-allow-origin']);
}
function session(reply: Reply): Session {
  const values = reply.headers['set-cookie']; assert(values?.length === 1);
  const cookie = values[0]!;
  assert.match(cookie, /^__Host-galatea_session=[A-Za-z0-9_-]{43}(?:;|$)/u);
  for (const flag of [/;\s*Secure(?:;|$)/iu, /;\s*HttpOnly(?:;|$)/iu, /;\s*SameSite=Strict(?:;|$)/iu, /;\s*Path=\/(?:;|$)/iu]) assert.match(cookie, flag);
  assert(!/;\s*Domain=/iu.test(cookie)); assert.match(reply.body!.csrfToken, /^[A-Za-z0-9_-]{43}$/u);
  assert.notEqual(cookie.split(';')[0]!.slice(COOKIE.length + 1), reply.body!.csrfToken, 'public CSRF must not be the opaque credential');
  assert.match(reply.body!.serverEpoch, /^[0-9a-f]{8}(?:-[0-9a-f]{4}){3}-[0-9a-f]{12}$/u);
  return { cookie: cookie.split(';')[0]!, csrf: reply.body!.csrfToken as string, epoch: reply.body!.serverEpoch as string };
}
const message = (s: Session, text = TEXT, id = randomUUID()) => ({ version: 1, serverEpoch: s.epoch, clientMessageId: id, text });
const receiptPath = (epoch: string, id: string) => `/api/inbox/receipts/${id}?serverEpoch=${epoch}`;
function notAccepted(reply: Reply) { assert(reply.status !== 200 && reply.status !== 202, 'a fenced request must not return an accepted receipt'); }
async function unknown(f: Awaited<ReturnType<typeof fixture>>, who: Session, input: ReturnType<typeof message>) {
  const result = await f.request(receiptPath(input.serverEpoch, input.clientMessageId), { session: who });
  wire(result, 200); assert.deepEqual(result.body, { version: 1, serverEpoch: who.epoch,
    requestServerEpoch: input.serverEpoch, clientMessageId: input.clientMessageId, kind: 'UNKNOWN' });
}

scenario('native HTTPS consumes a normal body and binds an honest volatile receipt without exposing text', async t => {
  const f = await fixture(t), who = await f.login(), input = message(who);
  const call = f.start('/api/inbox', { session: who, value: input }); call.req.end(call.data);
  const reply = await call.response, seen = await call.arrival; wire(reply, 202);
  assert.equal(call.verifiedTLS, true); assert.equal(seen.request.complete, true);
  assert.deepEqual(Object.keys(reply.body!).sort(), ['acceptedAt', 'clientMessageId', 'kind', 'messageId', 'serverEpoch', 'version']);
  assert.equal(reply.body!.acceptedAt, UNIX_MS); assert.equal(reply.body!.kind, 'ACCEPTED_VOLATILE');
  assert.equal(reply.body!.clientMessageId, input.clientMessageId); assert.equal(reply.body!.serverEpoch, who.epoch);
  assert.match(reply.body!.messageId, /^[0-9a-f]{8}(?:-[0-9a-f]{4}){3}-[0-9a-f]{12}$/u);
  const queried = await f.request(receiptPath(who.epoch, input.clientMessageId), { session: who }); wire(queried, 200);
  assert.deepEqual(queried.body, reply.body);
  const loggedOut = await f.request('/api/logout', { session: who, value: { version: 1 } }); wire(loggedOut, 200);
  assert.equal(loggedOut.body!.state, 'anonymous'); assert.notEqual(session(loggedOut).cookie, who.cookie);
  notAccepted(await f.request('/api/inbox', { session: who, value: message(who, 'revoked credential') }));
});
scenario('a wall callback crossing the monotonic expiry cannot accept a completed native body', async t => {
  const f = await fixture(t), who = await f.login(), input = message(who);
  const expiresAt = f.time.value.mono + 30 * 60_000;
  f.time.value.mono = expiresAt - 1;
  const pending = await f.slow('/api/inbox', { session: who, value: input });
  let wallCalls = 0;
  f.time.hooks.wall = () => {
    delete f.time.hooks.wall;
    assert.equal(pending.seen.request.complete, true);
    wallCalls += 1;
    f.time.value.mono = expiresAt;
  };
  const reply = await pending.finish();
  assert.equal(wallCalls, 1); assert.equal(f.time.value.wall, UNIX_MS);
  wire(reply, 401); assert.equal(reply.body!.error.code, 'UNAUTHENTICATED');
  await unknown(f, await f.login(), input);
});
for (const action of ['logout', 'revoke', 'expiry', 'close'] as const)
scenario(`a slow native body cannot cross ${action}, even if another valid session now exists`, async t => {
  const f = await fixture(t), original = await f.login(), input = message(original);
  const pending = await f.slow('/api/inbox', { session: original, value: input });
  if (action === 'logout') wire(await f.request('/api/logout', { session: original, value: { version: 1 } }), 200);
  else if (action === 'revoke') f.service.owner.revokeSessions();
  else if (action === 'expiry') f.time.value.mono += 30 * 60_000;
  else f.service.owner.close();
  const replacement = action === 'close' ? null : await f.login();
  notAccepted(await pending.finish());
  if (replacement) await unknown(f, replacement, input);
  else { assert.throws(() => f.service.owner.issuePairingCode()); notAccepted(await f.request('/api/session')); }
});
scenario('replacement pairing code invalidates the code inside an already-reading native request', async t => {
  const f = await fixture(t), anon = await f.anonymous(), old = f.service.owner.issuePairingCode();
  const pending = await f.slow('/api/session', { session: anon, value: { version: 1, pairingCode: old.code } });
  const fresh = f.service.owner.issuePairingCode(); assert.notEqual(fresh.code, old.code);
  const denied = await pending.finish(); wire(denied, 401); assert.equal(denied.body!.error.code, 'PAIRING_DENIED');
  const nextAnon = await f.anonymous();
  const accepted = await f.request('/api/session', { session: nextAnon, value: { version: 1, pairingCode: fresh.code } }); wire(accepted, 200);
});
scenario('two anonymous sessions racing one pairing code can create only one authenticated session', async t => {
  const f = await fixture(t), a = await f.anonymous(), b = await f.anonymous(), grant = f.service.owner.issuePairingCode();
  const first = await f.slow('/api/session', { session: a, value: { version: 1, pairingCode: grant.code } });
  const second = await f.slow('/api/session', { session: b, value: { version: 1, pairingCode: grant.code } });
  const outcomes = await Promise.all([first.finish(), second.finish()]);
  assert.deepEqual(outcomes.map(r => r.status).sort(), [200, 401]);
  const denied = outcomes.find(r => r.status === 401)!; assert.equal(denied.body!.error.code, 'PAIRING_DENIED');
});
scenario('expiry belongs to the pairing grant, not a later anonymous session', async t => {
  const f = await fixture(t), grant = f.service.owner.issuePairingCode();
  f.time.value.mono += 300_000; const anon = await f.anonymous();
  const reply = await f.request('/api/session', { session: anon, value: { version: 1, pairingCode: grant.code } });
  wire(reply, 401); assert.equal(reply.body!.error.code, 'PAIRING_DENIED');
});
for (const action of ['revoke', 'close'] as const)
scenario(`a clock callback after complete body consumption cannot ${action} and then resume admission`, async t => {
  const f = await fixture(t), who = await f.login(), input = message(who);
  const pending = await f.slow('/api/inbox', { session: who, value: input }); let called = 0;
  const observe = () => {
    if (!pending.seen.request.complete) return;
    delete f.time.hooks.wall; delete f.time.hooks.mono; called++;
    if (action === 'revoke') f.service.owner.revokeSessions(); else f.service.owner.close();
  };
  f.time.hooks.wall = observe; f.time.hooks.mono = observe;
  notAccepted(await pending.finish()); assert.equal(called, 1, 'admission must recheck current time after reading');
  if (action === 'revoke') await unknown(f, await f.login(), input);
  else assert.throws(() => f.service.owner.issuePairingCode());
});
for (const invalid of [-1, Number.NaN, Number.POSITIVE_INFINITY, 999])
scenario(`a bad monotonic observation ${String(invalid)} permanently closes authority instead of resetting it`, async t => {
  const f = await fixture(t), who = await f.login(); f.time.value.mono = invalid;
  notAccepted(await f.request('/api/inbox', { session: who, value: message(who) }));
  f.time.value.mono = 2_000; assert.throws(() => f.service.owner.issuePairingCode());
  notAccepted(await f.request('/api/session'));
});
scenario('GET and a backward wall clock do not extend an authenticated monotonic TTL', async t => {
  const f = await fixture(t), who = await f.login();
  f.time.value.mono += 29 * 60_000; f.time.value.wall -= 86_400_000;
  const refreshed = await f.request('/api/session', { session: who }); wire(refreshed, 200); assert.equal(refreshed.body!.state, 'authenticated');
  f.time.value.mono += 60_000;
  const input = message(who); notAccepted(await f.request('/api/inbox', { session: who, value: input }));
  await unknown(f, await f.login(), input);
});
scenario('new sessions preserve original receipt identity and cannot reinterpret an existing ID', async t => {
  const f = await fixture(t), who = await f.login(), input = message(who);
  const original = await f.request('/api/inbox', { session: who, value: input }); wire(original, 202);
  f.service.owner.revokeSessions(); const later = await f.login(); f.time.value.wall += 500;
  const replay = await f.request('/api/inbox', { session: later, value: input }); wire(replay, 200); assert.deepEqual(replay.body, original.body);
  const conflict = await f.request('/api/inbox', { session: later, value: { ...input, text: 'synthetic different text' } });
  wire(conflict, 409); assert.equal(conflict.body!.error.code, 'IDEMPOTENCY_CONFLICT');
  const query = await f.request(receiptPath(input.serverEpoch, input.clientMessageId), { session: later });
  wire(query, 200); assert.deepEqual(query.body, original.body);
});
scenario('an ACK body lost on a native connection is reconciled only by a manual receipt GET', async t => {
  const f = await fixture(t), who = await f.login(), input = message(who);
  const lost = await f.request('/api/inbox', { session: who, value: input, abortAck: true }); assert.equal(lost.status, 0);
  const query = await f.request(receiptPath(who.epoch, input.clientMessageId), { session: who }); wire(query, 200);
  assert.equal(query.body!.kind, 'ACCEPTED_VOLATILE'); assert.equal(query.body!.clientMessageId, input.clientMessageId);
});
scenario('a fresh service boot cannot accept an old-epoch POST or confirm old volatile custody', async t => {
  const old = await fixture(t), who = await old.login(), input = message(who);
  wire(await old.request('/api/inbox', { session: who, value: input }), 202); old.service.owner.close();
  const next = await fixture(t), current = await next.login(); assert.notEqual(current.epoch, who.epoch);
  await unknown(next, current, input);
  const replay = await next.request('/api/inbox', { session: current, value: input }); wire(replay, 409);
  assert.equal(replay.body!.error.code, 'EPOCH_CHANGED'); await unknown(next, current, input);
});
scenario('64 retained operations refuse the next new record but still reconcile the original receipt', async t => {
  const f = await fixture(t), who = await f.login(); let first!: ReturnType<typeof message>, receipt!: Json;
  for (let i = 0; i < 64; i++) {
    const input = message(who, `synthetic letter ${i}`), reply = await f.request('/api/inbox', { session: who, value: input });
    wire(reply, 202); if (i === 0) { first = input; receipt = reply.body!; }
  }
  const extra = message(who, 'synthetic overflow'), denied = await f.request('/api/inbox', { session: who, value: extra });
  wire(denied, 429); assert.equal(denied.body!.error.code, 'CAPACITY'); await unknown(f, who, extra);
  const duplicate = await f.request('/api/inbox', { session: who, value: first }); wire(duplicate, 200); assert.deepEqual(duplicate.body, receipt);
});
scenario('JSON-escaped text reaches the byte budget before the record count and never erases earlier ACKs', async t => {
  const f = await fixture(t), who = await f.login(), text = '\0'.repeat(4096);
  let accepted = 0, first!: ReturnType<typeof message>, receipt!: Json, refused: ReturnType<typeof message> | undefined;
  for (let i = 0; i < 64; i++) {
    const input = message(who, text), reply = await f.request('/api/inbox', { session: who, value: input });
    if (reply.status === 429) { wire(reply, 429); assert.equal(reply.body!.error.code, 'CAPACITY'); refused = input; break; }
    wire(reply, 202); accepted++; if (i === 0) { first = input; receipt = reply.body!; }
  }
  assert(accepted > 0 && accepted < 43, '43 serialized 4096-NUL bodies alone exceed 1 MiB'); assert(refused);
  await unknown(f, who, refused);
  const duplicate = await f.request('/api/inbox', { session: who, value: first }); wire(duplicate, 200); assert.deepEqual(duplicate.body, receipt);
});
scenario('session replacement works at capacity while a 65th anonymous session is refused', async t => {
  const f = await fixture(t), sessions: Session[] = [];
  for (let i = 0; i < 64; i++) sessions.push(await f.anonymous());
  const firstSession = sessions[0];
  assert(firstSession);
  const full = await f.request('/api/session'); wire(full, 429); assert.equal(full.body!.error.code, 'CAPACITY');
  const grant = f.service.owner.issuePairingCode(), paired = await f.request('/api/session', {
    session: firstSession, value: { version: 1, pairingCode: grant.code } }); wire(paired, 200);
  const authenticated = session(paired), out = await f.request('/api/logout', { session: authenticated, value: { version: 1 } }); wire(out, 200);
  f.time.value.mono += 300_000; await f.anonymous();
});
scenario('sixteen real slow bodies consume the read budget and aborted readers release it', async t => {
  const f = await fixture(t), who = await f.login(), held = [];
  for (let i = 0; i < 16; i++) held.push(await f.slow('/api/inbox', { session: who, value: message(who, `held ${i}`) }));
  const extra = message(who), denied = await f.request('/api/inbox', { session: who, value: extra });
  wire(denied, 429); assert.equal(denied.body!.error.code, 'CAPACITY');
  const closed = Promise.all(held.map(call => new Promise<void>(resolve => call.seen.request.once('close', resolve))));
  for (const call of held) call.req.destroy();
  await Promise.all(held.map(call => call.response));
  await closed; await tick();
  await unknown(f, who, extra);
  wire(await f.request('/api/inbox', { session: who, value: message(who, 'after aborted readers') }), 202);
});
scenario('a trickling native body cannot restart the fixed five-second total deadline', async t => {
  const f = await fixture(t), who = await f.login(), input = message(who);
  const pending = await f.slow('/api/inbox', { session: who, value: input });
  const began = performance.now();
  await delay(3_000);
  assert.equal(pending.seen.response.writableEnded, false, 'a valid partial body remains eligible before its deadline');
  pending.req.write(pending.data.subarray(1, 2));
  const reply = await pending.response;
  assert(performance.now() - began < 7_000, 'the service must stop before the independent 8s client watchdog');
  assert.notEqual(reply.transportError, 'TEST_NETWORK_DEADLINE'); notAccepted(reply);
  await unknown(f, who, input);
  wire(await f.request('/api/inbox', { session: who, value: message(who, 'after expired body read') }), 202);
});
for (const fault of ['origin', 'csrf', 'duplicate-origin', 'duplicate-csrf', 'duplicate-cookie', 'extra-identity', 'encoded', 'overflow', 'overflow-chunked', 'bad-utf8'] as const)
scenario(`untrusted ${fault} input cannot create a mailbox record`, async t => {
  const f = await fixture(t), who = await f.login(), input = message(who), options: RequestOptions = { session: who, value: input };
  if (fault === 'origin') options.headers = { Origin: 'https://other.synthetic.invalid' };
  if (fault === 'csrf') options.headers = { 'X-CSRF-Token': 'x'.repeat(43) };
  if (fault === 'duplicate-origin') options.headers = { Origin: [f.origin, f.origin] };
  if (fault === 'duplicate-csrf') options.headers = { 'X-CSRF-Token': [who.csrf, who.csrf] };
  if (fault === 'duplicate-cookie') options.headers = { Cookie: `${who.cookie}; ${who.cookie}` };
  if (fault === 'extra-identity') options.value = { ...input, sender: 'synthetic:forged', policy: 'self' };
  if (fault === 'encoded') options.headers = { 'Content-Encoding': 'gzip' };
  if (fault === 'overflow' || fault === 'overflow-chunked') options.raw = Buffer.from(JSON.stringify(input) + ' '.repeat(32768));
  if (fault === 'overflow-chunked') options.headers = { 'Content-Length': undefined, 'Transfer-Encoding': 'chunked' };
  if (fault === 'bad-utf8') {
    // Invalid bytes are INSIDE a JSON string: replacement decoding would leave
    // parseable JSON and incorrectly accept it. Invalid trailing JSON would not
    // distinguish strict UTF-8 decoding from JSON.parse alone.
    const [prefix, suffix] = JSON.stringify({ ...input, text: 'SYNTHETIC_INVALID_UTF8' }).split('SYNTHETIC_INVALID_UTF8');
    options.raw = Buffer.concat([Buffer.from(prefix!), Buffer.from([0xff]), Buffer.from(suffix!)]);
  }
  if (fault === 'overflow-chunked') {
    const call = f.start('/api/inbox', options); call.req.end(call.data);
    const seen = await call.arrival, reply = await call.response;
    assert.equal(call.verifiedTLS, true);
    assert.equal(seen.request.headers['transfer-encoding'], 'chunked');
    assert.equal(seen.request.headers['content-length'], undefined);
    wire(reply, 400); assert.equal(reply.body!.error.code, 'INVALID_REQUEST'); notAccepted(reply);
  } else notAccepted(await f.request('/api/inbox', options));
  await unknown(f, who, input);
});
scenario('the exact 32768-byte JSON body is usable and no sender field is required', async t => {
  const f = await fixture(t), who = await f.login(), input = message(who), raw = JSON.stringify(input);
  const body = Buffer.from(raw + ' '.repeat(32768 - Buffer.byteLength(raw)));
  wire(await f.request('/api/inbox', { session: who, raw: body }), 202);
});
scenario('receipt lookup is authenticated and cannot become a sender-operated subject pull', async t => {
  const f = await fixture(t), who = await f.login(), input = message(who);
  wire(await f.request('/api/inbox', { session: who, value: input }), 202);
  notAccepted(await f.request(receiptPath(who.epoch, input.clientMessageId)));
  notAccepted(await f.request('/api/inbox/pull', { session: who, value: { messageId: input.clientMessageId } }));
  notAccepted(await f.request('/api/inbox/read', { session: who, value: { messageId: input.clientMessageId } }));
  const query = await f.request(receiptPath(who.epoch, input.clientMessageId), { session: who }); wire(query, 200);
  assert(!Object.hasOwn(query.body!, 'text')); assert(!Object.hasOwn(query.body!, 'read'));
});
scenario('plain native HTTP is refused even with Host, Origin and forwarded HTTPS assertions', async t => {
  const f = await fixture(t), server = createHttpServer(f.service.handler), sockets = new Set<Socket>();
  server.on('connection', socket => { sockets.add(socket); socket.once('close', () => sockets.delete(socket)); });
  t.after(async () => { for (const socket of sockets) socket.destroy(); if (server.listening) await new Promise<void>(resolve => server.close(() => resolve())); });
  await new Promise<void>(resolve => server.listen(0, '127.0.0.1', resolve));
  const port = (server.address() as AddressInfo).port;
  const reply = await new Promise<{ status: number; cookies: unknown }>(resolve => {
    const req = httpRequest({ hostname: '127.0.0.1', port, path: '/api/session', agent: false,
      headers: { Host: new URL(f.origin).host, Origin: f.origin, 'X-Forwarded-Proto': 'https', Forwarded: 'proto=https' } }, res => {
      res.resume(); res.once('end', () => resolve({ status: res.statusCode ?? 0, cookies: res.headers['set-cookie'] }));
    });
    req.once('error', () => resolve({ status: 0, cookies: undefined })); req.setTimeout(1_000, () => req.destroy()); req.end();
  });
  assert.notEqual(reply.status, 200); assert.equal(reply.cookies, undefined);
});
