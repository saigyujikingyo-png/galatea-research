import { makeTestLeaf } from './fixtures/ephemeral-tls.ts';
const testTLS = makeTestLeaf('localhost');
import assert from 'node:assert/strict';
import { randomUUID, X509Certificate } from 'node:crypto';
import { createServer, request as httpsRequest } from 'node:https';
import type { ClientRequest, IncomingMessage, OutgoingHttpHeaders, ServerResponse } from 'node:http';
import type { AddressInfo } from 'node:net';
import type { Duplex } from 'node:stream';
import { TLSSocket } from 'node:tls';
import { test } from 'node:test';
import type { TestContext } from 'node:test';
import { createChatHttpService } from '../src/chat-http-service.ts';
import { MemoryStore } from '../src/store.ts';
import type { RunTicket } from '../src/contracts.ts';

// Contract-first independent tests; neither new author implementation was read.
// Frozen contract SHA256: 2a55fd4a2973de5a13d64155cb4e3cc5875bd69c779afe751296e8622fd375e7.
// Trusted-composition fixtures are explicitly SYNTHETIC, not a real TA/route issuer.
// TEST ONLY, NEVER DEPLOY: public coordinator-issued dummy TLS pair, also used by
// the accepted pre-live native HTTPS fixtures. No runtime private-file reads.
const CERT: string = testTLS.certificate;
const KEY: string = testTLS.key;
const FINGERPRINT = testTLS.fingerprint;

const COOKIE = '__Host-galatea_session';
const SENDER = Object.freeze({ id: 'synthetic:live-account', displayName: '合成账号' });
const CHANNEL = Object.freeze({ id: 'synthetic:live-channel', displayName: '合成实时通道' });
const TEXT = 'SYNTHETIC_LIVE_PRIVATE_BODY\n<not-html> 中文 🐱';
const tick = () => new Promise<void>(resolve => setImmediate(resolve));
const scenario = (name: string, body: (t: TestContext) => Promise<void>) => test(name, { timeout: 15000 }, body);
type Json = Record<string, any>;
type Phase = 'CONNECT' | 'INPUT' | 'TAKE_INPUT' | 'OUTPUT' | 'ACK';
type Binding = Readonly<{ run: Readonly<RunTicket>; routeLease: string; serverEpoch: string; roomEpoch: string;
  senderId: string; channelId: string }>;
type LivePort = {
  binding(): Binding;
  takeInput(): Json | null;
  offerPublicText(input: unknown): Json;
  receipt(operationId: unknown): Json | null;
  close(): void;
};
type Owner = ReturnType<typeof createChatHttpService>['owner'] & {
  bindLive(config: unknown): LivePort;
};
type Service = Omit<ReturnType<typeof createChatHttpService>, 'owner'> & { owner: Owner };
type Session = { cookie: string; csrf: string; epoch: string };
type Reply = { status: number; body: Json | null; raw: string; headers: IncomingMessage['headers'] };
type Seen = { request: IncomingMessage; response: ServerResponse; requestClosed: boolean };
type RequestOptions = { session?: Session; value?: unknown; headers?: OutgoingHttpHeaders; method?: string };
function deferred<T>() {
  let resolve!: (value: T) => void;
  const promise = new Promise<T>(yes => { resolve = yes; });
  return { promise, resolve };
}
async function until(predicate: () => boolean, message = 'native boundary was not observed', ms = 1500): Promise<void> {
  const deadline = performance.now() + ms;
  while (!predicate()) { if (performance.now() >= deadline) assert.fail(message); await tick(); }
}
function clockFixture() {
  const value = { mono: 1000, wall: 1790000000000 };
  const hooks: { mono?: () => void; wall?: () => void } = {};
  return { value, hooks, clock: { monotonic: () => { hooks.mono?.(); return value.mono; },
    wall: () => { hooks.wall?.(); return value.wall; } } };
}
function code(error: unknown): boolean {
  const value = error as { code?: unknown; message?: unknown };
  return value !== null && typeof value === 'object' && typeof value.code === 'string'
    && /^[A-Z][A-Z0-9_]+$/.test(value.code) && value.message === value.code;
}

async function fixture(t: TestContext) {
  assert.equal(new X509Certificate(CERT).fingerprint256, FINGERPRINT);
  const time = clockFixture(), server = createServer({ cert: CERT, key: KEY });
  const sockets = new Set<Duplex>(), requests = new Set<ClientRequest>(), arrivals = new Map<string, ReturnType<typeof deferred<Seen>>>();
  const handlers: Seen[] = [], trace: { method: string; path: string; verified: boolean }[] = [];
  let service: Service | undefined;
  const store = new MemoryStore(':memory:');
  const scope = store.ensureScope({ tenantId: 'synthetic', subjectId: 'synthetic-self', personaId: 'neutral', relationshipId: 'synthetic-live' });
  const run = store.beginRun(scope);
  server.on('connection', socket => { sockets.add(socket); socket.once('close', () => sockets.delete(socket)); });
  t.after(async () => {
    service?.owner.close();
    const settled = Promise.all([...requests, ...sockets].map(resource => new Promise<void>(resolve => resource.once('close', () => resolve()))));
    for (const req of requests) req.destroy();
    const stopped = new Promise<void>((resolve, reject) => server.close(error => error ? reject(error) : resolve()));
    server.closeAllConnections(); for (const socket of sockets) socket.destroy();
    await stopped; await settled; store.close();
    assert.equal(requests.size, 0); assert.equal(sockets.size, 0);
    assert(trace.every(call => call.verified), 'every attempted request verified the dedicated synthetic TLS certificate');
    t.diagnostic(JSON.stringify({ nativeHttpsCalls: trace.length, verifiedTlsCalls: trace.filter(x => x.verified).length,
      openOwnedRequests: requests.size, openOwnedSockets: sockets.size, modelCalls: 0, externalCalls: 0,
      authority: 'SYNTHETIC_COMPOSITION_NOT_REAL_TA_ISSUER' }));
  });
  await new Promise<void>((resolve, reject) => { server.once('error', reject); server.listen(0, '127.0.0.1', resolve); });
  const portNumber = (server.address() as AddressInfo).port, origin = `https://localhost:${portNumber}`;
  // This structural expectation is the frozen contract, not a new-source import.
  service = createChatHttpService({ publicOrigin: origin, sender: SENDER, channel: CHANNEL, clock: time.clock }) as unknown as Service;
  const active = service;
  server.on('request', (req, res) => {
    const seen = { request: req, response: res, requestClosed: false }; handlers.push(seen);
    req.once('close', () => { seen.requestClosed = true; });
    const id = req.headers['x-synthetic-live-id']; if (typeof id === 'string') arrivals.get(id)?.resolve(seen);
    active.handler(req, res);
  });

  function start(path: string, options: RequestOptions = {}) {
    const id = randomUUID(), arrived = deferred<Seen>(); arrivals.set(id, arrived);
    const bytes = options.value === undefined ? Buffer.alloc(0) : Buffer.from(JSON.stringify(options.value));
    const method = options.method ?? (options.value === undefined ? 'GET' : 'POST');
    const headers: OutgoingHttpHeaders = { Host: `localhost:${portNumber}`, 'X-Synthetic-Live-Id': id,
      ...(options.session ? { Cookie: options.session.cookie, 'X-CSRF-Token': options.session.csrf } : {}),
      ...(method === 'POST' ? { Origin: origin, 'Content-Type': 'application/json', 'Content-Length': String(bytes.length) } : {}),
      ...options.headers };
    for (const key of Object.keys(headers)) if (headers[key] === undefined) delete headers[key];
    const reply = deferred<Reply>(), response = deferred<IncomingMessage>(), closed = deferred<void>();
    const frames: Json[] = [], chunks: Buffer[] = [], parseErrors: string[] = [];
    const traceEntry = { method, path, verified: false }; trace.push(traceEntry);
    let total = 0, pending = Buffer.alloc(0), isSse = false, ended = false;
    const req = httpsRequest({ hostname: '127.0.0.1', port: portNumber, servername: 'localhost', path, method, headers,
      ca: CERT, rejectUnauthorized: true, agent: false }, res => {
      response.resolve(res); isSse = String(res.headers['content-type']).startsWith('text/event-stream');
      res.on('data', (chunk: Buffer) => {
        total += chunk.length;
        if (total > 4 * 1024 * 1024) { parseErrors.push('FIXTURE_RESPONSE_LIMIT'); req.destroy(); return; }
        chunks.push(chunk);
        if (!isSse) return;
        pending = Buffer.concat([pending, chunk]);
        for (;;) {
          const mark = pending.indexOf('\n\n'); if (mark < 0) break;
          const block = pending.subarray(0, mark).toString('utf8'); pending = pending.subarray(mark + 2);
          if (block === ': keepalive') continue;
          if (!block.startsWith('data: ') || block.includes('\n') || block.includes('\r')) { parseErrors.push('FIXTURE_INVALID_SSE'); continue; }
          try { frames.push(JSON.parse(block.slice(6)) as Json); } catch { parseErrors.push('FIXTURE_INVALID_JSON'); }
        }
      });
      res.once('end', () => {
        const raw = Buffer.concat(chunks).toString('utf8'); let body: Json | null = null;
        try { body = JSON.parse(raw) as Json; } catch { /* A normal SSE response is not one JSON document. */ }
        reply.resolve({ status: res.statusCode ?? 0, body, raw, headers: res.headers });
      });
      res.once('error', () => { /* owned request close settles below */ });
      res.once('close', () => { ended = true; closed.resolve(); });
    });
    requests.add(req); req.once('close', () => {
      requests.delete(req); ended = true; closed.resolve();
      reply.resolve({ status: 0, body: null, raw: '', headers: {} });
    });
    req.once('socket', socket => {
      assert(socket instanceof TLSSocket); socket.once('secureConnect', () => {
        traceEntry.verified = socket.authorized && socket.getPeerCertificate().fingerprint256 === FINGERPRINT;
      });
    });
    req.once('error', () => { /* handled by close; never ignore an assertion in a callback */ });
    req.setTimeout(10000, () => req.destroy());
    return { req, bytes, reply: reply.promise, response: response.promise, arrived: arrived.promise, closed: closed.promise,
      frames, parseErrors, get ended() { return ended; }, get raw() { return Buffer.concat(chunks).toString('utf8'); } };
  }
  async function request(path: string, options: RequestOptions = {}) {
    const call = start(path, options); call.req.end(call.bytes); return await call.reply;
  }
  async function login(): Promise<Session> {
    const anonymous = await request('/api/session'); assert.equal(anonymous.status, 200); assert(anonymous.body);
    const extract = (value: Reply): Session => {
      assert(value.body); const cookie = value.headers['set-cookie']?.[0]; assert(cookie);
      return { cookie: cookie.split(';')[0]!, csrf: value.body.csrfToken as string, epoch: value.body.serverEpoch as string };
    };
    const code = active.owner.issuePairingCode().code;
    const authenticated = await request('/api/session', { session: extract(anonymous), value: { version: 1, pairingCode: code } });
    assert.equal(authenticated.status, 200); assert.equal(authenticated.body?.state, 'authenticated'); return extract(authenticated);
  }
  async function stream(session: Session) {
    const call = start(`/api/live/events?serverEpoch=${session.epoch}`, { session }); call.req.end();
    const res = await call.response;
    if (res.statusCode === 200) await until(() => call.frames.length > 0 || call.ended, 'first READY was not received');
    return { ...call, res, seen: await call.arrived, get ended() { return call.ended; }, get raw() { return call.raw; } };
  }
  async function slow(path: string, options: RequestOptions) {
    const call = start(path, options); assert(call.bytes.length > 1);
    call.req.flushHeaders(); call.req.write(call.bytes.subarray(0, 1));
    const arrived = await call.arrived; await tick(); assert.equal(arrived.request.complete, false);
    assert.equal(arrived.response.writableEnded, false, 'the native request reached body admission');
    return { ...call, finish: async () => { call.req.end(call.bytes.subarray(1)); return await call.reply; } };
  }
  return { service: active, server, time, store, scope, run, handlers, origin, request, start, login, stream, slow };
}
type Fixture = Awaited<ReturnType<typeof fixture>>;
function bind(fx: Fixture) {
  assert.equal(typeof fx.service.owner.bindLive, 'function', 'frozen bindLive API must exist');
  const calls: { binding: Binding; phase: Phase }[] = [];
  const control: { hook?: (binding: Binding, phase: Phase) => unknown; denied?: 'TEMPORARILY_UNAVAILABLE' | 'SCOPE_REVOKED' | 'ROUTE_REVOKED' } = {};
  const original = structuredClone(fx.run);
  const port = fx.service.owner.bindLive({ run: fx.run, routeLease: 'synthetic-live-route-lease', readCurrent(binding: Binding, phase: Phase) {
    calls.push({ binding, phase });
    if (control.hook) { const result = control.hook(binding, phase); if (result !== undefined) return result; }
    if (control.denied) return { kind: 'denied', reason: control.denied };
    assert.deepEqual(binding.run, original); assert.equal(binding.senderId, SENDER.id); assert.equal(binding.channelId, CHANNEL.id);
    try { fx.store.validateRun(binding.run); } catch { return { kind: 'denied', reason: 'SCOPE_REVOKED' }; }
    return { kind: 'current', binding };
  } });
  return { port, control, calls };
}
function assertReady(stream: Awaited<ReturnType<Fixture['stream']>>, bound: Binding): Json {
  assert.equal(stream.res.statusCode, 200); assert.equal(stream.parseErrors.length, 0);
  const ready = stream.frames[0]; assert(ready); assert.deepEqual(Object.keys(ready).sort(), ['kind', 'roomEpoch', 'serverEpoch', 'streamId', 'version']);
  assert.equal(ready.kind, 'READY'); assert.equal(ready.serverEpoch, bound.serverEpoch); assert.equal(ready.roomEpoch, bound.roomEpoch);
  assert.match(ready.streamId, /^[0-9a-f]{8}-(?:[0-9a-f]{4}-){3}[0-9a-f]{12}$/); return ready;
}
const input = (b: Binding, ready: Json, text = TEXT, clientMessageId = randomUUID()) => ({ version: 1,
  serverEpoch: b.serverEpoch, roomEpoch: b.roomEpoch, streamId: ready.streamId, clientMessageId, text });
const receiptPath = (b: Binding, clientMessageId: string) => `/api/live/receipts/${clientMessageId}?serverEpoch=${b.serverEpoch}&roomEpoch=${b.roomEpoch}`;
const ack = (value: Json) => ({ version: 1, serverEpoch: value.serverEpoch, roomEpoch: value.roomEpoch,
  streamId: value.streamId, operationId: value.operationId, ackNonce: value.ackNonce });
async function nextText(stream: Awaited<ReturnType<Fixture['stream']>>, operationId: string): Promise<Json> {
  await until(() => stream.frames.some(value => value.kind === 'PUBLIC_TEXT' && value.operationId === operationId));
  const value = stream.frames.find(frame => frame.kind === 'PUBLIC_TEXT' && frame.operationId === operationId)!;
  assert.deepEqual(Object.keys(value).sort(), ['ackNonce', 'kind', 'operationId', 'roomEpoch', 'serverEpoch', 'streamId', 'text', 'version']);
  assert.match(value.ackNonce, /^[A-Za-z0-9_-]{43}$/); return value;
}

scenario('an unbound service never invents participation authority and still accepts independent letters', async t => {
  const fx = await fixture(t), creds = await fx.login();
  const refused = await fx.request(`/api/live/events?serverEpoch=${creds.epoch}`, { session: creds });
  assert.equal(refused.status, 503); assert.equal(refused.body?.roomEpoch, null);
  assert.deepEqual(Object.keys(refused.body!).sort(), ['error', 'roomEpoch', 'serverEpoch', 'version']);
  assert.equal((await fx.request('/api/inbox', { session: creds, value: { version: 1, serverEpoch: creds.epoch,
    clientMessageId: randomUUID(), text: 'SYNTHETIC_LETTER_WITHOUT_LIVE_AUTHORITY' } })).status, 202);
});

scenario('native live input is separate from letters and is taken once under the original participation binding', async t => {
  const fx = await fixture(t), a = bind(fx), creds = await fx.login(), stream = await fx.stream(creds), b = a.port.binding();
  const ready = assertReady(stream, b); assert(Object.isFrozen(b)); assert(Object.isFrozen(b.run));
  const letterId = randomUUID();
  assert.equal((await fx.request('/api/inbox', { session: creds, value: { version: 1, serverEpoch: creds.epoch,
    clientMessageId: letterId, text: 'SYNTHETIC_LETTER_MUST_NOT_BECOME_LIVE' } })).status, 202);
  assert.equal(a.port.takeInput(), null);
  const value = input(b, ready); const reply = await fx.request('/api/live/messages', { session: creds, value });
  assert.equal(reply.status, 202); assert.equal(reply.body?.kind, 'ACCEPTED_VOLATILE');
  assert.notEqual(reply.body?.messageId, value.clientMessageId); assert(!reply.raw.includes(TEXT));
  const row = a.port.takeInput(); assert(row); assert(Object.isFrozen(row)); assert.equal(row.kind, 'LIVE_INPUT_VOLATILE');
  assert.equal(row.text, TEXT); assert.equal(row.clientMessageId, value.clientMessageId); assert.equal(row.messageId, reply.body?.messageId);
  assert.equal(row.serverEpoch, b.serverEpoch); assert.equal(row.roomEpoch, b.roomEpoch);
  assert.deepEqual(Object.keys(row).sort(), ['acceptedAt', 'channel', 'clientMessageId', 'kind', 'messageId', 'roomEpoch', 'sender', 'serverEpoch', 'text']);
  assert(JSON.stringify(row.sender).includes(SENDER.id)); assert(JSON.stringify(row.channel).includes(CHANNEL.id));
  assert.equal(a.port.takeInput(), null); assert.equal(stream.frames.filter(x => x.kind === 'PUBLIC_TEXT').length, 0);
  assert(a.calls.some(x => x.phase === 'INPUT')); assert(a.calls.some(x => x.phase === 'TAKE_INPUT'));
});

scenario('normal GET IncomingMessage completion/close leaves the native SSE response usable', async t => {
  const fx = await fixture(t), a = bind(fx), creds = await fx.login(), stream = await fx.stream(creds);
  assertReady(stream, a.port.binding()); assert.equal(stream.seen.request.complete, true);
  // Draining a zero-body GET is ordinary HTTP host behavior, not response/socket cancellation.
  stream.seen.request.resume(); await until(() => stream.seen.requestClosed);
  assert.equal(stream.seen.request.readableEnded, true); assert.equal(stream.seen.request.aborted, false);
  assert.equal(stream.seen.response.writableEnded, false); assert.equal(stream.ended, false);
  const operationId = randomUUID(); assert.equal(a.port.offerPublicText({ operationId, text: TEXT }).kind, 'UNKNOWN');
  await nextText(stream, operationId);
});

scenario('native output is UNKNOWN until an exact app report; repeat offer/ACK never writes twice', async t => {
  const fx = await fixture(t), a = bind(fx), creds = await fx.login(), stream = await fx.stream(creds), b = a.port.binding();
  assertReady(stream, b); const operationId = randomUUID();
  const offered = a.port.offerPublicText({ operationId, text: TEXT }); assert.equal(offered.kind, 'UNKNOWN');
  const value = await nextText(stream, operationId); assert.equal(value.text, TEXT);
  assert.equal(a.port.receipt(operationId)?.kind, 'UNKNOWN', 'native write/drain do not acknowledge the app');
  assert(!JSON.stringify(a.port.receipt(operationId)).includes(value.ackNonce));
  assert.equal(a.port.offerPublicText({ operationId, text: TEXT }).kind, 'UNKNOWN');
  assert.equal(a.port.offerPublicText({ operationId, text: 'SYNTHETIC_CONFLICT' }).kind, 'CONFLICT');
  const wrongNonce = await fx.request('/api/live/acks', { session: creds, value: { ...ack(value), ackNonce: 'a'.repeat(43) } });
  assert.notEqual(wrongNonce.status, 200); assert.equal(a.port.receipt(operationId)?.kind, 'UNKNOWN');
  const reported = await fx.request('/api/live/acks', { session: creds, value: ack(value) });
  assert.equal(reported.status, 200); assert.equal(reported.body?.kind, 'CLIENT_REPORTED_RECEIVED');
  assert.equal((await fx.request('/api/live/acks', { session: creds, value: ack(value) })).status, 200);
  assert.equal(a.port.receipt(operationId)?.kind, 'CLIENT_REPORTED_RECEIVED');
  await tick(); assert.equal(stream.frames.filter(x => x.operationId === operationId).length, 1);
});

scenario('a late ACK uses retained dispatch binding even when a new stream is active, and neither stream replays old text', async t => {
  const fx = await fixture(t), a = bind(fx), creds = await fx.login(), first = await fx.stream(creds), b = a.port.binding();
  assertReady(first, b); const operationId = randomUUID(); a.port.offerPublicText({ operationId, text: TEXT });
  const sent = await nextText(first, operationId); first.req.destroy(); await first.closed; await tick();
  const second = await fx.stream(creds); const secondReady = assertReady(second, b); assert.notEqual(secondReady.streamId, sent.streamId);
  assert.equal(second.frames.filter(x => x.kind === 'PUBLIC_TEXT').length, 0);
  const wrong = await fx.request('/api/live/acks', { session: creds, value: { ...ack(sent), streamId: secondReady.streamId } });
  assert.notEqual(wrong.status, 200); assert.equal(a.port.receipt(operationId)?.kind, 'UNKNOWN');
  const right = await fx.request('/api/live/acks', { session: creds, value: ack(sent) });
  assert.equal(right.status, 200); assert.equal(a.port.receipt(operationId)?.kind, 'CLIENT_REPORTED_RECEIVED');
  assert.equal(second.frames.filter(x => x.kind === 'PUBLIC_TEXT').length, 0);
});

scenario('re-paired same account can reconcile accepted input but cannot acknowledge another original session', async t => {
  const fx = await fixture(t), a = bind(fx), firstCreds = await fx.login(), first = await fx.stream(firstCreds), b = a.port.binding();
  const firstReady = assertReady(first, b), value = input(b, firstReady);
  const received = await fx.request('/api/live/messages', { session: firstCreds, value }); assert.equal(received.status, 202);
  const operationId = randomUUID(); a.port.offerPublicText({ operationId, text: TEXT }); const sent = await nextText(first, operationId);
  fx.service.owner.revokeSessions(); await first.closed;
  const nextCreds = await fx.login();
  assert.equal((await fx.request(receiptPath(b, value.clientMessageId), { session: nextCreds })).body?.kind, 'ACCEPTED_VOLATILE');
  assert.notEqual((await fx.request('/api/live/acks', { session: nextCreds, value: ack(sent) })).status, 200);
  assert.equal(a.port.receipt(operationId)?.kind, 'UNKNOWN');
  const taken = a.port.takeInput(); assert.equal(taken?.text, TEXT, 'retiring sender credentials does not revoke the independent participation read grant');
});

scenario('port close preserves original input receipts and local delivery metadata but cannot be rebound', async t => {
  const fx = await fixture(t), a = bind(fx), creds = await fx.login(), stream = await fx.stream(creds), b = a.port.binding();
  const ready = assertReady(stream, b), value = input(b, ready); const before = await fx.request('/api/live/messages', { session: creds, value });
  const operationId = randomUUID(); a.port.offerPublicText({ operationId, text: TEXT }); await nextText(stream, operationId);
  a.port.close(); a.port.close(); await stream.closed;
  const after = await fx.request(receiptPath(b, value.clientMessageId), { session: creds }); assert.equal(after.status, 200); assert.deepEqual(after.body, before.body);
  assert.equal(a.port.receipt(operationId)?.kind, 'UNKNOWN'); assert.throws(() => a.port.takeInput(), code);
  assert.deepEqual(a.port.offerPublicText({ operationId: randomUUID(), text: TEXT }), { kind: 'NOT_SENT', code: 'CLOSED' });
  assert.throws(() => fx.service.owner.bindLive({ run: fx.run, routeLease: 'synthetic-other', readCurrent: () => { throw Error('must not bind'); } }), code);
  assert.equal((await fx.request('/api/inbox', { session: creds, value: { version: 1, serverEpoch: creds.epoch, clientMessageId: randomUUID(), text: 'SYNTHETIC_LETTER_STILL_INDEPENDENT' } })).status, 202);
});

scenario('service close fences the owned live response and both transport domains without erasing local receipts', async t => {
  const fx = await fixture(t), a = bind(fx), creds = await fx.login(), stream = await fx.stream(creds);
  assertReady(stream, a.port.binding()); const operationId = randomUUID();
  a.port.offerPublicText({ operationId, text: TEXT }); await nextText(stream, operationId);
  fx.service.owner.close(); fx.service.owner.close(); await stream.closed;
  assert.equal(a.port.receipt(operationId)?.kind, 'UNKNOWN'); assert.throws(() => a.port.takeInput(), code);
  assert.equal((await fx.request('/api/session', { session: creds })).status, 503);
  assert.equal((await fx.request('/api/inbox', { session: creds, value: { version: 1, serverEpoch: creds.epoch,
    clientMessageId: randomUUID(), text: 'SYNTHETIC_AFTER_CLOSE' } })).status, 503);
});

scenario('a slow live POST cannot inherit a replacement stream and leaves no accepted input', async t => {
  const fx = await fixture(t), a = bind(fx), creds = await fx.login(), first = await fx.stream(creds), b = a.port.binding();
  const ready = assertReady(first, b), value = input(b, ready);
  const slow = await fx.slow('/api/live/messages', { session: creds, value }); first.req.destroy(); await first.closed; await tick();
  assertReady(await fx.stream(creds), b); const refused = await slow.finish(); assert(![200, 202].includes(refused.status));
  assert.equal((await fx.request(receiptPath(b, value.clientMessageId), { session: creds })).body?.kind, 'UNKNOWN');
  assert.equal(a.port.takeInput(), null);
});

scenario('a slow ACK cannot borrow replacement credentials after revokeSessions', async t => {
  const fx = await fixture(t), a = bind(fx), creds = await fx.login(), stream = await fx.stream(creds); assertReady(stream, a.port.binding());
  const operationId = randomUUID(); a.port.offerPublicText({ operationId, text: TEXT }); const value = await nextText(stream, operationId);
  const slow = await fx.slow('/api/live/acks', { session: creds, value: ack(value) }); fx.service.owner.revokeSessions(); await fx.login();
  assert.notEqual((await slow.finish()).status, 200); assert.equal(a.port.receipt(operationId)?.kind, 'UNKNOWN');
});

scenario('ACK authority callback revocation cannot promote a retained UNKNOWN delivery', async t => {
  const fx = await fixture(t), a = bind(fx), creds = await fx.login(), stream = await fx.stream(creds);
  assertReady(stream, a.port.binding()); const operationId = randomUUID();
  a.port.offerPublicText({ operationId, text: TEXT }); const value = await nextText(stream, operationId);
  a.control.hook = (binding, phase) => { if (phase === 'ACK') { a.port.close(); return { kind: 'current', binding }; } };
  assert.notEqual((await fx.request('/api/live/acks', { session: creds, value: ack(value) })).status, 200);
  assert.equal(a.port.receipt(operationId)?.kind, 'UNKNOWN'); await stream.closed;
});

scenario('INPUT and OUTPUT final fences follow authority callbacks that cross the absolute session TTL', async t => {
  const fx = await fixture(t), a = bind(fx), creds = await fx.login(), stream = await fx.stream(creds), b = a.port.binding();
  const ready = assertReady(stream, b), value = input(b, ready);
  a.control.hook = (binding, phase) => { if (phase === 'INPUT') { fx.time.value.mono += 1800000; return { kind: 'current', binding }; } };
  assert.notEqual((await fx.request('/api/live/messages', { session: creds, value })).status, 202);
  assert.equal(a.port.takeInput(), null); await stream.closed;
  const next = await fx.login(), second = await fx.stream(next); assertReady(second, b);
  a.control.hook = (binding, phase) => { if (phase === 'OUTPUT') { fx.time.value.mono += 1800000; return { kind: 'current', binding }; } };
  const operationId = randomUUID(); assert.equal(a.port.offerPublicText({ operationId, text: TEXT }).kind, 'NOT_SENT');
  assert.equal(a.port.receipt(operationId), null); await second.closed;
});

scenario('a wall-clock callback crossing live input TTL is fenced after the callback, retaining UNKNOWN', async t => {
  const fx = await fixture(t), a = bind(fx), creds = await fx.login(), stream = await fx.stream(creds), b = a.port.binding();
  const ready = assertReady(stream, b), value = input(b, ready), expiry = fx.time.value.mono + 1800000;
  const slow = await fx.slow('/api/live/messages', { session: creds, value }); fx.time.value.mono = expiry - 1;
  fx.time.hooks.wall = () => { fx.time.value.mono = expiry; };
  const denied = await slow.finish(); assert(![200, 202].includes(denied.status)); delete fx.time.hooks.wall;
  const fresh = await fx.login(); assert.equal((await fx.request(receiptPath(b, value.clientMessageId), { session: fresh })).body?.kind, 'UNKNOWN');
  assert.equal(a.port.takeInput(), null);
});

scenario('pure binding/receipt observations from authority callbacks do not fence valid output', async t => {
  const fx = await fixture(t), a = bind(fx), creds = await fx.login(), stream = await fx.stream(creds); assertReady(stream, a.port.binding());
  const operationId = randomUUID();
  a.control.hook = (_binding, phase) => { if (phase === 'OUTPUT') { assert(Object.isFrozen(a.port.binding())); assert.equal(a.port.receipt(operationId), null); } };
  assert.equal(a.port.offerPublicText({ operationId, text: TEXT }).kind, 'UNKNOWN'); await nextText(stream, operationId);
});

for (const action of ['takeInput', 'offerPublicText', 'close'] as const)
scenario(`swallowed effectful ${action} reentry fences the outer OUTPUT before a first write`, async t => {
  const fx = await fixture(t), a = bind(fx), creds = await fx.login(), stream = await fx.stream(creds); assertReady(stream, a.port.binding());
  let entered = false;
  a.control.hook = (binding, phase) => {
    if (phase === 'OUTPUT' && !entered) {
      entered = true;
      try { if (action === 'offerPublicText') a.port.offerPublicText({ operationId: randomUUID(), text: 'SYNTHETIC_NESTED' });
        else if (action === 'takeInput') a.port.takeInput(); else a.port.close(); } catch { /* swallowed deliberately */ }
      return { kind: 'current', binding };
    }
  };
  const operationId = randomUUID(); assert.equal(a.port.offerPublicText({ operationId, text: TEXT }).kind, 'NOT_SENT');
  assert.equal(a.port.receipt(operationId), null); await stream.closed;
  assert.equal(stream.frames.filter(x => x.kind === 'PUBLIC_TEXT').length, 0);
});

for (const mode of ['promise', 'rejected-promise', 'thenable', 'throw', 'extra', 'getter', 'proxy'] as const)
scenario(`CONNECT authority ${mode} cannot become a current binding or an unhandled rejection`, async t => {
  const fx = await fixture(t), a = bind(fx), creds = await fx.login(), unhandled: unknown[] = [];
  const observe = (reason: unknown) => unhandled.push(reason); process.on('unhandledRejection', observe); t.after(() => process.off('unhandledRejection', observe));
  let getterCalls = 0;
  a.control.hook = binding => {
    const current = { kind: 'current', binding };
    if (mode === 'promise') return Promise.resolve(current);
    if (mode === 'rejected-promise') return Promise.reject(Error('SYNTHETIC_AUTHORITY_SECRET'));
    if (mode === 'thenable') return { then(_resolve: unknown, reject: (value: unknown) => void) { reject(Error('SYNTHETIC_THENABLE_SECRET')); } };
    if (mode === 'throw') throw Error('SYNTHETIC_AUTHORITY_SECRET');
    if (mode === 'extra') return { ...current, authorization: true };
    if (mode === 'getter') return Object.defineProperty({ binding }, 'kind', { enumerable: true, get() { getterCalls++; return 'current'; } });
    return new Proxy(current, { get() { getterCalls++; throw Error('SYNTHETIC_PROXY_SECRET'); } });
  };
  const reply = await fx.request(`/api/live/events?serverEpoch=${creds.epoch}`, { session: creds });
  assert.equal(reply.status, 503); assert(!reply.raw.includes('SYNTHETIC_')); assert.equal(getterCalls, 0);
  await tick(); await tick(); assert.deepEqual(unhandled, []);
});

scenario('temporary authority denial disconnects only that stream; permanent scope/route denial cannot revive', async t => {
  const fx = await fixture(t), a = bind(fx), creds = await fx.login(), first = await fx.stream(creds); assertReady(first, a.port.binding());
  a.control.denied = 'TEMPORARILY_UNAVAILABLE';
  assert.equal(a.port.offerPublicText({ operationId: randomUUID(), text: TEXT }).kind, 'NOT_SENT'); await first.closed;
  delete a.control.denied; const second = await fx.stream(creds); assertReady(second, a.port.binding());
  a.control.denied = 'ROUTE_REVOKED'; assert.throws(() => a.port.takeInput(), code); await second.closed;
  delete a.control.denied; const denied = await fx.request(`/api/live/events?serverEpoch=${creds.epoch}`, { session: creds }); assert.equal(denied.status, 503);
  assert.deepEqual(a.port.offerPublicText({ operationId: randomUUID(), text: TEXT }), { kind: 'NOT_SENT', code: 'CLOSED' });
});

scenario('an actual MemoryStore runtime/consent change makes the original synthetic run permanently unusable', async t => {
  const fx = await fixture(t), a = bind(fx), creds = await fx.login(), stream = await fx.stream(creds), b = a.port.binding();
  const ready = assertReady(stream, b); const value = input(b, ready);
  assert.equal((await fx.request('/api/live/messages', { session: creds, value })).status, 202);
  fx.store.setLearningConsent(fx.scope, true); // Synthetic revocation mechanism only; never a training action.
  assert.throws(() => a.port.takeInput(), code); await stream.closed;
  assert.equal((await fx.request(receiptPath(b, value.clientMessageId), { session: creds })).body?.kind, 'ACCEPTED_VOLATILE');
});

scenario('closed local records reject getters/proxies without evaluation and keep source strings out of errors', async t => {
  const fx = await fixture(t); assert.equal(typeof fx.service.owner.bindLive, 'function'); let getters = 0;
  const evil = Object.defineProperty({}, 'run', { enumerable: true, get() { getters++; throw Error('SYNTHETIC_SECRET_CONFIG'); } });
  assert.throws(() => fx.service.owner.bindLive(evil), code); assert.equal(getters, 0);
  const a = bind(fx), creds = await fx.login(); assertReady(await fx.stream(creds), a.port.binding());
  const argument = Object.defineProperty({ operationId: randomUUID() }, 'text', { enumerable: true,
    get() { getters++; throw Error('SYNTHETIC_SECRET_BODY'); } });
  assert.deepEqual(a.port.offerPublicText(argument), { kind: 'NOT_SENT', code: 'INVALID_INPUT' });
  assert.deepEqual(a.port.offerPublicText(new Proxy({ operationId: randomUUID(), text: TEXT }, { get() { getters++; return true; } })),
    { kind: 'NOT_SENT', code: 'INVALID_INPUT' });
  assert.equal(getters, 0);
});

scenario('one native active stream, mandatory CSRF, Last-Event-ID refusal, and no HTTP local-owner routes', async t => {
  const fx = await fixture(t), a = bind(fx), creds = await fx.login();
  for (const headers of [{ 'X-CSRF-Token': undefined }, { 'Last-Event-ID': randomUUID() }, { Origin: 'https://foreign.synthetic.invalid' }]) {
    const denied = await fx.request(`/api/live/events?serverEpoch=${creds.epoch}`, { session: creds, headers }); assert(denied.status >= 400);
  }
  const first = await fx.stream(creds); assertReady(first, a.port.binding());
  assert.equal((await fx.request(`/api/live/events?serverEpoch=${creds.epoch}`, { session: creds })).status, 409);
  for (const path of ['/api/live/takeInput', '/api/live/offerPublicText', '/api/live/bind', '/api/live/events?serverEpoch=' + creds.epoch + '&cursor=1'])
    assert((await fx.request(path, { session: creds })).status >= 400);
  assert.equal(first.ended, false, 'a second stream must not steal the first');
});

scenario('live input consumes bounded retained slots; take/revoke/re-pair never refund and letters remain independent', async t => {
  const fx = await fixture(t), a = bind(fx), creds = await fx.login(), stream = await fx.stream(creds), b = a.port.binding();
  const ready = assertReady(stream, b); let first: ReturnType<typeof input> | undefined;
  for (let i = 0; i < 64; i++) {
    const value = input(b, ready, `SYNTHETIC input ${i}`); first ??= value;
    assert.equal((await fx.request('/api/live/messages', { session: creds, value })).status, 202); assert.equal(a.port.takeInput()?.text, value.text);
  }
  assert.equal((await fx.request('/api/live/messages', { session: creds, value: input(b, ready) })).status, 429);
  assert.equal((await fx.request('/api/live/messages', { session: creds, value: first })).status, 200);
  assert.equal(a.port.takeInput(), null);
  fx.service.owner.revokeSessions(); await stream.closed; const fresh = await fx.login(), next = await fx.stream(fresh);
  const nextReady = assertReady(next, b); assert(first);
  assert.equal((await fx.request('/api/live/messages', { session: fresh, value: { ...first, streamId: nextReady.streamId } })).status, 200);
  assert.equal((await fx.request('/api/live/messages', { session: fresh, value: input(b, nextReady) })).status, 429);
  assert.equal((await fx.request('/api/inbox', { session: fresh, value: { version: 1, serverEpoch: fresh.epoch,
    clientMessageId: randomUUID(), text: 'SYNTHETIC_LETTER_QUOTA_INDEPENDENT' } })).status, 202);
});

scenario('escaped JSON input bytes bind before 64 records and a duplicate at capacity preserves its original receipt', async t => {
  const fx = await fixture(t), a = bind(fx), creds = await fx.login(), stream = await fx.stream(creds), b = a.port.binding();
  const ready = assertReady(stream, b), text = '\u0001'.repeat(4096); let count = 0, first: ReturnType<typeof input> | undefined, firstReceipt: Json | null = null;
  for (let i = 0; i < 65; i++) {
    const value = input(b, ready, text), reply = await fx.request('/api/live/messages', { session: creds, value });
    if (reply.status === 429) break;
    assert.equal(reply.status, 202); count++; if (!first) { first = value; firstReceipt = reply.body; }
  }
  assert(count > 0 && count < 64); assert(first);
  assert.deepEqual((await fx.request('/api/live/messages', { session: creds, value: first })).body, firstReceipt);
});

for (const [budget, text, exactCount] of [['entry', TEXT, 64], ['encoded-byte', '\u0001'.repeat(4096), null]] as const)
scenario(`output ${budget} budget preserves UNKNOWN/ACK history without capacity refund`, async t => {
  const fx = await fixture(t), a = bind(fx), creds = await fx.login(), stream = await fx.stream(creds); assertReady(stream, a.port.binding());
  const ids: string[] = []; let stopped = false;
  for (let i = 0; i < 65; i++) {
    const operationId = randomUUID(), result = a.port.offerPublicText({ operationId, text });
    if (result.kind === 'NOT_SENT') { assert.equal(result.code, 'CAPACITY'); stopped = true; break; }
    assert.equal(result.kind, 'UNKNOWN'); ids.push(operationId); const sent = await nextText(stream, operationId);
    assert.equal((await fx.request('/api/live/acks', { session: creds, value: ack(sent) })).status, 200);
  }
  assert(stopped);
  if (exactCount !== null) assert.equal(ids.length, exactCount); else assert(ids.length > 0 && ids.length < 64);
  assert.equal(a.port.offerPublicText({ operationId: ids[0]!, text }).kind, 'CLIENT_REPORTED_RECEIVED');
  assert.deepEqual(a.port.offerPublicText({ operationId: randomUUID(), text }), { kind: 'NOT_SENT', code: 'CAPACITY' });
});

scenario('actual native write backpressure refuses a second write until drain without replaying the first frame', async t => {
  const fx = await fixture(t), a = bind(fx), creds = await fx.login(), stream = await fx.stream(creds); assertReady(stream, a.port.binding());
  stream.res.pause(); const response = stream.seen.response, original = response.write;
  let falseWrite = false, writes = 0;
  response.write = function (...args: Parameters<ServerResponse['write']>) {
    writes++; const result = Reflect.apply(original, response, args) as boolean; if (!result) falseWrite = true; return result;
  } as ServerResponse['write'];
  const drained = deferred<void>(); response.once('drain', () => drained.resolve());
  for (let i = 0; i < 64 && !falseWrite; i++) {
    const result = a.port.offerPublicText({ operationId: randomUUID(), text: '\u0001'.repeat(4096) }); assert.equal(result.kind, 'UNKNOWN');
  }
  assert(falseWrite, 'the native socket must actually report backpressure; a fake false is not evidence');
  const blockedId = randomUUID(), count = writes;
  assert.deepEqual(a.port.offerPublicText({ operationId: blockedId, text: TEXT }), { kind: 'NOT_SENT', code: 'BUSY' });
  assert.equal(writes, count); assert.equal(a.port.receipt(blockedId), null);
  stream.res.resume(); await drained.promise; await tick();
  assert.equal(a.port.offerPublicText({ operationId: blockedId, text: TEXT }).kind, 'UNKNOWN'); await nextText(stream, blockedId);
  assert.equal(stream.frames.filter(x => x.operationId === blockedId).length, 1);
});

scenario('a post-header native write throw preserves UNKNOWN and closes its owned stream instead of JSON-failing', async t => {
  const fx = await fixture(t), a = bind(fx), creds = await fx.login(), stream = await fx.stream(creds); assertReady(stream, a.port.binding());
  const response = stream.seen.response, original = response.write; let writes = 0;
  response.write = function (...args: Parameters<ServerResponse['write']>) {
    writes++; Reflect.apply(original, response, args); throw Error('SYNTHETIC_WRITE_THROW_AFTER_NATIVE_CALL');
  } as unknown as ServerResponse['write'];
  const operationId = randomUUID(); const result = a.port.offerPublicText({ operationId, text: TEXT });
  assert.equal(result.kind, 'UNKNOWN'); await stream.closed; assert.equal(a.port.receipt(operationId)?.kind, 'UNKNOWN');
  a.port.offerPublicText({ operationId, text: TEXT }); assert.equal(writes, 1, 'uncertain first write is never repeated');
  assert(!stream.raw.includes('SYNTHETIC_WRITE_THROW')); assert.equal(stream.parseErrors.length, 0);
  const replacement = await fx.stream(creds); assertReady(replacement, a.port.binding());
  assert.equal(replacement.frames.filter(x => x.kind === 'PUBLIC_TEXT').length, 0);
});

scenario('a first READY write failure closes its native response and permits only an explicit new connection', async t => {
  const fx = await fixture(t), a = bind(fx), creds = await fx.login();
  let attempts = 0, headersCommitted = false, failedResponse: ServerResponse | null = null;
  const inject = (req: IncomingMessage, res: ServerResponse): void => {
    if (!req.url?.startsWith('/api/live/events?')) return;
    fx.server.removeListener('request', inject);
    const original = res.write; failedResponse = res;
    res.write = function (...args: Parameters<ServerResponse['write']>) {
      attempts++; Reflect.apply(original, res, args);
      headersCommitted = res.headersSent;
      throw Error('SYNTHETIC_READY_WRITE_FAILURE');
    } as unknown as ServerResponse['write'];
  };
  fx.server.prependListener('request', inject);
  const failed = fx.start(`/api/live/events?serverEpoch=${creds.epoch}`, { session: creds }); failed.req.end();
  await until(() => failed.ended, 'failed READY must close before the client network timeout');
  assert.equal(attempts, 1); assert.equal(headersCommitted, true); assert(failedResponse !== null);
  assert.equal((failedResponse as ServerResponse).destroyed, true);
  assert(!failed.raw.includes('SYNTHETIC_READY_WRITE_FAILURE'));
  assertReady(await fx.stream(creds), a.port.binding());
});

scenario('a native heartbeat write failure closes only its response without becoming a public text or receipt', async t => {
  const fx = await fixture(t), a = bind(fx), creds = await fx.login(), stream = await fx.stream(creds);
  assertReady(stream, a.port.binding());
  const response = stream.seen.response, original = response.write; let attempts = 0, writtenChunk: string | null = null;
  response.write = function (...args: Parameters<ServerResponse['write']>) {
    attempts++; writtenChunk = String(args[0]); Reflect.apply(original, response, args);
    throw Error('SYNTHETIC_HEARTBEAT_WRITE_FAILURE');
  } as unknown as ServerResponse['write'];
  // The real five-second transport timer is exercised; no fake event, shorter
  // product heartbeat or client timeout is used to manufacture cleanup evidence.
  let deadline: ReturnType<typeof setTimeout> | undefined;
  try {
    await Promise.race([stream.closed, new Promise<never>((_resolve, reject) => {
      deadline = setTimeout(() => reject(Error('heartbeat write failure must close the actual response')), 7500);
    })]);
  } finally { clearTimeout(deadline); }
  assert.equal(attempts, 1); assert.equal(writtenChunk, ': keepalive\n\n'); assert.equal(response.destroyed, true);
  assert.equal(stream.frames.filter(value => value.kind === 'PUBLIC_TEXT').length, 0);
  assert(!stream.raw.includes('SYNTHETIC_HEARTBEAT_WRITE_FAILURE'));
  assertReady(await fx.stream(creds), a.port.binding());
});
