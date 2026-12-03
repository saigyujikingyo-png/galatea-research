import { makeTestLeaf } from './fixtures/ephemeral-tls.ts';
const testTLS = makeTestLeaf('localhost');
import assert from 'node:assert/strict';
import { randomUUID, X509Certificate } from 'node:crypto';
import type { ClientRequest, IncomingMessage, OutgoingHttpHeaders, ServerResponse } from 'node:http';
import { createServer, request } from 'node:https';
import type { RequestOptions } from 'node:https';
import type { AddressInfo } from 'node:net';
import { performance } from 'node:perf_hooks';
import type { Duplex } from 'node:stream';
import { test } from 'node:test';
import type { TestContext } from 'node:test';
import { ChatHttpServiceError, createChatHttpService } from '../src/chat-http-service.ts';
import type { ChatHttpService, LiveBindOptions, LiveBinding, LivePhase, LivePort } from '../src/chat-http-service.ts';
import type { LiveReadCurrent } from '../src/chat-live-transport.ts';

// Author tests for the LIVE_TEXT_TRANSPORT_PROTOTYPE backend. Real service module, native HTTPS bytes and an
// explicitly verified synthetic CA. The authority host, clock and the SSE write tap are labelled test adapters:
// the tap only reports backpressure or throws on a PUBLIC_TEXT write; it never invents server JSON. No model,
// Store, TA participation or real identity is involved; every party and text below is synthetic.
// TEST ONLY, NEVER DEPLOY: the public synthetic key pair already embedded in the baseline chat tests.
const CERT = testTLS.certificate;
const KEY = testTLS.key;
const FINGERPRINT = testTLS.fingerprint;
const SENDER = Object.freeze({ id: 'synthetic:live-sender', displayName: '合成实时发件人' });
const CHANNEL = Object.freeze({ id: 'synthetic:live-room', displayName: '合成实时房间' });
const RUN = Object.freeze({ id: 'synthetic-run', generation: 3, consentRevision: 2, runtimeEpoch: 7, artifactId: null });
const UUID_RE = /^[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}$/;
const NONCE_RE = /^[A-Za-z0-9_-]{43}$/;
const IN_TEXT = 'SYNTHETIC_LIVE_UPLINK\n合成实时上行。';
const OUT_TEXT = 'SYNTHETIC_PUBLIC_TEXT\n第二行 <plain>   ✉️';

type Json = Record<string, any>;
type Reply = { status: number; headers: IncomingMessage['headers']; body: Json | null; raw: string };
type Creds = { cookie: string; csrf: string; epoch: string };
type Tap = { readonly writes: string[]; pressure: boolean; failPublic: boolean; closed: Promise<void>;
  drained(): Promise<void> };
type Sse = Reply & { tap: Tap; frames: string[]; ended: Promise<void>; next(timeoutMs?: number): Promise<string>;
  destroy(): void };
type Host = { phases: LivePhase[]; next: Array<(binding: LiveBinding) => unknown>; readCurrent: LiveReadCurrent };
type Live = { port: LivePort; room: string; host: Host };

const tick = (): Promise<void> => new Promise((resolve) => { setImmediate(resolve); });
const serviceCode = (name: string) => (error: unknown): boolean =>
  error instanceof ChatHttpServiceError && error.code === name && error.message === name;

/** Synthetic trusted host: current for the exact binding unless a one-shot answer is queued. */
function host(): Host {
  const state: Host = { phases: [], next: [], readCurrent: ((binding: LiveBinding, phase: LivePhase): unknown => {
    state.phases.push(phase);
    const once = state.next.shift();
    return once === undefined ? { kind: 'current', binding } : once(binding);
  }) as LiveReadCurrent };
  return state;
}
function clockFixture() {
  const value = { mono: 10_000, wall: 1_790_000_000_000 };
  const hooks: { mono?: () => void; wall?: () => void } = {};
  return { value, hooks, clock: {
    monotonic: (): number => { hooks.mono?.(); return value.mono; },
    wall: (): number => { hooks.wall?.(); return value.wall; },
  } };
}
/** Test adapter on an SSE response: records each write; can report backpressure or throw on PUBLIC_TEXT. */
function tapResponse(res: ServerResponse): Tap {
  const tap: Tap = { writes: [], pressure: false, failPublic: false, closed: Promise.resolve(),
    drained: (): Promise<void> => {
      if (res.destroyed || res.writableEnded) return Promise.reject(new Error('SSE_CLOSED_BEFORE_DRAIN'));
      if (!res.writableNeedDrain) return Promise.resolve();
      return new Promise<void>((resolve, reject) => {
        const cleanup = (): void => { res.off('drain', onDrain).off('close', onClose); };
        const onDrain = (): void => { cleanup(); resolve(); };
        const onClose = (): void => { cleanup(); reject(new Error('SSE_CLOSED_BEFORE_DRAIN')); };
        res.once('drain', onDrain).once('close', onClose);
      });
    } };
  const original = res.write as unknown as (this: ServerResponse, ...args: unknown[]) => boolean;
  res.write = function (this: ServerResponse, ...args: unknown[]): boolean {
    const chunk = args[0];
    const text = typeof chunk === 'string' ? chunk : Buffer.from(chunk as Uint8Array).toString('utf8');
    if (tap.failPublic && text.includes('"kind":"PUBLIC_TEXT"')) throw new Error('SYNTHETIC_WRITE_FAILURE');
    tap.writes.push(text);
    const flushed = original.apply(this, args);
    return tap.pressure ? false : flushed; // the bytes were still handed to the socket
  } as unknown as ServerResponse['write'];
  return tap;
}
function collect(res: IncomingMessage, done: (reply: Reply) => void): void {
  const chunks: Buffer[] = [];
  res.on('data', (chunk: Buffer) => { chunks.push(chunk); });
  res.on('error', () => undefined);
  res.once('end', () => {
    const raw = Buffer.concat(chunks).toString('utf8');
    let body: Json | null = null;
    try { body = JSON.parse(raw) as Json; } catch { body = null; }
    done({ status: res.statusCode ?? 0, headers: res.headers, body, raw });
  });
}
function data(frame: string): Json {
  assert.ok(frame.startsWith('data: ') && !frame.includes('\n') && !frame.includes('\r'), frame.slice(0, 48));
  return JSON.parse(frame.slice('data: '.length)) as Json;
}
async function nextData(sse: Sse): Promise<Json> {
  for (;;) {
    const frame = await sse.next();
    if (frame !== ': keepalive') return data(frame);
  }
}
function liveError(reply: Reply, status: number, code: string, roomEpoch: string | null): void {
  assert.equal(reply.status, status, reply.raw);
  assert.ok(reply.body !== null, reply.raw);
  assert.deepEqual(Object.keys(reply.body), ['version', 'serverEpoch', 'roomEpoch', 'error']);
  assert.equal(reply.body.version, 1);
  assert.match(String(reply.body.serverEpoch), UUID_RE);
  assert.equal(reply.body.roomEpoch, roomEpoch);
  assert.deepEqual(reply.body.error, { code });
  assert.equal(reply.headers['cache-control'], 'no-store');
}
const message = (creds: Creds, ready: Json, clientMessageId: string = randomUUID(), text = IN_TEXT) => ({ version: 1,
  serverEpoch: creds.epoch, roomEpoch: String(ready.roomEpoch), streamId: String(ready.streamId), clientMessageId, text });
const receiptPath = (creds: Creds, room: string, id: string): string =>
  `/api/live/receipts/${id}?serverEpoch=${creds.epoch}&roomEpoch=${room}`;
const noPublicText = (sse: Sse): boolean => sse.frames.every((frame) => !frame.includes('PUBLIC_TEXT'))
  && sse.tap.writes.every((write) => !write.includes('PUBLIC_TEXT'));

async function fixture(t: TestContext) {
  assert.equal(new X509Certificate(CERT).fingerprint256, FINGERPRINT);
  const time = clockFixture();
  const server = createServer({ key: KEY, cert: CERT });
  const sockets = new Set<Duplex>();
  const requests = new Set<ClientRequest>();
  const taps = new Map<string, Tap>();
  const arrivals = new Map<string, () => void>();
  server.on('connection', (socket: Duplex) => { sockets.add(socket); socket.once('close', () => sockets.delete(socket)); });
  await new Promise<void>((resolve, reject) => { server.once('error', reject); server.listen(0, '127.0.0.1', () => resolve()); });
  const port = (server.address() as AddressInfo).port;
  const origin = `https://localhost:${port}`;
  const hostHeader = `localhost:${port}`;
  const service: ChatHttpService = createChatHttpService({ publicOrigin: origin, sender: { ...SENDER },
    channel: { ...CHANNEL }, clock: time.clock });
  server.on('request', (req: IncomingMessage, res: ServerResponse) => {
    const marker = req.headers['x-synthetic-marker'];
    const tap = (req.url ?? '').startsWith('/api/live/events') ? tapResponse(res) : null;
    service.handler(req, res); // its synchronous pre-body phase has run when this returns
    if (typeof marker !== 'string') return;
    if (tap !== null) {
      // Registered after the service's own listener, so it settles after the service released the slot.
      tap.closed = new Promise<void>((resolve) => { res.once('close', () => resolve()); });
      taps.set(marker, tap);
    }
    arrivals.get(marker)?.();
  });
  t.after(async () => {
    service.owner.close();
    for (const req of requests) req.destroy();
    for (const socket of sockets) socket.destroy();
    await new Promise<void>((resolve) => { server.close(() => resolve()); });
  });
  const options = (method: string, path: string, headers: OutgoingHttpHeaders): RequestOptions => ({ hostname: '127.0.0.1',
    port, servername: 'localhost', method, path, headers, ca: CERT, rejectUnauthorized: true, agent: false });
  const headersFor = (method: string, creds: Creds | null, length: number, extra: OutgoingHttpHeaders): OutgoingHttpHeaders => {
    const headers: OutgoingHttpHeaders = { Host: hostHeader, 'X-Synthetic-Marker': randomUUID() };
    if (method === 'POST') Object.assign(headers, { Origin: origin, 'Content-Type': 'application/json', 'Content-Length': String(length) });
    if (creds !== null) Object.assign(headers, { Cookie: creds.cookie, 'X-CSRF-Token': creds.csrf });
    Object.assign(headers, extra);
    for (const key of Object.keys(headers)) if (headers[key] === undefined) delete headers[key];
    return headers;
  };
  function call(method: 'GET' | 'POST', path: string, creds: Creds | null, value?: unknown,
    extra: OutgoingHttpHeaders = {}): Promise<Reply> {
    const payload = value === undefined ? Buffer.alloc(0) : Buffer.from(JSON.stringify(value), 'utf8');
    return new Promise((resolve, reject) => {
      const req = request(options(method, path, headersFor(method, creds, payload.length, extra)), (res) => collect(res, resolve));
      requests.add(req);
      req.once('close', () => requests.delete(req));
      req.on('error', reject);
      req.end(payload);
    });
  }
  /** Headers plus one body byte; `arrived` settles once the service's synchronous pre-body phase has run. */
  function slow(path: string, creds: Creds, value: unknown): { arrived: Promise<void>; finish(): Promise<Reply> } {
    const payload = Buffer.from(JSON.stringify(value), 'utf8');
    const headers = headersFor('POST', creds, payload.length, {});
    const marker = String(headers['X-Synthetic-Marker']);
    const arrived = new Promise<void>((resolve) => { arrivals.set(marker, resolve); });
    let settle!: (reply: Reply) => void;
    const reply = new Promise<Reply>((resolve) => { settle = resolve; });
    const req = request(options('POST', path, headers), (res) => collect(res, settle));
    requests.add(req);
    req.once('close', () => requests.delete(req));
    req.on('error', () => settle({ status: 0, headers: {}, body: null, raw: '' }));
    req.flushHeaders();
    req.write(payload.subarray(0, 1));
    return { arrived: arrived.then(tick), finish: () => { req.end(payload.subarray(1)); return reply; } };
  }
  /** Incremental SSE reader: frames split on LF LF across any chunking; never one chunk per frame. */
  function events(creds: Creds, query = `serverEpoch=${creds.epoch}`, extra: OutgoingHttpHeaders = {}): Promise<Sse> {
    const headers = headersFor('GET', creds, 0, { Accept: 'text/event-stream', ...extra });
    const marker = String(headers['X-Synthetic-Marker']);
    return new Promise((resolve, reject) => {
      const req = request(options('GET', `/api/live/events?${query}`, headers), (res) => {
        const tap = taps.get(marker) ?? { writes: [], pressure: false, failPublic: false, closed: Promise.resolve(),
          drained: (): Promise<void> => Promise.reject(new Error('NO_SSE_RESPONSE')) };
        if (res.statusCode !== 200) {
          collect(res, (reply) => resolve({ ...reply, tap, frames: [], ended: Promise.resolve(),
            next: () => Promise.reject(new Error('NO_STREAM')), destroy: () => undefined }));
          return;
        }
        const frames: string[] = [];
        const waiters = new Set<() => void>();
        let buffer = Buffer.alloc(0);
        let cursor = 0;
        let ended = false;
        let markEnded!: () => void;
        const endedPromise = new Promise<void>((done) => { markEnded = done; });
        const wake = (): void => { for (const waiter of [...waiters]) waiter(); };
        const finish = (): void => { if (ended) return; ended = true; markEnded(); wake(); };
        res.on('data', (chunk: Buffer) => {
          buffer = Buffer.concat([buffer, chunk]);
          for (let split = buffer.indexOf('\n\n'); split >= 0; split = buffer.indexOf('\n\n')) {
            frames.push(buffer.subarray(0, split).toString('utf8'));
            buffer = buffer.subarray(split + 2);
          }
          wake();
        });
        res.on('error', finish);
        res.once('end', finish);
        res.once('close', finish);
        const next = (timeoutMs = 4_000): Promise<string> => new Promise<string>((ok, fail) => {
          const attempt = (): void => {
            if (cursor < frames.length) { done(); ok(frames[cursor++] ?? ''); } else if (ended) { done(); fail(new Error('STREAM_ENDED')); }
          };
          const timer = setTimeout(() => { done(); fail(new Error('NO_FRAME')); }, timeoutMs);
          const done = (): void => { waiters.delete(attempt); clearTimeout(timer); };
          waiters.add(attempt);
          attempt();
        });
        resolve({ status: 200, headers: res.headers, body: null, raw: '', tap, frames, ended: endedPromise, next,
          destroy: () => { res.destroy(); req.destroy(); } });
      });
      requests.add(req);
      req.once('close', () => requests.delete(req));
      req.on('error', reject);
      req.end();
    });
  }
  const credsOf = (reply: Reply): Creds => {
    assert.equal(reply.status, 200, reply.raw);
    const set = reply.headers['set-cookie'];
    assert.ok(set !== undefined && set.length === 1);
    return { cookie: (set[0] ?? '').split(';')[0] ?? '', csrf: String(reply.body?.csrfToken), epoch: String(reply.body?.serverEpoch) };
  };
  const anonymous = async (): Promise<Creds> => credsOf(await call('GET', '/api/session', null));
  const login = async (): Promise<Creds> => {
    const anon = await anonymous();
    return credsOf(await call('POST', '/api/session', anon, { version: 1, pairingCode: service.owner.issuePairingCode().code }));
  };
  const bind = (): Live => {
    const authority = host();
    const live = service.owner.bindLive({ run: { ...RUN }, routeLease: 'synthetic-route-lease', readCurrent: authority.readCurrent });
    return { port: live, room: live.binding().roomEpoch, host: authority };
  };
  return { service, time, call, slow, events, anonymous, login, bind };
}

function local(): { service: ChatHttpService; port: LivePort; authority: Host } {
  const service = createChatHttpService({ publicOrigin: 'https://chat.example.test', sender: { ...SENDER },
    channel: { ...CHANNEL } });
  const authority = host();
  const port = service.owner.bindLive({ run: { ...RUN }, routeLease: 'synthetic-route-lease',
    readCurrent: authority.readCurrent });
  return { service, port, authority };
}

test('bindLive is a closed once-only local boundary that never invokes host accessors', () => {
  const make = (clock?: { wall(): number; monotonic(): number }): ChatHttpService => createChatHttpService({
    publicOrigin: 'https://chat.example.test', sender: { ...SENDER }, channel: { ...CHANNEL }, ...(clock ? { clock } : {}) });
  const service = make();
  assert.deepEqual(Object.keys(service.owner).sort(), ['close', 'issuePairingCode', 'revokeSessions']);
  assert.equal(typeof service.owner.bindLive, 'function');
  const authority = host();
  let touched = 0;
  const base = { run: { ...RUN }, routeLease: 'synthetic-route-lease', readCurrent: authority.readCurrent };
  const accessorRun = Object.defineProperty({ generation: 1, consentRevision: 1, runtimeEpoch: 1, artifactId: null }, 'id',
    { enumerable: true, get: () => { touched += 1; return 'run'; } });
  const trap = new Proxy(base, { get: () => { touched += 1; return undefined; },
    getOwnPropertyDescriptor: () => { touched += 1; return undefined; }, ownKeys: () => { touched += 1; return []; } });
  const invalid: unknown[] = [null, 'options', [], {}, { ...base, extra: true }, { ...base, run: { ...RUN, extra: 1 } },
    { ...base, run: { ...RUN, generation: -1 } }, { ...base, run: { ...RUN, consentRevision: 1.5 } },
    { ...base, run: { ...RUN, runtimeEpoch: 2 ** 53 } }, { ...base, run: { ...RUN, id: '' } },
    { ...base, run: { ...RUN, id: 'é'.repeat(65) } }, { ...base, run: { ...RUN, id: 'a\ud800' } },
    { ...base, run: { ...RUN, artifactId: 7 } }, { ...base, routeLease: ' ' }, { ...base, readCurrent: 'current' },
    { ...base, run: accessorRun }, trap, { ...base, readCurrent: new Proxy(authority.readCurrent, {}) },
    Object.assign(Object.create({ inherited: true }) as object, base)];
  for (const options of invalid)
    assert.throws(() => service.owner.bindLive(options as LiveBindOptions), serviceCode('INVALID_INPUT'));
  assert.equal(touched, 0, 'no accessor or proxy trap was invoked');
  assert.deepEqual(authority.phases, [], 'binding never consults the host');

  const run: { id: string; generation: number; consentRevision: number; runtimeEpoch: number; artifactId: string | null } =
    { ...RUN, artifactId: 'artifact/synthetic-1' };
  const port = service.owner.bindLive({ run, routeLease: 'synthetic-route-lease', readCurrent: authority.readCurrent });
  run.id = 'mutated-after-bind';
  const binding = port.binding();
  assert.deepEqual(Object.keys(binding), ['run', 'routeLease', 'serverEpoch', 'roomEpoch', 'senderId', 'channelId']);
  assert.deepEqual(binding.run, { ...RUN, artifactId: 'artifact/synthetic-1' });
  assert.ok(Object.isFrozen(binding) && Object.isFrozen(binding.run));
  assert.match(binding.serverEpoch, UUID_RE);
  assert.match(binding.roomEpoch, UUID_RE);
  assert.notEqual(binding.roomEpoch, binding.serverEpoch);
  assert.deepEqual([binding.routeLease, binding.senderId, binding.channelId], ['synthetic-route-lease', SENDER.id, CHANNEL.id]);
  assert.equal(port.binding(), binding);
  assert.throws(() => service.owner.bindLive(base), serviceCode('LIVE_ALREADY_BOUND'));
  assert.throws(() => port.receipt('not-a-uuid'), serviceCode('INVALID_INPUT'));
  assert.equal(port.receipt(randomUUID()), null);
  assert.deepEqual(port.offerPublicText({ operationId: randomUUID(), text: OUT_TEXT }), { kind: 'NOT_SENT', code: 'NOT_CONNECTED' });
  const id = randomUUID();
  for (const bad of [null, { operationId: id.toUpperCase(), text: 'x' }, { operationId: id, text: ' \n\t ' },
    { operationId: id, text: 'a\ud800' }, { operationId: id, text: 'x'.repeat(4097) }, { operationId: id, text: 'x', extra: true }])
    assert.deepEqual(port.offerPublicText(bad as never), { kind: 'NOT_SENT', code: 'INVALID_INPUT' });
  assert.equal(port.receipt(id), null, 'refused offers claim nothing');
  assert.deepEqual(authority.phases, [], 'refused offers never consult the host');
  assert.equal(port.takeInput(), null);
  assert.deepEqual(authority.phases, ['TAKE_INPUT']);

  port.close();
  port.close();
  assert.throws(() => port.takeInput(), serviceCode('LIVE_CLOSED'));
  assert.deepEqual(port.offerPublicText({ operationId: randomUUID(), text: OUT_TEXT }), { kind: 'NOT_SENT', code: 'CLOSED' });
  assert.equal(port.receipt(randomUUID()), null);
  assert.equal(port.binding(), binding);
  assert.throws(() => service.owner.bindLive(base), serviceCode('LIVE_ALREADY_BOUND'), 'a closed port is never rebound');
  assert.deepEqual(authority.phases, ['TAKE_INPUT']);
  service.owner.close();

  const closedService = make();
  closedService.owner.close();
  assert.throws(() => closedService.owner.bindLive(base), serviceCode('SERVICE_CLOSED'));
  const failing = make({ wall: () => 0, monotonic: () => Number.NaN });
  assert.throws(() => failing.owner.issuePairingCode(), serviceCode('CLOCK_FAILED'));
  assert.throws(() => failing.owner.bindLive(base), serviceCode('CLOCK_FAILED'));
  const later = make();
  const laterPort = later.owner.bindLive(base);
  later.owner.close();
  assert.throws(() => laterPort.takeInput(), serviceCode('LIVE_CLOSED'), 'service close closes the live domain too');
  assert.deepEqual(laterPort.offerPublicText({ operationId: randomUUID(), text: OUT_TEXT }), { kind: 'NOT_SENT', code: 'CLOSED' });
});

test('readCurrent: thenables, throws, malformed or accessor results never authorize; a changed binding closes forever', async () => {
  const unhandled: unknown[] = [];
  const onUnhandled = (reason: unknown): void => { unhandled.push(reason); };
  process.on('unhandledRejection', onUnhandled);
  try {
    const { service, port, authority } = local();
    const binding = port.binding();
    let getterCalls = 0;
    const temporary: Array<(b: LiveBinding) => unknown> = [
      () => Promise.reject(new Error('SYNTHETIC_ASYNC_DENIAL')),
      async (b) => ({ kind: 'current', binding: b }),
      (b) => ({ kind: 'current', binding: b, then: () => undefined }),
      () => { throw new Error('SYNTHETIC_HOST_FAULT'); },
      () => ({ kind: 'denied', reason: 'TEMPORARILY_UNAVAILABLE' }),
      () => ({ kind: 'denied', reason: 'SYNTHETIC_OTHER' }),
      (b) => ({ kind: 'current', binding: { ...b, extra: true } }),
      (b) => Object.defineProperty({ binding: b }, 'kind', { enumerable: true, get: () => { getterCalls += 1; return 'current'; } }),
      (b) => new Proxy({ kind: 'current', binding: b }, {}),
      () => undefined,
    ];
    for (const answer of temporary) {
      authority.next.push(answer);
      assert.throws(() => port.takeInput(), serviceCode('LIVE_UNAVAILABLE'));
      assert.equal(port.takeInput(), null, 'the same original binding can be rechecked later');
    }
    assert.equal(getterCalls, 0);
    authority.next.push((b) => ({ kind: 'current', binding: JSON.parse(JSON.stringify(b)) as unknown }));
    assert.equal(port.takeInput(), null, 'an equal closed data copy of the binding is current');
    await tick();
    await tick();
    assert.deepEqual(unhandled, [], 'a rejected asynchronous answer is observed');

    let inner: unknown = null;
    authority.next.push((b) => {
      assert.equal(port.binding(), b);
      assert.equal(port.receipt(randomUUID()), null);
      return { kind: 'current', binding: b };
    });
    assert.equal(port.takeInput(), null, 'pure observations inside the callback do not fence');
    authority.next.push((b) => { try { port.takeInput(); } catch (error) { inner = error; } return { kind: 'current', binding: b }; });
    assert.throws(() => port.takeInput(), serviceCode('LIVE_UNAVAILABLE'), 'a swallowed reentrant call still fences');
    assert.ok(serviceCode('LIVE_UNAVAILABLE')(inner));
    authority.next.push((b) => { inner = port.offerPublicText({ operationId: randomUUID(), text: OUT_TEXT }); return { kind: 'current', binding: b }; });
    assert.throws(() => port.takeInput(), serviceCode('LIVE_UNAVAILABLE'));
    assert.deepEqual(inner, { kind: 'NOT_SENT', code: 'BUSY' });
    authority.next.push((b) => { service.owner.revokeSessions(); return { kind: 'current', binding: b }; });
    assert.equal(port.takeInput(), null, 'session revocation is not route revocation');

    authority.next.push((b) => ({ kind: 'current', binding: { ...b, routeLease: 'replaced-route-lease' } }));
    assert.throws(() => port.takeInput(), serviceCode('LIVE_AUTHORITY_DENIED'));
    assert.throws(() => port.takeInput(), serviceCode('LIVE_CLOSED'));
    assert.deepEqual(port.offerPublicText({ operationId: randomUUID(), text: OUT_TEXT }), { kind: 'NOT_SENT', code: 'CLOSED' });
    assert.equal(port.binding(), binding);
    service.owner.close();
    for (const reason of ['ROUTE_REVOKED', 'SCOPE_REVOKED'] as const) {
      const other = local();
      other.authority.next.push(() => ({ kind: 'denied', reason }));
      assert.throws(() => other.port.takeInput(), serviceCode('LIVE_AUTHORITY_DENIED'));
      assert.throws(() => other.port.takeInput(), serviceCode('LIVE_CLOSED'));
      other.service.owner.close();
    }
    const closing = local();
    closing.authority.next.push((b) => { closing.port.close(); return { kind: 'current', binding: b }; });
    assert.throws(() => closing.port.takeInput(), serviceCode('LIVE_CLOSED'));
    closing.service.owner.close();
    await tick();
    await tick();
    assert.deepEqual(unhandled, []);
  } finally {
    process.off('unhandledRejection', onUnhandled);
  }
});

test('native HTTPS live flow: READY, volatile uplink, take, public text and a client-app ACK', { timeout: 20_000 }, async (t) => {
  const fx = await fixture(t);
  const { port, room, host: authority } = fx.bind();
  const who = await fx.login();
  const sse = await fx.events(who);
  assert.equal(sse.status, 200, sse.raw);
  assert.equal(sse.headers['content-type'], 'text/event-stream; charset=utf-8');
  assert.equal(sse.headers['cache-control'], 'no-store');
  assert.equal(sse.headers['content-encoding'], undefined);
  assert.equal(sse.headers['access-control-allow-origin'], undefined);
  const ready = data(await sse.next());
  assert.deepEqual(Object.keys(ready), ['version', 'kind', 'serverEpoch', 'roomEpoch', 'streamId']);
  assert.deepEqual([ready.version, ready.kind, ready.serverEpoch, ready.roomEpoch], [1, 'READY', who.epoch, room]);
  assert.match(String(ready.streamId), UUID_RE);
  assert.ok(ready.streamId !== room && ready.streamId !== who.epoch);

  const input = message(who, ready);
  const accepted = await fx.call('POST', '/api/live/messages', who, input);
  assert.equal(accepted.status, 202, accepted.raw);
  assert.ok(accepted.body !== null);
  assert.deepEqual(Object.keys(accepted.body), ['version', 'serverEpoch', 'roomEpoch', 'clientMessageId', 'kind', 'messageId', 'acceptedAt']);
  assert.deepEqual([accepted.body.serverEpoch, accepted.body.roomEpoch, accepted.body.clientMessageId, accepted.body.kind,
    accepted.body.acceptedAt], [who.epoch, room, input.clientMessageId, 'ACCEPTED_VOLATILE', fx.time.value.wall]);
  assert.match(String(accepted.body.messageId), UUID_RE);
  assert.notEqual(accepted.body.messageId, input.clientMessageId);
  assert.ok(!accepted.raw.includes('SYNTHETIC_LIVE_UPLINK'));
  fx.time.value.wall += 1_000;
  const duplicate = await fx.call('POST', '/api/live/messages', who, input);
  assert.equal(duplicate.status, 200);
  assert.deepEqual(duplicate.body, accepted.body);
  liveError(await fx.call('POST', '/api/live/messages', who, { ...input, text: `${IN_TEXT} ` }), 409, 'IDEMPOTENCY_CONFLICT', room);
  assert.deepEqual((await fx.call('GET', receiptPath(who, room, input.clientMessageId), who)).body, accepted.body);
  const missing = randomUUID();
  assert.deepEqual((await fx.call('GET', receiptPath(who, room, missing), who)).body, { version: 1, serverEpoch: who.epoch,
    requestServerEpoch: who.epoch, requestRoomEpoch: room, clientMessageId: missing, kind: 'UNKNOWN' });
  const letterReceipt = await fx.call('GET', `/api/inbox/receipts/${input.clientMessageId}?serverEpoch=${who.epoch}`, who);
  assert.equal(letterReceipt.body?.kind, 'UNKNOWN', 'a live message never becomes a letter');
  const letter = await fx.call('POST', '/api/inbox', who, { version: 1, serverEpoch: who.epoch, clientMessageId: randomUUID(),
    text: 'SYNTHETIC_LETTER_ONLY' });
  assert.equal(letter.status, 202, letter.raw);

  const taken = port.takeInput();
  assert.ok(taken !== null && Object.isFrozen(taken));
  assert.deepEqual(taken, { kind: 'LIVE_INPUT_VOLATILE', serverEpoch: who.epoch, roomEpoch: room,
    clientMessageId: input.clientMessageId, messageId: accepted.body.messageId, text: IN_TEXT, sender: SENDER,
    channel: CHANNEL, acceptedAt: accepted.body.acceptedAt });
  assert.equal(port.takeInput(), null, 'consumed once; letters never appear here');
  assert.deepEqual((await fx.call('GET', receiptPath(who, room, input.clientMessageId), who)).body, accepted.body,
    'taking keeps the historical receipt');

  const operationId = randomUUID();
  const offered = port.offerPublicText({ operationId, text: OUT_TEXT });
  assert.deepEqual(offered, { kind: 'UNKNOWN', serverEpoch: who.epoch, roomEpoch: room, operationId });
  const sent = await nextData(sse);
  assert.deepEqual(Object.keys(sent), ['version', 'kind', 'serverEpoch', 'roomEpoch', 'streamId', 'operationId', 'text', 'ackNonce']);
  assert.deepEqual([sent.version, sent.kind, sent.serverEpoch, sent.roomEpoch, sent.streamId, sent.operationId, sent.text],
    [1, 'PUBLIC_TEXT', who.epoch, room, ready.streamId, operationId, OUT_TEXT]);
  assert.match(String(sent.ackNonce), NONCE_RE);
  assert.deepEqual(port.receipt(operationId), offered);
  assert.ok(!JSON.stringify(port.receipt(operationId)).includes(String(sent.ackNonce)), 'local receipts never expose the nonce');
  const ack = { version: 1, serverEpoch: who.epoch, roomEpoch: room, streamId: String(ready.streamId), operationId,
    ackNonce: String(sent.ackNonce) };
  const forged = `${ack.ackNonce.startsWith('A') ? 'B' : 'A'}${ack.ackNonce.slice(1)}`;
  liveError(await fx.call('POST', '/api/live/acks', who, { ...ack, ackNonce: forged }), 409, 'LIVE_STALE', room);
  liveError(await fx.call('POST', '/api/live/acks', who, { ...ack, operationId: randomUUID() }), 409, 'LIVE_STALE', room);
  liveError(await fx.call('POST', '/api/live/acks', who, { ...ack, extra: true }), 400, 'INVALID_REQUEST', room);
  assert.equal(port.receipt(operationId)?.kind, 'UNKNOWN');
  const acked = await fx.call('POST', '/api/live/acks', who, ack);
  assert.equal(acked.status, 200, acked.raw);
  assert.deepEqual(acked.body, { version: 1, serverEpoch: who.epoch, roomEpoch: room, operationId, kind: 'CLIENT_REPORTED_RECEIVED' });
  assert.deepEqual(port.receipt(operationId), { kind: 'CLIENT_REPORTED_RECEIVED', serverEpoch: who.epoch, roomEpoch: room, operationId });
  assert.deepEqual((await fx.call('POST', '/api/live/acks', who, ack)).body, acked.body, 'a repeated valid ACK is idempotent');

  const writes = sse.tap.writes.length;
  assert.deepEqual(port.offerPublicText({ operationId, text: OUT_TEXT }), port.receipt(operationId));
  assert.deepEqual(port.offerPublicText({ operationId, text: 'SYNTHETIC_OTHER' }),
    { kind: 'CONFLICT', serverEpoch: who.epoch, roomEpoch: room, operationId });
  assert.equal(sse.tap.writes.length, writes, 'a retained operation is never written again');
  for (const phase of ['CONNECT', 'INPUT', 'TAKE_INPUT', 'OUTPUT', 'ACK'] as const) assert.ok(authority.phases.includes(phase), phase);
  sse.destroy();
});

test('stream admission: binding, CSRF, Last-Event-ID, epochs and one active stream that is never stolen', { timeout: 20_000 }, async (t) => {
  const fx = await fixture(t);
  const who = await fx.login();
  liveError(await fx.events(who), 503, 'UNAVAILABLE', null);
  const { port, room, host: authority } = fx.bind();
  liveError(await fx.events(who, `serverEpoch=${who.epoch}`, { 'X-CSRF-Token': undefined }), 403, 'CSRF_DENIED', room);
  liveError(await fx.events(who, `serverEpoch=${who.epoch}`, { 'Last-Event-ID': '0' }), 400, 'INVALID_REQUEST', room);
  liveError(await fx.events(who, `serverEpoch=${who.epoch}`, { Origin: 'https://other.synthetic.invalid' }), 403, 'CSRF_DENIED', room);
  liveError(await fx.events(who, `serverEpoch=${randomUUID()}`), 409, 'EPOCH_CHANGED', room);
  for (const query of ['', `serverEpoch=${who.epoch}&roomEpoch=${room}`, `serverEpoch=${who.epoch.toUpperCase()}`])
    liveError(await fx.events(who, query), 400, 'INVALID_REQUEST', room);
  liveError(await fx.events(await fx.anonymous()), 401, 'UNAUTHENTICATED', room);
  const unknownLetterError = await fx.call('POST', '/api/inbox', who, { version: 1 });
  assert.deepEqual(Object.keys(unknownLetterError.body ?? {}), ['version', 'serverEpoch', 'error'], 'letter errors keep their shape');
  assert.deepEqual(authority.phases, [], 'refused admissions never consult the host');

  authority.next.push(() => ({ kind: 'denied', reason: 'TEMPORARILY_UNAVAILABLE' }));
  liveError(await fx.events(who), 503, 'UNAVAILABLE', room);
  const first = await fx.events(who);
  assert.equal(first.status, 200, first.raw);
  const ready = data(await first.next());
  liveError(await fx.events(who), 409, 'LIVE_BUSY', room);
  const other = await fx.login();
  liveError(await fx.events(other), 409, 'LIVE_BUSY', room);
  const operationId = randomUUID();
  assert.equal(port.offerPublicText({ operationId, text: OUT_TEXT }).kind, 'UNKNOWN');
  assert.equal((await nextData(first)).operationId, operationId, 'the original stream keeps its slot');
  liveError(await fx.call('POST', '/api/live/messages', other, message(other, ready)), 409, 'LIVE_STALE', room);

  first.destroy();
  await first.tap.closed;
  const second = await fx.events(other);
  assert.equal(second.status, 200, second.raw);
  const replacement = data(await second.next());
  assert.equal(replacement.roomEpoch, room);
  assert.notEqual(replacement.streamId, ready.streamId);
  await tick();
  assert.ok(noPublicText(second), 'reconnection never replays old downlink text');
  second.destroy();
});

test('a late correctly bound ACK clarifies UNKNOWN; another stream or session cannot acknowledge it', { timeout: 20_000 }, async (t) => {
  const fx = await fixture(t);
  const { port, room } = fx.bind();
  const who = await fx.login();
  const first = await fx.events(who);
  const ready = data(await first.next());
  const operationId = randomUUID();
  assert.equal(port.offerPublicText({ operationId, text: OUT_TEXT }).kind, 'UNKNOWN');
  const sent = await nextData(first);
  first.destroy();
  await first.tap.closed;
  assert.deepEqual(port.offerPublicText({ operationId: randomUUID(), text: OUT_TEXT }), { kind: 'NOT_SENT', code: 'NOT_CONNECTED' });
  assert.equal(port.receipt(operationId)?.kind, 'UNKNOWN', 'disconnect neither refunds nor confirms');

  const second = await fx.events(who);
  const replacement = data(await second.next());
  const ack = { version: 1, serverEpoch: who.epoch, roomEpoch: room, streamId: String(ready.streamId), operationId,
    ackNonce: String(sent.ackNonce) };
  liveError(await fx.call('POST', '/api/live/acks', who, { ...ack, streamId: String(replacement.streamId) }), 409, 'LIVE_STALE', room);
  const other = await fx.login();
  liveError(await fx.call('POST', '/api/live/acks', other, ack), 409, 'LIVE_STALE', room);
  liveError(await fx.call('POST', '/api/live/acks', who, { ...ack, roomEpoch: randomUUID() }), 409, 'LIVE_STALE', room);
  liveError(await fx.call('POST', '/api/live/acks', who, { ...ack, serverEpoch: randomUUID() }), 409, 'EPOCH_CHANGED', room);
  assert.equal(port.receipt(operationId)?.kind, 'UNKNOWN');
  const late = await fx.call('POST', '/api/live/acks', who, ack);
  assert.equal(late.status, 200, late.raw);
  assert.equal(port.receipt(operationId)?.kind, 'CLIENT_REPORTED_RECEIVED', 'no reconnect or retransmission was needed');
  assert.ok(noPublicText(second), 'the old text was not replayed on the new stream');

  const nextOperation = randomUUID();
  assert.equal(port.offerPublicText({ operationId: nextOperation, text: OUT_TEXT }).kind, 'UNKNOWN');
  const nextSent = await nextData(second);
  fx.service.owner.revokeSessions();
  await second.tap.closed;
  await second.ended;
  liveError(await fx.call('POST', '/api/live/acks', who, { ...ack, streamId: String(replacement.streamId),
    operationId: nextOperation, ackNonce: String(nextSent.ackNonce) }), 401, 'UNAUTHENTICATED', room);
  assert.equal(port.receipt(nextOperation)?.kind, 'UNKNOWN', 'a retired dispatch session cannot confirm later');
  assert.equal(port.receipt(operationId)?.kind, 'CLIENT_REPORTED_RECEIVED');
});

test('a slow live message is never rescued by a replacement stream or session', { timeout: 20_000 }, async (t) => {
  const fx = await fixture(t);
  const { port, room } = fx.bind();
  const who = await fx.login();
  const first = await fx.events(who);
  const ready = data(await first.next());
  const input = message(who, ready);
  const pending = fx.slow('/api/live/messages', who, input);
  await pending.arrived;
  first.destroy();
  await first.tap.closed;
  const second = await fx.events(who);
  const replacement = data(await second.next());
  liveError(await pending.finish(), 409, 'LIVE_STALE', room);
  assert.equal((await fx.call('GET', receiptPath(who, room, input.clientMessageId), who)).body?.kind, 'UNKNOWN');

  const nextInput = message(who, replacement);
  const nextPending = fx.slow('/api/live/messages', who, nextInput);
  await nextPending.arrived;
  fx.service.owner.revokeSessions();
  await second.tap.closed;
  const fresh = await fx.login();
  const third = await fx.events(fresh);
  assert.equal(data(await third.next()).kind, 'READY');
  liveError(await nextPending.finish(), 401, 'UNAUTHENTICATED', room);
  assert.equal((await fx.call('GET', receiptPath(fresh, room, nextInput.clientMessageId), fresh)).body?.kind, 'UNKNOWN');
  liveError(await fx.call('POST', '/api/live/messages', fresh, message(fresh, ready)), 409, 'LIVE_STALE', room);
  assert.equal(port.takeInput(), null, 'no refused body was retained');
  third.destroy();
});

for (const action of ['revoke', 'logout', 'port-close', 'service-close'] as const)
test(`${action} fences the active stream and keeps live history`, { timeout: 20_000 }, async (t) => {
  const fx = await fixture(t);
  const { port, room } = fx.bind();
  const who = await fx.login();
  const sse = await fx.events(who);
  const ready = data(await sse.next());
  const input = message(who, ready);
  const accepted = await fx.call('POST', '/api/live/messages', who, input);
  assert.equal(accepted.status, 202, accepted.raw);
  const operationId = randomUUID();
  assert.equal(port.offerPublicText({ operationId, text: OUT_TEXT }).kind, 'UNKNOWN');
  if (action === 'revoke') fx.service.owner.revokeSessions();
  else if (action === 'logout') assert.equal((await fx.call('POST', '/api/logout', who, { version: 1 })).status, 200);
  else if (action === 'port-close') port.close();
  else fx.service.owner.close();
  await sse.tap.closed;
  await sse.ended;
  const portClosed = action === 'port-close' || action === 'service-close';
  assert.deepEqual(port.offerPublicText({ operationId: randomUUID(), text: OUT_TEXT }),
    { kind: 'NOT_SENT', code: portClosed ? 'CLOSED' : 'NOT_CONNECTED' });
  assert.equal(port.receipt(operationId)?.kind, 'UNKNOWN', 'fencing keeps the dispatch fact');
  if (action === 'service-close') {
    assert.equal((await fx.call('GET', '/api/session', null)).status, 503);
    assert.throws(() => port.takeInput(), serviceCode('LIVE_CLOSED'));
    return;
  }
  const viewer = await fx.login();
  assert.deepEqual((await fx.call('GET', receiptPath(viewer, room, input.clientMessageId), viewer)).body, accepted.body,
    'historical acceptance survives credential and port fences');
  if (portClosed) {
    assert.throws(() => port.takeInput(), serviceCode('LIVE_CLOSED'));
    liveError(await fx.events(viewer), 503, 'UNAVAILABLE', room);
    liveError(await fx.call('POST', '/api/live/messages', viewer, message(viewer, ready)), 503, 'UNAVAILABLE', room);
  } else {
    assert.equal(port.takeInput()?.clientMessageId, input.clientMessageId, 'credential fences do not erase the live mailbox');
    const again = await fx.events(viewer);
    assert.equal(data(await again.next()).kind, 'READY');
    await tick();
    assert.ok(noPublicText(again));
    again.destroy();
  }
});

test('backpressure and a throwing write keep one UNKNOWN attempt and close only the owned response', { timeout: 30_000 }, async (t) => {
  const fx = await fixture(t);
  const { port, room } = fx.bind();
  const who = await fx.login();
  const sse = await fx.events(who);
  const ready = data(await sse.next());
  sse.tap.pressure = true;
  const first = randomUUID();
  assert.equal(port.offerPublicText({ operationId: first, text: OUT_TEXT }).kind, 'UNKNOWN');
  const started = performance.now();
  const written = sse.tap.writes.length;
  const refused = randomUUID();
  assert.deepEqual(port.offerPublicText({ operationId: refused, text: OUT_TEXT }), { kind: 'NOT_SENT', code: 'BUSY' });
  assert.equal(port.receipt(refused), null, 'a refused offer claims nothing');
  const sent = await nextData(sse);
  assert.equal(sent.operationId, first, 'the attempted bytes still travel; the server only knows UNKNOWN');
  assert.equal((await fx.call('GET', '/api/session', who)).status, 200, 'other service sockets stay usable');
  await sse.tap.closed;
  const elapsed = performance.now() - started;
  assert.ok(elapsed >= 4_500 && elapsed < 9_000, String(elapsed));
  assert.equal(sse.tap.writes.length, written, 'no heartbeat or rewrite was queued behind backpressure');
  assert.equal(port.receipt(first)?.kind, 'UNKNOWN', 'drain is not a receipt and the deadline is not a refund');
  assert.deepEqual(port.offerPublicText({ operationId: first, text: OUT_TEXT }), port.receipt(first));
  const late = await fx.call('POST', '/api/live/acks', who, { version: 1, serverEpoch: who.epoch, roomEpoch: room,
    streamId: String(ready.streamId), operationId: first, ackNonce: String(sent.ackNonce) });
  assert.equal(late.status, 200, late.raw);

  const next = await fx.events(who);
  assert.equal(data(await next.next()).kind, 'READY');
  next.tap.failPublic = true;
  const thrown = randomUUID();
  assert.deepEqual(port.offerPublicText({ operationId: thrown, text: OUT_TEXT }),
    { kind: 'UNKNOWN', serverEpoch: who.epoch, roomEpoch: room, operationId: thrown });
  await next.tap.closed;
  await next.ended;
  assert.equal(port.receipt(thrown)?.kind, 'UNKNOWN', 'a throwing write is never refunded or rewritten');
  assert.ok(next.tap.writes.every((write) => !write.includes(thrown)));
  assert.deepEqual(port.offerPublicText({ operationId: thrown, text: OUT_TEXT }), port.receipt(thrown));
  const after = await fx.events(who);
  assert.equal(data(await after.next()).kind, 'READY', 'the owned slot was released');
  after.destroy();
});

test('live stores stay bounded by count without eviction, refund or rewrite', { timeout: 60_000 }, async (t) => {
  const fx = await fixture(t);
  const { port, room } = fx.bind();
  const who = await fx.login();
  const sse = await fx.events(who);
  const ready = data(await sse.next());
  const inputs: Array<ReturnType<typeof message>> = [];
  const receipts: Json[] = [];
  for (let index = 0; index < 64; index++) {
    const input = message(who, ready, randomUUID(), `SYNTHETIC_LIVE_${index}`);
    const reply = await fx.call('POST', '/api/live/messages', who, input);
    assert.equal(reply.status, 202, reply.raw);
    inputs.push(input);
    receipts.push(reply.body ?? {});
  }
  const overflow = message(who, ready, randomUUID(), 'SYNTHETIC_OVERFLOW');
  liveError(await fx.call('POST', '/api/live/messages', who, overflow), 429, 'CAPACITY', room);
  const [firstInput] = inputs;
  assert.ok(firstInput !== undefined);
  assert.deepEqual((await fx.call('POST', '/api/live/messages', who, firstInput)).body, receipts[0], 'duplicates reconcile at capacity');
  let taken = 0;
  while (port.takeInput() !== null) taken += 1;
  assert.equal(taken, 64);
  liveError(await fx.call('POST', '/api/live/messages', who, overflow), 429, 'CAPACITY', room);
  assert.equal((await fx.call('GET', receiptPath(who, room, overflow.clientMessageId), who)).body?.kind, 'UNKNOWN');
  assert.deepEqual((await fx.call('GET', receiptPath(who, room, firstInput.clientMessageId), who)).body, receipts[0]);

  const operations: string[] = [];
  for (let index = 0; index < 64; index++) {
    const operationId = randomUUID();
    operations.push(operationId);
    assert.equal(port.offerPublicText({ operationId, text: `SYNTHETIC_OUT_${index}` }).kind, 'UNKNOWN');
    assert.equal((await nextData(sse)).operationId, operationId);
  }
  const extra = randomUUID();
  assert.deepEqual(port.offerPublicText({ operationId: extra, text: OUT_TEXT }), { kind: 'NOT_SENT', code: 'CAPACITY' });
  assert.equal(port.receipt(extra), null);
  for (const operationId of operations) assert.equal(port.receipt(operationId)?.kind, 'UNKNOWN');
  sse.destroy();
});

test('live stores stay bounded by 1 MiB of complete serialized records including JSON escaping', { timeout: 90_000 }, async (t) => {
  const fx = await fixture(t);
  const { port, room } = fx.bind();
  const who = await fx.login();
  const sse = await fx.events(who);
  const ready = data(await sse.next());
  const text = '\u0001'.repeat(4096); // 24576 bytes once JSON-escaped
  let accepted = 0;
  let refusedInput = false;
  for (let index = 0; index < 64 && !refusedInput; index++) {
    const reply = await fx.call('POST', '/api/live/messages', who, message(who, ready, randomUUID(), text));
    if (reply.status === 202) accepted += 1;
    else { liveError(reply, 429, 'CAPACITY', room); refusedInput = true; }
  }
  assert.ok(refusedInput && accepted >= 40 && accepted <= 42, String(accepted));
  let offered = 0;
  let refusedOutput = false;
  for (let index = 0; index < 64 && !refusedOutput; index++) {
    const result = port.offerPublicText({ operationId: randomUUID(), text });
    if (result.kind === 'UNKNOWN') {
      offered += 1;
      assert.equal((await nextData(sse)).text, text);
      // Client receipt of bytes can precede the server's native drain event; wait before the next offer.
      await sse.tap.drained();
    }
    else { assert.deepEqual(result, { kind: 'NOT_SENT', code: 'CAPACITY' }); refusedOutput = true; }
  }
  assert.ok(refusedOutput && offered >= 40 && offered <= 43, String(offered));
  assert.ok(sse.tap.writes.every((write) => Buffer.byteLength(write, 'utf8') <= 32_768), 'every frame fits 32768 bytes');
  sse.destroy();
});

test('authority or clock reentry refuses the attempt and closes its stream until explicit reconnection', { timeout: 20_000 }, async (t) => {
  const fx = await fixture(t);
  const { port, room, host: authority } = fx.bind();
  const who = await fx.login();
  const sse = await fx.events(who);
  const ready = data(await sse.next());
  let inner: unknown = null;
  authority.next.push((b) => { inner = port.offerPublicText({ operationId: randomUUID(), text: OUT_TEXT }); return { kind: 'current', binding: b }; });
  const reentered = message(who, ready);
  liveError(await fx.call('POST', '/api/live/messages', who, reentered), 503, 'UNAVAILABLE', room);
  assert.deepEqual(inner, { kind: 'NOT_SENT', code: 'BUSY' });
  assert.equal((await fx.call('GET', receiptPath(who, room, reentered.clientMessageId), who)).body?.kind, 'UNKNOWN');
  assert.ok(noPublicText(sse), 'the reentrant offer wrote nothing');
  await sse.tap.closed;
  await sse.ended;
  liveError(await fx.call('POST', '/api/live/messages', who, reentered), 409, 'LIVE_STALE', room);
  const resumed = await fx.events(who);
  const resumedReady = data(await resumed.next());
  assert.equal((await fx.call('POST', '/api/live/messages', who,
    { ...reentered, streamId: resumedReady.streamId })).status, 202, 'a later explicit connection keeps the same binding');

  authority.next.push(() => ({ kind: 'denied', reason: 'TEMPORARILY_UNAVAILABLE' }));
  liveError(await fx.call('POST', '/api/live/messages', who, message(who, resumedReady)), 503, 'UNAVAILABLE', room);
  await resumed.tap.closed;
  const again = await fx.events(who);
  const readyAgain = data(await again.next());

  const clocked = message(who, readyAgain);
  const pending = fx.slow('/api/live/messages', who, clocked);
  await pending.arrived;
  fx.time.hooks.mono = () => { delete fx.time.hooks.mono; fx.service.owner.revokeSessions(); };
  liveError(await pending.finish(), 401, 'UNAUTHENTICATED', room);
  await again.tap.closed;
  const viewer = await fx.login();
  assert.equal((await fx.call('GET', receiptPath(viewer, room, clocked.clientMessageId), viewer)).body?.kind, 'UNKNOWN');
  assert.equal(port.takeInput()?.clientMessageId, reentered.clientMessageId);
  assert.equal(port.takeInput(), null);
});

test('heartbeats recheck CONNECT authority and the absolute session TTL bounds the stream', { timeout: 30_000 }, async (t) => {
  const fx = await fixture(t);
  const { port, room, host: authority } = fx.bind();
  const who = await fx.login();
  const sse = await fx.events(who);
  assert.equal(data(await sse.next()).kind, 'READY');
  assert.equal(await sse.next(7_000), ': keepalive');
  assert.equal(authority.phases.filter((phase) => phase === 'CONNECT').length, 2, 'the heartbeat rechecked authority');
  authority.next.push(() => ({ kind: 'denied', reason: 'TEMPORARILY_UNAVAILABLE' }));
  await sse.tap.closed;
  await sse.ended;
  const again = await fx.events(who);
  assert.equal(data(await again.next()).kind, 'READY', 'a temporary refusal keeps the same binding usable');
  fx.time.value.mono += 30 * 60_000;
  assert.deepEqual(port.offerPublicText({ operationId: randomUUID(), text: OUT_TEXT }), { kind: 'NOT_SENT', code: 'NOT_CONNECTED' });
  await again.tap.closed;
  liveError(await fx.events(who), 401, 'UNAUTHENTICATED', room);
});
