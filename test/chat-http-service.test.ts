import { makeTestLeaf } from './fixtures/ephemeral-tls.ts';
const testTLS = makeTestLeaf('localhost');
import assert from 'node:assert/strict';
import { randomUUID } from 'node:crypto';
import { createServer as createPlainServer } from 'node:http';
import type { ServerResponse } from 'node:http';
import { createServer as createTlsServer } from 'node:https';
import { connect as connectPlain } from 'node:net';
import type { AddressInfo, Server as NetServer, Socket } from 'node:net';
import { performance } from 'node:perf_hooks';
import { test } from 'node:test';
import type { TestContext } from 'node:test';
import { connect as connectTls } from 'node:tls';
import { CHAT_HTTP_LIMITS, CHAT_SESSION_COOKIE, ChatHttpServiceError, createChatHttpService } from '../src/chat-http-service.ts';
import type { ChatHttpService, ChatHttpServiceOptions, ChatParty } from '../src/chat-http-service.ts';
import type { Clock } from '../src/store.ts';

// TEST ONLY - NEVER DEPLOY. Coordinator-generated synthetic RSA-2048/SHA-256 loopback fixture
// (CN galatea.synthetic.invalid, SAN localhost + 127.0.0.1), trusted only through the explicit client `ca` below.
// Not a user credential; never use it for a service, an OS/global trust store or any TLS verification bypass.
const TEST_ONLY_NEVER_DEPLOY_KEY = testTLS.key;
const TEST_ONLY_NEVER_DEPLOY_CERT = testTLS.certificate;

type Pair = [string, string];
type Json = Record<string, unknown>;
type Reply = { status: number; headers: Map<string, string[]>; raw: string; body: unknown };
type Creds = { cookie: string; csrf: string };
type SyntheticClock = {
  readonly clock: Clock; mono: number; wall: number; readonly calls: { monotonic: number; wall: number };
  nextMonotonic: (() => number) | null; nextWall: (() => number) | null;
};
type Fixture = {
  readonly port: number; readonly host: string; readonly origin: string; readonly clock: SyntheticClock;
  readonly service: ChatHttpService;
  seen(): number; arrived(count: number): Promise<void>; serverClosed(index: number): Promise<void>;
  dropNextResponse(): void; reboot(): void;
};
type Slow = { reply: Promise<Reply>; serverClosed: Promise<void>; finish(): void; abort(): void };

const SENDER: ChatParty = { id: 'sender:synthetic-01', displayName: '合成写信人' };
const CHANNEL: ChatParty = { id: 'channel/synthetic.letters', displayName: '合成信箱' };
const UUID_PATTERN = /^[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}$/;
const SECRET_PATTERN = /^[A-Za-z0-9_-]{43}$/;

function syntheticClock(): SyntheticClock {
  const state: SyntheticClock = {
    mono: 50_000, wall: 1_793_500_000_000, calls: { monotonic: 0, wall: 0 }, nextMonotonic: null, nextWall: null,
    clock: {
      monotonic: () => {
        state.calls.monotonic += 1;
        const once = state.nextMonotonic; state.nextMonotonic = null;
        return once === null ? state.mono : once();
      },
      wall: () => {
        state.calls.wall += 1;
        const once = state.nextWall; state.nextWall = null;
        return once === null ? state.wall : once();
      },
    },
  };
  return state;
}
function listen(server: NetServer): Promise<number> {
  return new Promise((resolve, reject) => {
    server.once('error', reject);
    server.listen(0, '127.0.0.1', () => resolve((server.address() as AddressInfo).port));
  });
}
function closeServer(server: NetServer & { closeAllConnections(): void }): Promise<void> {
  server.closeAllConnections();
  return new Promise((resolve) => { server.close(() => resolve()); });
}
/** Simulates a socket failure after the service already decided: the reply never leaves the server. */
function dropResponse(res: ServerResponse): void {
  const lose = (): ServerResponse => { res.socket?.destroy(); return res; };
  res.end = lose as unknown as ServerResponse['end'];
}
async function fixture(t: TestContext): Promise<Fixture> {
  const clock = syntheticClock();
  let service: ChatHttpService | null = null;
  let drop = false;
  const closes: Array<Promise<void>> = [];
  const waiters: Array<{ count: number; resolve: () => void }> = [];
  const server = createTlsServer({ key: TEST_ONLY_NEVER_DEPLOY_KEY, cert: TEST_ONLY_NEVER_DEPLOY_CERT }, (req, res) => {
    if (drop) { drop = false; dropResponse(res); }
    if (service === null) { res.destroy(); return; }
    service.handler(req, res);
    closes.push(new Promise<void>((resolve) => { res.once('close', () => resolve()); }));
    for (const waiter of [...waiters]) if (closes.length >= waiter.count) {
      waiters.splice(waiters.indexOf(waiter), 1);
      waiter.resolve();
    }
  });
  const port = await listen(server);
  const origin = `https://localhost:${port}`;
  const boot = (): ChatHttpService => createChatHttpService({ publicOrigin: origin, sender: { ...SENDER },
    channel: { ...CHANNEL }, clock: clock.clock });
  service = boot();
  t.after(async () => { service?.owner.close(); await closeServer(server); });
  return {
    port, host: `localhost:${port}`, origin, clock,
    get service(): ChatHttpService { if (service === null) throw new Error('NO_SERVICE'); return service; },
    seen: () => closes.length,
    arrived: (count) => closes.length >= count ? Promise.resolve()
      : new Promise<void>((resolve) => { waiters.push({ count, resolve: () => resolve() }); }),
    serverClosed: (index) => closes[index] ?? Promise.reject(new Error('NO_REQUEST')),
    dropNextResponse: () => { drop = true; },
    reboot: () => { service?.owner.close(); service = boot(); },
  };
}

function parseReply(buffer: Buffer, final: boolean): Reply | null {
  const split = buffer.indexOf('\r\n\r\n');
  if (split < 0) return null;
  const lines = buffer.subarray(0, split).toString('latin1').split('\r\n');
  const headers = new Map<string, string[]>();
  for (const line of lines.slice(1)) {
    const colon = line.indexOf(':');
    const name = line.slice(0, colon).trim().toLowerCase();
    headers.set(name, [...(headers.get(name) ?? []), line.slice(colon + 1).trim()]);
  }
  const declared = headers.get('content-length')?.[0];
  const rest = buffer.subarray(split + 4);
  if (declared === undefined ? !final : rest.length < Number(declared)) return null;
  const raw = rest.subarray(0, declared === undefined ? rest.length : Number(declared)).toString('utf8');
  let parsed: unknown = null;
  try { parsed = raw === '' ? null : JSON.parse(raw) as unknown; } catch { parsed = raw; }
  return { status: Number((lines[0] ?? '').split(' ')[1]), headers, raw, body: parsed };
}
function readReply(socket: Socket): Promise<Reply> {
  return new Promise((resolve, reject) => {
    let buffer = Buffer.alloc(0);
    let failure: unknown = null;
    let settled = false;
    const settle = (reply: Reply | null): void => {
      if (settled) return;
      settled = true;
      socket.destroy();
      if (reply === null) reject(failure instanceof Error ? failure : new Error('NO_REPLY')); else resolve(reply);
    };
    socket.on('data', (chunk: Buffer) => {
      buffer = Buffer.concat([buffer, chunk]);
      const reply = parseReply(buffer, false);
      if (reply !== null) settle(reply);
    });
    socket.on('error', (error) => { failure = error; });
    socket.on('close', () => settle(parseReply(buffer, true)));
  });
}
/** Real TLS (explicit synthetic CA, default verification) or plain TCP for the refusal test. */
async function open(port: number, payload: Buffer, plain = false): Promise<{ socket: Socket; reply: Promise<Reply> }> {
  const socket: Socket = plain ? connectPlain({ host: '127.0.0.1', port })
    : connectTls({ host: '127.0.0.1', port, servername: 'localhost', ca: [TEST_ONLY_NEVER_DEPLOY_CERT] });
  const reply = readReply(socket);
  reply.catch(() => undefined);
  await new Promise<void>((resolve, reject) => {
    socket.once(plain ? 'connect' : 'secureConnect', () => resolve());
    socket.once('close', () => reject(new Error('CONNECT_FAILED')));
  });
  socket.write(payload);
  return { socket, reply };
}
function requestHead(method: string, path: string, headers: readonly Pair[]): Buffer {
  const lines = headers.map(([name, value]) => `${name}: ${value}\r\n`).join('');
  return Buffer.from(`${method} ${path} HTTP/1.1\r\n${lines}Connection: close\r\n\r\n`, 'latin1');
}
async function exchange(fx: Fixture, method: string, path: string, headers: readonly Pair[],
  payload: string | Buffer = Buffer.alloc(0)): Promise<Reply> {
  const bytes = typeof payload === 'string' ? Buffer.from(payload, 'utf8') : payload;
  return (await open(fx.port, Buffer.concat([requestHead(method, path, headers), bytes]))).reply;
}

function header(reply: Reply, name: string): string | undefined { return reply.headers.get(name)?.join(', '); }
function body(reply: Reply): Json {
  assert.ok(typeof reply.body === 'object' && reply.body !== null && !Array.isArray(reply.body), reply.raw);
  return reply.body as Json;
}
function kind(reply: Reply): unknown { return body(reply).kind; }
function assertWire(reply: Reply): void {
  assert.equal(header(reply, 'content-type'), 'application/json');
  assert.equal(header(reply, 'cache-control'), 'no-store');
  assert.ok(Buffer.byteLength(reply.raw) <= 32_768);
  for (const name of reply.headers.keys()) assert.ok(!name.startsWith('access-control-'), name);
}
function assertError(reply: Reply, status: number, code: string, epoch?: string): void {
  assert.equal(reply.status, status, reply.raw);
  assertWire(reply);
  const error = body(reply);
  assert.deepEqual(Object.keys(error), ['version', 'serverEpoch', 'error']);
  assert.equal(error.version, 1);
  assert.match(String(error.serverEpoch), UUID_PATTERN);
  if (epoch !== undefined) assert.equal(error.serverEpoch, epoch);
  assert.deepEqual(error.error, { code });
  assert.equal(header(reply, 'set-cookie'), undefined);
  assert.equal(header(reply, 'connection'), 'close');
}
function serviceError(code: string): (error: unknown) => boolean {
  return (error) => error instanceof ChatHttpServiceError && error.code === code && error.message === code;
}

function cookieHeader(creds: Creds): Pair { return ['Cookie', `${CHAT_SESSION_COOKIE}=${creds.cookie}`]; }
function postHeaders(fx: Fixture, creds: Creds | null, length: number): Pair[] {
  const headers: Pair[] = [['Host', fx.host], ['Origin', fx.origin], ['Content-Type', 'application/json'],
    ['Content-Length', String(length)]];
  if (creds !== null) headers.push(cookieHeader(creds), ['X-CSRF-Token', creds.csrf]);
  return headers;
}
function replaceHeader(headers: readonly Pair[], name: string, ...values: string[]): Pair[] {
  return [...headers.filter(([key]) => key.toLowerCase() !== name.toLowerCase()), ...values.map((value): Pair => [name, value])];
}
function credsOf(reply: Reply, previous: Creds | null): Creds | null {
  if (reply.status !== 200) return null;
  const set = reply.headers.get('set-cookie');
  const cookie = set === undefined ? previous?.cookie : /^__Host-galatea_session=([A-Za-z0-9_-]{43});/.exec(set[0] ?? '')?.[1];
  const csrf = body(reply).csrfToken;
  return cookie !== undefined && typeof csrf === 'string' ? { cookie, csrf } : null;
}
async function getSession(fx: Fixture, creds: Creds | null = null): Promise<{ reply: Reply; creds: Creds | null }> {
  const headers: Pair[] = [['Host', fx.host]];
  if (creds !== null) headers.push(cookieHeader(creds));
  const reply = await exchange(fx, 'GET', '/api/session', headers);
  return { reply, creds: credsOf(reply, creds) };
}
async function anonymous(fx: Fixture): Promise<Creds> {
  const { reply, creds } = await getSession(fx);
  assert.equal(reply.status, 200, reply.raw);
  assert.ok(creds);
  return creds;
}
function postJson(fx: Fixture, path: string, creds: Creds | null, payload: string | Buffer,
  mutate: (headers: Pair[]) => Pair[] = (headers) => headers): Promise<Reply> {
  return exchange(fx, 'POST', path, mutate(postHeaders(fx, creds, Buffer.byteLength(payload))), payload);
}
async function pair(fx: Fixture, creds: Creds, pairingCode: unknown): Promise<{ reply: Reply; creds: Creds | null }> {
  const reply = await postJson(fx, '/api/session', creds, JSON.stringify({ version: 1, pairingCode }));
  return { reply, creds: credsOf(reply, null) };
}
async function logout(fx: Fixture, creds: Creds): Promise<{ reply: Reply; creds: Creds | null }> {
  const reply = await postJson(fx, '/api/logout', creds, '{"version":1}');
  return { reply, creds: credsOf(reply, null) };
}
async function authenticated(fx: Fixture): Promise<{ creds: Creds; epoch: string }> {
  const anon = await anonymous(fx);
  const result = await pair(fx, anon, fx.service.owner.issuePairingCode().code);
  assert.equal(result.reply.status, 200, result.reply.raw);
  assert.ok(result.creds);
  return { creds: result.creds, epoch: String(body(result.reply).serverEpoch) };
}
function letter(epoch: string, clientMessageId: string = randomUUID(), text = '你好，这是一封合成测试信。'): string {
  return JSON.stringify({ version: 1, serverEpoch: epoch, clientMessageId, text });
}
function submit(fx: Fixture, creds: Creds, payload: string | Buffer): Promise<Reply> {
  return postJson(fx, '/api/inbox', creds, payload);
}
function receipt(fx: Fixture, creds: Creds, clientMessageId: string, serverEpoch: string): Promise<Reply> {
  return exchange(fx, 'GET', `/api/inbox/receipts/${clientMessageId}?serverEpoch=${serverEpoch}`,
    [['Host', fx.host], cookieHeader(creds)]);
}
/** Sends headers plus one body byte, then waits until the listener has run its synchronous pre-body phase. */
async function slowPost(fx: Fixture, path: string, creds: Creds, payload: string): Promise<Slow> {
  const bytes = Buffer.from(payload, 'utf8');
  const index = fx.seen();
  const { socket, reply } = await open(fx.port,
    Buffer.concat([requestHead('POST', path, postHeaders(fx, creds, bytes.length)), bytes.subarray(0, 1)]));
  await fx.arrived(index + 1);
  return { reply, serverClosed: fx.serverClosed(index),
    finish: () => { socket.write(bytes.subarray(1)); }, abort: () => { socket.destroy(); } };
}

test('bootstrap values and the owner surface are closed and sanitized', () => {
  const valid = { publicOrigin: 'https://chat.example.test', sender: SENDER, channel: CHANNEL };
  const rejected = serviceError('INVALID_BOOTSTRAP');
  for (const publicOrigin of ['http://chat.example.test', 'https://chat.example.test/app', 'https://chat.example.test/?a=1',
    'https://chat.example.test/#top', 'https://user:pw@chat.example.test', 'https://CHAT.example.test',
    'https://chat.example.test:443', 'https://chat.example.test//', ' https://chat.example.test', 'chat.example.test', ''])
    assert.throws(() => createChatHttpService({ ...valid, publicOrigin }), rejected, publicOrigin);
  const parties: unknown[] = [null, 'sender', { id: '', displayName: '名' }, { id: '-lead', displayName: '名' },
    { id: 'has space', displayName: '名' }, { id: 'a'.repeat(129), displayName: '名' }, { id: '名字', displayName: '名' },
    { id: 'ok', displayName: '' }, { id: 'ok', displayName: '名'.repeat(81) }, { id: 'ok', displayName: '\ud800' },
    { id: 'ok', displayName: 7 }, { id: 'ok', displayName: '名', role: 'owner' }];
  for (const party of parties) {
    assert.throws(() => createChatHttpService({ ...valid, sender: party as ChatParty }), rejected);
    assert.throws(() => createChatHttpService({ ...valid, channel: party as ChatParty }), rejected);
  }
  assert.throws(() => createChatHttpService(null as unknown as ChatHttpServiceOptions), rejected);
  assert.throws(() => createChatHttpService({ ...valid, clock: { wall: () => 0 } as unknown as Clock }), rejected);
  const edge = createChatHttpService({ publicOrigin: 'https://chat.example.test:8443/',
    sender: { id: `a${'.'.repeat(127)}`, displayName: '名'.repeat(80) }, channel: { id: 'A9._:/-', displayName: 'x' } });
  assert.deepEqual(Object.keys(edge).sort(), ['handler', 'owner']);
  assert.deepEqual(Object.keys(edge.owner).sort(), ['close', 'issuePairingCode', 'revokeSessions']);
  const first = edge.owner.issuePairingCode();
  assert.deepEqual(Object.keys(first).sort(), ['code', 'validForMs']);
  assert.match(first.code, SECRET_PATTERN);
  assert.equal(first.validForMs, 300_000);
  assert.notEqual(edge.owner.issuePairingCode().code, first.code);
  edge.owner.revokeSessions();
  edge.owner.close();
  edge.owner.close();
  edge.owner.revokeSessions();
  assert.throws(() => edge.owner.issuePairingCode(), serviceError('SERVICE_CLOSED'));
});

test('plain HTTP is refused before clock reads, body reads or session creation', async (t) => {
  const clock = syntheticClock();
  const service = createChatHttpService({ publicOrigin: 'https://localhost:8443', sender: SENDER, channel: CHANNEL,
    clock: clock.clock });
  const server = createPlainServer(service.handler);
  const port = await listen(server);
  t.after(async () => { service.owner.close(); await closeServer(server); });
  const get = await (await open(port, requestHead('GET', '/api/session', [['Host', 'localhost:8443']]), true)).reply;
  assertError(get, 403, 'ROUTE_DENIED');
  const started = performance.now();
  const post = await (await open(port, requestHead('POST', '/api/inbox', [['Host', 'localhost:8443'],
    ['Origin', 'https://localhost:8443'], ['Content-Type', 'application/json'], ['Content-Length', '30000']]), true)).reply;
  assertError(post, 403, 'ROUTE_DENIED');
  assert.ok(performance.now() - started < 4_000);
  assert.deepEqual(clock.calls, { monotonic: 0, wall: 0 });
});

test('honest anonymous, pairing, inbox, receipt and logout flow', async (t) => {
  const fx = await fixture(t);
  const first = await getSession(fx);
  assert.equal(first.reply.status, 200);
  assertWire(first.reply);
  const anon = body(first.reply);
  assert.deepEqual(Object.keys(anon), ['version', 'serverEpoch', 'state', 'csrfToken']);
  assert.equal(anon.version, 1);
  assert.equal(anon.state, 'anonymous');
  assert.match(String(anon.serverEpoch), UUID_PATTERN);
  assert.match(String(anon.csrfToken), SECRET_PATTERN);
  assert.equal(first.reply.headers.get('set-cookie')?.length, 1);
  assert.match(header(first.reply, 'set-cookie') ?? '',
    /^__Host-galatea_session=[A-Za-z0-9_-]{43}; HttpOnly; Secure; SameSite=Strict; Path=\/$/);
  assert.ok(first.creds);
  assert.notEqual(first.creds.cookie, first.creds.csrf);
  const epoch = String(anon.serverEpoch);

  const again = await getSession(fx, first.creds);
  assert.equal(header(again.reply, 'set-cookie'), undefined);
  assert.deepEqual(again.reply.body, anon);
  assertError(await submit(fx, first.creds, letter(epoch)), 401, 'UNAUTHENTICATED', epoch);
  assertError(await receipt(fx, first.creds, randomUUID(), epoch), 401, 'UNAUTHENTICATED', epoch);

  const { code } = fx.service.owner.issuePairingCode();
  const paired = await pair(fx, first.creds, code);
  assert.equal(paired.reply.status, 200);
  assertWire(paired.reply);
  assert.ok(paired.creds);
  assert.deepEqual(Object.keys(body(paired.reply)), ['version', 'serverEpoch', 'state', 'csrfToken', 'sender', 'channel']);
  assert.deepEqual(paired.reply.body, { version: 1, serverEpoch: epoch, state: 'authenticated',
    csrfToken: paired.creds.csrf, sender: SENDER, channel: CHANNEL });
  assert.notEqual(paired.creds.cookie, first.creds.cookie);
  assert.notEqual(paired.creds.csrf, first.creds.csrf);
  assert.ok(!paired.reply.raw.includes(code));
  const stale = await getSession(fx, first.creds);
  assert.equal(body(stale.reply).state, 'anonymous');
  assert.notEqual(stale.creds?.cookie, first.creds.cookie);

  const id = randomUUID();
  const text = '  晚上好，这是一封合成的信。\n第二行 ✉️ ';
  const accepted = await submit(fx, paired.creds, letter(epoch, id, text));
  assert.equal(accepted.status, 202);
  assertWire(accepted);
  const ack = body(accepted);
  assert.deepEqual(Object.keys(ack), ['version', 'serverEpoch', 'clientMessageId', 'kind', 'messageId', 'acceptedAt']);
  assert.equal(ack.version, 1);
  assert.equal(ack.serverEpoch, epoch);
  assert.equal(ack.clientMessageId, id);
  assert.equal(ack.kind, 'ACCEPTED_VOLATILE');
  assert.match(String(ack.messageId), UUID_PATTERN);
  assert.notEqual(ack.messageId, id);
  assert.equal(ack.acceptedAt, fx.clock.wall);
  assert.ok(!accepted.raw.includes('晚上好'));
  const query = await receipt(fx, paired.creds, id, epoch);
  assert.equal(query.status, 200);
  assertWire(query);
  assert.deepEqual(query.body, ack);
  assert.ok(!query.raw.includes('晚上好'));

  const out = await logout(fx, paired.creds);
  assert.equal(out.reply.status, 200);
  assert.ok(out.creds);
  assert.deepEqual(Object.keys(body(out.reply)), ['version', 'serverEpoch', 'state', 'csrfToken']);
  assert.equal(body(out.reply).state, 'anonymous');
  assert.notEqual(out.creds.cookie, paired.creds.cookie);
  assert.notEqual(out.creds.csrf, paired.creds.csrf);
  assertError(await receipt(fx, paired.creds, id, epoch), 401, 'UNAUTHENTICATED', epoch);
  assertError(await submit(fx, paired.creds, letter(epoch)), 401, 'UNAUTHENTICATED', epoch);
  const back = await pair(fx, out.creds, fx.service.owner.issuePairingCode().code);
  assert.ok(back.creds);
  assert.deepEqual((await receipt(fx, back.creds, id, epoch)).body, ack);
});

test('pairing codes are explicit, single-use, replaceable and expiring', async (t) => {
  const fx = await fixture(t);
  const a = await anonymous(fx);
  const b = await anonymous(fx);
  assertError((await pair(fx, a, 'A'.repeat(43))).reply, 401, 'PAIRING_DENIED');
  const first = fx.service.owner.issuePairingCode().code;
  const wrong = `${first.slice(0, 42)}${first.endsWith('A') ? 'B' : 'A'}`;
  const denied = await pair(fx, a, wrong);
  assertError(denied.reply, 401, 'PAIRING_DENIED');
  assert.ok(!denied.reply.raw.includes(wrong));
  const second = fx.service.owner.issuePairingCode().code;
  assertError((await pair(fx, a, first)).reply, 401, 'PAIRING_DENIED');
  const winner = await pair(fx, a, second);
  assert.equal(winner.reply.status, 200);
  assert.ok(winner.creds);
  assertError((await pair(fx, b, second)).reply, 401, 'PAIRING_DENIED');
  const third = fx.service.owner.issuePairingCode().code;
  assertError((await pair(fx, winner.creds, third)).reply, 409, 'ALREADY_AUTHENTICATED');
  assert.equal((await pair(fx, b, third)).reply.status, 200);

  const c = await anonymous(fx);
  const fourth = fx.service.owner.issuePairingCode().code;
  fx.clock.mono += CHAT_HTTP_LIMITS.pairingTtlMs - 1;
  assert.equal((await pair(fx, c, fourth)).reply.status, 200);
  const fifth = fx.service.owner.issuePairingCode().code;
  fx.clock.mono += CHAT_HTTP_LIMITS.pairingTtlMs;
  assertError((await pair(fx, await anonymous(fx), fifth)).reply, 401, 'PAIRING_DENIED');
  const sixth = fx.service.owner.issuePairingCode().code;
  fx.service.owner.revokeSessions();
  assertError((await pair(fx, await anonymous(fx), sixth)).reply, 401, 'PAIRING_DENIED');
});

test('the same identity reconciles across fresh sessions; conflicts and stale epochs are refused', async (t) => {
  const fx = await fixture(t);
  const one = await authenticated(fx);
  const id = randomUUID();
  const original = letter(one.epoch, id, '同一封信');
  const first = await submit(fx, one.creds, original);
  assert.equal(first.status, 202);
  fx.clock.wall += 60_000;
  const two = await authenticated(fx);
  assert.notEqual(two.creds.cookie, one.creds.cookie);
  const duplicate = await submit(fx, two.creds, original);
  assert.equal(duplicate.status, 200);
  assert.deepEqual(duplicate.body, first.body);
  assertError(await submit(fx, two.creds, letter(one.epoch, id, '同一封信 ')), 409, 'IDEMPOTENCY_CONFLICT', one.epoch);
  assert.deepEqual((await receipt(fx, one.creds, id, one.epoch)).body, first.body);
  const stale = randomUUID();
  assertError(await submit(fx, two.creds, letter(stale)), 409, 'EPOCH_CHANGED', one.epoch);
  const missing = randomUUID();
  const unknown = await receipt(fx, two.creds, missing, one.epoch);
  assert.equal(unknown.status, 200);
  assert.deepEqual(Object.keys(body(unknown)), ['version', 'serverEpoch', 'requestServerEpoch', 'clientMessageId', 'kind']);
  assert.deepEqual(unknown.body, { version: 1, serverEpoch: one.epoch, requestServerEpoch: one.epoch,
    clientMessageId: missing, kind: 'UNKNOWN' });
  assert.deepEqual((await receipt(fx, two.creds, id, stale)).body, { version: 1, serverEpoch: one.epoch,
    requestServerEpoch: stale, clientMessageId: id, kind: 'UNKNOWN' });
  const later = await submit(fx, two.creds, letter(one.epoch, missing, '查询之后的新信'));
  assert.equal(later.status, 202);
  assert.equal(body(later).acceptedAt, fx.clock.wall);
});

test('ACK loss after acceptance keeps the record for receipt reconciliation without a new acceptance', async (t) => {
  const fx = await fixture(t);
  const { creds, epoch } = await authenticated(fx);
  const id = randomUUID();
  const original = letter(epoch, id, '回执丢失时的信');
  fx.dropNextResponse();
  await assert.rejects(submit(fx, creds, original));
  const query = await receipt(fx, creds, id, epoch);
  assert.equal(query.status, 200);
  const ack = body(query);
  assert.equal(ack.kind, 'ACCEPTED_VOLATILE');
  assert.equal(ack.clientMessageId, id);
  assert.equal(ack.acceptedAt, fx.clock.wall);
  fx.clock.wall += 1_000;
  const replay = await submit(fx, creds, original);
  assert.equal(replay.status, 200);
  assert.deepEqual(replay.body, ack);
});

test('a new boot answers old-epoch receipts with UNKNOWN and refuses old credentials', async (t) => {
  const fx = await fixture(t);
  const before = await authenticated(fx);
  const id = randomUUID();
  assert.equal((await submit(fx, before.creds, letter(before.epoch, id))).status, 202);
  fx.reboot();
  const after = await authenticated(fx);
  assert.notEqual(after.epoch, before.epoch);
  assert.deepEqual((await receipt(fx, after.creds, id, before.epoch)).body, { version: 1, serverEpoch: after.epoch,
    requestServerEpoch: before.epoch, clientMessageId: id, kind: 'UNKNOWN' });
  assertError(await submit(fx, after.creds, letter(before.epoch, id)), 409, 'EPOCH_CHANGED', after.epoch);
  assertError(await receipt(fx, before.creds, id, before.epoch), 401, 'UNAUTHENTICATED', after.epoch);
});

test('at most 64 live sessions with absolute TTLs that GET never extends', async (t) => {
  const fx = await fixture(t);
  const live: Creds[] = [];
  for (let index = 0; index < CHAT_HTTP_LIMITS.sessions; index++) live.push(await anonymous(fx));
  assertError((await getSession(fx)).reply, 429, 'CAPACITY');
  fx.clock.mono += CHAT_HTTP_LIMITS.anonymousTtlMs - 1;
  const still = await getSession(fx, live[0]!);
  assert.equal(still.reply.status, 200);
  assert.equal(header(still.reply, 'set-cookie'), undefined);
  assertError((await getSession(fx)).reply, 429, 'CAPACITY');
  fx.clock.mono += 1;
  const renewed = await getSession(fx, live[0]!);
  assert.equal(renewed.reply.status, 200);
  assert.notEqual(renewed.creds?.cookie, live[0]!.cookie);
  assertError(await postJson(fx, '/api/logout', live[1]!, '{"version":1}'), 401, 'UNAUTHENTICATED');
  const { creds, epoch } = await authenticated(fx);
  fx.clock.wall -= 86_400_000;
  fx.clock.mono += CHAT_HTTP_LIMITS.authenticatedTtlMs - 1;
  assert.equal((await receipt(fx, creds, randomUUID(), epoch)).status, 200);
  fx.clock.mono += 1;
  assertError(await receipt(fx, creds, randomUUID(), epoch), 401, 'UNAUTHENTICATED', epoch);
});

test('the mailbox retains at most 64 operations, reconciles duplicates at capacity and never refunds', async (t) => {
  const fx = await fixture(t);
  const { creds, epoch } = await authenticated(fx);
  const ids: string[] = [];
  let firstAck: unknown = null;
  for (let index = 0; index < CHAT_HTTP_LIMITS.mailboxOperations; index++) {
    const id = randomUUID();
    ids.push(id);
    const reply = await submit(fx, creds, letter(epoch, id, `第${index}封`));
    assert.equal(reply.status, 202, reply.raw);
    if (index === 0) firstAck = reply.body;
  }
  assertError(await submit(fx, creds, letter(epoch, randomUUID(), '多出的一封')), 429, 'CAPACITY', epoch);
  const duplicate = await submit(fx, creds, letter(epoch, ids[0]!, '第0封'));
  assert.equal(duplicate.status, 200);
  assert.deepEqual(duplicate.body, firstAck);
  assertError(await submit(fx, creds, letter(epoch, ids[0]!, '改写')), 409, 'IDEMPOTENCY_CONFLICT', epoch);
  assert.equal((await logout(fx, creds)).reply.status, 200);
  fx.service.owner.revokeSessions();
  const again = await authenticated(fx);
  assert.deepEqual((await receipt(fx, again.creds, ids[0]!, epoch)).body, firstAck);
  assertError(await submit(fx, again.creds, letter(epoch, randomUUID(), '撤销后仍不退还容量')), 429, 'CAPACITY', epoch);
});

test('mailbox retention is bounded by 1 MiB of serialized records including escaping', async (t) => {
  const fx = await fixture(t);
  const { creds, epoch } = await authenticated(fx);
  const text = '\u0001'.repeat(CHAT_HTTP_LIMITS.textUnits); // 24576 bytes once JSON-escaped
  let accepted = 0;
  let firstId = '';
  let refused: Reply | null = null;
  for (let index = 0; index < CHAT_HTTP_LIMITS.mailboxOperations && refused === null; index++) {
    const id = randomUUID();
    const reply = await submit(fx, creds, letter(epoch, id, text));
    if (reply.status === 202) { accepted += 1; if (firstId === '') firstId = id; } else refused = reply;
  }
  assert.ok(refused);
  assertError(refused, 429, 'CAPACITY', epoch);
  // Each record is >= 24576 and <= 24576 + 512 serialized bytes, so the byte bound binds before 64 operations.
  assert.ok(accepted >= 41 && accepted <= 42, String(accepted));
  assert.equal((await submit(fx, creds, letter(epoch, firstId, text))).status, 200);
});

test('at most 16 body reads run concurrently and every exit releases its slot', async (t) => {
  const fx = await fixture(t);
  const anon = await anonymous(fx);
  const payload = JSON.stringify({ version: 1, pairingCode: 'synthetic-not-the-code' });
  const headersOnly = (): Promise<Reply> =>
    exchange(fx, 'POST', '/api/session', postHeaders(fx, anon, Buffer.byteLength(payload)));
  const slow: Slow[] = [];
  for (let index = 0; index < CHAT_HTTP_LIMITS.bodyReaders; index++) slow.push(await slowPost(fx, '/api/session', anon, payload));
  assertError(await headersOnly(), 429, 'CAPACITY');
  const victim = slow.pop()!;
  victim.abort();
  await victim.serverClosed;
  await assert.rejects(victim.reply);
  slow.push(await slowPost(fx, '/api/session', anon, payload));
  assertError(await headersOnly(), 429, 'CAPACITY');
  for (const request of slow) request.finish();
  for (const request of slow) assertError(await request.reply, 401, 'PAIRING_DENIED');
  assertError((await pair(fx, anon, 'synthetic-not-the-code')).reply, 401, 'PAIRING_DENIED');
});

test('bodies are framed, bounded, strictly decoded and closed-shape', async (t) => {
  const fx = await fixture(t);
  const { creds, epoch } = await authenticated(fx);
  const base = letter(epoch, randomUUID(), 'x'.repeat(100));
  const exact = base + ' '.repeat(CHAT_HTTP_LIMITS.bodyBytes - Buffer.byteLength(base));
  assert.equal(Buffer.byteLength(exact), 32_768);
  assert.equal((await submit(fx, creds, exact)).status, 202);
  assertError(await exchange(fx, 'POST', '/api/inbox', postHeaders(fx, creds, 32_769)), 400, 'INVALID_REQUEST', epoch);
  assertError(await exchange(fx, 'POST', '/api/inbox', postHeaders(fx, creds, 0)), 400, 'INVALID_REQUEST', epoch);
  const chunked: Pair[] = [...replaceHeader(postHeaders(fx, creds, 0), 'Content-Length'), ['Transfer-Encoding', 'chunked']];
  const small = letter(epoch, randomUUID(), 'chunked letter');
  const streamed = await exchange(fx, 'POST', '/api/inbox', chunked,
    `${Buffer.byteLength(small).toString(16)}\r\n${small}\r\n0\r\n\r\n`);
  assert.equal(streamed.status, 202);
  const flood = Buffer.concat([Buffer.from('8000\r\n'), Buffer.alloc(32_768, 0x20), Buffer.from('\r\n1\r\n \r\n')]);
  assertError(await exchange(fx, 'POST', '/api/inbox', chunked, flood), 400, 'INVALID_REQUEST', epoch);
  assert.equal((await submit(fx, creds, letter(epoch, randomUUID(), '信'.repeat(CHAT_HTTP_LIMITS.textUnits)))).status, 202);
  const id = (): string => randomUUID();
  const malformed: Array<string | Buffer> = [
    letter(epoch, id(), '信'.repeat(CHAT_HTTP_LIMITS.textUnits + 1)), letter(epoch, id(), ''),
    letter(epoch, id(), ' \n\t　 '), letter(epoch, id(), 'a\ud800b'),
    JSON.stringify({ version: 1, serverEpoch: epoch, clientMessageId: id(), text: 'x', role: 'system' }),
    JSON.stringify({ version: 1, serverEpoch: epoch, clientMessageId: id(), text: 'x', sender: SENDER }),
    JSON.stringify({ version: 2, serverEpoch: epoch, clientMessageId: id(), text: 'x' }),
    JSON.stringify({ version: '1', serverEpoch: epoch, clientMessageId: id(), text: 'x' }),
    JSON.stringify({ version: 1, serverEpoch: epoch.toUpperCase(), clientMessageId: id(), text: 'x' }),
    JSON.stringify({ version: 1, serverEpoch: epoch, clientMessageId: id().toUpperCase(), text: 'x' }),
    JSON.stringify({ version: 1, serverEpoch: epoch, clientMessageId: 'letter-1', text: 'x' }),
    JSON.stringify({ version: 1, serverEpoch: epoch, text: 'x' }),
    JSON.stringify({ version: 1, serverEpoch: epoch, clientMessageId: id(), text: 7 }),
    `{"__proto__":{"admin":true},"version":1,"serverEpoch":"${epoch}","clientMessageId":"${id()}","text":"x"}`,
    JSON.stringify([1]), 'null', '{"version":1,', `﻿${letter(epoch, id())}`,
    Buffer.concat([Buffer.from(`{"version":1,"serverEpoch":"${epoch}","clientMessageId":"${id()}","text":"`),
      Buffer.from([0xc3, 0x28]), Buffer.from('"}')]),
  ];
  for (const bad of malformed) assertError(await submit(fx, creds, bad), 400, 'INVALID_REQUEST', epoch);
  for (const type of ['text/plain', 'application/x-www-form-urlencoded', 'application/json; charset=latin1', 'application/jsonx'])
    assertError(await postJson(fx, '/api/inbox', creds, letter(epoch, id()), (h) => replaceHeader(h, 'Content-Type', type)),
      400, 'INVALID_REQUEST', epoch);
  assertError(await postJson(fx, '/api/inbox', creds, letter(epoch, id()), (h) => [...h, ['Content-Encoding', 'gzip']]),
    400, 'INVALID_REQUEST', epoch);
  const relaxedType = await postJson(fx, '/api/inbox', creds, letter(epoch, id()),
    (h) => replaceHeader(h, 'Content-Type', 'Application/JSON; charset=UTF-8'));
  assert.equal(relaxedType.status, 202);
  const anon = await anonymous(fx);
  for (const pairingCode of ['', 'x'.repeat(129), 7, null])
    assertError((await pair(fx, anon, pairingCode)).reply, 400, 'INVALID_REQUEST', epoch);
  assertError((await pair(fx, anon, 'x'.repeat(128))).reply, 401, 'PAIRING_DENIED', epoch);
  assertError(await postJson(fx, '/api/session', anon, JSON.stringify({ version: 1, pairingCode: 'x', extra: true })),
    400, 'INVALID_REQUEST', epoch);
  for (const bad of ['{"version":1,"all":true}', '{"version":2}', '{}', ''])
    assertError(await postJson(fx, '/api/logout', creds, bad), 400, 'INVALID_REQUEST', epoch);
});

test('ambiguous security headers, foreign origins/hosts and stray cookies confer nothing', async (t) => {
  const fx = await fixture(t);
  const { creds, epoch } = await authenticated(fx);
  const target = `${CHAT_SESSION_COOKIE}=${creds.cookie}`;
  const cases: Array<[string, (headers: Pair[]) => Pair[], number, string]> = [
    ['missing Origin', (h) => replaceHeader(h, 'Origin'), 403, 'CSRF_DENIED'],
    ['foreign Origin', (h) => replaceHeader(h, 'Origin', 'https://attacker.example'), 403, 'CSRF_DENIED'],
    ['null Origin', (h) => replaceHeader(h, 'Origin', 'null'), 403, 'CSRF_DENIED'],
    ['non-exact Origin', (h) => replaceHeader(h, 'Origin', `${fx.origin}/`), 403, 'CSRF_DENIED'],
    ['duplicate Origin', (h) => replaceHeader(h, 'Origin', fx.origin, fx.origin), 400, 'INVALID_REQUEST'],
    ['foreign Host', (h) => replaceHeader(h, 'Host', 'attacker.example'), 403, 'ROUTE_DENIED'],
    ['forwarded Host claims', (h) => [...replaceHeader(h, 'Host', 'attacker.example'), ['X-Forwarded-Host', fx.host],
      ['X-Forwarded-Proto', 'https']], 403, 'ROUTE_DENIED'],
    ['duplicate Host', (h) => replaceHeader(h, 'Host', fx.host, fx.host), 400, 'INVALID_REQUEST'],
    ['duplicate Cookie headers', (h) => replaceHeader(h, 'Cookie', target, target), 400, 'INVALID_REQUEST'],
    ['duplicate target cookie', (h) => replaceHeader(h, 'Cookie', `${target}; ${target}`), 400, 'INVALID_REQUEST'],
    ['malformed target cookie', (h) => replaceHeader(h, 'Cookie', `${CHAT_SESSION_COOKIE}=short`), 400, 'INVALID_REQUEST'],
    ['unrelated cookies only', (h) => replaceHeader(h, 'Cookie',
      `galatea_session=${creds.cookie}; __host-galatea_session=${creds.cookie}`), 401, 'UNAUTHENTICATED'],
    ['CSRF value as cookie', (h) => replaceHeader(h, 'Cookie', `${CHAT_SESSION_COOKIE}=${creds.csrf}`), 401, 'UNAUTHENTICATED'],
    ['missing CSRF', (h) => replaceHeader(h, 'X-CSRF-Token'), 403, 'CSRF_DENIED'],
    ['cookie value as CSRF', (h) => replaceHeader(h, 'X-CSRF-Token', creds.cookie), 403, 'CSRF_DENIED'],
    ['duplicate CSRF', (h) => replaceHeader(h, 'X-CSRF-Token', creds.csrf, creds.csrf), 400, 'INVALID_REQUEST'],
  ];
  const ids: string[] = [];
  for (const [label, mutate, status, code] of cases) {
    const id = randomUUID();
    ids.push(id);
    const reply = await postJson(fx, '/api/inbox', creds, letter(epoch, id), mutate);
    assert.equal(reply.status, status, label);
    assertError(reply, status, code, epoch);
  }
  for (const id of ids) assert.equal(kind(await receipt(fx, creds, id, epoch)), 'UNKNOWN');
  const read = (extra: Pair[]): Promise<Reply> => exchange(fx, 'GET', '/api/session', [['Host', fx.host], ...extra]);
  assertError(await read([['Origin', 'https://attacker.example'], cookieHeader(creds)]), 403, 'CSRF_DENIED', epoch);
  const sameOrigin = await read([['Origin', fx.origin], cookieHeader(creds)]);
  assert.equal(sameOrigin.status, 200);
  assert.equal(body(sameOrigin).state, 'authenticated');
  assertError(await read([['Cookie', `${target}; ${target}`]]), 400, 'INVALID_REQUEST', epoch);
  assertError(await read([['Cookie', `${CHAT_SESSION_COOKIE}=not-a-session`]]), 400, 'INVALID_REQUEST', epoch);
  assertError(await read([['Host', fx.host]]), 400, 'INVALID_REQUEST', epoch);
});

test('unknown routes, methods and unexpected queries receive closed denials', async (t) => {
  const fx = await fixture(t);
  const { creds, epoch } = await authenticated(fx);
  const id = randomUUID();
  const base: Pair[] = [['Host', fx.host], cookieHeader(creds)];
  const denied: Array<[string, string]> = [['GET', '/'], ['GET', '/index.html'], ['GET', '/api'], ['GET', '/api/session/'],
    ['GET', '/API/session'], ['GET', '/api/%73ession'], ['GET', '/api/inbox'], ['GET', '/api/logout'],
    ['PUT', '/api/session'], ['DELETE', '/api/session'], ['OPTIONS', '/api/inbox'], ['PATCH', '/api/inbox'],
    ['GET', '/../package.json'], ['GET', '/src/chat-http-service.ts'], ['GET', `/api/inbox/receipts/${id}/extra`],
    ['POST', `/api/inbox/receipts/${id}?serverEpoch=${epoch}`], ['GET', `https://${fx.host}/api/session`]];
  for (const [method, path] of denied) assertError(await exchange(fx, method, path, base), 403, 'ROUTE_DENIED', epoch);
  const malformed = ['/api/session?x=1', '/api/session?', `/api/inbox/receipts/${id}`, `/api/inbox/receipts/${id}?`,
    `/api/inbox/receipts/${id}?serverEpoch=${epoch}&serverEpoch=${epoch}`, `/api/inbox/receipts/${id}?serverEpoch=${epoch}&x=1`,
    `/api/inbox/receipts/${id}?x=1&serverEpoch=${epoch}`, `/api/inbox/receipts/${id}?serverepoch=${epoch}`,
    `/api/inbox/receipts/${id}?serverEpoch=${epoch.toUpperCase()}`, `/api/inbox/receipts/${id.toUpperCase()}?serverEpoch=${epoch}`,
    `/api/inbox/receipts/not-a-uuid?serverEpoch=${epoch}`, `/api/inbox/receipts/${id}?serverEpoch=${epoch}%00`];
  for (const path of malformed) assertError(await exchange(fx, 'GET', path, base), 400, 'INVALID_REQUEST', epoch);
  assertError(await exchange(fx, 'GET', '/api/session', [...base, ['Content-Length', '5']], 'hello'), 400, 'INVALID_REQUEST', epoch);
  const queried = randomUUID();
  assertError(await postJson(fx, '/api/inbox?debug=1', creds, letter(epoch, queried)), 400, 'INVALID_REQUEST', epoch);
  assert.equal(kind(await receipt(fx, creds, queried, epoch)), 'UNKNOWN');
});

test('a slow inbox body spanning abort, logout, revoke, expiry or close is never accepted', async (t) => {
  for (const action of ['abort', 'logout', 'revoke', 'expire', 'close'] as const) {
    const fx = await fixture(t);
    const { creds, epoch } = await authenticated(fx);
    const id = randomUUID();
    const slow = await slowPost(fx, '/api/inbox', creds, letter(epoch, id, `慢速正文 ${action}`));
    if (action === 'abort') {
      slow.abort();
      await slow.serverClosed;
      await assert.rejects(slow.reply);
    } else {
      if (action === 'logout') {
        const out = await logout(fx, creds);
        assert.equal(out.reply.status, 200);
        assert.equal(body(out.reply).state, 'anonymous');
      } else if (action === 'revoke') fx.service.owner.revokeSessions();
      else if (action === 'expire') fx.clock.mono += CHAT_HTTP_LIMITS.authenticatedTtlMs;
      else fx.service.owner.close();
      slow.finish();
      if (action === 'close') {
        assertError(await slow.reply, 503, 'UNAVAILABLE', epoch);
        assertError((await getSession(fx)).reply, 503, 'UNAVAILABLE', epoch);
        continue;
      }
      assertError(await slow.reply, 401, 'UNAUTHENTICATED', epoch);
    }
    const viewer = action === 'abort' ? creds : (await authenticated(fx)).creds;
    assert.equal(kind(await receipt(fx, viewer, id, epoch)), 'UNKNOWN', action);
  }
});

test('pair races consume one code once; replacement or revoke during a body wait denies', async (t) => {
  const fx = await fixture(t);
  const a = await anonymous(fx);
  const b = await anonymous(fx);
  const code = fx.service.owner.issuePairingCode().code;
  const slowA = await slowPost(fx, '/api/session', a, JSON.stringify({ version: 1, pairingCode: code }));
  assert.equal((await pair(fx, b, code)).reply.status, 200);
  slowA.finish();
  assertError(await slowA.reply, 401, 'PAIRING_DENIED');
  assert.equal(body((await getSession(fx, a)).reply).state, 'anonymous');

  const c = await anonymous(fx);
  const replaced = fx.service.owner.issuePairingCode().code;
  const slowC = await slowPost(fx, '/api/session', c, JSON.stringify({ version: 1, pairingCode: replaced }));
  const replacement = fx.service.owner.issuePairingCode().code;
  slowC.finish();
  assertError(await slowC.reply, 401, 'PAIRING_DENIED');
  assert.equal((await pair(fx, c, replacement)).reply.status, 200);

  const d = await anonymous(fx);
  const pending = fx.service.owner.issuePairingCode().code;
  const slowD = await slowPost(fx, '/api/session', d, JSON.stringify({ version: 1, pairingCode: pending }));
  fx.service.owner.revokeSessions();
  slowD.finish();
  assertError(await slowD.reply, 401, 'UNAUTHENTICATED');
  assertError((await pair(fx, await anonymous(fx), pending)).reply, 401, 'PAIRING_DENIED');
});

test('invalid, backward and reentrant clocks fence authority and fail closed', async (t) => {
  const backward = await fixture(t);
  assert.equal((await getSession(backward)).reply.status, 200);
  backward.clock.mono -= 1;
  assertError((await getSession(backward)).reply, 503, 'UNAVAILABLE');
  backward.clock.mono += 60_000;
  assertError((await getSession(backward)).reply, 503, 'UNAVAILABLE');
  assert.throws(() => backward.service.owner.issuePairingCode(), serviceError('CLOCK_FAILED'));

  const readings: Array<() => number> = [() => Number.NaN, () => Number.POSITIVE_INFINITY, () => -1,
    () => { throw new Error('synthetic clock fault'); }];
  for (const reading of readings) {
    const fx = await fixture(t);
    fx.clock.nextMonotonic = reading;
    assert.throws(() => fx.service.owner.issuePairingCode(), serviceError('CLOCK_FAILED'));
    assertError((await getSession(fx)).reply, 503, 'UNAVAILABLE');
  }

  const issuing = await fixture(t);
  issuing.clock.nextMonotonic = () => { issuing.service.owner.revokeSessions(); return issuing.clock.mono; };
  assert.throws(() => issuing.service.owner.issuePairingCode(), serviceError('ISSUE_FENCED'));
  assert.equal((await pair(issuing, await anonymous(issuing), issuing.service.owner.issuePairingCode().code)).reply.status, 200);

  const closing = await fixture(t);
  closing.clock.nextMonotonic = () => { closing.service.owner.close(); return closing.clock.mono; };
  assertError((await getSession(closing)).reply, 503, 'UNAVAILABLE');
  assert.throws(() => closing.service.owner.issuePairingCode(), serviceError('SERVICE_CLOSED'));

  const revoking = await fixture(t);
  const r = await authenticated(revoking);
  const revokedId = randomUUID();
  const slowRevoked = await slowPost(revoking, '/api/inbox', r.creds, letter(r.epoch, revokedId));
  revoking.clock.nextMonotonic = () => { revoking.service.owner.revokeSessions(); return revoking.clock.mono; };
  slowRevoked.finish();
  assertError(await slowRevoked.reply, 401, 'UNAUTHENTICATED', r.epoch);
  assert.equal(kind(await receipt(revoking, (await authenticated(revoking)).creds, revokedId, r.epoch)), 'UNKNOWN');

  const wallClosing = await fixture(t);
  const w = await authenticated(wallClosing);
  const slowClosed = await slowPost(wallClosing, '/api/inbox', w.creds, letter(w.epoch));
  wallClosing.clock.nextWall = () => { wallClosing.service.owner.close(); return wallClosing.clock.wall; };
  slowClosed.finish();
  assertError(await slowClosed.reply, 503, 'UNAVAILABLE', w.epoch);

  const badWall = await fixture(t);
  const bw = await authenticated(badWall);
  for (const reading of [1.5, -1, Number.NaN, 2 ** 53]) {
    const id = randomUUID();
    badWall.clock.nextWall = () => reading;
    assertError(await submit(badWall, bw.creds, letter(bw.epoch, id)), 503, 'UNAVAILABLE', bw.epoch);
    assert.equal(kind(await receipt(badWall, bw.creds, id, bw.epoch)), 'UNKNOWN');
    assert.equal((await submit(badWall, bw.creds, letter(bw.epoch, id))).status, 202);
  }
});

test('a stalled body is refused at the fixed 5-second deadline and releases its slot', { timeout: 30_000 }, async (t) => {
  const fx = await fixture(t);
  const anon = await anonymous(fx);
  const started = performance.now();
  const slow = await slowPost(fx, '/api/session', anon, JSON.stringify({ version: 1, pairingCode: 'stalled' }));
  assertError(await slow.reply, 400, 'INVALID_REQUEST');
  const elapsed = performance.now() - started;
  assert.ok(elapsed >= 4_900 && elapsed < 15_000, String(elapsed));
  await slow.serverClosed;
  assertError((await pair(fx, anon, 'after-deadline')).reply, 401, 'PAIRING_DENIED');
});
