import assert from 'node:assert/strict';
import { X509Certificate } from 'node:crypto';
import { readFileSync } from 'node:fs';
import { createServer, request as httpsRequest } from 'node:https';
import type { ClientRequest, IncomingMessage, OutgoingHttpHeaders, ServerResponse } from 'node:http';
import type { AddressInfo } from 'node:net';
import type { Duplex } from 'node:stream';
import { TLSSocket } from 'node:tls';
import type { KeySet } from '../../src/anchored-codec.ts';
import { createAnchoredPublishedMemoryLiveDeliveryHost } from '../../src/anchored-published-memory-live-choice-host.ts';
import { createChatHttpService } from '../../src/chat-http-service.ts';
import type { ChatHttpService } from '../../src/chat-http-service.ts';
import type { LivePhase, LivePort, LiveOfferResult, LocalDeliveryResult } from '../../src/chat-live-transport.ts';
import type { SourceRef } from '../../src/contracts.ts';
import type { WorkingStateSelection } from '../../src/private-working-state.ts';
import { harness, emptySlots, WHO, deferred, tick } from './anchored-live-choice-durable-child.ts';
import type { Harness, HostConfig, Worker } from './anchored-live-choice-durable-child.ts';

// Independently authored against base 4bd2b4c and contract C114C66F, not new author code.
// Only synthetic TLS loopback traffic. No browser identity or real-model acceptance is claimed.
import { makeTestLeaf } from './ephemeral-tls.ts';
const loopbackLeaf = makeTestLeaf('localhost');
const CERT = loopbackLeaf.certificate, KEY = loopbackLeaf.key;
const FINGERPRINT = loopbackLeaf.fingerprint;
export const PUBLIC_TEXT = 'SYNTHETIC_PUBLIC_DELIVERY_ONLY 🌱\n' + 'A bounded public expression. '.repeat(10);
export const UUID = /^[0-9a-f]{8}-(?:[0-9a-f]{4}-){3}[0-9a-f]{12}$/;
export type Json = Record<string, unknown>;
export type DeliveryHost = ReturnType<typeof createAnchoredPublishedMemoryLiveDeliveryHost>;
export type DeliveryConfig = Omit<HostConfig, 'route'> & { route: Omit<HostConfig['route'], 'express'> & { express: true } };
export type Session = { cookie: string; csrf: string; epoch: string };
type Reply = { status: number; body: Json | null; headers: IncomingMessage['headers'] };
export type WireHooks = {
  phase?: (phase: LivePhase) => void;
  offer?: (value: { operationId: string; text: string }, native: () => LiveOfferResult) => unknown;
  receipt?: (deliveryId: string, native: () => LocalDeliveryResult | null) => unknown;
  publicWrite?: (native: () => boolean) => boolean;
};
export async function until(predicate: () => boolean, label = 'SYNTHETIC_BOUNDARY_NOT_OBSERVED'): Promise<void> {
  const stop = performance.now() + 5000;
  while (!predicate()) { assert(performance.now() < stop, label); await tick(); }
}
export async function settled(host: DeliveryHost): Promise<void> {
  await until(() => !host.snapshot().actualPending, 'ORIGINAL_RAW_NOT_SETTLED');
}
export function ack(frame: Json): Json {
  return { version: 1, serverEpoch: frame.serverEpoch, roomEpoch: frame.roomEpoch,
    streamId: frame.streamId, operationId: frame.operationId, ackNonce: frame.ackNonce };
}

export async function wireFixture(f: Harness = harness(), worker: Worker = f.worker()) {
  assert.equal(new X509Certificate(CERT).fingerprint256, FINGERPRINT);
  const hooks: WireHooks = {}, sockets = new Set<Duplex>(), requests = new Set<ClientRequest>();
  const trace: { method: string; path: string; verified: boolean }[] = [];
  const counters = { offers: 0, receiptReads: 0, publicWrites: 0, arrivals: 0 };
  const offers: { operationId: string; text: string }[] = [], atWrite: unknown[] = [];
  const hosts: DeliveryHost[] = [];
  const server = createServer({ cert: CERT, key: KEY });
  let active: ChatHttpService | undefined, originalPort: LivePort | undefined, activeRequest: string | null = null;
  let closed = false;
  server.on('connection', socket => {
    sockets.add(socket); socket.once('close', () => sockets.delete(socket));
  });
  server.on('request', (req, res) => {
    counters.arrivals++;
    assert(req.socket instanceof TLSSocket && req.socket.encrypted);
    if (req.url?.startsWith('/api/live/events')) {
      const nativeWrite = res.write;
      res.write = ((...args: unknown[]) => {
        const chunk = args[0], text = typeof chunk === 'string' ? chunk : Buffer.isBuffer(chunk) ? chunk.toString('utf8') : '';
        const send = () => Reflect.apply(nativeWrite, res, args) as boolean;
        if (!text.includes('"kind":"PUBLIC_TEXT"')) return send();
        counters.publicWrites++;
        atWrite.push(activeRequest === null ? null : f.vault.requestReceipt(activeRequest));
        return hooks.publicWrite ? hooks.publicWrite(send) : send();
      }) as ServerResponse['write'];
    }
    assert(active); active.handler(req, res);
  });
  await new Promise<void>((resolve, reject) => {
    server.once('error', reject); server.listen(0, '127.0.0.1', resolve);
  });
  const portNumber = (server.address() as AddressInfo).port, origin = 'https://localhost:' + portNumber;
  active = createChatHttpService({ publicOrigin: origin,
    sender: { id: 'synthetic-sender', displayName: 'Synthetic sender' },
    channel: { id: 'synthetic-channel', displayName: 'Synthetic channel' }, clock: f.clock });
  const actual = active;
  const service: ChatHttpService = Object.freeze({ handler: actual.handler, owner: Object.freeze({
    ...actual.owner,
    bindLive(options: Parameters<typeof actual.owner.bindLive>[0]) {
      const port = actual.owner.bindLive({ ...options, readCurrent(binding, phase) {
        hooks.phase?.(phase); return options.readCurrent(binding, phase);
      } });
      originalPort = port;
      return Object.freeze({ ...port,
        offerPublicText(value: { operationId: string; text: string }): LiveOfferResult {
          counters.offers++; offers.push({ ...value });
          const native = () => port.offerPublicText(value);
          return (hooks.offer ? hooks.offer(value, native) : native()) as LiveOfferResult;
        },
        receipt(deliveryId: string): LocalDeliveryResult | null {
          counters.receiptReads++;
          const native = () => port.receipt(deliveryId);
          return (hooks.receipt ? hooks.receipt(deliveryId, native) : native()) as LocalDeliveryResult | null;
        },
      });
    },
  }) });
  const config = (refs: SourceRef[] = [], disclosure?: 'NONE' | 'BOUND_ROUTE'): DeliveryConfig => ({
    worker, run: f.store.beginRun(f.store.scope(f.scope.id)), identity: { ...WHO }, service,
    route: { lease: 'synthetic-live-delivery-route', senderId: 'synthetic-sender', channelId: 'synthetic-channel',
      decide: true, takeInput: true, express: true },
    contextGrant: { purpose: 'PUBLISHED_MEMORY_FOR_EXPLICIT_LIVE_CHOICE', refs: refs.map(ref => ({ ...ref })),
      read: true, choiceUse: true, ...(disclosure === undefined ? {} : { disclosure }) },
    timeoutMs: 1000, clock: () => { f.hooks.hostClock?.(); return f.time.mono; },
  });
  const mount = (value = config()): DeliveryHost => {
    const host = createAnchoredPublishedMemoryLiveDeliveryHost(value); hosts.push(host); return host;
  };
  function start(path: string, session?: Session, value?: unknown) {
    assert(path.startsWith('/api/') && !path.includes('://'));
    const method = value === undefined ? 'GET' : 'POST';
    const bytes = value === undefined ? Buffer.alloc(0) : Buffer.from(JSON.stringify(value));
    const headers: OutgoingHttpHeaders = { Host: new URL(origin).host,
      ...(session ? { Cookie: session.cookie, 'X-CSRF-Token': session.csrf } : {}),
      ...(method === 'POST' ? { Origin: origin, 'Content-Type': 'application/json', 'Content-Length': bytes.length } : {}) };
    const response = deferred<IncomingMessage>(), reply = deferred<Reply>();
    const frames: Json[] = [], errors: string[] = [], chunks: Buffer[] = [];
    let ended = false, pending = Buffer.alloc(0), total = 0;
    const entry = { method, path, verified: false }; trace.push(entry);
    const req = httpsRequest({ hostname: '127.0.0.1', port: portNumber, servername: 'localhost',
      path, method, headers, ca: CERT, rejectUnauthorized: true, agent: false }, res => {
      response.resolve(res);
      const isSse = String(res.headers['content-type']).startsWith('text/event-stream');
      res.on('data', (chunk: Buffer) => {
        total += chunk.length;
        if (total > 2 * 1024 * 1024) { errors.push('FIXTURE_BODY_LIMIT'); req.destroy(); return; }
        chunks.push(chunk);
        if (!isSse) return;
        pending = Buffer.concat([pending, chunk]);
        for (;;) {
          const mark = pending.indexOf('\n\n'); if (mark < 0) break;
          const block = pending.subarray(0, mark).toString('utf8'); pending = pending.subarray(mark + 2);
          if (block.startsWith(':')) continue;
          if (!block.startsWith('data: ') || block.includes('\r') || block.includes('\n')) {
            errors.push('FIXTURE_SSE_INVALID'); continue;
          }
          try { frames.push(JSON.parse(block.slice(6)) as Json); } catch { errors.push('FIXTURE_JSON_INVALID'); }
        }
      });
      res.once('end', () => {
        let body: Json | null = null;
        try { body = JSON.parse(Buffer.concat(chunks).toString('utf8')) as Json; } catch { /* SSE is not one JSON document. */ }
        reply.resolve({ status: res.statusCode ?? 0, body, headers: res.headers });
      });
      res.once('error', () => { /* Request/response close is observed below. */ });
      res.once('close', () => { ended = true; });
    });
    requests.add(req);
    req.once('socket', socket => {
      assert(socket instanceof TLSSocket);
      socket.once('secureConnect', () => {
        entry.verified = socket.authorized && socket.getPeerCertificate().fingerprint256 === FINGERPRINT;
      });
    });
    req.once('close', () => {
      requests.delete(req); ended = true; reply.resolve({ status: 0, body: null, headers: {} });
    });
    req.once('error', () => { /* A failed native request produces status zero, never an invented success. */ });
    req.setTimeout(10_000, () => req.destroy());
    req.end(bytes);
    return { req, response: response.promise, reply: reply.promise, frames, errors, get ended() { return ended; } };
  }
  const request = async (path: string, session?: Session, value?: unknown): Promise<Reply> => start(path, session, value).reply;
  async function login(): Promise<Session> {
    const extract = (value: Reply): Session => {
      assert(value.body); const cookie = value.headers['set-cookie']?.[0]; assert(cookie);
      assert.equal(typeof value.body.csrfToken, 'string'); assert.equal(typeof value.body.serverEpoch, 'string');
      return { cookie: cookie.split(';')[0]!, csrf: value.body.csrfToken as string, epoch: value.body.serverEpoch as string };
    };
    const anonymous = await request('/api/session'); assert.equal(anonymous.status, 200);
    const authenticated = await request('/api/session', extract(anonymous),
      { version: 1, pairingCode: actual.owner.issuePairingCode().code });
    assert.equal(authenticated.status, 200); assert.equal(authenticated.body?.state, 'authenticated');
    return extract(authenticated);
  }
  async function stream(session: Session) {
    const call = start('/api/live/events?serverEpoch=' + session.epoch, session);
    await until(() => call.frames.length > 0 || call.ended, 'SSE_READY_NOT_RECEIVED');
    assert(call.frames.length > 0, 'SSE_CLOSED_BEFORE_HEADERS');
    const res = await call.response;
    assert.equal(res.statusCode, 200); assert.deepEqual(call.errors, []);
    assert.equal(call.frames[0]?.kind, 'READY');
    return call;
  }
  async function enter(host: DeliveryHost, requestId = 'enter-before-public', selection = host.select(emptySlots())) {
    f.choose('ENTER');
    const result = await host.consider({ requestId, selection }); await settled(host);
    assert.deepEqual(result, { kind: 'DECIDED', cycleId: requestId, choice: 'ENTER', delivery: null });
  }
  async function express(host: DeliveryHost, requestId: string, selection: WorkingStateSelection = host.select(emptySlots())) {
    activeRequest = requestId; f.choose('PUBLIC_TEXT', PUBLIC_TEXT);
    const result = await host.consider({ requestId, selection }); await settled(host); return result;
  }
  async function nextText(call: Awaited<ReturnType<typeof stream>>, deliveryId: string): Promise<Json> {
    await until(() => call.frames.some(frame => frame.kind === 'PUBLIC_TEXT' && frame.operationId === deliveryId) || call.ended,
      'PUBLIC_TEXT_NOT_RECEIVED');
    assert.deepEqual(call.errors, []);
    const frame = call.frames.find(value => value.kind === 'PUBLIC_TEXT' && value.operationId === deliveryId); assert(frame);
    assert.equal(frame.text, PUBLIC_TEXT); assert.equal(typeof frame.ackNonce, 'string');
    return frame;
  }
  async function close(): Promise<void> {
    if (closed) return; closed = true;
    delete hooks.phase; delete hooks.offer; delete hooks.receipt; delete hooks.publicWrite;
    for (const host of hosts) host.close();
    actual.owner.close();
    const observed = Promise.all([...requests, ...sockets].map(resource => new Promise<void>(resolve => {
      resource.once('close', () => resolve());
    })));
    for (const req of requests) req.destroy();
    const stopped = new Promise<void>((resolve, reject) => server.close(error => error ? reject(error) : resolve()));
    server.closeAllConnections(); for (const socket of sockets) socket.destroy();
    await Promise.all([observed, stopped]);
    assert.equal(requests.size, 0); assert.equal(sockets.size, 0);
    assert.equal(counters.arrivals, trace.length); assert(trace.every(row => row.verified));
    f.close();
  }
  return { f, worker, hooks, counters, offers, atWrite, hosts, actual, config, mount, request, login, stream,
    enter, express, nextText, close, trace,
    originalPort: () => { assert(originalPort); return originalPort; } };
}
export type Wire = Awaited<ReturnType<typeof wireFixture>>;
export function taken(f: Harness, requestId: string): string {
  const receipt = f.vault.requestReceipt(requestId); assert(receipt);
  assert.equal(receipt.state, 'taken'); assert.equal(receipt.reserved, true);
  assert.equal(typeof receipt.deliveryId, 'string'); assert.match(receipt.deliveryId!, UUID);
  return receipt.deliveryId!;
}

type ChildInput = { phase: 'ACK_ONLY' | 'ACK_DURABLE' | 'REOPEN_UNKNOWN' | 'REOPEN_ACK'; root: string;
  scopeId?: string; deliveryId?: string;
  keys: { version: 2; keyEpoch: number; storageDEK: string; ingressKey: string } };
async function childMain(): Promise<void> {
  let wire: Wire | undefined, phase = 'UNREAD', step = 'STDIN', forbiddenFetch = 0;
  globalThis.fetch = (() => { forbiddenFetch++; throw new Error('EXTERNAL_FETCH_FORBIDDEN'); }) as typeof fetch;
  try {
    const chunks: Buffer[] = []; let bytes = 0;
    for await (const chunk of process.stdin) {
      const part = Buffer.from(chunk); bytes += part.length; assert(bytes <= 65_536); chunks.push(part);
    }
    const input = JSON.parse(Buffer.concat(chunks).toString('utf8')) as ChildInput; phase = input.phase;
    const keys: KeySet = { version: 2, keyEpoch: input.keys.keyEpoch,
      storageDEK: Buffer.from(input.keys.storageDEK, 'base64'), ingressKey: Buffer.from(input.keys.ingressKey, 'base64') };
    const creating = phase === 'ACK_ONLY' || phase === 'ACK_DURABLE';
    const f = harness({ root: input.root, keys, create: creating,
      ...(input.scopeId === undefined ? {} : { scopeId: input.scopeId }) });
    step = 'NATIVE_LOOPBACK'; wire = await wireFixture(f); const host = wire.mount(), requestId = 'child-public-R';
    const result: Json = { status: 'PASS', phase, scopeId: f.scope.id };
    if (creating) {
      const session = await wire.login(), stream = await wire.stream(session);
      await wire.enter(host); step = 'PUBLIC_AND_REAL_ACK';
      const decision = await wire.express(host, requestId); assert.equal(decision.kind, 'DECIDED');
      const deliveryId = taken(f, requestId), frame = await wire.nextText(stream, deliveryId);
      assert.equal((await wire.request('/api/live/acks', session, ack(frame))).status, 200);
      assert.equal(wire.originalPort().receipt(deliveryId)?.kind, 'CLIENT_REPORTED_RECEIVED');
      if (phase === 'ACK_DURABLE') {
        assert.deepEqual(host.reconcileReceipt(requestId), { kind: 'ACKNOWLEDGED',
          receipt: { state: 'acknowledged', reserved: true, deliveryId } });
      }
      result.deliveryId = deliveryId; result.offers = wire.counters.offers;
      result.state = f.vault.requestReceipt(requestId)?.state;
      assert.equal(wire.counters.offers, 1); assert.equal(wire.counters.publicWrites, 1);
    } else {
      step = 'REOPEN_ORIGINAL_FACT';
      assert(input.deliveryId);
      const expected = { state: phase === 'REOPEN_ACK' ? 'acknowledged' : 'unknown', reserved: true, deliveryId: input.deliveryId };
      assert.deepEqual(f.vault.requestReceipt(requestId), expected);
      assert.equal(host.snapshot().state, 'AWAY');
      assert.deepEqual(host.reconcileReceipt(requestId),
        { kind: phase === 'REOPEN_ACK' ? 'ACKNOWLEDGED' : 'UNCHANGED', receipt: expected });
      assert.equal(wire.counters.receiptReads, 0);
      assert.equal(wire.originalPort().receipt(input.deliveryId), null);
      const repeated = await host.consider({ requestId, selection: host.select(emptySlots()) });
      assert.equal(repeated.kind, 'NOT_STARTED');
      assert.deepEqual(f.vault.requestReceipt(requestId), expected);
      assert.equal(f.rawCalls.length, 0); assert.equal(wire.counters.offers, 0);
      if (phase === 'REOPEN_ACK') {
        // First actual consumption proves reconciliation and boot did not consume feedback.
        f.vault.consumeFeedback(input.deliveryId);
        assert.throws(() => f.vault.consumeFeedback(input.deliveryId!));
      } else assert.throws(() => f.vault.consumeFeedback(input.deliveryId!));
      result.state = expected.state; result.offers = wire.counters.offers;
    }
    assert.equal(forbiddenFetch, 0);
    result.rawStarts = f.rawCalls.length; result.forbiddenFetch = forbiddenFetch;
    step = 'CLOSE_OWNED_RESOURCES'; await wire.close();
    process.stdout.write(JSON.stringify(result) + '\n');
  } catch {
    process.stdout.write(JSON.stringify({ status: 'FAIL', phase, step }) + '\n'); process.exitCode = 1;
  } finally {
    try { await wire?.close(); } catch { process.exitCode = 1; }
  }
}
// Distinct flag: importing the baseline fixture must not start its own stdin child.
if (process.argv[2] === '--live-delivery-child') await childMain();
