import assert from 'node:assert/strict';
import { spawnSync } from 'node:child_process';
import { X509Certificate } from 'node:crypto';
import type { ClientRequest, IncomingMessage, OutgoingHttpHeaders } from 'node:http';
import { request as httpsRequest } from 'node:https';
import type { Socket } from 'node:net';
import { test } from 'node:test';
import type { TLSSocket } from 'node:tls';
import { fileURLToPath } from 'node:url';
import { generateKeySet } from '../src/anchored-codec.ts';
import type { SourceRef } from '../src/contracts.ts';
import { launchTextInstance } from '../src/text-instance-launcher.ts';
import type { TextInstance } from '../src/text-instance-launcher.ts';
import { admission, CERT, FINGERPRINT, decision, emptySlots, encodeKeys, closeInstance, configFor, deadline,
  ENTER_ID, freePort, NATIVE_ID, provision, publishedRef, PUBLIC_ID, selectionRefused, syntheticRaw, tempRoot,
  until, V1, V2 } from './fixtures/text-instance-launcher-independent-child.ts';
import type { ChildInput } from './fixtures/text-instance-launcher-independent-child.ts';

// Two acceptance cases only. All running instances come from launchTextInstance, with synthetic temp
// storage, the public TEST-ONLY certificate, loopback native HTTPS and a synthetic raw port.
const CHILD = fileURLToPath(new URL('./fixtures/text-instance-launcher-independent-child.ts', import.meta.url));
type Json = Record<string, unknown>;
type Session = { cookie: string; csrf: string; epoch: string };

function runChild(input: ChildInput): Json {
  const result = spawnSync(process.execPath, [CHILD, '--independent-launcher-child'], {
    input: JSON.stringify(input), encoding: 'utf8', windowsHide: true, timeout: 25_000, maxBuffer: 16_384,
  });
  // ETIMEDOUT, spawn errors, signals, nonzero exit and malformed/extra output all fail independently.
  assert.equal((result.error as NodeJS.ErrnoException | undefined)?.code ?? null, null, 'CHILD_PROCESS_ERROR');
  assert.equal(result.signal, null, 'CHILD_PROCESS_SIGNAL');
  assert(Number.isSafeInteger(result.pid) && result.pid > 0 && result.pid !== process.pid, 'FRESH_NODE_PROCESS_REQUIRED');
  const lines = result.stdout.trim().split(/\r?\n/);
  assert.equal(lines.length, 1, 'EXACTLY_ONE_CHILD_ENVELOPE');
  const envelope = JSON.parse(lines[0]!) as Json;
  assert.equal(result.status, 0, JSON.stringify(envelope));
  assert.equal(envelope.status, 'PASS', JSON.stringify(envelope));
  // Node's SQLite warning is permitted; an uncaught error or assertion diagnostic is not.
  assert(!/AssertionError|UnhandledPromiseRejection|uncaught|SyntaxError|TypeError|ReferenceError/.test(result.stderr), 'CHILD_STDERR_ERROR');
  return envelope;
}

function memoryRef(value: unknown): SourceRef {
  assert(value !== null && typeof value === 'object');
  const ref = value as SourceRef;
  assert.deepEqual(Object.keys(ref).sort(), ['id', 'revision']);
  assert.equal(typeof ref.id, 'string');
  assert(ref.id.length > 0 && ref.id.length <= 128);
  assert.equal(ref.revision, 1);
  return { id: ref.id, revision: ref.revision };
}

function nativeClient(port: number) {
  const requests = new Set<ClientRequest>(), sockets = new Set<Socket>();
  const trace = { requests: 0, verified: 0 };
  const origin = `https://localhost:${port}`;
  const headers = (method: 'GET' | 'POST', session?: Session, payload?: Buffer): OutgoingHttpHeaders => ({
    Host: `localhost:${port}`,
    ...(method === 'POST' ? { Origin: origin, 'Content-Type': 'application/json', 'Content-Length': String(payload?.length ?? 0) } : {}),
    ...(session ? { Cookie: session.cookie, 'X-CSRF-Token': session.csrf } : {}),
  });
  function open(method: 'GET' | 'POST', path: string, h: OutgoingHttpHeaders,
    response: (res: IncomingMessage) => void, timeoutMs: number): ClientRequest {
    const req = httpsRequest({ hostname: '127.0.0.1', port, servername: 'localhost', ca: CERT,
      rejectUnauthorized: true, agent: false, method, path, headers: h }, response);
    requests.add(req); trace.requests++;
    const timer = setTimeout(() => req.destroy(new Error('HTTPS_DEADLINE')), timeoutMs);
    req.once('close', () => { clearTimeout(timer); requests.delete(req); });
    req.once('socket', socket => {
      sockets.add(socket); socket.once('close', () => sockets.delete(socket));
      const tls = socket as TLSSocket;
      tls.once('secureConnect', () => {
        if (!tls.authorized || tls.getPeerCertificate().fingerprint256 !== FINGERPRINT)
          req.destroy(new Error('TEST_ONLY_PEER_MISMATCH'));
        else trace.verified++;
      });
    });
    return req;
  }
  function call(method: 'GET' | 'POST', path: string, session?: Session, body?: unknown): Promise<{ status: number; body: Json; cookie?: string }> {
    const payload = body === undefined ? Buffer.alloc(0) : Buffer.from(JSON.stringify(body));
    return new Promise((resolve, reject) => {
      const req = open(method, path, headers(method, session, payload), res => {
        const chunks: Buffer[] = []; let size = 0;
        res.on('data', (chunk: Buffer) => {
          size += chunk.length;
          if (size > 16_384) req.destroy(new Error('HTTPS_BODY_LIMIT')); else chunks.push(chunk);
        });
        res.on('error', reject); res.once('aborted', () => reject(new Error('HTTPS_RESPONSE_ABORTED')));
        res.once('end', () => {
          try {
            const cookie = res.headers['set-cookie']?.[0]?.split(';')[0];
            resolve({ status: res.statusCode ?? 0, body: JSON.parse(Buffer.concat(chunks).toString('utf8')) as Json,
              ...(cookie ? { cookie } : {}) });
          } catch (error) { reject(error); }
        });
      }, 5000);
      req.on('error', reject); req.end(payload);
    });
  }
  async function login(instance: TextInstance): Promise<Session> {
    const session = (reply: Awaited<ReturnType<typeof call>>): Session => {
      assert.equal(reply.status, 200); assert(reply.cookie);
      assert.equal(typeof reply.body.csrfToken, 'string'); assert.equal(typeof reply.body.serverEpoch, 'string');
      return { cookie: reply.cookie, csrf: reply.body.csrfToken as string, epoch: reply.body.serverEpoch as string };
    };
    const anonymous = session(await call('GET', '/api/session'));
    return session(await call('POST', '/api/session', anonymous, { version: 1, pairingCode: instance.issuePairingCode().code }));
  }
  async function events(session: Session) {
    const frames: Json[] = []; let buffer = '', cursor = 0, ended = false, fault: Error | undefined;
    let req: ClientRequest | undefined;
    try {
      await deadline(new Promise<void>((resolve, reject) => {
        req = open('GET', `/api/live/events?serverEpoch=${session.epoch}`, { ...headers('GET', session), Accept: 'text/event-stream' }, res => {
          try {
            assert.equal(res.statusCode, 200);
            assert.match(res.headers['content-type'] ?? '', /^text\/event-stream/);
          } catch (error) { req!.destroy(); reject(error); return; }
          res.setEncoding('utf8');
          res.on('data', (chunk: string) => {
            try {
              buffer += chunk; assert(Buffer.byteLength(buffer) <= 16_384, 'SSE_BUFFER_LIMIT');
              for (let at = buffer.indexOf('\n\n'); at >= 0; at = buffer.indexOf('\n\n')) {
                const frame = buffer.slice(0, at); buffer = buffer.slice(at + 2);
                if (frame.startsWith('data: ')) { assert(frames.length < 4, 'SSE_FRAME_LIMIT'); frames.push(JSON.parse(frame.slice(6)) as Json); }
              }
            } catch { fault = new Error('SSE_FRAME_INVALID'); req!.destroy(fault); }
          });
          res.on('error', () => { fault ??= new Error('SSE_RESPONSE_ERROR'); });
          res.once('end', () => { ended = true; }); res.once('close', () => { ended = true; });
          resolve();
        }, 25_000);
        req.on('error', error => { fault = error; reject(error); }); req.end();
      }), 'SSE_OPEN_DEADLINE');
    } catch (error) { req?.destroy(); throw error; }
    return { frames, ended: () => ended, async next(): Promise<Json> {
      await until(() => cursor < frames.length || ended || fault !== undefined, 'SSE_FRAME_DEADLINE');
      if (fault) throw fault;
      assert(cursor < frames.length, 'SSE_ENDED_BEFORE_FRAME');
      return frames[cursor++]!;
    } };
  }
  return { call, login, events, trace, requests, sockets,
    destroy() { for (const req of requests) req.destroy(); for (const socket of sockets) socket.destroy(); } };
}

test('fixed grant/PWS fence preserves late actual ACK without automatic reconciliation; fresh process keeps UNKNOWN',
  { timeout: 60_000 }, async t => {
    const root = tempRoot(), keys = generateKeySet(), memory = admission();
    const publicText = 'SYNTHETIC_PUBLIC_BEFORE_PWS_FENCE';
    const raw = syntheticRaw([decision('ENTER'), decision('PUBLIC_TEXT', publicText)]);
    let instance: TextInstance | undefined, client: ReturnType<typeof nativeClient> | undefined;
    let closing: Promise<void> | undefined;
    const port = await freePort();
    const close = () => closing ??= closeInstance(instance!, port);
    t.after(async () => {
      try { if (instance) await close(); }
      finally {
        client?.destroy();
        try { if (client) await until(() => client!.requests.size === 0 && client!.sockets.size === 0, 'CLIENT_CLEANUP_DEADLINE'); }
        finally { memory.close(); }
      }
    });
    provision(root);
    const config = configFor({ mode: 'create', root, keys, scopeId: null, port, raw: raw.raw, memory });
    assert.equal(config.choice.refs.length, 0);
    instance = await launchTextInstance(config);
    assert.equal(instance.descriptor.mode, 'create');
    assert.equal(new X509Certificate(CERT).fingerprint256, FINGERPRINT);
    client = nativeClient(port);
    const session = await client.login(instance), stream = await client.events(session), ready = await stream.next();
    assert.equal(ready.kind, 'READY'); assert.equal(ready.serverEpoch, session.epoch);
    assert.deepEqual(await deadline(instance.consider({ requestId: ENTER_ID, selection: instance.select(emptySlots()) }), 'ENTER_DEADLINE'),
      { kind: 'DECIDED', cycleId: ENTER_ID, choice: 'ENTER', delivery: null });
    await until(() => raw.settled === 1 && !instance!.snapshot().live.actualPending, 'ENTER_RAW_NOT_SETTLED');
    const delivery = await deadline(instance.consider({ requestId: PUBLIC_ID, selection: instance.select(emptySlots()) }), 'PUBLIC_DEADLINE');
    await until(() => raw.settled === 2 && !instance!.snapshot().live.actualPending, 'PUBLIC_RAW_NOT_SETTLED');
    const frame = await stream.next();
    assert.equal(frame.kind, 'PUBLIC_TEXT'); assert.equal(frame.text, publicText);
    assert.equal(frame.serverEpoch, ready.serverEpoch); assert.equal(frame.roomEpoch, ready.roomEpoch); assert.equal(frame.streamId, ready.streamId);
    assert.equal(typeof frame.operationId, 'string'); assert.equal(typeof frame.ackNonce, 'string');
    assert.deepEqual(delivery, { kind: 'DECIDED', cycleId: PUBLIC_ID, choice: 'PUBLIC_TEXT', delivery: {
      kind: 'UNKNOWN', serverEpoch: frame.serverEpoch, roomEpoch: frame.roomEpoch, operationId: frame.operationId,
    } });

    // The delivery has no ACK yet. Publication succeeds but cannot expand this run's empty fixed grant.
    const quoteB = 'SYNTHETIC_QUOTATION_B_FIXED_GRANT';
    const sourceB = instance.admitSelected({ nativeId: 'independent-new-B', exactText: quoteB });
    const approved = instance.approveQuote({ nativeId: 'independent-new-B', sourceRef: sourceB, exactText: quoteB });
    assert.equal(approved.currentStatus, 'active');
    const memoryB = publishedRef(instance, quoteB, sourceB, approved.id);
    assert(!config.choice.refs.some(ref => ref.id === memoryB.id));
    selectionRefused(() => instance!.select({ ...emptySlots(), goal: memoryB }));
    selectionRefused(() => instance!.select(emptySlots()));
    assert.equal(instance.snapshot().state, 'OPEN');
    assert.equal(instance.snapshot().live.state, 'PARTICIPATING');

    const ack = await client.call('POST', '/api/live/acks', session, { version: 1, serverEpoch: frame.serverEpoch,
      roomEpoch: frame.roomEpoch, streamId: frame.streamId, operationId: frame.operationId, ackNonce: frame.ackNonce });
    assert.equal(ack.status, 200);
    assert.deepEqual(ack.body, { version: 1, kind: 'CLIENT_REPORTED_RECEIVED', serverEpoch: frame.serverEpoch,
      roomEpoch: frame.roomEpoch, operationId: frame.operationId });
    assert.equal(instance.snapshot().state, 'OPEN');
    assert.deepEqual(raw.calls.map(call => call.requestId), [ENTER_ID, PUBLIC_ID]);
    assert.deepEqual(raw.gates, [true, true]); assert.equal(raw.settled, 2);
    assert.equal(instance.snapshot().live.callsConsumed, 2);
    assert.deepEqual(stream.frames.map(value => value.kind), ['READY', 'PUBLIC_TEXT']);

    // Deliberately NO reconcileReceipt in this process, before OR after the real HTTP ACK.
    await close();
    await until(() => stream.ended() && client!.requests.size === 0 && client!.sockets.size === 0, 'TLS_CONNECTIONS_NOT_CLOSED');
    assert.deepEqual(client.trace, { requests: 4, verified: 4 });
    assert.deepEqual(stream.frames.map(value => value.kind), ['READY', 'PUBLIC_TEXT']);
    const deliveryId = frame.operationId as string;
    assert.deepEqual(runChild({ phase: 'HTTP_ACK_REOPEN', root, scopeId: instance.descriptor.scopeId, keys: encodeKeys(keys), deliveryId }), {
      status: 'PASS', phase: 'HTTP_ACK_REOPEN', scopeId: instance.descriptor.scopeId,
      receipt: { kind: 'UNCHANGED', receipt: { state: 'unknown', reserved: true, deliveryId } },
      retry: { kind: 'NOT_STARTED', code: 'INTERACTION_IDEMPOTENCY_CONFLICT' },
      rawCalls: 0, settled: 0, callsConsumed: 2, closed: true,
    });
    assert.equal(raw.calls.length, 2);
  });

test('corrected v2 is usable in a new run with an explicit new grant; revocation prevents reuse',
  { timeout: 90_000 }, async t => {
    const root = tempRoot(), keys = generateKeySet(), memory = admission(), raw = syntheticRaw();
    let instance: TextInstance | undefined, closing: Promise<void> | undefined;
    const port = await freePort();
    const close = () => closing ??= closeInstance(instance!, port);
    t.after(async () => { try { if (instance) await close(); } finally { memory.close(); } });
    provision(root);
    instance = await launchTextInstance(configFor({ mode: 'create', root, keys, scopeId: null, port, raw: raw.raw, memory }));
    const sourceV1 = instance.admitSelected({ nativeId: NATIVE_ID, exactText: V1 });
    const approved = instance.approveQuote({ nativeId: NATIVE_ID, sourceRef: sourceV1, exactText: V1 });
    assert.equal(approved.currentStatus, 'active');
    const memoryV1 = publishedRef(instance, V1, sourceV1, approved.id);
    const sourceV2 = instance.correctSource({ nativeId: NATIVE_ID, sourceRef: sourceV1, replacementText: V2 });
    assert.deepEqual(sourceV2, { id: sourceV1.id, revision: sourceV1.revision + 1 });
    assert.equal(instance.snapshot().state, 'RUN_ENDED'); assert.equal(instance.snapshot().live.state, 'CLOSED');
    await close();
    assert.equal(raw.calls.length, 0); assert.equal(raw.settled, 0);

    const common = { root, scopeId: instance.descriptor.scopeId, keys: encodeKeys(keys), sourceV2, memoryV1 };
    const approvedV2 = runChild({ ...common, phase: 'APPROVE_V2' });
    const memoryV2 = memoryRef(approvedV2.memoryV2);
    assert.notEqual(memoryV2.id, sourceV2.id); assert.notEqual(memoryV2.id, memoryV1.id);
    assert.deepEqual(approvedV2, { status: 'PASS', phase: 'APPROVE_V2', scopeId: common.scopeId, sourceV2, memoryV2,
      rawCalls: 0, settled: 0, callsConsumed: 0, closed: true });
    assert.deepEqual(runChild({ ...common, phase: 'USE_V2_REVOKE', memoryV2 }), {
      status: 'PASS', phase: 'USE_V2_REVOKE', scopeId: common.scopeId, memoryV2,
      choices: 1, v2Prompts: 1, v1Prompts: 0, runState: 'RUN_ENDED', rawCalls: 1, settled: 1, callsConsumed: 1, closed: true,
    });
    assert.deepEqual(runChild({ ...common, phase: 'AFTER_REVOKE', memoryV2 }), {
      status: 'PASS', phase: 'AFTER_REVOKE', scopeId: common.scopeId, refusal: 'SELECTION_REFUSED', recalled: 0, memoryV2,
      rawCalls: 0, settled: 0, callsConsumed: 1, closed: true,
    });
    assert.equal(raw.calls.length, 0);
  });
