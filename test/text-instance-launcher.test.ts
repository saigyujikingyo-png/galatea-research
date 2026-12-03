import assert from 'node:assert/strict';
import { spawnSync } from 'node:child_process';
import { generateKeyPairSync, randomUUID, X509Certificate } from 'node:crypto';
import { existsSync } from 'node:fs';
import { createServer as createHttpServer } from 'node:http';
import type { ClientRequest, IncomingMessage, OutgoingHttpHeaders } from 'node:http';
import { request as httpsRequest } from 'node:https';
import { connect, createServer as createNetServer } from 'node:net';
import type { AddressInfo } from 'node:net';
import { join } from 'node:path';
import { DatabaseSync } from 'node:sqlite';
import { test } from 'node:test';
import type { TestContext } from 'node:test';
import type { TLSSocket } from 'node:tls';
import { fileURLToPath } from 'node:url';
import { generateKeySet } from '../src/anchored-codec.ts';
import type { KeySet } from '../src/anchored-codec.ts';
import { AnchoredVault } from '../src/anchored-vault.ts';
import type { RunTicket, SourceRef } from '../src/contracts.ts';
import { LocalSqliteAuthority } from '../src/local-sqlite-authority.ts';
import type { AuthorityTransaction } from '../src/local-sqlite-authority.ts';
import { createRawTextHttpPort } from '../src/raw-text-http.ts';
import { MemoryStore } from '../src/store.ts';
import { TextInstanceError } from '../src/text-instance-launcher.ts';
import type { TextInstanceConfig } from '../src/text-instance-launcher.ts';
import { CoreError } from '../src/validation.ts';
import { admission, assertDuplicateRefused, authorityConfig, CERT, configFor, decision, emptySlots, encodeKeys, FINGERPRINT,
  freePort, launcher, MAX_CALLS, provision, rejectsWith, scriptedRaw, tempRoot, until, VAULT_ID, WHO } from './fixtures/text-instance-launcher-child.ts';
import type { ChildInput } from './fixtures/text-instance-launcher-child.ts';
import { fixture as inboxFixture, login as loginInbox, receive as receiveInbox, tlsClient as inboxClient } from './fixtures/text-instance-inbox-wiring.ts';

// Author tests for the synthetic launcher contract. Native loopback TLS and HTTP only; synthetic identity,
// model answers and quotations. No real model, device, credential, chat or social message.
const CHILD = fileURLToPath(new URL('./fixtures/text-instance-launcher-child.ts', import.meta.url));
type Json = Record<string, unknown>;
type Creds = { cookie: string; csrf: string; epoch: string };

function child(input: ChildInput): Json {
  const result = spawnSync(process.execPath, [CHILD, '--text-instance-child'], {
    input: JSON.stringify(input), encoding: 'utf8', timeout: 120_000, windowsHide: true });
  const envelope = JSON.parse((result.stdout ?? '').trim().split('\n').at(-1) || '{}') as Json;
  assert.equal(result.status, 0, JSON.stringify(envelope));
  return envelope;
}

/** Loopback synthetic OpenAI-compatible endpoint for the unchanged RawText HTTP port. */
async function modelServer(t: TestContext) {
  const bodies: string[] = [], script: string[] = [];
  const server = createHttpServer((req, res) => {
    const chunks: Buffer[] = [];
    req.on('data', (chunk: Buffer) => chunks.push(chunk));
    req.once('end', () => {
      bodies.push(Buffer.concat(chunks).toString('utf8'));
      const content = script.shift();
      if (content === undefined) { res.writeHead(503, { 'content-type': 'application/json' }); res.end('{}'); return; }
      const body = JSON.stringify({ id: 'synthetic', object: 'chat.completion', created: 0, model: 'synthetic-model',
        choices: [{ index: 0, message: { role: 'assistant', content }, finish_reason: 'stop' }] });
      res.writeHead(200, { 'content-type': 'application/json', 'content-length': String(Buffer.byteLength(body)) });
      res.end(body);
    });
  });
  await new Promise<void>((resolve, reject) => { server.once('error', reject); server.listen(0, '127.0.0.1', resolve); });
  const endpoint = `http://127.0.0.1:${(server.address() as AddressInfo).port}/v1/chat/completions`;
  t.after(() => new Promise<void>(resolve => { server.closeAllConnections(); server.close(() => resolve()); }));
  let fetches = 0;
  const guarded = ((input: Parameters<typeof fetch>[0], init?: Parameters<typeof fetch>[1]) => {
    assert.equal(String(input), endpoint, 'ONLY_LOOPBACK_SYNTHETIC_MODEL'); fetches++;
    return fetch(input, init);
  }) as typeof fetch;
  const raw = createRawTextHttpPort({ endpoint, model: 'synthetic-model', protocol: 'openai-chat-completions' }, { fetch: guarded });
  return { raw, bodies, script, get fetches() { return fetches; } };
}

/** Native HTTPS client against the launcher's own TLS listener; every connection checks the synthetic peer. */
function tlsClient(t: TestContext, port: number) {
  const origin = `https://localhost:${port}`, requests = new Set<ClientRequest>(), trace = { requests: 0, verified: 0 };
  const headers = (method: 'GET' | 'POST', creds?: Creds, payload?: Buffer): OutgoingHttpHeaders => ({ Host: `localhost:${port}`,
    ...(method === 'POST' ? { Origin: origin, 'Content-Type': 'application/json', 'Content-Length': String(payload?.length ?? 0) } : {}),
    ...(creds ? { Cookie: creds.cookie, 'X-CSRF-Token': creds.csrf } : {}) });
  const open = (method: 'GET' | 'POST', path: string, h: OutgoingHttpHeaders, onResponse: (res: IncomingMessage) => void) => {
    const req = httpsRequest({ hostname: '127.0.0.1', port, servername: 'localhost', ca: CERT, rejectUnauthorized: true,
      agent: false, method, path, headers: h }, onResponse);
    requests.add(req); trace.requests++;
    req.once('socket', socket => {
      (socket as TLSSocket).once('secureConnect', () => {
        if ((socket as TLSSocket).authorized && (socket as TLSSocket).getPeerCertificate().fingerprint256 === FINGERPRINT) trace.verified++;
      });
    });
    req.once('close', () => requests.delete(req));
    return req;
  };
  function call(method: 'GET' | 'POST', path: string, creds?: Creds, body?: unknown): Promise<{ status: number; body: Json; cookie?: string }> {
    const payload = body === undefined ? Buffer.alloc(0) : Buffer.from(JSON.stringify(body));
    return new Promise((resolve, reject) => {
      const req = open(method, path, headers(method, creds, payload), res => {
        const chunks: Buffer[] = []; res.on('data', (chunk: Buffer) => chunks.push(chunk)); res.on('error', reject);
        res.once('end', () => {
          try {
            const cookie = res.headers['set-cookie']?.[0]?.split(';')[0];
            resolve({ status: res.statusCode ?? 0, body: JSON.parse(Buffer.concat(chunks).toString('utf8')) as Json, ...(cookie ? { cookie } : {}) });
          } catch (error) { reject(error); }
        });
      });
      req.on('error', reject); req.end(payload);
    });
  }
  async function login(issue: () => Readonly<{ code: string }>): Promise<Creds> {
    const creds = (reply: Awaited<ReturnType<typeof call>>): Creds => {
      assert.equal(reply.status, 200); assert(reply.cookie);
      return { cookie: reply.cookie, csrf: String(reply.body.csrfToken), epoch: String(reply.body.serverEpoch) };
    };
    const anonymous = creds(await call('GET', '/api/session'));
    return creds(await call('POST', '/api/session', anonymous, { version: 1, pairingCode: issue().code }));
  }
  function events(creds: Creds): Promise<{ frames: Json[]; next(): Promise<Json>; ended(): boolean }> {
    return new Promise((resolve, reject) => {
      const req = open('GET', `/api/live/events?serverEpoch=${creds.epoch}`, { ...headers('GET', creds), Accept: 'text/event-stream' }, res => {
        assert.equal(res.statusCode, 200);
        const frames: Json[] = [], waiters = new Set<() => void>(); let buffer = '', cursor = 0, ended = false;
        res.setEncoding('utf8');
        res.on('data', (chunk: string) => {
          buffer += chunk;
          for (let at = buffer.indexOf('\n\n'); at >= 0; at = buffer.indexOf('\n\n')) {
            const frame = buffer.slice(0, at); buffer = buffer.slice(at + 2);
            if (frame.startsWith('data: ')) frames.push(JSON.parse(frame.slice(6)) as Json);
          }
          for (const waiter of waiters) waiter();
        });
        const finish = () => { ended = true; for (const waiter of waiters) waiter(); };
        res.on('error', finish); res.once('end', finish); res.once('close', finish);
        resolve({ frames, ended: () => ended, next: () => new Promise<Json>((ok, fail) => {
          const done = () => { clearTimeout(timer); waiters.delete(attempt); };
          const attempt = () => {
            if (cursor < frames.length) { done(); ok(frames[cursor++]!); }
            else if (ended) { done(); fail(new Error('SYNTHETIC_STREAM_ENDED')); }
          };
          const timer = setTimeout(() => { done(); fail(new Error('SYNTHETIC_FRAME_DEADLINE')); }, 5000);
          waiters.add(attempt); attempt();
        }) });
      });
      req.on('error', reject); req.end();
    });
  }
  t.after(() => { for (const req of requests) req.destroy(); });
  return { call, login, events, trace, requests };
}

test('native next-cycle receipt travels through the launcher only for its issuing instance and episode', async t => {
  const root = tempRoot(), keys = generateKeySet(), raw = scriptedRaw(), memory = admission(), launch = launcher(t);
  t.after(() => memory.close()); provision(root);
  const port = await freePort(), config = { root, keys, port, raw: raw.raw, memory };
  const instance = await launch(configFor({ ...config, mode: 'create', scopeId: null }));
  assert.throws(() => ({ ...instance }).openReceiptContext(), /INVALID_CONFIG/);
  const receiptContext = instance.openReceiptContext(), selection = instance.select(emptySlots());
  raw.answer(decision('REST'));
  assert.equal((await instance.consider({ requestId: 'first', selection })).kind, 'DECIDED');
  assert(!raw.calls[0]!.messages.includes('previous-live-choice-receipt'));
  raw.answer(decision('REST'));
  assert.equal((await instance.consider({ requestId: 'next', selection, receiptContext })).kind, 'DECIDED');
  assert(raw.calls[1]!.messages.includes('previous-live-choice-receipt')); assert.deepEqual(raw.gates, [true, true]);
  instance.pause(); instance.resume();
  assert.equal(receiptContext.read().kind, 'UNAVAILABLE');
  await instance.close();
  const rebound = await launch(configFor({ ...config, mode: 'open', scopeId: instance.descriptor.scopeId }));
  const newView = rebound.openReceiptContext().read(); assert(newView.kind === 'AVAILABLE'); assert.deepEqual(newView.entries, []);
  assert.equal((await rebound.consider({ requestId: 'new', selection: rebound.select(emptySlots()), receiptContext })).kind, 'NOT_STARTED');
  assert.equal(raw.calls.length, 2);
});

test('native next-cycle receipt travels through considerInbox with only the selected committed input', async t => {
  const f = await inboxFixture(t), config = await f.config(), instance = await f.launch(config), inbox = instance.inbox!;
  const receiptContext = instance.openReceiptContext();
  const client = inboxClient(t, config.tls.port), session = await loginInbox(client, () => instance.issuePairingCode());
  const text = 'Synthetic inbox selection with prior receipt'; await receiveInbox(client, session, text);
  const identity = inbox.save(inbox.received()[0]!.reference).receipt.identity;
  await f.cycle(instance, 'ENTER');
  const prior = receiptContext.read(); assert(prior.kind === 'AVAILABLE'); assert.equal(prior.entries[0]?.choice, 'ENTER');
  f.model.plans.push({ choice: 'SILENT' });
  const result = await instance.considerInbox({ requestId: 'synthetic-receipt-inbox', selection: instance.select(emptySlots()), receiptContext }, identity);
  assert.equal(result.kind, 'DECIDED'); assert.equal(inbox.inspect().records[0]?.receipt.state, 'CONSUMED');
  assert.equal(f.model.bodies.length, 2); assert.equal((f.model.input(1) as { input: { text: string } }).input.text, text);
  const message = JSON.parse(f.model.bodies[1]!.messages.at(-1)!.content);
  assert.equal(message.purpose, 'previous-live-choice-receipt'); assert.deepEqual(message.entry, prior.entries[0]);
});

test('native next-cycle receipt boundary: valid multibyte scope identity opens the launcher view', async t => {
  const root = tempRoot(), raw = scriptedRaw(), memory = admission(); t.after(() => memory.close()); provision(root);
  const instance = await launcher(t)(configFor({ root, keys: generateKeySet(), port: await freePort(), raw: raw.raw, memory,
    mode: 'create', scopeId: null, identity: { ...WHO, tenantId: '\u754c'.repeat(43) } }));
  const view = instance.openReceiptContext().read(); assert(view.kind === 'AVAILABLE'); assert.deepEqual(view.entries, []);
  assert.equal(raw.calls.length, 0);
});

test('native receipt final boundary: consumed inbox TTL may end in the last authority transaction', async t => {
  const original = LocalSqliteAuthority.prototype.transaction;
  let reads = 0, watch = false, expireAt = Infinity, expiry = 0, slept = false;
  t.mock.method(LocalSqliteAuthority.prototype, 'transaction', function<T>(this: LocalSqliteAuthority, body: (tx: AuthorityTransaction) => T): T {
    const result = Reflect.apply(original, this, [body]) as T;
    if (watch && ++reads === expireAt) {
      assert.ok(Date.now() < expiry, 'must reach the last authority read while the receipt is still valid');
      Atomics.wait(new Int32Array(new SharedArrayBuffer(4)), 0, 0, expiry - Date.now() + 5); slept = true;
    }
    return result;
  });
  for (const slow of [false, true]) {
    const f = await inboxFixture(t), config = await f.config();
    const instance = await f.launch({ ...config, inbox: { ...config.inbox!, ttlMs: 1800 } }), inbox = instance.inbox!;
    const view = instance.openReceiptContext(); await f.cycle(instance, 'ENTER');
    const client = inboxClient(t, config.tls.port), session = await loginInbox(client, () => instance.issuePairingCode());
    await receiveInbox(client, session, 'Synthetic time-limited selection');
    const entry = inbox.save(inbox.received()[0]!.reference).receipt, selection = instance.select(emptySlots());
    expiry = entry.expiresAt; reads = 0; watch = true;
    f.model.plans.push({ choice: 'SILENT', beforeReply: () => { if (!slow) expireAt = reads; } });
    const started = Date.now();
    const result = await instance.considerInbox({ requestId: 'time-window', selection, receiptContext: view }, entry.identity);
    watch = false;
    assert.equal(inbox.inspect().records[0]?.receipt.state, 'CONSUMED');
    assert.ok(Date.now() - started < config.choice.timeoutMs, 'the request still has time');
    if (!slow) { assert.equal(result.kind, 'DECIDED'); assert.equal(f.model.bodies.length, 2); assert.ok(Number.isFinite(expireAt) && expireAt > 0); }
    else { assert.ok(slept); assert.equal(result.kind, 'UNKNOWN'); assert.equal(f.model.bodies.length, 1); }
  }
});

test('explicit create and open never fall back, never create another identity and refuse early', async t => {
  const root = tempRoot(), keys = generateKeySet(), raw = scriptedRaw(), memory = admission();
  t.after(() => memory.close());
  const launch = launcher(t);
  const port = await freePort();
  const base = (patch: Partial<Parameters<typeof configFor>[0]> & Pick<Parameters<typeof configFor>[0], 'mode' | 'scopeId'>): TextInstanceConfig =>
    configFor({ root, keys, port, raw: raw.raw, memory, ...patch });
  const vaultDirectory = join(root, 'vault');
  const inspect = () => { const authority = LocalSqliteAuthority.open(authorityConfig(root)); try { return authority.inspect(VAULT_ID); } finally { authority.close(); } };
  const nothingPersisted = (): void => { assert.equal(existsSync(vaultDirectory), false); assert.equal(inspect(), null); };

  // Custody is provisioned separately: create never makes a missing authority.
  await assert.rejects(launch(base({ mode: 'create', scopeId: null })), rejectsWith('CREATE_FAILED', 'ANCHOR_MISSING'));
  assert.equal(existsSync(join(root, 'authority')), false); assert.equal(existsSync(vaultDirectory), false);
  provision(root);
  // Open of a missing identity creates nothing and registers nothing.
  await assert.rejects(launch(base({ mode: 'open', scopeId: 'synthetic-missing-scope' })), rejectsWith('OPEN_FAILED'));
  nothingPersisted();
  // Every configuration error is refused before storage, including those only a component used to find late:
  // unusable or mismatched TLS material, a hostname, duplicate grant ids, the subject quoting itself and a
  // route lease over the transport's 128 UTF-8 bytes. Accessors are never evaluated.
  let accessed = 0;
  const create = () => base({ mode: 'create', scopeId: null });
  const getter = create();
  Object.defineProperty(getter, 'mode', { enumerable: true, get() { accessed++; return 'create'; } });
  const otherKey = generateKeyPairSync('rsa', { modulusLength: 2048 }).privateKey.export({ type: 'pkcs8', format: 'pem' }).toString();
  const ref = { id: randomUUID(), revision: 1 };
  const invalid: unknown[] = [base({ mode: 'open', scopeId: null }), base({ mode: 'create', scopeId: 'synthetic-scope' }),
    { ...create(), extra: true }, new Proxy(create(), {}), getter,
    base({ mode: 'create', scopeId: null, maxCalls: 0 }), base({ mode: 'create', scopeId: null, maxCalls: 33 }),
    { ...create(), tls: { ...create().tls, port: 0 } }, { ...create(), raw: {} }, { ...create(), mode: 'recreate' },
    { ...create(), tls: { ...create().tls, key: 'SYNTHETIC_NOT_PEM' } }, { ...create(), tls: { ...create().tls, cert: 'SYNTHETIC_NOT_PEM' } },
    { ...create(), tls: { ...create().tls, key: otherKey } }, { ...create(), tls: { ...create().tls, host: 'localhost' } },
    { ...create(), choice: { ...create().choice, refs: [ref, { ...ref }] } },
    { ...create(), quotation: { ...create().quotation, speakerId: WHO.subjectId } },
    { ...create(), contact: { ...create().contact, routeLease: '路'.repeat(50) } }];
  for (const value of invalid) await assert.rejects(launch(value as TextInstanceConfig), rejectsWith('INVALID_CONFIG'));
  assert.equal(accessed, 0); nothingPersisted();
  // The port is bound before storage too: a port in use in create mode leaves no half-made identity.
  const blocker = createNetServer();
  await new Promise<void>((resolve, reject) => { blocker.once('error', reject); blocker.listen(port, '127.0.0.1', resolve); });
  try { await assert.rejects(launch(create()), rejectsWith('LISTEN_FAILED', 'EADDRINUSE')); }
  finally { await new Promise<void>(resolve => blocker.close(() => resolve())); }
  nothingPersisted();

  const first = await launch(create());
  const scopeId = first.descriptor.scopeId;
  assert.deepEqual(first.descriptor, { mode: 'create', scopeId, origin: `https://localhost:${port}` });
  assert(Object.isFrozen(first) && Object.isFrozen(first.descriptor));
  assert.equal(first.snapshot().state, 'OPEN'); assert.equal(first.snapshot().live.state, 'AWAY');
  // One raw port belongs to one open launcher: refused before any storage is touched.
  await assert.rejects(launch(base({ mode: 'open', scopeId })), rejectsWith('RAW_HELD'));
  // A different port object still meets the original single-writer lock of the vault.
  const other = scriptedRaw();
  await assert.rejects(launch(base({ mode: 'open', scopeId, raw: other.raw, port: await freePort() })),
    rejectsWith('OPEN_FAILED', 'ANCHOR_WRITER_BUSY'));
  assert.equal((await first.close()).physicalPendingAtClose, false);

  await assert.rejects(launch(base({ mode: 'create', scopeId: null })), rejectsWith('CREATE_FAILED', 'ANCHOR_TARGET_EXISTS'));
  await assert.rejects(launch(base({ mode: 'open', scopeId, identity: { ...WHO, relationshipId: 'synthetic-other' } })),
    rejectsWith('OPEN_FAILED', 'SCOPE_MISMATCH'));
  await assert.rejects(launch(base({ mode: 'open', scopeId: randomUUID() })), rejectsWith('OPEN_FAILED', 'SCOPE_NOT_FOUND'));
  await assert.rejects(launch(base({ mode: 'open', scopeId, keys: generateKeySet() })), rejectsWith('OPEN_FAILED'));
  // Each failed launch released its listener and storage: the identity reopens on the same port and raw port.
  const reopened = await launch(base({ mode: 'open', scopeId }));
  assert.deepEqual(reopened.descriptor, { mode: 'open', scopeId, origin: `https://localhost:${port}` });
  await reopened.close();
  assert.equal(raw.calls.length, 0); assert.equal(other.calls.length, 0); assert.equal(inspect()?.status, 'ACTIVE');
});

test('native TLS multi-turn input, one public output and a reconciled ACK survive a fresh process without resend', async t => {
  const root = tempRoot(), keys = generateKeySet(), memory = admission();
  t.after(() => memory.close());
  const launch = launcher(t);
  provision(root);
  const model = await modelServer(t), port = await freePort();
  assert.equal(new X509Certificate(CERT).fingerprint256, FINGERPRINT);
  const instance = await launch(configFor({ mode: 'create', root, keys, scopeId: null, port, raw: model.raw, memory }));
  const client = tlsClient(t, port), creds = await client.login(() => instance.issuePairingCode());
  const sse = await client.events(creds), ready = await sse.next();
  assert.equal(ready.kind, 'READY');
  for (const text of ['SYNTHETIC_INPUT_ONE', 'SYNTHETIC_INPUT_TWO']) {
    const reply = await client.call('POST', '/api/live/messages', creds, { version: 1, serverEpoch: ready.serverEpoch,
      roomEpoch: ready.roomEpoch, streamId: ready.streamId, clientMessageId: randomUUID(), text });
    assert.equal(reply.status, 202);
  }
  const PUBLIC = 'SYNTHETIC_PUBLIC_REPLY: one bounded public expression.';
  model.script.push(decision('ENTER'), decision('SILENT'), decision('PUBLIC_TEXT', PUBLIC));
  const idle = () => until(() => !instance.snapshot().live.actualPending, 'RAW_NOT_SETTLED');
  assert.deepEqual(await instance.consider({ requestId: 'enter-1', selection: instance.select(emptySlots()) }),
    { kind: 'DECIDED', cycleId: 'enter-1', choice: 'ENTER', delivery: null });
  await idle();
  assert.deepEqual(await instance.consider({ requestId: 'silent-1', selection: instance.select(emptySlots()) }),
    { kind: 'DECIDED', cycleId: 'silent-1', choice: 'SILENT', delivery: null });
  await idle();
  const decided = await instance.consider({ requestId: 'public-1', selection: instance.select(emptySlots()) });
  await idle();
  assert.equal(decided.kind, 'DECIDED');
  if (decided.kind === 'DECIDED') { assert.equal(decided.choice, 'PUBLIC_TEXT'); assert.equal(decided.delivery?.kind, 'UNKNOWN'); }
  const frame = await sse.next();
  assert.equal(frame.kind, 'PUBLIC_TEXT'); assert.equal(frame.text, PUBLIC);
  const deliveryId = String(frame.operationId);
  // Multi-turn input reached the model one message per participating cycle, through the real raw HTTP port.
  assert.equal(model.bodies.length, 3); assert.equal(model.fetches, 3);
  assert(!model.bodies[0]!.includes('SYNTHETIC_INPUT_'));
  assert(model.bodies[1]!.includes('SYNTHETIC_INPUT_ONE') && !model.bodies[1]!.includes('SYNTHETIC_INPUT_TWO'));
  assert(model.bodies[2]!.includes('SYNTHETIC_INPUT_TWO') && !model.bodies[2]!.includes('SYNTHETIC_INPUT_ONE'));
  assert.equal(instance.reconcileReceipt('public-1').kind, 'UNCHANGED', 'taken, not yet acknowledged');
  const acked = await client.call('POST', '/api/live/acks', creds, { version: 1, serverEpoch: frame.serverEpoch,
    roomEpoch: frame.roomEpoch, streamId: frame.streamId, operationId: frame.operationId, ackNonce: frame.ackNonce });
  assert.equal(acked.status, 200);
  const receipt = { state: 'acknowledged', reserved: true, deliveryId };
  assert.deepEqual(instance.reconcileReceipt('public-1'), { kind: 'ACKNOWLEDGED', receipt });
  // Duplicates are refused by the original durable claim: no model request, offer or frame.
  for (const requestId of ['enter-1', 'silent-1', 'public-1'])
    assertDuplicateRefused(await instance.consider({ requestId, selection: instance.select(emptySlots()) }));
  assert.equal(model.bodies.length, 3);
  assert.equal(sse.frames.filter(value => value.kind === 'PUBLIC_TEXT').length, 1);
  instance.pause(); assert.equal(instance.snapshot().live.state, 'PAUSED');
  instance.resume(); assert.equal(instance.snapshot().live.state, 'AWAY');
  const report = await instance.close();
  assert.equal(report.physicalPendingAtClose, false); assert.equal(report.live.state, 'CLOSED');
  assert.equal(instance.snapshot().state, 'CLOSED');
  await until(() => sse.ended() && client.requests.size === 0, 'CLIENT_CONNECTIONS_NOT_CLOSED');
  assert.equal(client.trace.verified, client.trace.requests);
  assert.deepEqual(await instance.consider({ requestId: 'after-close', selection: { version: 1 } }), { kind: 'NOT_STARTED', code: 'CLOSED' });
  // Reconciliation needs open storage: after close() it is UNKNOWN, while the durable ACK stays on disk.
  assert.deepEqual(instance.reconcileReceipt('public-1'), { kind: 'UNKNOWN', code: 'DURABLE_UNAVAILABLE' });

  assert.deepEqual(child({ phase: 'ACK_REOPEN', root, scopeId: instance.descriptor.scopeId, keys: encodeKeys(keys),
    publicRequestId: 'public-1', deliveryId, requestIds: ['enter-1', 'silent-1', 'public-1'] }),
  { status: 'PASS', phase: 'ACK_REOPEN', refused: 3, rawCalls: 0 });
  assert.equal(model.bodies.length, 3);
});

test('an approved quotation is recalled in fresh processes, then corrected and revoked; each ends its run', async t => {
  const root = tempRoot(), keys = generateKeySet(), raw = scriptedRaw(), memory = admission();
  t.after(() => memory.close());
  const launch = launcher(t);
  provision(root);
  const instance = await launch(configFor({ mode: 'create', root, keys, scopeId: null, port: await freePort(), raw: raw.raw, memory }));
  const nativeId = 'synthetic-native-quote-1', text = 'SYNTHETIC_QUOTE_ALPHA the synthetic sky is teal';
  const ref = instance.admitSelected({ nativeId, exactText: text });
  assert.equal(instance.recall({ query: text, limit: 4 }).length, 0, 'admission alone publishes no memory');
  const approved = instance.approveQuote({ nativeId, sourceRef: ref, exactText: text });
  assert.equal(approved.currentStatus, 'active');
  assert.equal(instance.recall({ query: text, limit: 4 }).length, 1);
  assert.equal(instance.snapshot().state, 'OPEN');
  await instance.close();

  const replacement = 'SYNTHETIC_QUOTE_BETA the synthetic sky is violet';
  const base = { root, scopeId: instance.descriptor.scopeId, keys: encodeKeys(keys), replacement,
    quote: { nativeId, text, ref: { id: ref.id, revision: ref.revision }, memory: { id: approved.id, revision: 1 } } };
  const corrected = child({ ...base, phase: 'RECALL_CORRECT' });
  assert.deepEqual(corrected, { status: 'PASS', phase: 'RECALL_CORRECT', revised: { id: ref.id, revision: ref.revision + 1 }, rawCalls: 1 });
  assert.deepEqual(child({ ...base, phase: 'APPROVE_REVOKE', revised: corrected.revised as { id: string; revision: number } }),
    { status: 'PASS', phase: 'APPROVE_REVOKE', approved: 1, rawCalls: 0 });
  assert.deepEqual(child({ ...base, phase: 'AFTER_REVOKE' }), { status: 'PASS', phase: 'AFTER_REVOKE', rawCalls: 0 });
  assert.equal(raw.calls.length, 0);
});

test('closing during an unsettled physical request keeps it held, blocks raw reuse and never replays it', async t => {
  const root = tempRoot(), keys = generateKeySet(), raw = scriptedRaw(), memory = admission();
  t.after(() => memory.close());
  const launch = launcher(t);
  provision(root);
  const config = (mode: 'create' | 'open', scopeId: string | null, port: number) =>
    configFor({ mode, root, keys, scopeId, port, raw: raw.raw, memory });
  const first = await launch(config('create', null, await freePort()));
  const hold = raw.hold(decision('REST'));
  const pending = first.consider({ requestId: 'held-request', selection: first.select(emptySlots()) });
  await until(() => raw.calls.length === 1, 'RAW_NOT_DISPATCHED');
  assert.deepEqual(raw.gates, [true], 'the original final gate reserved the budget before the physical call');
  const report = await first.close();
  assert.equal(report.physicalPendingAtClose, true); assert.equal(report.live.actualPending, true);
  assert.deepEqual(await pending, { kind: 'UNKNOWN', cycleId: 'held-request', code: 'CLOSED' });
  assert.equal(first.snapshot().state, 'CLOSED'); assert.equal(first.snapshot().live.actualPending, true);
  // Before any reopen (a boot would rewrite pending to unknown): close itself let the original finally
  // persist unknown, with the budget still consumed.
  assert.deepEqual(durableSafety(root, keys), { ingressCount: 1, unknownCount: 1, reserved: 1 });
  const scopeId = first.descriptor.scopeId;
  // Closed but still physically occupied: the same raw port cannot start another worker.
  await assert.rejects(launch(config('open', scopeId, await freePort())), rejectsWith('RAW_HELD'));
  hold.release();
  await until(() => !first.snapshot().live.actualPending, 'HELD_RAW_NOT_SETTLED');
  const second = await launch(config('open', scopeId, await freePort()));
  assert.deepEqual(second.reconcileReceipt('held-request'),
    { kind: 'UNCHANGED', receipt: { state: 'unknown', reserved: true, deliveryId: null } });
  assertDuplicateRefused(await second.consider({ requestId: 'held-request', selection: second.select(emptySlots()) }));
  assert.equal(raw.calls.length, 1);
  assert.equal((await second.close()).physicalPendingAtClose, false);
});

test('a create that fails after its vault commit is distinguishable; a durable scope reopens by its scopeId', async t => {
  // Synthetic storage faults at the Store boundary, restored at once. No configuration can reach these any more.
  const memory = admission(), launch = launcher(t);
  t.after(() => memory.close());
  const inject = (method: 'ensureScope' | 'beginRun', code: string): (() => void) => {
    const prototype = MemoryStore.prototype as unknown as Record<string, unknown>, original = prototype[method];
    prototype[method] = () => { throw new CoreError(code); };
    return () => { prototype[method] = original; };
  };
  const fresh = async () => {
    const root = tempRoot(); provision(root);
    const keys = generateKeySet(), raw = scriptedRaw();
    return { root, keys, raw, config: configFor({ mode: 'create', root, keys, scopeId: null, port: await freePort(), raw: raw.raw, memory }) };
  };
  // Vault committed, scope not: registered and unopenable, so the error names that state exactly.
  const vaultOnly = await fresh();
  let restore = inject('ensureScope', 'ANCHOR_WRITE_FAILED');
  try { await assert.rejects(launch(vaultOnly.config), rejectsWith('CREATE_FAILED', 'VAULT_WITHOUT_SCOPE', null)); }
  finally { restore(); }
  const anchor = LocalSqliteAuthority.open(authorityConfig(vaultOnly.root));
  try { assert.equal(anchor.inspect(VAULT_ID)?.status, 'ACTIVE'); } finally { anchor.close(); }
  await assert.rejects(launch(vaultOnly.config), rejectsWith('CREATE_FAILED', 'ANCHOR_TARGET_EXISTS', null));
  // Scope committed, then a storage fault: the error carries the durable scopeId, and open succeeds with it.
  const scoped = await fresh();
  restore = inject('beginRun', 'ANCHOR_BUSY');
  let failure: unknown;
  try { await launch(scoped.config); } catch (error) { failure = error; } finally { restore(); }
  assert(failure instanceof TextInstanceError);
  assert.equal(failure.code, 'CREATE_FAILED'); assert.equal(failure.reason, 'ANCHOR_BUSY');
  assert.match(failure.scopeId ?? '', /^[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}$/);
  const reopened = await launch(configFor({ mode: 'open', root: scoped.root, keys: scoped.keys, scopeId: failure.scopeId,
    port: await freePort(), raw: scoped.raw.raw, memory }));
  assert.equal(reopened.descriptor.scopeId, failure.scopeId); assert.equal(reopened.snapshot().state, 'OPEN');
  await reopened.close();
  assert.equal(vaultOnly.raw.calls.length + scoped.raw.calls.length, 0);
});

test('a run-bound owner that closes itself ends the run: the host fenced by a lock, or the control refusing', async t => {
  const root = tempRoot(), keys = generateKeySet(), raw = scriptedRaw(), memory = admission(), launch = launcher(t);
  t.after(() => memory.close());
  provision(root);
  // Another process holding the shared custody lock (timeout 0) is synthetic here: a raw read-write handle.
  const lockAuthority = (): (() => void) => {
    const db = new DatabaseSync(join(root, 'authority', 'authority.sqlite'), { timeout: 0 });
    db.exec('BEGIN IMMEDIATE');
    return () => { db.exec('ROLLBACK'); db.close(); };
  };
  const code = (expected: string) => (error: unknown): boolean => (error as { code?: unknown }).code === expected;
  const first = await launch(configFor({ mode: 'create', root, keys, scopeId: null, port: await freePort(), raw: raw.raw, memory }));
  const scopeId = first.descriptor.scopeId;
  // The original host treats a failed scope check as permanent and closes itself; the entry follows it.
  let unlock = lockAuthority();
  try { assert.throws(() => first.select(emptySlots()), code('SELECTION_REFUSED')); } finally { unlock(); }
  assert.equal(first.snapshot().state, 'RUN_ENDED'); assert.equal(first.snapshot().live.state, 'CLOSED');
  assert.throws(() => first.issuePairingCode(), code('SERVICE_CLOSED'));
  assert.throws(() => first.recall({ query: 'SYNTHETIC', limit: 1 }), code('CLOSED'));
  assert.deepEqual(await first.consider({ requestId: 'after-fence', selection: { version: 1 } }), { kind: 'NOT_STARTED', code: 'CLOSED' });
  await first.close();
  // The original quotation control closes itself on a refused currentness check; the entry closes the rest.
  const second = await launch(configFor({ mode: 'open', root, keys, scopeId, port: await freePort(), raw: raw.raw, memory }));
  assert.equal(second.snapshot().state, 'OPEN');
  unlock = lockAuthority();
  try { assert.throws(() => second.recall({ query: 'SYNTHETIC', limit: 1 }), code('OPERATION_REFUSED')); } finally { unlock(); }
  assert.equal(second.snapshot().state, 'RUN_ENDED'); assert.equal(second.snapshot().live.state, 'CLOSED');
  assert.throws(() => second.issuePairingCode(), code('SERVICE_CLOSED'));
  await second.close();
  assert.equal(raw.calls.length, 0);
});

test('a committed correction or revocation ends the run at once, even if a run check would meet another process lock', async t => {
  const root = tempRoot(), keys = generateKeySet(), raw = scriptedRaw(), memory = admission(), launch = launcher(t);
  t.after(() => memory.close());
  provision(root);
  const code = (expected: string) => (error: unknown): boolean => (error as { code?: unknown }).code === expected;
  // Synthetic shared-lock race, restored at once: any run check that would report the committed staleness
  // (STALE_RUN) meets a transient lock instead. Checks before the commit pass through unchanged.
  const lockedRecheck = (): (() => void) => {
    const prototype = MemoryStore.prototype as unknown as Record<string, unknown>;
    const original = prototype.validateRun as (this: MemoryStore, ticket: RunTicket) => void;
    prototype.validateRun = function (this: MemoryStore, ticket: RunTicket): void {
      try { original.call(this, ticket); }
      catch (error) { throw (error as { code?: unknown }).code === 'STALE_RUN' ? new CoreError('ANCHOR_BUSY') : error; }
    };
    return () => { prototype.validateRun = original; };
  };
  const nativeId = 'synthetic-native-quote-locked', text = 'SYNTHETIC_QUOTE_GAMMA a synthetic recheck race';
  const first = await launch(configFor({ mode: 'create', root, keys, scopeId: null, port: await freePort(), raw: raw.raw, memory }));
  const ref = first.admitSelected({ nativeId, exactText: text });
  first.approveQuote({ nativeId, sourceRef: ref, exactText: text });
  let restore = lockedRecheck(), revised: SourceRef;
  try { revised = first.correctSource({ nativeId, sourceRef: ref, replacementText: text + ' corrected' }); } finally { restore(); }
  assert.deepEqual(revised, { id: ref.id, revision: ref.revision + 1 });
  assert.equal(first.snapshot().state, 'RUN_ENDED'); assert.equal(first.snapshot().live.state, 'CLOSED');
  assert.throws(() => first.issuePairingCode(), code('SERVICE_CLOSED'));
  await first.close();
  const second = await launch(configFor({ mode: 'open', root, keys, scopeId: first.descriptor.scopeId, port: await freePort(), raw: raw.raw, memory }));
  restore = lockedRecheck();
  try { second.revokeSource({ nativeId, sourceRef: revised }); } finally { restore(); }
  assert.equal(second.snapshot().state, 'RUN_ENDED'); assert.equal(second.snapshot().live.state, 'CLOSED');
  assert.throws(() => second.issuePairingCode(), code('SERVICE_CLOSED'));
  await second.close();
  assert.equal(raw.calls.length, 0);
});

test('close ends half-open TLS connections at once and releases storage and the port', async t => {
  const root = tempRoot(), keys = generateKeySet(), raw = scriptedRaw(), memory = admission(), launch = launcher(t);
  t.after(() => memory.close());
  provision(root);
  const port = await freePort();
  const instance = await launch(configFor({ mode: 'create', root, keys, scopeId: null, port, raw: raw.raw, memory }));
  // TCP connected, TLS handshake never started: not an HTTP connection, so closeAllConnections alone misses it.
  const halfOpen = connect(port, '127.0.0.1');
  halfOpen.on('error', () => { /* destroyed by the server */ });
  t.after(() => { halfOpen.destroy(); });
  await new Promise<void>(resolve => halfOpen.once('connect', () => resolve()));
  await new Promise<void>(resolve => setTimeout(resolve, 100));
  const started = performance.now();
  assert.equal((await instance.close()).physicalPendingAtClose, false);
  const elapsed = performance.now() - started;
  assert(elapsed < 3000, `close took ${Math.round(elapsed)} ms`);
  // Storage, the writer lock and the port are all free: the identity reopens on the same port at once.
  const again = await launch(configFor({ mode: 'open', root, keys, scopeId: instance.descriptor.scopeId, port, raw: raw.raw, memory }));
  assert.equal(again.snapshot().state, 'OPEN');
  await again.close();
});

/** Static read of the current durable head: no boot, so nothing pending can be rewritten to unknown here. */
function durableSafety(root: string, keys: KeySet): { ingressCount: number; unknownCount: number; reserved: number } {
  const authority = LocalSqliteAuthority.open(authorityConfig(root));
  try {
    const capacity = AnchoredVault.inspectCapacity({ authority, vaultId: VAULT_ID, maxCalls: MAX_CALLS,
      keys: { version: 2, keyEpoch: keys.keyEpoch, storageDEK: Buffer.from(keys.storageDEK), ingressKey: Buffer.from(keys.ingressKey) } });
    assert.equal(capacity.status, 'ACTIVE'); assert(capacity.safety);
    return { ingressCount: capacity.safety.ingressCount, unknownCount: capacity.safety.unknownCount, reserved: capacity.safety.reserved };
  } finally { authority.close(); }
}
