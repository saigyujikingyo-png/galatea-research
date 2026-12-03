import { makeTestLeaf } from './fixtures/ephemeral-tls.ts';
const testTLS = makeTestLeaf('localhost');
import assert from 'node:assert/strict';
import { randomBytes, randomUUID, X509Certificate } from 'node:crypto';
import { mkdtempSync } from 'node:fs';
import type { ClientRequest, IncomingMessage, OutgoingHttpHeaders, ServerResponse } from 'node:http';
import { createServer, request } from 'node:https';
import type { AddressInfo } from 'node:net';
import { tmpdir } from 'node:os';
import { performance } from 'node:perf_hooks';
import { join } from 'node:path';
import type { Duplex } from 'node:stream';
import { test } from 'node:test';
import type { TestContext } from 'node:test';
import { AnchoredVault } from '../src/anchored-vault.ts';
import type { AnchoredFault } from '../src/anchored-vault.ts';
import { generateKeySet } from '../src/anchored-codec.ts';
import { LocalSqliteAuthority } from '../src/local-sqlite-authority.ts';
import type { AuthorityTransaction } from '../src/local-sqlite-authority.ts';
import { createLinuxMemoryAdmission } from '../src/linux-memory-admission.ts';
import { bindLivePortForHost, CHAT_HTTP_LIMITS, createChatHttpService } from '../src/chat-http-service.ts';
import type { ChatHttpService } from '../src/chat-http-service.ts';
import type { LiveBinding, LivePort } from '../src/chat-live-transport.ts';
import { createAnchoredLiveChoiceReceiptContext, createAnchoredLiveChoiceWorker, createAnchoredPublishedMemoryLiveChoiceHost,
  createAnchoredPublishedMemoryLiveDeliveryHost } from '../src/anchored-published-memory-live-choice-host.ts';
import type { AnchoredPublishedMemoryLiveDeliveryConfig, AnchoredPublishedMemoryLiveDeliveryHost } from '../src/anchored-published-memory-live-choice-host.ts';
import type { RawTextPort } from '../src/raw-text-http.ts';
import { createRawTextHttpPortWithDiagnostics } from '../src/raw-text-http.ts';
import { createLiveChoiceHostWithPublishedMemory, createManualLiveChoiceClock } from '../src/live-choice-host.ts';
import { InteractionResources, RequestBudget } from '../src/interaction.ts';
import type { WorkingStateSlots } from '../src/private-working-state.ts';
import { createLiveChoiceReceiptContext } from '../src/live-choice-receipt-context.ts';
import type { ReceiptContextEntry } from '../src/live-choice-receipt-context.ts';
import type { AnchoredLiveChoiceReceiptContext } from '../src/anchored-published-memory-live-choice-host.ts';
import { claim, publish } from './retrieval-fixtures.ts';

// Public synthetic fixture copied verbatim from the existing chat transport author test. NEVER DEPLOY.
const CERT = testTLS.certificate;
const KEY = testTLS.key;
const CERT_FINGERPRINT = testTLS.fingerprint;
const who = { tenantId: 'synthetic-delivery', subjectId: 'subject', personaId: 'synthetic', relationshipId: 'test' };
const slots = (patch: Partial<WorkingStateSlots> = {}): WorkingStateSlots => ({ goal: null, adoptedConclusion: null, openQuestion: null, nextStep: null, ...patch });
const choice = (value: string, text?: string) => JSON.stringify({ version: 1, choice: value, ...(text === undefined ? {} : { text }) });
const UUID = /^[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}$/;
type RawInput = Parameters<RawTextPort['generate']>[0];
type Offer = Parameters<LivePort['offerPublicText']>[0];
type Json = Record<string, unknown>;

/** Native durable authority/vault with synthetic data. Fake ports below test local boundary failures;
 * actual positive ACK evidence is separately exercised through native HTTPS/SSE and the real handler. */
function fixture(t: TestContext, options: { service?: ChatHttpService; disclosure?: 'NONE' | 'BOUND_ROUTE'; timeoutMs?: number;
  httpRaw?: RawTextPort; onHostClock?: () => void; expiryPath?: 'ancestor' | 'artifact' } = {}) {
  const directory = mkdtempSync(join(tmpdir(), 'galatea-live-delivery-author-'));
  const authority = LocalSqliteAuthority.create({ directory: join(directory, 'authority'), authorityId: 'synthetic', custodyDomain: 'authority' });
  let wall = 100_000, mono = 100, fault: ((point: AnchoredFault) => void) | undefined;
  const hostTime = createManualLiveChoiceClock(mono);
  let onWall: (() => void) | undefined, beforeSend: ((input: RawInput) => void) | undefined;
  const wallTime = createManualLiveChoiceClock(wall, () => onWall?.());
  const config = { directory: join(directory, 'vault'), vaultId: 'synthetic', identity: 'synthetic', storageDomain: 'vault', authority, keys: generateKeySet() };
  const vaultOptions = { clock: { wall: wallTime.sample, monotonic: () => mono }, fault: (point: AnchoredFault) => fault?.(point) };
  let vault = AnchoredVault.create(config, 16, vaultOptions);
  const initial = vault.store.ensureScope(who);
  const scope = options.expiryPath === 'artifact' ? vault.store.setLearningConsent(initial, true) : initial;
  const root = vault.store.acceptEvent(scope, { source: 'synthetic', eventKey: 'root', evidence: {
    speakerId: who.subjectId, speakerRole: 'subject', mode: 'self_report', selectedText: 'SYNTHETIC_ROOT', occurredAt: null,
  } });
  const short = publish(vault.store, scope, [root], { ...claim, statement: 'SYNTHETIC_PRIVATE_MEMORY', validTo: 100_100 });
  const ref = options.expiryPath ? publish(vault.store, scope, [options.expiryPath === 'ancestor' ? short : root], claim) : short;
  const active = () => {
    if (options.expiryPath !== 'artifact') return vault.store.beginRun(scope);
    const child = publish(vault.store, scope, [short], claim);
    const job = vault.store.beginJob(scope, [child], 'training'), lease = vault.store.claimLease(scope, job.id);
    const artifact = vault.store.registerArtifact(scope, job.id, lease.token, { sha256: 'a'.repeat(64), implementation: 'synthetic-only' });
    return vault.store.activateArtifact(scope, artifact.id);
  };
  let run = active(), answer = choice('REST'), rawHook: ((input: RawInput) => unknown) | undefined;
  let rawCalls = 0, offers = 0, sharedCloses = 0;
  let offerHook: ((input: Offer, binding: LiveBinding) => unknown) | undefined;
  let receiptHook: ((id: string, binding: LiveBinding) => unknown) | undefined;
  const offered: Offer[] = [];
  const raw: RawTextPort = { generate(input) {
    assert.deepEqual(vault.requestReceipt(input.requestId), { state: 'pending', reserved: false, deliveryId: null });
    beforeSend?.(input);
    if (options.httpRaw) return options.httpRaw.generate(input);
    if (input.validateBeforeSend() !== true) return Promise.reject(Error('SYNTHETIC_SEND_REFUSAL'));
    rawCalls++; assert.equal(vault.requestReceipt(input.requestId)?.reserved, true);
    return rawHook ? rawHook(input) as Promise<string> : Promise.resolve(answer);
  } };
  const admission = createLinuxMemoryAdmission({ minimumAvailableBytes: 1024, maxSampleAgeMs: 1000 }, {
    platform: 'linux', clock: () => mono, readMeminfo: () => 'MemTotal: 100000 kB\nMemAvailable: 100000 kB\n',
  });
  const memory = { check: admission.check, snapshot: admission.snapshot, close: () => { sharedCloses++; admission.close(); } };
  const makeWorker = () => createAnchoredLiveChoiceWorker({ vault, raw, memory, limits: { total: 16, hourly: 16, daily: 16 }, clock: () => mono });
  let worker = makeWorker();
  const hosts: AnchoredPublishedMemoryLiveDeliveryHost[] = [];
  const fakeService = (): ChatHttpService => ({ handler: () => {}, owner: {
    issuePairingCode: () => ({ code: 'synthetic', validForMs: 1 }), revokeSessions: () => {}, close: () => { sharedCloses++; },
    bindLive(input) {
      const binding = Object.freeze({ run: input.run, routeLease: input.routeLease, serverEpoch: randomUUID(), roomEpoch: randomUUID(), senderId: 'sender', channelId: 'channel' });
      let last: Offer | null = null;
      return Object.freeze({ binding: () => binding, takeInput: () => null,
        offerPublicText(value: Offer) {
          offers++; offered.push(value); last = value;
          assert.equal(input.readCurrent(binding, 'OUTPUT').kind, 'current');
          return (offerHook ? offerHook(value, binding) : { kind: 'UNKNOWN', serverEpoch: binding.serverEpoch, roomEpoch: binding.roomEpoch, operationId: value.operationId }) as ReturnType<LivePort['offerPublicText']>;
        },
        receipt(id: string) {
          return (receiptHook ? receiptHook(id, binding) : last?.operationId === id
            ? { kind: 'UNKNOWN', serverEpoch: binding.serverEpoch, roomEpoch: binding.roomEpoch, operationId: id } : null) as ReturnType<LivePort['receipt']>;
        }, fence: () => {}, close: () => {},
      });
    },
  } });
  const makeConfig = (service = fakeService()): AnchoredPublishedMemoryLiveDeliveryConfig => ({ worker, run, identity: who, service,
    route: { lease: 'synthetic-route', senderId: 'sender', channelId: 'channel', decide: true, takeInput: false, express: true },
    contextGrant: { purpose: 'PUBLISHED_MEMORY_FOR_EXPLICIT_LIVE_CHOICE', refs: [ref], read: true, choiceUse: true,
      ...(options.disclosure === undefined ? {} : { disclosure: options.disclosure }) },
    timeoutMs: options.timeoutMs ?? 1000, clock: options.onHostClock ? () => { options.onHostClock!(); return mono; } : hostTime.read,
  });
  const makeHost = (service?: ChatHttpService) => {
    const host = createAnchoredPublishedMemoryLiveDeliveryHost(makeConfig(service)); hosts.push(host); return host;
  };
  const host = makeHost(options.service);
  t.after(() => { for (const item of hosts) item.close(); admission.close(); vault.close(); authority.close(); });
  return { host, ref, scope, config, authority, offered, makeHost, makeConfig, raw, memory,
    get vault() { return vault; }, get worker() { return worker; }, get rawCalls() { return rawCalls; },
    get offers() { return offers; }, get sharedCloses() { return sharedCloses; },
    answer: (value: string, text?: string) => { answer = choice(value, text); },
    rawHook: (value: (input: RawInput) => unknown) => { rawHook = value; },
    beforeSend: (value?: (input: RawInput) => void) => { beforeSend = value; },
    onWall: (value?: () => void) => { onWall = value; },
    offerHook: (value: (input: Offer, binding: LiveBinding) => unknown) => { offerHook = value; },
    receiptHook: (value: (id: string, binding: LiveBinding) => unknown) => { receiptHook = value; },
    fault: (value: ((point: AnchoredFault) => void) | undefined) => { fault = value; },
    advance: (delta: number) => { wall += delta; mono += delta; wallTime.advanceTo(wall); hostTime.advanceTo(mono); },
    advanceDeadline: (delta = 2000) => { mono += delta; hostTime.advanceTo(mono); },
    reopen: () => {
      for (const item of hosts) item.close(); vault.close(); fault = undefined;
      vault = AnchoredVault.open(config, 16, vaultOptions); run = vault.store.beginRun(vault.store.scope(scope.id)); worker = makeWorker(); return makeHost();
    },
  };
}
type Fixture = ReturnType<typeof fixture>;
async function enter(f: Fixture, selected = f.host.select(slots())) {
  f.answer('ENTER'); assert.equal((await f.host.consider({ requestId: 'enter', selection: selected })).kind, 'DECIDED');
  f.answer('PUBLIC_TEXT', 'SYNTHETIC_PUBLIC_' + 'full text '.repeat(40)); return selected;
}
function ackFact(id: string, binding: LiveBinding) {
  return { kind: 'CLIENT_REPORTED_RECEIVED', serverEpoch: binding.serverEpoch, roomEpoch: binding.roomEpoch, operationId: id };
}

test('new public and old no-output factories remain separate closed opt-in surfaces', t => {
  const f = fixture(t), config = f.makeConfig();
  assert.ok(Object.isFrozen(f.host)); assert.equal(typeof f.host.reconcileReceipt, 'function');
  assert.throws(() => createAnchoredPublishedMemoryLiveDeliveryHost({ ...config, route: { ...config.route, express: false } } as never), /INVALID_CONFIG/);
  assert.throws(() => createAnchoredPublishedMemoryLiveChoiceHost(config as never), /INVALID_CONFIG/);
  assert.throws(() => createAnchoredPublishedMemoryLiveDeliveryHost({ ...config, raw: f.raw } as never), /INVALID_CONFIG/);
  const old = createAnchoredPublishedMemoryLiveChoiceHost({ ...f.makeConfig(), route: { ...config.route, express: false } });
  assert.equal('reconcileReceipt' in old, false); old.close();
  for (const id of ['', '\n', 'x'.repeat(129), '\ud800'])
    assert.deepEqual(f.host.reconcileReceipt(id), { kind: 'UNKNOWN', code: 'INVALID_REQUEST' });
  assert.equal(f.rawCalls, 0); assert.equal(f.sharedCloses, 0);
});

test('non-UUID request maps once to UUID delivery after one claim/reserve and complete full text', async t => {
  const f = fixture(t), selection = await enter(f); let seenTaken = false;
  f.offerHook((input, binding) => {
    seenTaken = true; assert.deepEqual(f.vault.requestReceipt('request-A'), { state: 'taken', reserved: true, deliveryId: input.operationId });
    return { kind: 'UNKNOWN', serverEpoch: binding.serverEpoch, roomEpoch: binding.roomEpoch, operationId: input.operationId };
  });
  const result = await f.host.consider({ requestId: 'request-A', selection });
  assert.equal(result.kind, 'DECIDED'); assert.equal(seenTaken, true); assert.equal(f.offers, 1);
  assert.match(f.offered[0]!.operationId, UUID); assert.ok(f.offered[0]!.text.length > 160);
  assert.equal(f.vault.reserved, 2); assert.equal(f.rawCalls, 2);
  assert.deepEqual(await f.host.consider({ requestId: 'request-A', selection }), { kind: 'NOT_STARTED', code: 'INTERACTION_TERMINATED' });
  assert.equal(f.rawCalls, 2); assert.equal(f.offers, 1);
  const head = f.vault.head;
  assert.equal(f.host.reconcileReceipt('request-A').kind, 'UNCHANGED');
  assert.deepEqual(f.host.reconcileReceipt('missing'), { kind: 'UNCHANGED', receipt: null }); assert.deepEqual(f.vault.head, head);
});

test('strict NOT_SENT and CONFLICT consume to unknown but still report the valid choice', async t => {
  for (const kind of ['NOT_SENT', 'CONFLICT'] as const) await t.test(kind, async t => {
    const f = fixture(t), selection = await enter(f);
    f.offerHook((input, binding) => kind === 'NOT_SENT' ? { kind, code: 'NOT_CONNECTED' }
      : { kind, serverEpoch: binding.serverEpoch, roomEpoch: binding.roomEpoch, operationId: input.operationId });
    const result = await f.host.consider({ requestId: 'refused', selection });
    assert.equal(result.kind, 'DECIDED'); if (result.kind === 'DECIDED') assert.equal(result.delivery?.kind, kind);
    assert.equal(f.vault.requestReceipt('refused')?.state, 'unknown'); assert.equal(f.offers, 1);
    f.receiptHook(ackFact); assert.equal(f.host.reconcileReceipt('refused').kind, 'UNCHANGED');
  });
});

test('entered throw, malformed refusal and foreign result remain taken without exposing details', async t => {
  const cases = [() => { throw Error('SYNTHETIC_PRIVATE_FAILURE'); }, () => ({ kind: 'NOT_SENT', code: 'CLOSED', body: 'SYNTHETIC_PRIVATE_FAILURE' }),
    (input: Offer, binding: LiveBinding) => ({ ...ackFact(input.operationId, binding), roomEpoch: randomUUID() })];
  for (const [index, answer] of cases.entries()) await t.test(String(index), async t => {
    const f = fixture(t), selection = await enter(f); f.offerHook(answer);
    assert.deepEqual(await f.host.consider({ requestId: 'unjudgeable', selection }), { kind: 'UNKNOWN', cycleId: 'unjudgeable', code: 'DELIVERY_UNAVAILABLE' });
    assert.equal(f.vault.requestReceipt('unjudgeable')?.state, 'taken'); assert.equal(f.offers, 1);
  });
});

test('close at ready or taken commit prevents any offer and cannot refund consumption', async t => {
  for (const stopAt of [1, 2]) await t.test(String(stopAt), async t => {
    const f = fixture(t), selection = await enter(f); let commits = 0;
    f.rawHook(() => { f.fault(point => { if (point === 'stage-written' && ++commits === stopAt) f.host.close(); }); return Promise.resolve(choice('PUBLIC_TEXT', 'SYNTHETIC')); });
    assert.deepEqual(await f.host.consider({ requestId: 'closed-before-offer', selection }), { kind: 'UNKNOWN', cycleId: 'closed-before-offer', code: 'CLOSED' });
    assert.equal(f.offers, 0); assert.equal(f.vault.requestReceipt('closed-before-offer')?.state, 'unknown'); assert.equal(f.vault.reserved, 2);
  });
});

test('ready and taken PREPARED faults preserve original poison without an offer or invented receipt', async t => {
  for (const target of ['ready', 'taken', 'timeout-before-ready'] as const) await t.test(target, async t => {
    // This durability oracle controls dispatch time; native timeout/cancellation cases keep their real timers.
    let dispatchAt = 0;
    t.mock.timers.enable({ apis: ['setTimeout'] });
    t.mock.method(performance, 'now', () => dispatchAt);
    const terminal = AnchoredVault.prototype.terminal;
    let targetVault: AnchoredVault | undefined, phase: Parameters<AnchoredVault['terminal']>[1] | null = null;
    const transitions: string[] = [], prepared: string[] = [];
    t.mock.method(AnchoredVault.prototype, 'terminal', function(this: AnchoredVault, ...args: Parameters<AnchoredVault['terminal']>): void {
      if (this !== targetVault || args[0] !== 'prepared') return Reflect.apply(terminal, this, args);
      phase = args[1]; transitions.push(phase);
      try { return Reflect.apply(terminal, this, args); } finally { phase = null; }
    });
    const f = fixture(t); targetVault = f.vault;
    const selection = await enter(f); let injections = 0, reservedAtDispatch = 0;
    const faultAt = target === 'taken' ? 'taken' : 'ready';
    f.rawHook(() => {
      reservedAtDispatch = f.vault.reserved;
      f.fault(point => {
        if (point !== 'prepared') return;
        assert.notEqual(phase, null); prepared.push(phase!);
        // A timeout's unknown cleanup is not the intended ready/taken write.
        if (phase === faultAt) { injections++; throw Error('SYNTHETIC_PREPARED'); }
      });
      if (target === 'timeout-before-ready') dispatchAt += 1001; // Original 1,000 ms dispatch budget, no wall-clock sleep.
      return Promise.resolve(choice('PUBLIC_TEXT', 'SYNTHETIC'));
    });
    const result = await f.host.consider({ requestId: 'prepared', selection });
    const timedOut = target === 'timeout-before-ready';
    assert.deepEqual(transitions, timedOut ? ['unknown'] : target === 'ready' ? ['ready', 'unknown'] : ['ready', 'taken', 'unknown']);
    assert.deepEqual(prepared, timedOut ? ['unknown'] : target === 'ready' ? ['ready'] : ['ready', 'taken']);
    assert.equal(injections, timedOut ? 0 : 1); assert.equal(reservedAtDispatch, 2); assert.equal(f.rawCalls, 2);
    assert.deepEqual(result, { kind: 'UNKNOWN', cycleId: 'prepared', code: timedOut ? 'TIMEOUT' : 'DURABLE_WRITE_FAILED' });
    assert.equal(f.offers, 0);
    if (timedOut) {
      assert.deepEqual(f.vault.requestReceipt('prepared'), { state: 'unknown', reserved: true, deliveryId: null });
      assert.equal(f.authority.inspect(f.config.vaultId)?.status, 'ACTIVE');
    } else {
      assert.throws(() => f.vault.requestReceipt('prepared'), /ANCHOR_UNAVAILABLE/);
      assert.equal(f.authority.inspect(f.config.vaultId)?.status, 'PREPARED');
    }
  });
});

test('private NONE never authorizes public disclosure, and TTL after taken stops before offer', async t => {
  for (const expiry of [false, true]) await t.test(String(expiry), async t => {
    const f = fixture(t, expiry ? { disclosure: 'BOUND_ROUTE' } : {}), selection = await enter(f, f.host.select(slots({ goal: f.ref })));
    if (expiry) {
      let commits = 0;
      f.rawHook(() => { f.fault(point => { if (point === 'finalized' && ++commits === 2) f.advance(100); }); return Promise.resolve(choice('PUBLIC_TEXT', 'SYNTHETIC')); });
    }
    assert.equal((await f.host.consider({ requestId: 'private', selection })).kind, 'UNKNOWN');
    assert.equal(f.offers, 0); assert.equal(f.vault.requestReceipt('private')?.state, 'unknown');
  });
});

test('strict original-port receipt decoding rejects foreign/accessor facts without upgrade', async t => {
  const f = fixture(t), selection = await enter(f); await f.host.consider({ requestId: 'receipt', selection });
  let accessed = 0;
  for (const fake of [(id: string, b: LiveBinding) => ({ ...ackFact(id, b), serverEpoch: randomUUID() }),
    (id: string, b: LiveBinding) => ({ ...ackFact(id, b), operationId: randomUUID() }),
    () => ({ get kind() { accessed++; return 'CLIENT_REPORTED_RECEIVED'; } })]) {
    f.receiptHook(fake); const head = f.vault.head;
    assert.deepEqual(f.host.reconcileReceipt('receipt'), { kind: 'UNKNOWN', code: 'INVALID_RECEIPT' }); assert.deepEqual(f.vault.head, head);
  }
  assert.equal(accessed, 0); assert.equal(f.vault.requestReceipt('receipt')?.state, 'taken');
});

test('recursive reconcile/consider and repeated close fence the active reconciliation only', async t => {
  for (const action of ['reconcile', 'consider', 'close'] as const) await t.test(action, async t => {
    const f = fixture(t), selection = await enter(f); await f.host.consider({ requestId: 'receipt', selection });
    let nested: unknown;
    if (action === 'close') f.host.close();
    f.receiptHook((id, binding) => {
      if (action === 'reconcile') nested = f.host.reconcileReceipt('receipt');
      else if (action === 'consider') nested = f.host.consider({ requestId: 'reentrant', selection });
      else f.host.close();
      return ackFact(id, binding);
    });
    assert.deepEqual(f.host.reconcileReceipt('receipt'), { kind: 'UNKNOWN', code: 'CURRENTNESS' });
    if (action === 'reconcile') assert.deepEqual(nested, { kind: 'UNKNOWN', code: 'BUSY' });
    if (action === 'consider') assert.deepEqual(await nested, { kind: 'NOT_STARTED', code: 'BUSY' });
    assert.equal(f.vault.requestReceipt('receipt')?.state, 'taken'); assert.equal(f.vault.requestReceipt('reentrant'), null);
  });
});

test('new port has no old attempt record; pending witness stays held after close/reconcile', async t => {
  const f = fixture(t), selection = await enter(f);
  await f.host.consider({ requestId: 'receipt', selection });
  const second = f.makeHost(); assert.equal(second.reconcileReceipt('receipt').kind, 'UNCHANGED');
  const other = second.select(slots());
  // Exercise explicit cancellation after dispatch, not a wall-time deadline on normal durable setup.
  let rawEntered = false, markDispatched!: () => void;
  const dispatched = new Promise<void>(resolve => { markDispatched = resolve; });
  f.rawHook(() => {
    rawEntered = true; markDispatched();
    return { then(resolve: (v: string) => void) { resolve(choice('SILENT')); } };
  });
  const pending = f.host.consider({ requestId: 'unsupported', selection });
  await Promise.race([dispatched, pending.then(() => { throw Error('SYNTHETIC_RAW_NOT_DISPATCHED'); })]);
  assert.equal(rawEntered, true); f.host.close();
  assert.equal((await pending).kind, 'UNKNOWN');
  assert.equal(f.host.snapshot().actualPending, true); assert.equal(f.host.reconcileReceipt('receipt').kind, 'UNCHANGED');
  assert.equal(f.host.snapshot().actualPending, true);
  assert.deepEqual(await second.consider({ requestId: 'later', selection: other }), { kind: 'NOT_STARTED', code: 'BUSY' });
  assert.equal(f.rawCalls, 3);
  assert.equal(f.sharedCloses, 0); assert.equal(f.vault.requestReceipt('later'), null);
});

type Creds = { cookie: string; csrf: string; epoch: string };
type Reply = { status: number; body: Json; headers: IncomingMessage['headers'] };
/** Native synthetic loopback TLS + actual HTTP handler. The only tap is an explicit response-write fault. */
async function httpFixture(t: TestContext, passive = true) {
  assert.equal(new X509Certificate(CERT).fingerprint256, CERT_FINGERPRINT);
  const server = createServer({ key: KEY, cert: CERT }), sockets = new Set<Duplex>(), requests = new Set<ClientRequest>();
  server.on('connection', socket => { sockets.add(socket); socket.once('close', () => sockets.delete(socket)); });
  await new Promise<void>((resolve, reject) => { server.once('error', reject); server.listen(0, '127.0.0.1', resolve); });
  const port = (server.address() as AddressInfo).port, origin = `https://localhost:${port}`;
  let clockHook: (() => void) | undefined;
  const transportClock = createManualLiveChoiceClock(100, () => clockHook?.());
  const service = createChatHttpService({ publicOrigin: origin, sender: { id: 'sender', displayName: 'Synthetic' }, channel: { id: 'channel', displayName: 'Synthetic' },
    clock: Object.freeze({ wall: () => 100_000, monotonic: passive ? transportClock.sample : () => transportClock.sample() }) });
  const f = fixture(t, { service, disclosure: 'BOUND_ROUTE' });
  const tap = { fail: false, pressure: false, attempts: 0, writes: 0 };
  server.on('request', (req, res) => {
    if (req.url?.startsWith('/api/live/events')) {
      const original = res.write as unknown as (this: ServerResponse, ...args: unknown[]) => boolean;
      res.write = function (this: ServerResponse, ...args: unknown[]) {
        const text = typeof args[0] === 'string' ? args[0] : Buffer.from(args[0] as Uint8Array).toString('utf8');
        if (!text.includes('"kind":"PUBLIC_TEXT"')) return Reflect.apply(original, this, args);
        tap.attempts++; if (tap.fail) throw Error('SYNTHETIC_WRITE_FAILURE');
        const sent = Reflect.apply(original, this, args); tap.writes++; return tap.pressure ? false : sent;
      } as ServerResponse['write'];
    }
    service.handler(req, res);
  });
  t.after(async () => {
    service.owner.close(); for (const req of requests) req.destroy(); for (const socket of sockets) socket.destroy();
    await new Promise<void>(resolve => server.close(() => resolve()));
  });
  const headers = (method: 'GET' | 'POST', creds?: Creds, payload?: Buffer): OutgoingHttpHeaders => ({ Host: `localhost:${port}`,
    ...(method === 'POST' ? { Origin: origin, 'Content-Type': 'application/json', 'Content-Length': String(payload?.length ?? 0) } : {}),
    ...(creds ? { Cookie: creds.cookie, 'X-CSRF-Token': creds.csrf } : {}) });
  const options = (method: 'GET' | 'POST', path: string, h: OutgoingHttpHeaders) => ({ hostname: '127.0.0.1', port, servername: 'localhost', ca: CERT,
    rejectUnauthorized: true, agent: false as const, method, path, headers: h });
  function call(method: 'GET' | 'POST', path: string, creds?: Creds, body?: unknown): Promise<Reply> {
    const payload = body === undefined ? Buffer.alloc(0) : Buffer.from(JSON.stringify(body));
    return new Promise((resolve, reject) => {
      const req = request(options(method, path, headers(method, creds, payload)), res => {
        const chunks: Buffer[] = []; res.on('data', (chunk: Buffer) => chunks.push(chunk)); res.on('error', reject);
        res.once('end', () => { try { resolve({ status: res.statusCode ?? 0, body: JSON.parse(Buffer.concat(chunks).toString('utf8')) as Json, headers: res.headers }); } catch (error) { reject(error); } });
      });
      requests.add(req); req.once('close', () => requests.delete(req)); req.on('error', reject); req.end(payload);
    });
  }
  const credsOf = (reply: Reply): Creds => { assert.equal(reply.status, 200); return {
    cookie: reply.headers['set-cookie']![0]!.split(';')[0]!, csrf: String(reply.body.csrfToken), epoch: String(reply.body.serverEpoch),
  }; };
  const login = async () => { const anon = credsOf(await call('GET', '/api/session'));
    return credsOf(await call('POST', '/api/session', anon, { version: 1, pairingCode: service.owner.issuePairingCode().code })); };
  const events = (creds: Creds) => new Promise<{ next(): Promise<Json>; frames: Json[] }>((resolve, reject) => {
    const req = request(options('GET', `/api/live/events?serverEpoch=${creds.epoch}`, { ...headers('GET', creds), Accept: 'text/event-stream' }), res => {
      assert.equal(res.statusCode, 200); const frames: Json[] = [], waiters = new Set<() => void>(); let buffer = '', cursor = 0, ended = false;
      res.setEncoding('utf8'); res.on('data', (chunk: string) => {
        buffer += chunk;
        for (let at = buffer.indexOf('\n\n'); at >= 0; at = buffer.indexOf('\n\n')) {
          const frame = buffer.slice(0, at); buffer = buffer.slice(at + 2);
          if (frame.startsWith('data: ')) frames.push(JSON.parse(frame.slice(6)) as Json);
        }
        for (const waiter of waiters) waiter();
      });
      const finish = () => { ended = true; for (const waiter of waiters) waiter(); };
      res.on('error', finish); res.once('end', finish); res.once('close', finish);
      resolve({ frames, next: () => new Promise<Json>((ok, fail) => {
        const done = () => { clearTimeout(timer); waiters.delete(attempt); };
        const attempt = () => { if (cursor < frames.length) { done(); ok(frames[cursor++]!); } else if (ended) { done(); fail(Error('SYNTHETIC_STREAM_ENDED')); } };
        const timer = setTimeout(() => { done(); fail(Error('SYNTHETIC_FRAME_DEADLINE')); }, 2000); waiters.add(attempt); attempt();
      }) });
    });
    requests.add(req); req.once('close', () => requests.delete(req)); req.on('error', reject); req.end();
  });
  return { f, tap, service, call, login, events, transportClock, clockHook: (hook: (() => void) | undefined) => { clockHook = hook; } };
}
function ackPayload(frame: Json) { return { version: 1, serverEpoch: frame.serverEpoch, roomEpoch: frame.roomEpoch,
  streamId: frame.streamId, operationId: frame.operationId, ackNonce: frame.ackNonce }; }

test('real HTTP ACK rejects each wrong binding; accepted fact reconciles after TTL/selection change and close', async t => {
  const h = await httpFixture(t), { f } = h, creds = await h.login(), other = await h.login(), sse = await h.events(creds);
  const ready = await sse.next(); assert.equal(ready.kind, 'READY');
  const selection = await enter(f, f.host.select(slots({ goal: f.ref })));
  const decided = await f.host.consider({ requestId: 'request-A', selection }); assert.equal(decided.kind, 'DECIDED');
  const frame = await sse.next(); assert.equal(frame.kind, 'PUBLIC_TEXT'); assert.equal(frame.operationId, f.vault.requestReceipt('request-A')?.deliveryId);
  const payload = ackPayload(frame);
  for (const patch of [{ serverEpoch: randomUUID() }, { roomEpoch: randomUUID() }, { streamId: randomUUID() },
    { operationId: randomUUID() }, { ackNonce: randomBytes(32).toString('base64url') }]) {
    assert.notEqual((await h.call('POST', '/api/live/acks', creds, { ...payload, ...patch })).status, 200);
    assert.equal(f.host.reconcileReceipt('request-A').kind, 'UNCHANGED'); assert.equal(f.vault.requestReceipt('request-A')?.state, 'taken');
  }
  assert.notEqual((await h.call('POST', '/api/live/acks', other, payload)).status, 200);
  assert.equal((await h.call('POST', '/api/live/acks', creds, payload)).status, 200);
  assert.equal(f.vault.requestReceipt('request-A')?.state, 'taken', 'HTTP success is RAM-only before explicit reconciliation');
  assert.equal(f.makeHost().reconcileReceipt('request-A').kind, 'UNCHANGED', 'a different port has no original ACK evidence');
  f.host.select(slots()); f.advance(101); f.host.close();
  const receipt = f.host.reconcileReceipt('request-A'); assert.equal(receipt.kind, 'ACKNOWLEDGED');
  assert.equal(Object.isFrozen(receipt), true); if (receipt.kind === 'ACKNOWLEDGED') assert.equal(Object.isFrozen(receipt.receipt), true);
  const head = f.vault.head; assert.deepEqual(f.host.reconcileReceipt('request-A'), receipt); assert.deepEqual(f.vault.head, head);
  const reopened = f.reopen(); assert.equal(reopened.snapshot().state, 'AWAY'); assert.equal(reopened.reconcileReceipt('request-A').kind, 'ACKNOWLEDGED');
  f.vault.consumeFeedback(String(frame.operationId)); // First explicit feedback consumption remains available.
  assert.throws(() => f.vault.consumeFeedback(String(frame.operationId)), /DELIVERY_FEEDBACK_ALREADY_CONSUMED/);
  assert.equal(f.rawCalls, 2); assert.equal(h.tap.writes, 1);
});

test('actual accepted ACK then commit-close returns caller UNKNOWN while canonical acknowledged persists', async t => {
  const h = await httpFixture(t), { f } = h, creds = await h.login(), sse = await h.events(creds); await sse.next();
  const selection = await enter(f); await f.host.consider({ requestId: 'commit-close', selection }); const frame = await sse.next();
  assert.equal((await h.call('POST', '/api/live/acks', creds, ackPayload(frame))).status, 200);
  f.fault(point => { if (point === 'stage-written') f.host.close(); });
  assert.deepEqual(f.host.reconcileReceipt('commit-close'), { kind: 'UNKNOWN', code: 'CURRENTNESS' });
  assert.equal(f.vault.requestReceipt('commit-close')?.state, 'acknowledged'); f.fault(undefined);
  assert.equal(f.host.reconcileReceipt('commit-close').kind, 'ACKNOWLEDGED'); assert.equal(f.rawCalls, 2);
});

test('actual write throw and backpressure preserve consumed unknown facts without retry', async t => {
  for (const failure of ['throw', 'pressure'] as const) await t.test(failure, async t => {
    const h = await httpFixture(t), { f } = h, creds = await h.login(), sse = await h.events(creds); await sse.next();
    const selection = await enter(f); h.tap.fail = failure === 'throw'; h.tap.pressure = failure === 'pressure';
    const result = await f.host.consider({ requestId: 'write', selection }); assert.equal(result.kind, 'DECIDED');
    assert.equal(f.vault.requestReceipt('write')?.state, 'taken'); assert.equal(h.tap.attempts, 1);
    assert.equal(f.host.reconcileReceipt('write').kind, 'UNCHANGED');
    if (failure === 'pressure') {
      const frame = await sse.next(); assert.equal((await h.call('POST', '/api/live/acks', creds, ackPayload(frame))).status, 200);
      assert.equal(f.host.reconcileReceipt('write').kind, 'ACKNOWLEDGED');
      const blocked = await f.host.consider({ requestId: 'blocked', selection });
      assert.equal(blocked.kind, 'DECIDED'); if (blocked.kind === 'DECIDED') assert.deepEqual(blocked.delivery, { kind: 'NOT_SENT', code: 'BUSY' });
      assert.equal(f.vault.requestReceipt('blocked')?.state, 'unknown'); assert.equal(h.tap.attempts, 1);
    }
  });
});

test('seven public write: last OUTPUT transaction cannot outlive its SSE session or the source backing its receipt', async context => {
  let lastRead = Infinity;
  for (const fault of ['none', 'session', 'receipt-source', 'no-passive-clock'] as const) await context.test(fault, async child => {
    const room = await httpFixture(child, fault !== 'no-passive-clock'), { f, tap } = room;
    const view = createAnchoredLiveChoiceReceiptContext(f.host), creds = await room.login(), sse = await room.events(creds);
    assert.equal((await sse.next()).kind, 'READY');
    const selection = await enter(f, f.host.select(slots({ goal: f.ref })));
    let watch = false, reads = 0, tripped = false;
    const transaction = f.authority.transaction.bind(f.authority);
    child.mock.method(f.authority, 'transaction', <T>(body: (tx: AuthorityTransaction) => T): T => {
      const value = transaction(body);
      if (watch && !tap.attempts && ++reads === lastRead) {
        if (fault === 'session') { room.transportClock.advanceTo(100 + CHAT_HTTP_LIMITS.authenticatedTtlMs); tripped = true; }
        if (fault === 'receipt-source') { f.advance(100); tripped = true; }
      }
      return value;
    });
    f.rawHook(() => { watch = true; return Promise.resolve('{"version":1,"option":"ASK","text":"Synthetic time-bound question"}'); });
    const result = await f.host.considerSeven({ requestId: 'terminal-output', selection, receiptContext: view }); watch = false;
    assert.equal(f.rawCalls, 2); assert.equal(f.vault.requestReceipt('terminal-output')?.reserved, true);
    if (fault === 'none') {
      assert.equal(result.kind, 'SELECTED'); assert.equal(tap.writes, 1); assert.equal((await sse.next()).kind, 'PUBLIC_TEXT');
      assert.ok(reads > 0); lastRead = reads;
    } else {
      if (fault !== 'no-passive-clock') assert.ok(tripped);
      assert.equal(tap.attempts, 0); assert.equal(tap.writes, 0);
      assert.ok(result.kind === 'UNKNOWN' || (result.kind === 'SELECTED' && result.delivery?.kind === 'NOT_SENT'));
      assert.equal(f.vault.requestReceipt('terminal-output')?.state, 'unknown');
    }
  });
});

test('seven direct host rejects an unissued inbox selection before executing either callback', async context => {
  const harness = fixture(context, { service: nativeService(context) }), selection = await enter(harness);
  let foreignReads = 0;
  const inbox = Object.freeze({ validateCurrent() { foreignReads++; return true; }, takeInput(): never { foreignReads++; throw Error('UNISSUED_SELECTION'); } });
  const result = await harness.host.considerSeven({ requestId: 'foreign-ticket', selection, inbox });
  assert.deepEqual(result, { kind: 'NOT_STARTED', code: 'AUTHORITY_DENIED' });
  assert.equal(foreignReads, 0); assert.equal(harness.rawCalls, 1); assert.equal(harness.vault.requestReceipt('foreign-ticket'), null);
});

test('seven public choice cannot delegate the timed write to an unattested port adapter', async context => {
  const harness = fixture(context), selection = await enter(harness);
  harness.rawHook(() => Promise.resolve('{"version":1,"option":"SPEAK","text":"Synthetic adapter denial"}'));
  const result = await harness.host.considerSeven({ requestId: 'unattested-port', selection });
  assert.deepEqual(result, { kind: 'UNKNOWN', code: 'DELIVERY_UNAVAILABLE', cycleId: 'unattested-port' });
  assert.equal(harness.rawCalls, 2); assert.equal(harness.offers, 0); assert.equal(harness.vault.requestReceipt('unattested-port')?.state, 'unknown');
});

test('source revocation inside the real last OUTPUT clock prevents any frame', async t => {
  const h = await httpFixture(t), { f } = h, creds = await h.login(), sse = await h.events(creds); await sse.next();
  const selection = await enter(f, f.host.select(slots({ goal: f.ref })));
  h.clockHook(() => { h.clockHook(undefined); f.vault.store.revoke(f.scope, f.ref); });
  assert.equal((await f.host.consider({ requestId: 'revoked', selection })).kind, 'UNKNOWN');
  assert.equal(h.tap.attempts, 0); assert.equal(f.vault.requestReceipt('revoked')?.state, 'unknown');
});

test('accepted RAM ACK lost on reopen remains unknown and cannot be replayed or upgraded', async t => {
  const h = await httpFixture(t), { f } = h, creds = await h.login(), sse = await h.events(creds); await sse.next();
  const selection = await enter(f); await f.host.consider({ requestId: 'lost-ack', selection }); const frame = await sse.next();
  assert.equal((await h.call('POST', '/api/live/acks', creds, ackPayload(frame))).status, 200);
  const reopened = f.reopen(); assert.equal(f.vault.requestReceipt('lost-ack')?.state, 'unknown');
  assert.equal(reopened.reconcileReceipt('lost-ack').kind, 'UNCHANGED');
  assert.equal((await reopened.consider({ requestId: 'lost-ack', selection: reopened.select(slots()) })).kind, 'NOT_STARTED');
  assert.equal(f.rawCalls, 2); assert.equal(h.tap.attempts, 1);
});

function nativeService(t: TestContext) {
  const service = createChatHttpService({ publicOrigin: 'https://synthetic-receipts.invalid',
    sender: { id: 'sender', displayName: 'Synthetic' }, channel: { id: 'channel', displayName: 'Synthetic' } });
  t.after(() => service.owner.close());
  return service;
}
function previous(context: AnchoredLiveChoiceReceiptContext) {
  const view = context.read();
  assert(view.kind === 'AVAILABLE');
  assert.equal(view.entries.length, 1);
  return view.entries[0]!;
}
function fixtureText(value: unknown): string {
  assert.ok(typeof value === 'string', 'Expected a text-only fixture message.');
  return value;
}

function receiptMessage(input: RawInput): string | undefined {
  const message = input.messages.find(message => message.role === 'user' && fixtureText(message.content).includes('"purpose":"previous-live-choice-receipt"'));
  return message === undefined ? undefined : fixtureText(message.content);
}

test('native next-cycle receipt separates the original offer, client ACK and explicit durable reconciliation', async t => {
  const h = await httpFixture(t), { f } = h, context = createAnchoredLiveChoiceReceiptContext(f.host);
  const client = await h.login(), stream = await h.events(client);
  assert.equal((await stream.next()).kind, 'READY');
  const selection = await enter(f);
  assert.equal(previous(context).choice, 'ENTER');
  const result = await f.host.consider({ requestId: 'synthetic-public-request', selection });
  assert(result.kind === 'DECIDED' && result.delivery?.kind === 'UNKNOWN');
  const frame = await stream.next(), deliveryId = f.vault.requestReceipt(result.cycleId)?.deliveryId;
  assert.equal(frame.operationId, deliveryId);
  const offered = previous(context);
  assert.equal(offered.offer, 'RETURNED'); assert.equal(offered.offerResult, 'UNKNOWN');
  assert.equal(offered.clientAck, 'NOT_OBSERVED'); assert.equal(offered.durableState, 'taken');
  const head = f.vault.head;
  assert.notEqual((await h.call('POST', '/api/live/acks', client, { ...ackPayload(frame), operationId: randomUUID() })).status, 200);
  assert.equal(previous(context).clientAck, 'NOT_OBSERVED');
  assert.equal((await h.call('POST', '/api/live/acks', client, ackPayload(frame))).status, 200);
  const ram = previous(context);
  assert.equal(ram.clientAck, 'REPORTED_BY_ORIGINAL_TRANSPORT'); assert.equal(ram.offerResult, 'UNKNOWN');
  assert.equal(ram.durableState, 'taken'); assert.equal(ram.durableReconcile, 'NOT_RECORDED');
  assert.equal(ram.physicalSettlement, 'NOT_EXPOSED'); assert.deepEqual(f.vault.head, head);
  assert.equal(f.host.reconcileReceipt(result.cycleId).kind, 'ACKNOWLEDGED');
  const durable = previous(context);
  assert.equal(durable.clientAck, 'REPORTED_BY_ORIGINAL_TRANSPORT'); assert.equal(durable.durableState, 'acknowledged');
  assert.equal(durable.durableReconcile, 'ACKNOWLEDGED_RECORDED'); assert.equal(durable.reconcileCallerResult, 'NOT_OBSERVED');
  let body: string | undefined;
  f.beforeSend(input => { body = receiptMessage(input); });
  f.answer('SILENT');
  assert.equal((await f.host.consider({ requestId: 'next', selection, receiptContext: context })).kind, 'DECIDED');
  assert(body); assert.deepEqual(JSON.parse(body), { version: 1, purpose: 'previous-live-choice-receipt', entry: durable });
  for (const secret of [result.cycleId, f.ref.id, String(deliveryId), 'SYNTHETIC_PRIVATE_MEMORY', 'SYNTHETIC_PUBLIC_'])
    assert(!body.includes(secret));
  assert.equal(previous(context).choice, 'SILENT'); assert.equal(h.tap.writes, 1);
});

test('native next-cycle receipt refuses cloned hosts, borrowed ports, structural views and same-ID foreign hosts', async t => {
  const f = fixture(t), service = nativeService(t);
  const first = f.makeHost(service);
  const firstView = createAnchoredLiveChoiceReceiptContext(first);
  assert.throws(() => createAnchoredLiveChoiceReceiptContext({ ...first }), /PROVENANCE_UNAVAILABLE/);
  assert.throws(() => createAnchoredLiveChoiceReceiptContext(new Proxy(first, {})), /PROVENANCE_UNAVAILABLE/);
  assert.throws(() => createAnchoredLiveChoiceReceiptContext(f.host), /PROVENANCE_UNAVAILABLE/);
  const secondService = nativeService(t), config = f.makeConfig(secondService), second = f.makeHost(secondService);
  const secondView = createAnchoredLiveChoiceReceiptContext(second);
  const declared = createLiveChoiceReceiptContext({ ...config, vault: f.vault, host: second, validateCurrent: () => true,
    readAssociation: requestId => ({ ...config, host: second, vault: f.vault, requestId, deliveryId: null }) });
  assert.equal(declared.read().kind, 'AVAILABLE');
  let reads = 0;
  const impostor = Object.defineProperty({}, 'read', { get() { reads++; return firstView.read; } });
  const selection = second.select(slots());
  for (const foreign of [firstView, { ...secondView }, new Proxy(secondView, {}), declared, impostor, secondView.read()]) {
    const result = await second.consider({ requestId: 'foreign', selection, receiptContext: foreign as typeof secondView });
    assert.equal(result.kind, 'NOT_STARTED'); assert.equal(f.vault.requestReceipt('foreign'), null);
  }
  assert.equal(reads, 0); assert.equal(f.rawCalls, 0);
  assert.equal(({ ...secondView }).read().kind, 'UNAVAILABLE');
  f.answer('REST');
  assert.equal((await first.consider({ requestId: 'same-id', selection: first.select(slots()) })).kind, 'DECIDED');
  assert.equal(previous(firstView).choice, 'REST');
  assert.equal((await second.consider({ requestId: 'same-id', selection })).kind, 'NOT_STARTED');
  const empty = secondView.read(); assert(empty.kind === 'AVAILABLE'); assert.deepEqual(empty.entries, []);
  assert.equal(f.rawCalls, 1); assert.throws(() => createAnchoredLiveChoiceReceiptContext(first), /HISTORY_UNAVAILABLE/);
});

test('native next-cycle receipt boundary: a forwarded bind cannot substitute another listener', t => {
  const a = nativeService(t), b = nativeService(t), f = fixture(t);
  assert.throws(() => createAnchoredLiveChoiceReceiptContext(f.makeHost({ handler: a.handler,
    owner: { ...a.owner, bindLive: options => b.owner.bindLive(options) } })));
  // The refusal must not consume B's one bind. An observation wrapper around its own port
  // remains a valid legacy host, but cannot issue the native receipt capability.
  const view = createAnchoredLiveChoiceReceiptContext(f.makeHost(b)); assert.equal(view.read().kind, 'AVAILABLE');
  const observed = f.makeHost({ handler: a.handler, owner: { ...a.owner, bindLive: options => a.owner.bindLive(options) } });
  assert.throws(() => createAnchoredLiveChoiceReceiptContext(observed), /PROVENANCE_UNAVAILABLE/);
  assert.equal(f.rawCalls, 0);
});

test('native next-cycle receipt boundary: rejecting a borrowed port or its copied controls keeps the owner usable', t => {
  const service = nativeService(t), f = fixture(t);
  const original = service.owner.bindLive({ run: f.makeConfig().run, routeLease: 'synthetic-route',
    readCurrent: binding => ({ kind: 'current', binding }) });
  for (const port of [original, Object.freeze({ ...original })]) {
    assert.throws(() => f.makeHost({ handler: service.handler, owner: { ...service.owner, bindLive: () => port } }));
    assert.deepEqual(original.offerPublicText({ operationId: randomUUID(), text: 'Synthetic' }), { kind: 'NOT_SENT', code: 'NOT_CONNECTED' });
  }
});

test('native receipt final boundary: a wrapped listener cannot allocate another service room', t => {
  const a = nativeService(t), b = nativeService(t), f = fixture(t);
  assert.throws(() => f.makeHost({ handler: a.handler.bind(a), owner: { ...a.owner, bindLive: opts => b.owner.bindLive(opts) } }));
  for (const service of [a, b]) assert.equal(createAnchoredLiveChoiceReceiptContext(f.makeHost(service)).read().kind, 'AVAILABLE');
  assert.equal(f.rawCalls, 0);
});

test('native receipt final boundary: a cached port with rebound lifecycle methods stays with its owner', async t => {
  const service = nativeService(t), f = fixture(t);
  const original = service.owner.bindLive({ run: f.makeConfig().run, routeLease: 'synthetic-route', readCurrent: binding => ({ kind: 'current', binding }) });
  const copy = Object.freeze({ ...original, close: original.close.bind(original), fence: original.fence.bind(original) });
  let escaped: ReturnType<typeof f.makeHost> | undefined;
  try { escaped = f.makeHost({ handler: service.handler, owner: { ...service.owner, bindLive: () => copy } }); } catch { /* expected refusal */ }
  escaped?.close();
  assert.deepEqual(original.offerPublicText({ operationId: randomUUID(), text: 'Synthetic' }), { kind: 'NOT_SENT', code: 'NOT_CONNECTED' });
  assert.equal(escaped, undefined); assert.equal(f.rawCalls, 0);
  // Even a wholly opaque structural adapter cannot pass a host's cleanup through to another
  // native lifetime. Such a service still cannot attest a receipt of its own.
  let cleaned = false;
  const opaque = Object.freeze({ binding: original.binding.bind(original), takeInput: original.takeInput.bind(original),
    receipt: original.receipt.bind(original), offerPublicText: original.offerPublicText.bind(original),
    close: () => queueMicrotask(() => { cleaned = true; original.close(); }), fence: original.fence.bind(original) });
  const outer = f.makeHost({ handler: service.handler.bind(service), owner: { ...service.owner, bindLive: () => opaque } });
  assert.throws(() => createAnchoredLiveChoiceReceiptContext(outer), /PROVENANCE_UNAVAILABLE/); outer.pause(); outer.close();
  await Promise.resolve(); assert.equal(cleaned, false, 'an unissued wrapper never receives native cleanup authority');
  assert.deepEqual(original.offerPublicText({ operationId: randomUUID(), text: 'Synthetic' }), { kind: 'NOT_SENT', code: 'NOT_CONNECTED' });
  original.close();
  assert.deepEqual(original.offerPublicText({ operationId: randomUUID(), text: 'Synthetic' }), { kind: 'NOT_SENT', code: 'CLOSED' });
});

test('native receipt final boundary: an observing adapter closes the room issued to its host and cannot allocate another later', async t => {
  const f = fixture(t), a = nativeService(t), b = nativeService(t);
  let original!: LivePort, cleaned = false, lateBind: 'issued' | 'refused' | undefined;
  const observed = f.makeHost({ handler: a.handler, owner: { ...a.owner, bindLive(options) {
    original = a.owner.bindLive(options);
    setImmediate(() => { try { b.owner.bindLive(options); lateBind = 'issued'; } catch { lateBind = 'refused'; } });
    return Object.freeze({ ...original, close: () => queueMicrotask(() => { cleaned = true; original.close(); }) });
  } } });
  assert.throws(() => createAnchoredLiveChoiceReceiptContext(observed), /PROVENANCE_UNAVAILABLE/);
  observed.close(); await new Promise<void>(resolve => setImmediate(resolve));
  assert.equal(cleaned, false, 'the host uses the issued capability directly'); assert.equal(lateBind, 'refused');
  assert.deepEqual(original.offerPublicText({ operationId: randomUUID(), text: 'Synthetic' }), { kind: 'NOT_SENT', code: 'CLOSED' });
  assert.equal(createAnchoredLiveChoiceReceiptContext(f.makeHost(b)).read().kind, 'AVAILABLE');
});

test('native receipt final boundary: an empty grant still requires a passive request clock for receipt use', async t => {
  for (const kind of ['opaque', 'manual', 'default'] as const) await t.test(kind, async t => {
    let sends = 0;
    const http = createRawTextHttpPortWithDiagnostics({ endpoint: 'https://synthetic.invalid/v1', model: 'synthetic', protocol: 'openai-chat-completions' },
      { fetch: async () => { sends++; return Response.json({ choices: [{ index: 0, finish_reason: 'stop', message: { role: 'assistant', content: choice('REST') } }] }); } });
    const f = fixture(t, { httpRaw: http.port }), { clock: _clock, ...cfg } = f.makeConfig(nativeService(t));
    const clock = kind === 'opaque' ? () => 100 : createManualLiveChoiceClock(100).read;
    const host = createAnchoredPublishedMemoryLiveDeliveryHost({ ...cfg, contextGrant: { ...cfg.contextGrant, refs: [] }, ...(kind === 'default' ? {} : { clock }) });
    t.after(() => host.close());
    const view = createAnchoredLiveChoiceReceiptContext(host), selection = host.select(slots());
    assert.equal((await host.consider({ requestId: 'first', selection })).kind, 'DECIDED');
    const result = await host.consider({ requestId: 'second', selection, receiptContext: view });
    if (kind === 'opaque') {
      assert.deepEqual(result, { kind: 'NOT_STARTED', code: 'AUTHORITY_DENIED' });
      assert.equal(sends, 1); assert.equal(f.vault.requestReceipt('second'), null);
    } else { assert.equal(result.kind, 'DECIDED'); assert.equal(sends, 2); }
  });
});

test('native receipt lifecycle: a pre-existing queue cannot carry host cleanup to a borrowed direct port', async t => {
  const f = fixture(t), service = nativeService(t);
  const original = service.owner.bindLive({ run: f.makeConfig().run, routeLease: 'synthetic-route', readCurrent: binding => ({ kind: 'current', binding }) });
  let pending: (() => void) | undefined, ran = false;
  const drained = new Promise<void>(resolve => setImmediate(() => { ran = true; pending?.(); resolve(); }));
  const adapter = Object.freeze({ binding: original.binding.bind(original), takeInput: original.takeInput.bind(original),
    receipt: original.receipt.bind(original), offerPublicText: original.offerPublicText.bind(original),
    fence: () => { pending = original.fence; }, close: () => { pending = original.close; } });
  const borrowed = f.makeHost({ handler: service.handler.bind(service), owner: { ...service.owner, bindLive: () => adapter } });
  assert.throws(() => createAnchoredLiveChoiceReceiptContext(borrowed), /PROVENANCE_UNAVAILABLE/);
  borrowed.pause(); borrowed.close(); await drained; assert.equal(ran, true);
  const offer = () => original.offerPublicText({ operationId: randomUUID(), text: 'Synthetic' });
  assert.deepEqual(offer(), { kind: 'NOT_SENT', code: 'NOT_CONNECTED' });
  original.close(); assert.deepEqual(offer(), { kind: 'NOT_SENT', code: 'CLOSED' });
});

test('native receipt lifecycle: only the issuing host retains the native fence and close capabilities', t => {
  const f = fixture(t), service = nativeService(t);
  const read: Parameters<typeof service.owner.bindLive>[0]['readCurrent'] = binding => ({ kind: 'current', binding });
  const hostPort = bindLivePortForHost(service, read, () => service.owner.bindLive({ run: f.makeConfig().run, routeLease: 'synthetic-route', readCurrent: read }));
  const offer = () => hostPort.port.offerPublicText({ operationId: randomUUID(), text: 'Synthetic' });
  assert.equal(hostPort.current?.(), true);
  hostPort.port.fence(); assert.equal(hostPort.current?.(), true);
  hostPort.port.close(); assert.deepEqual(offer(), { kind: 'NOT_SENT', code: 'NOT_CONNECTED' });
  hostPort.control('fence'); assert.equal(hostPort.current?.(), false);
  assert.deepEqual(offer(), { kind: 'NOT_SENT', code: 'NOT_CONNECTED' });
  hostPort.control('close'); assert.deepEqual(offer(), { kind: 'NOT_SENT', code: 'CLOSED' });
});

test('native receipt lifecycle: a pre-existing queue cannot spend a saved host bind after return', async t => {
  const f = fixture(t), a = nativeService(t), b = nativeService(t);
  let pending: (() => void) | undefined, late: 'issued' | 'refused' | undefined;
  const drained = new Promise<void>(resolve => setImmediate(() => { pending?.(); resolve(); }));
  const owner = f.makeHost({ handler: a.handler, owner: { ...a.owner, bindLive(options) {
    pending = () => { try { b.owner.bindLive(options); late = 'issued'; } catch { late = 'refused'; } };
    return a.owner.bindLive(options);
  } } });
  await drained; assert.equal(late, 'refused');
  assert.equal(createAnchoredLiveChoiceReceiptContext(f.makeHost(b)).read().kind, 'AVAILABLE'); owner.close();
});

test('native receipt handoff: the reader actually accepted from an observer cannot issue another room', async t => {
  const f = fixture(t), a = nativeService(t), b = nativeService(t);
  let late: 'issued' | 'refused' | undefined, pending: (() => void) | undefined;
  const drained = new Promise<void>(resolve => setImmediate(() => { pending?.(); resolve(); }));
  const observer = f.makeHost({ handler: a.handler, owner: { ...a.owner, bindLive(options) {
    const forwarded = { ...options, readCurrent: options.readCurrent.bind(undefined) };
    pending = () => { try { b.owner.bindLive(forwarded); late = 'issued'; } catch { late = 'refused'; } };
    return a.owner.bindLive(forwarded);
  } } });
  assert.throws(() => createAnchoredLiveChoiceReceiptContext(observer), /PROVENANCE_UNAVAILABLE/);
  await drained; assert.equal(late, 'refused');
  assert.equal(createAnchoredLiveChoiceReceiptContext(f.makeHost(b)).read().kind, 'AVAILABLE'); observer.close();
});

test('native receipt handoff: failure abandons only this unpublished native room', async t => {
  for (const failure of ['throw', 'invalid', 'foreign-port', 'binding-throws'] as const) await t.test(failure, t => {
    const f = fixture(t), a = nativeService(t), b = nativeService(t);
    const retained = b.owner.bindLive({ run: f.makeConfig().run, routeLease: 'synthetic-route', readCurrent: binding => ({ kind: 'current', binding }) });
    const offer = (port: LivePort) => port.offerPublicText({ operationId: randomUUID(), text: 'Synthetic' });
    let issued!: LivePort;
    assert.throws(() => f.makeHost({ handler: a.handler, owner: { ...a.owner, bindLive(options) {
      issued = a.owner.bindLive(options);
      if (failure === 'throw') { issued.close(); throw new Error('SYNTHETIC_INITIALIZATION'); }
      if (failure === 'invalid') return null as unknown as LivePort;
      if (failure === 'foreign-port') return retained;
      return Object.freeze({ ...issued, binding: () => { throw new Error('SYNTHETIC_BINDING'); } });
    } } }), /INVALID_CONFIG/);
    assert.deepEqual(offer(issued), { kind: 'NOT_SENT', code: 'CLOSED' });
    assert.deepEqual(offer(retained), { kind: 'NOT_SENT', code: 'NOT_CONNECTED' });
    // An actual native issuance is single-use, even if its observer failed before handoff.
    assert.throws(() => a.owner.bindLive({ run: f.makeConfig().run, routeLease: 'synthetic-route', readCurrent: binding => ({ kind: 'current', binding }) }), /LIVE_ALREADY_BOUND/);
    issued.fence(); issued.close(); assert.deepEqual(offer(retained), { kind: 'NOT_SENT', code: 'NOT_CONNECTED' });
    retained.close(); assert.deepEqual(offer(retained), { kind: 'NOT_SENT', code: 'CLOSED' });
  });
});

test('native receipt final boundary: time passed in the last authority transaction is charged before HTTP', async t => {
  const timeoutMs = 10_000;
  const run = async (t: TestContext, expireAt: number, timer: 'deadline' | 'source' | 'ancestor' | 'artifact', seven: boolean) => {
    let reads = 0, atFetch = 0, sends = 0, watch = false, advanced = false;
    const http = createRawTextHttpPortWithDiagnostics({ endpoint: 'https://synthetic.invalid/v1', model: 'synthetic', protocol: 'openai-chat-completions' },
      { fetch: async () => { sends++; atFetch = reads; const content = !seven ? choice('REST') : !watch ? choice('ENTER') : '{"version":1,"option":"REST"}';
        return Response.json({ choices: [{ index: 0, finish_reason: 'stop', message: { role: 'assistant', content } }] }); } });
    const f = fixture(t, { service: nativeService(t), httpRaw: http.port, timeoutMs, ...(timer === 'ancestor' || timer === 'artifact' ? { expiryPath: timer } : {}) });
    const view = seven ? undefined : createAnchoredLiveChoiceReceiptContext(f.host), selection = f.host.select(seven ? slots({ goal: f.ref }) : slots());
    const original = f.authority.transaction.bind(f.authority);
    t.mock.method(f.authority, 'transaction', <T>(body: (tx: AuthorityTransaction) => T): T => {
      const result = original(body);
      if (watch && ++reads === expireAt) { advanced = true; if (timer === 'deadline') f.advanceDeadline(timeoutMs + 1); else f.advance(100); }
      return result;
    });
    const firstStarted = performance.now();
    const first = await f.host.consider({ requestId: 'first', selection });
    let firstFailure: string | undefined;
    if (first.kind !== 'DECIDED') {
      const wholeConsiderElapsedMs = performance.now() - firstStarted;
      const snapshot = http.snapshot();
      let receipt: { read: 'PRESENT'; state: string; reserved: boolean; deliveryIdPresent: boolean }
        | { read: 'ABSENT' | 'FAILED' };
      try {
        const value = f.vault.requestReceipt('first');
        receipt = value === null ? { read: 'ABSENT' } : { read: 'PRESENT', state: value.state,
          reserved: value.reserved, deliveryIdPresent: value.deliveryId !== null };
      } catch { receipt = { read: 'FAILED' }; }
      // The request has settled. Keep only structural fields, never bodies, IDs or error messages.
      firstFailure = JSON.stringify({ timer, variant: expireAt === Infinity ? 'control' : 'slow', phase: 'first',
        timeoutMs, kind: first.kind, code: first.code, wholeConsiderElapsedMs, watch, reads, advanced, sends,
        http: snapshot === null ? null : { outcome: snapshot.outcome, stage: snapshot.stage,
          failureStage: snapshot.failureStage, fetchStarted: snapshot.fetchStarted, abortObserved: snapshot.abortObserved },
        receipt }).slice(0, 2048);
    }
    assert.equal(first.kind, 'DECIDED', firstFailure); watch = true;
    const result = seven ? await f.host.considerSeven({ requestId: 'second', selection })
      : await f.host.consider({ requestId: 'second', selection, receiptContext: view! }); watch = false;
    return { result: result.kind, sends, atFetch, advanced, physical: http.snapshot()?.fetchStarted, reserved: f.vault.requestReceipt('second')?.reserved };
  };
  for (const seven of [false, true]) for (const timer of ['deadline', 'source', 'ancestor', 'artifact'] as const) await t.test(seven ? `seven without receipt: ${timer}` : timer, async t => {
    const control = await run(t, Infinity, timer, seven);
    assert.equal(control.result, seven ? 'SELECTED' : 'DECIDED'); assert.equal(control.sends, 2); assert.ok(control.atFetch > 0);
    const slow = await run(t, control.atFetch, timer, seven);
    assert.deepEqual([slow.advanced, slow.sends, slow.physical, slow.reserved, slow.result], [true, 1, false, true, 'UNKNOWN']);
  });
});

test('native next-cycle receipt boundary: last Store reads and the physical HTTP gate', async t => {
  for (const mutation of ['shadow', 'close', 'deadline'] as const) await t.test(mutation, async t => {
    let sends = 0;
    const http = createRawTextHttpPortWithDiagnostics({ endpoint: 'https://synthetic.invalid/v1', model: 'synthetic', protocol: 'openai-chat-completions' },
      { fetch: async () => { sends++; return Response.json({ choices: [{ index: 0, finish_reason: 'stop', message: { role: 'assistant', content: choice('REST') } }] }); } });
    const f = fixture(t, { service: nativeService(t), httpRaw: http.port });
    const view = createAnchoredLiveChoiceReceiptContext(f.host), selection = f.host.select(slots());
    assert.equal((await f.host.consider({ requestId: 'first', selection })).kind, 'DECIDED');
    let armed = false, changed = false, commits = 0, wallReads = 0, getterCalls = 0, signal: AbortSignal | undefined;
    f.beforeSend(input => { signal = input.signal; });
    f.fault(point => { if (point === 'finalized' && ++commits === 2) armed = true; });
    f.onWall(() => {
      if (!armed || changed || ++wallReads < 2) return;
      changed = true;
      if (mutation === 'deadline') f.advanceDeadline();
      else if (mutation === 'close') view.close();
      else Object.defineProperty(signal!, 'aborted', { configurable: true, get() { getterCalls++; view.close(); return false; } });
    });
    const result = await f.host.consider({ requestId: 'second', selection, receiptContext: view });
    assert(changed); assert.equal(getterCalls, 0);
    if (mutation === 'shadow') { assert.equal(result.kind, 'DECIDED'); assert.equal(sends, 2); }
    else { assert.equal(result.kind, 'UNKNOWN'); assert.equal(sends, 1); assert.equal(http.snapshot()?.fetchStarted, false);
      assert.equal(f.vault.requestReceipt('second')?.reserved, true); }
  });
});

test('native next-cycle receipt boundary: an injected host clock cannot expire a granted source at physical send', async t => {
  let sends = 0, afterSources = false, changed = false, commits = 0, walls = 0;
  const http = createRawTextHttpPortWithDiagnostics({ endpoint: 'https://synthetic.invalid/v1', model: 'synthetic', protocol: 'openai-chat-completions' },
    { fetch: async () => { sends++; return Response.json({ choices: [{ index: 0, finish_reason: 'stop', message: { role: 'assistant', content: choice('REST') } }] }); } });
  const f = fixture(t, { service: nativeService(t), httpRaw: http.port, onHostClock() {
    if (afterSources && !changed) { changed = true; f.advance(101); }
  } });
  const view = createAnchoredLiveChoiceReceiptContext(f.host), selection = f.host.select(slots());
  assert.equal((await f.host.consider({ requestId: 'first', selection })).kind, 'DECIDED');
  f.fault(point => { if (point === 'finalized') commits++; });
  f.onWall(() => { if (commits === 2 && ++walls === 2) afterSources = true; });
  const result = await f.host.consider({ requestId: 'second', selection, receiptContext: view });
  assert.equal(sends, 1, `source expiry during the clock read: ${changed}`);
  assert.equal(result.kind, 'NOT_STARTED'); assert.equal(f.vault.requestReceipt('second'), null);
});

test('native next-cycle receipt boundary: an observed disconnected offer survives a later timeout', async t => {
  const f = fixture(t, { service: nativeService(t) }), context = createAnchoredLiveChoiceReceiptContext(f.host), selection = await enter(f);
  let commits = 0;
  f.fault(point => { if (point === 'finalized' && ++commits === 5) f.advanceDeadline(); });
  assert.deepEqual(await f.host.consider({ requestId: 'disconnected', selection }), { kind: 'UNKNOWN', cycleId: 'disconnected', code: 'TIMEOUT' });
  const entry = previous(context);
  assert.deepEqual([entry.choice, entry.offer, entry.offerResult, entry.notSentCode, entry.clientAck, entry.physicalSettlement],
    [null, 'RETURNED', 'NOT_SENT', 'NOT_CONNECTED', 'NOT_OBSERVED', 'NOT_EXPOSED']);
});

test('native next-cycle receipt boundary: a legacy capture cannot add receipt guidance or bytes', async t => {
  const legacyAck: Record<ReceiptContextEntry['clientAck'], boolean> = { NOT_OBSERVED: false, REPORTED_IN_OFFER: true, RECORDED_DURABLY: true };
  assert.equal(legacyAck.NOT_OBSERVED, false);
  const f = fixture(t), cfg = f.makeConfig(nativeService(t)); let messages: RawInput['messages'] = [];
  const host = createLiveChoiceHostWithPublishedMemory({ service: cfg.service, run: cfg.run, routeLease: cfg.route.lease,
    readCurrent: binding => ({ kind: 'current', binding }), memory: f.memory, timeoutMs: 1000,
    resources: new InteractionResources(new RequestBudget({ total: 2, hourly: 2, daily: 2 })),
    raw: { generate(input) { messages = input.messages; assert.equal(input.validateBeforeSend(), true); return Promise.resolve(choice('REST')); } },
  }, () => ({ memory: { payload: 'ordinary synthetic memory', nonempty: false, receiptPayload: 'fabricated-receipt-content' },
    allowInput: false, allowOutput: false, validateCurrent: () => true }));
  t.after(() => host.close());
  assert.equal((await host.consider(f.host.select(slots()))).kind, 'DECIDED');
  assert(messages.some(x => x.content === 'ordinary synthetic memory'));
  assert(!messages.some(x => fixtureText(x.content).includes('previous-live-choice-receipt') || fixtureText(x.content).includes('fabricated-receipt-content')));
});

test('native next-cycle receipt stays fenced across unobserved lifecycle changes and source expiry', async t => {
  for (const event of ['pause-resume', 'host-close', 'revoke-sessions', 'service-close', 'source-revoke', 'source-ttl',
    'final-wall-pause-resume'] as const) await t.test(event, async t => {
    const service = nativeService(t), f = fixture(t, { service }), context = createAnchoredLiveChoiceReceiptContext(f.host);
    const selected = f.host.select(slots());
    assert.equal((await f.host.consider({ requestId: 'before', selection: selected })).kind, 'DECIDED');
    const old = previous(context), bytes = JSON.stringify(old);
    if (event === 'pause-resume') { f.host.pause(); f.host.resume(); }
    if (event === 'host-close') f.host.close();
    if (event === 'revoke-sessions') service.owner.revokeSessions();
    if (event === 'service-close') service.owner.close();
    if (event === 'source-revoke') f.vault.store.revoke(f.scope, f.ref);
    if (event === 'source-ttl') f.advance(101); // Not selected in the empty slots, but still in the original grant.
    let samples = 0;
    if (event === 'final-wall-pause-resume') f.onWall(() => {
      if (++samples === 2) { f.host.pause(); f.host.resume(); }
    });
    assert.equal(context.read().kind, 'UNAVAILABLE'); f.onWall();
    if (event === 'final-wall-pause-resume') assert.equal(samples, 2);
    assert.equal(context.read().kind, 'UNAVAILABLE'); assert.equal(JSON.stringify(old), bytes);
    assert.equal(f.vault.requestReceipt('before')?.state, 'completed_no_output'); assert.equal(f.rawCalls, 1);
  });
});

test('native next-cycle receipt is checked again at physical send even after reservation commits', async t => {
  const service = nativeService(t), f = fixture(t, { service }), context = createAnchoredLiveChoiceReceiptContext(f.host);
  const selection = f.host.select(slots());
  assert.equal((await f.host.consider({ requestId: 'previous', selection })).kind, 'DECIDED');
  const prior = previous(context);
  let body: string | undefined, commits = 0;
  f.beforeSend(input => { body = receiptMessage(input); });
  f.fault(point => { if (point === 'finalized' && ++commits === 2) service.owner.revokeSessions(); });
  const denied = await f.host.consider({ requestId: 'with-context', selection, receiptContext: context });
  assert(body); assert.deepEqual(JSON.parse(body).entry, prior); // The borrowed raw port already has these bytes.
  assert.equal(denied.kind, 'UNKNOWN'); assert.equal(f.rawCalls, 1); // No second admitted send.
  assert.deepEqual(f.vault.requestReceipt('with-context'), { state: 'unknown', reserved: true, deliveryId: null });
  assert.equal(context.read().kind, 'UNAVAILABLE');
  assert.equal((await f.host.consider({ requestId: 'with-context', selection })).kind, 'NOT_STARTED');
});

test('native next-cycle receipt keeps the issued delivery ID behind UNKNOWN without inventing an offer', async t => {
  const f = fixture(t, { service: nativeService(t) }), context = createAnchoredLiveChoiceReceiptContext(f.host);
  const selection = await enter(f);
  let commits = 0;
  f.fault(point => { if (point === 'finalized' && ++commits === 3) f.advanceDeadline(); }); // claim, reserve, ready
  assert.deepEqual(await f.host.consider({ requestId: 'after-ready', selection }),
    { kind: 'UNKNOWN', cycleId: 'after-ready', code: 'TIMEOUT' });
  const durable = f.vault.requestReceipt('after-ready');
  assert(durable?.deliveryId && UUID.test(durable.deliveryId)); assert.equal(durable.state, 'unknown');
  const entry = previous(context);
  assert.equal(entry.selection, 'UNKNOWN'); assert.equal(entry.choice, null); assert.equal(entry.offer, 'NOT_OBSERVED');
  assert.equal(entry.offerResult, null); assert.equal(entry.clientAck, 'NOT_OBSERVED');
  assert.equal(entry.durableState, 'unknown'); assert.equal(entry.physicalSettlement, 'NOT_EXPOSED');
  assert(!JSON.stringify(entry).includes(durable.deliveryId)); assert.equal(f.vault.reserved, 2);
});

test('native next-cycle receipt retains the disclosure gate with empty published-memory slots', async t => {
  const f = fixture(t, { service: nativeService(t), disclosure: 'NONE' });
  const receiptContext = createAnchoredLiveChoiceReceiptContext(f.host), selection = await enter(f);
  assert.equal(previous(receiptContext).choice, 'ENTER');
  const outcome = await f.host.consider({ requestId: 'no-disclosure', selection, receiptContext });
  assert.equal(outcome.kind, 'UNKNOWN');
  const entry = previous(receiptContext);
  assert.equal(entry.offer, 'NOT_OBSERVED'); assert.equal(entry.clientAck, 'NOT_OBSERVED');
  assert.equal(entry.durableState, 'unknown');
});

test('native next-cycle receipt uses the no-output host and its original grant even after caller edits', async t => {
  const f = fixture(t), config = f.makeConfig(nativeService(t));
  const run = { ...config.run }, identity = { ...config.identity }, refs = [{ ...f.ref }];
  const route = { ...config.route, express: false as const };
  const host = createAnchoredPublishedMemoryLiveChoiceHost({ ...config, run, identity, route, contextGrant: { ...config.contextGrant, refs } });
  t.after(() => host.close());
  run.runtimeEpoch++; identity.subjectId = 'replacement'; route.lease = 'replacement'; refs.length = 0;
  const context = createAnchoredLiveChoiceReceiptContext(host), selection = host.select(slots());
  let body: string | undefined;
  f.beforeSend(input => { body = receiptMessage(input); });
  assert.equal((await host.consider({ requestId: 'old-behavior', selection })).kind, 'DECIDED'); assert.equal(body, undefined);
  assert.equal(previous(context).choice, 'REST');
  assert.equal((await host.consider({ requestId: 'with-receipt', selection, receiptContext: context })).kind, 'DECIDED');
  assert(body); assert.equal(JSON.parse(body).entry.choice, 'REST');
  f.advance(101); assert.equal(context.read().kind, 'UNAVAILABLE');
});

test('native next-cycle receipt keeps raw occupancy separate from logical timeout and durable state', async t => {
  const f = fixture(t, { service: nativeService(t), timeoutMs: 100 }), context = createAnchoredLiveChoiceReceiptContext(f.host);
  const selection = f.host.select(slots());
  let finish!: (value: string) => void;
  const physical = new Promise<string>(resolve => { finish = resolve; });
  f.rawHook(() => physical);
  try {
    assert.equal((await f.host.consider({ requestId: 'held', selection })).kind, 'UNKNOWN');
    const held = context.read(); assert(held.kind === 'AVAILABLE');
    assert.equal(held.rawOccupancy, 'RAW_HELD'); assert.equal(held.entries[0]?.durableState, 'unknown');
    assert.equal(held.entries[0]?.physicalSettlement, 'NOT_EXPOSED'); assert.equal(held.entries[0]?.offer, 'NOT_OBSERVED');
    assert.deepEqual(await f.host.consider({ requestId: 'while-held', selection, receiptContext: context }), { kind: 'NOT_STARTED', code: 'BUSY' });
  } finally { finish(choice('REST')); }
  await new Promise<void>(resolve => setImmediate(resolve));
  const settled = context.read(); assert(settled.kind === 'AVAILABLE');
  assert.equal(settled.rawOccupancy, 'NO_RAW_HELD_OBSERVED'); assert.equal(settled.entries[0]?.physicalSettlement, 'NOT_EXPOSED');
  assert.equal(f.vault.reserved, 1); assert.equal(f.vault.requestReceipt('while-held'), null);
});

test('native next-cycle receipt refuses an active-vault restoration and identical request IDs on the rebound host', async t => {
  const f = fixture(t, { service: nativeService(t) }), old = createAnchoredLiveChoiceReceiptContext(f.host);
  assert.equal((await f.host.consider({ requestId: 'restored', selection: f.host.select(slots()) })).kind, 'DECIDED');
  const bytes = JSON.stringify(previous(old)), head = f.vault.head, backupDirectory = join(head.directory, '..', 'backup');
  f.vault.exportBackup(backupDirectory);
  const restored = AnchoredVault.restoreBackup({ backupDirectory, targetDirectory: join(head.directory, '..', 'restored'),
    storageDomain: head.storageDomain, keys: f.config.keys, authority: f.authority, maxCalls: 16, operationId: 'synthetic-restore' });
  assert.notEqual(restored.newHead.ownerEpoch, head.ownerEpoch);
  assert.equal(f.host.snapshot().state, 'AWAY'); assert(bytes.includes('completed_no_output'));
  assert.equal(old.read().kind, 'UNAVAILABLE'); // Without an intervening host pause or close.
  const vault = AnchoredVault.open({ ...f.config, directory: restored.newHead.directory }, 16, {
    clock: { wall: () => 100_000, monotonic: () => 100 },
  });
  const config = f.makeConfig(nativeService(t));
  const worker = createAnchoredLiveChoiceWorker({ vault, raw: f.raw, memory: f.memory, limits: { total: 16, hourly: 16, daily: 16 } });
  const host = createAnchoredPublishedMemoryLiveDeliveryHost({ ...config, worker, run: vault.store.beginRun(vault.store.scope(f.scope.id)) });
  t.after(() => { host.close(); vault.close(); });
  const fresh = createAnchoredLiveChoiceReceiptContext(host), selection = host.select(slots());
  const observation = fresh.read(); assert(observation.kind === 'AVAILABLE'); assert.deepEqual(observation.entries, []);
  assert.equal(vault.requestReceipt('restored')?.state, 'completed_no_output');
  assert.equal((await host.consider({ requestId: 'new', selection, receiptContext: old })).kind, 'NOT_STARTED');
  assert.equal((await host.consider({ requestId: 'restored', selection })).kind, 'NOT_STARTED');
  assert.equal(vault.requestReceipt('new'), null); assert.equal(vault.reserved, 1); assert.equal(f.rawCalls, 1);
});
