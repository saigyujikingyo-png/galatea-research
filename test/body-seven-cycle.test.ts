import assert from 'node:assert/strict';
import { randomUUID } from 'node:crypto';
import { mkdtempSync } from 'node:fs';
import { createServer } from 'node:https';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import type { Duplex } from 'node:stream';
import { test } from 'node:test';
import type { TestContext } from 'node:test';
import { generateKeySet } from '../src/anchored-codec.ts';
import { AnchoredVault } from '../src/anchored-vault.ts';
import { createAnchoredLiveChoiceWorker, createAnchoredPublishedMemoryLiveDeliveryHost } from '../src/anchored-published-memory-live-choice-host.ts';
import { BodyStateOwner } from '../src/body-state.ts';
import type { BodyChannel, BodyMissingReason } from '../src/body-state.ts';
import type { BodyChoiceContextConfig } from '../src/body-choice-context.ts';
import { bindLivePortForHost, createChatHttpService } from '../src/chat-http-service.ts';
import type { ChatHttpService } from '../src/chat-http-service.ts';
import type { LiveReadCurrent } from '../src/chat-live-transport.ts';
import type { BodyChoiceRequest } from '../src/live-choice-host.ts';
import { createLinuxMemoryAdmission } from '../src/linux-memory-admission.ts';
import { LocalSqliteAuthority } from '../src/local-sqlite-authority.ts';
import { createManualLiveChoiceClock, systemWall } from '../src/passive-time.ts';
import type { WorkingStateSelection } from '../src/private-working-state.ts';
import type { RawTextPort } from '../src/raw-text-http.ts';
import { MemoryStore } from '../src/store.ts';
import type { HostVoiceCollection } from '../src/voice-asset-contract.ts';
import { memoryFlowFixture, login, tlsClient } from './fixtures/text-instance-memory-flow.ts';
import { receive } from './fixtures/text-instance-inbox-wiring.ts';
import { CERT, KEY, emptySlots, freePort, until } from './fixtures/text-instance-launcher-child.ts';

// Supplied for manual synthetic execution. No model, device or external network.
// New vault evidence is retained, including failures. Body time is deliberately independent
// of the request/Store clocks so no test can accidentally validate the wrong clock domain.
const identity = { tenantId: 'synthetic-body', subjectId: 'subject', personaId: 'persona', relationshipId: 'relationship' };
const channel: BodyChannel = Object.freeze({ id: 'temperature', unit: 'degC', calibrationVersion: 'synthetic-v1',
  low: 0, high: 100, fastTauMs: 10, slowTauMs: 20, maxAgeMs: 100 });
const wire = (option: string, text?: string) => JSON.stringify({ version: 1, option, ...(text === undefined ? {} : { text }) });
function bodyFixture() {
  let samples = 0, hook: (() => void) | undefined, sequence = 0;
  const time = createManualLiveChoiceClock(10, () => { samples++; hook?.(); });
  const owner = new BodyStateOwner({ deviceId: 'synthetic-device', clockDomain: 'body-monotonic', clock: time.read, channels: [channel] });
  const source = { sourceId: 'synthetic-source', bootId: 'synthetic-boot' }, publisher = owner.bindSource(source);
  const publish = (value: number | BodyMissingReason) => publisher.ingest({ ...source, sequence: ++sequence,
    observedAtMs: time.read(), readings: [typeof value === 'number' ? { channelId: channel.id, kind: 'value', value }
      : { channelId: channel.id, kind: 'unknown', reason: value }] });
  publish(80);
  const snapshot = owner.snapshot();
  const config: BodyChoiceContextConfig = { purpose: 'BODY_OBSERVATION_FOR_EXPLICIT_CHOICE', owner, channel, clock: time.sample,
    expected: { ownerEpoch: snapshot.ownerEpoch, deviceId: snapshot.deviceId, clockDomain: snapshot.clockDomain,
      sourceId: source.sourceId, bootId: source.bootId, sourceEpoch: snapshot.source!.epoch } };
  return { owner, time, config, publish, count: () => samples, hook(value: (() => void) | undefined) { hook = value; } };
}
function fixture(t: TestContext) {
  const root = mkdtempSync(join(tmpdir(), 'body-seven-'));
  assert(!root.toLowerCase().includes('onedrive')); t.diagnostic('SYNTHETIC_EVIDENCE_RETAINED: ' + root);
  t.mock.method(globalThis, 'fetch', () => { throw new Error('BODY_NETWORK_FORBIDDEN'); });
  const wall = createManualLiveChoiceClock(100_000), mono = createManualLiveChoiceClock(1000), body = bodyFixture();
  const authority = LocalSqliteAuthority.create({ directory: join(root, 'authority'), authorityId: 'body-authority', custodyDomain: 'body-custody' });
  const vault = AnchoredVault.create({ directory: join(root, 'vault'), vaultId: 'body-vault', identity: 'body-instance',
    storageDomain: 'body-payload', authority, keys: generateKeySet() }, 16, { clock: { wall: wall.read, monotonic: mono.read } });
  const store = vault.store, scope = store.ensureScope(identity);
  const memory = createLinuxMemoryAdmission({ minimumAvailableBytes: 1024, maxSampleAgeMs: 1000 },
    { platform: 'linux', clock: mono.read, readMeminfo: () => 'MemTotal: 8388608 kB\nMemAvailable: 4194304 kB\n' });
  type Request = Parameters<RawTextPort['generate']>[0];
  const calls: Request[] = [], steps: Array<(request: Request) => Promise<string>> = [], releases: Array<() => void> = [];
  const claims: Array<{ requestId: string; fingerprint: string }> = [];
  let dispatched = 0, afterComplete: (() => void) | undefined;
  const originalClaim = AnchoredVault.prototype.claim, originalComplete = AnchoredVault.prototype.completeNoOutput;
  t.mock.method(AnchoredVault.prototype, 'claim', function(this: AnchoredVault, requestId: string, fingerprint: string) {
    claims.push({ requestId, fingerprint }); return originalClaim.call(this, requestId, fingerprint);
  });
  t.mock.method(AnchoredVault.prototype, 'completeNoOutput', function(this: AnchoredVault, requestId: string) {
    originalComplete.call(this, requestId); afterComplete?.();
  });
  const raw: RawTextPort = Object.freeze({ generate(request: Request) {
    calls.push(request); const step = steps.shift();
    return step ? step(request) : Object.freeze(Promise.reject(new Error('UNPLANNED_BODY_RAW')));
  } });
  const worker = createAnchoredLiveChoiceWorker({ vault, raw, memory, limits: { total: 16, hourly: 16, daily: 16 }, clock: mono.read });
  const hosts: Array<ReturnType<typeof createAnchoredPublishedMemoryLiveDeliveryHost>> = [], services: ChatHttpService[] = [];
  const mount = (options: { body?: BodyChoiceContextConfig | null; disclosure?: 'NONE' | 'BOUND_ROUTE'; voice?: HostVoiceCollection } = {}) => {
    const service = createChatHttpService({ publicOrigin: 'https://body.synthetic.invalid',
      sender: { id: 'sender', displayName: 'Synthetic sender' }, channel: { id: 'channel', displayName: 'Synthetic channel' },
      clock: Object.freeze({ wall: wall.read, monotonic: mono.read }) });
    services.push(service);
    const host = createAnchoredPublishedMemoryLiveDeliveryHost({ worker, run: store.beginRun(store.scope(scope.id)), identity, service,
      route: { lease: 'body-route', senderId: 'sender', channelId: 'channel', decide: true, takeInput: true, express: true },
      contextGrant: { purpose: 'PUBLISHED_MEMORY_FOR_EXPLICIT_LIVE_CHOICE', refs: [], read: true, choiceUse: true,
        disclosure: options.disclosure ?? 'BOUND_ROUTE' }, timeoutMs: 5000, clock: mono.read,
      ...(options.body === null ? {} : { bodyChoice: options.body ?? body.config }),
      ...(options.voice === undefined ? {} : { hostVoiceCollection: options.voice }) });
    hosts.push(host); return host;
  };
  const answer = (value: string, beforeGate?: () => void) => steps.push(request => {
    beforeGate?.();
    if (request.validateBeforeSend() !== true) return Object.freeze(Promise.reject(new Error('BODY_GATE_DENIED')));
    dispatched++; return Object.freeze(Promise.resolve(value));
  });
  const hold = (value: string) => {
    let release!: () => void;
    const promise = Object.freeze(new Promise<string>(resolve => { release = () => resolve(value); })); releases.push(release);
    steps.push(request => {
      if (request.validateBeforeSend() !== true) return Object.freeze(Promise.reject(new Error('BODY_GATE_DENIED')));
      dispatched++; return promise;
    });
    return release;
  };
  const idle = () => until(() => hosts.every(host => !host.snapshot().actualPending));
  const enter = async (host: ReturnType<typeof mount>, selection: WorkingStateSelection, requestId = 'enter') => {
    answer(JSON.stringify({ version: 1, choice: 'ENTER' }));
    assert.equal((await host.consider({ requestId, selection })).kind, 'DECIDED'); await idle();
  };
  t.after(async () => {
    afterComplete = undefined; body.hook(undefined); for (const release of releases) release();
    for (const host of hosts) host.close(); await idle();
    for (const service of services) service.owner.close(); body.owner.close(); memory.close(); vault.close(); authority.close();
  });
  return { root, body, wall, mono, vault, store, scope, mount, calls, claims, answer, hold, idle, enter,
    dispatched: () => dispatched, onComplete(hook: () => void) { afterComplete = hook; } };
}

test('ordinary entries never sample Body; the explicit cycle binds one frozen observation to one raw request', async t => {
  const f = fixture(t), host = f.mount(), selection = host.select(emptySlots());
  assert.equal(f.body.count(), 0);
  assert.deepEqual(await host.considerSevenWithBody({ requestId: 'away', selection }), { kind: 'NOT_STARTED', code: 'NOT_PARTICIPATING' });
  await f.enter(host, selection); assert.equal(f.body.count(), 0);
  f.answer(wire('SILENT')); assert.equal((await host.considerSeven({ requestId: 'ordinary', selection })).kind, 'SELECTED'); await f.idle();
  assert.equal(f.body.count(), 0); assert(!JSON.stringify(f.calls).includes('body-observation-for-explicit-choice'));
  f.answer(wire('SILENT'), () => { f.body.time.advanceTo(20); f.body.publish(25); });
  assert.deepEqual(await host.considerSevenWithBody({ requestId: 'body', selection }),
    { kind: 'SELECTED', cycleId: 'body', option: 'SILENT', delivery: null }); await f.idle();
  const observed = f.calls.at(-1)!.messages.filter(m => m.role === 'user').map(m => {
    assert.ok(typeof m.content === 'string');
    return JSON.parse(m.content) as Record<string, unknown>;
  })
    .filter(value => value.purpose === 'body-observation-for-explicit-choice');
  assert.equal(observed.length, 1); assert.equal(observed[0]!.raw, 80); assert.equal(observed[0]!.sequence, 1);
  assert.equal(observed[0]!.capturedAtMonotonicMs, 10); assert.equal(observed[0]!.expiresAtMs, 110);
  assert.equal(f.body.owner.snapshot().sequence, 2); assert.equal(f.calls.length, 3);
  assert.equal(f.claims.filter(claim => claim.requestId === 'body').length, 1);
  assert.deepEqual(f.vault.requestReceipt('body'), { state: 'completed_no_output', reserved: true, deliveryId: null });
  assert.equal(host.snapshot().lastCycle?.inputTaken, false);
  const count = f.body.count(); let touched = 0;
  const foreign = new Proxy({}, { get() { touched++; throw new Error('OLD_PWS_READ'); }, getPrototypeOf() { touched++; throw new Error('OLD_PWS_PROTO'); } });
  f.body.owner.close();
  assert.deepEqual(await host.considerSevenWithBody({ requestId: 'body', selection: foreign as WorkingStateSelection }),
    { kind: 'NOT_STARTED', code: 'INTERACTION_TERMINATED' });
  assert.equal(touched, 0); assert.equal(f.body.count(), count); assert.equal(f.calls.length, 3);
});

test('missing Body and mixed per-request inputs are refused before claim or inference', async t => {
  const f = fixture(t), host = f.mount({ body: null }), selection = host.select(emptySlots()); await f.enter(host, selection);
  assert.deepEqual(await host.considerSevenWithBody({ requestId: 'absent', selection }), { kind: 'NOT_STARTED', code: 'UNAVAILABLE' });
  for (const key of ['recall', 'receiptContext', 'inbox', 'previousNote', 'body', 'bodyTail', 'hostVoice']) {
    assert.deepEqual(await host.considerSevenWithBody({ requestId: 'mixed-' + key, selection, [key]: {} } as BodyChoiceRequest),
      { kind: 'NOT_STARTED', code: 'INVALID_REQUEST' });
  }
  assert.equal(f.body.count(), 0); assert.equal(f.calls.length, 1); assert.equal(f.vault.requestReceipt('absent'), null);
});

test('unsupported or wall Body clocks are rejected without sampling; hostVoice may coexist only on other entries', async t => {
  const f = fixture(t);
  let touched = 0;
  assert.throws(() => f.mount({ body: { ...f.body.config, clock: () => { touched++; return 10; } } }), /INVALID_CONFIG/);
  assert.throws(() => f.mount({ body: { ...f.body.config, clock: systemWall } }), /INVALID_CONFIG/);
  assert.equal(touched, 0);
  const voice: HostVoiceCollection = { version: 'HostVoiceCollection/0.1',
    identity: { tenantId: identity.tenantId, subjectId: identity.subjectId, personaId: identity.personaId },
    generation: 1, entries: [], current: { state: 'UNSELECTED' } };
  const host = f.mount({ voice }), selection = host.select(emptySlots()); await f.enter(host, selection);
  assert.deepEqual(await host.considerSevenWithBody({ requestId: 'voice', selection }), { kind: 'NOT_STARTED', code: 'INVALID_REQUEST' });
  assert.equal(f.body.count(), 0); assert.equal(f.vault.requestReceipt('voice'), null);
});

test('a newer valid sample does not extend the original Body expiry at SEND', async t => {
  const f = fixture(t), host = f.mount(), selection = host.select(emptySlots()); await f.enter(host, selection);
  f.answer(wire('SILENT'), () => { f.body.time.advanceTo(110); f.body.publish(40); });
  const result = await host.considerSevenWithBody({ requestId: 'send-expired', selection }); await f.idle();
  assert.equal(result.kind, 'UNKNOWN'); assert.equal(f.dispatched(), 1); assert.equal(f.calls.length, 2);
  assert.equal(f.body.owner.snapshot().channels[0]!.validity, 'VALID_AT_AS_OF');
  assert.equal(f.vault.requestReceipt('send-expired')?.state, 'unknown');
  assert.deepEqual(await host.considerSevenWithBody({ requestId: 'send-expired', selection }),
    { kind: 'NOT_STARTED', code: 'INTERACTION_TERMINATED' });
});

test('expiry while the original PWS snapshot returns is caught passively before dispatch', async t => {
  const f = fixture(t), host = f.mount(), selection = host.select(emptySlots()); await f.enter(host, selection);
  const original = MemoryStore.prototype.retrievalSnapshotForRun;
  let armed = false, fired = false;
  t.mock.method(MemoryStore.prototype, 'retrievalSnapshotForRun', function(this: MemoryStore, ...args: Parameters<MemoryStore['retrievalSnapshotForRun']>) {
    const value = original.apply(this, args);
    if (armed && !fired) { fired = true; f.body.time.advanceTo(110); }
    return value;
  });
  f.answer(wire('SILENT'), () => { armed = true; });
  const result = await host.considerSevenWithBody({ requestId: 'store-tail', selection }); await f.idle();
  assert(fired); assert.equal(result.kind, 'UNKNOWN'); assert.equal(f.dispatched(), 1);
  assert.equal(f.body.owner.snapshot().channels[0]!.validity, 'VALID_AT_AS_OF', 'passive expiry cannot depend on owner.advance()');
});

test('source closure after durable no-output completion cannot report a fresh selection or erase the receipt', async t => {
  const f = fixture(t), host = f.mount(), selection = host.select(emptySlots()); await f.enter(host, selection);
  f.onComplete(() => f.body.owner.close()); f.answer(wire('SILENT'));
  const result = await host.considerSevenWithBody({ requestId: 'return-closed', selection }); await f.idle();
  assert.equal(result.kind, 'UNKNOWN');
  assert.deepEqual(f.vault.requestReceipt('return-closed'), { state: 'completed_no_output', reserved: true, deliveryId: null });
  assert.equal(f.vault.reserved, 2);
});

test('an ordinary Body clock callback cannot reenter the Host and retain a successful outer cycle', async t => {
  const f = fixture(t), host = f.mount(), selection = host.select(emptySlots()); await f.enter(host, selection);
  let reentered = false;
  f.body.hook(() => { if (!reentered) { reentered = true; void host.considerSevenWithBody({ requestId: 'nested', selection }); } });
  const result = await host.considerSevenWithBody({ requestId: 'outer', selection });
  assert(reentered); assert.equal(result.kind, 'NOT_STARTED'); assert.equal(f.calls.length, 1);
  assert.equal(f.vault.requestReceipt('outer'), null); assert.equal(f.vault.requestReceipt('nested'), null);
});

test('Body work preserves UNKNOWN and an ignored-abort physical hold without replay', async t => {
  const f = fixture(t), host = f.mount(), selection = host.select(emptySlots()); await f.enter(host, selection);
  const release = f.hold(wire('SILENT')), pending = host.considerSevenWithBody({ requestId: 'held', selection });
  await until(() => f.dispatched() === 2); host.pause();
  assert.equal((await pending).kind, 'UNKNOWN'); host.resume(); assert.equal(host.snapshot().actualPending, true);
  assert.deepEqual(await host.considerSevenWithBody({ requestId: 'busy', selection }), { kind: 'NOT_STARTED', code: 'BUSY' });
  assert.equal(f.vault.reserved, 2); assert.equal(f.vault.requestReceipt('held')?.state, 'unknown');
  release(); await f.idle(); assert.equal(f.calls.length, 2);
});

test('real TextInstance Body choice leaves live input queued and requires BOUND_ROUTE even with empty PWS', async t => {
  const f = await memoryFlowFixture(t, 'scripted'), body = bodyFixture(), config = await f.config();
  t.after(() => body.owner.close());
  const instance = await f.launch({ ...config, bodyChoice: body.config, choice: { ...config.choice, timeoutMs: 5000, disclosure: 'NONE' } });
  const selection = instance.select(emptySlots()), client = tlsClient(t, config.tls.port);
  const session = await login(client, () => instance.issuePairingCode()), stream = await client.events(session), ready = await stream.next('READY');
  await receive(client, session, 'SYNTHETIC_QUEUED_BODY_INPUT', 'live', ready);
  const idle = () => until(() => !instance.snapshot().live.actualPending);
  f.raw.answer(JSON.stringify({ version: 1, choice: 'ENTER' }));
  assert.equal((await instance.consider({ requestId: 'enter', selection })).kind, 'DECIDED'); await idle();
  f.raw.answer(wire('SPEAK', 'SYNTHETIC_BODY_MUST_STAY_PRIVATE'));
  assert.equal((await instance.considerSevenWithBody({ requestId: 'none', selection })).kind, 'UNKNOWN'); await idle();
  assert.equal(instance.snapshot().live.lastCycle?.inputTaken, false);
  assert(!f.raw.calls.at(-1)!.messages.includes('SYNTHETIC_QUEUED_BODY_INPUT'));
  instance.replaceContextGrant({ purpose: 'PUBLISHED_MEMORY_FOR_EXPLICIT_LIVE_CHOICE', refs: [], read: true, choiceUse: true, disclosure: 'BOUND_ROUTE' });
  const next = instance.select(emptySlots());
  f.raw.answer(wire('SPEAK', 'SYNTHETIC_BOUND_BODY_OUTPUT'));
  const result = await instance.considerSevenWithBody({ requestId: 'bound', selection: next }); await idle();
  assert.equal(result.kind, 'SELECTED'); assert.equal(result.option, 'SPEAK'); assert(!('expression' in result));
  assert.equal((await stream.next('PUBLIC_TEXT')).text, 'SYNTHETIC_BOUND_BODY_OUTPUT');
  stream.expectEnd(); await instance.close(); await until(() => stream.ended());
  assert.deepEqual(stream.frames.filter(frame => frame.kind === 'PUBLIC_TEXT').map(frame => frame.text), ['SYNTHETIC_BOUND_BODY_OUTPUT']);
  assert.equal(f.raw.calls.length, 3); f.complete();
});

test('launcher freezes the Body declaration before its first asynchronous startup boundary', async t => {
  const f = await memoryFlowFixture(t, 'scripted'), body = bodyFixture(), config = await f.config();
  t.after(() => body.owner.close());
  const declared = { ...body.config, expected: { ...body.config.expected }, channel: { ...body.config.channel } };
  const pending = f.launch({ ...config, bodyChoice: declared, choice: { ...config.choice, timeoutMs: 5000 } });
  declared.expected.sourceEpoch = 'changed-after-parse'; declared.channel.unit = 'changed-unit'; declared.clock = systemWall;
  const instance = await pending, selection = instance.select(emptySlots());
  assert.equal(body.count(), 0);
  f.raw.answer(JSON.stringify({ version: 1, choice: 'ENTER' }));
  assert.equal((await instance.consider({ requestId: 'copy-enter', selection })).kind, 'DECIDED');
  await until(() => !instance.snapshot().live.actualPending);
  f.raw.answer(wire('SILENT'));
  assert.equal((await instance.considerSevenWithBody({ requestId: 'copied-body', selection })).kind, 'SELECTED');
  await until(() => !instance.snapshot().live.actualPending);
  assert(f.raw.calls.at(-1)!.messages.includes('body-observation-for-explicit-choice'));
  assert(!f.raw.calls.at(-1)!.messages.includes('changed-after-parse')); f.complete();
});

test('the native timed-offer Body tail is after authority and before any retained output', async t => {
  const time = createManualLiveChoiceClock(100), port = await freePort(), order: string[] = [];
  const service = createChatHttpService({ publicOrigin: `https://localhost:${port}`,
    sender: { id: 'sender', displayName: 'Synthetic sender' }, channel: { id: 'channel', displayName: 'Synthetic channel' },
    clock: Object.freeze({ wall: Date.now, monotonic: time.read }) });
  const read: LiveReadCurrent = (binding, phase) => { if (phase === 'OUTPUT') order.push('authority'); return { kind: 'current', binding }; };
  const bound = bindLivePortForHost(service, read, () => service.owner.bindLive({ run: { id: 'synthetic-body-run',
    generation: 0, consentRevision: 0, runtimeEpoch: 0, artifactId: null }, routeLease: 'synthetic-body-route', readCurrent: read }));
  const sockets = new Set<Duplex>(), server = createServer({ key: KEY, cert: CERT }, service.handler);
  server.on('connection', socket => { sockets.add(socket); socket.once('close', () => sockets.delete(socket)); });
  t.after(async () => { service.owner.close(); server.closeAllConnections(); for (const socket of sockets) socket.destroy();
    await new Promise<void>(resolve => server.close(() => resolve())); });
  await new Promise<void>((resolve, reject) => { server.once('error', reject); server.listen(port, '127.0.0.1', resolve); });
  const client = tlsClient(t, port), session = await login(client, () => service.owner.issuePairingCode()), stream = await client.events(session);
  await stream.next('READY');
  // This direct seam test does not claim to execute the Host's private closure or simulate OS preemption.
  const deniedId = randomUUID();
  assert.deepEqual(bound.timedOffer!({ operationId: deniedId, text: 'Synthetic denied tail' }, () => { order.push('body-tail'); return false; }),
    { kind: 'NOT_SENT', code: 'UNAVAILABLE' });
  assert.deepEqual(order, ['authority', 'authority', 'body-tail']); assert.equal(bound.port.receipt(deniedId), null);
  const acceptedId = randomUUID();
  assert.equal(bound.timedOffer!({ operationId: acceptedId, text: 'Synthetic admitted tail' }, () => true).kind, 'UNKNOWN');
  assert.equal((await stream.next('PUBLIC_TEXT')).text, 'Synthetic admitted tail');
  stream.expectEnd(); service.owner.close(); await until(() => stream.ended());
  assert.deepEqual(stream.frames.filter(frame => frame.kind === 'PUBLIC_TEXT').map(frame => frame.text), ['Synthetic admitted tail']);
});
