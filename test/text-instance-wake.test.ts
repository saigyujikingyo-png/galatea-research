import assert from 'node:assert/strict';
import { join } from 'node:path';
import { test } from 'node:test';
import type { TestContext } from 'node:test';
import { generateKeySet } from '../src/anchored-codec.ts';
import { AnchoredVault } from '../src/anchored-vault.ts';
import { createAnchoredLiveChoiceWorker, createAnchoredPublishedMemoryLiveDeliveryHost } from '../src/anchored-published-memory-live-choice-host.ts';
import { createChatHttpService } from '../src/chat-http-service.ts';
import { createLinuxMemoryAdmission } from '../src/linux-memory-admission.ts';
import type { LinuxMemoryAdmission } from '../src/linux-memory-admission.ts';
import type { WakeOpportunityRequest, WakeOpportunityResult } from '../src/live-choice-host.ts';
import { LocalSqliteAuthority } from '../src/local-sqlite-authority.ts';
import { MemoryStore } from '../src/store.ts';
import { admission, configFor, decision, emptySlots, freePort, launcher, provision, scriptedRaw, tempRoot, tick, WHO } from './fixtures/text-instance-launcher-child.ts';
import { login, receive, tlsClient } from './fixtures/text-instance-inbox-wiring.ts';

async function launcherFixture(t: TestContext) {
  const root = tempRoot(), raw = scriptedRaw(), memory = admission();
  t.diagnostic(`WAKE_AUTHOR_SYNTHETIC_ROOT: ${root}`);
  t.after(() => memory.close());
  provision(root);
  const config = configFor({ root, raw: raw.raw, memory, keys: generateKeySet(), port: await freePort(), mode: 'create', scopeId: null });
  const instance = await launcher(t)(config);
  return { instance, config, raw };
}

function nativeFixture(t: TestContext, options: { decide?: boolean; memory?: LinuxMemoryAdmission } = {}) {
  const root = tempRoot(), raw = scriptedRaw(), memory = options.memory ?? admission();
  t.diagnostic(`WAKE_AUTHOR_SYNTHETIC_ROOT: ${root}`);
  const authority = LocalSqliteAuthority.create({ directory: join(root, 'authority'), authorityId: 'synthetic-wake', custodyDomain: 'synthetic-wake-custody' });
  let vault: AnchoredVault | undefined, service: ReturnType<typeof createChatHttpService> | undefined;
  let host: ReturnType<typeof createAnchoredPublishedMemoryLiveDeliveryHost> | undefined;
  t.after(() => { host?.close(); service?.owner.close(); memory.close(); vault?.close(); authority.close(); });
  vault = AnchoredVault.create({ directory: join(root, 'vault'), vaultId: 'synthetic-wake', identity: 'synthetic-wake',
    storageDomain: 'synthetic-wake-storage', authority, keys: generateKeySet() }, 16);
  const scope = vault.store.ensureScope(WHO), run = vault.store.beginRun(scope);
  service = createChatHttpService({ publicOrigin: 'https://localhost',
    sender: { id: 'wake-sender', displayName: 'Synthetic sender' }, channel: { id: 'wake-channel', displayName: 'Synthetic channel' } });
  const worker = createAnchoredLiveChoiceWorker({ vault, raw: raw.raw, memory, limits: { total: 16, hourly: 16, daily: 16 } });
  host = createAnchoredPublishedMemoryLiveDeliveryHost({ worker, run, identity: WHO, service,
    route: { lease: 'synthetic-wake-route', senderId: 'wake-sender', channelId: 'wake-channel', decide: options.decide ?? true, takeInput: true, express: true },
    contextGrant: { purpose: 'PUBLISHED_MEMORY_FOR_EXPLICIT_LIVE_CHOICE', refs: [], read: true, choiceUse: true, disclosure: 'NONE' },
    timeoutMs: 5000 });
  return { host, vault, scope, raw };
}

function nativeAudit(t: TestContext) {
  const claim = t.mock.method(AnchoredVault.prototype, 'claim');
  const reserve = t.mock.method(AnchoredVault.prototype, 'reserve');
  const receipt = t.mock.method(AnchoredVault.prototype, 'requestReceipt');
  const pws = t.mock.method(MemoryStore.prototype, 'retrievalSnapshotForRun');
  return { claim, reserve, receipt, pws, counts: () => ({ claims: claim.mock.callCount(), reserves: reserve.mock.callCount(),
    receipts: receipt.mock.callCount(), reads: pws.mock.callCount() }) };
}

function payloads(messages: string): Record<string, unknown>[] {
  return (JSON.parse(messages) as Array<{ role: string; content: string }>).filter(message => message.role === 'user')
    .map(message => JSON.parse(message.content) as Record<string, unknown>);
}

test('wake author: actual launcher forwards the current selection and request identity through one native opportunity', async t => {
  const { instance, raw } = await launcherFixture(t);
  const retired = instance.select(emptySlots());
  const exactText = 'Synthetic wakecobalt working memory for one private participation choice.';
  const sourceRef = instance.admitSelected({ nativeId: 'wakecobalt-source', exactText });
  instance.approveQuote({ nativeId: 'wakecobalt-source', sourceRef, exactText });
  const found = instance.recall({ query: 'wakecobalt', limit: 4 });
  assert.equal(found.length, 1);
  const ref = { id: found[0]!.id, revision: found[0]!.revision };
  instance.replaceContextGrant({ purpose: 'PUBLISHED_MEMORY_FOR_EXPLICIT_LIVE_CHOICE', refs: [ref], read: true, choiceUse: true, disclosure: 'NONE' });
  assert.deepEqual(await instance.wakeOnce({ requestId: 'retired-selection', selection: retired }), { kind: 'NOT_STARTED', code: 'AUTHORITY_DENIED' });
  assert.deepEqual(instance.reconcileReceipt('retired-selection'), { kind: 'UNCHANGED', receipt: null });
  const selection = instance.select({ ...emptySlots(), goal: ref });
  const request: WakeOpportunityRequest = Object.freeze({ requestId: 'wake-current-memory', selection });
  raw.answer(decision('REST'));
  const waking = instance.wakeOnce(request);
  assert.deepEqual(await instance.consider({ requestId: 'competing-general-cycle', selection }), { kind: 'NOT_STARTED', code: 'BUSY' });
  const result: WakeOpportunityResult = await waking;
  assert.deepEqual(result, { kind: 'DECIDED', cycleId: request.requestId, choice: 'REST', delivery: null });
  await tick();
  assert.equal(raw.calls.length, 1);
  assert.equal(raw.calls[0]!.requestId, request.requestId);
  assert.deepEqual(raw.gates, [true]);
  const data = payloads(raw.calls[0]!.messages);
  assert.deepEqual(data.map(value => value.purpose), ['live-participation-choice', 'published-working-memory-for-live-choice']);
  assert.deepEqual(data[0], { version: 1, purpose: 'live-participation-choice', cycleId: request.requestId, mode: 'AWAY', input: null });
  assert.deepEqual((data[1]!.slots as Record<string, unknown>).goal, { ref, kind: found[0]!.kind, basis: found[0]!.basis,
    statement: exactText, validFrom: found[0]!.validFrom, validTo: found[0]!.validTo });
  assert.equal(instance.snapshot().live.lastCycle?.inputTaken, false);
  assert.equal(instance.snapshot().live.callsConsumed, 1);
  assert.deepEqual(instance.reconcileReceipt(request.requestId), { kind: 'UNCHANGED',
    receipt: { state: 'completed_no_output', reserved: true, deliveryId: null } });
  assert.deepEqual(instance.reconcileReceipt('competing-general-cycle'), { kind: 'UNCHANGED', receipt: null });
});

test('wake author: launcher and native worker host reject closed hostile fields without evaluating caller code', async t => {
  for (const boundary of ['launcher', 'native-host'] as const) await t.test(boundary, async t => {
    const audit = nativeAudit(t);
    const f = boundary === 'launcher' ? await launcherFixture(t) : nativeFixture(t);
    const target = 'instance' in f ? f.instance : f.host;
    const selection = target.select(emptySlots()), base = { requestId: 'closed-wake', selection };
    let touches = 0;
    const trap = (): never => { touches++; throw new Error('HOSTILE_WAKE_FIELD_EXECUTED'); };
    const proxy = new Proxy(base, { get: trap, getPrototypeOf: trap, ownKeys: trap, getOwnPropertyDescriptor: trap });
    const revoked = Proxy.revocable(base, {}); revoked.revoke();
    const malformed: unknown[] = [null, undefined, [], { selection }, { requestId: base.requestId }, proxy, revoked.proxy,
      Object.assign(Object.create({ foreign: true }), base), { ...base, [Symbol('extra')]: true },
      Object.defineProperty({ ...base }, 'requestId', { value: base.requestId, enumerable: false }),
      { ...base, requestId: { toString: trap, [Symbol.toPrimitive]: trap } }];
    for (const field of ['inbox', 'recall', 'receiptContext', 'body', 'clock', 'permission', 'permissions', 'raw', 'worker', 'run', 'route', 'memory', 'timeoutMs', 'then'])
      malformed.push({ ...base, [field]: undefined });
    for (const field of ['requestId', 'selection', 'receiptContext'])
      malformed.push(Object.defineProperty({ ...base }, field, { get: trap, enumerable: true }));
    for (const requestId of ['', ' ', '\n', 'x'.repeat(129), '\ud800']) malformed.push({ ...base, requestId });
    const before = audit.counts();
    for (const value of malformed)
      assert.deepEqual(await target.wakeOnce(value as WakeOpportunityRequest), { kind: 'NOT_STARTED', code: 'INVALID_REQUEST' });
    assert.deepEqual(audit.counts(), before);
    for (const forged of [new Proxy(selection, { get: trap, getPrototypeOf: trap, ownKeys: trap }),
      Object.defineProperty({}, 'version', { get: trap, enumerable: true }), { ...selection }])
      assert.deepEqual(await target.wakeOnce({ ...base, selection: forged } as WakeOpportunityRequest), { kind: 'NOT_STARTED', code: 'AUTHORITY_DENIED' });
    assert.equal(touches, 0);
    assert.equal(f.raw.calls.length, 0);
    assert.equal(audit.claim.mock.callCount(), 0);
    assert.equal(audit.reserve.mock.callCount(), 0);
    f.raw.answer(decision('REST'));
    assert.deepEqual(await target.wakeOnce(Object.assign(Object.create(null), base) as WakeOpportunityRequest),
      { kind: 'DECIDED', cycleId: base.requestId, choice: 'REST', delivery: null });
    await tick();
    target.pause();
    assert.deepEqual(await target.wakeOnce(proxy), { kind: 'NOT_STARTED', code: 'PAUSED' });
    await target.close();
    assert.deepEqual(await target.wakeOnce(proxy), { kind: 'NOT_STARTED', code: 'CLOSED' });
    assert.equal(touches, 0);
  });
});

test('wake author: ENTER does not continue and NOT_AWAY leaves the original queued live input untouched', async t => {
  const audit = nativeAudit(t), { instance, raw, config } = await launcherFixture(t);
  const client = tlsClient(t, config.tls.port), session = await login(client, () => instance.issuePairingCode());
  const stream = await client.events(session), ready = await stream.next('READY');
  const text = 'Synthetic queued input reserved for an explicit participating cycle.';
  const incoming = await receive(client, session, text, 'live', ready);
  const selection = instance.select(emptySlots());
  raw.answer(decision('ENTER'));
  assert.deepEqual(await instance.wakeOnce({ requestId: 'wake-enter', selection }),
    { kind: 'DECIDED', cycleId: 'wake-enter', choice: 'ENTER', delivery: null });
  await tick();
  assert.equal(instance.snapshot().live.state, 'PARTICIPATING');
  assert.equal(instance.snapshot().live.lastCycle?.inputTaken, false);
  assert.equal(payloads(raw.calls[0]!.messages)[0]!.input, null);
  const before = audit.counts(), snapshot = instance.snapshot();
  assert.deepEqual(await instance.wakeOnce({ requestId: 'wake-already-participating', selection }), { kind: 'NOT_STARTED', code: 'NOT_AWAY' });
  assert.deepEqual(await instance.wakeOnce({ requestId: 'wake-enter', selection }), { kind: 'NOT_STARTED', code: 'NOT_AWAY' });
  assert.deepEqual(audit.counts(), before);
  assert.deepEqual(instance.snapshot(), snapshot);
  assert.equal(raw.calls.length, 1);
  assert.deepEqual(instance.reconcileReceipt('wake-already-participating'), { kind: 'UNCHANGED', receipt: null });
  raw.answer(decision('SILENT'));
  const general = instance.consider({ requestId: 'explicit-general-input', selection });
  assert.deepEqual(await instance.wakeOnce({ requestId: 'wake-during-general', selection }), { kind: 'NOT_STARTED', code: 'BUSY' });
  assert.deepEqual(await general, { kind: 'DECIDED', cycleId: 'explicit-general-input', choice: 'SILENT', delivery: null });
  await tick();
  const input = payloads(raw.calls[1]!.messages)[0]!.input as Record<string, unknown>;
  assert.equal(input.kind, 'LIVE_INPUT_VOLATILE');
  assert.equal(input.text, text);
  assert.equal(input.clientMessageId, incoming.body.clientMessageId);
  assert.equal(input.messageId, incoming.receipt.messageId);
  assert.equal(instance.snapshot().live.lastCycle?.inputTaken, true);
  raw.answer(JSON.stringify({ version: 1, option: 'REST' }));
  assert.deepEqual(await instance.considerSeven({ requestId: 'explicit-seven', selection }),
    { kind: 'SELECTED', cycleId: 'explicit-seven', option: 'REST', delivery: null });
  await tick();
  assert.equal(raw.calls.length, 3);
  assert.equal(payloads(raw.calls[2]!.messages)[0]!.input, null);
  assert.equal(instance.snapshot().live.state, 'PARTICIPATING');
  assert.equal(stream.frames.some(frame => frame.kind === 'PUBLIC_TEXT'), false);
  stream.expectEnd();
  await instance.close();
});

test('wake author: original native receipts stop duplicate PWS reads, claims, reservations and dispatch across outcomes', async t => {
  const audit = nativeAudit(t), f = nativeFixture(t);
  const selection = f.host.select(emptySlots());
  const originalReceipt = AnchoredVault.prototype.requestReceipt;
  for (const key of ['claim', 'reserve', 'requestReceipt'] as const)
    Object.defineProperty(f.vault, key, { value: () => { throw new Error('INSTANCE_SHADOW_MUST_NOT_REPLACE_NATIVE_AUTHORITY'); } });
  f.raw.answer(decision('REST'));
  assert.deepEqual(await f.host.wakeOnce({ requestId: 'native-wake-rest', selection }),
    { kind: 'DECIDED', cycleId: 'native-wake-rest', choice: 'REST', delivery: null });
  await tick();
  assert.equal(audit.claim.mock.callCount(), 1);
  assert.equal(audit.reserve.mock.callCount(), 1);
  assert.equal(audit.claim.mock.calls[0]!.arguments[0], 'native-wake-rest');
  assert.match(audit.claim.mock.calls[0]!.arguments[1], /^anchored-published-memory-live-delivery-v1:[0-9a-f]{64}$/u);
  assert.equal(audit.reserve.mock.calls[0]!.arguments[0], 'native-wake-rest');
  assert.ok(audit.pws.mock.callCount() > 0);
  const duplicate = async (requestId: string, selected = selection) => {
    const before = audit.counts(), dispatched = f.raw.calls.length, snapshot = f.host.snapshot();
    const receipt = originalReceipt.call(f.vault, requestId);
    const receiptReads = audit.receipt.mock.callCount();
    assert.deepEqual(await f.host.wakeOnce({ requestId, selection: selected }), { kind: 'NOT_STARTED', code: 'INTERACTION_TERMINATED' });
    assert.deepEqual(audit.counts(), { ...before, receipts: receiptReads + 1 });
    assert.equal(f.raw.calls.length, dispatched);
    assert.deepEqual(f.host.snapshot(), snapshot);
    assert.deepEqual(originalReceipt.call(f.vault, requestId), receipt);
  };
  await duplicate('native-wake-rest');
  f.raw.answer(decision('REST'));
  assert.equal((await f.host.consider({ requestId: 'original-general-rest', selection })).kind, 'DECIDED');
  await tick();
  await duplicate('original-general-rest');
  f.raw.answer(decision('PUBLIC_TEXT', 'Synthetic disallowed AWAY output'));
  assert.deepEqual(await f.host.wakeOnce({ requestId: 'invalid-away-output', selection }),
    { kind: 'UNKNOWN', cycleId: 'invalid-away-output', code: 'INVALID_DECISION' });
  await tick();
  assert.deepEqual(originalReceipt.call(f.vault, 'invalid-away-output'), { state: 'unknown', reserved: true, deliveryId: null });
  await duplicate('invalid-away-output');
  AnchoredVault.prototype.claim.call(f.vault, 'existing-native-pending', 'synthetic-prior-claim');
  assert.deepEqual(originalReceipt.call(f.vault, 'existing-native-pending'), { state: 'pending', reserved: false, deliveryId: null });
  await duplicate('existing-native-pending');
  f.host.select(emptySlots());
  await duplicate('native-wake-rest');
  assert.equal(f.raw.calls.length, 3);
  assert.equal(audit.reserve.mock.callCount(), 3);
  assert.equal(f.vault.reserved, 3);
});

test('wake author: native route, run and memory gates remain authoritative before claim or dispatch', async t => {
  for (const boundary of ['route', 'run', 'memory'] as const) await t.test(boundary, async t => {
    const audit = nativeAudit(t);
    const memory = boundary === 'memory' ? createLinuxMemoryAdmission({ minimumAvailableBytes: 1024 * 1024, maxSampleAgeMs: 1000 },
      { platform: 'linux', readMeminfo: () => 'MemTotal: 8388608 kB\nMemAvailable: 1 kB\n' }) : admission();
    const f = nativeFixture(t, { memory, decide: boundary !== 'route' }), selection = f.host.select(emptySlots());
    if (boundary === 'run') f.vault.store.setLearningConsent(f.scope, !f.scope.learningAllowed);
    const before = audit.counts();
    assert.deepEqual(await f.host.wakeOnce({ requestId: 'native-denied-' + boundary, selection }),
      { kind: 'NOT_STARTED', code: boundary === 'route' ? 'AUTHORITY_DENIED' : boundary === 'run' ? 'CLOSED' : 'MEMORY_DENIED' });
    assert.equal(audit.pws.mock.callCount(), before.reads);
    assert.equal(audit.claim.mock.callCount(), 0);
    assert.equal(audit.reserve.mock.callCount(), 0);
    assert.equal(f.raw.calls.length, 0);
    assert.equal(f.vault.requestReceipt('native-denied-' + boundary), null);
  });
});
