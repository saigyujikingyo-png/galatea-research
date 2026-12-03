import assert from 'node:assert/strict';
import { test } from 'node:test';
import type { TestContext } from 'node:test';
import { lstatSync, mkdirSync, realpathSync, rmSync } from 'node:fs';
import { basename, dirname, join } from 'node:path';
import { tmpdir } from 'node:os';
import { generateKeySet } from '../src/anchored-codec.ts';
import { AnchoredVault } from '../src/anchored-vault.ts';
import { copyRecallQuery } from '../src/cognitive-seven-choice.ts';
import type { RecallCandidates } from '../src/cognitive-seven-choice.ts';
import type { SourceRef } from '../src/contracts.ts';
import { MemoryStore } from '../src/store.ts';
import type { PublishedMemoryLiveChoiceConfig } from '../src/published-memory-live-choice-host.ts';
import type { TextInstance } from '../src/text-instance-launcher.ts';
import { launchTextInstance } from '../src/text-instance-launcher.ts';
import { createAnchoredLiveChoiceWorker, createAnchoredPublishedMemoryLiveDeliveryHost } from '../src/anchored-published-memory-live-choice-host.ts';
import { createAnchoredSelectedTextControl } from '../src/anchored-selected-text-control.ts';
import { createChatHttpService } from '../src/chat-http-service.ts';
import { LocalSqliteAuthority } from '../src/local-sqlite-authority.ts';
import { createManualLiveChoiceClock } from '../src/passive-time.ts';
import { claim, publish } from './retrieval-fixtures.ts';
import { admission, configFor, decision, emptySlots, freePort, provision, scriptedRaw, tempRoot, until, WHO } from './fixtures/text-instance-launcher-child.ts';
import { login, receive, tlsClient } from './fixtures/text-instance-inbox-wiring.ts';

const seven = (option: string) => JSON.stringify({ version: 1, option });
const grant = (refs: readonly SourceRef[] = []): PublishedMemoryLiveChoiceConfig['contextGrant'] => ({
  purpose: 'PUBLISHED_MEMORY_FOR_EXPLICIT_LIVE_CHOICE', refs, read: true, choiceUse: true, disclosure: 'NONE',
});
const code = (expected: string) => (error: unknown) => (error as { code?: unknown }).code === expected;

/** Only this new task's successful pure-synthetic roots are removed, after original owners close. */
function cleanup(t: TestContext, root: string, close: () => Promise<void>) {
  const parent = realpathSync(tmpdir()), owned = realpathSync(root), identity = lstatSync(root);
  let completed = false;
  t.after(async () => {
    try {
      await close();
      if (!completed || t.signal.aborted) { t.diagnostic(`GRANT_RECALL_TEMP_RETAINED: ${owned}`); return; }
      assert.equal(realpathSync(root), owned); assert.equal(dirname(owned), parent);
      assert.match(basename(owned), /^text-instance-launcher-[A-Za-z0-9]+$/u);
      const current = lstatSync(root);
      assert(current.isDirectory() && !current.isSymbolicLink());
      assert.equal(current.dev, identity.dev); assert.equal(current.ino, identity.ino);
      rmSync(owned, { recursive: true });
    } catch (error) { t.diagnostic(`GRANT_RECALL_TEMP_RETAINED: ${owned}`); throw error; }
  });
  return () => { completed = true; };
}

async function fixture(t: TestContext, recall = true, inboxTtlMs?: number) {
  const root = tempRoot(), keys = generateKeySet(), memory = admission(), script = scriptedRaw();
  provision(root);
  const config = configFor({ mode: 'create', root, keys, scopeId: null, port: await freePort(), raw: script.raw, memory });
  if (inboxTtlMs !== undefined) mkdirSync(join(root, 'inbox'), { mode: 0o700 });
  const instance = await launchTextInstance({ ...config,
    ...(inboxTtlMs === undefined ? {} : { inbox: { mode: 'create', directory: join(root, 'inbox'), journalId: 'synthetic-grant-recall', ttlMs: inboxTtlMs } }),
    quotation: { ...config.quotation,
    permissions: { ...config.quotation.permissions, recall } } });
  const complete = cleanup(t, root, async () => { await instance.close(); await until(() => !instance.snapshot().live.actualPending); memory.close(); });
  const request = (requestId: string) => ({ requestId, selection: instance.select(emptySlots()) });
  const idle = () => until(() => !instance.snapshot().live.actualPending);
  const enter = async (id = 'enter') => {
    script.answer(decision('ENTER'));
    assert.equal((await instance.consider(request(id))).kind, 'DECIDED'); await idle();
  };
  const publish = (id: string, text: string) => {
    const sourceRef = instance.admitSelected({ nativeId: id, exactText: text });
    const receipt = instance.approveQuote({ nativeId: id, sourceRef, exactText: text });
    return { sourceRef, ref: { id: receipt.id, revision: 1 } };
  };
  return { instance, script, request, idle, enter, publish, complete, port: config.tls.port };
}

test('replacement keeps the original instance, participation, budget and history; old selections and contexts retire', async t => {
  const f = await fixture(t), oldContext = f.instance.openReceiptContext();
  await f.enter();
  const memory = f.publish('published', 'Synthetic amber goal').ref;
  const old = f.instance.select(emptySlots()), before = f.instance.snapshot();
  f.instance.replaceContextGrant(grant([memory]));
  assert.deepEqual(f.instance.snapshot(), before);
  assert.equal(oldContext.read().kind, 'UNAVAILABLE');
  const nextContext = f.instance.openReceiptContext(), empty = nextContext.read();
  assert.equal(empty.kind, 'AVAILABLE'); assert.deepEqual(empty.entries, []);
  assert.deepEqual(await f.instance.consider({ requestId: 'old-selection', selection: old }), { kind: 'NOT_STARTED', code: 'AUTHORITY_DENIED' });
  f.script.answer(seven('SILENT'));
  const selection = f.instance.select({ ...emptySlots(), goal: memory });
  assert.equal((await f.instance.considerSeven({ requestId: 'new-selection', selection, receiptContext: nextContext })).kind, 'SELECTED');
  await f.idle();
  assert.equal(f.script.calls.length, 2);
  assert.ok(f.script.calls[1]!.messages.includes('Synthetic amber goal'));
  assert.equal(f.instance.snapshot().live.callsConsumed, 2);
  const fresh = nextContext.read(); assert.equal(fresh.kind, 'AVAILABLE'); assert.equal(fresh.entries.length, 1);
  f.instance.replaceContextGrant(grant([memory]));
  assert.equal(nextContext.read().kind, 'UNAVAILABLE', 'identical bytes still create a new generation');
  const repeated = f.instance.openReceiptContext().read(); assert.equal(repeated.kind, 'AVAILABLE'); assert.deepEqual(repeated.entries, []);
  assert.deepEqual(await f.instance.considerSeven({ requestId: 'old-again', selection }), { kind: 'NOT_STARTED', code: 'AUTHORITY_DENIED' });
  f.complete();
});

test('bad replacement is atomic; copied input, stale references and accessors cannot retire the valid selection', async t => {
  const f = await fixture(t), memory = f.publish('kept', 'Synthetic kept memory').ref;
  f.instance.replaceContextGrant(grant([memory]));
  const selection = f.instance.select({ ...emptySlots(), goal: memory });
  let getters = 0;
  const invalid = [grant([memory, memory]), grant([{ ...memory, revision: 2 }]),
    { ...grant(), get refs() { getters++; return []; } }, { ...grant(), extra: true }];
  for (const input of invalid) assert.throws(() => f.instance.replaceContextGrant(input), code('GRANT_REFUSED'));
  assert.equal(getters, 0);
  f.script.answer(decision('ENTER'));
  assert.equal((await f.instance.consider({ requestId: 'still-current', selection })).kind, 'DECIDED'); await f.idle();
  const mutableRefs = [memory], mutable = grant(mutableRefs);
  f.instance.replaceContextGrant(mutable);
  mutableRefs.length = 0;
  assert.doesNotThrow(() => f.instance.select({ ...emptySlots(), goal: memory }));
  f.complete();
});

test('a late native ACK keeps its original delivery and durable reconciliation after grant replacement', async t => {
  const f = await fixture(t), context = f.instance.openReceiptContext();
  const client = tlsClient(t, f.port), session = await login(client, () => f.instance.issuePairingCode());
  const stream = await client.events(session); await stream.next('READY'); await f.enter();
  f.script.answer(JSON.stringify({ version: 1, option: 'SPEAK', text: 'Synthetic old-grant offer' }));
  const sent = await f.instance.considerSeven(f.request('old-offer')); await f.idle();
  assert.equal(sent.kind, 'SELECTED'); assert.equal(sent.option, 'SPEAK'); assert.equal(sent.delivery.kind, 'UNKNOWN');
  const operationId = sent.delivery.operationId;
  await until(() => stream.frames.some(frame => frame.operationId === operationId));
  const frame = stream.frames.find(value => value.operationId === operationId)!;
  const ref = f.publish('new-grant', 'Synthetic next grant memory').ref;
  f.instance.replaceContextGrant(grant([ref]));
  assert.equal(context.read().kind, 'UNAVAILABLE');
  const fresh = f.instance.openReceiptContext();
  const ack = await client.call('POST', '/api/live/acks', session, { version: 1, serverEpoch: frame.serverEpoch,
    roomEpoch: frame.roomEpoch, streamId: frame.streamId, operationId, ackNonce: frame.ackNonce });
  assert.equal(ack.status, 200);
  assert.deepEqual(f.instance.reconcileReceipt('old-offer'), { kind: 'ACKNOWLEDGED',
    receipt: { state: 'acknowledged', reserved: true, deliveryId: operationId } });
  const view = fresh.read(); assert.equal(view.kind, 'AVAILABLE'); assert.deepEqual(view.entries, []);
  assert.equal(f.instance.snapshot().live.callsConsumed, 2); assert.equal(f.script.calls.length, 2);
  assert.equal(stream.frames.filter(value => value.kind === 'PUBLIC_TEXT').length, 1); f.complete();
});

for (const option of ['SPEAK', 'ASK'] as const) for (const disclosure of ['NONE', 'BOUND_ROUTE'] as const)
  test(`bound private query with empty selection obeys disclosure ${disclosure} for ${option}`, async t => {
    const f = await fixture(t), query = `Synthetic private ${option} query`;
    f.instance.replaceContextGrant({ ...grant(), disclosure });
    const client = tlsClient(t, f.port), session = await login(client, () => f.instance.issuePairingCode());
    const stream = await client.events(session); await stream.next('READY'); await f.enter();
    const search = t.mock.method(MemoryStore.prototype, 'searchPublishedRefsForRun', () => { throw new Error('NO_RECALL_SELECTED'); });
    f.script.answer(JSON.stringify({ version: 1, option, text: query }));
    const result = await f.instance.considerSeven({ ...f.request(`query-${option}`), recall: { query, limit: 1 } });
    await f.idle();
    assert(f.script.calls[1]!.messages.includes('bound-private-recall-query'));
    assert(f.script.calls[1]!.messages.includes(query));
    assert.equal(search.mock.callCount(), 0); assert.equal(f.script.calls.length, 2);
    if (disclosure === 'NONE') {
      assert.deepEqual(result, { kind: 'UNKNOWN', cycleId: `query-${option}`, code: 'CURRENTNESS' });
      await client.call('GET', '/api/session', session);
      assert.equal(stream.frames.filter(frame => frame.kind === 'PUBLIC_TEXT').length, 0);
    } else {
      assert.equal(result.kind, 'SELECTED'); assert.equal(result.option, option);
      assert.equal(result.delivery.kind, 'UNKNOWN');
      await until(() => stream.frames.some(frame => frame.kind === 'PUBLIC_TEXT'));
      assert.deepEqual(stream.frames.filter(frame => frame.kind === 'PUBLIC_TEXT').map(frame => frame.text), [query]);
    }
    f.complete();
  });

for (const field of ['run', 'identity'] as const) for (const hostile of ['accessor', 'proxy'] as const)
  test(`native recall binding rejects ${field} ${hostile} without executing caller code`, async t => {
    const root = tempRoot(), script = scriptedRaw(), memory = admission();
    const authority = LocalSqliteAuthority.create({ directory: join(root, 'authority'), authorityId: 'synthetic', custodyDomain: 'synthetic-authority' });
    const vault = AnchoredVault.create({ directory: join(root, 'vault'), vaultId: 'synthetic', identity: 'synthetic',
      storageDomain: 'synthetic-storage', authority, keys: generateKeySet() }, 8);
    const run = vault.store.beginRun(vault.store.ensureScope(WHO));
    const service = createChatHttpService({ publicOrigin: 'https://localhost:7777',
      sender: { id: 'sender', displayName: 'Synthetic sender' }, channel: { id: 'channel', displayName: 'Synthetic channel' } });
    const control = createAnchoredSelectedTextControl({ vault, run, identity: WHO,
      sourceBinding: { namespace: 'synthetic', speakerId: 'external', speakerRole: 'third_party', mode: 'quotation' },
      permissions: { admit: false, publishQuote: false, recall: true, correct: false, revoke: false } });
    const worker = createAnchoredLiveChoiceWorker({ vault, raw: script.raw, memory, limits: { total: 8, hourly: 8, daily: 8 } });
    const config = { worker, run, identity: WHO, service,
      route: { lease: 'synthetic-route', senderId: 'sender', channelId: 'channel', decide: true, takeInput: false, express: true as const },
      contextGrant: grant(), timeoutMs: 5000 };
    let host: ReturnType<typeof createAnchoredPublishedMemoryLiveDeliveryHost> | undefined;
    const complete = cleanup(t, root, async () => {
      host?.close(); control.close(); service.owner.close();
      if (host) await until(() => !host!.snapshot().actualPending);
      vault.close(); authority.close(); memory.close();
    });
    let hooks = 0;
    const original = config[field], key = field === 'run' ? 'id' : 'tenantId';
    const hostileValue = hostile === 'proxy' ? new Proxy(original, {
      get(target, property, receiver) { hooks++; return Reflect.get(target, property, receiver); },
      ownKeys(target) { hooks++; return Reflect.ownKeys(target); },
      getPrototypeOf(target) { hooks++; return Reflect.getPrototypeOf(target); },
    }) : Object.defineProperty({ ...original }, key, { enumerable: true,
      get() { hooks++; return Reflect.get(original, key); } });
    assert.throws(() => createAnchoredPublishedMemoryLiveDeliveryHost({ ...config, [field]: hostileValue }, control), code('INVALID_CONFIG'));
    assert.equal(hooks, 0);
    host = createAnchoredPublishedMemoryLiveDeliveryHost(config, control);
    script.answer(decision('ENTER'));
    assert.equal((await host.consider({ requestId: 'enter', selection: host.select(emptySlots()) })).kind, 'DECIDED');
    await until(() => !host!.snapshot().actualPending);
    script.answer(seven('RECALL'));
    const result = await host.considerSeven({ requestId: 'normal-binding', selection: host.select(emptySlots()), recall: { query: 'amber', limit: 1 } });
    await until(() => !host!.snapshot().actualPending);
    assert.equal(result.kind, 'SELECTED'); assert.equal(result.option, 'RECALL');
    assert.deepEqual(host.readRecallCandidates(result.candidates), []); assert.equal(script.calls.length, 2);
    complete();
  });

test('a permanently fenced PWS cannot be restored by replacing its grant', async t => {
  const f = await fixture(t), memory = f.publish('outside', 'Synthetic outside grant').ref;
  assert.throws(() => f.instance.select({ ...emptySlots(), goal: memory }), code('SELECTION_REFUSED'));
  assert.throws(() => f.instance.replaceContextGrant(grant([memory])), code('GRANT_REFUSED'));
  assert.throws(() => f.instance.select(emptySlots()), code('SELECTION_REFUSED'));
  assert.equal(f.script.calls.length, 0);
  f.complete();
});

for (const action of ['reentry', 'pause-resume', 'close'] as const) test(`replacement callback ${action} defeats the outer attempt`, async t => {
  const f = await fixture(t), memory = f.publish('target', 'Synthetic callback target').ref;
  const native = MemoryStore.prototype.retrievalSnapshotForRun;
  let armed = true, hits = 0;
  t.mock.method(MemoryStore.prototype, 'retrievalSnapshotForRun', function(this: MemoryStore, ...args: Parameters<typeof native>) {
    const value = Reflect.apply(native, this, args);
    if (armed && args[0].id === f.instance.descriptor.scopeId) {
      armed = false; hits++;
      if (action === 'reentry') assert.throws(() => f.instance.replaceContextGrant(grant([memory])), code('BUSY'));
      else if (action === 'pause-resume') { f.instance.pause(); f.instance.resume(); }
      else void f.instance.close();
    }
    return value;
  });
  assert.throws(() => f.instance.replaceContextGrant(grant([memory])), code('GRANT_REFUSED'));
  assert.equal(hits, 1); assert.equal(f.script.calls.length, 0);
  if (action !== 'close') assert.throws(() => f.instance.select({ ...emptySlots(), goal: memory }), code('SELECTION_REFUSED'));
  f.complete();
});

test('busy and ignored-abort physical ownership survive replacement, pause and resume', async t => {
  const f = await fixture(t); await f.enter();
  const request = f.request('held'), held = f.script.hold(seven('RECALL'));
  const pending = f.instance.considerSeven({ ...request, recall: { query: 'amber', limit: 1 } });
  await until(() => f.script.gates.length === 2);
  assert.throws(() => f.instance.replaceContextGrant(grant()), code('BUSY'));
  f.instance.pause(); assert.equal((await pending).kind, 'UNKNOWN');
  assert.throws(() => f.instance.replaceContextGrant(grant()), code('PAUSED'));
  f.instance.resume(); assert.throws(() => f.instance.replaceContextGrant(grant()), code('BUSY'));
  assert.equal(f.instance.snapshot().live.actualPending, true);
  held.release(); await f.idle();
  f.instance.replaceContextGrant(grant());
  assert.equal(f.instance.snapshot().live.callsConsumed, 2); assert.equal(f.instance.snapshot().live.state, 'AWAY');
  f.complete();
});

test('one native recall stays within the exact grant; repeats read no PWS or memory body', async t => {
  const f = await fixture(t), allowed = f.publish('allowed', 'Synthetic amber authorized').ref;
  f.publish('outside', 'Synthetic amber outside');
  f.instance.replaceContextGrant(grant([allowed])); const receipts = f.instance.openReceiptContext();
  await f.enter();
  let searches = 0, bodySnapshots = 0;
  const search = MemoryStore.prototype.searchPublishedRefsForRun, snapshot = MemoryStore.prototype.retrievalSnapshotForRun;
  t.mock.method(MemoryStore.prototype, 'search', () => { throw new Error('SCOPE_WIDE_SEARCH_FORBIDDEN'); });
  t.mock.method(MemoryStore.prototype, 'searchPublishedRefsForRun', function(this: MemoryStore, ...args: Parameters<typeof search>) {
    searches++; assert.deepEqual(args[1], [allowed]); return Reflect.apply(search, this, args);
  });
  t.mock.method(MemoryStore.prototype, 'retrievalSnapshotForRun', function(this: MemoryStore, ...args: Parameters<typeof snapshot>) {
    bodySnapshots++; return Reflect.apply(snapshot, this, args);
  });
  const request = { ...f.request('recall'), recall: { query: 'amber', limit: 4 } };
  f.script.answer(seven('RECALL'));
  const result = await f.instance.considerSeven(request); await f.idle();
  assert.equal(result.kind, 'SELECTED'); assert.equal(result.option, 'RECALL');
  assert.deepEqual(f.instance.readRecallCandidates(result.candidates), [allowed]);
  assert.equal(searches, 1); assert.equal(f.script.calls.length, 2);
  const publicSnapshot = JSON.stringify(f.instance.snapshot()), receipt = JSON.stringify(receipts.read());
  for (const value of [allowed.id, 'amber', 'candidates', 'Synthetic amber outside']) {
    assert.ok(!publicSnapshot.includes(value)); assert.ok(!receipt.includes(value));
  }
  const reads = bodySnapshots;
  assert.deepEqual(await f.instance.considerSeven(request), { kind: 'NOT_STARTED', code: 'INTERACTION_TERMINATED' });
  assert.deepEqual(await f.instance.considerSeven({ ...request, recall: { query: 'changed', limit: 1 } }),
    { kind: 'NOT_STARTED', code: 'INTERACTION_TERMINATED' });
  assert.equal(bodySnapshots, reads); assert.equal(searches, 1); assert.equal(f.script.calls.length, 2);
  assert.throws(() => f.instance.readRecallCandidates(Object.freeze({}) as RecallCandidates), code('CANDIDATE_REFUSED'));
  assert.equal(bodySnapshots, reads, 'foreign handle rejected before body access');
  f.instance.replaceContextGrant(grant([allowed])); const afterReplacement = bodySnapshots;
  assert.throws(() => f.instance.readRecallCandidates(result.candidates), code('CANDIDATE_REFUSED'));
  assert.equal(bodySnapshots, afterReplacement);
  f.complete();
});

test('unbound query and missing recall permission are explicit refusal with no search; THINK and ACT stay unbound', async t => {
  for (const permission of [true, false]) {
    const f = await fixture(t, permission); await f.enter();
    let searches = 0;
    const search = MemoryStore.prototype.searchPublishedRefsForRun;
    const mock = t.mock.method(MemoryStore.prototype, 'searchPublishedRefsForRun', function(this: MemoryStore, ...args: Parameters<typeof search>) {
      searches++; return Reflect.apply(search, this, args);
    });
    for (const option of ['RECALL', 'THINK', 'ACT']) {
      f.script.answer(seven(option));
      const result = await f.instance.considerSeven({ ...f.request(option), ...(permission ? {} : { recall: { query: 'amber', limit: 1 } }) });
      await f.idle();
      assert.deepEqual(result, { kind: 'REFUSED', cycleId: option, option, code: 'NO_BOUND_ACTION' });
    }
    assert.equal(searches, 0); mock.mock.restore(); f.complete();
  }
});

test('a no-output commit callback can invalidate recall without rewriting the durable fact or rereading on duplicate', async t => {
  const complete = AnchoredVault.prototype.completeNoOutput;
  let instance: TextInstance | undefined, injections = 0;
  t.mock.method(AnchoredVault.prototype, 'completeNoOutput', function(this: AnchoredVault, id: string) {
    const result = complete.call(this, id);
    if (id === 'recall-commit') { injections++; instance!.pause(); }
    return result;
  });
  const f = await fixture(t); instance = f.instance;
  const ref = f.publish('commit-source', 'Synthetic amber commit').ref;
  f.instance.replaceContextGrant(grant([ref])); await f.enter();
  const request = { ...f.request('recall-commit'), recall: { query: 'amber', limit: 1 } };
  f.script.answer(seven('RECALL'));
  assert.equal((await f.instance.considerSeven(request)).kind, 'UNKNOWN'); await f.idle();
  assert.equal(injections, 1);
  const receipt = f.instance.reconcileReceipt(request.requestId); assert.equal(receipt.kind, 'UNCHANGED');
  assert.equal(receipt.receipt?.state, 'completed_no_output');
  f.instance.resume(); await f.enter('enter-again');
  const reads = t.mock.method(MemoryStore.prototype, 'retrievalSnapshotForRun', () => { throw new Error('DUPLICATE_BODY_READ'); });
  assert.deepEqual(await f.instance.considerSeven(request), { kind: 'NOT_STARTED', code: 'INTERACTION_TERMINATED' });
  assert.equal(reads.mock.callCount(), 0); assert.equal(f.script.calls.length, 3);
  f.complete();
});

test('native recall storage refusal ends the original launcher run without a fallback or replay', async t => {
  const f = await fixture(t), ref = f.publish('failure', 'Synthetic amber failure').ref;
  f.instance.replaceContextGrant(grant([ref])); await f.enter();
  const refused = t.mock.method(MemoryStore.prototype, 'searchPublishedRefsForRun', () => { throw new Error('SYNTHETIC_STORAGE_REFUSAL'); });
  f.script.answer(seven('RECALL'));
  const request = { ...f.request('refused-recall'), recall: { query: 'amber', limit: 1 } };
  assert.equal((await f.instance.considerSeven(request)).kind, 'UNKNOWN'); await f.idle();
  assert.equal(f.instance.snapshot().state, 'RUN_ENDED'); assert.equal(refused.mock.callCount(), 1);
  assert.throws(() => f.instance.replaceContextGrant(grant()), code('CLOSED'));
  assert.deepEqual(await f.instance.considerSeven(request), { kind: 'NOT_STARTED', code: 'CLOSED' });
  assert.equal(f.script.calls.length, 2); assert.equal(refused.mock.callCount(), 1); f.complete();
});

test('inbox expiry inside final recall source I/O returns UNKNOWN after no-output commit without rereading', async t => {
  const complete = AnchoredVault.prototype.completeNoOutput, sourceWindow = MemoryStore.prototype.receiptSourceWindow;
  let armed = false, expiresAt = 0, scopeId = '', injections = 0;
  t.mock.method(AnchoredVault.prototype, 'completeNoOutput', function(this: AnchoredVault, id: string) {
    const result = complete.call(this, id);
    if (id === 'recall-inbox-expiry') armed = true;
    return result;
  });
  t.mock.method(MemoryStore.prototype, 'receiptSourceWindow', function(this: MemoryStore, ...args: Parameters<typeof sourceWindow>) {
    const result = Reflect.apply(sourceWindow, this, args);
    if (armed && args[0].id === scopeId) {
      armed = false; injections++;
      const remaining = expiresAt - Date.now() + 10;
      assert(remaining > 0 && remaining < 2500, 'inject at the final source read while the input is still current');
      Atomics.wait(new Int32Array(new SharedArrayBuffer(4)), 0, 0, remaining);
    }
    return result;
  });
  const f = await fixture(t, true, 1800); scopeId = f.instance.descriptor.scopeId;
  const ref = f.publish('inbox-ttl-ref', 'Synthetic amber remains current').ref;
  f.instance.replaceContextGrant(grant([ref])); await f.enter();
  const client = tlsClient(t, f.port), session = await login(client, () => f.instance.issuePairingCode()), inbox = f.instance.inbox!;
  await receive(client, session, 'Synthetic input expires during final recall I/O');
  const saved = inbox.save(inbox.received()[0]!.reference).receipt; expiresAt = saved.expiresAt;
  const search = MemoryStore.prototype.searchPublishedRefsForRun;
  const calls = t.mock.method(MemoryStore.prototype, 'searchPublishedRefsForRun', function(this: MemoryStore, ...args: Parameters<typeof search>) {
    return Reflect.apply(search, this, args);
  });
  f.script.answer(seven('RECALL'));
  const request = { ...f.request('recall-inbox-expiry'), recall: { query: 'amber', limit: 1 } };
  const result = await f.instance.considerSeven(request, saved.identity); await f.idle();
  assert.equal(injections, 1); assert(Date.now() >= expiresAt);
  assert.equal(inbox.inspect().records[0]?.receipt.state, 'CONSUMED');
  const receipt = f.instance.reconcileReceipt(request.requestId); assert.equal(receipt.kind, 'UNCHANGED');
  assert.equal(receipt.receipt?.state, 'completed_no_output');
  assert.equal(calls.mock.callCount(), 1);
  assert.deepEqual(result, { kind: 'UNKNOWN', cycleId: request.requestId, code: 'CURRENTNESS' });
  assert.deepEqual(await f.instance.considerSeven(request, saved.identity), { kind: 'NOT_STARTED', code: 'INTERACTION_TERMINATED' });
  assert.equal(calls.mock.callCount(), 1); assert.equal(f.script.calls.length, 2); f.complete();
});

for (const when of ['read', 'commit'] as const) test(`candidate TTL expiry at ${when} is final without new query or output`, async t => {
  const root = tempRoot(), wall = createManualLiveChoiceClock(100_000), script = scriptedRaw(), memory = admission();
  const authority = LocalSqliteAuthority.create({ directory: join(root, 'authority'), authorityId: 'synthetic', custodyDomain: 'synthetic-authority' });
  const vault = AnchoredVault.create({ directory: join(root, 'vault'), vaultId: 'synthetic', identity: 'synthetic',
    storageDomain: 'synthetic-storage', authority, keys: generateKeySet() }, 8, { clock: { wall: wall.read, monotonic: wall.read } });
  const store = vault.store, scope = store.ensureScope(WHO);
  const source = store.acceptEvent(scope, { source: 'synthetic', eventKey: 'expiring', evidence: { speakerId: WHO.subjectId,
    speakerRole: 'subject', mode: 'self_report', selectedText: 'Synthetic amber TTL', occurredAt: null } });
  const ref = publish(store, scope, [source], { ...claim, statement: 'Synthetic amber TTL', validTo: 100_010 });
  const run = store.beginRun(scope), service = createChatHttpService({ publicOrigin: 'https://localhost:7777',
    sender: { id: 'sender', displayName: 'Synthetic sender' }, channel: { id: 'channel', displayName: 'Synthetic channel' } });
  const control = createAnchoredSelectedTextControl({ vault, run, identity: WHO,
    sourceBinding: { namespace: 'synthetic', speakerId: 'external', speakerRole: 'third_party', mode: 'quotation' },
    permissions: { admit: false, publishQuote: false, recall: true, correct: false, revoke: false } });
  const nativeComplete = AnchoredVault.prototype.completeNoOutput;
  let injections = 0;
  t.mock.method(AnchoredVault.prototype, 'completeNoOutput', function(this: AnchoredVault, id: string) {
    nativeComplete.call(this, id);
    if (when === 'commit' && this === vault && id === 'ttl-recall') { injections++; wall.advanceTo(100_010); }
  });
  const worker = createAnchoredLiveChoiceWorker({ vault, raw: script.raw, memory, limits: { total: 8, hourly: 8, daily: 8 } });
  const host = createAnchoredPublishedMemoryLiveDeliveryHost({ worker, run, identity: WHO, service,
    route: { lease: 'synthetic-route', senderId: 'sender', channelId: 'channel', decide: true, takeInput: false, express: true },
    contextGrant: grant([ref]), timeoutMs: 5000 }, control);
  const complete = cleanup(t, root, async () => { host.close(); control.close(); service.owner.close();
    await until(() => !host.snapshot().actualPending); vault.close(); authority.close(); memory.close(); });
  script.answer(decision('ENTER'));
  assert.equal((await host.consider({ requestId: 'enter', selection: host.select(emptySlots()) })).kind, 'DECIDED');
  await until(() => !host.snapshot().actualPending);
  script.answer(seven('RECALL'));
  const request = { requestId: 'ttl-recall', selection: host.select(emptySlots()), recall: { query: 'amber', limit: 1 } };
  const result = await host.considerSeven(request); await until(() => !host.snapshot().actualPending);
  if (when === 'read') {
    assert.equal(result.kind, 'SELECTED'); assert.equal(result.option, 'RECALL');
    wall.advanceTo(100_010);
    assert.throws(() => host.readRecallCandidates(result.candidates), code('CANDIDATE_REFUSED'));
    assert.throws(() => host.readRecallCandidates(result.candidates), code('CANDIDATE_REFUSED'));
  } else {
    assert.equal(injections, 1); assert.equal(result.kind, 'UNKNOWN');
    assert.equal(vault.requestReceipt('ttl-recall')?.state, 'completed_no_output');
  }
  assert.deepEqual(await host.considerSeven(request), { kind: 'NOT_STARTED', code: 'INTERACTION_TERMINATED' });
  assert.equal(script.calls.length, 2); complete();
});

test('recall request is bounded closed data without model grammar changes or getter evaluation', () => {
  let getters = 0;
  for (const value of [{ query: '', limit: 1 }, { query: ' ', limit: 1 }, { query: 'a'.repeat(257), limit: 1 },
    { query: '\ud800', limit: 1 }, { query: 'a', limit: 0 }, { query: 'a', limit: 5 },
    { query: 'a', limit: 1, refs: [] }, { get query() { getters++; return 'a'; }, limit: 1 }, new Proxy({}, {})])
    assert.equal(copyRecallQuery(value), null);
  assert.equal(getters, 0); assert.deepEqual(copyRecallQuery({ query: '琥珀', limit: 4 }), { query: '琥珀', limit: 4 });
});
