import assert from 'node:assert/strict';
import { spawnSync } from 'node:child_process';
import { randomUUID } from 'node:crypto';
import { mkdtempSync, writeFileSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import { fileURLToPath } from 'node:url';
import { test } from 'node:test';
import type { TestContext } from 'node:test';
import { generateKeySet } from '../src/anchored-codec.ts';
import { createAnchoredPublishedMemoryLiveDeliveryHost } from '../src/anchored-published-memory-live-choice-host.ts';
import { ack, PUBLIC_TEXT, settled, taken, until, wireFixture } from './fixtures/anchored-live-delivery-child.ts';
import type { DeliveryConfig, DeliveryHost, Wire } from './fixtures/anchored-live-delivery-child.ts';
import { deferred, emptySlots, encoded, harness, PRIVATE } from './fixtures/anchored-live-choice-durable-child.ts';

// Contract C114C66F, baseline 4bd2b4c. No access to the new implementation or author tests.
// Native synthetic TLS/SSE is real; selected identity, raw responses and all source data are synthetic.
async function fixture(t: TestContext, f = harness()): Promise<Wire> {
  let externalFetches = 0;
  t.mock.method(globalThis, 'fetch', () => { externalFetches++; throw new Error('EXTERNAL_FETCH_FORBIDDEN'); });
  const wire = await wireFixture(f);
  t.after(async () => { await wire.close(); assert.equal(externalFetches, 0); });
  return wire;
}
function noPrivate(value: unknown): void { assert(!(JSON.stringify(value) ?? '').includes(PRIVATE)); }
function acknowledged(deliveryId: string) {
  return { kind: 'ACKNOWLEDGED', receipt: { state: 'acknowledged', reserved: true, deliveryId } };
}
async function acceptedByActualHandler(w: Wire, host: DeliveryHost, requestId: string) {
  const session = await w.login(), stream = await w.stream(session);
  await w.enter(host);
  const result = await w.express(host, requestId); assert.equal(result.kind, 'DECIDED');
  const deliveryId = taken(w.f, requestId), frame = await w.nextText(stream, deliveryId);
  assert.equal((await w.request('/api/live/acks', session, ack(frame))).status, 200);
  assert.equal(w.originalPort().receipt(deliveryId)?.kind, 'CLIENT_REPORTED_RECEIVED');
  return { session, stream, deliveryId, frame, result };
}

test('closed opt-in factory, old no-output surface and read-only reconciliation do not manufacture delivery', async t => {
  const w = await fixture(t), f = w.f, good = w.config();
  const invalid = (error: unknown) => {
    const value = error as { code?: unknown; message?: unknown };
    return value.code === 'INVALID_CONFIG' && value.message === 'INVALID_CONFIG';
  };
  assert.throws(() => createAnchoredPublishedMemoryLiveDeliveryHost({ ...good,
    route: { ...good.route, express: false } } as unknown as DeliveryConfig), invalid);
  assert.throws(() => createAnchoredPublishedMemoryLiveDeliveryHost({ ...good, raw: f.raw } as DeliveryConfig), invalid);
  const host = w.mount(good), head = f.vault.head;
  for (const requestId of ['', ' ', '\ud800', 'bad\u0000id', 'x'.repeat(129), { ack: true }]) {
    assert.deepEqual(host.reconcileReceipt(requestId as string), { kind: 'UNKNOWN', code: 'INVALID_REQUEST' });
  }
  f.hooks.wall = () => { throw new Error('READ_ONLY_MUST_NOT_CALL_WALL'); };
  const missing = host.reconcileReceipt('missing-R');
  assert.deepEqual(missing, { kind: 'UNCHANGED', receipt: null }); assert(Object.isFrozen(missing));
  assert.deepEqual(f.vault.head, head); delete f.hooks.wall;
  assert.equal(f.rawCalls.length, 0); assert.equal(w.counters.offers, 0);

  const oldConfig = f.configFor(w.worker);
  assert.throws(() => f.mount({ ...oldConfig, route: { ...oldConfig.route, express: true } } as unknown as typeof oldConfig), invalid);
  const old = f.mount(f.configFor(w.worker));
  assert.equal(Object.hasOwn(old, 'reconcileReceipt'), false);
  f.choose('ENTER');
  assert.equal((await old.consider({ requestId: 'old-enter', selection: old.select(emptySlots()) })).kind, 'DECIDED');
  await until(() => !old.snapshot().actualPending);
  f.choose('PUBLIC_TEXT', PUBLIC_TEXT);
  assert.deepEqual(await old.consider({ requestId: 'old-public', selection: old.select(emptySlots()) }),
    { kind: 'UNKNOWN', cycleId: 'old-public', code: 'OUTPUT_DISABLED' });
  await until(() => !old.snapshot().actualPending);
  assert.equal(f.vault.requestReceipt('old-public')?.state, 'unknown');
  assert.deepEqual(host.reconcileReceipt('old-public'), { kind: 'UNCHANGED', receipt: f.vault.requestReceipt('old-public') });
  assert.deepEqual(host.reconcileReceipt('old-enter'), { kind: 'UNCHANGED', receipt: f.vault.requestReceipt('old-enter') });
  assert.equal(w.counters.receiptReads, 0);
  f.vault.claim('ready-only', 'synthetic'); f.vault.reserve('ready-only');
  f.vault.terminal('ready-only', 'ready', randomUUID());
  const ready = f.vault.requestReceipt('ready-only');
  assert.deepEqual(host.reconcileReceipt('ready-only'), { kind: 'UNCHANGED', receipt: ready });
  assert.equal(w.counters.receiptReads, 0); noPrivate(host.snapshot());
});

test('native TLS/SSE consumes before write, rejects false ACKs, and reconciles the actual ACK after host close', { timeout: 30_000 }, async t => {
  const w = await fixture(t), f = w.f, host = w.mount(), requestId = 'request-A';
  const session = await w.login(), stream = await w.stream(session);
  await w.enter(host);
  w.hooks.offer = (value, native) => {
    assert.deepEqual(f.vault.requestReceipt(requestId), { state: 'taken', reserved: true, deliveryId: value.operationId });
    return native();
  };
  const result = await w.express(host, requestId), deliveryId = taken(f, requestId);
  assert.notEqual(deliveryId, requestId);
  const frame = await w.nextText(stream, deliveryId);
  assert.deepEqual(result, { kind: 'DECIDED', cycleId: requestId, choice: 'PUBLIC_TEXT',
    delivery: { kind: 'UNKNOWN', serverEpoch: frame.serverEpoch, roomEpoch: frame.roomEpoch, operationId: deliveryId } });
  assert.deepEqual(w.atWrite, [{ state: 'taken', reserved: true, deliveryId }]);
  assert.equal(w.counters.offers, 1); assert.equal(w.counters.publicWrites, 1);
  assert.equal(f.rawCalls.length, 2); assert.equal(f.vault.reserved, 2);
  const head = f.vault.head, receipt = f.vault.requestReceipt(requestId);
  f.hooks.wall = () => { throw new Error('UNCHANGED_IS_READ_ONLY'); };
  assert.deepEqual(host.reconcileReceipt(requestId), { kind: 'UNCHANGED', receipt });
  assert.deepEqual(f.vault.head, head); delete f.hooks.wall;
  const otherSession = await w.login();
  const wrong = [
    { ...ack(frame), ackNonce: frame.ackNonce === 'A'.repeat(43) ? 'B'.repeat(43) : 'A'.repeat(43) },
    ...['serverEpoch', 'roomEpoch', 'streamId', 'operationId'].map(key => ({ ...ack(frame), [key]: randomUUID() })),
  ];
  for (const value of wrong) {
    assert.notEqual((await w.request('/api/live/acks', session, value)).status, 200);
    assert.deepEqual(host.reconcileReceipt(requestId), { kind: 'UNCHANGED', receipt });
  }
  assert.notEqual((await w.request('/api/live/acks', otherSession, ack(frame))).status, 200);
  assert.deepEqual(host.reconcileReceipt(requestId), { kind: 'UNCHANGED', receipt });
  assert.equal((await w.request('/api/live/acks', session, ack(frame))).status, 200);
  assert.equal(f.vault.requestReceipt(requestId)?.state, 'taken', 'HTTP ACK alone does not mutate Safety');
  host.close();
  const reconciled = host.reconcileReceipt(requestId);
  assert.deepEqual(reconciled, acknowledged(deliveryId)); assert(Object.isFrozen(reconciled));
  assert(reconciled.kind === 'ACKNOWLEDGED');
  assert(Object.isFrozen(reconciled.receipt));
  const after = f.vault.head;
  f.hooks.wall = () => { throw new Error('DUPLICATE_ACK_MUST_NOT_COMMIT'); };
  assert.deepEqual(host.reconcileReceipt(requestId), acknowledged(deliveryId));
  assert.deepEqual(f.vault.head, after); delete f.hooks.wall;
  assert.notEqual((await w.request('/api/live/acks', session, ack(frame))).status, 200);
  assert.equal(w.counters.publicWrites, 1); assert.equal(f.rawCalls.length, 2); noPrivate(reconciled);
});

test('private disclosure and last OUTPUT revocation refuse effects; later selection expiry cannot erase an accepted ACK', async t => {
  for (const mode of ['NONE', 'REVOKE_AT_OUTPUT', 'ACK_THEN_EXPIRE'] as const) await t.test(mode, async child => {
    const f = harness(), seeded = f.seed('private-' + mode, f.time.wall + 50);
    const w = await fixture(child, f), host = w.mount(w.config([seeded.memory], mode === 'NONE' ? undefined : 'BOUND_ROUTE'));
    const selected = () => host.select({ ...emptySlots(), goal: seeded.memory });
    const session = await w.login(), stream = await w.stream(session);
    await w.enter(host, 'enter-private', selected());
    if (mode === 'REVOKE_AT_OUTPUT') w.hooks.phase = phase => {
      if (phase !== 'OUTPUT') return;
      delete w.hooks.phase; f.store.revoke(f.store.scope(f.scope.id), seeded.source);
    };
    const result = await w.express(host, 'private-public-R', selected());
    if (mode !== 'ACK_THEN_EXPIRE') {
      assert.equal(w.counters.publicWrites, 0);
      assert.equal(f.vault.requestReceipt('private-public-R')?.state, 'unknown');
      assert.equal(stream.frames.filter(frame => frame.kind === 'PUBLIC_TEXT').length, 0);
      assert.notEqual(host.reconcileReceipt('private-public-R').kind, 'ACKNOWLEDGED');
      noPrivate(result); return;
    }
    const deliveryId = taken(f, 'private-public-R'), frame = await w.nextText(stream, deliveryId);
    assert.equal((await w.request('/api/live/acks', session, ack(frame))).status, 200);
    f.time.wall += 51;
    host.select(emptySlots()); f.store.revoke(f.store.scope(f.scope.id), seeded.source);
    assert.deepEqual(host.reconcileReceipt('private-public-R'), acknowledged(deliveryId));
  });
});

test('offer classification distinguishes proven refusal from an entered uncertain effect', async t => {
  for (const mode of ['NOT_CONNECTED', 'CONFLICT', 'CLOSE_NOT_SENT', 'THROW_AFTER_WRITE', 'MALFORMED', 'WRITE_THROW', 'BACKPRESSURE'] as const) {
    await t.test(mode, async child => {
      const w = await fixture(child), f = w.f, host = w.mount();
      const connected = mode === 'WRITE_THROW' || mode === 'BACKPRESSURE' || mode === 'THROW_AFTER_WRITE';
      const session = connected ? await w.login() : null, stream = session ? await w.stream(session) : null;
      await w.enter(host);
      if (mode === 'CONFLICT') w.hooks.offer = value => ({ kind: 'CONFLICT',
        serverEpoch: w.originalPort().binding().serverEpoch, roomEpoch: w.originalPort().binding().roomEpoch,
        operationId: value.operationId });
      if (mode === 'CLOSE_NOT_SENT') w.hooks.offer = (_value, native) => { host.close(); return native(); };
      if (mode === 'THROW_AFTER_WRITE') w.hooks.offer = (_value, native) => { native(); throw new Error(PRIVATE); };
      if (mode === 'MALFORMED') w.hooks.offer = () => ({ kind: 'CLIENT_REPORTED_RECEIVED', extra: true });
      if (mode === 'WRITE_THROW') w.hooks.publicWrite = () => { throw new Error('SYNTHETIC_NATIVE_WRITE_FAILURE'); };
      if (mode === 'BACKPRESSURE') w.hooks.publicWrite = native => { native(); return false; };
      const result = await w.express(host, 'outcome-R'); noPrivate(result);
      assert.equal(w.counters.offers, 1);
      const receipt = f.vault.requestReceipt('outcome-R'); assert(receipt);
      if (mode === 'NOT_CONNECTED' || mode === 'CONFLICT' || mode === 'CLOSE_NOT_SENT') {
        assert.equal(result.kind, mode === 'CLOSE_NOT_SENT' ? 'UNKNOWN' : 'DECIDED'); assert.equal(receipt.state, 'unknown');
        assert.equal(w.counters.publicWrites, 0);
        assert.deepEqual(host.reconcileReceipt('outcome-R'), { kind: 'UNCHANGED', receipt });
      } else {
        const deliveryId = taken(f, 'outcome-R');
        if (mode === 'THROW_AFTER_WRITE' || mode === 'MALFORMED') {
          assert.deepEqual(result, { kind: 'UNKNOWN', cycleId: 'outcome-R', code: 'DELIVERY_UNAVAILABLE' });
          assert.equal(w.counters.publicWrites, mode === 'THROW_AFTER_WRITE' ? 1 : 0);
          if (mode === 'THROW_AFTER_WRITE') {
            assert(session && stream);
            const frame = await w.nextText(stream, deliveryId);
            assert.equal((await w.request('/api/live/acks', session, ack(frame))).status, 200);
            assert.deepEqual(host.reconcileReceipt('outcome-R'), acknowledged(deliveryId));
          }
        } else {
          assert.equal(result.kind, 'DECIDED'); assert.equal(w.counters.publicWrites, 1);
          assert(session && stream);
          if (mode === 'BACKPRESSURE') {
            const frame = await w.nextText(stream, deliveryId);
            assert.equal((await w.request('/api/live/acks', session, ack(frame))).status, 200);
            assert.deepEqual(host.reconcileReceipt('outcome-R'), acknowledged(deliveryId));
          } else {
            await until(() => stream.ended);
            assert.equal(stream.frames.filter(frame => frame.kind === 'PUBLIC_TEXT').length, 0);
            assert.deepEqual(host.reconcileReceipt('outcome-R'), { kind: 'UNCHANGED', receipt });
          }
        }
      }
      const starts = f.rawCalls.length;
      if (mode !== 'CLOSE_NOT_SENT')
        assert.equal((await host.consider({ requestId: 'outcome-R', selection: host.select(emptySlots()) })).kind, 'NOT_STARTED');
      assert.equal(f.rawCalls.length, starts); assert.equal(w.counters.offers, 1);
    });
  }
});

test('ready/taken commit callbacks cannot permit an early offer or silently resolve PREPARED', async t => {
  for (const target of [3, 4]) for (const fault of ['CLOSE_FINALIZED', 'THROW_PREPARED'] as const) {
    await t.test(String(target) + '-' + fault, async child => {
      const w = await fixture(child), f = w.f, host = w.mount();
      const session = await w.login(), stream = await w.stream(session); await w.enter(host);
      let commits = 0, reached = false;
      f.hooks.fault = point => {
        if (point === 'stage-written') commits++;
        if (commits !== target || point !== (fault === 'CLOSE_FINALIZED' ? 'finalized' : 'prepared')) return;
        reached = true; delete f.hooks.fault;
        if (fault === 'CLOSE_FINALIZED') host.close(); else throw new Error(PRIVATE);
      };
      const result = await w.express(host, 'commit-R'); assert(reached); assert.equal(result.kind, 'UNKNOWN'); noPrivate(result);
      assert.equal(w.counters.offers, 0); assert.equal(w.counters.publicWrites, 0);
      assert.equal(stream.frames.filter(frame => frame.kind === 'PUBLIC_TEXT').length, 0);
      if (fault === 'CLOSE_FINALIZED') assert.equal(f.vault.requestReceipt('commit-R')?.state, 'unknown');
      else assert.equal(f.authority.inspect(f.config.vaultId)?.status, 'PREPARED');
    });
  }
});

test('reconciliation rejects foreign or accessor receipts and operation-local reentry/close without losing a finalized ACK', async t => {
  for (const mode of ['FOREIGN', 'ACCESSOR', 'REENTER', 'CONSIDER_DURING_READ', 'CLOSE_DURING_READ', 'CLOSE_AFTER_COMMIT'] as const) {
    await t.test(mode, async child => {
      const w = await fixture(child), f = w.f, host = w.mount(), requestId = 'reconcile-R';
      const { deliveryId } = await acceptedByActualHandler(w, host, requestId);
      const before = f.vault.head, selected = host.select(emptySlots());
      let getterReads = 0, nested: unknown, reciprocal: Promise<unknown> | undefined;
      if (mode === 'FOREIGN') w.hooks.receipt = (_id, native) => ({ ...native(), roomEpoch: randomUUID() });
      if (mode === 'ACCESSOR') w.hooks.receipt = (_id, native) =>
        Object.defineProperty({ ...native() }, 'kind', { enumerable: true, get() { getterReads++; return 'CLIENT_REPORTED_RECEIVED'; } });
      if (mode === 'REENTER') w.hooks.receipt = (_id, native) => {
        delete w.hooks.receipt; nested = host.reconcileReceipt(requestId); return native();
      };
      if (mode === 'CONSIDER_DURING_READ') w.hooks.receipt = (_id, native) => {
        delete w.hooks.receipt;
        reciprocal = host.consider({ requestId: 'blocked-from-reconcile', selection: selected });
        return native();
      };
      if (mode === 'CLOSE_DURING_READ') w.hooks.receipt = (_id, native) => {
        delete w.hooks.receipt; host.close(); return native();
      };
      if (mode === 'CLOSE_AFTER_COMMIT') f.hooks.fault = point => {
        if (point === 'finalized') { delete f.hooks.fault; host.close(); }
      };
      const result = host.reconcileReceipt(requestId); noPrivate(result); assert.equal(result.kind, 'UNKNOWN');
      if (mode === 'FOREIGN' || mode === 'ACCESSOR') assert.deepEqual(result, { kind: 'UNKNOWN', code: 'INVALID_RECEIPT' });
      if (mode === 'REENTER') assert.deepEqual(nested, { kind: 'UNKNOWN', code: 'BUSY' });
      if (mode === 'CONSIDER_DURING_READ') {
        assert(reciprocal); const answer = (await reciprocal) as { kind: string };
        assert.equal(answer.kind, 'NOT_STARTED'); assert.equal(f.rawCalls.length, 2);
        assert.equal(f.vault.requestReceipt('blocked-from-reconcile'), null);
      }
      assert.equal(getterReads, 0);
      if (mode === 'CLOSE_AFTER_COMMIT') assert.equal(f.vault.requestReceipt(requestId)?.state, 'acknowledged');
      else { assert.equal(f.vault.requestReceipt(requestId)?.state, 'taken'); assert.deepEqual(f.vault.head, before); }
      delete w.hooks.receipt; delete f.hooks.fault;
      assert.deepEqual(host.reconcileReceipt(requestId), acknowledged(deliveryId));
    });
  }
});

test('a real old ACK cannot release ignored-abort or unsupported raw witnesses shared with another host', async t => {
  for (const mode of ['IGNORED_ABORT', 'UNSUPPORTED'] as const) await t.test(mode, async child => {
    const w = await fixture(child), f = w.f, host = w.mount();
    const { deliveryId } = await acceptedByActualHandler(w, host, 'old-acked-R');
    const other = f.mount(f.configFor(w.worker)), otherSelection = other.select(emptySlots());
    let assimilated = 0;
    const pending = deferred<string>(), unsupported = Object.freeze({ then() { assimilated++; } });
    f.steps.push(request => {
      assert(f.gate(request));
      return mode === 'IGNORED_ABORT' ? pending.promise : unsupported as unknown as Promise<string>;
    });
    const running = host.consider({ requestId: 'held-R', selection: host.select(emptySlots()) });
    await until(() => f.rawCalls.length === 3);
    if (mode === 'IGNORED_ABORT') {
      assert.deepEqual(host.reconcileReceipt('old-acked-R'), { kind: 'UNKNOWN', code: 'BUSY' });
      assert.equal(f.vault.requestReceipt('old-acked-R')?.state, 'taken');
      host.close();
    }
    assert.equal((await running).kind, 'UNKNOWN'); host.close();
    assert.deepEqual(host.reconcileReceipt('old-acked-R'), acknowledged(deliveryId));
    assert.equal(host.snapshot().actualPending, true); assert.equal(assimilated, 0);
    assert.deepEqual(await other.consider({ requestId: 'other-R', selection: otherSelection }), { kind: 'NOT_STARTED', code: 'BUSY' });
    assert.equal(f.rawCalls.length, 3); assert.equal(w.counters.offers, 1);
    assert.equal(f.vault.requestReceipt('held-R')?.state, 'unknown');
    if (mode === 'IGNORED_ABORT') {
      pending.resolve(encoded('SILENT')); await settled(host);
      f.choose('REST'); assert.equal((await other.consider({ requestId: 'other-R', selection: otherSelection })).kind, 'DECIDED');
      await until(() => !other.snapshot().actualPending);
    }
  });
});

const childPath = fileURLToPath(new URL('./fixtures/anchored-live-delivery-child.ts', import.meta.url));
test('fresh processes distinguish a RAM-only HTTP ACK from a durable ACK and never replay either request', { timeout: 120_000 }, () => {
  for (const durable of [false, true]) {
    const root = mkdtempSync(join(tmpdir(), 'anchored-live-delivery-independent-')); assert(!root.toLowerCase().includes('onedrive'));
    const keys = generateKeySet(), wireKeys = { version: 2, keyEpoch: keys.keyEpoch,
      storageDEK: Buffer.from(keys.storageDEK).toString('base64'), ingressKey: Buffer.from(keys.ingressKey).toString('base64') };
    let scopeId: string | undefined, deliveryId: string | undefined;
    for (const phase of durable ? ['ACK_DURABLE', 'REOPEN_ACK'] : ['ACK_ONLY', 'REOPEN_UNKNOWN']) {
      const result = spawnSync(process.execPath, [childPath, '--live-delivery-child'], {
        input: JSON.stringify({ phase, root, keys: wireKeys,
          ...(scopeId === undefined ? {} : { scopeId }), ...(deliveryId === undefined ? {} : { deliveryId }) }),
        env: {}, windowsHide: true, encoding: 'utf8', timeout: 25_000, maxBuffer: 65_536,
      });
      writeFileSync(join(root, phase + '.stdout.log'), result.stdout ?? '', { flag: 'wx', mode: 0o600 });
      writeFileSync(join(root, phase + '.stderr.log'), result.stderr ?? '', { flag: 'wx', mode: 0o600 });
      writeFileSync(join(root, phase + '.exit.json'), JSON.stringify({ status: result.status, signal: result.signal,
        launchError: result.error !== undefined }), { flag: 'wx', mode: 0o600 });
      assert.equal(result.error, undefined); assert.equal(result.signal, null);
      for (const secret of [wireKeys.storageDEK, wireKeys.ingressKey, PRIVATE, PUBLIC_TEXT]) {
        assert(!result.stdout.includes(secret)); assert(!result.stderr.includes(secret));
      }
      const lines = result.stdout.trim().split(/\r?\n/); assert.equal(lines.length, 1);
      const record = JSON.parse(lines[0]!) as Record<string, unknown>;
      assert.equal(result.status, 0, JSON.stringify(record)); assert.equal(record.status, 'PASS', JSON.stringify(record));
      assert.equal(record.phase, phase); assert.equal(record.forbiddenFetch, 0);
      assert.equal(typeof record.scopeId, 'string');
      if (scopeId !== undefined) assert.equal(record.scopeId, scopeId);
      scopeId = record.scopeId as string;
      if (typeof record.deliveryId === 'string') deliveryId = record.deliveryId;
      if (phase.startsWith('REOPEN')) {
        assert.equal(record.rawStarts, 0); assert.equal(record.offers, 0);
        assert.equal(record.state, durable ? 'acknowledged' : 'unknown');
      } else { assert.equal(record.rawStarts, 2); assert.equal(record.offers, 1); }
    }
  }
});
