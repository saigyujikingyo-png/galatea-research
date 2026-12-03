import assert from 'node:assert/strict';
import { spawnSync } from 'node:child_process';
import { randomBytes } from 'node:crypto';
import { mkdirSync, mkdtempSync, writeFileSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import { fileURLToPath } from 'node:url';
import { test } from 'node:test';
import type { TestContext } from 'node:test';
import { DatabaseSync } from 'node:sqlite';
import { generateKeySet } from '../src/anchored-codec.ts';
import { AnchoredLiveChoiceHostError, createAnchoredPublishedMemoryLiveChoiceHost } from '../src/anchored-published-memory-live-choice-host.ts';
import { readAuthority, seal } from '../src/durable-codec.ts';
import { DurableMemory } from '../src/durable-memory.ts';
import { completed, decide, deferred, emptySlots, encoded, harness, idle, MAX_CALLS, PRIVATE, tick } from './fixtures/anchored-live-choice-durable-child.ts';
import type { Host, HostConfig, Harness } from './fixtures/anchored-live-choice-durable-child.ts';

// Authored only against c2ac2c1 and the public owner API/Root commit-boundary clarification.
// No implementation/author-test access. No external/model/device/network execution.
// Real private temporary disks/children are retained. A caller UNKNOWN is NOT proof of an unwritten commit.
function fixture(t: TestContext): Harness {
  let networkCalls = 0;
  t.mock.method(globalThis, 'fetch', () => { networkCalls++; throw new Error('NETWORK_FORBIDDEN'); });
  const f = harness();
  t.after(() => { f.close(); assert.equal(networkCalls, 0); });
  return f;
}
const configError = (error: unknown) => error instanceof AnchoredLiveChoiceHostError
  && error.code === 'INVALID_CONFIG' && error.message === 'INVALID_CONFIG';
function privateFree(value: unknown): void { assert(!(JSON.stringify(value) ?? '').includes(PRIVATE)); }

test('opaque worker, exact request grammar and a non-UUID request produce a read-only no-output receipt', async t => {
  const f = fixture(t), worker = f.worker(); assert(Object.isFrozen(worker));
  assert(!Object.keys(worker).some(key => ['vault', 'raw', 'memory', 'resources', 'budget', 'calls'].includes(key)));
  for (const patch of [
    { worker: { ...worker } },
    { route: { ...f.configFor(worker).route, express: true } },
    { raw: f.raw },
  ]) assert.throws(() => createAnchoredPublishedMemoryLiveChoiceHost({ ...f.configFor(worker), ...patch } as HostConfig), configError);
  const host = f.mount(f.configFor(worker)), selection = host.select(emptySlots());
  let getterReads = 0;
  const accessor = Object.defineProperty({ selection }, 'requestId', { enumerable: true, get() { getterReads++; return 'unread'; } });
  const malformed = [
    { requestId: '', selection }, { requestId: ' \t', selection }, { requestId: 'x'.repeat(129), selection },
    { requestId: '界'.repeat(43), selection }, { requestId: 'bad\u0000id', selection },
    { requestId: '\ud800', selection }, { requestId: 'extra', selection, extra: true }, accessor,
  ];
  for (const input of malformed) assert.deepEqual(await host.consider(input as Parameters<Host['consider']>[0]),
    { kind: 'NOT_STARTED', code: 'INVALID_REQUEST' });
  assert.equal(getterReads, 0); assert.equal(f.rawCalls.length, 0); assert.equal(f.vault.status.ingressCount, 0); assert.equal(f.stats.takes, 0);
  await decide(f, host, 'request-A', 'REST', selection);
  assert.equal(f.rawCalls[0]!.requestId, 'request-A');
  assert.equal(f.vault.reserved, 1); assert.equal(f.vault.status.unknownRequests, 0);
  assert.equal(f.vault.status.lastAcknowledgedDeliveryId, null);
  const head = f.vault.head;
  f.hooks.wall = () => { throw new Error('READ_MUST_NOT_CONSULT_STORE_CLOCK'); };
  const a = f.vault.requestReceipt('request-A'), b = f.vault.requestReceipt('request-A');
  assert(Object.isFrozen(a)); assert.notStrictEqual(a, b); assert.deepEqual(a, completed);
  assert.equal(f.vault.requestReceipt('missing'), null);
  f.vault.completeNoOutput('request-A'); assert.deepEqual(f.vault.head, head);
  delete f.hooks.wall;
  assert.throws(() => f.vault.consumeFeedback('request-A'));
  assert.throws(() => f.vault.terminal('request-A', 'ready', 'invented-delivery'));
  f.vault.claim('never-reserved', 'fixed');
  assert.throws(() => f.vault.completeNoOutput('never-reserved'));
  assert.deepEqual(f.vault.requestReceipt('never-reserved'), { state: 'pending', reserved: false, deliveryId: null });
  privateFree(host.snapshot()); privateFree(a);
});

test('semantic selection survives a new handle; drift refuses; four choices settle without any PUBLIC_TEXT offer or ACK', async t => {
  const f = fixture(t), a = f.seed('A'), b = f.seed('B'), worker = f.worker();
  const host = f.mount(f.configFor(worker, [a.memory, b.memory]));
  const selectA = () => host.select({ ...emptySlots(), goal: a.memory });
  await decide(f, host, 'rest', 'REST', selectA());
  f.time.wall++;
  const before = f.vault.head;
  assert.deepEqual(await host.consider({ requestId: 'rest', selection: selectA() }),
    { kind: 'NOT_STARTED', code: 'INTERACTION_TERMINATED' });
  assert.deepEqual(f.vault.head, before);
  assert.deepEqual(await host.consider({ requestId: 'rest', selection: host.select({ ...emptySlots(), goal: b.memory }) }),
    { kind: 'NOT_STARTED', code: 'INTERACTION_IDEMPOTENCY_CONFLICT' });
  assert.equal(f.rawCalls.length, 1);
  await decide(f, host, 'enter', 'ENTER', selectA()); assert.equal(host.snapshot().state, 'PARTICIPATING');
  await decide(f, host, 'silent', 'SILENT', selectA()); assert.equal(host.snapshot().state, 'PARTICIPATING');
  await decide(f, host, 'leave', 'LEAVE', selectA()); assert.equal(host.snapshot().state, 'AWAY');
  await decide(f, host, 'enter-again', 'ENTER', selectA());
  f.choose('PUBLIC_TEXT', PRIVATE);
  const denied = await host.consider({ requestId: 'public-disabled', selection: selectA() }); await idle(host);
  assert.deepEqual(denied, { kind: 'UNKNOWN', cycleId: 'public-disabled', code: 'OUTPUT_DISABLED' });
  assert.deepEqual(f.vault.requestReceipt('public-disabled'), { state: 'unknown', reserved: true, deliveryId: null });
  assert.throws(() => f.vault.completeNoOutput('public-disabled'));
  assert.equal(f.stats.offers, 0); assert.equal(f.vault.status.lastAcknowledgedDeliveryId, null);
  assert.equal(f.vault.reserved, 6); assert.equal(f.vault.status.unknownRequests, 1);
  privateFree(host.snapshot()); privateFree(denied);
});

test('closing one host keeps the shared worker busy until the original ignored-abort Promise settles; UNKNOWN never upgrades', async t => {
  const f = fixture(t), worker = f.worker(), first = f.mount(f.configFor(worker)), second = f.mount(f.configFor(worker));
  const firstSelection = first.select(emptySlots()), secondSelection = second.select(emptySlots());
  const held = deferred<string>();
  f.steps.push(request => { assert(f.gate(request)); return held.promise; });
  const pending = first.consider({ requestId: 'held-R', selection: firstSelection });
  const admittedBy = performance.now() + 3000;
  while (f.stats.dispatches === 0) { assert(performance.now() < admittedBy, 'first request was not admitted'); await tick(); }
  first.close();
  assert.equal((await pending).kind, 'UNKNOWN');
  assert.deepEqual(f.vault.requestReceipt('held-R'), { state: 'unknown', reserved: true, deliveryId: null });
  assert.equal(second.snapshot().actualPending, true);
  assert.deepEqual(await second.consider({ requestId: 'blocked-R', selection: secondSelection }), { kind: 'NOT_STARTED', code: 'BUSY' });
  assert.equal(f.vault.requestReceipt('blocked-R'), null); assert.equal(f.rawCalls.length, 1);
  held.resolve(encoded('ENTER')); await idle(second);
  assert.equal(first.snapshot().state, 'CLOSED');
  assert.deepEqual(f.vault.requestReceipt('held-R'), { state: 'unknown', reserved: true, deliveryId: null });
  assert.throws(() => f.vault.completeNoOutput('held-R'));
  await decide(f, second, 'new-R', 'REST');
  assert.equal(f.vault.reserved, 2); assert.equal(f.stats.offers, 0);
});

test('claim/reserve callbacks fence effects, while postcommit close/TTL preserve the actual completed disk fact', async t => {
  for (const scenario of ['claim-close', 'reserve-close', 'complete-close', 'complete-ttl'] as const) await t.test(scenario, async child => {
    const f = fixture(child), seed = f.seed('finite', 100_001), worker = f.worker();
    const host = f.mount(f.configFor(worker, [seed.memory])), selection = host.select({ ...emptySlots(), goal: seed.memory });
    const target = scenario === 'claim-close' ? 1 : scenario === 'reserve-close' ? 2 : 3;
    let commits = 0, triggered = false;
    f.hooks.fault = point => {
      if (point === 'stage-written') commits++;
      if (commits === target && point === (scenario === 'complete-close' ? 'finalized' : 'stage-written')) {
        triggered = true;
        if (scenario === 'complete-ttl') f.time.wall = 100_002;
        else host.close();
      }
    };
    f.choose('ENTER');
    const answer = await host.consider({ requestId: 'callback-R', selection }); await idle(host);
    assert(triggered); assert.equal(answer.kind, 'UNKNOWN'); assert.notEqual(host.snapshot().state, 'PARTICIPATING');
    const final = f.vault.requestReceipt('callback-R');
    assert.deepEqual(final, target === 3 ? completed : { state: 'unknown', reserved: target === 2, deliveryId: null });
    assert.equal(f.rawCalls.length, target === 1 ? 0 : 1);
    assert.equal(f.stats.dispatches, target === 3 ? 1 : 0); assert.equal(f.stats.takes, 0); assert.equal(f.stats.offers, 0);
    assert.equal(f.vault.status.lastAcknowledgedDeliveryId, null);
    privateFree(answer);
  });
  await t.test('actual source revocation after raw dispatch refuses completion', async child => {
    const f = fixture(child), seed = f.seed('revocable'), host = f.mount(f.configFor(f.worker(), [seed.memory]));
    f.steps.push(request => {
      assert(f.gate(request)); f.store.revoke(f.store.scope(f.scope.id), seed.source);
      return Object.freeze(Promise.resolve(encoded('ENTER')));
    });
    const answer = await host.consider({ requestId: 'revoked-R', selection: host.select({ ...emptySlots(), goal: seed.memory }) });
    await idle(host); assert.equal(answer.kind, 'UNKNOWN');
    assert.deepEqual(f.vault.requestReceipt('revoked-R'), { state: 'unknown', reserved: true, deliveryId: null });
    assert.notEqual(host.snapshot().state, 'PARTICIPATING'); assert.equal(f.stats.offers, 0);
  });
});

const childPath = fileURLToPath(new URL('./fixtures/anchored-live-choice-durable-child.ts', import.meta.url));
function chain() {
  const root = mkdtempSync(join(tmpdir(), 'anchored-choice-native-children-')); assert(!root.toLowerCase().includes('onedrive'));
  const keys = generateKeySet();
  const wire = { root, keys: { version: 2, keyEpoch: keys.keyEpoch, storageDEK: Buffer.from(keys.storageDEK).toString('base64'),
    ingressKey: Buffer.from(keys.ingressKey).toString('base64') } };
  let scopeId: string | undefined, vaultDirectory: string | undefined, serial = 0;
  return (phase: string, faultCase?: string) => {
    const result = spawnSync(process.execPath, [childPath, '--child'], {
      cwd: fileURLToPath(new URL('../', import.meta.url)), input: JSON.stringify({ ...wire, phase,
        ...(scopeId === undefined ? {} : { scopeId }), ...(vaultDirectory === undefined ? {} : { vaultDirectory }),
        ...(faultCase === undefined ? {} : { faultCase }) }), encoding: 'utf8', timeout: 25_000, maxBuffer: 65_536,
      windowsHide: true, env: {} });
    const prefix = String(++serial) + '-' + phase;
    writeFileSync(join(root, prefix + '.stdout.log'), result.stdout ?? '', { flag: 'wx', mode: 0o600 });
    writeFileSync(join(root, prefix + '.stderr.log'), result.stderr ?? '', { flag: 'wx', mode: 0o600 });
    writeFileSync(join(root, prefix + '.exit.json'), JSON.stringify({ status: result.status, signal: result.signal,
      launchError: result.error !== undefined }), { flag: 'wx', mode: 0o600 });
    assert.equal(result.error, undefined); assert.equal(result.signal, null);
    for (const secret of [wire.keys.storageDEK, wire.keys.ingressKey, PRIVATE]) {
      assert(!result.stdout.includes(secret)); assert(!result.stderr.includes(secret));
    }
    const lines = result.stdout.trim().split(/\r?\n/); assert.equal(lines.length, 1);
    const value = JSON.parse(lines[0]!) as Record<string, unknown>;
    assert.equal(result.status, 0, JSON.stringify(value)); assert.equal(value.status, 'PASS', JSON.stringify(value));
    assert.equal(value.phase, phase); assert.equal(value.networkCalls, 0);
    assert.equal(typeof value.scopeId, 'string');
    if (scopeId !== undefined) assert.equal(value.scopeId, scopeId);
    scopeId = value.scopeId as string;
    if (typeof value.vaultDirectory === 'string') vaultDirectory = value.vaultDirectory;
    return value;
  };
}

test('fresh children preserve four no-output outcomes and prior UNKNOWN through reopen, cold archive, backup and restore', () => {
  const run = chain();
  assert.equal(run('A').consumed, 5);
  assert.equal(run('B').rawStarts, 0);
  assert.equal(run('C').cold, 5);
  const restored = run('D'); assert.equal(restored.rawStarts, 0); assert.equal(restored.consumed, 5); assert.equal(restored.unknown, 1);
});

test('fresh child faults preserve PREPARED and finalized truth without retrying or upgrading a persisted UNKNOWN', async t => {
  for (const faultCase of ['claim-prepared', 'reserve-prepared', 'complete-stage', 'complete-prepared', 'complete-finalized']) {
    await t.test(faultCase, () => {
      const run = chain(), failed = run('FAULT', faultCase), recovered = run('RECOVER', faultCase);
      assert.equal(failed.authorityState, faultCase.endsWith('-prepared') ? 'PREPARED' : 'ACTIVE');
      assert.equal(recovered.rawStarts, 0);
      assert.deepEqual(recovered.receipt, {
        state: ['complete-prepared', 'complete-finalized'].includes(faultCase) ? 'completed_no_output' : 'unknown',
        reserved: !faultCase.startsWith('claim-'), deliveryId: null,
      });
    });
  }
});

test('the legacy M2 profile cannot write the new terminal or manufacture an ACK', t => {
  const root = mkdtempSync(join(tmpdir(), 'anchored-choice-legacy-m2-')), directory = join(root, 'm2'); mkdirSync(directory);
  const config = { directory, identity: 'synthetic-legacy-only', keyBase64: randomBytes(32).toString('base64') };
  const old = new DurableMemory(config, MAX_CALLS, { clock: { wall: () => 100_000, monotonic: () => 1000 } });
  t.after(() => old.close());
  old.claim('legacy-R', 'fixed'); old.reserve('legacy-R');
  assert.throws(() => Reflect.apply(old.terminal, old, ['legacy-R', 'completed_no_output']));
  assert.equal(old.status.lastAcknowledgedDeliveryId, null);
  // An authenticated, otherwise valid legacy authority containing the new enum must also refuse reading.
  const db = new DatabaseSync(':memory:'), key = randomBytes(32); t.after(() => db.close());
  db.exec('CREATE TABLE entries (sequence INTEGER PRIMARY KEY, sealed BLOB NOT NULL) STRICT; PRAGMA user_version=1');
  const authority = { version: 1, identity: config.identity, sequence: 1, previous: '',
    checkpoint: 'checkpoint-1-00000000-0000-0000-0000-000000000000.bin', sha256: 'a'.repeat(64), revocationHighWater: 0,
    safety: { version: 1, identity: config.identity, maxCalls: MAX_CALLS, reserved: 1, lastWall: 100_000,
      lastSourceRef: null, lastAcknowledgedDeliveryId: null,
      ingress: [{ key: 'b'.repeat(64), fingerprint: 'c'.repeat(64), state: 'completed_no_output',
        reserved: true, deliveryId: null, feedbackConsumed: false }] } };
  db.prepare('INSERT INTO entries VALUES (?,?)').run(1, seal(authority, 'authority', key));
  assert.throws(() => readAuthority(db, key, config.identity, MAX_CALLS), /DURABLE_CORRUPT/);
});
