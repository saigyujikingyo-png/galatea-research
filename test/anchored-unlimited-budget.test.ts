import assert from 'node:assert/strict';
import { test } from 'node:test';
import type { TestContext } from 'node:test';
import { spawnSync } from 'node:child_process';
import { randomBytes } from 'node:crypto';
import { existsSync, mkdtempSync, readFileSync, readdirSync, realpathSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import { DatabaseSync } from 'node:sqlite';
import { AnchoredVault } from '../src/anchored-vault.ts';
import type { AnchoredConfig, AnchoredFault } from '../src/anchored-vault.ts';
import { generateKeySet, identityOf, validateSafetyState } from '../src/anchored-codec.ts';
import type { StorageProfile } from '../src/anchored-codec.ts';
import { LocalSqliteAuthority, AUTHORITY_READ_LIMIT, AUTHORITY_WRITE_LIMIT } from '../src/local-sqlite-authority.ts';
import { MAX_COMMITS, MAX_DISK, MAX_IMAGE, readAuthority, seal, sha, validateIdentityBudget } from '../src/durable-codec.ts';
import type { Safety } from '../src/durable-codec.ts';

const clock = { wall: () => 100, monotonic: () => 0 };
const unlimited = { callBudget: 'unlimited' as const };
const hashes = (directory: string) => readdirSync(directory).sort().map(name => [name, sha(readFileSync(join(directory, name)))]);
function fixture(t: TestContext, maxCalls = 2, storageProfile: StorageProfile | null = 'blocks-br4-safety-br4-v1') {
  const root = realpathSync.native(mkdtempSync(join(tmpdir(), 'anchored-unlimited-')));
  const authorityConfig = { directory: join(root, 'authority'), authorityId: 'synthetic', custodyDomain: 'independent' };
  const authority = LocalSqliteAuthority.create(authorityConfig), authorities = [authority], handles: AnchoredVault[] = [];
  const config: AnchoredConfig = { directory: join(root, 'vault'), vaultId: 'synthetic', identity: 'synthetic', storageDomain: 'payload',
    authority, keys: generateKeySet(), schemaVersion: 3, ...(storageProfile === null ? {} : { storageProfile }),
    ...(maxCalls === 120 ? { callBudgetProfile: 'cp1-30m-120-v1' as const } : {}) };
  const request = { authority, vaultId: config.vaultId, keys: config.keys, maxCalls,
    ...(maxCalls === 120 ? { callBudgetProfile: 'cp1-30m-120-v1' as const } : {}) };
  t.after(() => { for (const v of handles.reverse()) v.close(); for (const a of authorities.reverse()) a.close(); });
  const v = AnchoredVault.create(config, maxCalls, { clock }); handles.push(v);
  t.diagnostic(`retained synthetic directory: ${root}`);
  return { root, authorityConfig, authority, authorities, config, v, handles, request };
}
function settled(v: AnchoredVault, id: string) { v.claim(id, 'synthetic'); v.reserve(id); v.completeNoOutput(id); }

for (const maxCalls of [32, 120]) test(`explicit conversion preserves ${maxCalls} spent reservations and accepts the next call across cold opens`, t => {
  const f = fixture(t, maxCalls), original = f.v.head;
  const scope = f.v.store.ensureScope({ tenantId: 'synthetic', subjectId: 'synthetic', personaId: 'synthetic', relationshipId: 'synthetic' });
  for (let i = 1; i < maxCalls; i++) settled(f.v, `spent-${i}`);
  f.v.claim('uncertain', 'synthetic'); f.v.reserve('uncertain');
  f.v.claim('refused-at-cap', 'synthetic');
  assert.throws(() => f.v.reserve('refused-at-cap'), /REQUEST_BUDGET_EXHAUSTED/);
  assert.equal(f.v.callLimit, maxCalls); assert.equal(f.v.reserved, maxCalls);
  f.v.close(); f.authority.close();
  const authority = LocalSqliteAuthority.open(f.authorityConfig); f.authorities.push(authority);
  const config = { ...f.config, authority }, v = AnchoredVault.open({ ...config, ...unlimited }, maxCalls, { clock }); f.handles.push(v);
  assert.equal(v.callLimit, null); assert.equal(v.reserved, maxCalls);
  assert.deepEqual(identityOf(v.head), identityOf(original));
  assert.equal(v.store.scope(scope.id).runtimeEpoch, scope.runtimeEpoch + 1);
  assert.equal(v.requestReceipt('uncertain')!.state, 'unknown');
  assert.equal(v.requestReceipt('refused-at-cap')!.reserved, false);
  for (const id of ['spent-1', 'uncertain', 'refused-at-cap']) assert.throws(() => v.claim(id, 'synthetic'), /INTERACTION_TERMINATED/);
  assert.throws(() => v.reserve('uncertain'), /DURABLE_REQUEST_REQUIRED/);
  settled(v, 'after-conversion'); assert.equal(v.reserved, maxCalls + 1);
  v.close();
  const before = hashes(config.directory), authorityBefore = hashes(authority.directory);
  assert.throws(() => AnchoredVault.open(config, maxCalls, { clock }), /ANCHOR_CALL_BUDGET_REQUIRED/);
  assert.deepEqual(hashes(config.directory), before); assert.deepEqual(hashes(authority.directory), authorityBefore);
  const again = AnchoredVault.open({ ...config, ...unlimited }, maxCalls, { clock }); f.handles.push(again);
  assert.equal(again.reserved, maxCalls + 1); settled(again, 'next-boot'); assert.equal(again.reserved, maxCalls + 2);
  const capacity = AnchoredVault.inspectCapacity({ ...f.request, authority, ...unlimited });
  assert.equal(capacity.status, 'ACTIVE'); if (capacity.status !== 'ACTIVE') assert.fail();
  assert.equal(capacity.safety.maxCalls, maxCalls); assert.equal(capacity.safety.reserved, maxCalls + 2);
  assert.equal(capacity.safety.ingressLimit, 8192); assert.equal(capacity.generation.commitLimit, MAX_COMMITS);
  assert.equal(capacity.generation.diskLimitBytes, MAX_DISK); assert.equal(capacity.image.limitBytes, MAX_IMAGE);
  assert.equal(capacity.authority.limits.readLimitBytes, AUTHORITY_READ_LIMIT);
  assert.equal(capacity.authority.limits.writeLimitBytes, AUTHORITY_WRITE_LIMIT);
});

test('invalid modes and changed original maxCalls cannot enable or rebind a vault', t => {
  const f = fixture(t), target = join(f.root, 'not-created'), before = hashes(f.authority.directory);
  for (const callBudget of [null, false, 'UNLIMITED', 0]) assert.throws(() => AnchoredVault.create({
    ...f.config, directory: target, vaultId: 'other', callBudget: callBudget as never,
  }, 2, { clock }), /DURABLE_CONFIG/);
  assert.equal(existsSync(target), false); assert.deepEqual(hashes(f.authority.directory), before);
  f.v.close();
  assert.throws(() => AnchoredVault.open({ ...f.config, ...unlimited }, 3, { clock }), /ANCHOR_CORRUPT/);
  const v = AnchoredVault.open({ ...f.config, ...unlimited }, 2, { clock }); f.handles.push(v);
  assert.equal(v.reserved, 0); v.close();
  assert.throws(() => AnchoredVault.open(f.config, 2, { clock }), /ANCHOR_CALL_BUDGET_REQUIRED/);
  const fresh = AnchoredVault.create({ ...f.config, ...unlimited, directory: target, vaultId: 'other' }, 2, { clock }); f.handles.push(fresh);
  assert.equal(fresh.callLimit, null); assert.equal(fresh.reserved, 0);
});

test('unlimited backup and all source-changing maintenance entries require explicit permission', t => {
  const f = fixture(t); f.v.close();
  const v = AnchoredVault.open({ ...f.config, ...unlimited }, 2, { clock }); f.handles.push(v); settled(v, 'spent');
  const backupDirectory = join(f.root, 'backup'); v.exportBackup(backupDirectory); v.close();
  const targetDirectory = join(f.root, 'refused'), before = hashes(f.config.directory), auth = hashes(f.authority.directory);
  const request = { ...f.request, backupDirectory, targetDirectory, storageDomain: 'payload', operationId: 'without-opt-in' };
  assert.throws(() => AnchoredVault.inspectCapacity(f.request), /ANCHOR_CALL_BUDGET_REQUIRED/);
  assert.throws(() => AnchoredVault.verifyBackup(request), /ANCHOR_CALL_BUDGET_REQUIRED/);
  assert.throws(() => AnchoredVault.restoreBackup(request), /ANCHOR_CALL_BUDGET_REQUIRED/);
  assert.throws(() => AnchoredVault.rekeyBackup({ ...request, newStorageDEK: randomBytes(32) }), /ANCHOR_CALL_BUDGET_REQUIRED/);
  assert.throws(() => AnchoredVault.migrateBackup({ ...request, targetSchema: 3 }), /ANCHOR_CALL_BUDGET_REQUIRED/);
  assert.throws(() => AnchoredVault.compact(request), /ANCHOR_CALL_BUDGET_REQUIRED/);
  assert.throws(() => AnchoredVault.repackStore(request), /ANCHOR_CALL_BUDGET_REQUIRED/);
  assert.throws(() => AnchoredVault.upgradeStorage({ ...request, storageProfile: 'blocks-br4-safety-cold-v1' }), /ANCHOR_CALL_BUDGET_REQUIRED/);
  assert.throws(() => AnchoredVault.maintainFanout({ ...request, retainBatches: 1, resetConsumerIds: [] }), /ANCHOR_CALL_BUDGET_REQUIRED/);
  let accessorCalls = 0;
  assert.throws(() => AnchoredVault.inspectCapacity({ ...f.request, get callBudget() { accessorCalls++; return 'unlimited' as const; } }), /INVALID_INPUT/);
  assert.equal(accessorCalls, 0); assert.equal(existsSync(targetDirectory), false);
  assert.deepEqual(hashes(f.config.directory), before); assert.deepEqual(hashes(f.authority.directory), auth);
  AnchoredVault.verifyBackup({ ...request, ...unlimited });
  const receipt = AnchoredVault.restoreBackup({ ...request, ...unlimited });
  assert.deepEqual(AnchoredVault.restoreBackup({ ...request, ...unlimited }), receipt);
  const restored = AnchoredVault.open({ ...f.config, ...unlimited, directory: receipt.newHead.directory }, 2, { clock }); f.handles.push(restored);
  assert.equal(restored.reserved, 1); assert.equal(restored.callLimit, null);
  assert.throws(() => restored.claim('spent', 'synthetic'), /INTERACTION_TERMINATED/);
  settled(restored, 'after-restore'); settled(restored, 'over-old-limit'); assert.equal(restored.reserved, 3);
});

for (const storageProfile of [null, 'blocks-br4-safety-cold-v1'] as const) test(`unlimited mode survives ${storageProfile ?? 'original v2'} serialization and cold partition`, t => {
  const f = fixture(t, 2, storageProfile); settled(f.v, 'settled'); f.v.close();
  const v = AnchoredVault.open({ ...f.config, ...unlimited }, 2, { clock }); f.handles.push(v);
  v.claim('unknown', 'synthetic'); v.reserve('unknown'); v.terminal('unknown', 'failed');
  settled(v, 'third'); assert.equal(v.reserved, 3); v.close();
  let directory = f.config.directory;
  if (storageProfile !== null) {
    const request = { ...f.request, targetDirectory: join(f.root, 'archived'), storageDomain: 'payload', operationId: 'archive' };
    assert.throws(() => AnchoredVault.archiveTerminalSafety(request), /ANCHOR_CALL_BUDGET_REQUIRED/);
    const receipt = AnchoredVault.archiveTerminalSafety({ ...request, ...unlimited }); directory = receipt.newHead.directory;
    assert.deepEqual(AnchoredVault.archiveTerminalSafety({ ...request, ...unlimited }), receipt);
    assert.throws(() => AnchoredVault.archiveTerminalSafety(request), /ANCHOR_OPERATION_CONFLICT/);
  }
  const opened = AnchoredVault.open({ ...f.config, directory, ...unlimited }, 2, { clock }); f.handles.push(opened);
  assert.equal(opened.callLimit, null); assert.equal(opened.reserved, 3);
  assert.equal(opened.requestReceipt('unknown')!.state, 'unknown');
  assert.throws(() => opened.claim('unknown', 'synthetic'), /INTERACTION_TERMINATED/);
  const oldHead = opened.head; opened.completeNoOutput('settled'); assert.deepEqual(opened.head, oldHead);
  settled(opened, 'after-cold'); assert.equal(opened.reserved, 4);
  if (storageProfile !== null) {
    const capacity = AnchoredVault.inspectCapacity({ ...f.request, ...unlimited });
    assert.equal(capacity.status, 'ACTIVE'); if (capacity.status !== 'ACTIVE') assert.fail();
    assert.equal(capacity.safety.coldCount, 3); assert.equal(capacity.safety.unknownCount, 1);
  }
});

test('conversion before authority PREPARED leaves the original limited state and reservations intact', t => {
  const f = fixture(t, 1); settled(f.v, 'spent'); f.v.close(); const head = f.authority.inspect(f.config.vaultId)!.head;
  assert.throws(() => AnchoredVault.open({ ...f.config, ...unlimited }, 1, { clock,
    fault: point => { if (point === 'stage-written') throw new Error('synthetic conversion interruption'); },
  }), /ANCHOR_WRITE_FAILED/);
  assert.deepEqual(f.authority.inspect(f.config.vaultId)!.head, head);
  const v = AnchoredVault.open(f.config, 1, { clock }); f.handles.push(v);
  assert.equal(v.callLimit, 1); assert.equal(v.reserved, 1);
  v.claim('new', 'synthetic'); assert.throws(() => v.reserve('new'), /REQUEST_BUDGET_EXHAUSTED/);
});

for (const point of ['prepared', 'finalized'] as const satisfies readonly AnchoredFault[]) test(`actual child exits at conversion ${point}; original authority reconciles without replay or refund`, t => {
  const f = fixture(t, 1); settled(f.v, 'spent'); f.v.close();
  const { authority: _authority, keys, ...config } = f.config;
  const script = `
    import {LocalSqliteAuthority} from './src/local-sqlite-authority.ts';
    import {AnchoredVault} from './src/anchored-vault.ts';
    let chunks=[];for await(const chunk of process.stdin)chunks.push(chunk);
    const i=JSON.parse(Buffer.concat(chunks).toString());
    const authority=LocalSqliteAuthority.open(i.authorityConfig);
    const keys={...i.keys,storageDEK:Buffer.from(i.keys.storageDEK,'base64'),ingressKey:Buffer.from(i.keys.ingressKey,'base64')};
    AnchoredVault.open({...i.config,authority,keys,callBudget:'unlimited'},1,{clock:{wall:()=>100,monotonic:()=>0},fault:p=>{if(p===i.point)process.exit(47);}});
    process.exit(99);
  `;
  const child = spawnSync(process.execPath, ['--max-old-space-size=128', '--input-type=module', '-e', script], { cwd: process.cwd(),
    input: JSON.stringify({ authorityConfig: f.authorityConfig, config, point,
      keys: { ...keys, storageDEK: Buffer.from(keys.storageDEK).toString('base64'), ingressKey: Buffer.from(keys.ingressKey).toString('base64') } }),
    encoding: 'utf8', timeout: 15000, windowsHide: true });
  assert.equal(child.error, undefined); assert.equal(child.signal, null); assert.equal(child.status, 47, child.stderr);
  t.diagnostic(JSON.stringify({ originalChildPid: child.pid, naturalExit: child.status, point, modelCalls: 0 }));
  const row = f.authority.inspect(f.config.vaultId)!;
  if (point === 'prepared') {
    assert.equal(row.status, 'PREPARED');
    const request = { ...f.request, operationId: row.pending!.operationId }, files = hashes(f.config.directory), auth = hashes(f.authority.directory);
    assert.throws(() => AnchoredVault.reconcile(request), /ANCHOR_UNRESOLVED/);
    assert.deepEqual(hashes(f.config.directory), files); assert.deepEqual(hashes(f.authority.directory), auth);
    const receipt = AnchoredVault.reconcile({ ...request, ...unlimited });
    assert.deepEqual(AnchoredVault.reconcile({ ...request, ...unlimited }), receipt);
    // A completed receipt lookup has no publication, boot or call authority.
    const completedFiles = hashes(f.config.directory), completedAuth = hashes(f.authority.directory);
    assert.deepEqual(AnchoredVault.reconcile(request), receipt);
    assert.deepEqual(hashes(f.config.directory), completedFiles); assert.deepEqual(hashes(f.authority.directory), completedAuth);
  } else assert.equal(row.status, 'ACTIVE');
  assert.throws(() => AnchoredVault.open(f.config, 1, { clock }), /ANCHOR_CALL_BUDGET_REQUIRED/);
  const v = AnchoredVault.open({ ...f.config, ...unlimited }, 1, { clock }); f.handles.push(v);
  assert.equal(v.callLimit, null); assert.equal(v.reserved, 1);
  assert.throws(() => v.claim('spent', 'synthetic'), /INTERACTION_TERMINATED/);
  settled(v, 'after-exit'); assert.equal(v.reserved, 2);
});

test('persistent mode does not waive exact reservation totals, ingress capacity, or the legacy M2 reader', t => {
  const f = fixture(t, 1), identity = identityOf(f.v.head);
  const safety: Safety = { version: 1, identity: f.config.identity, maxCalls: 1, reserved: 0, ingress: [], lastWall: 0,
    lastSourceRef: null, lastAcknowledgedDeliveryId: null, ...unlimited };
  validateSafetyState(safety, identity, 1);
  assert.throws(() => validateSafetyState({ ...safety, reserved: 1 }, identity, 1), /ANCHOR_CORRUPT/);
  assert.throws(() => validateSafetyState({ ...safety, callBudget: 'unknown' as never }, identity, 1), /ANCHOR_CORRUPT/);
  const entry = { key: 'a'.repeat(64), fingerprint: 'b'.repeat(64), state: 'failed' as const, reserved: false, deliveryId: null, feedbackConsumed: false };
  assert.throws(() => validateSafetyState({ ...safety, ingress: Array.from({ length: 8193 }, () => entry) }, identity, 1), /ANCHOR_CORRUPT/);
  assert.throws(() => validateIdentityBudget('synthetic', 120), /DURABLE_CONFIG/);
  const db = new DatabaseSync(':memory:'), key = randomBytes(32);
  try {
    db.exec('PRAGMA user_version=1; CREATE TABLE entries (sequence INTEGER PRIMARY KEY, sealed BLOB NOT NULL) STRICT;');
    const value = { version: 1, identity: 'synthetic', sequence: 1, previous: '', checkpoint: 'checkpoint-1-00000000-0000-0000-0000-000000000000.bin',
      sha256: 'a'.repeat(64), safety, revocationHighWater: 0 };
    db.prepare('INSERT INTO entries VALUES (?,?)').run(1, seal(value, 'authority', key));
    assert.throws(() => readAuthority(db, key, 'synthetic', 1), /DURABLE_CORRUPT/);
  } finally { key.fill(0); db.close(); }
});
