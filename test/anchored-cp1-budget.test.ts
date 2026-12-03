import assert from 'node:assert/strict';
import { test } from 'node:test';
import type { TestContext } from 'node:test';
import { existsSync, mkdtempSync, readFileSync, readdirSync, realpathSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import { AnchoredVault } from '../src/anchored-vault.ts';
import type { AnchoredConfig } from '../src/anchored-vault.ts';
import { generateKeySet, INCREMENTAL_MARKER } from '../src/anchored-codec.ts';
import { MAX_COMMITS, MAX_DISK, MAX_IMAGE, sha, validateIdentityBudget } from '../src/durable-codec.ts';
import { LocalSqliteAuthority, AUTHORITY_READ_LIMIT, AUTHORITY_WRITE_LIMIT } from '../src/local-sqlite-authority.ts';

const callBudgetProfile = 'cp1-30m-120-v1' as const;
const clock = { wall: () => 100, monotonic: () => 0 };
const hashes = (directory: string) => readdirSync(directory).sort().map(name => [name, sha(readFileSync(join(directory, name)))]);
function fixture(t: TestContext, maxCalls = 120, extended = true) {
  const root = realpathSync.native(mkdtempSync(join(tmpdir(), 'anchored-cp1-budget-')));
  const authorityConfig = { directory: join(root, 'authority'), authorityId: 'synthetic', custodyDomain: 'independent' };
  const authority = LocalSqliteAuthority.create(authorityConfig), authorities = [authority], handles: AnchoredVault[] = [];
  const config: AnchoredConfig = { directory: join(root, 'vault'), vaultId: 'synthetic', identity: 'synthetic', storageDomain: 'payload',
    authority, keys: generateKeySet(), schemaVersion: 3, storageProfile: 'blocks-br4-safety-br4-v1',
    ...(extended ? { callBudgetProfile } : {}) };
  t.after(() => { for (const v of handles.reverse()) v.close(); for (const a of authorities.reverse()) a.close(); });
  const v = AnchoredVault.create(config, maxCalls, { clock }); handles.push(v);
  t.diagnostic(`retained synthetic directory: ${root}`);
  const request = { authority, vaultId: config.vaultId, keys: config.keys, maxCalls, ...(extended ? { callBudgetProfile } : {}) };
  return { root, authorityConfig, authority, authorities, config, v, handles, request };
}
function settled(v: AnchoredVault, id: string) { v.claim(id, 'synthetic payload'); v.reserve(id); v.completeNoOutput(id); }

// The old M2 validator and unselected Anchored callers retain the original ceiling.
test('default and M2 budgets stay at 32; an explicit profile admits only exactly 120 before writes', t => {
  validateIdentityBudget('synthetic', 0); validateIdentityBudget('synthetic', 32);
  for (const n of [33, 120, -1, NaN, 1.5]) assert.throws(() => validateIdentityBudget('synthetic', n), /DURABLE_CONFIG/);
  const f = fixture(t, 32, false), before = hashes(f.authority.directory);
  const target = join(f.root, 'not-created');
  for (const n of [33, 120]) assert.throws(() => AnchoredVault.create({ ...f.config, directory: target, vaultId: 'other' }, n, { clock }), /DURABLE_CONFIG/);
  for (const n of [0, 32, 119, 121, NaN])
    assert.throws(() => AnchoredVault.create({ ...f.config, directory: target, vaultId: 'other', callBudgetProfile }, n, { clock }), /DURABLE_CONFIG/);
  for (const profile of [null, 'unknown', false])
    assert.throws(() => AnchoredVault.create({ ...f.config, directory: target, vaultId: 'other', callBudgetProfile: profile as never }, 32, { clock }), /DURABLE_CONFIG/);
  assert.equal(existsSync(target), false); assert.deepEqual(hashes(f.authority.directory), before);
  f.v.close(); const opened = AnchoredVault.open(f.config, 32, { clock }); f.handles.push(opened);
  assert.equal(opened.reserved, 0);
});

test('120 reserved calls survive cold open, keep UNKNOWN and duplicates consumed, and refuse call 121', t => {
  const f = fixture(t);
  const marker = JSON.parse(readFileSync(join(f.config.directory, INCREMENTAL_MARKER), 'utf8'));
  assert.equal(Object.hasOwn(marker, 'callBudgetProfile'), false);
  for (let i = 1; i < 36; i++) settled(f.v, `call-${i}`);
  f.v.claim('call-36', 'synthetic payload'); f.v.reserve('call-36');
  assert.equal(f.v.reserved, 36); f.v.close(); f.authority.close();
  const authority = LocalSqliteAuthority.open(f.authorityConfig); f.authorities.push(authority);
  const config = { ...f.config, authority }, v = AnchoredVault.open(config, 120, { clock }); f.handles.push(v);
  assert.equal(v.reserved, 36); assert.equal(v.status.unknownRequests, 1);
  assert.equal(v.requestReceipt('call-36')!.state, 'unknown');
  for (const id of ['call-1', 'call-36']) assert.throws(() => v.claim(id, 'synthetic payload'), /INTERACTION_TERMINATED/);
  assert.throws(() => v.claim('call-36', 'changed'), /INTERACTION_IDEMPOTENCY_CONFLICT/);
  assert.throws(() => v.reserve('call-36'), /DURABLE_REQUEST_REQUIRED/);
  assert.equal(v.reserved, 36);
  for (let i = 37; i <= 120; i++) settled(v, `call-${i}`);
  const beforeDuplicate = v.head; v.completeNoOutput('call-120'); assert.deepEqual(v.head, beforeDuplicate);
  v.claim('call-121', 'synthetic payload');
  assert.throws(() => v.reserve('call-121'), /REQUEST_BUDGET_EXHAUSTED/);
  assert.equal(v.reserved, 120); assert.equal(v.requestReceipt('call-121')!.reserved, false);
  const capacity = AnchoredVault.inspectCapacity({ ...f.request, authority });
  assert.equal(capacity.status, 'ACTIVE'); if (capacity.status !== 'ACTIVE') assert.fail('active capacity required');
  assert.equal(capacity.safety.reserved, 120); assert.equal(capacity.safety.maxCalls, 120);
  assert.equal(capacity.safety.ingressCount, 121); assert.equal(capacity.safety.unknownCount, 1);
  assert.equal(capacity.generation.commitLimit, MAX_COMMITS); assert.equal(capacity.generation.diskLimitBytes, MAX_DISK);
  assert.equal(capacity.image.limitBytes, MAX_IMAGE); assert.equal(capacity.generation.directory.complete, true);
  assert.ok(capacity.generation.sequence >= 360 && capacity.generation.sequence < MAX_COMMITS);
  assert.ok(capacity.generation.directory.totalBytes! < MAX_DISK); assert.ok(capacity.image.bytes < MAX_IMAGE);
  assert.equal(capacity.authority.limits.writeLimitBytes, AUTHORITY_WRITE_LIMIT);
  assert.equal(capacity.authority.limits.readLimitBytes, AUTHORITY_READ_LIMIT);
  assert.deepEqual(capacity.blockers, []); assert.deepEqual(capacity.authority.blockers, []);
  t.diagnostic(JSON.stringify({ syntheticDurableReservations: 120, rawModelCalls: 0, capacity }));
});

test('all public 120-budget requests require the explicit profile without changing current files', t => {
  const f = fixture(t), backupDirectory = join(f.root, 'backup'); f.v.exportBackup(backupDirectory); f.v.close();
  const { callBudgetProfile: _profile, ...request } = f.request;
  const targetDirectory = join(f.root, 'refused'), source = hashes(f.config.directory), authority = hashes(f.authority.directory);
  const generation = { ...request, targetDirectory, storageDomain: 'payload', operationId: 'no-profile' };
  assert.throws(() => AnchoredVault.inspectCapacity(request), /INVALID_INPUT/);
  assert.throws(() => AnchoredVault.verifyBackup({ ...request, backupDirectory }), /DURABLE_CONFIG/);
  assert.throws(() => AnchoredVault.restoreBackup({ ...generation, backupDirectory }), /DURABLE_CONFIG/);
  assert.throws(() => AnchoredVault.compact(generation), /DURABLE_CONFIG/);
  assert.throws(() => AnchoredVault.repackStore(generation), /DURABLE_CONFIG/);
  assert.throws(() => AnchoredVault.archiveTerminalSafety(generation), /DURABLE_CONFIG/);
  assert.throws(() => AnchoredVault.upgradeStorage({ ...generation, storageProfile: 'blocks-br4-safety-cold-v1' }), /DURABLE_CONFIG/);
  assert.throws(() => AnchoredVault.maintainFanout({ ...generation, retainBatches: 1, resetConsumerIds: [] }), /DURABLE_CONFIG/);
  assert.throws(() => AnchoredVault.reconcile({ ...request, operationId: 'no-profile' }), /DURABLE_CONFIG/);
  assert.equal(existsSync(targetDirectory), false); assert.deepEqual(hashes(f.config.directory), source); assert.deepEqual(hashes(f.authority.directory), authority);
  let getterCalls = 0;
  const accessor = { ...f.request, get callBudgetProfile() { getterCalls++; return callBudgetProfile; } };
  assert.throws(() => AnchoredVault.inspectCapacity(accessor), /INVALID_INPUT/); assert.equal(getterCalls, 0);
  assert.throws(() => AnchoredVault.inspectCapacity({ ...f.request, callBudgetProfile: 'unknown' as never }), /INVALID_INPUT/);
});

for (const original of [32, 120]) test(`${original} cannot be reopened or restored with the other lifetime budget`, t => {
  const f = fixture(t, original, original === 120); settled(f.v, 'spent');
  const backupDirectory = join(f.root, 'backup'); f.v.exportBackup(backupDirectory); f.v.close();
  const targetDirectory = join(f.root, 'refused'), source = hashes(f.config.directory), authority = hashes(f.authority.directory);
  const { callBudgetProfile: _profile, ...oldConfig } = f.config;
  const other = original === 32 ? 120 : 32;
  const nextProfile = other === 120 ? { callBudgetProfile } : {};
  assert.throws(() => AnchoredVault.open({ ...oldConfig, ...nextProfile }, other, { clock }), /ANCHOR_CORRUPT/);
  const request = { authority: f.authority, keys: f.config.keys, maxCalls: other, ...nextProfile };
  assert.throws(() => AnchoredVault.verifyBackup({ ...request, backupDirectory }), /ANCHOR_CORRUPT/);
  assert.throws(() => AnchoredVault.restoreBackup({ ...request, backupDirectory, targetDirectory, storageDomain: 'payload', operationId: 'mismatch' }), /ANCHOR_CORRUPT/);
  assert.throws(() => AnchoredVault.inspectCapacity({ ...request, vaultId: f.config.vaultId }), /ANCHOR_CORRUPT/);
  assert.equal(existsSync(targetDirectory), false); assert.deepEqual(hashes(f.config.directory), source); assert.deepEqual(hashes(f.authority.directory), authority);
  const v = AnchoredVault.open(f.config, original, { clock }); f.handles.push(v); assert.equal(v.reserved, 1);
});

test('120-budget backup, verification and restore preserve spent and unresolved reservations', t => {
  const f = fixture(t); settled(f.v, 'settled');
  f.v.claim('uncertain', 'synthetic payload'); f.v.reserve('uncertain');
  const backupDirectory = join(f.root, 'backup'), exported = f.v.exportBackup(backupDirectory);
  const source = hashes(f.config.directory), authority = hashes(f.authority.directory);
  assert.deepEqual(AnchoredVault.verifyBackup({ ...f.request, backupDirectory }), exported);
  assert.deepEqual(hashes(f.config.directory), source); assert.deepEqual(hashes(f.authority.directory), authority);
  const request = { ...f.request, backupDirectory, targetDirectory: join(f.root, 'restored'), storageDomain: 'payload', operationId: 'restore-120' };
  const receipt = AnchoredVault.restoreBackup(request); assert.deepEqual(AnchoredVault.restoreBackup(request), receipt);
  f.v.close(); const v = AnchoredVault.open({ ...f.config, directory: receipt.newHead.directory }, 120, { clock }); f.handles.push(v);
  assert.equal(v.reserved, 2); assert.equal(v.status.unknownRequests, 1);
  assert.throws(() => v.claim('uncertain', 'synthetic payload'), /INTERACTION_TERMINATED/);
  settled(v, 'after-restore'); assert.equal(v.reserved, 3);
  const c = AnchoredVault.inspectCapacity(f.request); assert.equal(c.status, 'ACTIVE'); if (c.status !== 'ACTIVE') assert.fail();
  assert.equal(c.safety.maxCalls, 120); assert.equal(c.safety.reserved, 3); assert.equal(c.currentHead.directory, receipt.newHead.directory);
});

test('120-budget compact and PREPARED reconcile retain the original Safety without quota reset', t => {
  const f = fixture(t); settled(f.v, 'settled'); f.v.claim('uncertain', 'synthetic payload'); f.v.reserve('uncertain');
  const request = { ...f.request, targetDirectory: join(f.root, 'compacted'), storageDomain: 'payload', operationId: 'compact-120' };
  assert.throws(() => AnchoredVault.compact({ ...request, fault: point => { if (point === 'prepared') throw new Error('synthetic prepared stop'); } }), /synthetic prepared stop/);
  f.v.close(); assert.equal(AnchoredVault.inspectCapacity(f.request).status, 'PREPARED');
  const source = hashes(f.config.directory), target = hashes(request.targetDirectory), authority = hashes(f.authority.directory);
  const wrong = { authority: f.authority, vaultId: f.config.vaultId, keys: f.config.keys, operationId: request.operationId, maxCalls: 32 };
  assert.throws(() => AnchoredVault.reconcile(wrong), /ANCHOR_UNRESOLVED/);
  assert.deepEqual(hashes(f.config.directory), source); assert.deepEqual(hashes(request.targetDirectory), target); assert.deepEqual(hashes(f.authority.directory), authority);
  const receipt = AnchoredVault.reconcile({ ...f.request, operationId: request.operationId });
  assert.deepEqual(AnchoredVault.reconcile({ ...f.request, operationId: request.operationId }), receipt);
  assert.deepEqual(AnchoredVault.compact(request), receipt);
  const v = AnchoredVault.open({ ...f.config, directory: receipt.newHead.directory }, 120, { clock }); f.handles.push(v);
  assert.equal(v.reserved, 2); assert.equal(v.status.unknownRequests, 1);
  settled(v, 'next'); assert.equal(v.reserved, 3);
});
