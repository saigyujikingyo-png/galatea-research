import assert from 'node:assert/strict';
import { existsSync, lstatSync, realpathSync, rmSync } from 'node:fs';
import { createServer } from 'node:net';
import { tmpdir } from 'node:os';
import { basename, dirname, resolve } from 'node:path';
import { DatabaseSync } from 'node:sqlite';
import type { MockTracker, TestContext } from 'node:test';
import { generateKeySet } from '../../src/anchored-codec.ts';
import type { SourceRef } from '../../src/contracts.ts';
import type { AnchorReceipt, AnchorRow, PendingCommit } from '../../src/local-sqlite-authority.ts';
import { launchTextInstance } from '../../src/text-instance-launcher.ts';
import type { TextInstance } from '../../src/text-instance-launcher.ts';
import { createTextInstanceOperator } from '../../src/text-instance-operator.ts';
import type { TextInstanceOperatorLaunchConfig } from '../../src/text-instance-operator.ts';
import { admission, configFor, freePort, provision, scriptedRaw, tempRoot, until, VAULT_ID } from './text-instance-launcher-child.ts';
import { login, modelServer, operatorConfig, tlsClient } from './text-instance-inbox-wiring.ts';

export { login, tlsClient };

export async function memoryFlowFixture(t: TestContext, transport: 'operator' | 'scripted' | 'ignored-abort' = 'operator') {
  const root = tempRoot(), keys = generateKeySet(), memory = admission(), raw = scriptedRaw();
  const systemTemp = realpathSync(tmpdir()), ownedRoot = realpathSync(root), rootIdentity = lstatSync(root);
  const instances: TextInstance[] = [], ports = new Set<number>();
  let completed = false, server: Awaited<ReturnType<typeof modelServer>> | undefined;
  t.after(async () => {
    const bodyCompleted = completed;
    const failures: unknown[] = [];
    for (const release of server?.releases ?? []) {
      try { release(); } catch (error) { failures.push(error); }
    }
    for (const instance of instances) {
      try { await instance.close(); await until(() => !instance.snapshot().live.actualPending); }
      catch (error) { failures.push(error); }
    }
    try { memory.close(); } catch (error) { failures.push(error); }
    try { await server?.close(); } catch (error) { failures.push(error); }
    for (const port of ports) {
      const probe = createServer();
      try {
        await new Promise<void>((resolveListen, reject) => {
          probe.once('error', reject); probe.listen(port, '127.0.0.1', resolveListen);
        });
      } catch (error) { failures.push(error); }
      finally {
        if (probe.listening) await new Promise<void>(resolveClose => probe.close(error => {
          if (error) failures.push(error); resolveClose();
        }));
      }
    }
    if (bodyCompleted && !t.signal.aborted && failures.length === 0) {
      try {
        assert.equal(realpathSync(tmpdir()), systemTemp);
        assert.equal(realpathSync(root), ownedRoot);
        assert.equal(dirname(ownedRoot), systemTemp);
        assert.match(basename(ownedRoot), /^text-instance-launcher-[A-Za-z0-9]+$/u);
        const current = lstatSync(root);
        assert(current.isDirectory() && !current.isSymbolicLink());
        assert.equal(current.dev, rootIdentity.dev); assert.equal(current.ino, rootIdentity.ino);
        rmSync(ownedRoot, { recursive: true });
        assert.equal(existsSync(ownedRoot), false);
      } catch (error) { failures.push(error); }
    }
    if (!bodyCompleted || t.signal.aborted || failures.length) {
      t.diagnostic(`MEMORY_FLOW_TEMP_RETAINED_OR_CLEANUP_INCOMPLETE: ${ownedRoot}; bodyCompleted=${bodyCompleted}; aborted=${t.signal.aborted}`);
      for (const error of failures) t.diagnostic(`MEMORY_FLOW_CLEANUP_FAILED: ${String(error)}`);
    }
    if (bodyCompleted && !t.signal.aborted && failures.length) throw new AggregateError(failures, 'MEMORY_FLOW_CLEANUP_FAILED');
  });
  const model = server = await modelServer();
  ports.add(Number(new URL(model.endpoint).port));
  provision(root);
  const fetcher = transport === 'ignored-abort'
    ? ((url, init) => model.guarded(url, { ...init, signal: null })) as typeof fetch : model.guarded;
  const operator = createTextInstanceOperator(operatorConfig(model.endpoint), { fetch: fetcher });
  const config = async (scopeId: string | null = null, refs: readonly SourceRef[] = []): Promise<TextInstanceOperatorLaunchConfig> => {
    const port = await freePort(); ports.add(port);
    const { raw: _raw, ...value } = configFor({ root, keys, memory, raw: raw.raw, port, scopeId,
      mode: scopeId === null ? 'create' : 'open', refs: [...refs] });
    return value;
  };
  const launch = async (value: TextInstanceOperatorLaunchConfig) => {
    const instance = await (transport === 'scripted' ? launchTextInstance({ ...value, raw: raw.raw }) : operator.launch(value));
    instances.push(instance); return instance;
  };
  return { root, keys, memory, raw, model, operator, config, launch, complete() { completed = true; } };
}

export type MemoryFlowCommitPhase = 'READ' | 'PREPARED' | 'FINALIZE' | 'GUARD';

function authorityState(database: DatabaseSync, operationId?: string) {
  const state = database.prepare('SELECT state FROM vaults WHERE vault_id=?').get(VAULT_ID)?.state;
  assert.equal(typeof state, 'string');
  const receipt = operationId === undefined ? undefined
    : database.prepare('SELECT receipt FROM receipts WHERE vault_id=? AND operation_id=?').get(VAULT_ID, operationId)?.receipt;
  return { row: JSON.parse(state as string) as AnchorRow,
    receipt: receipt === undefined ? null : JSON.parse(receipt as string) as AnchorReceipt };
}

export function readMemoryFlowAuthority(directory: string, operationId?: string) {
  const expected = resolve(directory, 'authority.sqlite');
  const database = new DatabaseSync(expected, { readOnly: true, timeout: 0, allowExtension: false });
  try {
    const main = database.prepare('PRAGMA database_list').all().find(row => row.name === 'main');
    assert.equal(typeof main?.file, 'string'); assert.equal(resolve(main!.file as string), expected);
    return authorityState(database, operationId);
  } finally { database.close(); }
}

export function authorityCommitFault(mocks: MockTracker, directory: string, phase: MemoryFlowCommitPhase, afterCommit: boolean) {
  const exec = DatabaseSync.prototype.exec, prepare = DatabaseSync.prototype.prepare;
  const expected = resolve(directory, 'authority.sqlite');
  let armed = false, target: DatabaseSync | undefined;
  let preview = false, preparedCommitted = false, finalizedCommitted = false, guardBegan = false;
  const evidence = { previewRollbacks: 0, phases: [] as MemoryFlowCommitPhase[], nativeCommits: [] as MemoryFlowCommitPhase[],
    injections: 0, phaseAtFault: null as MemoryFlowCommitPhase | null, transactionAtFault: null as boolean | null,
    pending: null as PendingCommit | null, durableAtFault: null as ReturnType<typeof readMemoryFlowAuthority> | null };
  const isTarget = (database: DatabaseSync): boolean => {
    const main = prepare.call(database, 'PRAGMA database_list').all().find(row => row.name === 'main');
    return typeof main?.file === 'string' && resolve(main.file) === expected;
  };
  mocks.method(DatabaseSync.prototype, 'exec', function(this: DatabaseSync, sql: string) {
    if (!armed || !isTarget(this)) return exec.call(this, sql);
    if (target !== undefined) assert.strictEqual(this, target);
    target = this;
    if (sql === 'BEGIN IMMEDIATE') {
      exec.call(this, sql); guardBegan = finalizedCommitted; return;
    }
    if (sql === 'SAVEPOINT capacity_preview') {
      assert.equal(evidence.pending, null);
      const { row } = authorityState(this);
      assert.equal(row.status, 'PREPARED'); assert(row.pending);
      evidence.pending = row.pending;
      exec.call(this, sql); preview = true; return;
    }
    if (sql === 'ROLLBACK TO capacity_preview; RELEASE capacity_preview') {
      assert(preview && evidence.pending);
      const staged = authorityState(this, evidence.pending.operationId);
      assert.equal(staged.row.status, 'ACTIVE'); assert.equal(staged.row.pending, null);
      assert.deepEqual(staged.row.head, evidence.pending.newHead);
      assert.deepEqual(staged.receipt?.newHead, evidence.pending.newHead);
      exec.call(this, sql); preview = false; evidence.previewRollbacks++;
      const rolledBack = authorityState(this, evidence.pending.operationId);
      assert.equal(rolledBack.row.status, 'PREPARED'); assert.deepEqual(rolledBack.row.pending, evidence.pending);
      assert.equal(rolledBack.receipt, null); return;
    }
    if (sql !== 'COMMIT') return exec.call(this, sql);
    assert.equal(this.isTransaction, true); assert.equal(preview, false);
    const { row, receipt } = authorityState(this, evidence.pending?.operationId);
    let current: MemoryFlowCommitPhase = 'READ';
    if (evidence.pending !== null) {
      assert.equal(evidence.previewRollbacks, 1);
      if (row.status === 'PREPARED') {
        assert.equal(preparedCommitted, false); assert.deepEqual(row.pending, evidence.pending);
        assert.equal(receipt, null); current = 'PREPARED';
      } else {
        assert.equal(preparedCommitted, true); assert.equal(row.status, 'ACTIVE'); assert.equal(row.pending, null);
        assert.deepEqual(row.head, evidence.pending.newHead); assert.deepEqual(receipt?.newHead, evidence.pending.newHead);
        current = finalizedCommitted ? 'GUARD' : 'FINALIZE';
        assert.equal(guardBegan, finalizedCommitted);
      }
    }
    evidence.phases.push(current);
    const commit = () => {
      exec.call(this, sql); evidence.nativeCommits.push(current);
      if (current === 'PREPARED') preparedCommitted = true;
      if (current === 'FINALIZE') finalizedCommitted = true;
    };
    if (current !== phase) { commit(); return; }
    armed = false;
    if (afterCommit) commit();
    evidence.phaseAtFault = current; evidence.transactionAtFault = this.isTransaction;
    evidence.durableAtFault = readMemoryFlowAuthority(directory, evidence.pending?.operationId);
    evidence.injections++;
    throw new Error(`SYNTHETIC_MEMORY_FLOW_AUTHORITY_${phase}_COMMIT`);
  });
  return { arm() { assert.equal(armed, false); assert.equal(evidence.injections, 0); armed = true; },
    evidence: () => structuredClone(evidence) };
}
