import assert from 'node:assert/strict';
import { test } from 'node:test';
import type { TestContext } from 'node:test';
import { createHash } from 'node:crypto';
import { mkdtempSync, realpathSync, writeFileSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { isAbsolute, join, relative, sep } from 'node:path';
import { fileURLToPath } from 'node:url';
import { spawnSync } from 'node:child_process';
import { DatabaseSync } from 'node:sqlite';
import { MemoryStore } from '../src/store.ts';
import type { ApprovedMemoryBatch, MemoryBatchReceipt, Proposal, RunTicket, SourceRef } from '../src/contracts.ts';
import { AnchoredVault } from '../src/anchored-vault.ts';
import type { AnchoredFault } from '../src/anchored-vault.ts';
import { LocalSqliteAuthority } from '../src/local-sqlite-authority.ts';
import { generateKeySet } from '../src/anchored-codec.ts';
import { inspectMemoryImage, inspectMemoryImageCapacity, migrateMemoryImage, schemaHash,
  fingerprintMemoryDatabase, maintainFanoutImage } from '../src/memory-image.ts';
import type { MemorySchema } from '../src/memory-image.ts';
import { SCHEMA_SQL } from '../src/schema.ts';
import { SCHEMA_V2_SQL } from '../src/schema-v2.ts';

// All text, keys and authority directories below are synthetic. No model/provider is used.
const who = { tenantId: 'synthetic', subjectId: 'subject', personaId: 'batch', relationshipId: 'test' };
const first = 'I keep blue notes.', second = '私は朝に散歩します。';
const source = (eventKey = 'one') => ({ source: 'synthetic-batch', eventKey, evidence: {
  speakerId: 'subject', speakerRole: 'subject' as const, mode: 'self_report' as const,
  selectedText: first + '\n' + second, occurredAt: null,
} });
const proposal = (statement = first): Proposal => ({ kind: 'claim', basis: 'self_report', statement, validFrom: null, validTo: null });
const batch = (): ApprovedMemoryBatch => ({ operation: 'save_new', formationSha256: 'a'.repeat(64), items: [
  { outputIndex: 0, proposal: proposal() }, { outputIndex: 3, proposal: proposal(second) },
] });
const sha = (value: string | Uint8Array) => createHash('sha256').update(value).digest('hex');
const code = (expected: string) => (error: unknown) => {
  assert.equal((error as { code?: string }).code, expected); return true;
};
const repository = realpathSync(fileURLToPath(new URL('..', import.meta.url)));
function retained(t: TestContext, label: string): string {
  const temp = realpathSync(tmpdir()), rel = relative(repository, temp);
  assert(rel !== '' && (isAbsolute(rel) || rel === '..' || rel.startsWith('..' + sep)), 'fixtures must be outside the source tree');
  const root = realpathSync(mkdtempSync(join(temp, 'memory-batch-')));
  writeFileSync(join(root, 'INDEX.json'), JSON.stringify({ version: 1, label, synthetic: true, retain: true,
    parentTmp: temp, childLogs: ['child.stdout.json', 'child.stderr.txt'] }) + '\n');
  t.diagnostic('retained synthetic fixture: ' + root);
  return root; // Deliberately never remove successful OR failed fixtures.
}
function ram(t: TestContext, schemaVersion: MemorySchema = 3) {
  const root = retained(t, 'native RAM schema' + schemaVersion);
  let wall = 100, mono = 0, commits = 0, fault = false, beforeAccess: (() => void) | undefined;
  const s = new MemoryStore(':memory:', { schemaVersion, clock: { wall: () => wall, monotonic: () => mono },
    persist: () => { commits++; }, aroundAccess: body => { const hook = beforeAccess; beforeAccess = undefined; hook?.(); return body(); },
    fanoutFault: point => { if (fault && point === 'before-journal-finalize') throw new Error('SYNTHETIC_FANOUT_FAULT'); } });
  t.after(() => s.close());
  const scope = s.ensureScope(who), accepted = s.acceptEvent(scope, source());
  const ref: SourceRef = { id: accepted.id, revision: accepted.revision }, run = s.beginRun(scope);
  return { root, s, scope, ref, run, commits: () => commits, wall: (n: number) => { wall = n; },
    mono: (n: number) => { mono = n; }, fault: (b: boolean) => { fault = b; }, onAccess: (fn: () => void) => { beforeAccess = fn; } };
}
function inspect<T>(image: Uint8Array, body: (db: DatabaseSync) => T): T {
  const db = new DatabaseSync(':memory:', { enableForeignKeyConstraints: true });
  try { db.deserialize(image); return body(db); } finally { db.close(); }
}
function start(f: ReturnType<typeof ram>, input = batch()) {
  const begun = f.s.beginSelectedMemoryBatch(f.run, f.ref, input), lease = f.s.claimLease(f.run, begun.job.id);
  return { ...begun, lease, input };
}
function single(s: MemoryStore, run: RunTicket, ref: SourceRef, value = proposal()): SourceRef {
  const job = s.beginJob(run, [ref]), lease = s.claimLease(run, job.id);
  s.propose(run, job.id, lease.token, value);
  return { id: s.publish(run, job.id, lease.token).id, revision: 1 };
}

test('one selected slot atomically publishes two native memories and a complete ordered receipt', t => {
  const f = ram(t), a = start(f), before = f.commits();
  const expected = sha(JSON.stringify(['selected-memory-batch-v1',
    [f.run.id, f.run.generation, f.run.consentRevision, f.run.runtimeEpoch, f.run.artifactId], [f.ref.id, f.ref.revision],
    'save_new', 'a'.repeat(64), [[0, 'claim', 'self_report', first, null, null], [3, 'claim', 'self_report', second, null, null]]]));
  assert.equal(a.batchSha256, expected);
  const receipt = f.s.publishApprovedMemoryBatch(f.run, a.job.id, a.lease.token, a.input);
  assert.equal(f.commits(), before + 1, 'one changed transaction/checkpoint, not N single publishes');
  assert.equal(receipt.batchSha256, expected); assert.deepEqual(receipt.results.map(r => r.outputIndex), [0, 3]);
  assert.equal(new Set(receipt.results.map(r => r.ref.id)).size, 2);
  for (const [i, result] of receipt.results.entries()) {
    assert.notEqual(result.ref.id, f.ref.id); assert.equal(result.ref.revision, 1);
    const memory = f.s.read(f.run, result.ref); assert(memory);
    assert.equal(memory.statement, a.input.items[i]!.proposal.statement); assert.deepEqual(memory.sourceRefs, [f.ref]);
  }
  assert.deepEqual(f.s.publishApprovedMemoryBatch(f.run, a.job.id, a.lease.token, a.input), receipt);
  assert.deepEqual(f.s.readSelectedMemoryBatch(f.run, f.ref), receipt); assert.equal(f.commits(), before + 1);
  assert.throws(() => f.s.beginSelectedMemoryBatch(f.run, f.ref, a.input), code('BATCH_ALREADY_PUBLISHED'));
  inspect(f.s.snapshot(), db => {
    const job = db.prepare('SELECT * FROM jobs WHERE id=?').get(a.job.id)!;
    assert.equal(job.draft, null); assert.equal(job.result_id, null); assert.equal(job.batch_count, 2);
    assert.equal(job.batch_sha256, expected); assert.equal(job.status, 'published');
    assert.equal(db.prepare("SELECT count(*) n FROM nodes WHERE type='memory'").get()!.n, 2);
    assert.equal(db.prepare('SELECT count(*) n FROM memory_fts').get()!.n, 2);
    assert.equal(db.prepare('SELECT count(*) n FROM outbox').get()!.n, 2);
    assert.equal(db.prepare('SELECT count(*) n FROM jobs').get()!.n, 1);
  });
  assert.equal(inspectMemoryImage(f.s.snapshot(), 3).schema, 3);
  assert.equal(inspectMemoryImageCapacity(f.s.snapshot(), 3).rows.memory_batch_results, 2);
  assert.throws(() => f.s.projectionBatch(f.run), code('FANOUT_LEGACY_ACK_DISABLED'));
  assert.throws(() => f.s.acknowledgeProjection(f.run, { outboxId: 1, operation: 'remove', ref: f.ref }), code('FANOUT_LEGACY_ACK_DISABLED'));
});

test('complete approval binding rejects changed second fact, malformed batches and history actions without partial writes', t => {
  const f = ram(t), a = start(f), before = sha(f.s.snapshot()), commits = f.commits();
  const changed = { ...a.input, items: a.input.items.map((item, i) => i === 1
    ? { ...item, proposal: proposal('A changed second statement.') } : item) };
  const cases: [unknown, string][] = [
    [changed, 'IDEMPOTENCY_CONFLICT'], [{ ...a.input, formationSha256: 'b'.repeat(64) }, 'IDEMPOTENCY_CONFLICT'],
    [{ ...a.input, items: a.input.items.slice(0, 1) }, 'IDEMPOTENCY_CONFLICT'],
    [{ ...a.input, items: [...a.input.items].reverse() }, 'INVALID_INPUT'],
    [{ ...a.input, items: [a.input.items[0], { outputIndex: 3, proposal: proposal('') }] }, 'INVALID_INPUT'],
    [{ ...a.input, items: [] }, 'INVALID_INPUT'], [{ ...a.input, formationSha256: 'A'.repeat(64) }, 'INVALID_INPUT'],
    [{ ...a.input, formationSha256: 'a'.repeat(64) + '\n' }, 'INVALID_INPUT'],
    [{ ...a.input, items: Array.from({ length: 17 }, (_, outputIndex) => ({ outputIndex, proposal: proposal() })) }, 'INVALID_INPUT'],
    [{ ...a.input, operation: 'correct' }, 'INVALID_INPUT'], [{ ...a.input, targets: [f.ref] }, 'INVALID_INPUT'],
    [{ ...a.input, items: [{ outputIndex: 0, proposal: { ...proposal(), conflicts: [f.ref.id] } }] }, 'INVALID_INPUT'],
    [{ ...a.input, items: [{ outputIndex: 0, proposal: { ...proposal(), validFrom: '2026-11-05' } }] }, 'INVALID_INPUT'],
  ];
  for (const [value, error] of cases) {
    assert.throws(() => f.s.publishApprovedMemoryBatch(f.run, a.job.id, a.lease.token, value as ApprovedMemoryBatch), code(error));
    assert.equal(sha(f.s.snapshot()), before); assert.equal(f.commits(), commits);
  }
  assert.throws(() => f.s.readSelectedMemoryBatch(f.run, f.ref), code('EXTRACTION_IN_PROGRESS'));
  assert.throws(() => f.s.beginSelectedMemoryBatch(f.run, f.ref, batch()), code('EXTRACTION_IN_PROGRESS'));
  assert.equal(f.s.abandonJob(a.job, a.lease.token), true);
  assert.throws(() => f.s.beginSelectedMemoryBatch(f.run, f.ref, batch()), code('EXTRACTION_TERMINATED'));
  assert.throws(() => f.s.readSelectedMemoryBatch(f.run, f.ref), code('EXTRACTION_TERMINATED'));
});

test('sixteen approved output positions remain sixteen separate native results in one commit', t => {
  const f = ram(t), input: ApprovedMemoryBatch = { operation: 'save_new', formationSha256: 'c'.repeat(64),
    items: Array.from({ length: 16 }, (_, outputIndex) => ({ outputIndex, proposal: proposal('Synthetic fact ' + outputIndex) })) };
  const a = start(f, input), before = f.commits();
  const receipt = f.s.publishApprovedMemoryBatch(f.run, a.job.id, a.lease.token, input);
  assert.equal(receipt.results.length, 16); assert.equal(f.commits(), before + 1);
  assert.equal(new Set(receipt.results.map(result => result.ref.id)).size, 16);
  assert.deepEqual(receipt.results.map(result => result.outputIndex), Array.from({ length: 16 }, (_, i) => i));
  assert.equal(inspectMemoryImageCapacity(f.s.snapshot(), 3).rows.memory_batch_results, 16);
});

test('future, expired and individually revoked results retain receipt metadata without reopening body visibility', t => {
  const f = ram(t), input = batch();
  const future: ApprovedMemoryBatch = { ...input, items: input.items.map(item => ({ ...item,
    proposal: { ...item.proposal, validFrom: 200, validTo: 300 } })) };
  const a = start(f, future), receipt = f.s.publishApprovedMemoryBatch(f.run, a.job.id, a.lease.token, future);
  assert(receipt.results.every(result => f.s.read(f.run, result.ref) === null));
  assert.deepEqual(f.s.publishApprovedMemoryBatch(f.run, a.job.id, a.lease.token, future), receipt);
  assert.deepEqual(f.s.readSelectedMemoryBatch(f.run, f.ref), receipt);
  f.wall(200); assert(receipt.results.every(result => f.s.read(f.run, result.ref) !== null));
  f.wall(300); assert(receipt.results.every(result => f.s.read(f.run, result.ref) === null));
  assert.deepEqual(f.s.readSelectedMemoryBatch(f.run, f.ref), receipt);
  assert.deepEqual(f.s.publishApprovedMemoryBatch(f.run, a.job.id, a.lease.token, future), receipt);
  f.s.revoke(f.scope, receipt.results[0]!.ref);
  assert.throws(() => f.s.readSelectedMemoryBatch(f.run, f.ref), code('STALE_RUN'));
  const fresh = f.s.beginRun(f.s.scope(f.scope.id)), read = f.s.readSelectedMemoryBatch(fresh, f.ref); assert(read);
  assert.deepEqual(read.results.map(result => result.ref), receipt.results.map(result => result.ref));
  assert.deepEqual(read.results.map(result => result.currentStatus), ['revoked', 'active']);
  assert(receipt.results.every(result => f.s.read(fresh, result.ref) === null));
  assert.equal(inspectMemoryImage(f.s.snapshot(), 3).schema, 3);
  f.s.revoke(f.scope, f.ref);
  assert.throws(() => f.s.readSelectedMemoryBatch(f.s.beginRun(f.s.scope(f.scope.id)), f.ref), code('STALE_SOURCE'));
  assert.equal(inspectMemoryImage(f.s.snapshot(), 3).schema, 3);
});

test('single and batch APIs share one selected slot and reject mode substitution in every terminal state', async t => {
  for (const state of ['pending', 'published', 'revoked'] as const) await t.test('single ' + state, t => {
    const f = ram(t), begun = f.s.beginSelectedExtraction(f.run, f.ref); assert('job' in begun);
    const lease = f.s.claimLease(f.run, begun.job.id);
    if (state === 'published') { f.s.propose(f.run, begun.job.id, lease.token, proposal()); f.s.publish(f.run, begun.job.id, lease.token); }
    if (state === 'revoked') f.s.abandonJob(begun.job, lease.token);
    const before = sha(f.s.snapshot());
    assert.throws(() => f.s.beginSelectedMemoryBatch(f.run, f.ref, batch()), code('MEMORY_JOB_MODE_MISMATCH'));
    assert.throws(() => f.s.publishApprovedMemoryBatch(f.run, begun.job.id, lease.token, batch()), code('MEMORY_JOB_MODE_MISMATCH'));
    assert.throws(() => f.s.readSelectedMemoryBatch(f.run, f.ref), code('MEMORY_JOB_MODE_MISMATCH'));
    assert.equal(sha(f.s.snapshot()), before);
    if (state === 'published') assert('receipt' in f.s.beginSelectedExtraction(f.run, f.ref));
  });
  for (const state of ['pending', 'published', 'revoked'] as const) await t.test('batch ' + state, t => {
    const f = ram(t), priorEvent = f.s.acceptEvent(f.scope, source('prior'));
    const prior = single(f.s, f.run, { id: priorEvent.id, revision: priorEvent.revision },
      { ...proposal('A prior synthetic inference.'), kind: 'belief', basis: 'inference', validTo: 500 });
    const a = start(f);
    if (state === 'published') f.s.publishApprovedMemoryBatch(f.run, a.job.id, a.lease.token, a.input);
    if (state === 'revoked') f.s.abandonJob(a.job, a.lease.token);
    const before = sha(f.s.snapshot());
    assert.throws(() => f.s.beginSelectedExtraction(f.run, f.ref), code('MEMORY_JOB_MODE_MISMATCH'));
    assert.throws(() => f.s.beginSelectedReinterpretation(f.run, f.ref, prior), code('MEMORY_JOB_MODE_MISMATCH'));
    assert.throws(() => f.s.propose(f.run, a.job.id, a.lease.token, proposal()), code('MEMORY_JOB_MODE_MISMATCH'));
    assert.throws(() => f.s.publish(f.run, a.job.id, a.lease.token), code('MEMORY_JOB_MODE_MISMATCH'));
    assert.equal(sha(f.s.snapshot()), before);
  });
});

test('native source, full Proposal, lease and run fences apply before any batch node is written', async t => {
  await t.test('invalid second provenance rejects begin before occupying the slot', t => {
    const f = ram(t), b = batch(), before = sha(f.s.snapshot());
    const invalid = { ...b, items: [b.items[0]!, { outputIndex: 3, proposal: { ...proposal(second), basis: 'observation' as const } }] };
    assert.throws(() => f.s.beginSelectedMemoryBatch(f.run, f.ref, invalid), code('EVIDENCE_MISMATCH'));
    assert.equal(sha(f.s.snapshot()), before); assert.equal(f.s.readSelectedMemoryBatch(f.run, f.ref), null);
  });
  await t.test('invalidating the second Proposal at the publication time leaves zero results', t => {
    const f = ram(t), b = batch(), input = { ...b, items: [b.items[0]!,
      { outputIndex: 3, proposal: { ...proposal(second), validTo: 200 } }] };
    const a = start(f, input), before = sha(f.s.snapshot()); f.wall(200);
    assert.throws(() => f.s.publishApprovedMemoryBatch(f.run, a.job.id, a.lease.token, input), code('EXPIRED_PROPOSAL'));
    assert.equal(sha(f.s.snapshot()), before);
  });
  await t.test('old lease tokens and stale runs never publish', t => {
    const f = ram(t), a = start(f), before = sha(f.s.snapshot());
    assert.throws(() => f.s.publishApprovedMemoryBatch(f.run, a.job.id, 'wrong-token', a.input), code('LEASE_LOST'));
    assert.throws(() => f.s.publishApprovedMemoryBatch({ ...f.run, runtimeEpoch: f.run.runtimeEpoch + 1 }, a.job.id, a.lease.token, a.input), code('STALE_RUN'));
    f.mono(30_000);
    assert.throws(() => f.s.publishApprovedMemoryBatch(f.run, a.job.id, a.lease.token, a.input), code('LEASE_EXPIRED'));
    assert.equal(sha(f.s.snapshot()), before);
  });
  await t.test('source revision and consent change cannot rebind a consumed pending batch', t => {
    const f = ram(t), a = start(f);
    const next = f.s.reviseEvent(f.scope, f.ref, source().evidence);
    assert.throws(() => f.s.publishApprovedMemoryBatch(f.run, a.job.id, a.lease.token, a.input), code('STALE_RUN'));
    const fresh = f.s.beginRun(f.s.scope(f.scope.id));
    assert.throws(() => f.s.readSelectedMemoryBatch(fresh, f.ref), code('STALE_SOURCE'));
    assert.equal(f.s.readSelectedMemoryBatch(fresh, next), null);
    const b = f.s.beginSelectedMemoryBatch(fresh, next, batch());
    const lease = f.s.claimLease(fresh, b.job.id), consent = f.s.setLearningConsent(fresh, true);
    assert.throws(() => f.s.publishApprovedMemoryBatch(fresh, b.job.id, lease.token, batch()), code('STALE_CONSENT'));
    assert.throws(() => f.s.beginSelectedMemoryBatch(f.s.beginRun(consent), next, batch()), code('EXTRACTION_TERMINATED'));
    assert.equal(inspectMemoryImageCapacity(f.s.snapshot(), 3).rows.memory_batch_results, 0);
  });
});

test('batch capture never invokes accessors and freezes approved text before native callbacks', t => {
  const f = ram(t), b = batch(); let touches = 0;
  const hostile = { ...b, items: [{ outputIndex: 0, proposal: { ...proposal() } }] };
  Object.defineProperty(hostile.items[0]!.proposal, 'statement', { enumerable: true, get() { touches++; return first; } });
  assert.throws(() => f.s.beginSelectedMemoryBatch(f.run, f.ref, hostile), code('INVALID_INPUT'));
  assert.equal(touches, 0);
  const proxy = new Proxy(b, { ownKeys() { touches++; return []; } });
  assert.throws(() => f.s.beginSelectedMemoryBatch(f.run, f.ref, proxy), code('INVALID_INPUT')); assert.equal(touches, 0);
  const mutable = { ...b, items: b.items.map(item => ({ ...item, proposal: { ...item.proposal } })) };
  f.onAccess(() => { mutable.items[1]!.proposal.statement = 'mutated after capture'; });
  const begun = f.s.beginSelectedMemoryBatch(f.run, f.ref, mutable), lease = f.s.claimLease(f.run, begun.job.id);
  mutable.items[1]!.proposal.statement = second;
  f.onAccess(() => { mutable.items[1]!.proposal.statement = 'mutated again'; });
  const receipt = f.s.publishApprovedMemoryBatch(f.run, begun.job.id, lease.token, mutable);
  assert.equal(f.s.read(f.run, receipt.results[1]!.ref)!.statement, second);
  assert.equal(receipt.batchSha256, begun.batchSha256);
});

test('a failure after all batch SQL writes but before COMMIT rolls back nodes, mappings, FTS and fanout', t => {
  const f = ram(t), a = start(f), before = sha(f.s.snapshot()), commits = f.commits();
  f.fault(true);
  assert.throws(() => f.s.publishApprovedMemoryBatch(f.run, a.job.id, a.lease.token, a.input), /SYNTHETIC_FANOUT_FAULT/);
  f.fault(false);
  assert.equal(sha(f.s.snapshot()), before); assert.equal(f.commits(), commits);
  assert.equal(f.s.abandonJob(a.job, a.lease.token), true);
  assert.throws(() => f.s.beginSelectedMemoryBatch(f.run, f.ref, a.input), code('EXTRACTION_TERMINATED'));
});

test('schema3 CHECK rejects NULL half-bindings and image validation checks full ordered native result closure', t => {
  const f = ram(t);
  inspect(f.s.snapshot(), db => {
    const insert = db.prepare(`INSERT INTO jobs(id,scope_id,kind,generation,consent_revision,refs,status,draft,result_id,batch_sha256,batch_count)
      VALUES (?,?,?,0,0,?,'pending',?,?,?,?)`);
    const invalid: [string | null, number | string | null, string, string | null, string | null][] = [
      ['a'.repeat(64), null, 'memory', null, null], [null, 1, 'memory', null, null],
      ['', 1, 'memory', null, null], ['A'.repeat(64), 1, 'memory', null, null],
      ['g'.repeat(64), 1, 'memory', null, null], ['a'.repeat(64), 0, 'memory', null, null],
      ['a'.repeat(64), 17, 'memory', null, null], ['a'.repeat(64), 1.5, 'memory', null, null],
      ['a'.repeat(64), 'not-an-integer', 'memory', null, null], ['a'.repeat(64), 2, 'training', null, null],
      ['a'.repeat(64), 2, 'memory', '{}', null], ['a'.repeat(64), 2, 'memory', null, 'some-result'],
    ];
    for (const [digest, count, kind, draft, result] of invalid)
      assert.throws(() => insert.run('bad', f.scope.id, kind, JSON.stringify([f.ref]), draft, result, digest, count));
    insert.run('old-single', f.scope.id, 'memory', JSON.stringify([f.ref]), '{}', null, null, null);
    insert.run('old-training', f.scope.id, 'training', JSON.stringify([f.ref]), null, null, null, null);
    assert.equal(db.prepare('SELECT count(*) n FROM jobs').get()!.n, 2);
  });
  const a = start(f); f.s.publishApprovedMemoryBatch(f.run, a.job.id, a.lease.token, a.input);
  const good = f.s.snapshot();
  for (const sql of [
    'UPDATE jobs SET batch_count=3 WHERE batch_sha256 IS NOT NULL',
    'UPDATE memory_batch_results SET ordinal=4 WHERE ordinal=1',
    'UPDATE memory_batch_results SET output_index=4 WHERE ordinal=0',
    "UPDATE memory_batch_results SET memory_id=(SELECT id FROM nodes WHERE type='event' LIMIT 1) WHERE ordinal=0",
    'DELETE FROM memory_batch_results WHERE ordinal=1',
    "UPDATE jobs SET status='pending' WHERE batch_sha256 IS NOT NULL",
  ]) inspect(good, db => {
    db.exec(sql); const broken = db.serialize();
    assert.throws(() => inspectMemoryImage(broken, 3), code('MEMORY_BATCH_CORRUPT'));
    assert.throws(() => new MemoryStore(':memory:', { schemaVersion: 3, image: broken }), code('MEMORY_BATCH_CORRUPT'));
  });
  const before = inspect(good, db => fingerprintMemoryDatabase(db, 3));
  inspect(good, db => {
    db.exec('UPDATE memory_batch_results SET output_index=2 WHERE ordinal=0');
    assert.notEqual(fingerprintMemoryDatabase(db, 3), before, 'result mappings participate in the image fingerprint');
  });
});

function anchored(t: TestContext, schemaVersion: MemorySchema = 3, fault?: (point: AnchoredFault) => void) {
  const root = retained(t, 'actual anchored schema' + schemaVersion), keys = generateKeySet();
  const authorityConfig = { directory: join(root, 'authority'), authorityId: 'synthetic-batch-authority', custodyDomain: 'authority-domain' };
  const authority = LocalSqliteAuthority.create(authorityConfig);
  const config = { directory: join(root, 'vault'), vaultId: 'synthetic-batch-vault', identity: 'synthetic-batch',
    storageDomain: 'payload-domain', authority, keys, schemaVersion };
  const vault = AnchoredVault.create(config, 0, { clock: { wall: () => 100, monotonic: () => 0 }, ...(fault ? { fault } : {}) });
  let closed = false;
  const close = () => { if (!closed) { vault.close(); authority.close(); closed = true; } };
  t.after(close);
  const scope = vault.store.ensureScope(who), accepted = vault.store.acceptEvent(scope, source());
  const ref: SourceRef = { id: accepted.id, revision: accepted.revision }, run = vault.store.beginRun(scope);
  return { root, keys, authorityConfig, authority, config, vault, scope, ref, run, close };
}
const coldScript = `
import assert from 'node:assert/strict';
import {realpathSync} from 'node:fs';
import {tmpdir} from 'node:os';
import {DatabaseSync} from 'node:sqlite';
import {LocalSqliteAuthority} from ${JSON.stringify(new URL('../src/local-sqlite-authority.ts', import.meta.url).href)};
import {AnchoredVault} from ${JSON.stringify(new URL('../src/anchored-vault.ts', import.meta.url).href)};
import {inspectMemoryImage} from ${JSON.stringify(new URL('../src/memory-image.ts', import.meta.url).href)};
const chunks=[];for await(const chunk of process.stdin)chunks.push(chunk);
const input=JSON.parse(Buffer.concat(chunks).toString('utf8'));
for(const name of ['TEMP','TMP','TMPDIR'])assert.equal(realpathSync(process.env[name]),realpathSync(input.parentTmp));
assert.equal(realpathSync(tmpdir()),realpathSync(input.parentTmp));assert.notEqual(process.pid,input.parentPid);
const authority=LocalSqliteAuthority.open(input.authority);
const keys={version:2,keyEpoch:input.keys.keyEpoch,storageDEK:Buffer.from(input.keys.storageDEK,'base64'),ingressKey:Buffer.from(input.keys.ingressKey,'base64')};
const vault=AnchoredVault.open({...input.config,authority,keys},0,{clock:{wall:()=>100,monotonic:()=>0}});
try{
  const store=vault.store,scope=store.scope(input.scopeId),run=store.beginRun(scope);
  assert.notEqual(run.runtimeEpoch,input.originalRun.runtimeEpoch);
  let receipt=null;
  if(input.mode==='pending'){
    assert.throws(()=>store.beginSelectedMemoryBatch(run,input.ref,input.batch),/EXTRACTION_IN_PROGRESS/);
    assert.throws(()=>store.readSelectedMemoryBatch(run,input.ref),/EXTRACTION_IN_PROGRESS/);
    // Even explicitly reclaiming the ORIGINAL lease cannot rebind its old approval to this new run.
    const lease=store.claimLease(run,input.jobId);
    assert.throws(()=>store.publishApprovedMemoryBatch(input.originalRun,input.jobId,lease.token,input.batch),/STALE_RUN/);
    assert.throws(()=>store.publishApprovedMemoryBatch(run,input.jobId,lease.token,input.batch),/IDEMPOTENCY_CONFLICT/);
  }else{
    receipt=store.readSelectedMemoryBatch(run,input.ref);assert(receipt);assert.equal(receipt.results.length,2);
    assert.deepEqual(store.readSelectedMemoryBatch(run,input.ref),receipt);
    assert.throws(()=>store.beginSelectedMemoryBatch(run,input.ref,input.batch),/BATCH_ALREADY_PUBLISHED/);
    for(const [i,result] of receipt.results.entries()){
      const memory=store.read(run,result.ref);assert(memory);
      assert.equal(memory.statement,input.batch.items[i].proposal.statement);assert.deepEqual(memory.sourceRefs,[input.ref]);
    }
    if(input.mode==='revoke'){
      store.revoke(run,input.ref);const fresh=store.beginRun(store.scope(scope.id));
      for(const result of receipt.results)assert.equal(store.read(fresh,result.ref),null);
      assert.throws(()=>store.readSelectedMemoryBatch(fresh,input.ref),/STALE_SOURCE/);
    }
  }
  const image=store.snapshot();assert.equal(inspectMemoryImage(image,3).schema,3);
  const db=new DatabaseSync(':memory:');let rows,jobs,nodes;
  try{db.deserialize(image);rows=db.prepare('SELECT * FROM memory_batch_results ORDER BY ordinal').all();
    jobs=db.prepare('SELECT id,status,draft,result_id,batch_sha256,batch_count FROM jobs').all();
    nodes=db.prepare("SELECT id,revision,status,body FROM nodes WHERE type='memory' ORDER BY id").all();
    assert.equal(jobs.length,1);assert.equal(jobs[0].draft,null);assert.equal(jobs[0].result_id,null);
    assert.equal(rows.length,input.mode==='pending'?0:2);assert.equal(nodes.length,rows.length);
    if(input.mode==='revoke')assert(nodes.every(n=>n.status==='revoked'&&n.body===null));
    if(receipt)assert.deepEqual(rows.map(r=>({outputIndex:r.output_index,ref:{id:r.memory_id,revision:r.memory_revision}})),
      receipt.results.map(({outputIndex,ref})=>({outputIndex,ref})));
  }finally{db.close();}
  console.log(JSON.stringify({pid:process.pid,tmp:realpathSync(tmpdir()),receipt,rows:rows.length,jobStatus:jobs[0].status}));
}finally{vault.close();authority.close();}
`;
function cold(f: ReturnType<typeof anchored>, mode: 'read' | 'revoke' | 'pending', jobId: string, input = batch()): {
  pid: number; tmp: string; receipt: MemoryBatchReceipt | null; rows: number; jobStatus: string;
} {
  const wire = { mode, jobId, batch: input, ref: f.ref, scopeId: f.scope.id, originalRun: f.run,
    parentTmp: realpathSync(tmpdir()), parentPid: process.pid, authority: f.authorityConfig,
    config: { directory: f.config.directory, vaultId: f.config.vaultId, identity: f.config.identity,
      storageDomain: f.config.storageDomain, schemaVersion: f.config.schemaVersion },
    keys: { keyEpoch: f.keys.keyEpoch, storageDEK: Buffer.from(f.keys.storageDEK).toString('base64'), ingressKey: Buffer.from(f.keys.ingressKey).toString('base64') } };
  f.close(); // Release the real writer and authority before starting an independent Node process.
  const child = spawnSync(process.execPath, ['--input-type=module', '-e', coldScript], { cwd: repository,
    input: JSON.stringify(wire), encoding: 'utf8', timeout: 30_000, windowsHide: true,
    env: { ...process.env, TEMP: process.env.TEMP ?? tmpdir(), TMP: process.env.TMP ?? tmpdir(), TMPDIR: process.env.TMPDIR ?? tmpdir() } });
  writeFileSync(join(f.root, 'child.stdout.json'), child.stdout ?? '');
  writeFileSync(join(f.root, 'child.stderr.txt'), child.stderr ?? '');
  assert.equal(child.error, undefined); assert.equal(child.signal, null); assert.equal(child.status, 0, child.stderr);
  const result = JSON.parse(child.stdout) as { pid: number; tmp: string; receipt: MemoryBatchReceipt | null; rows: number; jobStatus: string };
  assert.notEqual(result.pid, process.pid); assert.equal(realpathSync(result.tmp), realpathSync(tmpdir()));
  return result;
}

test('actual cold Node reads the same two-fact Store batch and original source revocation propagates', t => {
  const f = anchored(t), input = batch(), begun = f.vault.store.beginSelectedMemoryBatch(f.run, f.ref, input);
  const lease = f.vault.store.claimLease(f.run, begun.job.id);
  const receipt = f.vault.store.publishApprovedMemoryBatch(f.run, begun.job.id, lease.token, input);
  const result = cold(f, 'revoke', begun.job.id, input);
  assert.deepEqual(result.receipt, receipt); assert.equal(result.jobStatus, 'revoked'); assert.equal(result.rows, 2);
});

test('actual cold Node cannot resume or rebind a consumed pending batch to its new run', t => {
  const f = anchored(t), input = batch(), begun = f.vault.store.beginSelectedMemoryBatch(f.run, f.ref, input);
  f.vault.store.claimLease(f.run, begun.job.id);
  const result = cold(f, 'pending', begun.job.id, input);
  assert.equal(result.receipt, null); assert.equal(result.rows, 0); assert.equal(result.jobStatus, 'pending');
});

test('post-COMMIT batch faults remain UNKNOWN until original authority reconciliation and cold read', async t => {
  for (const point of ['record-published', 'finalized'] as const) await t.test(point, t => {
    let armed = false;
    const f = anchored(t, 3, p => { if (armed && p === point) throw new Error('SYNTHETIC_AFTER_COMMIT'); });
    const input = batch(), begun = f.vault.store.beginSelectedMemoryBatch(f.run, f.ref, input);
    const lease = f.vault.store.claimLease(f.run, begun.job.id), before = f.vault.head;
    let delivered: MemoryBatchReceipt | undefined; armed = true;
    assert.throws(() => { delivered = f.vault.store.publishApprovedMemoryBatch(f.run, begun.job.id, lease.token, input); }, /ANCHOR_WRITE_FAILED/);
    assert.equal(delivered, undefined); // UNKNOWN to the caller, not proof of zero effects.
    assert.throws(() => f.vault.store.readSelectedMemoryBatch(f.run, f.ref), /UNAVAILABLE/);
    f.vault.close();
    const row = f.authority.inspect(f.config.vaultId)!;
    if (point === 'record-published') {
      assert.equal(row.status, 'PREPARED'); assert(row.pending);
      const receipt = AnchoredVault.reconcile({ authority: f.authority, vaultId: f.config.vaultId,
        operationId: row.pending.operationId, keys: f.keys, maxCalls: 0 });
      assert.equal(receipt.newHead.sequence, before.sequence + 1);
    } else { assert.equal(row.status, 'ACTIVE'); assert.equal(row.head!.sequence, before.sequence + 1); }
    // No business publish/model replay: the child's real Store read is the first delivered batch receipt.
    const result = cold(f, 'read', begun.job.id, input); assert(result.receipt);
    assert.equal(result.receipt.batchSha256, begun.batchSha256); assert.equal(result.rows, 2); assert.equal(result.jobStatus, 'published');
  });
});

test('explicit schema1-to-2 and schema2-to-3 copies preserve legacy rows, fanout and source bytes', t => {
  assert.equal(schemaHash(1), sha(SCHEMA_SQL)); assert.equal(schemaHash(2), sha(SCHEMA_V2_SQL));
  const f = ram(t, 1), old = f.s.beginSelectedExtraction(f.run, f.ref); assert('job' in old);
  const lease = f.s.claimLease(f.run, old.job.id); f.s.propose(f.run, old.job.id, lease.token, proposal());
  const receipt = f.s.publish(f.run, old.job.id, lease.token), one = f.s.snapshot(), oneSha = sha(one);
  assert.equal(MemoryStore.validateImage(one).schema, 1);
  assert.throws(() => f.s.beginSelectedMemoryBatch(f.run, f.ref, batch()), code('MEMORY_BATCH_SCHEMA_REQUIRED'));
  assert.throws(() => migrateMemoryImage(one, 1, 3), code('UNSUPPORTED_MIGRATION'));
  const two = migrateMemoryImage(one, 1, 2, 100), twoSha = sha(two), three = migrateMemoryImage(two, 2, 3, 100);
  assert.equal(sha(one), oneSha); assert.equal(sha(two), twoSha);
  assert.equal(inspectMemoryImage(two, 2).schema, 2); assert.equal(inspectMemoryImage(three, 3).schema, 3);
  for (const table of ['scopes', 'nodes', 'dependencies', 'ingress', 'outbox', 'fanout_state', 'fanout_batches', 'fanout_items'])
    assert.deepEqual(inspect(two, db => db.prepare(`SELECT * FROM ${table} ORDER BY 1`).all()),
      inspect(three, db => db.prepare(`SELECT * FROM ${table} ORDER BY 1`).all()));
  assert.equal('memory_batch_results' in inspectMemoryImageCapacity(two, 2).rows, false);
  assert.equal(inspectMemoryImageCapacity(three, 3).rows.memory_batch_results, 0);
  assert.throws(() => new MemoryStore(':memory:', { image: two, schemaVersion: 3 }), code('UNSUPPORTED_SCHEMA'));
  const reopened = new MemoryStore(':memory:', { image: three, schemaVersion: 3, clock: { wall: () => 100, monotonic: () => 0 } });
  t.after(() => reopened.close());
  const run = reopened.beginRun(reopened.scope(f.scope.id));
  assert.deepEqual(reopened.beginSelectedExtraction(run, f.ref), { receipt });
  assert.throws(() => reopened.beginSelectedMemoryBatch(run, f.ref, batch()), code('MEMORY_JOB_MODE_MISMATCH'));
  assert(reopened.read(run, { id: receipt.id, revision: 1 }));
  for (const [image, schema] of [[two, 2], [three, 3]] as const) {
    const maintained = maintainFanoutImage(image, 1, [], 100);
    assert.equal(inspectMemoryImage(maintained.image, schema).schema, schema);
  }
});

test('anchored schema2-to-3 exact-head cutover fences the old owner and retains schema3 through maintenance', t => {
  const f = anchored(t, 2), backup = join(f.root, 'backup'), target = join(f.root, 'schema3');
  const oldRef = single(f.vault.store, f.run, f.ref);
  f.vault.exportBackup(backup);
  const request = { backupDirectory: backup, targetDirectory: target, storageDomain: f.config.storageDomain,
    authority: f.authority, keys: f.keys, maxCalls: 0, operationId: 'synthetic-2-to-3', targetSchema: 3 as const };
  const migrated = AnchoredVault.migrateBackup(request);
  assert.equal(migrated.oldHead!.schemaVersion, 2); assert.equal(migrated.newHead.schemaVersion, 3);
  assert.deepEqual(AnchoredVault.migrateBackup(request), migrated);
  assert.throws(() => f.vault.store.snapshot(), /ANCHOR_FENCED/);
  assert.throws(() => AnchoredVault.migrateBackup({ ...request, targetDirectory: join(f.root, 'stale'), operationId: 'stale-head' }), /ANCHOR_FENCED/);
  const config = { ...f.config, directory: target, schemaVersion: 3 as const };
  const next = AnchoredVault.open(config, 0, { clock: { wall: () => 100, monotonic: () => 0 } }); t.after(() => next.close());
  const scope = next.store.scope(f.scope.id), run = next.store.beginRun(scope);
  assert(next.store.read(run, oldRef));
  const event = next.store.acceptEvent(run, source('new-batch')), ref = { id: event.id, revision: event.revision };
  const begun = next.store.beginSelectedMemoryBatch(run, ref, batch()), lease = next.store.claimLease(run, begun.job.id);
  const receipt = next.store.publishApprovedMemoryBatch(run, begun.job.id, lease.token, batch());
  const maintained = AnchoredVault.maintainFanout({ authority: f.authority, vaultId: f.config.vaultId, keys: f.keys,
    maxCalls: 0, targetDirectory: join(f.root, 'maintained'), storageDomain: f.config.storageDomain,
    operationId: 'synthetic-maintain-3', retainBatches: 1, resetConsumerIds: [] });
  assert.equal(maintained.oldHead!.schemaVersion, 3); assert.equal(maintained.newHead.schemaVersion, 3);
  assert.throws(() => next.store.readSelectedMemoryBatch(run, ref), /ANCHOR_FENCED/);
  const final = AnchoredVault.open({ ...config, directory: maintained.newHead.directory }, 0,
    { clock: { wall: () => 100, monotonic: () => 0 } }); t.after(() => final.close());
  assert.deepEqual(final.store.readSelectedMemoryBatch(final.store.beginRun(final.store.scope(scope.id)), ref), receipt);
});
