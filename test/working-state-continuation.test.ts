import assert from 'node:assert/strict';
import { test } from 'node:test';
import type { TestContext } from 'node:test';
import { DatabaseSync } from 'node:sqlite';
import type { SQLInputValue } from 'node:sqlite';
import { mkdtempSync, realpathSync, readdirSync, readFileSync, rmSync, existsSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { basename, dirname, join, resolve } from 'node:path';
import { MemoryStore } from '../src/store.ts';
import type { AccessGuard } from '../src/store.ts';
import { AnchoredVault } from '../src/anchored-vault.ts';
import { LocalSqliteAuthority } from '../src/local-sqlite-authority.ts';
import { generateKeySet } from '../src/anchored-codec.ts';
import { retainWorkingStateContinuation, inspectWorkingStateContinuation, clearWorkingStateContinuation } from '../src/working-state-continuation.ts';
import type { WorkingStateContinuationGrant } from '../src/working-state-continuation.ts';
import type { WorkingStateSlots } from '../src/private-working-state.ts';
import { createPrivateWorkingStateForRun } from '../src/private-working-state.ts';
import { claim, code, identity, publish } from './retrieval-fixtures.ts';
import type { Evidence, SourceRef } from '../src/contracts.ts';

const KEY = 'working-state-continuation:v1';
const who = { ...identity, tenantId: 'synthetic-continuation' };
const slots = (patch: Partial<WorkingStateSlots> = {}): WorkingStateSlots =>
  ({ goal: null, adoptedConclusion: null, openQuestion: null, nextStep: null, ...patch });
const evidence: Evidence = { speakerId: who.subjectId, speakerRole: 'subject', mode: 'self_report',
  selectedText: 'SYNTHETIC_CONTINUATION_BODY', occurredAt: null };
function cell(image: Uint8Array): string | null {
  const db = new DatabaseSync(':memory:');
  try { db.deserialize(image); return db.prepare('SELECT value FROM meta WHERE key=?').get(KEY)?.value as string ?? null; }
  finally { db.close(); }
}
function fixture(t: TestContext, schemaVersion: 1 | 2 = 1) {
  let wall = 100_000, persisted = 0, fault: Error | null = null;
  let guard: AccessGuard | null = null, clockHook: (() => void) | null = null;
  let confirmed: Uint8Array | null = null;
  const store = new MemoryStore(':memory:', { schemaVersion,
    clock: { wall: () => { const hook = clockHook; clockHook = null; hook?.(); return wall; }, monotonic: () => 0 },
    aroundAccess: operation => { const hook = guard; guard = null; return hook ? hook(operation) : operation(); },
    persist: image => { if (fault) throw fault; confirmed = image.slice(); persisted++; },
  });
  t.after(() => { guard = null; clockHook = null; store.close(); });
  const scope = store.ensureScope(who);
  const event = (key: string) => store.acceptEvent(scope, { source: 'synthetic-continuation', eventKey: key, evidence });
  const root = event('root'), a = publish(store, scope, [root]), b = publish(store, scope, [root], { ...claim, statement: 'SYNTHETIC other' });
  const run = () => store.beginRun(store.scope(scope.id));
  const context = () => ({ run: run(), identity: who, grantedRefs: [a, b] });
  return { store, scope, root, a, b, event, run, context, persisted: () => persisted,
    setWall: (next: number) => { wall = next; }, guard: (next: AccessGuard) => { guard = next; },
    onClock: (next: () => void) => { clockHook = next; }, failPersist: (next: Error) => { fault = next; },
    confirmed: () => confirmed!.slice() };
}

for (const schema of [1, 2] as const) test(`schema ${schema} retains one closed cell, leaves absence alone and revalidates UNCHANGED`, t => {
  const f = fixture(t, schema), context = f.context(), chosen = slots({ goal: f.a, nextStep: f.b });
  const before = f.persisted();
  assert.deepEqual(f.store.inspectWorkingStateContinuation(context), { status: 'ABSENT', asOf: 100_000 });
  assert.equal(cell(f.store.snapshot()), null); assert.equal(f.persisted(), before);
  assert.equal(f.store.retainWorkingStateContinuation({ ...context, slots: chosen }).status, 'RETAINED');
  const saved = cell(f.store.snapshot())!, record = JSON.parse(saved), writes = f.persisted();
  assert.ok(Buffer.byteLength(saved) <= 8192);
  assert.deepEqual(Object.keys(record).sort(), ['scope', 'slots', 'version']);
  assert.deepEqual(Object.keys(record.scope).sort(), ['consentRevision', 'generation', 'id', 'personaId', 'relationshipId', 'subjectId', 'tenantId']);
  assert.doesNotMatch(saved, /runtimeEpoch|artifactId|contextGrant|grantedRefs|SYNTHETIC|statement|query|handle|session|action/);
  assert.equal(f.store.retainWorkingStateContinuation({ ...context, slots: chosen }).status, 'UNCHANGED');
  assert.equal(f.persisted(), writes);
  const report = f.store.inspectWorkingStateContinuation(context);
  assert.equal(report.status, 'RESELECTABLE');
  if (report.status === 'RESELECTABLE') { assert.deepEqual(report.slots, chosen); assert.ok(Object.isFrozen(report.slots.goal)); }
  f.store.revoke(f.scope, f.root);
  assert.throws(() => f.store.retainWorkingStateContinuation({ ...context, slots: chosen }), code('STALE_RUN'));
  assert.equal(cell(f.store.snapshot()), saved);
});

test('a missing fresh grant yields only role reasons and never reads stored source bodies', t => {
  const f = fixture(t), chosen = slots({ goal: f.a, nextStep: f.b });
  f.store.retainWorkingStateContinuation({ ...f.context(), slots: chosen });
  const context = { ...f.context(), grantedRefs: [f.a] }, prepare = DatabaseSync.prototype.prepare;
  try {
    DatabaseSync.prototype.prepare = function (sql) {
      assert.ok(!/SELECT (?:body|\*) FROM nodes/.test(sql)); return prepare.call(this, sql);
    };
    const report = f.store.inspectWorkingStateContinuation(context);
    assert.deepEqual(report, { status: 'NEEDS_RESELECT', asOf: 100_000, roles: [{ role: 'nextStep', reason: 'NOT_GRANTED' }] });
    assert.doesNotMatch(JSON.stringify(report), new RegExp(`${f.a.id}|${f.b.id}|slots|revision`));
  } finally { DatabaseSync.prototype.prepare = prepare; }
});

for (const change of ['ttl', 'correction', 'withdrawal'] as const) test(`${change} requires a new choice without returning a partial role set`, t => {
  const f = fixture(t), expiring = publish(f.store, f.scope, [f.root], { ...claim, validTo: 100_010 });
  const child = publish(f.store, f.scope, [expiring]);
  f.store.retainWorkingStateContinuation({ ...f.context(), grantedRefs: [f.b, child], slots: slots({ goal: f.b, nextStep: child }) });
  if (change === 'ttl') f.setWall(100_010);
  if (change === 'correction') f.store.reviseEvent(f.scope, f.root, { ...evidence, selectedText: 'SYNTHETIC correction' });
  if (change === 'withdrawal') f.store.revoke(f.scope, f.root);
  const report = f.store.inspectWorkingStateContinuation({ ...f.context(), grantedRefs: [f.b, child] });
  assert.equal(report.status, 'NEEDS_RESELECT'); assert.ok(!('slots' in report));
  assert.doesNotMatch(JSON.stringify(report), new RegExp(`${f.b.id}|${child.id}|revision`));
  assert.equal(f.store.clearWorkingStateContinuation({ run: f.run(), identity: who }).status, 'CLEARED');
});

test('scope identity, consent and generation changes refuse the whole retained authority', t => {
  const f = fixture(t); f.store.retainWorkingStateContinuation({ ...f.context(), slots: slots({ goal: f.a }) });
  assert.deepEqual(f.store.inspectWorkingStateContinuation({ ...f.context(), identity: { ...who, personaId: 'wrong' } }),
    { status: 'REFUSED', asOf: 100_000, reason: 'IDENTITY_MISMATCH' });
  f.store.setLearningConsent(f.scope, true);
  assert.deepEqual(f.store.inspectWorkingStateContinuation(f.context()),
    { status: 'REFUSED', asOf: 100_000, reason: 'RETAINED_AUTHORITY_CHANGED' });
  f.store.purge(f.store.scope(f.scope.id));
  assert.equal(f.store.inspectWorkingStateContinuation(f.context()).status, 'REFUSED');
  assert.equal(f.store.clearWorkingStateContinuation({ run: f.run(), identity: who }).status, 'CLEARED');
});

test('the vault-wide cell cannot be overwritten or cleared by another scope', t => {
  const f = fixture(t); f.store.retainWorkingStateContinuation({ ...f.context(), slots: slots({ goal: f.a }) });
  const second = { ...who, personaId: 'synthetic-second' }, scope = f.store.ensureScope(second);
  const event = f.store.acceptEvent(scope, { source: 'synthetic', eventKey: 'second', evidence });
  const ref = publish(f.store, scope, [event]), context = { run: f.store.beginRun(scope), identity: second, grantedRefs: [ref] };
  assert.throws(() => f.store.retainWorkingStateContinuation({ ...context, slots: slots({ goal: ref }) }), code('CONTINUATION_SCOPE_MISMATCH'));
  assert.throws(() => f.store.clearWorkingStateContinuation({ run: context.run, identity: second }), code('CONTINUATION_SCOPE_MISMATCH'));
  assert.equal(f.store.inspectWorkingStateContinuation(context).status, 'REFUSED');
  f.store.clearWorkingStateContinuation({ run: f.run(), identity: who });
  assert.equal(f.store.retainWorkingStateContinuation({ ...context, slots: slots({ goal: ref }) }).status, 'RETAINED');
});

test('closed inputs cannot persist arbitrary text, permission, a handle, empty roles or getters', t => {
  const f = fixture(t), context = f.context(); let getterCalls = 0;
  assert.throws(() => f.store.retainWorkingStateContinuation({ ...context, slots: slots() }), code('CONTINUATION_EMPTY'));
  for (const chosen of [{ ...slots({ goal: f.a }), body: 'synthetic body' },
    slots({ goal: { ...f.a, permission: true } as SourceRef }),
    slots({ goal: { get id() { getterCalls++; return f.a.id; }, revision: 1 } }),
    slots({ goal: { version: 1 } as unknown as SourceRef })])
    assert.throws(() => f.store.retainWorkingStateContinuation({ ...context, slots: chosen }), code('INVALID_INPUT'));
  assert.throws(() => f.store.retainWorkingStateContinuation({ ...context, grantedRefs: [], slots: slots({ goal: f.a }) }), code('CONTINUATION_NOT_GRANTED'));
  assert.equal(getterCalls, 0); assert.equal(cell(f.store.snapshot()), null);
});

for (const encoded of ['{"version":2}', '{bad json', ' '.repeat(8193), '{"version":1,"version":1}'])
test(`malformed or unknown cell (${encoded.length} bytes) survives boot, inspect, retain and clear`, t => {
  const f = fixture(t), db = new DatabaseSync(':memory:'); let image: Uint8Array;
  try { db.deserialize(f.store.snapshot()); db.prepare('INSERT INTO meta VALUES (?,?)').run(KEY, encoded); image = db.serialize(); }
  finally { db.close(); }
  const restored = new MemoryStore(':memory:', { image, clock: { wall: () => 100_000, monotonic: () => 0 } });
  t.after(() => restored.close()); const run = restored.beginRun(restored.scope(f.scope.id));
  assert.deepEqual(restored.inspectWorkingStateContinuation({ run, identity: who, grantedRefs: [f.a] }),
    { status: 'REFUSED', asOf: 100_000, reason: 'INVALID_RECORD' });
  assert.throws(() => restored.retainWorkingStateContinuation({ run, identity: who, grantedRefs: [f.a], slots: slots({ goal: f.a }) }), code('CONTINUATION_RECORD_INVALID'));
  assert.throws(() => restored.clearWorkingStateContinuation({ run, identity: who }), code('CONTINUATION_RECORD_INVALID'));
  assert.equal(cell(restored.snapshot()), encoded);
});

test('clear checks active-run artifact ancestors and TTL using metadata, not source bodies', t => {
  const f = fixture(t), scope = f.store.setLearningConsent(f.scope, true);
  const expiring = publish(f.store, scope, [f.root], { ...claim, validTo: 100_010 });
  const job = f.store.beginJob(scope, [expiring], 'training'), lease = f.store.claimLease(scope, job.id);
  const artifact = f.store.registerArtifact(scope, job.id, lease.token, { sha256: 'b'.repeat(64), implementation: 'synthetic-only' });
  const run = f.store.activateArtifact(scope, artifact.id), context = { run, identity: who, grantedRefs: [f.a] };
  f.store.retainWorkingStateContinuation({ ...context, slots: slots({ goal: f.a }) });
  const prepare = DatabaseSync.prototype.prepare;
  try {
    DatabaseSync.prototype.prepare = function (sql) {
      assert.ok(!/SELECT (?:body|\*) FROM nodes/.test(sql)); return prepare.call(this, sql);
    };
    assert.equal(f.store.clearWorkingStateContinuation({ run, identity: who }).status, 'CLEARED');
  } finally { DatabaseSync.prototype.prepare = prepare; }
  f.store.retainWorkingStateContinuation({ ...context, slots: slots({ goal: f.a }) }); f.setWall(100_010);
  assert.throws(() => f.store.validateRun(run), code('STALE_SOURCE'));
  assert.throws(() => f.store.clearWorkingStateContinuation({ run, identity: who }), code('STALE_SOURCE'));
  assert.deepEqual(f.store.inspectWorkingStateContinuation(context), { status: 'REFUSED', asOf: 100_010, reason: 'RUN_UNAVAILABLE' });
});

test('retain never materializes artifact-only source bodies', t => {
  const f = fixture(t), scope = f.store.setLearningConsent(f.scope, true), marker = 'SYNTHETIC_RETAIN_ARTIFACT_ONLY_B';
  const bRoot = f.store.acceptEvent(scope, { source: 'synthetic-artifact-b', eventKey: 'separate-b', evidence: { ...evidence, selectedText: marker } });
  const b = publish(f.store, scope, [bRoot], { ...claim, statement: marker, validTo: 100_010 });
  const job = f.store.beginJob(scope, [b], 'training'), lease = f.store.claimLease(scope, job.id);
  const artifact = f.store.registerArtifact(scope, job.id, lease.token, { sha256: 'd'.repeat(64), implementation: 'synthetic-only' });
  const run = f.store.activateArtifact(scope, artifact.id), input = { run, identity: who, grantedRefs: [f.a], slots: slots({ goal: f.a }) };
  const prepare = DatabaseSync.prototype.prepare; let bodyRows = 0;
  const observe = (row: unknown) => {
    if (row !== null && typeof row === 'object' && typeof (row as { body?: unknown }).body === 'string'
      && ((row as { body: string }).body).includes(marker)) bodyRows++;
  };
  t.diagnostic(`BODY_OBSERVER_ROOT ${JSON.stringify({ tmpdir: tmpdir(), requested: process.env.GALATEA_SYNTHETIC_TEST_ROOT ?? null })}`);
  try {
    DatabaseSync.prototype.prepare = function (sql) {
      const statement = prepare.call(this, sql), get = statement.get.bind(statement), all = statement.all.bind(statement), iterate = statement.iterate.bind(statement);
      statement.get = ((...parameters: SQLInputValue[]) => { const row = get(...parameters); observe(row); return row; }) as typeof statement.get;
      statement.all = ((...parameters: SQLInputValue[]) => { const rows = all(...parameters); rows.forEach(observe); return rows; }) as typeof statement.all;
      statement.iterate = (function* (...parameters: SQLInputValue[]) { for (const row of iterate(...parameters)) { observe(row); yield row; } }) as typeof statement.iterate;
      return statement;
    };
    assert.equal(f.store.read(scope, b)?.statement, marker);
    const positiveControl = bodyRows; assert.ok(positiveControl > 0); bodyRows = 0;
    assert.equal(f.store.retainWorkingStateContinuation(input).status, 'RETAINED');
    t.diagnostic(`BODY_OBSERVER_RETAIN ${JSON.stringify({ positiveControl, limitedOperation: bodyRows })}`);
    assert.equal(bodyRows, 0, 'artifact-only B body escaped its metadata run check');
    f.setWall(100_010); bodyRows = 0;
    assert.throws(() => f.store.retainWorkingStateContinuation(input), code('STALE_SOURCE'));
    t.diagnostic(`BODY_OBSERVER_RETAIN_TTL ${bodyRows}`); assert.equal(bodyRows, 0);
    f.store.revoke(scope, bRoot); bodyRows = 0;
    assert.throws(() => f.store.retainWorkingStateContinuation(input), code('STALE_RUN'));
    t.diagnostic(`BODY_OBSERVER_RETAIN_REVOKED ${bodyRows}`); assert.equal(bodyRows, 0);
  } finally { DatabaseSync.prototype.prepare = prepare; }
});

test('failed persistence never acknowledges a replacement and preserves the prior confirmed image', t => {
  const f = fixture(t), context = f.context();
  f.store.retainWorkingStateContinuation({ ...context, slots: slots({ goal: f.a }) });
  const before = f.confirmed(), failure = new Error('synthetic persistence failure'); f.failPersist(failure);
  assert.throws(() => f.store.retainWorkingStateContinuation({ ...context, slots: slots({ nextStep: f.b }) }), error => error === failure);
  assert.deepEqual(f.confirmed(), before);
  assert.throws(() => f.store.inspectWorkingStateContinuation(context), code('DURABLE_UNAVAILABLE'));
  assert.deepEqual(JSON.parse(cell(before)!).slots, slots({ goal: f.a }));
});

for (const operation of ['retain', 'inspect', 'clear'] as const) for (const tail of ['replace', 'rollback', 'clock-reentry'] as const)
test(`${operation} does not acknowledge a ${tail} after its native result`, t => {
  const f = fixture(t), context = f.context(), input = { ...context, slots: slots({ goal: f.a }) };
  f.store.retainWorkingStateContinuation(input);
  const invoke = () => operation === 'retain' ? f.store.retainWorkingStateContinuation(input)
    : operation === 'inspect' ? f.store.inspectWorkingStateContinuation(context)
      : f.store.clearWorkingStateContinuation({ run: context.run, identity: who });
  f.guard(<T>(native: () => T): T => {
    const result = native();
    if (tail === 'replace') return { status: 'RESELECTABLE', slots: input.slots, asOf: 100_000 } as T;
    if (tail === 'rollback') f.setWall(99_999);
    if (tail === 'clock-reentry') f.onClock(() => f.store.scope(f.scope.id));
    return result;
  });
  assert.throws(invoke, code(tail === 'rollback' ? 'CONTINUATION_CLOCK_ROLLBACK' : 'CONTINUATION_UNCONFIRMED'));
});

test('public module persists through the existing encrypted vault and cold inspection never selects', t => {
  const prefix = 'companion-working-state-continuation-author-', temp = realpathSync(tmpdir());
  const root = mkdtempSync(join(temp, prefix)); t.diagnostic(`TEMP_CREATED ${root}`);
  let authority: LocalSqliteAuthority | null = null, vault: AnchoredVault | null = null, passed = false;
  const keys = generateKeySet();
  try {
    authority = LocalSqliteAuthority.create({ directory: join(root, 'authority'), authorityId: 'synthetic-authority', custodyDomain: 'synthetic-custody' });
    const config = { directory: join(root, 'vault'), vaultId: 'synthetic-vault', identity: 'synthetic-instance', storageDomain: 'synthetic-storage', authority, keys };
    const options = { clock: { wall: () => 100_000, monotonic: () => 0 } };
    vault = AnchoredVault.create(config, 2, options);
    const scope = vault.store.ensureScope(who), event = vault.store.acceptEvent(scope, { source: 'synthetic', eventKey: 'one', evidence });
    const ref = publish(vault.store, scope, [event]), oldRun = vault.store.beginRun(scope);
    const contextGrant: WorkingStateContinuationGrant = { purpose: 'PUBLISHED_MEMORY_FOR_EXPLICIT_LIVE_CHOICE', refs: [ref], read: true, choiceUse: true };
    const chosen = slots({ goal: ref, openQuestion: ref });
    assert.equal(retainWorkingStateContinuation({ vault, run: oldRun, identity: who, contextGrant, slots: chosen }).status, 'RETAINED');
    assert.throws(() => inspectWorkingStateContinuation({ vault: vault!, run: oldRun, identity: who,
      contextGrant: { ...contextGrant, disclosure: 'BOUND_ROUTE' } as WorkingStateContinuationGrant }), code('INVALID_INPUT'));
    vault.close(); vault = null;
    for (const file of readdirSync(config.directory))
      assert.equal(readFileSync(join(config.directory, file)).includes(Buffer.from(evidence.selectedText)), false);
    vault = AnchoredVault.open(config, 2, options);
    assert.equal(inspectWorkingStateContinuation({ vault, run: oldRun, identity: who, contextGrant }).status, 'REFUSED');
    const run = vault.store.beginRun(vault.store.scope(scope.id));
    const report = inspectWorkingStateContinuation({ vault, run, identity: who, contextGrant: { ...contextGrant, refs: [] } });
    assert.equal(report.status, 'NEEDS_RESELECT'); assert.ok(!('slots' in report));
    const ready = inspectWorkingStateContinuation({ vault, run, identity: who, contextGrant });
    assert.equal(ready.status, 'RESELECTABLE');
    const pws = createPrivateWorkingStateForRun({ store: vault.store, run, identity: who, validateCurrent: () => true });
    assert.throws(() => pws.read({ version: 1 }), code('WORKING_STATE_SELECTION_INVALID'));
    if (ready.status === 'RESELECTABLE') assert.deepEqual(pws.read(pws.select(ready.slots)).slots.goal?.memory.id, ref.id);
    pws.close(); assert.equal(clearWorkingStateContinuation({ vault, run, identity: who }).status, 'CLEARED');
    passed = true;
  } finally {
    vault?.close(); authority?.close(); keys.storageDEK.fill(0); keys.ingressKey.fill(0);
    if (passed) {
      const target = realpathSync(root);
      assert.equal(dirname(target), temp); assert.equal(resolve(root), target); assert.ok(basename(target).startsWith(prefix));
      rmSync(target, { recursive: true }); assert.equal(existsSync(target), false); t.diagnostic(`TEMP_REMOVED ${target}`);
    } else t.diagnostic(`TEMP_RETAINED_FAILED ${root}`);
  }
});
