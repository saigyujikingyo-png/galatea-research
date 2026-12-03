import assert from 'node:assert/strict';
import { test } from 'node:test';
import type { TestContext } from 'node:test';
import { DatabaseSync } from 'node:sqlite';
import type { SQLInputValue } from 'node:sqlite';
import { tmpdir } from 'node:os';
import { MemoryStore } from '../src/store.ts';
import type { AccessGuard } from '../src/store.ts';
import type { Evidence, Proposal, RunTicket, SourceRef } from '../src/contracts.ts';
import { claim, code, identity, publish } from './retrieval-fixtures.ts';

// Only synthetic records and disposable in-memory Stores; no model or host operations.
function fixture(t: TestContext, schemaVersion: 1 | 2 = 1) {
  let wall = 100_000, reads = 0, accesses = 0, persisted = 0, closed = false;
  let guard: AccessGuard | null = null, clockHook: (() => void) | null = null;
  const store = new MemoryStore(':memory:', {
    schemaVersion,
    clock: { wall: () => { reads++; const hook = clockHook; clockHook = null; hook?.(); return wall; }, monotonic: () => 0 },
    aroundAccess: operation => { accesses++; const hook = guard; guard = null; return hook ? hook(operation) : operation(); },
    persist: () => { persisted++; },
  });
  const close = () => { if (!closed) { closed = true; store.close(); } };
  t.after(() => { guard = null; clockHook = null; close(); });
  const scope = store.ensureScope({ ...identity, tenantId: 'synthetic-published-ref-search' });
  const evidence: Evidence = { speakerId: identity.subjectId, speakerRole: 'subject', mode: 'self_report',
    selectedText: 'SYNTHETIC_ANCESTOR_BODY', occurredAt: null };
  const event = (key: string) => store.acceptEvent(scope, { source: 'synthetic-search', eventKey: key, evidence });
  return { store, scope, evidence, event, close,
    memory: (refs: SourceRef[], proposal: Proposal = claim) => publish(store, scope, refs, proposal),
    setWall: (next: number) => { wall = next; },
    guard: (next: AccessGuard) => { guard = next; }, onClock: (next: () => void) => { clockHook = next; },
    counts: () => ({ reads, accesses, persisted }),
  };
}

for (const schema of [1, 2] as const) test(`exact published pool is read-only and immutable in schema ${schema}`, t => {
  const f = fixture(t, schema), root = f.event('one');
  const older = f.memory([root], { ...claim, statement: 'SYNTHETIC cobalt outsider' });
  f.setWall(100_001);
  const a = f.memory([root], { ...claim, statement: 'SYNTHETIC cobalt first' });
  f.setWall(100_002);
  const b = f.memory([root], { ...claim, statement: 'SYNTHETIC cobalt second' });
  const run = f.store.beginRun(f.scope), before = f.store.snapshot(), counts = f.counts();
  const result = f.store.searchPublishedRefsForRun(run, [b, a], 'cobalt', 1);
  assert.deepEqual(result, [a]); assert.ok(!result.some(ref => ref.id === older.id));
  assert.ok(Object.isFrozen(result) && Object.isFrozen(result[0]));
  assert.equal(Reflect.set(result[0]!, 'revision', 9), false);
  // One snapshot time, one return check; schema 2 also reads its existing fanout barrier.
  assert.deepEqual(f.counts(), { reads: counts.reads + schema + 1, accesses: counts.accesses + 1, persisted: counts.persisted });
  assert.deepEqual(f.store.snapshot(), before);
  assert.doesNotMatch(JSON.stringify(result), /statement|SYNTHETIC|sourceRefs|runtimeEpoch/);
});

test('ungranted matching bodies are never extracted and matching SQL is exact-ref bounded', t => {
  const f = fixture(t), root = f.event('one'), outsider = f.memory([root]), selected = f.memory([root]);
  const run = f.store.beginRun(f.scope), prepare = DatabaseSync.prototype.prepare, bodyIds: string[] = [];
  let boundedQueries = 0;
  try {
    DatabaseSync.prototype.prepare = function (sql) {
      const statement = prepare.call(this, sql);
      if (sql.startsWith('SELECT body FROM nodes')) {
        const get = statement.get.bind(statement);
        statement.get = ((...parameters: SQLInputValue[]) => {
          bodyIds.push(String(parameters[0])); return get(...parameters);
        }) as typeof statement.get;
      }
      if (sql.startsWith('SELECT n.id,n.revision FROM nodes n')) {
        boundedQueries++; assert.match(sql, /n\.scope_id=\?/); assert.match(sql, /n\.id=\? AND n\.revision=\?/);
        assert.match(sql, /node_id=n\.id/);
      }
      return statement;
    };
    assert.deepEqual(f.store.searchPublishedRefsForRun(run, [selected], 'blue', 4), [selected]);
  } finally { DatabaseSync.prototype.prepare = prepare; }
  assert.equal(boundedQueries, 1);
  assert.deepEqual(new Set(bodyIds), new Set([selected.id, root.id]));
  assert.ok(!bodyIds.includes(outsider.id));
});

test('unicode61, literal substrings and created_at/id ordering keep the existing matching behavior', t => {
  const f = fixture(t), root = f.event('one');
  const refs = [
    f.memory([root], { ...claim, statement: 'SYNTHETIC CAFÉ cobalt' }),
    f.memory([root], { ...claim, statement: 'SYNTHETIC 喜歡星空 cobalt' }),
    f.memory([root], { ...claim, statement: 'SYNTHETIC said "blue" cobalt' }),
    f.memory([root], { ...claim, statement: 'SYNTHETIC fourth cobalt' }),
  ];
  const run = f.store.beginRun(f.scope);
  for (const query of ['cafe', '星', '"blue"', 'cobalt', "' OR 1=1 --"])
    assert.deepEqual(f.store.searchPublishedRefsForRun(run, [...refs].reverse(), query, 4),
      f.store.search(f.scope, query, 4).map(({ id, revision }) => ({ id, revision })));
  assert.deepEqual(f.store.searchPublishedRefsForRun(run, refs, 'cobalt', 4), [...refs].sort((a, b) => a.id.localeCompare(b.id)));
});

test('empty pools validate the original run but never execute a matching query or read bodies', t => {
  const f = fixture(t), memory = f.memory([f.event('one')]), run = f.store.beginRun(f.scope);
  const prepare = DatabaseSync.prototype.prepare;
  try {
    DatabaseSync.prototype.prepare = function (sql) {
      assert.ok(!sql.startsWith('SELECT body FROM nodes'));
      assert.ok(!sql.includes('memory_fts MATCH'));
      return prepare.call(this, sql);
    };
    assert.deepEqual(f.store.searchPublishedRefsForRun(run, [], 'blue', 4), []);
  } finally { DatabaseSync.prototype.prepare = prepare; }
  f.store.purge(f.scope);
  assert.throws(() => f.store.searchPublishedRefsForRun(run, [], 'blue', 1), code('STALE_SCOPE'));
  assert.equal(f.store.read(f.store.scope(f.scope.id), memory), null);
});

test('closed inputs reject traps, extra fields, holes, duplicate ids and bounds before any Store access', t => {
  const f = fixture(t), ref = f.memory([f.event('one')]), run = f.store.beginRun(f.scope);
  let traps = 0;
  const proxy = new Proxy(ref, { get: () => { traps++; return undefined; }, ownKeys: () => { traps++; return []; } });
  const getter = { get id() { traps++; return ref.id; }, revision: 1 };
  const arrayGetter = Object.defineProperty([ref], '0', { enumerable: true, get: () => { traps++; return ref; } });
  const extraArray = Object.assign([ref], { extra: true });
  const inputs: unknown[] = [[proxy], [getter], arrayGetter, extraArray, new Array(1),
    [{ ...ref, extra: true }], [{ ...ref, revision: 0 }], [ref, ref], [ref, { ...ref, revision: 2 }],
    Array.from({ length: 5 }, (_, index) => ({ id: `synthetic-${index}`, revision: 1 })),
    new Proxy([ref], { get: () => { traps++; return undefined; } })];
  const before = f.counts();
  for (const refs of inputs)
    assert.throws(() => f.store.searchPublishedRefsForRun(run, refs as SourceRef[], 'blue', 1), code('INVALID_INPUT'));
  for (const ticket of [{ ...run, extra: true }, { ...run, runtimeEpoch: -1 },
    { ...run, get id() { traps++; return run.id; } }, new Proxy(run, { get: () => { traps++; return undefined; } })])
    assert.throws(() => f.store.searchPublishedRefsForRun(ticket, [ref], 'blue', 1), code('INVALID_INPUT'));
  for (const query of ['', 'x'.repeat(257), '\0', '\ud800'])
    assert.throws(() => f.store.searchPublishedRefsForRun(run, [ref], query, 1), code('INVALID_INPUT'));
  for (const limit of [0, 5, 1.5, NaN, Infinity])
    assert.throws(() => f.store.searchPublishedRefsForRun(run, [ref], 'blue', limit), code('INVALID_INPUT'));
  assert.equal(traps, 0); assert.deepEqual(f.counts(), before);
  assert.deepEqual(f.store.searchPublishedRefsForRun(run, [ref], '界'.repeat(256), 1), []);
});

for (const invalid of ['revoked', 'corrected', 'revision', 'event', 'missing', 'foreign'] as const)
test(`one ${invalid} member refuses the full pool even when it would not match`, t => {
  const f = fixture(t), root = f.event('one'), good = f.memory([root]);
  const otherRoot = f.event('other'), other = f.memory([otherRoot], { ...claim, statement: 'SYNTHETIC unrelated' });
  let run = f.store.beginRun(f.scope), bad: SourceRef = other, expected = 'STALE_SOURCE';
  if (invalid === 'revoked') f.store.revoke(f.scope, otherRoot);
  if (invalid === 'corrected') f.store.reviseEvent(f.scope, otherRoot, { ...f.evidence, selectedText: 'SYNTHETIC correction' });
  if (invalid === 'revision') bad = { ...other, revision: 2 };
  if (invalid === 'event') { bad = { id: otherRoot.id, revision: otherRoot.revision }; expected = 'SOURCE_NOT_PUBLISHED'; }
  if (invalid === 'missing') { bad = { id: 'synthetic-missing', revision: 1 }; expected = 'SOURCE_NOT_FOUND'; }
  if (invalid === 'foreign') {
    const scope = f.store.ensureScope({ ...identity, tenantId: 'synthetic-foreign' });
    const root = f.store.acceptEvent(scope, { source: 'synthetic', eventKey: 'foreign', evidence: f.evidence });
    bad = publish(f.store, scope, [root]); expected = 'SOURCE_NOT_FOUND';
  }
  if (invalid === 'revoked' || invalid === 'corrected') {
    assert.throws(() => f.store.searchPublishedRefsForRun(run, [good, bad], 'blue', 1), code('STALE_RUN'));
    run = f.store.beginRun(f.scope);
  }
  const before = f.store.snapshot();
  assert.throws(() => f.store.searchPublishedRefsForRun(run, [good, bad], 'blue', 1), code(expected));
  assert.throws(() => f.store.searchPublishedRefsForRun(run, [good, bad], 'no match', 1), code(expected));
  assert.deepEqual(f.store.snapshot(), before);
});

test('the full source closure uses one asOf and the exact exclusive ancestor TTL', t => {
  const f = fixture(t), root = f.event('one');
  const parent = f.memory([root], { ...claim, validTo: 100_010 });
  const child = f.memory([parent]), run = f.store.beginRun(f.scope);
  f.setWall(100_009);
  assert.deepEqual(f.store.searchPublishedRefsForRun(run, [child], 'blue', 1), [child]);
  f.setWall(100_010);
  assert.throws(() => f.store.searchPublishedRefsForRun(run, [child], 'absent', 1), code('STALE_SOURCE'));
});

test('run consent, runtime and active-artifact ancestors remain required even for an empty pool', t => {
  const f = fixture(t), originalRun = f.store.beginRun(f.scope), scope = f.store.setLearningConsent(f.scope, true);
  assert.throws(() => f.store.searchPublishedRefsForRun(originalRun, [], 'blue', 1), code('STALE_CONSENT'));
  const root = f.store.acceptEvent(scope, { source: 'synthetic', eventKey: 'artifact', evidence: f.evidence });
  const memory = publish(f.store, scope, [root], { ...claim, validTo: 100_010 });
  const job = f.store.beginJob(scope, [memory], 'training'), lease = f.store.claimLease(scope, job.id);
  const artifact = f.store.registerArtifact(scope, job.id, lease.token, { sha256: 'a'.repeat(64), implementation: 'synthetic-only' });
  const staleRun = f.store.beginRun(scope), run = f.store.activateArtifact(scope, artifact.id);
  assert.throws(() => f.store.searchPublishedRefsForRun(staleRun, [], 'blue', 1), code('STALE_RUN'));
  assert.deepEqual(f.store.searchPublishedRefsForRun(run, [], 'blue', 1), []);
  f.setWall(100_010);
  assert.throws(() => f.store.searchPublishedRefsForRun(run, [], 'blue', 1), code('STALE_SOURCE'));
});

test('grant-bound query never materializes artifact-only source bodies', t => {
  const f = fixture(t), a = f.memory([f.event('grant-a')]);
  const scope = f.store.setLearningConsent(f.scope, true), marker = 'SYNTHETIC_QUERY_ARTIFACT_ONLY_B';
  const bRoot = f.store.acceptEvent(scope, { source: 'synthetic-artifact-b', eventKey: 'b',
    evidence: { ...f.evidence, selectedText: marker } });
  const b = publish(f.store, scope, [bRoot], { ...claim, statement: marker, validTo: 100_010 });
  const job = f.store.beginJob(scope, [b], 'training'), lease = f.store.claimLease(scope, job.id);
  const artifact = f.store.registerArtifact(scope, job.id, lease.token, { sha256: 'c'.repeat(64), implementation: 'synthetic-only' });
  const run = f.store.activateArtifact(scope, artifact.id), prepare = DatabaseSync.prototype.prepare;
  let bodyRows = 0;
  const observe = (row: unknown) => {
    if (row !== null && typeof row === 'object' && typeof (row as { body?: unknown }).body === 'string'
      && ((row as { body: string }).body).includes(marker)) bodyRows++;
  };
  t.diagnostic(`BODY_OBSERVER_ROOT ${JSON.stringify({ tmpdir: tmpdir(), requested: process.env.GALATEA_SYNTHETIC_TEST_ROOT ?? null })}`);
  try {
    // Observe native returned values regardless of SELECT spelling, including SELECT *.
    DatabaseSync.prototype.prepare = function (sql) {
      const statement = prepare.call(this, sql), get = statement.get.bind(statement), all = statement.all.bind(statement), iterate = statement.iterate.bind(statement);
      statement.get = ((...parameters: SQLInputValue[]) => { const row = get(...parameters); observe(row); return row; }) as typeof statement.get;
      statement.all = ((...parameters: SQLInputValue[]) => { const rows = all(...parameters); rows.forEach(observe); return rows; }) as typeof statement.all;
      statement.iterate = (function* (...parameters: SQLInputValue[]) { for (const row of iterate(...parameters)) { observe(row); yield row; } }) as typeof statement.iterate;
      return statement;
    };
    assert.equal(f.store.read(scope, b)?.statement, marker);
    const positiveControl = bodyRows; assert.ok(positiveControl > 0); bodyRows = 0;
    assert.deepEqual(f.store.searchPublishedRefsForRun(run, [a], 'blue', 1), [a]);
    t.diagnostic(`BODY_OBSERVER_QUERY ${JSON.stringify({ positiveControl, limitedOperation: bodyRows })}`);
    assert.equal(bodyRows, 0, 'artifact-only B body escaped its metadata run check');
    f.setWall(100_010); bodyRows = 0;
    assert.throws(() => f.store.searchPublishedRefsForRun(run, [a], 'blue', 1), code('STALE_SOURCE'));
    t.diagnostic(`BODY_OBSERVER_QUERY_TTL ${bodyRows}`); assert.equal(bodyRows, 0);
    f.store.revoke(scope, bRoot); bodyRows = 0;
    assert.throws(() => f.store.searchPublishedRefsForRun(run, [a], 'blue', 1), code('STALE_RUN'));
    t.diagnostic(`BODY_OBSERVER_QUERY_REVOKED ${bodyRows}`); assert.equal(bodyRows, 0);
  } finally { DatabaseSync.prototype.prepare = prepare; }
});

test('cold image reopen invalidates the old ticket instead of silently rebinding it', t => {
  const f = fixture(t), ref = f.memory([f.event('one')]), run = f.store.beginRun(f.scope);
  const restored = new MemoryStore(':memory:', { image: f.store.snapshot(), clock: { wall: () => 100_000, monotonic: () => 0 } });
  t.after(() => restored.close());
  assert.throws(() => restored.searchPublishedRefsForRun(run, [ref], 'blue', 1), code('STALE_RUN'));
  const fresh = restored.beginRun(restored.scope(f.scope.id));
  assert.deepEqual(restored.searchPublishedRefsForRun(fresh, [ref], 'blue', 1), [ref]);
});

test('inputs are copied before the access guard can mutate caller-owned data', t => {
  const f = fixture(t), root = f.event('one'), ref = f.memory([root]), outsider = f.memory([root]);
  const run = f.store.beginRun(f.scope), refs = [{ ...ref }];
  f.guard(operation => { refs[0]!.id = outsider.id; run.runtimeEpoch++; return operation(); });
  assert.deepEqual(f.store.searchPublishedRefsForRun(run, refs, 'blue', 1), [ref]);
});

test('pre-access revocation preserves the actual run error; tail revocation cannot return stale refs', t => {
  const f = fixture(t), root = f.event('one'), ref = f.memory([root]), run = f.store.beginRun(f.scope);
  f.guard(operation => { f.store.revoke(f.scope, root); return operation(); });
  assert.throws(() => f.store.searchPublishedRefsForRun(run, [ref], 'blue', 1), code('STALE_RUN'));
  const nextRoot = f.event('next'), next = f.memory([nextRoot]), nextRun = f.store.beginRun(f.scope);
  f.guard(operation => { const result = operation(); f.store.revoke(f.scope, nextRoot); return result; });
  assert.throws(() => f.store.searchPublishedRefsForRun(nextRun, [next], 'blue', 1), code('PUBLISHED_SEARCH_UNCONFIRMED'));
  assert.equal(f.store.read(f.scope, next), null);
});

for (const mode of ['skip', 'replace', 'repeat', 'tail-read', 'tail-close'] as const)
test(`the original native result is required after an access guard ${mode}`, t => {
  const f = fixture(t), ref = f.memory([f.event('one')]), run = f.store.beginRun(f.scope);
  f.guard(<T>(operation: () => T): T => {
    if (mode === 'skip') return Object.freeze([]) as T;
    const result = operation();
    if (mode === 'replace') return Object.freeze([{ ...ref }]) as T;
    if (mode === 'repeat') assert.throws(operation, code('PUBLISHED_SEARCH_UNCONFIRMED'));
    if (mode === 'tail-read') f.store.scope(f.scope.id);
    if (mode === 'tail-close') f.close();
    return result;
  });
  assert.throws(() => f.store.searchPublishedRefsForRun(run, [ref], 'blue', 1), code('PUBLISHED_SEARCH_UNCONFIRMED'));
});

test('clock reentry and access-guard exceptions retain their actual errors', t => {
  const f = fixture(t), ref = f.memory([f.event('one')]), run = f.store.beginRun(f.scope);
  f.onClock(() => f.store.scope(f.scope.id));
  assert.throws(() => f.store.searchPublishedRefsForRun(run, [ref], 'blue', 1), code('DURABLE_ACCESS_BUSY'));
  const failure = new Error('synthetic access failure');
  f.guard(() => { throw failure; });
  assert.throws(() => f.store.searchPublishedRefsForRun(run, [ref], 'blue', 1), error => error === failure);
  f.onClock(() => assert.throws(() => f.store.scope(f.scope.id), code('DURABLE_ACCESS_BUSY')));
  assert.throws(() => f.store.searchPublishedRefsForRun(run, [ref], 'blue', 1), code('PUBLISHED_SEARCH_UNCONFIRMED'));
});

test('invalid clocks cannot return a successful empty result', t => {
  const f = fixture(t), run: RunTicket = f.store.beginRun(f.scope);
  for (const now of [-1, NaN, Infinity, 0.5, Number.MAX_SAFE_INTEGER + 1]) {
    f.setWall(now);
    assert.throws(() => f.store.searchPublishedRefsForRun(run, [], 'blue', 1), code('INVALID_INPUT'));
  }
});

test('return-time rollback rejects this query without imposing a cross-operation clock ledger', t => {
  const f = fixture(t), ref = f.memory([f.event('one')]), run = f.store.beginRun(f.scope);
  f.guard(operation => { const result = operation(); f.setWall(99_999); return result; });
  assert.throws(() => f.store.searchPublishedRefsForRun(run, [ref], 'blue', 1), code('PUBLISHED_SEARCH_CLOCK_ROLLBACK'));
  assert.deepEqual(f.store.searchPublishedRefsForRun(run, [ref], 'blue', 1), [ref]);
});

for (const tail of ['revoke', 'repeat', 'throw'] as const)
test(`return-time clock ${tail} cannot bypass the final native confirmation`, t => {
  const f = fixture(t), root = f.event('one'), ref = f.memory([root]), run = f.store.beginRun(f.scope);
  const failure = new Error('synthetic return-time clock failure');
  f.guard(operation => {
    const result = operation();
    f.onClock(() => {
      if (tail === 'revoke') f.store.revoke(f.scope, root);
      if (tail === 'repeat') assert.throws(operation, code('PUBLISHED_SEARCH_UNCONFIRMED'));
      if (tail === 'throw') throw failure;
    });
    return result;
  });
  assert.throws(() => f.store.searchPublishedRefsForRun(run, [ref], 'blue', 1),
    tail === 'throw' ? error => error === failure : code('PUBLISHED_SEARCH_UNCONFIRMED'));
});
