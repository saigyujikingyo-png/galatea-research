import assert from 'node:assert/strict';
import { test, type TestContext } from 'node:test';
import { DatabaseSync } from 'node:sqlite';
import { MemoryStore, type AccessGuard } from '../src/store.ts';
import type { Epoch, Proposal, RunTicket, SourceRef } from '../src/contracts.ts';
import { CoreError } from '../src/validation.ts';
import { Wf1Error } from '../src/wf1-json.ts';

// Independent contract cases, written on main before the new Store implementation.
// Only synthetic RAM stores are used; no provider, corpus, or persistent user data.
const rejected = (error: unknown) => error instanceof CoreError || error instanceof Wf1Error;
const proposal = (statement: string, validity: Partial<Pick<Proposal, 'validFrom' | 'validTo'>> = {}): Proposal => ({
  kind: 'claim', statement, basis: 'self_report', validFrom: null, validTo: null, ...validity,
});

function fixture(t: TestContext) {
  let now = 100_000, writes = 0;
  let guard: AccessGuard | undefined, onWall: (() => void) | undefined, onHealthy: (() => void) | undefined;
  const store = new MemoryStore(':memory:', {
    clock: { wall() { const hook = onWall; onWall = undefined; hook?.(); return now; }, monotonic: () => 0 },
    persist() { writes++; },
    assertHealthy() { const hook = onHealthy; onHealthy = undefined; hook?.(); },
    aroundAccess(operation) { return guard ? guard(operation) : operation(); },
  });
  t.after(() => { guard = undefined; onWall = undefined; onHealthy = undefined; store.close(); });
  const scope = store.ensureScope({ tenantId: 'synthetic-grant-query', subjectId: 'synthetic-subject',
    personaId: 'synthetic-persona', relationshipId: 'independent-tests' });
  function event(key: string, epoch: Epoch = scope): SourceRef {
    const result = store.acceptEvent(epoch, { source: 'synthetic', eventKey: key, evidence: {
      speakerId: 'synthetic-subject', speakerRole: 'subject', mode: 'self_report',
      selectedText: 'SYNTHETIC ancestor ' + key, occurredAt: null,
    } });
    return { id: result.id, revision: result.revision };
  }
  function memory(statement: string, refs: SourceRef[],
    validity: Partial<Pick<Proposal, 'validFrom' | 'validTo'>> = {}, epoch: Epoch = scope): SourceRef {
    const job = store.beginJob(epoch, refs), lease = store.claimLease(epoch, job.id);
    store.propose(epoch, job.id, lease.token, proposal(statement, validity));
    return { id: store.publish(epoch, job.id, lease.token).id, revision: 1 };
  }
  return { store, scope, event, memory, writes: () => writes,
    run: (epoch: Epoch = scope) => store.beginRun(epoch),
    wall: (value: number) => { now = value; },
    guard: (value: AccessGuard | undefined) => { guard = value; },
    onWall: (value: (() => void) | undefined) => { onWall = value; },
    onHealthy: (value: (() => void) | undefined) => { onHealthy = value; },
  };
}

/** Observe synthetic JSON bodies crossing the native SQLite row-return boundary.
 * This does not observe SQLite page/cache reads or prove its internal query plan.
 * The observer is SQL-spelling independent and covers get/all/iterate results.
 */
function observeBodyReturns<T>(bodies: readonly string[], operation: () => T): { result: T; returned: string[] } {
  const prepare = DatabaseSync.prototype.prepare, returned: string[] = [];
  const inspect = <R>(row: R): R => {
    if (row !== null && typeof row === 'object') {
      for (const value of Object.values(row)) {
        if (typeof value === 'string' && bodies.includes(value)) returned.push(value);
      }
    }
    return row;
  };
  try {
    DatabaseSync.prototype.prepare = function (sql) {
      const statement = prepare.call(this, sql);
      const get = statement.get.bind(statement), all = statement.all.bind(statement), iterate = statement.iterate.bind(statement);
      Object.defineProperties(statement, {
        get: { value: (...args: Parameters<typeof get>) => inspect(get(...args)), configurable: true },
        all: { value: (...args: Parameters<typeof all>) => all(...args).map(inspect), configurable: true },
        iterate: { value: function* (...args: Parameters<typeof iterate>) {
          for (const row of iterate(...args)) yield inspect(row);
        }, configurable: true },
      });
      return statement;
    };
    return { result: operation(), returned };
  } finally { DatabaseSync.prototype.prepare = prepare; }
}

test('grant search applies the grant before limit and retains native creation/id order', t => {
  const f = fixture(t), root = f.event('ordering');
  const outside = f.memory('needle outside the grant', [root]);
  f.wall(100_001); const first = f.memory('needle first grant', [root]);
  f.wall(100_002); const tieA = f.memory('needle tied A', [root]), tieB = f.memory('needle tied B', [root]);
  f.wall(100_003); const last = f.memory('needle last grant', [root]);
  const grant = [last, tieB, first, tieA], ticket = f.run();
  const ties = [tieA, tieB].sort((a, b) => a.id < b.id ? -1 : a.id > b.id ? 1 : 0);
  const before = f.store.snapshot(), writes = f.writes();
  assert.deepEqual(f.store.searchPublishedRefsForRun(ticket, grant, 'needle', 1), [first]);
  assert.deepEqual(f.store.searchPublishedRefsForRun(ticket, grant, 'needle', 4), [first, ...ties, last]);
  assert.deepEqual(f.store.search(f.scope, 'needle', 1).map(({ id, revision }) => ({ id, revision })), [outside]);
  assert.equal(f.writes(), writes); assert.deepEqual(f.store.snapshot(), before);
});

test('an earlier nongrant body never crosses the SQLite return boundary; the observer has a positive control', t => {
  const f = fixture(t), root = f.event('body-boundary');
  const outsideText = 'needle SYNTHETIC_NONGRANT_BODY_MARKER';
  const outside = f.memory(outsideText, [root]);
  f.wall(100_001); const inside = f.memory('needle authorized result', [root]), ticket = f.run();
  const body = JSON.stringify(proposal(outsideText));
  const control = observeBodyReturns([body], () => f.store.read(f.scope, outside));
  assert.equal(control.result?.id, outside.id); assert.ok(control.returned.length > 0, 'observer must see a real Store body read');
  const bounded = observeBodyReturns([body], () => f.store.searchPublishedRefsForRun(ticket, [inside], 'needle', 1));
  assert.deepEqual(bounded.result, [inside]); assert.deepEqual(bounded.returned, []);
  const empty = observeBodyReturns([body], () => f.store.searchPublishedRefsForRun(ticket, [], 'needle', 4));
  assert.deepEqual(empty.result, []); assert.deepEqual(empty.returned, []);
});

test('grant search preserves unicode61 folding, literal substrings and quoted-query behavior', t => {
  const f = fixture(t), root = f.event('matching');
  const cafe = f.memory('Caf\u00e9 lamps', [root]), chinese = f.memory('\u8def\u8fb9\u84dd\u8272\u706f\u5854\u5f88\u5b89\u9759', [root]);
  const quote = f.memory('literal " OR " text', [root]), grant = [cafe, chinese, quote], ticket = f.run();
  for (const [query, expected] of [['cafe', cafe], ['\u706f\u5854', chinese], ['" OR "', quote]] as const)
    assert.deepEqual(f.store.searchPublishedRefsForRun(ticket, grant, query, 4), [expected]);
  assert.deepEqual(f.store.searchPublishedRefsForRun(ticket, grant, 'unsupported synthetic term', 4), []);
});

test('closed grant data are copied before authority callbacks and outputs contain only detached exact refs', t => {
  const f = fixture(t), root = f.event('copy'), inside = f.memory('needle selected', [root]);
  const outside = f.memory('needle unselected', [root]), ticket = f.run(), grant = [{ ...inside }];
  f.guard(operation => { grant[0]!.id = outside.id; return operation(); });
  const result = f.store.searchPublishedRefsForRun(ticket, grant, 'needle', 1); f.guard(undefined);
  assert.deepEqual(result, [inside]); assert.notEqual(result[0], grant[0]);
  grant[0]!.revision = 8; assert.deepEqual(result, [inside]);
  assert.deepEqual(Object.keys(result[0]!).sort(), ['id', 'revision']);
});

test('grant bounds and closed refs reject without evaluating accessor or proxy code', t => {
  const f = fixture(t), root = f.event('input'), ref = f.memory('needle', [root]), ticket = f.run();
  let evaluated = 0;
  const accessor = { get id() { evaluated++; return ref.id; }, revision: 1 };
  const proxy = new Proxy({ ...ref }, { ownKeys(target) { evaluated++; return Reflect.ownKeys(target); },
    get(target, key, receiver) { evaluated++; return Reflect.get(target, key, receiver); } });
  const sparse = new Array<SourceRef>(1);
  const invalid: unknown[] = [[accessor], [proxy], sparse, [{ ...ref, extra: true }], [ref, { ...ref }],
    [{ ...ref, revision: 0 }], [{ ...ref, revision: 1.5 }], Array.from({ length: 5 }, (_, i) => ({ id: 'synthetic-' + i, revision: 1 }))];
  for (const grant of invalid)
    assert.throws(() => f.store.searchPublishedRefsForRun(ticket, grant as SourceRef[], 'needle', 1), rejected);
  assert.equal(evaluated, 0);
  for (const query of ['', '\0', 'x'.repeat(257)])
    assert.throws(() => f.store.searchPublishedRefsForRun(ticket, [ref], query, 1), rejected);
  for (const limit of [0, 5, 1.5, NaN])
    assert.throws(() => f.store.searchPublishedRefsForRun(ticket, [ref], 'needle', limit), rejected);
  // 256 UTF-16 units imply <= 768 UTF-8 bytes; there is no independent 1025-byte
  // boundary reachable under this character cap, so no fictitious byte-only case.
  assert.deepEqual(f.store.searchPublishedRefsForRun(ticket, [ref], '\u754c'.repeat(256), 4), []);
});

for (const badKind of ['foreign', 'event', 'pending-job', 'missing', 'stale-revision'] as const) {
  test('a nonmatching ' + badKind + ' ref rejects the whole grant despite an earlier matching valid ref', t => {
    const f = fixture(t), root = f.event('mixed'), good = f.memory('needle good', [root]);
    let bad: SourceRef;
    if (badKind === 'foreign') {
      const other = f.store.ensureScope({ ...f.scope, relationshipId: 'foreign-synthetic-scope' });
      bad = f.memory('unrelated foreign text', [f.event('foreign-root', other)], {}, other);
    } else if (badKind === 'event') bad = root;
    else if (badKind === 'pending-job') bad = { id: f.store.beginJob(f.scope, [root]).id, revision: 1 };
    else if (badKind === 'missing') bad = { id: 'missing-synthetic-memory', revision: 1 };
    else bad = { id: f.memory('unrelated old revision', [root]).id, revision: 2 };
    const ticket = f.run();
    assert.throws(() => f.store.searchPublishedRefsForRun(ticket, [good, bad], 'needle', 1), rejected);
  });
}

test('an unmatched expired grant ref cannot escape validation through match or result limit', t => {
  const f = fixture(t), root = f.event('expired-nonmatch'), good = f.memory('needle good', [root]);
  const expires = f.memory('unrelated expiring text', [root], { validTo: 100_010 }), ticket = f.run();
  f.wall(100_010);
  assert.throws(() => f.store.searchPublishedRefsForRun(ticket, [good, expires], 'needle', 1), rejected);
});

test('a matching child inherits its ancestor exclusive TTL even when its own expiry is open', t => {
  const f = fixture(t), root = f.event('ancestor-ttl');
  const parent = f.memory('parent only', [root], { validTo: 100_010 }), child = f.memory('needle child', [parent]);
  const ticket = f.run(); f.wall(100_009);
  assert.deepEqual(f.store.searchPublishedRefsForRun(ticket, [child], 'needle', 1), [child]);
  f.wall(100_010); assert.throws(() => f.store.searchPublishedRefsForRun(ticket, [child], 'needle', 1), rejected);
});

test('a fresh run does not rehabilitate revoked provenance in a nonmatching grant member', t => {
  const f = fixture(t), root = f.event('revoked-root'), bad = f.memory('unrelated revoked', [root]);
  const good = f.memory('needle good', [f.event('independent-good')]);
  f.store.revoke(f.scope, root); const current = f.run();
  assert.throws(() => f.store.searchPublishedRefsForRun(current, [good, bad], 'needle', 1), rejected);
});

test('empty grants still reject a stale run and invalid current clocks', t => {
  const f = fixture(t), root = f.event('empty-currentness'), ticket = f.run();
  assert.deepEqual(f.store.searchPublishedRefsForRun(ticket, [], 'needle', 1), []);
  f.store.revoke(f.scope, root);
  assert.throws(() => f.store.searchPublishedRefsForRun(ticket, [], 'needle', 1), rejected);
  const current = f.run();
  for (const value of [-1, NaN, Infinity, 0.5]) {
    f.wall(value); assert.throws(() => f.store.searchPublishedRefsForRun(current, [], 'needle', 1), rejected);
  }
});

test('empty grants also validate the original active artifact run and its full ancestor TTL', t => {
  const f = fixture(t), learned = f.store.setLearningConsent(f.scope, true);
  const parent = f.memory('artifact training ancestor', [f.event('artifact-root', learned)], { validTo: 100_010 }, learned);
  const child = f.memory('artifact child', [parent], {}, learned);
  const job = f.store.beginJob(learned, [child], 'training'), lease = f.store.claimLease(learned, job.id);
  const artifact = f.store.registerArtifact(learned, job.id, lease.token, { sha256: 'a'.repeat(64), implementation: 'synthetic-only' });
  const ticket = f.store.activateArtifact(learned, artifact.id);
  f.wall(100_009); assert.deepEqual(f.store.searchPublishedRefsForRun(ticket, [], 'needle', 1), []);
  f.wall(100_010); assert.throws(() => f.store.searchPublishedRefsForRun(ticket, [], 'needle', 1), rejected);
});

test('authority guard tail revocation cannot return an earlier successful grant query', t => {
  const f = fixture(t), root = f.event('guard-revoke'), ref = f.memory('needle', [root]), ticket = f.run();
  let revoked = 0;
  f.guard(operation => {
    const result = operation(); f.guard(undefined); f.store.revoke(f.scope, root); revoked++; return result;
  });
  assert.throws(() => f.store.searchPublishedRefsForRun(ticket, [ref], 'needle', 1), rejected);
  assert.equal(revoked, 1);
});

for (const callback of ['wall', 'health'] as const) {
  test('swallowed native access reentry from the ' + callback + ' callback invalidates the outer query', t => {
    const f = fixture(t), ref = f.memory('needle', [f.event('reentry')]), ticket = f.run();
    let attempted = 0;
    const hook = () => { attempted++; assert.throws(() => f.store.snapshot(), rejected); };
    if (callback === 'wall') f.onWall(hook); else f.onHealthy(hook);
    assert.throws(() => f.store.searchPublishedRefsForRun(ticket, [ref], 'needle', 1), rejected);
    assert.equal(attempted, 1);
  });
}

test('a guard cannot hide a repeated native attempt rejected before its operation body', t => {
  const f = fixture(t), ref = f.memory('needle', [f.event('repeated-operation')]), ticket = f.run();
  const failure = Error('SYNTHETIC_HEALTH_REFUSAL'); let attempts = 0, refused = 0;
  f.guard(operation => {
    attempts++; const result = operation();
    f.onHealthy(() => { refused++; throw failure; });
    attempts++; assert.throws(operation, error => error === failure); return result;
  });
  assert.throws(() => f.store.searchPublishedRefsForRun(ticket, [ref], 'needle', 1), rejected);
  f.guard(undefined); assert.equal(attempts, 2); assert.equal(refused, 1);
});

test('a guard cannot turn a rejected current run into an old successful ref array', t => {
  const f = fixture(t), root = f.event('substitute'), ref = f.memory('needle', [root]), ticket = f.run();
  const previous = f.store.searchPublishedRefsForRun(ticket, [ref], 'needle', 1);
  f.store.revoke(f.scope, root); let refused = 0;
  f.guard(<T>(operation: () => T): T => {
    assert.throws(operation, rejected); refused++; return previous as T;
  });
  assert.throws(() => f.store.searchPublishedRefsForRun(ticket, [ref], 'needle', 1), rejected);
  f.guard(undefined); assert.equal(refused, 1);
});

test('clock rollback in the authority guard tail cannot return the pre-rollback successful query', t => {
  const f = fixture(t), ref = f.memory('needle', [f.event('clock-tail')]), ticket: RunTicket = f.run();
  let changed = 0;
  f.guard(operation => { const result = operation(); f.wall(99_999); changed++; return result; });
  assert.throws(() => f.store.searchPublishedRefsForRun(ticket, [ref], 'needle', 1), rejected);
  f.guard(undefined); assert.equal(changed, 1);
});

// New independent closure cases frozen against ffb9d373, before its body-bound repair.
// Artifact provenance B and explicitly granted memory A have disjoint source DAGs.
for (const operation of ['query', 'retain'] as const) {
  for (const state of ['current', 'expired-ancestor', 'stale-run'] as const) {
    test('artifact provenance boundary: ' + operation + ' / ' + state, t => {
      const f = fixture(t), epoch = f.store.setLearningConsent(f.scope, true);
      const { tenantId, subjectId, personaId, relationshipId } = epoch;
      const identity = { tenantId, subjectId, personaId, relationshipId };
      const aStatement = 'needle SYNTHETIC_GRANTED_A';
      const bParentStatement = 'SYNTHETIC_UNGRANTED_B_PARENT';
      const bStatement = 'SYNTHETIC_UNGRANTED_B_ARTIFACT_SOURCE';
      const a = f.memory(aStatement, [f.event('separated-A', epoch)], {}, epoch);
      const bRoot = f.event('separated-B', epoch);
      const bParent = f.memory(bParentStatement, [bRoot], { validTo: 100_010 }, epoch);
      const b = f.memory(bStatement, [bParent], {}, epoch);
      const job = f.store.beginJob(epoch, [b], 'training'), lease = f.store.claimLease(epoch, job.id);
      const artifact = f.store.registerArtifact(epoch, job.id, lease.token, {
        sha256: 'b'.repeat(64), implementation: 'synthetic-separated-artifact-provenance',
      });
      const run = f.store.activateArtifact(epoch, artifact.id);
      const aBody = JSON.stringify(proposal(aStatement)), bBody = JSON.stringify(proposal(bStatement));
      const forbidden = [bBody, JSON.stringify(proposal(bParentStatement, { validTo: 100_010 })), JSON.stringify({
        speakerId: 'synthetic-subject', speakerRole: 'subject', mode: 'self_report',
        selectedText: 'SYNTHETIC ancestor separated-B', occurredAt: null,
      })];
      const bodyLabels = new Map([[aBody, 'A.granted-memory'], [forbidden[0]!, 'B.artifact-source'],
        [forbidden[1]!, 'B.ancestor-memory'], [forbidden[2]!, 'B.root-event']]);
      const control = observeBodyReturns(forbidden, () => f.store.read(epoch, b));
      assert.equal(control.result?.id, b.id);
      assert.ok(control.returned.includes(bBody), 'positive control must observe the actual B body');
      if (state === 'expired-ancestor') f.wall(100_010);
      if (state === 'stale-run') f.store.revoke(epoch, f.event('unrelated-epoch-change', epoch));
      const invoke = () => operation === 'query'
        ? f.store.searchPublishedRefsForRun(run, [a], 'needle', 1)
        : f.store.retainWorkingStateContinuation({ run, identity, grantedRefs: [a],
          slots: { goal: a, adoptedConclusion: null, openQuestion: null, nextStep: null } });
      const observed = observeBodyReturns([...forbidden, aBody], () => {
        try { return { value: invoke(), error: undefined }; }
        catch (error) { return { value: undefined, error }; }
      });
      t.diagnostic(JSON.stringify({ operation, state,
        positiveControlBodies: control.returned.map(body => bodyLabels.get(body)),
        observedBodies: observed.returned.map(body => bodyLabels.get(body)),
        actualError: observed.result.error instanceof CoreError ? observed.result.error.code : null }));
      if (state === 'current') {
        assert.equal(observed.result.error, undefined);
        assert.deepEqual(observed.result.value, operation === 'query' ? [a] : { status: 'RETAINED', asOf: 100_000 });
      } else {
        assert.ok(observed.result.error instanceof CoreError, 'invalid artifact authority must be rejected');
        assert.equal(observed.result.error.code, state === 'expired-ancestor' ? 'STALE_SOURCE' : 'STALE_RUN');
        assert.equal(observed.result.value, undefined);
      }
      assert.deepEqual(observed.returned.filter(body => forbidden.includes(body)), [],
        'validating artifact provenance must not materialize nongrant B bodies');
    });
  }
}
