import assert from 'node:assert/strict';
import { test, type TestContext } from 'node:test';
import { MemoryStore, type AccessGuard } from '../src/store.ts';

const code = (wanted: string) => (error: unknown) => (error as { code?: string }).code === wanted;
function fixture(t: TestContext) {
  let now = 1000, monotonic = 0, writes = 0, closed = false;
  let guard: AccessGuard | undefined, onHealthy: (() => void) | undefined;
  const store = new MemoryStore(':memory:', { clock: { wall: () => now, monotonic: () => monotonic },
    persist() { writes++; }, assertHealthy() { onHealthy?.(); },
    aroundAccess(operation) { return guard ? guard(operation) : operation(); } });
  const close = () => { store.close(); closed = true; };
  t.after(() => { guard = undefined; onHealthy = undefined; if (!closed) close(); });
  const scope = store.setLearningConsent(store.ensureScope({ tenantId: 'synthetic', subjectId: 'synthetic',
    personaId: 'synthetic', relationshipId: 'synthetic-training-lease' }), true);
  const source = store.acceptEvent(scope, { source: 'synthetic', eventKey: 'source', evidence: {
    speakerId: 'synthetic', speakerRole: 'subject', mode: 'self_report', selectedText: 'SYNTHETIC fixture', occurredAt: null } });
  const job = store.beginJob(scope, [source], 'training'), lease = store.claimLease(scope, job.id);
  return { store, scope, source, job, lease, close, writes: () => writes,
    guard: (fn: AccessGuard | undefined) => { guard = fn; },
    onHealthy: (fn: (() => void) | undefined) => { onHealthy = fn; },
    advance: (ms: number) => { now += ms; monotonic += ms; },
    validate: () => store.validateTrainingJobLease(job, lease.token) };
}

test('ordinary guard runs one native validation and returns its original frozen Scope without writes', t => {
  const f = fixture(t), before = f.store.snapshot(), writes = f.writes(); let calls = 0, native: unknown;
  f.guard(operation => { calls++; const result = operation(); native = result; return result; });
  const result = f.validate(); f.guard(undefined);
  assert.equal(calls, 1); assert.equal(result, native); assert.ok(Object.isFrozen(result));
  assert.equal(result.id, f.scope.id); assert.equal(f.writes(), writes); assert.deepEqual(f.store.snapshot(), before);
});

test('native Store guard tail source revocation cannot return the old successful training lease check', t => {
  const f = fixture(t), job = structuredClone(f.job); let injections = 0;
  f.guard(operation => {
    const result = operation(); f.guard(undefined); injections++;
    f.store.revoke(f.scope, f.source); return result;
  });
  assert.throws(f.validate, code('TRAINING_LEASE_UNCONFIRMED'));
  assert.equal(injections, 1); assert.deepEqual(f.job, job);
  assert.throws(f.validate, code('JOB_NOT_PENDING'));
});

for (const change of ['consent', 'lease-replacement', 'read', 'failed-access', 'close'] as const) {
  test('native guard tail ' + change + ' invalidates the original successful training validation', t => {
    const f = fixture(t); let injections = 0;
    f.guard(operation => {
      const result = operation(); f.guard(undefined); injections++;
      if (change === 'consent') f.store.setLearningConsent(f.scope, false);
      if (change === 'lease-replacement') { f.advance(30001); f.store.claimLease(f.scope, f.job.id); }
      if (change === 'read') f.store.snapshot();
      if (change === 'failed-access') assert.throws(() => f.store.claimLease(f.scope, 'missing-synthetic-job'), code('JOB_NOT_FOUND'));
      if (change === 'close') f.close();
      return result;
    });
    assert.throws(f.validate, code('TRAINING_LEASE_UNCONFIRMED')); assert.equal(injections, 1);
    if (change === 'read' || change === 'failed-access') assert.equal(f.validate().id, f.scope.id);
    if (change === 'lease-replacement') assert.throws(f.validate, code('LEASE_LOST'));
  });
}

for (const mode of ['skip', 'copy', 'twice'] as const) {
  test('guard cannot ' + mode + ' the original native training validation result', t => {
    const f = fixture(t), previous = f.validate(); let bodies = 0;
    f.guard(<T>(operation: () => T): T => {
      if (mode === 'skip') return previous as T;
      const result = operation(); bodies++;
      if (mode === 'copy') return structuredClone(result);
      try { operation(); } catch { /* A guard cannot hide a second body execution. */ }
      bodies++; return result;
    });
    assert.throws(f.validate, code('TRAINING_LEASE_UNCONFIRMED')); f.guard(undefined);
    assert.equal(bodies, mode === 'skip' ? 0 : mode === 'copy' ? 1 : 2);
    assert.equal(f.validate().id, f.scope.id);
  });
}

test('guard cannot replace a failed original lease check with a prior successful Scope', t => {
  const f = fixture(t), previous = f.validate(); let errors = 0;
  f.guard(<T>(operation: () => T): T => {
    try { operation(); } catch (error) { assert.ok(code('LEASE_LOST')(error)); errors++; }
    return previous as T;
  });
  assert.throws(() => f.store.validateTrainingJobLease(f.job, 'wrong-synthetic-lease'), code('TRAINING_LEASE_UNCONFIRMED'));
  f.guard(undefined); assert.equal(errors, 1); assert.equal(f.validate().id, f.scope.id);
});

test('repeated operation refused before the native body cannot reuse its first successful Scope', t => {
  const f = fixture(t), job = structuredClone(f.job), token = f.lease.token, writes = f.writes();
  const refusal = Error('SYNTHETIC_HEALTH_REFUSED');
  let attempts = 0, healthRefusals = 0, native: unknown, returned: unknown, caught: unknown;
  f.guard(operation => {
    attempts++; const result = operation(); native = result;
    f.onHealthy(() => { healthRefusals++; throw refusal; });
    attempts++; assert.throws(operation, error => error === refusal);
    return result;
  });
  try { returned = f.validate(); } catch (error) { caught = error; } finally { f.guard(undefined); }
  assert.equal(attempts, 2); assert.equal(healthRefusals, 1); assert.ok(Object.isFrozen(native));
  assert.deepEqual(f.job, job); assert.equal(f.lease.token, token); assert.equal(f.writes(), writes);
  assert.equal((caught as { code?: string } | undefined)?.code, 'TRAINING_LEASE_UNCONFIRMED');
  assert.equal(returned, undefined);
  assert.throws(f.validate, error => error === refusal); assert.equal(healthRefusals, 2);
  f.onHealthy(undefined); assert.equal(f.validate().id, f.scope.id);
});

for (const nested of ['access', 'close'] as const) {
  test('swallowed ' + nested + ' reentry before the native body cannot replace the original access marker', t => {
    const f = fixture(t); let injections = 0;
    f.onHealthy(() => {
      f.onHealthy(undefined); injections++;
      assert.throws(() => nested === 'access' ? f.store.snapshot() : f.store.close(), code('DURABLE_ACCESS_BUSY'));
    });
    assert.throws(f.validate, code('TRAINING_LEASE_UNCONFIRMED'));
    assert.equal(injections, 1); assert.equal(f.validate().id, f.scope.id);
  });
}

test('a guard exception is preserved instead of becoming a confirmed native result', t => {
  const f = fixture(t), failure = Error('SYNTHETIC guard failure');
  f.guard(operation => { operation(); throw failure; });
  assert.throws(f.validate, error => error === failure); f.guard(undefined);
  assert.equal(f.validate().id, f.scope.id);
});

test('original native kind, input, lease and source checks still reject before any success', t => {
  const f = fixture(t), memoryJob = f.store.beginJob(f.scope, [f.source], 'memory');
  const memoryLease = f.store.claimLease(f.scope, memoryJob.id);
  assert.throws(() => f.store.validateTrainingJobLease(memoryJob, memoryLease.token), code('WRONG_JOB_KIND'));
  assert.throws(() => f.store.validateTrainingJobLease({ ...f.job, sourceRefs: [] }, f.lease.token), code('INVALID_INPUT'));
  assert.throws(() => f.store.validateTrainingJobLease(f.job, 'wrong-synthetic-lease'), code('LEASE_LOST'));
  f.advance(30001); assert.throws(f.validate, code('LEASE_EXPIRED'));
  f.store.revoke(f.scope, f.source); assert.throws(f.validate, code('JOB_NOT_PENDING'));
});
