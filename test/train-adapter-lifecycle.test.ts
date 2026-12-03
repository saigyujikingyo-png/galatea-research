import assert from 'node:assert/strict';
import { test, type TestContext } from 'node:test';
import { mkdtempSync, realpathSync, readFileSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import { MemoryStore } from '../src/store.ts';
import { TrainingJournal, TJ_DISK } from '../src/training-journal.ts';
import type { TrainingEvent } from '../src/training-journal-format.ts';
import { TrainingJournalError } from '../src/training-journal-format.ts';
import { OFFICIAL_TRAINING_BASE, plasticSnapshotDigest, trainingAdapterSnapshotDigest,
  trainingArtifactVersionDigest } from '../src/training-artifact-version.ts';
import type { TrainingVersionRequest } from '../src/training-artifact-version.ts';
import { SyntheticTrainAdapter } from '../src/train-adapter-lifecycle.ts';
import type { PrepareTrainingInput, SyntheticCheckpointInput, SyntheticTrainingOutcome,
  SyntheticTrainer, SyntheticTrainingPlan } from '../src/train-adapter-lifecycle.ts';

const h = (n: number) => n.toString(16).padStart(64, '0');
function deferred<T>() {
  let resolve!: (value: T) => void, reject!: (error: unknown) => void;
  const promise = new Promise<T>((a, b) => { resolve = a; reject = b; }); return { promise, resolve, reject };
}
async function tick() { await new Promise<void>(resolve => setImmediate(resolve)); }
function fixture(t: TestContext) {
  let now = 1000, monotonic = 0, writes = 0;
  const store = new MemoryStore(':memory:', { clock: { wall: () => now, monotonic: () => monotonic }, persist() { writes++; } });
  const scope = store.setLearningConsent(store.ensureScope({ tenantId: 'synthetic', subjectId: 'synthetic', personaId: 'synthetic', relationshipId: 'synthetic' }), true);
  const source = store.acceptEvent(scope, { source: 'synthetic', eventKey: 'source', evidence: {
    speakerId: 'synthetic', speakerRole: 'subject', mode: 'self_report', selectedText: 'SYNTHETIC fixture', occurredAt: null } });
  const job = store.beginJob(scope, [source], 'training'), lease = store.claimLease(scope, job.id);
  const directory = realpathSync(mkdtempSync(join(tmpdir(), 'train-adapter-lifecycle-')));
  const authority = { scopeId: scope.id, generation: String(scope.generation), consentRevision: String(scope.consentRevision),
    runtimeId: 'synthetic-runtime', now, expiresAt: 100000, read: true, write: true, export: true };
  const journal = TrainingJournal.create({ directory, journalId: 'synthetic-lifecycle', authority: () => authority });
  t.after(() => { journal.close(); store.close(); });
  const binding = { baseDigest: h(1), layoutDigest: h(2) };
  const rootData = { ...binding, weightsDigest: h(3), parentSnapshotDigest: null, absorbedAdapterDigest: null };
  const root = { ...rootData, digest: plasticSnapshotDigest(rootData) };
  const inputVersion: TrainingVersionRequest = { executionMode: 'SYNTHETIC_FIXTURE', operation: 'ACTIVATE',
    baseline: { ...binding, modelId: OFFICIAL_TRAINING_BASE, initialSnapshotDigest: root.digest },
    target: { ...binding, plasticSnapshotDigest: root.digest, adapterDigest: null }, current: null,
    snapshots: [root], adapters: [], revocations: [] };
  const input: PrepareTrainingInput = { executionMode: 'SYNTHETIC_FIXTURE', runId: 'synthetic-run', attemptId: 'synthetic-attempt',
    runnerId: 'synthetic-runner', job, leaseToken: lease.token, datasetDigest: h(4), splitDigest: h(5), tokenizerDigest: h(6),
    configDigest: h(7), evaluationPolicyDigest: h(8), plannedSteps: '3', inputVersion, outputKind: 'ADAPTER' };
  const aData = { ...binding, weightsDigest: h(9), plasticSnapshotDigest: root.digest, parentAdapterDigest: null };
  const adapter = { ...aData, digest: trainingAdapterSnapshotDigest(aData) };
  let checkpointValue: SyntheticCheckpointInput = { version: { ...inputVersion, current: inputVersion.target,
    target: { ...inputVersion.target, adapterDigest: adapter.digest }, adapters: [adapter] },
    parentVersionDigest: trainingArtifactVersionDigest(inputVersion.target), weightsDigest: adapter.weightsDigest,
    optimizerDigest: h(10), rngDigest: h(11), dataPositionDigest: h(12), completedSteps: '2',
    datasetDigest: input.datasetDigest, tokenizerDigest: input.tokenizerDigest, configDigest: input.configDigest };
  const started = deferred<void>(), result = deferred<{ outcome: SyntheticTrainingOutcome }>(), settled = deferred<void>();
  let submits = 0, cancels = 0, checkpoints = 0, onSubmit: (() => void) | undefined, onCheckpoint: (() => void) | undefined;
  let seen: SyntheticTrainingPlan | null = null;
  const trainer: SyntheticTrainer = { executionMode: 'SYNTHETIC_FIXTURE', runnerId: 'synthetic-runner', submit(plan) {
    submits++; seen = plan; onSubmit?.();
    return { started: started.promise, result: result.promise, settled: settled.promise,
      cancel() { cancels++; }, async checkpoint() { checkpoints++; onCheckpoint?.(); return checkpointValue; } };
  } };
  const lifecycle = () => new SyntheticTrainAdapter(store, journal, trainer);
  const prepareAndRun = () => { const owner = lifecycle(), prepared = owner.prepare(input), handle = owner.run(prepared); return { owner, prepared, handle }; };
  return { store, scope, source, job, lease, journal, directory, authority, input, trainer, started, result, settled,
    lifecycle, prepareAndRun, stats: () => ({ submits, cancels, checkpoints, seen, writes }),
    checkpointValue: () => checkpointValue, setCheckpoint: (v: SyntheticCheckpointInput) => { checkpointValue = v; },
    onSubmit: (fn: () => void) => { onSubmit = fn; }, onCheckpoint: (fn: () => void) => { onCheckpoint = fn; },
    advance: (ms: number) => { now += ms; monotonic += ms; authority.now = now; } };
}
const code = (wanted: string) => (error: unknown) => (error as { code?: string }).code === wanted;
function kinds(j: TrainingJournal) { return Array.from({ length: j.status().events }, (_, i) => j.readEvent(i + 1).event.kind); }

test('prepare freezes declarations, leaves Store and TJ0 unchanged, and does not submit', t => {
  const f = fixture(t), owner = f.lifecycle(), before = f.stats().writes;
  const prepared = owner.prepare(f.input);
  assert.equal(f.stats().writes, before); assert.equal(f.journal.status().events, 0); assert.equal(f.stats().submits, 0);
  assert.ok(Object.isFrozen(prepared)); f.input.job.sourceRefs.length = 0;
  const handle = owner.run(prepared); assert.equal(f.stats().submits, 1); assert.equal(handle.jobId, f.job.id);
  assert.equal(f.stats().seen!.job.sourceRefs.length, 1); assert.ok(Object.isFrozen(f.stats().seen!.inputVersion.snapshots));
  assert.ok(!('leaseToken' in f.stats().seen!)); assert.deepEqual(kinds(f.journal), ['INTENT']);
});

test('identical run reuses one handle; relabelled attempt and changed configuration cannot replay a job', t => {
  const f = fixture(t), { owner, prepared, handle } = f.prepareAndRun();
  assert.equal(owner.run(prepared), handle); assert.equal(owner.run(owner.prepare(f.input)), handle);
  for (const delta of [{ attemptId: 'another-attempt' }, { runId: 'another-run' }, { configDigest: h(90) }])
    assert.throws(() => owner.run(owner.prepare({ ...f.input, ...delta })), code('TA_CONFLICT'));
  assert.equal(f.stats().submits, 1); assert.equal(f.journal.status().events, 1);
  assert.throws(() => new SyntheticTrainAdapter(f.store, f.journal, f.trainer), code('TA_OWNER'));
});

test('INTENT is durable and original Store lease is rechecked before submit', t => {
  const f = fixture(t), append = f.journal.append.bind(f.journal), owner = f.lifecycle(), prepared = owner.prepare(f.input);
  f.journal.append = (raw, options) => { const receipt = append(raw, options); if (JSON.parse(raw).kind === 'INTENT') f.store.revoke(f.scope, f.source); return receipt; };
  const handle = owner.run(prepared);
  assert.equal(f.stats().submits, 0); assert.equal(owner.status(handle).state, 'REFUSED');
  assert.equal(owner.status(handle).physical, 'NOT_SUBMITTED'); assert.deepEqual(kinds(f.journal), ['INTENT', 'TERMINAL']);
});

for (const afterWrite of [false, true]) test('uncertain INTENT commit blocks submission and further jobs; afterWrite=' + afterWrite, t => {
  const f = fixture(t), append = f.journal.append.bind(f.journal), owner = f.lifecycle();
  f.journal.append = (raw, options) => { if (afterWrite) append(raw, options); throw new TrainingJournalError('TJ_COMMIT_UNKNOWN'); };
  const handle = owner.run(owner.prepare(f.input));
  assert.equal(owner.status(handle).state, 'UNKNOWN'); assert.equal(owner.status(handle).journalFenced, true);
  assert.equal(f.stats().submits, 0); assert.equal(owner.run(owner.prepare(f.input)), handle);
  const job = f.store.beginJob(f.scope, [f.source], 'training'), lease = f.store.claimLease(f.scope, job.id);
  assert.throws(() => owner.run(owner.prepare({ ...f.input, job, leaseToken: lease.token, attemptId: 'new-job' })), code('TA_JOURNAL_FENCED'));
});

test('submit throw after INTENT stays UNKNOWN and occupied, without a retry under another label', t => {
  const f = fixture(t); f.onSubmit(() => { assert.deepEqual(kinds(f.journal), ['INTENT']); throw Error('synthetic lost submit ACK'); });
  const { owner, prepared, handle } = f.prepareAndRun();
  assert.equal(owner.status(handle).state, 'UNKNOWN'); assert.equal(owner.status(handle).physical, 'HELD');
  assert.equal(owner.run(prepared), handle); assert.equal(f.stats().submits, 1);
  assert.throws(() => owner.run(owner.prepare({ ...f.input, attemptId: 'renamed' })), code('TA_CONFLICT'));
  const job = f.store.beginJob(f.scope, [f.source], 'training'), lease = f.store.claimLease(f.scope, job.id);
  assert.throws(() => owner.run(owner.prepare({ ...f.input, job, leaseToken: lease.token })), code('TA_OCCUPIED'));
});

test('lost started ACK cannot be repaired by a late completed result or physical settlement', async t => {
  const f = fixture(t), { owner, handle } = f.prepareAndRun(); f.started.reject(Error('synthetic ACK lost')); await tick();
  f.result.resolve({ outcome: 'COMPLETED' }); f.settled.resolve(); await tick();
  assert.equal(owner.status(handle).state, 'UNKNOWN'); assert.equal(owner.status(handle).physical, 'SETTLED');
  assert.equal(owner.status(handle).usable, false); assert.equal(f.journal.readAttempt(f.input.runId, f.input.attemptId).projection.state, 'UNKNOWN');
});

test('reopened INTENT and even COMPLETED history cannot prove physical release or authorize a fresh owner', t => {
  for (const completed of [false, true]) {
    const f = fixture(t);
    const append = (sequence: number, kind: TrainingEvent['kind'], data: TrainingEvent['data']) => f.journal.append(JSON.stringify({
      version: 1, executionMode: 'SYNTHETIC_FIXTURE', datasetOrigin: 'SYNTHETIC', runId: f.input.runId, attemptId: f.input.attemptId,
      runnerId: f.input.runnerId, jobId: f.job.id, eventId: 'prior-' + sequence, sequence: String(sequence), kind, data }));
    append(1, 'INTENT', { purpose: 'synthetic crash fixture', requestDigest: h(30), datasetDigest: f.input.datasetDigest,
      modelDigest: h(31), parentAttemptId: null, seed: null, plannedSteps: '3' });
    if (completed) { append(2, 'STARTED', {}); append(3, 'TERMINAL', { outcome: 'COMPLETED' }); }
    f.journal.close();
    const reopened = TrainingJournal.open({ directory: f.directory, journalId: 'synthetic-lifecycle', authority: () => f.authority });
    t.after(() => reopened.close());
    const owner = new SyntheticTrainAdapter(f.store, reopened, f.trainer);
    assert.equal(owner.recovery, 'UNKNOWN');
    Object.defineProperty(owner, 'recovery', { value: 'EMPTY' }); // A public observation cannot override the private gate.
    assert.throws(() => owner.run(owner.prepare({ ...f.input, attemptId: 'fresh-attempt' })), code('TA_RECOVERY_UNKNOWN'));
    assert.equal(f.stats().submits, 0);
  }
});

test('cancel is idempotent, late success stays UNKNOWN, and only settled releases the physical slot', async t => {
  const f = fixture(t), { owner, handle } = f.prepareAndRun(); f.started.resolve(); await tick();
  assert.equal(owner.status(handle).state, 'RUNNING'); owner.cancel(handle); owner.cancel(handle);
  assert.equal(f.stats().cancels, 1); assert.equal(owner.status(handle).state, 'UNKNOWN'); assert.equal(owner.status(handle).physical, 'HELD');
  f.result.resolve({ outcome: 'COMPLETED' }); await tick(); assert.equal(owner.status(handle).state, 'UNKNOWN');
  const job = f.store.beginJob(f.scope, [f.source], 'training'), lease = f.store.claimLease(f.scope, job.id);
  const next = owner.prepare({ ...f.input, job, leaseToken: lease.token, attemptId: 'second-job' });
  assert.throws(() => owner.run(next), code('TA_OCCUPIED')); f.settled.resolve(); await tick();
  assert.equal(owner.status(handle).physical, 'SETTLED'); owner.run(next); assert.equal(f.stats().submits, 2);
});

test('a rejected settlement promise cannot release a completed operation', async t => {
  const f = fixture(t), { owner, handle } = f.prepareAndRun(); f.started.resolve(); await tick();
  f.result.resolve({ outcome: 'COMPLETED' }); await tick(); f.settled.reject(Error('synthetic settlement unknown')); await tick();
  assert.equal(owner.status(handle).physical, 'HELD');
  const job = f.store.beginJob(f.scope, [f.source], 'training'), lease = f.store.claimLease(f.scope, job.id);
  assert.throws(() => owner.run(owner.prepare({ ...f.input, job, leaseToken: lease.token, attemptId: 'another' })), code('TA_OCCUPIED'));
});

for (const reason of ['source', 'consent', 'reconsent', 'purge', 'lease', 'exact-expiry'] as const) {
  test('prepare does not carry authority across later ' + reason + ' change', t => {
    const f = fixture(t), owner = f.lifecycle(), prepared = owner.prepare(f.input);
    if (reason === 'source') f.store.revoke(f.scope, f.source);
    if (reason === 'consent') f.store.setLearningConsent(f.scope, false);
    if (reason === 'reconsent') f.store.setLearningConsent(f.store.setLearningConsent(f.scope, false), true);
    if (reason === 'exact-expiry') f.advance(30000);
    if (reason === 'purge') f.store.purge(f.scope);
    if (reason === 'lease') { f.advance(30001); f.store.claimLease(f.scope, f.job.id); }
    assert.throws(() => owner.run(prepared)); assert.equal(f.stats().submits, 0); assert.equal(f.journal.status().events, 0);
  });
}

test('late completion after source revocation cancels once and cannot restore eligibility', async t => {
  const f = fixture(t), { owner, handle } = f.prepareAndRun(); f.started.resolve(); await tick();
  f.store.revoke(f.scope, f.source); f.result.resolve({ outcome: 'COMPLETED' }); await tick();
  assert.equal(owner.status(handle).state, 'UNKNOWN'); assert.equal(owner.status(handle).usable, false);
  assert.equal(f.stats().cancels, 1); assert.equal(owner.status(handle).physical, 'HELD');
  assert.throws(() => owner.checkpoint(handle), code('TA_CHECKPOINT_STATE'));
});

test('valid checkpoint is one frozen unauthenticated declaration, never registration or activation', async t => {
  const f = fixture(t), { owner, handle } = f.prepareAndRun(); f.started.resolve(); await tick();
  let registrations = 0, activations = 0;
  f.store.registerArtifact = () => { registrations++; throw Error('unexpected registration'); };
  f.store.activateArtifact = () => { activations++; throw Error('unexpected activation'); };
  const promise = owner.checkpoint(handle), same = owner.checkpoint(handle); assert.equal(promise, same);
  const c = await promise;
  assert.equal(c.assurance, 'NOT_AUTHENTICATED'); assert.equal(c.weights, 'NOT_VERIFIED'); assert.equal(c.resume, 'NOT_ADMITTED');
  assert.equal(c.snapshotConsistency, 'NOT_VERIFIED'); assert.equal(registrations, 0); assert.equal(activations, 0);
  assert.equal(c.requestDigest, handle.requestDigest); assert.equal(c.parentVersionDigest, trainingArtifactVersionDigest(f.input.inputVersion.target));
  assert.ok(Object.isFrozen(c.version.adapters)); assert.equal(f.stats().checkpoints, 1);
  assert.deepEqual(kinds(f.journal), ['INTENT', 'STARTED', 'ARTIFACT']);
  assert.equal(f.journal.readEvent(3).event.kind, 'ARTIFACT'); assert.equal(f.store.validateTrainingJobLease(f.job, f.lease.token).id, f.scope.id);
  f.result.resolve({ outcome: 'COMPLETED' }); await tick(); assert.equal(owner.status(handle).state, 'COMPLETED');
  assert.equal(owner.status(handle).physical, 'HELD'); assert.equal(f.journal.status().realTrainingPerformed, false);
});

for (const fault of ['missing-optimizer', 'missing-rng', 'missing-data-position', 'missing-effects', 'weights', 'parent', 'layout', 'dataset', 'steps', 'revoked'] as const) {
  test('checkpoint rejects ' + fault + ' without an ARTIFACT event or retry', async t => {
    const f = fixture(t), c = structuredClone(f.checkpointValue()) as unknown as Record<string, unknown>, version = f.checkpointValue().version;
    if (fault === 'missing-optimizer') delete c.optimizerDigest;
    if (fault === 'missing-rng') delete c.rngDigest;
    if (fault === 'missing-data-position') delete c.dataPositionDigest;
    if (fault === 'missing-effects') delete c.completedSteps;
    if (fault === 'weights') c.weightsDigest = h(80);
    if (fault === 'parent') c.parentVersionDigest = h(81);
    if (fault === 'layout') c.version = { ...version, target: { ...version.target, layoutDigest: h(82) } };
    if (fault === 'dataset') c.datasetDigest = h(83);
    if (fault === 'steps') c.completedSteps = '4';
    if (fault === 'revoked') c.version = { ...version, revocations: [{ kind: 'SNAPSHOT', digest: f.input.inputVersion.target.plasticSnapshotDigest }] };
    f.setCheckpoint(c as unknown as SyntheticCheckpointInput); const { owner, handle } = f.prepareAndRun(); f.started.resolve(); await tick();
    await assert.rejects(owner.checkpoint(handle)); await assert.rejects(owner.checkpoint(handle));
    assert.equal(f.stats().checkpoints, 1); assert.deepEqual(kinds(f.journal), ['INTENT', 'STARTED']);
  });
}

test('checkpoint completion after revocation is rejected even when metadata and hashes match', async t => {
  const f = fixture(t), { owner, handle } = f.prepareAndRun(); f.started.resolve(); await tick();
  f.onCheckpoint(() => f.store.revoke(f.scope, f.source));
  await assert.rejects(owner.checkpoint(handle), code('TA_CHECKPOINT_STATE'));
  assert.equal(owner.status(handle).state, 'UNKNOWN'); assert.ok(!kinds(f.journal).includes('ARTIFACT'));
});

test('training validator binds the stored kind, original refs and lease without executing input accessors', t => {
  const f = fixture(t), writes = f.stats().writes;
  assert.ok(Object.isFrozen(f.store.validateTrainingJobLease(f.job, f.lease.token))); assert.equal(f.stats().writes, writes);
  assert.throws(() => f.store.validateTrainingJobLease({ ...f.job, sourceRefs: [{ ...f.source, revision: f.source.revision + 1 }] }, f.lease.token), code('JOB_MISMATCH'));
  const memory = f.store.beginJob(f.scope, [f.source], 'memory'), lease = f.store.claimLease(f.scope, memory.id);
  assert.throws(() => f.store.validateTrainingJobLease(memory, lease.token), code('WRONG_JOB_KIND'));
  assert.throws(() => f.store.validateMemoryJobLease(f.job, f.lease.token), code('WRONG_JOB_KIND'));
  let calls = 0;
  const bad = { ...f.job, get sourceRefs() { calls++; return f.job.sourceRefs; } };
  assert.throws(() => f.store.validateTrainingJobLease(bad, f.lease.token)); assert.equal(calls, 0);
  const owner = f.lifecycle(), input = { ...f.input, get inputVersion() { calls++; return f.input.inputVersion; } };
  assert.throws(() => owner.prepare(input)); assert.equal(calls, 0); assert.equal(f.stats().submits, 0);
});

test('unrelated journal writes fence this owner rather than accepting an altered execution history', async t => {
  const f = fixture(t), { owner, handle } = f.prepareAndRun();
  const first = f.journal.readEvent(1).event;
  f.journal.append(JSON.stringify({ ...first, eventId: 'foreign-start', sequence: '2', kind: 'STARTED', data: {} }));
  f.started.resolve(); await tick();
  assert.equal(owner.status(handle).state, 'UNKNOWN'); assert.equal(owner.status(handle).journalFenced, true);
  assert.equal(f.stats().submits, 1); assert.ok(readFileSync(join(f.directory, TJ_DISK.archiveName)).length > 0);
});


test('snapshot checkpoint binds absorption to the exact input adapter and ancestor snapshot', async t => {
  const f = fixture(t), previous = f.checkpointValue().version, inputVersion = { ...previous, current: null };
  const data = { baseDigest: inputVersion.target.baseDigest, layoutDigest: inputVersion.target.layoutDigest,
    weightsDigest: h(70), parentSnapshotDigest: inputVersion.target.plasticSnapshotDigest, absorbedAdapterDigest: inputVersion.target.adapterDigest };
  const snapshot = { ...data, digest: plasticSnapshotDigest(data) };
  f.setCheckpoint({ ...f.checkpointValue(), weightsDigest: data.weightsDigest,
    parentVersionDigest: trainingArtifactVersionDigest(inputVersion.target), version: { ...inputVersion,
      current: inputVersion.target, snapshots: [...inputVersion.snapshots, snapshot],
      target: { ...inputVersion.target, plasticSnapshotDigest: snapshot.digest, adapterDigest: null } } });
  const owner = f.lifecycle(), handle = owner.run(owner.prepare({ ...f.input, inputVersion, outputKind: 'PLASTIC_SNAPSHOT' }));
  f.started.resolve(); await tick(); const c = await owner.checkpoint(handle);
  assert.equal(c.version.target.plasticSnapshotDigest, snapshot.digest); assert.equal(c.version.target.adapterDigest, null);
  assert.equal(c.weights, 'NOT_VERIFIED'); assert.equal(c.resume, 'NOT_ADMITTED');
});

test('inherited source revocation blocks a child training job without caller-supplied ref omissions', t => {
  const f = fixture(t), parent = f.store.registerArtifact(f.scope, f.job.id, f.lease.token, { sha256: h(65), implementation: 'synthetic-parent' });
  const other = f.store.acceptEvent(f.scope, { source: 'synthetic', eventKey: 'other', evidence: {
    speakerId: 'synthetic', speakerRole: 'subject', mode: 'self_report', selectedText: 'SYNTHETIC second source', occurredAt: null } });
  const job = f.store.beginJob(f.scope, [other], 'training', parent.id), lease = f.store.claimLease(f.scope, job.id);
  assert.equal(job.sourceRefs.length, 2);
  const owner = f.lifecycle(), prepared = owner.prepare({ ...f.input, job, leaseToken: lease.token });
  f.store.revoke(f.scope, f.source); assert.throws(() => owner.run(prepared)); assert.equal(f.stats().submits, 0);
});

test('lease expiry after start rejects late completion and preserves physical occupancy', async t => {
  const f = fixture(t), { owner, handle } = f.prepareAndRun(); f.started.resolve(); await tick();
  f.advance(30000); const replacement = f.store.claimLease(f.scope, f.job.id); f.result.resolve({ outcome: 'COMPLETED' }); await tick();
  assert.equal(owner.status(handle).state, 'UNKNOWN'); assert.equal(owner.status(handle).usable, false);
  assert.equal(owner.status(handle).physical, 'HELD'); assert.equal(f.stats().cancels, 1);
  owner.cancel(handle); f.settled.resolve(); await tick();
  assert.equal(f.store.validateTrainingJobLease(f.job, replacement.token).id, f.scope.id);
});

test('rejected result and cancel callback failure do not prove settlement', async t => {
  const f = fixture(t), original = f.trainer.submit;
  f.trainer.submit = plan => ({ ...original(plan), cancel() { throw Error('synthetic cancel transport failed'); } });
  const { owner, handle } = f.prepareAndRun(); f.started.resolve(); await tick();
  f.result.reject(Error('synthetic result lost')); await tick(); owner.cancel(handle); owner.cancel(handle);
  assert.equal(owner.status(handle).state, 'UNKNOWN'); assert.equal(owner.status(handle).physical, 'HELD');
});

test('authority lost at checkpoint journal append cannot return a newly usable declaration', async t => {
  const f = fixture(t), { owner, handle } = f.prepareAndRun(), append = f.journal.append.bind(f.journal);
  f.started.resolve(); await tick();
  f.journal.append = (raw, options) => { const receipt = append(raw, options); if (JSON.parse(raw).kind === 'ARTIFACT') f.store.revoke(f.scope, f.source); return receipt; };
  await assert.rejects(owner.checkpoint(handle), code('TA_CHECKPOINT_STATE'));
  assert.equal(owner.status(handle).usable, false); assert.equal(owner.status(handle).state, 'UNKNOWN');
});


test('synchronous reentry returns the consumed handle and cannot start a second job', async t => {
  const f = fixture(t), owner = f.lifecycle(), prepared = owner.prepare(f.input);
  const job = f.store.beginJob(f.scope, [f.source], 'training'), lease = f.store.claimLease(f.scope, job.id);
  const other = owner.prepare({ ...f.input, job, leaseToken: lease.token, attemptId: 'other' });
  let reentered: ReturnType<typeof owner.run> | null = null;
  f.onSubmit(() => {
    reentered = owner.run(prepared);
    assert.throws(() => owner.run(other), code('TA_REENTRANT'));
  });
  const handle = owner.run(prepared); assert.equal(reentered, handle);
  const repeats = await Promise.all([Promise.resolve().then(() => owner.run(prepared)), Promise.resolve().then(() => owner.run(prepared))]);
  assert.deepEqual(repeats, [handle, handle]); assert.equal(f.stats().submits, 1); assert.deepEqual(kinds(f.journal), ['INTENT']);
});

test('forged and cross-owner prepared or execution handles never authorize work', t => {
  const a = fixture(t), b = fixture(t), ownerA = a.lifecycle(), ownerB = b.lifecycle(), prepared = ownerA.prepare(a.input);
  assert.throws(() => ownerB.run(prepared), code('TA_HANDLE'));
  assert.throws(() => ownerA.run({ ...prepared }), code('TA_HANDLE'));
  const handle = ownerA.run(prepared);
  for (const foreign of [handle, { ...handle }]) {
    assert.throws(() => ownerB.cancel(foreign), code('TA_HANDLE'));
    assert.throws(() => ownerB.status(foreign), code('TA_HANDLE'));
    assert.throws(() => ownerB.checkpoint(foreign), code('TA_HANDLE'));
  }
  assert.equal(a.stats().submits, 1); assert.equal(b.stats().submits, 0); assert.equal(b.stats().cancels, 0);
});

test('COMPLETED holds occupancy; late duplicate settlement of A cannot release B', async t => {
  const f = fixture(t), original = f.trainer.submit;
  const bStarted = deferred<void>(), bResult = deferred<{ outcome: SyntheticTrainingOutcome }>(), bSettled = deferred<void>();
  f.trainer.submit = plan => { const op = original(plan); return f.stats().submits === 1 ? op : {
    ...op, started: bStarted.promise, result: bResult.promise, settled: bSettled.promise }; };
  const { owner, handle } = f.prepareAndRun(); f.started.resolve(); await tick();
  f.result.resolve({ outcome: 'COMPLETED' }); await tick();
  assert.equal(owner.status(handle).state, 'COMPLETED'); assert.equal(owner.status(handle).physical, 'HELD');
  const newPrepared = (attemptId: string) => {
    const job = f.store.beginJob(f.scope, [f.source], 'training'), lease = f.store.claimLease(f.scope, job.id);
    return owner.prepare({ ...f.input, job, leaseToken: lease.token, attemptId });
  };
  const next = newPrepared('B'); assert.throws(() => owner.run(next), code('TA_OCCUPIED'));
  f.settled.resolve(); await tick(); const b = owner.run(next); bStarted.resolve(); await tick();
  f.settled.resolve(); f.result.resolve({ outcome: 'COMPLETED' }); await tick();
  assert.equal(owner.status(b).physical, 'HELD'); assert.equal(owner.status(b).state, 'RUNNING');
  assert.throws(() => owner.run(newPrepared('C')), code('TA_OCCUPIED')); assert.equal(f.stats().submits, 2);
  bResult.resolve({ outcome: 'FAILED' }); bSettled.resolve(); await tick(); assert.equal(owner.status(b).physical, 'SETTLED');
});

test('individually valid hashes do not authenticate coherent checkpoint files or admit resume', async t => {
  const f = fixture(t); f.setCheckpoint({ ...f.checkpointValue(), optimizerDigest: h(95), rngDigest: h(96), dataPositionDigest: h(97) });
  const { owner, handle } = f.prepareAndRun(); f.started.resolve(); await tick();
  const receipt = await owner.checkpoint(handle);
  assert.equal(receipt.snapshotConsistency, 'NOT_VERIFIED'); assert.equal(receipt.resume, 'NOT_ADMITTED');
  assert.equal(receipt.weights, 'NOT_VERIFIED');
});


/** Construct the Store's real inheritance path; never fabricate a large positive job. */
function inheritedTrainingJob(f: ReturnType<typeof fixture>, count: number) {
  const sources = [f.source];
  for (let i = 1; i < count; i++) sources.push(f.store.acceptEvent(f.scope, {
    source: 'synthetic', eventKey: 'inherited-source-' + i, evidence: {
      speakerId: 'synthetic', speakerRole: 'subject', mode: 'self_report',
      selectedText: 'SYNTHETIC inherited source ' + i, occurredAt: null } }));
  let job = f.store.beginJob(f.scope, sources.slice(0, 32), 'training');
  let lease = f.store.claimLease(f.scope, job.id);
  assert.equal(f.store.validateTrainingJobLease(job, lease.token).id, f.scope.id);
  for (let offset = 32; offset < count; offset += 32) {
    const parent = f.store.registerArtifact(f.scope, job.id, lease.token,
      { sha256: h(1000 + offset), implementation: 'synthetic-inheritance-parent' });
    job = f.store.beginJob(f.scope, sources.slice(offset, offset + 32), 'training', parent.id);
    lease = f.store.claimLease(f.scope, job.id);
    assert.equal(f.store.validateTrainingJobLease(job, lease.token).id, f.scope.id);
  }
  assert.equal(job.sourceRefs.length, count);
  return { job, lease, sources };
}

for (const count of [33, 256]) test('training source closure accepts a native ' + count + '-ref inherited job through prepare/run', t => {
  const f = fixture(t), { job, lease } = inheritedTrainingJob(f, count), writes = f.stats().writes;
  assert.equal(f.store.validateTrainingJobLease(job, lease.token).id, f.scope.id);
  assert.equal(f.stats().writes, writes);
  const owner = f.lifecycle(), prepared = owner.prepare({ ...f.input, job, leaseToken: lease.token });
  assert.equal(f.stats().writes, writes); assert.equal(f.stats().submits, 0);
  owner.run(prepared); assert.equal(f.stats().submits, 1);
  assert.deepEqual(f.stats().seen!.job.sourceRefs.map(ref => [ref.id, ref.revision]),
    job.sourceRefs.map(ref => [ref.id, ref.revision]));
  assert.deepEqual(kinds(f.journal), ['INTENT']);
});

test('training source closure keeps the native 256 cap and allows overlapping parent/direct refs without growth', t => {
  const f = fixture(t), { job, lease } = inheritedTrainingJob(f, 256);
  const extra = f.store.acceptEvent(f.scope, { source: 'synthetic', eventKey: 'source-257', evidence: {
    speakerId: 'synthetic', speakerRole: 'subject', mode: 'self_report', selectedText: 'SYNTHETIC overflow', occurredAt: null } });
  assert.throws(() => f.store.validateTrainingJobLease({ ...job, sourceRefs: [...job.sourceRefs, extra] }, lease.token), code('INVALID_INPUT'));
  assert.equal(f.store.validateTrainingJobLease(job, lease.token).id, f.scope.id);
  const parent = f.store.registerArtifact(f.scope, job.id, lease.token, { sha256: h(2000), implementation: 'synthetic-256-parent' });
  assert.throws(() => f.store.beginJob(f.scope, [extra], 'training', parent.id), code('DEPENDENCY_LIMIT'));
  const overlap = f.store.beginJob(f.scope, [job.sourceRefs[0]!], 'training', parent.id);
  const overlapLease = f.store.claimLease(f.scope, overlap.id);
  assert.equal(overlap.sourceRefs.length, 256);
  assert.equal(f.store.validateTrainingJobLease(overlap, overlapLease.token).id, f.scope.id);
  const owner = f.lifecycle(); owner.run(owner.prepare({ ...f.input, job: overlap, leaseToken: overlapLease.token }));
  assert.equal(f.stats().submits, 1);
});

test('training source closure rejects duplicates, missing refs and changed order/revisions against a native inherited row', t => {
  const f = fixture(t), { job, lease } = inheritedTrainingJob(f, 33);
  for (const duplicate of [job.sourceRefs[32]!, { ...job.sourceRefs[32]!, revision: job.sourceRefs[32]!.revision + 1 }])
    assert.throws(() => f.store.validateTrainingJobLease({ ...job, sourceRefs: [...job.sourceRefs, duplicate] }, lease.token), code('INVALID_INPUT'));
  assert.throws(() => f.store.validateTrainingJobLease({ ...job, sourceRefs: [] }, lease.token), code('INVALID_INPUT'));
  assert.throws(() => f.store.validateTrainingJobLease({ ...job, sourceRefs: job.sourceRefs.slice(0, 32) }, lease.token), code('JOB_MISMATCH'));
  const reversed = [...job.sourceRefs].reverse();
  assert.throws(() => f.store.validateTrainingJobLease({ ...job, sourceRefs: reversed }, lease.token), code('JOB_MISMATCH'));
  const revised = job.sourceRefs.map((ref, i) => i === 32 ? { ...ref, revision: ref.revision + 1 } : ref);
  assert.throws(() => f.store.validateTrainingJobLease({ ...job, sourceRefs: revised }, lease.token), code('JOB_MISMATCH'));
  const invalid = job.sourceRefs.map((ref, i) => i === 32 ? { ...ref, revision: 0 } : ref);
  assert.throws(() => f.store.validateTrainingJobLease({ ...job, sourceRefs: invalid }, lease.token), code('INVALID_INPUT'));
  assert.equal(f.store.validateTrainingJobLease(job, lease.token).id, f.scope.id); assert.equal(f.stats().submits, 0);
});

test('training source closure leaves direct training/memory inputs and memory guard at 32 refs', t => {
  const f = fixture(t), { sources } = inheritedTrainingJob(f, 33);
  for (const kind of ['training', 'memory'] as const) {
    const job = f.store.beginJob(f.scope, sources.slice(0, 32), kind), lease = f.store.claimLease(f.scope, job.id);
    if (kind === 'training') assert.equal(f.store.validateTrainingJobLease(job, lease.token).id, f.scope.id);
    else {
      assert.equal(f.store.validateMemoryJobLease(job, lease.token).id, f.scope.id);
      assert.throws(() => f.store.validateMemoryJobLease({ ...job, sourceRefs: sources }, lease.token), code('INVALID_INPUT'));
    }
    assert.throws(() => f.store.beginJob(f.scope, sources, kind), code('INVALID_INPUT'));
    assert.throws(() => f.store.beginJob(f.scope, [sources[0]!, sources[0]!], kind), code('INVALID_INPUT'));
  }
});

test('training source closure preserves revocation checks beyond the direct 32-ref range', t => {
  const f = fixture(t), { job, lease } = inheritedTrainingJob(f, 33), owner = f.lifecycle();
  const prepared = owner.prepare({ ...f.input, job, leaseToken: lease.token });
  f.store.revoke(f.scope, job.sourceRefs[32]!);
  assert.throws(() => f.store.validateTrainingJobLease(job, lease.token));
  assert.throws(() => owner.run(prepared)); assert.equal(f.stats().submits, 0); assert.equal(f.journal.status().events, 0);
});
