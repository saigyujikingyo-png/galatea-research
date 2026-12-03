import assert from 'node:assert/strict';
import { test, type TestContext } from 'node:test';
import { mkdtempSync, realpathSync, readFileSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import { MemoryStore } from '../src/store.ts';
import { TrainingJournal, TJ_DISK } from '../src/training-journal.ts';
import { TrainingJournalError, type TrainingEvent } from '../src/training-journal-format.ts';
import { OFFICIAL_TRAINING_BASE, plasticSnapshotDigest, trainingAdapterSnapshotDigest,
  trainingArtifactVersionDigest, inspectVersionedTrainingActivationAdmission } from '../src/training-artifact-version.ts';
import type { TrainingVersionRequest } from '../src/training-artifact-version.ts';
import { SyntheticTrainAdapter } from '../src/train-adapter-lifecycle.ts';
import type { PrepareTrainingInput, SyntheticCheckpoint, SyntheticCheckpointInput,
  SyntheticTrainingOutcome } from '../src/train-adapter-lifecycle.ts';

const h = (n: number) => n.toString(16).padStart(64, '0');
const code = (wanted: string) => (error: unknown) => (error as { code?: string }).code === wanted;
function deferred<T>() {
  let resolve!: (value: T) => void, reject!: (error: unknown) => void;
  const promise = new Promise<T>((a, b) => { resolve = a; reject = b; }); return { promise, resolve, reject };
}
async function tick() { await new Promise<void>(resolve => setImmediate(resolve)); }
function events(journal: TrainingJournal) {
  return Array.from({ length: journal.status().events }, (_, i) => journal.readEvent(i + 1).event);
}
function fixture(t: TestContext, outputKind: PrepareTrainingInput['outputKind'] = 'ADAPTER') {
  let now = 1000, monotonic = 0, writes = 0, submits = 0, cancels = 0, checkpoints = 0;
  let onAccess: (() => void) | undefined, onAccessReturn: (() => void) | undefined;
  const store = new MemoryStore(':memory:', { clock: { wall: () => now, monotonic: () => monotonic },
    persist() { writes++; }, aroundAccess(operation) { onAccess?.(); const result = operation(); onAccessReturn?.(); return result; } });
  const scope = store.setLearningConsent(store.ensureScope({ tenantId: 'synthetic', subjectId: 'synthetic',
    personaId: 'synthetic', relationshipId: 'synthetic' }), true);
  const source = store.acceptEvent(scope, { source: 'synthetic', eventKey: 'source', evidence: {
    speakerId: 'synthetic', speakerRole: 'subject', mode: 'self_report', selectedText: 'SYNTHETIC fixture', occurredAt: null } });
  const job = store.beginJob(scope, [source], 'training'), lease = store.claimLease(scope, job.id);
  const directory = realpathSync(mkdtempSync(join(tmpdir(), 'train-adapter-version-export-')));
  const authority = { scopeId: scope.id, generation: String(scope.generation), consentRevision: String(scope.consentRevision),
    runtimeId: 'synthetic-runtime', now, expiresAt: 100000, read: true, write: true, export: true };
  let onAuthority: (() => void) | undefined;
  const journal = TrainingJournal.create({ directory, journalId: 'synthetic-version-export',
    authority: () => { onAuthority?.(); return authority; } });
  t.after(() => { journal.close(); store.close(); });
  const binding = { baseDigest: h(1), layoutDigest: h(2) };
  const rootData = { ...binding, weightsDigest: h(3), parentSnapshotDigest: null, absorbedAdapterDigest: null };
  const root = { ...rootData, digest: plasticSnapshotDigest(rootData) };
  const adapterData = { ...binding, weightsDigest: h(outputKind === 'ADAPTER' ? 9 : 13),
    plasticSnapshotDigest: root.digest, parentAdapterDigest: null };
  const adapter = { ...adapterData, digest: trainingAdapterSnapshotDigest(adapterData) };
  const inputVersion: TrainingVersionRequest = { executionMode: 'SYNTHETIC_FIXTURE', operation: 'ACTIVATE',
    baseline: { ...binding, modelId: OFFICIAL_TRAINING_BASE, initialSnapshotDigest: root.digest },
    target: { ...binding, plasticSnapshotDigest: root.digest, adapterDigest: outputKind === 'ADAPTER' ? null : adapter.digest },
    current: null, snapshots: [root], adapters: outputKind === 'ADAPTER' ? [] : [adapter], revocations: [] };
  const input: PrepareTrainingInput = { executionMode: 'SYNTHETIC_FIXTURE', runId: 'synthetic-run', attemptId: 'synthetic-attempt',
    runnerId: 'synthetic-runner', job, leaseToken: lease.token, datasetDigest: h(4), splitDigest: h(5), tokenizerDigest: h(6),
    configDigest: h(7), evaluationPolicyDigest: h(8), plannedSteps: '3', inputVersion, outputKind };
  const snapshotData = { ...binding, weightsDigest: h(9), parentSnapshotDigest: root.digest, absorbedAdapterDigest: adapter.digest };
  const snapshot = { ...snapshotData, digest: plasticSnapshotDigest(snapshotData) };
  const version: TrainingVersionRequest = { ...inputVersion, current: inputVersion.target,
    ...(outputKind === 'ADAPTER' ? { target: { ...inputVersion.target, adapterDigest: adapter.digest }, adapters: [adapter] }
      : { target: { ...inputVersion.target, plasticSnapshotDigest: snapshot.digest, adapterDigest: null }, snapshots: [root, snapshot] }) };
  const checkpointInput: SyntheticCheckpointInput = { version,
    parentVersionDigest: trainingArtifactVersionDigest(inputVersion.target), weightsDigest: h(9),
    optimizerDigest: h(10), rngDigest: h(11), dataPositionDigest: h(12), completedSteps: '2',
    datasetDigest: input.datasetDigest, tokenizerDigest: input.tokenizerDigest, configDigest: input.configDigest };
  const started = deferred<void>(), result = deferred<{ outcome: SyntheticTrainingOutcome }>(), settled = deferred<void>();
  const owner = new SyntheticTrainAdapter(store, journal, { executionMode: 'SYNTHETIC_FIXTURE', runnerId: input.runnerId,
    submit() { submits++; return { started: started.promise, result: result.promise, settled: settled.promise,
      cancel() { cancels++; }, async checkpoint() { checkpoints++; return checkpointInput; } }; } });
  const prepared = owner.prepare(input), handle = owner.run(prepared);
  return { store, scope, source, job, lease, journal, directory, authority, input, owner, prepared, handle,
    started, result, settled, stats: () => ({ writes, submits, cancels, checkpoints }),
    onAuthority: (fn: (() => void) | undefined) => { onAuthority = fn; },
    onAccess: (fn: (() => void) | undefined) => { onAccess = fn; },
    onAccessReturn: (fn: (() => void) | undefined) => { onAccessReturn = fn; },
    advance: (ms: number) => { now += ms; monotonic += ms; authority.now = now; } };
}
type Fixture = ReturnType<typeof fixture>;
async function checkpoint(f: Fixture) {
  f.started.resolve(); await tick(); return f.owner.checkpoint(f.handle);
}
async function complete(f: Fixture, outcome: SyntheticTrainingOutcome = 'COMPLETED') {
  f.result.resolve({ outcome }); f.settled.resolve(); await tick();
}
function consumerAppend(f: Fixture, kind: TrainingEvent['kind'], data: TrainingEvent['data']) {
  const sequence = String(BigInt(f.journal.readAttempt(f.input.runId, f.input.attemptId).projection.sequence) + 1n);
  const eventId = 'synthetic-consumer-' + sequence;
  f.journal.append(JSON.stringify({ version: 1, executionMode: 'SYNTHETIC_FIXTURE', datasetOrigin: 'SYNTHETIC',
    runId: f.input.runId, attemptId: f.input.attemptId, runnerId: f.input.runnerId, jobId: f.job.id,
    sequence, eventId, kind, data }));
  return eventId;
}
function assertUnchanged(f: Fixture, before: TrainingEvent[]) { assert.deepEqual(events(f.journal), before); }

for (const kind of ['ADAPTER', 'PLASTIC_SNAPSHOT'] as const) {
  test(kind + ': original owner exports once, then hands off explicit registration and declaration inspection', async t => {
    const f = fixture(t, kind), c = await checkpoint(f), archivePath = join(f.directory, TJ_DISK.archiveName);
    const register = f.store.registerArtifact.bind(f.store); let registrations = 0, activations = 0;
    f.store.registerArtifact = (...args) => { registrations++; return register(...args); };
    f.store.activateArtifact = () => { activations++; throw Error('activation forbidden in declaration fixture'); };
    const running = events(f.journal);
    assert.throws(() => f.owner.exportVersionCandidate(f.handle, c), code('TA_EXPORT_STATE'));
    assertUnchanged(f, running);
    f.result.resolve({ outcome: 'COMPLETED' }); await tick();
    const held = events(f.journal);
    assert.equal(f.owner.status(f.handle).physical, 'HELD');
    assert.throws(() => f.owner.exportVersionCandidate(f.handle, c), code('TA_EXPORT_STATE'));
    assertUnchanged(f, held);
    f.settled.resolve(); await tick();
    const image = f.store.snapshot(), archive = readFileSync(archivePath), writes = f.stats().writes;
    const candidate = f.owner.exportVersionCandidate(f.handle, c);
    assert.equal(candidate.checkpoint, c); assert.equal(candidate.versionRequest, c.version);
    assert.equal(candidate.manifest.sha256, c.versionDigest); assert.notEqual(c.versionDigest, c.checkpointDigest);
    assert.deepEqual(candidate.manifest, { sha256: c.versionDigest, implementation: 'synthetic-train-adapter' });
    assert.equal(candidate.executionMode, 'SYNTHETIC_FIXTURE'); assert.equal(candidate.assurance, 'NOT_AUTHENTICATED');
    assert.equal(candidate.weights, 'NOT_VERIFIED'); assert.equal(candidate.admission, 'UNCONFIRMED');
    assert.equal(candidate.activation, 'NOT_PERFORMED'); assert.equal(c.snapshotConsistency, 'NOT_VERIFIED');
    assert.equal(c.completedSteps, '2'); assert.equal(c.resume, 'NOT_ADMITTED');
    for (const value of [candidate, candidate.manifest, c, c.version, c.version.target, c.version.snapshots])
      assert.ok(Object.isFrozen(value));
    assert.deepEqual(f.store.snapshot(), image); assert.equal(f.stats().writes, writes);
    assert.equal(registrations, 0); assert.equal(activations, 0);
    const after = events(f.journal);
    assert.deepEqual(after.slice(0, -1), held);
    assert.deepEqual(after.at(-1), { version: 1, executionMode: 'SYNTHETIC_FIXTURE', datasetOrigin: 'SYNTHETIC',
      runId: f.input.runId, attemptId: f.input.attemptId, runnerId: f.input.runnerId, jobId: f.job.id,
      eventId: 'train-adapter-5', sequence: '5', kind: 'ARTIFACT',
      data: { artifactDigest: c.versionDigest, artifactKind: 'EXPORT' } });
    assert.deepEqual(readFileSync(archivePath).subarray(0, archive.length), archive);
    assert.equal(f.owner.exportVersionCandidate(f.handle, c), candidate); assertUnchanged(f, after);
    assert.equal(f.stats().submits, 1); assert.equal(f.stats().checkpoints, 1);
    assert.equal(f.owner.status(f.handle).usable, true);

    // Explicit synthetic consumer actions, not performed by the exporter or by a new owner.
    const receipt = f.store.registerArtifact(f.scope, f.job.id, f.lease.token, candidate.manifest);
    assert.equal(registrations, 1);
    assert.throws(() => f.owner.exportVersionCandidate(f.handle, c), code('TA_EXPORT_STATE'));
    assert.equal(f.owner.status(f.handle).usable, false); assertUnchanged(f, after);
    consumerAppend(f, 'RELOAD', { artifactDigest: candidate.manifest.sha256, result: 'PASS' });
    const evaluationId = consumerAppend(f, 'EVALUATION', { artifactDigest: candidate.manifest.sha256,
      policyDigest: f.input.evaluationPolicyDigest, result: 'PASS', metrics: [] });
    const projection = f.journal.readAttempt(f.input.runId, f.input.attemptId).projection;
    const request = { candidate: { runId: f.input.runId, attemptId: f.input.attemptId, runnerId: f.input.runnerId,
      sequence: projection.sequence, job: f.job, receipt, manifest: candidate.manifest,
      expectedIntent: { requestDigest: f.handle.requestDigest, datasetDigest: f.input.datasetDigest,
        modelDigest: f.prepared.inputVersionDigest } }, parent: null,
      evaluation: { eventId: evaluationId, policyDigest: f.input.evaluationPolicyDigest }, expectedRun: f.store.beginRun(f.scope) };
    const beforeInspection = f.store.snapshot(), history = readFileSync(archivePath), inspectionWrites = f.stats().writes;
    const report = inspectVersionedTrainingActivationAdmission(f.store, f.journal, request, candidate.versionRequest);
    assert.deepEqual(report, { review: 'REVIEWABLE_DECLARATIONS', admission: 'UNCONFIRMED', code: 'TRUSTED_BINDINGS_REQUIRED',
      assurance: 'NOT_AUTHENTICATED', activation: 'NOT_PERFORMED' });
    assert.deepEqual(f.store.snapshot(), beforeInspection); assert.deepEqual(readFileSync(archivePath), history);
    assert.equal(f.stats().writes, inspectionWrites); assert.equal(registrations, 1); assert.equal(activations, 0);
    assert.equal(projection.state, 'COMPLETED'); assert.equal(projection.activation, 'NOT_ACTIVE');
    assert.throws(() => f.store.beginRun(f.scope, receipt.id), /ARTIFACT_NOT_ACTIVE/);
    assert.throws(() => f.owner.exportVersionCandidate(f.handle, c), code('TA_EXPORT_STATE'));
    assert.deepEqual(readFileSync(archivePath), history); assert.equal(f.stats().checkpoints, 1);
  });
}

test('copies, proxies and foreign owner identities cannot replace the exact original objects', async t => {
  const f = fixture(t), other = fixture(t), c = await checkpoint(f), foreign = await checkpoint(other);
  await complete(f); await complete(other); const before = events(f.journal); let traps = 0;
  const proxy = new Proxy(c, { get() { traps++; throw Error('must not inspect foreign object'); } });
  for (const bad of [structuredClone(c), { ...c }, foreign, proxy])
    assert.throws(() => f.owner.exportVersionCandidate(f.handle, bad), code('TA_CHECKPOINT_OWNER'));
  for (const bad of [{ ...f.handle }, other.handle])
    assert.throws(() => f.owner.exportVersionCandidate(bad, c), code('TA_HANDLE'));
  assert.equal(traps, 0); assertUnchanged(f, before);
  assert.equal(f.owner.exportVersionCandidate(f.handle, c).checkpoint, c); assert.equal(f.stats().checkpoints, 1);
});

test('another attempt in the same owner cannot lend its checkpoint', async t => {
  const f = fixture(t), first = await checkpoint(f); await complete(f);
  const job = f.store.beginJob(f.scope, [f.source], 'training'), lease = f.store.claimLease(f.scope, job.id);
  const handle = f.owner.run(f.owner.prepare({ ...f.input, job, leaseToken: lease.token, attemptId: 'second-attempt' }));
  await tick(); const second = await f.owner.checkpoint(handle), before = events(f.journal);
  assert.throws(() => f.owner.exportVersionCandidate(handle, first), code('TA_CHECKPOINT_OWNER'));
  assert.throws(() => f.owner.exportVersionCandidate(f.handle, second), code('TA_CHECKPOINT_OWNER'));
  assertUnchanged(f, before);
  assert.equal(f.owner.exportVersionCandidate(handle, second).checkpoint.jobId, job.id);
});

test('missing checkpoint cannot trigger an implicit checkpoint request', async t => {
  const f = fixture(t); f.started.resolve(); await tick(); await complete(f); const before = events(f.journal);
  assert.throws(() => f.owner.exportVersionCandidate(f.handle, null as unknown as SyntheticCheckpoint), code('TA_CHECKPOINT_OWNER'));
  assert.equal(f.stats().checkpoints, 0); assertUnchanged(f, before);
});

for (const outcome of ['FAILED', 'ABORTED', 'UNKNOWN'] as const) {
  test(outcome + ' with physical settlement cannot export', async t => {
    const f = fixture(t), c = await checkpoint(f); await complete(f, outcome); const before = events(f.journal);
    assert.throws(() => f.owner.exportVersionCandidate(f.handle, c), code('TA_EXPORT_STATE'));
    assertUnchanged(f, before); assert.equal(f.owner.status(f.handle).state, outcome);
  });
}
test('cancel before or after completion cannot export, even after physical settlement', async t => {
  for (const afterCompletion of [false, true]) {
    const f = fixture(t), c = await checkpoint(f);
    if (afterCompletion) { f.result.resolve({ outcome: 'COMPLETED' }); await tick(); }
    f.owner.cancel(f.handle); await complete(f); const before = events(f.journal);
    assert.throws(() => f.owner.exportVersionCandidate(f.handle, c), code('TA_EXPORT_STATE'));
    assertUnchanged(f, before); assert.equal(f.owner.status(f.handle).state, afterCompletion ? 'COMPLETED' : 'UNKNOWN');
    assert.equal(f.owner.status(f.handle).physical, 'SETTLED'); assert.equal(f.stats().cancels, 1);
  }
});
test('a rejected settlement never becomes an exportable physical release', async t => {
  const f = fixture(t), c = await checkpoint(f); f.result.resolve({ outcome: 'COMPLETED' }); await tick();
  f.settled.reject(Error('synthetic lost settlement')); await tick(); const before = events(f.journal);
  assert.throws(() => f.owner.exportVersionCandidate(f.handle, c), code('TA_EXPORT_STATE'));
  assertUnchanged(f, before); assert.equal(f.owner.status(f.handle).physical, 'HELD');
});

for (const cached of [false, true]) for (const reason of ['source', 'consent', 'lease-expiry', 'lease-replacement'] as const) {
  test(`original ${reason} loss refuses export, cached=${cached}`, async t => {
    const f = fixture(t), c = await checkpoint(f); await complete(f);
    if (cached) f.owner.exportVersionCandidate(f.handle, c);
    if (reason === 'source') f.store.revoke(f.scope, f.source);
    if (reason === 'consent') f.store.setLearningConsent(f.scope, false);
    if (reason.startsWith('lease')) f.advance(30001);
    if (reason === 'lease-replacement') f.store.claimLease(f.scope, f.job.id);
    const before = events(f.journal);
    assert.throws(() => f.owner.exportVersionCandidate(f.handle, c), code('TA_EXPORT_STATE'));
    assertUnchanged(f, before); assert.equal(f.owner.status(f.handle).state, 'COMPLETED');
    assert.equal(f.stats().checkpoints, 1);
  });
}

for (const cached of [false, true]) {
  test(`external declarations fence original owner instead of being adopted, cached=${cached}`, async t => {
    const f = fixture(t), c = await checkpoint(f); await complete(f);
    if (cached) {
      f.owner.exportVersionCandidate(f.handle, c);
      consumerAppend(f, 'RELOAD', { artifactDigest: c.versionDigest, result: 'PASS' });
    } else consumerAppend(f, 'ARTIFACT', { artifactDigest: c.versionDigest, artifactKind: 'EXPORT' });
    const before = events(f.journal);
    assert.throws(() => f.owner.exportVersionCandidate(f.handle, c), code('TA_JOURNAL_FENCED'));
    assert.throws(() => f.owner.exportVersionCandidate(f.handle, c), code('TA_EXPORT_STATE'));
    assert.equal(f.owner.status(f.handle).journalFenced, true); assertUnchanged(f, before);
  });
  test(`unavailable journal cannot be bypassed by candidate cache, cached=${cached}`, async t => {
    const f = fixture(t), c = await checkpoint(f); await complete(f);
    if (cached) f.owner.exportVersionCandidate(f.handle, c);
    const path = join(f.directory, TJ_DISK.archiveName), before = readFileSync(path);
    f.authority.read = false;
    assert.throws(() => f.owner.exportVersionCandidate(f.handle, c), code('TJ_AUTHORITY'));
    f.authority.read = true;
    assert.throws(() => f.owner.exportVersionCandidate(f.handle, c), code('TA_EXPORT_STATE'));
    assert.equal(f.owner.status(f.handle).journalFenced, true); assert.deepEqual(readFileSync(path), before);
  });
}

for (const afterWrite of [false, true]) {
  test(`uncertain EXPORT keeps original completed history and cannot retry, afterWrite=${afterWrite}`, async t => {
    const f = fixture(t), c = await checkpoint(f); await complete(f);
    const before = events(f.journal), append = f.journal.append.bind(f.journal); let injections = 0;
    f.journal.append = (raw, options) => {
      const event = JSON.parse(raw) as TrainingEvent;
      if (event.kind === 'ARTIFACT' && event.data.artifactKind === 'EXPORT') {
        injections++; if (afterWrite) append(raw, options); throw new TrainingJournalError('TJ_COMMIT_UNKNOWN');
      }
      return append(raw, options);
    };
    assert.throws(() => f.owner.exportVersionCandidate(f.handle, c), code('TJ_COMMIT_UNKNOWN'));
    assert.throws(() => f.owner.exportVersionCandidate(f.handle, c), code('TA_EXPORT_STATE'));
    assert.equal(injections, 1); assert.equal(f.stats().checkpoints, 1);
    const after = events(f.journal);
    assert.equal(after.length - before.length, afterWrite ? 1 : 0); assert.deepEqual(after.slice(0, before.length), before);
    assert.equal(f.owner.status(f.handle).state, 'COMPLETED'); assert.equal(f.owner.status(f.handle).journalFenced, true);
  });
}
for (const cached of [false, true]) {
  test(`final journal authority callback revocation refuses a candidate, cached=${cached}`, async t => {
    const f = fixture(t), c = await checkpoint(f); await complete(f);
    if (cached) f.owner.exportVersionCandidate(f.handle, c);
    const before = events(f.journal), path = join(f.directory, TJ_DISK.archiveName), archive = readFileSync(path);
    // Real TrainingJournal authority callbacks: cached read entry, or the
    // post-append read entry. No replacement journal methods or fake Store.
    const revokeAt = cached ? 1 : 8; let authorityCalls = 0, revocations = 0;
    f.onAuthority(() => {
      if (++authorityCalls === revokeAt) { revocations++; f.store.revoke(f.scope, f.source); }
    });
    try { assert.throws(() => f.owner.exportVersionCandidate(f.handle, c), code('TA_EXPORT_STATE')); }
    finally { f.onAuthority(undefined); }
    assert.equal(revocations, 1); assert.ok(authorityCalls >= revokeAt);
    assert.throws(() => f.store.validateTrainingJobLease(f.job, f.lease.token), code('JOB_NOT_PENDING'));
    const after = events(f.journal);
    assert.equal(after.length - before.length, cached ? 0 : 1); assert.deepEqual(after.slice(0, before.length), before);
    assert.deepEqual(readFileSync(path).subarray(0, archive.length), archive);
    assert.equal(after.filter(event => event.kind === 'ARTIFACT' && event.data.artifactKind === 'EXPORT').length, 1);
    assert.deepEqual(after.filter(event => event.kind === 'TERMINAL').map(event => event.data.outcome), ['COMPLETED']);
    assert.throws(() => f.owner.exportVersionCandidate(f.handle, c), code('TA_EXPORT_STATE'));
    assertUnchanged(f, after); assert.equal(f.stats().checkpoints, 1); assert.equal(f.stats().submits, 1);
    assert.equal(f.owner.status(f.handle).state, 'COMPLETED'); assert.equal(f.owner.status(f.handle).usable, false);
  });
}
for (const cached of [false, true]) {
  test(`final Store access guard journal append refuses a candidate immediately, cached=${cached}`, async t => {
    const f = fixture(t), c = await checkpoint(f); await complete(f);
    if (cached) f.owner.exportVersionCandidate(f.handle, c);
    const before = events(f.journal), path = join(f.directory, TJ_DISK.archiveName), archive = readFileSync(path);
    let accesses = 0, injections = 0, authorityCalls = 0, authorityAtInjection = 0;
    f.onAuthority(() => { authorityCalls++; });
    f.onAccess(() => {
      if (++accesses === (cached ? 2 : 4)) {
        f.onAccess(undefined); injections++; authorityAtInjection = authorityCalls;
        consumerAppend(f, 'RELOAD', { artifactDigest: c.versionDigest, result: 'PASS' });
      }
    });
    try { assert.throws(() => f.owner.exportVersionCandidate(f.handle, c), code('TA_JOURNAL_FENCED')); }
    finally { f.onAccess(undefined); f.onAuthority(undefined); }
    assert.equal(injections, 1); assert.equal(accesses, cached ? 2 : 4);
    assert.equal(authorityAtInjection, cached ? 2 : 9);
    assert.equal(f.store.validateTrainingJobLease(f.job, f.lease.token).id, f.scope.id);
    const status = f.owner.status(f.handle), after = events(f.journal);
    assert.equal(status.journalFenced, true); assert.equal(status.usable, false); assert.equal(status.state, 'COMPLETED');
    assert.equal(after.length - before.length, cached ? 1 : 2); assert.deepEqual(after.slice(0, before.length), before);
    assert.deepEqual(readFileSync(path).subarray(0, archive.length), archive);
    assert.equal(after.filter(event => event.kind === 'ARTIFACT' && event.data.artifactKind === 'EXPORT').length, 1);
    assert.equal(after.filter(event => event.kind === 'RELOAD').length, 1);
    assert.deepEqual(after.filter(event => event.kind === 'TERMINAL').map(event => event.data.outcome), ['COMPLETED']);
    assert.throws(() => f.owner.exportVersionCandidate(f.handle, c), code('TA_EXPORT_STATE'));
    assertUnchanged(f, after); assert.equal(f.stats().checkpoints, 1); assert.equal(f.stats().submits, 1);
  });
}
for (const cached of [false, true]) {
  test(`native Store guard tail source revocation refuses candidate without journal activity, cached=${cached}`, async t => {
    const f = fixture(t), c = await checkpoint(f); await complete(f);
    if (cached) f.owner.exportVersionCandidate(f.handle, c);
    const before = events(f.journal), path = join(f.directory, TJ_DISK.archiveName), archive = readFileSync(path);
    let returns = 0, injections = 0, authorityCalls = 0, authorityAtInjection = 0;
    f.onAuthority(() => { authorityCalls++; });
    f.onAccessReturn(() => {
      if (++returns === (cached ? 2 : 4)) {
        f.onAccessReturn(undefined); injections++; authorityAtInjection = authorityCalls;
        f.store.revoke(f.scope, f.source);
        assert.equal(authorityCalls, authorityAtInjection);
      }
    });
    try { assert.throws(() => f.owner.exportVersionCandidate(f.handle, c), code('TA_EXPORT_STATE')); }
    finally { f.onAccessReturn(undefined); f.onAuthority(undefined); }
    assert.equal(injections, 1); assert.equal(returns, cached ? 2 : 4);
    assert.equal(authorityAtInjection, cached ? 2 : 9); assert.equal(authorityCalls, authorityAtInjection);
    assert.throws(() => f.store.validateTrainingJobLease(f.job, f.lease.token), code('JOB_NOT_PENDING'));
    const after = events(f.journal);
    assert.equal(after.length - before.length, cached ? 0 : 1); assert.deepEqual(after.slice(0, before.length), before);
    assert.deepEqual(readFileSync(path).subarray(0, archive.length), archive);
    assert.equal(after.filter(event => event.kind === 'ARTIFACT' && event.data.artifactKind === 'EXPORT').length, 1);
    assert.deepEqual(after.filter(event => event.kind === 'TERMINAL').map(event => event.data.outcome), ['COMPLETED']);
    assert.throws(() => f.owner.exportVersionCandidate(f.handle, c), code('TA_EXPORT_STATE'));
    assertUnchanged(f, after); assert.equal(f.stats().checkpoints, 1); assert.equal(f.stats().submits, 1);
    assert.equal(f.owner.status(f.handle).state, 'COMPLETED'); assert.equal(f.owner.status(f.handle).usable, false);
  });
}
for (const loss of ['source', 'journal'] as const) {
  test(`post-commit ${loss} loss preserves EXPORT but refuses candidate and retry`, async t => {
    const f = fixture(t), c = await checkpoint(f); await complete(f);
    const before = events(f.journal), append = f.journal.append.bind(f.journal); let injections = 0;
    f.journal.append = (raw, options) => {
      const receipt = append(raw, options), event = JSON.parse(raw) as TrainingEvent;
      if (event.kind === 'ARTIFACT' && event.data.artifactKind === 'EXPORT') {
        injections++;
        if (loss === 'source') f.store.revoke(f.scope, f.source);
        else consumerAppend(f, 'RELOAD', { artifactDigest: c.versionDigest, result: 'PASS' });
      }
      return receipt;
    };
    assert.throws(() => f.owner.exportVersionCandidate(f.handle, c), code(loss === 'source' ? 'TA_EXPORT_STATE' : 'TA_JOURNAL_FENCED'));
    assert.throws(() => f.owner.exportVersionCandidate(f.handle, c), code('TA_EXPORT_STATE'));
    assert.equal(injections, 1); const after = events(f.journal);
    assert.deepEqual(after.slice(0, before.length), before); assert.equal(after.length - before.length, loss === 'source' ? 1 : 2);
    assert.equal(after.filter(event => event.kind === 'ARTIFACT' && event.data.artifactKind === 'EXPORT').length, 1);
    assert.equal(f.owner.status(f.handle).state, 'COMPLETED'); assert.equal(f.stats().checkpoints, 1);
  });
}
test('synchronous reentry during EXPORT cannot create a second write opportunity', async t => {
  const f = fixture(t), c = await checkpoint(f); await complete(f);
  const append = f.journal.append.bind(f.journal); let reentries = 0;
  f.journal.append = (raw, options) => {
    const event = JSON.parse(raw) as TrainingEvent;
    if (event.kind === 'ARTIFACT' && event.data.artifactKind === 'EXPORT') {
      reentries++; assert.throws(() => f.owner.exportVersionCandidate(f.handle, c), code('TA_REENTRANT'));
    }
    return append(raw, options);
  };
  const candidate = f.owner.exportVersionCandidate(f.handle, c);
  assert.equal(f.owner.exportVersionCandidate(f.handle, c), candidate); assert.equal(reentries, 1);
  assert.equal(events(f.journal).filter(event => event.kind === 'ARTIFACT' && event.data.artifactKind === 'EXPORT').length, 1);
});
