import assert from 'node:assert/strict';
import { test, type TestContext } from 'node:test';
import { mkdtempSync, readFileSync, realpathSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import { MemoryStore } from '../src/store.ts';
import { TrainingJournal, TJ_DISK } from '../src/training-journal.ts';
import type { TrainingEvent } from '../src/training-journal-format.ts';
import { inspectTrainingActivationAdmission as legacyInspect } from '../src/training-activation-admission.ts';
import { OFFICIAL_TRAINING_BASE, plasticSnapshotDigest, trainingAdapterSnapshotDigest,
  historicalNemotronVersionDigest, LEGACY_O3_NEMOTRON_BASE, trainingArtifactVersionDigest, inspectTrainingArtifactVersion as inspect,
  inspectVersionedTrainingActivationAdmission as inspectAdmission } from '../src/training-artifact-version.ts';
import type { PlasticSnapshot, TrainingAdapterSnapshot, TrainingArtifactVersion,
  TrainingVersionRequest, TrainingComponent } from '../src/training-artifact-version.ts';

const h = (n: number) => n.toString(16).padStart(64, '0');
const binding = { baseDigest: h(100), layoutDigest: h(101) };
function snapshot(data: Omit<PlasticSnapshot, 'digest'>): PlasticSnapshot {
  return { ...data, digest: plasticSnapshotDigest(data) };
}
function adapter(data: Omit<TrainingAdapterSnapshot, 'digest'>): TrainingAdapterSnapshot {
  return { ...data, digest: trainingAdapterSnapshotDigest(data) };
}
function unit(s: PlasticSnapshot, a: TrainingAdapterSnapshot | null): TrainingArtifactVersion {
  return { ...binding, plasticSnapshotDigest: s.digest, adapterDigest: a?.digest ?? null };
}
function fixture() {
  const s0 = snapshot({ ...binding, weightsDigest: h(1), parentSnapshotDigest: null, absorbedAdapterDigest: null });
  const a0 = adapter({ ...binding, weightsDigest: h(2), plasticSnapshotDigest: s0.digest, parentAdapterDigest: null });
  const a0b = adapter({ ...binding, weightsDigest: h(3), plasticSnapshotDigest: s0.digest, parentAdapterDigest: a0.digest });
  const s1 = snapshot({ ...binding, weightsDigest: h(4), parentSnapshotDigest: s0.digest, absorbedAdapterDigest: a0b.digest });
  const a1 = adapter({ ...binding, weightsDigest: h(5), plasticSnapshotDigest: s1.digest, parentAdapterDigest: null });
  const s2 = snapshot({ ...binding, weightsDigest: h(6), parentSnapshotDigest: s1.digest, absorbedAdapterDigest: a1.digest });
  const a2 = adapter({ ...binding, weightsDigest: h(7), plasticSnapshotDigest: s2.digest, parentAdapterDigest: null });
  const fork = adapter({ ...binding, weightsDigest: h(8), plasticSnapshotDigest: s0.digest, parentAdapterDigest: null });
  const request: TrainingVersionRequest = { executionMode: 'SYNTHETIC_FIXTURE', operation: 'ACTIVATE',
    baseline: { ...binding, modelId: OFFICIAL_TRAINING_BASE, initialSnapshotDigest: s0.digest },
    target: unit(s2, a2), current: null, snapshots: [s0, s1, s2], adapters: [a0, a0b, a1, a2, fork], revocations: [] };
  return { s0, a0, a0b, s1, a1, s2, a2, fork, request };
}
function result(r: TrainingVersionRequest, review: ReturnType<typeof inspect>['review'], code: string) {
  const actual = inspect(r);
  assert.equal(actual.review, review); assert.equal(actual.code, code);
  assert.equal(actual.admission, review === 'REJECTED' ? 'REJECTED' : 'UNCONFIRMED');
  assert.equal(actual.assurance, 'NOT_AUTHENTICATED'); assert.equal(actual.activation, 'NOT_PERFORMED');
  assert.equal(actual.weights, 'NOT_VERIFIED');
  return actual;
}

test('two absorbed generations and a current adapter are reviewable declarations only, with immutable repeatable output', () => {
  const f = fixture(), before = structuredClone(f.request), first = result(f.request, 'REVIEWABLE_DECLARATIONS', 'TRUSTED_VERSION_BINDINGS_REQUIRED');
  assert.deepEqual(inspect(f.request), first); assert.deepEqual(f.request, before);
  assert.ok(Object.isFrozen(first)); assert.ok(Object.isFrozen(first.revokedClosure));
  assert.equal(first.versionDigest, trainingArtifactVersionDigest(f.request.target));
  result({ ...f.request, target: unit(f.s2, null) }, 'REVIEWABLE_DECLARATIONS', 'TRUSTED_VERSION_BINDINGS_REQUIRED');
});

test('the version digest binds all components, distinguishes adapter absence and ignores object property order', () => {
  const f = fixture(), v = f.request.target, original = trainingArtifactVersionDigest(v);
  assert.equal(trainingArtifactVersionDigest({ adapterDigest: v.adapterDigest, plasticSnapshotDigest: v.plasticSnapshotDigest,
    layoutDigest: v.layoutDigest, baseDigest: v.baseDigest }), original);
  for (const changed of [{ ...v, baseDigest: h(800) }, { ...v, layoutDigest: h(800) },
    { ...v, plasticSnapshotDigest: h(800) }, { ...v, adapterDigest: h(800) }, { ...v, adapterDigest: null }])
    assert.notEqual(trainingArtifactVersionDigest(changed), original);
  assert.notEqual(plasticSnapshotDigest({ ...f.s1, parentSnapshotDigest: h(800) }), f.s1.digest);
  assert.notEqual(trainingAdapterSnapshotDigest({ ...f.a0b, parentAdapterDigest: null }), f.a0b.digest);
});

for (const field of ['baseDigest', 'layoutDigest'] as const) {
  test('rejects target ' + field + ' substitution against the frozen baseline', () => {
    const f = fixture(); result({ ...f.request, target: { ...f.request.target, [field]: h(900) } }, 'REJECTED', 'VERSION_BINDING_MISMATCH');
  });
  test('rejects snapshot and adapter ' + field + ' mismatch even with recomputed descriptor digests', () => {
    const f = fixture(), s = snapshot({ ...f.s2, [field]: h(900) }), a = adapter({ ...f.a2, [field]: h(900) });
    result({ ...f.request, snapshots: [f.s0, f.s1, s], target: unit(s, null) }, 'REJECTED', 'COMPONENT_BINDING_MISMATCH');
    result({ ...f.request, adapters: [...f.request.adapters.slice(0, 3), a], target: unit(f.s2, a) }, 'REJECTED', 'COMPONENT_BINDING_MISMATCH');
  });
}

test('the current Gemma identity changes the version domain and the historical Nemotron digest is reproducible', () => {
  const record = { baseDigest: h(1), layoutDigest: h(2), plasticSnapshotDigest: h(3), adapterDigest: null };
  const old = 'f2fdf1456bb71d36e0dddbb218d3715f89ca1cec77397d11475732b5637ff953';
  assert.equal(OFFICIAL_TRAINING_BASE, 'Gemma-4-26B-A4B-NVFP4');
  assert.equal(historicalNemotronVersionDigest(record), old);
  assert.notEqual(trainingArtifactVersionDigest(record), old);
  const { request } = fixture();
  result({ ...request, baseline: { ...request.baseline, modelId: LEGACY_O3_NEMOTRON_BASE as typeof OFFICIAL_TRAINING_BASE } },
    'REJECTED', 'BASELINE_UNSUPPORTED');
});

test('does not substitute another model or accept a real execution namespace', () => {
  const f = fixture();
  result({ ...f.request, baseline: { ...f.request.baseline, modelId: 'synthetic-other-model' as typeof OFFICIAL_TRAINING_BASE } }, 'REJECTED', 'BASELINE_UNSUPPORTED');
  result({ ...f.request, executionMode: 'REAL' as 'SYNTHETIC_FIXTURE' }, 'REJECTED', 'INVALID_REQUEST');
});

test('rejects an adapter paired with another plastic snapshot', () => {
  const f = fixture(); result({ ...f.request, target: unit(f.s1, f.a0) }, 'REJECTED', 'ADAPTER_SNAPSHOT_MISMATCH');
});

test('rejects absorption from an adapter trained on a different parent snapshot', () => {
  const f = fixture(), bad = snapshot({ ...f.s2, parentSnapshotDigest: f.s0.digest });
  result({ ...f.request, snapshots: [...f.request.snapshots, bad], target: unit(bad, null) }, 'REJECTED', 'SNAPSHOT_PARENT_MISMATCH');
});

test('rejects a continued adapter whose parent was trained on another snapshot', () => {
  const f = fixture(), bad = adapter({ ...f.a2, parentAdapterDigest: f.a0.digest });
  result({ ...f.request, adapters: [...f.request.adapters, bad], target: unit(f.s2, bad) }, 'REJECTED', 'ADAPTER_PARENT_MISMATCH');
});

test('tampering with weight or ancestor metadata cannot retain an old component identity', () => {
  const f = fixture();
  result({ ...f.request, snapshots: [f.s0, { ...f.s1, weightsDigest: h(900) }, f.s2] }, 'REJECTED', 'COMPONENT_DIGEST_MISMATCH');
  result({ ...f.request, adapters: [f.a0, { ...f.a0b, parentAdapterDigest: null }, f.a1, f.a2] }, 'REJECTED', 'COMPONENT_DIGEST_MISMATCH');
});

test('a contaminated descendant cannot be relabelled as a new initial snapshot', () => {
  const f = fixture(), fakeRoot = snapshot({ ...f.s1, parentSnapshotDigest: null, absorbedAdapterDigest: null });
  result({ ...f.request, snapshots: [f.s0, fakeRoot], adapters: [], target: unit(fakeRoot, null) }, 'REJECTED', 'ROOT_SNAPSHOT_MISMATCH');
});

test('revoking an absorbed adapter contaminates continued adapters, both descendant snapshots and later adapters', () => {
  const f = fixture(), revoked: TrainingComponent = { kind: 'ADAPTER', digest: f.a0.digest };
  const checked = result({ ...f.request, revocations: [revoked] }, 'REJECTED', 'COMPONENT_REVOKED');
  const keys = checked.revokedClosure.map(c => c.kind + ':' + c.digest);
  assert.deepEqual(new Set(keys), new Set([
    ...[f.a0, f.a0b, f.a1, f.a2].map(a => 'ADAPTER:' + a.digest),
    ...[f.s1, f.s2].map(s => 'SNAPSHOT:' + s.digest),
  ]));
  assert.ok(checked.revokedClosure.every(Object.isFrozen));
  result({ ...f.request, target: unit(f.s2, null), revocations: [revoked] }, 'REJECTED', 'COMPONENT_REVOKED');
  result({ ...f.request, target: unit(f.s0, f.fork), revocations: [revoked] }, 'REVIEWABLE_DECLARATIONS', 'TRUSTED_VERSION_BINDINGS_REQUIRED');
});

for (const kind of ['BASE', 'LAYOUT'] as const) test(kind + ' revocation reaches the entire declared family', () => {
  const f = fixture(), digest = kind === 'BASE' ? binding.baseDigest : binding.layoutDigest;
  const checked = result({ ...f.request, revocations: [{ kind, digest }] }, 'REJECTED', 'COMPONENT_REVOKED');
  assert.equal(checked.revokedClosure.filter(c => c.kind === 'SNAPSHOT').length, 3);
  assert.equal(checked.revokedClosure.filter(c => c.kind === 'ADAPTER').length, 5);
});

test('rollback refuses a contaminated ancestor but permits inspection of an unaffected ancestor while current is contaminated', () => {
  const f = fixture(), r: TrainingVersionRequest = { ...f.request, operation: 'ROLLBACK', current: f.request.target,
    target: unit(f.s1, null), revocations: [{ kind: 'ADAPTER', digest: f.a0.digest }] };
  result(r, 'REJECTED', 'COMPONENT_REVOKED');
  const clean = result({ ...r, target: unit(f.s0, null) }, 'REVIEWABLE_DECLARATIONS', 'TRUSTED_VERSION_BINDINGS_REQUIRED');
  assert.ok(clean.revokedClosure.some(c => c.digest === f.a2.digest));
});

test('removing a revoked current adapter does not clean a revoked snapshot', () => {
  const f = fixture(), r: TrainingVersionRequest = { ...f.request, operation: 'ROLLBACK', current: f.request.target,
    target: unit(f.s2, null), revocations: [{ kind: 'ADAPTER', digest: f.a2.digest }] };
  result(r, 'REVIEWABLE_DECLARATIONS', 'TRUSTED_VERSION_BINDINGS_REQUIRED');
  result({ ...r, revocations: [{ kind: 'SNAPSHOT', digest: f.s2.digest }] }, 'REJECTED', 'COMPONENT_REVOKED');
});

test('a valid sibling version is not a rollback ancestor; equal and unknown current versions cannot authorize a transition', () => {
  const f = fixture();
  result({ ...f.request, operation: 'ROLLBACK', current: f.request.target, target: unit(f.s0, f.fork) }, 'REJECTED', 'ROLLBACK_NOT_ANCESTOR');
  result({ ...f.request, current: f.request.target }, 'REJECTED', 'NO_VERSION_CHANGE');
  result({ ...f.request, operation: 'ROLLBACK', target: unit(f.s0, null) }, 'UNCONFIRMED', 'CURRENT_VERSION_UNCONFIRMED');
});

test('missing lineage or unknown revocations stay unconfirmed; known revocation still rejects through a missing declaration', () => {
  const f = fixture();
  result({ ...f.request, snapshots: [f.s1, f.s2] }, 'UNCONFIRMED', 'LINEAGE_INCOMPLETE');
  const withoutAbsorbed = { ...f.request, adapters: [f.a0, f.a1, f.a2] };
  result(withoutAbsorbed, 'UNCONFIRMED', 'LINEAGE_INCOMPLETE');
  result({ ...withoutAbsorbed, revocations: [{ kind: 'ADAPTER', digest: f.a0b.digest }] }, 'REJECTED', 'COMPONENT_REVOKED');
  result({ ...f.request, revocations: null }, 'UNCONFIRMED', 'REVOCATIONS_UNCONFIRMED');
});

test('duplicate components, unbounded input and ambiguous absence are rejected without reflecting exception text', () => {
  const f = fixture();
  result({ ...f.request, snapshots: [...f.request.snapshots, f.s0] }, 'REJECTED', 'DUPLICATE_COMPONENT');
  result({ ...f.request, snapshots: Array.from({ length: 129 }, () => f.s0) }, 'REJECTED', 'INVALID_REQUEST');
  result({ ...f.request, target: { ...f.request.target, adapterDigest: undefined as unknown as null } }, 'REJECTED', 'INVALID_REQUEST');
  result(null as unknown as TrainingVersionRequest, 'REJECTED', 'INVALID_REQUEST');
});

type AdmissionRequest = Parameters<typeof legacyInspect>[2];
function admissionFixture(t: TestContext, artifactDigest: string, evalResult: 'PASS' | 'FAIL' | 'UNKNOWN' = 'PASS') {
  const store = new MemoryStore(':memory:', { clock: { wall: () => 1000, monotonic: () => 0 } });
  t.after(() => store.close());
  const scope = store.setLearningConsent(store.ensureScope({ tenantId: 'synthetic', subjectId: 'synthetic',
    personaId: 'synthetic', relationshipId: 'synthetic' }), true);
  const source = store.acceptEvent(scope, { source: 'synthetic', eventKey: 'synthetic-event', evidence: {
    speakerId: 'synthetic', speakerRole: 'subject', mode: 'self_report', selectedText: 'SYNTHETIC metadata only', occurredAt: null } });
  const job = store.beginJob(scope, [source], 'training'), lease = store.claimLease(scope, job.id);
  const manifest = { sha256: artifactDigest, implementation: 'synthetic-version-unit' };
  const candidate: AdmissionRequest['candidate'] = { runId: 'synthetic-run', attemptId: 'synthetic-attempt', runnerId: 'synthetic-runner',
    sequence: '0', job, manifest, receipt: store.registerArtifact(scope, job.id, lease.token, manifest),
    expectedIntent: { requestDigest: h(200), datasetDigest: h(201), modelDigest: h(202) } };
  const directory = realpathSync(mkdtempSync(join(tmpdir(), 'training-artifact-version-')));
  const authority = { scopeId: scope.id, generation: String(scope.generation), consentRevision: String(scope.consentRevision),
    runtimeId: 'synthetic-runtime', now: 1000, expiresAt: 2000, read: true, write: true, export: true };
  const journal = TrainingJournal.create({ directory, journalId: 'synthetic-version', authority: () => authority });
  t.after(() => journal.close());
  function append(kind: TrainingEvent['kind'], data: TrainingEvent['data']) {
    candidate.sequence = (BigInt(candidate.sequence) + 1n).toString();
    const eventId = 'event-' + candidate.sequence;
    journal.append(JSON.stringify({ version: 1, executionMode: 'SYNTHETIC_FIXTURE', datasetOrigin: 'SYNTHETIC',
      runId: candidate.runId, attemptId: candidate.attemptId, runnerId: candidate.runnerId, jobId: job.id,
      eventId, sequence: candidate.sequence, kind, data }));
    return eventId;
  }
  append('INTENT', { purpose: 'SYNTHETIC version inspection', requestDigest: h(200), datasetDigest: h(201), modelDigest: h(202),
    parentAttemptId: null, seed: null, plannedSteps: '1' });
  append('STARTED', {}); append('ARTIFACT', { artifactDigest, artifactKind: 'EXPORT' });
  append('TERMINAL', { outcome: 'COMPLETED' }); append('RELOAD', { artifactDigest, result: 'PASS' });
  const eventId = append('EVALUATION', { artifactDigest, policyDigest: h(203), result: evalResult, metrics: [] });
  const request: AdmissionRequest = { candidate, parent: null, evaluation: { eventId, policyDigest: h(203) }, expectedRun: store.beginRun(scope) };
  return { store, journal, request, append, authority, directory, scope };
}

test('opt-in composition binds the whole version manifest and leaves Store, journal and legacy admission unchanged', t => {
  const f = fixture(), a = admissionFixture(t, trainingArtifactVersionDigest(f.request.target));
  const expected = legacyInspect(a.store, a.journal, a.request), storeBefore = a.store.snapshot(), journalBefore = a.journal.status();
  const bytes = readFileSync(join(a.directory, TJ_DISK.archiveName)), requestBefore = structuredClone(a.request);
  a.store.registerArtifact = () => { throw Error('registration forbidden'); };
  a.store.activateArtifact = () => { throw Error('activation forbidden'); };
  a.journal.append = () => { throw Error('append forbidden'); };
  a.authority.write = false; a.authority.export = false;
  assert.deepEqual(inspectAdmission(a.store, a.journal, a.request, f.request), expected);
  assert.equal(expected.review, 'REVIEWABLE_DECLARATIONS'); assert.equal(expected.admission, 'UNCONFIRMED');
  assert.deepEqual(a.store.snapshot(), storeBefore); assert.deepEqual(a.journal.status(), journalBefore);
  assert.deepEqual(readFileSync(join(a.directory, TJ_DISK.archiveName)), bytes); assert.deepEqual(a.request, requestBefore);
});

test('an old raw adapter digest cannot stand in for the complete version manifest', t => {
  const f = fixture(), a = admissionFixture(t, f.a2.weightsDigest);
  assert.equal(legacyInspect(a.store, a.journal, a.request).review, 'REVIEWABLE_DECLARATIONS');
  assert.equal(inspectAdmission(a.store, a.journal, a.request, f.request).code, 'VERSION_MANIFEST_MISMATCH');
});

for (const evalResult of ['FAIL', 'UNKNOWN'] as const) test('version agreement cannot upgrade legacy evaluation ' + evalResult, t => {
  const f = fixture(), a = admissionFixture(t, trainingArtifactVersionDigest(f.request.target), evalResult);
  const expected = legacyInspect(a.store, a.journal, a.request);
  assert.deepEqual(inspectAdmission(a.store, a.journal, a.request, f.request), expected);
  assert.notEqual(expected.review, 'REVIEWABLE_DECLARATIONS');
});

test('legacy activation UNKNOWN and intent uncertainty survive version agreement', t => {
  const f = fixture(), a = admissionFixture(t, trainingArtifactVersionDigest(f.request.target));
  a.request.candidate.expectedIntent = null;
  const intentUncertain = inspectAdmission(a.store, a.journal, a.request, f.request);
  assert.deepEqual(intentUncertain, legacyInspect(a.store, a.journal, a.request));
  assert.equal(intentUncertain.code, 'INTENT_IDENTITY_UNCONFIRMED');
  a.append('ACTIVATION', { artifactDigest: a.request.candidate.manifest.sha256, state: 'ACTIVE' });
  a.append('ACTIVATION', { artifactDigest: a.request.candidate.manifest.sha256, state: 'UNKNOWN' });
  const checked = inspectAdmission(a.store, a.journal, a.request, f.request);
  assert.equal(checked.review, 'UNCONFIRMED'); assert.equal(checked.code, 'ACTIVATION_UNKNOWN');
});

test('version revocation rejects even when legacy evaluation is unknown; known legacy rejection is retained', t => {
  const f = fixture(), r = { ...f.request, revocations: [{ kind: 'ADAPTER' as const, digest: f.a0.digest }] };
  const uncertain = admissionFixture(t, trainingArtifactVersionDigest(f.request.target), 'UNKNOWN');
  assert.equal(inspectAdmission(uncertain.store, uncertain.journal, uncertain.request, r).code, 'COMPONENT_REVOKED');
  const failed = admissionFixture(t, trainingArtifactVersionDigest(f.request.target), 'FAIL');
  assert.deepEqual(inspectAdmission(failed.store, failed.journal, failed.request, r), legacyInspect(failed.store, failed.journal, failed.request));
});

test('unknown revocation state and rollback planning cannot be used as activation admission', t => {
  const f = fixture(), a = admissionFixture(t, trainingArtifactVersionDigest(f.request.target));
  const unknown = inspectAdmission(a.store, a.journal, a.request, { ...f.request, revocations: null });
  assert.equal(unknown.review, 'UNCONFIRMED'); assert.equal(unknown.code, 'REVOCATIONS_UNCONFIRMED');
  assert.equal(inspectAdmission(a.store, a.journal, a.request, { ...f.request, operation: 'ROLLBACK' }).code, 'ACTIVATION_ONLY');
  a.store.setLearningConsent(a.scope, false);
  assert.deepEqual(inspectAdmission(a.store, a.journal, a.request, f.request), legacyInspect(a.store, a.journal, a.request));
});


test('a rotating manifest getter cannot bind version A to a separately recorded artifact B and is never invoked', t => {
  const f = fixture(), versionA = trainingArtifactVersionDigest(f.request.target), artifactB = h(900);
  const a = admissionFixture(t, artifactB);
  assert.equal(legacyInspect(a.store, a.journal, a.request).review, 'REVIEWABLE_DECLARATIONS');
  let reads = 0;
  Object.defineProperty(a.request.candidate.manifest, 'sha256', {
    enumerable: true, get() { return ++reads === 1 ? versionA : artifactB; },
  });
  const checked = inspectAdmission(a.store, a.journal, a.request, f.request);
  assert.equal(checked.review, 'REJECTED'); assert.equal(checked.code, 'INVALID_REQUEST');
  assert.equal(reads, 0);
});

test('caller map methods and map accessors cannot hide revoked ancestors or replace component arrays', () => {
  for (const field of ['revocations', 'snapshots', 'adapters'] as const) for (const accessor of [false, true]) {
    const f = fixture(), request = { ...f.request, revocations: [{ kind: 'ADAPTER' as const, digest: f.a0.digest }] };
    result(request, 'REJECTED', 'COMPONENT_REVOKED');
    let calls = 0;
    const hideEntries = () => { calls++; return []; };
    Object.defineProperty(request[field], 'map', accessor
      ? { get() { calls++; return hideEntries; } }
      : { value: hideEntries });
    result(request, 'REJECTED', 'INVALID_REQUEST');
    assert.equal(calls, 0, field + (accessor ? ' accessor' : ' method'));
  }
});

test('object and array accessors are rejected before evaluating version input', () => {
  for (const target of ['request', 'snapshot', 'revocation-index'] as const) {
    const f = fixture(), request = { ...f.request, revocations: [{ kind: 'ADAPTER' as const, digest: f.a0.digest }] };
    let reads = 0;
    const getter = { enumerable: true, get() { reads++; throw Error('input accessor must not execute'); } };
    if (target === 'request') Object.defineProperty(request, 'executionMode', getter);
    else if (target === 'snapshot') Object.defineProperty(f.s0, 'baseDigest', getter);
    else Object.defineProperty(request.revocations, '0', getter);
    result(request, 'REJECTED', 'INVALID_REQUEST'); assert.equal(reads, 0, target);
  }
});

function trapped<T extends object>(value: T, onTrap: () => void): T {
  const trap = (): never => { onTrap(); throw Error('input Proxy trap must not execute'); };
  return new Proxy(value, { get: trap, getPrototypeOf: trap, ownKeys: trap, getOwnPropertyDescriptor: trap });
}

test('version inspection rejects root and nested Proxies without invoking traps', () => {
  for (const target of ['request', 'snapshot', 'revocations'] as const) {
    const f = fixture(); let calls = 0;
    const proxy = <T extends object>(v: T) => trapped(v, () => { calls++; });
    const request = target === 'request' ? proxy(f.request) : target === 'snapshot'
      ? { ...f.request, snapshots: [proxy(f.s0), f.s1, f.s2] }
      : { ...f.request, revocations: proxy([{ kind: 'ADAPTER' as const, digest: f.a0.digest }]) };
    result(request, 'REJECTED', 'INVALID_REQUEST'); assert.equal(calls, 0, target);
  }
});

test('the activation envelope rejects Proxies in either input and never invokes them', t => {
  const f = fixture(), a = admissionFixture(t, trainingArtifactVersionDigest(f.request.target));
  for (const target of ['request', 'manifest', 'version'] as const) {
    let calls = 0;
    const proxy = <T extends object>(v: T) => trapped(v, () => { calls++; });
    const request = target === 'request' ? proxy(a.request) : target === 'manifest'
      ? { ...a.request, candidate: { ...a.request.candidate, manifest: proxy(a.request.candidate.manifest) } } : a.request;
    const version = target === 'version' ? proxy(f.request) : f.request;
    const checked = inspectAdmission(a.store, a.journal, request, version);
    assert.equal(checked.review, 'REJECTED'); assert.equal(checked.code, 'INVALID_REQUEST');
    assert.equal(calls, 0, target);
  }
});

test('public digest helpers also reject accessors and toJSON hooks without executing caller code', () => {
  const f = fixture(); let calls = 0;
  const s = { ...f.s0 }, a = { ...f.a0 }, v = { ...f.request.target };
  for (const [input, field, compute] of [
    [s, 'weightsDigest', () => plasticSnapshotDigest(s)],
    [a, 'weightsDigest', () => trainingAdapterSnapshotDigest(a)],
    [v, 'baseDigest', () => trainingArtifactVersionDigest(v)],
  ] as const) {
    Object.defineProperty(input, field, { enumerable: true, get() { calls++; return h(100); } });
    assert.throws(compute); assert.equal(calls, 0);
  }
  const withHook = { ...f.request, toJSON() { calls++; return f.request; } };
  result(withHook, 'REJECTED', 'INVALID_REQUEST'); assert.equal(calls, 0);
});
