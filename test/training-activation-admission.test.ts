import assert from 'node:assert/strict';
import { test, type TestContext } from 'node:test';
import { appendFileSync, mkdtempSync, readFileSync, realpathSync, writeFileSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import { MemoryStore } from '../src/store.ts';
import type { SourceRef } from '../src/contracts.ts';
import { TrainingJournal, TJ_DISK } from '../src/training-journal.ts';
import type { TrainingAuthority } from '../src/training-journal.ts';
import type { TrainingEvent } from '../src/training-journal-format.ts';
import { inspectTrainingActivationAdmission as inspect } from '../src/training-activation-admission.ts';

type Request = Parameters<typeof inspect>[2];
type Identity = Request['candidate'];
type IntentData = Extract<TrainingEvent, { kind: 'INTENT' }>['data'];
type Outcome = 'PASS' | 'FAIL' | 'UNKNOWN';
const HASH = 'a'.repeat(64), PARENT_HASH = 'b'.repeat(64), OTHER_HASH = 'c'.repeat(64), POLICY = 'd'.repeat(64);
const EXPECTED_INTENT = Object.freeze({ requestDigest: '1'.repeat(64), datasetDigest: '2'.repeat(64), modelDigest: '3'.repeat(64) });
const input = (eventKey: string) => ({ source: 'synthetic', eventKey,
  evidence: { speakerId: 'synthetic-subject', speakerRole: 'subject' as const, mode: 'self_report' as const,
    selectedText: 'SYNTHETIC fixture only', occurredAt: null } });
function intent(parentAttemptId: string | null = null): IntentData {
  return { purpose: 'SYNTHETIC declaration inspection', ...EXPECTED_INTENT, parentAttemptId, seed: null, plannedSteps: '1' };
}
function fixture(t: TestContext, options: { parent?: boolean; seed?: boolean;
  candidateIntent?: Partial<IntentData>; parentIntent?: Partial<IntentData>;
  terminal?: 'COMPLETED' | 'FAILED' | 'UNKNOWN'; reload?: Outcome | null; evaluation?: Outcome | null } = {}) {
  let checkpoints = 0;
  const store = new MemoryStore(':memory:', { clock: { wall: () => 1_000, monotonic: () => 0 },
    persist() { checkpoints++; } });
  t.after(() => store.close());
  const scope = store.setLearningConsent(store.ensureScope({ tenantId: 'synthetic', subjectId: 'synthetic-subject',
    personaId: 'synthetic-persona', relationshipId: 'synthetic-relationship' }), true);
  const source = store.acceptEvent(scope, input('source'));
  function register(attemptId: string, hash: string, sourceRefs: SourceRef[], parentArtifactId?: string): Identity {
    const job = store.beginJob(scope, sourceRefs, 'training', parentArtifactId), lease = store.claimLease(scope, job.id);
    const manifest = { sha256: hash, implementation: 'synthetic-metadata-only' };
    return { runId: 'synthetic-run', attemptId, runnerId: 'synthetic-runner', sequence: '0', job, manifest,
      receipt: store.registerArtifact(scope, job.id, lease.token, manifest), expectedIntent: { ...EXPECTED_INTENT } };
  }
  const parent = options.parent ? register('parent', PARENT_HASH, [source]) : null;
  const addedSource = parent ? store.acceptEvent(scope, input('additional-source')) : source;
  const candidate = register('candidate', HASH, [addedSource], parent?.receipt.id);
  const directory = realpathSync(mkdtempSync(join(tmpdir(), 'training-activation-admission-')));
  const authority: TrainingAuthority = { scopeId: scope.id, generation: String(scope.generation),
    consentRevision: String(scope.consentRevision), runtimeId: 'synthetic-runtime', now: 1_000, expiresAt: 2_000,
    read: true, write: true, export: true };
  const journal = TrainingJournal.create({ directory, journalId: 'synthetic-admission', authority: () => authority });
  t.after(() => journal.close());
  function append(identity: Identity, kind: TrainingEvent['kind'], data: TrainingEvent['data']) {
    const sequence = (BigInt(identity.sequence) + 1n).toString(), eventId = 'event-' + sequence;
    journal.append(JSON.stringify({ version: 1, executionMode: 'SYNTHETIC_FIXTURE', datasetOrigin: 'SYNTHETIC',
      runId: identity.runId, attemptId: identity.attemptId, runnerId: identity.runnerId, jobId: identity.job.id,
      eventId, sequence, kind, data }));
    identity.sequence = sequence;
    return eventId;
  }
  function note(identity: Identity, relatedEventId: string) {
    return append(identity, 'NOTE', { relatedEventId, code: 'LATE_EVIDENCE', text: 'SYNTHETIC annotation' });
  }
  function seed(identity: Identity, parentAttemptId: string | null, terminal: 'COMPLETED' | 'FAILED' | 'UNKNOWN',
    declarations: Partial<IntentData> = {}) {
    append(identity, 'INTENT', { ...intent(parentAttemptId), ...declarations });
    append(identity, 'STARTED', {});
    const stepId = append(identity, 'STEP', { optimizerSteps: '1', batches: '1', metrics: [] });
    append(identity, 'ARTIFACT', { artifactDigest: identity.manifest.sha256, artifactKind: 'ADAPTER' });
    append(identity, 'TERMINAL', { outcome: terminal });
    return stepId;
  }
  if (parent) seed(parent, null, 'COMPLETED', options.parentIntent);
  let evaluationId = 'missing-evaluation';
  if (options.seed !== false) {
    seed(candidate, parent?.attemptId ?? null, options.terminal ?? 'COMPLETED', options.candidateIntent);
    if (options.reload !== null) append(candidate, 'RELOAD', { artifactDigest: HASH, result: options.reload ?? 'PASS' });
    if (options.evaluation !== null) evaluationId = append(candidate, 'EVALUATION', {
      artifactDigest: HASH, policyDigest: POLICY, result: options.evaluation ?? 'PASS', metrics: [] });
  }
  const request: Request = { candidate, parent, evaluation: { eventId: evaluationId, policyDigest: POLICY },
    expectedRun: store.beginRun(scope) };
  return { store, scope, source, addedSource, directory, authority, journal, request, append, note, register, seed,
    checkpoints: () => checkpoints, inspect: () => inspect(store, journal, request) };
}
function passAttempt(f: ReturnType<typeof fixture>, identity: Identity, parentAttemptId: string | null = null) {
  const stepId = f.seed(identity, parentAttemptId, 'COMPLETED');
  f.append(identity, 'RELOAD', { artifactDigest: identity.manifest.sha256, result: 'PASS' });
  const evaluationId = f.append(identity, 'EVALUATION', {
    artifactDigest: identity.manifest.sha256, policyDigest: POLICY, result: 'PASS', metrics: [] });
  return { stepId, evaluationId };
}
function outcome(actual: ReturnType<typeof inspect>, review: ReturnType<typeof inspect>['review'], code: string) {
  assert.deepEqual(actual, { review, admission: review === 'REJECTED' ? 'REJECTED' : 'UNCONFIRMED', code,
    assurance: 'NOT_AUTHENTICATED', activation: 'NOT_PERFORMED' });
}

test('matching declarations are reviewable only; duplicate inspection writes nothing and creates no artifact file', t => {
  const f = fixture(t, { parent: true }), path = join(f.directory, TJ_DISK.archiveName);
  const archive = readFileSync(path), image = f.store.snapshot(), checkpoints = f.checkpoints();
  const request = structuredClone(f.request), before = f.journal.status();
  f.store.registerArtifact = () => { throw Error('registration is forbidden'); };
  f.store.activateArtifact = () => { throw Error('activation is forbidden'); };
  f.journal.append = () => { throw Error('append is forbidden'); };
  f.journal.exportCanonical = () => { throw Error('export is forbidden'); };
  f.authority.write = false; f.authority.export = false;
  const first = f.inspect(), second = f.inspect();
  outcome(first, 'REVIEWABLE_DECLARATIONS', 'TRUSTED_BINDINGS_REQUIRED');
  assert.deepEqual(second, first); assert.ok(Object.isFrozen(first));
  assert.deepEqual(f.request, request); assert.deepEqual(f.store.snapshot(), image);
  assert.equal(f.checkpoints(), checkpoints); assert.deepEqual(readFileSync(path), archive);
  assert.deepEqual(f.journal.status(), before); assert.equal(before.realTrainingPerformed, false);
  assert.equal(f.request.candidate.receipt.currentStatus, 'active');
  assert.throws(() => f.store.beginRun(f.scope, f.request.candidate.receipt.id), /ARTIFACT_NOT_ACTIVE/);
});

for (const target of ['candidate', 'parent'] as const) {
  for (const field of ['requestDigest', 'datasetDigest', 'modelDigest'] as const) {
    test(`${target} INTENT ${field} mismatch cannot borrow completed PASS evidence`, t => {
      const declarations: Partial<IntentData> = { [field]: OTHER_HASH };
      const f = fixture(t, { parent: true,
        ...(target === 'candidate' ? { candidateIntent: declarations } : { parentIntent: declarations }) });
      outcome(f.inspect(), 'REJECTED', 'INTENT_IDENTITY_MISMATCH');
    });

    test(`${target} missing frozen ${field} remains explicitly unconfirmed`, t => {
      const f = fixture(t, { parent: true });
      delete f.request[target]!.expectedIntent![field];
      outcome(f.inspect(), 'UNCONFIRMED', 'INTENT_IDENTITY_UNCONFIRMED');
    });
  }

  test(`${target} absent frozen INTENT expectations are never filled from the journal`, t => {
    const f = fixture(t, { parent: true }), identity = f.request[target]!;
    delete identity.expectedIntent;
    outcome(f.inspect(), 'UNCONFIRMED', 'INTENT_IDENTITY_UNCONFIRMED');
    identity.expectedIntent = null;
    outcome(f.inspect(), 'UNCONFIRMED', 'INTENT_IDENTITY_UNCONFIRMED');
    identity.expectedIntent = {};
    outcome(f.inspect(), 'UNCONFIRMED', 'INTENT_IDENTITY_UNCONFIRMED');
  });

  test(`${target} unknown model declaration stays unconfirmed with known or null expectations`, t => {
    const f = fixture(t, { parent: true,
      ...(target === 'candidate' ? { candidateIntent: { modelDigest: null } } : { parentIntent: { modelDigest: null } }) });
    outcome(f.inspect(), 'UNCONFIRMED', 'INTENT_IDENTITY_UNCONFIRMED');
    f.request[target]!.expectedIntent!.modelDigest = null;
    outcome(f.inspect(), 'UNCONFIRMED', 'INTENT_IDENTITY_UNCONFIRMED');
  });

  test(`${target} unknown expected model cannot confirm an available model declaration`, t => {
    const f = fixture(t, { parent: true });
    f.request[target]!.expectedIntent!.modelDigest = null;
    outcome(f.inspect(), 'UNCONFIRMED', 'INTENT_IDENTITY_UNCONFIRMED');
  });
}

test('missing or unknown INTENT fields do not hide available mismatches in the candidate or parent', t => {
  const f = fixture(t, { parent: true, candidateIntent: { modelDigest: null }, parentIntent: { datasetDigest: OTHER_HASH } });
  delete f.request.candidate.expectedIntent!.requestDigest;
  outcome(f.inspect(), 'REJECTED', 'INTENT_IDENTITY_MISMATCH');
  f.request.parent!.expectedIntent!.datasetDigest = OTHER_HASH;
  f.request.candidate.expectedIntent!.datasetDigest = OTHER_HASH;
  outcome(f.inspect(), 'REJECTED', 'INTENT_IDENTITY_MISMATCH');
});

test('missing candidate preserves a parent INTENT mismatch', t => {
  const f = fixture(t, { parent: true, seed: false, parentIntent: { datasetDigest: OTHER_HASH, modelDigest: null } });
  outcome(f.inspect(), 'REJECTED', 'INTENT_IDENTITY_MISMATCH');
  delete f.request.parent!.expectedIntent!.datasetDigest;
  outcome(f.inspect(), 'UNCONFIRMED', 'ATTEMPT_NOT_FOUND');
});

test('matching model declarations do not assert an exact parent checkpoint', t => {
  const f = fixture(t, { parent: true });
  assert.notEqual(f.request.candidate.expectedIntent!.modelDigest, f.request.parent!.manifest.sha256);
  outcome(f.inspect(), 'REVIEWABLE_DECLARATIONS', 'TRUSTED_BINDINGS_REQUIRED');
});

test('INTENT expectations are copied before journal reads and never borrowed from later caller mutations', t => {
  const f = fixture(t), read = f.journal.readEvent.bind(f.journal);
  f.journal.readEvent = sequence => {
    f.request.candidate.expectedIntent!.datasetDigest = OTHER_HASH;
    return read(sequence);
  };
  outcome(f.inspect(), 'REVIEWABLE_DECLARATIONS', 'TRUSTED_BINDINGS_REQUIRED');
  outcome(f.inspect(), 'REJECTED', 'INTENT_IDENTITY_MISMATCH');
});

test('a file, registration receipt and completed declaration cannot substitute for an evaluation', t => {
  const f = fixture(t, { evaluation: null });
  writeFileSync(join(f.directory, 'synthetic-artifact.bin'), 'SYNTHETIC bytes unrelated to any evaluated digest');
  outcome(f.inspect(), 'UNCONFIRMED', 'EVALUATION_MISSING');
});

for (const [options, review, code] of [
  [{ terminal: 'UNKNOWN' }, 'UNCONFIRMED', 'TRAINING_UNKNOWN'],
  [{ terminal: 'FAILED' }, 'REJECTED', 'TRAINING_NOT_COMPLETED'],
  [{ reload: null }, 'UNCONFIRMED', 'RELOAD_MISSING'],
  [{ reload: 'FAIL' }, 'REJECTED', 'RELOAD_FAILED'],
  [{ reload: 'UNKNOWN' }, 'UNCONFIRMED', 'RELOAD_UNKNOWN'],
  [{ evaluation: 'FAIL' }, 'REJECTED', 'EVALUATION_FAILED'],
  [{ evaluation: 'UNKNOWN' }, 'UNCONFIRMED', 'EVALUATION_UNKNOWN'],
] as const) test(`independent phase remains ${code} despite other PASS declarations`, t => {
  const f = fixture(t, options); outcome(f.inspect(), review, code);
});

test('intent and artifact hash do not imply a completed attempt or recorded artifact', t => {
  const f = fixture(t, { seed: false });
  outcome(f.inspect(), 'UNCONFIRMED', 'ATTEMPT_NOT_FOUND');
  f.append(f.request.candidate, 'INTENT', intent());
  outcome(f.inspect(), 'REJECTED', 'TRAINING_NOT_COMPLETED');
  f.append(f.request.candidate, 'STARTED', {});
  f.append(f.request.candidate, 'TERMINAL', { outcome: 'COMPLETED' });
  outcome(f.inspect(), 'UNCONFIRMED', 'ARTIFACT_NOT_RECORDED');
});

test('an unrelated evaluation cannot certify the requested artifact or policy', t => {
  const f = fixture(t);
  f.request.evaluation.policyDigest = OTHER_HASH;
  outcome(f.inspect(), 'REJECTED', 'EVALUATION_MISMATCH');
  f.request.evaluation.policyDigest = POLICY;
  f.request.evaluation.eventId = 'event-6';
  outcome(f.inspect(), 'REJECTED', 'EVALUATION_MISMATCH');
  f.append(f.request.candidate, 'ARTIFACT', { artifactDigest: OTHER_HASH, artifactKind: 'EXPORT' });
  f.request.evaluation.eventId = f.append(f.request.candidate, 'EVALUATION', {
    artifactDigest: OTHER_HASH, policyDigest: POLICY, result: 'PASS', metrics: [] });
  outcome(f.inspect(), 'REJECTED', 'EVALUATION_MISMATCH');
});

test('projection PASS under another policy cannot replace the selected evaluation identity', t => {
  const f = fixture(t), original = structuredClone(f.request);
  const latest = f.append(f.request.candidate, 'EVALUATION', {
    artifactDigest: HASH, policyDigest: OTHER_HASH, result: 'PASS', metrics: [] });
  assert.equal(f.journal.readAttempt('synthetic-run', 'candidate').projection.evaluations[HASH], 'PASS');
  outcome(inspect(f.store, f.journal, original), 'REJECTED', 'ATTEMPT_CHANGED');
  outcome(f.inspect(), 'REJECTED', 'EVALUATION_SUPERSEDED');
  f.request.evaluation.eventId = latest;
  outcome(f.inspect(), 'REJECTED', 'EVALUATION_MISMATCH');
});

for (const next of ['FAIL', 'UNKNOWN'] as const) test(`later ${next} is not hidden by selecting an older PASS`, t => {
  const f = fixture(t);
  const latest = f.append(f.request.candidate, 'EVALUATION', {
    artifactDigest: HASH, policyDigest: POLICY, result: next, metrics: [] });
  outcome(f.inspect(), 'REJECTED', 'EVALUATION_SUPERSEDED');
  f.request.evaluation.eventId = latest;
  outcome(f.inspect(), next === 'FAIL' ? 'REJECTED' : 'UNCONFIRMED', 'EVALUATION_' + (next === 'FAIL' ? 'FAILED' : 'UNKNOWN'));
});

test('new reload UNKNOWN supersedes a reload PASS without upgrading the evaluation', t => {
  const f = fixture(t);
  f.append(f.request.candidate, 'RELOAD', { artifactDigest: HASH, result: 'UNKNOWN' });
  outcome(f.inspect(), 'UNCONFIRMED', 'RELOAD_UNKNOWN');
});

test('an evaluation of another artifact does not supersede the exact candidate evaluation', t => {
  const f = fixture(t);
  f.append(f.request.candidate, 'ARTIFACT', { artifactDigest: OTHER_HASH, artifactKind: 'EXPORT' });
  f.append(f.request.candidate, 'EVALUATION', { artifactDigest: OTHER_HASH, policyDigest: POLICY, result: 'UNKNOWN', metrics: [] });
  outcome(f.inspect(), 'REVIEWABLE_DECLARATIONS', 'TRUSTED_BINDINGS_REQUIRED');
});

test('correction notes remain unconfirmed even when the projection retains a PASS', t => {
  const f = fixture(t);
  f.append(f.request.candidate, 'NOTE', { relatedEventId: f.request.evaluation.eventId,
    code: 'CORRECTION_DECLARED', text: 'SYNTHETIC evaluation correction requiring review' });
  assert.equal(f.journal.readAttempt('synthetic-run', 'candidate').projection.evaluations[HASH], 'PASS');
  outcome(f.inspect(), 'UNCONFIRMED', 'ANNOTATED_ATTEMPT');
});

test('a NOTE cannot supply the selected evaluation identity', t => {
  const f = fixture(t);
  f.request.evaluation.eventId = f.note(f.request.candidate, f.request.evaluation.eventId);
  outcome(f.inspect(), 'REJECTED', 'EVALUATION_MISMATCH');
});

for (const field of ['runId', 'attemptId', 'runnerId', 'job'] as const)
  test(`wrong ${field} cannot borrow an attempt's evidence`, t => {
    const f = fixture(t);
    if (field === 'job') f.request.candidate.job.id = 'different-job';
    else f.request.candidate[field] = 'different-identity';
    outcome(f.inspect(), field === 'runId' || field === 'attemptId' ? 'UNCONFIRMED' : 'REJECTED',
      field === 'runId' || field === 'attemptId' ? 'ATTEMPT_NOT_FOUND' : 'ATTEMPT_IDENTITY_MISMATCH');
  });

test('wrong parent, omitted parent and missing inherited source revisions cannot be hidden by child PASS', t => {
  const f = fixture(t, { parent: true }), original = structuredClone(f.request);
  f.request.parent = null;
  outcome(f.inspect(), 'REJECTED', 'PARENT_MISMATCH');
  f.request.parent = structuredClone(original.parent!); f.request.parent.attemptId = 'other-parent';
  outcome(f.inspect(), 'REJECTED', 'PARENT_MISMATCH');
  f.request.parent = structuredClone(original.parent!); f.request.parent.runId = 'other-run';
  outcome(f.inspect(), 'REJECTED', 'PARENT_MISMATCH');
  f.request.parent = structuredClone(original.parent!); f.request.parent.manifest.sha256 = OTHER_HASH;
  outcome(f.inspect(), 'UNCONFIRMED', 'ARTIFACT_NOT_RECORDED');
  f.request.parent = structuredClone(original.parent!);
  f.request.candidate.job.sourceRefs = [f.addedSource];
  outcome(f.inspect(), 'REJECTED', 'SOURCE_LINEAGE_MISMATCH');
  f.request.candidate.job.sourceRefs = original.candidate.job.sourceRefs.map(ref =>
    ref.id === f.source.id ? { ...ref, revision: ref.revision + 1 } : ref);
  outcome(f.inspect(), 'REJECTED', 'SOURCE_LINEAGE_MISMATCH');
});

test('reciprocal candidate and parent INTENTs in the same run are a parent mismatch', t => {
  const f = fixture(t, { parent: true, parentIntent: { parentAttemptId: 'candidate' } });
  outcome(f.inspect(), 'REJECTED', 'PARENT_MISMATCH');
});

test('a registered grandparent is not a reverse edge to the candidate', t => {
  const f = fixture(t, { parent: true, seed: false }), grandparent = f.request.parent!;
  const parent = f.register('middle', OTHER_HASH, [f.source], grandparent.receipt.id);
  const child = f.register('leaf', HASH, [f.addedSource], parent.receipt.id);
  f.seed(parent, grandparent.attemptId, 'COMPLETED');
  f.request.parent = parent; f.request.candidate = child;
  f.request.evaluation.eventId = passAttempt(f, child, parent.attemptId).evaluationId;
  outcome(f.inspect(), 'REVIEWABLE_DECLARATIONS', 'TRUSTED_BINDINGS_REQUIRED');
});

test('a reverse INTENT with the same attempt names in another run is unrelated', t => {
  const f = fixture(t, { parent: true }), parent = f.request.parent!;
  const otherParent = { ...parent, runId: 'other-run', sequence: '0' };
  f.seed(otherParent, f.request.candidate.attemptId, 'COMPLETED');
  outcome(f.inspect(), 'REVIEWABLE_DECLARATIONS', 'TRUSTED_BINDINGS_REQUIRED');
});

test('a reverse INTENT alone does not establish an observed cycle', t => {
  const f = fixture(t, { parent: true, seed: false, parentIntent: { parentAttemptId: 'candidate' } });
  outcome(f.inspect(), 'UNCONFIRMED', 'ATTEMPT_NOT_FOUND');
});

test('parent artifact declarations are required and a revoked supplied receipt is rejected', t => {
  const f = fixture(t, { parent: true });
  f.request.parent!.receipt.currentStatus = 'revoked';
  outcome(f.inspect(), 'REJECTED', 'ARTIFACT_REVOKED');
  f.request.parent!.receipt.currentStatus = 'active'; f.request.candidate.receipt.currentStatus = 'revoked';
  outcome(f.inspect(), 'REJECTED', 'ARTIFACT_REVOKED');
});

test('a direct parent and child cannot claim two results of the same Store job', t => {
  const f = fixture(t, { parent: true, seed: false }), candidate = f.request.candidate, parent = f.request.parent!;
  assert.notEqual(candidate.manifest.sha256, parent.manifest.sha256);
  assert.notEqual(candidate.receipt.id, parent.receipt.id);
  candidate.job = structuredClone(parent.job);
  f.request.evaluation.eventId = passAttempt(f, candidate, parent.attemptId).evaluationId;
  outcome(f.inspect(), 'REJECTED', 'PARENT_MISMATCH');
});

test('distinct registered parent and child jobs can declare identical artifact bytes', t => {
  const f = fixture(t, { parent: true, seed: false }), parent = f.request.parent!;
  const child = f.register('same-bytes-child', parent.manifest.sha256, [f.addedSource], parent.receipt.id);
  assert.notEqual(parent.job.id, child.job.id); assert.notEqual(parent.receipt.id, child.receipt.id);
  f.request.candidate = child;
  f.request.evaluation.eventId = passAttempt(f, child, parent.attemptId).evaluationId;
  outcome(f.inspect(), 'REVIEWABLE_DECLARATIONS', 'TRUSTED_BINDINGS_REQUIRED');
});

for (const [name, gap, reload, evaluation, review, code] of [
  ['unrecorded parent artifact cannot hide the selected evaluation FAIL', 'unrecorded', 'PASS', 'FAIL', 'REJECTED', 'EVALUATION_FAILED'],
  ['parent NOTE cannot hide a candidate reload FAIL', 'parent-note', 'FAIL', 'PASS', 'REJECTED', 'RELOAD_FAILED'],
  ['missing parent and unresolved reload cannot hide evaluation FAIL', 'absent', 'UNKNOWN', 'FAIL', 'REJECTED', 'EVALUATION_FAILED'],
  ['missing reload and candidate NOTE cannot hide evaluation FAIL', 'candidate-note', null, 'FAIL', 'REJECTED', 'EVALUATION_FAILED'],
  ['parent NOTE alone cannot turn an unknown evaluation into a rejection', 'parent-note', 'PASS', 'UNKNOWN', 'UNCONFIRMED', 'ANNOTATED_ATTEMPT'],
  ['missing parent and missing evaluation remain unconfirmed', 'absent', 'PASS', null, 'UNCONFIRMED', 'ATTEMPT_NOT_FOUND'],
] as const) test(name, t => {
  const f = fixture(t, { parent: true, reload, evaluation,
    ...(gap === 'absent' ? { candidateIntent: { parentAttemptId: 'absent-parent' } } : {}) });
  const candidate = f.request.candidate, parent = f.request.parent!;
  if (gap === 'unrecorded') parent.manifest.sha256 = OTHER_HASH;
  if (gap === 'absent') parent.attemptId = 'absent-parent';
  if (gap === 'parent-note') f.note(parent, f.append(parent, 'RELOAD', { artifactDigest: parent.manifest.sha256, result: 'PASS' }));
  if (gap === 'candidate-note') f.note(candidate, f.request.evaluation.eventId);
  outcome(f.inspect(), review, code);
});

test('rejecting an independent failure never settles an earlier activation UNKNOWN', t => {
  const f = fixture(t, { evaluation: 'FAIL' }), candidate = f.request.candidate;
  const earlier = { ...candidate, attemptId: 'unsettled-attempt', sequence: '0' };
  passAttempt(f, earlier);
  f.append(earlier, 'ACTIVATION', { artifactDigest: HASH, state: 'ACTIVE' });
  f.append(earlier, 'ACTIVATION', { artifactDigest: HASH, state: 'UNKNOWN' });
  outcome(f.inspect(), 'REJECTED', 'EVALUATION_FAILED');
  f.request.evaluation.eventId = f.append(candidate, 'EVALUATION', {
    artifactDigest: HASH, policyDigest: POLICY, result: 'PASS', metrics: [] });
  outcome(f.inspect(), 'UNCONFIRMED', 'ACTIVATION_UNKNOWN');
});

test('an UNKNOWN parent activation cannot be hidden behind a completed parent training declaration', t => {
  const f = fixture(t, { parent: true }), parent = f.request.parent!;
  f.append(parent, 'RELOAD', { artifactDigest: PARENT_HASH, result: 'PASS' });
  f.append(parent, 'EVALUATION', { artifactDigest: PARENT_HASH, policyDigest: POLICY, result: 'PASS', metrics: [] });
  f.append(parent, 'ACTIVATION', { artifactDigest: PARENT_HASH, state: 'ACTIVE' });
  f.append(parent, 'ACTIVATION', { artifactDigest: PARENT_HASH, state: 'UNKNOWN' });
  outcome(f.inspect(), 'UNCONFIRMED', 'ACTIVATION_UNKNOWN');
});

test('caller-supplied receipt, manifest implementation and source substitutions never gain authenticated admission', t => {
  const f = fixture(t);
  f.request.candidate.receipt.id = 'unregistered-artifact-alias';
  f.request.candidate.manifest.implementation = 'caller-asserted-implementation';
  f.request.candidate.job.sourceRefs = [{ id: 'unregistered-source', revision: 1 }];
  outcome(f.inspect(), 'REVIEWABLE_DECLARATIONS', 'TRUSTED_BINDINGS_REQUIRED');
});

for (const change of ['revoke', 'revise', 'consent-aba', 'purge', 'switch'] as const)
  test(`${change} invalidates the original current-state snapshot`, t => {
    const f = fixture(t, { parent: true });
    if (change === 'revoke') f.store.revoke(f.scope, f.source);
    if (change === 'revise') f.store.reviseEvent(f.scope, f.source, input('revision').evidence);
    if (change === 'consent-aba') f.store.setLearningConsent(f.store.setLearningConsent(f.scope, false), true);
    if (change === 'purge') f.store.purge(f.scope);
    if (change === 'switch') {
      const other = f.register('other', OTHER_HASH, [f.source]);
      f.store.activateArtifact(f.scope, other.receipt.id);
    }
    outcome(f.inspect(), 'REJECTED', change === 'consent-aba' ? 'STALE_CONSENT' : change === 'purge' ? 'STALE_SCOPE' : 'STALE_RUN');
  });

test('active Store metadata and journal activation history cannot be presented as a new admission', t => {
  const f = fixture(t);
  f.request.expectedRun = f.store.activateArtifact(f.scope, f.request.candidate.receipt.id);
  outcome(f.inspect(), 'REJECTED', 'ALREADY_ACTIVE');
  f.request.expectedRun = f.store.beginRun(f.scope);
  outcome(f.inspect(), 'REVIEWABLE_DECLARATIONS', 'TRUSTED_BINDINGS_REQUIRED');
  f.append(f.request.candidate, 'ACTIVATION', { artifactDigest: HASH, state: 'ACTIVE' });
  outcome(f.inspect(), 'REJECTED', 'ACTIVATION_ALREADY_RECORDED');
  f.append(f.request.candidate, 'ACTIVATION', { artifactDigest: HASH, state: 'UNKNOWN' });
  outcome(f.inspect(), 'UNCONFIRMED', 'ACTIVATION_UNKNOWN');
});

test('rolled-back declarations do not grant permission for reactivation', t => {
  const f = fixture(t);
  f.append(f.request.candidate, 'ACTIVATION', { artifactDigest: HASH, state: 'ACTIVE' });
  f.append(f.request.candidate, 'ACTIVATION', { artifactDigest: HASH, state: 'ROLLED_BACK' });
  outcome(f.inspect(), 'REJECTED', 'ACTIVATION_ALREADY_RECORDED');
});

for (const runId of ['synthetic-run', 'another-run'])
  for (const state of ['ACTIVE', 'ROLLED_BACK', 'UNKNOWN'] as const)
    test(`another PASS attempt in ${runId} cannot hide the same job/artifact activation ${state}`, t => {
      const f = fixture(t), prior = f.request.candidate;
      f.append(prior, 'ACTIVATION', { artifactDigest: HASH, state: 'ACTIVE' });
      if (state !== 'ACTIVE') f.append(prior, 'ACTIVATION', { artifactDigest: HASH, state });
      const next = { ...structuredClone(prior), runId, attemptId: 'another-attempt', runnerId: 'another-runner', sequence: '0' };
      f.request.evaluation.eventId = passAttempt(f, next).evaluationId;
      f.request.candidate = next;
      const before = f.journal.status(), image = f.store.snapshot(), first = f.inspect();
      outcome(first, state === 'UNKNOWN' ? 'UNCONFIRMED' : 'REJECTED',
        state === 'UNKNOWN' ? 'ACTIVATION_UNKNOWN' : 'ACTIVATION_ALREADY_RECORDED');
      assert.deepEqual(f.inspect(), first);
      assert.deepEqual(f.journal.status(), before); assert.deepEqual(f.store.snapshot(), image);
    });

for (const state of ['ACTIVE', 'ROLLED_BACK'] as const)
  test(`a later ${state} in another attempt cannot settle earlier activation UNKNOWN`, t => {
    const f = fixture(t), prior = f.request.candidate;
    f.append(prior, 'ACTIVATION', { artifactDigest: HASH, state: 'ACTIVE' });
    f.append(prior, 'ACTIVATION', { artifactDigest: HASH, state: 'UNKNOWN' });
    const next = { ...structuredClone(prior), attemptId: 'another-attempt', sequence: '0' };
    f.request.evaluation.eventId = passAttempt(f, next).evaluationId;
    f.append(next, 'ACTIVATION', { artifactDigest: HASH, state: 'ACTIVE' });
    if (state === 'ROLLED_BACK') f.append(next, 'ACTIVATION', { artifactDigest: HASH, state });
    f.request.candidate = next;
    outcome(f.inspect(), 'UNCONFIRMED', 'ACTIVATION_UNKNOWN');
  });

for (const state of ['ACTIVE', 'ROLLED_BACK', 'UNKNOWN'] as const)
  test(`a supplied parent's other attempt retains ${state} activation semantics`, t => {
    const f = fixture(t, { parent: true });
    const prior = { ...structuredClone(f.request.parent!), runId: 'another-run', attemptId: 'another-parent-attempt', sequence: '0' };
    passAttempt(f, prior);
    f.append(prior, 'ACTIVATION', { artifactDigest: PARENT_HASH, state: 'ACTIVE' });
    if (state !== 'ACTIVE') f.append(prior, 'ACTIVATION', { artifactDigest: PARENT_HASH, state });
    outcome(f.inspect(), state === 'UNKNOWN' ? 'UNCONFIRMED' : 'REVIEWABLE_DECLARATIONS',
      state === 'UNKNOWN' ? 'ACTIVATION_UNKNOWN' : 'TRUSTED_BINDINGS_REQUIRED');
  });

test('candidate STEP note preserves a prior activation duplicate', t => {
  const f = fixture(t), prior = f.request.candidate;
  f.append(prior, 'ACTIVATION', { artifactDigest: HASH, state: 'ACTIVE' });
  const next = { ...structuredClone(prior), attemptId: 'next-attempt', sequence: '0' };
  const { stepId, evaluationId } = passAttempt(f, next);
  f.note(next, stepId);
  f.request.candidate = next;
  f.request.evaluation.eventId = evaluationId;
  outcome(f.inspect(), 'REJECTED', 'ACTIVATION_ALREADY_RECORDED');
});

test('selected activation UNKNOWN survives a NOTE', t => {
  const f = fixture(t), candidate = f.request.candidate;
  f.append(candidate, 'ACTIVATION', { artifactDigest: HASH, state: 'ACTIVE' });
  const unknownId = f.append(candidate, 'ACTIVATION', { artifactDigest: HASH, state: 'UNKNOWN' });
  f.note(candidate, unknownId);
  outcome(f.inspect(), 'UNCONFIRMED', 'ACTIVATION_UNKNOWN');
});

test('parent NOTE preserves keyed parent activation UNKNOWN', t => {
  const f = fixture(t, { parent: true }), parent = f.request.parent!;
  const prior = { ...structuredClone(parent), runId: 'prior-run', sequence: '0' };
  passAttempt(f, prior);
  f.append(prior, 'ACTIVATION', { artifactDigest: PARENT_HASH, state: 'ACTIVE' });
  const reloadId = f.append(parent, 'RELOAD', { artifactDigest: PARENT_HASH, result: 'PASS' });
  f.note(parent, reloadId);
  outcome(f.inspect(), 'UNCONFIRMED', 'ANNOTATED_ATTEMPT');
  f.append(prior, 'ACTIVATION', { artifactDigest: PARENT_HASH, state: 'UNKNOWN' });
  outcome(f.inspect(), 'UNCONFIRMED', 'ACTIVATION_UNKNOWN');
});

test('missing candidate retains keyed activation history', t => {
  const f = fixture(t, { seed: false });
  const prior = { ...structuredClone(f.request.candidate), runId: 'prior-run', sequence: '0' };
  passAttempt(f, prior);
  outcome(f.inspect(), 'UNCONFIRMED', 'ATTEMPT_NOT_FOUND');
  f.append(prior, 'ACTIVATION', { artifactDigest: HASH, state: 'ACTIVE' });
  outcome(f.inspect(), 'REJECTED', 'ACTIVATION_ALREADY_RECORDED');
  f.append(prior, 'ACTIVATION', { artifactDigest: HASH, state: 'UNKNOWN' });
  outcome(f.inspect(), 'UNCONFIRMED', 'ACTIVATION_UNKNOWN');
});

test('the same artifact digest under an unrelated job does not inherit its activation UNKNOWN', t => {
  const f = fixture(t), other = f.register('unrelated-job', HASH, [f.source]);
  passAttempt(f, other);
  f.append(other, 'ACTIVATION', { artifactDigest: HASH, state: 'ACTIVE' });
  f.append(other, 'ACTIVATION', { artifactDigest: HASH, state: 'UNKNOWN' });
  outcome(f.inspect(), 'REVIEWABLE_DECLARATIONS', 'TRUSTED_BINDINGS_REQUIRED');
});

test('another artifact digest under the same job in another attempt does not contaminate the candidate', t => {
  const f = fixture(t);
  const other = { ...structuredClone(f.request.candidate), attemptId: 'another-artifact-attempt', sequence: '0',
    manifest: { ...f.request.candidate.manifest, sha256: OTHER_HASH } };
  passAttempt(f, other);
  f.append(other, 'ACTIVATION', { artifactDigest: OTHER_HASH, state: 'ACTIVE' });
  f.append(other, 'ACTIVATION', { artifactDigest: OTHER_HASH, state: 'UNKNOWN' });
  outcome(f.inspect(), 'REVIEWABLE_DECLARATIONS', 'TRUSTED_BINDINGS_REQUIRED');
});

for (const target of ['candidate', 'parent'] as const)
  test(`${target} attempt-wide activation UNKNOWN for another artifact does not contaminate the selected artifact`, t => {
    const f = fixture(t, { parent: true }), identity = f.request[target]!;
    f.append(identity, 'ARTIFACT', { artifactDigest: OTHER_HASH, artifactKind: 'EXPORT' });
    f.append(identity, 'RELOAD', { artifactDigest: OTHER_HASH, result: 'PASS' });
    f.append(identity, 'EVALUATION', { artifactDigest: OTHER_HASH, policyDigest: POLICY, result: 'PASS', metrics: [] });
    f.append(identity, 'ACTIVATION', { artifactDigest: OTHER_HASH, state: 'ACTIVE' });
    f.append(identity, 'ACTIVATION', { artifactDigest: OTHER_HASH, state: 'UNKNOWN' });
    assert.equal(f.journal.readAttempt(identity.runId, identity.attemptId).projection.activation, 'UNKNOWN');
    outcome(f.inspect(), 'REVIEWABLE_DECLARATIONS', 'TRUSTED_BINDINGS_REQUIRED');
  });

test('scope and journal permissions stay independent; neither a denial nor a closed owner yields reviewable output', t => {
  const f = fixture(t); f.authority.read = false;
  outcome(f.inspect(), 'UNCONFIRMED', 'JOURNAL_UNAVAILABLE');
  f.authority.read = true;
  outcome(f.inspect(), 'UNCONFIRMED', 'JOURNAL_UNAVAILABLE');
  f.journal.close(); outcome(f.inspect(), 'UNCONFIRMED', 'JOURNAL_UNAVAILABLE');
});

test('complete-looking evidence in an incomplete archive prefix remains unconfirmed', t => {
  const f = fixture(t), path = join(f.directory, TJ_DISK.archiveName);
  f.journal.close(); appendFileSync(path, 'SYNTHETIC incomplete next frame');
  const reopened = TrainingJournal.open({ directory: f.directory, journalId: 'synthetic-admission',
    authority: () => f.authority, readOnly: true });
  t.after(() => reopened.close());
  assert.equal(reopened.readAttempt('synthetic-run', 'candidate').projection.evaluations[HASH], 'PASS');
  outcome(inspect(f.store, reopened, f.request), 'UNCONFIRMED', 'JOURNAL_INCOMPLETE');
});

test('journal changes during inspection do not return a mixed snapshot', t => {
  const f = fixture(t), read = f.journal.readEvent.bind(f.journal);
  let changed = false;
  f.journal.readEvent = sequence => {
    const value = read(sequence);
    if (!changed) {
      changed = true;
      f.append(f.request.candidate, 'EVALUATION', { artifactDigest: HASH, policyDigest: POLICY, result: 'UNKNOWN', metrics: [] });
    }
    return value;
  };
  outcome(f.inspect(), 'UNCONFIRMED', 'JOURNAL_CHANGED');
});

test('a current pointer switch during journal reads is caught by the final Store check', t => {
  const f = fixture(t), other = f.register('other', OTHER_HASH, [f.source]);
  const read = f.journal.readEvent.bind(f.journal); let changed = false;
  f.journal.readEvent = sequence => {
    const value = read(sequence);
    if (!changed) { changed = true; f.store.activateArtifact(f.scope, other.receipt.id); }
    return value;
  };
  outcome(f.inspect(), 'REJECTED', 'STALE_RUN');
});

test('final Store check fences a parent mismatch', t => {
  const f = fixture(t, { parent: true, seed: false, parentIntent: { datasetDigest: OTHER_HASH } });
  const status = f.journal.status.bind(f.journal);
  let reads = 0;
  f.journal.status = () => {
    const snapshot = status();
    if (++reads === 2) f.store.setLearningConsent(f.scope, false);
    return snapshot;
  };
  outcome(f.inspect(), 'REJECTED', 'STALE_CONSENT');
});

test('malformed comparisons and owner exceptions return fixed codes without private payloads', t => {
  const f = fixture(t), original = structuredClone(f.request);
  f.request.candidate.manifest.sha256 = 'not-a-digest';
  outcome(f.inspect(), 'REJECTED', 'INVALID_REQUEST');
  f.request.candidate = original.candidate;
  f.journal.status = () => { throw Error('SYNTHETIC_PRIVATE_EXCEPTION_PAYLOAD'); };
  outcome(f.inspect(), 'UNCONFIRMED', 'JOURNAL_UNAVAILABLE');
  assert.equal(JSON.stringify(f.inspect()).includes('PRIVATE'), false);
});
