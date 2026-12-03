// Legacy declaration inspection only: a checkpoint declaration is not a version manifest.
// Do not replace its digest or append ARTIFACT/EXPORT to manufacture a versioned activation.
// Sleep-plan/dream material, real weights, model execution and activation are outside this test.
import assert from 'node:assert/strict';
import { test, type TestContext } from 'node:test';
import { mkdtempSync, readFileSync, realpathSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import { MemoryStore } from '../src/store.ts';
import { TrainingJournal, TJ_DISK } from '../src/training-journal.ts';
import { SyntheticTrainAdapter } from '../src/train-adapter-lifecycle.ts';
import type { PrepareTrainingInput, SyntheticCheckpointInput, SyntheticTrainer,
  SyntheticTrainingOutcome, SyntheticTrainingPlan } from '../src/train-adapter-lifecycle.ts';
import { OFFICIAL_TRAINING_BASE, plasticSnapshotDigest, trainingAdapterSnapshotDigest,
  trainingArtifactVersionDigest } from '../src/training-artifact-version.ts';
import type { TrainingVersionRequest } from '../src/training-artifact-version.ts';
import { inspectTrainingActivationAdmission } from '../src/training-activation-admission.ts';

const hash = (n: number) => n.toString(16).padStart(64, '0');
function deferred<T>() {
  let resolve!: (value: T) => void;
  const promise = new Promise<T>(done => { resolve = done; });
  return { promise, resolve };
}
async function observeCallbacks() { await new Promise<void>(resolve => setImmediate(resolve)); }

function fixture(t: TestContext, scenario: 'completed' | 'cancelled') {
  const store = new MemoryStore(':memory:', { clock: { wall: () => 1_000, monotonic: () => 0 } });
  t.after(() => store.close());
  // This trusted fixture explicitly creates a synthetic training source and learning consent.
  // A sleep-plan reference or historical dream receipt is never used as training permission.
  const scope = store.setLearningConsent(store.ensureScope({ tenantId: 'synthetic-training',
    subjectId: 'fixture-subject', personaId: 'fixture-persona', relationshipId: scenario }), true);
  const source = store.acceptEvent(scope, { source: 'synthetic-training', eventKey: 'selected-fixture',
    evidence: { speakerId: 'fixture-subject', speakerRole: 'subject', mode: 'self_report',
      selectedText: 'SYNTHETIC training fixture; no real experience or dream input.', occurredAt: null } });
  const job = store.beginJob(scope, [source], 'training');
  const lease = store.claimLease(scope, job.id);
  const expectedRun = store.beginRun(scope);
  const directory = realpathSync(mkdtempSync(join(tmpdir(), 'train-adapter-admission-' + scenario + '-')));
  t.diagnostic('Retained SYNTHETIC ' + scenario + ' journal: ' + directory);
  const journal = TrainingJournal.create({ directory, journalId: 'synthetic-composition',
    authority: () => ({ scopeId: scope.id, generation: String(scope.generation),
      consentRevision: String(scope.consentRevision), runtimeId: 'synthetic-runtime',
      now: 1_000, expiresAt: 100_000, read: true, write: true, export: true }) });
  t.after(() => journal.close());
  const activation = t.mock.method(store, 'activateArtifact', () => { throw Error('Activation is outside this synthetic inspection'); });

  const binding = { baseDigest: hash(1), layoutDigest: hash(2) };
  const rootData = { ...binding, weightsDigest: hash(3), parentSnapshotDigest: null, absorbedAdapterDigest: null };
  const root = { ...rootData, digest: plasticSnapshotDigest(rootData) };
  const inputVersion: TrainingVersionRequest = { executionMode: 'SYNTHETIC_FIXTURE', operation: 'ACTIVATE',
    baseline: { ...binding, modelId: OFFICIAL_TRAINING_BASE, initialSnapshotDigest: root.digest },
    target: { ...binding, plasticSnapshotDigest: root.digest, adapterDigest: null },
    current: null, snapshots: [root], adapters: [], revocations: [] };
  const input: PrepareTrainingInput = { executionMode: 'SYNTHETIC_FIXTURE', runId: 'synthetic-' + scenario,
    attemptId: 'original-attempt', runnerId: 'synthetic-runner', job, leaseToken: lease.token,
    datasetDigest: hash(4), splitDigest: hash(5), tokenizerDigest: hash(6), configDigest: hash(7),
    evaluationPolicyDigest: hash(8), plannedSteps: '3', inputVersion, outputKind: 'ADAPTER' };
  const adapterData = { ...binding, weightsDigest: hash(9), plasticSnapshotDigest: root.digest, parentAdapterDigest: null };
  const adapter = { ...adapterData, digest: trainingAdapterSnapshotDigest(adapterData) };
  const checkpointInput: SyntheticCheckpointInput = { version: { ...inputVersion, current: inputVersion.target,
    target: { ...inputVersion.target, adapterDigest: adapter.digest }, adapters: [adapter] },
    parentVersionDigest: trainingArtifactVersionDigest(inputVersion.target), weightsDigest: adapter.weightsDigest,
    optimizerDigest: hash(10), rngDigest: hash(11), dataPositionDigest: hash(12), completedSteps: '3',
    datasetDigest: input.datasetDigest, tokenizerDigest: input.tokenizerDigest, configDigest: input.configDigest };

  const started = deferred<void>(), result = deferred<{ outcome: SyntheticTrainingOutcome }>(), settled = deferred<void>();
  let submits = 0, cancels = 0, checkpoints = 0;
  let submittedPlan: SyntheticTrainingPlan | null = null;
  const trainer: SyntheticTrainer = { executionMode: 'SYNTHETIC_FIXTURE', runnerId: input.runnerId,
    submit(plan) {
      submits++; submittedPlan = plan;
      return { started: started.promise, result: result.promise, settled: settled.promise,
        cancel() { cancels++; }, async checkpoint() { checkpoints++; return checkpointInput; } };
    } };
  const owner = new SyntheticTrainAdapter(store, journal, trainer);
  return { store, scope, source, job, lease, expectedRun, directory, journal, activation, input,
    owner, started, result, settled, stats: () => ({ submits, cancels, checkpoints, submittedPlan }) };
}

test('legacy inspection consumes actual synthetic lifecycle history: completion stays unconfirmed and cancellation stays UNKNOWN', async t => {
  for (const scenario of ['completed', 'cancelled'] as const) {
    const f = fixture(t, scenario);
    const prepared = f.owner.prepare(f.input);
    // Freeze these from the original preparation, before reading any journal declarations.
    const expectedIntent = Object.freeze({ requestDigest: prepared.requestDigest,
      datasetDigest: f.input.datasetDigest, modelDigest: prepared.inputVersionDigest });
    assert.equal(f.journal.status().events, 0);
    assert.equal(f.stats().submits, 0);
    const handle = f.owner.run(prepared);
    assert.equal(f.owner.run(prepared), handle);
    assert.equal(f.stats().submits, 1);
    const submittedPlan = f.stats().submittedPlan;
    assert.ok(submittedPlan);
    // copyJson deliberately uses null-prototype records; compare every native Job field.
    assert.equal(submittedPlan.job.id, f.job.id);
    assert.deepEqual({ ...submittedPlan.job.epoch }, f.job.epoch);
    assert.deepEqual(submittedPlan.job.sourceRefs.map(ref => ({ id: ref.id, revision: ref.revision })), f.job.sourceRefs);
    assert.deepEqual(f.job.sourceRefs, [{ id: f.source.id, revision: f.source.revision }]);
    assert.equal(f.owner.status(handle).state, 'NOT_STARTED');
    assert.equal(f.owner.status(handle).physical, 'HELD');

    f.started.resolve(); await observeCallbacks();
    assert.equal(f.owner.status(handle).state, 'RUNNING');
    const pendingCheckpoint = f.owner.checkpoint(handle);
    assert.equal(f.owner.checkpoint(handle), pendingCheckpoint);
    const checkpoint = await pendingCheckpoint;
    assert.equal(f.stats().checkpoints, 1);
    assert.equal(checkpoint.requestDigest, prepared.requestDigest);
    assert.equal(checkpoint.parentVersionDigest, prepared.inputVersionDigest);
    assert.equal(checkpoint.assurance, 'NOT_AUTHENTICATED');
    assert.equal(checkpoint.weights, 'NOT_VERIFIED');
    assert.equal(checkpoint.resume, 'NOT_ADMITTED');
    assert.equal(checkpoint.snapshotConsistency, 'NOT_VERIFIED');
    assert.notEqual(checkpoint.checkpointDigest, checkpoint.versionDigest);
    assert.deepEqual(f.journal.readAttempt(f.input.runId, f.input.attemptId).projection.artifacts,
      [checkpoint.checkpointDigest]);

    if (scenario === 'cancelled') {
      f.owner.cancel(handle); f.owner.cancel(handle);
      assert.equal(f.stats().cancels, 1);
      assert.equal(f.owner.status(handle).state, 'UNKNOWN');
      assert.equal(f.owner.status(handle).physical, 'HELD');
      assert.equal(f.owner.status(handle).usable, false);
    }
    // For cancellation this is a late success; it must not replace the recorded UNKNOWN.
    const terminalBeforeLateResult = scenario === 'cancelled' ? f.journal.readEvent(4).event : null;
    f.result.resolve({ outcome: 'COMPLETED' }); await observeCallbacks();
    const expectedState = scenario === 'cancelled' ? 'UNKNOWN' : 'COMPLETED';
    assert.equal(f.owner.status(handle).state, expectedState);
    assert.equal(f.owner.status(handle).physical, 'HELD');
    assert.equal(f.owner.status(handle).usable, scenario === 'completed');
    if (terminalBeforeLateResult) assert.deepEqual(f.journal.readEvent(4).event, terminalBeforeLateResult);
    const terminalBeforeSettlement = f.journal.readEvent(4).event;
    assert.ok(terminalBeforeSettlement.kind === 'TERMINAL');
    assert.equal(terminalBeforeSettlement.data.outcome, expectedState);

    f.settled.resolve(); await observeCallbacks();
    assert.equal(f.owner.status(handle).state, expectedState);
    assert.equal(f.owner.status(handle).physical, 'SETTLED');
    assert.equal(f.owner.status(handle).usable, scenario === 'completed');
    assert.equal(f.owner.run(prepared), handle);
    assert.deepEqual(f.journal.readEvent(4).event, terminalBeforeSettlement);
    assert.equal(f.stats().submits, 1);
    assert.equal(f.stats().cancels, scenario === 'cancelled' ? 1 : 0);
    assert.equal(f.stats().checkpoints, 1);

    const lifecycleEvents = Array.from({ length: f.journal.status().events }, (_, i) => f.journal.readEvent(i + 1).event);
    assert.deepEqual(lifecycleEvents.map(event => event.kind), ['INTENT', 'STARTED', 'ARTIFACT', 'TERMINAL']);
    const intent = lifecycleEvents[0], artifact = lifecycleEvents[2];
    assert.ok(intent?.kind === 'INTENT');
    assert.deepEqual({ requestDigest: intent.data.requestDigest, datasetDigest: intent.data.datasetDigest,
      modelDigest: intent.data.modelDigest }, expectedIntent);
    assert.equal(intent.data.parentAttemptId, null);
    assert.ok(artifact?.kind === 'ARTIFACT');
    assert.deepEqual(artifact.data, { artifactDigest: checkpoint.checkpointDigest, artifactKind: 'CHECKPOINT' });

    // All lifecycle callbacks are now observed terminal/settled. Do not call this owner again.
    // Explicit Store metadata registration is neither training completion nor model activation.
    const manifest = { sha256: checkpoint.checkpointDigest, implementation: 'synthetic-checkpoint-declaration-only' };
    const receipt = f.store.registerArtifact(f.scope, f.job.id, f.lease.token, manifest);
    const beforeReview = f.journal.readAttempt(f.input.runId, f.input.attemptId).projection;
    const envelope = { version: 1, executionMode: 'SYNTHETIC_FIXTURE', datasetOrigin: 'SYNTHETIC',
      runId: f.input.runId, attemptId: f.input.attemptId, runnerId: f.input.runnerId, jobId: f.job.id };
    // These two PASS values are synthetic review claims, not executed reload/evaluation facts.
    // The actual lifecycle's INTENT/STARTED/ARTIFACT/TERMINAL are never supplied by this fixture.
    f.journal.append(JSON.stringify({ ...envelope, eventId: 'synthetic-review-reload',
      sequence: String(BigInt(beforeReview.sequence) + 1n), kind: 'RELOAD',
      data: { artifactDigest: checkpoint.checkpointDigest, result: 'PASS' } }));
    const evaluationId = 'synthetic-review-evaluation';
    f.journal.append(JSON.stringify({ ...envelope, eventId: evaluationId,
      sequence: String(BigInt(beforeReview.sequence) + 2n), kind: 'EVALUATION',
      data: { artifactDigest: checkpoint.checkpointDigest, policyDigest: f.input.evaluationPolicyDigest,
        result: 'PASS', metrics: [] } }));
    const projection = f.journal.readAttempt(f.input.runId, f.input.attemptId).projection;
    const request: Parameters<typeof inspectTrainingActivationAdmission>[2] = {
      candidate: { runId: f.input.runId, attemptId: f.input.attemptId, runnerId: f.input.runnerId,
        sequence: projection.sequence, job: f.job, receipt, manifest, expectedIntent },
      parent: null, evaluation: { eventId: evaluationId, policyDigest: f.input.evaluationPolicyDigest },
      expectedRun: f.expectedRun };
    const storeBefore = f.store.snapshot(), journalBefore = f.journal.status();
    const archiveBefore = readFileSync(join(f.directory, TJ_DISK.archiveName));
    const inspected = inspectTrainingActivationAdmission(f.store, f.journal, request);
    assert.deepEqual(inspected, { review: scenario === 'cancelled' ? 'UNCONFIRMED' : 'REVIEWABLE_DECLARATIONS',
      admission: 'UNCONFIRMED', code: scenario === 'cancelled' ? 'TRAINING_UNKNOWN' : 'TRUSTED_BINDINGS_REQUIRED',
      assurance: 'NOT_AUTHENTICATED', activation: 'NOT_PERFORMED' });
    assert.deepEqual(inspectTrainingActivationAdmission(f.store, f.journal, request), inspected);
    assert.deepEqual(f.store.snapshot(), storeBefore);
    assert.deepEqual(f.journal.status(), journalBefore);
    assert.deepEqual(readFileSync(join(f.directory, TJ_DISK.archiveName)), archiveBefore);
    assert.deepEqual(lifecycleEvents.map((_, i) => f.journal.readEvent(i + 1).event), lifecycleEvents);
    assert.equal(journalBefore.events, 6);
    assert.equal(journalBefore.realTrainingPerformed, false);
    assert.equal(projection.state, expectedState);
    assert.deepEqual(projection.artifacts, [checkpoint.checkpointDigest]);
    assert.equal(projection.artifacts.includes(checkpoint.versionDigest), false);
    assert.equal(f.activation.mock.callCount(), 0);
    assert.equal(f.stats().submits, 1);
    assert.equal(f.stats().cancels, scenario === 'cancelled' ? 1 : 0);
    // "active" in the registration receipt still means registered metadata, not an active target.
    assert.equal(receipt.currentStatus, 'active');
    assert.throws(() => f.store.beginRun(f.scope, receipt.id), /ARTIFACT_NOT_ACTIVE/);
  }
});
