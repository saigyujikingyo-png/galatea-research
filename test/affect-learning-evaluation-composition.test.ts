import assert from 'node:assert/strict';
import { createHash } from 'node:crypto';
import { closeSync, existsSync, fsyncSync, mkdtempSync, openSync, readFileSync, realpathSync, writeFileSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { isAbsolute, join } from 'node:path';
import { test, type TestContext } from 'node:test';
import { evaluateAndActivateAffectCandidate, freezeAffectLearningPolicy } from '../scripts/affect-learning-cycle-check.ts';
import type { AffectLearningComparison } from '../scripts/affect-learning-cycle-check.ts';
import { createAffectNetwork, loadAffectWeights } from '../src/affect-network.ts';
import type { AffectFrame, AffectResult } from '../src/affect-network.ts';
import type { LearningOutcomePolicy } from '../src/learning-outcome-evaluator.ts';
import { createLocalModelActivationCore, LOCAL_AFFECT_BASE_DIGEST, localAffectLayoutDigest,
  localModelArtifactManifest } from '../src/local-model-activation-core.ts';
import type { LocalModelProtocol, LocalModelSample } from '../src/local-model-activation-core.ts';
import { MemoryStore } from '../src/store.ts';
import { plasticSnapshotDigest } from '../src/training-artifact-version.ts';
import type { PlasticSnapshot } from '../src/training-artifact-version.ts';

function freeze<T>(value: T): T {
  if (value !== null && typeof value === 'object') {
    Object.values(value).forEach(freeze); Object.freeze(value);
  }
  return value;
}
// Frozen synthetic mechanism protocol, declared before any candidate forward. Language identifiers
// are stratification labels, not evidence of natural-language comprehension. Every language/cohort
// has two distinct temporal/source families with both binary labels; no training family is reused.
const POLICY: LearningOutcomePolicy = freeze({ nllEpsilon: 1e-12, eceBins: 5,
  bootstrapIterations: 200, bootstrapSeed: 0x36c051,
  minimumSamplesPerCohort: 4, minimumFamiliesPerCohort: 2, minimumNllGain: 0.05,
  maximumHeldoutBrierIncrease: 0.01, maximumHeldoutEceIncrease: 0.01, maximumHeldoutAccuracyDrop: 0,
  maximumRetentionNllIncrease: 0.01, maximumRetentionBrierIncrease: 0.01,
  maximumRetentionEceIncrease: 0.01, maximumRetentionAccuracyDrop: 0, maximumForgettingRate: 0 });

function signal(value: number | null, elapsedMs = 10, age = 0, event = true, pressure = 0): AffectFrame {
  const values = Array<number>(16).fill(0), mask = Array<boolean>(16).fill(false), agesMs = Array<number>(16).fill(0);
  if (value !== null) { values[2] = value; mask[2] = true; agesMs[2] = age; }
  if (pressure) { values[9] = pressure; mask[9] = true; }
  return freeze({ values, mask, agesMs, elapsedMs, event });
}
type Family = Readonly<{ language: LocalModelSample['language']; cohort: LocalModelSample['cohort'];
  id: string; frames: (label: 0 | 1) => readonly AffectFrame[] }>;
const near = (label: 0 | 1, low: number): number => label ? 1 - low : low;
const FAMILIES: readonly Family[] = Object.freeze<Family[]>([
  { language: 'en', cohort: 'heldout', id: 'contact-ramp', frames: y => [signal(near(y, 0.35)), signal(near(y, 0.15), 40)] },
  { language: 'en', cohort: 'heldout', id: 'interruption-recovery', frames: y =>
    [signal(near(y ? 0 : 1, 0.12)), signal(null, 200, 0, false), signal(near(y, 0.2), 30)] },
  { language: 'zh', cohort: 'heldout', id: 'late-evidence', frames: y => [signal(null), signal(near(y, 0.22), 300)] },
  { language: 'zh', cohort: 'heldout', id: 'repeated-confirmation', frames: y =>
    [signal(near(y, 0.35)), signal(near(y, 0.3), 50), signal(near(y, 0.1), 25)] },
  { language: 'ja', cohort: 'heldout', id: 'age-shift', frames: y =>
    [signal(near(y, 0.2), 10, 3000), signal(null, 1000, 0, false), signal(near(y, 0.18), 20, 17)] },
  { language: 'ja', cohort: 'heldout', id: 'reversal', frames: y =>
    [signal(near(y ? 0 : 1, 0.12)), signal(near(y, 0.12), 80)] },
  { language: 'en', cohort: 'retention', id: 'pause-recall', frames: y =>
    [signal(near(y, 0.24)), signal(null, 250, 0, false), signal(near(y, 0.24), 5, 1)] },
  { language: 'en', cohort: 'retention', id: 'low-intensity', frames: y =>
    [signal(near(y, 0.32)), signal(near(y, 0.28), 70)] },
  { language: 'zh', cohort: 'retention', id: 'missing-interval', frames: y =>
    [signal(near(y, 0.27)), signal(null, 100, 0, false), signal(near(y, 0.27), 45)] },
  { language: 'zh', cohort: 'retention', id: 'pressure-distractor', frames: y =>
    [signal(near(y, 0.26), 10, 0, true, 0.9), signal(near(y, 0.23), 60, 0, true, 0.3)] },
  { language: 'ja', cohort: 'retention', id: 'long-delay', frames: y =>
    [signal(near(y, 0.21)), signal(null, 2000, 0, false), signal(near(y, 0.19), 15)] },
  { language: 'ja', cohort: 'retention', id: 'alternating-distractor', frames: y =>
    [signal(near(y ? 0 : 1, 0.1)), signal(near(y, 0.3), 45), signal(near(y, 0.16), 90)] },
]);
const PROTOCOL: LocalModelProtocol = freeze({ id: 'independent-affect-temporal-development-v1', outputIndex: 2,
  trainingFamilyIds: ['separate-synthetic-training-family'], minimumNllGain: 0.05, maximumRetentionNllIncrease: 0.01,
  samples: FAMILIES.flatMap(family => ([0, 1] as const).map(label => ({
    sampleId: `${family.language}-${family.cohort}-${family.id}-${label}`,
    familyId: `${family.language}-${family.cohort}-${family.id}`, language: family.language,
    cohort: family.cohort, label, frames: family.frames(label),
  }))) });

// Nonzero original H1 test matrices. The candidate increases the actual production readout of a
// recurrent signal; the reference forwards and evaluator are the original production functions.
function model(gain: number, inputFeature = 2, outputIndex = 2) {
  const bytes = new Uint8Array(186 * 4), view = new DataView(bytes.buffer);
  const put = (i: number, value: number) => view.setFloat32(i * 4, value, true);
  put(96 + inputFeature, 4); put(146, 0.4); put(148, -8); put(149, -2); put(153, 1000); put(154 + outputIndex, gain);
  const digest = createHash('sha256').update(bytes).digest('hex');
  const manifest = { format: 'affect-leaky-gru-v1', featureSchema: 'affect-feature16-v1', hiddenSize: 1, weightsSha256: digest };
  return { bytes, manifest, digest, weights: loadAffectWeights(manifest, bytes, digest) };
}
function version(value: ReturnType<typeof model>, parentSnapshotDigest: string | null): PlasticSnapshot {
  const data = { baseDigest: LOCAL_AFFECT_BASE_DIGEST, layoutDigest: localAffectLayoutDigest(value.weights),
    weightsDigest: value.digest, parentSnapshotDigest, absorbedAdapterDigest: null };
  return freeze({ ...data, digest: plasticSnapshotDigest(data) });
}
function available(value: AffectResult) {
  if (value.status !== 'available') assert.fail('native forward unavailable');
  return value;
}
function fixture(t: TestContext, protocol = PROTOCOL, inputFeature = 2) {
  let access: ((value: unknown) => void) | null = null, eventId = 0;
  const store = new MemoryStore(':memory:', { clock: { wall: () => 1000, monotonic: () => 0 },
    aroundAccess(operation) { const value = operation(); access?.(value); return value; } });
  const scope = store.setLearningConsent(store.ensureScope({ tenantId: 'synthetic', subjectId: 'composition',
    personaId: 'numeric', relationshipId: 'local' }), true);
  const source = () => store.acceptEvent(scope, { source: 'synthetic', eventKey: `composition-${eventId++}`,
    evidence: { speakerId: 'composition', speakerRole: 'subject', mode: 'self_report',
      selectedText: 'Original synthetic comparison source.', occurredAt: null } });
  const sourceJob = store.beginJob(scope, [source()]), sourceLease = store.claimLease(scope, sourceJob.id);
  store.propose(scope, sourceJob.id, sourceLease.token, { kind: 'claim', statement: 'Synthetic original source.',
    basis: 'self_report', validFrom: null, validTo: null });
  const memory = { ...store.publish(scope, sourceJob.id, sourceLease.token), revision: 1 };
  const before = model(0.7, inputFeature, protocol.outputIndex), beforeVersion = version(before, null);
  const initialJob = store.beginJob(scope, [memory], 'training'), initialLease = store.claimLease(scope, initialJob.id);
  const receipt = store.registerArtifact(scope, initialJob.id, initialLease.token, localModelArtifactManifest(beforeVersion));
  const run = store.activateArtifact(scope, receipt.id);
  const core = createLocalModelActivationCore({ store, protocol, initial: { run, weights: before.weights,
    version: beforeVersion, registration: { job: initialJob, leaseToken: initialLease.token } } });
  t.after(() => { access = null; core.close(); store.close(); });
  const after = model(4, inputFeature, protocol.outputIndex), afterVersion = version(after, beforeVersion.digest);
  const job = store.beginJob(scope, [source()], 'training', receipt.id), lease = store.claimLease(scope, job.id);
  const candidate = core.prepare({ job, leaseToken: lease.token, version: afterVersion,
    manifest: after.manifest, bytes: after.bytes, cancelSource: null });
  return { store, scope, core, before, after, run, candidate, job, leaseToken: lease.token,
    onAccess(callback: ((value: unknown) => void) | null) { access = callback; } };
}

test('frozen development roster has distinct families in every language and cohort, not duplicated trajectories with new IDs', () => {
  assert.equal(PROTOCOL.samples.length, 24);
  const signatures = FAMILIES.map(family => JSON.stringify(([0, 1] as const).map(family.frames)));
  assert.equal(new Set(signatures).size, FAMILIES.length);
  for (const language of ['en', 'zh', 'ja']) for (const cohort of ['heldout', 'retention']) {
    const samples = PROTOCOL.samples.filter(s => s.language === language && s.cohort === cohort);
    assert.equal(samples.length, 4); assert.equal(new Set(samples.map(s => s.familyId)).size, 2);
    assert.ok(samples.every(s => !PROTOCOL.trainingFamilyIds.includes(s.familyId) && s.frames.length <= 8));
  }
  assert.ok(Object.isFrozen(PROTOCOL.samples[0]!.frames[0]!.values));
});

test('actual evaluate → full FAVORABLE → original activate → rollback changes then restores production forward', t => {
  const f = fixture(t), probe = PROTOCOL.samples[0]!.frames;
  const original = probe.map(frame => available(f.core.predict(frame)).predictions);
  const result = evaluateAndActivateAffectCandidate(f.core, f.candidate, POLICY);
  assert.equal(result.local.localGate, 'ACCEPT'); assert.equal(result.outcome.numericRecommendation, 'FAVORABLE');
  for (const scope of Object.values(result.outcome.byLanguage)) {
    assert.equal(scope.numericRecommendation, 'FAVORABLE');
    assert.equal(scope.heldout.familyCount, 2); assert.equal(scope.retention.familyCount, 2);
    assert.equal(scope.retention.forgetting.eligibleFamilyCount, 2);
  }
  assert.ok(result.activation); f.store.validateRun(result.activation.run);
  assert.equal(result.activation.run.runtimeEpoch, f.run.runtimeEpoch + 1);
  const reference = createAffectNetwork(f.after.weights); t.after(() => reference.close());
  const changed = probe.map(frame => {
    const output = f.core.predict(frame); assert.deepEqual(output, reference.step(frame)); return available(output).predictions;
  });
  assert.notDeepEqual(changed, original);
  const first = result.local.afterPredictions.find(p => p.sampleId === PROTOCOL.samples[0]!.sampleId)!;
  assert.equal(changed.at(-1)![2], first.probabilities[1]);
  const restored = f.core.rollback(result.activation); f.store.validateRun(restored);
  assert.equal(restored.runtimeEpoch, f.run.runtimeEpoch + 2); assert.equal(restored.artifactId, f.run.artifactId);
  assert.deepEqual(probe.map(frame => available(f.core.predict(frame)).predictions), original);
  assert.equal(f.core.status(f.candidate).state, 'ROLLED_BACK');
});

test('the historical 12-sample / one-family-per-language counterexample remains insufficient despite local ACCEPT', t => {
  // Preserve the original activation test's exact numeric roster and H1 readout: its families are
  // merely grouped language labels over the same two signals. This is explicitly insufficient.
  const samples: LocalModelSample[] = [];
  for (const cohort of ['heldout', 'retention'] as const) for (let i = 0; i < 6; i++) {
    const label = i % 2 as 0 | 1;
    samples.push({ sampleId: `${cohort}-${i}`, familyId: `${cohort}-family-${Math.floor(i / 2)}`,
      language: (['zh', 'en', 'ja'] as const)[Math.floor(i / 2)]!, cohort, label,
      frames: [{ values: [label ? 0.8 : 0.2, cohort === 'retention' ? 1 : 0, ...Array<number>(14).fill(0)],
        mask: [true, true, ...Array<boolean>(14).fill(false)], agesMs: Array<number>(16).fill(0), elapsedMs: 10, event: true }] });
  }
  const protocol = freeze({ id: 'local-affect-development-v1', outputIndex: 0, trainingFamilyIds: ['synthetic-training-family'],
    samples, minimumNllGain: 0.05, maximumRetentionNllIncrease: 0.01 });
  const f = fixture(t, protocol, 0), result = evaluateAndActivateAffectCandidate(f.core, f.candidate, POLICY);
  assert.equal(result.local.samples.length, 12); assert.equal(result.local.localGate, 'ACCEPT');
  assert.equal(result.outcome.numericRecommendation, 'INSUFFICIENT_EVIDENCE');
  assert.equal(result.activation, null); assert.equal(f.core.status(f.candidate).state, 'CANCELLED');
  f.store.validateRun(f.run); assert.equal(available(f.core.predict(signal(0.2))).modelDigest, f.before.digest);
  assert.throws(() => f.core.activate(f.candidate), /LOCAL_ACTIVATION_STATE/);
});

test('full UNFAVORABLE prevents a locally accepted candidate from registering or switching', t => {
  const strictPolicy = freeze({ ...POLICY, minimumNllGain: 2 }); // Fixed before fixture/evaluation; no post-hoc adjustment.
  const f = fixture(t), result = evaluateAndActivateAffectCandidate(f.core, f.candidate, strictPolicy);
  assert.equal(result.local.localGate, 'ACCEPT'); assert.equal(result.outcome.numericRecommendation, 'UNFAVORABLE');
  assert.equal(result.activation, null); assert.deepEqual(f.core.status(f.candidate), { state: 'CANCELLED', registered: false });
  f.store.validateRun(f.run);
});

test('full FAVORABLE cannot override the original local REJECT gate', t => {
  const strictLocal = freeze({ ...PROTOCOL, id: 'strict-local-before-forward', minimumNllGain: 2 });
  const f = fixture(t, strictLocal), result = evaluateAndActivateAffectCandidate(f.core, f.candidate, POLICY);
  assert.equal(result.local.localGate, 'REJECT'); assert.equal(result.outcome.numericRecommendation, 'FAVORABLE');
  assert.equal(result.activation, null); assert.deepEqual(f.core.status(f.candidate), { state: 'CANCELLED', registered: false });
  f.store.validateRun(f.run);
});

test('policy accessors are never invoked and Store callbacks cannot alter the captured numeric thresholds', t => {
  const f = fixture(t), accessor = { ...POLICY }; let reads = 0;
  Object.defineProperty(accessor, 'minimumNllGain', { enumerable: true, get() { reads++; return 0; } });
  assert.throws(() => evaluateAndActivateAffectCandidate(f.core, f.candidate, accessor), /AFFECT_FEATURE_INVALID/);
  assert.equal(reads, 0); assert.equal(f.core.status(f.candidate).state, 'PREPARED');
  const mutable = { ...POLICY };
  f.onAccess(() => { f.onAccess(null); mutable.minimumNllGain = 2; mutable.minimumFamiliesPerCohort = 99; });
  const result = evaluateAndActivateAffectCandidate(f.core, f.candidate, mutable);
  assert.equal(result.outcome.policy.minimumNllGain, POLICY.minimumNllGain);
  assert.equal(result.outcome.policy.minimumFamiliesPerCohort, 2);
  assert.equal(result.outcome.numericRecommendation, 'FAVORABLE'); assert.ok(result.activation);
  f.core.rollback(result.activation);
  assert.ok(Object.isFrozen(freezeAffectLearningPolicy(POLICY)));
});

test('lost native registration acknowledgement propagates UNKNOWN through the complete consumer without retry', t => {
  const f = fixture(t); let lost = 0;
  f.onAccess(value => {
    if (value !== null && typeof value === 'object' && 'currentStatus' in value) {
      f.onAccess(null); lost++; throw new Error('synthetic lost registration acknowledgement');
    }
  });
  assert.throws(() => evaluateAndActivateAffectCandidate(f.core, f.candidate, POLICY), /synthetic lost registration acknowledgement/);
  assert.equal(lost, 1); assert.deepEqual(f.core.status(f.candidate), { state: 'UNKNOWN', registered: false });
  assert.throws(() => evaluateAndActivateAffectCandidate(f.core, f.candidate, POLICY), /LOCAL_EVALUATION_STATE/);
  assert.deepEqual(f.core.status(f.candidate), { state: 'UNKNOWN', registered: false });
  f.store.validateRun(f.run);
  assert.throws(() => f.store.claimLease(f.scope, f.job.id), /JOB_NOT_PENDING/);
});

function retainedEvaluationFile(): string {
  const configured = process.env.AFFECT_LEARNING_TEST_ROOT;
  if (configured !== undefined) assert.ok(isAbsolute(configured), 'AFFECT_LEARNING_TEST_ROOT must be absolute when supplied');
  // The runner owns isolation; each retained evidence file still gets a unique directory.
  const root = realpathSync(configured ?? tmpdir());
  return join(mkdtempSync(join(root, 'evaluation-evidence-')), 'evaluation.frozen.json');
}
type NumericEvaluation = Pick<AffectLearningComparison, 'local' | 'outcome'>;
function persistEvaluation(path: string, value: NumericEvaluation): void {
  const descriptor = openSync(path, 'wx');
  try { writeFileSync(descriptor, JSON.stringify(value) + '\n', 'utf8'); fsyncSync(descriptor); }
  finally { closeSync(descriptor); }
}

test('retention revision: lost registration ACK preserves the complete evaluation before its first native action', t => {
  const f = fixture(t), path = retainedEvaluationFile(); let lost = 0, existsAtNativeCommit = false, retained = 0;
  f.onAccess(value => {
    if (value !== null && typeof value === 'object' && 'currentStatus' in value) {
      f.onAccess(null); lost++; existsAtNativeCommit = existsSync(path);
      throw new Error('synthetic lost registration ACK after commit');
    }
  });
  assert.throws(() => evaluateAndActivateAffectCandidate(f.core, f.candidate, POLICY, (evaluation: NumericEvaluation) => {
    retained++;
    assert.equal(f.core.status(f.candidate).state, 'EVALUATED');
    assert.ok(Object.isFrozen(evaluation) && Object.isFrozen(evaluation.local) && Object.isFrozen(evaluation.outcome));
    persistEvaluation(path, evaluation);
  }), /synthetic lost registration ACK after commit/);
  assert.equal(lost, 1); assert.deepEqual(f.core.status(f.candidate), { state: 'UNKNOWN', registered: false });
  assert.equal(existsAtNativeCommit, true, 'complete numerical evidence must exist before original registerArtifact');
  assert.equal(retained, 1);
  const preservedBytes = readFileSync(path), saved = JSON.parse(preservedBytes.toString('utf8')) as NumericEvaluation;
  assert.equal(saved.local.localGate, 'ACCEPT'); assert.equal(saved.outcome.numericRecommendation, 'FAVORABLE');
  assert.equal(saved.local.beforePredictions.length, 24); assert.equal(saved.local.afterPredictions.length, 24);
  assert.equal(saved.local.samples.length, 24); assert.deepEqual(saved.outcome.policy, POLICY);
  assert.equal(saved.local.afterCheckpoint.weightsDigest, f.after.digest);
  assert.equal(saved.outcome.afterCheckpoint.checkpointDigest, saved.local.afterCheckpoint.checkpointDigest);
  // UNKNOWN is not replayed to recover evidence. It remains present after local resource release.
  f.core.close(); assert.deepEqual(readFileSync(path), preservedBytes);
  assert.deepEqual(f.core.status(f.candidate), { state: 'UNKNOWN', registered: false });
  f.store.validateRun(f.run); assert.throws(() => f.store.claimLease(f.scope, f.job.id), /JOB_NOT_PENDING/);
});

test('retention revision: failed exclusive evidence write prevents registration, activation and cancellation', t => {
  const f = fixture(t), path = retainedEvaluationFile(); let registrations = 0;
  writeFileSync(path, 'retained prior evidence\n', { flag: 'wx' });
  f.onAccess(value => { if (value !== null && typeof value === 'object' && 'currentStatus' in value) registrations++; });
  assert.throws(() => evaluateAndActivateAffectCandidate(f.core, f.candidate, POLICY,
    (evaluation: NumericEvaluation) => persistEvaluation(path, evaluation)),
  (error: unknown) => error instanceof Error && 'code' in error && error.code === 'EEXIST');
  assert.equal(registrations, 0); assert.deepEqual(f.core.status(f.candidate), { state: 'EVALUATED', registered: false });
  assert.equal(readFileSync(path, 'utf8'), 'retained prior evidence\n');
  f.store.validateRun(f.run); f.store.validateTrainingJobLease(f.job, f.leaseToken);
});
