import assert from 'node:assert/strict';
import { createHash } from 'node:crypto';
import { test, type TestContext } from 'node:test';
import { MemoryStore } from '../src/store.ts';
import { createAffectNetwork, loadAffectWeights } from '../src/affect-network.ts';
import type { AffectFrame, AffectResult } from '../src/affect-network.ts';
import { plasticSnapshotDigest } from '../src/training-artifact-version.ts';
import type { PlasticSnapshot } from '../src/training-artifact-version.ts';
import { createLocalModelActivationCore, localAffectLayoutDigest, localModelArtifactManifest,
  LOCAL_AFFECT_BASE_DIGEST, LocalModelActivationError } from '../src/local-model-activation-core.ts';
import type { LocalModelProtocol, LocalModelSample, PrepareLocalModel } from '../src/local-model-activation-core.ts';

type Kind = 'uniform' | 'weak' | 'good' | 'harmful' | 'forgetting';
// Original synthetic, untrained H1 GRU weights. No old experiment or sealed corpus is used.
function tiny(kind: Kind) {
  const bytes = new Uint8Array(186 * 4), view = new DataView(bytes.buffer);
  const put = (index: number, value: number) => view.setFloat32(index * 4, value, true);
  put(96, 4); put(97, kind === 'forgetting' ? 4 : 0); // n input rows
  put(146, 0.4); put(148, -8); put(149, -2); put(153, 1000); // recurrence, z/n biases, tau
  put(154, kind === 'uniform' ? 0 : kind === 'weak' ? 0.7 : kind === 'harmful' ? -4 : 4);
  const digest = createHash('sha256').update(bytes).digest('hex');
  const manifest = { format: 'affect-leaky-gru-v1', featureSchema: 'affect-feature16-v1', hiddenSize: 1, weightsSha256: digest };
  return { bytes, manifest, weights: loadAffectWeights(manifest, bytes, digest), digest };
}
function frame(value: number, retention = 0): AffectFrame {
  return { values: [value, retention, ...Array<number>(14).fill(0)], mask: [true, true, ...Array<boolean>(14).fill(false)],
    agesMs: Array<number>(16).fill(0), elapsedMs: 10, event: true };
}
function protocol(): LocalModelProtocol {
  const samples: LocalModelSample[] = [];
  for (const cohort of ['heldout', 'retention'] as const) for (let i = 0; i < 6; i++) {
    const label = i % 2 as 0 | 1;
    samples.push({ sampleId: `${cohort}-${i}`, familyId: `${cohort}-family-${Math.floor(i / 2)}`,
      language: (['zh', 'en', 'ja'] as const)[Math.floor(i / 2)]!, cohort, label,
      frames: [frame(label ? 0.8 : 0.2, cohort === 'retention' ? 1 : 0)] });
  }
  return { id: 'local-affect-development-v1', outputIndex: 0, trainingFamilyIds: ['synthetic-training-family'], samples,
    minimumNllGain: 0.05, maximumRetentionNllIncrease: 0.01 };
}
function version(f: ReturnType<typeof tiny>, parentSnapshotDigest: string | null): PlasticSnapshot {
  const data = { baseDigest: LOCAL_AFFECT_BASE_DIGEST, layoutDigest: localAffectLayoutDigest(f.weights), weightsDigest: f.digest,
    parentSnapshotDigest, absorbedAdapterDigest: null };
  return { ...data, digest: plasticSnapshotDigest(data) };
}
function available(result: AffectResult) {
  assert.equal(result.status, 'available');
  if (result.status !== 'available') throw new Error('native prediction unavailable');
  return result;
}
const code = (value: string) => (error: unknown) => error instanceof LocalModelActivationError && error.code === value;
function fixture(t: TestContext, baseline: Kind = 'weak', validTo: number | null = null, initialModel?: ReturnType<typeof tiny>) {
  let wall = 1000, mono = 0, eventId = 0;
  let afterAccess: ((value: unknown) => void) | null = null;
  const store = new MemoryStore(':memory:', { clock: { wall: () => wall, monotonic: () => mono },
    aroundAccess(operation) { const value = operation(); afterAccess?.(value); return value; } });
  t.after(() => { afterAccess = null; store.close(); });
  const scope = store.setLearningConsent(store.ensureScope({ tenantId: 'synthetic', subjectId: 'fixture', personaId: 'numeric', relationshipId: 'local' }), true);
  const event = () => store.acceptEvent(scope, { source: 'synthetic', eventKey: `event-${eventId++}`,
    evidence: { speakerId: 'fixture', speakerRole: 'subject', mode: 'self_report', selectedText: 'Synthetic numeric fixture.', occurredAt: null } });
  const original = event(), memoryJob = store.beginJob(scope, [original]), memoryLease = store.claimLease(scope, memoryJob.id);
  store.propose(scope, memoryJob.id, memoryLease.token,
    { kind: 'claim', statement: 'Synthetic source with bounded validity.', basis: 'self_report', validFrom: null, validTo });
  const memory = { ...store.publish(scope, memoryJob.id, memoryLease.token), revision: 1 };
  const initialWeights = initialModel ?? tiny(baseline), initialVersion = version(initialWeights, null);
  const initialJob = store.beginJob(scope, [memory], 'training'), initialLease = store.claimLease(scope, initialJob.id);
  const initialReceipt = store.registerArtifact(scope, initialJob.id, initialLease.token, localModelArtifactManifest(initialVersion));
  const run = store.activateArtifact(scope, initialReceipt.id), p = protocol();
  const initial = { run, weights: initialWeights.weights, version: initialVersion, registration: { job: initialJob, leaseToken: initialLease.token } };
  const core = createLocalModelActivationCore({ store, initial, protocol: p });
  t.after(() => core.close());
  function input(kind: Kind, cancelSource: AbortSignal | null = null, inherit = true): PrepareLocalModel {
    const job = store.beginJob(scope, [event()], 'training', inherit ? initialReceipt.id : undefined);
    const lease = store.claimLease(scope, job.id), f = tiny(kind);
    return { job, leaseToken: lease.token, version: version(f, initialVersion.digest), manifest: f.manifest, bytes: f.bytes, cancelSource };
  }
  return { store, scope, core, initial, run, initialReceipt, initialWeights, initialVersion, memory, p, input,
    setTime(nextWall: number, nextMono = mono) { wall = nextWall; mono = nextMono; },
    onAccess(hook: ((value: unknown) => void) | null) { afterAccess = hook; } };
}

for (const baseline of ['uniform', 'weak'] as const) test(`actual ${baseline} baseline: shadow does not switch; activation changes forward; rollback restores replay`, t => {
  const f = fixture(t, baseline), sequence = [frame(0.2), frame(0.8), frame(0.2)];
  const oldPredictions = sequence.map(x => available(f.core.predict(x)).predictions);
  const reference = createAffectNetwork(f.initialWeights.weights);
  sequence.forEach(x => reference.step(x));
  const input = f.input('good'), candidate = f.core.prepare(input);
  assert.throws(() => f.core.activate(candidate), code('LOCAL_ACTIVATION_STATE'));
  const result = f.core.evaluate(candidate);
  assert.equal(result.localGate, 'ACCEPT');
  assert.equal(result.afterCheckpoint.parentVersionDigest, result.beforeCheckpoint.versionDigest);
  assert.equal(result.weightDigest, input.version.weightsDigest);
  assert.equal(result.afterCheckpoint.weightsDigest, result.weightDigest);
  assert.equal(result.beforePredictions.length, 12); assert.equal(result.afterPredictions.length, 12);
  assert.ok(Object.isFrozen(result) && Object.isFrozen(result.afterPredictions[0]!.probabilities));
  f.store.validateRun(f.run);
  assert.deepEqual(f.core.predict(frame(0.7)), reference.step(frame(0.7))); reference.close();
  const activation = f.core.activate(candidate);
  assert.equal(activation.run.runtimeEpoch, f.run.runtimeEpoch + 1);
  assert.throws(() => f.store.validateRun(f.run));
  const actual = available(f.core.predict(frame(0.2)));
  assert.equal(actual.modelDigest, result.weightDigest);
  assert.equal(actual.predictions[0], result.afterPredictions[0]!.probabilities[1]);
  assert.notDeepEqual(actual.predictions, oldPredictions[0]);
  const restoredRun = f.core.rollback(activation);
  assert.equal(restoredRun.artifactId, f.run.artifactId); f.store.validateRun(restoredRun);
  assert.deepEqual(sequence.map(x => available(f.core.predict(x)).predictions), oldPredictions);
  assert.equal(f.core.status(candidate).state, 'ROLLED_BACK');
  assert.throws(() => f.core.rollback(activation), code('LOCAL_ROLLBACK_STATE'));
  assert.throws(() => f.core.activate(candidate), code('LOCAL_ACTIVATION_STATE'));
});

test('no-change and forgetting controls, plus known harmful real weights, cannot activate', t => {
  const f = fixture(t);
  for (const kind of ['weak', 'forgetting', 'harmful'] as const) {
    const candidate = f.core.prepare(f.input(kind)), r = f.core.evaluate(candidate);
    assert.equal(r.localGate, 'REJECT', kind);
    assert.throws(() => f.core.activate(candidate), code('LOCAL_ACTIVATION_STATE'));
    f.store.validateRun(f.run);
    if (kind === 'weak') {
      assert.notEqual(r.beforeCheckpoint.checkpointDigest, r.afterCheckpoint.checkpointDigest);
      assert.deepEqual(r.beforePredictions.map(p => p.probabilities), r.afterPredictions.map(p => p.probabilities));
      assert.equal(r.heldoutNllGain, 0);
    } else if (kind === 'forgetting') {
      assert.ok(r.heldoutNllGain > 0.05); assert.ok(r.retentionNllIncrease > 0.01);
    } else assert.ok(r.after.heldout.nll > r.before.heldout.nll);
  }
});

test('metrics are computed from complete native outputs; ties choose class zero and input mutations cannot change the frozen protocol', t => {
  const f = fixture(t, 'uniform');
  const candidate = f.core.prepare(f.input('good'));
  (f.p.samples as LocalModelSample[]).splice(0, f.p.samples.length);
  const r = f.core.evaluate(candidate), samples = r.samples.filter(s => s.cohort === 'heldout');
  assert.equal(r.samples.length, 12);
  assert.ok(r.beforePredictions.every(p => p.choice === 0));
  const nll = samples.reduce((sum, s) => sum - Math.log(r.afterPredictions.find(p => p.sampleId === s.sampleId)!.probabilities[s.label]!), 0) / samples.length;
  assert.equal(r.after.heldout.nll, nll); assert.equal(r.after.heldout.accuracy, 1);
  assert.equal(r.before.heldout.brier, 0.5); assert.equal(r.before.heldout.ece, 0);
  assert.equal(r.before.heldout.nll, Math.log(2));
  assert.equal(f.core.evaluate(candidate), r); // Cached bytes, not a second evaluation attempt.
});

test('original job and lease own once; identical prepare returns same handle, changed bytes cannot mint another attempt', t => {
  const f = fixture(t), input = f.input('good'), candidate = f.core.prepare(input);
  assert.equal(f.core.prepare(input), candidate);
  const other = tiny('harmful');
  assert.throws(() => f.core.prepare({ ...input, bytes: other.bytes, manifest: other.manifest, version: version(other, f.initialVersion.digest) }), code('LOCAL_ONCE_CONFLICT'));
  f.core.evaluate(candidate); f.core.activate(candidate);
  assert.equal(f.core.status(candidate).registered, true);
  assert.throws(() => f.store.validateTrainingJobLease(input.job, input.leaseToken));
  assert.throws(() => f.core.prepare(input), code('LOCAL_CONSUMED'));
});

test('opaque handles, byte digests, parent binding and inherited source list are enforced', t => {
  const f = fixture(t), input = f.input('good');
  assert.throws(() => f.core.evaluate(Object.freeze({}) as never), code('LOCAL_CANDIDATE'));
  const broken = input.bytes.slice(); broken[0] = 1;
  assert.throws(() => f.core.prepare({ ...input, bytes: broken }));
  assert.throws(() => f.core.prepare(f.input('good', null, false)), code('LOCAL_SOURCE_INHERITANCE'));
  const wrongParent = { ...input.version, parentSnapshotDigest: 'f'.repeat(64) };
  assert.throws(() => f.core.prepare({ ...input, version: { ...wrongParent, digest: plasticSnapshotDigest(wrongParent) } }), code('LOCAL_PARENT_BINDING'));
  const candidate = f.core.prepare(input); input.bytes.fill(0);
  assert.equal(f.core.evaluate(candidate).weightDigest, input.version.weightsDigest);
  assert.throws(() => createLocalModelActivationCore({ store: f.store, initial: f.initial, protocol: protocol() }), code('LOCAL_OWNER'));
});

test('abort and explicit cancel do not refund the original job or silently restore an active model', t => {
  const f = fixture(t), controller = new AbortController(), input = f.input('good', controller.signal);
  const candidate = f.core.prepare(input); f.core.evaluate(candidate); controller.abort();
  assert.throws(() => f.core.activate(candidate), code('LOCAL_CANCELLED'));
  assert.throws(() => f.core.prepare(input), code('LOCAL_CONSUMED'));
  f.store.validateRun(f.run);
  const active = f.core.prepare(f.input('good')), activation = (f.core.evaluate(active), f.core.activate(active));
  f.core.cancel(active); assert.throws(() => f.core.predict(frame(0.2)), code('LOCAL_CANCELLED'));
  f.core.rollback(activation); assert.equal(available(f.core.predict(frame(0.2))).modelDigest, f.initialWeights.digest);
});

test('pending cancel abandons only the original lease; replacement lease is not touched', t => {
  const f = fixture(t), input = f.input('good'), candidate = f.core.prepare(input);
  f.setTime(1000, 30_000);
  const replacement = f.store.claimLease(f.scope, input.job.id);
  f.core.cancel(candidate);
  f.store.validateTrainingJobLease(input.job, replacement.token);
  assert.equal(f.core.status(candidate).state, 'CANCELLED');
});

test('expiry at the boundary, source revocation and consent revocation stop predictions without reauthorization', t => {
  const f = fixture(t, 'weak', 1050);
  f.setTime(1049); available(f.core.predict(frame(0.2)));
  f.setTime(1050); assert.throws(() => f.core.predict(frame(0.2)));
  f.setTime(1049); assert.throws(() => f.core.predict(frame(0.2)), code('LOCAL_STALE_MODEL'));
});
for (const invalidation of ['source', 'consent', 'clock'] as const) test(`${invalidation} invalidation remains refused`, t => {
  const f = fixture(t), candidate = f.core.prepare(f.input('good'));
  f.core.evaluate(candidate);
  if (invalidation === 'source') f.store.revoke(f.scope, f.memory);
  else if (invalidation === 'consent') f.store.setLearningConsent(f.scope, false);
  else f.setTime(999);
  assert.throws(() => f.core.predict(frame(0.2)));
  assert.throws(() => f.core.activate(candidate));
  assert.throws(() => f.core.predict(frame(0.2)), code('LOCAL_STALE_MODEL'));
});

test('expiry in an authority callback releases no prediction; pending lease expiry cannot create another evaluation', t => {
  const f = fixture(t, 'weak', 1050);
  f.onAccess(() => { f.onAccess(null); f.setTime(1050); });
  assert.throws(() => f.core.predict(frame(0.2)));
});
test('lease expiry consumes this candidate attempt, while the previously active model stays usable', t => {
  const f = fixture(t), input = f.input('good'), candidate = f.core.prepare(input);
  f.setTime(1000, 30_000);
  assert.throws(() => f.core.evaluate(candidate));
  assert.equal(f.core.status(candidate).state, 'FAILED');
  assert.throws(() => f.core.evaluate(candidate), code('LOCAL_EVALUATION_STATE'));
  assert.equal(available(f.core.predict(frame(0.2))).modelDigest, f.initialWeights.digest);
});

test('cancellation after registration keeps original predictions and published once; no pending-lease check after publish', t => {
  const f = fixture(t, 'uniform'), controller = new AbortController();
  const input = f.input('good', controller.signal), candidate = f.core.prepare(input);
  f.core.evaluate(candidate);
  const before = f.core.predict(frame(0.2));
  f.onAccess(value => {
    if (value && typeof value === 'object' && 'currentStatus' in value) { f.onAccess(null); controller.abort(); }
  });
  assert.throws(() => f.core.activate(candidate), code('LOCAL_CANCELLED'));
  assert.equal(f.core.status(candidate).registered, true);
  f.store.validateRun(f.run); assert.deepEqual(f.core.predict(frame(0.2)), before);
  assert.throws(() => f.store.validateTrainingJobLease(input.job, input.leaseToken));
  assert.throws(() => f.core.activate(candidate), code('LOCAL_ACTIVATION_STATE'));
});

test('cancellation after native switch compensates to the old artifact and original numerical network', t => {
  const f = fixture(t, 'uniform'), controller = new AbortController();
  const candidate = f.core.prepare(f.input('good', controller.signal)); f.core.evaluate(candidate);
  const before = f.core.predict(frame(0.2));
  f.onAccess(value => {
    if (value && typeof value === 'object' && 'runtimeEpoch' in value && 'artifactId' in value && value.artifactId !== f.run.artifactId) {
      f.onAccess(null); controller.abort();
    }
  });
  assert.throws(() => f.core.activate(candidate), code('LOCAL_CANCELLED'));
  const restored = f.store.beginRun(f.scope, f.run.artifactId);
  assert.equal(restored.runtimeEpoch, f.run.runtimeEpoch + 2);
  assert.deepEqual(f.core.predict(frame(0.2)), before); assert.equal(f.core.status(candidate).state, 'FAILED');
});

test('synchronous reentry is refused before a second candidate can consume its own activation', t => {
  const f = fixture(t), first = f.core.prepare(f.input('good')), second = f.core.prepare(f.input('good'));
  f.core.evaluate(first); f.core.evaluate(second); let attempts = 0;
  f.onAccess(value => {
    if (value && typeof value === 'object' && 'currentStatus' in value) {
      f.onAccess(null); attempts++;
      assert.throws(() => f.core.activate(second), code('LOCAL_REENTRANT'));
    }
  });
  f.core.activate(first); assert.equal(attempts, 1); assert.equal(f.core.status(second).state, 'EVALUATED');
  assert.throws(() => f.core.activate(second), code('LOCAL_CURRENT_CHANGED'));
  assert.equal(f.core.status(second).registered, false);
});

for (const timing of ['before-call', 'after-switch'] as const) test(`external activation ${timing} is preserved, never replaced by compensation`, t => {
  const f = fixture(t), candidate = f.core.prepare(f.input('good')); f.core.evaluate(candidate);
  const external = f.input('uniform');
  const receipt = f.store.registerArtifact(f.scope, external.job.id, external.leaseToken, localModelArtifactManifest(external.version));
  if (timing === 'before-call') f.store.activateArtifact(f.scope, receipt.id);
  else f.onAccess(value => {
    if (value && typeof value === 'object' && 'artifactId' in value && value.artifactId !== f.run.artifactId) {
      f.onAccess(null); f.store.activateArtifact(f.scope, receipt.id);
    }
  });
  assert.throws(() => f.core.activate(candidate));
  f.store.validateRun(f.store.beginRun(f.scope, receipt.id));
  assert.throws(() => f.core.predict(frame(0.2)));
  assert.equal(f.core.status(candidate).state, timing === 'before-call' ? 'FAILED' : 'UNKNOWN');
});

test('throwing post-switch callback retains UNKNOWN and cannot replay an unacknowledged switch', t => {
  const f = fixture(t), candidate = f.core.prepare(f.input('good')); f.core.evaluate(candidate);
  let switchedArtifact: string | null = null;
  f.onAccess(value => {
    if (value && typeof value === 'object' && 'artifactId' in value && typeof value.artifactId === 'string' && value.artifactId !== f.run.artifactId) {
      f.onAccess(null); switchedArtifact = value.artifactId; throw new Error('synthetic lost acknowledgement');
    }
  });
  assert.throws(() => f.core.activate(candidate), /synthetic lost acknowledgement/);
  assert.notEqual(switchedArtifact, null);
  f.store.validateRun(f.store.beginRun(f.scope, switchedArtifact));
  assert.equal(f.core.status(candidate).state, 'UNKNOWN');
  assert.throws(() => f.core.activate(candidate), code('LOCAL_STOPPED'));
  assert.throws(() => f.core.predict(frame(0.2)), code('LOCAL_STOPPED'));
});

test('lost registration receipt remains UNKNOWN through cancel without cleanup, lease refund or activation replay', t => {
  const f = fixture(t, 'uniform'), input = f.input('good'), candidate = f.core.prepare(input);
  f.core.evaluate(candidate);
  const before = f.core.predict(frame(0.2));
  let lostReceipts = 0, nativeAccessesAfterLoss = 0;
  f.onAccess(value => {
    if (value && typeof value === 'object' && 'currentStatus' in value) {
      // The native register transaction has committed; only its outer receipt callback fails.
      lostReceipts++;
      f.onAccess(() => { nativeAccessesAfterLoss++; });
      throw new Error('synthetic lost registration receipt');
    }
  });
  assert.throws(() => f.core.activate(candidate), /synthetic lost registration receipt/);
  assert.equal(lostReceipts, 1);
  assert.deepEqual(f.core.status(candidate), { state: 'UNKNOWN', registered: false });
  const accessesBeforeCancel = nativeAccessesAfterLoss;
  f.core.cancel(candidate);
  assert.deepEqual(f.core.status(candidate), { state: 'UNKNOWN', registered: false });
  assert.equal(nativeAccessesAfterLoss, accessesBeforeCancel, 'cancel must not invoke native cleanup or inspect for a missing ACK');
  f.core.cancel(candidate);
  assert.deepEqual(f.core.status(candidate), { state: 'UNKNOWN', registered: false });
  assert.equal(nativeAccessesAfterLoss, accessesBeforeCancel, 'repeated cancel must remain a local no-op');
  f.onAccess(null);
  // Read-only/refused checks prove publication consumed the original job; do not register again to fill the ACK gap.
  assert.throws(() => f.store.claimLease(f.scope, input.job.id), /JOB_NOT_PENDING/);
  assert.throws(() => f.store.validateTrainingJobLease(input.job, input.leaseToken), /JOB_NOT_PENDING/);
  f.store.validateRun(f.run);
  assert.deepEqual(f.core.predict(frame(0.2)), before);
  assert.throws(() => f.core.activate(candidate), code('LOCAL_ACTIVATION_STATE'));
  assert.throws(() => f.core.prepare(input), code('LOCAL_CONSUMED'));
  assert.deepEqual(f.core.status(candidate), { state: 'UNKNOWN', registered: false });
});

function sizedSynthetic(hiddenSize: number): ReturnType<typeof tiny> {
  const count = 3 * hiddenSize * hiddenSize + 167 * hiddenSize + 16;
  const bytes = new Uint8Array(count * 4), view = new DataView(bytes.buffer);
  const tauStart = 3 * hiddenSize * hiddenSize + 150 * hiddenSize;
  for (let i = 0; i < hiddenSize; i++) view.setFloat32((tauStart + i) * 4, 1000, true);
  const digest = createHash('sha256').update(bytes).digest('hex');
  const manifest = { format: 'affect-leaky-gru-v1', featureSchema: 'affect-feature16-v1', hiddenSize, weightsSha256: digest };
  return { bytes, manifest, weights: loadAffectWeights(manifest, bytes, digest), digest };
}

test('current H576 / 1,091,536 export size can bind the native core; H577 cannot bind or prepare', t => {
  // Shape boundary only: zero synthetic matrices with valid time constants, not trained quality evidence.
  const current = sizedSynthetic(576), f = fixture(t, 'weak', null, current);
  const output = available(f.core.predict(frame(0.2)));
  assert.equal(output.parameterCount, 1_091_536); assert.equal(output.modelDigest, current.digest);
  const oversized = sizedSynthetic(577), input = f.input('good');
  assert.throws(() => f.core.prepare({ ...input, manifest: oversized.manifest, bytes: oversized.bytes,
    version: version(oversized, f.initialVersion.digest) }), code('LOCAL_VERSION_BINDING'));
  assert.throws(() => fixture(t, 'weak', null, oversized), code('LOCAL_VERSION_BINDING'));
  f.store.validateRun(f.run);
});

test('H576 admission does not widen the original 64 samples or eight frames per sample limits', t => {
  const f = fixture(t);
  const oversizedSamples = Array.from({ length: 65 }, (_, i) => ({ ...f.p.samples[i % 12]!, sampleId: `cap-${i}` }));
  const oversizedFrames = f.p.samples.map((sample, i) => i ? sample : { ...sample, frames: Array<AffectFrame>(9).fill(frame(0.2)) });
  // Protocol capture precedes native owner acquisition, so each refusal leaves the existing core intact.
  for (const samples of [oversizedSamples, oversizedFrames]) {
    assert.throws(() => createLocalModelActivationCore({ store: f.store, initial: f.initial, protocol: { ...f.p, samples } }),
      (error: unknown) => error instanceof Error && error.message === 'AFFECT_FEATURE_INVALID');
  }
  f.store.validateRun(f.run); available(f.core.predict(frame(0.2)));
});
