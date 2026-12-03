/** One explicit local AFFECT development comparison. This loads two existing exports; it does not
 * train, inspect sealed data, contact a service, or activate any deployed Host. Native Store jobs
 * below refer only to newly created synthetic sources, not permission for the imported weights. */
import { createHash } from 'node:crypto';
import { closeSync, fstatSync, fsyncSync, mkdirSync, openSync, readSync, realpathSync, statSync, writeFileSync } from 'node:fs';
import { dirname, isAbsolute, join, relative, resolve, sep } from 'node:path';
import { fileURLToPath, pathToFileURL } from 'node:url';
import { affectRecord } from '../src/affect-feature-contract.ts';
import { createAffectNetwork, inspectAffectWeights, loadAffectWeights } from '../src/affect-network.ts';
import type { AffectFrame, AffectNetwork, AffectResult, AffectWeights } from '../src/affect-network.ts';
import { evaluateLearningOutcome } from '../src/learning-outcome-evaluator.ts';
import type { LearningOutcomeEvaluation, LearningOutcomePolicy } from '../src/learning-outcome-evaluator.ts';
import { createLocalModelActivationCore, LOCAL_AFFECT_BASE_DIGEST, localAffectLayoutDigest,
  localModelArtifactManifest } from '../src/local-model-activation-core.ts';
import type { LocalModelActivation, LocalModelActivationCore, LocalModelCandidate, LocalModelEvaluation,
  LocalModelProtocol } from '../src/local-model-activation-core.ts';
import { MemoryStore } from '../src/store.ts';
import { plasticSnapshotDigest } from '../src/training-artifact-version.ts';
import type { PlasticSnapshot } from '../src/training-artifact-version.ts';

const FLAGS = ['--before-artifact-dir', '--before-sha256', '--after-artifact-dir', '--after-sha256',
  '--protocol', '--policy', '--output-dir'] as const;
const POLICY_KEYS: readonly (keyof LearningOutcomePolicy)[] = [
  'nllEpsilon', 'eceBins', 'bootstrapIterations', 'bootstrapSeed',
  'minimumSamplesPerCohort', 'minimumFamiliesPerCohort', 'minimumNllGain',
  'maximumHeldoutBrierIncrease', 'maximumHeldoutEceIncrease', 'maximumHeldoutAccuracyDrop',
  'maximumRetentionNllIncrease', 'maximumRetentionBrierIncrease', 'maximumRetentionEceIncrease',
  'maximumRetentionAccuracyDrop', 'maximumForgettingRate',
];
const sha256 = (data: string | Uint8Array): string => createHash('sha256').update(data).digest('hex');
function refuse(code: string): never { throw new Error('AFFECT_LEARNING_' + code); }
function check(value: unknown, code: string): asserts value { if (!value) refuse(code); }
function freeze<T>(value: T): T {
  if (value !== null && typeof value === 'object') {
    for (const child of Object.values(value)) freeze(child);
    Object.freeze(value);
  }
  return value;
}

/** Capture all thresholds before any Store callback or candidate forward. The authoritative
 * evaluator performs the complete policy/range validation; there are no consumer defaults. */
export function freezeAffectLearningPolicy(raw: LearningOutcomePolicy): LearningOutcomePolicy {
  const captured = affectRecord(raw, POLICY_KEYS);
  const result = {} as Record<keyof LearningOutcomePolicy, number>;
  for (const key of POLICY_KEYS) {
    const value = captured[key];
    check(typeof value === 'number' && Number.isFinite(value), 'POLICY_NUMBER'); result[key] = value;
  }
  return Object.freeze(result);
}

export type AffectLearningEvaluation = Readonly<{
  local: LocalModelEvaluation; outcome: LearningOutcomeEvaluation;
}>;
export type AffectLearningComparison = AffectLearningEvaluation & Readonly<{ activation: LocalModelActivation | null }>;
/** A consumer of both existing numeric gates, not a new activation permission. The original
 * core still validates the source lineage, current run, lease and once state at activation.
 * A synchronous beforeAction sink receives frozen numerical evidence before register/activate
 * or cancel. If retention fails, no state action is attempted. It must not return a Promise.
 * Exceptions, including UNKNOWN, propagate without a second attempt or inferred rollback. */
export function evaluateAndActivateAffectCandidate(core: LocalModelActivationCore,
  candidate: LocalModelCandidate, rawPolicy: LearningOutcomePolicy,
  beforeAction?: (evaluation: AffectLearningEvaluation) => void): AffectLearningComparison {
  const policy = freezeAffectLearningPolicy(rawPolicy);
  const local = core.evaluate(candidate);
  const outcome = evaluateLearningOutcome({ beforeCheckpoint: local.beforeCheckpoint, afterCheckpoint: local.afterCheckpoint,
    trainingFamilyIds: local.trainingFamilyIds, samples: local.samples,
    beforePredictions: local.beforePredictions, afterPredictions: local.afterPredictions, policy });
  const evaluation = Object.freeze({ local, outcome });
  const retained = beforeAction?.(evaluation);
  check(retained === undefined, 'EVALUATION_SINK_MUST_BE_SYNCHRONOUS');
  let activation: LocalModelActivation | null = null;
  if (local.localGate === 'ACCEPT' && outcome.numericRecommendation === 'FAVORABLE') activation = core.activate(candidate);
  else core.cancel(candidate);
  return Object.freeze({ ...evaluation, activation });
}

function argumentsForCheck(): Map<string, string> {
  const args = process.argv.slice(2), result = new Map<string, string>();
  check(args.length === FLAGS.length * 2, 'ARGUMENTS');
  for (let i = 0; i < args.length; i += 2) {
    const key = args[i]!, value = args[i + 1]!;
    check((FLAGS as readonly string[]).includes(key) && !result.has(key) && value.length > 0 && !value.includes('\0'), 'ARGUMENTS');
    result.set(key, value);
  }
  for (const key of FLAGS) {
    const value = result.get(key)!;
    check(key.endsWith('sha256') ? /^[a-f0-9]{64}$/u.test(value) : isAbsolute(value), 'ARGUMENTS');
  }
  return result;
}
function readBounded(path: string, limit: number): Buffer {
  const fd = openSync(path, 'r');
  try {
    const stat = fstatSync(fd);
    check(stat.isFile() && stat.size > 0 && stat.size <= limit, 'FILE_LIMIT');
    const data = Buffer.alloc(stat.size + 1); let used = 0;
    while (used < data.length) {
      const count = readSync(fd, data, used, data.length - used, null);
      if (!count) break;
      used += count;
    }
    check(used === stat.size && fstatSync(fd).size === stat.size, 'FILE_CHANGED');
    return data.subarray(0, used);
  } finally { closeSync(fd); }
}
function jsonFile(path: string, limit: number): Readonly<{ value: unknown; sha256: string }> {
  const data = readBounded(path, limit), text = data.toString('utf8');
  check(Buffer.from(text, 'utf8').equals(data) && !text.includes('\0'), 'FILE_ENCODING');
  return Object.freeze({ value: freeze(JSON.parse(text) as unknown), sha256: sha256(data) });
}
function inside(root: string, candidate: string): boolean {
  const path = relative(root, candidate);
  return path === '' || (path !== '..' && !path.startsWith('..' + sep) && !isAbsolute(path));
}
function externalDirectory(declared: string, actual: string): void {
  const source = realpathSync(fileURLToPath(new URL('../', import.meta.url)));
  check(isAbsolute(declared) && statSync(actual).isDirectory() && !inside(source, declared) && !inside(source, actual)
    && !declared.toLowerCase().includes('onedrive') && !actual.toLowerCase().includes('onedrive'), 'EXTERNAL_DIRECTORY');
  if (process.platform === 'win32') {
    const drive = (path: string): string => path.replaceAll('/', '\\').replace(/^\\\\[?.]\\/u, '').slice(0, 2).toLowerCase();
    check(drive(declared) === 'd:' && drive(actual) === 'd:', 'D_DRIVE_REQUIRED');
  }
}
function newOutputDirectory(value: string): string {
  for (const name of ['TEMP', 'TMP', 'TMPDIR']) {
    const temp = process.env[name];
    check(typeof temp === 'string' && isAbsolute(temp), 'EXPLICIT_TEMP_REQUIRED');
    externalDirectory(resolve(temp), realpathSync(temp));
  }
  const declared = resolve(value), parent = realpathSync(dirname(declared));
  externalDirectory(declared, parent);
  mkdirSync(declared); // No recursive creation or reuse of an old run, including a refused run.
  externalDirectory(declared, realpathSync(declared));
  return declared;
}
function newJson(path: string, value: unknown): void {
  const descriptor = openSync(path, 'wx');
  try { writeFileSync(descriptor, JSON.stringify(value, null, 2) + '\n', 'utf8'); fsyncSync(descriptor); }
  finally { closeSync(descriptor); }
}
function artifact(directory: string, expectedSha256: string) {
  const manifest = jsonFile(join(directory, 'manifest.json'), 4096).value;
  const bytes = readBounded(join(directory, 'weights.f32le'), 64 * 1024 * 1024);
  const weights = loadAffectWeights(manifest, bytes, expectedSha256), info = inspectAffectWeights(weights);
  check(info.hiddenSize === 576 && info.parameterCount === 1_091_536, 'H576_REQUIRED');
  return { manifest, bytes, weights, info };
}
function version(weights: AffectWeights, parentSnapshotDigest: string | null): PlasticSnapshot {
  const data = { baseDigest: LOCAL_AFFECT_BASE_DIGEST, layoutDigest: localAffectLayoutDigest(weights),
    weightsDigest: inspectAffectWeights(weights).sha256, parentSnapshotDigest, absorbedAdapterDigest: null };
  return Object.freeze({ ...data, digest: plasticSnapshotDigest(data) });
}
function prediction(result: AffectResult, expected: string): readonly number[] {
  check(result.status === 'available' && result.modelDigest === expected, 'PREDICTION_UNAVAILABLE');
  return result.predictions;
}
function compareProbe(core: LocalModelActivationCore, reference: AffectNetwork, frames: readonly AffectFrame[], digest: string) {
  const actual: readonly number[][] = frames.map(frame => {
    const output = prediction(core.predict(frame), digest), expected = prediction(reference.step(frame), digest);
    check(output.length === expected.length && output.every((value, i) => value === expected[i]), 'FORWARD_MISMATCH');
    return [...output];
  });
  return freeze(actual);
}
function errorCode(error: unknown): string {
  // OS errors can contain absolute paths; do not publish the exception message/stack.
  if (error !== null && typeof error === 'object') {
    const code: unknown = Object.getOwnPropertyDescriptor(error, 'code')?.value;
    if (typeof code === 'string' && /^[A-Z][A-Z0-9_]{0,95}$/u.test(code)) return code;
    const message: unknown = Object.getOwnPropertyDescriptor(error, 'message')?.value;
    if (typeof message === 'string' && /^AFFECT_LEARNING_[A-Z0-9_]+$/u.test(message)) return message;
  }
  return 'UNEXPECTED_ERROR';
}

function main(): void {
  let directory: string | null = null, store: MemoryStore | null = null, core: LocalModelActivationCore | null = null;
  let candidate: LocalModelCandidate | null = null;
  const networks: AffectNetwork[] = [], steps: { step: string; result: 'PASS' }[] = [];
  const report: Record<string, unknown> = { schema: 'affect-learning-cycle-check-v1', node: process.version,
    scope: 'LOCAL_SYNTHETIC_DEVELOPMENT_ONLY', training: 'NOT_RUN', sealedData: 'NOT_READ',
    nativeHostOrDeviceAcceptance: 'NOT_RUN', importedWeightPermission: 'NOT_INFERRED_FROM_HASH_OR_SYNTHETIC_STORE', steps };
  let failure: unknown = null;
  const passed = (step: string): void => { steps.push({ step, result: 'PASS' }); };
  try {
    const args = argumentsForCheck();
    directory = newOutputDirectory(args.get('--output-dir')!);
    // Freeze both inputs and save their exact input-byte hashes before loading or comparing models.
    const protocolInput = jsonFile(args.get('--protocol')!, 2 * 1024 * 1024);
    const policyInput = jsonFile(args.get('--policy')!, 16_384);
    const protocol = protocolInput.value as LocalModelProtocol;
    const policy = freezeAffectLearningPolicy(policyInput.value as LearningOutcomePolicy);
    report.protocolInputSha256 = protocolInput.sha256; report.policyInputSha256 = policyInput.sha256;
    newJson(join(directory, 'protocol.frozen.json'), protocol);
    newJson(join(directory, 'policy.frozen.json'), policy);
    passed('development-protocol-and-policy-frozen');
    const before = artifact(args.get('--before-artifact-dir')!, args.get('--before-sha256')!);
    const after = artifact(args.get('--after-artifact-dir')!, args.get('--after-sha256')!);
    report.models = { before: before.info, after: after.info };
    passed('two-original-H576-exports-loaded-by-native-loader');
    // Deterministic clocks belong only to this new synthetic Store; no live scope is opened.
    store = new MemoryStore(join(directory, 'synthetic-store.sqlite'), { clock: { wall: () => 1000, monotonic: () => 0 } });
    const scope = store.setLearningConsent(store.ensureScope({ tenantId: 'synthetic', subjectId: 'affect-development',
      personaId: 'numeric', relationshipId: 'local-cycle-check' }), true);
    const publish = (suffix: string) => {
      const source = store!.acceptEvent(scope, { source: 'synthetic-local-check', eventKey: suffix,
        evidence: { speakerId: 'affect-development', speakerRole: 'subject', mode: 'self_report',
          selectedText: 'Original synthetic numeric development source.', occurredAt: null } });
      const job = store!.beginJob(scope, [source]), lease = store!.claimLease(scope, job.id);
      store!.propose(scope, job.id, lease.token, { kind: 'claim', statement: 'Synthetic local comparison only.',
        basis: 'self_report', validFrom: null, validTo: null });
      return { ...store!.publish(scope, job.id, lease.token), revision: 1 };
    };
    const original = publish('before-source'), added = publish('after-source');
    const beforeVersion = version(before.weights, null), afterVersion = version(after.weights, beforeVersion.digest);
    const baselineJob = store.beginJob(scope, [original], 'training'), baselineLease = store.claimLease(scope, baselineJob.id);
    const baselineReceipt = store.registerArtifact(scope, baselineJob.id, baselineLease.token, localModelArtifactManifest(beforeVersion));
    const initialRun = store.activateArtifact(scope, baselineReceipt.id);
    core = createLocalModelActivationCore({ store, protocol, initial: { run: initialRun, weights: before.weights,
      version: beforeVersion, registration: { job: baselineJob, leaseToken: baselineLease.token } } });
    passed('native-baseline-and-independent-synthetic-sources-bound');
    const probe = protocol.samples[0]!.frames, beforeReference = createAffectNetwork(before.weights);
    networks.push(beforeReference);
    const baselineProbe = compareProbe(core, beforeReference, probe, before.info.sha256);
    report.baselineProbe = baselineProbe; passed('baseline-forward-equals-original-network');
    const job = store.beginJob(scope, [added], 'training', baselineReceipt.id), lease = store.claimLease(scope, job.id);
    candidate = core.prepare({ job, leaseToken: lease.token, version: afterVersion,
      manifest: after.manifest, bytes: after.bytes, cancelSource: null });
    const comparison = evaluateAndActivateAffectCandidate(core, candidate, policy, evaluation => {
      report.localEvaluation = evaluation.local; report.fullEvaluation = evaluation.outcome;
      newJson(join(directory!, 'evaluation.frozen.json'), evaluation);
      passed('complete-paired-evaluation-retained-before-first-native-state-action');
    });
    if (comparison.activation === null) {
      store.validateRun(initialRun);
      check(core.status(candidate).state === 'CANCELLED', 'REJECTION_NOT_CONSUMED');
      report.retainedProbe = compareProbe(core, beforeReference, probe, before.info.sha256);
      report.decision = 'RETAINED_BASELINE'; report.rollback = 'NOT_APPLICABLE';
      passed('non-favorable-or-local-rejected-candidate-keeps-original-run-and-forward');
    } else {
      const activation = comparison.activation;
      report.decision = 'ACTIVATED'; report.rollback = 'NOT_ATTEMPTED';
      let probeFailure: unknown = null;
      try {
        const afterReference = createAffectNetwork(after.weights); networks.push(afterReference);
        store.validateRun(activation.run);
        check(activation.run.runtimeEpoch === initialRun.runtimeEpoch + 1, 'ACTIVATION_EPOCH');
        report.activatedProbe = compareProbe(core, afterReference, probe, after.info.sha256);
        passed('both-gates-accepted-native-switch-and-original-candidate-forward');
      } catch (error) { probeFailure = error; report.activatedProbeErrorCode = errorCode(error); }
      // This handle has an acknowledged native switch. Even a failed forward comparison gets one
      // explicit original rollback attempt; a failed/UNKNOWN rollback is never repeated.
      report.rollback = 'ATTEMPTED';
      const restored = core.rollback(activation);
      store.validateRun(restored);
      check(restored.artifactId === initialRun.artifactId && restored.runtimeEpoch === initialRun.runtimeEpoch + 2, 'ROLLBACK_BINDING');
      beforeReference.reset();
      const restoredProbe = compareProbe(core, beforeReference, probe, before.info.sha256);
      check(JSON.stringify(restoredProbe) === JSON.stringify(baselineProbe), 'ROLLBACK_REPLAY');
      report.restoredProbe = restoredProbe; report.decision = 'ACTIVATED_THEN_ROLLED_BACK'; report.rollback = 'PASS';
      passed('original-rollback-restores-baseline-weight-forward');
      if (probeFailure !== null) throw probeFailure;
    }
    report.candidateState = core.status(candidate);
  } catch (error) {
    failure = error; report.errorCode = errorCode(error);
    if (core !== null && candidate !== null) report.candidateState = core.status(candidate);
  } finally {
    // Cleanup releases only owned resources; it never guesses a missing activation ACK or retries it.
    for (const network of networks) network.close();
    try { core?.close(); } catch (error) { failure ??= error; report.closeErrorCode = errorCode(error); }
    try { store?.close(); } catch (error) { failure ??= error; report.storeCloseErrorCode = errorCode(error); }
  }
  report.execution = failure === null ? 'PASS' : 'FAIL';
  try { if (directory !== null) newJson(join(directory, 'result.json'), report); }
  catch (error) { failure ??= error; report.execution = 'FAIL'; report.errorCode = errorCode(error); }
  process.stdout.write(JSON.stringify({ execution: report.execution, decision: report.decision ?? 'UNAVAILABLE',
    numericRecommendation: (report.fullEvaluation as LearningOutcomeEvaluation | undefined)?.numericRecommendation ?? 'UNAVAILABLE',
    errorCode: report.errorCode ?? null, node: process.version }) + '\n');
  if (failure !== null) process.exitCode = 1;
}

if (process.argv[1] && import.meta.url === pathToFileURL(resolve(process.argv[1])).href) main();
