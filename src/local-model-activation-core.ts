/** Real, local AFFECT weight switching. No trainer, provider, persistence or automatic activation. */
import { createHash } from 'node:crypto';
import { isProxy } from 'node:util/types';
import { MemoryStore } from './store.ts';
import type { Job, RunTicket } from './contracts.ts';
import { createAffectNetwork, inspectAffectWeights, loadAffectWeights } from './affect-network.ts';
import type { AffectFrame, AffectNetwork, AffectResult, AffectWeights } from './affect-network.ts';
import { affectArray, affectLabel, affectRecord } from './affect-feature-contract.ts';
import { plasticSnapshotDigest } from './training-artifact-version.ts';
import type { PlasticSnapshot } from './training-artifact-version.ts';
import type { SyntheticCheckpoint } from './train-adapter-lifecycle.ts';
import { copyJson } from './wf1-json.ts';

const hash = (value: unknown): string => createHash('sha256').update(JSON.stringify(value)).digest('hex');
export const LOCAL_AFFECT_BASE_DIGEST = hash(['local-affect', 'affect-leaky-gru-v1', 'affect-feature16-v1']);
const IMPLEMENTATION = 'local-affect-plastic-snapshot-v1';
// Current exported AFFECT model only; the loader's larger general bound is not activation admission.
const MAX_CANDIDATES = 32, MAX_HIDDEN = 576, MAX_PARAMETERS = 1_091_536;
const abortedGetter = Object.getOwnPropertyDescriptor(AbortSignal.prototype, 'aborted')!.get!;
// Capture the original methods: an instance override is not a native Store observation.
const native = Object.freeze({ validateRun: MemoryStore.prototype.validateRun,
  lease: MemoryStore.prototype.validateTrainingJobLease, register: MemoryStore.prototype.registerArtifact,
  activate: MemoryStore.prototype.activateArtifact, window: MemoryStore.prototype.receiptSourceWindow,
  abandon: MemoryStore.prototype.abandonJob });
const owners = new WeakMap<MemoryStore, Set<string>>();

declare const candidateBrand: unique symbol, activationBrand: unique symbol;
export type LocalModelCandidate = Readonly<{ [candidateBrand]: true }>;
export type LocalModelActivation = Readonly<{ [activationBrand]: true; run: RunTicket;
  weightDigest: string; versionDigest: string }>;
/** Structural compatibility only. This is NOT a SyntheticTrainAdapter receipt or a Nemotron version. */
export type LocalModelCheckpoint = Readonly<Pick<SyntheticCheckpoint,
  'checkpointDigest' | 'versionDigest' | 'parentVersionDigest' | 'weightsDigest'>>;
export type LocalModelSample = Readonly<{ sampleId: string; familyId: string;
  language: 'zh' | 'en' | 'ja'; cohort: 'heldout' | 'retention'; label: 0 | 1;
  frames: readonly AffectFrame[] }>;
export type LocalModelProtocol = Readonly<{ id: string; outputIndex: number;
  trainingFamilyIds: readonly string[]; samples: readonly LocalModelSample[];
  minimumNllGain: number; maximumRetentionNllIncrease: number }>;
export type LocalModelPrediction = Readonly<{ sampleId: string; checkpointDigest: string;
  probabilities: readonly number[]; choice: number }>;
export type LocalModelMetrics = Readonly<{ count: number; nll: number; brier: number; ece: number; accuracy: number }>;
export type LocalModelEvaluation = Readonly<{
  protocolDigest: string; weightDigest: string; beforeCheckpoint: LocalModelCheckpoint; afterCheckpoint: LocalModelCheckpoint;
  trainingFamilyIds: readonly string[]; samples: readonly Omit<LocalModelSample, 'frames'>[];
  beforePredictions: readonly LocalModelPrediction[]; afterPredictions: readonly LocalModelPrediction[];
  before: Readonly<{ heldout: LocalModelMetrics; retention: LocalModelMetrics }>;
  after: Readonly<{ heldout: LocalModelMetrics; retention: LocalModelMetrics }>;
  heldoutNllGain: number; retentionNllIncrease: number; localGate: 'ACCEPT' | 'REJECT';
}>;
export type LocalModelRegistration = Readonly<{ job: Job; leaseToken: string }>;
export type LocalModelInitial = Readonly<{ run: RunTicket; weights: AffectWeights; version: PlasticSnapshot;
  /** Original already-published job/token; its source list is a trusted initial binding. */
  registration: LocalModelRegistration }>;
export type PrepareLocalModel = LocalModelRegistration & Readonly<{ version: PlasticSnapshot;
  manifest: unknown; bytes: Uint8Array; cancelSource: AbortSignal | null }>;
export type LocalModelCandidateState = 'PREPARED' | 'EVALUATING' | 'EVALUATED' | 'REJECTED' |
  'ACTIVATING' | 'ACTIVATED' | 'ROLLED_BACK' | 'CANCELLED' | 'FAILED' | 'UNKNOWN';
export class LocalModelActivationError extends Error {
  readonly code: string;
  constructor(code: string) { super(code); this.name = 'LocalModelActivationError'; this.code = code; }
}
function fail(code: string): never { throw new LocalModelActivationError(code); }
function freeze<T>(value: T): T {
  if (value !== null && typeof value === 'object') { for (const child of Object.values(value)) freeze(child); Object.freeze(value); }
  return value;
}
const jsonCopy = <T>(value: T): T => freeze(copyJson(value) as unknown as T);
function finite(value: unknown, minimum = 0, maximum = Number.MAX_SAFE_INTEGER): number {
  if (typeof value !== 'number' || !Number.isFinite(value) || value < minimum || value > maximum) fail('LOCAL_INPUT');
  return value;
}
function abortState(signal: AbortSignal | null): boolean {
  if (signal === null) return false;
  if (isProxy(signal)) fail('LOCAL_CANCEL_SOURCE');
  try { return Reflect.apply(abortedGetter, signal, []) as boolean; }
  catch { return fail('LOCAL_CANCEL_SOURCE'); }
}
export function localAffectLayoutDigest(weights: AffectWeights): string {
  const info = inspectAffectWeights(weights);
  return hash(['local-affect-layout-v1', info.featureSchema, info.hiddenSize, info.parameterCount]);
}
function snapshot(value: PlasticSnapshot, weights: AffectWeights): PlasticSnapshot {
  const c = affectRecord(value, ['digest', 'baseDigest', 'layoutDigest', 'weightsDigest',
    'parentSnapshotDigest', 'absorbedAdapterDigest']);
  const v = jsonCopy(c) as unknown as PlasticSnapshot, info = inspectAffectWeights(weights);
  if (info.hiddenSize > MAX_HIDDEN || info.parameterCount > MAX_PARAMETERS
    || v.baseDigest !== LOCAL_AFFECT_BASE_DIGEST || v.layoutDigest !== localAffectLayoutDigest(weights)
    || v.weightsDigest !== info.sha256 || v.absorbedAdapterDigest !== null || plasticSnapshotDigest(v) !== v.digest)
    fail('LOCAL_VERSION_BINDING');
  return v;
}
/** Register this manifest for the initial artifact before constructing the kernel. */
export function localModelArtifactManifest(version: PlasticSnapshot): Readonly<{ sha256: string; implementation: string }> {
  const v = jsonCopy(version);
  if (plasticSnapshotDigest(v) !== v.digest) fail('LOCAL_VERSION_BINDING');
  return Object.freeze({ sha256: v.digest, implementation: IMPLEMENTATION });
}
function checkpoint(version: PlasticSnapshot): LocalModelCheckpoint {
  const identity = { versionDigest: version.digest, parentVersionDigest: version.parentSnapshotDigest ?? version.baseDigest,
    weightsDigest: version.weightsDigest };
  return Object.freeze({ ...identity, checkpointDigest: hash(['local-affect-checkpoint-v1', identity]) });
}
function captureFrame(raw: unknown): AffectFrame {
  const f = affectRecord(raw, ['values', 'mask', 'agesMs', 'elapsedMs', 'event']);
  const values = affectArray(f.values, 16, 16).map((v, i) => finite(v, i === 5 || i === 11 ? -1 : 0, 1));
  const mask = affectArray(f.mask, 16, 16).map((v, i) => {
    if (typeof v !== 'boolean' || (!v && values[i] !== 0)) fail('LOCAL_INPUT'); return v;
  });
  const agesMs = affectArray(f.agesMs, 16, 16).map(v => finite(v));
  if (typeof f.event !== 'boolean') fail('LOCAL_INPUT');
  return freeze({ values, mask, agesMs, elapsedMs: finite(f.elapsedMs), event: f.event });
}
function protocolCopy(raw: LocalModelProtocol): LocalModelProtocol {
  const p = affectRecord(raw, ['id', 'outputIndex', 'trainingFamilyIds', 'samples', 'minimumNllGain', 'maximumRetentionNllIncrease']);
  const outputIndex = finite(p.outputIndex, 0, 15);
  if (!Number.isInteger(outputIndex)) fail('LOCAL_PROTOCOL');
  const trainingFamilyIds = affectArray(p.trainingFamilyIds, 64).map(affectLabel);
  if (!trainingFamilyIds.length || new Set(trainingFamilyIds).size !== trainingFamilyIds.length) fail('LOCAL_PROTOCOL');
  const ids = new Set<string>(), familyCohorts = new Map<string, string>();
  const samples = affectArray(p.samples, 64).map(rawSample => {
    const s = affectRecord(rawSample, ['sampleId', 'familyId', 'language', 'cohort', 'label', 'frames']);
    const sampleId = affectLabel(s.sampleId), familyId = affectLabel(s.familyId);
    if (ids.has(sampleId) || trainingFamilyIds.includes(familyId) || !['zh', 'en', 'ja'].includes(s.language as string)
      || !['heldout', 'retention'].includes(s.cohort as string) || (s.label !== 0 && s.label !== 1)) fail('LOCAL_PROTOCOL');
    if (familyCohorts.has(familyId) && familyCohorts.get(familyId) !== s.cohort) fail('LOCAL_PROTOCOL');
    ids.add(sampleId); familyCohorts.set(familyId, s.cohort as string);
    const frames = affectArray(s.frames, 8).map(captureFrame);
    if (!frames.length) fail('LOCAL_PROTOCOL');
    return freeze({ sampleId, familyId, language: s.language as LocalModelSample['language'],
      cohort: s.cohort as LocalModelSample['cohort'], label: s.label as LocalModelSample['label'], frames });
  });
  for (const cohort of ['heldout', 'retention'] as const) {
    if (new Set(samples.filter(s => s.cohort === cohort).map(s => s.familyId)).size < 2) fail('LOCAL_PROTOCOL');
  }
  const minimumNllGain = finite(p.minimumNllGain);
  if (minimumNllGain <= 0) fail('LOCAL_PROTOCOL');
  return freeze({ id: affectLabel(p.id), outputIndex, trainingFamilyIds, samples,
    minimumNllGain, maximumRetentionNllIncrease: finite(p.maximumRetentionNllIncrease) });
}
function metrics(samples: readonly LocalModelSample[], predictions: readonly LocalModelPrediction[], cohort: string): LocalModelMetrics {
  let count = 0, nll = 0, brier = 0, correct = 0;
  const bins = Array.from({ length: 5 }, () => ({ count: 0, confidence: 0, correct: 0 }));
  samples.forEach((s, i) => {
    if (s.cohort !== cohort) return;
    const prediction = predictions[i]!, p = prediction.probabilities[s.label]!;
    const hit = Number(prediction.choice === s.label), confidence = Math.max(...prediction.probabilities);
    count++; nll -= Math.log(Math.max(1e-12, p)); correct += hit;
    brier += prediction.probabilities.reduce((sum, value, label) => sum + (value - Number(label === s.label)) ** 2, 0);
    const bin = bins[Math.min(4, Math.floor(confidence * 5))]!;
    bin.count++; bin.confidence += confidence; bin.correct += hit;
  });
  return Object.freeze({ count, nll: nll / count, brier: brier / count, accuracy: correct / count,
    ece: bins.reduce((sum, bin) => sum + Math.abs(bin.confidence - bin.correct), 0) / count });
}

type Model = { run: RunTicket; weights: AffectWeights; version: PlasticSnapshot; network: AffectNetwork;
  registration: LocalModelRegistration; cancelSource: AbortSignal | null; cancelled: boolean; invalid: boolean };
type Candidate = { handle: LocalModelCandidate; before: Model; job: Job; leaseToken: string;
  weights: AffectWeights; version: PlasticSnapshot; cancelSource: AbortSignal | null; requestDigest: string;
  state: LocalModelCandidateState; evaluation: LocalModelEvaluation | null; registered: boolean };
type Activation = { candidate: Candidate; before: Model; after: Model; rollbackConsumed: boolean };
export type LocalModelActivationCore = Readonly<{
  prepare(input: PrepareLocalModel): LocalModelCandidate;
  evaluate(candidate: LocalModelCandidate): LocalModelEvaluation;
  activate(candidate: LocalModelCandidate): LocalModelActivation;
  rollback(activation: LocalModelActivation): RunTicket;
  predict(frame: AffectFrame): AffectResult;
  cancel(candidate: LocalModelCandidate): void;
  status(candidate: LocalModelCandidate): Readonly<{ state: LocalModelCandidateState; registered: boolean }>;
  close(): void;
}>;

/** The host serializes ALL activation writes to this Store scope, including Store callbacks.
 * Existing activateArtifact has no atomic expected-run argument; this module cannot add one.
 * Initial registration must already be published and active. The supplied original source list
 * is trusted: registerArtifact can confirm manifest/job/token, but cannot inspect published refs.
 */
export function createLocalModelActivationCore(options: Readonly<{ store: MemoryStore;
  initial: LocalModelInitial; protocol: LocalModelProtocol }>): LocalModelActivationCore {
  const input = affectRecord(options, ['store', 'initial', 'protocol']);
  const store = input.store as MemoryStore;
  if (isProxy(store) || !(store instanceof MemoryStore)) fail('LOCAL_STORE');
  const initial = affectRecord(input.initial, ['run', 'weights', 'version', 'registration']);
  const run = jsonCopy(initial.run) as RunTicket;
  if (run.artifactId === null || typeof run.artifactId !== 'string') fail('LOCAL_INITIAL_ARTIFACT_REQUIRED');
  const weights = initial.weights as AffectWeights, version = snapshot(initial.version as PlasticSnapshot, weights);
  const registration = jsonCopy(initial.registration) as LocalModelRegistration;
  const protocol = protocolCopy(input.protocol as LocalModelProtocol), protocolDigest = hash(['local-affect-protocol-v1', protocol]);
  if (registration.job.epoch.id !== run.id || registration.job.epoch.generation !== run.generation
    || registration.job.epoch.consentRevision !== run.consentRevision || !registration.job.sourceRefs.length)
    fail('LOCAL_INITIAL_BINDING');
  let owned = owners.get(store);
  if (!owned) { owned = new Set(); owners.set(store, owned); }
  if (owned.has(run.id)) fail('LOCAL_OWNER');
  // Retain ownership even after a failed initialization: a callback may have committed a write.
  owned.add(run.id);
  let busy = true, stopped = false, lastWall = -1;
  let current: Model = { run, weights, version, network: createAffectNetwork(weights), registration, cancelSource: null, cancelled: false, invalid: false };
  const models = new Set<Model>([current]), jobs = new Map<string, Candidate>();
  const candidates = new WeakMap<object, Candidate>(), activations = new WeakMap<object, Activation>();
  const exclusive = <T>(operation: () => T): T => {
    if (busy) fail('LOCAL_REENTRANT');
    if (stopped) fail('LOCAL_STOPPED');
    busy = true; try { return operation(); } finally { busy = false; }
  };
  function checkCurrent(model: Model, ignoreCancellation = false): void {
    if (stopped) fail('LOCAL_STOPPED');
    if (model.invalid) fail('LOCAL_STALE_MODEL');
    if (!ignoreCancellation && (model.cancelled || abortState(model.cancelSource))) fail('LOCAL_CANCELLED');
    try {
      native.validateRun.call(store, model.run);
      const window = native.window.call(store, model.run, []);
      if (window.asOf < lastWall || (window.expiresAt !== null && window.asOf >= window.expiresAt)) fail('LOCAL_CLOCK_OR_TTL');
      lastWall = window.asOf;
      // Validate after metadata and its authority/clock callbacks, before publishing output.
      native.validateRun.call(store, model.run);
    } catch (error) { model.invalid = true; throw error; }
    if (!ignoreCancellation && (model.cancelled || abortState(model.cancelSource))) fail('LOCAL_CANCELLED');
  }
  function record(handle: LocalModelCandidate): Candidate {
    if (handle === null || typeof handle !== 'object' || isProxy(handle)) fail('LOCAL_CANDIDATE');
    const r = candidates.get(handle); if (!r) fail('LOCAL_CANDIDATE'); return r;
  }
  function notCancelled(r: Candidate): void {
    if (r.state === 'CANCELLED' || abortState(r.cancelSource)) { r.state = 'CANCELLED'; fail('LOCAL_CANCELLED'); }
  }
  function pending(r: Candidate): void {
    notCancelled(r);
    if (r.registered) fail('LOCAL_ALREADY_REGISTERED');
    if (current !== r.before) fail('LOCAL_CURRENT_CHANGED');
    checkCurrent(r.before);
    native.lease.call(store, r.job, r.leaseToken);
    notCancelled(r);
  }
  function switched(raw: RunTicket, previous: RunTicket, artifactId: string): RunTicket {
    const next = jsonCopy(raw);
    if (next.id !== previous.id || next.generation !== previous.generation || next.consentRevision !== previous.consentRevision
      || next.artifactId !== artifactId || next.runtimeEpoch !== previous.runtimeEpoch + 1) fail('LOCAL_SWITCH_UNCONFIRMED');
    return next;
  }
  function forward(weights: AffectWeights, identity: LocalModelCheckpoint): readonly LocalModelPrediction[] {
    const network = createAffectNetwork(weights);
    try {
      return Object.freeze(protocol.samples.map(sample => {
        network.reset(); let result: AffectResult | null = null;
        for (const frame of sample.frames) result = network.step(frame);
        if (result?.status !== 'available' || result.modelDigest !== identity.weightsDigest) fail('LOCAL_FORWARD_FAILED');
        const raw = result.predictions[protocol.outputIndex]!;
        const p = protocol.outputIndex === 5 || protocol.outputIndex === 11 ? (raw + 1) / 2 : raw;
        finite(p, 0, 1);
        return freeze({ sampleId: sample.sampleId, checkpointDigest: identity.checkpointDigest,
          probabilities: [1 - p, p], choice: p > 0.5 ? 1 : 0 });
      }));
    } finally { network.close(); }
  }
  try {
    checkCurrent(current);
    // This is the original Store receipt, not a second job or a new once identity.
    const receipt = native.register.call(store, registration.job.epoch, registration.job.id,
      registration.leaseToken, localModelArtifactManifest(version));
    if (receipt.id !== run.artifactId || receipt.currentStatus !== 'active') fail('LOCAL_INITIAL_BINDING');
    checkCurrent(current);
  } catch (error) { current.network.close(); stopped = true; throw error; }
  finally { busy = false; }

  return Object.freeze({
    prepare(raw: PrepareLocalModel): LocalModelCandidate {
      return exclusive(() => {
        const p = affectRecord(raw, ['job', 'leaseToken', 'version', 'manifest', 'bytes', 'cancelSource']);
        const job = jsonCopy(p.job) as Job, leaseToken = affectLabel(p.leaseToken);
        const cancelSource = p.cancelSource as AbortSignal | null;
        abortState(cancelSource); // Native signal brand check; no caller getter or new authority.
        const requestedVersion = jsonCopy(p.version) as PlasticSnapshot;
        const loaded = loadAffectWeights(p.manifest, p.bytes as Uint8Array, requestedVersion.weightsDigest);
        const nextVersion = snapshot(requestedVersion, loaded);
        const requestDigest = hash([job, leaseToken, nextVersion]);
        const prior = jobs.get(job.id);
        if (prior) {
          if (prior.requestDigest !== requestDigest || prior.cancelSource !== cancelSource) fail('LOCAL_ONCE_CONFLICT');
          if (!['PREPARED', 'EVALUATED', 'REJECTED'].includes(prior.state)) fail('LOCAL_CONSUMED');
          pending(prior); return prior.handle;
        }
        if (jobs.size >= MAX_CANDIDATES) fail('LOCAL_CAPACITY');
        if (job.epoch.id !== current.run.id || job.epoch.generation !== current.run.generation
          || job.epoch.consentRevision !== current.run.consentRevision || nextVersion.parentSnapshotDigest !== current.version.digest
          || nextVersion.layoutDigest !== current.version.layoutDigest) fail('LOCAL_PARENT_BINDING');
        // A native pending lease validates this complete list. A later registered receipt does not.
        if (current.registration.job.sourceRefs.some(ref => !job.sourceRefs.some(r => r.id === ref.id && r.revision === ref.revision)))
          fail('LOCAL_SOURCE_INHERITANCE');
        const handle = Object.freeze(Object.create(null)) as LocalModelCandidate;
        const r: Candidate = { handle, before: current, job, leaseToken, weights: loaded, version: nextVersion,
          cancelSource, requestDigest, state: 'PREPARED', evaluation: null, registered: false };
        jobs.set(job.id, r); candidates.set(handle, r); // Consume before the first Store callback; never refund.
        try { pending(r); }
        catch (error) { if (!['CANCELLED'].includes(r.state)) r.state = 'FAILED'; throw error; }
        return handle;
      });
    },
    evaluate(handle: LocalModelCandidate): LocalModelEvaluation {
      return exclusive(() => {
        const r = record(handle);
        if (!['PREPARED', 'EVALUATED', 'REJECTED'].includes(r.state)) fail('LOCAL_EVALUATION_STATE');
        try {
          pending(r);
          if (r.evaluation) return r.evaluation;
          r.state = 'EVALUATING';
          const beforeCheckpoint = checkpoint(r.before.version), afterCheckpoint = checkpoint(r.version);
          const beforePredictions = forward(r.before.weights, beforeCheckpoint), afterPredictions = forward(r.weights, afterCheckpoint);
          const before = { heldout: metrics(protocol.samples, beforePredictions, 'heldout'), retention: metrics(protocol.samples, beforePredictions, 'retention') };
          const after = { heldout: metrics(protocol.samples, afterPredictions, 'heldout'), retention: metrics(protocol.samples, afterPredictions, 'retention') };
          const heldoutNllGain = before.heldout.nll - after.heldout.nll, retentionNllIncrease = after.retention.nll - before.retention.nll;
          const localGate = heldoutNllGain >= protocol.minimumNllGain && retentionNllIncrease <= protocol.maximumRetentionNllIncrease ? 'ACCEPT' : 'REJECT';
          pending(r);
          r.evaluation = freeze({ protocolDigest, weightDigest: r.version.weightsDigest, beforeCheckpoint, afterCheckpoint,
            trainingFamilyIds: protocol.trainingFamilyIds, samples: protocol.samples.map(({ frames: _frames, ...sample }) => sample),
            beforePredictions, afterPredictions, before, after, heldoutNllGain, retentionNllIncrease, localGate });
          r.state = localGate === 'ACCEPT' ? 'EVALUATED' : 'REJECTED'; return r.evaluation;
        } catch (error) { if (!['CANCELLED'].includes(r.state)) r.state = 'FAILED'; throw error; }
      });
    },
    activate(handle: LocalModelCandidate): LocalModelActivation {
      return exclusive(() => {
        const r = record(handle);
        if (r.state !== 'EVALUATED' || r.evaluation?.localGate !== 'ACCEPT') fail('LOCAL_ACTIVATION_STATE');
        r.state = 'ACTIVATING'; // Once is consumed before any callback or irreversible Store operation.
        const before = r.before, network = createAffectNetwork(r.weights);
        let registerAttempted = false, switchAttempted = false, newRun: RunTicket | null = null;
        try {
          pending(r);
          registerAttempted = true;
          const receipt = native.register.call(store, r.job.epoch, r.job.id, r.leaseToken, localModelArtifactManifest(r.version));
          r.registered = true;
          if (receipt.currentStatus !== 'active') fail('LOCAL_ARTIFACT_REVOKED');
          // The job is now published. Do not ask validateTrainingJobLease to treat it as pending.
          checkCurrent(before); notCancelled(r);
          switchAttempted = true;
          newRun = switched(native.activate.call(store, before.run, receipt.id), before.run, receipt.id);
          const after: Model = { run: newRun, weights: r.weights, version: r.version, network,
            registration: { job: r.job, leaseToken: r.leaseToken }, cancelSource: r.cancelSource, cancelled: false, invalid: false };
          checkCurrent(after); notCancelled(r);
          const activation = Object.freeze({ run: newRun, weightDigest: r.version.weightsDigest,
            versionDigest: r.version.digest }) as LocalModelActivation;
          models.add(after); current = after; r.state = 'ACTIVATED';
          activations.set(activation, { candidate: r, before, after, rollbackConsumed: false });
          return activation;
        } catch (error) {
          network.close();
          r.state = switchAttempted || (registerAttempted && !r.registered) ? 'UNKNOWN' : 'FAILED';
          if (newRun !== null) {
            // Compensate only while this exact returned run is still current. Never take over a
            // later external activation; failure to prove ownership stops prediction instead.
            try {
              native.validateRun.call(store, newRun);
              const restored = switched(native.activate.call(store, newRun, before.run.artifactId!), newRun, before.run.artifactId!);
              const rebound: Model = { ...before, run: restored };
              checkCurrent(rebound); current = rebound; models.add(rebound); r.state = 'FAILED';
            } catch { stopped = true; }
          } else if (switchAttempted) stopped = true; // Lost/throwing ACK is UNKNOWN, never replayed.
          throw error;
        }
      });
    },
    rollback(handle: LocalModelActivation): RunTicket {
      return exclusive(() => {
        if (handle === null || typeof handle !== 'object' || isProxy(handle)) fail('LOCAL_ACTIVATION');
        const a = activations.get(handle);
        if (!a || a.rollbackConsumed || current !== a.after) fail('LOCAL_ROLLBACK_STATE');
        a.rollbackConsumed = true;
        const restoredNetwork = createAffectNetwork(a.before.weights);
        let switchAttempted = false;
        try {
          // Aborting this candidate permits an explicit rollback, but revoked sources/consent do not.
          checkCurrent(a.after, true);
          if (a.before.invalid || a.before.cancelled || abortState(a.before.cancelSource)) fail('LOCAL_ROLLBACK_SOURCE');
          switchAttempted = true;
          const restoredRun = switched(native.activate.call(store, a.after.run, a.before.run.artifactId!),
            a.after.run, a.before.run.artifactId!);
          const restored: Model = { ...a.before, run: restoredRun, network: restoredNetwork };
          checkCurrent(restored);
          current = restored; models.add(restored); a.candidate.state = 'ROLLED_BACK';
          a.after.network.close(); a.before.network.close();
          return restoredRun;
        } catch (error) {
          restoredNetwork.close();
          if (switchAttempted) { stopped = true; a.candidate.state = 'UNKNOWN'; }
          throw error;
        }
      });
    },
    predict(raw: AffectFrame): AffectResult {
      return exclusive(() => {
        const frame = captureFrame(raw), model = current;
        checkCurrent(model);
        const result = model.network.step(frame);
        checkCurrent(model); // No outputs survive a revocation/expiry during either authority callback.
        return result;
      });
    },
    cancel(handle: LocalModelCandidate): void {
      return exclusive(() => {
        const r = record(handle);
        // A lost acknowledgement stays UNKNOWN; cancellation cannot reconcile it or refund cleanup.
        if (r.state === 'UNKNOWN' || r.state === 'CANCELLED' || r.state === 'ROLLED_BACK') return;
        r.state = 'CANCELLED'; // Latch before the original cleanup callback; no refund or new job.
        if (!r.registered) {
          try { native.abandon.call(store, r.job, r.leaseToken); }
          catch (error) { r.state = 'UNKNOWN'; throw error; }
        }
        // Explicit cancellation also stops an active model whose caller signal has not been aborted.
        for (const model of models) if (model.registration.job.id === r.job.id) model.cancelled = true;
      });
    },
    status(handle: LocalModelCandidate): Readonly<{ state: LocalModelCandidateState; registered: boolean }> {
      const r = record(handle);
      return Object.freeze({ state: r.state, registered: r.registered });
    },
    close(): void {
      if (busy) fail('LOCAL_REENTRANT');
      stopped = true;
      for (const model of models) model.network.close();
      // Do not release owner/once identities. Reconstructing a kernel is not reconciliation.
    },
  });
}
