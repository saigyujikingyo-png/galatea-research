/** Explicit CPU synthetic experiment. No real model, Host, device or training corpus.
 * Every output directory is new. Evidence, including failures, is retained. */
import { mkdirSync, readFileSync, realpathSync, writeFileSync } from 'node:fs';
import { basename, dirname, isAbsolute, join, relative, resolve } from 'node:path';
import { fileURLToPath } from 'node:url';
import { performance } from 'node:perf_hooks';
import { MemoryStore } from '../src/store.ts';
import { TrainingJournal, TJ_DISK } from '../src/training-journal.ts';
import { TJ_LIMITS } from '../src/training-journal-format.ts';
import { SyntheticTrainAdapter } from '../src/train-adapter-lifecycle.ts';
import type { PrepareTrainingInput, SyntheticCheckpointInput, SyntheticTrainingOutcome, SyntheticTrainingPlan } from '../src/train-adapter-lifecycle.ts';
import { OFFICIAL_TRAINING_BASE, plasticSnapshotDigest, trainingAdapterSnapshotDigest, trainingArtifactVersionDigest,
  inspectTrainingArtifactVersion } from '../src/training-artifact-version.ts';
import type { TrainingVersionRequest } from '../src/training-artifact-version.ts';
import { inspectSleepPrecisionPlan, sleepPrecisionMasterDigest, sleepPrecisionPlanDigest } from '../src/sleep-precision-plan.ts';
import type { SleepPrecisionPlanBody } from '../src/sleep-precision-plan.ts';
import { SLEEP_TASK_NOTICE } from '../src/sleep-task-contract.ts';
import { canonical, hash } from '../src/wf1-json.ts';
import { TOY_PRECISION_CONFIG, TOY_CONFIGURATION_DIGEST, TOY_DATASET_DIGEST, TOY_MODULE_SET_DIGEST,
  TOY_MASTER_LAYOUT_DIGEST, TOY_SERVING_LAYOUT_DIGEST, createToyPrecisionState, inspectToyPrecisionState,
  deriveToyDelta, inspectToyDelta, absorbToyDelta, compareToyAccumulation, measureToyUnvalidatedCycle, toyProbeNll,
  toyPrecisionFaultMatrix, expectedToyFaultCodes, rawTensorSha256, verifyToyPrecisionTensorBytes } from '../src/sleep-precision-numeric.ts';
import type { ToyPrecisionBinding, ToyPrecisionFault, ToyPrecisionState } from '../src/sleep-precision-numeric.ts';

const check = (condition: unknown, code: string): void => { if (!condition) throw new Error(code); };
function present<T>(value: T | null | undefined, code: string): T {
  if (value === null || value === undefined) throw new Error(code); return value;
}
const errorCode = (error: unknown): string => error instanceof Error ? error.message : 'UNKNOWN_ERROR';
const writeJson = (path: string, value: unknown): void => writeFileSync(path, JSON.stringify(value, null, 2) + '\n', { flag: 'wx', encoding: 'utf8' });
const tick = async (): Promise<void> => { await new Promise<void>(resolveTick => setImmediate(resolveTick)); };
export function sleepPrecisionCapacity(cycles: number = TOY_PRECISION_CONFIG.cleanCycles) {
  check(Number.isInteger(cycles) && cycles >= 1 && cycles <= 20, 'CYCLE_BOUND');
  const attempts = cycles * 2, events = attempts * 5;
  // Identity encoding: each event is bounded by eventBytes, not the larger codec bound.
  const decodedBytesUpperBound = events * TJ_LIMITS.eventBytes;
  const archiveBytesUpperBound = TJ_DISK.headerBytes + events * (TJ_DISK.frameHeaderBytes + TJ_LIMITS.eventBytes + TJ_DISK.footerBytes);
  const fits = attempts <= TJ_LIMITS.attempts && attempts <= 64 && events <= TJ_LIMITS.events
    && decodedBytesUpperBound <= TJ_LIMITS.decodedBytes && archiveBytesUpperBound <= TJ_LIMITS.archiveBytes
    && TJ_LIMITS.eventBytes <= TJ_LIMITS.encodedBytes;
  check(fits, 'JOURNAL_CAPACITY');
  return { cycles, attempts, events, decodedBytesUpperBound, archiveBytesUpperBound, fits, codec: 'identity' };
}
function freshOutput(path: string): string {
  check(isAbsolute(path), 'ABSOLUTE_EXTERNAL_OUTPUT_REQUIRED');
  const parent = realpathSync(dirname(resolve(path))), output = join(parent, basename(resolve(path)));
  const source = realpathSync(fileURLToPath(new URL('..', import.meta.url))), rel = relative(source, output);
  check(rel !== '' && (rel.startsWith('..' + (process.platform === 'win32' ? '\\' : '/')) || isAbsolute(rel)), 'OUTPUT_INSIDE_SOURCE');
  mkdirSync(output); return realpathSync(output); // No recursive create, reuse or cleanup.
}
function fixture(directory: string) {
  const output = freshOutput(directory);
  const store = new MemoryStore(':memory:', { clock: { wall: () => 1000, monotonic: () => 0 }, persist() {} });
  const scope = store.setLearningConsent(store.ensureScope({ tenantId: 'synthetic-precision', subjectId: 'synthetic-precision',
    personaId: 'synthetic-precision', relationshipId: 'synthetic-precision' }), true);
  const source = store.acceptEvent(scope, { source: 'synthetic-precision', eventKey: 'frozen-toy-batch', evidence: {
    speakerId: 'synthetic-precision', speakerRole: 'subject', mode: 'self_report',
    selectedText: 'SYNTHETIC six-parameter numeric fixture; no real experience.', occurredAt: null } });
  const journal = TrainingJournal.create({ directory: output, journalId: 'synthetic-precision', authority: () => ({
    scopeId: scope.id, generation: String(scope.generation), consentRevision: String(scope.consentRevision),
    runtimeId: 'synthetic-precision-runtime', now: 1000, expiresAt: 1000000, read: true, write: true, export: true }) });
  let expected: SyntheticTrainingPlan | null = null;
  let execute: (() => { checkpoint: SyntheticCheckpointInput | null; outcome: SyntheticTrainingOutcome }) | null = null;
  let submits = 0, checkpointCalls = 0;
  let operationError: string | null = null;
  const owner = new SyntheticTrainAdapter(store, journal, { executionMode: 'SYNTHETIC_FIXTURE', runnerId: 'toy-precision',
    submit(plan) {
      submits++; check(expected !== null && execute !== null && canonical(plan) === canonical(expected), 'SUBMIT_PLAN');
      let completed: { checkpoint: SyntheticCheckpointInput | null; outcome: SyntheticTrainingOutcome };
      try { completed = execute!(); } catch (error) { operationError = errorCode(error); throw error; }
      return { started: Promise.resolve(), result: Promise.resolve({ outcome: completed.outcome }), settled: Promise.resolve(),
        cancel() {}, async checkpoint() {
          checkpointCalls++; check(completed.checkpoint !== null, 'NO_FAILED_CHECKPOINT'); return completed.checkpoint!;
        } };
    } });
  async function phase(inputVersion: TrainingVersionRequest, kind: PrepareTrainingInput['outputKind'], night: number,
    operation: (input: PrepareTrainingInput) => { checkpoint: SyntheticCheckpointInput | null; outcome: SyntheticTrainingOutcome }) {
    const job = store.beginJob(scope, [source], 'training'), lease = store.claimLease(scope, job.id);
    const input: PrepareTrainingInput = { executionMode: 'SYNTHETIC_FIXTURE', runId: 'toy-precision-run',
      attemptId: `night-${night}-${kind.toLowerCase()}`, runnerId: 'toy-precision', job, leaseToken: lease.token,
      datasetDigest: TOY_DATASET_DIGEST, splitDigest: hash('synthetic-toy-training-only'), tokenizerDigest: hash('synthetic-three-class-symbols'),
      configDigest: TOY_CONFIGURATION_DIGEST, evaluationPolicyDigest: hash('synthetic-bitwise-boundary-v1'),
      plannedSteps: '1', inputVersion, outputKind: kind };
    const { leaseToken: _token, ...plan } = input; expected = plan; execute = () => operation(input); operationError = null;
    const prepared = owner.prepare(input), handle = owner.run(prepared), count = submits;
    check(owner.run(prepared) === handle && submits === count, 'DUPLICATE_SUBMIT');
    await tick();
    const status = owner.status(handle);
    if (status.state !== 'COMPLETED') {
      let refused = false; try { await owner.checkpoint(handle); } catch { refused = true; }
      check(refused && owner.run(prepared) === handle && submits === count, 'FAILED_ONCE');
      return { input, prepared, handle, status, operationError, candidate: null, checkpoint: null };
    }
    const checkpointPromise = owner.checkpoint(handle);
    check(owner.checkpoint(handle) === checkpointPromise, 'DUPLICATE_CHECKPOINT');
    const checkpoint = await checkpointPromise;
    const candidate = owner.exportVersionCandidate(handle, checkpoint);
    check(owner.exportVersionCandidate(handle, checkpoint) === candidate && submits === count, 'DUPLICATE_EXPORT');
    check(candidate.activation === 'NOT_PERFORMED' && candidate.assurance === 'NOT_AUTHENTICATED', 'EVIDENCE_SCOPE');
    return { input, prepared, handle, status, operationError, candidate, checkpoint };
  }
  return { store, journal, owner, phase, directory: output, stats: () => ({ submits, checkpointCalls }),
    close() { journal.close(); store.close(); } };
}
function initialVersion(state: ToyPrecisionState): TrainingVersionRequest {
  const data = inspectToyPrecisionState(state);
  const binding = { baseDigest: hash('SYNTHETIC six-parameter base, not the named real model'), layoutDigest: TOY_MASTER_LAYOUT_DIGEST };
  const rootBody = { ...binding, weightsDigest: data.masterWeightsDigest, parentSnapshotDigest: null, absorbedAdapterDigest: null };
  const root = { ...rootBody, digest: plasticSnapshotDigest(rootBody) };
  return { executionMode: 'SYNTHETIC_FIXTURE', baseline: { ...binding, modelId: OFFICIAL_TRAINING_BASE, initialSnapshotDigest: root.digest },
    operation: 'ACTIVATE', target: { ...binding, plasticSnapshotDigest: root.digest, adapterDigest: null }, current: null,
    snapshots: [root], adapters: [], revocations: [] };
}
function taskEnvelope() {
  const body = { version: 1, kind: 'sleep_task_contract', taskId: 'synthetic-precision-task', instanceId: 'synthetic-precision-instance',
    mode: 'synthetic-prototype', replayPurpose: 'dream-regularization', memory_write: 'forbidden',
    rules: { version: 'synthetic-precision-v1', implementationDigest: rawTensorSha256(readFileSync(new URL('../src/sleep-precision-numeric.ts', import.meta.url))),
      configurationDigest: TOY_CONFIGURATION_DIGEST },
    samples: [{ id: 'synthetic-labels', contentKind: 'dream', generatorInstanceId: 'synthetic-precision-instance', text: 'SYNTHETIC numeric experiment.' }] };
  const task = { ...body, taskDigest: hash(canonical(body)) };
  const disclosure = { version: 1, kind: 'sleep_task_disclosure', taskId: task.taskId, instanceId: task.instanceId,
    taskDigest: task.taskDigest, rulesVersion: task.rules.version, rulesDigest: hash(canonical(task.rules)), notice: SLEEP_TASK_NOTICE };
  return { task, disclosure };
}
function precisionPlan(version: TrainingVersionRequest, parent: ToyPrecisionState, after: ToyPrecisionState,
  adapterDigest: string, adapterWeightsDigest: string, envelope: ReturnType<typeof taskEnvelope>) {
  const data = inspectToyPrecisionState(after), before = inspectToyPrecisionState(parent), { task, disclosure } = envelope;
  const derivation = { implementationDigest: task.rules.implementationDigest, configurationDigest: TOY_CONFIGURATION_DIGEST };
  const master: SleepPrecisionPlanBody['master'] = { role: 'FP32_MASTER', precision: 'FP32', scope: 'SYNTHETIC_SMALL_NETWORK',
    moduleSetDigest: TOY_MODULE_SET_DIGEST, baseDigest: version.target.baseDigest, layoutDigest: TOY_MASTER_LAYOUT_DIGEST,
    snapshotDigest: version.target.plasticSnapshotDigest, weightsDigest: data.masterWeightsDigest,
    source: { kind: 'FP32_MASTER_ABSORPTION', role: 'FP32_MASTER', precision: 'FP32',
      snapshotDigest: version.current!.plasticSnapshotDigest, weightsDigest: before.masterWeightsDigest, adapterDigest, adapterWeightsDigest }, derivation };
  const body: SleepPrecisionPlanBody = { version: 1, kind: 'sleep_precision_plan', executionMode: 'SYNTHETIC_FIXTURE',
    task: { taskId: task.taskId, instanceId: task.instanceId, taskDigest: task.taskDigest, rulesDigest: disclosure.rulesDigest },
    versionDigest: trainingArtifactVersionDigest(version.target), master,
    serving: { role: 'BF16_SERVING', precision: 'BF16', moduleSetDigest: TOY_MODULE_SET_DIGEST, layoutDigest: TOY_SERVING_LAYOUT_DIGEST,
      weightsDigest: data.servingWeightsDigest, sourceMasterDigest: sleepPrecisionMasterDigest(master), sourceWeightsDigest: data.masterWeightsDigest,
      derivation: { ...derivation, method: 'FP32_TO_BF16_CAST' } } };
  const plan = { ...body, planDigest: sleepPrecisionPlanDigest(body) };
  const inspection = inspectSleepPrecisionPlan(JSON.stringify(plan), JSON.stringify(task), JSON.stringify(disclosure), version);
  check(inspection.review === 'REVIEWABLE_DECLARATIONS', inspection.code); return { plan, inspection };
}
function persistState(directory: string, label: string, state: ToyPrecisionState) {
  const data = inspectToyPrecisionState(state), bytes = Buffer.concat(data.tensors.map(t => Buffer.from(t.bytes)));
  const payloadPath = join(directory, label + '.bin'), manifestPath = join(directory, label + '.json');
  const writeStart = performance.now(); writeFileSync(payloadPath, bytes, { flag: 'wx' }); writeJson(manifestPath, data.manifest);
  const writeMs = performance.now() - writeStart, readStart = performance.now(), reloaded = readFileSync(payloadPath);
  check(canonical(JSON.parse(readFileSync(manifestPath, 'utf8'))) === canonical(data.manifest), 'READBACK_MANIFEST');
  check(reloaded.byteLength === bytes.byteLength, 'READBACK_LENGTH');
  let cursor = 0;
  const tensors = data.tensors.map(t => { const out = { ...t, bytes: reloaded.subarray(cursor, cursor + t.bytes.length) }; cursor += t.bytes.length; return out; });
  verifyToyPrecisionTensorBytes(tensors, data.manifest);
  return { writeMs, hashReadbackMs: performance.now() - readStart, bytes: bytes.byteLength,
    payloadSha256: rawTensorSha256(reloaded), manifestDigest: data.manifest.digest };
}
const checkpoint = (input: PrepareTrainingInput, version: TrainingVersionRequest,
  weightsDigest: string, optimizerDigest: string, rngDigest: string, dataPositionDigest: string): SyntheticCheckpointInput => ({
    version, parentVersionDigest: trainingArtifactVersionDigest(input.inputVersion.target), weightsDigest, optimizerDigest,
    rngDigest, dataPositionDigest, completedSteps: input.outputKind === 'ADAPTER' ? '1' : '0', datasetDigest: input.datasetDigest,
    tokenizerDigest: input.tokenizerDigest, configDigest: input.configDigest });
type Scenario = { cycles: number; fault?: ToyPrecisionFault; unknown?: boolean };
export async function runToyPrecisionProtocol(directory: string, scenario: Scenario = { cycles: 20 }) {
  sleepPrecisionCapacity(scenario.cycles);
  const f = fixture(directory), envelope = taskEnvelope(), reports: unknown[] = [];
  let current = createToyPrecisionState(), version = initialVersion(current);
  const initialMaster = inspectToyPrecisionState(current).master, gradientDeltas: number[][] = [];
  let parentCheckpointDigest = hash(canonical(['synthetic-initial-cut', inspectToyPrecisionState(current).stateDigest]));
  let publications = 0, detections = 0, restorations = 0;
  try {
    for (let night = 1; night <= scenario.cycles; night++) {
      const cycleStart = performance.now(), parent = current, before = inspectToyPrecisionState(parent);
      const parentVersion = version, parentDigest = before.stateDigest;
      // Paired timing control never returns a candidate or changes the owner.
      const baseline = measureToyUnvalidatedCycle(parent);
      const staged: { delta?: ReturnType<typeof deriveToyDelta>; numeric?: ReturnType<typeof absorbToyDelta>;
        saved?: ReturnType<typeof persistState>; precision?: ReturnType<typeof precisionPlan> } = {};
      const adapterPhase = await f.phase(parentVersion, 'ADAPTER', night, input => {
        staged.delta = deriveToyDelta(parent); const d = inspectToyDelta(staged.delta);
        const adapterBody = { baseDigest: parentVersion.target.baseDigest, layoutDigest: TOY_MASTER_LAYOUT_DIGEST,
          weightsDigest: d.weightsDigest, plasticSnapshotDigest: parentVersion.target.plasticSnapshotDigest, parentAdapterDigest: null };
        const adapter = { ...adapterBody, digest: trainingAdapterSnapshotDigest(adapterBody) };
        const next: TrainingVersionRequest = { ...parentVersion, current: parentVersion.target,
          target: { ...parentVersion.target, adapterDigest: adapter.digest }, adapters: [...parentVersion.adapters, adapter] };
        return { outcome: 'COMPLETED', checkpoint: checkpoint(input, next, d.weightsDigest, d.optimizerDigest, d.rngDigest, d.dataPositionDigest) };
      });
      const adapterCandidate = present(adapterPhase.candidate, adapterPhase.operationError ?? 'ADAPTER_EXPORT');
      check(current === parent && inspectToyPrecisionState(current).stateDigest === parentDigest, 'PREMATURE_OPTIMIZER_PUBLICATION');
      const frozenDelta = present(staged.delta, 'ADAPTER_DELTA'), d = inspectToyDelta(frozenDelta), adapterVersion = adapterCandidate.versionRequest;
      const absorption = await f.phase(adapterVersion, 'PLASTIC_SNAPSHOT', night, input => {
        const binding: ToyPrecisionBinding = Object.freeze({ baseDigest: parentVersion.target.baseDigest,
          parentSnapshotDigest: parentVersion.target.plasticSnapshotDigest, parentCheckpointDigest, jobId: input.job.id,
          adapterDigest: adapterVersion.target.adapterDigest!, adapterWeightsDigest: d.weightsDigest,
          moduleSetDigest: TOY_MODULE_SET_DIGEST, masterLayoutDigest: TOY_MASTER_LAYOUT_DIGEST,
          servingLayoutDigest: TOY_SERVING_LAYOUT_DIGEST, masterRole: 'FP32_MASTER', servingRole: 'BF16_SERVING' });
        check(current === parent && version === parentVersion && parentCheckpointDigest === binding.parentCheckpointDigest, 'CURRENT_PARENT_CHANGED');
        const numeric = absorbToyDelta(parent, frozenDelta, binding, binding, scenario.fault); staged.numeric = numeric;
        if (!numeric.accepted) return { outcome: 'FAILED', checkpoint: null };
        if (scenario.unknown) return { outcome: 'UNKNOWN', checkpoint: null };
        const after = inspectToyPrecisionState(numeric.state);
        const snapshotBody = { baseDigest: parentVersion.target.baseDigest, layoutDigest: TOY_MASTER_LAYOUT_DIGEST,
          weightsDigest: after.masterWeightsDigest, parentSnapshotDigest: parentVersion.target.plasticSnapshotDigest,
          absorbedAdapterDigest: adapterVersion.target.adapterDigest! };
        const snapshot = { ...snapshotBody, digest: plasticSnapshotDigest(snapshotBody) };
        const next: TrainingVersionRequest = { ...adapterVersion, current: adapterVersion.target,
          target: { ...adapterVersion.target, plasticSnapshotDigest: snapshot.digest, adapterDigest: null }, snapshots: [...adapterVersion.snapshots, snapshot] };
        check(inspectTrainingArtifactVersion(next).review === 'REVIEWABLE_DECLARATIONS', 'SNAPSHOT_LINEAGE');
        staged.precision = precisionPlan(next, parent, numeric.state, binding.adapterDigest, d.weightsDigest, envelope);
        staged.saved = persistState(f.directory, `night-${night}-cut`, numeric.state);
        return { outcome: 'COMPLETED', checkpoint: checkpoint(input, next, after.masterWeightsDigest,
          after.optimizerDigest, after.rngDigest, after.dataPositionDigest) };
      });
      const result = present(staged.numeric, absorption.operationError ?? 'ABSORPTION_NOT_COMPUTED');
      detections += result.detected; restorations += result.recovered;
      if (absorption.candidate === null) {
        check(current === parent && inspectToyPrecisionState(current).stateDigest === parentDigest, 'FAILED_CURRENT_CHANGED');
        reports.push({ night, state: absorption.status.state, detected: result.detected, restored: result.recovered,
          code: result.code, operationError: absorption.operationError, currentUnchanged: true, publication: 'NOT_PERFORMED', numericTimings: result.timings });
        break; // No retry, new job, resumed attempt, or continuation after failure/UNKNOWN.
      }
      check(result.accepted && current === parent && version === parentVersion, 'COMMIT_BINDING');
      const io = present(staged.saved, 'CHECKPOINT_NOT_SAVED'), plan = present(staged.precision, 'PRECISION_NOT_INSPECTED');
      const commitStart = performance.now(); current = result.state; version = absorption.candidate.versionRequest;
      parentCheckpointDigest = absorption.checkpoint!.checkpointDigest; publications++;
      const publishMs = performance.now() - commitStart, after = inspectToyPrecisionState(current);
      if (gradientDeltas.length < 3) {
        check(rawTensorSha256(d.bytes) === d.weightsDigest, 'DELTA_BYTES_CHANGED');
        const view = new DataView(d.bytes.buffer, d.bytes.byteOffset, d.bytes.byteLength);
        gradientDeltas.push(Array.from({ length: 6 }, (_, i) => view.getFloat32(i * 4, true)));
      }
      const cycleWallMs = performance.now() - cycleStart - baseline.wallMs;
      const selectedValidationMs = result.timings.selectedValidationMs + io.hashReadbackMs;
      reports.push({ night, state: 'COMPLETED', before: parentDigest, after: after.stateDigest,
        qualityProbe: { beforeNll: toyProbeNll(before.master), afterMasterNll: toyProbeNll(after.master), afterServingNll: toyProbeNll(after.serving) },
        deltaWeightsDigest: d.weightsDigest, optimizerPublishedOnlyAtAbsorption: true,
        adapterCheckpointDigest: adapterPhase.checkpoint!.checkpointDigest,
        snapshotCheckpointDigest: absorption.checkpoint!.checkpointDigest, versionDigest: absorption.candidate.checkpoint.versionDigest,
        precisionPlan: plan.plan, inspection: plan.inspection, numericTimings: result.timings, io,
        publishMs, cycleWallMs, selectedValidationFraction: selectedValidationMs / cycleWallMs,
        validationAccounting: 'PARTIAL selected buckets only: excludes parent checks in primary compute/build, initial saved-cut/binding checks, and orchestration; not total verification overhead',
        numericalBaselineMs: baseline.wallMs, numericalIncrementFraction: baseline.wallMs > 0 ? (result.timings.wallMs - baseline.wallMs) / baseline.wallMs : null,
        overhead15Percent: 'DIAGNOSTIC_ONLY', activation: 'NOT_PERFORMED' });
    }
    const events = f.journal.status().events;
    const expectedEvents = publications * 10 + (reports.length > publications ? 8 : 0);
    check(events === expectedEvents, 'JOURNAL_EVENT_COUNT');
    return { reports, publications, detections, restorations, events, stats: f.stats(), final: inspectToyPrecisionState(current).manifest,
      gradientAccumulation: gradientDeltas.length >= 2 ? compareToyAccumulation(initialMaster, gradientDeltas) : null,
      gradientAccumulationEstimand: 'same frozen deltas from the FP32 training path; isolates accumulation, not separate retraining',
      cleanCyclesObserved: scenario.fault || scenario.unknown ? 0 : publications,
      falseAlertsObserved: scenario.fault || scenario.unknown ? null : detections,
      assurance: 'SYNTHETIC_ONLY_NOT_AUTHENTICATED', activation: 'NOT_PERFORMED', realModelLoaded: false,
      rollbackScope: 'SCRATCH_RESTORE_CURRENT_UNCHANGED', crossMachine: 'NOT_RUN', hardwareAcceptance: 'NOT_RUN' };
  } finally { f.close(); }
}
export function runToyPrecisionFaultMatrix() {
  const parent = createToyPrecisionState(), delta = deriveToyDelta(parent), d = inspectToyDelta(delta);
  const binding: ToyPrecisionBinding = Object.freeze({ baseDigest: hash('toy-base'), parentSnapshotDigest: hash('toy-parent'),
    parentCheckpointDigest: hash('toy-checkpoint'), jobId: 'toy-pure-matrix', adapterDigest: hash('toy-adapter'),
    adapterWeightsDigest: d.weightsDigest, moduleSetDigest: TOY_MODULE_SET_DIGEST, masterLayoutDigest: TOY_MASTER_LAYOUT_DIGEST,
    servingLayoutDigest: TOY_SERVING_LAYOUT_DIGEST, masterRole: 'FP32_MASTER', servingRole: 'BF16_SERVING' });
  const matrix = toyPrecisionFaultMatrix(), records = matrix.map(fault => {
    const result = absorbToyDelta(parent, delta, binding, binding, fault);
    const expectedCodes = expectedToyFaultCodes(fault), expectedDetection = expectedCodes.includes(result.code);
    return { id: fault.id, accepted: result.accepted, detected: result.detected, recovered: result.recovered, expectedCodes, expectedDetection,
      restorationMatchesParent: result.restorationMatchesParent, code: result.code, timings: result.timings };
  });
  const detected = records.reduce((n, r) => n + r.detected, 0), recovered = records.reduce((n, r) => n + r.recovered, 0);
  return { matrixDigest: hash(canonical(matrix)), cases: matrix.length, detected, recovered,
    allPrederegisteredCasesDetectedAndRestored: detected === matrix.length && recovered === matrix.length
      && records.every(r => !r.accepted && r.expectedDetection && r.code !== 'SP_INTERNAL'),
    scope: 'FROZEN_SINGLE_FAULT_MATRIX_ONLY', commonModeErrors: 'NOT_COVERED', records };
}
export async function runSleepPrecisionCycleCheck(outputDirectory: string) {
  const output = freshOutput(outputDirectory), capacity = sleepPrecisionCapacity(), matrix = toyPrecisionFaultMatrix();
  try {
    writeJson(join(output, 'preregistration.json'), { config: TOY_PRECISION_CONFIG, capacity, faultMatrix: matrix,
      faultMatrixDigest: hash(canonical(matrix)), positiveControl: { initial: 1, delta: 2 ** -9, nights: 3 },
      lossSpikeControl: 'measurement-only NLL + 1; not evidence of arbitrary actual training-loss explosion detection',
      timing: { selectedValidation: 'PARTIAL: replica including second gradient + selected boundary hash/readback + probe + final verified copy; other parent/binding/orchestration checks remain outside these buckets',
        cycle: 'actual two-stage wall excluding separately timed baseline control',
        baseline: 'same primary arithmetic/add/cast/allocation with already-owned input bytes; no checkpoint-boundary verification/hash/replica/probe, shared arithmetic finite checks retained; no published state',
        numericalWallComparison: 'reported primary-compute plus absorption wall minus the paired unvalidated control; end-to-end two-stage wall is separate; selectedValidationFraction is not complete overhead or a 15 percent acceptance gate',
        overhead15Percent: 'PROPOSED_DIAGNOSTIC_NOT_GATE', minimumSamplesForProductionClaims: 'NOT_ESTABLISHED' } });
    const positiveControl = compareToyAccumulation(Array<number>(6).fill(1), Array.from({ length: 3 }, () => Array<number>(6).fill(2 ** -9)));
    check(positiveControl.every(r => r.directBf16.every(v => v === 1)), 'POSITIVE_CONTROL_DIRECT');
    check(positiveControl[2]!.master.every(v => v === 1 + 3 / 512) && positiveControl[2]!.serving.every(v => v === 1 + 1 / 128), 'POSITIVE_CONTROL_MASTER');
    const clean = await runToyPrecisionProtocol(join(output, 'clean-journal'));
    const faults = runToyPrecisionFaultMatrix();
    const protocolFault = await runToyPrecisionProtocol(join(output, 'fault-journal'), { cycles: 1,
      fault: { id: 'protocol-master-bit', phase: 'AFTER_SEAL', kind: 'BIT', tensorId: 'FP32_MASTER/0', element: 0, bit: 31 } });
    const unknown = await runToyPrecisionProtocol(join(output, 'unknown-journal'), { cycles: 1, unknown: true });
    const report = { config: TOY_PRECISION_CONFIG, capacity, positiveControl, clean, faults, protocolFault, unknown,
      evidenceScope: 'CPU_SYNTHETIC_SMALL_NETWORK', modelNameInLegacyVersion: 'SYNTHETIC_IDENTITY_TEMPLATE_ONLY',
      inferencePrecision: 'BF16_WEIGHTS_DECODED_FOR_JS_NUMBER_FORWARD', activation: 'NOT_PERFORMED',
      twentyCleanInterpretation: 'observed counts only; not a population zero-false-alarm bound',
      crossMachineLogprobTolerance: 'NOT_MEASURED_NO_0.5_NOISE_ASSUMPTION' };
    writeJson(join(output, 'report.json'), report);
    check(clean.cleanCyclesObserved === 20 && clean.falseAlertsObserved === 0, 'CLEAN_CYCLES');
    check(faults.allPrederegisteredCasesDetectedAndRestored && protocolFault.detections === 1 && protocolFault.restorations === 1, 'FAULT_MATRIX');
    check(unknown.publications === 0 && unknown.events === 8, 'UNKNOWN_NOT_REPLAYED');
    return report;
  } catch (error) { writeJson(join(output, 'failure.json'), { code: errorCode(error), evidenceRetained: true }); throw error; }
}
if (process.argv[1] && resolve(process.argv[1]) === fileURLToPath(import.meta.url)) {
  const args = process.argv.slice(2);
  if (args.length !== 2 || args[0] !== '--output-root') throw new Error('Usage: sleep-precision-cycle-check.ts --output-root <new absolute external directory>');
  await runSleepPrecisionCycleCheck(args[1]!);
}
