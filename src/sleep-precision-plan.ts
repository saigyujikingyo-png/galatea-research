import { frozenCopy } from './curation-types.ts';
import { validateSleepTaskContract } from './sleep-task-contract.ts';
import { inspectTrainingArtifactVersion } from './training-artifact-version.ts';
import type { TrainingVersionInspection, TrainingVersionRequest } from './training-artifact-version.ts';
import { CoreError, fail } from './validation.ts';
import { canonical, copyJson, digest, hash, id, oneOf, parseJson, shape } from './wf1-json.ts';

type Implementation = Readonly<{ implementationDigest: string; configurationDigest: string }>;
export type SleepPrecisionMaster = Readonly<{
  role: 'FP32_MASTER'; precision: 'FP32'; scope: 'ATTENTION_QKVO_MAMBA_IN_OUT' | 'SYNTHETIC_SMALL_NETWORK';
  moduleSetDigest: string; baseDigest: string; layoutDigest: string;
  snapshotDigest: string; weightsDigest: string;
  source: Readonly<{
    kind: 'FROZEN_BASE_INITIALIZATION'; precision: 'ORIGINAL_MIXED'; baseDigest: string; layoutDigest: string;
  }> | Readonly<{
    kind: 'FP32_MASTER_ABSORPTION'; role: 'FP32_MASTER'; precision: 'FP32';
    snapshotDigest: string; weightsDigest: string; adapterDigest: string; adapterWeightsDigest: string;
  }>;
  derivation: Implementation;
}>;
export type SleepPrecisionPlanBody = Readonly<{
  version: 1; kind: 'sleep_precision_plan'; executionMode: 'SYNTHETIC_FIXTURE';
  task: Readonly<{ taskId: string; instanceId: string; taskDigest: string; rulesDigest: string }>;
  versionDigest: string;
  master: SleepPrecisionMaster;
  serving: Readonly<{
    role: 'BF16_SERVING'; precision: 'BF16'; moduleSetDigest: string; layoutDigest: string; weightsDigest: string;
    sourceMasterDigest: string; sourceWeightsDigest: string;
    derivation: Implementation & Readonly<{ method: 'FP32_TO_BF16_CAST' }>;
  }>;
}>;
export type SleepPrecisionPlan = SleepPrecisionPlanBody & Readonly<{ planDigest: string }>;

function implementation(input: unknown): Implementation {
  const value = shape(input, ['implementationDigest', 'configurationDigest']);
  return { implementationDigest: digest(value.implementationDigest), configurationDigest: digest(value.configurationDigest) };
}
function masterSource(input: unknown): SleepPrecisionMaster['source'] {
  const value = shape(input, input !== null && typeof input === 'object' &&
    (input as Record<string, unknown>).kind === 'FROZEN_BASE_INITIALIZATION'
    ? ['kind', 'precision', 'baseDigest', 'layoutDigest']
    : ['kind', 'role', 'precision', 'snapshotDigest', 'weightsDigest', 'adapterDigest', 'adapterWeightsDigest']);
  if (value.kind === 'FROZEN_BASE_INITIALIZATION') return {
    kind: value.kind, precision: oneOf(value.precision, ['ORIGINAL_MIXED']),
    baseDigest: digest(value.baseDigest), layoutDigest: digest(value.layoutDigest),
  };
  return { kind: oneOf(value.kind, ['FP32_MASTER_ABSORPTION']), role: oneOf(value.role, ['FP32_MASTER']),
    precision: oneOf(value.precision, ['FP32']), snapshotDigest: digest(value.snapshotDigest), weightsDigest: digest(value.weightsDigest),
    adapterDigest: digest(value.adapterDigest), adapterWeightsDigest: digest(value.adapterWeightsDigest) };
}
function master(input: unknown): SleepPrecisionMaster {
  const value = shape(input, ['role', 'precision', 'scope', 'moduleSetDigest', 'baseDigest', 'layoutDigest',
    'snapshotDigest', 'weightsDigest', 'source', 'derivation']);
  return { role: oneOf(value.role, ['FP32_MASTER']), precision: oneOf(value.precision, ['FP32']),
    scope: oneOf(value.scope, ['ATTENTION_QKVO_MAMBA_IN_OUT', 'SYNTHETIC_SMALL_NETWORK']), moduleSetDigest: digest(value.moduleSetDigest),
    baseDigest: digest(value.baseDigest), layoutDigest: digest(value.layoutDigest), snapshotDigest: digest(value.snapshotDigest),
    weightsDigest: digest(value.weightsDigest), source: masterSource(value.source), derivation: implementation(value.derivation) };
}
function body(input: unknown): SleepPrecisionPlanBody {
  const value = shape(input, ['version', 'kind', 'executionMode', 'task', 'versionDigest', 'master', 'serving']);
  if (value.version !== 1 || value.kind !== 'sleep_precision_plan') fail('SLEEP_PRECISION_VERSION');
  const task = shape(value.task, ['taskId', 'instanceId', 'taskDigest', 'rulesDigest']);
  const serving = shape(value.serving, ['role', 'precision', 'moduleSetDigest', 'layoutDigest', 'weightsDigest',
    'sourceMasterDigest', 'sourceWeightsDigest', 'derivation']);
  const derivation = shape(serving.derivation, ['method', 'implementationDigest', 'configurationDigest']);
  return { version: 1, kind: 'sleep_precision_plan', executionMode: oneOf(value.executionMode, ['SYNTHETIC_FIXTURE']),
    task: { taskId: id(task.taskId), instanceId: id(task.instanceId), taskDigest: digest(task.taskDigest), rulesDigest: digest(task.rulesDigest) },
    versionDigest: digest(value.versionDigest), master: master(value.master),
    serving: { role: oneOf(serving.role, ['BF16_SERVING']), precision: oneOf(serving.precision, ['BF16']),
      moduleSetDigest: digest(serving.moduleSetDigest), layoutDigest: digest(serving.layoutDigest), weightsDigest: digest(serving.weightsDigest),
      sourceMasterDigest: digest(serving.sourceMasterDigest), sourceWeightsDigest: digest(serving.sourceWeightsDigest),
      derivation: { method: oneOf(derivation.method, ['FP32_TO_BF16_CAST']),
        implementationDigest: digest(derivation.implementationDigest), configurationDigest: digest(derivation.configurationDigest) } } };
}
const masterIdentity = (value: SleepPrecisionMaster): string => hash(canonical(['synthetic-sleep-precision-master', 1, value]));
const planIdentity = (value: SleepPrecisionPlanBody): string => hash(canonical(['synthetic-sleep-precision-plan', 1, value]));
export function sleepPrecisionMasterDigest(input: SleepPrecisionMaster): string {
  return masterIdentity(master(copyJson(input)));
}
export function sleepPrecisionPlanDigest(input: SleepPrecisionPlanBody): string {
  return planIdentity(body(copyJson(input)));
}
function report(review: TrainingVersionInspection['review'], code: string, planDigest: string | null,
  masterDigest: string | null, versionInspection: TrainingVersionInspection | null) {
  return frozenCopy({ review, admission: review === 'REJECTED' ? 'REJECTED' as const : 'UNCONFIRMED' as const, code,
    assurance: 'NOT_AUTHENTICATED' as const, weights: 'NOT_VERIFIED' as const, derivation: 'NOT_EXECUTED' as const,
    multiNight: 'PENDING' as const, execution: 'NOT_AUTHORIZED' as const, activation: 'NOT_PERFORMED' as const,
    planDigest, masterDigest, versionInspection });
}

export function inspectSleepPrecisionPlan(rawPlan: string, rawTask: string, rawDisclosure: string,
  versionInput: TrainingVersionRequest): ReturnType<typeof report> {
  let planDigest: string | null = null, masterDigest: string | null = null, versionInspection: TrainingVersionInspection | null = null;
  try {
    const parsed = shape(parseJson(rawPlan), ['version', 'kind', 'executionMode', 'task', 'versionDigest', 'master', 'serving', 'planDigest']);
    const { planDigest: claimedDigest, ...fields } = parsed;
    const plan = body(fields);
    planDigest = planIdentity(plan); masterDigest = masterIdentity(plan.master);
    if (digest(claimedDigest) !== planDigest) fail('SLEEP_PRECISION_DIGEST_MISMATCH');
    const task = validateSleepTaskContract(rawTask, rawDisclosure, 'dream-replay').contract;
    if (plan.task.taskId !== task.taskId || plan.task.instanceId !== task.instanceId || plan.task.taskDigest !== task.taskDigest ||
        plan.task.rulesDigest !== hash(canonical(task.rules))) fail('SLEEP_PRECISION_TASK_MISMATCH');
    const request = copyJson(versionInput) as unknown as TrainingVersionRequest;
    versionInspection = inspectTrainingArtifactVersion(request);
    if (versionInspection.review === 'REJECTED') return report('REJECTED', 'VERSION_REJECTED', planDigest, masterDigest, versionInspection);
    if (plan.versionDigest !== versionInspection.versionDigest) fail('SLEEP_PRECISION_VERSION_MISMATCH');
    if (request.target.adapterDigest !== null) fail('SLEEP_PRECISION_ATTACHED_ADAPTER');
    const declared = plan.master, serving = plan.serving;
    if (declared.baseDigest !== request.target.baseDigest || declared.layoutDigest !== request.target.layoutDigest ||
        declared.snapshotDigest !== request.target.plasticSnapshotDigest) fail('SLEEP_PRECISION_MASTER_MISMATCH');
    if (serving.sourceMasterDigest !== masterDigest || serving.sourceWeightsDigest !== declared.weightsDigest ||
        serving.moduleSetDigest !== declared.moduleSetDigest) fail('SLEEP_PRECISION_SERVING_SOURCE_MISMATCH');
    if (serving.layoutDigest === declared.layoutDigest || serving.weightsDigest === declared.weightsDigest)
      fail('SLEEP_PRECISION_ARTIFACT_ALIAS');
    if (request.revocations?.some(component => component.kind === 'LAYOUT' && component.digest === serving.layoutDigest))
      fail('SLEEP_PRECISION_SERVING_LAYOUT_REVOKED');
    const source = declared.source;
    const sourceComponents = source.kind === 'FROZEN_BASE_INITIALIZATION'
      ? [{ kind: 'BASE', digest: source.baseDigest }, { kind: 'LAYOUT', digest: source.layoutDigest }]
      : [{ kind: 'SNAPSHOT', digest: source.snapshotDigest }, { kind: 'ADAPTER', digest: source.adapterDigest }];
    if (sourceComponents.some(component => versionInspection!.revokedClosure.some(revoked =>
      revoked.kind === component.kind && revoked.digest === component.digest))) fail('SLEEP_PRECISION_SOURCE_REVOKED');
    const target = request.snapshots.find(snapshot => snapshot.digest === declared.snapshotDigest);
    let missing = target === undefined;
    if (target && declared.weightsDigest !== target.weightsDigest) fail('SLEEP_PRECISION_MASTER_WEIGHTS_MISMATCH');
    if (source.kind === 'FROZEN_BASE_INITIALIZATION') {
      if (source.baseDigest !== request.baseline.baseDigest || source.layoutDigest === declared.layoutDigest ||
          (target && (target.parentSnapshotDigest !== null || target.absorbedAdapterDigest !== null)))
        fail('SLEEP_PRECISION_INITIAL_SOURCE_MISMATCH');
    } else {
      if (target && (source.snapshotDigest !== target.parentSnapshotDigest || source.adapterDigest !== target.absorbedAdapterDigest))
        fail('SLEEP_PRECISION_ABSORPTION_SOURCE_MISMATCH');
      const parent = request.snapshots.find(snapshot => snapshot.digest === source.snapshotDigest);
      const adapter = request.adapters.find(candidate => candidate.digest === source.adapterDigest);
      if (adapter && adapter.plasticSnapshotDigest !== source.snapshotDigest) fail('SLEEP_PRECISION_ABSORPTION_SOURCE_MISMATCH');
      if ((parent && parent.weightsDigest !== source.weightsDigest) || (adapter && adapter.weightsDigest !== source.adapterWeightsDigest))
        fail('SLEEP_PRECISION_ABSORPTION_WEIGHTS_MISMATCH');
      missing = missing || !parent || !adapter;
    }
    if (versionInspection.review === 'UNCONFIRMED') return report('UNCONFIRMED', 'VERSION_UNCONFIRMED', planDigest, masterDigest, versionInspection);
    return report(missing ? 'UNCONFIRMED' : 'REVIEWABLE_DECLARATIONS', missing ? 'PRECISION_SOURCE_INCOMPLETE' : 'PRECISION_DECLARATIONS_ONLY',
      planDigest, masterDigest, versionInspection);
  } catch (error) {
    return report('REJECTED', error instanceof CoreError ? error.code : 'INVALID_PRECISION_REQUEST', planDigest, masterDigest, versionInspection);
  }
}
