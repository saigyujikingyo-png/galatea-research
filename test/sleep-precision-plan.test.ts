import assert from 'node:assert/strict';
import { test } from 'node:test';
import { canonical, hash } from '../src/wf1-json.ts';
import { SLEEP_TASK_NOTICE } from '../src/sleep-task-contract.ts';
import { OFFICIAL_TRAINING_BASE, inspectTrainingArtifactVersion, plasticSnapshotDigest,
  trainingAdapterSnapshotDigest, trainingArtifactVersionDigest } from '../src/training-artifact-version.ts';
import type { PlasticSnapshot, TrainingAdapterSnapshot, TrainingVersionRequest } from '../src/training-artifact-version.ts';
import { inspectSleepPrecisionPlan, sleepPrecisionMasterDigest, sleepPrecisionPlanDigest } from '../src/sleep-precision-plan.ts';
import type { SleepPrecisionPlan, SleepPrecisionPlanBody } from '../src/sleep-precision-plan.ts';

const digestOf = (label: string) => hash('SYNTHETIC ' + label);
function fixture(initial = false) {
  const binding = { baseDigest: digestOf('base'), layoutDigest: digestOf('FP32 layout') };
  const rootBody = { ...binding, weightsDigest: digestOf('root FP32 weights'), parentSnapshotDigest: null, absorbedAdapterDigest: null };
  const root: PlasticSnapshot = { ...rootBody, digest: plasticSnapshotDigest(rootBody) };
  const adapterBody = { ...binding, weightsDigest: digestOf('adapter weights'), plasticSnapshotDigest: root.digest, parentAdapterDigest: null };
  const adapter: TrainingAdapterSnapshot = { ...adapterBody, digest: trainingAdapterSnapshotDigest(adapterBody) };
  const nextBody = { ...binding, weightsDigest: digestOf('updated FP32 weights'), parentSnapshotDigest: root.digest, absorbedAdapterDigest: adapter.digest };
  const next: PlasticSnapshot = { ...nextBody, digest: plasticSnapshotDigest(nextBody) };
  const target = initial ? root : next;
  const version: TrainingVersionRequest = { executionMode: 'SYNTHETIC_FIXTURE', operation: 'ACTIVATE',
    baseline: { ...binding, modelId: OFFICIAL_TRAINING_BASE, initialSnapshotDigest: root.digest },
    target: { ...binding, plasticSnapshotDigest: target.digest, adapterDigest: null }, current: null,
    snapshots: [root, next], adapters: [adapter], revocations: [] };
  const taskBody = { version: 1, kind: 'sleep_task_contract', taskId: 'synthetic-task', instanceId: 'synthetic-instance',
    mode: 'synthetic-prototype', replayPurpose: 'dream-regularization', memory_write: 'forbidden',
    rules: { version: 'synthetic-rules', implementationDigest: digestOf('sleep code'), configurationDigest: digestOf('sleep configuration') },
    samples: [{ id: 'sample', contentKind: 'dream', generatorInstanceId: 'synthetic-instance', text: 'SYNTHETIC imagined orange lake.' }] };
  const task = { ...taskBody, taskDigest: hash(canonical(taskBody)) };
  const disclosure = { version: 1, kind: 'sleep_task_disclosure', taskId: task.taskId, instanceId: task.instanceId,
    taskDigest: task.taskDigest, rulesVersion: task.rules.version, rulesDigest: hash(canonical(task.rules)), notice: SLEEP_TASK_NOTICE };
  const planBody: SleepPrecisionPlanBody = { version: 1, kind: 'sleep_precision_plan', executionMode: 'SYNTHETIC_FIXTURE',
    task: { taskId: task.taskId, instanceId: task.instanceId, taskDigest: task.taskDigest, rulesDigest: disclosure.rulesDigest },
    versionDigest: trainingArtifactVersionDigest(version.target),
    master: { ...binding, role: 'FP32_MASTER', precision: 'FP32', scope: 'ATTENTION_QKVO_MAMBA_IN_OUT',
      moduleSetDigest: digestOf('exact QKVO and Mamba in out module names'), snapshotDigest: target.digest, weightsDigest: target.weightsDigest,
      source: initial ? { kind: 'FROZEN_BASE_INITIALIZATION', precision: 'ORIGINAL_MIXED', baseDigest: binding.baseDigest, layoutDigest: digestOf('original layout') }
        : { kind: 'FP32_MASTER_ABSORPTION', role: 'FP32_MASTER', precision: 'FP32', snapshotDigest: root.digest,
          weightsDigest: root.weightsDigest, adapterDigest: adapter.digest, adapterWeightsDigest: adapter.weightsDigest },
      derivation: { implementationDigest: digestOf('master build'), configurationDigest: digestOf('master build config') } },
    serving: { role: 'BF16_SERVING', precision: 'BF16', moduleSetDigest: digestOf('exact QKVO and Mamba in out module names'),
      layoutDigest: digestOf('BF16 layout'), weightsDigest: digestOf('BF16 weights'), sourceMasterDigest: '', sourceWeightsDigest: target.weightsDigest,
      derivation: { method: 'FP32_TO_BF16_CAST', implementationDigest: digestOf('cast'), configurationDigest: digestOf('cast config') } } };
  const plan = { ...planBody, serving: { ...planBody.serving, sourceMasterDigest: sleepPrecisionMasterDigest(planBody.master) }, planDigest: '' };
  reseal(plan);
  return { plan, version, task, disclosure, root, next, adapter };
}
type Fixture = ReturnType<typeof fixture>;
function reseal(plan: SleepPrecisionPlan): void {
  const { planDigest: ignored, ...value } = plan;
  Object.assign(plan, { planDigest: hash(canonical(['synthetic-sleep-precision-plan', 1, value])) });
}
function rebindMaster(plan: SleepPrecisionPlan): void {
  Object.assign(plan.serving, { sourceMasterDigest: sleepPrecisionMasterDigest(plan.master) });
  reseal(plan);
}
const inspect = (value: Fixture) => inspectSleepPrecisionPlan(JSON.stringify(value.plan), JSON.stringify(value.task), JSON.stringify(value.disclosure), value.version);
function assertReport(value: Fixture, review: 'REJECTED' | 'UNCONFIRMED' | 'REVIEWABLE_DECLARATIONS', code: string) {
  const result = inspect(value);
  assert.equal(result.review, review); assert.equal(result.code, code);
  assert.equal(result.admission, review === 'REJECTED' ? 'REJECTED' : 'UNCONFIRMED');
  assert.deepEqual([result.assurance, result.weights, result.derivation, result.multiNight, result.execution, result.activation],
    ['NOT_AUTHENTICATED', 'NOT_VERIFIED', 'NOT_EXECUTED', 'PENDING', 'NOT_AUTHORIZED', 'NOT_PERFORMED']);
  return result;
}

test('source initialization and absorption plans compose with existing contracts, without upgrading evidence', () => {
  for (const initial of [true, false]) {
    const value = fixture(initial), before = structuredClone(value);
    const legacy = inspectTrainingArtifactVersion(value.version);
    const result = assertReport(value, 'REVIEWABLE_DECLARATIONS', 'PRECISION_DECLARATIONS_ONLY');
    assert.deepEqual(result.versionInspection, legacy);
    assert.equal(result.planDigest, value.plan.planDigest);
    assert.notEqual(result.planDigest, legacy.versionDigest);
    const { planDigest: ignored, ...body } = value.plan;
    assert.equal(sleepPrecisionPlanDigest(body), value.plan.planDigest);
    assert.deepEqual(inspect(value), result); assert.deepEqual(value, before);
    assert.ok(Object.isFrozen(result) && Object.isFrozen(result.versionInspection) && Object.isFrozen(result.versionInspection?.revokedClosure));
    assert.doesNotMatch(JSON.stringify(result), /orange lake/);
  }
});

test('explicit small-network scope reuses the plan without changing the original scope or digest formula', () => {
  const original = fixture(), oldBytes = JSON.stringify(original.plan), oldDigest = original.plan.planDigest;
  const value = fixture(); Object.assign(value.plan.master, { scope: 'SYNTHETIC_SMALL_NETWORK' }); rebindMaster(value.plan);
  assertReport(value, 'REVIEWABLE_DECLARATIONS', 'PRECISION_DECLARATIONS_ONLY');
  assert.notEqual(value.plan.planDigest, oldDigest);
  assert.equal(original.plan.master.scope, 'ATTENTION_QKVO_MAMBA_IN_OUT');
  const { planDigest: ignored, ...oldBody } = original.plan;
  assert.equal(sleepPrecisionPlanDigest(oldBody), hash(canonical(['synthetic-sleep-precision-plan', 1, oldBody])));
  assert.equal(original.plan.planDigest, oldDigest); assert.equal(JSON.stringify(original.plan), oldBytes);
  assertReport(original, 'REVIEWABLE_DECLARATIONS', 'PRECISION_DECLARATIONS_ONLY');
});

test('role, dtype, scope, method and unrecognized acceptance declarations fail closed even when resealed', () => {
  for (const [area, key, replacement] of [
    ['master', 'role', 'BF16_SERVING'], ['master', 'precision', 'BF16'], ['master', 'scope', 'ALL_WEIGHTS'],
    ['serving', 'role', 'FP32_MASTER'], ['serving', 'precision', 'FP32'], ['serving', 'lossless', true],
  ] as const) {
    const value = fixture(); Object.assign(value.plan[area], { [key]: replacement }); reseal(value.plan);
    assertReport(value, 'REJECTED', 'INVALID_PRECISION_REQUEST');
  }
  const value = fixture(); Object.assign(value.plan.serving.derivation, { method: 'BF16_TO_FP32_RECOVERY' }); reseal(value.plan);
  assertReport(value, 'REJECTED', 'INVALID_PRECISION_REQUEST');
});

test('every independent master or serving digest is committed, and master changes invalidate the serving source', () => {
  for (const area of ['master', 'serving'] as const) for (const key of ['moduleSetDigest', 'layoutDigest', 'weightsDigest'] as const) {
    const value = fixture(); Object.assign(value.plan[area], { [key]: digestOf('different') });
    assertReport(value, 'REJECTED', 'SLEEP_PRECISION_DIGEST_MISMATCH');
  }
  for (const area of ['master', 'serving'] as const) for (const key of ['implementationDigest', 'configurationDigest'] as const) {
    const value = fixture(); Object.assign(value.plan[area].derivation, { [key]: digestOf('different implementation') });
    assertReport(value, 'REJECTED', 'SLEEP_PRECISION_DIGEST_MISMATCH');
    reseal(value.plan);
    assertReport(value, area === 'master' ? 'REJECTED' : 'REVIEWABLE_DECLARATIONS',
      area === 'master' ? 'SLEEP_PRECISION_SERVING_SOURCE_MISMATCH' : 'PRECISION_DECLARATIONS_ONLY');
  }
});

test('resealed identity substitutions cannot cross version, snapshot, weights or precise module set', () => {
  for (const [area, key, code] of [
    ['master', 'baseDigest', 'SLEEP_PRECISION_MASTER_MISMATCH'], ['master', 'layoutDigest', 'SLEEP_PRECISION_MASTER_MISMATCH'],
    ['master', 'snapshotDigest', 'SLEEP_PRECISION_MASTER_MISMATCH'], ['master', 'weightsDigest', 'SLEEP_PRECISION_MASTER_WEIGHTS_MISMATCH'],
    ['serving', 'moduleSetDigest', 'SLEEP_PRECISION_SERVING_SOURCE_MISMATCH'],
    ['serving', 'sourceMasterDigest', 'SLEEP_PRECISION_SERVING_SOURCE_MISMATCH'],
    ['serving', 'sourceWeightsDigest', 'SLEEP_PRECISION_SERVING_SOURCE_MISMATCH'],
  ] as const) {
    const value = fixture(); Object.assign(value.plan[area], { [key]: digestOf('substitution') });
    if (area === 'master') {
      Object.assign(value.plan.serving, { sourceWeightsDigest: value.plan.master.weightsDigest }); rebindMaster(value.plan);
    } else reseal(value.plan);
    assertReport(value, 'REJECTED', code);
  }
  const value = fixture(); Object.assign(value.plan, { versionDigest: digestOf('wrong version') }); reseal(value.plan);
  assertReport(value, 'REJECTED', 'SLEEP_PRECISION_VERSION_MISMATCH');
});

test('source ancestry and absorbed adapter hashes are checked, not just hashed into a self-consistent plan', () => {
  for (const key of ['snapshotDigest', 'adapterDigest', 'weightsDigest', 'adapterWeightsDigest'] as const) {
    const value = fixture(); Object.assign(value.plan.master.source, { [key]: digestOf('wrong source') }); rebindMaster(value.plan);
    assertReport(value, 'REJECTED', key === 'snapshotDigest' || key === 'adapterDigest'
      ? 'SLEEP_PRECISION_ABSORPTION_SOURCE_MISMATCH' : 'SLEEP_PRECISION_ABSORPTION_WEIGHTS_MISMATCH');
  }
  const changed = fixture(); Object.assign(changed.plan.master, { source: fixture(true).plan.master.source }); rebindMaster(changed.plan);
  assertReport(changed, 'REJECTED', 'SLEEP_PRECISION_INITIAL_SOURCE_MISMATCH');
  const promoted = fixture(); Object.assign(promoted.plan.master.source, { role: 'BF16_SERVING', precision: 'BF16' }); reseal(promoted.plan);
  assertReport(promoted, 'REJECTED', 'INVALID_PRECISION_REQUEST');
});

test('FP32 and BF16 artifacts cannot alias weights or layouts or carry an ignored attached adapter', () => {
  for (const key of ['layoutDigest', 'weightsDigest'] as const) {
    const value = fixture(); Object.assign(value.plan.serving, { [key]: value.plan.master[key] }); reseal(value.plan);
    assertReport(value, 'REJECTED', 'SLEEP_PRECISION_ARTIFACT_ALIAS');
  }
  const value = fixture(true); Object.assign(value.version.target, { adapterDigest: value.adapter.digest });
  Object.assign(value.plan, { versionDigest: trainingArtifactVersionDigest(value.version.target) }); reseal(value.plan);
  assertReport(value, 'REJECTED', 'SLEEP_PRECISION_ATTACHED_ADAPTER');
});

test('task and rule changes cannot reuse an old plan or disclosure', () => {
  for (const key of ['taskId', 'instanceId', 'taskDigest', 'rulesDigest'] as const) {
    const value = fixture(); Object.assign(value.plan.task, { [key]: digestOf('wrong sleep task') }); reseal(value.plan);
    assertReport(value, 'REJECTED', 'SLEEP_PRECISION_TASK_MISMATCH');
  }
  const value = fixture(); value.task.samples[0]!.text = 'SYNTHETIC replacement dream';
  assertReport(value, 'REJECTED', 'SLEEP_TASK_DIGEST_MISMATCH');
  const other = fixture(); other.disclosure.notice = 'SYNTHETIC absent disclosure';
  assertReport(other, 'REJECTED', 'INVALID_PRECISION_REQUEST');
});

test('ancestor and serving layout revocations reject, while unknown revocations or incomplete ancestry remain unconfirmed', () => {
  for (const component of [{ kind: 'ADAPTER' as const, digest: fixture().adapter.digest }, { kind: 'SNAPSHOT' as const, digest: fixture().root.digest }]) {
    const value = fixture(); Object.assign(value.version, { revocations: [component] });
    assert.equal(assertReport(value, 'REJECTED', 'VERSION_REJECTED').versionInspection?.code, 'COMPONENT_REVOKED');
  }
  const serving = fixture(); Object.assign(serving.version, { revocations: [{ kind: 'LAYOUT', digest: serving.plan.serving.layoutDigest }] });
  assertReport(serving, 'REJECTED', 'SLEEP_PRECISION_SERVING_LAYOUT_REVOKED');
  const unknown = fixture(); Object.assign(unknown.version, { revocations: null });
  assert.equal(assertReport(unknown, 'UNCONFIRMED', 'VERSION_UNCONFIRMED').versionInspection?.code, 'REVOCATIONS_UNCONFIRMED');
  const missing = fixture(); Object.assign(missing.version, { adapters: [] });
  assert.equal(assertReport(missing, 'UNCONFIRMED', 'VERSION_UNCONFIRMED').versionInspection?.code, 'LINEAGE_INCOMPLETE');
  Object.assign(missing.plan.serving, { sourceWeightsDigest: digestOf('known wrong even though lineage missing') }); reseal(missing.plan);
  assertReport(missing, 'REJECTED', 'SLEEP_PRECISION_SERVING_SOURCE_MISMATCH');
});

test('initialization source layout withdrawal rejects even when its target snapshot is absent', () => {
  for (const omitTarget of [false, true]) {
    const value = fixture(true);
    assert.equal(value.plan.master.source.kind, 'FROZEN_BASE_INITIALIZATION');
    if (value.plan.master.source.kind !== 'FROZEN_BASE_INITIALIZATION') throw new Error('fixture source');
    Object.assign(value.version, { revocations: [{ kind: 'LAYOUT', digest: value.plan.master.source.layoutDigest }] });
    if (omitTarget) Object.assign(value.version, { snapshots: [value.next] });
    assertReport(value, 'REJECTED', 'SLEEP_PRECISION_SOURCE_REVOKED');
  }
});

test('missing target cannot mask independent source contradictions or known source revocation', () => {
  for (const changed of ['baseDigest', 'layoutDigest'] as const) {
    const value = fixture(true);
    Object.assign(value.version, { snapshots: [value.next] });
    Object.assign(value.plan.master.source, { [changed]: changed === 'baseDigest' ? digestOf('foreign base') : value.plan.master.layoutDigest });
    rebindMaster(value.plan);
    assertReport(value, 'REJECTED', 'SLEEP_PRECISION_INITIAL_SOURCE_MISMATCH');
  }
  for (const field of ['weightsDigest', 'adapterWeightsDigest'] as const) {
    const value = fixture(); Object.assign(value.version, { snapshots: [value.root] });
    Object.assign(value.plan.master.source, { [field]: digestOf('known wrong source weights') }); rebindMaster(value.plan);
    assertReport(value, 'REJECTED', 'SLEEP_PRECISION_ABSORPTION_WEIGHTS_MISMATCH');
  }
  for (const component of [{ kind: 'SNAPSHOT' as const, digest: fixture().root.digest }, { kind: 'ADAPTER' as const, digest: fixture().adapter.digest }]) {
    const value = fixture(); Object.assign(value.version, { snapshots: [value.root], revocations: [component] });
    assertReport(value, 'REJECTED', 'SLEEP_PRECISION_SOURCE_REVOKED');
  }
});

test('closed raw boundary and data-only copying reject duplicate keys, excess input, proxies and nonexecuted getters', () => {
  const value = fixture(), raw = JSON.stringify(value.plan), task = JSON.stringify(value.task), disclosure = JSON.stringify(value.disclosure);
  for (const bad of [raw.replace('"version":1', '"version":1,"version":1'), raw.replace('"version":1', '"version":1,"accepted":true'), ' '.repeat(262145)])
    assert.equal(inspectSleepPrecisionPlan(bad, task, disclosure, value.version).review, 'REJECTED');
  let invoked = 0;
  const getter = { ...value.version };
  Object.defineProperty(getter, 'target', { enumerable: true, get() { invoked++; return value.version.target; } });
  const proxy = new Proxy(value.version, { ownKeys() { invoked++; return []; } });
  for (const bad of [getter, proxy]) assert.equal(inspectSleepPrecisionPlan(raw, task, disclosure, bad).review, 'REJECTED');
  assert.equal(invoked, 0);
  const masterProxy = new Proxy(value.plan.master, { ownKeys() { invoked++; return []; } });
  assert.throws(() => sleepPrecisionMasterDigest(masterProxy)); assert.equal(invoked, 0);
});
