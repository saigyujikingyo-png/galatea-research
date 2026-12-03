import assert from 'node:assert/strict';
import { test } from 'node:test';
import { randomUUID } from 'node:crypto';
import { mkdirSync, readFileSync, realpathSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { isAbsolute, join, relative } from 'node:path';
import { fileURLToPath } from 'node:url';
import { fp32ToBf16Bits, bf16BitsToFloat32, fp32Bytes, rawTensorSha256, TOY_CONFIGURATION_DIGEST,
  TOY_MODULE_SET_DIGEST, TOY_MASTER_LAYOUT_DIGEST, TOY_SERVING_LAYOUT_DIGEST, TOY_TENSOR_SPECS,
  createToyPrecisionState, inspectToyPrecisionState, deriveToyDelta, inspectToyDelta, absorbToyDelta,
  verifyToyPrecisionTensorBytes, toyPrecisionFaultMatrix, expectedToyFaultCodes, compareToyAccumulation,
  toyProbeNll, measureToyUnvalidatedCycle } from '../src/sleep-precision-numeric.ts';
import type { ToyPrecisionBinding, ToyPrecisionDelta } from '../src/sleep-precision-numeric.ts';
import { runSleepPrecisionCycleCheck, runToyPrecisionProtocol, runToyPrecisionFaultMatrix,
  sleepPrecisionCapacity } from '../scripts/sleep-precision-cycle-check.ts';

const digest = (name: string) => rawTensorSha256(Buffer.from(name));
function binding(delta: ToyPrecisionDelta): ToyPrecisionBinding {
  return Object.freeze({ baseDigest: digest('toy-base'), parentSnapshotDigest: digest('toy-parent'),
    parentCheckpointDigest: digest('toy-cut'), jobId: 'synthetic-test-job', adapterDigest: digest('synthetic-adapter'),
    adapterWeightsDigest: inspectToyDelta(delta).weightsDigest, moduleSetDigest: TOY_MODULE_SET_DIGEST,
    masterLayoutDigest: TOY_MASTER_LAYOUT_DIGEST, servingLayoutDigest: TOY_SERVING_LAYOUT_DIGEST,
    masterRole: 'FP32_MASTER', servingRole: 'BF16_SERVING' });
}
function externalDirectory(): string {
  const configured = process.env.SLEEP_PRECISION_TEST_ROOT;
  if (configured !== undefined) assert.ok(isAbsolute(configured), 'SLEEP_PRECISION_TEST_ROOT must be absolute when provided.');
  const root = realpathSync(configured ?? tmpdir());
  const path = join(root, 'sleep-precision-test-' + randomUUID());
  const rel = relative(realpathSync(fileURLToPath(new URL('..', import.meta.url))), path);
  assert.ok(rel !== '' && (rel.startsWith('..' + (process.platform === 'win32' ? '\\' : '/')) || isAbsolute(rel)), 'Test outputs must be outside the source tree.');
  mkdirSync(path); return path;
}

test('RNE goldens use independent bit constants, including signed zeros, ties and subnormals', () => {
  for (const [value, expected] of [
    [0, 0x0000], [-0, 0x8000], [1, 0x3f80], [-1, 0xbf80],
    [1 + 2 ** -8, 0x3f80], [1 + 3 * 2 ** -8, 0x3f82],
    [-1 - 2 ** -8, 0xbf80], [-1 - 3 * 2 ** -8, 0xbf82],
    [2 ** -134 - 2 ** -149, 0x0000], [2 ** -134, 0x0000], [2 ** -134 + 2 ** -149, 0x0001],
    [3 * 2 ** -134, 0x0002], [-(2 ** -134), 0x8000], [-(2 ** -134 + 2 ** -149), 0x8001],
    [(2 - 2 ** -7) * 2 ** 127, 0x7f7f],
  ]) assert.equal(fp32ToBf16Bits(value!), expected);
  assert.ok(Object.is(bf16BitsToFloat32(0x8000), -0));
  assert.equal(bf16BitsToFloat32(0x0001), 2 ** -133);
  const maxBytes = new ArrayBuffer(4), view = new DataView(maxBytes); view.setUint32(0, 0x7f7fffff, true);
  assert.throws(() => fp32ToBf16Bits(view.getFloat32(0, true)), /SP_NONFINITE_BF16/);
  for (const value of [NaN, Infinity, -Infinity]) assert.throws(() => fp32ToBf16Bits(value));
});

test('raw digests retain -0 and NaN payload identity instead of JSON numerical equivalence', () => {
  assert.notEqual(rawTensorSha256(fp32Bytes([0])), rawTensorSha256(fp32Bytes([-0])));
  const first = new Uint8Array(4), second = new Uint8Array(4);
  new DataView(first.buffer).setUint32(0, 0x7fc00001, true); new DataView(second.buffer).setUint32(0, 0x7fc00002, true);
  assert.notEqual(rawTensorSha256(first), rawTensorSha256(second));
  const state = createToyPrecisionState(), observed = inspectToyPrecisionState(state), tensors = [...observed.tensors];
  new DataView(tensors[0]!.bytes.buffer).setUint32(0, 0x7fc00001, true);
  assert.throws(() => verifyToyPrecisionTensorBytes(tensors, observed.manifest), /SP_RAW_DIGEST/);
});

test('adapter derivation does real gradient work but publishes no master, optimizer, RNG or cursor', () => {
  const parent = createToyPrecisionState(), before = inspectToyPrecisionState(parent), delta = deriveToyDelta(parent);
  const d = inspectToyDelta(delta); assert.equal(d.recipe, 'GRADIENT');
  assert.equal(inspectToyPrecisionState(parent).stateDigest, before.stateDigest);
  assert.notEqual(d.weightsDigest, rawTensorSha256(fp32Bytes(Array<number>(6).fill(0))));
  const b = binding(delta), result = absorbToyDelta(parent, delta, b, b);
  assert.equal(result.accepted, true); assert.equal(result.detected, 0);
  const after = inspectToyPrecisionState(result.state), view = new DataView(d.bytes.buffer, d.bytes.byteOffset, d.bytes.byteLength);
  assert.deepEqual(after.master, before.master.map((v, i) => Math.fround(v + view.getFloat32(i * 4, true))));
  assert.notDeepEqual(after.optimizer, before.optimizer); assert.equal(after.cut, before.cut + 1);
  assert.notEqual(after.rngDigest, before.rngDigest); assert.notEqual(after.dataPositionDigest, before.dataPositionDigest);
  assert.equal(result.candidateManifest?.digest, result.replicaManifest?.digest);
  assert.ok(toyProbeNll(after.master) < toyProbeNll(before.master));
  assert.equal(inspectToyPrecisionState(parent).stateDigest, before.stateDigest);
  assert.ok(result.timings.replicaMs > 0 && result.timings.selectedValidationMs >= result.timings.replicaMs);
});

test('detached copies cannot modify retained state and every role has separate backing storage', () => {
  const state = createToyPrecisionState(), data = inspectToyPrecisionState(state);
  assert.equal(new Set(data.tensors.map(t => t.bytes.buffer)).size, data.tensors.length);
  data.tensors[0]!.bytes.fill(0);
  const again = inspectToyPrecisionState(state); assert.equal(again.stateDigest, data.stateDigest);
  assert.notDeepEqual(again.tensors[0]!.bytes, data.tensors[0]!.bytes);
  const malformed = [...again.tensors]; malformed[0] = { ...malformed[0]!, role: 'BF16_SERVING' };
  assert.throws(() => verifyToyPrecisionTensorBytes(malformed, again.manifest), /SP_LAYOUT/);
  assert.throws(() => verifyToyPrecisionTensorBytes(again.tensors.slice(1), again.manifest), /SP_MODULE_SET/);
});

test('current parent, checkpoint, job, adapter, role, layout and exact module identities are enforced', () => {
  const parent = createToyPrecisionState(), delta = deriveToyDelta(parent), b = binding(delta);
  for (const field of Object.keys(b) as (keyof ToyPrecisionBinding)[]) {
    const actual = { ...b, [field]: 'different' } as ToyPrecisionBinding;
    const result = absorbToyDelta(parent, delta, b, actual);
    assert.equal(result.accepted, false); assert.equal(result.code, 'SP_CURRENT_BINDING');
    assert.equal(result.restorationMatchesParent, true);
  }
  const other = createToyPrecisionState(), result = absorbToyDelta(other, delta, b, b);
  assert.equal(result.code, 'SP_PARENT_CHANGED'); assert.equal(result.accepted, false);
  const next = absorbToyDelta(parent, delta, b, b);
  assert.equal(absorbToyDelta(next.state, delta, b, b).code, 'SP_PARENT_CHANGED');
});

test('three-night closed-form control distinguishes retained master updates from unchanged serving', () => {
  const rows = compareToyAccumulation(Array<number>(6).fill(1), Array.from({ length: 3 }, () => Array<number>(6).fill(2 ** -9)));
  assert.deepEqual(rows.map(r => r.master[0]), [1 + 1 / 512, 1 + 2 / 512, 1 + 3 / 512]);
  assert.deepEqual(rows.map(r => r.serving[0]), [1, 1, 1 + 1 / 128]);
  assert.deepEqual(rows.map(r => r.directBf16[0]), [1, 1, 1]);
  assert.deepEqual(rows.map(r => r.masterSwallowed), [0, 0, 0]);
  assert.deepEqual(rows.map(r => r.directBf16Swallowed), [6, 6, 6]);
  assert.deepEqual(rows.map(r => r.servingUnchanged), [6, 6, 0]);
  const zero = compareToyAccumulation(Array<number>(6).fill(1), [Array<number>(6).fill(0), Array<number>(6).fill(0)]);
  assert.equal(zero[0]!.nonzero, 0); assert.equal(zero[0]!.masterSwallowed, 0);
});

test('all predefined single-bit, nonfinite and binding faults use expected detectors and restore the full cut', () => {
  const matrix = toyPrecisionFaultMatrix(); assert.equal(matrix.length, 1781);
  assert.equal(new Set(matrix.map(f => f.id)).size, matrix.length);
  for (const spec of TOY_TENSOR_SPECS) for (const phase of ['BEFORE_SEAL', 'AFTER_SEAL']) {
    const count = spec.shape.reduce((n, x) => n * x, 1) * (spec.dtype === 'BF16' ? 16 : 32);
    assert.equal(matrix.filter(f => f.kind === 'BIT' && f.tensorId === spec.id && f.phase === phase).length, count);
  }
  const report = runToyPrecisionFaultMatrix();
  assert.equal(report.cases, 1781); assert.equal(report.detected, report.cases); assert.equal(report.recovered, report.cases);
  assert.equal(report.allPrederegisteredCasesDetectedAndRestored, true);
  for (const [index, record] of report.records.entries()) {
    assert.ok(expectedToyFaultCodes(matrix[index]!).includes(record.code)); assert.notEqual(record.code, 'SP_INTERNAL');
    assert.equal(record.restorationMatchesParent, true); assert.equal(record.accepted, false);
  }
  assert.equal(report.commonModeErrors, 'NOT_COVERED');
});

test('unvalidated timing control cannot supply a publishable state or checkpoint', () => {
  const state = createToyPrecisionState(), before = inspectToyPrecisionState(state).stateDigest;
  const baseline = measureToyUnvalidatedCycle(state);
  assert.deepEqual(Object.keys(baseline).sort(), ['bytesProduced', 'wallMs']);
  assert.ok(baseline.bytesProduced > 0 && baseline.wallMs > 0);
  assert.equal(inspectToyPrecisionState(state).stateDigest, before);
});

test('20-cycle preflight covers events, attempts, decoded bytes and identity-encoded archive bytes', () => {
  assert.deepEqual(sleepPrecisionCapacity(), { cycles: 20, attempts: 40, events: 200,
    decodedBytesUpperBound: 3276800, archiveBytesUpperBound: 3310528, fits: true, codec: 'identity' });
  assert.throws(() => sleepPrecisionCapacity(21), /CYCLE_BOUND/);
  assert.match(TOY_CONFIGURATION_DIGEST, /^[a-f0-9]{64}$/);
});

test('actual original-owner ADAPTER to SNAPSHOT exports, 20 clean cycles, failed once and UNKNOWN stay separate', async () => {
  const directory = externalDirectory(), output = join(directory, 'run');
  const report = await runSleepPrecisionCycleCheck(output);
  assert.equal(report.clean.events, 200); assert.equal(report.clean.stats.submits, 40); assert.equal(report.clean.stats.checkpointCalls, 40);
  assert.equal(report.clean.publications, 20); assert.equal(report.clean.falseAlertsObserved, 0);
  assert.equal(report.clean.gradientAccumulation?.length, 3);
  assert.equal(report.clean.activation, 'NOT_PERFORMED'); assert.equal(report.clean.realModelLoaded, false);
  assert.equal(report.protocolFault.events, 8); assert.equal(report.protocolFault.stats.submits, 2);
  assert.equal(report.protocolFault.publications, 0); assert.equal(report.protocolFault.detections, 1);
  assert.equal(report.unknown.events, 8); assert.equal(report.unknown.stats.submits, 2); assert.equal(report.unknown.publications, 0);
  assert.equal(report.unknown.stats.checkpointCalls, 1);
  assert.equal(JSON.parse(readFileSync(join(output, 'report.json'), 'utf8')).clean.events, 200);
  assert.equal(JSON.parse(readFileSync(join(output, 'preregistration.json'), 'utf8')).faultMatrix.length, 1781);
  await assert.rejects(runSleepPrecisionCycleCheck(output), /EEXIST/); // Failed evidence is never replaced.
});

test('a pre-seal optimizer fault also fails the original absorption attempt without publishing staged optimizer', async () => {
  const directory = externalDirectory();
  const result = await runToyPrecisionProtocol(join(directory, 'journal'), { cycles: 1,
    fault: { id: 'pre-seal-optimizer', phase: 'BEFORE_SEAL', kind: 'BIT', tensorId: 'OPTIMIZER/0', element: 0, bit: 0 } });
  assert.equal(result.publications, 0); assert.equal(result.final.cut, 0);
  assert.equal(result.detections, 1); assert.equal(result.restorations, 1); assert.equal(result.events, 8);
});
