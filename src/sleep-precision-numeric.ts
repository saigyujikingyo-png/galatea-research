import { createHash } from 'node:crypto';
import { performance } from 'node:perf_hooks';

/** CPU synthetic arithmetic only. Forward/exp/log use JS number. Stored weights,
 * momentum, delta and every master addition are rounded explicitly to FP32.
 * BF16 serving is a representation, not a claim of native BF16 execution. */
export const TOY_PRECISION_CONFIG = Object.freeze({ version: 1, parameters: 6,
  learningRate: 1 / 128, momentum: 0.5, seed: 1729, cleanCycles: 20,
  rounding: 'RNE', forward: 'JS_NUMBER', masterAddition: 'EXPLICIT_FP32', sampleOrder: 'LCG32_ROTATION',
  scope: 'SYNTHETIC_SMALL_NETWORK', activation: 'NOT_PERFORMED' } as const);
export class SleepPrecisionNumericError extends Error {
  readonly code: string;
  constructor(code: string) { super(code); this.name = 'SleepPrecisionNumericError'; this.code = code; }
}
const fail = (code: string): never => { throw new SleepPrecisionNumericError(code); };
export const rawTensorSha256 = (bytes: Uint8Array): string => createHash('sha256').update(bytes).digest('hex');
const hash = (value: unknown): string => rawTensorSha256(Buffer.from(JSON.stringify(value)));
export const TOY_CONFIGURATION_DIGEST = hash(TOY_PRECISION_CONFIG);
export type ToyDtype = 'FP32' | 'BF16' | 'UINT32';
export type ToyTensorRole = 'FP32_MASTER' | 'BF16_SERVING' | 'STAGING' | 'OPTIMIZER' | 'RNG' | 'CURSOR';
type Spec = Readonly<{ id: string; module: string; role: ToyTensorRole; dtype: ToyDtype; shape: readonly number[] }>;
export type ToyTensor = Spec & Readonly<{ bytes: Uint8Array }>;
export type ToyTensorEntry = Spec & Readonly<{ byteLength: number; sha256: string }>;
export type ToyTensorManifest = Readonly<{ cut: number; entries: readonly ToyTensorEntry[]; digest: string }>;
const modules = Object.freeze(['toy.classifier.weight', 'toy.classifier.bias']);
export const TOY_MODULE_SET_DIGEST = hash(modules);
const specs: readonly Spec[] = Object.freeze([
  ...(['FP32_MASTER', 'BF16_SERVING'] as const).flatMap(role => modules.map((module, i) => ({
    id: `${role}/${i}`, module, role, dtype: role === 'FP32_MASTER' ? 'FP32' as const : 'BF16' as const,
    shape: Object.freeze(i === 0 ? [3, 1] : [3]),
  }))),
  ...(['master', 'serving'] as const).flatMap(part => modules.map((module, i) => ({
    id: `STAGING/${part}/${i}`, module, role: 'STAGING' as const,
    dtype: part === 'master' ? 'FP32' as const : 'BF16' as const, shape: Object.freeze(i === 0 ? [3, 1] : [3]),
  }))),
  ...modules.map((module, i) => ({ id: `OPTIMIZER/${i}`, module, role: 'OPTIMIZER' as const,
    dtype: 'FP32' as const, shape: Object.freeze(i === 0 ? [3, 1] : [3]) })),
  { id: 'OPTIMIZER/step', module: 'optimizer.step', role: 'OPTIMIZER' as const, dtype: 'UINT32' as const, shape: Object.freeze([1]) },
  { id: 'RNG/state', module: 'rng.state', role: 'RNG' as const, dtype: 'UINT32' as const, shape: Object.freeze([1]) },
  { id: 'CURSOR/position', module: 'data.position', role: 'CURSOR' as const, dtype: 'UINT32' as const, shape: Object.freeze([1]) },
].map(value => Object.freeze(value)));
const elements = (spec: Spec): number => spec.shape.reduce((n, x) => n * x, 1);
const width = (dtype: ToyDtype): number => dtype === 'BF16' ? 2 : 4;
const layout = (role: ToyTensorRole): string => hash(specs.filter(s => s.role === role).map(s => ({ ...s, endian: 'LE' })));
export const TOY_MASTER_LAYOUT_DIGEST = layout('FP32_MASTER');
export const TOY_SERVING_LAYOUT_DIGEST = layout('BF16_SERVING');
export const TOY_TENSOR_SPECS = specs;
const finiteF32 = (value: number): number => {
  const rounded = Math.fround(value);
  if (!Number.isFinite(rounded)) fail('SP_NONFINITE_FP32');
  return rounded;
};
const addFp32 = (left: number, right: number): number => finiteF32(finiteF32(left) + finiteF32(right));
export function fp32ToBf16Bits(value: number): number {
  const view = new DataView(new ArrayBuffer(4));
  view.setFloat32(0, finiteF32(value), true);
  const bits = view.getUint32(0, true);
  const rounded = ((bits + 0x7fff + ((bits >>> 16) & 1)) >>> 16) & 0xffff;
  if ((rounded & 0x7f80) === 0x7f80) fail('SP_NONFINITE_BF16');
  return rounded;
}
export function bf16BitsToFloat32(bits: number): number {
  if (!Number.isInteger(bits) || bits < 0 || bits > 0xffff) fail('SP_BF16_BITS');
  const view = new DataView(new ArrayBuffer(4)); view.setUint32(0, bits << 16, true);
  const value = view.getFloat32(0, true);
  if (!Number.isFinite(value)) fail('SP_NONFINITE_BF16');
  return value;
}
export function fp32Bytes(values: readonly number[]): Uint8Array {
  const bytes = new Uint8Array(values.length * 4), view = new DataView(bytes.buffer);
  values.forEach((v, i) => view.setFloat32(i * 4, finiteF32(v), true)); return bytes;
}
const bf16Bytes = (values: readonly number[]): Uint8Array => {
  const bytes = new Uint8Array(values.length * 2), view = new DataView(bytes.buffer);
  values.forEach((v, i) => view.setUint16(i * 2, fp32ToBf16Bits(v), true)); return bytes;
};
const uint32Bytes = (value: number): Uint8Array => {
  if (!Number.isInteger(value) || value < 0 || value > 0xffff_ffff) fail('SP_COUNTER');
  const bytes = new Uint8Array(4); new DataView(bytes.buffer).setUint32(0, value, true); return bytes;
};
const decode = (tensor: ToyTensor): number[] => {
  const view = new DataView(tensor.bytes.buffer, tensor.bytes.byteOffset, tensor.bytes.byteLength);
  return Array.from({ length: elements(tensor) }, (_, i) => {
    const value = tensor.dtype === 'BF16' ? bf16BitsToFloat32(view.getUint16(i * 2, true))
      : tensor.dtype === 'FP32' ? view.getFloat32(i * 4, true) : view.getUint32(i * 4, true);
    if (!Number.isFinite(value)) fail('SP_NONFINITE_TENSOR'); return value;
  });
};
const copyTensors = (tensors: readonly ToyTensor[]): ToyTensor[] => tensors.map(t => ({ ...t, shape: [...t.shape], bytes: t.bytes.slice() }));
const tensorAt = (tensors: readonly ToyTensor[], id: string): ToyTensor => tensors.find(t => t.id === id) ?? fail('SP_TENSOR_MISSING');
function seal(tensors: readonly ToyTensor[], cut: number): ToyTensorManifest {
  const entries = tensors.map(t => Object.freeze({ id: t.id, module: t.module, role: t.role, dtype: t.dtype,
    shape: Object.freeze([...t.shape]), byteLength: t.bytes.byteLength, sha256: rawTensorSha256(t.bytes) }));
  return Object.freeze({ cut, entries: Object.freeze(entries), digest: hash({ cut, entries }) });
}
/** Hash ALL bytes before decoding any floating point value, including -0/NaN payloads. */
function verify(tensors: readonly ToyTensor[], expected: ToyTensorManifest): void {
  if (tensors.length !== specs.length || expected.entries.length !== specs.length) fail('SP_MODULE_SET');
  for (let i = 0; i < specs.length; i++) {
    const t = tensors[i]!, spec = specs[i]!, entry = expected.entries[i]!;
    if (JSON.stringify({ id: t.id, module: t.module, role: t.role, dtype: t.dtype, shape: t.shape }) !== JSON.stringify(spec)
      || t.bytes.byteLength !== elements(spec) * width(spec.dtype)) fail('SP_LAYOUT');
    if (rawTensorSha256(t.bytes) !== entry.sha256) fail('SP_RAW_DIGEST');
  }
  if (seal(tensors, expected.cut).digest !== expected.digest) fail('SP_MANIFEST_DIGEST');
  for (const t of tensors) decode(t);
  const step = decode(tensorAt(tensors, 'OPTIMIZER/step'))[0]!;
  if (step !== expected.cut || decode(tensorAt(tensors, 'CURSOR/position'))[0] !== step * 6) fail('SP_COMMON_CUT');
  for (const [role, stage] of [['FP32_MASTER', 'master'], ['BF16_SERVING', 'serving']] as const)
    for (let i = 0; i < 2; i++) if (rawTensorSha256(tensorAt(tensors, `${role}/${i}`).bytes)
      !== rawTensorSha256(tensorAt(tensors, `STAGING/${stage}/${i}`).bytes)) fail('SP_STAGING');
  for (let i = 0; i < 2; i++) if (rawTensorSha256(bf16Bytes(decode(tensorAt(tensors, `FP32_MASTER/${i}`))))
    !== rawTensorSha256(tensorAt(tensors, `BF16_SERVING/${i}`).bytes)) fail('SP_SERVING_DERIVATION');
}
export function verifyToyPrecisionTensorBytes(tensors: readonly ToyTensor[], expected: ToyTensorManifest): void {
  verify(tensors, expected);
}
type StateRecord = { tensors: ToyTensor[]; manifest: ToyTensorManifest };
declare const stateBrand: unique symbol;
declare const deltaBrand: unique symbol;
export type ToyPrecisionState = Readonly<{ [stateBrand]: true }>;
export type ToyPrecisionDelta = Readonly<{ [deltaBrand]: true }>;
const states = new WeakMap<ToyPrecisionState, StateRecord>();
type Recipe = { kind: 'GRADIENT' } | { kind: 'FIXED'; values: readonly number[] };
type DeltaRecord = { parent: ToyPrecisionState; values: Uint8Array; velocity: Uint8Array;
  step: number; rng: number; cursor: number; recipe: Recipe; computeMs: number; digest: string };
const deltas = new WeakMap<ToyPrecisionDelta, DeltaRecord>();
const stateRecord = (state: ToyPrecisionState): StateRecord => states.get(state) ?? fail('SP_STATE_OWNER');
function stateFrom(tensors: readonly ToyTensor[], cut: number): ToyPrecisionState {
  const owned = copyTensors(tensors), manifest = seal(owned, cut); verify(owned, manifest);
  const handle = Object.freeze(Object.create(null)) as ToyPrecisionState;
  states.set(handle, { tensors: owned, manifest }); return handle;
}
function tensorsFor(master: readonly number[], velocity: readonly number[], step: number, rng: number): ToyTensor[] {
  if (master.length !== 6 || velocity.length !== 6) fail('SP_SHAPE');
  return specs.map(spec => {
    const parameter = spec.id.endsWith('/0') ? master.slice(0, 3) : master.slice(3);
    let bytes: Uint8Array;
    if (spec.role === 'RNG') bytes = uint32Bytes(rng);
    else if (spec.role === 'CURSOR') bytes = uint32Bytes(step * 6);
    else if (spec.id === 'OPTIMIZER/step') bytes = uint32Bytes(step);
    else if (spec.role === 'OPTIMIZER') bytes = fp32Bytes(spec.id.endsWith('/0') ? velocity.slice(0, 3) : velocity.slice(3));
    else bytes = spec.dtype === 'BF16' ? bf16Bytes(parameter) : fp32Bytes(parameter);
    return { ...spec, bytes };
  });
}
export function createToyPrecisionState(master: readonly number[] = [0.125, -0.25, 0.375, 0, 0.125, -0.125]): ToyPrecisionState {
  return stateFrom(tensorsFor(master, Array<number>(6).fill(0), 0, TOY_PRECISION_CONFIG.seed), 0);
}
export function inspectToyPrecisionState(state: ToyPrecisionState) {
  const record = stateRecord(state); verify(record.tensors, record.manifest);
  const values = (role: string) => [0, 1].flatMap(i => decode(tensorAt(record.tensors, `${role}/${i}`)));
  const groupDigest = (role: ToyTensorRole) => hash(record.manifest.entries.filter(t => t.role === role));
  return Object.freeze({ cut: record.manifest.cut, stateDigest: record.manifest.digest,
    master: Object.freeze(values('FP32_MASTER')), serving: Object.freeze(values('BF16_SERVING')),
    optimizer: Object.freeze(values('OPTIMIZER')), masterWeightsDigest: groupDigest('FP32_MASTER'),
    servingWeightsDigest: groupDigest('BF16_SERVING'), optimizerDigest: groupDigest('OPTIMIZER'),
    rngDigest: groupDigest('RNG'), dataPositionDigest: groupDigest('CURSOR'), manifest: record.manifest,
    tensors: Object.freeze(copyTensors(record.tensors)) });
}
const batch = Object.freeze([[-1, 0], [-0.75, 0], [0, 1], [0.125, 1], [0.75, 2], [1, 2]] as const);
export const TOY_DATASET_DIGEST = hash(batch);
function probabilities(weights: readonly number[], x: number): number[] {
  const logits = [0, 1, 2].map(k => weights[k]! * x + weights[k + 3]!);
  const max = Math.max(...logits), exp = logits.map(v => Math.exp(v - max)), total = exp.reduce((a, b) => a + b, 0);
  return exp.map(v => v / total);
}
export function toyProbeNll(weights: readonly number[]): number {
  if (weights.length !== 6 || weights.some(v => !Number.isFinite(v))) fail('SP_PROBE');
  const value = batch.reduce((sum, [x, gold]) => sum - Math.log(probabilities(weights, x)[gold]!), 0) / batch.length;
  if (!Number.isFinite(value)) fail('SP_PROBE'); return value;
}
function computeDelta(parent: ToyPrecisionState, recipe: Recipe): Omit<DeltaRecord, 'digest'> {
  const start = performance.now(), before = inspectToyPrecisionState(parent);
  return computeDeltaArithmetic(parent, recipe, { master: before.master, optimizer: before.optimizer,
    cut: before.cut, rng: decode(tensorAt(before.tensors, 'RNG/state'))[0]! }, start);
}
/** Shared arithmetic; caller supplies decoded inputs. No checkpoint hashes or probes. */
function computeDeltaArithmetic(parent: ToyPrecisionState, recipe: Recipe,
  before: Readonly<{ master: readonly number[]; optimizer: readonly number[]; cut: number; rng: number }>,
  start: number): Omit<DeltaRecord, 'digest'> {
  const gradient = Array<number>(6).fill(0);
  let nextRng = before.rng;
  // One deterministic RNG advancement chooses the rotation of the frozen batch.
  nextRng = (Math.imul(nextRng, 1664525) + 1013904223) >>> 0;
  for (let position = 0; position < batch.length; position++) {
    const [x, gold] = batch[(position + nextRng % batch.length) % batch.length]!;
    const p = probabilities(before.master, x);
    for (let k = 0; k < 3; k++) {
      const g = p[k]! - Number(k === gold);
      gradient[k] = gradient[k]! + g * x; gradient[k + 3] = gradient[k + 3]! + g;
    }
  }
  const velocity = before.optimizer.map((v, i) => finiteF32(finiteF32(TOY_PRECISION_CONFIG.momentum * v)
    + finiteF32(gradient[i]! / batch.length)));
  const values = recipe.kind === 'FIXED' ? [...recipe.values]
    : velocity.map(v => finiteF32(-TOY_PRECISION_CONFIG.learningRate * v));
  if (values.length !== 6) fail('SP_SHAPE');
  return { parent, values: fp32Bytes(values), velocity: fp32Bytes(velocity), step: before.cut + 1,
    rng: nextRng, cursor: (before.cut + 1) * 6, recipe, computeMs: performance.now() - start };
}
/** First phase only: parent master AND optimizer remain untouched. */
export function deriveToyDelta(parent: ToyPrecisionState, fixedDelta?: readonly number[]): ToyPrecisionDelta {
  const recipe: Recipe = fixedDelta === undefined ? { kind: 'GRADIENT' } : { kind: 'FIXED', values: Object.freeze([...fixedDelta]) };
  const value = computeDelta(parent, recipe), digest = rawTensorSha256(value.values);
  const handle = Object.freeze(Object.create(null)) as ToyPrecisionDelta;
  deltas.set(handle, { ...value, digest }); return handle;
}
const deltaRecord = (delta: ToyPrecisionDelta): DeltaRecord => deltas.get(delta) ?? fail('SP_DELTA_OWNER');
export function inspectToyDelta(delta: ToyPrecisionDelta) {
  const d = deltaRecord(delta);
  return Object.freeze({ weightsDigest: d.digest, bytes: d.values.slice(), optimizerBytes: d.velocity.slice(),
    optimizerDigest: hash([rawTensorSha256(d.velocity), rawTensorSha256(uint32Bytes(d.step))]), rngDigest: rawTensorSha256(uint32Bytes(d.rng)),
    dataPositionDigest: rawTensorSha256(uint32Bytes(d.cursor)), parentStateDigest: inspectToyPrecisionState(d.parent).stateDigest,
    primaryComputeMs: d.computeMs, recipe: d.recipe.kind });
}
export type ToyPrecisionBinding = Readonly<{
  baseDigest: string; parentSnapshotDigest: string; parentCheckpointDigest: string; jobId: string;
  adapterDigest: string; adapterWeightsDigest: string; moduleSetDigest: string;
  masterLayoutDigest: string; servingLayoutDigest: string; masterRole: 'FP32_MASTER'; servingRole: 'BF16_SERVING';
}>;
export type ToyPrecisionFault = Readonly<{
  id: string; phase: 'BEFORE_SEAL' | 'AFTER_SEAL'; kind: 'BIT'; tensorId: string; element: number; bit: number;
}> | Readonly<{
  id: string; phase: 'BEFORE_SEAL' | 'AFTER_SEAL'; kind: 'NONFINITE'; tensorId: string; value: 'NAN' | 'INF';
}> | Readonly<{ id: string; kind: 'LOSS_SPIKE' | 'HASH_MISMATCH' }>
  | Readonly<{ id: string; kind: 'BINDING'; field: keyof ToyPrecisionBinding }>;
export type ToyPrecisionTimings = { primaryComputeMs: number; replicaMs: number; castMs: number;
  hashReadbackMs: number; probeMs: number; commitMs: number; rollbackMs: number; wallMs: number;
  /** Partial buckets only; parent/binding checks also occur inside other stages. */
  selectedValidationMs: number };
function build(parent: ToyPrecisionState, delta: Omit<DeltaRecord, 'digest'>): ToyTensor[] {
  return buildArithmetic(inspectToyPrecisionState(parent).master, delta);
}
function buildArithmetic(master: readonly number[], delta: Omit<DeltaRecord, 'digest'>): ToyTensor[] {
  const deltaValues = decode({ ...specs[0]!, shape: [6], bytes: delta.values });
  const velocity = decode({ ...specs[0]!, shape: [6], bytes: delta.velocity });
  return tensorsFor(master.map((value, i) => addFp32(value, deltaValues[i]!)), velocity, delta.step, delta.rng);
}
function inject(tensors: ToyTensor[], fault: ToyPrecisionFault): void {
  if (fault.kind !== 'BIT' && fault.kind !== 'NONFINITE') return;
  const t = tensorAt(tensors, fault.tensorId), view = new DataView(t.bytes.buffer, t.bytes.byteOffset, t.bytes.byteLength);
  if (fault.kind === 'BIT') {
    if (!Number.isInteger(fault.element) || fault.element < 0 || fault.element >= elements(t)
      || !Number.isInteger(fault.bit) || fault.bit < 0 || fault.bit >= width(t.dtype) * 8) fail('SP_INJECTION');
    const offset = fault.element * width(t.dtype) + Math.floor(fault.bit / 8);
    t.bytes[offset] = t.bytes[offset]! ^ (1 << (fault.bit % 8));
  } else if (t.dtype === 'FP32') view.setUint32(0, fault.value === 'NAN' ? 0x7fc00001 : 0x7f800000, true);
  else if (t.dtype === 'BF16') view.setUint16(0, fault.value === 'NAN' ? 0x7fc1 : 0x7f80, true);
  else fail('SP_INJECTION');
}
function checkBinding(expected: ToyPrecisionBinding, actual: ToyPrecisionBinding, delta: DeltaRecord): void {
  if (JSON.stringify(expected) !== JSON.stringify(actual)) fail('SP_CURRENT_BINDING');
  if (expected.masterRole !== 'FP32_MASTER' || expected.servingRole !== 'BF16_SERVING'
    || expected.moduleSetDigest !== TOY_MODULE_SET_DIGEST || expected.masterLayoutDigest !== TOY_MASTER_LAYOUT_DIGEST
    || expected.servingLayoutDigest !== TOY_SERVING_LAYOUT_DIGEST || expected.adapterWeightsDigest !== delta.digest) fail('SP_CURRENT_BINDING');
}
/** Trusted fixture boundary: the caller freezes expected from the original job/version,
 * and supplies actual from its current owner. This pure calculation neither submits
 * a job nor activates a model. Original TrainAdapter remains the once authority. */
export function absorbToyDelta(parent: ToyPrecisionState, delta: ToyPrecisionDelta,
  expected: ToyPrecisionBinding, actual: ToyPrecisionBinding, fault?: ToyPrecisionFault) {
  const begin = performance.now(), d = deltaRecord(delta), saved = stateRecord(parent);
  const timings: ToyPrecisionTimings = { primaryComputeMs: d.computeMs, replicaMs: 0, castMs: 0,
    hashReadbackMs: 0, probeMs: 0, commitMs: 0, rollbackMs: 0, wallMs: 0, selectedValidationMs: 0 };
  let candidateManifest: ToyTensorManifest | null = null, replicaManifest: ToyTensorManifest | null = null;
  try {
    if (d.parent !== parent) fail('SP_PARENT_CHANGED');
    const current = { ...actual };
    if (fault?.kind === 'BINDING') Object.assign(current, { [fault.field]: 'injected-wrong-binding' });
    checkBinding(expected, current, d); verify(saved.tensors, saved.manifest);
    let start = performance.now(); const primary = build(parent, d); timings.castMs += performance.now() - start;
    if (fault && 'phase' in fault && fault.phase === 'BEFORE_SEAL') inject(primary, fault);
    start = performance.now(); candidateManifest = seal(primary, d.step); timings.hashReadbackMs += performance.now() - start;
    if (fault && 'phase' in fault && fault.phase === 'AFTER_SEAL') inject(primary, fault);
    if (fault?.kind === 'HASH_MISMATCH') primary[0]!.bytes[0] = primary[0]!.bytes[0]! ^ 1;
    {
      start = performance.now();
      const replica = build(parent, computeDelta(parent, d.recipe));
      replicaManifest = seal(replica, d.step); timings.replicaMs = performance.now() - start;
      start = performance.now();
      try {
        verify(primary, candidateManifest); verify(replica, replicaManifest);
        if (candidateManifest.digest !== replicaManifest.digest) fail('SP_REPLICA_MISMATCH');
      } finally { timings.hashReadbackMs += performance.now() - start; }
      start = performance.now();
      try {
        const parameters = [0, 1].flatMap(i => decode(tensorAt(primary, `BF16_SERVING/${i}`)));
        const reference = [0, 1].flatMap(i => decode(tensorAt(replica, `BF16_SERVING/${i}`)));
        const observed = toyProbeNll(parameters) + (fault?.kind === 'LOSS_SPIKE' ? 1 : 0);
        if (observed !== toyProbeNll(reference)) fail('SP_PROBE_MISMATCH');
      } finally { timings.probeMs += performance.now() - start; }
    }
    // The fixture caller checks its live version again before publishing this returned state.
    checkBinding(expected, actual, d);
    start = performance.now(); const state = stateFrom(primary, d.step); timings.commitMs = performance.now() - start;
    timings.wallMs = performance.now() - begin + d.computeMs;
    timings.selectedValidationMs = timings.replicaMs + timings.hashReadbackMs + timings.probeMs + timings.commitMs;
    return { accepted: true as const, state, detected: 0, recovered: 0, restorationMatchesParent: null,
      code: 'NUMERIC_CANDIDATE_READY', candidateManifest, replicaManifest, timings };
  } catch (error) {
    const start = performance.now();
    // Restore all tensors at the retained cut; never restore just serving weights.
    verify(saved.tensors, saved.manifest);
    const state = stateFrom(saved.tensors, saved.manifest.cut);
    const restored = stateRecord(state).manifest.digest === saved.manifest.digest;
    timings.rollbackMs = performance.now() - start; timings.wallMs = performance.now() - begin + d.computeMs;
    timings.selectedValidationMs = timings.replicaMs + timings.hashReadbackMs + timings.probeMs + timings.commitMs;
    const code = error instanceof SleepPrecisionNumericError ? error.code : 'SP_INTERNAL';
    const detection = ['SP_PARENT_CHANGED', 'SP_CURRENT_BINDING', 'SP_LAYOUT', 'SP_MODULE_SET', 'SP_RAW_DIGEST',
      'SP_MANIFEST_DIGEST', 'SP_COMMON_CUT', 'SP_STAGING', 'SP_SERVING_DERIVATION', 'SP_REPLICA_MISMATCH',
      'SP_PROBE_MISMATCH', 'SP_NONFINITE_FP32', 'SP_NONFINITE_BF16', 'SP_NONFINITE_TENSOR'].includes(code);
    return { accepted: false as const, state, detected: Number(detection), recovered: Number(restored), restorationMatchesParent: restored,
      code, candidateManifest, replicaManifest, timings };
  }
}
/** Timing control only. It returns no usable state, checkpoint, or publication capability.
 * Both arms include the same primary gradient, FP32 add, cast and output allocation.
 * This control trusts the already-owned input cut and omits all checkpoint-boundary
 * verification, hashes, replicas and probes. Shared arithmetic retains finite checks. */
export function measureToyUnvalidatedCycle(parent: ToyPrecisionState): Readonly<{ wallMs: number; bytesProduced: number }> {
  const start = performance.now(), saved = stateRecord(parent);
  const read = (role: string) => [0, 1].flatMap(i => decode(tensorAt(saved.tensors, `${role}/${i}`)));
  const input = { master: read('FP32_MASTER'), optimizer: read('OPTIMIZER'), cut: saved.manifest.cut,
    rng: decode(tensorAt(saved.tensors, 'RNG/state'))[0]! };
  const delta = computeDeltaArithmetic(parent, { kind: 'GRADIENT' }, input, start);
  const tensors = copyTensors(buildArithmetic(input.master, delta));
  return Object.freeze({ wallMs: performance.now() - start, bytesProduced: tensors.reduce((n, t) => n + t.bytes.length, 0) });
}
export function toyPrecisionFaultMatrix(): readonly ToyPrecisionFault[] {
  const faults: ToyPrecisionFault[] = [];
  for (const phase of ['BEFORE_SEAL', 'AFTER_SEAL'] as const) for (const t of specs)
    for (let element = 0; element < elements(t); element++) for (let bit = 0; bit < width(t.dtype) * 8; bit++)
      faults.push({ id: `${phase}:${t.id}:${element}:${bit}`, phase, kind: 'BIT', tensorId: t.id, element, bit });
  for (const phase of ['BEFORE_SEAL', 'AFTER_SEAL'] as const) for (const t of specs.filter(s => s.dtype !== 'UINT32'))
    for (const value of ['NAN', 'INF'] as const) faults.push({ id: `${phase}:${t.id}:${value}`, phase, kind: 'NONFINITE', tensorId: t.id, value });
  faults.push({ id: 'measurement-loss-spike', kind: 'LOSS_SPIKE' }, { id: 'hash-mismatch', kind: 'HASH_MISMATCH' });
  for (const field of ['baseDigest', 'parentSnapshotDigest', 'parentCheckpointDigest', 'jobId', 'adapterDigest', 'adapterWeightsDigest',
    'moduleSetDigest', 'masterLayoutDigest', 'servingLayoutDigest', 'masterRole', 'servingRole'] as const)
    faults.push({ id: `binding:${field}`, kind: 'BINDING', field });
  return Object.freeze(faults.map(fault => Object.freeze(fault)));
}
export function expectedToyFaultCodes(fault: ToyPrecisionFault): readonly string[] {
  if (fault.kind === 'BINDING') return ['SP_CURRENT_BINDING'];
  if (fault.kind === 'LOSS_SPIKE') return ['SP_PROBE_MISMATCH'];
  if (fault.kind === 'HASH_MISMATCH') return ['SP_RAW_DIGEST'];
  if (fault.kind !== 'BIT' && fault.kind !== 'NONFINITE') return fail('SP_INJECTION');
  if (fault.phase === 'AFTER_SEAL') return ['SP_RAW_DIGEST'];
  const spec = specs.find(s => s.id === fault.tensorId) ?? fail('SP_INJECTION');
  if (spec.dtype === 'UINT32') return [spec.role === 'RNG' ? 'SP_REPLICA_MISMATCH' : 'SP_COMMON_CUT'];
  const nonfinite = spec.dtype === 'BF16' ? 'SP_NONFINITE_BF16' : 'SP_NONFINITE_TENSOR';
  if (fault.kind === 'NONFINITE') return [nonfinite];
  return [nonfinite, spec.role === 'OPTIMIZER' ? 'SP_REPLICA_MISMATCH' : 'SP_STAGING'];
}
export function compareToyAccumulation(initial: readonly number[], nightlyDeltas: readonly (readonly number[])[]) {
  if (initial.length !== 6 || nightlyDeltas.length < 2 || nightlyDeltas.length > 3) fail('SP_COMPARISON_SHAPE');
  let master = initial.map(finiteF32), direct = master.map(v => bf16BitsToFloat32(fp32ToBf16Bits(v)));
  let serving = [...direct];
  return nightlyDeltas.map((delta, night) => {
    if (delta.length !== 6) fail('SP_SHAPE');
    const d = delta.map(finiteF32), nextMaster = master.map((v, i) => addFp32(v, d[i]!));
    const nextDirect = direct.map((v, i) => bf16BitsToFloat32(fp32ToBf16Bits(addFp32(v, d[i]!))));
    const nextServing = nextMaster.map(v => bf16BitsToFloat32(fp32ToBf16Bits(v)));
    const nonzero = d.map((v, i) => v !== 0 ? i : -1).filter(i => i >= 0);
    const count = (a: number[], b: number[]) => nonzero.filter(i => a[i] === b[i]).length;
    const result = { night: night + 1, nonzero: nonzero.length, masterSwallowed: count(master, nextMaster),
      directBf16Swallowed: count(direct, nextDirect), servingUnchanged: count(serving, nextServing),
      master: nextMaster, directBf16: nextDirect, serving: nextServing,
      masterRawSha256: rawTensorSha256(fp32Bytes(nextMaster)), servingRawSha256: rawTensorSha256(bf16Bytes(nextServing)) };
    master = nextMaster; direct = nextDirect; serving = nextServing; return result;
  });
}
