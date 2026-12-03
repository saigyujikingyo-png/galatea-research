/** AFFECT/0.1: opt-in, in-memory shadow inference only. No timer, I/O, training or authority.
 * A valid weight digest proves byte identity, not training, permission or emotional meaning.
 * The owner supplies new-event decisions and validated source bindings, resets on their change,
 * and keeps every result private. There is no display/public projection or automatic fallback here.
 */
import { createHash } from 'node:crypto';
import { isProxy, isSharedArrayBuffer, isUint8Array } from 'node:util/types';
import { fail } from './validation.ts';

const FEATURES = 16, INPUTS = 48, MAX_HIDDEN = 1792, MAX_BYTES = 64 * 1024 * 1024;
const FORMAT = 'affect-leaky-gru-v1', SCHEMA = 'affect-feature16-v1';
const EQUILIBRIUM_FORMAT = 'affect-equilibrium-gru-v1';
const OBSERVATION_EQUILIBRIUM_FORMAT = 'affect-observation-equilibrium-gru-v1';
const HELD_FLOW_FORMAT = 'affect-held-observation-flow-v1';
const HELD_HISTORY_FLOW_FORMAT = 'affect-held-history-observation-flow-v1', HISTORY_RANK = 8;
const AGE_SCALE = Math.log1p(3_600_000);
const digestPattern = /^[a-f0-9]{64}$/;
const typedArrayPrototype = Object.getPrototypeOf(Uint8Array.prototype) as object;
const bufferOf = Object.getOwnPropertyDescriptor(typedArrayPrototype, 'buffer')!.get!;
const byteLengthOf = Object.getOwnPropertyDescriptor(typedArrayPrototype, 'byteLength')!.get!;
const byteOffsetOf = Object.getOwnPropertyDescriptor(typedArrayPrototype, 'byteOffset')!.get!;
const copyBytes = Uint8Array.prototype.set;

declare const affectWeightsBrand: unique symbol;
export type AffectWeights = Readonly<{ [affectWeightsBrand]: true }>;
export type AffectWeightsInspection = Readonly<{
  sha256: string; parameterCount: number; hiddenSize: number; featureSchema: 'affect-feature16-v1';
}>;
/** Feature order: body.fast/slow, interaction.engaged/declined,
 * memory.selectedCount/valence/valenceCoverage, context.eventRate/novelty/demand/quiet,
 * reasoning.valence/uncertainty/load, cache.hitRate/pressure.
 * Missing values are exactly zero with mask=false; ages remain independently represented.
 */
export type AffectFrame = Readonly<{
  values: readonly number[]; mask: readonly boolean[]; agesMs: readonly number[];
  elapsedMs: number; event: boolean;
}>;
export type AffectResult = Readonly<{
  status: 'available'; predictions: readonly number[]; modelDigest: string; parameterCount: number;
}> | Readonly<{ status: 'unavailable'; reason: 'invalid-frame' | 'numeric-fault' | 'faulted' | 'closed' }>;
export type AffectNetwork = Readonly<{
  step(frame: AffectFrame): AffectResult;
  reset(): void;
  close(): void;
}>;

type Loaded = Readonly<{
  hidden: number; digest: string; count: number;
  ih: Float32Array; hh: Float32Array; bi: Float32Array; bh: Float32Array;
  tau: Float32Array; out: Float32Array; bo: Float32Array;
  equilibrium: Readonly<{ weight: Float32Array; state: Float32Array; bias: Float32Array }> | null;
  observation: Float32Array | null;
}>;
type HeldLinear = Readonly<{ weight: Float32Array; bias: Float32Array }>;
type LoadedHeldFlow = Readonly<{
  heldFlow: true; hidden: number; digest: string; count: number;
  input: HeldLinear; context: HeldLinear; target: HeldLinear; rate: HeldLinear;
  out: Float32Array; bo: Float32Array;
}>;
type LoadedHeldHistoryFlow = LoadedHeldFlow & Readonly<{
  historyFlow: true; historyU: Float32Array; historyV: Float32Array;
  historyDt: Float32Array; historyBias: Float32Array;
}>;
const loadedWeights = new WeakMap<object, Loaded | LoadedHeldFlow | LoadedHeldHistoryFlow>();
function requireLoaded(weights: unknown): Loaded | LoadedHeldFlow | LoadedHeldHistoryFlow {
  const loaded = weights !== null && typeof weights === 'object' && !isProxy(weights) ? loadedWeights.get(weights) : undefined;
  if (!loaded) fail('AFFECT_WEIGHTS_INVALID');
  return loaded;
}

/** Byte-validated metadata only. It grants neither source permission nor trained-model status. */
export function inspectAffectWeights(weights: AffectWeights): AffectWeightsInspection {
  const loaded = requireLoaded(weights);
  return Object.freeze({ sha256: loaded.digest, parameterCount: loaded.count, hiddenSize: loaded.hidden, featureSchema: SCHEMA });
}

/** Descriptor reads cannot invoke caller accessors; proxies are rejected before inspection. */
function record(value: unknown, fields: readonly string[]): Record<string, unknown> {
  if (value === null || typeof value !== 'object' || isProxy(value)
    || ![Object.prototype, null].includes(Object.getPrototypeOf(value))) fail('AFFECT_INVALID_DATA');
  const descriptors = Object.getOwnPropertyDescriptors(value);
  if (Reflect.ownKeys(descriptors).length !== fields.length) fail('AFFECT_INVALID_DATA');
  const copy: Record<string, unknown> = Object.create(null);
  for (const field of fields) {
    const d = Object.hasOwn(descriptors, field) ? descriptors[field] : undefined;
    if (!d || !Object.hasOwn(d, 'value') || !d.enumerable) fail('AFFECT_INVALID_DATA');
    copy[field] = d.value;
  }
  return copy;
}

function vector(value: unknown): unknown[] {
  if (isProxy(value) || !Array.isArray(value) || Object.getPrototypeOf(value) !== Array.prototype)
    fail('AFFECT_INVALID_DATA');
  if (Object.getOwnPropertyDescriptor(value, 'length')?.value !== FEATURES) fail('AFFECT_INVALID_DATA');
  const descriptors: Record<string, PropertyDescriptor> = Object.getOwnPropertyDescriptors(value as object);
  if (Reflect.ownKeys(descriptors).length !== FEATURES + 1)
    fail('AFFECT_INVALID_DATA');
  const copy: unknown[] = [];
  for (let i = 0; i < FEATURES; i++) {
    const d = Object.hasOwn(descriptors, i) ? descriptors[String(i)] : undefined;
    if (!d || !Object.hasOwn(d, 'value') || !d.enumerable) fail('AFFECT_INVALID_DATA');
    copy.push(d.value);
  }
  return copy;
}

/** Fixed consecutive tensor order, all row-major LE f32:
 * weight_ih(3H,48), weight_hh(3H,H), bias_ih(3H), bias_hh(3H),
 * tau_ms(H), weight_out(16,H), bias_out(16). Equilibrium-v1 appends
 * weight_mu(H,48), state_mu(H), bias_mu(H). Observation-equilibrium-v1 then appends
 * weight_observation(16,48). No headers, padding or trailing bytes.
 * Held-observation-flow-v1 has its own ten tensors: input(H,48)/bias(H),
 * context(H,H)/bias(H), target(H,H)/bias(H), tau(H,H)/bias(H), out(16,H)/bias(16).
  * Held-history-observation-flow-v1 appends U(H,8), V(8,H), dt(8), bias(8).
 */
export function loadAffectWeights(manifest: unknown, bytes: Uint8Array, expectedSha256: string): AffectWeights {
  let m: Record<string, unknown>;
  try { m = record(manifest, ['format', 'featureSchema', 'hiddenSize', 'weightsSha256']); }
  catch { fail('AFFECT_WEIGHTS_INVALID'); }
  const hidden = m.hiddenSize;
  const hasHistoryFlow = m.format === HELD_HISTORY_FLOW_FORMAT;
  const hasHeldFlow = hasHistoryFlow || m.format === HELD_FLOW_FORMAT;
  const hasObservation = m.format === OBSERVATION_EQUILIBRIUM_FORMAT;
  const hasEquilibrium = hasObservation || m.format === EQUILIBRIUM_FORMAT;
  if ((!hasHeldFlow && !hasEquilibrium && m.format !== FORMAT) || m.featureSchema !== SCHEMA || typeof hidden !== 'number'
    || !Number.isSafeInteger(hidden) || hidden < (hasHeldFlow || hasEquilibrium ? 8 : 1) || hidden > MAX_HIDDEN
    || typeof m.weightsSha256 !== 'string' || !digestPattern.test(m.weightsSha256)) fail('AFFECT_WEIGHTS_INVALID');
  if (typeof expectedSha256 !== 'string' || !digestPattern.test(expectedSha256)) fail('AFFECT_WEIGHTS_INVALID');
  if (m.weightsSha256 !== expectedSha256) fail('AFFECT_WEIGHTS_INVALID');
  const count = hasHeldFlow ? 3 * hidden * hidden + 68 * hidden + FEATURES + (hasHistoryFlow ? 16 * hidden + 16 : 0)
    : 3 * hidden * hidden + (hasEquilibrium ? 217 : 167) * hidden + FEATURES
      + (hasObservation ? FEATURES * INPUTS : 0), size = count * 4;
  if (size > MAX_BYTES || isProxy(bytes) || !isUint8Array(bytes)) fail('AFFECT_WEIGHTS_INVALID');
  let copied: Uint8Array;
  try {
    // Use native typed-array accessors, not a caller's buffer/length getters or iterator.
    const buffer = Reflect.apply(bufferOf, bytes, []) as ArrayBuffer;
    const length = Reflect.apply(byteLengthOf, bytes, []) as number;
    const offset = Reflect.apply(byteOffsetOf, bytes, []) as number;
    if (isSharedArrayBuffer(buffer) || length !== size) fail('AFFECT_WEIGHTS_INVALID');
    copied = new Uint8Array(size);
    Reflect.apply(copyBytes, copied, [new Uint8Array(buffer, offset, length)]);
  } catch { fail('AFFECT_WEIGHTS_INVALID'); }
  const digest = createHash('sha256').update(copied).digest('hex');
  if (digest !== expectedSha256) fail('AFFECT_WEIGHTS_INVALID');
  const view = new DataView(copied.buffer, copied.byteOffset, copied.byteLength), data = new Float32Array(count);
  for (let i = 0; i < count; i++) {
    const value = view.getFloat32(i * 4, true);
    if (!Number.isFinite(value)) fail('AFFECT_WEIGHTS_INVALID');
    data[i] = value;
  }
  let cursor = 0;
  const take = (length: number): Float32Array => { const tensor = data.subarray(cursor, cursor + length); cursor += length; return tensor; };
  if (hasHeldFlow) {
    const linear = (width: number): HeldLinear => Object.freeze({ weight: take(hidden * width), bias: take(hidden) });
    const input = linear(INPUTS), context = linear(hidden), target = linear(hidden), rate = linear(hidden);
    const out = take(FEATURES * hidden), bo = take(FEATURES);
    const handle = Object.freeze(Object.create(null)) as AffectWeights;
    if (hasHistoryFlow) {
      const historyU = take(hidden * HISTORY_RANK), historyV = take(HISTORY_RANK * hidden);
      const historyDt = take(HISTORY_RANK), historyBias = take(HISTORY_RANK);
      loadedWeights.set(handle, Object.freeze({ heldFlow: true, historyFlow: true, hidden, digest, count,
        input, context, target, rate, out, bo, historyU, historyV, historyDt, historyBias }));
      return handle;
    }
    loadedWeights.set(handle, Object.freeze({ heldFlow: true, hidden, digest, count, input, context, target, rate, out, bo }));
    return handle;
  }
  const ih = take(3 * hidden * INPUTS), hh = take(3 * hidden * hidden);
  const bi = take(3 * hidden), bh = take(3 * hidden), tau = take(hidden);
  const out = take(FEATURES * hidden), bo = take(FEATURES);
  const equilibrium = hasEquilibrium ? Object.freeze({ weight: take(hidden * INPUTS), state: take(hidden), bias: take(hidden) }) : null;
  const observation = hasObservation ? take(FEATURES * INPUTS) : null;
  for (const value of tau) if (value < 1000 || value > 3_600_000) fail('AFFECT_WEIGHTS_INVALID');
  const handle = Object.freeze(Object.create(null)) as AffectWeights;
  // No tensor/byte view is exposed by the handle. Multiple networks may safely share these private weights.
  loadedWeights.set(handle, Object.freeze({ hidden, digest, count, ih, hh, bi, bh, tau, out, bo, equilibrium, observation }));
  return handle;
}

const nonnegativeTime = (value: unknown): value is number => typeof value === 'number'
  && Number.isFinite(value) && value >= 0 && value <= Number.MAX_SAFE_INTEGER;
function captureFrame(frame: unknown): Readonly<{ input: Float32Array; elapsed: number; event: boolean }> {
  const f = record(frame, ['values', 'mask', 'agesMs', 'elapsedMs', 'event']);
  const values = vector(f.values), mask = vector(f.mask), ages = vector(f.agesMs);
  if (!nonnegativeTime(f.elapsedMs) || typeof f.event !== 'boolean') fail('AFFECT_INVALID_DATA');
  const input = new Float32Array(INPUTS);
  for (let i = 0; i < FEATURES; i++) {
    const value = values[i], present = mask[i], age = ages[i];
    if (typeof present !== 'boolean' || typeof value !== 'number' || !Number.isFinite(value)
      || value < (i === 5 || i === 11 ? -1 : 0) || value > 1 || (!present && value !== 0)
      || !nonnegativeTime(age)) fail('AFFECT_INVALID_DATA');
    input[i] = present ? value : 0;
    input[FEATURES + i] = present ? 1 : 0;
    input[2 * FEATURES + i] = Math.min(1, Math.log1p(age) / AGE_SCALE);
  }
  return { input, elapsed: f.elapsedMs, event: f.event };
}

function sigmoid(value: number): number {
  if (value >= 0) return 1 / (1 + Math.exp(-value));
  const exp = Math.exp(value); return exp / (1 + exp);
}
function dot(data: Float32Array, row: number, width: number, input: Float32Array, bias: number): number {
  let sum = bias;
  const start = row * width;
  for (let i = 0; i < width; i++) sum += data[start + i]! * input[i]!;
  return sum;
}
const unavailable = (reason: 'invalid-frame' | 'numeric-fault' | 'faulted' | 'closed'): AffectResult => Object.freeze({ status: 'unavailable', reason });

function heldFinite(value: number): number {
  if (!Number.isFinite(value) || !Number.isFinite(Math.fround(value))) fail('AFFECT_NUMERIC_FAULT');
  return value;
}
function heldFlow(h: Float32Array, mu: Float32Array, tau: Float32Array, elapsed: number): Float32Array {
  const next = new Float32Array(h.length);
  for (let i = 0; i < h.length; i++) {
    const gain = heldFinite(-Math.expm1(-heldFinite(elapsed / tau[i]!)));
    next[i] = heldFinite(h[i]! + heldFinite(heldFinite(mu[i]! - h[i]!) * gain));
  }
  return next;
}
function createHeldFlowNetwork(loaded: LoadedHeldFlow): AffectNetwork {
  let weights: LoadedHeldFlow | null = loaded;
  let h: Float32Array = new Float32Array(loaded.hidden), mu: Float32Array = new Float32Array(loaded.hidden);
  let tau: Float32Array = new Float32Array(loaded.hidden).fill(60_000), initialized = false, faulted = false;
  const clear = () => { h.fill(0); mu.fill(0); tau.fill(60_000); initialized = false; };
  return Object.freeze({
    step(frame: AffectFrame): AffectResult {
      const w = weights;
      if (w === null) return unavailable('closed');
      if (faulted) return unavailable('faulted');
      let captured: ReturnType<typeof captureFrame>;
      try { captured = captureFrame(frame); }
      catch { clear(); faulted = true; return unavailable('invalid-frame'); }
      try {
        let next = heldFlow(h, mu, tau, captured.elapsed), nextMu = mu, nextTau = tau;
        let nextInitialized = initialized;
        const present = captured.event && captured.input.subarray(FEATURES, 2 * FEATURES).some(value => value !== 0);
        if (present) {
          const encode = (layer: HeldLinear, input: Float32Array, sigmoidOutput = false): Float32Array => {
            const output = new Float32Array(w.hidden);
            for (let i = 0; i < w.hidden; i++) {
              const affine = heldFinite(dot(layer.weight, i, input.length, input, layer.bias[i]!));
              output[i] = heldFinite(sigmoidOutput ? 1000 + 3_599_000 * sigmoid(affine) : Math.tanh(affine));
            }
            return output;
          };
          const encoded = encode(w.input, captured.input), context = encode(w.context, encoded);
          nextMu = encode(w.target, context); nextTau = encode(w.rate, context, true);
          if (!initialized) next = encoded;
          nextInitialized = true;
        }
        // Forecast is a read-only copy; neither event nor readout advances time twice.
        const forecast = heldFlow(next, nextMu, nextTau, 15_000);
        const predictions: number[] = [];
        for (let i = 0; i < FEATURES; i++) {
          const logit = heldFinite(dot(w.out, i, w.hidden, forecast, w.bo[i]!));
          const unit = sigmoid(logit), value = i === 5 || i === 11 ? 2 * unit - 1 : unit;
          predictions.push(heldFinite(value));
        }
        h.fill(0); h = next;
        if (nextMu !== mu) { mu.fill(0); mu = nextMu; }
        if (nextTau !== tau) { tau.fill(60_000); tau = nextTau; }
        initialized = nextInitialized;
        return Object.freeze({ status: 'available', predictions: Object.freeze(predictions), modelDigest: w.digest, parameterCount: w.count });
      } catch { clear(); faulted = true; return unavailable('numeric-fault'); }
    },
    reset(): void { clear(); if (weights !== null) faulted = false; },
    close(): void { clear(); weights = null; },
  });
}

function createHeldHistoryFlowNetwork(loaded: LoadedHeldHistoryFlow): AffectNetwork {
  let weights: LoadedHeldHistoryFlow | null = loaded;
  let h: Float32Array = new Float32Array(loaded.hidden), mu: Float32Array = new Float32Array(loaded.hidden);
  let tau: Float32Array = new Float32Array(loaded.hidden).fill(60_000), initialized = false, faulted = false;
  let elapsedSinceObservation = 0;
  const clear = () => { h.fill(0); mu.fill(0); tau.fill(60_000); initialized = false; elapsedSinceObservation = 0; };
  const f32 = (value: number): number => Math.fround(heldFinite(value));
  return Object.freeze({
    step(frame: AffectFrame): AffectResult {
      const w = weights;
      if (w === null) return unavailable('closed');
      if (faulted) return unavailable('faulted');
      let captured: ReturnType<typeof captureFrame>;
      try { captured = captureFrame(frame); }
      catch { clear(); faulted = true; return unavailable('invalid-frame'); }
      try {
        // Preserve physical Number time before any f32 neural/flow conversion.
        const accumulated = elapsedSinceObservation + captured.elapsed;
        if (!nonnegativeTime(accumulated)) fail('AFFECT_NUMERIC_FAULT');
        let next = heldFlow(h, mu, tau, f32(captured.elapsed)), nextMu = mu, nextTau = tau;
        let nextInitialized = initialized, nextClock = accumulated;
        const present = captured.event && captured.input.subarray(FEATURES, 2 * FEATURES).some(value => value !== 0);
        if (present) {
          const encode = (layer: HeldLinear, input: Float32Array): Float32Array => {
            const output = new Float32Array(w.hidden);
            for (let i = 0; i < w.hidden; i++) output[i] = f32(Math.tanh(f32(dot(layer.weight, i, input.length, input, layer.bias[i]!))));
            return output;
          };
          const encoded = encode(w.input, captured.input), context = encode(w.context, encoded);
          nextMu = encode(w.target, context);
          const interval = f32(Math.log1p(f32(f32(accumulated) / 1000)));
          const history = new Float32Array(HISTORY_RANK);
          for (let k = 0; k < HISTORY_RANK; k++) {
            const projected = f32(dot(w.historyV, k, w.hidden, next, 0));
            history[k] = f32(Math.tanh(f32(f32(projected + f32(w.historyDt[k]! * interval)) + w.historyBias[k]!)));
          }
          nextTau = new Float32Array(w.hidden);
          for (let i = 0; i < w.hidden; i++) {
            const base = f32(dot(w.rate.weight, i, w.hidden, context, w.rate.bias[i]!));
            const residual = f32(dot(w.historyU, i, HISTORY_RANK, history, 0));
            nextTau[i] = f32(1000 + 3_599_000 * sigmoid(f32(base + residual)));
          }
          // `next` above is strictly the old-parameter advanced state, including on first observation.
          if (!initialized) next = encoded;
          nextInitialized = true; nextClock = 0;
        }
        const forecast = heldFlow(next, nextMu, nextTau, 15_000), predictions: number[] = [];
        for (let i = 0; i < FEATURES; i++) {
          const unit = sigmoid(f32(dot(w.out, i, w.hidden, forecast, w.bo[i]!)));
          predictions.push(heldFinite(i === 5 || i === 11 ? 2 * unit - 1 : unit));
        }
        h.fill(0); h = next;
        if (nextMu !== mu) { mu.fill(0); mu = nextMu; }
        if (nextTau !== tau) { tau.fill(60_000); tau = nextTau; }
        initialized = nextInitialized; elapsedSinceObservation = nextClock;
        return Object.freeze({ status: 'available', predictions: Object.freeze(predictions), modelDigest: w.digest, parameterCount: w.count });
      } catch { clear(); faulted = true; return unavailable('numeric-fault'); }
    },
    reset(): void { clear(); if (weights !== null) faulted = false; },
    close(): void { clear(); weights = null; },
  });
}

/** Event-driven GRU. Legacy-v1 ticks leak toward zero; equilibrium-v1 ticks flow
 * toward the target held from the last accepted event. Each event applies one GRUCell.
 * Old target advances the elapsed interval BEFORE the endpoint event updates it.
 * Observation-equilibrium-v1 additionally holds s=Vx from the last event, added
 * only to readout logits. Ticks never recompute s or feed it into h or the target.
 * Inputs are never retained or replayed on later ticks; only learned state is held.
 * elapsedMs is time since the owner's last advance, including any pure tick, not since its last event.
 * Invalid input or numeric failure clears state and latches a fault until explicit reset.
 * A zero latent reads sigmoid(bias_out), a model prior, not BackgroundState neutrality.
 * Equations and r/z/n layout match PyTorch GRUCell; Number accumulation is not bitwise BLAS parity.
 */
export function createAffectNetwork(weights: AffectWeights): AffectNetwork {
  const loaded = requireLoaded(weights);
  if ('historyFlow' in loaded) return createHeldHistoryFlowNetwork(loaded);
  if ('heldFlow' in loaded) return createHeldFlowNetwork(loaded);
  let currentWeights: Loaded | null = loaded;
  let state = new Float32Array(loaded.hidden);
  let target: Float32Array | null = loaded.equilibrium === null ? null : new Float32Array(loaded.hidden);
  let observation: Float32Array | null = loaded.observation === null ? null : new Float32Array(FEATURES);
  const clear = () => { state.fill(0); target?.fill(0); observation?.fill(0); };
  let faulted = false;
  return Object.freeze({
    step(frame: AffectFrame): AffectResult {
      const w = currentWeights;
      if (w === null) return unavailable('closed');
      if (faulted) return unavailable('faulted');
      let captured: ReturnType<typeof captureFrame>;
      try { captured = captureFrame(frame); }
      catch { clear(); faulted = true; return unavailable('invalid-frame'); }
      try {
        const decayed = new Float32Array(w.hidden);
        for (let i = 0; i < w.hidden; i++) {
          const decay = Math.exp(-captured.elapsed / w.tau[i]!);
          const value = target === null ? state[i]! * decay : target[i]! + (state[i]! - target[i]!) * decay;
          if (!Number.isFinite(value)) fail('AFFECT_NUMERIC_FAULT');
          decayed[i] = value;
        }
        const next = captured.event ? new Float32Array(w.hidden) : decayed;
        const nextTarget = target !== null && captured.event ? new Float32Array(w.hidden) : target;
        if (captured.event) for (let i = 0; i < w.hidden; i++) {
          const gate = (row: number) => dot(w.ih, row, INPUTS, captured.input, w.bi[row]!)
            + dot(w.hh, row, w.hidden, decayed, w.bh[row]!);
          const r = sigmoid(gate(i)), z = sigmoid(gate(w.hidden + i)), row = 2 * w.hidden + i;
          // PyTorch resets the hidden candidate affine (including bias), NOT h before its matrix product.
          const n = Math.tanh(dot(w.ih, row, INPUTS, captured.input, w.bi[row]!)
            + r * dot(w.hh, row, w.hidden, decayed, w.bh[row]!));
          const value = (1 - z) * n + z * decayed[i]!;
          if (![r, z, n, value].every(Number.isFinite)) fail('AFFECT_NUMERIC_FAULT');
          next[i] = value;
          if (w.equilibrium !== null && nextTarget !== null) {
            // Both updates use decayed, never the already updated GRU state.
            const affine = dot(w.equilibrium.weight, i, INPUTS, captured.input, w.equilibrium.bias[i]!)
              + w.equilibrium.state[i]! * decayed[i]!;
            if (!Number.isFinite(affine)) fail('AFFECT_NUMERIC_FAULT');
            nextTarget[i] = Math.tanh(affine);
          }
        }
        const nextObservation = observation !== null && captured.event ? new Float32Array(FEATURES) : observation;
        if (w.observation !== null && nextObservation !== null && captured.event) {
          for (let i = 0; i < FEATURES; i++) {
            nextObservation[i] = dot(w.observation, i, INPUTS, captured.input, 0);
            if (!Number.isFinite(nextObservation[i])) fail('AFFECT_NUMERIC_FAULT');
          }
        }
        const predictions: number[] = [];
        for (let i = 0; i < FEATURES; i++) {
          const baseLogit = dot(w.out, i, w.hidden, next, w.bo[i]!);
          const logit = nextObservation === null ? baseLogit : baseLogit + nextObservation[i]!;
          // Python adds head+s in f32. Check its representability without rounding
          // normal Number logits or changing either pre-observation format.
          if (!Number.isFinite(logit) || (nextObservation !== null && !Number.isFinite(Math.fround(logit))))
            fail('AFFECT_NUMERIC_FAULT');
          const unit = sigmoid(logit), value = i === 5 || i === 11 ? 2 * unit - 1 : unit;
          if (!Number.isFinite(value) || unit < 0 || unit > 1) fail('AFFECT_NUMERIC_FAULT');
          predictions.push(value);
        }
        state.fill(0); state = next;
        if (nextTarget !== target) { target?.fill(0); target = nextTarget; }
        if (nextObservation !== observation) { observation?.fill(0); observation = nextObservation; }
        return Object.freeze({ status: 'available', predictions: Object.freeze(predictions), modelDigest: w.digest, parameterCount: w.count });
      } catch { clear(); faulted = true; return unavailable('numeric-fault'); }
    },
    reset(): void { clear(); if (currentWeights !== null) faulted = false; },
    close(): void { clear(); currentWeights = null; },
  });
}
