import assert from 'node:assert/strict';
import { createHash } from 'node:crypto';
import { test } from 'node:test';
import { createAffectNetwork, inspectAffectWeights, loadAffectWeights } from '../src/affect-network.ts';
import type { AffectFrame, AffectNetwork, AffectResult } from '../src/affect-network.ts';
import { CoreError } from '../src/validation.ts';

// All weights below are synthetic-untrained fixtures, never trained-model or affect-quality evidence.
type Tensor = 'ih' | 'hh' | 'bi' | 'bh' | 'tau' | 'out' | 'bo';
function synthetic(hidden = 8) {
  const lengths: Record<Tensor, number> = { ih: 3 * hidden * 48, hh: 3 * hidden * hidden,
    bi: 3 * hidden, bh: 3 * hidden, tau: hidden, out: 16 * hidden, bo: 16 };
  const offsets = {} as Record<Tensor, number>;
  let count = 0;
  for (const name of ['ih', 'hh', 'bi', 'bh', 'tau', 'out', 'bo'] as const) {
    offsets[name] = count; count += lengths[name];
  }
  const bytes = new Uint8Array(count * 4), view = new DataView(bytes.buffer);
  const put = (name: Tensor, index: number, value: number) => {
    assert.ok(index >= 0 && index < lengths[name]);
    view.setFloat32(4 * (offsets[name] + index), value, true);
  };
  for (let i = 0; i < hidden; i++) put('tau', i, [20_000, 300_000, 3_600_000][i % 3]!);
  return { hidden, bytes, put };
}
type Fixture = ReturnType<typeof synthetic>;
function signed(f: Fixture) {
  const digest = createHash('sha256').update(f.bytes).digest('hex');
  return { digest, manifest: { format: 'affect-leaky-gru-v1', featureSchema: 'affect-feature16-v1',
    hiddenSize: f.hidden, weightsSha256: digest } };
}
function load(f = synthetic()) {
  const { manifest, digest } = signed(f);
  return loadAffectWeights(manifest, f.bytes, digest);
}
function frame(overrides: Partial<AffectFrame> = {}): AffectFrame {
  return { values: Array<number>(16).fill(0), mask: Array<boolean>(16).fill(false),
    agesMs: Array<number>(16).fill(0), elapsedMs: 0, event: true, ...overrides };
}
function available(result: AffectResult) {
  assert.equal(result.status, 'available');
  if (result.status !== 'available') throw new Error('expected available synthetic result');
  return result;
}
const invalidWeights = (error: unknown) => error instanceof CoreError && error.code === 'AFFECT_WEIGHTS_INVALID';
const stepUnknown = (network: AffectNetwork, value: unknown): AffectResult => Reflect.apply(network.step, network, [value]);
const near = (actual: number, expected: number) => assert.ok(Math.abs(actual - expected) < 1e-7, `${actual} != ${expected}`);
const logistic = (value: number) => 1 / (1 + Math.exp(-value));

test('synthetic H8/H16/H576 load exact tensor lengths and expose only frozen byte metadata', () => {
  for (const [hidden, count] of [[8, 1544], [16, 3456], [576, 1_091_536]] as const) {
    const f = synthetic(hidden), weights = load(f), info = inspectAffectWeights(weights);
    assert.equal(f.bytes.length, count * 4);
    assert.deepEqual(info, { sha256: signed(f).digest, parameterCount: count, hiddenSize: hidden, featureSchema: 'affect-feature16-v1' });
    assert.ok(Object.isFrozen(weights) && Object.isFrozen(info));
    assert.deepEqual(Reflect.ownKeys(weights), []);
    const result = available(createAffectNetwork(weights).step(frame({ event: false })));
    assert.deepEqual(Object.keys(result), ['status', 'predictions', 'modelDigest', 'parameterCount']);
    assert.equal(result.modelDigest, info.sha256); assert.equal(result.parameterCount, count);
    assert.ok(Object.isFrozen(result) && Object.isFrozen(result.predictions));
    assert.deepEqual(result.predictions, Array.from({ length: 16 }, (_, i) => i === 5 || i === 11 ? 0 : 0.5));
  }
});

test('LE readout bias is a model prior; byte subviews and Buffer are copied without exposing aliases', () => {
  const f = synthetic(); f.put('bo', 0, 0.75); f.put('bo', 5, -0.5); f.put('bo', 11, 1.25);
  const { manifest, digest } = signed(f), padded = Buffer.alloc(f.bytes.length + 11, 0xff);
  padded.set(f.bytes, 7);
  const weights = loadAffectWeights(manifest, padded.subarray(7, 7 + f.bytes.length), digest);
  padded.fill(0); f.bytes.fill(0); manifest.hiddenSize = 1793; manifest.weightsSha256 = '0'.repeat(64);
  const result = available(createAffectNetwork(weights).step(frame({ event: false })));
  near(result.predictions[0]!, logistic(0.75)); near(result.predictions[5]!, 2 * logistic(-0.5) - 1);
  near(result.predictions[11]!, 2 * logistic(1.25) - 1); assert.equal(result.modelDigest, digest);
  assert.equal(inspectAffectWeights(weights).hiddenSize, 8);
});

test('manifest requires exactly four plain own enumerable data fields and a matching external digest', () => {
  const f = synthetic(), { manifest, digest } = signed(f);
  const invalid: unknown[] = [null, undefined, [], Object.create(manifest), { ...manifest, trained: false },
    { ...manifest, tensors: [] }, { ...manifest, format: 'other' }, { ...manifest, featureSchema: 'other' },
    ...[0, -1, 1.5, 1793, Number.MAX_SAFE_INTEGER, NaN, Infinity, '8'].map(hiddenSize => ({ ...manifest, hiddenSize })),
    ...['', digest.toUpperCase(), 'g'.repeat(64), '0'.repeat(64)].map(weightsSha256 => ({ ...manifest, weightsSha256 }))];
  for (const name of Object.keys(manifest)) {
    const missing: Record<string, unknown> = { ...manifest }; delete missing[name]; invalid.push(missing);
  }
  invalid.push(Object.defineProperty({ ...manifest }, 'format', { enumerable: false }));
  invalid.push(Object.assign({ ...manifest }, { [Symbol('extra')]: true }));
  for (const item of invalid) assert.throws(() => loadAffectWeights(item, f.bytes, digest), invalidWeights);
  for (const expected of ['', '0'.repeat(64), digest.toUpperCase(), null, 42]) {
    assert.throws(() => Reflect.apply(loadAffectWeights, undefined, [manifest, f.bytes, expected]), invalidWeights);
  }
  // A null prototype is still plain data, with no inherited fields participating in validation.
  assert.equal(inspectAffectWeights(loadAffectWeights(Object.assign(Object.create(null), manifest), f.bytes, digest)).sha256, digest);
});

test('manifest accessors and proxies are rejected without running caller code', () => {
  const f = synthetic(), { manifest, digest } = signed(f); let calls = 0;
  const getter = Object.defineProperty({ ...manifest }, 'hiddenSize', { get() { calls++; throw new Error('caller'); } });
  const proxy = new Proxy(manifest, { ownKeys() { calls++; throw new Error('caller'); }, getPrototypeOf() { calls++; throw new Error('caller'); } });
  const revoked = Proxy.revocable(manifest, {}); revoked.revoke();
  for (const item of [getter, proxy, revoked.proxy]) assert.throws(() => loadAffectWeights(item, f.bytes, digest), invalidWeights);
  assert.equal(calls, 0);
});

test('wrong, shared, detached or proxy byte storage and malformed byte lengths fail closed', () => {
  const f = synthetic(), { manifest, digest } = signed(f); let calls = 0;
  const shared = new Uint8Array(new SharedArrayBuffer(f.bytes.length)); shared.set(f.bytes);
  const detached = f.bytes.slice(); structuredClone(detached.buffer, { transfer: [detached.buffer] });
  const proxy = new Proxy(f.bytes, { get() { calls++; throw new Error('caller'); } });
  const wrong: unknown[] = [null, [], new Float32Array(f.bytes.buffer), new DataView(f.bytes.buffer),
    f.bytes.subarray(1), new Uint8Array(f.bytes.length + 1), shared, detached, proxy];
  for (const item of wrong) assert.throws(() => Reflect.apply(loadAffectWeights, undefined, [manifest, item, digest]), invalidWeights);
  const corrupt = f.bytes.slice(); corrupt[0] = 1;
  assert.throws(() => loadAffectWeights(manifest, corrupt, digest), invalidWeights); assert.equal(calls, 0);
});

test('native byte accessors bypass caller buffer/length/iterator properties', () => {
  const f = synthetic(), { manifest, digest } = signed(f); let calls = 0;
  const trap = () => { calls++; throw new Error('caller'); };
  for (const key of ['buffer', 'byteOffset', 'byteLength', 'length', Symbol.iterator]) Object.defineProperty(f.bytes, key, { get: trap });
  assert.equal(inspectAffectWeights(loadAffectWeights(manifest, f.bytes, digest)).sha256, digest);
  assert.equal(calls, 0);
});

test('nonfinite values in every tensor and out-of-range trained taus are rejected after digest verification', () => {
  for (const name of ['ih', 'hh', 'bi', 'bh', 'tau', 'out', 'bo'] as const) {
    for (const value of [NaN, Infinity, -Infinity]) {
      const f = synthetic(); f.put(name, 0, value); assert.throws(() => load(f), invalidWeights);
    }
  }
  for (const value of [0, 999, 3_600_001]) {
    const f = synthetic(); f.put('tau', 0, value); assert.throws(() => load(f), invalidWeights);
  }
  const f = synthetic(); f.put('tau', 0, 1000); f.put('tau', 1, 3_600_000); f.put('tau', 2, 12_345);
  assert.equal(inspectAffectWeights(load(f)).hiddenSize, 8);
});

test('inspection and construction accept only the original opaque weights handle', () => {
  const weights = load(); let calls = 0;
  const proxy = new Proxy(weights, { get() { calls++; throw new Error('caller'); } });
  for (const fake of [null, {}, Object.create(null), inspectAffectWeights(weights), proxy]) {
    assert.throws(() => Reflect.apply(inspectAffectWeights, undefined, [fake]), invalidWeights);
    assert.throws(() => Reflect.apply(createAffectNetwork, undefined, [fake]), invalidWeights);
  }
  assert.equal(calls, 0);
});

// Two active hidden units with deliberately different gate rows and off-diagonal recurrence.
// This explicit scalar fixture detects reset placement, hidden bias, orientation and r/z/n order.
function twoUnits() {
  const f = synthetic(), h = f.hidden;
  f.put('tau', 0, 1000); f.put('tau', 1, 2000);
  f.put('ih', 1, 0.25); f.put('hh', 1, 0.5); f.put('bi', 0, 0.5); f.put('bh', 0, -0.25);
  f.put('ih', h * 48 + 2, -0.5); f.put('hh', h * h, 0.25); f.put('bi', h, -0.5); f.put('bh', h, 0.25);
  f.put('ih', 2 * h * 48, 1.5); f.put('hh', 2 * h * h + 1, -2); f.put('bi', 2 * h, 0.25); f.put('bh', 2 * h, 0.75);
  f.put('bi', 2 * h + 1, -0.5); f.put('bh', 2 * h + 1, 0.25);
  f.put('out', 0, 1); f.put('out', 1, -0.5); f.put('bo', 0, 0.125);
  f.put('out', 5 * h, 1); f.put('bo', 5, -0.125);
  const values = Array<number>(16).fill(0), mask = Array<boolean>(16).fill(false);
  values[0] = 0.5; values[1] = 0.25; values[2] = 0.75; mask.fill(true, 0, 3);
  return { weights: load(f), input: frame({ values, mask }) };
}
function scalarEvent(previous: readonly [number, number], elapsed: number): [number, number] {
  const d0 = Math.fround(previous[0] * Math.exp(-elapsed / 1000)), d1 = Math.fround(previous[1] * Math.exp(-elapsed / 2000));
  const reset = logistic(0.25 * 0.25 + 0.25 + 0.5 * d1);
  const update = logistic(-0.5 * 0.75 - 0.25 + 0.25 * d0);
  const candidate = Math.tanh(1.5 * 0.5 + 0.25 + reset * (-2 * d1 + 0.75));
  return [Math.fround((1 - update) * candidate + update * d0), Math.fround(0.5 * Math.tanh(-0.5 + 0.5 * 0.25) + 0.5 * d1)];
}
function checkReadout(result: AffectResult, hidden: readonly [number, number]) {
  const { predictions } = available(result);
  near(predictions[0]!, logistic(hidden[0] - 0.5 * hidden[1] + 0.125));
  near(predictions[5]!, 2 * logistic(hidden[0] - 0.125) - 1);
  for (let i = 0; i < 16; i++) if (i !== 0 && i !== 5) assert.equal(predictions[i], i === 11 ? 0 : 0.5);
}

test('event uses row-major r/z/n gates and resets hidden candidate bias after its affine', () => {
  const { weights, input } = twoUnits(), network = createAffectNetwork(weights);
  const first = scalarEvent([0, 0], 0); checkReadout(network.step(input), first);
  checkReadout(network.step({ ...input, elapsedMs: 1000 }), scalarEvent(first, 1000));
});

test('tick only decays latent; it neither applies current inputs nor replays a previous event', () => {
  const { weights, input } = twoUnits(), network = createAffectNetwork(weights), first = scalarEvent([0, 0], 0);
  checkReadout(network.step(input), first);
  for (let i = 0; i < 3; i++) checkReadout(network.step(frame({ event: false })), first);
  const changed = frame({ values: Array<number>(16).fill(1), mask: Array<boolean>(16).fill(true), event: false, elapsedMs: 1000 });
  const decayed: [number, number] = [Math.fround(first[0] * Math.exp(-1)), Math.fround(first[1] * Math.exp(-0.5))];
  checkReadout(network.step(changed), decayed);
  checkReadout(createAffectNetwork(weights).step(changed), [0, 0]);
  checkReadout(network.step(frame({ event: false, elapsedMs: Number.MAX_SAFE_INTEGER })), [0, 0]);
});

test('elapsed is since last advance: divided ticks then an event agree within float32 rounding', () => {
  const { weights, input } = twoUnits(), split = createAffectNetwork(weights), single = createAffectNetwork(weights);
  split.step(input); single.step(input);
  split.step(frame({ event: false, elapsedMs: 400 })); split.step(frame({ event: false, elapsedMs: 600 }));
  const a = available(split.step({ ...input, elapsedMs: 200 }));
  const b = available(single.step({ ...input, elapsedMs: 1200 }));
  for (let i = 0; i < 16; i++) near(a.predictions[i]!, b.predictions[i]!);
});

test('inputs concatenate values then masks then logarithmic ages, with hour saturation only on ages', () => {
  const f = synthetic(); f.put('ih', 16 * 48 + 4, 4); f.put('ih', 16 * 48 + 20, 2);
  f.put('ih', 16 * 48 + 36, 3); f.put('out', 0, 1);
  const weights = load(f);
  for (const [present, age] of [[true, 0], [true, 3_600_000], [true, Number.MAX_SAFE_INTEGER],
    [true, Math.expm1(0.5 * Math.log1p(3_600_000))], [false, 0], [false, 3_600_000]] as const) {
    const values = Array<number>(16).fill(0), mask = Array<boolean>(16).fill(false), agesMs = Array<number>(16).fill(0);
    values[4] = present ? 0.5 : 0; mask[4] = present; agesMs[4] = age;
    const normalized = Math.fround(Math.min(1, Math.log1p(age) / Math.log1p(3_600_000)));
    const hidden = Math.fround(0.5 * Math.tanh((present ? 4 : 0) + 3 * normalized));
    near(available(createAffectNetwork(weights).step(frame({ values, mask, agesMs }))).predictions[0]!, logistic(hidden));
  }
});

test('valid valence extremes, fractional times and saturated finite weights still give bounded predictions', () => {
  const f = synthetic(); f.put('bi', 16, 3e38); f.put('out', 0, 3e38); f.put('bo', 1, -3e38);
  f.put('bo', 5, 3e38); f.put('bo', 11, -3e38);
  const values = Array<number>(16).fill(1), agesMs = Array<number>(16).fill(0.5); values[5] = -1; values[11] = -1;
  const result = available(createAffectNetwork(load(f)).step(frame({ values, mask: Array<boolean>(16).fill(true), agesMs, elapsedMs: 0.25 })));
  assert.equal(result.predictions[0], 1); assert.equal(result.predictions[1], 0);
  assert.equal(result.predictions[5], 1); assert.equal(result.predictions[11], -1);
  for (let i = 0; i < 16; i++) {
    assert.ok(Number.isFinite(result.predictions[i]));
    assert.ok(result.predictions[i]! >= (i === 5 || i === 11 ? -1 : 0) && result.predictions[i]! <= 1);
  }
});

test('results and copied caller frames do not mutate stored latent or older predictions', () => {
  const { weights, input } = twoUnits(), network = createAffectNetwork(weights);
  const values = [...input.values], mask = [...input.mask], agesMs = [...input.agesMs];
  const first = available(network.step({ ...input, values, mask, agesMs })), saved = [...first.predictions];
  values.fill(NaN); mask.fill(false); agesMs.fill(-1);
  checkReadout(network.step(frame({ event: false })), scalarEvent([0, 0], 0));
  assert.deepEqual(first.predictions, saved);
  assert.throws(() => Reflect.apply(Array.prototype.push, first.predictions, [123]), TypeError);
  network.reset(); assert.deepEqual(first.predictions, saved);
});

test('invalid frame shapes, values, masks and times clear latent and latch until explicit reset', () => {
  const { weights, input } = twoUnits();
  const bad: unknown[] = [null, undefined, [], Object.create(frame()), { ...frame(), extra: true },
    { ...frame(), event: 1 }, { ...frame(), event: 'false' }, { ...frame(), values: new Float32Array(16) },
    { ...frame(), values: Array(16) }, { ...frame(), values: Array<number>(15).fill(0) },
    { ...frame(), mask: Array<number>(16).fill(0) }, { ...frame(), agesMs: Array<number>(17).fill(0) }];
  for (const name of ['values', 'mask', 'agesMs', 'elapsedMs', 'event']) {
    const missing: Record<string, unknown> = { ...frame() }; delete missing[name]; bad.push(missing);
  }
  for (const value of [-1, NaN, Infinity, Number.MAX_SAFE_INTEGER + 1, '0']) {
    bad.push({ ...frame(), elapsedMs: value });
    const agesMs: unknown[] = Array<number>(16).fill(0); agesMs[3] = value; bad.push({ ...frame(), agesMs });
  }
  for (const value of [-0.01, 1.01, NaN, Infinity, '0']) {
    const values: unknown[] = Array<number>(16).fill(0), mask = Array<boolean>(16).fill(true);
    values[2] = value; bad.push({ ...frame(), values, mask });
  }
  for (const index of [5, 11]) for (const value of [-1.01, 1.01]) {
    const values = Array<number>(16).fill(0); values[index] = value;
    bad.push(frame({ values, mask: Array<boolean>(16).fill(true) }));
  }
  const missingNonzero = Array<number>(16).fill(0); missingNonzero[4] = 0.5;
  bad.push(frame({ values: missingNonzero }));
  const extra = Object.assign(Array<number>(16).fill(0), { extra: true }); bad.push({ ...frame(), values: extra });
  const symbol = Object.assign(Array<number>(16).fill(0), { [Symbol('extra')]: true }); bad.push({ ...frame(), values: symbol });
  const nonEnumerable = Array<number>(16).fill(0); Object.defineProperty(nonEnumerable, '0', { enumerable: false });
  bad.push({ ...frame(), values: nonEnumerable });
  bad.push(Object.defineProperty({ ...frame() }, 'event', { enumerable: false }));
  for (const item of bad) {
    const network = createAffectNetwork(weights); network.step(input);
    assert.deepEqual(stepUnknown(network, item), { status: 'unavailable', reason: 'invalid-frame' });
    assert.deepEqual(network.step(input), { status: 'unavailable', reason: 'faulted' });
    network.reset(); checkReadout(network.step(frame({ event: false })), [0, 0]);
    checkReadout(network.step(input), scalarEvent([0, 0], 0));
  }
});

test('frame and array accessors/proxies never run, including on an already faulted network', () => {
  const { weights, input } = twoUnits(); let calls = 0;
  const trap = () => { calls++; throw new Error('caller'); };
  const proxy = new Proxy({ ...input }, { get: trap, ownKeys: trap, getPrototypeOf: trap });
  const getter = Object.defineProperty({ ...input }, 'elapsedMs', { get: trap });
  const arrayGetter = Array<number>(16).fill(0); Object.defineProperty(arrayGetter, '0', { get: trap });
  const arrayProxy = new Proxy(Array<number>(16).fill(0), { get: trap, ownKeys: trap, getPrototypeOf: trap });
  const revoked = Proxy.revocable({ ...input }, {}); revoked.revoke();
  for (const item of [proxy, getter, { ...input, values: arrayGetter }, { ...input, values: arrayProxy }, revoked.proxy]) {
    const network = createAffectNetwork(weights); network.step(input);
    assert.deepEqual(stepUnknown(network, item), { status: 'unavailable', reason: 'invalid-frame' });
    assert.deepEqual(stepUnknown(network, proxy), { status: 'unavailable', reason: 'faulted' });
    network.reset(); checkReadout(network.step(frame({ event: false })), [0, 0]);
  }
  assert.equal(calls, 0);
});

test('numeric failure clears latent, returns no predictions and latches until reset', t => {
  const { weights, input } = twoUnits(), network = createAffectNetwork(weights);
  network.step(input);
  t.mock.method(Math, 'tanh', () => NaN);
  try { assert.deepEqual(network.step(input), { status: 'unavailable', reason: 'numeric-fault' }); }
  finally { t.mock.restoreAll(); }
  assert.deepEqual(network.step(frame({ event: false })), { status: 'unavailable', reason: 'faulted' });
  network.reset(); checkReadout(network.step(frame({ event: false })), [0, 0]);
  checkReadout(network.step(input), scalarEvent([0, 0], 0));
});

test('reset and close isolate network instances; close is absorbing and never inspects new input', () => {
  const { weights, input } = twoUnits(), a = createAffectNetwork(weights), b = createAffectNetwork(weights);
  a.step(input); b.step(input); a.reset();
  checkReadout(a.step(frame({ event: false })), [0, 0]);
  checkReadout(b.step(frame({ event: false })), scalarEvent([0, 0], 0));
  a.close(); a.reset(); a.close(); let calls = 0;
  const hostile = new Proxy({}, { get() { calls++; throw new Error('caller'); } });
  assert.deepEqual(stepUnknown(a, hostile), { status: 'unavailable', reason: 'closed' });
  checkReadout(b.step(frame({ event: false })), scalarEvent([0, 0], 0));
  checkReadout(createAffectNetwork(weights).step(frame({ event: false })), [0, 0]);
  assert.equal(inspectAffectWeights(weights).hiddenSize, 8); assert.equal(calls, 0);
});
