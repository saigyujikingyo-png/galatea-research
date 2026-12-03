import assert from 'node:assert/strict';
import { createHash } from 'node:crypto';
import { test } from 'node:test';
import { createAffectNetwork, inspectAffectWeights, loadAffectWeights } from '../src/affect-network.ts';

// Independent, synthetic numerical fixtures derived from the frozen format and
// GRUCell equations. No production tensor decoder or recurrent helper is reused.
const FEATURES = 16;
const INPUTS = 48;
const TOLERANCE = 2e-6;
type Step = { values: number[]; mask: boolean[]; agesMs: number[]; elapsedMs: number; event: boolean };
type Gate = { input: number[][]; recurrent: number[][]; inputBias: number[]; recurrentBias: number[] };
type Fixture = { hiddenSize: number; reset: Gate; update: Gate; candidate: Gate;
  tauMs: number[]; readout: number[][]; outputBias: number[] };
type Network = ReturnType<typeof createAffectNetwork>;
type Result = ReturnType<Network['step']>;

const vector = (n: number, value = 0): number[] => Array.from({ length: n }, () => value);
const matrix = (rows: number, columns: number): number[][] => Array.from({ length: rows }, () => vector(columns));
const sigmoid = (value: number): number => 1 / (1 + Math.exp(-value));
const dot = (left: readonly number[], right: readonly number[]): number =>
  left.reduce((sum, value, index) => sum + value * right[index]!, 0);
const sha256 = (bytes: Uint8Array): string => createHash('sha256').update(bytes).digest('hex');

function zeroFixture(hiddenSize = 8): Fixture {
  const gate = (): Gate => ({ input: matrix(hiddenSize, INPUTS), recurrent: matrix(hiddenSize, hiddenSize),
    inputBias: vector(hiddenSize), recurrentBias: vector(hiddenSize) });
  return { hiddenSize, reset: gate(), update: gate(), candidate: gate(), tauMs: vector(hiddenSize, 1000),
    readout: matrix(FEATURES, hiddenSize), outputBias: vector(FEATURES) };
}

function denseFixture(hiddenSize = 8): Fixture {
  const fixture = zeroFixture(hiddenSize);
  // Dyadic fractions are exactly representable in the float32 file. Distinct
  // row, column and gate coefficients expose transposition and gate-order bugs.
  [fixture.reset, fixture.update, fixture.candidate].forEach((gate, g) => {
    gate.input = gate.input.map((row, r) => row.map((_, c) => ((13 * (r + 1) + 7 * (c + 1) + g * 11) % 31 - 15) / 128));
    gate.recurrent = gate.recurrent.map((row, r) => row.map((_, c) => ((5 * (r + 1) + 11 * (c + 1) + g * 7) % 23 - 11) / 64));
    gate.inputBias = gate.inputBias.map((_, r) => ((3 * r + 5 * g) % 9 - 4) / 32);
    gate.recurrentBias = gate.recurrentBias.map((_, r) => ((7 * r + 3 * g) % 13 - 6) / 16);
  });
  fixture.tauMs = fixture.tauMs.map((_, i) => 1000 * (i + 1));
  fixture.readout = fixture.readout.map((row, r) => row.map((_, c) => ((5 * r + 3 * c + 2) % 17 - 8) / 8));
  fixture.outputBias = fixture.outputBias.map((_, i) => (i % 5 - 2) / 16);
  return fixture;
}

function encode(fixture: Fixture) {
  const gates = [fixture.reset, fixture.update, fixture.candidate];
  const floats = [
    ...gates.flatMap(gate => gate.input.flat()),
    ...gates.flatMap(gate => gate.recurrent.flat()),
    ...gates.flatMap(gate => gate.inputBias),
    ...gates.flatMap(gate => gate.recurrentBias),
    ...fixture.tauMs, ...fixture.readout.flat(), ...fixture.outputBias,
  ];
  const bytes = new Uint8Array(floats.length * 4);
  const view = new DataView(bytes.buffer);
  floats.forEach((value, index) => view.setFloat32(index * 4, value, true));
  const digest = sha256(bytes);
  const manifest = { format: 'affect-leaky-gru-v1', featureSchema: 'affect-feature16-v1',
    hiddenSize: fixture.hiddenSize, weightsSha256: digest };
  return { bytes, digest, manifest };
}

function instantiate(fixture: Fixture) {
  const encoded = encode(fixture);
  return { ...encoded, network: createAffectNetwork(loadAffectWeights(encoded.manifest, encoded.bytes, encoded.digest)) };
}

function step(overrides: Partial<Step> = {}): Step {
  return { values: vector(FEATURES), mask: Array.from({ length: FEATURES }, () => false),
    agesMs: vector(FEATURES), elapsedMs: 0, event: true, ...overrides };
}

function variedStep(index: number, overrides: Partial<Step> = {}): Step {
  const mask = Array.from({ length: FEATURES }, (_, i) => (i + index) % 4 !== 0);
  return step({
    values: Array.from({ length: FEATURES }, (_, i) => !mask[i] ? 0 : i === 5 || i === 11
      ? ((i + index * 2) % 9 - 4) / 4 : ((i * 3 + index) % 9) / 8),
    mask,
    agesMs: Array.from({ length: FEATURES }, (_, i) => [0, 1, 37, 999, 60_000, 3_600_000, 7_200_000][(i + index) % 7]!),
    elapsedMs: [0, 137, 2000, 19, 891][index % 5]!, ...overrides,
  });
}

function readout(fixture: Fixture, hidden: readonly number[]): number[] {
  return fixture.readout.map((row, i) => {
    const probability = sigmoid(dot(row, hidden) + fixture.outputBias[i]!);
    return i === 5 || i === 11 ? 2 * probability - 1 : probability;
  });
}

function scalarStep(fixture: Fixture, previous: readonly number[], input: Step) {
  const beforeEvent = previous.map((value, i) => value * Math.exp(-input.elapsedMs / fixture.tauMs[i]!));
  let hidden = beforeEvent;
  if (input.event) {
    const encodedInput = [
      ...input.values.map((value, i) => input.mask[i] ? value : 0),
      ...input.mask.map(value => value ? 1 : 0),
      ...input.agesMs.map(value => Math.min(Math.log1p(value) / Math.log1p(3_600_000), 1)),
    ];
    const inputTerm = (gate: Gate, i: number) => dot(gate.input[i]!, encodedInput) + gate.inputBias[i]!;
    const stateTerm = (gate: Gate, i: number) => dot(gate.recurrent[i]!, beforeEvent) + gate.recurrentBias[i]!;
    hidden = beforeEvent.map((old, i) => {
      const reset = sigmoid(inputTerm(fixture.reset, i) + stateTerm(fixture.reset, i));
      const update = sigmoid(inputTerm(fixture.update, i) + stateTerm(fixture.update, i));
      const candidate = Math.tanh(inputTerm(fixture.candidate, i) + reset * stateTerm(fixture.candidate, i));
      return update * old + (1 - update) * candidate;
    });
  }
  return { hidden, prediction: readout(fixture, hidden) };
}

function available(result: Result): Extract<Result, { status: 'available' }> {
  assert.equal(result.status, 'available', 'valid synthetic input must produce an available prediction');
  if (result.status !== 'available') throw new Error('unavailable prediction');
  assert.equal(result.predictions.length, FEATURES);
  return result;
}

const prediction = (result: Result): readonly number[] => available(result).predictions;

function assertClose(actual: readonly number[], expected: readonly number[], message = '', tolerance = TOLERANCE): void {
  assert.equal(actual.length, expected.length, message);
  actual.forEach((value, i) => {
    assert.ok(Number.isFinite(value), `${message}: output ${i} must be finite`);
    assert.ok(Math.abs(value - expected[i]!) <= tolerance,
      `${message}: output ${i}, actual=${value}, expected=${expected[i]}, tolerance=${tolerance}`);
  });
}

test('hand-calculated asymmetric two-state GRU uses r/z/n order and reset-after recurrent bias', () => {
  const fixture = zeroFixture();
  fixture.reset.inputBias[0] = -0.25; fixture.reset.recurrentBias[0] = 0.5;
  fixture.reset.inputBias[1] = 0.75; fixture.reset.recurrentBias[1] = -0.25;
  fixture.update.inputBias[0] = 0.5; fixture.update.recurrentBias[0] = 0.25;
  fixture.update.inputBias[1] = -0.5; fixture.update.recurrentBias[1] = 0.125;
  fixture.candidate.inputBias[0] = 0.5; fixture.candidate.recurrentBias[0] = -0.75;
  fixture.candidate.inputBias[1] = -0.25; fixture.candidate.recurrentBias[1] = 0.5;
  fixture.reset.recurrent[0]!.splice(0, 2, 0.25, -0.5);
  fixture.reset.recurrent[1]!.splice(0, 2, 0.375, 0.125);
  fixture.update.recurrent[0]!.splice(0, 2, -0.25, 0.625);
  fixture.update.recurrent[1]!.splice(0, 2, 0.5, -0.125);
  fixture.candidate.recurrent[0]!.splice(0, 2, 0.75, -0.375);
  fixture.candidate.recurrent[1]!.splice(0, 2, 0.25, 0.5);
  fixture.tauMs[1] = 2000;
  fixture.readout[0]![0] = 1; fixture.readout[1]![1] = 1;
  fixture.readout[5]!.splice(0, 2, 1, -0.5);
  fixture.readout[11]!.splice(0, 2, -0.25, 0.75);
  const { network } = instantiate(fixture);
  try {
    // Explicit two-neuron arithmetic deliberately does not call scalarStep.
    const h0 = (1 - sigmoid(0.75)) * Math.tanh(0.5 - 0.75 * sigmoid(0.25));
    const h1 = (1 - sigmoid(-0.375)) * Math.tanh(-0.25 + 0.5 * sigmoid(0.5));
    const expected = (a: number, b: number) => {
      const values = vector(FEATURES, 0.5);
      values[0] = sigmoid(a); values[1] = sigmoid(b);
      values[5] = 2 * sigmoid(a - 0.5 * b) - 1;
      values[11] = 2 * sigmoid(-0.25 * a + 0.75 * b) - 1;
      return values;
    };
    assertClose(prediction(network.step(step())), expected(h0, h1), 'first event');
    const a = h0 * Math.exp(-0.5), b = h1 * Math.exp(-0.25);
    const r0 = sigmoid(0.25 + 0.25 * a - 0.5 * b);
    const r1 = sigmoid(0.5 + 0.375 * a + 0.125 * b);
    const z0 = sigmoid(0.75 - 0.25 * a + 0.625 * b);
    const z1 = sigmoid(-0.375 + 0.5 * a - 0.125 * b);
    const next0 = z0 * a + (1 - z0) * Math.tanh(0.5 + r0 * (-0.75 + 0.75 * a - 0.375 * b));
    const next1 = z1 * b + (1 - z1) * Math.tanh(-0.25 + r1 * (0.5 + 0.25 * a + 0.5 * b));
    assertClose(prediction(network.step(step({ elapsedMs: 500 }))), expected(next0, next1), 'second event after leak');
  } finally { network.close(); }
});

for (const hiddenSize of [8, 16]) {
  test(`dense H=${hiddenSize} multi-event predictions match an independent scalar reference`, () => {
    const fixture = denseFixture(hiddenSize);
    const { network, digest, bytes } = instantiate(fixture);
    let hidden = vector(hiddenSize);
    try {
      for (let i = 0; i < 9; i++) {
        const input = variedStep(i, { event: i !== 3 && i !== 7 });
        const reference = scalarStep(fixture, hidden, input);
        hidden = reference.hidden;
        const result = available(network.step(input));
        assertClose(prediction(result), reference.prediction, `step ${i}`);
        assert.equal(result.modelDigest, digest);
        assert.equal(result.parameterCount, 3 * hiddenSize ** 2 + 167 * hiddenSize + 16);
        assert.equal(result.parameterCount * 4, bytes.byteLength);
      }
    } finally { network.close(); }
  });
}

test('identical present input retains a measurable distinction between different histories', () => {
  const fixture = denseFixture();
  const left = instantiate(fixture).network, right = instantiate(fixture).network;
  try {
    const earlierLeft = variedStep(1), earlierRight = variedStep(4);
    left.step(earlierLeft); right.step(earlierRight);
    const present = variedStep(2);
    const leftResult = prediction(left.step(present)), rightResult = prediction(right.step(present));
    const leftReference = scalarStep(fixture, scalarStep(fixture, vector(8), earlierLeft).hidden, present);
    const rightReference = scalarStep(fixture, scalarStep(fixture, vector(8), earlierRight).hidden, present);
    assertClose(leftResult, leftReference.prediction);
    assertClose(rightResult, rightReference.prediction);
    assert.ok(leftResult.some((value, i) => Math.abs(value - rightResult[i]!) > 1e-4), 'history must affect the readout');
  } finally { left.close(); right.close(); }
});

test('quiet ticks have the analytic exponential semigroup and never apply input or GRU biases', () => {
  const fixture = denseFixture();
  fixture.tauMs[0] = 1000; fixture.tauMs[7] = 3_600_000;
  const large = instantiate(fixture).network, divided = instantiate(fixture).network;
  try {
    const zero = vector(8);
    assertClose(prediction(large.step(variedStep(1, { event: false, elapsedMs: 5000 }))), readout(fixture, zero),
      'quiet zero state cannot acquire event biases');
    const event = variedStep(2, { elapsedMs: 0 });
    large.step(event); divided.step(event);
    const afterEvent = scalarStep(fixture, zero, event).hidden;
    const afterQuiet = afterEvent.map((value, i) => value * Math.exp(-12_345 / fixture.tauMs[i]!));
    const expected = readout(fixture, afterQuiet);
    const once = prediction(large.step(variedStep(3, { event: false, elapsedMs: 12_345 })));
    let many: readonly number[] = [];
    for (let i = 0; i < 15; i++) many = prediction(divided.step(variedStep(i, { event: false, elapsedMs: 823 })));
    assertClose(once, expected, 'one quiet interval');
    assertClose(many, expected, 'partitioned quiet interval');
    assertClose(many, once, 'quiet partition invariance');
    assertClose(prediction(large.step(variedStep(8, { event: false, elapsedMs: 0 }))), once, 'zero duration tick');
    const nextEvent = variedStep(4, { elapsedMs: 731 });
    const afterNextEvent = scalarStep(fixture, afterQuiet, nextEvent).prediction;
    assertClose(prediction(large.step(nextEvent)), afterNextEvent, 'event leaks only its own remaining interval');
    assertClose(prediction(divided.step(nextEvent)), afterNextEvent, 'prior quiet ticks are not leaked a second time');
  } finally { large.close(); divided.close(); }
});

test('a known zero is distinguishable from unknown zero through the observation mask', () => {
  const fixture = zeroFixture();
  fixture.candidate.input[0]![16] = 1; // Feature zero's observation mask, not its value.
  fixture.candidate.input[1]![0] = 1;
  fixture.readout[0]![0] = 1; fixture.readout[1]![1] = 1;
  const known = instantiate(fixture).network, missing = instantiate(fixture).network;
  try {
    const knownZero = step(); knownZero.mask[0] = true;
    const observed = prediction(known.step(knownZero));
    const unknown = prediction(missing.step(step()));
    assertClose([observed[0]!], [sigmoid(0.5 * Math.tanh(1))]);
    assert.equal(unknown[0], 0.5);
    assert.equal(observed[1], 0.5, 'an actual zero must remain zero in the value channel');
  } finally { known.close(); missing.close(); }
});

test('age channels use log1p normalization and saturate at one hour', () => {
  const fixture = zeroFixture();
  fixture.candidate.input[0]![32 + 4] = 1;
  fixture.readout[0]![0] = 1;
  for (const age of [0, 1, 999, 3_600_000, 7_200_000]) {
    const { network } = instantiate(fixture);
    try {
      const input = step(); input.mask[4] = true; input.agesMs[4] = age;
      const normalized = Math.min(Math.log1p(age) / Math.log1p(3_600_000), 1);
      assertClose([prediction(network.step(input))[0]!], [sigmoid(0.5 * Math.tanh(normalized))], `age ${age}`);
    } finally { network.close(); }
  }
});

test('zero readout is neutral and only indices 5 and 11 use the signed sigmoid range', () => {
  const fixture = zeroFixture();
  const neutral = instantiate(fixture).network;
  try {
    assert.deepEqual(prediction(neutral.step(step({ event: false }))),
      Array.from({ length: FEATURES }, (_, i) => i === 5 || i === 11 ? 0 : 0.5));
  } finally { neutral.close(); }
  fixture.outputBias = Array.from({ length: FEATURES }, (_, i) => i % 2 === 0 ? 20 : -20);
  fixture.outputBias[11] = 20;
  const saturated = instantiate(fixture).network;
  try {
    const values = prediction(saturated.step(step({ event: false })));
    values.forEach((value, i) => assert.ok(value >= (i === 5 || i === 11 ? -1 : 0) && value <= 1));
    assert.ok(values[5]! < -0.99); assert.ok(values[11]! > 0.99);
    assertClose(values, readout(fixture, vector(8)));
  } finally { saturated.close(); }
});

test('loaded weights own their byte snapshot and two networks own separate hidden states', () => {
  const fixture = denseFixture();
  const encoded = encode(fixture);
  const padded = new Uint8Array(encoded.bytes.length + 10); padded.fill(0xa5); padded.set(encoded.bytes, 3);
  const byteView = padded.subarray(3, 3 + encoded.bytes.length);
  const weights = loadAffectWeights(encoded.manifest, byteView, encoded.digest);
  padded.fill(0);
  encoded.bytes.fill(0);
  encoded.manifest.hiddenSize = 16;
  encoded.manifest.weightsSha256 = 'f'.repeat(64);
  const warm = createAffectNetwork(weights), fresh = createAffectNetwork(weights);
  try {
    warm.step(variedStep(1)); warm.step(variedStep(2));
    const input = variedStep(3);
    const fromZero = scalarStep(fixture, vector(8), input).prediction;
    const result = available(fresh.step(input));
    assertClose(prediction(result), fromZero, 'loaded byte mutation and sibling history must not alter weights');
    assert.equal(result.modelDigest, encoded.digest);
    warm.reset();
    assertClose(prediction(warm.step(input)), fromZero, 'reset removes only the instance history');
  } finally { warm.close(); fresh.close(); }
});

function assertWeightsRejected(manifest: unknown, bytes: Uint8Array, pinnedDigest: string): void {
  assert.throws(() => loadAffectWeights(manifest, bytes, pinnedDigest), { code: 'AFFECT_WEIGHTS_INVALID' });
}

test('loader binds the manifest and bytes to the independently supplied digest', () => {
  const { manifest, bytes, digest } = encode(denseFixture());
  const otherDigest = digest[0] === '0' ? `1${digest.slice(1)}` : `0${digest.slice(1)}`;
  assertWeightsRejected(manifest, bytes, otherDigest);
  assertWeightsRejected({ ...manifest, weightsSha256: otherDigest }, bytes, digest);
  const changed = bytes.slice(); changed[0] = changed[0]! ^ 1;
  assertWeightsRejected(manifest, changed, digest);
  assertWeightsRejected({ ...manifest, weightsSha256: sha256(changed) }, changed, digest);
  for (const badDigest of ['not-a-digest', digest.slice(1), 'g'.repeat(64)]) {
    assertWeightsRejected({ ...manifest, weightsSha256: badDigest }, bytes, badDigest);
  }
});

test('loader requires an exact manifest and bounded integral hidden size', () => {
  const { manifest, bytes, digest } = encode(denseFixture());
  const invalid: unknown[] = [
    null, [], { ...manifest, format: 'affect-leaky-gru-v0' },
    { ...manifest, featureSchema: 'affect-feature15-v1' }, { ...manifest, extra: 1 },
    { ...manifest, [Symbol('extra')]: 1 },
    ...[0, -1, 8.5, 1793, Infinity, NaN, '8'].map(hiddenSize => ({ ...manifest, hiddenSize })),
  ];
  for (const key of Object.keys(manifest)) {
    const missing: Record<string, unknown> = { ...manifest }; delete missing[key]; invalid.push(missing);
  }
  for (const candidate of invalid) assertWeightsRejected(candidate, bytes, digest);
});

test('loader rejects truncated or trailing tensor bytes even with a matching new digest', () => {
  const { manifest, bytes } = encode(denseFixture());
  const trailing = new Uint8Array(bytes.length + 4); trailing.set(bytes);
  for (const candidate of [new Uint8Array(), bytes.slice(0, -1), bytes.slice(0, -4), trailing]) {
    const digest = sha256(candidate);
    assertWeightsRejected({ ...manifest, weightsSha256: digest }, candidate, digest);
  }
});

test('loader validates every tensor for nonfinite floats and enforces the tau interval', () => {
  const corruptions: Array<[string, (fixture: Fixture, value: number) => void]> = [
    ['weight_ih', (fixture, value) => { fixture.candidate.input[7]![47] = value; }],
    ['weight_hh', (fixture, value) => { fixture.update.recurrent[7]![7] = value; }],
    ['bias_ih', (fixture, value) => { fixture.reset.inputBias[7] = value; }],
    ['bias_hh', (fixture, value) => { fixture.candidate.recurrentBias[7] = value; }],
    ['tau_ms', (fixture, value) => { fixture.tauMs[7] = value; }],
    ['weight_out', (fixture, value) => { fixture.readout[15]![7] = value; }],
    ['bias_out', (fixture, value) => { fixture.outputBias[15] = value; }],
  ];
  for (const [tensor, corrupt] of corruptions) {
    for (const badFloat of [NaN, Infinity, -Infinity]) {
      const fixture = denseFixture(); corrupt(fixture, badFloat);
      const { manifest, bytes, digest } = encode(fixture);
      assert.throws(() => loadAffectWeights(manifest, bytes, digest), { code: 'AFFECT_WEIGHTS_INVALID' }, tensor);
    }
  }
  for (const badTau of [0, 999, 3_600_001]) {
    const fixture = denseFixture(); fixture.tauMs[7] = badTau;
    const { manifest, bytes, digest } = encode(fixture);
    assertWeightsRejected(manifest, bytes, digest);
  }
});

function trapped<T extends object>(target: T) {
  let calls = 0;
  const trap = (): never => { calls++; throw new Error('untrusted trap executed'); };
  const value = new Proxy(target, { get: trap, ownKeys: trap, getOwnPropertyDescriptor: trap, getPrototypeOf: trap, has: trap });
  return { value, calls: () => calls };
}

test('loader rejects manifest and byte proxies without invoking any trap', () => {
  const { manifest, bytes, digest } = encode(denseFixture());
  const manifestProxy = trapped(manifest), bytesProxy = trapped(bytes);
  assertWeightsRejected(manifestProxy.value, bytes, digest);
  assertWeightsRejected(manifest, bytesProxy.value, digest);
  assert.equal(manifestProxy.calls(), 0); assert.equal(bytesProxy.calls(), 0);
});

test('loader rejects manifest accessors without evaluating them', () => {
  const { manifest, bytes, digest } = encode(denseFixture());
  let getterCalls = 0;
  for (const key of Object.keys(manifest)) {
    const candidate = { ...manifest };
    Object.defineProperty(candidate, key, { enumerable: true, configurable: true,
      get() { getterCalls++; throw new Error('untrusted manifest getter executed'); } });
    assertWeightsRejected(candidate, bytes, digest);
  }
  assert.equal(getterCalls, 0);
});

test('loader rejects SharedArrayBuffer storage despite valid content and a correct digest', () => {
  const { manifest, bytes, digest } = encode(denseFixture());
  const shared = new Uint8Array(new SharedArrayBuffer(bytes.length)); shared.set(bytes);
  assertWeightsRejected(manifest, shared, digest);
});

test('opaque weight metadata is authoritative and caller-declared lookalikes cannot create a network', () => {
  const { manifest, bytes, digest } = encode(denseFixture());
  const weights = loadAffectWeights(manifest, bytes, digest);
  assert.deepEqual(inspectAffectWeights(weights), { sha256: digest, parameterCount: 1544,
    hiddenSize: 8, featureSchema: 'affect-feature16-v1' });
  const forged = { ...manifest, sha256: digest, parameterCount: 1544 } as unknown as typeof weights;
  assert.throws(() => inspectAffectWeights(forged));
  assert.throws(() => createAffectNetwork(forged));
  const proxy = trapped(weights);
  assert.throws(() => inspectAffectWeights(proxy.value));
  assert.throws(() => createAffectNetwork(proxy.value));
  assert.equal(proxy.calls(), 0);
});

function assertFrameFault(input: unknown): void {
  const fixture = denseFixture();
  const { network } = instantiate(fixture);
  try {
    network.step(variedStep(1)); network.step(variedStep(2));
    assert.deepEqual(network.step(input as Step), { status: 'unavailable', reason: 'invalid-frame' });
    assert.deepEqual(network.step(variedStep(3)), { status: 'unavailable', reason: 'faulted' },
      'a later valid frame cannot silently resume a faulted network');
    network.reset();
    assertClose(prediction(network.step(step({ event: false }))), readout(fixture, vector(8)), 'explicit reset clears history');
    const next = variedStep(4);
    assertClose(prediction(network.step(next)), scalarStep(fixture, vector(8), next).prediction, 'explicit recovery');
  } finally { network.close(); }
}

test('malformed frames fault without stale predictions and require explicit reset', () => {
  const badFrames: unknown[] = [null, {}, step({ values: vector(15) }), step({ mask: [] }),
    step({ agesMs: vector(17) }), step({ elapsedMs: -1 }), step({ elapsedMs: NaN }),
    step({ elapsedMs: Infinity }), { ...step(), event: 1 }];
  for (const value of [NaN, Infinity, -Infinity, -0.01, 1.01]) {
    const input = step(); input.mask[0] = true; input.values[0] = value; badFrames.push(input);
  }
  for (const index of [5, 11]) {
    for (const value of [-1.01, 1.01]) {
      const input = step(); input.mask[index] = true; input.values[index] = value; badFrames.push(input);
    }
  }
  const nonzeroUnknown = step(); nonzeroUnknown.values[0] = 0.5; badFrames.push(nonzeroUnknown);
  for (const value of [-1, NaN, Infinity]) {
    const input = step(); input.agesMs[0] = value; badFrames.push(input);
  }
  const badMask = step() as unknown as { mask: unknown[] }; badMask.mask[0] = 1; badFrames.push(badMask);
  const sparse = step(); delete sparse.values[3]; badFrames.push(sparse);
  for (const input of badFrames) assertFrameFault(input);
});

test('frame and nested-array proxies never execute traps', () => {
  const frameProxy = trapped(step());
  assertFrameFault(frameProxy.value); assert.equal(frameProxy.calls(), 0);
  for (const field of ['values', 'mask', 'agesMs'] as const) {
    const input = step(), proxy = trapped(input[field]);
    assertFrameFault({ ...input, [field]: proxy.value });
    assert.equal(proxy.calls(), 0, field);
  }
});

test('frame fields and array accessors never execute getters', () => {
  let getterCalls = 0;
  for (const field of ['values', 'mask', 'agesMs', 'elapsedMs', 'event'] as const) {
    const input = step();
    Object.defineProperty(input, field, { enumerable: true, configurable: true,
      get() { getterCalls++; throw new Error('untrusted frame getter executed'); } });
    assertFrameFault(input);
  }
  for (const field of ['values', 'mask', 'agesMs'] as const) {
    const input = step();
    Object.defineProperty(input[field], '3', { enumerable: true, configurable: true,
      get() { getterCalls++; throw new Error('untrusted element getter executed'); } });
    assertFrameFault(input);
  }
  assert.equal(getterCalls, 0);
});

test('close is terminal and reset cannot restore a closed network', () => {
  const { network } = instantiate(denseFixture());
  network.step(variedStep(1));
  network.close(); network.close();
  assert.deepEqual(network.step(variedStep(2)), { status: 'unavailable', reason: 'closed' });
  network.reset();
  assert.deepEqual(network.step(variedStep(3)), { status: 'unavailable', reason: 'closed' });
});
