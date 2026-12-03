import assert from 'node:assert/strict';
import { createHash } from 'node:crypto';
import { test } from 'node:test';
import { createAffectNetwork, inspectAffectWeights, loadAffectWeights } from '../src/affect-network.ts';
import type { AffectFrame, AffectResult } from '../src/affect-network.ts';

const FORMAT = 'affect-held-history-observation-flow-v1', OLD = 'affect-held-observation-flow-v1';
const H = 8, BASE = 752;
type Tensor = 'input' | 'inputBias' | 'context' | 'contextBias' | 'target' | 'targetBias'
  | 'rate' | 'rateBias' | 'out' | 'outBias' | 'U' | 'V' | 'dt' | 'bias';
function fixture() {
  const sizes: Record<Tensor, number> = { input: H * 48, inputBias: H, context: H * H, contextBias: H,
    target: H * H, targetBias: H, rate: H * H, rateBias: H, out: 16 * H, outBias: 16,
    U: H * 8, V: 8 * H, dt: 8, bias: 8 };
  const offsets = {} as Record<Tensor, number>; let count = 0;
  for (const key of Object.keys(sizes) as Tensor[]) { offsets[key] = count; count += sizes[key]; }
  const bytes = new Uint8Array(count * 4), view = new DataView(bytes.buffer);
  const put = (key: Tensor, i: number, value: number) => {
    assert(i >= 0 && i < sizes[key]); view.setFloat32((offsets[key] + i) * 4, value, true);
  };
  return { bytes, put, count };
}
function signed(bytes: Uint8Array, format = FORMAT) {
  const digest = createHash('sha256').update(bytes).digest('hex');
  const manifest = { format, featureSchema: 'affect-feature16-v1', hiddenSize: H, weightsSha256: digest };
  return { digest, manifest, load: () => loadAffectWeights(manifest, bytes, digest) };
}
const frame = (changes: Partial<AffectFrame> = {}): AffectFrame => ({ values: Array<number>(16).fill(0),
  mask: Array<boolean>(16).fill(false), agesMs: Array<number>(16).fill(0), elapsedMs: 0, event: true, ...changes });
function observed(value = .4, elapsedMs = 0): AffectFrame {
  const values = Array<number>(16).fill(0), mask = Array<boolean>(16).fill(false);
  values[0] = value; mask[0] = true; return frame({ values, mask, elapsedMs });
}
function available(result: AffectResult): readonly number[] {
  assert.equal(result.status, 'available'); if (result.status !== 'available') assert.fail(); return result.predictions;
}
const sigmoid = (x: number) => 1 / (1 + Math.exp(-x));
const near = (a: number, b: number, tolerance = 2e-6) => assert(Number.isFinite(a) && Math.abs(a - b) <= tolerance, `${a} vs ${b}`);
function scalar() {
  const f = fixture(), tau = 100_000;
  for (let i = 0; i < H; i++) {
    f.put('input', i * 48, .7); f.put('targetBias', i, Math.atanh(.7));
    f.put('rateBias', i, Math.log((tau - 1000) / (3_600_000 - tau)));
  }
  f.put('out', 0, 1); f.put('U', 0, 1); f.put('V', 0, 1); f.put('dt', 0, 1);
  return f;
}

test('rank eight format is exact, additive, independently hashed and never padded', () => {
  const f = fixture(), s = signed(f.bytes);
  assert.equal(f.count, 896); assert.equal(inspectAffectWeights(s.load()).parameterCount, 896);
  assert.equal(3 * 600 ** 2 + 84 * 600 + 32, 1_130_432); // algebra only
  assert.throws(() => signed(f.bytes, OLD).load());
  assert.throws(() => signed(f.bytes.subarray(0, BASE * 4)).load());
  assert.throws(() => signed(new Uint8Array(f.bytes.length + 4)).load());
  assert.throws(() => loadAffectWeights(s.manifest, f.bytes, '0'.repeat(64)));
  assert.throws(() => loadAffectWeights({ ...s.manifest, rank: 8 }, f.bytes, s.digest));
  f.put('V', 0, NaN); assert.throws(() => signed(f.bytes).load());
  assert.equal(inspectAffectWeights(signed(new Uint8Array(BASE * 4), OLD).load()).parameterCount, BASE);
});

test('zero U matches old format forward while its original bytes and behavior remain separate', () => {
  const f = scalar(); f.put('U', 0, 0);
  const old = createAffectNetwork(signed(f.bytes.subarray(0, BASE * 4), OLD).load());
  const current = createAffectNetwork(signed(f.bytes).load());
  for (const input of [observed(.1), frame({ event: false, elapsedMs: 500 }), observed(.8, 1000),
    frame({ elapsedMs: 3000 }), observed(.4), frame({ event: false, elapsedMs: 600000 })]) {
    const a = available(old.step(input)), b = available(current.step(input));
    a.forEach((v, i) => near(v, b[i]!));
  }
  old.close(); current.close();
});

test('same current observation uses distinct advanced history and first event uses pre-encoding h', () => {
  const f = scalar(), weights = signed(f.bytes).load();
  for (const firstValue of [.1, .9]) {
    const network = createAffectNetwork(weights), initial = Math.tanh(.7 * firstValue);
    const first = available(network.step(observed(firstValue)));
    near(first[0]!, sigmoid(.7 + (initial - .7) * Math.exp(-15000 / 100000)));
    const before = .7 + (initial - .7) * Math.exp(-1250.125 / 100000);
    const rate = Math.log((100000 - 1000) / (3600000 - 100000)) + Math.tanh(before + Math.log1p(1.250125));
    const tau = 1000 + 3599000 * sigmoid(rate);
    const actual = available(network.step(observed(.4, 1250.125)));
    near(actual[0]!, sigmoid(.7 + (before - .7) * Math.exp(-15000 / tau)));
    network.close();
  }
});

test('quiet partitions and all-missing events retain accumulated physical observation time', () => {
  const weights = signed(scalar().bytes).load();
  const once = createAffectNetwork(weights); once.step(observed(.1));
  const expected = available(once.step(observed(.8, 1250.125)));
  for (const parts of [[1250], [1000, 250], [500, 500, 250]]) {
    const split = createAffectNetwork(weights); split.step(observed(.1));
    for (const [i, elapsedMs] of parts.entries()) available(split.step(frame({ elapsedMs, event: i % 2 === 0 })));
    const actual = available(split.step(observed(.8, .125)));
    actual.forEach((v, i) => near(v, expected[i]!)); split.close();
  }
  once.close();
});

test('clock overflow faults without renewal and confidence observation resets clock; reset and close clear it', () => {
  const weights = signed(scalar().bytes).load(), network = createAffectNetwork(weights);
  available(network.step(frame({ elapsedMs: Number.MAX_SAFE_INTEGER, event: false })));
  assert.deepEqual(network.step(frame({ elapsedMs: 1 })), { status: 'unavailable', reason: 'numeric-fault' });
  assert.deepEqual(network.step(observed()), { status: 'unavailable', reason: 'faulted' });
  network.reset(); available(network.step(frame({ elapsedMs: Number.MAX_SAFE_INTEGER, event: false })));
  const values = Array<number>(16).fill(0), mask = Array<boolean>(16).fill(false); values[6] = .8; mask[6] = true;
  available(network.step(frame({ values, mask })));
  available(network.step(frame({ elapsedMs: 1, event: false })));
  network.reset();
  const fresh = createAffectNetwork(weights);
  assert.deepEqual(available(network.step(observed(.4))), available(fresh.step(observed(.4))));
  network.close(); network.reset();
  assert.deepEqual(network.step(observed()), { status: 'unavailable', reason: 'closed' }); fresh.close();
});

test('history intermediates reject f32 overflow before tanh or sigmoid can hide it', () => {
  const f = scalar(); f.put('dt', 0, 3e38);
  const network = createAffectNetwork(signed(f.bytes).load());
  assert.deepEqual(network.step(observed(.4, 10000)), { status: 'unavailable', reason: 'numeric-fault' });
  assert.deepEqual(network.step(observed()), { status: 'unavailable', reason: 'faulted' }); network.close();
});
