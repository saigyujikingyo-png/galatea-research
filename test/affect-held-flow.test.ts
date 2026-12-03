import assert from 'node:assert/strict';
import { spawnSync } from 'node:child_process';
import { createHash } from 'node:crypto';
import { mkdirSync, mkdtempSync, readFileSync, realpathSync, writeFileSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { isAbsolute, join, relative, sep } from 'node:path';
import { fileURLToPath } from 'node:url';
import { test } from 'node:test';
import { createAffectNetwork, inspectAffectWeights, loadAffectWeights } from '../src/affect-network.ts';
import type { AffectFrame, AffectResult } from '../src/affect-network.ts';

const FORMAT = 'affect-held-observation-flow-v1';
type Tensor = 'weight_input' | 'bias_input' | 'weight_context' | 'bias_context' | 'weight_target' | 'bias_target'
  | 'weight_tau' | 'bias_tau' | 'weight_out' | 'bias_out';
function fixture(hidden = 8) {
  const sizes: Record<Tensor, number> = { weight_input: hidden * 48, bias_input: hidden,
    weight_context: hidden * hidden, bias_context: hidden, weight_target: hidden * hidden, bias_target: hidden,
    weight_tau: hidden * hidden, bias_tau: hidden, weight_out: 16 * hidden, bias_out: 16 };
  let count = 0;
  const offsets = {} as Record<Tensor, number>;
  for (const key of Object.keys(sizes) as Tensor[]) { offsets[key] = count; count += sizes[key]; }
  const bytes = new Uint8Array(count * 4), view = new DataView(bytes.buffer);
  const put = (key: Tensor, index: number, value: number) => {
    assert(index >= 0 && index < sizes[key]); view.setFloat32(4 * (offsets[key] + index), value, true);
  };
  const signed = () => {
    const digest = createHash('sha256').update(bytes).digest('hex');
    return { digest, manifest: { format: FORMAT, featureSchema: 'affect-feature16-v1', hiddenSize: hidden, weightsSha256: digest } };
  };
  const load = () => { const { digest, manifest } = signed(); return loadAffectWeights(manifest, bytes, digest); };
  return { hidden, sizes, bytes, put, signed, load };
}
function scalar(tau = 230_000) {
  const f = fixture();
  for (let i = 0; i < f.hidden; i++) {
    f.put('bias_input', i, Math.atanh(.15)); f.put('bias_target', i, Math.atanh(.85));
    f.put('bias_tau', i, Math.log((tau - 1000) / (3_600_000 - tau)));
  }
  f.put('weight_out', 0, 1);
  return f;
}
function dense(hidden = 8) {
  const f = fixture(hidden);
  for (const [group, key] of (Object.keys(f.sizes) as Tensor[]).entries()) {
    for (let i = 0; i < f.sizes[key]; i++) f.put(key, i, ((i * 13 + group * 7) % 29 - 14) / (40 * Math.sqrt(hidden)));
  }
  for (let i = 0; i < hidden; i++) f.put('bias_tau', i, Math.log((20_000 - 1000) / (3_600_000 - 20_000)));
  return f;
}
const frame = (change: Partial<AffectFrame> = {}): AffectFrame => ({ values: Array<number>(16).fill(0),
  mask: Array<boolean>(16).fill(false), agesMs: Array<number>(16).fill(0), elapsedMs: 0, event: true, ...change });
function observed(value = .4, change: Partial<AffectFrame> = {}): AffectFrame {
  const values = Array<number>(16).fill(0), mask = Array<boolean>(16).fill(false);
  values[0] = value; mask[0] = true; return frame({ values, mask, ...change });
}
function available(result: AffectResult): readonly number[] {
  assert.equal(result.status, 'available'); if (result.status !== 'available') assert.fail(); return result.predictions;
}
const sigmoid = (value: number) => 1 / (1 + Math.exp(-value));
const logit = (value: number) => Math.log(value / (1 - value));
const near = (a: number, b: number, tolerance = 2e-6) => assert(Number.isFinite(a) && Math.abs(a - b) <= tolerance, `${a} versus ${b}`);

test('held format has exactly ten tensors, fixed count, original manifest fields and byte identity', () => {
  for (const [hidden, count] of [[8, 752], [16, 1872]] as const) {
    const f = fixture(hidden), signed = f.signed();
    assert.equal(inspectAffectWeights(f.load()).parameterCount, count);
    assert.equal(f.bytes.length, 4 * count);
    assert.throws(() => loadAffectWeights({ ...signed.manifest, extra: 1 }, f.bytes, signed.digest));
    assert.throws(() => loadAffectWeights(signed.manifest, f.bytes.subarray(0, -4), signed.digest));
    assert.throws(() => loadAffectWeights(signed.manifest, f.bytes, '0'.repeat(64)));
    for (const format of ['affect-leaky-gru-v1', 'affect-equilibrium-gru-v1', 'affect-observation-equilibrium-gru-v1'])
      assert.throws(() => loadAffectWeights({ ...signed.manifest, format }, f.bytes, signed.digest));
    for (const invalidHidden of [7, 1793, 8.5])
      assert.throws(() => loadAffectWeights({ ...signed.manifest, hiddenSize: invalidHidden }, f.bytes, signed.digest));
  }
  assert.equal(3 * 600 ** 2 + 68 * 600 + 16, 1_120_816); // algebra only, never H600 allocation
  const bad = fixture(); bad.put('weight_tau', 0, NaN); assert.throws(() => bad.load());
});

test('all-missing first events do not initialize; known zero initializes exactly once', () => {
  const f = scalar(); f.put('weight_input', 0, 1);
  const network = createAffectNetwork(f.load());
  near(available(network.step(frame({ elapsedMs: 60_000 })))[0]!, .5);
  const first = available(network.step(observed(0)));
  const expected = .85 + (.15 - .85) * Math.exp(-15 / 230);
  near(first[0]!, sigmoid(expected));
  assert.deepEqual(available(network.step(observed(1))), first, 'second event must not install a new h=e');
  assert.deepEqual(available(network.step(frame())), first, 'missing cannot replace held coefficients');
  network.close();
});

test('duplicate held events and quiet partitions agree at the same physical endpoint', () => {
  const weights = dense().load(), whole = createAffectNetwork(weights);
  whole.step(observed());
  const expected = available(whole.step(observed(.4, { elapsedMs: 15_000 })));
  for (const events of [[true, true, true], [false, false, false], [true, false, true]]) {
    const split = createAffectNetwork(weights); split.step(observed());
    let actual: readonly number[] = [];
    for (const [index, elapsedMs] of [1000, 4000, 10_000].entries())
      actual = available(split.step(observed(.4, { elapsedMs, event: events[index]! })));
    actual.forEach((value, i) => near(value, expected[i]!));
    const unchanged = available(split.step(observed()));
    for (let i = 0; i < 16; i++) assert.deepEqual(available(split.step(observed())), unchanged);
    split.close();
  }
  whole.close();
});

test('endpoint observation never retroactively fills elapsed time and forecast never writes back', () => {
  const weights = dense().load(), whole = createAffectNetwork(weights), split = createAffectNetwork(weights);
  whole.step(observed(.1)); split.step(observed(.1));
  const expected = available(whole.step(observed(.9, { elapsedMs: 60_000 })));
  split.step(observed(.7, { elapsedMs: 60_000, event: false }));
  const actual = available(split.step(observed(.9)));
  assert.deepEqual(actual, expected);
  for (let i = 0; i < 12; i++) assert.deepEqual(available(split.step(observed(i / 12, { event: false }))), expected);
  whole.close(); split.close();
});

test('hand-set scalar lane checks actual forecast and 600-second endpoint, not neural quality', () => {
  const network = createAffectNetwork(scalar().load()); network.step(observed());
  const at15 = logit(available(network.step(frame({ event: false, elapsedMs: 15_000 })))[0]!);
  const current = .85 + (.15 - .85) * Math.exp(-15 / 230);
  near(at15, .85 + (.15 - .85) * Math.exp(-30 / 230));
  assert(at15 >= .85 + (current - .85) * Math.exp(-15 / 300));
  assert(at15 <= .85 + (current - .85) * Math.exp(-15 / 90));
  const at600 = logit(available(network.step(frame({ event: false, elapsedMs: 585_000 })))[0]!);
  near(at600, .85 + (.15 - .85) * Math.exp(-615 / 230));
  assert(at600 > .8 && at600 < .85);
  const long = createAffectNetwork(scalar(1_800_000).load()); long.step(observed());
  const actual = logit(available(long.step(frame({ event: false, elapsedMs: 7_200_000 })))[0]!);
  near(actual, .85 + (.15 - .85) * Math.exp(-7_215_000 / 1_800_000));
  network.close(); long.close();
});

test('reset, fault and close clear initialization; buffers and frames are captured independently', () => {
  const f = scalar(), weights = f.load(), network = createAffectNetwork(weights);
  const reference = available(createAffectNetwork(weights).step(observed()));
  f.bytes.fill(0);
  assert.deepEqual(available(network.step(observed())), reference);
  network.reset(); near(available(network.step(frame({ event: false })))[0]!, .5);
  assert.deepEqual(available(network.step(observed())), reference);
  let reads = 0;
  const malformed = frame(); Object.defineProperty(malformed, 'values', { enumerable: true, get: () => { reads++; return []; } });
  assert.deepEqual(network.step(malformed), { status: 'unavailable', reason: 'invalid-frame' });
  assert.equal(reads, 0);
  assert.deepEqual(network.step(observed()), { status: 'unavailable', reason: 'faulted' });
  network.reset(); assert.deepEqual(available(network.step(observed())), reference);
  network.close(); network.reset();
  assert.deepEqual(network.step(observed()), { status: 'unavailable', reason: 'closed' });
});

test('finite f32 overflow rejects before input, tau sigmoid and final sigmoid can saturate it', () => {
  for (const part of ['input', 'rate', 'head'] as const) {
    const f = scalar();
    if (part === 'input') { f.put('weight_input', 0, 3e38); f.put('weight_input', 16, 3e38); }
    if (part === 'rate') {
      for (let i = 0; i < f.hidden; i++) { f.put('bias_context', i, 1); f.put('weight_tau', i, 3e38); }
      f.put('bias_tau', 0, 3e38);
    }
    if (part === 'head') { f.put('bias_out', 0, 3e38); for (let i = 0; i < f.hidden; i++) f.put('weight_out', i, 3e38); }
    const network = createAffectNetwork(f.load());
    assert.deepEqual(network.step(observed(1)), { status: 'unavailable', reason: 'numeric-fault' });
    assert.deepEqual(network.step(frame()), { status: 'unavailable', reason: 'faulted' });
    network.reset();
    assert.equal(network.step(frame({ event: false })).status, 'available');
    network.close();
  }
});

test('elapsed maximum is checked before advancement and is never rounded up', () => {
  const network = createAffectNetwork(scalar().load());
  assert.equal(network.step(frame({ event: false, elapsedMs: Number.MAX_SAFE_INTEGER })).status, 'available');
  assert.deepEqual(network.step(frame({ event: false, elapsedMs: 2 ** 53 })), { status: 'unavailable', reason: 'invalid-frame' });
  assert.deepEqual(network.step(observed()), { status: 'unavailable', reason: 'faulted' });
  network.reset(); assert.equal(network.step(observed()).status, 'available'); network.close();
});

test('actual Python H8/H16 exports and TS export use the production loader/step in both directions', t => {
  const root = realpathSync(fileURLToPath(new URL('../', import.meta.url)));
  const directory = mkdtempSync(join(tmpdir(), 'held-flow-parity-')), resolved = realpathSync(directory);
  const relativePath = relative(root, resolved);
  assert(isAbsolute(relativePath) || relativePath === '..' || relativePath.startsWith('..' + sep));
  assert(!resolved.toLowerCase().includes('onedrive'));
  if (process.platform === 'win32') assert(!/^c:/iu.test(resolved));
  const temporary = join(directory, 'temp'); mkdirSync(temporary);
  const tsDirectory = join(directory, 'typescript'); mkdirSync(tsDirectory);
  const f = dense(), signed = f.signed();
  const frames = Array.from({ length: 40 }, (_, index) => {
    const mask = Array.from({ length: 16 }, (_, i) => index % 11 !== 0 && (index + i) % 5 !== 0);
    return { reset: index === 23, frame: frame({ mask, values: mask.map((known, i) => !known ? 0
      : i === 5 || i === 11 ? ((index + i) % 17 - 8) / 8 : ((3 * index + i) % 19) / 18),
      agesMs: mask.map((_, i) => ((index + i) % 9) * 700_000), elapsedMs: [0, 125, 15000, 60000][index % 4]!, event: index % 3 !== 1 }) };
  });
  frames.push({ reset: false, frame: frame({ event: false, elapsedMs: 7_200_000 }) });
  const paths = ['research/affect-core/model.py', 'research/affect-core/protocol.py', 'src/affect-network.ts',
    'research/affect-core/test_held_flow.py', 'test/affect-held-flow.test.ts', 'research/affect-held-flow-1/PROTOCOL.md'];
  const sources = Object.fromEntries(paths.map(path => [path, createHash('sha256').update(readFileSync(join(root, path))).digest('hex')]));
  writeFileSync(join(directory, 'INDEX.json'), JSON.stringify({ scope: 'SYNTHETIC_H8_H16_CPU_ZERO_UPDATES', sources, frames, temporary }), { flag: 'wx' });
  writeFileSync(join(tsDirectory, 'manifest.json'), JSON.stringify(signed.manifest), { flag: 'wx' });
  writeFileSync(join(tsDirectory, 'weights.f32le'), f.bytes, { flag: 'wx' });
  const result = spawnSync(process.env.AFFECT_HELD_FLOW_PYTHON ?? 'python',
    ['-X', 'utf8', '-I', '-B', join(root, 'research/affect-core/test_held_flow.py'), '--bridge'], {
      cwd: directory, input: JSON.stringify({ directory, frames, typescriptDirectory: tsDirectory, typescriptSha256: signed.digest }),
      encoding: 'utf8', timeout: 60_000, maxBuffer: 2 * 1024 * 1024,
      env: { ...process.env, TEMP: temporary, TMP: temporary, TMPDIR: temporary, CUDA_VISIBLE_DEVICES: '-1', OMP_NUM_THREADS: '1', MKL_NUM_THREADS: '1' },
    });
  writeFileSync(join(directory, 'python.stdout.log'), result.stdout ?? '', { flag: 'wx' });
  writeFileSync(join(directory, 'python.stderr.log'), result.stderr ?? '', { flag: 'wx' });
  assert.equal(result.error, undefined); assert.equal(result.status, 0, result.stderr);
  const reference = JSON.parse(result.stdout) as { cases: Array<{ directory: string; predictions: number[][] }>;
    optimizerUpdates: number; device: string; torch: string; cudaInitialized: boolean };
  assert.equal(reference.optimizerUpdates, 0); assert.equal(reference.cudaInitialized, false); assert.equal(reference.device, 'cpu');
  let maxAbs = 0;
  for (const item of reference.cases) {
    const manifest = JSON.parse(readFileSync(join(item.directory, 'manifest.json'), 'utf8')) as { weightsSha256: string };
    const network = createAffectNetwork(loadAffectWeights(manifest, readFileSync(join(item.directory, 'weights.f32le')), manifest.weightsSha256));
    frames.forEach((input, index) => {
      if (input.reset) network.reset();
      available(network.step(input.frame)).forEach((value, slot) => {
        const expected = item.predictions[index]![slot]!;
        maxAbs = Math.max(maxAbs, Math.abs(value - expected)); near(value, expected, 2e-5);
      });
    });
    network.close();
  }
  const report = { maxAbs, tolerance: 2e-5, comparedScalars: frames.length * reference.cases.length * 16,
    optimizerUpdates: 0, device: 'cpu', torch: reference.torch, cudaInitialized: false, quality: 'NOT_EVALUATED' };
  writeFileSync(join(directory, 'result.json'), JSON.stringify(report), { flag: 'wx' });
  t.diagnostic(JSON.stringify({ directory, ...report }));
});
