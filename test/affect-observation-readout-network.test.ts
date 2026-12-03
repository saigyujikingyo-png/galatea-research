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

// Synthetic H8/H16 mechanisms only. No learned artifact, optimizer or GPU.
const FORMATS = { legacy: 'affect-leaky-gru-v1', equilibrium: 'affect-equilibrium-gru-v1',
  observation: 'affect-observation-equilibrium-gru-v1' } as const;
type Kind = keyof typeof FORMATS;
type Tensor = 'ih' | 'hh' | 'bi' | 'bh' | 'tau' | 'out' | 'bo' | 'weight_mu' | 'state_mu' | 'bias_mu' | 'weight_observation';
const CPU_TOLERANCE = 2e-6, TS_TOLERANCE = 2e-5;
function fixture(hidden = 8, kind: Kind = 'observation') {
  const equilibrium = kind !== 'legacy', observation = kind === 'observation';
  const lengths: Record<Tensor, number> = { ih: 3 * hidden * 48, hh: 3 * hidden * hidden,
    bi: 3 * hidden, bh: 3 * hidden, tau: hidden, out: 16 * hidden, bo: 16,
    weight_mu: equilibrium ? hidden * 48 : 0, state_mu: equilibrium ? hidden : 0,
    bias_mu: equilibrium ? hidden : 0, weight_observation: observation ? 16 * 48 : 0 };
  const offsets = {} as Record<Tensor, number>; let count = 0;
  for (const name of Object.keys(lengths) as Tensor[]) { offsets[name] = count; count += lengths[name]; }
  const bytes = new Uint8Array(count * 4), view = new DataView(bytes.buffer);
  const put = (name: Tensor, index: number, value: number) => {
    assert(index >= 0 && index < lengths[name]); view.setFloat32(4 * (offsets[name] + index), value, true);
  };
  for (let i = 0; i < hidden; i++) put('tau', i, 1000 * (i + 1));
  const signed = () => {
    const digest = createHash('sha256').update(bytes).digest('hex');
    return { digest, manifest: { format: FORMATS[kind], featureSchema: 'affect-feature16-v1',
      hiddenSize: hidden, weightsSha256: digest } };
  };
  const load = () => { const { digest, manifest } = signed(); return loadAffectWeights(manifest, bytes, digest); };
  return { hidden, bytes, put, lengths, signed, load };
}
function dense(hidden = 8, kind: Kind = 'observation') {
  const f = fixture(hidden, kind);
  for (const [group, name] of (Object.keys(f.lengths) as Tensor[]).entries()) {
    if (name !== 'tau') for (let i = 0; i < f.lengths[name]; i++)
      f.put(name, i, ((i * 13 + group * 7) % 29 - 14) / (64 * Math.sqrt(hidden)));
  }
  return f;
}
const frame = (changes: Partial<AffectFrame> = {}): AffectFrame => ({ values: Array<number>(16).fill(0),
  mask: Array<boolean>(16).fill(false), agesMs: Array<number>(16).fill(0), elapsedMs: 0, event: true, ...changes });
function observed(value: number, changes: Partial<AffectFrame> = {}): AffectFrame {
  const values = Array<number>(16).fill(0), mask = Array<boolean>(16).fill(false);
  values[0] = value; mask[0] = true; return frame({ values, mask, ...changes });
}
function varied(index: number): AffectFrame {
  const mask = Array.from({ length: 16 }, (_, j) => (index + 3 * j) % 5 !== 0);
  return frame({ mask, values: mask.map((known, j) => !known ? 0 : (j === 5 || j === 11)
    ? ((index * 7 + j) % 21 - 10) / 10 : ((index * 11 + j) % 19) / 18),
  agesMs: mask.map((_, j) => ((index * 31 + j * 67) % 17) * 240_000),
  elapsedMs: [0, 125, 2500, 6500][index % 4]!, event: index % 3 !== 1 });
}
function predictions(result: AffectResult): readonly number[] {
  assert.equal(result.status, 'available'); if (result.status !== 'available') assert.fail(); return result.predictions;
}
const sigmoid = (x: number) => 1 / (1 + Math.exp(-x));
const near = (actual: number, expected: number, tolerance = CPU_TOLERANCE) =>
  assert(Number.isFinite(actual) && Math.abs(actual - expected) <= tolerance, `${actual} versus ${expected} at ${tolerance}`);

test('observation format appends exactly 768 finite f32 values and keeps both prior byte contracts', () => {
  const counts = { legacy: 1544, equilibrium: 1944, observation: 2712 };
  for (const kind of Object.keys(FORMATS) as Kind[]) {
    const f = fixture(8, kind), info = inspectAffectWeights(f.load());
    assert.equal(info.parameterCount, counts[kind]); assert.equal(f.bytes.length, counts[kind] * 4);
    const { digest, manifest } = f.signed();
    for (const other of Object.keys(FORMATS) as Kind[]) if (other !== kind)
      assert.throws(() => loadAffectWeights({ ...manifest, format: FORMATS[other] }, f.bytes, digest));
  }
  // The production count is algebraic here; this suite never instantiates H576.
  assert.equal(3 * 576 ** 2 + 217 * 576 + 16 + 16 * 48, 1_121_104);
  for (const value of [NaN, Infinity, -Infinity]) {
    const f = fixture(); f.put('weight_observation', 16 * 48 - 1, value); assert.throws(() => f.load());
  }
  const f = fixture(), { digest, manifest } = f.signed();
  assert.throws(() => loadAffectWeights(manifest, f.bytes.subarray(0, -4), digest));
  assert.throws(() => loadAffectWeights(manifest, f.bytes, '0'.repeat(64)));
  assert.throws(() => loadAffectWeights({ ...manifest, hiddenSize: 7 }, f.bytes, digest));
});

test('V sees value, mask and age; event replaces s while quiet holds it even at zero elapsed', () => {
  const f = fixture();
  for (let j = 0; j < 16; j++) {
    f.put('bo', j, (j - 7) / 10); f.put('weight_observation', j * 48, (j - 8) / 12);
    f.put('weight_observation', j * 48 + 16, .1 * (j % 3 - 1)); f.put('weight_observation', j * 48 + 32, .3);
  }
  const network = createAffectNetwork(f.load());
  const age = Array<number>(16).fill(0); age[0] = 3_600_000;
  const first = predictions(network.step(observed(.75, { agesMs: age })));
  first.forEach((value, j) => {
    const s = Math.fround(Math.fround((j - 8) / 12) * .75 + Math.fround(.1 * (j % 3 - 1)) + Math.fround(.3));
    const unit = sigmoid(Math.fround((j - 7) / 10) + s);
    near(value, j === 5 || j === 11 ? 2 * unit - 1 : unit, 1e-7);
  });
  for (const elapsedMs of [0, 1000, 7_200_000])
    assert.deepEqual(predictions(network.step(observed(0, { event: false, elapsedMs }))), first);
  const knownZero = predictions(network.step(observed(0)));
  const unknownZero = predictions(network.step(frame()));
  assert.notEqual(knownZero[0], unknownZero[0]);
  unknownZero.forEach((value, j) => {
    const unit = sigmoid(Math.fround((j - 7) / 10)); near(value, j === 5 || j === 11 ? 2 * unit - 1 : unit, 1e-7);
  });
});

function driven() {
  const f = fixture(); f.put('bi', f.hidden, 100); f.put('out', 0, 1);
  f.put('weight_mu', 0, 2); f.put('state_mu', 0, .25); f.put('bias_mu', 0, -1);
  f.put('weight_observation', 0, .7); return f;
}

test('endpoint event advances with old mu, then updates mu and s without retroactive input', () => {
  const weights = driven().load(), whole = createAffectNetwork(weights), separated = createAffectNetwork(weights);
  whole.step(observed(1)); separated.step(observed(1));
  const mu = Math.fround(Math.tanh(1)), before = Math.fround(mu * (1 - Math.exp(-2)));
  const actual = predictions(whole.step(observed(0, { elapsedMs: 2000 })));
  separated.step(observed(0, { event: false, elapsedMs: 2000 }));
  const split = predictions(separated.step(observed(0)));
  assert.deepEqual(actual, split); near(actual[0]!, sigmoid(before), 1e-7);
  const nextMu = Math.fround(Math.tanh(-1 + .25 * before));
  const later = predictions(whole.step(observed(1, { event: false, elapsedMs: 1000 })));
  near(later[0]!, sigmoid(Math.fround(nextMu + (before - nextMu) * Math.exp(-1))), 1e-7);
});

test('quiet partition endpoints agree and the stored observation is not an extra recurrent event', () => {
  const f = driven(), weights = f.load(), whole = createAffectNetwork(weights), split = createAffectNetwork(weights);
  whole.step(observed(1)); split.step(observed(1));
  const expected = predictions(whole.step(frame({ event: false, elapsedMs: 1000 })));
  let actual: readonly number[] = [];
  for (const elapsedMs of [100, 300, 600]) actual = predictions(split.step(observed(0, { event: false, elapsedMs })));
  actual.forEach((value, j) => near(value, expected[j]!));
  near(expected[0]!, sigmoid(Math.fround(Math.tanh(1) * (1 - Math.exp(-1))) + Math.fround(.7)));
});

test('zero V preserves E and zero mu/V preserve legacy across history, ticks and resets', () => {
  for (const kind of ['legacy', 'equilibrium'] as const) {
    const original = dense(8, kind), extended = fixture(); extended.bytes.set(original.bytes);
    const old = createAffectNetwork(original.load()), fresh = createAffectNetwork(extended.load());
    for (let i = 0; i < 32; i++) {
      if (i === 17) { old.reset(); fresh.reset(); }
      const expected = predictions(old.step(varied(i))), actual = predictions(fresh.step(varied(i)));
      actual.forEach((value, j) => near(value, expected[j]!));
    }
  }
});

test('reset, invalid frame and close clear s; captured weights and inputs do not alias callers', () => {
  const f = fixture(); f.put('weight_observation', 0, 2);
  const network = createAffectNetwork(f.load()); f.bytes.fill(0);
  const values = Array<number>(16).fill(0); values[0] = 1;
  const input = observed(1, { values });
  near(predictions(network.step(input))[0]!, sigmoid(2)); values[0] = 0;
  near(predictions(network.step(frame({ event: false, elapsedMs: 3000 })))[0]!, sigmoid(2));
  network.reset(); near(predictions(network.step(frame({ event: false })))[0]!, .5);
  network.step(observed(1));
  assert.deepEqual(network.step(frame({ values: Array<number>(16).fill(1) })), { status: 'unavailable', reason: 'invalid-frame' });
  assert.deepEqual(network.step(observed(1)), { status: 'unavailable', reason: 'faulted' });
  network.reset(); near(predictions(network.step(frame({ event: false })))[0]!, .5);
  network.step(observed(1)); network.close(); network.reset();
  assert.deepEqual(network.step(observed(1)), { status: 'unavailable', reason: 'closed' });
});

test('overflow of the new f32 held readout faults and clears rather than saturating or retaining old s', () => {
  const f = fixture(); f.put('weight_observation', 0, 3e38); f.put('weight_observation', 16, 3e38);
  const network = createAffectNetwork(f.load());
  assert.deepEqual(network.step(observed(1)), { status: 'unavailable', reason: 'numeric-fault' });
  assert.deepEqual(network.step(frame({ event: false })), { status: 'unavailable', reason: 'faulted' });
  network.reset(); near(predictions(network.step(frame({ event: false })))[0]!, .5);
});

test('finite head and s must reject float32 sum overflow on events and quiet without rounding normal logits', () => {
  for (const sign of [1, -1]) {
    const f = fixture(); f.put('bo', 0, sign * 3e38); f.put('weight_observation', 0, sign * 3e38);
    const network = createAffectNetwork(f.load());
    assert.deepEqual(network.step(observed(1)), { status: 'unavailable', reason: 'numeric-fault' });
    assert.deepEqual(network.step(frame({ event: false })), { status: 'unavailable', reason: 'faulted' });
    network.reset(); near(predictions(network.step(frame({ event: false })))[0]!, sign > 0 ? 1 : 0);
  }
  // Each affine is finite, but quiet h growth makes head(h)+held-s exceed f32.
  const f = fixture(); f.put('bi', f.hidden, 100); f.put('bias_mu', 0, 1);
  f.put('out', 0, 3e38); f.put('weight_observation', 0, 3e38);
  const network = createAffectNetwork(f.load());
  near(predictions(network.step(observed(1)))[0]!, 1);
  assert.deepEqual(network.step(frame({ event: false, elapsedMs: 60_000 })), { status: 'unavailable', reason: 'numeric-fault' });
  network.reset(); near(predictions(network.step(frame({ event: false })))[0]!, .5);
  const normal = fixture(); normal.put('bo', 0, .1); normal.put('weight_observation', 0, .2);
  assert.equal(predictions(createAffectNetwork(normal.load()).step(observed(1)))[0], sigmoid(Math.fround(.1) + Math.fround(.2)));
});

const pythonBridge = String.raw`
import json, math, pathlib, sys
request = json.loads(sys.stdin.buffer.read().decode('utf-8'))
sys.path.insert(0, sys.argv[1])
import torch
from model import (LeakyGRU, EquilibriumGRU, ObservationEquilibriumGRU, ObservationEquilibriumState,
                   snapshot, install, export_model, load_model, normalized)
from protocol import OBSERVATION_EQUILIBRIUM_TENSOR_ORDER
torch.set_num_threads(1)
torch.use_deterministic_algorithms(True)
torch.manual_seed(2026110531)
def encoded(f):
    return torch.tensor([[*f['values'], *map(float, f['mask']),
        *[min(1, math.log1p(v) / math.log1p(3600000)) for v in f['agesMs']]]], dtype=torch.float32)
def sequence(model):
    state, outputs = model.initial(1), []
    with torch.no_grad():
        for item in request['frames']:
            if item['reset']: state = model.initial(1)
            f = item['frame']
            y, state = model.step(encoded(f), state, torch.tensor([f['elapsedMs']], dtype=torch.float32), event=f['event'])
            outputs.append(y[0].tolist())
    return outputs
cases = []
for cls, width in [(LeakyGRU,8), (EquilibriumGRU,8), (ObservationEquilibriumGRU,8), (ObservationEquilibriumGRU,16)]:
    model = cls(width)
    tensors = snapshot(model)
    for group, (name, value) in enumerate(tensors.items()):
        tensors[name] = (1000 * (1 + torch.arange(width, dtype=torch.float32))) if name == 'tau_ms' else (
            (torch.arange(value.numel(), dtype=torch.float32).reshape(value.shape)*13 + group*7)%29-14)/(64*math.sqrt(width))
    install(model, tensors)
    directory = str(pathlib.Path(request['directory']) / (cls.__name__ + str(width)))
    manifest = export_model(directory, model, snapshot(model))
    loaded, again = load_model(directory, manifest['weightsSha256'])
    assert type(loaded) is cls and manifest == again and not any(p.requires_grad for p in loaded.parameters())
    expected = sequence(model)
    assert sequence(loaded) == expected
    assert (pathlib.Path(directory) / 'weights.f32le').stat().st_size == 4 * sum(v.numel() for v in tensors.values())
    cases.append({'directory':directory, 'predictions':expected, 'parameters':sum(p.numel() for p in model.parameters())})
loaded, _ = load_model(request['typescriptDirectory'], request['typescriptSha256'])
cases.append({'directory':request['typescriptDirectory'], 'predictions':sequence(loaded)})
# Nonzero V must not alter h or mu at any event or quiet advance.
eq = install(EquilibriumGRU(8), {k:v for k,v in snapshot(loaded).items() if k != 'weight_observation'})
es, os = eq.initial(1), loaded.initial(1)
with torch.no_grad():
    for item in request['frames']:
        if item['reset']: es, os = eq.initial(1), loaded.initial(1)
        f = item['frame']; x, dt = encoded(f), torch.tensor([f['elapsedMs']], dtype=torch.float32)
        _, es = eq.step(x, es, dt, event=f['event'])
        _, os = loaded.step(x, os, dt, event=f['event'])
        assert torch.equal(es.h,os.h) and torch.equal(es.mu,os.mu)
# Warm-start function equality with V=0, including old zero-equilibrium weights.
warm_max = 0.
for cls in (LeakyGRU, EquilibriumGRU):
    old = cls(8); old_tensors = snapshot(old)
    if cls is EquilibriumGRU: old_tensors['bias_mu'].fill_(.2)
    install(old, old_tensors)
    new = ObservationEquilibriumGRU(8); new_tensors = snapshot(new); new_tensors.update(old_tensors)
    install(new, new_tensors)
    warm_max = max(warm_max, float((torch.tensor(sequence(old)) - torch.tensor(sequence(new))).abs().max()))
assert warm_max <= 2e-6
# Independent analytic d(MSE)/dV at V=0, including a quiet read with different x.
m = ObservationEquilibriumGRU(8).double()
assert tuple(m.export_tensors()) == OBSERVATION_EQUILIBRIUM_TENSOR_ORDER
assert torch.count_nonzero(m.weight_observation) == 0
assert sum(p.numel() for p in m.parameters()) == 2712
with torch.no_grad(): m.head.weight.zero_(); m.head.bias.zero_()
x = torch.arange(96, dtype=torch.float64).reshape(2,48) / 96
dt = torch.tensor([1000.,2000.], dtype=torch.float64)
y, state = m.step(x, m.initial(2), dt)
copied = state.clone()
assert all(a.data_ptr() != b.data_ptr() and a.requires_grad for a,b in zip(copied,state))
quiet, quiet_state = m.step(torch.zeros_like(x), copied, dt, event=False)
assert torch.equal(quiet_state.s,state.s) and torch.equal(quiet,y)
loss = (normalized(quiet) - .8).square().mean(); loss.backward()
expected_grad = torch.full((2,16), 2*(.5-.8)/32*.25, dtype=torch.float64).T @ x
gradient_error = float((m.weight_observation.grad - expected_grad).abs().max())
gradient_l1 = float(m.weight_observation.grad.abs().sum())
assert gradient_error < 1e-12 and gradient_l1 > 0 and math.isfinite(gradient_l1)
with torch.no_grad(): m.weight_observation[0,0] = .5
changed, _ = m.step(x, m.initial(2), dt)
assert changed[1,0] > y[1,0] and torch.equal(changed[:,1:],y[:,1:])
# Partial resets must clear all three states and cut only those rows' gradients.
leaves = [torch.ones((2,n), dtype=torch.float64, requires_grad=True) for n in (8,8,16)]
state = ObservationEquilibriumState(*leaves)
masked = state.clone().reset(torch.tensor([True,False]))
sum(v.sum() for v in masked).backward()
for original, reset in zip(leaves, masked):
    assert torch.count_nonzero(reset[0]) == 0 and torch.equal(reset[1],original[1])
    assert torch.count_nonzero(original.grad[0]) == 0 and torch.equal(original.grad[1],torch.ones_like(original.grad[1]))
assert all(torch.count_nonzero(v) == 0 for v in state.reset())
for event in (False, True):
    a, sa = m.step(x, state, dt, event=event, reset=True)
    b, sb = m.step(x, m.initial(2), dt, event=event)
    assert torch.equal(a,b) and all(torch.equal(u,v) for u,v in zip(sa,sb))
refusals = 0
for bad_s in (torch.zeros((2,15),dtype=torch.float64), torch.zeros((2,16),dtype=torch.float32),
              torch.full((2,16),float('nan'),dtype=torch.float64)):
    try: m.step(x, ObservationEquilibriumState(state.h,state.mu,bad_s), dt)
    except ValueError: refusals += 1
    else: raise AssertionError('INVALID_OBSERVATION_STATE_ACCEPTED')
readout_overflow = []
for mode in ('event-positive', 'event-negative', 'quiet'):
    overflow = ObservationEquilibriumGRU(8)
    with torch.no_grad():
        for parameter in overflow.parameters(): parameter.zero_()
        if mode == 'quiet':
            overflow.cell.bias_ih[8] = 100
            overflow.bias_mu[0] = 1
            overflow.head.weight[0,0] = 3e38
            overflow.weight_observation[0,0] = 3e38
        else:
            sign = 1 if mode == 'event-positive' else -1
            overflow.head.bias[0] = sign * 3e38
            overflow.weight_observation[0,0] = sign * 3e38
    ox = torch.zeros((1,48)); ox[0,0] = 1; ox[0,16] = 1
    os = overflow.initial(1)
    if mode == 'quiet':
        oy, os = overflow.step(ox, os, torch.zeros(1))
        assert bool(torch.isfinite(oy).all())
    try: overflow.step(ox, os, torch.tensor([60000.]) if mode == 'quiet' else torch.zeros(1), event=mode != 'quiet')
    except ValueError as error:
        assert str(error) == 'NONFINITE_READOUT'
        readout_overflow.append(mode)
    else: raise AssertionError('FLOAT32_SUM_OVERFLOW_ACCEPTED')
assert not torch.cuda.is_initialized()
print(json.dumps({'cases':cases, 'warmMaxAbs':warm_max, 'gradientL1':gradient_l1, 'gradientMaxAbsError':gradient_error,
    'refusals':refusals, 'readoutOverflowRefusals':readout_overflow, 'optimizerSteps':0, 'manualParameterPerturbations':1, 'torch':torch.__version__,
    'device':'cpu', 'cudaInitialized':False},allow_nan=False))
`;

test('tiny CPU PyTorch gradient, h/mu invariance and both export directions agree with TS', t => {
  const root = realpathSync(fileURLToPath(new URL('../', import.meta.url)));
  const directory = mkdtempSync(join(tmpdir(), 'affect-observation-readout-'));
  const rel = relative(root, realpathSync(directory));
  assert(isAbsolute(rel) || rel === '..' || rel.startsWith('..' + sep), 'runtime artifacts must stay outside source');
  assert(!directory.split(/[/\\]/u).some(part => /^onedrive(?:\s|$)/iu.test(part)));
  const temporary = join(directory, 'tmp'); mkdirSync(temporary);
  const typescriptDirectory = join(directory, 'typescript-artifact'); mkdirSync(typescriptDirectory);
  const f = dense(), signed = f.signed();
  const frames = Array.from({ length: 32 }, (_, i) => ({ frame: varied(i), reset: i === 17 }));
  frames.push({ frame: frame({ event: false, elapsedMs: 7_200_000 }), reset: false });
  const sourceFiles = ['research/affect-core/protocol.py', 'research/affect-core/model.py',
    'src/affect-network.ts', 'test/affect-observation-readout-network.test.ts'];
  const sourceSha256 = Object.fromEntries(sourceFiles.map(path => [path, createHash('sha256').update(readFileSync(join(root, path))).digest('hex')]));
  writeFileSync(join(directory, 'INDEX.json'), JSON.stringify({ scope: 'SYNTHETIC_H8_H16_CPU_ONLY_NO_OPTIMIZER',
    sourceSha256, frames, temporary, cpuTolerance: CPU_TOLERANCE, typescriptTolerance: TS_TOLERANCE }));
  writeFileSync(join(typescriptDirectory, 'manifest.json'), JSON.stringify(signed.manifest));
  writeFileSync(join(typescriptDirectory, 'weights.f32le'), f.bytes);
  t.diagnostic('RETAINED_SYNTHETIC_ROOT: ' + directory);
  const result = spawnSync(process.env.AFFECT_OBSERVATION_PYTHON ?? 'python',
    ['-X', 'utf8', '-I', '-B', '-c', pythonBridge, join(root, 'research/affect-core')], {
      input: JSON.stringify({ directory, typescriptDirectory, typescriptSha256: signed.digest, frames }),
      encoding: 'utf8', cwd: directory, timeout: 60_000, maxBuffer: 2 * 1024 * 1024,
      env: { ...process.env, TEMP: temporary, TMP: temporary, TMPDIR: temporary, CUDA_VISIBLE_DEVICES: '-1',
        OMP_NUM_THREADS: '1', MKL_NUM_THREADS: '1', PYTHONDONTWRITEBYTECODE: '1' },
    });
  writeFileSync(join(directory, 'python.stdout.log'), result.stdout ?? '');
  writeFileSync(join(directory, 'python.stderr.log'), result.stderr ?? '');
  assert.equal(result.error, undefined); assert.equal(result.status, 0, result.stderr);
  const reference = JSON.parse(result.stdout) as { cases: Array<{ directory: string; predictions: number[][] }>;
    warmMaxAbs: number; gradientL1: number; gradientMaxAbsError: number; refusals: number; readoutOverflowRefusals: string[];
    optimizerSteps: number; manualParameterPerturbations: number; torch: string; device: string; cudaInitialized: boolean };
  assert.equal(reference.optimizerSteps, 0); assert.equal(reference.manualParameterPerturbations, 1);
  assert.equal(reference.device, 'cpu'); assert.equal(reference.cudaInitialized, false); assert.equal(reference.refusals, 3);
  assert.deepEqual(reference.readoutOverflowRefusals, ['event-positive', 'event-negative', 'quiet']);
  assert(reference.gradientL1 > 0 && reference.gradientMaxAbsError < 1e-12); assert(reference.warmMaxAbs <= CPU_TOLERANCE);
  let maxAbs = 0;
  for (const item of reference.cases) {
    const manifest = JSON.parse(readFileSync(join(item.directory, 'manifest.json'), 'utf8')) as { weightsSha256: string };
    const network = createAffectNetwork(loadAffectWeights(manifest, readFileSync(join(item.directory, 'weights.f32le')), manifest.weightsSha256));
    frames.forEach((input, i) => {
      if (input.reset) network.reset();
      predictions(network.step(input.frame)).forEach((value, j) => {
        maxAbs = Math.max(maxAbs, Math.abs(value - item.predictions[i]![j]!)); near(value, item.predictions[i]![j]!, TS_TOLERANCE);
      });
    });
    network.close();
  }
  const report = { maxAbs, tolerance: TS_TOLERANCE, warmMaxAbs: reference.warmMaxAbs,
    gradientL1: reference.gradientL1, gradientMaxAbsError: reference.gradientMaxAbsError,
    torch: reference.torch, device: 'cpu', cudaInitialized: false, optimizerSteps: 0, readoutOverflowRefusals: reference.readoutOverflowRefusals,
    comparedScalars: reference.cases.length * frames.length * 16 };
  writeFileSync(join(directory, 'result.json'), JSON.stringify(report)); t.diagnostic(JSON.stringify(report));
});
